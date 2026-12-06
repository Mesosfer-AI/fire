"""Packed variable-length RNN utilities (`fire.nn.utils.rnn`) and weight pruning (`fire.nn.utils.prune`)."""

from __future__ import annotations

from ctypes import byref, c_uint64
from dataclasses import dataclass
import math
import random
from typing import Any, Sequence

from . import _ffi, memory, nn_seq, ops
from .nn import Module
from .tensor import Tensor, ones, tensor, zeros

_PACKED_DISPATCH_INSTALLED: bool = False


# ============================================================================
# PackedSequence & Variable-Length Utilities (`fire.nn.utils.rnn`)
# ============================================================================

@dataclass
class PackedSequence:
    """Packed batch of variable-length sequences matching `torch.nn.utils.rnn.PackedSequence`."""

    data: Tensor
    batch_sizes: list[int]
    sorted_indices: list[int] | None = None
    unsorted_indices: list[int] | None = None

    def __post_init__(self) -> None:
        self.batch_sizes = [int(v) for v in (self.batch_sizes.tolist() if isinstance(self.batch_sizes, Tensor) else self.batch_sizes)]
        if self.sorted_indices is not None:
            self.sorted_indices = [int(v) for v in (self.sorted_indices.tolist() if isinstance(self.sorted_indices, Tensor) else self.sorted_indices)]
        if self.unsorted_indices is not None:
            self.unsorted_indices = [int(v) for v in (self.unsorted_indices.tolist() if isinstance(self.unsorted_indices, Tensor) else self.unsorted_indices)]

    @property
    def batch_size(self) -> int: return self.batch_sizes[0] if self.batch_sizes else 0
    @property
    def max_seq_len(self) -> int: return len(self.batch_sizes)

    def to(self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None) -> PackedSequence:
        return PackedSequence(
            self.data.to(device_or_dtype, device=device, dtype=dtype), list(self.batch_sizes),
            None if self.sorted_indices is None else list(self.sorted_indices),
            None if self.unsorted_indices is None else list(self.unsorted_indices),
        )


def pad_sequence(sequences: Sequence[Tensor], batch_first: bool = False, padding_value: float = 0.0) -> Tensor:
    """Pads variable-length `[L_i, *]` tensors to `[B, T, *]` or `[T, B, *]`."""
    h_arr, count = _ffi.handle_array([t.handle for t in sequences])
    return Tensor._from_handle(_ffi.get_lib().fire_pad_sequence(h_arr, count, int(bool(batch_first)), float(padding_value)))


def pack_padded_sequence(
    input: Tensor, lengths: Sequence[int] | Tensor, batch_first: bool = False, enforce_sorted: bool = True
) -> PackedSequence:
    """Packs a padded sequence batch into a differentiable `PackedSequence`."""
    raw_lens = lengths.tolist() if isinstance(lengths, Tensor) else list(lengths)
    if isinstance(raw_lens, int):
        raw_lens = [raw_lens]
    len_arr, n = _ffi.shape_array([int(v) for v in raw_lens])
    res = _ffi.take_json_string(
        _ffi.get_lib().fire_pack_padded_sequence(input.handle, len_arr, n, int(bool(batch_first)), int(bool(enforce_sorted)))
    )
    return PackedSequence(
        data=Tensor(int(res["data"])), batch_sizes=[int(v) for v in res["batch_sizes"]],
        sorted_indices=None if res.get("sorted_indices") is None else [int(v) for v in res["sorted_indices"]],
        unsorted_indices=None if res.get("unsorted_indices") is None else [int(v) for v in res["unsorted_indices"]],
    )


def pad_packed_sequence(
    sequence: PackedSequence, batch_first: bool = False, padding_value: float = 0.0, total_length: int | None = None
) -> tuple[Tensor, list[int]]:
    """Unpacks a `PackedSequence` back into `(padded_tensor, lengths)`."""
    bs_arr, n_steps = _ffi.shape_array(sequence.batch_sizes)
    has_unsorted = 1 if sequence.unsorted_indices is not None else 0
    s_arr, s_len = _ffi.shape_array(sequence.sorted_indices) if sequence.sorted_indices is not None else (None, 0)
    u_arr, u_len = _ffi.shape_array(sequence.unsorted_indices) if sequence.unsorted_indices is not None else (None, 0)
    batch_len = u_len if sequence.unsorted_indices is not None else s_len
    has_tl = 1 if total_length is not None else 0
    if total_length is None:
        tl = 0
    else:
        if isinstance(total_length, bool) or int(total_length) < 0 or int(total_length) > _ffi._MAX_SIZE_T:
            raise _ffi.FireError(f"pad_packed_sequence total_length must be >= 0, got {total_length}", code="INVALID_ARGUMENT")
        tl = int(total_length)
    res = _ffi.take_json_string(_ffi.get_lib().fire_pad_packed_sequence(
        sequence.data.handle, bs_arr, n_steps, s_arr, u_arr, batch_len,
        has_unsorted, int(bool(batch_first)), float(padding_value), has_tl, tl,
    ))
    return (Tensor(int(res["padded"])), [int(v) for v in res["lengths"]])


def _reorder_hidden(h: Tensor, perm: Sequence[int] | None) -> Tensor:
    return h if perm is None else h.index_select(1, tensor([int(i) for i in perm], dtype="i32", device=h.device))


def _step_offsets(batch_sizes: Sequence[int]) -> list[int]:
    offs, cur = [], 0
    for b in batch_sizes:
        offs.append(cur)
        cur += b
    return offs


def _step_cell(kind: str, mod: Any, xt: Tensor, h: Tensor, c: Tensor | None, w_ih: Tensor, w_hh: Tensor, b_ih: Any, b_hh: Any) -> tuple[Tensor, Tensor | None]:
    if kind == "rnn":
        return (nn_seq._rnn_step(xt, h, w_ih, w_hh, b_ih, b_hh, mod.nonlinearity), None)
    if kind == "gru":
        return (nn_seq._gru_step(xt, h, w_ih, w_hh, b_ih, b_hh), None)
    assert c is not None
    return nn_seq._lstm_step(xt, h, c, w_ih, w_hh, b_ih, b_hh)


def _run_packed_rnn_like(mod: Any, packed: PackedSequence, hx: Any, kind: str) -> tuple[PackedSequence, Any]:
    bs = packed.batch_sizes
    if not bs:
        raise _ffi.FireError(f"{kind}_forward_packed requires non-empty batch_sizes", code="INVALID_ARGUMENT")
    bsz, n_steps, offs = bs[0], len(bs), _step_offsets(bs)
    num_states, ref = mod.num_layers * mod._num_directions, packed.data
    if kind == "lstm":
        h0 = zeros([num_states, bsz, mod.hidden_size], dtype=ref.dtype, device=ref.device) if hx is None else _reorder_hidden(hx[0], packed.sorted_indices)
        c0: Tensor | None = zeros([num_states, bsz, mod.hidden_size], dtype=ref.dtype, device=ref.device) if hx is None else _reorder_hidden(hx[1], packed.sorted_indices)
    else:
        h0 = zeros([num_states, bsz, mod.hidden_size], dtype=ref.dtype, device=ref.device) if hx is None else _reorder_hidden(hx, packed.sorted_indices)
        c0 = None
    cur, h_n_list, c_n_list = packed.data, [], []
    for layer in range(mod.num_layers):
        dir_outs: list[Tensor] = []
        for d_idx in range(mod._num_directions):
            w_ih, w_hh, b_ih, b_hh = mod._layer_params(layer, d_idx)
            s_idx = layer * mod._num_directions + d_idx
            h_init = h0.select(0, s_idx)
            c_init = c0.select(0, s_idx) if c0 is not None else None
            step_outs: list[Tensor] = []
            if d_idx == 0:
                h, c, fin_h, fin_c = h_init, c_init, [], []
                for t in range(n_steps):
                    bt = bs[t]
                    if bt < h.shape[0]:
                        fin_h.append(h.narrow(0, bt, h.shape[0] - bt))
                        h = h.narrow(0, 0, bt)
                        if c is not None:
                            fin_c.append(c.narrow(0, bt, c.shape[0] - bt))
                            c = c.narrow(0, 0, bt)
                    h, c = _step_cell(kind, mod, cur.narrow(0, offs[t], bt), h, c, w_ih, w_hh, b_ih, b_hh)
                    step_outs.append(h)
                h_n_list.append(ops.cat([h, *reversed(fin_h)], dim=0) if fin_h else h)
                if c is not None:
                    c_n_list.append(ops.cat([c, *reversed(fin_c)], dim=0) if fin_c else c)
            else:
                h_r: Tensor | None = None
                c_r: Tensor | None = None
                for t in range(n_steps - 1, -1, -1):
                    bt = bs[t]
                    if h_r is None:
                        h_r, c_r = h_init.narrow(0, 0, bt), (c_init.narrow(0, 0, bt) if c_init is not None else None)
                    elif bt > h_r.shape[0]:
                        h_r = ops.cat([h_r, h_init.narrow(0, h_r.shape[0], bt - h_r.shape[0])], dim=0)
                        if c_r is not None and c_init is not None:
                            c_r = ops.cat([c_r, c_init.narrow(0, c_r.shape[0], bt - c_r.shape[0])], dim=0)
                    h_r, c_r = _step_cell(kind, mod, cur.narrow(0, offs[t], bt), h_r, c_r, w_ih, w_hh, b_ih, b_hh)
                    step_outs.append(h_r)
                step_outs.reverse()
                assert h_r is not None
                h_n_list.append(h_r)
                if c_r is not None:
                    c_n_list.append(c_r)
            dir_outs.append(ops.cat(step_outs, dim=0))
        cur = dir_outs[0] if mod._num_directions == 1 else ops.cat(dir_outs, dim=-1)
        if mod.dropout_layer is not None and layer < mod.num_layers - 1:
            cur = mod.dropout_layer(cur)
    out_packed = PackedSequence(cur, list(bs), packed.sorted_indices, packed.unsorted_indices)
    h_n = _reorder_hidden(ops.stack(h_n_list, dim=0), packed.unsorted_indices)
    if kind == "lstm":
        return (out_packed, (h_n, _reorder_hidden(ops.stack(c_n_list, dim=0), packed.unsorted_indices)))
    return (out_packed, h_n)


def rnn_forward_packed(rnn: nn_seq.RNN, packed: PackedSequence, hx: Tensor | None = None) -> tuple[PackedSequence, Tensor]: return _run_packed_rnn_like(rnn, packed, hx, "rnn")
def lstm_forward_packed(lstm: nn_seq.LSTM, packed: PackedSequence, hx: tuple[Tensor, Tensor] | None = None) -> tuple[PackedSequence, tuple[Tensor, Tensor]]: return _run_packed_rnn_like(lstm, packed, hx, "lstm")
def gru_forward_packed(gru: nn_seq.GRU, packed: PackedSequence, hx: Tensor | None = None) -> tuple[PackedSequence, Tensor]: return _run_packed_rnn_like(gru, packed, hx, "gru")


def install_packed_rnn_dispatch() -> None:
    """Enables `rnn(packed)`, `lstm(packed)`, and `gru(packed)` seamlessly on `PackedSequence` inputs."""
    global _PACKED_DISPATCH_INSTALLED
    if _PACKED_DISPATCH_INSTALLED:
        return
    _PACKED_DISPATCH_INSTALLED = True
    for cls, fn in ((nn_seq.RNN, rnn_forward_packed), (nn_seq.LSTM, lstm_forward_packed), (nn_seq.GRU, gru_forward_packed)):
        orig = cls.forward

        def _make(orig_f: Any, packed_f: Any) -> Any:
            def _fwd(self: Any, x: Any, hx: Any = None) -> Any:
                return packed_f(self, x, hx) if isinstance(x, PackedSequence) else orig_f(self, x, hx)
            return _fwd

        cls.forward = _make(orig, fn)  # type: ignore[method-assign]


# ============================================================================
# Weight Pruning (`fire.nn.utils.prune`) — Tensor & PyTorch Module APIs
# ============================================================================

@dataclass
class PruningState:
    """Pairs an original unpruned tensor with its binary pruning mask."""

    orig: Tensor
    mask: Tensor


def _normalize_amount(amount: float | int, total_elems: int) -> float:
    if isinstance(amount, bool):
        raise _ffi.FireError(f"Invalid pruning amount {amount!r}", code="INVALID_ARGUMENT")
    if isinstance(amount, int):
        if amount < 0 or amount > total_elems:
            raise _ffi.FireError(f"Prune count {amount} out of range [0, {total_elems}]", code="INVALID_ARGUMENT")
        return 0.0 if amount == 0 else (1.0 if amount == total_elems else float(amount) / float(total_elems))
    return float(amount)


def _prune_count(amount: float | int, active: int) -> int:
    if isinstance(amount, bool):
        raise _ffi.FireError(f"Invalid pruning amount {amount!r}", code="INVALID_ARGUMENT")
    if isinstance(amount, int):
        if amount < 0 or amount > active:
            raise _ffi.FireError(f"Prune count {amount} out of range [0, {active}]", code="INVALID_ARGUMENT")
        return amount
    a = float(amount)
    if not math.isfinite(a) or a < 0.0 or a > 1.0:
        raise _ffi.FireError(f"Prune amount must be in [0.0, 1.0], got {amount}", code="INVALID_ARGUMENT")
    return min(active, max(0, int(round(a * active))))


def _make_mask(keep: Sequence[bool], shape: Sequence[int], ref: Tensor) -> Tensor:
    if ref.device == "meta":
        return ones(list(shape), dtype=ref.dtype, device="meta")
    m = tensor([1.0 if k else 0.0 for k in keep], dtype="f64" if ref.dtype == "f64" else "f32", device=ref.device).reshape(list(shape))
    return m if m.dtype == ref.dtype else m.to(dtype=ref.dtype)


def _slice_lp_norm(vals: list[float], n: float) -> float:
    if not vals: return 0.0
    ab = [abs(v) for v in vals]
    if any(math.isnan(v) for v in ab): return float("nan")
    if n == float("inf"): return max(ab)
    if n == float("-inf"): return min(ab)
    if n == 0.0: return float(sum(1 for v in vals if v != 0.0))
    if n == 1.0: return sum(ab)
    if n == 2.0: return math.sqrt(sum(v * v for v in vals))
    if n < 0.0 and any(v == 0.0 for v in ab): return 0.0
    return sum(v ** n for v in ab) ** (1.0 / n)


def _apply_module_prune(module: Module, name: str, orig: Tensor, mask: Tensor) -> Module:
    orig_attr, mask_attr = f"{name}_orig", f"{name}_mask"
    if hasattr(module, mask_attr) and isinstance(getattr(module, mask_attr), Tensor):
        mask = getattr(module, mask_attr).detach() * mask.detach()
        orig = getattr(module, orig_attr)
    else:
        orig_param = orig.detach().clone().requires_grad_(orig.requires_grad)
        module.register_parameter(orig_attr, orig_param)
        orig = orig_param
    module.register_buffer(mask_attr, mask.detach())
    pruned = module.__dict__.get("_pruned_attrs")
    if pruned is None:
        pruned = set()
        object.__setattr__(module, "_pruned_attrs", pruned)
    pruned.add(name)
    params = module.__dict__.get("_param_names")
    if params is not None:
        params.discard(name)
    object.__setattr__(module, name, orig * mask.detach())

    hooks = module.__dict__.get("_prune_hooks")
    if hooks is None:
        hooks = {}
        object.__setattr__(module, "_prune_hooks", hooks)
    if name not in hooks:
        def _pre_hook(mod: Module, _args: Any) -> None:
            object.__setattr__(mod, name, getattr(mod, orig_attr) * getattr(mod, mask_attr))

        hooks[name] = module.register_forward_pre_hook(_pre_hook)
    return module


def l1_unstructured(target: Tensor | Module, amount_or_name: float | int | str, amount: float | int | None = None) -> Any:
    """Prunes smallest-magnitude entries (`l1_unstructured(weight, amount)` or `l1_unstructured(module, name, amount)`)."""
    if isinstance(target, Tensor):
        amt = _normalize_amount(amount_or_name, target.numel)  # type: ignore[arg-type]
        mh = c_uint64(0)
        ph = _ffi.check_handle(_ffi.get_lib().fire_prune_l1_unstructured(target.handle, amt, byref(mh)))
        return (Tensor(ph), Tensor(int(mh.value)))
    if not isinstance(target, Module) or not isinstance(amount_or_name, str) or amount is None:
        raise _ffi.FireError("l1_unstructured expects (Tensor, amount) or (Module, name, amount)", code="INVALID_ARGUMENT")
    w = getattr(target, amount_or_name)
    prev_mask = getattr(target, f"{amount_or_name}_mask", None)
    if isinstance(prev_mask, Tensor):
        pm = prev_mask.detach().to(device="cpu", dtype="f64").reshape([-1]).tolist()
        wv = w.detach().to(device="cpu", dtype="f64").reshape([-1]).tolist()
        active = [i for i, m in enumerate(pm) if m != 0.0]
        k = _prune_count(amount, len(active))
        active.sort(key=lambda i: (math.isnan(abs(wv[i])), abs(wv[i]), i))
        keep = [True] * len(pm)
        for idx in active[:k]: keep[idx] = False
        return _apply_module_prune(target, amount_or_name, w, _make_mask(keep, w.shape, w))
    amt = _normalize_amount(amount, w.numel)
    mh = c_uint64(0)
    del_t = Tensor._from_handle(_ffi.get_lib().fire_prune_l1_unstructured(w.handle, amt, byref(mh)))
    del del_t
    return _apply_module_prune(target, amount_or_name, w, Tensor(int(mh.value)))


def ln_structured(
    target: Tensor | Module, amount_or_name: float | int | str, amount_or_n: float | int, n_or_dim: float | int, dim: int | None = None
) -> Any:
    """Prunes channels with smallest Lp norm (`ln_structured(w, amount, n, dim)` or `(module, name, amount, n, dim)`)."""
    if isinstance(target, Tensor):
        d = int(n_or_dim)
        r_d = d + target.ndim if d < 0 else d
        dim_sz = target.shape[r_d] if 0 <= r_d < target.ndim else 1
        amt = _normalize_amount(amount_or_name, dim_sz)  # type: ignore[arg-type]
        mh = c_uint64(0)
        ph = _ffi.check_handle(_ffi.get_lib().fire_prune_ln_structured(target.handle, amt, float(amount_or_n), d, byref(mh)))
        return (Tensor(ph), Tensor(int(mh.value)))
    if not isinstance(target, Module) or not isinstance(amount_or_name, str) or dim is None:
        raise _ffi.FireError("ln_structured expects (Tensor, amount, n, dim) or (Module, name, amount, n, dim)", code="INVALID_ARGUMENT")
    w, d = getattr(target, amount_or_name), int(dim)
    r_d = d + w.ndim if d < 0 else d
    dim_sz = w.shape[r_d] if 0 <= r_d < w.ndim else 1
    prev_mask = getattr(target, f"{amount_or_name}_mask", None)
    if isinstance(prev_mask, Tensor):
        n_val = float(n_or_dim)
        if math.isnan(n_val) or not (0 <= r_d < w.ndim):
            raise _ffi.FireError(f"ln_structured invalid n={n_val} or dim={dim}", code="INVALID_ARGUMENT")
        pm2 = prev_mask.detach().to(device="cpu", dtype="f64").movedim(r_d, 0).reshape([dim_sz, -1]).tolist()
        w2 = w.detach().to(device="cpu", dtype="f64").movedim(r_d, 0).reshape([dim_sz, -1]).tolist()
        active = [i for i in range(dim_sz) if any(v != 0.0 for v in pm2[i])]
        k = _prune_count(amount_or_n, len(active))
        norms = {i: _slice_lp_norm(w2[i], n_val) for i in active}
        active.sort(key=lambda i: (math.isnan(norms[i]), norms[i], i))
        keep = [True] * dim_sz
        for idx in active[:k]: keep[idx] = False
        m_sh = [dim_sz if ax == r_d else 1 for ax in range(w.ndim)]
        return _apply_module_prune(target, amount_or_name, w, _make_mask(keep, m_sh, w).expand(w.shape).contiguous())
    amt = _normalize_amount(amount_or_n, dim_sz)
    mh = c_uint64(0)
    del_t = Tensor._from_handle(_ffi.get_lib().fire_prune_ln_structured(w.handle, amt, float(n_or_dim), d, byref(mh)))
    del del_t
    return _apply_module_prune(target, amount_or_name, w, Tensor(int(mh.value)))


def random_unstructured(
    target: Tensor | Module, amount_or_name: float | int | str, amount_or_seed: float | int | None = None, *, seed: int = 0
) -> Any:
    """Randomly prunes entries (`random_unstructured(w, amount, seed=0)` or `(module, name, amount, seed=0)`)."""
    if isinstance(target, Tensor):
        amt = _normalize_amount(amount_or_name, target.numel)  # type: ignore[arg-type]
        s = int(seed if amount_or_seed is None else amount_or_seed)
        mh = c_uint64(0)
        ph = _ffi.check_handle(_ffi.get_lib().fire_prune_random_unstructured(target.handle, amt, s & 0xFFFFFFFFFFFFFFFF, byref(mh)))
        return (Tensor(ph), Tensor(int(mh.value)))
    if not isinstance(target, Module) or not isinstance(amount_or_name, str) or amount_or_seed is None:
        raise _ffi.FireError("random_unstructured expects (Tensor, amount) or (Module, name, amount)", code="INVALID_ARGUMENT")
    w = getattr(target, amount_or_name)
    prev_mask = getattr(target, f"{amount_or_name}_mask", None)
    if isinstance(prev_mask, Tensor):
        pm = prev_mask.detach().to(device="cpu", dtype="f64").reshape([-1]).tolist()
        active = [i for i, m in enumerate(pm) if m != 0.0]
        k = _prune_count(amount_or_seed, len(active))
        chosen = random.Random(int(seed) & 0xFFFFFFFFFFFFFFFF).sample(active, k)
        keep = [True] * len(pm)
        for idx in chosen: keep[idx] = False
        return _apply_module_prune(target, amount_or_name, w, _make_mask(keep, w.shape, w))
    amt = _normalize_amount(amount_or_seed, w.numel)
    mh = c_uint64(0)
    del_t = Tensor._from_handle(_ffi.get_lib().fire_prune_random_unstructured(w.handle, amt, int(seed) & 0xFFFFFFFFFFFFFFFF, byref(mh)))
    del del_t
    return _apply_module_prune(target, amount_or_name, w, Tensor(int(mh.value)))


def remove(module: Module, name: str) -> Module:
    """Makes pruning permanent on `(module, name)`, deleting `{name}_orig`, `{name}_mask`, and hook."""
    orig_attr, mask_attr = f"{name}_orig", f"{name}_mask"
    if not hasattr(module, orig_attr) or not hasattr(module, mask_attr):
        raise _ffi.FireError(f"Parameter '{name}' is not pruned on {type(module).__name__}", code="INVALID_ARGUMENT")
    orig, mask = getattr(module, orig_attr), getattr(module, mask_attr)
    with memory.no_grad():
        final = (orig.detach() * mask.detach()).detach().requires_grad_(orig.requires_grad)
    hooks = module.__dict__.get("_prune_hooks")
    if isinstance(hooks, dict) and name in hooks:
        hooks.pop(name).remove()
    pruned = module.__dict__.get("_pruned_attrs")
    if isinstance(pruned, set):
        pruned.discard(name)
    params = module.__dict__.get("_param_names")
    if params is not None:
        params.discard(orig_attr)
    bufs = module.__dict__.get("_buffers_set")
    if bufs is not None:
        bufs.discard(mask_attr)
    delattr(module, orig_attr)
    delattr(module, mask_attr)
    module.register_parameter(name, final)
    return module


def remove_prune(target: Module | PruningState | tuple[Tensor, Tensor], name: str = "weight") -> Any:
    """Removes pruning re-parametrization from a `Module`, `PruningState`, or `(orig, mask)` pair."""
    if isinstance(target, Module):
        return remove(target, name)
    if isinstance(target, PruningState):
        return target.orig.detach() * target.mask.detach()
    if isinstance(target, tuple) and len(target) == 2:
        return target[0].detach() * target[1].detach()
    raise _ffi.FireError(f"Unsupported remove_prune target {type(target).__name__}", code="INVALID_ARGUMENT")


__all__ = [
    "PackedSequence", "pad_sequence", "pack_padded_sequence", "pad_packed_sequence",
    "rnn_forward_packed", "lstm_forward_packed", "gru_forward_packed", "install_packed_rnn_dispatch",
    "PruningState", "l1_unstructured", "ln_structured", "random_unstructured", "remove", "remove_prune",
]
