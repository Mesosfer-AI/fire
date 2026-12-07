"""Wave 14 functional, nn, special, testing, optimizer-swap, and distributions/constraints extensions."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from ctypes import byref, c_uint64
import math, operator, sys
from types import ModuleType
from typing import Any, Callable

from . import _ffi, _tensor_wave14, distributions_transforms as DT, factories, fp8, linalg, memory, nn, ops
from .tensor import Generator, Tensor

_KL_REGISTRY: dict[tuple[type, type], Callable[[Any, Any], Tensor]] = {}
_LEGACY_TOLS: dict[str, tuple[float, float]] = {"f16": (1e-3, 1e-3), "bf16": (1.6e-2, 1e-5), "f32": (1e-4, 1e-5), "f64": (1e-5, 1e-8)}


def _bind(mod: Any, mapping: Mapping[str, Any], *, overwrite: bool = True) -> None:
    exports = getattr(mod, "__all__", None)
    for k, v in mapping.items():
        if overwrite or not hasattr(mod, k): setattr(mod, k, v)
        if isinstance(exports, list) and k not in exports: exports.append(k)

def _apply_inplace(t: Tensor, op: str, fn: Callable[[], Tensor]) -> Tensor:
    if memory.is_grad_enabled() and t.is_leaf and t.requires_grad:
        raise _ffi.FireError(f"a leaf Variable that requires grad is being used in an in-place operation ({op})", code="INVALID_ARGUMENT")
    with memory.no_grad(): out = fn()
    t.copy_(out)
    return t

def _ntuple(val: int | Sequence[int], n: int, name: str) -> list[int]:
    if isinstance(val, int) and not isinstance(val, bool): return [_ffi.check_size_t(val, name)] * n
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray)):
        seq = [_ffi.check_size_t(v, name) for v in val]
        if len(seq) == n: return seq
    raise _ffi.FireError(f"{name} must be an int or {n}-tuple of non-negative ints, got {val!r}", code="INVALID_ARGUMENT")

def _resolve_fmp_output_size(ndim: int, x: Tensor, output_size: int | Sequence[int] | None, output_ratio: float | Sequence[float] | None) -> list[int]:
    if x.ndim < ndim: raise _ffi.FireError(f"fractional_max_pool{ndim}d expects rank >= {ndim}, got shape {x.shape}", code="SHAPE_MISMATCH")
    if (output_size is None) == (output_ratio is None):
        raise _ffi.FireError("fractional_max_pool requires exactly one of 'output_size' or 'output_ratio'", code="INVALID_ARGUMENT")
    if output_size is not None: return _ntuple(output_size, ndim, "output_size")
    if isinstance(output_ratio, (int, float)) and not isinstance(output_ratio, bool): ratios = [float(output_ratio)] * ndim
    elif isinstance(output_ratio, Sequence) and not isinstance(output_ratio, (str, bytes, bytearray)): ratios = [float(r) for r in output_ratio]
    else: raise _ffi.FireError(f"Invalid output_ratio {output_ratio!r}", code="INVALID_ARGUMENT")
    if len(ratios) != ndim: raise _ffi.FireError(f"output_ratio must have length {ndim}, got {len(ratios)}", code="INVALID_ARGUMENT")
    return [max(1, int(x.shape[-ndim + i] * ratios[i])) for i in range(ndim)]

def _pad_masks(attn_mask: Tensor | None, kpm: Tensor | None) -> tuple[Tensor | None, Tensor | None]:
    pad = lambda t: None if t is None else ops.cat([t, factories.zeros((*t.shape[:-1], 1), dtype=str(t.dtype), device=str(t.device))], dim=-1)
    return (pad(attn_mask), pad(kpm))

def _apply_attn_mask(scores: Tensor, mask: Tensor) -> Tensor:
    if str(mask.dtype) == "bool": return scores.masked_fill(mask, float("-inf"))
    return scores + (mask if str(mask.dtype) == str(scores.dtype) else mask.to(dtype=scores.dtype))

# 1. Functional Ops (`fire.nn.functional`)
def _conv_tbc(input: Tensor, weight: Tensor, bias: Tensor, pad: int = 0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_w14_conv_tbc(input.handle, weight.handle, bias.handle, _ffi.check_size_t(pad, "pad")))

def _frac_max_pool_w14(
    ndim: int, input: Tensor, kernel_size: int | Sequence[int], output_size: int | Sequence[int] | None,
    output_ratio: float | Sequence[float] | None, return_indices: bool, _random_samples: Tensor | None,
) -> Tensor | tuple[Tensor, Tensor]:
    ks, osize = _ntuple(kernel_size, ndim, "kernel_size"), _resolve_fmp_output_size(ndim, input, output_size, output_ratio)
    rsh, fn = (0 if _random_samples is None else _random_samples.handle), getattr(_ffi.get_lib(), f"fire_w14_fractional_max_pool{ndim}d_with_indices")
    if return_indices:
        idx_h = c_uint64(0)
        val_h = fn(input.handle, *ks, *osize, rsh, byref(idx_h))
        return tuple(_ffi.wrap_handles_safe((val_h, idx_h.value), Tensor._from_handle))  # type: ignore[return-value]
    return Tensor._from_handle(fn(input.handle, *ks, *osize, rsh, None))

def _make_fmp(ndim: int, *, with_indices: bool) -> Callable[..., Any]:
    if with_indices:
        return lambda input, kernel_size, output_size=None, output_ratio=None, _random_samples=None: _frac_max_pool_w14(ndim, input, kernel_size, output_size, output_ratio, True, _random_samples)
    return lambda input, kernel_size, output_size=None, output_ratio=None, return_indices=False, _random_samples=None: _frac_max_pool_w14(ndim, input, kernel_size, output_size, output_ratio, return_indices, _random_samples)

_fractional_max_pool2d, _fractional_max_pool2d_with_indices = _make_fmp(2, with_indices=False), _make_fmp(2, with_indices=True)
_fractional_max_pool3d, _fractional_max_pool3d_with_indices = _make_fmp(3, with_indices=False), _make_fmp(3, with_indices=True)

def _rrelu(input: Tensor, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, training: bool = False,
           inplace: bool = False, *, generator: Generator | None = None) -> Tensor:
    tr = bool(training)
    seed, has_seed, nxt = _tensor_wave14._extract_seed(generator) if tr else (0, 0, None)
    def _eval() -> Tensor:
        out = Tensor._from_handle(_ffi.get_lib().fire_w14_rrelu(input.handle, float(lower), float(upper), int(tr), has_seed, seed))
        if tr and generator is not None and nxt is not None: generator.set_state(nxt)
        return out
    return _apply_inplace(input, "rrelu_", _eval) if inplace else _eval()

def _rrelu_(input: Tensor, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, training: bool = False, *, generator: Generator | None = None) -> Tensor:
    return _rrelu(input, lower=lower, upper=upper, training=training, inplace=True, generator=generator)

def _threshold(input: Tensor, threshold: float, value: float, inplace: bool = False) -> Tensor:
    ev = lambda: Tensor._from_handle(_ffi.get_lib().fire_w14_threshold(input.handle, float(threshold), float(value)))
    return _apply_inplace(input, "threshold_", ev) if inplace else ev()

def _threshold_(input: Tensor, threshold: float, value: float) -> Tensor:
    return _threshold(input, threshold, value, inplace=True)


def _multi_head_attention_forward(
    query: Tensor, key: Tensor, value: Tensor, embed_dim_to_check: int, num_heads: int,
    in_proj_weight: Tensor | None, in_proj_bias: Tensor | None, bias_k: Tensor | None, bias_v: Tensor | None,
    add_zero_attn: bool, dropout_p: float, out_proj_weight: Tensor, out_proj_bias: Tensor | None,
    training: bool = True, key_padding_mask: Tensor | None = None, need_weights: bool = True,
    attn_mask: Tensor | None = None, use_separate_proj_weight: bool = False,
    q_proj_weight: Tensor | None = None, k_proj_weight: Tensor | None = None, v_proj_weight: Tensor | None = None,
    static_k: Tensor | None = None, static_v: Tensor | None = None, average_attn_weights: bool = True, is_causal: bool = False,
) -> tuple[Tensor, Tensor | None]:
    from . import functional as F

    is_batched = query.ndim == 3
    if not is_batched:
        if query.ndim != 2 or key.ndim != 2 or value.ndim != 2:
            raise _ffi.FireError("multi_head_attention_forward expects all 2D or all 3D (q, k, v)", code="SHAPE_MISMATCH")
        query, key, value = query.unsqueeze(1), key.unsqueeze(1), value.unsqueeze(1)
        if key_padding_mask is not None and key_padding_mask.ndim == 1: key_padding_mask = key_padding_mask.unsqueeze(0)
    elif key.ndim != 3 or value.ndim != 3:
        raise _ffi.FireError("multi_head_attention_forward expects all 3D (q, k, v)", code="SHAPE_MISMATCH")

    tgt_len, bsz, embed_dim = query.shape
    h = int(num_heads)
    if embed_dim != int(embed_dim_to_check) or h <= 0 or embed_dim % h != 0:
        raise _ffi.FireError(f"Invalid embed_dim={embed_dim} / check={embed_dim_to_check} / num_heads={h}", code="INVALID_ARGUMENT")
    head_dim = embed_dim // h

    if use_separate_proj_weight:
        if q_proj_weight is None or k_proj_weight is None or v_proj_weight is None:
            raise _ffi.FireError("use_separate_proj_weight=True requires q/k/v_proj_weight", code="INVALID_ARGUMENT")
        w_q, w_k, w_v = q_proj_weight, k_proj_weight, v_proj_weight
    else:
        if in_proj_weight is None:
            raise _ffi.FireError("in_proj_weight cannot be None when use_separate_proj_weight=False", code="INVALID_ARGUMENT")
        w_q, w_k, w_v = (in_proj_weight.narrow(0, i * embed_dim, embed_dim) for i in range(3))
    b_q, b_k, b_v = (in_proj_bias.narrow(0, i * embed_dim, embed_dim) for i in range(3)) if in_proj_bias is not None else (None, None, None)

    q = F.linear(query, w_q, b_q)
    k = F.linear(key, w_k, b_k) if static_k is None else static_k
    v = F.linear(value, w_v, b_v) if static_v is None else static_v
    if bias_k is not None and bias_v is not None and static_k is None and static_v is None:
        k, v = ops.cat([k, bias_k.repeat(1, bsz, 1)], dim=0), ops.cat([v, bias_v.repeat(1, bsz, 1)], dim=0)
        attn_mask, key_padding_mask = _pad_masks(attn_mask, key_padding_mask)

    q = q.reshape(tgt_len, bsz, h, head_dim).permute(1, 2, 0, 3)
    src_len = k.shape[0] if static_k is None else static_k.shape[1]
    k = k.reshape(src_len, bsz, h, head_dim).permute(1, 2, 0, 3) if static_k is None else static_k.reshape(bsz, h, src_len, head_dim)
    v = v.reshape(src_len, bsz, h, head_dim).permute(1, 2, 0, 3) if static_v is None else static_v.reshape(bsz, h, src_len, head_dim)
    if add_zero_attn:
        z = factories.zeros((bsz, h, 1, head_dim), dtype=str(k.dtype), device=str(k.device))
        k, v, src_len = ops.cat([k, z], dim=-2), ops.cat([v, z], dim=-2), src_len + 1
        attn_mask, key_padding_mask = _pad_masks(attn_mask, key_padding_mask)

    scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(head_dim))
    if is_causal and tgt_len > 0 and src_len > 0 and str(scores.device) != "meta":
        with memory.no_grad(): causal = factories.ones((tgt_len, src_len), dtype="f32", device=str(scores.device)).triu(1) > 0.0
        scores = scores.masked_fill(causal.reshape(1, 1, tgt_len, src_len), float("-inf"))
    if attn_mask is not None:
        if attn_mask.ndim not in (2, 3, 4):
            raise _ffi.FireError(f"attn_mask must be 2D/3D/4D, got {attn_mask.ndim}D", code="SHAPE_MISMATCH")
        am = attn_mask if attn_mask.ndim == 4 else attn_mask.reshape(*((1, 1, tgt_len, src_len) if attn_mask.ndim == 2 else (bsz, h, tgt_len, src_len)))
        scores = _apply_attn_mask(scores, am)
    if key_padding_mask is not None:
        if key_padding_mask.ndim != 2:
            raise _ffi.FireError(f"key_padding_mask must be 2D [N, S], got {key_padding_mask.shape}", code="SHAPE_MISMATCH")
        scores = _apply_attn_mask(scores, key_padding_mask.reshape(bsz, 1, 1, src_len))

    attn_w = scores.softmax(dim=-1)
    if dropout_p > 0.0 and training: attn_w = F.dropout(attn_w, p=float(dropout_p), training=True)
    ctx = (attn_w @ v).permute(2, 0, 1, 3).contiguous().reshape(tgt_len, bsz, embed_dim)
    out = F.linear(ctx, out_proj_weight, out_proj_bias)
    out = out if is_batched else out.squeeze(1)
    if not need_weights: return (out, None)
    w_out = attn_w.mean(dim=1) if average_attn_weights else attn_w
    return (out, w_out if is_batched else w_out.squeeze(0))


# 2. NN Layers (`FractionalMaxPool2d`, `FractionalMaxPool3d`, `RReLU`, `Threshold`)

class _FractionalMaxPoolBase(nn.Module):
    _ndim: int = 2
    def __init__(self, kernel_size: int | Sequence[int], output_size: int | Sequence[int] | None = None,
                 output_ratio: float | Sequence[float] | None = None, return_indices: bool = False, _random_samples: Tensor | None = None) -> None:
        self.kernel_size, self.output_size, self.output_ratio = kernel_size, output_size, output_ratio
        self.return_indices, self._random_samples = bool(return_indices), _random_samples
    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return _frac_max_pool_w14(self._ndim, input, self.kernel_size, self.output_size, self.output_ratio, self.return_indices, self._random_samples)

class FractionalMaxPool2d(_FractionalMaxPoolBase): _ndim = 2
class FractionalMaxPool3d(_FractionalMaxPoolBase): _ndim = 3

class RReLU(nn.Module):
    def __init__(self, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, inplace: bool = False, *, seed: int | None = None) -> None:
        self.lower, self.upper, self.inplace, self._gen = float(lower), float(upper), bool(inplace), (None if seed is None else Generator(seed))
    def forward(self, input: Tensor) -> Tensor:
        return _rrelu(input, lower=self.lower, upper=self.upper, training=self.training, inplace=self.inplace, generator=self._gen)

class Threshold(nn.Module):
    def __init__(self, threshold: float, value: float, inplace: bool = False) -> None:
        self.threshold, self.value, self.inplace = float(threshold), float(value), bool(inplace)
    def forward(self, input: Tensor) -> Tensor:
        return _threshold(input, self.threshold, self.value, inplace=self.inplace)


# 3. Special Functions, Optimizer Swapping, Constraints & Distribution Utils

def _huber_args(input: Any, target: Any, delta: float | None, op: str) -> tuple[Tensor, float]:
    if not isinstance(input, Tensor) and isinstance(target, Tensor): r, d = target, float(input)
    elif isinstance(target, Tensor): r, d = input - target, 1.0 if delta is None else float(delta)
    else: r, d = input, float(1.0 if (target is None and delta is None) else (delta if delta is not None else target))
    if not math.isfinite(d) or d <= 0.0:
        raise _ffi.FireError(f"{op} requires finite delta > 0, got {d}", code="INVALID_ARGUMENT")
    return (r, d)

def _huber_loss_special(input: Tensor, target: Tensor | float | None = None, delta: float | None = None) -> Tensor:
    r, d = _huber_args(input, target, delta, "huber_loss")
    abs_r = r.abs()
    return ops.where(abs_r <= d, 0.5 * (r * r), d * (abs_r - 0.5 * d))

def _pseudo_huber_loss(input: Tensor, target: Tensor | float | None = None, delta: float | None = None) -> Tensor:
    r, d = _huber_args(input, target, delta, "pseudo_huber_loss")
    s = r / d
    return (d * d) * ((s * s + 1.0).sqrt() - 1.0)

def swap_tensors(t1: Tensor, t2: Tensor) -> None:
    if not isinstance(t1, Tensor) or not isinstance(t2, Tensor):
        raise _ffi.FireError("swap_tensors() expects two Tensor arguments", code="INVALID_ARGUMENT")
    if (t1.requires_grad and not t1.is_leaf) or (t2.requires_grad and not t2.is_leaf):
        raise _ffi.FireError("swap_tensors() requires leaf tensors when requires_grad=True", code="INVALID_ARGUMENT")
    if t1 is not t2: t1._handle, t2._handle = t2._handle, t1._handle

def swap_in_optimizer_params_and_state(
    optimizer: Any,
    new_params: Mapping[Any, Tensor] | Sequence[tuple[Tensor, Tensor]] | Iterable[Tensor],
    new_state: Mapping[Any, Mapping[str, Any]] | Sequence[tuple[Any, Mapping[str, Any]]] | None = None,
) -> Any:
    old_p = [p for g in getattr(optimizer, "param_groups", ()) for p in g.get("params", ())]
    by_id = {id(p): p for p in old_p}
    pairs: list[tuple[Tensor, Tensor]] = []
    if isinstance(new_params, Mapping):
        for k, v in new_params.items():
            if isinstance(k, Tensor): old_t = k
            elif isinstance(k, int) and not isinstance(k, bool) and k in by_id: old_t = by_id[k]
            elif isinstance(k, int) and not isinstance(k, bool) and 0 <= k < len(old_p): old_t = old_p[k]
            else: raise _ffi.FireError(f"Unknown parameter key {k!r}", code="INVALID_ARGUMENT")
            pairs.append((old_t, v))
    else:
        items = list(new_params)
        if items and isinstance(items[0], tuple) and len(items[0]) == 2:
            for item in items:
                if not (isinstance(item, tuple) and len(item) == 2):
                    raise _ffi.FireError("Expected (old_param, new_param) 2-tuples", code="INVALID_ARGUMENT")
                pairs.append((item[0], item[1]))
        else:
            if len(old_p) != len(items):
                raise _ffi.FireError(f"Expected {len(old_p)} replacement params, got {len(items)}", code="INVALID_ARGUMENT")
            pairs = list(zip(old_p, items))
    for old_t, new_t in pairs: swap_tensors(old_t, new_t)
    if new_state is not None:
        st_map = getattr(optimizer, "state", None)
        if st_map is None: st_map = getattr(optimizer, "_state", None)
        if st_map is None: st_map = {}; setattr(optimizer, "state", st_map)
        st_items = new_state.items() if isinstance(new_state, Mapping) else new_state
        for pkey, updates in st_items:
            k_norm = id(pkey) if isinstance(pkey, Tensor) else pkey
            entry = st_map.setdefault(k_norm, {})
            for k, v in updates.items():
                if k in entry and isinstance(entry[k], Tensor) and isinstance(v, Tensor): swap_tensors(entry[k], v)
                else: entry[k] = v
    return optimizer


class _HalfOpenInterval(DT._Interval):
    def check(self, value: Tensor) -> Tensor: return (value >= self.lower_bound).logical_and(value < self.upper_bound)

class _LowerTriangular(DT.Constraint):
    event_dim = 2
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 2: raise _ffi.FireError(f"lower_triangular expects rank >= 2, got {value.shape}", code="SHAPE_MISMATCH")
        return factories.zeros(value.shape[:-2], dtype="bool", device=str(value.device)) if value.shape[-2] != value.shape[-1] else (value.tril(0) == value).all(dim=-1).all(dim=-1)

class _Symmetric(DT.Constraint):
    event_dim = 2
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 2: raise _ffi.FireError(f"symmetric expects rank >= 2, got {value.shape}", code="SHAPE_MISMATCH")
        if value.shape[-2] != value.shape[-1]: return factories.zeros(value.shape[:-2], dtype="bool", device=str(value.device))
        fv = value if str(value.dtype) in ("f16", "bf16", "f32", "f64") else value.to("f64")
        vt = fv.transpose(-2, -1)
        return (abs(fv - vt) <= (abs(vt) * 1e-5 + 1e-6)).all(dim=-1).all(dim=-1).logical_and(fv.isfinite().all(dim=-1).all(dim=-1))

class _PositiveSemidefinite(_Symmetric):
    def check(self, value: Tensor) -> Tensor:
        sym = super().check(value)
        if value.shape[-2] != value.shape[-1]: return sym
        return sym.logical_and((linalg.eigvalsh(value if str(value.dtype) in ("f32", "f64") else value.to("f64")) >= 0.0).all(dim=-1))

class _IntegerGreaterThan(DT.Constraint):
    is_discrete = True
    def __init__(self, lower_bound: int) -> None: self.lower_bound = int(lower_bound)
    def check(self, value: Tensor) -> Tensor:
        ge = value >= self.lower_bound
        return ge.logical_and(value.floor() == value).logical_and(value.isinf().logical_not()) if str(value.dtype) in ("f16", "bf16", "f32", "f64") else ge

class _OneHot(DT.Constraint):
    is_discrete, event_dim = True, 1
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 1: raise _ffi.FireError(f"one_hot expects rank >= 1, got {value.shape}", code="SHAPE_MISMATCH")
        return (value == 0).logical_or(value == 1).all(dim=-1).logical_and(value.sum(dim=-1) == 1)

class _Multinomial(DT.Constraint):
    is_discrete, event_dim = True, 1
    def __init__(self, upper_bound: int) -> None: self.upper_bound = _ffi.check_size_t(upper_bound, "upper_bound")
    def check(self, value: Tensor) -> Tensor:
        if value.ndim < 1: raise _ffi.FireError(f"multinomial expects rank >= 1, got {value.shape}", code="SHAPE_MISMATCH")
        return (value >= 0).all(dim=-1).logical_and(value.sum(dim=-1) <= self.upper_bound)

class _Dependent(DT.Constraint):
    def __init__(self, *, is_discrete: Any = NotImplemented, event_dim: Any = NotImplemented) -> None:
        self._is_discrete, self._event_dim = is_discrete, event_dim
    @property
    def is_discrete(self) -> bool:  # type: ignore[override]
        if self._is_discrete is NotImplemented: raise NotImplementedError(".is_discrete cannot be determined statically")
        return bool(self._is_discrete)
    @property
    def event_dim(self) -> int:  # type: ignore[override]
        if self._event_dim is NotImplemented: raise NotImplementedError(".event_dim cannot be determined statically")
        return int(self._event_dim)
    def __call__(self, *, is_discrete: Any = NotImplemented, event_dim: Any = NotImplemented) -> _Dependent:
        return _Dependent(is_discrete=self._is_discrete if is_discrete is NotImplemented else is_discrete,
                          event_dim=self._event_dim if event_dim is NotImplemented else event_dim)
    def check(self, value: Tensor) -> Tensor: raise ValueError("Cannot determine validity of dependent constraint")


def _tril_flat_indices(n: int, d: int) -> list[int]:
    return [r * n + c for r in range(n) for c in range(n) if c <= r + d]

def tril_matrix_to_vec(mat: Tensor, diag: int = 0) -> Tensor:
    if mat.ndim < 2 or mat.shape[-1] != mat.shape[-2]:
        raise _ffi.FireError(f"tril_matrix_to_vec requires square [..., N, N], got {mat.shape}", code="SHAPE_MISMATCH")
    n, d = int(mat.shape[-1]), int(operator.index(diag))
    if d < -n or d >= n: raise _ffi.FireError(f"diag ({d}) provided is outside [{-n}, {n - 1}].", code="INVALID_ARGUMENT")
    idx_list, batch = _tril_flat_indices(n, d), mat.shape[:-2]
    if not idx_list or mat.numel == 0:
        return factories.zeros((*batch, len(idx_list)), dtype=str(mat.dtype), device=str(mat.device))
    return mat.reshape(*batch, n * n).index_select(-1, factories.tensor(idx_list, dtype="i64", device=str(mat.device)))

def vec_to_tril_matrix(vec: Tensor, diag: int = 0) -> Tensor:
    if vec.ndim < 1: raise _ffi.FireError(f"vec_to_tril_matrix requires ndim >= 1, got {vec.shape}", code="SHAPE_MISMATCH")
    vlen, d = int(vec.shape[-1]), int(operator.index(diag))
    disc = (1 + 2 * d) ** 2 + 8 * vlen + 4 * abs(d) * (d + 1)
    root = math.isqrt(disc) if disc >= 0 else -1
    n = (root - (1 + 2 * d)) // 2 if (disc >= 0 and root * root == disc and (root - (1 + 2 * d)) % 2 == 0) else -1
    idx_list = _tril_flat_indices(n, d) if n >= 0 else []
    if n < 0 or len(idx_list) != vlen:
        raise _ffi.FireError(f"Last dim {vlen} cannot form a tril matrix for diag={d}", code="INVALID_ARGUMENT")
    batch = vec.shape[:-1]
    if n == 0 or vec.numel == 0:
        return factories.zeros((*batch, n, n), dtype=str(vec.dtype), device=str(vec.device))
    idx = factories.tensor(idx_list, dtype="i64", device=str(vec.device))
    if batch: idx = idx.reshape((1,) * len(batch) + (vlen,)).expand(*batch, vlen)
    return factories.zeros((*batch, n * n), dtype=str(vec.dtype), device=str(vec.device)).scatter(-1, idx, vec).reshape(*batch, n, n)

def register_kl(type_p: type, type_q: type) -> Callable[[Callable[[Any, Any], Tensor]], Callable[[Any, Any], Tensor]]:
    if not isinstance(type_p, type) or not isinstance(type_q, type):
        raise TypeError("register_kl() requires two distribution classes")
    def _dec(fn: Callable[[Any, Any], Tensor]) -> Callable[[Any, Any], Tensor]:
        _KL_REGISTRY[(type_p, type_q)] = fn; return fn
    return _dec


def attach_functional_dist_wave14(fire_mod: Any) -> None:
    """Attaches all Wave 14 functional, nn, special, testing, optim, and distributions APIs onto `fire_mod`."""
    if getattr(fire_mod, "_wave14_func_dist_attached", False): return
    fire_mod._wave14_func_dist_attached = True
    F, dist, nn_mod, sp_mod, test_mod, opt_mod = fire_mod.nn.functional, fire_mod.distributions, fire_mod.nn, fire_mod.special, fire_mod.testing, fire_mod.optim

    def _gumbel_softmax(logits: Tensor, tau: float = 1.0, hard: bool = False, eps: float = 1e-10, dim: int = -1,
                        *, gumbels: Tensor | None = None, generator: Generator | None = None) -> Tensor:
        _ = eps; tf = float(tau)
        if not math.isfinite(tf) or tf <= 0.0: raise _ffi.FireError(f"gumbel_softmax requires finite tau > 0, got {tau}", code="INVALID_ARGUMENT")
        return dist.gumbel_softmax(logits, tau=tf, hard=bool(hard), dim=int(dim), gumbels=gumbels, generator=generator)

    _bind(F, {
        "gumbel_softmax": _gumbel_softmax, "scaled_mm": fp8.scaled_mm, "multi_head_attention_forward": _multi_head_attention_forward,
        "fractional_max_pool2d": _fractional_max_pool2d, "fractional_max_pool2d_with_indices": _fractional_max_pool2d_with_indices,
        "fractional_max_pool3d": _fractional_max_pool3d, "fractional_max_pool3d_with_indices": _fractional_max_pool3d_with_indices,
        "conv_tbc": _conv_tbc, "rrelu": _rrelu, "rrelu_": _rrelu_, "threshold": _threshold, "threshold_": _threshold_,
        "relu_": lambda input: input.relu_(), "silu_": lambda input: input.silu_(),
        **{f"{n}_": (lambda fn, nm: lambda input, *a, **kw: _apply_inplace(input, f"{nm}_", lambda: fn(input, *a, **kw)))(getattr(F, n), n)
           for n in ("leaky_relu", "elu", "selu", "celu", "hardswish", "hardsigmoid", "hardtanh")},
    })
    _bind(fire_mod, {"conv_tbc": _conv_tbc}, overwrite=False)
    _bind(nn_mod, {"FractionalMaxPool2d": FractionalMaxPool2d, "FractionalMaxPool3d": FractionalMaxPool3d, "RReLU": RReLU, "Threshold": Threshold})
    _bind(sp_mod, {"huber_loss": _huber_loss_special, "pseudo_huber_loss": _pseudo_huber_loss}, overwrite=False)

    def _assert_allclose(actual: Any, expected: Any, rtol: float | None = None, atol: float | None = None, equal_nan: bool = True, msg: str = "", **kwargs: Any) -> None:
        a = actual if isinstance(actual, Tensor) else factories.tensor(actual)
        e = expected if isinstance(expected, Tensor) else factories.tensor(expected, dtype=a.dtype, device=a.device)
        dr, da = _LEGACY_TOLS.get(str(a.dtype), (0.0, 0.0))
        test_mod.assert_close(a, e, rtol=dr if rtol is None else float(rtol), atol=da if atol is None else float(atol),
                              equal_nan=bool(equal_nan), msg=msg or None, **{"check_device": True, "check_dtype": False, "check_stride": False, **kwargs})
    _bind(test_mod, {"assert_allclose": _assert_allclose})
    _bind(opt_mod, {"swap_tensors": swap_tensors, "swap_in_optimizer_params_and_state": swap_in_optimizer_params_and_state})
    if hasattr(fire_mod, "utils"): fire_mod.utils.swap_tensors = swap_tensors

    orig_kl = dist.kl_divergence
    def _kl_dispatch(p: Any, q: Any) -> Tensor:
        for tp in type(p).__mro__:
            for tq in type(q).__mro__:
                if (tp, tq) in _KL_REGISTRY: return _KL_REGISTRY[(tp, tq)](p, q)
        if getattr(p, "_handle", 0) and getattr(q, "_handle", 0): return orig_kl(p, q)
        raise NotImplementedError(f"No KL divergence registered for ({type(p).__name__}, {type(q).__name__})")

    dist._KL_REGISTRY = _KL_REGISTRY
    cn = getattr(dist, "constraints", None) or ModuleType("fire.distributions.constraints")
    _bind(cn, {
        "nonnegative": DT.greater_than_eq(0.0), "half_open_interval": _HalfOpenInterval, "lower_triangular": _LowerTriangular(),
        "symmetric": _Symmetric(), "positive_semidefinite": _PositiveSemidefinite(), "positive_integer": _IntegerGreaterThan(1),
        "integer_greater_than": _IntegerGreaterThan, "one_hot": _OneHot(), "multinomial": _Multinomial, "dependent": _Dependent(),
    })
    sys.modules["fire.distributions.constraints"] = cn
    utils_mod = getattr(dist, "utils", None) or ModuleType("fire.distributions.utils")
    utils_mod.tril_matrix_to_vec, utils_mod.vec_to_tril_matrix = tril_matrix_to_vec, vec_to_tril_matrix  # type: ignore[attr-defined]
    sys.modules["fire.distributions.utils"] = utils_mod
    _bind(dist, {
        "register_kl": register_kl, "kl_divergence": _kl_dispatch, "tril_matrix_to_vec": tril_matrix_to_vec,
        "vec_to_tril_matrix": vec_to_tril_matrix, "transform_to": DT.transform_to, "biject_to": DT.biject_to,
        "constraints": cn, "utils": utils_mod,
    })


__all__ = [
    "FractionalMaxPool2d", "FractionalMaxPool3d", "RReLU", "Threshold",
    "attach_functional_dist_wave14", "register_kl", "swap_in_optimizer_params_and_state",
    "swap_tensors", "tril_matrix_to_vec", "vec_to_tril_matrix",
]
