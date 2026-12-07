"""PyTorch-compatible `fire.nn.attention` (`SDPBackend`, `sdpa_kernel`) and `flex_attention`."""

from __future__ import annotations

from ctypes import byref, c_uint64
from enum import Enum
import math
import sys
import threading
from typing import Any, Callable, Iterable

from . import _ffi, memory, ops, ops_math_surface, types_surface
from .tensor import Tensor, arange, full, zeros, zeros_like


class SDPBackend(Enum):
    """Scaled dot-product attention backend selector matching `torch.nn.attention.SDPBackend`."""

    ERROR = -1
    MATH = 0
    FLASH_ATTENTION = 1
    EFFICIENT_ATTENTION = 2
    CUDNN_ATTENTION = 3
    OVERRIDEABLE = 4


_DEFAULT_SDP_BACKENDS: tuple[SDPBackend, ...] = (
    SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.CUDNN_ATTENTION, SDPBackend.MATH, SDPBackend.OVERRIDEABLE,
)
_SDP_TLS = threading.local()


def _sdp_stack() -> list[tuple[tuple[SDPBackend, ...], bool]]:
    stack: list[tuple[tuple[SDPBackend, ...], bool]] | None = getattr(_SDP_TLS, "stack", None)
    if stack is None:
        stack = []
        _SDP_TLS.stack = stack
    return stack


def current_sdpa_backends() -> tuple[SDPBackend, ...]:
    """Returns the active thread-local SDPA backend tuple."""
    stack = _sdp_stack()
    return stack[-1][0] if stack else _DEFAULT_SDP_BACKENDS


class sdpa_kernel:
    """Context manager controlling enabled SDPA backends (`torch.nn.attention.sdpa_kernel`)."""

    def __init__(self, backends: SDPBackend | Iterable[SDPBackend], set_priority: bool = False) -> None:
        items = (backends,) if isinstance(backends, SDPBackend) else tuple(backends)
        if any(not isinstance(b, SDPBackend) for b in items):
            raise _ffi.FireError("sdpa_kernel expects SDPBackend values", code="INVALID_ARGUMENT")
        self.backends: tuple[SDPBackend, ...] = items
        self.set_priority: bool = bool(set_priority)

    def __enter__(self) -> sdpa_kernel:
        _sdp_stack().append((self.backends, self.set_priority))
        return self

    def __exit__(self, *args: Any) -> None:
        stack = _sdp_stack()
        if stack:
            stack.pop()


_SCORE_MOD_MAP: dict[str, int] = {
    "noop": 0, "none": 0, "identity": 0, "causal": 1,
    "sliding_window": 2, "slidingwindow": 2, "window": 2, "alibi": 3, "softcap": 4,
    "softcap_causal": 5, "softcapcausal": 5, "causal_softcap": 5,
    "document_mask": 6, "documentmask": 6, "document": 6, "doc_mask": 6,
    "bias_tensor": 7, "biastensor": 7, "bias": 7,
}


def _parse_block_size(block_size: int | tuple[int, int] | list[int]) -> tuple[int, int]:
    if isinstance(block_size, int) and not isinstance(block_size, bool):
        bq = bkv = int(block_size)
    elif isinstance(block_size, (tuple, list)) and len(block_size) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in block_size):
        bq, bkv = int(block_size[0]), int(block_size[1])
    else:
        raise _ffi.FireError(f"Invalid block_size {block_size!r}", code="INVALID_ARGUMENT")
    if bq <= 0 or bkv <= 0:
        raise _ffi.FireError(f"block_size must be positive, got ({bq}, {bkv})", code="INVALID_ARGUMENT")
    return (bq, bkv)


def _parse_dim(val: int | None, name: str, *, allow_none: bool = False) -> int:
    if val is None and allow_none:
        return 1
    if isinstance(val, bool) or not isinstance(val, int) or val < 0: raise _ffi.FireError(f"{name} must be a non-negative int, got {val!r}", code="INVALID_ARGUMENT")
    return int(val)

def _resolve_score_mod_code(
    kind: str | int | None, *, softcap: float | None, window_size: int | None,
    doc_ids: Tensor | None, alibi_slopes: Tensor | None, bias: Tensor | None,
) -> int:
    if kind is not None:
        if isinstance(kind, int) and not isinstance(kind, bool) and 0 <= kind <= 7: return int(kind)
        if isinstance(kind, str) and kind.strip().lower() in _SCORE_MOD_MAP: return _SCORE_MOD_MAP[kind.strip().lower()]
        raise _ffi.FireError(f"Unknown score_mod_kind {kind!r}", code="INVALID_ARGUMENT")
    if bias is not None: return 7
    if doc_ids is not None: return 6
    if alibi_slopes is not None: return 3
    if softcap is not None: return 4
    return 2 if window_size is not None else 0

def _free_block_mask(handle: int, _ffi_mod: Any = _ffi, _is_fin: Callable[[], bool] = sys.is_finalizing) -> None:
    if handle and not _is_fin():
        try: _ffi_mod.get_lib().fire_w14_flex_block_mask_free(handle)
        except Exception: pass


class BlockMask:
    """Block-sparse attention mask backed by native `fire_w14_flex_block_mask_*` handles."""

    __slots__ = (
        "_handle", "_device", "mask_mod", "_kv_num_blocks",
        "_kv_indices", "_full_kv_num_blocks", "_full_kv_indices", "_meta",
    )

    def __init__(
        self, handle: int, *, mask_mod: Callable[..., Any] | None = None, device: str = "cpu",
        kv_num_blocks: Tensor | None = None, kv_indices: Tensor | None = None,
        full_kv_num_blocks: Tensor | None = None, full_kv_indices: Tensor | None = None,
    ) -> None:
        self._handle: int = _ffi.check_handle(handle)
        self._device: str = str(types_surface.normalize_device(device))
        self.mask_mod: Callable[..., Any] | None = mask_mod
        self._kv_num_blocks, self._kv_indices = kv_num_blocks, kv_indices
        self._full_kv_num_blocks, self._full_kv_indices = full_kv_num_blocks, full_kv_indices
        self._meta: dict[str, Any] = _ffi.take_json_string(_ffi.get_lib().fire_w14_flex_block_mask_info_json(self._handle))

    def __del__(self, _free: Callable[[int], None] = _free_block_mask) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            _free(h)

    @property
    def handle(self) -> int: return self._handle
    @property
    def device(self) -> str: return self._device
    @property
    def shape(self) -> tuple[int, int, int, int]: return tuple(int(d) for d in self._meta["shape"])  # type: ignore[return-value]
    @property
    def BLOCK_SIZE(self) -> tuple[int, int]: return (int(self._meta["block_size_q"]), int(self._meta["block_size_kv"]))
    @property
    def block_size(self) -> tuple[int, int]: return self.BLOCK_SIZE
    @property
    def num_active_blocks(self) -> int: return int(self._meta["active_blocks"])
    @property
    def total_blocks(self) -> int: return int(self._meta["total_blocks"])
    @property
    def kv_indices(self) -> Tensor | None: return self._kv_indices

    def sparsity(self) -> float: return float(self._meta["sparsity"])
    def to_tensor(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_w14_flex_block_mask_to_tensor(self._handle))
    to_dense = to_tensor

    @property
    def kv_num_blocks(self) -> Tensor:
        """Active KV blocks per query block row, shape `[B, H, Q_blocks]`, dtype `i32`."""
        if self._kv_num_blocks is not None:
            return self._kv_num_blocks
        b, h, q_len, kv_len = self.shape
        bq, bkv = self.BLOCK_SIZE
        qb, kvb = (q_len + bq - 1) // bq, (kv_len + bkv - 1) // bkv
        if qb == 0 or kvb == 0 or self._device == "meta":
            res = zeros((b, h, qb), dtype="i32", device=self._device)
        else:
            with memory.no_grad():
                df = self.to_tensor().to(dtype="f32")
                pq, pkv = qb * bq - q_len, kvb * bkv - kv_len
                if pq or pkv:
                    df = df.pad((0, pkv, 0, pq), value=0.0)
                active_blk = df.reshape(b, h, qb, bq, kvb, bkv).sum(dim=5).sum(dim=3) > 0.0
                res = active_blk.to(dtype="f32").sum(dim=-1).to(dtype="i32")
        self._kv_num_blocks = res
        return res

    @classmethod
    def from_tensor(
        cls, mask: Tensor, block_size: int | tuple[int, int] = 128,
        seq_q: int | None = None, seq_kv: int | None = None, *, mask_mod: Callable[..., Any] | None = None,
    ) -> BlockMask:
        """Constructs a `BlockMask` from a 4D `Bool` dense or coarse block mask tensor."""
        if not isinstance(mask, Tensor):
            raise _ffi.FireError(f"BlockMask.from_tensor expects Tensor, got {type(mask).__name__}", code="INVALID_ARGUMENT")
        if mask.ndim != 4:
            raise _ffi.FireError(f"BlockMask expects 4D [B, H, Q, KV] tensor, got {mask.shape}", code="SHAPE_MISMATCH")
        bq, bkv = _parse_block_size(block_size)
        sq = mask.shape[2] if seq_q is None else _parse_dim(seq_q, "seq_q")
        skv = mask.shape[3] if seq_kv is None else _parse_dim(seq_kv, "seq_kv")
        return cls(_ffi.get_lib().fire_w14_flex_block_mask_from_tensor(mask.handle, bq, bkv, sq, skv), mask_mod=mask_mod, device=mask.device)

    @classmethod
    def from_kv_blocks(
        cls, kv_num_blocks: Tensor, kv_indices: Tensor,
        full_kv_num_blocks: Tensor | None = None, full_kv_indices: Tensor | None = None,
        BLOCK_SIZE: int | tuple[int, int] = 128, mask_mod: Callable[..., Any] | None = None,
        seq_lengths: tuple[int, int] | None = None, *, compute_q_blocks: bool = True,
    ) -> BlockMask:
        """Constructs a `BlockMask` from PyTorch-style `(kv_num_blocks, kv_indices)` block tables."""
        _ = compute_q_blocks
        if not isinstance(kv_num_blocks, Tensor) or not isinstance(kv_indices, Tensor):
            raise _ffi.FireError("from_kv_blocks requires Tensor kv_num_blocks and kv_indices", code="INVALID_ARGUMENT")
        if kv_num_blocks.ndim != 3 or kv_indices.ndim != 4 or kv_num_blocks.shape != kv_indices.shape[:3]:
            raise _ffi.FireError(f"from_kv_blocks shape mismatch: {kv_num_blocks.shape} vs {kv_indices.shape}", code="SHAPE_MISMATCH")
        bq, bkv = _parse_block_size(BLOCK_SIZE)
        b, h, qb = kv_num_blocks.shape
        sq, skv = (qb * bq, kv_indices.shape[3] * bkv) if seq_lengths is None else (int(seq_lengths[0]), int(seq_lengths[1]))
        kvb, dev = (skv + bkv - 1) // bkv, kv_num_blocks.device
        if dev == "meta":
            coarse = zeros((b, h, qb, kvb), dtype="bool", device="meta")
        else:
            buf = bytearray(b * h * qb * kvb)
            pairs = [(kv_num_blocks, kv_indices)] + (
                [(full_kv_num_blocks, full_kv_indices)] if (full_kv_num_blocks is not None and full_kv_indices is not None) else []
            )
            for num_t, idx_t in pairs:
                nums, idxs, lim = num_t.to(device="cpu").tolist(), idx_t.to(device="cpu").tolist(), idx_t.shape[3]
                for bi in range(b):
                    for hi in range(h):
                        for qbi in range(qb):
                            cnt = int(nums[bi][hi][qbi])
                            if cnt < 0 or cnt > lim:
                                raise _ffi.FireError(f"kv_num_blocks count {cnt} out of range [0, {lim}]", code="OUT_OF_BOUNDS")
                            base, row = ((bi * h + hi) * qb + qbi) * kvb, idxs[bi][hi][qbi]
                            for j in range(cnt):
                                kbi = int(row[j])
                                if kbi < 0 or kbi >= kvb:
                                    raise _ffi.FireError(f"kv_indices entry {kbi} out of range [0, {kvb})", code="OUT_OF_BOUNDS")
                                buf[base + kbi] = 1
            coarse = Tensor.from_bytes(bytes(buf), (b, h, qb, kvb), dtype="bool", device=dev)
        bm_h = _ffi.get_lib().fire_w14_flex_block_mask_from_tensor(coarse.handle, bq, bkv, sq, skv)
        return cls(
            bm_h, mask_mod=mask_mod, device=dev, kv_num_blocks=kv_num_blocks, kv_indices=kv_indices,
            full_kv_num_blocks=full_kv_num_blocks, full_kv_indices=full_kv_indices,
        )

    def __repr__(self) -> str:
        return f"BlockMask(shape={self.shape}, BLOCK_SIZE={self.BLOCK_SIZE}, sparsity={self.sparsity():.4f}, active_blocks={self.num_active_blocks}/{self.total_blocks})"


def _index_grids(b: int, h: int, q: int, kv: int, dev: str) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        arange(0, b, dtype="i64", device=dev).reshape(b, 1, 1, 1),
        arange(0, h, dtype="i64", device=dev).reshape(1, h, 1, 1),
        arange(0, q, dtype="i64", device=dev).reshape(1, 1, q, 1),
        arange(0, kv, dtype="i64", device=dev).reshape(1, 1, 1, kv),
    )


def create_mask(
    mod_fn: Callable[..., Any], B: int | None, H: int | None, Q_LEN: int, KV_LEN: int, device: Any = "cpu",
) -> Tensor:
    """Evaluates `mod_fn(b, h, q_idx, kv_idx)` into a dense `Bool [B, H, Q_LEN, KV_LEN]` mask."""
    if not callable(mod_fn):
        raise _ffi.FireError(f"create_mask expects callable mod_fn, got {type(mod_fn).__name__}", code="INVALID_ARGUMENT")
    b, h = _parse_dim(B, "B", allow_none=True), _parse_dim(H, "H", allow_none=True)
    q, kv, dev = _parse_dim(Q_LEN, "Q_LEN"), _parse_dim(KV_LEN, "KV_LEN"), str(types_surface.normalize_device(device))
    if dev == "meta" or 0 in (b, h, q, kv):
        return zeros((b, h, q, kv), dtype="bool", device=dev)
    with memory.no_grad():
        try:
            res = mod_fn(*_index_grids(b, h, q, kv, dev))
            if isinstance(res, bool):
                return full((b, h, q, kv), res, dtype="bool", device=dev)
            if isinstance(res, Tensor):
                return (res if res.dtype == "bool" else res.to(dtype="bool")).expand(b, h, q, kv).contiguous()
        except (TypeError, ValueError, IndexError, RuntimeError, AttributeError):
            pass
        vals = bytes(1 if bool(mod_fn(bi, hi, qi, kj)) else 0 for bi in range(b) for hi in range(h) for qi in range(q) for kj in range(kv))
        return Tensor.from_bytes(vals, (b, h, q, kv), dtype="bool", device=dev)


def create_block_mask(
    mask_mod: Callable[..., Any], B: int | None, H: int | None, Q_LEN: int, KV_LEN: int,
    device: Any = "cpu", BLOCK_SIZE: int | tuple[int, int] = 128, _compile: bool = False,
) -> BlockMask:
    """Evaluates `mask_mod(b, h, q_idx, kv_idx)` and wraps the result in a native `BlockMask`."""
    _ = _compile
    dense = create_mask(mask_mod, B, H, Q_LEN, KV_LEN, device=device)
    return BlockMask.from_tensor(dense, block_size=BLOCK_SIZE, seq_q=int(Q_LEN), seq_kv=int(KV_LEN), mask_mod=mask_mod)


def create_causal_block_mask(
    batch: int, heads: int, seq_q: int, seq_kv: int | None = None,
    block_size: int | tuple[int, int] = 128, device: Any = "cpu",
) -> BlockMask:
    """Builds a native causal (`kv_idx <= q_idx`) `BlockMask` directly in Rust."""
    b, h, sq = _parse_dim(batch, "batch"), _parse_dim(heads, "heads"), _parse_dim(seq_q, "seq_q")
    skv, (bq, bkv), dev = (sq if seq_kv is None else _parse_dim(seq_kv, "seq_kv")), _parse_block_size(block_size), str(types_surface.normalize_device(device))
    return BlockMask(_ffi.get_lib().fire_w14_flex_block_mask_causal(b, h, sq, skv, bq, bkv, _ffi.parse_device(dev)), device=dev)


def create_sliding_window_block_mask(
    batch: int, heads: int, seq_q: int, seq_kv: int, window_size: int,
    block_size: int | tuple[int, int] = 128, device: Any = "cpu",
) -> BlockMask:
    """Builds a native causal sliding-window `BlockMask` directly in Rust."""
    b, h = _parse_dim(batch, "batch"), _parse_dim(heads, "heads")
    sq, skv, win = _parse_dim(seq_q, "seq_q"), _parse_dim(seq_kv, "seq_kv"), _parse_dim(window_size, "window_size")
    (bq, bkv), dev = _parse_block_size(block_size), str(types_surface.normalize_device(device))
    return BlockMask(_ffi.get_lib().fire_w14_flex_block_mask_sliding_window(b, h, sq, skv, win, bq, bkv, _ffi.parse_device(dev)), device=dev)


def create_document_block_mask(doc_ids: Tensor, causal: bool = False, block_size: int | tuple[int, int] = 128) -> BlockMask:
    """Builds a native document-packed `BlockMask` from 1D `[T]` or 2D `[B, T]` `doc_ids`."""
    if not isinstance(doc_ids, Tensor):
        raise _ffi.FireError(f"create_document_block_mask expects Tensor, got {type(doc_ids).__name__}", code="INVALID_ARGUMENT")
    bq, bkv = _parse_block_size(block_size)
    return BlockMask(_ffi.get_lib().fire_w14_flex_block_mask_document(doc_ids.handle, int(bool(causal)), bq, bkv), device=doc_ids.device)


def _apply_python_score_mod(score_mod: Callable[..., Any], scores: Tensor) -> Tensor:
    b, h, tq, tk = scores.shape
    dev = scores.device
    try:
        mod = score_mod(scores, *_index_grids(b, h, tq, tk, dev))
        if isinstance(mod, Tensor):
            mod = mod if mod.dtype == scores.dtype else mod.to(dtype=scores.dtype)
            return mod if mod.shape == scores.shape else mod.expand(*scores.shape)
        if isinstance(mod, (int, float)) and not isinstance(mod, bool):
            return full(scores.shape, float(mod), dtype=scores.dtype, device=dev)
    except (TypeError, ValueError, IndexError, RuntimeError, AttributeError):
        pass
    elems: list[Tensor] = []
    for bi in range(b):
        sb = scores.select(0, bi)
        for hi in range(h):
            sh = sb.select(0, hi)
            for qi in range(tq):
                sq = sh.select(0, qi)
                for kj in range(tk):
                    val = score_mod(sq.select(0, kj), bi, hi, qi, kj)
                    if isinstance(val, Tensor):
                        t = val if val.ndim == 0 else val.reshape(())
                        elems.append(t if t.dtype == scores.dtype else t.to(dtype=scores.dtype))
                    else:
                        elems.append(full((), float(val), dtype=scores.dtype, device=dev))
    return ops.stack(elems, dim=0).reshape(b, h, tq, tk)


def _flex_attention_python(
    q: Tensor, k: Tensor, v: Tensor, score_mod: Callable[..., Any],
    block_mask: BlockMask | None, scale: float | None, enable_gqa: bool, return_lse: bool,
) -> Tensor | tuple[Tensor, Tensor]:
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise _ffi.FireError(f"flex_attention expects 4D tensors, got {q.shape}, {k.shape}, {v.shape}", code="SHAPE_MISMATCH")
    if q.device != k.device or q.device != v.device:
        raise _ffi.FireError("flex_attention requires query, key, value on the same device", code="DEVICE_MISMATCH")
    if q.dtype != k.dtype or q.dtype != v.dtype:
        raise _ffi.FireError("flex_attention requires query, key, value with the same dtype", code="DTYPE_MISMATCH")
    (b, hq, tq, d), (kb, hkv, tk, kd), (vb, vhkv, vtk, dv) = q.shape, k.shape, v.shape
    if b != kb or b != vb or hkv != vhkv or tk != vtk or d != kd or d == 0:
        raise _ffi.FireError(f"flex_attention incompatible shapes {q.shape}, {k.shape}, {v.shape}", code="SHAPE_MISMATCH")
    if enable_gqa:
        if hkv == 0 or hq % hkv != 0:
            raise _ffi.FireError(f"flex_attention GQA requires Hq ({hq}) divisible by Hkv ({hkv})", code="SHAPE_MISMATCH")
        grp = hq // hkv
        k_exp, v_exp = (k.repeat_interleave(grp, dim=1), v.repeat_interleave(grp, dim=1)) if grp > 1 else (k, v)
    else:
        if hq != hkv:
            raise _ffi.FireError(f"flex_attention head mismatch without enable_gqa: {hq} vs {hkv}", code="SHAPE_MISMATCH")
        k_exp, v_exp = k, v

    dev, lse_dt = q.device, ("f64" if q.dtype == "f64" else "f32")
    if 0 in (b, hq, tq, tk, dv):
        out_empty = zeros((b, hq, tq, dv), dtype=q.dtype, device=dev)
        return (out_empty, full((b, hq, tq), float("-inf"), dtype=lse_dt, device=dev)) if return_lse else out_empty
    scale_val = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    if not math.isfinite(scale_val):
        raise _ffi.FireError(f"flex_attention scale must be finite, got {scale}", code="INVALID_ARGUMENT")
    mod_scores = _apply_python_score_mod(score_mod, q.matmul(k_exp.transpose(-2, -1)) * scale_val)

    with memory.no_grad():
        active = ~(mod_scores == float("-inf"))
        if block_mask is not None:
            bm_dense = block_mask.to_tensor()
            if bm_dense.device != dev:
                raise _ffi.FireError("flex_attention block_mask device mismatch", code="DEVICE_MISMATCH")
            active = active & bm_dense.expand(b, hq, tq, tk)
        row_any = active.any(dim=-1, keepdim=True)
        row_any_exp = row_any.expand(b, hq, tq, tk)
        zero_s = zeros_like(mod_scores)
        fill_val = ops.where(row_any_exp, full(mod_scores.shape, float("-inf"), dtype=mod_scores.dtype, device=dev), zero_s)

    safe_scores = ops.where(active, mod_scores, fill_val)
    out = ops.where(row_any_exp, safe_scores.softmax(dim=-1), zero_s).matmul(v_exp)
    if not return_lse:
        return out
    with memory.no_grad():
        lse_raw = ops_math_surface.logsumexp(safe_scores.to(dtype=lse_dt), dim=-1)
        lse = ops.where(row_any.squeeze(-1), lse_raw, full((b, hq, tq), float("-inf"), dtype=lse_dt, device=dev))
    return (out, lse)


def flex_attention(
    query: Tensor, key: Tensor, value: Tensor,
    score_mod: Callable[..., Any] | str | int | None = None, block_mask: BlockMask | None = None,
    scale: float | None = None, enable_gqa: bool = False, return_lse: bool = False,
    kernel_options: dict[str, Any] | None = None, *,
    score_mod_kind: str | int | None = None, softcap: float | None = None,
    window_size: int | None = None, doc_ids: Tensor | None = None,
    alibi_slopes: Tensor | None = None, bias: Tensor | None = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Differentiable FlexAttention with native C-ABI fast path and general Python `score_mod`."""
    _ = kernel_options
    if block_mask is not None and not isinstance(block_mask, BlockMask):
        raise _ffi.FireError(f"block_mask must be a BlockMask or None, got {type(block_mask).__name__}", code="INVALID_ARGUMENT")
    if score_mod is not None and score_mod_kind is None and callable(score_mod):
        return _flex_attention_python(query, key, value, score_mod, block_mask, scale, enable_gqa, return_lse)

    eff_kind = score_mod_kind if score_mod_kind is not None else score_mod
    if eff_kind is not None and not isinstance(eff_kind, (str, int)):
        raise _ffi.FireError(f"Invalid score_mod {score_mod!r}", code="INVALID_ARGUMENT")
    code = _resolve_score_mod_code(
        eff_kind, softcap=softcap, window_size=window_size, doc_ids=doc_ids, alibi_slopes=alibi_slopes, bias=bias,
    )
    has_scale, scale_val = (0, 0.0) if scale is None else (1, float(scale))
    cap_val, win_val = (0.0 if softcap is None else float(softcap)), (0 if window_size is None else int(window_size))
    bh, bmh = (0 if bias is None else bias.handle), (0 if block_mask is None else block_mask.handle)
    dh, sh = (0 if doc_ids is None else doc_ids.handle), (0 if alibi_slopes is None else alibi_slopes.handle)
    lse_h = c_uint64(0) if return_lse else None
    out_h = _ffi.check_handle(_ffi.get_lib().fire_w14_flex_attention(
        query.handle, key.handle, value.handle, code, has_scale, scale_val, cap_val, win_val,
        int(bool(enable_gqa)), bh, bmh, dh, sh, int(bool(return_lse)), None if lse_h is None else byref(lse_h),
    ))
    return (Tensor(out_h), Tensor(int(lse_h.value))) if lse_h is not None else Tensor(out_h)


__all__ = [
    "SDPBackend", "sdpa_kernel", "current_sdpa_backends", "BlockMask",
    "create_block_mask", "create_mask", "flex_attention",
    "create_causal_block_mask", "create_sliding_window_block_mask", "create_document_block_mask",
]
