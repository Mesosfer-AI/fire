"""Wave 13 long-tail `nn.Module` layers, `BufferDict`, pooling wrappers, and `Embedding` max-norm helper."""

from __future__ import annotations

from collections import namedtuple
from collections.abc import Iterable, Iterator, Mapping
import math
from typing import Any, Sequence

from . import _ffi, functional_longtail as F_lt, memory, ops
from .nn import Linear, Module, ModuleList, Sequential
from .tensor import Tensor, tensor, zeros, zeros_like

ASMoutput = namedtuple("ASMoutput", ["output", "loss"])


def _renorm_embedding_rows(weight: Tensor, indices: Tensor, max_norm: float, norm_type: float) -> None:
    """Clamps unique accessed rows of `weight` exceeding `max_norm` in-place under `no_grad`."""
    if weight.device == "meta" or indices.numel() == 0 or weight.ndim != 2 or weight.shape[1] == 0 or math.isinf(max_norm):
        return
    vocab = weight.shape[0]
    uniq = sorted({int(v) for v in (indices.reshape(-1).tolist() if indices.ndim > 0 else [indices.item()])})
    for idx in uniq:
        if idx < 0 or idx >= vocab:
            raise _ffi.FireError(f"Embedding index {idx} out of bounds for vocab size {vocab}", code="OUT_OF_BOUNDS")
    with memory.no_grad():
        uniq_t = tensor(uniq, dtype="i64", device=weight.device)
        rows = ops.index_select(weight, 0, uniq_t)
        norms = ops.vector_norm(rows, ord=float(norm_type), dim=1)
        exceed = norms > float(max_norm)
        if not bool(exceed.any().item()):
            return
        if max_norm == 0.0:
            clamped = ops.where(exceed.unsqueeze(1), zeros_like(rows), rows)
        else:
            clamped = ops.where(exceed.unsqueeze(1), rows * (float(max_norm) / (norms + 1e-7)).unsqueeze(1), rows)
        weight.index_copy_(0, uniq_t, clamped)


# ============================================================================
# Hardshrink, LinearCrossEntropyLoss & FeatureAlphaDropout
# ============================================================================

class Hardshrink(Module):
    """Hard shrinkage activation matching `torch.nn.Hardshrink`."""

    def __init__(self, lambd: float = 0.5) -> None:
        val = float(lambd)
        if math.isnan(val) or val < 0.0:
            raise _ffi.FireError(f"Hardshrink lambd must be >= 0 and non-NaN, got {lambd}", code="INVALID_ARGUMENT")
        self.lambd = val

    def forward(self, input: Tensor) -> Tensor:
        return F_lt.hardshrink(input, lambd=self.lambd)


class LinearCrossEntropyLoss(Module):
    """Memory-saving chunked `Linear + CrossEntropy` loss matching `F.linear_cross_entropy`."""

    def __init__(
        self, ignore_index: int | None = -100, reduction: str = "mean",
        label_smoothing: float = 0.0, chunk_size: int = 1024,
    ) -> None:
        red = str(reduction).strip().lower()
        if red not in ("mean", "sum", "none"):
            raise _ffi.FireError(f"LinearCrossEntropyLoss: invalid reduction '{reduction}'", code="INVALID_ARGUMENT")
        ls = float(label_smoothing)
        if not math.isfinite(ls) or ls < 0.0 or ls > 1.0:
            raise _ffi.FireError(f"LinearCrossEntropyLoss: label_smoothing must be in [0, 1], got {label_smoothing}", code="INVALID_ARGUMENT")
        cs = _ffi.check_size_t(chunk_size, "chunk_size")
        if cs < 1:
            raise _ffi.FireError(f"LinearCrossEntropyLoss: chunk_size must be >= 1, got {cs}", code="INVALID_ARGUMENT")
        self.ignore_index = None if ignore_index is None else int(ignore_index)
        self.reduction, self.label_smoothing, self.chunk_size = red, ls, cs

    def forward(
        self, input: Tensor, weight: Tensor, target: Tensor, bias: Tensor | None = None, *, linear_bias: Tensor | None = None
    ) -> Tensor:
        return F_lt.linear_cross_entropy(
            input, weight, target, bias=bias, ignore_index=self.ignore_index,
            reduction=self.reduction, label_smoothing=self.label_smoothing,
            chunk_size=self.chunk_size, linear_bias=linear_bias,
        )


class FeatureAlphaDropout(Module):
    """Channel-wise SELU alpha dropout matching `torch.nn.FeatureAlphaDropout`."""

    def __init__(self, p: float = 0.5, inplace: bool = False) -> None:
        prob = float(p)
        if not math.isfinite(prob) or prob < 0.0 or prob > 1.0:
            raise _ffi.FireError(f"FeatureAlphaDropout p must be in [0, 1], got {p}", code="INVALID_ARGUMENT")
        self.p, self.inplace = prob, bool(inplace)

    def forward(self, input: Tensor) -> Tensor:
        return F_lt.feature_alpha_dropout(input, p=self.p, training=self.training, inplace=self.inplace)


# ============================================================================
# AdaptiveLogSoftmaxWithLoss
# ============================================================================

class AdaptiveLogSoftmaxWithLoss(Module):
    """Efficient softmax approximation matching `torch.nn.AdaptiveLogSoftmaxWithLoss`."""

    def __init__(
        self, in_features: int, n_classes: int, cutoffs: Sequence[int], div_value: float = 4.0,
        head_bias: bool = False, *, device: str | None = None, dtype: str | None = None, seed: int = 0,
    ) -> None:
        in_f, n_cls, dv = int(in_features), int(n_classes), float(div_value)
        if in_f <= 0 or n_cls <= 0:
            raise _ffi.FireError(f"AdaptiveLogSoftmaxWithLoss: in_features ({in_f}) and n_classes ({n_cls}) must be > 0", code="INVALID_ARGUMENT")
        if not math.isfinite(dv) or dv <= 0.0:
            raise _ffi.FireError(f"AdaptiveLogSoftmaxWithLoss: div_value must be finite and > 0, got {div_value}", code="INVALID_ARGUMENT")
        raw_cutoffs = list(cutoffs)
        if not raw_cutoffs or not all(isinstance(c, int) and not isinstance(c, bool) for c in raw_cutoffs):
            raise _ffi.FireError("AdaptiveLogSoftmaxWithLoss: cutoffs must be a non-empty sequence of ints", code="INVALID_ARGUMENT")
        prev = 0
        for c in raw_cutoffs:
            if c <= prev or c >= n_cls:
                raise _ffi.FireError(f"AdaptiveLogSoftmaxWithLoss: cutoffs must be strictly increasing in (0, {n_cls})", code="INVALID_ARGUMENT")
            prev = c

        dev = "cpu" if device is None else str(device)
        self.in_features, self.n_classes = in_f, n_cls
        self.cutoffs = [*raw_cutoffs, n_cls]
        self.div_value, self.head_bias = dv, bool(head_bias)
        self.shortlist_size = self.cutoffs[0]
        self.n_clusters = len(self.cutoffs) - 1
        self.head_size = self.shortlist_size + self.n_clusters

        cur_seed = int(seed)
        self.head = Linear(in_f, self.head_size, bias=self.head_bias, seed=cur_seed, device=dev)
        cur_seed += 1
        tail_mods: list[Module] = []
        for i in range(self.n_clusters):
            osz = self.cutoffs[i + 1] - self.cutoffs[i]
            raw_hsz = in_f / (dv ** (i + 1))
            hsz = max(1, int(raw_hsz)) if math.isfinite(raw_hsz) and raw_hsz >= 1.0 else 1
            tail_mods.append(Sequential(
                Linear(in_f, hsz, bias=False, seed=cur_seed, device=dev),
                Linear(hsz, osz, bias=False, seed=cur_seed + 1, device=dev),
            ))
            cur_seed += 2
        self.tail = ModuleList(tail_mods)
        if dtype is not None:
            self.to(dtype=dtype)

    def _validate_input(self, x: Tensor, op: str) -> tuple[Tensor, bool]:
        if x.ndim == 1:
            if x.shape[0] != self.in_features:
                raise _ffi.FireError(f"{op}: expected 1D input [{self.in_features}], got {x.shape}", code="SHAPE_MISMATCH")
            return (x.unsqueeze(0), True)
        if x.ndim == 2:
            if x.shape[1] != self.in_features:
                raise _ffi.FireError(f"{op}: expected 2D input [N, {self.in_features}], got {x.shape}", code="SHAPE_MISMATCH")
            return (x, False)
        raise _ffi.FireError(f"{op}: expected 1D or 2D input, got {x.shape}", code="SHAPE_MISMATCH")

    def _full_log_prob(self, x2d: Tensor, head_logits: Tensor) -> Tensor:
        head_lsm = ops.log_softmax(head_logits, dim=1)
        parts: list[Tensor] = [head_lsm.narrow(1, 0, self.shortlist_size)]
        for c_idx, cluster in enumerate(self.tail):
            c_head = head_lsm.narrow(1, self.shortlist_size + c_idx, 1)
            parts.append(ops.log_softmax(cluster(x2d), dim=1) + c_head)
        return ops.cat(parts, dim=1)

    def forward(self, input: Tensor, target: Tensor) -> ASMoutput:
        x2d, unbatched = self._validate_input(input, "AdaptiveLogSoftmaxWithLoss.forward")
        n, dev = x2d.shape[0], input.device
        if (unbatched and target.ndim != 0) or (not unbatched and (target.ndim != 1 or target.shape[0] != n)):
            raise _ffi.FireError(f"AdaptiveLogSoftmaxWithLoss target shape mismatch: {target.shape}", code="SHAPE_MISMATCH")
        if n == 0:
            out0 = zeros([0], dtype=input.dtype, device=dev)
            return ASMoutput(out0, -out0.mean())
        if dev == "meta":
            h = self.head(x2d)
            out_m = zeros([n], dtype=h.dtype, device="meta")
            return ASMoutput(out_m.squeeze(0) if unbatched else out_m, zeros([], dtype=h.dtype, device="meta"))

        tgt_vals = [int(v) for v in (target.reshape(-1).tolist() if target.ndim > 0 else [target.item()])]
        head_t: list[int] = []
        c_rows: list[list[int]] = [[] for _ in range(self.n_clusters)]
        c_rels: list[list[int]] = [[] for _ in range(self.n_clusters)]
        for row_i, t in enumerate(tgt_vals):
            if t < 0 or t >= self.n_classes:
                raise _ffi.FireError(f"Target {t} out of bounds for n_classes={self.n_classes}", code="OUT_OF_BOUNDS")
            if t < self.shortlist_size:
                head_t.append(t)
            else:
                c_idx = 0
                while c_idx + 1 < self.n_clusters and t >= self.cutoffs[c_idx + 1]:
                    c_idx += 1
                head_t.append(self.shortlist_size + c_idx)
                c_rows[c_idx].append(row_i)
                c_rels[c_idx].append(t - self.cutoffs[c_idx])

        head_lsm = ops.log_softmax(self.head(x2d), dim=1)
        out_1d = ops.gather(head_lsm, 1, tensor(head_t, dtype="i64", device=dev).unsqueeze(1)).squeeze(1)
        for c_idx, cluster in enumerate(self.tail):
            rows = c_rows[c_idx]
            if not rows:
                continue
            rows_idx = tensor(rows, dtype="i64", device=dev)
            c_lsm = ops.log_softmax(cluster(ops.index_select(x2d, 0, rows_idx)), dim=1)
            c_lp = ops.gather(c_lsm, 1, tensor(c_rels[c_idx], dtype="i64", device=dev).unsqueeze(1)).squeeze(1)
            out_1d = ops.scatter_add(out_1d, 0, rows_idx, c_lp)
        return ASMoutput(out_1d.squeeze(0) if unbatched else out_1d, (-out_1d).mean())

    def log_prob(self, input: Tensor) -> Tensor:
        """Computes full normalized log-probabilities `[N, n_classes]` (or `[n_classes]` for 1D input)."""
        x2d, unbatched = self._validate_input(input, "AdaptiveLogSoftmaxWithLoss.log_prob")
        if x2d.shape[0] == 0:
            return zeros([0, self.n_classes], dtype=input.dtype, device=input.device)
        lp = self._full_log_prob(x2d, self.head(x2d))
        return lp.squeeze(0) if unbatched else lp

    def predict(self, input: Tensor) -> Tensor:
        """Returns argmax class predictions (`i64`) of shape `[N]` (or `[]` for 1D input)."""
        x2d, unbatched = self._validate_input(input, "AdaptiveLogSoftmaxWithLoss.predict")
        n, dev = x2d.shape[0], input.device
        if n == 0 or dev == "meta":
            return zeros([] if unbatched else [n], dtype="i64", device=dev)
        with memory.no_grad():
            head_logits = self.head(x2d)
            head_pred = ops.argmax(head_logits, dim=1)
            preds = [int(v) for v in head_pred.reshape(-1).tolist()]
            tail_rows = [i for i, p in enumerate(preds) if p >= self.shortlist_size]
            if not tail_rows:
                out = head_pred.to(dtype="i64")
                return out.squeeze(0) if unbatched else out
            if len(tail_rows) == n:
                out = ops.argmax(self._full_log_prob(x2d, head_logits), dim=1).to(dtype="i64")
                return out.squeeze(0) if unbatched else out
            rows_idx = tensor(tail_rows, dtype="i64", device=dev)
            sub_lp = self._full_log_prob(ops.index_select(x2d, 0, rows_idx), ops.index_select(head_logits, 0, rows_idx))
            for r_i, p in zip(tail_rows, [int(v) for v in ops.argmax(sub_lp, dim=1).reshape(-1).tolist()]):
                preds[r_i] = p
            return tensor(preds[0] if unbatched else preds, dtype="i64", device=dev)


# ============================================================================
# BufferDict Container & MaxPool/AdaptiveMaxPool Wrappers
# ============================================================================

class BufferDict(Module):
    """Ordered mapping container registering buffers into `self._buffers`, mirroring `ParameterDict`."""

    def __init__(self, buffers: Mapping[str, Tensor | None] | Iterable[tuple[str, Tensor | None]] | None = None) -> None:
        object.__setattr__(self, "_buffers", {})
        if buffers is not None:
            self.update(buffers)

    def __setitem__(self, key: str, value: Tensor | None) -> None:
        from .nn_utils_ext import Buffer
        if not isinstance(key, str) or not key or "." in key:
            raise _ffi.FireError(f"BufferDict key must be a non-empty str without '.', got {key!r}", code="INVALID_ARGUMENT")
        if value is not None and not isinstance(value, Tensor):
            raise _ffi.FireError(f"BufferDict value must be Tensor or None, got {type(value).__name__}", code="INVALID_ARGUMENT")
        self._buffers[key] = value
        if isinstance(value, Buffer) and not value.persistent:
            self.__dict__.setdefault("_non_persistent_buffers_set", set()).add(key)
        elif "_non_persistent_buffers_set" in self.__dict__:
            self.__dict__["_non_persistent_buffers_set"].discard(key)

    def __getitem__(self, key: str) -> Tensor | None: return self._buffers[key]
    def __delitem__(self, key: str) -> None:
        del self._buffers[key]
        if "_non_persistent_buffers_set" in self.__dict__: self.__dict__["_non_persistent_buffers_set"].discard(key)
    def __len__(self) -> int: return len(self._buffers)
    def __iter__(self) -> Iterator[str]: return iter(self._buffers)
    def __contains__(self, key: object) -> bool: return key in self._buffers
    def keys(self) -> Any: return self._buffers.keys()
    def values(self) -> Any: return self._buffers.values()
    def items(self) -> Any: return self._buffers.items()

    def update(self, buffers: Mapping[str, Tensor | None] | Iterable[tuple[str, Tensor | None]]) -> None:
        for k, v in (buffers.items() if isinstance(buffers, Mapping) else buffers):
            self[k] = v

    def pop(self, key: str) -> Tensor | None:
        val = self._buffers.pop(key)
        if "_non_persistent_buffers_set" in self.__dict__: self.__dict__["_non_persistent_buffers_set"].discard(key)
        return val

    def clear(self) -> None:
        self._buffers.clear()
        if "_non_persistent_buffers_set" in self.__dict__: self.__dict__["_non_persistent_buffers_set"].clear()

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]: return []

    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        return [(f"{prefix}.{k}" if prefix else k, v) for k, v in self._buffers.items() if isinstance(v, Tensor)]

    def to(self, *args: Any, device: Any = None, dtype: Any = None) -> BufferDict:
        from .nn_utils_ext import Buffer
        with memory.no_grad():
            for k, v in list(self._buffers.items()):
                if isinstance(v, Tensor):
                    moved = v.detach().to(*args, device=device, dtype=dtype)
                    self._buffers[k] = Buffer(moved, persistent=v.persistent) if isinstance(v, Buffer) else moved
        return self


class _MaxPoolNd(Module):
    _fn: Any = None

    def __init__(
        self, kernel_size: int | Sequence[int], stride: int | Sequence[int] | None = None,
        padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1,
        return_indices: bool = False, ceil_mode: bool = False,
    ) -> None:
        self.kernel_size, self.stride, self.padding, self.dilation = kernel_size, stride, padding, dilation
        self.return_indices, self.ceil_mode = bool(return_indices), bool(ceil_mode)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return type(self)._fn(
            input, self.kernel_size, stride=self.stride, padding=self.padding,
            dilation=self.dilation, ceil_mode=self.ceil_mode, return_indices=self.return_indices,
        )


class MaxPool1d(_MaxPoolNd): _fn = staticmethod(F_lt.max_pool1d)
class MaxPool2d(_MaxPoolNd): _fn = staticmethod(F_lt.max_pool2d)
class MaxPool3d(_MaxPoolNd): _fn = staticmethod(F_lt.max_pool3d)


class _AdaptiveMaxPoolNd(Module):
    _fn: Any = None

    def __init__(self, output_size: int | Sequence[int | None], return_indices: bool = False) -> None:
        self.output_size, self.return_indices = output_size, bool(return_indices)

    def forward(self, input: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        return type(self)._fn(input, self.output_size, return_indices=self.return_indices)


class AdaptiveMaxPool1d(_AdaptiveMaxPoolNd): _fn = staticmethod(F_lt.adaptive_max_pool1d)
class AdaptiveMaxPool2d(_AdaptiveMaxPoolNd): _fn = staticmethod(F_lt.adaptive_max_pool2d)
class AdaptiveMaxPool3d(_AdaptiveMaxPoolNd): _fn = staticmethod(F_lt.adaptive_max_pool3d)


__all__ = [
    "ASMoutput", "Hardshrink", "LinearCrossEntropyLoss", "AdaptiveLogSoftmaxWithLoss",
    "FeatureAlphaDropout", "BufferDict",
    "MaxPool1d", "MaxPool2d", "MaxPool3d", "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
]
