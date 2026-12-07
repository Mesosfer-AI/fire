"""Wave 14 `Tensor` memory-format, storage/layout mutators, `UntypedStorage`, and drop-in methods."""

from __future__ import annotations

import operator
from typing import Any, Sequence

from . import (
    _ffi, _tensor_surface, factories, linalg, memory, ops,
    ops_math_surface, ops_stats_scatter, special, types_surface,
)
from ._top_level_wave14 import UntypedStorage

_UNSET: Any = object()
_MASK64: int = 0xFFFFFFFFFFFFFFFF
_SPLITMIX_INC: int = 0x9E3779B97F4A7C15
_MEMORY_FORMAT_CODES: dict[str, int] = {
    "contiguous_format": 0, "contiguous": 0, "nchw": 0, "ncdhw": 0,
    "preserve_format": 1, "preserve": 1,
    "channels_last": 2, "channelslast": 2, "nhwc": 2,
    "channels_last_3d": 3, "channelslast3d": 3, "ndhwc": 3,
}


def parse_memory_format(fmt: Any) -> int:
    """Parses a Fire/PyTorch `memory_format` object, string, or code into `0..=3`."""
    if isinstance(fmt, bool):
        raise _ffi.FireError(f"Invalid memory_format: {fmt!r}", code="INVALID_ARGUMENT")
    if isinstance(fmt, int):
        if 0 <= fmt <= 3:
            return int(fmt)
        raise _ffi.FireError(f"Unknown memory_format code: {fmt}", code="INVALID_ARGUMENT")
    for attr in ("code", "_code", "value"):
        val = getattr(fmt, attr, None)
        if isinstance(val, int) and not isinstance(val, bool) and 0 <= val <= 3:
            return int(val)
    raw = str(fmt).strip().lower()
    for prefix in ("fire.", "torch."):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    if raw in _MEMORY_FORMAT_CODES:
        return _MEMORY_FORMAT_CODES[raw]
    name_attr = getattr(fmt, "name", None)
    if isinstance(name_attr, str) and name_attr.strip().lower() in _MEMORY_FORMAT_CODES:
        return _MEMORY_FORMAT_CODES[name_attr.strip().lower()]
    raise _ffi.FireError(
        f"Unknown memory_format '{fmt}' (expected contiguous_format, preserve_format, channels_last, or channels_last_3d)",
        code="INVALID_ARGUMENT",
    )


def _splitmix64_mix(state: int) -> int:
    z = state & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _extract_seed(generator: Any) -> tuple[int, int, int | None]:
    if generator is None:
        return (0, 0, None)
    if hasattr(generator, "get_state") and hasattr(generator, "set_state"):
        nxt = (int(generator.get_state()) + _SPLITMIX_INC) & _MASK64
        return (_splitmix64_mix(nxt), 1, nxt)
    raise _ffi.FireError(f"Expected fire.Generator or None, got {type(generator).__name__}", code="INVALID_ARGUMENT")


def _check_nonneg_seq(vals: Any, name: str) -> list[int]:
    if isinstance(vals, (str, bytes, bytearray)) or not isinstance(vals, Sequence):
        raise _ffi.FireError(f"'{name}' must be a sequence of non-negative ints", code="INVALID_ARGUMENT")
    return [_ffi.check_size_t(v, name) for v in vals]


def _check_strided_pair(size: Sequence[int], stride: Sequence[int], op: str) -> tuple[Any, Any, int]:
    sz, st = _check_nonneg_seq(size, "size"), _check_nonneg_seq(stride, "stride")
    if len(sz) != len(st):
        raise _ffi.FireError(f"{op}(): size len ({len(sz)}) != stride len ({len(st)})", code="INVALID_ARGUMENT")
    sz_arr, rank = _ffi.shape_array(sz)
    return (sz_arr, _ffi.shape_array(st)[0], rank)


def _channels_last_strides(dims: list[int], fmt_code: int) -> list[int]:
    if fmt_code == 2:
        if len(dims) != 4:
            raise _ffi.FireError(f"channels_last requires 4D shape, got rank {len(dims)}", code="INVALID_ARGUMENT")
        _, c, h, w = dims
        return [c * h * w, 1, w * c, c]
    if len(dims) != 5:
        raise _ffi.FireError(f"channels_last_3d requires 5D shape, got rank {len(dims)}", code="INVALID_ARGUMENT")
    _, c, d, h, w = dims
    return [c * d * h * w, 1, h * w * c, w * c, c]


def _make_untyped_storage(t: Any) -> UntypedStorage:
    return UntypedStorage._from_tensor(t)


def _is_contiguous_impl(t: Any, memory_format: Any = None) -> bool:
    if memory_format is None:
        return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_is_contiguous(t._handle)))
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_w14_tensor_is_contiguous_format(t._handle, parse_memory_format(memory_format))))


class _CallableContiguous(int):
    """`int` truth-value proxy preserving legacy `t.is_contiguous` while supporting `t.is_contiguous(memory_format=...)`."""

    def __new__(cls, val: bool, tensor: Any) -> _CallableContiguous:
        obj = super().__new__(cls, 1 if val else 0)
        obj._tensor = tensor
        return obj

    def __call__(self, memory_format: Any = None) -> bool: return _is_contiguous_impl(self._tensor, memory_format)
    def __repr__(self) -> str: return "True" if int(self) else "False"


class _ContiguousDescriptor:
    """Descriptor exposing `is_contiguous` as both a legacy boolean property and a PyTorch method."""

    __slots__ = ()

    def __get__(self, inst: Any, owner: Any = None) -> Any:
        return self if inst is None else _CallableContiguous(_is_contiguous_impl(inst, None), inst)

    def __call__(self, inst: Any, memory_format: Any = None) -> bool:
        return _is_contiguous_impl(inst, memory_format)


def _suggest_cl_format(t: Any) -> int:
    dims, st = t.shape, t.strides
    order = (1, 3, 2, 0) if len(dims) == 4 else ((1, 4, 3, 2, 0) if len(dims) == 5 else ())
    if not order or st[1] == 0: return 0
    m = 0
    for d in order:
        if dims[d] == 0 or st[d] < m or (d == 0 and m == st[1]): return 0
        m = st[d] * dims[d] if dims[d] > 1 else st[d]
    return 2 if len(dims) == 4 else 3


def attach_tensor_wave14(Tensor: Any) -> None:
    """Attaches Wave 14 memory-format, storage/layout mutators, and drop-in methods onto `Tensor`."""
    if getattr(Tensor, "_wave14_attached", False):
        return
    Tensor._wave14_attached = True
    orig_to, orig_contiguous = Tensor.to, Tensor.contiguous

    # 1. Enhanced MemoryFormat support for `to`, `contiguous`, `is_contiguous`, and `__deepcopy__`
    def _deepcopy(self: Any, memo: dict[int, Any]) -> Any:
        from . import nn_utils_ext as _nu
        cls = type(self)
        if cls is _nu.Parameter:
            cloned: Any = _nu.Parameter(self.detach().clone(), requires_grad=self.requires_grad)
        elif cls is _nu.Buffer:
            cloned = _nu.Buffer(self.detach().clone(), persistent=getattr(self, "persistent", True))
        else:
            cloned = self.clone() if memory.is_grad_enabled() else self.detach().clone()
        memo[id(self)] = cloned
        return cloned

    def _gen_deepcopy(self: Any, memo: dict[int, Any]) -> Any:
        g = factories.Generator(self.initial_seed())
        g.set_state(self.get_state())
        memo[id(self)] = g
        return g

    factories.Generator.__deepcopy__ = _gen_deepcopy  # type: ignore[attr-defined]

    def _to_wave14(
        self: Any, *args: Any, device: Any = None, dtype: Any = None,
        non_blocking: Any = _UNSET, copy: Any = _UNSET, memory_format: Any = None,
    ) -> Any:
        fmt_code = 1 if memory_format is None else parse_memory_format(memory_format)
        kw = {k: v for k, v in (("device", device), ("dtype", dtype)) if v is not None}
        if non_blocking is not _UNSET: kw["non_blocking"] = non_blocking
        if copy is not _UNSET: kw["copy"] = copy
        out = orig_to(self, *args, **kw) if (args or kw) else self
        if copy is not _UNSET and bool(copy) and out.storage_id == self.storage_id:
            out = out.clone()
        if fmt_code != 1:
            out = Tensor._from_handle(_ffi.get_lib().fire_w14_tensor_to_memory_format(out._handle, fmt_code))
        elif args or kw:
            sug = _suggest_cl_format(self)
            if sug != 0:
                out = Tensor._from_handle(_ffi.get_lib().fire_w14_tensor_to_memory_format(out._handle, sug))
        return out

    def _contiguous_wave14(self: Any, memory_format: Any = None) -> Any:
        if memory_format is None:
            return orig_contiguous(self)
        return Tensor._from_handle(_ffi.get_lib().fire_w14_tensor_to_memory_format(self._handle, parse_memory_format(memory_format)))

    # 2. Storage & layout mutators
    def _new_empty_strided(
        self: Any, size: Sequence[int], stride: Sequence[int], *,
        dtype: Any = None, device: Any = None, requires_grad: bool = False,
    ) -> Any:
        sz_arr, st_arr, rank = _check_strided_pair(size, stride, "new_empty_strided")
        dt_code = -1 if dtype is None else _ffi.parse_dtype(str(types_surface.normalize_dtype(dtype)))
        dev_code = -1 if device is None else _ffi.parse_device(str(types_surface.normalize_device(device)))
        out = Tensor._from_handle(_ffi.get_lib().fire_w14_new_empty_strided(self._handle, sz_arr, st_arr, rank, dt_code, dev_code))
        return out.requires_grad_(True) if requires_grad else out

    def _as_strided_(self: Any, size: Sequence[int], stride: Sequence[int], storage_offset: int | None = None) -> Any:
        sz_arr, st_arr, rank = _check_strided_pair(size, stride, "as_strided_")
        off = int(self.storage_offset) if storage_offset is None else _ffi.check_size_t(storage_offset, "storage_offset")
        _ffi.check_status(_ffi.get_lib().fire_w14_tensor_as_strided_inplace(self._handle, sz_arr, st_arr, rank, off))
        return self

    def _as_strided_scatter(
        self: Any, src: Any, size: Sequence[int], stride: Sequence[int], storage_offset: int | None = None,
    ) -> Any:
        if not isinstance(src, Tensor):
            raise _ffi.FireError(f"as_strided_scatter(): expected Tensor for 'src', got {type(src).__name__}", code="INVALID_ARGUMENT")
        sz_arr, st_arr, rank = _check_strided_pair(size, stride, "as_strided_scatter")
        off = int(self.storage_offset) if storage_offset is None else _ffi.check_size_t(storage_offset, "storage_offset")
        return Tensor._from_handle(_ffi.get_lib().fire_w14_tensor_as_strided_scatter(self._handle, src._handle, sz_arr, st_arr, rank, off))

    def _resize_(self: Any, *size: Any, memory_format: Any = None) -> Any:
        raw = size[0] if (len(size) == 1 and isinstance(size[0], Sequence) and not isinstance(size[0], (str, bytes, bytearray))) else size
        dims = _check_nonneg_seq(raw, "size")
        fmt_code = None if memory_format is None else parse_memory_format(memory_format)
        if fmt_code == 1:
            raise _ffi.FireError("resize_(): preserve_format is unsupported", code="INVALID_ARGUMENT")
        cl_strides = _channels_last_strides(dims, fmt_code) if fmt_code in (2, 3) else None
        sz_arr, rank = _ffi.shape_array(dims)
        _ffi.check_status(_ffi.get_lib().fire_w14_tensor_resize_inplace(self._handle, sz_arr, rank))
        if cl_strides is not None:
            _as_strided_(self, dims, cl_strides, 0)
        return self

    def _resize_as_(self: Any, the_template: Any, *, memory_format: Any = None) -> Any:
        if not isinstance(the_template, Tensor):
            raise _ffi.FireError(f"resize_as_(): expected Tensor, got {type(the_template).__name__}", code="INVALID_ARGUMENT")
        if memory_format is None:
            _ffi.check_status(_ffi.get_lib().fire_w14_tensor_resize_as_inplace(self._handle, the_template._handle))
            return self
        fmt_code = parse_memory_format(memory_format)
        if fmt_code == 1:
            sug = _suggest_cl_format(the_template)
            return _resize_(self, the_template.shape, memory_format=sug) if sug != 0 else _resize_(self, the_template.shape)
        return _resize_(self, the_template.shape, memory_format=fmt_code)

    def _set_(
        self: Any, source: Any = None, storage_offset: int = 0,
        size: Sequence[int] | None = None, stride: Sequence[int] | None = None,
    ) -> Any:
        if source is None:
            src_t, dims, st_dims, off = factories.empty([0], dtype=str(self.dtype), device=str(self.device)), [0], None, 0
        elif isinstance(source, Tensor):
            src_t = source
            if size is None and stride is None and storage_offset == 0:
                dims, st_dims, off = list(src_t.shape), list(src_t.strides), int(src_t.storage_offset)
            else:
                off = _ffi.check_size_t(storage_offset, "storage_offset")
                dims = list(src_t.shape) if size is None else _check_nonneg_seq(size, "size")
                st_dims = None if stride is None else _check_nonneg_seq(stride, "stride")
        else:
            src_t = next((getattr(source, a, None) for a in ("_tensor", "_owner", "_source", "_backing") if isinstance(getattr(source, a, None), Tensor)), None)
            if src_t is None:
                raise _ffi.FireError(f"set_(): expected Tensor or UntypedStorage, got {type(source).__name__}", code="INVALID_ARGUMENT")
            off = _ffi.check_size_t(storage_offset, "storage_offset")
            if size is None:
                nb = int(source.nbytes()) if hasattr(source, "nbytes") else int(src_t.storage_numel) * int(src_t.element_size())
                es = int(self.element_size())
                dims = [max(0, nb // es - off)] if es > 0 else [0]
            else:
                dims = _check_nonneg_seq(size, "size")
            st_dims = None if stride is None else _check_nonneg_seq(stride, "stride")
        if st_dims is not None and len(st_dims) != len(dims):
            raise _ffi.FireError(f"set_(): size len ({len(dims)}) != stride len ({len(st_dims)})", code="INVALID_ARGUMENT")
        sh_arr, rank = _ffi.shape_array(dims)
        st_arr = _ffi.shape_array(st_dims)[0] if st_dims is not None else None
        _ffi.check_status(_ffi.get_lib().fire_w14_tensor_set_storage_inplace(self._handle, src_t._handle, off, sh_arr, st_arr, rank))
        return self

    def _stride(self: Any, dim: int | None = None) -> tuple[int, ...] | int:
        if dim is None: return self.strides
        if isinstance(dim, bool): raise _ffi.FireError("stride(): dim must be an int, not bool", code="INVALID_ARGUMENT")
        return int(self.strides[operator.index(dim)])

    def _prop_storage_offset(self: Any) -> Any:
        return _tensor_surface._CallableInt(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_storage_offset(self._handle)))

    # 3. Missing drop-in Tensor methods
    def _tan(self: Any) -> Any:
        x = self if (self.is_floating_point() or self.is_complex()) else self.to(dtype="f32")
        return x.sin() / x.cos()

    def _rrelu(self: Any, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, training: bool = False, *, generator: Any = None) -> Any:
        tr = bool(training)
        seed, has_seed, nxt = _extract_seed(generator) if tr else (0, 0, None)
        out = Tensor._from_handle(_ffi.get_lib().fire_w14_rrelu(self._handle, float(lower), float(upper), int(tr), has_seed, seed))
        if tr and generator is not None and nxt is not None:
            generator.set_state(nxt)
        return out

    def _rrelu_(self: Any, lower: float = 1.0 / 8.0, upper: float = 1.0 / 3.0, training: bool = False, *, generator: Any = None) -> Any:
        if memory.is_grad_enabled() and self.is_leaf and self.requires_grad:
            raise _ffi.FireError("a leaf Variable that requires grad is being used in an in-place operation (rrelu_)", code="INVALID_ARGUMENT")
        with memory.no_grad(): out = _rrelu(self, lower=lower, upper=upper, training=training, generator=generator)
        self.copy_(out)
        return self

    def _threshold(self: Any, threshold: float, value: float) -> Any:
        return Tensor._from_handle(_ffi.get_lib().fire_w14_threshold(self._handle, float(threshold), float(value)))

    def _threshold_(self: Any, threshold: float, value: float) -> Any:
        if memory.is_grad_enabled() and self.is_leaf and self.requires_grad:
            raise _ffi.FireError("a leaf Variable that requires grad is being used in an in-place operation (threshold_)", code="INVALID_ARGUMENT")
        with memory.no_grad(): out = _threshold(self, threshold, value)
        self.copy_(out)
        return self

    def _where(self: Any, condition: Any, other: Any) -> Any:
        rhs = other if isinstance(other, Tensor) else factories.full((), other, dtype=str(self.dtype), device=str(self.device))
        return ops.where(condition, self, rhs)

    def _std(self: Any, dim: int | Sequence[int] | None = None, *, correction: int | None = None, keepdim: bool = False, unbiased: bool | None = None) -> Any:
        return ops_stats_scatter.std_mean(self, dim=dim, correction=correction, keepdim=keepdim, unbiased=unbiased)[0]

    def _norm(self: Any, p: float | str | None = "fro", dim: int | Sequence[int] | None = None, keepdim: bool = False, dtype: Any = None) -> Any:
        x = self if dtype is None else self.to(dtype=dtype)
        is_2d = isinstance(dim, Sequence) and not isinstance(dim, (str, bytes, bytearray)) and len(dim) == 2
        if p is None or (isinstance(p, str) and p.strip().lower() == "fro"):
            return linalg.norm(x, ord="fro", dim=dim, keepdim=keepdim) if is_2d else x.vector_norm(ord=2.0, dim=dim, keepdim=keepdim)
        if isinstance(p, str) and p.strip().lower() == "nuc":
            return linalg.norm(x, ord="nuc", dim=dim, keepdim=keepdim)
        return linalg.norm(x, ord=p, dim=dim, keepdim=keepdim) if is_2d else x.vector_norm(ord=p, dim=dim, keepdim=keepdim)

    def _adjoint(self: Any) -> Any:
        if self.ndim < 2:
            raise _ffi.FireError(f"adjoint(): expected tensor with ndim >= 2, got {self.ndim}", code="SHAPE_MISMATCH")
        return self.conj().transpose(-2, -1) if self.is_complex() else self.transpose(-2, -1)

    for name, val in {
        "__deepcopy__": _deepcopy, "to": _to_wave14, "contiguous": _contiguous_wave14,
        "is_contiguous": _ContiguousDescriptor(), "storage_offset": property(_prop_storage_offset),
        "untyped_storage": _make_untyped_storage, "storage": _make_untyped_storage,
        "new_empty_strided": _new_empty_strided, "as_strided_": _as_strided_,
        "as_strided_scatter": _as_strided_scatter, "resize_": _resize_, "resize_as_": _resize_as_,
        "set_": _set_, "stride": _stride, "rrelu": _rrelu, "rrelu_": _rrelu_,
        "threshold": _threshold, "threshold_": _threshold_,
    }.items():
        setattr(Tensor, name, val)

    for name, fn in {
        "tan": _tan, "where": _where, "std": _std, "norm": _norm,
        "dist": lambda self, other, p=2.0: (self - other).vector_norm(ord=float(p)),
        "adjoint": _adjoint,
        "conj_physical": lambda self: self.conj().contiguous().clone() if self.is_complex() else self.clone(),
        "is_nonzero": ops_math_surface.is_nonzero,
        "lu_solve": lambda self, LU_data, LU_pivots: linalg.lu_solve(LU_data, LU_pivots, self),
        "solve": lambda self, other, *, left=True: linalg.solve(self, other, left=left),
        "matrix_power": linalg.matrix_power, "igamma": special.gammainc, "igammac": special.gammaincc,
        "polygamma": lambda self, n: special.polygamma(n, self), "mvlgamma": special.multigammaln,
        "fix": lambda self: self.trunc(), "fix_": lambda self: self.trunc_(), "absolute": lambda self: self.abs(),
    }.items():
        if not hasattr(Tensor, name):
            setattr(Tensor, name, fn)


__all__ = ["UntypedStorage", "attach_tensor_wave14", "parse_memory_format"]
