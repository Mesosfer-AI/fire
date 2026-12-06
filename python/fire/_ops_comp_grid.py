"""Wave 10 pairwise distance, contractions, search, histograms, sets & grid/matrix builders."""

from __future__ import annotations

from ctypes import byref, c_uint64
from typing import Any, NamedTuple, Sequence

from . import _ffi
from .factories import full
from .tensor import Tensor


class HistogramResult(NamedTuple):
    hist: Tensor
    bin_edges: Tensor


def _unpack_tensors(args: tuple[Any, ...]) -> list[Tensor]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return list(args[0])
    return list(args)


def _check_nonneg_int(val: Any, name: str) -> int:
    return _ffi.check_size_t(val, name)


def _as_axis_list(val: Any, name: str) -> list[int]:
    if isinstance(val, Tensor):
        if val.dtype not in _ffi.INT_DTYPES:
            raise _ffi.FireError(f"'{name}' tensor must have integer dtype, got '{val.dtype}'", code="INVALID_ARGUMENT")
        if val.ndim == 0:
            return [_ffi.check_ssize_t(int(val.item()), name)]
        if val.ndim == 1:
            return [_ffi.check_ssize_t(int(v), name) for v in val.tolist()]
        raise _ffi.FireError(f"'{name}' tensor must be 0-D or 1-D", code="INVALID_ARGUMENT")
    if isinstance(val, (list, tuple)):
        return [_ffi.check_ssize_t(v, name) for v in val]
    return [_ffi.check_ssize_t(val, name)]


def cdist(x1: Tensor, x2: Tensor, p: float = 2.0) -> Tensor:
    """Computes batched pairwise p-norm distances between `x1` and `x2` (`torch.cdist`)."""
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_cdist(x1.handle, x2.handle, float(p)))


def tensordot(
    a: Tensor,
    b: Tensor,
    dims: int | Sequence[Sequence[int] | int | Tensor] = 2,
) -> Tensor:
    """Computes generalized tensor contraction matching `torch.tensordot`."""
    lib = _ffi.get_lib()
    if isinstance(dims, int) and not isinstance(dims, bool):
        n = _check_nonneg_int(dims, "dims")
        return Tensor._from_handle(lib.fire_tensor_tensordot_int(a.handle, b.handle, n))
    if isinstance(dims, (list, tuple)) and len(dims) == 2:
        da_arr, len_a = _ffi.signed_shape_array(_as_axis_list(dims[0], "dims[0]"))
        db_arr, len_b = _ffi.signed_shape_array(_as_axis_list(dims[1], "dims[1]"))
        return Tensor._from_handle(
            lib.fire_tensor_tensordot_axes(a.handle, b.handle, da_arr, len_a, db_arr, len_b)
        )
    raise _ffi.FireError("tensordot 'dims' must be a non-negative int or 2-element sequence", code="INVALID_ARGUMENT")


def einsum_path(equation: str, *operands: Any) -> dict[str, Any]:
    """Plans a greedy pairwise contraction path for `einsum` without executing kernels."""
    ops_list = _unpack_tensors(operands)
    arr, count = _ffi.handle_array([t.handle for t in ops_list])
    eq_bytes = str(equation).encode("utf-8")
    return _ffi.take_json_string(_ffi.get_lib().fire_tensor_einsum_path_json(eq_bytes, arr, count))


def _as_search_values(seq: Tensor, values: Tensor | float | int, arg_name: str) -> Tensor:
    if isinstance(values, Tensor):
        return values
    if not isinstance(values, bool) and isinstance(values, (int, float)):
        if isinstance(values, float) and (seq.dtype in _ffi.INT_DTYPES or seq.dtype == "bool"):
            val_dt = "f32" if seq.device == "igpu" else "f64"
        elif isinstance(values, int) and seq.dtype == "bool":
            val_dt = "i64"
        else:
            val_dt = seq.dtype
        return full((), values, dtype=val_dt, device=seq.device)
    raise _ffi.FireError(f"Unsupported {arg_name} type: {type(values).__name__}", code="INVALID_ARGUMENT")


def searchsorted(
    sorted_sequence: Tensor,
    values: Tensor | float | int,
    *,
    out_int32: bool = False,
    right: bool = False,
    side: str | None = None,
) -> Tensor:
    """Finds insertion indices for `values` into `sorted_sequence` (`torch.searchsorted`)."""
    eff_right = bool(right)
    if side is not None:
        key = side.strip().lower()
        if key not in ("left", "right"):
            raise _ffi.FireError(f"searchsorted side must be 'left' or 'right', got '{side}'", code="INVALID_ARGUMENT")
        if key == "left" and eff_right:
            raise _ffi.FireError("searchsorted cannot specify both side='left' and right=True", code="INVALID_ARGUMENT")
        eff_right = key == "right"
    val_t = _as_search_values(sorted_sequence, values, "values")
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_searchsorted(
            sorted_sequence.handle, val_t.handle, int(bool(out_int32)), int(eff_right), 0
        )
    )


def bucketize(
    input: Tensor | float | int,
    boundaries: Tensor,
    *,
    out_int32: bool = False,
    right: bool = False,
) -> Tensor:
    """Returns bucket indices for `input` given 1-D `boundaries` (`torch.bucketize`)."""
    val_t = _as_search_values(boundaries, input, "input")
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_searchsorted(
            boundaries.handle, val_t.handle, int(bool(out_int32)), int(bool(right)), 1
        )
    )


def histc(input: Tensor, bins: int = 100, min: float = 0.0, max: float = 0.0) -> Tensor:
    """Computes uniform 1-D histogram counts (`torch.histc`)."""
    nb = _check_nonneg_int(bins, "bins")
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_histc(input.handle, nb, float(min), float(max)))


def histogram(
    input: Tensor,
    bins: int | Tensor,
    *,
    range: Sequence[float] | None = None,
    weight: Tensor | None = None,
    density: bool = False,
) -> HistogramResult:
    """Computes general 1-D histogram returning `(hist, bin_edges)` (`torch.histogram`)."""
    if isinstance(bins, Tensor):
        edges_h, num_bins = bins.handle, 0
    else:
        edges_h, num_bins = 0, _check_nonneg_int(bins, "bins")
    if range is None:
        has_r, rmin, rmax = 0, 0.0, 0.0
    else:
        if len(range) != 2:
            raise _ffi.FireError("histogram range must have length 2", code="INVALID_ARGUMENT")
        has_r, rmin, rmax = 1, float(range[0]), float(range[1])
    weight_h = 0 if weight is None else weight.handle
    out_edges = c_uint64(0)
    hist_h = _ffi.get_lib().fire_tensor_histogram(
        input.handle, edges_h, num_bins, has_r, rmin, rmax, weight_h, int(bool(density)), byref(out_edges)
    )
    return HistogramResult(*_ffi.wrap_handles_safe((hist_h, out_edges.value), Tensor._from_handle))


def isin(
    elements: Tensor,
    test_elements: Tensor,
    *,
    assume_unique: bool = False,
    invert: bool = False,
) -> Tensor:
    """Tests elementwise membership of `elements` in `test_elements` (`torch.isin`)."""
    return Tensor._from_handle(
        _ffi.get_lib().fire_tensor_isin(
            elements.handle, test_elements.handle, int(bool(assume_unique)), int(bool(invert))
        )
    )


def meshgrid(*tensors: Any, indexing: str = "ij") -> tuple[Tensor, ...]:
    """Creates N-D coordinate grids from 1-D tensors (`torch.meshgrid`)."""
    key = indexing.strip().lower()
    if key not in ("ij", "xy"):
        raise _ffi.FireError(f"meshgrid indexing must be 'ij' or 'xy', got '{indexing}'", code="INVALID_ARGUMENT")
    ts = _unpack_tensors(tensors)
    in_arr, n = _ffi.handle_array([t.handle for t in ts])
    out_arr = (c_uint64 * n)() if n > 0 else None
    _ffi.check_status(_ffi.get_lib().fire_tensor_meshgrid(in_arr, n, int(key == "xy"), out_arr))
    return tuple(_ffi.wrap_handles_safe(out_arr, Tensor._from_handle)) if out_arr is not None else ()


def cartesian_prod(*tensors: Any) -> Tensor:
    """Computes the Cartesian product of 1-D tensors (`torch.cartesian_prod`)."""
    ts = _unpack_tensors(tensors)
    in_arr, n = _ffi.handle_array([t.handle for t in ts])
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_cartesian_prod(in_arr, n))


def block_diag(*tensors: Any) -> Tensor:
    """Creates a 2-D block-diagonal matrix from input tensors (`torch.block_diag`)."""
    ts = _unpack_tensors(tensors)
    in_arr, n = _ffi.handle_array([t.handle for t in ts])
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_block_diag(in_arr, n))


def vander(x: Tensor, N: int | None = None, increasing: bool = False) -> Tensor:
    """Generates a Vandermonde matrix from 1-D tensor `x` (`torch.vander`)."""
    has_n, n_val = (0, 0) if N is None else (1, _check_nonneg_int(N, "N"))
    return Tensor._from_handle(_ffi.get_lib().fire_tensor_vander(x.handle, has_n, n_val, int(bool(increasing))))


__all__ = [
    "HistogramResult", "cdist", "tensordot", "einsum_path", "searchsorted", "bucketize",
    "histc", "histogram", "isin", "meshgrid", "cartesian_prod", "block_diag", "vander",
]
