"""Sparse (`COO`/`CSR`, differentiable `SpMM`) and jagged `NestedTensor` (`varlen_sdpa`)."""

from __future__ import annotations

from ctypes import c_uint64
from typing import Sequence

from . import _ffi
from .tensor import Tensor


class SparseCooTensor:
    """2D Coordinate (COO) sparse tensor backed by native `fire-sparse` Rust handles."""

    __slots__ = ("_handle", "_shape")

    def __init__(self, handle: int, shape: tuple[int, ...]) -> None:
        self._handle = _ffi.check_handle(handle)
        self._shape = tuple(int(d) for d in shape)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_sparse_coo_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int: return self._handle
    @property
    def shape(self) -> tuple[int, ...]: return self._shape
    @property
    def ndim(self) -> int: return len(self._shape)
    @property
    def nnz(self) -> int: return self.values().shape[0]
    @property
    def dtype(self) -> str: return self.values().dtype
    @property
    def device(self) -> str: return self.values().device

    def coalesce(self) -> SparseCooTensor:
        return SparseCooTensor(_ffi.get_lib().fire_sparse_coo_coalesce(self._handle), self._shape)

    def to_dense(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_coo_to_dense(self._handle))

    def to_csr(self) -> SparseCsrTensor:
        return SparseCsrTensor(_ffi.get_lib().fire_sparse_coo_to_csr(self._handle), self._shape)

    def to_csc(self) -> SparseCscTensor:
        return SparseCscTensor(_ffi.get_lib().fire_sparse_csc_from_coo(self._handle), self._shape)

    def indices(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_coo_indices(self._handle))

    def values(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_coo_values(self._handle))

    def __repr__(self) -> str:
        return f"fire.SparseCooTensor(shape={self._shape})"


class SparseCsrTensor:
    """2D Compressed Sparse Row (CSR) tensor supporting differentiable `SpMM`."""

    __slots__ = ("_handle", "_shape")

    def __init__(self, handle: int, shape: tuple[int, ...]) -> None:
        self._handle = _ffi.check_handle(handle)
        self._shape = tuple(int(d) for d in shape)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_sparse_csr_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int: return self._handle
    @property
    def shape(self) -> tuple[int, ...]: return self._shape
    @property
    def ndim(self) -> int: return len(self._shape)
    @property
    def nnz(self) -> int: return self.values().shape[0]
    @property
    def dtype(self) -> str: return self.values().dtype
    @property
    def device(self) -> str: return self.values().device

    def to_dense(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csr_to_dense(self._handle))

    def to_coo(self) -> SparseCooTensor:
        return SparseCooTensor(_ffi.get_lib().fire_sparse_csr_to_coo(self._handle), self._shape)

    def to_csc(self) -> SparseCscTensor:
        return SparseCscTensor(_ffi.get_lib().fire_sparse_csc_from_csr(self._handle), self._shape)

    def crow_indices(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csr_crow(self._handle))

    def col_indices(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csr_col(self._handle))

    def values(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csr_values(self._handle))

    def spmm(self, dense_b: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csr_spmm(self._handle, dense_b.handle))

    def __matmul__(self, dense_b: Tensor) -> Tensor:
        return self.spmm(dense_b)

    def __repr__(self) -> str:
        return f"fire.SparseCsrTensor(shape={self._shape})"


class SparseCscTensor:
    """2D Compressed Sparse Column (CSC) tensor backed by native `fire-sparse` Rust handles."""

    __slots__ = ("_handle", "_shape")

    def __init__(self, handle: int, shape: tuple[int, ...] | None = None) -> None:
        self._handle = _ffi.check_handle(handle)
        if shape is None:
            self._shape = self._props()[3]
        else:
            self._shape = tuple(int(d) for d in shape)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_sparse_csc_free(h)
            except Exception:
                pass

    def _props(self) -> tuple[Tensor, Tensor, Tensor, tuple[int, ...], int]:
        meta = _ffi.take_json_string(_ffi.get_lib().fire_sparse_csc_props_json(self._handle))
        handles = [int(meta["ccol_indices"]), int(meta["row_indices"]), int(meta["values"])]
        ccol, row, vals = _ffi.wrap_handles_safe(handles, Tensor)
        return (ccol, row, vals, tuple(int(d) for d in meta["shape"]), int(meta["nnz"]))

    @property
    def handle(self) -> int: return self._handle
    @property
    def shape(self) -> tuple[int, ...]: return self._shape
    @property
    def ndim(self) -> int: return len(self._shape)
    @property
    def nnz(self) -> int: return self._props()[4]
    @property
    def dtype(self) -> str: return self.values().dtype
    @property
    def device(self) -> str: return self.values().device

    def ccol_indices(self) -> Tensor: return self._props()[0]
    def row_indices(self) -> Tensor: return self._props()[1]
    def values(self) -> Tensor: return self._props()[2]

    def to_dense(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csc_to_dense(self._handle))

    def to_coo(self) -> SparseCooTensor:
        return SparseCooTensor(_ffi.get_lib().fire_sparse_csc_to_coo(self._handle), self._shape)

    def to_csr(self) -> SparseCsrTensor:
        return SparseCsrTensor(_ffi.get_lib().fire_sparse_csc_to_csr(self._handle), self._shape)

    @classmethod
    def from_dense(cls, dense: Tensor) -> SparseCscTensor:
        return cls(_ffi.get_lib().fire_sparse_csc_from_dense(dense.handle), dense.shape)

    def spmm(self, dense_b: Tensor) -> Tensor:
        return self.to_csr().spmm(dense_b)

    def __matmul__(self, dense_b: Tensor) -> Tensor:
        return self.spmm(dense_b)

    def __repr__(self) -> str:
        return f"fire.SparseCscTensor(shape={self._shape})"


def sparse_coo_tensor(indices: Tensor, values: Tensor, size: Sequence[int]) -> SparseCooTensor:
    """Constructs a 2D `SparseCooTensor` from coordinate `indices`, `values`, and `size`."""
    sh = tuple(_ffi.check_size_t(d, "size") for d in size)
    arr, rank = _ffi.shape_array(sh)
    return SparseCooTensor(_ffi.get_lib().fire_sparse_coo_new(indices.handle, values.handle, arr, rank), sh)


def sparse_csr_tensor(
    crow_indices: Tensor, col_indices: Tensor, values: Tensor, size: Sequence[int]
) -> SparseCsrTensor:
    """Constructs a 2D `SparseCsrTensor` from `crow_indices`, `col_indices`, `values`, and `size`."""
    sh = tuple(_ffi.check_size_t(d, "size") for d in size)
    arr, rank = _ffi.shape_array(sh)
    return SparseCsrTensor(
        _ffi.get_lib().fire_sparse_csr_new(crow_indices.handle, col_indices.handle, values.handle, arr, rank),
        sh,
    )


def sparse_csc_tensor(
    ccol_indices: Tensor, row_indices: Tensor, values: Tensor, size: Sequence[int]
) -> SparseCscTensor:
    """Constructs a 2D `SparseCscTensor` from `ccol_indices`, `row_indices`, `values`, and `size`."""
    sh = tuple(_ffi.check_size_t(d, "size") for d in size)
    if len(sh) != 2:
        raise _ffi.FireError(f"sparse_csc_tensor expects 2D size, got {sh}", code="SHAPE_MISMATCH")
    return SparseCscTensor(
        _ffi.get_lib().fire_sparse_csc_new(ccol_indices.handle, row_indices.handle, values.handle, sh[0], sh[1]),
        sh,
    )


def spdiags(
    diagonals: Tensor, offsets: Tensor, shape: Sequence[int], *, layout: str | None = None
) -> SparseCooTensor | SparseCsrTensor | SparseCscTensor:
    """Constructs a 2D sparse matrix from diagonal bands matching `torch.sparse.spdiags`."""
    sh = tuple(_ffi.check_size_t(d, "shape") for d in shape)
    if len(sh) != 2:
        raise _ffi.FireError(f"spdiags expects 2D shape, got {sh}", code="SHAPE_MISMATCH")
    coo = SparseCooTensor(
        _ffi.get_lib().fire_sparse_spdiags(diagonals.handle, offsets.handle, sh[0], sh[1]), sh
    )
    if layout is None or layout == "coo":
        return coo
    if layout == "csr":
        return coo.to_csr()
    if layout == "csc":
        return coo.to_csc()
    raise _ffi.FireError(f"Unsupported sparse layout '{layout}'", code="INVALID_ARGUMENT")


def spsolve(A: SparseCsrTensor | SparseCscTensor | SparseCooTensor, B: Tensor) -> Tensor:
    """Solves the sparse linear system `A @ X = B` matching `torch.sparse.spsolve`."""
    if isinstance(A, SparseCscTensor):
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_spsolve(A.handle, 1, B.handle))
    csr = A if isinstance(A, SparseCsrTensor) else A.to_csr()
    return Tensor._from_handle(_ffi.get_lib().fire_sparse_spsolve(csr.handle, 0, B.handle))


def spmm(mat1: SparseCsrTensor | SparseCooTensor | SparseCscTensor, mat2: Tensor) -> Tensor:
    """Computes differentiable sparse-dense matrix multiplication `mat1 @ mat2`."""
    csr = mat1 if isinstance(mat1, SparseCsrTensor) else mat1.to_csr()
    return csr.spmm(mat2)


mm = spmm


def sparse_addmm(
    input: Tensor,
    mat1: SparseCsrTensor | SparseCooTensor | SparseCscTensor,
    mat2: Tensor,
    *,
    beta: float = 1.0,
    alpha: float = 1.0,
) -> Tensor:
    """Computes `beta * input + alpha * (mat1 @ mat2)` with full autograd."""
    csr = mat1 if isinstance(mat1, SparseCsrTensor) else mat1.to_csr()
    return Tensor._from_handle(
        _ffi.get_lib().fire_sparse_csr_addmm(input.handle, csr.handle, mat2.handle, float(beta), float(alpha))
    )


addmm = sparse_addmm


def sum(
    input: SparseCooTensor | SparseCsrTensor | SparseCscTensor,
    dim: int | Sequence[int] | None = None,
    dtype: str | None = None,
) -> Tensor:
    """Sums a sparse tensor over all elements or specified `dim` matching `torch.sparse.sum`."""
    coo = input if isinstance(input, SparseCooTensor) else input.to_coo()
    if dim is None:
        out = Tensor._from_handle(_ffi.get_lib().fire_sparse_sum(coo.handle, None, 0, 0))
    else:
        dims = [int(dim)] if isinstance(dim, int) else [int(d) for d in dim]
        arr, nd = _ffi.signed_shape_array(dims)
        out = Tensor._from_handle(_ffi.get_lib().fire_sparse_sum(coo.handle, arr, nd, 1))
    return out if dtype is None or out.dtype == dtype else out.to(dtype)


def _cast_coo(coo: SparseCooTensor, dtype: str | None) -> SparseCooTensor:
    if dtype is None:
        return coo
    target = _ffi.CODE_TO_DTYPE[_ffi.parse_dtype(dtype)]
    vals = coo.values()
    return coo if vals.dtype == target else sparse_coo_tensor(coo.indices(), vals.to(dtype=target), coo.shape)


def softmax(
    input: SparseCooTensor | SparseCsrTensor | SparseCscTensor, dim: int, dtype: str | None = None
) -> SparseCooTensor:
    """Applies sparse softmax along `dim` over stored nonzeros matching `torch.sparse.softmax`."""
    coo = _cast_coo(input if isinstance(input, SparseCooTensor) else input.to_coo(), dtype)
    return SparseCooTensor(_ffi.get_lib().fire_sparse_softmax(coo.handle, _ffi.check_ssize_t(dim, "dim"), 0), coo.shape)


def log_softmax(
    input: SparseCooTensor | SparseCsrTensor | SparseCscTensor, dim: int, dtype: str | None = None
) -> SparseCooTensor:
    """Applies sparse log-softmax along `dim` over stored nonzeros matching `torch.sparse.log_softmax`."""
    coo = _cast_coo(input if isinstance(input, SparseCooTensor) else input.to_coo(), dtype)
    return SparseCooTensor(_ffi.get_lib().fire_sparse_softmax(coo.handle, _ffi.check_ssize_t(dim, "dim"), 1), coo.shape)


class NestedTensor:
    """Ragged / variable-length packed batch tensor backed by native `fire-sparse` handles."""

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None:
        self._handle = _ffi.check_handle(handle)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_nested_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int:
        return self._handle

    def __len__(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_nested_len(self._handle))

    def unbind(self) -> tuple[Tensor, ...]:
        n = len(self)
        if n == 0:
            return ()
        buf = (c_uint64 * n)()
        count = _ffi.check_nonneg(_ffi.get_lib().fire_nested_unbind(self._handle, buf, n))
        return tuple(Tensor(int(buf[i])) for i in range(count))

    def to_padded_tensor(
        self,
        padding: float = 0.0,
        output_size: Sequence[int] | None = None,
        *,
        max_len: int | None = None,
    ) -> Tensor:
        if max_len is not None:
            ml = int(max_len)
        elif output_size is not None and len(output_size) >= 2:
            ml = int(output_size[1])
        else:
            ml = -1
        return Tensor._from_handle(_ffi.get_lib().fire_nested_to_padded(self._handle, float(padding), ml))

    @classmethod
    def from_padded_tensor(cls, padded: Tensor, lengths: Sequence[int]) -> NestedTensor:
        arr, count = _ffi.shape_array([int(v) for v in lengths])
        return cls(_ffi.get_lib().fire_nested_from_padded(padded.handle, arr, count))

    def __repr__(self) -> str:
        return f"fire.NestedTensor(len={len(self)})"


def nested_tensor(tensors: Sequence[Tensor]) -> NestedTensor:
    """Packs a sequence of variable-length tensors sharing trailing dims into a `NestedTensor`."""
    arr, count = _ffi.handle_array([t.handle for t in tensors])
    return NestedTensor(_ffi.get_lib().fire_nested_new(arr, count))


def varlen_sdpa(
    query: NestedTensor,
    key: NestedTensor,
    value: NestedTensor,
    *,
    is_causal: bool = False,
    scale: float | None = None,
) -> NestedTensor:
    """Padding-free variable-length scaled dot-product attention over `NestedTensor` inputs."""
    has_s, s_val = (0, 0.0) if scale is None else (1, float(scale))
    return NestedTensor(
        _ffi.get_lib().fire_nested_varlen_sdpa(
            query.handle, key.handle, value.handle, int(bool(is_causal)), has_s, s_val
        )
    )


__all__ = [
    "SparseCooTensor", "SparseCsrTensor", "SparseCscTensor",
    "sparse_coo_tensor", "sparse_csr_tensor", "sparse_csc_tensor",
    "spdiags", "spsolve", "spmm", "mm", "sparse_addmm", "addmm",
    "sum", "softmax", "log_softmax",
    "NestedTensor", "nested_tensor", "varlen_sdpa",
]
