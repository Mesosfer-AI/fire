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

    def coalesce(self) -> SparseCooTensor:
        return SparseCooTensor(_ffi.get_lib().fire_sparse_coo_coalesce(self._handle), self._shape)

    def to_dense(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_coo_to_dense(self._handle))

    def to_csr(self) -> SparseCsrTensor:
        return SparseCsrTensor(_ffi.get_lib().fire_sparse_coo_to_csr(self._handle), self._shape)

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

    def to_dense(self) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_sparse_csr_to_dense(self._handle))

    def to_coo(self) -> SparseCooTensor:
        return SparseCooTensor(_ffi.get_lib().fire_sparse_csr_to_coo(self._handle), self._shape)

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


def sparse_coo_tensor(indices: Tensor, values: Tensor, size: Sequence[int]) -> SparseCooTensor:
    """Constructs a 2D `SparseCooTensor` from coordinate `indices`, `values`, and `size`."""
    sh = tuple(int(d) for d in size)
    arr, rank = _ffi.shape_array(sh)
    return SparseCooTensor(_ffi.get_lib().fire_sparse_coo_new(indices.handle, values.handle, arr, rank), sh)


def sparse_csr_tensor(
    crow_indices: Tensor, col_indices: Tensor, values: Tensor, size: Sequence[int]
) -> SparseCsrTensor:
    """Constructs a 2D `SparseCsrTensor` from `crow_indices`, `col_indices`, `values`, and `size`."""
    sh = tuple(int(d) for d in size)
    arr, rank = _ffi.shape_array(sh)
    return SparseCsrTensor(
        _ffi.get_lib().fire_sparse_csr_new(crow_indices.handle, col_indices.handle, values.handle, arr, rank),
        sh,
    )


def spmm(mat1: SparseCsrTensor | SparseCooTensor, mat2: Tensor) -> Tensor:
    """Computes differentiable sparse-dense matrix multiplication `mat1 @ mat2`."""
    csr = mat1 if isinstance(mat1, SparseCsrTensor) else mat1.to_csr()
    return csr.spmm(mat2)


def sparse_addmm(
    input: Tensor,
    mat1: SparseCsrTensor | SparseCooTensor,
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
    "SparseCooTensor", "SparseCsrTensor", "sparse_coo_tensor", "sparse_csr_tensor",
    "spmm", "sparse_addmm", "NestedTensor", "nested_tensor", "varlen_sdpa",
]
