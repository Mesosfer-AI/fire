"""Wave 14 sparse tensor formats: BSR, BSC, CSR `sampled_addmm`, and 2:4 `SparseSemiStructuredTensor`."""

from __future__ import annotations

from ctypes import byref, c_size_t, c_uint64
import sys
from typing import Any, Callable, Sequence

from . import _ffi, factories, sparse as _sparse
from .sparse import SparseCooTensor, SparseCscTensor, SparseCsrTensor
from .tensor import Tensor


def _check_tensor(x: Any, name: str, op: str) -> Tensor:
    if not isinstance(x, Tensor):
        raise _ffi.FireError(f"{op}: '{name}' must be a Tensor, got {type(x).__name__}", code="INVALID_ARGUMENT")
    return x


def _as_index_tensor(x: Any, device: str | None) -> Tensor:
    if isinstance(x, Tensor):
        return x.to(device=device) if device is not None and x.device != device else x
    return factories.tensor(x, dtype="i64", device=device or "cpu")


def _as_values_tensor(x: Any, dtype: str | None, device: str | None, requires_grad: bool) -> Tensor:
    t = x.to(dtype=dtype, device=device) if isinstance(x, Tensor) and (dtype is not None or device is not None) else (
        x if isinstance(x, Tensor) else factories.tensor(x, dtype=dtype or "f32", device=device or "cpu")
    )
    return t.detach().requires_grad_(True) if (requires_grad and not t.requires_grad) else t


def _parse_blocksize(blocksize: int | Sequence[int], op: str) -> tuple[int, int]:
    if isinstance(blocksize, int) and not isinstance(blocksize, bool):
        b = _ffi.check_size_t(blocksize, "blocksize")
        if b == 0:
            raise _ffi.FireError(f"{op}: blocksize must be positive, got {blocksize}", code="INVALID_ARGUMENT")
        return (b, b)
    items = list(blocksize)
    if len(items) != 2:
        raise _ffi.FireError(f"{op}: blocksize must be a 2-tuple (br, bc), got {blocksize!r}", code="INVALID_ARGUMENT")
    br, bc = _ffi.check_size_t(items[0], "blocksize[0]"), _ffi.check_size_t(items[1], "blocksize[1]")
    if br == 0 or bc == 0:
        raise _ffi.FireError(f"{op}: blocksize dimensions must be > 0, got ({br}, {bc})", code="INVALID_ARGUMENT")
    return (br, bc)


def _size_method(shape: tuple[int, int], dim: int | None) -> tuple[int, int] | int:
    if dim is None:
        return shape
    idx = int(dim) + len(shape) if int(dim) < 0 else int(dim)
    if idx < 0 or idx >= len(shape):
        raise _ffi.FireError(f"Dimension {dim} out of range for shape {shape}", code="OUT_OF_BOUNDS")
    return shape[idx]


def _resolve_block_size_2d(
    size: Sequence[int] | None, compressed: Tensor, plain: Tensor, values: Tensor, *, is_bsc: bool, op: str,
) -> tuple[int, int]:
    if size is not None:
        sh = tuple(_ffi.check_size_t(d, "size") for d in size)
        if len(sh) != 2:
            raise _ffi.FireError(f"{op}: expects 2D size, got {sh}", code="SHAPE_MISMATCH")
        return (sh[0], sh[1])
    if values.ndim != 3:
        raise _ffi.FireError(f"{op}: values must be 3D [nnz, br, bc], got {values.shape}", code="SHAPE_MISMATCH")
    if compressed.ndim != 1 or compressed.shape[0] < 1:
        raise _ffi.FireError(f"{op}: compressed indices must be non-empty 1D", code="SHAPE_MISMATCH")
    br, bc = int(values.shape[1]), int(values.shape[2])
    outer_blocks = int(compressed.shape[0]) - 1
    inner_blocks = int(plain.max().item()) + 1 if plain.numel > 0 else 0
    return (inner_blocks * br, outer_blocks * bc) if is_bsc else (outer_blocks * br, inner_blocks * bc)


def _safe_free(handle: int, fn_name: str, _ffi_mod: Any = _ffi, _is_fin: Callable[[], bool] = sys.is_finalizing) -> None:
    if handle and not _is_fin():
        try: getattr(_ffi_mod.get_lib(), fn_name)(handle)
        except Exception: pass


class _BlockSparseBase:
    """Shared base for native 2D block-sparse `SparseBsrTensor` and `SparseBscTensor`."""

    __slots__ = ("_handle", "_shape", "_blocksize")
    _free_fn: str = ""
    _parts_fn: str = ""
    _to_dense_fn: str = ""
    _mm_fn: str = ""

    def __init__(
        self, handle: int, shape: tuple[int, int] | None = None, blocksize: tuple[int, int] | None = None,
    ) -> None:
        self._handle = _ffi.check_handle(handle)
        if shape is None or blocksize is None:
            _, _, _, det_shape, det_bs = self._parts()
            self._shape: tuple[int, int] = det_shape if shape is None else (int(shape[0]), int(shape[1]))
            self._blocksize: tuple[int, int] = det_bs if blocksize is None else (int(blocksize[0]), int(blocksize[1]))
        else:
            self._shape = (int(shape[0]), int(shape[1]))
            self._blocksize = (int(blocksize[0]), int(blocksize[1]))

    def __del__(self, _free: Callable[[int, str], None] = _safe_free) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            _free(h, self._free_fn)

    def _parts(self) -> tuple[Tensor, Tensor, Tensor, tuple[int, int], tuple[int, int]]:
        c_h, p_h, v_h = c_uint64(0), c_uint64(0), c_uint64(0)
        rows, cols, br, bc = c_size_t(0), c_size_t(0), c_size_t(0), c_size_t(0)
        _ffi.check_status(
            getattr(_ffi.get_lib(), self._parts_fn)(
                self._handle, byref(c_h), byref(p_h), byref(v_h), byref(rows), byref(cols), byref(br), byref(bc)
            )
        )
        t_c, t_p, t_v = _ffi.wrap_handles_safe([c_h.value, p_h.value, v_h.value], Tensor._from_handle)
        return (t_c, t_p, t_v, (int(rows.value), int(cols.value)), (int(br.value), int(bc.value)))

    @property
    def handle(self) -> int: return self._handle
    @property
    def shape(self) -> tuple[int, int]: return self._shape
    @property
    def blocksize(self) -> tuple[int, int]: return self._blocksize
    @property
    def ndim(self) -> int: return 2
    @property
    def nnz(self) -> int: return int(self.values().shape[0])
    @property
    def dtype(self) -> str: return self.values().dtype
    @property
    def device(self) -> str: return self.values().device

    def size(self, dim: int | None = None) -> tuple[int, int] | int: return _size_method(self._shape, dim)
    def values(self) -> Tensor: return self._parts()[2]
    def to_dense(self) -> Tensor: return Tensor._from_handle(getattr(_ffi.get_lib(), self._to_dense_fn)(self._handle))

    def mm(self, dense: Tensor) -> Tensor:
        rhs = _check_tensor(dense, "dense", f"{type(self).__name__}.mm")
        return Tensor._from_handle(getattr(_ffi.get_lib(), self._mm_fn)(self._handle, rhs.handle))

    def __matmul__(self, dense: Tensor) -> Tensor: return self.mm(dense)


class SparseBsrTensor(_BlockSparseBase):
    """2D Block Compressed Sparse Row (BSR) tensor backed by native `fire-sparse` handles."""

    __slots__ = ()
    _free_fn, _parts_fn = "fire_w14_sparse_bsr_free", "fire_w14_sparse_bsr_parts"
    _to_dense_fn, _mm_fn = "fire_w14_sparse_bsr_to_dense", "fire_w14_sparse_bsr_mm"

    def crow_indices(self) -> Tensor: return self._parts()[0]
    def col_indices(self) -> Tensor: return self._parts()[1]

    def addmm(self, bias: Tensor, dense: Tensor, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
        """Computes differentiable `beta * bias + alpha * (self @ dense)`."""
        b = _check_tensor(bias, "bias", "SparseBsrTensor.addmm")
        rhs = _check_tensor(dense, "dense", "SparseBsrTensor.addmm")
        return Tensor._from_handle(
            _ffi.get_lib().fire_w14_sparse_bsr_addmm(b.handle, self._handle, rhs.handle, float(beta), float(alpha))
        )

    @classmethod
    def from_dense(cls, dense: Tensor, blocksize: int | Sequence[int]) -> SparseBsrTensor:
        return to_sparse_bsr(dense, blocksize)

    def __repr__(self) -> str: return f"fire.SparseBsrTensor(shape={self._shape}, blocksize={self._blocksize})"


class SparseBscTensor(_BlockSparseBase):
    """2D Block Compressed Sparse Column (BSC) tensor backed by native `fire-sparse` handles."""

    __slots__ = ()
    _free_fn, _parts_fn = "fire_w14_sparse_bsc_free", "fire_w14_sparse_bsc_parts"
    _to_dense_fn, _mm_fn = "fire_w14_sparse_bsc_to_dense", "fire_w14_sparse_bsc_mm"

    def ccol_indices(self) -> Tensor: return self._parts()[0]
    def row_indices(self) -> Tensor: return self._parts()[1]

    @classmethod
    def from_dense(cls, dense: Tensor, blocksize: int | Sequence[int]) -> SparseBscTensor:
        return to_sparse_bsc(dense, blocksize)

    def __repr__(self) -> str: return f"fire.SparseBscTensor(shape={self._shape}, blocksize={self._blocksize})"


def sparse_bsr_tensor(
    crow_indices: Any, col_indices: Any, values: Any, size: Sequence[int] | None = None,
    *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False,
) -> SparseBsrTensor:
    """Constructs a 2D `SparseBsrTensor` matching `torch.sparse_bsr_tensor`."""
    vals = _as_values_tensor(values, dtype, device, requires_grad)
    dev = vals.device if device is None else device
    crow, col = _as_index_tensor(crow_indices, dev), _as_index_tensor(col_indices, dev)
    rows, cols = _resolve_block_size_2d(size, crow, col, vals, is_bsc=False, op="sparse_bsr_tensor")
    bs = (int(vals.shape[1]), int(vals.shape[2])) if vals.ndim == 3 else None
    return SparseBsrTensor(_ffi.get_lib().fire_w14_sparse_bsr_new(crow.handle, col.handle, vals.handle, rows, cols), (rows, cols), bs)


def to_sparse_bsr(dense: Tensor, blocksize: int | Sequence[int]) -> SparseBsrTensor:
    """Converts a 2D dense tensor into a `SparseBsrTensor` with the given `blocksize`."""
    t = _check_tensor(dense, "dense", "to_sparse_bsr")
    br, bc = _parse_blocksize(blocksize, "to_sparse_bsr")
    sh = (int(t.shape[0]), int(t.shape[1])) if t.ndim == 2 else None
    return SparseBsrTensor(_ffi.get_lib().fire_w14_sparse_bsr_from_dense(t.handle, br, bc), sh, (br, bc))


def sparse_bsc_tensor(
    ccol_indices: Any, row_indices: Any, values: Any, size: Sequence[int] | None = None,
    *, dtype: str | None = None, device: str | None = None, requires_grad: bool = False,
) -> SparseBscTensor:
    """Constructs a 2D `SparseBscTensor` matching `torch.sparse_bsc_tensor`."""
    vals = _as_values_tensor(values, dtype, device, requires_grad)
    dev = vals.device if device is None else device
    ccol, row = _as_index_tensor(ccol_indices, dev), _as_index_tensor(row_indices, dev)
    rows, cols = _resolve_block_size_2d(size, ccol, row, vals, is_bsc=True, op="sparse_bsc_tensor")
    bs = (int(vals.shape[1]), int(vals.shape[2])) if vals.ndim == 3 else None
    return SparseBscTensor(_ffi.get_lib().fire_w14_sparse_bsc_new(ccol.handle, row.handle, vals.handle, rows, cols), (rows, cols), bs)


def to_sparse_bsc(dense: Tensor, blocksize: int | Sequence[int]) -> SparseBscTensor:
    """Converts a 2D dense tensor into a `SparseBscTensor` with the given `blocksize`."""
    t = _check_tensor(dense, "dense", "to_sparse_bsc")
    br, bc = _parse_blocksize(blocksize, "to_sparse_bsc")
    sh = (int(t.shape[0]), int(t.shape[1])) if t.ndim == 2 else None
    return SparseBscTensor(_ffi.get_lib().fire_w14_sparse_bsc_from_dense(t.handle, br, bc), sh, (br, bc))


def sampled_addmm(
    input_csr: SparseCsrTensor | SparseCooTensor | SparseCscTensor,
    mat1: Tensor, mat2: Tensor, *, beta: float = 1.0, alpha: float = 1.0,
) -> SparseCsrTensor:
    """Computes sampled dense-dense `beta * input_csr + alpha * ((mat1 @ mat2) * spy(input_csr))`."""
    if isinstance(input_csr, SparseCsrTensor):
        csr = input_csr
    elif isinstance(input_csr, (SparseCooTensor, SparseCscTensor)):
        csr = input_csr.to_csr()
    else:
        raise _ffi.FireError(f"sampled_addmm expects a sparse tensor, got {type(input_csr).__name__}", code="INVALID_ARGUMENT")
    m1, m2 = _check_tensor(mat1, "mat1", "sampled_addmm"), _check_tensor(mat2, "mat2", "sampled_addmm")
    h = _ffi.get_lib().fire_w14_sparse_sampled_addmm(csr.handle, m1.handle, m2.handle, float(beta), float(alpha))
    return SparseCsrTensor(h, csr.shape)


class SparseSemiStructuredTensor:
    """2:4 semi-structured sparse tensor backed by native `fire-sparse` handles."""

    __slots__ = ("_handle", "_shape")

    def __init__(self, handle: int, shape: tuple[int, int] | None = None) -> None:
        self._handle = _ffi.check_handle(handle)
        self._shape: tuple[int, int] = self._parts()[2] if shape is None else (int(shape[0]), int(shape[1]))

    def __del__(self, _free: Callable[[int, str], None] = _safe_free) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            _free(h, "fire_w14_sparse_semi_free")

    def _parts(self) -> tuple[Tensor, Tensor, tuple[int, int]]:
        comp_h, meta_h, rows, cols = c_uint64(0), c_uint64(0), c_size_t(0), c_size_t(0)
        _ffi.check_status(
            _ffi.get_lib().fire_w14_sparse_semi_parts(self._handle, byref(comp_h), byref(meta_h), byref(rows), byref(cols))
        )
        comp, meta = _ffi.wrap_handles_safe([comp_h.value, meta_h.value], Tensor._from_handle)
        return (comp, meta, (int(rows.value), int(cols.value)))

    @classmethod
    def from_dense(cls, dense: Tensor, prune: bool = True) -> SparseSemiStructuredTensor:
        t = _check_tensor(dense, "dense", "SparseSemiStructuredTensor.from_dense")
        h = _ffi.get_lib().fire_w14_sparse_semi_from_dense(t.handle, int(bool(prune)))
        return cls(h, (int(t.shape[0]), int(t.shape[1])) if t.ndim == 2 else None)

    @property
    def handle(self) -> int: return self._handle
    @property
    def shape(self) -> tuple[int, int]: return self._shape
    @property
    def ndim(self) -> int: return 2
    @property
    def dtype(self) -> str: return self.compressed_values().dtype
    @property
    def device(self) -> str: return self.compressed_values().device

    def size(self, dim: int | None = None) -> tuple[int, int] | int: return _size_method(self._shape, dim)
    def compressed_values(self) -> Tensor: return self._parts()[0]
    def metadata(self) -> Tensor: return self._parts()[1]
    def to_dense(self) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_w14_sparse_semi_to_dense(self._handle))

    def mm(self, rhs: Tensor) -> Tensor:
        b = _check_tensor(rhs, "rhs", "SparseSemiStructuredTensor.mm")
        return Tensor._from_handle(_ffi.get_lib().fire_w14_sparse_semi_mm(self._handle, b.handle))

    def linear(self, input: Tensor, bias: Tensor | None = None) -> Tensor:
        x = _check_tensor(input, "input", "SparseSemiStructuredTensor.linear")
        bh = 0 if bias is None else _check_tensor(bias, "bias", "SparseSemiStructuredTensor.linear").handle
        return Tensor._from_handle(_ffi.get_lib().fire_w14_sparse_semi_linear(x.handle, self._handle, bh))

    def __matmul__(self, rhs: Tensor) -> Tensor: return self.mm(rhs)
    def __repr__(self) -> str: return f"fire.SparseSemiStructuredTensor(shape={self._shape})"


def to_sparse_semi_structured(dense: Tensor, prune: bool = True) -> SparseSemiStructuredTensor:
    """Packs a 2D dense tensor (`K % 4 == 0`) into a 2:4 `SparseSemiStructuredTensor`."""
    return SparseSemiStructuredTensor.from_dense(dense, prune=prune)


def _tensor_to_sparse_bsr(self: Tensor, blocksize: int | Sequence[int]) -> SparseBsrTensor: return to_sparse_bsr(self, blocksize)
def _tensor_to_sparse_bsc(self: Tensor, blocksize: int | Sequence[int]) -> SparseBscTensor: return to_sparse_bsc(self, blocksize)


def attach_sparse_wave14(fire_mod: Any, tensor_cls: type[Tensor]) -> None:
    """Attaches Wave 14 BSR, BSC, `sampled_addmm`, and 2:4 semi-structured sparse APIs."""
    sp_mod = getattr(fire_mod, "sparse", _sparse)
    exports: dict[str, Any] = {
        "SparseBsrTensor": SparseBsrTensor, "SparseBscTensor": SparseBscTensor,
        "SparseSemiStructuredTensor": SparseSemiStructuredTensor,
        "sparse_bsr_tensor": sparse_bsr_tensor, "sparse_bsc_tensor": sparse_bsc_tensor,
        "to_sparse_bsr": to_sparse_bsr, "to_sparse_bsc": to_sparse_bsc,
        "sampled_addmm": sampled_addmm, "to_sparse_semi_structured": to_sparse_semi_structured,
    }
    for name, val in exports.items():
        for target in (sp_mod, fire_mod):
            setattr(target, name, val)
            if hasattr(target, "__all__") and name not in target.__all__:
                target.__all__.append(name)
    if not getattr(sp_mod, "_w14_mm_wrapped", False):
        orig_mm, orig_addmm = sp_mod.mm, sp_mod.addmm

        def _mm_dispatch(mat1: Any, mat2: Tensor) -> Tensor:
            return mat1.mm(mat2) if isinstance(mat1, (SparseBsrTensor, SparseBscTensor, SparseSemiStructuredTensor)) else orig_mm(mat1, mat2)

        def _addmm_dispatch(input: Tensor, mat1: Any, mat2: Tensor, *, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
            return mat1.addmm(input, mat2, beta=beta, alpha=alpha) if isinstance(mat1, SparseBsrTensor) else orig_addmm(input, mat1, mat2, beta=beta, alpha=alpha)

        sp_mod.mm = sp_mod.spmm = _mm_dispatch
        sp_mod.addmm = sp_mod.sparse_addmm = _addmm_dispatch
        sp_mod._w14_mm_wrapped = True
    tensor_cls.to_sparse_bsr = _tensor_to_sparse_bsr  # type: ignore[attr-defined]
    tensor_cls.to_sparse_bsc = _tensor_to_sparse_bsc  # type: ignore[attr-defined]


__all__ = [
    "SparseBsrTensor", "SparseBscTensor", "SparseSemiStructuredTensor",
    "sparse_bsr_tensor", "sparse_bsc_tensor", "to_sparse_bsr", "to_sparse_bsc",
    "sampled_addmm", "to_sparse_semi_structured", "attach_sparse_wave14",
]
