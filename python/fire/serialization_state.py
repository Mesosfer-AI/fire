"""Wave 11 Group 23 checkpoint bundle I/O, global RNG/runtime state, factories, and predicates."""

from __future__ import annotations

from ctypes import c_char_p, c_uint64
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

from . import _ffi, _ffi_dropin
from .masked import MaskedTensor
from .tensor import Generator, Tensor

_RESERVED_TAGS: frozenset[str] = frozenset({
    "__fire_tensor__", "__fire_float__", "__fire_tuple__", "__fire_masked__", "__fire_dict__",
})


def _path_bytes(path: str | Path) -> bytes:
    return str(Path(path)).encode("utf-8")


# ============================================================================
# Safe Pickle-Free Checkpoint Serialization (`fire.save` / `fire.load`)
# ============================================================================

def _encode_bundle_obj(obj: Any, tensors: list[tuple[str, Tensor]]) -> Any:
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj):
            return {"__fire_float__": "nan"}
        if math.isinf(obj):
            return {"__fire_float__": "inf" if obj > 0 else "-inf"}
        return obj
    if isinstance(obj, Tensor):
        key = f"t{len(tensors)}"
        tensors.append((key, obj))
        return {"__fire_tensor__": key, "device": obj.device}
    if isinstance(obj, MaskedTensor):
        return {
            "__fire_masked__": {
                "data": _encode_bundle_obj(obj.get_data(), tensors),
                "mask": _encode_bundle_obj(obj.get_mask(), tensors),
            }
        }
    if isinstance(obj, tuple):
        return {"__fire_tuple__": [_encode_bundle_obj(v, tensors) for v in obj]}
    if isinstance(obj, list):
        return [_encode_bundle_obj(v, tensors) for v in obj]
    if isinstance(obj, dict):
        all_plain_str = all(isinstance(k, str) for k in obj)
        collides = any(k in _RESERVED_TAGS for k in obj if isinstance(k, str))
        if all_plain_str and not collides:
            return {k: _encode_bundle_obj(v, tensors) for k, v in obj.items()}
        return {
            "__fire_dict__": [
                [_encode_bundle_obj(k, tensors), _encode_bundle_obj(v, tensors)] for k, v in obj.items()
            ]
        }
    raise _ffi.FireError(
        f"fire.save(): unsupported object type '{type(obj).__name__}' (pickle is disabled for safety)",
        code="INVALID_ARGUMENT",
    )


def _decode_bundle_obj(
    node: Any,
    tensors: dict[str, Tensor],
    mapper: Callable[[Tensor, str], Tensor] | None,
) -> Any:
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, list):
        return [_decode_bundle_obj(v, tensors, mapper) for v in node]
    if isinstance(node, dict):
        if len(node) == 1 and "__fire_float__" in node:
            tag = node["__fire_float__"]
            if tag == "nan":
                return float("nan")
            if tag == "inf":
                return float("inf")
            if tag == "-inf":
                return float("-inf")
            raise _ffi.FireError(f"Invalid checkpoint float tag '{tag}'", code="IO_ERROR")
        if "__fire_tensor__" in node and (len(node) == 1 or (len(node) == 2 and "device" in node)):
            tid = str(node["__fire_tensor__"])
            if tid not in tensors:
                raise _ffi.FireError(f"Checkpoint manifest references missing tensor '{tid}'", code="IO_ERROR")
            t = tensors[tid]
            if mapper is not None:
                loc = str(node.get("device", t.device))
                t = mapper(t, loc)
            return t
        if len(node) == 1 and "__fire_masked__" in node:
            inner = node["__fire_masked__"]
            return MaskedTensor(
                _decode_bundle_obj(inner["data"], tensors, mapper),
                _decode_bundle_obj(inner["mask"], tensors, mapper),
            )
        if len(node) == 1 and "__fire_tuple__" in node:
            return tuple(_decode_bundle_obj(v, tensors, mapper) for v in node["__fire_tuple__"])
        if len(node) == 1 and "__fire_dict__" in node:
            return {
                _decode_bundle_obj(k, tensors, mapper): _decode_bundle_obj(v, tensors, mapper)
                for k, v in node["__fire_dict__"]
            }
        return {k: _decode_bundle_obj(v, tensors, mapper) for k, v in node.items()}
    return node


def save(obj: Any, f: str | Path) -> None:
    """Serializes arbitrary nested tensors and containers to a pickle-free Fire Safetensors bundle."""
    tensors: list[tuple[str, Tensor]] = []
    manifest = _encode_bundle_obj(obj, tensors)
    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    count = len(tensors)
    if count == 0:
        names_arr, handles_arr = None, None
    else:
        name_bytes = [name.encode("utf-8") for name, _ in tensors]
        names_arr = (c_char_p * count)(*name_bytes)
        handles_arr = (c_uint64 * count)(*[t.handle for _, t in tensors])
    _ffi.check_status(
        _ffi.get_lib().fire_checkpoint_save_manifest(_path_bytes(f), manifest_bytes, names_arr, handles_arr, count)
    )


def load(
    f: str | Path,
    map_location: str | Callable[[Tensor, str], Tensor] | None = None,
    *,
    weights_only: bool = True,
) -> Any:
    """Loads a Fire Safetensors checkpoint bundle or plain `.safetensors` file (zero pickle)."""
    _ = weights_only
    mapper: Callable[[Tensor, str], Tensor] | None = None
    if map_location is None:
        has_map, dev_code = 0, 0
    elif isinstance(map_location, str):
        has_map, dev_code = 1, _ffi.parse_device(map_location)
    elif callable(map_location):
        has_map, dev_code = 1, 0
        mapper = map_location
    else:
        raise _ffi.FireError(f"Unsupported map_location type: {type(map_location).__name__}", code="INVALID_ARGUMENT")

    payload = _ffi.take_json_string(
        _ffi.get_lib().fire_checkpoint_load_manifest_json(_path_bytes(f), has_map, dev_code)
    )
    raw_tensors: dict[str, int] = payload["tensors"]
    keys = list(raw_tensors.keys())
    wrapped = _ffi.wrap_handles_safe([int(raw_tensors[k]) for k in keys], Tensor._from_handle)
    tensors = dict(zip(keys, wrapped))
    manifest = json.loads(payload["manifest"])
    return _decode_bundle_obj(manifest, tensors, mapper)


# ============================================================================
# Unified Global RNG & Runtime Configuration
# ============================================================================

def _check_u64(val: int) -> int:
    ival = int(val)
    if ival == 0:
        _, msg = _ffi.last_error()
        if msg:
            _ffi.raise_last_error()
    return ival


def manual_seed(seed: int) -> int:
    """Sets the seed of Fire's unified process-wide default RNG (`torch.manual_seed`)."""
    return _check_u64(_ffi.get_lib().fire_manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF))
def seed() -> int: return _check_u64(_ffi.get_lib().fire_seed_random())
def initial_seed() -> int: return _check_u64(_ffi.get_lib().fire_initial_seed())
def get_rng_state() -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_get_rng_state())
def set_rng_state(new_state: Tensor) -> None: _ffi.check_status(_ffi.get_lib().fire_set_rng_state(new_state.handle))
def set_default_dtype(dtype: str) -> None: _ffi.check_status(_ffi.get_lib().fire_set_default_dtype(_ffi.parse_dtype(dtype)))
def get_default_dtype() -> str: return _ffi.CODE_TO_DTYPE[_ffi.check_nonneg(_ffi.get_lib().fire_get_default_dtype())]
def set_default_device(device: str) -> None: _ffi.check_status(_ffi.get_lib().fire_set_default_device(_ffi.parse_device(device)))
def get_default_device() -> str: return _ffi.CODE_TO_DEVICE[_ffi.check_nonneg(_ffi.get_lib().fire_get_default_device())]
def set_num_threads(threads: int) -> None: _ffi.check_status(_ffi.get_lib().fire_set_num_threads(_ffi.check_size_t(threads, "threads")))
def get_num_threads() -> int: return _ffi.check_nonneg(_ffi.get_lib().fire_get_num_threads())


def set_float32_matmul_precision(precision: str) -> None:
    """Sets the float32 matmul precision hint (`'highest'`, `'high'`, or `'medium'`)."""
    key = precision.strip().lower()
    if key not in _ffi_dropin.MATMUL_PRECISION_CODES:
        raise _ffi.FireError(f"Unknown float32 matmul precision '{precision}'", code="INVALID_ARGUMENT")
    _ffi.check_status(_ffi.get_lib().fire_set_float32_matmul_precision(_ffi_dropin.MATMUL_PRECISION_CODES[key]))


def get_float32_matmul_precision() -> str:
    """Returns the current float32 matmul precision hint (`'highest'`, `'high'`, or `'medium'`)."""
    code = _ffi.check_nonneg(_ffi.get_lib().fire_get_float32_matmul_precision())
    return _ffi_dropin.CODE_TO_MATMUL_PRECISION[code]


# ============================================================================
# Factories, Matrix Builders & Predicates
# ============================================================================

def _finish(handle: int, requires_grad: bool = False) -> Tensor:
    out = Tensor._from_handle(handle)
    return out.requires_grad_(True) if requires_grad else out


def eye(
    n: int,
    m: int | None = None,
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Returns a 2-D `[n, m]` tensor with ones on the main diagonal (`torch.eye`)."""
    nv = _ffi.check_size_t(n, "n")
    mv = nv if m is None else _ffi.check_size_t(m, "m")
    dt = get_default_dtype() if dtype is None else dtype
    dev = get_default_device() if device is None else device
    return _finish(_ffi.get_lib().fire_eye(nv, mv, _ffi.parse_dtype(dt), _ffi.parse_device(dev)), requires_grad)


def randperm(
    n: int,
    *,
    generator: Generator | None = None,
    dtype: str = "i64",
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Returns a random permutation of integers `0..n-1` (`torch.randperm`)."""
    nv = _ffi.check_size_t(n, "n")
    gh = 0 if generator is None else generator.handle
    dev = get_default_device() if device is None else device
    return _finish(_ffi.get_lib().fire_randperm(nv, gh, _ffi.parse_dtype(dtype), _ffi.parse_device(dev)), requires_grad)


def _rand_like_call(
    kind: str,
    input: Tensor,
    low: int,
    high: int,
    dtype: str | None,
    device: str | None,
    generator: Generator | None,
    requires_grad: bool,
) -> Tensor:
    has_dt, dt_code = (0, 0) if dtype is None else (1, _ffi.parse_dtype(dtype))
    has_dev, dev_code = (0, 0) if device is None else (1, _ffi.parse_device(device))
    gh = 0 if generator is None else generator.handle
    return _finish(
        _ffi.get_lib().fire_rand_like_op(
            _ffi_dropin.RAND_LIKE_CODES[kind], input.handle, int(low), int(high),
            has_dt, dt_code, has_dev, dev_code, gh,
        ),
        requires_grad,
    )


def rand_like(
    input: Tensor,
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
    generator: Generator | None = None,
) -> Tensor:
    return _rand_like_call("rand_like", input, 0, 0, dtype, device, generator, requires_grad)


def randn_like(
    input: Tensor,
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
    generator: Generator | None = None,
) -> Tensor:
    return _rand_like_call("randn_like", input, 0, 0, dtype, device, generator, requires_grad)


def randint_like(
    input: Tensor,
    low: int,
    high: int | None = None,
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
    generator: Generator | None = None,
) -> Tensor:
    lo, hi = (0, int(low)) if high is None else (int(low), int(high))
    return _rand_like_call("randint_like", input, lo, hi, dtype, device, generator, requires_grad)


def logspace(
    start: float | int,
    end: float | int,
    steps: int,
    base: float = 10.0,
    *,
    dtype: str | None = None,
    device: str | None = None,
    requires_grad: bool = False,
) -> Tensor:
    """Returns a 1-D tensor of `steps` logarithmically spaced points (`torch.logspace`)."""
    st = _ffi.check_size_t(steps, "steps")
    dt = get_default_dtype() if dtype is None else dtype
    dev = get_default_device() if device is None else device
    return _finish(
        _ffi.get_lib().fire_logspace(float(start), float(end), st, float(base), _ffi.parse_dtype(dt), _ffi.parse_device(dev)),
        requires_grad,
    )


def tril_indices(
    row: int, col: int, offset: int = 0, *, dtype: str = "i64", device: str | None = None
) -> Tensor:
    dev = get_default_device() if device is None else device
    return Tensor._from_handle(
        _ffi.get_lib().fire_tri_indices(
            0, _ffi.check_size_t(row, "row"), _ffi.check_size_t(col, "col"),
            _ffi.check_ssize_t(offset, "offset"), _ffi.parse_dtype(dtype), _ffi.parse_device(dev),
        )
    )


def triu_indices(
    row: int, col: int, offset: int = 0, *, dtype: str = "i64", device: str | None = None
) -> Tensor:
    dev = get_default_device() if device is None else device
    return Tensor._from_handle(
        _ffi.get_lib().fire_tri_indices(
            1, _ffi.check_size_t(row, "row"), _ffi.check_size_t(col, "col"),
            _ffi.check_ssize_t(offset, "offset"), _ffi.parse_dtype(dtype), _ffi.parse_device(dev),
        )
    )


def diag_embed(input: Tensor, offset: int = 0, dim1: int = -2, dim2: int = -1) -> Tensor:
    return Tensor._from_handle(
        _ffi.get_lib().fire_diag_embed(
            input.handle, _ffi.check_ssize_t(offset, "offset"),
            _ffi.check_ssize_t(dim1, "dim1"), _ffi.check_ssize_t(dim2, "dim2"),
        )
    )


def diagflat(input: Tensor, offset: int = 0) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_diagflat(input.handle, _ffi.check_ssize_t(offset, "offset")))


def unravel_index(indices: Tensor, shape: int | Sequence[int]) -> tuple[Tensor, ...]:
    dims = [int(shape)] if isinstance(shape, int) and not isinstance(shape, bool) else [int(d) for d in shape]
    arr, rank = _ffi.shape_array(dims)
    handles = _ffi.take_json_string(_ffi.get_lib().fire_unravel_index_json(indices.handle, arr, rank))
    return tuple(_ffi.wrap_handles_safe([int(h) for h in handles], Tensor._from_handle))


def isfinite(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_dropin_pred(0, input.handle))
def isposinf(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_dropin_pred(1, input.handle))
def isneginf(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_dropin_pred(2, input.handle))
def signbit(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_dropin_pred(3, input.handle))
def sgn(input: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_dropin_pred(4, input.handle))
def logical_xor(input: Tensor, other: Tensor) -> Tensor: return Tensor._from_handle(_ffi.get_lib().fire_logical_xor(input.handle, other.handle))
def isclose(input: Tensor, other: Tensor, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> Tensor:
    return Tensor._from_handle(_ffi.get_lib().fire_isclose(input.handle, other.handle, float(rtol), float(atol), int(bool(equal_nan))))
def allclose(input: Tensor, other: Tensor, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> bool:
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_allclose(input.handle, other.handle, float(rtol), float(atol), int(bool(equal_nan)))))
def equal(input: Tensor, other: Tensor) -> bool:
    return bool(_ffi.check_nonneg(_ffi.get_lib().fire_tensor_equal(input.handle, other.handle)))


__all__ = [
    "save", "load",
    "manual_seed", "seed", "initial_seed", "get_rng_state", "set_rng_state",
    "set_default_dtype", "get_default_dtype", "set_default_device", "get_default_device",
    "set_num_threads", "get_num_threads", "set_float32_matmul_precision", "get_float32_matmul_precision",
    "eye", "randperm", "rand_like", "randn_like", "randint_like", "logspace",
    "tril_indices", "triu_indices", "diag_embed", "diagflat", "unravel_index",
    "isfinite", "isposinf", "isneginf", "signbit", "sgn", "logical_xor", "isclose", "allclose", "equal",
]
