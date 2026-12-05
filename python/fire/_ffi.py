"""Low-level ctypes loader and C-ABI bindings for the native `fire_ffi` Rust library."""

from __future__ import annotations

import ctypes
from ctypes import (
    CDLL,
    POINTER,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_size_t,
    c_ssize_t,
    c_uint64,
    c_void_p,
)
import json
import os
from pathlib import Path
import sys
from typing import Any, Sequence


class FireError(RuntimeError):
    """Structured exception raised when a native Fire Rust operation fails."""

    def __init__(self, message: str, code: str = "BACKEND_ERROR") -> None:
        super().__init__(message)
        self.code = code
        self.message = message


DEVICE_TO_CODE: dict[str, int] = {
    "cpu": 0,
    "igpu": 1,
    "gpu": 1,
    "opencl": 1,
    "meta": 2,
    "cuda": 3,
    "cuda:0": 3,
    "rocm": 4,
    "rocm:0": 4,
}
CODE_TO_DEVICE: dict[int, str] = {0: "cpu", 1: "igpu", 2: "meta", 3: "cuda:0", 4: "rocm:0"}

DTYPE_TO_CODE: dict[str, int] = {
    "f32": 0,
    "float32": 0,
    "float": 0,
    "f16": 1,
    "float16": 1,
    "half": 1,
    "bf16": 2,
    "bfloat16": 2,
    "i32": 3,
    "int32": 3,
    "int": 3,
    "i8": 4,
    "int8": 4,
    "u8": 5,
    "uint8": 5,
    "bool": 6,
    "i64": 7,
    "int64": 7,
    "long": 7,
    "f64": 8,
    "float64": 8,
    "double": 8,
}
CODE_TO_DTYPE: dict[int, str] = {
    0: "f32",
    1: "f16",
    2: "bf16",
    3: "i32",
    4: "i8",
    5: "u8",
    6: "bool",
    7: "i64",
    8: "f64",
}
DTYPE_BYTE_SIZE: dict[str, int] = {
    "f32": 4,
    "f16": 2,
    "bf16": 2,
    "i32": 4,
    "i8": 1,
    "u8": 1,
    "bool": 1,
    "i64": 8,
    "f64": 8,
}
INT_DTYPES: frozenset[str] = frozenset({"i64", "i32", "i8", "u8"})
_I64_MIN: int = -(1 << 63)
_I64_MAX: int = (1 << 63) - 1
_MAX_SIZE_T: int = (1 << (ctypes.sizeof(c_size_t) * 8)) - 1
_MIN_SSIZE_T: int = -(1 << (ctypes.sizeof(c_ssize_t) * 8 - 1))
_MAX_SSIZE_T: int = (1 << (ctypes.sizeof(c_ssize_t) * 8 - 1)) - 1


def is_exact_int(val: Any) -> bool:
    """Returns True when `val` is a non-bool Python `int` representable as signed `i64`."""
    return isinstance(val, int) and not isinstance(val, bool) and _I64_MIN <= val <= _I64_MAX
COMPARE_OP_CODES: dict[str, int] = {
    "eq": 0,
    "ne": 1,
    "lt": 2,
    "le": 3,
    "gt": 4,
    "ge": 5,
}

UNARY_OP_CODES: dict[str, int] = {
    "neg": 0,
    "abs": 1,
    "exp": 2,
    "log": 3,
    "sqrt": 4,
    "rsqrt": 5,
    "silu": 6,
    "gelu": 7,
    "relu": 8,
    "tanh": 9,
    "sigmoid": 10,
}

BINARY_OP_CODES: dict[str, int] = {
    "add": 0,
    "sub": 1,
    "mul": 2,
    "div": 3,
    "maximum": 4,
    "minimum": 5,
}

REDUCE_OP_CODES: dict[str, int] = {
    "sum": 0,
    "mean": 1,
    "var": 2,
    "max": 3,
}


def parse_device(device: str) -> int:
    key = device.strip().lower()
    if key not in DEVICE_TO_CODE:
        raise FireError(f"Unknown device '{device}'", code="INVALID_ARGUMENT")
    return DEVICE_TO_CODE[key]


def parse_dtype(dtype: str) -> int:
    key = dtype.strip().lower()
    if key not in DTYPE_TO_CODE:
        raise FireError(f"Unknown dtype '{dtype}'", code="DTYPE_MISMATCH")
    return DTYPE_TO_CODE[key]


def _default_lib_name() -> str:
    if sys.platform == "win32":
        return "fire_ffi.dll"
    if sys.platform == "darwin":
        return "libfire_ffi.dylib"
    return "libfire_ffi.so"


def _candidate_lib_paths() -> list[Path]:
    lib_name = _default_lib_name()
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    candidates: list[Path] = []
    env_override = os.environ.get("FIRE_FFI_LIB")
    if env_override:
        candidates.append(Path(env_override))
    candidates.extend(
        [
            here / lib_name,
            repo_root / "target" / "release" / lib_name,
            repo_root / "target" / "debug" / lib_name,
        ]
    )
    return candidates


def _configure_signatures(lib: CDLL) -> CDLL:
    specs: list[tuple[str, list[Any], Any]] = [
        ("fire_last_error", [], c_char_p),
        ("fire_last_error_code", [], c_char_p),
        ("fire_tensor_from_f32", [POINTER(c_float), c_size_t, POINTER(c_size_t), c_size_t, c_int32], c_uint64),
        ("fire_tensor_from_i32", [POINTER(c_int32), c_size_t, POINTER(c_size_t), c_size_t, c_int32], c_uint64),
        ("fire_tensor_from_bytes", [c_void_p, c_size_t, POINTER(c_size_t), c_size_t, c_int32, c_int32], c_uint64),
        ("fire_tensor_zeros", [POINTER(c_size_t), c_size_t, c_int32, c_int32], c_uint64),
        ("fire_tensor_ones", [POINTER(c_size_t), c_size_t, c_int32, c_int32], c_uint64),
        ("fire_tensor_randn", [POINTER(c_size_t), c_size_t, c_uint64, c_int32], c_uint64),
        ("fire_tensor_free", [c_uint64], c_int32),
        ("fire_tensor_clone", [c_uint64], c_uint64),
        ("fire_tensor_rank", [c_uint64], c_int64),
        ("fire_tensor_shape", [c_uint64, POINTER(c_size_t), c_size_t], c_int64),
        ("fire_tensor_strides", [c_uint64, POINTER(c_size_t), c_size_t], c_int64),
        ("fire_tensor_storage_offset", [c_uint64], c_int64),
        ("fire_tensor_storage_id", [c_uint64], c_uint64),
        ("fire_tensor_storage_numel", [c_uint64], c_int64),
        ("fire_tensor_storage_version", [c_uint64], c_int64),
        ("fire_tensor_is_view", [c_uint64], c_int32),
        ("fire_tensor_is_contiguous", [c_uint64], c_int32),
        ("fire_tensor_dtype", [c_uint64], c_int32),
        ("fire_tensor_device", [c_uint64], c_int32),
        ("fire_tensor_numel", [c_uint64], c_int64),
        ("fire_tensor_requires_grad", [c_uint64], c_int32),
        ("fire_tensor_set_requires_grad", [c_uint64, c_int32], c_int32),
        ("fire_tensor_detach", [c_uint64], c_uint64),
        ("fire_tensor_to_device", [c_uint64, c_int32], c_uint64),
        ("fire_tensor_to_dtype", [c_uint64, c_int32], c_uint64),
        ("fire_tensor_contiguous", [c_uint64], c_uint64),
        ("fire_tensor_copy_to_f32", [c_uint64, POINTER(c_float), c_size_t], c_int64),
        ("fire_tensor_copy_to_i32", [c_uint64, POINTER(c_int32), c_size_t], c_int64),
        ("fire_tensor_copy_to_bytes", [c_uint64, c_void_p, c_size_t], c_int64),
        ("fire_tensor_view", [c_uint64, POINTER(c_size_t), c_size_t], c_uint64),
        ("fire_tensor_reshape", [c_uint64, POINTER(c_size_t), c_size_t], c_uint64),
        ("fire_tensor_view_signed", [c_uint64, POINTER(c_ssize_t), c_size_t], c_uint64),
        ("fire_tensor_reshape_signed", [c_uint64, POINTER(c_ssize_t), c_size_t], c_uint64),
        ("fire_tensor_unsqueeze", [c_uint64, c_ssize_t], c_uint64),
        ("fire_tensor_squeeze", [c_uint64], c_uint64),
        ("fire_tensor_squeeze_dim", [c_uint64, c_ssize_t], c_uint64),
        ("fire_tensor_flatten", [c_uint64, c_ssize_t, c_ssize_t], c_uint64),
        ("fire_tensor_select", [c_uint64, c_ssize_t, c_ssize_t], c_uint64),
        ("fire_tensor_slice", [c_uint64, c_ssize_t, c_int32, c_ssize_t, c_int32, c_ssize_t, c_size_t], c_uint64),
        ("fire_tensor_permute", [c_uint64, POINTER(c_size_t), c_size_t], c_uint64),
        ("fire_tensor_transpose", [c_uint64, c_ssize_t, c_ssize_t], c_uint64),
        ("fire_tensor_narrow", [c_uint64, c_ssize_t, c_size_t, c_size_t], c_uint64),
        ("fire_tensor_expand", [c_uint64, POINTER(c_size_t), c_size_t], c_uint64),
        ("fire_tensor_narrow_signed", [c_uint64, c_ssize_t, c_ssize_t, c_size_t], c_uint64),
        ("fire_tensor_expand_signed", [c_uint64, POINTER(c_ssize_t), c_size_t], c_uint64),
        ("fire_tensor_add_scaled_inplace", [c_uint64, c_uint64, c_float], c_int32),
        ("fire_tensor_backward", [c_uint64], c_int32),
        ("fire_tensor_grad", [c_uint64], c_uint64),
        ("fire_tensor_set_grad", [c_uint64, c_uint64], c_int32),
        ("fire_tensor_zero_grad", [c_uint64], c_int32),
        ("fire_set_grad_enabled", [c_int32], c_int32),
        ("fire_is_grad_enabled", [], c_int32),
        ("fire_op_unary", [c_int32, c_uint64], c_uint64),
        ("fire_op_binary", [c_int32, c_uint64, c_uint64], c_uint64),
        ("fire_op_reduce", [c_int32, c_uint64, c_ssize_t, c_int32], c_uint64),
        ("fire_op_argmax", [c_uint64, c_ssize_t, c_int32], c_uint64),
        ("fire_op_softmax", [c_uint64, c_ssize_t, c_int32], c_uint64),
        ("fire_op_matmul", [c_uint64, c_uint64], c_uint64),
        ("fire_op_rms_norm", [c_uint64, c_uint64, c_float], c_uint64),
        ("fire_op_layer_norm", [c_uint64, c_uint64, c_uint64, c_float], c_uint64),
        ("fire_op_cross_entropy", [c_uint64, c_uint64], c_uint64),
        ("fire_op_sdpa", [c_uint64, c_uint64, c_uint64, c_int32], c_uint64),
        ("fire_op_embedding", [c_uint64, c_uint64], c_uint64),
        ("fire_generator_new", [c_uint64], c_uint64),
        ("fire_generator_free", [c_uint64], c_int32),
        ("fire_generator_manual_seed", [c_uint64, c_uint64], c_int32),
        ("fire_generator_initial_seed", [c_uint64], c_uint64),
        ("fire_generator_get_state", [c_uint64], c_uint64),
        ("fire_generator_set_state", [c_uint64, c_uint64], c_int32),
        ("fire_tensor_empty", [POINTER(c_size_t), c_size_t, c_int32, c_int32], c_uint64),
        ("fire_tensor_full_dtype", [POINTER(c_size_t), c_size_t, c_double, c_int32, c_int32], c_uint64),
        ("fire_tensor_full_i64", [POINTER(c_size_t), c_size_t, c_int64, c_int32, c_int32], c_uint64),
        ("fire_tensor_arange", [c_double, c_double, c_double, c_int32, c_int32], c_uint64),
        ("fire_tensor_arange_i64", [c_int64, c_int64, c_int64, c_int32, c_int32], c_uint64),
        ("fire_tensor_linspace", [c_double, c_double, c_size_t, c_int32, c_int32], c_uint64),
        ("fire_tensor_rand_gen", [POINTER(c_size_t), c_size_t, c_uint64, c_int32], c_uint64),
        ("fire_tensor_randn_gen", [POINTER(c_size_t), c_size_t, c_uint64, c_int32], c_uint64),
        ("fire_tensor_randint_gen", [POINTER(c_size_t), c_size_t, c_int64, c_int64, c_int32, c_uint64, c_int32], c_uint64),
        ("fire_tensor_bernoulli_gen", [POINTER(c_size_t), c_size_t, c_float, c_int32, c_uint64, c_int32], c_uint64),
        ("fire_tensor_multinomial", [c_uint64, c_size_t, c_int32, c_uint64], c_uint64),
        ("fire_tensor_fill_inplace", [c_uint64, c_double], c_int32),
        ("fire_tensor_fill_i64_inplace", [c_uint64, c_int64], c_int32),
        ("fire_tensor_zero_inplace", [c_uint64], c_int32),
        ("fire_tensor_copy_inplace", [c_uint64, c_uint64], c_int32),
        ("fire_tensor_uniform_inplace", [c_uint64, c_float, c_float, c_uint64], c_int32),
        ("fire_tensor_normal_inplace", [c_uint64, c_float, c_float, c_uint64], c_int32),
        ("fire_op_cat", [POINTER(c_uint64), c_size_t, c_ssize_t], c_uint64),
        ("fire_op_stack", [POINTER(c_uint64), c_size_t, c_ssize_t], c_uint64),
        ("fire_op_repeat_interleave", [c_uint64, c_size_t, c_ssize_t], c_uint64),
        ("fire_op_triu", [c_uint64, c_ssize_t], c_uint64),
        ("fire_op_tril", [c_uint64, c_ssize_t], c_uint64),
        ("fire_op_compare", [c_int32, c_uint64, c_uint64], c_uint64),
        ("fire_op_compare_scalar", [c_int32, c_uint64, c_double], c_uint64),
        ("fire_op_compare_scalar_i64", [c_int32, c_uint64, c_int64], c_uint64),
        ("fire_op_isnan", [c_uint64], c_uint64),
        ("fire_op_isinf", [c_uint64], c_uint64),
        ("fire_op_logical_not", [c_uint64], c_uint64),
        ("fire_op_logical_and", [c_uint64, c_uint64], c_uint64),
        ("fire_op_logical_or", [c_uint64, c_uint64], c_uint64),
        ("fire_op_any_all", [c_uint64, c_int32], c_int32),
        ("fire_op_any_all_tensor", [c_uint64, c_int32], c_uint64),
        ("fire_op_any_all_dim", [c_uint64, c_ssize_t, c_int32, c_int32], c_uint64),
        ("fire_op_where", [c_uint64, c_uint64, c_uint64], c_uint64),
        ("fire_op_masked_fill", [c_uint64, c_uint64, c_double], c_uint64),
        ("fire_op_masked_fill_inplace", [c_uint64, c_uint64, c_double], c_int32),
        ("fire_op_masked_fill_i64", [c_uint64, c_uint64, c_int64], c_uint64),
        ("fire_op_masked_fill_i64_inplace", [c_uint64, c_uint64, c_int64], c_int32),
        ("fire_op_masked_select", [c_uint64, c_uint64], c_uint64),
        ("fire_op_index_select", [c_uint64, c_ssize_t, c_uint64], c_uint64),
        ("fire_op_gather", [c_uint64, c_ssize_t, c_uint64], c_uint64),
        ("fire_op_scatter_add", [c_uint64, c_ssize_t, c_uint64, c_uint64], c_uint64),
        ("fire_op_topk", [c_uint64, c_size_t, c_ssize_t, c_int32, c_int32, POINTER(c_uint64)], c_uint64),
        ("fire_op_sort", [c_uint64, c_ssize_t, c_int32, POINTER(c_uint64)], c_uint64),
        ("fire_op_argsort", [c_uint64, c_ssize_t, c_int32], c_uint64),
        ("fire_op_pow_scalar", [c_uint64, c_double], c_uint64),
        ("fire_op_pow_tensor", [c_uint64, c_uint64], c_uint64),
        ("fire_int8_linear_quantize", [c_uint64, c_uint64], c_uint64),
        ("fire_int8_linear_forward", [c_uint64, c_uint64], c_uint64),
        ("fire_int8_linear_weight_bytes", [c_uint64], c_int64),
        ("fire_int8_linear_free", [c_uint64], c_int32),
        ("fire_adamw_new", [POINTER(c_uint64), c_size_t, c_float, c_float, c_float, c_float, c_float], c_uint64),
        ("fire_adamw_step", [c_uint64], c_int32),
        ("fire_adamw_zero_grad", [c_uint64], c_int32),
        ("fire_adamw_state_bytes", [c_uint64], c_int64),
        ("fire_adamw_free", [c_uint64], c_int32),
        ("fire_adamw8bit_new", [POINTER(c_uint64), c_size_t, c_float, c_float, c_float, c_float, c_float], c_uint64),
        ("fire_adamw8bit_step", [c_uint64], c_int32),
        ("fire_adamw8bit_zero_grad", [c_uint64], c_int32),
        ("fire_adamw8bit_state_bytes", [c_uint64], c_int64),
        ("fire_adamw8bit_free", [c_uint64], c_int32),
        ("fire_sgd_new", [POINTER(c_uint64), c_size_t, c_float, c_float, c_float], c_uint64),
        ("fire_sgd_step", [c_uint64], c_int32),
        ("fire_sgd_zero_grad", [c_uint64], c_int32),
        ("fire_sgd_free", [c_uint64], c_int32),
        ("fire_safetensors_save", [c_char_p, POINTER(c_char_p), POINTER(c_uint64), c_size_t], c_int32),
        ("fire_safetensors_load_json", [c_char_p, c_int32], c_void_p),
        ("fire_graph_new", [], c_uint64),
        ("fire_graph_input", [c_uint64, POINTER(c_size_t), c_size_t, c_int32], c_int64),
        ("fire_graph_unary", [c_uint64, c_int32, c_size_t], c_int64),
        ("fire_graph_binary", [c_uint64, c_int32, c_size_t, c_size_t], c_int64),
        ("fire_graph_matmul", [c_uint64, c_size_t, c_size_t], c_int64),
        ("fire_graph_rms_norm", [c_uint64, c_size_t, c_size_t, c_float], c_int64),
        ("fire_graph_softmax", [c_uint64, c_size_t, c_ssize_t], c_int64),
        ("fire_graph_compile", [c_uint64, c_size_t, c_int32], c_uint64),
        ("fire_graph_free", [c_uint64], c_int32),
        ("fire_compiled_run", [c_uint64, POINTER(c_uint64), c_size_t], c_uint64),
        ("fire_compiled_report_json", [c_uint64], c_void_p),
        ("fire_compiled_free", [c_uint64], c_int32),
        ("fire_igpu_is_available", [], c_int32),
        ("fire_device_name_json", [c_int32], c_void_p),
        ("fire_memory_stats_json", [c_int32], c_void_p),
        ("fire_reset_peak_memory", [c_int32], c_int32),
        ("fire_empty_cache", [c_int32], c_int32),
        ("fire_clear_kernel_cache", [], c_int32),
        ("fire_synchronize", [c_int32], c_int32),
        ("fire_execution_stats_json", [], c_void_p),
        ("fire_reset_execution_stats", [], c_int32),
        ("fire_string_free", [c_void_p], None),
    ]
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype
    return lib


_LIB: CDLL | None = None


def get_lib() -> CDLL:
    """Loads and caches the native `fire_ffi` shared library."""
    global _LIB
    if _LIB is not None:
        return _LIB
    tried: list[str] = []
    for path in _candidate_lib_paths():
        tried.append(str(path))
        if path.is_file():
            _LIB = _configure_signatures(ctypes.CDLL(str(path)))
            return _LIB
    raise FireError(
        "Could not locate native fire_ffi library. Build with `cargo build --release -p fire-ffi`. "
        f"Searched: {', '.join(tried)}",
        code="BACKEND_UNAVAILABLE",
    )


def last_error() -> tuple[str, str]:
    """Returns `(code, message)` from the thread-local native error buffer."""
    lib = get_lib()
    raw_msg = lib.fire_last_error()
    raw_code = lib.fire_last_error_code()
    msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
    code = raw_code.decode("utf-8", errors="replace") if raw_code else ""
    return (code or "BACKEND_ERROR", msg)


def raise_last_error(fallback: str = "Fire FFI call failed") -> None:
    code, msg = last_error()
    raise FireError(msg or fallback, code=code)


def check_handle(handle: int) -> int:
    if handle == 0:
        raise_last_error()
    return int(handle)


def check_status(rc: int) -> None:
    if rc != 0:
        raise_last_error()


def check_nonneg(val: int) -> int:
    if val < 0:
        raise_last_error()
    return int(val)


def take_json_string(ptr: int | None) -> Any:
    """Reads a heap-allocated JSON string returned by FFI and frees it safely."""
    if not ptr:
        raise_last_error()
    lib = get_lib()
    try:
        raw = ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.fire_string_free(ptr)
    return json.loads(raw)


def shape_array(shape: Sequence[int]) -> tuple[Any, int]:
    dims = [int(d) for d in shape]
    if any(d < 0 or d > _MAX_SIZE_T for d in dims):
        raise FireError(f"Dimension out of range in shape {dims}", code="INVALID_ARGUMENT")
    if not dims:
        return (None, 0)
    arr_t = c_size_t * len(dims)
    return (arr_t(*dims), len(dims))


def signed_shape_array(shape: Sequence[int]) -> tuple[Any, int]:
    dims = [int(d) for d in shape]
    if any(d < _MIN_SSIZE_T or d > _MAX_SSIZE_T for d in dims):
        raise FireError(f"Signed dimension out of range in shape {dims}", code="INVALID_ARGUMENT")
    if not dims:
        return (None, 0)
    arr_t = c_ssize_t * len(dims)
    return (arr_t(*dims), len(dims))


def handle_array(handles: Sequence[int]) -> tuple[Any, int]:
    vals = [int(h) for h in handles]
    if not vals:
        return (None, 0)
    arr_t = c_uint64 * len(vals)
    return (arr_t(*vals), len(vals))
