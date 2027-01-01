"""Low-level ctypes loader and C-ABI bindings for the native `fire_ffi` Rust library."""

from __future__ import annotations

import ctypes
from ctypes import CDLL, POINTER, c_char_p, c_double, c_float, c_int32, c_int64, c_size_t, c_ssize_t, c_uint64, c_void_p
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

class FireError(RuntimeError):
    """Structured exception raised when a native Fire Rust operation fails."""
    def __init__(self, message: str, code: str = "BACKEND_ERROR") -> None:
        super().__init__(message)
        self.code = code
        self.message = message

from ._ffi_dropin import make_device_maps as _make_device_maps
DEVICE_TO_CODE, CODE_TO_DEVICE = _make_device_maps()

DTYPE_TO_CODE: dict[str, int] = {
    "f32": 0, "float32": 0, "float": 0, "f16": 1, "float16": 1, "half": 1,
    "bf16": 2, "bfloat16": 2, "i32": 3, "int32": 3, "int": 3,
    "i8": 4, "int8": 4, "u8": 5, "uint8": 5, "bool": 6,
    "i64": 7, "int64": 7, "long": 7, "f64": 8, "float64": 8, "double": 8,
    "f8e4m3fn": 9, "float8_e4m3fn": 9, "f8_e4m3": 9,
    "f8e5m2": 10, "float8_e5m2": 10, "f8_e5m2": 10,
    "c64": 11, "complex64": 11, "cfloat": 11,
    "c128": 12, "complex128": 12, "cdouble": 12,
}
CODE_TO_DTYPE: dict[int, str] = {
    0: "f32", 1: "f16", 2: "bf16", 3: "i32", 4: "i8", 5: "u8", 6: "bool", 7: "i64", 8: "f64",
    9: "f8e4m3fn", 10: "f8e5m2", 11: "c64", 12: "c128",
}
DTYPE_BYTE_SIZE: dict[str, int] = {
    "f32": 4, "f16": 2, "bf16": 2, "i32": 4, "i8": 1, "u8": 1, "bool": 1, "i64": 8, "f64": 8,
    "f8e4m3fn": 1, "f8e5m2": 1, "c64": 8, "c128": 16,
}
INT_DTYPES: frozenset[str] = frozenset({"i64", "i32", "i8", "u8"})
COMPLEX_DTYPES: frozenset[str] = frozenset({"c64", "c128"})
_I64_MIN: int = -(1 << 63)
_I64_MAX: int = (1 << 63) - 1
_MAX_SIZE_T: int = (1 << (ctypes.sizeof(c_size_t) * 8)) - 1
_MIN_SSIZE_T: int = -(1 << (ctypes.sizeof(c_ssize_t) * 8 - 1))
_MAX_SSIZE_T: int = (1 << (ctypes.sizeof(c_ssize_t) * 8 - 1)) - 1

def is_exact_int(val: Any) -> bool:
    """Returns True when `val` is a non-bool Python `int` representable as signed `i64`."""
    return isinstance(val, int) and not isinstance(val, bool) and _I64_MIN <= val <= _I64_MAX

COMPARE_OP_CODES: dict[str, int] = {"eq": 0, "ne": 1, "lt": 2, "le": 3, "gt": 4, "ge": 5}
UNARY_OP_CODES: dict[str, int] = {
    "neg": 0, "abs": 1, "exp": 2, "log": 3, "sqrt": 4, "rsqrt": 5,
    "silu": 6, "gelu": 7, "relu": 8, "tanh": 9, "sigmoid": 10,
    "sin": 11, "cos": 12, "square": 13, "reciprocal": 14,
}
BINARY_OP_CODES: dict[str, int] = {"add": 0, "sub": 1, "mul": 2, "div": 3, "maximum": 4, "minimum": 5}
REDUCE_OP_CODES: dict[str, int] = {"sum": 0, "mean": 1, "var": 2, "max": 3}
REDUCTION_TO_CODE: dict[str, int] = {"none": 0, "mean": 1, "sum": 2}
ADJUST_LR_TO_CODE: dict[str, int] = {"original": 0, "match_rms_adamw": 1, "spectral_unclamped": 2}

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

def parse_reduction(reduction: str) -> int:
    key = reduction.strip().lower()
    if key not in REDUCTION_TO_CODE:
        raise FireError(f"Invalid reduction '{reduction}'", code="INVALID_ARGUMENT")
    return REDUCTION_TO_CODE[key]

def _default_lib_name() -> str:
    if sys.platform == "win32": return "fire_ffi.dll"
    return "libfire_ffi.dylib" if sys.platform == "darwin" else "libfire_ffi.so"

def _candidate_lib_paths() -> list[Path]:
    lib_name = _default_lib_name()
    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    candidates: list[Path] = []
    env_override = os.environ.get("FIRE_FFI_LIB")
    if env_override:
        candidates.append(Path(env_override))
    candidates.extend([here / lib_name, repo_root / "target" / "release" / lib_name, repo_root / "target" / "debug" / lib_name])
    return candidates

def _configure_signatures(lib: CDLL) -> CDLL:
    U, I, I64, Z, S = c_uint64, c_int32, c_int64, c_size_t, c_ssize_t
    F, D, P, CP = c_float, c_double, c_void_p, c_char_p
    PU, PZ, PS, PF, PD, PI, PCP = POINTER(U), POINTER(Z), POINTER(S), POINTER(F), POINTER(D), POINTER(I), POINTER(CP)

    def reg(names: Sequence[str], argtypes: list[Any], restype: Any) -> None:
        for name in names:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = restype

    for name, args, res in (
        ("fire_op_matmul_fp32_out", [U, U], U),
        ("fire_op_linear_fp32_grad", [U, U, I], U),
        ("fire_softcap15", [U], U), ("fire_relu2", [U], U), ("fire_sigmoid_gated_add", [U, U, U, F], U),
        ("fire_mix_rms768", [U, U, U, U, F, PU], U),
        ("fire_mlp_residual4", [U, U], U),
        ("fire_cuda_training_plan_json", [I], P),
        ("fire_adamw_f32_cuda_step", [U, U, U, U, F, F, F, F, F, F], I),
    ):
        if hasattr(lib, name):
            reg([name], args, res)
    reg(["fire_last_error", "fire_last_error_code"], [], CP)
    reg([
        "fire_is_grad_enabled", "fire_igpu_is_available", "fire_clear_kernel_cache",
        "fire_reset_execution_stats", "fire_inference_mode_enter", "fire_inference_mode_exit",
        "fire_is_inference_mode", "fire_cuda_is_available", "fire_autocast_exit", "fire_autocast_is_enabled",
    ], [], I)
    reg(["fire_cuda_device_count"], [], I64)
    reg(["fire_graph_new"], [], U)
    reg(["fire_execution_stats_json"], [], P)
    reg(["fire_string_free"], [P], None)
    reg([
        "fire_tensor_clone", "fire_tensor_dup_handle", "fire_tensor_detach", "fire_tensor_contiguous", "fire_tensor_squeeze",
        "fire_tensor_grad", "fire_op_isnan", "fire_op_isinf", "fire_op_logical_not",
        "fire_generator_new", "fire_generator_initial_seed", "fire_generator_get_state",
        "fire_sin", "fire_cos", "fire_scaled_relu2", "fire_square", "fire_reciprocal",
    ], [U], U)
    reg([
        "fire_tensor_free", "fire_tensor_is_view", "fire_tensor_is_contiguous", "fire_tensor_dtype",
        "fire_tensor_device", "fire_tensor_requires_grad", "fire_tensor_backward", "fire_tensor_zero_grad",
        "fire_tensor_zero_inplace", "fire_generator_free", "fire_int8_linear_free",
        "fire_adamw_step", "fire_adamw_zero_grad", "fire_adamw_free",
        "fire_adamw8bit_step", "fire_adamw8bit_zero_grad", "fire_adamw8bit_free",
        "fire_sgd_step", "fire_sgd_zero_grad", "fire_sgd_free",
        "fire_muon_step", "fire_muon_zero_grad", "fire_muon_free",
        "fire_kv_cache_reset", "fire_kv_cache_free",
        "fire_grad_scaler_update", "fire_grad_scaler_found_inf", "fire_grad_scaler_free",
        "fire_token_loader_reset", "fire_token_loader_free",
        "fire_graph_free", "fire_compiled_free", "fire_joint_graph_free",
    ], [U], I)
    reg([
        "fire_tensor_rank", "fire_tensor_storage_offset", "fire_tensor_storage_numel",
        "fire_tensor_storage_version", "fire_tensor_numel",
        "fire_int8_linear_weight_bytes", "fire_adamw_state_bytes", "fire_adamw8bit_state_bytes",
        "fire_kv_cache_seq_len", "fire_token_loader_num_batches",
    ], [U], I64)
    reg(["fire_tensor_storage_id"], [U], U)
    reg(["fire_compiled_report_json", "fire_joint_graph_report_json"], [U], P)
    reg(["fire_set_grad_enabled", "fire_reset_peak_memory", "fire_empty_cache", "fire_synchronize"], [I], I)
    reg(["fire_device_name_json", "fire_memory_stats_json"], [I], P)
    reg([
        "fire_op_matmul", "fire_op_cross_entropy", "fire_op_embedding",
        "fire_op_logical_and", "fire_op_logical_or", "fire_op_masked_select",
        "fire_op_pow_tensor", "fire_int8_linear_quantize", "fire_int8_linear_forward",
        "fire_outer", "fire_grad_scaler_scale",
    ], [U, U], U)
    reg(["fire_tensor_set_grad", "fire_tensor_copy_inplace", "fire_generator_manual_seed", "fire_generator_set_state"], [U, U], I)
    reg(["fire_tensor_to_device", "fire_tensor_to_dtype", "fire_op_any_all_tensor"], [U, I], U)
    reg(["fire_tensor_set_requires_grad", "fire_op_any_all", "fire_backward_ext"], [U, I], I)
    reg(["fire_tensor_unsqueeze", "fire_tensor_squeeze_dim", "fire_op_triu", "fire_op_tril"], [U, S], U)
    reg(["fire_adamw_set_lr", "fire_sgd_set_lr", "fire_muon_set_lr"], [U, F], I)
    reg(["fire_tensor_zeros", "fire_tensor_ones", "fire_tensor_empty"], [PZ, Z, I, I], U)
    reg(["fire_tensor_randn", "fire_tensor_rand_gen", "fire_tensor_randn_gen"], [PZ, Z, U, I], U)
    reg(["fire_tensor_shape", "fire_tensor_strides"], [U, PZ, Z], I64)
    reg(["fire_tensor_view", "fire_tensor_reshape", "fire_tensor_permute", "fire_tensor_expand"], [U, PZ, Z], U)
    reg(["fire_tensor_view_signed", "fire_tensor_reshape_signed", "fire_tensor_expand_signed"], [U, PS, Z], U)
    reg(["fire_tensor_flatten", "fire_tensor_select", "fire_tensor_transpose"], [U, S, S], U)
    reg(["fire_tensor_uniform_inplace", "fire_tensor_normal_inplace"], [U, F, F, U], I)
    reg(["fire_op_binary", "fire_op_compare"], [I, U, U], U)
    reg(["fire_op_argmax", "fire_op_softmax", "fire_op_argsort", "fire_argmin"], [U, S, I], U)
    reg(["fire_op_rms_norm", "fire_rms_norm_opt"], [U, U, F], U)
    reg(["fire_op_cat", "fire_op_stack"], [PU, Z, S], U)
    reg(["fire_op_index_select", "fire_op_gather"], [U, S, U], U)
    reg(["fire_op_sort", "fire_min_dim", "fire_max_dim"], [U, S, I, PU], U)
    reg(["fire_sum_dims", "fire_mean_dims"], [U, PS, Z, I], U)
    reg(["fire_adamw_new", "fire_adamw8bit_new"], [PU, Z, F, F, F, F, F], U)
    reg(["fire_grad_scaler_unscale_step_adamw", "fire_grad_scaler_unscale_step_sgd", "fire_grad_scaler_unscale_step_muon"], [U, U, PU, Z], I)
    reg(["fire_graph_matmul", "fire_graph_add_cross_entropy"], [U, Z, Z], I64)

    specs: list[tuple[str, list[Any], Any]] = [
        ("fire_tensor_from_f32", [PF, Z, PZ, Z, I], U),
        ("fire_tensor_from_i32", [PI, Z, PZ, Z, I], U),
        ("fire_tensor_from_bytes", [P, Z, PZ, Z, I, I], U),
        ("fire_tensor_copy_to_f32", [U, PF, Z], I64),
        ("fire_tensor_copy_to_i32", [U, PI, Z], I64),
        ("fire_tensor_copy_to_bytes", [U, P, Z], I64),
        ("fire_tensor_slice", [U, S, I, S, I, S, Z], U),
        ("fire_tensor_narrow", [U, S, Z, Z], U),
        ("fire_tensor_narrow_signed", [U, S, S, Z], U),
        ("fire_tensor_add_scaled_inplace", [U, U, F], I),
        ("fire_tensor_full_dtype", [PZ, Z, D, I, I], U),
        ("fire_tensor_full_i64", [PZ, Z, I64, I, I], U),
        ("fire_tensor_arange", [D, D, D, I, I], U),
        ("fire_tensor_arange_i64", [I64, I64, I64, I, I], U),
        ("fire_tensor_linspace", [D, D, Z, I, I], U),
        ("fire_tensor_randint_gen", [PZ, Z, I64, I64, I, U, I], U),
        ("fire_tensor_bernoulli_gen", [PZ, Z, F, I, U, I], U),
        ("fire_tensor_multinomial", [U, Z, I, U], U),
        ("fire_tensor_fill_inplace", [U, D], I),
        ("fire_tensor_fill_i64_inplace", [U, I64], I),
        ("fire_op_unary", [I, U], U),
        ("fire_op_reduce", [I, U, S, I], U),
        ("fire_op_max_all", [U], U),
        ("fire_op_min_all", [U], U),
        ("fire_op_layer_norm", [U, U, U, F], U),
        ("fire_op_sdpa", [U, U, U, I], U),
        ("fire_op_repeat_interleave", [U, Z, S], U),
        ("fire_op_compare_scalar", [I, U, D], U),
        ("fire_op_compare_scalar_i64", [I, U, I64], U),
        ("fire_op_any_all_dim", [U, S, I, I], U),
        ("fire_op_where", [U, U, U], U),
        ("fire_op_masked_fill", [U, U, D], U),
        ("fire_op_masked_fill_inplace", [U, U, D], I),
        ("fire_op_masked_fill_i64", [U, U, I64], U),
        ("fire_op_masked_fill_i64_inplace", [U, U, I64], I),
        ("fire_op_scatter_add", [U, S, U, U], U),
        ("fire_op_topk", [U, Z, S, I, I, PU], U),
        ("fire_op_pow_scalar", [U, D], U),
        ("fire_clamp", [U, I, D, I, D], U),
        ("fire_addmm", [U, U, U, D, D], U),
        ("fire_var_ext", [U, PS, Z, Z, I], U),
        ("fire_residual_rms768", [U, U, F, PU], U),
        ("fire_rope_rms_norm", [U, U, U, F, F, I], U),
        ("fire_vector_norm", [U, D, PS, Z, I], U),
        ("fire_conv1d", [U, U, U, Z, Z, Z, Z], U),
        ("fire_conv2d", [U, U, U, Z, Z, Z, Z, Z, Z, Z], U),
        ("fire_max_pool2d", [U, Z, Z, Z, Z, Z, Z, PU], U),
        ("fire_avg_pool2d", [U, Z, Z, Z, Z, Z, Z, I], U),
        ("fire_pad", [U, PS, Z, D], U),
        ("fire_sdpa_ext", [U, U, U, I, I, I, Z, I, F], U),
        ("fire_cross_entropy_ext", [U, U, I64, I, F], U),
        ("fire_fused_linear_cross_entropy", [U, U, U, U, I64, I, F, Z], U),
        ("fire_apply_rope", [U, D, Z], U),
        ("fire_batch_norm2d", [U, U, U, U, U, I, F, F], U),
        ("fire_group_norm", [U, Z, U, U, F], U),
        ("fire_kv_cache_new", [Z, Z, Z, Z, Z, I, I], U),
        ("fire_kv_cache_update", [U, Z, U, U, PU], U),
        ("fire_kv_cache_advance", [U, Z], I),
        ("fire_sgd_new", [PU, Z, F, F, F], U),
        ("fire_sgd_new_ext", [PU, Z, F, F, F, I], U),
        ("fire_muon_new", [PU, Z, F, F, F, I, Z, F, I], U),
        ("fire_clip_grad_norm_ext", [PU, Z, D, D, PD], I),
        ("fire_clip_grad_value", [PU, Z, D], I),
        ("fire_grad_scaler_new", [D, D, D, Z, I], U),
        ("fire_grad_scaler_unscale_grads", [U, PU, Z], I),
        ("fire_grad_scaler_get_scale", [U, PD], I),
        ("fire_autocast_enter", [I, I], I),
        ("fire_token_loader_new", [PI, Z, Z, Z, I, I, U, I], U),
        ("fire_token_loader_next_batch", [U, PU, PU], I),
        ("fire_safetensors_save", [CP, PCP, PU, Z], I),
        ("fire_safetensors_load_json", [CP, I], P),
        ("fire_graph_input", [U, PZ, Z, I], I64),
        ("fire_graph_unary", [U, I, Z], I64),
        ("fire_graph_binary", [U, I, Z, Z], I64),
        ("fire_graph_rms_norm", [U, Z, Z, F], I64),
        ("fire_graph_softmax", [U, Z, S], I64),
        ("fire_graph_add_layer_norm", [U, Z, Z, Z, F], I64),
        ("fire_graph_compile", [U, Z, I], U),
        ("fire_graph_compile_training", [U, Z, PZ, Z, I], U),
        ("fire_compiled_run", [U, PU, Z], U),
        ("fire_joint_graph_run_step", [U, PU, Z, PU, Z], U),
    ]
    for name, argtypes, restype in specs:
        reg([name], argtypes, restype)
    from . import _ffi_adv, _ffi_comp, _ffi_dropin, _ffi_hp, _ffi_med, _ffi_surface, _ffi_wave14_attn, _ffi_wave14_sys
    for cfg in (
        _ffi_hp.configure_hp_signatures, _ffi_med.configure_med_signatures, _ffi_adv.configure_adv_signatures,
        _ffi_comp.configure_comp_signatures, _ffi_dropin.configure_dropin_signatures, _ffi_surface._configure_surface_ffi,
        _ffi_wave14_attn.configure_wave14_attn, _ffi_wave14_sys.configure_wave14_sys,
    ):
        cfg(lib)
    return lib

_LIB: CDLL | None = None
_WIN_DLL_DIRS: list[Any] = []
_CUDA_HINTS_CONFIGURED: bool = False

def _add_unique_dir(raw: str | Path, out: list[str], seen: set[str]) -> None:
    try:
        p = Path(raw)
        if not p.is_dir(): return
        key = os.path.normcase(str(p.resolve()))
        if key not in seen:
            seen.add(key); out.append(str(p))
    except OSError:
        return

def _configure_cuda_lib_hints() -> None:
    """Exports Python site-packages CUDA hints and registers Windows CUDA DLL search dirs."""
    global _CUDA_HINTS_CONFIGURED
    if _CUDA_HINTS_CONFIGURED: return
    _CUDA_HINTS_CONFIGURED = True
    import site
    raw_dirs: list[str | Path] = [p for p in sys.path if p]
    try: raw_dirs.extend(site.getsitepackages())
    except Exception: pass
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    for pfx in (sys.prefix, sys.base_prefix):
        if pfx:
            base = Path(pfx)
            raw_dirs.extend((base / "Lib" / "site-packages", base / "lib" / py_ver / "site-packages"))
    roots, seen_roots = [], set()
    for d in raw_dirs: _add_unique_dir(d, roots, seen_roots)
    if "FIRE_PYTHON_SITE_DIRS" not in os.environ and roots:
        os.environ["FIRE_PYTHON_SITE_DIRS"] = os.pathsep.join(roots)
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"): return
    for extra in os.environ.get("FIRE_PYTHON_SITE_DIRS", "").split(os.pathsep):
        if extra: _add_unique_dir(extra, roots, seen_roots)
    dll_dirs, seen_dlls = [], set()
    for root in roots:
        nv = Path(root) / "nvidia"
        try:
            if nv.is_dir():
                for pkg in sorted(nv.iterdir()):
                    for sub in ("bin", "lib"): _add_unique_dir(pkg / sub, dll_dirs, seen_dlls)
        except OSError: continue
    for env_key in ("CUDA_PATH", "CUDA_HOME"):
        if val := os.environ.get(env_key): _add_unique_dir(Path(val) / "bin", dll_dirs, seen_dlls)
    for d in dll_dirs:
        try: _WIN_DLL_DIRS.append(os.add_dll_directory(d))
        except OSError: continue

def get_lib() -> CDLL:
    """Loads and caches the native `fire_ffi` shared library."""
    global _LIB
    if _LIB is not None:
        return _LIB
    _configure_cuda_lib_hints()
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

def take_owned_string(ptr: int | None) -> str:
    """Reads a heap-allocated UTF-8 C string returned by FFI and frees it safely."""
    if not ptr:
        raise_last_error()
    lib = get_lib()
    try:
        return ctypes.string_at(ptr).decode("utf-8")
    finally:
        lib.fire_string_free(ptr)

def take_json_string(ptr: int | None) -> Any:
    """Reads a heap-allocated JSON string returned by FFI, parses it, and frees it safely."""
    return json.loads(take_owned_string(ptr))

def shape_array(shape: Sequence[int]) -> tuple[Any, int]:
    dims = [int(d) for d in shape]
    if any(d < 0 or d > _MAX_SIZE_T for d in dims):
        raise FireError(f"Dimension out of range in shape {dims}", code="INVALID_ARGUMENT")
    if not dims:
        return (None, 0)
    return ((c_size_t * len(dims))(*dims), len(dims))

def signed_shape_array(shape: Sequence[int]) -> tuple[Any, int]:
    dims = [int(d) for d in shape]
    if any(d < _MIN_SSIZE_T or d > _MAX_SSIZE_T for d in dims):
        raise FireError(f"Signed dimension out of range in shape {dims}", code="INVALID_ARGUMENT")
    if not dims:
        return (None, 0)
    return ((c_ssize_t * len(dims))(*dims), len(dims))

def handle_array(handles: Sequence[int]) -> tuple[Any, int]:
    vals = [int(h) for h in handles]
    if not vals:
        return (None, 0)
    return ((c_uint64 * len(vals))(*vals), len(vals))

def check_size_t(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > _MAX_SIZE_T:
        raise FireError(f"'{name}' must be an int in [0, {_MAX_SIZE_T}], got {val!r}", code="INVALID_ARGUMENT")
    return val

def check_ssize_t(val: Any, name: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < _MIN_SSIZE_T or val > _MAX_SSIZE_T:
        raise FireError(f"'{name}' must be an int in c_ssize_t range, got {val!r}", code="INVALID_ARGUMENT")
    return val

def wrap_handles_safe(handles: Sequence[int], ctor: Callable[[int], Any]) -> list[Any]:
    raw, out, wrapped = [int(h) for h in handles], [], 0
    try:
        for h in raw:
            if h == 0:
                raise_last_error("Fire FFI returned a null tensor handle")
            item = ctor(h)
            wrapped += 1
            out.append(item)
        return out
    except BaseException:
        lib = get_lib()
        for rem in raw[wrapped:]:
            if rem:
                try: lib.fire_tensor_free(rem)
                except Exception: pass
        raise
