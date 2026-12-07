"""PyTorch-compatible weight & bias initializers (`fire.nn.init`) backed by Rust `fire_nn_init_*` FFI."""

from __future__ import annotations

from ctypes import POINTER, byref, c_char_p, c_double, c_int32, c_size_t, c_uint64
import sys
from typing import Any, Sequence

from . import _ffi
from .tensor import Generator, Tensor

_GAMMA: int = 0x9E3779B97F4A7C15
_MASK64: int = 0xFFFFFFFFFFFFFFFF
_SIGS_READY: bool = False


def _lib() -> Any:
    global _SIGS_READY
    lib = _ffi.get_lib()
    if not _SIGS_READY:
        U, I, Z, D, CP, PD = c_uint64, c_int32, c_size_t, c_double, c_char_p, POINTER(c_double)
        specs: tuple[tuple[str, list[Any], Any], ...] = (
            ("fire_nn_init_calculate_gain", [CP, I, D, PD], I),
            ("fire_nn_init_zeros_inplace", [U], I),
            ("fire_nn_init_ones_inplace", [U], I),
            ("fire_nn_init_constant_inplace", [U, D], I),
            ("fire_nn_init_uniform_inplace", [U, D, D, I, U], I),
            ("fire_nn_init_normal_inplace", [U, D, D, I, U], I),
            ("fire_nn_init_xavier_uniform_inplace", [U, D, I, U], I),
            ("fire_nn_init_xavier_normal_inplace", [U, D, I, U], I),
            ("fire_nn_init_kaiming_uniform_inplace", [U, D, CP, CP, I, U], I),
            ("fire_nn_init_kaiming_normal_inplace", [U, D, CP, CP, I, U], I),
            ("fire_nn_init_trunc_normal_inplace", [U, D, D, D, D, I, U], I),
            ("fire_nn_init_orthogonal_inplace", [U, D, I, U], I),
            ("fire_nn_init_eye_inplace", [U], I),
            ("fire_nn_init_dirac_inplace", [U, Z], I),
            ("fire_nn_init_sparse_inplace", [U, D, D, I, U], I),
        )
        for name, argtypes, restype in specs:
            fn = getattr(lib, name)
            if fn.argtypes is None:
                fn.argtypes = argtypes
                fn.restype = restype
        _SIGS_READY = True
    return lib


def _check_tensor(t: Any, op: str) -> Tensor:
    if not isinstance(t, Tensor):
        raise _ffi.FireError(f"{op}() expects a Tensor, got {type(t).__name__}", code="INVALID_ARGUMENT")
    return t


def _encode_cstr(val: Any, name: str, op: str) -> bytes:
    if not isinstance(val, str):
        raise _ffi.FireError(f"{op}() '{name}' must be a str, got {type(val).__name__}", code="INVALID_ARGUMENT")
    if "\x00" in val:
        raise _ffi.FireError(f"{op}() '{name}' must not contain NUL bytes", code="INVALID_ARGUMENT")
    return val.encode("utf-8")


def _resolve_rng(generator: Generator | int | None, seed: int | None, op: str) -> tuple[int, int, int | None]:
    if generator is not None and seed is not None:
        raise _ffi.FireError(f"{op}(): specify at most one of 'generator' or 'seed'", code="INVALID_ARGUMENT")
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise _ffi.FireError(f"{op}() seed must be an int, got {type(seed).__name__}", code="INVALID_ARGUMENT")
        return (1, int(seed) & _MASK64, None)
    if generator is None:
        return (0, 0, None)
    if isinstance(generator, Generator):
        state = generator.get_state() & _MASK64
        new_state = (state + _GAMMA) & _MASK64
        z = new_state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        eff_seed = z ^ (z >> 31)
        return (1, eff_seed, new_state)
    if isinstance(generator, int) and not isinstance(generator, bool):
        return (1, int(generator) & _MASK64, None)
    raise _ffi.FireError(
        f"{op}() generator must be fire.Generator or None, got {type(generator).__name__}",
        code="INVALID_ARGUMENT",
    )


def _run_rng_init(
    t: Tensor,
    fn_name: str,
    op: str,
    generator: Generator | int | None,
    seed: int | None,
    *args: Any,
) -> Tensor:
    has_s, s_val, next_state = _resolve_rng(generator, seed, op)
    _ffi.check_status(getattr(_lib(), fn_name)(t.handle, *args, has_s, s_val))
    if next_state is not None and isinstance(generator, Generator):
        generator.set_state(next_state)
    return t


def _calculate_fan_in_and_fan_out(tensor: Tensor | Sequence[int]) -> tuple[int, int]:
    """Computes `(fan_in, fan_out)` for a tensor (or shape) of rank >= 2."""
    shape = tensor.shape if isinstance(tensor, Tensor) else tuple(int(d) for d in tensor)
    if len(shape) < 2:
        raise _ffi.FireError(
            f"Fan in and fan out cannot be computed for tensor with fewer than 2 dimensions, got shape {shape}",
            code="INVALID_ARGUMENT",
        )
    num_output_fmaps = int(shape[0])
    num_input_fmaps = int(shape[1])
    receptive_field_size = 1
    for dim in shape[2:]:
        receptive_field_size *= int(dim)
    return (num_input_fmaps * receptive_field_size, num_output_fmaps * receptive_field_size)


calculate_fan_in_and_fan_out = _calculate_fan_in_and_fan_out


def calculate_gain(nonlinearity: str, param: float | int | None = None) -> float:
    """Returns the recommended gain value for `nonlinearity`, matching `torch.nn.init.calculate_gain`."""
    nl_bytes = _encode_cstr(nonlinearity, "nonlinearity", "calculate_gain")
    if param is None:
        has_param, p_val = 0, 0.0
    elif isinstance(param, bool) or not isinstance(param, (int, float)):
        raise _ffi.FireError(
            f"calculate_gain() param must be a number or None, got {type(param).__name__}",
            code="INVALID_ARGUMENT",
        )
    else:
        has_param, p_val = 1, float(param)
    out = c_double(0.0)
    _ffi.check_status(_lib().fire_nn_init_calculate_gain(nl_bytes, has_param, p_val, byref(out)))
    return float(out.value)


def zeros_(tensor: Tensor) -> Tensor:
    """Fills `tensor` with zeros in place under `no_grad` (`torch.nn.init.zeros_`)."""
    t = _check_tensor(tensor, "zeros_")
    _ffi.check_status(_lib().fire_nn_init_zeros_inplace(t.handle))
    return t


def ones_(tensor: Tensor) -> Tensor:
    """Fills `tensor` with ones in place under `no_grad` (`torch.nn.init.ones_`)."""
    t = _check_tensor(tensor, "ones_")
    _ffi.check_status(_lib().fire_nn_init_ones_inplace(t.handle))
    return t


def constant_(tensor: Tensor, val: float | int) -> Tensor:
    """Fills `tensor` with constant `val` in place under `no_grad` (`torch.nn.init.constant_`)."""
    t = _check_tensor(tensor, "constant_")
    _ffi.check_status(_lib().fire_nn_init_constant_inplace(t.handle, float(val)))
    return t


def uniform_(
    tensor: Tensor,
    a: float = 0.0,
    b: float = 1.0,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with `U(a, b)` samples under `no_grad` (`torch.nn.init.uniform_`)."""
    t = _check_tensor(tensor, "uniform_")
    return _run_rng_init(t, "fire_nn_init_uniform_inplace", "uniform_", generator, seed, float(a), float(b))


def normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with `N(mean, std^2)` samples under `no_grad` (`torch.nn.init.normal_`)."""
    t = _check_tensor(tensor, "normal_")
    return _run_rng_init(t, "fire_nn_init_normal_inplace", "normal_", generator, seed, float(mean), float(std))


def xavier_uniform_(
    tensor: Tensor,
    gain: float = 1.0,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with Xavier/Glorot uniform values (`torch.nn.init.xavier_uniform_`)."""
    t = _check_tensor(tensor, "xavier_uniform_")
    return _run_rng_init(t, "fire_nn_init_xavier_uniform_inplace", "xavier_uniform_", generator, seed, float(gain))


def xavier_normal_(
    tensor: Tensor,
    gain: float = 1.0,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with Xavier/Glorot normal values (`torch.nn.init.xavier_normal_`)."""
    t = _check_tensor(tensor, "xavier_normal_")
    return _run_rng_init(t, "fire_nn_init_xavier_normal_inplace", "xavier_normal_", generator, seed, float(gain))


def kaiming_uniform_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with Kaiming/He uniform values (`torch.nn.init.kaiming_uniform_`)."""
    t = _check_tensor(tensor, "kaiming_uniform_")
    m_b = _encode_cstr(mode, "mode", "kaiming_uniform_")
    nl_b = _encode_cstr(nonlinearity, "nonlinearity", "kaiming_uniform_")
    return _run_rng_init(t, "fire_nn_init_kaiming_uniform_inplace", "kaiming_uniform_", generator, seed, float(a), m_b, nl_b)


def kaiming_normal_(
    tensor: Tensor,
    a: float = 0.0,
    mode: str = "fan_in",
    nonlinearity: str = "leaky_relu",
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with Kaiming/He normal values (`torch.nn.init.kaiming_normal_`)."""
    t = _check_tensor(tensor, "kaiming_normal_")
    m_b = _encode_cstr(mode, "mode", "kaiming_normal_")
    nl_b = _encode_cstr(nonlinearity, "nonlinearity", "kaiming_normal_")
    return _run_rng_init(t, "fire_nn_init_kaiming_normal_inplace", "kaiming_normal_", generator, seed, float(a), m_b, nl_b)


def trunc_normal_(
    tensor: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
    a: float = -2.0,
    b: float = 2.0,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` in place with truncated normal values in `[a, b]` (`torch.nn.init.trunc_normal_`)."""
    t = _check_tensor(tensor, "trunc_normal_")
    return _run_rng_init(t, "fire_nn_init_trunc_normal_inplace", "trunc_normal_", generator, seed, float(mean), float(std), float(a), float(b))


def orthogonal_(
    tensor: Tensor,
    gain: float = 1.0,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills `tensor` (rank >= 2) in place with a (semi-)orthogonal matrix (`torch.nn.init.orthogonal_`)."""
    t = _check_tensor(tensor, "orthogonal_")
    return _run_rng_init(t, "fire_nn_init_orthogonal_inplace", "orthogonal_", generator, seed, float(gain))


def eye_(tensor: Tensor) -> Tensor:
    """Fills 2D `tensor` in place with the identity matrix (`torch.nn.init.eye_`)."""
    t = _check_tensor(tensor, "eye_")
    _ffi.check_status(_lib().fire_nn_init_eye_inplace(t.handle))
    return t


def dirac_(tensor: Tensor, groups: int = 1) -> Tensor:
    """Fills 3D/4D/5D convolution weight `tensor` with the Dirac delta function (`torch.nn.init.dirac_`)."""
    t = _check_tensor(tensor, "dirac_")
    g = _ffi.check_size_t(groups, "groups")
    _ffi.check_status(_lib().fire_nn_init_dirac_inplace(t.handle, g))
    return t


def sparse_(
    tensor: Tensor,
    sparsity: float,
    std: float = 0.01,
    generator: Generator | int | None = None,
    *,
    seed: int | None = None,
) -> Tensor:
    """Fills 2D `tensor` with sparse `N(0, std^2)` entries (`torch.nn.init.sparse_`)."""
    t = _check_tensor(tensor, "sparse_")
    return _run_rng_init(t, "fire_nn_init_sparse_inplace", "sparse_", generator, seed, float(sparsity), float(std))


# Non-underscore compatibility aliases matching `torch.nn.init`
uniform = uniform_
normal = normal_
constant = constant_
eye = eye_
dirac = dirac_
xavier_uniform = xavier_uniform_
xavier_normal = xavier_normal_
kaiming_uniform = kaiming_uniform_
kaiming_normal = kaiming_normal_
orthogonal = orthogonal_
sparse = sparse_
zeros = zeros_
ones = ones_
trunc_normal = trunc_normal_


__all__ = [
    "calculate_gain", "_calculate_fan_in_and_fan_out", "calculate_fan_in_and_fan_out",
    "zeros_", "ones_", "constant_", "uniform_", "normal_",
    "xavier_uniform_", "xavier_normal_", "kaiming_uniform_", "kaiming_normal_",
    "trunc_normal_", "orthogonal_", "eye_", "dirac_", "sparse_",
    "zeros", "ones", "constant", "uniform", "normal",
    "xavier_uniform", "xavier_normal", "kaiming_uniform", "kaiming_normal",
    "trunc_normal", "orthogonal", "eye", "dirac", "sparse",
]

sys.modules["fire.nn.init"] = sys.modules[__name__]
