"""Wave 12 version-bumping, leaf-guarded in-place `Tensor.*_` method and dunder attachment."""

from __future__ import annotations

import operator
from typing import Any, Callable, Sequence

from . import _ffi, _ffi_surface, factories, memory, ops_math_surface

_SPLITMIX_INC: int = 0x9E3779B97F4A7C15
_U64_MASK: int = 0xFFFFFFFFFFFFFFFF
_I64_SIGN_BIT: int = 1 << 63
_U64_MOD: int = 1 << 64
_UNSET: Any = object()


def _lib() -> Any:
    lib = _ffi.get_lib()
    if getattr(lib.fire_tensor_unary_inplace, "argtypes", None) is None:
        _ffi_surface.configure_surface_signatures(lib)
    return lib


def _is_scalar(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _check_scalar(val: Any, name: str) -> float:
    if not _is_scalar(val):
        raise _ffi.FireError(f"'{name}' must be a real number, got {val!r}", code="INVALID_ARGUMENT")
    return float(val)


def _check_int(val: Any, name: str) -> int:
    if isinstance(val, bool):
        raise _ffi.FireError(f"'{name}' must be an int, not bool", code="INVALID_ARGUMENT")
    try:
        return int(operator.index(val))
    except TypeError as exc:
        raise _ffi.FireError(f"'{name}' must be an int, got {val!r}", code="INVALID_ARGUMENT") from exc


def _u64_to_i64(val: int) -> int:
    u = val & _U64_MASK
    return u - _U64_MOD if u >= _I64_SIGN_BIT else u


def _splitmix64_mix(state: int) -> int:
    z = state & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _extract_generator(generator: Any, draws: int) -> tuple[int, int, int | None]:
    if generator is None:
        return (0, 0, None)
    if hasattr(generator, "get_state") and hasattr(generator, "set_state"):
        state = int(generator.get_state()) & _U64_MASK
        new_state = (state + _SPLITMIX_INC * draws) & _U64_MASK if draws > 0 else state
        eff_seed = _splitmix64_mix(new_state)
        return (_u64_to_i64(eff_seed), 1, new_state if draws > 0 else None)
    raise _ffi.FireError(
        f"Expected fire.Generator or None for generator, got {type(generator).__name__}",
        code="INVALID_ARGUMENT",
    )


def _make_unary_inplace(name: str, opcode: int) -> Callable[[Any], Any]:
    def _unary_(self: Any) -> Any:
        _ffi.check_status(_lib().fire_tensor_unary_inplace(self._handle, opcode))
        return self

    _unary_.__name__ = name
    _unary_.__qualname__ = f"Tensor.{name}"
    return _unary_


def attach_inplace_methods(Tensor: Any) -> None:
    """Dynamically attaches Wave 12 version-bumping, leaf-guarded in-place methods to `Tensor`."""
    if getattr(Tensor, "_wave12_inplace_attached", False):
        return
    Tensor._wave12_inplace_attached = True

    def _check_inplace_target(target: Any, op: str, *others: Any) -> None:
        if _lib().fire_tensor_clamp_inplace(target._handle, 0, 0.0, 0, 0.0) != 0:
            code, msg = _ffi.last_error()
            if "requires at least one of min or max" not in msg:
                raise _ffi.FireError(msg.replace("clamp_:", f"{op}():"), code=code)
        t_shape = tuple(target.shape)
        for other in others:
            if isinstance(other, Tensor):
                if str(other.device) != str(target.device):
                    raise _ffi.FireError(
                        f"{op}(): expected all tensors on the same device ({target.device} vs {other.device})",
                        code="DEVICE_MISMATCH",
                    )
                bcast = tuple(ops_math_surface.broadcast_shapes(t_shape, tuple(other.shape)))
                if bcast != t_shape:
                    raise _ffi.FireError(
                        f"{op}(): output with shape {t_shape} doesn't match the broadcast shape {bcast}",
                        code="SHAPE_MISMATCH",
                    )

    def _require_tensor(val: Any, op: str, arg: str) -> None:
        if not isinstance(val, Tensor):
            raise _ffi.FireError(
                f"{op}(): expected Tensor for '{arg}', got {type(val).__name__}",
                code="INVALID_ARGUMENT",
            )

    # ------------------------------------------------------------------
    # Binary In-Place (Tensor & Scalar)
    # ------------------------------------------------------------------

    def _add_(self: Any, other: Any, *, alpha: float | int = 1) -> Any:
        a = _check_scalar(alpha, "alpha")
        lib = _lib()
        if isinstance(other, Tensor):
            _ffi.check_status(lib.fire_tensor_add_inplace(self._handle, other._handle, a))
        elif _is_scalar(other):
            val = float(other) if alpha == 1 else float(other * alpha)
            _ffi.check_status(lib.fire_tensor_add_scalar_inplace(self._handle, val))
        else:
            raise _ffi.FireError(f"add_(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        return self

    def _sub_(self: Any, other: Any, *, alpha: float | int = 1) -> Any:
        a = _check_scalar(alpha, "alpha")
        lib = _lib()
        if isinstance(other, Tensor):
            _ffi.check_status(lib.fire_tensor_sub_inplace(self._handle, other._handle, a))
        elif _is_scalar(other):
            val = float(other) if alpha == 1 else float(other * alpha)
            _ffi.check_status(lib.fire_tensor_sub_scalar_inplace(self._handle, val))
        else:
            raise _ffi.FireError(f"sub_(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        return self

    def _mul_(self: Any, other: Any) -> Any:
        lib = _lib()
        if isinstance(other, Tensor):
            _ffi.check_status(lib.fire_tensor_mul_inplace(self._handle, other._handle))
        elif _is_scalar(other):
            _ffi.check_status(lib.fire_tensor_mul_scalar_inplace(self._handle, float(other)))
        else:
            raise _ffi.FireError(f"mul_(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        return self

    def _div_(self: Any, other: Any, *, rounding_mode: str | None = None) -> Any:
        if rounding_mode is None:
            lib = _lib()
            if isinstance(other, Tensor):
                _ffi.check_status(lib.fire_tensor_div_inplace(self._handle, other._handle))
            elif _is_scalar(other):
                _ffi.check_status(lib.fire_tensor_div_scalar_inplace(self._handle, float(other)))
            else:
                raise _ffi.FireError(f"div_(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
            return self
        if rounding_mode not in ("trunc", "floor"):
            raise _ffi.FireError(
                f"div_(): expected rounding_mode None, 'trunc', or 'floor', got {rounding_mode!r}",
                code="INVALID_ARGUMENT",
            )
        if not isinstance(other, Tensor) and not _is_scalar(other) and not isinstance(other, bool):
            raise _ffi.FireError(f"div_(): unsupported operand type '{type(other).__name__}'", code="INVALID_ARGUMENT")
        _check_inplace_target(self, "div_", other)
        self_dt = str(self.dtype)
        with memory.no_grad():
            out = ops_math_surface._rounded_divide(self, other, rounding_mode)
            out_dt = str(out.dtype)
            if (self_dt == "bool" and out_dt != "bool") or (
                self_dt in _ffi.INT_DTYPES and out_dt in ops_math_surface._FLOAT_DTYPES
            ):
                raise _ffi.FireError(
                    f"div_(): result type {out_dt} can't be cast to the desired output type {self_dt}",
                    code="DTYPE_MISMATCH",
                )
            if out_dt != self_dt:
                out = out.to(dtype=self_dt)
        self.copy_(out)
        return self

    def _pow_(self: Any, exponent: Any) -> Any:
        lib = _lib()
        if isinstance(exponent, Tensor):
            _ffi.check_status(lib.fire_tensor_pow_inplace(self._handle, exponent._handle))
        elif _is_scalar(exponent):
            _ffi.check_status(lib.fire_tensor_pow_scalar_inplace(self._handle, float(exponent)))
        else:
            raise _ffi.FireError(
                f"pow_(): unsupported exponent type '{type(exponent).__name__}'", code="INVALID_ARGUMENT"
            )
        return self

    # ------------------------------------------------------------------
    # Clamp In-Place
    # ------------------------------------------------------------------

    def _clamp_tensor_inplace(self: Any, op: str, min: Any, max: Any) -> Any:
        for nm, bnd in (("min", min), ("max", max)):
            if bnd is not None and not isinstance(bnd, (Tensor, int, float, bool, complex)):
                raise _ffi.FireError(f"{op}(): '{nm}' must be a real number or Tensor, got {type(bnd).__name__}", code="INVALID_ARGUMENT")
        _check_inplace_target(self, op, min, max)
        self_dt = str(self.dtype)
        if self_dt in _ffi.COMPLEX_DTYPES:
            raise _ffi.FireError(f"{op}(): does not support complex dtype {self_dt}", code="DTYPE_MISMATCH")
        for nm, bnd in (("min", min), ("max", max)):
            if isinstance(bnd, Tensor):
                b_dt = str(bnd.dtype)
                if b_dt in _ffi.COMPLEX_DTYPES:
                    raise _ffi.FireError(f"{op}(): '{nm}' cannot be complex ({b_dt})", code="DTYPE_MISMATCH")
                if (self_dt == "bool" and b_dt != "bool") or (self_dt in _ffi.INT_DTYPES and b_dt in ops_math_surface._FLOAT_DTYPES):
                    raise _ffi.FireError(f"{op}(): bound dtype {b_dt} can't be cast to {self_dt}", code="DTYPE_MISMATCH")
            elif bnd is not None:
                if isinstance(bnd, complex) or (self_dt in _ffi.INT_DTYPES and isinstance(bnd, float)):
                    raise _ffi.FireError(f"{op}(): '{nm}' scalar ({type(bnd).__name__}) can't be cast to {self_dt}", code="DTYPE_MISMATCH")
                if self_dt == "bool" and not isinstance(bnd, bool):
                    raise _ffi.FireError(f"{op}(): '{nm}' scalar ({type(bnd).__name__}) can't be cast to bool", code="DTYPE_MISMATCH")
                if self_dt != "bool" and isinstance(bnd, bool):
                    raise _ffi.FireError(f"{op}(): '{nm}' must be a real number or Tensor, got bool", code="INVALID_ARGUMENT")
        is_flt = self_dt in ops_math_surface._FLOAT_DTYPES
        def _prep(bnd: Any) -> Any:
            if bnd is None: return None
            if isinstance(bnd, Tensor): return bnd.to(dtype=self_dt) if str(bnd.dtype) != self_dt else bnd
            return bnd if is_flt else factories.full((), bnd, dtype=self_dt, device=self.device)
        with memory.no_grad():
            out = ops_math_surface.clip(self, min=_prep(min), max=_prep(max))
        self.copy_(out)
        return self

    def _clamp_(self: Any, min: Any = None, max: Any = None) -> Any:
        if isinstance(min, Tensor) or isinstance(max, Tensor):
            return _clamp_tensor_inplace(self, "clamp_", min, max)
        has_min, lo = (0, 0.0) if min is None else (1, _check_scalar(min, "min"))
        has_max, hi = (0, 0.0) if max is None else (1, _check_scalar(max, "max"))
        _ffi.check_status(_lib().fire_tensor_clamp_inplace(self._handle, has_min, lo, has_max, hi))
        return self

    def _clamp_min_(self: Any, min: Any) -> Any:
        if isinstance(min, Tensor):
            return _clamp_tensor_inplace(self, "clamp_min_", min, None)
        lo = _check_scalar(min, "min")
        _ffi.check_status(_lib().fire_tensor_clamp_inplace(self._handle, 1, lo, 0, 0.0))
        return self

    def _clamp_max_(self: Any, max: Any) -> Any:
        if isinstance(max, Tensor):
            return _clamp_tensor_inplace(self, "clamp_max_", None, max)
        hi = _check_scalar(max, "max")
        _ffi.check_status(_lib().fire_tensor_clamp_inplace(self._handle, 0, 0.0, 1, hi))
        return self

    # ------------------------------------------------------------------
    # Fused, Diagonal & Indexing In-Place
    # ------------------------------------------------------------------

    def _addcmul_(self: Any, tensor1: Any, tensor2: Any, *, value: float | int = 1) -> Any:
        _require_tensor(tensor1, "addcmul_", "tensor1")
        _require_tensor(tensor2, "addcmul_", "tensor2")
        val = _check_scalar(value, "value")
        _ffi.check_status(_lib().fire_tensor_addcmul_inplace(self._handle, tensor1._handle, tensor2._handle, val))
        return self

    def _addcdiv_(self: Any, tensor1: Any, tensor2: Any, *, value: float | int = 1) -> Any:
        _require_tensor(tensor1, "addcdiv_", "tensor1")
        _require_tensor(tensor2, "addcdiv_", "tensor2")
        val = _check_scalar(value, "value")
        _ffi.check_status(_lib().fire_tensor_addcdiv_inplace(self._handle, tensor1._handle, tensor2._handle, val))
        return self

    def _fill_diagonal_(self: Any, fill_value: float | int | bool, wrap: bool = False) -> Any:
        if not isinstance(fill_value, (int, float, bool)):
            raise _ffi.FireError(
                f"fill_diagonal_(): fill_value must be a number, got {type(fill_value).__name__}",
                code="INVALID_ARGUMENT",
            )
        _ffi.check_status(_lib().fire_tensor_fill_diagonal_inplace(self._handle, float(fill_value), int(bool(wrap))))
        return self

    def _index_put_(self: Any, indices: Sequence[Any], values: Any, accumulate: bool = False) -> Any:
        _require_tensor(values, "index_put_", "values")
        if isinstance(indices, Tensor):
            idx_list = [indices]
        elif isinstance(indices, Sequence) and not isinstance(indices, (str, bytes, bytearray)):
            idx_list = list(indices)
        else:
            raise _ffi.FireError("index_put_(): indices must be a sequence of Tensor", code="INVALID_ARGUMENT")
        handles: list[int] = []
        for idx in idx_list:
            if not isinstance(idx, Tensor):
                raise _ffi.FireError(
                    f"index_put_(): indices must contain Tensor elements, got {type(idx).__name__}",
                    code="INVALID_ARGUMENT",
                )
            handles.append(idx._handle)
        arr, n = _ffi.handle_array(handles)
        _ffi.check_status(
            _lib().fire_tensor_index_put_inplace(self._handle, arr, n, values._handle, int(bool(accumulate)))
        )
        return self

    # ------------------------------------------------------------------
    # Stochastic In-Place Fills (kinds 0..=5)
    # ------------------------------------------------------------------

    def _stochastic_(self: Any, kind_name: str, p1: float, p2: float, has_p2: int, generator: Any) -> Any:
        kind = _ffi_surface.STOCHASTIC_INPLACE_KINDS[kind_name]
        n = int(self.numel)
        draws = 0 if (n == 0 or str(self.device) == "meta") else (2 * n if kind_name == "log_normal_" else n)
        seed_i64, has_seed, next_state = _extract_generator(generator, draws)
        _ffi.check_status(
            _lib().fire_tensor_stochastic_inplace(self._handle, kind, p1, p2, has_p2, seed_i64, has_seed)
        )
        if generator is not None and next_state is not None:
            generator.set_state(next_state)
        return self

    def _bernoulli_(self: Any, p: Any = 0.5, *, generator: Any = None) -> Any:
        if not isinstance(p, Tensor):
            return _stochastic_(self, "bernoulli_", _check_scalar(p, "p"), 0.0, 0, generator)
        if generator is not None and not hasattr(generator, "handle"):
            raise _ffi.FireError(f"Expected fire.Generator or None for generator, got {type(generator).__name__}", code="INVALID_ARGUMENT")
        _check_inplace_target(self, "bernoulli_", p)
        self_dt, p_dt, dev = str(self.dtype), str(p.dtype), str(self.device)
        if self_dt in _ffi.COMPLEX_DTYPES:
            raise _ffi.FireError(f"bernoulli_(): unsupported complex dtype {self_dt}", code="DTYPE_MISMATCH")
        if p_dt not in ops_math_surface._FLOAT_DTYPES:
            raise _ffi.FireError(f"bernoulli_(): probability tensor p must be floating-point, got {p_dt}", code="DTYPE_MISMATCH")
        with memory.no_grad():
            u_dt = "f32" if p_dt in ("f16", "bf16", "f8e4m3fn", "f8e5m2") else p_dt
            probs = p if (dev == "meta" or p_dt == u_dt) else p.to(dtype=u_dt)
            if dev != "meta" and int(p.numel) > 0:
                bad = probs.isnan().logical_or(probs < 0.0).logical_or(probs > 1.0)
                if bool(bad.any().item()):
                    raise _ffi.FireError("bernoulli_(): probability tensor p must have values in [0, 1]", code="INVALID_ARGUMENT")
            if dev == "meta" or int(self.numel) == 0:
                out = factories.empty(tuple(self.shape), dtype=self_dt, device=dev)
            else:
                u = factories.empty(tuple(self.shape), dtype=u_dt, device=dev)
                u.uniform_(0.0, 1.0, generator=generator)
                out = (u < probs).logical_or(probs >= 1.0).logical_and(probs > 0.0).to(dtype=self_dt)
        self.copy_(out)
        return self

    def _exponential_(self: Any, lambd: float | int = 1.0, *, generator: Any = None) -> Any:
        return _stochastic_(self, "exponential_", _check_scalar(lambd, "lambd"), 0.0, 0, generator)

    def _cauchy_(self: Any, median: float | int = 0.0, sigma: float | int = 1.0, *, generator: Any = None) -> Any:
        return _stochastic_(
            self, "cauchy_", _check_scalar(median, "median"), _check_scalar(sigma, "sigma"), 1, generator
        )

    def _log_normal_(self: Any, mean: float | int = 1.0, std: float | int = 2.0, *, generator: Any = None) -> Any:
        return _stochastic_(self, "log_normal_", _check_scalar(mean, "mean"), _check_scalar(std, "std"), 1, generator)

    def _geometric_(self: Any, p: float | int, *, generator: Any = None) -> Any:
        return _stochastic_(self, "geometric_", _check_scalar(p, "p"), 0.0, 0, generator)

    def _random_(self: Any, *args: Any, from_: Any = _UNSET, to: Any = _UNSET, generator: Any = None) -> Any:
        n_pos = len(args)
        if n_pos > 2:
            raise TypeError(f"random_() takes at most 2 positional arguments, got {n_pos}")
        if n_pos == 0:
            lo_val = 0 if from_ is _UNSET else from_
            hi_val = None if to is _UNSET else to
        elif n_pos == 1:
            if from_ is not _UNSET:
                raise TypeError("random_() got multiple values for argument 'from_'")
            lo_val, hi_val = (args[0], to) if to is not _UNSET else (0, args[0])
        else:
            if from_ is not _UNSET:
                raise TypeError("random_() got multiple values for argument 'from_'")
            if to is not _UNSET:
                raise TypeError("random_() got multiple values for argument 'to'")
            lo_val, hi_val = args[0], args[1]
        lo = float(_check_int(lo_val, "from_"))
        if hi_val is None:
            return _stochastic_(self, "random_", lo, 0.0, 0, generator)
        hi = float(_check_int(hi_val, "to"))
        return _stochastic_(self, "random_", lo, hi, 1, generator)

    # ------------------------------------------------------------------
    # In-Place Detach & Arithmetic Dunders
    # ------------------------------------------------------------------

    def _detach_(self: Any) -> Any:
        lib = _ffi.get_lib()
        old_h = self._handle
        new_h = _ffi.check_handle(lib.fire_tensor_detach(old_h))
        self._handle = new_h
        if old_h and old_h != new_h:
            try:
                lib.fire_tensor_free(old_h)
            except Exception:
                pass
        return self

    def _make_idunder(method_fn: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
        def _dunder(self: Any, other: Any) -> Any:
            if not isinstance(other, Tensor) and not _is_scalar(other):
                return NotImplemented
            return method_fn(self, other)
        return _dunder

    methods: dict[str, Any] = {
        "add_": _add_,
        "sub_": _sub_,
        "mul_": _mul_,
        "div_": _div_,
        "pow_": _pow_,
        "clamp_": _clamp_,
        "clip_": _clamp_,
        "clamp_min_": _clamp_min_,
        "clamp_max_": _clamp_max_,
        "addcmul_": _addcmul_,
        "addcdiv_": _addcdiv_,
        "fill_diagonal_": _fill_diagonal_,
        "index_put_": _index_put_,
        "bernoulli_": _bernoulli_,
        "exponential_": _exponential_,
        "cauchy_": _cauchy_,
        "log_normal_": _log_normal_,
        "geometric_": _geometric_,
        "random_": _random_,
        "detach_": _detach_,
        "__iadd__": _make_idunder(_add_),
        "__isub__": _make_idunder(_sub_),
        "__imul__": _make_idunder(_mul_),
        "__itruediv__": _make_idunder(_div_),
        "__ipow__": _make_idunder(_pow_),
    }
    for op_name, opcode in _ffi_surface.UNARY_INPLACE_OP_CODES.items():
        methods[op_name] = _make_unary_inplace(op_name, opcode)

    for name, fn in methods.items():
        setattr(Tensor, name, fn)


__all__ = ["attach_inplace_methods"]
