"""Higher-order autograd (`grad`), custom `Function`, tensor hooks, and `Module` hook runtime."""

from __future__ import annotations

import ctypes
from ctypes import CFUNCTYPE, POINTER, c_int32, c_size_t, c_uint64, c_void_p
import itertools
import sys
import threading
from typing import TYPE_CHECKING, Any, Callable, Sequence

from . import _ffi, memory

if TYPE_CHECKING:
    from .nn import Module
    from .tensor import Tensor

_CALLBACK_STATE = threading.local()
_HOOK_ERROR_SENTINEL: int = (1 << 64) - 1


def _push_callback_frame(*, allow_post: bool = False) -> None:
    stack: list[list[Any]] | None = getattr(_CALLBACK_STATE, "exc_stack", None)
    if stack is None:
        stack = []
        _CALLBACK_STATE.exc_stack = stack
    stack.append([None, [] if allow_post else None])

def _pop_callback_frame() -> tuple[BaseException | None, list[Callable[[], None]]]:
    stack: list[list[Any]] | None = getattr(_CALLBACK_STATE, "exc_stack", None)
    if not stack:
        return (None, [])
    exc, post = stack.pop()
    return (exc, post or [])

def _record_callback_error(exc: BaseException) -> None:
    stack: list[list[Any]] | None = getattr(_CALLBACK_STATE, "exc_stack", None)
    if stack and stack[-1][0] is None:
        stack[-1][0] = exc

def queue_post_backward_callback(cb: Callable[[], None]) -> None:
    """Queues `cb` to execute after the active `tensor_backward` completes cleanly."""
    stack: list[list[Any]] | None = getattr(_CALLBACK_STATE, "exc_stack", None)
    if stack and stack[-1][1] is not None and cb not in stack[-1][1]:
        stack[-1][1].append(cb)


def _dup_handle(handle: int) -> int:
    h = int(_ffi.get_lib().fire_tensor_dup_handle(int(handle)))
    if h == 0:
        _ffi.raise_last_error("fire_tensor_dup_handle failed")
    return h
def _steal_cloned_handle(t: Tensor) -> int: return _dup_handle(t.handle)
def _clone_borrowed_handle(handle: int) -> Tensor:
    from .tensor import Tensor
    return Tensor(_dup_handle(handle))


class RemovableHandle:
    """Handle returned by hook registration methods; call `remove()` to unregister."""

    _next_id = itertools.count(1)

    def __init__(self, remove_fn: Callable[[], None]) -> None:
        self.id: int = next(self._next_id)
        self._remove_fn: Callable[[], None] | None = remove_fn

    def remove(self) -> None:
        fn = self._remove_fn
        if fn is not None:
            self._remove_fn = None
            fn()

    def __enter__(self) -> RemovableHandle: return self
    def __exit__(self, *args: Any) -> None: self.remove()


# ---------------------------------------------------------------------------
# Tensor Gradient Hooks
# ---------------------------------------------------------------------------

_HOOK_TOKEN = itertools.count(1)
_HOOK_REGISTRY: dict[int, Callable[[Tensor], Tensor | None]] = {}
_TENSOR_HOOK_CB_TYPE = CFUNCTYPE(c_uint64, c_uint64, c_void_p)
_DROP_CB_TYPE = CFUNCTYPE(None, c_void_p)


def _tensor_hook_trampoline(grad_handle: int, token: int) -> int:
    hook = _HOOK_REGISTRY.get(int(token))
    if hook is None or not grad_handle:
        return 0
    try:
        res = hook(_clone_borrowed_handle(grad_handle))
        if res is None:
            return 0
        from .tensor import Tensor
        if not isinstance(res, Tensor):
            raise _ffi.FireError(f"Tensor hook must return Tensor or None, got {type(res).__name__}", code="INVALID_ARGUMENT")
        return _steal_cloned_handle(res)
    except BaseException as exc:
        _record_callback_error(exc)
        return _HOOK_ERROR_SENTINEL


def _hook_drop_trampoline(token: int) -> None:
    if _HOOK_REGISTRY is not None and not sys.is_finalizing():
        _HOOK_REGISTRY.pop(int(token), None)


_TENSOR_HOOK_CB = _TENSOR_HOOK_CB_TYPE(_tensor_hook_trampoline)
_TENSOR_HOOK_CB_PTR = ctypes.cast(_TENSOR_HOOK_CB, c_void_p)
_HOOK_DROP_CB = _DROP_CB_TYPE(_hook_drop_trampoline)
_HOOK_DROP_CB_PTR = ctypes.cast(_HOOK_DROP_CB, c_void_p)


def register_hook(t: Tensor, hook: Callable[[Tensor], Tensor | None]) -> RemovableHandle:
    """Registers a backward gradient hook on `t`, returning a `RemovableHandle`."""
    if not callable(hook):
        raise _ffi.FireError("Tensor hook must be callable", code="INVALID_ARGUMENT")
    if not t.requires_grad:
        raise _ffi.FireError("cannot register a hook on a tensor that doesn't require gradient", code="INVALID_ARGUMENT")
    token = next(_HOOK_TOKEN)
    _HOOK_REGISTRY[token] = hook
    native_handle = _ffi.get_lib().fire_tensor_register_hook(
        t.handle, _TENSOR_HOOK_CB_PTR, c_void_p(token), _HOOK_DROP_CB_PTR
    )
    if native_handle == 0:
        _HOOK_REGISTRY.pop(token, None)
        _ffi.raise_last_error("fire_tensor_register_hook failed")
    nh = int(native_handle)

    def _remove() -> None:
        _ffi.check_status(_ffi.get_lib().fire_hook_remove_and_free(nh))
        _HOOK_REGISTRY.pop(token, None)

    return RemovableHandle(_remove)


# ---------------------------------------------------------------------------
# Custom Differentiable `Function` & `FunctionCtx`
# ---------------------------------------------------------------------------

class FunctionCtx:
    """Context object passed to `Function.forward` and `Function.backward`."""

    def __init__(self) -> None:
        self._saved_tensors: tuple[Tensor, ...] = ()

    def save_for_backward(self, *tensors: Tensor) -> None:
        self._saved_tensors = tuple(tensors)

    @property
    def saved_tensors(self) -> tuple[Tensor, ...]:
        return self._saved_tensors


class _CustomFnEntry:
    __slots__ = ("cls", "ctx", "num_args", "tensor_arg_positions", "num_outputs")

    def __init__(self, cls: type[Function], ctx: FunctionCtx, num_args: int, tensor_arg_positions: list[int], num_outputs: int) -> None:
        self.cls, self.ctx, self.num_args = cls, ctx, num_args
        self.tensor_arg_positions, self.num_outputs = tensor_arg_positions, num_outputs


_CUSTOM_TOKEN = itertools.count(1)
_CUSTOM_FN_REGISTRY: dict[int, _CustomFnEntry] = {}
_CUSTOM_BWD_CB_TYPE = CFUNCTYPE(c_int32, POINTER(c_uint64), c_size_t, POINTER(c_uint64), c_size_t, c_void_p)


def _custom_bwd_trampoline(grad_out_ptr: Any, n_out: int, grad_in_out_ptr: Any, n_in: int, token: int) -> int:
    entry = _CUSTOM_FN_REGISTRY.get(int(token))
    if entry is None:
        return -1
    try:
        from .tensor import Tensor
        grad_outputs = [None if int(grad_out_ptr[i]) == 0 else _clone_borrowed_handle(int(grad_out_ptr[i])) for i in range(int(n_out))]
        raw_grads = entry.cls.backward(entry.ctx, *grad_outputs)
        if entry.num_args == 1 and not isinstance(raw_grads, tuple):
            grads_tuple: tuple[Any, ...] = (raw_grads,)
        elif isinstance(raw_grads, tuple):
            grads_tuple = raw_grads
        else:
            raise _ffi.FireError(f"{entry.cls.__name__}.backward must return a tuple of {entry.num_args} gradients", code="INVALID_ARGUMENT")
        if len(grads_tuple) != entry.num_args:
            raise _ffi.FireError(f"{entry.cls.__name__}.backward returned {len(grads_tuple)} gradients, expected {entry.num_args}", code="INVALID_ARGUMENT")
        for slot_idx, arg_pos in enumerate(entry.tensor_arg_positions):
            if slot_idx >= int(n_in):
                break
            g = grads_tuple[arg_pos]
            if g is None:
                grad_in_out_ptr[slot_idx] = 0
            elif isinstance(g, Tensor):
                grad_in_out_ptr[slot_idx] = _steal_cloned_handle(g)
            else:
                raise _ffi.FireError(f"{entry.cls.__name__}.backward returned invalid gradient type {type(g).__name__}", code="INVALID_ARGUMENT")
        return 0
    except BaseException as exc:
        _record_callback_error(exc)
        return -1


def _custom_drop_trampoline(token: int) -> None:
    if _CUSTOM_FN_REGISTRY is not None and not sys.is_finalizing():
        _CUSTOM_FN_REGISTRY.pop(int(token), None)


_CUSTOM_BWD_CB = _CUSTOM_BWD_CB_TYPE(_custom_bwd_trampoline)
_CUSTOM_BWD_CB_PTR = ctypes.cast(_CUSTOM_BWD_CB, c_void_p)
_CUSTOM_DROP_CB = _DROP_CB_TYPE(_custom_drop_trampoline)
_CUSTOM_DROP_CB_PTR = ctypes.cast(_CUSTOM_DROP_CB, c_void_p)


class Function:
    """Base class for custom differentiable Python autograd ops matching `torch.autograd.Function`."""

    @staticmethod
    def forward(ctx: FunctionCtx, *args: Any, **kwargs: Any) -> Any: raise NotImplementedError
    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Any) -> Any: raise NotImplementedError

    @classmethod
    def apply(cls, *args: Any, **kwargs: Any) -> Any:
        from .tensor import Tensor

        ctx, grad_on = FunctionCtx(), memory.is_grad_enabled()
        tensor_positions = [i for i, a in enumerate(args) if isinstance(a, Tensor)]
        in_tensors = [args[i] for i in tensor_positions]
        needs_grad = grad_on and any(t.requires_grad for t in in_tensors)
        ctx.needs_input_grad = tuple(bool(grad_on and isinstance(a, Tensor) and a.requires_grad) for a in args)
        with memory.no_grad():
            raw_out = cls.forward(ctx, *args, **kwargs)

        if isinstance(raw_out, Tensor):
            out_is_single, out_items = True, [raw_out]
        elif isinstance(raw_out, tuple):
            out_is_single, out_items = False, list(raw_out)
        else:
            return raw_out

        out_tensor_positions = [i for i, o in enumerate(out_items) if isinstance(o, Tensor)]
        out_tensors = [out_items[i] for i in out_tensor_positions]
        if not needs_grad or not out_tensors:
            return raw_out

        in_arr, n_in = _ffi.handle_array([t.handle for t in in_tensors])
        out_arr, n_out = _ffi.handle_array([t.handle for t in out_tensors])
        tracked_arr = (c_uint64 * n_out)()
        token = next(_CUSTOM_TOKEN)
        _CUSTOM_FN_REGISTRY[token] = _CustomFnEntry(cls, ctx, len(args), tensor_positions, n_out)
        rc = _ffi.get_lib().fire_autograd_apply_custom(
            in_arr, n_in, out_arr, n_out, _CUSTOM_BWD_CB_PTR, c_void_p(token), _CUSTOM_DROP_CB_PTR, tracked_arr
        )
        if rc != 0:
            _CUSTOM_FN_REGISTRY.pop(token, None)
            _ffi.raise_last_error("fire_autograd_apply_custom failed")
        for k, pos in enumerate(out_tensor_positions):
            out_items[pos] = Tensor(int(tracked_arr[k]))
        return out_items[0] if out_is_single else tuple(out_items)


# ---------------------------------------------------------------------------
# Higher-Order `grad()` & Extended `backward()`
# ---------------------------------------------------------------------------

def grad(
    outputs: Tensor | Sequence[Tensor],
    inputs: Tensor | Sequence[Tensor],
    grad_outputs: Tensor | Sequence[Tensor | None] | None = None,
    retain_graph: bool | None = None,
    create_graph: bool = False,
    allow_unused: bool = False,
) -> tuple[Tensor | None, ...]:
    """Computes and returns gradients of `outputs` w.r.t. `inputs`, supporting `create_graph=True`."""
    from .tensor import Tensor

    outs = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    ins = [inputs] if isinstance(inputs, Tensor) else list(inputs)
    if not ins:
        return ()
    out_arr, n_out = _ffi.handle_array([t.handle for t in outs])
    in_arr, n_in = _ffi.handle_array([t.handle for t in ins])
    if grad_outputs is None:
        gout_arr, n_gout = None, 0
    elif isinstance(grad_outputs, Tensor):
        gout_arr, n_gout = _ffi.handle_array([grad_outputs.handle])
    else:
        gout_arr, n_gout = _ffi.handle_array([0 if g is None else g.handle for g in grad_outputs])
    ret_flag = bool(create_graph) if retain_graph is None else bool(retain_graph)
    res_arr = (c_uint64 * n_in)()
    _push_callback_frame(allow_post=False)
    try:
        rc = _ffi.get_lib().fire_autograd_grad_ext(
            out_arr, n_out, in_arr, n_in, gout_arr, n_gout,
            int(ret_flag), int(bool(create_graph)), int(bool(allow_unused)), res_arr,
        )
    finally:
        exc, _ = _pop_callback_frame()
    if exc is not None:
        raise exc
    _ffi.check_status(rc)
    return tuple(None if int(res_arr[i]) == 0 else Tensor(int(res_arr[i])) for i in range(n_in))


def tensor_backward(t: Tensor, gradient: Tensor | None = None, retain_graph: bool | None = None, create_graph: bool = False) -> None:
    """Executes reverse-mode autograd from `t` with optional `gradient`, `retain_graph`, and `create_graph`."""
    lib = _ffi.get_lib()
    ret_flag = bool(create_graph) if retain_graph is None else bool(retain_graph)
    _push_callback_frame(allow_post=True)
    try:
        ext_fn = getattr(lib, "fire_tensor_backward_ext", None)
        if ext_fn is not None:
            rc = ext_fn(t.handle, 0 if gradient is None else gradient.handle, int(ret_flag), int(bool(create_graph)))
        else:
            if gradient is not None or create_graph:
                raise _ffi.FireError("fire_tensor_backward_ext unavailable in native library", code="BACKEND_UNAVAILABLE")
            rc = lib.fire_backward_ext(t.handle, 1) if ret_flag else lib.fire_tensor_backward(t.handle)
    finally:
        exc, post_cbs = _pop_callback_frame()
    if exc is not None:
        raise exc
    _ffi.check_status(rc)
    for cb in post_cbs:
        cb()


# `nn.Module` Forward Pre / Forward / Full Backward Hook Runtime

class _ModuleBwdState:
    __slots__ = ("module", "hooks", "grad_output", "num_inputs", "tensor_positions", "num_outputs", "out_positions")

    def __init__(self, module: Module, hooks: list[Callable[..., Any]], num_inputs: int, tensor_positions: list[int]) -> None:
        self.module, self.hooks, self.num_inputs, self.tensor_positions = module, hooks, num_inputs, tensor_positions
        self.grad_output: tuple[Tensor | None, ...] = ()
        self.num_outputs, self.out_positions = 0, []

def _detach_hook_forward(ctx: FunctionCtx, state: _ModuleBwdState, *tensors: Any) -> Any:
    ctx.state = state
    detached = tuple(t.detach() for t in tensors)
    return detached[0] if len(detached) == 1 else detached

class _BackwardHookOutputFn(Function):
    forward = staticmethod(_detach_hook_forward)

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_outputs: Any) -> tuple[Any, ...]:
        st: _ModuleBwdState = ctx.state
        full_out: list[Tensor | None] = [None] * st.num_outputs
        for slot, pos in enumerate(st.out_positions):
            full_out[pos] = grad_outputs[slot]
        st.grad_output = tuple(full_out)
        if not st.tensor_positions:
            grad_in: tuple[Tensor | None, ...] = (None,) * st.num_inputs
            for hook in st.hooks:
                hook(st.module, grad_in, st.grad_output)
        return (None, *grad_outputs)

class _BackwardHookInputFn(Function):
    forward = staticmethod(_detach_hook_forward)

    @staticmethod
    def backward(ctx: FunctionCtx, *grad_inputs: Any) -> tuple[Any, ...]:
        st: _ModuleBwdState = ctx.state
        full_in: list[Tensor | None] = [None] * st.num_inputs
        for slot, pos in enumerate(st.tensor_positions):
            full_in[pos] = grad_inputs[slot]
        cur_in: tuple[Tensor | None, ...] = tuple(full_in)
        for hook in st.hooks:
            modified = hook(st.module, cur_in, st.grad_output)
            if modified is not None:
                cur_in = modified if isinstance(modified, tuple) else (modified,)
                if len(cur_in) != st.num_inputs:
                    raise _ffi.FireError(f"full_backward_hook returned {len(cur_in)} grad_inputs, expected {st.num_inputs}", code="INVALID_ARGUMENT")
        return (None, *(cur_in[pos] for pos in st.tensor_positions))

def _wrap_tuple_positions(fn_cls: type[Function], state: _ModuleBwdState, items: tuple[Any, ...], positions: list[int]) -> tuple[Any, ...]:
    wrapped = fn_cls.apply(state, *(items[i] for i in positions))
    w_tup = wrapped if isinstance(wrapped, tuple) else (wrapped,)
    out_list = list(items)
    for slot, pos in enumerate(positions):
        out_list[pos] = w_tup[slot]
    return tuple(out_list)

def register_module_hook(module: Module, attr: str, hook: Callable[..., Any], *, with_kwargs: bool = False) -> RemovableHandle:
    """Attaches a hook entry onto `module.<attr>` and returns a `RemovableHandle`."""
    hooks: dict[int, tuple[Callable[..., Any], bool]] | None = module.__dict__.get(attr)
    if hooks is None:
        hooks = {}
        object.__setattr__(module, attr, hooks)
    handle = RemovableHandle(lambda: None)
    hid = handle.id
    hooks[hid] = (hook, bool(with_kwargs))
    handle._remove_fn = lambda: hooks.pop(hid, None)
    return handle

def call_module_with_hooks(module: Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    """Executes `module.forward` surrounded by registered pre, forward, and full-backward hooks."""
    d = getattr(module, "__dict__", {})
    pre_hooks, fwd_hooks, bwd_hooks = d.get("_forward_pre_hooks"), d.get("_forward_hooks"), d.get("_full_backward_hooks")
    if not pre_hooks and not fwd_hooks and not bwd_hooks:
        return module.forward(*args, **kwargs)
    from .tensor import Tensor
    cur_args, cur_kwargs = args, kwargs
    if pre_hooks:
        for hook, with_kw in list(pre_hooks.values()):
            res = hook(module, cur_args, cur_kwargs) if with_kw else hook(module, cur_args)
            if res is not None:
                if with_kw:
                    cur_args, cur_kwargs = res
                else:
                    cur_args = res if isinstance(res, tuple) else (res,)
    bwd_state: _ModuleBwdState | None = None
    if bwd_hooks and memory.is_grad_enabled():
        t_pos = [i for i, a in enumerate(cur_args) if isinstance(a, Tensor) and a.requires_grad]
        bwd_state = _ModuleBwdState(module, [h for h, _ in bwd_hooks.values()], len(cur_args), t_pos)
        if t_pos:
            cur_args = _wrap_tuple_positions(_BackwardHookInputFn, bwd_state, cur_args, t_pos)
    out = module.forward(*cur_args, **cur_kwargs)
    if fwd_hooks:
        for hook, with_kw in list(fwd_hooks.values()):
            res = hook(module, cur_args, cur_kwargs, out) if with_kw else hook(module, cur_args, out)
            if res is not None:
                out = res
    if bwd_state is not None:
        if isinstance(out, Tensor) and out.requires_grad:
            bwd_state.num_outputs, bwd_state.out_positions = 1, [0]
            out = _BackwardHookOutputFn.apply(bwd_state, out)
        elif isinstance(out, tuple):
            o_pos = [i for i, o in enumerate(out) if isinstance(o, Tensor) and o.requires_grad]
            if o_pos:
                bwd_state.num_outputs, bwd_state.out_positions = len(out), o_pos
                out = _wrap_tuple_positions(_BackwardHookOutputFn, bwd_state, out, o_pos)
    return out


__all__ = [
    "RemovableHandle", "FunctionCtx", "Function", "grad", "register_hook",
    "tensor_backward", "queue_post_backward_callback", "register_module_hook", "call_module_with_hooks",
]
