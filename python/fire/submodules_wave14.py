"""Wave 14 submodules: `quasirandom`, `random`, `nn.parallel`, `utils.checkpoint`, `utils.hooks`, `compiler`, `library`."""

from __future__ import annotations

from contextlib import contextmanager
import copy, functools, sys, threading
from types import ModuleType
from typing import Any, Callable, Iterator, Sequence

from . import _ffi, autograd_ext, autograd_fn, compile_ext, device_backends, distributed, memory, nn, nn_attention, ops, serialization_state, types_surface
from .tensor import Tensor

# 1. `fire.quasirandom.SobolEngine`
def _free_sobol(h: int, _ffi_mod: Any = _ffi, _fin: Callable[[], bool] = sys.is_finalizing) -> None:
    if h and not _fin():
        try: _ffi_mod.get_lib().fire_w14_sobol_free(h)
        except Exception: pass

class SobolEngine:
    """Quasi-random Sobol generator backed by native `fire_w14_sobol_*` FFI."""
    MAXBIT, MAXDIM = 30, 1111
    __slots__ = ("_handle", "scramble", "seed")

    def __init__(self, dimension: int, scramble: bool = False, seed: int | None = None) -> None:
        dim = _ffi.check_size_t(dimension, "dimension")
        hs, sv = (0, 0) if seed is None else (1, int(seed) & 0xFFFFFFFFFFFFFFFF)
        self._handle: int = _ffi.check_handle(_ffi.get_lib().fire_w14_sobol_new(dim, int(bool(scramble)), hs, sv))
        self.scramble, self.seed = bool(scramble), seed

    def __del__(self, _free: Callable[[int], None] = _free_sobol) -> None:
        h = getattr(self, "_handle", 0)
        if h: self._handle = 0; _free(h)

    handle = property(lambda self: self._handle)
    dimension = property(lambda self: _ffi.check_nonneg(_ffi.get_lib().fire_w14_sobol_dimension(self._handle)))
    num_generated = property(lambda self: _ffi.check_nonneg(_ffi.get_lib().fire_w14_sobol_num_generated(self._handle)))

    def _draw_impl(self, fn_name: str, arg: int, out: Tensor | None, dtype: Any) -> Tensor:
        if out is not None:
            if not isinstance(out, Tensor): raise _ffi.FireError(f"SobolEngine out must be Tensor, got {type(out).__name__}", code="INVALID_ARGUMENT")
            if dtype is not None and str(types_surface.normalize_dtype(dtype)) != out.dtype: raise _ffi.FireError(f"SobolEngine dtype {dtype!r} != out.dtype '{out.dtype}'", code="DTYPE_MISMATCH")
            dt_c, dev_c = _ffi.parse_dtype(out.dtype), _ffi.parse_device(out.device)
        else:
            dt = serialization_state.get_default_dtype() if dtype is None else str(types_surface.normalize_dtype(dtype))
            dt_c, dev_c = _ffi.parse_dtype(dt), _ffi.parse_device("cpu")
        res = Tensor._from_handle(getattr(_ffi.get_lib(), fn_name)(self._handle, arg, dt_c, dev_c))
        if out is None: return res
        if out.shape != res.shape: raise _ffi.FireError(f"SobolEngine out shape {out.shape} != {res.shape}", code="SHAPE_MISMATCH")
        return out.copy_(res)

    def draw(self, n: int = 1, out: Tensor | None = None, dtype: Any = None) -> Tensor: return self._draw_impl("fire_w14_sobol_draw", _ffi.check_size_t(n, "n"), out, dtype)
    def draw_base2(self, m: int, out: Tensor | None = None, dtype: Any = None) -> Tensor:
        if isinstance(m, bool) or not isinstance(m, int) or m < 0 or m > 0xFFFFFFFF: raise _ffi.FireError(f"SobolEngine.draw_base2 m must be in [0, 2^32), got {m!r}", code="INVALID_ARGUMENT")
        return self._draw_impl("fire_w14_sobol_draw_base2", int(m), out, dtype)
    def fast_forward(self, n: int) -> SobolEngine: _ffi.check_status(_ffi.get_lib().fire_w14_sobol_fast_forward(self._handle, _ffi.check_size_t(n, "n"))); return self
    def reset(self) -> SobolEngine: _ffi.check_status(_ffi.get_lib().fire_w14_sobol_reset(self._handle)); return self
    def __repr__(self) -> str: return f"SobolEngine(dimension={self.dimension}, scramble={self.scramble}, num_generated={self.num_generated})"

# 2. `fire.random`
get_rng_state, set_rng_state = serialization_state.get_rng_state, serialization_state.set_rng_state
manual_seed, seed, initial_seed = serialization_state.manual_seed, serialization_state.seed, serialization_state.initial_seed

@contextmanager
def fork_rng(devices: Sequence[Any] | None = None, enabled: bool = True, _caller: str = "fork_rng", _devices_kw: str = "devices", device_type: str = "cuda") -> Iterator[None]:
    """Context manager saving and restoring CPU/CUDA/ROCm RNG states (`torch.random.fork_rng`)."""
    _ = (_caller, _devices_kw)
    if not enabled: yield; return
    cpu_state, saved_gpu, dev_mods = get_rng_state(), [], {"cuda": device_backends.cuda, "rocm": device_backends.rocm}
    def _cap(bm: Any, idx: int) -> None:
        if bm is not None and hasattr(bm, "get_rng_state") and hasattr(bm, "set_rng_state") and bm.is_available(): saved_gpu.append((bm, idx, bm.get_rng_state(idx)))
    if devices is None:
        for bm in dev_mods.values():
            if hasattr(bm, "get_rng_state") and bm.is_available():
                for idx in range(bm.device_count()): _cap(bm, idx)
    else:
        dk = str(device_type).strip().lower()
        for item in devices:
            if isinstance(item, int) and not isinstance(item, bool): _cap(dev_mods.get(dk), int(item))
            else: d = types_surface.normalize_device(item); _cap(dev_mods.get(d.type), 0 if d.index is None else int(d.index))
    try: yield
    finally:
        for bm, idx, st in saved_gpu: bm.set_rng_state(st, idx)
        set_rng_state(cpu_state)

# 3. `fire.nn.parallel`
DistributedDataParallel = distributed.DistributedDataParallel

def _norm_dev(dev: Any) -> str: return str(types_surface.normalize_device(dev))
def _move_tree(obj: Any, dev: str) -> Any:
    if isinstance(obj, Tensor): return obj if obj.device == dev else obj.to(device=dev)
    if isinstance(obj, (tuple, list)): return type(obj)(_move_tree(x, dev) for x in obj)
    return {k: _move_tree(v, dev) for k, v in obj.items()} if isinstance(obj, dict) else obj

def _split_tensor(t: Tensor, n: int, dim: int) -> list[Tensor]:
    if n <= 1: return [t]
    ax = dim + t.ndim if dim < 0 else dim
    if ax < 0 or ax >= t.ndim: raise _ffi.FireError(f"scatter dim {dim} out of range for {t.shape}", code="OUT_OF_BOUNDS")
    base, rem = divmod(t.shape[ax], n)
    out, off = [], 0
    for i in range(n): ln = base + (i < rem); out.append(t.narrow(ax, off, ln)); off += ln
    return out

def scatter(inputs: Any, target_gpus: Sequence[Any], dim: int = 0) -> tuple[Any, ...]:
    """Splits tensors across `target_gpus` along `dim` (`torch.nn.parallel.scatter`)."""
    devs = [_norm_dev(d) for d in target_gpus]
    n = len(devs)
    if n == 0: return ()
    def _rec(obj: Any) -> list[Any]:
        if isinstance(obj, Tensor): return [_move_tree(c, d) for c, d in zip(_split_tensor(obj, n, dim), devs)]
        if isinstance(obj, (tuple, list)) and obj: return [type(obj)(xs) for xs in zip(*(_rec(x) for x in obj))]
        if isinstance(obj, dict) and obj:
            ks, vs = list(obj.keys()), [_rec(v) for v in obj.values()]
            return [{k: vs[j][i] for j, k in enumerate(ks)} for i in range(n)]
        return [obj] * n
    return tuple(_rec(inputs))

def gather(outputs: Sequence[Any], target_device: Any, dim: int = 0) -> Any:
    """Gathers scattered outputs onto `target_device` and concatenates along `dim`."""
    items = list(outputs)
    if not items: return []
    dev = _norm_dev(target_device)
    def _rec(seq: list[Any]) -> Any:
        f = seq[0]
        if isinstance(f, Tensor):
            mv = [_move_tree(x, dev) for x in seq]
            return mv[0] if len(mv) == 1 else (ops.stack(mv, dim=0) if f.ndim == 0 else ops.cat(mv, dim=dim))
        if isinstance(f, (tuple, list)): return type(f)(_rec([x[i] for x in seq]) for i in range(len(f)))
        return {k: _rec([x[k] for x in seq]) for k in f} if isinstance(f, dict) else f
    return _rec(items)

def replicate(network: nn.Module, devices: Sequence[Any], detach: bool = False) -> list[nn.Module]:
    """Replicates `network` across `devices` (`torch.nn.parallel.replicate`)."""
    devs, params, bufs = [_norm_dev(d) for d in devices], network.parameters(), network.buffers()
    base_dev, out = (str(params[0].device) if params else "cpu"), []
    for idx, dev in enumerate(devs):
        if idx == 0 and not detach and dev == base_dev: out.append(network); continue
        memo: dict[int, Any] = {}
        for p in params:
            if id(p) not in memo:
                c = p.detach().clone() if detach else p.clone()
                memo[id(p)] = c if str(c.device) == dev else c.to(device=dev)
        for b in bufs:
            if id(b) not in memo:
                c = b.detach().clone()
                memo[id(b)] = c if str(c.device) == dev else c.to(device=dev)
        out.append(copy.deepcopy(network, memo))
    return out
def parallel_apply(modules: Sequence[nn.Module], inputs: Sequence[Any], kwargs_tup: Sequence[dict[str, Any]] | None = None, devices: Sequence[Any] | None = None) -> list[Any]:
    _ = devices
    kws = kwargs_tup if kwargs_tup is not None else [{} for _ in modules]
    return [m(*(inp if isinstance(inp, tuple) else (inp,)), **kw) for m, inp, kw in zip(modules, inputs, kws)]
class DataParallel(nn.Module):
    """Single-process drop-in wrapper matching `torch.nn.DataParallel`."""
    def __init__(self, module: nn.Module, device_ids: Sequence[Any] | None = None, output_device: Any = None, dim: int = 0) -> None:
        self.module, self.dim = module, int(dim)
        self.device_ids: list[str] | None = None if device_ids is None else [_norm_dev(d) for d in device_ids]
        self.output_device: str | None = None if output_device is None else _norm_dev(output_device)
    def forward(self, *inputs: Any, **kwargs: Any) -> Any:
        if not self.device_ids or len(self.device_ids) <= 1:
            if self.device_ids: inputs, kwargs = _move_tree(inputs, self.device_ids[0]), _move_tree(kwargs, self.device_ids[0])
            out = self.module(*inputs, **kwargs)
            return _move_tree(out, self.output_device) if self.output_device is not None else out
        s_in = scatter(inputs, self.device_ids, dim=self.dim)
        s_kw = scatter(kwargs, self.device_ids, dim=self.dim) if kwargs else tuple({} for _ in self.device_ids)
        devs = self.device_ids[: len(s_in)]
        return gather(parallel_apply(replicate(self.module, devs), s_in, s_kw, devs), self.output_device or devs[0], dim=self.dim)

# 4. `fire.utils.checkpoint`
class _CheckpointFn(autograd_fn.Function):
    @staticmethod
    def forward(ctx: autograd_fn.FunctionCtx, meta: dict[str, Any], *items: Any) -> Any:
        ctx.meta, ctx.rng_state = meta, (get_rng_state() if meta["preserve_rng"] else None)
        if meta["mode"] == "args":
            ctx.num_args, ctx.t_pos = len(items), [i for i, a in enumerate(items) if isinstance(a, Tensor)]
            ctx.t_req = [items[i].requires_grad for i in ctx.t_pos]
            ctx.non_tensors = {i: a for i, a in enumerate(items) if not isinstance(a, Tensor)}
            ctx.save_for_backward(*(items[i].detach() for i in ctx.t_pos))
            return meta["fn"](*items, **meta["kwargs"])
        ctx.params = items
        return meta["fn"](*meta["args"], **meta["kwargs"])

    @staticmethod
    def backward(ctx: autograd_fn.FunctionCtx, *grad_outputs: Any) -> tuple[Any, ...]:
        meta = ctx.meta
        if meta["mode"] == "args":
            re_t = [t.detach().requires_grad_(req) for t, req in zip(ctx.saved_tensors, ctx.t_req)]
            call_args: list[Any] = [ctx.non_tensors.get(i) for i in range(ctx.num_args)]
            for pos, t in zip(ctx.t_pos, re_t): call_args[pos] = t
        else:
            re_t, call_args = [], list(meta["args"])
        with fork_rng(enabled=ctx.rng_state is not None), autograd_ext.enable_grad():
            if ctx.rng_state is not None: set_rng_state(ctx.rng_state)
            raw = meta["fn"](*call_args, **meta["kwargs"])
        outs = [raw] if isinstance(raw, Tensor) else (list(raw) if isinstance(raw, tuple) else [])
        pairs = [(o, g.detach()) for o, g in zip([x for x in outs if isinstance(x, Tensor)], grad_outputs) if o.requires_grad and g is not None]
        if meta["mode"] == "params":
            return (None, *(None for _ in ctx.params)) if not pairs else (None, *autograd_fn.grad([o for o, _ in pairs], list(ctx.params), grad_outputs=[g for _, g in pairs], allow_unused=True))
        if len(pairs) == 1: autograd_fn.tensor_backward(pairs[0][0], gradient=pairs[0][1])
        elif len(pairs) > 1:
            total = (pairs[0][0] * pairs[0][1]).sum()
            for o, g in pairs[1:]: total = total + (o * g).sum()
            autograd_fn.tensor_backward(total)
        grads: list[Any] = [None] * ctx.num_args
        for pos, t, req in zip(ctx.t_pos, re_t, ctx.t_req):
            if req: grads[pos] = t.grad
        return (None, *grads)

def checkpoint(function: Callable[..., Any], *args: Any, use_reentrant: bool | None = None, preserve_rng_state: bool = True, **kwargs: Any) -> Any:
    """Activation checkpointing trading compute for memory (`torch.utils.checkpoint.checkpoint`)."""
    _ = use_reentrant
    if not memory.is_grad_enabled(): return function(*args, **kwargs)
    if any(isinstance(a, Tensor) and a.requires_grad for a in args):
        return _CheckpointFn.apply({"mode": "args", "fn": function, "kwargs": kwargs, "preserve_rng": bool(preserve_rng_state)}, *args)
    if isinstance(function, nn.Module):
        req = [p for p in function.parameters() if p.requires_grad]
        if req: return _CheckpointFn.apply({"mode": "params", "fn": function, "args": args, "kwargs": kwargs, "preserve_rng": bool(preserve_rng_state)}, *req)
    return function(*args, **kwargs)

def checkpoint_sequential(functions: nn.Sequential | Sequence[Callable[..., Any]], segments: int, input: Any, use_reentrant: bool = False, **kwargs: Any) -> Any:
    """Checkpoints a sequential list of modules in `segments` chunks."""
    if isinstance(segments, bool) or not isinstance(segments, int) or segments < 1: raise _ffi.FireError(f"checkpoint_sequential segments must be >= 1, got {segments!r}", code="INVALID_ARGUMENT")
    funcs = list(functions)
    if not funcs: return input
    segs = min(int(segments), len(funcs))
    seg_size, end, cur = len(funcs) // segs, -1, input
    def _run(a: int, b: int) -> Callable[[Any], Any]:
        def _fwd(x: Any) -> Any:
            for i in range(a, b + 1): x = funcs[i](x)
            return x
        return _fwd
    for start in range(0, seg_size * (segs - 1), seg_size):
        end = start + seg_size - 1
        cur = checkpoint(_run(start, end), cur, use_reentrant=use_reentrant, **kwargs)
    return _run(end + 1, len(funcs) - 1)(cur)

# 5. `fire.utils.hooks`
RemovableHandle = autograd_fn.RemovableHandle
def unserializable_hook(f: Callable[..., Any]) -> Callable[..., Any]:
    setattr(f, "__torch_unserializable__", True); setattr(f, "__fire_unserializable__", True); return f
class _BwdOutFn(autograd_fn.Function):
    forward = staticmethod(autograd_fn._detach_hook_forward)
    @staticmethod
    def backward(ctx: autograd_fn.FunctionCtx, *grad_outputs: Any) -> tuple[Any, ...]:
        st, pre = ctx.state
        cur: tuple[Any, ...] = BackwardHook.pack_with_none(st.out_positions, grad_outputs, st.num_outputs)
        for hk in pre:
            mod = hk(st.module, cur)
            if mod is not None:
                cur = mod if isinstance(mod, tuple) else (mod,)
                if len(cur) != st.num_outputs: raise _ffi.FireError(f"backward_pre_hook returned {len(cur)} grad_outputs, expected {st.num_outputs}", code="INVALID_ARGUMENT")
        st.grad_output = cur
        if not st.tensor_positions:
            g_in = (None,) * st.num_inputs
            for hk in st.hooks: hk(st.module, g_in, st.grad_output)
        return (None, *(cur[p] for p in st.out_positions))
class BackwardHook:
    """Wrapper applying PyTorch-style full module backward hooks (`torch.utils.hooks.BackwardHook`)."""
    def __init__(self, module: nn.Module, user_hooks: Sequence[Callable[..., Any]], user_pre_hooks: Sequence[Callable[..., Any]] = ()) -> None:
        self.module, self.user_hooks, self.user_pre_hooks, self._state = module, list(user_hooks), list(user_pre_hooks), None
    @staticmethod
    def pack_with_none(indices: Sequence[int], values: Sequence[Any], size: int) -> tuple[Any, ...]:
        out: list[Any] = [None] * int(size)
        for idx, val in zip(indices, values): out[idx] = val
        return tuple(out)
    @staticmethod
    def unpack_none(indices: Sequence[int], values: Sequence[Any]) -> tuple[Any, ...]: return tuple(values[i] for i in indices)
    def setup_input_hook(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        if not memory.is_grad_enabled() or (not self.user_hooks and not self.user_pre_hooks): return args
        t_pos = [i for i, a in enumerate(args) if isinstance(a, Tensor) and a.requires_grad]
        self._state = autograd_fn._ModuleBwdState(self.module, self.user_hooks, len(args), t_pos)
        return autograd_fn._wrap_tuple_positions(autograd_fn._BackwardHookInputFn, self._state, args, t_pos) if (t_pos and self.user_hooks) else args
    def setup_output_hook(self, args: Any) -> Any:
        if self._state is None or not memory.is_grad_enabled(): return args
        st_pair = (self._state, self.user_pre_hooks)
        if isinstance(args, Tensor) and args.requires_grad:
            self._state.num_outputs, self._state.out_positions = 1, [0]
            return _BwdOutFn.apply(st_pair, args)
        if isinstance(args, tuple):
            o_pos = [i for i, o in enumerate(args) if isinstance(o, Tensor) and o.requires_grad]
            if o_pos: self._state.num_outputs, self._state.out_positions = len(args), o_pos; return autograd_fn._wrap_tuple_positions(_BwdOutFn, st_pair, args, o_pos)
        return args
# 6. `fire.compiler`
_COMPILER_TLS = threading.local()
def is_compiling() -> bool: return bool(getattr(_COMPILER_TLS, "compiling", False) and not getattr(_COMPILER_TLS, "disabled", False))
def cudagraph_mark_step_begin() -> None: _COMPILER_TLS.cudagraph_step = int(getattr(_COMPILER_TLS, "cudagraph_step", 0)) + 1
def _mark_fn(fn: Callable[..., Any], attr: str) -> Callable[..., Any]:
    try: setattr(fn, attr, True)
    except Exception: pass
    return fn
def allow_in_graph(fn: Callable[..., Any]) -> Callable[..., Any]: return _mark_fn(fn, "_fire_allow_in_graph")
def assume_constant_result(fn: Callable[..., Any]) -> Callable[..., Any]: return _mark_fn(fn, "_fire_assume_constant_result")

class _DisableCtx:
    def __init__(self, recursive: bool = True, reason: str | None = None) -> None: self.recursive, self.reason, self._prev = bool(recursive), reason, False
    def __enter__(self) -> None: self._prev, _COMPILER_TLS.disabled = bool(getattr(_COMPILER_TLS, "disabled", False)), True
    def __exit__(self, *args: Any) -> None: _COMPILER_TLS.disabled = self._prev
    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if not self.recursive: return fn(*args, **kwargs)
            with _DisableCtx(recursive=True, reason=self.reason): return fn(*args, **kwargs)
        setattr(_wrapped, "_fire_compile_disabled", True); return _wrapped
def disable(fn: Callable[..., Any] | None = None, recursive: bool = True, *, reason: str | None = None) -> Any:
    ctx = _DisableCtx(recursive=recursive, reason=reason); return ctx if fn is None else ctx(fn)
def compile(model: Callable[..., Any] | None = None, *, fullgraph: bool = False, dynamic: bool | None = None, backend: str | Callable[..., Any] = "inductor", mode: str | None = None, options: dict[str, Any] | None = None, disable: bool = False, device: str | None = None) -> Any:
    """Compiles a callable/module via Fire's graph compiler with eager fallback when `fullgraph=False`."""
    _ = (dynamic, backend, mode, options)
    def _dec(target: Callable[..., Any]) -> Callable[..., Any]:
        if disable or getattr(target, "_fire_compile_disabled", False): return target
        compiled = compile_ext.compile_fn(target, device=device)
        @functools.wraps(target)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if getattr(_COMPILER_TLS, "disabled", False) or kwargs or not all(isinstance(a, Tensor) for a in args):
                if fullgraph and not getattr(_COMPILER_TLS, "disabled", False): raise _ffi.FireError("fire.compiler.compile(fullgraph=True) requires positional Tensor inputs", code="INVALID_ARGUMENT")
                return target(*args, **kwargs)
            prev, _COMPILER_TLS.compiling = bool(getattr(_COMPILER_TLS, "compiling", False)), True
            try: return compiled(*args)
            except (_ffi.FireError, TypeError, AttributeError):
                if fullgraph: raise
            finally: _COMPILER_TLS.compiling = prev
            return target(*args)
        _wrapped.compiled_graphs = compiled.compiled_graphs  # type: ignore[attr-defined]
        return _wrapped
    return _dec if model is None else _dec(model)
# 7. `fire.library`
class CustomOpDef:
    """Registered custom operator with device dispatch, meta/fake kernel, and optional autograd."""
    def __init__(self, qualname: str, *, schema: str | None = None, mutates_args: Sequence[str] = ()) -> None:
        self.qualname, self.__name__, self.__qualname__ = qualname, qualname.split("::", 1)[-1], qualname
        self.schema, self.mutates_args, self.impls = schema, tuple(mutates_args), {}
        self.fake_impl: Callable[..., Any] | None = None
        self._autograd_bwd: Callable[..., Any] | None = None
        self._setup_ctx: Callable[..., Any] | None = None
    def register_fake(self, fn: Callable[..., Any] | None = None) -> Any:
        def _reg(f: Callable[..., Any]) -> Callable[..., Any]: self.fake_impl = f; return f
        return _reg if fn is None else _reg(fn)
    def register_kernel(self, device_types: str | Sequence[str] | None, fn: Callable[..., Any] | None = None) -> Any:
        keys = ["default"] if device_types is None else ([device_types] if isinstance(device_types, str) else list(device_types))
        def _reg(f: Callable[..., Any]) -> Callable[..., Any]:
            for k in keys: self.impls[str(k).strip().lower()] = f
            return f
        return _reg if fn is None else _reg(fn)
    def register_autograd(self, backward: Callable[..., Any], *, setup_context: Callable[..., Any] | None = None) -> None: self._autograd_bwd, self._setup_ctx = backward, setup_context
    def _dispatch_impl(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Callable[..., Any]:
        ts = [x for x in (*args, *kwargs.values()) if isinstance(x, Tensor)]
        if any(t.device == "meta" for t in ts) and self.fake_impl is not None: return self.fake_impl
        dev = ts[0].device.split(":", 1)[0].lower() if ts else "cpu"
        for key in (dev, "compositeexplicitautograd", "default"):
            if key in self.impls: return self.impls[key]
        raise _ffi.FireError(f"No implementation for custom op '{self.qualname}' on '{dev}'", code="INVALID_ARGUMENT")
    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        fn = self._dispatch_impl(args, kwargs)
        if self._autograd_bwd is None or not memory.is_grad_enabled() or not any(isinstance(a, Tensor) and a.requires_grad for a in args): return fn(*args, **kwargs)
        bwd, setup = self._autograd_bwd, self._setup_ctx
        class _OpFn(autograd_fn.Function):
            @staticmethod
            def forward(ctx: autograd_fn.FunctionCtx, *in_args: Any) -> Any:
                out = fn(*in_args, **kwargs)
                if setup is not None: setup(ctx, in_args, out)
                return out
            @staticmethod
            def backward(ctx: autograd_fn.FunctionCtx, *g_outs: Any) -> Any: return bwd(ctx, *g_outs)
        return _OpFn.apply(*args)

_CUSTOM_OPS: dict[str, CustomOpDef] = {}
def _op_entry(qualname: str, lib: Library | None = None) -> CustomOpDef:
    if "::" not in qualname: raise _ffi.FireError(f"Custom op name must be 'namespace::name', got {qualname!r}", code="INVALID_ARGUMENT")
    op = _CUSTOM_OPS.setdefault(qualname, CustomOpDef(qualname))
    if lib is not None: lib._owned.append(qualname)
    return op
def get_op(qualname: str) -> CustomOpDef:
    if qualname not in _CUSTOM_OPS: raise _ffi.FireError(f"Unknown custom op '{qualname}'", code="INVALID_ARGUMENT")
    return _CUSTOM_OPS[qualname]
def define(qualname: str, schema: str, *, lib: Library | None = None, tags: Sequence[Any] = ()) -> CustomOpDef:
    _ = tags; op = _op_entry(qualname, lib); op.schema = str(schema); return op
def impl(qualname: str, device_types: str | Sequence[str], func: Callable[..., Any] | None = None, *, lib: Library | None = None) -> Any: return _op_entry(qualname, lib).register_kernel(device_types, func)
def register_fake(qualname: str, func: Callable[..., Any] | None = None, *, lib: Library | None = None, _stacklevel: int = 1) -> Any: _ = _stacklevel; return _op_entry(qualname, lib).register_fake(func)
def custom_op(name: str, fn: Callable[..., Any] | None = None, /, *, mutates_args: str | Sequence[str], device_types: str | Sequence[str] | None = None, schema: str | None = None) -> Any:
    mut = (mutates_args,) if isinstance(mutates_args, str) else tuple(mutates_args)
    def _dec(f: Callable[..., Any]) -> CustomOpDef:
        op = _op_entry(name); op.mutates_args = mut
        if schema is not None: op.schema = schema
        op.register_kernel(device_types, f); return op
    return _dec if fn is None else _dec(fn)

class Library:
    """Namespace-scoped custom op registration handle (`torch.library.Library`)."""
    def __init__(self, ns: str, kind: str, dispatch_key: str = "") -> None:
        if kind not in ("DEF", "IMPL", "FRAGMENT"): raise _ffi.FireError(f"Invalid Library kind {kind!r}", code="INVALID_ARGUMENT")
        self.ns, self.kind, self.dispatch_key, self._owned, self._fallbacks = str(ns), kind, str(dispatch_key), [], {}
    def define(self, schema: str, alias_analysis: str = "", *, tags: Sequence[Any] = ()) -> str:
        _ = alias_analysis; op_name = schema.split("(", 1)[0].strip()
        define(op_name if "::" in op_name else f"{self.ns}::{op_name}", schema, lib=self, tags=tags); return op_name
    def impl(self, op_name: str, fn: Callable[..., Any], dispatch_key: str = "", *, with_keyset: bool = False) -> None:
        _ = with_keyset; impl(op_name if "::" in op_name else f"{self.ns}::{op_name}", dispatch_key or self.dispatch_key or "default", fn, lib=self)
    def fallback(self, fn: Callable[..., Any], dispatch_key: str = "", *, with_keyset: bool = False) -> None:
        _ = with_keyset; self._fallbacks[(dispatch_key or self.dispatch_key or "default").strip().lower()] = fn
    def _destroy(self) -> None:
        for qn in self._owned: _CUSTOM_OPS.pop(qn, None)
        self._owned.clear()

# 8. `attach_submodules_wave14(fire_mod)`
class _CallableFlexModule(ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> Any: return nn_attention.flex_attention(*args, **kwargs)
def _make_mod(full_name: str, attrs: dict[str, Any], *, is_pkg: bool = False, cls: type[ModuleType] = ModuleType) -> ModuleType:
    mod = cls(full_name)
    if is_pkg: mod.__path__ = []  # type: ignore[attr-defined]
    for k, v in attrs.items(): setattr(mod, k, v)
    mod.__all__, sys.modules[full_name] = list(attrs.keys()), mod  # type: ignore[attr-defined]
    return mod
def _append_unique(target: Any, names: Sequence[str]) -> None:
    al = getattr(target, "__all__", None)
    if isinstance(al, list):
        for n in names:
            if n not in al: al.append(n)
def attach_submodules_wave14(fire_mod: ModuleType) -> dict[str, ModuleType]:
    """Attaches all 9 Wave 14 submodules onto `fire_mod` and registers them in `sys.modules`."""
    g = globals()
    flex_ex = {k: getattr(nn_attention, k) for k in ("flex_attention", "BlockMask", "create_block_mask", "create_mask", "create_causal_block_mask", "create_sliding_window_block_mask", "create_document_block_mask")}
    flex_mod = _make_mod("fire.nn.attention.flex_attention", flex_ex, cls=_CallableFlexModule)
    attn_mod = _make_mod("fire.nn.attention", {"SDPBackend": nn_attention.SDPBackend, "sdpa_kernel": nn_attention.sdpa_kernel, "current_sdpa_backends": nn_attention.current_sdpa_backends, "flex_attention": flex_mod, **{k: v for k, v in flex_ex.items() if k != "flex_attention"}}, is_pkg=True)
    specs = {
        "fire.quasirandom": ("SobolEngine",), "fire.random": ("get_rng_state", "set_rng_state", "manual_seed", "seed", "initial_seed", "fork_rng"),
        "fire.nn.parallel": ("DistributedDataParallel", "DataParallel", "replicate", "scatter", "gather", "parallel_apply"),
        "fire.utils.checkpoint": ("checkpoint", "checkpoint_sequential"), "fire.utils.hooks": ("RemovableHandle", "BackwardHook", "unserializable_hook"),
        "fire.compiler": ("compile", "disable", "is_compiling", "cudagraph_mark_step_begin", "allow_in_graph", "assume_constant_result"),
        "fire.library": ("Library", "custom_op", "impl", "register_fake", "define", "CustomOpDef", "get_op"),
    }
    mods = {"fire.nn.attention": attn_mod, "fire.nn.attention.flex_attention": flex_mod, **{p: _make_mod(p, {k: g[k] for k in ks}) for p, ks in specs.items()}}
    nn_mod = getattr(fire_mod, "nn", nn)
    if not hasattr(nn_mod, "__path__"): nn_mod.__path__ = []
    nn_mod.attention, nn_mod.parallel, nn_mod.DataParallel = attn_mod, mods["fire.nn.parallel"], DataParallel
    _append_unique(nn_mod, ("attention", "parallel", "DataParallel"))
    utils_mod = getattr(fire_mod, "utils", sys.modules.get("fire.utils"))
    if utils_mod is not None:
        if not hasattr(utils_mod, "__path__"): utils_mod.__path__ = []
        utils_mod.checkpoint, utils_mod.hooks = mods["fire.utils.checkpoint"], mods["fire.utils.hooks"]
    for attr in ("quasirandom", "random", "compiler", "library"): setattr(fire_mod, attr, mods[f"fire.{attr}"])
    _append_unique(fire_mod, ("quasirandom", "random", "compiler", "library"))
    return mods
__all__ = [
    "SobolEngine", "get_rng_state", "set_rng_state", "manual_seed", "seed", "initial_seed", "fork_rng",
    "DistributedDataParallel", "DataParallel", "replicate", "scatter", "gather", "parallel_apply",
    "checkpoint", "checkpoint_sequential", "RemovableHandle", "BackwardHook", "unserializable_hook",
    "compile", "disable", "is_compiling", "cudagraph_mark_step_begin", "allow_in_graph", "assume_constant_result",
    "Library", "custom_op", "impl", "register_fake", "define", "CustomOpDef", "get_op", "attach_submodules_wave14",
]
