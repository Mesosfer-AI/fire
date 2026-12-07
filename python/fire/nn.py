"""Neural network layers, module lifecycle, containers, and quantized linear kernels."""

from __future__ import annotations

import math
from typing import Any, Iterable, Iterator, Mapping

from . import _ffi, autograd_fn, memory, ops
from .autograd_fn import RemovableHandle
from .tensor import Generator, Tensor, ones, rand, randn, tensor, zeros


class Module:
    """Base class for composable Fire neural network layers with PyTorch-like lifecycle."""

    _training: bool = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any: return autograd_fn.call_module_with_hooks(self, args, kwargs)
    def forward(self, *args: Any, **kwargs: Any) -> Any: raise NotImplementedError
    def register_forward_pre_hook(self, hook: Any, *, with_kwargs: bool = False) -> RemovableHandle: return autograd_fn.register_module_hook(self, "_forward_pre_hooks", hook, with_kwargs=with_kwargs)
    def register_forward_hook(self, hook: Any, *, with_kwargs: bool = False) -> RemovableHandle: return autograd_fn.register_module_hook(self, "_forward_hooks", hook, with_kwargs=with_kwargs)
    def register_full_backward_hook(self, hook: Any) -> RemovableHandle: return autograd_fn.register_module_hook(self, "_full_backward_hooks", hook)

    @property
    def training(self) -> bool: return bool(getattr(self, "_training", True))
    @training.setter
    def training(self, mode: bool) -> None: self._training = bool(mode)

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name.startswith("_") or not hasattr(self, "__dict__"):
            return
        bufs = self.__dict__.get("_buffers_set")
        if (bufs is not None and name in bufs) or name in getattr(self, "_pruned_attrs", ()):
            return
        params = self.__dict__.get("_param_names")
        if isinstance(value, Tensor):
            if value.requires_grad:
                if params is None:
                    params = set()
                    object.__setattr__(self, "_param_names", params)
                params.add(name)
        elif params is not None:
            params.discard(name)

    def _buffer_names(self) -> set[str]: return set(getattr(self, "_buffers_set", ()))
    def _registered_param_names(self) -> set[str]: return set(getattr(self, "_param_names", ()))

    def register_parameter(self, name: str, value: Tensor | None) -> None:
        bufs = self.__dict__.get("_buffers_set")
        if bufs is not None: bufs.discard(name)
        params = self.__dict__.setdefault("_param_names", set())
        if value is None: params.discard(name)
        else: params.add(name)
        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, value: Tensor | None) -> None:
        params = self.__dict__.get("_param_names")
        if params is not None: params.discard(name)
        self.__dict__.setdefault("_buffers_set", set()).add(name)
        object.__setattr__(self, name, value)

    def _iter_children(self) -> Iterator[tuple[str, Module]]:
        for name, value in getattr(self, "__dict__", {}).items():
            if not name.startswith("_") and isinstance(value, Module):
                yield (name, value)

    def train(self, mode: bool = True) -> Module:
        self._training = bool(mode)
        for _, child in self._iter_children():
            child.train(mode)
        return self

    def eval(self) -> Module: return self.train(False)

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        buf_names, pruned = self._buffer_names(), getattr(self, "_pruned_attrs", ())
        param_names = self._registered_param_names()
        params: list[tuple[str, Tensor]] = []
        for name, value in getattr(self, "__dict__", {}).items():
            if name.startswith("_") or name in buf_names or name in pruned:
                continue
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(value, Tensor) and (name in param_names or value.requires_grad):
                params.append((full, value))
            elif isinstance(value, Module):
                params.extend(value.named_parameters(prefix=full))
        return params

    def parameters(self) -> list[Tensor]: return [p for _, p in self.named_parameters()]

    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        buf_names = self._buffer_names()
        bufs: list[tuple[str, Tensor]] = []
        for name, value in getattr(self, "__dict__", {}).items():
            if name.startswith("_"):
                continue
            full = f"{prefix}.{name}" if prefix else name
            if name in buf_names and isinstance(value, Tensor):
                bufs.append((full, value))
            elif isinstance(value, Module):
                bufs.extend(value.named_buffers(prefix=full))
        return bufs

    def buffers(self) -> list[Tensor]: return [b for _, b in self.named_buffers()]

    def state_dict(self) -> dict[str, Tensor]:
        state: dict[str, Tensor] = {name: param for name, param in self.named_parameters()}
        for name, buf in self.named_buffers():
            state[name] = buf
        return state

    def _materialize_lazy_tree(self, state: Mapping[str, Tensor], prefix: str = "") -> None:
        if prefix == "" and hasattr(self, "_materialize_from_state") and getattr(self, "_inner", None) is None:
            self._materialize_from_state(state, "")
        for name, child in self._iter_children():
            if isinstance(child, Module):
                full = f"{prefix}{name}."
                if hasattr(child, "_materialize_from_state") and getattr(child, "_inner", None) is None:
                    child._materialize_from_state(state, full)
                child._materialize_lazy_tree(state, full)

    def load_state_dict(self, state: Mapping[str, Tensor], strict: bool = True) -> dict[str, list[str]]:
        self._materialize_lazy_tree(state)
        current = self.state_dict()
        missing = [k for k in current if k not in state]
        unexpected = [k for k in state if k not in current]
        if strict and (missing or unexpected):
            raise _ffi.FireError(f"load_state_dict(strict=True) failed: missing={missing}, unexpected={unexpected}", code="INVALID_ARGUMENT")
        for key, dst in current.items():
            if key in state:
                src = state[key]
                if dst.shape != src.shape:
                    raise _ffi.FireError(f"load_state_dict shape mismatch for '{key}': expected {dst.shape}, got {src.shape}", code="SHAPE_MISMATCH")
                if src.device == "meta" and dst.device != "meta":
                    raise _ffi.FireError(f"load_state_dict cannot copy Meta tensor '{key}' into {dst.device} parameter", code="INVALID_ARGUMENT")
        with memory.no_grad():
            for key, dst in current.items():
                if key in state:
                    dst.copy_(state[key])
        return {"missing_keys": missing, "unexpected_keys": unexpected}

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()

    def to(self, device_or_dtype: str | None = None, *, device: str | None = None, dtype: str | None = None) -> Module:
        buf_names, pruned = self._buffer_names(), getattr(self, "_pruned_attrs", ())
        with memory.no_grad():
            for name, value in list(getattr(self, "__dict__", {}).items()):
                if not name.startswith("_") and name not in pruned and isinstance(value, Tensor):
                    req = value.requires_grad and name not in buf_names
                    moved = value.detach().to(device_or_dtype, device=device, dtype=dtype)
                    setattr(self, name, moved.requires_grad_(True) if req else moved)
            for _, child in self._iter_children():
                child.to(device_or_dtype, device=device, dtype=dtype)
        for name in pruned:
            orig, mask = getattr(self, f"{name}_orig", None), getattr(self, f"{name}_mask", None)
            if isinstance(orig, Tensor) and isinstance(mask, Tensor):
                object.__setattr__(self, name, orig * mask.detach())
        return self


class _IndexedContainer(Module):
    """Shared base for `Sequential` and `ModuleList`."""

    def __init__(self, modules: Iterable[Module] = ()) -> None:
        self._modules_list: list[Module] = list(modules)

    def _iter_children(self) -> Iterator[tuple[str, Module]]:
        for idx, mod in enumerate(self._modules_list):
            yield (str(idx), mod)

    def append(self, module: Module) -> Any:
        self._modules_list.append(module)
        return self

    def __len__(self) -> int: return len(self._modules_list)
    def __getitem__(self, idx: int) -> Module: return self._modules_list[idx]
    def __iter__(self) -> Iterator[Module]: return iter(self._modules_list)

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        out: list[tuple[str, Tensor]] = []
        for idx, mod in enumerate(self._modules_list):
            out.extend(mod.named_parameters(prefix=f"{prefix}.{idx}" if prefix else str(idx)))
        return out

    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        out: list[tuple[str, Tensor]] = []
        for idx, mod in enumerate(self._modules_list):
            out.extend(mod.named_buffers(prefix=f"{prefix}.{idx}" if prefix else str(idx)))
        return out


class Sequential(_IndexedContainer):
    """Ordered container chaining modules sequentially: `out = m_n(...m_1(x))`."""

    def __init__(self, *modules: Module) -> None:
        super().__init__(modules)

    def forward(self, x: Tensor) -> Tensor:
        cur = x
        for mod in self._modules_list:
            cur = mod(cur)
        return cur


class ModuleList(_IndexedContainer):
    """Indexed list container registering child modules for parameter and lifecycle discovery."""

    def extend(self, modules: Iterable[Module]) -> ModuleList:
        self._modules_list.extend(modules)
        return self


class ModuleDict(Module):
    """Named mapping container registering child modules for parameter and lifecycle discovery."""

    def __init__(self, modules: Mapping[str, Module] | None = None) -> None:
        self._modules_map: dict[str, Module] = dict(modules) if modules is not None else {}

    def _iter_children(self) -> Iterator[tuple[str, Module]]:
        return iter(self._modules_map.items())

    def __len__(self) -> int: return len(self._modules_map)
    def __getitem__(self, key: str) -> Module: return self._modules_map[key]
    def __setitem__(self, key: str, mod: Module) -> None: self._modules_map[key] = mod
    def __iter__(self) -> Iterator[str]: return iter(self._modules_map)
    def keys(self) -> Any: return self._modules_map.keys()
    def values(self) -> Any: return self._modules_map.values()
    def items(self) -> Any: return self._modules_map.items()

    def named_parameters(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        out: list[tuple[str, Tensor]] = []
        for key, mod in self._modules_map.items():
            p = f"{prefix}.{key}" if prefix else key
            out.extend(mod.named_parameters(prefix=p))
        return out

    def named_buffers(self, prefix: str = "") -> list[tuple[str, Tensor]]:
        out: list[tuple[str, Tensor]] = []
        for key, mod in self._modules_map.items():
            p = f"{prefix}.{key}" if prefix else key
            out.extend(mod.named_buffers(prefix=p))
        return out


class Linear(Module):
    """Affine transformation `y = x @ weight.T + bias`."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True, *, seed: int = 0, device: str = "cpu") -> None:
        scale = 1.0 / math.sqrt(max(1, in_features))
        w = randn([out_features, in_features], seed=seed, device=device) * tensor([scale], device=device)
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_features], device=device, requires_grad=True) if bias else None

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor | None = None) -> Linear:
        obj = cls.__new__(cls)
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        shape = x.shape
        if len(shape) < 2:
            raise _ffi.FireError(f"Linear expects input rank >= 2, got shape {shape}", code="SHAPE_MISMATCH")
        out = x @ self.weight.transpose(0, 1)
        if self.bias is None: return out
        b = self.bias.to(dtype=out.dtype) if (_ffi.get_lib().fire_autocast_is_enabled() == 1 and self.bias.dtype == "f32" and out.dtype in ("bf16", "f16")) else self.bias
        return out + b


class Int8Linear(Module):
    """Weight-only per-channel symmetric INT8 quantized linear layer (~4x weight memory reduction)."""

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None: self._handle = _ffi.check_handle(handle)
    @classmethod
    def from_linear(cls, linear: Linear) -> Int8Linear: return cls.quantize(linear.weight, linear.bias)
    @classmethod
    def quantize(cls, weight: Tensor, bias: Tensor | None = None) -> Int8Linear:
        return cls(_ffi.get_lib().fire_int8_linear_quantize(weight.handle, 0 if bias is None else bias.handle))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try: _ffi.get_lib().fire_int8_linear_free(h)
            except Exception: pass

    @property
    def weight_bytes(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_int8_linear_weight_bytes(self._handle))

    def forward(self, x: Tensor) -> Tensor:
        return Tensor._from_handle(_ffi.get_lib().fire_int8_linear_forward(self._handle, x.handle))


class RMSNorm(Module):
    """Root Mean Square Layer Normalization with optional affine scale weight."""

    def __init__(self, dim: int | None = None, eps: float = 1e-5, *, elementwise_affine: bool = True, device: str = "cpu") -> None:
        self.eps = float(eps)
        self.weight: Tensor | None = ones([dim], device=device, requires_grad=True) if (elementwise_affine and dim is not None) else None

    @classmethod
    def from_weight(cls, weight: Tensor | None, eps: float = 1e-5) -> RMSNorm:
        obj = cls.__new__(cls)
        obj.register_parameter("weight", weight)
        obj.eps = float(eps)
        return obj

    def forward(self, x: Tensor) -> Tensor: return ops.rms_norm(x, self.weight, eps=self.eps)


class LayerNorm(Module):
    """Standard Layer Normalization over the trailing feature dimension."""

    def __init__(self, dim: int, eps: float = 1e-5, *, device: str = "cpu") -> None:
        self.weight = ones([dim], device=device, requires_grad=True)
        self.bias = zeros([dim], device=device, requires_grad=True)
        self.eps = float(eps)

    @classmethod
    def from_tensors(cls, weight: Tensor, bias: Tensor, eps: float = 1e-5) -> LayerNorm:
        obj = cls.__new__(cls)
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        obj.eps = float(eps)
        return obj

    def forward(self, x: Tensor) -> Tensor: return ops.layer_norm(x, self.weight, self.bias, eps=self.eps)


class Embedding(Module):
    """Token embedding lookup table backed by compact `I32`/`I64` indexing with optional `max_norm` clamping."""

    @staticmethod
    def _check_norm(max_norm: float | None, norm_type: float) -> tuple[float | None, float]:
        mn, nt = (None if max_norm is None else float(max_norm)), float(norm_type)
        if mn is not None and (math.isnan(mn) or mn < 0.0): raise _ffi.FireError(f"Embedding max_norm must be >= 0 and non-NaN, got {max_norm}", code="INVALID_ARGUMENT")
        if math.isnan(nt) or nt <= 0.0: raise _ffi.FireError(f"Embedding norm_type must be > 0 and non-NaN, got {norm_type}", code="INVALID_ARGUMENT")
        return mn, nt

    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int | None = None, max_norm: float | None = None, norm_type: float = 2.0, *, seed: int = 0, device: str = "cpu") -> None:
        self.max_norm, self.norm_type = self._check_norm(max_norm, norm_type)
        self.padding_idx = padding_idx
        self.weight = randn([num_embeddings, embedding_dim], seed=seed, device=device, requires_grad=True)
        if padding_idx is not None:
            pidx = padding_idx + num_embeddings if padding_idx < 0 else padding_idx
            if pidx < 0 or pidx >= num_embeddings: raise _ffi.FireError(f"padding_idx {padding_idx} out of range", code="OUT_OF_BOUNDS")
            with memory.no_grad(): self.weight.index_copy_(0, tensor([pidx], dtype="i64", device=device), zeros([1, embedding_dim], device=device))

    @classmethod
    def from_weight(cls, weight: Tensor, *, max_norm: float | None = None, norm_type: float = 2.0, padding_idx: int | None = None) -> Embedding:
        mn, nt = cls._check_norm(max_norm, norm_type)
        obj = cls.__new__(cls)
        obj.register_parameter("weight", weight)
        obj.padding_idx, obj.max_norm, obj.norm_type = padding_idx, mn, nt
        return obj

    def forward(self, indices: Tensor) -> Tensor:
        if self.max_norm is not None: _renorm_embedding_rows(self.weight, indices, self.max_norm, self.norm_type)
        return ops.embedding(self.weight, indices)


class Dropout(Module):
    """Inverted dropout matching `torch.nn.Dropout`."""

    def __init__(self, p: float = 0.5, *, seed: int = 0) -> None:
        if not math.isfinite(p) or p < 0.0 or p > 1.0:
            raise ValueError(f"Dropout probability must be finite and in [0, 1], got {p}")
        self.p = float(p)
        self._gen = Generator(seed)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        if self.p == 1.0:
            return x * 0.0
        with memory.no_grad():
            keep = rand(x.shape, device=x.device, generator=self._gen) >= self.p
            mask = keep.to(dtype=x.dtype) * (1.0 / (1.0 - self.p))
        return x * mask


class MLP(Module):
    """Feed-forward MLP supporting `swiglu`, `geglu`, `relu_squared`, and `gelu`."""

    def __init__(self, in_dim: int, hidden_dim: int, *, activation: str = "swiglu", bias: bool = False, seed: int = 0, device: str = "cpu") -> None:
        act = activation.strip().lower()
        if act not in ("swiglu", "geglu", "relu_squared", "gelu"):
            raise _ffi.FireError(f"Unknown MLP activation '{activation}'", code="INVALID_ARGUMENT")
        self.activation = act
        self.gate_proj: Linear | None = Linear(in_dim, hidden_dim, bias=bias, seed=seed, device=device) if act in ("swiglu", "geglu") else None
        self.up_proj = Linear(in_dim, hidden_dim, bias=bias, seed=seed + 1, device=device)
        self.down_proj = Linear(hidden_dim, in_dim, bias=bias, seed=seed + 2, device=device)

    @classmethod
    def from_swiglu_weights(cls, w_gate: Tensor, w_up: Tensor, w_down: Tensor) -> MLP:
        obj = cls.__new__(cls)
        obj.activation = "swiglu"
        obj.gate_proj = Linear.from_tensors(w_gate, None)
        obj.up_proj = Linear.from_tensors(w_up, None)
        obj.down_proj = Linear.from_tensors(w_down, None)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        if self.activation == "swiglu":
            assert self.gate_proj is not None
            h = ops.silu(self.gate_proj(x)) * self.up_proj(x)
        elif self.activation == "geglu":
            assert self.gate_proj is not None
            h = ops.gelu(self.gate_proj(x)) * self.up_proj(x)
        elif self.activation == "relu_squared":
            r = ops.relu(self.up_proj(x))
            h = r * r
        else:
            h = ops.gelu(self.up_proj(x))
        return self.down_proj(h)


from .nn_layers import BatchNorm2d, CausalSelfAttention, Conv1d, Conv2d, GPT, GPTConfig, GroupNorm, KVCache, RotaryEmbedding, TransformerBlock  # noqa: E402
from . import nn_init as init  # noqa: E402
from .nn_utils_ext import Buffer, LazyConvTranspose1d, LazyConvTranspose2d, LazyConvTranspose3d, LazyInstanceNorm1d, LazyInstanceNorm2d, LazyInstanceNorm3d, Parameter, _install_nn_surface, nn_utils as utils  # noqa: E402
from .nn_longtail import ASMoutput, AdaptiveLogSoftmaxWithLoss, AdaptiveMaxPool1d, AdaptiveMaxPool2d, AdaptiveMaxPool3d, BufferDict, FeatureAlphaDropout, Hardshrink, LinearCrossEntropyLoss, MaxPool1d, MaxPool2d, MaxPool3d, _renorm_embedding_rows  # noqa: E402
_install_nn_surface(Module)

def __getattr__(name: str) -> Any:
    if name in ("Float8Linear", "Float8LinearConfig", "convert_to_float8_training"):
        from . import fp8
        return getattr(fp8, name)
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = [
    "RemovableHandle", "Module", "Sequential", "ModuleList", "ModuleDict", "BufferDict",
    "Linear", "Int8Linear", "Float8Linear", "Float8LinearConfig", "convert_to_float8_training",
    "RMSNorm", "LayerNorm", "Embedding", "Dropout", "FeatureAlphaDropout", "MLP",
    "Hardshrink", "LinearCrossEntropyLoss", "ASMoutput", "AdaptiveLogSoftmaxWithLoss",
    "MaxPool1d", "MaxPool2d", "MaxPool3d", "AdaptiveMaxPool1d", "AdaptiveMaxPool2d", "AdaptiveMaxPool3d",
    "Conv1d", "Conv2d", "BatchNorm2d", "GroupNorm", "RotaryEmbedding", "KVCache", "CausalSelfAttention",
    "TransformerBlock", "GPTConfig", "GPT", "Parameter", "Buffer", "init", "utils",
    "LazyConvTranspose1d", "LazyConvTranspose2d", "LazyConvTranspose3d", "LazyInstanceNorm1d", "LazyInstanceNorm2d", "LazyInstanceNorm3d",
]
