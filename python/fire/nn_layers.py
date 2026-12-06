"""Convolution, normalization, RoPE, KV cache, attention, and GPT layers for `fire.nn`."""

from __future__ import annotations

from ctypes import byref, c_uint64
from dataclasses import dataclass
import math
from typing import Sequence

from . import _ffi, memory, ops
from .nn import Embedding, Linear, MLP, Module, ModuleList, RMSNorm
from .tensor import Tensor, ones, randn, zeros


def _pair(v: int | Sequence[int]) -> tuple[int, int]:
    return (int(v), int(v)) if isinstance(v, int) else (int(v[0]), int(v[1]))


class Conv1d(Module):
    """1D convolution layer matching `torch.nn.Conv1d`."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1,
        padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = True, *, seed: int = 0, device: str = "cpu",
    ) -> None:
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise _ffi.FireError("in_channels and out_channels must be divisible by groups", code="INVALID_ARGUMENT")
        scale = 1.0 / math.sqrt(max(1, (in_channels // groups) * kernel_size))
        w = randn([out_channels, in_channels // groups, kernel_size], seed=seed, device=device) * scale
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_channels], device=device, requires_grad=True) if bias else None
        self.stride, self.padding, self.dilation, self.groups = int(stride), int(padding), int(dilation), int(groups)

    @classmethod
    def from_tensors(
        cls, weight: Tensor, bias: Tensor | None = None, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1,
    ) -> Conv1d:
        obj = cls.__new__(cls)
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        obj.stride, obj.padding, obj.dilation, obj.groups = int(stride), int(padding), int(dilation), int(groups)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        return ops.conv1d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class Conv2d(Module):
    """2D convolution layer matching `torch.nn.Conv2d`."""

    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int | Sequence[int],
        stride: int | Sequence[int] = 1, padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1,
        groups: int = 1, bias: bool = True, *, seed: int = 0, device: str = "cpu",
    ) -> None:
        kh, kw = _pair(kernel_size)
        if in_channels % groups != 0 or out_channels % groups != 0:
            raise _ffi.FireError("in_channels and out_channels must be divisible by groups", code="INVALID_ARGUMENT")
        scale = 1.0 / math.sqrt(max(1, (in_channels // groups) * kh * kw))
        w = randn([out_channels, in_channels // groups, kh, kw], seed=seed, device=device) * scale
        self.weight = w.detach().requires_grad_(True)
        self.bias: Tensor | None = zeros([out_channels], device=device, requires_grad=True) if bias else None
        self.stride, self.padding, self.dilation, self.groups = _pair(stride), _pair(padding), _pair(dilation), int(groups)

    @classmethod
    def from_tensors(
        cls, weight: Tensor, bias: Tensor | None = None, stride: int | Sequence[int] = 1,
        padding: int | Sequence[int] = 0, dilation: int | Sequence[int] = 1, groups: int = 1,
    ) -> Conv2d:
        obj = cls.__new__(cls)
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        obj.stride, obj.padding, obj.dilation, obj.groups = _pair(stride), _pair(padding), _pair(dilation), int(groups)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        return ops.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class BatchNorm2d(Module):
    """2D Batch Normalization with running mean/variance buffers matching `torch.nn.BatchNorm2d`."""

    def __init__(
        self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, affine: bool = True,
        track_running_stats: bool = True, *, device: str = "cpu",
    ) -> None:
        self.num_features, self.eps, self.momentum = int(num_features), float(eps), float(momentum)
        self.affine, self.track_running_stats = bool(affine), bool(track_running_stats)
        self.weight: Tensor | None = ones([num_features], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([num_features], device=device, requires_grad=True) if affine else None
        self.register_buffer("running_mean", zeros([num_features], device=device) if track_running_stats else None)
        self.register_buffer("running_var", ones([num_features], device=device) if track_running_stats else None)

    @classmethod
    def from_parts(
        cls, weight: Tensor | None, bias: Tensor | None, running_mean: Tensor, running_var: Tensor,
        momentum: float = 0.1, eps: float = 1e-5,
    ) -> BatchNorm2d:
        obj = cls.__new__(cls)
        obj.num_features = running_mean.shape[0]
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        obj.momentum, obj.eps = float(momentum), float(eps)
        obj.register_buffer("running_mean", running_mean)
        obj.register_buffer("running_var", running_var)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        training = self.training or (self.running_mean is None) or (self.running_var is None)
        return ops.batch_norm2d(x, self.running_mean, self.running_var, self.weight, self.bias, training, self.momentum, self.eps)


class GroupNorm(Module):
    """Group Normalization matching `torch.nn.GroupNorm`."""

    def __init__(
        self, num_groups: int, num_channels: int, eps: float = 1e-5, affine: bool = True, *, device: str = "cpu",
    ) -> None:
        if num_groups < 1 or num_channels % num_groups != 0:
            raise _ffi.FireError("num_channels must be divisible by num_groups", code="INVALID_ARGUMENT")
        self.num_groups, self.num_channels, self.eps = int(num_groups), int(num_channels), float(eps)
        self.weight: Tensor | None = ones([num_channels], device=device, requires_grad=True) if affine else None
        self.bias: Tensor | None = zeros([num_channels], device=device, requires_grad=True) if affine else None

    @classmethod
    def from_parts(cls, num_groups: int, weight: Tensor | None, bias: Tensor | None, eps: float = 1e-5) -> GroupNorm:
        obj = cls.__new__(cls)
        obj.num_groups = int(num_groups)
        obj.num_channels = weight.shape[0] if weight is not None else 0
        obj.register_parameter("weight", weight)
        obj.register_parameter("bias", bias)
        obj.eps = float(eps)
        return obj

    def forward(self, x: Tensor) -> Tensor:
        return ops.group_norm(x, self.num_groups, self.weight, self.bias, self.eps)


class RotaryEmbedding(Module):
    """Half-split Rotary Positional Embedding (RoPE) for `[B, H, T, D]` tensors."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        if head_dim <= 0 or head_dim % 2 != 0:
            raise _ffi.FireError(f"RotaryEmbedding requires positive even head_dim, got {head_dim}", code="INVALID_ARGUMENT")
        self.head_dim = int(head_dim)
        self.max_seq_len = int(max_seq_len)
        self.theta = float(theta)

    def forward(self, x: Tensor, offset: int = 0) -> Tensor:
        return ops.apply_rope(x, theta=self.theta, offset=offset)


class KVCache:
    """Preallocated multi-layer autoregressive KV cache backed by Fire's native Rust implementation."""

    __slots__ = ("_handle",)

    def __init__(
        self,
        n_layers: int,
        batch_size: int,
        n_kv_head: int,
        max_seq_len: int,
        head_dim: int,
        *,
        dtype: str = "f32",
        device: str = "cpu",
    ) -> None:
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_kv_cache_new(
                int(n_layers), int(batch_size), int(n_kv_head), int(max_seq_len), int(head_dim),
                _ffi.parse_dtype(dtype), _ffi.parse_device(device),
            )
        )

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_kv_cache_free(h)
            except Exception:
                pass

    def update(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        v_h = c_uint64(0)
        k_h = _ffi.check_handle(
            _ffi.get_lib().fire_kv_cache_update(self._handle, int(layer_idx), k.handle, v.handle, byref(v_h))
        )
        return (Tensor(k_h), Tensor(int(v_h.value)))

    def advance(self, delta: int) -> None:
        _ffi.check_status(_ffi.get_lib().fire_kv_cache_advance(self._handle, int(delta)))

    def update_and_advance(self, layer_idx: int, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        out = self.update(layer_idx, k, v)
        self.advance(k.shape[2])
        return out

    @property
    def seq_len(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_kv_cache_seq_len(self._handle))

    def reset(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_kv_cache_reset(self._handle))


class CausalSelfAttention(Module):
    """Multi-head / Grouped-Query causal self-attention with RoPE, optional QK-Norm, sliding window, and KVCache."""

    def __init__(
        self,
        dim: int,
        n_head: int,
        n_kv_head: int | None = None,
        *,
        theta: float = 10000.0,
        qk_norm: bool = True,
        window_size: int | None = None,
        eps: float = 1e-5,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        n_kv = n_head if n_kv_head is None else int(n_kv_head)
        if dim % n_head != 0 or n_head % n_kv != 0:
            raise _ffi.FireError("Invalid dim/n_head/n_kv_head for CausalSelfAttention", code="INVALID_ARGUMENT")
        self.dim, self.n_head, self.n_kv_head = int(dim), int(n_head), n_kv
        self.head_dim = self.dim // self.n_head
        self.theta, self.qk_norm, self.window_size, self.eps = float(theta), bool(qk_norm), window_size, float(eps)
        self.q_proj = Linear(dim, dim, bias=False, seed=seed, device=device)
        self.k_proj = Linear(dim, n_kv * self.head_dim, bias=False, seed=seed + 1, device=device)
        self.v_proj = Linear(dim, n_kv * self.head_dim, bias=False, seed=seed + 2, device=device)
        self.o_proj = Linear(dim, dim, bias=False, seed=seed + 3, device=device)

    @classmethod
    def from_weights(
        cls,
        wq: Tensor,
        wk: Tensor,
        wv: Tensor,
        wo: Tensor,
        n_head: int,
        n_kv_head: int | None = None,
        *,
        theta: float = 10000.0,
        qk_norm: bool = True,
        window_size: int | None = None,
        eps: float = 1e-5,
    ) -> CausalSelfAttention:
        dim = wq.shape[1]
        n_kv = n_head if n_kv_head is None else int(n_kv_head)
        obj = cls.__new__(cls)
        obj.dim, obj.n_head, obj.n_kv_head, obj.head_dim = dim, int(n_head), n_kv, dim // int(n_head)
        obj.theta, obj.qk_norm, obj.window_size, obj.eps = float(theta), bool(qk_norm), window_size, float(eps)
        obj.q_proj = Linear.from_tensors(wq, None)
        obj.k_proj = Linear.from_tensors(wk, None)
        obj.v_proj = Linear.from_tensors(wv, None)
        obj.o_proj = Linear.from_tensors(wo, None)
        return obj

    def forward(
        self, x: Tensor, kv_cache: KVCache | None = None, layer_idx: int = 0, offset: int | None = None,
    ) -> Tensor:
        bsz, seq, _ = x.shape
        cache_pos = kv_cache.seq_len if kv_cache is not None else 0
        pos = cache_pos if offset is None else int(offset)
        q = self.q_proj(x).reshape(bsz, seq, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(bsz, seq, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(bsz, seq, self.n_kv_head, self.head_dim).transpose(1, 2)
        q = ops.apply_rope(q, theta=self.theta, offset=pos)
        k = ops.apply_rope(k, theta=self.theta, offset=pos)
        if self.qk_norm:
            q = ops.rms_norm(q, None, eps=self.eps)
            k = ops.rms_norm(k, None, eps=self.eps)
        enable_gqa = self.n_kv_head != self.n_head
        if kv_cache is not None:
            k_ctx, v_ctx = kv_cache.update(layer_idx, k, v)
            t_k = k_ctx.shape[2]
            if seq == 1 and t_k > 1:
                if self.window_size is not None and t_k > self.window_size:
                    start = t_k - self.window_size
                    k_win = k_ctx.narrow(2, start, self.window_size)
                    v_win = v_ctx.narrow(2, start, self.window_size)
                else:
                    k_win, v_win = k_ctx, v_ctx
                attn = ops.sdpa(q, k_win, v_win, is_causal=False, enable_gqa=enable_gqa, window_size=None)
            elif seq == 0 or cache_pos == 0:
                attn = ops.sdpa(q, k_ctx, v_ctx, is_causal=True, enable_gqa=enable_gqa, window_size=self.window_size)
            else:
                step_outs: list[Tensor] = []
                for qi in range(seq):
                    end = cache_pos + qi + 1
                    start = max(0, end - self.window_size) if self.window_size is not None else 0
                    q_i = q.narrow(2, qi, 1)
                    k_i = k_ctx.narrow(2, start, end - start)
                    v_i = v_ctx.narrow(2, start, end - start)
                    step_outs.append(ops.sdpa(q_i, k_i, v_i, is_causal=False, enable_gqa=enable_gqa, window_size=None))
                attn = ops.cat(step_outs, dim=2)
        else:
            attn = ops.sdpa(q, k, v, is_causal=True, enable_gqa=enable_gqa, window_size=self.window_size)
        merged = attn.transpose(1, 2).contiguous().reshape(bsz, seq, self.dim)
        return self.o_proj(merged)


class TransformerBlock(Module):
    """Pre-norm RMSNorm + CausalSelfAttention + SwiGLU MLP residual block."""

    def __init__(
        self,
        dim: int,
        n_head: int,
        n_kv_head: int | None = None,
        mlp_hidden_dim: int | None = None,
        *,
        theta: float = 10000.0,
        qk_norm: bool = True,
        window_size: int | None = None,
        eps: float = 1e-5,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        hidden = (dim * 4) if mlp_hidden_dim is None else int(mlp_hidden_dim)
        self.norm1 = RMSNorm(dim=None, eps=eps, elementwise_affine=False)
        self.attn = CausalSelfAttention(
            dim, n_head, n_kv_head, theta=theta, qk_norm=qk_norm, window_size=window_size, eps=eps, seed=seed, device=device
        )
        self.norm2 = RMSNorm(dim=None, eps=eps, elementwise_affine=False)
        self.mlp = MLP(dim, hidden, activation="swiglu", bias=False, seed=seed + 10, device=device)

    def forward(self, x: Tensor, kv_cache: KVCache | None = None, layer_idx: int = 0) -> Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache, layer_idx=layer_idx)
        return x + self.mlp(self.norm2(x))


@dataclass
class GPTConfig:
    vocab_size: int
    n_layer: int
    n_head: int
    n_kv_head: int
    n_embd: int
    mlp_hidden_dim: int | None = None
    theta: float = 10000.0
    eps: float = 1e-5
    qk_norm: bool = True
    window_size: int | None = None


class GPT(Module):
    """Autoregressive GPT language model with RoPE, GQA, QK-Norm, SwiGLU, and KV-cached generation."""

    def __init__(self, config: GPTConfig, *, seed: int = 0, device: str = "cpu") -> None:
        self.config = config
        self.wte = Embedding(config.vocab_size, config.n_embd, seed=seed, device=device)
        self.blocks = ModuleList([
            TransformerBlock(
                config.n_embd, config.n_head, config.n_kv_head, config.mlp_hidden_dim,
                theta=config.theta, qk_norm=config.qk_norm, window_size=config.window_size,
                eps=config.eps, seed=seed + 100 * (i + 1), device=device,
            )
            for i in range(config.n_layer)
        ])
        self.final_norm = RMSNorm(dim=None, eps=config.eps, elementwise_affine=False)
        self.lm_head = Linear(config.n_embd, config.vocab_size, bias=False, seed=seed + 999, device=device)

    def forward(self, tokens: Tensor, kv_cache: KVCache | None = None) -> Tensor:
        x = self.wte(tokens)
        for idx, block in enumerate(self.blocks):
            x = block(x, kv_cache=kv_cache, layer_idx=idx)
        if kv_cache is not None:
            kv_cache.advance(tokens.shape[1])
        return self.lm_head(self.final_norm(x))

    def generate(self, prompt_tokens: Tensor, max_new_tokens: int) -> Tensor:
        """Greedy autoregressive generation using a preallocated native `KVCache`."""
        if max_new_tokens <= 0:
            return prompt_tokens
        if prompt_tokens.ndim != 2:
            raise _ffi.FireError(f"GPT.generate expects 2D prompt_tokens [B, T], got shape {prompt_tokens.shape}", code="SHAPE_MISMATCH")
        bsz, seq = prompt_tokens.shape
        if seq < 1:
            raise ValueError("GPT.generate requires prompt sequence length >= 1 when max_new_tokens > 0")
        head_dim = self.config.n_embd // self.config.n_head
        cache = KVCache(
            self.config.n_layer, bsz, self.config.n_kv_head, seq + max_new_tokens, head_dim,
            dtype=self.wte.weight.dtype, device=prompt_tokens.device,
        )
        prompt_dt = prompt_tokens.dtype
        generated: list[Tensor] = [prompt_tokens]
        with memory.no_grad():
            logits = self.forward(prompt_tokens, kv_cache=cache)
            next_tok = logits.select(1, seq - 1).argmax(dim=-1, keepdim=True)
            if next_tok.dtype != prompt_dt:
                next_tok = next_tok.to(dtype=prompt_dt)
            generated.append(next_tok)
            for _ in range(max_new_tokens - 1):
                logits = self.forward(next_tok, kv_cache=cache)
                next_tok = logits.select(1, 0).argmax(dim=-1, keepdim=True)
                if next_tok.dtype != prompt_dt:
                    next_tok = next_tok.to(dtype=prompt_dt)
                generated.append(next_tok)
        return ops.cat(generated, dim=1)
