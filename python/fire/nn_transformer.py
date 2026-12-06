"""Standard PyTorch-compatible Transformer modules built on differentiable Fire Tensor ops."""

from __future__ import annotations

import math
from typing import Callable, Sequence

from . import _ffi, memory, ops
from .nn import Dropout, LayerNorm, Linear, Module, ModuleList
from .tensor import Generator, Tensor, tensor, zeros


def _xavier_uniform(shape: Sequence[int], seed: int, device: str) -> Tensor:
    fan_in = shape[1] if len(shape) >= 2 else shape[0]
    bound = math.sqrt(6.0 / max(1, fan_in + shape[0]))
    t = zeros(shape, device=device)
    if device != "meta":
        t.uniform_(-bound, bound, generator=Generator(seed))
    return t.detach().requires_grad_(True)


def _affine(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    out = x @ weight.transpose(0, 1)
    return out if bias is None else (out + bias)


def _resolve_activation(act: str | Callable[[Tensor], Tensor]) -> Callable[[Tensor], Tensor]:
    if callable(act):
        return act
    key = act.strip().lower()
    if key == "relu":
        return ops.relu
    if key == "gelu":
        return ops.gelu
    raise _ffi.FireError(f"Unsupported Transformer activation '{act}'", code="INVALID_ARGUMENT")


def _apply_mask(scores: Tensor, mask: Tensor) -> Tensor:
    if mask.dtype == "bool":
        return scores.masked_fill(mask, float("-inf"))
    return scores + (mask if mask.dtype == scores.dtype else mask.to(dtype=scores.dtype))


def _clone_module_weights(src: Module, dst: Module) -> Module:
    with memory.no_grad():
        dst.load_state_dict({k: v.detach().clone() for k, v in src.state_dict().items()})
    return dst


class MultiheadAttention(Module):
    """Multi-head attention matching `torch.nn.MultiheadAttention` parameter names and semantics."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        batch_first: bool = False,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        e, h = int(embed_dim), int(num_heads)
        if e <= 0 or h <= 0 or e % h != 0:
            raise _ffi.FireError(
                f"MultiheadAttention requires embed_dim ({e}) > 0 divisible by num_heads ({h}) > 0",
                code="INVALID_ARGUMENT",
            )
        self.embed_dim, self.num_heads, self.head_dim, self.batch_first = e, h, e // h, bool(batch_first)
        self.in_proj_weight = _xavier_uniform([3 * e, e], seed, device)
        self.in_proj_bias: Tensor | None = zeros([3 * e], device=device, requires_grad=True) if bias else None
        out_w = _xavier_uniform([e, e], seed + 1, device)
        out_b = zeros([e], device=device, requires_grad=True) if bias else None
        self.out_proj = Linear.from_tensors(out_w, out_b)
        self.attn_dropout = Dropout(dropout, seed=seed + 77)

    @classmethod
    def from_parts(
        cls,
        in_proj_weight: Tensor,
        in_proj_bias: Tensor | None,
        out_proj: Linear,
        num_heads: int,
        dropout: float = 0.0,
        batch_first: bool = False,
        seed: int = 0,
    ) -> MultiheadAttention:
        e, h = out_proj.weight.shape[1], int(num_heads)
        if h <= 0 or e <= 0 or e % h != 0:
            raise _ffi.FireError("Invalid embed_dim / num_heads", code="INVALID_ARGUMENT")
        obj = cls.__new__(cls)
        obj.embed_dim, obj.num_heads, obj.head_dim, obj.batch_first = e, h, e // h, bool(batch_first)
        obj.register_parameter("in_proj_weight", in_proj_weight)
        obj.register_parameter("in_proj_bias", in_proj_bias)
        obj.out_proj = out_proj
        obj.attn_dropout = Dropout(dropout, seed=seed)
        return obj

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = True,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ) -> tuple[Tensor, Tensor | None]:
        k = query if key is None else key
        v = query if value is None else value
        if query.ndim == 2 and k.ndim == 2 and v.ndim == 2:
            unbatched = True
            q_ble, k_ble, v_ble = query.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        elif query.ndim == 3 and k.ndim == 3 and v.ndim == 3:
            unbatched = False
            if self.batch_first:
                q_ble, k_ble, v_ble = query, k, v
            else:
                q_ble, k_ble, v_ble = (
                    query.transpose(0, 1).contiguous(),
                    k.transpose(0, 1).contiguous(),
                    v.transpose(0, 1).contiguous(),
                )
        else:
            raise _ffi.FireError("MultiheadAttention expects all 2D or all 3D (q, k, v)", code="SHAPE_MISMATCH")

        b, l_len, e = q_ble.shape
        bk, s_len, ek = k_ble.shape
        bv, sv, ev = v_ble.shape
        if b != bk or b != bv or s_len != sv or e != self.embed_dim or ek != e or ev != e:
            raise _ffi.FireError("MultiheadAttention incompatible (q, k, v) shapes", code="SHAPE_MISMATCH")

        h, d = self.num_heads, self.head_dim
        w_q, w_k, w_v = (
            self.in_proj_weight.narrow(0, 0, e),
            self.in_proj_weight.narrow(0, e, e),
            self.in_proj_weight.narrow(0, 2 * e, e),
        )
        b_q = self.in_proj_bias.narrow(0, 0, e) if self.in_proj_bias is not None else None
        b_k = self.in_proj_bias.narrow(0, e, e) if self.in_proj_bias is not None else None
        b_v = self.in_proj_bias.narrow(0, 2 * e, e) if self.in_proj_bias is not None else None

        q_p = _affine(q_ble, w_q, b_q).reshape(b, l_len, h, d).transpose(1, 2)
        k_p = _affine(k_ble, w_k, b_k).reshape(b, s_len, h, d).transpose(1, 2)
        v_p = _affine(v_ble, w_v, b_v).reshape(b, s_len, h, d).transpose(1, 2)

        scores = (q_p @ k_p.transpose(-2, -1)) * (1.0 / math.sqrt(d))
        if is_causal and l_len > 0 and s_len > 0 and scores.device != "meta":
            with memory.no_grad():
                causal = tensor([[j > i for j in range(s_len)] for i in range(l_len)], dtype="bool", device=scores.device)
            scores = scores.masked_fill(causal.reshape(1, 1, l_len, s_len), float("-inf"))

        if attn_mask is not None:
            if attn_mask.ndim == 2:
                am = attn_mask.reshape(1, 1, l_len, s_len)
            elif attn_mask.ndim == 3:
                am = attn_mask.reshape(b, h, l_len, s_len)
            elif attn_mask.ndim == 4:
                am = attn_mask
            else:
                raise _ffi.FireError("attn_mask must be 2D, 3D, or 4D", code="SHAPE_MISMATCH")
            scores = _apply_mask(scores, am)

        if key_padding_mask is not None:
            if unbatched and key_padding_mask.ndim == 1:
                kpm = key_padding_mask.reshape(1, 1, 1, s_len)
            elif key_padding_mask.ndim == 2:
                kpm = key_padding_mask.reshape(b, 1, 1, s_len)
            else:
                raise _ffi.FireError("Invalid key_padding_mask shape", code="SHAPE_MISMATCH")
            scores = _apply_mask(scores, kpm)

        attn_probs = scores.softmax(dim=-1)
        attn_dropped = self.attn_dropout(attn_probs)
        ctx = (attn_dropped @ v_p).transpose(1, 2).contiguous().reshape(b, l_len, e)
        out_ble = self.out_proj(ctx)
        out = out_ble.squeeze(0) if unbatched else (out_ble if self.batch_first else out_ble.transpose(0, 1).contiguous())

        weights: Tensor | None = None
        if need_weights:
            w = attn_dropped.mean(dim=1) if average_attn_weights else attn_dropped
            weights = w.squeeze(0) if unbatched else w
        return (out, weights)


class TransformerEncoderLayer(Module):
    """Standard Transformer encoder layer matching `torch.nn.TransformerEncoderLayer`."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
        activation: str | Callable[[Tensor], Tensor] = "relu", layer_norm_eps: float = 1e-5,
        batch_first: bool = False, norm_first: bool = False, *, seed: int = 0, device: str = "cpu",
    ) -> None:
        self.d_model, self.nhead, self.dim_feedforward = int(d_model), int(nhead), int(dim_feedforward)
        self.dropout_p, self.layer_norm_eps = float(dropout), float(layer_norm_eps)
        self.activation = _resolve_activation(activation)
        self.batch_first, self.norm_first = bool(batch_first), bool(norm_first)
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first, seed=seed, device=device)
        self.linear1 = Linear(d_model, dim_feedforward, bias=True, seed=seed + 1, device=device)
        self.dropout = Dropout(dropout, seed=seed + 3)
        self.linear2 = Linear(dim_feedforward, d_model, bias=True, seed=seed + 2, device=device)
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, device=device)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, device=device)
        self.dropout1 = Dropout(dropout, seed=seed + 4)
        self.dropout2 = Dropout(dropout, seed=seed + 5)

    def _sa_block(self, x: Tensor, mask: Tensor | None, kpm: Tensor | None, is_causal: bool) -> Tensor:
        attn, _ = self.self_attn(x, x, x, key_padding_mask=kpm, need_weights=False, attn_mask=mask, is_causal=is_causal)
        return self.dropout1(attn)

    def _ff_block(self, x: Tensor) -> Tensor:
        return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(
        self,
        src: Tensor,
        src_mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        if self.norm_first:
            x = src + self._sa_block(self.norm1(src), src_mask, src_key_padding_mask, is_causal)
            return x + self._ff_block(self.norm2(x))
        x = self.norm1(src + self._sa_block(src, src_mask, src_key_padding_mask, is_causal))
        return self.norm2(x + self._ff_block(x))


class TransformerDecoderLayer(Module):
    """Standard Transformer decoder layer matching `torch.nn.TransformerDecoderLayer`."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int = 2048, dropout: float = 0.1,
        activation: str | Callable[[Tensor], Tensor] = "relu", layer_norm_eps: float = 1e-5,
        batch_first: bool = False, norm_first: bool = False, *, seed: int = 0, device: str = "cpu",
    ) -> None:
        self.d_model, self.nhead, self.dim_feedforward = int(d_model), int(nhead), int(dim_feedforward)
        self.dropout_p, self.layer_norm_eps = float(dropout), float(layer_norm_eps)
        self.activation = _resolve_activation(activation)
        self.batch_first, self.norm_first = bool(batch_first), bool(norm_first)
        self.self_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first, seed=seed, device=device)
        self.multihead_attn = MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=batch_first, seed=seed + 1, device=device)
        self.linear1 = Linear(d_model, dim_feedforward, bias=True, seed=seed + 2, device=device)
        self.dropout = Dropout(dropout, seed=seed + 4)
        self.linear2 = Linear(dim_feedforward, d_model, bias=True, seed=seed + 3, device=device)
        self.norm1 = LayerNorm(d_model, eps=layer_norm_eps, device=device)
        self.norm2 = LayerNorm(d_model, eps=layer_norm_eps, device=device)
        self.norm3 = LayerNorm(d_model, eps=layer_norm_eps, device=device)
        self.dropout1 = Dropout(dropout, seed=seed + 5)
        self.dropout2 = Dropout(dropout, seed=seed + 6)
        self.dropout3 = Dropout(dropout, seed=seed + 7)

    def _sa_block(self, x: Tensor, mask: Tensor | None, kpm: Tensor | None, is_causal: bool) -> Tensor:
        attn, _ = self.self_attn(x, x, x, key_padding_mask=kpm, need_weights=False, attn_mask=mask, is_causal=is_causal)
        return self.dropout1(attn)

    def _mha_block(self, x: Tensor, mem: Tensor, mask: Tensor | None, kpm: Tensor | None, is_causal: bool) -> Tensor:
        attn, _ = self.multihead_attn(x, mem, mem, key_padding_mask=kpm, need_weights=False, attn_mask=mask, is_causal=is_causal)
        return self.dropout2(attn)

    def _ff_block(self, x: Tensor) -> Tensor:
        return self.dropout3(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(
        self, tgt: Tensor, memory: Tensor, tgt_mask: Tensor | None = None, memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None, memory_key_padding_mask: Tensor | None = None,
        tgt_is_causal: bool = False, memory_is_causal: bool = False,
    ) -> Tensor:
        if self.norm_first:
            x = tgt + self._sa_block(self.norm1(tgt), tgt_mask, tgt_key_padding_mask, tgt_is_causal)
            x = x + self._mha_block(self.norm2(x), memory, memory_mask, memory_key_padding_mask, memory_is_causal)
            return x + self._ff_block(self.norm3(x))
        x = self.norm1(tgt + self._sa_block(tgt, tgt_mask, tgt_key_padding_mask, tgt_is_causal))
        x = self.norm2(x + self._mha_block(x, memory, memory_mask, memory_key_padding_mask, memory_is_causal))
        return self.norm3(x + self._ff_block(x))


def _replicate_layer(layer: TransformerEncoderLayer | TransformerDecoderLayer, n: int) -> list[Module]:
    dev = layer.norm1.weight.device
    cls = type(layer)
    out: list[Module] = []
    for i in range(n):
        c = cls(
            layer.d_model, layer.nhead, layer.dim_feedforward, layer.dropout_p, layer.activation,
            layer.layer_norm_eps, layer.batch_first, layer.norm_first, seed=i * 23, device=dev,
        )
        out.append(_clone_module_weights(layer, c))
    return out


class TransformerEncoder(Module):
    """Stack of `TransformerEncoderLayer`s with optional final `LayerNorm`."""

    def __init__(
        self,
        encoder_layer: TransformerEncoderLayer | Sequence[TransformerEncoderLayer],
        num_layers: int | None = None,
        norm: Module | None = None,
    ) -> None:
        if isinstance(encoder_layer, TransformerEncoderLayer):
            self.layers = ModuleList(_replicate_layer(encoder_layer, 1 if num_layers is None else int(num_layers)))
        else:
            self.layers = ModuleList(list(encoder_layer))
        self.num_layers = len(self.layers)
        self.norm = norm

    def forward(
        self,
        src: Tensor,
        mask: Tensor | None = None,
        src_key_padding_mask: Tensor | None = None,
        is_causal: bool = False,
    ) -> Tensor:
        out = src
        for layer in self.layers:
            out = layer(out, src_mask=mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
        return self.norm(out) if self.norm is not None else out


class TransformerDecoder(Module):
    """Stack of `TransformerDecoderLayer`s with optional final `LayerNorm`."""

    def __init__(
        self,
        decoder_layer: TransformerDecoderLayer | Sequence[TransformerDecoderLayer],
        num_layers: int | None = None,
        norm: Module | None = None,
    ) -> None:
        if isinstance(decoder_layer, TransformerDecoderLayer):
            self.layers = ModuleList(_replicate_layer(decoder_layer, 1 if num_layers is None else int(num_layers)))
        else:
            self.layers = ModuleList(list(decoder_layer))
        self.num_layers = len(self.layers)
        self.norm = norm

    def forward(
        self, tgt: Tensor, memory: Tensor, tgt_mask: Tensor | None = None, memory_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None, memory_key_padding_mask: Tensor | None = None,
        tgt_is_causal: bool = False, memory_is_causal: bool = False,
    ) -> Tensor:
        out = tgt
        for layer in self.layers:
            out = layer(
                out, memory, tgt_mask=tgt_mask, memory_mask=memory_mask,
                tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask,
                tgt_is_causal=tgt_is_causal, memory_is_causal=memory_is_causal,
            )
        return self.norm(out) if self.norm is not None else out


class Transformer(Module):
    """Full encoder-decoder Transformer matching `torch.nn.Transformer`."""

    def __init__(
        self, d_model: int = 512, nhead: int = 8, num_encoder_layers: int = 6, num_decoder_layers: int = 6,
        dim_feedforward: int = 2048, dropout: float = 0.1, activation: str | Callable[[Tensor], Tensor] = "relu",
        layer_norm_eps: float = 1e-5, batch_first: bool = False, norm_first: bool = False,
        *, seed: int = 0, device: str = "cpu",
    ) -> None:
        self.d_model, self.nhead, self.batch_first = int(d_model), int(nhead), bool(batch_first)
        enc = [
            TransformerEncoderLayer(
                d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps,
                batch_first, norm_first, seed=seed + i * 31, device=device,
            )
            for i in range(int(num_encoder_layers))
        ]
        dec = [
            TransformerDecoderLayer(
                d_model, nhead, dim_feedforward, dropout, activation, layer_norm_eps,
                batch_first, norm_first, seed=seed + 1000 + i * 31, device=device,
            )
            for i in range(int(num_decoder_layers))
        ]
        self.encoder = TransformerEncoder(enc, norm=LayerNorm(d_model, eps=layer_norm_eps, device=device))
        self.decoder = TransformerDecoder(dec, norm=LayerNorm(d_model, eps=layer_norm_eps, device=device))

    @staticmethod
    def generate_square_subsequent_mask(sz: int, *, device: str = "cpu", dtype: str = "f32") -> Tensor:
        return tensor([[float("-inf") if j > i else 0.0 for j in range(sz)] for i in range(sz)], dtype=dtype, device=device)

    def forward(
        self, src: Tensor, tgt: Tensor, src_mask: Tensor | None = None, tgt_mask: Tensor | None = None,
        memory_mask: Tensor | None = None, src_key_padding_mask: Tensor | None = None,
        tgt_key_padding_mask: Tensor | None = None, memory_key_padding_mask: Tensor | None = None,
        src_is_causal: bool = False, tgt_is_causal: bool = False, memory_is_causal: bool = False,
    ) -> Tensor:
        mem = self.encoder(src, mask=src_mask, src_key_padding_mask=src_key_padding_mask, is_causal=src_is_causal)
        return self.decoder(
            tgt, mem, tgt_mask=tgt_mask, memory_mask=memory_mask,
            tgt_key_padding_mask=tgt_key_padding_mask, memory_key_padding_mask=memory_key_padding_mask,
            tgt_is_causal=tgt_is_causal, memory_is_causal=memory_is_causal,
        )


__all__ = [
    "MultiheadAttention", "TransformerEncoderLayer", "TransformerEncoder",
    "TransformerDecoderLayer", "TransformerDecoder", "Transformer",
]
