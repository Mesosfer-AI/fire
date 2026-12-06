"""Recurrent (`RNN`, `LSTM`, `GRU`) and Transformer modules matching PyTorch 2.14.1."""

from __future__ import annotations

import math
from typing import Any, Sequence

from . import _ffi, ops
from .nn import Dropout, Module
from .nn_transformer import (
    MultiheadAttention,
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .tensor import Generator, Tensor, zeros


def _init_rnn_param(shape: Sequence[int], bound: float, rng: Generator, device: str) -> Tensor:
    t = zeros(shape, device=device)
    if device != "meta":
        t.uniform_(-bound, bound, generator=rng)
    return t.detach().requires_grad_(True)


def _affine(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    out = x @ weight.transpose(0, 1)
    return out if bias is None else (out + bias)


def _rnn_step(
    x: Tensor, h: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor | None, b_hh: Tensor | None, nonlin: str
) -> Tensor:
    pre = _affine(x, w_ih, b_ih) + _affine(h, w_hh, b_hh)
    return pre.tanh() if nonlin == "tanh" else pre.relu()


def _lstm_step(
    x: Tensor,
    h: Tensor,
    c: Tensor,
    w_ih: Tensor,
    w_hh: Tensor,
    b_ih: Tensor | None,
    b_hh: Tensor | None,
) -> tuple[Tensor, Tensor]:
    gates = _affine(x, w_ih, b_ih) + _affine(h, w_hh, b_hh)
    i_g, f_g, g_g, o_g = gates.chunk(4, dim=-1)
    c_next = f_g.sigmoid() * c + i_g.sigmoid() * g_g.tanh()
    h_next = o_g.sigmoid() * c_next.tanh()
    return (h_next, c_next)


def _gru_step(
    x: Tensor, h: Tensor, w_ih: Tensor, w_hh: Tensor, b_ih: Tensor | None, b_hh: Tensor | None
) -> Tensor:
    i_r, i_z, i_n = _affine(x, w_ih, b_ih).chunk(3, dim=-1)
    h_r, h_z, h_n = _affine(h, w_hh, b_hh).chunk(3, dim=-1)
    r = (i_r + h_r).sigmoid()
    z = (i_z + h_z).sigmoid()
    n = (i_n + r * h_n).tanh()
    return n + z * (h - n)


def _normalize_seq_input(op: str, x: Tensor, input_size: int, batch_first: bool) -> tuple[Tensor, bool]:
    if x.ndim == 2:
        if x.shape[1] != input_size:
            raise _ffi.FireError(f"{op} expected input_size={input_size}, got {x.shape}", code="SHAPE_MISMATCH")
        return (x.unsqueeze(1), True)
    if x.ndim == 3:
        if x.shape[2] != input_size:
            raise _ffi.FireError(f"{op} expected input_size={input_size}, got {x.shape}", code="SHAPE_MISMATCH")
        return (x.transpose(0, 1).contiguous() if batch_first else x, False)
    raise _ffi.FireError(f"{op} expects 2D or 3D input, got rank {x.ndim}", code="SHAPE_MISMATCH")


def _resolve_h0(
    op: str, hx: Tensor | None, num_states: int, bsz: int, hidden: int, unbatched: bool, ref: Tensor
) -> Tensor:
    if hx is None:
        return zeros([num_states, bsz, hidden], dtype=ref.dtype, device=ref.device)
    if unbatched:
        if hx.shape != (num_states, hidden):
            raise _ffi.FireError(f"{op} expected hx {(num_states, hidden)}, got {hx.shape}", code="SHAPE_MISMATCH")
        return hx.unsqueeze(1)
    if hx.shape != (num_states, bsz, hidden):
        raise _ffi.FireError(f"{op} expected hx {(num_states, bsz, hidden)}, got {hx.shape}", code="SHAPE_MISMATCH")
    return hx


def _finalize_seq_out(out_tbh: Tensor, h_n: Tensor, batch_first: bool, unbatched: bool) -> tuple[Tensor, Tensor]:
    if unbatched:
        return (out_tbh.squeeze(1), h_n.squeeze(1))
    if batch_first:
        return (out_tbh.transpose(0, 1).contiguous(), h_n)
    return (out_tbh, h_n)


class RNNCell(Module):
    """Elman RNN cell matching `torch.nn.RNNCell`."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        bias: bool = True,
        nonlinearity: str = "tanh",
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        act = nonlinearity.strip().lower()
        if act not in ("tanh", "relu"):
            raise _ffi.FireError(f"RNNCell nonlinearity must be 'tanh' or 'relu', got '{nonlinearity}'", code="INVALID_ARGUMENT")
        if input_size <= 0 or hidden_size <= 0:
            raise _ffi.FireError("RNNCell input_size and hidden_size must be > 0", code="INVALID_ARGUMENT")
        self.input_size, self.hidden_size, self.nonlinearity = int(input_size), int(hidden_size), act
        rng = Generator(seed)
        bound = 1.0 / math.sqrt(self.hidden_size)
        self.weight_ih = _init_rnn_param([self.hidden_size, self.input_size], bound, rng, device)
        self.weight_hh = _init_rnn_param([self.hidden_size, self.hidden_size], bound, rng, device)
        self.bias_ih: Tensor | None = _init_rnn_param([self.hidden_size], bound, rng, device) if bias else None
        self.bias_hh: Tensor | None = _init_rnn_param([self.hidden_size], bound, rng, device) if bias else None

    def forward(self, input: Tensor, hx: Tensor | None = None) -> Tensor:
        if hx is None:
            shape = [self.hidden_size] if input.ndim == 1 else [input.shape[0], self.hidden_size]
            hx = zeros(shape, dtype=input.dtype, device=input.device)
        return _rnn_step(input, hx, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh, self.nonlinearity)


class LSTMCell(Module):
    """Long Short-Term Memory cell matching `torch.nn.LSTMCell` (gate order `i, f, g, o`)."""

    def __init__(
        self, input_size: int, hidden_size: int, bias: bool = True, *, seed: int = 0, device: str = "cpu"
    ) -> None:
        if input_size <= 0 or hidden_size <= 0:
            raise _ffi.FireError("LSTMCell input_size and hidden_size must be > 0", code="INVALID_ARGUMENT")
        self.input_size, self.hidden_size = int(input_size), int(hidden_size)
        rng = Generator(seed)
        bound = 1.0 / math.sqrt(self.hidden_size)
        g = 4 * self.hidden_size
        self.weight_ih = _init_rnn_param([g, self.input_size], bound, rng, device)
        self.weight_hh = _init_rnn_param([g, self.hidden_size], bound, rng, device)
        self.bias_ih: Tensor | None = _init_rnn_param([g], bound, rng, device) if bias else None
        self.bias_hh: Tensor | None = _init_rnn_param([g], bound, rng, device) if bias else None

    def forward(self, input: Tensor, hx: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, Tensor]:
        if hx is None:
            shape = [self.hidden_size] if input.ndim == 1 else [input.shape[0], self.hidden_size]
            h = zeros(shape, dtype=input.dtype, device=input.device)
            c = zeros(shape, dtype=input.dtype, device=input.device)
        else:
            h, c = hx
        return _lstm_step(input, h, c, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh)


class GRUCell(Module):
    """Gated Recurrent Unit cell matching `torch.nn.GRUCell` (gate order `r, z, n`)."""

    def __init__(
        self, input_size: int, hidden_size: int, bias: bool = True, *, seed: int = 0, device: str = "cpu"
    ) -> None:
        if input_size <= 0 or hidden_size <= 0:
            raise _ffi.FireError("GRUCell input_size and hidden_size must be > 0", code="INVALID_ARGUMENT")
        self.input_size, self.hidden_size = int(input_size), int(hidden_size)
        rng = Generator(seed)
        bound = 1.0 / math.sqrt(self.hidden_size)
        g = 3 * self.hidden_size
        self.weight_ih = _init_rnn_param([g, self.input_size], bound, rng, device)
        self.weight_hh = _init_rnn_param([g, self.hidden_size], bound, rng, device)
        self.bias_ih: Tensor | None = _init_rnn_param([g], bound, rng, device) if bias else None
        self.bias_hh: Tensor | None = _init_rnn_param([g], bound, rng, device) if bias else None

    def forward(self, input: Tensor, hx: Tensor | None = None) -> Tensor:
        if hx is None:
            shape = [self.hidden_size] if input.ndim == 1 else [input.shape[0], self.hidden_size]
            hx = zeros(shape, dtype=input.dtype, device=input.device)
        return _gru_step(input, hx, self.weight_ih, self.weight_hh, self.bias_ih, self.bias_hh)


class _RNNBase(Module):
    """Shared multi-layer / bidirectional parameter layout matching PyTorch RNN/LSTM/GRU."""

    def __init__(
        self,
        op_name: str,
        gate_mult: int,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        if input_size <= 0 or hidden_size <= 0 or num_layers <= 0:
            raise _ffi.FireError(f"{op_name} requires input_size, hidden_size, num_layers > 0", code="INVALID_ARGUMENT")
        self._op_name = op_name
        self.input_size = int(input_size)
        self.hidden_size = int(hidden_size)
        self.num_layers = int(num_layers)
        self.bias = bool(bias)
        self.batch_first = bool(batch_first)
        self.dropout = float(dropout)
        self.bidirectional = bool(bidirectional)
        self._num_directions = 2 if self.bidirectional else 1
        self.dropout_layer = Dropout(self.dropout, seed=seed + 999) if self.dropout > 0.0 else None

        rng = Generator(seed)
        bound = 1.0 / math.sqrt(self.hidden_size)
        g = gate_mult * self.hidden_size
        for layer in range(self.num_layers):
            in_dim = self.input_size if layer == 0 else self.hidden_size * self._num_directions
            for d_idx in range(self._num_directions):
                suf = "_reverse" if d_idx == 1 else ""
                setattr(self, f"weight_ih_l{layer}{suf}", _init_rnn_param([g, in_dim], bound, rng, device))
                setattr(self, f"weight_hh_l{layer}{suf}", _init_rnn_param([g, self.hidden_size], bound, rng, device))
                if self.bias:
                    setattr(self, f"bias_ih_l{layer}{suf}", _init_rnn_param([g], bound, rng, device))
                    setattr(self, f"bias_hh_l{layer}{suf}", _init_rnn_param([g], bound, rng, device))

    def _layer_params(self, layer: int, direction: int) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
        suf = "_reverse" if direction == 1 else ""
        return (
            getattr(self, f"weight_ih_l{layer}{suf}"),
            getattr(self, f"weight_hh_l{layer}{suf}"),
            getattr(self, f"bias_ih_l{layer}{suf}", None),
            getattr(self, f"bias_hh_l{layer}{suf}", None),
        )


class RNN(_RNNBase):
    """Multi-layer Elman RNN matching `torch.nn.RNN`."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        nonlinearity: str = "tanh",
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        act = nonlinearity.strip().lower()
        if act not in ("tanh", "relu"):
            raise _ffi.FireError(f"RNN nonlinearity must be 'tanh' or 'relu', got '{nonlinearity}'", code="INVALID_ARGUMENT")
        self.nonlinearity = act
        super().__init__(
            "RNN", 1, input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional,
            seed=seed, device=device,
        )

    def forward(self, input: Tensor, hx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        x, unbatched = _normalize_seq_input("RNN", input, self.input_size, self.batch_first)
        seq_len, bsz, _ = x.shape
        num_states = self.num_layers * self._num_directions
        h0 = _resolve_h0("RNN", hx, num_states, bsz, self.hidden_size, unbatched, x)
        h_n_list: list[Tensor] = []
        cur = x
        for layer in range(self.num_layers):
            dir_outs: list[Tensor] = []
            for d_idx in range(self._num_directions):
                w_ih, w_hh, b_ih, b_hh = self._layer_params(layer, d_idx)
                h = h0.select(0, layer * self._num_directions + d_idx)
                steps = range(seq_len - 1, -1, -1) if d_idx == 1 else range(seq_len)
                ys: list[Tensor] = []
                for t in steps:
                    h = _rnn_step(cur.select(0, t), h, w_ih, w_hh, b_ih, b_hh, self.nonlinearity)
                    ys.append(h)
                if d_idx == 1:
                    ys.reverse()
                dir_outs.append(ops.stack(ys, dim=0) if ys else zeros([0, bsz, self.hidden_size], dtype=x.dtype, device=x.device))
                h_n_list.append(h)
            cur = dir_outs[0] if self._num_directions == 1 else ops.cat(dir_outs, dim=-1)
            if self.dropout_layer is not None and layer < self.num_layers - 1:
                cur = self.dropout_layer(cur)
        return _finalize_seq_out(cur, ops.stack(h_n_list, dim=0), self.batch_first, unbatched)


class LSTM(_RNNBase):
    """Multi-layer LSTM matching `torch.nn.LSTM`."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            "LSTM", 4, input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional,
            seed=seed, device=device,
        )

    def forward(
        self, input: Tensor, hx: tuple[Tensor, Tensor] | None = None
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        x, unbatched = _normalize_seq_input("LSTM", input, self.input_size, self.batch_first)
        seq_len, bsz, _ = x.shape
        num_states = self.num_layers * self._num_directions
        h0 = _resolve_h0("LSTM", None if hx is None else hx[0], num_states, bsz, self.hidden_size, unbatched, x)
        c0 = _resolve_h0("LSTM", None if hx is None else hx[1], num_states, bsz, self.hidden_size, unbatched, x)
        h_n_list: list[Tensor] = []
        c_n_list: list[Tensor] = []
        cur = x
        for layer in range(self.num_layers):
            dir_outs: list[Tensor] = []
            for d_idx in range(self._num_directions):
                w_ih, w_hh, b_ih, b_hh = self._layer_params(layer, d_idx)
                state_idx = layer * self._num_directions + d_idx
                h, c = h0.select(0, state_idx), c0.select(0, state_idx)
                steps = range(seq_len - 1, -1, -1) if d_idx == 1 else range(seq_len)
                ys: list[Tensor] = []
                for t in steps:
                    h, c = _lstm_step(cur.select(0, t), h, c, w_ih, w_hh, b_ih, b_hh)
                    ys.append(h)
                if d_idx == 1:
                    ys.reverse()
                dir_outs.append(ops.stack(ys, dim=0) if ys else zeros([0, bsz, self.hidden_size], dtype=x.dtype, device=x.device))
                h_n_list.append(h)
                c_n_list.append(c)
            cur = dir_outs[0] if self._num_directions == 1 else ops.cat(dir_outs, dim=-1)
            if self.dropout_layer is not None and layer < self.num_layers - 1:
                cur = self.dropout_layer(cur)
        out, h_n = _finalize_seq_out(cur, ops.stack(h_n_list, dim=0), self.batch_first, unbatched)
        c_n = ops.stack(c_n_list, dim=0)
        if unbatched:
            c_n = c_n.squeeze(1)
        return (out, (h_n, c_n))


class GRU(_RNNBase):
    """Multi-layer GRU matching `torch.nn.GRU`."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        bias: bool = True,
        batch_first: bool = False,
        dropout: float = 0.0,
        bidirectional: bool = False,
        *,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        super().__init__(
            "GRU", 3, input_size, hidden_size, num_layers, bias, batch_first, dropout, bidirectional,
            seed=seed, device=device,
        )

    def forward(self, input: Tensor, hx: Tensor | None = None) -> tuple[Tensor, Tensor]:
        x, unbatched = _normalize_seq_input("GRU", input, self.input_size, self.batch_first)
        seq_len, bsz, _ = x.shape
        num_states = self.num_layers * self._num_directions
        h0 = _resolve_h0("GRU", hx, num_states, bsz, self.hidden_size, unbatched, x)
        h_n_list: list[Tensor] = []
        cur = x
        for layer in range(self.num_layers):
            dir_outs: list[Tensor] = []
            for d_idx in range(self._num_directions):
                w_ih, w_hh, b_ih, b_hh = self._layer_params(layer, d_idx)
                h = h0.select(0, layer * self._num_directions + d_idx)
                steps = range(seq_len - 1, -1, -1) if d_idx == 1 else range(seq_len)
                ys: list[Tensor] = []
                for t in steps:
                    h = _gru_step(cur.select(0, t), h, w_ih, w_hh, b_ih, b_hh)
                    ys.append(h)
                if d_idx == 1:
                    ys.reverse()
                dir_outs.append(ops.stack(ys, dim=0) if ys else zeros([0, bsz, self.hidden_size], dtype=x.dtype, device=x.device))
                h_n_list.append(h)
            cur = dir_outs[0] if self._num_directions == 1 else ops.cat(dir_outs, dim=-1)
            if self.dropout_layer is not None and layer < self.num_layers - 1:
                cur = self.dropout_layer(cur)
        return _finalize_seq_out(cur, ops.stack(h_n_list, dim=0), self.batch_first, unbatched)


__all__ = [
    "RNNCell", "RNN", "LSTMCell", "LSTM", "GRUCell", "GRU",
    "MultiheadAttention", "TransformerEncoderLayer", "TransformerEncoder",
    "TransformerDecoderLayer", "TransformerDecoder", "Transformer",
]
