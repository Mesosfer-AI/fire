//! Recurrent (`RNNCell`, `RNN`, `LSTMCell`, `LSTM`, `GRUCell`, `GRU`) and standard
//! Transformer (`MultiheadAttention`, `TransformerEncoderLayer`, `TransformerEncoder`,
//! `TransformerDecoderLayer`, `TransformerDecoder`, `Transformer`) modules matching PyTorch 2.14.1
//! parameter naming, gate ordering, and forward/backward semantics.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::init::{uniform_, xavier_uniform_};
use crate::linear::Linear;
use crate::mlp_drop::Dropout;
use crate::module::{convert_tensor, Module};
use crate::norm::LayerNorm;

// ============================================================================
// Shared internal helpers
// ============================================================================

fn init_rnn_param(
    shape: &[usize],
    bound: f32,
    rng: &mut Generator,
    device: Device,
) -> FireResult<Tensor> {
    let t = Tensor::zeros(shape, DType::F32, device)?.with_requires_grad(true);
    if device != Device::Meta {
        uniform_(&t, -bound, bound, rng)?;
    }
    Ok(t)
}

fn affine_2d_or_1d(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> FireResult<Tensor> {
    let wt = weight.t()?;
    let y = if x.rank() == 1 {
        x.unsqueeze(0)?.matmul(&wt)?.squeeze_dim(0)?
    } else if x.rank() == 2 {
        x.matmul(&wt)?
    } else {
        let leading = &x.dims()[..x.rank() - 1];
        let rows: usize = leading.iter().copied().product();
        let in_f = weight.dims()[1];
        let out_f = weight.dims()[0];
        let y2d = x.reshape(&[rows, in_f])?.matmul(&wt)?;
        let mut out_dims = leading.to_vec();
        out_dims.push(out_f);
        y2d.reshape(&out_dims)?
    };
    match bias {
        Some(b) => y.add(b),
        None => Ok(y),
    }
}

fn validate_rnn_common(
    op: &str,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    dropout: f32,
) -> FireResult<()> {
    if input_size == 0 || hidden_size == 0 || num_layers == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op} requires input_size, hidden_size, num_layers > 0, got ({input_size}, {hidden_size}, {num_layers})"
        )));
    }
    if !dropout.is_finite() || !(0.0..=1.0).contains(&dropout) {
        return Err(FireError::InvalidArgument(format!(
            "{op} dropout must be in [0.0, 1.0], got {dropout}"
        )));
    }
    Ok(())
}

/// Normalizes 2D `[T, I]` or 3D `[B, T, I]` / `[T, B, I]` input to time-first `[T, B, I]`.
fn normalize_rnn_input(
    op: &str,
    input: &Tensor,
    input_size: usize,
    batch_first: bool,
) -> FireResult<(Tensor, bool)> {
    match input.rank() {
        2 => {
            if input.dims()[1] != input_size {
                return Err(FireError::ShapeMismatch(format!(
                    "{op} expected input_size={input_size}, got {}",
                    input.shape()
                )));
            }
            Ok((input.unsqueeze(1)?, true))
        }
        3 => {
            if input.dims()[2] != input_size {
                return Err(FireError::ShapeMismatch(format!(
                    "{op} expected input_size={input_size}, got {}",
                    input.shape()
                )));
            }
            let tbi = if batch_first {
                input.transpose(0, 1)?.contiguous()?
            } else {
                input.clone()
            };
            Ok((tbi, false))
        }
        r => Err(FireError::ShapeMismatch(format!(
            "{op} expects 2D [T, I] or 3D input, got rank {r}"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_hidden_init(
    op: &str,
    hx: Option<&Tensor>,
    num_states: usize,
    batch_size: usize,
    hidden_size: usize,
    unbatched: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    match hx {
        None => Tensor::zeros(&[num_states, batch_size, hidden_size], dtype, device),
        Some(h) => {
            if unbatched {
                if h.rank() != 2 || h.dims() != [num_states, hidden_size] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op} expected unbatched hx [{num_states}, {hidden_size}], got {}",
                        h.shape()
                    )));
                }
                h.unsqueeze(1)
            } else {
                if h.rank() != 3 || h.dims() != [num_states, batch_size, hidden_size] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op} expected hx [{num_states}, {batch_size}, {hidden_size}], got {}",
                        h.shape()
                    )));
                }
                Ok(h.clone())
            }
        }
    }
}

fn finalize_rnn_output(
    out_tbh: Tensor,
    h_n: Tensor,
    batch_first: bool,
    unbatched: bool,
) -> FireResult<(Tensor, Tensor)> {
    if unbatched {
        Ok((out_tbh.squeeze_dim(1)?, h_n.squeeze_dim(1)?))
    } else if batch_first {
        Ok((out_tbh.transpose(0, 1)?.contiguous()?, h_n))
    } else {
        Ok((out_tbh, h_n))
    }
}

// ============================================================================
// 1. RNNCell & RNN
// ============================================================================

/// Nonlinearity choice for [`RNNCell`] and [`RNN`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RNNNonlinearity {
    #[default]
    Tanh,
    Relu,
}

impl RNNNonlinearity {
    fn apply(self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Tanh => x.tanh(),
            Self::Relu => x.relu(),
        }
    }
}

/// Elman RNN cell (`h' = act(x W_ih^T + b_ih + h W_hh^T + b_hh)`) matching `torch.nn.RNNCell`.
#[derive(Debug, Clone)]
pub struct RNNCell {
    pub input_size: usize,
    pub hidden_size: usize,
    pub nonlinearity: RNNNonlinearity,
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Option<Tensor>,
    pub bias_hh: Option<Tensor>,
    training: bool,
}

impl RNNCell {
    /// Creates an `RNNCell` initialized with `U(-1/sqrt(H), 1/sqrt(H))`.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        bias: bool,
        nonlinearity: RNNNonlinearity,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if input_size == 0 || hidden_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "RNNCell input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
            )));
        }
        let mut rng = Generator::new(seed);
        let bound = 1.0 / (hidden_size as f32).sqrt();
        let weight_ih = init_rnn_param(&[hidden_size, input_size], bound, &mut rng, device)?;
        let weight_hh = init_rnn_param(&[hidden_size, hidden_size], bound, &mut rng, device)?;
        let (bias_ih, bias_hh) = if bias {
            (
                Some(init_rnn_param(&[hidden_size], bound, &mut rng, device)?),
                Some(init_rnn_param(&[hidden_size], bound, &mut rng, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_size,
            hidden_size,
            nonlinearity,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            training: true,
        })
    }

    /// Runs one RNN step on `input` (`[B, I]` or `[I]`) and optional hidden state `hx` (`[B, H]` or `[H]`).
    pub fn forward_step(&self, input: &Tensor, hx: Option<&Tensor>) -> FireResult<Tensor> {
        let h_prev = match hx {
            Some(h) => h.clone(),
            None => match input.rank() {
                1 => Tensor::zeros(&[self.hidden_size], input.dtype(), input.device())?,
                2 => Tensor::zeros(
                    &[input.dims()[0], self.hidden_size],
                    input.dtype(),
                    input.device(),
                )?,
                r => {
                    return Err(FireError::ShapeMismatch(format!(
                        "RNNCell expects 1D or 2D input, got rank {r}"
                    )));
                }
            },
        };
        let ih = affine_2d_or_1d(input, &self.weight_ih, self.bias_ih.as_ref())?;
        let hh = affine_2d_or_1d(&h_prev, &self.weight_hh, self.bias_hh.as_ref())?;
        self.nonlinearity.apply(&ih.add(&hh)?)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_ih.clone(), self.weight_hh.clone()];
        if let Some(ref b) = self.bias_ih {
            p.push(b.clone());
        }
        if let Some(ref b) = self.bias_hh {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("weight_ih".to_string(), self.weight_ih.clone()),
            ("weight_hh".to_string(), self.weight_hh.clone()),
        ];
        if let Some(ref b) = self.bias_ih {
            p.push(("bias_ih".to_string(), b.clone()));
        }
        if let Some(ref b) = self.bias_hh {
            p.push(("bias_hh".to_string(), b.clone()));
        }
        p
    }
}

impl Module for RNNCell {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_step(x, None)
    }

    fn parameters(&self) -> Vec<Tensor> {
        RNNCell::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        RNNCell::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_ih = convert_tensor(&self.weight_ih, device, dtype, true)?;
        self.weight_hh = convert_tensor(&self.weight_hh, device, dtype, true)?;
        if let Some(ref b) = self.bias_ih {
            self.bias_ih = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias_hh {
            self.bias_hh = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Multi-layer (optionally bidirectional) Elman RNN matching `torch.nn.RNN`.
#[derive(Debug, Clone)]
pub struct RNN {
    pub input_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub nonlinearity: RNNNonlinearity,
    pub bias: bool,
    pub batch_first: bool,
    pub dropout: f32,
    pub bidirectional: bool,
    pub fwd_cells: Vec<RNNCell>,
    pub rev_cells: Vec<RNNCell>,
    pub(crate) layer_dropout: Dropout,
    training: bool,
}

impl RNN {
    /// Creates a multi-layer `RNN` with exact PyTorch parameter names (`weight_ih_l{k}`, etc.).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        nonlinearity: RNNNonlinearity,
        bias: bool,
        batch_first: bool,
        dropout: f32,
        bidirectional: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        validate_rnn_common("RNN", input_size, hidden_size, num_layers, dropout)?;
        let num_dirs = if bidirectional { 2 } else { 1 };
        let mut fwd_cells = Vec::with_capacity(num_layers);
        let mut rev_cells = Vec::with_capacity(if bidirectional { num_layers } else { 0 });
        for layer in 0..num_layers {
            let layer_in = if layer == 0 {
                input_size
            } else {
                hidden_size * num_dirs
            };
            let s_f = seed.wrapping_add((layer as u64).wrapping_mul(17));
            fwd_cells.push(RNNCell::new(
                layer_in,
                hidden_size,
                bias,
                nonlinearity,
                s_f,
                device,
            )?);
            if bidirectional {
                let s_r = s_f.wrapping_add(101);
                rev_cells.push(RNNCell::new(
                    layer_in,
                    hidden_size,
                    bias,
                    nonlinearity,
                    s_r,
                    device,
                )?);
            }
        }
        let layer_dropout = Dropout::new(dropout, seed.wrapping_add(999))?;
        Ok(Self {
            input_size,
            hidden_size,
            num_layers,
            nonlinearity,
            bias,
            batch_first,
            dropout,
            bidirectional,
            fwd_cells,
            rev_cells,
            layer_dropout,
            training: true,
        })
    }

    /// Runs the RNN over `input` and optional initial hidden state `hx`, returning `(output, h_n)`.
    pub fn forward_seq(&self, input: &Tensor, hx: Option<&Tensor>) -> FireResult<(Tensor, Tensor)> {
        let (mut layer_input, unbatched) =
            normalize_rnn_input("RNN", input, self.input_size, self.batch_first)?;
        let (seq_len, batch_size) = (layer_input.dims()[0], layer_input.dims()[1]);
        let num_dirs = if self.bidirectional { 2 } else { 1 };
        let h0 = resolve_hidden_init(
            "RNN",
            hx,
            self.num_layers * num_dirs,
            batch_size,
            self.hidden_size,
            unbatched,
            input.dtype(),
            input.device(),
        )?;

        if seq_len == 0 {
            let empty = Tensor::zeros(
                &[0, batch_size, self.hidden_size * num_dirs],
                input.dtype(),
                input.device(),
            )?;
            return finalize_rnn_output(empty, h0, self.batch_first, unbatched);
        }

        let mut final_hs = Vec::with_capacity(self.num_layers * num_dirs);
        for layer in 0..self.num_layers {
            let mut h_f = h0.select(0, (layer * num_dirs) as isize)?;
            let mut fwd_steps = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let x_t = layer_input.select(0, t as isize)?;
                h_f = self.fwd_cells[layer].forward_step(&x_t, Some(&h_f))?;
                fwd_steps.push(h_f.clone());
            }
            let fwd_refs: Vec<&Tensor> = fwd_steps.iter().collect();
            let fwd_out = Tensor::stack(&fwd_refs, 0)?;
            final_hs.push(h_f);

            let layer_out = if self.bidirectional {
                let mut h_r = h0.select(0, (layer * num_dirs + 1) as isize)?;
                let mut rev_steps = Vec::with_capacity(seq_len);
                for t in (0..seq_len).rev() {
                    let x_t = layer_input.select(0, t as isize)?;
                    h_r = self.rev_cells[layer].forward_step(&x_t, Some(&h_r))?;
                    rev_steps.push(h_r.clone());
                }
                rev_steps.reverse();
                let rev_refs: Vec<&Tensor> = rev_steps.iter().collect();
                let rev_out = Tensor::stack(&rev_refs, 0)?;
                final_hs.push(h_r);
                Tensor::cat(&[&fwd_out, &rev_out], 2)?
            } else {
                fwd_out
            };

            layer_input = if layer + 1 < self.num_layers && self.dropout > 0.0 {
                self.layer_dropout.forward(&layer_out)?
            } else {
                layer_out
            };
        }

        let h_refs: Vec<&Tensor> = final_hs.iter().collect();
        let h_n = Tensor::stack(&h_refs, 0)?;
        finalize_rnn_output(layer_input, h_n, self.batch_first, unbatched)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    /// Returns exact PyTorch parameter names (`weight_ih_l{k}`, `weight_hh_l{k}`, `bias_ih_l{k}`,
    /// `bias_hh_l{k}`, plus `*_reverse` for bidirectional layers).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for layer in 0..self.num_layers {
            for (name, t) in self.fwd_cells[layer].named_parameters() {
                out.push((format!("{name}_l{layer}"), t));
            }
            if self.bidirectional {
                for (name, t) in self.rev_cells[layer].named_parameters() {
                    out.push((format!("{name}_l{layer}_reverse"), t));
                }
            }
        }
        out
    }
}

impl Module for RNN {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_seq(x, None)?.0)
    }

    fn parameters(&self) -> Vec<Tensor> {
        RNN::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        RNN::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.layer_dropout.train(mode);
        for c in &mut self.fwd_cells {
            c.train(mode);
        }
        for c in &mut self.rev_cells {
            c.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for c in &mut self.fwd_cells {
            c.to_device_dtype(device, dtype)?;
        }
        for c in &mut self.rev_cells {
            c.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

// ============================================================================
// 2. LSTMCell & LSTM
// ============================================================================

/// LSTM cell with exact PyTorch gate order `[i, f, g, o]` (`4 * hidden_size`) matching `torch.nn.LSTMCell`.
#[derive(Debug, Clone)]
pub struct LSTMCell {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Option<Tensor>,
    pub bias_hh: Option<Tensor>,
    training: bool,
}

impl LSTMCell {
    /// Creates an `LSTMCell` initialized with `U(-1/sqrt(H), 1/sqrt(H))`.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if input_size == 0 || hidden_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "LSTMCell input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
            )));
        }
        let mut rng = Generator::new(seed);
        let bound = 1.0 / (hidden_size as f32).sqrt();
        let gates = 4 * hidden_size;
        let weight_ih = init_rnn_param(&[gates, input_size], bound, &mut rng, device)?;
        let weight_hh = init_rnn_param(&[gates, hidden_size], bound, &mut rng, device)?;
        let (bias_ih, bias_hh) = if bias {
            (
                Some(init_rnn_param(&[gates], bound, &mut rng, device)?),
                Some(init_rnn_param(&[gates], bound, &mut rng, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_size,
            hidden_size,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            training: true,
        })
    }

    /// Runs one LSTM step on `input` (`[B, I]` or `[I]`) and optional `(h, c)`, returning `(h', c')`.
    pub fn forward_step(
        &self,
        input: &Tensor,
        hx: Option<(&Tensor, &Tensor)>,
    ) -> FireResult<(Tensor, Tensor)> {
        let (h_prev, c_prev) = match hx {
            Some((h, c)) => (h.clone(), c.clone()),
            None => {
                let shape: Vec<usize> = match input.rank() {
                    1 => vec![self.hidden_size],
                    2 => vec![input.dims()[0], self.hidden_size],
                    r => {
                        return Err(FireError::ShapeMismatch(format!(
                            "LSTMCell expects 1D or 2D input, got rank {r}"
                        )));
                    }
                };
                (
                    Tensor::zeros(&shape, input.dtype(), input.device())?,
                    Tensor::zeros(&shape, input.dtype(), input.device())?,
                )
            }
        };

        let ih = affine_2d_or_1d(input, &self.weight_ih, self.bias_ih.as_ref())?;
        let hh = affine_2d_or_1d(&h_prev, &self.weight_hh, self.bias_hh.as_ref())?;
        let gates = ih.add(&hh)?;

        let h = self.hidden_size;
        let last = (gates.rank() - 1) as isize;
        let i_gate = gates.narrow(last, 0, h)?.sigmoid()?;
        let f_gate = gates.narrow(last, h, h)?.sigmoid()?;
        let g_gate = gates.narrow(last, 2 * h, h)?.tanh()?;
        let o_gate = gates.narrow(last, 3 * h, h)?.sigmoid()?;

        let cy = f_gate.mul(&c_prev)?.add(&i_gate.mul(&g_gate)?)?;
        let hy = o_gate.mul(&cy.tanh()?)?;
        Ok((hy, cy))
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_ih.clone(), self.weight_hh.clone()];
        if let Some(ref b) = self.bias_ih {
            p.push(b.clone());
        }
        if let Some(ref b) = self.bias_hh {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("weight_ih".to_string(), self.weight_ih.clone()),
            ("weight_hh".to_string(), self.weight_hh.clone()),
        ];
        if let Some(ref b) = self.bias_ih {
            p.push(("bias_ih".to_string(), b.clone()));
        }
        if let Some(ref b) = self.bias_hh {
            p.push(("bias_hh".to_string(), b.clone()));
        }
        p
    }
}

impl Module for LSTMCell {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_step(x, None)?.0)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LSTMCell::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LSTMCell::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_ih = convert_tensor(&self.weight_ih, device, dtype, true)?;
        self.weight_hh = convert_tensor(&self.weight_hh, device, dtype, true)?;
        if let Some(ref b) = self.bias_ih {
            self.bias_ih = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias_hh {
            self.bias_hh = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Multi-layer (optionally bidirectional) LSTM matching `torch.nn.LSTM`.
#[derive(Debug, Clone)]
pub struct LSTM {
    pub input_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub bias: bool,
    pub batch_first: bool,
    pub dropout: f32,
    pub bidirectional: bool,
    pub fwd_cells: Vec<LSTMCell>,
    pub rev_cells: Vec<LSTMCell>,
    pub(crate) layer_dropout: Dropout,
    training: bool,
}

impl LSTM {
    /// Creates a multi-layer `LSTM` with exact PyTorch parameter names and `[i, f, g, o]` gate order.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bias: bool,
        batch_first: bool,
        dropout: f32,
        bidirectional: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        validate_rnn_common("LSTM", input_size, hidden_size, num_layers, dropout)?;
        let num_dirs = if bidirectional { 2 } else { 1 };
        let mut fwd_cells = Vec::with_capacity(num_layers);
        let mut rev_cells = Vec::with_capacity(if bidirectional { num_layers } else { 0 });
        for layer in 0..num_layers {
            let layer_in = if layer == 0 {
                input_size
            } else {
                hidden_size * num_dirs
            };
            let s_f = seed.wrapping_add((layer as u64).wrapping_mul(17));
            fwd_cells.push(LSTMCell::new(layer_in, hidden_size, bias, s_f, device)?);
            if bidirectional {
                let s_r = s_f.wrapping_add(101);
                rev_cells.push(LSTMCell::new(layer_in, hidden_size, bias, s_r, device)?);
            }
        }
        let layer_dropout = Dropout::new(dropout, seed.wrapping_add(999))?;
        Ok(Self {
            input_size,
            hidden_size,
            num_layers,
            bias,
            batch_first,
            dropout,
            bidirectional,
            fwd_cells,
            rev_cells,
            layer_dropout,
            training: true,
        })
    }

    /// Runs the LSTM over `input` and optional `(h_0, c_0)`, returning `(output, (h_n, c_n))`.
    pub fn forward_seq(
        &self,
        input: &Tensor,
        hx: Option<(&Tensor, &Tensor)>,
    ) -> FireResult<(Tensor, (Tensor, Tensor))> {
        let (mut layer_input, unbatched) =
            normalize_rnn_input("LSTM", input, self.input_size, self.batch_first)?;
        let (seq_len, batch_size) = (layer_input.dims()[0], layer_input.dims()[1]);
        let num_dirs = if self.bidirectional { 2 } else { 1 };
        let num_states = self.num_layers * num_dirs;

        let h0 = resolve_hidden_init(
            "LSTM",
            hx.map(|(h, _)| h),
            num_states,
            batch_size,
            self.hidden_size,
            unbatched,
            input.dtype(),
            input.device(),
        )?;
        let c0 = resolve_hidden_init(
            "LSTM",
            hx.map(|(_, c)| c),
            num_states,
            batch_size,
            self.hidden_size,
            unbatched,
            input.dtype(),
            input.device(),
        )?;

        if seq_len == 0 {
            let empty = Tensor::zeros(
                &[0, batch_size, self.hidden_size * num_dirs],
                input.dtype(),
                input.device(),
            )?;
            let (out, h_n) = finalize_rnn_output(empty, h0, self.batch_first, unbatched)?;
            let c_n = if unbatched { c0.squeeze_dim(1)? } else { c0 };
            return Ok((out, (h_n, c_n)));
        }

        let mut final_hs = Vec::with_capacity(num_states);
        let mut final_cs = Vec::with_capacity(num_states);
        for layer in 0..self.num_layers {
            let idx_f = (layer * num_dirs) as isize;
            let mut h_f = h0.select(0, idx_f)?;
            let mut c_f = c0.select(0, idx_f)?;
            let mut fwd_steps = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let x_t = layer_input.select(0, t as isize)?;
                (h_f, c_f) = self.fwd_cells[layer].forward_step(&x_t, Some((&h_f, &c_f)))?;
                fwd_steps.push(h_f.clone());
            }
            let fwd_refs: Vec<&Tensor> = fwd_steps.iter().collect();
            let fwd_out = Tensor::stack(&fwd_refs, 0)?;
            final_hs.push(h_f);
            final_cs.push(c_f);

            let layer_out = if self.bidirectional {
                let idx_r = (layer * num_dirs + 1) as isize;
                let mut h_r = h0.select(0, idx_r)?;
                let mut c_r = c0.select(0, idx_r)?;
                let mut rev_steps = Vec::with_capacity(seq_len);
                for t in (0..seq_len).rev() {
                    let x_t = layer_input.select(0, t as isize)?;
                    (h_r, c_r) = self.rev_cells[layer].forward_step(&x_t, Some((&h_r, &c_r)))?;
                    rev_steps.push(h_r.clone());
                }
                rev_steps.reverse();
                let rev_refs: Vec<&Tensor> = rev_steps.iter().collect();
                let rev_out = Tensor::stack(&rev_refs, 0)?;
                final_hs.push(h_r);
                final_cs.push(c_r);
                Tensor::cat(&[&fwd_out, &rev_out], 2)?
            } else {
                fwd_out
            };

            layer_input = if layer + 1 < self.num_layers && self.dropout > 0.0 {
                self.layer_dropout.forward(&layer_out)?
            } else {
                layer_out
            };
        }

        let h_refs: Vec<&Tensor> = final_hs.iter().collect();
        let c_refs: Vec<&Tensor> = final_cs.iter().collect();
        let h_n_raw = Tensor::stack(&h_refs, 0)?;
        let c_n_raw = Tensor::stack(&c_refs, 0)?;
        let (out, h_n) = finalize_rnn_output(layer_input, h_n_raw, self.batch_first, unbatched)?;
        let c_n = if unbatched {
            c_n_raw.squeeze_dim(1)?
        } else {
            c_n_raw
        };
        Ok((out, (h_n, c_n)))
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for layer in 0..self.num_layers {
            for (name, t) in self.fwd_cells[layer].named_parameters() {
                out.push((format!("{name}_l{layer}"), t));
            }
            if self.bidirectional {
                for (name, t) in self.rev_cells[layer].named_parameters() {
                    out.push((format!("{name}_l{layer}_reverse"), t));
                }
            }
        }
        out
    }
}

impl Module for LSTM {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_seq(x, None)?.0)
    }

    fn parameters(&self) -> Vec<Tensor> {
        LSTM::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        LSTM::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.layer_dropout.train(mode);
        for c in &mut self.fwd_cells {
            c.train(mode);
        }
        for c in &mut self.rev_cells {
            c.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for c in &mut self.fwd_cells {
            c.to_device_dtype(device, dtype)?;
        }
        for c in &mut self.rev_cells {
            c.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

// ============================================================================
// 3. GRUCell & GRU
// ============================================================================

/// GRU cell with exact PyTorch gate order `[r, z, n]` (`3 * hidden_size`) and formula:
/// `gi = x W_ih^T + b_ih`, `gh = h W_hh^T + b_hh`, `r = sigmoid(i_r + h_r)`,
/// `z = sigmoid(i_z + h_z)`, `n = tanh(i_n + r * h_n)`, `h' = (1 - z) * n + z * h`.
#[derive(Debug, Clone)]
pub struct GRUCell {
    pub input_size: usize,
    pub hidden_size: usize,
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Option<Tensor>,
    pub bias_hh: Option<Tensor>,
    training: bool,
}

impl GRUCell {
    /// Creates a `GRUCell` initialized with `U(-1/sqrt(H), 1/sqrt(H))`.
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if input_size == 0 || hidden_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "GRUCell input_size ({input_size}) and hidden_size ({hidden_size}) must be > 0"
            )));
        }
        let mut rng = Generator::new(seed);
        let bound = 1.0 / (hidden_size as f32).sqrt();
        let gates = 3 * hidden_size;
        let weight_ih = init_rnn_param(&[gates, input_size], bound, &mut rng, device)?;
        let weight_hh = init_rnn_param(&[gates, hidden_size], bound, &mut rng, device)?;
        let (bias_ih, bias_hh) = if bias {
            (
                Some(init_rnn_param(&[gates], bound, &mut rng, device)?),
                Some(init_rnn_param(&[gates], bound, &mut rng, device)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            input_size,
            hidden_size,
            weight_ih,
            weight_hh,
            bias_ih,
            bias_hh,
            training: true,
        })
    }

    /// Runs one GRU step on `input` (`[B, I]` or `[I]`) and optional hidden state `hx`.
    pub fn forward_step(&self, input: &Tensor, hx: Option<&Tensor>) -> FireResult<Tensor> {
        let h_prev = match hx {
            Some(h) => h.clone(),
            None => match input.rank() {
                1 => Tensor::zeros(&[self.hidden_size], input.dtype(), input.device())?,
                2 => Tensor::zeros(
                    &[input.dims()[0], self.hidden_size],
                    input.dtype(),
                    input.device(),
                )?,
                r => {
                    return Err(FireError::ShapeMismatch(format!(
                        "GRUCell expects 1D or 2D input, got rank {r}"
                    )));
                }
            },
        };

        let gi = affine_2d_or_1d(input, &self.weight_ih, self.bias_ih.as_ref())?;
        let gh = affine_2d_or_1d(&h_prev, &self.weight_hh, self.bias_hh.as_ref())?;

        let h = self.hidden_size;
        let last = (gi.rank() - 1) as isize;
        let i_r = gi.narrow(last, 0, h)?;
        let i_z = gi.narrow(last, h, h)?;
        let i_n = gi.narrow(last, 2 * h, h)?;

        let h_r = gh.narrow(last, 0, h)?;
        let h_z = gh.narrow(last, h, h)?;
        let h_n = gh.narrow(last, 2 * h, h)?;

        let r = i_r.add(&h_r)?.sigmoid()?;
        let z = i_z.add(&h_z)?.sigmoid()?;
        let n = i_n.add(&r.mul(&h_n)?)?.tanh()?;
        let one = Tensor::full_with_dtype(&[1], 1.0, z.dtype(), z.device())?;
        one.sub(&z)?.mul(&n)?.add(&z.mul(&h_prev)?)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.weight_ih.clone(), self.weight_hh.clone()];
        if let Some(ref b) = self.bias_ih {
            p.push(b.clone());
        }
        if let Some(ref b) = self.bias_hh {
            p.push(b.clone());
        }
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![
            ("weight_ih".to_string(), self.weight_ih.clone()),
            ("weight_hh".to_string(), self.weight_hh.clone()),
        ];
        if let Some(ref b) = self.bias_ih {
            p.push(("bias_ih".to_string(), b.clone()));
        }
        if let Some(ref b) = self.bias_hh {
            p.push(("bias_hh".to_string(), b.clone()));
        }
        p
    }
}

impl Module for GRUCell {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_step(x, None)
    }

    fn parameters(&self) -> Vec<Tensor> {
        GRUCell::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        GRUCell::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight_ih = convert_tensor(&self.weight_ih, device, dtype, true)?;
        self.weight_hh = convert_tensor(&self.weight_hh, device, dtype, true)?;
        if let Some(ref b) = self.bias_ih {
            self.bias_ih = Some(convert_tensor(b, device, dtype, true)?);
        }
        if let Some(ref b) = self.bias_hh {
            self.bias_hh = Some(convert_tensor(b, device, dtype, true)?);
        }
        Ok(())
    }
}

/// Multi-layer (optionally bidirectional) GRU matching `torch.nn.GRU`.
#[derive(Debug, Clone)]
pub struct GRU {
    pub input_size: usize,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub bias: bool,
    pub batch_first: bool,
    pub dropout: f32,
    pub bidirectional: bool,
    pub fwd_cells: Vec<GRUCell>,
    pub rev_cells: Vec<GRUCell>,
    pub(crate) layer_dropout: Dropout,
    training: bool,
}

impl GRU {
    /// Creates a multi-layer `GRU` with exact PyTorch parameter names and `[r, z, n]` gate order.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
        bias: bool,
        batch_first: bool,
        dropout: f32,
        bidirectional: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        validate_rnn_common("GRU", input_size, hidden_size, num_layers, dropout)?;
        let num_dirs = if bidirectional { 2 } else { 1 };
        let mut fwd_cells = Vec::with_capacity(num_layers);
        let mut rev_cells = Vec::with_capacity(if bidirectional { num_layers } else { 0 });
        for layer in 0..num_layers {
            let layer_in = if layer == 0 {
                input_size
            } else {
                hidden_size * num_dirs
            };
            let s_f = seed.wrapping_add((layer as u64).wrapping_mul(17));
            fwd_cells.push(GRUCell::new(layer_in, hidden_size, bias, s_f, device)?);
            if bidirectional {
                let s_r = s_f.wrapping_add(101);
                rev_cells.push(GRUCell::new(layer_in, hidden_size, bias, s_r, device)?);
            }
        }
        let layer_dropout = Dropout::new(dropout, seed.wrapping_add(999))?;
        Ok(Self {
            input_size,
            hidden_size,
            num_layers,
            bias,
            batch_first,
            dropout,
            bidirectional,
            fwd_cells,
            rev_cells,
            layer_dropout,
            training: true,
        })
    }

    /// Runs the GRU over `input` and optional initial hidden state `hx`, returning `(output, h_n)`.
    pub fn forward_seq(&self, input: &Tensor, hx: Option<&Tensor>) -> FireResult<(Tensor, Tensor)> {
        let (mut layer_input, unbatched) =
            normalize_rnn_input("GRU", input, self.input_size, self.batch_first)?;
        let (seq_len, batch_size) = (layer_input.dims()[0], layer_input.dims()[1]);
        let num_dirs = if self.bidirectional { 2 } else { 1 };
        let h0 = resolve_hidden_init(
            "GRU",
            hx,
            self.num_layers * num_dirs,
            batch_size,
            self.hidden_size,
            unbatched,
            input.dtype(),
            input.device(),
        )?;

        if seq_len == 0 {
            let empty = Tensor::zeros(
                &[0, batch_size, self.hidden_size * num_dirs],
                input.dtype(),
                input.device(),
            )?;
            return finalize_rnn_output(empty, h0, self.batch_first, unbatched);
        }

        let mut final_hs = Vec::with_capacity(self.num_layers * num_dirs);
        for layer in 0..self.num_layers {
            let mut h_f = h0.select(0, (layer * num_dirs) as isize)?;
            let mut fwd_steps = Vec::with_capacity(seq_len);
            for t in 0..seq_len {
                let x_t = layer_input.select(0, t as isize)?;
                h_f = self.fwd_cells[layer].forward_step(&x_t, Some(&h_f))?;
                fwd_steps.push(h_f.clone());
            }
            let fwd_refs: Vec<&Tensor> = fwd_steps.iter().collect();
            let fwd_out = Tensor::stack(&fwd_refs, 0)?;
            final_hs.push(h_f);

            let layer_out = if self.bidirectional {
                let mut h_r = h0.select(0, (layer * num_dirs + 1) as isize)?;
                let mut rev_steps = Vec::with_capacity(seq_len);
                for t in (0..seq_len).rev() {
                    let x_t = layer_input.select(0, t as isize)?;
                    h_r = self.rev_cells[layer].forward_step(&x_t, Some(&h_r))?;
                    rev_steps.push(h_r.clone());
                }
                rev_steps.reverse();
                let rev_refs: Vec<&Tensor> = rev_steps.iter().collect();
                let rev_out = Tensor::stack(&rev_refs, 0)?;
                final_hs.push(h_r);
                Tensor::cat(&[&fwd_out, &rev_out], 2)?
            } else {
                fwd_out
            };

            layer_input = if layer + 1 < self.num_layers && self.dropout > 0.0 {
                self.layer_dropout.forward(&layer_out)?
            } else {
                layer_out
            };
        }

        let h_refs: Vec<&Tensor> = final_hs.iter().collect();
        let h_n = Tensor::stack(&h_refs, 0)?;
        finalize_rnn_output(layer_input, h_n, self.batch_first, unbatched)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for layer in 0..self.num_layers {
            for (name, t) in self.fwd_cells[layer].named_parameters() {
                out.push((format!("{name}_l{layer}"), t));
            }
            if self.bidirectional {
                for (name, t) in self.rev_cells[layer].named_parameters() {
                    out.push((format!("{name}_l{layer}_reverse"), t));
                }
            }
        }
        out
    }
}

impl Module for GRU {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_seq(x, None)?.0)
    }

    fn parameters(&self) -> Vec<Tensor> {
        GRU::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        GRU::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.layer_dropout.train(mode);
        for c in &mut self.fwd_cells {
            c.train(mode);
        }
        for c in &mut self.rev_cells {
            c.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for c in &mut self.fwd_cells {
            c.to_device_dtype(device, dtype)?;
        }
        for c in &mut self.rev_cells {
            c.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

// ============================================================================
// 4. MultiheadAttention
// ============================================================================

/// Standard Multi-Head Attention matching `torch.nn.MultiheadAttention`
/// (`in_proj_weight [3*E, E]`, optional `in_proj_bias [3*E]`, `out_proj: Linear`).
#[derive(Debug, Clone)]
pub struct MultiheadAttention {
    pub embed_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub batch_first: bool,
    pub in_proj_weight: Tensor,
    pub in_proj_bias: Option<Tensor>,
    pub out_proj: Linear,
    dropout: Dropout,
    training: bool,
}

impl MultiheadAttention {
    /// Creates a `MultiheadAttention` module with Xavier-uniform projection weights matching PyTorch.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        embed_dim: usize,
        num_heads: usize,
        dropout: f32,
        bias: bool,
        batch_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if embed_dim == 0 || num_heads == 0 || !embed_dim.is_multiple_of(num_heads) {
            return Err(FireError::InvalidArgument(format!(
                "MultiheadAttention requires embed_dim ({embed_dim}) > 0 divisible by num_heads ({num_heads}) > 0"
            )));
        }
        let head_dim = embed_dim / num_heads;
        let mut rng = Generator::new(seed);
        let in_proj_weight = Tensor::zeros(&[3 * embed_dim, embed_dim], DType::F32, device)?
            .with_requires_grad(true);
        if device != Device::Meta {
            xavier_uniform_(&in_proj_weight, 1.0, &mut rng)?;
        }
        let in_proj_bias = if bias {
            Some(Tensor::zeros(&[3 * embed_dim], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        let out_w =
            Tensor::zeros(&[embed_dim, embed_dim], DType::F32, device)?.with_requires_grad(true);
        if device != Device::Meta {
            xavier_uniform_(&out_w, 1.0, &mut rng)?;
        }
        let out_b = if bias {
            Some(Tensor::zeros(&[embed_dim], DType::F32, device)?.with_requires_grad(true))
        } else {
            None
        };
        let out_proj = Linear::from_tensors(out_w, out_b)?;
        let dropout_layer = Dropout::new(dropout, seed.wrapping_add(77))?;

        Ok(Self {
            embed_dim,
            num_heads,
            head_dim,
            batch_first,
            in_proj_weight,
            in_proj_bias,
            out_proj,
            dropout: dropout_layer,
            training: true,
        })
    }

    /// Constructs `MultiheadAttention` from explicit `in_proj_weight`, optional `in_proj_bias`, and `out_proj`.
    pub fn from_parts(
        in_proj_weight: Tensor,
        in_proj_bias: Option<Tensor>,
        out_proj: Linear,
        num_heads: usize,
        dropout: f32,
        batch_first: bool,
        seed: u64,
    ) -> FireResult<Self> {
        let embed_dim = out_proj.in_features();
        if num_heads == 0 || embed_dim == 0 || !embed_dim.is_multiple_of(num_heads) {
            return Err(FireError::InvalidArgument(format!(
                "MultiheadAttention embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads}) > 0"
            )));
        }
        if in_proj_weight.dims() != [3 * embed_dim, embed_dim] {
            return Err(FireError::ShapeMismatch(format!(
                "MultiheadAttention in_proj_weight expected [{}, {embed_dim}], got {}",
                3 * embed_dim,
                in_proj_weight.shape()
            )));
        }
        if let Some(ref b) = in_proj_bias {
            if b.dims() != [3 * embed_dim] {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiheadAttention in_proj_bias expected [{}], got {}",
                    3 * embed_dim,
                    b.shape()
                )));
            }
        }
        Ok(Self {
            embed_dim,
            num_heads,
            head_dim: embed_dim / num_heads,
            batch_first,
            in_proj_weight,
            in_proj_bias,
            out_proj,
            dropout: Dropout::new(dropout, seed)?,
            training: true,
        })
    }

    /// Computes multi-head attention over `(query, key, value)` with optional `key_padding_mask`,
    /// `attn_mask` (Bool `true` = masked, or additive float), `need_weights`, and `is_causal`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_qkv(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        key_padding_mask: Option<&Tensor>,
        attn_mask: Option<&Tensor>,
        need_weights: bool,
        is_causal: bool,
    ) -> FireResult<(Tensor, Option<Tensor>)> {
        let unbatched = match (query.rank(), key.rank(), value.rank()) {
            (2, 2, 2) => true,
            (3, 3, 3) => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiheadAttention expects all 2D or all 3D (q, k, v), got {}, {}, {}",
                    query.shape(),
                    key.shape(),
                    value.shape()
                )));
            }
        };

        let to_ble = |t: &Tensor| -> FireResult<Tensor> {
            if unbatched {
                t.unsqueeze(0)
            } else if self.batch_first {
                Ok(t.clone())
            } else {
                t.transpose(0, 1)?.contiguous()
            }
        };

        let q_ble = to_ble(query)?;
        let k_ble = to_ble(key)?;
        let v_ble = to_ble(value)?;

        let (b, l, eq) = (q_ble.dims()[0], q_ble.dims()[1], q_ble.dims()[2]);
        let (bk, s, ek) = (k_ble.dims()[0], k_ble.dims()[1], k_ble.dims()[2]);
        let (bv, sv, ev) = (v_ble.dims()[0], v_ble.dims()[1], v_ble.dims()[2]);
        if b != bk
            || b != bv
            || s != sv
            || eq != self.embed_dim
            || ek != self.embed_dim
            || ev != self.embed_dim
        {
            return Err(FireError::ShapeMismatch(format!(
                "MultiheadAttention incompatible shapes q={}, k={}, v={} for embed_dim={}",
                q_ble.shape(),
                k_ble.shape(),
                v_ble.shape(),
                self.embed_dim
            )));
        }

        let e = self.embed_dim;
        let h = self.num_heads;
        let d = self.head_dim;

        let w_q = self.in_proj_weight.narrow(0, 0, e)?;
        let w_k = self.in_proj_weight.narrow(0, e, e)?;
        let w_v = self.in_proj_weight.narrow(0, 2 * e, e)?;
        let (b_q, b_k, b_v) = match &self.in_proj_bias {
            Some(bias) => (
                Some(bias.narrow(0, 0, e)?),
                Some(bias.narrow(0, e, e)?),
                Some(bias.narrow(0, 2 * e, e)?),
            ),
            None => (None, None, None),
        };

        let q_proj = affine_2d_or_1d(&q_ble, &w_q, b_q.as_ref())?
            .reshape(&[b, l, h, d])?
            .transpose(1, 2)?;
        let k_proj = affine_2d_or_1d(&k_ble, &w_k, b_k.as_ref())?
            .reshape(&[b, s, h, d])?
            .transpose(1, 2)?;
        let v_proj = affine_2d_or_1d(&v_ble, &w_v, b_v.as_ref())?
            .reshape(&[b, s, h, d])?
            .transpose(1, 2)?;

        let scale = Tensor::full_with_dtype(
            &[1],
            1.0 / (d as f64).sqrt(),
            q_proj.dtype(),
            q_proj.device(),
        )?;
        let mut scores = q_proj.matmul(&k_proj.transpose(-2, -1)?)?.mul(&scale)?;

        if is_causal && l > 0 && s > 0 && scores.device() != Device::Meta {
            let mut mask_vals = Vec::with_capacity(l * s);
            for i in 0..l {
                for j in 0..s {
                    mask_vals.push(j > i);
                }
            }
            let causal = Tensor::from_bool(&mask_vals, &[1, 1, l, s], scores.device())?;
            scores = scores.masked_fill(&causal, f64::NEG_INFINITY)?;
        }

        if let Some(am) = attn_mask {
            let am_4d = match am.rank() {
                2 => {
                    if am.dims() != [l, s] {
                        return Err(FireError::ShapeMismatch(format!(
                            "MultiheadAttention 2D attn_mask expected [{l}, {s}], got {}",
                            am.shape()
                        )));
                    }
                    am.reshape(&[1, 1, l, s])?
                }
                3 => {
                    if am.dims() != [b * h, l, s] {
                        return Err(FireError::ShapeMismatch(format!(
                            "MultiheadAttention 3D attn_mask expected [{}, {l}, {s}], got {}",
                            b * h,
                            am.shape()
                        )));
                    }
                    am.reshape(&[b, h, l, s])?
                }
                4 => am.clone(),
                r => {
                    return Err(FireError::ShapeMismatch(format!(
                        "MultiheadAttention attn_mask must be 2D, 3D, or 4D, got rank {r}"
                    )));
                }
            };
            if am_4d.dtype() == DType::Bool {
                scores = scores.masked_fill(&am_4d, f64::NEG_INFINITY)?;
            } else if am_4d.dtype().is_floating_point() {
                let am_cast = if am_4d.dtype() == scores.dtype() {
                    am_4d
                } else {
                    am_4d.to_dtype(scores.dtype())?
                };
                scores = scores.add(&am_cast)?;
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "MultiheadAttention attn_mask must be Bool or float, got {}",
                    am_4d.dtype()
                )));
            }
        }

        if let Some(kpm) = key_padding_mask {
            let kpm_4d = if unbatched && kpm.rank() == 1 {
                if kpm.dims() != [s] {
                    return Err(FireError::ShapeMismatch(format!(
                        "MultiheadAttention unbatched key_padding_mask expected [{s}], got {}",
                        kpm.shape()
                    )));
                }
                kpm.reshape(&[1, 1, 1, s])?
            } else if kpm.rank() == 2 && kpm.dims() == [b, s] {
                kpm.reshape(&[b, 1, 1, s])?
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "MultiheadAttention key_padding_mask expected [{b}, {s}], got {}",
                    kpm.shape()
                )));
            };
            if kpm_4d.dtype() == DType::Bool {
                scores = scores.masked_fill(&kpm_4d, f64::NEG_INFINITY)?;
            } else if kpm_4d.dtype().is_floating_point() {
                let kpm_cast = if kpm_4d.dtype() == scores.dtype() {
                    kpm_4d
                } else {
                    kpm_4d.to_dtype(scores.dtype())?
                };
                scores = scores.add(&kpm_cast)?;
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "MultiheadAttention key_padding_mask must be Bool or float, got {}",
                    kpm_4d.dtype()
                )));
            }
        }

        let attn_probs = scores.softmax(-1)?;
        let attn_dropped = self.dropout.forward(&attn_probs)?;
        let ctx = attn_dropped
            .matmul(&v_proj)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape(&[b, l, e])?;
        let out_ble = self.out_proj.forward(&ctx)?;

        let out = if unbatched {
            out_ble.squeeze_dim(0)?
        } else if self.batch_first {
            out_ble
        } else {
            out_ble.transpose(0, 1)?.contiguous()?
        };

        let weights = if need_weights {
            let avg = attn_dropped.mean_dim(1, false)?;
            Some(if unbatched { avg.squeeze_dim(0)? } else { avg })
        } else {
            None
        };
        Ok((out, weights))
    }

    /// Self-attention convenience method `(x, x, x)`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_qkv(x, x, x, None, None, false, false)?.0)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        let mut p = vec![self.in_proj_weight.clone()];
        if let Some(ref b) = self.in_proj_bias {
            p.push(b.clone());
        }
        p.extend(self.out_proj.parameters());
        p
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut p = vec![("in_proj_weight".to_string(), self.in_proj_weight.clone())];
        if let Some(ref b) = self.in_proj_bias {
            p.push(("in_proj_bias".to_string(), b.clone()));
        }
        for (name, t) in self.out_proj.named_parameters() {
            p.push((format!("out_proj.{name}"), t));
        }
        p
    }
}

impl Module for MultiheadAttention {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MultiheadAttention::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        MultiheadAttention::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        MultiheadAttention::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.out_proj.train(mode);
        self.dropout.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.in_proj_weight = convert_tensor(&self.in_proj_weight, device, dtype, true)?;
        if let Some(ref b) = self.in_proj_bias {
            self.in_proj_bias = Some(convert_tensor(b, device, dtype, true)?);
        }
        self.out_proj.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

// ============================================================================
// 5. TransformerEncoderLayer & TransformerEncoder
// ============================================================================

/// Feed-forward activation choice for standard Transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TransformerActivation {
    #[default]
    Relu,
    Gelu,
}

impl TransformerActivation {
    fn apply(self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Relu => x.relu(),
            Self::Gelu => x.gelu(),
        }
    }
}

/// Standard Transformer encoder layer matching `torch.nn.TransformerEncoderLayer`.
#[derive(Debug, Clone)]
pub struct TransformerEncoderLayer {
    pub self_attn: MultiheadAttention,
    pub linear1: Linear,
    pub dropout: Dropout,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub dropout1: Dropout,
    pub dropout2: Dropout,
    pub activation: TransformerActivation,
    pub norm_first: bool,
    pub batch_first: bool,
    training: bool,
}

impl TransformerEncoderLayer {
    /// Creates a `TransformerEncoderLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        nhead: usize,
        dim_feedforward: usize,
        dropout: f32,
        activation: TransformerActivation,
        layer_norm_eps: f32,
        batch_first: bool,
        norm_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let self_attn =
            MultiheadAttention::new(d_model, nhead, dropout, true, batch_first, seed, device)?;
        let linear1 = Linear::new(d_model, dim_feedforward, true, seed.wrapping_add(1), device)?;
        let linear2 = Linear::new(dim_feedforward, d_model, true, seed.wrapping_add(2), device)?;
        let norm1 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let norm2 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let dp = Dropout::new(dropout, seed.wrapping_add(3))?;
        let dropout1 = Dropout::new(dropout, seed.wrapping_add(4))?;
        let dropout2 = Dropout::new(dropout, seed.wrapping_add(5))?;
        Ok(Self {
            self_attn,
            linear1,
            dropout: dp,
            linear2,
            norm1,
            norm2,
            dropout1,
            dropout2,
            activation,
            norm_first,
            batch_first,
            training: true,
        })
    }

    fn sa_block(
        &self,
        x: &Tensor,
        src_mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        is_causal: bool,
    ) -> FireResult<Tensor> {
        let (attn, _) = self.self_attn.forward_qkv(
            x,
            x,
            x,
            src_key_padding_mask,
            src_mask,
            false,
            is_causal,
        )?;
        self.dropout1.forward(&attn)
    }

    fn ff_block(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.activation.apply(&self.linear1.forward(x)?)?;
        let h = self.dropout.forward(&h)?;
        let out = self.linear2.forward(&h)?;
        self.dropout2.forward(&out)
    }

    /// Runs the encoder layer on `src` with optional `src_mask`, `src_key_padding_mask`, and `is_causal`.
    pub fn forward_src(
        &self,
        src: &Tensor,
        src_mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        is_causal: bool,
    ) -> FireResult<Tensor> {
        if self.norm_first {
            let x = src.add(&self.sa_block(
                &self.norm1.forward(src)?,
                src_mask,
                src_key_padding_mask,
                is_causal,
            )?)?;
            x.add(&self.ff_block(&self.norm2.forward(&x)?)?)
        } else {
            let x = self.norm1.forward(&src.add(&self.sa_block(
                src,
                src_mask,
                src_key_padding_mask,
                is_causal,
            )?)?)?;
            self.norm2.forward(&x.add(&self.ff_block(&x)?)?)
        }
    }

    pub fn forward(&self, src: &Tensor) -> FireResult<Tensor> {
        self.forward_src(src, None, None, false)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, t) in self.self_attn.named_parameters() {
            out.push((format!("self_attn.{name}"), t));
        }
        for (name, t) in self.linear1.named_parameters() {
            out.push((format!("linear1.{name}"), t));
        }
        for (name, t) in self.linear2.named_parameters() {
            out.push((format!("linear2.{name}"), t));
        }
        for (name, t) in self.norm1.named_parameters() {
            out.push((format!("norm1.{name}"), t));
        }
        for (name, t) in self.norm2.named_parameters() {
            out.push((format!("norm2.{name}"), t));
        }
        out
    }
}

impl Module for TransformerEncoderLayer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        TransformerEncoderLayer::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerEncoderLayer::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerEncoderLayer::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.self_attn.train(mode);
        self.linear1.train(mode);
        self.linear2.train(mode);
        self.norm1.train(mode);
        self.norm2.train(mode);
        self.dropout.train(mode);
        self.dropout1.train(mode);
        self.dropout2.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.self_attn.to_device_dtype(device, dtype)?;
        self.linear1.to_device_dtype(device, dtype)?;
        self.linear2.to_device_dtype(device, dtype)?;
        self.norm1.to_device_dtype(device, dtype)?;
        self.norm2.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

/// Stack of [`TransformerEncoderLayer`]s with optional final [`LayerNorm`], matching
/// `torch.nn.TransformerEncoder`.
#[derive(Debug, Clone)]
pub struct TransformerEncoder {
    pub layers: Vec<TransformerEncoderLayer>,
    pub norm: Option<LayerNorm>,
    training: bool,
}

impl TransformerEncoder {
    /// Creates a `TransformerEncoder` from explicit `layers` and optional final `norm`.
    pub fn new(layers: Vec<TransformerEncoderLayer>, norm: Option<LayerNorm>) -> Self {
        Self {
            layers,
            norm,
            training: true,
        }
    }

    /// Runs all encoder layers sequentially followed by optional `norm`.
    pub fn forward_src(
        &self,
        src: &Tensor,
        mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        is_causal: bool,
    ) -> FireResult<Tensor> {
        let mut out = src.clone();
        for layer in &self.layers {
            out = layer.forward_src(&out, mask, src_key_padding_mask, is_causal)?;
        }
        if let Some(ref n) = self.norm {
            out = n.forward(&out)?;
        }
        Ok(out)
    }

    pub fn forward(&self, src: &Tensor) -> FireResult<Tensor> {
        self.forward_src(src, None, None, false)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, t) in layer.named_parameters() {
                out.push((format!("layers.{i}.{name}"), t));
            }
        }
        if let Some(ref n) = self.norm {
            for (name, t) in n.named_parameters() {
                out.push((format!("norm.{name}"), t));
            }
        }
        out
    }
}

impl Module for TransformerEncoder {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        TransformerEncoder::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerEncoder::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerEncoder::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        for layer in &mut self.layers {
            layer.train(mode);
        }
        if let Some(ref mut n) = self.norm {
            n.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for layer in &mut self.layers {
            layer.to_device_dtype(device, dtype)?;
        }
        if let Some(ref mut n) = self.norm {
            n.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

// ============================================================================
// 6. TransformerDecoderLayer & TransformerDecoder
// ============================================================================

/// Standard Transformer decoder layer (self-attention + cross-attention + FFN) matching
/// `torch.nn.TransformerDecoderLayer`.
#[derive(Debug, Clone)]
pub struct TransformerDecoderLayer {
    pub self_attn: MultiheadAttention,
    pub multihead_attn: MultiheadAttention,
    pub linear1: Linear,
    pub dropout: Dropout,
    pub linear2: Linear,
    pub norm1: LayerNorm,
    pub norm2: LayerNorm,
    pub norm3: LayerNorm,
    pub dropout1: Dropout,
    pub dropout2: Dropout,
    pub dropout3: Dropout,
    pub activation: TransformerActivation,
    pub norm_first: bool,
    pub batch_first: bool,
    training: bool,
}

impl TransformerDecoderLayer {
    /// Creates a `TransformerDecoderLayer`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        nhead: usize,
        dim_feedforward: usize,
        dropout: f32,
        activation: TransformerActivation,
        layer_norm_eps: f32,
        batch_first: bool,
        norm_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let self_attn =
            MultiheadAttention::new(d_model, nhead, dropout, true, batch_first, seed, device)?;
        let multihead_attn = MultiheadAttention::new(
            d_model,
            nhead,
            dropout,
            true,
            batch_first,
            seed.wrapping_add(1),
            device,
        )?;
        let linear1 = Linear::new(d_model, dim_feedforward, true, seed.wrapping_add(2), device)?;
        let linear2 = Linear::new(dim_feedforward, d_model, true, seed.wrapping_add(3), device)?;
        let norm1 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let norm2 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let norm3 = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let dp = Dropout::new(dropout, seed.wrapping_add(4))?;
        let dropout1 = Dropout::new(dropout, seed.wrapping_add(5))?;
        let dropout2 = Dropout::new(dropout, seed.wrapping_add(6))?;
        let dropout3 = Dropout::new(dropout, seed.wrapping_add(7))?;
        Ok(Self {
            self_attn,
            multihead_attn,
            linear1,
            dropout: dp,
            linear2,
            norm1,
            norm2,
            norm3,
            dropout1,
            dropout2,
            dropout3,
            activation,
            norm_first,
            batch_first,
            training: true,
        })
    }

    fn sa_block(
        &self,
        x: &Tensor,
        tgt_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        tgt_is_causal: bool,
    ) -> FireResult<Tensor> {
        let (attn, _) = self.self_attn.forward_qkv(
            x,
            x,
            x,
            tgt_key_padding_mask,
            tgt_mask,
            false,
            tgt_is_causal,
        )?;
        self.dropout1.forward(&attn)
    }

    fn mha_block(
        &self,
        x: &Tensor,
        memory: &Tensor,
        memory_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        let (attn, _) = self.multihead_attn.forward_qkv(
            x,
            memory,
            memory,
            memory_key_padding_mask,
            memory_mask,
            false,
            memory_is_causal,
        )?;
        self.dropout2.forward(&attn)
    }

    fn ff_block(&self, x: &Tensor) -> FireResult<Tensor> {
        let h = self.activation.apply(&self.linear1.forward(x)?)?;
        let h = self.dropout.forward(&h)?;
        let out = self.linear2.forward(&h)?;
        self.dropout3.forward(&out)
    }

    /// Runs the decoder layer on `(tgt, memory)` with self-attention, cross-attention, and FFN.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tgt_memory(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        tgt_mask: Option<&Tensor>,
        memory_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        tgt_is_causal: bool,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        if self.norm_first {
            let x = tgt.add(&self.sa_block(
                &self.norm1.forward(tgt)?,
                tgt_mask,
                tgt_key_padding_mask,
                tgt_is_causal,
            )?)?;
            let x = x.add(&self.mha_block(
                &self.norm2.forward(&x)?,
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
            )?)?;
            x.add(&self.ff_block(&self.norm3.forward(&x)?)?)
        } else {
            let x = self.norm1.forward(&tgt.add(&self.sa_block(
                tgt,
                tgt_mask,
                tgt_key_padding_mask,
                tgt_is_causal,
            )?)?)?;
            let x = self.norm2.forward(&x.add(&self.mha_block(
                &x,
                memory,
                memory_mask,
                memory_key_padding_mask,
                memory_is_causal,
            )?)?)?;
            self.norm3.forward(&x.add(&self.ff_block(&x)?)?)
        }
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, t) in self.self_attn.named_parameters() {
            out.push((format!("self_attn.{name}"), t));
        }
        for (name, t) in self.multihead_attn.named_parameters() {
            out.push((format!("multihead_attn.{name}"), t));
        }
        for (name, t) in self.linear1.named_parameters() {
            out.push((format!("linear1.{name}"), t));
        }
        for (name, t) in self.linear2.named_parameters() {
            out.push((format!("linear2.{name}"), t));
        }
        for (name, t) in self.norm1.named_parameters() {
            out.push((format!("norm1.{name}"), t));
        }
        for (name, t) in self.norm2.named_parameters() {
            out.push((format!("norm2.{name}"), t));
        }
        for (name, t) in self.norm3.named_parameters() {
            out.push((format!("norm3.{name}"), t));
        }
        out
    }
}

impl Module for TransformerDecoderLayer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_tgt_memory(x, x, None, None, None, None, false, false)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerDecoderLayer::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerDecoderLayer::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.self_attn.train(mode);
        self.multihead_attn.train(mode);
        self.linear1.train(mode);
        self.linear2.train(mode);
        self.norm1.train(mode);
        self.norm2.train(mode);
        self.norm3.train(mode);
        self.dropout.train(mode);
        self.dropout1.train(mode);
        self.dropout2.train(mode);
        self.dropout3.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.self_attn.to_device_dtype(device, dtype)?;
        self.multihead_attn.to_device_dtype(device, dtype)?;
        self.linear1.to_device_dtype(device, dtype)?;
        self.linear2.to_device_dtype(device, dtype)?;
        self.norm1.to_device_dtype(device, dtype)?;
        self.norm2.to_device_dtype(device, dtype)?;
        self.norm3.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

/// Stack of [`TransformerDecoderLayer`]s with optional final [`LayerNorm`], matching
/// `torch.nn.TransformerDecoder`.
#[derive(Debug, Clone)]
pub struct TransformerDecoder {
    pub layers: Vec<TransformerDecoderLayer>,
    pub norm: Option<LayerNorm>,
    training: bool,
}

impl TransformerDecoder {
    /// Creates a `TransformerDecoder` from explicit `layers` and optional final `norm`.
    pub fn new(layers: Vec<TransformerDecoderLayer>, norm: Option<LayerNorm>) -> Self {
        Self {
            layers,
            norm,
            training: true,
        }
    }

    /// Runs all decoder layers sequentially on `(tgt, memory)` followed by optional `norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_tgt_memory(
        &self,
        tgt: &Tensor,
        memory: &Tensor,
        tgt_mask: Option<&Tensor>,
        memory_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        tgt_is_causal: bool,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        let mut out = tgt.clone();
        for layer in &self.layers {
            out = layer.forward_tgt_memory(
                &out,
                memory,
                tgt_mask,
                memory_mask,
                tgt_key_padding_mask,
                memory_key_padding_mask,
                tgt_is_causal,
                memory_is_causal,
            )?;
        }
        if let Some(ref n) = self.norm {
            out = n.forward(&out)?;
        }
        Ok(out)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (i, layer) in self.layers.iter().enumerate() {
            for (name, t) in layer.named_parameters() {
                out.push((format!("layers.{i}.{name}"), t));
            }
        }
        if let Some(ref n) = self.norm {
            for (name, t) in n.named_parameters() {
                out.push((format!("norm.{name}"), t));
            }
        }
        out
    }
}

impl Module for TransformerDecoder {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_tgt_memory(x, x, None, None, None, None, false, false)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerDecoder::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerDecoder::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        for layer in &mut self.layers {
            layer.train(mode);
        }
        if let Some(ref mut n) = self.norm {
            n.train(mode);
        }
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        for layer in &mut self.layers {
            layer.to_device_dtype(device, dtype)?;
        }
        if let Some(ref mut n) = self.norm {
            n.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}

// ============================================================================
// 7. Transformer (Full Encoder-Decoder)
// ============================================================================

/// Full encoder-decoder Transformer matching `torch.nn.Transformer`.
#[derive(Debug, Clone)]
pub struct Transformer {
    pub encoder: TransformerEncoder,
    pub decoder: TransformerDecoder,
    pub d_model: usize,
    pub nhead: usize,
    pub batch_first: bool,
    training: bool,
}

impl Transformer {
    /// Creates a full encoder-decoder `Transformer` with `num_encoder_layers` and `num_decoder_layers`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        d_model: usize,
        nhead: usize,
        num_encoder_layers: usize,
        num_decoder_layers: usize,
        dim_feedforward: usize,
        dropout: f32,
        activation: TransformerActivation,
        layer_norm_eps: f32,
        batch_first: bool,
        norm_first: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        let mut enc_layers = Vec::with_capacity(num_encoder_layers);
        for i in 0..num_encoder_layers {
            enc_layers.push(TransformerEncoderLayer::new(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                layer_norm_eps,
                batch_first,
                norm_first,
                seed.wrapping_add((i as u64).wrapping_mul(31)),
                device,
            )?);
        }
        let enc_norm = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let encoder = TransformerEncoder::new(enc_layers, Some(enc_norm));

        let mut dec_layers = Vec::with_capacity(num_decoder_layers);
        let dec_base = seed.wrapping_add(10_000);
        for i in 0..num_decoder_layers {
            dec_layers.push(TransformerDecoderLayer::new(
                d_model,
                nhead,
                dim_feedforward,
                dropout,
                activation,
                layer_norm_eps,
                batch_first,
                norm_first,
                dec_base.wrapping_add((i as u64).wrapping_mul(31)),
                device,
            )?);
        }
        let dec_norm = LayerNorm::new(d_model, layer_norm_eps, device)?;
        let decoder = TransformerDecoder::new(dec_layers, Some(dec_norm));

        Ok(Self {
            encoder,
            decoder,
            d_model,
            nhead,
            batch_first,
            training: true,
        })
    }

    /// Constructs a `Transformer` from explicit encoder and decoder stacks.
    pub fn from_parts(
        encoder: TransformerEncoder,
        decoder: TransformerDecoder,
        d_model: usize,
        nhead: usize,
        batch_first: bool,
    ) -> FireResult<Self> {
        if d_model == 0 || nhead == 0 || !d_model.is_multiple_of(nhead) {
            return Err(FireError::InvalidArgument(format!(
                "Transformer requires d_model ({d_model}) > 0 divisible by nhead ({nhead}) > 0"
            )));
        }
        Ok(Self {
            encoder,
            decoder,
            d_model,
            nhead,
            batch_first,
            training: true,
        })
    }

    /// Generates an additive `[sz, sz]` causal attention mask (`0.0` for `j <= i`, `-inf` for `j > i`)
    /// matching `torch.nn.Transformer.generate_square_subsequent_mask`.
    pub fn generate_square_subsequent_mask(
        sz: usize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Tensor> {
        Tensor::full_with_dtype(&[sz, sz], f64::NEG_INFINITY, dtype, device)?.triu(1)
    }

    /// Runs the full encoder-decoder forward pass `decoder(tgt, encoder(src))`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_src_tgt(
        &self,
        src: &Tensor,
        tgt: &Tensor,
        src_mask: Option<&Tensor>,
        tgt_mask: Option<&Tensor>,
        memory_mask: Option<&Tensor>,
        src_key_padding_mask: Option<&Tensor>,
        tgt_key_padding_mask: Option<&Tensor>,
        memory_key_padding_mask: Option<&Tensor>,
        src_is_causal: bool,
        tgt_is_causal: bool,
        memory_is_causal: bool,
    ) -> FireResult<Tensor> {
        if src.rank() != tgt.rank() || (src.rank() != 2 && src.rank() != 3) {
            return Err(FireError::ShapeMismatch(format!(
                "Transformer expects matching 2D or 3D src and tgt, got {} and {}",
                src.shape(),
                tgt.shape()
            )));
        }
        let feat_dim = src.rank() - 1;
        if src.dims()[feat_dim] != self.d_model || tgt.dims()[feat_dim] != self.d_model {
            return Err(FireError::ShapeMismatch(format!(
                "Transformer feature dim must equal d_model={}, got src={} and tgt={}",
                self.d_model,
                src.shape(),
                tgt.shape()
            )));
        }
        if src.rank() == 3 {
            let batch_dim = if self.batch_first { 0 } else { 1 };
            if src.dims()[batch_dim] != tgt.dims()[batch_dim] {
                return Err(FireError::ShapeMismatch(format!(
                    "Transformer batch size mismatch: src={} vs tgt={}",
                    src.shape(),
                    tgt.shape()
                )));
            }
        }
        let memory =
            self.encoder
                .forward_src(src, src_mask, src_key_padding_mask, src_is_causal)?;
        self.decoder.forward_tgt_memory(
            tgt,
            &memory,
            tgt_mask,
            memory_mask,
            tgt_key_padding_mask,
            memory_key_padding_mask,
            tgt_is_causal,
            memory_is_causal,
        )
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        self.named_parameters()
            .into_iter()
            .map(|(_, t)| t)
            .collect()
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, t) in self.encoder.named_parameters() {
            out.push((format!("encoder.{name}"), t));
        }
        for (name, t) in self.decoder.named_parameters() {
            out.push((format!("decoder.{name}"), t));
        }
        out
    }
}

impl Module for Transformer {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_src_tgt(
            x, x, None, None, None, None, None, None, false, false, false,
        )
    }

    fn parameters(&self) -> Vec<Tensor> {
        Transformer::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Transformer::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
        self.encoder.train(mode);
        self.decoder.train(mode);
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.encoder.to_device_dtype(device, dtype)?;
        self.decoder.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireResult};

    use super::*;
    use crate::module::Module;

    fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
        assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn gru_cell_exact_pytorch_formula_and_bidirectional_gru_names() -> FireResult<()> {
        // Explicit scalar hand-verification of PyTorch GRU formula:
        // H=1, I=1, x=0.5, h=0.25
        // W_ih=[0.4, -0.2, 0.8], b_ih=[0.1, 0.2, -0.3]
        // W_hh=[-0.5, 0.6, 0.3], b_hh=[0.05, -0.1, 0.4]
        let mut cell = GRUCell::new(1, 1, true, 1, Device::Cpu)?;
        cell.weight_ih =
            Tensor::from_f32(&[0.4, -0.2, 0.8], &[3, 1], Device::Cpu)?.with_requires_grad(true);
        cell.weight_hh =
            Tensor::from_f32(&[-0.5, 0.6, 0.3], &[3, 1], Device::Cpu)?.with_requires_grad(true);
        cell.bias_ih =
            Some(Tensor::from_f32(&[0.1, 0.2, -0.3], &[3], Device::Cpu)?.with_requires_grad(true));
        cell.bias_hh =
            Some(Tensor::from_f32(&[0.05, -0.1, 0.4], &[3], Device::Cpu)?.with_requires_grad(true));

        let x = Tensor::from_f32(&[0.5], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let h = Tensor::from_f32(&[0.25], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let hy = cell.forward_step(&x, Some(&h))?;

        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let i_r = 0.5 * 0.4 + 0.1;
        let i_z = 0.5 * -0.2 + 0.2;
        let i_n = 0.5 * 0.8 - 0.3;
        let h_r = 0.25 * -0.5 + 0.05;
        let h_z = 0.25 * 0.6 - 0.1;
        let h_n = 0.25 * 0.3 + 0.4;
        let r = sigmoid(i_r + h_r);
        let z = sigmoid(i_z + h_z);
        let n = (i_n + r * h_n).tanh();
        let exp_hy = (1.0 - z) * n + z * 0.25;
        assert!((hy.item_f32()? - exp_hy).abs() < 1e-6);

        hy.backward()?;
        assert!(x.grad().is_some() && h.grad().is_some() && cell.weight_ih.grad().is_some());

        // 2-layer bidirectional GRU parameter names + forward/backward + state_dict + to_device_dtype
        let mut gru = GRU::new(4, 3, 2, true, true, 0.0, true, 5, Device::Cpu)?;
        let names: Vec<String> = gru.named_parameters().into_iter().map(|(k, _)| k).collect();
        assert_eq!(names.len(), 16);
        assert!(names.contains(&"weight_ih_l0".to_string()));
        assert!(names.contains(&"weight_hh_l0_reverse".to_string()));
        assert!(names.contains(&"bias_hh_l1_reverse".to_string()));

        let seq =
            Tensor::deterministic_sin(&[2, 5, 4], 1.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let (out, h_n) = gru.forward_seq(&seq, None)?;
        assert_eq!(out.dims(), &[2, 5, 6]);
        assert_eq!(h_n.dims(), &[4, 2, 3]);
        out.sum_dims(&[], false)?
            .add(&h_n.sum_dims(&[], false)?)?
            .backward()?;
        assert!(seq.grad().is_some());
        for p in gru.parameters() {
            assert!(p.grad().is_some());
        }

        let sd = gru.state_dict();
        let mut gru2 = GRU::new(4, 3, 2, true, true, 0.0, true, 99, Device::Cpu)?;
        gru2.load_state_dict(&sd, true)?;
        let (out2, _) = gru2.forward_seq(&seq.detach(), None)?;
        assert_close("gru.sd", &out2.to_f32_vec()?, &out.to_f32_vec()?, 1e-6);

        gru.to_device_dtype(None, Some(DType::F64))?;
        assert_eq!(gru.fwd_cells[0].weight_ih.dtype(), DType::F64);
        Ok(())
    }

    #[test]
    fn rnn_and_lstm_gate_order_bidirectional_and_gradients() -> FireResult<()> {
        // Explicit LSTM gate-order [i, f, g, o] check
        let mut lcell = LSTMCell::new(1, 1, true, 2, Device::Cpu)?;
        lcell.weight_ih = Tensor::from_f32(&[0.5, -0.3, 0.7, 0.2], &[4, 1], Device::Cpu)?
            .with_requires_grad(true);
        lcell.weight_hh = Tensor::from_f32(&[0.1, 0.4, -0.2, 0.6], &[4, 1], Device::Cpu)?
            .with_requires_grad(true);
        lcell.bias_ih = Some(
            Tensor::from_f32(&[0.1, 0.2, -0.1, 0.3], &[4], Device::Cpu)?.with_requires_grad(true),
        );
        lcell.bias_hh = Some(
            Tensor::from_f32(&[-0.05, 0.15, 0.05, -0.1], &[4], Device::Cpu)?
                .with_requires_grad(true),
        );
        let x = Tensor::from_f32(&[1.0], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let h = Tensor::from_f32(&[0.5], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let c = Tensor::from_f32(&[-0.4], &[1, 1], Device::Cpu)?.with_requires_grad(true);
        let (hy, cy) = lcell.forward_step(&x, Some((&h, &c)))?;

        let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
        let gi = sigmoid(0.5 + 0.05 + 0.1 - 0.05);
        let gf = sigmoid(-0.3 + 0.2 + 0.2 + 0.15);
        let gg = (0.7 - 0.1 - 0.1 + 0.05f32).tanh();
        let go = sigmoid(0.2 + 0.3 + 0.3 - 0.1);
        let exp_c = gf * -0.4 + gi * gg;
        let exp_h = go * exp_c.tanh();
        assert!((cy.item_f32()? - exp_c).abs() < 1e-6);
        assert!((hy.item_f32()? - exp_h).abs() < 1e-6);
        hy.add(&cy)?.backward()?;
        assert!(x.grad().is_some() && h.grad().is_some() && c.grad().is_some());

        // Bidirectional 2-layer LSTM
        let lstm = LSTM::new(3, 4, 2, true, false, 0.0, true, 7, Device::Cpu)?;
        assert_eq!(lstm.named_parameters().len(), 16);
        let inp =
            Tensor::deterministic_sin(&[4, 2, 3], 2.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let (out, (hn, cn)) = lstm.forward_seq(&inp, None)?;
        assert_eq!(out.dims(), &[4, 2, 8]);
        assert_eq!(hn.dims(), &[4, 2, 4]);
        assert_eq!(cn.dims(), &[4, 2, 4]);
        out.sum_dims(&[], false)?
            .add(&hn.sum_dims(&[], false)?)?
            .add(&cn.sum_dims(&[], false)?)?
            .backward()?;
        assert!(inp.grad().is_some());

        // Bidirectional RNN with ReLU
        let rnn = RNN::new(
            3,
            5,
            2,
            RNNNonlinearity::Relu,
            false,
            true,
            0.0,
            true,
            9,
            Device::Cpu,
        )?;
        assert_eq!(rnn.named_parameters().len(), 8);
        let inp_bf =
            Tensor::deterministic_sin(&[2, 4, 3], 3.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let (r_out, r_hn) = rnn.forward_seq(&inp_bf, None)?;
        assert_eq!(r_out.dims(), &[2, 4, 10]);
        assert_eq!(r_hn.dims(), &[4, 2, 5]);
        r_out.sum_dims(&[], false)?.backward()?;
        assert!(inp_bf.grad().is_some());
        Ok(())
    }

    #[test]
    fn multihead_attention_and_full_transformer_encoder_decoder() -> FireResult<()> {
        // MultiheadAttention: causal mask, key_padding_mask, need_weights, parameter names
        let mha = MultiheadAttention::new(8, 2, 0.0, true, true, 13, Device::Cpu)?;
        let mha_names: Vec<String> = mha.named_parameters().into_iter().map(|(k, _)| k).collect();
        assert_eq!(
            mha_names,
            vec![
                "in_proj_weight",
                "in_proj_bias",
                "out_proj.weight",
                "out_proj.bias"
            ]
        );
        assert_eq!(mha.in_proj_weight.dims(), &[24, 8]);

        let q =
            Tensor::deterministic_sin(&[2, 4, 8], 4.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let kpm = Tensor::from_bool(
            &[false, false, false, true, false, false, true, true],
            &[2, 4],
            Device::Cpu,
        )?;
        let (out, weights) = mha.forward_qkv(&q, &q, &q, Some(&kpm), None, true, true)?;
        assert_eq!(out.dims(), &[2, 4, 8]);
        let w = weights.expect("attn_weights");
        assert_eq!(w.dims(), &[2, 4, 4]);
        // Row sums of attention weights must equal 1.0, and masked key positions must be 0.0
        let wv = w.to_f32_vec()?;
        assert!(wv[3].abs() < 1e-6); // batch 0, query 0, padded key col 3
        assert!(wv[1].abs() < 1e-6); // batch 0, query 0, causal future col 1
        assert!((wv[0] - 1.0).abs() < 1e-5); // batch 0, query 0 attends solely to key 0
        out.sum_dims(&[], false)?.backward()?;
        assert!(q.grad().is_some() && mha.in_proj_weight.grad().is_some());

        // Full Transformer (encoder + decoder, pre-norm & post-norm, generate_square_subsequent_mask)
        let mut tr = Transformer::new(
            8,
            2,
            2,
            2,
            16,
            0.0,
            TransformerActivation::Gelu,
            1e-5,
            true,
            true,
            19,
            Device::Cpu,
        )?;
        let src =
            Tensor::deterministic_sin(&[2, 5, 8], 5.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let tgt =
            Tensor::deterministic_sin(&[2, 3, 8], 6.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let tgt_mask = Transformer::generate_square_subsequent_mask(3, DType::F32, Device::Cpu)?;
        let out_tr = tr.forward_src_tgt(
            &src,
            &tgt,
            None,
            Some(&tgt_mask),
            None,
            None,
            None,
            None,
            false,
            false,
            false,
        )?;
        assert_eq!(out_tr.dims(), &[2, 3, 8]);
        out_tr.sum_dims(&[], false)?.backward()?;
        assert!(src.grad().is_some() && tgt.grad().is_some());
        for p in tr.parameters() {
            assert!(
                p.grad().is_some(),
                "every Transformer parameter must receive a gradient"
            );
        }

        // State-dict round-trip, eval mode, and dtype conversion
        let sd = tr.state_dict();
        let mut tr2 = Transformer::new(
            8,
            2,
            2,
            2,
            16,
            0.0,
            TransformerActivation::Gelu,
            1e-5,
            true,
            true,
            999,
            Device::Cpu,
        )?;
        let rep = tr2.load_state_dict(&sd, true)?;
        assert!(rep.missing_keys.is_empty() && rep.unexpected_keys.is_empty());
        let out_tr2 = tr2.forward_src_tgt(
            &src.detach(),
            &tgt.detach(),
            None,
            Some(&tgt_mask),
            None,
            None,
            None,
            None,
            false,
            false,
            false,
        )?;
        assert_close(
            "transformer.sd",
            &out_tr2.to_f32_vec()?,
            &out_tr.to_f32_vec()?,
            1e-5,
        );

        tr.eval();
        assert!(!tr.is_training());
        assert!(!tr.encoder.is_training());
        assert!(!tr.decoder.is_training());
        tr.to_device_dtype(None, Some(DType::F64))?;
        assert_eq!(
            tr.encoder.layers[0].self_attn.in_proj_weight.dtype(),
            DType::F64
        );
        assert_eq!(
            tr.decoder.layers[0].multihead_attn.in_proj_weight.dtype(),
            DType::F64
        );

        // Post-norm + batch_first=false ([S, B, E] / [T, B, E]) Transformer
        let tr_post = Transformer::new(
            8,
            2,
            1,
            1,
            16,
            0.0,
            TransformerActivation::Relu,
            1e-5,
            false,
            false,
            23,
            Device::Cpu,
        )?;
        let src_sbe =
            Tensor::deterministic_sin(&[4, 2, 8], 7.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let tgt_tbe =
            Tensor::deterministic_sin(&[3, 2, 8], 8.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let out_post = tr_post.forward_src_tgt(
            &src_sbe, &tgt_tbe, None, None, None, None, None, None, false, true, false,
        )?;
        assert_eq!(out_post.dims(), &[3, 2, 8]);
        out_post.sum_dims(&[], false)?.backward()?;
        assert!(src_sbe.grad().is_some() && tgt_tbe.grad().is_some());
        Ok(())
    }

    #[test]
    fn multihead_attention_returns_post_dropout_weights_in_train_mode() -> FireResult<()> {
        let mut mha = MultiheadAttention::new(4, 1, 0.5, true, true, 41, Device::Cpu)?;
        let q = Tensor::deterministic_sin(&[2, 6, 4], 42.0, 0.5, Device::Cpu)?;

        // In train mode with dropout=0.5, returned weights must reflect dropped entries (zeros)
        // matching the post-dropout weights actually applied to V (PyTorch parity).
        mha.train(true);
        let (_, w_train) = mha.forward_qkv(&q, &q, &q, None, None, true, false)?;
        let wt = w_train.expect("train weights").to_f32_vec()?;
        assert!(
            wt.contains(&0.0),
            "post-dropout train attention weights must contain dropped zeros"
        );

        // In eval mode, dropout is disabled so all softmax weights stay strictly positive and sum to 1.
        mha.eval();
        let (_, w_eval) = mha.forward_qkv(&q, &q, &q, None, None, true, false)?;
        let we = w_eval.expect("eval weights").to_f32_vec()?;
        assert!(
            we.iter().all(|&v| v > 0.0),
            "eval attention weights must have no dropped entries"
        );
        for row in we.as_chunks::<6>().0 {
            let sum: f32 = row.iter().sum();
            assert!(
                (sum - 1.0).abs() < 1e-5,
                "eval row sum expected 1.0, got {sum}"
            );
        }
        Ok(())
    }
}
