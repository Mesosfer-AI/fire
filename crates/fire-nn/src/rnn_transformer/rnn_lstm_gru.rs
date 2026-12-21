//! Recurrent neural network cells and multi-layer modules (`RNNCell`, `RNN`, `LSTMCell`, `LSTM`,
//! `GRUCell`, `GRU`).

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::init::uniform_;
use crate::mlp_drop::Dropout;
use crate::module::{convert_tensor, Module};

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

pub(super) fn affine_2d_or_1d(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> FireResult<Tensor> {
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
