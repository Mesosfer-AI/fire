//! Blockwise 8-bit quantized AdamW optimizer (~72-73% state memory reduction vs FP32 AdamW).
//!
//! Stores first moments `m` as symmetric per-block `i8` + `f32` scale and second-moment
//! root magnitudes `sqrt(v)` as unsigned per-block `u8` + `f32` scale across 64-element blocks,
//! dequantizing each block into stack registers for exact FP32 AdamW updates before re-quantizing.

use std::collections::BTreeMap;

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::adamw::AdamWConfig;
use crate::param_group::OptimizerStateDict;

/// Number of scalar elements sharing one FP32 quantization scale per moment buffer.
pub const BLOCK_SIZE: usize = 64;

struct QuantParamState {
    step: u64,
    m_q: Vec<i8>,
    m_scales: Vec<f32>,
    v_q: Vec<u8>,
    v_scales: Vec<f32>,
}

impl QuantParamState {
    fn new(numel: usize) -> Self {
        let blocks = numel.div_ceil(BLOCK_SIZE);
        Self {
            step: 0,
            m_q: vec![0i8; numel],
            m_scales: vec![0.0f32; blocks],
            v_q: vec![0u8; numel],
            v_scales: vec![0.0f32; blocks],
        }
    }

    fn byte_len(&self) -> usize {
        self.m_q.len()
            + self.v_q.len()
            + (self.m_scales.len() + self.v_scales.len()) * std::mem::size_of::<f32>()
    }
}

/// Blockwise 8-bit AdamW optimizer compressing moment states to ~2.125 bytes/parameter
/// (vs 8 bytes/parameter for standard FP32 [`crate::AdamW`]).
pub struct AdamW8bit {
    params: Vec<Tensor>,
    states: Vec<QuantParamState>,
    cfg: AdamWConfig,
}

impl AdamW8bit {
    /// Initializes an `AdamW8bit` optimizer over `params` with configuration `cfg`.
    pub fn new(params: Vec<Tensor>, cfg: AdamWConfig) -> Self {
        let states = params
            .iter()
            .map(|p| {
                let n = if p.device() == Device::Meta {
                    0
                } else {
                    p.numel()
                };
                QuantParamState::new(n)
            })
            .collect();
        Self {
            params,
            states,
            cfg,
        }
    }

    /// Executes one fused blockwise dequantize -> AdamW update -> re-quantize step.
    pub fn step(&mut self) -> FireResult<()> {
        let b1 = f64::from(self.cfg.beta1);
        let b2 = f64::from(self.cfg.beta2);
        let lr = f64::from(self.cfg.lr);
        let wd = f64::from(self.cfg.weight_decay);
        let beta1 = self.cfg.beta1;
        let beta2 = self.cfg.beta2;
        let one_minus_b1 = (1.0 - b1) as f32;
        let one_minus_b2 = (1.0 - b2) as f32;
        let wd_factor = (1.0 - lr * wd) as f32;
        let eps = self.cfg.eps;
        let apply_wd = self.cfg.weight_decay != 0.0;

        for (param, state) in self.params.iter().zip(self.states.iter_mut()) {
            if param.device() == Device::Meta {
                continue;
            }
            let Some(grad) = param.grad() else {
                continue;
            };
            if param.dtype() != DType::F32 || grad.dtype() != DType::F32 {
                return Err(FireError::DTypeMismatch(format!(
                    "AdamW8bit expects F32 param and grad, got {} and {}",
                    param.dtype(),
                    grad.dtype()
                )));
            }

            fire_tensor::record_host_fallback(param.device());
            let mut p_vals = param.to_f32_vec()?;
            let g_vals = grad.to_f32_vec()?;
            let n = p_vals.len();
            if n != g_vals.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "AdamW8bit param numel {n} differs from grad numel {}",
                    g_vals.len()
                )));
            }
            if state.m_q.len() != n {
                *state = QuantParamState::new(n);
            }

            state.step += 1;
            let bc1 = 1.0 - b1.powf(state.step as f64);
            let bc2 = 1.0 - b2.powf(state.step as f64);
            let step_size = (lr / bc1) as f32;
            let bc2_sqrt = bc2.sqrt() as f32;

            let num_blocks = n.div_ceil(BLOCK_SIZE);
            let mut m_block = [0.0f32; BLOCK_SIZE];
            let mut s_block = [0.0f32; BLOCK_SIZE];

            for b in 0..num_blocks {
                let start = b * BLOCK_SIZE;
                let end = (start + BLOCK_SIZE).min(n);
                let len = end - start;
                let m_scale_prev = state.m_scales[b];
                let v_scale_prev = state.v_scales[b];

                let mut max_m_abs = 0.0f32;
                let mut max_s = 0.0f32;

                for (j, (p, &g)) in p_vals[start..end]
                    .iter_mut()
                    .zip(g_vals[start..end].iter())
                    .enumerate()
                {
                    let idx = start + j;
                    if apply_wd {
                        *p *= wd_factor;
                    }

                    // Dequantize m (symmetric i8) and v = (u8 * scale)^2 in registers.
                    let m_prev = f32::from(state.m_q[idx]) * m_scale_prev;
                    let s_prev = f32::from(state.v_q[idx]) * v_scale_prev;
                    let v_prev = s_prev * s_prev;

                    let m_new = beta1 * m_prev + one_minus_b1 * g;
                    let v_new = (beta2 * v_prev + one_minus_b2 * (g * g)).max(0.0);
                    let s_new = v_new.sqrt();

                    let denom = s_new / bc2_sqrt + eps;
                    *p -= step_size * (m_new / denom);

                    m_block[j] = m_new;
                    s_block[j] = s_new;
                    max_m_abs = max_m_abs.max(m_new.abs());
                    max_s = max_s.max(s_new);
                }

                // Re-quantize first moment block symmetrically into [-127, 127].
                if max_m_abs > 0.0 {
                    let m_scale = max_m_abs / 127.0;
                    let inv = 1.0 / m_scale;
                    state.m_scales[b] = m_scale;
                    for (dst, &val) in state.m_q[start..end].iter_mut().zip(m_block[..len].iter()) {
                        *dst = (val * inv).round().clamp(-127.0, 127.0) as i8;
                    }
                } else {
                    state.m_scales[b] = 0.0;
                    state.m_q[start..end].fill(0);
                }

                // Re-quantize sqrt(v) block into [0, 255] preserving small-moment dynamic range.
                if max_s > 0.0 {
                    let v_scale = max_s / 255.0;
                    let inv = 1.0 / v_scale;
                    state.v_scales[b] = v_scale;
                    for (dst, &val) in state.v_q[start..end].iter_mut().zip(s_block[..len].iter()) {
                        *dst = (val * inv).round().clamp(0.0, 255.0) as u8;
                    }
                } else {
                    state.v_scales[b] = 0.0;
                    state.v_q[start..end].fill(0);
                }
            }

            param.copy_from_f32_(&p_vals)?;
        }

        Ok(())
    }

    /// Clears gradients on all tracked parameters (releasing grad buffers to `None`).
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    /// Exact byte size of quantized moment buffers and per-block scales:
    /// `sum(m_q.len() + v_q.len() + (m_scales.len() + v_scales.len()) * 4)`.
    pub fn state_bytes(&self) -> usize {
        self.states.iter().map(QuantParamState::byte_len).sum()
    }

    /// Updates the optimizer learning rate.
    #[inline]
    pub fn set_lr(&mut self, lr: f32) {
        self.cfg.lr = lr;
    }

    /// Current learning rate.
    #[inline]
    pub fn lr(&self) -> f32 {
        self.cfg.lr
    }

    /// Updates the first-moment decay `beta1` after validation.
    pub fn set_beta1(&mut self, beta1: f64) -> FireResult<()> {
        let b1_f32 = beta1 as f32;
        if !beta1.is_finite() || !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&b1_f32) {
            return Err(FireError::InvalidArgument(format!(
                "AdamW8bit invalid beta1 value: {beta1} (expected in [0.0, 1.0))"
            )));
        }
        self.cfg.beta1 = b1_f32;
        Ok(())
    }

    /// Exports quantized 8-bit moment buffers, per-block scales, and hyperparameters as an
    /// [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();
        let mut max_step = 0usize;

        scalars.insert("lr".into(), f64::from(self.cfg.lr));
        scalars.insert("beta1".into(), f64::from(self.cfg.beta1));
        scalars.insert("beta2".into(), f64::from(self.cfg.beta2));
        scalars.insert("eps".into(), f64::from(self.cfg.eps));
        scalars.insert("weight_decay".into(), f64::from(self.cfg.weight_decay));

        for (i, st) in self.states.iter().enumerate() {
            max_step = max_step.max(st.step as usize);
            scalars.insert(format!("p{i}.step"), st.step as f64);

            if let Ok(t) = Tensor::from_i8(&st.m_q, &[st.m_q.len()], Device::Cpu) {
                tensors.insert(format!("p{i}.m_q"), t);
            }
            if let Ok(t) = Tensor::from_f32(&st.m_scales, &[st.m_scales.len()], Device::Cpu) {
                tensors.insert(format!("p{i}.m_scales"), t);
            }
            if let Ok(t) = Tensor::from_bytes(&st.v_q, &[st.v_q.len()], DType::U8, Device::Cpu) {
                tensors.insert(format!("p{i}.v_q"), t);
            }
            if let Ok(t) = Tensor::from_f32(&st.v_scales, &[st.v_scales.len()], Device::Cpu) {
                tensors.insert(format!("p{i}.v_scales"), t);
            }
        }

        OptimizerStateDict {
            step: max_step,
            tensors,
            scalars,
        }
    }

    /// Restores quantized 8-bit moment buffers, per-block scales, and hyperparameters from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        let mut next_cfg = self.cfg;
        if let Some(&v) = state.scalars.get("lr") {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "AdamW8bit load_state_dict invalid lr: {v}"
                )));
            }
            next_cfg.lr = v as f32;
        }
        if let Some(&v) = state.scalars.get("beta1") {
            if !v.is_finite() || !(0.0..1.0).contains(&v) {
                return Err(FireError::InvalidArgument(format!(
                    "AdamW8bit load_state_dict invalid beta1: {v}"
                )));
            }
            next_cfg.beta1 = v as f32;
        }
        if let Some(&v) = state.scalars.get("beta2") {
            if !v.is_finite() || !(0.0..1.0).contains(&v) {
                return Err(FireError::InvalidArgument(format!(
                    "AdamW8bit load_state_dict invalid beta2: {v}"
                )));
            }
            next_cfg.beta2 = v as f32;
        }
        if let Some(&v) = state.scalars.get("eps") {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "AdamW8bit load_state_dict invalid eps: {v}"
                )));
            }
            next_cfg.eps = v as f32;
        }
        if let Some(&v) = state.scalars.get("weight_decay") {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "AdamW8bit load_state_dict invalid weight_decay: {v}"
                )));
            }
            next_cfg.weight_decay = v as f32;
        }

        let mut next_states = Vec::with_capacity(self.params.len());
        for (i, param) in self.params.iter().enumerate() {
            let expected_n = if param.device() == Device::Meta {
                0
            } else {
                param.numel()
            };
            let expected_blocks = expected_n.div_ceil(BLOCK_SIZE);
            let mut slot = QuantParamState::new(expected_n);

            if let Some(&s) = state.scalars.get(&format!("p{i}.step")) {
                if !s.is_finite() || s < 0.0 {
                    return Err(FireError::InvalidArgument(format!(
                        "AdamW8bit load_state_dict invalid step {s} for p{i}"
                    )));
                }
                slot.step = s.round() as u64;
            } else {
                slot.step = state.step as u64;
            }

            if let Some(t) = state.tensors.get(&format!("p{i}.m_q")) {
                if t.dtype() != DType::I8 {
                    return Err(FireError::DTypeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.m_q expects I8, got {}",
                        t.dtype()
                    )));
                }
                let vals = t.to_i8_vec()?;
                if vals.len() != expected_n {
                    return Err(FireError::ShapeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.m_q expected {expected_n} elements, got {}",
                        vals.len()
                    )));
                }
                slot.m_q = vals;
            }
            if let Some(t) = state.tensors.get(&format!("p{i}.m_scales")) {
                if t.dtype() != DType::F32 {
                    return Err(FireError::DTypeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.m_scales expects F32, got {}",
                        t.dtype()
                    )));
                }
                let vals = t.to_f32_vec()?;
                if vals.len() != expected_blocks {
                    return Err(FireError::ShapeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.m_scales expected {expected_blocks} blocks, got {}",
                        vals.len()
                    )));
                }
                slot.m_scales = vals;
            }
            if let Some(t) = state.tensors.get(&format!("p{i}.v_q")) {
                if t.dtype() != DType::U8 {
                    return Err(FireError::DTypeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.v_q expects U8, got {}",
                        t.dtype()
                    )));
                }
                let vals = t.to_bytes()?;
                if vals.len() != expected_n {
                    return Err(FireError::ShapeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.v_q expected {expected_n} elements, got {}",
                        vals.len()
                    )));
                }
                slot.v_q = vals;
            }
            if let Some(t) = state.tensors.get(&format!("p{i}.v_scales")) {
                if t.dtype() != DType::F32 {
                    return Err(FireError::DTypeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.v_scales expects F32, got {}",
                        t.dtype()
                    )));
                }
                let vals = t.to_f32_vec()?;
                if vals.len() != expected_blocks {
                    return Err(FireError::ShapeMismatch(format!(
                        "AdamW8bit load_state_dict p{i}.v_scales expected {expected_blocks} blocks, got {}",
                        vals.len()
                    )));
                }
                slot.v_scales = vals;
            }

            next_states.push(slot);
        }

        self.cfg = next_cfg;
        self.states = next_states;
        Ok(())
    }
}
