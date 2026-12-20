#![forbid(unsafe_code)]
//! Wave 14 Group 35B high-level differentiable tensor operations and quasi-random engine:
//! - [`FlexBlockMask`], [`FlexScoreMod`], [`create_block_mask`], [`create_mask`],
//!   [`flex_attention`], [`flex_attention_with_lse`] with full reverse-mode autograd
//!   (`FlexAttentionBackward`, including GQA and broadcast bias gradient reduction)
//! - [`conv_tbc`] with `ConvTbcBackward` (PyTorch 2.14.1 `ConvolutionTBC.cpp` semantics)
//! - [`fractional_max_pool2d_with_indices`] & [`fractional_max_pool3d_with_indices`] with
//!   `FractionalMaxPool2dBackward` / `FractionalMaxPool3dBackward`
//! - [`threshold`], [`threshold_`], [`rrelu`], [`rrelu_`] with `ThresholdBackward` /
//!   `RreluBackward` (first- and higher-order `create_graph = true` compatible)
//! - [`binomial`] & [`poisson`] stochastic tensor samplers
//! - Bit-exact [`SobolEngine`] (`dimension` in `1..=1111`, Joe-Kuo D(6) direction numbers,
//!   Owen scrambling, `draw`, `draw_base2`, `fast_forward`, `reset`)

use std::sync::Arc;

use fire_backend::cpu::special_ops::lgamma_f64;
pub use fire_backend::dispatch_flex_sparse::FlexScoreModKind;
use fire_backend::dispatch_flex_sparse::{self, conv_tbc_output_shape};
use fire_backend::StorageBuffer;
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

// ============================================================================
// Internal RNG & Encoding Helpers
// ============================================================================

fn with_opt_generator<R>(
    generator: Option<&mut Generator>,
    f: impl FnOnce(&mut Generator) -> FireResult<R>,
) -> FireResult<R> {
    match generator {
        Some(rng) => f(rng),
        None => with_default_generator(f),
    }
}

#[inline]
fn uniform_01_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

#[inline]
fn uniform_01_for_dtype(rng: &mut Generator, dtype: DType) -> f64 {
    let u = rng.next_u64();
    match dtype {
        DType::F64 => ((u >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
        DType::F32 => ((u >> 40) as f64) * (1.0 / ((1u64 << 24) as f64)),
        DType::F16 => ((u >> 53) as f64) * (1.0 / ((1u64 << 11) as f64)),
        DType::BF16 => ((u >> 56) as f64) * (1.0 / ((1u64 << 8) as f64)),
        DType::F8E4M3Fn => ((u >> 60) as f64) * (1.0 / ((1u64 << 4) as f64)),
        DType::F8E5M2 => ((u >> 61) as f64) * (1.0 / ((1u64 << 3) as f64)),
        _ => ((u >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
    }
}

#[inline]
fn uniform_open_01_f64(rng: &mut Generator) -> f64 {
    (((rng.next_u64() >> 12) as f64) + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

#[inline]
fn normal_f64(rng: &mut Generator) -> f64 {
    let u1 = uniform_open_01_f64(rng);
    let u2 = uniform_01_f64(rng);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn f64_vec_to_tensor(
    vals: &[f64],
    dims: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let shape = Shape::try_new(dims)?;
    let byte_len = checked_byte_len(shape.numel(), dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    let mut bytes = Vec::with_capacity(byte_len);
    for &v in vals {
        let (pat, width) = encode_scalar(v, dtype);
        bytes.extend_from_slice(&pat[..width]);
    }
    Tensor::from_bytes(&bytes, dims, dtype, device)
}

/// Marsaglia & Tsang (2000) exact standard Gamma(`shape`, scale = 1) sampler.
fn sample_standard_gamma_f64(shape: f64, rng: &mut Generator) -> f64 {
    if shape < 1.0 {
        let g = sample_standard_gamma_f64(shape + 1.0, rng);
        let u = uniform_open_01_f64(rng);
        return g * u.powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let x = normal_f64(rng);
        let v_root = 1.0 + c * x;
        if v_root <= 0.0 {
            continue;
        }
        let v = v_root * v_root * v_root;
        let u = uniform_open_01_f64(rng);
        let x2 = x * x;
        if u < 1.0 - 0.0331 * x2 * x2 {
            return d * v;
        }
        if u.ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

#[inline]
fn sample_beta_f64(a: f64, b: f64, rng: &mut Generator) -> f64 {
    let g1 = sample_standard_gamma_f64(a, rng);
    let g2 = sample_standard_gamma_f64(b, rng);
    g1 / (g1 + g2)
}

/// Exact `Binomial(n, p)` sampler: direct Bernoulli sum for small `n <= 32` and exact
/// `O(log n)` Beta order-statistic splitting for large `n`.
fn sample_binomial_f64(mut n: u64, mut p: f64, rng: &mut Generator) -> f64 {
    if n == 0 || p <= 0.0 {
        return 0.0;
    }
    if p >= 1.0 {
        return n as f64;
    }
    let mut successes = 0u64;
    while n > 32 {
        let i = n.div_ceil(2);
        let x = sample_beta_f64(i as f64, (n - i + 1) as f64, rng);
        if x <= p {
            successes += i;
            n -= i;
            p = ((p - x) / (1.0 - x)).clamp(0.0, 1.0);
        } else {
            n = i - 1;
            p = (p / x).clamp(0.0, 1.0);
        }
        if p <= 0.0 {
            return successes as f64;
        }
        if p >= 1.0 {
            return (successes + n) as f64;
        }
    }
    for _ in 0..n {
        if uniform_01_f64(rng) < p {
            successes += 1;
        }
    }
    successes as f64
}

/// Exact `Poisson(rate)` sampler using Knuth (`rate < 10`), Hörmann PTRS (`10 <= rate < 1e12`),
/// and normal approximation (`rate >= 1e12`).
fn sample_poisson_f64(rate: f64, rng: &mut Generator) -> f64 {
    if !rate.is_finite() || rate <= 0.0 {
        return 0.0;
    }
    if rate < 10.0 {
        let limit = (-rate).exp();
        let mut k = 0u64;
        let mut prod = 1.0f64;
        loop {
            k += 1;
            prod *= uniform_open_01_f64(rng);
            if prod <= limit {
                return (k - 1) as f64;
            }
        }
    }
    if rate >= 1e12 {
        return (rate + rate.sqrt() * normal_f64(rng)).max(0.0).floor();
    }
    let slam = rate.sqrt();
    let loglam = rate.ln();
    let b = 0.931 + 2.53 * slam;
    let a = -0.059 + 0.02483 * b;
    let inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    let vr = 0.9277 - 3.6224 / (b - 2.0);
    loop {
        let u = uniform_open_01_f64(rng) - 0.5;
        let v = uniform_open_01_f64(rng);
        let us = 0.5 - u.abs();
        let k_f = ((2.0 * a / us + b) * u + rate + 0.43).floor();
        if k_f < 0.0 {
            continue;
        }
        if us >= 0.07 && v <= vr {
            return k_f;
        }
        if us < 0.013 && v > us {
            continue;
        }
        if (v * inv_alpha / (a / (us * us) + b)).ln()
            <= -rate + k_f * loglam - lgamma_f64(k_f + 1.0)
        {
            return k_f;
        }
    }
}

// ============================================================================
// 1. FlexAttention: BlockMask, ScoreMod, Forward & Autograd Backward
// ============================================================================

/// Block-sparse attention mask for [`flex_attention`], matching PyTorch `BlockMask`.
///
/// Stores both the coarse `[B, H, Q_blocks, KV_blocks]` block sparsity tensor and (when any block
/// is partial or `block_size` is non-dividing) the exact element-level `[B, H, Q_len, KV_len]`
/// boolean mask so partial blocks preserve 100% exact per-element `mask_mod` semantics across CPU,
/// OpenCL iGPU, CUDA, and ROCm.
#[derive(Debug, Clone)]
pub struct FlexBlockMask {
    block_mask: Tensor,
    dense_mask: Option<Tensor>,
    batch_size: usize,
    num_heads: usize,
    q_len: usize,
    kv_len: usize,
    block_size: (usize, usize),
}

impl FlexBlockMask {
    /// Constructs a [`FlexBlockMask`] directly from a pre-built `Bool` block mask tensor of shape
    /// `[B_or_1, H_or_1, Q_blocks, KV_blocks]` (where each active block is fully unmasked).
    pub fn from_block_mask(
        block_mask: Tensor,
        q_len: usize,
        kv_len: usize,
        block_size: (usize, usize),
    ) -> FireResult<Self> {
        if block_mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "FlexBlockMask requires Bool block_mask, got {}",
                block_mask.dtype()
            )));
        }
        if block_size.0 == 0 || block_size.1 == 0 {
            return Err(FireError::InvalidArgument(format!(
                "FlexBlockMask requires positive block_size, got {block_size:?}"
            )));
        }
        let dims = block_mask.dims();
        if dims.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "FlexBlockMask expects 4D [B, H, Q_blocks, KV_blocks], got {}",
                block_mask.shape()
            )));
        }
        let exp_qb = q_len.div_ceil(block_size.0);
        let exp_kvb = kv_len.div_ceil(block_size.1);
        if dims[2] != exp_qb || dims[3] != exp_kvb {
            return Err(FireError::ShapeMismatch(format!(
                "FlexBlockMask block dims ({}, {}) do not match ceil(({q_len}, {kv_len}) / {block_size:?}) = ({exp_qb}, {exp_kvb})",
                dims[2], dims[3]
            )));
        }
        let (batch_size, num_heads) = (dims[0], dims[1]);
        Ok(Self {
            batch_size,
            num_heads,
            q_len,
            kv_len,
            block_size,
            block_mask,
            dense_mask: None,
        })
    }

    /// Coarse `[B, H, Q_blocks, KV_blocks]` boolean block mask (`true` iff block has any active entry).
    #[inline]
    pub fn block_mask(&self) -> &Tensor {
        &self.block_mask
    }

    /// Logical `[B, H, Q_len, KV_len]` shape of the attention mask.
    #[inline]
    pub fn shape(&self) -> [usize; 4] {
        [self.batch_size, self.num_heads, self.q_len, self.kv_len]
    }

    /// Block dimensions `(Q_BLOCK_SIZE, KV_BLOCK_SIZE)`.
    #[inline]
    pub fn block_size(&self) -> (usize, usize) {
        self.block_size
    }

    /// Fraction of blocks masked out (`0.0` = fully dense, `1.0` = all blocks masked).
    pub fn sparsity(&self) -> FireResult<f64> {
        let total = self.block_mask.numel();
        if total == 0 {
            return Ok(0.0);
        }
        if self.block_mask.device() == Device::Meta {
            return Ok(0.0);
        }
        let vals = self.block_mask.to_bool_vec()?;
        let active = vals.iter().filter(|&&b| b).count();
        Ok(1.0 - (active as f64) / (total as f64))
    }

    /// Materializes the exact element-level `Bool [B, H, Q_len, KV_len]` mask on the same device.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        if let Some(dm) = &self.dense_mask {
            return Ok(dm.clone());
        }
        let dims = [self.batch_size, self.num_heads, self.q_len, self.kv_len];
        let dense_numel = Shape::try_new(&dims)?.checked_numel()?;
        let dev = self.block_mask.device();
        if dev == Device::Meta {
            return Tensor::zeros(&dims, DType::Bool, Device::Meta);
        }
        if self.block_size == (1, 1) {
            return Ok(self.block_mask.clone());
        }
        let bm_dims = self.block_mask.dims();
        let (qb_n, kvb_n) = (bm_dims[2], bm_dims[3]);
        let (bq, bkv) = self.block_size;
        let bm_vals = self.block_mask.to_bool_vec()?;
        let mut dense = vec![false; dense_numel];
        for bi in 0..self.batch_size {
            for hi in 0..self.num_heads {
                let bm_bh = (bi * self.num_heads + hi) * qb_n * kvb_n;
                let d_bh = (bi * self.num_heads + hi) * self.q_len * self.kv_len;
                for qi in 0..self.q_len {
                    let qb = qi / bq;
                    for kj in 0..self.kv_len {
                        let kvb = kj / bkv;
                        dense[d_bh + qi * self.kv_len + kj] = bm_vals[bm_bh + qb * kvb_n + kvb];
                    }
                }
            }
        }
        Tensor::from_bool(&dense, &dims, dev)
    }
}

/// Evaluates `mask_mod(b, h, q_idx, kv_idx)` into a dense `Bool [B, H, Q_len, KV_len]` tensor,
/// matching `torch.nn.attention.flex_attention.create_mask`.
pub fn create_mask<F>(
    mask_mod: F,
    b: usize,
    h: usize,
    q_len: usize,
    kv_len: usize,
    device: Device,
) -> FireResult<Tensor>
where
    F: Fn(usize, usize, usize, usize) -> bool,
{
    let shape = Shape::try_new(&[b, h, q_len, kv_len])?;
    if device == Device::Meta {
        return Tensor::zeros(shape.dims(), DType::Bool, Device::Meta);
    }
    let mut vals = Vec::with_capacity(shape.numel());
    for bi in 0..b {
        for hi in 0..h {
            for qi in 0..q_len {
                for kj in 0..kv_len {
                    vals.push(mask_mod(bi, hi, qi, kj));
                }
            }
        }
    }
    Tensor::from_bool(&vals, shape.dims(), device)
}

/// Evaluates `mask_mod(b, h, q_idx, kv_idx)` into a block-sparse [`FlexBlockMask`] with tile size
/// `block_size = (bq, bkv)`, matching `torch.nn.attention.flex_attention.create_block_mask`.
pub fn create_block_mask<F>(
    mask_mod: F,
    b: usize,
    h: usize,
    q_len: usize,
    kv_len: usize,
    block_size: (usize, usize),
    device: Device,
) -> FireResult<FlexBlockMask>
where
    F: Fn(usize, usize, usize, usize) -> bool,
{
    let (bq, bkv) = block_size;
    if bq == 0 || bkv == 0 {
        return Err(FireError::InvalidArgument(format!(
            "create_block_mask: block_size must be positive, got {block_size:?}"
        )));
    }
    let q_blocks = q_len.div_ceil(bq);
    let kv_blocks = kv_len.div_ceil(bkv);
    let bm_shape = Shape::try_new(&[b, h, q_blocks, kv_blocks])?;
    let dense_shape = Shape::try_new(&[b, h, q_len, kv_len])?;

    if device == Device::Meta {
        let block_mask = Tensor::zeros(bm_shape.dims(), DType::Bool, Device::Meta)?;
        let dense_mask = Some(Tensor::zeros(
            dense_shape.dims(),
            DType::Bool,
            Device::Meta,
        )?);
        return Ok(FlexBlockMask {
            block_mask,
            dense_mask,
            batch_size: b,
            num_heads: h,
            q_len,
            kv_len,
            block_size,
        });
    }

    let mut bm_vals = vec![false; bm_shape.numel()];
    let mut dense_vals = vec![false; dense_shape.numel()];
    let mut has_partial = false;

    for bi in 0..b {
        for hi in 0..h {
            let bm_bh = (bi * h + hi) * q_blocks * kv_blocks;
            let d_bh = (bi * h + hi) * q_len * kv_len;
            for qb in 0..q_blocks {
                let q0 = qb * bq;
                let q1 = (q0 + bq).min(q_len);
                for kvb in 0..kv_blocks {
                    let k0 = kvb * bkv;
                    let k1 = (k0 + bkv).min(kv_len);
                    let mut any_true = false;
                    let mut all_true = true;
                    for qi in q0..q1 {
                        for kj in k0..k1 {
                            let active = mask_mod(bi, hi, qi, kj);
                            dense_vals[d_bh + qi * kv_len + kj] = active;
                            any_true |= active;
                            all_true &= active;
                        }
                    }
                    bm_vals[bm_bh + qb * kv_blocks + kvb] = any_true;
                    if any_true && !all_true {
                        has_partial = true;
                    }
                }
            }
        }
    }

    let block_mask = Tensor::from_bool(&bm_vals, bm_shape.dims(), device)?;
    let dense_mask = if has_partial || bq > 1 || bkv > 1 {
        Some(Tensor::from_bool(&dense_vals, dense_shape.dims(), device)?)
    } else {
        None
    };

    Ok(FlexBlockMask {
        block_mask,
        dense_mask,
        batch_size: b,
        num_heads: h,
        q_len,
        kv_len,
        block_size,
    })
}

/// Score modification specification for [`flex_attention`].
#[derive(Debug, Clone)]
pub enum FlexScoreMod {
    /// Identity score modification (`s`).
    Noop,
    /// Lower-triangular causal mask (`kv_idx <= q_idx`).
    Causal,
    /// Causal sliding-window mask (`kv_idx <= q_idx && q_idx - kv_idx < window`).
    SlidingWindow { window: usize },
    /// ALiBi linear bias `s + slope[h] * (kv_idx - q_idx)` (defaults to Press et al. geometric slopes if `None`).
    Alibi { slopes: Option<Tensor> },
    /// Tanh logit soft-capping `cap * tanh(s / cap)` with exact `sech^2` backward.
    Softcap { cap: f32 },
    /// Combined tanh soft-capping + causal masking.
    SoftcapCausal { cap: f32 },
    /// Document-packed block-diagonal mask (`doc_ids[b, q_idx] == doc_ids[b, kv_idx]`).
    DocumentMask { doc_ids: Tensor },
    /// Differentiable broadcast additive bias tensor (`s + bias`).
    BiasTensor { bias: Tensor },
}

fn default_alibi_slopes_tensor(hq: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
    let slope_dtype = if dtype == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    if device == Device::Meta {
        return Tensor::zeros(&[hq], slope_dtype, Device::Meta);
    }
    let vals: Vec<f64> = (0..hq)
        .map(|h| 2.0_f64.powf(-8.0 * ((h + 1) as f64) / (hq.max(1) as f64)))
        .collect();
    f64_vec_to_tensor(&vals, &[hq], slope_dtype, device)
}

type FlexSavedState = (
    (
        Tensor,
        Tensor,
        Tensor,
        Option<Tensor>,
        SavedTensor,
        SavedTensor,
        SavedTensor,
    ),
    (
        SavedTensor,
        SavedTensor,
        Option<SavedTensor>,
        Option<SavedTensor>,
        Option<SavedTensor>,
        Option<SavedTensor>,
    ),
);

struct FlexAttentionBackward {
    state: SavedSlot<FlexSavedState>,
    score_mod: FlexScoreModKind,
    scale: f32,
    softcap: f32,
    window: i32,
}

impl GradNode for FlexAttentionBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|((q, k, v, bias, _, _, _), _)| {
                let mut ins = vec![q.clone(), k.clone(), v.clone()];
                if let Some(b) = bias {
                    ins.push(b.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (
            (q_orig, k_orig, v_orig, bias_orig, saved_q, saved_k, saved_v),
            (saved_out, saved_lse, saved_bias, saved_mask, saved_doc_ids, saved_slopes),
        ) = self.state.get()?;
        let q = saved_q.check_and_get()?;
        let k = saved_k.check_and_get()?;
        let v = saved_v.check_and_get()?;
        let out = saved_out.check_and_get()?;
        let lse = saved_lse.check_and_get()?;
        let bias_t = match &saved_bias {
            Some(sb) => Some(sb.check_and_get()?),
            None => None,
        };
        let mask = match &saved_mask {
            Some(sm) => Some(sm.check_and_get()?),
            None => None,
        };
        let doc_ids = match &saved_doc_ids {
            Some(sd) => Some(sd.check_and_get()?),
            None => None,
        };
        let slopes = match &saved_slopes {
            Some(ss) => Some(ss.check_and_get()?),
            None => None,
        };

        let mut tensors: Vec<&Tensor> = vec![grad_output, q, k, v, out, lse];
        let bias_idx = bias_t.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });
        let mask_idx = mask.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });
        let doc_idx = doc_ids.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });
        let slopes_idx = slopes.map(|t| {
            let i = tensors.len();
            tensors.push(t);
            i
        });

        let need_dbias = bias_orig.as_ref().is_some_and(Tensor::requires_grad);
        let (dq_buf, dk_buf, dv_buf, db_buf) = Tensor::with_views(&tensors, |views| {
            dispatch_flex_sparse::run_flex_attention_bwd_with_options(
                views[0],
                views[1],
                views[2],
                views[3],
                views[4],
                views[5],
                bias_idx.map(|i| views[i]),
                mask_idx.map(|i| views[i]),
                doc_idx.map(|i| views[i]),
                slopes_idx.map(|i| views[i]),
                self.score_mod,
                self.scale,
                self.softcap,
                self.window,
                need_dbias,
            )
        })?;

        let dq = q_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dq_buf, q.shape().clone(), q.dtype()));
        let dk = k_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dk_buf, k.shape().clone(), k.dtype()));
        let dv = v_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dv_buf, v.shape().clone(), v.dtype()));

        let mut grads = vec![dq, dk, dv];
        if let Some(b_orig) = bias_orig {
            let db = if b_orig.requires_grad() {
                let buf = db_buf.ok_or_else(|| {
                    FireError::BackendError(
                        "flex_attention_bwd omitted required bias gradient".into(),
                    )
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b_orig.shape().clone(),
                    b_orig.dtype(),
                ))
            } else {
                None
            };
            grads.push(db);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Differentiable `FlexAttention` returning `(output [B, Hq, Tq, Dv], lse [B, Hq, Tq])`,
/// matching `torch.nn.attention.flex_attention.flex_attention(..., return_lse=True)`.
#[allow(clippy::too_many_arguments)]
pub fn flex_attention_with_lse(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    score_mod: Option<&FlexScoreMod>,
    block_mask: Option<&FlexBlockMask>,
    scale: Option<f32>,
    enable_gqa: bool,
) -> FireResult<(Tensor, Tensor)> {
    validate_same_device("flex_attention", q, k)?;
    validate_same_device("flex_attention", q, v)?;
    let q = autocast_low_precision(q)?;
    let k = autocast_low_precision(k)?;
    let v = autocast_low_precision(v)?;
    validate_same_dtype("flex_attention", &q, &k)?;
    validate_same_dtype("flex_attention", &q, &v)?;
    validate_float_dtype("flex_attention", &q)?;

    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention expects 4D [B, H, T, D] tensors, got {}, {}, {}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    let (batch, hq, tq, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (kb, hkv, tk, kd_dim) = (kd[0], kd[1], kd[2], kd[3]);
    let (vb, vhkv, vtk, dv) = (vd[0], vd[1], vd[2], vd[3]);
    if batch != kb || batch != vb || hkv != vhkv || tk != vtk || d != kd_dim {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention incompatible q/k/v shapes: {}, {}, {}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if enable_gqa {
        if hkv == 0 || !hq.is_multiple_of(hkv) {
            return Err(FireError::ShapeMismatch(format!(
                "flex_attention GQA requires Hkv > 0 and Hq ({hq}) divisible by Hkv ({hkv})"
            )));
        }
    } else if hq != hkv {
        return Err(FireError::ShapeMismatch(format!(
            "flex_attention head mismatch without enable_gqa: Hq={hq} vs Hkv={hkv}"
        )));
    }
    if d == 0 {
        return Err(FireError::InvalidArgument(
            "flex_attention head dimension D cannot be 0".into(),
        ));
    }

    let scale_val = scale.unwrap_or_else(|| 1.0f32 / (d as f32).sqrt());
    let mut kind = FlexScoreModKind::Noop;
    let mut softcap_val = 0.0f32;
    let mut window_val = 0i32;
    let mut bias_owned: Option<Tensor> = None;
    let mut doc_ids_owned: Option<Tensor> = None;
    let mut slopes_owned: Option<Tensor> = None;

    if let Some(sm) = score_mod {
        match sm {
            FlexScoreMod::Noop => {
                kind = FlexScoreModKind::Noop;
            }
            FlexScoreMod::Causal => {
                kind = FlexScoreModKind::Causal;
            }
            FlexScoreMod::SlidingWindow { window } => {
                if *window == 0 || *window > i32::MAX as usize {
                    return Err(FireError::InvalidArgument(format!(
                        "flex_attention: SlidingWindow requires 1 <= window <= i32::MAX, got {window}"
                    )));
                }
                kind = FlexScoreModKind::SlidingWindow;
                window_val = *window as i32;
            }
            FlexScoreMod::Alibi { slopes } => {
                kind = FlexScoreModKind::Alibi;
                slopes_owned = match slopes {
                    Some(s) => {
                        validate_same_device("flex_attention", &q, s)?;
                        Some(s.clone())
                    }
                    None => Some(no_grad(|| {
                        default_alibi_slopes_tensor(hq, q.dtype(), q.device())
                    })?),
                };
            }
            FlexScoreMod::Softcap { cap } => {
                kind = FlexScoreModKind::Softcap;
                softcap_val = *cap;
            }
            FlexScoreMod::SoftcapCausal { cap } => {
                kind = FlexScoreModKind::SoftcapCausal;
                softcap_val = *cap;
            }
            FlexScoreMod::DocumentMask { doc_ids } => {
                validate_same_device("flex_attention", &q, doc_ids)?;
                kind = FlexScoreModKind::DocumentMask;
                doc_ids_owned = Some(doc_ids.clone());
            }
            FlexScoreMod::BiasTensor { bias } => {
                validate_same_device("flex_attention", &q, bias)?;
                let b_cast = autocast_low_precision(bias)?;
                validate_same_dtype("flex_attention", &q, &b_cast)?;
                kind = FlexScoreModKind::BiasTensor;
                bias_owned = Some(b_cast);
            }
        }
    }

    // Materialize exact dense mask for portable CPU/iGPU/CUDA/ROCm kernel parity (including partial blocks).
    let mask_owned = match block_mask {
        Some(bm) => {
            let [bm_b, bm_h, bm_q, bm_kv] = bm.shape();
            if !((bm_b == 1 || bm_b == batch)
                && (bm_h == 1 || bm_h == hq)
                && bm_q == tq
                && bm_kv == tk)
            {
                return Err(FireError::ShapeMismatch(format!(
                    "flex_attention: block_mask shape [{bm_b}, {bm_h}, {bm_q}, {bm_kv}] incompatible with Q/K shape [B={batch}, Hq={hq}, Tq={tq}, Tk={tk}]"
                )));
            }
            let m = no_grad(|| bm.to_dense())?;
            validate_same_device("flex_attention", &q, &m)?;
            Some(m)
        }
        None => None,
    };

    let mut tensors: Vec<&Tensor> = vec![&q, &k, &v];
    let bias_idx = bias_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });
    let mask_idx = mask_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });
    let doc_idx = doc_ids_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });
    let slopes_idx = slopes_owned.as_ref().map(|t| {
        let i = tensors.len();
        tensors.push(t);
        i
    });

    let (out_buf, lse_buf) = Tensor::with_views(&tensors, |views| {
        dispatch_flex_sparse::run_flex_attention_fwd(
            views[0],
            views[1],
            views[2],
            bias_idx.map(|i| views[i]),
            mask_idx.map(|i| views[i]),
            doc_idx.map(|i| views[i]),
            slopes_idx.map(|i| views[i]),
            kind,
            scale_val,
            softcap_val,
            window_val,
        )
    })?;

    let out_shape = Shape::new(&[batch, hq, tq, dv]);
    let lse_shape = Shape::new(&[batch, hq, tq]);
    let lse_dtype = if q.dtype() == DType::F64 {
        DType::F64
    } else {
        DType::F32
    };
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, q.dtype());
    let lse = Tensor::from_storage_buffer(lse_buf, lse_shape, lse_dtype);

    let need_grad = is_grad_enabled()
        && (q.requires_grad()
            || k.requires_grad()
            || v.requires_grad()
            || bias_owned.as_ref().is_some_and(Tensor::requires_grad));
    if !need_grad {
        return Ok((raw_out, lse));
    }

    let saved_q = SavedTensor::save(&q)?;
    let saved_k = SavedTensor::save(&k)?;
    let saved_v = SavedTensor::save(&v)?;
    let saved_out = SavedTensor::save(&raw_out)?;
    let saved_lse = SavedTensor::save(&lse)?;
    let saved_bias = bias_owned.as_ref().map(SavedTensor::save).transpose()?;
    let saved_mask = mask_owned.as_ref().map(SavedTensor::save).transpose()?;
    let saved_doc_ids = doc_ids_owned.as_ref().map(SavedTensor::save).transpose()?;
    let saved_slopes = slopes_owned.as_ref().map(SavedTensor::save).transpose()?;

    let node = FlexAttentionBackward {
        state: SavedSlot::new((
            (q, k, v, bias_owned, saved_q, saved_k, saved_v),
            (
                saved_out,
                saved_lse,
                saved_bias,
                saved_mask,
                saved_doc_ids,
                saved_slopes,
            ),
        )),
        score_mod: kind,
        scale: scale_val,
        softcap: softcap_val,
        window: window_val,
    };
    Ok((raw_out.attach_grad_fn(Arc::new(node)), lse))
}

/// Differentiable `FlexAttention` matching `torch.nn.attention.flex_attention.flex_attention`.
#[allow(clippy::too_many_arguments)]
pub fn flex_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    score_mod: Option<&FlexScoreMod>,
    block_mask: Option<&FlexBlockMask>,
    scale: Option<f32>,
    enable_gqa: bool,
) -> FireResult<Tensor> {
    let (out, _lse) = flex_attention_with_lse(q, k, v, score_mod, block_mask, scale, enable_gqa)?;
    Ok(out)
}

// ============================================================================
// 2. Conv TBC (`conv_tbc` + `ConvTbcBackward`)
// ============================================================================

struct ConvTbcBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    pad: usize,
}

impl GradNode for ConvTbcBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, wt, bias, _, _)| vec![inp.clone(), wt.clone(), bias.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp_orig, wt_orig, bias_orig, saved_inp, saved_wt) = self.state.get()?;
        let inp = saved_inp.check_and_get()?;
        let wt = saved_wt.check_and_get()?;

        let (di_buf, dw_buf, db_buf) =
            Tensor::with_three_views(grad_output, inp, wt, |vgo, vx, vw| {
                dispatch_flex_sparse::run_conv_tbc_bwd(vgo, vx, vw, self.pad)
            })?;

        let di = inp_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(di_buf, inp.shape().clone(), inp.dtype()));
        let dw = wt_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dw_buf, wt.shape().clone(), wt.dtype()));
        let db = bias_orig.requires_grad().then(|| {
            Tensor::from_storage_buffer(db_buf, bias_orig.shape().clone(), bias_orig.dtype())
        });
        Ok(vec![di, dw, db])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// 1D Time-Batch-Channel convolution (`[T, B, C_in]`, `[K, C_in, C_out]`, `[C_out]`, `pad`),
/// matching `torch.conv_tbc` with full reverse-mode autograd.
pub fn conv_tbc(input: &Tensor, weight: &Tensor, bias: &Tensor, pad: usize) -> FireResult<Tensor> {
    validate_same_device("conv_tbc", input, weight)?;
    validate_same_device("conv_tbc", input, bias)?;
    let x = autocast_low_precision(input)?;
    let w = autocast_low_precision(weight)?;
    let b = autocast_low_precision(bias)?;
    validate_same_dtype("conv_tbc", &x, &w)?;
    validate_same_dtype("conv_tbc", &x, &b)?;
    validate_float_dtype("conv_tbc", &x)?;

    let out_shape = conv_tbc_output_shape(x.shape(), w.shape(), pad)?;
    let out_buf = Tensor::with_three_views(&x, &w, &b, |vx, vw, vb| {
        dispatch_flex_sparse::run_conv_tbc_fwd(vx, vw, vb, pad)
    })?;

    let out_dtype = x.dtype();
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (x.requires_grad() || w.requires_grad() || b.requires_grad()) {
            let saved_x = SavedTensor::save(&x)?;
            let saved_w = SavedTensor::save(&w)?;
            Some(Arc::new(ConvTbcBackward {
                state: SavedSlot::new((x, w, b, saved_x, saved_w)),
                pad,
            }))
        } else {
            None
        };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, out_dtype, grad_fn,
    ))
}

// ============================================================================
// 3. Fractional Max Pool 2D & 3D With Indices
// ============================================================================

struct FractionalMaxPool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    in_shape_4d: [usize; 4],
    orig_shape: Shape,
}

impl GradNode for FractionalMaxPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_idx) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let idx = saved_idx.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, idx, |vgo, vi| {
            dispatch_flex_sparse::run_fractional_max_pool2d_bwd(vgo, vi, self.in_shape_4d)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.orig_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct FractionalMaxPool3dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    in_shape_5d: [usize; 5],
    orig_shape: Shape,
}

impl GradNode for FractionalMaxPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_idx) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let idx = saved_idx.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, idx, |vgo, vi| {
            dispatch_flex_sparse::run_fractional_max_pool3d_bwd(vgo, vi, self.in_shape_5d)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.orig_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn generate_random_samples_tensor(
    shape: &[usize],
    dtype: DType,
    device: Device,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    let s = Shape::try_new(shape)?;
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    let vals = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(s.numel());
        for _ in 0..s.numel() {
            // Sample strictly on the target dtype's representable [0, 1) grid so values never round to 1.0.
            out.push(uniform_01_for_dtype(rng, dtype));
        }
        Ok(out)
    })?;
    f64_vec_to_tensor(&vals, shape, dtype, device)
}

/// Differentiable 2D fractional max pooling returning `(output, indices [I64])`, matching
/// `torch.nn.functional.fractional_max_pool2d(..., return_indices=True)`.
///
/// Accepts 3D `[C, H, W]` or 4D `[N, C, H, W]` input. When `random_samples` is `Some`, it must
/// have shape `[C, 2]` (3D) or `[N, C, 2]` (4D) with entries `[sample_W, sample_H]` in `[0, 1)`.
pub fn fractional_max_pool2d_with_indices(
    input: &Tensor,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: Option<&Tensor>,
    generator: Option<&mut Generator>,
) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("fractional_max_pool2d_with_indices", input)?;
    let (unbatched, n, c, h_in, w_in) = match input.dims() {
        [c, h, w] => (true, 1usize, *c, *h, *w),
        [n, c, h, w] => (false, *n, *c, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d_with_indices expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                input.shape()
            )));
        }
    };
    let rs_owned = match random_samples {
        Some(rs) => {
            validate_same_device("fractional_max_pool2d_with_indices", input, rs)?;
            rs.clone()
        }
        None => {
            let rs_shape: Vec<usize> = if unbatched { vec![c, 2] } else { vec![n, c, 2] };
            no_grad(|| {
                generate_random_samples_tensor(&rs_shape, input.dtype(), input.device(), generator)
            })?
        }
    };

    let (out_buf, idx_buf) = Tensor::with_two_views(input, &rs_owned, |vx, vrs| {
        dispatch_flex_sparse::run_fractional_max_pool2d_fwd(vx, kernel_size, output_size, vrs)
    })?;

    let out_shape = if unbatched {
        Shape::new(&[c, output_size[0], output_size[1]])
    } else {
        Shape::new(&[n, c, output_size[0], output_size[1]])
    };
    let indices = Tensor::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        let saved_idx = SavedTensor::save(&indices)?;
        Some(Arc::new(FractionalMaxPool2dBackward {
            state: SavedSlot::new((input.clone(), saved_idx)),
            in_shape_4d: [n, c, h_in, w_in],
            orig_shape: input.shape().clone(),
        }))
    } else {
        None
    };
    let out = Tensor::from_buffer_with_grad(out_buf, out_shape, input.dtype(), grad_fn);
    Ok((out, indices))
}

/// Differentiable 3D fractional max pooling returning `(output, indices [I64])`, matching
/// `torch.nn.functional.fractional_max_pool3d(..., return_indices=True)`.
///
/// Accepts 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` input. When `random_samples` is `Some`, it
/// must have shape `[C, 3]` (4D) or `[N, C, 3]` (5D) with entries `[sample_D, sample_H, sample_W]`.
pub fn fractional_max_pool3d_with_indices(
    input: &Tensor,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: Option<&Tensor>,
    generator: Option<&mut Generator>,
) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("fractional_max_pool3d_with_indices", input)?;
    let (unbatched, n, c, d_in, h_in, w_in) = match input.dims() {
        [c, d, h, w] => (true, 1usize, *c, *d, *h, *w),
        [n, c, d, h, w] => (false, *n, *c, *d, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d_with_indices expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                input.shape()
            )));
        }
    };
    let rs_owned = match random_samples {
        Some(rs) => {
            validate_same_device("fractional_max_pool3d_with_indices", input, rs)?;
            rs.clone()
        }
        None => {
            let rs_shape: Vec<usize> = if unbatched { vec![c, 3] } else { vec![n, c, 3] };
            no_grad(|| {
                generate_random_samples_tensor(&rs_shape, input.dtype(), input.device(), generator)
            })?
        }
    };

    let (out_buf, idx_buf) = Tensor::with_two_views(input, &rs_owned, |vx, vrs| {
        dispatch_flex_sparse::run_fractional_max_pool3d_fwd(vx, kernel_size, output_size, vrs)
    })?;

    let out_shape = if unbatched {
        Shape::new(&[c, output_size[0], output_size[1], output_size[2]])
    } else {
        Shape::new(&[n, c, output_size[0], output_size[1], output_size[2]])
    };
    let indices = Tensor::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        let saved_idx = SavedTensor::save(&indices)?;
        Some(Arc::new(FractionalMaxPool3dBackward {
            state: SavedSlot::new((input.clone(), saved_idx)),
            in_shape_5d: [n, c, d_in, h_in, w_in],
            orig_shape: input.shape().clone(),
        }))
    } else {
        None
    };
    let out = Tensor::from_buffer_with_grad(out_buf, out_shape, input.dtype(), grad_fn);
    Ok((out, indices))
}

// ============================================================================
// 4. Threshold & RReLU (Out-of-Place + In-Place + Autograd)
// ============================================================================

struct ThresholdBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    threshold: f64,
}

impl GradNode for ThresholdBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        if is_grad_enabled() {
            let mask = no_grad(|| x.le_scalar(self.threshold))?;
            let zero = Tensor::zeros_like(grad_output)?;
            return Ok(vec![Some(Tensor::where_cond(&mask, &zero, grad_output)?)]);
        }
        let buf = Tensor::with_two_views(grad_output, x, |vgo, vx| {
            dispatch_flex_sparse::run_threshold_bwd(vgo, vx, self.threshold)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Elementwise `threshold(x, threshold, value)` (`x <= threshold ? value : x`) with full autograd,
/// matching `torch.nn.functional.threshold`.
pub fn threshold(input: &Tensor, threshold: f64, value: f64) -> FireResult<Tensor> {
    validate_float_dtype("threshold", input)?;
    if !threshold.is_finite() || !value.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "threshold: threshold ({threshold}) and value ({value}) must be finite"
        )));
    }
    let out_buf =
        input.with_view(|vx| dispatch_flex_sparse::run_threshold_fwd(vx, threshold, value))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        Some(Arc::new(ThresholdBackward {
            state: SavedSlot::new((input.clone(), SavedTensor::save(input)?)),
            threshold,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        input.shape().clone(),
        input.dtype(),
        grad_fn,
    ))
}

/// In-place `threshold_(input, threshold, value)` with version bump and autograd leaf guards.
pub fn threshold_(input: &Tensor, threshold_val: f64, value: f64) -> FireResult<()> {
    input.ensure_inplace_allowed("threshold_")?;
    let out = no_grad(|| threshold(input, threshold_val, value))?;
    input.copy_(&out)
}

struct RreluBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for RreluBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x, saved_noise) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let x = saved_x.check_and_get()?;
        let noise = saved_noise.check_and_get()?;
        if is_grad_enabled() {
            let pos = no_grad(|| x.gt_scalar(0.0))?;
            return Ok(vec![Some(Tensor::where_cond(
                &pos,
                grad_output,
                &grad_output.mul(noise)?,
            )?)]);
        }
        let buf = Tensor::with_three_views(grad_output, x, noise, |vgo, vx, vn| {
            dispatch_flex_sparse::run_rrelu_bwd(vgo, vx, vn)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Randomized Leaky ReLU matching `torch.nn.functional.rrelu`.
///
/// During training (`training == true`), negative entries are scaled by per-element uniform noise
/// in `[lower, upper)`. During evaluation (`training == false`), uses midpoint slope
/// `(lower + upper) / 2`.
pub fn rrelu(
    input: &Tensor,
    lower: f64,
    upper: f64,
    training: bool,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_dtype("rrelu", input)?;
    if !lower.is_finite() || !upper.is_finite() || lower > upper {
        return Err(FireError::InvalidArgument(format!(
            "rrelu: requires finite lower <= upper, got lower={lower}, upper={upper}"
        )));
    }
    let noise = no_grad(|| -> FireResult<Tensor> {
        if !training || input.numel() == 0 || input.device() == Device::Meta || lower == upper {
            let mid = 0.5 * (lower + upper);
            return Tensor::full_like(input, mid);
        }
        let span = upper - lower;
        let vals = with_opt_generator(generator, |rng| {
            let mut out = Vec::with_capacity(input.numel());
            for _ in 0..input.numel() {
                out.push(lower + uniform_01_f64(rng) * span);
            }
            Ok(out)
        })?;
        f64_vec_to_tensor(&vals, input.dims(), input.dtype(), input.device())
    })?;

    let out_buf = Tensor::with_two_views(input, &noise, |vx, vn| {
        dispatch_flex_sparse::run_rrelu_fwd(vx, vn)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        Some(Arc::new(RreluBackward {
            state: SavedSlot::new((
                input.clone(),
                SavedTensor::save(input)?,
                SavedTensor::save(&noise)?,
            )),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        input.shape().clone(),
        input.dtype(),
        grad_fn,
    ))
}

/// In-place `rrelu_(input, lower, upper, training, generator)` with version bump and leaf guards.
pub fn rrelu_(
    input: &Tensor,
    lower: f64,
    upper: f64,
    training: bool,
    generator: Option<&mut Generator>,
) -> FireResult<()> {
    input.ensure_inplace_allowed("rrelu_")?;
    let out = no_grad(|| rrelu(input, lower, upper, training, generator))?;
    input.copy_(&out)
}

// ============================================================================
// 5. Stochastic Tensor Ops: `binomial` & `poisson`
// ============================================================================

/// Draws independent `Binomial(count, prob)` samples elementwise (broadcasting `count` and `prob`),
/// matching `torch.binomial`.
pub fn binomial(
    count: &Tensor,
    prob: &Tensor,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_same_device("binomial", count, prob)?;
    validate_float_dtype("binomial", count)?;
    validate_float_dtype("binomial", prob)?;
    validate_same_dtype("binomial", count, prob)?;

    let out_shape = Shape::broadcast(count.shape(), prob.shape())?;
    let dev = count.device();
    let dtype = count.dtype();
    if dev == Device::Meta || out_shape.numel() == 0 {
        return Tensor::zeros(out_shape.dims(), dtype, dev);
    }

    crate::record_host_fallback(dev);
    let c_exp = no_grad(|| {
        if count.shape() == &out_shape {
            Ok(count.clone())
        } else {
            count.expand(out_shape.dims())
        }
    })?;
    let p_exp = no_grad(|| {
        if prob.shape() == &out_shape {
            Ok(prob.clone())
        } else {
            prob.expand(out_shape.dims())
        }
    })?;
    let c_vals = c_exp.to_f64_vec()?;
    let p_vals = p_exp.to_f64_vec()?;

    let samples = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(c_vals.len());
        for (&cf, &pf) in c_vals.iter().zip(&p_vals) {
            if !cf.is_finite() || cf < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "binomial: count must be finite and >= 0, got {cf}"
                )));
            }
            if !pf.is_finite() || !(0.0..=1.0).contains(&pf) {
                return Err(FireError::InvalidArgument(format!(
                    "binomial: prob must be in [0, 1], got {pf}"
                )));
            }
            let sample = if pf == 0.0 {
                0.0
            } else if pf == 1.0 {
                cf.floor()
            } else if cf >= (1u64 << 53) as f64 {
                (cf * pf + cf.sqrt() * (pf * (1.0 - pf)).sqrt() * normal_f64(rng))
                    .round()
                    .clamp(0.0, cf)
            } else {
                let n = cf.floor() as u64;
                sample_binomial_f64(n, pf, rng)
            };
            out.push(sample);
        }
        Ok(out)
    })?;
    f64_vec_to_tensor(&samples, out_shape.dims(), dtype, dev)
}

/// Draws independent `Poisson(rates)` samples elementwise, matching `torch.poisson`.
pub fn poisson(rates: &Tensor, generator: Option<&mut Generator>) -> FireResult<Tensor> {
    validate_float_dtype("poisson", rates)?;
    let dev = rates.device();
    let dtype = rates.dtype();
    if dev == Device::Meta || rates.numel() == 0 {
        return Tensor::zeros(rates.dims(), dtype, dev);
    }

    crate::record_host_fallback(dev);
    let rate_vals = rates.to_f64_vec()?;
    let samples = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(rate_vals.len());
        for &r in &rate_vals {
            if !r.is_finite() || r < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "poisson: rate must be finite and >= 0, got {r}"
                )));
            }
            out.push(sample_poisson_f64(r, rng));
        }
        Ok(out)
    })?;
    f64_vec_to_tensor(&samples, rates.dims(), dtype, dev)
}

// ============================================================================
// 6. Convenient `impl Tensor` Forwarding Methods
// ============================================================================

impl Tensor {
    /// Elementwise `threshold(self, threshold, value)`, matching `torch.nn.functional.threshold`.
    pub fn threshold(&self, thresh: f64, value: f64) -> FireResult<Self> {
        threshold(self, thresh, value)
    }

    /// In-place `threshold_(threshold, value)`.
    pub fn threshold_(&self, thresh: f64, value: f64) -> FireResult<()> {
        threshold_(self, thresh, value)
    }

    /// Randomized Leaky ReLU matching `torch.nn.functional.rrelu`.
    pub fn rrelu(
        &self,
        lower: f64,
        upper: f64,
        training: bool,
        generator: Option<&mut Generator>,
    ) -> FireResult<Self> {
        rrelu(self, lower, upper, training, generator)
    }

    /// In-place `rrelu_(lower, upper, training, generator)`.
    pub fn rrelu_(
        &self,
        lower: f64,
        upper: f64,
        training: bool,
        generator: Option<&mut Generator>,
    ) -> FireResult<()> {
        rrelu_(self, lower, upper, training, generator)
    }

    /// Elementwise `Poisson(self)` sampler matching `torch.poisson`.
    pub fn poisson(&self, generator: Option<&mut Generator>) -> FireResult<Self> {
        poisson(self, generator)
    }
}

// ============================================================================
// 7. Bit-Exact `SobolEngine` (Joe-Kuo D(6), MAXDIM = 1111, MAXBIT = 30)
// ============================================================================

/// Low-discrepancy Sobol quasi-random sequence generator matching
/// `torch.quasirandom.SobolEngine(dimension, scramble, seed)` bit-for-bit up to 1111 dimensions.
///
/// Uses the exact Joe & Kuo `new-joe-kuo-6.21201` primitive polynomials and initial direction
/// numbers from PyTorch (`SobolEngineOpsUtils.cpp`) with Bratley & Fox Algorithm 659 Gray-code
/// generation and optional Owen linear scrambling.
#[derive(Debug, Clone)]
pub struct SobolEngine {
    dimension: usize,
    scramble: bool,
    seed: Option<u64>,
    sobolstate: Vec<[i64; SOBOL_MAXBIT]>,
    shift: Vec<i64>,
    quasi: Vec<i64>,
    num_generated: usize,
}

impl SobolEngine {
    /// Maximum bit depth (`30`), supporting up to `2^30 = 1_073_741_824` points.
    pub const MAXBIT: usize = SOBOL_MAXBIT;
    /// Maximum supported dimensionality (`1111`) using exact Joe-Kuo D(6) direction numbers.
    pub const MAXDIM: usize = SOBOL_MAXDIM;

    /// Constructs a new [`SobolEngine`] with `dimension` in `1..=Self::MAXDIM`.
    pub fn new(dimension: usize, scramble: bool, seed: Option<u64>) -> FireResult<Self> {
        if dimension == 0 || dimension > Self::MAXDIM {
            return Err(FireError::InvalidArgument(format!(
                "Supported range of dimensionality for SobolEngine is [1, {}], got {dimension}",
                Self::MAXDIM
            )));
        }

        let mut sobolstate = vec![[0i64; SOBOL_MAXBIT]; dimension];

        // Row 0: all ones before 2^(MAXBIT - 1 - j) scaling.
        sobolstate[0] = [1i64; SOBOL_MAXBIT];

        // Rows 1..dimension: exact Bratley-Fox recurrence from PyTorch `SobolEngineOps.cpp`.
        let mut init_cursor = 0usize;
        for (d, row) in sobolstate.iter_mut().enumerate().skip(1) {
            let p = i64::from(SOBOL_POLY[d]);
            let m = (u16::BITS - SOBOL_POLY[d].leading_zeros()) as usize - 1;
            for slot in row.iter_mut().take(m) {
                *slot = i64::from(SOBOL_INIT_FLAT[init_cursor]);
                init_cursor += 1;
            }
            for j in m..SOBOL_MAXBIT {
                let mut newv = row[j - m];
                let mut pow2 = 1i64;
                for k in 0..m {
                    pow2 <<= 1;
                    if ((p >> (m - 1 - k)) & 1) != 0 {
                        newv ^= pow2 * row[j - k - 1];
                    }
                }
                row[j] = newv;
            }
        }

        // Scale column j by 2^(MAXBIT - 1 - j).
        for row in &mut sobolstate {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot <<= SOBOL_MAXBIT - 1 - j;
            }
        }

        let mut shift = vec![0i64; dimension];
        if scramble {
            let mut scramble_fn = |rng: &mut Generator| -> FireResult<()> {
                // Random 30-bit digital shift per dimension.
                for s_slot in &mut shift {
                    *s_slot = (rng.next_u64() & ((1u64 << SOBOL_MAXBIT) - 1)) as i64;
                }
                // Owen linear scrambling via random unit-diagonal lower-triangular binary matrices.
                let mut ltm_dots = [0i64; SOBOL_MAXBIT];
                for row in &mut sobolstate {
                    for (p, dot_slot) in ltm_dots.iter_mut().enumerate() {
                        // Diagonal bit at column p corresponds to bit (MAXBIT - 1 - p).
                        let mut bits = 1i64 << (SOBOL_MAXBIT - 1 - p);
                        for k in 0..p {
                            if (rng.next_u64() & 1) != 0 {
                                bits |= 1i64 << (SOBOL_MAXBIT - 1 - k);
                            }
                        }
                        *dot_slot = bits;
                    }
                    for v_slot in row.iter_mut() {
                        let vdj = *v_slot;
                        let mut l = 1i64;
                        let mut t2 = 0i64;
                        for p in (0..SOBOL_MAXBIT).rev() {
                            let t1 = i64::from((ltm_dots[p] & vdj).count_ones() & 1);
                            t2 += t1 * l;
                            l <<= 1;
                        }
                        *v_slot = t2;
                    }
                }
                Ok(())
            };

            match seed {
                Some(s) => {
                    let mut rng = Generator::new(s);
                    scramble_fn(&mut rng)?;
                }
                None => with_default_generator(scramble_fn)?,
            }
        }

        let quasi = shift.clone();
        Ok(Self {
            dimension,
            scramble,
            seed,
            sobolstate,
            shift,
            quasi,
            num_generated: 0,
        })
    }

    /// Dimensionality of generated Sobol points.
    #[inline]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Total number of Sobol points drawn or fast-forwarded since initialization / last [`Self::reset`].
    #[inline]
    pub fn num_generated(&self) -> usize {
        self.num_generated
    }

    /// Returns `true` if Owen scrambling is enabled.
    #[inline]
    pub fn scramble(&self) -> bool {
        self.scramble
    }

    /// Returns the optional scrambling seed passed to [`Self::new`].
    #[inline]
    pub fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Resets the engine state back to point 0 (preserving scrambling matrices & shift).
    pub fn reset(&mut self) -> &mut Self {
        self.quasi.copy_from_slice(&self.shift);
        self.num_generated = 0;
        self
    }

    /// Advances the Sobol state by `n` points without materializing an output tensor.
    pub fn fast_forward(&mut self, n: usize) -> FireResult<&mut Self> {
        if n == 0 {
            return Ok(self);
        }
        let next_total = self.num_generated.checked_add(n).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points"
            ))
        })?;
        if next_total > SOBOL_LARGEST_NUMBER {
            return Err(FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points (requested {next_total})"
            )));
        }

        let (start_g, steps) = if self.num_generated == 0 {
            (0usize, n - 1)
        } else {
            (self.num_generated - 1, n)
        };
        for step in 0..steps {
            let g = (start_g + step) as u64;
            let l = (!g).trailing_zeros() as usize;
            for (q_slot, row) in self.quasi.iter_mut().zip(&self.sobolstate) {
                *q_slot ^= row[l];
            }
        }
        self.num_generated = next_total;
        Ok(self)
    }

    /// Draws `n` points of shape `[n, dimension]` in `dtype` (`F32`, `F64`, `F16`, `BF16`) on `device`.
    pub fn draw(&mut self, n: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
        if !dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SobolEngine::draw requires a floating-point dtype, got {dtype}"
            )));
        }
        let next_total = self.num_generated.checked_add(n).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points"
            ))
        })?;
        if next_total > SOBOL_LARGEST_NUMBER {
            return Err(FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points (requested {next_total})"
            )));
        }
        let out_shape = Shape::try_new(&[n, self.dimension])?;
        if n == 0 {
            return Tensor::zeros(out_shape.dims(), dtype, device);
        }
        if device == Device::Meta {
            self.fast_forward(n)?;
            return Tensor::zeros(out_shape.dims(), dtype, Device::Meta);
        }

        let byte_len = checked_byte_len(out_shape.numel(), dtype)?;
        let mut bytes = Vec::with_capacity(byte_len);
        const RECIPD_F32: f32 = 1.0f32 / (SOBOL_LARGEST_NUMBER as f32);
        const RECIPD_F64: f64 = 1.0f64 / (SOBOL_LARGEST_NUMBER as f64);

        let push_quasi = |quasi: &[i64], dst: &mut Vec<u8>| match dtype {
            DType::F32 => {
                for &q in quasi {
                    let v = (q as f32) * RECIPD_F32;
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            DType::F64 => {
                for &q in quasi {
                    let v = (q as f64) * RECIPD_F64;
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            DType::F16 => {
                for &q in quasi {
                    let v = (q as f32) * RECIPD_F32;
                    dst.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
                }
            }
            DType::BF16 => {
                for &q in quasi {
                    let v = (q as f32) * RECIPD_F32;
                    dst.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            _ => {
                for &q in quasi {
                    let v = (q as f64) * RECIPD_F64;
                    let (pat, width) = encode_scalar(v, dtype);
                    dst.extend_from_slice(&pat[..width]);
                }
            }
        };

        let (start_g, steps) = if self.num_generated == 0 {
            push_quasi(&self.quasi, &mut bytes);
            (0usize, n - 1)
        } else {
            (self.num_generated - 1, n)
        };

        for step in 0..steps {
            let g = (start_g + step) as u64;
            let l = (!g).trailing_zeros() as usize;
            for (q_slot, row) in self.quasi.iter_mut().zip(&self.sobolstate) {
                *q_slot ^= row[l];
            }
            push_quasi(&self.quasi, &mut bytes);
        }

        self.num_generated = next_total;
        Tensor::from_bytes(&bytes, out_shape.dims(), dtype, device)
    }

    /// Draws `2^m` Sobol points verifying the Sobol balance invariant (`num_generated + 2^m` is a power of 2).
    pub fn draw_base2(&mut self, m: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
        if m > Self::MAXBIT {
            return Err(FireError::InvalidArgument(format!(
                "SobolEngine::draw_base2 exponent m={m} exceeds MAXBIT={}",
                Self::MAXBIT
            )));
        }
        let n = 1usize << m;
        let total_n = self.num_generated.checked_add(n).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points"
            ))
        })?;
        if total_n == 0 || (total_n & (total_n - 1)) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "The balance properties of Sobol' points require total_n to be a power of 2; {} points already generated, {} + 2^{m} = {total_n}",
                self.num_generated, self.num_generated
            )));
        }
        self.draw(n, dtype, device)
    }
}

// ============================================================================
// Exact Joe-Kuo D(6) Sobol Tables (PyTorch `SobolEngineOpsUtils.cpp`, MAXDIM = 1111)
// ============================================================================

const SOBOL_MAXDIM: usize = 1111;
const SOBOL_MAXBIT: usize = 30;
const SOBOL_LARGEST_NUMBER: usize = 1usize << SOBOL_MAXBIT;

#[rustfmt::skip]
const SOBOL_POLY: [u16; 1111] = [
    1, 3, 7, 11, 13, 19, 25, 37, 41, 47, 55, 59, 61, 67, 91, 97,
    103, 109, 115, 131, 137, 143, 145, 157, 167, 171, 185, 191, 193, 203, 211, 213,
    229, 239, 241, 247, 253, 285, 299, 301, 333, 351, 355, 357, 361, 369, 391, 397,
    425, 451, 463, 487, 501, 529, 539, 545, 557, 563, 601, 607, 617, 623, 631, 637,
    647, 661, 675, 677, 687, 695, 701, 719, 721, 731, 757, 761, 787, 789, 799, 803,
    817, 827, 847, 859, 865, 875, 877, 883, 895, 901, 911, 949, 953, 967, 971, 973,
    981, 985, 995, 1001, 1019, 1033, 1051, 1063, 1069, 1125, 1135, 1153, 1163, 1221, 1239, 1255,
    1267, 1279, 1293, 1305, 1315, 1329, 1341, 1347, 1367, 1387, 1413, 1423, 1431, 1441, 1479, 1509,
    1527, 1531, 1555, 1557, 1573, 1591, 1603, 1615, 1627, 1657, 1663, 1673, 1717, 1729, 1747, 1759,
    1789, 1815, 1821, 1825, 1849, 1863, 1869, 1877, 1881, 1891, 1917, 1933, 1939, 1969, 2011, 2035,
    2041, 2053, 2071, 2091, 2093, 2119, 2147, 2149, 2161, 2171, 2189, 2197, 2207, 2217, 2225, 2255,
    2257, 2273, 2279, 2283, 2293, 2317, 2323, 2341, 2345, 2363, 2365, 2373, 2377, 2385, 2395, 2419,
    2421, 2431, 2435, 2447, 2475, 2477, 2489, 2503, 2521, 2533, 2551, 2561, 2567, 2579, 2581, 2601,
    2633, 2657, 2669, 2681, 2687, 2693, 2705, 2717, 2727, 2731, 2739, 2741, 2773, 2783, 2793, 2799,
    2801, 2811, 2819, 2825, 2833, 2867, 2879, 2881, 2891, 2905, 2911, 2917, 2927, 2941, 2951, 2955,
    2963, 2965, 2991, 2999, 3005, 3017, 3035, 3037, 3047, 3053, 3083, 3085, 3097, 3103, 3159, 3169,
    3179, 3187, 3205, 3209, 3223, 3227, 3229, 3251, 3263, 3271, 3277, 3283, 3285, 3299, 3305, 3319,
    3331, 3343, 3357, 3367, 3373, 3393, 3399, 3413, 3417, 3427, 3439, 3441, 3475, 3487, 3497, 3515,
    3517, 3529, 3543, 3547, 3553, 3559, 3573, 3589, 3613, 3617, 3623, 3627, 3635, 3641, 3655, 3659,
    3669, 3679, 3697, 3707, 3709, 3713, 3731, 3743, 3747, 3771, 3791, 3805, 3827, 3833, 3851, 3865,
    3889, 3895, 3933, 3947, 3949, 3957, 3971, 3985, 3991, 3995, 4007, 4013, 4021, 4045, 4051, 4069,
    4073, 4179, 4201, 4219, 4221, 4249, 4305, 4331, 4359, 4383, 4387, 4411, 4431, 4439, 4449, 4459,
    4485, 4531, 4569, 4575, 4621, 4663, 4669, 4711, 4723, 4735, 4793, 4801, 4811, 4879, 4893, 4897,
    4921, 4927, 4941, 4977, 5017, 5027, 5033, 5127, 5169, 5175, 5199, 5213, 5223, 5237, 5287, 5293,
    5331, 5391, 5405, 5453, 5523, 5573, 5591, 5597, 5611, 5641, 5703, 5717, 5721, 5797, 5821, 5909,
    5913, 5955, 5957, 6005, 6025, 6061, 6067, 6079, 6081, 6231, 6237, 6289, 6295, 6329, 6383, 6427,
    6453, 6465, 6501, 6523, 6539, 6577, 6589, 6601, 6607, 6631, 6683, 6699, 6707, 6761, 6795, 6865,
    6881, 6901, 6923, 6931, 6943, 6999, 7057, 7079, 7103, 7105, 7123, 7173, 7185, 7191, 7207, 7245,
    7303, 7327, 7333, 7355, 7365, 7369, 7375, 7411, 7431, 7459, 7491, 7505, 7515, 7541, 7557, 7561,
    7701, 7705, 7727, 7749, 7761, 7783, 7795, 7823, 7907, 7953, 7963, 7975, 8049, 8089, 8123, 8125,
    8137, 8219, 8231, 8245, 8275, 8293, 8303, 8331, 8333, 8351, 8357, 8367, 8379, 8381, 8387, 8393,
    8417, 8435, 8461, 8469, 8489, 8495, 8507, 8515, 8551, 8555, 8569, 8585, 8599, 8605, 8639, 8641,
    8647, 8653, 8671, 8675, 8689, 8699, 8729, 8741, 8759, 8765, 8771, 8795, 8797, 8825, 8831, 8841,
    8855, 8859, 8883, 8895, 8909, 8943, 8951, 8955, 8965, 8999, 9003, 9031, 9045, 9049, 9071, 9073,
    9085, 9095, 9101, 9109, 9123, 9129, 9137, 9143, 9147, 9185, 9197, 9209, 9227, 9235, 9247, 9253,
    9257, 9277, 9297, 9303, 9313, 9325, 9343, 9347, 9371, 9373, 9397, 9407, 9409, 9415, 9419, 9443,
    9481, 9495, 9501, 9505, 9517, 9529, 9555, 9557, 9571, 9585, 9591, 9607, 9611, 9621, 9625, 9631,
    9647, 9661, 9669, 9679, 9687, 9707, 9731, 9733, 9745, 9773, 9791, 9803, 9811, 9817, 9833, 9847,
    9851, 9863, 9875, 9881, 9905, 9911, 9917, 9923, 9963, 9973, 10003, 10025, 10043, 10063, 10071, 10077,
    10091, 10099, 10105, 10115, 10129, 10145, 10169, 10183, 10187, 10207, 10223, 10225, 10247, 10265, 10271, 10275,
    10289, 10299, 10301, 10309, 10343, 10357, 10373, 10411, 10413, 10431, 10445, 10453, 10463, 10467, 10473, 10491,
    10505, 10511, 10513, 10523, 10539, 10549, 10559, 10561, 10571, 10581, 10615, 10621, 10625, 10643, 10655, 10671,
    10679, 10685, 10691, 10711, 10739, 10741, 10755, 10767, 10781, 10785, 10803, 10805, 10829, 10857, 10863, 10865,
    10875, 10877, 10917, 10921, 10929, 10949, 10967, 10971, 10987, 10995, 11009, 11029, 11043, 11045, 11055, 11063,
    11075, 11081, 11117, 11135, 11141, 11159, 11163, 11181, 11187, 11225, 11237, 11261, 11279, 11297, 11307, 11309,
    11327, 11329, 11341, 11377, 11403, 11405, 11413, 11427, 11439, 11453, 11461, 11473, 11479, 11489, 11495, 11499,
    11533, 11545, 11561, 11567, 11575, 11579, 11589, 11611, 11623, 11637, 11657, 11663, 11687, 11691, 11701, 11747,
    11761, 11773, 11783, 11795, 11797, 11817, 11849, 11855, 11867, 11869, 11873, 11883, 11919, 11921, 11927, 11933,
    11947, 11955, 11961, 11999, 12027, 12029, 12037, 12041, 12049, 12055, 12095, 12097, 12107, 12109, 12121, 12127,
    12133, 12137, 12181, 12197, 12207, 12209, 12239, 12253, 12263, 12269, 12277, 12287, 12295, 12309, 12313, 12335,
    12361, 12367, 12391, 12409, 12415, 12433, 12449, 12469, 12479, 12481, 12499, 12505, 12517, 12527, 12549, 12559,
    12597, 12615, 12621, 12639, 12643, 12657, 12667, 12707, 12713, 12727, 12741, 12745, 12763, 12769, 12779, 12781,
    12787, 12799, 12809, 12815, 12829, 12839, 12857, 12875, 12883, 12889, 12901, 12929, 12947, 12953, 12959, 12969,
    12983, 12987, 12995, 13015, 13019, 13031, 13063, 13077, 13103, 13137, 13149, 13173, 13207, 13211, 13227, 13241,
    13249, 13255, 13269, 13283, 13285, 13303, 13307, 13321, 13339, 13351, 13377, 13389, 13407, 13417, 13431, 13435,
    13447, 13459, 13465, 13477, 13501, 13513, 13531, 13543, 13561, 13581, 13599, 13605, 13617, 13623, 13637, 13647,
    13661, 13677, 13683, 13695, 13725, 13729, 13753, 13773, 13781, 13785, 13795, 13801, 13807, 13825, 13835, 13855,
    13861, 13871, 13883, 13897, 13905, 13915, 13939, 13941, 13969, 13979, 13981, 13997, 14027, 14035, 14037, 14051,
    14063, 14085, 14095, 14107, 14113, 14125, 14137, 14145, 14151, 14163, 14193, 14199, 14219, 14229, 14233, 14243,
    14277, 14287, 14289, 14295, 14301, 14305, 14323, 14339, 14341, 14359, 14365, 14375, 14387, 14411, 14425, 14441,
    14449, 14499, 14513, 14523, 14537, 14543, 14561, 14579, 14585, 14593, 14599, 14603, 14611, 14641, 14671, 14695,
    14701, 14723, 14725, 14743, 14753, 14759, 14765, 14795, 14797, 14803, 14831, 14839, 14845, 14855, 14889, 14895,
    14909, 14929, 14941, 14945, 14951, 14963, 14965, 14985, 15033, 15039, 15053, 15059, 15061, 15071, 15077, 15081,
    15099, 15121, 15147, 15149, 15157, 15167, 15187, 15193, 15203, 15205, 15215, 15217, 15223, 15243, 15257, 15269,
    15273, 15287, 15291, 15313, 15335, 15347, 15359, 15373, 15379, 15381, 15391, 15395, 15397, 15419, 15439, 15453,
    15469, 15491, 15503, 15517, 15527, 15531, 15545, 15559, 15593, 15611, 15613, 15619, 15639, 15643, 15649, 15661,
    15667, 15669, 15681, 15693, 15717, 15721, 15741, 15745, 15765, 15793, 15799, 15811, 15825, 15835, 15847, 15851,
    15865, 15877, 15881, 15887, 15899, 15915, 15935, 15937, 15955, 15973, 15977, 16011, 16035, 16061, 16069, 16087,
    16093, 16097, 16121, 16141, 16153, 16159, 16165, 16183, 16189, 16195, 16197, 16201, 16209, 16215, 16225, 16259,
    16265, 16273, 16299, 16309, 16355, 16375, 16381,
];

#[rustfmt::skip]
static SOBOL_INIT_FLAT: [u16; 13223] = [
    1, 1, 3, 1, 3, 1, 1, 1, 1, 1, 1, 3, 3, 1, 3, 5,
    13, 1, 1, 5, 5, 17, 1, 1, 5, 5, 5, 1, 1, 7, 11, 19,
    1, 1, 5, 1, 1, 1, 1, 1, 3, 11, 1, 3, 5, 5, 31, 1,
    3, 3, 9, 7, 49, 1, 1, 1, 15, 21, 21, 1, 3, 1, 13, 27,
    49, 1, 1, 1, 15, 7, 5, 1, 3, 1, 15, 13, 25, 1, 1, 5,
    5, 19, 61, 1, 3, 7, 11, 23, 15, 103, 1, 3, 7, 13, 13, 15,
    69, 1, 1, 3, 13, 7, 35, 63, 1, 3, 5, 9, 1, 25, 53, 1,
    3, 1, 13, 9, 35, 107, 1, 3, 1, 5, 27, 61, 31, 1, 1, 5,
    11, 19, 41, 61, 1, 3, 5, 3, 3, 13, 69, 1, 1, 7, 13, 1,
    19, 1, 1, 3, 7, 5, 13, 19, 59, 1, 1, 3, 9, 25, 29, 41,
    1, 3, 5, 13, 23, 1, 55, 1, 3, 7, 3, 13, 59, 17, 1, 3,
    1, 3, 5, 53, 69, 1, 1, 5, 5, 23, 33, 13, 1, 1, 7, 7,
    1, 61, 123, 1, 1, 7, 9, 13, 61, 49, 1, 3, 3, 5, 3, 55,
    33, 1, 3, 1, 15, 31, 13, 49, 245, 1, 3, 5, 15, 31, 59, 63,
    97, 1, 3, 1, 11, 11, 11, 77, 249, 1, 3, 1, 11, 27, 43, 71,
    9, 1, 1, 7, 15, 21, 11, 81, 45, 1, 3, 7, 3, 25, 31, 65,
    79, 1, 3, 1, 1, 19, 11, 3, 205, 1, 1, 5, 9, 19, 21, 29,
    157, 1, 3, 7, 11, 1, 33, 89, 185, 1, 3, 3, 3, 15, 9, 79,
    71, 1, 3, 7, 11, 15, 39, 119, 27, 1, 1, 3, 1, 11, 31, 97,
    225, 1, 1, 1, 3, 23, 43, 57, 177, 1, 3, 7, 7, 17, 17, 37,
    71, 1, 3, 1, 5, 27, 63, 123, 213, 1, 1, 3, 5, 11, 43, 53,
    133, 1, 3, 5, 5, 29, 17, 47, 173, 479, 1, 3, 3, 11, 3, 1,
    109, 9, 69, 1, 1, 1, 5, 17, 39, 23, 5, 343, 1, 3, 1, 5,
    25, 15, 31, 103, 499, 1, 1, 1, 11, 11, 17, 63, 105, 183, 1, 1,
    5, 11, 9, 29, 97, 231, 363, 1, 1, 5, 15, 19, 45, 41, 7, 383,
    1, 3, 7, 7, 31, 19, 83, 137, 221, 1, 1, 1, 3, 23, 15, 111,
    223, 83, 1, 1, 5, 13, 31, 15, 55, 25, 161, 1, 1, 3, 13, 25,
    47, 39, 87, 257, 1, 1, 1, 11, 21, 53, 125, 249, 293, 1, 1, 7,
    11, 11, 7, 57, 79, 323, 1, 1, 5, 5, 17, 13, 81, 3, 131, 1,
    1, 7, 13, 23, 7, 65, 251, 475, 1, 3, 5, 1, 9, 43, 3, 149,
    11, 1, 1, 3, 13, 31, 13, 13, 255, 487, 1, 3, 3, 1, 5, 63,
    89, 91, 127, 1, 1, 3, 3, 1, 19, 123, 127, 237, 1, 1, 5, 7,
    23, 31, 37, 243, 289, 1, 1, 5, 11, 17, 53, 117, 183, 491, 1, 1,
    1, 5, 1, 13, 13, 209, 345, 1, 1, 3, 15, 1, 57, 115, 7, 33,
    1, 3, 1, 11, 7, 43, 81, 207, 175, 1, 3, 1, 1, 15, 27, 63,
    255, 49, 1, 3, 5, 3, 27, 61, 105, 171, 305, 1, 1, 5, 3, 1,
    3, 57, 249, 149, 1, 1, 3, 5, 5, 57, 15, 13, 159, 1, 1, 1,
    11, 7, 11, 105, 141, 225, 1, 3, 3, 5, 27, 59, 121, 101, 271, 1,
    3, 5, 9, 11, 49, 51, 59, 115, 1, 1, 7, 1, 23, 45, 125, 71,
    419, 1, 1, 3, 5, 23, 5, 105, 109, 75, 1, 1, 7, 15, 7, 11,
    67, 121, 453, 1, 3, 7, 3, 9, 13, 31, 27, 449, 1, 3, 1, 15,
    19, 39, 39, 89, 15, 1, 1, 1, 1, 1, 33, 73, 145, 379, 1, 3,
    1, 15, 15, 43, 29, 13, 483, 1, 1, 7, 3, 19, 27, 85, 131, 431,
    1, 3, 3, 3, 5, 35, 23, 195, 349, 1, 3, 3, 7, 9, 27, 39,
    59, 297, 1, 1, 3, 9, 11, 17, 13, 241, 157, 1, 3, 7, 15, 25,
    57, 33, 189, 213, 1, 1, 7, 1, 9, 55, 73, 83, 217, 1, 3, 3,
    13, 19, 27, 23, 113, 249, 1, 3, 5, 3, 23, 43, 3, 253, 479, 1,
    1, 5, 5, 11, 5, 45, 117, 217, 1, 3, 3, 7, 29, 37, 33, 123,
    147, 1, 3, 1, 15, 5, 5, 37, 227, 223, 459, 1, 1, 7, 5, 5,
    39, 63, 255, 135, 487, 1, 3, 1, 7, 9, 7, 87, 249, 217, 599, 1,
    1, 3, 13, 9, 47, 7, 225, 363, 247, 1, 3, 7, 13, 19, 13, 9,
    67, 9, 737, 1, 3, 5, 5, 19, 59, 7, 41, 319, 677, 1, 1, 5,
    3, 31, 63, 15, 43, 207, 789, 1, 1, 7, 9, 13, 39, 3, 47, 497,
    169, 1, 3, 1, 7, 21, 17, 97, 19, 415, 905, 1, 3, 7, 1, 3,
    31, 71, 111, 165, 127, 1, 1, 5, 11, 1, 61, 83, 119, 203, 847, 1,
    3, 3, 13, 9, 61, 19, 97, 47, 35, 1, 1, 7, 7, 15, 29, 63,
    95, 417, 469, 1, 3, 1, 9, 25, 9, 71, 57, 213, 385, 1, 3, 5,
    13, 31, 47, 101, 57, 39, 341, 1, 1, 3, 3, 31, 57, 125, 173, 365,
    551, 1, 3, 7, 1, 13, 57, 67, 157, 451, 707, 1, 1, 1, 7, 21,
    13, 105, 89, 429, 965, 1, 1, 5, 9, 17, 51, 45, 119, 157, 141, 1,
    3, 7, 7, 13, 45, 91, 9, 129, 741, 1, 3, 7, 1, 23, 57, 67,
    141, 151, 571, 1, 1, 3, 11, 17, 47, 93, 107, 375, 157, 1, 3, 3,
    5, 11, 21, 43, 51, 169, 915, 1, 1, 5, 3, 15, 55, 101, 67, 455,
    625, 1, 3, 5, 9, 1, 23, 29, 47, 345, 595, 1, 3, 7, 7, 5,
    49, 29, 155, 323, 589, 1, 3, 3, 7, 5, 41, 127, 61, 261, 717, 1,
    3, 7, 7, 17, 23, 117, 67, 129, 1009, 1, 1, 3, 13, 11, 39, 21,
    207, 123, 305, 1, 1, 3, 9, 29, 3, 95, 47, 231, 73, 1, 3, 1,
    9, 1, 29, 117, 21, 441, 259, 1, 3, 1, 13, 21, 39, 125, 211, 439,
    723, 1, 1, 7, 3, 17, 63, 115, 89, 49, 773, 1, 3, 7, 13, 11,
    33, 101, 107, 63, 73, 1, 1, 5, 5, 13, 57, 63, 135, 437, 177, 1,
    1, 3, 7, 27, 63, 93, 47, 417, 483, 1, 1, 3, 1, 23, 29, 1,
    191, 49, 23, 1, 1, 3, 15, 25, 55, 9, 101, 219, 607, 1, 3, 1,
    7, 7, 19, 51, 251, 393, 307, 1, 3, 3, 3, 25, 55, 17, 75, 337,
    3, 1, 1, 1, 13, 25, 17, 65, 45, 479, 413, 1, 1, 7, 7, 27,
    49, 99, 161, 213, 727, 1, 3, 5, 1, 23, 5, 43, 41, 251, 857, 1,
    3, 3, 7, 11, 61, 39, 87, 383, 835, 1, 1, 3, 15, 13, 7, 29,
    7, 505, 923, 1, 3, 7, 1, 5, 31, 47, 157, 445, 501, 1, 1, 3,
    7, 1, 43, 9, 147, 115, 605, 1, 3, 3, 13, 5, 1, 119, 211, 455,
    1001, 1, 1, 3, 5, 13, 19, 3, 243, 75, 843, 1, 3, 7, 7, 1,
    19, 91, 249, 357, 589, 1, 1, 1, 9, 1, 25, 109, 197, 279, 411, 1,
    3, 1, 15, 23, 57, 59, 135, 191, 75, 1, 1, 5, 15, 29, 21, 39,
    253, 383, 349, 1, 3, 3, 5, 19, 45, 61, 151, 199, 981, 1, 3, 5,
    13, 9, 61, 107, 141, 141, 1, 1, 3, 1, 11, 27, 25, 85, 105, 309,
    979, 1, 3, 3, 11, 19, 7, 115, 223, 349, 43, 1, 1, 7, 9, 21,
    39, 123, 21, 275, 927, 1, 1, 7, 13, 15, 41, 47, 243, 303, 437, 1,
    1, 1, 7, 7, 3, 15, 99, 409, 719, 1, 3, 3, 15, 27, 49, 113,
    123, 113, 67, 469, 1, 3, 7, 11, 3, 23, 87, 169, 119, 483, 199, 1,
    1, 5, 15, 7, 17, 109, 229, 179, 213, 741, 1, 1, 5, 13, 11, 17,
    25, 135, 403, 557, 1433, 1, 3, 1, 1, 1, 61, 67, 215, 189, 945, 1243,
    1, 1, 7, 13, 17, 33, 9, 221, 429, 217, 1679, 1, 1, 3, 11, 27,
    3, 15, 93, 93, 865, 1049, 1, 3, 7, 7, 25, 41, 121, 35, 373, 379,
    1547, 1, 3, 3, 9, 11, 35, 45, 205, 241, 9, 59, 1, 3, 1, 7,
    3, 51, 7, 177, 53, 975, 89, 1, 1, 3, 5, 27, 1, 113, 231, 299,
    759, 861, 1, 3, 3, 15, 25, 29, 5, 255, 139, 891, 2031, 1, 3, 1,
    1, 13, 9, 109, 193, 419, 95, 17, 1, 1, 7, 9, 3, 7, 29, 41,
    135, 839, 867, 1, 1, 7, 9, 25, 49, 123, 217, 113, 909, 215, 1, 1,
    7, 3, 23, 15, 43, 133, 217, 327, 901, 1, 1, 3, 3, 13, 53, 63,
    123, 477, 711, 1387, 1, 1, 3, 15, 7, 29, 75, 119, 181, 957, 247, 1,
    1, 1, 11, 27, 25, 109, 151, 267, 99, 1461, 1, 3, 7, 15, 5, 5,
    53, 145, 11, 725, 1501, 1, 3, 7, 1, 9, 43, 71, 229, 157, 607, 1835,
    1, 3, 3, 13, 25, 1, 5, 27, 471, 349, 127, 1, 1, 1, 1, 23,
    37, 9, 221, 269, 897, 1685, 1, 1, 3, 3, 31, 29, 51, 19, 311, 553,
    1969, 1, 3, 7, 5, 5, 55, 17, 39, 475, 671, 1529, 1, 1, 7, 1,
    1, 35, 47, 27, 437, 395, 1635, 1, 1, 7, 3, 13, 23, 43, 135, 327,
    139, 389, 1, 3, 7, 3, 9, 25, 91, 25, 429, 219, 513, 1, 1, 3,
    5, 13, 29, 119, 201, 277, 157, 2043, 1, 3, 5, 3, 29, 57, 13, 17,
    167, 739, 1031, 1, 3, 3, 5, 29, 21, 95, 27, 255, 679, 1531, 1, 3,
    7, 15, 9, 5, 21, 71, 61, 961, 1201, 1, 3, 5, 13, 15, 57, 33,
    93, 459, 867, 223, 1, 1, 1, 15, 17, 43, 127, 191, 67, 177, 1073, 1,
    1, 1, 15, 23, 7, 21, 199, 75, 293, 1611, 1, 3, 7, 13, 15, 39,
    21, 149, 65, 741, 319, 1, 3, 7, 11, 23, 13, 101, 89, 277, 519, 711,
    1, 3, 7, 15, 19, 27, 85, 203, 441, 97, 1895, 1, 3, 1, 3, 29,
    25, 21, 155, 11, 191, 197, 1, 1, 7, 5, 27, 11, 81, 101, 457, 675,
    1687, 1, 3, 1, 5, 25, 5, 65, 193, 41, 567, 781, 1, 3, 1, 5,
    11, 15, 113, 77, 411, 695, 1111, 1, 1, 3, 9, 11, 53, 119, 171, 55,
    297, 509, 1, 1, 1, 1, 11, 39, 113, 139, 165, 347, 595, 1, 3, 7,
    11, 9, 17, 101, 13, 81, 325, 1733, 1, 3, 1, 1, 21, 43, 115, 9,
    113, 907, 645, 1, 1, 7, 3, 9, 25, 117, 197, 159, 471, 475, 1, 3,
    1, 9, 11, 21, 57, 207, 485, 613, 1661, 1, 1, 7, 7, 27, 55, 49,
    223, 89, 85, 1523, 1, 1, 5, 3, 19, 41, 45, 51, 447, 299, 1355, 1,
    3, 1, 13, 1, 33, 117, 143, 313, 187, 1073, 1, 1, 7, 7, 5, 11,
    65, 97, 377, 377, 1501, 1, 3, 1, 1, 21, 35, 95, 65, 99, 23, 1239,
    1, 1, 5, 9, 3, 37, 95, 167, 115, 425, 867, 1, 3, 3, 13, 1,
    37, 27, 189, 81, 679, 773, 1, 1, 3, 11, 1, 61, 99, 233, 429, 969,
    49, 1, 1, 1, 7, 25, 63, 99, 165, 245, 793, 1143, 1, 1, 5, 11,
    11, 43, 55, 65, 71, 283, 273, 1, 1, 5, 5, 9, 3, 101, 251, 355,
    379, 1611, 1, 1, 1, 15, 21, 63, 85, 99, 49, 749, 1335, 1, 1, 5,
    13, 27, 9, 121, 43, 255, 715, 289, 1, 3, 1, 5, 27, 19, 17, 223,
    77, 571, 1415, 1, 1, 5, 3, 13, 59, 125, 251, 195, 551, 1737, 1, 3,
    3, 15, 13, 27, 49, 105, 389, 971, 755, 1, 3, 5, 15, 23, 43, 35,
    107, 447, 763, 253, 1, 3, 5, 11, 21, 3, 17, 39, 497, 407, 611, 1,
    1, 7, 13, 15, 31, 113, 17, 23, 507, 1995, 1, 1, 7, 15, 3, 15,
    31, 153, 423, 79, 503, 1, 1, 7, 9, 19, 25, 23, 171, 505, 923, 1989,
    1, 1, 5, 9, 21, 27, 121, 223, 133, 87, 697, 1, 1, 5, 5, 9,
    19, 107, 99, 319, 765, 1461, 1, 1, 3, 3, 19, 25, 3, 101, 171, 729,
    187, 1, 1, 3, 1, 13, 23, 85, 93, 291, 209, 37, 1, 1, 1, 15,
    25, 25, 77, 253, 333, 947, 1073, 1, 1, 3, 9, 17, 29, 55, 47, 255,
    305, 2037, 1, 3, 3, 9, 29, 63, 9, 103, 489, 939, 1523, 1, 3, 7,
    15, 7, 31, 89, 175, 369, 339, 595, 1, 3, 7, 13, 25, 5, 71, 207,
    251, 367, 665, 1, 3, 3, 3, 21, 25, 75, 35, 31, 321, 1603, 1, 1,
    1, 9, 11, 1, 65, 5, 11, 329, 535, 1, 1, 5, 3, 19, 13, 17,
    43, 379, 485, 383, 1, 3, 5, 13, 13, 9, 85, 147, 489, 787, 1133, 1,
    3, 1, 1, 5, 51, 37, 129, 195, 297, 1783, 1, 1, 3, 15, 19, 57,
    59, 181, 455, 697, 2033, 1, 3, 7, 1, 27, 9, 65, 145, 325, 189, 201,
    1, 3, 1, 15, 31, 23, 19, 5, 485, 581, 539, 1, 1, 7, 13, 11,
    15, 65, 83, 185, 847, 831, 1, 3, 5, 7, 7, 55, 73, 15, 303, 511,
    1905, 1, 3, 5, 9, 7, 21, 45, 15, 397, 385, 597, 1, 3, 7, 3,
    23, 13, 73, 221, 511, 883, 1265, 1, 1, 3, 11, 1, 51, 73, 185, 33,
    975, 1441, 1, 3, 3, 9, 19, 59, 21, 39, 339, 37, 143, 1, 1, 7,
    1, 31, 33, 19, 167, 117, 635, 639, 1, 1, 1, 3, 5, 13, 59, 83,
    355, 349, 1967, 1, 1, 1, 5, 19, 3, 53, 133, 97, 863, 983, 1, 3,
    1, 13, 9, 41, 91, 105, 173, 97, 625, 1, 1, 5, 3, 7, 49, 115,
    133, 71, 231, 1063, 1, 1, 7, 5, 17, 43, 47, 45, 497, 547, 757, 1,
    3, 5, 15, 21, 61, 123, 191, 249, 31, 631, 1, 3, 7, 9, 17, 7,
    11, 185, 127, 169, 1951, 1, 1, 5, 13, 11, 11, 9, 49, 29, 125, 791,
    1, 1, 1, 15, 31, 41, 13, 167, 273, 429, 57, 1, 3, 5, 3, 27,
    7, 35, 209, 65, 265, 1393, 1, 3, 1, 13, 31, 19, 53, 143, 135, 9,
    1021, 1, 1, 7, 13, 31, 5, 115, 153, 143, 957, 623, 1, 1, 5, 11,
    25, 19, 29, 31, 297, 943, 443, 1, 3, 3, 5, 21, 11, 127, 81, 479,
    25, 699, 1, 1, 3, 11, 25, 31, 97, 19, 195, 781, 705, 1, 1, 5,
    5, 31, 11, 75, 207, 197, 885, 2037, 1, 1, 1, 11, 9, 23, 29, 231,
    307, 17, 1497, 1, 1, 5, 11, 11, 43, 111, 233, 307, 523, 1259, 1, 1,
    7, 5, 1, 21, 107, 229, 343, 933, 217, 1, 1, 1, 11, 3, 21, 125,
    131, 405, 599, 1469, 1, 3, 5, 5, 9, 39, 33, 81, 389, 151, 811, 1,
    1, 7, 7, 7, 1, 59, 223, 265, 529, 2021, 1, 3, 1, 3, 9, 23,
    85, 181, 47, 265, 49, 1, 3, 5, 11, 19, 23, 9, 7, 157, 299, 1983,
    1, 3, 1, 5, 15, 5, 21, 105, 29, 339, 1041, 1, 1, 1, 1, 5,
    33, 65, 85, 111, 705, 479, 1, 1, 1, 7, 9, 35, 77, 87, 151, 321,
    101, 1, 1, 5, 7, 17, 1, 51, 197, 175, 811, 1229, 1, 3, 3, 15,
    23, 37, 85, 185, 239, 543, 731, 1, 3, 1, 7, 7, 55, 111, 109, 289,
    439, 243, 1, 1, 7, 11, 17, 53, 35, 217, 259, 853, 1667, 1, 3, 1,
    9, 1, 63, 87, 17, 73, 565, 1091, 1, 1, 3, 3, 11, 41, 1, 57,
    295, 263, 1029, 1, 1, 5, 1, 27, 45, 109, 161, 411, 421, 1395, 1, 3,
    5, 11, 25, 35, 47, 191, 339, 417, 1727, 1, 1, 5, 15, 21, 1, 93,
    251, 351, 217, 1767, 1, 3, 3, 11, 3, 7, 75, 155, 313, 211, 491, 1,
    3, 3, 5, 11, 9, 101, 161, 453, 913, 1067, 1, 1, 3, 1, 15, 45,
    127, 141, 163, 727, 1597, 1, 3, 3, 7, 1, 33, 63, 73, 73, 341, 1691,
    1, 3, 5, 13, 15, 39, 53, 235, 77, 99, 949, 1, 1, 5, 13, 31,
    17, 97, 13, 215, 301, 1927, 1, 1, 7, 1, 1, 37, 91, 93, 441, 251,
    1131, 1, 3, 7, 9, 25, 5, 105, 69, 81, 943, 1459, 1, 3, 7, 11,
    31, 43, 13, 209, 27, 1017, 501, 1, 1, 7, 15, 1, 33, 31, 233, 161,
    507, 387, 1, 3, 3, 5, 5, 53, 33, 177, 503, 627, 1927, 1, 1, 7,
    11, 7, 61, 119, 31, 457, 229, 1875, 1, 1, 5, 15, 19, 5, 53, 201,
    157, 885, 1057, 1, 3, 7, 9, 1, 35, 51, 113, 249, 425, 1009, 1, 3,
    5, 7, 21, 53, 37, 155, 119, 345, 631, 1, 3, 5, 7, 15, 31, 109,
    69, 503, 595, 1879, 1, 3, 3, 1, 25, 35, 65, 131, 403, 705, 503, 1,
    3, 7, 7, 19, 33, 11, 153, 45, 633, 499, 1, 3, 3, 5, 11, 3,
    29, 93, 487, 33, 703, 1, 1, 3, 15, 21, 53, 107, 179, 387, 927, 1757,
    1, 1, 3, 7, 21, 45, 51, 147, 175, 317, 361, 1, 1, 1, 7, 7,
    13, 15, 243, 269, 795, 1965, 1, 1, 3, 5, 19, 33, 57, 115, 443, 537,
    627, 1, 3, 3, 9, 3, 39, 25, 61, 185, 717, 1049, 1, 3, 7, 3,
    7, 37, 107, 153, 7, 269, 1581, 1, 1, 7, 3, 7, 41, 91, 41, 145,
    489, 1245, 1, 1, 5, 9, 7, 7, 105, 81, 403, 407, 283, 1, 1, 7,
    9, 27, 55, 29, 77, 193, 963, 949, 1, 1, 5, 3, 25, 51, 107, 63,
    403, 917, 815, 1, 1, 7, 3, 7, 61, 19, 51, 457, 599, 535, 1, 3,
    7, 1, 23, 51, 105, 153, 239, 215, 1847, 1, 1, 3, 5, 27, 23, 79,
    49, 495, 45, 1935, 1, 1, 1, 11, 11, 47, 55, 133, 495, 999, 1461, 1,
    1, 3, 15, 27, 51, 93, 17, 355, 763, 1675, 1, 3, 1, 3, 1, 3,
    79, 119, 499, 17, 995, 1, 1, 1, 1, 15, 43, 45, 17, 167, 973, 799,
    1, 1, 1, 3, 27, 49, 89, 29, 483, 913, 2023, 1, 1, 3, 3, 5,
    11, 75, 7, 41, 851, 611, 1, 3, 1, 3, 7, 57, 39, 123, 257, 283,
    507, 1, 3, 3, 11, 27, 23, 113, 229, 187, 299, 133, 1, 1, 3, 13,
    9, 63, 101, 77, 451, 169, 337, 1, 3, 7, 3, 3, 59, 45, 195, 229,
    415, 409, 1, 3, 5, 3, 11, 19, 71, 93, 43, 857, 369, 1, 3, 7,
    9, 19, 33, 115, 19, 241, 703, 247, 1, 3, 5, 11, 5, 35, 21, 155,
    463, 1005, 1073, 1, 3, 7, 3, 25, 15, 109, 83, 93, 69, 1189, 1, 3,
    5, 7, 5, 21, 93, 133, 135, 167, 903, 1, 1, 7, 7, 3, 59, 121,
    161, 285, 815, 1769, 3705, 1, 3, 1, 1, 3, 47, 103, 171, 381, 609, 185,
    373, 1, 3, 3, 15, 23, 33, 107, 131, 441, 445, 689, 2059, 1, 3, 3,
    11, 7, 53, 101, 167, 435, 803, 1255, 3781, 1, 1, 5, 11, 15, 59, 41,
    19, 135, 835, 1263, 505, 1, 1, 7, 11, 21, 49, 23, 219, 127, 961, 1065,
    385, 1, 3, 5, 15, 7, 47, 117, 217, 45, 731, 1639, 733, 1, 1, 7,
    11, 27, 57, 91, 87, 81, 35, 1269, 1007, 1, 1, 3, 11, 15, 37, 53,
    219, 193, 937, 1899, 3733, 1, 3, 5, 3, 13, 11, 27, 19, 199, 393, 965,
    2195, 1, 3, 1, 3, 5, 1, 37, 173, 413, 1023, 553, 409, 1, 3, 1,
    7, 15, 29, 123, 95, 255, 373, 1799, 3841, 1, 3, 5, 13, 21, 57, 51,
    17, 511, 195, 1157, 1831, 1, 1, 1, 15, 29, 19, 7, 73, 295, 519, 587,
    3523, 1, 1, 5, 13, 13, 35, 115, 191, 123, 535, 717, 1661, 1, 3, 3,
    5, 23, 21, 47, 251, 379, 921, 1119, 297, 1, 3, 3, 9, 29, 53, 121,
    201, 135, 193, 523, 2943, 1, 1, 1, 7, 29, 45, 125, 9, 99, 867, 425,
    601, 1, 3, 1, 9, 13, 15, 67, 181, 109, 293, 1305, 3079, 1, 3, 3,
    9, 5, 35, 15, 209, 305, 87, 767, 2795, 1, 3, 3, 11, 27, 57, 113,
    123, 179, 643, 149, 523, 1, 1, 3, 15, 11, 17, 67, 223, 63, 657, 335,
    3309, 1, 1, 1, 9, 25, 29, 109, 159, 39, 513, 571, 1761, 1, 1, 3,
    1, 5, 63, 75, 19, 455, 601, 123, 691, 1, 1, 1, 3, 21, 5, 45,
    169, 377, 513, 1951, 2565, 1, 1, 3, 11, 3, 33, 119, 69, 253, 907, 805,
    1449, 1, 1, 5, 13, 31, 15, 17, 7, 499, 61, 687, 1867, 1, 3, 7,
    11, 17, 33, 73, 77, 299, 243, 641, 2345, 1, 1, 7, 11, 9, 35, 31,
    235, 359, 647, 379, 1161, 1, 3, 3, 15, 31, 25, 5, 67, 33, 45, 437,
    4067, 1, 1, 3, 11, 7, 17, 37, 87, 333, 253, 1517, 2921, 1, 1, 7,
    15, 7, 15, 107, 189, 153, 769, 1521, 3427, 1, 3, 5, 13, 5, 61, 113,
    37, 293, 393, 113, 43, 1, 1, 1, 15, 29, 43, 107, 31, 167, 147, 301,
    1021, 1, 1, 1, 13, 3, 1, 35, 93, 195, 181, 2027, 1491, 1, 3, 3,
    3, 13, 33, 77, 199, 153, 221, 1699, 3671, 1, 3, 5, 13, 7, 49, 123,
    155, 495, 681, 819, 809, 1, 3, 5, 15, 27, 61, 117, 189, 183, 887, 617,
    4053, 1, 1, 1, 7, 31, 59, 125, 235, 389, 369, 447, 1039, 1, 3, 5,
    1, 5, 39, 115, 89, 249, 377, 431, 3747, 1, 1, 1, 5, 7, 47, 59,
    157, 77, 445, 699, 3439, 1, 1, 3, 5, 11, 21, 19, 75, 11, 599, 1575,
    735, 1, 3, 5, 3, 19, 13, 41, 69, 199, 143, 1761, 3215, 1, 3, 5,
    7, 19, 43, 25, 41, 41, 11, 1647, 2783, 1, 3, 1, 9, 19, 45, 111,
    97, 405, 399, 457, 3219, 1, 1, 3, 1, 23, 15, 65, 121, 59, 985, 829,
    2259, 1, 1, 3, 7, 17, 13, 107, 229, 75, 551, 1299, 2363, 1, 1, 5,
    5, 21, 57, 23, 199, 509, 139, 2007, 3875, 1, 3, 1, 11, 19, 53, 15,
    229, 215, 741, 695, 823, 1, 3, 7, 1, 29, 3, 17, 163, 417, 559, 549,
    319, 1, 3, 1, 13, 17, 9, 47, 133, 365, 7, 1937, 1071, 1, 3, 5,
    7, 19, 37, 55, 163, 301, 249, 689, 2327, 1, 3, 5, 13, 11, 23, 61,
    205, 257, 377, 615, 1457, 1, 3, 5, 1, 23, 37, 13, 75, 331, 495, 579,
    3367, 1, 1, 1, 9, 1, 23, 49, 129, 475, 543, 883, 2531, 1, 3, 1,
    5, 23, 59, 51, 35, 343, 695, 219, 369, 1, 3, 3, 1, 27, 17, 63,
    97, 71, 507, 1929, 613, 1, 1, 5, 1, 21, 31, 11, 109, 247, 409, 1817,
    2173, 1, 1, 3, 15, 23, 9, 7, 209, 301, 23, 147, 1691, 1, 1, 7,
    5, 5, 19, 37, 229, 249, 277, 1115, 2309, 1, 1, 1, 5, 5, 63, 5,
    249, 285, 431, 343, 2467, 1, 1, 1, 11, 7, 45, 35, 75, 505, 537, 29,
    2919, 1, 3, 5, 15, 11, 39, 15, 63, 263, 9, 199, 445, 1, 3, 3,
    3, 27, 63, 53, 171, 227, 63, 1049, 827, 1, 1, 3, 13, 7, 11, 115,
    183, 179, 937, 1785, 381, 1, 3, 1, 11, 13, 15, 107, 81, 53, 295, 1785,
    3757, 1, 3, 3, 13, 11, 5, 109, 243, 3, 505, 323, 1373, 1, 3, 3,
    11, 21, 51, 17, 177, 381, 937, 1263, 3889, 1, 3, 5, 9, 27, 25, 85,
    193, 143, 573, 1189, 2995, 1, 3, 5, 11, 13, 9, 81, 21, 159, 953, 91,
    1751, 1, 1, 3, 3, 27, 61, 11, 253, 391, 333, 1105, 635, 1, 3, 3,
    15, 9, 57, 95, 81, 419, 735, 251, 1141, 1, 1, 5, 9, 31, 39, 59,
    13, 319, 807, 1241, 2433, 1, 3, 3, 5, 27, 13, 107, 141, 423, 937, 2027,
    3233, 1, 3, 3, 9, 9, 25, 125, 23, 443, 835, 1245, 847, 1, 1, 7,
    15, 17, 17, 83, 107, 411, 285, 847, 1571, 1, 1, 3, 13, 29, 61, 37,
    81, 349, 727, 1453, 1957, 1, 3, 7, 11, 31, 13, 59, 77, 273, 591, 1265,
    1533, 1, 1, 7, 7, 13, 17, 25, 25, 187, 329, 347, 1473, 1, 3, 7,
    7, 5, 51, 37, 99, 221, 153, 503, 2583, 1, 3, 1, 13, 19, 27, 11,
    69, 181, 479, 1183, 3229, 1, 3, 3, 13, 23, 21, 103, 147, 323, 909, 947,
    315, 1, 3, 1, 3, 23, 1, 31, 59, 93, 513, 45, 2271, 1, 3, 5,
    1, 7, 43, 109, 59, 231, 41, 1515, 2385, 1, 3, 1, 5, 31, 57, 49,
    223, 283, 1013, 11, 701, 1, 1, 5, 1, 19, 53, 55, 31, 31, 299, 495,
    693, 1, 3, 3, 9, 5, 33, 77, 253, 427, 791, 731, 1019, 1, 3, 7,
    11, 1, 9, 119, 203, 53, 877, 1707, 3499, 1, 1, 3, 7, 13, 39, 55,
    159, 423, 113, 1653, 3455, 1, 1, 3, 5, 21, 47, 51, 59, 55, 411, 931,
    251, 1, 3, 7, 3, 31, 25, 81, 115, 405, 239, 741, 455, 1, 1, 5,
    1, 31, 3, 101, 83, 479, 491, 1779, 2225, 1, 3, 3, 3, 9, 37, 107,
    161, 203, 503, 767, 3435, 1, 3, 7, 9, 1, 27, 61, 119, 233, 39, 1375,
    4089, 1, 1, 5, 9, 1, 31, 45, 51, 369, 587, 383, 2813, 1, 3, 7,
    5, 31, 7, 49, 119, 487, 591, 1627, 53, 1, 1, 7, 1, 9, 47, 1,
    223, 369, 711, 1603, 1917, 1, 3, 5, 3, 21, 37, 111, 17, 483, 739, 1193,
    2775, 1, 3, 3, 7, 17, 11, 51, 117, 455, 191, 1493, 3821, 1, 1, 5,
    9, 23, 39, 99, 181, 343, 485, 99, 1931, 1, 3, 1, 7, 29, 49, 31,
    71, 489, 527, 1763, 2909, 1, 1, 5, 11, 5, 5, 73, 189, 321, 57, 1191,
    3685, 1, 1, 5, 15, 13, 45, 125, 207, 371, 415, 315, 983, 1, 3, 3,
    5, 25, 59, 33, 31, 239, 919, 1859, 2709, 1, 3, 5, 13, 27, 61, 23,
    115, 61, 413, 1275, 3559, 1, 3, 7, 15, 5, 59, 101, 81, 47, 967, 809,
    3189, 1, 1, 5, 11, 31, 15, 39, 25, 173, 505, 809, 2677, 1, 1, 5,
    9, 19, 13, 95, 89, 511, 127, 1395, 2935, 1, 1, 5, 5, 31, 45, 9,
    57, 91, 303, 1295, 3215, 1, 3, 3, 3, 19, 15, 113, 187, 217, 489, 1285,
    1803, 1, 1, 3, 1, 13, 29, 57, 139, 255, 197, 537, 2183, 1, 3, 1,
    15, 11, 7, 53, 255, 467, 9, 757, 3167, 1, 3, 3, 15, 21, 13, 9,
    189, 359, 323, 49, 333, 1, 3, 7, 11, 7, 37, 21, 119, 401, 157, 1659,
    1069, 1, 1, 5, 7, 17, 33, 115, 229, 149, 151, 2027, 279, 1, 1, 5,
    15, 5, 49, 77, 155, 383, 385, 1985, 945, 1, 3, 7, 3, 7, 55, 85,
    41, 357, 527, 1715, 1619, 1, 1, 3, 1, 21, 45, 115, 21, 199, 967, 1581,
    3807, 1, 1, 3, 7, 21, 39, 117, 191, 169, 73, 413, 3417, 1, 1, 1,
    13, 1, 31, 57, 195, 231, 321, 367, 1027, 1, 3, 7, 3, 11, 29, 47,
    161, 71, 419, 1721, 437, 1, 1, 7, 3, 11, 9, 43, 65, 157, 1, 1851,
    823, 1, 1, 1, 5, 21, 15, 31, 101, 293, 299, 127, 1321, 1, 1, 7,
    1, 27, 1, 11, 229, 241, 705, 43, 1475, 1, 3, 7, 1, 5, 15, 73,
    183, 193, 55, 1345, 49, 1, 3, 3, 3, 19, 3, 55, 21, 169, 663, 1675,
    137, 1, 1, 1, 13, 7, 21, 69, 67, 373, 965, 1273, 2279, 1, 1, 7,
    7, 21, 23, 17, 43, 341, 845, 465, 3355, 1, 3, 5, 5, 25, 5, 81,
    101, 233, 139, 359, 2057, 1, 1, 3, 11, 15, 39, 55, 3, 471, 765, 1143,
    3941, 1, 1, 7, 15, 9, 57, 81, 79, 215, 433, 333, 3855, 1, 1, 5,
    5, 19, 45, 83, 31, 209, 363, 701, 1303, 1, 3, 7, 5, 1, 13, 55,
    163, 435, 807, 287, 2031, 1, 3, 3, 7, 3, 3, 17, 197, 39, 169, 489,
    1769, 1, 1, 3, 5, 29, 43, 87, 161, 289, 339, 1233, 2353, 1, 3, 3,
    9, 21, 9, 77, 1, 453, 167, 1643, 2227, 1, 1, 7, 1, 15, 7, 67,
    33, 193, 241, 1031, 2339, 1, 3, 1, 11, 1, 63, 45, 65, 265, 661, 849,
    1979, 1, 3, 1, 13, 19, 49, 3, 11, 159, 213, 659, 2839, 1, 3, 5,
    11, 9, 29, 27, 227, 253, 449, 1403, 3427, 1, 1, 3, 1, 7, 3, 77,
    143, 277, 779, 1499, 475, 1, 1, 1, 5, 11, 23, 87, 131, 393, 849, 193,
    3189, 1, 3, 5, 11, 3, 3, 89, 9, 449, 243, 1501, 1739, 1, 3, 1,
    9, 29, 29, 113, 15, 65, 611, 135, 3687, 1, 1, 1, 9, 21, 19, 39,
    151, 395, 501, 1339, 959, 2725, 1, 3, 7, 1, 7, 35, 45, 33, 119, 225,
    1631, 1695, 1459, 1, 1, 1, 3, 25, 55, 37, 79, 167, 907, 1075, 271, 4059,
    1, 3, 5, 13, 5, 13, 53, 165, 437, 67, 1705, 3177, 8095, 1, 3, 3,
    13, 27, 57, 95, 55, 443, 245, 1945, 1725, 1929, 1, 3, 1, 9, 5, 33,
    109, 35, 99, 827, 341, 2401, 2411, 1, 1, 5, 9, 7, 33, 43, 39, 87,
    799, 635, 3481, 7159, 1, 3, 1, 1, 31, 15, 45, 27, 337, 113, 987, 2065,
    2529, 1, 1, 5, 9, 5, 15, 105, 123, 479, 289, 1609, 2177, 4629, 1, 3,
    5, 11, 31, 47, 97, 87, 385, 195, 1041, 651, 3271, 1, 1, 3, 7, 17,
    3, 101, 55, 87, 629, 1687, 1387, 2745, 1, 3, 5, 5, 7, 21, 9, 237,
    313, 549, 1107, 117, 6183, 1, 1, 3, 9, 9, 5, 55, 201, 487, 851, 1103,
    2993, 4055, 1, 1, 5, 9, 31, 19, 59, 7, 363, 381, 1167, 2057, 5715, 1,
    3, 3, 15, 23, 63, 19, 227, 387, 827, 487, 1049, 7471, 1, 3, 1, 5,
    23, 25, 61, 245, 363, 863, 963, 3583, 6475, 1, 1, 5, 1, 5, 27, 81,
    85, 275, 49, 235, 3291, 1195, 1, 1, 5, 7, 23, 53, 85, 107, 511, 779,
    1265, 1093, 7859, 1, 3, 3, 1, 9, 21, 75, 219, 59, 485, 1739, 3845, 1109,
    1, 3, 5, 1, 13, 41, 19, 143, 293, 391, 2023, 1791, 4399, 1, 3, 7,
    15, 21, 13, 21, 195, 215, 413, 523, 2099, 2341, 1, 1, 1, 3, 29, 51,
    47, 57, 135, 575, 943, 1673, 541, 1, 3, 5, 1, 9, 13, 113, 175, 447,
    115, 657, 4077, 5973, 1, 1, 1, 11, 17, 41, 37, 95, 297, 579, 911, 2207,
    2387, 1, 3, 5, 3, 23, 11, 23, 231, 93, 667, 711, 1563, 7961, 1, 1,
    7, 3, 17, 59, 13, 181, 141, 991, 1817, 457, 1711, 1, 3, 3, 5, 31,
    59, 81, 205, 245, 537, 1049, 997, 1815, 1, 3, 7, 5, 17, 13, 9, 79,
    17, 185, 5, 2211, 6263, 1, 3, 7, 13, 7, 53, 61, 145, 13, 285, 1203,
    947, 2933, 1, 1, 7, 3, 31, 19, 69, 217, 47, 441, 1893, 673, 4451, 1,
    1, 1, 1, 25, 9, 23, 225, 385, 629, 603, 3747, 4241, 1, 3, 1, 9,
    5, 37, 31, 237, 431, 79, 1521, 459, 2523, 1, 3, 7, 3, 9, 43, 105,
    179, 5, 225, 799, 1777, 4893, 1, 1, 3, 1, 29, 45, 29, 159, 267, 247,
    455, 847, 3909, 1, 1, 3, 7, 25, 21, 121, 57, 467, 275, 719, 1521, 7319,
    1, 3, 1, 3, 11, 35, 119, 123, 81, 979, 1187, 3623, 4293, 1, 1, 1,
    7, 15, 25, 121, 235, 25, 487, 873, 1787, 1977, 1, 1, 1, 11, 3, 7,
    17, 135, 345, 353, 383, 4011, 2573, 1, 3, 7, 15, 27, 13, 97, 123, 65,
    675, 951, 1285, 6559, 1, 3, 7, 3, 7, 1, 71, 19, 325, 765, 337, 1197,
    2697, 1, 3, 5, 1, 31, 37, 11, 71, 169, 283, 83, 3801, 7083, 1, 1,
    3, 15, 17, 29, 83, 65, 275, 679, 1749, 4007, 7749, 1, 1, 3, 1, 21,
    11, 41, 95, 237, 361, 1819, 2783, 2383, 1, 3, 7, 11, 29, 57, 111, 187,
    465, 145, 605, 1987, 8109, 1, 1, 3, 3, 19, 15, 55, 83, 357, 1001, 643,
    1517, 6529, 1, 3, 1, 5, 29, 35, 73, 23, 77, 619, 1523, 1725, 8145, 1,
    1, 5, 5, 19, 23, 7, 197, 449, 337, 717, 2921, 315, 1, 3, 5, 9,
    7, 63, 117, 97, 97, 813, 1925, 2817, 1579, 1, 1, 1, 11, 31, 7, 25,
    235, 231, 133, 1007, 1371, 1553, 1, 1, 7, 5, 19, 7, 47, 171, 267, 243,
    1331, 567, 6033, 1, 1, 5, 1, 7, 49, 55, 89, 109, 735, 1455, 3193, 6239,
    1, 1, 1, 7, 1, 61, 9, 103, 3, 929, 1481, 2927, 2957, 1, 1, 5,
    13, 17, 21, 75, 49, 255, 1019, 1161, 2133, 1177, 1, 3, 1, 3, 13, 15,
    41, 247, 211, 409, 1163, 523, 2635, 1, 3, 7, 7, 21, 59, 91, 149, 479,
    391, 681, 2311, 6249, 1, 1, 5, 11, 27, 53, 21, 211, 197, 815, 719, 1605,
    255, 1, 1, 3, 3, 9, 33, 59, 3, 323, 1, 101, 1135, 8105, 1, 3,
    3, 1, 29, 5, 17, 141, 51, 991, 841, 327, 3859, 1, 3, 1, 5, 11,
    19, 23, 89, 175, 173, 165, 2881, 1881, 1, 1, 1, 15, 13, 51, 87, 39,
    495, 611, 1341, 1531, 7029, 1, 1, 3, 11, 13, 55, 75, 185, 57, 61, 1917,
    2051, 5965, 1, 1, 5, 5, 7, 53, 11, 217, 213, 933, 921, 3607, 5175, 1,
    3, 3, 5, 17, 53, 103, 251, 369, 781, 1319, 3717, 4439, 1, 3, 5, 13,
    1, 39, 25, 235, 321, 773, 251, 3111, 6397, 1, 1, 7, 3, 31, 5, 25,
    29, 325, 385, 1313, 127, 4705, 1, 1, 5, 15, 15, 27, 15, 85, 239, 243,
    1633, 3473, 2621, 1, 3, 3, 3, 9, 19, 113, 13, 137, 165, 25, 2957, 7549,
    1, 3, 1, 3, 11, 21, 3, 97, 417, 183, 1205, 1437, 247, 1, 1, 7,
    3, 17, 21, 125, 55, 67, 387, 385, 2323, 887, 1, 3, 5, 5, 29, 11,
    103, 223, 233, 641, 133, 415, 1297, 1, 3, 3, 11, 1, 9, 5, 189, 235,
    1007, 1363, 3985, 889, 1, 3, 7, 9, 23, 19, 19, 183, 269, 403, 1643, 3559,
    5189, 1, 3, 7, 3, 29, 45, 17, 69, 475, 149, 1291, 2689, 7625, 1, 3,
    7, 3, 27, 37, 41, 73, 253, 1001, 431, 1111, 7887, 1, 1, 7, 5, 3,
    7, 87, 143, 289, 495, 631, 3011, 6151, 1, 1, 1, 13, 5, 45, 17, 167,
    23, 975, 801, 1975, 6833, 1, 3, 1, 11, 7, 21, 39, 23, 213, 429, 1301,
    2059, 197, 1, 3, 3, 15, 3, 57, 121, 133, 29, 711, 1961, 2497, 189, 1,
    1, 3, 5, 11, 55, 115, 137, 233, 673, 985, 2849, 5911, 1, 1, 7, 15,
    29, 45, 1, 241, 329, 323, 925, 2821, 3331, 1, 1, 5, 7, 13, 31, 81,
    105, 199, 145, 195, 1365, 5119, 1, 3, 7, 11, 3, 55, 11, 31, 117, 343,
    1265, 1837, 2451, 1, 1, 3, 7, 29, 57, 61, 179, 429, 591, 177, 1945, 2159,
    1, 3, 5, 11, 23, 49, 101, 137, 339, 323, 1035, 1749, 7737, 1, 3, 1,
    13, 21, 35, 55, 79, 19, 269, 1055, 2651, 7083, 1, 3, 3, 11, 9, 9,
    95, 167, 437, 361, 1185, 4083, 603, 1, 1, 1, 7, 31, 61, 77, 65, 489,
    657, 691, 2423, 4147, 1, 3, 5, 7, 21, 37, 87, 191, 311, 453, 2013, 829,
    2619, 1, 1, 5, 9, 17, 47, 35, 101, 5, 813, 1157, 1279, 7365, 1, 1,
    5, 3, 11, 35, 113, 199, 369, 721, 901, 1471, 7801, 1, 3, 1, 5, 9,
    61, 83, 157, 391, 739, 1957, 2123, 4341, 1, 3, 5, 11, 19, 19, 111, 225,
    383, 219, 997, 717, 7505, 1, 3, 1, 11, 13, 63, 35, 127, 209, 831, 501,
    3017, 3507, 1, 3, 7, 9, 29, 7, 11, 163, 81, 563, 1445, 3215, 6377, 1,
    3, 7, 11, 25, 3, 39, 195, 491, 45, 839, 4021, 4899, 1, 3, 7, 15,
    13, 5, 67, 143, 117, 505, 1281, 3679, 5695, 1, 3, 7, 9, 9, 19, 21,
    221, 147, 763, 683, 2211, 589, 1, 1, 3, 5, 21, 47, 53, 109, 299, 807,
    1153, 1209, 7961, 1, 3, 7, 11, 9, 31, 45, 43, 505, 647, 1127, 2681, 4917,
    1, 1, 5, 15, 31, 41, 63, 113, 399, 727, 673, 2587, 5259, 1, 1, 1,
    13, 17, 53, 35, 99, 57, 243, 1447, 1919, 2831, 1, 3, 7, 11, 23, 51,
    13, 9, 49, 449, 997, 3073, 4407, 1, 3, 5, 7, 23, 33, 89, 41, 415,
    53, 697, 1113, 1489, 1, 1, 3, 7, 1, 13, 29, 13, 255, 749, 77, 3463,
    1761, 1, 3, 3, 7, 13, 15, 93, 191, 309, 869, 739, 1041, 3053, 1, 3,
    5, 13, 5, 19, 109, 211, 347, 839, 893, 2947, 7735, 1, 3, 1, 13, 27,
    3, 119, 157, 485, 99, 1703, 3895, 573, 1, 3, 7, 11, 1, 23, 123, 105,
    31, 359, 275, 1775, 3685, 1, 3, 3, 5, 27, 11, 125, 3, 413, 199, 2043,
    2895, 2945, 1, 3, 3, 3, 15, 49, 121, 159, 233, 543, 193, 4007, 321, 1,
    1, 3, 5, 9, 47, 87, 1, 51, 1011, 1595, 2239, 6467, 1, 3, 7, 9,
    1, 33, 87, 137, 469, 749, 1413, 805, 6817, 1, 3, 1, 13, 19, 45, 95,
    227, 29, 677, 1275, 3395, 4451, 1, 1, 7, 5, 7, 63, 33, 71, 443, 561,
    1311, 3069, 6943, 1, 1, 1, 13, 9, 37, 23, 69, 13, 415, 1479, 1197, 861,
    1, 3, 3, 13, 27, 21, 13, 233, 105, 777, 345, 2443, 1105, 1, 1, 7,
    11, 23, 13, 21, 147, 221, 549, 73, 2729, 6279, 1, 1, 7, 7, 25, 27,
    15, 45, 227, 39, 75, 1191, 3563, 1, 1, 5, 7, 13, 49, 99, 167, 227,
    13, 353, 1047, 8075, 1, 1, 3, 13, 31, 9, 27, 7, 461, 737, 1559, 3243,
    53, 1, 3, 1, 1, 21, 41, 97, 165, 171, 821, 587, 2137, 2293, 1, 3,
    1, 11, 17, 41, 29, 187, 87, 599, 1467, 1395, 5931, 1, 1, 1, 9, 9,
    49, 89, 205, 409, 453, 61, 1923, 1257, 1, 3, 7, 3, 9, 43, 89, 143,
    431, 83, 1243, 1795, 3599, 1, 3, 5, 13, 3, 25, 59, 219, 43, 223, 797,
    2651, 6015, 1, 1, 5, 15, 7, 55, 65, 207, 213, 311, 1287, 1269, 6467, 1,
    3, 7, 11, 21, 57, 31, 183, 351, 857, 911, 1683, 7155, 1, 3, 5, 11,
    27, 1, 21, 47, 387, 383, 1593, 115, 3805, 1, 3, 1, 1, 13, 23, 87,
    173, 181, 619, 1653, 3931, 6073, 1, 1, 7, 5, 17, 43, 37, 61, 307, 621,
    1785, 55, 115, 1, 3, 7, 15, 25, 61, 123, 15, 237, 671, 1473, 467, 1907,
    1, 1, 7, 5, 29, 57, 75, 237, 85, 699, 159, 3577, 4771, 1, 1, 1,
    11, 25, 19, 51, 1, 147, 31, 895, 2617, 625, 1, 3, 7, 5, 29, 15,
    115, 175, 395, 391, 1141, 1827, 1181, 1, 3, 5, 7, 17, 7, 11, 193, 89,
    243, 561, 3787, 4551, 1, 3, 1, 11, 7, 57, 7, 125, 403, 947, 1261, 409,
    8083, 1, 1, 5, 13, 21, 63, 115, 233, 231, 921, 1747, 3635, 2519, 1, 1,
    5, 11, 3, 27, 15, 91, 505, 591, 1451, 3881, 2997, 1, 1, 3, 11, 21,
    9, 109, 153, 317, 533, 593, 3967, 2797, 1, 3, 3, 13, 9, 57, 121, 245,
    219, 867, 967, 791, 7095, 1, 1, 1, 9, 29, 21, 99, 35, 375, 959, 329,
    4087, 7171, 1, 1, 1, 9, 11, 17, 17, 97, 89, 135, 631, 3809, 3253, 1,
    1, 1, 15, 21, 51, 91, 249, 459, 801, 757, 2353, 2033, 1, 3, 5, 9,
    23, 29, 77, 53, 399, 767, 1817, 2171, 1629, 1, 1, 3, 5, 29, 5, 43,
    121, 17, 859, 1479, 3785, 6641, 1, 1, 3, 7, 7, 61, 45, 109, 371, 833,
    91, 153, 4553, 1, 1, 3, 11, 7, 55, 81, 123, 389, 139, 1933, 891, 1789,
    1, 3, 7, 15, 25, 17, 93, 165, 503, 717, 1553, 1475, 1627, 1, 1, 1,
    13, 13, 63, 13, 225, 357, 571, 33, 4073, 3795, 1, 1, 3, 11, 1, 31,
    107, 145, 407, 961, 501, 2987, 103, 1, 1, 7, 1, 23, 63, 49, 193, 173,
    281, 25, 2465, 5927, 1, 1, 7, 1, 1, 1, 85, 77, 273, 693, 349, 1239,
    4503, 1, 1, 5, 11, 7, 61, 9, 121, 25, 357, 1443, 405, 7827, 1, 1,
    7, 13, 11, 53, 11, 207, 145, 211, 1703, 1081, 2117, 1, 1, 3, 11, 27,
    23, 19, 9, 297, 279, 1481, 2273, 6387, 1, 3, 3, 5, 15, 45, 3, 41,
    305, 87, 1815, 3461, 5349, 1, 3, 3, 13, 9, 37, 79, 125, 259, 561, 1087,
    4091, 793, 1, 3, 5, 7, 31, 55, 7, 145, 347, 929, 589, 2783, 5905, 1,
    1, 7, 15, 3, 25, 1, 181, 13, 243, 653, 2235, 7445, 1, 3, 5, 5,
    17, 53, 65, 7, 33, 583, 1363, 1313, 2319, 1, 3, 3, 7, 27, 47, 97,
    201, 187, 321, 63, 1515, 7917, 1, 1, 3, 5, 23, 9, 3, 165, 61, 19,
    1789, 3783, 3037, 1, 3, 1, 13, 15, 43, 125, 191, 67, 273, 1551, 2227, 5253,
    1, 1, 1, 13, 25, 53, 107, 33, 299, 249, 1475, 2233, 907, 1, 3, 5,
    1, 23, 37, 85, 17, 207, 643, 665, 2933, 5199, 1, 1, 7, 7, 25, 57,
    59, 41, 15, 751, 751, 1749, 7053, 1, 3, 3, 1, 13, 25, 127, 93, 281,
    613, 875, 2223, 6345, 1, 1, 5, 3, 29, 55, 79, 249, 43, 317, 533, 995,
    1991, 1, 3, 3, 15, 17, 49, 79, 31, 193, 233, 1437, 2615, 819, 1, 1,
    5, 15, 25, 3, 123, 145, 377, 9, 455, 1191, 3953, 1, 3, 5, 3, 15,
    19, 41, 231, 81, 393, 3, 19, 2409, 1, 1, 3, 1, 27, 43, 113, 179,
    7, 853, 947, 2731, 297, 1, 1, 1, 11, 29, 39, 53, 191, 443, 689, 529,
    3329, 7431, 1, 3, 7, 5, 3, 29, 19, 67, 441, 113, 949, 2769, 4169, 1,
    3, 5, 11, 11, 55, 85, 169, 215, 815, 803, 2345, 3967, 1, 1, 7, 9,
    5, 45, 111, 5, 419, 375, 303, 1725, 4489, 1, 3, 5, 15, 29, 43, 79,
    19, 23, 417, 381, 541, 4923, 1, 1, 3, 15, 3, 31, 117, 39, 117, 305,
    1227, 1223, 143, 1, 1, 5, 9, 5, 47, 87, 239, 181, 353, 1561, 3313, 1921,
    1, 3, 3, 1, 3, 15, 53, 221, 441, 987, 1997, 2529, 8059, 1, 1, 7,
    11, 15, 57, 111, 139, 137, 883, 1881, 2823, 5661, 1, 3, 5, 5, 21, 11,
    5, 13, 27, 973, 587, 1331, 1373, 1, 1, 7, 11, 29, 51, 93, 29, 217,
    221, 55, 2477, 1979, 1, 3, 3, 13, 3, 11, 49, 75, 379, 371, 1441, 793,
    7633, 1, 1, 1, 13, 19, 45, 89, 249, 91, 649, 1695, 915, 5619, 1, 3,
    1, 7, 7, 29, 1, 77, 313, 895, 519, 771, 295, 1, 3, 1, 15, 5,
    3, 1, 57, 331, 109, 485, 2853, 6831, 1, 1, 1, 15, 17, 3, 35, 99,
    245, 971, 839, 2509, 2803, 1, 3, 3, 3, 9, 37, 57, 251, 325, 317, 529,
    1313, 6379, 1, 1, 1, 15, 25, 59, 1, 119, 95, 15, 795, 2375, 6463, 1,
    3, 1, 5, 1, 49, 117, 21, 47, 179, 863, 85, 1669, 1, 3, 7, 3,
    9, 37, 19, 221, 455, 973, 571, 1427, 817, 1, 1, 1, 15, 17, 9, 67,
    213, 127, 887, 1299, 2913, 7451, 1, 3, 1, 13, 27, 27, 41, 43, 171, 623,
    691, 391, 4885, 1, 3, 1, 13, 17, 17, 123, 239, 143, 227, 1151, 519, 6543,
    1, 3, 7, 5, 7, 63, 97, 39, 101, 555, 1057, 381, 7891, 1, 3, 5,
    1, 3, 27, 85, 129, 161, 875, 1945, 3541, 695, 1, 3, 3, 5, 21, 59,
    25, 183, 35, 25, 987, 1459, 181, 1, 3, 5, 13, 1, 15, 127, 237, 349,
    337, 1491, 2383, 7811, 1, 3, 5, 5, 31, 5, 109, 51, 409, 733, 1395, 3207,
    6049, 1, 1, 5, 7, 13, 35, 113, 25, 263, 389, 299, 2521, 1783, 1, 3,
    7, 11, 15, 47, 97, 73, 55, 75, 113, 2695, 1023, 1, 3, 1, 1, 3,
    13, 69, 211, 289, 483, 1335, 787, 677, 1, 1, 3, 3, 17, 7, 37, 77,
    505, 137, 1113, 345, 2975, 1, 1, 1, 13, 3, 11, 95, 199, 453, 109, 479,
    3725, 239, 1, 1, 7, 15, 19, 53, 3, 145, 359, 863, 347, 3833, 3043, 1,
    1, 7, 15, 25, 63, 127, 129, 125, 195, 155, 2211, 8153, 1, 1, 7, 13,
    9, 49, 121, 115, 73, 119, 1851, 727, 47, 1, 3, 3, 13, 13, 11, 71,
    7, 45, 591, 133, 2407, 5563, 1, 1, 1, 13, 23, 29, 87, 89, 501, 71,
    1759, 1119, 687, 1, 1, 7, 7, 13, 7, 13, 183, 53, 951, 1877, 3991, 6771,
    1, 3, 7, 11, 7, 1, 27, 47, 61, 21, 919, 961, 1091, 1, 3, 5,
    5, 1, 27, 1, 5, 63, 157, 1297, 1049, 5893, 1, 3, 7, 9, 19, 33,
    17, 133, 425, 797, 1721, 153, 119, 1, 3, 3, 7, 13, 37, 1, 215, 509,
    1003, 61, 2353, 7511, 1, 1, 7, 1, 29, 19, 31, 79, 199, 555, 1209, 1603,
    6089, 1, 3, 1, 1, 5, 31, 111, 127, 333, 429, 1863, 3925, 5411, 1, 1,
    7, 5, 5, 5, 123, 191, 47, 993, 269, 4051, 2111, 1, 1, 5, 15, 1,
    9, 87, 5, 47, 463, 865, 1813, 7357, 1, 3, 1, 3, 23, 63, 123, 83,
    511, 777, 63, 1285, 4537, 1, 3, 3, 7, 27, 25, 31, 65, 441, 529, 1815,
    1893, 323, 1, 3, 7, 5, 11, 19, 7, 5, 397, 811, 755, 2883, 4217, 1,
    3, 1, 13, 9, 21, 13, 7, 271, 539, 1769, 3243, 5325, 1, 1, 7, 1,
    31, 13, 47, 131, 181, 457, 1559, 2663, 6653, 1, 3, 3, 7, 29, 55, 25,
    203, 419, 91, 437, 1159, 5691, 1, 1, 3, 13, 29, 19, 71, 217, 337, 329,
    501, 939, 2205, 1, 1, 3, 1, 1, 27, 17, 201, 97, 285, 1269, 4043, 2207,
    1, 1, 1, 1, 3, 41, 13, 199, 141, 129, 1515, 3129, 5969, 1, 3, 3,
    9, 3, 17, 119, 41, 271, 933, 877, 701, 2197, 1, 1, 1, 7, 15, 47,
    3, 195, 115, 821, 725, 843, 6071, 1, 3, 5, 15, 17, 33, 85, 65, 297,
    571, 1123, 2743, 5727, 1, 1, 5, 11, 27, 15, 37, 235, 415, 293, 1439, 2739,
    4171, 1, 3, 7, 7, 1, 55, 71, 35, 307, 11, 401, 1881, 933, 1, 3,
    1, 11, 21, 37, 3, 177, 119, 339, 559, 3991, 3437, 1, 3, 3, 9, 17,
    17, 97, 119, 301, 169, 157, 3267, 2261, 1, 3, 3, 9, 29, 3, 111, 101,
    355, 869, 375, 2609, 7377, 1, 3, 5, 9, 7, 21, 123, 99, 343, 693, 1927,
    1605, 4923, 1, 1, 3, 5, 13, 31, 99, 17, 75, 385, 1539, 1553, 7077, 1,
    3, 3, 5, 31, 35, 107, 11, 407, 1019, 1317, 3593, 7203, 1, 3, 3, 13,
    17, 33, 99, 245, 401, 957, 157, 1949, 1571, 1, 3, 1, 11, 27, 15, 11,
    109, 429, 307, 1911, 2701, 861, 1, 1, 5, 13, 13, 35, 55, 255, 311, 957,
    1803, 2673, 5195, 1, 1, 1, 11, 19, 3, 89, 37, 211, 783, 1355, 3567, 7135,
    1, 1, 5, 5, 21, 49, 79, 17, 509, 331, 183, 3831, 855, 1, 3, 7,
    5, 29, 19, 85, 109, 105, 523, 845, 3385, 7477, 1, 1, 1, 7, 25, 17,
    125, 131, 53, 757, 253, 2989, 2939, 1, 3, 3, 9, 19, 23, 105, 39, 351,
    677, 211, 401, 8103, 1, 3, 5, 1, 5, 11, 17, 3, 405, 469, 1569, 2865,
    3133, 1, 1, 3, 13, 15, 5, 117, 179, 139, 145, 477, 1137, 2537, 1, 1,
    7, 9, 5, 21, 9, 93, 211, 963, 1207, 3343, 4911, 1, 1, 1, 9, 13,
    43, 17, 53, 81, 793, 1571, 2523, 3683, 1, 3, 3, 13, 25, 21, 5, 59,
    489, 987, 1941, 171, 6009, 1, 3, 3, 7, 1, 39, 89, 171, 403, 467, 1767,
    3423, 2791, 1, 1, 3, 9, 19, 49, 91, 125, 163, 1013, 89, 2849, 6785, 1,
    1, 5, 9, 9, 11, 15, 241, 43, 297, 1719, 1541, 1821, 1, 3, 7, 15,
    29, 23, 103, 239, 191, 33, 1043, 3649, 6579, 1, 3, 3, 9, 21, 51, 123,
    55, 223, 645, 1463, 4021, 5891, 1, 1, 5, 7, 3, 41, 27, 235, 391, 303,
    2021, 3187, 7607, 1, 1, 1, 9, 5, 49, 49, 29, 377, 251, 1887, 1017, 1301,
    1, 1, 3, 3, 13, 41, 27, 47, 223, 23, 517, 3227, 6731, 1, 1, 7,
    1, 31, 25, 47, 9, 511, 623, 2047, 1263, 1511, 1, 1, 3, 15, 15, 23,
    53, 1, 261, 595, 85, 241, 7047, 1, 3, 3, 11, 17, 5, 81, 73, 149,
    781, 2035, 3163, 4247, 1, 3, 7, 7, 29, 59, 49, 79, 397, 901, 1105, 2191,
    6277, 1, 3, 3, 11, 13, 27, 25, 173, 107, 73, 1265, 585, 5251, 1, 1,
    7, 15, 29, 23, 73, 229, 235, 887, 1469, 4073, 2591, 1, 1, 3, 9, 17,
    15, 83, 173, 207, 879, 1701, 1509, 11, 1, 1, 3, 5, 5, 37, 65, 161,
    39, 421, 1153, 2007, 5355, 1, 1, 7, 11, 23, 37, 5, 11, 9, 499, 17,
    157, 5747, 1, 3, 7, 13, 25, 9, 49, 7, 39, 945, 1349, 1759, 1441, 1,
    1, 5, 3, 21, 15, 113, 81, 265, 837, 333, 3625, 6133, 1, 3, 1, 11,
    13, 27, 73, 109, 297, 327, 299, 3253, 6957, 1, 1, 3, 13, 19, 39, 123,
    73, 65, 5, 1061, 2187, 5055, 1, 1, 3, 1, 11, 31, 21, 115, 453, 857,
    711, 495, 549, 1, 3, 7, 7, 15, 29, 79, 103, 47, 713, 1735, 3121, 6321,
    1, 1, 5, 5, 29, 9, 97, 33, 471, 705, 329, 1501, 1349, 1, 3, 3,
    1, 21, 9, 111, 209, 71, 47, 491, 2143, 1797, 1, 3, 3, 3, 11, 39,
    21, 135, 445, 259, 607, 3811, 5449, 1, 1, 7, 9, 11, 25, 113, 251, 395,
    317, 317, 91, 1979, 1, 3, 1, 9, 3, 21, 103, 133, 389, 943, 1235, 1749,
    7063, 1, 1, 3, 7, 1, 11, 5, 15, 497, 477, 479, 3079, 6969, 1, 1,
    3, 3, 15, 39, 105, 131, 475, 465, 181, 865, 3813, 1, 1, 7, 9, 19,
    63, 123, 131, 415, 525, 457, 2471, 3135, 1, 3, 7, 15, 25, 35, 123, 45,
    341, 805, 485, 4049, 7065, 1, 1, 1, 5, 29, 9, 47, 227, 51, 867, 1873,
    1593, 2271, 1, 1, 7, 15, 31, 9, 71, 117, 285, 711, 837, 1435, 6275, 1,
    3, 1, 1, 5, 19, 79, 25, 301, 415, 1871, 645, 3251, 1, 3, 1, 3,
    17, 51, 99, 185, 447, 43, 523, 219, 429, 1, 3, 1, 13, 29, 13, 51,
    93, 7, 995, 757, 3017, 6865, 1, 1, 3, 15, 7, 25, 75, 17, 155, 981,
    1231, 1229, 1995, 1, 3, 5, 3, 27, 45, 71, 73, 225, 763, 377, 1139, 2863,
    1, 1, 3, 1, 1, 39, 69, 113, 29, 371, 1051, 793, 3749, 1, 1, 3,
    13, 23, 61, 27, 183, 307, 431, 1345, 2757, 4031, 1, 3, 7, 5, 5, 59,
    117, 197, 303, 721, 877, 723, 1601, 1, 3, 5, 1, 27, 33, 99, 237, 485,
    711, 665, 3077, 5105, 1, 1, 3, 1, 13, 9, 103, 201, 23, 951, 2029, 165,
    2093, 1, 3, 5, 13, 5, 29, 55, 85, 221, 677, 611, 3613, 4567, 1, 1,
    1, 1, 7, 61, 9, 233, 261, 561, 953, 4023, 2443, 1, 3, 3, 13, 1,
    17, 103, 71, 223, 213, 833, 1747, 6999, 1, 3, 5, 15, 25, 53, 57, 187,
    25, 695, 1207, 4089, 2877, 1, 1, 7, 1, 7, 31, 87, 129, 493, 519, 1555,
    1155, 4637, 1, 1, 1, 15, 21, 17, 23, 29, 19, 255, 927, 1791, 3093, 1,
    1, 3, 9, 17, 33, 95, 129, 175, 461, 287, 2633, 2325, 1, 3, 5, 7,
    23, 19, 63, 209, 249, 583, 1373, 2039, 2225, 1, 3, 3, 5, 5, 19, 79,
    241, 459, 355, 1455, 3313, 3639, 1, 1, 7, 9, 21, 41, 97, 119, 129, 769,
    1541, 3495, 7741, 1, 1, 7, 11, 9, 29, 35, 255, 141, 937, 1763, 41, 1393,
    1, 3, 7, 1, 13, 51, 61, 157, 177, 847, 1829, 3539, 285, 1, 1, 1,
    15, 21, 13, 9, 55, 397, 19, 1495, 1255, 7235, 1, 1, 7, 7, 25, 37,
    53, 237, 319, 197, 269, 1205, 1485, 1, 1, 5, 15, 23, 17, 35, 247, 323,
    807, 233, 3681, 4407, 1, 1, 3, 7, 9, 59, 85, 105, 493, 763, 1639, 391,
    1451, 1, 3, 3, 9, 15, 33, 5, 253, 129, 625, 1527, 2793, 6057, 1, 3,
    1, 1, 7, 47, 21, 161, 235, 83, 397, 3563, 5953, 1, 3, 7, 11, 3,
    41, 25, 117, 375, 779, 1297, 3715, 8117, 1, 1, 3, 7, 31, 19, 103, 173,
    475, 189, 2035, 2921, 1107, 1, 1, 7, 3, 25, 7, 93, 255, 307, 113, 1893,
    2233, 6919, 1, 3, 5, 15, 9, 57, 79, 143, 165, 5, 1389, 193, 693, 1,
    3, 5, 1, 29, 45, 91, 49, 189, 461, 439, 1283, 7835, 1, 1, 3, 13,
    11, 61, 41, 231, 373, 695, 395, 915, 5393, 1, 3, 7, 11, 5, 51, 67,
    53, 483, 95, 1943, 247, 5653, 1, 3, 7, 5, 5, 57, 45, 235, 137, 793,
    1069, 1661, 1557, 1, 3, 5, 3, 25, 55, 103, 177, 81, 861, 1151, 143, 7655,
    1, 1, 3, 1, 21, 41, 67, 131, 253, 431, 1269, 3181, 3429, 1, 3, 1,
    1, 21, 7, 77, 221, 257, 663, 71, 2949, 2481, 1, 3, 5, 3, 3, 23,
    45, 107, 299, 739, 1013, 3, 3165, 1, 1, 5, 1, 3, 37, 109, 37, 243,
    983, 1221, 1691, 3869, 1, 1, 5, 5, 31, 7, 5, 193, 397, 867, 1495, 3435,
    7441, 1, 1, 1, 1, 17, 59, 97, 233, 389, 597, 1013, 1631, 483, 1, 1,
    1, 11, 7, 41, 107, 53, 111, 125, 1513, 1921, 7647, 1, 3, 3, 3, 31,
    29, 117, 3, 365, 971, 1139, 2123, 5913, 1, 1, 1, 13, 23, 3, 1, 167,
    475, 639, 1811, 3841, 3081, 1, 1, 5, 3, 5, 47, 65, 123, 275, 783, 95,
    119, 7591, 1, 3, 1, 15, 13, 33, 93, 237, 467, 431, 705, 4013, 4035, 1,
    3, 5, 1, 19, 7, 101, 231, 155, 737, 1381, 3343, 2051, 1, 1, 5, 9,
    15, 49, 45, 163, 433, 765, 2031, 201, 2589, 1, 3, 7, 9, 19, 41, 31,
    89, 93, 623, 105, 745, 4409, 1, 1, 5, 1, 11, 45, 127, 85, 389, 439,
    829, 477, 7965, 1, 3, 3, 15, 13, 41, 1, 207, 435, 585, 311, 1725, 2737,
    1, 3, 3, 3, 13, 49, 21, 31, 197, 799, 1411, 2959, 7133, 1, 3, 1,
    3, 7, 43, 9, 141, 133, 579, 1059, 93, 957, 1, 3, 7, 1, 15, 51,
    23, 213, 381, 851, 699, 2261, 3419, 1, 3, 5, 9, 25, 35, 67, 141, 35,
    409, 1423, 365, 1645, 1, 3, 3, 11, 15, 33, 27, 181, 93, 87, 1761, 3511,
    1353, 1, 3, 5, 3, 25, 63, 111, 137, 321, 819, 705, 1547, 7271, 1, 3,
    1, 1, 5, 57, 99, 59, 411, 757, 1371, 3953, 3695, 1, 3, 5, 11, 11,
    21, 25, 147, 239, 455, 709, 953, 7175, 1, 3, 3, 15, 5, 53, 91, 205,
    341, 63, 723, 1565, 7135, 1, 1, 7, 15, 11, 21, 99, 79, 63, 593, 2007,
    3629, 5271, 1, 3, 3, 1, 9, 21, 45, 175, 453, 435, 1855, 2649, 6959, 1,
    1, 3, 15, 15, 33, 121, 121, 251, 431, 1127, 3305, 4199, 1, 1, 1, 9,
    31, 15, 71, 29, 345, 391, 1159, 2809, 345, 1, 3, 7, 1, 23, 29, 95,
    151, 327, 727, 647, 1623, 2971, 1, 1, 7, 7, 9, 29, 79, 91, 127, 909,
    1293, 1315, 5315, 1, 1, 5, 11, 13, 37, 89, 73, 149, 477, 1909, 3343, 525,
    1, 3, 5, 7, 5, 59, 55, 255, 223, 459, 2027, 237, 4205, 1, 1, 1,
    7, 27, 11, 95, 65, 325, 835, 907, 3801, 3787, 1, 1, 1, 11, 27, 33,
    99, 175, 51, 913, 331, 1851, 4133, 1, 3, 5, 5, 13, 37, 31, 99, 273,
    409, 1827, 3845, 5491, 1, 1, 3, 7, 23, 19, 107, 85, 283, 523, 509, 451,
    421, 1, 3, 5, 7, 13, 9, 51, 81, 87, 619, 61, 2803, 5271, 1, 1,
    1, 15, 9, 45, 35, 219, 401, 271, 953, 649, 6847, 1, 1, 7, 11, 9,
    45, 17, 219, 169, 837, 1483, 1605, 2901, 1, 1, 7, 7, 21, 43, 37, 33,
    291, 359, 71, 2899, 7037, 1, 3, 3, 13, 31, 53, 37, 15, 149, 949, 551,
    3445, 5455, 1, 3, 1, 5, 19, 45, 81, 223, 193, 439, 2047, 3879, 789, 1,
    1, 7, 3, 11, 63, 35, 61, 255, 563, 459, 2991, 3359, 1, 1, 5, 9,
    13, 49, 47, 185, 239, 221, 1533, 3635, 2045, 1, 3, 7, 3, 25, 37, 127,
    223, 51, 357, 483, 3837, 6873, 1, 1, 7, 9, 31, 37, 113, 31, 387, 833,
    1243, 1543, 5535, 1, 3, 1, 9, 23, 59, 119, 221, 73, 185, 2007, 2885, 2563,
    1, 1, 1, 13, 7, 33, 53, 179, 67, 185, 1541, 1807, 4659, 1, 3, 1,
    11, 31, 37, 23, 215, 269, 357, 207, 645, 4219, 1, 3, 3, 13, 19, 27,
    107, 55, 91, 71, 1695, 1815, 89, 1, 1, 3, 15, 3, 19, 35, 247, 49,
    529, 1523, 3317, 6151, 1, 1, 7, 7, 23, 25, 107, 139, 483, 503, 1277, 243,
    7879, 1, 3, 3, 13, 3, 15, 11, 197, 135, 839, 985, 275, 5527, 1, 3,
    5, 3, 25, 47, 95, 21, 113, 307, 1001, 3065, 295, 1, 1, 3, 9, 19,
    19, 99, 213, 363, 449, 735, 2851, 2521, 1, 1, 3, 9, 5, 49, 63, 61,
    157, 857, 497, 2801, 6987, 1, 1, 1, 9, 1, 41, 109, 119, 499, 939, 867,
    3675, 8023, 1, 3, 1, 1, 13, 33, 109, 123, 289, 3, 1271, 2773, 4265, 1,
    3, 1, 11, 9, 57, 83, 221, 95, 43, 1189, 457, 7133, 1, 1, 7, 3,
    11, 49, 33, 219, 229, 289, 685, 3359, 4495, 1, 3, 1, 3, 19, 43, 67,
    193, 41, 771, 407, 81, 3891, 1, 1, 7, 11, 5, 29, 51, 175, 297, 539,
    1, 2245, 6439, 1, 3, 7, 15, 21, 33, 117, 183, 511, 489, 1283, 3281, 5979,
    1, 3, 7, 5, 9, 3, 125, 147, 359, 549, 369, 3049, 2405, 1, 3, 5,
    7, 19, 5, 65, 97, 483, 377, 1523, 1457, 2995, 1, 1, 5, 1, 11, 21,
    41, 113, 277, 131, 1475, 1043, 2367, 1, 3, 3, 1, 15, 17, 101, 69, 443,
    865, 817, 1421, 5231, 1, 1, 3, 3, 3, 55, 95, 99, 75, 195, 1929, 3931,
    5855, 1, 3, 1, 3, 19, 23, 93, 213, 241, 551, 1307, 585, 7729, 1, 3,
    1, 11, 23, 15, 53, 249, 467, 519, 95, 741, 409, 1, 1, 1, 15, 29,
    37, 43, 203, 233, 877, 77, 1933, 2729, 1, 3, 7, 11, 27, 39, 43, 161,
    255, 15, 1463, 833, 495, 1, 1, 7, 11, 3, 53, 81, 67, 375, 823, 1903,
    3061, 395, 1, 1, 1, 1, 15, 37, 93, 233, 247, 501, 1321, 3275, 5409, 1,
    3, 3, 7, 7, 11, 5, 105, 139, 983, 1239, 531, 3881, 1, 1, 5, 3,
    19, 49, 107, 227, 361, 101, 355, 2649, 7383, 1, 1, 7, 5, 25, 41, 101,
    121, 209, 293, 1937, 2259, 5557, 1, 1, 3, 7, 7, 1, 9, 13, 463, 1019,
    995, 3159, 107, 1, 3, 5, 11, 5, 35, 127, 97, 261, 789, 807, 807, 6257,
    1, 1, 7, 5, 11, 13, 45, 91, 417, 101, 1973, 3645, 2107, 1, 1, 3,
    7, 5, 63, 57, 49, 203, 157, 115, 1393, 8117, 1, 3, 5, 5, 3, 43,
    15, 155, 127, 489, 1165, 3701, 4867, 1, 1, 7, 7, 29, 29, 69, 215, 415,
    367, 371, 1901, 6075, 1, 1, 1, 3, 11, 33, 89, 149, 433, 705, 1437, 1597,
    505, 1, 3, 5, 1, 13, 37, 19, 119, 5, 581, 2037, 1633, 2099, 1, 3,
    7, 13, 5, 49, 103, 245, 215, 515, 133, 2007, 1933, 1, 3, 1, 9, 1,
    3, 25, 197, 253, 387, 1683, 2267, 221, 1, 3, 5, 15, 21, 9, 73, 201,
    405, 999, 437, 3877, 6045, 1, 1, 3, 1, 31, 55, 25, 83, 421, 395, 1807,
    2129, 7797, 1, 1, 3, 1, 23, 21, 121, 183, 125, 347, 143, 3685, 4317, 1,
    3, 3, 3, 17, 45, 17, 223, 267, 795, 1815, 1309, 155, 1, 1, 1, 15,
    17, 59, 5, 133, 15, 715, 1503, 153, 2887, 1, 1, 1, 1, 27, 13, 119,
    77, 243, 995, 1851, 3719, 4695, 1, 3, 1, 5, 31, 49, 43, 165, 49, 609,
    1265, 1141, 505, 1, 1, 7, 13, 11, 63, 21, 253, 229, 585, 1543, 3719, 4141,
    1, 3, 7, 11, 23, 27, 17, 131, 295, 895, 1493, 1411, 3247, 1, 1, 5,
    9, 29, 7, 97, 15, 113, 445, 859, 1483, 1121, 1, 3, 1, 9, 13, 49,
    99, 107, 323, 201, 681, 3071, 5281, 1, 1, 1, 15, 9, 19, 61, 161, 7,
    87, 587, 2199, 2811, 1, 3, 3, 15, 15, 19, 95, 45, 299, 829, 981, 3479,
    487, 1, 1, 1, 9, 3, 37, 7, 19, 227, 13, 397, 513, 1257, 1, 1,
    5, 15, 15, 13, 17, 111, 135, 929, 1145, 811, 1801, 1, 3, 1, 3, 27,
    57, 31, 19, 279, 103, 693, 631, 3409, 1, 1, 1, 1, 15, 13, 67, 83,
    23, 799, 1735, 2063, 3363, 1, 3, 3, 7, 3, 1, 61, 31, 41, 533, 2025,
    4067, 6963, 1, 1, 5, 7, 17, 27, 81, 79, 107, 205, 29, 97, 4883, 1,
    1, 1, 5, 19, 49, 91, 201, 283, 949, 651, 3819, 5073, 1, 1, 7, 9,
    11, 13, 73, 197, 37, 219, 1931, 3369, 6017, 1, 1, 7, 15, 11, 7, 75,
    205, 7, 819, 399, 661, 6487, 1, 3, 3, 3, 27, 37, 95, 41, 307, 165,
    1077, 3485, 563, 1, 3, 5, 3, 21, 49, 57, 179, 109, 627, 1789, 431, 2941,
    1, 1, 7, 5, 11, 19, 43, 137, 149, 679, 1543, 245, 1381, 1, 3, 5,
    5, 15, 3, 69, 81, 135, 159, 1363, 3401, 6355, 1, 3, 5, 1, 9, 61,
    49, 53, 319, 25, 1647, 1297, 615, 1, 3, 5, 11, 31, 43, 9, 101, 71,
    919, 335, 3147, 5823, 1, 3, 1, 1, 15, 5, 29, 109, 511, 945, 867, 3677,
    6915, 1, 3, 3, 15, 17, 49, 91, 111, 215, 29, 1879, 97, 2505, 1, 3,
    1, 13, 19, 61, 11, 111, 163, 777, 533, 1113, 5339, 1, 1, 7, 9, 17,
    55, 117, 91, 455, 289, 557, 913, 4455, 1, 3, 1, 7, 25, 19, 123, 37,
    1, 277, 717, 2965, 4469, 1, 3, 7, 3, 19, 23, 87, 235, 209, 457, 2041,
    2893, 1805, 1, 3, 3, 5, 5, 43, 23, 61, 351, 791, 59, 2009, 2909, 1,
    1, 3, 7, 5, 1, 27, 231, 385, 257, 1261, 2701, 1807, 1, 3, 1, 1,
    27, 19, 87, 253, 131, 685, 1743, 3983, 2651, 1, 3, 7, 11, 21, 17, 11,
    81, 191, 641, 1821, 3005, 7251, 1, 3, 3, 5, 15, 31, 41, 213, 55, 931,
    1953, 49, 6037, 1, 1, 7, 15, 7, 27, 65, 223, 113, 79, 1875, 911, 5445,
    1, 3, 7, 7, 23, 55, 51, 167, 495, 25, 1585, 3447, 799, 1, 1, 3,
    7, 27, 15, 95, 193, 337, 415, 975, 3085, 967, 1, 1, 7, 15, 19, 7,
    93, 41, 433, 551, 401, 3169, 3971, 1, 1, 7, 11, 13, 15, 53, 69, 433,
    59, 1117, 3359, 6231, 1, 1, 7, 3, 23, 5, 115, 201, 225, 109, 1903, 3897,
    6265, 1, 1, 1, 11, 17, 1, 39, 143, 361, 659, 1105, 23, 4923, 1, 1,
    1, 9, 27, 57, 85, 227, 261, 119, 1881, 3965, 6999, 1, 3, 7, 7, 15,
    7, 107, 17, 315, 49, 1591, 905, 7789, 1, 3, 1, 7, 29, 3, 47, 237,
    157, 769, 839, 3199, 3195, 1, 1, 3, 15, 25, 39, 63, 15, 111, 857, 881,
    1505, 7671, 1, 1, 7, 1, 3, 35, 41, 215, 99, 895, 1025, 1483, 4707, 1,
    3, 5, 1, 1, 31, 25, 247, 113, 841, 397, 1825, 6969, 1, 1, 3, 5,
    19, 41, 49, 243, 225, 973, 241, 175, 1041, 1, 1, 1, 7, 15, 15, 105,
    141, 83, 75, 1675, 3523, 5219, 1, 1, 7, 5, 13, 27, 47, 199, 445, 841,
    959, 1157, 2209, 1, 3, 5, 15, 23, 31, 31, 81, 85, 33, 785, 2639, 7799,
    1, 1, 5, 13, 21, 3, 47, 99, 235, 943, 1731, 2467, 7891, 1, 1, 1,
    3, 17, 53, 85, 219, 73, 131, 1339, 875, 1191, 1, 1, 5, 7, 17, 63,
    113, 7, 185, 557, 749, 3563, 4973, 1, 3, 3, 15, 15, 21, 43, 111, 155,
    689, 345, 423, 3597, 1, 1, 5, 1, 15, 29, 93, 5, 361, 713, 695, 3937,
    425, 1, 3, 7, 7, 13, 41, 115, 175, 315, 937, 123, 2841, 4457, 1, 1,
    3, 11, 25, 5, 103, 53, 423, 811, 657, 399, 7257, 1, 1, 1, 1, 1,
    13, 101, 211, 383, 325, 97, 1703, 4429, 1, 3, 7, 9, 31, 45, 83, 157,
    509, 701, 841, 1105, 3643, 1, 1, 1, 7, 1, 9, 69, 17, 129, 281, 1161,
    2945, 7693, 1, 3, 7, 1, 11, 29, 51, 143, 77, 433, 1723, 2317, 5641, 1,
    1, 1, 1, 21, 43, 13, 67, 177, 505, 1629, 1267, 4885, 1, 1, 3, 11,
    27, 63, 111, 47, 233, 781, 453, 1679, 3209, 1, 1, 3, 13, 29, 27, 119,
    141, 493, 971, 461, 1159, 633, 1, 1, 3, 15, 23, 5, 79, 215, 163, 149,
    1805, 2399, 61, 1, 3, 5, 13, 19, 5, 1, 39, 409, 561, 709, 829, 1357,
    1, 3, 3, 13, 19, 43, 9, 177, 449, 447, 73, 2107, 5669, 1, 3, 5,
    1, 23, 13, 63, 109, 203, 593, 829, 4017, 6881, 1, 1, 5, 7, 3, 9,
    53, 175, 391, 169, 1283, 3793, 4451, 1, 1, 5, 7, 29, 43, 9, 5, 209,
    77, 927, 2941, 8145, 1, 3, 5, 15, 17, 49, 5, 143, 131, 771, 1685, 925,
    2175, 1, 1, 3, 11, 27, 27, 27, 159, 161, 1015, 1587, 4049, 1983, 1, 3,
    1, 3, 23, 57, 119, 67, 481, 577, 389, 3319, 5325, 1, 3, 5, 1, 19,
    39, 87, 61, 329, 657, 1773, 31, 1707, 1, 1, 3, 1, 5, 25, 15, 241,
    131, 815, 1751, 3029, 8039, 1, 3, 3, 13, 27, 13, 77, 87, 437, 57, 621,
    1031, 7891, 1, 3, 1, 13, 23, 51, 117, 37, 331, 745, 605, 3179, 4713, 1,
    1, 5, 5, 19, 17, 99, 167, 87, 721, 737, 789, 2165, 1, 3, 5, 13,
    1, 51, 119, 211, 165, 299, 1327, 3053, 3343, 1, 1, 5, 15, 29, 45, 17,
    129, 67, 345, 1553, 2705, 7369, 1, 1, 1, 9, 23, 7, 13, 209, 7, 407,
    317, 3077, 7287, 1, 1, 1, 5, 9, 59, 89, 3, 487, 451, 505, 2499, 7563,
    1, 3, 1, 7, 21, 1, 21, 203, 101, 417, 1389, 2751, 1397, 1, 3, 7,
    13, 7, 31, 3, 247, 349, 485, 1259, 549, 6321, 1, 1, 7, 7, 27, 33,
    107, 197, 293, 729, 1753, 2571, 103, 1, 3, 5, 9, 25, 35, 5, 253, 137,
    213, 2041, 3387, 1809, 1, 1, 7, 13, 15, 35, 67, 83, 295, 175, 839, 2831,
    839, 1, 3, 3, 11, 3, 17, 55, 141, 247, 991, 117, 3799, 1221, 1, 1,
    5, 1, 11, 37, 87, 233, 457, 653, 899, 2933, 3105, 1, 1, 3, 15, 3,
    31, 67, 167, 437, 9, 651, 1109, 1139, 1, 1, 3, 1, 7, 63, 67, 17,
    11, 883, 1855, 1941, 4751, 1, 3, 7, 9, 19, 33, 113, 117, 495, 39, 1795,
    2561, 5519, 1, 1, 7, 5, 1, 3, 103, 37, 201, 223, 1101, 877, 6483, 1,
    1, 5, 9, 29, 49, 51, 33, 439, 917, 861, 1321, 2135, 1, 1, 3, 3,
    1, 5, 17, 93, 217, 619, 613, 1357, 6095, 1, 3, 1, 11, 3, 21, 5,
    41, 15, 175, 843, 2937, 6849, 1, 3, 3, 7, 9, 57, 55, 127, 79, 287,
    445, 2205, 7989, 1, 1, 7, 13, 23, 17, 93, 129, 157, 135, 1747, 1813, 4183,
    1, 1, 1, 5, 31, 59, 99, 33, 425, 329, 887, 367, 1761, 1, 1, 7,
    9, 17, 53, 77, 139, 435, 387, 49, 3649, 1773, 1, 3, 3, 15, 21, 57,
    45, 161, 331, 719, 273, 3479, 4173, 1, 1, 3, 9, 3, 3, 105, 201, 373,
    877, 919, 1263, 6649, 1, 3, 1, 15, 13, 43, 13, 99, 73, 163, 353, 3569,
    5601, 1, 3, 7, 3, 5, 9, 69, 177, 449, 47, 781, 1125, 4245, 1, 1,
    1, 5, 3, 45, 1, 123, 409, 903, 205, 2057, 7637, 1, 3, 5, 9, 19,
    47, 87, 135, 481, 799, 101, 3409, 2241, 1, 3, 1, 13, 3, 25, 15, 27,
    181, 967, 669, 2577, 7249, 1, 1, 7, 3, 31, 5, 103, 53, 1, 911, 1209,
    3697, 6685, 1, 1, 3, 1, 5, 5, 49, 135, 281, 747, 761, 2973, 7963, 1,
    3, 3, 5, 19, 61, 125, 199, 299, 515, 1365, 369, 7027, 1, 3, 1, 7,
    5, 41, 63, 229, 283, 571, 147, 447, 657, 1, 3, 1, 11, 5, 15, 55,
    7, 259, 61, 27, 1429, 5631, 1, 1, 5, 1, 3, 53, 51, 253, 155, 553,
    1293, 3735, 6567, 1, 3, 5, 9, 5, 41, 21, 159, 101, 785, 1981, 3799, 7693,
    1, 3, 7, 7, 9, 3, 95, 105, 129, 213, 1215, 1027, 5699, 1, 1, 3,
    3, 29, 13, 9, 253, 449, 321, 341, 2879, 171, 1, 3, 7, 11, 21, 11,
    75, 35, 43, 965, 675, 2217, 7175, 1, 1, 5, 15, 31, 5, 29, 137, 311,
    751, 47, 1367, 5921, 1, 1, 3, 15, 17, 1, 45, 69, 55, 649, 835, 569,
    7615, 1, 3, 1, 13, 31, 7, 23, 15, 391, 145, 1845, 1825, 1403, 1, 1,
    3, 15, 5, 9, 79, 77, 105, 399, 1933, 2503, 4781, 1, 3, 1, 3, 17,
    47, 19, 13, 107, 475, 759, 2933, 3761, 1, 1, 7, 11, 3, 7, 121, 209,
    397, 877, 293, 847, 7039, 1, 1, 1, 15, 29, 45, 5, 109, 335, 461, 143,
    931, 4045, 1, 3, 1, 7, 11, 57, 73, 89, 201, 173, 803, 3953, 5205, 1,
    1, 5, 11, 11, 33, 37, 29, 263, 1019, 657, 1453, 7807, 1, 3, 3, 13,
    31, 25, 37, 47, 261, 607, 1703, 2603, 417, 1, 1, 1, 1, 31, 61, 45,
    115, 275, 239, 1989, 1897, 4329, 1, 3, 5, 3, 31, 3, 11, 173, 335, 579,
    1193, 2219, 7875, 1, 1, 7, 9, 29, 45, 13, 67, 399, 177, 1293, 3865, 2225,
    1, 1, 7, 11, 11, 51, 121, 227, 469, 905, 929, 2635, 4165, 1, 3, 7,
    9, 13, 39, 55, 167, 23, 147, 1603, 2083, 4645, 1, 1, 3, 15, 27, 53,
    11, 155, 157, 629, 259, 3009, 4605, 1, 3, 1, 7, 15, 47, 51, 1, 259,
    603, 887, 2833, 6581, 1, 3, 5, 3, 1, 47, 91, 43, 361, 571, 29, 1453,
    4269, 1, 1, 3, 9, 11, 51, 55, 23, 415, 277, 1423, 3475, 1527, 1, 1,
    3, 11, 29, 49, 101, 75, 299, 709, 805, 4037, 4389, 1, 1, 7, 3, 23,
    1, 37, 51, 379, 771, 1301, 3717, 6673, 1, 1, 5, 3, 23, 11, 125, 177,
    375, 665, 951, 1577, 2603, 1, 1, 1, 1, 1, 5, 71, 255, 21, 459, 467,
    2083, 5415, 1, 1, 5, 13, 23, 29, 109, 157, 363, 971, 549, 647, 1177, 1,
    1, 3, 9, 7, 15, 101, 3, 365, 213, 745, 1155, 6099, 1, 3, 5, 15,
    15, 19, 47, 179, 303, 521, 1279, 219, 2415, 1, 3, 3, 13, 27, 11, 83,
    165, 369, 989, 261, 3933, 4809, 1, 1, 3, 11, 31, 59, 1, 185, 53, 703,
    1471, 2935, 1107, 1, 3, 3, 7, 25, 3, 81, 27, 93, 521, 433, 2859, 5861,
    1, 3, 3, 11, 29, 15, 49, 167, 315, 927, 543, 3473, 4307, 1, 3, 1,
    3, 29, 33, 53, 15, 183, 691, 703, 1311, 3393, 1, 3, 5, 13, 23, 49,
    3, 11, 1, 357, 1407, 415, 7211, 1, 3, 7, 15, 1, 25, 91, 113, 323,
    371, 189, 925, 1181, 1, 3, 3, 3, 17, 59, 119, 199, 115, 223, 877, 2193,
    193, 1, 1, 1, 5, 5, 35, 31, 59, 437, 411, 37, 2405, 3797, 1, 3,
    1, 13, 9, 37, 1, 241, 59, 157, 1785, 1223, 563, 1, 3, 5, 13, 3,
    21, 25, 95, 15, 745, 85, 701, 5361, 1, 3, 7, 1, 31, 33, 111, 195,
    35, 913, 2013, 2951, 6611, 1, 3, 5, 1, 19, 3, 75, 119, 111, 409, 951,
    1457, 4957, 1, 3, 1, 15, 19, 59, 3, 155, 237, 657, 1967, 3323, 6235, 1,
    1, 5, 1, 3, 19, 45, 105, 377, 881, 167, 2255, 4483, 1, 1, 7, 7,
    13, 13, 99, 89, 201, 279, 161, 2483, 6001, 1, 1, 7, 3, 13, 17, 97,
    129, 137, 377, 1519, 183, 3725, 1, 1, 7, 9, 9, 5, 45, 135, 115, 181,
    1685, 3505, 4387, 1, 1, 1, 1, 19, 35, 69, 113, 305, 419, 949, 2969, 247,
    1, 1, 5, 13, 23, 61, 13, 139, 501, 811, 67, 1501, 6493, 1, 1, 3,
    13, 15, 41, 27, 217, 293, 13, 145, 2631, 6991, 1, 3, 3, 13, 15, 37,
    71, 123, 285, 49, 627, 1283, 5993, 1, 3, 3, 11, 9, 25, 11, 1, 203,
    353, 1347, 1999, 2799, 1, 3, 5, 1, 7, 49, 101, 231, 499, 63, 1977, 2207,
    7829, 1, 1, 7, 1, 17, 15, 115, 139, 381, 943, 623, 4037, 2971, 1, 1,
    3, 5, 13, 55, 23, 87, 139, 795, 1669, 1375, 1185, 1, 3, 3, 5, 5,
    45, 97, 253, 241, 333, 645, 555, 7867, 1, 3, 5, 1, 1, 1, 89, 27,
    407, 509, 1433, 609, 2355, 1, 3, 7, 1, 27, 29, 5, 157, 495, 811, 1293,
    1143, 827, 1, 1, 3, 3, 25, 49, 127, 111, 191, 3, 845, 1383, 2521, 1,
    1, 5, 7, 5, 51, 101, 155, 237, 461, 831, 3091, 3851, 1, 3, 7, 1,
    29, 35, 105, 91, 285, 705, 131, 395, 6011, 1, 3, 5, 3, 13, 21, 83,
    173, 221, 827, 1775, 1931, 6727, 1, 1, 3, 5, 3, 25, 95, 115, 205, 569,
    1447, 933, 6425, 1, 1, 7, 9, 31, 3, 17, 175, 145, 447, 1321, 1069, 6527,
    1, 1, 3, 3, 23, 1, 79, 51, 421, 419, 873, 3939, 1801, 1, 1, 5,
    1, 3, 39, 15, 85, 169, 669, 919, 397, 5579, 1, 3, 5, 1, 21, 61,
    87, 217, 251, 619, 1091, 4009, 229, 1, 1, 1, 11, 23, 55, 85, 121, 363,
    867, 315, 447, 3373, 1, 3, 3, 13, 29, 19, 89, 85, 137, 469, 1873, 2765,
    3975, 1, 3, 7, 13, 19, 63, 61, 77, 67, 361, 11, 1787, 4703, 1, 1,
    3, 11, 7, 15, 127, 105, 179, 857, 1671, 3647, 3389, 1, 1, 1, 7, 19,
    21, 99, 161, 499, 519, 1287, 2973, 479, 1, 1, 3, 13, 29, 51, 95, 251,
    55, 519, 1955, 2881, 5951, 1, 1, 3, 11, 23, 63, 121, 237, 175, 311, 701,
    1539, 2383, 1, 1, 7, 5, 5, 45, 73, 97, 5, 153, 715, 2037, 3353, 1,
    1, 1, 3, 13, 7, 67, 173, 425, 843, 1497, 2729, 5193, 1, 1, 7, 1,
    23, 3, 119, 11, 77, 141, 1905, 2269, 4269, 1, 1, 7, 15, 1, 23, 79,
    251, 439, 603, 405, 2449, 6383, 1, 3, 7, 11, 29, 27, 47, 255, 47, 661,
    1967, 1007, 3689, 1, 3, 7, 5, 19, 39, 35, 115, 417, 373, 291, 329, 603,
    1, 3, 1, 9, 11, 33, 27, 193, 207, 423, 1311, 1369, 7307, 1, 1, 3,
    11, 9, 29, 83, 17, 497, 493, 329, 3141, 5935, 1, 3, 1, 5, 31, 51,
    29, 171, 51, 493, 1621, 3501, 4091, 1, 1, 5, 9, 21, 43, 105, 207, 245,
    363, 1191, 699, 1139, 1, 1, 3, 11, 19, 5, 81, 119, 247, 169, 1337, 45,
    6565, 1, 3, 1, 11, 3, 51, 3, 101, 159, 11, 253, 299, 5043, 1, 3,
    1, 5, 11, 53, 85, 39, 57, 645, 2007, 1039, 3627, 1, 3, 5, 3, 17,
    61, 97, 165, 415, 357, 283, 601, 5505, 1, 3, 7, 3, 9, 51, 49, 85,
    3, 227, 137, 309, 243, 1, 1, 5, 3, 11, 59, 11, 131, 409, 703, 455,
    123, 6727, 1, 3, 7, 9, 25, 49, 21, 171, 287, 379, 667, 313, 713, 1,
    1, 3, 9, 7, 35, 47, 3, 367, 581, 1627, 1665, 3905, 1, 3, 1, 1,
    29, 57, 35, 55, 255, 653, 823, 2197, 6179, 1, 3, 7, 15, 17, 15, 117,
    83, 359, 163, 115, 2999, 5373, 1, 1, 5, 3, 21, 61, 35, 97, 71, 687,
    207, 2917, 1049, 1, 1, 1, 15, 13, 15, 125, 81, 263, 661, 417, 3243, 1669,
    1, 1, 7, 3, 3, 19, 111, 193, 443, 339, 659, 1211, 1557, 1, 3, 1,
    3, 27, 3, 3, 173, 391, 213, 803, 3281, 3207, 1, 1, 5, 15, 19, 1,
    7, 211, 157, 603, 403, 1387, 1583,
];

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sobol_engine_matches_pytorch_bit_for_bit_up_to_dim_1111() {
        // Exact PyTorch docstring example: SobolEngine(dimension=5).draw(3)
        let mut eng5 = SobolEngine::new(5, false, None).expect("sobol5");
        let pts3 = eng5.draw(3, DType::F32, Device::Cpu).expect("draw3");
        assert_eq!(pts3.dims(), &[3, 5]);
        assert_eq!(eng5.num_generated(), 3);
        let expected_3: Vec<f32> = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, // pt 0
            0.5, 0.5, 0.5, 0.5, 0.5, // pt 1
            0.75, 0.25, 0.25, 0.25, 0.75, // pt 2
        ];
        assert_eq!(pts3.to_f32_vec().expect("f32"), expected_3);

        // Verify fast_forward + draw equals sequential draw
        let mut eng_ff = SobolEngine::new(5, false, None).expect("sobol5_ff");
        eng_ff.fast_forward(3).expect("ff");
        let next_ff = eng_ff.draw(5, DType::F64, Device::Cpu).expect("draw_ff");
        let next_seq = eng5.draw(5, DType::F64, Device::Cpu).expect("draw_seq");
        assert_eq!(
            next_ff.to_f64_vec().expect("ff64"),
            next_seq.to_f64_vec().expect("seq64")
        );

        // Exact PyTorch 2.14.1 oracle points at dim = 1111 (rows 15, 37, 63)
        let mut eng_max = SobolEngine::new(1111, false, None).expect("sobol1111");
        let pts64 = eng_max
            .draw_base2(6, DType::F64, Device::Cpu)
            .expect("draw_base2");
        assert_eq!(pts64.dims(), &[64, 1111]);
        let flat = pts64.to_f64_vec().expect("f64");
        let cols = [0usize, 1, 2, 10, 100, 500, 1110];
        let ref_15 = [0.0625, 0.9375, 0.5625, 0.0625, 0.4375, 0.0625, 0.9375];
        let ref_37 = [
            0.921875, 0.640625, 0.578125, 0.015625, 0.359375, 0.171875, 0.984375,
        ];
        let ref_63 = [
            0.015625, 0.796875, 0.359375, 0.421875, 0.578125, 0.640625, 0.015625,
        ];
        for (k, &c) in cols.iter().enumerate() {
            assert_eq!(flat[15 * 1111 + c], ref_15[k]);
            assert_eq!(flat[37 * 1111 + c], ref_37[k]);
            assert_eq!(flat[63 * 1111 + c], ref_63[k]);
        }

        // Scrambling determinism + reset
        let mut s1 = SobolEngine::new(8, true, Some(42)).expect("s1");
        let mut s2 = SobolEngine::new(8, true, Some(42)).expect("s2");
        let a = s1.draw(16, DType::F64, Device::Cpu).expect("a");
        let b = s2.draw(16, DType::F64, Device::Cpu).expect("b");
        assert_eq!(a.to_f64_vec().expect("a"), b.to_f64_vec().expect("b"));
        s1.reset();
        assert_eq!(s1.num_generated(), 0);
        let a2 = s1.draw(16, DType::F64, Device::Cpu).expect("a2");
        assert_eq!(a.to_f64_vec().expect("a"), a2.to_f64_vec().expect("a2"));
    }

    #[test]
    fn flex_attention_autograd_and_block_mask_parity() {
        let q = Tensor::from_f64(
            &[0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, 0.8],
            &[1, 1, 4, 2],
            Device::Cpu,
        )
        .expect("q")
        .with_requires_grad(true);
        let k = Tensor::from_f64(
            &[0.1, 0.5, -0.3, 0.4, 0.6, -0.1, 0.2, 0.2],
            &[1, 1, 4, 2],
            Device::Cpu,
        )
        .expect("k")
        .with_requires_grad(true);
        let v = Tensor::from_f64(
            &[1.0, 2.0, -1.0, 0.5, 0.3, -0.7, 0.9, 1.1],
            &[1, 1, 4, 2],
            Device::Cpu,
        )
        .expect("v")
        .with_requires_grad(true);

        // Causal via FlexScoreMod::Causal vs Causal via create_block_mask with block_size=(2, 2)
        let out_sm = flex_attention(&q, &k, &v, Some(&FlexScoreMod::Causal), None, None, false)
            .expect("flex causal");
        let bm = create_block_mask(|_b, _h, qi, kj| kj <= qi, 1, 1, 4, 4, (2, 2), Device::Cpu)
            .expect("bm");
        let out_bm = flex_attention(&q, &k, &v, None, Some(&bm), None, false).expect("flex bm");
        let a = out_sm.to_f64_vec().expect("a");
        let b = out_bm.to_f64_vec().expect("b");
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-12, "causal mismatch: {x} vs {y}");
        }

        // Autograd backward on BiasTensor
        let bias = Tensor::from_f64(&[0.1, -0.2, 0.3, -0.1], &[1, 1, 1, 4], Device::Cpu)
            .expect("bias")
            .with_requires_grad(true);
        let out = flex_attention(
            &q,
            &k,
            &v,
            Some(&FlexScoreMod::BiasTensor { bias: bias.clone() }),
            Some(&bm),
            None,
            false,
        )
        .expect("flex bias");
        out.sum_dims(&[], false)
            .expect("sum")
            .backward()
            .expect("bwd");
        assert!(q.grad().is_some());
        assert!(k.grad().is_some());
        assert!(v.grad().is_some());
        assert_eq!(bias.grad().expect("dbias").dims(), &[1, 1, 1, 4]);
    }

    #[test]
    fn conv_tbc_fmp_threshold_rrelu_binomial_poisson_smoke() {
        // conv_tbc matches PyTorch 2.14.1 oracle
        let inp_vals: Vec<f64> = (0..24).map(|i| (i as f64) * 0.1 - 1.0).collect();
        let wt_vals: Vec<f64> = (0..18).map(|i| ((i as f64) * 0.3).sin()).collect();
        let inp = Tensor::from_f64(&inp_vals, &[4, 2, 3], Device::Cpu)
            .expect("inp")
            .with_requires_grad(true);
        let wt = Tensor::from_f64(&wt_vals, &[3, 3, 2], Device::Cpu)
            .expect("wt")
            .with_requires_grad(true);
        let bs = Tensor::from_f64(&[0.25, -0.5], &[2], Device::Cpu)
            .expect("bs")
            .with_requires_grad(true);
        let y = conv_tbc(&inp, &wt, &bs, 1).expect("conv_tbc");
        let yv = y.to_f64_vec().expect("yv");
        let expected = [
            -0.806946669,
            -0.8681262681,
            -0.9628956705,
            -1.30560649,
            -2.3726541669,
            -3.5415971266,
        ];
        for (a, b) in yv.iter().take(6).zip(&expected) {
            assert!((a - b).abs() < 1e-8, "conv_tbc mismatch: {a} vs {b}");
        }
        y.sum_dims(&[], false)
            .expect("sum")
            .backward()
            .expect("bwd");
        assert!(inp.grad().is_some() && wt.grad().is_some() && bs.grad().is_some());

        // fractional_max_pool2d & 3d match PyTorch 2.14.1 oracle
        let x2 = Tensor::from_f32(
            &(0..25).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 1, 5, 5],
            Device::Cpu,
        )
        .expect("x2")
        .with_requires_grad(true);
        let rs2 = Tensor::from_f32(&[0.25, 0.75], &[1, 1, 2], Device::Cpu).expect("rs2");
        let (o2, i2) = fractional_max_pool2d_with_indices(&x2, [2, 2], [3, 3], Some(&rs2), None)
            .expect("fmp2d");
        assert_eq!(
            o2.to_f32_vec().expect("o2"),
            vec![6.0, 7.0, 9.0, 11.0, 12.0, 14.0, 21.0, 22.0, 24.0]
        );
        assert_eq!(
            i2.to_i64_vec().expect("i2"),
            vec![6, 7, 9, 11, 12, 14, 21, 22, 24]
        );
        o2.sum_dims(&[], false)
            .expect("sum2")
            .backward()
            .expect("bwd2");
        assert_eq!(
            x2.grad()
                .expect("g2")
                .to_f32_vec()
                .expect("g2v")
                .iter()
                .sum::<f32>(),
            9.0
        );

        let x3 = Tensor::from_f32(
            &(0..64).map(|i| i as f32).collect::<Vec<_>>(),
            &[1, 1, 4, 4, 4],
            Device::Cpu,
        )
        .expect("x3");
        let rs3 = Tensor::from_f32(&[0.2, 0.5, 0.8], &[1, 1, 3], Device::Cpu).expect("rs3");
        let (o3, i3) =
            fractional_max_pool3d_with_indices(&x3, [2, 2, 2], [2, 2, 2], Some(&rs3), None)
                .expect("fmp3d");
        assert_eq!(
            o3.to_f32_vec().expect("o3"),
            vec![21.0, 23.0, 29.0, 31.0, 53.0, 55.0, 61.0, 63.0]
        );
        assert_eq!(
            i3.to_i64_vec().expect("i3"),
            vec![21, 23, 29, 31, 53, 55, 61, 63]
        );

        // threshold & threshold_ + rrelu & rrelu_
        let t_in = Tensor::from_f32(&[-1.0, 0.0, 0.5, 2.0], &[4], Device::Cpu)
            .expect("t_in")
            .with_requires_grad(true);
        let t_out = threshold(&t_in, 0.25, -5.0).expect("thresh");
        assert_eq!(t_out.to_f32_vec().expect("tv"), vec![-5.0, -5.0, 0.5, 2.0]);
        t_out
            .sum_dims(&[], false)
            .expect("ts")
            .backward()
            .expect("tb");
        assert_eq!(
            t_in.grad().expect("tg").to_f32_vec().expect("tgv"),
            vec![0.0, 0.0, 1.0, 1.0]
        );

        let mut gen = Generator::new(123);
        let r_in = Tensor::from_f32(&[-2.0, 0.0, 3.0], &[3], Device::Cpu).expect("r_in");
        rrelu_(&r_in, 0.1, 0.3, false, Some(&mut gen)).expect("rrelu_");
        let rv = r_in.to_f32_vec().expect("rv");
        assert!((rv[0] - (-0.4)).abs() < 1e-6);
        assert_eq!(rv[1], 0.0);
        assert_eq!(rv[2], 3.0);

        // binomial & poisson statistical sanity
        let cnt = Tensor::full(&[2000], 20.0, Device::Cpu).expect("cnt");
        let prb = Tensor::full(&[1], 0.3, Device::Cpu).expect("prb");
        let b_s = binomial(&cnt, &prb, Some(&mut gen)).expect("binom");
        let b_mean: f32 = b_s.to_f32_vec().expect("bv").iter().sum::<f32>() / 2000.0;
        assert!(
            (b_mean - 6.0).abs() < 0.3,
            "binomial mean {b_mean} far from 6.0"
        );

        let lam = Tensor::full(&[2000], 12.0, Device::Cpu).expect("lam");
        let p_s = poisson(&lam, Some(&mut gen)).expect("pois");
        let p_mean: f32 = p_s.to_f32_vec().expect("pv").iter().sum::<f32>() / 2000.0;
        assert!(
            (p_mean - 12.0).abs() < 0.4,
            "poisson mean {p_mean} far from 12.0"
        );
    }

    #[test]
    fn wave14_remediation_edge_cases() {
        // 1. flex_attention rejects mismatched block_mask shape before to_dense
        let q = Tensor::zeros(&[2, 2, 4, 4], DType::F32, Device::Cpu).expect("q");
        let k = Tensor::zeros(&[2, 2, 4, 4], DType::F32, Device::Cpu).expect("k");
        let v = Tensor::zeros(&[2, 2, 4, 4], DType::F32, Device::Cpu).expect("v");
        let bad_bm =
            create_block_mask(|_, _, _, _| true, 2, 2, 8, 4, (2, 2), Device::Cpu).expect("bad_bm");
        assert!(
            flex_attention(&q, &k, &v, None, Some(&bad_bm), None, false).is_err(),
            "mismatched block_mask q_len must return ShapeMismatch"
        );

        // 2. empty F64 flex_attention returns F64 LSE
        let q0 = Tensor::zeros(&[1, 2, 0, 4], DType::F64, Device::Cpu).expect("q0");
        let k0 = Tensor::zeros(&[1, 2, 4, 4], DType::F64, Device::Cpu).expect("k0");
        let v0 = Tensor::zeros(&[1, 2, 4, 4], DType::F64, Device::Cpu).expect("v0");
        let (_o0, lse0) =
            flex_attention_with_lse(&q0, &k0, &v0, None, None, None, false).expect("empty f64");
        assert_eq!(lse0.dtype(), DType::F64);

        // 3. generate_random_samples_tensor never rounds to 1.0 across low-precision float dtypes
        let mut rng = Generator::new(999);
        for dt in [
            DType::F64,
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::F8E4M3Fn,
            DType::F8E5M2,
        ] {
            let rs = generate_random_samples_tensor(&[512], dt, Device::Cpu, Some(&mut rng))
                .expect("rs");
            let vals = rs.to_f64_vec().expect("rs vals");
            assert!(
                vals.iter()
                    .all(|&x| x.is_finite() && (0.0..1.0).contains(&x)),
                "random samples for {dt} must stay strictly in [0, 1)"
            );
        }

        // 4. threshold exact f64 precision & NaN propagation (fwd, bwd, create_graph=true)
        let t_exact = 1.0f64 + 1e-12;
        let v_exact = -3.0f64 - 1e-12;
        let x64 = Tensor::from_f64(&[1.0, t_exact, 1.0 + 2e-12, f64::NAN], &[4], Device::Cpu)
            .expect("x64")
            .with_requires_grad(true);
        let y64 = threshold(&x64, t_exact, v_exact).expect("thresh f64");
        let yv = y64.to_f64_vec().expect("yv");
        assert_eq!(yv[0], v_exact);
        assert_eq!(yv[1], v_exact);
        assert_eq!(yv[2], 1.0 + 2e-12);
        assert!(yv[3].is_nan());

        let go = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu).expect("go");
        let g1 = crate::autograd::grad(
            &[&y64],
            &[&x64],
            Some(std::slice::from_ref(&go)),
            true,
            false,
        )
        .expect("bwd1");
        assert_eq!(
            g1[0].as_ref().expect("g1").to_f64_vec().expect("g1v"),
            vec![0.0, 0.0, 30.0, 40.0]
        );
        let g2 = crate::autograd::grad(&[&y64], &[&x64], Some(&[go]), false, true).expect("bwd2");
        assert_eq!(
            g2[0].as_ref().expect("g2").to_f64_vec().expect("g2v"),
            vec![0.0, 0.0, 30.0, 40.0]
        );

        // 5. rrelu backward NaN parity between create_graph=false and create_graph=true
        let rx = Tensor::from_f64(&[-1.0, 0.0, 2.0, f64::NAN], &[4], Device::Cpu)
            .expect("rx")
            .with_requires_grad(true);
        let ry = rrelu(&rx, 0.25, 0.25, false, None).expect("rrelu");
        let rgo = Tensor::from_f64(&[2.0, 4.0, 6.0, 8.0], &[4], Device::Cpu).expect("rgo");
        let rg_no = crate::autograd::grad(
            &[&ry],
            &[&rx],
            Some(std::slice::from_ref(&rgo)),
            true,
            false,
        )
        .expect("rrelu bwd1");
        let rg_cg =
            crate::autograd::grad(&[&ry], &[&rx], Some(&[rgo]), false, true).expect("rrelu bwd2");
        let rg_no_v = rg_no[0]
            .as_ref()
            .expect("rg_no")
            .to_f64_vec()
            .expect("rg_nov");
        let rg_cg_v = rg_cg[0]
            .as_ref()
            .expect("rg_cg")
            .to_f64_vec()
            .expect("rg_cgv");
        assert_eq!(rg_no_v, rg_cg_v);
        assert_eq!(rg_no_v, vec![0.5, 1.0, 6.0, 2.0]);

        // 6. binomial huge count >= 2^64 and pf == 0.0 / 1.0
        let c_big = Tensor::from_f64(&[1e25, 1e25, 1e25], &[3], Device::Cpu).expect("c_big");
        let p_edge = Tensor::from_f64(&[0.0, 1.0, 0.5], &[3], Device::Cpu).expect("p_edge");
        let b_big = binomial(&c_big, &p_edge, Some(&mut rng))
            .expect("binomial big")
            .to_f64_vec()
            .expect("b_big");
        assert_eq!(b_big[0], 0.0);
        assert_eq!(b_big[1], 1e25);
        assert!(b_big[2].is_finite() && (b_big[2] - 5e24).abs() < 1e16);

        // 7. poisson huge rate >= 1e12 & 1e300 stays finite and accurate
        let r_big = Tensor::from_f64(&[1e12, 1e20, 1e300], &[3], Device::Cpu).expect("r_big");
        let p_big = poisson(&r_big, Some(&mut rng))
            .expect("poisson big")
            .to_f64_vec()
            .expect("p_big");
        assert!(p_big.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!((p_big[0] - 1e12).abs() < 1e8);
        assert!((p_big[1] - 1e20).abs() < 1e13);
    }
}
