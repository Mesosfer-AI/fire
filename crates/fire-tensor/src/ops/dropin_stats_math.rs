//! Wave 11 Group 24A order statistics, `NaN`-safe reductions, elementary math, and view/split
//! helpers matching PyTorch 2.14.1 forward and reverse-mode autograd semantics.
//!
//! All order statistics and `NaN` reductions dispatch natively to `fire_backend::dispatch_dropin`
//! (`run_median_dim`, `run_kthvalue_dim`, `run_mode_dim`, `run_quantile_dim`,
//! `run_nan_reduce_dim`), and all elementary math ops and backward passes compose native
//! differentiable `Tensor` primitives so live OpenCL iGPU execution maintains
//! `cpu_fallback_ops == 0`.

use std::f64::consts::{LN_10, LN_2, LOG2_E, PI};
use std::sync::Arc;

pub use fire_backend::QuantileInterp;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_f64_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

// ============================================================================
// Internal Helpers
// ============================================================================

/// Resolves and validates a list of reduction axes (negative dims allowed, duplicates rejected),
/// returning sorted ascending unique axes.
fn resolve_unique_dims(shape: &Shape, dims: &[isize], op: &str) -> FireResult<Vec<usize>> {
    let rank = shape.rank();
    let mut seen = vec![false; rank];
    let mut resolved = Vec::with_capacity(dims.len());
    for &d in dims {
        let u = shape.resolve_dim(d)?;
        if seen[u] {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): duplicate reduction dimension {d} (resolved {u}) for shape {shape}"
            )));
        }
        seen[u] = true;
        resolved.push(u);
    }
    resolved.sort_unstable();
    Ok(resolved)
}

#[inline]
fn is_identity_perm(perm: &[usize]) -> bool {
    perm.iter().enumerate().all(|(i, &p)| i == p)
}

/// Promotes a pair of floating-point tensors on the same device to their common dtype,
/// preserving autograd through any required cast.
fn promote_float_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    validate_float_dtype(op, a)?;
    validate_float_dtype(op, b)?;
    let dt = DType::promote(a.dtype(), b.dtype());
    let a_p = if a.dtype() == dt {
        a.clone()
    } else {
        a.to_dtype(dt)?
    };
    let b_p = if b.dtype() == dt {
        b.clone()
    } else {
        b.to_dtype(dt)?
    };
    Ok((a_p, b_p, dt))
}

/// Splits `x` along `dim` into `sections` equal-size zero-copy `narrow` views, requiring
/// `x.dims()[dim] % sections == 0` (matching PyTorch `hsplit` / `vsplit` / `dsplit`).
fn split_sections_exact(
    op: &str,
    x: &Tensor,
    dim: usize,
    sections: usize,
) -> FireResult<Vec<Tensor>> {
    if sections == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): number of sections must be > 0"
        )));
    }
    let dim_size = x.dims()[dim];
    if !dim_size.is_multiple_of(sections) {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): dimension {dim} of size {dim_size} is not divisible by {sections}"
        )));
    }
    let sec_len = dim_size / sections;
    let d_i = dim as isize;
    let mut out = Vec::with_capacity(sections);
    for i in 0..sections {
        let start = if sec_len == 0 { 0 } else { i * sec_len };
        out.push(x.narrow(d_i, start, sec_len)?);
    }
    Ok(out)
}

/// Splits `x` along `dim` at explicit boundary `indices`, returning `indices.len() + 1`
/// zero-copy `narrow` views (matching PyTorch `hsplit` / `vsplit` / `dsplit`).
fn split_at_indices(x: &Tensor, dim: usize, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    let dim_size = x.dims()[dim];
    let d_i = dim as isize;
    let mut out = Vec::with_capacity(indices.len() + 1);
    let mut start = 0usize;
    for &raw_end in indices {
        let end = raw_end.min(dim_size);
        let len = end.saturating_sub(start);
        let safe_start = if len == 0 { 0 } else { start };
        out.push(x.narrow(d_i, safe_start, len)?);
        start = end;
    }
    let tail_len = dim_size.saturating_sub(start);
    let safe_start = if tail_len == 0 { 0 } else { start };
    out.push(x.narrow(d_i, safe_start, tail_len)?);
    Ok(out)
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Checks whether a strided tensor layout maps more than one logical coordinate to the same
/// physical storage slot (pure metadata inspection; reads no tensor buffer data).
pub(crate) fn layout_has_overlap(shape: &Shape, strides: &Strides, offset: usize) -> bool {
    let numel = shape.numel();
    if numel <= 1 {
        return false;
    }
    if strides.is_contiguous(shape) {
        return false;
    }

    // Collect non-singleton `(stride, dim)` axes inline up to rank 8 (zero heap allocation for
    // typical tensors) while catching zero-stride broadcast axes immediately.
    let mut stack_axes = [(0usize, 0usize); 8];
    let mut stack_len = 0usize;
    let mut heap_axes: Vec<(usize, usize)> = Vec::new();
    for (&d, &s) in shape.dims().iter().zip(strides.as_slice()) {
        if d <= 1 {
            continue;
        }
        if s == 0 {
            return true;
        }
        if heap_axes.is_empty() && stack_len < stack_axes.len() {
            stack_axes[stack_len] = (s, d);
            stack_len += 1;
        } else {
            if heap_axes.is_empty() {
                heap_axes.reserve(shape.rank());
                heap_axes.extend_from_slice(&stack_axes[..stack_len]);
            }
            heap_axes.push((s, d));
        }
    }
    let axes: &mut [(usize, usize)] = if heap_axes.is_empty() {
        &mut stack_axes[..stack_len]
    } else {
        heap_axes.as_mut_slice()
    };
    axes.sort_unstable_by_key(|&(s, _)| s);

    // O(rank log rank) disjoint-interval check: handles transpose, t, permute, narrow, slice,
    // select, diagonal, view_as_real, and non-overlapping unfold with zero heap allocation.
    let mut max_offset = 0usize;
    let mut disjoint = true;
    for &(s, d) in axes.iter() {
        if s <= max_offset {
            disjoint = false;
            break;
        }
        let Some(span) = (d - 1)
            .checked_mul(s)
            .and_then(|v| max_offset.checked_add(v))
        else {
            return true;
        };
        max_offset = span;
    }
    if disjoint {
        return false;
    }

    // O(rank^2) pairwise gcd overlap check: exact for all 2-axis layouts and catches overlapping
    // unfold / 2-axis overlapping as_strided views with zero allocation even for huge Meta tensors.
    for i in 0..axes.len() {
        let (si, di) = axes[i];
        for &(sj, dj) in &axes[(i + 1)..] {
            let g = gcd_usize(si, sj);
            let a = sj / g;
            let b = si / g;
            if a < di && b < dj {
                return true;
            }
        }
    }
    if axes.len() <= 2 {
        return false;
    }

    // Bounded fallback for >= 3-axis interleaved layouts without pairwise overlap: never OOM.
    if numel > 65_536 {
        return true;
    }
    let mut seen = std::collections::HashSet::with_capacity(numel.min(4096));
    for flat in 0..numel {
        let pos = strides.offset_for_flat(shape, offset, flat);
        if !seen.insert(pos) {
            return true;
        }
    }
    false
}

/// Computes `I64` physical storage indices for every logical element of `(shape, strides, offset)`.
fn build_physical_indices(
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    device: Device,
) -> FireResult<Tensor> {
    let numel = shape.numel();
    let mut phys = Vec::with_capacity(numel);
    for flat in 0..numel {
        let p = strides.offset_for_flat(shape, offset, flat);
        let p_i64 = i64::try_from(p).map_err(|_| {
            FireError::InvalidArgument(format!("as_strided(): storage index {p} overflows i64"))
        })?;
        phys.push(p_i64);
    }
    Tensor::from_i64(&phys, &[numel], device)
}

/// Promotes any tensor to `DType::Complex128`, preserving autograd for floating-point and complex
/// inputs.
fn promote_to_complex128(t: &Tensor) -> FireResult<Tensor> {
    match t.dtype() {
        DType::Complex128 => Ok(t.clone()),
        DType::Complex64 => {
            let re = t.real()?.to_dtype(DType::F64)?;
            let im = t.imag()?.to_dtype(DType::F64)?;
            crate::ops::complex_fft::complex(&re, &im)
        }
        dt if dt.is_floating_point() => {
            let re = if dt == DType::F64 {
                t.clone()
            } else {
                t.to_dtype(DType::F64)?
            };
            let im = Tensor::zeros(re.dims(), DType::F64, re.device())?;
            crate::ops::complex_fft::complex(&re, &im)
        }
        _ => {
            let re = no_grad(|| t.to_dtype(DType::F64))?;
            let im = Tensor::zeros(re.dims(), DType::F64, re.device())?;
            crate::ops::complex_fft::complex(&re, &im)
        }
    }
}

/// Computes broadcasted `a ** b` in `Complex128` via `exp(b * ln(a))` with exact zero-base
/// handling and Wirtinger autograd matching `torch.float_power`.
fn complex_float_power(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let a_c = promote_to_complex128(a)?;
    let b_c = promote_to_complex128(b)?;
    let out_shape = Shape::broadcast(a_c.shape(), b_c.shape())?;
    if a_c.device() == Device::Meta || out_shape.numel() == 0 {
        let raw = Tensor::zeros(out_shape.dims(), DType::Complex128, a_c.device())?;
        let mut deps = Vec::new();
        if a_c.requires_grad() {
            deps.push(a_c);
        }
        if b_c.requires_grad() {
            deps.push(b_c);
        }
        if is_grad_enabled() && !deps.is_empty() {
            let node = ZeroGradBackward {
                inputs: SavedSlot::new(deps),
            };
            return Ok(raw.attach_grad_fn(Arc::new(node)));
        }
        return Ok(raw);
    }

    let r = a_c.complex_abs()?;
    let theta = a_c.angle()?;
    let b_re = b_c.real()?;
    let b_im = b_c.imag()?;

    let a_zero = no_grad(|| r.eq_scalar(0.0))?;
    let b_zero = no_grad(|| b_re.eq_scalar(0.0)?.logical_and(&b_im.eq_scalar(0.0)?))?;
    let r_safe = r.masked_fill(&a_zero, 1.0)?;
    let theta_safe = theta.masked_fill(&a_zero, 0.0)?;
    let ln_r = r_safe.log()?;

    let p_re = b_re.mul(&ln_r)?.sub(&b_im.mul(&theta_safe)?)?;
    let p_im = b_re.mul(&theta_safe)?.add(&b_im.mul(&ln_r)?)?;
    let y = crate::ops::complex_fft::polar(&p_re.exp()?, &p_im)?;

    let a_zero_b_nz = no_grad(|| a_zero.logical_and(&b_zero.logical_not()?))?;
    let zero_pos = no_grad(|| a_zero_b_nz.logical_and(&b_re.gt_scalar(0.0)?))?;
    let zero_neg_real = no_grad(|| {
        a_zero_b_nz
            .logical_and(&b_re.lt_scalar(0.0)?)?
            .logical_and(&b_im.eq_scalar(0.0)?)
    })?;
    let zero_nan = no_grad(|| {
        a_zero_b_nz
            .logical_and(&zero_pos.logical_not()?)?
            .logical_and(&zero_neg_real.logical_not()?)
    })?;

    let y_re = y
        .real()?
        .masked_fill(&zero_pos, 0.0)?
        .masked_fill(&zero_neg_real, f64::INFINITY)?
        .masked_fill(&zero_nan, f64::NAN)?;
    let y_im = y
        .imag()?
        .masked_fill(&zero_pos, 0.0)?
        .masked_fill(&zero_neg_real, 0.0)?
        .masked_fill(&zero_nan, f64::NAN)?;
    crate::ops::complex_fft::complex(&y_re, &y_im)
}

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

/// Zero-gradient backward node for empty or degenerate outputs that still participate in autograd.
struct ZeroGradBackward {
    inputs: SavedSlot<Vec<Tensor>>,
}

impl GradNode for ZeroGradBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, _grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inputs = self.inputs.get()?;
        inputs
            .iter()
            .map(|inp| {
                if inp.requires_grad() {
                    Ok(Some(Tensor::zeros_like(inp)?))
                } else {
                    Ok(None)
                }
            })
            .collect()
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

/// Shared index-scattering backward node for `median_dim`, `nanmedian_dim`, `kthvalue`, and `mode`.
///
/// Routes 100% of `grad_output` to `indices` along `dim` via native `scatter_add`
/// (zero OpenCL iGPU fallback), zeroing gradients on all-`NaN` slices for `nanmedian_dim`.
struct OrderStatDimBackward {
    state: SavedSlot<(Tensor, SavedTensor, Option<SavedTensor>)>,
    input_shape: Shape,
    dim: usize,
    keepdim: bool,
}

impl GradNode for OrderStatDimBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_idx, saved_all_nan) = self.state.get()?;
        let indices = saved_idx.check_and_get()?;
        let dev = grad_output.device();
        if dev == Device::Meta || self.input_shape.numel() == 0 || grad_output.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                dev,
            )?)]);
        }

        let effective_g = if let Some(ref mask_saved) = saved_all_nan {
            let all_nan = mask_saved.check_and_get()?;
            let zero_g = Tensor::zeros_like(grad_output)?;
            Tensor::where_cond(all_nan, &zero_g, grad_output)?
        } else {
            grad_output.clone()
        };

        let d_i = self.dim as isize;
        let g_aligned = if self.keepdim {
            effective_g
        } else {
            effective_g.unsqueeze(d_i)?
        };
        let idx_aligned = if self.keepdim {
            indices.clone()
        } else {
            no_grad(|| indices.unsqueeze(d_i))?
        };
        let zeros = Tensor::zeros(self.input_shape.dims(), grad_output.dtype(), dev)?;
        let gx = zeros.scatter_add(d_i, &idx_aligned, &g_aligned)?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical reverse-mode backward for `quantile` and `nanquantile` across all 5
/// [`QuantileInterp`] modes (`Linear`, `Lower`, `Higher`, `Midpoint`, `Nearest`) with zero
/// OpenCL iGPU CPU fallback.
struct QuantileDimBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    qs: Vec<f64>,
    dim: usize,
    keepdim: bool,
    interp: QuantileInterp,
    ignore_nan: bool,
}

impl GradNode for QuantileDimBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let dev = grad_output.device();
        let dt = grad_output.dtype();
        if dev == Device::Meta || x.numel() == 0 || grad_output.numel() == 0 || self.qs.is_empty() {
            return Ok(vec![Some(Tensor::zeros(x.dims(), dt, dev)?)]);
        }

        let d = self.dim;
        let d_i = d as isize;
        let dim_size = x.dims()[d];
        let count_dt = if dev == Device::Igpu {
            DType::F32
        } else {
            DType::F64
        };
        let mut acc = Tensor::zeros(x.dims(), dt, dev)?;

        if !self.ignore_nan {
            // Standard `quantile`: slices containing any NaN route grad to the first NaN index
            // (matching PyTorch 2.14.1); finite slices scatter exact interpolation weights to the
            // 1-indexed `kthvalue` original indices along `dim` with zero iGPU fallback.
            let x_nan_f = no_grad(|| x.isnan()?.to_dtype(count_dt))?;
            let has_nan = no_grad(|| x_nan_f.sum_dim(d_i, true)?.gt_scalar(0.0))?;
            let first_nan_idx = no_grad(|| x_nan_f.argmax_dim(d_i, true))?;

            let kth_idx = |k_1based: usize| -> FireResult<Tensor> {
                let (idx_shape, _vbuf, ibuf) =
                    x.with_view(|vx| fire_backend::run_kthvalue_dim(vx, k_1based, d, true))?;
                Ok(Tensor::from_storage_buffer(ibuf, idx_shape, DType::I64))
            };

            let n_minus_1 = (dim_size.saturating_sub(1)) as f64;
            for (qi, &qv) in self.qs.iter().enumerate() {
                let g_slice = grad_output.select(0, qi as isize)?;
                let g_q = if self.keepdim {
                    g_slice
                } else {
                    g_slice.unsqueeze(d_i)?
                };
                let zero_q = Tensor::zeros_like(&g_q)?;
                let g_valid = Tensor::where_cond(&has_nan, &zero_q, &g_q)?;
                let g_nan = Tensor::where_cond(&has_nan, &g_q, &zero_q)?;
                acc = acc.scatter_add(d_i, &first_nan_idx, &g_nan)?;

                let pos = qv * n_minus_1;
                let max_idx = dim_size.saturating_sub(1);
                let lo = (pos.floor() as usize).min(max_idx);
                let hi = (pos.ceil() as usize).min(max_idx);
                let frac = pos - (lo as f64);

                match self.interp {
                    QuantileInterp::Lower => {
                        let idx_lo = kth_idx(lo + 1)?;
                        acc = acc.scatter_add(d_i, &idx_lo, &g_valid)?;
                    }
                    QuantileInterp::Higher => {
                        let idx_hi = kth_idx(hi + 1)?;
                        acc = acc.scatter_add(d_i, &idx_hi, &g_valid)?;
                    }
                    QuantileInterp::Nearest => {
                        let near = (pos.round_ties_even() as usize).min(max_idx);
                        let idx_near = kth_idx(near + 1)?;
                        acc = acc.scatter_add(d_i, &idx_near, &g_valid)?;
                    }
                    QuantileInterp::Midpoint => {
                        if lo == hi {
                            let idx_lo = kth_idx(lo + 1)?;
                            acc = acc.scatter_add(d_i, &idx_lo, &g_valid)?;
                        } else {
                            let half = scalar_const_f64_like(0.5, &g_valid)?;
                            let g_half = g_valid.mul(&half)?;
                            let idx_lo = kth_idx(lo + 1)?;
                            let idx_hi = kth_idx(hi + 1)?;
                            acc = acc.scatter_add(d_i, &idx_lo, &g_half)?;
                            acc = acc.scatter_add(d_i, &idx_hi, &g_half)?;
                        }
                    }
                    QuantileInterp::Linear => {
                        if lo == hi || frac == 0.0 {
                            let idx_lo = kth_idx(lo + 1)?;
                            acc = acc.scatter_add(d_i, &idx_lo, &g_valid)?;
                        } else if frac == 1.0 {
                            let idx_hi = kth_idx(hi + 1)?;
                            acc = acc.scatter_add(d_i, &idx_hi, &g_valid)?;
                        } else {
                            let w_lo = scalar_const_f64_like(1.0 - frac, &g_valid)?;
                            let w_hi = scalar_const_f64_like(frac, &g_valid)?;
                            let idx_lo = kth_idx(lo + 1)?;
                            let idx_hi = kth_idx(hi + 1)?;
                            acc = acc.scatter_add(d_i, &idx_lo, &g_valid.mul(&w_lo)?)?;
                            acc = acc.scatter_add(d_i, &idx_hi, &g_valid.mul(&w_hi)?)?;
                        }
                    }
                }
            }
            return Ok(vec![Some(acc)]);
        }

        // `nanquantile`: per-slice valid counts vary independently across slices; recover exact
        // stable-sort original index masks via native `run_quantile_dim` + `cumsum` occurrence
        // rank with O(1) kernel launches per `q` and zero iGPU CPU fallback.
        let valid_count = no_grad(|| {
            x.isnan()?
                .logical_not()?
                .to_dtype(count_dt)?
                .sum_dim(d_i, true)
        })?;
        let has_valid = no_grad(|| valid_count.gt_scalar(0.0))?;
        let one_c = scalar_const_f64_like(1.0, &valid_count)?;
        let zero_c = scalar_const_f64_like(0.0, &valid_count)?;
        let n_minus_1 = no_grad(|| valid_count.sub(&one_c)?.maximum(&zero_c))?;
        let zero_x = Tensor::zeros(x.dims(), dt, dev)?;

        let rank_mask = |pick: QuantileInterp, qv: f64, rank_f: &Tensor| -> FireResult<Tensor> {
            no_grad(|| {
                let (v_shape, v_buf) = x.with_view(|vx| {
                    fire_backend::run_quantile_dim(vx, &[qv], d, true, pick, true)
                })?;
                let v_target =
                    Tensor::from_storage_buffer(v_buf, v_shape, x.dtype()).squeeze_dim(0)?;
                let eq_mask = x.eq_tensor(&v_target)?;
                let occ_rank = eq_mask.to_dtype(count_dt)?.cumsum(d_i)?;
                let lt_count = x
                    .lt_tensor(&v_target)?
                    .to_dtype(count_dt)?
                    .sum_dim(d_i, true)?;
                let target_occ = rank_f.sub(&lt_count)?.add(&one_c)?;
                eq_mask.logical_and(&occ_rank.eq_tensor(&target_occ)?)
            })
        };

        for (qi, &qv) in self.qs.iter().enumerate() {
            let g_slice = grad_output.select(0, qi as isize)?;
            let g_q = if self.keepdim {
                g_slice
            } else {
                g_slice.unsqueeze(d_i)?
            };
            let zero_q = Tensor::zeros_like(&g_q)?;
            let g_valid = Tensor::where_cond(&has_valid, &g_q, &zero_q)?;

            let q_c = scalar_const_f64_like(qv, &n_minus_1)?;
            let pos = no_grad(|| n_minus_1.mul(&q_c))?;

            match self.interp {
                QuantileInterp::Lower => {
                    let lo_f = no_grad(|| pos.floor()?.minimum(&n_minus_1))?;
                    let m_lo = rank_mask(QuantileInterp::Lower, qv, &lo_f)?;
                    let contrib = Tensor::where_cond(&m_lo, &g_valid.expand(x.dims())?, &zero_x)?;
                    acc = acc.add(&contrib)?;
                }
                QuantileInterp::Higher => {
                    let hi_f = no_grad(|| pos.ceil()?.minimum(&n_minus_1))?;
                    let m_hi = rank_mask(QuantileInterp::Higher, qv, &hi_f)?;
                    let contrib = Tensor::where_cond(&m_hi, &g_valid.expand(x.dims())?, &zero_x)?;
                    acc = acc.add(&contrib)?;
                }
                QuantileInterp::Nearest => {
                    let near_f = no_grad(|| pos.round()?.minimum(&n_minus_1))?;
                    let m_near = rank_mask(QuantileInterp::Nearest, qv, &near_f)?;
                    let contrib = Tensor::where_cond(&m_near, &g_valid.expand(x.dims())?, &zero_x)?;
                    acc = acc.add(&contrib)?;
                }
                QuantileInterp::Midpoint => {
                    let lo_f = no_grad(|| pos.floor()?.minimum(&n_minus_1))?;
                    let hi_f = no_grad(|| pos.ceil()?.minimum(&n_minus_1))?;
                    let m_lo = rank_mask(QuantileInterp::Lower, qv, &lo_f)?;
                    let m_hi = rank_mask(QuantileInterp::Higher, qv, &hi_f)?;
                    let half = scalar_const_f64_like(0.5, &g_valid)?;
                    let g_half = g_valid.mul(&half)?.expand(x.dims())?;
                    acc = acc.add(&Tensor::where_cond(&m_lo, &g_half, &zero_x)?)?;
                    acc = acc.add(&Tensor::where_cond(&m_hi, &g_half, &zero_x)?)?;
                }
                QuantileInterp::Linear => {
                    if qv == 0.0 {
                        let lo_f = no_grad(|| pos.floor()?.minimum(&n_minus_1))?;
                        let m_lo = rank_mask(QuantileInterp::Lower, qv, &lo_f)?;
                        let contrib =
                            Tensor::where_cond(&m_lo, &g_valid.expand(x.dims())?, &zero_x)?;
                        acc = acc.add(&contrib)?;
                    } else if qv == 1.0 {
                        let hi_f = no_grad(|| pos.ceil()?.minimum(&n_minus_1))?;
                        let m_hi = rank_mask(QuantileInterp::Higher, qv, &hi_f)?;
                        let contrib =
                            Tensor::where_cond(&m_hi, &g_valid.expand(x.dims())?, &zero_x)?;
                        acc = acc.add(&contrib)?;
                    } else {
                        let lo_f = no_grad(|| pos.floor()?.minimum(&n_minus_1))?;
                        let hi_f = no_grad(|| pos.ceil()?.minimum(&n_minus_1))?;
                        let frac_c = no_grad(|| pos.sub(&lo_f))?;
                        let frac_is_zero = no_grad(|| frac_c.eq_scalar(0.0))?;
                        let frac = no_grad(|| {
                            if frac_c.dtype() == dt {
                                Ok(frac_c)
                            } else {
                                frac_c.to_dtype(dt)
                            }
                        })?;
                        let one_dt = scalar_const_f64_like(1.0, &g_valid)?;
                        let g_lo = g_valid.mul(&one_dt.sub(&frac)?)?.expand(x.dims())?;
                        let g_hi_raw = g_valid.mul(&frac)?;
                        let g_hi = Tensor::where_cond(&frac_is_zero, &zero_q, &g_hi_raw)?
                            .expand(x.dims())?;
                        let m_lo = rank_mask(QuantileInterp::Lower, qv, &lo_f)?;
                        let m_hi = rank_mask(QuantileInterp::Higher, qv, &hi_f)?;
                        acc = acc.add(&Tensor::where_cond(&m_lo, &g_lo, &zero_x)?)?;
                        acc = acc.add(&Tensor::where_cond(&m_hi, &g_hi, &zero_x)?)?;
                    }
                }
            }
        }

        Ok(vec![Some(acc)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical reverse-mode backward for single-axis `nansum` and `nanmean` with zero OpenCL iGPU
/// fallback (`0` grad at `NaN` entries; `grad_out / non_nan_count` for `nanmean`).
struct NanReduceDimBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
}

impl GradNode for NanReduceDimBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let dev = grad_output.device();
        let dt = grad_output.dtype();
        if dev == Device::Meta || x.numel() == 0 || grad_output.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(x.dims(), dt, dev)?)]);
        }

        let d_i = self.dim as isize;
        let g = if self.keepdim {
            grad_output.clone()
        } else {
            grad_output.unsqueeze(d_i)?
        };
        let not_nan = no_grad(|| x.isnan()?.logical_not())?;
        let zero_x = Tensor::zeros(x.dims(), dt, dev)?;

        let gx = if !self.is_mean {
            let g_exp = g.expand(x.dims())?;
            Tensor::where_cond(&not_nan, &g_exp, &zero_x)?
        } else {
            let count_dt = if dev == Device::Igpu {
                DType::F32
            } else {
                DType::F64
            };
            let safe_count_dt = no_grad(|| -> FireResult<Tensor> {
                let count = not_nan.to_dtype(count_dt)?.sum_dim(d_i, true)?;
                let is_zero = count.eq_scalar(0.0)?;
                let one = scalar_const_f64_like(1.0, &count)?;
                let safe = Tensor::where_cond(&is_zero, &one, &count)?;
                if safe.dtype() == dt {
                    Ok(safe)
                } else {
                    safe.to_dtype(dt)
                }
            })?;
            let scaled = g.div(&safe_count_dt)?.expand(x.dims())?;
            Tensor::where_cond(&not_nan, &scaled, &zero_x)?
        };

        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical reverse-mode backward for `logaddexp` (`sigmoid(a - b)`, `sigmoid(b - a)`) and
/// `logaddexp2` (`sigmoid((a - b) * ln(2))`, `sigmoid((b - a) * ln(2))`), supporting
/// higher-order `create_graph = true` and zero iGPU fallback.
struct LogAddExpBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    is_base2: bool,
}

impl GradNode for LogAddExpBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let a_saved = saved_a.check_and_get()?;
        let b_saved = saved_b.check_and_get()?;
        let grad_mode = is_grad_enabled();
        let a_val = if grad_mode { &a_orig } else { a_saved };
        let b_val = if grad_mode { &b_orig } else { b_saved };

        let ga = if a_orig.requires_grad() {
            let mut diff = a_val.sub(b_val)?;
            if self.is_base2 {
                let ln2 = scalar_const_f64_like(LN_2, &diff)?;
                diff = diff.mul(&ln2)?;
            }
            let raw = grad_output.mul(&diff.sigmoid()?)?;
            Some(reduce_grad_to_shape(&raw, a_orig.shape())?)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let mut diff = b_val.sub(a_val)?;
            if self.is_base2 {
                let ln2 = scalar_const_f64_like(LN_2, &diff)?;
                diff = diff.mul(&ln2)?;
            }
            let raw = grad_output.mul(&diff.sigmoid()?)?;
            Some(reduce_grad_to_shape(&raw, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical reverse-mode backward for `fmax` and `fmin`: routes full gradient to the non-`NaN`
/// winner when one input is `NaN`, splits `0.5 / 0.5` on ties, and yields `0` when both are `NaN`.
struct FmaxFminBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    is_max: bool,
}

impl GradNode for FmaxFminBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let a = saved_a.check_and_get()?;
        let b = saved_b.check_and_get()?;

        let (a_nan, b_nan, eq) = no_grad(|| -> FireResult<(Tensor, Tensor, Tensor)> {
            Ok((a.isnan()?, b.isnan()?, a.eq_tensor(b)?))
        })?;
        let zero = Tensor::zeros_like(grad_output)?;
        let half = scalar_const_f64_like(0.5, grad_output)?;
        let half_g = grad_output.mul(&half)?;

        let ga = if a_orig.requires_grad() {
            let a_wins = no_grad(|| -> FireResult<Tensor> {
                let only_b_nan = b_nan.logical_and(&a_nan.logical_not()?)?;
                let strict = if self.is_max {
                    a.gt_tensor(b)?
                } else {
                    a.lt_tensor(b)?
                };
                strict.logical_or(&only_b_nan)
            })?;
            let tie_or_zero = Tensor::where_cond(&eq, &half_g, &zero)?;
            let raw_a = Tensor::where_cond(&a_wins, grad_output, &tie_or_zero)?;
            Some(reduce_grad_to_shape(&raw_a, a_orig.shape())?)
        } else {
            None
        };

        let gb = if b_orig.requires_grad() {
            let b_wins = no_grad(|| -> FireResult<Tensor> {
                let only_a_nan = a_nan.logical_and(&b_nan.logical_not()?)?;
                let strict = if self.is_max {
                    b.gt_tensor(a)?
                } else {
                    b.lt_tensor(a)?
                };
                strict.logical_or(&only_a_nan)
            })?;
            let tie_or_zero = Tensor::where_cond(&eq, &half_g, &zero)?;
            let raw_b = Tensor::where_cond(&b_wins, grad_output, &tie_or_zero)?;
            Some(reduce_grad_to_shape(&raw_b, b_orig.shape())?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Analytical reverse-mode backward for `as_strided`: scatter-adds `grad_output` across physical
/// storage slots (handling arbitrary overlapping strides and offsets accurately) and projects back
/// to the input view's geometry with zero OpenCL iGPU fallback.
struct AsStridedBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    input_strides: Strides,
    input_offset: usize,
    storage_numel: usize,
    out_shape: Shape,
    out_strides: Strides,
    out_offset: usize,
}

impl AsStridedBackward {
    fn backward_real(&self, grad_real: &Tensor) -> FireResult<Tensor> {
        let dev = grad_real.device();
        let dt = grad_real.dtype();
        let out_numel = self.out_shape.numel();
        let in_numel = self.input_shape.numel();

        let out_phys =
            build_physical_indices(&self.out_shape, &self.out_strides, self.out_offset, dev)?;
        let grad_flat = grad_real.reshape(&[out_numel])?;
        let mut grad_storage =
            Tensor::zeros(&[self.storage_numel], dt, dev)?.scatter_add(0, &out_phys, &grad_flat)?;

        if self.input_offset == 0
            && self.input_strides.is_contiguous(&self.input_shape)
            && in_numel == self.storage_numel
        {
            return grad_storage.reshape(self.input_shape.dims());
        }

        if layout_has_overlap(&self.input_shape, &self.input_strides, self.input_offset) {
            let mult = no_grad(|| -> FireResult<Tensor> {
                let in_phys = build_physical_indices(
                    &self.input_shape,
                    &self.input_strides,
                    self.input_offset,
                    dev,
                )?;
                let ones = Tensor::ones(&[in_numel], dt, dev)?;
                let raw_mult = Tensor::zeros(&[self.storage_numel], dt, dev)?
                    .scatter_add(0, &in_phys, &ones)?;
                let one_s = scalar_const_f64_like(1.0, &raw_mult)?;
                raw_mult.maximum(&one_s)
            })?;
            grad_storage = grad_storage.div(&mult)?;
        }

        grad_storage
            .as_strided(
                self.input_shape.dims(),
                self.input_strides.as_slice(),
                Some(self.input_offset),
            )?
            .contiguous()
    }
}

impl GradNode for AsStridedBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let dev = grad_output.device();
        let dt = grad_output.dtype();
        let out_numel = self.out_shape.numel();
        let in_numel = self.input_shape.numel();
        if dev == Device::Meta || out_numel == 0 || in_numel == 0 || self.storage_numel == 0 {
            return Ok(vec![Some(Tensor::zeros(self.input_shape.dims(), dt, dev)?)]);
        }
        if dt.is_complex() {
            let g_re = self.backward_real(&grad_output.real()?)?;
            let g_im = self.backward_real(&grad_output.imag()?)?;
            return Ok(vec![Some(crate::ops::complex_fft::complex(&g_re, &g_im)?)]);
        }
        Ok(vec![Some(self.backward_real(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

// ============================================================================
// Internal Implementation Helpers for Order Stats, Quantiles, and NaN Reductions
// ============================================================================

impl Tensor {
    fn median_dim_impl(
        &self,
        dim: isize,
        keepdim: bool,
        ignore_nan: bool,
    ) -> FireResult<(Self, Self)> {
        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dim)?;
            return self.unsqueeze(0)?.median_dim_impl(0, false, ignore_nan);
        }
        let d = self.shape().resolve_dim(dim)?;
        if self.dims()[d] == 0 {
            let name = if ignore_nan { "nanmedian" } else { "median" };
            return Err(FireError::InvalidArgument(format!(
                "{name}(): expected reduction dim {d} to have non-zero size for shape {}",
                self.shape()
            )));
        }
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_median_dim(vx, d, keepdim, ignore_nan))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
        let raw_val = Self::from_storage_buffer(val_buf, out_shape, self.dtype());
        let values = if is_grad_enabled()
            && self.requires_grad()
            && self.dtype().is_floating_point()
        {
            let all_nan_saved = if ignore_nan {
                let mask = no_grad(|| raw_val.isnan())?;
                Some(SavedTensor::save(&mask)?)
            } else {
                None
            };
            let node = OrderStatDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?, all_nan_saved)),
                input_shape: self.shape().clone(),
                dim: d,
                keepdim,
            };
            raw_val.attach_grad_fn(Arc::new(node))
        } else {
            raw_val
        };
        Ok((values, indices))
    }

    fn quantile_impl(
        &self,
        q: &[f64],
        is_scalar_q: bool,
        dim: Option<isize>,
        keepdim: bool,
        interp: QuantileInterp,
        ignore_nan: bool,
    ) -> FireResult<Self> {
        let op = if ignore_nan {
            "nanquantile"
        } else {
            "quantile"
        };
        validate_float_dtype(op, self)?;
        if is_scalar_q && q.len() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): is_scalar_q=true requires q.len() == 1, got {}",
                q.len()
            )));
        }
        for &qv in q {
            if !qv.is_finite() || !(0.0..=1.0).contains(&qv) {
                return Err(FireError::InvalidArgument(format!(
                    "{op}(): quantile q must be in [0.0, 1.0], got {qv}"
                )));
            }
        }

        // Flatten to 1-D when `dim` is `None` (or promote 0-D scalar to `[1]`).
        if dim.is_none() {
            if self.numel() == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}(): input tensor must be non-empty"
                )));
            }
            let flat = self.reshape(&[self.numel()])?;
            let res = flat.quantile_on_rank1_plus(q, is_scalar_q, 0, false, interp, ignore_nan)?;
            if keepdim && self.rank() > 0 {
                let mut target_dims = Vec::with_capacity(self.rank() + usize::from(!is_scalar_q));
                if !is_scalar_q {
                    target_dims.push(q.len());
                }
                target_dims.resize(target_dims.len() + self.rank(), 1);
                return res.reshape(&target_dims);
            }
            return Ok(res);
        }

        let Some(dim_raw) = dim else {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): missing reduction dimension"
            )));
        };

        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dim_raw)?;
            let x1 = self.unsqueeze(0)?;
            return x1.quantile_on_rank1_plus(q, is_scalar_q, 0, false, interp, ignore_nan);
        }

        let d = self.shape().resolve_dim(dim_raw)?;
        if self.dims()[d] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}(): input tensor must be non-empty along dim {d}"
            )));
        }
        self.quantile_on_rank1_plus(q, is_scalar_q, d, keepdim, interp, ignore_nan)
    }

    fn quantile_on_rank1_plus(
        &self,
        q: &[f64],
        is_scalar_q: bool,
        d: usize,
        keepdim: bool,
        interp: QuantileInterp,
        ignore_nan: bool,
    ) -> FireResult<Self> {
        if q.is_empty() {
            let mut out_dims = Vec::with_capacity(self.rank() + 1);
            out_dims.push(0);
            for (ax, &sz) in self.dims().iter().enumerate() {
                if ax == d {
                    if keepdim {
                        out_dims.push(1);
                    }
                } else {
                    out_dims.push(sz);
                }
            }
            let raw = Tensor::zeros(&out_dims, self.dtype(), self.device())?;
            if is_grad_enabled() && self.requires_grad() {
                let node = ZeroGradBackward {
                    inputs: SavedSlot::new(vec![self.clone()]),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }

        let (out_shape, out_buf) = self.with_view(|vx| {
            fire_backend::run_quantile_dim(vx, q, d, keepdim, interp, ignore_nan)
        })?;
        let raw_out = Self::from_storage_buffer(out_buf, out_shape, self.dtype());
        let tracked = if is_grad_enabled() && self.requires_grad() {
            let node = QuantileDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
                qs: q.to_vec(),
                dim: d,
                keepdim,
                interp,
                ignore_nan,
            };
            raw_out.attach_grad_fn(Arc::new(node))
        } else {
            raw_out
        };

        if is_scalar_q {
            tracked.squeeze_dim(0)
        } else {
            Ok(tracked)
        }
    }

    fn nan_reduce_single_dim(&self, d: usize, keepdim: bool, is_mean: bool) -> FireResult<Self> {
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_nan_reduce_dim(vx, d, keepdim, is_mean))?;
        let raw_out = Self::from_storage_buffer(out_buf, out_shape, self.dtype());
        if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
            let node = NanReduceDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(self)?)),
                dim: d,
                keepdim,
                is_mean,
            };
            Ok(raw_out.attach_grad_fn(Arc::new(node)))
        } else {
            Ok(raw_out)
        }
    }

    fn nan_reduce_impl(
        &self,
        dims: Option<&[isize]>,
        keepdim: bool,
        is_mean: bool,
    ) -> FireResult<Self> {
        let op = if is_mean { "nanmean" } else { "nansum" };
        if is_mean {
            validate_float_dtype(op, self)?;
        }

        let reduce_all = match dims {
            None => true,
            Some(ds) => ds.is_empty(),
        };

        if reduce_all {
            if self.rank() == 0 {
                return self.unsqueeze(0)?.nan_reduce_single_dim(0, false, is_mean);
            }
            let flat = self.reshape(&[self.numel()])?;
            let res = flat.nan_reduce_single_dim(0, false, is_mean)?;
            return if keepdim {
                res.reshape(&vec![1usize; self.rank()])
            } else {
                Ok(res)
            };
        }

        let ds = dims.unwrap_or(&[]);
        if self.rank() == 0 {
            if ds.len() > 1 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}(): duplicate reduction dimensions {ds:?} for 0-D tensor"
                )));
            }
            let _ = self.shape().resolve_dim_or_scalar(ds[0])?;
            return self.unsqueeze(0)?.nan_reduce_single_dim(0, false, is_mean);
        }

        let resolved = resolve_unique_dims(self.shape(), ds, op)?;
        if resolved.len() == 1 {
            return self.nan_reduce_single_dim(resolved[0], keepdim, is_mean);
        }

        // Permute all reduced axes to the tail and collapse into a single reduction axis so both
        // `nansum` and `nanmean` compute exact multi-axis non-NaN counts in one backend dispatch.
        let rank = self.rank();
        let mut is_reduced = vec![false; rank];
        for &ax in &resolved {
            is_reduced[ax] = true;
        }
        let kept_axes: Vec<usize> = (0..rank).filter(|&ax| !is_reduced[ax]).collect();
        let mut perm = Vec::with_capacity(rank);
        perm.extend_from_slice(&kept_axes);
        perm.extend_from_slice(&resolved);

        let permuted = if is_identity_perm(&perm) {
            self.clone()
        } else {
            self.permute(&perm)?
        };
        let mut reduced_prod = 1usize;
        for &ax in &resolved {
            reduced_prod = reduced_prod.checked_mul(self.dims()[ax]).ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}(): reduced axis product overflow"))
            })?;
        }
        let mut collapsed_dims = Vec::with_capacity(kept_axes.len() + 1);
        for &ax in &kept_axes {
            collapsed_dims.push(self.dims()[ax]);
        }
        collapsed_dims.push(reduced_prod);

        let collapsed = permuted.reshape(&collapsed_dims)?;
        let reduced = collapsed.nan_reduce_single_dim(kept_axes.len(), false, is_mean)?;
        if keepdim {
            let mut kd_dims = self.dims().to_vec();
            for &ax in &resolved {
                kd_dims[ax] = 1;
            }
            reduced.reshape(&kd_dims)
        } else {
            Ok(reduced)
        }
    }

    fn logaddexp_impl(&self, other: &Tensor, is_base2: bool) -> FireResult<Self> {
        let op = if is_base2 { "logaddexp2" } else { "logaddexp" };
        let (a, b, _dt) = promote_float_pair(op, self, other)?;

        let raw_out = no_grad(|| -> FireResult<Tensor> {
            let m = a.maximum(&b)?;
            let same_inf = a.eq_tensor(&b)?.logical_and(&a.isinf()?)?;
            let diff_abs = a.sub(&b)?.abs()?;
            let safe_diff_abs = diff_abs.masked_fill(&same_inf, 0.0)?;
            let neg_diff = safe_diff_abs.neg()?;
            let delta = if is_base2 {
                let log2_e = scalar_const_f64_like(LOG2_E, &m)?;
                crate::ops::special_windows::exp2(&neg_diff)?
                    .log1p()?
                    .mul(&log2_e)?
            } else {
                neg_diff.exp()?.log1p()?
            };
            let sum = m.add(&delta)?;
            Tensor::where_cond(&same_inf, &m, &sum)
        })?;

        if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
            return Ok(raw_out);
        }
        let node = LogAddExpBackward {
            state: SavedSlot::new((
                a.clone(),
                b.clone(),
                SavedTensor::save(&a)?,
                SavedTensor::save(&b)?,
            )),
            is_base2,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    fn fmax_fmin_impl(&self, other: &Tensor, is_max: bool) -> FireResult<Self> {
        let op = if is_max { "fmax" } else { "fmin" };
        validate_same_device(op, self, other)?;
        if self.dtype().is_complex() || other.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}(): complex dtypes are not supported ({}, {})",
                self.dtype(),
                other.dtype()
            )));
        }
        let out_dtype = DType::promote(self.dtype(), other.dtype());
        if !out_dtype.is_floating_point() {
            return if is_max {
                self.maximum(other)
            } else {
                self.minimum(other)
            };
        }

        let cast = |t: &Tensor| -> FireResult<Tensor> {
            if t.dtype() == out_dtype {
                Ok(t.clone())
            } else if t.dtype().is_floating_point() {
                t.to_dtype(out_dtype)
            } else {
                no_grad(|| t.to_dtype(out_dtype))
            }
        };
        let a = cast(self)?;
        let b = cast(other)?;

        let raw_out = no_grad(|| -> FireResult<Tensor> {
            let a_nan = a.isnan()?;
            let b_nan = b.isnan()?;
            let base = if is_max {
                a.maximum(&b)?
            } else {
                a.minimum(&b)?
            };
            let prefer_a = Tensor::where_cond(&b_nan, &a, &base)?;
            Tensor::where_cond(&a_nan, &b, &prefer_a)
        })?;

        if !is_grad_enabled() || !(a.requires_grad() || b.requires_grad()) {
            return Ok(raw_out);
        }
        let node = FmaxFminBackward {
            state: SavedSlot::new((
                a.clone(),
                b.clone(),
                SavedTensor::save(&a)?,
                SavedTensor::save(&b)?,
            )),
            is_max,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }
}

// ============================================================================
// Public `Tensor` Methods
// ============================================================================

impl Tensor {
    // ------------------------------------------------------------------------
    // 1. Order Statistics & NaN-Safe Reductions
    // ------------------------------------------------------------------------

    fn empty_global_median_nan(&self) -> FireResult<Self> {
        let raw = Tensor::full_with_dtype(&[], f64::NAN, self.dtype(), self.device())?;
        if is_grad_enabled() && self.requires_grad() {
            let node = ZeroGradBackward {
                inputs: SavedSlot::new(vec![self.clone()]),
            };
            Ok(raw.attach_grad_fn(Arc::new(node)))
        } else {
            Ok(raw)
        }
    }

    /// Returns the global median of all elements as a 0-D scalar tensor, matching `torch.median`.
    pub fn median(&self) -> FireResult<Self> {
        if self.numel() == 0 && self.dtype().is_floating_point() {
            return self.empty_global_median_nan();
        }
        let flat = self.reshape(&[self.numel()])?;
        let (vals, _indices) = flat.median_dim(0, false)?;
        Ok(vals)
    }

    /// Returns `(values, indices [I64])` of the lower median along `dim` (NaN-propagating),
    /// matching `torch.median(input, dim, keepdim)`.
    pub fn median_dim(&self, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        self.median_dim_impl(dim, keepdim, false)
    }

    /// Returns the global median ignoring `NaN`s as a 0-D scalar tensor, matching `torch.nanmedian`.
    pub fn nanmedian(&self) -> FireResult<Self> {
        if self.numel() == 0 && self.dtype().is_floating_point() {
            return self.empty_global_median_nan();
        }
        let flat = self.reshape(&[self.numel()])?;
        let (vals, _indices) = flat.nanmedian_dim(0, false)?;
        Ok(vals)
    }

    /// Returns `(values, indices [I64])` of the lower median along `dim` ignoring `NaN`s
    /// (all-`NaN` slices return `(NaN, 0)` with zero gradient), matching `torch.nanmedian`.
    pub fn nanmedian_dim(&self, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        self.median_dim_impl(dim, keepdim, true)
    }

    /// Returns `(values, indices [I64])` of the 1-indexed `k`-th smallest element along `dim`
    /// (`1 <= k <= dim_size`), matching `torch.kthvalue`.
    pub fn kthvalue(&self, k: usize, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dim)?;
            if k != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "kthvalue(): selected index k ({k}) out of range for 0-D scalar (expected 1)"
                )));
            }
            return self.unsqueeze(0)?.kthvalue(1, 0, false);
        }
        let d = self.shape().resolve_dim(dim)?;
        let dim_size = self.dims()[d];
        if k == 0 || k > dim_size {
            return Err(FireError::InvalidArgument(format!(
                "kthvalue(): selected index k ({k}) out of range for dim {d} of size {dim_size}"
            )));
        }
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_kthvalue_dim(vx, k, d, keepdim))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
        let raw_val = Self::from_storage_buffer(val_buf, out_shape, self.dtype());
        let values =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                let node = OrderStatDimBackward {
                    state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?, None)),
                    input_shape: self.shape().clone(),
                    dim: d,
                    keepdim,
                };
                raw_val.attach_grad_fn(Arc::new(node))
            } else {
                raw_val
            };
        Ok((values, indices))
    }

    /// Returns `(values, indices [I64])` of the most frequent element along `dim` (smallest value
    /// on frequency ties, last occurrence index), matching `torch.mode`.
    pub fn mode(&self, dim: isize, keepdim: bool) -> FireResult<(Self, Self)> {
        if self.rank() == 0 {
            let _ = self.shape().resolve_dim_or_scalar(dim)?;
            return self.unsqueeze(0)?.mode(0, false);
        }
        let d = self.shape().resolve_dim(dim)?;
        if self.dims()[d] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "mode(): expected reduction dim {d} to have non-zero size for shape {}",
                self.shape()
            )));
        }
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_mode_dim(vx, d, keepdim))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
        let raw_val = Self::from_storage_buffer(val_buf, out_shape, self.dtype());
        let values =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                let node = OrderStatDimBackward {
                    state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?, None)),
                    input_shape: self.shape().clone(),
                    dim: d,
                    keepdim,
                };
                raw_val.attach_grad_fn(Arc::new(node))
            } else {
                raw_val
            };
        Ok((values, indices))
    }

    /// Computes quantiles at `q` in `[0.0, 1.0]` along optional `dim` using interpolation `interp`,
    /// with exact analytical reverse-mode autograd matching `torch.quantile`.
    pub fn quantile(
        &self,
        q: &[f64],
        is_scalar_q: bool,
        dim: Option<isize>,
        keepdim: bool,
        interp: QuantileInterp,
    ) -> FireResult<Self> {
        self.quantile_impl(q, is_scalar_q, dim, keepdim, interp, false)
    }

    /// Computes quantiles at `q` in `[0.0, 1.0]` ignoring `NaN` values, matching
    /// `torch.nanquantile`.
    pub fn nanquantile(
        &self,
        q: &[f64],
        is_scalar_q: bool,
        dim: Option<isize>,
        keepdim: bool,
        interp: QuantileInterp,
    ) -> FireResult<Self> {
        self.quantile_impl(q, is_scalar_q, dim, keepdim, interp, true)
    }

    /// Sums elements over `dims` (`None` or empty reduces all axes) treating `NaN`s as zero,
    /// matching `torch.nansum`.
    pub fn nansum(&self, dims: Option<&[isize]>, keepdim: bool) -> FireResult<Self> {
        self.nan_reduce_impl(dims, keepdim, false)
    }

    /// Computes arithmetic mean over `dims` (`None` or empty reduces all axes) ignoring `NaN`s,
    /// matching `torch.nanmean`.
    pub fn nanmean(&self, dims: Option<&[isize]>, keepdim: bool) -> FireResult<Self> {
        self.nan_reduce_impl(dims, keepdim, true)
    }

    /// Estimates the covariance matrix of variables in `self` (0-D `[]` / 1-D `[N]` -> 0-D scalar;
    /// 2-D `[D, N]` -> `[D, D]`) with Bessel `correction` and optional non-negative `fweights` and
    /// `aweights`, matching `torch.cov`.
    pub fn cov(
        &self,
        correction: usize,
        fweights: Option<&Tensor>,
        aweights: Option<&Tensor>,
    ) -> FireResult<Self> {
        let is_1d = match self.rank() {
            0 | 1 => true,
            2 => false,
            r => {
                return Err(FireError::ShapeMismatch(format!(
                    "cov(): expected a 0-D, 1-D, or 2-D tensor, got {r}D shape {}",
                    self.shape()
                )));
            }
        };
        if self.dtype().is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "cov(): complex dtype {} is not supported",
                self.dtype()
            )));
        }

        let d_rows = if is_1d { 1 } else { self.dims()[0] };
        let n_obs = match self.rank() {
            0 => 1,
            1 => self.dims()[0],
            _ => self.dims()[1],
        };

        let mut work_dt = if self.dtype().is_floating_point() {
            self.dtype()
        } else {
            DType::F32
        };

        if let Some(fw) = fweights {
            validate_same_device("cov", self, fw)?;
            if !fw.dtype().is_integer() {
                return Err(FireError::DTypeMismatch(format!(
                    "cov(): fweights must have integer dtype, got {}",
                    fw.dtype()
                )));
            }
            if fw.rank() > 1 || fw.numel() != n_obs {
                return Err(FireError::ShapeMismatch(format!(
                    "cov(): fweights must be 1-D with length {n_obs}, got shape {}",
                    fw.shape()
                )));
            }
            if fw.device() != Device::Meta && fw.numel() > 0 {
                let has_neg = no_grad(|| -> FireResult<bool> {
                    let chk_dt = if fw.device() == Device::Igpu {
                        DType::F32
                    } else {
                        DType::F64
                    };
                    let cnt = fw
                        .to_dtype(chk_dt)?
                        .lt_scalar(0.0)?
                        .to_dtype(DType::F32)?
                        .sum_dims(&[], false)?
                        .item_f32()?;
                    Ok(cnt > 0.0)
                })?;
                if has_neg {
                    return Err(FireError::InvalidArgument(
                        "cov(): fweights cannot contain negative values".into(),
                    ));
                }
            }
        }

        if let Some(aw) = aweights {
            validate_same_device("cov", self, aw)?;
            if !aw.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "cov(): aweights must have floating-point dtype, got {}",
                    aw.dtype()
                )));
            }
            if aw.rank() > 1 || aw.numel() != n_obs {
                return Err(FireError::ShapeMismatch(format!(
                    "cov(): aweights must be 1-D with length {n_obs}, got shape {}",
                    aw.shape()
                )));
            }
            if aw.device() != Device::Meta && aw.numel() > 0 {
                let has_neg = no_grad(|| -> FireResult<bool> {
                    let cnt = aw
                        .lt_scalar(0.0)?
                        .to_dtype(DType::F32)?
                        .sum_dims(&[], false)?
                        .item_f32()?;
                    Ok(cnt > 0.0)
                })?;
                if has_neg {
                    return Err(FireError::InvalidArgument(
                        "cov(): aweights cannot contain negative values".into(),
                    ));
                }
            }
            work_dt = DType::promote(work_dt, aw.dtype());
        }

        let x_cast = if self.dtype() == work_dt {
            self.clone()
        } else if self.dtype().is_floating_point() {
            self.to_dtype(work_dt)?
        } else {
            no_grad(|| self.to_dtype(work_dt))?
        };
        if d_rows == 0 || n_obs == 0 {
            let raw = if d_rows == 0 {
                Tensor::zeros(&[0, 0], work_dt, self.device())?
            } else if is_1d {
                Tensor::full_with_dtype(&[], f64::NAN, work_dt, self.device())?
            } else {
                Tensor::full_with_dtype(&[d_rows, d_rows], f64::NAN, work_dt, self.device())?
            };
            let mut deps = Vec::new();
            if x_cast.requires_grad() {
                deps.push(x_cast);
            }
            if let Some(aw) = aweights {
                if aw.requires_grad() {
                    deps.push(aw.clone());
                }
            }
            if is_grad_enabled() && !deps.is_empty() {
                let node = ZeroGradBackward {
                    inputs: SavedSlot::new(deps),
                };
                return Ok(raw.attach_grad_fn(Arc::new(node)));
            }
            return Ok(raw);
        }

        let x2 = if self.rank() == 0 {
            x_cast.reshape(&[1, 1])?
        } else if is_1d {
            x_cast.unsqueeze(0)?
        } else {
            x_cast
        };

        let cov2d = if fweights.is_none() && aweights.is_none() {
            let avg = x2.mean_dim(1, true)?;
            let xm = x2.sub(&avg)?;
            let fact_val = ((n_obs as f64) - (correction as f64)).max(0.0);
            let fact_t = scalar_const_f64_like(fact_val, &xm)?;
            xm.matmul(&xm.transpose(0, 1)?)?.div(&fact_t)?
        } else {
            let fw_1d = match fweights {
                Some(fw) => Some(no_grad(|| fw.reshape(&[n_obs])?.to_dtype(work_dt))?),
                None => None,
            };
            let aw_1d = match aweights {
                Some(aw) => {
                    let aw_cast = if aw.dtype() == work_dt {
                        aw.clone()
                    } else {
                        aw.to_dtype(work_dt)?
                    };
                    Some(aw_cast.reshape(&[n_obs])?)
                }
                None => None,
            };
            let w = match (&fw_1d, &aw_1d) {
                (Some(f), Some(a)) => f.mul(a)?,
                (Some(f), None) => f.clone(),
                (None, Some(a)) => a.clone(),
                (None, None) => {
                    return Err(FireError::InvalidArgument(
                        "cov(): missing weight tensor".into(),
                    ));
                }
            };
            let w_row = w.unsqueeze(0)?;
            let w_sum = w.sum_dims(&[], false)?;
            let avg = x2.mul(&w_row)?.sum_dim(1, true)?.div(&w_sum)?;
            let xm = x2.sub(&avg)?;

            let fact_raw = if correction == 0 {
                w_sum
            } else if let Some(ref a) = aw_1d {
                let corr_t = scalar_const_f64_like(correction as f64, &w_sum)?;
                let wa_sum = w.mul(a)?.sum_dims(&[], false)?;
                w_sum.sub(&corr_t.mul(&wa_sum)?.div(&w_sum)?)?
            } else {
                let corr_t = scalar_const_f64_like(correction as f64, &w_sum)?;
                w_sum.sub(&corr_t)?
            };
            let zero_s = scalar_const_f64_like(0.0, &fact_raw)?;
            let fact = fact_raw.maximum(&zero_s)?;
            xm.mul(&w_row)?.matmul(&xm.transpose(0, 1)?)?.div(&fact)?
        };

        if is_1d {
            cov2d.reshape(&[])
        } else {
            Ok(cov2d)
        }
    }

    /// Estimates the Pearson product-moment correlation coefficient matrix (`torch.corrcoef`).
    ///
    /// Built differentiably on [`Self::cov`] with zero OpenCL iGPU fallback: 1-D input returns a
    /// 0-D scalar (`1.0`, or `NaN` when variance is zero), and 2-D `[D, N]` returns `[D, D]`
    /// clamped to `[-1.0, 1.0]`.
    pub fn corrcoef(&self) -> FireResult<Self> {
        let c = self.cov(1, None, None)?;
        if c.rank() == 0 {
            return c.div(&c);
        }
        if c.dims()[0] == 0 {
            return Ok(c);
        }
        let d = c.diag(0)?;
        let stddev = d.sqrt()?;
        let normed = c.div(&stddev.unsqueeze(1)?)?.div(&stddev.unsqueeze(0)?)?;
        normed.clamp(Some(-1.0), Some(1.0))
    }

    /// Computes `(variance, mean)` over `dims` (`None` or empty reduces all axes) with Bessel
    /// `correction`, matching `torch.var_mean`.
    pub fn var_mean(
        &self,
        dims: Option<&[isize]>,
        correction: usize,
        keepdim: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("var_mean", self)?;
        let ds = dims.unwrap_or(&[]);
        let var = self.var_ext(ds, correction, keepdim)?;
        let mean = self.mean_dims(ds, keepdim)?;
        Ok((var, mean))
    }

    /// Computes `(std, mean)` over `dims` (`None` or empty reduces all axes) with Bessel
    /// `correction` and finite zero-variance gradient handling, matching `torch.std_mean`.
    pub fn std_mean(
        &self,
        dims: Option<&[isize]>,
        correction: usize,
        keepdim: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("std_mean", self)?;
        let (var, mean) = self.var_mean(dims, correction, keepdim)?;
        // Guard `var == 0` so `d(sqrt(var))/d(var)` never multiplies `+Inf * 0 = NaN` on
        // constant slices (matching PyTorch 2.14.1 `std_mean` backward).
        let is_zero = no_grad(|| var.eq_scalar(0.0))?;
        let one = scalar_const_f64_like(1.0, &var)?;
        let zeros = Tensor::zeros_like(&var)?;
        let safe_var = Tensor::where_cond(&is_zero, &one, &var)?;
        let std = Tensor::where_cond(&is_zero, &zeros, &safe_var.sqrt()?)?;
        Ok((std, mean))
    }

    // ------------------------------------------------------------------------
    // 2. Elementary Math (Differentiable & Native OpenCL iGPU Zero-Fallback)
    // ------------------------------------------------------------------------

    /// Elementwise base-2 logarithm `log2(self) = ln(self) / ln(2)`, matching `torch.log2`.
    pub fn log2(&self) -> FireResult<Self> {
        validate_float_dtype("log2", self)?;
        let ln2 = scalar_const_f64_like(LN_2, self)?;
        self.log()?.div(&ln2)
    }

    /// Elementwise base-10 logarithm `log10(self) = ln(self) / ln(10)`, matching `torch.log10`.
    pub fn log10(&self) -> FireResult<Self> {
        validate_float_dtype("log10", self)?;
        let ln10 = scalar_const_f64_like(LN_10, self)?;
        self.log()?.div(&ln10)
    }

    /// Numerically stable elementwise `ln(exp(self) + exp(other))` with exact `±Inf` handling
    /// and analytical `sigmoid(a - b)` / `sigmoid(b - a)` autograd, matching `torch.logaddexp`.
    pub fn logaddexp(&self, other: &Tensor) -> FireResult<Self> {
        self.logaddexp_impl(other, false)
    }

    /// Numerically stable elementwise `log2(2^self + 2^other)` with exact `±Inf` handling and
    /// analytical autograd, matching `torch.logaddexp2`.
    pub fn logaddexp2(&self, other: &Tensor) -> FireResult<Self> {
        self.logaddexp_impl(other, true)
    }

    /// Elementwise conversion from degrees to radians `self * (pi / 180)`, matching `torch.deg2rad`.
    pub fn deg2rad(&self) -> FireResult<Self> {
        validate_float_dtype("deg2rad", self)?;
        let factor = scalar_const_f64_like(PI / 180.0, self)?;
        self.mul(&factor)
    }

    /// Elementwise conversion from radians to degrees `self * (180 / pi)`, matching `torch.rad2deg`.
    pub fn rad2deg(&self) -> FireResult<Self> {
        validate_float_dtype("rad2deg", self)?;
        let factor = scalar_const_f64_like(180.0 / PI, self)?;
        self.mul(&factor)
    }

    /// Elementwise fractional part `self - trunc(self)` with identity autograd derivative
    /// (`grad_in = grad_out`), matching `torch.frac`.
    pub fn frac(&self) -> FireResult<Self> {
        validate_float_dtype("frac", self)?;
        let truncated = no_grad(|| self.trunc())?;
        self.sub(&truncated)
    }

    /// Elementwise broadcasted maximum ignoring `NaN`s when the other operand is non-`NaN`,
    /// with exact tie-splitting and non-`NaN` autograd, matching `torch.fmax`.
    pub fn fmax(&self, other: &Tensor) -> FireResult<Self> {
        self.fmax_fmin_impl(other, true)
    }

    /// Elementwise broadcasted minimum ignoring `NaN`s when the other operand is non-`NaN`,
    /// with exact tie-splitting and non-`NaN` autograd, matching `torch.fmin`.
    pub fn fmin(&self, other: &Tensor) -> FireResult<Self> {
        self.fmax_fmin_impl(other, false)
    }

    /// Elementwise broadcasted `self ** exponent` promoted to `DType::F64` (or `DType::Complex128`
    /// when either operand is complex), matching `torch.float_power`.
    pub fn float_power(&self, exponent: &Tensor) -> FireResult<Self> {
        validate_same_device("float_power", self, exponent)?;
        if self.dtype().is_complex() || exponent.dtype().is_complex() {
            return complex_float_power(self, exponent);
        }
        let a = if self.dtype() == DType::F64 {
            self.clone()
        } else {
            self.to_dtype(DType::F64)?
        };
        let b = if exponent.dtype() == DType::F64 {
            exponent.clone()
        } else {
            exponent.to_dtype(DType::F64)?
        };
        a.pow_tensor(&b)
    }

    /// Elementwise `self ** exponent` promoted to `DType::F64` (or `DType::Complex128` for complex
    /// inputs), matching `torch.float_power`.
    pub fn float_power_scalar(&self, exponent: f64) -> FireResult<Self> {
        if self.dtype().is_complex() {
            let exp_t = Tensor::full_with_dtype(&[], exponent, DType::F64, self.device())?;
            return self.float_power(&exp_t);
        }
        let a = if self.dtype() == DType::F64 {
            self.clone()
        } else {
            self.to_dtype(DType::F64)?
        };
        a.pow_scalar(exponent)
    }

    // ------------------------------------------------------------------------
    // 3. View & Split Helpers
    // ------------------------------------------------------------------------

    /// Horizontally splits `self` into `sections` equal views (`dim = 0` for 1-D, `dim = 1` for
    /// rank >= 2; rejects 0-D), matching `torch.hsplit(input, sections)`.
    pub fn hsplit_sections(&self, sections: usize) -> FireResult<Vec<Self>> {
        if self.rank() == 0 {
            return Err(FireError::InvalidArgument(
                "hsplit(): requires a tensor with at least 1 dimension, got 0-D".into(),
            ));
        }
        let dim = if self.rank() == 1 { 0 } else { 1 };
        split_sections_exact("hsplit", self, dim, sections)
    }

    /// Horizontally splits `self` at explicit boundary `indices` (`dim = 0` for 1-D, `dim = 1` for
    /// rank >= 2; rejects 0-D), matching `torch.hsplit(input, indices)`.
    pub fn hsplit_indices(&self, indices: &[usize]) -> FireResult<Vec<Self>> {
        if self.rank() == 0 {
            return Err(FireError::InvalidArgument(
                "hsplit(): requires a tensor with at least 1 dimension, got 0-D".into(),
            ));
        }
        let dim = if self.rank() == 1 { 0 } else { 1 };
        split_at_indices(self, dim, indices)
    }

    /// Vertically splits `self` along `dim = 0` into `sections` equal views (requires rank >= 2),
    /// matching `torch.vsplit(input, sections)`.
    pub fn vsplit_sections(&self, sections: usize) -> FireResult<Vec<Self>> {
        if self.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "vsplit(): requires a tensor with at least 2 dimensions, got {}D",
                self.rank()
            )));
        }
        split_sections_exact("vsplit", self, 0, sections)
    }

    /// Vertically splits `self` along `dim = 0` at explicit boundary `indices` (requires rank >= 2),
    /// matching `torch.vsplit(input, indices)`.
    pub fn vsplit_indices(&self, indices: &[usize]) -> FireResult<Vec<Self>> {
        if self.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "vsplit(): requires a tensor with at least 2 dimensions, got {}D",
                self.rank()
            )));
        }
        split_at_indices(self, 0, indices)
    }

    /// Depth-splits `self` along `dim = 2` into `sections` equal views (requires rank >= 3),
    /// matching `torch.dsplit(input, sections)`.
    pub fn dsplit_sections(&self, sections: usize) -> FireResult<Vec<Self>> {
        if self.rank() < 3 {
            return Err(FireError::InvalidArgument(format!(
                "dsplit(): requires a tensor with at least 3 dimensions, got {}D",
                self.rank()
            )));
        }
        split_sections_exact("dsplit", self, 2, sections)
    }

    /// Depth-splits `self` along `dim = 2` at explicit boundary `indices` (requires rank >= 3),
    /// matching `torch.dsplit(input, indices)`.
    pub fn dsplit_indices(&self, indices: &[usize]) -> FireResult<Vec<Self>> {
        if self.rank() < 3 {
            return Err(FireError::InvalidArgument(format!(
                "dsplit(): requires a tensor with at least 3 dimensions, got {}D",
                self.rank()
            )));
        }
        split_at_indices(self, 2, indices)
    }

    /// Returns a zero-copy view with at least 1 dimension (`[] -> [1]`), matching `torch.atleast_1d`.
    pub fn atleast_1d(&self) -> FireResult<Self> {
        if self.rank() == 0 {
            self.unsqueeze(0)
        } else {
            Ok(self.clone())
        }
    }

    /// Returns a zero-copy view with at least 2 dimensions (`[] -> [1, 1]`, `[N] -> [1, N]`),
    /// matching `torch.atleast_2d`.
    pub fn atleast_2d(&self) -> FireResult<Self> {
        match self.rank() {
            0 => self.unsqueeze(0)?.unsqueeze(0),
            1 => self.unsqueeze(0),
            _ => Ok(self.clone()),
        }
    }

    /// Returns a zero-copy view with at least 3 dimensions (`[] -> [1, 1, 1]`, `[N] -> [1, N, 1]`,
    /// `[H, W] -> [H, W, 1]`), matching `torch.atleast_3d`.
    pub fn atleast_3d(&self) -> FireResult<Self> {
        match self.rank() {
            0 => self.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(0),
            1 => self.unsqueeze(0)?.unsqueeze(2),
            2 => self.unsqueeze(2),
            _ => Ok(self.clone()),
        }
    }

    /// Returns a 1-D zero-copy view when `self` is contiguous, or a contiguous 1-D reshaped copy
    /// otherwise, matching `torch.ravel`.
    pub fn ravel(&self) -> FireResult<Self> {
        self.reshape(&[self.numel()])
    }

    /// Constructs a zero-copy strided view sharing `self`'s backing storage with explicit `size`,
    /// `stride`, and optional `storage_offset` (defaulting to `self.storage_offset()`), with
    /// overlap-accurate reverse-mode autograd matching `torch.as_strided`.
    pub fn as_strided(
        &self,
        size: &[usize],
        stride: &[usize],
        storage_offset: Option<usize>,
    ) -> FireResult<Self> {
        if size.len() != stride.len() {
            return Err(FireError::InvalidArgument(format!(
                "as_strided(): size length ({}) must match stride length ({})",
                size.len(),
                stride.len()
            )));
        }
        let target_shape = Shape::try_new(size)?;
        let offset = storage_offset.unwrap_or_else(|| self.storage_offset());
        let storage_numel = self.storage_numel();
        let numel = target_shape.checked_numel()?;

        if numel > 0 {
            let mut max_idx = offset;
            for (&sz, &st) in size.iter().zip(stride.iter()) {
                let span = sz.saturating_sub(1).checked_mul(st).ok_or_else(|| {
                    FireError::InvalidArgument("as_strided(): stride span overflow".into())
                })?;
                max_idx = max_idx.checked_add(span).ok_or_else(|| {
                    FireError::InvalidArgument("as_strided(): storage index overflow".into())
                })?;
            }
            if max_idx >= storage_numel {
                return Err(FireError::InvalidArgument(format!(
                    "as_strided(): max accessed storage index {max_idx} exceeds storage capacity {storage_numel}"
                )));
            }
        } else if offset > storage_numel {
            return Err(FireError::InvalidArgument(format!(
                "as_strided(): storage offset {offset} exceeds storage capacity {storage_numel}"
            )));
        }

        let target_strides = Strides::new(stride);
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().supports_autograd() {
                Some(Arc::new(AsStridedBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    input_strides: self.strides().clone(),
                    input_offset: self.storage_offset(),
                    storage_numel,
                    out_shape: target_shape.clone(),
                    out_strides: target_strides.clone(),
                    out_offset: offset,
                }))
            } else {
                None
            };

        Ok(self.make_view_tensor(target_shape, target_strides, offset, grad_fn))
    }
}

// ============================================================================
// Public Free-Function Wrappers (`fire_tensor::ops::dropin_stats_math::*`)
// ============================================================================

/// Free-function wrapper for [`Tensor::median`].
pub fn median(x: &Tensor) -> FireResult<Tensor> {
    x.median()
}

/// Free-function wrapper for [`Tensor::median_dim`].
pub fn median_dim(x: &Tensor, dim: isize, keepdim: bool) -> FireResult<(Tensor, Tensor)> {
    x.median_dim(dim, keepdim)
}

/// Free-function wrapper for [`Tensor::nanmedian`].
pub fn nanmedian(x: &Tensor) -> FireResult<Tensor> {
    x.nanmedian()
}

/// Free-function wrapper for [`Tensor::nanmedian_dim`].
pub fn nanmedian_dim(x: &Tensor, dim: isize, keepdim: bool) -> FireResult<(Tensor, Tensor)> {
    x.nanmedian_dim(dim, keepdim)
}

/// Free-function wrapper for [`Tensor::kthvalue`].
pub fn kthvalue(x: &Tensor, k: usize, dim: isize, keepdim: bool) -> FireResult<(Tensor, Tensor)> {
    x.kthvalue(k, dim, keepdim)
}

/// Free-function wrapper for [`Tensor::mode`].
pub fn mode(x: &Tensor, dim: isize, keepdim: bool) -> FireResult<(Tensor, Tensor)> {
    x.mode(dim, keepdim)
}

/// Free-function wrapper for [`Tensor::quantile`].
pub fn quantile(
    x: &Tensor,
    q: &[f64],
    is_scalar_q: bool,
    dim: Option<isize>,
    keepdim: bool,
    interp: QuantileInterp,
) -> FireResult<Tensor> {
    x.quantile(q, is_scalar_q, dim, keepdim, interp)
}

/// Free-function wrapper for [`Tensor::nanquantile`].
pub fn nanquantile(
    x: &Tensor,
    q: &[f64],
    is_scalar_q: bool,
    dim: Option<isize>,
    keepdim: bool,
    interp: QuantileInterp,
) -> FireResult<Tensor> {
    x.nanquantile(q, is_scalar_q, dim, keepdim, interp)
}

/// Free-function wrapper for [`Tensor::nansum`].
pub fn nansum(x: &Tensor, dims: Option<&[isize]>, keepdim: bool) -> FireResult<Tensor> {
    x.nansum(dims, keepdim)
}

/// Free-function wrapper for [`Tensor::nanmean`].
pub fn nanmean(x: &Tensor, dims: Option<&[isize]>, keepdim: bool) -> FireResult<Tensor> {
    x.nanmean(dims, keepdim)
}

/// Free-function wrapper for [`Tensor::cov`].
pub fn cov(
    x: &Tensor,
    correction: usize,
    fweights: Option<&Tensor>,
    aweights: Option<&Tensor>,
) -> FireResult<Tensor> {
    x.cov(correction, fweights, aweights)
}

/// Free-function wrapper for [`Tensor::corrcoef`].
pub fn corrcoef(x: &Tensor) -> FireResult<Tensor> {
    x.corrcoef()
}

/// Free-function wrapper for [`Tensor::std_mean`].
pub fn std_mean(
    x: &Tensor,
    dims: Option<&[isize]>,
    correction: usize,
    keepdim: bool,
) -> FireResult<(Tensor, Tensor)> {
    x.std_mean(dims, correction, keepdim)
}

/// Free-function wrapper for [`Tensor::var_mean`].
pub fn var_mean(
    x: &Tensor,
    dims: Option<&[isize]>,
    correction: usize,
    keepdim: bool,
) -> FireResult<(Tensor, Tensor)> {
    x.var_mean(dims, correction, keepdim)
}

/// Free-function wrapper for [`Tensor::log2`].
pub fn log2(x: &Tensor) -> FireResult<Tensor> {
    x.log2()
}

/// Free-function wrapper for [`Tensor::log10`].
pub fn log10(x: &Tensor) -> FireResult<Tensor> {
    x.log10()
}

/// Free-function wrapper for [`Tensor::logaddexp`].
pub fn logaddexp(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.logaddexp(b)
}

/// Free-function wrapper for [`Tensor::logaddexp2`].
pub fn logaddexp2(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.logaddexp2(b)
}

/// Free-function wrapper for [`Tensor::deg2rad`].
pub fn deg2rad(x: &Tensor) -> FireResult<Tensor> {
    x.deg2rad()
}

/// Free-function wrapper for [`Tensor::rad2deg`].
pub fn rad2deg(x: &Tensor) -> FireResult<Tensor> {
    x.rad2deg()
}

/// Free-function wrapper for [`Tensor::frac`].
pub fn frac(x: &Tensor) -> FireResult<Tensor> {
    x.frac()
}

/// Free-function wrapper for [`Tensor::fmax`].
pub fn fmax(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.fmax(b)
}

/// Free-function wrapper for [`Tensor::fmin`].
pub fn fmin(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    a.fmin(b)
}

/// Free-function wrapper for [`Tensor::float_power`].
pub fn float_power(base: &Tensor, exponent: &Tensor) -> FireResult<Tensor> {
    base.float_power(exponent)
}

/// Free-function wrapper for [`Tensor::float_power_scalar`].
pub fn float_power_scalar(base: &Tensor, exponent: f64) -> FireResult<Tensor> {
    base.float_power_scalar(exponent)
}

/// Free-function wrapper for [`Tensor::hsplit_sections`].
pub fn hsplit_sections(x: &Tensor, sections: usize) -> FireResult<Vec<Tensor>> {
    x.hsplit_sections(sections)
}

/// Free-function wrapper for [`Tensor::hsplit_indices`].
pub fn hsplit_indices(x: &Tensor, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    x.hsplit_indices(indices)
}

/// Free-function wrapper for [`Tensor::vsplit_sections`].
pub fn vsplit_sections(x: &Tensor, sections: usize) -> FireResult<Vec<Tensor>> {
    x.vsplit_sections(sections)
}

/// Free-function wrapper for [`Tensor::vsplit_indices`].
pub fn vsplit_indices(x: &Tensor, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    x.vsplit_indices(indices)
}

/// Free-function wrapper for [`Tensor::dsplit_sections`].
pub fn dsplit_sections(x: &Tensor, sections: usize) -> FireResult<Vec<Tensor>> {
    x.dsplit_sections(sections)
}

/// Free-function wrapper for [`Tensor::dsplit_indices`].
pub fn dsplit_indices(x: &Tensor, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    x.dsplit_indices(indices)
}

/// Free-function wrapper for [`Tensor::atleast_1d`].
pub fn atleast_1d(x: &Tensor) -> FireResult<Tensor> {
    x.atleast_1d()
}

/// Free-function wrapper for [`Tensor::atleast_2d`].
pub fn atleast_2d(x: &Tensor) -> FireResult<Tensor> {
    x.atleast_2d()
}

/// Free-function wrapper for [`Tensor::atleast_3d`].
pub fn atleast_3d(x: &Tensor) -> FireResult<Tensor> {
    x.atleast_3d()
}

/// Free-function wrapper for [`Tensor::ravel`].
pub fn ravel(x: &Tensor) -> FireResult<Tensor> {
    x.ravel()
}

/// Free-function wrapper for [`Tensor::as_strided`].
pub fn as_strided(
    x: &Tensor,
    size: &[usize],
    stride: &[usize],
    storage_offset: Option<usize>,
) -> FireResult<Tensor> {
    x.as_strided(size, stride, storage_offset)
}

// ============================================================================
// Unit Tests (CPU, F64 Gradcheck, Edge Cases, Meta & OpenCL iGPU Zero-Fallback)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{gradcheck, GradcheckConfig};

    fn test_devices() -> Vec<Device> {
        let mut devs = vec![Device::Cpu];
        if fire_backend::igpu_is_available() {
            devs.push(Device::Igpu);
        }
        devs
    }

    fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{ctx}[{i}]: expected NaN, got {a}");
            } else if e.is_infinite() {
                assert_eq!(a, e, "{ctx}[{i}]: expected {e}, got {a}");
            } else {
                assert!(
                    (a - e).abs() <= tol,
                    "{ctx}[{i}]: expected {e}, got {a} (diff={}, tol={tol})",
                    (a - e).abs()
                );
            }
        }
    }

    #[test]
    fn test_median_nanmedian_kthvalue_mode_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            let x = Tensor::from_f32(&[3.0, 1.0, 4.0, 2.0, 5.0, 2.0], &[2, 3], dev)?
                .with_requires_grad(true);
            let m_glob = x.median()?;
            assert_eq!(m_glob.dims(), &[] as &[usize]);
            assert_close_f64(&m_glob.to_f64_vec()?, &[2.0], 1e-6, "median global");

            let (mv, mi) = x.median_dim(1, false)?;
            assert_eq!(mi.dtype(), DType::I64);
            assert_close_f64(&mv.to_f64_vec()?, &[3.0, 2.0], 1e-6, "median_dim vals");
            mv.sum_dims(&[], false)?.backward()?;
            assert!(x.grad().is_some());

            // nanmedian all-NaN row -> (NaN, 0) with zero grad
            let xn = Tensor::from_f32(
                &[1.0, f32::NAN, 5.0, f32::NAN, f32::NAN, f32::NAN],
                &[2, 3],
                dev,
            )?
            .with_requires_grad(true);
            let (nmv, nmi) = xn.nanmedian_dim(1, false)?;
            assert_close_f64(&nmv.to_f64_vec()?, &[1.0, f64::NAN], 1e-6, "nanmedian vals");
            assert_eq!(nmi.to_i64_vec()?, vec![0, 0]);
            nmv.sum_dims(&[], false)?.backward()?;
            let g_nm = xn.grad().expect("nanmedian grad").to_f64_vec()?;
            assert_close_f64(
                &g_nm,
                &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                1e-6,
                "nanmedian grad",
            );

            // kthvalue validation & backward
            let xk = Tensor::from_f32(&[5.0, 1.0, 3.0, 9.0, 2.0, 7.0], &[2, 3], dev)?
                .with_requires_grad(true);
            assert!(matches!(
                xk.kthvalue(0, 1, false),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                xk.kthvalue(4, 1, false),
                Err(FireError::InvalidArgument(_))
            ));
            let (kv, ki) = xk.kthvalue(2, 1, true)?;
            assert_eq!(kv.dims(), &[2, 1]);
            assert_eq!(ki.dtype(), DType::I64);
            assert_close_f64(&kv.to_f64_vec()?, &[3.0, 7.0], 1e-6, "kthvalue vals");
            assert_eq!(ki.to_i64_vec()?, vec![2, 2]);
            kv.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &xk.grad().expect("kthvalue grad").to_f64_vec()?,
                &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                1e-6,
                "kthvalue grad",
            );

            // mode (smallest value on tie, last occurrence index)
            let xm = Tensor::from_f32(&[2.0, 1.0, 2.0, 1.0, 3.0, 3.0], &[2, 3], dev)?
                .with_requires_grad(true);
            let (modv, modi) = xm.mode(1, false)?;
            assert_eq!(modi.dtype(), DType::I64);
            assert_close_f64(&modv.to_f64_vec()?, &[2.0, 3.0], 1e-6, "mode vals");
            assert_eq!(modi.to_i64_vec()?, vec![2, 2]);
            modv.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &xm.grad().expect("mode grad").to_f64_vec()?,
                &[0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
                1e-6,
                "mode grad",
            );

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "order stats fwd+bwd on iGPU must have zero CPU fallback"
                );
            }
        }

        // Strict F64 gradcheck away from ties
        let x64 = Tensor::from_f64(&[1.2, 4.7, 2.5, 0.8, 3.9, 5.1], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|ins| ins[0].median(), &[&x64], GradcheckConfig::default())?;
        gradcheck(
            |ins| Ok(ins[0].median_dim(1, false)?.0),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| Ok(ins[0].kthvalue(2, 1, false)?.0),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_quantile_nanquantile_all_modes_and_gradcheck() -> FireResult<()> {
        let modes = [
            QuantileInterp::Linear,
            QuantileInterp::Lower,
            QuantileInterp::Higher,
            QuantileInterp::Midpoint,
            QuantileInterp::Nearest,
        ];
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;
            let x = Tensor::from_f32(&[4.0, 1.0, 3.0, 2.0, 10.0, 20.0, 30.0, 40.0], &[2, 4], dev)?;
            assert!(matches!(
                x.quantile(&[-0.1], true, Some(1), false, QuantileInterp::Linear),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                x.quantile(&[1.1], true, Some(1), false, QuantileInterp::Linear),
                Err(FireError::InvalidArgument(_))
            ));

            for interp in modes {
                let xg = x.clone_tensor()?.with_requires_grad(true);
                let q_multi = xg.quantile(&[0.25, 0.5], false, Some(1), false, interp)?;
                assert_eq!(q_multi.dims(), &[2, 2]);
                q_multi.sum_dims(&[], false)?.backward()?;
                assert!(xg.grad().is_some());

                let xn = Tensor::from_f32(&[4.0, f32::NAN, 1.0, 3.0], &[4], dev)?
                    .with_requires_grad(true);
                let nq = xn.nanquantile(&[0.25], true, None, false, interp)?;
                assert_eq!(nq.dims(), &[] as &[usize]);
                nq.backward()?;
                let g = xn.grad().expect("nanquantile grad").to_f64_vec()?;
                assert_eq!(g[1], 0.0, "NaN entry must receive zero grad");
            }

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "quantile/nanquantile fwd+bwd on iGPU must have zero CPU fallback"
                );
            }
        }

        // Strict F64 gradcheck for all 5 modes on both quantile & nanquantile
        let x64 = Tensor::from_f64(
            &[4.2, 1.1, 3.5, 2.3, 9.4, 6.2, 8.7, 5.1],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        for interp in modes {
            gradcheck(
                |ins| ins[0].quantile(&[0.25, 0.7], false, Some(1), false, interp),
                &[&x64],
                GradcheckConfig::default(),
            )?;
            gradcheck(
                |ins| ins[0].nanquantile(&[0.3], true, Some(1), true, interp),
                &[&x64],
                GradcheckConfig::default(),
            )?;
        }
        Ok(())
    }

    #[test]
    fn test_nansum_nanmean_cov_corrcoef_std_var_mean_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            let xn = Tensor::from_f32(&[1.0, f32::NAN, 3.0, 2.0, 4.0, f32::NAN], &[2, 3], dev)?
                .with_requires_grad(true);
            let ns = xn.nansum(Some(&[1]), false)?;
            assert_close_f64(&ns.to_f64_vec()?, &[4.0, 6.0], 1e-5, "nansum");
            let nm = xn.nanmean(None, false)?;
            assert_close_f64(&nm.to_f64_vec()?, &[2.5], 1e-5, "nanmean global");
            nm.backward()?;
            assert_close_f64(
                &xn.grad().expect("nanmean grad").to_f64_vec()?,
                &[0.25, 0.0, 0.25, 0.25, 0.25, 0.0],
                1e-5,
                "nanmean grad",
            );

            // cov & corrcoef
            let xc = Tensor::from_f32(&[0.0, 2.0, 1.0, 1.0, 2.0, 0.0], &[3, 2], dev)?
                .with_requires_grad(true);
            let fw = Tensor::from_i32(&[1, 3], &[2], dev)?;
            let aw = Tensor::from_f32(&[0.5, 1.5], &[2], dev)?;
            let c_fa = xc.cov(1, Some(&fw), Some(&aw))?;
            assert_close_f64(
                &c_fa.to_f64_vec()?,
                &[0.5, 0.0, -0.5, 0.0, 0.0, 0.0, -0.5, 0.0, 0.5],
                1e-5,
                "cov weighted",
            );

            let x1 = Tensor::from_f32(&[1.0, 2.0, 4.0], &[3], dev)?.with_requires_grad(true);
            let r1 = x1.corrcoef()?;
            assert_eq!(r1.dims(), &[] as &[usize]);
            assert_close_f64(&r1.to_f64_vec()?, &[1.0], 1e-5, "corrcoef 1d");
            r1.backward()?;
            assert_close_f64(
                &x1.grad().expect("r1 grad").to_f64_vec()?,
                &[0.0, 0.0, 0.0],
                1e-5,
                "r1 grad",
            );

            // std_mean & var_mean including zero-variance slice
            let xs = Tensor::from_f32(&[1.0, 2.0, 4.0, 3.0, 3.0, 3.0], &[2, 3], dev)?
                .with_requires_grad(true);
            let (st, mn) = xs.std_mean(Some(&[1]), 1, false)?;
            assert_close_f64(&st.to_f64_vec()?, &[1.527_525_2, 0.0], 1e-4, "std_mean std");
            assert_close_f64(
                &mn.to_f64_vec()?,
                &[2.333_333_3, 3.0],
                1e-4,
                "std_mean mean",
            );
            st.sum_dims(&[], false)?
                .add(&mn.sum_dims(&[], false)?)?
                .backward()?;
            let g_xs = xs.grad().expect("std_mean grad").to_f64_vec()?;
            assert!(
                g_xs.iter().all(|v| v.is_finite()),
                "zero-var std_mean grad must be finite"
            );

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "nansum/nanmean/cov/corrcoef/std_mean on iGPU must have zero CPU fallback"
                );
            }
        }

        // Strict F64 gradcheck
        let x2 = Tensor::from_f64(&[1.0, 2.5, 4.2, 2.1, 3.3, 7.8], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let aw64 = Tensor::from_f64(&[0.5, 1.2, 2.0], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| ins[0].cov(1, None, Some(&ins[1])),
            &[&x2, &aw64],
            GradcheckConfig::default(),
        )?;
        gradcheck(|ins| ins[0].corrcoef(), &[&x2], GradcheckConfig::default())?;
        gradcheck(
            |ins| Ok(ins[0].std_mean(Some(&[1]), 1, false)?.0),
            &[&x2],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| Ok(ins[0].var_mean(Some(&[1]), 1, false)?.0),
            &[&x2],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_elementary_math_and_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            let xp = Tensor::from_f32(&[1.0, 2.0, 8.0, 100.0], &[4], dev)?;
            assert_close_f64(
                &xp.log2()?.to_f64_vec()?,
                &[0.0, 1.0, 3.0, 100.0_f64.log2()],
                1e-5,
                "log2",
            );
            assert_close_f64(
                &xp.log10()?.to_f64_vec()?,
                &[0.0, 2.0_f64.log10(), 8.0_f64.log10(), 2.0],
                1e-5,
                "log10",
            );

            // logaddexp & logaddexp2 inf edge cases
            let la = Tensor::from_f32(
                &[f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY, 2.0],
                &[4],
                dev,
            )?
            .with_requires_grad(true);
            let lb = Tensor::from_f32(&[f32::NEG_INFINITY, f32::INFINITY, 3.0, 2.0], &[4], dev)?
                .with_requires_grad(true);
            let out_e = la.logaddexp(&lb)?;
            assert_close_f64(
                &out_e.to_f64_vec()?,
                &[f64::NEG_INFINITY, f64::INFINITY, 3.0, 2.0 + LN_2],
                1e-5,
                "logaddexp infs",
            );
            let out_2 = la.logaddexp2(&lb)?;
            assert_close_f64(
                &out_2.to_f64_vec()?,
                &[f64::NEG_INFINITY, f64::INFINITY, 3.0, 3.0],
                1e-5,
                "logaddexp2 infs",
            );

            // deg2rad / rad2deg / frac
            let deg = Tensor::from_f32(&[0.0, 90.0, 180.0], &[3], dev)?;
            let rad = deg.deg2rad()?;
            assert_close_f64(&rad.to_f64_vec()?, &[0.0, PI / 2.0, PI], 1e-5, "deg2rad");
            assert_close_f64(
                &rad.rad2deg()?.to_f64_vec()?,
                &[0.0, 90.0, 180.0],
                1e-4,
                "rad2deg",
            );

            let xf = Tensor::from_f32(&[1.5, -2.25, 0.0], &[3], dev)?.with_requires_grad(true);
            let yf = xf.frac()?;
            assert_close_f64(&yf.to_f64_vec()?, &[0.5, -0.25, 0.0], 1e-6, "frac");
            yf.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &xf.grad().expect("frac grad").to_f64_vec()?,
                &[1.0, 1.0, 1.0],
                1e-6,
                "frac grad",
            );

            // fmax / fmin NaN & tie backward
            let fa =
                Tensor::from_f32(&[f32::NAN, 2.0, 3.0, 4.0], &[4], dev)?.with_requires_grad(true);
            let fb =
                Tensor::from_f32(&[5.0, f32::NAN, 3.0, 1.0], &[4], dev)?.with_requires_grad(true);
            let fmx = fa.fmax(&fb)?;
            assert_close_f64(&fmx.to_f64_vec()?, &[5.0, 2.0, 3.0, 4.0], 1e-6, "fmax");
            fmx.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &fa.grad().expect("fmax ga").to_f64_vec()?,
                &[0.0, 1.0, 0.5, 1.0],
                1e-6,
                "fmax ga",
            );
            assert_close_f64(
                &fb.grad().expect("fmax gb").to_f64_vec()?,
                &[1.0, 0.0, 0.5, 0.0],
                1e-6,
                "fmax gb",
            );

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "elementary math ops on iGPU must have zero CPU fallback"
                );
            }
        }

        // float_power F64 promotion + gradcheck
        let a32 = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let b32 = Tensor::from_f32(&[3.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let fp = a32.float_power(&b32)?;
        assert_eq!(fp.dtype(), DType::F64);
        assert_close_f64(&fp.to_f64_vec()?, &[8.0, 9.0], 1e-12, "float_power");
        fp.sum_dims(&[], false)?.backward()?;
        assert_eq!(a32.grad().expect("fp ga").dtype(), DType::F32);
        assert_close_f64(
            &a32.grad().expect("fp ga").to_f64_vec()?,
            &[12.0, 6.0],
            1e-5,
            "fp ga",
        );

        let a64 = Tensor::from_f64(&[1.5, 2.3, 3.7], &[3], Device::Cpu)?.with_requires_grad(true);
        let b64 = Tensor::from_f64(&[0.7, 2.9, 1.2], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| ins[0].log2(), &[&a64], GradcheckConfig::default())?;
        gradcheck(|ins| ins[0].log10(), &[&a64], GradcheckConfig::default())?;
        gradcheck(
            |ins| ins[0].logaddexp(&ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| ins[0].logaddexp2(&ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(|ins| ins[0].deg2rad(), &[&a64], GradcheckConfig::default())?;
        gradcheck(|ins| ins[0].rad2deg(), &[&a64], GradcheckConfig::default())?;
        gradcheck(|ins| ins[0].frac(), &[&a64], GradcheckConfig::default())?;
        gradcheck(
            |ins| ins[0].fmax(&ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| ins[0].fmin(&ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| ins[0].float_power(&ins[1]),
            &[&a64, &b64],
            GradcheckConfig::default(),
        )?;
        gradcheck(
            |ins| ins[0].float_power_scalar(2.5),
            &[&a64],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_view_split_helpers_and_as_strided_gradcheck() -> FireResult<()> {
        for dev in test_devices() {
            let fb0 = fire_backend::execution_stats().cpu_fallback_ops;

            // hsplit / vsplit / dsplit
            let t0 = Tensor::from_f32(&[1.0], &[], dev)?;
            assert!(matches!(
                t0.hsplit_sections(1),
                Err(FireError::InvalidArgument(_))
            ));
            let t1 = Tensor::arange(0.0, 6.0, 1.0, DType::F32, dev)?;
            assert_eq!(t1.hsplit_sections(3)?.len(), 3);
            assert_eq!(
                t1.hsplit_indices(&[2, 5])?
                    .iter()
                    .map(|t| t.dims()[0])
                    .collect::<Vec<_>>(),
                vec![2, 3, 1]
            );
            assert!(matches!(
                t1.vsplit_sections(2),
                Err(FireError::InvalidArgument(_))
            ));

            let t2 = Tensor::arange(0.0, 12.0, 1.0, DType::F32, dev)?.reshape(&[3, 4])?;
            assert_eq!(t2.hsplit_sections(2)?.len(), 2);
            assert!(matches!(
                t2.hsplit_sections(3),
                Err(FireError::InvalidArgument(_))
            ));
            assert_eq!(t2.vsplit_sections(3)?.len(), 3);
            assert!(matches!(
                t2.dsplit_sections(2),
                Err(FireError::InvalidArgument(_))
            ));

            let t3 = Tensor::arange(0.0, 24.0, 1.0, DType::F32, dev)?.reshape(&[2, 3, 4])?;
            assert_eq!(t3.dsplit_sections(2)?.len(), 2);

            // atleast_1d / 2d / 3d & ravel
            assert_eq!(t0.atleast_1d()?.dims(), &[1]);
            assert_eq!(t0.atleast_2d()?.dims(), &[1, 1]);
            assert_eq!(t1.atleast_2d()?.dims(), &[1, 6]);
            assert_eq!(t0.atleast_3d()?.dims(), &[1, 1, 1]);
            assert_eq!(t1.atleast_3d()?.dims(), &[1, 6, 1]);
            assert_eq!(t2.atleast_3d()?.dims(), &[3, 4, 1]);
            let rv = t2.ravel()?;
            assert_eq!(rv.dims(), &[12]);
            assert_eq!(rv.storage_id(), t2.storage_id());

            // as_strided bounds validation + overlapping backward
            let xs = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], dev)?.with_requires_grad(true);
            assert!(matches!(
                xs.as_strided(&[2, 2], &[1], None),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                xs.as_strided(&[3, 2], &[2, 1], Some(0)),
                Err(FireError::InvalidArgument(_))
            ));
            let ys = xs.as_strided(&[3, 2], &[1, 1], Some(0))?;
            assert_eq!(ys.storage_id(), xs.storage_id());
            let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], dev)?;
            ys.mul(&w)?.sum_dims(&[], false)?.backward()?;
            assert_close_f64(
                &xs.grad().expect("as_strided grad").to_f64_vec()?,
                &[1.0, 5.0, 9.0, 6.0],
                1e-5,
                "as_strided grad",
            );

            if dev == Device::Igpu {
                assert_eq!(
                    fire_backend::execution_stats().cpu_fallback_ops,
                    fb0,
                    "view/split/as_strided on iGPU must have zero CPU fallback"
                );
            }
        }

        // Strict F64 gradcheck for overlapping as_strided
        let x64 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(
            |ins| ins[0].as_strided(&[3, 3], &[1, 1], Some(0)),
            &[&x64],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn test_wave11_remediation_empty_median_scalar_cov_complex_as_strided_and_float_power(
    ) -> FireResult<()> {
        // M2: global median() / nanmedian() on empty floating-point tensors -> 0-D NaN + ZeroGrad
        for shape in [&[0usize][..], &[2usize, 0][..]] {
            let empty = Tensor::zeros(shape, DType::F64, Device::Cpu)?.with_requires_grad(true);
            let m = empty.median()?;
            assert_eq!(m.dims(), &[] as &[usize]);
            assert_eq!(m.dtype(), DType::F64);
            assert!(m.to_f64_vec()?[0].is_nan());
            assert!(m.requires_grad());
            m.backward()?;
            let g_m = empty.grad().expect("empty median grad");
            assert_eq!(g_m.dims(), shape);

            let empty2 = Tensor::zeros(shape, DType::F32, Device::Cpu)?.with_requires_grad(true);
            let nm = empty2.nanmedian()?;
            assert_eq!(nm.dims(), &[] as &[usize]);
            assert_eq!(nm.dtype(), DType::F32);
            assert!(nm.to_f64_vec()?[0].is_nan());
            assert!(nm.requires_grad());
            nm.backward()?;
            assert_eq!(empty2.grad().expect("empty nanmedian grad").dims(), shape);
        }
        // median_dim / nanmedian_dim over 0-length axis still errors
        let empty1d = Tensor::zeros(&[0], DType::F64, Device::Cpu)?;
        assert!(matches!(
            empty1d.median_dim(0, false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            empty1d.nanmedian_dim(0, false),
            Err(FireError::InvalidArgument(_))
        ));

        // M3: cov() and corrcoef() accept 0-D scalar inputs
        let s = Tensor::from_f64(&[5.0], &[], Device::Cpu)?.with_requires_grad(true);
        let c1 = s.cov(1, None, None)?;
        assert_eq!(c1.dims(), &[] as &[usize]);
        assert!(c1.to_f64_vec()?[0].is_nan());
        let c0 = s.cov(0, None, None)?;
        assert_eq!(c0.dims(), &[] as &[usize]);
        assert_close_f64(&c0.to_f64_vec()?, &[0.0], 1e-12, "cov(5.0, corr=0)");
        let fw = Tensor::from_i64(&[2], &[], Device::Cpu)?;
        let c_fw = s.cov(1, Some(&fw), None)?;
        assert_close_f64(&c_fw.to_f64_vec()?, &[0.0], 1e-12, "cov(5.0, fw=2)");
        let r0 = s.corrcoef()?;
        assert_eq!(r0.dims(), &[] as &[usize]);
        assert!(r0.to_f64_vec()?[0].is_nan());

        // Minor #4: empty cov() preserves zero-grad dependency
        for shape in [&[0usize, 3][..], &[2usize, 0][..], &[0usize][..]] {
            let ec = Tensor::zeros(shape, DType::F64, Device::Cpu)?.with_requires_grad(true);
            let out = ec.cov(1, None, None)?;
            assert!(out.requires_grad());
            out.sum_dims(&[], false)?.backward()?;
            let g = ec.grad().expect("empty cov grad");
            assert_eq!(g.dims(), shape);
            assert!(g.to_f64_vec()?.iter().all(|&v| v == 0.0));
        }

        // Minor #3: complex as_strided autograd (including overlapping view)
        let cz = Tensor::from_c128(
            &[(1.0, 2.0), (3.0, -1.0), (0.5, 4.0), (-2.0, 1.5)],
            &[4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let cy = cz.as_strided(&[3, 2], &[1, 1], Some(0))?;
        assert!(cy.requires_grad());
        let cw = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
        let loss = cy
            .real()?
            .mul(&cw)?
            .add(&cy.imag()?.mul(&cw)?)?
            .sum_dims(&[], false)?;
        loss.backward()?;
        let gcz = cz.grad().expect("complex as_strided grad").to_c128_vec()?;
        let expected_w = [1.0, 5.0, 9.0, 6.0];
        for (i, &(re, im)) in gcz.iter().enumerate() {
            assert!((re - expected_w[i]).abs() < 1e-12 && (im - expected_w[i]).abs() < 1e-12);
        }

        // Minor #5: complex float_power & float_power_scalar promote to Complex128 with autograd
        let a_c64 = Tensor::from_c64(&[(1.5, 0.7), (-1.2, 0.9)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let b_f32 = Tensor::from_f32(&[2.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let fp_t = a_c64.float_power(&b_f32)?;
        assert_eq!(fp_t.dtype(), DType::Complex128);
        let fp_s = a_c64.float_power_scalar(2.5)?;
        assert_eq!(fp_s.dtype(), DType::Complex128);
        let vals_t = fp_t.to_c128_vec()?;
        let vals_s = fp_s.to_c128_vec()?;
        for i in 0..2 {
            assert!((vals_t[i].0 - vals_s[i].0).abs() < 1e-12);
            assert!((vals_t[i].1 - vals_s[i].1).abs() < 1e-12);
        }
        // PyTorch 2.14.1 reference for complex64([1.5+0.7j, -1.2+0.9j]) ** f32(2.5) -> complex128
        assert!(
            (vals_s[0].0 - 1.625_467_549_317_439).abs() < 1e-11
                && (vals_s[0].1 - 3.128_121_531_092_823).abs() < 1e-11
        );
        assert!(
            (vals_s[1].0 - 2.753_691_276_885_845).abs() < 1e-11
                && (vals_s[1].1 + 0.104_570_335_659_144).abs() < 1e-11
        );

        let a_c128 = Tensor::from_c128(&[(1.5, 0.7), (-1.2, 0.9)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let b_c128 = Tensor::from_c128(&[(0.8, -0.4), (2.0, 0.3)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let y_c = a_c128.float_power(&b_c128)?;
        let two = Tensor::full_with_dtype(&[], 2.0, DType::F64, Device::Cpu)?;
        y_c.real()?
            .add(&y_c.imag()?.mul(&two)?)?
            .sum_dims(&[], false)?
            .backward()?;
        let ga = a_c128.grad().expect("fp complex ga").to_c128_vec()?;
        let gb = b_c128.grad().expect("fp complex gb").to_c128_vec()?;
        assert!(
            (ga[0].0 + 0.613_506_382_638_536).abs() < 1e-10
                && (ga[0].1 - 2.064_053_616_209_707).abs() < 1e-10
        );
        assert!(
            (gb[0].0 - 2.577_595_753_029_173).abs() < 1e-10
                && (gb[0].1 - 0.645_890_155_316_425).abs() < 1e-10
        );

        // Zero-base complex float_power edge cases: 0^0 = 1+0i, 0^2 = 0+0i with finite zero grads
        let z0 = Tensor::from_c128(&[(0.0, 0.0), (0.0, 0.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let w0 = Tensor::from_c128(&[(0.0, 0.0), (2.0, 0.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let y0 = z0.float_power(&w0)?;
        let y0v = y0.to_c128_vec()?;
        assert_eq!(y0v, vec![(1.0, 0.0), (0.0, 0.0)]);
        y0.real()?.sum_dims(&[], false)?.backward()?;
        assert_eq!(
            z0.grad().expect("z0 grad").to_c128_vec()?,
            vec![(0.0, 0.0); 2]
        );
        assert_eq!(
            w0.grad().expect("w0 grad").to_c128_vec()?,
            vec![(0.0, 0.0); 2]
        );
        Ok(())
    }

    #[test]
    fn test_layout_has_overlap_huge_meta_and_interleaved_edge_cases() -> FireResult<()> {
        // 1. 1024x1024x1024 transposed Meta tensor: O(rank log rank) disjoint-interval check,
        //    no OOM, and erfinv_() succeeds instantaneously.
        let m = Tensor::zeros(&[1024, 1024, 1024], DType::F32, Device::Meta)?;
        let mt = m.transpose(0, 2)?;
        assert!(!mt.has_internal_overlap());
        let v0 = mt.storage_version();
        mt.erfinv_()?;
        assert_eq!(mt.storage_version(), v0 + 1);

        // 2. 1_000_000_000 overlapping Meta unfold(0, 3, 1): O(rank^2) pairwise gcd check,
        //    no OOM, and copy_() rejects without bumping version.
        let m1d = Tensor::zeros(&[1_000_000_000], DType::F32, Device::Meta)?;
        let u = m1d.unfold(0, 3, 1)?;
        assert!(u.has_internal_overlap());
        let u_v0 = u.storage_version();
        assert!(matches!(u.copy_(&u), Err(FireError::InvalidArgument(_))));
        assert_eq!(u.storage_version(), u_v0);

        // Non-overlapping gapped huge Meta unfold(0, 3, 4) passes disjoint-interval check.
        let u_disjoint = m1d.unfold(0, 3, 4)?;
        assert!(!u_disjoint.has_internal_overlap());

        // 3. Pairwise gcd exactness for 2-axis interleaved layouts (even with numel > 65_536).
        assert!(!layout_has_overlap(
            &Shape::new(&[3, 2]),
            &Strides::new(&[2, 3]),
            0
        ));
        assert!(!layout_has_overlap(
            &Shape::new(&[100_000, 2]),
            &Strides::new(&[2, 3]),
            0
        ));
        assert!(layout_has_overlap(
            &Shape::new(&[4, 3]),
            &Strides::new(&[2, 3]),
            0
        ));

        // 4. >= 3-axis interleaved layouts without pairwise overlap: exact via bounded fallback.
        assert!(layout_has_overlap(
            &Shape::new(&[3, 2, 2]),
            &Strides::new(&[2, 3, 5]),
            0
        ));
        assert!(!layout_has_overlap(
            &Shape::new(&[3, 2, 2]),
            &Strides::new(&[2, 3, 8]),
            0
        ));

        // 5. Rank > 8 transposed layout spills from inline stack buffer to heap cleanly.
        let hi_rank = Tensor::zeros(&[2; 10], DType::F32, Device::Meta)?.transpose(0, 9)?;
        assert!(!hi_rank.has_internal_overlap());
        Ok(())
    }
}
