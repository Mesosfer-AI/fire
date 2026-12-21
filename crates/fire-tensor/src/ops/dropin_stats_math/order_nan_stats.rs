//! Order statistics and `NaN`-safe reductions (`median`, `nanmedian`, `kthvalue`, `mode`,
//! `quantile`, `nanquantile`, `nansum`, `nanmean`).

use std::sync::Arc;

use fire_backend::QuantileInterp;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::{scalar_const_f64_like, validate_float_dtype};
use crate::tensor::Tensor;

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

/// Zero-gradient backward node for empty or degenerate outputs that still participate in autograd.
pub(super) struct ZeroGradBackward {
    pub(super) inputs: SavedSlot<Vec<Tensor>>,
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
}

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
