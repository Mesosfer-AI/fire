use std::sync::{Arc, Weak};

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::{scalar_const_like, validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

fn recast_linear_bwd_enabled() -> bool {
    std::env::var_os("FIRE_CUDA_RECAST_LINEAR_BWD").as_deref() == Some(std::ffi::OsStr::new("1"))
}

type LinearFp32GradSavedState = (
    Tensor,
    Tensor,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct LinearFp32GradBackward {
    state: SavedSlot<LinearFp32GradSavedState>,
}

impl GradNode for LinearFp32GradBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, _, _, _)| vec![x.clone(), w.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, w, saved_x, saved_low_w, saved_master_w) = self.state.get()?;
        let act_dt = x.dtype();
        let dy_cast;
        let dy = if grad_output.dtype() == act_dt {
            grad_output
        } else {
            dy_cast = grad_output.to_dtype(act_dt)?;
            &dy_cast
        };
        let dx = if x.requires_grad() {
            let master_w = saved_master_w
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved weight in LinearFp32GradBackward".into())
                })?
                .check_and_get()?;
            match (is_grad_enabled(), saved_low_w.as_ref()) {
                (false, Some(saved_low_w)) => {
                    let low_w = saved_low_w.check_and_get()?;
                    Some(dy.matmul(low_w)?)
                }
                _ => {
                    // Re-cast FP32 master weight for higher-order AD (`create_graph=true`) or
                    // when `FIRE_CUDA_RECAST_LINEAR_BWD=1` opted out of caching `low_w`.
                    let low_w = master_w.to_dtype(act_dt)?;
                    let out = dy.matmul(&low_w)?;
                    drop(low_w);
                    Some(out)
                }
            }
        } else {
            None
        };
        let dw = if w.requires_grad() {
            // Write [out_features, in_features] directly into FP32, bypassing the half-weight cast node.
            let x_val = saved_x
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved input in LinearFp32GradBackward".into())
                })?
                .check_and_get()?;
            Some(dy.transpose(0, 1)?.matmul_fp32_out(x_val)?)
        } else {
            None
        };
        Ok(vec![dx, dw])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn try_concat_contiguous_qkv_weights(
    w_q: &Tensor,
    w_k: &Tensor,
    w_v: &Tensor,
    dq: usize,
    dk: usize,
    total: usize,
    d: usize,
) -> Option<Tensor> {
    if d == 0 || !w_q.is_contiguous() || !w_k.is_contiguous() || !w_v.is_contiguous() {
        return None;
    }
    let sid = w_q.storage_id();
    if w_k.storage_id() != sid || w_v.storage_id() != sid {
        return None;
    }
    let q_off = w_q.storage_offset();
    let k_off = w_k.storage_offset();
    let v_off = w_v.storage_offset();
    let exp_k = dq.checked_mul(d).and_then(|n| q_off.checked_add(n))?;
    let exp_v = dk.checked_mul(d).and_then(|n| k_off.checked_add(n))?;
    let end = total.checked_mul(d).and_then(|n| q_off.checked_add(n))?;
    if k_off == exp_k && v_off == exp_v && end <= w_q.storage_numel() {
        Some(w_q.make_view_tensor(Shape::new(&[total, d]), Strides::new(&[d, 1]), q_off, None))
    } else {
        None
    }
}

type QkvLinearFp32GradSavedState = (
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

fn require_qkv_saved<'a>(saved: &'a Option<SavedTensor>, label: &str) -> FireResult<&'a Tensor> {
    saved
        .as_ref()
        .ok_or_else(|| {
            FireError::BackendError(format!(
                "Missing saved {label} in QkvLinearFp32GradBackward"
            ))
        })?
        .check_and_get()
}

struct QkvLinearFp32GradShared {
    state: SavedSlot<QkvLinearFp32GradSavedState>,
    rows: usize,
    d: usize,
    dq: usize,
    dk: usize,
    dv: usize,
    liveness: Arc<()>,
}

impl Drop for QkvLinearFp32GradShared {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct QkvLinearFp32GradBackward {
    shared: Arc<QkvLinearFp32GradShared>,
    group_id: u64,
    out_idx: usize,
}

impl GradNode for QkvLinearFp32GradBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(src, w_q, w_k, w_v, _, _, _, _, _)| {
                vec![src.clone(), w_q.clone(), w_k.clone(), w_v.clone()]
            })
            .unwrap_or_default()
    }

    fn multi_output_info(&self) -> Option<(u64, usize, usize)> {
        Some((self.group_id, self.out_idx, 3))
    }

    fn multi_output_liveness(&self) -> Option<Weak<()>> {
        Some(Arc::downgrade(&self.shared.liveness))
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let mut slots = vec![None; 3];
        slots[self.out_idx] = Some(grad_output.clone());
        self.backward_multi(&slots)
    }

    fn backward_multi(&self, grad_outputs: &[Option<Tensor>]) -> FireResult<Vec<Option<Tensor>>> {
        let (src, w_q, w_k, w_v, saved_x, saved_low_w, saved_wq, saved_wk, saved_wv) =
            self.shared.state.get()?;

        let gq_in = grad_outputs.first().and_then(Option::as_ref);
        let gk_in = grad_outputs.get(1).and_then(Option::as_ref);
        let gv_in = grad_outputs.get(2).and_then(Option::as_ref);
        if gq_in.is_none() && gk_in.is_none() && gv_in.is_none() {
            return Ok(vec![None, None, None, None]);
        }

        let need_x = src.requires_grad();
        let want_wq = w_q.requires_grad() && gq_in.is_some();
        let want_wk = w_k.requires_grad() && gk_in.is_some();
        let want_wv = w_v.requires_grad() && gv_in.is_some();
        if !need_x && !want_wq && !want_wk && !want_wv {
            return Ok(vec![None, None, None, None]);
        }

        let act_dt = src.dtype();
        let rows = self.shared.rows;
        let d = self.shared.d;
        let dq = self.shared.dq;
        let dk = self.shared.dk;
        let dv = self.shared.dv;
        let total = dq + dk + dv;

        let cast_slot = |g: &Tensor| -> FireResult<Tensor> {
            if g.dtype() == act_dt {
                Ok(g.clone())
            } else {
                g.to_dtype(act_dt)
            }
        };
        let gq_opt = gq_in.map(cast_slot).transpose()?;
        let gk_opt = gk_in.map(cast_slot).transpose()?;
        let gv_opt = gv_in.map(cast_slot).transpose()?;

        let pack_active = |slices: &[(&Tensor, usize)]| -> FireResult<Tensor> {
            match slices {
                [(g, dim)] => g.reshape(&[rows, *dim]),
                [(g0, d0), (g1, d1)] => {
                    if is_grad_enabled() {
                        let a = g0.reshape(&[rows, *d0])?;
                        let b = g1.reshape(&[rows, *d1])?;
                        Tensor::cat(&[&a, &b], 1)
                    } else {
                        let buf = Tensor::with_views(&[g0, g1], |v| {
                            fire_backend::run_qkv_pack_last_dim_cuda(
                                Some(v[0]),
                                Some(v[1]),
                                None,
                                rows,
                                *d0,
                                *d1,
                                0,
                            )
                        })?;
                        Ok(Tensor::from_storage_buffer(
                            buf,
                            Shape::new(&[rows, d0 + d1]),
                            act_dt,
                        ))
                    }
                }
                [(g0, d0), (g1, d1), (g2, d2)] => {
                    if is_grad_enabled() {
                        let a = g0.reshape(&[rows, *d0])?;
                        let b = g1.reshape(&[rows, *d1])?;
                        let c = g2.reshape(&[rows, *d2])?;
                        Tensor::cat(&[&a, &b, &c], 1)
                    } else {
                        let buf = Tensor::with_views(&[g0, g1, g2], |v| {
                            fire_backend::run_qkv_pack_last_dim_cuda(
                                Some(v[0]),
                                Some(v[1]),
                                Some(v[2]),
                                rows,
                                *d0,
                                *d1,
                                *d2,
                            )
                        })?;
                        Ok(Tensor::from_storage_buffer(
                            buf,
                            Shape::new(&[rows, d0 + d1 + d2]),
                            act_dt,
                        ))
                    }
                }
                _ => Err(FireError::BackendError(
                    "QkvLinearFp32GradBackward expected 1..=3 active gradient slices".into(),
                )),
            }
        };

        let mut active_g: Vec<(&Tensor, usize)> = Vec::with_capacity(3);
        if let Some(ref g) = gq_opt {
            active_g.push((g, dq));
        }
        if let Some(ref g) = gk_opt {
            active_g.push((g, dk));
        }
        if let Some(ref g) = gv_opt {
            active_g.push((g, dv));
        }
        let dy_for_x = if need_x {
            Some(pack_active(&active_g)?)
        } else {
            None
        };

        let dx = if let Some(ref dy_active) = dy_for_x {
            // Version-check only the weights whose output branch received a gradient.
            let wq_val = if gq_opt.is_some() {
                Some(require_qkv_saved(&saved_wq, "w_q")?)
            } else {
                None
            };
            let wk_val = if gk_opt.is_some() {
                Some(require_qkv_saved(&saved_wk, "w_k")?)
            } else {
                None
            };
            let wv_val = if gv_opt.is_some() {
                Some(require_qkv_saved(&saved_wv, "w_v")?)
            } else {
                None
            };

            let dx_2d = match (is_grad_enabled(), saved_low_w.as_ref()) {
                (false, Some(saved_low_w)) => {
                    let full_low_w = saved_low_w.check_and_get()?;
                    match (gq_opt.is_some(), gk_opt.is_some(), gv_opt.is_some()) {
                        (true, true, true) => dy_active.matmul(full_low_w)?,
                        (true, false, false) => dy_active.matmul(&full_low_w.narrow(0, 0, dq)?)?,
                        (false, true, false) => dy_active.matmul(&full_low_w.narrow(0, dq, dk)?)?,
                        (false, false, true) => {
                            dy_active.matmul(&full_low_w.narrow(0, dq + dk, dv)?)?
                        }
                        (true, true, false) => {
                            dy_active.matmul(&full_low_w.narrow(0, 0, dq + dk)?)?
                        }
                        (false, true, true) => {
                            dy_active.matmul(&full_low_w.narrow(0, dq, dk + dv)?)?
                        }
                        (true, false, true) => {
                            let lq = full_low_w.narrow(0, 0, dq)?;
                            let lv = full_low_w.narrow(0, dq + dk, dv)?;
                            let low_w = Tensor::cat(&[&lq, &lv], 0)?;
                            dy_active.matmul(&low_w)?
                        }
                        (false, false, false) => unreachable!(),
                    }
                }
                (false, None) => {
                    let low_w = if let (Some(wq), Some(wk), Some(wv)) = (wq_val, wk_val, wv_val) {
                        let w_cat = try_concat_contiguous_qkv_weights(wq, wk, wv, dq, dk, total, d)
                            .map(Ok)
                            .unwrap_or_else(|| Tensor::cat(&[wq, wk, wv], 0))?;
                        w_cat.to_dtype(act_dt)?
                    } else {
                        let active_w: Vec<&Tensor> =
                            [wq_val, wk_val, wv_val].into_iter().flatten().collect();
                        if active_w.len() == 1 {
                            active_w[0].to_dtype(act_dt)?
                        } else {
                            Tensor::cat(&active_w, 0)?.to_dtype(act_dt)?
                        }
                    };
                    dy_active.matmul(&low_w)?
                }
                (true, _) => {
                    let active_w: Vec<&Tensor> =
                        [wq_val, wk_val, wv_val].into_iter().flatten().collect();
                    let low_w = if active_w.len() == 1 {
                        active_w[0].to_dtype(act_dt)?
                    } else {
                        Tensor::cat(&active_w, 0)?.to_dtype(act_dt)?
                    };
                    dy_active.matmul(&low_w)?
                }
            };
            Some(dx_2d.reshape(src.dims())?)
        } else {
            None
        };

        let (dw_q, dw_k, dw_v) = if want_wq || want_wk || want_wv {
            let x_val = require_qkv_saved(&saved_x, "input")?;
            let x_2d = x_val.reshape(&[rows, d])?;

            let mut want_g: Vec<(usize, &Tensor, usize)> = Vec::with_capacity(3);
            if let Some(g) = gq_opt.as_ref().filter(|_| want_wq) {
                want_g.push((0, g, dq));
            }
            if let Some(g) = gk_opt.as_ref().filter(|_| want_wk) {
                want_g.push((1, g, dk));
            }
            if let Some(g) = gv_opt.as_ref().filter(|_| want_wv) {
                want_g.push((2, g, dv));
            }

            let dy_for_dw = if want_g.len() == active_g.len() {
                match dy_for_x {
                    Some(t) => t,
                    None => pack_active(&active_g)?,
                }
            } else {
                drop(dy_for_x);
                let slices: Vec<(&Tensor, usize)> =
                    want_g.iter().map(|&(_, g, dim)| (g, dim)).collect();
                pack_active(&slices)?
            };
            let dw = dy_for_dw.transpose(0, 1)?.matmul_fp32_out(&x_2d)?;

            let mut outs: [Option<Tensor>; 3] = [None, None, None];
            if want_g.len() == 1 {
                outs[want_g[0].0] = Some(dw);
            } else {
                let mut off = 0usize;
                for &(slot, _, dim) in &want_g {
                    outs[slot] = Some(dw.narrow(0, off, dim)?);
                    off += dim;
                }
            }
            let [dq_out, dk_out, dv_out] = outs;
            (dq_out, dk_out, dv_out)
        } else {
            (None, None, None)
        };

        Ok(vec![dx, dw_q, dw_k, dw_v])
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

impl Tensor {
    /// CUDA linear layer with FP16 or BF16 GEMM operands and an FP32 master weight gradient.
    pub fn linear_fp32_grad(&self, weight: &Tensor, fp32_out: bool) -> FireResult<Self> {
        validate_same_device("linear_fp32_grad", self, weight)?;
        if !matches!(self.device(), Device::Cuda(_)) {
            return Err(FireError::DeviceMismatch(
                "linear_fp32_grad requires CUDA".into(),
            ));
        }
        if !matches!(self.dtype(), DType::F16 | DType::BF16) || weight.dtype() != DType::F32 {
            return Err(FireError::DTypeMismatch(
                "linear_fp32_grad requires FP16 or BF16 input and FP32 weight".into(),
            ));
        }
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(
                "linear_fp32_grad requires a 2D weight matrix".into(),
            ));
        }
        let Some(&in_features) = self.dims().last() else {
            return Err(FireError::ShapeMismatch(
                "linear_fp32_grad requires at least 1D input".into(),
            ));
        };
        if in_features != weight.dims()[1] {
            return Err(FireError::ShapeMismatch(format!(
                "linear_fp32_grad input feature dim {in_features} does not match weight in_features {}",
                weight.dims()[1]
            )));
        }
        match self.rank() {
            1 => self
                .unsqueeze(0)?
                .linear_fp32_grad_2d(weight, fp32_out)?
                .squeeze_dim(0),
            2 => self.linear_fp32_grad_2d(weight, fp32_out),
            _ => {
                let leading = &self.dims()[..self.rank() - 1];
                let rows = leading.iter().try_fold(1usize, |acc, &d| {
                    acc.checked_mul(d).ok_or_else(|| {
                        FireError::InvalidArgument(
                            "linear_fp32_grad leading dimension product overflow".into(),
                        )
                    })
                })?;
                let mut out_dims = Vec::with_capacity(self.rank());
                out_dims.extend_from_slice(leading);
                out_dims.push(weight.dims()[0]);
                let src = if self.is_contiguous() {
                    self.clone()
                } else {
                    self.contiguous()?
                };
                let flat = src.reshape(&[rows, in_features])?;
                let flat_out = flat.linear_fp32_grad_2d(weight, fp32_out)?;
                flat_out.reshape(&out_dims)
            }
        }
    }

    fn linear_fp32_grad_2d(&self, weight: &Tensor, fp32_out: bool) -> FireResult<Self> {
        self.linear_fp32_grad_2d_with_recast(weight, fp32_out, recast_linear_bwd_enabled())
    }

    pub(crate) fn linear_fp32_grad_2d_with_recast(
        &self,
        weight: &Tensor,
        fp32_out: bool,
        recast_bwd: bool,
    ) -> FireResult<Self> {
        let act_dt = self.dtype();
        let grad_on = is_grad_enabled();
        let (low_w, wt) = if grad_on {
            super::infer_weight_cache::purge_if_non_empty(weight.device());
            no_grad(|| -> FireResult<(Tensor, Tensor)> {
                let low_w = weight.to_dtype(act_dt)?;
                let wt = low_w.transpose(0, 1)?;
                Ok((low_w, wt))
            })?
        } else {
            super::infer_weight_cache::get_or_cast_single(weight, act_dt)?
        };
        let (shape, buf) = if fp32_out {
            Tensor::with_two_views(
                self,
                &wt,
                fire_backend::dispatch_cuda_rocm::run_matmul_fp32_out,
            )?
        } else {
            Tensor::with_two_views(self, &wt, fire_backend::run_matmul_nd)?
        };
        let grad_fn: Option<Arc<dyn GradNode>> =
            if grad_on && (self.requires_grad() || weight.requires_grad()) {
                let saved_x = weight
                    .requires_grad()
                    .then(|| SavedTensor::save(self))
                    .transpose()?;
                let saved_low_w = (self.requires_grad() && !recast_bwd)
                    .then(|| SavedTensor::save(&low_w))
                    .transpose()?;
                let saved_master_w = self
                    .requires_grad()
                    .then(|| SavedTensor::save(weight))
                    .transpose()?;
                Some(Arc::new(LinearFp32GradBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        weight.clone(),
                        saved_x,
                        saved_low_w,
                        saved_master_w,
                    )),
                }))
            } else {
                None
            };
        drop((wt, low_w));
        let dtype = if fp32_out { DType::F32 } else { act_dt };
        Ok(Self::from_buffer_with_grad(buf, shape, dtype, grad_fn))
    }

    /// Fused CUDA QKV linear projection with FP16/BF16 GEMM operands and FP32 master weight grads.
    ///
    /// Executes one concatenated GEMM and one split launch in forward, and packs gradients for
    /// one `dx` GEMM and one FP32-output `dw` GEMM in multi-output backward.
    pub fn qkv_linear_fp32_grad(
        &self,
        w_q: &Tensor,
        w_k: &Tensor,
        w_v: &Tensor,
    ) -> FireResult<(Self, Self, Self)> {
        self.qkv_linear_fp32_grad_with_recast(w_q, w_k, w_v, recast_linear_bwd_enabled())
    }

    pub(crate) fn qkv_linear_fp32_grad_with_recast(
        &self,
        w_q: &Tensor,
        w_k: &Tensor,
        w_v: &Tensor,
        recast_bwd: bool,
    ) -> FireResult<(Self, Self, Self)> {
        validate_same_device("qkv_linear_fp32_grad", self, w_q)?;
        validate_same_device("qkv_linear_fp32_grad", self, w_k)?;
        validate_same_device("qkv_linear_fp32_grad", self, w_v)?;
        if !matches!(self.device(), Device::Cuda(_)) {
            return Err(FireError::DeviceMismatch(
                "qkv_linear_fp32_grad requires CUDA".into(),
            ));
        }
        if !matches!(self.dtype(), DType::F16 | DType::BF16)
            || w_q.dtype() != DType::F32
            || w_k.dtype() != DType::F32
            || w_v.dtype() != DType::F32
        {
            return Err(FireError::DTypeMismatch(
                "qkv_linear_fp32_grad requires FP16 or BF16 input and FP32 weights".into(),
            ));
        }
        if self.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "qkv_linear_fp32_grad requires at least 1D input, got {}",
                self.shape()
            )));
        }
        if w_q.rank() != 2 || w_k.rank() != 2 || w_v.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "qkv_linear_fp32_grad requires 2D weight matrices, got {}, {}, {}",
                w_q.shape(),
                w_k.shape(),
                w_v.shape()
            )));
        }
        let leading = &self.dims()[..self.rank() - 1];
        let d = self.dims()[self.rank() - 1];
        if w_q.dims()[1] != d || w_k.dims()[1] != d || w_v.dims()[1] != d {
            return Err(FireError::ShapeMismatch(format!(
                "qkv_linear_fp32_grad input feature dim {d} does not match weights {}, {}, {}",
                w_q.shape(),
                w_k.shape(),
                w_v.shape()
            )));
        }
        let rows = leading.iter().try_fold(1usize, |acc, &dim| {
            acc.checked_mul(dim).ok_or_else(|| {
                FireError::InvalidArgument(
                    "qkv_linear_fp32_grad leading dimension product overflow".into(),
                )
            })
        })?;
        let (dq, dk, dv) = (w_q.dims()[0], w_k.dims()[0], w_v.dims()[0]);
        let total = dq
            .checked_add(dk)
            .and_then(|v| v.checked_add(dv))
            .ok_or_else(|| {
                FireError::InvalidArgument("qkv_linear_fp32_grad output dimension overflow".into())
            })?;

        let act_dt = self.dtype();
        let grad_on = is_grad_enabled();
        let src = if self.is_contiguous() {
            self.clone()
        } else {
            self.contiguous()?
        };

        let make_shape = |out_d: usize| -> Shape {
            let mut dims = Vec::with_capacity(leading.len() + 1);
            dims.extend_from_slice(leading);
            dims.push(out_d);
            Shape::from(dims)
        };
        let q_shape = make_shape(dq);
        let k_shape = make_shape(dk);
        let v_shape = make_shape(dv);

        if !grad_on {
            let (low_w, wt) = super::infer_weight_cache::get_or_cast_qkv(
                w_q,
                w_k,
                w_v,
                (dq, dk, dv, d),
                act_dt,
                || try_concat_contiguous_qkv_weights(w_q, w_k, w_v, dq, dk, total, d),
            )?;
            let x_2d = src.reshape(&[rows, d])?;
            let (qkv_shape, qkv_buf) =
                Tensor::with_two_views(&x_2d, &wt, fire_backend::run_matmul_nd)?;
            let qkv = Tensor::from_storage_buffer(qkv_buf, qkv_shape, act_dt);
            let (q_buf, k_buf, v_buf) =
                qkv.with_view(|v| fire_backend::run_qkv_split_last_dim_cuda(v, dq, dk, dv))?;
            drop((qkv, wt, low_w, x_2d));
            return Ok((
                Self::from_storage_buffer(q_buf, q_shape, act_dt),
                Self::from_storage_buffer(k_buf, k_shape, act_dt),
                Self::from_storage_buffer(v_buf, v_shape, act_dt),
            ));
        }

        super::infer_weight_cache::purge_if_non_empty(self.device());
        let (low_w, q_buf, k_buf, v_buf) = no_grad(|| -> FireResult<_> {
            let w_cat = try_concat_contiguous_qkv_weights(w_q, w_k, w_v, dq, dk, total, d)
                .map(Ok)
                .unwrap_or_else(|| Tensor::cat(&[w_q, w_k, w_v], 0))?;
            let low_w = w_cat.to_dtype(act_dt)?;
            drop(w_cat);
            let wt = low_w.transpose(0, 1)?;
            let x_2d = src.reshape(&[rows, d])?;
            let (qkv_shape, qkv_buf) =
                Tensor::with_two_views(&x_2d, &wt, fire_backend::run_matmul_nd)?;
            let qkv = Tensor::from_storage_buffer(qkv_buf, qkv_shape, act_dt);
            let (q_buf, k_buf, v_buf) =
                qkv.with_view(|v| fire_backend::run_qkv_split_last_dim_cuda(v, dq, dk, dv))?;
            drop((qkv, wt, x_2d));
            Ok((low_w, q_buf, k_buf, v_buf))
        })?;

        let q_req = src.requires_grad() || w_q.requires_grad();
        let k_req = src.requires_grad() || w_k.requires_grad();
        let v_req = src.requires_grad() || w_v.requires_grad();
        if !(q_req || k_req || v_req) {
            drop(low_w);
            return Ok((
                Self::from_storage_buffer(q_buf, q_shape, act_dt),
                Self::from_storage_buffer(k_buf, k_shape, act_dt),
                Self::from_storage_buffer(v_buf, v_shape, act_dt),
            ));
        }

        let any_w_req = w_q.requires_grad() || w_k.requires_grad() || w_v.requires_grad();
        let saved_x = any_w_req.then(|| SavedTensor::save(&src)).transpose()?;
        let saved_low_w = (src.requires_grad() && !recast_bwd)
            .then(|| SavedTensor::save(&low_w))
            .transpose()?;
        let saved_wq = src
            .requires_grad()
            .then(|| SavedTensor::save(w_q))
            .transpose()?;
        let saved_wk = src
            .requires_grad()
            .then(|| SavedTensor::save(w_k))
            .transpose()?;
        let saved_wv = src
            .requires_grad()
            .then(|| SavedTensor::save(w_v))
            .transpose()?;
        drop(low_w);

        let shared = Arc::new(QkvLinearFp32GradShared {
            state: SavedSlot::new((
                src,
                w_q.clone(),
                w_k.clone(),
                w_v.clone(),
                saved_x,
                saved_low_w,
                saved_wq,
                saved_wk,
                saved_wv,
            )),
            rows,
            d,
            dq,
            dk,
            dv,
            liveness: Arc::new(()),
        });
        let group_id = next_multi_output_group_id();
        let make_out = |buf, shape, out_idx, req: bool| {
            let grad_fn: Option<Arc<dyn GradNode>> = req.then(|| {
                Arc::new(QkvLinearFp32GradBackward {
                    shared: Arc::clone(&shared),
                    group_id,
                    out_idx,
                }) as Arc<dyn GradNode>
            });
            Self::from_buffer_with_grad(buf, shape, act_dt, grad_fn)
        };
        Ok((
            make_out(q_buf, q_shape, 0, q_req),
            make_out(k_buf, k_shape, 1, k_req),
            make_out(v_buf, v_shape, 2, v_req),
        ))
    }

    /// Dynamically quantizes floating-point `self` into `F8E4M3Fn` or `F8E5M2`, returning
    /// `(quantized_fp8, inv_scale [1] F32)` with optional contiguous 2D transpose.
    pub fn fp8_quantize(&self, fp8_dtype: DType, transpose: bool) -> FireResult<(Self, Self)> {
        validate_float_dtype("fp8_quantize", self)?;
        let fp8_max: f32 = match fp8_dtype {
            DType::F8E4M3Fn => 448.0,
            DType::F8E5M2 => 57_344.0,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "fp8_quantize requires F8E4M3Fn or F8E5M2, got {other}"
                )));
            }
        };
        if transpose && self.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_quantize with transpose=true requires a 2D tensor, got {}",
                self.shape()
            )));
        }
        let out_shape = if transpose {
            Shape::new(&[self.dims()[1], self.dims()[0]])
        } else {
            self.shape().clone()
        };

        if matches!(self.device(), Device::Cuda(_)) {
            let cast_buf;
            let src = if matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16) {
                self
            } else {
                cast_buf = no_grad(|| self.to_dtype(DType::F32))?;
                &cast_buf
            };
            let (fp8_buf, inv_scale_buf) = src.with_view(|view| {
                fire_backend::run_fp8_quantize_cuda(view, fp8_dtype, transpose)
            })?;
            let fp8_t = Self::from_storage_buffer(fp8_buf, out_shape, fp8_dtype);
            let inv_scale_t =
                Self::from_storage_buffer(inv_scale_buf, Shape::new(&[1]), DType::F32);
            return Ok((fp8_t, inv_scale_t));
        }

        if self.device() == Device::Meta {
            let fp8_t = Tensor::zeros(out_shape.dims(), fp8_dtype, Device::Meta)?;
            let inv_scale_t = Tensor::ones(&[1], DType::F32, Device::Meta)?;
            return Ok((fp8_t, inv_scale_t));
        }

        no_grad(|| -> FireResult<(Self, Self)> {
            let dev = self.device();
            if self.numel() == 0 {
                let inv_scale = (1e-12_f64 / f64::from(fp8_max)) as f32;
                let fp8_t = Tensor::zeros(out_shape.dims(), fp8_dtype, dev)?;
                let inv_scale_t = Tensor::full(&[1], inv_scale, dev)?;
                return Ok((fp8_t, inv_scale_t));
            }
            let x32 = if self.dtype() == DType::F32 {
                self.clone()
            } else {
                self.to_dtype(DType::F32)?
            };
            let amax = f64::from(if x32.rank() == 0 {
                x32.abs()?.item_f32()?
            } else {
                x32.abs()?.amax(&[], false)?.item_f32()?
            });
            let denom = if amax.is_nan() {
                amax
            } else {
                amax.max(1e-12_f64)
            };
            let scale_d = f64::from(fp8_max) / denom;
            let scale = scale_d as f32;
            let inv_scale = (1.0_f64 / scale_d) as f32;
            let scale_t = scalar_const_like(scale, &x32)?;
            let max_f64 = f64::from(fp8_max);
            let saturated = x32.mul(&scale_t)?.clamp(Some(-max_f64), Some(max_f64))?;
            let mut q = saturated.to_dtype(fp8_dtype)?;
            if transpose {
                q = q.transpose(0, 1)?.contiguous()?;
            }
            let inv_scale_t = Tensor::full(&[1], inv_scale, dev)?;
            Ok((q, inv_scale_t))
        })
    }

    /// FP8 scaled 2D GEMM `((self * scale_a) @ (other * scale_b)) + bias` consuming 1-element
    /// device-resident `F32` scale tensors with zero host synchronization.
    pub fn scaled_mm_device_scales(
        &self,
        other: &Tensor,
        scale_a: &Tensor,
        scale_b: &Tensor,
        bias: Option<&Tensor>,
        out_dtype: DType,
        use_fast_accum: bool,
    ) -> FireResult<Self> {
        validate_same_device("scaled_mm_device_scales", self, other)?;
        validate_same_device("scaled_mm_device_scales", self, scale_a)?;
        validate_same_device("scaled_mm_device_scales", self, scale_b)?;
        if let Some(bi) = bias {
            validate_same_device("scaled_mm_device_scales", self, bi)?;
        }
        if self.rank() != 2 || other.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm_device_scales requires 2D inputs, got {} and {}",
                self.shape(),
                other.shape()
            )));
        }
        let (m, k_a) = (self.dims()[0], self.dims()[1]);
        let (k_b, n) = (other.dims()[0], other.dims()[1]);
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm_device_scales inner dimension mismatch: {} vs {}",
                self.shape(),
                other.shape()
            )));
        }
        if !matches!(self.dtype(), DType::F8E4M3Fn | DType::F8E5M2)
            || !matches!(other.dtype(), DType::F8E4M3Fn | DType::F8E5M2)
        {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm_device_scales requires FP8 inputs (F8E4M3Fn or F8E5M2), got {} and {}",
                self.dtype(),
                other.dtype()
            )));
        }
        if scale_a.dtype() != DType::F32 || scale_b.dtype() != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm_device_scales scales must be F32, got {} and {}",
                scale_a.dtype(),
                scale_b.dtype()
            )));
        }
        if scale_a.numel() != 1 || scale_b.numel() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm_device_scales scales must have 1 element, got {} and {}",
                scale_a.shape(),
                scale_b.shape()
            )));
        }
        if !matches!(out_dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm_device_scales out_dtype must be F32, BF16, or F16, got {out_dtype}"
            )));
        }
        if let Some(bi) = bias {
            if bi.rank() != 1 || bi.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "scaled_mm_device_scales bias must have shape [{n}], got {}",
                    bi.shape()
                )));
            }
            if !bi.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "scaled_mm_device_scales bias must have a floating-point dtype, got {}",
                    bi.dtype()
                )));
            }
        }

        let out_shape = Shape::try_new(&[m, n])?;
        let out_buf = match bias {
            Some(bi) => Tensor::with_views(&[self, other, scale_a, scale_b, bi], |v| {
                fire_backend::run_scaled_mm_device_scales(
                    v[0],
                    v[1],
                    v[2],
                    v[3],
                    Some(v[4]),
                    out_dtype,
                    use_fast_accum,
                )
            })?,
            None => Tensor::with_views(&[self, other, scale_a, scale_b], |v| {
                fire_backend::run_scaled_mm_device_scales(
                    v[0],
                    v[1],
                    v[2],
                    v[3],
                    None,
                    out_dtype,
                    use_fast_accum,
                )
            })?,
        };
        Ok(Self::from_storage_buffer(out_buf, out_shape, out_dtype))
    }
}
