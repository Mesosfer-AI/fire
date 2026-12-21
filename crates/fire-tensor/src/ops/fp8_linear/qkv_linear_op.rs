use std::sync::{Arc, Weak};

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::{
    check_version, checked_leading_rows, is_fp8_linear_dtype, make_out_shape, quantize_grad_e5m2,
    quantize_pair_e4m3, require_saved, scaled_mm_buf,
};
use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::validate_same_device;
use crate::tensor::{checked_byte_len, Tensor};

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

type Fp8QkvLinearSavedState = (
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct Fp8QkvLinearShared {
    state: SavedSlot<Fp8QkvLinearSavedState>,
    x_ver: Option<usize>,
    wq_ver: Option<usize>,
    wk_ver: Option<usize>,
    wv_ver: Option<usize>,
    rows: usize,
    d: usize,
    dq: usize,
    dk: usize,
    dv: usize,
    x_dims: Shape,
    act_dt: DType,
    w_dt: DType,
    dev: Device,
    liveness: Arc<()>,
}

impl Drop for Fp8QkvLinearShared {
    fn drop(&mut self) {
        self.state.release();
    }
}

struct Fp8QkvLinearBackward {
    shared: Arc<Fp8QkvLinearShared>,
    group_id: u64,
    out_idx: usize,
}

impl GradNode for Fp8QkvLinearBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.shared
            .state
            .with_ref(|(x, wq, wk, wv, _, _, _, _)| {
                vec![x.clone(), wq.clone(), wk.clone(), wv.clone()]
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
        let (
            x_edge,
            wq_edge,
            wk_edge,
            wv_edge,
            saved_in_t,
            saved_in_inv,
            saved_w_qkv_t,
            saved_w_qkv_inv,
        ) = self.shared.state.get()?;

        let gq_in = grad_outputs.first().and_then(Option::as_ref);
        let gk_in = grad_outputs.get(1).and_then(Option::as_ref);
        let gv_in = grad_outputs.get(2).and_then(Option::as_ref);
        if gq_in.is_none() && gk_in.is_none() && gv_in.is_none() {
            return Ok(vec![None, None, None, None]);
        }

        let need_x = x_edge.requires_grad();
        let want_wq = wq_edge.requires_grad() && gq_in.is_some();
        let want_wk = wk_edge.requires_grad() && gk_in.is_some();
        let want_wv = wv_edge.requires_grad() && gv_in.is_some();
        let any_want_w = want_wq || want_wk || want_wv;
        if !need_x && !any_want_w {
            return Ok(vec![None, None, None, None]);
        }

        if any_want_w {
            check_version(self.shared.x_ver, &x_edge, "fp8_qkv_linear", "input")?;
        }
        if need_x {
            if gq_in.is_some() {
                check_version(self.shared.wq_ver, &wq_edge, "fp8_qkv_linear", "w_q")?;
            }
            if gk_in.is_some() {
                check_version(self.shared.wk_ver, &wk_edge, "fp8_qkv_linear", "w_k")?;
            }
            if gv_in.is_some() {
                check_version(self.shared.wv_ver, &wv_edge, "fp8_qkv_linear", "w_v")?;
            }
        }

        let rows = self.shared.rows;
        let d = self.shared.d;
        let dq = self.shared.dq;
        let dk = self.shared.dk;
        let dv = self.shared.dv;
        let total = dq + dk + dv;
        let act_dt = self.shared.act_dt;
        let w_dt = self.shared.w_dt;
        let dev = gq_in
            .or(gk_in)
            .or(gv_in)
            .map_or(self.shared.dev, Tensor::device);

        no_grad(|| -> FireResult<Vec<Option<Tensor>>> {
            if rows == 0 || d == 0 {
                let dx = if need_x {
                    Some(Tensor::zeros(self.shared.x_dims.dims(), act_dt, dev)?)
                } else {
                    None
                };
                let dw_q = if want_wq {
                    Some(Tensor::zeros(&[dq, d], w_dt, dev)?)
                } else {
                    None
                };
                let dw_k = if want_wk {
                    Some(Tensor::zeros(&[dk, d], w_dt, dev)?)
                } else {
                    None
                };
                let dw_v = if want_wv {
                    Some(Tensor::zeros(&[dv, d], w_dt, dev)?)
                } else {
                    None
                };
                return Ok(vec![dx, dw_q, dw_k, dw_v]);
            }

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

            let g_qkv = if matches!(dev, Device::Cuda(_)) {
                let mut present: Vec<&Tensor> = Vec::with_capacity(3);
                let q_idx = gq_opt.as_ref().map(|t| {
                    let i = present.len();
                    present.push(t);
                    i
                });
                let k_idx = gk_opt.as_ref().map(|t| {
                    let i = present.len();
                    present.push(t);
                    i
                });
                let v_idx = gv_opt.as_ref().map(|t| {
                    let i = present.len();
                    present.push(t);
                    i
                });
                let packed_buf = Tensor::with_views(&present, |views| {
                    fire_backend::run_qkv_pack_last_dim_cuda(
                        q_idx.map(|i| views[i]),
                        k_idx.map(|i| views[i]),
                        v_idx.map(|i| views[i]),
                        rows,
                        dq,
                        dk,
                        dv,
                    )
                })?;
                Tensor::from_storage_buffer(packed_buf, Shape::new(&[rows, total]), act_dt)
            } else {
                let make_2d = |opt: Option<&Tensor>, dim: usize| -> FireResult<Tensor> {
                    match opt {
                        Some(g) => {
                            let gc = if g.is_contiguous() {
                                g.clone()
                            } else {
                                g.contiguous()?
                            };
                            gc.reshape(&[rows, dim])
                        }
                        None => Tensor::zeros(&[rows, dim], act_dt, dev),
                    }
                };
                let gq_2d = make_2d(gq_opt.as_ref(), dq)?;
                let gk_2d = make_2d(gk_opt.as_ref(), dk)?;
                let gv_2d = make_2d(gv_opt.as_ref(), dv)?;
                Tensor::cat(&[&gq_2d, &gk_2d, &gv_2d], 1)?
            };
            drop((gq_opt, gk_opt, gv_opt));

            let (go_q_opt, go_t_opt, go_inv) =
                quantize_grad_e5m2(&g_qkv, rows, total, need_x, any_want_w)?;
            drop(g_qkv);

            let dx = if need_x {
                let w_qkv_t = require_saved(&saved_w_qkv_t, "Fp8QkvLinearBackward", "w_qkv_t")?;
                let w_qkv_inv =
                    require_saved(&saved_w_qkv_inv, "Fp8QkvLinearBackward", "w_qkv_inv")?;
                let w_col = w_qkv_t.transpose(0, 1)?;
                let go_q = go_q_opt.as_ref().ok_or_else(|| {
                    FireError::BackendError("Missing go_q in Fp8QkvLinearBackward".into())
                })?;
                let dx_buf = scaled_mm_buf(go_q, &w_col, &go_inv, w_qkv_inv, None, act_dt, false)?;
                Some(Tensor::from_storage_buffer(
                    dx_buf,
                    self.shared.x_dims.clone(),
                    act_dt,
                ))
            } else {
                None
            };
            drop(go_q_opt);

            let (dw_q, dw_k, dw_v) = if any_want_w {
                let in_t = require_saved(&saved_in_t, "Fp8QkvLinearBackward", "in_t")?;
                let in_inv = require_saved(&saved_in_inv, "Fp8QkvLinearBackward", "in_inv")?;
                let in_col = in_t.transpose(0, 1)?;
                let go_t = go_t_opt.as_ref().ok_or_else(|| {
                    FireError::BackendError("Missing go_t in Fp8QkvLinearBackward".into())
                })?;
                let dw_buf = scaled_mm_buf(go_t, &in_col, &go_inv, in_inv, None, w_dt, false)?;
                let dw_all = Tensor::from_storage_buffer(dw_buf, Shape::new(&[total, d]), w_dt);
                let dw_q = if want_wq {
                    Some(dw_all.narrow(0, 0, dq)?)
                } else {
                    None
                };
                let dw_k = if want_wk {
                    Some(dw_all.narrow(0, dq, dk)?)
                } else {
                    None
                };
                let dw_v = if want_wv {
                    Some(dw_all.narrow(0, dq + dk, dv)?)
                } else {
                    None
                };
                (dw_q, dw_k, dw_v)
            } else {
                (None, None, None)
            };

            Ok(vec![dx, dw_q, dw_k, dw_v])
        })
    }

    fn release_variables(&self) {
        self.shared.state.release();
    }
}

impl Tensor {
    /// Differentiable joint-scaled FP8 QKV projection `(Q, K, V) = x @ [W_q; W_k; W_v]^T`.
    ///
    /// Executes one concatenated FP8 `scaled_mm` and split in forward and one packed `F8E5M2`
    /// gradient quantization plus `dx` / `dw_qkv` FP8 GEMMs in multi-output backward, supporting
    /// both MHA (`dq == dk == dv`) and GQA (`dq != dk`).
    pub fn fp8_qkv_linear(
        &self,
        w_q: &Tensor,
        w_k: &Tensor,
        w_v: &Tensor,
    ) -> FireResult<(Self, Self, Self)> {
        validate_same_device("fp8_qkv_linear", self, w_q)?;
        validate_same_device("fp8_qkv_linear", self, w_k)?;
        validate_same_device("fp8_qkv_linear", self, w_v)?;

        let act_dt = self.dtype();
        let w_dt = w_q.dtype();
        if !is_fp8_linear_dtype(act_dt)
            || !is_fp8_linear_dtype(w_dt)
            || w_k.dtype() != w_dt
            || w_v.dtype() != w_dt
        {
            return Err(FireError::DTypeMismatch(format!(
                "fp8_qkv_linear requires F32/BF16/F16 input and matching F32/BF16/F16 weights, \
                 got input={act_dt}, weights=({}, {}, {})",
                w_q.dtype(),
                w_k.dtype(),
                w_v.dtype()
            )));
        }
        if self.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_qkv_linear requires at least 1D input, got {}",
                self.shape()
            )));
        }
        if w_q.rank() != 2 || w_k.rank() != 2 || w_v.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_qkv_linear requires 2D weight matrices, got {}, {}, {}",
                w_q.shape(),
                w_k.shape(),
                w_v.shape()
            )));
        }
        let leading = &self.dims()[..self.rank() - 1];
        let d = self.dims()[self.rank() - 1];
        if w_q.dims()[1] != d || w_k.dims()[1] != d || w_v.dims()[1] != d {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_qkv_linear input feature dim {d} does not match weights {}, {}, {}",
                w_q.shape(),
                w_k.shape(),
                w_v.shape()
            )));
        }
        let (dq, dk, dv) = (w_q.dims()[0], w_k.dims()[0], w_v.dims()[0]);
        if dq == 0 || dk == 0 || dv == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_qkv_linear requires positive output dims dq, dk, dv, got ({dq}, {dk}, {dv})"
            )));
        }
        let total = dq
            .checked_add(dk)
            .and_then(|v| v.checked_add(dv))
            .ok_or_else(|| {
                FireError::InvalidArgument("fp8_qkv_linear output dimension overflow".into())
            })?;
        let rows = checked_leading_rows("fp8_qkv_linear", leading)?;
        let q_shape = make_out_shape(leading, dq);
        let k_shape = make_out_shape(leading, dk);
        let v_shape = make_out_shape(leading, dv);
        let q_bytes = checked_byte_len(q_shape.checked_numel()?, act_dt)?;
        let k_bytes = checked_byte_len(k_shape.checked_numel()?, act_dt)?;
        let v_bytes = checked_byte_len(v_shape.checked_numel()?, act_dt)?;
        let _ = rows.checked_mul(total).ok_or_else(|| {
            FireError::InvalidArgument("fp8_qkv_linear rows*total overflow".into())
        })?;

        let grad_on = is_grad_enabled();
        let q_req = grad_on && (self.requires_grad() || w_q.requires_grad());
        let k_req = grad_on && (self.requires_grad() || w_k.requires_grad());
        let v_req = grad_on && (self.requires_grad() || w_v.requires_grad());
        let track_grad = q_req || k_req || v_req;

        if track_grad
            && (self.is_inference()
                || w_q.is_inference()
                || w_k.is_inference()
                || w_v.is_inference())
        {
            return Err(FireError::InvalidArgument(
                "Inference tensors cannot be saved for backward in fp8_qkv_linear; \
                 call clone_tensor() outside inference_mode first"
                    .into(),
            ));
        }

        let need_x = grad_on && self.requires_grad();
        let any_w_req =
            grad_on && (w_q.requires_grad() || w_k.requires_grad() || w_v.requires_grad());
        let dev = self.device();
        let x_ver = any_w_req.then(|| self.storage_version());
        let wq_ver = need_x.then(|| w_q.storage_version());
        let wk_ver = need_x.then(|| w_k.storage_version());
        let wv_ver = need_x.then(|| w_v.storage_version());

        let (q_buf, k_buf, v_buf, in_t, in_inv, w_qkv_t, w_qkv_inv) = if rows == 0 || d == 0 {
            (
                StorageBuffer::alloc_zeroed(dev, q_bytes)?,
                StorageBuffer::alloc_zeroed(dev, k_bytes)?,
                StorageBuffer::alloc_zeroed(dev, v_bytes)?,
                None,
                None,
                None,
                None,
            )
        } else {
            no_grad(|| -> FireResult<_> {
                let src = if self.is_contiguous() {
                    self.clone()
                } else {
                    self.contiguous()?
                };
                let x_2d = src.reshape(&[rows, d])?;
                let w_qkv = try_concat_contiguous_qkv_weights(w_q, w_k, w_v, dq, dk, total, d)
                    .map(Ok)
                    .unwrap_or_else(|| Tensor::cat(&[w_q, w_k, w_v], 0))?;

                let q = quantize_pair_e4m3(&x_2d, &w_qkv, rows, d, total, any_w_req, need_x)?;
                let w_qkv_q_t = q.w_q.transpose(0, 1)?;
                let qkv_buf =
                    scaled_mm_buf(&q.in_q, &w_qkv_q_t, &q.in_inv, &q.w_inv, None, act_dt, true)?;
                drop((q.in_q, w_qkv_q_t, q.w_q, w_qkv, x_2d, src));

                let qkv_2d =
                    Tensor::from_storage_buffer(qkv_buf, Shape::new(&[rows, total]), act_dt);
                let (q_buf, k_buf, v_buf) = if matches!(dev, Device::Cuda(_)) {
                    qkv_2d
                        .with_view(|v| fire_backend::run_qkv_split_last_dim_cuda(v, dq, dk, dv))?
                } else {
                    let qb = qkv_2d
                        .narrow(1, 0, dq)?
                        .with_view(fire_backend::materialize_contiguous)?;
                    let kb = qkv_2d
                        .narrow(1, dq, dk)?
                        .with_view(fire_backend::materialize_contiguous)?;
                    let vb = qkv_2d
                        .narrow(1, dq + dk, dv)?
                        .with_view(fire_backend::materialize_contiguous)?;
                    (qb, kb, vb)
                };
                drop(qkv_2d);
                Ok((
                    q_buf,
                    k_buf,
                    v_buf,
                    q.in_t,
                    any_w_req.then_some(q.in_inv),
                    q.w_t,
                    need_x.then_some(q.w_inv),
                ))
            })?
        };

        if !track_grad {
            drop((in_t, in_inv, w_qkv_t, w_qkv_inv));
            return Ok((
                Self::from_storage_buffer(q_buf, q_shape, act_dt),
                Self::from_storage_buffer(k_buf, k_shape, act_dt),
                Self::from_storage_buffer(v_buf, v_shape, act_dt),
            ));
        }

        let saved_in_t = in_t.as_ref().map(SavedTensor::save).transpose()?;
        let saved_in_inv = in_inv.as_ref().map(SavedTensor::save).transpose()?;
        let saved_w_qkv_t = w_qkv_t.as_ref().map(SavedTensor::save).transpose()?;
        let saved_w_qkv_inv = w_qkv_inv.as_ref().map(SavedTensor::save).transpose()?;
        drop((in_t, in_inv, w_qkv_t, w_qkv_inv));

        let shared = Arc::new(Fp8QkvLinearShared {
            state: SavedSlot::new((
                self.clone(),
                w_q.clone(),
                w_k.clone(),
                w_v.clone(),
                saved_in_t,
                saved_in_inv,
                saved_w_qkv_t,
                saved_w_qkv_inv,
            )),
            x_ver,
            wq_ver,
            wk_ver,
            wv_ver,
            rows,
            d,
            dq,
            dk,
            dv,
            x_dims: self.shape().clone(),
            act_dt,
            w_dt,
            dev,
            liveness: Arc::new(()),
        });
        let group_id = next_multi_output_group_id();
        let make_out = |buf, shape, out_idx, req: bool| {
            let grad_fn: Option<Arc<dyn GradNode>> = req.then(|| {
                Arc::new(Fp8QkvLinearBackward {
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
}
