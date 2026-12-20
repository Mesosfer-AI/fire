//! Native differentiable FP8 linear (`fp8_linear`) and joint QKV projection (`fp8_qkv_linear`).
//!
//! Uses dynamic tensorwise FP8 quantization (`F8E4M3Fn` in forward, `F8E5M2` for upstream
//! gradients in backward) with cuBLASLt / device-scale `scaled_mm`. Autograd nodes strip input
//! storage on graph edges and retain only 1-byte transposed FP8 tensors plus scalar inverse
//! scales needed by the active backward branches.

use std::sync::{Arc, Weak};

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::validate_same_device;
use crate::tensor::{checked_byte_len, Tensor};

#[inline]
fn is_fp8_linear_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
}

fn checked_leading_rows(op: &str, leading: &[usize]) -> FireResult<usize> {
    leading.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op} leading dimension product overflow"))
        })
    })
}

fn make_out_shape(leading: &[usize], last_dim: usize) -> Shape {
    let mut dims = Vec::with_capacity(leading.len() + 1);
    dims.extend_from_slice(leading);
    dims.push(last_dim);
    Shape::from(dims)
}

fn check_version(saved: Option<usize>, edge: &Tensor, op: &str, label: &str) -> FireResult<()> {
    if let (Some(sv), Some(cur)) = (saved, edge.try_storage_version()) {
        if cur != sv {
            return Err(FireError::VersionMismatch(format!(
                "{op} {label} tensor was modified in place (saved version {sv}, current version {cur})"
            )));
        }
    }
    Ok(())
}

fn require_saved<'a>(
    saved: &'a Option<SavedTensor>,
    node: &str,
    label: &str,
) -> FireResult<&'a Tensor> {
    saved
        .as_ref()
        .ok_or_else(|| FireError::BackendError(format!("Missing saved {label} in {node}")))?
        .check_and_get()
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

fn scaled_mm_buf(
    a: &Tensor,
    b: &Tensor,
    scale_a: &Tensor,
    scale_b: &Tensor,
    bias: Option<&Tensor>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<StorageBuffer> {
    match bias {
        Some(bi) => Tensor::with_views(&[a, b, scale_a, scale_b, bi], |v| {
            fire_backend::run_scaled_mm_device_scales(
                v[0],
                v[1],
                v[2],
                v[3],
                Some(v[4]),
                out_dtype,
                use_fast_accum,
            )
        }),
        None => Tensor::with_views(&[a, b, scale_a, scale_b], |v| {
            fire_backend::run_scaled_mm_device_scales(
                v[0],
                v[1],
                v[2],
                v[3],
                None,
                out_dtype,
                use_fast_accum,
            )
        }),
    }
}

struct QuantizedForwardPair {
    in_q: Tensor,
    in_t: Option<Tensor>,
    in_inv: Tensor,
    w_q: Tensor,
    w_t: Option<Tensor>,
    w_inv: Tensor,
}

fn quantize_pair_e4m3(
    x_2d: &Tensor,
    w_2d: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    need_in_t: bool,
    need_w_t: bool,
) -> FireResult<QuantizedForwardPair> {
    if matches!(x_2d.device(), Device::Cuda(_)) {
        let (in_q_buf, in_t_opt, in_inv_buf, w_q_buf, w_t_opt, w_inv_buf) =
            Tensor::with_two_views(x_2d, w_2d, |vx, vw| {
                fire_backend::run_fp8_quantize_pair_cuda(
                    vx,
                    vw,
                    DType::F8E4M3Fn,
                    need_in_t,
                    need_w_t,
                )
            })?;
        let in_q = Tensor::from_storage_buffer(in_q_buf, Shape::new(&[rows, k]), DType::F8E4M3Fn);
        let in_t = if need_in_t {
            let buf = in_t_opt.ok_or_else(|| {
                FireError::BackendError(
                    "run_fp8_quantize_pair_cuda omitted requested input transpose".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                Shape::new(&[k, rows]),
                DType::F8E4M3Fn,
            ))
        } else {
            None
        };
        let in_inv = Tensor::from_storage_buffer(in_inv_buf, Shape::new(&[1]), DType::F32);
        let w_q = Tensor::from_storage_buffer(w_q_buf, Shape::new(&[n, k]), DType::F8E4M3Fn);
        let w_t = if need_w_t {
            let buf = w_t_opt.ok_or_else(|| {
                FireError::BackendError(
                    "run_fp8_quantize_pair_cuda omitted requested weight transpose".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                Shape::new(&[k, n]),
                DType::F8E4M3Fn,
            ))
        } else {
            None
        };
        let w_inv = Tensor::from_storage_buffer(w_inv_buf, Shape::new(&[1]), DType::F32);
        Ok(QuantizedForwardPair {
            in_q,
            in_t,
            in_inv,
            w_q,
            w_t,
            w_inv,
        })
    } else {
        let (in_q, in_inv) = x_2d.fp8_quantize(DType::F8E4M3Fn, false)?;
        let (w_q, w_inv) = w_2d.fp8_quantize(DType::F8E4M3Fn, false)?;
        let in_t = if need_in_t {
            Some(in_q.transpose(0, 1)?.contiguous()?)
        } else {
            None
        };
        let w_t = if need_w_t {
            Some(w_q.transpose(0, 1)?.contiguous()?)
        } else {
            None
        };
        Ok(QuantizedForwardPair {
            in_q,
            in_t,
            in_inv,
            w_q,
            w_t,
            w_inv,
        })
    }
}

fn quantize_grad_e5m2(
    go_2d: &Tensor,
    rows: usize,
    cols: usize,
    need_row: bool,
    need_t: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>, Tensor)> {
    if matches!(go_2d.device(), Device::Cuda(_)) {
        if need_row && need_t {
            let (q_buf, t_buf, inv_buf) =
                go_2d.with_view(|v| fire_backend::run_fp8_quantize_dual_cuda(v, DType::F8E5M2))?;
            let q = Tensor::from_storage_buffer(q_buf, Shape::new(&[rows, cols]), DType::F8E5M2);
            let t = Tensor::from_storage_buffer(t_buf, Shape::new(&[cols, rows]), DType::F8E5M2);
            let inv = Tensor::from_storage_buffer(inv_buf, Shape::new(&[1]), DType::F32);
            Ok((Some(q), Some(t), inv))
        } else if need_row {
            let (q, inv) = go_2d.fp8_quantize(DType::F8E5M2, false)?;
            Ok((Some(q), None, inv))
        } else {
            let (t, inv) = go_2d.fp8_quantize(DType::F8E5M2, true)?;
            Ok((None, Some(t), inv))
        }
    } else if need_row && need_t {
        let (q, inv) = go_2d.fp8_quantize(DType::F8E5M2, false)?;
        let t = q.transpose(0, 1)?.contiguous()?;
        Ok((Some(q), Some(t), inv))
    } else if need_row {
        let (q, inv) = go_2d.fp8_quantize(DType::F8E5M2, false)?;
        Ok((Some(q), None, inv))
    } else {
        let (t, inv) = go_2d.fp8_quantize(DType::F8E5M2, true)?;
        Ok((None, Some(t), inv))
    }
}

type Fp8LinearSavedState = (
    Tensor,
    Tensor,
    Option<Tensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
    Option<SavedTensor>,
);

struct Fp8LinearBackward {
    state: SavedSlot<Fp8LinearSavedState>,
    x_ver: Option<usize>,
    w_ver: Option<usize>,
    rows: usize,
    k: usize,
    n: usize,
    x_dims: Shape,
    x_dtype: DType,
    w_dtype: DType,
    b_dtype: Option<DType>,
    has_bias: bool,
}

impl GradNode for Fp8LinearBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, b, _, _, _, _)| match b {
                Some(bias) => vec![x.clone(), w.clone(), bias.clone()],
                None => vec![x.clone(), w.clone()],
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_edge, w_edge, b_edge, saved_in_t, saved_in_inv, saved_w_t, saved_w_inv) =
            self.state.get()?;

        let need_x = x_edge.requires_grad();
        let need_w = w_edge.requires_grad();
        if need_w {
            check_version(self.x_ver, &x_edge, "fp8_linear", "input")?;
        }
        if need_x {
            check_version(self.w_ver, &w_edge, "fp8_linear", "weight")?;
        }

        let dev = grad_output.device();
        let gb = match b_edge.as_ref().filter(|b| b.requires_grad()) {
            Some(b) => {
                let b_dt = self.b_dtype.unwrap_or_else(|| b.dtype());
                let db = if self.rows == 0 || self.n == 0 {
                    Tensor::zeros(&[self.n], b_dt, dev)?
                } else {
                    let reduce_bias = |src: &Tensor| -> FireResult<Tensor> {
                        if !is_grad_enabled() && src.rank() > 2 {
                            let flat = if src.is_contiguous() {
                                src.reshape(&[self.rows, self.n])?
                            } else {
                                src.contiguous()?.reshape(&[self.rows, self.n])?
                            };
                            flat.sum_dim(0, false)
                        } else if src.rank() == 1 {
                            Ok(src.clone())
                        } else {
                            reduce_grad_to_shape(src, b.shape())
                        }
                    };
                    if b_dt.byte_size() > grad_output.dtype().byte_size() {
                        let go_wide = grad_output.to_dtype(b_dt)?;
                        if go_wide.rank() == 1 {
                            go_wide
                        } else {
                            reduce_bias(&go_wide)?
                        }
                    } else {
                        let reduced = reduce_bias(grad_output)?;
                        if reduced.dtype() == b_dt {
                            reduced
                        } else {
                            reduced.to_dtype(b_dt)?
                        }
                    }
                };
                Some(db)
            }
            None => None,
        };

        let (gx, gw) = if !need_x && !need_w {
            (None, None)
        } else {
            no_grad(|| -> FireResult<(Option<Tensor>, Option<Tensor>)> {
                if self.rows == 0 || self.k == 0 || self.n == 0 {
                    let gx = if need_x {
                        Some(Tensor::zeros(self.x_dims.dims(), self.x_dtype, dev)?)
                    } else {
                        None
                    };
                    let gw = if need_w {
                        Some(Tensor::zeros(&[self.n, self.k], self.w_dtype, dev)?)
                    } else {
                        None
                    };
                    return Ok((gx, gw));
                }

                let go_src = if grad_output.is_contiguous() {
                    grad_output.clone()
                } else {
                    grad_output.contiguous()?
                };
                let go_2d = go_src.reshape(&[self.rows, self.n])?;
                let (go_q_opt, go_t_opt, go_inv) =
                    quantize_grad_e5m2(&go_2d, self.rows, self.n, need_x, need_w)?;
                drop((go_2d, go_src));

                let gx = if need_x {
                    let w_t = require_saved(&saved_w_t, "Fp8LinearBackward", "w_t")?;
                    let w_inv = require_saved(&saved_w_inv, "Fp8LinearBackward", "w_inv")?;
                    let w_col = w_t.transpose(0, 1)?;
                    let go_q = go_q_opt.as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing go_q in Fp8LinearBackward".into())
                    })?;
                    let dx_buf =
                        scaled_mm_buf(go_q, &w_col, &go_inv, w_inv, None, self.x_dtype, false)?;
                    Some(Tensor::from_storage_buffer(
                        dx_buf,
                        self.x_dims.clone(),
                        self.x_dtype,
                    ))
                } else {
                    None
                };
                drop(go_q_opt);

                let gw = if need_w {
                    let in_t = require_saved(&saved_in_t, "Fp8LinearBackward", "in_t")?;
                    let in_inv = require_saved(&saved_in_inv, "Fp8LinearBackward", "in_inv")?;
                    let in_col = in_t.transpose(0, 1)?;
                    let go_t = go_t_opt.as_ref().ok_or_else(|| {
                        FireError::BackendError("Missing go_t in Fp8LinearBackward".into())
                    })?;
                    let dw_buf =
                        scaled_mm_buf(go_t, &in_col, &go_inv, in_inv, None, self.w_dtype, false)?;
                    Some(Tensor::from_storage_buffer(
                        dw_buf,
                        Shape::new(&[self.n, self.k]),
                        self.w_dtype,
                    ))
                } else {
                    None
                };
                Ok((gx, gw))
            })?
        };

        if self.has_bias {
            Ok(vec![gx, gw, gb])
        } else {
            Ok(vec![gx, gw])
        }
    }

    fn release_variables(&self) {
        self.state.release();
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
    /// Differentiable dynamic tensorwise FP8 linear projection `self @ weight^T + bias`.
    ///
    /// Quantizes `self` and `weight` to `F8E4M3Fn` in forward (`use_fast_accum = true`) and
    /// quantizes `grad_output` to `F8E5M2` in backward (`use_fast_accum = false`), returning
    /// `dx` in `self.dtype()` and `dw` directly in `weight.dtype()` (preserving FP32 master
    /// weight gradients without intermediate casts).
    pub fn fp8_linear(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        out_dtype: Option<DType>,
    ) -> FireResult<Self> {
        validate_same_device("fp8_linear", self, weight)?;
        if let Some(b) = bias {
            validate_same_device("fp8_linear", self, b)?;
        }
        let x_dt = self.dtype();
        let w_dt = weight.dtype();
        if !is_fp8_linear_dtype(x_dt) || !is_fp8_linear_dtype(w_dt) {
            return Err(FireError::DTypeMismatch(format!(
                "fp8_linear requires F32, BF16, or F16 input and weight, got {x_dt} and {w_dt}"
            )));
        }
        let resolved_out = out_dtype.unwrap_or(x_dt);
        if !is_fp8_linear_dtype(resolved_out) {
            return Err(FireError::DTypeMismatch(format!(
                "fp8_linear out_dtype must be F32, BF16, or F16, got {resolved_out}"
            )));
        }
        if self.rank() < 1 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_linear requires at least 1D input, got {}",
                self.shape()
            )));
        }
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_linear requires a 2D weight matrix, got {}",
                weight.shape()
            )));
        }
        let (n, k) = (weight.dims()[0], weight.dims()[1]);
        let leading = &self.dims()[..self.rank() - 1];
        let in_features = self.dims()[self.rank() - 1];
        if in_features != k {
            return Err(FireError::ShapeMismatch(format!(
                "fp8_linear input feature dim {in_features} does not match weight in_features {k}"
            )));
        }
        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "fp8_linear bias must have shape [{n}], got {}",
                    b.shape()
                )));
            }
            if !b.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "fp8_linear bias must have a floating-point dtype, got {}",
                    b.dtype()
                )));
            }
        }

        let rows = checked_leading_rows("fp8_linear", leading)?;
        let out_shape = make_out_shape(leading, n);
        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_byte_len(out_numel, resolved_out)?;

        let grad_on = is_grad_enabled();
        let need_x = grad_on && self.requires_grad();
        let need_w = grad_on && weight.requires_grad();
        let need_b = grad_on && bias.is_some_and(Tensor::requires_grad);
        let track_grad = need_x || need_w || need_b;

        if track_grad
            && (self.is_inference()
                || weight.is_inference()
                || bias.is_some_and(Tensor::is_inference))
        {
            return Err(FireError::InvalidArgument(
                "Inference tensors cannot be saved for backward in fp8_linear; \
                 call clone_tensor() outside inference_mode first"
                    .into(),
            ));
        }

        let dev = self.device();
        let b_dt = bias.map(Tensor::dtype);
        let x_ver = need_w.then(|| self.storage_version());
        let w_ver = need_x.then(|| weight.storage_version());

        let (out_buf, in_t, in_inv, w_t, w_inv) = if rows == 0 || n == 0 {
            let buf = StorageBuffer::alloc_zeroed(dev, 0)?;
            (buf, None, None, None, None)
        } else if k == 0 {
            let buf = no_grad(|| -> FireResult<StorageBuffer> {
                if let Some(b) = bias {
                    let b_cast = if b.dtype() == resolved_out {
                        b.clone()
                    } else {
                        b.to_dtype(resolved_out)?
                    };
                    b_cast
                        .expand(&[rows, n])?
                        .with_view(fire_backend::materialize_contiguous)
                } else {
                    StorageBuffer::alloc_zeroed(dev, out_bytes)
                }
            })?;
            (buf, None, None, None, None)
        } else {
            no_grad(|| -> FireResult<_> {
                let src = if self.is_contiguous() {
                    self.clone()
                } else {
                    self.contiguous()?
                };
                let x_2d = src.reshape(&[rows, k])?;
                let w_2d = if weight.is_contiguous() {
                    weight.clone()
                } else {
                    weight.contiguous()?
                };
                let b_cast = match bias {
                    Some(b) => {
                        let b_typed = if b.dtype() == resolved_out {
                            b.clone()
                        } else {
                            b.to_dtype(resolved_out)?
                        };
                        Some(if b_typed.is_contiguous() {
                            b_typed
                        } else {
                            b_typed.contiguous()?
                        })
                    }
                    None => None,
                };

                let q = quantize_pair_e4m3(&x_2d, &w_2d, rows, k, n, need_w, need_x)?;
                let w_q_t = q.w_q.transpose(0, 1)?;
                let out_buf = scaled_mm_buf(
                    &q.in_q,
                    &w_q_t,
                    &q.in_inv,
                    &q.w_inv,
                    b_cast.as_ref(),
                    resolved_out,
                    true,
                )?;
                drop((q.in_q, w_q_t, q.w_q, b_cast, x_2d, w_2d, src));
                Ok((
                    out_buf,
                    q.in_t,
                    need_w.then_some(q.in_inv),
                    q.w_t,
                    need_x.then_some(q.w_inv),
                ))
            })?
        };

        let grad_fn: Option<Arc<dyn GradNode>> = if track_grad {
            let saved_in_t = in_t.as_ref().map(SavedTensor::save).transpose()?;
            let saved_in_inv = in_inv.as_ref().map(SavedTensor::save).transpose()?;
            let saved_w_t = w_t.as_ref().map(SavedTensor::save).transpose()?;
            let saved_w_inv = w_inv.as_ref().map(SavedTensor::save).transpose()?;
            drop((in_t, in_inv, w_t, w_inv));
            Some(Arc::new(Fp8LinearBackward {
                state: SavedSlot::new((
                    self.clone(),
                    weight.clone(),
                    bias.cloned(),
                    saved_in_t,
                    saved_in_inv,
                    saved_w_t,
                    saved_w_inv,
                )),
                x_ver,
                w_ver,
                rows,
                k,
                n,
                x_dims: self.shape().clone(),
                x_dtype: x_dt,
                w_dtype: w_dt,
                b_dtype: b_dt,
                has_bias: bias.is_some(),
            }))
        } else {
            drop((in_t, in_inv, w_t, w_inv));
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            resolved_out,
            grad_fn,
        ))
    }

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

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use crate::autograd::{inference_mode, no_grad};
    use crate::tensor::Tensor;

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let xf = f64::from(x);
            let yf = f64::from(y);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    struct MockCudaGuard {
        ordinal: usize,
    }

    impl MockCudaGuard {
        fn install(ordinal: usize) -> FireResult<Self> {
            let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
            let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
            Ok(Self { ordinal })
        }
    }

    impl Drop for MockCudaGuard {
        fn drop(&mut self) {
            let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
        }
    }

    #[test]
    fn fp8_linear_1d_2d_3d_bias_out_dtype_and_mixed_precision_cpu() -> FireResult<()> {
        let dev = Device::Cpu;
        let w_base = Tensor::deterministic_sin(&[16, 16], 2.0, 0.5, dev)?;
        let b_base = Tensor::deterministic_sin(&[16], 3.0, 0.3, dev)?;

        for (shape, seed) in [
            (&[16usize][..], 1.0f64),
            (&[4, 16][..], 4.0f64),
            (&[2, 3, 16][..], 5.0f64),
        ] {
            for with_bias in [false, true] {
                for out_dtype in [None, Some(DType::F32)] {
                    let x = Tensor::deterministic_sin(shape, seed, 0.6, dev)?
                        .to_dtype(DType::BF16)?
                        .detach()
                        .with_requires_grad(true);
                    let w = w_base.clone_tensor()?.with_requires_grad(true);
                    let b = b_base.clone_tensor()?.with_requires_grad(true);
                    let b_opt = with_bias.then_some(&b);

                    let y = x.fp8_linear(&w, b_opt, out_dtype)?;
                    let expected_out_dt = out_dtype.unwrap_or(DType::BF16);
                    assert_eq!(y.dtype(), expected_out_dt);
                    assert!(!y.is_view());
                    let mut exp_dims = shape[..shape.len() - 1].to_vec();
                    exp_dims.push(16);
                    assert_eq!(y.dims(), exp_dims.as_slice());

                    let g_seed = Tensor::deterministic_sin(y.dims(), 9.0, 0.4, dev)?
                        .to_dtype(expected_out_dt)?;
                    y.backward_with_grad(g_seed.clone())?;

                    let dx = x.grad().expect("dx");
                    let dw = w.grad().expect("dw");
                    assert_eq!(dx.dims(), shape);
                    assert_eq!(dx.dtype(), DType::BF16);
                    assert_eq!(dw.dims(), &[16, 16]);
                    assert_eq!(dw.dtype(), DType::F32);
                    if with_bias {
                        let db = b.grad().expect("db");
                        assert_eq!(db.dims(), &[16]);
                        assert_eq!(db.dtype(), DType::F32);
                    }

                    // Reference FP32 forward and analytical gradients for accuracy verification.
                    let x_ref = x.detach().to_dtype(DType::F32)?.with_requires_grad(true);
                    let w_ref = w.detach().clone_tensor()?.with_requires_grad(true);
                    let b_ref = b.detach().clone_tensor()?.with_requires_grad(true);
                    let mut y_ref = x_ref.matmul(&w_ref.transpose(0, 1)?)?;
                    if with_bias {
                        y_ref = y_ref.add(&b_ref)?;
                    }
                    y_ref.backward_with_grad(g_seed.to_dtype(DType::F32)?)?;

                    let dx_ref = x_ref.grad().unwrap().to_f32_vec()?;
                    let dw_ref = w_ref.grad().unwrap().to_f32_vec()?;
                    assert!(
                        cosine_sim(&y.to_f32_vec()?, &y_ref.to_f32_vec()?) >= 0.99,
                        "forward cosine mismatch for shape={shape:?} bias={with_bias} out={out_dtype:?}"
                    );
                    assert!(
                        cosine_sim(&dx.to_f32_vec()?, &dx_ref) >= 0.97,
                        "dx cosine mismatch for shape={shape:?} bias={with_bias}"
                    );
                    assert!(
                        cosine_sim(&dw.to_f32_vec()?, &dw_ref) >= 0.97,
                        "dw cosine mismatch for shape={shape:?} bias={with_bias}"
                    );
                    if with_bias {
                        assert_close(
                            "db",
                            &b.grad().unwrap().to_f32_vec()?,
                            &b_ref.grad().unwrap().to_f32_vec()?,
                            5e-2,
                        );
                    }
                }
            }
        }

        // Non-contiguous input and retain_graph=true double backward accumulation.
        let x_raw = Tensor::deterministic_sin(&[3, 2, 16], 7.0, 0.5, dev)?;
        let x_nc = x_raw.transpose(0, 1)?.detach().with_requires_grad(true);
        assert!(!x_nc.is_contiguous());
        let w = w_base.clone_tensor()?.with_requires_grad(true);
        let y = x_nc.fp8_linear(&w, None, None)?;
        let loss = y.sum_dims(&[], false)?;
        loss.backward_with_options(None, true, false)?;
        let dx1 = x_nc.grad().unwrap().to_f32_vec()?;
        let dw1 = w.grad().unwrap().to_f32_vec()?;
        loss.backward()?;
        let dx2 = x_nc.grad().unwrap().to_f32_vec()?;
        let dw2 = w.grad().unwrap().to_f32_vec()?;
        let exp_dx2: Vec<f32> = dx1.iter().map(|v| v * 2.0).collect();
        let exp_dw2: Vec<f32> = dw1.iter().map(|v| v * 2.0).collect();
        assert_close("retain_dx", &dx2, &exp_dx2, 1e-5);
        assert_close("retain_dw", &dw2, &exp_dw2, 1e-5);

        Ok(())
    }

    #[test]
    fn fp8_linear_partial_grad_empty_version_inference_and_vram_strip() -> FireResult<()> {
        let dev = Device::Cpu;
        let x0 = Tensor::deterministic_sin(&[3, 8], 1.0, 0.5, dev)?.to_dtype(DType::BF16)?;
        let w0 = Tensor::deterministic_sin(&[6, 8], 2.0, 0.5, dev)?;
        let b0 = Tensor::deterministic_sin(&[6], 3.0, 0.3, dev)?;

        // 1. Partial requires_grad combinations skip unused saved versions and grads.
        {
            let x = x0.detach().clone_tensor()?.with_requires_grad(true);
            let w = w0.detach().clone_tensor()?;
            let b = b0.detach().clone_tensor()?;
            let y = x.fp8_linear(&w, Some(&b), None)?;
            no_grad(|| x.fill_(1.0))?;
            y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
            assert!(x.grad().is_some());
            assert!(w.grad().is_none());
            assert!(b.grad().is_none());
        }
        {
            let x = x0.detach().clone_tensor()?;
            let w = w0.detach().clone_tensor()?.with_requires_grad(true);
            let b = b0.detach().clone_tensor()?;
            let y = x.fp8_linear(&w, Some(&b), None)?;
            no_grad(|| w.fill_(1.0))?;
            y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
            assert!(x.grad().is_none());
            assert!(w.grad().is_some());
            assert!(b.grad().is_none());
        }
        {
            let x = x0.detach().clone_tensor()?;
            let w = w0.detach().clone_tensor()?;
            let b = b0.detach().clone_tensor()?.with_requires_grad(true);
            let y = x.fp8_linear(&w, Some(&b), None)?;
            no_grad(|| -> FireResult<()> {
                x.fill_(1.0)?;
                w.fill_(1.0)?;
                Ok(())
            })?;
            y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
            assert!(x.grad().is_none());
            assert!(w.grad().is_none());
            assert_close(
                "bias_only_db",
                &b.grad().unwrap().to_f32_vec()?,
                &[3.0; 6],
                1e-4,
            );
        }

        // 2. Empty batch (rows == 0), N == 0, and K == 0 with bias.
        {
            let xe = Tensor::zeros(&[0, 8], DType::BF16, dev)?.with_requires_grad(true);
            let we = w0.detach().clone_tensor()?.with_requires_grad(true);
            let be = b0.detach().clone_tensor()?.with_requires_grad(true);
            let ye = xe.fp8_linear(&we, Some(&be), None)?;
            assert_eq!(ye.dims(), &[0, 6]);
            assert_eq!(ye.dtype(), DType::BF16);
            ye.backward_with_grad(Tensor::zeros(&[0, 6], DType::BF16, dev)?)?;
            assert_eq!(xe.grad().unwrap().dims(), &[0, 8]);
            assert_eq!(xe.grad().unwrap().dtype(), DType::BF16);
            assert_close(
                "empty_dw",
                &we.grad().unwrap().to_f32_vec()?,
                &[0.0; 48],
                0.0,
            );
            assert_close(
                "empty_db",
                &be.grad().unwrap().to_f32_vec()?,
                &[0.0; 6],
                0.0,
            );
        }
        {
            let xn0 = Tensor::deterministic_sin(&[2, 8], 1.0, 0.5, dev)?.with_requires_grad(true);
            let wn0 = Tensor::zeros(&[0, 8], DType::F32, dev)?.with_requires_grad(true);
            let bn0 = Tensor::zeros(&[0], DType::F32, dev)?.with_requires_grad(true);
            let yn0 = xn0.fp8_linear(&wn0, Some(&bn0), None)?;
            assert_eq!(yn0.dims(), &[2, 0]);
            yn0.backward_with_grad(Tensor::zeros(&[2, 0], DType::F32, dev)?)?;
            assert_close("n0_dx", &xn0.grad().unwrap().to_f32_vec()?, &[0.0; 16], 0.0);
            assert_eq!(wn0.grad().unwrap().dims(), &[0, 8]);
            assert_eq!(bn0.grad().unwrap().dims(), &[0]);
        }
        {
            let xk0 = Tensor::zeros(&[2, 0], DType::F32, dev)?.with_requires_grad(true);
            let wk0 = Tensor::zeros(&[4, 0], DType::F32, dev)?.with_requires_grad(true);
            let b_vals = [1.0, -2.0, 3.0, 4.0];
            let bk0 = Tensor::from_f32(&b_vals, &[4], dev)?.with_requires_grad(true);
            let yk0 = xk0.fp8_linear(&wk0, Some(&bk0), None)?;
            assert_close(
                "k0_bias_fwd",
                &yk0.to_f32_vec()?,
                &[1.0, -2.0, 3.0, 4.0, 1.0, -2.0, 3.0, 4.0],
                1e-6,
            );
            yk0.sum_dims(&[], false)?.backward()?;
            assert_eq!(xk0.grad().unwrap().dims(), &[2, 0]);
            assert_eq!(wk0.grad().unwrap().dims(), &[4, 0]);
            assert_close(
                "k0_bias_db",
                &bk0.grad().unwrap().to_f32_vec()?,
                &[2.0; 4],
                1e-6,
            );
        }

        // 3. VersionMismatch detection on in-place mutation of x or w.
        {
            let x = x0.detach().clone_tensor()?.with_requires_grad(true);
            let w = w0.detach().clone_tensor()?.with_requires_grad(true);
            let y = x.fp8_linear(&w, None, None)?;
            no_grad(|| x.fill_(0.25))?;
            let err = y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward();
            assert!(matches!(err, Err(FireError::VersionMismatch(_))));
        }
        {
            let x = x0.detach().clone_tensor()?.with_requires_grad(true);
            let w = w0.detach().clone_tensor()?.with_requires_grad(true);
            let y = x.fp8_linear(&w, None, None)?;
            no_grad(|| w.fill_(0.25))?;
            let err = y.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward();
            assert!(matches!(err, Err(FireError::VersionMismatch(_))));
        }

        // 4. inference_mode rejection when tracking grad, allowed inside inference_mode.
        let inf_x = inference_mode(|| Tensor::deterministic_sin(&[2, 8], 1.0, 0.5, dev))?;
        let w_req = w0.detach().clone_tensor()?.with_requires_grad(true);
        let inf_res = inf_x.fp8_linear(&w_req, None, None);
        assert!(matches!(inf_res, Err(FireError::InvalidArgument(_))));
        let y_inf = inference_mode(|| inf_x.fp8_linear(&w_req, None, None))?;
        assert!(!y_inf.requires_grad());
        assert!(!y_inf.has_grad_fn());

        // 5. Stripped x_edge frees upstream BF16 activation storage during forward.
        let x_leaf = x0.detach().clone_tensor()?.with_requires_grad(true);
        let one = Tensor::full_with_dtype(&[1], 0.1, DType::BF16, dev)?;
        let w_live = w0.detach().clone_tensor()?.with_requires_grad(true);
        let (loss, weak_mid) = {
            let x_mid = x_leaf.add(&one)?;
            let weak_mid = x_mid.storage().downgrade();
            let y = x_mid.fp8_linear(&w_live, None, None)?;
            (y.to_dtype(DType::F32)?.sum_dims(&[], false)?, weak_mid)
        };
        assert!(
            weak_mid.upgrade().is_none(),
            "Fp8LinearBackward must strip BF16 input edge storage"
        );
        loss.backward()?;
        assert!(x_leaf.grad().is_some());
        assert!(w_live.grad().is_some());

        // 6. Meta device dry-run forward + backward.
        let xm = Tensor::zeros(&[2, 8], DType::BF16, Device::Meta)?.with_requires_grad(true);
        let wm = Tensor::zeros(&[6, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
        let bm = Tensor::zeros(&[6], DType::F32, Device::Meta)?.with_requires_grad(true);
        let ym = xm.fp8_linear(&wm, Some(&bm), None)?;
        assert_eq!(ym.device(), Device::Meta);
        assert_eq!(ym.dims(), &[2, 6]);
        ym.backward_with_grad(Tensor::zeros(&[2, 6], DType::BF16, Device::Meta)?)?;
        assert_eq!(xm.grad().unwrap().dims(), &[2, 8]);
        assert_eq!(wm.grad().unwrap().dims(), &[6, 8]);
        assert_eq!(bm.grad().unwrap().dims(), &[6]);

        // 7. Validation errors.
        let x0d = Tensor::full(&[], 1.0, dev)?;
        let res_0d = x0d.fp8_linear(&w_req, None, None);
        assert!(matches!(res_0d, Err(FireError::ShapeMismatch(_))));
        let res_dt = x0.fp8_linear(&w0, None, Some(DType::F64));
        assert!(matches!(res_dt, Err(FireError::DTypeMismatch(_))));
        Ok(())
    }

    #[test]
    fn fp8_linear_mock_cuda_parity_vs_cpu() -> FireResult<()> {
        let _guard = MockCudaGuard::install(891)?;
        let cuda = Device::Cuda(891);
        let cpu = Device::Cpu;

        let w_cpu_base = Tensor::deterministic_sin(&[16, 16], 2.0, 0.4, cpu)?;
        let b_cpu_base = Tensor::deterministic_sin(&[16], 3.0, 0.25, cpu)?;

        for (shape, out_dtype) in [
            (&[16usize][..], None),
            (&[4, 16][..], None),
            (&[2, 3, 16][..], Some(DType::F32)),
        ] {
            let x_c = Tensor::deterministic_sin(shape, 1.5, 0.6, cpu)?
                .to_dtype(DType::BF16)?
                .detach()
                .with_requires_grad(true);
            let w_c = w_cpu_base.clone_tensor()?.with_requires_grad(true);
            let b_c = b_cpu_base.clone_tensor()?.with_requires_grad(true);

            let x_g = x_c.detach().to_device(cuda)?.with_requires_grad(true);
            let w_g = w_c.detach().to_device(cuda)?.with_requires_grad(true);
            let b_g = b_c.detach().to_device(cuda)?.with_requires_grad(true);

            let y_c = x_c.fp8_linear(&w_c, Some(&b_c), out_dtype)?;
            let y_g = x_g.fp8_linear(&w_g, Some(&b_g), out_dtype)?;
            assert_eq!(y_g.dims(), y_c.dims());
            assert_eq!(y_g.dtype(), y_c.dtype());
            assert_close("cuda_fwd", &y_g.to_f32_vec()?, &y_c.to_f32_vec()?, 2e-2);

            let g_c =
                Tensor::deterministic_sin(y_c.dims(), 8.0, 0.5, cpu)?.to_dtype(y_c.dtype())?;
            let g_g = g_c.to_device(cuda)?;
            y_c.backward_with_grad(g_c)?;
            y_g.backward_with_grad(g_g)?;

            assert_eq!(x_g.grad().unwrap().dtype(), DType::BF16);
            assert_eq!(w_g.grad().unwrap().dtype(), DType::F32);
            assert_eq!(b_g.grad().unwrap().dtype(), DType::F32);
            assert_close(
                "cuda_dx",
                &x_g.grad().unwrap().to_f32_vec()?,
                &x_c.grad().unwrap().to_f32_vec()?,
                2e-2,
            );
            assert_close(
                "cuda_dw",
                &w_g.grad().unwrap().to_f32_vec()?,
                &w_c.grad().unwrap().to_f32_vec()?,
                5e-3,
            );
            assert_close(
                "cuda_db",
                &b_g.grad().unwrap().to_f32_vec()?,
                &b_c.grad().unwrap().to_f32_vec()?,
                2e-2,
            );
        }

        // Partial requires_grad (x-only and w-only) and empty batch on mock CUDA.
        let x_only = Tensor::deterministic_sin(&[4, 16], 6.0, 0.5, cpu)?
            .to_dtype(DType::BF16)?
            .to_device(cuda)?
            .detach()
            .with_requires_grad(true);
        let w_frozen = w_cpu_base.to_device(cuda)?.detach();
        let y_xo = x_only.fp8_linear(&w_frozen, None, None)?;
        y_xo.to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(x_only.grad().is_some());
        assert!(w_frozen.grad().is_none());

        let x_frozen = x_only.detach();
        let w_only = w_cpu_base
            .to_device(cuda)?
            .detach()
            .with_requires_grad(true);
        let y_wo = x_frozen.fp8_linear(&w_only, None, None)?;
        y_wo.to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .backward()?;
        assert!(x_frozen.grad().is_none());
        assert!(w_only.grad().is_some());

        let x_emp = Tensor::zeros(&[0, 16], DType::BF16, cuda)?.with_requires_grad(true);
        let w_emp = w_cpu_base
            .to_device(cuda)?
            .detach()
            .with_requires_grad(true);
        let y_emp = x_emp.fp8_linear(&w_emp, None, None)?;
        assert_eq!(y_emp.dims(), &[0, 16]);
        y_emp.backward_with_grad(Tensor::zeros(&[0, 16], DType::BF16, cuda)?)?;
        assert_eq!(x_emp.grad().unwrap().dims(), &[0, 16]);
        assert_close(
            "cuda_empty_dw",
            &w_emp.grad().unwrap().to_f32_vec()?,
            &[0.0; 256],
            0.0,
        );

        Ok(())
    }

    #[test]
    fn fp8_qkv_linear_mha_gqa_partial_outputs_and_mock_cuda_parity() -> FireResult<()> {
        let _guard = MockCudaGuard::install(892)?;
        let cuda = Device::Cuda(892);
        let cpu = Device::Cpu;

        // 1. MHA (16, 16, 16) and GQA (16, 8, 8) across all 3 outputs, Q-only, and Q+V on CPU vs CUDA.
        for (dq, dk, dv, shape) in [
            (16usize, 16usize, 16usize, &[2usize, 4, 16][..]),
            (16usize, 8usize, 8usize, &[3usize, 16][..]),
            (16usize, 8usize, 8usize, &[16usize][..]),
        ] {
            let x_base = Tensor::deterministic_sin(shape, 1.0, 0.6, cpu)?.to_dtype(DType::BF16)?;
            let wq_base = Tensor::deterministic_sin(&[dq, 16], 2.0, 0.4, cpu)?;
            let wk_base = Tensor::deterministic_sin(&[dk, 16], 3.0, 0.4, cpu)?;
            let wv_base = Tensor::deterministic_sin(&[dv, 16], 4.0, 0.4, cpu)?;

            for mode in ["all", "q_only", "q_and_v"] {
                let x_c = x_base.detach().clone_tensor()?.with_requires_grad(true);
                let wq_c = wq_base.detach().clone_tensor()?.with_requires_grad(true);
                let wk_c = wk_base.detach().clone_tensor()?.with_requires_grad(true);
                let wv_c = wv_base.detach().clone_tensor()?.with_requires_grad(true);

                let x_g = x_base.detach().to_device(cuda)?.with_requires_grad(true);
                let wq_g = wq_base.detach().to_device(cuda)?.with_requires_grad(true);
                let wk_g = wk_base.detach().to_device(cuda)?.with_requires_grad(true);
                let wv_g = wv_base.detach().to_device(cuda)?.with_requires_grad(true);

                let (qc, kc, vc) = x_c.fp8_qkv_linear(&wq_c, &wk_c, &wv_c)?;
                let (qg, kg, vg) = x_g.fp8_qkv_linear(&wq_g, &wk_g, &wv_g)?;

                assert_eq!(qg.dims(), qc.dims());
                assert_eq!(kg.dims(), kc.dims());
                assert_eq!(vg.dims(), vc.dims());
                assert_close("qkv_q", &qg.to_f32_vec()?, &qc.to_f32_vec()?, 2e-2);
                assert_close("qkv_k", &kg.to_f32_vec()?, &kc.to_f32_vec()?, 2e-2);
                assert_close("qkv_v", &vg.to_f32_vec()?, &vc.to_f32_vec()?, 2e-2);

                let sq_c = Tensor::deterministic_sin(qc.dims(), 10.0, 0.4, cpu)?;
                let sk_c = Tensor::deterministic_sin(kc.dims(), 11.0, 0.4, cpu)?;
                let sv_c = Tensor::deterministic_sin(vc.dims(), 12.0, 0.4, cpu)?;
                let sq_g = sq_c.to_device(cuda)?;
                let sk_g = sk_c.to_device(cuda)?;
                let sv_g = sv_c.to_device(cuda)?;

                let (loss_c, loss_g) = match mode {
                    "all" => (
                        qc.to_dtype(DType::F32)?
                            .mul(&sq_c)?
                            .sum_dims(&[], false)?
                            .add(&kc.to_dtype(DType::F32)?.mul(&sk_c)?.sum_dims(&[], false)?)?
                            .add(&vc.to_dtype(DType::F32)?.mul(&sv_c)?.sum_dims(&[], false)?)?,
                        qg.to_dtype(DType::F32)?
                            .mul(&sq_g)?
                            .sum_dims(&[], false)?
                            .add(&kg.to_dtype(DType::F32)?.mul(&sk_g)?.sum_dims(&[], false)?)?
                            .add(&vg.to_dtype(DType::F32)?.mul(&sv_g)?.sum_dims(&[], false)?)?,
                    ),
                    "q_only" => {
                        // Mutating unused w_k must not fail version check when only Q is used.
                        no_grad(|| -> FireResult<()> {
                            wk_c.fill_(0.5)?;
                            wk_g.fill_(0.5)?;
                            Ok(())
                        })?;
                        (
                            qc.to_dtype(DType::F32)?.mul(&sq_c)?.sum_dims(&[], false)?,
                            qg.to_dtype(DType::F32)?.mul(&sq_g)?.sum_dims(&[], false)?,
                        )
                    }
                    _ => (
                        qc.to_dtype(DType::F32)?
                            .mul(&sq_c)?
                            .sum_dims(&[], false)?
                            .add(&vc.to_dtype(DType::F32)?.mul(&sv_c)?.sum_dims(&[], false)?)?,
                        qg.to_dtype(DType::F32)?
                            .mul(&sq_g)?
                            .sum_dims(&[], false)?
                            .add(&vg.to_dtype(DType::F32)?.mul(&sv_g)?.sum_dims(&[], false)?)?,
                    ),
                };

                loss_c.backward()?;
                loss_g.backward()?;

                assert_eq!(x_g.grad().unwrap().dtype(), DType::BF16);
                assert_close(
                    "qkv_dx",
                    &x_g.grad().unwrap().to_f32_vec()?,
                    &x_c.grad().unwrap().to_f32_vec()?,
                    3e-2,
                );
                assert_eq!(wq_g.grad().unwrap().dtype(), DType::F32);
                assert_close(
                    "qkv_dwq",
                    &wq_g.grad().unwrap().to_f32_vec()?,
                    &wq_c.grad().unwrap().to_f32_vec()?,
                    5e-3,
                );

                match mode {
                    "all" => {
                        assert_close(
                            "qkv_dwk",
                            &wk_g.grad().unwrap().to_f32_vec()?,
                            &wk_c.grad().unwrap().to_f32_vec()?,
                            5e-3,
                        );
                        assert_close(
                            "qkv_dwv",
                            &wv_g.grad().unwrap().to_f32_vec()?,
                            &wv_c.grad().unwrap().to_f32_vec()?,
                            5e-3,
                        );
                    }
                    "q_only" => {
                        assert!(wk_c.grad().is_none() && wk_g.grad().is_none());
                        assert!(wv_c.grad().is_none() && wv_g.grad().is_none());
                    }
                    _ => {
                        assert!(wk_c.grad().is_none() && wk_g.grad().is_none());
                        assert_close(
                            "qkv_dwv_qv",
                            &wv_g.grad().unwrap().to_f32_vec()?,
                            &wv_c.grad().unwrap().to_f32_vec()?,
                            5e-3,
                        );
                    }
                }
            }
        }

        // 2. Partial weight requires_grad (x frozen, only w_q requires grad).
        let xf = Tensor::deterministic_sin(&[2, 16], 5.0, 0.5, cpu)?
            .to_dtype(DType::BF16)?
            .to_device(cuda)?
            .detach();
        let wqf = Tensor::deterministic_sin(&[16, 16], 6.0, 0.4, cpu)?
            .to_device(cuda)?
            .detach()
            .with_requires_grad(true);
        let wkf = Tensor::deterministic_sin(&[8, 16], 7.0, 0.4, cpu)?
            .to_device(cuda)?
            .detach();
        let wvf = Tensor::deterministic_sin(&[8, 16], 8.0, 0.4, cpu)?
            .to_device(cuda)?
            .detach();
        let (qf, kf, vf) = xf.fp8_qkv_linear(&wqf, &wkf, &wvf)?;
        assert!(qf.requires_grad());
        assert!(!kf.requires_grad());
        assert!(!vf.requires_grad());
        qf.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
        assert!(wqf.grad().is_some());
        assert!(wkf.grad().is_none());
        assert!(wvf.grad().is_none());

        // 3. Zero-copy contiguous packed QKV weight slices + VersionMismatch + VRAM stripping.
        let w_packed = Tensor::deterministic_sin(&[32, 16], 9.0, 0.4, cpu)?;
        let wq_p = w_packed.narrow(0, 0, 16)?.detach().with_requires_grad(true);
        let wk_p = w_packed.narrow(0, 16, 8)?.detach().with_requires_grad(true);
        let wv_p = w_packed.narrow(0, 24, 8)?.detach().with_requires_grad(true);
        let x_leaf = Tensor::deterministic_sin(&[2, 16], 1.0, 0.5, cpu)?
            .to_dtype(DType::BF16)?
            .detach()
            .with_requires_grad(true);
        let one = Tensor::full_with_dtype(&[1], 0.1, DType::BF16, cpu)?;
        let (loss_p, weak_x) = {
            let x_mid = x_leaf.add(&one)?;
            let weak_x = x_mid.storage().downgrade();
            let (qp, kp, vp) = x_mid.fp8_qkv_linear(&wq_p, &wk_p, &wv_p)?;
            let l = qp
                .to_dtype(DType::F32)?
                .sum_dims(&[], false)?
                .add(&kp.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
                .add(&vp.to_dtype(DType::F32)?.sum_dims(&[], false)?)?;
            (l, weak_x)
        };
        assert!(
            weak_x.upgrade().is_none(),
            "Fp8QkvLinearBackward must strip BF16 input edge storage"
        );
        loss_p.backward()?;
        assert!(x_leaf.grad().is_some());
        assert!(wq_p.grad().is_some());
        assert!(wk_p.grad().is_some());
        assert!(wv_p.grad().is_some());

        // 4. VersionMismatch on mutated active weight and inference_mode rejection.
        let xv = Tensor::deterministic_sin(&[2, 16], 2.0, 0.5, cpu)?
            .to_dtype(DType::BF16)?
            .detach()
            .with_requires_grad(true);
        let wqv = Tensor::deterministic_sin(&[8, 16], 3.0, 0.4, cpu)?.with_requires_grad(true);
        let wkv = Tensor::deterministic_sin(&[8, 16], 4.0, 0.4, cpu)?.with_requires_grad(true);
        let wvv = Tensor::deterministic_sin(&[8, 16], 5.0, 0.4, cpu)?.with_requires_grad(true);
        let (qv, _, _) = xv.fp8_qkv_linear(&wqv, &wkv, &wvv)?;
        no_grad(|| wqv.fill_(0.0))?;
        assert!(matches!(
            qv.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward(),
            Err(FireError::VersionMismatch(_))
        ));

        let inf_x = inference_mode(|| Tensor::deterministic_sin(&[2, 16], 1.0, 0.5, cpu))?;
        let inf_qkv = inf_x.fp8_qkv_linear(&wqv, &wkv, &wvv);
        assert!(matches!(inf_qkv, Err(FireError::InvalidArgument(_))));

        // 5. Empty batch (rows == 0) forward + backward on CPU and mock CUDA.
        for dev in [cpu, cuda] {
            let xe = Tensor::zeros(&[0, 16], DType::BF16, dev)?.with_requires_grad(true);
            let wqe = Tensor::deterministic_sin(&[16, 16], 2.0, 0.4, cpu)?
                .to_device(dev)?
                .detach()
                .with_requires_grad(true);
            let wke = Tensor::deterministic_sin(&[8, 16], 3.0, 0.4, cpu)?
                .to_device(dev)?
                .detach()
                .with_requires_grad(true);
            let wve = Tensor::deterministic_sin(&[8, 16], 4.0, 0.4, cpu)?
                .to_device(dev)?
                .detach()
                .with_requires_grad(true);
            let (qe, ke, ve) = xe.fp8_qkv_linear(&wqe, &wke, &wve)?;
            assert_eq!(qe.dims(), &[0, 16]);
            assert_eq!(ke.dims(), &[0, 8]);
            assert_eq!(ve.dims(), &[0, 8]);
            qe.backward_with_grad(Tensor::zeros(&[0, 16], DType::BF16, dev)?)?;
            assert_eq!(xe.grad().unwrap().dims(), &[0, 16]);
            assert_close(
                "qkv_empty_dwq",
                &wqe.grad().unwrap().to_f32_vec()?,
                &[0.0; 256],
                0.0,
            );
            assert!(wke.grad().is_none());
            assert!(wve.grad().is_none());
        }

        Ok(())
    }

    #[test]
    fn fp8_linear_f16_bias_grad_high_precision_no_overflow() -> FireResult<()> {
        let dev = Device::Cpu;
        let w = Tensor::deterministic_sin(&[4, 4], 2.0, 0.25, dev)?;

        // 2D [4096, 4] and 3D [64, 64, 4] F16 grad_output = 20.0 -> sum = 81920.0 > F16::MAX.
        for shape in [&[4096usize, 4][..], &[64usize, 64, 4][..]] {
            let x = Tensor::deterministic_sin(shape, 1.0, 0.25, dev)?
                .to_dtype(DType::F16)?
                .detach();
            let b = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
            let y = x.fp8_linear(&w, Some(&b), None)?;
            assert_eq!(y.dtype(), DType::F16);

            let go = Tensor::full_with_dtype(shape, 20.0, DType::F16, dev)?;
            y.backward_with_grad(go)?;

            let db = b.grad().expect("db");
            assert_eq!(db.dtype(), DType::F32);
            assert_eq!(db.dims(), &[4]);
            let vals = db.to_f32_vec()?;
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "bias grad overflowed for shape={shape:?}: {vals:?}"
            );
            assert_close("f16_f32_bias_grad", &vals, &[81920.0; 4], 0.0);
        }

        // 1D [4] F16 input with F32 bias hits the direct rank-1 cast path.
        let x1 = Tensor::deterministic_sin(&[4], 4.0, 0.25, dev)?
            .to_dtype(DType::F16)?
            .detach();
        let b1 = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
        let y1 = x1.fp8_linear(&w, Some(&b1), None)?;
        y1.backward_with_grad(Tensor::full_with_dtype(&[4], 20.0, DType::F16, dev)?)?;
        let db1 = b1.grad().expect("db1");
        assert_eq!(db1.dtype(), DType::F32);
        assert_close("f16_f32_bias_1d", &db1.to_f32_vec()?, &[20.0; 4], 0.0);

        // Wide grad_output (F32) with narrower BF16 bias and non-contiguous 3D grad_output.
        let x3 = Tensor::deterministic_sin(&[64, 64, 4], 3.0, 0.25, dev)?
            .to_dtype(DType::BF16)?
            .detach();
        let b_bf16 = Tensor::zeros(&[4], DType::BF16, dev)?.with_requires_grad(true);
        let y_f32 = x3.fp8_linear(&w, Some(&b_bf16), Some(DType::F32))?;
        assert_eq!(y_f32.dtype(), DType::F32);
        let go_f32 = Tensor::full_with_dtype(&[64, 64, 4], 20.0, DType::F32, dev)?;
        let go_nc = go_f32.transpose(0, 1)?;
        assert!(!go_nc.is_contiguous());
        y_f32.backward_with_grad(go_nc)?;
        let db_bf16 = b_bf16.grad().expect("db_bf16");
        assert_eq!(db_bf16.dtype(), DType::BF16);
        assert_close(
            "f32_bf16_bias_grad",
            &db_bf16.to_f32_vec()?,
            &[81920.0; 4],
            0.0,
        );

        // Empty batch (rows == 0) with F16 output and F32 bias returns exact F32 zeros.
        let x_empty = Tensor::zeros(&[0, 4], DType::F16, dev)?;
        let b_empty = Tensor::zeros(&[4], DType::F32, dev)?.with_requires_grad(true);
        let y_empty = x_empty.fp8_linear(&w, Some(&b_empty), None)?;
        y_empty.backward_with_grad(Tensor::zeros(&[0, 4], DType::F16, dev)?)?;
        let db_empty = b_empty.grad().expect("db_empty");
        assert_eq!(db_empty.dtype(), DType::F32);
        assert_close(
            "empty_f32_bias_grad",
            &db_empty.to_f32_vec()?,
            &[0.0; 4],
            0.0,
        );

        Ok(())
    }

    #[test]
    fn fp8_qkv_linear_release_input_to_meta_with_frozen_weights_backward() -> FireResult<()> {
        let _guard = MockCudaGuard::install(893)?;
        let cuda = Device::Cuda(893);
        let cpu = Device::Cpu;

        let x_base = Tensor::deterministic_sin(&[3, 16], 1.5, 0.5, cpu)?.to_dtype(DType::BF16)?;
        let wq_base = Tensor::deterministic_sin(&[16, 16], 2.5, 0.4, cpu)?;
        let wk_base = Tensor::deterministic_sin(&[8, 16], 3.5, 0.4, cpu)?;
        let wv_base = Tensor::deterministic_sin(&[8, 16], 4.5, 0.4, cpu)?;
        let gq_base = Tensor::deterministic_sin(&[3, 16], 5.5, 0.4, cpu)?.to_dtype(DType::BF16)?;
        let gk_base = Tensor::deterministic_sin(&[3, 8], 6.5, 0.4, cpu)?.to_dtype(DType::BF16)?;
        let gv_base = Tensor::deterministic_sin(&[3, 8], 7.5, 0.4, cpu)?.to_dtype(DType::BF16)?;

        for dev in [cpu, cuda] {
            let wq = wq_base.detach().to_device(dev)?;
            let wk = wk_base.detach().to_device(dev)?;
            let wv = wv_base.detach().to_device(dev)?;
            let gq = gq_base.to_device(dev)?;
            let gk = gk_base.to_device(dev)?;
            let gv = gv_base.to_device(dev)?;
            let gq_f32 = gq.to_dtype(DType::F32)?;
            let gk_f32 = gk.to_dtype(DType::F32)?;
            let gv_f32 = gv.to_dtype(DType::F32)?;

            // Partial output (Q-only) backward after releasing x to Meta must not DeviceMismatch.
            let x_ref = x_base
                .detach()
                .to_device(dev)?
                .clone_tensor()?
                .with_requires_grad(true);
            let (q_ref, _, _) = x_ref.fp8_qkv_linear(&wq, &wk, &wv)?;
            q_ref.backward_with_grad(gq.clone())?;
            let dx_ref_q = x_ref.grad().expect("dx_ref_q").to_f32_vec()?;

            let x_q = x_base
                .detach()
                .to_device(dev)?
                .clone_tensor()?
                .with_requires_grad(true);
            let (q_rel, _, _) = x_q.fp8_qkv_linear(&wq, &wk, &wv)?;
            x_q.release_to_meta_()?;
            assert_eq!(x_q.device(), Device::Meta);
            q_rel.backward_with_grad(gq.clone())?;
            let dx_q = x_q.grad().expect("dx_q");
            assert_eq!(dx_q.device(), dev);
            assert_eq!(dx_q.dims(), &[3, 16]);
            assert_eq!(dx_q.dtype(), DType::BF16);
            assert_close(
                "qkv_meta_release_q_only",
                &dx_q.to_f32_vec()?,
                &dx_ref_q,
                1e-5,
            );
            assert!(wq.grad().is_none() && wk.grad().is_none() && wv.grad().is_none());

            // Full (Q, K, V) backward after releasing x to Meta also matches reference.
            let x_ref_all = x_base
                .detach()
                .to_device(dev)?
                .clone_tensor()?
                .with_requires_grad(true);
            let (qa_r, ka_r, va_r) = x_ref_all.fp8_qkv_linear(&wq, &wk, &wv)?;
            let loss_ref = qa_r
                .to_dtype(DType::F32)?
                .mul(&gq_f32)?
                .sum_dims(&[], false)?
                .add(
                    &ka_r
                        .to_dtype(DType::F32)?
                        .mul(&gk_f32)?
                        .sum_dims(&[], false)?,
                )?
                .add(
                    &va_r
                        .to_dtype(DType::F32)?
                        .mul(&gv_f32)?
                        .sum_dims(&[], false)?,
                )?;
            loss_ref.backward()?;
            let dx_ref_all = x_ref_all.grad().expect("dx_ref_all").to_f32_vec()?;

            let x_all = x_base
                .detach()
                .to_device(dev)?
                .clone_tensor()?
                .with_requires_grad(true);
            let (qa, ka, va) = x_all.fp8_qkv_linear(&wq, &wk, &wv)?;
            x_all.release_to_meta_()?;
            assert_eq!(x_all.device(), Device::Meta);
            let loss_rel = qa
                .to_dtype(DType::F32)?
                .mul(&gq_f32)?
                .sum_dims(&[], false)?
                .add(
                    &ka.to_dtype(DType::F32)?
                        .mul(&gk_f32)?
                        .sum_dims(&[], false)?,
                )?
                .add(
                    &va.to_dtype(DType::F32)?
                        .mul(&gv_f32)?
                        .sum_dims(&[], false)?,
                )?;
            loss_rel.backward()?;
            let dx_all = x_all.grad().expect("dx_all");
            assert_eq!(dx_all.device(), dev);
            assert_close(
                "qkv_meta_release_all",
                &dx_all.to_f32_vec()?,
                &dx_ref_all,
                1e-5,
            );

            // Empty batch (rows == 0) after releasing x to Meta keeps dx on dev.
            let x_emp = Tensor::zeros(&[0, 16], DType::BF16, dev)?.with_requires_grad(true);
            let (qe, _, _) = x_emp.fp8_qkv_linear(&wq, &wk, &wv)?;
            x_emp.release_to_meta_()?;
            assert_eq!(x_emp.device(), Device::Meta);
            qe.backward_with_grad(Tensor::zeros(&[0, 16], DType::BF16, dev)?)?;
            let dx_emp = x_emp.grad().expect("dx_emp");
            assert_eq!(dx_emp.device(), dev);
            assert_eq!(dx_emp.dims(), &[0, 16]);
        }

        Ok(())
    }
}
