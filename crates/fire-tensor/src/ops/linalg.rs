//! Differentiable N-D broadcasting matrix multiplication (`matmul`), fused `addmm`, and 1D `outer`.

use std::sync::{Arc, Weak};

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, next_multi_output_group_id, no_grad, reduce_grad_to_shape, GradNode,
    SavedSlot, SavedTensor,
};
use crate::ops::amp::autocast_low_precision;
use crate::ops::linalg_complex::reduce_complex_grad_to_shape;
use crate::ops::{
    scalar_const_f64_like, scalar_const_like, validate_float_dtype, validate_same_device,
    validate_same_dtype,
};
use crate::tensor::Tensor;

struct MatmulBackward {
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
}

impl MatmulBackward {
    fn saved(a: &Tensor, b: &Tensor) -> FireResult<Self> {
        let saved_a = b
            .requires_grad()
            .then(|| SavedTensor::save(a))
            .transpose()?;
        let saved_b = a
            .requires_grad()
            .then(|| SavedTensor::save(b))
            .transpose()?;
        Ok(Self {
            state: SavedSlot::new((a.clone(), b.clone(), saved_a, saved_b)),
        })
    }
}

fn require_saved<'a>(saved: &'a Option<SavedTensor>, label: &str) -> FireResult<&'a Tensor> {
    saved
        .as_ref()
        .ok_or_else(|| FireError::BackendError(format!("Missing saved {label} in MatmulBackward")))?
        .check_and_get()
}

impl GradNode for MatmulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        // Backward GEMMs use the original operand precision.
        let half_grad;
        let grad_output =
            if matches!(a.dtype(), DType::F16 | DType::BF16) && grad_output.dtype() == DType::F32 {
                half_grad = grad_output.to_dtype(a.dtype())?;
                &half_grad
            } else {
                grad_output
            };
        let ra = a.rank();
        let rb = b.rank();
        let need_a = a.requires_grad();
        let need_b = b.requires_grad();

        if a.dtype().is_complex() {
            return match (ra, rb) {
                (1, 1) => {
                    let ga = if need_a {
                        Some(require_saved(&saved_b, "rhs")?.conj()?.mul(grad_output)?)
                    } else {
                        None
                    };
                    let gb = if need_b {
                        Some(require_saved(&saved_a, "lhs")?.conj()?.mul(grad_output)?)
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                }
                (1, 2) => {
                    let ga = if need_a {
                        let b_val = require_saved(&saved_b, "rhs")?;
                        Some(
                            b_val
                                .conj()?
                                .matmul(&grad_output.unsqueeze(-1)?)?
                                .squeeze_dim(-1)?,
                        )
                    } else {
                        None
                    };
                    let gb = if need_b {
                        let a_val = require_saved(&saved_a, "lhs")?;
                        Some(
                            a_val
                                .conj()?
                                .unsqueeze(-1)?
                                .matmul(&grad_output.unsqueeze(0)?)?,
                        )
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                }
                (2, 1) => {
                    let ga = if need_a {
                        let b_val = require_saved(&saved_b, "rhs")?;
                        Some(
                            grad_output
                                .unsqueeze(-1)?
                                .matmul(&b_val.conj()?.unsqueeze(0)?)?,
                        )
                    } else {
                        None
                    };
                    let gb = if need_b {
                        let a_val = require_saved(&saved_a, "lhs")?;
                        Some(
                            a_val
                                .conj()?
                                .transpose(0, 1)?
                                .matmul(&grad_output.unsqueeze(-1)?)?
                                .squeeze_dim(-1)?,
                        )
                    } else {
                        None
                    };
                    Ok(vec![ga, gb])
                }
                _ => {
                    let go_p = if ra == 1 {
                        grad_output.unsqueeze(-2)?
                    } else if rb == 1 {
                        grad_output.unsqueeze(-1)?
                    } else {
                        grad_output.clone()
                    };

                    let ga = if need_a {
                        let b_val = require_saved(&saved_b, "rhs")?;
                        let b_p = if rb == 1 {
                            b_val.unsqueeze(-1)?
                        } else {
                            b_val.clone()
                        };
                        let da_full = go_p.matmul(&b_p.conj()?.transpose(-2, -1)?)?;
                        let target_a = if ra == 1 {
                            Shape::new(&[1, a.dims()[0]])
                        } else {
                            a.shape().clone()
                        };
                        let da_reduced = reduce_complex_grad_to_shape(&da_full, &target_a)?;
                        Some(if ra == 1 {
                            da_reduced.squeeze_dim(-2)?
                        } else {
                            da_reduced
                        })
                    } else {
                        None
                    };

                    let gb = if need_b {
                        let a_val = require_saved(&saved_a, "lhs")?;
                        let a_p = if ra == 1 {
                            a_val.unsqueeze(0)?
                        } else {
                            a_val.clone()
                        };
                        let db_full = a_p.conj()?.transpose(-2, -1)?.matmul(&go_p)?;
                        let target_b = if rb == 1 {
                            Shape::new(&[b.dims()[0], 1])
                        } else {
                            b.shape().clone()
                        };
                        let db_reduced = reduce_complex_grad_to_shape(&db_full, &target_b)?;
                        Some(if rb == 1 {
                            db_reduced.squeeze_dim(-1)?
                        } else {
                            db_reduced
                        })
                    } else {
                        None
                    };

                    Ok(vec![ga, gb])
                }
            };
        }

        match (ra, rb) {
            (1, 1) => {
                let ga = if need_a {
                    Some(require_saved(&saved_b, "rhs")?.mul(grad_output)?)
                } else {
                    None
                };
                let gb = if need_b {
                    Some(require_saved(&saved_a, "lhs")?.mul(grad_output)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }
            (1, 2) => {
                let ga = if need_a {
                    let b_val = require_saved(&saved_b, "rhs")?;
                    Some(b_val.matmul(&grad_output.unsqueeze(-1)?)?.squeeze_dim(-1)?)
                } else {
                    None
                };
                let gb = if need_b {
                    let a_val = require_saved(&saved_a, "lhs")?;
                    Some(a_val.outer(grad_output)?)
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }
            (2, 1) => {
                let ga = if need_a {
                    let b_val = require_saved(&saved_b, "rhs")?;
                    Some(grad_output.outer(b_val)?)
                } else {
                    None
                };
                let gb = if need_b {
                    let a_val = require_saved(&saved_a, "lhs")?;
                    Some(
                        a_val
                            .transpose(0, 1)?
                            .matmul(&grad_output.unsqueeze(-1)?)?
                            .squeeze_dim(-1)?,
                    )
                } else {
                    None
                };
                Ok(vec![ga, gb])
            }
            _ => {
                // General N-D case: promote 1D operands to 2D, run batched matmul, reduce
                // broadcasted batch axes back to the promoted operand shape, then squeeze.
                let go_p = if ra == 1 {
                    grad_output.unsqueeze(-2)?
                } else if rb == 1 {
                    grad_output.unsqueeze(-1)?
                } else {
                    grad_output.clone()
                };

                let ga = if need_a {
                    let b_val = require_saved(&saved_b, "rhs")?;
                    let b_p = if rb == 1 {
                        b_val.unsqueeze(-1)?
                    } else {
                        b_val.clone()
                    };
                    let da_full = go_p.matmul(&b_p.transpose(-2, -1)?)?;
                    let target_a = if ra == 1 {
                        Shape::new(&[1, a.dims()[0]])
                    } else {
                        a.shape().clone()
                    };
                    let da_reduced = reduce_grad_to_shape(&da_full, &target_a)?;
                    Some(if ra == 1 {
                        da_reduced.squeeze_dim(-2)?
                    } else {
                        da_reduced
                    })
                } else {
                    None
                };

                let gb = if !need_b {
                    None
                } else if ra > 2
                    && rb == 2
                    && matches!(a.device(), Device::Cuda(_))
                    && matches!(a.dtype(), DType::F16 | DType::F32 | DType::BF16)
                    && a.is_contiguous()
                    && go_p.is_contiguous()
                    && a.numel() > 0
                    && go_p.numel() > 0
                    && !is_grad_enabled()
                {
                    // Shared projection: contract all tokens at once instead of creating
                    // [..., K, N] gradients and summing the leading batch dimensions.
                    // Views preserve nonzero storage offsets. Leave higher-order AD on
                    // the general path to retain the original differentiable graph.
                    let x = require_saved(&saved_a, "lhs")?;
                    let (k, n) = (b.dims()[0], b.dims()[1]);
                    let tokens = x.numel() / k;
                    let x2 = x.view(&[tokens, k])?;
                    let dy = go_p.view(&[tokens, n])?;
                    let dw = if b.strides().as_slice() == [1, k] {
                        // Linear uses W.T. Produce [N,K] so the transpose adjoint
                        // hands the optimizer contiguous storage without a pack.
                        dy.transpose(0, 1)?.matmul(&x2)?.transpose(0, 1)?
                    } else {
                        x2.transpose(0, 1)?.matmul(&dy)?
                    };
                    Some(dw)
                } else {
                    let a_val = require_saved(&saved_a, "lhs")?;
                    let a_p = if ra == 1 {
                        a_val.unsqueeze(0)?
                    } else {
                        a_val.clone()
                    };
                    let db_full = a_p.transpose(-2, -1)?.matmul(&go_p)?;
                    let target_b = if rb == 1 {
                        Shape::new(&[b.dims()[0], 1])
                    } else {
                        b.shape().clone()
                    };
                    let db_reduced = reduce_grad_to_shape(&db_full, &target_b)?;
                    Some(if rb == 1 {
                        db_reduced.squeeze_dim(-1)?
                    } else {
                        db_reduced
                    })
                };

                Ok(vec![ga, gb])
            }
        }
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AddmmBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    beta: f64,
    alpha: f64,
}

impl GradNode for AddmmBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(bias, mat1, mat2, _, _)| vec![bias.clone(), mat1.clone(), mat2.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (bias, mat1, mat2, saved_mat1, saved_mat2) = self.state.get()?;
        let g_bias = if bias.requires_grad() {
            if self.beta == 1.0 {
                Some(reduce_grad_to_shape(grad_output, bias.shape())?)
            } else {
                // Multiplying by 0.0 when beta == 0.0 preserves IEEE-754 NaN/Inf * 0.0 = NaN
                // (matching PyTorch FunctionsManual.cpp).
                let beta_t = scalar_const_f64_like(self.beta, grad_output)?;
                let scaled = grad_output.mul(&beta_t)?;
                Some(reduce_grad_to_shape(&scaled, bias.shape())?)
            }
        } else {
            None
        };

        let g_mat1 = if mat1.requires_grad() {
            let m2 = saved_mat2.check_and_get()?;
            let raw = grad_output.matmul(&m2.transpose(0, 1)?)?;
            if self.alpha == 1.0 {
                Some(raw)
            } else {
                let alpha_t = scalar_const_f64_like(self.alpha, &raw)?;
                Some(raw.mul(&alpha_t)?)
            }
        } else {
            None
        };

        let g_mat2 = if mat2.requires_grad() {
            let m1 = saved_mat1.check_and_get()?;
            let raw = m1.transpose(0, 1)?.matmul(grad_output)?;
            if self.alpha == 1.0 {
                Some(raw)
            } else {
                let alpha_t = scalar_const_f64_like(self.alpha, &raw)?;
                Some(raw.mul(&alpha_t)?)
            }
        } else {
            None
        };

        Ok(vec![g_bias, g_mat1, g_mat2])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct OuterBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for OuterBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b.check_and_get()?;
            Some(grad_output.matmul(b_val)?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a.check_and_get()?;
            Some(grad_output.transpose(0, 1)?.matmul(a_val)?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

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
        let (low_w, wt) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
            let low_w = weight.to_dtype(act_dt)?;
            let wt = low_w.transpose(0, 1)?;
            Ok((low_w, wt))
        })?;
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
            if is_grad_enabled() && (self.requires_grad() || weight.requires_grad()) {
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
        let src = if self.is_contiguous() {
            self.clone()
        } else {
            self.contiguous()?
        };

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

        let make_shape = |out_d: usize| -> Shape {
            let mut dims = Vec::with_capacity(leading.len() + 1);
            dims.extend_from_slice(leading);
            dims.push(out_d);
            Shape::from(dims)
        };
        let q_shape = make_shape(dq);
        let k_shape = make_shape(dk);
        let v_shape = make_shape(dv);

        let grad_on = is_grad_enabled();
        let q_req = grad_on && (src.requires_grad() || w_q.requires_grad());
        let k_req = grad_on && (src.requires_grad() || w_k.requires_grad());
        let v_req = grad_on && (src.requires_grad() || w_v.requires_grad());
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

    /// CUDA FP16 or BF16 matrices with FP32 accumulation and output.
    pub fn matmul_fp32_out(&self, other: &Tensor) -> FireResult<Self> {
        let (shape, buf) = Tensor::with_two_views(
            self,
            other,
            fire_backend::dispatch_cuda_rocm::run_matmul_fp32_out,
        )?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
                Some(Arc::new(MatmulBackward::saved(self, other)?))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(buf, shape, DType::F32, grad_fn))
    }

    /// General N-D broadcasting matrix multiplication matching PyTorch `torch.matmul` (`1D..N-D`).
    pub fn matmul(&self, other: &Tensor) -> FireResult<Self> {
        validate_same_device("matmul", self, other)?;
        if self.dtype().is_complex() || other.dtype().is_complex() {
            validate_same_dtype("matmul", self, other)?;
            if self.rank() == 0 || other.rank() == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "matmul requires both operands to be at least 1D, got {} and {}",
                    self.shape(),
                    other.shape()
                )));
            }
            let (out_shape, out_buf) = Tensor::with_two_views(
                self,
                other,
                fire_backend::cpu::linalg_complex::run_complex_matmul,
            )?;
            let grad_fn: Option<Arc<dyn GradNode>> =
                if is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
                    Some(Arc::new(MatmulBackward::saved(self, other)?))
                } else {
                    None
                };
            return Ok(Self::from_buffer_with_grad(
                out_buf,
                out_shape,
                self.dtype(),
                grad_fn,
            ));
        }
        let a = autocast_low_precision(self)?;
        let b = autocast_low_precision(other)?;
        validate_same_dtype("matmul", &a, &b)?;
        validate_float_dtype("matmul", &a)?;
        if a.rank() == 0 || b.rank() == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "matmul requires both operands to be at least 1D, got {} and {}",
                a.shape(),
                b.shape()
            )));
        }

        let (out_shape, out_buf) = Tensor::with_two_views(&a, &b, fire_backend::run_matmul_nd)?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (a.requires_grad() || b.requires_grad()) {
                Some(Arc::new(MatmulBackward::saved(&a, &b)?))
            } else {
                None
            };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            a.dtype(),
            grad_fn,
        ))
    }

    /// Fused matrix multiply-add `beta * self + alpha * (mat1 @ mat2)` matching `torch.addmm`.
    pub fn addmm(&self, mat1: &Tensor, mat2: &Tensor, beta: f64, alpha: f64) -> FireResult<Self> {
        validate_same_device("addmm", self, mat1)?;
        validate_same_device("addmm", mat1, mat2)?;
        let bias = autocast_low_precision(self)?;
        let m1 = autocast_low_precision(mat1)?;
        let m2 = autocast_low_precision(mat2)?;
        validate_same_dtype("addmm", &bias, &m1)?;
        validate_same_dtype("addmm", &m1, &m2)?;
        validate_float_dtype("addmm", &bias)?;

        let (out_shape, out_buf) = Tensor::with_three_views(&bias, &m1, &m2, |vb, v1, v2| {
            fire_backend::run_addmm(vb, v1, v2, beta, alpha)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled()
            && (bias.requires_grad() || m1.requires_grad() || m2.requires_grad())
        {
            let saved_m1 = SavedTensor::save(&m1)?;
            let saved_m2 = SavedTensor::save(&m2)?;
            Some(Arc::new(AddmmBackward {
                state: SavedSlot::new((bias.clone(), m1, m2, saved_m1, saved_m2)),
                beta,
                alpha,
            }))
        } else {
            None
        };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            bias.dtype(),
            grad_fn,
        ))
    }

    /// Outer product of two 1D vectors `self [M]` and `other [N]`, returning `[M, N]`.
    pub fn outer(&self, other: &Tensor) -> FireResult<Self> {
        validate_same_device("outer", self, other)?;
        validate_same_dtype("outer", self, other)?;
        validate_float_dtype("outer", self)?;
        if self.rank() != 1 || other.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "outer requires two 1D tensors, got {} and {}",
                self.shape(),
                other.shape()
            )));
        }

        let (out_shape, out_buf) = Tensor::with_two_views(self, other, fire_backend::run_outer)?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || other.requires_grad()) {
                Some(Arc::new(OuterBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        other.clone(),
                        SavedTensor::save(self)?,
                        SavedTensor::save(other)?,
                    )),
                }))
            } else {
                None
            };

        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }
}

#[cfg(test)]
mod create_graph_tests {
    use fire_types::{Device, FireResult};

    use crate::autograd::grad_ext;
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

    #[test]
    fn matmul_addmm_outer_second_order_create_graph() -> FireResult<()> {
        // 1. 2D matmul w.r.t. BOTH `x` and `w`: verify mixed 2nd derivatives via finite diff.
        let x_vals = [0.3f32, -0.5, 0.8, 0.2, 0.6, -0.4];
        let w_vals = [0.5f32, -0.2, 0.4, 0.1, -0.7, 0.3];
        let wg_vals = [0.2f32, -0.3, 0.5, 0.4, -0.1, 0.6];

        let x = Tensor::from_f32(&x_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[3, 2], Device::Cpu)?.with_requires_grad(true);
        let wg = Tensor::from_f32(&wg_vals, &[2, 3], Device::Cpu)?;

        let proj = x.matmul(&w)?;
        let y = proj.mul(&proj)?.sum_dims(&[], false)?;
        let g1 = grad_ext(&[y], std::slice::from_ref(&x), None, false, true, false)?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());

        let scalar_g1 = g1.mul(&wg)?.sum_dims(&[], false)?;
        let g2_pair = grad_ext(&[scalar_g1], &[x, w], None, false, false, false)?;
        let g2_x = g2_pair[0].as_ref().expect("g2_x").to_f32_vec()?;
        let g2_w = g2_pair[1].as_ref().expect("g2_w").to_f32_vec()?;

        let eps = 1e-3f32;
        let eval_g1_dot_wg = |xv: &[f32], wv: &[f32]| -> FireResult<f32> {
            let tx = Tensor::from_f32(xv, &[2, 3], Device::Cpu)?.with_requires_grad(true);
            let tw = Tensor::from_f32(wv, &[3, 2], Device::Cpu)?;
            let p = tx.matmul(&tw)?;
            let l = p.mul(&p)?.sum_dims(&[], false)?;
            let gx = grad_ext(&[l], &[tx], None, false, false, false)?[0]
                .clone()
                .expect("gx");
            gx.mul(&wg)?.sum_dims(&[], false)?.item_f32()
        };

        let mut fd_x = vec![0.0f32; 6];
        for i in 0..6 {
            let mut xp = x_vals;
            let mut xm = x_vals;
            xp[i] += eps;
            xm[i] -= eps;
            fd_x[i] = (eval_g1_dot_wg(&xp, &w_vals)? - eval_g1_dot_wg(&xm, &w_vals)?) / (2.0 * eps);
        }
        let mut fd_w = vec![0.0f32; 6];
        for i in 0..6 {
            let mut wp = w_vals;
            let mut wm = w_vals;
            wp[i] += eps;
            wm[i] -= eps;
            fd_w[i] = (eval_g1_dot_wg(&x_vals, &wp)? - eval_g1_dot_wg(&x_vals, &wm)?) / (2.0 * eps);
        }
        assert_close("matmul.d2_dx2", &g2_x, &fd_x, 2e-3);
        assert_close("matmul.d2_dxdw", &g2_w, &fd_w, 2e-3);

        // 2. addmm 2nd-order derivative: y = (bias + 2.0 * (x @ w))^2.sum()
        let bias = Tensor::from_f32(&[0.1, -0.2], &[2], Device::Cpu)?.with_requires_grad(true);
        let xa = Tensor::from_f32(&x_vals, &[2, 3], Device::Cpu)?.with_requires_grad(true);
        let wa = Tensor::from_f32(&w_vals, &[3, 2], Device::Cpu)?.with_requires_grad(true);
        let out_a = bias.addmm(&xa, &wa, 1.5, 2.0)?;
        let ya = out_a.mul(&out_a)?.sum_dims(&[], false)?;
        let ga1 = grad_ext(&[ya], std::slice::from_ref(&xa), None, false, true, false)?[0]
            .clone()
            .expect("ga1");
        let ga2 = grad_ext(
            &[ga1.mul(&wg)?.sum_dims(&[], false)?],
            &[bias, xa],
            None,
            false,
            false,
            false,
        )?;
        assert!(ga2[0].is_some());
        assert!(ga2[1].is_some());

        // 3. outer 2nd-order derivative: y = outer(u, v)^2.sum() = ||u||^2 * ||v||^2
        // dy/du = 2 * ||v||^2 * u => d(sum(dy/du))/du = 2 * ||v||^2
        let u = Tensor::from_f32(&[1.0, -2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let v = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)?.with_requires_grad(true); // ||v||^2 = 25
        let ov = u.outer(&v)?;
        let yo = ov.mul(&ov)?.sum_dims(&[], false)?;
        let go1 = grad_ext(&[yo], std::slice::from_ref(&u), None, false, true, false)?[0]
            .clone()
            .expect("go1");
        let go2 = grad_ext(
            &[go1.sum_dims(&[], false)?],
            &[u, v],
            None,
            false,
            false,
            false,
        )?;
        assert_close(
            "outer.d2_du2",
            &go2[0].as_ref().expect("du2").to_f32_vec()?,
            &[50.0, 50.0],
            1e-4,
        );
        // sum(dy/du) = 2 * ||v||^2 * (1 - 2) = -2 * ||v||^2 => d/dv = -4 * v = [-12, -16]
        assert_close(
            "outer.d2_dudv",
            &go2[1].as_ref().expect("dudv").to_f32_vec()?,
            &[-12.0, -16.0],
            1e-4,
        );

        // 4. 1D-1D dot product and 3D batched matmul 2nd-order derivative
        let d1 = Tensor::from_f32(&[2.0, -3.0, 4.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let dot = d1.matmul(&d1)?; // ||d1||^2, grad1 = 2*d1, grad2(sum(grad1)) = 2
        let gd1 = grad_ext(&[dot], std::slice::from_ref(&d1), None, false, true, false)?[0]
            .clone()
            .expect("gd1");
        let gd2 = grad_ext(
            &[gd1.sum_dims(&[], false)?],
            std::slice::from_ref(&d1),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("gd2");
        assert_close("dot.g2", &gd2.to_f32_vec()?, &[2.0, 2.0, 2.0], 1e-5);
        Ok(())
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
    fn qkv_linear_1d_per_output_req_conditional_save_active_slice_and_fp8_cast() -> FireResult<()> {
        use fire_types::{DType, FireError};

        let _guard = MockCudaGuard::install(881)?;
        let dev = Device::Cuda(881);

        let wq_cpu = Tensor::deterministic_sin(&[4, 6], 2.0, 0.4, Device::Cpu)?;
        let wk_cpu = Tensor::deterministic_sin(&[4, 6], 3.0, 0.4, Device::Cpu)?;
        let wv_cpu = Tensor::deterministic_sin(&[4, 6], 4.0, 0.4, Device::Cpu)?;

        // 1. 1D [D] input parity vs linear_fp32_grad, and 0D rejection.
        let x1d_cpu = Tensor::deterministic_sin(&[6], 1.0, 0.5, Device::Cpu)?;
        let x1 = x1d_cpu
            .to_device(dev)?
            .to_dtype(DType::F16)?
            .detach()
            .with_requires_grad(true);
        let wq1 = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wk1 = wk_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wv1 = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let (q1, k1, v1) = x1.qkv_linear_fp32_grad(&wq1, &wk1, &wv1)?;
        assert_eq!(
            (q1.dims(), k1.dims(), v1.dims()),
            (&[4][..], &[4][..], &[4][..])
        );

        let x2 = x1.detach().clone_tensor()?.with_requires_grad(true);
        let wq2 = wq1.detach().clone_tensor()?.with_requires_grad(true);
        let wk2 = wk1.detach().clone_tensor()?.with_requires_grad(true);
        let wv2 = wv1.detach().clone_tensor()?.with_requires_grad(true);
        let q2 = x2.linear_fp32_grad(&wq2, false)?;
        let k2 = x2.linear_fp32_grad(&wk2, false)?;
        let v2 = x2.linear_fp32_grad(&wv2, false)?;
        assert_close("1d_q", &q1.to_f32_vec()?, &q2.to_f32_vec()?, 2e-2);
        assert_close("1d_k", &k1.to_f32_vec()?, &k2.to_f32_vec()?, 2e-2);
        assert_close("1d_v", &v1.to_f32_vec()?, &v2.to_f32_vec()?, 2e-2);

        q1.to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&k1.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&v1.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .backward()?;
        q2.to_dtype(DType::F32)?
            .sum_dims(&[], false)?
            .add(&k2.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .add(&v2.to_dtype(DType::F32)?.sum_dims(&[], false)?)?
            .backward()?;
        let dx1 = x1.grad().expect("1d dx");
        assert_eq!(dx1.dims(), &[6]);
        assert_close(
            "1d_dx",
            &dx1.to_f32_vec()?,
            &x2.grad().unwrap().to_f32_vec()?,
            2e-2,
        );
        assert_close(
            "1d_dwq",
            &wq1.grad().unwrap().to_f32_vec()?,
            &wq2.grad().unwrap().to_f32_vec()?,
            2e-2,
        );

        let x0d = Tensor::full_with_dtype(&[], 1.0, DType::F16, dev)?;
        assert!(matches!(
            x0d.qkv_linear_fp32_grad(&wq1, &wk1, &wv1),
            Err(FireError::ShapeMismatch(_))
        ));

        // 2. Per-output requires_grad + conditional weight saving when x is frozen.
        let xf = Tensor::deterministic_sin(&[2, 6], 5.0, 0.5, Device::Cpu)?
            .to_device(dev)?
            .to_dtype(DType::F16)?
            .detach();
        let wqf = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
        let wkf = wk_cpu.to_device(dev)?.detach();
        let wvf = wv_cpu.to_device(dev)?.detach();
        let (qf, kf, vf) = xf.qkv_linear_fp32_grad(&wqf, &wkf, &wvf)?;
        assert!(qf.requires_grad());
        assert!(!kf.requires_grad());
        assert!(!vf.requires_grad());
        // Mutating weights when x is frozen must not trigger VersionMismatch.
        crate::autograd::no_grad(|| -> FireResult<()> {
            wkf.fill_(1.0)?;
            wvf.fill_(2.0)?;
            Ok(())
        })?;
        qf.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
        assert!(wqf.grad().is_some());
        assert!(wkf.grad().is_none());
        assert!(wvf.grad().is_none());

        // 3. Active-slice backward avoids NaN/Inf from unused weights across cached, recast,
        //    and create_graph=true paths, and skips version checks on unused weights.
        for recast_bwd in [false, true] {
            let xa = Tensor::deterministic_sin(&[2, 6], 7.0, 0.5, Device::Cpu)?
                .to_device(dev)?
                .to_dtype(DType::F16)?
                .detach()
                .with_requires_grad(true);
            let wqa = wq_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let wka = Tensor::full(&[4, 6], f32::NAN, dev)?.with_requires_grad(true);
            let wva = wv_cpu.to_device(dev)?.detach().with_requires_grad(true);
            let (qa, _ka, _va) =
                xa.qkv_linear_fp32_grad_with_recast(&wqa, &wka, &wva, recast_bwd)?;

            // Mutating unused w_k after forward must not fail version checks on Q-only backward.
            crate::autograd::no_grad(|| wka.fill_(f64::INFINITY))?;

            let x_ref = xa.detach().clone_tensor()?.with_requires_grad(true);
            let wq_ref = wqa.detach().clone_tensor()?.with_requires_grad(true);
            let q_ref = x_ref.linear_fp32_grad(&wq_ref, false)?;

            let loss_q = qa.to_dtype(DType::F32)?.sum_dims(&[], false)?;
            let g1 = grad_ext(
                std::slice::from_ref(&loss_q),
                &[xa.clone(), wqa.clone(), wka.clone()],
                None,
                false,
                true,
                true,
            )?;
            let g_x1 = g1[0].as_ref().expect("active dx");
            let g_wq1 = g1[1].as_ref().expect("active dwq");
            assert!(g1[2].is_none(), "unused w_k must receive None grad");
            assert!(g_x1.to_f32_vec()?.iter().all(|v| v.is_finite()));
            assert!(g_wq1.to_f32_vec()?.iter().all(|v| v.is_finite()));

            // 2nd-order differentiation through active dx must not connect to unused w_k.
            let g2 = grad_ext(
                &[g_x1.to_dtype(DType::F32)?.sum_dims(&[], false)?],
                &[wqa.clone(), wka.clone()],
                None,
                false,
                false,
                true,
            )?;
            assert!(g2[0].is_some());
            assert!(g2[1].is_none(), "create_graph must not attach unused w_k");

            // Standard (non-create_graph) backward parity with NaN in w_k.
            let xa2 = xa.detach().clone_tensor()?.with_requires_grad(true);
            let wqa2 = wqa.detach().clone_tensor()?.with_requires_grad(true);
            let wka2 = Tensor::full(&[4, 6], f32::NAN, dev)?.with_requires_grad(true);
            let wva2 = wva.detach().clone_tensor()?.with_requires_grad(true);
            let (qa2, _ka2, _va2) =
                xa2.qkv_linear_fp32_grad_with_recast(&wqa2, &wka2, &wva2, recast_bwd)?;
            qa2.to_dtype(DType::F32)?.sum_dims(&[], false)?.backward()?;
            q_ref
                .to_dtype(DType::F32)?
                .sum_dims(&[], false)?
                .backward()?;
            assert!(wka2.grad().is_none());
            assert!(wva2.grad().is_none());
            assert_close(
                "active_dx",
                &xa2.grad().unwrap().to_f32_vec()?,
                &x_ref.grad().unwrap().to_f32_vec()?,
                2e-2,
            );
            assert_close(
                "active_dwq",
                &wqa2.grad().unwrap().to_f32_vec()?,
                &wq_ref.grad().unwrap().to_f32_vec()?,
                2e-2,
            );
        }

        // 4. CUDA fp8_quantize casts non-F32/F16/BF16 inputs (F64, F8E4M3Fn) to F32 first.
        let vals_f64 = [0.5f64, -1.25, 2.0, -0.75, 1.5, 0.25];
        let a_f64_cpu = Tensor::from_f64(&vals_f64, &[2, 3], Device::Cpu)?;
        let a_f64_cuda = Tensor::from_f64(&vals_f64, &[2, 3], dev)?;
        for transpose in [false, true] {
            let (qc, sc) = a_f64_cpu.fp8_quantize(DType::F8E4M3Fn, transpose)?;
            let (qg, sg) = a_f64_cuda.fp8_quantize(DType::F8E4M3Fn, transpose)?;
            assert_eq!(qg.dims(), qc.dims());
            assert_eq!(qg.dtype(), DType::F8E4M3Fn);
            assert_close("fp8_f64_q", &qg.to_f32_vec()?, &qc.to_f32_vec()?, 1e-5);
            assert_close("fp8_f64_s", &sg.to_f32_vec()?, &sc.to_f32_vec()?, 1e-6);

            let (re_q, re_s) = qg.fp8_quantize(DType::F8E5M2, transpose)?;
            assert_eq!(re_q.dtype(), DType::F8E5M2);
            assert!(re_s.to_f32_vec()?[0].is_finite());
        }
        Ok(())
    }
}
