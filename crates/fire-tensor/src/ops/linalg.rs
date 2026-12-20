//! Differentiable N-D broadcasting matrix multiplication (`matmul`), fused `addmm`, and 1D `outer`.

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::amp::autocast_low_precision;
use crate::ops::linalg_complex::reduce_complex_grad_to_shape;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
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
}
