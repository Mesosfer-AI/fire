use fire_backend::{BinaryOp, UnaryOp};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::{check_inplace_broadcast_shape, validate_int_scalar_f64};
use crate::autograd::{is_grad_enabled, no_grad};
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::Tensor;

/// Checks that `(target, t1, t2)` broadcast to exactly `target` (cannot expand in-place).
fn check_inplace_broadcast_shape_2(
    op: &str,
    target: &Shape,
    t1: &Shape,
    t2: &Shape,
) -> FireResult<()> {
    let pair = Shape::broadcast(t1, t2)?;
    let bcast = Shape::broadcast(target, &pair)?;
    if bcast != *target {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: output with shape {target} doesn't match the broadcast shape {bcast}"
        )));
    }
    Ok(())
}

/// Returns `true` when `(lhs, rhs)` can run natively via CUDA integer broadcast or 1-D flattening.
fn can_cuda_int_binary(lhs: &Tensor, rhs: &Tensor) -> bool {
    lhs.rank() <= 8
        || (lhs.is_dense_packed()
            && (rhs.numel() == 1 || (rhs.is_dense_packed() && rhs.shape() == lhs.shape())))
}

impl Tensor {
    /// In-place scaled addition `self += alpha * other` (matching `torch.Tensor.add_`).
    pub fn add_(&self, other: &Tensor, alpha: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("add_")?;
        validate_same_device("add_", self, other)?;
        validate_same_dtype("add_", self, other)?;
        check_inplace_broadcast_shape("add_", self.shape(), other.shape())?;

        if self.dtype().is_integer() {
            let a = validate_int_scalar_f64("add_", alpha, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if can_cuda_int_binary(self, other) {
                    return self.cuda_int_scaled_binary_inplace(other, a, BinaryOp::Add, ord);
                }
            }
            if self.device() == Device::Igpu
                && a == 1
                && self.rank() <= 8
                && matches!(
                    self.dtype(),
                    DType::I8 | DType::U8 | DType::I16 | DType::I32 | DType::I64
                )
            {
                return self.igpu_int_binary_add_sub_inplace(other, false);
            }
            return self
                .int_binary_inplace(other, "add_", |x, y| x.wrapping_add(a.wrapping_mul(y)));
        }

        let out = no_grad(|| -> FireResult<Tensor> {
            if alpha == 1.0 {
                self.add(other)
            } else {
                let alpha_t = scalar_const_f64_like(alpha, other)?;
                let scaled = other.mul(&alpha_t)?;
                self.add(&scaled)
            }
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place exact `i64` scalar addition `self += val` for integer tensors.
    pub fn add_scalar_i64_(&self, val: i64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("add_")?;
        if !self.dtype().is_integer() {
            return self.add_scalar_(val as f64);
        }
        if let Device::Cuda(ord) = self.device() {
            if self.rank() <= 8 || self.is_dense_packed() {
                return self.cuda_int_scalar_binary_inplace(val, BinaryOp::Add, ord);
            }
        }
        if self.device() == Device::Igpu
            && self.rank() <= 8
            && matches!(
                self.dtype(),
                DType::I8 | DType::U8 | DType::I16 | DType::I32 | DType::I64
            )
        {
            return self.igpu_int_scalar_add_sub_inplace(val, false);
        }
        self.int_unary_inplace("add_", |x| x.wrapping_add(val))
    }

    /// In-place scalar addition `self += val` (matching `torch.Tensor.add_(scalar)`).
    pub fn add_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("add_")?;
        if self.dtype().is_integer() {
            let s = validate_int_scalar_f64("add_", val, self.dtype())?;
            return self.add_scalar_i64_(s);
        }
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.add(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scaled subtraction `self -= alpha * other` (matching `torch.Tensor.sub_`).
    pub fn sub_(&self, other: &Tensor, alpha: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sub_")?;
        validate_same_device("sub_", self, other)?;
        validate_same_dtype("sub_", self, other)?;
        check_inplace_broadcast_shape("sub_", self.shape(), other.shape())?;

        // Muon's final parameter update already has a dense FP32 delta. Avoid
        // allocating a second full stack and copying the subtraction back.
        if alpha == 1.0
            && !is_grad_enabled()
            && matches!(self.device(), Device::Cuda(_))
            && self.dtype() == DType::F32
            && self.rank() <= 8
            && self.shape() == other.shape()
            && self.is_contiguous()
            && other.is_contiguous()
            && self.storage_id() != other.storage_id()
        {
            self.add_scaled_(other, -1.0)?;
            return Ok(self.clone());
        }

        if self.dtype().is_integer() {
            let a = validate_int_scalar_f64("sub_", alpha, self.dtype())?;
            if let Device::Cuda(ord) = self.device() {
                if can_cuda_int_binary(self, other) {
                    return self.cuda_int_scaled_binary_inplace(other, a, BinaryOp::Sub, ord);
                }
            }
            if self.device() == Device::Igpu
                && a == 1
                && self.rank() <= 8
                && matches!(
                    self.dtype(),
                    DType::I8 | DType::U8 | DType::I16 | DType::I32 | DType::I64
                )
            {
                return self.igpu_int_binary_add_sub_inplace(other, true);
            }
            return self
                .int_binary_inplace(other, "sub_", |x, y| x.wrapping_sub(a.wrapping_mul(y)));
        }

        let out = no_grad(|| -> FireResult<Tensor> {
            if alpha == 1.0 {
                self.sub(other)
            } else {
                let alpha_t = scalar_const_f64_like(alpha, other)?;
                let scaled = other.mul(&alpha_t)?;
                self.sub(&scaled)
            }
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place exact `i64` scalar subtraction `self -= val` for integer tensors.
    pub fn sub_scalar_i64_(&self, val: i64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sub_")?;
        if !self.dtype().is_integer() {
            return self.sub_scalar_(val as f64);
        }
        if let Device::Cuda(ord) = self.device() {
            if self.rank() <= 8 || self.is_dense_packed() {
                return self.cuda_int_scalar_binary_inplace(val, BinaryOp::Sub, ord);
            }
        }
        if self.device() == Device::Igpu
            && self.rank() <= 8
            && matches!(
                self.dtype(),
                DType::I8 | DType::U8 | DType::I16 | DType::I32 | DType::I64
            )
        {
            return self.igpu_int_scalar_add_sub_inplace(val, true);
        }
        self.int_unary_inplace("sub_", |x| x.wrapping_sub(val))
    }

    /// In-place scalar subtraction `self -= val` (matching `torch.Tensor.sub_(scalar)`).
    pub fn sub_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sub_")?;
        if self.dtype().is_integer() {
            let s = validate_int_scalar_f64("sub_", val, self.dtype())?;
            return self.sub_scalar_i64_(s);
        }
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.sub(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place elementwise multiplication `self *= other` (matching `torch.Tensor.mul_`).
    pub fn mul_(&self, other: &Tensor) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("mul_")?;
        validate_same_device("mul_", self, other)?;
        validate_same_dtype("mul_", self, other)?;
        check_inplace_broadcast_shape("mul_", self.shape(), other.shape())?;

        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                if can_cuda_int_binary(self, other) {
                    return self.cuda_int_scaled_binary_inplace(other, 1, BinaryOp::Mul, ord);
                }
            }
            return self.int_binary_inplace(other, "mul_", i64::wrapping_mul);
        }

        let out = no_grad(|| self.mul(other))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place exact `i64` scalar multiplication `self *= val` for integer tensors.
    pub fn mul_scalar_i64_(&self, val: i64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("mul_")?;
        if !self.dtype().is_integer() {
            return self.mul_scalar_(val as f64);
        }
        if let Device::Cuda(ord) = self.device() {
            if self.rank() <= 8 || self.is_dense_packed() {
                return self.cuda_int_scalar_binary_inplace(val, BinaryOp::Mul, ord);
            }
        }
        self.int_unary_inplace("mul_", |x| x.wrapping_mul(val))
    }

    /// In-place scalar multiplication `self *= val` (matching `torch.Tensor.mul_(scalar)`).
    pub fn mul_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("mul_")?;
        if self.dtype().is_integer() {
            let s = validate_int_scalar_f64("mul_", val, self.dtype())?;
            return self.mul_scalar_i64_(s);
        }
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.mul(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place elementwise division `self /= other` (matching `torch.Tensor.div_`).
    pub fn div_(&self, other: &Tensor) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("div_")?;
        validate_same_device("div_", self, other)?;
        validate_same_dtype("div_", self, other)?;
        check_inplace_broadcast_shape("div_", self.shape(), other.shape())?;

        let out = no_grad(|| self.div(other))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar division `self /= val` (matching `torch.Tensor.div_(scalar)`).
    pub fn div_scalar_(&self, val: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("div_")?;
        let out = no_grad(|| {
            let s = scalar_const_f64_like(val, self)?;
            self.div(&s)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place elementwise power `self **= other` (matching `torch.Tensor.pow_`).
    pub fn pow_(&self, other: &Tensor) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("pow_")?;
        validate_same_device("pow_", self, other)?;
        validate_float_dtype("pow_", self)?;
        check_inplace_broadcast_shape("pow_", self.shape(), other.shape())?;

        let out = no_grad(|| -> FireResult<Tensor> {
            let exp_t = if other.dtype() == self.dtype() {
                other.clone()
            } else if other.dtype().is_floating_point() || other.dtype().is_integer() {
                other.to_dtype(self.dtype())?
            } else {
                return Err(FireError::DTypeMismatch(format!(
                    "pow_: unsupported exponent dtype {}",
                    other.dtype()
                )));
            };
            self.pow_tensor(&exp_t)
        })?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place scalar power `self **= exponent` (matching `torch.Tensor.pow_(scalar)`).
    pub fn pow_scalar_(&self, exponent: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("pow_")?;
        validate_float_dtype("pow_", self)?;
        let out = no_grad(|| self.pow_scalar(exponent))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place absolute value `self = |self|`.
    pub fn abs_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("abs_")?;
        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                return self.cuda_int_unary_inplace(UnaryOp::Abs, ord);
            }
            return self.int_unary_inplace("abs_", i64::wrapping_abs);
        }
        let out = no_grad(|| self.unary_op(UnaryOp::Abs, "abs_"))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place negation `self = -self`.
    pub fn neg_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("neg_")?;
        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                return self.cuda_int_unary_inplace(UnaryOp::Neg, ord);
            }
            return self.int_unary_inplace("neg_", i64::wrapping_neg);
        }
        let out = no_grad(|| self.neg())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place natural exponential `self = exp(self)`.
    pub fn exp_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Exp, "exp_")
    }

    /// In-place natural logarithm `self = ln(self)`.
    pub fn log_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Log, "log_")
    }

    /// In-place square root `self = sqrt(self)`.
    pub fn sqrt_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sqrt, "sqrt_")
    }

    /// In-place reciprocal square root `self = 1 / sqrt(self)`.
    pub fn rsqrt_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Rsqrt, "rsqrt_")
    }

    /// In-place sine `self = sin(self)`.
    pub fn sin_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sin, "sin_")
    }

    /// In-place cosine `self = cos(self)`.
    pub fn cos_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Cos, "cos_")
    }

    /// In-place hyperbolic tangent `self = tanh(self)`.
    pub fn tanh_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Tanh, "tanh_")
    }

    /// In-place logistic sigmoid `self = sigmoid(self)`.
    pub fn sigmoid_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sigmoid, "sigmoid_")
    }

    /// In-place ReLU activation `self = max(self, 0)`.
    pub fn relu_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Relu, "relu_")
    }

    /// In-place SiLU activation `self = self * sigmoid(self)`.
    pub fn silu_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Silu, "silu_")
    }

    /// In-place exact GELU activation `self = 0.5 * self * (1 + erf(self / sqrt(2)))`.
    pub fn gelu_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Gelu, "gelu_")
    }

    /// In-place reciprocal `self = 1 / self`.
    pub fn reciprocal_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Reciprocal, "reciprocal_")
    }

    /// In-place square `self = self * self`.
    pub fn square_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Square, "square_")
    }

    /// In-place Gauss error function `self = erf(self)`.
    pub fn erf_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Erf, "erf_")
    }

    /// In-place complementary error function `self = erfc(self)`.
    pub fn erfc_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Erfc, "erfc_")
    }

    /// In-place `self = exp(self) - 1`.
    pub fn expm1_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Expm1, "expm1_")
    }

    /// In-place `self = ln(1 + self)`.
    pub fn log1p_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Log1p, "log1p_")
    }

    /// In-place inverse sine `self = asin(self)`.
    pub fn asin_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Asin, "asin_")
    }

    /// In-place inverse cosine `self = acos(self)`.
    pub fn acos_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Acos, "acos_")
    }

    /// In-place inverse tangent `self = atan(self)`.
    pub fn atan_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Atan, "atan_")
    }

    /// In-place hyperbolic sine `self = sinh(self)`.
    pub fn sinh_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Sinh, "sinh_")
    }

    /// In-place hyperbolic cosine `self = cosh(self)`.
    pub fn cosh_(&self) -> FireResult<Self> {
        self.unary_inplace(UnaryOp::Cosh, "cosh_")
    }

    /// In-place inverse hyperbolic cosine `self = acosh(self)` (supports real float and complex).
    pub fn acosh_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("acosh_")?;
        let out = no_grad(|| self.acosh())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place inverse hyperbolic sine `self = asinh(self)` (supports real float and complex).
    pub fn asinh_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("asinh_")?;
        let out = no_grad(|| self.asinh())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place inverse hyperbolic tangent `self = atanh(self)` (supports real float and complex).
    pub fn atanh_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("atanh_")?;
        let out = no_grad(|| self.atanh())?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place sign `self = sign(self)`.
    pub fn sign_(&self) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("sign_")?;
        if self.dtype().is_integer() {
            if let Device::Cuda(ord) = self.device() {
                return self.cuda_int_unary_inplace(UnaryOp::Sign, ord);
            }
            return self.int_unary_inplace("sign_", i64::signum);
        }
        let out = no_grad(|| self.unary_op(UnaryOp::Sign, "sign_"))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place fused multiply-add `self += value * (tensor1 * tensor2)`
    /// (matching `torch.Tensor.addcmul_`).
    pub fn addcmul_(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("addcmul_")?;
        validate_same_device("addcmul_", self, tensor1)?;
        validate_same_device("addcmul_", self, tensor2)?;
        validate_same_dtype("addcmul_", self, tensor1)?;
        validate_same_dtype("addcmul_", self, tensor2)?;
        check_inplace_broadcast_shape_2(
            "addcmul_",
            self.shape(),
            tensor1.shape(),
            tensor2.shape(),
        )?;
        if self.dtype().is_integer() {
            let _ = validate_int_scalar_f64("addcmul_", value, self.dtype())?;
        }

        let out = no_grad(|| self.addcmul(tensor1, tensor2, value))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }

    /// In-place fused divide-add `self += value * (tensor1 / tensor2)`
    /// (matching `torch.Tensor.addcdiv_`).
    pub fn addcdiv_(&self, tensor1: &Tensor, tensor2: &Tensor, value: f64) -> FireResult<Self> {
        self.ensure_surface_inplace_allowed("addcdiv_")?;
        validate_same_device("addcdiv_", self, tensor1)?;
        validate_same_device("addcdiv_", self, tensor2)?;
        validate_same_dtype("addcdiv_", self, tensor1)?;
        validate_same_dtype("addcdiv_", self, tensor2)?;
        check_inplace_broadcast_shape_2(
            "addcdiv_",
            self.shape(),
            tensor1.shape(),
            tensor2.shape(),
        )?;

        let out = no_grad(|| self.addcdiv(tensor1, tensor2, value))?;
        self.copy_(&out)?;
        Ok(self.clone())
    }
}
