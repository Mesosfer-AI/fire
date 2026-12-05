//! FP8 scaled matrix multiplication (`scaled_mm`) matching PyTorch `torch._scaled_mm`.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::ops::validate_same_device;
use crate::tensor::Tensor;

#[inline]
fn is_fp8_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

impl Tensor {
    /// Computes FP8 scaled 2D matrix multiplication `((a * scale_a) @ (b * scale_b)) + bias`
    /// with FP32 accumulation and output conversion to `out_dtype` (`F32`, `BF16`, or `F16`).
    ///
    /// Both `a` (`[M, K]`) and `b` (`[K, N]`) must be 2D FP8 tensors (`F8E4M3Fn` or `F8E5M2`)
    /// on the same device, supporting arbitrary strided layouts (including column-major `b.t()`).
    pub fn scaled_mm(
        a: &Tensor,
        b: &Tensor,
        scale_a: f32,
        scale_b: f32,
        bias: Option<&Tensor>,
        out_dtype: DType,
        use_fast_accum: bool,
    ) -> FireResult<Self> {
        validate_same_device("scaled_mm", a, b)?;
        if let Some(bi) = bias {
            validate_same_device("scaled_mm", a, bi)?;
        }
        if a.rank() != 2 || b.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm requires 2D inputs, got {} and {}",
                a.shape(),
                b.shape()
            )));
        }
        let m = a.dims()[0];
        let k_a = a.dims()[1];
        let k_b = b.dims()[0];
        let n = b.dims()[1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm inner dimension mismatch: {} vs {}",
                a.shape(),
                b.shape()
            )));
        }
        if !is_fp8_dtype(a.dtype()) || !is_fp8_dtype(b.dtype()) {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm requires FP8 inputs (F8E4M3Fn or F8E5M2), got {} and {}",
                a.dtype(),
                b.dtype()
            )));
        }
        if !matches!(out_dtype, DType::F32 | DType::BF16 | DType::F16) {
            return Err(FireError::DTypeMismatch(format!(
                "scaled_mm out_dtype must be F32, BF16, or F16, got {out_dtype}"
            )));
        }
        if let Some(bi) = bias {
            if bi.rank() != 1 || bi.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "scaled_mm bias must have shape [{n}], got {}",
                    bi.shape()
                )));
            }
            if !bi.dtype().is_floating_point() {
                return Err(FireError::DTypeMismatch(format!(
                    "scaled_mm bias must have a floating-point dtype, got {}",
                    bi.dtype()
                )));
            }
        }

        let out_shape = Shape::try_new(&[m, n])?;
        let out_buf = match bias {
            Some(bi) => Tensor::with_three_views(a, b, bi, |va, vb, vbias| {
                fire_backend::run_scaled_mm(
                    va,
                    vb,
                    scale_a,
                    scale_b,
                    Some(vbias),
                    out_dtype,
                    use_fast_accum,
                )
            })?,
            None => Tensor::with_two_views(a, b, |va, vb| {
                fire_backend::run_scaled_mm(
                    va,
                    vb,
                    scale_a,
                    scale_b,
                    None,
                    out_dtype,
                    use_fast_accum,
                )
            })?,
        };

        Ok(Self::from_storage_buffer(out_buf, out_shape, out_dtype))
    }
}
