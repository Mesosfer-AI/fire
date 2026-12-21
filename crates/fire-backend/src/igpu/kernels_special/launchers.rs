use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::special_ops::{
    ensure_ortho_degree_dtype, validate_logit_eps, validate_multigammaln_p,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, pack_u32_6, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds,
    IgpuContext,
};
use crate::{OrthoPolyKind, SpecialBinaryOp, SpecialUnaryOp, TensorView};

use super::sources::{
    SPECIAL_BINARY_BROADCAST_SRC, SPECIAL_BINARY_DENSE_SRC, SPECIAL_LOGIT_SRC,
    SPECIAL_MULTIGAMMALN_SRC, SPECIAL_ORTHO_POLY_BROADCAST_SRC, SPECIAL_ORTHO_POLY_DENSE_SRC,
    SPECIAL_POLYGAMMA_SRC, SPECIAL_UNARY_SRC,
};

#[inline]
const fn special_unary_op_code(op: SpecialUnaryOp) -> u32 {
    match op {
        SpecialUnaryOp::Entr => 0,
        SpecialUnaryOp::Expit => 1,
        SpecialUnaryOp::Exp2 => 2,
        SpecialUnaryOp::Erfcx => 3,
        SpecialUnaryOp::Ndtr => 4,
        SpecialUnaryOp::LogNdtr => 5,
        SpecialUnaryOp::Sinc => 6,
        SpecialUnaryOp::I0 => 7,
        SpecialUnaryOp::I0e => 8,
        SpecialUnaryOp::I1 => 9,
        SpecialUnaryOp::I1e => 10,
        SpecialUnaryOp::BesselJ0 => 11,
        SpecialUnaryOp::BesselJ1 => 12,
        SpecialUnaryOp::BesselY0 => 13,
        SpecialUnaryOp::BesselY1 => 14,
    }
}

#[inline]
const fn special_binary_op_code(op: SpecialBinaryOp) -> u32 {
    match op {
        SpecialBinaryOp::Xlogy => 0,
        SpecialBinaryOp::Xlog1py => 1,
        SpecialBinaryOp::Gammainc => 2,
        SpecialBinaryOp::Gammaincc => 3,
        SpecialBinaryOp::Zeta => 4,
    }
}

#[inline]
const fn ortho_poly_kind_code(kind: OrthoPolyKind) -> u32 {
    match kind {
        OrthoPolyKind::ChebyshevT => 0,
        OrthoPolyKind::ChebyshevU => 1,
        OrthoPolyKind::HermiteH => 2,
        OrthoPolyKind::HermiteHe => 3,
        OrthoPolyKind::LaguerreL => 4,
        OrthoPolyKind::LegendreP => 5,
    }
}

#[inline]
fn ortho_int_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        other => Err(FireError::DTypeMismatch(format!(
            "special_ortho_poly: unsupported integer dtype {other}"
        ))),
    }
}

impl IgpuContext {
    /// Runs a [`SpecialUnaryOp`] natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_unary(
        &self,
        op: SpecialUnaryOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_unary: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_unary numel")?;
        let code = special_unary_op_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "special_unary_float",
            SPECIAL_UNARY_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, code)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `logit(x, eps)` natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_logit(
        &self,
        x: TensorView<'_>,
        eps: Option<f64>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_logit_eps(eps)?;
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_logit: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_logit numel")?;
        let (has_eps, eps_f32) = match eps {
            Some(e) => (1u32, e as f32),
            None => (0u32, 0.0f32),
        };

        let (cu, hit) = self.launch_cached_kernel(
            "special_logit_float",
            SPECIAL_LOGIT_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, has_eps)?;
                ctx.set_arg_f32(k, 5, eps_f32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `polygamma(n, x)` natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_polygamma(
        &self,
        n: usize,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let order_u32 = to_u32(n, "special_polygamma n")?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_polygamma: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_polygamma numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "special_polygamma_float",
            SPECIAL_POLYGAMMA_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, order_u32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `multigammaln(x, p)` natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_multigammaln(
        &self,
        x: TensorView<'_>,
        p: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_multigammaln_p(p)?;
        let dtype_code = float_dtype_code(x.dtype)?;
        let p_u32 = to_u32(p, "special_multigammaln p")?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_multigammaln: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_multigammaln numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "special_multigammaln_float",
            SPECIAL_MULTIGAMMALN_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, p_u32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs a broadcasted [`SpecialBinaryOp`] natively on OpenCL iGPU for `F32`, `F16`, and `BF16`.
    pub(crate) fn run_special_binary(
        &self,
        op: SpecialBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(a.dtype)?;
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "special_binary: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        let elem_size = a.dtype.byte_size();
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, out_shape, &b_strides, elem_size, b_buf.len())?;

        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_binary: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_binary numel")?;
        let code = special_binary_op_code(op);

        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense_same_shape {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "special_binary a_off")?;
            let b_off = to_u32(b.offset, "special_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "special_binary_dense_float",
                SPECIAL_BINARY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, code)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 6 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "special_binary a_off")?;
            let b_off = to_u32(b.offset, "special_binary b_off")?;
            let dims6 = pack_u32_6(out_shape.dims(), "special_binary dims")?;
            let as6 = pack_u32_6(a_strides.as_slice(), "special_binary a_strides")?;
            let bs6 = pack_u32_6(b_strides.as_slice(), "special_binary b_strides")?;
            let rank = to_u32(out_shape.rank(), "special_binary rank")?;
            let (cu, hit) = self.launch_cached_kernel(
                "special_binary_broadcast_float",
                SPECIAL_BINARY_BROADCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_u32(k, 7, code)?;
                    ctx.set_arg_i32(k, 8, dtype_code)?;
                    for i in 0..6 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims6[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, as6[i])?;
                        ctx.set_arg_u32(k, (21 + i) as u32, bs6[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 6 broadcast path: materialize both expanded views on device, then run dense kernel.
        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "special_binary_dense_float",
            SPECIAL_BINARY_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs a broadcasted orthogonal polynomial evaluation (`deriv = false`) or exact division-free
    /// derivative (`deriv = true`) natively on OpenCL iGPU (`F32`/`F16`/`BF16`, `n` in `I32`/`I64`/`I8`/`U8`).
    pub(crate) fn run_special_ortho_poly(
        &self,
        kind: OrthoPolyKind,
        x: TensorView<'_>,
        n_view: TensorView<'_>,
        out_shape: &Shape,
        deriv: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let x_dtype_code = float_dtype_code(x.dtype)?;
        ensure_ortho_degree_dtype(n_view.dtype)?;
        let n_int_code = ortho_int_code(n_view.dtype)?;
        let x_elem_size = x.dtype.byte_size();
        let n_elem_size = n_view.dtype.byte_size();

        let x_strides = x.strides.expand(x.shape, out_shape)?;
        let n_strides = n_view.strides.expand(n_view.shape, out_shape)?;
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let n_buf = require_igpu_buf(&n_view)?;
        validate_view_bounds(x.offset, out_shape, &x_strides, x_elem_size, x_buf.len())?;
        validate_view_bounds(
            n_view.offset,
            out_shape,
            &n_strides,
            n_elem_size,
            n_buf.len(),
        )?;

        let out_bytes = numel.checked_mul(x_elem_size).ok_or_else(|| {
            FireError::OutOfBounds("special_ortho_poly: output byte size overflow".into())
        })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "special_ortho_poly numel")?;
        let kind_code = ortho_poly_kind_code(kind);
        let deriv_u32 = u32::from(deriv);

        let dense_same_shape = x.shape == out_shape
            && n_view.shape == out_shape
            && x.is_contiguous()
            && n_view.is_contiguous();

        let (cu, hit) = if dense_same_shape {
            let x_mem = require_raw_mem(x_buf)?;
            let n_mem = require_raw_mem(n_buf)?;
            let x_off = to_u32(x.offset, "special_ortho_poly x_off")?;
            let n_off = to_u32(n_view.offset, "special_ortho_poly n_off")?;
            self.launch_cached_kernel(
                "special_ortho_poly_dense_float",
                SPECIAL_ORTHO_POLY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, n_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, n_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, kind_code)?;
                    ctx.set_arg_u32(k, 7, deriv_u32)?;
                    ctx.set_arg_i32(k, 8, x_dtype_code)?;
                    ctx.set_arg_i32(k, 9, n_int_code)
                },
            )?
        } else if out_shape.rank() <= 6 {
            let x_mem = require_raw_mem(x_buf)?;
            let n_mem = require_raw_mem(n_buf)?;
            let x_off = to_u32(x.offset, "special_ortho_poly x_off")?;
            let n_off = to_u32(n_view.offset, "special_ortho_poly n_off")?;
            let dims6 = pack_u32_6(out_shape.dims(), "special_ortho_poly dims")?;
            let xs6 = pack_u32_6(x_strides.as_slice(), "special_ortho_poly x_strides")?;
            let ns6 = pack_u32_6(n_strides.as_slice(), "special_ortho_poly n_strides")?;
            let rank = to_u32(out_shape.rank(), "special_ortho_poly rank")?;
            self.launch_cached_kernel(
                "special_ortho_poly_broadcast_float",
                SPECIAL_ORTHO_POLY_BROADCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, n_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, n_off)?;
                    ctx.set_arg_u32(k, 7, kind_code)?;
                    ctx.set_arg_u32(k, 8, deriv_u32)?;
                    ctx.set_arg_i32(k, 9, x_dtype_code)?;
                    ctx.set_arg_i32(k, 10, n_int_code)?;
                    for i in 0..6 {
                        ctx.set_arg_u32(k, (11 + i) as u32, dims6[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, xs6[i])?;
                        ctx.set_arg_u32(k, (23 + i) as u32, ns6[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let (x_mat, _, _) =
                self.strided_copy_any(x_buf, x_elem_size, x.offset, out_shape, &x_strides)?;
            let (n_mat, _, _) =
                self.strided_copy_any(n_buf, n_elem_size, n_view.offset, out_shape, &n_strides)?;
            let x_mem = require_raw_mem(&x_mat)?;
            let n_mem = require_raw_mem(&n_mat)?;
            self.launch_cached_kernel(
                "special_ortho_poly_dense_float",
                SPECIAL_ORTHO_POLY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, n_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, 0)?;
                    ctx.set_arg_u32(k, 4, 0)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, kind_code)?;
                    ctx.set_arg_u32(k, 7, deriv_u32)?;
                    ctx.set_arg_i32(k, 8, x_dtype_code)?;
                    ctx.set_arg_i32(k, 9, n_int_code)
                },
            )?
        };

        Ok((out, cu, hit))
    }
}
