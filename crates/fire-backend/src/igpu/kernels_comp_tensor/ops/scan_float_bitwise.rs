use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::comp_tensor_ops::{
    checked_out_bytes, ensure_comp_int_dtype, ensure_int_dtype, ensure_int_or_bool_dtype,
    ensure_real_scalar_dtype, validate_cumextremum_backward, validate_dim_or_scalar,
    validate_logcumsumexp_backward,
};
use crate::cpu::ensure_float_dtype;
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

use super::super::igpu_scalar_dtype_code;
use super::super::sources::{
    BITWISE_NOT_SRC, COMP_FLOAT_BIN_SRC, COMP_INT_BIN_SRC, CUMEXTREMUM_BWD_SRC,
    CUMEXTREMUM_FWD_SRC, FREXP_SRC, LDEXP_SRC, LOGCUMSUMEXP_BWD_SRC, LOGCUMSUMEXP_FWD_SRC,
};

#[inline]
fn comp_float_op_code(op: CompFloatBinaryOp) -> u32 {
    match op {
        CompFloatBinaryOp::Hypot => 0,
        CompFloatBinaryOp::Copysign => 1,
        CompFloatBinaryOp::Nextafter => 2,
        CompFloatBinaryOp::Heaviside => 3,
    }
}

#[inline]
fn comp_int_op_code(op: CompIntBinaryOp) -> u32 {
    match op {
        CompIntBinaryOp::Gcd => 0,
        CompIntBinaryOp::Lcm => 1,
        CompIntBinaryOp::BitwiseAnd => 2,
        CompIntBinaryOp::BitwiseOr => 3,
        CompIntBinaryOp::BitwiseXor => 4,
        CompIntBinaryOp::BitwiseLeftShift => 5,
        CompIntBinaryOp::BitwiseRightShift => 6,
    }
}

impl IgpuContext {
    /// Runs `cummax`/`cummin` forward natively on OpenCL iGPU for float and int/bool dtypes.
    pub(crate) fn run_cummax_or_cummin(
        &self,
        input: TensorView<'_>,
        dim: usize,
        is_max: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = if is_max { "cummax" } else { "cummin" };
        ensure_real_scalar_dtype(input.dtype, op)?;
        validate_dim_or_scalar(input.shape, dim, op)?;
        let dtype_code = igpu_scalar_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (outer, axis_len, inner) = if input.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = input.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let vals_out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, input.dtype, op)?)?;
        let idx_out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I64, op)?)?;
        let v_mem = require_raw_mem(&vals_out)?;
        let i_mem = require_raw_mem(&idx_out)?;

        let o_u32 = to_u32(outer, "cumextremum outer")?;
        let a_u32 = to_u32(axis_len, "cumextremum axis_len")?;
        let in_u32 = to_u32(inner, "cumextremum inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "cumextremum_fwd_any",
            CUMEXTREMUM_FWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, v_mem)?;
                ctx.set_arg_mem(k, 2, i_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, o_u32)?;
                ctx.set_arg_u32(k, 5, a_u32)?;
                ctx.set_arg_u32(k, 6, in_u32)?;
                ctx.set_arg_u32(k, 7, u32::from(is_max))?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((vals_out, idx_out, cu, hit))
    }

    /// Runs `cummax`/`cummin` backward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_cumextremum_backward(
        &self,
        grad_values: TensorView<'_>,
        indices: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_cumextremum_backward(&grad_values, &indices, dim)?;
        let dtype_code = float_dtype_code(grad_values.dtype)?;
        let idx_i64 = index_is_i64(indices.dtype, "cumextremum_backward")?;
        let numel = grad_values.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_values)?;
        let (i_mem, i_off, _i_tmp) = self.ensure_contiguous_igpu(indices)?;
        let (outer, axis_len, inner) = if grad_values.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = grad_values.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let grad_acc = self.pool.alloc_zeroed(checked_out_bytes(
            numel,
            DType::F32,
            "cumextremum_backward",
        )?)?;
        let acc_mem = require_raw_mem(&grad_acc)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let o_u32 = to_u32(outer, "cumextremum_bwd outer")?;
        let a_u32 = to_u32(axis_len, "cumextremum_bwd axis_len")?;
        let in_u32 = to_u32(inner, "cumextremum_bwd inner")?;

        let (mut cu, mut hit) = self.launch_cached_kernel(
            "cumextremum_bwd_f32acc",
            CUMEXTREMUM_BWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, i_mem)?;
                ctx.set_arg_mem(k, 2, acc_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, g_off)?;
                ctx.set_arg_u32(k, 5, i_off)?;
                ctx.set_arg_u32(k, 6, o_u32)?;
                ctx.set_arg_u32(k, 7, a_u32)?;
                ctx.set_arg_u32(k, 8, in_u32)?;
                ctx.set_arg_i32(k, 9, idx_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        let oob_bytes = oob_buf.read_to_host_bytes()?;
        if oob_bytes.len() >= 4
            && u32::from_le_bytes([oob_bytes[0], oob_bytes[1], oob_bytes[2], oob_bytes[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "cumextremum_backward: index out of bounds for dim {dim} of size {axis_len}"
            )));
        }

        if grad_values.dtype == DType::F32 {
            Ok((grad_acc, cu, hit))
        } else {
            let (casted, c_cu, c_hit) =
                self.cast_f32_to_dtype(&grad_acc, numel, grad_values.dtype)?;
            cu += c_cu;
            hit &= c_hit;
            Ok((casted, cu, hit))
        }
    }

    /// Runs `logcumsumexp` forward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_logcumsumexp(
        &self,
        input: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_float_dtype(input.dtype, "logcumsumexp")?;
        validate_dim_or_scalar(input.shape, dim, "logcumsumexp")?;
        let dtype_code = float_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (outer, axis_len, inner) = if input.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = input.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, input.dtype, "logcumsumexp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let o_u32 = to_u32(outer, "logcumsumexp outer")?;
        let a_u32 = to_u32(axis_len, "logcumsumexp axis_len")?;
        let in_u32 = to_u32(inner, "logcumsumexp inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "logcumsumexp_fwd_float",
            LOGCUMSUMEXP_FWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, o_u32)?;
                ctx.set_arg_u32(k, 4, a_u32)?;
                ctx.set_arg_u32(k, 5, in_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `logcumsumexp` backward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_logcumsumexp_backward(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        out_fwd: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_logcumsumexp_backward(&grad_out, &input, &out_fwd, dim)?;
        let dtype_code = float_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (o_mem, o_off, _o_tmp) = self.ensure_contiguous_igpu(out_fwd)?;
        let (outer, axis_len, inner) = if input.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let dims = input.shape.dims();
            (
                dims[..dim].iter().copied().product(),
                dims[dim],
                dims[dim + 1..].iter().copied().product(),
            )
        };
        let slices = outer * inner;

        let grad_in = self.pool.alloc_uninit(checked_out_bytes(
            numel,
            input.dtype,
            "logcumsumexp_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let out_u32 = to_u32(outer, "logcumsumexp_bwd outer")?;
        let ax_u32 = to_u32(axis_len, "logcumsumexp_bwd axis_len")?;
        let in_u32 = to_u32(inner, "logcumsumexp_bwd inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "logcumsumexp_bwd_float",
            LOGCUMSUMEXP_BWD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, o_mem)?;
                ctx.set_arg_mem(k, 3, gi_mem)?;
                ctx.set_arg_u32(k, 4, g_off)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, o_off)?;
                ctx.set_arg_u32(k, 7, out_u32)?;
                ctx.set_arg_u32(k, 8, ax_u32)?;
                ctx.set_arg_u32(k, 9, in_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    /// Runs broadcasted `CompFloatBinaryOp` (`Hypot`, `Copysign`, `Nextafter`, `Heaviside`)
    /// natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_comp_float_binary(
        &self,
        op: CompFloatBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op:?}: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let elem_size = a.dtype.byte_size();
        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, a.dtype, "comp_float_binary")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "comp_float_binary numel")?;
        let code = comp_float_op_code(op);

        let dense_same = a.shape == &out_shape
            && b.shape == &out_shape
            && a.is_contiguous()
            && b.is_contiguous();
        if dense_same {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_float_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_float_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_float_bin_dense",
                COMP_FLOAT_BIN_SRC,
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
            return Ok((out_shape, out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_float_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_float_binary b_off")?;
            let rank = to_u32(out_shape.rank(), "comp_float_binary rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "comp_float_binary dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "comp_float_binary a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "comp_float_binary b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_float_bin_bcast",
                COMP_FLOAT_BIN_SRC,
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
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "comp_float_bin_dense",
            COMP_FLOAT_BIN_SRC,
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
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `frexp` natively on OpenCL iGPU for `F32`/`F16`/`BF16`, returning `(mantissa, exp [I32])`.
    pub(crate) fn run_frexp(
        &self,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let mant = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, "frexp")?)?;
        let exp_buf = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I32, "frexp")?)?;
        let m_mem = require_raw_mem(&mant)?;
        let e_mem = require_raw_mem(&exp_buf)?;
        let n_u32 = to_u32(numel, "frexp numel")?;

        let (cu, hit) =
            self.launch_cached_kernel("frexp_float", FREXP_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, m_mem)?;
                ctx.set_arg_mem(k, 2, e_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, n_u32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            })?;
        Ok((mant, exp_buf, cu, hit))
    }

    /// Runs broadcasted `ldexp(x, exp)` natively on OpenCL iGPU for `x` in `F32`/`F16`/`BF16`
    /// and `exp` in `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_ldexp(
        &self,
        x: TensorView<'_>,
        exp: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let x_code = float_dtype_code(x.dtype)?;
        ensure_int_or_bool_dtype(exp.dtype, "ldexp")?;
        let e_code = igpu_scalar_dtype_code(exp.dtype)?;
        let out_shape = Shape::broadcast(x.shape, exp.shape)?;
        let x_strides = x.strides.expand(x.shape, &out_shape)?;
        let e_strides = exp.strides.expand(exp.shape, &out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let e_buf = require_igpu_buf(&exp)?;
        validate_view_bounds(
            x.offset,
            &out_shape,
            &x_strides,
            x.dtype.byte_size(),
            x_buf.len(),
        )?;
        validate_view_bounds(
            exp.offset,
            &out_shape,
            &e_strides,
            exp.dtype.byte_size(),
            e_buf.len(),
        )?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, "ldexp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "ldexp numel")?;

        let dense_same = x.shape == &out_shape
            && exp.shape == &out_shape
            && x.is_contiguous()
            && exp.is_contiguous();
        if dense_same {
            let x_mem = require_raw_mem(x_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let x_off = to_u32(x.offset, "ldexp x_off")?;
            let e_off = to_u32(exp.offset, "ldexp e_off")?;
            let (cu, hit) =
                self.launch_cached_kernel("ldexp_dense", LDEXP_SRC, &[numel], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, e_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_i32(k, 6, x_code)?;
                    ctx.set_arg_i32(k, 7, e_code)
                })?;
            return Ok((out_shape, out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let x_mem = require_raw_mem(x_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let x_off = to_u32(x.offset, "ldexp x_off")?;
            let e_off = to_u32(exp.offset, "ldexp e_off")?;
            let rank = to_u32(out_shape.rank(), "ldexp rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "ldexp dims")?;
            let xs8 = pack_u32_8(x_strides.as_slice(), "ldexp x_strides")?;
            let es8 = pack_u32_8(e_strides.as_slice(), "ldexp e_strides")?;
            let (cu, hit) =
                self.launch_cached_kernel("ldexp_bcast", LDEXP_SRC, &[numel], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, e_off)?;
                    ctx.set_arg_i32(k, 7, x_code)?;
                    ctx.set_arg_i32(k, 8, e_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, xs8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, es8[i])?;
                    }
                    Ok(())
                })?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mat, _, _) =
            self.strided_copy_any(x_buf, x.dtype.byte_size(), x.offset, &out_shape, &x_strides)?;
        let (e_mat, _, _) = self.strided_copy_any(
            e_buf,
            exp.dtype.byte_size(),
            exp.offset,
            &out_shape,
            &e_strides,
        )?;
        let x_mem = require_raw_mem(&x_mat)?;
        let e_mem = require_raw_mem(&e_mat)?;
        let (cu, hit) =
            self.launch_cached_kernel("ldexp_dense", LDEXP_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, e_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_i32(k, 6, x_code)?;
                ctx.set_arg_i32(k, 7, e_code)
            })?;
        Ok((out_shape, out, cu, hit))
    }

    /// Shared launcher for broadcasted integer/bitwise binary ops (`code 0..=6`) and wrapping
    /// integer subtraction (`code 7`).
    fn run_comp_int_bin_code(
        &self,
        code: u32,
        op_name: &str,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = igpu_scalar_dtype_code(a.dtype)?;
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let elem_size = a.dtype.byte_size();
        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, a.dtype, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "comp_int_binary numel")?;

        let dense_same = a.shape == &out_shape
            && b.shape == &out_shape
            && a.is_contiguous()
            && b.is_contiguous();
        if dense_same {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_int_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_int_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_int_bin_dense",
                COMP_INT_BIN_SRC,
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
            return Ok((out_shape, out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "comp_int_binary a_off")?;
            let b_off = to_u32(b.offset, "comp_int_binary b_off")?;
            let rank = to_u32(out_shape.rank(), "comp_int_binary rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "comp_int_binary dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "comp_int_binary a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "comp_int_binary b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "comp_int_bin_bcast",
                COMP_INT_BIN_SRC,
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
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "comp_int_bin_dense",
            COMP_INT_BIN_SRC,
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
        Ok((out_shape, out, cu, hit))
    }

    /// Runs broadcasted `CompIntBinaryOp` natively on OpenCL iGPU across `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_comp_int_binary(
        &self,
        op: CompIntBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op:?}: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        ensure_comp_int_dtype(op, a.dtype)?;
        self.run_comp_int_bin_code(comp_int_op_code(op), "comp_int_binary", a, b)
    }

    /// Runs broadcasted exact two's-complement wrapping subtraction (`a.wrapping_sub(b)`)
    /// natively on OpenCL iGPU across `I8`/`U8`/`I32`/`I64` (`cpu_fallback_ops == 0`).
    pub(crate) fn run_int_sub_wrap(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "int_sub_wrap: dtype mismatch ({} vs {})",
                a.dtype, b.dtype
            )));
        }
        ensure_int_dtype(a.dtype, "int_sub_wrap")?;
        self.run_comp_int_bin_code(7, "int_sub_wrap", a, b)
    }

    /// Runs `bitwise_not` natively on OpenCL iGPU across `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_bitwise_not(&self, a: TensorView<'_>) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_int_or_bool_dtype(a.dtype, "bitwise_not")?;
        let dtype_code = igpu_scalar_dtype_code(a.dtype)?;
        let numel = a.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (a_mem, a_off, _a_tmp) = self.ensure_contiguous_igpu(a)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, a.dtype, "bitwise_not")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "bitwise_not numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "bitwise_not_any",
            BITWISE_NOT_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, a_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }
}
