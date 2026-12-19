use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::dropin_ops::{
    checked_out_bytes, ensure_pred_dtype, ensure_real_scalar_dtype, validate_isclose_tolerances,
    validate_kthvalue_dim, validate_nan_reduce_dim, validate_order_stat_dim, validate_quantile_dim,
};
use crate::dispatch_dropin::{DropinPredOp, QuantileInterp};
use crate::igpu::dropin_kernels::{
    dropin_pred_code, dropin_scalar_dtype_code, is_igpu_dropin_scalar, isclose_scalar_dtype_code,
    quantile_interp_code, DROPIN_PRED_SRC, ISCLOSE_SRC, LOGICAL_XOR_SRC, NAN_REDUCE_SRC,
    ORDER_STATS_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    pack_u32_8, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds, IgpuContext,
};
use crate::{StorageBuffer, TensorView};

use super::{axis_layout_local, DROPIN_EXT_INT_SRC};

#[inline]
fn widen_dropin_int_target(dtype: DType) -> Option<DType> {
    match dtype {
        DType::I16 | DType::U16 => Some(DType::I32),
        DType::U32 => Some(DType::I64),
        _ => None,
    }
}

impl IgpuContext {
    pub(crate) fn run_dropin_pred(
        &self,
        op: DropinPredOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_pred_dtype(op, x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if x.dtype == DType::U64 {
            let out = if op == DropinPredOp::IsFinite {
                self.pool.alloc_from_bytes(&vec![1u8; numel])?
            } else {
                self.pool.alloc_zeroed(numel)?
            };
            return Ok((out, 0, true));
        }
        if let Some(wide_dt) = widen_dropin_int_target(x.dtype) {
            let (wide_buf, cu0, hit0) = self.run_cast(x, wide_dt)?;
            let wide_st = Strides::contiguous(x.shape);
            let wide_storage = StorageBuffer::Igpu(wide_buf);
            let wide_view = TensorView {
                buf: &wide_storage,
                shape: x.shape,
                strides: &wide_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (out, cu1, hit1) = self.run_dropin_pred(op, wide_view)?;
            return Ok((out, cu0 + cu1, hit0 && hit1));
        }
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "dropin_pred numel")?;
        let op_code = dropin_pred_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "dropin_pred_any",
            DROPIN_PRED_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, op_code)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    pub(crate) fn run_logical_xor(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if !is_igpu_dropin_scalar(a.dtype) || !is_igpu_dropin_scalar(b.dtype) {
            let mut total_cu = 0u64;
            let mut all_hit = true;
            let a_cast = if is_igpu_dropin_scalar(a.dtype) {
                None
            } else {
                let (buf, cu, hit) = self.run_cast(a, DType::Bool)?;
                total_cu += cu;
                all_hit &= hit;
                Some((StorageBuffer::Igpu(buf), Strides::contiguous(a.shape)))
            };
            let b_cast = if is_igpu_dropin_scalar(b.dtype) {
                None
            } else {
                let (buf, cu, hit) = self.run_cast(b, DType::Bool)?;
                total_cu += cu;
                all_hit &= hit;
                Some((StorageBuffer::Igpu(buf), Strides::contiguous(b.shape)))
            };
            let av = match &a_cast {
                Some((st, strides)) => TensorView {
                    buf: st,
                    shape: a.shape,
                    strides,
                    offset: 0,
                    dtype: DType::Bool,
                },
                None => a,
            };
            let bv = match &b_cast {
                Some((st, strides)) => TensorView {
                    buf: st,
                    shape: b.shape,
                    strides,
                    offset: 0,
                    dtype: DType::Bool,
                },
                None => b,
            };
            let (out, cu, hit) = self.run_logical_xor(av, bv, out_shape)?;
            return Ok((out, total_cu + cu, all_hit && hit));
        }
        let a_code = dropin_scalar_dtype_code(a.dtype)?;
        let b_code = dropin_scalar_dtype_code(b.dtype)?;
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        let a_es = a.dtype.byte_size();
        let b_es = b.dtype.byte_size();
        validate_view_bounds(a.offset, out_shape, &a_strides, a_es, a_buf.len())?;
        validate_view_bounds(b.offset, out_shape, &b_strides, b_es, b_buf.len())?;

        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "logical_xor numel")?;
        let dense =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "logical_xor a_off")?;
            let b_off = to_u32(b.offset, "logical_xor b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "logical_xor_dense",
                LOGICAL_XOR_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_i32(k, 6, a_code)?;
                    ctx.set_arg_i32(k, 7, b_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "logical_xor a_off")?;
            let b_off = to_u32(b.offset, "logical_xor b_off")?;
            let rank = to_u32(out_shape.rank(), "logical_xor rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "logical_xor dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "logical_xor a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "logical_xor b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "logical_xor_bcast",
                LOGICAL_XOR_SRC,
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
                    ctx.set_arg_i32(k, 7, a_code)?;
                    ctx.set_arg_i32(k, 8, b_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (9 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (17 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (25 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let (a_mat, _, _) = self.strided_copy_any(a_buf, a_es, a.offset, out_shape, &a_strides)?;
        let (b_mat, _, _) = self.strided_copy_any(b_buf, b_es, b.offset, out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "logical_xor_dense",
            LOGICAL_XOR_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_i32(k, 6, a_code)?;
                ctx.set_arg_i32(k, 7, b_code)
            },
        )?;
        drop(a_mat);
        drop(b_mat);
        Ok((out, cu, hit))
    }

    pub(crate) fn run_isclose(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
        rtol: f64,
        atol: f64,
        equal_nan: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_isclose_tolerances(rtol, atol)?;
        ensure_real_scalar_dtype(a.dtype, "isclose")?;
        ensure_real_scalar_dtype(b.dtype, "isclose")?;
        let a_tgt = widen_dropin_int_target(a.dtype);
        let b_tgt = widen_dropin_int_target(b.dtype);
        if a_tgt.is_some() || b_tgt.is_some() {
            let mut total_cu = 0u64;
            let mut all_hit = true;
            let a_cast = match a_tgt {
                Some(dt) => {
                    let (buf, cu, hit) = self.run_cast(a, dt)?;
                    total_cu += cu;
                    all_hit &= hit;
                    Some((StorageBuffer::Igpu(buf), Strides::contiguous(a.shape), dt))
                }
                None => None,
            };
            let b_cast = match b_tgt {
                Some(dt) => {
                    let (buf, cu, hit) = self.run_cast(b, dt)?;
                    total_cu += cu;
                    all_hit &= hit;
                    Some((StorageBuffer::Igpu(buf), Strides::contiguous(b.shape), dt))
                }
                None => None,
            };
            let av = match &a_cast {
                Some((st, strides, dt)) => TensorView {
                    buf: st,
                    shape: a.shape,
                    strides,
                    offset: 0,
                    dtype: *dt,
                },
                None => a,
            };
            let bv = match &b_cast {
                Some((st, strides, dt)) => TensorView {
                    buf: st,
                    shape: b.shape,
                    strides,
                    offset: 0,
                    dtype: *dt,
                },
                None => b,
            };
            let (out, cu, hit) = self.run_isclose(av, bv, out_shape, rtol, atol, equal_nan)?;
            return Ok((out, total_cu + cu, all_hit && hit));
        }
        let a_code = isclose_scalar_dtype_code(a.dtype)?;
        let b_code = isclose_scalar_dtype_code(b.dtype)?;
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        let a_es = a.dtype.byte_size();
        let b_es = b.dtype.byte_size();
        validate_view_bounds(a.offset, out_shape, &a_strides, a_es, a_buf.len())?;
        validate_view_bounds(b.offset, out_shape, &b_strides, b_es, b_buf.len())?;

        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "isclose numel")?;
        let rtol_f = rtol as f32;
        let atol_f = atol as f32;
        let eq_nan_u32 = u32::from(equal_nan);
        let dense =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "isclose a_off")?;
            let b_off = to_u32(b.offset, "isclose b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "isclose_dense",
                ISCLOSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_f32(k, 6, rtol_f)?;
                    ctx.set_arg_f32(k, 7, atol_f)?;
                    ctx.set_arg_u32(k, 8, eq_nan_u32)?;
                    ctx.set_arg_i32(k, 9, a_code)?;
                    ctx.set_arg_i32(k, 10, b_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "isclose a_off")?;
            let b_off = to_u32(b.offset, "isclose b_off")?;
            let rank = to_u32(out_shape.rank(), "isclose rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "isclose dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "isclose a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "isclose b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "isclose_bcast",
                ISCLOSE_SRC,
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
                    ctx.set_arg_f32(k, 7, rtol_f)?;
                    ctx.set_arg_f32(k, 8, atol_f)?;
                    ctx.set_arg_u32(k, 9, eq_nan_u32)?;
                    ctx.set_arg_i32(k, 10, a_code)?;
                    ctx.set_arg_i32(k, 11, b_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let (a_mat, _, _) = self.strided_copy_any(a_buf, a_es, a.offset, out_shape, &a_strides)?;
        let (b_mat, _, _) = self.strided_copy_any(b_buf, b_es, b.offset, out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) =
            self.launch_cached_kernel("isclose_dense", ISCLOSE_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_f32(k, 6, rtol_f)?;
                ctx.set_arg_f32(k, 7, atol_f)?;
                ctx.set_arg_u32(k, 8, eq_nan_u32)?;
                ctx.set_arg_i32(k, 9, a_code)?;
                ctx.set_arg_i32(k, 10, b_code)
            })?;
        drop(a_mat);
        drop(b_mat);
        Ok((out, cu, hit))
    }

    pub(crate) fn run_median_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        ignore_nan: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = if ignore_nan { "nanmedian" } else { "median" };
        let (out_shape, axis_len) = validate_order_stat_dim(&x, dim, keepdim, op)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        if x.dtype == DType::U64 {
            return self.run_order_stat_u64(x, dim, out_shape, axis_len, 0, 0, op);
        }
        if let Some(wide_dt) = widen_dropin_int_target(x.dtype) {
            let (wide_buf, cu0, hit0) = self.run_cast(x, wide_dt)?;
            let wide_st = Strides::contiguous(x.shape);
            let wide_storage = StorageBuffer::Igpu(wide_buf);
            let wide_view = TensorView {
                buf: &wide_storage,
                shape: x.shape,
                strides: &wide_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (sh, wide_v, out_i, cu1, hit1) =
                self.run_median_dim(wide_view, dim, keepdim, ignore_nan)?;
            let out_st = Strides::contiguous(&sh);
            let out_storage = StorageBuffer::Igpu(wide_v);
            let out_view = TensorView {
                buf: &out_storage,
                shape: &sh,
                strides: &out_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (out_v, cu2, hit2) = self.run_cast(out_view, x.dtype)?;
            return Ok((sh, out_v, out_i, cu0 + cu1 + cu2, hit0 && hit1 && hit2));
        }
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (outer, _, inner) = axis_layout_local(x.shape, dim);
        let slices = outer * inner;
        let numel = x.shape.checked_numel()?;

        let out_v = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, op)?)?;
        let out_i = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, DType::I64, op)?)?;
        let ov_mem = require_raw_mem(&out_v)?;
        let oi_mem = require_raw_mem(&out_i)?;

        let scratch_i = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I32, op)?)?;
        let si_mem = require_raw_mem(&scratch_i)?;
        let o_u32 = to_u32(outer, "median outer")?;
        let a_u32 = to_u32(axis_len, "median axis_len")?;
        let in_u32 = to_u32(inner, "median inner")?;

        let (cu, hit) = if x.dtype.is_floating_point() {
            let scratch_v = self
                .pool
                .alloc_uninit(checked_out_bytes(numel, DType::F32, op)?)?;
            let sv_mem = require_raw_mem(&scratch_v)?;
            let ign_u32 = u32::from(ignore_nan);
            let res = self.launch_cached_kernel(
                "median_dim_f32",
                ORDER_STATS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, sv_mem)?;
                    ctx.set_arg_mem(k, 2, si_mem)?;
                    ctx.set_arg_mem(k, 3, ov_mem)?;
                    ctx.set_arg_mem(k, 4, oi_mem)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, o_u32)?;
                    ctx.set_arg_u32(k, 7, a_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_u32(k, 9, ign_u32)?;
                    ctx.set_arg_i32(k, 10, dtype_code)
                },
            )?;
            drop(scratch_v);
            res
        } else {
            let scratch_v = self
                .pool
                .alloc_uninit(checked_out_bytes(numel, DType::I64, op)?)?;
            let sv_mem = require_raw_mem(&scratch_v)?;
            let res = self.launch_cached_kernel(
                "median_dim_i64",
                ORDER_STATS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, sv_mem)?;
                    ctx.set_arg_mem(k, 2, si_mem)?;
                    ctx.set_arg_mem(k, 3, ov_mem)?;
                    ctx.set_arg_mem(k, 4, oi_mem)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, o_u32)?;
                    ctx.set_arg_u32(k, 7, a_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_i32(k, 9, dtype_code)
                },
            )?;
            drop(scratch_v);
            res
        };
        drop(scratch_i);
        Ok((out_shape, out_v, out_i, cu, hit))
    }

    pub(crate) fn run_kthvalue_dim(
        &self,
        x: TensorView<'_>,
        k_val: usize,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let (out_shape, axis_len) = validate_kthvalue_dim(&x, k_val, dim, keepdim)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        if x.dtype == DType::U64 {
            return self.run_order_stat_u64(x, dim, out_shape, axis_len, 1, k_val - 1, "kthvalue");
        }
        if let Some(wide_dt) = widen_dropin_int_target(x.dtype) {
            let (wide_buf, cu0, hit0) = self.run_cast(x, wide_dt)?;
            let wide_st = Strides::contiguous(x.shape);
            let wide_storage = StorageBuffer::Igpu(wide_buf);
            let wide_view = TensorView {
                buf: &wide_storage,
                shape: x.shape,
                strides: &wide_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (sh, wide_v, out_i, cu1, hit1) =
                self.run_kthvalue_dim(wide_view, k_val, dim, keepdim)?;
            let out_st = Strides::contiguous(&sh);
            let out_storage = StorageBuffer::Igpu(wide_v);
            let out_view = TensorView {
                buf: &out_storage,
                shape: &sh,
                strides: &out_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (out_v, cu2, hit2) = self.run_cast(out_view, x.dtype)?;
            return Ok((sh, out_v, out_i, cu0 + cu1 + cu2, hit0 && hit1 && hit2));
        }
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (outer, _, inner) = axis_layout_local(x.shape, dim);
        let slices = outer * inner;
        let numel = x.shape.checked_numel()?;

        let out_v = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, "kthvalue")?)?;
        let out_i =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, DType::I64, "kthvalue")?)?;
        let ov_mem = require_raw_mem(&out_v)?;
        let oi_mem = require_raw_mem(&out_i)?;

        let scratch_i =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, DType::I32, "kthvalue")?)?;
        let si_mem = require_raw_mem(&scratch_i)?;
        let o_u32 = to_u32(outer, "kthvalue outer")?;
        let a_u32 = to_u32(axis_len, "kthvalue axis_len")?;
        let in_u32 = to_u32(inner, "kthvalue inner")?;
        let tgt_u32 = to_u32(k_val - 1, "kthvalue target_idx")?;

        let (cu, hit) = if x.dtype.is_floating_point() {
            let scratch_v =
                self.pool
                    .alloc_uninit(checked_out_bytes(numel, DType::F32, "kthvalue")?)?;
            let sv_mem = require_raw_mem(&scratch_v)?;
            let res = self.launch_cached_kernel(
                "kthvalue_dim_f32",
                ORDER_STATS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, sv_mem)?;
                    ctx.set_arg_mem(k, 2, si_mem)?;
                    ctx.set_arg_mem(k, 3, ov_mem)?;
                    ctx.set_arg_mem(k, 4, oi_mem)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, o_u32)?;
                    ctx.set_arg_u32(k, 7, a_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_u32(k, 9, tgt_u32)?;
                    ctx.set_arg_i32(k, 10, dtype_code)
                },
            )?;
            drop(scratch_v);
            res
        } else {
            let scratch_v =
                self.pool
                    .alloc_uninit(checked_out_bytes(numel, DType::I64, "kthvalue")?)?;
            let sv_mem = require_raw_mem(&scratch_v)?;
            let res = self.launch_cached_kernel(
                "kthvalue_dim_i64",
                ORDER_STATS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, sv_mem)?;
                    ctx.set_arg_mem(k, 2, si_mem)?;
                    ctx.set_arg_mem(k, 3, ov_mem)?;
                    ctx.set_arg_mem(k, 4, oi_mem)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, o_u32)?;
                    ctx.set_arg_u32(k, 7, a_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_u32(k, 9, tgt_u32)?;
                    ctx.set_arg_i32(k, 10, dtype_code)
                },
            )?;
            drop(scratch_v);
            res
        };
        drop(scratch_i);
        Ok((out_shape, out_v, out_i, cu, hit))
    }

    pub(crate) fn run_mode_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let (out_shape, axis_len) = validate_order_stat_dim(&x, dim, keepdim, "mode")?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        if x.dtype == DType::U64 {
            return self.run_order_stat_u64(x, dim, out_shape, axis_len, 2, 0, "mode");
        }
        if let Some(wide_dt) = widen_dropin_int_target(x.dtype) {
            let (wide_buf, cu0, hit0) = self.run_cast(x, wide_dt)?;
            let wide_st = Strides::contiguous(x.shape);
            let wide_storage = StorageBuffer::Igpu(wide_buf);
            let wide_view = TensorView {
                buf: &wide_storage,
                shape: x.shape,
                strides: &wide_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (sh, wide_v, out_i, cu1, hit1) = self.run_mode_dim(wide_view, dim, keepdim)?;
            let out_st = Strides::contiguous(&sh);
            let out_storage = StorageBuffer::Igpu(wide_v);
            let out_view = TensorView {
                buf: &out_storage,
                shape: &sh,
                strides: &out_st,
                offset: 0,
                dtype: wide_dt,
            };
            let (out_v, cu2, hit2) = self.run_cast(out_view, x.dtype)?;
            return Ok((sh, out_v, out_i, cu0 + cu1 + cu2, hit0 && hit1 && hit2));
        }
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (outer, _, inner) = axis_layout_local(x.shape, dim);
        let slices = outer * inner;
        let numel = x.shape.checked_numel()?;

        let out_v = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, "mode")?)?;
        let out_i = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, DType::I64, "mode")?)?;
        let ov_mem = require_raw_mem(&out_v)?;
        let oi_mem = require_raw_mem(&out_i)?;

        let scratch_i = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I32, "mode")?)?;
        let si_mem = require_raw_mem(&scratch_i)?;
        let o_u32 = to_u32(outer, "mode outer")?;
        let a_u32 = to_u32(axis_len, "mode axis_len")?;
        let in_u32 = to_u32(inner, "mode inner")?;

        let (cu, hit) = if x.dtype.is_floating_point() {
            let scratch_v =
                self.pool
                    .alloc_uninit(checked_out_bytes(numel, DType::F32, "mode")?)?;
            let sv_mem = require_raw_mem(&scratch_v)?;
            let res = self.launch_cached_kernel(
                "mode_dim_f32",
                ORDER_STATS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, sv_mem)?;
                    ctx.set_arg_mem(k, 2, si_mem)?;
                    ctx.set_arg_mem(k, 3, ov_mem)?;
                    ctx.set_arg_mem(k, 4, oi_mem)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, o_u32)?;
                    ctx.set_arg_u32(k, 7, a_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_i32(k, 9, dtype_code)
                },
            )?;
            drop(scratch_v);
            res
        } else {
            let scratch_v =
                self.pool
                    .alloc_uninit(checked_out_bytes(numel, DType::I64, "mode")?)?;
            let sv_mem = require_raw_mem(&scratch_v)?;
            let res = self.launch_cached_kernel(
                "mode_dim_i64",
                ORDER_STATS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, sv_mem)?;
                    ctx.set_arg_mem(k, 2, si_mem)?;
                    ctx.set_arg_mem(k, 3, ov_mem)?;
                    ctx.set_arg_mem(k, 4, oi_mem)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, o_u32)?;
                    ctx.set_arg_u32(k, 7, a_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_i32(k, 9, dtype_code)
                },
            )?;
            drop(scratch_v);
            res
        };
        drop(scratch_i);
        Ok((out_shape, out_v, out_i, cu, hit))
    }

    pub(crate) fn run_quantile_dim(
        &self,
        x: TensorView<'_>,
        qs: &[f64],
        dim: usize,
        keepdim: bool,
        interp: QuantileInterp,
        ignore_nan: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let op = if ignore_nan {
            "nanquantile"
        } else {
            "quantile"
        };
        let (out_shape, axis_len) = validate_quantile_dim(&x, qs, dim, keepdim, ignore_nan)?;
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (outer, _, inner) = axis_layout_local(x.shape, dim);
        let slices = outer * inner;
        let numel = x.shape.checked_numel()?;

        let mut qs_bytes = Vec::with_capacity(qs.len() * 4);
        for &q in qs {
            qs_bytes.extend_from_slice(&(q as f32).to_le_bytes());
        }
        let qs_buf = self.pool.alloc_from_bytes(&qs_bytes)?;
        let qs_mem = require_raw_mem(&qs_buf)?;

        let scratch_v = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::F32, op)?)?;
        let sv_mem = require_raw_mem(&scratch_v)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;

        let o_u32 = to_u32(outer, "quantile outer")?;
        let a_u32 = to_u32(axis_len, "quantile axis_len")?;
        let in_u32 = to_u32(inner, "quantile inner")?;
        let nq_u32 = to_u32(qs.len(), "quantile num_qs")?;
        let ic_u32 = quantile_interp_code(interp);
        let ign_u32 = u32::from(ignore_nan);

        let (cu, hit) = self.launch_cached_kernel(
            "quantile_dim_f32",
            ORDER_STATS_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, qs_mem)?;
                ctx.set_arg_mem(k, 2, sv_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, o_u32)?;
                ctx.set_arg_u32(k, 6, a_u32)?;
                ctx.set_arg_u32(k, 7, in_u32)?;
                ctx.set_arg_u32(k, 8, nq_u32)?;
                ctx.set_arg_u32(k, 9, ic_u32)?;
                ctx.set_arg_u32(k, 10, ign_u32)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        drop(qs_buf);
        drop(scratch_v);
        Ok((out_shape, out, cu, hit))
    }

    pub(crate) fn run_nan_reduce_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_mean: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let op = if is_mean { "nanmean" } else { "nansum" };
        let out_shape = validate_nan_reduce_dim(&x, dim, keepdim, is_mean)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if !is_mean && matches!(x.dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64) {
            if x.shape.rank() == 0 {
                let Some((out, cu, hit)) = self.materialize_contiguous(x)? else {
                    return Err(FireError::BackendError(
                        "nansum: failed to materialize 0-D integer tensor on iGPU".into(),
                    ));
                };
                return Ok((out_shape, out, cu, hit));
            }
            return self.run_int_reduce(x, dim, keepdim, 0, x.dtype);
        }
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;

        let (outer, axis_len, inner) = axis_layout_local(x.shape, dim);
        if axis_len == 0 {
            let (out, cu, hit) = if x.dtype.is_floating_point() {
                let fill_val = if is_mean { f32::NAN } else { 0.0f32 };
                self.dropin_fill_float(out_numel, x.dtype, fill_val)?
            } else {
                self.dropin_fill_int(out_numel, x.dtype, 0)?
            };
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let slices = outer * inner;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let o_u32 = to_u32(outer, "nan_reduce outer")?;
        let a_u32 = to_u32(axis_len, "nan_reduce axis_len")?;
        let in_u32 = to_u32(inner, "nan_reduce inner")?;

        let (cu, hit) = if x.dtype.is_floating_point() {
            let mean_u32 = u32::from(is_mean);
            self.launch_cached_kernel(
                "nan_reduce_dim_f32",
                NAN_REDUCE_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, o_u32)?;
                    ctx.set_arg_u32(k, 4, a_u32)?;
                    ctx.set_arg_u32(k, 5, in_u32)?;
                    ctx.set_arg_u32(k, 6, mean_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        } else {
            self.launch_cached_kernel(
                "nan_reduce_dim_i64",
                NAN_REDUCE_SRC,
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
            )?
        };
        Ok((out_shape, out, cu, hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_order_stat_u64(
        &self,
        x: TensorView<'_>,
        dim: usize,
        out_shape: Shape,
        axis_len: usize,
        op_kind: u32,
        target_idx: usize,
        op: &str,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let out_numel = out_shape.checked_numel()?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (outer, _, inner) = axis_layout_local(x.shape, dim);
        let slices = outer * inner;
        let numel = x.shape.checked_numel()?;

        let out_v = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, DType::U64, op)?)?;
        let out_i = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, DType::I64, op)?)?;
        let scratch_v = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::U64, op)?)?;
        let scratch_i = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, DType::I32, op)?)?;
        let ov_mem = require_raw_mem(&out_v)?;
        let oi_mem = require_raw_mem(&out_i)?;
        let sv_mem = require_raw_mem(&scratch_v)?;
        let si_mem = require_raw_mem(&scratch_i)?;

        let o_u32 = to_u32(outer, "order_stat_u64 outer")?;
        let a_u32 = to_u32(axis_len, "order_stat_u64 axis_len")?;
        let in_u32 = to_u32(inner, "order_stat_u64 inner")?;
        let tgt_u32 = to_u32(target_idx, "order_stat_u64 target_idx")?;

        let (cu, hit) = self.launch_cached_kernel(
            "dropin_order_stat_u64",
            DROPIN_EXT_INT_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, sv_mem)?;
                ctx.set_arg_mem(k, 2, si_mem)?;
                ctx.set_arg_mem(k, 3, ov_mem)?;
                ctx.set_arg_mem(k, 4, oi_mem)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, o_u32)?;
                ctx.set_arg_u32(k, 7, a_u32)?;
                ctx.set_arg_u32(k, 8, in_u32)?;
                ctx.set_arg_u32(k, 9, op_kind)?;
                ctx.set_arg_u32(k, 10, tgt_u32)
            },
        )?;
        drop(scratch_v);
        drop(scratch_i);
        Ok((out_shape, out_v, out_i, cu, hit))
    }
}
