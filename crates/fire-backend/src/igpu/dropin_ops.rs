//! Wave 11 OpenCL 3.0 iGPU runtime launchers (`cpu_fallback_ops == 0`) for all 14 drop-in ops.
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::dropin_ops::{
    checked_out_bytes, empty_segment_value_f64, empty_segment_value_i64,
    ensure_chebyshev_degree_dtype, ensure_pred_dtype, ensure_real_scalar_dtype,
    validate_isclose_tolerances, validate_kthvalue_dim, validate_nan_reduce_dim,
    validate_order_stat_dim, validate_quantile_dim, validate_scatter_reduce,
    validate_scatter_reduce_backward, validate_segment_reduce, validate_segment_reduce_backward,
};
use crate::cpu::ensure_float_dtype;
use crate::dispatch_dropin::{
    DropinChebKind, DropinPredOp, DropinSpecialUnaryOp, QuantileInterp, ScatterReduceMode,
    SegmentReduceMode,
};
use crate::igpu::dropin_kernels::{
    dropin_cheb_kind_code, dropin_pred_code, dropin_scalar_dtype_code, dropin_special_unary_code,
    quantile_interp_code, scatter_reduce_mode_code, segment_reduce_mode_code, DROPIN_CHEBYSHEV_SRC,
    DROPIN_PRED_SRC, DROPIN_SPECIAL_UNARY_SRC, ISCLOSE_SRC, LOGICAL_XOR_SRC, NAN_REDUCE_SRC,
    ORDER_STATS_SRC, SCATTER_REDUCE_SRC, SEGMENT_REDUCE_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds,
    IgpuContext,
};
use crate::TensorView;

#[inline]
fn axis_layout_local(shape: &Shape, dim: usize) -> (usize, usize, usize) {
    let dims = shape.dims();
    if dims.is_empty() {
        (1, 1, 1)
    } else {
        let outer: usize = dims[..dim].iter().copied().product();
        let axis_len = dims[dim];
        let inner: usize = dims[dim + 1..].iter().copied().product();
        (outer, axis_len, inner)
    }
}

fn pack_scatter_meta(
    in_shape: &Shape,
    idx_shape: &Shape,
    src_shape: &Shape,
) -> FireResult<Vec<u8>> {
    let rank = in_shape.rank();
    if rank == 0 {
        return Ok(1u32.to_le_bytes().to_vec());
    }
    let in_s = Strides::contiguous(in_shape);
    let idx_s = Strides::contiguous(idx_shape);
    let src_s = Strides::contiguous(src_shape);
    let mut bytes = Vec::with_capacity(rank * 16);
    for &d in idx_shape.dims() {
        bytes.extend_from_slice(&to_u32(d, "scatter idx_dim")?.to_le_bytes());
    }
    for &s in in_s.as_slice() {
        bytes.extend_from_slice(&to_u32(s, "scatter in_stride")?.to_le_bytes());
    }
    for &s in idx_s.as_slice() {
        bytes.extend_from_slice(&to_u32(s, "scatter idx_stride")?.to_le_bytes());
    }
    for &s in src_s.as_slice() {
        bytes.extend_from_slice(&to_u32(s, "scatter src_stride")?.to_le_bytes());
    }
    Ok(bytes)
}

impl IgpuContext {
    fn dropin_fill_float(
        &self,
        numel: usize,
        dtype: DType,
        val: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = dropin_scalar_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = checked_out_bytes(numel, dtype, "dropin_fill_float")?;
        if val.to_bits() == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "dropin_fill_float numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "dropin_fill_f32",
            NAN_REDUCE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_f32(k, 2, val)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn dropin_fill_int(
        &self,
        numel: usize,
        dtype: DType,
        val: i64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = dropin_scalar_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = checked_out_bytes(numel, dtype, "dropin_fill_int")?;
        if val == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "dropin_fill_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "dropin_fill_i64",
            NAN_REDUCE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_i64(k, 2, val)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn dropin_cast_f32_to_any_float(
        &self,
        src_f32: &IgpuBuffer,
        numel: usize,
        dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = dropin_scalar_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let src_mem = require_raw_mem(src_f32)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, dtype, "dropin_cast")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "dropin_cast numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "dropin_cast_f32_to_float",
            SCATTER_REDUCE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, n_u32)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 1. Predicates: `isfinite`, `isposinf`, `isneginf`, `signbit`
    // ========================================================================

    pub(crate) fn run_dropin_pred(
        &self,
        op: DropinPredOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_pred_dtype(op, x.dtype)?;
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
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

    // ========================================================================
    // 2. Broadcasted Logical XOR
    // ========================================================================

    pub(crate) fn run_logical_xor(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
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

    // ========================================================================
    // 3. Broadcasted `isclose`
    // ========================================================================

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

    // ========================================================================
    // 4. Order Statistics: `median`, `nanmedian`, `kthvalue`, `mode`, `quantile`
    // ========================================================================

    pub(crate) fn run_median_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        ignore_nan: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = if ignore_nan { "nanmedian" } else { "median" };
        let (out_shape, axis_len) = validate_order_stat_dim(&x, dim, keepdim, op)?;
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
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
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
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
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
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

    // ========================================================================
    // 5. NaN Reductions: `nansum` & `nanmean`
    // ========================================================================

    pub(crate) fn run_nan_reduce_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_mean: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let op = if is_mean { "nanmean" } else { "nansum" };
        let out_shape = validate_nan_reduce_dim(&x, dim, keepdim, is_mean)?;
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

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

    // ========================================================================
    // 6. `scatter_reduce` & `scatter_reduce_backward`
    // ========================================================================

    pub(crate) fn run_scatter_reduce(
        &self,
        input: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: ScatterReduceMode,
        include_self: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_reduce(&input, dim, &index, &src, "scatter_reduce")?;
        let dtype_code = dropin_scalar_dtype_code(input.dtype)?;
        let idx_i64 = index_is_i64(index.dtype, "scatter_reduce")?;
        let idx_numel = index.shape.checked_numel()?;
        if idx_numel == 0 {
            let Some((out, cu, hit)) = self.materialize_contiguous(input)? else {
                return Err(FireError::BackendError(
                    "scatter_reduce: failed to materialize input on iGPU".into(),
                ));
            };
            return Ok((out, cu, hit));
        }

        let rank = input.shape.rank();
        let in_dim_size = if rank == 0 {
            1
        } else {
            input.shape.dims()[dim]
        };
        if in_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_reduce: non-empty index cannot scatter into dim {dim} of size 0"
            )));
        }

        let in_numel = input.shape.checked_numel()?;
        let (in_mem, in_off, _in_tmp) = self.ensure_contiguous_igpu(input)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, _src_tmp) = self.ensure_contiguous_igpu(src)?;

        let meta_bytes = pack_scatter_meta(input.shape, index.shape, src.shape)?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let counts =
            self.pool
                .alloc_zeroed(checked_out_bytes(in_numel, DType::I32, "scatter_reduce")?)?;
        let counts_mem = require_raw_mem(&counts)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let slices_idx: usize = if rank == 0 {
            1
        } else {
            index
                .shape
                .dims()
                .iter()
                .enumerate()
                .filter(|&(d, _)| d != dim)
                .map(|(_, &sz)| sz)
                .product()
        };

        let in_n_u32 = to_u32(in_numel, "scatter_reduce in_numel")?;
        let slices_u32 = to_u32(slices_idx, "scatter_reduce slices_idx")?;
        let rank_u32 = to_u32(rank, "scatter_reduce rank")?;
        let dim_u32 = to_u32(dim, "scatter_reduce dim")?;
        let in_dim_u32 = to_u32(in_dim_size, "scatter_reduce in_dim_size")?;
        let mode_u32 = scatter_reduce_mode_code(mode);
        let inc_u32 = u32::from(include_self);

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(in_numel, input.dtype, "scatter_reduce")?)?;
        let out_mem = require_raw_mem(&out)?;

        let mut total_cu = 0u64;
        let mut all_hit = true;

        if input.dtype.is_floating_point() {
            let acc = self.pool.alloc_uninit(checked_out_bytes(
                in_numel,
                DType::F32,
                "scatter_reduce",
            )?)?;
            let acc_mem = require_raw_mem(&acc)?;

            let (cu0, hit0) = self.launch_cached_kernel(
                "dropin_copy_to_f32",
                SCATTER_REDUCE_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, in_mem)?;
                    ctx.set_arg_mem(k, 1, acc_mem)?;
                    ctx.set_arg_u32(k, 2, in_off)?;
                    ctx.set_arg_u32(k, 3, in_n_u32)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?;
            total_cu += cu0;
            all_hit &= hit0;

            let (cu1, hit1) = self.launch_cached_kernel(
                "dropin_scatter_fwd_f32",
                SCATTER_REDUCE_SRC,
                &[slices_idx],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, counts_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_mem(k, 5, meta_mem)?;
                    ctx.set_arg_u32(k, 6, idx_off)?;
                    ctx.set_arg_u32(k, 7, src_off)?;
                    ctx.set_arg_u32(k, 8, slices_u32)?;
                    ctx.set_arg_u32(k, 9, rank_u32)?;
                    ctx.set_arg_u32(k, 10, dim_u32)?;
                    ctx.set_arg_u32(k, 11, in_dim_u32)?;
                    ctx.set_arg_u32(k, 12, mode_u32)?;
                    ctx.set_arg_u32(k, 13, inc_u32)?;
                    ctx.set_arg_i32(k, 14, idx_i64)?;
                    ctx.set_arg_i32(k, 15, dtype_code)
                },
            )?;
            total_cu += cu1;
            all_hit &= hit1;

            let oob_bytes = oob_buf.read_to_host_bytes()?;
            if oob_bytes.len() >= 4
                && u32::from_le_bytes([oob_bytes[0], oob_bytes[1], oob_bytes[2], oob_bytes[3]]) != 0
            {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_reduce: index out of bounds for dim {dim} with size {in_dim_size}"
                )));
            }

            let (cu2, hit2) = self.launch_cached_kernel(
                "dropin_scatter_finalize_f32",
                SCATTER_REDUCE_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, acc_mem)?;
                    ctx.set_arg_mem(k, 1, counts_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, in_n_u32)?;
                    ctx.set_arg_u32(k, 4, mode_u32)?;
                    ctx.set_arg_u32(k, 5, inc_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?;
            total_cu += cu2;
            all_hit &= hit2;
            drop(acc);
        } else {
            let acc = self.pool.alloc_uninit(checked_out_bytes(
                in_numel,
                DType::I64,
                "scatter_reduce",
            )?)?;
            let acc_mem = require_raw_mem(&acc)?;

            let (cu0, hit0) = self.launch_cached_kernel(
                "dropin_copy_to_i64",
                SCATTER_REDUCE_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, in_mem)?;
                    ctx.set_arg_mem(k, 1, acc_mem)?;
                    ctx.set_arg_u32(k, 2, in_off)?;
                    ctx.set_arg_u32(k, 3, in_n_u32)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?;
            total_cu += cu0;
            all_hit &= hit0;

            let (cu1, hit1) = self.launch_cached_kernel(
                "dropin_scatter_fwd_i64",
                SCATTER_REDUCE_SRC,
                &[slices_idx],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, counts_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_mem(k, 5, meta_mem)?;
                    ctx.set_arg_u32(k, 6, idx_off)?;
                    ctx.set_arg_u32(k, 7, src_off)?;
                    ctx.set_arg_u32(k, 8, slices_u32)?;
                    ctx.set_arg_u32(k, 9, rank_u32)?;
                    ctx.set_arg_u32(k, 10, dim_u32)?;
                    ctx.set_arg_u32(k, 11, in_dim_u32)?;
                    ctx.set_arg_u32(k, 12, mode_u32)?;
                    ctx.set_arg_u32(k, 13, inc_u32)?;
                    ctx.set_arg_i32(k, 14, idx_i64)?;
                    ctx.set_arg_i32(k, 15, dtype_code)
                },
            )?;
            total_cu += cu1;
            all_hit &= hit1;

            let oob_bytes = oob_buf.read_to_host_bytes()?;
            if oob_bytes.len() >= 4
                && u32::from_le_bytes([oob_bytes[0], oob_bytes[1], oob_bytes[2], oob_bytes[3]]) != 0
            {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_reduce: index out of bounds for dim {dim} with size {in_dim_size}"
                )));
            }

            let (cu2, hit2) = self.launch_cached_kernel(
                "dropin_scatter_finalize_i64",
                SCATTER_REDUCE_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, acc_mem)?;
                    ctx.set_arg_mem(k, 1, counts_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, in_n_u32)?;
                    ctx.set_arg_u32(k, 4, mode_u32)?;
                    ctx.set_arg_u32(k, 5, inc_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?;
            total_cu += cu2;
            all_hit &= hit2;
            drop(acc);
        }

        drop(meta_buf);
        drop(counts);
        drop(oob_buf);
        Ok((out, total_cu, all_hit))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_scatter_reduce_backward(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        output: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: ScatterReduceMode,
        include_self: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        validate_scatter_reduce_backward(&grad_out, &input, &output, dim, &index, &src)?;
        let dtype_code = dropin_scalar_dtype_code(input.dtype)?;
        let idx_i64 = index_is_i64(index.dtype, "scatter_reduce_backward")?;
        let idx_numel = index.shape.checked_numel()?;
        let src_numel = src.shape.checked_numel()?;
        let in_numel = input.shape.checked_numel()?;
        let is_extrema = matches!(mode, ScatterReduceMode::Amax | ScatterReduceMode::Amin);

        if idx_numel == 0 {
            let gs = self.pool.alloc_zeroed(checked_out_bytes(
                src_numel,
                src.dtype,
                "scatter_reduce_backward",
            )?)?;
            if is_extrema && in_numel > 0 {
                let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
                let (out_mem, out_off, _out_tmp) = self.ensure_contiguous_igpu(output)?;
                let grad_in_f32 = self.pool.alloc_uninit(checked_out_bytes(
                    in_numel,
                    DType::F32,
                    "scatter_reduce_backward",
                )?)?;
                let gi_f32_mem = require_raw_mem(&grad_in_f32)?;
                let in_n_u32 = to_u32(in_numel, "scatter_reduce_bwd in_numel")?;
                let (mut total_cu, mut all_hit) = self.launch_cached_kernel(
                    "dropin_init_extrema_grad_in_f32",
                    SCATTER_REDUCE_SRC,
                    &[in_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, g_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_mem(k, 2, gi_f32_mem)?;
                        ctx.set_arg_u32(k, 3, g_off)?;
                        ctx.set_arg_u32(k, 4, out_off)?;
                        ctx.set_arg_u32(k, 5, in_n_u32)?;
                        ctx.set_arg_i32(k, 6, dtype_code)
                    },
                )?;
                if input.dtype == DType::F32 {
                    return Ok((grad_in_f32, gs, total_cu, all_hit));
                }
                let (gi, c_cu, c_hit) =
                    self.dropin_cast_f32_to_any_float(&grad_in_f32, in_numel, input.dtype)?;
                total_cu += c_cu;
                all_hit &= c_hit;
                return Ok((gi, gs, total_cu, all_hit));
            }
            let Some((gi, cu, hit)) = self.materialize_contiguous(grad_out)? else {
                return Err(FireError::BackendError(
                    "scatter_reduce_backward: failed to materialize grad_out on iGPU".into(),
                ));
            };
            return Ok((gi, gs, cu, hit));
        }

        let rank = input.shape.rank();
        let in_dim_size = if rank == 0 {
            1
        } else {
            input.shape.dims()[dim]
        };
        if in_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_reduce_backward: non-empty index cannot scatter into dim {dim} of size 0"
            )));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (in_mem, in_off, _in_tmp) = self.ensure_contiguous_igpu(input)?;
        let (out_mem, out_off, _out_tmp) = self.ensure_contiguous_igpu(output)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, _src_tmp) = self.ensure_contiguous_igpu(src)?;

        let meta_bytes = pack_scatter_meta(input.shape, index.shape, src.shape)?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let grad_in_f32 = self.pool.alloc_uninit(checked_out_bytes(
            in_numel,
            DType::F32,
            "scatter_reduce_backward",
        )?)?;
        let gi_f32_mem = require_raw_mem(&grad_in_f32)?;
        let grad_src_f32 = self.pool.alloc_zeroed(checked_out_bytes(
            src_numel,
            DType::F32,
            "scatter_reduce_backward",
        )?)?;
        let gs_f32_mem = require_raw_mem(&grad_src_f32)?;

        let counts = self.pool.alloc_zeroed(checked_out_bytes(
            in_numel,
            DType::I32,
            "scatter_reduce_backward",
        )?)?;
        let counts_mem = require_raw_mem(&counts)?;

        let aux_bytes = if matches!(
            mode,
            ScatterReduceMode::Prod | ScatterReduceMode::Amax | ScatterReduceMode::Amin
        ) {
            checked_out_bytes(in_numel, DType::I32, "scatter_reduce_backward")?
        } else {
            4
        };
        let aux_cnt = self.pool.alloc_uninit(aux_bytes)?;
        let aux_mem = require_raw_mem(&aux_cnt)?;

        let nz_bytes = if mode == ScatterReduceMode::Prod {
            checked_out_bytes(in_numel, DType::F32, "scatter_reduce_backward")?
        } else {
            4
        };
        let nz_prod = self.pool.alloc_uninit(nz_bytes)?;
        let nz_mem = require_raw_mem(&nz_prod)?;

        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let slices_idx: usize = if rank == 0 {
            1
        } else {
            index
                .shape
                .dims()
                .iter()
                .enumerate()
                .filter(|&(d, _)| d != dim)
                .map(|(_, &sz)| sz)
                .product()
        };

        let in_n_u32 = to_u32(in_numel, "scatter_reduce_bwd in_numel")?;
        let slices_u32 = to_u32(slices_idx, "scatter_reduce_bwd slices_idx")?;
        let rank_u32 = to_u32(rank, "scatter_reduce_bwd rank")?;
        let dim_u32 = to_u32(dim, "scatter_reduce_bwd dim")?;
        let in_dim_u32 = to_u32(in_dim_size, "scatter_reduce_bwd in_dim_size")?;
        let mode_u32 = scatter_reduce_mode_code(mode);
        let inc_u32 = u32::from(include_self);

        let mut total_cu = 0u64;
        let mut all_hit = true;

        let (cu0, hit0) = if is_extrema {
            self.launch_cached_kernel(
                "dropin_init_extrema_grad_in_f32",
                SCATTER_REDUCE_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, g_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, gi_f32_mem)?;
                    ctx.set_arg_u32(k, 3, g_off)?;
                    ctx.set_arg_u32(k, 4, out_off)?;
                    ctx.set_arg_u32(k, 5, in_n_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?
        } else {
            self.launch_cached_kernel(
                "dropin_copy_to_f32",
                SCATTER_REDUCE_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, g_mem)?;
                    ctx.set_arg_mem(k, 1, gi_f32_mem)?;
                    ctx.set_arg_u32(k, 2, g_off)?;
                    ctx.set_arg_u32(k, 3, in_n_u32)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?
        };
        total_cu += cu0;
        all_hit &= hit0;

        let (cu1, hit1) = self.launch_cached_kernel(
            "dropin_scatter_bwd_f32",
            SCATTER_REDUCE_SRC,
            &[slices_idx],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, in_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, idx_mem)?;
                ctx.set_arg_mem(k, 4, src_mem)?;
                ctx.set_arg_mem(k, 5, gi_f32_mem)?;
                ctx.set_arg_mem(k, 6, gs_f32_mem)?;
                ctx.set_arg_mem(k, 7, counts_mem)?;
                ctx.set_arg_mem(k, 8, aux_mem)?;
                ctx.set_arg_mem(k, 9, nz_mem)?;
                ctx.set_arg_mem(k, 10, oob_mem)?;
                ctx.set_arg_mem(k, 11, meta_mem)?;
                ctx.set_arg_u32(k, 12, g_off)?;
                ctx.set_arg_u32(k, 13, in_off)?;
                ctx.set_arg_u32(k, 14, out_off)?;
                ctx.set_arg_u32(k, 15, idx_off)?;
                ctx.set_arg_u32(k, 16, src_off)?;
                ctx.set_arg_u32(k, 17, slices_u32)?;
                ctx.set_arg_u32(k, 18, rank_u32)?;
                ctx.set_arg_u32(k, 19, dim_u32)?;
                ctx.set_arg_u32(k, 20, in_dim_u32)?;
                ctx.set_arg_u32(k, 21, mode_u32)?;
                ctx.set_arg_u32(k, 22, inc_u32)?;
                ctx.set_arg_i32(k, 23, idx_i64)?;
                ctx.set_arg_i32(k, 24, dtype_code)
            },
        )?;
        total_cu += cu1;
        all_hit &= hit1;

        let oob_bytes = oob_buf.read_to_host_bytes()?;
        if oob_bytes.len() >= 4
            && u32::from_le_bytes([oob_bytes[0], oob_bytes[1], oob_bytes[2], oob_bytes[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "scatter_reduce_backward: index out of bounds for dim {dim} with size {in_dim_size}"
            )));
        }

        drop(meta_buf);
        drop(counts);
        drop(aux_cnt);
        drop(nz_prod);
        drop(oob_buf);

        if input.dtype == DType::F32 {
            Ok((grad_in_f32, grad_src_f32, total_cu, all_hit))
        } else {
            let (gi, c_cu1, c_hit1) =
                self.dropin_cast_f32_to_any_float(&grad_in_f32, in_numel, input.dtype)?;
            let (gs, c_cu2, c_hit2) =
                self.dropin_cast_f32_to_any_float(&grad_src_f32, src_numel, src.dtype)?;
            total_cu += c_cu1 + c_cu2;
            all_hit &= c_hit1 & c_hit2;
            Ok((gi, gs, total_cu, all_hit))
        }
    }

    // ========================================================================
    // 7. `segment_reduce` & `segment_reduce_backward`
    // ========================================================================

    pub(crate) fn run_segment_reduce(
        &self,
        data: TensorView<'_>,
        lengths: &[usize],
        axis: usize,
        mode: SegmentReduceMode,
        initial: Option<f64>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_shape = validate_segment_reduce(&data, lengths, axis, mode, "segment_reduce")?;
        let dtype_code = dropin_scalar_dtype_code(data.dtype)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let data_numel = data.shape.checked_numel()?;
        if data_numel == 0 {
            // Every segment has length 0: fill output with empty-segment value without touching data.
            let (out, cu, hit) = if data.dtype.is_floating_point() {
                self.dropin_fill_float(
                    out_numel,
                    data.dtype,
                    empty_segment_value_f64(mode, initial) as f32,
                )?
            } else {
                self.dropin_fill_int(
                    out_numel,
                    data.dtype,
                    empty_segment_value_i64(mode, data.dtype, initial),
                )?
            };
            return Ok((out_shape, out, cu, hit));
        }

        let (d_mem, d_off, _d_tmp) = self.ensure_contiguous_igpu(data)?;
        let (outer, axis_len, inner) = axis_layout_local(data.shape, axis);
        let num_segs = lengths.len();

        let mut off_bytes = Vec::with_capacity(num_segs * 4);
        let mut len_bytes = Vec::with_capacity(num_segs * 4);
        let mut running = 0usize;
        for &l in lengths {
            off_bytes.extend_from_slice(&to_u32(running, "segment_reduce offset")?.to_le_bytes());
            len_bytes.extend_from_slice(&to_u32(l, "segment_reduce len")?.to_le_bytes());
            running += l;
        }
        let off_buf = self.pool.alloc_from_bytes(&off_bytes)?;
        let len_buf = self.pool.alloc_from_bytes(&len_bytes)?;
        let off_mem = require_raw_mem(&off_buf)?;
        let len_mem = require_raw_mem(&len_buf)?;

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, data.dtype, "segment_reduce")?)?;
        let out_mem = require_raw_mem(&out)?;

        let o_u32 = to_u32(outer, "segment_reduce outer")?;
        let a_u32 = to_u32(axis_len, "segment_reduce axis_len")?;
        let ns_u32 = to_u32(num_segs, "segment_reduce num_segs")?;
        let in_u32 = to_u32(inner, "segment_reduce inner")?;
        let mode_u32 = segment_reduce_mode_code(mode);
        let has_init = u32::from(initial.is_some());

        let (cu, hit) = if data.dtype.is_floating_point() {
            let init_f32 = initial.unwrap_or(0.0) as f32;
            self.launch_cached_kernel(
                "segment_reduce_fwd_f32",
                SEGMENT_REDUCE_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, d_mem)?;
                    ctx.set_arg_mem(k, 1, off_mem)?;
                    ctx.set_arg_mem(k, 2, len_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, d_off)?;
                    ctx.set_arg_u32(k, 5, o_u32)?;
                    ctx.set_arg_u32(k, 6, a_u32)?;
                    ctx.set_arg_u32(k, 7, ns_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_u32(k, 9, mode_u32)?;
                    ctx.set_arg_u32(k, 10, has_init)?;
                    ctx.set_arg_f32(k, 11, init_f32)?;
                    ctx.set_arg_i32(k, 12, dtype_code)
                },
            )?
        } else {
            let init_i64 = initial.unwrap_or(0.0) as i64;
            self.launch_cached_kernel(
                "segment_reduce_fwd_i64",
                SEGMENT_REDUCE_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, d_mem)?;
                    ctx.set_arg_mem(k, 1, off_mem)?;
                    ctx.set_arg_mem(k, 2, len_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, d_off)?;
                    ctx.set_arg_u32(k, 5, o_u32)?;
                    ctx.set_arg_u32(k, 6, a_u32)?;
                    ctx.set_arg_u32(k, 7, ns_u32)?;
                    ctx.set_arg_u32(k, 8, in_u32)?;
                    ctx.set_arg_u32(k, 9, mode_u32)?;
                    ctx.set_arg_u32(k, 10, has_init)?;
                    ctx.set_arg_i64(k, 11, init_i64)?;
                    ctx.set_arg_i32(k, 12, dtype_code)
                },
            )?
        };
        drop(off_buf);
        drop(len_buf);
        Ok((out_shape, out, cu, hit))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_segment_reduce_backward(
        &self,
        grad_out: TensorView<'_>,
        data: TensorView<'_>,
        output: TensorView<'_>,
        lengths: &[usize],
        axis: usize,
        mode: SegmentReduceMode,
        initial: Option<f64>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let out_shape =
            validate_segment_reduce_backward(&grad_out, &data, &output, lengths, axis, mode)?;
        let dtype_code = dropin_scalar_dtype_code(data.dtype)?;
        let data_numel = data.shape.checked_numel()?;
        if data_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out_numel = out_shape.checked_numel()?;
        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (d_mem, d_off, _d_tmp) = self.ensure_contiguous_igpu(data)?;
        let (o_mem, o_off, _o_tmp) = self.ensure_contiguous_igpu(output)?;

        let (outer, axis_len, inner) = axis_layout_local(data.shape, axis);
        let num_segs = lengths.len();

        let mut off_bytes = Vec::with_capacity(num_segs * 4);
        let mut len_bytes = Vec::with_capacity(num_segs * 4);
        let mut running = 0usize;
        for &l in lengths {
            off_bytes.extend_from_slice(&to_u32(running, "segment_bwd offset")?.to_le_bytes());
            len_bytes.extend_from_slice(&to_u32(l, "segment_bwd len")?.to_le_bytes());
            running += l;
        }
        let off_buf = self.pool.alloc_from_bytes(&off_bytes)?;
        let len_buf = self.pool.alloc_from_bytes(&len_bytes)?;
        let off_mem = require_raw_mem(&off_buf)?;
        let len_mem = require_raw_mem(&len_buf)?;

        let grad_data = self.pool.alloc_uninit(checked_out_bytes(
            data_numel,
            data.dtype,
            "segment_reduce_backward",
        )?)?;
        let gd_mem = require_raw_mem(&grad_data)?;

        let o_u32 = to_u32(outer, "segment_bwd outer")?;
        let a_u32 = to_u32(axis_len, "segment_bwd axis_len")?;
        let ns_u32 = to_u32(num_segs, "segment_bwd num_segs")?;
        let in_u32 = to_u32(inner, "segment_bwd inner")?;
        let mode_u32 = segment_reduce_mode_code(mode);
        let has_init = u32::from(initial.is_some());
        let init_f32 = initial.unwrap_or(0.0) as f32;

        let (cu, hit) = self.launch_cached_kernel(
            "segment_reduce_bwd_f32",
            SEGMENT_REDUCE_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, d_mem)?;
                ctx.set_arg_mem(k, 2, o_mem)?;
                ctx.set_arg_mem(k, 3, off_mem)?;
                ctx.set_arg_mem(k, 4, len_mem)?;
                ctx.set_arg_mem(k, 5, gd_mem)?;
                ctx.set_arg_u32(k, 6, g_off)?;
                ctx.set_arg_u32(k, 7, d_off)?;
                ctx.set_arg_u32(k, 8, o_off)?;
                ctx.set_arg_u32(k, 9, o_u32)?;
                ctx.set_arg_u32(k, 10, a_u32)?;
                ctx.set_arg_u32(k, 11, ns_u32)?;
                ctx.set_arg_u32(k, 12, in_u32)?;
                ctx.set_arg_u32(k, 13, mode_u32)?;
                ctx.set_arg_u32(k, 14, has_init)?;
                ctx.set_arg_f32(k, 15, init_f32)?;
                ctx.set_arg_i32(k, 16, dtype_code)
            },
        )?;
        drop(off_buf);
        drop(len_buf);
        Ok((grad_data, cu, hit))
    }

    // ========================================================================
    // 8. Special Math Unary Tails & Chebyshev Families
    // ========================================================================

    pub(crate) fn run_dropin_special_unary(
        &self,
        op: DropinSpecialUnaryOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_float_dtype(x.dtype, "dropin_special_unary")?;
        let dtype_code = dropin_scalar_dtype_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, x.dtype, "dropin_special_unary")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "dropin_special_unary numel")?;
        let op_code = dropin_special_unary_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "dropin_special_unary_float",
            DROPIN_SPECIAL_UNARY_SRC,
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

    pub(crate) fn run_dropin_chebyshev(
        &self,
        kind: DropinChebKind,
        x: TensorView<'_>,
        n_view: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_float_dtype(x.dtype, "dropin_chebyshev")?;
        ensure_chebyshev_degree_dtype(n_view.dtype)?;
        let x_code = dropin_scalar_dtype_code(x.dtype)?;
        let n_code = dropin_scalar_dtype_code(n_view.dtype)?;
        let x_strides = x.strides.expand(x.shape, out_shape)?;
        let n_strides = n_view.strides.expand(n_view.shape, out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let n_buf = require_igpu_buf(&n_view)?;
        let x_es = x.dtype.byte_size();
        let n_es = n_view.dtype.byte_size();
        validate_view_bounds(x.offset, out_shape, &x_strides, x_es, x_buf.len())?;
        validate_view_bounds(n_view.offset, out_shape, &n_strides, n_es, n_buf.len())?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, "dropin_chebyshev")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "dropin_chebyshev numel")?;
        let kind_code = dropin_cheb_kind_code(kind);
        let dense = x.shape == out_shape
            && n_view.shape == out_shape
            && x.is_contiguous()
            && n_view.is_contiguous();

        if dense {
            let x_mem = require_raw_mem(x_buf)?;
            let n_mem = require_raw_mem(n_buf)?;
            let x_off = to_u32(x.offset, "dropin_chebyshev x_off")?;
            let n_off = to_u32(n_view.offset, "dropin_chebyshev n_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "dropin_chebyshev_dense",
                DROPIN_CHEBYSHEV_SRC,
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
                    ctx.set_arg_i32(k, 7, x_code)?;
                    ctx.set_arg_i32(k, 8, n_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let x_mem = require_raw_mem(x_buf)?;
            let n_mem = require_raw_mem(n_buf)?;
            let x_off = to_u32(x.offset, "dropin_chebyshev x_off")?;
            let n_off = to_u32(n_view.offset, "dropin_chebyshev n_off")?;
            let rank = to_u32(out_shape.rank(), "dropin_chebyshev rank")?;
            let dims8 = pack_u32_8(out_shape.dims(), "dropin_chebyshev dims")?;
            let xs8 = pack_u32_8(x_strides.as_slice(), "dropin_chebyshev x_strides")?;
            let ns8 = pack_u32_8(n_strides.as_slice(), "dropin_chebyshev n_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "dropin_chebyshev_bcast",
                DROPIN_CHEBYSHEV_SRC,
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
                    ctx.set_arg_i32(k, 8, x_code)?;
                    ctx.set_arg_i32(k, 9, n_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (10 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (18 + i) as u32, xs8[i])?;
                        ctx.set_arg_u32(k, (26 + i) as u32, ns8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let (x_mat, _, _) = self.strided_copy_any(x_buf, x_es, x.offset, out_shape, &x_strides)?;
        let (n_mat, _, _) =
            self.strided_copy_any(n_buf, n_es, n_view.offset, out_shape, &n_strides)?;
        let x_mem = require_raw_mem(&x_mat)?;
        let n_mem = require_raw_mem(&n_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "dropin_chebyshev_dense",
            DROPIN_CHEBYSHEV_SRC,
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
                ctx.set_arg_i32(k, 7, x_code)?;
                ctx.set_arg_i32(k, 8, n_code)
            },
        )?;
        drop(x_mat);
        drop(n_mat);
        Ok((out, cu, hit))
    }
}
