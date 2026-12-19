use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::comp_tensor_ops::{
    checked_out_bytes, ensure_comp_int_dtype, ensure_int_dtype, ensure_int_or_bool_dtype,
    ensure_real_scalar_dtype, f64_to_exact_i64, validate_cdist, validate_cdist_backward,
    validate_cumextremum_backward, validate_dim_or_scalar, validate_histc, validate_histogram,
    validate_logcumsumexp_backward, validate_searchsorted,
};
use crate::cpu::ensure_float_dtype;
use crate::dispatch_comp_tensor::{CompFloatBinaryOp, CompIntBinaryOp};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

use super::sources::{
    BITWISE_NOT_SRC, CDIST_BWD_SRC, CDIST_FWD_SRC, COMP_FLOAT_BIN_SRC, COMP_INT_BIN_SRC,
    CUMEXTREMUM_BWD_SRC, CUMEXTREMUM_FWD_SRC, FREXP_SRC, HISTC_SRC, HISTOGRAM_SRC, HIST_MINMAX_SRC,
    ISIN_SRC, LDEXP_SRC, LOGCUMSUMEXP_BWD_SRC, LOGCUMSUMEXP_FWD_SRC, SEARCHSORTED_SRC,
};
use super::{f32_range_fits, igpu_scalar_dtype_code};

#[inline]
fn cdist_p_mode_and_val(p: f64) -> (u32, f32) {
    if p == 0.0 {
        (0, 0.0)
    } else if p == 1.0 {
        (1, 1.0)
    } else if p == 2.0 {
        (2, 2.0)
    } else if p.is_infinite() {
        (3, f32::INFINITY)
    } else {
        (4, p as f32)
    }
}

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
    /// Packs `[batch_dims..., b1_strides..., b2_strides...]` as little-endian `u32` metadata on device.
    fn upload_cdist_batch_meta(
        &self,
        out_batch: &Shape,
        b1_strides: &[usize],
        b2_strides: &[usize],
    ) -> FireResult<Option<IgpuBuffer>> {
        let br = out_batch.rank();
        if br == 0 {
            return Ok(None);
        }
        let mut bytes = Vec::with_capacity(br * 3 * 4);
        for &d in out_batch.dims() {
            bytes.extend_from_slice(&to_u32(d, "cdist batch dim")?.to_le_bytes());
        }
        for &s in b1_strides {
            bytes.extend_from_slice(&to_u32(s, "cdist b1 batch stride")?.to_le_bytes());
        }
        for &s in b2_strides {
            bytes.extend_from_slice(&to_u32(s, "cdist b2 batch stride")?.to_le_bytes());
        }
        Ok(Some(self.pool.alloc_from_bytes(&bytes)?))
    }

    /// Runs `cdist` forward natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_cdist(
        &self,
        x1: TensorView<'_>,
        x2: TensorView<'_>,
        p: f64,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let spec = validate_cdist(&x1, &x2, p, "cdist")?;
        let dtype_code = float_dtype_code(x1.dtype)?;
        let out_numel = spec.out_shape.checked_numel()?;
        if out_numel == 0 || spec.m_cols == 0 {
            let out = self
                .pool
                .alloc_zeroed(checked_out_bytes(out_numel, x1.dtype, "cdist")?)?;
            return Ok((spec.out_shape, out, 0, true));
        }

        let (x1_mem, x1_off, _x1_tmp) = self.ensure_contiguous_igpu(x1)?;
        let (x2_mem, x2_off, _x2_tmp) = self.ensure_contiguous_igpu(x2)?;
        let meta_opt = self.upload_cdist_batch_meta(
            &spec.out_batch,
            spec.b1_strides.as_slice(),
            spec.b2_strides.as_slice(),
        )?;
        let meta_mem = match meta_opt.as_ref() {
            Some(buf) => require_raw_mem(buf)?,
            None => x1_mem,
        };

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x1.dtype, "cdist")?)?;
        let out_mem = require_raw_mem(&out)?;

        let br_u32 = to_u32(spec.out_batch.rank(), "cdist batch_rank")?;
        let bn_u32 = to_u32(spec.batch_numel, "cdist batch_numel")?;
        let p_u32 = to_u32(spec.p_rows, "cdist P")?;
        let r_u32 = to_u32(spec.r_rows, "cdist R")?;
        let m_u32 = to_u32(spec.m_cols, "cdist M")?;
        let (p_mode, p_val) = cdist_p_mode_and_val(p);

        let (cu, hit) = self.launch_cached_kernel(
            "cdist_fwd_float",
            CDIST_FWD_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x1_mem)?;
                ctx.set_arg_mem(k, 1, x2_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, meta_mem)?;
                ctx.set_arg_u32(k, 4, x1_off)?;
                ctx.set_arg_u32(k, 5, x2_off)?;
                ctx.set_arg_u32(k, 6, br_u32)?;
                ctx.set_arg_u32(k, 7, bn_u32)?;
                ctx.set_arg_u32(k, 8, p_u32)?;
                ctx.set_arg_u32(k, 9, r_u32)?;
                ctx.set_arg_u32(k, 10, m_u32)?;
                ctx.set_arg_u32(k, 11, p_mode)?;
                ctx.set_arg_f32(k, 12, p_val)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;
        Ok((spec.out_shape, out, cu, hit))
    }

    /// Runs `cdist` backward `(grad_x1, grad_x2)` natively on OpenCL iGPU for `F32`/`F16`/`BF16`.
    pub(crate) fn run_cdist_backward(
        &self,
        grad_out: TensorView<'_>,
        x1: TensorView<'_>,
        x2: TensorView<'_>,
        dist: TensorView<'_>,
        p: f64,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let spec = validate_cdist_backward(&grad_out, &x1, &x2, &dist, p)?;
        let dtype_code = float_dtype_code(x1.dtype)?;
        let x1_numel = x1.shape.checked_numel()?;
        let x2_numel = x2.shape.checked_numel()?;
        let out_numel = spec.out_shape.checked_numel()?;
        if out_numel == 0 || spec.m_cols == 0 || p == 0.0 {
            let gx1 =
                self.pool
                    .alloc_zeroed(checked_out_bytes(x1_numel, x1.dtype, "cdist_backward")?)?;
            let gx2 =
                self.pool
                    .alloc_zeroed(checked_out_bytes(x2_numel, x2.dtype, "cdist_backward")?)?;
            return Ok((gx1, gx2, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x1_mem, x1_off, _x1_tmp) = self.ensure_contiguous_igpu(x1)?;
        let (x2_mem, x2_off, _x2_tmp) = self.ensure_contiguous_igpu(x2)?;
        let (d_mem, d_off, _d_tmp) = self.ensure_contiguous_igpu(dist)?;
        let meta_opt = self.upload_cdist_batch_meta(
            &spec.out_batch,
            spec.b1_strides.as_slice(),
            spec.b2_strides.as_slice(),
        )?;
        let meta_mem = match meta_opt.as_ref() {
            Some(buf) => require_raw_mem(buf)?,
            None => x1_mem,
        };

        let br_u32 = to_u32(spec.out_batch.rank(), "cdist_bwd batch_rank")?;
        let bn_u32 = to_u32(spec.batch_numel, "cdist_bwd batch_numel")?;
        let p_u32 = to_u32(spec.p_rows, "cdist_bwd P")?;
        let r_u32 = to_u32(spec.r_rows, "cdist_bwd R")?;
        let m_u32 = to_u32(spec.m_cols, "cdist_bwd M")?;
        let (p_mode, p_val) = cdist_p_mode_and_val(p);

        let x1_bcast = spec.b1_shape.checked_numel()? != spec.batch_numel;
        let x2_bcast = spec.b2_shape.checked_numel()? != spec.batch_numel;

        let gx1_work = spec.batch_numel * spec.p_rows * spec.m_cols;
        let gx1_raw = if x1_bcast {
            self.pool
                .alloc_zeroed(checked_out_bytes(x1_numel, DType::F32, "cdist_backward")?)?
        } else {
            self.pool
                .alloc_uninit(checked_out_bytes(x1_numel, x1.dtype, "cdist_backward")?)?
        };
        let gx1_mem = require_raw_mem(&gx1_raw)?;
        let (cu1, hit1) = self.launch_cached_kernel(
            "cdist_bwd_x1_float",
            CDIST_BWD_SRC,
            &[gx1_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x1_mem)?;
                ctx.set_arg_mem(k, 2, x2_mem)?;
                ctx.set_arg_mem(k, 3, d_mem)?;
                ctx.set_arg_mem(k, 4, gx1_mem)?;
                ctx.set_arg_mem(k, 5, meta_mem)?;
                ctx.set_arg_u32(k, 6, g_off)?;
                ctx.set_arg_u32(k, 7, x1_off)?;
                ctx.set_arg_u32(k, 8, x2_off)?;
                ctx.set_arg_u32(k, 9, d_off)?;
                ctx.set_arg_u32(k, 10, br_u32)?;
                ctx.set_arg_u32(k, 11, bn_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, r_u32)?;
                ctx.set_arg_u32(k, 14, m_u32)?;
                ctx.set_arg_u32(k, 15, p_mode)?;
                ctx.set_arg_f32(k, 16, p_val)?;
                ctx.set_arg_u32(k, 17, u32::from(x1_bcast))?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        let gx1 = if x1_bcast && x1.dtype != DType::F32 {
            let (casted, _, _) = self.cast_f32_to_dtype(&gx1_raw, x1_numel, x1.dtype)?;
            casted
        } else {
            gx1_raw
        };

        let gx2_work = spec.batch_numel * spec.r_rows * spec.m_cols;
        let gx2_raw = if x2_bcast {
            self.pool
                .alloc_zeroed(checked_out_bytes(x2_numel, DType::F32, "cdist_backward")?)?
        } else {
            self.pool
                .alloc_uninit(checked_out_bytes(x2_numel, x2.dtype, "cdist_backward")?)?
        };
        let gx2_mem = require_raw_mem(&gx2_raw)?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "cdist_bwd_x2_float",
            CDIST_BWD_SRC,
            &[gx2_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x1_mem)?;
                ctx.set_arg_mem(k, 2, x2_mem)?;
                ctx.set_arg_mem(k, 3, d_mem)?;
                ctx.set_arg_mem(k, 4, gx2_mem)?;
                ctx.set_arg_mem(k, 5, meta_mem)?;
                ctx.set_arg_u32(k, 6, g_off)?;
                ctx.set_arg_u32(k, 7, x1_off)?;
                ctx.set_arg_u32(k, 8, x2_off)?;
                ctx.set_arg_u32(k, 9, d_off)?;
                ctx.set_arg_u32(k, 10, br_u32)?;
                ctx.set_arg_u32(k, 11, bn_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, r_u32)?;
                ctx.set_arg_u32(k, 14, m_u32)?;
                ctx.set_arg_u32(k, 15, p_mode)?;
                ctx.set_arg_f32(k, 16, p_val)?;
                ctx.set_arg_u32(k, 17, u32::from(x2_bcast))?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        let gx2 = if x2_bcast && x2.dtype != DType::F32 {
            let (casted, _, _) = self.cast_f32_to_dtype(&gx2_raw, x2_numel, x2.dtype)?;
            casted
        } else {
            gx2_raw
        };

        Ok((gx1, gx2, cu1 + cu2, hit1 && hit2))
    }

    /// Runs `searchsorted` natively on OpenCL iGPU for `F32`/`F16`/`BF16` and `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_searchsorted(
        &self,
        boundaries: TensorView<'_>,
        values: TensorView<'_>,
        right: bool,
        out_int32: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let spec = validate_searchsorted(&boundaries, &values, out_int32)?;
        let b_code = igpu_scalar_dtype_code(boundaries.dtype)?;
        let v_code = igpu_scalar_dtype_code(values.dtype)?;
        let total_vals = values.shape.checked_numel()?;
        if total_vals == 0 || spec.seq_len == 0 {
            let out = self.pool.alloc_zeroed(checked_out_bytes(
                total_vals,
                spec.out_dtype,
                "searchsorted",
            )?)?;
            return Ok((out, 0, true));
        }

        let (b_mem, b_off, _b_tmp) = self.ensure_contiguous_igpu(boundaries)?;
        let (v_mem, v_off, _v_tmp) = self.ensure_contiguous_igpu(values)?;
        let out = self.pool.alloc_uninit(checked_out_bytes(
            total_vals,
            spec.out_dtype,
            "searchsorted",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let seq_u32 = to_u32(spec.seq_len, "searchsorted seq_len")?;
        let vpr_u32 = to_u32(spec.vals_per_row.max(1), "searchsorted vals_per_row")?;
        let tot_u32 = to_u32(total_vals, "searchsorted total_vals")?;

        let (cu, hit) = self.launch_cached_kernel(
            "searchsorted_any",
            SEARCHSORTED_SRC,
            &[total_vals],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, b_mem)?;
                ctx.set_arg_mem(k, 1, v_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, b_off)?;
                ctx.set_arg_u32(k, 4, v_off)?;
                ctx.set_arg_u32(k, 5, seq_u32)?;
                ctx.set_arg_u32(k, 6, vpr_u32)?;
                ctx.set_arg_u32(k, 7, tot_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(spec.boundaries_is_1d))?;
                ctx.set_arg_u32(k, 9, u32::from(right))?;
                ctx.set_arg_u32(k, 10, u32::from(out_int32))?;
                ctx.set_arg_i32(k, 11, b_code)?;
                ctx.set_arg_i32(k, 12, v_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Computes `[lo, hi]` auto-range natively on OpenCL iGPU via work-group min-max reduction.
    fn compute_igpu_auto_range(
        &self,
        x_mem: crate::igpu::ffi::ClMem,
        x_off: u32,
        numel: usize,
        dtype_code: i32,
        degenerate_pad: f32,
        op: &str,
    ) -> FireResult<(f32, f32, u64, bool)> {
        if numel == 0 {
            return Ok((0.0, 1.0, 0, true));
        }
        let wg = self.reduce_wg_size(numel);
        let num_groups = numel.div_ceil(wg * 4).clamp(1, 64);
        let partials = self.pool.alloc_zeroed(num_groups * 16)?;
        let part_mem = require_raw_mem(&partials)?;
        let n_u32 = to_u32(numel, "hist_minmax numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "hist_minmax_stage1",
            HIST_MINMAX_SRC,
            &[num_groups * wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, part_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        let bytes = partials.read_to_host_bytes()?;
        let mut lo = f32::INFINITY;
        let mut hi = f32::NEG_INFINITY;
        let mut has_fin = false;
        let mut has_inf = false;
        for g in 0..num_groups {
            let base = g * 16;
            if base + 16 > bytes.len() {
                return Err(FireError::BackendError(format!(
                    "{op}: short read from iGPU minmax partials"
                )));
            }
            let g_min = f32::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
            ]);
            let g_max = f32::from_le_bytes([
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ]);
            let g_fin = u32::from_le_bytes([
                bytes[base + 8],
                bytes[base + 9],
                bytes[base + 10],
                bytes[base + 11],
            ]);
            let g_inf = u32::from_le_bytes([
                bytes[base + 12],
                bytes[base + 13],
                bytes[base + 14],
                bytes[base + 15],
            ]);
            if g_inf != 0 {
                has_inf = true;
            }
            if g_fin != 0 {
                if !has_fin || g_min < lo {
                    lo = g_min;
                }
                if !has_fin || g_max > hi {
                    hi = g_max;
                }
                has_fin = true;
            }
        }
        if has_inf {
            return Err(FireError::InvalidArgument(format!(
                "{op}: input contains non-finite value, cannot infer finite histogram range"
            )));
        }
        if !has_fin {
            return Err(FireError::InvalidArgument(format!(
                "{op}: input contains only NaN values, cannot infer finite histogram range"
            )));
        }
        if lo == hi {
            Ok((lo - degenerate_pad, hi + degenerate_pad, cu, hit))
        } else {
            Ok((lo, hi, cu, hit))
        }
    }

    /// Computes exact 64-bit integer `[lo_i, hi_i]` min/max on OpenCL iGPU without `f32` truncation.
    fn compute_igpu_auto_range_int(
        &self,
        x_mem: crate::igpu::ffi::ClMem,
        x_off: u32,
        numel: usize,
        dtype_code: i32,
    ) -> FireResult<(i64, i64, u64, bool)> {
        let wg = self.reduce_wg_size(numel);
        let num_groups = numel.div_ceil(wg * 4).clamp(1, 64);
        let partials = self.pool.alloc_zeroed(num_groups * 24)?;
        let part_mem = require_raw_mem(&partials)?;
        let n_u32 = to_u32(numel, "hist_minmax_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "hist_minmax_int_stage1",
            HIST_MINMAX_SRC,
            &[num_groups * wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, part_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        let bytes = partials.read_to_host_bytes()?;
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        let mut has_any = false;
        for g in 0..num_groups {
            let base = g * 24;
            if base + 24 > bytes.len() {
                return Err(FireError::BackendError(
                    "histc: short read from iGPU integer minmax partials".into(),
                ));
            }
            let g_min = i64::from_le_bytes([
                bytes[base],
                bytes[base + 1],
                bytes[base + 2],
                bytes[base + 3],
                bytes[base + 4],
                bytes[base + 5],
                bytes[base + 6],
                bytes[base + 7],
            ]);
            let g_max = i64::from_le_bytes([
                bytes[base + 8],
                bytes[base + 9],
                bytes[base + 10],
                bytes[base + 11],
                bytes[base + 12],
                bytes[base + 13],
                bytes[base + 14],
                bytes[base + 15],
            ]);
            let g_any = i64::from_le_bytes([
                bytes[base + 16],
                bytes[base + 17],
                bytes[base + 18],
                bytes[base + 19],
                bytes[base + 20],
                bytes[base + 21],
                bytes[base + 22],
                bytes[base + 23],
            ]);
            if g_any != 0 {
                if dtype_code == 13 {
                    let g_min_u = g_min as u64;
                    let g_max_u = g_max as u64;
                    if !has_any || g_min_u < (lo as u64) {
                        lo = g_min;
                    }
                    if !has_any || g_max_u > (hi as u64) {
                        hi = g_max;
                    }
                } else {
                    if !has_any || g_min < lo {
                        lo = g_min;
                    }
                    if !has_any || g_max > hi {
                        hi = g_max;
                    }
                }
                has_any = true;
            }
        }
        Ok((lo, hi, cu, hit))
    }

    /// Runs `histc` natively on OpenCL iGPU (`cpu_fallback_ops == 0`) for `F32`/`F16`/`BF16`
    /// and integer dtypes (`I8`/`U8`/`I32`/`I64`) without `I32`/`I64` -> `f32` truncation.
    pub(crate) fn run_histc(
        &self,
        input: TensorView<'_>,
        bins: usize,
        min: f64,
        max: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_histc(&input, bins, min, max)?;
        let dtype_code = igpu_scalar_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        if numel == 0 {
            let out = self
                .pool
                .alloc_zeroed(checked_out_bytes(bins, input.dtype, "histc")?)?;
            return Ok((out, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let mut total_cu = 0u64;
        let mut all_hit = true;
        let counts = self
            .pool
            .alloc_zeroed(checked_out_bytes(bins, DType::I32, "histc")?)?;
        let counts_mem = require_raw_mem(&counts)?;
        let n_u32 = to_u32(numel, "histc numel")?;
        let bins_u32 = to_u32(bins, "histc bins")?;

        if input.dtype.is_integer() {
            let exact_int_bounds = if min == max {
                let (lo_i, hi_i, cu, hit) =
                    self.compute_igpu_auto_range_int(x_mem, x_off, numel, dtype_code)?;
                total_cu += cu;
                all_hit &= hit;
                Some((lo_i, hi_i))
            } else if input.dtype == DType::U64 {
                if min >= 0.0
                    && max >= 0.0
                    && min.fract() == 0.0
                    && max.fract() == 0.0
                    && max < 18_446_744_073_709_551_616.0
                {
                    Some(((min as u64) as i64, (max as u64) as i64))
                } else {
                    None
                }
            } else if let (Some(lo_i), Some(hi_i)) = (f64_to_exact_i64(min), f64_to_exact_i64(max))
            {
                Some((lo_i, hi_i))
            } else {
                None
            };

            if let Some((lo_i, hi_i)) = exact_int_bounds {
                let (cu1, hit1) = self.launch_cached_kernel(
                    "histc_count_int",
                    HISTC_SRC,
                    &[numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, counts_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, bins_u32)?;
                        ctx.set_arg_i64(k, 5, lo_i)?;
                        ctx.set_arg_i64(k, 6, hi_i)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?;
                total_cu += cu1;
                all_hit &= hit1;
            } else if matches!(input.dtype, DType::I8 | DType::U8 | DType::I16 | DType::U16)
                && f32_range_fits(min, max)
            {
                let (cu1, hit1) = self.launch_cached_kernel(
                    "histc_count_any",
                    HISTC_SRC,
                    &[numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, counts_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, bins_u32)?;
                        ctx.set_arg_f32(k, 5, min as f32)?;
                        ctx.set_arg_f32(k, 6, max as f32)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?;
                total_cu += cu1;
                all_hit &= hit1;
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "histc iGPU: range [{min}, {max}] requires CPU f64 precision for {}",
                    input.dtype
                )));
            }
        } else {
            let (lo, hi) = if min == max {
                let (l, h, cu, hit) =
                    self.compute_igpu_auto_range(x_mem, x_off, numel, dtype_code, 1.0, "histc")?;
                total_cu += cu;
                all_hit &= hit;
                (l, h)
            } else {
                if !f32_range_fits(min, max) {
                    return Err(FireError::InvalidArgument(format!(
                        "histc iGPU: range [{min}, {max}] overflows f32 precision"
                    )));
                }
                (min as f32, max as f32)
            };

            let (cu1, hit1) = self.launch_cached_kernel(
                "histc_count_any",
                HISTC_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, counts_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, bins_u32)?;
                    ctx.set_arg_f32(k, 5, lo)?;
                    ctx.set_arg_f32(k, 6, hi)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            total_cu += cu1;
            all_hit &= hit1;
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(bins, input.dtype, "histc")?)?;
        let out_mem = require_raw_mem(&out)?;
        let (cu2, hit2) =
            self.launch_cached_kernel("histc_cast_counts", HISTC_SRC, &[bins], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, counts_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, bins_u32)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            })?;
        total_cu += cu2;
        all_hit &= hit2;
        Ok((out, total_cu, all_hit))
    }

    /// Runs `histogram` natively on OpenCL iGPU (`cpu_fallback_ops == 0`) for `F32`/`F16`/`BF16`.
    pub(crate) fn run_histogram(
        &self,
        input: TensorView<'_>,
        bin_edges: Option<TensorView<'_>>,
        num_bins: usize,
        range: Option<(f64, f64)>,
        weight: Option<TensorView<'_>>,
        density: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let b_count =
            validate_histogram(&input, bin_edges.as_ref(), num_bins, range, weight.as_ref())?;
        let dtype_code = float_dtype_code(input.dtype)?;
        let numel = input.shape.checked_numel()?;
        let b_u32 = to_u32(b_count, "histogram num_bins")?;
        let mut total_cu = 0u64;
        let mut all_hit = true;

        let x_contig = if numel > 0 {
            Some(self.ensure_contiguous_igpu(input)?)
        } else {
            None
        };

        // 1. Build or validate+copy `edges_buf` (`[b_count + 1]` contiguous in `input.dtype`).
        let edges_buf = if let Some(ev) = bin_edges {
            let (e_mem, e_off, e_tmp) = self.ensure_contiguous_igpu(ev)?;
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let n_edges_u32 = to_u32(b_count + 1, "histogram num_edges")?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_validate_edges",
                HISTOGRAM_SRC,
                &[b_count + 1],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, e_mem)?;
                    ctx.set_arg_mem(k, 1, err_mem)?;
                    ctx.set_arg_u32(k, 2, e_off)?;
                    ctx.set_arg_u32(k, 3, n_edges_u32)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
            let flag_bytes = err_buf.read_to_host_bytes()?;
            let flag = if flag_bytes.len() >= 4 {
                u32::from_le_bytes([flag_bytes[0], flag_bytes[1], flag_bytes[2], flag_bytes[3]])
            } else {
                0
            };
            if (flag & 1u32) != 0 {
                return Err(FireError::InvalidArgument(
                    "histogram: bin_edges must be finite".into(),
                ));
            }
            if (flag & 2u32) != 0 {
                return Err(FireError::InvalidArgument(
                    "histogram: bin_edges must be monotonically increasing".into(),
                ));
            }
            if let Some(owned) = e_tmp {
                owned
            } else {
                let Some((copied, cu_c, hit_c)) = self.materialize_contiguous(ev)? else {
                    return Err(FireError::BackendError(
                        "histogram: failed to materialize bin_edges on iGPU".into(),
                    ));
                };
                total_cu += cu_c;
                all_hit &= hit_c;
                copied
            }
        } else {
            let (lo, hi) = match range {
                Some((rmin, rmax)) => {
                    let (lo64, hi64) = if rmin == rmax {
                        (rmin - 0.5, rmax + 0.5)
                    } else {
                        (rmin, rmax)
                    };
                    if !f32_range_fits(lo64, hi64) {
                        return Err(FireError::InvalidArgument(format!(
                            "histogram iGPU: range [{rmin}, {rmax}] overflows f32 precision"
                        )));
                    }
                    (lo64 as f32, hi64 as f32)
                }
                None => {
                    if let Some((xm, xoff, _)) = x_contig.as_ref() {
                        let (l, h, cu, hit) = self.compute_igpu_auto_range(
                            *xm,
                            *xoff,
                            numel,
                            dtype_code,
                            0.5,
                            "histogram",
                        )?;
                        total_cu += cu;
                        all_hit &= hit;
                        (l, h)
                    } else {
                        (0.0f32, 1.0f32)
                    }
                }
            };
            let eb = self.pool.alloc_uninit(checked_out_bytes(
                b_count + 1,
                input.dtype,
                "histogram",
            )?)?;
            let eb_mem = require_raw_mem(&eb)?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_linspace_edges",
                HISTOGRAM_SRC,
                &[b_count + 1],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, eb_mem)?;
                    ctx.set_arg_u32(k, 1, b_u32)?;
                    ctx.set_arg_f32(k, 2, lo)?;
                    ctx.set_arg_f32(k, 3, hi)?;
                    ctx.set_arg_i32(k, 4, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
            eb
        };
        let edges_mem = require_raw_mem(&edges_buf)?;

        // 2. Accumulate weighted/unweighted bin counts in F32.
        let hist_f32 =
            self.pool
                .alloc_zeroed(checked_out_bytes(b_count, DType::F32, "histogram")?)?;
        let hist_f32_mem = require_raw_mem(&hist_f32)?;

        if let Some((x_mem, x_off, _x_tmp)) = x_contig {
            let w_contig = match weight {
                Some(wv) => Some(self.ensure_contiguous_igpu(wv)?),
                None => None,
            };
            let (w_mem, w_off, has_w) = match w_contig.as_ref() {
                Some((wm, woff, _)) => (*wm, *woff, 1u32),
                None => (x_mem, 0u32, 0u32),
            };
            let n_u32 = to_u32(numel, "histogram numel")?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_accum_edges",
                HISTOGRAM_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, edges_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, hist_f32_mem)?;
                    ctx.set_arg_u32(k, 4, x_off)?;
                    ctx.set_arg_u32(k, 5, 0)?;
                    ctx.set_arg_u32(k, 6, w_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_u32(k, 8, b_u32)?;
                    ctx.set_arg_u32(k, 9, has_w)?;
                    ctx.set_arg_i32(k, 10, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
        }

        // 3. Apply density normalization (with fused target dtype store) or cast counts to dtype.
        let hist_out = if density {
            let out =
                self.pool
                    .alloc_uninit(checked_out_bytes(b_count, input.dtype, "histogram")?)?;
            let out_mem = require_raw_mem(&out)?;
            let (cu, hit) = self.launch_cached_kernel(
                "hist_apply_density",
                HISTOGRAM_SRC,
                &[b_count],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, hist_f32_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, edges_mem)?;
                    ctx.set_arg_u32(k, 3, 0)?;
                    ctx.set_arg_u32(k, 4, b_u32)?;
                    ctx.set_arg_i32(k, 5, dtype_code)
                },
            )?;
            total_cu += cu;
            all_hit &= hit;
            out
        } else if input.dtype == DType::F32 {
            hist_f32
        } else {
            let (casted, cu, hit) = self.cast_f32_to_dtype(&hist_f32, b_count, input.dtype)?;
            total_cu += cu;
            all_hit &= hit;
            casted
        };
        Ok((hist_out, edges_buf, total_cu, all_hit))
    }

    /// Runs `isin` natively on OpenCL iGPU for `F32`/`F16`/`BF16` and `I8`/`U8`/`I32`/`I64`/`Bool`.
    pub(crate) fn run_isin(
        &self,
        elements: TensorView<'_>,
        test_elements: TensorView<'_>,
        invert: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        ensure_real_scalar_dtype(elements.dtype, "isin")?;
        ensure_real_scalar_dtype(test_elements.dtype, "isin")?;
        let e_code = igpu_scalar_dtype_code(elements.dtype)?;
        let t_code = igpu_scalar_dtype_code(test_elements.dtype)?;
        let n = elements.shape.checked_numel()?;
        if n == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let m = test_elements.shape.checked_numel()?;
        if m == 0 {
            if !invert {
                return Ok((self.pool.alloc_zeroed(n)?, 0, true));
            }
            let out = self.pool.alloc_uninit(n)?;
            let out_mem = require_raw_mem(&out)?;
            let n_u32 = to_u32(n, "isin fill numel")?;
            let (cu, hit) =
                self.launch_cached_kernel("fill_u8_val", ISIN_SRC, &[n], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, out_mem)?;
                    ctx.set_arg_u32(k, 1, n_u32)?;
                    ctx.set_arg_u32(k, 2, 1u32)
                })?;
            return Ok((out, cu, hit));
        }
        let (e_mem, e_off, _e_tmp) = self.ensure_contiguous_igpu(elements)?;
        let (t_mem, t_off, _t_tmp) = self.ensure_contiguous_igpu(test_elements)?;
        let out = self.pool.alloc_uninit(n)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(n, "isin n")?;
        let m_u32 = to_u32(m, "isin m")?;
        let (cu, hit) = self.launch_cached_kernel("isin_any", ISIN_SRC, &[n], None, |ctx, k| {
            ctx.set_arg_mem(k, 0, e_mem)?;
            ctx.set_arg_mem(k, 1, t_mem)?;
            ctx.set_arg_mem(k, 2, out_mem)?;
            ctx.set_arg_u32(k, 3, e_off)?;
            ctx.set_arg_u32(k, 4, t_off)?;
            ctx.set_arg_u32(k, 5, n_u32)?;
            ctx.set_arg_u32(k, 6, m_u32)?;
            ctx.set_arg_u32(k, 7, u32::from(invert))?;
            ctx.set_arg_i32(k, 8, e_code)?;
            ctx.set_arg_i32(k, 9, t_code)
        })?;
        Ok((out, cu, hit))
    }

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
