//! High-priority native OpenCL 1.2/3.0 iGPU kernels and `IgpuContext` methods
//! with zero CPU fallbacks (`cpu_fallback_ops == 0`) across `F32`, `F16`, `BF16`,
//! FP8 (`F8E4M3Fn`/`F8E5M2`), and integer/arbitrary-dtype transforms and indexing ops.

mod pointwise_scan_ops;
mod pointwise_scan_src;
mod scatter_fp8_ops;
mod scatter_fp8_src;

use fire_types::{DType, FireError, FireResult};

use crate::igpu::kernels::{float_or_fp8_dtype_code, CAST_F32_TO_DTYPE_SRC};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use pointwise_scan_src::CHECK_INDICES_OOB_SRC;
use scatter_fp8_src::{
    CAST_DTYPE_TO_F32_SRC, NARROW_U32_TO_SMALL_INT_SRC, WIDEN_SMALL_INT_TO_U32_SRC,
};

pub(super) fn checked_out_bytes(numel: usize, elem_size: usize, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(elem_size)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))
}

pub(super) fn checked_dim_product(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: dimension product overflow")))
    })
}

#[inline]
pub(super) fn merge_telemetry(acc_us: u64, acc_hit: bool, cu: u64, hit: bool) -> (u64, bool) {
    (acc_us.saturating_add(cu), acc_hit && hit)
}

pub(super) fn pack_u32_meta(groups: &[&[usize]], label: &str) -> FireResult<Vec<u8>> {
    let total = groups.iter().try_fold(0usize, |acc, g| {
        acc.checked_add(g.len())
            .ok_or_else(|| FireError::InvalidArgument(format!("{label}: metadata length overflow")))
    })?;
    let byte_cap = total
        .checked_mul(4)
        .ok_or_else(|| FireError::InvalidArgument(format!("{label}: metadata byte overflow")))?;
    let mut bytes = Vec::with_capacity(byte_cap);
    for g in groups {
        for &v in *g {
            bytes.extend_from_slice(&to_u32(v, label)?.to_le_bytes());
        }
    }
    Ok(bytes)
}

impl IgpuContext {
    /// Converts a contiguous device float/FP8 buffer (`F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2`)
    /// into a newly allocated `F32` buffer.
    pub(super) fn cast_view_to_f32_buf(
        &self,
        view: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(view.dtype)?;
        let numel = view.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if view.dtype == DType::F32 {
            return self.materialize_contiguous_required(view);
        }
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(view)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, 4, "cast_to_f32")?)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast_to_f32 numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "cast_dtype_to_f32",
            CAST_DTYPE_TO_F32_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i32(k, 4, dtype_code)
            },
        )?;
        drop(src_tmp);
        Ok((out, cu, hit))
    }

    /// Converts a contiguous `F32` scratch buffer into `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2`.
    pub(super) fn cast_f32_to_float_or_fp8(
        &self,
        src_f32: &IgpuBuffer,
        numel: usize,
        dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = checked_out_bytes(numel, dtype.byte_size(), "cast_f32_to_dtype")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let src_mem = require_raw_mem(src_f32)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast_f32_to_dtype numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "cast_f32_to_dtype",
            CAST_F32_TO_DTYPE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, numel_u32)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Widens `I32`/`I8`/`U8`/`Bool` view into a contiguous `u32` scratch buffer for atomic updates.
    pub(super) fn widen_small_int_to_u32_buf(
        &self,
        view: TensorView<'_>,
        small_code: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let numel = view.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if small_code == 0 {
            return self.materialize_contiguous_required(view);
        }
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(view)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, 4, "widen_small_int")?)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "widen_small_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "widen_small_int_to_u32",
            WIDEN_SMALL_INT_TO_U32_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i32(k, 4, small_code)
            },
        )?;
        drop(src_tmp);
        Ok((out, cu, hit))
    }

    /// Narrows a `u32` scratch accumulator back to `I8`/`U8`/`Bool` (1B) or `I16`/`U16` (2B).
    pub(super) fn narrow_u32_to_small_int_buf(
        &self,
        acc_u32: &IgpuBuffer,
        numel: usize,
        small_code: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let elem_bytes = if small_code == 4 || small_code == 5 {
            2
        } else {
            1
        };
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, elem_bytes, "narrow_small_int")?)?;
        let src_mem = require_raw_mem(acc_u32)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "narrow_small_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "narrow_u32_to_small_int",
            NARROW_U32_TO_SMALL_INT_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, numel_u32)?;
                ctx.set_arg_i32(k, 3, small_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Materializes `view` to a fresh contiguous device buffer on iGPU.
    pub(super) fn materialize_contiguous_required(
        &self,
        view: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.materialize_contiguous(view)?.ok_or_else(|| {
            FireError::BackendError("iGPU materialize_contiguous returned None".into())
        })
    }

    /// Validates index buffer bounds on iGPU when indexed non-dim slices are empty (`outer * inner == 0`).
    pub(super) fn check_indices_oob_igpu(
        &self,
        index: TensorView<'_>,
        dim_size: usize,
        allow_negative: bool,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let is_i64 = index_is_i64(index.dtype, op)?;
        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return Ok((0, true));
        }
        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let numel_u32 = to_u32(idx_numel, "check_indices numel")?;
        let dim_u32 = to_u32(dim_size, "check_indices dim_size")?;
        let allow_neg = u32::from(allow_negative);
        let (cu, hit) = self.launch_cached_kernel(
            "check_indices_oob",
            CHECK_INDICES_OOB_SRC,
            &[idx_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, oob_mem)?;
                ctx.set_arg_u32(k, 2, idx_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, dim_u32)?;
                ctx.set_arg_u32(k, 5, allow_neg)?;
                ctx.set_arg_i32(k, 6, is_i64)
            },
        )?;
        drop(idx_tmp);
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for dimension size {dim_size}"
            )));
        }
        Ok((cu, hit))
    }
}
