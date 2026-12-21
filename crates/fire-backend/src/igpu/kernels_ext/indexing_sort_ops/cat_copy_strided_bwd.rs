use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::elementwise::quantize_bound_f64;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::{TensorView, UnaryOp};

use super::super::indexing_sort_src::{
    AXPY_STRIDED_ND_SRC, AXPY_STRIDED_SRC, CAST_ALL17_FP64_SRC, CAST_ALL17_SOFT_F64_SRC,
    CAST_ANY_SRC, CLAMP_BWD_SRC, COUNT_VALID_TARGETS_SRC, STRIDED_FILL_BYTES_ND_SRC,
    STRIDED_FILL_BYTES_SRC, UNARY_BWD_SRC, UNSCALE_CHECK_INF_ND_SRC, UNSCALE_CHECK_INF_SRC,
};
use super::super::{all17_dtype_code, encode_scalar_raw_bits};

impl IgpuContext {
    /// Concatenates iGPU tensor views along `dim` natively on-device for any dtype (zero host fallback).
    pub fn run_cat(
        &self,
        views: &[TensorView<'_>],
        dim: usize,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        const CAT_SLICE_BYTES_SRC: &str = r#"
__kernel void cat_slice_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint outer_count,
    const uint block_bytes,
    const uint out_outer_stride,
    const uint dst_base
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer_count * (ulong)block_bytes;
    if (gid >= total) return;
    ulong o = gid / (ulong)block_bytes;
    ulong b = gid % (ulong)block_bytes;
    dst[o * (ulong)out_outer_stride + (ulong)dst_base + b] = src[gid];
}
"#;
        let first = views.first().ok_or_else(|| {
            FireError::InvalidArgument("cat() expects a non-empty list of tensors".into())
        })?;
        let rank = first.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "cat(): dim {dim} invalid for rank {rank}"
            )));
        }
        let dtype = first.dtype;
        let ref_dims = first.shape.dims();
        let mut axis_total = 0usize;
        for v in views {
            if v.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "cat(): dtype mismatch ({dtype} vs {})",
                    v.dtype
                )));
            }
            if v.shape.rank() != rank {
                return Err(FireError::ShapeMismatch(format!(
                    "cat(): rank mismatch (expected {rank}, got {})",
                    v.shape.rank()
                )));
            }
            for (ax, (&e, &a)) in ref_dims.iter().zip(v.shape.dims()).enumerate() {
                if ax != dim && e != a {
                    return Err(FireError::ShapeMismatch(format!(
                        "cat(): size mismatch at dim {ax} (expected {e}, got {a})"
                    )));
                }
            }
            axis_total = axis_total
                .checked_add(v.shape.dims()[dim])
                .ok_or_else(|| FireError::InvalidArgument("cat(): output dim overflow".into()))?;
        }

        let mut out_dims = ref_dims.to_vec();
        out_dims[dim] = axis_total;
        let out_shape = Shape::try_new(&out_dims)?;
        let elem_size = dtype.byte_size();
        let total_bytes = out_shape
            .numel()
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::InvalidArgument("cat(): byte size overflow".into()))?;
        let out = self.alloc_zeroed(total_bytes)?;
        if out_shape.numel() == 0 {
            return Ok((out_shape, out, 0, true));
        }

        let outer: usize = out_dims[..dim].iter().copied().product();
        let inner: usize = out_dims[dim + 1..].iter().copied().product();
        let inner_bytes = inner * elem_size;
        let out_outer_stride = to_u32(axis_total * inner_bytes, "cat out_outer_stride")?;
        let outer_u32 = to_u32(outer, "cat outer")?;
        let mut total_cu = 0u64;
        let mut all_hit = true;
        let mut axis_offset = 0usize;

        for v in views {
            let t_axis = v.shape.dims()[dim];
            if t_axis > 0 {
                let (src_owned, cu_m, hit_m) = if v.is_dense_zero_offset() {
                    let v_buf = require_igpu_buf(v)?;
                    let need = v.shape.numel().checked_mul(elem_size).ok_or_else(|| {
                        FireError::InvalidArgument("cat(): input byte size overflow".into())
                    })?;
                    if v_buf.len() < need {
                        return Err(FireError::OutOfBounds(format!(
                            "cat(): iGPU input buffer length {} is smaller than required {need} bytes",
                            v_buf.len()
                        )));
                    }
                    (None, 0u64, true)
                } else {
                    let (buf, cu, hit) = self.materialize_contiguous(*v)?.ok_or_else(|| {
                        FireError::BackendError("cat iGPU materialize returned None".into())
                    })?;
                    (Some(buf), cu, hit)
                };
                total_cu += cu_m;
                all_hit &= hit_m;
                let src_mem = match &src_owned {
                    Some(b) => require_raw_mem(b)?,
                    None => require_raw_mem(require_igpu_buf(v)?)?,
                };
                let block_bytes = t_axis * inner_bytes;
                let block_u32 = to_u32(block_bytes, "cat block_bytes")?;
                let dst_base = to_u32(axis_offset * inner_bytes, "cat dst_base")?;
                let total_copy = outer * block_bytes;
                let _ = to_u32(total_copy, "cat total_copy")?;
                let dst_mem = require_raw_mem(&out)?;
                let (cu, hit) = self.launch_cached_kernel(
                    "cat_slice_bytes",
                    CAT_SLICE_BYTES_SRC,
                    &[total_copy],
                    None,
                    |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, src_mem)?;
                        ctx.set_arg_mem(kh, 1, dst_mem)?;
                        ctx.set_arg_u32(kh, 2, outer_u32)?;
                        ctx.set_arg_u32(kh, 3, block_u32)?;
                        ctx.set_arg_u32(kh, 4, out_outer_stride)?;
                        ctx.set_arg_u32(kh, 5, dst_base)
                    },
                )?;
                total_cu += cu;
                all_hit &= hit;
            }
            axis_offset += t_axis;
        }
        Ok((out_shape, out, total_cu, all_hit))
    }

    /// Writes a dense contiguous source `IgpuBuffer` into a strided destination view on-device.
    pub fn copy_into_strided(
        &self,
        dst: &mut IgpuBuffer,
        dst_shape: &Shape,
        dst_strides: &Strides,
        dst_offset: usize,
        elem_bytes: usize,
        src: &IgpuBuffer,
    ) -> FireResult<(u64, bool)> {
        const STRIDED_WRITE_BYTES_SRC: &str = r#"
__kernel void strided_write_bytes(
    const __global uchar* src,
    __global uchar* dst,
    const uint numel,
    const uint rank,
    const uint elem_bytes,
    const uint dst_offset,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint s0, const uint s1, const uint s2, const uint s3,
    const uint s4, const uint s5, const uint s6, const uint s7
) {
    uint flat = get_global_id(0);
    if (flat >= numel) return;
    uint rem = flat;
    ulong elem_off = (ulong)dst_offset;
    uint dims[8] = { d0, d1, d2, d3, d4, d5, d6, d7 };
    uint st[8] = { s0, s1, s2, s3, s4, s5, s6, s7 };
    for (int d = (int)rank - 1; d >= 0; --d) {
        uint sz = dims[d];
        uint coord = rem % sz;
        rem /= sz;
        elem_off += (ulong)coord * (ulong)st[d];
    }
    ulong s_base = (ulong)flat * (ulong)elem_bytes;
    ulong d_base = elem_off * (ulong)elem_bytes;
    for (uint b = 0; b < elem_bytes; ++b) {
        dst[d_base + (ulong)b] = src[s_base + (ulong)b];
    }
}
"#;
        if dst_shape.rank() != dst_strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "copy_into_strided rank {} does not match strides len {}",
                dst_shape.rank(),
                dst_strides.as_slice().len()
            )));
        }
        let numel = dst_shape.numel();
        let src_need = numel.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument("copy_into_strided byte size overflow".into())
        })?;
        if src.len() < src_need {
            return Err(FireError::OutOfBounds(format!(
                "copy_into_strided source buffer length {} is smaller than required {src_need} bytes",
                src.len()
            )));
        }
        validate_view_bounds(dst_offset, dst_shape, dst_strides, elem_bytes, dst.len())?;
        if numel == 0 {
            return Ok((0, true));
        }
        if dst_shape.rank() > 8 {
            return Err(FireError::InvalidArgument(format!(
                "copy_into_strided supports rank <= 8 on iGPU, got {}",
                dst_shape.rank()
            )));
        }
        let shape_u8 = pack_u32_8(dst_shape.dims(), "strided_write shape")?;
        let strides_u8 = pack_u32_8(dst_strides.as_slice(), "strided_write strides")?;
        let numel_u32 = to_u32(numel, "strided_write numel")?;
        let rank_u32 = to_u32(dst_shape.rank(), "strided_write rank")?;
        let eb_u32 = to_u32(elem_bytes, "strided_write elem_bytes")?;
        let off_u32 = to_u32(dst_offset, "strided_write dst_offset")?;
        let src_mem = require_raw_mem(src)?;
        let dst_mem = require_raw_mem(dst)?;
        self.launch_cached_kernel(
            "strided_write_bytes",
            STRIDED_WRITE_BYTES_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, src_mem)?;
                ctx.set_arg_mem(kh, 1, dst_mem)?;
                ctx.set_arg_u32(kh, 2, numel_u32)?;
                ctx.set_arg_u32(kh, 3, rank_u32)?;
                ctx.set_arg_u32(kh, 4, eb_u32)?;
                ctx.set_arg_u32(kh, 5, off_u32)?;
                for i in 0..8 {
                    ctx.set_arg_u32(kh, (6 + i) as u32, shape_u8[i])?;
                    ctx.set_arg_u32(kh, (14 + i) as u32, strides_u8[i])?;
                }
                Ok(())
            },
        )
    }

    /// Casts a tensor view on iGPU across ALL 17x17 dtype pairs (including `I16`, `U16`, `U32`,
    /// `U64`, `F8E4M3Fn`, `F8E5M2`, `F64`, `Complex64`, `Complex128`) with zero host fallback.
    pub fn run_cast(
        &self,
        x: TensorView<'_>,
        dst_dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let src_code = all17_dtype_code(x.dtype);
        let dst_code = all17_dtype_code(dst_dtype);
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        if x.dtype == dst_dtype {
            let src_buf = require_igpu_buf(&x)?;
            let elem_size = dst_dtype.byte_size();
            if x.is_dense_zero_offset() {
                let bytes = numel
                    .checked_mul(elem_size)
                    .ok_or_else(|| FireError::InvalidArgument("cast byte size overflow".into()))?;
                if src_buf.len() < bytes {
                    return Err(FireError::OutOfBounds(format!(
                        "cast buffer length {} smaller than required {bytes} bytes",
                        src_buf.len()
                    )));
                }
                let out = self.pool.alloc_uninit(bytes)?;
                self.pool.copy_buffer_range(src_buf, 0, &out, 0, bytes)?;
                return Ok((out, 0, true));
            }
            return self.strided_copy_any(src_buf, elem_size, x.offset, x.shape, x.strides);
        }

        let (src_mem, src_off, _tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel
            .checked_mul(dst_dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("cast output byte size overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast numel")?;

        let needs_f64 = matches!(x.dtype, DType::F64 | DType::Complex128)
            || matches!(dst_dtype, DType::F64 | DType::Complex128);
        let (kname, ksrc) = if !needs_f64 {
            ("cast_any", CAST_ANY_SRC)
        } else if self.supports_fp64() {
            ("cast_all17_fp64", CAST_ALL17_FP64_SRC)
        } else {
            ("cast_all17_soft_f64", CAST_ALL17_SOFT_F64_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[numel], None, |ctx, k| {
            ctx.set_arg_mem(k, 0, src_mem)?;
            ctx.set_arg_mem(k, 1, out_mem)?;
            ctx.set_arg_u32(k, 2, src_off)?;
            ctx.set_arg_u32(k, 3, numel_u32)?;
            ctx.set_arg_i32(k, 4, src_code)?;
            ctx.set_arg_i32(k, 5, dst_code)
        })?;
        Ok((out, cu, hit))
    }

    /// Counts elements in `targets` (`I32` or `I64`) not equal to `ignore_index` natively on iGPU
    /// with a single 4-byte scalar readback.
    pub fn run_count_valid_targets(
        &self,
        targets: TensorView<'_>,
        ignore_index: i64,
    ) -> FireResult<(usize, u64, bool)> {
        let is_i64 = index_is_i64(targets.dtype, "count_valid_targets")?;
        let numel = targets.shape.numel();
        if numel == 0 {
            return Ok((0, 0, true));
        }

        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;
        let numel_u32 = to_u32(numel, "count_valid_targets numel")?;
        let count_buf = self.pool.alloc_zeroed(4)?;
        let count_mem = require_raw_mem(&count_buf)?;

        let wg = self.reduce_wg_size(numel);
        let num_groups = numel.div_ceil(wg).min(256);
        let (cu, hit) = self.launch_cached_kernel(
            "count_valid_targets",
            COUNT_VALID_TARGETS_SRC,
            &[num_groups * wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, t_mem)?;
                ctx.set_arg_mem(k, 1, count_mem)?;
                ctx.set_arg_u32(k, 2, t_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i64(k, 4, ignore_index)?;
                ctx.set_arg_i32(k, 5, is_i64)
            },
        )?;
        let count = self.pool.read_u32_scalar(&count_buf)? as usize;
        Ok((count, cu, hit))
    }

    /// Runs `clamp` backward natively on iGPU (`F32`/`F16`/`BF16`), rounding bounds to `x.dtype`.
    pub fn run_clamp_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        min: Option<f64>,
        max: Option<f64>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "clamp_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "clamp_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp_backward requires at least one of min or max".into(),
            ));
        }

        let numel = x.shape.numel();
        let elem_size = x.dtype.byte_size();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let min_q = min.map(|v| quantize_bound_f64(v, x.dtype) as f32);
        let max_q = max.map(|v| quantize_bound_f64(v, x.dtype) as f32);
        if min_q.is_some_and(f32::is_nan)
            || max_q.is_some_and(f32::is_nan)
            || matches!((min_q, max_q), (Some(lo), Some(hi)) if lo >= hi)
        {
            return Ok((self.pool.alloc_zeroed(numel * elem_size)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "clamp_bwd numel")?;
        let has_min = u32::from(min_q.is_some());
        let min_v = min_q.unwrap_or(0.0);
        let has_max = u32::from(max_q.is_some());
        let max_v = max_q.unwrap_or(0.0);

        let (cu, hit) = self.launch_cached_kernel(
            "clamp_bwd_float",
            CLAMP_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, numel_u32)?;
                ctx.set_arg_u32(k, 6, has_min)?;
                ctx.set_arg_f32(k, 7, min_v)?;
                ctx.set_arg_u32(k, 8, has_max)?;
                ctx.set_arg_f32(k, 9, max_v)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs analytical unary backward (`Relu`, `Abs`, `Gelu`) natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_unary_backward(
        &self,
        op: UnaryOp,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op_code: u32 = match op {
            UnaryOp::Relu => 0,
            UnaryOp::Abs => 1,
            UnaryOp::Gelu => 2,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "unary_backward only supports Relu, Abs, and Gelu; got {op:?}"
                )));
            }
        };
        let dtype_code = float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "unary_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "unary_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }

        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * x.dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "unary_bwd numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "unary_bwd_float",
            UNARY_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, numel_u32)?;
                ctx.set_arg_u32(k, 6, op_code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Fills a strided iGPU tensor view in-place for any dtype with zero host fallback.
    pub fn run_fill_strided(
        &self,
        dst: &mut IgpuBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        val: f64,
    ) -> FireResult<(u64, bool)> {
        if shape.rank() != strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "fill_strided rank {} does not match strides len {}",
                shape.rank(),
                strides.as_slice().len()
            )));
        }
        let elem_bytes = dtype.byte_size();
        validate_view_bounds(offset, shape, strides, elem_bytes, dst.len())?;
        let numel = shape.numel();
        if numel == 0 {
            return Ok((0, true));
        }

        let dst_mem = require_raw_mem(dst)?;
        let numel_u32 = to_u32(numel, "fill_strided numel")?;
        let rank = shape.rank();
        let rank_u32 = to_u32(rank, "fill_strided rank")?;
        let eb_u32 = to_u32(elem_bytes, "fill_strided elem_bytes")?;
        let off_u32 = to_u32(offset, "fill_strided offset")?;
        let raw_bits = encode_scalar_raw_bits(dtype, val) as i64;

        if rank <= 8 {
            let d8 = pack_u32_8(shape.dims(), "fill_strided dims")?;
            let s8 = pack_u32_8(strides.as_slice(), "fill_strided strides")?;
            return self.launch_cached_kernel(
                "strided_fill_bytes",
                STRIDED_FILL_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, dst_mem)?;
                    ctx.set_arg_u32(k, 1, numel_u32)?;
                    ctx.set_arg_u32(k, 2, rank_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, off_u32)?;
                    ctx.set_arg_i64(k, 5, raw_bits)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            );
        }

        let mut meta_bytes = Vec::with_capacity(rank * 8);
        for &d in shape.dims() {
            meta_bytes.extend_from_slice(&to_u32(d, "fill_strided_nd dim")?.to_le_bytes());
        }
        for &s in strides.as_slice() {
            meta_bytes.extend_from_slice(&to_u32(s, "fill_strided_nd stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let res = self.launch_cached_kernel(
            "strided_fill_bytes_nd",
            STRIDED_FILL_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, dst_mem)?;
                ctx.set_arg_mem(k, 1, meta_mem)?;
                ctx.set_arg_u32(k, 2, numel_u32)?;
                ctx.set_arg_u32(k, 3, rank_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, off_u32)?;
                ctx.set_arg_i64(k, 6, raw_bits)
            },
        );
        drop(meta_buf);
        res
    }

    /// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
    /// (`F32`/`F16`/`BF16`) natively on iGPU.
    #[allow(clippy::too_many_arguments)]
    pub fn run_axpy_strided(
        &self,
        dst: &mut IgpuBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        rhs: TensorView<'_>,
        alpha: f32,
    ) -> FireResult<(u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        if rhs.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "axpy_strided dtype mismatch: dst={dtype} vs rhs={}",
                rhs.dtype
            )));
        }
        if shape.rank() != strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "axpy_strided rank {} does not match strides len {}",
                shape.rank(),
                strides.as_slice().len()
            )));
        }
        let elem_size = dtype.byte_size();
        validate_view_bounds(offset, shape, strides, elem_size, dst.len())?;
        let rhs_strides_exp = rhs.strides.expand(rhs.shape, shape)?;
        let rhs_buf = require_igpu_buf(&rhs)?;
        validate_view_bounds(
            rhs.offset,
            shape,
            &rhs_strides_exp,
            elem_size,
            rhs_buf.len(),
        )?;

        let numel = shape.numel();
        if numel == 0 {
            return Ok((0, true));
        }

        let dst_mem = require_raw_mem(dst)?;
        let raw_rhs_mem = require_raw_mem(rhs_buf)?;
        // Avoid in-place aliasing hazards when dst and rhs share the same OpenCL buffer.
        let (rhs_tmp, rhs_mem, rhs_off, rhs_strides_used, cu_m, hit_m) = if dst_mem == raw_rhs_mem {
            let (tmp, cu, hit) =
                self.strided_copy_any(rhs_buf, elem_size, rhs.offset, shape, &rhs_strides_exp)?;
            let m = require_raw_mem(&tmp)?;
            (Some(tmp), m, 0usize, Strides::contiguous(shape), cu, hit)
        } else {
            (None, raw_rhs_mem, rhs.offset, rhs_strides_exp, 0u64, true)
        };

        let numel_u32 = to_u32(numel, "axpy_strided numel")?;
        let rank = shape.rank();
        let rank_u32 = to_u32(rank, "axpy_strided rank")?;
        let dst_off_u32 = to_u32(offset, "axpy_strided dst_off")?;
        let rhs_off_u32 = to_u32(rhs_off, "axpy_strided rhs_off")?;

        let (cu, hit) = if rank <= 8 {
            let d8 = pack_u32_8(shape.dims(), "axpy_strided dims")?;
            let ds8 = pack_u32_8(strides.as_slice(), "axpy_strided dst_strides")?;
            let rs8 = pack_u32_8(rhs_strides_used.as_slice(), "axpy_strided rhs_strides")?;
            self.launch_cached_kernel(
                "axpy_strided_float",
                AXPY_STRIDED_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, dst_mem)?;
                    ctx.set_arg_mem(k, 1, rhs_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)?;
                    ctx.set_arg_u32(k, 3, rank_u32)?;
                    ctx.set_arg_u32(k, 4, dst_off_u32)?;
                    ctx.set_arg_u32(k, 5, rhs_off_u32)?;
                    ctx.set_arg_f32(k, 6, alpha)?;
                    ctx.set_arg_i32(k, 7, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (8 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (16 + i) as u32, ds8[i])?;
                        ctx.set_arg_u32(k, (24 + i) as u32, rs8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let mut meta_bytes = Vec::with_capacity(rank * 12);
            for &d in shape.dims() {
                meta_bytes.extend_from_slice(&to_u32(d, "axpy_strided_nd dim")?.to_le_bytes());
            }
            for &s in strides.as_slice() {
                meta_bytes.extend_from_slice(&to_u32(s, "axpy_strided_nd dst_s")?.to_le_bytes());
            }
            for &s in rhs_strides_used.as_slice() {
                meta_bytes.extend_from_slice(&to_u32(s, "axpy_strided_nd rhs_s")?.to_le_bytes());
            }
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "axpy_strided_nd_float",
                AXPY_STRIDED_ND_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, dst_mem)?;
                    ctx.set_arg_mem(k, 1, rhs_mem)?;
                    ctx.set_arg_mem(k, 2, meta_mem)?;
                    ctx.set_arg_u32(k, 3, numel_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, dst_off_u32)?;
                    ctx.set_arg_u32(k, 6, rhs_off_u32)?;
                    ctx.set_arg_f32(k, 7, alpha)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            drop(meta_buf);
            res
        };
        drop(rhs_tmp);
        Ok((cu + cu_m, hit && hit_m))
    }

    /// Multiplies `grad` in-place by `inv_scale` in `f32` (`F32`/`F16`/`BF16`) natively on iGPU
    /// and returns whether any resulting value is non-finite (`NaN`/`±Inf`).
    pub fn run_unscale_check_inf(
        &self,
        grad: &mut IgpuBuffer,
        shape: &Shape,
        strides: &Strides,
        offset: usize,
        dtype: DType,
        inv_scale: f32,
    ) -> FireResult<(bool, u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        if shape.rank() != strides.as_slice().len() {
            return Err(FireError::ShapeMismatch(format!(
                "unscale_check_inf rank {} does not match strides len {}",
                shape.rank(),
                strides.as_slice().len()
            )));
        }
        validate_view_bounds(offset, shape, strides, dtype.byte_size(), grad.len())?;
        let numel = shape.numel();
        if numel == 0 {
            return Ok((false, 0, true));
        }

        let grad_mem = require_raw_mem(grad)?;
        let found_buf = self.pool.alloc_zeroed(4)?;
        let found_mem = require_raw_mem(&found_buf)?;
        let numel_u32 = to_u32(numel, "unscale_check_inf numel")?;
        let rank = shape.rank();
        let rank_u32 = to_u32(rank, "unscale_check_inf rank")?;
        let off_u32 = to_u32(offset, "unscale_check_inf offset")?;

        let (cu, hit) = if rank <= 8 {
            let d8 = pack_u32_8(shape.dims(), "unscale_check_inf dims")?;
            let s8 = pack_u32_8(strides.as_slice(), "unscale_check_inf strides")?;
            self.launch_cached_kernel(
                "unscale_check_inf_float",
                UNSCALE_CHECK_INF_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, grad_mem)?;
                    ctx.set_arg_mem(k, 1, found_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)?;
                    ctx.set_arg_u32(k, 3, rank_u32)?;
                    ctx.set_arg_u32(k, 4, off_u32)?;
                    ctx.set_arg_f32(k, 5, inv_scale)?;
                    ctx.set_arg_i32(k, 6, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (7 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let mut meta_bytes = Vec::with_capacity(rank * 8);
            for &d in shape.dims() {
                meta_bytes.extend_from_slice(&to_u32(d, "unscale_nd dim")?.to_le_bytes());
            }
            for &s in strides.as_slice() {
                meta_bytes.extend_from_slice(&to_u32(s, "unscale_nd stride")?.to_le_bytes());
            }
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "unscale_check_inf_nd_float",
                UNSCALE_CHECK_INF_ND_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, grad_mem)?;
                    ctx.set_arg_mem(k, 1, found_mem)?;
                    ctx.set_arg_mem(k, 2, meta_mem)?;
                    ctx.set_arg_u32(k, 3, numel_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    ctx.set_arg_f32(k, 6, inv_scale)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            drop(meta_buf);
            res
        };
        let found_inf = self.pool.read_u32_scalar(&found_buf)? != 0;
        Ok((found_inf, cu, hit))
    }
}
