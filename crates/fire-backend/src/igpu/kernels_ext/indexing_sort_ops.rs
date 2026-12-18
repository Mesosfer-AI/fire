use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::elementwise::quantize_bound_f64;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, reduce_output_shape_local, require_igpu_buf,
    require_raw_mem, to_u32, validate_view_bounds, IgpuContext,
};
use crate::{TensorView, UnaryOp};

use super::indexing_sort_src::{
    AXPY_STRIDED_ND_SRC, AXPY_STRIDED_SRC, CAST_ALL17_FP64_SRC, CAST_ALL17_SOFT_F64_SRC,
    CAST_ANY_SRC, CLAMP_BWD_SRC, COMPARE_IGPU_SRC, COUNT_VALID_TARGETS_SRC, GATHER_SELECT_TRI_SRC,
    LOGICAL_IGPU_SRC, SORT_TOPK_UNIQUE_SRC, STRIDED_FILL_BYTES_ND_SRC, STRIDED_FILL_BYTES_SRC,
    UNARY_BWD_SRC, UNSCALE_CHECK_INF_ND_SRC, UNSCALE_CHECK_INF_SRC, WHERE_IGPU_SRC,
};
use super::{all17_dtype_code, any_igpu_dtype_code, encode_scalar_raw_bits};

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

    /// Runs broadcasted tensor or scalar comparison natively on iGPU (`0=Eq,1=Ne,2=Lt,3=Le,4=Gt,5=Ge`),
    /// returning a compact `DType::Bool` buffer.
    pub fn run_compare(
        &self,
        a: TensorView<'_>,
        b: Option<TensorView<'_>>,
        scalar: f64,
        op_code: u32,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if op_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "compare_igpu invalid op_code {op_code} (expected 0..=5)"
            )));
        }
        let dtype_code = any_igpu_dtype_code(a.dtype, "compare_igpu")?;
        let elem_size = a.dtype.byte_size();
        if let Some(bv) = b {
            if bv.dtype != a.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "compare_igpu dtype mismatch: {} vs {}",
                    a.dtype, bv.dtype
                )));
            }
        }
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let a_buf = require_igpu_buf(&a)?;
        validate_view_bounds(a.offset, out_shape, &a_exp, elem_size, a_buf.len())?;

        let b_exp = match b {
            Some(bv) => {
                let s = bv.strides.expand(bv.shape, out_shape)?;
                let b_buf = require_igpu_buf(&bv)?;
                validate_view_bounds(bv.offset, out_shape, &s, elem_size, b_buf.len())?;
                Some((bv, b_buf, s))
            }
            None => None,
        };

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "compare_igpu numel")?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;

        if matches!(a.dtype, DType::Complex64 | DType::Complex128) && op_code > 1 {
            return Err(FireError::DTypeMismatch(format!(
                "compare_igpu ordering op {op_code} is unsupported for complex dtype {}",
                a.dtype
            )));
        }
        let (scalar_i64_floor, scalar_mode): (i64, u32) =
            if matches!(a.dtype, DType::F64 | DType::Complex128) {
                (scalar.to_bits() as i64, 0)
            } else if a.dtype == DType::U64 {
                if scalar.is_nan() {
                    (0, 3)
                } else if scalar < 0.0 {
                    (0, 4)
                } else if scalar >= 18_446_744_073_709_551_616.0 {
                    (0, 5)
                } else {
                    let fl = scalar.floor();
                    ((fl as u64) as i64, u32::from(scalar != fl))
                }
            } else if scalar.is_nan() {
                (0, 3)
            } else if scalar < -9_223_372_036_854_775_808.0 {
                (0, 4)
            } else if scalar >= 9_223_372_036_854_775_808.0 {
                (0, 5)
            } else {
                let fl = scalar.floor();
                (fl as i64, u32::from(scalar != fl))
            };
        let scalar_f32 = scalar as f32;
        let has_b = u32::from(b_exp.is_some());

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_m, hit_m) =
            if out_shape.rank() <= 8 {
                let am = require_raw_mem(a_buf)?;
                let (bm, bo, bs) = match &b_exp {
                    Some((bv, bb, bs)) => (
                        require_raw_mem(bb)?,
                        to_u32(bv.offset, "compare b_off")?,
                        pack_u32_8(bs.as_slice(), "compare b_strides")?,
                    ),
                    None => (am, 0u32, [0u32; 8]),
                };
                (
                    None,
                    None,
                    am,
                    bm,
                    to_u32(a.offset, "compare a_off")?,
                    bo,
                    to_u32(out_shape.rank(), "compare rank")?,
                    pack_u32_8(out_shape.dims(), "compare dims")?,
                    pack_u32_8(a_exp.as_slice(), "compare a_strides")?,
                    bs,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_exp)?;
                let am = require_raw_mem(&at)?;
                let (bt, bm, cu_b, hit_b) = match &b_exp {
                    Some((bv, bb, bs)) => {
                        let (t, cu, hit) =
                            self.strided_copy_any(bb, elem_size, bv.offset, out_shape, bs)?;
                        let m = require_raw_mem(&t)?;
                        (Some(t), m, cu, hit)
                    }
                    None => (None, am, 0u64, true),
                };
                let mut d8 = [0u32; 8];
                let mut s8 = [0u32; 8];
                d8[0] = numel_u32;
                s8[0] = 1;
                (
                    Some(at),
                    bt,
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_a + cu_b,
                    hit_a && hit_b,
                )
            };

        let (cu, hit) = self.launch_cached_kernel(
            "compare_any",
            COMPARE_IGPU_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, rank_u32)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_b)?;
                ctx.set_arg_f32(k, 8, scalar_f32)?;
                ctx.set_arg_i64(k, 9, scalar_i64_floor)?;
                ctx.set_arg_u32(k, 10, scalar_mode)?;
                ctx.set_arg_u32(k, 11, op_code)?;
                ctx.set_arg_i32(k, 12, dtype_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (13 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (21 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (29 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs broadcasted `where(cond, x, y)` natively on iGPU (`cond: Bool`, matching `x`/`y` dtype).
    pub fn run_where(
        &self,
        cond: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "where_igpu condition must be Bool, got {}",
                cond.dtype
            )));
        }
        if x.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "where_igpu dtype mismatch: x={} vs y={}",
                x.dtype, y.dtype
            )));
        }
        let elem_bytes = x.dtype.byte_size();
        let c_exp = cond.strides.expand(cond.shape, out_shape)?;
        let x_exp = x.strides.expand(x.shape, out_shape)?;
        let y_exp = y.strides.expand(y.shape, out_shape)?;

        let c_buf = require_igpu_buf(&cond)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_buf = require_igpu_buf(&y)?;
        validate_view_bounds(cond.offset, out_shape, &c_exp, 1, c_buf.len())?;
        validate_view_bounds(x.offset, out_shape, &x_exp, elem_bytes, x_buf.len())?;
        validate_view_bounds(y.offset, out_shape, &y_exp, elem_bytes, y_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "where_igpu numel")?;
        let eb_u32 = to_u32(elem_bytes, "where_igpu elem_bytes")?;
        let out_bytes = numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| FireError::InvalidArgument("where_igpu byte size overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let (
            c_tmp,
            x_tmp,
            y_tmp,
            c_mem,
            x_mem,
            y_mem,
            c_off,
            x_off,
            y_off,
            rank_u32,
            d8,
            cs8,
            xs8,
            ys8,
            cu_m,
            hit_m,
        ) = if out_shape.rank() <= 8 {
            (
                None,
                None,
                None,
                require_raw_mem(c_buf)?,
                require_raw_mem(x_buf)?,
                require_raw_mem(y_buf)?,
                to_u32(cond.offset, "where c_off")?,
                to_u32(x.offset, "where x_off")?,
                to_u32(y.offset, "where y_off")?,
                to_u32(out_shape.rank(), "where rank")?,
                pack_u32_8(out_shape.dims(), "where dims")?,
                pack_u32_8(c_exp.as_slice(), "where c_strides")?,
                pack_u32_8(x_exp.as_slice(), "where x_strides")?,
                pack_u32_8(y_exp.as_slice(), "where y_strides")?,
                0u64,
                true,
            )
        } else {
            let (ct, cu_c, hit_c) =
                self.strided_copy_any(c_buf, 1, cond.offset, out_shape, &c_exp)?;
            let (xt, cu_x, hit_x) =
                self.strided_copy_any(x_buf, elem_bytes, x.offset, out_shape, &x_exp)?;
            let (yt, cu_y, hit_y) =
                self.strided_copy_any(y_buf, elem_bytes, y.offset, out_shape, &y_exp)?;
            let cm = require_raw_mem(&ct)?;
            let xm = require_raw_mem(&xt)?;
            let ym = require_raw_mem(&yt)?;
            let mut d8 = [0u32; 8];
            let mut s8 = [0u32; 8];
            d8[0] = numel_u32;
            s8[0] = 1;
            (
                Some(ct),
                Some(xt),
                Some(yt),
                cm,
                xm,
                ym,
                0u32,
                0u32,
                0u32,
                1u32,
                d8,
                s8,
                s8,
                s8,
                cu_c + cu_x + cu_y,
                hit_c && hit_x && hit_y,
            )
        };

        let (cu, hit) =
            self.launch_cached_kernel("where_bytes", WHERE_IGPU_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, c_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, y_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, numel_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, eb_u32)?;
                ctx.set_arg_u32(k, 7, c_off)?;
                ctx.set_arg_u32(k, 8, x_off)?;
                ctx.set_arg_u32(k, 9, y_off)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, cs8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, xs8[i])?;
                    ctx.set_arg_u32(k, (34 + i) as u32, ys8[i])?;
                }
                Ok(())
            })?;
        drop((c_tmp, x_tmp, y_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs broadcasted logical ops natively on iGPU (`0=And, 1=Or, 2=Not`), returning `DType::Bool`.
    pub fn run_logical(
        &self,
        a: TensorView<'_>,
        b: Option<TensorView<'_>>,
        op_code: u32,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if op_code > 2 {
            return Err(FireError::InvalidArgument(format!(
                "logical_igpu invalid op_code {op_code} (expected 0=And, 1=Or, 2=Not)"
            )));
        }
        if op_code < 2 && b.is_none() {
            return Err(FireError::InvalidArgument(
                "logical_igpu And/Or requires second operand b".into(),
            ));
        }
        let a_code = any_igpu_dtype_code(a.dtype, "logical_igpu")?;
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let a_buf = require_igpu_buf(&a)?;
        validate_view_bounds(
            a.offset,
            out_shape,
            &a_exp,
            a.dtype.byte_size(),
            a_buf.len(),
        )?;

        let (b_code, b_exp) = match b {
            Some(bv) if op_code < 2 => {
                let bc = any_igpu_dtype_code(bv.dtype, "logical_igpu")?;
                let s = bv.strides.expand(bv.shape, out_shape)?;
                let bb = require_igpu_buf(&bv)?;
                validate_view_bounds(bv.offset, out_shape, &s, bv.dtype.byte_size(), bb.len())?;
                (bc, Some((bv, bb, s)))
            }
            _ => (a_code, None),
        };

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "logical_igpu numel")?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_m, hit_m) =
            if out_shape.rank() <= 8 {
                let am = require_raw_mem(a_buf)?;
                let (bm, bo, bs) = match &b_exp {
                    Some((bv, bb, bs)) => (
                        require_raw_mem(bb)?,
                        to_u32(bv.offset, "logical b_off")?,
                        pack_u32_8(bs.as_slice(), "logical b_strides")?,
                    ),
                    None => (am, 0u32, [0u32; 8]),
                };
                (
                    None,
                    None,
                    am,
                    bm,
                    to_u32(a.offset, "logical a_off")?,
                    bo,
                    to_u32(out_shape.rank(), "logical rank")?,
                    pack_u32_8(out_shape.dims(), "logical dims")?,
                    pack_u32_8(a_exp.as_slice(), "logical a_strides")?,
                    bs,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, a.dtype.byte_size(), a.offset, out_shape, &a_exp)?;
                let am = require_raw_mem(&at)?;
                let (bt, bm, cu_b, hit_b) = match &b_exp {
                    Some((bv, bb, bs)) => {
                        let (t, cu, hit) = self.strided_copy_any(
                            bb,
                            bv.dtype.byte_size(),
                            bv.offset,
                            out_shape,
                            bs,
                        )?;
                        let m = require_raw_mem(&t)?;
                        (Some(t), m, cu, hit)
                    }
                    None => (None, am, 0u64, true),
                };
                let mut d8 = [0u32; 8];
                let mut s8 = [0u32; 8];
                d8[0] = numel_u32;
                s8[0] = 1;
                (
                    Some(at),
                    bt,
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_a + cu_b,
                    hit_a && hit_b,
                )
            };

        let (cu, hit) = self.launch_cached_kernel(
            "logical_any",
            LOGICAL_IGPU_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, rank_u32)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, op_code)?;
                ctx.set_arg_i32(k, 8, a_code)?;
                ctx.set_arg_i32(k, 9, b_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs `any` (`is_all = false`) or `all` (`is_all = true`) over all elements (`dim = None`) or
    /// along `dim = Some(d)` natively on iGPU for all 17 dtypes, returning a `DType::Bool` buffer.
    pub fn run_any_all(
        &self,
        x: TensorView<'_>,
        dim: Option<usize>,
        keepdim: bool,
        is_all: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = all17_dtype_code(x.dtype);
        let (out_shape, outer, reduce_len, inner) = match dim {
            None => (
                if keepdim {
                    Shape::from(vec![1usize; x.shape.rank()])
                } else {
                    Shape::scalar()
                },
                1usize,
                x.shape.numel(),
                1usize,
            ),
            Some(d) => {
                let sh = reduce_output_shape_local(x.shape, d, keepdim)?;
                let dims = x.shape.dims();
                (
                    sh,
                    dims[..d].iter().product(),
                    dims[d],
                    dims[d + 1..].iter().product(),
                )
            }
        };
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if reduce_len == 0 {
            let fill_byte = u8::from(is_all);
            let buf = self.pool.alloc_from_bytes(&vec![fill_byte; out_numel])?;
            return Ok((out_shape, buf, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(out_numel)?;
        let out_mem = require_raw_mem(&out)?;
        let total = outer * inner;
        let outer_u32 = to_u32(outer, "any_all outer")?;
        let len_u32 = to_u32(reduce_len, "any_all reduce_len")?;
        let inner_u32 = to_u32(inner, "any_all inner")?;
        let _ = to_u32(total, "any_all total")?;

        let (cu, hit) = self.launch_cached_kernel(
            "any_all_dim_any",
            LOGICAL_IGPU_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, u32::from(is_all))?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs N-D `gather(x, dim, index)` natively on iGPU across all 17 dtypes with bounds validation.
    pub fn run_gather(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let idx_is_i64 = index_is_i64(index.dtype, "gather")?;
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "gather dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        if index.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "gather index rank {} must match input rank {rank}",
                index.shape.rank()
            )));
        }
        for (ax, (&xd, &id)) in x
            .shape
            .dims()
            .iter()
            .zip(index.shape.dims().iter())
            .enumerate()
        {
            if ax != dim && id > xd {
                return Err(FireError::ShapeMismatch(format!(
                    "gather index dim {ax} ({id}) exceeds input dim ({xd})"
                )));
            }
        }
        let numel = index.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_bytes, x_buf.len())?;
        let x_mem = require_raw_mem(x_buf)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;

        let out = self.pool.alloc_uninit(numel * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let mut meta_bytes = Vec::with_capacity(rank * 8);
        for &d in index.shape.dims() {
            meta_bytes.extend_from_slice(&to_u32(d, "gather idx dim")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&to_u32(s, "gather src stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let src_off = to_u32(x.offset, "gather src_off")?;
        let numel_u32 = to_u32(numel, "gather numel")?;
        let rank_u32 = to_u32(rank, "gather rank")?;
        let dim_u32 = to_u32(dim, "gather dim")?;
        let axis_u32 = to_u32(x.shape.dims()[dim], "gather axis_len")?;
        let eb_u32 = to_u32(elem_bytes, "gather elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "gather_bytes_nd",
            GATHER_SELECT_TRI_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, meta_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, idx_off)?;
                ctx.set_arg_u32(k, 7, numel_u32)?;
                ctx.set_arg_u32(k, 8, rank_u32)?;
                ctx.set_arg_u32(k, 9, dim_u32)?;
                ctx.set_arg_u32(k, 10, axis_u32)?;
                ctx.set_arg_u32(k, 11, eb_u32)?;
                ctx.set_arg_i32(k, 12, idx_is_i64)
            },
        )?;
        drop(meta_buf);
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "gather index out of bounds for dim {dim} of size {}",
                x.shape.dims()[dim]
            )));
        }
        Ok((out, cu, hit))
    }

    /// Runs `index_select(x, dim, index)` natively on iGPU across all 17 dtypes with bounds validation.
    pub fn run_index_select(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let idx_is_i64 = index_is_i64(index.dtype, "index_select")?;
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "index_select dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        if index.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_select index must be 1-D, got {}",
                index.shape
            )));
        }
        let dims = x.shape.dims();
        let src_dim = dims[dim];
        let out_dim = index.shape.dims()[0];
        let mut out_dims = dims.to_vec();
        out_dims[dim] = out_dim;
        let out_shape = Shape::try_new(&out_dims)?;
        let total = out_shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out = self.pool.alloc_uninit(total * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let outer_u32 = to_u32(outer, "index_select outer")?;
        let src_dim_u32 = to_u32(src_dim, "index_select src_dim")?;
        let out_dim_u32 = to_u32(out_dim, "index_select out_dim")?;
        let inner_u32 = to_u32(inner, "index_select inner")?;
        let eb_u32 = to_u32(elem_bytes, "index_select elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "index_select_bytes",
            GATHER_SELECT_TRI_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, src_dim_u32)?;
                ctx.set_arg_u32(k, 8, out_dim_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_u32(k, 10, eb_u32)?;
                ctx.set_arg_i32(k, 11, idx_is_i64)
            },
        )?;
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_select index out of bounds for dim {dim} of size {src_dim}"
            )));
        }
        Ok((out_shape, out, cu, hit))
    }

    /// Runs broadcasted `masked_fill(x, mask, value)` natively on iGPU across all 17 dtypes.
    pub fn run_masked_fill(
        &self,
        x: TensorView<'_>,
        mask: TensorView<'_>,
        value: f64,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let elem_bytes = x.dtype.byte_size();
        let bits = encode_scalar_raw_bits(x.dtype, value);
        let mut scalar_bytes = vec![0u8; elem_bytes];
        if elem_bytes <= 8 {
            scalar_bytes.copy_from_slice(&bits.to_le_bytes()[..elem_bytes]);
        } else {
            scalar_bytes[..8].copy_from_slice(&bits.to_le_bytes());
        }
        let fill_buf = self.pool.alloc_from_bytes(&scalar_bytes)?;
        let fill_storage = crate::StorageBuffer::Igpu(fill_buf);
        let scalar_shape = Shape::scalar();
        let scalar_strides = Strides::contiguous(&scalar_shape);
        let fill_view = TensorView {
            buf: &fill_storage,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 0,
            dtype: x.dtype,
        };
        self.run_where(mask, fill_view, x, out_shape)
    }

    /// Runs `tril` (`upper = false`) or `triu` (`upper = true`) natively on iGPU across all 17 dtypes.
    pub fn run_tril_triu(
        &self,
        x: TensorView<'_>,
        diagonal: isize,
        upper: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dims = x.shape.dims();
        if dims.len() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "tril/triu requires input rank >= 2, got {}",
                x.shape
            )));
        }
        let total = x.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if total == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let rows = dims[dims.len() - 2];
        let cols = dims[dims.len() - 1];
        let batch: usize = dims[..dims.len() - 2].iter().product();

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(total * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let batch_u32 = to_u32(batch, "tril_triu batch")?;
        let rows_u32 = to_u32(rows, "tril_triu rows")?;
        let cols_u32 = to_u32(cols, "tril_triu cols")?;
        let eb_u32 = to_u32(elem_bytes, "tril_triu elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "tril_triu_bytes",
            GATHER_SELECT_TRI_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, batch_u32)?;
                ctx.set_arg_u32(k, 4, rows_u32)?;
                ctx.set_arg_u32(k, 5, cols_u32)?;
                ctx.set_arg_i64(k, 6, diagonal as i64)?;
                ctx.set_arg_u32(k, 7, u32::from(upper))?;
                ctx.set_arg_u32(k, 8, eb_u32)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs stable `topk` along `dim` natively on iGPU across all 15 non-complex dtypes
    /// (including `I16`, `U16`, `U32`, `U64`, `F64`), returning `(out_shape, values, i32_indices, cu, hit)`.
    pub fn run_topk(
        &self,
        x: TensorView<'_>,
        k: usize,
        dim: usize,
        largest: bool,
        _sorted: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        if matches!(x.dtype, DType::Complex64 | DType::Complex128) {
            return Err(FireError::DTypeMismatch(format!(
                "sort/topk does not support complex dtype {}",
                x.dtype
            )));
        }
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "topk dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let axis = dims[dim];
        if k > axis {
            return Err(FireError::OutOfBounds(format!(
                "selected index k ({k}) out of range for dim {dim} (size {axis})"
            )));
        }
        if axis > i32::MAX as usize {
            return Err(FireError::OutOfBounds(format!(
                "topk dim {dim} size {axis} exceeds I32"
            )));
        }
        let mut out_dims = dims.to_vec();
        out_dims[dim] = k;
        let out_shape = Shape::try_new(&out_dims)?;
        let out_numel = out_shape.numel();
        let elem_bytes = x.dtype.byte_size();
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
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let slices = outer * inner;

        let vals = self.pool.alloc_uninit(out_numel * elem_bytes)?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let scratch = self.pool.alloc_uninit(slices * axis * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let scratch_mem = require_raw_mem(&scratch)?;

        let outer_u32 = to_u32(outer, "topk outer")?;
        let axis_u32 = to_u32(axis, "topk axis")?;
        let inner_u32 = to_u32(inner, "topk inner")?;
        let k_u32 = to_u32(k, "topk k")?;
        let eb_u32 = to_u32(elem_bytes, "topk elem_bytes")?;
        let dtype_code = all17_dtype_code(x.dtype);

        let (cu, hit) = self.launch_cached_kernel(
            "sort_heapsort_any",
            SORT_TOPK_UNIQUE_SRC,
            &[slices],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, vals_mem)?;
                ctx.set_arg_mem(kh, 2, idxs_mem)?;
                ctx.set_arg_mem(kh, 3, scratch_mem)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, outer_u32)?;
                ctx.set_arg_u32(kh, 6, axis_u32)?;
                ctx.set_arg_u32(kh, 7, inner_u32)?;
                ctx.set_arg_u32(kh, 8, k_u32)?;
                ctx.set_arg_u32(kh, 9, u32::from(largest))?;
                ctx.set_arg_u32(kh, 10, eb_u32)?;
                ctx.set_arg_i32(kh, 11, dtype_code)
            },
        )?;
        drop(scratch);
        Ok((out_shape, vals, idxs, cu, hit))
    }

    /// Runs stable `sort` along `dim` natively on iGPU across all 15 non-complex dtypes,
    /// returning `(sorted_values, i32_indices, compile_us, hit)`.
    pub fn run_sort(
        &self,
        x: TensorView<'_>,
        dim: usize,
        descending: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "sort dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let (_, vals, idxs, cu, hit) = self.run_topk(x, dims[dim], dim, descending, true)?;
        Ok((vals, idxs, cu, hit))
    }

    /// Runs `unique` natively on iGPU across all 15 non-complex dtypes, returning
    /// `(unique_vals, unique_len, optional_i64_inverse, optional_i64_counts, compile_us, hit)`.
    #[allow(clippy::type_complexity)]
    pub fn run_unique(
        &self,
        x: TensorView<'_>,
        sorted: bool,
        return_inverse: bool,
        return_counts: bool,
    ) -> FireResult<(
        IgpuBuffer,
        usize,
        Option<IgpuBuffer>,
        Option<IgpuBuffer>,
        u64,
        bool,
    )> {
        if matches!(x.dtype, DType::Complex64 | DType::Complex128) {
            return Err(FireError::DTypeMismatch(format!(
                "unique does not support complex dtype {}",
                x.dtype
            )));
        }
        let numel = x.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 {
            let inv = if return_inverse {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            let cnt = if return_counts {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            return Ok((self.pool.alloc_zeroed(0)?, 0, inv, cnt, 0, true));
        }

        let (flat_buf, cu0, hit0) = match self.materialize_contiguous(x)? {
            Some(v) => v,
            None => {
                return Err(FireError::BackendError(
                    "Failed to materialize tensor for unique on iGPU".into(),
                ))
            }
        };
        let flat_shape = Shape::new(&[numel]);
        let flat_strides = Strides::contiguous(&flat_shape);
        let flat_storage = crate::StorageBuffer::Igpu(flat_buf);
        let flat_view = TensorView {
            buf: &flat_storage,
            shape: &flat_shape,
            strides: &flat_strides,
            offset: 0,
            dtype: x.dtype,
        };
        let (sorted_vals, sorted_idxs, cu1, hit1) = self.run_sort(flat_view, 0, false)?;

        let uniq_vals_full = self.pool.alloc_uninit(numel * elem_bytes)?;
        let inv_buf = self
            .pool
            .alloc_uninit(if return_inverse { numel * 8 } else { 8 })?;
        let counts_full = self
            .pool
            .alloc_uninit(if return_counts { numel * 8 } else { 8 })?;
        let first_pos_buf = self.pool.alloc_uninit(numel * 4)?;
        let uniq_len_buf = self.pool.alloc_zeroed(4)?;

        let sv_mem = require_raw_mem(&sorted_vals)?;
        let si_mem = require_raw_mem(&sorted_idxs)?;
        let uv_mem = require_raw_mem(&uniq_vals_full)?;
        let inv_mem = require_raw_mem(&inv_buf)?;
        let cnt_mem = require_raw_mem(&counts_full)?;
        let fp_mem = require_raw_mem(&first_pos_buf)?;
        let ul_mem = require_raw_mem(&uniq_len_buf)?;

        let numel_u32 = to_u32(numel, "unique numel")?;
        let eb_u32 = to_u32(elem_bytes, "unique elem_bytes")?;
        let dtype_code = all17_dtype_code(x.dtype);

        let (cu2, hit2) = self.launch_cached_kernel(
            "unique_compact_sorted",
            SORT_TOPK_UNIQUE_SRC,
            &[1],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, sv_mem)?;
                ctx.set_arg_mem(k, 1, si_mem)?;
                ctx.set_arg_mem(k, 2, uv_mem)?;
                ctx.set_arg_mem(k, 3, inv_mem)?;
                ctx.set_arg_mem(k, 4, cnt_mem)?;
                ctx.set_arg_mem(k, 5, fp_mem)?;
                ctx.set_arg_mem(k, 6, ul_mem)?;
                ctx.set_arg_u32(k, 7, numel_u32)?;
                ctx.set_arg_u32(k, 8, eb_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)?;
                ctx.set_arg_u32(k, 10, u32::from(return_inverse))?;
                ctx.set_arg_u32(k, 11, u32::from(return_counts))
            },
        )?;
        let uniq_len = self.pool.read_u32_scalar(&uniq_len_buf)? as usize;

        if sorted || uniq_len <= 1 {
            let out_vals = self.pool.alloc_uninit(uniq_len * elem_bytes)?;
            self.pool
                .copy_buffer_range(&uniq_vals_full, 0, &out_vals, 0, uniq_len * elem_bytes)?;
            let out_counts = if return_counts {
                let c = self.pool.alloc_uninit(uniq_len * 8)?;
                self.pool
                    .copy_buffer_range(&counts_full, 0, &c, 0, uniq_len * 8)?;
                Some(c)
            } else {
                None
            };
            let out_inv = if return_inverse { Some(inv_buf) } else { None };
            return Ok((
                out_vals,
                uniq_len,
                out_inv,
                out_counts,
                cu0 + cu1 + cu2,
                hit0 && hit1 && hit2,
            ));
        }

        // Preserve first-occurrence order when `sorted == false` by sorting `first_pos[0..uniq_len]`.
        let fp_shape = Shape::new(&[uniq_len]);
        let fp_strides = Strides::contiguous(&fp_shape);
        let fp_storage = crate::StorageBuffer::Igpu(first_pos_buf);
        let fp_view = TensorView {
            buf: &fp_storage,
            shape: &fp_shape,
            strides: &fp_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let (_, order_buf, cu3, hit3) = self.run_sort(fp_view, 0, false)?;

        let out_vals = self.pool.alloc_uninit(uniq_len * elem_bytes)?;
        let out_counts_buf =
            self.pool
                .alloc_uninit(if return_counts { uniq_len * 8 } else { 8 })?;
        let old_to_new = self.pool.alloc_uninit(uniq_len * 4)?;
        let ord_mem = require_raw_mem(&order_buf)?;
        let ov_mem = require_raw_mem(&out_vals)?;
        let oc_mem = require_raw_mem(&out_counts_buf)?;
        let otn_mem = require_raw_mem(&old_to_new)?;
        let ul_u32 = to_u32(uniq_len, "unique uniq_len")?;

        let (cu4, hit4) = self.launch_cached_kernel(
            "unique_reorder_unsorted",
            SORT_TOPK_UNIQUE_SRC,
            &[uniq_len],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, uv_mem)?;
                ctx.set_arg_mem(k, 1, cnt_mem)?;
                ctx.set_arg_mem(k, 2, ord_mem)?;
                ctx.set_arg_mem(k, 3, ov_mem)?;
                ctx.set_arg_mem(k, 4, oc_mem)?;
                ctx.set_arg_mem(k, 5, otn_mem)?;
                ctx.set_arg_u32(k, 6, ul_u32)?;
                ctx.set_arg_u32(k, 7, eb_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(return_counts))
            },
        )?;

        let mut total_cu = cu0 + cu1 + cu2 + cu3 + cu4;
        let mut all_hit = hit0 && hit1 && hit2 && hit3 && hit4;
        let out_inv = if return_inverse {
            let (cu5, hit5) = self.launch_cached_kernel(
                "unique_remap_inverse",
                SORT_TOPK_UNIQUE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inv_mem)?;
                    ctx.set_arg_mem(k, 1, otn_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)
                },
            )?;
            total_cu += cu5;
            all_hit &= hit5;
            Some(inv_buf)
        } else {
            None
        };
        let out_counts = if return_counts {
            Some(out_counts_buf)
        } else {
            None
        };
        Ok((out_vals, uniq_len, out_inv, out_counts, total_cu, all_hit))
    }
}
