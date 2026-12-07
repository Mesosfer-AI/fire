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
    is_igpu_dropin_scalar, isclose_scalar_dtype_code, quantile_interp_code,
    scatter_reduce_mode_code, segment_reduce_mode_code, DROPIN_CHEBYSHEV_SRC, DROPIN_PRED_SRC,
    DROPIN_SPECIAL_UNARY_SRC, ISCLOSE_SRC, LOGICAL_XOR_SRC, NAN_REDUCE_SRC, ORDER_STATS_SRC,
    SCATTER_REDUCE_SRC, SEGMENT_REDUCE_SRC,
};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds,
    IgpuContext,
};
use crate::{StorageBuffer, TensorView};

/// Returns `true` for all scalar dtypes natively supported by OpenCL iGPU Wave 11 drop-in ops,
/// including `I16`, `U16`, `U32`, and `U64` (`cpu_fallback_ops == 0`).
#[inline]
pub(crate) fn is_igpu_dropin_scalar_ext(dtype: DType) -> bool {
    is_igpu_dropin_scalar(dtype)
        || matches!(dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64)
}

#[inline]
fn widen_dropin_int_target(dtype: DType) -> Option<DType> {
    match dtype {
        DType::I16 | DType::U16 => Some(DType::I32),
        DType::U32 => Some(DType::I64),
        _ => None,
    }
}

#[inline]
fn ext_int_code(dtype: DType) -> Option<i32> {
    match dtype {
        DType::I16 => Some(0),
        DType::U16 => Some(1),
        DType::U32 => Some(2),
        DType::U64 => Some(3),
        _ => None,
    }
}

#[inline]
fn empty_segment_bits_ext_int(mode: SegmentReduceMode, dtype: DType, initial: Option<f64>) -> u64 {
    if let Some(v) = initial {
        return match dtype {
            DType::U64 => v as u64,
            DType::U32 => u64::from(v as u32),
            DType::U16 => u64::from(v as u16),
            DType::I16 => ((v as i16) as i64) as u64,
            _ => (v as i64) as u64,
        };
    }
    match (mode, dtype) {
        (SegmentReduceMode::Sum, _) => 0,
        (SegmentReduceMode::Prod, _) => 1,
        (SegmentReduceMode::Max, DType::I16) => (i16::MIN as i64) as u64,
        (SegmentReduceMode::Max, DType::U16 | DType::U32 | DType::U64) => 0,
        (SegmentReduceMode::Min, DType::I16) => (i16::MAX as i64) as u64,
        (SegmentReduceMode::Min, DType::U16) => u64::from(u16::MAX),
        (SegmentReduceMode::Min, DType::U32) => u64::from(u32::MAX),
        (SegmentReduceMode::Min, DType::U64) => u64::MAX,
        _ => 0,
    }
}

const DROPIN_EXT_INT_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline int pair_lt_u64(ulong av, uint ai, ulong bv, uint bi) {
    if (av != bv) return (av < bv) ? 1 : 0;
    return (ai < bi) ? 1 : 0;
}

static inline void sift_down_pairs_u64(
    __global ulong* vals,
    __global uint* idxs,
    ulong base,
    uint start,
    uint end_excl
) {
    uint root = start;
    uint half_end = end_excl >> 1u;
    while (root < half_end) {
        uint child = (root << 1u) + 1u;
        uint swap_idx = root;
        ulong sv = vals[base + (ulong)swap_idx];
        uint si = idxs[base + (ulong)swap_idx];
        ulong cv = vals[base + (ulong)child];
        uint ci = idxs[base + (ulong)child];
        if (pair_lt_u64(sv, si, cv, ci) != 0) {
            swap_idx = child;
            sv = cv;
            si = ci;
        }
        uint right = child + 1u;
        if (right < end_excl) {
            ulong rv = vals[base + (ulong)right];
            uint ri = idxs[base + (ulong)right];
            if (pair_lt_u64(sv, si, rv, ri) != 0) {
                swap_idx = right;
            }
        }
        if (swap_idx == root) break;
        ulong tv = vals[base + (ulong)root];
        uint ti = idxs[base + (ulong)root];
        vals[base + (ulong)root] = vals[base + (ulong)swap_idx];
        idxs[base + (ulong)root] = idxs[base + (ulong)swap_idx];
        vals[base + (ulong)swap_idx] = tv;
        idxs[base + (ulong)swap_idx] = ti;
        root = swap_idx;
    }
}

__kernel void dropin_order_stat_u64(
    const __global ulong* x,
    __global ulong* scratch_v,
    __global uint* scratch_i,
    __global ulong* out_v,
    __global long* out_i,
    const uint x_off,
    const uint outer,
    const uint axis_len,
    const uint inner,
    const uint op_kind,
    const uint target_idx
) {
    ulong sid = (ulong)get_global_id(0);
    ulong slices = (ulong)outer * (ulong)inner;
    if (sid >= slices) return;
    ulong o = sid / (ulong)inner;
    ulong i = sid % (ulong)inner;
    ulong s_base = sid * (ulong)axis_len;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong pos = (ulong)x_off + (o * (ulong)axis_len + (ulong)k) * (ulong)inner + i;
        scratch_v[s_base + (ulong)k] = x[pos];
        scratch_i[s_base + (ulong)k] = k;
    }
    if (axis_len > 1u) {
        for (int st = (int)(axis_len >> 1u) - 1; st >= 0; --st) {
            sift_down_pairs_u64(scratch_v, scratch_i, s_base, (uint)st, axis_len);
        }
        for (uint end = axis_len - 1u; end > 0u; --end) {
            ulong tv = scratch_v[s_base];
            uint ti = scratch_i[s_base];
            scratch_v[s_base] = scratch_v[s_base + (ulong)end];
            scratch_i[s_base] = scratch_i[s_base + (ulong)end];
            scratch_v[s_base + (ulong)end] = tv;
            scratch_i[s_base + (ulong)end] = ti;
            sift_down_pairs_u64(scratch_v, scratch_i, s_base, 0u, end);
        }
    }
    if (op_kind == 2u) {
        uint best_count = 0u;
        ulong best_val = scratch_v[s_base];
        uint best_idx = scratch_i[s_base];
        uint p = 0u;
        while (p < axis_len) {
            ulong cur_v = scratch_v[s_base + (ulong)p];
            uint last_idx = scratch_i[s_base + (ulong)p];
            uint cnt = 1u;
            while (p + cnt < axis_len && scratch_v[s_base + (ulong)(p + cnt)] == cur_v) {
                last_idx = scratch_i[s_base + (ulong)(p + cnt)];
                cnt += 1u;
            }
            if (cnt > best_count) {
                best_count = cnt;
                best_val = cur_v;
                best_idx = last_idx;
            }
            p += cnt;
        }
        out_v[sid] = best_val;
        out_i[sid] = (long)best_idx;
    } else {
        uint pick = (op_kind == 0u) ? ((axis_len - 1u) >> 1u) : target_idx;
        out_v[sid] = scratch_v[s_base + (ulong)pick];
        out_i[sid] = (long)scratch_i[s_base + (ulong)pick];
    }
}

__kernel void dropin_scatter_fwd_u64(
    const __global uchar* index,
    const __global ulong* src,
    __global ulong* acc,
    __global int* counts,
    volatile __global uint* oob_flag,
    const __global uint* meta,
    const uint idx_off,
    const uint src_off,
    const uint slices_idx,
    const uint rank,
    const uint dim,
    const uint in_dim_size,
    const uint mode,
    const uint include_self,
    const int idx_is_i64
) {
    ulong sid = (ulong)get_global_id(0);
    if (sid >= (ulong)slices_idx) return;

    ulong base_in = 0UL;
    ulong base_idx = 0UL;
    ulong base_src = 0UL;
    uint axis_len = 1u;
    if (rank > 0u) {
        ulong rem = sid;
        for (int d = (int)rank - 1; d >= 0; --d) {
            uint du = (uint)d;
            uint d_sz = meta[du];
            if (du == dim) {
                axis_len = d_sz;
            } else {
                ulong coord = rem % (ulong)d_sz;
                rem /= (ulong)d_sz;
                base_in += coord * (ulong)meta[rank + du];
                base_idx += coord * (ulong)meta[2u * rank + du];
                base_src += coord * (ulong)meta[3u * rank + du];
            }
        }
    }
    ulong in_d_stride = (rank > 0u) ? (ulong)meta[rank + dim] : 0UL;
    ulong idx_d_stride = (rank > 0u) ? (ulong)meta[2u * rank + dim] : 0UL;
    ulong src_d_stride = (rank > 0u) ? (ulong)meta[3u * rank + dim] : 0UL;

    for (uint k = 0u; k < axis_len; ++k) {
        ulong idx_pos = (ulong)idx_off + base_idx + (ulong)k * idx_d_stride;
        long dst_d = load_index(index, idx_pos, idx_is_i64);
        if (dst_d < 0L || dst_d >= (long)in_dim_size) {
            atomic_or(oob_flag, 1u);
            continue;
        }
        ulong dst_pos = base_in + (ulong)dst_d * in_d_stride;
        ulong src_pos = (ulong)src_off + base_src + (ulong)k * src_d_stride;
        ulong sv = src[src_pos];
        int prev_cnt = counts[dst_pos];
        if (prev_cnt == 0 && include_self == 0u) {
            acc[dst_pos] = sv;
        } else {
            ulong cur = acc[dst_pos];
            if (mode == 0u || mode == 2u) {
                acc[dst_pos] = cur + sv;
            } else if (mode == 1u) {
                acc[dst_pos] = cur * sv;
            } else if (mode == 3u) {
                if (sv > cur) acc[dst_pos] = sv;
            } else {
                if (sv < cur) acc[dst_pos] = sv;
            }
        }
        counts[dst_pos] = prev_cnt + 1;
    }
}

__kernel void dropin_scatter_finalize_u64(
    const __global ulong* acc,
    const __global int* counts,
    __global ulong* out,
    const uint numel,
    const uint mode,
    const uint include_self
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong v = acc[gid];
    int cnt = counts[gid];
    if (mode == 2u && cnt > 0) {
        ulong denom = (ulong)cnt + ((include_self != 0u) ? 1UL : 0UL);
        v = v / denom;
    }
    out[gid] = v;
}

static inline ulong load_ext_int_bits(const __global uchar* buf, ulong idx, int code) {
    if (code == 0) return (ulong)(long)(((const __global short*)buf)[idx]);
    if (code == 1) return (ulong)(((const __global ushort*)buf)[idx]);
    if (code == 2) return (ulong)(((const __global uint*)buf)[idx]);
    return ((const __global ulong*)buf)[idx];
}

static inline void store_ext_int_bits(__global uchar* buf, ulong idx, int code, ulong val) {
    if (code == 0) ((__global short*)buf)[idx] = (short)val;
    else if (code == 1) ((__global ushort*)buf)[idx] = (ushort)val;
    else if (code == 2) ((__global uint*)buf)[idx] = (uint)val;
    else ((__global ulong*)buf)[idx] = val;
}

__kernel void dropin_segment_reduce_ext_int(
    const __global uchar* data,
    const __global uint* offsets,
    const __global uint* lengths,
    __global uchar* out,
    const uint d_off,
    const uint outer,
    const uint axis_len,
    const uint num_segs,
    const uint inner,
    const uint mode,
    const uint has_init,
    const ulong init_bits,
    const ulong empty_bits,
    const int ext_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)num_segs * (ulong)inner;
    if (gid >= total) return;

    ulong j = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong seg = tmp % (ulong)num_segs;
    ulong o = tmp / (ulong)num_segs;

    uint seg_off = offsets[seg];
    uint seg_len = lengths[seg];
    if (seg_len == 0u) {
        store_ext_int_bits(out, gid, ext_code, empty_bits);
        return;
    }

    int is_signed = (ext_code == 0) ? 1 : 0;
    ulong base = (ulong)d_off + o * (ulong)axis_len * (ulong)inner + j;
    ulong acc;
    uint start_k = 0u;
    if (has_init != 0u) {
        acc = init_bits;
    } else if (mode == 0u) {
        acc = 0UL;
    } else if (mode == 1u) {
        acc = 1UL;
    } else {
        acc = load_ext_int_bits(data, base + (ulong)seg_off * (ulong)inner, ext_code);
        start_k = 1u;
    }

    for (uint k = start_k; k < seg_len; ++k) {
        ulong v = load_ext_int_bits(data, base + (ulong)(seg_off + k) * (ulong)inner, ext_code);
        if (mode == 0u) {
            acc += v;
        } else if (mode == 1u) {
            acc *= v;
        } else if (mode == 3u) {
            if ((is_signed != 0) ? ((long)v > (long)acc) : (v > acc)) acc = v;
        } else {
            if ((is_signed != 0) ? ((long)v < (long)acc) : (v < acc)) acc = v;
        }
    }
    store_ext_int_bits(out, gid, ext_code, acc);
}

__kernel void dropin_u64_to_clamped_i64(
    const __global ulong* src,
    __global long* dst,
    const uint src_off,
    const uint numel
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong v = src[(ulong)src_off + gid];
    dst[gid] = (v > 9223372036854775807UL) ? 9223372036854775807L : (long)v;
}
"#
);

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

    // ========================================================================
    // 2. Broadcasted Logical XOR
    // ========================================================================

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
        if input.dtype == DType::U64 {
            return self.run_scatter_reduce_u64(
                input,
                dim,
                index,
                src,
                mode,
                include_self,
                idx_i64,
            );
        }
        if matches!(input.dtype, DType::I16 | DType::U16 | DType::U32) {
            let (in_w, cu0, hit0) = self.run_cast(input, DType::I64)?;
            let (src_w, cu1, hit1) = self.run_cast(src, DType::I64)?;
            let in_st = Strides::contiguous(input.shape);
            let src_st = Strides::contiguous(src.shape);
            let in_storage = StorageBuffer::Igpu(in_w);
            let src_storage = StorageBuffer::Igpu(src_w);
            let in_view = TensorView {
                buf: &in_storage,
                shape: input.shape,
                strides: &in_st,
                offset: 0,
                dtype: DType::I64,
            };
            let src_view = TensorView {
                buf: &src_storage,
                shape: src.shape,
                strides: &src_st,
                offset: 0,
                dtype: DType::I64,
            };
            let (out_w, cu2, hit2) =
                self.run_scatter_reduce(in_view, dim, index, src_view, mode, include_self)?;
            let out_storage = StorageBuffer::Igpu(out_w);
            let out_view = TensorView {
                buf: &out_storage,
                shape: input.shape,
                strides: &in_st,
                offset: 0,
                dtype: DType::I64,
            };
            let (out, cu3, hit3) = self.run_cast(out_view, input.dtype)?;
            return Ok((out, cu0 + cu1 + cu2 + cu3, hit0 && hit1 && hit2 && hit3));
        }
        let dtype_code = dropin_scalar_dtype_code(input.dtype)?;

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
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if let Some(ec) = ext_int_code(data.dtype) {
            return self
                .run_segment_reduce_ext_int(data, lengths, axis, mode, initial, out_shape, ec);
        }
        let dtype_code = dropin_scalar_dtype_code(data.dtype)?;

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
        if n_view.dtype == DType::U64 {
            let _ = n_view.strides.expand(n_view.shape, out_shape)?;
            let n_numel = n_view.shape.checked_numel()?;
            let (n_wide, cu0, hit0) = if n_numel == 0 {
                let _ = require_igpu_buf(&n_view)?;
                (self.pool.alloc_zeroed(0)?, 0, true)
            } else {
                let (n_mem, n_off, _n_tmp) = self.ensure_contiguous_igpu(n_view)?;
                let out_i64 = self.pool.alloc_uninit(checked_out_bytes(
                    n_numel,
                    DType::I64,
                    "dropin_chebyshev u64_clamp",
                )?)?;
                let out_mem = require_raw_mem(&out_i64)?;
                let n_u32 = to_u32(n_numel, "dropin_chebyshev n_numel")?;
                let (cu, hit) = self.launch_cached_kernel(
                    "dropin_u64_to_clamped_i64",
                    DROPIN_EXT_INT_SRC,
                    &[n_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, n_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, n_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)
                    },
                )?;
                drop(_n_tmp);
                (out_i64, cu, hit)
            };
            let n_st = Strides::contiguous(n_view.shape);
            let n_storage = StorageBuffer::Igpu(n_wide);
            let nv = TensorView {
                buf: &n_storage,
                shape: n_view.shape,
                strides: &n_st,
                offset: 0,
                dtype: DType::I64,
            };
            let (out, cu1, hit1) = self.run_dropin_chebyshev(kind, x, nv, out_shape)?;
            return Ok((out, cu0 + cu1, hit0 && hit1));
        }
        if matches!(n_view.dtype, DType::I16 | DType::U16 | DType::U32) {
            let (n_wide, cu0, hit0) = self.run_cast(n_view, DType::I64)?;
            let n_st = Strides::contiguous(n_view.shape);
            let n_storage = StorageBuffer::Igpu(n_wide);
            let nv = TensorView {
                buf: &n_storage,
                shape: n_view.shape,
                strides: &n_st,
                offset: 0,
                dtype: DType::I64,
            };
            let (out, cu1, hit1) = self.run_dropin_chebyshev(kind, x, nv, out_shape)?;
            return Ok((out, cu0 + cu1, hit0 && hit1));
        }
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

    #[allow(clippy::too_many_arguments)]
    fn run_scatter_reduce_u64(
        &self,
        input: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
        mode: ScatterReduceMode,
        include_self: bool,
        idx_i64: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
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
        let Some((acc, cu0, hit0)) = self.materialize_contiguous(input)? else {
            return Err(FireError::BackendError(
                "scatter_reduce: failed to materialize U64 input on iGPU".into(),
            ));
        };
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, _src_tmp) = self.ensure_contiguous_igpu(src)?;
        let meta_bytes = pack_scatter_meta(input.shape, index.shape, src.shape)?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let acc_mem = require_raw_mem(&acc)?;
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
        let in_n_u32 = to_u32(in_numel, "scatter_reduce_u64 in_numel")?;
        let slices_u32 = to_u32(slices_idx, "scatter_reduce_u64 slices_idx")?;
        let rank_u32 = to_u32(rank, "scatter_reduce_u64 rank")?;
        let dim_u32 = to_u32(dim, "scatter_reduce_u64 dim")?;
        let in_dim_u32 = to_u32(in_dim_size, "scatter_reduce_u64 in_dim_size")?;
        let mode_u32 = scatter_reduce_mode_code(mode);
        let inc_u32 = u32::from(include_self);

        let (cu1, hit1) = self.launch_cached_kernel(
            "dropin_scatter_fwd_u64",
            DROPIN_EXT_INT_SRC,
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
                ctx.set_arg_i32(k, 14, idx_i64)
            },
        )?;
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_reduce: index out of bounds for dim {dim} with size {in_dim_size}"
            )));
        }

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(in_numel, DType::U64, "scatter_reduce")?)?;
        let out_mem = require_raw_mem(&out)?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "dropin_scatter_finalize_u64",
            DROPIN_EXT_INT_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, acc_mem)?;
                ctx.set_arg_mem(k, 1, counts_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, in_n_u32)?;
                ctx.set_arg_u32(k, 4, mode_u32)?;
                ctx.set_arg_u32(k, 5, inc_u32)
            },
        )?;
        drop((acc, meta_buf, counts, oob_buf));
        Ok((out, cu0 + cu1 + cu2, hit0 && hit1 && hit2))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_segment_reduce_ext_int(
        &self,
        data: TensorView<'_>,
        lengths: &[usize],
        axis: usize,
        mode: SegmentReduceMode,
        initial: Option<f64>,
        out_shape: Shape,
        ext_code: i32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_numel = out_shape.checked_numel()?;
        let empty_bits = empty_segment_bits_ext_int(mode, data.dtype, initial);
        let data_numel = data.shape.checked_numel()?;
        if data_numel == 0 {
            let total_bytes = checked_out_bytes(out_numel, data.dtype, "segment_reduce")?;
            let out = if empty_bits == 0 || total_bytes == 0 {
                self.pool.alloc_zeroed(total_bytes)?
            } else {
                let elem_bytes = data.dtype.byte_size();
                let mut bytes = Vec::with_capacity(total_bytes);
                let pat = &empty_bits.to_le_bytes()[..elem_bytes];
                for _ in 0..out_numel {
                    bytes.extend_from_slice(pat);
                }
                self.pool.alloc_from_bytes(&bytes)?
            };
            return Ok((out_shape, out, 0, true));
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
        let init_bits = initial.map_or(0u64, |v| {
            empty_segment_bits_ext_int(mode, data.dtype, Some(v))
        });

        let (cu, hit) = self.launch_cached_kernel(
            "dropin_segment_reduce_ext_int",
            DROPIN_EXT_INT_SRC,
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
                ctx.set_arg_u64(k, 11, init_bits)?;
                ctx.set_arg_u64(k, 12, empty_bits)?;
                ctx.set_arg_i32(k, 13, ext_code)
            },
        )?;
        drop(off_buf);
        drop(len_buf);
        Ok((out_shape, out, cu, hit))
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, Shape, Strides};

    use crate::dispatch_dropin::{run_isclose, run_segment_reduce, SegmentReduceMode};
    use crate::{execution_stats, igpu_is_available, StorageBuffer, TensorView};

    fn make_u64_buf(dev: Device, vals: &[u64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc u64 buf")
    }

    fn make_i64_buf(dev: Device, vals: &[i64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc i64 buf")
    }

    fn make_f32_buf(dev: Device, vals: &[f32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::from_bytes(dev, &bytes).expect("alloc f32 buf")
    }

    fn view<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn igpu_isclose_u64_and_mixed_int_matches_cpu_zero_fallback() {
        if !igpu_is_available() {
            return;
        }
        let stats_before = execution_stats();
        let fb_before = stats_before.cpu_fallback_ops;
        let igpu_before = stats_before.igpu_ops;

        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);

        // 1. U64([16_777_216]) vs U64([16_777_217]) with rtol=0.0, atol=0.5 -> [false]
        for (a_vals, b_vals, rtol, atol, expected) in [
            (
                vec![16_777_216u64],
                vec![16_777_217u64],
                0.0,
                0.5,
                vec![false],
            ),
            (
                vec![1_000_000_000u64],
                vec![1_000_000_030u64],
                0.0,
                1.0,
                vec![false],
            ),
            (
                vec![1_000_000_000u64],
                vec![1_000_000_030u64],
                0.0,
                30.0,
                vec![true],
            ),
            (vec![u64::MAX], vec![u64::MAX - 1], 0.0, 0.5, vec![false]),
            (vec![u64::MAX], vec![u64::MAX - 1], 0.0, 1.0, vec![true]),
        ] {
            let ca = make_u64_buf(Device::Cpu, &a_vals);
            let cb = make_u64_buf(Device::Cpu, &b_vals);
            let cpu_out = run_isclose(
                view(&ca, &s1, &st1, DType::U64),
                view(&cb, &s1, &st1, DType::U64),
                &s1,
                rtol,
                atol,
                false,
            )
            .expect("cpu isclose u64")
            .copy_to_host_bool()
            .expect("cpu bool");

            let ga = make_u64_buf(Device::Igpu, &a_vals);
            let gb = make_u64_buf(Device::Igpu, &b_vals);
            let gpu_out = run_isclose(
                view(&ga, &s1, &st1, DType::U64),
                view(&gb, &s1, &st1, DType::U64),
                &s1,
                rtol,
                atol,
                false,
            )
            .expect("igpu isclose u64")
            .copy_to_host_bool()
            .expect("igpu bool");

            assert_eq!(cpu_out, expected);
            assert_eq!(gpu_out, cpu_out);
        }

        // 2. Mixed U64 vs I64 (both orders, positive/negative, >2^24, u64::MAX vs -1)
        let s5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&s5);
        let u_vals = [16_777_216u64, 16_777_216u64, 0u64, 10u64, u64::MAX];
        let i_vals = [16_777_217i64, 16_777_216i64, 0i64, -5i64, -1i64];
        for (rtol, atol) in [(0.0, 0.0), (0.0, 15.0), (0.0, 14.0), (1.0, 1.0)] {
            let cu = make_u64_buf(Device::Cpu, &u_vals);
            let ci = make_i64_buf(Device::Cpu, &i_vals);
            let gu = make_u64_buf(Device::Igpu, &u_vals);
            let gi = make_i64_buf(Device::Igpu, &i_vals);

            let cpu_ui = run_isclose(
                view(&cu, &s5, &st5, DType::U64),
                view(&ci, &s5, &st5, DType::I64),
                &s5,
                rtol,
                atol,
                false,
            )
            .expect("cpu isclose u64/i64")
            .copy_to_host_bool()
            .expect("cpu bool");
            let gpu_ui = run_isclose(
                view(&gu, &s5, &st5, DType::U64),
                view(&gi, &s5, &st5, DType::I64),
                &s5,
                rtol,
                atol,
                false,
            )
            .expect("igpu isclose u64/i64")
            .copy_to_host_bool()
            .expect("igpu bool");
            assert_eq!(
                gpu_ui, cpu_ui,
                "u64 vs i64 mismatch rtol={rtol} atol={atol}"
            );

            let cpu_iu = run_isclose(
                view(&ci, &s5, &st5, DType::I64),
                view(&cu, &s5, &st5, DType::U64),
                &s5,
                rtol,
                atol,
                false,
            )
            .expect("cpu isclose i64/u64")
            .copy_to_host_bool()
            .expect("cpu bool");
            let gpu_iu = run_isclose(
                view(&gi, &s5, &st5, DType::I64),
                view(&gu, &s5, &st5, DType::U64),
                &s5,
                rtol,
                atol,
                false,
            )
            .expect("igpu isclose i64/u64")
            .copy_to_host_bool()
            .expect("igpu bool");
            assert_eq!(
                gpu_iu, cpu_iu,
                "i64 vs u64 mismatch rtol={rtol} atol={atol}"
            );
        }

        // Exact check for mixed U64([16_777_216]) vs I64([16_777_217]) with rtol=0, atol=0
        let gu1 = make_u64_buf(Device::Igpu, &[16_777_216u64]);
        let gi1 = make_i64_buf(Device::Igpu, &[16_777_217i64]);
        let mixed_eq0 = run_isclose(
            view(&gu1, &s1, &st1, DType::U64),
            view(&gi1, &s1, &st1, DType::I64),
            &s1,
            0.0,
            0.0,
            false,
        )
        .expect("igpu mixed u64/i64 rtol=0 atol=0")
        .copy_to_host_bool()
        .expect("bool");
        assert_eq!(mixed_eq0, vec![false]);

        // 65-bit diff edge case: u64::MAX vs -1i64 (exact diff = 2^64)
        let gu_max = make_u64_buf(Device::Igpu, &[u64::MAX]);
        let gi_m1 = make_i64_buf(Device::Igpu, &[-1i64]);
        let diff_2p64_too_small = run_isclose(
            view(&gu_max, &s1, &st1, DType::U64),
            view(&gi_m1, &s1, &st1, DType::I64),
            &s1,
            0.0,
            1e10,
            false,
        )
        .expect("igpu u64::MAX vs -1 atol=1e10")
        .copy_to_host_bool()
        .expect("bool");
        assert_eq!(diff_2p64_too_small, vec![false]);

        let diff_2p64_exact = run_isclose(
            view(&gu_max, &s1, &st1, DType::U64),
            view(&gi_m1, &s1, &st1, DType::I64),
            &s1,
            0.0,
            18_446_744_073_709_551_616.0,
            false,
        )
        .expect("igpu u64::MAX vs -1 atol=2^64")
        .copy_to_host_bool()
        .expect("bool");
        assert_eq!(diff_2p64_exact, vec![true]);

        // Broadcasted U64 vs F32 smoke parity
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let gu_b = make_u64_buf(Device::Igpu, &[10u64, 20u64]);
        let gf_b = make_f32_buf(Device::Igpu, &[10.5f32]);
        let uf_out = run_isclose(
            view(&gu_b, &s2, &st2, DType::U64),
            view(&gf_b, &s1, &st1, DType::F32),
            &s2,
            0.0,
            0.5,
            false,
        )
        .expect("igpu u64/f32 bcast")
        .copy_to_host_bool()
        .expect("bool");
        assert_eq!(uf_out, vec![true, false]);

        // Empty-input U64 segment_reduce (Min -> u64::MAX) without wasted alloc_zeroed
        let s0 = Shape::new(&[0]);
        let st0 = Strides::contiguous(&s0);
        let empty_u64 = make_u64_buf(Device::Igpu, &[]);
        let (out_sh, seg_out) = run_segment_reduce(
            view(&empty_u64, &s0, &st0, DType::U64),
            &[0, 0],
            0,
            SegmentReduceMode::Min,
            None,
        )
        .expect("empty u64 segment_reduce min");
        assert_eq!(out_sh.dims(), &[2]);
        let seg_bytes = seg_out.copy_to_host_bytes().expect("read seg bytes");
        let seg_vals: Vec<u64> = seg_bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c))
            .collect();
        assert_eq!(seg_vals, vec![u64::MAX, u64::MAX]);

        let stats_after = execution_stats();
        assert!(
            stats_after.igpu_ops > igpu_before,
            "expected live OpenCL iGPU kernel executions"
        );
        assert_eq!(
            stats_after.cpu_fallback_ops - fb_before,
            0,
            "iGPU U64 isclose and segment_reduce must incur zero CPU fallbacks"
        );
    }
}
