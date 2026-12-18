//! OpenCL 3.0 iGPU runtime launchers (`cpu_fallback_ops == 0`) for drop-in ops.
//!
//! Zero `unsafe` code and zero panics in production paths.

mod order_pred;
mod scatter_special;
#[cfg(test)]
mod tests;

use fire_types::{DType, FireResult, Shape};

use crate::cpu::dropin_ops::checked_out_bytes;
use crate::igpu::dropin_kernels::{
    dropin_scalar_dtype_code, is_igpu_dropin_scalar, NAN_REDUCE_SRC, SCATTER_REDUCE_SRC,
};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{require_raw_mem, to_u32, IgpuContext};

/// Returns `true` for all scalar dtypes natively supported by OpenCL iGPU Wave 11 drop-in ops,
/// including `I16`, `U16`, `U32`, and `U64` (`cpu_fallback_ops == 0`).
#[inline]
pub(crate) fn is_igpu_dropin_scalar_ext(dtype: DType) -> bool {
    is_igpu_dropin_scalar(dtype)
        || matches!(dtype, DType::I16 | DType::U16 | DType::U32 | DType::U64)
}

pub(super) const DROPIN_EXT_INT_SRC: &str = concat!(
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
pub(super) fn axis_layout_local(shape: &Shape, dim: usize) -> (usize, usize, usize) {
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

impl IgpuContext {
    pub(super) fn dropin_fill_float(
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

    pub(super) fn dropin_fill_int(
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

    pub(super) fn dropin_cast_f32_to_any_float(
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
}
