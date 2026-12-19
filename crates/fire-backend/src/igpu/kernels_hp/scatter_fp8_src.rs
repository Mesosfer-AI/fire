use crate::igpu::kernels::{dtype_conv_header_str, DTYPE_CONV_HEADER};

/// Converts a contiguous float/FP8 device buffer into an `F32` scratch accumulation buffer.
pub(super) const CAST_DTYPE_TO_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void cast_dtype_to_f32(
    const __global uchar* src,
    __global float* dst,
    const uint src_off,
    const uint numel,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    dst[gid] = load_elem(src, (ulong)src_off + gid, dtype_code);
}
"#
);

/// General byte-width `scatter(dim, index, src)` kernel for rank <= 8 with atomic OOB detection.
pub(super) const SCATTER_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_bytes(
    const __global uchar* index,
    const __global uchar* src,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = ((const __global uint*)src)[src_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = ((const __global ushort*)src)[src_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = ((const __global ulong*)src)[src_pos];
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = src[src_pos];
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        ulong s_b = src_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) `scatter(dim, index, src)` reading `[idx_dims, src_strides, out_strides]` from `meta`.
pub(super) const SCATTER_BYTES_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_bytes_nd(
    const __global uchar* index,
    const __global uchar* src,
    __global uchar* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = ((const __global uint*)src)[src_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = ((const __global ushort*)src)[src_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = ((const __global ulong*)src)[src_pos];
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = src[src_pos];
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        ulong s_b = src_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#
);

/// General byte-width `scatter(dim, index, value)` kernel for rank <= 8 with atomic OOB detection.
pub(super) const SCATTER_SCALAR_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_scalar_bytes(
    const __global uchar* index,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const long raw_bits_i,
    const int is_i64,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    ulong raw_bits = as_ulong(raw_bits_i);
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = (uint)(raw_bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = (ushort)(raw_bits & 0xFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = raw_bits;
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = (uchar)(raw_bits & 0xFFUL);
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[dst_pos * 2UL] = raw_bits;
        ((__global ulong*)dst)[dst_pos * 2UL + 1UL] = 0UL;
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = (b < 8u) ? (uchar)((raw_bits >> (8u * b)) & 0xFFUL) : (uchar)0u;
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) `scatter(dim, index, value)` reading `[idx_dims, out_strides]` from `meta`.
pub(super) const SCATTER_SCALAR_BYTES_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_scalar_bytes_nd(
    const __global uchar* index,
    __global uchar* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const long raw_bits_i,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[rank + (uint)i];
    }
    ulong raw_bits = as_ulong(raw_bits_i);
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = (uint)(raw_bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = (ushort)(raw_bits & 0xFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = raw_bits;
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = (uchar)(raw_bits & 0xFFUL);
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[dst_pos * 2UL] = raw_bits;
        ((__global ulong*)dst)[dst_pos * 2UL + 1UL] = 0UL;
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = (b < 8u) ? (uchar)((raw_bits >> (8u * b)) & 0xFFUL) : (uchar)0u;
        }
    }
}
"#
);

/// Widens `I8` (`1`), `U8` (`2`), `Bool` (`3`), `I16` (`4`), or `U16` (`5`) contiguous input into a `u32` scratch accumulator.
pub(super) const WIDEN_SMALL_INT_TO_U32_SRC: &str = r#"
__kernel void widen_small_int_to_u32(
    const __global uchar* src,
    __global uint* dst,
    const uint src_off,
    const uint numel,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong s = (ulong)src_off + gid;
    if (small_code == 1) {
        dst[gid] = (uint)(int)(((const __global char*)src)[s]);
    } else if (small_code == 2) {
        dst[gid] = (uint)(src[s]);
    } else if (small_code == 4) {
        dst[gid] = (uint)(int)(((const __global short*)src)[s]);
    } else if (small_code == 5) {
        dst[gid] = (uint)(((const __global ushort*)src)[s]);
    } else {
        dst[gid] = (src[s] != (uchar)0) ? 1u : 0u;
    }
}
"#;

/// Narrows a `u32` scratch accumulator back to `I8`/`U8` (`small_code = 1|2`), `Bool` (`3`), or `I16`/`U16` (`4|5`).
pub(super) const NARROW_U32_TO_SMALL_INT_SRC: &str = r#"
__kernel void narrow_u32_to_small_int(
    const __global uint* src,
    __global uchar* dst,
    const uint numel,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint v = src[gid];
    if (small_code == 3) {
        dst[gid] = (v != 0u) ? (uchar)1 : (uchar)0;
    } else if (small_code == 4 || small_code == 5) {
        ((__global ushort*)dst)[gid] = (ushort)(v & 0xFFFFu);
    } else {
        dst[gid] = (uchar)(v & 0xFFu);
    }
}
"#;

/// Atomic `u32` `scatter_add` for `I32(0)`, `I8(1)`, `U8(2)`, and `Bool(3)` (rank <= 8).
pub(super) const SCATTER_ADD_U32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_u32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global uint* acc_u32,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int small_code,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    if (small_code == 0) {
        uint sv = ((const __global uint*)src)[src_pos];
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 1) {
        uint sv = (uint)(int)(((const __global char*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 2) {
        uint sv = (uint)(src[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 4) {
        uint sv = (uint)(int)(((const __global short*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 5) {
        uint sv = (uint)(((const __global ushort*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else {
        if (src[src_pos] != (uchar)0) {
            atomic_or(acc_u32 + dst_pos, 1u);
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) atomic `u32` `scatter_add` for `I32(0)`, `I8(1)`, `U8(2)`, and `Bool(3)`.
pub(super) const SCATTER_ADD_U32_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_u32_nd(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global uint* acc_u32,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    if (small_code == 0) {
        uint sv = ((const __global uint*)src)[src_pos];
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 1) {
        uint sv = (uint)(int)(((const __global char*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 2) {
        uint sv = (uint)(src[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 4) {
        uint sv = (uint)(int)(((const __global short*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else if (small_code == 5) {
        uint sv = (uint)(((const __global ushort*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv);
    } else {
        if (src[src_pos] != (uchar)0) {
            atomic_or(acc_u32 + dst_pos, 1u);
        }
    }
}
"#
);

/// Wait-free 64-bit wrapping `scatter_add` for `I64` using core OpenCL 1.2 dual-32-bit `atomic_add`
/// with carry propagation (rank <= 8, no `cl_khr_int64_base_atomics` extension required).
pub(super) const SCATTER_ADD_I64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void atomic_add_u64(volatile __global ulong* addr, ulong delta) {
    if (delta == 0UL) return;
    uint d_lo = (uint)(delta & 0xFFFFFFFFUL);
    uint d_hi = (uint)(delta >> 32u);
    volatile __global uint* words = (volatile __global uint*)addr;
#ifdef __ENDIAN_LITTLE__
    volatile __global uint* lo_ptr = words;
    volatile __global uint* hi_ptr = words + 1;
#else
    volatile __global uint* lo_ptr = words + 1;
    volatile __global uint* hi_ptr = words;
#endif
    uint carry = 0u;
    if (d_lo != 0u) {
        uint old_lo = atomic_add(lo_ptr, d_lo);
        if ((uint)(old_lo + d_lo) < old_lo) {
            carry = 1u;
        }
    }
    uint hi_add = d_hi + carry;
    if (hi_add != 0u) {
        atomic_add(hi_ptr, hi_add);
    }
}

__kernel void scatter_add_i64(
    const __global uchar* index,
    const __global ulong* src,
    volatile __global ulong* dst,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    atomic_add_u64(dst + dst_pos, src[src_pos]);
}
"#
);

/// Arbitrary-rank (> 8) wait-free 64-bit wrapping `scatter_add` for `I64`.
pub(super) const SCATTER_ADD_I64_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void atomic_add_u64_nd(volatile __global ulong* addr, ulong delta) {
    if (delta == 0UL) return;
    uint d_lo = (uint)(delta & 0xFFFFFFFFUL);
    uint d_hi = (uint)(delta >> 32u);
    volatile __global uint* words = (volatile __global uint*)addr;
#ifdef __ENDIAN_LITTLE__
    volatile __global uint* lo_ptr = words;
    volatile __global uint* hi_ptr = words + 1;
#else
    volatile __global uint* lo_ptr = words + 1;
    volatile __global uint* hi_ptr = words;
#endif
    uint carry = 0u;
    if (d_lo != 0u) {
        uint old_lo = atomic_add(lo_ptr, d_lo);
        if ((uint)(old_lo + d_lo) < old_lo) {
            carry = 1u;
        }
    }
    uint hi_add = d_hi + carry;
    if (hi_add != 0u) {
        atomic_add(hi_ptr, hi_add);
    }
}

__kernel void scatter_add_i64_nd(
    const __global uchar* index,
    const __global ulong* src,
    volatile __global ulong* dst,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    atomic_add_u64_nd(dst + dst_pos, src[src_pos]);
}
"#
);

/// Atomic float-CAS `scatter_add(dim, index, src)` accumulating into an `F32` buffer (rank <= 8).
pub(super) const SCATTER_ADD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_f32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global float* acc_f32,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int src_dtype_code,
    const uint id0, const uint id1, const uint id2, const uint id3,
    const uint id4, const uint id5, const uint id6, const uint id7,
    const uint ss0, const uint ss1, const uint ss2, const uint ss3,
    const uint ss4, const uint ss5, const uint ss6, const uint ss7,
    const uint os0, const uint os1, const uint os2, const uint os3,
    const uint os4, const uint os5, const uint os6, const uint os7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    uint idims[8] = {id0, id1, id2, id3, id4, id5, id6, id7};
    uint sstrides[8] = {ss0, ss1, ss2, ss3, ss4, ss5, ss6, ss7};
    uint ostrides[8] = {os0, os1, os2, os3, os4, os5, os6, os7};
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)idims[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)sstrides[i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)ostrides[i];
    }
    float sv = load_elem(src, src_pos, src_dtype_code);
    atomic_add_f32(acc_f32 + dst_pos, sv);
}
"#
);

/// Arbitrary-rank (> 8) atomic float-CAS `scatter_add` reading `[idx_dims, src_strides, out_strides]` from `meta`.
pub(super) const SCATTER_ADD_F32_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void scatter_add_f32_nd(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global float* acc_f32,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint idx_numel,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint idx_off,
    const uint src_off,
    const int is_i64,
    const int src_dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)idx_numel) return;
    long target = load_index(index, (ulong)idx_off + gid, is_i64);
    if (target < 0L || target >= (long)x_dim_size) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong rem = gid;
    ulong src_pos = (ulong)src_off;
    ulong dst_pos = 0UL;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        src_pos += c * (ulong)meta[rank + (uint)i];
        ulong dc = ((uint)i == dim) ? (ulong)target : c;
        dst_pos += dc * (ulong)meta[2u * rank + (uint)i];
    }
    float sv = load_elem(src, src_pos, src_dtype_code);
    atomic_add_f32(acc_f32 + dst_pos, sv);
}
"#
);

/// Broadcast `take_along_dim(x, indices, dim)` with negative index normalization and atomic OOB flag (rank <= 8).
pub(super) const TAKE_ALONG_DIM_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void take_along_dim_bytes(
    const __global uchar* x,
    const __global uchar* indices,
    __global uchar* out,
    volatile __global uint* oob_flag,
    const uint out_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint x_off,
    const uint idx_off,
    const int is_i64,
    const uint od0, const uint od1, const uint od2, const uint od3,
    const uint od4, const uint od5, const uint od6, const uint od7,
    const uint xs0, const uint xs1, const uint xs2, const uint xs3,
    const uint xs4, const uint xs5, const uint xs6, const uint xs7,
    const uint is0, const uint is1, const uint is2, const uint is3,
    const uint is4, const uint is5, const uint is6, const uint is7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)out_numel) return;
    uint odims[8] = {od0, od1, od2, od3, od4, od5, od6, od7};
    uint xstrides[8] = {xs0, xs1, xs2, xs3, xs4, xs5, xs6, xs7};
    uint istrides[8] = {is0, is1, is2, is3, is4, is5, is6, is7};
    ulong rem = gid;
    ulong idx_pos = (ulong)idx_off;
    ulong x_base = (ulong)x_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)odims[i];
        ulong c = rem % d;
        rem /= d;
        idx_pos += c * (ulong)istrides[i];
        if ((uint)i != dim) {
            x_base += c * (ulong)xstrides[i];
        }
    }
    long raw = load_index(indices, idx_pos, is_i64);
    long lim = (long)x_dim_size;
    long norm = (raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong x_pos = x_base + (ulong)norm * (ulong)xstrides[dim];
    if (elem_bytes == 4u) {
        ((__global uint*)out)[gid] = ((const __global uint*)x)[x_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)out)[gid] = ((const __global ushort*)x)[x_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)out)[gid] = ((const __global ulong*)x)[x_pos];
    } else if (elem_bytes == 1u) {
        out[gid] = x[x_pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = x_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            out[d_b + (ulong)b] = x[s_b + (ulong)b];
        }
    }
}
"#
);

/// Arbitrary-rank (> 8) `take_along_dim` reading `[out_dims, x_strides, idx_strides]` from `meta`.
pub(super) const TAKE_ALONG_DIM_BYTES_ND_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void take_along_dim_bytes_nd(
    const __global uchar* x,
    const __global uchar* indices,
    __global uchar* out,
    const __global uint* meta,
    volatile __global uint* oob_flag,
    const uint out_numel,
    const uint elem_bytes,
    const uint rank,
    const uint dim,
    const uint x_dim_size,
    const uint x_off,
    const uint idx_off,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)out_numel) return;
    ulong rem = gid;
    ulong idx_pos = (ulong)idx_off;
    ulong x_base = (ulong)x_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong d = (ulong)meta[i];
        ulong c = rem % d;
        rem /= d;
        idx_pos += c * (ulong)meta[2u * rank + (uint)i];
        if ((uint)i != dim) {
            x_base += c * (ulong)meta[rank + (uint)i];
        }
    }
    long raw = load_index(indices, idx_pos, is_i64);
    long lim = (long)x_dim_size;
    long norm = (raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong x_pos = x_base + (ulong)norm * (ulong)meta[rank + dim];
    if (elem_bytes == 4u) {
        ((__global uint*)out)[gid] = ((const __global uint*)x)[x_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)out)[gid] = ((const __global ushort*)x)[x_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)out)[gid] = ((const __global ulong*)x)[x_pos];
    } else if (elem_bytes == 1u) {
        out[gid] = x[x_pos];
    } else {
        ulong d_b = gid * (ulong)elem_bytes;
        ulong s_b = x_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            out[d_b + (ulong)b] = x[s_b + (ulong)b];
        }
    }
}
"#
);

/// Atomic `u32` `index_add(dim, index, source, alpha)` for `I32(0)`, `I8(1)`, `U8(2)`, and `Bool(3)`.
pub(super) const INDEX_ADD_U32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_add_u32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global uint* acc_u32,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const int alpha_i32,
    const uint alpha_nz,
    const int is_i64,
    const int small_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong src_pos = (ulong)src_off + gid;
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    if (small_code == 0) {
        uint sv = ((const __global uint*)src)[src_pos];
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 1) {
        uint sv = (uint)(int)(((const __global char*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 2) {
        uint sv = (uint)(src[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 4) {
        uint sv = (uint)(int)(((const __global short*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else if (small_code == 5) {
        uint sv = (uint)(((const __global ushort*)src)[src_pos]);
        atomic_add(acc_u32 + dst_pos, sv * (uint)alpha_i32);
    } else {
        if (alpha_nz != 0u && src[src_pos] != (uchar)0) {
            atomic_or(acc_u32 + dst_pos, 1u);
        }
    }
}
"#
);

/// Wait-free 64-bit wrapping `index_add(dim, index, source, alpha)` for `I64`.
pub(super) const INDEX_ADD_I64_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
static inline void atomic_add_u64_ia(volatile __global ulong* addr, ulong delta) {
    if (delta == 0UL) return;
    uint d_lo = (uint)(delta & 0xFFFFFFFFUL);
    uint d_hi = (uint)(delta >> 32u);
    volatile __global uint* words = (volatile __global uint*)addr;
#ifdef __ENDIAN_LITTLE__
    volatile __global uint* lo_ptr = words;
    volatile __global uint* hi_ptr = words + 1;
#else
    volatile __global uint* lo_ptr = words + 1;
    volatile __global uint* hi_ptr = words;
#endif
    uint carry = 0u;
    if (d_lo != 0u) {
        uint old_lo = atomic_add(lo_ptr, d_lo);
        if ((uint)(old_lo + d_lo) < old_lo) {
            carry = 1u;
        }
    }
    uint hi_add = d_hi + carry;
    if (hi_add != 0u) {
        atomic_add(hi_ptr, hi_add);
    }
}

__kernel void index_add_i64(
    const __global uchar* index,
    const __global ulong* src,
    volatile __global ulong* dst,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const long alpha_i,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong sv = src[(ulong)src_off + gid];
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    atomic_add_u64_ia(dst + dst_pos, sv * as_ulong(alpha_i));
}
"#
);

/// Atomic float-CAS `index_add(dim, index, source, alpha)` accumulating into an `F32` buffer.
pub(super) const INDEX_ADD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_add_f32(
    const __global uchar* index,
    const __global uchar* src,
    volatile __global float* acc_f32,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const float alpha,
    const int is_i64,
    const int src_dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    float sv = load_elem(src, (ulong)src_off + gid, src_dtype_code);
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    atomic_add_f32(acc_f32 + dst_pos, alpha * sv);
}
"#
);

/// Byte-generic `index_copy(dim, index, source)` kernel with atomic OOB detection.
pub(super) const INDEX_COPY_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_copy_bytes(
    const __global uchar* index,
    const __global uchar* src,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint src_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const uint elem_bytes,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long target = load_index(index, (ulong)idx_off + j, is_i64);
    if (target < 0L || target >= (long)x_dim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong src_pos = (ulong)src_off + gid;
    ulong dst_pos = (o * (ulong)x_dim + (ulong)target) * (ulong)inner + i_in;
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = ((const __global uint*)src)[src_pos];
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = ((const __global ushort*)src)[src_pos];
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = ((const __global ulong*)src)[src_pos];
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = src[src_pos];
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        ulong s_b = src_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = src[s_b + (ulong)b];
        }
    }
}
"#
);

/// Byte-generic `index_fill(dim, index, value)` kernel supporting negative index normalization and OOB detection.
pub(super) const INDEX_FILL_BYTES_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void index_fill_bytes(
    const __global uchar* index,
    __global uchar* dst,
    volatile __global uint* oob_flag,
    const uint idx_off,
    const uint outer,
    const uint x_dim,
    const uint idx_len,
    const uint inner,
    const uint elem_bytes,
    const long raw_bits_i,
    const int is_i64
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)outer * (ulong)idx_len * (ulong)inner;
    if (gid >= total) return;
    ulong i_in = gid % (ulong)inner;
    ulong tmp = gid / (ulong)inner;
    ulong j = tmp % (ulong)idx_len;
    ulong o = tmp / (ulong)idx_len;
    long raw = load_index(index, (ulong)idx_off + j, is_i64);
    long lim = (long)x_dim;
    long norm = (raw < 0L) ? (raw + lim) : raw;
    if (norm < 0L || norm >= lim) {
        atomic_xchg(oob_flag, 1u);
        return;
    }
    ulong dst_pos = (o * (ulong)x_dim + (ulong)norm) * (ulong)inner + i_in;
    ulong raw_bits = as_ulong(raw_bits_i);
    if (elem_bytes == 4u) {
        ((__global uint*)dst)[dst_pos] = (uint)(raw_bits & 0xFFFFFFFFUL);
    } else if (elem_bytes == 2u) {
        ((__global ushort*)dst)[dst_pos] = (ushort)(raw_bits & 0xFFFFUL);
    } else if (elem_bytes == 8u) {
        ((__global ulong*)dst)[dst_pos] = raw_bits;
    } else if (elem_bytes == 1u) {
        dst[dst_pos] = (uchar)(raw_bits & 0xFFUL);
    } else if (elem_bytes == 16u) {
        ((__global ulong*)dst)[dst_pos * 2UL] = raw_bits;
        ((__global ulong*)dst)[dst_pos * 2UL + 1UL] = 0UL;
    } else {
        ulong d_b = dst_pos * (ulong)elem_bytes;
        for (uint b = 0u; b < elem_bytes; ++b) {
            dst[d_b + (ulong)b] = (b < 8u) ? (uchar)((raw_bits >> (8u * b)) & 0xFFUL) : (uchar)0u;
        }
    }
}
"#
);

/// Universal native on-device cast kernel extending `{F32(0), F16(1), BF16(2), I32(3), I64(4),
/// I8(5), U8(6), Bool(7)}` with bit-exact FP8 `{F8E4M3Fn(8), F8E5M2(9)}`.
pub(super) const CAST_ANY_FP8_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void cast_any_fp8(
    const __global uchar* src,
    __global uchar* dst,
    const uint src_off,
    const uint numel,
    const int src_code,
    const int dst_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong s_idx = (ulong)src_off + gid;
    ulong d_idx = gid;

    int src_is_float = (src_code <= 2 || src_code == 8 || src_code == 9);
    int dst_is_float = (dst_code <= 2 || dst_code == 8 || dst_code == 9);

    if (src_is_float) {
        float fv = load_elem(src, s_idx, src_code);
        if (dst_is_float) {
            store_elem(dst, d_idx, dst_code, fv);
        } else if (dst_code == 3) {
            int iv;
            if (isnan(fv)) {
                iv = 0;
            } else if (fv >= 2147483648.0f) {
                iv = 2147483647;
            } else if (fv <= -2147483648.0f) {
                iv = (-2147483647 - 1);
            } else {
                iv = (int)fv;
            }
            ((__global int*)dst)[d_idx] = iv;
        } else if (dst_code == 4) {
            long lv;
            if (isnan(fv)) {
                lv = 0L;
            } else if (fv >= 9223372036854775808.0f) {
                lv = 9223372036854775807L;
            } else if (fv <= -9223372036854775808.0f) {
                lv = (-9223372036854775807L - 1L);
            } else {
                lv = (long)fv;
            }
            ((__global long*)dst)[d_idx] = lv;
        } else if (dst_code == 5) {
            char cv;
            if (isnan(fv)) {
                cv = (char)0;
            } else if (fv >= 127.0f) {
                cv = (char)127;
            } else if (fv <= -128.0f) {
                cv = (char)-128;
            } else {
                cv = (char)(int)fv;
            }
            ((__global char*)dst)[d_idx] = cv;
        } else if (dst_code == 6) {
            uchar uv;
            if (isnan(fv) || fv <= 0.0f) {
                uv = (uchar)0;
            } else if (fv >= 255.0f) {
                uv = (uchar)255;
            } else {
                uv = (uchar)(uint)fv;
            }
            dst[d_idx] = uv;
        } else {
            dst[d_idx] = (fv != 0.0f) ? (uchar)1 : (uchar)0;
        }
        return;
    }

    long lv = 0L;
    if (src_code == 3) {
        lv = (long)(((const __global int*)src)[s_idx]);
    } else if (src_code == 4) {
        lv = ((const __global long*)src)[s_idx];
    } else if (src_code == 5) {
        lv = (long)(((const __global char*)src)[s_idx]);
    } else if (src_code == 6) {
        lv = (long)(src[s_idx]);
    } else {
        lv = (src[s_idx] != (uchar)0) ? 1L : 0L;
    }

    if (dst_is_float) {
        store_elem(dst, d_idx, dst_code, (float)lv);
    } else if (dst_code == 3) {
        ((__global int*)dst)[d_idx] = (int)lv;
    } else if (dst_code == 4) {
        ((__global long*)dst)[d_idx] = lv;
    } else if (dst_code == 5) {
        ((__global char*)dst)[d_idx] = (char)lv;
    } else if (dst_code == 6) {
        dst[d_idx] = (uchar)lv;
    } else {
        dst[d_idx] = (lv != 0L) ? (uchar)1 : (uchar)0;
    }
}
"#
);

/// Builds a local-memory tiled 2D FP8 `scaled_mm` OpenCL C kernel decoding `F8E4M3Fn`/`F8E5M2`
/// inline with arbitrary 2D strides on `A` and `B`, `f32` accumulation, scalar scales, and optional bias.
pub(super) fn scaled_mm_fp8_source(tile: usize) -> String {
    format!(
        r#"{DTYPE_CONV_HEADER}
#define TILE {tile}
static inline float load_fp8_inline(const __global uchar* buf, ulong idx, int fp8_kind) {{
    uchar bits = buf[idx];
    return (fp8_kind == 0) ? f8e4m3fn_to_f32(bits) : f8e5m2_to_f32(bits);
}}

__kernel void scaled_mm_fp8(
    const __global uchar* A,
    const __global uchar* B,
    const __global uchar* bias,
    __global uchar* C,
    const uint M,
    const uint N,
    const uint K,
    const uint a_off, const uint sa_r, const uint sa_c,
    const uint b_off, const uint sb_r, const uint sb_c,
    const uint bias_off,
    const uint has_bias,
    const float scale_a,
    const float scale_b,
    const int a_fp8_kind,
    const int b_fp8_kind,
    const int bias_dtype_code,
    const int out_dtype_code
) {{
    __local float As[TILE][TILE];
    __local float Bs[TILE][TILE];

    uint lx = get_local_id(0);
    uint ly = get_local_id(1);
    uint col = get_group_id(0) * (uint)TILE + lx;
    uint row = get_group_id(1) * (uint)TILE + ly;

    float acc = 0.0f;
    uint num_tiles = (K + (uint)TILE - 1u) / (uint)TILE;
    for (uint t = 0u; t < num_tiles; ++t) {{
        uint a_col = t * (uint)TILE + lx;
        uint b_row = t * (uint)TILE + ly;
        As[ly][lx] = (row < M && a_col < K)
            ? load_fp8_inline(A, (ulong)a_off + (ulong)row * (ulong)sa_r + (ulong)a_col * (ulong)sa_c, a_fp8_kind)
            : 0.0f;
        Bs[ly][lx] = (b_row < K && col < N)
            ? load_fp8_inline(B, (ulong)b_off + (ulong)b_row * (ulong)sb_r + (ulong)col * (ulong)sb_c, b_fp8_kind)
            : 0.0f;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0u; k < (uint)TILE; ++k) {{
            acc += As[ly][k] * Bs[k][lx];
        }}
        barrier(CLK_LOCAL_MEM_FENCE);
    }}
    if (row < M && col < N) {{
        float val = acc * (scale_a * scale_b);
        if (has_bias != 0u) {{
            val += load_elem(bias, (ulong)bias_off + (ulong)col, bias_dtype_code);
        }}
        store_elem(C, (ulong)row * (ulong)N + (ulong)col, out_dtype_code, val);
    }}
}}
"#
    )
}
