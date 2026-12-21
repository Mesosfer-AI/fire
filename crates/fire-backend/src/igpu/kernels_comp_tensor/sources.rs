//! OpenCL iGPU kernel sources for distance, search, histogram, scan, float, and bitwise ops.

macro_rules! comp_tensor_header_str {
    () => {
        concat!(
            dtype_conv_header_str!(),
            r#"
static inline long load_int_i64(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code == 7) {
        return ((const __global long*)buf)[idx];
    } else if (dtype_code == 13) {
        return (long)(((const __global ulong*)buf)[idx]);
    } else if (dtype_code == 3) {
        return (long)(((const __global int*)buf)[idx]);
    } else if (dtype_code == 12) {
        return (long)(ulong)(((const __global uint*)buf)[idx]);
    } else if (dtype_code == 10) {
        return (long)(((const __global short*)buf)[idx]);
    } else if (dtype_code == 11) {
        return (long)(((const __global ushort*)buf)[idx]);
    } else if (dtype_code == 4) {
        return (long)(((const __global char*)buf)[idx]);
    } else if (dtype_code == 5) {
        return (long)buf[idx];
    } else {
        return (buf[idx] != (uchar)0u) ? 1L : 0L;
    }
}

static inline void store_int_i64(__global uchar* buf, ulong idx, int dtype_code, long val) {
    if (dtype_code == 7) {
        ((__global long*)buf)[idx] = val;
    } else if (dtype_code == 13) {
        ((__global ulong*)buf)[idx] = (ulong)val;
    } else if (dtype_code == 3) {
        ((__global int*)buf)[idx] = (int)val;
    } else if (dtype_code == 12) {
        ((__global uint*)buf)[idx] = (uint)val;
    } else if (dtype_code == 10) {
        ((__global short*)buf)[idx] = (short)val;
    } else if (dtype_code == 11) {
        ((__global ushort*)buf)[idx] = (ushort)val;
    } else if (dtype_code == 4) {
        ((__global char*)buf)[idx] = (char)val;
    } else if (dtype_code == 5) {
        buf[idx] = (uchar)val;
    } else {
        buf[idx] = (val != 0L) ? (uchar)1u : (uchar)0u;
    }
}

static inline float load_any_f32(const __global uchar* buf, ulong idx, int dtype_code) {
    if (dtype_code <= 2) {
        return load_elem(buf, idx, dtype_code);
    }
    if (dtype_code == 13) {
        return (float)(((const __global ulong*)buf)[idx]);
    }
    return (float)load_int_i64(buf, idx, dtype_code);
}

static inline void store_any_f32(__global uchar* buf, ulong idx, int dtype_code, float val) {
    if (dtype_code <= 2) {
        store_elem(buf, idx, dtype_code, val);
    } else if (dtype_code == 13) {
        ((__global ulong*)buf)[idx] = (val <= 0.0f || isnan(val)) ? 0UL : (ulong)val;
    } else {
        store_int_i64(buf, idx, dtype_code, (long)val);
    }
}

static inline float quantize_float_code(float v, int dtype_code) {
    if (dtype_code == 1) {
        return fire_f16_to_f32(fire_f32_to_f16(v));
    } else if (dtype_code == 2) {
        return fire_bf16_to_f32(fire_f32_to_bf16(v));
    }
    return v;
}

// Exact comparison between signed 64-bit `long` and non-NaN IEEE-754 `float` without casting `long` to `float`.
// Returns -1 if i < f, 0 if i == f, +1 if i > f.
static inline int cmp_i64_f32(long i, float f) {
    const float TWO_63 = as_float(0x5F000000u);
    const float NEG_TWO_63 = as_float(0xDF000000u);
    const long MIN_I64 = (-9223372036854775807L - 1L);
    if (f >= TWO_63) {
        return -1;
    }
    if (f < NEG_TWO_63) {
        return 1;
    }
    if (f == NEG_TWO_63) {
        return (i == MIN_I64) ? 0 : 1;
    }
    float fl = floor(f);
    long fl_i = (long)fl;
    if (fl == f) {
        return (i < fl_i) ? -1 : ((i > fl_i) ? 1 : 0);
    }
    return (i <= fl_i) ? -1 : 1;
}

// Exact comparison between unsigned 64-bit `ulong` and non-NaN IEEE-754 `float`.
static inline int cmp_u64_f32(ulong u, float f) {
    const float TWO_64 = as_float(0x5F800000u);
    if (f >= TWO_64) {
        return -1;
    }
    if (f < 0.0f) {
        return 1;
    }
    float fl = floor(f);
    ulong fl_u = (ulong)fl;
    if (fl == f) {
        return (u < fl_u) ? -1 : ((u > fl_u) ? 1 : 0);
    }
    return (u <= fl_u) ? -1 : 1;
}

static inline int cmp_int_f32_any(long raw, int code, float f) {
    if (code == 13) {
        return cmp_u64_f32((ulong)raw, f);
    }
    return cmp_i64_f32(raw, f);
}

static inline int cmp_int_any(long a, int a_code, long b, int b_code) {
    if (a_code == 13 && b_code == 13) {
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    if (a_code == 13) {
        if (b < 0L) return 1;
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    if (b_code == 13) {
        if (a < 0L) return -1;
        ulong ua = (ulong)a;
        ulong ub = (ulong)b;
        return (ua < ub) ? -1 : ((ua > ub) ? 1 : 0);
    }
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}
"#
        )
    };
}

mod distance_search_hist_src;
mod scan_float_bitwise_src;

pub(super) use distance_search_hist_src::{
    CDIST_BWD_SRC, CDIST_FWD_SRC, HISTC_SRC, HISTOGRAM_SRC, HIST_MINMAX_SRC, ISIN_SRC,
    SEARCHSORTED_SRC,
};
pub(super) use scan_float_bitwise_src::{
    BITWISE_NOT_SRC, COMP_FLOAT_BIN_SRC, COMP_INT_BIN_SRC, CUMEXTREMUM_BWD_SRC,
    CUMEXTREMUM_FWD_SRC, FREXP_SRC, LDEXP_SRC, LOGCUMSUMEXP_BWD_SRC, LOGCUMSUMEXP_FWD_SRC,
};
