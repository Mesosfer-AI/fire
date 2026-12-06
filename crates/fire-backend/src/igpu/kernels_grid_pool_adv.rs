//! OpenCL 1.2/3.0 zero-fallback iGPU kernels for Wave 9 4D/5D `affine_grid`, `grid_sample`
//! (forward + `grad_input` + `grad_grid`), 1D/3D pooling (`max_pool1d/3d`, `avg_pool1d/3d`,
//! `adaptive_avg/max_pool1d/3d`), and `max_unpool2d`.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::grid_pool_adv::{
    validate_adaptive_pool1d, validate_adaptive_pool1d_backward, validate_adaptive_pool3d,
    validate_adaptive_pool3d_backward, validate_affine_grid, validate_affine_grid_backward,
    validate_avg_pool1d_backward, validate_avg_pool3d_backward, validate_grid_sample,
    validate_grid_sample_backward, validate_max_pool1d_backward, validate_max_pool3d_backward,
    validate_max_unpool2d, validate_max_unpool2d_backward, validate_pool1d, validate_pool3d,
};
use crate::cpu::spatial_ext::checked_bytes;
use crate::dispatch_adv_vision::{
    GridSampleMode, GridSamplePaddingMode, MaxUnpool2dParams, Pool1dParams, Pool3dParams,
};
use crate::igpu::kernels::dtype_conv_header_str;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{float_dtype_code, index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

// ============================================================================
// Shared OpenCL C 1.2/3.0 Helper Preamble for Grid Sample (No fp64 / No fp16 ext)
// ============================================================================

macro_rules! grid_sample_helpers_str {
    () => {
        r#"
static inline float gs_unnormalize_grad(float coord, uint size, uint align_corners, float* grad_out) {
    if (align_corners != 0u) {
        float s = (float)(size - 1u);
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * 0.5f) * s;
    } else {
        float s = (float)size;
        *grad_out = s * 0.5f;
        return ((coord + 1.0f) * s - 1.0f) * 0.5f;
    }
}

static inline float gs_clip_grad(float val, uint size, float* grad_out) {
    if (val <= 0.0f) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float max_v = (float)(size - 1u);
    if (val >= max_v) {
        *grad_out = 0.0f;
        return max_v;
    }
    if (isnan(val) || isinf(val)) {
        *grad_out = 0.0f;
        return val;
    }
    *grad_out = 1.0f;
    return val;
}

static inline float gs_reflect_grad(float val, long twice_low, long twice_high, float* grad_out) {
    if (twice_low == twice_high) {
        *grad_out = 0.0f;
        return 0.0f;
    }
    float min_v = (float)twice_low * 0.5f;
    float span = (float)(twice_high - twice_low) * 0.5f;
    float v = val - min_v;
    float gm = 1.0f;
    if (v < 0.0f) {
        gm = -1.0f;
        v = -v;
    }
    float extra = fmod(v, span);
    int odd = (fmod(floor(v / span), 2.0f) != 0.0f) ? 1 : 0;
    if (odd == 0) {
        *grad_out = gm;
        return extra + min_v;
    } else {
        *grad_out = -gm;
        return span - extra + min_v;
    }
}

static inline float gs_compute_coords(float coord, uint size, int pad_mode, uint align_corners) {
    float dummy = 0.0f;
    if (pad_mode == 1) {
        return gs_clip_grad(coord, size, &dummy);
    } else if (pad_mode == 2) {
        long tl = (align_corners != 0u) ? 0L : -1L;
        long th = (align_corners != 0u) ? (2L * ((long)size - 1L)) : (2L * (long)size - 1L);
        float r = gs_reflect_grad(coord, tl, th, &dummy);
        return gs_clip_grad(r, size, &dummy);
    }
    return coord;
}

static inline float gs_compute_source_index_grad(
    float coord,
    uint size,
    int pad_mode,
    uint align_corners,
    float* grad_out
) {
    float c = gs_unnormalize_grad(coord, size, align_corners, grad_out);
    if (pad_mode == 1) {
        float gc = 0.0f;
        c = gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gc;
    } else if (pad_mode == 2) {
        long tl = (align_corners != 0u) ? 0L : -1L;
        long th = (align_corners != 0u) ? (2L * ((long)size - 1L)) : (2L * (long)size - 1L);
        float gr = 0.0f;
        float gc = 0.0f;
        c = gs_reflect_grad(c, tl, th, &gr);
        c = gs_clip_grad(c, size, &gc);
        *grad_out = (*grad_out) * gr * gc;
    }
    return c;
}

static inline long gs_safe_floor_long(float v, uint size) {
    if (isfinite(v) != 0 && v >= -2.0f && v <= (float)size + 1.0f) {
        return (long)floor(v);
    }
    return -10L;
}

static inline long gs_safe_nearest_long(float v, uint size) {
    if (isfinite(v) != 0 && v >= -1.0f && v <= (float)size) {
        return (long)rint(v);
    }
    return -10L;
}

static inline float gs_cubic_c1(float x) {
    const float A = -0.75f;
    return ((A + 2.0f) * x - (A + 3.0f)) * x * x + 1.0f;
}

static inline float gs_cubic_c2(float x) {
    const float A = -0.75f;
    return ((A * x - 5.0f * A) * x + 8.0f * A) * x - 4.0f * A;
}

static inline void gs_cubic_coeffs(float t, float c[4]) {
    float x1 = t;
    float x2 = 1.0f - t;
    c[0] = gs_cubic_c2(x1 + 1.0f);
    c[1] = gs_cubic_c1(x1);
    c[2] = gs_cubic_c1(x2);
    c[3] = gs_cubic_c2(x2 + 1.0f);
}

static inline void gs_cubic_coeffs_grad(float t, float cg[4]) {
    const float A = -0.75f;
    float x0 = -1.0f - t;
    float x1 = -t;
    float x2 = 1.0f - t;
    float x3 = 2.0f - t;
    cg[0] = (-3.0f * A * x0 - 10.0f * A) * x0 - 8.0f * A;
    cg[1] = (-3.0f * (A + 2.0f) * x1 - 2.0f * (A + 3.0f)) * x1;
    cg[2] = (3.0f * (A + 2.0f) * x2 - 2.0f * (A + 3.0f)) * x2;
    cg[3] = (3.0f * A * x3 - 10.0f * A) * x3 + 8.0f * A;
}

static inline long gs_resolve_cubic_tap(float tap, uint size, int pad_mode, uint align_corners) {
    float mapped = gs_compute_coords(tap, size, pad_mode, align_corners);
    if (isfinite(mapped) != 0 && mapped >= 0.0f && mapped < (float)size) {
        long idx = (long)mapped;
        return (idx < (long)size) ? idx : -1L;
    }
    return -1L;
}

static inline int gs_within_2d(long h, long w, uint H, uint W) {
    return (h >= 0L && h < (long)H && w >= 0L && w < (long)W) ? 1 : 0;
}

static inline int gs_within_3d(long d, long h, long w, uint D, uint H, uint W) {
    return (d >= 0L && d < (long)D && h >= 0L && h < (long)H && w >= 0L && w < (long)W) ? 1 : 0;
}
"#
    };
}

// ============================================================================
// OpenCL C 1.2/3.0 Kernel Sources
// ============================================================================

// ---------------------------- Affine Grid 4D & 5D ----------------------------

macro_rules! affine_grid_base_coord_str {
    () => {
        r#"
static inline float ag_base_coord(ulong idx, uint len, uint align_corners) {
    if (len <= 1u) return 0.0f;
    float step = 2.0f / (float)(len - 1u);
    float lin = (idx < (ulong)(len / 2u))
        ? (-1.0f + (float)idx * step)
        : (1.0f - (float)((ulong)(len - 1u) - idx) * step);
    return (align_corners != 0u) ? lin : ((lin * (float)(len - 1u)) / (float)len);
}
"#
    };
}

const AFFINE_GRID_4D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    affine_grid_base_coord_str!(),
    r#"
__kernel void affine_grid_4d_fwd_float(
    const __global uchar* theta,
    __global uchar* out,
    const uint th_off,
    const uint N,
    const uint H,
    const uint W,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)H * (ulong)W;
    if (gid >= total) return;
    ulong w = gid % (ulong)W;
    ulong tmp = gid / (ulong)W;
    ulong h = tmp % (ulong)H;
    ulong n = tmp / (ulong)H;

    float xw = ag_base_coord(w, W, align_corners);
    float yh = ag_base_coord(h, H, align_corners);
    ulong tb = (ulong)th_off + n * 6UL;
    float t00 = load_elem(theta, tb + 0UL, dtype_code);
    float t01 = load_elem(theta, tb + 1UL, dtype_code);
    float t02 = load_elem(theta, tb + 2UL, dtype_code);
    float t10 = load_elem(theta, tb + 3UL, dtype_code);
    float t11 = load_elem(theta, tb + 4UL, dtype_code);
    float t12 = load_elem(theta, tb + 5UL, dtype_code);

    ulong dst = gid * 2UL;
    store_elem(out, dst + 0UL, dtype_code, t00 * xw + t01 * yh + t02);
    store_elem(out, dst + 1UL, dtype_code, t10 * xw + t11 * yh + t12);
}
"#
);

const AFFINE_GRID_5D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    affine_grid_base_coord_str!(),
    r#"
__kernel void affine_grid_5d_fwd_float(
    const __global uchar* theta,
    __global uchar* out,
    const uint th_off,
    const uint N,
    const uint D,
    const uint H,
    const uint W,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * (ulong)D * (ulong)H * (ulong)W;
    if (gid >= total) return;
    ulong w = gid % (ulong)W;
    ulong tmp = gid / (ulong)W;
    ulong h = tmp % (ulong)H;
    tmp /= (ulong)H;
    ulong d = tmp % (ulong)D;
    ulong n = tmp / (ulong)D;

    float xw = ag_base_coord(w, W, align_corners);
    float yh = ag_base_coord(h, H, align_corners);
    float zd = ag_base_coord(d, D, align_corners);
    ulong tb = (ulong)th_off + n * 12UL;

    ulong dst = gid * 3UL;
    for (ulong r = 0UL; r < 3UL; ++r) {
        ulong rb = tb + r * 4UL;
        float v = load_elem(theta, rb + 0UL, dtype_code) * xw
                + load_elem(theta, rb + 1UL, dtype_code) * yh
                + load_elem(theta, rb + 2UL, dtype_code) * zd
                + load_elem(theta, rb + 3UL, dtype_code);
        store_elem(out, dst + r, dtype_code, v);
    }
}
"#
);

const AFFINE_GRID_4D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    affine_grid_base_coord_str!(),
    r#"
__kernel void affine_grid_4d_bwd_float(
    const __global uchar* grad_grid,
    __global uchar* grad_theta,
    const uint gg_off,
    const uint N,
    const uint H,
    const uint W,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * 6UL;
    if (gid >= total) return;
    ulong n = gid / 6UL;
    ulong rc = gid % 6UL;
    ulong r = rc / 3UL;
    ulong c = rc % 3UL;

    ulong base = (ulong)gg_off + n * (ulong)H * (ulong)W * 2UL;
    float acc = 0.0f;
    for (ulong h = 0UL; h < (ulong)H; ++h) {
        float yh = (c == 1UL) ? ag_base_coord(h, H, align_corners) : 0.0f;
        ulong row = base + h * (ulong)W * 2UL;
        for (ulong w = 0UL; w < (ulong)W; ++w) {
            float g = load_elem(grad_grid, row + w * 2UL + r, dtype_code);
            float b = (c == 0UL) ? ag_base_coord(w, W, align_corners)
                    : (c == 1UL) ? yh
                    : 1.0f;
            acc += g * b;
        }
    }
    store_elem(grad_theta, gid, dtype_code, acc);
}
"#
);

const AFFINE_GRID_5D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    affine_grid_base_coord_str!(),
    r#"
__kernel void affine_grid_5d_bwd_float(
    const __global uchar* grad_grid,
    __global uchar* grad_theta,
    const uint gg_off,
    const uint N,
    const uint D,
    const uint H,
    const uint W,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)N * 12UL;
    if (gid >= total) return;
    ulong n = gid / 12UL;
    ulong rc = gid % 12UL;
    ulong r = rc / 4UL;
    ulong c = rc % 4UL;

    ulong hw = (ulong)H * (ulong)W;
    ulong base = (ulong)gg_off + n * (ulong)D * hw * 3UL;
    float acc = 0.0f;
    for (ulong d = 0UL; d < (ulong)D; ++d) {
        float zd = (c == 2UL) ? ag_base_coord(d, D, align_corners) : 0.0f;
        ulong d_base = base + d * hw * 3UL;
        for (ulong h = 0UL; h < (ulong)H; ++h) {
            float yh = (c == 1UL) ? ag_base_coord(h, H, align_corners) : 0.0f;
            ulong h_base = d_base + h * (ulong)W * 3UL;
            for (ulong w = 0UL; w < (ulong)W; ++w) {
                float g = load_elem(grad_grid, h_base + w * 3UL + r, dtype_code);
                float b = (c == 0UL) ? ag_base_coord(w, W, align_corners)
                        : (c == 1UL) ? yh
                        : (c == 2UL) ? zd
                        : 1.0f;
                acc += g * b;
            }
        }
    }
    store_elem(grad_theta, gid, dtype_code, acc);
}
"#
);

// ---------------------------- Grid Sample 4D & 5D ----------------------------

const GRID_SAMPLE_4D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    grid_sample_helpers_str!(),
    r#"
__kernel void grid_sample_4d_fwd_float(
    const __global uchar* inp,
    const __global uchar* grid,
    __global uchar* out,
    const uint inp_off,
    const uint grid_off,
    const uint N,
    const uint C,
    const uint H_in,
    const uint W_in,
    const uint H_out,
    const uint W_out,
    const int mode,
    const int pad_mode,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)N * (ulong)C * out_hw;
    if (gid >= total) return;

    ulong spatial = gid % out_hw;
    ulong tmp = gid / out_hw;
    ulong c = tmp % (ulong)C;
    ulong n = tmp / (ulong)C;

    ulong g_idx = (ulong)grid_off + (n * out_hw + spatial) * 2UL;
    float x = load_elem(grid, g_idx + 0UL, dtype_code);
    float y = load_elem(grid, g_idx + 1UL, dtype_code);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_base = (ulong)inp_off + (n * (ulong)C + c) * in_hw;
    float res = 0.0f;

    if (mode == 0) {
        float dummy = 0.0f;
        float ix = gs_compute_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
        float iy = gs_compute_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
        long ix_nw = gs_safe_floor_long(ix, W_in);
        long iy_nw = gs_safe_floor_long(iy, H_in);
        long ix_ne = ix_nw + 1L;
        long iy_ne = iy_nw;
        long ix_sw = ix_nw;
        long iy_sw = iy_nw + 1L;
        long ix_se = ix_nw + 1L;
        long iy_se = iy_nw + 1L;

        float nw = ((float)ix_se - ix) * ((float)iy_se - iy);
        float ne = (ix - (float)ix_sw) * ((float)iy_sw - iy);
        float sw = ((float)ix_ne - ix) * (iy - (float)iy_ne);
        float se = (ix - (float)ix_nw) * (iy - (float)iy_nw);

        if (gs_within_2d(iy_nw, ix_nw, H_in, W_in) != 0) {
            res += load_elem(inp, in_base + (ulong)iy_nw * (ulong)W_in + (ulong)ix_nw, dtype_code) * nw;
        }
        if (gs_within_2d(iy_ne, ix_ne, H_in, W_in) != 0) {
            res += load_elem(inp, in_base + (ulong)iy_ne * (ulong)W_in + (ulong)ix_ne, dtype_code) * ne;
        }
        if (gs_within_2d(iy_sw, ix_sw, H_in, W_in) != 0) {
            res += load_elem(inp, in_base + (ulong)iy_sw * (ulong)W_in + (ulong)ix_sw, dtype_code) * sw;
        }
        if (gs_within_2d(iy_se, ix_se, H_in, W_in) != 0) {
            res += load_elem(inp, in_base + (ulong)iy_se * (ulong)W_in + (ulong)ix_se, dtype_code) * se;
        }
    } else if (mode == 1) {
        float dummy = 0.0f;
        float ix = gs_compute_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
        float iy = gs_compute_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
        long ix_n = gs_safe_nearest_long(ix, W_in);
        long iy_n = gs_safe_nearest_long(iy, H_in);
        if (gs_within_2d(iy_n, ix_n, H_in, W_in) != 0) {
            res = load_elem(inp, in_base + (ulong)iy_n * (ulong)W_in + (ulong)ix_n, dtype_code);
        }
    } else {
        float dummy = 0.0f;
        float ix = gs_unnormalize_grad(x, W_in, align_corners, &dummy);
        float iy = gs_unnormalize_grad(y, H_in, align_corners, &dummy);
        float ix_nw = floor(ix);
        float iy_nw = floor(iy);
        float xc[4];
        float yc[4];
        gs_cubic_coeffs(ix - ix_nw, xc);
        gs_cubic_coeffs(iy - iy_nw, yc);
        long xtaps[4];
        long ytaps[4];
        for (int k = 0; k < 4; ++k) {
            xtaps[k] = gs_resolve_cubic_tap(ix_nw - 1.0f + (float)k, W_in, pad_mode, align_corners);
            ytaps[k] = gs_resolve_cubic_tap(iy_nw - 1.0f + (float)k, H_in, pad_mode, align_corners);
        }
        for (int j = 0; j < 4; ++j) {
            if (ytaps[j] < 0L) continue;
            ulong row = in_base + (ulong)ytaps[j] * (ulong)W_in;
            float row_acc = 0.0f;
            for (int i = 0; i < 4; ++i) {
                if (xtaps[i] >= 0L) {
                    row_acc += load_elem(inp, row + (ulong)xtaps[i], dtype_code) * xc[i];
                }
            }
            res += row_acc * yc[j];
        }
    }

    store_elem(out, gid, dtype_code, res);
}
"#
);

const GRID_SAMPLE_4D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    grid_sample_helpers_str!(),
    r#"
__kernel void grid_sample_4d_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* inp,
    const __global uchar* grid,
    __global float* grad_in_f32,
    __global uchar* grad_grid,
    const uint go_off,
    const uint inp_off,
    const uint grid_off,
    const uint N,
    const uint C,
    const uint H_in,
    const uint W_in,
    const uint H_out,
    const uint W_out,
    const int mode,
    const int pad_mode,
    const uint align_corners,
    const uint need_gi,
    const uint need_gg,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)N * out_hw;
    if (gid >= total) return;

    ulong spatial = gid % out_hw;
    ulong n = gid / out_hw;
    ulong g_idx = (ulong)grid_off + gid * 2UL;
    float x = load_elem(grid, g_idx + 0UL, dtype_code);
    float y = load_elem(grid, g_idx + 1UL, dtype_code);

    ulong in_hw = (ulong)H_in * (ulong)W_in;

    if (mode == 0) {
        float gix_mult = 0.0f;
        float giy_mult = 0.0f;
        float ix = gs_compute_source_index_grad(x, W_in, pad_mode, align_corners, &gix_mult);
        float iy = gs_compute_source_index_grad(y, H_in, pad_mode, align_corners, &giy_mult);

        long ix_nw = gs_safe_floor_long(ix, W_in);
        long iy_nw = gs_safe_floor_long(iy, H_in);
        long ix_ne = ix_nw + 1L;
        long iy_ne = iy_nw;
        long ix_sw = ix_nw;
        long iy_sw = iy_nw + 1L;
        long ix_se = ix_nw + 1L;
        long iy_se = iy_nw + 1L;

        float nw = ((float)ix_se - ix) * ((float)iy_se - iy);
        float ne = (ix - (float)ix_sw) * ((float)iy_sw - iy);
        float sw = ((float)ix_ne - ix) * (iy - (float)iy_ne);
        float se = (ix - (float)ix_nw) * (iy - (float)iy_nw);

        int ok_nw = gs_within_2d(iy_nw, ix_nw, H_in, W_in);
        int ok_ne = gs_within_2d(iy_ne, ix_ne, H_in, W_in);
        int ok_sw = gs_within_2d(iy_sw, ix_sw, H_in, W_in);
        int ok_se = gs_within_2d(iy_se, ix_se, H_in, W_in);

        float gix = 0.0f;
        float giy = 0.0f;
        for (ulong c = 0UL; c < (ulong)C; ++c) {
            float g_out = load_elem(grad_out, (ulong)go_off + (n * (ulong)C + c) * out_hw + spatial, dtype_code);
            ulong gi_base = (n * (ulong)C + c) * in_hw;
            ulong in_base = (ulong)inp_off + gi_base;
            if (need_gi != 0u) {
                if (ok_nw != 0) atomic_add_f32(&grad_in_f32[gi_base + (ulong)iy_nw * (ulong)W_in + (ulong)ix_nw], nw * g_out);
                if (ok_ne != 0) atomic_add_f32(&grad_in_f32[gi_base + (ulong)iy_ne * (ulong)W_in + (ulong)ix_ne], ne * g_out);
                if (ok_sw != 0) atomic_add_f32(&grad_in_f32[gi_base + (ulong)iy_sw * (ulong)W_in + (ulong)ix_sw], sw * g_out);
                if (ok_se != 0) atomic_add_f32(&grad_in_f32[gi_base + (ulong)iy_se * (ulong)W_in + (ulong)ix_se], se * g_out);
            }
            if (need_gg != 0u) {
                if (ok_nw != 0) {
                    float v = load_elem(inp, in_base + (ulong)iy_nw * (ulong)W_in + (ulong)ix_nw, dtype_code);
                    gix -= v * ((float)iy_se - iy) * g_out;
                    giy -= v * ((float)ix_se - ix) * g_out;
                }
                if (ok_ne != 0) {
                    float v = load_elem(inp, in_base + (ulong)iy_ne * (ulong)W_in + (ulong)ix_ne, dtype_code);
                    gix += v * ((float)iy_sw - iy) * g_out;
                    giy -= v * (ix - (float)ix_sw) * g_out;
                }
                if (ok_sw != 0) {
                    float v = load_elem(inp, in_base + (ulong)iy_sw * (ulong)W_in + (ulong)ix_sw, dtype_code);
                    gix -= v * (iy - (float)iy_ne) * g_out;
                    giy += v * ((float)ix_ne - ix) * g_out;
                }
                if (ok_se != 0) {
                    float v = load_elem(inp, in_base + (ulong)iy_se * (ulong)W_in + (ulong)ix_se, dtype_code);
                    gix += v * (iy - (float)iy_nw) * g_out;
                    giy += v * (ix - (float)ix_nw) * g_out;
                }
            }
        }
        if (need_gg != 0u) {
            store_elem(grad_grid, gid * 2UL + 0UL, dtype_code, gix_mult * gix);
            store_elem(grad_grid, gid * 2UL + 1UL, dtype_code, giy_mult * giy);
        }
    } else if (mode == 1) {
        if (need_gi != 0u) {
            float dummy = 0.0f;
            float ix = gs_compute_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
            float iy = gs_compute_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
            long ix_n = gs_safe_nearest_long(ix, W_in);
            long iy_n = gs_safe_nearest_long(iy, H_in);
            if (gs_within_2d(iy_n, ix_n, H_in, W_in) != 0) {
                ulong off = (ulong)iy_n * (ulong)W_in + (ulong)ix_n;
                for (ulong c = 0UL; c < (ulong)C; ++c) {
                    float g_out = load_elem(grad_out, (ulong)go_off + (n * (ulong)C + c) * out_hw + spatial, dtype_code);
                    atomic_add_f32(&grad_in_f32[(n * (ulong)C + c) * in_hw + off], g_out);
                }
            }
        }
        if (need_gg != 0u) {
            store_elem(grad_grid, gid * 2UL + 0UL, dtype_code, 0.0f);
            store_elem(grad_grid, gid * 2UL + 1UL, dtype_code, 0.0f);
        }
    } else {
        float gix_mult = 0.0f;
        float giy_mult = 0.0f;
        float ix = gs_unnormalize_grad(x, W_in, align_corners, &gix_mult);
        float iy = gs_unnormalize_grad(y, H_in, align_corners, &giy_mult);
        float ix_nw = floor(ix);
        float iy_nw = floor(iy);
        float tx = ix - ix_nw;
        float ty = iy - iy_nw;
        float xc[4], yc[4], xcg[4], ycg[4];
        gs_cubic_coeffs(tx, xc);
        gs_cubic_coeffs(ty, yc);
        gs_cubic_coeffs_grad(tx, xcg);
        gs_cubic_coeffs_grad(ty, ycg);
        long xtaps[4], ytaps[4];
        for (int k = 0; k < 4; ++k) {
            xtaps[k] = gs_resolve_cubic_tap(ix_nw - 1.0f + (float)k, W_in, pad_mode, align_corners);
            ytaps[k] = gs_resolve_cubic_tap(iy_nw - 1.0f + (float)k, H_in, pad_mode, align_corners);
        }
        float gix = 0.0f;
        float giy = 0.0f;
        for (ulong c = 0UL; c < (ulong)C; ++c) {
            float g_out = load_elem(grad_out, (ulong)go_off + (n * (ulong)C + c) * out_hw + spatial, dtype_code);
            ulong gi_base = (n * (ulong)C + c) * in_hw;
            ulong in_base = (ulong)inp_off + gi_base;
            for (int j = 0; j < 4; ++j) {
                if (ytaps[j] < 0L) continue;
                ulong gi_row = gi_base + (ulong)ytaps[j] * (ulong)W_in;
                ulong in_row = in_base + (ulong)ytaps[j] * (ulong)W_in;
                for (int i = 0; i < 4; ++i) {
                    if (xtaps[i] < 0L) continue;
                    ulong tx_u = (ulong)xtaps[i];
                    if (need_gi != 0u) {
                        atomic_add_f32(&grad_in_f32[gi_row + tx_u], g_out * xc[i] * yc[j]);
                    }
                    if (need_gg != 0u) {
                        float val = load_elem(inp, in_row + tx_u, dtype_code);
                        gix -= val * xcg[i] * yc[j] * g_out;
                        giy -= val * ycg[j] * xc[i] * g_out;
                    }
                }
            }
        }
        if (need_gg != 0u) {
            store_elem(grad_grid, gid * 2UL + 0UL, dtype_code, gix_mult * gix);
            store_elem(grad_grid, gid * 2UL + 1UL, dtype_code, giy_mult * giy);
        }
    }
}
"#
);

const GRID_SAMPLE_5D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    grid_sample_helpers_str!(),
    r#"
__kernel void grid_sample_5d_fwd_float(
    const __global uchar* inp,
    const __global uchar* grid,
    __global uchar* out,
    const uint inp_off,
    const uint grid_off,
    const uint N,
    const uint C,
    const uint D_in,
    const uint H_in,
    const uint W_in,
    const uint D_out,
    const uint H_out,
    const uint W_out,
    const int mode,
    const int pad_mode,
    const uint align_corners,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_dhw = (ulong)D_out * (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)N * (ulong)C * out_dhw;
    if (gid >= total) return;

    ulong spatial = gid % out_dhw;
    ulong tmp = gid / out_dhw;
    ulong c = tmp % (ulong)C;
    ulong n = tmp / (ulong)C;

    ulong g_idx = (ulong)grid_off + (n * out_dhw + spatial) * 3UL;
    float x = load_elem(grid, g_idx + 0UL, dtype_code);
    float y = load_elem(grid, g_idx + 1UL, dtype_code);
    float z = load_elem(grid, g_idx + 2UL, dtype_code);

    float dummy = 0.0f;
    float ix = gs_compute_source_index_grad(x, W_in, pad_mode, align_corners, &dummy);
    float iy = gs_compute_source_index_grad(y, H_in, pad_mode, align_corners, &dummy);
    float iz = gs_compute_source_index_grad(z, D_in, pad_mode, align_corners, &dummy);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_dhw = (ulong)D_in * in_hw;
    ulong in_base = (ulong)inp_off + (n * (ulong)C + c) * in_dhw;
    float res = 0.0f;

    if (mode == 0) {
        long ix0 = gs_safe_floor_long(ix, W_in);
        long iy0 = gs_safe_floor_long(iy, H_in);
        long iz0 = gs_safe_floor_long(iz, D_in);
        long ix1 = ix0 + 1L;
        long iy1 = iy0 + 1L;
        long iz1 = iz0 + 1L;

        float wx0 = (float)ix1 - ix;
        float wx1 = ix - (float)ix0;
        float wy0 = (float)iy1 - iy;
        float wy1 = iy - (float)iy0;
        float wz0 = (float)iz1 - iz;
        float wz1 = iz - (float)iz0;

        long ds[2] = { iz0, iz1 };
        long hs[2] = { iy0, iy1 };
        long ws[2] = { ix0, ix1 };
        float wds[2] = { wz0, wz1 };
        float whs[2] = { wy0, wy1 };
        float wws[2] = { wx0, wx1 };

        for (int a = 0; a < 2; ++a) {
            if (ds[a] < 0L || ds[a] >= (long)D_in) continue;
            ulong d_off = in_base + (ulong)ds[a] * in_hw;
            for (int b = 0; b < 2; ++b) {
                if (hs[b] < 0L || hs[b] >= (long)H_in) continue;
                ulong h_off = d_off + (ulong)hs[b] * (ulong)W_in;
                float w_dh = wds[a] * whs[b];
                for (int k = 0; k < 2; ++k) {
                    if (ws[k] >= 0L && ws[k] < (long)W_in) {
                        res += load_elem(inp, h_off + (ulong)ws[k], dtype_code) * (w_dh * wws[k]);
                    }
                }
            }
        }
    } else {
        long ix_n = gs_safe_nearest_long(ix, W_in);
        long iy_n = gs_safe_nearest_long(iy, H_in);
        long iz_n = gs_safe_nearest_long(iz, D_in);
        if (gs_within_3d(iz_n, iy_n, ix_n, D_in, H_in, W_in) != 0) {
            res = load_elem(inp, in_base + (ulong)iz_n * in_hw + (ulong)iy_n * (ulong)W_in + (ulong)ix_n, dtype_code);
        }
    }

    store_elem(out, gid, dtype_code, res);
}
"#
);

const GRID_SAMPLE_5D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    grid_sample_helpers_str!(),
    r#"
__kernel void grid_sample_5d_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* inp,
    const __global uchar* grid,
    __global float* grad_in_f32,
    __global uchar* grad_grid,
    const uint go_off,
    const uint inp_off,
    const uint grid_off,
    const uint N,
    const uint C,
    const uint D_in,
    const uint H_in,
    const uint W_in,
    const uint D_out,
    const uint H_out,
    const uint W_out,
    const int mode,
    const int pad_mode,
    const uint align_corners,
    const uint need_gi,
    const uint need_gg,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_dhw = (ulong)D_out * (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)N * out_dhw;
    if (gid >= total) return;

    ulong spatial = gid % out_dhw;
    ulong n = gid / out_dhw;
    ulong g_idx = (ulong)grid_off + gid * 3UL;
    float x = load_elem(grid, g_idx + 0UL, dtype_code);
    float y = load_elem(grid, g_idx + 1UL, dtype_code);
    float z = load_elem(grid, g_idx + 2UL, dtype_code);

    float gix_mult = 0.0f;
    float giy_mult = 0.0f;
    float giz_mult = 0.0f;
    float ix = gs_compute_source_index_grad(x, W_in, pad_mode, align_corners, &gix_mult);
    float iy = gs_compute_source_index_grad(y, H_in, pad_mode, align_corners, &giy_mult);
    float iz = gs_compute_source_index_grad(z, D_in, pad_mode, align_corners, &giz_mult);

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_dhw = (ulong)D_in * in_hw;

    if (mode == 0) {
        long ix0 = gs_safe_floor_long(ix, W_in);
        long iy0 = gs_safe_floor_long(iy, H_in);
        long iz0 = gs_safe_floor_long(iz, D_in);
        long ix1 = ix0 + 1L;
        long iy1 = iy0 + 1L;
        long iz1 = iz0 + 1L;

        float wx0 = (float)ix1 - ix;
        float wx1 = ix - (float)ix0;
        float wy0 = (float)iy1 - iy;
        float wy1 = iy - (float)iy0;
        float wz0 = (float)iz1 - iz;
        float wz1 = iz - (float)iz0;

        long ds[2] = { iz0, iz1 };
        long hs[2] = { iy0, iy1 };
        long ws[2] = { ix0, ix1 };
        float wds[2] = { wz0, wz1 };
        float whs[2] = { wy0, wy1 };
        float wws[2] = { wx0, wx1 };
        float sgn[2] = { -1.0f, 1.0f };

        float gix = 0.0f;
        float giy = 0.0f;
        float giz = 0.0f;

        for (ulong c = 0UL; c < (ulong)C; ++c) {
            float g_out = load_elem(grad_out, (ulong)go_off + (n * (ulong)C + c) * out_dhw + spatial, dtype_code);
            ulong gi_base = (n * (ulong)C + c) * in_dhw;
            ulong in_base = (ulong)inp_off + gi_base;
            for (int a = 0; a < 2; ++a) {
                if (ds[a] < 0L || ds[a] >= (long)D_in) continue;
                ulong d_off = (ulong)ds[a] * in_hw;
                for (int b = 0; b < 2; ++b) {
                    if (hs[b] < 0L || hs[b] >= (long)H_in) continue;
                    ulong dh_off = d_off + (ulong)hs[b] * (ulong)W_in;
                    for (int k = 0; k < 2; ++k) {
                        if (ws[k] < 0L || ws[k] >= (long)W_in) continue;
                        ulong rel = dh_off + (ulong)ws[k];
                        if (need_gi != 0u) {
                            float wt = wds[a] * whs[b] * wws[k];
                            atomic_add_f32(&grad_in_f32[gi_base + rel], wt * g_out);
                        }
                        if (need_gg != 0u) {
                            float v = load_elem(inp, in_base + rel, dtype_code);
                            gix += v * (sgn[k] * whs[b] * wds[a]) * g_out;
                            giy += v * (wws[k] * sgn[b] * wds[a]) * g_out;
                            giz += v * (wws[k] * whs[b] * sgn[a]) * g_out;
                        }
                    }
                }
            }
        }
        if (need_gg != 0u) {
            store_elem(grad_grid, gid * 3UL + 0UL, dtype_code, gix_mult * gix);
            store_elem(grad_grid, gid * 3UL + 1UL, dtype_code, giy_mult * giy);
            store_elem(grad_grid, gid * 3UL + 2UL, dtype_code, giz_mult * giz);
        }
    } else {
        if (need_gi != 0u) {
            long ix_n = gs_safe_nearest_long(ix, W_in);
            long iy_n = gs_safe_nearest_long(iy, H_in);
            long iz_n = gs_safe_nearest_long(iz, D_in);
            if (gs_within_3d(iz_n, iy_n, ix_n, D_in, H_in, W_in) != 0) {
                ulong off = (ulong)iz_n * in_hw + (ulong)iy_n * (ulong)W_in + (ulong)ix_n;
                for (ulong c = 0UL; c < (ulong)C; ++c) {
                    float g_out = load_elem(grad_out, (ulong)go_off + (n * (ulong)C + c) * out_dhw + spatial, dtype_code);
                    atomic_add_f32(&grad_in_f32[(n * (ulong)C + c) * in_dhw + off], g_out);
                }
            }
        }
        if (need_gg != 0u) {
            store_elem(grad_grid, gid * 3UL + 0UL, dtype_code, 0.0f);
            store_elem(grad_grid, gid * 3UL + 1UL, dtype_code, 0.0f);
            store_elem(grad_grid, gid * 3UL + 2UL, dtype_code, 0.0f);
        }
    }
}
"#
);

// ---------------------------- 1D & 3D Pooling ----------------------------

const MAX_POOL1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool1d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const uint k_size,
    const uint stride,
    const uint padding,
    const uint dilation,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong plane = gid / (ulong)L_out;

    ulong x_base = (ulong)x_off + plane * (ulong)L_in;
    float best_val = -INFINITY;
    int best_idx = 0;
    int first = 1;
    for (uint kl = 0u; kl < k_size; ++kl) {
        long il = (long)ol * (long)stride + (long)kl * (long)dilation - (long)padding;
        if (il >= 0L && il < (long)L_in) {
            float v = load_elem(x, x_base + (ulong)il, dtype_code);
            if (first != 0 || v > best_val || isnan(v) != 0) {
                best_val = v;
                best_idx = (int)il;
                first = 0;
            }
        }
    }
    store_elem(vals_out, gid, dtype_code, best_val);
    idxs_out[gid] = best_idx;
}
"#
);

const MAX_POOL3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool3d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const uint kd, const uint kh, const uint kw,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint dd, const uint dh, const uint dw,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong out_dhw = (ulong)D_out * out_hw;
    ulong total = (ulong)planes * out_dhw;
    if (gid >= total) return;

    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_dhw = (ulong)D_in * in_hw;
    ulong x_base = (ulong)x_off + plane * in_dhw;

    float best_val = -INFINITY;
    int best_idx = 0;
    int first = 1;
    for (uint tkd = 0u; tkd < kd; ++tkd) {
        long id = (long)od * (long)sd + (long)tkd * (long)dd - (long)pd;
        if (id < 0L || id >= (long)D_in) continue;
        ulong d_flat = (ulong)id * in_hw;
        for (uint tkh = 0u; tkh < kh; ++tkh) {
            long ih = (long)oh * (long)sh + (long)tkh * (long)dh - (long)ph;
            if (ih < 0L || ih >= (long)H_in) continue;
            ulong dh_flat = d_flat + (ulong)ih * (ulong)W_in;
            for (uint tkw = 0u; tkw < kw; ++tkw) {
                long iw = (long)ow * (long)sw + (long)tkw * (long)dw - (long)pw;
                if (iw >= 0L && iw < (long)W_in) {
                    ulong flat_dhw = dh_flat + (ulong)iw;
                    float v = load_elem(x, x_base + flat_dhw, dtype_code);
                    if (first != 0 || v > best_val || isnan(v) != 0) {
                        best_val = v;
                        best_idx = (int)flat_dhw;
                        first = 0;
                    }
                }
            }
        }
    }
    store_elem(vals_out, gid, dtype_code, best_val);
    idxs_out[gid] = best_idx;
}
"#
);

/// Shared race-free CAS `atomic_add_f32` backward kernel for `max_pool1d/3d` and `adaptive_max_pool1d/3d`.
const MAX_POOL_ND_BWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_pool_nd_bwd_f32(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global float* grad_in_f32,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint total_out,
    const uint out_plane_size,
    const uint in_plane_size,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_out) return;
    ulong plane = gid / (ulong)out_plane_size;
    long spatial = load_index(indices, (ulong)idx_off + gid, 0);
    if (spatial < 0L || spatial >= (long)in_plane_size) {
        atomic_max(err_flag, 1u);
        return;
    }
    float g = load_elem(grad_out, (ulong)go_off + gid, dtype_code);
    ulong dst = plane * (ulong)in_plane_size + (ulong)spatial;
    atomic_add_f32(&grad_in_f32[dst], g);
}
"#
);

const AVG_POOL1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool1d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const uint k_size,
    const uint stride,
    const uint padding,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong plane = gid / (ulong)L_out;

    long l0_raw = (long)ol * (long)stride - (long)padding;
    long l1_raw = l0_raw + (long)k_size;
    long pad_end = (long)L_in + (long)padding;
    if (l1_raw > pad_end) l1_raw = pad_end;
    long pool_size = l1_raw - l0_raw;
    long l0 = (l0_raw > 0L) ? l0_raw : 0L;
    long l1 = (l1_raw < (long)L_in) ? l1_raw : (long)L_in;

    float res = 0.0f;
    if (l0 < l1) {
        ulong x_base = (ulong)x_off + plane * (ulong)L_in;
        float sum = 0.0f;
        for (long il = l0; il < l1; ++il) {
            sum += load_elem(x, x_base + (ulong)il, dtype_code);
        }
        long denom = (count_include_pad != 0u) ? pool_size : (l1 - l0);
        res = sum / (float)denom;
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

const AVG_POOL1D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool1d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const uint k_size,
    const uint stride,
    const uint padding,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_in;
    if (gid >= total) return;
    ulong il = gid % (ulong)L_in;
    ulong plane = gid / (ulong)L_in;

    ulong ip = il + (ulong)padding;
    ulong ol_s = (ip < (ulong)k_size) ? 0UL : ((ip - (ulong)k_size) / (ulong)stride + 1UL);
    ulong ol_e = ip / (ulong)stride + 1UL;
    if (ol_e > (ulong)L_out) ol_e = (ulong)L_out;

    ulong go_base = (ulong)go_off + plane * (ulong)L_out;
    long pad_end = (long)L_in + (long)padding;
    float acc = 0.0f;
    for (ulong ol = ol_s; ol < ol_e; ++ol) {
        long l0_raw = (long)ol * (long)stride - (long)padding;
        long l1_raw = l0_raw + (long)k_size;
        if (l1_raw > pad_end) l1_raw = pad_end;
        long pool_size = l1_raw - l0_raw;
        long l0 = (l0_raw > 0L) ? l0_raw : 0L;
        long l1 = (l1_raw < (long)L_in) ? l1_raw : (long)L_in;
        if (l0 < l1) {
            long denom = (count_include_pad != 0u) ? pool_size : (l1 - l0);
            acc += load_elem(grad_out, go_base + ol, dtype_code) / (float)denom;
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

const AVG_POOL3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool3d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const uint kd, const uint kh, const uint kw,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong out_dhw = (ulong)D_out * out_hw;
    ulong total = (ulong)planes * out_dhw;
    if (gid >= total) return;

    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    long d0_raw = (long)od * (long)sd - (long)pd;
    long d1_raw = d0_raw + (long)kd;
    if (d1_raw > (long)D_in + (long)pd) d1_raw = (long)D_in + (long)pd;
    long h0_raw = (long)oh * (long)sh - (long)ph;
    long h1_raw = h0_raw + (long)kh;
    if (h1_raw > (long)H_in + (long)ph) h1_raw = (long)H_in + (long)ph;
    long w0_raw = (long)ow * (long)sw - (long)pw;
    long w1_raw = w0_raw + (long)kw;
    if (w1_raw > (long)W_in + (long)pw) w1_raw = (long)W_in + (long)pw;

    long pool_size = (d1_raw - d0_raw) * (h1_raw - h0_raw) * (w1_raw - w0_raw);
    long d0 = (d0_raw > 0L) ? d0_raw : 0L;
    long d1 = (d1_raw < (long)D_in) ? d1_raw : (long)D_in;
    long h0 = (h0_raw > 0L) ? h0_raw : 0L;
    long h1 = (h1_raw < (long)H_in) ? h1_raw : (long)H_in;
    long w0 = (w0_raw > 0L) ? w0_raw : 0L;
    long w1 = (w1_raw < (long)W_in) ? w1_raw : (long)W_in;

    float res = 0.0f;
    if (d0 < d1 && h0 < h1 && w0 < w1) {
        ulong in_hw = (ulong)H_in * (ulong)W_in;
        ulong x_base = (ulong)x_off + plane * (ulong)D_in * in_hw;
        float sum = 0.0f;
        for (long id = d0; id < d1; ++id) {
            ulong d_off = x_base + (ulong)id * in_hw;
            for (long ih = h0; ih < h1; ++ih) {
                ulong h_off = d_off + (ulong)ih * (ulong)W_in;
                for (long iw = w0; iw < w1; ++iw) {
                    sum += load_elem(x, h_off + (ulong)iw, dtype_code);
                }
            }
        }
        long denom = (count_include_pad != 0u) ? pool_size : ((d1 - d0) * (h1 - h0) * (w1 - w0));
        res = sum / (float)denom;
    }
    store_elem(out, gid, dtype_code, res);
}
"#
);

const AVG_POOL3D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void avg_pool3d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const uint kd, const uint kh, const uint kw,
    const uint sd, const uint sh, const uint sw,
    const uint pd, const uint ph, const uint pw,
    const uint count_include_pad,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong in_dhw = (ulong)D_in * in_hw;
    ulong total = (ulong)planes * in_dhw;
    if (gid >= total) return;

    ulong iw = gid % (ulong)W_in;
    ulong tmp = gid / (ulong)W_in;
    ulong ih = tmp % (ulong)H_in;
    tmp /= (ulong)H_in;
    ulong id = tmp % (ulong)D_in;
    ulong plane = tmp / (ulong)D_in;

    ulong ipd = id + (ulong)pd;
    ulong od_s = (ipd < (ulong)kd) ? 0UL : ((ipd - (ulong)kd) / (ulong)sd + 1UL);
    ulong od_e = ipd / (ulong)sd + 1UL;
    if (od_e > (ulong)D_out) od_e = (ulong)D_out;

    ulong iph = ih + (ulong)ph;
    ulong oh_s = (iph < (ulong)kh) ? 0UL : ((iph - (ulong)kh) / (ulong)sh + 1UL);
    ulong oh_e = iph / (ulong)sh + 1UL;
    if (oh_e > (ulong)H_out) oh_e = (ulong)H_out;

    ulong ipw = iw + (ulong)pw;
    ulong ow_s = (ipw < (ulong)kw) ? 0UL : ((ipw - (ulong)kw) / (ulong)sw + 1UL);
    ulong ow_e = ipw / (ulong)sw + 1UL;
    if (ow_e > (ulong)W_out) ow_e = (ulong)W_out;

    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong go_base = (ulong)go_off + plane * (ulong)D_out * out_hw;

    float acc = 0.0f;
    for (ulong od = od_s; od < od_e; ++od) {
        long d0_raw = (long)od * (long)sd - (long)pd;
        long d1_raw = d0_raw + (long)kd;
        if (d1_raw > (long)D_in + (long)pd) d1_raw = (long)D_in + (long)pd;
        long d0 = (d0_raw > 0L) ? d0_raw : 0L;
        long d1 = (d1_raw < (long)D_in) ? d1_raw : (long)D_in;
        long pool_d = d1_raw - d0_raw;
        long valid_d = d1 - d0;
        if (valid_d <= 0L) continue;
        ulong go_d = go_base + od * out_hw;
        for (ulong oh = oh_s; oh < oh_e; ++oh) {
            long h0_raw = (long)oh * (long)sh - (long)ph;
            long h1_raw = h0_raw + (long)kh;
            if (h1_raw > (long)H_in + (long)ph) h1_raw = (long)H_in + (long)ph;
            long h0 = (h0_raw > 0L) ? h0_raw : 0L;
            long h1 = (h1_raw < (long)H_in) ? h1_raw : (long)H_in;
            long pool_h = h1_raw - h0_raw;
            long valid_h = h1 - h0;
            if (valid_h <= 0L) continue;
            ulong go_dh = go_d + oh * (ulong)W_out;
            for (ulong ow = ow_s; ow < ow_e; ++ow) {
                long w0_raw = (long)ow * (long)sw - (long)pw;
                long w1_raw = w0_raw + (long)kw;
                if (w1_raw > (long)W_in + (long)pw) w1_raw = (long)W_in + (long)pw;
                long w0 = (w0_raw > 0L) ? w0_raw : 0L;
                long w1 = (w1_raw < (long)W_in) ? w1_raw : (long)W_in;
                long pool_w = w1_raw - w0_raw;
                long valid_w = w1 - w0;
                if (valid_w <= 0L) continue;
                long denom = (count_include_pad != 0u)
                    ? (pool_d * pool_h * pool_w)
                    : (valid_d * valid_h * valid_w);
                acc += load_elem(grad_out, go_dh + ow, dtype_code) / (float)denom;
            }
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

// ---------------------------- Adaptive Pooling 1D & 3D ----------------------------

const ADAPTIVE_AVG_POOL1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_avg_pool1d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong plane = gid / (ulong)L_out;

    ulong il0 = (ol * (ulong)L_in) / (ulong)L_out;
    ulong il1 = ((ol + 1UL) * (ulong)L_in + (ulong)L_out - 1UL) / (ulong)L_out;
    ulong x_base = (ulong)x_off + plane * (ulong)L_in;
    float sum = 0.0f;
    for (ulong il = il0; il < il1; ++il) {
        sum += load_elem(x, x_base + il, dtype_code);
    }
    ulong count = il1 - il0;
    float res = (count > 0UL) ? (sum / (float)count) : 0.0f;
    store_elem(out, gid, dtype_code, res);
}
"#
);

const ADAPTIVE_AVG_POOL1D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_avg_pool1d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_in;
    if (gid >= total) return;
    ulong il = gid % (ulong)L_in;
    ulong plane = gid / (ulong)L_in;

    ulong ol_s = (il * (ulong)L_out) / (ulong)L_in;
    ulong ol_e = ((il + 1UL) * (ulong)L_out - 1UL) / (ulong)L_in;
    if (ol_e >= (ulong)L_out) ol_e = (ulong)L_out - 1UL;

    ulong go_base = (ulong)go_off + plane * (ulong)L_out;
    float acc = 0.0f;
    for (ulong ol = ol_s; ol <= ol_e; ++ol) {
        ulong il0 = (ol * (ulong)L_in) / (ulong)L_out;
        ulong il1 = ((ol + 1UL) * (ulong)L_in + (ulong)L_out - 1UL) / (ulong)L_out;
        ulong kl = il1 - il0;
        if (kl > 0UL) {
            acc += load_elem(grad_out, go_base + ol, dtype_code) / (float)kl;
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

const ADAPTIVE_MAX_POOL1D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_max_pool1d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint L_in,
    const uint L_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)planes * (ulong)L_out;
    if (gid >= total) return;
    ulong ol = gid % (ulong)L_out;
    ulong plane = gid / (ulong)L_out;

    ulong il0 = (ol * (ulong)L_in) / (ulong)L_out;
    ulong il1 = ((ol + 1UL) * (ulong)L_in + (ulong)L_out - 1UL) / (ulong)L_out;
    ulong x_base = (ulong)x_off + plane * (ulong)L_in;
    float best_val = -INFINITY;
    int best_idx = (int)il0;
    int first = 1;
    for (ulong il = il0; il < il1; ++il) {
        float v = load_elem(x, x_base + il, dtype_code);
        if (first != 0 || v > best_val || isnan(v) != 0) {
            best_val = v;
            best_idx = (int)il;
            first = 0;
        }
    }
    store_elem(vals_out, gid, dtype_code, best_val);
    idxs_out[gid] = best_idx;
}
"#
);

const ADAPTIVE_AVG_POOL3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_avg_pool3d_fwd_float(
    const __global uchar* x,
    __global uchar* out,
    const uint x_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)planes * (ulong)D_out * out_hw;
    if (gid >= total) return;

    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong id0 = (od * (ulong)D_in) / (ulong)D_out;
    ulong id1 = ((od + 1UL) * (ulong)D_in + (ulong)D_out - 1UL) / (ulong)D_out;
    ulong ih0 = (oh * (ulong)H_in) / (ulong)H_out;
    ulong ih1 = ((oh + 1UL) * (ulong)H_in + (ulong)H_out - 1UL) / (ulong)H_out;
    ulong iw0 = (ow * (ulong)W_in) / (ulong)W_out;
    ulong iw1 = ((ow + 1UL) * (ulong)W_in + (ulong)W_out - 1UL) / (ulong)W_out;

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong x_base = (ulong)x_off + plane * (ulong)D_in * in_hw;
    float sum = 0.0f;
    for (ulong id = id0; id < id1; ++id) {
        ulong d_off = x_base + id * in_hw;
        for (ulong ih = ih0; ih < ih1; ++ih) {
            ulong h_off = d_off + ih * (ulong)W_in;
            for (ulong iw = iw0; iw < iw1; ++iw) {
                sum += load_elem(x, h_off + iw, dtype_code);
            }
        }
    }
    ulong count = (id1 - id0) * (ih1 - ih0) * (iw1 - iw0);
    float res = (count > 0UL) ? (sum / (float)count) : 0.0f;
    store_elem(out, gid, dtype_code, res);
}
"#
);

const ADAPTIVE_AVG_POOL3D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_avg_pool3d_bwd_float(
    const __global uchar* grad_out,
    __global uchar* grad_in,
    const uint go_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong total = (ulong)planes * (ulong)D_in * in_hw;
    if (gid >= total) return;

    ulong iw = gid % (ulong)W_in;
    ulong tmp = gid / (ulong)W_in;
    ulong ih = tmp % (ulong)H_in;
    tmp /= (ulong)H_in;
    ulong id = tmp % (ulong)D_in;
    ulong plane = tmp / (ulong)D_in;

    ulong od_s = (id * (ulong)D_out) / (ulong)D_in;
    ulong od_e = ((id + 1UL) * (ulong)D_out - 1UL) / (ulong)D_in;
    if (od_e >= (ulong)D_out) od_e = (ulong)D_out - 1UL;

    ulong oh_s = (ih * (ulong)H_out) / (ulong)H_in;
    ulong oh_e = ((ih + 1UL) * (ulong)H_out - 1UL) / (ulong)H_in;
    if (oh_e >= (ulong)H_out) oh_e = (ulong)H_out - 1UL;

    ulong ow_s = (iw * (ulong)W_out) / (ulong)W_in;
    ulong ow_e = ((iw + 1UL) * (ulong)W_out - 1UL) / (ulong)W_in;
    if (ow_e >= (ulong)W_out) ow_e = (ulong)W_out - 1UL;

    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong go_base = (ulong)go_off + plane * (ulong)D_out * out_hw;
    float acc = 0.0f;
    for (ulong od = od_s; od <= od_e; ++od) {
        ulong id0 = (od * (ulong)D_in) / (ulong)D_out;
        ulong id1 = ((od + 1UL) * (ulong)D_in + (ulong)D_out - 1UL) / (ulong)D_out;
        ulong kd = id1 - id0;
        ulong go_d = go_base + od * out_hw;
        for (ulong oh = oh_s; oh <= oh_e; ++oh) {
            ulong ih0 = (oh * (ulong)H_in) / (ulong)H_out;
            ulong ih1 = ((oh + 1UL) * (ulong)H_in + (ulong)H_out - 1UL) / (ulong)H_out;
            ulong kh = ih1 - ih0;
            ulong go_dh = go_d + oh * (ulong)W_out;
            for (ulong ow = ow_s; ow <= ow_e; ++ow) {
                ulong iw0 = (ow * (ulong)W_in) / (ulong)W_out;
                ulong iw1 = ((ow + 1UL) * (ulong)W_in + (ulong)W_out - 1UL) / (ulong)W_out;
                ulong kw = iw1 - iw0;
                ulong denom = kd * kh * kw;
                if (denom > 0UL) {
                    acc += load_elem(grad_out, go_dh + ow, dtype_code) / (float)denom;
                }
            }
        }
    }
    store_elem(grad_in, gid, dtype_code, acc);
}
"#
);

const ADAPTIVE_MAX_POOL3D_FWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void adaptive_max_pool3d_fwd_float(
    const __global uchar* x,
    __global uchar* vals_out,
    __global int* idxs_out,
    const uint x_off,
    const uint planes,
    const uint D_in, const uint H_in, const uint W_in,
    const uint D_out, const uint H_out, const uint W_out,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    ulong out_hw = (ulong)H_out * (ulong)W_out;
    ulong total = (ulong)planes * (ulong)D_out * out_hw;
    if (gid >= total) return;

    ulong ow = gid % (ulong)W_out;
    ulong tmp = gid / (ulong)W_out;
    ulong oh = tmp % (ulong)H_out;
    tmp /= (ulong)H_out;
    ulong od = tmp % (ulong)D_out;
    ulong plane = tmp / (ulong)D_out;

    ulong id0 = (od * (ulong)D_in) / (ulong)D_out;
    ulong id1 = ((od + 1UL) * (ulong)D_in + (ulong)D_out - 1UL) / (ulong)D_out;
    ulong ih0 = (oh * (ulong)H_in) / (ulong)H_out;
    ulong ih1 = ((oh + 1UL) * (ulong)H_in + (ulong)H_out - 1UL) / (ulong)H_out;
    ulong iw0 = (ow * (ulong)W_in) / (ulong)W_out;
    ulong iw1 = ((ow + 1UL) * (ulong)W_in + (ulong)W_out - 1UL) / (ulong)W_out;

    ulong in_hw = (ulong)H_in * (ulong)W_in;
    ulong x_base = (ulong)x_off + plane * (ulong)D_in * in_hw;
    float best_val = -INFINITY;
    int best_idx = (int)(id0 * in_hw + ih0 * (ulong)W_in + iw0);
    int first = 1;
    for (ulong id = id0; id < id1; ++id) {
        ulong d_flat = id * in_hw;
        for (ulong ih = ih0; ih < ih1; ++ih) {
            ulong dh_flat = d_flat + ih * (ulong)W_in;
            for (ulong iw = iw0; iw < iw1; ++iw) {
                ulong flat_dhw = dh_flat + iw;
                float v = load_elem(x, x_base + flat_dhw, dtype_code);
                if (first != 0 || v > best_val || isnan(v) != 0) {
                    best_val = v;
                    best_idx = (int)flat_dhw;
                    first = 0;
                }
            }
        }
    }
    store_elem(vals_out, gid, dtype_code, best_val);
    idxs_out[gid] = best_idx;
}
"#
);

// ---------------------------- MaxUnpool2d ----------------------------

/// Scatters `x[plane, i]` into zeroed `out_f32[plane, indices[plane, i]]` via atomic 32-bit
/// exchange (100% tear-free for F32/F16/BF16 when paired with `cast_f32_to_dtype`), validating
/// every index against `[0, out_plane_size)` into a 4-byte `err_flag` via `atomic_max`.
const MAX_UNPOOL2D_FWD_F32_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_unpool2d_fwd_f32(
    const __global uchar* x,
    const __global uchar* indices,
    __global float* out_f32,
    volatile __global uint* err_flag,
    const uint x_off,
    const uint idx_off,
    const uint total_in,
    const uint in_plane_size,
    const uint out_plane_size,
    const int is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_in) return;
    ulong plane = gid / (ulong)in_plane_size;
    long dst_spatial = load_index(indices, (ulong)idx_off + gid, is_i64);
    if (dst_spatial < 0L || dst_spatial >= (long)out_plane_size) {
        atomic_max(err_flag, 1u);
        return;
    }
    float v = load_elem(x, (ulong)x_off + gid, dtype_code);
    ulong dst = plane * (ulong)out_plane_size + (ulong)dst_spatial;
    volatile __global uint* uaddr = (volatile __global uint*)(&out_f32[dst]);
    atomic_xchg(uaddr, as_uint(v));
}
"#
);

const MAX_UNPOOL2D_BWD_SRC: &str = concat!(
    dtype_conv_header_str!(),
    r#"
__kernel void max_unpool2d_bwd_float(
    const __global uchar* grad_out,
    const __global uchar* indices,
    __global uchar* grad_in,
    volatile __global uint* err_flag,
    const uint go_off,
    const uint idx_off,
    const uint total_in,
    const uint in_plane_size,
    const uint out_plane_size,
    const int is_i64,
    const int dtype_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_in) return;
    ulong plane = gid / (ulong)in_plane_size;
    long src_spatial = load_index(indices, (ulong)idx_off + gid, is_i64);
    if (src_spatial < 0L || src_spatial >= (long)out_plane_size) {
        atomic_max(err_flag, 1u);
        return;
    }
    ulong src = (ulong)go_off + plane * (ulong)out_plane_size + (ulong)src_spatial;
    float g = load_elem(grad_out, src, dtype_code);
    store_elem(grad_in, gid, dtype_code, g);
}
"#
);

// ============================================================================
// Safe IgpuContext Host Launchers (Zero `unsafe`)
// ============================================================================

#[inline]
fn grid_sample_mode_code(mode: GridSampleMode) -> i32 {
    match mode {
        GridSampleMode::Bilinear => 0,
        GridSampleMode::Nearest => 1,
        GridSampleMode::Bicubic => 2,
    }
}

#[inline]
fn grid_sample_pad_code(pad: GridSamplePaddingMode) -> i32 {
    match pad {
        GridSamplePaddingMode::Zeros => 0,
        GridSamplePaddingMode::Border => 1,
        GridSamplePaddingMode::Reflection => 2,
    }
}

impl IgpuContext {
    // -------------------- Affine Grid --------------------

    pub fn run_affine_grid(
        &self,
        theta: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(theta.dtype)?;
        let out_shape = validate_affine_grid(&theta, size)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (th_mem, th_off, _tht) = self.ensure_contiguous_igpu(theta)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            out_numel,
            theta.dtype.byte_size(),
            "affine_grid out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let ac_u32 = u32::from(align_corners);

        if size.len() == 4 {
            let n_u32 = to_u32(size[0], "affine_grid N")?;
            let h_u32 = to_u32(size[2], "affine_grid H")?;
            let w_u32 = to_u32(size[3], "affine_grid W")?;
            let spatial_total = size[0] * size[2] * size[3];
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_4d_fwd_float",
                AFFINE_GRID_4D_FWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, th_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, th_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, h_u32)?;
                    ctx.set_arg_u32(k, 5, w_u32)?;
                    ctx.set_arg_u32(k, 6, ac_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        } else {
            let n_u32 = to_u32(size[0], "affine_grid N")?;
            let d_u32 = to_u32(size[2], "affine_grid D")?;
            let h_u32 = to_u32(size[3], "affine_grid H")?;
            let w_u32 = to_u32(size[4], "affine_grid W")?;
            let spatial_total = size[0] * size[2] * size[3] * size[4];
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_5d_fwd_float",
                AFFINE_GRID_5D_FWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, th_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, th_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, d_u32)?;
                    ctx.set_arg_u32(k, 5, h_u32)?;
                    ctx.set_arg_u32(k, 6, w_u32)?;
                    ctx.set_arg_u32(k, 7, ac_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        }
    }

    pub fn run_affine_grid_backward(
        &self,
        grad_grid: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_grid.dtype)?;
        let out_shape = validate_affine_grid_backward(&grad_grid, size)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 || grad_grid.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(
                out_numel,
                grad_grid.dtype.byte_size(),
                "affine_grid_backward out",
            )?;
            return Ok((out_shape, self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let (gg_mem, gg_off, _ggt) = self.ensure_contiguous_igpu(grad_grid)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            out_numel,
            grad_grid.dtype.byte_size(),
            "affine_grid_backward out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let ac_u32 = u32::from(align_corners);

        if size.len() == 4 {
            let n_u32 = to_u32(size[0], "affine_grid_bwd N")?;
            let h_u32 = to_u32(size[2], "affine_grid_bwd H")?;
            let w_u32 = to_u32(size[3], "affine_grid_bwd W")?;
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_4d_bwd_float",
                AFFINE_GRID_4D_BWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, gg_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, gg_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, h_u32)?;
                    ctx.set_arg_u32(k, 5, w_u32)?;
                    ctx.set_arg_u32(k, 6, ac_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        } else {
            let n_u32 = to_u32(size[0], "affine_grid_bwd N")?;
            let d_u32 = to_u32(size[2], "affine_grid_bwd D")?;
            let h_u32 = to_u32(size[3], "affine_grid_bwd H")?;
            let w_u32 = to_u32(size[4], "affine_grid_bwd W")?;
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_5d_bwd_float",
                AFFINE_GRID_5D_BWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, gg_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, gg_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, d_u32)?;
                    ctx.set_arg_u32(k, 5, h_u32)?;
                    ctx.set_arg_u32(k, 6, w_u32)?;
                    ctx.set_arg_u32(k, 7, ac_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        }
    }

    // -------------------- Grid Sample --------------------

    pub fn run_grid_sample(
        &self,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: GridSampleMode,
        padding_mode: GridSamplePaddingMode,
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        let out_shape = validate_grid_sample(&input, &grid, mode, padding_mode, align_corners)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (inp_mem, inp_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (grd_mem, grd_off, _gt) = self.ensure_contiguous_igpu(grid)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            out_numel,
            input.dtype.byte_size(),
            "grid_sample out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let mode_code = grid_sample_mode_code(mode);
        let pad_code = grid_sample_pad_code(padding_mode);
        let ac_u32 = u32::from(align_corners);
        let in_d = input.shape.dims();
        let g_d = grid.shape.dims();

        if input.shape.rank() == 4 {
            let n_u32 = to_u32(in_d[0], "grid_sample N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample C")?;
            let hi_u32 = to_u32(in_d[2], "grid_sample H_in")?;
            let wi_u32 = to_u32(in_d[3], "grid_sample W_in")?;
            let ho_u32 = to_u32(g_d[1], "grid_sample H_out")?;
            let wo_u32 = to_u32(g_d[2], "grid_sample W_out")?;
            let (cu, hit) = self.launch_cached_kernel(
                "grid_sample_4d_fwd_float",
                GRID_SAMPLE_4D_FWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inp_mem)?;
                    ctx.set_arg_mem(k, 1, grd_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, inp_off)?;
                    ctx.set_arg_u32(k, 4, grd_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, c_u32)?;
                    ctx.set_arg_u32(k, 7, hi_u32)?;
                    ctx.set_arg_u32(k, 8, wi_u32)?;
                    ctx.set_arg_u32(k, 9, ho_u32)?;
                    ctx.set_arg_u32(k, 10, wo_u32)?;
                    ctx.set_arg_i32(k, 11, mode_code)?;
                    ctx.set_arg_i32(k, 12, pad_code)?;
                    ctx.set_arg_u32(k, 13, ac_u32)?;
                    ctx.set_arg_i32(k, 14, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        } else {
            let n_u32 = to_u32(in_d[0], "grid_sample5d N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample5d C")?;
            let di_u32 = to_u32(in_d[2], "grid_sample5d D_in")?;
            let hi_u32 = to_u32(in_d[3], "grid_sample5d H_in")?;
            let wi_u32 = to_u32(in_d[4], "grid_sample5d W_in")?;
            let do_u32 = to_u32(g_d[1], "grid_sample5d D_out")?;
            let ho_u32 = to_u32(g_d[2], "grid_sample5d H_out")?;
            let wo_u32 = to_u32(g_d[3], "grid_sample5d W_out")?;
            let (cu, hit) = self.launch_cached_kernel(
                "grid_sample_5d_fwd_float",
                GRID_SAMPLE_5D_FWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inp_mem)?;
                    ctx.set_arg_mem(k, 1, grd_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, inp_off)?;
                    ctx.set_arg_u32(k, 4, grd_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, c_u32)?;
                    ctx.set_arg_u32(k, 7, di_u32)?;
                    ctx.set_arg_u32(k, 8, hi_u32)?;
                    ctx.set_arg_u32(k, 9, wi_u32)?;
                    ctx.set_arg_u32(k, 10, do_u32)?;
                    ctx.set_arg_u32(k, 11, ho_u32)?;
                    ctx.set_arg_u32(k, 12, wo_u32)?;
                    ctx.set_arg_i32(k, 13, mode_code)?;
                    ctx.set_arg_i32(k, 14, pad_code)?;
                    ctx.set_arg_u32(k, 15, ac_u32)?;
                    ctx.set_arg_i32(k, 16, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_grid_sample_backward(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: GridSampleMode,
        padding_mode: GridSamplePaddingMode,
        align_corners: bool,
        need_grad_input: bool,
        need_grad_grid: bool,
    ) -> FireResult<(Option<IgpuBuffer>, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        let _out_shape = validate_grid_sample_backward(
            &grad_out,
            &input,
            &grid,
            mode,
            padding_mode,
            align_corners,
        )?;
        if !need_grad_input && !need_grad_grid {
            return Ok((None, None, 0, true));
        }

        let elem_size = input.dtype.byte_size();
        let in_numel = input.shape.checked_numel()?;
        let grid_numel = grid.shape.checked_numel()?;
        if in_numel == 0 || grid_numel == 0 {
            let gi = if need_grad_input {
                Some(self.pool.alloc_zeroed(checked_bytes(
                    in_numel,
                    elem_size,
                    "grid_sample_bwd gi",
                )?)?)
            } else {
                None
            };
            let gg = if need_grad_grid {
                Some(self.pool.alloc_zeroed(checked_bytes(
                    grid_numel,
                    elem_size,
                    "grid_sample_bwd gg",
                )?)?)
            } else {
                None
            };
            return Ok((gi, gg, 0, true));
        }

        if mode == GridSampleMode::Nearest && !need_grad_input {
            let gg = self.pool.alloc_zeroed(checked_bytes(
                grid_numel,
                elem_size,
                "grid_sample_bwd gg",
            )?)?;
            return Ok((None, Some(gg), 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (inp_mem, inp_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (grd_mem, grd_off, _gt) = self.ensure_contiguous_igpu(grid)?;

        let grad_in_f32 = if need_grad_input {
            Some(self.pool.alloc_zeroed(checked_bytes(
                in_numel,
                4,
                "grid_sample_bwd grad_in_f32",
            )?)?)
        } else {
            None
        };
        let gi_mem = match grad_in_f32.as_ref() {
            Some(b) => require_raw_mem(b)?,
            None => go_mem,
        };

        let grad_grid_buf = if need_grad_grid {
            Some(self.pool.alloc_uninit(checked_bytes(
                grid_numel,
                elem_size,
                "grid_sample_bwd grad_grid",
            )?)?)
        } else {
            None
        };
        let gg_mem = match grad_grid_buf.as_ref() {
            Some(b) => require_raw_mem(b)?,
            None => go_mem,
        };

        let mode_code = grid_sample_mode_code(mode);
        let pad_code = grid_sample_pad_code(padding_mode);
        let ac_u32 = u32::from(align_corners);
        let need_gi_u32 = u32::from(need_grad_input);
        let need_gg_u32 = u32::from(need_grad_grid);
        let in_d = input.shape.dims();
        let g_d = grid.shape.dims();

        let (mut cu, mut hit) = if input.shape.rank() == 4 {
            let n_u32 = to_u32(in_d[0], "grid_sample_bwd N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample_bwd C")?;
            let hi_u32 = to_u32(in_d[2], "grid_sample_bwd H_in")?;
            let wi_u32 = to_u32(in_d[3], "grid_sample_bwd W_in")?;
            let ho_u32 = to_u32(g_d[1], "grid_sample_bwd H_out")?;
            let wo_u32 = to_u32(g_d[2], "grid_sample_bwd W_out")?;
            let spatial_total = in_d[0] * g_d[1] * g_d[2];
            self.launch_cached_kernel(
                "grid_sample_4d_bwd_f32",
                GRID_SAMPLE_4D_BWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, inp_mem)?;
                    ctx.set_arg_mem(k, 2, grd_mem)?;
                    ctx.set_arg_mem(k, 3, gi_mem)?;
                    ctx.set_arg_mem(k, 4, gg_mem)?;
                    ctx.set_arg_u32(k, 5, go_off)?;
                    ctx.set_arg_u32(k, 6, inp_off)?;
                    ctx.set_arg_u32(k, 7, grd_off)?;
                    ctx.set_arg_u32(k, 8, n_u32)?;
                    ctx.set_arg_u32(k, 9, c_u32)?;
                    ctx.set_arg_u32(k, 10, hi_u32)?;
                    ctx.set_arg_u32(k, 11, wi_u32)?;
                    ctx.set_arg_u32(k, 12, ho_u32)?;
                    ctx.set_arg_u32(k, 13, wo_u32)?;
                    ctx.set_arg_i32(k, 14, mode_code)?;
                    ctx.set_arg_i32(k, 15, pad_code)?;
                    ctx.set_arg_u32(k, 16, ac_u32)?;
                    ctx.set_arg_u32(k, 17, need_gi_u32)?;
                    ctx.set_arg_u32(k, 18, need_gg_u32)?;
                    ctx.set_arg_i32(k, 19, dtype_code)
                },
            )?
        } else {
            let n_u32 = to_u32(in_d[0], "grid_sample5d_bwd N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample5d_bwd C")?;
            let di_u32 = to_u32(in_d[2], "grid_sample5d_bwd D_in")?;
            let hi_u32 = to_u32(in_d[3], "grid_sample5d_bwd H_in")?;
            let wi_u32 = to_u32(in_d[4], "grid_sample5d_bwd W_in")?;
            let do_u32 = to_u32(g_d[1], "grid_sample5d_bwd D_out")?;
            let ho_u32 = to_u32(g_d[2], "grid_sample5d_bwd H_out")?;
            let wo_u32 = to_u32(g_d[3], "grid_sample5d_bwd W_out")?;
            let spatial_total = in_d[0] * g_d[1] * g_d[2] * g_d[3];
            self.launch_cached_kernel(
                "grid_sample_5d_bwd_f32",
                GRID_SAMPLE_5D_BWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, inp_mem)?;
                    ctx.set_arg_mem(k, 2, grd_mem)?;
                    ctx.set_arg_mem(k, 3, gi_mem)?;
                    ctx.set_arg_mem(k, 4, gg_mem)?;
                    ctx.set_arg_u32(k, 5, go_off)?;
                    ctx.set_arg_u32(k, 6, inp_off)?;
                    ctx.set_arg_u32(k, 7, grd_off)?;
                    ctx.set_arg_u32(k, 8, n_u32)?;
                    ctx.set_arg_u32(k, 9, c_u32)?;
                    ctx.set_arg_u32(k, 10, di_u32)?;
                    ctx.set_arg_u32(k, 11, hi_u32)?;
                    ctx.set_arg_u32(k, 12, wi_u32)?;
                    ctx.set_arg_u32(k, 13, do_u32)?;
                    ctx.set_arg_u32(k, 14, ho_u32)?;
                    ctx.set_arg_u32(k, 15, wo_u32)?;
                    ctx.set_arg_i32(k, 16, mode_code)?;
                    ctx.set_arg_i32(k, 17, pad_code)?;
                    ctx.set_arg_u32(k, 18, ac_u32)?;
                    ctx.set_arg_u32(k, 19, need_gi_u32)?;
                    ctx.set_arg_u32(k, 20, need_gg_u32)?;
                    ctx.set_arg_i32(k, 21, dtype_code)
                },
            )?
        };

        let grad_in_out = match grad_in_f32 {
            Some(buf_f32) if input.dtype == DType::F32 => Some(buf_f32),
            Some(buf_f32) => {
                let (casted, cu2, hit2) =
                    self.cast_f32_to_dtype(&buf_f32, in_numel, input.dtype)?;
                cu += cu2;
                hit = hit && hit2;
                Some(casted)
            }
            None => None,
        };

        Ok((grad_in_out, grad_grid_buf, cu, hit))
    }

    // -------------------- Shared MaxPool N-D Backward Helper --------------------

    fn run_max_pool_nd_backward_igpu(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        out_plane_size: usize,
        in_plane_size: usize,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        if total_out == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), op_name)?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }
        if in_plane_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op_name} index out of bounds for empty spatial plane"
            )));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in_f32 = self
            .pool
            .alloc_zeroed(checked_bytes(in_numel, 4, op_name)?)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let total_u32 = to_u32(total_out, op_name)?;
        let out_ps_u32 = to_u32(out_plane_size, op_name)?;
        let in_ps_u32 = to_u32(in_plane_size, op_name)?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool_nd_bwd_f32",
            MAX_POOL_ND_BWD_F32_SRC,
            &[total_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, err_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, out_ps_u32)?;
                ctx.set_arg_u32(k, 8, in_ps_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&err_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op_name} index out of bounds for plane size {in_plane_size}"
            )));
        }
        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    // -------------------- 1D Pooling --------------------

    pub fn run_max_pool1d(
        &self,
        x: TensorView<'_>,
        params: Pool1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool1d(&x, params, false, "max_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };
        if l_in > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "max_pool1d input length {l_in} exceeds i32::MAX"
            )));
        }
        let l_out = out_shape.dims()[out_shape.rank() - 1];

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "max_pool1d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "max_pool1d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "max_pool1d planes")?;
        let li_u32 = to_u32(l_in, "max_pool1d L_in")?;
        let lo_u32 = to_u32(l_out, "max_pool1d L_out")?;
        let k_u32 = to_u32(params.kernel_size, "max_pool1d k")?;
        let s_u32 = to_u32(params.stride, "max_pool1d s")?;
        let p_u32 = to_u32(params.padding, "max_pool1d p")?;
        let d_u32 = to_u32(params.dilation, "max_pool1d d")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool1d_fwd_float",
            MAX_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, li_u32)?;
                ctx.set_arg_u32(k, 6, lo_u32)?;
                ctx.set_arg_u32(k, 7, k_u32)?;
                ctx.set_arg_u32(k, 8, s_u32)?;
                ctx.set_arg_u32(k, 9, p_u32)?;
                ctx.set_arg_u32(k, 10, d_u32)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    pub fn run_max_pool1d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_max_pool1d_backward(&grad_out, &indices, in_shape, op_name)?;
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (l_in, l_out) = if in_shape.rank() == 2 {
            (in_d[1], go_d[1])
        } else {
            (in_d[2], go_d[2])
        };
        self.run_max_pool_nd_backward_igpu(grad_out, indices, in_shape, l_out, l_in, op_name)
    }

    pub fn run_avg_pool1d(
        &self,
        x: TensorView<'_>,
        params: Pool1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool1d(&x, params, true, "avg_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };
        let l_out = out_shape.dims()[out_shape.rank() - 1];

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "avg_pool1d out")?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "avg_pool1d planes")?;
        let li_u32 = to_u32(l_in, "avg_pool1d L_in")?;
        let lo_u32 = to_u32(l_out, "avg_pool1d L_out")?;
        let k_u32 = to_u32(params.kernel_size, "avg_pool1d k")?;
        let s_u32 = to_u32(params.stride, "avg_pool1d s")?;
        let p_u32 = to_u32(params.padding, "avg_pool1d p")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool1d_fwd_float",
            AVG_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_u32(k, 6, k_u32)?;
                ctx.set_arg_u32(k, 7, s_u32)?;
                ctx.set_arg_u32(k, 8, p_u32)?;
                ctx.set_arg_u32(k, 9, cip_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_avg_pool1d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        params: Pool1dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_avg_pool1d_backward(&grad_out, in_shape, params)?;
        let in_numel = in_shape.checked_numel()?;
        if in_numel == 0 || grad_out.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), "avg_pool1d_backward")?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let (planes, l_in) = if in_shape.rank() == 2 {
            (in_d[0], in_d[1])
        } else {
            (in_d[0] * in_d[1], in_d[2])
        };
        let l_out = out_shape.dims()[out_shape.rank() - 1];

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool1d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "avg_pool1d_bwd planes")?;
        let li_u32 = to_u32(l_in, "avg_pool1d_bwd L_in")?;
        let lo_u32 = to_u32(l_out, "avg_pool1d_bwd L_out")?;
        let k_u32 = to_u32(params.kernel_size, "avg_pool1d_bwd k")?;
        let s_u32 = to_u32(params.stride, "avg_pool1d_bwd s")?;
        let p_u32 = to_u32(params.padding, "avg_pool1d_bwd p")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool1d_bwd_float",
            AVG_POOL1D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_u32(k, 6, k_u32)?;
                ctx.set_arg_u32(k, 7, s_u32)?;
                ctx.set_arg_u32(k, 8, p_u32)?;
                ctx.set_arg_u32(k, 9, cip_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_avg_pool1d(
        &self,
        x: TensorView<'_>,
        output_size: usize,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_avg_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_avg_pool1d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool1d planes")?;
        let li_u32 = to_u32(l_in, "adaptive_avg_pool1d L_in")?;
        let lo_u32 = to_u32(output_size, "adaptive_avg_pool1d L_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool1d_fwd_float",
            ADAPTIVE_AVG_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_adaptive_avg_pool1d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_pool1d_backward(&grad_out, in_shape, "adaptive_avg_pool1d_backward")?;
        let in_numel = in_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        if in_numel == 0 || out_numel == 0 {
            let bytes = checked_bytes(
                in_numel,
                grad_out.dtype.byte_size(),
                "adaptive_avg_pool1d_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, l_in, l_out) = if in_shape.rank() == 2 {
            (in_d[0], in_d[1], go_d[1])
        } else {
            (in_d[0] * in_d[1], in_d[2], go_d[2])
        };

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool1d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool1d_bwd planes")?;
        let li_u32 = to_u32(l_in, "adaptive_avg_pool1d_bwd L_in")?;
        let lo_u32 = to_u32(l_out, "adaptive_avg_pool1d_bwd L_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool1d_bwd_float",
            ADAPTIVE_AVG_POOL1D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_max_pool1d(
        &self,
        x: TensorView<'_>,
        output_size: usize,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_max_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };
        if l_in > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "adaptive_max_pool1d input length {l_in} exceeds i32::MAX"
            )));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_max_pool1d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "adaptive_max_pool1d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "adaptive_max_pool1d planes")?;
        let li_u32 = to_u32(l_in, "adaptive_max_pool1d L_in")?;
        let lo_u32 = to_u32(output_size, "adaptive_max_pool1d L_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool1d_fwd_float",
            ADAPTIVE_MAX_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, li_u32)?;
                ctx.set_arg_u32(k, 6, lo_u32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    // -------------------- 3D Pooling --------------------

    pub fn run_max_pool3d(
        &self,
        x: TensorView<'_>,
        params: Pool3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool3d(&x, params, false, "max_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };
        let in_dhw = d_in
            .checked_mul(h_in)
            .and_then(|v| v.checked_mul(w_in))
            .ok_or_else(|| {
                FireError::InvalidArgument("max_pool3d spatial volume overflow".into())
            })?;
        if in_dhw > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
            )));
        }
        let out_d = out_shape.dims();
        let (d_out, h_out, w_out) = (
            out_d[out_shape.rank() - 3],
            out_d[out_shape.rank() - 2],
            out_d[out_shape.rank() - 1],
        );

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "max_pool3d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "max_pool3d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "max_pool3d planes")?;
        let di_u32 = to_u32(d_in, "max_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "max_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "max_pool3d W_in")?;
        let do_u32 = to_u32(d_out, "max_pool3d D_out")?;
        let ho_u32 = to_u32(h_out, "max_pool3d H_out")?;
        let wo_u32 = to_u32(w_out, "max_pool3d W_out")?;
        let kd_u32 = to_u32(params.kernel_size[0], "max_pool3d kd")?;
        let kh_u32 = to_u32(params.kernel_size[1], "max_pool3d kh")?;
        let kw_u32 = to_u32(params.kernel_size[2], "max_pool3d kw")?;
        let sd_u32 = to_u32(params.stride[0], "max_pool3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "max_pool3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "max_pool3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "max_pool3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "max_pool3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "max_pool3d pw")?;
        let dd_u32 = to_u32(params.dilation[0], "max_pool3d dd")?;
        let dh_u32 = to_u32(params.dilation[1], "max_pool3d dh")?;
        let dw_u32 = to_u32(params.dilation[2], "max_pool3d dw")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool3d_fwd_float",
            MAX_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, di_u32)?;
                ctx.set_arg_u32(k, 6, hi_u32)?;
                ctx.set_arg_u32(k, 7, wi_u32)?;
                ctx.set_arg_u32(k, 8, do_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, sd_u32)?;
                ctx.set_arg_u32(k, 15, sh_u32)?;
                ctx.set_arg_u32(k, 16, sw_u32)?;
                ctx.set_arg_u32(k, 17, pd_u32)?;
                ctx.set_arg_u32(k, 18, ph_u32)?;
                ctx.set_arg_u32(k, 19, pw_u32)?;
                ctx.set_arg_u32(k, 20, dd_u32)?;
                ctx.set_arg_u32(k, 21, dh_u32)?;
                ctx.set_arg_u32(k, 22, dw_u32)?;
                ctx.set_arg_i32(k, 23, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    pub fn run_max_pool3d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let _ = float_dtype_code(grad_out.dtype)?;
        validate_max_pool3d_backward(&grad_out, &indices, in_shape, op_name)?;
        let in_numel = in_shape.checked_numel()?;
        if grad_out.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), op_name)?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let mul3 = |a: usize, b: usize, c: usize| -> FireResult<usize> {
            a.checked_mul(b)
                .and_then(|ab| ab.checked_mul(c))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{op_name}: spatial size overflow"))
                })
        };
        let (in_dhw, out_dhw) = if in_shape.rank() == 4 {
            (
                mul3(in_d[1], in_d[2], in_d[3])?,
                mul3(go_d[1], go_d[2], go_d[3])?,
            )
        } else {
            let _planes = in_d[0].checked_mul(in_d[1]).ok_or_else(|| {
                FireError::InvalidArgument(format!("{op_name}: plane count overflow"))
            })?;
            (
                mul3(in_d[2], in_d[3], in_d[4])?,
                mul3(go_d[2], go_d[3], go_d[4])?,
            )
        };
        self.run_max_pool_nd_backward_igpu(grad_out, indices, in_shape, out_dhw, in_dhw, op_name)
    }

    pub fn run_avg_pool3d(
        &self,
        x: TensorView<'_>,
        params: Pool3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool3d(&x, params, true, "avg_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };
        let out_d = out_shape.dims();
        let (d_out, h_out, w_out) = (
            out_d[out_shape.rank() - 3],
            out_d[out_shape.rank() - 2],
            out_d[out_shape.rank() - 1],
        );

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "avg_pool3d out")?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "avg_pool3d planes")?;
        let di_u32 = to_u32(d_in, "avg_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "avg_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "avg_pool3d W_in")?;
        let do_u32 = to_u32(d_out, "avg_pool3d D_out")?;
        let ho_u32 = to_u32(h_out, "avg_pool3d H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool3d W_out")?;
        let kd_u32 = to_u32(params.kernel_size[0], "avg_pool3d kd")?;
        let kh_u32 = to_u32(params.kernel_size[1], "avg_pool3d kh")?;
        let kw_u32 = to_u32(params.kernel_size[2], "avg_pool3d kw")?;
        let sd_u32 = to_u32(params.stride[0], "avg_pool3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "avg_pool3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "avg_pool3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "avg_pool3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "avg_pool3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "avg_pool3d pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool3d_fwd_float",
            AVG_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_u32(k, 10, kd_u32)?;
                ctx.set_arg_u32(k, 11, kh_u32)?;
                ctx.set_arg_u32(k, 12, kw_u32)?;
                ctx.set_arg_u32(k, 13, sd_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, pd_u32)?;
                ctx.set_arg_u32(k, 17, ph_u32)?;
                ctx.set_arg_u32(k, 18, pw_u32)?;
                ctx.set_arg_u32(k, 19, cip_u32)?;
                ctx.set_arg_i32(k, 20, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_avg_pool3d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        params: Pool3dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_avg_pool3d_backward(&grad_out, in_shape, params)?;
        let in_numel = in_shape.checked_numel()?;
        if in_numel == 0 || grad_out.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), "avg_pool3d_backward")?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let (planes, d_in, h_in, w_in) = if in_shape.rank() == 4 {
            (in_d[0], in_d[1], in_d[2], in_d[3])
        } else {
            (in_d[0] * in_d[1], in_d[2], in_d[3], in_d[4])
        };
        let out_d = out_shape.dims();
        let (d_out, h_out, w_out) = (
            out_d[out_shape.rank() - 3],
            out_d[out_shape.rank() - 2],
            out_d[out_shape.rank() - 1],
        );

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool3d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "avg_pool3d_bwd planes")?;
        let di_u32 = to_u32(d_in, "avg_pool3d_bwd D_in")?;
        let hi_u32 = to_u32(h_in, "avg_pool3d_bwd H_in")?;
        let wi_u32 = to_u32(w_in, "avg_pool3d_bwd W_in")?;
        let do_u32 = to_u32(d_out, "avg_pool3d_bwd D_out")?;
        let ho_u32 = to_u32(h_out, "avg_pool3d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool3d_bwd W_out")?;
        let kd_u32 = to_u32(params.kernel_size[0], "avg_pool3d_bwd kd")?;
        let kh_u32 = to_u32(params.kernel_size[1], "avg_pool3d_bwd kh")?;
        let kw_u32 = to_u32(params.kernel_size[2], "avg_pool3d_bwd kw")?;
        let sd_u32 = to_u32(params.stride[0], "avg_pool3d_bwd sd")?;
        let sh_u32 = to_u32(params.stride[1], "avg_pool3d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[2], "avg_pool3d_bwd sw")?;
        let pd_u32 = to_u32(params.padding[0], "avg_pool3d_bwd pd")?;
        let ph_u32 = to_u32(params.padding[1], "avg_pool3d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[2], "avg_pool3d_bwd pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool3d_bwd_float",
            AVG_POOL3D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_u32(k, 10, kd_u32)?;
                ctx.set_arg_u32(k, 11, kh_u32)?;
                ctx.set_arg_u32(k, 12, kw_u32)?;
                ctx.set_arg_u32(k, 13, sd_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, pd_u32)?;
                ctx.set_arg_u32(k, 17, ph_u32)?;
                ctx.set_arg_u32(k, 18, pw_u32)?;
                ctx.set_arg_u32(k, 19, cip_u32)?;
                ctx.set_arg_i32(k, 20, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_avg_pool3d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 3],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_avg_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_avg_pool3d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool3d planes")?;
        let di_u32 = to_u32(d_in, "adaptive_avg_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "adaptive_avg_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "adaptive_avg_pool3d W_in")?;
        let do_u32 = to_u32(output_size[0], "adaptive_avg_pool3d D_out")?;
        let ho_u32 = to_u32(output_size[1], "adaptive_avg_pool3d H_out")?;
        let wo_u32 = to_u32(output_size[2], "adaptive_avg_pool3d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool3d_fwd_float",
            ADAPTIVE_AVG_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_adaptive_avg_pool3d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_pool3d_backward(&grad_out, in_shape, "adaptive_avg_pool3d_backward")?;
        let in_numel = in_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        if in_numel == 0 || out_numel == 0 {
            let bytes = checked_bytes(
                in_numel,
                grad_out.dtype.byte_size(),
                "adaptive_avg_pool3d_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, d_in, h_in, w_in, d_out, h_out, w_out) = if in_shape.rank() == 4 {
            (
                in_d[0], in_d[1], in_d[2], in_d[3], go_d[1], go_d[2], go_d[3],
            )
        } else {
            (
                in_d[0] * in_d[1],
                in_d[2],
                in_d[3],
                in_d[4],
                go_d[2],
                go_d[3],
                go_d[4],
            )
        };

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool3d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool3d_bwd planes")?;
        let di_u32 = to_u32(d_in, "adaptive_avg_pool3d_bwd D_in")?;
        let hi_u32 = to_u32(h_in, "adaptive_avg_pool3d_bwd H_in")?;
        let wi_u32 = to_u32(w_in, "adaptive_avg_pool3d_bwd W_in")?;
        let do_u32 = to_u32(d_out, "adaptive_avg_pool3d_bwd D_out")?;
        let ho_u32 = to_u32(h_out, "adaptive_avg_pool3d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_avg_pool3d_bwd W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool3d_bwd_float",
            ADAPTIVE_AVG_POOL3D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_max_pool3d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 3],
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_max_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };
        let in_dhw = d_in
            .checked_mul(h_in)
            .and_then(|v| v.checked_mul(w_in))
            .ok_or_else(|| {
                FireError::InvalidArgument("adaptive_max_pool3d spatial volume overflow".into())
            })?;
        if in_dhw > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "adaptive_max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
            )));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_max_pool3d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "adaptive_max_pool3d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "adaptive_max_pool3d planes")?;
        let di_u32 = to_u32(d_in, "adaptive_max_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "adaptive_max_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "adaptive_max_pool3d W_in")?;
        let do_u32 = to_u32(output_size[0], "adaptive_max_pool3d D_out")?;
        let ho_u32 = to_u32(output_size[1], "adaptive_max_pool3d H_out")?;
        let wo_u32 = to_u32(output_size[2], "adaptive_max_pool3d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool3d_fwd_float",
            ADAPTIVE_MAX_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, di_u32)?;
                ctx.set_arg_u32(k, 6, hi_u32)?;
                ctx.set_arg_u32(k, 7, wi_u32)?;
                ctx.set_arg_u32(k, 8, do_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    // -------------------- MaxUnpool2d --------------------

    pub fn run_max_unpool2d(
        &self,
        x: TensorView<'_>,
        indices: TensorView<'_>,
        params: MaxUnpool2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_max_unpool2d(&x, &indices, params)?;
        let is_i64 = index_is_i64(indices.dtype, "max_unpool2d")?;
        let total_in = x.shape.checked_numel()?;
        let total_out = out_shape.checked_numel()?;
        if total_in == 0 {
            let bytes = checked_bytes(total_out, x.dtype.byte_size(), "max_unpool2d out")?;
            return Ok((out_shape, self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let dims = x.shape.dims();
        let out_d = out_shape.dims();
        let (in_hw, out_hw) = if x.shape.rank() == 3 {
            (dims[1] * dims[2], out_d[1] * out_d[2])
        } else {
            (dims[2] * dims[3], out_d[2] * out_d[3])
        };
        if out_hw == 0 {
            return Err(FireError::OutOfBounds(
                "max_unpool2d index out of bounds for empty output spatial plane".into(),
            ));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let out_f32 =
            self.pool
                .alloc_zeroed(checked_bytes(total_out, 4, "max_unpool2d out_f32")?)?;
        let out_mem = require_raw_mem(&out_f32)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let total_u32 = to_u32(total_in, "max_unpool2d total_in")?;
        let in_ps_u32 = to_u32(in_hw, "max_unpool2d in_plane")?;
        let out_ps_u32 = to_u32(out_hw, "max_unpool2d out_plane")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_unpool2d_fwd_f32",
            MAX_UNPOOL2D_FWD_F32_SRC,
            &[total_in],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, err_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, in_ps_u32)?;
                ctx.set_arg_u32(k, 8, out_ps_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&err_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "max_unpool2d index out of bounds for H_out*W_out={out_hw}"
            )));
        }
        if x.dtype == DType::F32 {
            return Ok((out_shape, out_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&out_f32, total_out, x.dtype)?;
        Ok((out_shape, casted, cu + cu2, hit && hit2))
    }

    pub fn run_max_unpool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        params: MaxUnpool2dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_max_unpool2d_backward(&grad_out, &indices, in_shape, params)?;
        let is_i64 = index_is_i64(indices.dtype, "max_unpool2d_backward")?;
        let total_in = in_shape.checked_numel()?;
        if total_in == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let in_d = in_shape.dims();
        let out_d = out_shape.dims();
        let (in_hw, out_hw) = if in_shape.rank() == 3 {
            (in_d[1] * in_d[2], out_d[1] * out_d[2])
        } else {
            (in_d[2] * in_d[3], out_d[2] * out_d[3])
        };
        if out_hw == 0 {
            return Err(FireError::OutOfBounds(
                "max_unpool2d_backward index out of bounds for empty output spatial plane".into(),
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            total_in,
            grad_out.dtype.byte_size(),
            "max_unpool2d_backward grad_in",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let total_u32 = to_u32(total_in, "max_unpool2d_bwd total_in")?;
        let in_ps_u32 = to_u32(in_hw, "max_unpool2d_bwd in_plane")?;
        let out_ps_u32 = to_u32(out_hw, "max_unpool2d_bwd out_plane")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_unpool2d_bwd_float",
            MAX_UNPOOL2D_BWD_SRC,
            &[total_in],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, err_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, in_ps_u32)?;
                ctx.set_arg_u32(k, 8, out_ps_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&err_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "max_unpool2d_backward index out of bounds for H_out*W_out={out_hw}"
            )));
        }
        Ok((grad_in, cu, hit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{require_igpu, StorageBuffer};
    use fire_types::Strides;

    #[test]
    fn test_m6_igpu_max_pool3d_backward_zero_batch_large_spatial_no_overflow() {
        if !crate::igpu_is_available() {
            return;
        }
        let ctx = require_igpu().expect("igpu ctx");
        let in_shape = Shape::new(&[0, 1, 1_000_000_000, 1_000_000_000, 1_000_000_000]);
        let go_shape = Shape::new(&[0, 1, 500_000_000, 500_000_000, 500_000_000]);
        let go_strides = Strides::contiguous(&go_shape);
        let go_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).unwrap());
        let idx_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).unwrap());
        let vgo = TensorView {
            buf: &go_buf,
            shape: &go_shape,
            strides: &go_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let vidx = TensorView {
            buf: &idx_buf,
            shape: &go_shape,
            strides: &go_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let (out, _, _) = ctx
            .run_max_pool3d_backward(vgo, vidx, &in_shape, "max_pool3d_backward")
            .expect("iGPU zero-batch 5D max_pool3d_backward must not overflow");
        assert_eq!(out.len(), 0);
    }
}
