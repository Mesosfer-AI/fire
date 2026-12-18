use crate::igpu::kernels::dtype_conv_header_str;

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

pub(super) const AFFINE_GRID_4D_FWD_SRC: &str = concat!(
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

pub(super) const AFFINE_GRID_5D_FWD_SRC: &str = concat!(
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

pub(super) const AFFINE_GRID_4D_BWD_SRC: &str = concat!(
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

pub(super) const AFFINE_GRID_5D_BWD_SRC: &str = concat!(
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

pub(super) const GRID_SAMPLE_4D_FWD_SRC: &str = concat!(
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

pub(super) const GRID_SAMPLE_4D_BWD_SRC: &str = concat!(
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

pub(super) const GRID_SAMPLE_5D_FWD_SRC: &str = concat!(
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

pub(super) const GRID_SAMPLE_5D_BWD_SRC: &str = concat!(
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

pub(super) const MAX_POOL1D_FWD_SRC: &str = concat!(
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

pub(super) const MAX_POOL3D_FWD_SRC: &str = concat!(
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
pub(super) const MAX_POOL_ND_BWD_F32_SRC: &str = concat!(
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

pub(super) const AVG_POOL1D_FWD_SRC: &str = concat!(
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

pub(super) const AVG_POOL1D_BWD_SRC: &str = concat!(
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

pub(super) const AVG_POOL3D_FWD_SRC: &str = concat!(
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

pub(super) const AVG_POOL3D_BWD_SRC: &str = concat!(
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

pub(super) const ADAPTIVE_AVG_POOL1D_FWD_SRC: &str = concat!(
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

pub(super) const ADAPTIVE_AVG_POOL1D_BWD_SRC: &str = concat!(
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

pub(super) const ADAPTIVE_MAX_POOL1D_FWD_SRC: &str = concat!(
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

pub(super) const ADAPTIVE_AVG_POOL3D_FWD_SRC: &str = concat!(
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

pub(super) const ADAPTIVE_AVG_POOL3D_BWD_SRC: &str = concat!(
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

pub(super) const ADAPTIVE_MAX_POOL3D_FWD_SRC: &str = concat!(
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

/// Scatters `x[plane, i]` into zeroed `out_f32[plane, indices[plane, i]]` via atomic 32-bit
/// exchange (100% tear-free for F32/F16/BF16 when paired with `cast_f32_to_dtype`), validating
/// every index against `[0, out_plane_size)` into a 4-byte `err_flag` via `atomic_max`.
pub(super) const MAX_UNPOOL2D_FWD_F32_SRC: &str = concat!(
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

pub(super) const MAX_UNPOOL2D_BWD_SRC: &str = concat!(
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
