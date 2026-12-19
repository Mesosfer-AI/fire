use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::spatial_ext::checked_bytes;
use crate::cpu::{is_aligned_4, write_f64_at};
use crate::dispatch_adv_vision::{GridSampleMode, GridSamplePaddingMode};
use crate::TensorView;

use super::{
    f64_slice_to_cpu_buf, materialize_f64, validate_affine_grid, validate_affine_grid_backward,
    validate_grid_sample, validate_grid_sample_backward,
};

// Affine Grid CPU Kernels (4D & 5D, Forward & Backward)

#[inline]
fn affine_base_coord(idx: usize, len: usize, align_corners: bool) -> f64 {
    if len <= 1 {
        0.0
    } else if align_corners {
        -1.0 + (2.0 * (idx as f64)) / ((len - 1) as f64)
    } else {
        -1.0 + (2.0 * (idx as f64) + 1.0) / (len as f64)
    }
}

/// Exact `f32` base-grid coordinate matching PyTorch `ATen/native/AffineGridGenerator.cpp`
/// (`torch::linspace(-1, 1, len, f32)` scaled by `(len - 1) / len` when `!align_corners`).
#[inline]
fn affine_base_coord_f32(idx: usize, len: usize, align_corners: bool) -> f32 {
    if len <= 1 {
        0.0f32
    } else {
        let step = 2.0f32 / ((len - 1) as f32);
        let lin = if idx < len / 2 {
            -1.0f32 + (idx as f32) * step
        } else {
            1.0f32 - ((len - 1 - idx) as f32) * step
        };
        if align_corners {
            lin
        } else {
            (lin * ((len - 1) as f32)) / (len as f32)
        }
    }
}

pub(crate) fn run_affine_grid(
    pool: &Arc<CpuSlabPool>,
    theta: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_affine_grid(&theta, size)?;
    let out_numel = out_shape.checked_numel()?;

    if theta.dtype != DType::F64 {
        let th: Vec<f32> = materialize_f64(theta)?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut out = vec![0.0f32; out_numel];
        if size.len() == 4 {
            let (n, h, w) = (size[0], size[2], size[3]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            for ni in 0..n {
                let t = &th[ni * 6..ni * 6 + 6];
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = (ni * h + hi) * w * 2;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let dst = row_base + wi * 2;
                        out[dst] = t[0] * xw + t[1] * yh + t[2];
                        out[dst + 1] = t[3] * xw + t[4] * yh + t[5];
                    }
                }
            }
        } else {
            let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            let zs: Vec<f32> = (0..d)
                .map(|i| affine_base_coord_f32(i, d, align_corners))
                .collect();
            for ni in 0..n {
                let t = &th[ni * 12..ni * 12 + 12];
                for (di, &zd) in zs.iter().enumerate() {
                    for (hi, &yh) in ys.iter().enumerate() {
                        let row_base = ((ni * d + di) * h + hi) * w * 3;
                        for (wi, &xw) in xs.iter().enumerate() {
                            let dst = row_base + wi * 3;
                            out[dst] = t[0] * xw + t[1] * yh + t[2] * zd + t[3];
                            out[dst + 1] = t[4] * xw + t[5] * yh + t[6] * zd + t[7];
                            out[dst + 2] = t[8] * xw + t[9] * yh + t[10] * zd + t[11];
                        }
                    }
                }
            }
        }
        let total_bytes = checked_bytes(out_numel, theta.dtype.byte_size(), "affine_grid")?;
        let mut buf = pool.alloc_zeroed(total_bytes)?;
        if theta.dtype == DType::F32 && is_aligned_4(&buf) {
            buf.as_f32_mut_slice().copy_from_slice(&out);
        } else {
            let dst_bytes = buf.as_mut_slice();
            for (idx, &v) in out.iter().enumerate() {
                write_f64_at(dst_bytes, theta.dtype, idx, f64::from(v))?;
            }
        }
        return Ok((out_shape, buf));
    }

    let th = materialize_f64(theta)?;
    let mut out = vec![0.0f64; out_numel];

    if size.len() == 4 {
        let (n, h, w) = (size[0], size[2], size[3]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        for ni in 0..n {
            let t = &th[ni * 6..ni * 6 + 6];
            for (hi, &yh) in ys.iter().enumerate() {
                let row_base = (ni * h + hi) * w * 2;
                for (wi, &xw) in xs.iter().enumerate() {
                    let dst = row_base + wi * 2;
                    out[dst] = t[0] * xw + t[1] * yh + t[2];
                    out[dst + 1] = t[3] * xw + t[4] * yh + t[5];
                }
            }
        }
    } else {
        let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        let zs: Vec<f64> = (0..d)
            .map(|i| affine_base_coord(i, d, align_corners))
            .collect();
        for ni in 0..n {
            let t = &th[ni * 12..ni * 12 + 12];
            for (di, &zd) in zs.iter().enumerate() {
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = ((ni * d + di) * h + hi) * w * 3;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let dst = row_base + wi * 3;
                        out[dst] = t[0] * xw + t[1] * yh + t[2] * zd + t[3];
                        out[dst + 1] = t[4] * xw + t[5] * yh + t[6] * zd + t[7];
                        out[dst + 2] = t[8] * xw + t[9] * yh + t[10] * zd + t[11];
                    }
                }
            }
        }
    }

    Ok((out_shape, f64_slice_to_cpu_buf(pool, theta.dtype, &out)?))
}

pub(crate) fn run_affine_grid_backward(
    pool: &Arc<CpuSlabPool>,
    grad_grid: TensorView<'_>,
    size: &[usize],
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_affine_grid_backward(&grad_grid, size)?;
    let out_numel = out_shape.checked_numel()?;

    if grad_grid.dtype != DType::F64 {
        let gg: Vec<f32> = materialize_f64(grad_grid)?
            .into_iter()
            .map(|v| v as f32)
            .collect();
        let mut grad_theta = vec![0.0f32; out_numel];

        if size.len() == 4 {
            let (n, h, w) = (size[0], size[2], size[3]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            for ni in 0..n {
                let gt = &mut grad_theta[ni * 6..ni * 6 + 6];
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = (ni * h + hi) * w * 2;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let src = row_base + wi * 2;
                        let gx = gg[src];
                        let gy = gg[src + 1];
                        gt[0] += gx * xw;
                        gt[1] += gx * yh;
                        gt[2] += gx;
                        gt[3] += gy * xw;
                        gt[4] += gy * yh;
                        gt[5] += gy;
                    }
                }
            }
        } else {
            let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
            let xs: Vec<f32> = (0..w)
                .map(|i| affine_base_coord_f32(i, w, align_corners))
                .collect();
            let ys: Vec<f32> = (0..h)
                .map(|i| affine_base_coord_f32(i, h, align_corners))
                .collect();
            let zs: Vec<f32> = (0..d)
                .map(|i| affine_base_coord_f32(i, d, align_corners))
                .collect();
            for ni in 0..n {
                let gt = &mut grad_theta[ni * 12..ni * 12 + 12];
                for (di, &zd) in zs.iter().enumerate() {
                    for (hi, &yh) in ys.iter().enumerate() {
                        let row_base = ((ni * d + di) * h + hi) * w * 3;
                        for (wi, &xw) in xs.iter().enumerate() {
                            let src = row_base + wi * 3;
                            let gx = gg[src];
                            let gy = gg[src + 1];
                            let gz = gg[src + 2];
                            gt[0] += gx * xw;
                            gt[1] += gx * yh;
                            gt[2] += gx * zd;
                            gt[3] += gx;
                            gt[4] += gy * xw;
                            gt[5] += gy * yh;
                            gt[6] += gy * zd;
                            gt[7] += gy;
                            gt[8] += gz * xw;
                            gt[9] += gz * yh;
                            gt[10] += gz * zd;
                            gt[11] += gz;
                        }
                    }
                }
            }
        }

        let total_bytes = checked_bytes(
            out_numel,
            grad_grid.dtype.byte_size(),
            "affine_grid_backward",
        )?;
        let mut buf = pool.alloc_zeroed(total_bytes)?;
        if grad_grid.dtype == DType::F32 && is_aligned_4(&buf) {
            buf.as_f32_mut_slice().copy_from_slice(&grad_theta);
        } else {
            let dst_bytes = buf.as_mut_slice();
            for (idx, &v) in grad_theta.iter().enumerate() {
                write_f64_at(dst_bytes, grad_grid.dtype, idx, f64::from(v))?;
            }
        }
        return Ok((out_shape, buf));
    }

    let gg = materialize_f64(grad_grid)?;
    let mut grad_theta = vec![0.0f64; out_numel];

    if size.len() == 4 {
        let (n, h, w) = (size[0], size[2], size[3]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        for ni in 0..n {
            let gt = &mut grad_theta[ni * 6..ni * 6 + 6];
            for (hi, &yh) in ys.iter().enumerate() {
                let row_base = (ni * h + hi) * w * 2;
                for (wi, &xw) in xs.iter().enumerate() {
                    let src = row_base + wi * 2;
                    let gx = gg[src];
                    let gy = gg[src + 1];
                    gt[0] += gx * xw;
                    gt[1] += gx * yh;
                    gt[2] += gx;
                    gt[3] += gy * xw;
                    gt[4] += gy * yh;
                    gt[5] += gy;
                }
            }
        }
    } else {
        let (n, d, h, w) = (size[0], size[2], size[3], size[4]);
        let xs: Vec<f64> = (0..w)
            .map(|i| affine_base_coord(i, w, align_corners))
            .collect();
        let ys: Vec<f64> = (0..h)
            .map(|i| affine_base_coord(i, h, align_corners))
            .collect();
        let zs: Vec<f64> = (0..d)
            .map(|i| affine_base_coord(i, d, align_corners))
            .collect();
        for ni in 0..n {
            let gt = &mut grad_theta[ni * 12..ni * 12 + 12];
            for (di, &zd) in zs.iter().enumerate() {
                for (hi, &yh) in ys.iter().enumerate() {
                    let row_base = ((ni * d + di) * h + hi) * w * 3;
                    for (wi, &xw) in xs.iter().enumerate() {
                        let src = row_base + wi * 3;
                        let gx = gg[src];
                        let gy = gg[src + 1];
                        let gz = gg[src + 2];
                        gt[0] += gx * xw;
                        gt[1] += gx * yh;
                        gt[2] += gx * zd;
                        gt[3] += gx;
                        gt[4] += gy * xw;
                        gt[5] += gy * yh;
                        gt[6] += gy * zd;
                        gt[7] += gy;
                        gt[8] += gz * xw;
                        gt[9] += gz * yh;
                        gt[10] += gz * zd;
                        gt[11] += gz;
                    }
                }
            }
        }
    }

    Ok((
        out_shape,
        f64_slice_to_cpu_buf(pool, grad_grid.dtype, &grad_theta)?,
    ))
}

// Grid Sample CPU Kernels (4D & 5D, Bilinear/Nearest/Bicubic, Fwd & Bwd)

#[inline]
fn gs_unnormalize_with_grad(coord: f64, size: usize, align_corners: bool) -> (f64, f64) {
    if align_corners {
        let s = (size - 1) as f64;
        (((coord + 1.0) * 0.5) * s, s * 0.5)
    } else {
        let s = size as f64;
        (((coord + 1.0) * s - 1.0) * 0.5, s * 0.5)
    }
}

#[inline]
pub(super) fn gs_clip_with_grad(val: f64, size: usize) -> (f64, f64) {
    if val <= 0.0 {
        (0.0, 0.0)
    } else {
        let max_v = (size - 1) as f64;
        if val >= max_v {
            (max_v, 0.0)
        } else if !val.is_finite() {
            (val, 0.0)
        } else {
            (val, 1.0)
        }
    }
}

#[inline]
fn gs_reflect_with_grad(val: f64, twice_low: i64, twice_high: i64) -> (f64, f64) {
    if twice_low == twice_high {
        return (0.0, 0.0);
    }
    let min_v = (twice_low as f64) * 0.5;
    let span = ((twice_high - twice_low) as f64) * 0.5;
    let mut v = val - min_v;
    let grad_mult = if v < 0.0 {
        v = -v;
        -1.0
    } else {
        1.0
    };
    let extra = v % span;
    let odd = ((v / span).floor() % 2.0) != 0.0;
    if !odd {
        (extra + min_v, grad_mult)
    } else {
        (span - extra + min_v, -grad_mult)
    }
}

#[inline]
fn gs_compute_coords(
    coord: f64,
    size: usize,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> f64 {
    match padding_mode {
        GridSamplePaddingMode::Zeros => coord,
        GridSamplePaddingMode::Border => gs_clip_with_grad(coord, size).0,
        GridSamplePaddingMode::Reflection => {
            let (tl, th) = if align_corners {
                (0i64, 2 * (size as i64 - 1))
            } else {
                (-1i64, 2 * (size as i64) - 1)
            };
            let (r, _) = gs_reflect_with_grad(coord, tl, th);
            gs_clip_with_grad(r, size).0
        }
    }
}

#[inline]
fn gs_compute_source_index_with_grad(
    coord: f64,
    size: usize,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> (f64, f64) {
    let (mut c, mut g) = gs_unnormalize_with_grad(coord, size, align_corners);
    match padding_mode {
        GridSamplePaddingMode::Zeros => (c, g),
        GridSamplePaddingMode::Border => {
            let (cc, gc) = gs_clip_with_grad(c, size);
            c = cc;
            g *= gc;
            (c, g)
        }
        GridSamplePaddingMode::Reflection => {
            let (tl, th) = if align_corners {
                (0i64, 2 * (size as i64 - 1))
            } else {
                (-1i64, 2 * (size as i64) - 1)
            };
            let (rc, gr) = gs_reflect_with_grad(c, tl, th);
            let (cc, gc) = gs_clip_with_grad(rc, size);
            c = cc;
            g *= gr * gc;
            (c, g)
        }
    }
}

#[inline]
fn gs_safe_floor_i64(v: f64, size: usize) -> i64 {
    if v.is_finite() && v >= -2.0 && v <= (size as f64) + 1.0 {
        v.floor() as i64
    } else {
        -10
    }
}

#[inline]
fn gs_safe_nearest_i64(v: f64, size: usize) -> i64 {
    if v.is_finite() && v >= -1.0 && v <= (size as f64) {
        v.round_ties_even() as i64
    } else {
        -10
    }
}

#[inline]
fn gs_cubic_coeffs(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let c1 = |x: f64| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = |x: f64| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let x1 = t;
    let x2 = 1.0 - t;
    [c2(x1 + 1.0), c1(x1), c1(x2), c2(x2 + 1.0)]
}

#[inline]
fn gs_cubic_coeffs_grad(t: f64) -> [f64; 4] {
    const A: f64 = -0.75;
    let x0 = -1.0 - t;
    let x1 = -t;
    let x2 = 1.0 - t;
    let x3 = 2.0 - t;
    [
        (-3.0 * A * x0 - 10.0 * A) * x0 - 8.0 * A,
        (-3.0 * (A + 2.0) * x1 - 2.0 * (A + 3.0)) * x1,
        (3.0 * (A + 2.0) * x2 - 2.0 * (A + 3.0)) * x2,
        (3.0 * A * x3 - 10.0 * A) * x3 + 8.0 * A,
    ]
}

#[inline]
fn gs_resolve_cubic_tap(
    tap: f64,
    size: usize,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> Option<usize> {
    let mapped = gs_compute_coords(tap, size, padding_mode, align_corners);
    if mapped.is_finite() && mapped >= 0.0 && mapped < (size as f64) {
        let idx = mapped as usize;
        (idx < size).then_some(idx)
    } else {
        None
    }
}

#[inline]
fn within_2d(h: i64, w: i64, h_in: usize, w_in: usize) -> bool {
    h >= 0 && (h as usize) < h_in && w >= 0 && (w as usize) < w_in
}

#[inline]
fn within_3d(d: i64, h: i64, w: i64, d_in: usize, h_in: usize, w_in: usize) -> bool {
    d >= 0 && (d as usize) < d_in && h >= 0 && (h as usize) < h_in && w >= 0 && (w as usize) < w_in
}

pub(crate) fn run_grid_sample(
    pool: &Arc<CpuSlabPool>,
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let out_shape = validate_grid_sample(&input, &grid, mode, padding_mode, align_corners)?;
    let out_numel = out_shape.checked_numel()?;
    if out_numel == 0 {
        return Ok((out_shape, pool.alloc_zeroed(0)?));
    }
    let inp = materialize_f64(input)?;
    let grd = materialize_f64(grid)?;
    let mut out = vec![0.0f64; out_numel];

    let in_d = input.shape.dims();
    let g_d = grid.shape.dims();
    if input.shape.rank() == 4 {
        let (n, c, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (h_out, w_out) = (g_d[1], g_d[2]);
        let in_hw = h_in * w_in;
        let out_hw = h_out * w_out;

        for ni in 0..n {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let g_idx = ((ni * h_out + oh) * w_out + ow) * 2;
                    let x = grd[g_idx];
                    let y = grd[g_idx + 1];
                    match mode {
                        GridSampleMode::Bilinear => {
                            let (ix, _) = gs_compute_source_index_with_grad(
                                x,
                                w_in,
                                padding_mode,
                                align_corners,
                            );
                            let (iy, _) = gs_compute_source_index_with_grad(
                                y,
                                h_in,
                                padding_mode,
                                align_corners,
                            );
                            let ix_nw = gs_safe_floor_i64(ix, w_in);
                            let iy_nw = gs_safe_floor_i64(iy, h_in);
                            let ix_ne = ix_nw + 1;
                            let iy_ne = iy_nw;
                            let ix_sw = ix_nw;
                            let iy_sw = iy_nw + 1;
                            let ix_se = ix_nw + 1;
                            let iy_se = iy_nw + 1;

                            let nw = (ix_se as f64 - ix) * (iy_se as f64 - iy);
                            let ne = (ix - ix_sw as f64) * (iy_sw as f64 - iy);
                            let sw = (ix_ne as f64 - ix) * (iy - iy_ne as f64);
                            let se = (ix - ix_nw as f64) * (iy - iy_nw as f64);

                            let ok_nw = within_2d(iy_nw, ix_nw, h_in, w_in);
                            let ok_ne = within_2d(iy_ne, ix_ne, h_in, w_in);
                            let ok_sw = within_2d(iy_sw, ix_sw, h_in, w_in);
                            let ok_se = within_2d(iy_se, ix_se, h_in, w_in);

                            for ci in 0..c {
                                let in_base = (ni * c + ci) * in_hw;
                                let mut acc = 0.0f64;
                                if ok_nw {
                                    acc += inp[in_base + (iy_nw as usize) * w_in + ix_nw as usize]
                                        * nw;
                                }
                                if ok_ne {
                                    acc += inp[in_base + (iy_ne as usize) * w_in + ix_ne as usize]
                                        * ne;
                                }
                                if ok_sw {
                                    acc += inp[in_base + (iy_sw as usize) * w_in + ix_sw as usize]
                                        * sw;
                                }
                                if ok_se {
                                    acc += inp[in_base + (iy_se as usize) * w_in + ix_se as usize]
                                        * se;
                                }
                                out[(ni * c + ci) * out_hw + oh * w_out + ow] = acc;
                            }
                        }
                        GridSampleMode::Nearest => {
                            let (ix, _) = gs_compute_source_index_with_grad(
                                x,
                                w_in,
                                padding_mode,
                                align_corners,
                            );
                            let (iy, _) = gs_compute_source_index_with_grad(
                                y,
                                h_in,
                                padding_mode,
                                align_corners,
                            );
                            let ix_n = gs_safe_nearest_i64(ix, w_in);
                            let iy_n = gs_safe_nearest_i64(iy, h_in);
                            if within_2d(iy_n, ix_n, h_in, w_in) {
                                let off = (iy_n as usize) * w_in + ix_n as usize;
                                for ci in 0..c {
                                    out[(ni * c + ci) * out_hw + oh * w_out + ow] =
                                        inp[(ni * c + ci) * in_hw + off];
                                }
                            }
                        }
                        GridSampleMode::Bicubic => {
                            let (ix, _) = gs_unnormalize_with_grad(x, w_in, align_corners);
                            let (iy, _) = gs_unnormalize_with_grad(y, h_in, align_corners);
                            let ix_nw = ix.floor();
                            let iy_nw = iy.floor();
                            let tx = ix - ix_nw;
                            let ty = iy - iy_nw;
                            let xc = gs_cubic_coeffs(tx);
                            let yc = gs_cubic_coeffs(ty);
                            let xtaps: [Option<usize>; 4] = std::array::from_fn(|i| {
                                gs_resolve_cubic_tap(
                                    ix_nw - 1.0 + i as f64,
                                    w_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            let ytaps: [Option<usize>; 4] = std::array::from_fn(|j| {
                                gs_resolve_cubic_tap(
                                    iy_nw - 1.0 + j as f64,
                                    h_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            for ci in 0..c {
                                let in_base = (ni * c + ci) * in_hw;
                                let mut acc = 0.0f64;
                                for j in 0..4 {
                                    let Some(ty_idx) = ytaps[j] else {
                                        continue;
                                    };
                                    let row = in_base + ty_idx * w_in;
                                    let mut row_acc = 0.0f64;
                                    for i in 0..4 {
                                        if let Some(tx_idx) = xtaps[i] {
                                            row_acc += inp[row + tx_idx] * xc[i];
                                        }
                                    }
                                    acc += row_acc * yc[j];
                                }
                                out[(ni * c + ci) * out_hw + oh * w_out + ow] = acc;
                            }
                        }
                    }
                }
            }
        }
    } else {
        let (n, c, d_in, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3], in_d[4]);
        let (d_out, h_out, w_out) = (g_d[1], g_d[2], g_d[3]);
        let in_hw = h_in * w_in;
        let in_dhw = d_in * in_hw;
        let out_dhw = d_out * h_out * w_out;

        for ni in 0..n {
            for od in 0..d_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let out_spatial = (od * h_out + oh) * w_out + ow;
                        let g_idx = (ni * out_dhw + out_spatial) * 3;
                        let x = grd[g_idx];
                        let y = grd[g_idx + 1];
                        let z = grd[g_idx + 2];
                        let (ix, _) =
                            gs_compute_source_index_with_grad(x, w_in, padding_mode, align_corners);
                        let (iy, _) =
                            gs_compute_source_index_with_grad(y, h_in, padding_mode, align_corners);
                        let (iz, _) =
                            gs_compute_source_index_with_grad(z, d_in, padding_mode, align_corners);

                        match mode {
                            GridSampleMode::Bilinear => {
                                let ix_tnw = gs_safe_floor_i64(ix, w_in);
                                let iy_tnw = gs_safe_floor_i64(iy, h_in);
                                let iz_tnw = gs_safe_floor_i64(iz, d_in);
                                let ix_1 = ix_tnw + 1;
                                let iy_1 = iy_tnw + 1;
                                let iz_1 = iz_tnw + 1;

                                let wx0 = ix_1 as f64 - ix;
                                let wx1 = ix - ix_tnw as f64;
                                let wy0 = iy_1 as f64 - iy;
                                let wy1 = iy - iy_tnw as f64;
                                let wz0 = iz_1 as f64 - iz;
                                let wz1 = iz - iz_tnw as f64;

                                let corners = [
                                    (iz_tnw, iy_tnw, ix_tnw, wx0 * wy0 * wz0),
                                    (iz_tnw, iy_tnw, ix_1, wx1 * wy0 * wz0),
                                    (iz_tnw, iy_1, ix_tnw, wx0 * wy1 * wz0),
                                    (iz_tnw, iy_1, ix_1, wx1 * wy1 * wz0),
                                    (iz_1, iy_tnw, ix_tnw, wx0 * wy0 * wz1),
                                    (iz_1, iy_tnw, ix_1, wx1 * wy0 * wz1),
                                    (iz_1, iy_1, ix_tnw, wx0 * wy1 * wz1),
                                    (iz_1, iy_1, ix_1, wx1 * wy1 * wz1),
                                ];

                                for ci in 0..c {
                                    let in_base = (ni * c + ci) * in_dhw;
                                    let mut acc = 0.0f64;
                                    for &(cd, ch, cw, wt) in &corners {
                                        if within_3d(cd, ch, cw, d_in, h_in, w_in) {
                                            acc += inp[in_base
                                                + (cd as usize) * in_hw
                                                + (ch as usize) * w_in
                                                + cw as usize]
                                                * wt;
                                        }
                                    }
                                    out[(ni * c + ci) * out_dhw + out_spatial] = acc;
                                }
                            }
                            GridSampleMode::Nearest => {
                                let ix_n = gs_safe_nearest_i64(ix, w_in);
                                let iy_n = gs_safe_nearest_i64(iy, h_in);
                                let iz_n = gs_safe_nearest_i64(iz, d_in);
                                if within_3d(iz_n, iy_n, ix_n, d_in, h_in, w_in) {
                                    let off = (iz_n as usize) * in_hw
                                        + (iy_n as usize) * w_in
                                        + ix_n as usize;
                                    for ci in 0..c {
                                        out[(ni * c + ci) * out_dhw + out_spatial] =
                                            inp[(ni * c + ci) * in_dhw + off];
                                    }
                                }
                            }
                            GridSampleMode::Bicubic => {
                                return Err(FireError::InvalidArgument(
                                    "grid_sample: bicubic interpolation is not supported for 5D inputs"
                                        .into(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((out_shape, f64_slice_to_cpu_buf(pool, input.dtype, &out)?))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_grid_sample_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    input: TensorView<'_>,
    grid: TensorView<'_>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
    need_grad_input: bool,
    need_grad_grid: bool,
) -> FireResult<(Option<PooledCpuBuffer>, Option<PooledCpuBuffer>)> {
    let _out_shape =
        validate_grid_sample_backward(&grad_out, &input, &grid, mode, padding_mode, align_corners)?;
    if !need_grad_input && !need_grad_grid {
        return Ok((None, None));
    }

    let in_numel = input.shape.checked_numel()?;
    let grid_numel = grid.shape.checked_numel()?;
    let elem_size = input.dtype.byte_size();
    if in_numel == 0 || grid_numel == 0 {
        let gi = if need_grad_input {
            Some(pool.alloc_zeroed(checked_bytes(
                in_numel,
                elem_size,
                "grid_sample_backward grad_input",
            )?)?)
        } else {
            None
        };
        let gg = if need_grad_grid {
            Some(pool.alloc_zeroed(checked_bytes(
                grid_numel,
                elem_size,
                "grid_sample_backward grad_grid",
            )?)?)
        } else {
            None
        };
        return Ok((gi, gg));
    }

    if mode == GridSampleMode::Nearest && !need_grad_input {
        let gg = pool.alloc_zeroed(checked_bytes(
            grid_numel,
            elem_size,
            "grid_sample_backward grad_grid",
        )?)?;
        return Ok((None, Some(gg)));
    }

    let go = materialize_f64(grad_out)?;
    let inp = materialize_f64(input)?;
    let grd = materialize_f64(grid)?;
    let mut grad_in = if need_grad_input {
        vec![0.0f64; in_numel]
    } else {
        Vec::new()
    };
    let mut grad_grd = if need_grad_grid {
        vec![0.0f64; grid_numel]
    } else {
        Vec::new()
    };

    let in_d = input.shape.dims();
    let g_d = grid.shape.dims();
    if input.shape.rank() == 4 {
        let (n, c, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3]);
        let (h_out, w_out) = (g_d[1], g_d[2]);
        let in_hw = h_in * w_in;
        let out_hw = h_out * w_out;

        for ni in 0..n {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let g_idx = ((ni * h_out + oh) * w_out + ow) * 2;
                    let x = grd[g_idx];
                    let y = grd[g_idx + 1];
                    match mode {
                        GridSampleMode::Bilinear => {
                            let (ix, gix_mult) = gs_compute_source_index_with_grad(
                                x,
                                w_in,
                                padding_mode,
                                align_corners,
                            );
                            let (iy, giy_mult) = gs_compute_source_index_with_grad(
                                y,
                                h_in,
                                padding_mode,
                                align_corners,
                            );
                            let ix_nw = gs_safe_floor_i64(ix, w_in);
                            let iy_nw = gs_safe_floor_i64(iy, h_in);
                            let ix_ne = ix_nw + 1;
                            let iy_ne = iy_nw;
                            let ix_sw = ix_nw;
                            let iy_sw = iy_nw + 1;
                            let ix_se = ix_nw + 1;
                            let iy_se = iy_nw + 1;

                            let nw = (ix_se as f64 - ix) * (iy_se as f64 - iy);
                            let ne = (ix - ix_sw as f64) * (iy_sw as f64 - iy);
                            let sw = (ix_ne as f64 - ix) * (iy - iy_ne as f64);
                            let se = (ix - ix_nw as f64) * (iy - iy_nw as f64);

                            let ok_nw = within_2d(iy_nw, ix_nw, h_in, w_in);
                            let ok_ne = within_2d(iy_ne, ix_ne, h_in, w_in);
                            let ok_sw = within_2d(iy_sw, ix_sw, h_in, w_in);
                            let ok_se = within_2d(iy_se, ix_se, h_in, w_in);

                            let mut gix = 0.0f64;
                            let mut giy = 0.0f64;
                            for ci in 0..c {
                                let g_out = go[(ni * c + ci) * out_hw + oh * w_out + ow];
                                let in_base = (ni * c + ci) * in_hw;
                                if need_grad_input {
                                    if ok_nw {
                                        grad_in
                                            [in_base + (iy_nw as usize) * w_in + ix_nw as usize] +=
                                            nw * g_out;
                                    }
                                    if ok_ne {
                                        grad_in
                                            [in_base + (iy_ne as usize) * w_in + ix_ne as usize] +=
                                            ne * g_out;
                                    }
                                    if ok_sw {
                                        grad_in
                                            [in_base + (iy_sw as usize) * w_in + ix_sw as usize] +=
                                            sw * g_out;
                                    }
                                    if ok_se {
                                        grad_in
                                            [in_base + (iy_se as usize) * w_in + ix_se as usize] +=
                                            se * g_out;
                                    }
                                }
                                if need_grad_grid {
                                    if ok_nw {
                                        let v =
                                            inp[in_base + (iy_nw as usize) * w_in + ix_nw as usize];
                                        gix -= v * (iy_se as f64 - iy) * g_out;
                                        giy -= v * (ix_se as f64 - ix) * g_out;
                                    }
                                    if ok_ne {
                                        let v =
                                            inp[in_base + (iy_ne as usize) * w_in + ix_ne as usize];
                                        gix += v * (iy_sw as f64 - iy) * g_out;
                                        giy -= v * (ix - ix_sw as f64) * g_out;
                                    }
                                    if ok_sw {
                                        let v =
                                            inp[in_base + (iy_sw as usize) * w_in + ix_sw as usize];
                                        gix -= v * (iy - iy_ne as f64) * g_out;
                                        giy += v * (ix_ne as f64 - ix) * g_out;
                                    }
                                    if ok_se {
                                        let v =
                                            inp[in_base + (iy_se as usize) * w_in + ix_se as usize];
                                        gix += v * (iy - iy_nw as f64) * g_out;
                                        giy += v * (ix - ix_nw as f64) * g_out;
                                    }
                                }
                            }
                            if need_grad_grid {
                                grad_grd[g_idx] = gix_mult * gix;
                                grad_grd[g_idx + 1] = giy_mult * giy;
                            }
                        }
                        GridSampleMode::Nearest => {
                            if need_grad_input {
                                let (ix, _) = gs_compute_source_index_with_grad(
                                    x,
                                    w_in,
                                    padding_mode,
                                    align_corners,
                                );
                                let (iy, _) = gs_compute_source_index_with_grad(
                                    y,
                                    h_in,
                                    padding_mode,
                                    align_corners,
                                );
                                let ix_n = gs_safe_nearest_i64(ix, w_in);
                                let iy_n = gs_safe_nearest_i64(iy, h_in);
                                if within_2d(iy_n, ix_n, h_in, w_in) {
                                    let off = (iy_n as usize) * w_in + ix_n as usize;
                                    for ci in 0..c {
                                        let g_out = go[(ni * c + ci) * out_hw + oh * w_out + ow];
                                        grad_in[(ni * c + ci) * in_hw + off] += g_out;
                                    }
                                }
                            }
                        }
                        GridSampleMode::Bicubic => {
                            let (ix, gix_mult) = gs_unnormalize_with_grad(x, w_in, align_corners);
                            let (iy, giy_mult) = gs_unnormalize_with_grad(y, h_in, align_corners);
                            let ix_nw = ix.floor();
                            let iy_nw = iy.floor();
                            let tx = ix - ix_nw;
                            let ty = iy - iy_nw;
                            let xc = gs_cubic_coeffs(tx);
                            let yc = gs_cubic_coeffs(ty);
                            let xcg = gs_cubic_coeffs_grad(tx);
                            let ycg = gs_cubic_coeffs_grad(ty);
                            let xtaps: [Option<usize>; 4] = std::array::from_fn(|i| {
                                gs_resolve_cubic_tap(
                                    ix_nw - 1.0 + i as f64,
                                    w_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            let ytaps: [Option<usize>; 4] = std::array::from_fn(|j| {
                                gs_resolve_cubic_tap(
                                    iy_nw - 1.0 + j as f64,
                                    h_in,
                                    padding_mode,
                                    align_corners,
                                )
                            });
                            let mut gix = 0.0f64;
                            let mut giy = 0.0f64;
                            for ci in 0..c {
                                let g_out = go[(ni * c + ci) * out_hw + oh * w_out + ow];
                                let in_base = (ni * c + ci) * in_hw;
                                for j in 0..4 {
                                    let Some(ty_idx) = ytaps[j] else {
                                        continue;
                                    };
                                    let row = in_base + ty_idx * w_in;
                                    for i in 0..4 {
                                        let Some(tx_idx) = xtaps[i] else {
                                            continue;
                                        };
                                        if need_grad_input {
                                            grad_in[row + tx_idx] += g_out * xc[i] * yc[j];
                                        }
                                        if need_grad_grid {
                                            let val = inp[row + tx_idx];
                                            gix -= val * xcg[i] * yc[j] * g_out;
                                            giy -= val * ycg[j] * xc[i] * g_out;
                                        }
                                    }
                                }
                            }
                            if need_grad_grid {
                                grad_grd[g_idx] = gix_mult * gix;
                                grad_grd[g_idx + 1] = giy_mult * giy;
                            }
                        }
                    }
                }
            }
        }
    } else {
        let (n, c, d_in, h_in, w_in) = (in_d[0], in_d[1], in_d[2], in_d[3], in_d[4]);
        let (d_out, h_out, w_out) = (g_d[1], g_d[2], g_d[3]);
        let in_hw = h_in * w_in;
        let in_dhw = d_in * in_hw;
        let out_dhw = d_out * h_out * w_out;

        for ni in 0..n {
            for od in 0..d_out {
                for oh in 0..h_out {
                    for ow in 0..w_out {
                        let out_spatial = (od * h_out + oh) * w_out + ow;
                        let g_idx = (ni * out_dhw + out_spatial) * 3;
                        let x = grd[g_idx];
                        let y = grd[g_idx + 1];
                        let z = grd[g_idx + 2];
                        let (ix, gix_mult) =
                            gs_compute_source_index_with_grad(x, w_in, padding_mode, align_corners);
                        let (iy, giy_mult) =
                            gs_compute_source_index_with_grad(y, h_in, padding_mode, align_corners);
                        let (iz, giz_mult) =
                            gs_compute_source_index_with_grad(z, d_in, padding_mode, align_corners);

                        match mode {
                            GridSampleMode::Bilinear => {
                                let ix_tnw = gs_safe_floor_i64(ix, w_in);
                                let iy_tnw = gs_safe_floor_i64(iy, h_in);
                                let iz_tnw = gs_safe_floor_i64(iz, d_in);
                                let ix_1 = ix_tnw + 1;
                                let iy_1 = iy_tnw + 1;
                                let iz_1 = iz_tnw + 1;

                                let wx0 = ix_1 as f64 - ix;
                                let wx1 = ix - ix_tnw as f64;
                                let wy0 = iy_1 as f64 - iy;
                                let wy1 = iy - iy_tnw as f64;
                                let wz0 = iz_1 as f64 - iz;
                                let wz1 = iz - iz_tnw as f64;

                                // (cd, ch, cw, weight, dw_dix, dw_diy, dw_diz)
                                let corners = [
                                    (
                                        iz_tnw,
                                        iy_tnw,
                                        ix_tnw,
                                        wx0 * wy0 * wz0,
                                        -wy0 * wz0,
                                        -wx0 * wz0,
                                        -wx0 * wy0,
                                    ),
                                    (
                                        iz_tnw,
                                        iy_tnw,
                                        ix_1,
                                        wx1 * wy0 * wz0,
                                        wy0 * wz0,
                                        -wx1 * wz0,
                                        -wx1 * wy0,
                                    ),
                                    (
                                        iz_tnw,
                                        iy_1,
                                        ix_tnw,
                                        wx0 * wy1 * wz0,
                                        -wy1 * wz0,
                                        wx0 * wz0,
                                        -wx0 * wy1,
                                    ),
                                    (
                                        iz_tnw,
                                        iy_1,
                                        ix_1,
                                        wx1 * wy1 * wz0,
                                        wy1 * wz0,
                                        wx1 * wz0,
                                        -wx1 * wy1,
                                    ),
                                    (
                                        iz_1,
                                        iy_tnw,
                                        ix_tnw,
                                        wx0 * wy0 * wz1,
                                        -wy0 * wz1,
                                        -wx0 * wz1,
                                        wx0 * wy0,
                                    ),
                                    (
                                        iz_1,
                                        iy_tnw,
                                        ix_1,
                                        wx1 * wy0 * wz1,
                                        wy0 * wz1,
                                        -wx1 * wz1,
                                        wx1 * wy0,
                                    ),
                                    (
                                        iz_1,
                                        iy_1,
                                        ix_tnw,
                                        wx0 * wy1 * wz1,
                                        -wy1 * wz1,
                                        wx0 * wz1,
                                        wx0 * wy1,
                                    ),
                                    (
                                        iz_1,
                                        iy_1,
                                        ix_1,
                                        wx1 * wy1 * wz1,
                                        wy1 * wz1,
                                        wx1 * wz1,
                                        wx1 * wy1,
                                    ),
                                ];

                                let mut gix = 0.0f64;
                                let mut giy = 0.0f64;
                                let mut giz = 0.0f64;
                                for ci in 0..c {
                                    let g_out = go[(ni * c + ci) * out_dhw + out_spatial];
                                    let in_base = (ni * c + ci) * in_dhw;
                                    for &(cd, ch, cw, wt, dx, dy, dz) in &corners {
                                        if within_3d(cd, ch, cw, d_in, h_in, w_in) {
                                            let off = in_base
                                                + (cd as usize) * in_hw
                                                + (ch as usize) * w_in
                                                + cw as usize;
                                            if need_grad_input {
                                                grad_in[off] += wt * g_out;
                                            }
                                            if need_grad_grid {
                                                let v = inp[off];
                                                gix += v * dx * g_out;
                                                giy += v * dy * g_out;
                                                giz += v * dz * g_out;
                                            }
                                        }
                                    }
                                }
                                if need_grad_grid {
                                    grad_grd[g_idx] = gix_mult * gix;
                                    grad_grd[g_idx + 1] = giy_mult * giy;
                                    grad_grd[g_idx + 2] = giz_mult * giz;
                                }
                            }
                            GridSampleMode::Nearest => {
                                if need_grad_input {
                                    let ix_n = gs_safe_nearest_i64(ix, w_in);
                                    let iy_n = gs_safe_nearest_i64(iy, h_in);
                                    let iz_n = gs_safe_nearest_i64(iz, d_in);
                                    if within_3d(iz_n, iy_n, ix_n, d_in, h_in, w_in) {
                                        let off = (iz_n as usize) * in_hw
                                            + (iy_n as usize) * w_in
                                            + ix_n as usize;
                                        for ci in 0..c {
                                            let g_out = go[(ni * c + ci) * out_dhw + out_spatial];
                                            grad_in[(ni * c + ci) * in_dhw + off] += g_out;
                                        }
                                    }
                                }
                            }
                            GridSampleMode::Bicubic => {
                                return Err(FireError::InvalidArgument(
                                    "grid_sample_backward: bicubic interpolation is not supported for 5D inputs"
                                        .into(),
                                ));
                            }
                        }
                    }
                }
            }
        }
    }

    let gi_buf = if need_grad_input {
        Some(f64_slice_to_cpu_buf(pool, input.dtype, &grad_in)?)
    } else {
        None
    };
    let gg_buf = if need_grad_grid {
        Some(f64_slice_to_cpu_buf(pool, grid.dtype, &grad_grd)?)
    } else {
        None
    };
    Ok((gi_buf, gg_buf))
}
