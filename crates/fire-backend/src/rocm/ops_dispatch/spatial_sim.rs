//! Host-RAM mock ROCm mathematical simulator for Conv3d, ConvTranspose2d, grid_sample,
//! affine_grid, 1D FFT, and CSR SpMM (active only for `Mock ROCm GPU`).

use std::f64::consts::PI;

use fire_types::{DType, FireError, FireResult};

use super::reduce_sim::read_i64_at;
use crate::cpu::{read_float_at, write_float_at};
use crate::rocm::pool::RocmBuffer;

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_conv3d_fwd(
    x_buf: &RocmBuffer,
    w_buf: &RocmBuffer,
    bias: Option<(&RocmBuffer, usize)>,
    out_buf: &RocmBuffer,
    x_off: usize,
    w_off: usize,
    x_d: &[usize],
    w_d: &[usize],
    o_d: &[usize],
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let wb = w_buf.read_to_host_bytes()?;
    let bb = match bias {
        Some((b, bo)) => Some((b.read_to_host_bytes()?, bo)),
        None => None,
    };
    let (n, c_in, d_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3], x_d[4]);
    let (c_out, c_in_g, k_d, k_h, k_w) = (w_d[0], w_d[1], w_d[2], w_d[3], w_d[4]);
    let (d_out, h_out, w_out) = (o_d[2], o_d[3], o_d[4]);
    let c_out_g = c_out / groups;
    let total = n * c_out * d_out * h_out * w_out;
    let mut ob = vec![0u8; total * dtype.byte_size()];

    for idx in 0..total {
        let ow = idx % w_out;
        let mut t = idx / w_out;
        let oh = t % h_out;
        t /= h_out;
        let od = t % d_out;
        t /= d_out;
        let oc = t % c_out;
        let ni = t / c_out;
        let g = oc / c_out_g;
        let ic_start = g * c_in_g;

        let mut acc = match &bb {
            Some((b_bytes, b_off)) => read_float_at(b_bytes, dtype, b_off + oc)?,
            None => 0.0,
        };
        for icl in 0..c_in_g {
            let ic = ic_start + icl;
            for kd in 0..k_d {
                let id = (od * stride[0] + kd * dilation[0]) as isize - padding[0] as isize;
                if id < 0 || id >= d_in as isize {
                    continue;
                }
                for kh in 0..k_h {
                    let ih = (oh * stride[1] + kh * dilation[1]) as isize - padding[1] as isize;
                    if ih < 0 || ih >= h_in as isize {
                        continue;
                    }
                    for kw in 0..k_w {
                        let iw = (ow * stride[2] + kw * dilation[2]) as isize - padding[2] as isize;
                        if iw >= 0 && iw < w_in as isize {
                            let xp = x_off
                                + ((((ni * c_in + ic) * d_in + id as usize) * h_in + ih as usize)
                                    * w_in
                                    + iw as usize);
                            let wp =
                                w_off + ((((oc * c_in_g + icl) * k_d + kd) * k_h + kh) * k_w + kw);
                            acc += read_float_at(&xb, dtype, xp)? * read_float_at(&wb, dtype, wp)?;
                        }
                    }
                }
            }
        }
        write_float_at(&mut ob, dtype, idx, acc)?;
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_conv_transpose2d_fwd(
    x_buf: &RocmBuffer,
    w_buf: &RocmBuffer,
    bias: Option<(&RocmBuffer, usize)>,
    out_buf: &RocmBuffer,
    x_off: usize,
    w_off: usize,
    x_d: &[usize],
    w_d: &[usize],
    o_d: &[usize],
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let wb = w_buf.read_to_host_bytes()?;
    let bb = match bias {
        Some((b, bo)) => Some((b.read_to_host_bytes()?, bo)),
        None => None,
    };
    let (n, c_in, h_in, w_in) = (x_d[0], x_d[1], x_d[2], x_d[3]);
    let (c_out_g, k_h, k_w) = (w_d[1], w_d[2], w_d[3]);
    let (c_out, h_out, w_out) = (o_d[1], o_d[2], o_d[3]);
    let c_in_g = c_in / groups;
    let total = n * c_out * h_out * w_out;
    let mut ob = vec![0u8; total * dtype.byte_size()];

    for idx in 0..total {
        let ow = idx % w_out;
        let mut t = idx / w_out;
        let oh = t % h_out;
        t /= h_out;
        let oc = t % c_out;
        let ni = t / c_out;
        let g = oc / c_out_g;
        let ocl = oc % c_out_g;
        let ic_start = g * c_in_g;

        let mut acc = match &bb {
            Some((b_bytes, b_off)) => read_float_at(b_bytes, dtype, b_off + oc)?,
            None => 0.0,
        };
        for icl in 0..c_in_g {
            let ic = ic_start + icl;
            for kh in 0..k_h {
                let nh = oh as isize + padding[0] as isize - (kh * dilation[0]) as isize;
                if nh < 0 || nh % (stride[0] as isize) != 0 {
                    continue;
                }
                let ih = (nh / (stride[0] as isize)) as usize;
                if ih >= h_in {
                    continue;
                }
                for kw in 0..k_w {
                    let nw = ow as isize + padding[1] as isize - (kw * dilation[1]) as isize;
                    if nw >= 0 && nw % (stride[1] as isize) == 0 {
                        let iw = (nw / (stride[1] as isize)) as usize;
                        if iw < w_in {
                            let xp = x_off + (((ni * c_in + ic) * h_in + ih) * w_in + iw);
                            let wp = w_off + (((ic * c_out_g + ocl) * k_h + kh) * k_w + kw);
                            acc += read_float_at(&xb, dtype, xp)? * read_float_at(&wb, dtype, wp)?;
                        }
                    }
                }
            }
        }
        write_float_at(&mut ob, dtype, idx, acc)?;
    }
    out_buf.write_from_host_bytes(&ob)
}

#[inline]
fn gs_unnorm_grad(coord: f32, size: usize, align_corners: bool) -> (f32, f32) {
    if align_corners {
        let s = (size.saturating_sub(1)) as f32;
        (((coord + 1.0) * 0.5) * s, s * 0.5)
    } else {
        let s = size as f32;
        (((coord + 1.0) * s - 1.0) * 0.5, s * 0.5)
    }
}

#[inline]
fn gs_clip_grad(val: f32, size: usize) -> (f32, f32) {
    if val <= 0.0 {
        return (0.0, 0.0);
    }
    let max_v = size.saturating_sub(1) as f32;
    if val >= max_v {
        return (max_v, 0.0);
    }
    if !val.is_finite() {
        return (val, 0.0);
    }
    (val, 1.0)
}

#[inline]
fn gs_reflect_grad(val: f32, twice_low: i64, twice_high: i64) -> (f32, f32) {
    if twice_low == twice_high {
        return (0.0, 0.0);
    }
    let min_v = (twice_low as f32) * 0.5;
    let span = ((twice_high - twice_low) as f32) * 0.5;
    let mut v = val - min_v;
    let mut gm = 1.0f32;
    if v < 0.0 {
        gm = -1.0;
        v = -v;
    }
    let extra = v % span;
    let odd = ((v / span).floor() % 2.0) != 0.0;
    if !odd {
        (extra + min_v, gm)
    } else {
        (span - extra + min_v, -gm)
    }
}

#[inline]
fn gs_source_index(coord: f32, size: usize, pad_mode: u32, align_corners: bool) -> (f32, f32) {
    let (mut c, mut g) = gs_unnorm_grad(coord, size, align_corners);
    if pad_mode == 1 {
        let (cc, gc) = gs_clip_grad(c, size);
        c = cc;
        g *= gc;
    } else if pad_mode == 2 {
        let tl = if align_corners { 0 } else { -1 };
        let th = if align_corners {
            2 * (size as i64 - 1)
        } else {
            2 * size as i64 - 1
        };
        let (rc, gr) = gs_reflect_grad(c, tl, th);
        let (cc, gc) = gs_clip_grad(rc, size);
        c = cc;
        g *= gr * gc;
    }
    (c, g)
}

#[inline]
fn gs_compute_coords(coord: f32, size: usize, pad_mode: u32, align_corners: bool) -> f32 {
    if pad_mode == 1 {
        gs_clip_grad(coord, size).0
    } else if pad_mode == 2 {
        let tl = if align_corners { 0 } else { -1 };
        let th = if align_corners {
            2 * (size as i64 - 1)
        } else {
            2 * size as i64 - 1
        };
        let r = gs_reflect_grad(coord, tl, th).0;
        gs_clip_grad(r, size).0
    } else {
        coord
    }
}

#[inline]
fn gs_safe_floor(v: f32, size: usize) -> isize {
    if v.is_finite() && v >= -2.0 && v <= (size as f32) + 1.0 {
        v.floor() as isize
    } else {
        -10
    }
}

#[inline]
fn gs_safe_nearest(v: f32, size: usize) -> isize {
    if v.is_finite() && v >= -1.0 && v <= size as f32 {
        v.round_ties_even() as isize
    } else {
        -10
    }
}

#[inline]
fn gs_cubic_coeffs(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c1 = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    [c2(t + 1.0), c1(t), c1(1.0 - t), c2(2.0 - t)]
}

#[inline]
fn gs_cubic_coeffs_grad(t: f32) -> [f32; 4] {
    const A: f32 = -0.75;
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
fn gs_resolve_cubic_tap(tap: f32, size: usize, pad_mode: u32, align_corners: bool) -> isize {
    let mapped = gs_compute_coords(tap, size, pad_mode, align_corners);
    if mapped.is_finite() && mapped >= 0.0 && mapped < size as f32 {
        let idx = mapped as isize;
        if idx < size as isize {
            idx
        } else {
            -1
        }
    } else {
        -1
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_grid_sample_fwd(
    inp_buf: &RocmBuffer,
    grid_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    inp_off: usize,
    grid_off: usize,
    batch: usize,
    channels: usize,
    d_in: usize,
    h_in: usize,
    w_in: usize,
    d_out: usize,
    h_out: usize,
    w_out: usize,
    is_5d: bool,
    mode: u32,
    pad_mode: u32,
    align_corners: bool,
    dtype: DType,
) -> FireResult<()> {
    let ib = inp_buf.read_to_host_bytes()?;
    let gb = grid_buf.read_to_host_bytes()?;
    let out_spatial = if is_5d {
        d_out * h_out * w_out
    } else {
        h_out * w_out
    };
    let total = batch * channels * out_spatial;
    let mut ob = vec![0u8; total * dtype.byte_size()];

    for gid in 0..total {
        let spatial = gid % out_spatial;
        let tmp = gid / out_spatial;
        let c = tmp % channels;
        let n = tmp / channels;
        let mut res = 0.0f32;
        if !is_5d {
            let g_idx = grid_off + (n * out_spatial + spatial) * 2;
            let x = read_float_at(&gb, dtype, g_idx)?;
            let y = read_float_at(&gb, dtype, g_idx + 1)?;
            let in_base = inp_off + (n * channels + c) * (h_in * w_in);
            if mode == 0 {
                let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                let ix0 = gs_safe_floor(ix, w_in);
                let iy0 = gs_safe_floor(iy, h_in);
                let ix1 = ix0 + 1;
                let iy1 = iy0 + 1;
                let corners = [
                    (iy0, ix0, ((ix1 as f32) - ix) * ((iy1 as f32) - iy)),
                    (iy0, ix1, (ix - (ix0 as f32)) * ((iy1 as f32) - iy)),
                    (iy1, ix0, ((ix1 as f32) - ix) * (iy - (iy0 as f32))),
                    (iy1, ix1, (ix - (ix0 as f32)) * (iy - (iy0 as f32))),
                ];
                for (cy, cx, wt) in corners {
                    if cy >= 0 && cy < h_in as isize && cx >= 0 && cx < w_in as isize {
                        res += read_float_at(
                            &ib,
                            dtype,
                            in_base + (cy as usize) * w_in + (cx as usize),
                        )? * wt;
                    }
                }
            } else if mode == 1 {
                let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                let rx = gs_safe_nearest(ix, w_in);
                let ry = gs_safe_nearest(iy, h_in);
                if ry >= 0 && ry < h_in as isize && rx >= 0 && rx < w_in as isize {
                    res =
                        read_float_at(&ib, dtype, in_base + (ry as usize) * w_in + (rx as usize))?;
                }
            } else {
                let ix = gs_unnorm_grad(x, w_in, align_corners).0;
                let iy = gs_unnorm_grad(y, h_in, align_corners).0;
                let ix_nw = ix.floor();
                let iy_nw = iy.floor();
                let xc = gs_cubic_coeffs(ix - ix_nw);
                let yc = gs_cubic_coeffs(iy - iy_nw);
                for (j, &yc_j) in yc.iter().enumerate() {
                    let ty =
                        gs_resolve_cubic_tap(iy_nw - 1.0 + j as f32, h_in, pad_mode, align_corners);
                    if ty < 0 {
                        continue;
                    }
                    for (i, &xc_i) in xc.iter().enumerate() {
                        let tx = gs_resolve_cubic_tap(
                            ix_nw - 1.0 + i as f32,
                            w_in,
                            pad_mode,
                            align_corners,
                        );
                        if tx >= 0 {
                            res += read_float_at(
                                &ib,
                                dtype,
                                in_base + (ty as usize) * w_in + (tx as usize),
                            )? * xc_i
                                * yc_j;
                        }
                    }
                }
            }
        } else {
            let g_idx = grid_off + (n * out_spatial + spatial) * 3;
            let x = read_float_at(&gb, dtype, g_idx)?;
            let y = read_float_at(&gb, dtype, g_idx + 1)?;
            let z = read_float_at(&gb, dtype, g_idx + 2)?;
            let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
            let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
            let iz = gs_source_index(z, d_in, pad_mode, align_corners).0;
            let in_hw = h_in * w_in;
            let in_base = inp_off + (n * channels + c) * (d_in * in_hw);
            if mode == 0 {
                let ix0 = gs_safe_floor(ix, w_in);
                let iy0 = gs_safe_floor(iy, h_in);
                let iz0 = gs_safe_floor(iz, d_in);
                let ds = [iz0, iz0 + 1];
                let hs = [iy0, iy0 + 1];
                let ws = [ix0, ix0 + 1];
                let wds = [(iz0 + 1) as f32 - iz, iz - iz0 as f32];
                let whs = [(iy0 + 1) as f32 - iy, iy - iy0 as f32];
                let wws = [(ix0 + 1) as f32 - ix, ix - ix0 as f32];
                for a in 0..2 {
                    if ds[a] < 0 || ds[a] >= d_in as isize {
                        continue;
                    }
                    for b in 0..2 {
                        if hs[b] < 0 || hs[b] >= h_in as isize {
                            continue;
                        }
                        for k in 0..2 {
                            if ws[k] >= 0 && ws[k] < w_in as isize {
                                let pos = in_base
                                    + (ds[a] as usize) * in_hw
                                    + (hs[b] as usize) * w_in
                                    + (ws[k] as usize);
                                res += read_float_at(&ib, dtype, pos)? * (wds[a] * whs[b] * wws[k]);
                            }
                        }
                    }
                }
            } else {
                let rx = gs_safe_nearest(ix, w_in);
                let ry = gs_safe_nearest(iy, h_in);
                let rz = gs_safe_nearest(iz, d_in);
                if rz >= 0
                    && rz < d_in as isize
                    && ry >= 0
                    && ry < h_in as isize
                    && rx >= 0
                    && rx < w_in as isize
                {
                    let pos =
                        in_base + (rz as usize) * in_hw + (ry as usize) * w_in + (rx as usize);
                    res = read_float_at(&ib, dtype, pos)?;
                }
            }
        }
        write_float_at(&mut ob, dtype, gid, res)?;
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_grid_sample_bwd(
    go_buf: &RocmBuffer,
    inp_buf: &RocmBuffer,
    grid_buf: &RocmBuffer,
    grad_in_buf: &RocmBuffer,
    grad_grid_buf: &RocmBuffer,
    go_off: usize,
    inp_off: usize,
    grid_off: usize,
    batch: usize,
    channels: usize,
    d_in: usize,
    h_in: usize,
    w_in: usize,
    d_out: usize,
    h_out: usize,
    w_out: usize,
    is_5d: bool,
    mode: u32,
    pad_mode: u32,
    align_corners: bool,
    dtype: DType,
) -> FireResult<()> {
    let gob = go_buf.read_to_host_bytes()?;
    let ib = inp_buf.read_to_host_bytes()?;
    let gb = grid_buf.read_to_host_bytes()?;
    let in_spatial = if is_5d {
        d_in * h_in * w_in
    } else {
        h_in * w_in
    };
    let out_spatial = if is_5d {
        d_out * h_out * w_out
    } else {
        h_out * w_out
    };
    let mut gi_acc = vec![0.0f32; batch * channels * in_spatial];
    let comps = if is_5d { 3 } else { 2 };
    let mut gg_bytes = vec![0u8; batch * out_spatial * comps * dtype.byte_size()];

    for gid in 0..(batch * out_spatial) {
        let spatial = gid % out_spatial;
        let n = gid / out_spatial;
        if !is_5d {
            let x = read_float_at(&gb, dtype, grid_off + gid * 2)?;
            let y = read_float_at(&gb, dtype, grid_off + gid * 2 + 1)?;
            let in_hw = h_in * w_in;
            if mode == 0 {
                let (ix, gix_m) = gs_source_index(x, w_in, pad_mode, align_corners);
                let (iy, giy_m) = gs_source_index(y, h_in, pad_mode, align_corners);
                let ix0 = gs_safe_floor(ix, w_in);
                let iy0 = gs_safe_floor(iy, h_in);
                let ix1 = ix0 + 1;
                let iy1 = iy0 + 1;
                let nw = ((ix1 as f32) - ix) * ((iy1 as f32) - iy);
                let ne = (ix - (ix0 as f32)) * ((iy1 as f32) - iy);
                let sw = ((ix1 as f32) - ix) * (iy - (iy0 as f32));
                let se = (ix - (ix0 as f32)) * (iy - (iy0 as f32));
                let mut gix = 0.0f32;
                let mut giy = 0.0f32;
                for c in 0..channels {
                    let go = read_float_at(
                        &gob,
                        dtype,
                        go_off + (n * channels + c) * out_spatial + spatial,
                    )?;
                    let gi_base = (n * channels + c) * in_hw;
                    let in_base = inp_off + gi_base;
                    if iy0 >= 0 && iy0 < h_in as isize && ix0 >= 0 && ix0 < w_in as isize {
                        let rel = (iy0 as usize) * w_in + (ix0 as usize);
                        gi_acc[gi_base + rel] += nw * go;
                        let v = read_float_at(&ib, dtype, in_base + rel)?;
                        gix -= v * ((iy1 as f32) - iy) * go;
                        giy -= v * ((ix1 as f32) - ix) * go;
                    }
                    if iy0 >= 0 && iy0 < h_in as isize && ix1 >= 0 && ix1 < w_in as isize {
                        let rel = (iy0 as usize) * w_in + (ix1 as usize);
                        gi_acc[gi_base + rel] += ne * go;
                        let v = read_float_at(&ib, dtype, in_base + rel)?;
                        gix += v * ((iy1 as f32) - iy) * go;
                        giy -= v * (ix - (ix0 as f32)) * go;
                    }
                    if iy1 >= 0 && iy1 < h_in as isize && ix0 >= 0 && ix0 < w_in as isize {
                        let rel = (iy1 as usize) * w_in + (ix0 as usize);
                        gi_acc[gi_base + rel] += sw * go;
                        let v = read_float_at(&ib, dtype, in_base + rel)?;
                        gix -= v * (iy - (iy0 as f32)) * go;
                        giy += v * ((ix1 as f32) - ix) * go;
                    }
                    if iy1 >= 0 && iy1 < h_in as isize && ix1 >= 0 && ix1 < w_in as isize {
                        let rel = (iy1 as usize) * w_in + (ix1 as usize);
                        gi_acc[gi_base + rel] += se * go;
                        let v = read_float_at(&ib, dtype, in_base + rel)?;
                        gix += v * (iy - (iy0 as f32)) * go;
                        giy += v * (ix - (ix0 as f32)) * go;
                    }
                }
                write_float_at(&mut gg_bytes, dtype, gid * 2, gix_m * gix)?;
                write_float_at(&mut gg_bytes, dtype, gid * 2 + 1, giy_m * giy)?;
            } else if mode == 1 {
                let ix = gs_source_index(x, w_in, pad_mode, align_corners).0;
                let iy = gs_source_index(y, h_in, pad_mode, align_corners).0;
                let rx = gs_safe_nearest(ix, w_in);
                let ry = gs_safe_nearest(iy, h_in);
                if ry >= 0 && ry < h_in as isize && rx >= 0 && rx < w_in as isize {
                    let rel = (ry as usize) * w_in + (rx as usize);
                    for c in 0..channels {
                        let go = read_float_at(
                            &gob,
                            dtype,
                            go_off + (n * channels + c) * out_spatial + spatial,
                        )?;
                        gi_acc[(n * channels + c) * in_hw + rel] += go;
                    }
                }
                write_float_at(&mut gg_bytes, dtype, gid * 2, 0.0)?;
                write_float_at(&mut gg_bytes, dtype, gid * 2 + 1, 0.0)?;
            } else {
                let (ix, gix_m) = gs_unnorm_grad(x, w_in, align_corners);
                let (iy, giy_m) = gs_unnorm_grad(y, h_in, align_corners);
                let ix_nw = ix.floor();
                let iy_nw = iy.floor();
                let xc = gs_cubic_coeffs(ix - ix_nw);
                let yc = gs_cubic_coeffs(iy - iy_nw);
                let xcg = gs_cubic_coeffs_grad(ix - ix_nw);
                let ycg = gs_cubic_coeffs_grad(iy - iy_nw);
                let mut xt = [0isize; 4];
                let mut yt = [0isize; 4];
                for k in 0..4 {
                    xt[k] =
                        gs_resolve_cubic_tap(ix_nw - 1.0 + k as f32, w_in, pad_mode, align_corners);
                    yt[k] =
                        gs_resolve_cubic_tap(iy_nw - 1.0 + k as f32, h_in, pad_mode, align_corners);
                }
                let mut gix = 0.0f32;
                let mut giy = 0.0f32;
                for c in 0..channels {
                    let go = read_float_at(
                        &gob,
                        dtype,
                        go_off + (n * channels + c) * out_spatial + spatial,
                    )?;
                    let gi_base = (n * channels + c) * in_hw;
                    let in_base = inp_off + gi_base;
                    for j in 0..4 {
                        if yt[j] < 0 {
                            continue;
                        }
                        for i in 0..4 {
                            if xt[i] < 0 {
                                continue;
                            }
                            let rel = (yt[j] as usize) * w_in + (xt[i] as usize);
                            gi_acc[gi_base + rel] += go * xc[i] * yc[j];
                            let val = read_float_at(&ib, dtype, in_base + rel)?;
                            gix -= val * xcg[i] * yc[j] * go;
                            giy -= val * ycg[j] * xc[i] * go;
                        }
                    }
                }
                write_float_at(&mut gg_bytes, dtype, gid * 2, gix_m * gix)?;
                write_float_at(&mut gg_bytes, dtype, gid * 2 + 1, giy_m * giy)?;
            }
        } else {
            let x = read_float_at(&gb, dtype, grid_off + gid * 3)?;
            let y = read_float_at(&gb, dtype, grid_off + gid * 3 + 1)?;
            let z = read_float_at(&gb, dtype, grid_off + gid * 3 + 2)?;
            let (ix, gix_m) = gs_source_index(x, w_in, pad_mode, align_corners);
            let (iy, giy_m) = gs_source_index(y, h_in, pad_mode, align_corners);
            let (iz, giz_m) = gs_source_index(z, d_in, pad_mode, align_corners);
            let in_hw = h_in * w_in;
            let in_dhw = d_in * in_hw;
            if mode == 0 {
                let ix0 = gs_safe_floor(ix, w_in);
                let iy0 = gs_safe_floor(iy, h_in);
                let iz0 = gs_safe_floor(iz, d_in);
                let ds = [iz0, iz0 + 1];
                let hs = [iy0, iy0 + 1];
                let ws = [ix0, ix0 + 1];
                let wds = [(iz0 + 1) as f32 - iz, iz - iz0 as f32];
                let whs = [(iy0 + 1) as f32 - iy, iy - iy0 as f32];
                let wws = [(ix0 + 1) as f32 - ix, ix - ix0 as f32];
                let sgn = [-1.0f32, 1.0f32];
                let mut gix = 0.0f32;
                let mut giy = 0.0f32;
                let mut giz = 0.0f32;
                for c in 0..channels {
                    let go = read_float_at(
                        &gob,
                        dtype,
                        go_off + (n * channels + c) * out_spatial + spatial,
                    )?;
                    let gi_base = (n * channels + c) * in_dhw;
                    let in_base = inp_off + gi_base;
                    for a in 0..2 {
                        if ds[a] < 0 || ds[a] >= d_in as isize {
                            continue;
                        }
                        for b in 0..2 {
                            if hs[b] < 0 || hs[b] >= h_in as isize {
                                continue;
                            }
                            for k in 0..2 {
                                if ws[k] >= 0 && ws[k] < w_in as isize {
                                    let rel = (ds[a] as usize) * in_hw
                                        + (hs[b] as usize) * w_in
                                        + (ws[k] as usize);
                                    gi_acc[gi_base + rel] += wds[a] * whs[b] * wws[k] * go;
                                    let v = read_float_at(&ib, dtype, in_base + rel)?;
                                    gix += v * (sgn[k] * whs[b] * wds[a]) * go;
                                    giy += v * (wws[k] * sgn[b] * wds[a]) * go;
                                    giz += v * (wws[k] * whs[b] * sgn[a]) * go;
                                }
                            }
                        }
                    }
                }
                write_float_at(&mut gg_bytes, dtype, gid * 3, gix_m * gix)?;
                write_float_at(&mut gg_bytes, dtype, gid * 3 + 1, giy_m * giy)?;
                write_float_at(&mut gg_bytes, dtype, gid * 3 + 2, giz_m * giz)?;
            } else {
                let rx = gs_safe_nearest(ix, w_in);
                let ry = gs_safe_nearest(iy, h_in);
                let rz = gs_safe_nearest(iz, d_in);
                if rz >= 0
                    && rz < d_in as isize
                    && ry >= 0
                    && ry < h_in as isize
                    && rx >= 0
                    && rx < w_in as isize
                {
                    let rel = (rz as usize) * in_hw + (ry as usize) * w_in + (rx as usize);
                    for c in 0..channels {
                        let go = read_float_at(
                            &gob,
                            dtype,
                            go_off + (n * channels + c) * out_spatial + spatial,
                        )?;
                        gi_acc[(n * channels + c) * in_dhw + rel] += go;
                    }
                }
                write_float_at(&mut gg_bytes, dtype, gid * 3, 0.0)?;
                write_float_at(&mut gg_bytes, dtype, gid * 3 + 1, 0.0)?;
                write_float_at(&mut gg_bytes, dtype, gid * 3 + 2, 0.0)?;
            }
        }
    }

    let mut gi_bytes = vec![0u8; gi_acc.len() * dtype.byte_size()];
    for (idx, &v) in gi_acc.iter().enumerate() {
        write_float_at(&mut gi_bytes, dtype, idx, v)?;
    }
    grad_in_buf.write_from_host_bytes(&gi_bytes)?;
    grad_grid_buf.write_from_host_bytes(&gg_bytes)
}

#[inline]
fn ag_base_coord(idx: usize, len: usize, align_corners: bool) -> f32 {
    if len <= 1 {
        return 0.0;
    }
    let step = 2.0 / ((len - 1) as f32);
    let lin = if idx < len / 2 {
        -1.0 + (idx as f32) * step
    } else {
        1.0 - ((len - 1 - idx) as f32) * step
    };
    if align_corners {
        lin
    } else {
        (lin * ((len - 1) as f32)) / (len as f32)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_affine_grid(
    th_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    th_off: usize,
    batch: usize,
    depth: usize,
    height: usize,
    width: usize,
    is_5d: bool,
    align_corners: bool,
    dtype: DType,
) -> FireResult<()> {
    let tb = th_buf.read_to_host_bytes()?;
    let total = if is_5d {
        batch * depth * height * width
    } else {
        batch * height * width
    };
    let comps = if is_5d { 3 } else { 2 };
    let mut ob = vec![0u8; total * comps * dtype.byte_size()];
    for gid in 0..total {
        if !is_5d {
            let w = gid % width;
            let tmp = gid / width;
            let h = tmp % height;
            let n = tmp / height;
            let xw = ag_base_coord(w, width, align_corners);
            let yh = ag_base_coord(h, height, align_corners);
            let b = th_off + n * 6;
            let t00 = read_float_at(&tb, dtype, b)?;
            let t01 = read_float_at(&tb, dtype, b + 1)?;
            let t02 = read_float_at(&tb, dtype, b + 2)?;
            let t10 = read_float_at(&tb, dtype, b + 3)?;
            let t11 = read_float_at(&tb, dtype, b + 4)?;
            let t12 = read_float_at(&tb, dtype, b + 5)?;
            write_float_at(&mut ob, dtype, gid * 2, t00 * xw + t01 * yh + t02)?;
            write_float_at(&mut ob, dtype, gid * 2 + 1, t10 * xw + t11 * yh + t12)?;
        } else {
            let w = gid % width;
            let mut tmp = gid / width;
            let h = tmp % height;
            tmp /= height;
            let d = tmp % depth;
            let n = tmp / depth;
            let xw = ag_base_coord(w, width, align_corners);
            let yh = ag_base_coord(h, height, align_corners);
            let zd = ag_base_coord(d, depth, align_corners);
            let b = th_off + n * 12;
            for r in 0..3 {
                let rb = b + r * 4;
                let v = read_float_at(&tb, dtype, rb)? * xw
                    + read_float_at(&tb, dtype, rb + 1)? * yh
                    + read_float_at(&tb, dtype, rb + 2)? * zd
                    + read_float_at(&tb, dtype, rb + 3)?;
                write_float_at(&mut ob, dtype, gid * 3 + r, v)?;
            }
        }
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_fft1d(
    x_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    x_off: usize,
    outer: usize,
    axis_len: usize,
    inner: usize,
    input_is_complex: bool,
    inverse: bool,
    norm_scale: f64,
    dtype: DType,
) -> FireResult<()> {
    let xb = x_buf.read_to_host_bytes()?;
    let total = outer * axis_len * inner;
    let mut ob = vec![0u8; total * 8];
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    for gid in 0..total {
        let i = gid % inner;
        let tmp = gid / inner;
        let k = tmp % axis_len;
        let o = tmp / axis_len;
        let base = x_off + o * axis_len * inner + i;
        let mut acc_re = 0.0f64;
        let mut acc_im = 0.0f64;
        for j in 0..axis_len {
            let pos = base + j * inner;
            let (x_re, x_im) = if input_is_complex {
                let s = pos * 8;
                if s + 8 > xb.len() {
                    return Err(FireError::OutOfBounds("mock fft1d complex OOB".into()));
                }
                let re = f32::from_le_bytes([xb[s], xb[s + 1], xb[s + 2], xb[s + 3]]);
                let im = f32::from_le_bytes([xb[s + 4], xb[s + 5], xb[s + 6], xb[s + 7]]);
                (f64::from(re), f64::from(im))
            } else {
                (f64::from(read_float_at(&xb, dtype, pos)?), 0.0)
            };
            let rem = (j * k) % axis_len;
            let angle = sign * 2.0 * PI * (rem as f64) / (axis_len as f64);
            let (s, c) = angle.sin_cos();
            acc_re += x_re * c - x_im * s;
            acc_im += x_re * s + x_im * c;
        }
        let out_re = (acc_re * norm_scale) as f32;
        let out_im = (acc_im * norm_scale) as f32;
        ob[gid * 8..gid * 8 + 4].copy_from_slice(&out_re.to_le_bytes());
        ob[gid * 8 + 4..gid * 8 + 8].copy_from_slice(&out_im.to_le_bytes());
    }
    out_buf.write_from_host_bytes(&ob)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn sim_csr_spmm(
    crow_buf: &RocmBuffer,
    col_buf: &RocmBuffer,
    val_buf: &RocmBuffer,
    rhs_buf: &RocmBuffer,
    out_buf: &RocmBuffer,
    crow_off: usize,
    col_off: usize,
    val_off: usize,
    rhs_off: usize,
    rhs_sr: usize,
    rhs_sc: usize,
    m: usize,
    k: usize,
    n: usize,
    nnz: usize,
    crow_dtype: DType,
    col_dtype: DType,
    dtype: DType,
) -> FireResult<()> {
    let crb = crow_buf.read_to_host_bytes()?;
    let clb = col_buf.read_to_host_bytes()?;
    let vb = val_buf.read_to_host_bytes()?;
    let rb = rhs_buf.read_to_host_bytes()?;
    let mut ob = vec![0u8; m * n * dtype.byte_size()];
    for row in 0..m {
        let start = read_i64_at(&crb, crow_dtype, crow_off + row)?;
        let end = read_i64_at(&crb, crow_dtype, crow_off + row + 1)?;
        if start < 0
            || end < start
            || (end as usize) > nnz
            || (row == 0 && start != 0)
            || (row + 1 == m && (end as usize) != nnz)
        {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid row slice [{start}..{end}) at row {row} for nnz={nnz}"
            )));
        }
        for p in (start as usize)..(end as usize) {
            let c = read_i64_at(&clb, col_dtype, col_off + p)?;
            if c < 0 || (c as usize) >= k {
                return Err(FireError::OutOfBounds(format!(
                    "csr_spmm: column index {c} out of bounds for k={k}"
                )));
            }
        }
        for col_j in 0..n {
            let mut acc = 0.0f32;
            for p in (start as usize)..(end as usize) {
                let c = read_i64_at(&clb, col_dtype, col_off + p)? as usize;
                let av = read_float_at(&vb, dtype, val_off + p)?;
                let bv = read_float_at(&rb, dtype, rhs_off + c * rhs_sr + col_j * rhs_sc)?;
                acc += av * bv;
            }
            write_float_at(&mut ob, dtype, row * n + col_j, acc)?;
        }
    }
    if n > 0 {
        out_buf.write_from_host_bytes(&ob)?;
    }
    Ok(())
}
