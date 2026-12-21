//! Host-RAM mock elementwise, GEMM, softmax, normalization, reduction, special, bitwise,
//! and masked-reduction kernels.

use super::{
    binary_from_code, load_float_elem, read_f32_le, store_float_elem, unary_from_code,
    write_f32_le, write_i32_le,
};
use crate::cpu::elementwise::{apply_binary_f32, apply_unary_f32, erf_f64, erfc_f64};
use crate::cpu::special_ops::{
    bessel_j0_f64, bessel_j1_f64, digamma_f64, i0_f64, i1_f64, lgamma_f64, ndtr_f64,
};

pub(crate) fn eval_unary(
    x: &[u8],
    out: &mut [u8],
    x_off: usize,
    n: usize,
    op_code: u32,
    dtype_code: i32,
) {
    let Some(op) = unary_from_code(op_code) else {
        return;
    };
    for i in 0..n {
        let v = load_float_elem(x, x_off + i, dtype_code);
        store_float_elem(out, i, dtype_code, apply_unary_f32(op, v));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_binary_dense(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    a_off: usize,
    b_off: usize,
    n: usize,
    op_code: u32,
    dtype_code: i32,
) {
    let Some(op) = binary_from_code(op_code) else {
        return;
    };
    for i in 0..n {
        let av = load_float_elem(a, a_off + i, dtype_code);
        let bv = load_float_elem(b, b_off + i, dtype_code);
        store_float_elem(out, i, dtype_code, apply_binary_f32(op, av, bv));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_matmul_tiled(
    a: &[u8],
    b: &[u8],
    c: &mut [u8],
    a_off: usize,
    b_off: usize,
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    dtype_code: i32,
) {
    for bi in 0..batch {
        let ab = a_off + bi * m * k;
        let bb = b_off + bi * k * n;
        let cb = bi * m * n;
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0.0f32;
                for p in 0..k {
                    acc += load_float_elem(a, ab + r * k + p, dtype_code)
                        * load_float_elem(b, bb + p * n + col, dtype_code);
                }
                store_float_elem(c, cb + r * n + col, dtype_code, acc);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_sgemm_row_major(
    a_row: &[u8],
    b_row: &[u8],
    c_row: &mut [u8],
    m: usize,
    n: usize,
    k: usize,
    lda: usize,
    ldb: usize,
    ldc: usize,
    alpha: f32,
    beta: f32,
) {
    for r in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += read_f32_le(a_row, r * ldb + p) * read_f32_le(b_row, p * lda + col);
            }
            let out_val = if beta == 0.0 {
                alpha * acc
            } else {
                alpha * acc + beta * read_f32_le(c_row, r * ldc + col)
            };
            write_f32_le(c_row, r * ldc + col, out_val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_softmax(
    x: &[u8],
    out: &mut [u8],
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    log_mode: bool,
    dtype_code: i32,
) {
    if axis == 0 {
        return;
    }
    for o in 0..outer {
        for i in 0..inner {
            let base = o * axis * inner + i;
            let mut max_v = load_float_elem(x, x_off + base, dtype_code);
            for a in 1..axis {
                let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                if v.is_nan() || (!max_v.is_nan() && v > max_v) {
                    max_v = v;
                }
            }
            let mut sum_exp = 0.0f32;
            for a in 0..axis {
                let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                sum_exp += (v - max_v).exp();
            }
            if log_mode {
                let lse = sum_exp.ln();
                for a in 0..axis {
                    let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                    store_float_elem(out, base + a * inner, dtype_code, (v - max_v) - lse);
                }
            } else {
                let inv = 1.0f32 / sum_exp;
                for a in 0..axis {
                    let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                    store_float_elem(out, base + a * inner, dtype_code, (v - max_v).exp() * inv);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_rms_norm(
    x: &[u8],
    w: Option<&[u8]>,
    out: &mut [u8],
    x_off: usize,
    w_off: usize,
    rows: usize,
    dim: usize,
    eps: f32,
    dtype_code: i32,
) {
    if dim == 0 {
        return;
    }
    for r in 0..rows {
        let base = r * dim;
        let mut sum_sq = 0.0f32;
        for d in 0..dim {
            let v = load_float_elem(x, x_off + base + d, dtype_code);
            sum_sq += v * v;
        }
        let inv_rms = 1.0f32 / (sum_sq / (dim as f32) + eps).sqrt();
        for d in 0..dim {
            let v = load_float_elem(x, x_off + base + d, dtype_code);
            let wv = w.map_or(1.0f32, |wb| load_float_elem(wb, w_off + d, dtype_code));
            store_float_elem(out, base + d, dtype_code, v * inv_rms * wv);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_layer_norm(
    x: &[u8],
    w: Option<&[u8]>,
    b: Option<&[u8]>,
    out: &mut [u8],
    mut mean_out: Option<&mut [u8]>,
    mut rstd_out: Option<&mut [u8]>,
    x_off: usize,
    w_off: usize,
    b_off: usize,
    rows: usize,
    dim: usize,
    eps: f32,
    dtype_code: i32,
) {
    if dim == 0 {
        return;
    }
    for r in 0..rows {
        let base = r * dim;
        let mut mean = 0.0f32;
        let mut m2 = 0.0f32;
        for d in 0..dim {
            let v = load_float_elem(x, x_off + base + d, dtype_code);
            let delta = v - mean;
            mean += delta / ((d + 1) as f32);
            m2 += delta * (v - mean);
        }
        let rstd = 1.0f32 / (m2 / (dim as f32) + eps).sqrt();
        if let Some(ref mut mb) = mean_out {
            write_f32_le(mb, r, mean);
        }
        if let Some(ref mut rb) = rstd_out {
            write_f32_le(rb, r, rstd);
        }
        for d in 0..dim {
            let v = load_float_elem(x, x_off + base + d, dtype_code);
            let mut y = (v - mean) * rstd;
            if let Some(wb) = w {
                y *= load_float_elem(wb, w_off + d, dtype_code);
            }
            if let Some(bb) = b {
                y += load_float_elem(bb, b_off + d, dtype_code);
            }
            store_float_elem(out, base + d, dtype_code, y);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_reduce_axis(
    x: &[u8],
    out: &mut [u8],
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    op_code: u32,
    dtype_code: i32,
) {
    for o in 0..outer {
        for i in 0..inner {
            let slice = o * inner + i;
            if axis == 0 {
                let empty = match op_code {
                    1 | 2 => f32::NAN,
                    3 => f32::NEG_INFINITY,
                    4 => f32::INFINITY,
                    _ => 0.0,
                };
                store_float_elem(out, slice, dtype_code, empty);
                continue;
            }
            let base = o * axis * inner + i;
            let res = match op_code {
                0 | 1 | 5 => {
                    let mut acc = 0.0f32;
                    for a in 0..axis {
                        let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                        acc += if op_code == 5 { v * v } else { v };
                    }
                    if op_code == 1 {
                        acc / (axis as f32)
                    } else {
                        acc
                    }
                }
                2 => {
                    let mut mean = 0.0f32;
                    let mut m2 = 0.0f32;
                    for a in 0..axis {
                        let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                        let delta = v - mean;
                        mean += delta / ((a + 1) as f32);
                        m2 += delta * (v - mean);
                    }
                    m2 / (axis as f32)
                }
                3 => {
                    let mut best = load_float_elem(x, x_off + base, dtype_code);
                    for a in 1..axis {
                        let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                        if v.is_nan() || (!best.is_nan() && v > best) {
                            best = v;
                        }
                    }
                    best
                }
                _ => {
                    let mut best = load_float_elem(x, x_off + base, dtype_code);
                    for a in 1..axis {
                        let v = load_float_elem(x, x_off + base + a * inner, dtype_code);
                        if v.is_nan() || (!best.is_nan() && v < best) {
                            best = v;
                        }
                    }
                    best
                }
            };
            store_float_elem(out, slice, dtype_code, res);
        }
    }
}

pub(crate) fn eval_cuda_special_unary(
    x: &[u8],
    out: &mut [u8],
    x_off: usize,
    n: usize,
    op_code: u32,
    param: f32,
    dtype_code: i32,
) {
    for i in 0..n {
        let v = load_float_elem(x, x_off + i, dtype_code);
        let v64 = f64::from(v);
        let r = match op_code {
            0 => erf_f64(v64) as f32,
            1 => erfc_f64(v64) as f32,
            3 => v.exp2(),
            4 => v.log2(),
            5 => v.log10(),
            6 => v.exp_m1(),
            7 => v.ln_1p(),
            8 => lgamma_f64(v64) as f32,
            9 => digamma_f64(v64) as f32,
            10 => {
                let z = if param >= 0.0 && !v.is_nan() {
                    v.clamp(param, 1.0 - param)
                } else {
                    v
                };
                (z / (1.0 - z)).ln()
            }
            11 => (1.0 / (1.0 + (-v64).exp())) as f32,
            12 => {
                if v == 0.0 {
                    1.0
                } else {
                    let px = std::f64::consts::PI * v64;
                    (px.sin() / px) as f32
                }
            }
            13 => ndtr_f64(v64) as f32,
            15 => bessel_j0_f64(v64) as f32,
            16 => bessel_j1_f64(v64) as f32,
            17 => i0_f64(v64) as f32,
            18 => i1_f64(v64) as f32,
            19 => {
                if v.is_nan() {
                    v
                } else if v > 0.0 {
                    -v * v.ln()
                } else if v == 0.0 {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            }
            _ => v,
        };
        store_float_elem(out, i, dtype_code, r);
    }
}

pub(crate) fn eval_rocm_special_unary(
    x: &[u8],
    out: &mut [u8],
    n: usize,
    op_code: u32,
    dtype_code: i32,
) {
    for i in 0..n {
        let v = load_float_elem(x, i, dtype_code);
        let v64 = f64::from(v);
        let r = match op_code {
            0 => lgamma_f64(v64) as f32,
            1 => digamma_f64(v64) as f32,
            2 => erf_f64(v64) as f32,
            3 => erfc_f64(v64) as f32,
            4 => ndtr_f64(v64) as f32,
            5 => i0_f64(v64) as f32,
            6 => {
                let px = std::f64::consts::PI * v64;
                if px.abs() < 1.0e-6 {
                    1.0
                } else {
                    (px.sin() / px) as f32
                }
            }
            7 => {
                if v.is_nan() {
                    v
                } else if v > 0.0 {
                    -v * v.ln()
                } else if v == 0.0 {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            }
            8 => (v / (1.0 - v)).ln(),
            9 => v.exp2(),
            10 => v.log2(),
            11 => v.log10(),
            12 => v.tan(),
            13 => v.asinh(),
            14 => v.acosh(),
            15 => v.atanh(),
            16 => v.cbrt(),
            _ => v,
        };
        store_float_elem(out, i, dtype_code, r);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cuda_special_binary(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    a_off: usize,
    b_off: usize,
    n: usize,
    op_code: u32,
    dtype_code: i32,
) {
    for i in 0..n {
        let x = load_float_elem(a, a_off + i, dtype_code);
        let y = load_float_elem(b, b_off + i, dtype_code);
        let r = match op_code {
            0 => {
                if x == 0.0 && !y.is_nan() {
                    0.0
                } else {
                    x * y.ln()
                }
            }
            1 => {
                if x == 0.0 && !y.is_nan() {
                    0.0
                } else {
                    x * y.ln_1p()
                }
            }
            2 => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    let hi = x.max(y);
                    let lo = x.min(y);
                    if hi.is_infinite() {
                        hi
                    } else {
                        hi + (lo - hi).exp().ln_1p()
                    }
                }
            }
            3 => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    let hi = x.max(y);
                    let lo = x.min(y);
                    if hi.is_infinite() {
                        hi
                    } else {
                        hi + (1.0 + (lo - hi).exp2()).log2()
                    }
                }
            }
            4 => x.hypot(y),
            5 => x.atan2(y),
            6 => x.powf(y),
            8 => x.copysign(y),
            9 => x % y,
            _ => x + y,
        };
        store_float_elem(out, i, dtype_code, r);
    }
}

pub(crate) fn eval_rocm_special_binary(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    n: usize,
    op_code: u32,
    dtype_code: i32,
) {
    for i in 0..n {
        let x = load_float_elem(a, i, dtype_code);
        let y = load_float_elem(b, i, dtype_code);
        let r = match op_code {
            0 => x.atan2(y),
            1 => x.hypot(y),
            2 => x.powf(y),
            3 => x.copysign(y),
            4 => x % y,
            5 => {
                let q = (x / y).round_ties_even();
                x - q * y
            }
            6 => {
                if x == 0.0 && !y.is_nan() {
                    0.0
                } else {
                    x * y.ln()
                }
            }
            7 => {
                if x == 0.0 && !y.is_nan() {
                    0.0
                } else {
                    x * y.ln_1p()
                }
            }
            8 => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    let hi = x.max(y);
                    let lo = x.min(y);
                    if hi.is_infinite() {
                        hi
                    } else {
                        hi + (lo - hi).exp().ln_1p()
                    }
                }
            }
            9 => {
                if x.is_nan() || y.is_nan() {
                    f32::NAN
                } else {
                    let hi = x.max(y);
                    let lo = x.min(y);
                    if hi.is_infinite() {
                        hi
                    } else {
                        hi + (1.0 + (lo - hi).exp2()).log2()
                    }
                }
            }
            _ => x + y,
        };
        store_float_elem(out, i, dtype_code, r);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_bitwise_int(
    a: &[u8],
    b: Option<&[u8]>,
    out: &mut [u8],
    a_off: usize,
    b_off: usize,
    n: usize,
    op_code: u32,
    int_dtype_code: i32,
) {
    for i in 0..n {
        match int_dtype_code {
            0 => {
                let s_a = (a_off + i) * 4;
                let s_b = (b_off + i) * 4;
                let av = a
                    .get(s_a..s_a + 4)
                    .map_or(0, |sl| i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]));
                let bv = b
                    .and_then(|bb| bb.get(s_b..s_b + 4))
                    .map_or(0, |sl| i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]));
                let r = match op_code {
                    0 => av & bv,
                    1 => av | bv,
                    2 => av ^ bv,
                    3 => !av,
                    4 => {
                        let sh = bv as u32;
                        if sh < 32 {
                            ((av as u32) << sh) as i32
                        } else {
                            0
                        }
                    }
                    _ => {
                        let sh = bv as u32;
                        if sh < 32 {
                            av >> sh
                        } else if av < 0 {
                            -1
                        } else {
                            0
                        }
                    }
                };
                write_i32_le(out, i, r);
            }
            1 => {
                let s_a = (a_off + i) * 8;
                let s_b = (b_off + i) * 8;
                let av = a.get(s_a..s_a + 8).map_or(0i64, |sl| {
                    i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
                });
                let bv = b.and_then(|bb| bb.get(s_b..s_b + 8)).map_or(0i64, |sl| {
                    i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
                });
                let r = match op_code {
                    0 => av & bv,
                    1 => av | bv,
                    2 => av ^ bv,
                    3 => !av,
                    4 => {
                        if (0..64).contains(&bv) {
                            ((av as u64) << (bv as u32)) as i64
                        } else {
                            0
                        }
                    }
                    5 => {
                        if (0..64).contains(&bv) {
                            av >> (bv as u32)
                        } else if av < 0 {
                            -1
                        } else {
                            0
                        }
                    }
                    6 => {
                        if (0..64).contains(&bv) {
                            ((av as u64) >> (bv as u32)) as i64
                        } else {
                            0
                        }
                    }
                    _ => av,
                };
                let s_o = i * 8;
                if let Some(dst) = out.get_mut(s_o..s_o + 8) {
                    dst.copy_from_slice(&r.to_le_bytes());
                }
            }
            2 => {
                let av = a.get(a_off + i).copied().unwrap_or(0) as i8;
                let bv = b.and_then(|bb| bb.get(b_off + i)).copied().unwrap_or(0) as i8;
                let r = match op_code {
                    0 => av & bv,
                    1 => av | bv,
                    2 => av ^ bv,
                    3 => !av,
                    4 => {
                        let sh = u32::from(bv as u8);
                        if sh < 8 {
                            ((av as u8) << sh) as i8
                        } else {
                            0
                        }
                    }
                    _ => {
                        let sh = u32::from(bv as u8);
                        if sh < 8 {
                            av >> sh
                        } else if av < 0 {
                            -1
                        } else {
                            0
                        }
                    }
                };
                if let Some(dst) = out.get_mut(i) {
                    *dst = r as u8;
                }
            }
            3 => {
                let av = a.get(a_off + i).copied().unwrap_or(0);
                let bv = b.and_then(|bb| bb.get(b_off + i)).copied().unwrap_or(0);
                let r = match op_code {
                    0 => av & bv,
                    1 => av | bv,
                    2 => av ^ bv,
                    3 => !av,
                    4 => {
                        let sh = u32::from(bv);
                        if sh < 8 {
                            av << sh
                        } else {
                            0
                        }
                    }
                    _ => {
                        let sh = u32::from(bv);
                        if sh < 8 {
                            av >> sh
                        } else {
                            0
                        }
                    }
                };
                if let Some(dst) = out.get_mut(i) {
                    *dst = r;
                }
            }
            _ => {
                let av = u8::from(a.get(a_off + i).copied().unwrap_or(0) != 0);
                let bv = u8::from(b.and_then(|bb| bb.get(b_off + i)).copied().unwrap_or(0) != 0);
                let r = match op_code {
                    0 => av & bv,
                    1 => av | bv,
                    2 => av ^ bv,
                    3 => u8::from(av == 0),
                    _ => 0,
                };
                if let Some(dst) = out.get_mut(i) {
                    *dst = r;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_searchsorted(
    sorted: &[u8],
    values: &[u8],
    out: &mut [u8],
    sorted_off: usize,
    values_off: usize,
    num_rows: usize,
    sorted_rows: usize,
    sorted_len: usize,
    values_per_row: usize,
    right: bool,
    dtype_code: i32,
) {
    let total = num_rows.saturating_mul(values_per_row);
    if values_per_row == 0 {
        return;
    }
    for gid in 0..total {
        let row = gid / values_per_row;
        let s_row = if sorted_rows == 1 { 0 } else { row };
        let s_base = sorted_off + s_row * sorted_len;
        let q = load_float_elem(values, values_off + gid, dtype_code);
        if q.is_nan() {
            write_i32_le(out, gid, sorted_len as i32);
            continue;
        }
        let mut lo = 0usize;
        let mut hi = sorted_len;
        while lo < hi {
            let mid = lo + ((hi - lo) >> 1);
            let sv = load_float_elem(sorted, s_base + mid, dtype_code);
            let go_right = if right { sv <= q } else { sv < q };
            if go_right {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        write_i32_le(out, gid, lo as i32);
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_masked_reduce(
    x: &[u8],
    mask: &[u8],
    out: &mut [u8],
    x_off: usize,
    m_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    op_code: u32,
    is_rocm_opcodes: bool,
    dtype_code: i32,
) {
    for o in 0..outer {
        for i in 0..inner {
            let slice = o * inner + i;
            let base = o * axis * inner + i;
            let mut count = 0usize;
            let mut sum = 0.0f32;
            let mut prod = 1.0f32;
            let mut mean = 0.0f32;
            let mut m2 = 0.0f32;
            let mut best_max = f32::NEG_INFINITY;
            let mut best_min = f32::INFINITY;
            for a in 0..axis {
                let pos = base + a * inner;
                if mask.get(m_off + pos).copied().unwrap_or(0) == 0 {
                    continue;
                }
                let v = load_float_elem(x, x_off + pos, dtype_code);
                count += 1;
                sum += v;
                prod *= v;
                let delta = v - mean;
                mean += delta / (count as f32);
                m2 += delta * (v - mean);
                if count == 1 {
                    best_max = v;
                    best_min = v;
                } else {
                    if v.is_nan() || (!best_max.is_nan() && v > best_max) {
                        best_max = v;
                    }
                    if v.is_nan() || (!best_min.is_nan() && v < best_min) {
                        best_min = v;
                    }
                }
            }
            let res = if is_rocm_opcodes {
                match op_code {
                    0 => sum,
                    1 => {
                        if count > 0 {
                            sum / (count as f32)
                        } else {
                            f32::NAN
                        }
                    }
                    2 => {
                        if count > 0 {
                            best_max
                        } else {
                            f32::NEG_INFINITY
                        }
                    }
                    _ => {
                        if count > 0 {
                            best_min
                        } else {
                            f32::INFINITY
                        }
                    }
                }
            } else {
                match op_code {
                    0 => sum,
                    1 => {
                        if count > 0 {
                            sum / (count as f32)
                        } else {
                            f32::NAN
                        }
                    }
                    2 => {
                        if count > 0 {
                            m2 / (count as f32)
                        } else {
                            f32::NAN
                        }
                    }
                    3 => {
                        if count > 0 {
                            best_max
                        } else {
                            f32::NEG_INFINITY
                        }
                    }
                    4 => {
                        if count > 0 {
                            best_min
                        } else {
                            f32::INFINITY
                        }
                    }
                    _ => prod,
                }
            };
            store_float_elem(out, slice, dtype_code, res);
        }
    }
}
