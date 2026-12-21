//! Host-RAM mock quantized linear, fake-quantize, pairwise distance, and 17-dtype
//! cast/copy/indexing/reduction kernels.

use fire_types::DType;

use super::{load_float_elem, read_f32_le, store_float_elem, write_f32_le, write_i32_le};
use crate::cpu::quant_adv::NF4_CODEBOOK;

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int4_linear(
    x: &[u8],
    w_packed: &[u8],
    scales: &[u8],
    zeros_u8: Option<&[u8]>,
    zeros_f32: Option<&[u8]>,
    bias: Option<&[u8]>,
    out: &mut [u8],
    x_off: usize,
    w_off: usize,
    s_off: usize,
    z_off: usize,
    b_off: usize,
    m: usize,
    out_features: usize,
    in_features: usize,
    packed_cols: usize,
    group_size: usize,
    num_groups: usize,
    dtype_code: i32,
) {
    if group_size == 0 {
        return;
    }
    for row in 0..m {
        let x_base = x_off + row * in_features;
        for o in 0..out_features {
            let w_row = w_off + o * packed_cols;
            let g_row = o * num_groups;
            let mut acc = 0.0f32;
            for k in 0..in_features {
                let byte = w_packed.get(w_row + (k >> 1)).copied().unwrap_or(0);
                let nibble = if (k & 1) == 0 {
                    byte & 0x0F
                } else {
                    (byte >> 4) & 0x0F
                };
                let g_idx = g_row + (k / group_size);
                let sc = read_f32_le(scales, s_off + g_idx);
                let zp = if let Some(zb) = zeros_u8 {
                    f32::from(zb.get(z_off + g_idx).copied().unwrap_or(8))
                } else if let Some(zf) = zeros_f32 {
                    read_f32_le(zf, z_off + g_idx)
                } else {
                    8.0f32
                };
                let w_hat = (f32::from(nibble) - zp) * sc;
                acc += load_float_elem(x, x_base + k, dtype_code) * w_hat;
            }
            if let Some(bb) = bias {
                acc += load_float_elem(bb, b_off + o, dtype_code);
            }
            store_float_elem(out, row * out_features + o, dtype_code, acc);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_nf4_linear(
    x: &[u8],
    w_packed: &[u8],
    absmax: &[u8],
    dq_scales: Option<&[u8]>,
    bias: Option<&[u8]>,
    out: &mut [u8],
    x_off: usize,
    w_off: usize,
    abs_off: usize,
    dq_off: usize,
    b_off: usize,
    m: usize,
    out_features: usize,
    in_features: usize,
    block_size: usize,
    dq_block_size: usize,
    per_row_layout: bool,
    dtype_code: i32,
) {
    if block_size == 0 || (dq_scales.is_some() && dq_block_size == 0) {
        return;
    }
    let packed_k = in_features.div_ceil(2);
    let groups_per_row = in_features.div_ceil(block_size);
    for row in 0..m {
        let x_base = x_off + row * in_features;
        for o in 0..out_features {
            let mut acc = 0.0f32;
            for k in 0..in_features {
                let (nibble, s) = if per_row_layout {
                    let byte = w_packed
                        .get(w_off + o * packed_k + (k >> 1))
                        .copied()
                        .unwrap_or(0);
                    let nib = if (k & 1) == 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    };
                    let sc = read_f32_le(absmax, abs_off + o * groups_per_row + (k / block_size));
                    (nib, sc)
                } else {
                    let flat = o * in_features + k;
                    let byte = w_packed.get(w_off + (flat >> 1)).copied().unwrap_or(0);
                    let nib = if (flat & 1) == 0 {
                        byte & 0x0F
                    } else {
                        (byte >> 4) & 0x0F
                    };
                    let blk = flat / block_size;
                    let sc = if let Some(dq) = dq_scales {
                        let q_abs = f32::from(absmax.get(abs_off + blk).copied().unwrap_or(0));
                        q_abs * read_f32_le(dq, dq_off + (blk / dq_block_size))
                    } else {
                        read_f32_le(absmax, abs_off + blk)
                    };
                    (nib, sc)
                };
                let w_hat = NF4_CODEBOOK[(nibble & 0x0F) as usize] * s;
                acc += load_float_elem(x, x_base + k, dtype_code) * w_hat;
            }
            if let Some(bb) = bias {
                acc += load_float_elem(bb, b_off + o, dtype_code);
            }
            store_float_elem(out, row * out_features + o, dtype_code, acc);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_fake_quantize_per_tensor(
    x: &[u8],
    out: &mut [u8],
    mut mask_out: Option<&mut [u8]>,
    x_off: usize,
    n: usize,
    scale: f32,
    zero_point: i32,
    quant_min: i32,
    quant_max: i32,
    dtype_code: i32,
) {
    let qmin = quant_min as f32;
    let qmax = quant_max as f32;
    let zp = zero_point as f32;
    for i in 0..n {
        let v = load_float_elem(x, x_off + i, dtype_code);
        let q = (v / scale).round_ties_even() + zp;
        let in_range = u8::from(q >= qmin && q <= qmax);
        let qc = q.clamp(qmin, qmax);
        let dq = (qc - zp) * scale;
        store_float_elem(out, i, dtype_code, dq);
        if let Some(ref mut mb) = mask_out {
            if let Some(slot) = mb.get_mut(i) {
                *slot = in_range;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cdist(
    x1: &[u8],
    x2: &[u8],
    out: &mut [u8],
    x1_off: usize,
    x2_off: usize,
    batch: usize,
    n1: usize,
    n2: usize,
    d: usize,
    p: f32,
    dtype_code: i32,
) {
    for b in 0..batch {
        for i in 0..n1 {
            let r1 = x1_off + (b * n1 + i) * d;
            for j in 0..n2 {
                let r2 = x2_off + (b * n2 + j) * d;
                let dist = if p == 0.0 {
                    let mut cnt = 0.0f32;
                    for k in 0..d {
                        let diff = (load_float_elem(x1, r1 + k, dtype_code)
                            - load_float_elem(x2, r2 + k, dtype_code))
                        .abs();
                        if diff.is_nan() {
                            cnt = diff;
                            break;
                        }
                        if diff != 0.0 {
                            cnt += 1.0;
                        }
                    }
                    cnt
                } else if p == 1.0 {
                    let mut acc = 0.0f32;
                    for k in 0..d {
                        acc += (load_float_elem(x1, r1 + k, dtype_code)
                            - load_float_elem(x2, r2 + k, dtype_code))
                        .abs();
                    }
                    acc
                } else if p.is_infinite() && p > 0.0 {
                    let mut best = 0.0f32;
                    for k in 0..d {
                        let diff = (load_float_elem(x1, r1 + k, dtype_code)
                            - load_float_elem(x2, r2 + k, dtype_code))
                        .abs();
                        if diff.is_nan() || (!best.is_nan() && diff > best) {
                            best = diff;
                        }
                    }
                    best
                } else {
                    let mut max_abs = 0.0f32;
                    let mut has_nan = false;
                    for k in 0..d {
                        let diff = (load_float_elem(x1, r1 + k, dtype_code)
                            - load_float_elem(x2, r2 + k, dtype_code))
                        .abs();
                        if diff.is_nan() {
                            has_nan = true;
                            break;
                        }
                        if diff > max_abs {
                            max_abs = diff;
                        }
                    }
                    if has_nan {
                        f32::NAN
                    } else if max_abs == 0.0 || max_abs.is_infinite() {
                        max_abs
                    } else if p == 2.0 {
                        let mut acc = 0.0f32;
                        for k in 0..d {
                            let sc = (load_float_elem(x1, r1 + k, dtype_code)
                                - load_float_elem(x2, r2 + k, dtype_code))
                            .abs()
                                / max_abs;
                            acc += sc * sc;
                        }
                        max_abs * acc.sqrt()
                    } else {
                        let mut acc = 0.0f32;
                        for k in 0..d {
                            let sc = (load_float_elem(x1, r1 + k, dtype_code)
                                - load_float_elem(x2, r2 + k, dtype_code))
                            .abs()
                                / max_abs;
                            acc += sc.powf(p);
                        }
                        max_abs * acc.powf(1.0 / p)
                    }
                };
                store_float_elem(out, (b * n1 + i) * n2 + j, dtype_code, dist);
            }
        }
    }
}

#[inline]
pub(crate) fn dtype17_elem_bytes(dt: i32) -> usize {
    DType::from_u8(dt as u8).map_or(1, DType::byte_size)
}

#[inline]
fn dt17_is_float(dt: i32) -> bool {
    matches!(dt, 0 | 1 | 2 | 8 | 9 | 10)
}

#[inline]
fn dt17_is_complex(dt: i32) -> bool {
    matches!(dt, 11 | 12)
}

#[inline]
fn dt17_is_unsigned(dt: i32) -> bool {
    matches!(dt, 5 | 14 | 15 | 16)
}

#[inline]
fn dt17_load_real_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
    match dt {
        0 => f64::from(read_f32_le(buf, idx)),
        1 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2).map_or(0.0, |b| {
                f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
            })
        }
        2 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2).map_or(0.0, |b| {
                f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]])))
            })
        }
        3 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0.0, |b| {
                f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        4 => buf.get(idx).map_or(0.0, |&b| f64::from(b as i8)),
        5 => buf.get(idx).map_or(0.0, |&b| f64::from(b)),
        6 => buf
            .get(idx)
            .map_or(0.0, |&b| if b != 0 { 1.0 } else { 0.0 }),
        7 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0.0, |b| {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
            })
        }
        8 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0.0, |b| {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        9 => buf
            .get(idx)
            .map_or(0.0, |&b| f64::from(DType::f8e4m3fn_bits_to_f32(b))),
        10 => buf
            .get(idx)
            .map_or(0.0, |&b| f64::from(DType::f8e5m2_bits_to_f32(b))),
        11 => f64::from(read_f32_le(buf, idx.saturating_mul(2))),
        12 => {
            let s = idx.saturating_mul(16);
            buf.get(s..s + 8).map_or(0.0, |b| {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        13 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0.0, |b| f64::from(i16::from_le_bytes([b[0], b[1]])))
        }
        14 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0.0, |b| f64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        15 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0.0, |b| {
                f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        16 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0.0, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
            })
        }
        _ => 0.0,
    }
}

#[inline]
fn dt17_load_imag_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
    match dt {
        11 => f64::from(read_f32_le(buf, idx.saturating_mul(2).saturating_add(1))),
        12 => {
            let s = idx.saturating_mul(16).saturating_add(8);
            buf.get(s..s + 8).map_or(0.0, |b| {
                f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        _ => 0.0,
    }
}

#[inline]
fn dt17_load_i64(buf: &[u8], idx: usize, dt: i32) -> i64 {
    match dt {
        3 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        4 => buf.get(idx).map_or(0, |&b| i64::from(b as i8)),
        5 => buf.get(idx).map_or(0, |&b| i64::from(b)),
        6 => buf.get(idx).map_or(0, |&b| i64::from(b != 0)),
        7 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        13 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| i64::from(i16::from_le_bytes([b[0], b[1]])))
        }
        14 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| i64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        15 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                i64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        16 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as i64
            })
        }
        _ => dt17_load_real_f64(buf, idx, dt) as i64,
    }
}

#[inline]
fn dt17_load_u64(buf: &[u8], idx: usize, dt: i32) -> u64 {
    match dt {
        3 => dt17_load_i64(buf, idx, dt) as u64,
        4 => dt17_load_i64(buf, idx, dt) as u64,
        5 => buf.get(idx).map_or(0, |&b| u64::from(b)),
        6 => buf.get(idx).map_or(0, |&b| u64::from(b != 0)),
        7 => dt17_load_i64(buf, idx, dt) as u64,
        13 => dt17_load_i64(buf, idx, dt) as u64,
        14 => {
            let s = idx.saturating_mul(2);
            buf.get(s..s + 2)
                .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        15 => {
            let s = idx.saturating_mul(4);
            buf.get(s..s + 4).map_or(0, |b| {
                u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            })
        }
        16 => {
            let s = idx.saturating_mul(8);
            buf.get(s..s + 8).map_or(0, |b| {
                u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
            })
        }
        _ => dt17_load_real_f64(buf, idx, dt) as u64,
    }
}

#[inline]
fn dt17_store_complex(buf: &mut [u8], idx: usize, dt: i32, re: f64, im: f64) {
    match dt {
        11 => {
            write_f32_le(buf, idx.saturating_mul(2), re as f32);
            write_f32_le(buf, idx.saturating_mul(2).saturating_add(1), im as f32);
        }
        12 => {
            let s = idx.saturating_mul(16);
            if let Some(dst) = buf.get_mut(s..s + 16) {
                dst[0..8].copy_from_slice(&re.to_le_bytes());
                dst[8..16].copy_from_slice(&im.to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline]
fn dt17_store_from_f64(buf: &mut [u8], idx: usize, dt: i32, v: f64) {
    match dt {
        0 => write_f32_le(buf, idx, v as f32),
        1 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes());
            }
        }
        2 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes());
            }
        }
        3 => write_i32_le(buf, idx, v as i32),
        4 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = v as u8;
            }
        }
        6 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = u8::from(v != 0.0);
            }
        }
        7 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&(v as i64).to_le_bytes());
            }
        }
        8 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        9 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = DType::f32_to_f8e4m3fn_bits(v as f32);
            }
        }
        10 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = DType::f32_to_f8e5m2_bits(v as f32);
            }
        }
        11 => dt17_store_complex(buf, idx, 11, v, 0.0),
        12 => dt17_store_complex(buf, idx, 12, v, 0.0),
        13 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&(v as u64).to_le_bytes());
            }
        }
        _ => {}
    }
}

#[inline]
fn dt17_store_from_i64(buf: &mut [u8], idx: usize, dt: i32, v: i64) {
    match dt {
        3 => write_i32_le(buf, idx, v as i32),
        4 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = v as u8;
            }
        }
        6 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = u8::from(v != 0);
            }
        }
        7 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        13 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&(v as u64).to_le_bytes());
            }
        }
        _ => dt17_store_from_f64(buf, idx, dt, v as f64),
    }
}

#[inline]
fn dt17_store_from_u64(buf: &mut [u8], idx: usize, dt: i32, v: u64) {
    match dt {
        3 => write_i32_le(buf, idx, v as i32),
        4 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = v as u8;
            }
        }
        6 => {
            if let Some(dst) = buf.get_mut(idx) {
                *dst = u8::from(v != 0);
            }
        }
        7 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&(v as i64).to_le_bytes());
            }
        }
        13 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            let s = idx.saturating_mul(2);
            if let Some(dst) = buf.get_mut(s..s + 2) {
                dst.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            let s = idx.saturating_mul(4);
            if let Some(dst) = buf.get_mut(s..s + 4) {
                dst.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            let s = idx.saturating_mul(8);
            if let Some(dst) = buf.get_mut(s..s + 8) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ => dt17_store_from_f64(buf, idx, dt, v as f64),
    }
}

#[inline]
fn read_meta_u64(meta: &[u8], idx: usize) -> usize {
    let s = idx.saturating_mul(8);
    meta.get(s..s + 8).map_or(0, |b| {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as usize
    })
}

#[inline]
fn strided_elem_idx(meta: &[u8], rank: usize, src_off: usize, gid: usize) -> usize {
    if rank == 0 {
        return src_off;
    }
    let mut rem = gid;
    let mut s_idx = src_off;
    for d in (0..rank).rev() {
        let dim_d = read_meta_u64(meta, d).max(1);
        let coord = rem % dim_d;
        rem /= dim_d;
        let stride_d = read_meta_u64(meta, rank + d);
        s_idx = s_idx.saturating_add(coord.saturating_mul(stride_d));
    }
    s_idx
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_cast_dtype17(
    src: &[u8],
    dst: &mut [u8],
    meta: Option<&[u8]>,
    src_off: usize,
    n: usize,
    rank: usize,
    is_contig: bool,
    src_dt: i32,
    dst_dt: i32,
) {
    for gid in 0..n {
        let s_idx = if is_contig {
            src_off.saturating_add(gid)
        } else {
            strided_elem_idx(meta.unwrap_or(&[]), rank, src_off, gid)
        };
        if dt17_is_complex(src_dt) {
            let re = dt17_load_real_f64(src, s_idx, src_dt);
            let im = dt17_load_imag_f64(src, s_idx, src_dt);
            if dt17_is_complex(dst_dt) {
                dt17_store_complex(dst, gid, dst_dt, re, im);
            } else if dst_dt == 6 {
                if let Some(slot) = dst.get_mut(gid) {
                    *slot = u8::from(re != 0.0 || im != 0.0);
                }
            } else {
                dt17_store_from_f64(dst, gid, dst_dt, re);
            }
        } else if dt17_is_float(src_dt) {
            let v = dt17_load_real_f64(src, s_idx, src_dt);
            dt17_store_from_f64(dst, gid, dst_dt, v);
        } else if dt17_is_unsigned(src_dt) {
            let v = dt17_load_u64(src, s_idx, src_dt);
            dt17_store_from_u64(dst, gid, dst_dt, v);
        } else {
            let v = dt17_load_i64(src, s_idx, src_dt);
            dt17_store_from_i64(dst, gid, dst_dt, v);
        }
    }
}

pub(crate) fn eval_contiguous_copy17(
    src: &[u8],
    dst: &mut [u8],
    meta: Option<&[u8]>,
    src_off: usize,
    n: usize,
    rank: usize,
    elem_bytes: usize,
) {
    let m = meta.unwrap_or(&[]);
    for gid in 0..n {
        let s_idx = strided_elem_idx(m, rank, src_off, gid);
        let sb = s_idx.saturating_mul(elem_bytes);
        let db = gid.saturating_mul(elem_bytes);
        if let (Some(src_sl), Some(dst_sl)) = (
            src.get(sb..sb + elem_bytes),
            dst.get_mut(db..db + elem_bytes),
        ) {
            dst_sl.copy_from_slice(src_sl);
        }
    }
}

pub(crate) fn eval_int17_unary(
    x: &[u8],
    out: &mut [u8],
    x_off: usize,
    n: usize,
    op_code: u32,
    dt17: i32,
) {
    let is_u = dt17_is_unsigned(dt17);
    for gid in 0..n {
        if is_u {
            let v = dt17_load_u64(x, x_off + gid, dt17);
            let r = match op_code {
                0 => 0u64.wrapping_sub(v),
                1 | 8 => v,
                13 => v.wrapping_mul(v),
                28 => u64::from(v > 0),
                _ => v,
            };
            dt17_store_from_u64(out, gid, dt17, r);
        } else {
            let v = dt17_load_i64(x, x_off + gid, dt17);
            let r = match op_code {
                0 => v.wrapping_neg(),
                1 => v.wrapping_abs(),
                8 => v.max(0),
                13 => v.wrapping_mul(v),
                28 => v.signum(),
                _ => v,
            };
            dt17_store_from_i64(out, gid, dt17, r);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_binary(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    a_off: usize,
    b_off: usize,
    n: usize,
    op_code: u32,
    dt17: i32,
) {
    let is_u = dt17_is_unsigned(dt17);
    for gid in 0..n {
        if is_u {
            let av = dt17_load_u64(a, a_off + gid, dt17);
            let bv = dt17_load_u64(b, b_off + gid, dt17);
            let r = match op_code {
                0 => av.wrapping_add(bv),
                1 => av.wrapping_sub(bv),
                2 => av.wrapping_mul(bv),
                3 => av.checked_div(bv).unwrap_or(0),
                4 => av.max(bv),
                _ => av.min(bv),
            };
            dt17_store_from_u64(out, gid, dt17, r);
        } else {
            let av = dt17_load_i64(a, a_off + gid, dt17);
            let bv = dt17_load_i64(b, b_off + gid, dt17);
            let r = match op_code {
                0 => av.wrapping_add(bv),
                1 => av.wrapping_sub(bv),
                2 => av.wrapping_mul(bv),
                3 => {
                    if bv == 0 {
                        0
                    } else if av == i64::MIN && bv == -1 {
                        av
                    } else {
                        av / bv
                    }
                }
                4 => av.max(bv),
                _ => av.min(bv),
            };
            dt17_store_from_i64(out, gid, dt17, r);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_bitwise(
    a: &[u8],
    b: Option<&[u8]>,
    out: &mut [u8],
    a_off: usize,
    b_off: usize,
    n: usize,
    op_code: u32,
    dt17: i32,
) {
    let bits: u32 = match dt17 {
        4..=6 => 8,
        13 | 14 => 16,
        3 | 15 => 32,
        _ => 64,
    };
    let mask: u64 = if bits == 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    };
    let is_u = dt17_is_unsigned(dt17);
    for gid in 0..n {
        if dt17 == 6 {
            let av = u8::from(a.get(a_off + gid).copied().unwrap_or(0) != 0);
            let bv = u8::from(b.and_then(|bb| bb.get(b_off + gid)).copied().unwrap_or(0) != 0);
            let r = match op_code {
                0 => av & bv,
                1 => av | bv,
                2 => av ^ bv,
                3 => u8::from(av == 0),
                _ => 0,
            };
            if let Some(slot) = out.get_mut(gid) {
                *slot = r;
            }
            continue;
        }
        let au = dt17_load_u64(a, a_off + gid, dt17) & mask;
        let bu = b.map_or(0u64, |bb| dt17_load_u64(bb, b_off + gid, dt17) & mask);
        match op_code {
            0 => dt17_store_from_u64(out, gid, dt17, (au & bu) & mask),
            1 => dt17_store_from_u64(out, gid, dt17, (au | bu) & mask),
            2 => dt17_store_from_u64(out, gid, dt17, (au ^ bu) & mask),
            3 => dt17_store_from_u64(out, gid, dt17, (!au) & mask),
            4 => {
                let r = if bu < u64::from(bits) {
                    (au << (bu as u32)) & mask
                } else {
                    0
                };
                dt17_store_from_u64(out, gid, dt17, r);
            }
            6 => {
                let r = if bu < u64::from(bits) {
                    au >> (bu as u32)
                } else {
                    0
                };
                dt17_store_from_u64(out, gid, dt17, r);
            }
            _ if is_u => {
                let r = if bu < u64::from(bits) {
                    au >> (bu as u32)
                } else {
                    0
                };
                dt17_store_from_u64(out, gid, dt17, r);
            }
            _ => {
                let ai = dt17_load_i64(a, a_off + gid, dt17);
                let bi = b.map_or(0i64, |bb| dt17_load_i64(bb, b_off + gid, dt17));
                let r = if bi >= 0 && bi < i64::from(bits) {
                    ai >> (bi as u32)
                } else if ai < 0 {
                    -1
                } else {
                    0
                };
                dt17_store_from_i64(out, gid, dt17, r);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_compare(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    a_off: usize,
    b_off: usize,
    n: usize,
    cmp_code: u32,
    dt17: i32,
) {
    let is_flt = dt17_is_float(dt17);
    let is_u = dt17_is_unsigned(dt17) || dt17 == 6;
    for gid in 0..n {
        let res = if is_flt {
            let av = dt17_load_real_f64(a, a_off + gid, dt17);
            let bv = dt17_load_real_f64(b, b_off + gid, dt17);
            match cmp_code {
                0 => av == bv,
                1 => av != bv,
                2 => av < bv,
                3 => av <= bv,
                4 => av > bv,
                _ => av >= bv,
            }
        } else if is_u {
            let av = dt17_load_u64(a, a_off + gid, dt17);
            let bv = dt17_load_u64(b, b_off + gid, dt17);
            match cmp_code {
                0 => av == bv,
                1 => av != bv,
                2 => av < bv,
                3 => av <= bv,
                4 => av > bv,
                _ => av >= bv,
            }
        } else {
            let av = dt17_load_i64(a, a_off + gid, dt17);
            let bv = dt17_load_i64(b, b_off + gid, dt17);
            match cmp_code {
                0 => av == bv,
                1 => av != bv,
                2 => av < bv,
                3 => av <= bv,
                4 => av > bv,
                _ => av >= bv,
            }
        };
        if let Some(slot) = out.get_mut(gid) {
            *slot = u8::from(res);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_reduce(
    x: &[u8],
    out: &mut [u8],
    x_off: usize,
    outer: usize,
    axis: usize,
    inner: usize,
    op_code: u32,
    in_dt17: i32,
    out_dt17: i32,
) {
    let is_u = dt17_is_unsigned(in_dt17);
    for o in 0..outer {
        for inn in 0..inner {
            let gid = o * inner + inn;
            let base = x_off + o * axis * inner + inn;
            if is_u {
                let mut acc = if op_code == 1 { 1u64 } else { 0u64 };
                if (op_code == 2 || op_code == 3) && axis > 0 {
                    acc = dt17_load_u64(x, base, in_dt17);
                }
                for k in 0..axis {
                    let v = dt17_load_u64(x, base + k * inner, in_dt17);
                    match op_code {
                        0 => acc = acc.wrapping_add(v),
                        1 => acc = acc.wrapping_mul(v),
                        2 => acc = acc.max(v),
                        _ => acc = acc.min(v),
                    }
                }
                dt17_store_from_u64(out, gid, out_dt17, acc);
            } else {
                let mut acc = if op_code == 1 { 1i64 } else { 0i64 };
                if (op_code == 2 || op_code == 3) && axis > 0 {
                    acc = dt17_load_i64(x, base, in_dt17);
                }
                for k in 0..axis {
                    let v = dt17_load_i64(x, base + k * inner, in_dt17);
                    match op_code {
                        0 => acc = acc.wrapping_add(v),
                        1 => acc = acc.wrapping_mul(v),
                        2 => acc = acc.max(v),
                        _ => acc = acc.min(v),
                    }
                }
                dt17_store_from_i64(out, gid, out_dt17, acc);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_pred(
    x: &[u8],
    y: Option<&[u8]>,
    out: &mut [u8],
    x_off: usize,
    y_off: usize,
    n: usize,
    op_code: u32,
    param0: f64,
    param1: f64,
    param2: f64,
    dt17: i32,
) {
    let is_flt = dt17_is_float(dt17);
    let is_u = dt17_is_unsigned(dt17);
    for gid in 0..n {
        if is_flt {
            let v = dt17_load_real_f64(x, x_off + gid, dt17);
            if op_code == 5 {
                let r = if v.is_nan() {
                    param0
                } else if v.is_infinite() {
                    if v > 0.0 {
                        param1
                    } else {
                        param2
                    }
                } else {
                    v
                };
                dt17_store_from_f64(out, gid, dt17, r);
                continue;
            }
            let res = match op_code {
                0 => v.is_nan(),
                1 => v.is_infinite(),
                2 => v.is_finite(),
                3 => v.is_infinite() && v > 0.0,
                4 => v.is_infinite() && v < 0.0,
                _ => {
                    let w = y.map_or(0.0, |yy| dt17_load_real_f64(yy, y_off + gid, dt17));
                    let eq_nan = param2 != 0.0;
                    if v.is_nan() && w.is_nan() {
                        eq_nan
                    } else if v.is_nan() || w.is_nan() {
                        false
                    } else if v == w {
                        true
                    } else if v.is_infinite() || w.is_infinite() {
                        false
                    } else {
                        (v - w).abs() <= (param1 + param0 * w.abs())
                    }
                }
            };
            if let Some(slot) = out.get_mut(gid) {
                *slot = u8::from(res);
            }
        } else if op_code == 5 {
            if is_u {
                dt17_store_from_u64(out, gid, dt17, dt17_load_u64(x, x_off + gid, dt17));
            } else {
                dt17_store_from_i64(out, gid, dt17, dt17_load_i64(x, x_off + gid, dt17));
            }
        } else {
            let res = match op_code {
                2 => true,
                6 => {
                    let v = dt17_load_real_f64(x, x_off + gid, dt17);
                    let w = y.map_or(0.0, |yy| dt17_load_real_f64(yy, y_off + gid, dt17));
                    (v - w).abs() <= (param1 + param0 * w.abs())
                }
                _ => false,
            };
            if let Some(slot) = out.get_mut(gid) {
                *slot = u8::from(res);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_where(
    cond: &[u8],
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    c_off: usize,
    a_off: usize,
    b_off: usize,
    n: usize,
    elem_bytes: usize,
) {
    for gid in 0..n {
        let take_a = cond.get(c_off + gid).copied().unwrap_or(0) != 0;
        let (src, s_elem) = if take_a {
            (a, a_off + gid)
        } else {
            (b, b_off + gid)
        };
        let sb = s_elem.saturating_mul(elem_bytes);
        let db = gid.saturating_mul(elem_bytes);
        if let (Some(src_sl), Some(dst_sl)) = (
            src.get(sb..sb + elem_bytes),
            out.get_mut(db..db + elem_bytes),
        ) {
            dst_sl.copy_from_slice(src_sl);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_gather(
    x: &[u8],
    index: &[u8],
    out: &mut [u8],
    x_off: usize,
    idx_off: usize,
    outer: usize,
    src_dim: usize,
    idx_dim: usize,
    inner: usize,
    idx_is_i64: bool,
    elem_bytes: usize,
) -> bool {
    let total = outer.saturating_mul(idx_dim).saturating_mul(inner);
    let mut oob = false;
    for gid in 0..total {
        let inn = gid % inner;
        let o = (gid / inner) / idx_dim;
        let raw_idx = if idx_is_i64 {
            dt17_load_i64(index, idx_off + gid, 7)
        } else {
            dt17_load_i64(index, idx_off + gid, 3)
        };
        if raw_idx < 0 || (raw_idx as usize) >= src_dim {
            oob = true;
            continue;
        }
        let src_elem = x_off + (o * src_dim + raw_idx as usize) * inner + inn;
        let sb = src_elem.saturating_mul(elem_bytes);
        let db = gid.saturating_mul(elem_bytes);
        if let (Some(src_sl), Some(dst_sl)) =
            (x.get(sb..sb + elem_bytes), out.get_mut(db..db + elem_bytes))
        {
            dst_sl.copy_from_slice(src_sl);
        }
    }
    oob
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_int17_index_select(
    x: &[u8],
    index: &[u8],
    out: &mut [u8],
    x_off: usize,
    idx_off: usize,
    outer: usize,
    src_dim: usize,
    idx_len: usize,
    inner: usize,
    idx_is_i64: bool,
    elem_bytes: usize,
) -> bool {
    let total = outer.saturating_mul(idx_len).saturating_mul(inner);
    let mut oob = false;
    for gid in 0..total {
        let inn = gid % inner;
        let tmp = gid / inner;
        let pos = tmp % idx_len;
        let o = tmp / idx_len;
        let raw_idx = if idx_is_i64 {
            dt17_load_i64(index, idx_off + pos, 7)
        } else {
            dt17_load_i64(index, idx_off + pos, 3)
        };
        if raw_idx < 0 || (raw_idx as usize) >= src_dim {
            oob = true;
            continue;
        }
        let src_elem = x_off + (o * src_dim + raw_idx as usize) * inner + inn;
        let sb = src_elem.saturating_mul(elem_bytes);
        let db = gid.saturating_mul(elem_bytes);
        if let (Some(src_sl), Some(dst_sl)) =
            (x.get(sb..sb + elem_bytes), out.get_mut(db..db + elem_bytes))
        {
            dst_sl.copy_from_slice(src_sl);
        }
    }
    oob
}
