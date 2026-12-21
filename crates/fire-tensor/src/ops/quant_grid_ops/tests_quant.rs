use fire_types::{DType, Device, FireError};

use super::*;
use crate::autograd::grad;
use crate::ops::gradcheck::{gradcheck, GradcheckConfig};
use crate::tensor::Tensor;

pub(super) fn f64_tensor(data: &[f64], shape: &[usize], req_grad: bool) -> Tensor {
    Tensor::from_f64(data, shape, Device::Cpu)
        .unwrap()
        .with_requires_grad(req_grad)
}

pub(super) fn f32_tensor(data: &[f32], shape: &[usize], dev: Device, req_grad: bool) -> Tensor {
    Tensor::from_f32(data, shape, dev)
        .unwrap()
        .with_requires_grad(req_grad)
}

pub(super) fn i32_tensor(data: &[i32], shape: &[usize], dev: Device) -> Tensor {
    Tensor::from_i32(data, shape, dev).unwrap()
}

pub(super) fn u8_tensor(data: &[u8], shape: &[usize], dev: Device) -> Tensor {
    Tensor::from_bytes(data, shape, DType::U8, dev).unwrap()
}

pub(super) fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a:.10e}, expected={e:.10e}, diff={:.10e} > tol={tol:.2e}",
            (a - e).abs()
        );
    }
}

pub(super) fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a:.6e}, expected={e:.6e}, diff={:.6e} > tol={tol:.2e}",
            (a - e).abs()
        );
    }
}

/// Quantizes `[out_f, in_f]` weights into packed symmetric INT4 (`U8` `[out_f, in_f.div_ceil(2)]`)
/// and per-group `F32` scales `[out_f, in_f / group_size]`.
pub(super) fn pack_int4_symmetric(
    weights: &[f32],
    out_f: usize,
    in_f: usize,
    group_size: usize,
    dev: Device,
) -> (Tensor, Tensor) {
    let num_groups = in_f / group_size;
    let packed_cols = in_f.div_ceil(2);
    let mut packed = vec![0u8; out_f * packed_cols];
    let mut scales = Vec::with_capacity(out_f * num_groups);

    for o in 0..out_f {
        for g in 0..num_groups {
            let start = o * in_f + g * group_size;
            let grp = &weights[start..start + group_size];
            let max_abs = grp.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
            let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
            scales.push(scale);
            for (i, &val) in grp.iter().enumerate() {
                let col = g * group_size + i;
                let q = (val / scale).round_ties_even().clamp(-7.0, 7.0) as i32;
                let nib = ((q + 8) as u8) & 0x0F;
                let byte_idx = o * packed_cols + (col / 2);
                if col.is_multiple_of(2) {
                    packed[byte_idx] |= nib;
                } else {
                    packed[byte_idx] |= nib << 4;
                }
            }
        }
    }
    (
        u8_tensor(&packed, &[out_f, packed_cols], dev),
        f32_tensor(&scales, &[out_f, num_groups], dev, false),
    )
}

/// Quantizes `[out_f, in_f]` weights into packed asymmetric INT4 (`U8`), `F32` scales,
/// and `U8` zero-points `[out_f, in_f / group_size]`.
pub(super) fn pack_int4_asymmetric(
    weights: &[f32],
    out_f: usize,
    in_f: usize,
    group_size: usize,
    dev: Device,
) -> (Tensor, Tensor, Tensor) {
    let num_groups = in_f / group_size;
    let packed_cols = in_f.div_ceil(2);
    let mut packed = vec![0u8; out_f * packed_cols];
    let mut scales = Vec::with_capacity(out_f * num_groups);
    let mut zeros = Vec::with_capacity(out_f * num_groups);

    for o in 0..out_f {
        for g in 0..num_groups {
            let start = o * in_f + g * group_size;
            let grp = &weights[start..start + group_size];
            let min_v = grp.iter().copied().fold(f32::INFINITY, f32::min);
            let max_v = grp.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let span = max_v - min_v;
            let scale = if span > 0.0 { span / 15.0 } else { 1.0 };
            let zp = (-min_v / scale).round_ties_even().clamp(0.0, 15.0) as u8;
            scales.push(scale);
            zeros.push(zp);
            for (i, &val) in grp.iter().enumerate() {
                let col = g * group_size + i;
                let q = (val / scale + f32::from(zp))
                    .round_ties_even()
                    .clamp(0.0, 15.0) as u8;
                let nib = q & 0x0F;
                let byte_idx = o * packed_cols + (col / 2);
                if col.is_multiple_of(2) {
                    packed[byte_idx] |= nib;
                } else {
                    packed[byte_idx] |= nib << 4;
                }
            }
        }
    }
    (
        u8_tensor(&packed, &[out_f, packed_cols], dev),
        f32_tensor(&scales, &[out_f, num_groups], dev, false),
        u8_tensor(&zeros, &[out_f, num_groups], dev),
    )
}

/// Quantizes `[out_f, in_f]` weights into packed QLoRA NF4 (`U8`), `absmax`, and optional
/// double-quant superblock `dq_scales`.
pub(super) fn pack_nf4(
    weights: &[f32],
    out_f: usize,
    in_f: usize,
    block_size: usize,
    double_quant: bool,
    dq_block_size: usize,
    dev: Device,
) -> (Tensor, Tensor, Option<Tensor>) {
    let total = out_f * in_f;
    let num_blocks = total / block_size;
    let mut packed = vec![0u8; total.div_ceil(2)];
    let mut absmax_f32 = Vec::with_capacity(num_blocks);

    for b in 0..num_blocks {
        let start = b * block_size;
        let blk = &weights[start..start + block_size];
        let amax = blk.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
        absmax_f32.push(amax);
        for (i, &val) in blk.iter().enumerate() {
            let idx = if amax == 0.0 {
                7u8
            } else {
                let norm = val / amax;
                let mut best = 0u8;
                let mut best_d = f32::INFINITY;
                for (ci, &cb) in NF4_CODEBOOK.iter().enumerate() {
                    let d = (norm - cb).abs();
                    if d < best_d {
                        best_d = d;
                        best = ci as u8;
                    }
                }
                best
            };
            let elem = start + i;
            if elem.is_multiple_of(2) {
                packed[elem / 2] |= idx & 0x0F;
            } else {
                packed[elem / 2] |= (idx & 0x0F) << 4;
            }
        }
    }

    let w_t = u8_tensor(&packed, &[packed.len()], dev);
    if double_quant {
        let num_sb = num_blocks.div_ceil(dq_block_size);
        let mut dq_scales = Vec::with_capacity(num_sb);
        let mut absmax_u8 = Vec::with_capacity(num_blocks);
        for sb in 0..num_sb {
            let s = sb * dq_block_size;
            let e = (s + dq_block_size).min(num_blocks);
            let chunk = &absmax_f32[s..e];
            let sb_max = chunk.iter().copied().fold(0.0f32, f32::max);
            let s2 = if sb_max > 0.0 { sb_max / 255.0 } else { 1.0 };
            dq_scales.push(s2);
            for &v in chunk {
                let q = (v / s2).round_ties_even().clamp(0.0, 255.0) as u8;
                absmax_u8.push(q);
            }
        }
        (
            w_t,
            u8_tensor(&absmax_u8, &[num_blocks], dev),
            Some(f32_tensor(&dq_scales, &[num_sb], dev, false)),
        )
    } else {
        (
            w_t,
            f32_tensor(&absmax_f32, &[num_blocks], dev, false),
            None,
        )
    }
}

#[test]
fn test_int4_dequant_and_linear_symmetric_asymmetric_and_gradcheck() {
    let out_f = 3usize;
    let in_f = 8usize;
    let group_size = 4usize;
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i as f32) * 0.41 - 4.7).sin() * 1.8)
        .collect();
    let x2_vals: Vec<f64> = (0..2 * in_f)
        .map(|i| ((i as f64) * 0.29 - 1.3).cos() * 0.9)
        .collect();
    let x3_vals: Vec<f64> = (0..2 * 3 * in_f)
        .map(|i| ((i as f64) * 0.17 + 0.4).sin() * 0.7)
        .collect();
    let b_vals = [0.25f64, -0.6, 0.15];

    // Symmetric INT4
    let (wp_sym, sc_sym) = pack_int4_symmetric(&w_vals, out_f, in_f, group_size, Device::Cpu);
    let w_hat_sym = wp_sym
        .int4_dequant(&sc_sym, None, out_f, in_f, group_size, DType::F64)
        .unwrap();
    assert_eq!(w_hat_sym.dims(), &[out_f, in_f]);
    assert_eq!(w_hat_sym.dtype(), DType::F64);

    let x2 = f64_tensor(&x2_vals, &[2, in_f], true);
    let bias = f64_tensor(&b_vals, &[out_f], true);
    let y_sym = x2
        .int4_linear(&wp_sym, &sc_sym, None, Some(&bias), out_f, in_f, group_size)
        .unwrap();
    let y_ref = x2
        .matmul(&w_hat_sym.transpose(0, 1).unwrap())
        .unwrap()
        .add(&bias)
        .unwrap();
    assert_close_f64(
        &y_sym.to_f64_vec().unwrap(),
        &y_ref.to_f64_vec().unwrap(),
        1e-11,
        "int4 symmetric linear vs dequant+matmul",
    );

    gradcheck(
        |ins| {
            ins[0].int4_linear(
                &wp_sym,
                &sc_sym,
                None,
                Some(&ins[1]),
                out_f,
                in_f,
                group_size,
            )
        },
        &[&x2, &bias],
        GradcheckConfig::default(),
    )
    .unwrap();

    // Asymmetric INT4 + 3D input + non-contiguous transposed view
    let (wp_asym, sc_asym, zp_asym) =
        pack_int4_asymmetric(&w_vals, out_f, in_f, group_size, Device::Cpu);
    let w_hat_asym = wp_asym
        .int4_dequant(
            &sc_asym,
            Some(&zp_asym),
            out_f,
            in_f,
            group_size,
            DType::F64,
        )
        .unwrap();
    let x3 = f64_tensor(&x3_vals, &[2, 3, in_f], true);
    let y_asym = x3
        .int4_linear(
            &wp_asym,
            &sc_asym,
            Some(&zp_asym),
            Some(&bias),
            out_f,
            in_f,
            group_size,
        )
        .unwrap();
    let y_asym_ref = x3
        .matmul(&w_hat_asym.transpose(0, 1).unwrap())
        .unwrap()
        .add(&bias)
        .unwrap();
    assert_close_f64(
        &y_asym.to_f64_vec().unwrap(),
        &y_asym_ref.to_f64_vec().unwrap(),
        1e-11,
        "int4 asymmetric 3D linear vs dequant+matmul",
    );

    gradcheck(
        |ins| {
            ins[0].int4_linear(
                &wp_asym,
                &sc_asym,
                Some(&zp_asym),
                Some(&ins[1]),
                out_f,
                in_f,
                group_size,
            )
        },
        &[&x3, &bias],
        GradcheckConfig::default(),
    )
    .unwrap();

    // Partial requires_grad: bias only (x frozen) & x only (bias None)
    let x_frozen = f64_tensor(&x2_vals, &[2, in_f], false);
    let b_only = f64_tensor(&b_vals, &[out_f], true);
    gradcheck(
        |ins| {
            x_frozen.int4_linear(
                &wp_sym,
                &sc_sym,
                None,
                Some(&ins[0]),
                out_f,
                in_f,
                group_size,
            )
        },
        &[&b_only],
        GradcheckConfig::default(),
    )
    .unwrap();

    // Non-contiguous strided input
    let x_t_base = f64_tensor(&x2_vals, &[in_f, 2], true);
    gradcheck(
        |ins| {
            let xt = ins[0].transpose(0, 1)?;
            xt.int4_linear(&wp_sym, &sc_sym, None, None, out_f, in_f, group_size)
        },
        &[&x_t_base],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_nf4_dequant_and_linear_single_double_quant_and_gradcheck() {
    let out_f = 4usize;
    let in_f = 8usize;
    let block_size = 4usize;
    let dq_block_size = 4usize;
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i as f32) * 0.53 - 2.1).cos() * 1.4)
        .collect();
    let x2_vals: Vec<f64> = (0..2 * in_f)
        .map(|i| ((i as f64) * 0.31 + 0.2).sin() * 0.8)
        .collect();
    let x3_vals: Vec<f64> = (0..2 * 2 * in_f)
        .map(|i| ((i as f64) * 0.23 - 0.7).cos() * 0.6)
        .collect();
    let b_vals = [0.1f64, -0.35, 0.42, -0.18];

    // Single-quant NF4
    let (wp_sq, am_sq, dq_none) = pack_nf4(
        &w_vals,
        out_f,
        in_f,
        block_size,
        false,
        dq_block_size,
        Device::Cpu,
    );
    assert!(dq_none.is_none());
    let w_hat_sq = wp_sq
        .nf4_dequant(
            &am_sq,
            None,
            out_f,
            in_f,
            block_size,
            dq_block_size,
            DType::F64,
        )
        .unwrap();
    assert_eq!(w_hat_sq.dims(), &[out_f, in_f]);

    let x2 = f64_tensor(&x2_vals, &[2, in_f], true);
    let bias = f64_tensor(&b_vals, &[out_f], true);
    let y_sq = x2
        .nf4_linear(
            &wp_sq,
            &am_sq,
            None,
            Some(&bias),
            out_f,
            in_f,
            block_size,
            dq_block_size,
        )
        .unwrap();
    let y_sq_ref = x2
        .matmul(&w_hat_sq.transpose(0, 1).unwrap())
        .unwrap()
        .add(&bias)
        .unwrap();
    assert_close_f64(
        &y_sq.to_f64_vec().unwrap(),
        &y_sq_ref.to_f64_vec().unwrap(),
        1e-11,
        "nf4 single-quant linear vs dequant+matmul",
    );

    gradcheck(
        |ins| {
            ins[0].nf4_linear(
                &wp_sq,
                &am_sq,
                None,
                Some(&ins[1]),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
        },
        &[&x2, &bias],
        GradcheckConfig::default(),
    )
    .unwrap();

    // Double-quant NF4 + 3D input
    let (wp_dq, am_dq, dq_scales) = pack_nf4(
        &w_vals,
        out_f,
        in_f,
        block_size,
        true,
        dq_block_size,
        Device::Cpu,
    );
    let dq_s = dq_scales.as_ref().unwrap();
    let w_hat_dq = wp_dq
        .nf4_dequant(
            &am_dq,
            Some(dq_s),
            out_f,
            in_f,
            block_size,
            dq_block_size,
            DType::F64,
        )
        .unwrap();
    let x3 = f64_tensor(&x3_vals, &[2, 2, in_f], true);
    let y_dq = x3
        .nf4_linear(
            &wp_dq,
            &am_dq,
            Some(dq_s),
            Some(&bias),
            out_f,
            in_f,
            block_size,
            dq_block_size,
        )
        .unwrap();
    let y_dq_ref = x3
        .matmul(&w_hat_dq.transpose(0, 1).unwrap())
        .unwrap()
        .add(&bias)
        .unwrap();
    assert_close_f64(
        &y_dq.to_f64_vec().unwrap(),
        &y_dq_ref.to_f64_vec().unwrap(),
        1e-11,
        "nf4 double-quant 3D linear vs dequant+matmul",
    );

    gradcheck(
        |ins| {
            ins[0].nf4_linear(
                &wp_dq,
                &am_dq,
                Some(dq_s),
                Some(&ins[1]),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
        },
        &[&x3, &bias],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_fake_quantize_per_tensor_forward_ste_and_gradcheck() {
    let scale = 0.25f64;
    let zp = 2i32;
    let qmin = -4i32;
    let qmax = 5i32;
    // Effective unclamped q = round(x / 0.25) + 2 in [-4, 5] => x in [-1.5, 0.75]
    let x_vals = [-3.0, -1.75, -1.5, -0.5, 0.0, 0.37, 0.75, 1.0, 2.5];
    let x = f64_tensor(&x_vals, &[3, 3], true);
    let y = x
        .fake_quantize_per_tensor_affine(scale, zp, qmin, qmax)
        .unwrap();

    let expected_y: Vec<f64> = x_vals
        .iter()
        .map(|&v| {
            let q = (v / scale).round_ties_even() as i32 + zp;
            let qc = q.clamp(qmin, qmax);
            f64::from(qc - zp) * scale
        })
        .collect();
    assert_close_f64(
        &y.to_f64_vec().unwrap(),
        &expected_y,
        1e-12,
        "fake_quant_per_tensor fwd",
    );

    // Analytical STE mask check (including exact q == qmin and q == qmax boundaries)
    let go_vals: Vec<f64> = (0..9).map(|i| (i as f64 + 1.0) * 0.3 - 1.1).collect();
    let go = f64_tensor(&go_vals, &[3, 3], false);
    let gx = grad(&[&y], &[&x], Some(&[go]), false, false).unwrap()[0]
        .clone()
        .unwrap();
    let expected_gx: Vec<f64> = x_vals
        .iter()
        .zip(&go_vals)
        .map(|(&v, &g)| {
            let q = (v / scale).round_ties_even() as i32 + zp;
            if q >= qmin && q <= qmax {
                g
            } else {
                0.0
            }
        })
        .collect();
    assert_close_f64(
        &gx.to_f64_vec().unwrap(),
        &expected_gx,
        1e-12,
        "fake_quant_per_tensor STE backward",
    );

    // F64 finite-difference gradcheck at step = scale (exact linear STE envelope on both
    // interior points with margin >= scale and deeply saturated points).
    let x_gc = f64_tensor(&[-4.0, -0.75, -0.25, 0.0, 0.25, 3.0], &[2, 3], true);
    gradcheck(
        |ins| ins[0].fake_quantize_per_tensor_affine(scale, zp, qmin, qmax),
        &[&x_gc],
        GradcheckConfig {
            eps: scale,
            atol: 1e-10,
            rtol: 1e-6,
        },
    )
    .unwrap();

    // 0-D scalar support
    let xs = f64_tensor(&[0.3], &[], true);
    let ys = xs
        .fake_quantize_per_tensor_affine(0.25, 0, -128, 127)
        .unwrap();
    assert_eq!(ys.dims(), &[] as &[usize]);
    assert_close_f64(&ys.to_f64_vec().unwrap(), &[0.25], 1e-12, "fq scalar");
}

#[test]
fn test_fake_quantize_per_channel_forward_ste_negative_axis_and_gradcheck() {
    let scales = f64_tensor(&[0.25, 0.5, 0.125], &[3], false);
    let zps = i32_tensor(&[0, 2, -3], &[3], Device::Cpu);
    let qmin = -10i32;
    let qmax = 10i32;

    // Shape [2, 3, 2]: channel axis = 1 (equivalent to axis = -2)
    // Each channel includes both interior and deeply clamped elements.
    let x_vals = [
        // n=0, c=0 (s=0.25, zp=0, range [-2.5, 2.5])
        0.25, 5.0, // n=0, c=1 (s=0.5, zp=2, range [-6.0, 4.0])
        -0.5, -10.0, // n=0, c=2 (s=0.125, zp=-3, range [-0.875, 1.625])
        0.25, 4.0, // n=1, c=0
        -0.5, -5.0, // n=1, c=1
        0.5, 8.0, // n=1, c=2
        0.0, -3.5,
    ];
    let x_pos = f64_tensor(&x_vals, &[2, 3, 2], true);
    let x_neg = f64_tensor(&x_vals, &[2, 3, 2], true);

    let y_pos = x_pos
        .fake_quantize_per_channel_affine(&scales, &zps, 1, qmin, qmax)
        .unwrap();
    let y_neg = x_neg
        .fake_quantize_per_channel_affine(&scales, &zps, -2, qmin, qmax)
        .unwrap();
    assert_close_f64(
        &y_pos.to_f64_vec().unwrap(),
        &y_neg.to_f64_vec().unwrap(),
        1e-12,
        "fake_quant_per_channel axis 1 vs -2",
    );

    let go_vals: Vec<f64> = (0..12).map(|i| ((i as f64) + 1.0) * 0.21 - 0.8).collect();
    let go = f64_tensor(&go_vals, &[2, 3, 2], false);
    let gx_pos = grad(
        &[&y_pos],
        &[&x_pos],
        Some(std::slice::from_ref(&go)),
        false,
        false,
    )
    .unwrap()[0]
        .clone()
        .unwrap();
    let gx_neg = grad(&[&y_neg], &[&x_neg], Some(&[go]), false, false).unwrap()[0]
        .clone()
        .unwrap();
    assert_close_f64(
        &gx_pos.to_f64_vec().unwrap(),
        &gx_neg.to_f64_vec().unwrap(),
        1e-12,
        "fake_quant_per_channel grad axis 1 vs -2",
    );

    let sc_arr = [0.25f64, 0.5, 0.125];
    let zp_arr = [0i32, 2, -3];
    let mut expected_y = Vec::with_capacity(12);
    let mut expected_gx = Vec::with_capacity(12);
    for (idx, (&v, &g)) in x_vals.iter().zip(&go_vals).enumerate() {
        let c = (idx / 2) % 3;
        let s = sc_arr[c];
        let zp = zp_arr[c];
        let q = (v / s).round_ties_even() as i32 + zp;
        let qc = q.clamp(qmin, qmax);
        expected_y.push(f64::from(qc - zp) * s);
        expected_gx.push(if q >= qmin && q <= qmax { g } else { 0.0 });
    }
    assert_close_f64(
        &y_pos.to_f64_vec().unwrap(),
        &expected_y,
        1e-12,
        "fake_quant_per_channel exact fwd",
    );
    assert_close_f64(
        &gx_pos.to_f64_vec().unwrap(),
        &expected_gx,
        1e-12,
        "fake_quant_per_channel exact STE bwd",
    );

    // F64 finite-difference gradcheck with eps = 0.5 (integer multiple of every channel scale:
    // 0.5/0.25 = 2, 0.5/0.5 = 1, 0.5/0.125 = 4) covering interior & clamped elements.
    gradcheck(
        |ins| ins[0].fake_quantize_per_channel_affine(&scales, &zps, -2, qmin, qmax),
        &[&x_neg],
        GradcheckConfig {
            eps: 0.5,
            atol: 1e-10,
            rtol: 1e-6,
        },
    )
    .unwrap();
}

#[test]
fn test_error_contracts_and_meta_dry_run() {
    let x2 = f32_tensor(&[1.0; 8], &[2, 4], Device::Cpu, false);
    let wp = u8_tensor(&[0u8; 4], &[2, 2], Device::Cpu);
    let sc = f32_tensor(&[1.0; 2], &[2, 1], Device::Cpu, false);

    // INT4 invalid group_size / dtype / shape
    assert!(matches!(
        wp.int4_dequant(&sc, None, 2, 4, 0, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        wp.int4_dequant(&sc, None, 2, 4, 3, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        wp.int4_dequant(&sc, None, 2, 4, 4, DType::I32),
        Err(FireError::DTypeMismatch(_))
    ));
    assert!(matches!(
        x2.int4_linear(&wp, &sc, None, None, 2, 6, 2),
        Err(FireError::ShapeMismatch(_))
    ));
    let bad_bias = f32_tensor(&[0.0; 3], &[3], Device::Cpu, false);
    assert!(matches!(
        x2.int4_linear(&wp, &sc, None, Some(&bad_bias), 2, 4, 4),
        Err(FireError::ShapeMismatch(_))
    ));

    // NF4 invalid block_size / dq_block_size
    let am = f32_tensor(&[1.0; 2], &[2], Device::Cpu, false);
    assert!(matches!(
        wp.nf4_dequant(&am, None, 2, 4, 0, 4, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        wp.nf4_dequant(&am, None, 2, 4, 3, 4, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    let dq = f32_tensor(&[1.0], &[1], Device::Cpu, false);
    let am_u8 = u8_tensor(&[10u8; 2], &[2], Device::Cpu);
    assert!(matches!(
        wp.nf4_dequant(&am_u8, Some(&dq), 2, 4, 4, 0, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));

    // FakeQuantize per-tensor & per-channel contracts
    assert!(matches!(
        x2.fake_quantize_per_tensor_affine(0.0, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x2.fake_quantize_per_tensor_affine(-0.5, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x2.fake_quantize_per_tensor_affine(f64::NAN, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x2.fake_quantize_per_tensor_affine(0.5, 0, 10, 5),
        Err(FireError::InvalidArgument(_))
    ));
    let ch_sc = f32_tensor(&[0.5; 4], &[4], Device::Cpu, false);
    let ch_zp = i32_tensor(&[0; 4], &[4], Device::Cpu);
    let bad_ch_sc = f32_tensor(&[0.5; 3], &[3], Device::Cpu, false);
    assert!(matches!(
        x2.fake_quantize_per_channel_affine(&ch_sc, &ch_zp, 2, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x2.fake_quantize_per_channel_affine(&ch_sc, &ch_zp, -3, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        x2.fake_quantize_per_channel_affine(&bad_ch_sc, &ch_zp, -1, -128, 127),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x2.fake_quantize_per_channel_affine(&ch_sc, &ch_zp, -1, 10, 5),
        Err(FireError::InvalidArgument(_))
    ));

    // affine_grid contracts
    let theta4 = f32_tensor(&[0.0; 6], &[1, 2, 3], Device::Cpu, false);
    assert!(matches!(
        theta4.affine_grid(&[1, 3, 4], false),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        theta4.affine_grid(&[1, 3, 0, 4], false),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        theta4.affine_grid(&[2, 3, 4, 4], false),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        theta4.affine_grid(&[1, 3, 2, 4, 4], false),
        Err(FireError::ShapeMismatch(_))
    ));

    // grid_sample contracts (including Bicubic on 5D -> InvalidArgument)
    let inp5 = f32_tensor(&[0.0; 16], &[1, 2, 2, 2, 2], Device::Cpu, false);
    let grid5 = f32_tensor(&[0.0; 24], &[1, 2, 2, 2, 3], Device::Cpu, false);
    assert!(matches!(
        inp5.grid_sample(
            &grid5,
            GridSampleMode::Bicubic,
            GridSamplePaddingMode::Zeros,
            false
        ),
        Err(FireError::InvalidArgument(_))
    ));
    let bad_grid5 = f32_tensor(&[0.0; 16], &[1, 2, 2, 2, 2], Device::Cpu, false);
    assert!(matches!(
        inp5.grid_sample(
            &bad_grid5,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        x2.grid_sample(
            &x2,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false
        ),
        Err(FireError::InvalidArgument(_))
    ));

    // Device::Meta dry-run (shape & dtype propagation + backward)
    let mx = Tensor::zeros(&[2, 4], DType::F32, Device::Meta)
        .unwrap()
        .with_requires_grad(true);
    let mwp = Tensor::zeros(&[3, 2], DType::U8, Device::Meta).unwrap();
    let msc = Tensor::zeros(&[3, 1], DType::F32, Device::Meta).unwrap();
    let mb = Tensor::zeros(&[3], DType::F32, Device::Meta)
        .unwrap()
        .with_requires_grad(true);
    let my_i4 = mx
        .int4_linear(&mwp, &msc, None, Some(&mb), 3, 4, 4)
        .unwrap();
    assert_eq!(my_i4.dims(), &[2, 3]);
    assert_eq!(my_i4.device(), Device::Meta);
    let my_i4_g = grad(
        &[&my_i4],
        &[&mx, &mb],
        Some(&[Tensor::zeros(&[2, 3], DType::F32, Device::Meta).unwrap()]),
        false,
        false,
    )
    .unwrap();
    assert_eq!(my_i4_g[0].as_ref().unwrap().dims(), &[2, 4]);
    assert_eq!(my_i4_g[1].as_ref().unwrap().dims(), &[3]);

    let mam = Tensor::zeros(&[3], DType::F32, Device::Meta).unwrap();
    let mwp_nf4 = Tensor::zeros(&[6], DType::U8, Device::Meta).unwrap();
    let my_nf4 = mx
        .nf4_linear(&mwp_nf4, &mam, None, Some(&mb), 3, 4, 4, 4)
        .unwrap();
    assert_eq!(my_nf4.dims(), &[2, 3]);

    let mfq = mx
        .fake_quantize_per_tensor_affine(0.1, 0, -128, 127)
        .unwrap();
    assert_eq!(mfq.dims(), &[2, 4]);
    let mch_sc = Tensor::zeros(&[4], DType::F32, Device::Meta).unwrap();
    let mch_zp = Tensor::zeros(&[4], DType::I32, Device::Meta).unwrap();
    let mfqc = mx
        .fake_quantize_per_channel_affine(&mch_sc, &mch_zp, -1, -128, 127)
        .unwrap();
    assert_eq!(mfqc.dims(), &[2, 4]);

    let mtheta = Tensor::zeros(&[2, 2, 3], DType::F32, Device::Meta)
        .unwrap()
        .with_requires_grad(true);
    let mag = mtheta.affine_grid(&[2, 3, 4, 5], false).unwrap();
    assert_eq!(mag.dims(), &[2, 4, 5, 2]);
    let minp = Tensor::zeros(&[2, 3, 4, 5], DType::F32, Device::Meta)
        .unwrap()
        .with_requires_grad(true);
    let mgs = minp
        .grid_sample(
            &mag,
            GridSampleMode::Bilinear,
            GridSamplePaddingMode::Zeros,
            false,
        )
        .unwrap();
    assert_eq!(mgs.dims(), &[2, 3, 4, 5]);
}

#[test]
fn test_m1_fake_quantize_per_channel_float_zp_rounding_order() {
    // Counterexample: x = [[0.4, 1.0]], scale = [1.0], zp = [0.4] (F32/F64), axis = 0, [0, 1]
    // Expected: q_unclamped = round(x / scale + zp) = [round(0.8), round(1.4)] = [1, 1]
    //   fwd = [[0.6, 0.6]], grad_x = [[1.0, 1.0]]
    for dtype in [DType::F32, DType::F64] {
        let x = if dtype == DType::F64 {
            f64_tensor(&[0.4, 1.0], &[1, 2], true)
        } else {
            f32_tensor(&[0.4, 1.0], &[1, 2], Device::Cpu, true)
        };
        let sc = if dtype == DType::F64 {
            f64_tensor(&[1.0], &[1], false)
        } else {
            f32_tensor(&[1.0], &[1], Device::Cpu, false)
        };
        let zp = if dtype == DType::F64 {
            f64_tensor(&[0.4], &[1], false)
        } else {
            f32_tensor(&[0.4], &[1], Device::Cpu, false)
        };
        let y = x
            .fake_quantize_per_channel_affine(&sc, &zp, 0, 0, 1)
            .unwrap();
        assert_close_f64(
            &y.to_f64_vec().unwrap(),
            &[0.6, 0.6],
            1e-6,
            "m1 float zp cpu fwd",
        );
        y.sum_dims(&[], false).unwrap().backward().unwrap();
        assert_close_f64(
            &x.grad().unwrap().to_f64_vec().unwrap(),
            &[1.0, 1.0],
            1e-6,
            "m1 float zp cpu bwd",
        );
    }

    if fire_backend::igpu_is_available() {
        let gx = f32_tensor(&[0.4, 1.0], &[1, 2], Device::Igpu, true);
        let gsc = f32_tensor(&[1.0], &[1], Device::Igpu, false);
        let gzp = f32_tensor(&[0.4], &[1], Device::Igpu, false);
        let before = fire_backend::execution_stats();
        let gy = gx
            .fake_quantize_per_channel_affine(&gsc, &gzp, 0, 0, 1)
            .unwrap();
        gy.sum_dims(&[], false).unwrap().backward().unwrap();
        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "m1 float zp igpu fallback"
        );
        assert_close_f32(
            &gy.to_f32_vec().unwrap(),
            &[0.6, 0.6],
            1e-6,
            "m1 float zp igpu fwd",
        );
        assert_close_f32(
            &gx.grad().unwrap().to_f32_vec().unwrap(),
            &[1.0, 1.0],
            1e-6,
            "m1 float zp igpu bwd",
        );
    }
}

#[test]
fn test_m2_fake_quantize_integer_zp_bounds_validation() {
    let mut devices = vec![Device::Cpu, Device::Meta];
    if fire_backend::igpu_is_available() {
        devices.push(Device::Igpu);
    }
    for dev in devices {
        let x = Tensor::zeros(&[2, 2], DType::F32, dev).unwrap();
        let before = fire_backend::execution_stats();
        assert!(matches!(
            x.fake_quantize_per_tensor_affine(0.5, -1, 0, 255),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            x.fake_quantize_per_tensor_affine(0.5, 256, 0, 255),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(x.fake_quantize_per_tensor_affine(0.5, 0, 0, 255).is_ok());
        assert!(x.fake_quantize_per_tensor_affine(0.5, 255, 0, 255).is_ok());
        if dev == Device::Igpu {
            let after = fire_backend::execution_stats();
            assert_eq!(after.cpu_fallback_ops - before.cpu_fallback_ops, 0);
        }
    }

    // Per-channel integer zero_point validation (CPU + live iGPU, including empty numel == 0)
    let mut pc_devices = vec![Device::Cpu];
    if fire_backend::igpu_is_available() {
        pc_devices.push(Device::Igpu);
    }
    for dev in pc_devices {
        let sc = f32_tensor(&[0.5, 0.5], &[2], dev, false);
        let bad_zp_low = i32_tensor(&[0, -1], &[2], dev);
        let bad_zp_high = i32_tensor(&[0, 2], &[2], dev);
        let bad_zp_i64 = Tensor::from_i64(&[0, 5], &[2], dev).unwrap();
        let float_zp_out = f32_tensor(&[0.0, 5.5], &[2], dev, false);

        for shape in [&[2usize, 2][..], &[0usize, 2][..]] {
            let x = Tensor::zeros(shape, DType::F32, dev).unwrap();
            let before = fire_backend::execution_stats();
            assert!(matches!(
                x.fake_quantize_per_channel_affine(&sc, &bad_zp_low, 1, 0, 1),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                x.fake_quantize_per_channel_affine(&sc, &bad_zp_high, 1, 0, 1),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                x.fake_quantize_per_channel_affine(&sc, &bad_zp_i64, 1, 0, 1),
                Err(FireError::InvalidArgument(_))
            ));
            // Floating-point zero_point remains exempt from [quant_min, quant_max] check
            assert!(x
                .fake_quantize_per_channel_affine(&sc, &float_zp_out, 1, 0, 1)
                .is_ok());
            if dev == Device::Igpu {
                let after = fire_backend::execution_stats();
                assert_eq!(
                    after.cpu_fallback_ops - before.cpu_fallback_ops,
                    0,
                    "m2 per-channel validation igpu fallback for shape {shape:?}"
                );
            }
        }
    }
}
