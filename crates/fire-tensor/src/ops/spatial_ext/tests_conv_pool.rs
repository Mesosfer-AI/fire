use fire_types::{DType, Device, FireError};

use super::*;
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

pub(super) fn assert_close_f64(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={}",
            (a - e).abs()
        );
    }
}

pub(super) fn seq_f64(len: usize, start: f64, step: f64) -> Vec<f64> {
    (0..len).map(|i| start + (i as f64) * step).collect()
}

#[test]
fn test_conv3d_forward_and_gradcheck() {
    let x_vals = seq_f64(2 * 4 * 3 * 3 * 3, -0.5, 0.03);
    let w_vals = seq_f64(4 * 2 * 2 * 2 * 2, 0.1, -0.02);
    let b_vals = vec![0.25, -0.1, 0.05, 0.3];

    let x = f64_tensor(&x_vals, &[2, 4, 3, 3, 3], true);
    let w = f64_tensor(&w_vals, &[4, 2, 2, 2, 2], true);
    let b = f64_tensor(&b_vals, &[4], true);
    let params = Conv3dParams {
        stride: [1, 2, 1],
        padding: [0, 1, 0],
        dilation: [1, 1, 2],
        groups: 2,
    };

    let y = conv3d(&x, &w, Some(&b), params).unwrap();
    // D_out = (3 - 2)/1 + 1 = 2, H_out = (3 + 2 - 2)/2 + 1 = 2, W_out = (3 - 3)/1 + 1 = 1
    assert_eq!(y.dims(), &[2, 4, 2, 2, 1]);

    gradcheck(
        |ins| conv3d(&ins[0], &ins[1], Some(&ins[2]), params),
        &[&x, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_conv_transpose1d_parity_and_gradcheck() {
    // Exact manual check: x=[1, 1, 2] = [1, 2], w=[1, 1, 2] = [3, 5], stride=2, output_padding=1
    // O = (2-1)*2 - 0 + 1*(2-1) + 1 + 1 = 5
    // il=0: o=0 (+1*3=3), o=1 (+1*5=5); il=1: o=2 (+2*3=6), o=3 (+2*5=10); o=4 (0) + bias 0.5
    let x1 = f64_tensor(&[1.0, 2.0], &[1, 1, 2], false);
    let w1 = f64_tensor(&[3.0, 5.0], &[1, 1, 2], false);
    let b1 = f64_tensor(&[0.5], &[1], false);
    let p1 = ConvTranspose1dParams {
        stride: 2,
        padding: 0,
        output_padding: 1,
        dilation: 1,
        groups: 1,
    };
    let y1 = conv_transpose1d(&x1, &w1, Some(&b1), p1).unwrap();
    assert_eq!(y1.dims(), &[1, 1, 5]);
    assert_close_f64(
        &y1.to_f64_vec().unwrap(),
        &[3.5, 5.5, 6.5, 10.5, 0.5],
        1e-12,
        "conv_transpose1d exact",
    );

    // Grouped + dilated + padded + output_padding gradcheck
    let x = f64_tensor(&seq_f64(2 * 4 * 3, -0.4, 0.09), &[2, 4, 3], true);
    let w = f64_tensor(&seq_f64(4 * 3 * 2, 0.2, -0.05), &[4, 3, 2], true);
    let b = f64_tensor(&[0.1, -0.2, 0.3, -0.4, 0.5, -0.1], &[6], true);
    let params = ConvTranspose1dParams {
        stride: 2,
        padding: 1,
        output_padding: 1,
        dilation: 2,
        groups: 2,
    };
    // O = (3-1)*2 - 2 + 2*(2-1) + 1 + 1 = 6, C_out = 3 * 2 = 6
    let y = conv_transpose1d(&x, &w, Some(&b), params).unwrap();
    assert_eq!(y.dims(), &[2, 6, 6]);
    gradcheck(
        |ins| conv_transpose1d(&ins[0], &ins[1], Some(&ins[2]), params),
        &[&x, &w, &b],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_conv_transpose2d_and_3d_gradcheck() {
    // ConvTranspose2d with groups=2, output_padding=[1, 0], dilation=[1, 2]
    let x2 = f64_tensor(&seq_f64(2 * 4 * 2 * 3, -0.3, 0.04), &[2, 4, 2, 3], true);
    let w2 = f64_tensor(&seq_f64(4 * 2 * 2 * 2, 0.15, -0.03), &[4, 2, 2, 2], true);
    let b2 = f64_tensor(&[0.1, -0.2, 0.3, 0.0], &[4], true);
    let p2 = ConvTranspose2dParams {
        stride: [2, 1],
        padding: [1, 0],
        output_padding: [1, 0],
        dilation: [1, 2],
        groups: 2,
    };
    let y2 = conv_transpose2d(&x2, &w2, Some(&b2), p2).unwrap();
    // H_out = (2-1)*2 - 2 + 1 + 1 + 1 = 3, W_out = (3-1)*1 - 0 + 2 + 0 + 1 = 5
    assert_eq!(y2.dims(), &[2, 4, 3, 5]);
    gradcheck(
        |ins| conv_transpose2d(&ins[0], &ins[1], Some(&ins[2]), p2),
        &[&x2, &w2, &b2],
        GradcheckConfig::default(),
    )
    .unwrap();

    // ConvTranspose2d with output_padding >= stride BUT output_padding < dilation (valid per PyTorch!)
    let x2_dil = f64_tensor(&seq_f64(2 * 2 * 2, 0.2, 0.1), &[1, 2, 2, 2], true);
    let w2_dil = f64_tensor(&seq_f64(2 * 2 * 2 * 2, -0.3, 0.05), &[2, 2, 2, 2], true);
    let p2_dil = ConvTranspose2dParams {
        stride: [1, 1],
        padding: [0, 0],
        output_padding: [2, 0],
        dilation: [3, 1],
        groups: 1,
    };
    let y2_dil = conv_transpose2d(&x2_dil, &w2_dil, None, p2_dil).unwrap();
    // H_out = (2-1)*1 - 0 + 3*(2-1) + 2 + 1 = 7, W_out = (2-1)*1 + 1 + 0 + 1 = 3
    assert_eq!(y2_dil.dims(), &[1, 2, 7, 3]);
    gradcheck(
        |ins| conv_transpose2d(&ins[0], &ins[1], None, p2_dil),
        &[&x2_dil, &w2_dil],
        GradcheckConfig::default(),
    )
    .unwrap();

    // ConvTranspose3d with stride/padding/output_padding/dilation/groups
    let x3 = f64_tensor(&seq_f64(2 * 2 * 2 * 2, -0.2, 0.07), &[1, 2, 2, 2, 2], true);
    let w3 = f64_tensor(&seq_f64(2 * 2 * 2 * 2, 0.3, -0.04), &[2, 1, 2, 2, 2], true);
    let b3 = f64_tensor(&[0.2, -0.3], &[2], true);
    let p3 = ConvTranspose3dParams {
        stride: [2, 1, 2],
        padding: [0, 1, 1],
        output_padding: [1, 0, 1],
        dilation: [1, 1, 1],
        groups: 2,
    };
    let y3 = conv_transpose3d(&x3, &w3, Some(&b3), p3).unwrap();
    // D: (2-1)*2+1+1+1=5, H: (2-1)*1-2+1+0+1=1, W: (2-1)*2-2+1+1+1=3
    assert_eq!(y3.dims(), &[1, 2, 5, 1, 3]);
    gradcheck(
        |ins| conv_transpose3d(&ins[0], &ins[1], Some(&ins[2]), p3),
        &[&x3, &w3, &b3],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_adaptive_pools_exact_bins_and_gradcheck() {
    // 3D [1, 5, 5] -> [1, 3, 3] verifies exact PyTorch bin formula:
    // bins: [0..2), [1..4), [3..5)
    let data: Vec<f64> = (0..25).map(|i| i as f64).collect();
    let x3d = f64_tensor(&data, &[1, 5, 5], true);
    let avg3 = adaptive_avg_pool2d(&x3d, [3, 3]).unwrap();
    assert_eq!(avg3.dims(), &[1, 3, 3]);
    // Bin (0,0): rows 0..2, cols 0..2 => mean(0,1,5,6) = 3.0
    // Bin (1,1): rows 1..4, cols 1..4 => center is 12.0
    // Bin (2,2): rows 3..5, cols 3..5 => mean(18,19,23,24) = 21.0
    let avg_v = avg3.to_f64_vec().unwrap();
    assert_close_f64(
        &[avg_v[0], avg_v[4], avg_v[8]],
        &[3.0, 12.0, 21.0],
        1e-12,
        "adaptive_avg_pool2d 3D",
    );

    // Max pool on same 3D tensor
    let (max3, idx3) = adaptive_max_pool2d(&x3d, [3, 3]).unwrap();
    let max_v = max3.to_f64_vec().unwrap();
    let idx_v = idx3.to_i32_vec().unwrap();
    assert_close_f64(
        &[max_v[0], max_v[4], max_v[8]],
        &[6.0, 18.0, 24.0],
        1e-12,
        "adaptive_max_pool2d 3D",
    );
    assert_eq!([idx_v[0], idx_v[4], idx_v[8]], [6, 18, 24]);

    // Gradcheck for 3D and 4D (including upsampling 3 -> 5)
    gradcheck(
        |ins| adaptive_avg_pool2d(&ins[0], [3, 2]),
        &[&x3d],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| adaptive_max_pool2d(&ins[0], [3, 2]).map(|(v, _)| v),
        &[&x3d],
        GradcheckConfig::default(),
    )
    .unwrap();

    let x4d = f64_tensor(&seq_f64(2 * 2 * 3 * 4, -1.0, 0.17), &[2, 2, 3, 4], true);
    gradcheck(
        |ins| adaptive_avg_pool2d(&ins[0], [5, 2]),
        &[&x4d],
        GradcheckConfig::default(),
    )
    .unwrap();
    gradcheck(
        |ins| adaptive_max_pool2d(&ins[0], [2, 3]).map(|(v, _)| v),
        &[&x4d],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_interpolate_parity_and_all_5_modes_gradcheck() {
    // 1) Nearest 2x upsample + scale_factor
    let x2d = f64_tensor(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], true);
    let y_near = interpolate(&x2d, None, Some(&[2.0]), InterpolateMode::Nearest, None).unwrap();
    assert_eq!(y_near.dims(), &[1, 1, 4, 4]);
    assert_close_f64(
        &y_near.to_f64_vec().unwrap(),
        &[
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
        ],
        1e-12,
        "nearest 2x",
    );

    // 2) Linear align_corners=true & false exact check on [1, 1, 2] -> [1, 1, 4]
    let x1d = f64_tensor(&[0.0, 3.0], &[1, 1, 2], true);
    let y_lin_ac =
        interpolate(&x1d, Some(&[4]), None, InterpolateMode::Linear, Some(true)).unwrap();
    assert_close_f64(
        &y_lin_ac.to_f64_vec().unwrap(),
        &[0.0, 1.0, 2.0, 3.0],
        1e-12,
        "linear align_corners=true",
    );
    let y_lin_no =
        interpolate(&x1d, Some(&[4]), None, InterpolateMode::Linear, Some(false)).unwrap();
    // dst=0 -> (0.5*0.5-0.5)=-0.25 -> clamped 0 => 0.0
    // dst=1 -> (1.5*0.5-0.5)=0.25 => 0.75
    // dst=2 -> (2.5*0.5-0.5)=0.75 => 2.25
    // dst=3 -> (3.5*0.5-0.5)=1.25 -> clamped i0=1,i1=1 => 3.0
    assert_close_f64(
        &y_lin_no.to_f64_vec().unwrap(),
        &[0.0, 0.75, 2.25, 3.0],
        1e-12,
        "linear align_corners=false",
    );

    // 3) Bilinear align_corners=true exact check on [1, 1, 2, 2] -> [1, 1, 3, 3]
    let y_bil = interpolate(
        &x2d,
        Some(&[3, 3]),
        None,
        InterpolateMode::Bilinear,
        Some(true),
    )
    .unwrap();
    assert_close_f64(
        &y_bil.to_f64_vec().unwrap(),
        &[1.0, 1.5, 2.0, 2.0, 2.5, 3.0, 3.0, 3.5, 4.0],
        1e-12,
        "bilinear align_corners=true",
    );

    // 4) Bicubic Keys a=-0.75 exact check on constant ramp / [1, 1, 2, 2] -> [1, 1, 3, 3]
    // At align_corners=true, dst=0,1,2 -> real=0.0, 0.5, 1.0.
    // For t=0.5: w0 = ((-0.75*1.5+3.75)*1.5-6)*1.5+3 = -0.09375, w1 = 0.59375, w2 = 0.59375, w3 = -0.09375.
    // Sum of weights = 1.0, so constant tensor stays exact, and linear ramp with clamped edges gives exact value.
    let x_const = f64_tensor(&[7.5; 9], &[1, 1, 3, 3], false);
    let y_bic_const = interpolate(
        &x_const,
        Some(&[5, 4]),
        None,
        InterpolateMode::Bicubic,
        Some(false),
    )
    .unwrap();
    assert_close_f64(
        &y_bic_const.to_f64_vec().unwrap(),
        &[7.5; 20],
        1e-12,
        "bicubic partition of unity",
    );

    // Non-linear 1x4 -> 1x3 Keys bicubic (a=-0.75) exact parity check:
    // At align_corners=true, dst=1 -> real=1.5, base=1, t=0.5, taps=[0,1,2,3],
    // weights = [-0.09375, 0.59375, 0.59375, -0.09375] => -0.09375*1 + 0.59375*2 + 0.59375*5 - 0.09375*10 = 3.125
    let x_nonlin = f64_tensor(&[1.0, 2.0, 5.0, 10.0], &[1, 1, 1, 4], false);
    let y_bic_nl = interpolate(
        &x_nonlin,
        Some(&[1, 3]),
        None,
        InterpolateMode::Bicubic,
        Some(true),
    )
    .unwrap();
    assert_close_f64(
        &y_bic_nl.to_f64_vec().unwrap(),
        &[1.0, 3.125, 10.0],
        1e-12,
        "bicubic Keys a=-0.75 exact",
    );

    // Gradcheck ALL 5 modes (both align_corners=false and true where applicable)
    let x1 = f64_tensor(&seq_f64(2 * 2 * 4, -0.5, 0.13), &[2, 2, 4], true);
    let x2 = f64_tensor(&seq_f64(2 * 3 * 4, -0.6, 0.09), &[1, 2, 3, 4], true);
    let x3 = f64_tensor(&seq_f64(2 * 2 * 3 * 2, -0.4, 0.11), &[1, 2, 2, 3, 2], true);

    gradcheck(
        |ins| interpolate(&ins[0], Some(&[5, 3]), None, InterpolateMode::Nearest, None),
        &[&x2],
        GradcheckConfig::default(),
    )
    .unwrap();

    for ac in [false, true] {
        gradcheck(
            |ins| interpolate(&ins[0], Some(&[6]), None, InterpolateMode::Linear, Some(ac)),
            &[&x1],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                interpolate(
                    &ins[0],
                    Some(&[5, 3]),
                    None,
                    InterpolateMode::Bilinear,
                    Some(ac),
                )
            },
            &[&x2],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                interpolate(
                    &ins[0],
                    Some(&[5, 6]),
                    None,
                    InterpolateMode::Bicubic,
                    Some(ac),
                )
            },
            &[&x2],
            GradcheckConfig::default(),
        )
        .unwrap();
        gradcheck(
            |ins| {
                interpolate(
                    &ins[0],
                    Some(&[3, 2, 4]),
                    None,
                    InterpolateMode::Trilinear,
                    Some(ac),
                )
            },
            &[&x3],
            GradcheckConfig::default(),
        )
        .unwrap();
    }
}

#[test]
fn test_unfold_fold_and_pixel_shuffle_gradcheck() {
    let x = f64_tensor(&seq_f64(2 * 2 * 4 * 5, 0.1, 0.05), &[2, 2, 4, 5], true);
    let cols = unfold_im2col(&x, [2, 3], [1, 1], [1, 0], [2, 1]).unwrap();
    // H_out = (4 + 2 - 2)/2 + 1 = 3, W_out = (5 + 0 - 3)/1 + 1 = 3 => L = 9, C*kH*kW = 12
    assert_eq!(cols.dims(), &[2, 12, 9]);

    // Fold of all-ones unfolded equals overlap multiplicity
    let ones = f64_tensor(&[1.0; 3 * 3], &[1, 1, 3, 3], false);
    let u_ones = unfold_im2col(&ones, [2, 2], [1, 1], [0, 0], [1, 1]).unwrap();
    let folded = fold_col2im(&u_ones, [3, 3], [2, 2], [1, 1], [0, 0], [1, 1]).unwrap();
    assert_close_f64(
        &folded.to_f64_vec().unwrap(),
        &[1.0, 2.0, 1.0, 2.0, 4.0, 2.0, 1.0, 2.0, 1.0],
        1e-12,
        "fold overlap counts",
    );

    gradcheck(
        |ins| unfold_im2col(&ins[0], [2, 2], [1, 2], [1, 0], [1, 2]),
        &[&x],
        GradcheckConfig::default(),
    )
    .unwrap();

    let cols_leaf = f64_tensor(&seq_f64(2 * 8 * 6, -0.3, 0.04), &[2, 8, 6], true);
    gradcheck(
        |ins| fold_col2im(&ins[0], [4, 4], [2, 2], [1, 1], [0, 0], [1, 2]),
        &[&cols_leaf],
        GradcheckConfig::default(),
    )
    .unwrap();

    // PixelShuffle / PixelUnshuffle exact inverse & multi-batch gradcheck
    let ps_in = f64_tensor(&seq_f64(2 * 8 * 2 * 3, -0.5, 0.03), &[2, 1, 8, 2, 3], true);
    let shuffled = pixel_shuffle(&ps_in, 2).unwrap();
    assert_eq!(shuffled.dims(), &[2, 1, 2, 4, 6]);
    let roundtrip = pixel_unshuffle(&shuffled, 2).unwrap();
    assert_eq!(roundtrip.dims(), ps_in.dims());
    assert_close_f64(
        &roundtrip.to_f64_vec().unwrap(),
        &ps_in.to_f64_vec().unwrap(),
        1e-12,
        "pixel_shuffle/unshuffle roundtrip",
    );

    gradcheck(
        |ins| pixel_shuffle(&ins[0], 2),
        &[&ps_in],
        GradcheckConfig::default(),
    )
    .unwrap();
    let pu_in = f64_tensor(&seq_f64(2 * 3 * 4 * 6, -0.2, 0.02), &[2, 3, 4, 6], true);
    gradcheck(
        |ins| pixel_unshuffle(&ins[0], 2),
        &[&pu_in],
        GradcheckConfig::default(),
    )
    .unwrap();
}

#[test]
fn test_error_contracts_and_meta_dry_run() {
    // 1) ConvTranspose output_padding >= stride && output_padding >= dilation
    let x = f32_tensor(&[1.0; 4], &[1, 1, 2, 2], Device::Cpu, false);
    let w = f32_tensor(&[1.0; 4], &[1, 1, 2, 2], Device::Cpu, false);
    let bad_p = ConvTranspose2dParams {
        stride: [2, 2],
        padding: [0, 0],
        output_padding: [2, 0],
        dilation: [1, 1],
        groups: 1,
    };
    assert!(matches!(
        conv_transpose2d(&x, &w, None, bad_p),
        Err(FireError::InvalidArgument(_))
    ));

    // 2) interpolate align_corners rejected on Nearest + both/neither size/scale_factor
    assert!(matches!(
        interpolate(
            &x,
            Some(&[4, 4]),
            None,
            InterpolateMode::Nearest,
            Some(false)
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        interpolate(
            &x,
            Some(&[4, 4]),
            Some(&[2.0]),
            InterpolateMode::Bilinear,
            Some(false)
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        interpolate(&x, None, None, InterpolateMode::Bilinear, None),
        Err(FireError::InvalidArgument(_))
    ));

    // 3) pixel_shuffle / pixel_unshuffle invalid args
    assert!(matches!(
        pixel_shuffle(&x, 0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        pixel_shuffle(&x, 2),
        Err(FireError::InvalidArgument(_))
    )); // C=1 not div by 4
    let x_odd = f32_tensor(&[1.0; 9], &[1, 1, 3, 3], Device::Cpu, false);
    assert!(matches!(
        pixel_unshuffle(&x_odd, 0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        pixel_unshuffle(&x_odd, 2),
        Err(FireError::InvalidArgument(_))
    ));

    // 4) embedding_bag contract errors
    let ew = f32_tensor(&[1.0; 12], &[4, 3], Device::Cpu, false);
    let eidx_1d = i32_tensor(&[0, 1, 2], &[3], Device::Cpu);
    let eidx_2d = i32_tensor(&[0, 1, 2, 3], &[2, 2], Device::Cpu);
    let eoff = i32_tensor(&[0, 2], &[2], Device::Cpu);
    let epsw = f32_tensor(&[1.0; 3], &[3], Device::Cpu, false);
    assert!(matches!(
        embedding_bag(
            &ew,
            &eidx_1d,
            Some(&eoff),
            EmbeddingBagMode::Mean,
            Some(&epsw),
            None
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        embedding_bag(
            &ew,
            &eidx_2d,
            Some(&eoff),
            EmbeddingBagMode::Sum,
            None,
            None
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        embedding_bag(&ew, &eidx_1d, None, EmbeddingBagMode::Sum, None, None),
        Err(FireError::InvalidArgument(_))
    ));
    let oob_idx = i32_tensor(&[0, 9], &[2], Device::Cpu);
    assert!(matches!(
        embedding_bag(
            &ew,
            &oob_idx,
            Some(&eoff),
            EmbeddingBagMode::Sum,
            None,
            None
        ),
        Err(FireError::OutOfBounds(_))
    ));

    // 5) batch_norm1d / instance_norm error contracts
    let bn_x = f32_tensor(&[1.0; 6], &[3, 2], Device::Cpu, false);
    assert!(matches!(
        batch_norm1d(&bn_x, None, None, None, None, false, 0.1, 1e-5),
        Err(FireError::InvalidArgument(_))
    ));
    let in_x1 = f32_tensor(&[1.0; 4], &[2, 2, 1], Device::Cpu, false);
    assert!(matches!(
        instance_norm(&in_x1, None, None, None, None, true, 0.1, 1e-5),
        Err(FireError::InvalidArgument(_))
    ));

    // 6) Device::Meta zero-byte dry-run checks
    let mx3 = Tensor::zeros(&[2, 4, 4, 4, 4], DType::F32, Device::Meta).unwrap();
    let mw3 = Tensor::zeros(&[6, 2, 3, 3, 3], DType::F32, Device::Meta).unwrap();
    let my3 = conv3d(
        &mx3,
        &mw3,
        None,
        Conv3dParams {
            stride: [1, 1, 1],
            padding: [1, 1, 1],
            dilation: [1, 1, 1],
            groups: 2,
        },
    )
    .unwrap();
    assert_eq!(my3.device(), Device::Meta);
    assert_eq!(my3.dims(), &[2, 6, 4, 4, 4]);

    let mxt = Tensor::zeros(&[2, 4, 3, 3], DType::F32, Device::Meta).unwrap();
    let mwt = Tensor::zeros(&[4, 3, 2, 2], DType::F32, Device::Meta).unwrap();
    let myt = conv_transpose2d(
        &mxt,
        &mwt,
        None,
        ConvTranspose2dParams {
            stride: [2, 2],
            padding: [0, 0],
            output_padding: [1, 1],
            dilation: [1, 1],
            groups: 2,
        },
    )
    .unwrap();
    assert_eq!(myt.dims(), &[2, 6, 7, 7]);

    let m_ap = adaptive_avg_pool2d(&mxt, [2, 5]).unwrap();
    assert_eq!(m_ap.dims(), &[2, 4, 2, 5]);
    let (m_mp, m_mi) = adaptive_max_pool2d(&mxt, [2, 5]).unwrap();
    assert_eq!(m_mp.dims(), &[2, 4, 2, 5]);
    assert_eq!(m_mi.dtype(), DType::I32);
    let m_int = interpolate(
        &mxt,
        Some(&[6, 6]),
        None,
        InterpolateMode::Bilinear,
        Some(false),
    )
    .unwrap();
    assert_eq!(m_int.dims(), &[2, 4, 6, 6]);
    let m_ps = pixel_shuffle(&mxt, 2).unwrap();
    assert_eq!(m_ps.dims(), &[2, 1, 6, 6]);
    let m_pu = pixel_unshuffle(&m_ps, 2).unwrap();
    assert_eq!(m_pu.dims(), &[2, 4, 3, 3]);

    // Meta backward + release_variables() double-backward check
    let mx_req = Tensor::zeros(&[1, 2, 3, 3], DType::F32, Device::Meta)
        .unwrap()
        .with_requires_grad(true);
    let my_meta = interpolate(
        &mx_req,
        Some(&[4, 4]),
        None,
        InterpolateMode::Bilinear,
        Some(false),
    )
    .unwrap();
    my_meta.sum_dims(&[], false).unwrap().backward().unwrap();
    assert_eq!(mx_req.grad().unwrap().dims(), &[1, 2, 3, 3]);
    // Second backward without retain_graph must fail because release_variables() cleared SavedSlot
    let loss_cpu = conv_transpose1d(
        &f32_tensor(&[1.0; 4], &[1, 2, 2], Device::Cpu, true),
        &f32_tensor(&[0.5; 4], &[2, 1, 2], Device::Cpu, true),
        None,
        ConvTranspose1dParams::default(),
    )
    .unwrap()
    .sum_dims(&[], false)
    .unwrap();
    loss_cpu.backward().unwrap();
    assert!(
        loss_cpu.backward().is_err(),
        "SavedSlot must be released after backward"
    );
}
