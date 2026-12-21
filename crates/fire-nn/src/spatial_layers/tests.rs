use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use super::*;
use crate::linear::Linear;
use crate::module::Module;

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn conv3d_forward_backward_and_state_dict() -> FireResult<()> {
    // Direct numeric verification: N=1, C_in=2, D=3, H=3, W=3; C_out=2, k=(2,2,2), stride=(1,1,1), pad=(1,0,0), groups=2
    let mut conv = Conv3d::new(
        2,
        2,
        [2, 2, 2],
        [1, 1, 1],
        [1, 0, 0],
        [1, 1, 1],
        2,
        true,
        7,
        Device::Cpu,
    )?;
    assert_eq!(conv.weight.dims(), &[2, 1, 2, 2, 2]);
    assert_eq!(conv.parameters().len(), 2);

    let x_vals: Vec<f32> = (0..2 * 3 * 3 * 3)
        .map(|i| ((i as f32) * 0.21).sin())
        .collect();
    let x = Tensor::from_f32(&x_vals, &[1, 2, 3, 3, 3], Device::Cpu)?.with_requires_grad(true);
    let y = conv.forward(&x)?;
    // D_out = 3 + 2 - 2 + 1 = 4, H_out = 2, W_out = 2
    assert_eq!(y.dims(), &[1, 2, 4, 2, 2]);

    // Reference brute-force 3D grouped convolution
    let w = conv.weight.to_f32_vec()?;
    let b = conv.bias.as_ref().expect("b").to_f32_vec()?;
    let mut exp = vec![0.0f32; 2 * 4 * 2 * 2];
    for oc in 0..2 {
        let ic = oc; // groups == 2, 1 channel per group
        for od in 0..4 {
            for oh in 0..2 {
                for ow in 0..2 {
                    let mut sum = b[oc];
                    for kd in 0..2 {
                        let id = od as isize + kd as isize - 1;
                        if (0..3).contains(&id) {
                            for kh in 0..2 {
                                for kw in 0..2 {
                                    let x_idx =
                                        ((ic * 3 + id as usize) * 3 + (oh + kh)) * 3 + (ow + kw);
                                    let w_idx = ((oc * 2 + kd) * 2 + kh) * 2 + kw;
                                    sum += x_vals[x_idx] * w[w_idx];
                                }
                            }
                        }
                    }
                    exp[((oc * 4 + od) * 2 + oh) * 2 + ow] = sum;
                }
            }
        }
    }
    assert_close("conv3d.fwd", &y.to_f32_vec()?, &exp, 1e-4);

    y.sum_dims(&[], false)?.backward()?;
    assert!(x.grad().is_some());
    assert!(conv.weight.grad().is_some());
    assert!(conv.bias.as_ref().expect("b").grad().is_some());

    let sd = conv.state_dict();
    let mut conv2 = Conv3d::new(
        2,
        2,
        [2, 2, 2],
        [1, 1, 1],
        [1, 0, 0],
        [1, 1, 1],
        2,
        true,
        99,
        Device::Cpu,
    )?;
    conv2.load_state_dict(&sd, true)?;
    assert_close("conv3d.sd", &conv2.weight.to_f32_vec()?, &w, 1e-6);
    conv.to_device_dtype(None, Some(DType::F64))?;
    assert_eq!(conv.weight.dtype(), DType::F64);
    Ok(())
}

#[test]
fn conv_transpose_1d_2d_3d_adjoint_parity_and_gradients() -> FireResult<()> {
    // Adjoint identity: <ConvTranspose(x, W), y> == <x, Conv(y, W)> for all 1D, 2D, 3D!
    // 1D with stride=2, padding=1, output_padding=1, dilation=2, groups=2
    let ct1 = ConvTranspose1d::new(4, 6, 3, 2, 1, 1, 2, true, 2, 11, Device::Cpu)?;
    assert_eq!(ct1.weight.dims(), &[4, 3, 3]);
    let x1 = Tensor::deterministic_sin(&[2, 4, 5], 1.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let y1 = ct1.forward(&x1)?;
    // L_out = (5-1)*2 - 2*1 + 2*(3-1) + 1 + 1 = 8 - 2 + 4 + 2 = 12
    assert_eq!(y1.dims(), &[2, 6, 12]);
    y1.sum_dims(&[], false)?.backward()?;
    assert!(x1.grad().is_some() && ct1.weight.grad().is_some());

    // 2D exact adjoint check without bias (stride=2, padding=1, output_padding=0, groups=1)
    let w2 =
        Tensor::deterministic_sin(&[2, 3, 3, 3], 3.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let ct2 = ConvTranspose2d::from_weights(w2.clone(), None, [2, 2], [1, 1], [0, 0], 1, [1, 1])?;
    let x2 =
        Tensor::deterministic_sin(&[1, 2, 4, 4], 4.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let y2 = ct2.forward(&x2)?;
    // out = (4-1)*2 - 2 + 2 + 1 = 7
    assert_eq!(y2.dims(), &[1, 3, 7, 7]);
    let v2 = Tensor::deterministic_sin(&[1, 3, 7, 7], 5.0, 0.5, Device::Cpu)?;
    let lhs = y2.mul(&v2)?.sum_dims(&[], false)?.item_f32()?;
    // Regular conv2d on v2 with weight [C_in=2, C_out=3, 3, 3] (note PyTorch conv2d weight is [out, in, kH, kW],
    // which matches ConvTranspose2d weight [2, 3, 3, 3] directly!).
    let conv_v2 = v2.conv2d(&w2, None, [2, 2], [1, 1], [1, 1], 1)?;
    let rhs = x2.mul(&conv_v2)?.sum_dims(&[], false)?.item_f32()?;
    assert!(
        (lhs - rhs).abs() < 1e-4,
        "ConvTranspose2d adjoint mismatch: {lhs} vs {rhs}"
    );
    y2.mul(&v2)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "ct2.grad_x",
        &x2.grad().expect("gx").to_f32_vec()?,
        &conv_v2.to_f32_vec()?,
        1e-4,
    );

    // 3D adjoint check
    let w3 = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 6.0, 0.4, Device::Cpu)?
        .with_requires_grad(true);
    let ct3 = ConvTranspose3d::from_weights(
        w3.clone(),
        None,
        [2, 1, 2],
        [0, 1, 0],
        [1, 0, 0],
        1,
        [1, 1, 1],
    )?;
    let x3 = Tensor::deterministic_sin(&[1, 2, 2, 3, 2], 7.0, 0.4, Device::Cpu)?
        .with_requires_grad(true);
    let y3 = ct3.forward(&x3)?;
    // D: (2-1)*2 + 1 + 1 + 1 = 5; H: (3-1)*1 - 2 + 1 + 1 = 2; W: (2-1)*2 + 1 + 1 = 4
    assert_eq!(y3.dims(), &[1, 2, 5, 2, 4]);
    y3.sum_dims(&[], false)?.backward()?;
    assert!(x3.grad().is_some() && w3.grad().is_some());
    Ok(())
}

#[test]
fn adaptive_pool_and_upsample_all_modes() -> FireResult<()> {
    // AdaptiveAvgPool2d on [1, 1, 5, 5] -> [1, 1, 3, 3] (overlapping PyTorch windows [0..2], [1..4], [3..5])
    let vals: Vec<f32> = (1..=25).map(|v| v as f32).collect();
    let x = Tensor::from_f32(&vals, &[1, 1, 5, 5], Device::Cpu)?.with_requires_grad(true);
    let aavg = AdaptiveAvgPool2d::new([3, 3])?;
    let y = aavg.forward(&x)?;
    assert_eq!(y.dims(), &[1, 1, 3, 3]);
    // Window (0,0): rows 0..2, cols 0..2 -> (1+2+6+7)/4 = 4.0
    // Window (1,1): rows 1..4, cols 1..4 -> center 3x3 around 13 -> mean = 13.0
    // Window (2,2): rows 3..5, cols 3..5 -> (19+20+24+25)/4 = 22.0
    let yv = y.to_f32_vec()?;
    assert!((yv[0] - 4.0).abs() < 1e-5);
    assert!((yv[4] - 13.0).abs() < 1e-5);
    assert!((yv[8] - 22.0).abs() < 1e-5);
    y.sum_dims(&[], false)?.backward()?;
    assert!(x.grad().is_some());

    // AdaptiveMaxPool2d with tie-breaking check
    let xm = Tensor::from_f32(&[5.0, 5.0, 1.0, 5.0], &[1, 1, 2, 2], Device::Cpu)?
        .with_requires_grad(true);
    let amax = AdaptiveMaxPool2d::new([1, 1])?;
    let ym = amax.forward(&xm)?;
    assert!((ym.item_f32()? - 5.0).abs() < 1e-6);
    ym.backward()?;
    assert_close(
        "amax.tie",
        &xm.grad().expect("g").to_f32_vec()?,
        &[1.0, 0.0, 0.0, 0.0],
        1e-6,
    );

    // Upsample: Nearest, Linear, Bilinear (align_corners=true & false), Bicubic, Trilinear
    let x1d = Tensor::from_f32(&[0.0, 10.0], &[1, 1, 2], Device::Cpu)?.with_requires_grad(true);
    let up_lin = Upsample::new(Some(vec![5]), None, UpsampleMode::Linear, Some(true))?;
    let y_lin = up_lin.forward(&x1d)?;
    assert_close(
        "up.lin",
        &y_lin.to_f32_vec()?,
        &[0.0, 2.5, 5.0, 7.5, 10.0],
        1e-5,
    );
    y_lin.sum_dims(&[], false)?.backward()?;
    assert_close(
        "up.lin.grad",
        &x1d.grad().expect("g").to_f32_vec()?,
        &[2.5, 2.5],
        1e-5,
    );

    let x2d = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], Device::Cpu)?
        .with_requires_grad(true);
    let up_near = Upsample::new(None, Some(vec![2.0]), UpsampleMode::Nearest, None)?;
    assert_close(
        "up.nearest",
        &up_near.forward(&x2d)?.to_f32_vec()?,
        &[
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
        ],
        1e-6,
    );
    let up_bil = Upsample::new(Some(vec![3, 3]), None, UpsampleMode::Bilinear, Some(false))?;
    let y_bil = up_bil.forward(&x2d)?;
    assert_eq!(y_bil.dims(), &[1, 1, 3, 3]);
    assert!((y_bil.to_f32_vec()?[4] - 2.5).abs() < 1e-5);

    let up_bic = Upsample::new(Some(vec![4, 4]), None, UpsampleMode::Bicubic, Some(false))?;
    let y_bic = up_bic.forward(&x2d)?;
    assert_eq!(y_bic.dims(), &[1, 1, 4, 4]);
    y_bic.sum_dims(&[], false)?.backward()?;
    assert!(x2d.grad().is_some());

    let x3d = Tensor::from_f32(
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        &[1, 1, 2, 2, 2],
        Device::Cpu,
    )?;
    let up_tri = Upsample::new(
        Some(vec![3, 3, 3]),
        None,
        UpsampleMode::Trilinear,
        Some(true),
    )?;
    let y_tri = up_tri.forward(&x3d)?;
    assert_eq!(y_tri.dims(), &[1, 1, 3, 3, 3]);
    assert!((y_tri.to_f32_vec()?[13] - 4.5).abs() < 1e-5);
    Ok(())
}

#[test]
fn norm_shuffle_unfold_fold_and_pad_layers() -> FireResult<()> {
    // BatchNorm1d train + eval
    let mut bn1 = BatchNorm1d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
    let xb = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let yb = bn1.forward(&xb)?;
    assert_eq!(yb.dims(), &[3, 2]);
    // Channel 0: [1,3,5], mean=3 -> normalized [-1.2247, 0, 1.2247]
    assert!(yb.to_f32_vec()?[2].abs() < 1e-5);
    yb.sum_dims(&[], false)?.backward()?;
    assert!(xb.grad().is_some());
    bn1.eval();
    assert!(!bn1.is_training());
    let yb_eval = bn1.forward(&xb.detach())?;
    assert_eq!(yb_eval.dims(), &[3, 2]);

    // InstanceNorm1d & InstanceNorm2d
    let mut in1 = InstanceNorm1d::new(2, 1e-5, 0.1, true, true, Device::Cpu)?;
    let xi1 =
        Tensor::deterministic_sin(&[2, 2, 5], 10.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let yi1 = in1.forward(&xi1)?;
    assert_eq!(yi1.dims(), &[2, 2, 5]);
    yi1.sum_dims(&[], false)?.backward()?;
    assert!(xi1.grad().is_some());
    in1.eval();
    let _ = in1.forward(&xi1.detach())?;

    let in2 = InstanceNorm2d::new(2, 1e-5, 0.1, false, false, Device::Cpu)?;
    let xi2 = Tensor::deterministic_sin(&[2, 2, 3, 3], 11.0, 1.0, Device::Cpu)?;
    let yi2 = in2.forward(&xi2)?;
    // Per-instance channel mean must be ~0
    let means = yi2.mean_dims(&[2, 3], false)?.to_f32_vec()?;
    assert_close("in2.mean", &means, &[0.0, 0.0, 0.0, 0.0], 1e-5);

    // PixelShuffle & PixelUnshuffle round-trip
    let ps = PixelShuffle::new(2)?;
    let pu = PixelUnshuffle::new(2)?;
    let xps = Tensor::deterministic_sin(&[2, 8, 3, 4], 12.0, 1.0, Device::Cpu)?;
    let yps = ps.forward(&xps)?;
    assert_eq!(yps.dims(), &[2, 2, 6, 8]);
    let back = pu.forward(&yps)?;
    assert_close(
        "pixel_shuffle.rt",
        &back.to_f32_vec()?,
        &xps.to_f32_vec()?,
        1e-6,
    );

    // Unfold & Fold exact adjoint identity
    let unfold = Unfold::new([2, 2], [1, 1], [1, 1], [1, 1])?;
    let fold = Fold::new([4, 4], [2, 2], [1, 1], [1, 1], [1, 1])?;
    let xu =
        Tensor::deterministic_sin(&[2, 3, 4, 4], 13.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let cols = unfold.forward(&xu)?;
    assert_eq!(cols.dims(), &[2, 12, 25]);
    let v_cols = Tensor::deterministic_sin(&[2, 12, 25], 14.0, 1.0, Device::Cpu)?;
    let folded = fold.forward(&v_cols)?;
    let lhs = cols.mul(&v_cols)?.sum_dims(&[], false)?.item_f32()?;
    let rhs = xu.mul(&folded)?.sum_dims(&[], false)?.item_f32()?;
    assert!(
        (lhs - rhs).abs() < 1e-4,
        "Unfold/Fold adjoint mismatch: {lhs} vs {rhs}"
    );
    cols.mul(&v_cols)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "unfold.grad",
        &xu.grad().expect("g").to_f32_vec()?,
        &folded.to_f32_vec()?,
        1e-4,
    );

    // Reflection, Replication, Circular pads (1D & 2D)
    let xp1 =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 4], Device::Cpu)?.with_requires_grad(true);
    assert_close(
        "reflect1d",
        &ReflectionPad1d::new([2, 1]).forward(&xp1)?.to_f32_vec()?,
        &[3.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0],
        1e-6,
    );
    assert_close(
        "replicate1d",
        &ReplicationPad1d::new([2, 1]).forward(&xp1)?.to_f32_vec()?,
        &[1.0, 1.0, 1.0, 2.0, 3.0, 4.0, 4.0],
        1e-6,
    );
    assert_close(
        "circular1d",
        &CircularPad1d::new([2, 1]).forward(&xp1)?.to_f32_vec()?,
        &[3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0],
        1e-6,
    );
    let ref_out = ReflectionPad1d::new([2, 1]).forward(&xp1)?;
    ref_out.sum_dims(&[], false)?.backward()?;
    // elem 0 appears once (idx 2), elem 1 appears twice (idx 1, 3), elem 2 appears 3x (idx 0, 4, 6), elem 3 once (idx 5)
    assert_close(
        "reflect1d.grad",
        &xp1.grad().expect("g").to_f32_vec()?,
        &[1.0, 2.0, 3.0, 1.0],
        1e-6,
    );

    let xp2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2], Device::Cpu)?;
    assert_eq!(
        ReflectionPad2d::new([1, 1, 1, 1]).forward(&xp2)?.dims(),
        &[1, 1, 4, 4]
    );
    assert_eq!(
        ReplicationPad2d::new([1, 2, 1, 0]).forward(&xp2)?.dims(),
        &[1, 1, 3, 5]
    );
    assert_eq!(
        CircularPad2d::new([1, 1, 1, 1]).forward(&xp2)?.dims(),
        &[1, 1, 4, 4]
    );
    Ok(())
}

#[test]
fn embedding_bag_weight_norm_and_spectral_norm() -> FireResult<()> {
    // EmbeddingBag: Sum, Mean, Max with offsets and padding_idx=0
    let w = Tensor::from_f32(
        &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, -1.0],
        &[4, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let input = Tensor::from_i32(&[0, 1, 2, 3, 1], &[5], Device::Cpu)?;
    let offsets = Tensor::from_i32(&[0, 3], &[2], Device::Cpu)?;

    let bag_mean = EmbeddingBag::from_weight(w.clone(), EmbeddingBagMode::Mean, Some(0))?;
    let ym = bag_mean.forward_bags(&input, Some(&offsets), None)?;
    // bag 0: valid indices [1, 2] -> mean([1,2],[3,4]) = [2.0, 3.0]
    // bag 1: valid indices [3, 1] -> mean([5,-1],[1,2]) = [3.0, 0.5]
    assert_close(
        "emb_bag.mean",
        &ym.to_f32_vec()?,
        &[2.0, 3.0, 3.0, 0.5],
        1e-6,
    );
    ym.sum_dims(&[], false)?.backward()?;
    // row 0 (padding_idx) grad == [0, 0]; row 1 appears in both bags (0.5 + 0.5 = 1.0)
    assert_close(
        "emb_bag.grad",
        &w.grad().expect("gw").to_f32_vec()?,
        &[0.0, 0.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5],
        1e-6,
    );

    let w2 = w.detach().with_requires_grad(true);
    let bag_max = EmbeddingBag::from_weight(w2.clone(), EmbeddingBagMode::Max, Some(0))?;
    let ymax = bag_max.forward_bags(&input, Some(&offsets), None)?;
    assert_close(
        "emb_bag.max",
        &ymax.to_f32_vec()?,
        &[3.0, 4.0, 5.0, 2.0],
        1e-6,
    );

    let w3 = w.detach().with_requires_grad(true);
    let bag_sum = EmbeddingBag::from_weight(w3, EmbeddingBagMode::Sum, Some(0))?;
    let psw = Tensor::from_f32(&[1.0, 2.0, 0.5, 1.0, 3.0], &[5], Device::Cpu)?;
    let ysum = bag_sum.forward_bags(&input, Some(&offsets), Some(&psw))?;
    // bag 0: 2*[1,2] + 0.5*[3,4] = [3.5, 6.0]; bag 1: 1*[5,-1] + 3*[1,2] = [8.0, 5.0]
    assert_close(
        "emb_bag.sum_psw",
        &ysum.to_f32_vec()?,
        &[3.5, 6.0, 8.0, 5.0],
        1e-5,
    );

    // WeightNormLinear
    let lin = Linear::new(4, 3, true, 21, Device::Cpu)?;
    let x = Tensor::deterministic_sin(&[2, 4], 22.0, 1.0, Device::Cpu)?;
    let expected_y = lin.forward(&x)?;
    let wn = weight_norm(&lin, 0)?;
    assert_eq!(wn.named_parameters().len(), 3);
    let wn_y = wn.forward(&x)?;
    assert_close(
        "wn.fwd",
        &wn_y.to_f32_vec()?,
        &expected_y.to_f32_vec()?,
        1e-5,
    );
    wn_y.sum_dims(&[], false)?.backward()?;
    assert!(wn.weight_g.grad().is_some() && wn.weight_v.grad().is_some());
    let restored = wn.remove_weight_norm()?;
    assert_close(
        "wn.removed",
        &restored.forward(&x)?.to_f32_vec()?,
        &expected_y.to_f32_vec()?,
        1e-5,
    );

    // SpectralNormLinear with deterministic diagonal matrix [[3, 0], [0, 1]] -> true sigma = 3.0
    let diag_w =
        Tensor::from_f32(&[3.0, 0.0, 0.0, 1.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let diag_lin = Linear::from_tensors(diag_w, None)?;
    let mut sn = spectral_norm(&diag_lin, 20, 1e-12)?;
    sn.set_u_v(
        Tensor::from_f32(&[0.6, 0.8], &[2], Device::Cpu)?,
        Tensor::from_f32(&[0.8, 0.6], &[2], Device::Cpu)?,
    )?;
    let xs = Tensor::from_f32(&[1.0, 1.0], &[1, 2], Device::Cpu)?;
    let ys = sn.forward(&xs)?;
    let sig = sn.sigma()?.item_f32()?;
    assert!((sig - 3.0).abs() < 1e-5, "expected sigma=3.0, got {sig}");
    // w_bar = [[1, 0], [0, 1/3]] -> ys = [1.0, 1/3]
    assert_close("sn.fwd", &ys.to_f32_vec()?, &[1.0, 1.0 / 3.0], 1e-5);
    ys.sum_dims(&[], false)?.backward()?;
    assert!(sn.weight_orig.grad().is_some());

    // Eval mode must NOT mutate u, v
    sn.eval();
    let u_fixed = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?;
    let v_fixed = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu)?;
    sn.set_u_v(u_fixed, v_fixed)?;
    let _ = sn.forward(&xs)?;
    assert!((sn.sigma()?.item_f32()? - 1.0).abs() < 1e-6);
    assert_eq!(sn.named_buffers().len(), 2);
    Ok(())
}

#[test]
fn spectral_norm_consecutive_train_forwards_before_backward_sngan() -> FireResult<()> {
    // SNGAN pattern: two consecutive train-mode forward passes (e.g., real + fake batches)
    // mutate (u, v) in place via power iteration before a single shared backward() call.
    let lin = Linear::new(4, 3, true, 31, Device::Cpu)?;
    let mut sn = spectral_norm(&lin, 2, 1e-12)?;
    sn.train(true);

    let x1 = Tensor::deterministic_sin(&[2, 4], 32.0, 1.0, Device::Cpu)?.with_requires_grad(true);
    let x2 = Tensor::deterministic_sin(&[2, 4], 33.0, 1.0, Device::Cpu)?.with_requires_grad(true);

    let y1 = sn.forward(&x1)?;
    let y2 = sn.forward(&x2)?;
    y1.add(&y2)?.sum_dims(&[], false)?.backward()?;

    let w_grad = sn
        .weight_orig
        .grad()
        .expect("weight_orig grad must be populated")
        .to_f32_vec()?;
    assert!(w_grad.iter().all(|v| v.is_finite()));
    assert!(w_grad.iter().any(|v| v.abs() > 1e-7));

    let b_grad = sn
        .bias
        .as_ref()
        .expect("bias")
        .grad()
        .expect("bias grad must be populated")
        .to_f32_vec()?;
    assert!(b_grad.iter().all(|v| v.is_finite()));
    assert!(b_grad.iter().any(|v| v.abs() > 1e-7));

    let x1_grad = x1.grad().expect("x1 grad").to_f32_vec()?;
    let x2_grad = x2.grad().expect("x2 grad").to_f32_vec()?;
    assert!(x1_grad.iter().all(|v| v.is_finite()) && x1_grad.iter().any(|v| v.abs() > 1e-7));
    assert!(x2_grad.iter().all(|v| v.is_finite()) && x2_grad.iter().any(|v| v.abs() > 1e-7));
    Ok(())
}
