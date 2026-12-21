use std::collections::BTreeMap;

use fire_backend::StorageBuffer;
use fire_tensor::{no_grad, Storage, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::*;
use crate::conv_norm::{BatchNorm2d, Conv2d};
use crate::linear::Linear;
use crate::module::Module;
use crate::spatial_layers::{spectral_norm, weight_norm, BatchNorm1d, ConvTranspose2d};

fn assert_close_f32(actual: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(actual.len(), expected.len());
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "idx {i}: actual={a}, expected={e}, tol={tol}"
        );
    }
}

#[test]
fn parameters_vector_roundtrip_and_validation() -> FireResult<()> {
    let p0 =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let p1 = Tensor::from_f32(&[-1.5, 2.5], &[2], Device::Cpu)?.with_requires_grad(true);
    let v = parameters_to_vector(&[p0.clone(), p1.clone()])?;
    assert_eq!(v.dims(), &[6]);
    assert_close_f32(&v.to_f32_vec()?, &[1.0, 2.0, 3.0, 4.0, -1.5, 2.5], 1e-6);

    let updated = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[6], Device::Cpu)?;
    vector_to_parameters(&updated, &[p0.clone(), p1.clone()])?;
    assert_close_f32(&p0.to_f32_vec()?, &[10.0, 20.0, 30.0, 40.0], 1e-6);
    assert_close_f32(&p1.to_f32_vec()?, &[50.0, 60.0], 1e-6);

    assert!(matches!(
        parameters_to_vector(&[]),
        Err(FireError::InvalidArgument(_))
    ));
    let wrong_len = Tensor::zeros(&[5], DType::F32, Device::Cpu)?;
    assert!(matches!(
        vector_to_parameters(&wrong_len, &[p0, p1]),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn fuse_conv_bn_and_linear_bn_match_eval_composition() -> FireResult<()> {
    // Conv2d + BatchNorm2d eval parity
    let conv = Conv2d::new(
        3,
        4,
        [3, 3],
        [1, 1],
        [1, 1],
        [1, 1],
        1,
        true,
        11,
        Device::Cpu,
    )?;
    let mut bn = BatchNorm2d::new(4, 1e-5, 0.1, Device::Cpu)?;
    no_grad(|| -> FireResult<()> {
        bn.running_mean.copy_(&Tensor::from_f32(
            &[0.2, -0.3, 0.5, -0.1],
            &[4],
            Device::Cpu,
        )?)?;
        bn.running_var
            .copy_(&Tensor::from_f32(&[0.8, 1.5, 0.4, 2.0], &[4], Device::Cpu)?)?;
        bn.weight.copy_(&Tensor::from_f32(
            &[1.2, 0.7, -0.5, 1.8],
            &[4],
            Device::Cpu,
        )?)?;
        bn.bias.copy_(&Tensor::from_f32(
            &[0.1, -0.2, 0.3, -0.4],
            &[4],
            Device::Cpu,
        )?)?;
        Ok(())
    })?;
    bn.eval();

    let (fw, fb) = fuse_conv_bn_weights(
        &conv.weight,
        conv.bias.as_ref(),
        &bn.running_mean,
        &bn.running_var,
        f64::from(bn.eps),
        Some(&bn.weight),
        Some(&bn.bias),
        false,
    )?;
    let fused = Conv2d::from_weights(fw, Some(fb), [1, 1], [1, 1], [1, 1], 1)?;

    let x = Tensor::deterministic_sin(&[2, 3, 5, 5], 19.0, 0.9, Device::Cpu)?;
    let y_ref = bn.forward(&conv.forward(&x)?)?;
    let y_fused = fused.forward(&x)?;
    assert_close_f32(&y_fused.to_f32_vec()?, &y_ref.to_f32_vec()?, 1e-4);

    // ConvTranspose2d + BatchNorm2d eval parity (transpose = true)
    let ct = ConvTranspose2d::new(
        3,
        4,
        [3, 3],
        [1, 1],
        [0, 0],
        [0, 0],
        1,
        true,
        [1, 1],
        23,
        Device::Cpu,
    )?;
    let (ct_fw, ct_fb) = fuse_conv_bn_weights(
        &ct.weight,
        ct.bias.as_ref(),
        &bn.running_mean,
        &bn.running_var,
        f64::from(bn.eps),
        Some(&bn.weight),
        Some(&bn.bias),
        true,
    )?;
    let ct_fused =
        ConvTranspose2d::from_weights(ct_fw, Some(ct_fb), [1, 1], [0, 0], [0, 0], 1, [1, 1])?;
    let y_ct_ref = bn.forward(&ct.forward(&x)?)?;
    let y_ct_fused = ct_fused.forward(&x)?;
    assert_close_f32(&y_ct_fused.to_f32_vec()?, &y_ct_ref.to_f32_vec()?, 1e-4);

    // Linear + BatchNorm1d eval parity
    let lin = Linear::new(5, 4, true, 31, Device::Cpu)?;
    let mut bn1 = BatchNorm1d::new(4, 1e-5, 0.1, true, true, Device::Cpu)?;
    no_grad(|| -> FireResult<()> {
        if let Some(ref rm) = bn1.running_mean {
            rm.copy_(&bn.running_mean)?;
        }
        if let Some(ref rv) = bn1.running_var {
            rv.copy_(&bn.running_var)?;
        }
        if let Some(ref w) = bn1.weight {
            w.copy_(&bn.weight)?;
        }
        if let Some(ref b) = bn1.bias {
            b.copy_(&bn.bias)?;
        }
        Ok(())
    })?;
    bn1.eval();

    let (l_fw, l_fb) = fuse_linear_bn_weights(
        lin.weight(),
        lin.bias(),
        &bn.running_mean,
        &bn.running_var,
        f64::from(bn1.eps),
        Some(&bn.weight),
        Some(&bn.bias),
    )?;
    let lin_fused = Linear::from_tensors(l_fw, Some(l_fb))?;
    let x1 = Tensor::deterministic_sin(&[3, 5], 41.0, 0.7, Device::Cpu)?;
    let y1_ref = bn1.forward(&lin.forward(&x1)?)?;
    let y1_fused = lin_fused.forward(&x1)?;
    assert_close_f32(&y1_fused.to_f32_vec()?, &y1_ref.to_f32_vec()?, 1e-4);

    // Shape mismatch validation
    let bad_rm = Tensor::zeros(&[5], DType::F32, Device::Cpu)?;
    assert!(matches!(
        fuse_conv_bn_weights(
            &conv.weight,
            None,
            &bad_rm,
            &bn.running_var,
            1e-5,
            None,
            None,
            false
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn remove_weight_and_spectral_norm_and_skip_init() -> FireResult<()> {
    let lin = Linear::new(6, 4, true, 7, Device::Cpu)?;
    let x = Tensor::deterministic_sin(&[2, 6], 13.0, 0.8, Device::Cpu)?;

    let wn = weight_norm(&lin, 0)?;
    let wn_w = remove_weight_norm_tensor(&wn.weight_g, &wn.weight_v, 0)?;
    assert_close_f32(
        &wn_w.to_f32_vec()?,
        &wn.effective_weight()?.to_f32_vec()?,
        1e-5,
    );
    let lin_from_wn = remove_weight_norm(&wn)?;
    assert_close_f32(
        &lin_from_wn.forward(&x)?.to_f32_vec()?,
        &wn.forward(&x)?.to_f32_vec()?,
        1e-5,
    );

    let mut sn = spectral_norm(&lin, 2, 1e-12)?;
    sn.eval();
    let sn_w = remove_spectral_norm_tensor(&sn.weight_orig, &sn.u, &sn.v, 1e-12)?;
    assert_close_f32(
        &sn_w.to_f32_vec()?,
        &sn.effective_weight()?.to_f32_vec()?,
        1e-5,
    );
    let lin_from_sn = remove_spectral_norm(&sn)?;
    assert_close_f32(
        &lin_from_sn.forward(&x)?.to_f32_vec()?,
        &sn.forward(&x)?.to_f32_vec()?,
        1e-5,
    );

    let meta_lin = skip_init(|dev| Linear::new(128, 64, true, 0, dev))?;
    assert_eq!(meta_lin.weight().device(), Device::Meta);
    assert_eq!(meta_lin.weight().dims(), &[64, 128]);
    assert!(meta_lin.weight().requires_grad());
    Ok(())
}

#[test]
fn lazy_conv_transpose_and_instance_norm_forward_and_state_dict() -> FireResult<()> {
    // LazyConvTranspose1d forward materialization + load_state_dict auto-materialization
    let lct1 = LazyConvTranspose1d::new(4, 3, 2, 1, 1, 1, true, 1, 5, Device::Cpu)?;
    assert!(!lct1.is_initialized());
    assert_eq!(lct1.in_channels(), None);
    let x1 = Tensor::deterministic_sin(&[2, 3, 6], 1.0, 0.5, Device::Cpu)?;
    let y1 = lct1.forward(&x1)?;
    assert!(lct1.is_initialized());
    assert_eq!(lct1.in_channels(), Some(3));
    assert_eq!(y1.dims(), &[2, 4, 12]);

    let mut lct1_loaded = LazyConvTranspose1d::new(4, 3, 2, 1, 1, 1, true, 1, 99, Device::Cpu)?;
    assert!(!lct1_loaded.is_initialized());
    lct1_loaded.load_state_dict(&lct1.state_dict(), true)?;
    assert!(lct1_loaded.is_initialized());
    assert_eq!(lct1_loaded.in_channels(), Some(3));
    assert_close_f32(
        &lct1_loaded.forward(&x1)?.to_f32_vec()?,
        &y1.to_f32_vec()?,
        1e-6,
    );

    // LazyConvTranspose2d explicit materialize + forward
    let lct2 = LazyConvTranspose2d::new(
        4,
        [3, 3],
        [2, 2],
        [1, 1],
        [1, 1],
        1,
        true,
        [1, 1],
        6,
        Device::Cpu,
    )?;
    lct2.materialize(3)?;
    assert_eq!(lct2.in_channels(), Some(3));
    let x2 = Tensor::deterministic_sin(&[1, 3, 4, 4], 2.0, 0.5, Device::Cpu)?;
    assert_eq!(lct2.forward(&x2)?.dims(), &[1, 4, 8, 8]);

    // LazyConvTranspose3d forward materialization
    let lct3 = LazyConvTranspose3d::new(
        2,
        [2, 2, 2],
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        1,
        false,
        [1, 1, 1],
        7,
        Device::Cpu,
    )?;
    let x3 = Tensor::deterministic_sin(&[1, 3, 2, 2, 2], 3.0, 0.5, Device::Cpu)?;
    assert_eq!(lct3.forward(&x3)?.dims(), &[1, 2, 3, 3, 3]);
    assert_eq!(lct3.in_channels(), Some(3));

    // LazyInstanceNorm1d / 2d / 3d forward & load_state_dict auto-materialization
    let lin1 = LazyInstanceNorm1d::new(1e-5, 0.1, true, true, Device::Cpu)?;
    let y_in1 = lin1.forward(&x1)?;
    assert_eq!(lin1.num_features(), Some(3));
    assert_eq!(y_in1.dims(), &[2, 3, 6]);

    let mut lin1_loaded = LazyInstanceNorm1d::new(1e-5, 0.1, true, true, Device::Cpu)?;
    lin1_loaded.load_state_dict(&lin1.state_dict(), true)?;
    assert!(lin1_loaded.is_initialized());
    assert_eq!(lin1_loaded.num_features(), Some(3));

    let lin2 = LazyInstanceNorm2d::new(1e-5, 0.1, true, false, Device::Cpu)?;
    assert_eq!(lin2.forward(&x2)?.dims(), &[1, 3, 4, 4]);
    assert_eq!(lin2.num_features(), Some(3));

    let lin3 = LazyInstanceNorm3d::new(1e-5, 0.1, true, true, Device::Cpu)?;
    assert_eq!(lin3.forward(&x3)?.dims(), &[1, 3, 2, 2, 2]);
    assert_eq!(lin3.num_features(), Some(3));
    assert_eq!(lin3.named_buffers().len(), 2);

    let mut lin3_loaded = LazyInstanceNorm3d::new(1e-5, 0.1, true, true, Device::Cpu)?;
    assert!(Module::state_dict(&lin3_loaded).is_empty());
    lin3_loaded.load_state_dict(&lin3.state_dict(), true)?;
    assert!(lin3_loaded.is_initialized());
    assert_eq!(lin3_loaded.num_features(), Some(3));
    let sd1 = Module::state_dict(&lin1_loaded);
    assert_eq!(sd1.len(), 4);
    assert!(sd1.contains_key("weight"));
    assert!(sd1.contains_key("bias"));
    assert!(sd1.contains_key("running_mean"));
    assert!(sd1.contains_key("running_var"));
    assert_eq!(Module::state_dict(&lin2).len(), 2);
    assert_eq!(Module::state_dict(&lin3_loaded).len(), 4);
    Ok(())
}

#[test]
fn lazy_conv_transpose_rejects_bias_without_weight_under_strict_false() -> FireResult<()> {
    let mut lct1 = LazyConvTranspose1d::new(4, 3, 1, 0, 0, 1, true, 1, 1, Device::Cpu)?;
    let mut lct2 = LazyConvTranspose2d::new(
        4,
        [3, 3],
        [1, 1],
        [0, 0],
        [0, 0],
        1,
        true,
        [1, 1],
        2,
        Device::Cpu,
    )?;
    let mut lct3 = LazyConvTranspose3d::new(
        4,
        [2, 2, 2],
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        1,
        true,
        [1, 1, 1],
        3,
        Device::Cpu,
    )?;

    let valid_bias_state = BTreeMap::from([(
        "bias".to_string(),
        Tensor::ones(&[4], DType::F32, Device::Cpu)?,
    )]);
    let bad_len_bias_state = BTreeMap::from([(
        "bias".to_string(),
        Tensor::ones(&[5], DType::F32, Device::Cpu)?,
    )]);
    let bad_rank_bias_state = BTreeMap::from([(
        "bias".to_string(),
        Tensor::ones(&[1, 4], DType::F32, Device::Cpu)?,
    )]);
    let meta_bias_state = BTreeMap::from([(
        "bias".to_string(),
        Tensor::zeros(&[4], DType::F32, Device::Meta)?,
    )]);
    let empty_state = BTreeMap::new();

    for (name, layer) in [
        ("LazyConvTranspose1d", &mut lct1 as &mut dyn Module),
        ("LazyConvTranspose2d", &mut lct2 as &mut dyn Module),
        ("LazyConvTranspose3d", &mut lct3 as &mut dyn Module),
    ] {
        match layer.load_state_dict(&valid_bias_state, false) {
            Err(FireError::InvalidArgument(msg)) => {
                assert!(
                    msg.contains(&format!(
                        "{name}::load_state_dict: cannot load 'bias' into an uninitialized module without 'weight'"
                    )),
                    "unexpected error message: {msg}"
                );
            }
            other => panic!("{name}: expected InvalidArgument, got {other:?}"),
        }
        assert!(matches!(
            layer.load_state_dict(&bad_len_bias_state, false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            layer.load_state_dict(&bad_rank_bias_state, false),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            layer.load_state_dict(&meta_bias_state, false),
            Err(FireError::InvalidArgument(_))
        ));
        let report = layer.load_state_dict(&empty_state, false)?;
        assert_eq!(report.missing_keys, vec!["weight", "bias"]);
        assert!(report.unexpected_keys.is_empty());
    }

    assert!(!lct1.is_initialized());
    assert!(!lct2.is_initialized());
    assert!(!lct3.is_initialized());
    Ok(())
}

#[test]
fn vector_to_parameters_rejects_read_only_and_handles_aliasing() -> FireResult<()> {
    // Aliased storage: copying reversed slices from vec sharing storage with params must not clobber source.
    let base = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?;
    let p_hi = base.narrow(0, 2, 2)?;
    let p_lo = base.narrow(0, 0, 2)?;
    vector_to_parameters(&base, &[p_hi.clone(), p_lo.clone()])?;
    assert_close_f32(&p_hi.to_f32_vec()?, &[1.0, 2.0], 1e-6);
    assert_close_f32(&p_lo.to_f32_vec()?, &[3.0, 4.0], 1e-6);

    // Read-only parameter rejected upfront without mutating earlier writable parameters.
    let writable = Tensor::from_f32(&[9.0, 8.0], &[2], Device::Cpu)?;
    let mut ro_bytes = Vec::with_capacity(8);
    for v in [1.0f32, 2.0] {
        ro_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let ro_storage =
        Storage::from_buffer_read_only(StorageBuffer::from_bytes(Device::Cpu, &ro_bytes)?);
    let readonly = Tensor::from_storage_with_meta(
        ro_storage,
        Shape::new(&[2]),
        Strides::new(&[1]),
        0,
        DType::F32,
    );
    let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?;
    assert!(matches!(
        vector_to_parameters(&src, &[writable.clone(), readonly]),
        Err(FireError::InvalidArgument(_))
    ));
    assert_close_f32(&writable.to_f32_vec()?, &[9.0, 8.0], 1e-6);
    Ok(())
}

#[test]
fn fuse_weights_grad_flags_and_zero_row_spectral_norm() -> FireResult<()> {
    // conv_w / lin_w requires_grad must not leak onto fused_b when biases and bn_w do not require grad.
    let conv_w = Tensor::ones(&[4, 3, 3, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let lin_w = Tensor::ones(&[4, 5], DType::F32, Device::Cpu)?.with_requires_grad(true);
    let bn_rm = Tensor::zeros(&[4], DType::F32, Device::Cpu)?;
    let bn_rv = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
    let bn_w_no_grad = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
    let bn_w_grad = Tensor::ones(&[4], DType::F32, Device::Cpu)?.with_requires_grad(true);

    let (fw, fb) = fuse_conv_bn_weights(
        &conv_w,
        None,
        &bn_rm,
        &bn_rv,
        1e-5,
        Some(&bn_w_no_grad),
        None,
        false,
    )?;
    assert!(fw.requires_grad());
    assert!(!fb.requires_grad());

    let (l_fw, l_fb) = fuse_linear_bn_weights(
        &lin_w,
        None,
        &bn_rm,
        &bn_rv,
        1e-5,
        Some(&bn_w_no_grad),
        None,
    )?;
    assert!(l_fw.requires_grad());
    assert!(!l_fb.requires_grad());

    let (fw_bn, fb_bn) = fuse_conv_bn_weights(
        &conv_w.detach(),
        None,
        &bn_rm,
        &bn_rv,
        1e-5,
        Some(&bn_w_grad),
        None,
        false,
    )?;
    assert!(fw_bn.requires_grad());
    assert!(fb_bn.requires_grad());

    let (l_fw_bn, l_fb_bn) = fuse_linear_bn_weights(
        &lin_w.detach(),
        None,
        &bn_rm,
        &bn_rv,
        1e-5,
        Some(&bn_w_grad),
        None,
    )?;
    assert!(l_fw_bn.requires_grad());
    assert!(l_fb_bn.requires_grad());

    // Zero-row weight [0, 4] computes cols == 4 (accepting v=[4], rejecting v=[0]).
    let zero_row_w = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu)?;
    let u_zero = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
    let v_four = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
    let v_zero = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
    let out = remove_spectral_norm_tensor(&zero_row_w, &u_zero, &v_four, 1e-12)?;
    assert_eq!(out.dims(), &[0, 4]);
    assert!(matches!(
        remove_spectral_norm_tensor(&zero_row_w, &u_zero, &v_zero, 1e-12),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn lazy_modules_debug_snapshot_is_consistent() -> FireResult<()> {
    let lct1 = LazyConvTranspose1d::new(4, 3, 1, 0, 0, 1, true, 1, 1, Device::Cpu)?;
    let lct2 = LazyConvTranspose2d::new(
        4,
        [3, 3],
        [1, 1],
        [0, 0],
        [0, 0],
        1,
        true,
        [1, 1],
        2,
        Device::Cpu,
    )?;
    let lct3 = LazyConvTranspose3d::new(
        4,
        [2, 2, 2],
        [1, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
        1,
        true,
        [1, 1, 1],
        3,
        Device::Cpu,
    )?;
    let lin1 = LazyInstanceNorm1d::new(1e-5, 0.1, true, false, Device::Cpu)?;
    let lin2 = LazyInstanceNorm2d::new(1e-5, 0.1, true, false, Device::Cpu)?;
    let lin3 = LazyInstanceNorm3d::new(1e-5, 0.1, true, false, Device::Cpu)?;

    for dbg in [
        format!("{lct1:?}"),
        format!("{lct2:?}"),
        format!("{lct3:?}"),
    ] {
        assert!(dbg.contains("in_channels: None") && dbg.contains("initialized: false"));
    }
    for dbg in [
        format!("{lin1:?}"),
        format!("{lin2:?}"),
        format!("{lin3:?}"),
    ] {
        assert!(dbg.contains("num_features: None") && dbg.contains("initialized: false"));
    }

    lct1.materialize(3)?;
    lct2.materialize(3)?;
    lct3.materialize(3)?;
    lin1.materialize(3)?;
    lin2.materialize(3)?;
    lin3.materialize(3)?;

    for dbg in [
        format!("{lct1:?}"),
        format!("{lct2:?}"),
        format!("{lct3:?}"),
    ] {
        assert!(dbg.contains("in_channels: Some(3)") && dbg.contains("initialized: true"));
    }
    for dbg in [
        format!("{lin1:?}"),
        format!("{lin2:?}"),
        format!("{lin3:?}"),
    ] {
        assert!(dbg.contains("num_features: Some(3)") && dbg.contains("initialized: true"));
    }
    Ok(())
}
