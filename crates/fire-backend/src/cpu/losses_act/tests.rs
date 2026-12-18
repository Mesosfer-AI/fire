use super::*;
use crate::dispatch_med::{
    run_ctc_loss, run_ctc_loss_backward, run_nll_loss_backward, run_pointwise_loss_elem,
    run_pointwise_loss_elem_backward, run_prelu, run_prelu_backward, LossReduction,
    PointwiseLossOp,
};
use crate::StorageBuffer;
use fire_types::{Device, Strides};

fn test_devices() -> Vec<Device> {
    let mut devs = vec![Device::Cpu];
    if crate::igpu_is_available() {
        devs.push(Device::Igpu);
    }
    devs
}

fn f32_buf(dev: Device, vals: &[f32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

fn f64_buf(dev: Device, vals: &[f64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

fn i64_buf(dev: Device, vals: &[i64]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(dev, &bytes)
}

#[test]
fn prelu_1d_rejects_multi_element_weight_and_accepts_scalar() -> FireResult<()> {
    let sx = Shape::new(&[4]);
    let stx = Strides::contiguous(&sx);
    let sw_bad = Shape::new(&[4]);
    let stw_bad = Strides::contiguous(&sw_bad);
    let sw_ok = Shape::new(&[1]);
    let stw_ok = Strides::contiguous(&sw_ok);

    for dev in test_devices() {
        let x_b = f32_buf(dev, &[-2.0, -1.0, 0.5, 3.0])?;
        let go_b = f32_buf(dev, &[1.0, 1.0, 1.0, 1.0])?;
        let w_bad = f32_buf(dev, &[0.1, 0.2, 0.3, 0.4])?;
        let w_ok = f32_buf(dev, &[0.25])?;

        let vx = TensorView {
            buf: &x_b,
            shape: &sx,
            strides: &stx,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo = TensorView {
            buf: &go_b,
            shape: &sx,
            strides: &stx,
            offset: 0,
            dtype: DType::F32,
        };
        let vw_bad = TensorView {
            buf: &w_bad,
            shape: &sw_bad,
            strides: &stw_bad,
            offset: 0,
            dtype: DType::F32,
        };
        let vw_ok = TensorView {
            buf: &w_ok,
            shape: &sw_ok,
            strides: &stw_ok,
            offset: 0,
            dtype: DType::F32,
        };

        assert!(
            matches!(run_prelu(vx, vw_bad), Err(FireError::ShapeMismatch(_))),
            "1D prelu must reject multi-element weight on {dev:?}"
        );
        assert!(
            matches!(
                run_prelu_backward(vgo, vx, vw_bad),
                Err(FireError::ShapeMismatch(_))
            ),
            "1D prelu_backward must reject multi-element weight on {dev:?}"
        );

        let out = run_prelu(vx, vw_ok)?.copy_to_host_f32()?;
        assert_eq!(out, vec![-0.5, -0.25, 0.5, 3.0]);
        let (gx, gw) = run_prelu_backward(vgo, vx, vw_ok)?;
        assert_eq!(gx.copy_to_host_f32()?, vec![0.25, 0.25, 1.0, 1.0]);
        assert_eq!(gw.copy_to_host_f32()?, vec![-3.0]);
    }
    Ok(())
}

#[test]
fn kl_div_negative_target_yields_nan_cpu_and_igpu() -> FireResult<()> {
    let s = Shape::new(&[3]);
    let st = Strides::contiguous(&s);
    for dev in test_devices() {
        let inp = f32_buf(dev, &[-1.0, -1.0, -1.0])?;
        let tgt = f32_buf(dev, &[-0.5, 0.0, 0.5])?;
        let go = f32_buf(dev, &[1.0, 1.0, 1.0])?;

        let vi = TensorView {
            buf: &inp,
            shape: &s,
            strides: &st,
            offset: 0,
            dtype: DType::F32,
        };
        let vt = TensorView {
            buf: &tgt,
            shape: &s,
            strides: &st,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo = TensorView {
            buf: &go,
            shape: &s,
            strides: &st,
            offset: 0,
            dtype: DType::F32,
        };

        let fwd =
            run_pointwise_loss_elem(PointwiseLossOp::KlDiv, vi, vt, 0.0)?.copy_to_host_f32()?;
        assert!(
            fwd[0].is_nan(),
            "kl_div(t<0) forward must be NaN on {dev:?}"
        );
        assert_eq!(fwd[1], 0.0, "kl_div(t==0) forward must be 0.0 on {dev:?}");
        let expected_pos = 0.5f32 * 0.5f32.ln() + 0.5f32;
        assert!((fwd[2] - expected_pos).abs() < 1e-5);

        let (gx, gt) =
            run_pointwise_loss_elem_backward(PointwiseLossOp::KlDiv, vgo, vi, vt, 0.0, true, true)?;
        let gx_v = gx
            .ok_or_else(|| FireError::BackendError("missing gx".into()))?
            .copy_to_host_f32()?;
        let gt_v = gt
            .ok_or_else(|| FireError::BackendError("missing gt".into()))?
            .copy_to_host_f32()?;
        assert!((gx_v[0] - 0.5).abs() < 1e-6);
        assert_eq!(gx_v[1], 0.0);
        assert!((gx_v[2] + 0.5).abs() < 1e-6);
        assert!(
            gt_v[0].is_nan(),
            "kl_div(t<0) grad_target must be NaN on {dev:?}"
        );
        assert_eq!(gt_v[1], 0.0);
        assert!((gt_v[2] - (0.5f32.ln() + 2.0)).abs() < 1e-5);
    }
    Ok(())
}

#[test]
fn nll_loss_backward_uses_total_weight_offset_and_validates_numel() -> FireResult<()> {
    let in_shape = Shape::new(&[2, 3]);
    let tgt_shape = Shape::new(&[2]);
    let tgt_st = Strides::contiguous(&tgt_shape);
    let scalar_shape = Shape::new(&[]);
    let scalar_st = Strides::contiguous(&scalar_shape);
    let bad_tw_shape = Shape::new(&[2]);
    let bad_tw_st = Strides::contiguous(&bad_tw_shape);

    for dev in test_devices() {
        let go_b = f32_buf(dev, &[2.0])?;
        let tgt_b = i64_buf(dev, &[1, 2])?;
        // Place real total_weight=4.0 at offset 2, surrounded by sentinel 999.0.
        let tw_b = f32_buf(dev, &[999.0, 999.0, 4.0, 999.0])?;

        let vgo = TensorView {
            buf: &go_b,
            shape: &scalar_shape,
            strides: &scalar_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vtgt = TensorView {
            buf: &tgt_b,
            shape: &tgt_shape,
            strides: &tgt_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vtw_off = TensorView {
            buf: &tw_b,
            shape: &scalar_shape,
            strides: &scalar_st,
            offset: 2,
            dtype: DType::F32,
        };
        let vtw_bad = TensorView {
            buf: &tw_b,
            shape: &bad_tw_shape,
            strides: &bad_tw_st,
            offset: 0,
            dtype: DType::F32,
        };

        assert!(
            matches!(
                run_nll_loss_backward(
                    vgo,
                    &in_shape,
                    DType::F32,
                    vtgt,
                    None,
                    vtw_bad,
                    -100,
                    LossReduction::Mean,
                ),
                Err(FireError::ShapeMismatch(_))
            ),
            "nll_loss_backward must reject total_weight.numel() != 1 on {dev:?}"
        );

        let gx = run_nll_loss_backward(
            vgo,
            &in_shape,
            DType::F32,
            vtgt,
            None,
            vtw_off,
            -100,
            LossReduction::Mean,
        )?
        .copy_to_host_f32()?;
        // Expected -2.0 / 4.0 = -0.5 at (0,1) and (1,2), 0.0 elsewhere.
        assert_eq!(gx, vec![0.0, -0.5, 0.0, 0.0, 0.0, -0.5]);
    }
    Ok(())
}

#[test]
fn ctc_loss_backward_validates_shapes_offsets_targets_and_inf_nll() -> FireResult<()> {
    // [T=3, N=2, C=4] valid log-probs
    let lp_shape = Shape::new(&[3, 2, 4]);
    let lp_st = Strides::contiguous(&lp_shape);
    let lp_vals: Vec<f32> = (0..24).map(|i| -0.8 - 0.1 * ((i % 4) as f32)).collect();
    let go_shape = Shape::new(&[2]);
    let go_st = Strides::contiguous(&go_shape);
    let tg_shape = Shape::new(&[3]);
    let tg_st = Strides::contiguous(&tg_shape);
    let input_lengths = [3usize, 3];
    let target_lengths = [2usize, 1];

    for dev in test_devices() {
        let lp_b = f32_buf(dev, &lp_vals)?;
        let tg_b = i64_buf(dev, &[1, 2, 3])?;
        let go_b = f32_buf(dev, &[1.0, 0.5])?;

        let vlp = TensorView {
            buf: &lp_b,
            shape: &lp_shape,
            strides: &lp_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vtg = TensorView {
            buf: &tg_b,
            shape: &tg_shape,
            strides: &tg_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vgo = TensorView {
            buf: &go_b,
            shape: &go_shape,
            strides: &go_st,
            offset: 0,
            dtype: DType::F32,
        };

        let (_, raw_nll_b, log_alpha_b, alpha_shape, aux_dtype) =
            run_ctc_loss(vlp, vtg, &input_lengths, &target_lengths, 0, false)?;
        let nll_shape = Shape::new(&[2]);
        let nll_st = Strides::contiguous(&nll_shape);
        let alpha_st = Strides::contiguous(&alpha_shape);

        let baseline = run_ctc_loss_backward(
            vgo,
            vlp,
            vtg,
            TensorView {
                buf: &raw_nll_b,
                shape: &nll_shape,
                strides: &nll_st,
                offset: 0,
                dtype: aux_dtype,
            },
            TensorView {
                buf: &log_alpha_b,
                shape: &alpha_shape,
                strides: &alpha_st,
                offset: 0,
                dtype: aux_dtype,
            },
            &input_lengths,
            &target_lengths,
            0,
            false,
        )?
        .copy_to_host_f32()?;

        // 1) Non-zero storage offsets + non-contiguous stride=2 views for raw_nll and log_alpha.
        let nll_raw_bytes = raw_nll_b.copy_to_host_bytes()?;
        let alpha_raw_bytes = log_alpha_b.copy_to_host_bytes()?;
        let (padded_nll_b, padded_alpha_b) = if aux_dtype == DType::F32 {
            let nll_f32: Vec<f32> = nll_raw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let mut pn = vec![99.0f32, 99.0, 99.0];
            for v in nll_f32 {
                pn.push(v);
                pn.push(-77.0);
            }
            let alpha_f32: Vec<f32> = alpha_raw_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c))
                .collect();
            let mut pa = vec![88.0f32, 88.0];
            for v in alpha_f32 {
                pa.push(v);
                pa.push(-66.0);
            }
            (f32_buf(dev, &pn)?, f32_buf(dev, &pa)?)
        } else {
            let nll_f64: Vec<f64> = nll_raw_bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            let mut pn = vec![99.0f64, 99.0, 99.0];
            for v in nll_f64 {
                pn.push(v);
                pn.push(-77.0);
            }
            let alpha_f64: Vec<f64> = alpha_raw_bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| f64::from_le_bytes(c))
                .collect();
            let mut pa = vec![88.0f64, 88.0];
            for v in alpha_f64 {
                pa.push(v);
                pa.push(-66.0);
            }
            (f64_buf(dev, &pn)?, f64_buf(dev, &pa)?)
        };
        let strided_nll_st = Strides::new(&[2]);
        let strided_alpha_st =
            Strides::new(&[alpha_st.as_slice()[0] * 2, alpha_st.as_slice()[1] * 2, 2]);
        let shifted = run_ctc_loss_backward(
            vgo,
            vlp,
            vtg,
            TensorView {
                buf: &padded_nll_b,
                shape: &nll_shape,
                strides: &strided_nll_st,
                offset: 3,
                dtype: aux_dtype,
            },
            TensorView {
                buf: &padded_alpha_b,
                shape: &alpha_shape,
                strides: &strided_alpha_st,
                offset: 2,
                dtype: aux_dtype,
            },
            &input_lengths,
            &target_lengths,
            0,
            false,
        )?
        .copy_to_host_f32()?;
        for (idx, (&a, &b)) in shifted.iter().zip(&baseline).enumerate() {
            assert!(
                (a - b).abs() < 1e-6,
                "offset/strided CTC backward mismatch at {idx} on {dev:?}: {a} vs {b}"
            );
        }

        // 2) Shape mismatches on raw_nll and log_alpha must fail cleanly.
        let bad_nll_shape = Shape::new(&[1]);
        let bad_nll_st = Strides::contiguous(&bad_nll_shape);
        assert!(matches!(
            run_ctc_loss_backward(
                vgo,
                vlp,
                vtg,
                TensorView {
                    buf: &raw_nll_b,
                    shape: &bad_nll_shape,
                    strides: &bad_nll_st,
                    offset: 0,
                    dtype: aux_dtype,
                },
                TensorView {
                    buf: &log_alpha_b,
                    shape: &alpha_shape,
                    strides: &alpha_st,
                    offset: 0,
                    dtype: aux_dtype,
                },
                &input_lengths,
                &target_lengths,
                0,
                false,
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        let bad_alpha_shape = Shape::new(&[2, 3, 1]);
        let bad_alpha_st = Strides::contiguous(&bad_alpha_shape);
        assert!(matches!(
            run_ctc_loss_backward(
                vgo,
                vlp,
                vtg,
                TensorView {
                    buf: &raw_nll_b,
                    shape: &nll_shape,
                    strides: &nll_st,
                    offset: 0,
                    dtype: aux_dtype,
                },
                TensorView {
                    buf: &log_alpha_b,
                    shape: &bad_alpha_shape,
                    strides: &bad_alpha_st,
                    offset: 0,
                    dtype: aux_dtype,
                },
                &input_lengths,
                &target_lengths,
                0,
                false,
            ),
            Err(FireError::ShapeMismatch(_))
        ));

        // 3) Out-of-bounds target label (<0 or >= classes) must return OutOfBounds.
        for bad_targets in [[1i64, 4, 3], [1i64, -1, 3]] {
            let bad_tg_b = i64_buf(dev, &bad_targets)?;
            let vtg_bad = TensorView {
                buf: &bad_tg_b,
                shape: &tg_shape,
                strides: &tg_st,
                offset: 0,
                dtype: DType::I64,
            };
            assert!(
                matches!(
                    run_ctc_loss_backward(
                        vgo,
                        vlp,
                        vtg_bad,
                        TensorView {
                            buf: &raw_nll_b,
                            shape: &nll_shape,
                            strides: &nll_st,
                            offset: 0,
                            dtype: aux_dtype,
                        },
                        TensorView {
                            buf: &log_alpha_b,
                            shape: &alpha_shape,
                            strides: &alpha_st,
                            offset: 0,
                            dtype: aux_dtype,
                        },
                        &input_lengths,
                        &target_lengths,
                        0,
                        false,
                    ),
                    Err(FireError::OutOfBounds(_))
                ),
                "OOB targets {bad_targets:?} must return OutOfBounds on {dev:?}"
            );
        }

        // 4) Infinite nll with zero_infinity=false must yield NaN (not lp.exp() * gr).
        // Target length 2 > input length 1 forces impossible alignment -> raw_nll == +inf.
        let inf_lp_shape = Shape::new(&[2, 1, 3]);
        let inf_lp_st = Strides::contiguous(&inf_lp_shape);
        let inf_lp_b = f32_buf(dev, &[-1.0; 6])?;
        let inf_tg_shape = Shape::new(&[2]);
        let inf_tg_st = Strides::contiguous(&inf_tg_shape);
        let inf_tg_b = i64_buf(dev, &[1, 1])?;
        let inf_go_shape = Shape::new(&[1]);
        let inf_go_st = Strides::contiguous(&inf_go_shape);
        let inf_go_b = f32_buf(dev, &[1.0])?;
        let v_inf_lp = TensorView {
            buf: &inf_lp_b,
            shape: &inf_lp_shape,
            strides: &inf_lp_st,
            offset: 0,
            dtype: DType::F32,
        };
        let v_inf_tg = TensorView {
            buf: &inf_tg_b,
            shape: &inf_tg_shape,
            strides: &inf_tg_st,
            offset: 0,
            dtype: DType::I64,
        };
        let v_inf_go = TensorView {
            buf: &inf_go_b,
            shape: &inf_go_shape,
            strides: &inf_go_st,
            offset: 0,
            dtype: DType::F32,
        };
        let (_, inf_nll, inf_alpha, inf_alpha_s, inf_aux_dt) =
            run_ctc_loss(v_inf_lp, v_inf_tg, &[2], &[2], 0, false)?;
        let inf_alpha_st = Strides::contiguous(&inf_alpha_s);
        let grad_inf = run_ctc_loss_backward(
            v_inf_go,
            v_inf_lp,
            v_inf_tg,
            TensorView {
                buf: &inf_nll,
                shape: &inf_go_shape,
                strides: &inf_go_st,
                offset: 0,
                dtype: inf_aux_dt,
            },
            TensorView {
                buf: &inf_alpha,
                shape: &inf_alpha_s,
                strides: &inf_alpha_st,
                offset: 0,
                dtype: inf_aux_dt,
            },
            &[2],
            &[2],
            0,
            false,
        )?
        .copy_to_host_f32()?;
        assert!(
            grad_inf.iter().all(|v| v.is_nan()),
            "CTC backward with nll=+inf and zero_infinity=false must yield NaN on {dev:?}, got {grad_inf:?}"
        );
        let grad_zi = run_ctc_loss_backward(
            v_inf_go,
            v_inf_lp,
            v_inf_tg,
            TensorView {
                buf: &inf_nll,
                shape: &inf_go_shape,
                strides: &inf_go_st,
                offset: 0,
                dtype: inf_aux_dt,
            },
            TensorView {
                buf: &inf_alpha,
                shape: &inf_alpha_s,
                strides: &inf_alpha_st,
                offset: 0,
                dtype: inf_aux_dt,
            },
            &[2],
            &[2],
            0,
            true,
        )?
        .copy_to_host_f32()?;
        assert_eq!(grad_zi, vec![0.0; 6]);
    }
    Ok(())
}
