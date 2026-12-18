use super::*;
use crate::StorageBuffer;
use fire_types::Device;
use fire_types::Strides;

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

fn i32_buf(dev: Device, vals: &[i32]) -> FireResult<StorageBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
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
fn conv_zero_cin_preserves_bias_fwd_and_grad_bias_bwd_cpu_and_igpu() -> FireResult<()> {
    let bias_vals = [1.5f32, -2.25f32];
    let b_shape = Shape::new(&[2]);
    let b_st = Strides::contiguous(&b_shape);

    for dev in test_devices() {
        let b_buf = f32_buf(dev, &bias_vals)?;
        let vb = TensorView {
            buf: &b_buf,
            shape: &b_shape,
            strides: &b_st,
            offset: 0,
            dtype: DType::F32,
        };
        let empty_buf = StorageBuffer::alloc_zeroed(dev, 0)?;

        // 1) conv3d: x=[2,0,2,2,2], w=[2,0,1,1,1] -> out=[2,2,2,2,2] (spatial=8)
        let x3_s = Shape::new(&[2, 0, 2, 2, 2]);
        let x3_st = Strides::contiguous(&x3_s);
        let w3_s = Shape::new(&[2, 0, 1, 1, 1]);
        let w3_st = Strides::contiguous(&w3_s);
        let vx3 = TensorView {
            buf: &empty_buf,
            shape: &x3_s,
            strides: &x3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vw3 = TensorView {
            buf: &empty_buf,
            shape: &w3_s,
            strides: &w3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let p3 = Conv3dParams::default();
        let (out_s, out_b) = run_conv3d(vx3, vw3, Some(vb), p3)?;
        assert_eq!(out_s.dims(), &[2, 2, 2, 2, 2]);
        let out_v = out_b.copy_to_host_f32()?;
        for batch in 0..2 {
            for (ch, &bv) in bias_vals.iter().enumerate() {
                let base = (batch * 2 + ch) * 8;
                assert!(out_v[base..base + 8].iter().all(|&v| v == bv));
            }
        }
        let (_, out_nb) = run_conv3d(vx3, vw3, None, p3)?;
        assert!(out_nb.copy_to_host_f32()?.iter().all(|&v| v == 0.0));

        let go3_vals: Vec<f32> = (0..32)
            .map(|i| if (i / 8) % 2 == 0 { 2.0 } else { -3.0 })
            .collect();
        let go3_b = f32_buf(dev, &go3_vals)?;
        let go3_st = Strides::contiguous(&out_s);
        let vgo3 = TensorView {
            buf: &go3_b,
            shape: &out_s,
            strides: &go3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let (gx3, gw3, gb3) = run_conv3d_backward(vgo3, vx3, vw3, true, p3)?;
        assert_eq!(gx3.byte_len(), 0);
        assert_eq!(gw3.byte_len(), 0);
        assert_eq!(
            gb3.ok_or_else(|| FireError::BackendError("missing gb3".into()))?
                .copy_to_host_f32()?,
            vec![32.0, -48.0]
        );

        // 2) conv_transpose1d: x=[2,0,3], w=[0,2,2] -> out=[2,2,4] (spatial=4)
        let xt1_s = Shape::new(&[2, 0, 3]);
        let xt1_st = Strides::contiguous(&xt1_s);
        let wt1_s = Shape::new(&[0, 2, 2]);
        let wt1_st = Strides::contiguous(&wt1_s);
        let vxt1 = TensorView {
            buf: &empty_buf,
            shape: &xt1_s,
            strides: &xt1_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vwt1 = TensorView {
            buf: &empty_buf,
            shape: &wt1_s,
            strides: &wt1_st,
            offset: 0,
            dtype: DType::F32,
        };
        let pt1 = ConvTranspose1dParams::default();
        let (ot1_s, ot1_b) = run_conv_transpose1d(vxt1, vwt1, Some(vb), pt1)?;
        assert_eq!(ot1_s.dims(), &[2, 2, 4]);
        let ot1_v = ot1_b.copy_to_host_f32()?;
        for batch in 0..2 {
            for (ch, &bv) in bias_vals.iter().enumerate() {
                let base = (batch * 2 + ch) * 4;
                assert!(ot1_v[base..base + 4].iter().all(|&v| v == bv));
            }
        }
        let got1_vals: Vec<f32> = (0..16)
            .map(|i| if (i / 4) % 2 == 0 { 1.5 } else { -2.0 })
            .collect();
        let got1_b = f32_buf(dev, &got1_vals)?;
        let got1_st = Strides::contiguous(&ot1_s);
        let (_, _, gbt1) = run_conv_transpose1d_backward(
            TensorView {
                buf: &got1_b,
                shape: &ot1_s,
                strides: &got1_st,
                offset: 0,
                dtype: DType::F32,
            },
            vxt1,
            vwt1,
            true,
            pt1,
        )?;
        assert_eq!(
            gbt1.ok_or_else(|| FireError::BackendError("missing gbt1".into()))?
                .copy_to_host_f32()?,
            vec![12.0, -16.0]
        );

        // 3) conv_transpose2d: x=[2,0,2,2], w=[0,2,1,1] -> out=[2,2,2,2] (spatial=4)
        let xt2_s = Shape::new(&[2, 0, 2, 2]);
        let xt2_st = Strides::contiguous(&xt2_s);
        let wt2_s = Shape::new(&[0, 2, 1, 1]);
        let wt2_st = Strides::contiguous(&wt2_s);
        let vxt2 = TensorView {
            buf: &empty_buf,
            shape: &xt2_s,
            strides: &xt2_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vwt2 = TensorView {
            buf: &empty_buf,
            shape: &wt2_s,
            strides: &wt2_st,
            offset: 0,
            dtype: DType::F32,
        };
        let pt2 = ConvTranspose2dParams::default();
        let (ot2_s, ot2_b) = run_conv_transpose2d(vxt2, vwt2, Some(vb), pt2)?;
        assert_eq!(ot2_s.dims(), &[2, 2, 2, 2]);
        assert_eq!(ot2_b.copy_to_host_f32()?, ot1_v);
        let got2_st = Strides::contiguous(&ot2_s);
        let (_, _, gbt2) = run_conv_transpose2d_backward(
            TensorView {
                buf: &got1_b,
                shape: &ot2_s,
                strides: &got2_st,
                offset: 0,
                dtype: DType::F32,
            },
            vxt2,
            vwt2,
            true,
            pt2,
        )?;
        assert_eq!(
            gbt2.ok_or_else(|| FireError::BackendError("missing gbt2".into()))?
                .copy_to_host_f32()?,
            vec![12.0, -16.0]
        );

        // 4) conv_transpose3d: x=[2,0,2,2,2], w=[0,2,1,1,1] -> out=[2,2,2,2,2] (spatial=8)
        let xt3_s = Shape::new(&[2, 0, 2, 2, 2]);
        let xt3_st = Strides::contiguous(&xt3_s);
        let wt3_s = Shape::new(&[0, 2, 1, 1, 1]);
        let wt3_st = Strides::contiguous(&wt3_s);
        let vxt3 = TensorView {
            buf: &empty_buf,
            shape: &xt3_s,
            strides: &xt3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vwt3 = TensorView {
            buf: &empty_buf,
            shape: &wt3_s,
            strides: &wt3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let pt3 = ConvTranspose3dParams::default();
        let (ot3_s, ot3_b) = run_conv_transpose3d(vxt3, vwt3, Some(vb), pt3)?;
        assert_eq!(ot3_s.dims(), &[2, 2, 2, 2, 2]);
        assert_eq!(ot3_b.copy_to_host_f32()?, out_v);
        let (_, _, gbt3) = run_conv_transpose3d_backward(vgo3, vxt3, vwt3, true, pt3)?;
        assert_eq!(
            gbt3.ok_or_else(|| FireError::BackendError("missing gbt3".into()))?
                .copy_to_host_f32()?,
            vec![32.0, -48.0]
        );
    }
    Ok(())
}

#[test]
fn embedding_bag_forward_empty_and_zero_vocab_validation_cpu_and_igpu() -> FireResult<()> {
    for dev in test_devices() {
        let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;

        // 1) V=0, D=3, num_indices=0, offsets=[0, 0] -> zeroed output + -1 max_indices
        let w0_s = Shape::new(&[0, 3]);
        let w0_st = Strides::contiguous(&w0_s);
        let i0_s = Shape::new(&[0]);
        let i0_st = Strides::contiguous(&i0_s);
        let o2_s = Shape::new(&[2]);
        let o2_st = Strides::contiguous(&o2_s);
        let off_ok = i64_buf(dev, &[0, 0])?;
        let off_bad = i64_buf(dev, &[0, 1])?;

        let vw0 = TensorView {
            buf: &empty_b,
            shape: &w0_s,
            strides: &w0_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vi0 = TensorView {
            buf: &empty_b,
            shape: &i0_s,
            strides: &i0_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vo_ok = TensorView {
            buf: &off_ok,
            shape: &o2_s,
            strides: &o2_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vo_bad = TensorView {
            buf: &off_bad,
            shape: &o2_s,
            strides: &o2_st,
            offset: 0,
            dtype: DType::I64,
        };

        let (s_max, out_max, max_idx) =
            run_embedding_bag(vw0, vi0, Some(vo_ok), EmbeddingBagMode::Max, None, None)?;
        assert_eq!(s_max.dims(), &[2, 3]);
        assert_eq!(out_max.copy_to_host_f32()?, vec![0.0; 6]);
        assert_eq!(
            max_idx
                .ok_or_else(|| FireError::BackendError("missing max_indices".into()))?
                .copy_to_host_i32()?,
            vec![-1i32; 6]
        );
        assert!(matches!(
            run_embedding_bag(vw0, vi0, Some(vo_bad), EmbeddingBagMode::Sum, None, None),
            Err(FireError::InvalidArgument(_))
        ));

        // 2) Empty output (D=0) still validates OOB indices and bad offsets.
        let wd0_s = Shape::new(&[4, 0]);
        let wd0_st = Strides::contiguous(&wd0_s);
        let i_oob_s = Shape::new(&[2]);
        let i_oob_st = Strides::contiguous(&i_oob_s);
        let i_oob_b = i64_buf(dev, &[0, 9])?;
        let off_1d = i64_buf(dev, &[0, 1])?;
        let off_1d_bad = i64_buf(dev, &[1, 2])?;
        assert!(matches!(
            run_embedding_bag(
                TensorView {
                    buf: &empty_b,
                    shape: &wd0_s,
                    strides: &wd0_st,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &i_oob_b,
                    shape: &i_oob_s,
                    strides: &i_oob_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                Some(TensorView {
                    buf: &off_1d,
                    shape: &o2_s,
                    strides: &o2_st,
                    offset: 0,
                    dtype: DType::I64,
                }),
                EmbeddingBagMode::Sum,
                None,
                None,
            ),
            Err(FireError::OutOfBounds(_))
        ));
        let i_ok_b = i64_buf(dev, &[0, 1])?;
        assert!(matches!(
            run_embedding_bag(
                TensorView {
                    buf: &empty_b,
                    shape: &wd0_s,
                    strides: &wd0_st,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &i_ok_b,
                    shape: &i_oob_s,
                    strides: &i_oob_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                Some(TensorView {
                    buf: &off_1d_bad,
                    shape: &o2_s,
                    strides: &o2_st,
                    offset: 0,
                    dtype: DType::I64,
                }),
                EmbeddingBagMode::Sum,
                None,
                None,
            ),
            Err(FireError::InvalidArgument(_))
        ));
    }
    Ok(())
}

#[test]
fn embedding_bag_backward_bounds_and_max_indices_validation_cpu_and_igpu() -> FireResult<()> {
    let w_s = Shape::new(&[4, 2]);
    let w_st = Strides::contiguous(&w_s);
    let go_s = Shape::new(&[2, 2]);
    let go_st = Strides::contiguous(&go_s);
    let idx_s = Shape::new(&[3]);
    let idx_st = Strides::contiguous(&idx_s);
    let off_s = Shape::new(&[2]);
    let off_st = Strides::contiguous(&off_s);

    for dev in test_devices() {
        let w_b = f32_buf(dev, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])?;
        let go_b = f32_buf(dev, &[1.0, 2.0, 3.0, 4.0])?;
        let idx_ok = i64_buf(dev, &[0, 2, 3])?;
        let idx_oob = i64_buf(dev, &[0, 4, 3])?;
        let idx_neg = i64_buf(dev, &[0, -1, 3])?;
        let off_ok = i64_buf(dev, &[0, 2])?;
        let off_bad = i64_buf(dev, &[1, 2])?;
        let psw_b = f32_buf(dev, &[1.0, 2.0, 3.0])?;
        // Valid max_indices placed at offset 3 surrounded by invalid sentinels.
        let max_padded = i32_buf(dev, &[99, 99, 99, 2, 0, 3, -1, 99])?;
        let max_oob = i32_buf(dev, &[2, 0, 5, 3])?;

        let vw = TensorView {
            buf: &w_b,
            shape: &w_s,
            strides: &w_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo = TensorView {
            buf: &go_b,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vi_ok = TensorView {
            buf: &idx_ok,
            shape: &idx_s,
            strides: &idx_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vi_oob = TensorView {
            buf: &idx_oob,
            shape: &idx_s,
            strides: &idx_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vi_neg = TensorView {
            buf: &idx_neg,
            shape: &idx_s,
            strides: &idx_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vo_ok = TensorView {
            buf: &off_ok,
            shape: &off_s,
            strides: &off_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vo_bad = TensorView {
            buf: &off_bad,
            shape: &off_s,
            strides: &off_st,
            offset: 0,
            dtype: DType::I64,
        };
        let vpsw = TensorView {
            buf: &psw_b,
            shape: &idx_s,
            strides: &idx_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vmax_off = TensorView {
            buf: &max_padded,
            shape: &go_s,
            strides: &go_st,
            offset: 3,
            dtype: DType::I32,
        };
        let vmax_oob = TensorView {
            buf: &max_oob,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype: DType::I32,
        };

        // 1) Max mode missing max_indices -> InvalidArgument.
        assert!(matches!(
            run_embedding_bag_backward(
                vgo,
                vw,
                vi_ok,
                Some(vo_ok),
                EmbeddingBagMode::Max,
                None,
                None,
                None,
                true,
                false,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        // 2) Max mode undersized max_indices -> ShapeMismatch.
        let small_s = Shape::new(&[1, 2]);
        let small_st = Strides::contiguous(&small_s);
        assert!(matches!(
            run_embedding_bag_backward(
                vgo,
                vw,
                vi_ok,
                Some(vo_ok),
                EmbeddingBagMode::Max,
                None,
                Some(TensorView {
                    buf: &max_padded,
                    shape: &small_s,
                    strides: &small_st,
                    offset: 3,
                    dtype: DType::I32,
                }),
                None,
                true,
                false,
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        // 3) Max mode wrong dtype max_indices -> DTypeMismatch.
        assert!(matches!(
            run_embedding_bag_backward(
                vgo,
                vw,
                vi_ok,
                Some(vo_ok),
                EmbeddingBagMode::Max,
                None,
                Some(vgo),
                None,
                true,
                false,
            ),
            Err(FireError::DTypeMismatch(_))
        ));
        // 4) Max mode with non-zero offset max_indices scatters to exact rows.
        let (gw_max, _) = run_embedding_bag_backward(
            vgo,
            vw,
            vi_ok,
            Some(vo_ok),
            EmbeddingBagMode::Max,
            None,
            Some(vmax_off),
            None,
            true,
            false,
        )?;
        let gw_v = gw_max
            .ok_or_else(|| FireError::BackendError("missing gw_max".into()))?
            .copy_to_host_f32()?;
        // bag0: col0->row2 (+1.0), col1->row0 (+2.0); bag1: col0->row3 (+3.0), col1->-1 (skip)
        assert_eq!(gw_v, vec![0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 3.0, 0.0]);

        // 5) OOB indices / max_indices / bad offsets rejected across weight & psw backward.
        for bad_vi in [vi_oob, vi_neg] {
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    bad_vi,
                    Some(vo_ok),
                    EmbeddingBagMode::Sum,
                    Some(vpsw),
                    None,
                    None,
                    true,
                    true,
                ),
                Err(FireError::OutOfBounds(_))
            ));
            assert!(matches!(
                run_embedding_bag_backward(
                    vgo,
                    vw,
                    bad_vi,
                    Some(vo_ok),
                    EmbeddingBagMode::Sum,
                    Some(vpsw),
                    None,
                    None,
                    false,
                    true,
                ),
                Err(FireError::OutOfBounds(_))
            ));
        }
        assert!(matches!(
            run_embedding_bag_backward(
                vgo,
                vw,
                vi_ok,
                Some(vo_ok),
                EmbeddingBagMode::Max,
                None,
                Some(vmax_oob),
                None,
                true,
                false,
            ),
            Err(FireError::OutOfBounds(_))
        ));
        assert!(matches!(
            run_embedding_bag_backward(
                vgo,
                vw,
                vi_ok,
                Some(vo_bad),
                EmbeddingBagMode::Sum,
                Some(vpsw),
                None,
                None,
                false,
                true,
            ),
            Err(FireError::InvalidArgument(_))
        ));
    }
    Ok(())
}

#[test]
fn csr_spmm_empty_output_validates_indices_cpu_and_igpu() -> FireResult<()> {
    let crow_s = Shape::new(&[3]);
    let crow_st = Strides::contiguous(&crow_s);
    let nnz_s = Shape::new(&[1]);
    let nnz_st = Strides::contiguous(&nnz_s);
    let b_s = Shape::new(&[3, 0]);
    let b_st = Strides::contiguous(&b_s);

    for dev in test_devices() {
        let crow_ok = i64_buf(dev, &[0, 1, 1])?;
        let crow_bad = i64_buf(dev, &[0, 2, 1])?;
        let col_ok = i64_buf(dev, &[2])?;
        let col_oob = i64_buf(dev, &[3])?;
        let vals_b = f32_buf(dev, &[1.0])?;
        let empty_b = StorageBuffer::alloc_zeroed(dev, 0)?;

        let vval = TensorView {
            buf: &vals_b,
            shape: &nnz_s,
            strides: &nnz_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vb = TensorView {
            buf: &empty_b,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype: DType::F32,
        };

        let out = run_csr_spmm_dispatch(
            TensorView {
                buf: &crow_ok,
                shape: &crow_s,
                strides: &crow_st,
                offset: 0,
                dtype: DType::I64,
            },
            TensorView {
                buf: &col_ok,
                shape: &nnz_s,
                strides: &nnz_st,
                offset: 0,
                dtype: DType::I64,
            },
            vval,
            vb,
            2,
            3,
            0,
        )?;
        assert_eq!(out.byte_len(), 0);

        assert!(matches!(
            run_csr_spmm_dispatch(
                TensorView {
                    buf: &crow_bad,
                    shape: &crow_s,
                    strides: &crow_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                TensorView {
                    buf: &col_ok,
                    shape: &nnz_s,
                    strides: &nnz_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                vval,
                vb,
                2,
                3,
                0,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_csr_spmm_dispatch(
                TensorView {
                    buf: &crow_ok,
                    shape: &crow_s,
                    strides: &crow_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                TensorView {
                    buf: &col_oob,
                    shape: &nnz_s,
                    strides: &nnz_st,
                    offset: 0,
                    dtype: DType::I64,
                },
                vval,
                vb,
                2,
                3,
                0,
            ),
            Err(FireError::OutOfBounds(_))
        ));
    }
    Ok(())
}
