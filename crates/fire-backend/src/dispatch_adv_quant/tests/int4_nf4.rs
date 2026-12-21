use fire_types::{DType, Device, FireError, Shape, Strides};

use super::super::*;
use super::{
    assert_close, decode_float_bytes, make_float_buf, make_i32_buf, make_u8_buf, pack_nibbles_2d,
    pack_nibbles_flat,
};
use crate::{meta, StorageBuffer, TensorView};

#[test]
fn int4_cpu_symmetric_asymmetric_all_dtypes_and_f64_gradcheck() {
    // Test odd in_features=5, group_size=5, out_features=3, plus even in_features=4, group_size=2.
    let out_f = 3usize;
    let in_f = 4usize;
    let group_size = 2usize;
    let nibbles: Vec<u8> = vec![
        0, 8, 15, 3, // row 0
        7, 9, 1, 14, // row 1
        4, 12, 6, 10, // row 2
    ];
    let packed = pack_nibbles_2d(out_f, in_f, &nibbles);
    let scales = vec![0.25f64, 0.5, 0.125, 0.75, 0.4, 0.2];
    let zeros = vec![8u8, 6, 7, 5, 9, 8];

    let w_shape = Shape::new(&[out_f, in_f.div_ceil(2)]);
    let w_st = Strides::contiguous(&w_shape);
    let sg_shape = Shape::new(&[out_f, in_f / group_size]);
    let sg_st = Strides::contiguous(&sg_shape);

    let w_buf = make_u8_buf(Device::Cpu, &packed);
    let s_buf = make_float_buf(Device::Cpu, &scales, DType::F32);
    let z_buf = make_u8_buf(Device::Cpu, &zeros);

    let vw = TensorView {
        buf: &w_buf,
        shape: &w_shape,
        strides: &w_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vs = TensorView {
        buf: &s_buf,
        shape: &sg_shape,
        strides: &sg_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vz = TensorView {
        buf: &z_buf,
        shape: &sg_shape,
        strides: &sg_st,
        offset: 0,
        dtype: DType::U8,
    };

    for asymmetric in [false, true] {
        let z_opt = asymmetric.then_some(vz);
        let mut expected_w = vec![0.0f64; out_f * in_f];
        for o in 0..out_f {
            for k in 0..in_f {
                let g = k / group_size;
                let zp = if asymmetric {
                    f64::from(zeros[o * 2 + g])
                } else {
                    8.0
                };
                expected_w[o * in_f + k] =
                    (f64::from(nibbles[o * in_f + k]) - zp) * f64::from(scales[o * 2 + g] as f32);
            }
        }

        for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F64 => 1e-12,
                DType::F32 => 1e-6,
                DType::F16 => 1e-2,
                DType::BF16 => 4e-2,
                _ => 1e-5,
            };
            let (dshape, dbuf) = run_int4_dequant(vw, vs, z_opt, out_f, in_f, group_size, dtype)
                .expect("int4_dequant");
            assert_eq!(dshape.dims(), &[out_f, in_f]);
            let got_w = decode_float_bytes(&dbuf.copy_to_host_bytes().expect("d2h"), dtype);
            assert_close(&got_w, &expected_w, tol, "int4_dequant");

            // 2D batched linear with bias
            let x_vals = vec![1.0, -0.5, 0.25, 2.0, -1.5, 0.75, 1.25, -0.5];
            let bias_vals = vec![0.1, -0.2, 0.3];
            let x_shape = Shape::new(&[2, in_f]);
            let x_st = Strides::contiguous(&x_shape);
            let b_shape = Shape::new(&[out_f]);
            let b_st = Strides::contiguous(&b_shape);
            let x_buf = make_float_buf(Device::Cpu, &x_vals, dtype);
            let b_buf = make_float_buf(Device::Cpu, &bias_vals, dtype);
            let vx = TensorView {
                buf: &x_buf,
                shape: &x_shape,
                strides: &x_st,
                offset: 0,
                dtype,
            };
            let vb = TensorView {
                buf: &b_buf,
                shape: &b_shape,
                strides: &b_st,
                offset: 0,
                dtype,
            };
            let (y_shape, y_buf) =
                run_int4_linear(vx, vw, vs, z_opt, Some(vb), out_f, in_f, group_size)
                    .expect("int4_linear");
            assert_eq!(y_shape.dims(), &[2, out_f]);
            let got_y = decode_float_bytes(&y_buf.copy_to_host_bytes().expect("d2h"), dtype);

            let mut exp_y = vec![0.0f64; 2 * out_f];
            for m in 0..2 {
                for o in 0..out_f {
                    let mut acc = bias_vals[o];
                    for k in 0..in_f {
                        acc += x_vals[m * in_f + k] * expected_w[o * in_f + k];
                    }
                    exp_y[m * out_f + o] = acc;
                }
            }
            assert_close(&got_y, &exp_y, tol * 4.0, "int4_linear");

            // 1D rank-1 linear without bias
            let x1_shape = Shape::new(&[in_f]);
            let x1_st = Strides::contiguous(&x1_shape);
            let x1_buf = make_float_buf(Device::Cpu, &x_vals[..in_f], dtype);
            let vx1 = TensorView {
                buf: &x1_buf,
                shape: &x1_shape,
                strides: &x1_st,
                offset: 0,
                dtype,
            };
            let (y1_shape, y1_buf) =
                run_int4_linear(vx1, vw, vs, z_opt, None, out_f, in_f, group_size)
                    .expect("int4_linear 1d");
            assert_eq!(y1_shape.dims(), &[out_f]);
            let got_y1 = decode_float_bytes(&y1_buf.copy_to_host_bytes().expect("d2h"), dtype);
            let exp_y1: Vec<f64> = (0..out_f).map(|o| exp_y[o] - bias_vals[o]).collect();
            assert_close(&got_y1, &exp_y1, tol * 4.0, "int4_linear_1d");

            // Backward_x check
            let go_vals = vec![0.5, -1.0, 0.25, -0.75, 0.4, 1.2];
            let go_shape = Shape::new(&[2, out_f]);
            let go_st = Strides::contiguous(&go_shape);
            let go_buf = make_float_buf(Device::Cpu, &go_vals, dtype);
            let vgo = TensorView {
                buf: &go_buf,
                shape: &go_shape,
                strides: &go_st,
                offset: 0,
                dtype,
            };
            let gx_buf = run_int4_linear_backward_x(vgo, vw, vs, z_opt, out_f, in_f, group_size)
                .expect("int4_bwd_x");
            let got_gx = decode_float_bytes(&gx_buf.copy_to_host_bytes().expect("d2h"), dtype);
            let mut exp_gx = vec![0.0f64; 2 * in_f];
            for m in 0..2 {
                for k in 0..in_f {
                    let mut acc = 0.0f64;
                    for o in 0..out_f {
                        acc += go_vals[m * out_f + o] * expected_w[o * in_f + k];
                    }
                    exp_gx[m * in_f + k] = acc;
                }
            }
            assert_close(&got_gx, &exp_gx, tol * 4.0, "int4_bwd_x");
        }
    }

    // Finite-difference F64 gradcheck for INT4 linear
    let x_vals = vec![0.3, -1.1, 0.7, 0.2, -0.5, 0.9, -0.4, 1.3];
    let go_vals = vec![0.6, -0.3, 1.1, -0.8, 0.5, 0.2];
    let x_shape = Shape::new(&[2, in_f]);
    let x_st = Strides::contiguous(&x_shape);
    let go_shape = Shape::new(&[2, out_f]);
    let go_st = Strides::contiguous(&go_shape);
    let go_buf = make_float_buf(Device::Cpu, &go_vals, DType::F64);
    let vgo = TensorView {
        buf: &go_buf,
        shape: &go_shape,
        strides: &go_st,
        offset: 0,
        dtype: DType::F64,
    };
    let gx_analytic = run_int4_linear_backward_x(vgo, vw, vs, Some(vz), out_f, in_f, group_size)
        .expect("f64 analytic gx")
        .copy_to_host_f64()
        .expect("d2h");
    let eps = 1e-6f64;
    for idx in 0..x_vals.len() {
        let mut xp = x_vals.clone();
        let mut xm = x_vals.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let bp = make_float_buf(Device::Cpu, &xp, DType::F64);
        let bm = make_float_buf(Device::Cpu, &xm, DType::F64);
        let yp = run_int4_linear(
            TensorView {
                buf: &bp,
                shape: &x_shape,
                strides: &x_st,
                offset: 0,
                dtype: DType::F64,
            },
            vw,
            vs,
            Some(vz),
            None,
            out_f,
            in_f,
            group_size,
        )
        .expect("fwd+")
        .1
        .copy_to_host_f64()
        .expect("d2h");
        let ym = run_int4_linear(
            TensorView {
                buf: &bm,
                shape: &x_shape,
                strides: &x_st,
                offset: 0,
                dtype: DType::F64,
            },
            vw,
            vs,
            Some(vz),
            None,
            out_f,
            in_f,
            group_size,
        )
        .expect("fwd-")
        .1
        .copy_to_host_f64()
        .expect("d2h");
        let lp: f64 = yp.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
        let lm: f64 = ym.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (gx_analytic[idx] - fd).abs() < 1e-9,
            "INT4 gradcheck mismatch at {idx}: analytic={} fd={fd}",
            gx_analytic[idx]
        );
    }

    // Odd in_features=3, group_size=3, 0-batch M=0
    let odd_nibbles = vec![1u8, 15, 7, 2, 10, 0];
    let odd_packed = pack_nibbles_2d(2, 3, &odd_nibbles);
    let odd_w_shape = Shape::new(&[2, 2]);
    let odd_w_st = Strides::contiguous(&odd_w_shape);
    let odd_s_shape = Shape::new(&[2, 1]);
    let odd_s_st = Strides::contiguous(&odd_s_shape);
    let odd_w_buf = make_u8_buf(Device::Cpu, &odd_packed);
    let odd_s_buf = make_float_buf(Device::Cpu, &[0.5, 1.0], DType::F32);
    let odd_vw = TensorView {
        buf: &odd_w_buf,
        shape: &odd_w_shape,
        strides: &odd_w_st,
        offset: 0,
        dtype: DType::U8,
    };
    let odd_vs = TensorView {
        buf: &odd_s_buf,
        shape: &odd_s_shape,
        strides: &odd_s_st,
        offset: 0,
        dtype: DType::F32,
    };
    let (_, odd_deq) =
        run_int4_dequant(odd_vw, odd_vs, None, 2, 3, 3, DType::F32).expect("odd dequant");
    assert_eq!(
        odd_deq.copy_to_host_f32().expect("d2h"),
        vec![-3.5, 3.5, -0.5, -6.0, 2.0, -8.0]
    );
    let empty_x_shape = Shape::new(&[0, 3]);
    let empty_x_st = Strides::contiguous(&empty_x_shape);
    let empty_x_buf = StorageBuffer::alloc_zeroed(Device::Cpu, 0).expect("empty");
    let (empty_y_shape, empty_y_buf) = run_int4_linear(
        TensorView {
            buf: &empty_x_buf,
            shape: &empty_x_shape,
            strides: &empty_x_st,
            offset: 0,
            dtype: DType::F32,
        },
        odd_vw,
        odd_vs,
        None,
        None,
        2,
        3,
        3,
    )
    .expect("M=0 int4_linear");
    assert_eq!(empty_y_shape.dims(), &[0, 2]);
    assert_eq!(empty_y_buf.byte_len(), 0);
}

#[test]
fn nf4_cpu_single_and_double_quant_all_dtypes_and_f64_gradcheck() {
    // Odd total: 3x3 = 9, block_size = 3 (3 blocks), dq_block_size = 2 (2 superblocks)
    let out_f = 3usize;
    let in_f = 3usize;
    let block_size = 3usize;
    let dq_block_size = 2usize;
    let nibbles: Vec<u8> = vec![0, 7, 15, 3, 11, 14, 1, 8, 12];
    let packed = pack_nibbles_flat(&nibbles);
    let absmax_f32 = vec![0.5f64, 1.25, 0.75];
    let absmax_u8 = vec![100u8, 250, 150];
    let dq_scales = vec![0.005f64, 0.004];

    let w_shape = Shape::new(&[packed.len()]);
    let w_st = Strides::contiguous(&w_shape);
    let abs_shape = Shape::new(&[3]);
    let abs_st = Strides::contiguous(&abs_shape);
    let dq_shape = Shape::new(&[2]);
    let dq_st = Strides::contiguous(&dq_shape);

    let w_buf = make_u8_buf(Device::Cpu, &packed);
    let abs_f32_buf = make_float_buf(Device::Cpu, &absmax_f32, DType::F32);
    let abs_u8_buf = make_u8_buf(Device::Cpu, &absmax_u8);
    let dq_buf = make_float_buf(Device::Cpu, &dq_scales, DType::F32);

    let vw = TensorView {
        buf: &w_buf,
        shape: &w_shape,
        strides: &w_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vabs_f32 = TensorView {
        buf: &abs_f32_buf,
        shape: &abs_shape,
        strides: &abs_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vabs_u8 = TensorView {
        buf: &abs_u8_buf,
        shape: &abs_shape,
        strides: &abs_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vdq = TensorView {
        buf: &dq_buf,
        shape: &dq_shape,
        strides: &dq_st,
        offset: 0,
        dtype: DType::F32,
    };

    for double_q in [false, true] {
        let (vabs, dq_opt) = if double_q {
            (vabs_u8, Some(vdq))
        } else {
            (vabs_f32, None)
        };

        let mut exp_w = vec![0.0f64; out_f * in_f];
        for idx in 0..(out_f * in_f) {
            let blk = idx / block_size;
            let s = if double_q {
                f64::from(absmax_u8[blk]) * f64::from(dq_scales[blk / dq_block_size] as f32)
            } else {
                f64::from(absmax_f32[blk] as f32)
            };
            exp_w[idx] = f64::from(NF4_CODEBOOK[nibbles[idx] as usize]) * s;
        }

        for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
            let tol = match dtype {
                DType::F64 => 1e-12,
                DType::F32 => 1e-6,
                DType::F16 => 1e-2,
                DType::BF16 => 4e-2,
                _ => 1e-5,
            };
            let (dshape, dbuf) = run_nf4_dequant(
                vw,
                vabs,
                dq_opt,
                out_f,
                in_f,
                block_size,
                dq_block_size,
                dtype,
            )
            .expect("nf4_dequant");
            assert_eq!(dshape.dims(), &[out_f, in_f]);
            let got_w = decode_float_bytes(&dbuf.copy_to_host_bytes().expect("d2h"), dtype);
            assert_close(&got_w, &exp_w, tol, "nf4_dequant");

            // 3D batched input [2, 1, 3]
            let x_vals = vec![0.5, -1.0, 2.0, -0.25, 0.75, -1.5];
            let bias_vals = vec![0.2, -0.1, 0.05];
            let x_shape = Shape::new(&[2, 1, in_f]);
            let x_st = Strides::contiguous(&x_shape);
            let b_shape = Shape::new(&[out_f]);
            let b_st = Strides::contiguous(&b_shape);
            let x_buf = make_float_buf(Device::Cpu, &x_vals, dtype);
            let b_buf = make_float_buf(Device::Cpu, &bias_vals, dtype);
            let vx = TensorView {
                buf: &x_buf,
                shape: &x_shape,
                strides: &x_st,
                offset: 0,
                dtype,
            };
            let vb = TensorView {
                buf: &b_buf,
                shape: &b_shape,
                strides: &b_st,
                offset: 0,
                dtype,
            };
            let (y_shape, y_buf) = run_nf4_linear(
                vx,
                vw,
                vabs,
                dq_opt,
                Some(vb),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("nf4_linear");
            assert_eq!(y_shape.dims(), &[2, 1, out_f]);
            let got_y = decode_float_bytes(&y_buf.copy_to_host_bytes().expect("d2h"), dtype);
            let mut exp_y = vec![0.0f64; 2 * out_f];
            for m in 0..2 {
                for o in 0..out_f {
                    let mut acc = bias_vals[o];
                    for k in 0..in_f {
                        acc += x_vals[m * in_f + k] * exp_w[o * in_f + k];
                    }
                    exp_y[m * out_f + o] = acc;
                }
            }
            assert_close(&got_y, &exp_y, tol * 4.0, "nf4_linear");

            let go_vals = vec![1.0, -0.5, 0.25, -0.4, 0.8, 0.6];
            let go_shape = Shape::new(&[2, 1, out_f]);
            let go_st = Strides::contiguous(&go_shape);
            let go_buf = make_float_buf(Device::Cpu, &go_vals, dtype);
            let vgo = TensorView {
                buf: &go_buf,
                shape: &go_shape,
                strides: &go_st,
                offset: 0,
                dtype,
            };
            let gx_buf = run_nf4_linear_backward_x(
                vgo,
                vw,
                vabs,
                dq_opt,
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("nf4_bwd_x");
            let got_gx = decode_float_bytes(&gx_buf.copy_to_host_bytes().expect("d2h"), dtype);
            let mut exp_gx = vec![0.0f64; 2 * in_f];
            for m in 0..2 {
                for k in 0..in_f {
                    let mut acc = 0.0f64;
                    for o in 0..out_f {
                        acc += go_vals[m * out_f + o] * exp_w[o * in_f + k];
                    }
                    exp_gx[m * in_f + k] = acc;
                }
            }
            assert_close(&got_gx, &exp_gx, tol * 4.0, "nf4_bwd_x");
        }
    }

    // F64 finite-difference gradcheck for double-quant NF4 linear
    let x_vals = vec![0.4, -0.7, 1.2, -0.9, 0.3, 0.8];
    let go_vals = vec![0.5, -0.2, 0.9, 0.1, -0.6, 0.7];
    let x_shape = Shape::new(&[2, in_f]);
    let x_st = Strides::contiguous(&x_shape);
    let go_shape = Shape::new(&[2, out_f]);
    let go_st = Strides::contiguous(&go_shape);
    let go_buf = make_float_buf(Device::Cpu, &go_vals, DType::F64);
    let vgo = TensorView {
        buf: &go_buf,
        shape: &go_shape,
        strides: &go_st,
        offset: 0,
        dtype: DType::F64,
    };
    let gx_analytic = run_nf4_linear_backward_x(
        vgo,
        vw,
        vabs_u8,
        Some(vdq),
        out_f,
        in_f,
        block_size,
        dq_block_size,
    )
    .expect("nf4 f64 analytic gx")
    .copy_to_host_f64()
    .expect("d2h");
    let eps = 1e-6f64;
    for idx in 0..x_vals.len() {
        let mut xp = x_vals.clone();
        let mut xm = x_vals.clone();
        xp[idx] += eps;
        xm[idx] -= eps;
        let bp = make_float_buf(Device::Cpu, &xp, DType::F64);
        let bm = make_float_buf(Device::Cpu, &xm, DType::F64);
        let yp = run_nf4_linear(
            TensorView {
                buf: &bp,
                shape: &x_shape,
                strides: &x_st,
                offset: 0,
                dtype: DType::F64,
            },
            vw,
            vabs_u8,
            Some(vdq),
            None,
            out_f,
            in_f,
            block_size,
            dq_block_size,
        )
        .expect("fwd+")
        .1
        .copy_to_host_f64()
        .expect("d2h");
        let ym = run_nf4_linear(
            TensorView {
                buf: &bm,
                shape: &x_shape,
                strides: &x_st,
                offset: 0,
                dtype: DType::F64,
            },
            vw,
            vabs_u8,
            Some(vdq),
            None,
            out_f,
            in_f,
            block_size,
            dq_block_size,
        )
        .expect("fwd-")
        .1
        .copy_to_host_f64()
        .expect("d2h");
        let lp: f64 = yp.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
        let lm: f64 = ym.iter().zip(&go_vals).map(|(a, b)| a * b).sum();
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (gx_analytic[idx] - fd).abs() < 1e-9,
            "NF4 gradcheck mismatch at {idx}: analytic={} fd={fd}",
            gx_analytic[idx]
        );
    }
}

#[test]
fn meta_device_all_ops_zero_byte_and_validation_errors() {
    let meta_before = crate::execution_stats().meta_ops;

    let w4_s = Shape::new(&[3, 2]);
    let w4_st = Strides::contiguous(&w4_s);
    let sc4_s = Shape::new(&[3, 2]);
    let sc4_st = Strides::contiguous(&sc4_s);
    let x_s = Shape::new(&[2, 4]);
    let x_st = Strides::contiguous(&x_s);
    let go_s = Shape::new(&[2, 3]);
    let go_st = Strides::contiguous(&go_s);
    let b_s = Shape::new(&[3]);
    let b_st = Strides::contiguous(&b_s);

    let mw4 = meta::empty_output(&w4_s, DType::U8);
    let msc4 = meta::empty_output(&sc4_s, DType::F32);
    let mz4 = meta::empty_output(&sc4_s, DType::U8);
    let mx = meta::empty_output(&x_s, DType::F16);
    let mgo = meta::empty_output(&go_s, DType::F16);
    let mb = meta::empty_output(&b_s, DType::F16);

    let vw4 = TensorView {
        buf: &mw4,
        shape: &w4_s,
        strides: &w4_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vsc4 = TensorView {
        buf: &msc4,
        shape: &sc4_s,
        strides: &sc4_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vz4 = TensorView {
        buf: &mz4,
        shape: &sc4_s,
        strides: &sc4_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vx = TensorView {
        buf: &mx,
        shape: &x_s,
        strides: &x_st,
        offset: 0,
        dtype: DType::F16,
    };
    let vgo = TensorView {
        buf: &mgo,
        shape: &go_s,
        strides: &go_st,
        offset: 0,
        dtype: DType::F16,
    };
    let vb = TensorView {
        buf: &mb,
        shape: &b_s,
        strides: &b_st,
        offset: 0,
        dtype: DType::F16,
    };

    let (ds, db) = run_int4_dequant(vw4, vsc4, Some(vz4), 3, 4, 2, DType::F16).expect("m1");
    assert_eq!(ds.dims(), &[3, 4]);
    assert_eq!(db.device(), Device::Meta);
    assert_eq!(db.byte_len(), 24);

    let (ls, lb) = run_int4_linear(vx, vw4, vsc4, Some(vz4), Some(vb), 3, 4, 2).expect("m2");
    assert_eq!(ls.dims(), &[2, 3]);
    assert_eq!(lb.byte_len(), 12);

    let gxb = run_int4_linear_backward_x(vgo, vw4, vsc4, Some(vz4), 3, 4, 2).expect("m3");
    assert_eq!(gxb.device(), Device::Meta);
    assert_eq!(gxb.byte_len(), 16);

    // NF4 double-quant on Meta
    let nf_w_s = Shape::new(&[6]);
    let nf_w_st = Strides::contiguous(&nf_w_s);
    let nf_abs_s = Shape::new(&[3]);
    let nf_abs_st = Strides::contiguous(&nf_abs_s);
    let nf_dq_s = Shape::new(&[2]);
    let nf_dq_st = Strides::contiguous(&nf_dq_s);
    let mnfw = meta::empty_output(&nf_w_s, DType::U8);
    let mnfa = meta::empty_output(&nf_abs_s, DType::U8);
    let mnfd = meta::empty_output(&nf_dq_s, DType::F32);
    let vnfw = TensorView {
        buf: &mnfw,
        shape: &nf_w_s,
        strides: &nf_w_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vnfa = TensorView {
        buf: &mnfa,
        shape: &nf_abs_s,
        strides: &nf_abs_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vnfd = TensorView {
        buf: &mnfd,
        shape: &nf_dq_s,
        strides: &nf_dq_st,
        offset: 0,
        dtype: DType::F32,
    };

    let (nds, ndb) = run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 4, 2, DType::BF16).expect("m4");
    assert_eq!(nds.dims(), &[3, 4]);
    assert_eq!(ndb.byte_len(), 24);
    let (nls, nlb) = run_nf4_linear(vx, vnfw, vnfa, Some(vnfd), Some(vb), 3, 4, 4, 2).expect("m5");
    assert_eq!(nls.dims(), &[2, 3]);
    assert_eq!(nlb.byte_len(), 12);
    let ngxb = run_nf4_linear_backward_x(vgo, vnfw, vnfa, Some(vnfd), 3, 4, 4, 2).expect("m6");
    assert_eq!(ngxb.byte_len(), 16);

    // FakeQuantize per-tensor & per-channel on Meta
    let fq1 = run_fake_quantize_per_tensor(vx, 0.1, 0, -128, 127).expect("m7");
    assert_eq!(fq1.byte_len(), 16);
    let fq2 = run_fake_quantize_per_tensor_backward(vx, vx, 0.1, 0, -128, 127).expect("m8");
    assert_eq!(fq2.byte_len(), 16);

    let c4_s = Shape::new(&[4]);
    let c4_st = Strides::contiguous(&c4_s);
    let msc = meta::empty_output(&c4_s, DType::F32);
    let mzp = meta::empty_output(&c4_s, DType::I32);
    let vsc = TensorView {
        buf: &msc,
        shape: &c4_s,
        strides: &c4_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vzp = TensorView {
        buf: &mzp,
        shape: &c4_s,
        strides: &c4_st,
        offset: 0,
        dtype: DType::I32,
    };
    let fq3 = run_fake_quantize_per_channel(vx, vsc, vzp, 1, 0, 255).expect("m9");
    assert_eq!(fq3.byte_len(), 16);
    let fq4 = run_fake_quantize_per_channel_backward(vx, vx, vsc, vzp, 1, 0, 255).expect("m10");
    assert_eq!(fq4.byte_len(), 16);

    assert!(crate::execution_stats().meta_ops >= meta_before + 10);

    // Error cases
    assert!(matches!(
        run_int4_dequant(vw4, vsc4, None, 3, 4, 0, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_int4_dequant(vw4, vsc4, None, 3, 4, 3, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_int4_dequant(vw4, vsc4, None, 0, 4, 2, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 0, 2, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 5, 2, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_nf4_dequant(vnfw, vnfa, Some(vnfd), 3, 4, 4, 0, DType::F32),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_tensor(vx, 0.0, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_tensor(vx, -0.5, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_tensor(vx, f64::NAN, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_tensor(vx, f64::INFINITY, 0, -128, 127),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_tensor(vx, 0.1, 0, 10, 5),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_channel(vx, vsc, vzp, 2, 0, 255),
        Err(FireError::OutOfBounds(_) | FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_channel(vx, vsc, vzp, 1, 10, 5),
        Err(FireError::InvalidArgument(_))
    ));

    // CPU invalid per-channel scale values (negative, zero, NaN, Inf)
    let bad_x = make_float_buf(Device::Cpu, &[1.0, 2.0, 3.0, 4.0], DType::F32);
    let bad_z = make_i32_buf(Device::Cpu, &[0, 0]);
    let bx_s = Shape::new(&[2, 2]);
    let bx_st = Strides::contiguous(&bx_s);
    let c2_s = Shape::new(&[2]);
    let c2_st = Strides::contiguous(&c2_s);
    let vbx = TensorView {
        buf: &bad_x,
        shape: &bx_s,
        strides: &bx_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vbz = TensorView {
        buf: &bad_z,
        shape: &c2_s,
        strides: &c2_st,
        offset: 0,
        dtype: DType::I32,
    };
    for bad_val in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        let bad_sc = make_float_buf(Device::Cpu, &[0.5, bad_val], DType::F32);
        let vbsc = TensorView {
            buf: &bad_sc,
            shape: &c2_s,
            strides: &c2_st,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(matches!(
            run_fake_quantize_per_channel(vbx, vbsc, vbz, 1, -8, 7),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            run_fake_quantize_per_channel_backward(vbx, vbx, vbsc, vbz, 1, -8, 7),
            Err(FireError::InvalidArgument(_))
        ));
    }
}
