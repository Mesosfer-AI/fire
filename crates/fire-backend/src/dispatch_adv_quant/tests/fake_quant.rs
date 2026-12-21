use fire_types::{DType, Device, FireError, Shape, Strides};

use super::super::*;
use super::{
    assert_close, decode_float_bytes, make_float_buf, make_i32_buf, make_i64_buf, make_u8_buf,
    pack_nibbles_2d, pack_nibbles_flat,
};
use crate::{StorageBuffer, TensorView};

#[test]
fn fake_quantize_per_tensor_and_per_channel_cpu_semantics() {
    // Test IEEE round-half-to-even (ties to even), clamping, and exact STE boundary mask!
    // scale = 0.5, zp = 1, qmin = -2, qmax = 3
    // x / scale:
    //  -2.0 -> -4.0 -> +1 = -3 (clamped to -2 -> y = -1.5, grad = 0)
    //  -1.5 -> -3.0 -> +1 = -2 (exact qmin boundary -> y = -1.5, grad = go!)
    //  -0.75 -> -1.5 -> ties_even(-1.5) = -2 -> +1 = -1 (y = -1.0, grad = go)
    //  -0.25 -> -0.5 -> ties_even(-0.5) = 0 -> +1 = 1 (y = 0.0, grad = go)
    //   0.25 ->  0.5 -> ties_even(0.5)  = 0 -> +1 = 1 (y = 0.0, grad = go)
    //   0.75 ->  1.5 -> ties_even(1.5)  = 2 -> +1 = 3 (exact qmax boundary -> y = 1.0, grad = go!)
    //   1.25 ->  2.5 -> ties_even(2.5)  = 2 -> +1 = 3 (exact qmax boundary -> y = 1.0, grad = go!)
    //   1.75 ->  3.5 -> ties_even(3.5)  = 4 -> +1 = 5 (clamped to 3 -> y = 1.0, grad = 0)
    let x_vals = vec![-2.0, -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75];
    let go_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let exp_y = vec![-1.5, -1.5, -1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    let exp_gx = vec![0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0];

    let shape = Shape::new(&[2, 4]);
    let strides = Strides::contiguous(&shape);

    for dtype in [DType::F64, DType::F32, DType::F16, DType::BF16] {
        let x_buf = make_float_buf(Device::Cpu, &x_vals, dtype);
        let go_buf = make_float_buf(Device::Cpu, &go_vals, dtype);
        let vx = TensorView {
            buf: &x_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype,
        };
        let vgo = TensorView {
            buf: &go_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype,
        };
        let y_buf = run_fake_quantize_per_tensor(vx, 0.5, 1, -2, 3).expect("fq_pt");
        let gx_buf =
            run_fake_quantize_per_tensor_backward(vgo, vx, 0.5, 1, -2, 3).expect("fq_pt_bwd");
        let got_y = decode_float_bytes(&y_buf.copy_to_host_bytes().expect("d2h"), dtype);
        let got_gx = decode_float_bytes(&gx_buf.copy_to_host_bytes().expect("d2h"), dtype);
        assert_close(&got_y, &exp_y, 1e-6, "fq_pt_y");
        assert_close(&got_gx, &exp_gx, 1e-6, "fq_pt_gx");
    }

    // Per-channel along axis=1 on [2, 3, 2], testing I32, I64, and F32 zero_point
    let pc_x: Vec<f64> = vec![
        -2.0, 0.25, // n=0, c=0 (scale=0.5, zp=0)
        0.75, 2.5, // n=0, c=1 (scale=0.25, zp=2)
        -1.0, 0.5, // n=0, c=2 (scale=1.0, zp=-1)
        1.5, -0.5, // n=1, c=0
        -1.0, 0.125, // n=1, c=1
        5.0, -4.0, // n=1, c=2
    ];
    let pc_go: Vec<f64> = (1..=12).map(|v| v as f64).collect();
    let pc_scales: Vec<f64> = vec![0.5, 0.25, 1.0];
    let pc_zps_i32 = vec![0i32, 2, -1];
    let pc_zps_i64 = vec![0i64, 2, -1];
    let pc_zps_f32 = vec![0.0f64, 2.0, -1.0];

    let pc_shape = Shape::new(&[2, 3, 2]);
    let pc_st = Strides::contiguous(&pc_shape);
    let c_shape = Shape::new(&[3]);
    let c_st = Strides::contiguous(&c_shape);

    let mut exp_pc_y_int = Vec::with_capacity(12);
    let mut exp_pc_gx_int = Vec::with_capacity(12);
    let mut exp_pc_y_flt = Vec::with_capacity(12);
    let mut exp_pc_gx_flt = Vec::with_capacity(12);
    for flat in 0..12 {
        let ch = (flat / 2) % 3;
        let s = pc_scales[ch];
        let zp = f64::from(pc_zps_i32[ch]);
        let qu_i = (pc_x[flat] / s).round_ties_even() + zp;
        let q_i = qu_i.clamp(-3.0, 3.0);
        exp_pc_y_int.push((q_i - zp) * s);
        exp_pc_gx_int.push(if (-3.0..=3.0).contains(&qu_i) {
            pc_go[flat]
        } else {
            0.0
        });
        let qu_f = (pc_x[flat] / s + zp).round_ties_even();
        let q_f = qu_f.clamp(-3.0, 3.0);
        exp_pc_y_flt.push((q_f - zp) * s);
        exp_pc_gx_flt.push(if (-3.0..=3.0).contains(&qu_f) {
            pc_go[flat]
        } else {
            0.0
        });
    }

    let x_buf = make_float_buf(Device::Cpu, &pc_x, DType::F32);
    let go_buf = make_float_buf(Device::Cpu, &pc_go, DType::F32);
    let s_buf = make_float_buf(Device::Cpu, &pc_scales, DType::F32);
    let z_i32 = make_i32_buf(Device::Cpu, &pc_zps_i32);
    let z_i64 = make_i64_buf(Device::Cpu, &pc_zps_i64);
    let z_f32 = make_float_buf(Device::Cpu, &pc_zps_f32, DType::F32);

    let vx = TensorView {
        buf: &x_buf,
        shape: &pc_shape,
        strides: &pc_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vgo = TensorView {
        buf: &go_buf,
        shape: &pc_shape,
        strides: &pc_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vs = TensorView {
        buf: &s_buf,
        shape: &c_shape,
        strides: &c_st,
        offset: 0,
        dtype: DType::F32,
    };

    for (zbuf, zdt) in [
        (&z_i32, DType::I32),
        (&z_i64, DType::I64),
        (&z_f32, DType::F32),
    ] {
        let vz = TensorView {
            buf: zbuf,
            shape: &c_shape,
            strides: &c_st,
            offset: 0,
            dtype: zdt,
        };
        let y = run_fake_quantize_per_channel(vx, vs, vz, 1, -3, 3)
            .expect("fq_pc")
            .copy_to_host_f32()
            .expect("d2h");
        let gx = run_fake_quantize_per_channel_backward(vgo, vx, vs, vz, 1, -3, 3)
            .expect("fq_pc_bwd")
            .copy_to_host_f32()
            .expect("d2h");
        let y64: Vec<f64> = y.into_iter().map(f64::from).collect();
        let gx64: Vec<f64> = gx.into_iter().map(f64::from).collect();
        let (exp_y, exp_gx) = if zdt.is_floating_point() {
            (&exp_pc_y_flt, &exp_pc_gx_flt)
        } else {
            (&exp_pc_y_int, &exp_pc_gx_int)
        };
        assert_close(&y64, exp_y, 1e-6, "fq_pc_y");
        assert_close(&gx64, exp_gx, 1e-6, "fq_pc_gx");
    }
}

#[test]
fn igpu_parity_all_ops_f32_f16_bf16_zero_fallback() {
    if !crate::igpu_is_available() {
        return;
    }

    let fb_before = crate::execution_stats().cpu_fallback_ops;
    let igpu_before = crate::execution_stats().igpu_ops;

    // 1) INT4 symmetric + asymmetric (dequant, linear, backward_x) across F32, F16, BF16
    let out_f = 3usize;
    let in_f = 6usize;
    let group_size = 3usize;
    let nibbles: Vec<u8> = (0..(out_f * in_f))
        .map(|i| ((i * 5 + 1) % 16) as u8)
        .collect();
    let packed = pack_nibbles_2d(out_f, in_f, &nibbles);
    let scales = vec![0.25, 0.5, 0.125, 0.75, 0.375, 0.625];
    let zeros = vec![8u8, 5, 7, 10, 6, 9];
    let x_vals = vec![
        0.5, -1.0, 0.25, 1.5, -0.75, 0.5, // row 0
        -0.25, 0.75, -1.25, 0.5, 1.0, -0.5, // row 1
    ];
    let bias_vals = vec![0.125, -0.25, 0.5];
    let go_vals = vec![1.0, -0.5, 0.25, -0.75, 0.5, 1.25];

    let w_s = Shape::new(&[out_f, in_f.div_ceil(2)]);
    let w_st = Strides::contiguous(&w_s);
    let sg_s = Shape::new(&[out_f, in_f / group_size]);
    let sg_st = Strides::contiguous(&sg_s);
    let x_s = Shape::new(&[2, in_f]);
    let x_st = Strides::contiguous(&x_s);
    let b_s = Shape::new(&[out_f]);
    let b_st = Strides::contiguous(&b_s);
    let go_s = Shape::new(&[2, out_f]);
    let go_st = Strides::contiguous(&go_s);

    let w_cpu = make_u8_buf(Device::Cpu, &packed);
    let s_cpu = make_float_buf(Device::Cpu, &scales, DType::F32);
    let z_cpu = make_u8_buf(Device::Cpu, &zeros);
    let w_gpu = make_u8_buf(Device::Igpu, &packed);
    let s_gpu = make_float_buf(Device::Igpu, &scales, DType::F32);
    let z_gpu = make_u8_buf(Device::Igpu, &zeros);

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let tol = match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 1e-2,
            DType::BF16 => 4e-2,
            _ => 1e-4,
        };
        let x_cpu = make_float_buf(Device::Cpu, &x_vals, dtype);
        let b_cpu = make_float_buf(Device::Cpu, &bias_vals, dtype);
        let go_cpu = make_float_buf(Device::Cpu, &go_vals, dtype);
        let x_gpu = make_float_buf(Device::Igpu, &x_vals, dtype);
        let b_gpu = make_float_buf(Device::Igpu, &bias_vals, dtype);
        let go_gpu = make_float_buf(Device::Igpu, &go_vals, dtype);

        let vw_c = TensorView {
            buf: &w_cpu,
            shape: &w_s,
            strides: &w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vs_c = TensorView {
            buf: &s_cpu,
            shape: &sg_s,
            strides: &sg_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vz_c = TensorView {
            buf: &z_cpu,
            shape: &sg_s,
            strides: &sg_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vx_c = TensorView {
            buf: &x_cpu,
            shape: &x_s,
            strides: &x_st,
            offset: 0,
            dtype,
        };
        let vb_c = TensorView {
            buf: &b_cpu,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype,
        };
        let vgo_c = TensorView {
            buf: &go_cpu,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype,
        };

        let vw_g = TensorView {
            buf: &w_gpu,
            shape: &w_s,
            strides: &w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vs_g = TensorView {
            buf: &s_gpu,
            shape: &sg_s,
            strides: &sg_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vz_g = TensorView {
            buf: &z_gpu,
            shape: &sg_s,
            strides: &sg_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vx_g = TensorView {
            buf: &x_gpu,
            shape: &x_s,
            strides: &x_st,
            offset: 0,
            dtype,
        };
        let vb_g = TensorView {
            buf: &b_gpu,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype,
        };
        let vgo_g = TensorView {
            buf: &go_gpu,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype,
        };

        for asym in [false, true] {
            let zc = asym.then_some(vz_c);
            let zg = asym.then_some(vz_g);

            let (_, dc) =
                run_int4_dequant(vw_c, vs_c, zc, out_f, in_f, group_size, dtype).expect("cpu deq");
            let (_, dg) =
                run_int4_dequant(vw_g, vs_g, zg, out_f, in_f, group_size, dtype).expect("gpu deq");
            assert_close(
                &decode_float_bytes(&dg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&dc.copy_to_host_bytes().expect("d2h"), dtype),
                tol,
                "igpu int4_dequant",
            );

            let (_, yc) =
                run_int4_linear(vx_c, vw_c, vs_c, zc, Some(vb_c), out_f, in_f, group_size)
                    .expect("cpu lin");
            let (_, yg) =
                run_int4_linear(vx_g, vw_g, vs_g, zg, Some(vb_g), out_f, in_f, group_size)
                    .expect("gpu lin");
            assert_close(
                &decode_float_bytes(&yg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&yc.copy_to_host_bytes().expect("d2h"), dtype),
                tol,
                "igpu int4_linear",
            );

            let gxc = run_int4_linear_backward_x(vgo_c, vw_c, vs_c, zc, out_f, in_f, group_size)
                .expect("cpu gx");
            let gxg = run_int4_linear_backward_x(vgo_g, vw_g, vs_g, zg, out_f, in_f, group_size)
                .expect("gpu gx");
            assert_close(
                &decode_float_bytes(&gxg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&gxc.copy_to_host_bytes().expect("d2h"), dtype),
                tol,
                "igpu int4_bwd_x",
            );
        }
    }

    // 2) NF4 single + double quant across F32, F16, BF16
    let nf_nibbles: Vec<u8> = (0..(out_f * in_f))
        .map(|i| ((i * 7 + 2) % 16) as u8)
        .collect();
    let nf_packed = pack_nibbles_flat(&nf_nibbles);
    let block_size = 6usize; // 18 / 6 = 3 blocks
    let dq_block_size = 2usize; // ceil(3 / 2) = 2 superblocks
    let abs_f32 = vec![0.5, 1.25, 0.75];
    let abs_u8 = vec![120u8, 240, 180];
    let dq_s2 = vec![0.005, 0.004];

    let nfw_s = Shape::new(&[nf_packed.len()]);
    let nfw_st = Strides::contiguous(&nfw_s);
    let nfa_s = Shape::new(&[3]);
    let nfa_st = Strides::contiguous(&nfa_s);
    let nfd_s = Shape::new(&[2]);
    let nfd_st = Strides::contiguous(&nfd_s);

    let nfw_c = make_u8_buf(Device::Cpu, &nf_packed);
    let nfa_f_c = make_float_buf(Device::Cpu, &abs_f32, DType::F32);
    let nfa_u_c = make_u8_buf(Device::Cpu, &abs_u8);
    let nfd_c = make_float_buf(Device::Cpu, &dq_s2, DType::F32);

    let nfw_g = make_u8_buf(Device::Igpu, &nf_packed);
    let nfa_f_g = make_float_buf(Device::Igpu, &abs_f32, DType::F32);
    let nfa_u_g = make_u8_buf(Device::Igpu, &abs_u8);
    let nfd_g = make_float_buf(Device::Igpu, &dq_s2, DType::F32);

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let tol = match dtype {
            DType::F32 => 1e-5,
            DType::F16 => 1e-2,
            DType::BF16 => 4e-2,
            _ => 1e-4,
        };
        let x_cpu = make_float_buf(Device::Cpu, &x_vals, dtype);
        let b_cpu = make_float_buf(Device::Cpu, &bias_vals, dtype);
        let go_cpu = make_float_buf(Device::Cpu, &go_vals, dtype);
        let x_gpu = make_float_buf(Device::Igpu, &x_vals, dtype);
        let b_gpu = make_float_buf(Device::Igpu, &bias_vals, dtype);
        let go_gpu = make_float_buf(Device::Igpu, &go_vals, dtype);

        let vx_c = TensorView {
            buf: &x_cpu,
            shape: &x_s,
            strides: &x_st,
            offset: 0,
            dtype,
        };
        let vb_c = TensorView {
            buf: &b_cpu,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype,
        };
        let vgo_c = TensorView {
            buf: &go_cpu,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype,
        };
        let vx_g = TensorView {
            buf: &x_gpu,
            shape: &x_s,
            strides: &x_st,
            offset: 0,
            dtype,
        };
        let vb_g = TensorView {
            buf: &b_gpu,
            shape: &b_s,
            strides: &b_st,
            offset: 0,
            dtype,
        };
        let vgo_g = TensorView {
            buf: &go_gpu,
            shape: &go_s,
            strides: &go_st,
            offset: 0,
            dtype,
        };

        let vnfw_c = TensorView {
            buf: &nfw_c,
            shape: &nfw_s,
            strides: &nfw_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vnfw_g = TensorView {
            buf: &nfw_g,
            shape: &nfw_s,
            strides: &nfw_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vnfd_c = TensorView {
            buf: &nfd_c,
            shape: &nfd_s,
            strides: &nfd_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vnfd_g = TensorView {
            buf: &nfd_g,
            shape: &nfd_s,
            strides: &nfd_st,
            offset: 0,
            dtype: DType::F32,
        };

        for dq in [false, true] {
            let (va_c, vd_c, va_g, vd_g) = if dq {
                (
                    TensorView {
                        buf: &nfa_u_c,
                        shape: &nfa_s,
                        strides: &nfa_st,
                        offset: 0,
                        dtype: DType::U8,
                    },
                    Some(vnfd_c),
                    TensorView {
                        buf: &nfa_u_g,
                        shape: &nfa_s,
                        strides: &nfa_st,
                        offset: 0,
                        dtype: DType::U8,
                    },
                    Some(vnfd_g),
                )
            } else {
                (
                    TensorView {
                        buf: &nfa_f_c,
                        shape: &nfa_s,
                        strides: &nfa_st,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    None,
                    TensorView {
                        buf: &nfa_f_g,
                        shape: &nfa_s,
                        strides: &nfa_st,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    None,
                )
            };

            let (_, dc) = run_nf4_dequant(
                vnfw_c,
                va_c,
                vd_c,
                out_f,
                in_f,
                block_size,
                dq_block_size,
                dtype,
            )
            .expect("cpu nf4 deq");
            let (_, dg) = run_nf4_dequant(
                vnfw_g,
                va_g,
                vd_g,
                out_f,
                in_f,
                block_size,
                dq_block_size,
                dtype,
            )
            .expect("gpu nf4 deq");
            assert_close(
                &decode_float_bytes(&dg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&dc.copy_to_host_bytes().expect("d2h"), dtype),
                tol,
                "igpu nf4_dequant",
            );

            let (_, yc) = run_nf4_linear(
                vx_c,
                vnfw_c,
                va_c,
                vd_c,
                Some(vb_c),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("cpu nf4 lin");
            let (_, yg) = run_nf4_linear(
                vx_g,
                vnfw_g,
                va_g,
                vd_g,
                Some(vb_g),
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("gpu nf4 lin");
            assert_close(
                &decode_float_bytes(&yg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&yc.copy_to_host_bytes().expect("d2h"), dtype),
                tol,
                "igpu nf4_linear",
            );

            let gxc = run_nf4_linear_backward_x(
                vgo_c,
                vnfw_c,
                va_c,
                vd_c,
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("cpu nf4 gx");
            let gxg = run_nf4_linear_backward_x(
                vgo_g,
                vnfw_g,
                va_g,
                vd_g,
                out_f,
                in_f,
                block_size,
                dq_block_size,
            )
            .expect("gpu nf4 gx");
            assert_close(
                &decode_float_bytes(&gxg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&gxc.copy_to_host_bytes().expect("d2h"), dtype),
                tol,
                "igpu nf4_bwd_x",
            );
        }
    }

    // 3) FakeQuantize per-tensor & per-channel (I32, I64, F32 zero_point) across F32, F16, BF16
    let fq_x = vec![
        -2.0, -1.5, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75, -0.5, 0.5, 2.5, -3.0,
    ];
    let fq_go: Vec<f64> = (1..=12).map(|v| v as f64 * 0.5).collect();
    let fq_s = Shape::new(&[2, 3, 2]);
    let fq_st = Strides::contiguous(&fq_s);
    let c3_s = Shape::new(&[3]);
    let c3_st = Strides::contiguous(&c3_s);
    let sc_vals = vec![0.5, 0.25, 1.0];
    let zp_i32_vals = vec![1i32, 0, -2];
    let zp_i64_vals = vec![1i64, 0, -2];
    let zp_f32_vals = vec![1.0f64, 0.0, -2.0];

    let sc_c = make_float_buf(Device::Cpu, &sc_vals, DType::F32);
    let sc_g = make_float_buf(Device::Igpu, &sc_vals, DType::F32);
    let zi32_c = make_i32_buf(Device::Cpu, &zp_i32_vals);
    let zi32_g = make_i32_buf(Device::Igpu, &zp_i32_vals);
    let zi64_c = make_i64_buf(Device::Cpu, &zp_i64_vals);
    let zi64_g = make_i64_buf(Device::Igpu, &zp_i64_vals);
    let zf32_c = make_float_buf(Device::Cpu, &zp_f32_vals, DType::F32);
    let zf32_g = make_float_buf(Device::Igpu, &zp_f32_vals, DType::F32);

    for dtype in [DType::F32, DType::F16, DType::BF16] {
        let xc = make_float_buf(Device::Cpu, &fq_x, dtype);
        let goc = make_float_buf(Device::Cpu, &fq_go, dtype);
        let xg = make_float_buf(Device::Igpu, &fq_x, dtype);
        let gog = make_float_buf(Device::Igpu, &fq_go, dtype);

        let vxc = TensorView {
            buf: &xc,
            shape: &fq_s,
            strides: &fq_st,
            offset: 0,
            dtype,
        };
        let vgoc = TensorView {
            buf: &goc,
            shape: &fq_s,
            strides: &fq_st,
            offset: 0,
            dtype,
        };
        let vxg = TensorView {
            buf: &xg,
            shape: &fq_s,
            strides: &fq_st,
            offset: 0,
            dtype,
        };
        let vgog = TensorView {
            buf: &gog,
            shape: &fq_s,
            strides: &fq_st,
            offset: 0,
            dtype,
        };

        let yc = run_fake_quantize_per_tensor(vxc, 0.5, 1, -2, 3).expect("cpu fq_pt");
        let yg = run_fake_quantize_per_tensor(vxg, 0.5, 1, -2, 3).expect("gpu fq_pt");
        assert_close(
            &decode_float_bytes(&yg.copy_to_host_bytes().expect("d2h"), dtype),
            &decode_float_bytes(&yc.copy_to_host_bytes().expect("d2h"), dtype),
            1e-5,
            "igpu fq_pt",
        );

        let gxc =
            run_fake_quantize_per_tensor_backward(vgoc, vxc, 0.5, 1, -2, 3).expect("cpu fq_pt_bwd");
        let gxg =
            run_fake_quantize_per_tensor_backward(vgog, vxg, 0.5, 1, -2, 3).expect("gpu fq_pt_bwd");
        assert_close(
            &decode_float_bytes(&gxg.copy_to_host_bytes().expect("d2h"), dtype),
            &decode_float_bytes(&gxc.copy_to_host_bytes().expect("d2h"), dtype),
            1e-5,
            "igpu fq_pt_bwd",
        );

        let vsc_c = TensorView {
            buf: &sc_c,
            shape: &c3_s,
            strides: &c3_st,
            offset: 0,
            dtype: DType::F32,
        };
        let vsc_g = TensorView {
            buf: &sc_g,
            shape: &c3_s,
            strides: &c3_st,
            offset: 0,
            dtype: DType::F32,
        };

        for (zc_buf, zg_buf, zdt) in [
            (&zi32_c, &zi32_g, DType::I32),
            (&zi64_c, &zi64_g, DType::I64),
            (&zf32_c, &zf32_g, DType::F32),
        ] {
            let vzc = TensorView {
                buf: zc_buf,
                shape: &c3_s,
                strides: &c3_st,
                offset: 0,
                dtype: zdt,
            };
            let vzg = TensorView {
                buf: zg_buf,
                shape: &c3_s,
                strides: &c3_st,
                offset: 0,
                dtype: zdt,
            };

            let pcyc = run_fake_quantize_per_channel(vxc, vsc_c, vzc, 1, -3, 3).expect("cpu fq_pc");
            let pcyg = run_fake_quantize_per_channel(vxg, vsc_g, vzg, 1, -3, 3).expect("gpu fq_pc");
            assert_close(
                &decode_float_bytes(&pcyg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&pcyc.copy_to_host_bytes().expect("d2h"), dtype),
                1e-5,
                "igpu fq_pc",
            );

            let pcgxc = run_fake_quantize_per_channel_backward(vgoc, vxc, vsc_c, vzc, 1, -3, 3)
                .expect("cpu fq_pc_bwd");
            let pcgxg = run_fake_quantize_per_channel_backward(vgog, vxg, vsc_g, vzg, 1, -3, 3)
                .expect("gpu fq_pc_bwd");
            assert_close(
                &decode_float_bytes(&pcgxg.copy_to_host_bytes().expect("d2h"), dtype),
                &decode_float_bytes(&pcgxc.copy_to_host_bytes().expect("d2h"), dtype),
                1e-5,
                "igpu fq_pc_bwd",
            );
        }
    }

    // 4) Per-channel invalid scale atomic err_flag on iGPU (0 fallback!) + 0-numel handling
    let bad_sc_g = make_float_buf(Device::Igpu, &[0.5, 0.0, 1.0], DType::F32);
    let xg_f32 = make_float_buf(Device::Igpu, &fq_x, DType::F32);
    let vxg_f32 = TensorView {
        buf: &xg_f32,
        shape: &fq_s,
        strides: &fq_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vbad_sc_g = TensorView {
        buf: &bad_sc_g,
        shape: &c3_s,
        strides: &c3_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vzi32_g = TensorView {
        buf: &zi32_g,
        shape: &c3_s,
        strides: &c3_st,
        offset: 0,
        dtype: DType::I32,
    };
    assert!(matches!(
        run_fake_quantize_per_channel(vxg_f32, vbad_sc_g, vzi32_g, 1, -3, 3),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        run_fake_quantize_per_channel_backward(vxg_f32, vxg_f32, vbad_sc_g, vzi32_g, 1, -3, 3),
        Err(FireError::InvalidArgument(_))
    ));

    // 0-numel tensors on iGPU (must NOT launch 0-size NDRange)
    let empty_s = Shape::new(&[0, 3, 2]);
    let empty_st = Strides::contiguous(&empty_s);
    let empty_g = StorageBuffer::alloc_zeroed(Device::Igpu, 0).expect("empty igpu");
    let vempty_g = TensorView {
        buf: &empty_g,
        shape: &empty_s,
        strides: &empty_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vsc_g = TensorView {
        buf: &sc_g,
        shape: &c3_s,
        strides: &c3_st,
        offset: 0,
        dtype: DType::F32,
    };
    let e1 = run_fake_quantize_per_tensor(vempty_g, 0.5, 0, -8, 7).expect("empty fq_pt");
    assert_eq!(e1.byte_len(), 0);
    let e2 =
        run_fake_quantize_per_channel(vempty_g, vsc_g, vzi32_g, 1, -8, 7).expect("empty fq_pc");
    assert_eq!(e2.byte_len(), 0);
    assert!(matches!(
        run_fake_quantize_per_channel(vempty_g, vbad_sc_g, vzi32_g, 1, -8, 7),
        Err(FireError::InvalidArgument(_))
    ));

    let empty_lin_s = Shape::new(&[0, in_f]);
    let empty_lin_st = Strides::contiguous(&empty_lin_s);
    let vempty_lin = TensorView {
        buf: &empty_g,
        shape: &empty_lin_s,
        strides: &empty_lin_st,
        offset: 0,
        dtype: DType::F32,
    };
    let vw_g = TensorView {
        buf: &w_gpu,
        shape: &w_s,
        strides: &w_st,
        offset: 0,
        dtype: DType::U8,
    };
    let vs_g = TensorView {
        buf: &s_gpu,
        shape: &sg_s,
        strides: &sg_st,
        offset: 0,
        dtype: DType::F32,
    };
    let (es, eb) = run_int4_linear(vempty_lin, vw_g, vs_g, None, None, out_f, in_f, group_size)
        .expect("empty int4_linear");
    assert_eq!(es.dims(), &[0, out_f]);
    assert_eq!(eb.byte_len(), 0);

    let fb_after = crate::execution_stats().cpu_fallback_ops;
    let igpu_after = crate::execution_stats().igpu_ops;
    assert_eq!(
        fb_after - fb_before,
        0,
        "all iGPU INT4/NF4/FakeQuantize F32/F16/BF16 ops must have ZERO CPU fallbacks"
    );
    assert!(igpu_after > igpu_before + 30);
}

#[test]
fn strided_views_scalar_and_nan_inf_edge_cases() {
    let devices: Vec<Device> = if crate::igpu_is_available() {
        vec![Device::Cpu, Device::Igpu]
    } else {
        vec![Device::Cpu]
    };

    // 0-D scalar fake_quantize_per_tensor + NaN/Inf behavior
    let s0 = Shape::new(&[]);
    let st0 = Strides::contiguous(&s0);
    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);

    for dev in &devices {
        let x0 = make_float_buf(*dev, &[0.75], DType::F32);
        let go0 = make_float_buf(*dev, &[3.0], DType::F32);
        let vx0 = TensorView {
            buf: &x0,
            shape: &s0,
            strides: &st0,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo0 = TensorView {
            buf: &go0,
            shape: &s0,
            strides: &st0,
            offset: 0,
            dtype: DType::F32,
        };
        let y0 = run_fake_quantize_per_tensor(vx0, 0.5, 0, -4, 4)
            .expect("scalar fq")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(y0, vec![1.0]); // 0.75/0.5 = 1.5 -> ties_even = 2 -> 2*0.5 = 1.0
        let gx0 = run_fake_quantize_per_tensor_backward(vgo0, vx0, 0.5, 0, -4, 4)
            .expect("scalar fq bwd")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(gx0, vec![3.0]);

        // NaN, +Inf, -Inf, normal
        let special = make_float_buf(
            *dev,
            &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.5],
            DType::F32,
        );
        let go4 = make_float_buf(*dev, &[1.0, 2.0, 3.0, 4.0], DType::F32);
        let vsp = TensorView {
            buf: &special,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::F32,
        };
        let vgo4 = TensorView {
            buf: &go4,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::F32,
        };
        let y_sp = run_fake_quantize_per_tensor(vsp, 0.5, 1, -2, 3)
            .expect("special fq")
            .copy_to_host_f32()
            .expect("d2h");
        assert!(
            y_sp[0].is_nan(),
            "NaN must propagate in fake_quant on {dev}"
        );
        assert_eq!(y_sp[1], 1.0); // (3 - 1) * 0.5
        assert_eq!(y_sp[2], -1.5); // (-2 - 1) * 0.5
        assert_eq!(y_sp[3], 0.5);
        let gx_sp = run_fake_quantize_per_tensor_backward(vgo4, vsp, 0.5, 1, -2, 3)
            .expect("special fq bwd")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(gx_sp, vec![0.0, 0.0, 0.0, 4.0]);

        // Non-contiguous transposed + offset x view into INT4 linear
        // Underlying buffer has 2 prefix padding elements + [4, 2] column-major layout representing [2, 4]
        // Logical x [2, 4]: [[1, 2, 3, 4], [5, 6, 7, 8]]
        // Stored transposed as [4, 2]: [1, 5, 2, 6, 3, 7, 4, 8] at offset 2
        let raw_x = make_float_buf(
            *dev,
            &[99.0, 99.0, 1.0, 5.0, 2.0, 6.0, 3.0, 7.0, 4.0, 8.0],
            DType::F32,
        );
        let x_shape = Shape::new(&[2, 4]);
        let x_strides = Strides::new(&[1, 2]);
        let vx_strided = TensorView {
            buf: &raw_x,
            shape: &x_shape,
            strides: &x_strides,
            offset: 2,
            dtype: DType::F32,
        };
        // Weight [2, 4] symmetric INT4: row 0 = [9, 9, 9, 9] -> w_hat = [1, 1, 1, 1];
        // row 1 = [7, 9, 7, 9] -> w_hat = [-1, 1, -1, 1], scale = 1.0
        let packed = pack_nibbles_2d(2, 4, &[9, 9, 9, 9, 7, 9, 7, 9]);
        let w_buf = make_u8_buf(*dev, &packed);
        let s_buf = make_float_buf(*dev, &[1.0, 1.0], DType::F32);
        let w_shape = Shape::new(&[2, 2]);
        let w_st = Strides::contiguous(&w_shape);
        let s_shape = Shape::new(&[2, 1]);
        let s_st = Strides::contiguous(&s_shape);
        let vw = TensorView {
            buf: &w_buf,
            shape: &w_shape,
            strides: &w_st,
            offset: 0,
            dtype: DType::U8,
        };
        let vs = TensorView {
            buf: &s_buf,
            shape: &s_shape,
            strides: &s_st,
            offset: 0,
            dtype: DType::F32,
        };
        let (ys, yb) =
            run_int4_linear(vx_strided, vw, vs, None, None, 2, 4, 4).expect("strided int4");
        assert_eq!(ys.dims(), &[2, 2]);
        // row 0: [1+2+3+4=10, -1+2-3+4=2], row 1: [5+6+7+8=26, -5+6-7+8=2]
        assert_eq!(
            yb.copy_to_host_f32().expect("d2h"),
            vec![10.0, 2.0, 26.0, 2.0]
        );
    }
}
