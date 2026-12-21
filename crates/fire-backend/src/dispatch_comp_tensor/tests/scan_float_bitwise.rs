use fire_types::{DType, Device, FireResult, Shape, Strides};

use super::super::*;
use super::{
    assert_close, make_bf16, make_bool, make_f16, make_f32, make_f64, make_i32, make_i64, make_i8,
    make_u8, read_bf16, read_f16, test_devices, view,
};
use crate::{execution_stats, meta, StorageBuffer};

#[test]
fn test_cummax_cummin_ties_nan_and_backward() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // Ties + NaN latching rule: [3, 5, 5, 2, NaN, 9, NaN]
        let s = Shape::new(&[7]);
        let st = Strides::contiguous(&s);
        let xb = make_f32(dev, &[3.0, 5.0, 5.0, 2.0, f32::NAN, 9.0, f32::NAN])?;
        let (vmax, imax) = run_cummax_or_cummin(view(&xb, &s, &st, DType::F32), 0, true)?;
        assert_close(
            &vmax.copy_to_host_f32()?,
            &[3.0, 5.0, 5.0, 5.0, f32::NAN, f32::NAN, f32::NAN],
            1e-6,
            "cummax vals",
        );
        assert_eq!(imax.copy_to_host_i64()?, vec![0, 1, 2, 2, 4, 4, 4]);

        // cummin ties + NaN latching: [3, 1, 1, 2, NaN, -9, NaN]
        let xb2 = make_f32(dev, &[3.0, 1.0, 1.0, 2.0, f32::NAN, -9.0, f32::NAN])?;
        let (vmin, imin) = run_cummax_or_cummin(view(&xb2, &s, &st, DType::F32), 0, false)?;
        assert_close(
            &vmin.copy_to_host_f32()?,
            &[3.0, 1.0, 1.0, 1.0, f32::NAN, f32::NAN, f32::NAN],
            1e-6,
            "cummin vals",
        );
        assert_eq!(imin.copy_to_host_i64()?, vec![0, 1, 2, 2, 4, 4, 4]);

        // Backward scatter-add along dim=1 on 2D [2, 4]
        let s2 = Shape::new(&[2, 4]);
        let st2 = Strides::contiguous(&s2);
        let x2 = make_f32(dev, &[1.0, 4.0, 4.0, 2.0, 5.0, 3.0, 6.0, 1.0])?;
        let (_, idx2) = run_cummax_or_cummin(view(&x2, &s2, &st2, DType::F32), 1, true)?;
        // Row 0 indices: [0, 1, 2, 2]; Row 1 indices: [0, 0, 2, 2]
        assert_eq!(idx2.copy_to_host_i64()?, vec![0, 1, 2, 2, 0, 0, 2, 2]);
        let g2 = make_f32(dev, &[1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0])?;
        let gi2 = run_cumextremum_backward(
            view(&g2, &s2, &st2, DType::F32),
            view(&idx2, &s2, &st2, DType::I64),
            1,
        )?;
        assert_close(
            &gi2.copy_to_host_f32()?,
            &[1.0, 2.0, 7.0, 0.0, 30.0, 0.0, 70.0, 0.0],
            1e-6,
            "cummax backward",
        );

        // Integer cummax on I32
        let xi = make_i32(dev, &[2, 2, 1, 5])?;
        let si = Shape::new(&[4]);
        let sti = Strides::contiguous(&si);
        let (vi, ii) = run_cummax_or_cummin(view(&xi, &si, &sti, DType::I32), 0, true)?;
        assert_eq!(vi.copy_to_host_i32()?, vec![2, 2, 2, 5]);
        assert_eq!(ii.copy_to_host_i64()?, vec![0, 1, 1, 3]);

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "cummax/cummin on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_logcumsumexp_forward_and_backward_stability() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // Extreme +1000 and -1000 values (must NOT overflow or produce NaN)
        let s = Shape::new(&[2, 3]);
        let st = Strides::contiguous(&s);
        let x_data = vec![1000.0f32, 1000.0, 1000.0, -1000.0, -1000.0, -1000.0];
        let xb = make_f32(dev, &x_data)?;
        let out = run_logcumsumexp(view(&xb, &s, &st, DType::F32), 1)?;
        let out_h = out.copy_to_host_f32()?;
        let ln2 = 2.0f32.ln();
        let ln3 = 3.0f32.ln();
        assert_close(
            &out_h,
            &[
                1000.0,
                1000.0 + ln2,
                1000.0 + ln3,
                -1000.0,
                -1000.0 + ln2,
                -1000.0 + ln3,
            ],
            1e-4,
            "logcumsumexp extreme",
        );

        // Backward on extreme values with positive & negative grad_out
        let g_data = vec![1.0f32, -2.0, 3.0, 1.0, -2.0, 3.0];
        let gb = make_f32(dev, &g_data)?;
        let gi = run_logcumsumexp_backward(
            view(&gb, &s, &st, DType::F32),
            view(&xb, &s, &st, DType::F32),
            view(&out, &s, &st, DType::F32),
            1,
        )?;
        // Analytical:
        // gi[0] = g0*1 + g1*(1/2) + g2*(1/3) = 1 - 1 + 1 = 1.0
        // gi[1] = g1*(1/2) + g2*(1/3) = -1 + 1 = 0.0
        // gi[2] = g2*(1/3) = 1.0
        assert_close(
            &gi.copy_to_host_f32()?,
            &[1.0, 0.0, 1.0, 1.0, 0.0, 1.0],
            1e-4,
            "logcumsumexp bwd extreme",
        );

        // Finite-difference check on arbitrary values
        let xf = vec![0.3f32, -1.2, 2.1, 0.7];
        let gf = vec![0.5f32, -0.8, 1.4, -0.3];
        let sf = Shape::new(&[4]);
        let stf = Strides::contiguous(&sf);
        let bxf = make_f32(dev, &xf)?;
        let bgf = make_f32(dev, &gf)?;
        let of = run_logcumsumexp(view(&bxf, &sf, &stf, DType::F32), 0)?;
        let gif = run_logcumsumexp_backward(
            view(&bgf, &sf, &stf, DType::F32),
            view(&bxf, &sf, &stf, DType::F32),
            view(&of, &sf, &stf, DType::F32),
            0,
        )?
        .copy_to_host_f32()?;
        let eps = 1e-3f32;
        for idx in 0..4 {
            let mut xp = xf.clone();
            let mut xm = xf.clone();
            xp[idx] += eps;
            xm[idx] -= eps;
            let bp = make_f32(Device::Cpu, &xp)?;
            let bm = make_f32(Device::Cpu, &xm)?;
            let op = run_logcumsumexp(view(&bp, &sf, &stf, DType::F32), 0)?.copy_to_host_f32()?;
            let om = run_logcumsumexp(view(&bm, &sf, &stf, DType::F32), 0)?.copy_to_host_f32()?;
            let lp: f32 = op.iter().zip(gf.iter()).map(|(y, g)| y * g).sum();
            let lm: f32 = om.iter().zip(gf.iter()).map(|(y, g)| y * g).sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (gif[idx] - num).abs() < 2e-3,
                "logcumsumexp bwd [{idx}]: got {}, num={num}",
                gif[idx]
            );
        }

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "logcumsumexp on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_comp_float_binary_frexp_ldexp() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        let s = Shape::new(&[4]);
        let st = Strides::contiguous(&s);

        // Hypot (including inf + NaN -> inf per IEEE-754)
        let a = make_f32(dev, &[3.0, 5.0, f32::INFINITY, 1.0])?;
        let b = make_f32(dev, &[4.0, 12.0, f32::NAN, f32::NAN])?;
        let (_, hyp) = run_comp_float_binary(
            CompFloatBinaryOp::Hypot,
            view(&a, &s, &st, DType::F32),
            view(&b, &s, &st, DType::F32),
        )?;
        assert_close(
            &hyp.copy_to_host_f32()?,
            &[5.0, 13.0, f32::INFINITY, f32::NAN],
            1e-5,
            "hypot",
        );

        // Copysign preserving IEEE -0.0 sign bit
        let ca = make_f32(dev, &[1.0, -2.0, 0.0, 3.0])?;
        let cb = make_f32(dev, &[-0.0, 0.0, -1.0, -5.0])?;
        let (_, cs) = run_comp_float_binary(
            CompFloatBinaryOp::Copysign,
            view(&ca, &s, &st, DType::F32),
            view(&cb, &s, &st, DType::F32),
        )?;
        let cs_h = cs.copy_to_host_f32()?;
        assert_eq!(cs_h[0], -1.0);
        assert_eq!(cs_h[1], 2.0);
        assert_eq!(
            cs_h[2].to_bits(),
            (-0.0f32).to_bits(),
            "copysign must preserve -0.0"
        );
        assert_eq!(cs_h[3], -3.0);

        // Nextafter exact ULP in F32 and F16
        let na = make_f32(dev, &[1.0, 1.0, 0.0, 0.0])?;
        let nb = make_f32(dev, &[2.0, 0.0, 1.0, -0.0])?;
        let (_, nx) = run_comp_float_binary(
            CompFloatBinaryOp::Nextafter,
            view(&na, &s, &st, DType::F32),
            view(&nb, &s, &st, DType::F32),
        )?;
        let nx_h = nx.copy_to_host_f32()?;
        assert_eq!(nx_h[0].to_bits(), 1.0f32.to_bits() + 1);
        assert_eq!(nx_h[1].to_bits(), 1.0f32.to_bits() - 1);
        assert_eq!(nx_h[2].to_bits(), 1u32);
        assert_eq!(nx_h[3].to_bits(), (-0.0f32).to_bits());

        // Nextafter exact ULP in F16
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let f16_a = make_f16(dev, &[1.0, 1.0])?;
        let f16_b = make_f16(dev, &[2.0, 0.0])?;
        let (_, f16_nx) = run_comp_float_binary(
            CompFloatBinaryOp::Nextafter,
            view(&f16_a, &s2, &st2, DType::F16),
            view(&f16_b, &s2, &st2, DType::F16),
        )?;
        let f16_vals = read_f16(&f16_nx)?;
        assert_eq!(f16_vals[0], 1.0 + 1.0 / 1024.0);
        assert_eq!(f16_vals[1], 1.0 - 1.0 / 2048.0);

        // Heaviside with broadcast [2, 1] x [1, 3]
        let ha_s = Shape::new(&[2, 1]);
        let ha_st = Strides::contiguous(&ha_s);
        let hb_s = Shape::new(&[1, 3]);
        let hb_st = Strides::contiguous(&hb_s);
        let ha = make_f32(dev, &[-1.0, 0.0])?;
        let hb = make_f32(dev, &[0.5, f32::NAN, 2.0])?;
        let (hs, hv) = run_comp_float_binary(
            CompFloatBinaryOp::Heaviside,
            view(&ha, &ha_s, &ha_st, DType::F32),
            view(&hb, &hb_s, &hb_st, DType::F32),
        )?;
        assert_eq!(hs.dims(), &[2, 3]);
        assert_close(
            &hv.copy_to_host_f32()?,
            &[0.0, 0.0, 0.0, 0.5, f32::NAN, 2.0],
            1e-6,
            "heaviside",
        );

        // frexp & ldexp exact round-trip + edge cases (0.0, -0.0, -0.75, 6.0, subnormal, inf)
        let fs = Shape::new(&[6]);
        let fst = Strides::contiguous(&fs);
        let sub = f32::from_bits(1);
        let fx = make_f32(dev, &[0.0, -0.0, -0.75, 6.0, sub, f32::INFINITY])?;
        let (mant, exp) = run_frexp(view(&fx, &fs, &fst, DType::F32))?;
        let m_h = mant.copy_to_host_f32()?;
        let e_h = exp.copy_to_host_i32()?;
        assert_eq!(m_h[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(e_h[0], 0);
        assert_eq!(m_h[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(e_h[1], 0);
        assert_eq!(m_h[2], -0.75);
        assert_eq!(e_h[2], 0);
        assert_eq!(m_h[3], 0.75);
        assert_eq!(e_h[3], 3);
        assert_eq!(m_h[4], 0.5);
        assert_eq!(e_h[4], -148);
        assert_eq!(m_h[5], f32::INFINITY);
        assert_eq!(e_h[5], 0);

        let (ls, recon) = run_ldexp(
            view(&mant, &fs, &fst, DType::F32),
            view(&exp, &fs, &fst, DType::I32),
        )?;
        assert_eq!(ls.dims(), &[6]);
        let r_h = recon.copy_to_host_f32()?;
        assert_eq!(r_h[0].to_bits(), 0.0f32.to_bits());
        assert_eq!(r_h[1].to_bits(), (-0.0f32).to_bits());
        assert_eq!(r_h[2], -0.75);
        assert_eq!(r_h[3], 6.0);
        assert_eq!(r_h[4].to_bits(), sub.to_bits());
        assert_eq!(r_h[5], f32::INFINITY);

        // ldexp with I64 huge exponent clamping (must not wrap)
        let huge_e = make_i64(dev, &[10_000_000_000, -10_000_000_000])?;
        let lx = make_f32(dev, &[1.0, -1.0])?;
        let (_, l_out) = run_ldexp(
            view(&lx, &s2, &st2, DType::F32),
            view(&huge_e, &s2, &st2, DType::I64),
        )?;
        let lh = l_out.copy_to_host_f32()?;
        assert_eq!(lh[0], f32::INFINITY);
        assert_eq!(lh[1].to_bits(), (-0.0f32).to_bits());

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "comp_float_binary/frexp/ldexp on iGPU must have zero CPU fallback"
            );
        }
    }

    // F64 exact nextafter on CPU
    let s = Shape::new(&[2]);
    let st = Strides::contiguous(&s);
    let a64 = make_f64(Device::Cpu, &[1.0, 0.0])?;
    let b64 = make_f64(Device::Cpu, &[2.0, -1.0])?;
    let (_, nx64) = run_comp_float_binary(
        CompFloatBinaryOp::Nextafter,
        view(&a64, &s, &st, DType::F64),
        view(&b64, &s, &st, DType::F64),
    )?;
    let out64 = nx64.copy_to_host_f64()?;
    assert_eq!(out64[0].to_bits(), 1.0f64.to_bits() + 1);
    assert_eq!(out64[1].to_bits(), 0x8000_0000_0000_0001u64);
    Ok(())
}

#[test]
fn test_comp_int_binary_and_bitwise_not_all_dtypes() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // Gcd & Lcm on I32 including negatives, zeros, and overflow-safe large common factor
        let s = Shape::new(&[4]);
        let st = Strides::contiguous(&s);
        let a = make_i32(dev, &[0, -12, 1_000_000_000, 18])?;
        let b = make_i32(dev, &[0, 18, 1_000_000_000, 0])?;
        let (_, g) = run_comp_int_binary(
            CompIntBinaryOp::Gcd,
            view(&a, &s, &st, DType::I32),
            view(&b, &s, &st, DType::I32),
        )?;
        assert_eq!(g.copy_to_host_i32()?, vec![0, 6, 1_000_000_000, 18]);

        let (_, l) = run_comp_int_binary(
            CompIntBinaryOp::Lcm,
            view(&a, &s, &st, DType::I32),
            view(&b, &s, &st, DType::I32),
        )?;
        assert_eq!(l.copy_to_host_i32()?, vec![0, 36, 1_000_000_000, 0]);

        // Arithmetic right shift on I8 vs logical right shift on U8
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let i8_a = make_i8(dev, &[-8, -1, 16])?;
        let i8_b = make_i8(dev, &[1, 3, 2])?;
        let (_, i8_rs) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&i8_a, &s3, &st3, DType::I8),
            view(&i8_b, &s3, &st3, DType::I8),
        )?;
        assert_eq!(i8_rs.copy_to_host_i8()?, vec![-4, -1, 4]);

        let u8_a = make_u8(dev, &[0x80, 0xFF, 0x0F])?;
        let u8_b = make_u8(dev, &[1, 4, 2])?;
        let (_, u8_rs) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&u8_a, &s3, &st3, DType::U8),
            view(&u8_b, &s3, &st3, DType::U8),
        )?;
        assert_eq!(u8_rs.copy_to_host_bytes()?, vec![0x40, 0x0F, 0x03]);

        // Left shift with broadcast [2, 1] x [1, 3] on I64
        let ls_a = Shape::new(&[2, 1]);
        let ls_ast = Strides::contiguous(&ls_a);
        let ls_b = Shape::new(&[1, 3]);
        let ls_bst = Strides::contiguous(&ls_b);
        let la = make_i64(dev, &[1, -1])?;
        let lb = make_i64(dev, &[0, 3, 64])?;
        let (lsh_s, lsh) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseLeftShift,
            view(&la, &ls_a, &ls_ast, DType::I64),
            view(&lb, &ls_b, &ls_bst, DType::I64),
        )?;
        assert_eq!(lsh_s.dims(), &[2, 3]);
        assert_eq!(lsh.copy_to_host_i64()?, vec![1, 8, 0, -1, -8, 0]);

        // Bitwise And/Or/Xor/Not on Bool + Not on I32
        let bs = Shape::new(&[4]);
        let bst = Strides::contiguous(&bs);
        let ba = make_bool(dev, &[false, false, true, true])?;
        let bb = make_bool(dev, &[false, true, false, true])?;
        let (_, band) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseAnd,
            view(&ba, &bs, &bst, DType::Bool),
            view(&bb, &bs, &bst, DType::Bool),
        )?;
        assert_eq!(band.copy_to_host_bool()?, vec![false, false, false, true]);
        let (_, bor) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseOr,
            view(&ba, &bs, &bst, DType::Bool),
            view(&bb, &bs, &bst, DType::Bool),
        )?;
        assert_eq!(bor.copy_to_host_bool()?, vec![false, true, true, true]);
        let (_, bxor) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseXor,
            view(&ba, &bs, &bst, DType::Bool),
            view(&bb, &bs, &bst, DType::Bool),
        )?;
        assert_eq!(bxor.copy_to_host_bool()?, vec![false, true, true, false]);

        let bnot = run_bitwise_not(view(&ba, &bs, &bst, DType::Bool))?;
        assert_eq!(bnot.copy_to_host_bytes()?, vec![1, 1, 0, 0]);
        let inot = run_bitwise_not(view(&a, &s, &st, DType::I32))?;
        assert_eq!(
            inot.copy_to_host_i32()?,
            vec![!0i32, !(-12i32), !1_000_000_000i32, !18i32]
        );

        // Reject Gcd/Shift on Bool
        assert!(run_comp_int_binary(
            CompIntBinaryOp::Gcd,
            view(&ba, &bs, &bst, DType::Bool),
            view(&bb, &bs, &bst, DType::Bool),
        )
        .is_err());
        assert!(run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&ba, &bs, &bst, DType::Bool),
            view(&bb, &bs, &bst, DType::Bool),
        )
        .is_err());

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "comp_int_binary/bitwise_not on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_meta_device_shape_and_byte_tracking() -> FireResult<()> {
    let s1 = Shape::new(&[2, 3, 4]);
    let st1 = Strides::contiguous(&s1);
    let s2 = Shape::new(&[1, 5, 4]);
    let st2 = Strides::contiguous(&s2);
    let m1 = meta::empty_output(&s1, DType::F32);
    let m2 = meta::empty_output(&s2, DType::F32);
    let (cs, cb) = run_cdist(
        view(&m1, &s1, &st1, DType::F32),
        view(&m2, &s2, &st2, DType::F32),
        2.0,
    )?;
    assert_eq!(cs.dims(), &[2, 3, 5]);
    assert_eq!(cb.device(), Device::Meta);
    assert_eq!(cb.byte_len(), 2 * 3 * 5 * 4);

    let (hm, he) = run_histogram(
        view(&m1, &s1, &st1, DType::F32),
        None,
        10,
        Some((0.0, 1.0)),
        None,
        false,
    )?;
    assert_eq!(hm.byte_len(), 10 * 4);
    assert_eq!(he.byte_len(), 11 * 4);

    let (cm_v, cm_i) = run_cummax_or_cummin(view(&m1, &s1, &st1, DType::F32), 1, true)?;
    assert_eq!(cm_v.byte_len(), s1.numel() * 4);
    assert_eq!(cm_i.byte_len(), s1.numel() * 8);

    let (fm, fe) = run_frexp(view(&m1, &s1, &st1, DType::F32))?;
    assert_eq!(fm.byte_len(), s1.numel() * 4);
    assert_eq!(fe.byte_len(), s1.numel() * 4);

    let mi = meta::empty_output(&s1, DType::I32);
    let bn = run_bitwise_not(view(&mi, &s1, &st1, DType::I32))?;
    assert_eq!(bn.byte_len(), s1.numel() * 4);
    Ok(())
}

#[test]
fn test_extended_edge_cases_strided_dtypes_rank9_and_infs() -> FireResult<()> {
    for dev in test_devices() {
        let stats_before = execution_stats();

        // 1. histc exact bin boundary (bins=49, [0, 49], v=1.0 -> bin 1) + I32 histc
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);
        let b49 = make_f32(dev, &[1.0])?;
        let h49 =
            run_histc(view(&b49, &s1, &st1, DType::F32), 49, 0.0, 49.0)?.copy_to_host_f32()?;
        assert_eq!(h49[0], 0.0);
        assert_eq!(h49[1], 1.0);

        let si = Shape::new(&[5]);
        let sti = Strides::contiguous(&si);
        let xi = make_i32(dev, &[0, 1, 2, 3, 3])?;
        let hi = run_histc(view(&xi, &si, &sti, DType::I32), 3, 0.0, 3.0)?;
        assert_eq!(hi.copy_to_host_i32()?, vec![1, 1, 3]);

        // 2. Strided transposed 2D cummax + backward with I32 indices + OOB rejection
        // Logical [2, 3] stored transposed from [3, 2] -> strides [1, 2]
        let ts = Shape::new(&[2, 3]);
        let tst = Strides::new(&[1, 2]);
        // Underlying [3, 2]: [[10, 1], [5, 4], [10, 4]] -> logical rows: [10, 5, 10] and [1, 4, 4]
        let tb = make_f32(dev, &[10.0, 1.0, 5.0, 4.0, 10.0, 4.0])?;
        let (tv, ti) = run_cummax_or_cummin(view(&tb, &ts, &tst, DType::F32), 1, true)?;
        assert_close(
            &tv.copy_to_host_f32()?,
            &[10.0, 10.0, 10.0, 1.0, 4.0, 4.0],
            1e-6,
            "strided cummax",
        );
        assert_eq!(ti.copy_to_host_i64()?, vec![0, 0, 2, 0, 1, 2]);

        // OOB index error on cumextremum_backward (both CPU and iGPU)
        let cs = Shape::new(&[3]);
        let cst = Strides::contiguous(&cs);
        let g_ok = make_f32(dev, &[1.0, 1.0, 1.0])?;
        let bad_idx = make_i32(dev, &[0, 3, 1])?;
        assert!(run_cumextremum_backward(
            view(&g_ok, &cs, &cst, DType::F32),
            view(&bad_idx, &cs, &cst, DType::I32),
            0
        )
        .is_err());

        // 3. logcumsumexp with -inf, +inf, NaN + backward with -inf
        let s5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&s5);
        let inf_x = make_f32(
            dev,
            &[
                f32::NEG_INFINITY,
                1.0,
                f32::NEG_INFINITY,
                f32::INFINITY,
                f32::NAN,
            ],
        )?;
        let inf_o = run_logcumsumexp(view(&inf_x, &s5, &st5, DType::F32), 0)?;
        assert_close(
            &inf_o.copy_to_host_f32()?,
            &[f32::NEG_INFINITY, 1.0, 1.0, f32::INFINITY, f32::NAN],
            1e-5,
            "logcumsumexp inf/nan",
        );

        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let bx = make_f32(dev, &[f32::NEG_INFINITY, 1.0, f32::NEG_INFINITY])?;
        let bo = run_logcumsumexp(view(&bx, &s3, &st3, DType::F32), 0)?;
        let bg = make_f32(dev, &[0.0, 1.0, 1.0])?;
        let bgi = run_logcumsumexp_backward(
            view(&bg, &s3, &st3, DType::F32),
            view(&bx, &s3, &st3, DType::F32),
            view(&bo, &s3, &st3, DType::F32),
            0,
        )?;
        assert_close(
            &bgi.copy_to_host_f32()?,
            &[0.0, 2.0, 0.0],
            1e-5,
            "logcumsumexp bwd -inf",
        );

        // 4. BF16 nextafter exact ULP + F16 frexp + ldexp with Bool/U8 exponent
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let bfa = make_bf16(dev, &[1.0, 1.0])?;
        let bfb = make_bf16(dev, &[2.0, 0.0])?;
        let (_, bfn) = run_comp_float_binary(
            CompFloatBinaryOp::Nextafter,
            view(&bfa, &s2, &st2, DType::BF16),
            view(&bfb, &s2, &st2, DType::BF16),
        )?;
        let bfn_v = read_bf16(&bfn)?;
        assert_eq!(bfn_v[0], 1.0 + 1.0 / 128.0);
        assert_eq!(bfn_v[1], 1.0 - 1.0 / 256.0);

        let f16_x = make_f16(dev, &[6.0, -0.75])?;
        let (f16_m, f16_e) = run_frexp(view(&f16_x, &s2, &st2, DType::F16))?;
        assert_close(&read_f16(&f16_m)?, &[0.75, -0.75], 1e-4, "frexp f16");
        assert_eq!(f16_e.copy_to_host_i32()?, vec![3, 0]);

        let u8_e = make_u8(dev, &[1, 3])?;
        let (_, ld_u8) = run_ldexp(
            view(&f16_m, &s2, &st2, DType::F16),
            view(&u8_e, &s2, &st2, DType::U8),
        )?;
        assert_close(&read_f16(&ld_u8)?, &[1.5, -6.0], 1e-4, "ldexp f16 u8");

        // 5. Rank-9 (> 8) broadcast across float binary, ldexp, and int binary
        let r9_a = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 2, 1]);
        let r9_ast = Strides::contiguous(&r9_a);
        let r9_b = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 1, 2]);
        let r9_bst = Strides::contiguous(&r9_b);
        let fa9 = make_f32(dev, &[3.0, 5.0])?;
        let fb9 = make_f32(dev, &[4.0, 12.0])?;
        let (fs9, f9_out) = run_comp_float_binary(
            CompFloatBinaryOp::Hypot,
            view(&fa9, &r9_a, &r9_ast, DType::F32),
            view(&fb9, &r9_b, &r9_bst, DType::F32),
        )?;
        assert_eq!(fs9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert_close(
            &f9_out.copy_to_host_f32()?,
            &[5.0, (9.0f32 + 144.0).sqrt(), (25.0f32 + 16.0).sqrt(), 13.0],
            1e-5,
            "rank9 hypot",
        );

        let e9 = make_i32(dev, &[1, 2])?;
        let (ls9, l9_out) = run_ldexp(
            view(&fa9, &r9_a, &r9_ast, DType::F32),
            view(&e9, &r9_b, &r9_bst, DType::I32),
        )?;
        assert_eq!(ls9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert_close(
            &l9_out.copy_to_host_f32()?,
            &[6.0, 12.0, 10.0, 20.0],
            1e-6,
            "rank9 ldexp",
        );

        let ia9 = make_i32(dev, &[12, 18])?;
        let ib9 = make_i32(dev, &[8, 27])?;
        let (is9, i9_out) = run_comp_int_binary(
            CompIntBinaryOp::Gcd,
            view(&ia9, &r9_a, &r9_ast, DType::I32),
            view(&ib9, &r9_b, &r9_bst, DType::I32),
        )?;
        assert_eq!(is9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert_eq!(i9_out.copy_to_host_i32()?, vec![4, 3, 2, 9]);

        // 6. I8::MIN gcd + I64 negative arithmetic right shift & out-of-range shift counts
        let i8m = make_i8(dev, &[-128, -12])?;
        let i8d = make_i8(dev, &[64, 8])?;
        let (_, i8g) = run_comp_int_binary(
            CompIntBinaryOp::Gcd,
            view(&i8m, &s2, &st2, DType::I8),
            view(&i8d, &s2, &st2, DType::I8),
        )?;
        assert_eq!(i8g.copy_to_host_i8()?, vec![64, 4]);

        let i64_v = make_i64(dev, &[-16, -5, 5])?;
        let i64_s = make_i64(dev, &[2, 64, 64])?;
        let (_, i64_rs) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&i64_v, &s3, &st3, DType::I64),
            view(&i64_s, &s3, &st3, DType::I64),
        )?;
        assert_eq!(i64_rs.copy_to_host_i64()?, vec![-4, -1, 0]);

        if dev == Device::Igpu {
            let stats_after = execution_stats();
            assert!(
                stats_after.igpu_ops > stats_before.igpu_ops,
                "expected native iGPU ops to execute"
            );
            assert_eq!(
                stats_after.cpu_fallback_ops, stats_before.cpu_fallback_ops,
                "extended edge-case tests on iGPU must have zero CPU fallback"
            );
        }
    }
    Ok(())
}

#[test]
fn test_ar10_m6_m7_m8_minor2_m12_all_fixes() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // M6: cdist p == 0 must propagate NaN (explicit NaN and +inf - +inf)
        let s_cd = Shape::new(&[2, 2]);
        let st_cd = Strides::contiguous(&s_cd);
        let x1 = make_f32(dev, &[1.0, f32::NAN, f32::INFINITY, 2.0])?;
        let x2 = make_f32(dev, &[1.0, 0.0, f32::INFINITY, 5.0])?;
        let (_, cd0) = run_cdist(
            view(&x1, &s_cd, &st_cd, DType::F32),
            view(&x2, &s_cd, &st_cd, DType::F32),
            0.0,
        )?;
        assert_close(
            &cd0.copy_to_host_f32()?,
            &[f32::NAN, f32::NAN, 2.0, f32::NAN],
            1e-6,
            "cdist p=0 NaN propagation",
        );

        // M7: logcumsumexp_backward +inf - +inf produces NaN when grad_out[j >= k] != 0
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let lx = make_f32(dev, &[1.0, f32::INFINITY, 2.0])?;
        let lo = run_logcumsumexp(view(&lx, &s3, &st3, DType::F32), 0)?;
        assert_close(
            &lo.copy_to_host_f32()?,
            &[1.0, f32::INFINITY, f32::INFINITY],
            1e-6,
            "logcumsumexp fwd +inf",
        );
        let lg_all = make_f32(dev, &[1.0, 1.0, 1.0])?;
        let lgi_all = run_logcumsumexp_backward(
            view(&lg_all, &s3, &st3, DType::F32),
            view(&lx, &s3, &st3, DType::F32),
            view(&lo, &s3, &st3, DType::F32),
            0,
        )?;
        assert_close(
            &lgi_all.copy_to_host_f32()?,
            &[1.0, f32::NAN, 0.0],
            1e-6,
            "logcumsumexp bwd +inf grad=[1,1,1]",
        );
        // Non-zero grad strictly at j > k where out[j] == +inf also produces NaN at x[k] == +inf
        let lg_tail = make_f32(dev, &[1.0, 0.0, 1.0])?;
        let lgi_tail = run_logcumsumexp_backward(
            view(&lg_tail, &s3, &st3, DType::F32),
            view(&lx, &s3, &st3, DType::F32),
            view(&lo, &s3, &st3, DType::F32),
            0,
        )?;
        assert_close(
            &lgi_tail.copy_to_host_f32()?,
            &[1.0, f32::NAN, 0.0],
            1e-6,
            "logcumsumexp bwd +inf grad=[1,0,1]",
        );
        // Zero grad at all j >= k produces 0.0 (not NaN)
        let lg_zero = make_f32(dev, &[1.0, 0.0, 0.0])?;
        let lgi_zero = run_logcumsumexp_backward(
            view(&lg_zero, &s3, &st3, DType::F32),
            view(&lx, &s3, &st3, DType::F32),
            view(&lo, &s3, &st3, DType::F32),
            0,
        )?;
        assert_close(
            &lgi_zero.copy_to_host_f32()?,
            &[1.0, 0.0, 0.0],
            1e-6,
            "logcumsumexp bwd +inf grad=[1,0,0]",
        );
        // Cancelling grads with -inf input and -inf output also produce NaN
        let s2 = Shape::new(&[2]);
        let st2 = Strides::contiguous(&s2);
        let lxn = make_f32(dev, &[f32::NEG_INFINITY, f32::NEG_INFINITY])?;
        let lon = run_logcumsumexp(view(&lxn, &s2, &st2, DType::F32), 0)?;
        let lgn = make_f32(dev, &[1.0, -1.0])?;
        let lgin = run_logcumsumexp_backward(
            view(&lgn, &s2, &st2, DType::F32),
            view(&lxn, &s2, &st2, DType::F32),
            view(&lon, &s2, &st2, DType::F32),
            0,
        )?;
        assert_close(
            &lgin.copy_to_host_f32()?,
            &[f32::NAN, f32::NAN],
            1e-6,
            "logcumsumexp bwd -inf cancel",
        );

        // M8: Signed BitwiseRightShift with negative shift counts clamps to bitwidth-1
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let a8 = make_i8(dev, &[-5, 5, -128, 0])?;
        let b8 = make_i8(dev, &[-1, -1, -100, -5])?;
        let (_, r8) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&a8, &s4, &st4, DType::I8),
            view(&b8, &s4, &st4, DType::I8),
        )?;
        assert_eq!(r8.copy_to_host_i8()?, vec![-1, 0, -1, 0]);

        let a32 = make_i32(dev, &[-5, 5, i32::MIN, 0])?;
        let b32 = make_i32(dev, &[-1, -1, -32, -99])?;
        let (_, r32) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&a32, &s4, &st4, DType::I32),
            view(&b32, &s4, &st4, DType::I32),
        )?;
        assert_eq!(r32.copy_to_host_i32()?, vec![-1, 0, -1, 0]);

        let a64 = make_i64(dev, &[-5, 5, i64::MIN, 0])?;
        let b64 = make_i64(dev, &[-1, -1, -64, i64::MIN])?;
        let (_, r64) = run_comp_int_binary(
            CompIntBinaryOp::BitwiseRightShift,
            view(&a64, &s4, &st4, DType::I64),
            view(&b64, &s4, &st4, DType::I64),
        )?;
        assert_eq!(r64.copy_to_host_i64()?, vec![-1, 0, -1, 0]);

        // Minor #2: ldexp subnormal single-rounding (must NOT double-round!)
        let ldx = make_f32(dev, &[f32::from_bits(0x3E80_000B), f32::from_bits(3)])?;
        let lde = make_i32(dev, &[-127, -1])?;
        let (_, ldo) = run_ldexp(
            view(&ldx, &s2, &st2, DType::F32),
            view(&lde, &s2, &st2, DType::I32),
        )?;
        let ldo_h = ldo.copy_to_host_f32()?;
        assert_eq!(
            ldo_h[0].to_bits(),
            0x0010_0001u32,
            "F32 ldexp must single-round into subnormal (no double rounding)"
        );
        assert_eq!(
            ldo_h[1].to_bits(),
            2u32,
            "F32 ldexp subnormal half-tie rounds to even"
        );

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "M6/M7/M8/Minor#2 fixes on iGPU must have zero CPU fallback"
            );
        }
    }

    // Minor #2 F64 single-rounding on CPU
    let s3 = Shape::new(&[3]);
    let st3 = Strides::contiguous(&s3);
    let x64 = make_f64(
        Device::Cpu,
        &[
            f64::from_bits(0x3FD0_0000_0000_000B),
            f64::from_bits(3),
            f64::from_bits(1),
        ],
    )?;
    let e64 = make_i64(Device::Cpu, &[-1023, -1, 1074])?;
    let (_, out64) = run_ldexp(
        view(&x64, &s3, &st3, DType::F64),
        view(&e64, &s3, &st3, DType::I64),
    )?;
    let o64 = out64.copy_to_host_f64()?;
    assert_eq!(o64[0].to_bits(), 0x0002_0000_0000_0001u64);
    assert_eq!(o64[1].to_bits(), 2u64);
    assert_eq!(o64[2], 1.0f64);

    // M12: CPU exact 8-bit nextafter on F8E4M3Fn and F8E5M2
    let e4_a_bits: &[u8] = &[
        0x38, // 1.0 -> toward 2.0 (0x40) => 0x39 (1.125)
        0x38, // 1.0 -> toward 0.0 (0x00) => 0x37 (0.9375)
        0x00, // +0.0 -> toward 1.0 (0x38) => 0x01 (min subnormal)
        0x00, // +0.0 -> toward -1.0 (0xB8) => 0x81 (-min subnormal)
        0x00, // +0.0 -> toward -0.0 (0x80) => 0x80 (-0.0)
        0x07, // max subnormal -> toward 1.0 (0x38) => 0x08 (min normal)
        0x81, // -min subnormal -> toward +1.0 (0x38) => 0x80 (-0.0)
        0x7E, // max finite 448.0 -> toward 448.0 (0x7E) => 0x7E
        0x7E, // max finite 448.0 -> toward 0.0 (0x00) => 0x7D (416.0)
        0x7F, // NaN -> toward 1.0 (0x38) => 0x7F (NaN)
        0x38, // 1.0 -> toward -NaN (0xFF) => 0x7F (NaN)
    ];
    let e4_b_bits: &[u8] = &[
        0x40, 0x00, 0x38, 0xB8, 0x80, 0x38, 0x38, 0x7E, 0x00, 0x38, 0xFF,
    ];
    let e4_exp: &[u8] = &[
        0x39, 0x37, 0x01, 0x81, 0x80, 0x08, 0x80, 0x7E, 0x7D, 0x7F, 0x7F,
    ];
    let se4 = Shape::new(&[e4_a_bits.len()]);
    let ste4 = Strides::contiguous(&se4);
    let ba_e4 = StorageBuffer::from_bytes(Device::Cpu, e4_a_bits)?;
    let bb_e4 = StorageBuffer::from_bytes(Device::Cpu, e4_b_bits)?;
    let (_, out_e4) = run_comp_float_binary(
        CompFloatBinaryOp::Nextafter,
        view(&ba_e4, &se4, &ste4, DType::F8E4M3Fn),
        view(&bb_e4, &se4, &ste4, DType::F8E4M3Fn),
    )?;
    assert_eq!(out_e4.copy_to_host_bytes()?, e4_exp);

    let e5_a_bits: &[u8] = &[
        0x3C, // 1.0 -> toward 2.0 (0x40) => 0x3D (1.25)
        0x3C, // 1.0 -> toward 0.0 (0x00) => 0x3B (0.875)
        0x00, // +0.0 -> toward 1.0 (0x3C) => 0x01 (min subnormal)
        0x00, // +0.0 -> toward -1.0 (0xBC) => 0x81 (-min subnormal)
        0x03, // max subnormal -> toward 1.0 (0x3C) => 0x04 (min normal)
        0x7B, // max finite 57344.0 -> toward +Inf (0x7C) => 0x7C (+Inf)
        0x7C, // +Inf -> toward 0.0 (0x00) => 0x7B (57344.0)
        0xFC, // -Inf -> toward 0.0 (0x00) => 0xFB (-57344.0)
        0x7D, // NaN payload 0x7D -> toward 1.0 => 0x7F (NaN)
        0x3C, // 1.0 -> toward NaN 0xFE => 0x7F (NaN)
    ];
    let e5_b_bits: &[u8] = &[0x40, 0x00, 0x3C, 0xBC, 0x3C, 0x7C, 0x00, 0x00, 0x3C, 0xFE];
    let e5_exp: &[u8] = &[0x3D, 0x3B, 0x01, 0x81, 0x04, 0x7C, 0x7B, 0xFB, 0x7F, 0x7F];
    let se5 = Shape::new(&[e5_a_bits.len()]);
    let ste5 = Strides::contiguous(&se5);
    let ba_e5 = StorageBuffer::from_bytes(Device::Cpu, e5_a_bits)?;
    let bb_e5 = StorageBuffer::from_bytes(Device::Cpu, e5_b_bits)?;
    let (_, out_e5) = run_comp_float_binary(
        CompFloatBinaryOp::Nextafter,
        view(&ba_e5, &se5, &ste5, DType::F8E5M2),
        view(&bb_e5, &se5, &ste5, DType::F8E5M2),
    )?;
    assert_eq!(out_e5.copy_to_host_bytes()?, e5_exp);
    Ok(())
}

#[test]
fn test_ar10_c2_int_sub_wrap_all_dtypes_broadcast_and_meta() -> FireResult<()> {
    for dev in test_devices() {
        let fb_before = execution_stats().cpu_fallback_ops;

        // I8 wrapping subtraction
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let a8 = make_i8(dev, &[i8::MIN, 10, i8::MAX])?;
        let b8 = make_i8(dev, &[1, 20, -1])?;
        let (os8, o8) = run_int_sub_wrap(
            view(&a8, &s3, &st3, DType::I8),
            view(&b8, &s3, &st3, DType::I8),
        )?;
        assert_eq!(os8.dims(), &[3]);
        assert_eq!(o8.copy_to_host_i8()?, vec![i8::MAX, -10, i8::MIN]);

        // U8 wrapping subtraction
        let au8 = make_u8(dev, &[0, 5, 255])?;
        let bu8 = make_u8(dev, &[1, 10, 255])?;
        let (_, ou8) = run_int_sub_wrap(
            view(&au8, &s3, &st3, DType::U8),
            view(&bu8, &s3, &st3, DType::U8),
        )?;
        assert_eq!(ou8.copy_to_host_bytes()?, vec![255, 251, 0]);

        // I32 wrapping subtraction + broadcast [2, 1] - [1, 3]
        let sa = Shape::new(&[2, 1]);
        let sta = Strides::contiguous(&sa);
        let sb = Shape::new(&[1, 3]);
        let stb = Strides::contiguous(&sb);
        let a32 = make_i32(dev, &[i32::MIN, 100])?;
        let b32 = make_i32(dev, &[1, -1, 100])?;
        let (os32, o32) = run_int_sub_wrap(
            view(&a32, &sa, &sta, DType::I32),
            view(&b32, &sb, &stb, DType::I32),
        )?;
        assert_eq!(os32.dims(), &[2, 3]);
        assert_eq!(
            o32.copy_to_host_i32()?,
            vec![
                i32::MAX,
                i32::MIN + 1,
                i32::MIN.wrapping_sub(100),
                99,
                101,
                0
            ]
        );

        // I64 wrapping subtraction with exact 64-bit precision (> 2^53) and wraparound
        let big = (1i64 << 60) + 5;
        let a64 = make_i64(dev, &[i64::MIN, big, i64::MAX])?;
        let b64 = make_i64(dev, &[1, 1i64 << 60, -1])?;
        let (_, o64) = run_int_sub_wrap(
            view(&a64, &s3, &st3, DType::I64),
            view(&b64, &s3, &st3, DType::I64),
        )?;
        assert_eq!(o64.copy_to_host_i64()?, vec![i64::MAX, 5, i64::MIN]);

        // Rank-9 (> 8) broadcast on I64
        let r9a = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 2, 1]);
        let r9ast = Strides::contiguous(&r9a);
        let r9b = Shape::new(&[1, 1, 1, 1, 1, 1, 1, 1, 2]);
        let r9bst = Strides::contiguous(&r9b);
        let a9 = make_i64(dev, &[big, i64::MIN])?;
        let b9 = make_i64(dev, &[1i64 << 60, 1])?;
        let (os9, o9) = run_int_sub_wrap(
            view(&a9, &r9a, &r9ast, DType::I64),
            view(&b9, &r9b, &r9bst, DType::I64),
        )?;
        assert_eq!(os9.dims(), &[1, 1, 1, 1, 1, 1, 1, 2, 2]);
        assert_eq!(
            o9.copy_to_host_i64()?,
            vec![5, big - 1, i64::MIN.wrapping_sub(1i64 << 60), i64::MAX]
        );

        // Reject non-integer dtypes (Bool, F32) and dtype mismatches
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);
        let bb = make_bool(dev, &[true])?;
        let bf = make_f32(dev, &[1.0])?;
        assert!(run_int_sub_wrap(
            view(&bb, &s1, &st1, DType::Bool),
            view(&bb, &s1, &st1, DType::Bool),
        )
        .is_err());
        assert!(run_int_sub_wrap(
            view(&bf, &s1, &st1, DType::F32),
            view(&bf, &s1, &st1, DType::F32),
        )
        .is_err());
        assert!(run_int_sub_wrap(
            view(&a8, &s3, &st3, DType::I8),
            view(&au8, &s3, &st3, DType::U8),
        )
        .is_err());

        if dev == Device::Igpu {
            assert_eq!(
                execution_stats().cpu_fallback_ops,
                fb_before,
                "run_int_sub_wrap on iGPU must have zero CPU fallback"
            );
        }
    }

    // Device::Meta support
    let ms1 = Shape::new(&[2, 1, 4]);
    let mst1 = Strides::contiguous(&ms1);
    let ms2 = Shape::new(&[1, 3, 4]);
    let mst2 = Strides::contiguous(&ms2);
    let m1 = meta::empty_output(&ms1, DType::I64);
    let m2 = meta::empty_output(&ms2, DType::I64);
    let (mos, mob) = run_int_sub_wrap(
        view(&m1, &ms1, &mst1, DType::I64),
        view(&m2, &ms2, &mst2, DType::I64),
    )?;
    assert_eq!(mos.dims(), &[2, 3, 4]);
    assert_eq!(mob.device(), Device::Meta);
    assert_eq!(mob.byte_len(), 2 * 3 * 4 * 8);
    Ok(())
}
