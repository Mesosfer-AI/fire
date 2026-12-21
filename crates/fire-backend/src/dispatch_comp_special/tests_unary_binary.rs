use fire_types::{DType, Strides};

use super::*;
use crate::cpu::special_ops::{
    bessel_j0_f64, bessel_j1_f64, bessel_y0_f64, bessel_y1_f64, digamma_f64, erfcx_f64,
    gammainc_f64, gammaincc_f64, i0_f64, i0e_f64, i1_f64, i1e_f64, lgamma_f64, log_ndtr_f64,
    ndtr_f64, ortho_poly_f64, polygamma_f64, trigamma_f64, zeta_f64,
};

#[test]
fn cpu_scalar_f64_pytorch_reference_accuracy() {
    // lgamma, digamma, trigamma, polygamma
    assert_close(lgamma_f64(1.0), 0.0, 1e-14, 1e-14, "lgamma(1)");
    assert_close(
        lgamma_f64(0.5),
        0.572_364_942_924_700_1,
        1e-14,
        1e-14,
        "lgamma(0.5)",
    );
    assert_close(
        lgamma_f64(10.0),
        12.801_827_480_081_47,
        1e-14,
        1e-14,
        "lgamma(10)",
    );
    assert_close(
        lgamma_f64(50.0),
        144.565_743_946_344_9,
        1e-14,
        1e-14,
        "lgamma(50)",
    );
    assert_close(lgamma_f64(0.0), f64::INFINITY, 0.0, 0.0, "lgamma(0)");
    assert_close(lgamma_f64(-2.0), f64::INFINITY, 0.0, 0.0, "lgamma(-2)");
    assert_close(
        lgamma_f64(-0.5),
        1.265_512_123_484_645_4,
        1e-14,
        1e-14,
        "lgamma(-0.5)",
    );

    assert_close(
        digamma_f64(1.0),
        -std::f64::consts::EULER_GAMMA,
        1e-14,
        1e-14,
        "digamma(1)",
    );
    assert_close(
        digamma_f64(0.5),
        -1.963_510_026_021_423_5,
        1e-14,
        1e-14,
        "digamma(0.5)",
    );
    assert_close(
        digamma_f64(-0.5),
        0.036_489_973_978_576_52,
        1e-14,
        1e-14,
        "digamma(-0.5)",
    );
    assert_close(
        digamma_f64(-2.5),
        1.103_156_640_645_243,
        1e-14,
        1e-14,
        "digamma(-2.5)",
    );
    assert!(digamma_f64(-1.0).is_nan());
    assert_close(digamma_f64(0.0), f64::NEG_INFINITY, 0.0, 0.0, "digamma(+0)");

    assert_close(
        trigamma_f64(1.0),
        1.644_934_066_848_226_4,
        1e-14,
        1e-14,
        "trigamma(1)",
    );
    assert_close(
        trigamma_f64(2.5),
        0.5 * std::f64::consts::PI * std::f64::consts::PI - 4.0 - 4.0 / 9.0,
        1e-14,
        1e-14,
        "trigamma(2.5)",
    );
    assert_close(
        trigamma_f64(-0.5),
        8.934_802_200_544_679,
        1e-14,
        1e-14,
        "trigamma(-0.5)",
    );
    assert_close(trigamma_f64(0.0), f64::INFINITY, 0.0, 0.0, "trigamma(0)");

    assert_close(
        polygamma_f64(2, 1.0),
        -2.404_113_806_319_188_5,
        1e-14,
        1e-14,
        "polygamma(2, 1.0)",
    );
    assert_close(
        polygamma_f64(2, 2.5),
        -0.236_204_051_641_727_36,
        1e-14,
        1e-14,
        "polygamma(2, 2.5)",
    );
    assert_close(
        polygamma_f64(2, -1.5),
        -0.236_204_051_641_727_36,
        1e-14,
        1e-14,
        "polygamma(2, -1.5)",
    );
    assert_close(
        polygamma_f64(3, 1.0),
        6.493_939_402_266_829,
        1e-14,
        1e-14,
        "polygamma(3, 1.0)",
    );
    assert_close(
        polygamma_f64(3, -0.5),
        193.409_091_034_002_4,
        1e-13,
        1e-13,
        "polygamma(3, -0.5)",
    );
    assert_close(
        polygamma_f64(4, 1.0),
        -24.886_266_123_440_88,
        1e-14,
        1e-14,
        "polygamma(4, 1.0)",
    );
    assert_close(polygamma_f64(2, 0.0), f64::NEG_INFINITY, 0.0, 0.0, "pg2(0)");
    assert_close(polygamma_f64(3, -1.0), f64::INFINITY, 0.0, 0.0, "pg3(-1)");

    // erfcx, ndtr, log_ndtr
    assert_close(erfcx_f64(0.0), 1.0, 1e-15, 1e-15, "erfcx(0)");
    assert_close(
        erfcx_f64(0.5),
        0.615_690_344_192_925_9,
        1e-14,
        1e-14,
        "erfcx(0.5)",
    );
    assert_close(
        erfcx_f64(2.5),
        0.210_806_364_061_144_27,
        1e-14,
        1e-14,
        "erfcx(2.5)",
    );
    assert_close(
        erfcx_f64(20.0),
        0.028_174_348_741_051_34,
        1e-14,
        1e-14,
        "erfcx(20)",
    );
    assert_close(
        erfcx_f64(1.0e100),
        0.564_189_583_547_756_3e-100,
        1e-14,
        0.0,
        "erfcx(1e100)",
    );
    assert_close(
        erfcx_f64(-2.0),
        108.940_904_389_977_86,
        1e-14,
        1e-14,
        "erfcx(-2)",
    );
    assert_close(
        erfcx_f64(-20.0),
        1.044_293_937_952_833e174,
        1e-13,
        0.0,
        "erfcx(-20)",
    );

    assert_close(ndtr_f64(0.0), 0.5, 1e-15, 1e-15, "ndtr(0)");
    assert_close(
        ndtr_f64(1.0),
        0.841_344_746_068_542_9,
        1e-14,
        1e-14,
        "ndtr(1)",
    );
    assert_close(
        ndtr_f64(-2.0),
        0.022_750_131_948_179_21,
        1e-14,
        1e-14,
        "ndtr(-2)",
    );

    assert_close(
        log_ndtr_f64(-20.0),
        -203.917_155_371_097_25,
        1e-14,
        1e-14,
        "log_ndtr(-20)",
    );
    assert_close(
        log_ndtr_f64(0.0),
        -std::f64::consts::LN_2,
        1e-15,
        1e-15,
        "log_ndtr(0)",
    );
    assert_close(
        log_ndtr_f64(20.0),
        -2.753_624_118_606_19e-89,
        1e-13,
        0.0,
        "log_ndtr(20)",
    );

    // Modified Bessel I0, I0e, I1, I1e
    assert_close(i0_f64(0.0), 1.0, 1e-15, 1e-15, "i0(0)");
    assert_close(
        i0_f64(-2.5),
        3.289_839_144_050_121_5,
        1e-14,
        1e-14,
        "i0(-2.5)",
    );
    assert_close(i0_f64(20.0), 43_558_282.559_553_53, 1e-14, 1e-14, "i0(20)");
    assert_close(
        i0e_f64(20.0),
        0.089_780_311_884_825_98,
        1e-14,
        1e-14,
        "i0e(20)",
    );
    assert_close(
        i0e_f64(1000.0),
        0.012_617_240_455_891_257,
        1e-14,
        1e-14,
        "i0e(1000)",
    );
    assert_close(
        i1_f64(-2.5),
        -2.516_716_245_288_704,
        1e-14,
        1e-14,
        "i1(-2.5)",
    );
    assert_close(i1_f64(20.0), 42_454_973.385_127_81, 1e-14, 1e-14, "i1(20)");
    assert_close(
        i1e_f64(-1000.0),
        -0.012_610_930_256_928_63,
        1e-14,
        1e-14,
        "i1e(-1000)",
    );

    // Bessel J0, J1, Y0, Y1
    assert_close(bessel_j0_f64(0.0), 1.0, 1e-15, 1e-15, "j0(0)");
    assert_close(
        bessel_j0_f64(1.0),
        0.765_197_686_557_966_6,
        1e-14,
        1e-14,
        "j0(1)",
    );
    assert_close(
        bessel_j0_f64(-5.0),
        -0.177_596_771_314_338_3,
        1e-14,
        1e-14,
        "j0(-5)",
    );
    assert_close(
        bessel_j0_f64(100.0),
        0.019_985_850_304_223_33,
        1e-14,
        1e-14,
        "j0(100)",
    );
    assert_close(bessel_j1_f64(0.0), 0.0, 1e-15, 1e-15, "j1(0)");
    assert_close(
        bessel_j1_f64(-2.0),
        -0.576_724_807_756_873_4,
        1e-14,
        1e-14,
        "j1(-2)",
    );
    assert_close(
        bessel_j1_f64(20.0),
        0.066_833_124_175_850_2,
        1e-14,
        1e-14,
        "j1(20)",
    );
    assert_close(bessel_y0_f64(0.0), f64::NEG_INFINITY, 0.0, 0.0, "y0(0)");
    assert!(bessel_y0_f64(-1.0).is_nan());
    assert_close(
        bessel_y0_f64(1.0),
        0.088_256_964_215_676_97,
        1e-14,
        1e-14,
        "y0(1)",
    );
    assert_close(
        bessel_y0_f64(100.0),
        -0.077_244_313_365_083_1,
        1e-14,
        1e-14,
        "y0(100)",
    );
    assert_close(bessel_y1_f64(0.0), f64::NEG_INFINITY, 0.0, 0.0, "y1(0)");
    assert!(bessel_y1_f64(-0.5).is_nan());
    assert_close(
        bessel_y1_f64(2.5),
        0.145_918_137_966_785_77,
        1e-14,
        1e-14,
        "y1(2.5)",
    );
    assert_close(
        bessel_y1_f64(20.0),
        -0.165_511_614_362_521_2,
        1e-14,
        1e-14,
        "y1(20)",
    );

    // Incomplete gamma P(a, x), Q(a, x)
    assert_close(
        gammainc_f64(0.5, 0.5),
        0.682_689_492_137_085_9,
        1e-14,
        1e-14,
        "P(0.5,0.5)",
    );
    assert_close(
        gammainc_f64(2.5, 2.5),
        0.584_119_813_004_492,
        1e-14,
        1e-14,
        "P(2.5,2.5)",
    );
    assert_close(
        gammaincc_f64(10.0, 20.0),
        0.004_995_412_308_307_58,
        1e-14,
        1e-14,
        "Q(10,20)",
    );
    assert_close(
        gammainc_f64(5.0, 3.0) + gammaincc_f64(5.0, 3.0),
        1.0,
        1e-15,
        1e-15,
        "P+Q=1",
    );
    assert_close(gammainc_f64(2.0, 0.0), 0.0, 0.0, 0.0, "P(2,0)");
    assert_close(gammaincc_f64(2.0, 0.0), 1.0, 0.0, 0.0, "Q(2,0)");
    assert_close(gammainc_f64(0.0, 1.0), 1.0, 0.0, 0.0, "P(0,1)");
    assert_close(gammaincc_f64(0.0, 1.0), 0.0, 0.0, 0.0, "Q(0,1)");
    assert_close(gammainc_f64(0.0, f64::INFINITY), 1.0, 0.0, 0.0, "P(0,inf)");
    assert_close(gammaincc_f64(0.0, f64::INFINITY), 0.0, 0.0, 0.0, "Q(0,inf)");
    assert!(gammainc_f64(0.0, 0.0).is_nan());
    assert!(gammaincc_f64(0.0, 0.0).is_nan());
    assert!(gammainc_f64(-1.0, 1.0).is_nan());
    assert!(gammaincc_f64(2.0, -1.0).is_nan());
    // Temme uniform asymptotic regime for large a near x ~= a
    assert_close(
        gammainc_f64(1.0e6, 1.0e6),
        0.500_132_980_760_871_7,
        1e-12,
        1e-12,
        "P(1e6,1e6)",
    );
    assert_close(
        gammaincc_f64(1.0e6, 1.0e6),
        0.499_867_019_239_128_3,
        1e-12,
        1e-12,
        "Q(1e6,1e6)",
    );
    assert_close(
        gammainc_f64(1.0e6, 1.0e6 + 500.0) + gammaincc_f64(1.0e6, 1.0e6 + 500.0),
        1.0,
        1e-14,
        1e-14,
        "P+Q=1 (1e6, 1e6+500)",
    );
    // Upper tail precision check: Q(1, 50) = exp(-50)
    assert_close(
        gammaincc_f64(1.0, 50.0),
        (-50.0f64).exp(),
        1e-13,
        0.0,
        "Q(1,50)",
    );

    // Hurwitz zeta (PyTorch Math.h domain fidelity)
    assert_close(
        zeta_f64(2.0, 1.0),
        1.644_934_066_848_226_4,
        1e-14,
        1e-14,
        "zeta(2,1)",
    );
    assert_close(
        zeta_f64(3.0, 1.5),
        0.414_398_322_117_160_05,
        1e-14,
        1e-14,
        "zeta(3,1.5)",
    );
    assert_close(
        zeta_f64(1.5, 0.25),
        10.213_055_360_466_601,
        1e-14,
        1e-14,
        "zeta(1.5,0.25)",
    );
    assert_close(zeta_f64(1.0, 1.0), f64::INFINITY, 0.0, 0.0, "zeta(1,1)");
    assert_close(
        zeta_f64(1.0, f64::INFINITY),
        f64::INFINITY,
        0.0,
        0.0,
        "zeta(1,+inf)",
    );
    assert!(zeta_f64(0.5, 1.0).is_nan());
    assert_close(zeta_f64(2.0, 0.0), f64::INFINITY, 0.0, 0.0, "zeta(2,0)");
    assert_close(zeta_f64(2.0, -1.0), f64::INFINITY, 0.0, 0.0, "zeta(2,-1)");
    assert_close(
        zeta_f64(2.0, -0.5),
        4.0 + 0.5 * std::f64::consts::PI * std::f64::consts::PI,
        1e-14,
        1e-14,
        "zeta(2,-0.5)",
    );
    assert_close(
        zeta_f64(3.0, -0.5),
        0.414_398_322_117_160_05,
        1e-14,
        1e-14,
        "zeta(3,-0.5)",
    );
    assert!(zeta_f64(2.5, -0.5).is_nan());
    assert_close(
        zeta_f64(2.0, -1000.5),
        2.0 * zeta_f64(2.0, 0.5) - zeta_f64(2.0, 1001.5),
        1e-13,
        1e-13,
        "zeta(2,-1000.5)",
    );

    // Large-n polygamma reflection guard (no O(n^2) allocation for n > 170)
    assert_close(
        polygamma_f64(200, -0.5),
        polygamma_f64(200, 1.5),
        1e-12,
        1e-12,
        "polygamma(200, -0.5)",
    );
    assert_close(
        polygamma_f64(201, -0.5),
        f64::INFINITY,
        0.0,
        0.0,
        "polygamma(201, -0.5)",
    );
    assert_close(
        polygamma_f64(1000, -0.25),
        f64::INFINITY,
        0.0,
        0.0,
        "polygamma(1000, -0.25)",
    );
    assert_close(
        polygamma_f64(1000, -0.75),
        f64::NEG_INFINITY,
        0.0,
        0.0,
        "polygamma(1000, -0.75)",
    );

    // Orthogonal polynomials + division-free derivatives verified against central finite differences
    let kinds = [
        OrthoPolyKind::ChebyshevT,
        OrthoPolyKind::ChebyshevU,
        OrthoPolyKind::HermiteH,
        OrthoPolyKind::HermiteHe,
        OrthoPolyKind::LaguerreL,
        OrthoPolyKind::LegendreP,
    ];
    let h = 1.0e-6;
    for kind in kinds {
        for n in 0..=6usize {
            for &x in &[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
                let df = ortho_poly_f64(kind, x, n, true);
                let fd = (ortho_poly_f64(kind, x + h, n, false)
                    - ortho_poly_f64(kind, x - h, n, false))
                    / (2.0 * h);
                assert_close(df, fd, 1e-6, 1e-6, &format!("{kind:?}'(n={n}, x={x})"));
            }
        }
    }
}

#[test]
fn cpu_tensor_dispatch_all_ops_and_validation() {
    let shape = Shape::new(&[6]);
    let strides = Strides::contiguous(&shape);
    let xs = [-2.0, -0.5, 0.0, 0.5, 1.0, 2.5];
    let x_buf = make_float_buf(Device::Cpu, &xs, DType::F64);
    let xv = TensorView {
        buf: &x_buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F64,
    };

    // All 15 unary ops via dispatch
    let all_unary = [
        SpecialUnaryOp::Entr,
        SpecialUnaryOp::Expit,
        SpecialUnaryOp::Exp2,
        SpecialUnaryOp::Erfcx,
        SpecialUnaryOp::Ndtr,
        SpecialUnaryOp::LogNdtr,
        SpecialUnaryOp::Sinc,
        SpecialUnaryOp::I0,
        SpecialUnaryOp::I0e,
        SpecialUnaryOp::I1,
        SpecialUnaryOp::I1e,
        SpecialUnaryOp::BesselJ0,
        SpecialUnaryOp::BesselJ1,
        SpecialUnaryOp::BesselY0,
        SpecialUnaryOp::BesselY1,
    ];
    for op in all_unary {
        let out = run_special_unary(op, xv).expect("unary cpu f64");
        let vals = read_float_buf(&out, DType::F64);
        assert_eq!(vals.len(), xs.len());
        for (&got, &x) in vals.iter().zip(xs.iter()) {
            let exp = crate::cpu::special_ops::apply_special_unary_f64(op, x);
            assert_close(got, exp, 1e-14, 1e-14, &format!("{op:?}({x})"));
        }
    }

    // logit valid + invalid eps
    let p_vals = [-0.5, 0.0, 1e-6, 0.5, 1.0, 1.5];
    let p_buf = make_float_buf(Device::Cpu, &p_vals, DType::F64);
    let pv = TensorView {
        buf: &p_buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F64,
    };
    let l_none = read_float_buf(
        &run_special_logit(pv, None).expect("logit none"),
        DType::F64,
    );
    assert!(l_none[0].is_nan());
    assert_eq!(l_none[1], f64::NEG_INFINITY);
    assert_close(
        l_none[2],
        -13.815_509_557_963_774,
        1e-12,
        1e-12,
        "logit(1e-6)",
    );
    assert_close(l_none[3], 0.0, 1e-15, 1e-15, "logit(0.5)");
    assert_eq!(l_none[4], f64::INFINITY);
    assert!(l_none[5].is_nan());

    let l_eps = read_float_buf(
        &run_special_logit(pv, Some(1e-6)).expect("logit eps"),
        DType::F64,
    );
    assert_close(
        l_eps[0],
        -13.815_509_557_963_774,
        1e-12,
        1e-12,
        "logit clamp lo",
    );
    assert_close(
        l_eps[5],
        13.815_509_557_935_02,
        1e-12,
        1e-12,
        "logit clamp hi",
    );

    let l_half = read_float_buf(
        &run_special_logit(pv, Some(0.5)).expect("logit eps=0.5"),
        DType::F64,
    );
    assert_eq!(l_half, vec![0.0; 6]);

    assert!(run_special_logit(pv, Some(-0.01)).is_err());
    assert!(run_special_logit(pv, Some(0.51)).is_err());
    assert!(run_special_logit(pv, Some(f64::NAN)).is_err());

    // polygamma & multigammaln
    let pg2 = read_float_buf(&run_special_polygamma(2, xv).expect("pg2"), DType::F64);
    assert_close(pg2[4], -2.404_113_806_319_188_5, 1e-14, 1e-14, "pg2(1.0)");
    assert_close(pg2[5], -0.236_204_051_641_727_36, 1e-14, 1e-14, "pg2(2.5)");

    let mg_vals = [1.0, 1.5, 2.0, 3.5, 5.0, 10.0];
    let mg_buf = make_float_buf(Device::Cpu, &mg_vals, DType::F64);
    let mgv = TensorView {
        buf: &mg_buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F64,
    };
    let mg3 = read_float_buf(&run_special_multigammaln(mgv, 3).expect("mg3"), DType::F64);
    assert_close(mg3[1], 2.168_677_534_063_555_5, 1e-13, 1e-13, "mg(1.5, 3)");
    assert_close(mg3[3], 3.895_898_482_154_044_5, 1e-13, 1e-13, "mg(3.5, 3)");
    assert_close(mg3[5], 36.812_858_632_398_14, 1e-13, 1e-13, "mg(10.0, 3)");
    assert!(run_special_multigammaln(mgv, 0).is_err());

    // Broadcast binary ops: [2, 1] x [1, 3] -> [2, 3]
    let sa = Shape::new(&[2, 1]);
    let sb = Shape::new(&[1, 3]);
    let sta = Strides::contiguous(&sa);
    let stb = Strides::contiguous(&sb);
    let a_buf = make_float_buf(Device::Cpu, &[2.0, 3.0], DType::F64);
    let b_buf = make_float_buf(Device::Cpu, &[0.5, 1.0, 1.5], DType::F64);
    let va = TensorView {
        buf: &a_buf,
        shape: &sa,
        strides: &sta,
        offset: 0,
        dtype: DType::F64,
    };
    let vb = TensorView {
        buf: &b_buf,
        shape: &sb,
        strides: &stb,
        offset: 0,
        dtype: DType::F64,
    };
    let (zs, zb) = run_special_binary(SpecialBinaryOp::Zeta, va, vb).expect("zeta bcast");
    assert_eq!(zs.dims(), &[2, 3]);
    let zv = read_float_buf(&zb, DType::F64);
    assert_close(zv[1], 1.644_934_066_848_226_4, 1e-14, 1e-14, "zeta(2, 1)");
    assert_close(
        zv[5],
        0.414_398_322_117_160_05,
        1e-14,
        1e-14,
        "zeta(3, 1.5)",
    );

    // Negative ortho poly degree returns 0.0 elementwise across all 6 kinds & I32/I64/I8 (both deriv=false/true)
    let all_kinds = [
        OrthoPolyKind::ChebyshevT,
        OrthoPolyKind::ChebyshevU,
        OrthoPolyKind::HermiteH,
        OrthoPolyKind::HermiteHe,
        OrthoPolyKind::LaguerreL,
        OrthoPolyKind::LegendreP,
    ];
    for int_dt in [DType::I32, DType::I64, DType::I8] {
        let nb = make_int_buf(Device::Cpu, &[-1, -3, 0], int_dt);
        let sn = Shape::new(&[1, 3]);
        let stn = Strides::contiguous(&sn);
        let vn = TensorView {
            buf: &nb,
            shape: &sn,
            strides: &stn,
            offset: 0,
            dtype: int_dt,
        };
        for kind in all_kinds {
            for deriv in [false, true] {
                let (os, ob) =
                    run_special_ortho_poly(kind, va, vn, deriv).expect("negative n returns 0");
                assert_eq!(os.dims(), &[2, 3]);
                let vals = read_float_buf(&ob, DType::F64);
                // Columns 0 and 1 have n = -1 and n = -3 -> 0.0; column 2 has n = 0 -> 1.0 or 0.0
                let expected_n0 = if deriv { 0.0 } else { 1.0 };
                for row in 0..2 {
                    assert_eq!(vals[row * 3], 0.0, "{kind:?}({int_dt},deriv={deriv},n=-1)");
                    assert_eq!(
                        vals[row * 3 + 1],
                        0.0,
                        "{kind:?}({int_dt},deriv={deriv},n=-3)"
                    );
                    assert_eq!(
                        vals[row * 3 + 2],
                        expected_n0,
                        "{kind:?}({int_dt},deriv={deriv},n=0)"
                    );
                }
            }
        }
    }

    // Large-n Hermite guard (n > 512 on F64, n > 128 on F32) & I64 n > i32::MAX terminate instantly
    let big_n_buf = make_int_buf(Device::Cpu, &[600, 3_000_000_000_i64], DType::I64);
    let s_big = Shape::new(&[2]);
    let st_big = Strides::contiguous(&s_big);
    let x_big_f64 = make_float_buf(Device::Cpu, &[0.5, 0.25], DType::F64);
    let vx_big = TensorView {
        buf: &x_big_f64,
        shape: &s_big,
        strides: &st_big,
        offset: 0,
        dtype: DType::F64,
    };
    let vn_big = TensorView {
        buf: &big_n_buf,
        shape: &s_big,
        strides: &st_big,
        offset: 0,
        dtype: DType::I64,
    };
    for kind in [OrthoPolyKind::HermiteH, OrthoPolyKind::HermiteHe] {
        for deriv in [false, true] {
            let (_, ob) =
                run_special_ortho_poly(kind, vx_big, vn_big, deriv).expect("large-n hermite f64");
            let vals = read_float_buf(&ob, DType::F64);
            assert!(vals[0].is_nan(), "{kind:?}(n=600,deriv={deriv}) -> NaN");
            assert!(vals[1].is_nan(), "{kind:?}(n=3e9,deriv={deriv}) -> NaN");
        }
    }
    for kind in [
        OrthoPolyKind::ChebyshevT,
        OrthoPolyKind::ChebyshevU,
        OrthoPolyKind::LaguerreL,
        OrthoPolyKind::LegendreP,
    ] {
        let (_, ob) =
            run_special_ortho_poly(kind, vx_big, vn_big, false).expect("large-n non-hermite f64");
        let vals = read_float_buf(&ob, DType::F64);
        assert!(
            vals[0].is_finite() && vals[1].is_finite(),
            "{kind:?}(n=600,3e9) should complete cleanly without error"
        );
    }

    // Meta dry-run check
    let meta_x = StorageBuffer::alloc_zeroed(Device::Meta, 0).expect("meta x");
    let meta_n = StorageBuffer::alloc_zeroed(Device::Meta, 0).expect("meta n");
    let vm_x = TensorView {
        buf: &meta_x,
        shape: &sa,
        strides: &sta,
        offset: 0,
        dtype: DType::F32,
    };
    let vm_b = TensorView {
        buf: &meta_x,
        shape: &sb,
        strides: &stb,
        offset: 0,
        dtype: DType::F32,
    };
    let vm_n = TensorView {
        buf: &meta_n,
        shape: &sb,
        strides: &stb,
        offset: 0,
        dtype: DType::I32,
    };
    let mu = run_special_unary(SpecialUnaryOp::Erfcx, vm_x).expect("meta unary");
    assert_eq!(mu.device(), Device::Meta);
    let (ms, mb) = run_special_binary(SpecialBinaryOp::Gammainc, vm_x, vm_b).expect("meta bin");
    assert_eq!(ms.dims(), &[2, 3]);
    assert_eq!(mb.device(), Device::Meta);
    let (mo_s, mo_b) =
        run_special_ortho_poly(OrthoPolyKind::ChebyshevT, vm_x, vm_n, true).expect("meta poly");
    assert_eq!(mo_s.dims(), &[2, 3]);
    assert_eq!(mo_b.device(), Device::Meta);
}
