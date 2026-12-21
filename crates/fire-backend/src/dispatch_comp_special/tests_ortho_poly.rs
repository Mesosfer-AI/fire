use fire_types::{DType, Strides};

use super::*;
use crate::cpu::special_ops::zeta_f64;

#[test]
fn igpu_zero_fallback_and_cpu_parity_all_special_ops() {
    if !crate::igpu_is_available() {
        return;
    }

    let fb_before = crate::execution_stats().cpu_fallback_ops;
    let igpu_before = crate::execution_stats().igpu_ops;

    let xs = [-20.0, -2.5, -0.5, 0.0, 0.5, 1.0, 2.5, 20.0];
    let s8 = Shape::new(&[8]);
    let st8 = Strides::contiguous(&s8);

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

    // 1. All 15 unary ops across F32, F16, BF16
    for dt in [DType::F32, DType::F16, DType::BF16] {
        let x_cpu = make_float_buf(Device::Cpu, &xs, dt);
        let x_gpu = make_float_buf(Device::Igpu, &xs, dt);
        let vx_c = TensorView {
            buf: &x_cpu,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        let vx_g = TensorView {
            buf: &x_gpu,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        let (rtol, atol) = match dt {
            DType::F32 => (2e-5, 2e-5),
            DType::F16 => (2e-2, 2e-2),
            DType::BF16 => (3e-2, 3e-2),
            _ => (1e-5, 1e-5),
        };
        for op in all_unary {
            let c_out = read_float_buf(&run_special_unary(op, vx_c).expect("cpu unary"), dt);
            let g_out = read_float_buf(&run_special_unary(op, vx_g).expect("gpu unary"), dt);
            for (i, (&c, &g)) in c_out.iter().zip(g_out.iter()).enumerate() {
                if c.is_infinite() && g.is_infinite() {
                    assert_eq!(c.is_sign_positive(), g.is_sign_positive());
                } else {
                    assert_close(g, c, rtol, atol, &format!("igpu {op:?}({dt})[{i}]"));
                }
            }
        }
    }

    // 2. Logit, polygamma (n=0..=4), multigammaln (p=1..=3) on F32, F16, BF16
    let ps = [-0.2, 0.0, 0.1, 0.5, 0.9, 1.0, 1.2, 0.25];
    let pg_xs = [-2.5, -1.5, -0.5, 0.5, 1.0, 2.5, 5.0, 12.0];
    let mg_xs = [1.5, 2.0, 2.5, 3.5, 5.0, 8.0, 10.0, 15.0];
    for dt in [DType::F32, DType::F16, DType::BF16] {
        let (rtol, atol) = match dt {
            DType::F32 => (5e-5, 5e-5),
            DType::F16 => (2e-2, 2e-2),
            DType::BF16 => (3e-2, 3e-2),
            _ => (1e-5, 1e-5),
        };
        // logit
        let pc = make_float_buf(Device::Cpu, &ps, dt);
        let pg = make_float_buf(Device::Igpu, &ps, dt);
        let vpc = TensorView {
            buf: &pc,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        let vpg = TensorView {
            buf: &pg,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        for eps in [None, Some(1e-4), Some(0.5)] {
            let c = read_float_buf(&run_special_logit(vpc, eps).expect("cpu logit"), dt);
            let g = read_float_buf(&run_special_logit(vpg, eps).expect("gpu logit"), dt);
            for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                assert_close(
                    gv,
                    cv,
                    rtol,
                    atol,
                    &format!("igpu logit({dt},{eps:?})[{i}]"),
                );
            }
        }

        // polygamma
        let x_c = make_float_buf(Device::Cpu, &pg_xs, dt);
        let x_g = make_float_buf(Device::Igpu, &pg_xs, dt);
        let vxc = TensorView {
            buf: &x_c,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        let vxg = TensorView {
            buf: &x_g,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        for n in 0..=4usize {
            let c = read_float_buf(&run_special_polygamma(n, vxc).expect("cpu pg"), dt);
            let g = read_float_buf(&run_special_polygamma(n, vxg).expect("gpu pg"), dt);
            for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                assert_close(
                    gv,
                    cv,
                    rtol,
                    atol,
                    &format!("igpu polygamma({n},{dt})[{i}]"),
                );
            }
        }

        // multigammaln
        let m_c = make_float_buf(Device::Cpu, &mg_xs, dt);
        let m_g = make_float_buf(Device::Igpu, &mg_xs, dt);
        let vmc = TensorView {
            buf: &m_c,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        let vmg = TensorView {
            buf: &m_g,
            shape: &s8,
            strides: &st8,
            offset: 0,
            dtype: dt,
        };
        for p in 1..=3usize {
            let c = read_float_buf(&run_special_multigammaln(vmc, p).expect("cpu mg"), dt);
            let g = read_float_buf(&run_special_multigammaln(vmg, p).expect("gpu mg"), dt);
            for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                assert_close(gv, cv, rtol, atol, &format!("igpu mg({p},{dt})[{i}]"));
            }
        }
    }

    // 3. All 5 binary ops (dense + broadcast + rank-7 broadcast)
    let sa = Shape::new(&[2, 1]);
    let sb = Shape::new(&[1, 3]);
    let sta = Strides::contiguous(&sa);
    let stb = Strides::contiguous(&sb);
    let a_vals = [2.0, 5.0];
    let b_vals = [0.5, 1.5, 8.0];
    for op in [
        SpecialBinaryOp::Xlogy,
        SpecialBinaryOp::Xlog1py,
        SpecialBinaryOp::Gammainc,
        SpecialBinaryOp::Gammaincc,
        SpecialBinaryOp::Zeta,
    ] {
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let (rtol, atol) = match dt {
                DType::F32 => (2e-5, 2e-5),
                DType::F16 => (2e-2, 2e-2),
                DType::BF16 => (3e-2, 3e-2),
                _ => (1e-5, 1e-5),
            };
            let ac = make_float_buf(Device::Cpu, &a_vals, dt);
            let bc = make_float_buf(Device::Cpu, &b_vals, dt);
            let ag = make_float_buf(Device::Igpu, &a_vals, dt);
            let bg = make_float_buf(Device::Igpu, &b_vals, dt);
            let vac = TensorView {
                buf: &ac,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: dt,
            };
            let vbc = TensorView {
                buf: &bc,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: dt,
            };
            let vag = TensorView {
                buf: &ag,
                shape: &sa,
                strides: &sta,
                offset: 0,
                dtype: dt,
            };
            let vbg = TensorView {
                buf: &bg,
                shape: &sb,
                strides: &stb,
                offset: 0,
                dtype: dt,
            };
            let (sc, oc) = run_special_binary(op, vac, vbc).expect("cpu bin");
            let (sg, og) = run_special_binary(op, vag, vbg).expect("gpu bin");
            assert_eq!(sc, sg);
            let cv = read_float_buf(&oc, dt);
            let gv = read_float_buf(&og, dt);
            for (i, (&c, &g)) in cv.iter().zip(gv.iter()).enumerate() {
                assert_close(g, c, rtol, atol, &format!("igpu {op:?}({dt})[{i}]"));
            }
        }
    }

    // Rank-7 broadcast test on iGPU
    let sr7a = Shape::new(&[2, 1, 1, 1, 1, 1, 2]);
    let sr7b = Shape::new(&[1, 1, 1, 1, 1, 2, 1]);
    let str7a = Strides::contiguous(&sr7a);
    let str7b = Strides::contiguous(&sr7b);
    let r7ac = make_float_buf(Device::Cpu, &[1.5, 2.5, 3.0, 4.0], DType::F32);
    let r7bc = make_float_buf(Device::Cpu, &[0.5, 2.0], DType::F32);
    let r7ag = make_float_buf(Device::Igpu, &[1.5, 2.5, 3.0, 4.0], DType::F32);
    let r7bg = make_float_buf(Device::Igpu, &[0.5, 2.0], DType::F32);
    let (r7s_c, r7o_c) = run_special_binary(
        SpecialBinaryOp::Gammainc,
        TensorView {
            buf: &r7ac,
            shape: &sr7a,
            strides: &str7a,
            offset: 0,
            dtype: DType::F32,
        },
        TensorView {
            buf: &r7bc,
            shape: &sr7b,
            strides: &str7b,
            offset: 0,
            dtype: DType::F32,
        },
    )
    .expect("cpu r7");
    let (r7s_g, r7o_g) = run_special_binary(
        SpecialBinaryOp::Gammainc,
        TensorView {
            buf: &r7ag,
            shape: &sr7a,
            strides: &str7a,
            offset: 0,
            dtype: DType::F32,
        },
        TensorView {
            buf: &r7bg,
            shape: &sr7b,
            strides: &str7b,
            offset: 0,
            dtype: DType::F32,
        },
    )
    .expect("gpu r7");
    assert_eq!(r7s_c, r7s_g);
    for (i, (&c, &g)) in read_float_buf(&r7o_c, DType::F32)
        .iter()
        .zip(read_float_buf(&r7o_g, DType::F32).iter())
        .enumerate()
    {
        assert_close(g, c, 2e-5, 2e-5, &format!("igpu rank7 gammainc[{i}]"));
    }

    // 4. All 6 orthogonal polynomials (forward + derivative) across I32/I64/I8/U8 and F32/F16/BF16
    let ox = [-1.0, -0.5, 0.0, 0.5, 1.0];
    let on = [0i64, 1, 2, 3, 4];
    let sx = Shape::new(&[5, 1]);
    let sn = Shape::new(&[1, 5]);
    let stx = Strides::contiguous(&sx);
    let stn = Strides::contiguous(&sn);
    for kind in [
        OrthoPolyKind::ChebyshevT,
        OrthoPolyKind::ChebyshevU,
        OrthoPolyKind::HermiteH,
        OrthoPolyKind::HermiteHe,
        OrthoPolyKind::LaguerreL,
        OrthoPolyKind::LegendreP,
    ] {
        for deriv in [false, true] {
            for int_dt in [DType::I32, DType::I64, DType::I8, DType::U8] {
                let xc = make_float_buf(Device::Cpu, &ox, DType::F32);
                let xg = make_float_buf(Device::Igpu, &ox, DType::F32);
                let nc = make_int_buf(Device::Cpu, &on, int_dt);
                let ng = make_int_buf(Device::Igpu, &on, int_dt);
                let (sc, oc) = run_special_ortho_poly(
                    kind,
                    TensorView {
                        buf: &xc,
                        shape: &sx,
                        strides: &stx,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &nc,
                        shape: &sn,
                        strides: &stn,
                        offset: 0,
                        dtype: int_dt,
                    },
                    deriv,
                )
                .expect("cpu ortho");
                let (sg, og) = run_special_ortho_poly(
                    kind,
                    TensorView {
                        buf: &xg,
                        shape: &sx,
                        strides: &stx,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &ng,
                        shape: &sn,
                        strides: &stn,
                        offset: 0,
                        dtype: int_dt,
                    },
                    deriv,
                )
                .expect("gpu ortho");
                assert_eq!(sc, sg);
                for (i, (&c, &g)) in read_float_buf(&oc, DType::F32)
                    .iter()
                    .zip(read_float_buf(&og, DType::F32).iter())
                    .enumerate()
                {
                    assert_close(
                        g,
                        c,
                        1e-4,
                        1e-4,
                        &format!("igpu {kind:?}(deriv={deriv},{int_dt})[{i}]"),
                    );
                }
            }
        }
    }

    // F16 & BF16 orthogonal polynomial parity on iGPU
    for dt in [DType::F16, DType::BF16] {
        let xc = make_float_buf(Device::Cpu, &ox, dt);
        let xg = make_float_buf(Device::Igpu, &ox, dt);
        let nc = make_int_buf(Device::Cpu, &on, DType::I32);
        let ng = make_int_buf(Device::Igpu, &on, DType::I32);
        for kind in [OrthoPolyKind::ChebyshevT, OrthoPolyKind::LegendreP] {
            for deriv in [false, true] {
                let (_, oc) = run_special_ortho_poly(
                    kind,
                    TensorView {
                        buf: &xc,
                        shape: &sx,
                        strides: &stx,
                        offset: 0,
                        dtype: dt,
                    },
                    TensorView {
                        buf: &nc,
                        shape: &sn,
                        strides: &stn,
                        offset: 0,
                        dtype: DType::I32,
                    },
                    deriv,
                )
                .expect("cpu ortho half");
                let (_, og) = run_special_ortho_poly(
                    kind,
                    TensorView {
                        buf: &xg,
                        shape: &sx,
                        strides: &stx,
                        offset: 0,
                        dtype: dt,
                    },
                    TensorView {
                        buf: &ng,
                        shape: &sn,
                        strides: &stn,
                        offset: 0,
                        dtype: DType::I32,
                    },
                    deriv,
                )
                .expect("gpu ortho half");
                for (i, (&c, &g)) in read_float_buf(&oc, dt)
                    .iter()
                    .zip(read_float_buf(&og, dt).iter())
                    .enumerate()
                {
                    assert_close(
                        g,
                        c,
                        3e-2,
                        3e-2,
                        &format!("igpu {kind:?}({dt},{deriv})[{i}]"),
                    );
                }
            }
        }
    }

    // Negative degree returns 0.0 elementwise on iGPU (all 6 kinds, deriv=false/true) without CPU fallback
    let xg = make_float_buf(Device::Igpu, &[0.5, -0.75, 1.25], DType::F32);
    let ng_neg = make_int_buf(Device::Igpu, &[-1, -3, 0], DType::I32);
    let s3_neg = Shape::new(&[3]);
    let st3_neg = Strides::contiguous(&s3_neg);
    for kind in [
        OrthoPolyKind::ChebyshevT,
        OrthoPolyKind::ChebyshevU,
        OrthoPolyKind::HermiteH,
        OrthoPolyKind::HermiteHe,
        OrthoPolyKind::LaguerreL,
        OrthoPolyKind::LegendreP,
    ] {
        for deriv in [false, true] {
            let (_, out_neg) = run_special_ortho_poly(
                kind,
                TensorView {
                    buf: &xg,
                    shape: &s3_neg,
                    strides: &st3_neg,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &ng_neg,
                    shape: &s3_neg,
                    strides: &st3_neg,
                    offset: 0,
                    dtype: DType::I32,
                },
                deriv,
            )
            .expect("igpu negative n returns 0.0");
            let vals = read_float_buf(&out_neg, DType::F32);
            assert_eq!(vals[0], 0.0, "igpu {kind:?}(n=-1,deriv={deriv})");
            assert_eq!(vals[1], 0.0, "igpu {kind:?}(n=-3,deriv={deriv})");
            assert_eq!(
                vals[2],
                if deriv { 0.0 } else { 1.0 },
                "igpu {kind:?}(n=0,deriv={deriv})"
            );
        }
    }

    // Large-n Hermite overflow guard + I64 n > i32::MAX on iGPU (zero fallback, instant)
    let ng_big = make_int_buf(Device::Igpu, &[200, 1000, 3_000_000_000_i64], DType::I64);
    for kind in [OrthoPolyKind::HermiteH, OrthoPolyKind::HermiteHe] {
        for deriv in [false, true] {
            let (_, out_big) = run_special_ortho_poly(
                kind,
                TensorView {
                    buf: &xg,
                    shape: &s3_neg,
                    strides: &st3_neg,
                    offset: 0,
                    dtype: DType::F32,
                },
                TensorView {
                    buf: &ng_big,
                    shape: &s3_neg,
                    strides: &st3_neg,
                    offset: 0,
                    dtype: DType::I64,
                },
                deriv,
            )
            .expect("igpu large-n hermite");
            let vals = read_float_buf(&out_big, DType::F32);
            for (idx, &v) in vals.iter().enumerate() {
                assert!(
                    v.is_nan(),
                    "igpu {kind:?}(deriv={deriv})[{idx}] large n must return NaN, got {v}"
                );
            }
        }
    }

    // A10-A M1/M2 live iGPU parity: gammainc/gammaincc boundaries + Temme (1e6, 1e6), zeta domain
    let ga_vals = [0.0, 0.0, 0.0, -1.0, 1.0e6];
    let gx_vals = [1.0, f64::INFINITY, 0.0, 1.0, 1.0e6];
    let s5 = Shape::new(&[5]);
    let st5 = Strides::contiguous(&s5);
    let ga_g = make_float_buf(Device::Igpu, &ga_vals, DType::F32);
    let gx_g = make_float_buf(Device::Igpu, &gx_vals, DType::F32);
    let vga = TensorView {
        buf: &ga_g,
        shape: &s5,
        strides: &st5,
        offset: 0,
        dtype: DType::F32,
    };
    let vgx = TensorView {
        buf: &gx_g,
        shape: &s5,
        strides: &st5,
        offset: 0,
        dtype: DType::F32,
    };
    let (_, g_inc) = run_special_binary(SpecialBinaryOp::Gammainc, vga, vgx).expect("igpu P");
    let (_, g_incc) = run_special_binary(SpecialBinaryOp::Gammaincc, vga, vgx).expect("igpu Q");
    let p_vals = read_float_buf(&g_inc, DType::F32);
    let q_vals = read_float_buf(&g_incc, DType::F32);
    assert_close(p_vals[0], 1.0, 0.0, 0.0, "igpu P(0,1)");
    assert_close(q_vals[0], 0.0, 0.0, 0.0, "igpu Q(0,1)");
    assert_close(p_vals[1], 1.0, 0.0, 0.0, "igpu P(0,+inf)");
    assert_close(q_vals[1], 0.0, 0.0, 0.0, "igpu Q(0,+inf)");
    assert!(p_vals[2].is_nan(), "igpu P(0,0) must be NaN");
    assert!(q_vals[2].is_nan(), "igpu Q(0,0) must be NaN");
    assert!(p_vals[3].is_nan(), "igpu P(-1,1) must be NaN");
    assert!(q_vals[3].is_nan(), "igpu Q(-1,1) must be NaN");
    assert_close(p_vals[4], 0.500_132_98, 1e-5, 1e-5, "igpu P(1e6,1e6)");
    assert_close(q_vals[4], 0.499_867_02, 1e-5, 1e-5, "igpu Q(1e6,1e6)");

    let zx_vals = [1.0, 2.0, 2.0, 2.0, 2.5, 2.0];
    let zq_vals = [f64::INFINITY, 0.0, -1.0, -0.5, -0.5, -200.5];
    let s6 = Shape::new(&[6]);
    let st6 = Strides::contiguous(&s6);
    let zx_g = make_float_buf(Device::Igpu, &zx_vals, DType::F32);
    let zq_g = make_float_buf(Device::Igpu, &zq_vals, DType::F32);
    let (_, z_out) = run_special_binary(
        SpecialBinaryOp::Zeta,
        TensorView {
            buf: &zx_g,
            shape: &s6,
            strides: &st6,
            offset: 0,
            dtype: DType::F32,
        },
        TensorView {
            buf: &zq_g,
            shape: &s6,
            strides: &st6,
            offset: 0,
            dtype: DType::F32,
        },
    )
    .expect("igpu zeta domain");
    let z_vals = read_float_buf(&z_out, DType::F32);
    assert_close(z_vals[0], f64::INFINITY, 0.0, 0.0, "igpu zeta(1,+inf)");
    assert_close(z_vals[1], f64::INFINITY, 0.0, 0.0, "igpu zeta(2,0)");
    assert_close(z_vals[2], f64::INFINITY, 0.0, 0.0, "igpu zeta(2,-1)");
    assert_close(
        z_vals[3],
        4.0 + 0.5 * std::f64::consts::PI * std::f64::consts::PI,
        1e-5,
        1e-5,
        "igpu zeta(2,-0.5)",
    );
    assert!(z_vals[4].is_nan(), "igpu zeta(2.5,-0.5) must be NaN");
    assert_close(
        z_vals[5],
        zeta_f64(2.0, -200.5),
        1e-5,
        1e-5,
        "igpu zeta(2,-200.5)",
    );

    // Strided non-contiguous view on iGPU
    let raw_g = make_float_buf(Device::Igpu, &[99.0, 0.5, 99.0, 1.5, 99.0, 2.5], DType::F32);
    let raw_c = make_float_buf(Device::Cpu, &[99.0, 0.5, 99.0, 1.5, 99.0, 2.5], DType::F32);
    let s3 = Shape::new(&[3]);
    let st_skip = Strides::new(&[2]);
    let vc_str = TensorView {
        buf: &raw_c,
        shape: &s3,
        strides: &st_skip,
        offset: 1,
        dtype: DType::F32,
    };
    let vg_str = TensorView {
        buf: &raw_g,
        shape: &s3,
        strides: &st_skip,
        offset: 1,
        dtype: DType::F32,
    };
    let sc_out = read_float_buf(
        &run_special_unary(SpecialUnaryOp::BesselJ0, vc_str).expect("cpu str"),
        DType::F32,
    );
    let sg_out = read_float_buf(
        &run_special_unary(SpecialUnaryOp::BesselJ0, vg_str).expect("gpu str"),
        DType::F32,
    );
    for (i, (&c, &g)) in sc_out.iter().zip(sg_out.iter()).enumerate() {
        assert_close(g, c, 2e-5, 2e-5, &format!("igpu strided j0[{i}]"));
    }

    let fb_after = crate::execution_stats().cpu_fallback_ops;
    let igpu_after = crate::execution_stats().igpu_ops;
    assert_eq!(
        fb_after - fb_before,
        0,
        "all iGPU F32/F16/BF16 special ops must have ZERO CPU fallbacks"
    );
    assert!(igpu_after > igpu_before + 100);
}
