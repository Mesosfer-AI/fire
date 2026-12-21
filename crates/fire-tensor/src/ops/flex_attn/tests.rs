use fire_types::{DType, Device, Generator};

use super::conv_tbc_frac_pool::generate_random_samples_tensor;
use super::*;
use crate::tensor::Tensor;

#[test]
fn sobol_engine_matches_pytorch_bit_for_bit_up_to_dim_1111() {
    // Exact PyTorch docstring example: SobolEngine(dimension=5).draw(3)
    let mut eng5 = SobolEngine::new(5, false, None).expect("sobol5");
    let pts3 = eng5.draw(3, DType::F32, Device::Cpu).expect("draw3");
    assert_eq!(pts3.dims(), &[3, 5]);
    assert_eq!(eng5.num_generated(), 3);
    let expected_3: Vec<f32> = vec![
        0.0, 0.0, 0.0, 0.0, 0.0, // pt 0
        0.5, 0.5, 0.5, 0.5, 0.5, // pt 1
        0.75, 0.25, 0.25, 0.25, 0.75, // pt 2
    ];
    assert_eq!(pts3.to_f32_vec().expect("f32"), expected_3);

    // Verify fast_forward + draw equals sequential draw
    let mut eng_ff = SobolEngine::new(5, false, None).expect("sobol5_ff");
    eng_ff.fast_forward(3).expect("ff");
    let next_ff = eng_ff.draw(5, DType::F64, Device::Cpu).expect("draw_ff");
    let next_seq = eng5.draw(5, DType::F64, Device::Cpu).expect("draw_seq");
    assert_eq!(
        next_ff.to_f64_vec().expect("ff64"),
        next_seq.to_f64_vec().expect("seq64")
    );

    // Exact PyTorch 2.14.1 oracle points at dim = 1111 (rows 15, 37, 63)
    let mut eng_max = SobolEngine::new(1111, false, None).expect("sobol1111");
    let pts64 = eng_max
        .draw_base2(6, DType::F64, Device::Cpu)
        .expect("draw_base2");
    assert_eq!(pts64.dims(), &[64, 1111]);
    let flat = pts64.to_f64_vec().expect("f64");
    let cols = [0usize, 1, 2, 10, 100, 500, 1110];
    let ref_15 = [0.0625, 0.9375, 0.5625, 0.0625, 0.4375, 0.0625, 0.9375];
    let ref_37 = [
        0.921875, 0.640625, 0.578125, 0.015625, 0.359375, 0.171875, 0.984375,
    ];
    let ref_63 = [
        0.015625, 0.796875, 0.359375, 0.421875, 0.578125, 0.640625, 0.015625,
    ];
    for (k, &c) in cols.iter().enumerate() {
        assert_eq!(flat[15 * 1111 + c], ref_15[k]);
        assert_eq!(flat[37 * 1111 + c], ref_37[k]);
        assert_eq!(flat[63 * 1111 + c], ref_63[k]);
    }

    // Scrambling determinism + reset
    let mut s1 = SobolEngine::new(8, true, Some(42)).expect("s1");
    let mut s2 = SobolEngine::new(8, true, Some(42)).expect("s2");
    let a = s1.draw(16, DType::F64, Device::Cpu).expect("a");
    let b = s2.draw(16, DType::F64, Device::Cpu).expect("b");
    assert_eq!(a.to_f64_vec().expect("a"), b.to_f64_vec().expect("b"));
    s1.reset();
    assert_eq!(s1.num_generated(), 0);
    let a2 = s1.draw(16, DType::F64, Device::Cpu).expect("a2");
    assert_eq!(a.to_f64_vec().expect("a"), a2.to_f64_vec().expect("a2"));
}

#[test]
fn flex_attention_autograd_and_block_mask_parity() {
    let q = Tensor::from_f64(
        &[0.4, -0.2, 0.7, 0.1, -0.5, 0.3, 0.2, 0.8],
        &[1, 1, 4, 2],
        Device::Cpu,
    )
    .expect("q")
    .with_requires_grad(true);
    let k = Tensor::from_f64(
        &[0.1, 0.5, -0.3, 0.4, 0.6, -0.1, 0.2, 0.2],
        &[1, 1, 4, 2],
        Device::Cpu,
    )
    .expect("k")
    .with_requires_grad(true);
    let v = Tensor::from_f64(
        &[1.0, 2.0, -1.0, 0.5, 0.3, -0.7, 0.9, 1.1],
        &[1, 1, 4, 2],
        Device::Cpu,
    )
    .expect("v")
    .with_requires_grad(true);

    // Causal via FlexScoreMod::Causal vs Causal via create_block_mask with block_size=(2, 2)
    let out_sm = flex_attention(&q, &k, &v, Some(&FlexScoreMod::Causal), None, None, false)
        .expect("flex causal");
    let bm =
        create_block_mask(|_b, _h, qi, kj| kj <= qi, 1, 1, 4, 4, (2, 2), Device::Cpu).expect("bm");
    let out_bm = flex_attention(&q, &k, &v, None, Some(&bm), None, false).expect("flex bm");
    let a = out_sm.to_f64_vec().expect("a");
    let b = out_bm.to_f64_vec().expect("b");
    for (x, y) in a.iter().zip(&b) {
        assert!((x - y).abs() < 1e-12, "causal mismatch: {x} vs {y}");
    }

    // Autograd backward on BiasTensor
    let bias = Tensor::from_f64(&[0.1, -0.2, 0.3, -0.1], &[1, 1, 1, 4], Device::Cpu)
        .expect("bias")
        .with_requires_grad(true);
    let out = flex_attention(
        &q,
        &k,
        &v,
        Some(&FlexScoreMod::BiasTensor { bias: bias.clone() }),
        Some(&bm),
        None,
        false,
    )
    .expect("flex bias");
    out.sum_dims(&[], false)
        .expect("sum")
        .backward()
        .expect("bwd");
    assert!(q.grad().is_some());
    assert!(k.grad().is_some());
    assert!(v.grad().is_some());
    assert_eq!(bias.grad().expect("dbias").dims(), &[1, 1, 1, 4]);
}

#[test]
fn conv_tbc_fmp_threshold_rrelu_binomial_poisson_smoke() {
    // conv_tbc matches PyTorch 2.14.1 oracle
    let inp_vals: Vec<f64> = (0..24).map(|i| (i as f64) * 0.1 - 1.0).collect();
    let wt_vals: Vec<f64> = (0..18).map(|i| ((i as f64) * 0.3).sin()).collect();
    let inp = Tensor::from_f64(&inp_vals, &[4, 2, 3], Device::Cpu)
        .expect("inp")
        .with_requires_grad(true);
    let wt = Tensor::from_f64(&wt_vals, &[3, 3, 2], Device::Cpu)
        .expect("wt")
        .with_requires_grad(true);
    let bs = Tensor::from_f64(&[0.25, -0.5], &[2], Device::Cpu)
        .expect("bs")
        .with_requires_grad(true);
    let y = conv_tbc(&inp, &wt, &bs, 1).expect("conv_tbc");
    let yv = y.to_f64_vec().expect("yv");
    let expected = [
        -0.806946669,
        -0.8681262681,
        -0.9628956705,
        -1.30560649,
        -2.3726541669,
        -3.5415971266,
    ];
    for (a, b) in yv.iter().take(6).zip(&expected) {
        assert!((a - b).abs() < 1e-8, "conv_tbc mismatch: {a} vs {b}");
    }
    y.sum_dims(&[], false)
        .expect("sum")
        .backward()
        .expect("bwd");
    assert!(inp.grad().is_some() && wt.grad().is_some() && bs.grad().is_some());

    // fractional_max_pool2d & 3d match PyTorch 2.14.1 oracle
    let x2 = Tensor::from_f32(
        &(0..25).map(|i| i as f32).collect::<Vec<_>>(),
        &[1, 1, 5, 5],
        Device::Cpu,
    )
    .expect("x2")
    .with_requires_grad(true);
    let rs2 = Tensor::from_f32(&[0.25, 0.75], &[1, 1, 2], Device::Cpu).expect("rs2");
    let (o2, i2) =
        fractional_max_pool2d_with_indices(&x2, [2, 2], [3, 3], Some(&rs2), None).expect("fmp2d");
    assert_eq!(
        o2.to_f32_vec().expect("o2"),
        vec![6.0, 7.0, 9.0, 11.0, 12.0, 14.0, 21.0, 22.0, 24.0]
    );
    assert_eq!(
        i2.to_i64_vec().expect("i2"),
        vec![6, 7, 9, 11, 12, 14, 21, 22, 24]
    );
    o2.sum_dims(&[], false)
        .expect("sum2")
        .backward()
        .expect("bwd2");
    assert_eq!(
        x2.grad()
            .expect("g2")
            .to_f32_vec()
            .expect("g2v")
            .iter()
            .sum::<f32>(),
        9.0
    );

    let x3 = Tensor::from_f32(
        &(0..64).map(|i| i as f32).collect::<Vec<_>>(),
        &[1, 1, 4, 4, 4],
        Device::Cpu,
    )
    .expect("x3");
    let rs3 = Tensor::from_f32(&[0.2, 0.5, 0.8], &[1, 1, 3], Device::Cpu).expect("rs3");
    let (o3, i3) = fractional_max_pool3d_with_indices(&x3, [2, 2, 2], [2, 2, 2], Some(&rs3), None)
        .expect("fmp3d");
    assert_eq!(
        o3.to_f32_vec().expect("o3"),
        vec![21.0, 23.0, 29.0, 31.0, 53.0, 55.0, 61.0, 63.0]
    );
    assert_eq!(
        i3.to_i64_vec().expect("i3"),
        vec![21, 23, 29, 31, 53, 55, 61, 63]
    );

    // threshold & threshold_ + rrelu & rrelu_
    let t_in = Tensor::from_f32(&[-1.0, 0.0, 0.5, 2.0], &[4], Device::Cpu)
        .expect("t_in")
        .with_requires_grad(true);
    let t_out = threshold(&t_in, 0.25, -5.0).expect("thresh");
    assert_eq!(t_out.to_f32_vec().expect("tv"), vec![-5.0, -5.0, 0.5, 2.0]);
    t_out
        .sum_dims(&[], false)
        .expect("ts")
        .backward()
        .expect("tb");
    assert_eq!(
        t_in.grad().expect("tg").to_f32_vec().expect("tgv"),
        vec![0.0, 0.0, 1.0, 1.0]
    );

    let mut gen = Generator::new(123);
    let r_in = Tensor::from_f32(&[-2.0, 0.0, 3.0], &[3], Device::Cpu).expect("r_in");
    rrelu_(&r_in, 0.1, 0.3, false, Some(&mut gen)).expect("rrelu_");
    let rv = r_in.to_f32_vec().expect("rv");
    assert!((rv[0] - (-0.4)).abs() < 1e-6);
    assert_eq!(rv[1], 0.0);
    assert_eq!(rv[2], 3.0);

    // binomial & poisson statistical sanity
    let cnt = Tensor::full(&[2000], 20.0, Device::Cpu).expect("cnt");
    let prb = Tensor::full(&[1], 0.3, Device::Cpu).expect("prb");
    let b_s = binomial(&cnt, &prb, Some(&mut gen)).expect("binom");
    let b_mean: f32 = b_s.to_f32_vec().expect("bv").iter().sum::<f32>() / 2000.0;
    assert!(
        (b_mean - 6.0).abs() < 0.3,
        "binomial mean {b_mean} far from 6.0"
    );

    let lam = Tensor::full(&[2000], 12.0, Device::Cpu).expect("lam");
    let p_s = poisson(&lam, Some(&mut gen)).expect("pois");
    let p_mean: f32 = p_s.to_f32_vec().expect("pv").iter().sum::<f32>() / 2000.0;
    assert!(
        (p_mean - 12.0).abs() < 0.4,
        "poisson mean {p_mean} far from 12.0"
    );
}

#[test]
fn wave14_remediation_edge_cases() {
    // 1. flex_attention rejects mismatched block_mask shape before to_dense
    let q = Tensor::zeros(&[2, 2, 4, 4], DType::F32, Device::Cpu).expect("q");
    let k = Tensor::zeros(&[2, 2, 4, 4], DType::F32, Device::Cpu).expect("k");
    let v = Tensor::zeros(&[2, 2, 4, 4], DType::F32, Device::Cpu).expect("v");
    let bad_bm =
        create_block_mask(|_, _, _, _| true, 2, 2, 8, 4, (2, 2), Device::Cpu).expect("bad_bm");
    assert!(
        flex_attention(&q, &k, &v, None, Some(&bad_bm), None, false).is_err(),
        "mismatched block_mask q_len must return ShapeMismatch"
    );

    // 2. empty F64 flex_attention returns F64 LSE
    let q0 = Tensor::zeros(&[1, 2, 0, 4], DType::F64, Device::Cpu).expect("q0");
    let k0 = Tensor::zeros(&[1, 2, 4, 4], DType::F64, Device::Cpu).expect("k0");
    let v0 = Tensor::zeros(&[1, 2, 4, 4], DType::F64, Device::Cpu).expect("v0");
    let (_o0, lse0) =
        flex_attention_with_lse(&q0, &k0, &v0, None, None, None, false).expect("empty f64");
    assert_eq!(lse0.dtype(), DType::F64);

    // 3. generate_random_samples_tensor never rounds to 1.0 across low-precision float dtypes
    let mut rng = Generator::new(999);
    for dt in [
        DType::F64,
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F8E4M3Fn,
        DType::F8E5M2,
    ] {
        let rs =
            generate_random_samples_tensor(&[512], dt, Device::Cpu, Some(&mut rng)).expect("rs");
        let vals = rs.to_f64_vec().expect("rs vals");
        assert!(
            vals.iter()
                .all(|&x| x.is_finite() && (0.0..1.0).contains(&x)),
            "random samples for {dt} must stay strictly in [0, 1)"
        );
    }

    // 4. threshold exact f64 precision & NaN propagation (fwd, bwd, create_graph=true)
    let t_exact = 1.0f64 + 1e-12;
    let v_exact = -3.0f64 - 1e-12;
    let x64 = Tensor::from_f64(&[1.0, t_exact, 1.0 + 2e-12, f64::NAN], &[4], Device::Cpu)
        .expect("x64")
        .with_requires_grad(true);
    let y64 = threshold(&x64, t_exact, v_exact).expect("thresh f64");
    let yv = y64.to_f64_vec().expect("yv");
    assert_eq!(yv[0], v_exact);
    assert_eq!(yv[1], v_exact);
    assert_eq!(yv[2], 1.0 + 2e-12);
    assert!(yv[3].is_nan());

    let go = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu).expect("go");
    let g1 = crate::autograd::grad(
        &[&y64],
        &[&x64],
        Some(std::slice::from_ref(&go)),
        true,
        false,
    )
    .expect("bwd1");
    assert_eq!(
        g1[0].as_ref().expect("g1").to_f64_vec().expect("g1v"),
        vec![0.0, 0.0, 30.0, 40.0]
    );
    let g2 = crate::autograd::grad(&[&y64], &[&x64], Some(&[go]), false, true).expect("bwd2");
    assert_eq!(
        g2[0].as_ref().expect("g2").to_f64_vec().expect("g2v"),
        vec![0.0, 0.0, 30.0, 40.0]
    );

    // 5. rrelu backward NaN parity between create_graph=false and create_graph=true
    let rx = Tensor::from_f64(&[-1.0, 0.0, 2.0, f64::NAN], &[4], Device::Cpu)
        .expect("rx")
        .with_requires_grad(true);
    let ry = rrelu(&rx, 0.25, 0.25, false, None).expect("rrelu");
    let rgo = Tensor::from_f64(&[2.0, 4.0, 6.0, 8.0], &[4], Device::Cpu).expect("rgo");
    let rg_no = crate::autograd::grad(
        &[&ry],
        &[&rx],
        Some(std::slice::from_ref(&rgo)),
        true,
        false,
    )
    .expect("rrelu bwd1");
    let rg_cg =
        crate::autograd::grad(&[&ry], &[&rx], Some(&[rgo]), false, true).expect("rrelu bwd2");
    let rg_no_v = rg_no[0]
        .as_ref()
        .expect("rg_no")
        .to_f64_vec()
        .expect("rg_nov");
    let rg_cg_v = rg_cg[0]
        .as_ref()
        .expect("rg_cg")
        .to_f64_vec()
        .expect("rg_cgv");
    assert_eq!(rg_no_v, rg_cg_v);
    assert_eq!(rg_no_v, vec![0.5, 1.0, 6.0, 2.0]);

    // 6. binomial huge count >= 2^64 and pf == 0.0 / 1.0
    let c_big = Tensor::from_f64(&[1e25, 1e25, 1e25], &[3], Device::Cpu).expect("c_big");
    let p_edge = Tensor::from_f64(&[0.0, 1.0, 0.5], &[3], Device::Cpu).expect("p_edge");
    let b_big = binomial(&c_big, &p_edge, Some(&mut rng))
        .expect("binomial big")
        .to_f64_vec()
        .expect("b_big");
    assert_eq!(b_big[0], 0.0);
    assert_eq!(b_big[1], 1e25);
    assert!(b_big[2].is_finite() && (b_big[2] - 5e24).abs() < 1e16);

    // 7. poisson huge rate >= 1e12 & 1e300 stays finite and accurate
    let r_big = Tensor::from_f64(&[1e12, 1e20, 1e300], &[3], Device::Cpu).expect("r_big");
    let p_big = poisson(&r_big, Some(&mut rng))
        .expect("poisson big")
        .to_f64_vec()
        .expect("p_big");
    assert!(p_big.iter().all(|v| v.is_finite() && *v >= 0.0));
    assert!((p_big[0] - 1e12).abs() < 1e8);
    assert!((p_big[1] - 1e20).abs() < 1e13);
}
