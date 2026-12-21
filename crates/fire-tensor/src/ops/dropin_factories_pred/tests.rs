use std::sync::Mutex;

use fire_types::{DType, Device, FireError, Generator};

use crate::tensor::Tensor;

static RNG_TEST_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn rng_state_tensor_roundtrip_and_validation() {
    let _guard = RNG_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let saved_before = fire_types::get_rng_state_bytes();

    fire_types::manual_seed(77);
    let st = Tensor::get_rng_state().expect("get_rng_state");
    assert_eq!(st.dims(), &[16]);
    assert_eq!(st.dtype(), DType::U8);
    assert_eq!(st.device(), Device::Cpu);

    let a = Tensor::randperm(12, None, DType::I64, Device::Cpu).expect("randperm 1");
    assert!(Tensor::set_rng_state(&st).is_ok());
    let b = Tensor::randperm(12, None, DType::I64, Device::Cpu).expect("randperm 2");
    assert!(a.tensor_equal(&b).expect("equal"));

    let wrong_dtype = Tensor::zeros(&[16], DType::I32, Device::Cpu).expect("wrong dtype");
    assert!(matches!(
        Tensor::set_rng_state(&wrong_dtype),
        Err(FireError::DTypeMismatch(_))
    ));
    let wrong_len = Tensor::zeros(&[8], DType::U8, Device::Cpu).expect("wrong len");
    assert!(matches!(
        Tensor::set_rng_state(&wrong_len),
        Err(FireError::InvalidArgument(_))
    ));
    let meta_state = Tensor::zeros(&[16], DType::U8, Device::Meta).expect("meta state");
    assert!(matches!(
        Tensor::set_rng_state(&meta_state),
        Err(FireError::InvalidArgument(_))
    ));

    let _ = fire_types::set_rng_state_bytes(&saved_before);
}

#[test]
fn eye_rectangular_zero_all_dtypes_and_meta() {
    let e3 = Tensor::eye(3, None, DType::F32, Device::Cpu).expect("eye 3x3");
    assert_eq!(e3.dims(), &[3, 3]);
    assert_eq!(
        e3.to_f32_vec().expect("f32"),
        vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    );

    let e24 = Tensor::eye(2, Some(4), DType::I64, Device::Cpu).expect("eye 2x4");
    assert_eq!(e24.dims(), &[2, 4]);
    assert_eq!(e24.to_i64_vec().expect("i64"), vec![1, 0, 0, 0, 0, 1, 0, 0]);

    let eb = Tensor::eye(2, Some(2), DType::Bool, Device::Cpu).expect("eye bool");
    assert_eq!(
        eb.to_bool_vec().expect("bool"),
        vec![true, false, false, true]
    );

    let e0 = Tensor::eye(0, Some(3), DType::F32, Device::Cpu).expect("eye 0x3");
    assert_eq!(e0.dims(), &[0, 3]);
    assert_eq!(e0.numel(), 0);

    let em = Tensor::eye(4, Some(5), DType::BF16, Device::Meta).expect("eye meta");
    assert_eq!(em.dims(), &[4, 5]);
    assert_eq!(em.device(), Device::Meta);
}

#[test]
fn randperm_and_rand_like_variants() {
    let mut g1 = Generator::new(101);
    let mut g2 = Generator::new(101);
    let p1 = Tensor::randperm(10, Some(&mut g1), DType::I64, Device::Cpu).expect("p1");
    let p2 = Tensor::randperm(10, Some(&mut g2), DType::I64, Device::Cpu).expect("p2");
    assert!(p1.tensor_equal(&p2).expect("det perm"));
    let mut sorted = p1.to_i64_vec().expect("vals");
    sorted.sort_unstable();
    assert_eq!(sorted, (0..10).collect::<Vec<i64>>());

    let pm = Tensor::randperm(8, None, DType::F32, Device::Meta).expect("meta perm");
    assert_eq!(pm.dims(), &[8]);
    assert_eq!(pm.device(), Device::Meta);
    assert!(matches!(
        Tensor::randperm(300, None, DType::U8, Device::Cpu),
        Err(FireError::InvalidArgument(_))
    ));

    let template = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu).expect("template");
    let mut g3 = Generator::new(55);
    let r = template
        .rand_like(Some(DType::F64), None, Some(&mut g3))
        .expect("rand_like");
    assert_eq!(r.dims(), &[2, 3]);
    assert_eq!(r.dtype(), DType::F64);
    for v in r.to_f64_vec().expect("r vals") {
        assert!((0.0..1.0).contains(&v));
    }

    let rn = template
        .randn_like(None, None, Some(&mut g3))
        .expect("randn_like");
    assert_eq!(rn.dims(), &[2, 3]);
    assert_eq!(rn.dtype(), DType::F32);

    let ri = template
        .randint_like(-3, 7, Some(DType::I32), None, Some(&mut g3))
        .expect("randint_like");
    assert_eq!(ri.dtype(), DType::I32);
    for v in ri.to_i32_vec().expect("ri vals") {
        assert!((-3..7).contains(&v));
    }
}

#[test]
fn logspace_tril_triu_indices_and_unravel_index() {
    let ls0 = Tensor::logspace(0.0, 2.0, 0, 10.0, DType::F64, Device::Cpu).expect("ls0");
    assert_eq!(ls0.dims(), &[0]);

    let ls1 = Tensor::logspace(3.0, 5.0, 1, 2.0, DType::F64, Device::Cpu).expect("ls1");
    assert_eq!(ls1.to_f64_vec().expect("ls1 vals"), vec![8.0]);

    let ls3 = Tensor::logspace(0.0, 2.0, 3, 10.0, DType::F64, Device::Cpu).expect("ls3");
    let v3 = ls3.to_f64_vec().expect("ls3 vals");
    assert!((v3[0] - 1.0).abs() < 1e-12);
    assert!((v3[1] - 10.0).abs() < 1e-12);
    assert!((v3[2] - 100.0).abs() < 1e-12);

    let tl = Tensor::tril_indices(3, 3, 0, DType::I64, Device::Cpu).expect("tril");
    assert_eq!(tl.dims(), &[2, 6]);
    assert_eq!(
        tl.to_i64_vec().expect("tl vals"),
        vec![0, 1, 1, 2, 2, 2, 0, 0, 1, 0, 1, 2]
    );

    let tu = Tensor::triu_indices(3, 3, 1, DType::I64, Device::Cpu).expect("triu");
    assert_eq!(tu.dims(), &[2, 3]);
    assert_eq!(tu.to_i64_vec().expect("tu vals"), vec![0, 0, 1, 1, 2, 2]);

    let tu_meta = Tensor::triu_indices(4, 2, 0, DType::I64, Device::Meta).expect("meta triu");
    assert_eq!(tu_meta.dims(), &[2, 3]);

    let flat = Tensor::from_i64(&[22, 41, 37], &[3], Device::Cpu).expect("flat");
    let coords = flat.unravel_index(&[7, 6]).expect("unravel");
    assert_eq!(coords.len(), 2);
    assert_eq!(coords[0].to_i64_vec().expect("c0"), vec![3, 6, 6]);
    assert_eq!(coords[1].to_i64_vec().expect("c1"), vec![4, 5, 1]);

    assert!(matches!(
        flat.unravel_index(&[7, 0]),
        Err(FireError::InvalidArgument(_))
    ));
    let oob = Tensor::from_i64(&[42], &[1], Device::Cpu).expect("oob");
    assert!(matches!(
        oob.unravel_index(&[7, 6]),
        Err(FireError::OutOfBounds(_))
    ));
    let neg = Tensor::from_i64(&[-1], &[1], Device::Cpu).expect("neg");
    assert!(matches!(
        neg.unravel_index(&[7, 6]),
        Err(FireError::OutOfBounds(_))
    ));
}

#[test]
fn diag_embed_and_diagflat_forward_and_autograd() {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .expect("x")
        .with_requires_grad(true);
    let y = x.diag_embed(1, -2, -1).expect("diag_embed");
    assert_eq!(y.dims(), &[2, 3, 3]);
    let roundtrip = y.diagonal(1, -2, -1).expect("diag extract");
    assert_eq!(
        roundtrip.to_f32_vec().expect("rt"),
        vec![1.0, 2.0, 3.0, 4.0]
    );

    let weights = Tensor::arange(1.0, 19.0, 1.0, DType::F32, Device::Cpu)
        .expect("w")
        .reshape(&[2, 3, 3])
        .expect("reshape");
    y.backward_with_grad(weights.clone()).expect("backward");
    let gx = x.grad().expect("x.grad");
    let expected_gx = weights
        .diagonal(1, -2, -1)
        .expect("expected")
        .to_f32_vec()
        .expect("v");
    assert_eq!(gx.to_f32_vec().expect("gx"), expected_gx);

    assert!(matches!(
        x.diag_embed(0, 1, -2),
        Err(FireError::InvalidArgument(_))
    ));

    let x2 = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)
        .expect("x2")
        .with_requires_grad(true);
    let df = x2.diagflat(-1).expect("diagflat");
    assert_eq!(df.dims(), &[5, 5]);
    let df_g = Tensor::arange(1.0, 26.0, 1.0, DType::F32, Device::Cpu)
        .expect("df_g")
        .reshape(&[5, 5])
        .expect("df_g reshape");
    df.backward_with_grad(df_g.clone()).expect("df backward");
    let gx2 = x2.grad().expect("x2.grad");
    assert_eq!(gx2.dims(), &[2, 2]);
    assert_eq!(
        gx2.to_f32_vec().expect("gx2"),
        df_g.diagonal(-1, 0, 1)
            .expect("diag")
            .to_f32_vec()
            .expect("v")
    );
}

#[test]
fn predicates_sgn_logical_xor_isclose_allclose_and_equal() {
    let vals = Tensor::from_f32(
        &[
            0.0,
            -0.0,
            1.5,
            -2.5,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ],
        &[7],
        Device::Cpu,
    )
    .expect("vals");
    assert_eq!(
        vals.isfinite().expect("isfinite").to_bool_vec().expect("b"),
        vec![true, true, true, true, false, false, false]
    );
    assert_eq!(
        vals.isposinf().expect("isposinf").to_bool_vec().expect("b"),
        vec![false, false, false, false, true, false, false]
    );
    assert_eq!(
        vals.isneginf().expect("isneginf").to_bool_vec().expect("b"),
        vec![false, false, false, false, false, true, false]
    );
    let sb = vals.signbit().expect("signbit").to_bool_vec().expect("b");
    assert!(!sb[0]);
    assert!(sb[1]); // -0.0 has sign bit set
    assert!(!sb[2]);
    assert!(sb[3]);
    assert!(!sb[4]);
    assert!(sb[5]);

    // Complex sgn
    let z = Tensor::from_c64(&[(3.0, 4.0), (0.0, 0.0), (-2.0, 0.0)], &[3], Device::Cpu).expect("z");
    let sz = z.sgn().expect("sgn complex").to_c64_vec().expect("c64");
    assert!((sz[0].0 - 0.6).abs() < 1e-6 && (sz[0].1 - 0.8).abs() < 1e-6);
    assert_eq!(sz[1], (0.0, 0.0));
    assert!((sz[2].0 + 1.0).abs() < 1e-6 && sz[2].1.abs() < 1e-6);

    // logical_xor with broadcasting
    let la = Tensor::from_bool(&[true, false], &[2, 1], Device::Cpu).expect("la");
    let lb = Tensor::from_bool(&[true, false], &[1, 2], Device::Cpu).expect("lb");
    let lx = la.logical_xor(&lb).expect("logical_xor");
    assert_eq!(lx.dims(), &[2, 2]);
    assert_eq!(
        lx.to_bool_vec().expect("lx"),
        vec![false, true, true, false]
    );

    // isclose & allclose
    let a = Tensor::from_f32(&[1.0, f32::NAN, f32::INFINITY], &[3], Device::Cpu).expect("a");
    let b = Tensor::from_f32(&[1.0 + 1e-6, f32::NAN, f32::INFINITY], &[3], Device::Cpu).expect("b");
    assert_eq!(
        a.isclose(&b, 1e-5, 1e-8, false)
            .expect("isclose no nan")
            .to_bool_vec()
            .expect("b"),
        vec![true, false, true]
    );
    assert!(!a.allclose(&b, 1e-5, 1e-8, false).expect("allclose false"));
    assert!(a.allclose(&b, 1e-5, 1e-8, true).expect("allclose true"));

    // tensor_equal semantics: -0.0 == +0.0, NaN != NaN, shape mismatch -> false,
    // cross-dtype exact value equality (PyTorch 2.14.1 parity without i64/f64 precision loss)
    let z_pos = Tensor::from_f32(&[0.0, 1.0], &[2], Device::Cpu).expect("z_pos");
    let z_neg = Tensor::from_f32(&[-0.0, 1.0], &[2], Device::Cpu).expect("z_neg");
    assert!(z_pos.tensor_equal(&z_neg).expect("neg zero eq"));

    let nan_t = Tensor::from_f32(&[f32::NAN], &[1], Device::Cpu).expect("nan");
    assert!(!nan_t.tensor_equal(&nan_t).expect("nan ne nan"));

    let diff_shape = Tensor::from_f32(&[0.0, 1.0], &[1, 2], Device::Cpu).expect("diff_shape");
    assert!(!z_pos.tensor_equal(&diff_shape).expect("diff shape"));

    let diff_dtype = Tensor::from_f64(&[0.0, 1.0], &[2], Device::Cpu).expect("diff_dtype");
    assert!(z_pos.tensor_equal(&diff_dtype).expect("f32 eq f64"));

    // Cross-dtype I64 vs F64 precision preservation: 2^53 is exact, 2^53 + 1 is not
    let big_exact_i = Tensor::from_i64(&[1i64 << 53], &[1], Device::Cpu).expect("big_exact_i");
    let big_exact_f =
        Tensor::from_f64(&[(1i64 << 53) as f64], &[1], Device::Cpu).expect("big_exact_f");
    assert!(big_exact_i
        .tensor_equal(&big_exact_f)
        .expect("2^53 exact eq"));

    let big_inexact_i =
        Tensor::from_i64(&[(1i64 << 53) + 1], &[1], Device::Cpu).expect("big_inexact_i");
    let big_inexact_f =
        Tensor::from_f64(&[((1i64 << 53) + 1) as f64], &[1], Device::Cpu).expect("big_inexact_f");
    assert!(!big_inexact_i
        .tensor_equal(&big_inexact_f)
        .expect("2^53+1 i64 ne rounded f64"));

    let i64_max_t = Tensor::from_i64(&[i64::MAX], &[1], Device::Cpu).expect("i64_max");
    let i64_max_f = Tensor::from_f64(&[i64::MAX as f64], &[1], Device::Cpu).expect("i64_max_f");
    assert!(!i64_max_t
        .tensor_equal(&i64_max_f)
        .expect("i64::MAX ne 2^63"));
    let i64_min_t = Tensor::from_i64(&[i64::MIN], &[1], Device::Cpu).expect("i64_min");
    let i64_min_f = Tensor::from_f64(&[i64::MIN as f64], &[1], Device::Cpu).expect("i64_min_f");
    assert!(i64_min_t
        .tensor_equal(&i64_min_f)
        .expect("i64::MIN eq -2^63"));

    // Bool vs Int / Float
    let b_t = Tensor::from_bool(&[false, true], &[2], Device::Cpu).expect("b_t");
    let i_t = Tensor::from_i64(&[0, 1], &[2], Device::Cpu).expect("i_t");
    assert!(b_t.tensor_equal(&i_t).expect("bool eq i64"));
    assert!(b_t.tensor_equal(&z_pos).expect("bool eq f32"));
    let i2_t = Tensor::from_i64(&[0, 2], &[2], Device::Cpu).expect("i2_t");
    assert!(!b_t.tensor_equal(&i2_t).expect("bool ne 2"));

    // Complex (re, 0.0) vs Real, non-zero imag -> false, NaN != NaN
    let c_real = Tensor::from_c64(&[(-0.0, 0.0), (1.0, -0.0)], &[2], Device::Cpu).expect("cr");
    assert!(c_real.tensor_equal(&z_pos).expect("c64(re,0) eq f32"));
    assert!(c_real.tensor_equal(&i_t).expect("c64(re,0) eq i64"));
    let c_imag = Tensor::from_c64(&[(0.0, 0.0), (1.0, 0.5)], &[2], Device::Cpu).expect("ci");
    assert!(!c_imag.tensor_equal(&z_pos).expect("c64(re,im!=0) ne f32"));
    let c_nan = Tensor::from_c128(&[(f64::NAN, 0.0)], &[1], Device::Cpu).expect("cnan");
    assert!(!c_nan
        .tensor_equal(&nan_t)
        .expect("complex nan ne float nan"));
    let c_big =
        Tensor::from_c128(&[(((1i64 << 53) + 1) as f64, 0.0)], &[1], Device::Cpu).expect("c_big");
    assert!(!c_big
        .tensor_equal(&big_inexact_i)
        .expect("c128 ne i64 2^53+1"));

    // Empty same-shape tensors of differing dtypes are equal
    let e_f32 = Tensor::zeros(&[0, 2], DType::F32, Device::Cpu).expect("e_f32");
    let e_i64 = Tensor::zeros(&[0, 2], DType::I64, Device::Cpu).expect("e_i64");
    assert!(e_f32.tensor_equal(&e_i64).expect("empty diff dtype eq"));

    // Minor #1: sgn on Bool (returns clone) and Complex (±Inf, 0.0) -> (NaN, NaN)
    let sgn_b = b_t.sgn().expect("sgn bool");
    assert_eq!(sgn_b.dtype(), DType::Bool);
    assert_eq!(sgn_b.to_bool_vec().expect("sb"), vec![false, true]);
    assert_ne!(sgn_b.storage_id(), b_t.storage_id());

    let c_inf = Tensor::from_c128(
        &[
            (f64::INFINITY, 0.0),
            (f64::NEG_INFINITY, 0.0),
            (0.0, f64::INFINITY),
            (f64::INFINITY, 1.0),
            (f64::NAN, 0.0),
        ],
        &[5],
        Device::Cpu,
    )
    .expect("c_inf");
    let sgn_c_inf = c_inf
        .sgn()
        .expect("sgn complex inf")
        .to_c128_vec()
        .expect("c128");
    for &(re, im) in &sgn_c_inf {
        assert!(
            re.is_nan() && im.is_nan(),
            "expected (NaN, NaN), got ({re}, {im})"
        );
    }
}
