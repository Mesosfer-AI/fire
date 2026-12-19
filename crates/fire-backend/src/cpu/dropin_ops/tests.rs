use super::*;
use crate::dispatch_dropin::{ScatterReduceMode, SegmentReduceMode};
use crate::{cpu_pool, StorageBuffer};
use fire_types::Device;

fn cpu_f64_buf(vals: &[f64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc f64")
}

fn cpu_f32_buf(vals: &[f32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc f32")
}

fn cpu_i64_buf(vals: &[i64]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc i64")
}

fn cpu_i32_buf(vals: &[i32]) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    StorageBuffer::from_bytes(Device::Cpu, &bytes).expect("alloc i32")
}

fn cpu_raw_buf(bytes: &[u8]) -> StorageBuffer {
    StorageBuffer::from_bytes(Device::Cpu, bytes).expect("alloc raw")
}

fn view<'a>(
    buf: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

#[test]
fn segment_reduce_mean_respects_initial_value() {
    let s = Shape::new(&[3]);
    let st = Strides::contiguous(&s);
    let data = cpu_f64_buf(&[1.0, 3.0, 5.0]);
    let (out_sh, out) = run_segment_reduce(
        cpu_pool(),
        view(&data, &s, &st, DType::F64),
        &[2, 0, 1],
        0,
        SegmentReduceMode::Mean,
        Some(10.0),
    )
    .expect("segment_reduce mean with initial");
    assert_eq!(out_sh.dims(), &[3]);
    let got: Vec<f64> = out
        .as_slice()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| f64::from_le_bytes(c))
        .collect();
    assert_eq!(got, vec![7.0, 10.0, 15.0]);
}

#[test]
fn segment_reduce_empty_int_and_bool_identities() {
    let s = Shape::new(&[2]);
    let st = Strides::contiguous(&s);
    let lengths = [2usize, 0];

    // I32
    let bi32 = cpu_i32_buf(&[10, 20]);
    let (_, max32) = run_segment_reduce(
        cpu_pool(),
        view(&bi32, &s, &st, DType::I32),
        &lengths,
        0,
        SegmentReduceMode::Max,
        None,
    )
    .expect("i32 max");
    let (_, min32) = run_segment_reduce(
        cpu_pool(),
        view(&bi32, &s, &st, DType::I32),
        &lengths,
        0,
        SegmentReduceMode::Min,
        None,
    )
    .expect("i32 min");
    let got_max32: Vec<i32> = max32
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    let got_min32: Vec<i32> = min32
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got_max32, vec![20, i32::MIN]);
    assert_eq!(got_min32, vec![10, i32::MAX]);

    // I8
    let bi8 = cpu_raw_buf(&[(-5i8) as u8, 7u8]);
    let (_, max8) = run_segment_reduce(
        cpu_pool(),
        view(&bi8, &s, &st, DType::I8),
        &lengths,
        0,
        SegmentReduceMode::Max,
        None,
    )
    .expect("i8 max");
    let (_, min8) = run_segment_reduce(
        cpu_pool(),
        view(&bi8, &s, &st, DType::I8),
        &lengths,
        0,
        SegmentReduceMode::Min,
        None,
    )
    .expect("i8 min");
    let got_max8: Vec<i8> = max8.as_slice().iter().map(|&b| b as i8).collect();
    let got_min8: Vec<i8> = min8.as_slice().iter().map(|&b| b as i8).collect();
    assert_eq!(got_max8, vec![7, i8::MIN]);
    assert_eq!(got_min8, vec![-5, i8::MAX]);

    // U8
    let bu8 = cpu_raw_buf(&[4u8, 9u8]);
    let (_, maxu8) = run_segment_reduce(
        cpu_pool(),
        view(&bu8, &s, &st, DType::U8),
        &lengths,
        0,
        SegmentReduceMode::Max,
        None,
    )
    .expect("u8 max");
    let (_, minu8) = run_segment_reduce(
        cpu_pool(),
        view(&bu8, &s, &st, DType::U8),
        &lengths,
        0,
        SegmentReduceMode::Min,
        None,
    )
    .expect("u8 min");
    assert_eq!(maxu8.as_slice(), &[9u8, 0u8]);
    assert_eq!(minu8.as_slice(), &[4u8, 255u8]);

    // Bool
    let bbool = cpu_raw_buf(&[1u8, 0u8]);
    let (_, maxb) = run_segment_reduce(
        cpu_pool(),
        view(&bbool, &s, &st, DType::Bool),
        &lengths,
        0,
        SegmentReduceMode::Max,
        None,
    )
    .expect("bool max");
    let (_, minb) = run_segment_reduce(
        cpu_pool(),
        view(&bbool, &s, &st, DType::Bool),
        &lengths,
        0,
        SegmentReduceMode::Min,
        None,
    )
    .expect("bool min");
    assert_eq!(maxb.as_slice(), &[1u8, 0u8]);
    assert_eq!(minb.as_slice(), &[0u8, 1u8]);
}

#[test]
fn segment_and_scatter_reduce_backward_nan_semantics() {
    // segment_reduce_backward: NaN tie-splitting matches PyTorch 2.14.1
    let s3 = Shape::new(&[3]);
    let st3 = Strides::contiguous(&s3);
    let s1 = Shape::new(&[1]);
    let st1 = Strides::contiguous(&s1);
    let d_one_nan = cpu_f32_buf(&[1.0, f32::NAN, 3.0]);
    let d_two_nan = cpu_f32_buf(&[f32::NAN, f32::NAN, 3.0]);
    let g1 = cpu_f32_buf(&[6.0]);

    for &mode in &[SegmentReduceMode::Max, SegmentReduceMode::Min] {
        let (_, o1) = run_segment_reduce(
            cpu_pool(),
            view(&d_one_nan, &s3, &st3, DType::F32),
            &[3],
            0,
            mode,
            None,
        )
        .expect("seg fwd 1 nan");
        let o1_buf = StorageBuffer::Cpu(o1);
        let gd1 = run_segment_reduce_backward(
            cpu_pool(),
            view(&g1, &s1, &st1, DType::F32),
            view(&d_one_nan, &s3, &st3, DType::F32),
            view(&o1_buf, &s1, &st1, DType::F32),
            &[3],
            0,
            mode,
            None,
        )
        .expect("seg bwd 1 nan");
        let g1v: Vec<f32> = gd1
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(g1v, vec![0.0, 6.0, 0.0]);

        let (_, o2) = run_segment_reduce(
            cpu_pool(),
            view(&d_two_nan, &s3, &st3, DType::F32),
            &[3],
            0,
            mode,
            None,
        )
        .expect("seg fwd 2 nan");
        let o2_buf = StorageBuffer::Cpu(o2);
        let gd2 = run_segment_reduce_backward(
            cpu_pool(),
            view(&g1, &s1, &st1, DType::F32),
            view(&d_two_nan, &s3, &st3, DType::F32),
            view(&o2_buf, &s1, &st1, DType::F32),
            &[3],
            0,
            mode,
            None,
        )
        .expect("seg bwd 2 nan");
        let g2v: Vec<f32> = gd2
            .as_slice()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(g2v, vec![3.0, 3.0, 0.0]);
    }

    // scatter_reduce_backward: NaN output yields NaN grad to every contributor at that slot
    let s2 = Shape::new(&[2]);
    let st2 = Strides::contiguous(&s2);
    let a_inc = cpu_f32_buf(&[1.0, f32::NAN]);
    let src_inc = cpu_f32_buf(&[2.0, 3.0]);
    let idx_inc = cpu_i64_buf(&[0, 1]);
    let gout2 = cpu_f32_buf(&[1.0, 1.0]);
    let out_inc = StorageBuffer::Cpu(
        run_scatter_reduce(
            cpu_pool(),
            view(&a_inc, &s2, &st2, DType::F32),
            0,
            view(&idx_inc, &s2, &st2, DType::I64),
            view(&src_inc, &s2, &st2, DType::F32),
            ScatterReduceMode::Amax,
            true,
        )
        .expect("scatter fwd inc=true"),
    );
    let (gi_inc, gs_inc) = run_scatter_reduce_backward(
        cpu_pool(),
        view(&gout2, &s2, &st2, DType::F32),
        view(&a_inc, &s2, &st2, DType::F32),
        view(&out_inc, &s2, &st2, DType::F32),
        0,
        view(&idx_inc, &s2, &st2, DType::I64),
        view(&src_inc, &s2, &st2, DType::F32),
        ScatterReduceMode::Amax,
        true,
    )
    .expect("scatter bwd inc=true");
    let gi_v: Vec<f32> = gi_inc
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let gs_v: Vec<f32> = gs_inc
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(gi_v[0], 0.0);
    assert!(gi_v[1].is_nan());
    assert_eq!(gs_v[0], 1.0);
    assert!(gs_v[1].is_nan());

    // include_self=False: a=[1, 2], s=[nan, 3], idx=[0, 0] -> ga=[0, 1], gs=[nan, nan]
    let a_exc = cpu_f32_buf(&[1.0, 2.0]);
    let src_exc = cpu_f32_buf(&[f32::NAN, 3.0]);
    let idx_exc = cpu_i64_buf(&[0, 0]);
    let out_exc = StorageBuffer::Cpu(
        run_scatter_reduce(
            cpu_pool(),
            view(&a_exc, &s2, &st2, DType::F32),
            0,
            view(&idx_exc, &s2, &st2, DType::I64),
            view(&src_exc, &s2, &st2, DType::F32),
            ScatterReduceMode::Amax,
            false,
        )
        .expect("scatter fwd inc=false"),
    );
    let (gi_exc, gs_exc) = run_scatter_reduce_backward(
        cpu_pool(),
        view(&gout2, &s2, &st2, DType::F32),
        view(&a_exc, &s2, &st2, DType::F32),
        view(&out_exc, &s2, &st2, DType::F32),
        0,
        view(&idx_exc, &s2, &st2, DType::I64),
        view(&src_exc, &s2, &st2, DType::F32),
        ScatterReduceMode::Amax,
        false,
    )
    .expect("scatter bwd inc=false");
    let gie_v: Vec<f32> = gi_exc
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let gse_v: Vec<f32> = gs_exc
        .as_slice()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(gie_v, vec![0.0, 1.0]);
    assert!(gse_v[0].is_nan() && gse_v[1].is_nan());
}

#[test]
fn special_math_inf_parity_and_airy_ai_prime_accuracy() {
    // spherical_bessel_j0(±inf) == 0.0, NaN -> NaN
    assert_eq!(spherical_bessel_j0_f64(f64::INFINITY), 0.0);
    assert_eq!(spherical_bessel_j0_f64(f64::NEG_INFINITY), 0.0);
    assert!(spherical_bessel_j0_f64(f64::NAN).is_nan());

    // airy_ai(±inf) == NaN, airy_ai_prime(±inf) == NaN
    assert!(airy_ai_f64(f64::INFINITY).is_nan());
    assert!(airy_ai_f64(f64::NEG_INFINITY).is_nan());
    assert!(airy_ai_f64(f64::NAN).is_nan());
    assert!(airy_ai_prime_f64(f64::INFINITY).is_nan());
    assert!(airy_ai_prime_f64(f64::NEG_INFINITY).is_nan());
    assert!(airy_ai_prime_f64(f64::NAN).is_nan());

    // Verify airy_ai_prime_f64 against high-precision references and central finite-difference
    let refs: &[(f64, f64)] = &[
        (-12.0, 1.023_110_453_367_970_7),
        (-6.0, 0.345_935_487_281_342_9),
        (-5.5, 0.864_197_217_771_398_4),
        (-2.0, 0.618_259_020_741_691),
        (0.0, -0.258_819_403_792_806_8),
        (1.5, -0.097_382_012_842_301_32),
        (2.0, -0.053_090_384_433_653_63),
        (4.0, -0.001_958_640_950_204_179),
        (8.0, -1.341_439_297_906_786_5e-7),
        (15.0, -8.420_567_954_017_772e-18),
    ];
    for &(x, expected) in refs {
        let got = airy_ai_prime_f64(x);
        let rel = (got - expected).abs() / expected.abs();
        assert!(
            rel < 1e-11,
            "airy_ai_prime_f64({x}): got {got}, expected {expected}, rel={rel}"
        );
        // Cross-check against central finite difference of airy_ai_f64 where |Ai'(x)| > 1e-8
        if expected.abs() > 1e-8 {
            let h = 1e-6;
            let fd = (airy_ai_f64(x + h) - airy_ai_f64(x - h)) / (2.0 * h);
            let fd_rel = (got - fd).abs() / expected.abs();
            assert!(
                fd_rel < 1e-7,
                "airy_ai_prime_f64({x}) vs FD: got {got}, fd={fd}, fd_rel={fd_rel}"
            );
        }
    }
}

#[test]
fn isclose_rejects_negative_and_nan_tolerances() {
    let s = Shape::new(&[2]);
    let st = Strides::contiguous(&s);
    let a = cpu_f32_buf(&[1.0, 2.0]);
    let b = cpu_f32_buf(&[1.0, 2.0]);
    let va = view(&a, &s, &st, DType::F32);
    let vb = view(&b, &s, &st, DType::F32);

    for &(rtol, atol) in &[
        (-1e-5, 1e-8),
        (1e-5, -1e-8),
        (f64::NAN, 1e-8),
        (1e-5, f64::NAN),
        (f64::NEG_INFINITY, 0.0),
    ] {
        let err = run_isclose(cpu_pool(), va, vb, &s, rtol, atol, false)
            .expect_err("invalid tolerance must fail");
        assert_eq!(err.error_code(), "INVALID_ARGUMENT");
    }
}
