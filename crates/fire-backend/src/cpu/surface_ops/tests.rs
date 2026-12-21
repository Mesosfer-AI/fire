use fire_types::Device;

use crate::dispatch_surface::axis_layout;
use crate::{cpu_pool, StorageBuffer};

use super::*;

#[test]
fn c128_sqrt_subnormal_avoids_underflow() {
    let min_sub = f64::from_bits(1);
    let z_imag = C128::new(0.0, min_sub).sqrt();
    let expected_diag = 2.0_f64.powi(-538) * std::f64::consts::SQRT_2;
    assert!(z_imag.re > 0.0 && z_imag.re.is_finite());
    assert!(z_imag.im > 0.0 && z_imag.im.is_finite());
    assert!((z_imag.re - expected_diag).abs() <= expected_diag * 1e-12);
    assert!((z_imag.im - expected_diag).abs() <= expected_diag * 1e-12);

    let z_pos_real = C128::new(min_sub, 0.0).sqrt();
    let expected_axis = 2.0_f64.powi(-537);
    assert!((z_pos_real.re - expected_axis).abs() <= expected_axis * 1e-12);
    assert_eq!(z_pos_real.im, 0.0);

    let z_neg_real = C128::new(-min_sub, -0.0).sqrt();
    assert_eq!(z_neg_real.re, 0.0);
    assert!((z_neg_real.im + expected_axis).abs() <= expected_axis * 1e-12);
    assert!(z_neg_real.im.is_sign_negative());
}

#[test]
fn checked_layout_and_offset_overflow_returns_err() {
    let overflow_shape = Shape::new(&[usize::MAX, 2, 3]);
    assert!(matches!(
        axis_layout(&overflow_shape, 2),
        Err(FireError::OutOfBounds(_))
    ));
    assert!(matches!(
        axis_layout(&Shape::new(&[2, 3]), 2),
        Err(FireError::InvalidArgument(_))
    ));

    let s2 = Shape::new(&[2, 3]);
    let st2 = Strides::new(&[3, 1]);
    assert!(matches!(
        slice_base_offset(&s2, &st2, usize::MAX, 1, 1, 0, "test"),
        Err(FireError::OutOfBounds(_))
    ));

    let buf = StorageBuffer::from_bytes(Device::Cpu, &[0u8; 4]).expect("cpu buf");
    let s1 = Shape::new(&[2]);
    let st_contig = Strides::new(&[1]);
    let v_contig = TensorView {
        buf: &buf,
        shape: &s1,
        strides: &st_contig,
        offset: usize::MAX,
        dtype: DType::F32,
    };
    assert!(matches!(
        view_elem_offset(&v_contig, 1, "test"),
        Err(FireError::OutOfBounds(_))
    ));

    let st_big = Strides::new(&[usize::MAX]);
    let v_strided = TensorView {
        buf: &buf,
        shape: &s1,
        strides: &st_big,
        offset: 1,
        dtype: DType::F32,
    };
    assert!(matches!(
        view_elem_offset(&v_strided, 1, "test"),
        Err(FireError::OutOfBounds(_))
    ));

    let big2d = Shape::new(&[usize::MAX, 2]);
    let big2d_st = Strides::new(&[2, 1]);
    let v_big = TensorView {
        buf: &buf,
        shape: &big2d,
        strides: &big2d_st,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(run_fill_diagonal(cpu_pool(), v_big, 1.0, false).is_err());
}
