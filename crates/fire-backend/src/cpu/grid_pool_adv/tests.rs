use super::grid_sample::gs_clip_with_grad;
use super::*;
use crate::{cpu_pool, StorageBuffer};
use fire_types::Strides;

#[test]
fn test_m6_max_pool3d_backward_zero_batch_large_spatial_no_overflow() {
    let pool = cpu_pool();
    let in_shape = Shape::new(&[0, 1, 1_000_000_000, 1_000_000_000, 1_000_000_000]);
    let go_shape = Shape::new(&[0, 1, 500_000_000, 500_000_000, 500_000_000]);
    let go_strides = Strides::contiguous(&go_shape);
    let go_buf = StorageBuffer::Cpu(pool.alloc_zeroed(0).unwrap());
    let idx_buf = StorageBuffer::Cpu(pool.alloc_zeroed(0).unwrap());
    let vgo = TensorView {
        buf: &go_buf,
        shape: &go_shape,
        strides: &go_strides,
        offset: 0,
        dtype: DType::F32,
    };
    let vidx = TensorView {
        buf: &idx_buf,
        shape: &go_shape,
        strides: &go_strides,
        offset: 0,
        dtype: DType::I32,
    };
    let out = run_max_pool3d_backward(pool, vgo, vidx, &in_shape, "max_pool3d_backward")
        .expect("zero-batch 5D max_pool3d_backward must not overflow");
    assert_eq!(out.as_slice().len(), 0);
}

#[test]
fn test_minor5_gs_clip_with_grad_non_finite() {
    let (v_nan, g_nan) = gs_clip_with_grad(f64::NAN, 4);
    assert!(v_nan.is_nan());
    assert_eq!(g_nan, 0.0);

    let (v_pinf, g_pinf) = gs_clip_with_grad(f64::INFINITY, 4);
    assert_eq!(v_pinf, 3.0);
    assert_eq!(g_pinf, 0.0);

    let (v_ninf, g_ninf) = gs_clip_with_grad(f64::NEG_INFINITY, 4);
    assert_eq!(v_ninf, 0.0);
    assert_eq!(g_ninf, 0.0);
}
