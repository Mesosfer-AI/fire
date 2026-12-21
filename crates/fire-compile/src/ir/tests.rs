use fire_types::{FireError, Shape};

use super::shape_inference::infer_slice_shape;

#[test]
fn infer_slice_shape_clamps_bounds_and_handles_empty_slices() {
    let s = Shape::new(&[2, 6, 3]);
    // Overshooting end clamps to dim_size (matches eager Tensor::slice).
    assert_eq!(
        infer_slice_shape(&s, 1, 1, 100, 2).expect("clamped end"),
        Shape::new(&[2, 3, 3])
    );
    assert_eq!(
        infer_slice_shape(&s, 1, 0, usize::MAX, 1).expect("usize max end"),
        Shape::new(&[2, 6, 3])
    );
    // start >= end or start >= dim_size yields an empty 0-length axis.
    assert_eq!(
        infer_slice_shape(&s, 1, 4, 2, 1).expect("start > end"),
        Shape::new(&[2, 0, 3])
    );
    assert_eq!(
        infer_slice_shape(&s, 1, 10, 20, 1).expect("start > dim_size"),
        Shape::new(&[2, 0, 3])
    );
    assert_eq!(
        infer_slice_shape(&s, 1, 3, 3, 2).expect("start == end"),
        Shape::new(&[2, 0, 3])
    );
    // step == 0 returns InvalidArgument; dim >= rank returns OutOfBounds.
    assert!(matches!(
        infer_slice_shape(&s, 1, 0, 4, 0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        infer_slice_shape(&s, 3, 0, 1, 1),
        Err(FireError::OutOfBounds(_))
    ));
}
