use super::*;
use crate::{BinaryOp, ReduceOp, UnaryOp};

static ROCM_TEST_SERIAL: Mutex<()> = Mutex::new(());

fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

#[test]
fn mock_rocm_launchers_execute_real_math_and_validate_pools() {
    let _guard = ROCM_TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ord = 777usize;
    let ctx = new_mock_rocm_context(ord).expect("mock rocm context");
    let mock_guard = MockRocmContextGuard::install(ord, Arc::clone(&ctx));
    assert!(mock_guard.previous().is_none());

    let resolved = rocm_dispatch_context(ord).expect("resolve installed mock rocm context");
    assert!(Arc::ptr_eq(&ctx, &resolved));

    // 1. Unary Relu
    let x = ctx
        .alloc_from_bytes(&f32s_to_bytes(&[-2.0, 0.5, -1.0, 3.5]))
        .expect("x");
    let mut out = ctx.alloc_zeroed(16).expect("out");
    ctx.launch_unary(&x, &mut out, 0, 4, UnaryOp::Relu, DType::F32)
        .expect("launch_unary");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("d2h")),
        vec![0.0, 0.5, 0.0, 3.5]
    );

    // 2. Binary Add
    let y = ctx
        .alloc_from_bytes(&f32s_to_bytes(&[10.0, 20.0, 30.0, 40.0]))
        .expect("y");
    ctx.launch_binary_dense(&x, &y, &mut out, 0, 0, 4, BinaryOp::Add, DType::F32)
        .expect("launch_binary_dense");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("d2h")),
        vec![8.0, 20.5, 29.0, 43.5]
    );

    // 3. Matmul tiled 2x2 @ 2x2
    let a = ctx
        .alloc_from_bytes(&f32s_to_bytes(&[1.0, 2.0, 3.0, 4.0]))
        .expect("a");
    let b = ctx
        .alloc_from_bytes(&f32s_to_bytes(&[5.0, 6.0, 7.0, 8.0]))
        .expect("b");
    ctx.launch_matmul_tiled(&a, &b, &mut out, 0, 0, 1, 2, 2, 2, DType::F32)
        .expect("launch_matmul_tiled");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("d2h")),
        vec![19.0, 22.0, 43.0, 50.0]
    );

    // 4. hipBLAS SGEMM
    let mut c_blas = ctx.alloc_zeroed(16).expect("c_blas");
    ctx.hipblas_sgemm_row_major(&a, &b, &mut c_blas, 2, 2, 2, 1.0, 0.0)
        .expect("hipblas_sgemm_row_major");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&c_blas).expect("d2h")),
        vec![19.0, 22.0, 43.0, 50.0]
    );

    // 5. Softmax, RMSNorm, LayerNorm, Reduce, Special, Bitwise, Searchsorted, MaskedReduce
    ctx.launch_softmax(&a, &mut out, 0, 2, 2, 1, false, DType::F32)
        .expect("softmax");
    ctx.launch_rms_norm(&a, None, &mut out, 0, 0, 2, 2, 1e-5, DType::F32)
        .expect("rms_norm");
    ctx.launch_layer_norm(&a, None, None, &mut out, None, None, 2, 2, 1e-5, DType::F32)
        .expect("layer_norm");
    let mut red = ctx.alloc_zeroed(8).expect("red");
    ctx.launch_reduce_axis(&a, &mut red, 0, 2, 2, 1, ReduceOp::Sum, DType::F32)
        .expect("reduce_axis");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&red).expect("red d2h")),
        vec![3.0, 7.0]
    );

    ctx.launch_special_unary(&a, &mut out, 4, RocmSpecialUnaryOp::Exp2, DType::F32)
        .expect("special_unary");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("exp2 d2h")),
        vec![2.0, 4.0, 8.0, 16.0]
    );
    ctx.launch_special_binary(
        &a,
        &b,
        &mut out,
        4,
        RocmSpecialBinaryOp::Copysign,
        DType::F32,
    )
    .expect("special_binary");

    let i64_a = ctx
        .alloc_from_bytes(
            &[0b1100i64, 0b1010]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("i64_a");
    let i64_b = ctx
        .alloc_from_bytes(
            &[0b1010i64, 0b0110]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("i64_b");
    let mut i64_out = ctx.alloc_zeroed(16).expect("i64_out");
    ctx.launch_bitwise_int(
        &i64_a,
        Some(&i64_b),
        &mut i64_out,
        2,
        RocmBitwiseOp::And,
        DType::I64,
    )
    .expect("bitwise_and");
    let got_i64: Vec<i64> = ctx
        .copy_to_host_bytes(&i64_out)
        .expect("i64 d2h")
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| i64::from_le_bytes(c))
        .collect();
    assert_eq!(got_i64, vec![0b1000, 0b0010]);

    let mut ss_out = ctx.alloc_zeroed(8).expect("ss_out");
    let q = ctx
        .alloc_from_bytes(&f32s_to_bytes(&[0.5, 3.5]))
        .expect("q");
    ctx.launch_searchsorted(&a, &q, &mut ss_out, 1, 4, 2, true, false, DType::F32)
        .expect("searchsorted");
    let got_ss: Vec<i32> = ctx
        .copy_to_host_bytes(&ss_out)
        .expect("ss d2h")
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect();
    assert_eq!(got_ss, vec![0, 3]);

    let mask = ctx.alloc_from_bytes(&[1u8, 0, 1, 1]).expect("mask");
    ctx.launch_masked_reduce(
        &a,
        &mask,
        &mut red,
        2,
        2,
        1,
        RocmMaskedReduceOp::Sum,
        DType::F32,
    )
    .expect("masked_reduce");
    assert_eq!(
        bytes_to_f32s(&ctx.copy_to_host_bytes(&red).expect("masked d2h")),
        vec![1.0, 7.0]
    );

    // Foreign pool mismatch check
    let foreign_ctx = new_mock_rocm_context(ord + 1).expect("foreign");
    let mut foreign_buf = foreign_ctx.alloc_zeroed(16).expect("foreign_buf");
    assert!(matches!(
        ctx.launch_unary(&x, &mut foreign_buf, 0, 4, UnaryOp::Neg, DType::F32),
        Err(FireError::DeviceMismatch(_))
    ));

    let removed = mock_guard.remove();
    assert!(removed.is_some());
    assert!(existing_test_rocm_context(ord).is_none());
}

#[test]
fn r13_03_view_bounds_and_signed_logical_shr_regression() {
    use fire_types::{Shape, Strides};

    let ctx = new_mock_rocm_context(928).expect("mock ctx");

    // 1. MAJOR-3: validate_rocm_view_bounds rejects undersized buffers & rank/stride mismatch
    let tiny_buf = StorageBuffer::Rocm(ctx.alloc_zeroed(2).expect("tiny"));
    let ok_bool = StorageBuffer::Rocm(ctx.alloc_from_bytes(&[1u8, 0, 1, 0]).expect("bool"));
    let ok_idx = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(
            &[0i32, 0, 0, 0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .expect("idx"),
    );
    let s4 = Shape::new(&[4]);
    let st4 = Strides::contiguous(&s4);
    let bad_st = Strides::new(&[1, 1]);

    let tiny_i32 = TensorView {
        buf: &tiny_buf,
        shape: &s4,
        strides: &st4,
        offset: 0,
        dtype: DType::I32,
    };
    let bad_rank_i32 = TensorView {
        buf: &ok_idx,
        shape: &s4,
        strides: &bad_st,
        offset: 0,
        dtype: DType::I32,
    };
    let ok_i32 = TensorView {
        buf: &ok_idx,
        shape: &s4,
        strides: &st4,
        offset: 0,
        dtype: DType::I32,
    };
    let cond_v = TensorView {
        buf: &ok_bool,
        shape: &s4,
        strides: &st4,
        offset: 0,
        dtype: DType::Bool,
    };

    assert!(matches!(
        ctx.run_cast_dtype(tiny_i32, DType::F32),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_contiguous_copy(tiny_i32),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_contiguous_copy(bad_rank_i32),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_int_compare(tiny_i32, ok_i32, 0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_int_reduce17(tiny_i32, 0, 0, DType::I64),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_where17(cond_v, tiny_i32, ok_i32),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        ctx.run_gather17(tiny_i32, 0, ok_i32),
        Err(FireError::ShapeMismatch(_))
    ));

    // 2. MAJOR-5: signed LogicalRightShift masks to narrow width (I8/I16/I32/I64)
    let a_i8 = ctx.alloc_from_bytes(&[(-1i8) as u8]).expect("a_i8");
    let b_i8 = ctx.alloc_from_bytes(&[1u8]).expect("b_i8");
    let mut o_i8 = ctx.alloc_zeroed(1).expect("o_i8");
    ctx.launch_bitwise_int(
        &a_i8,
        Some(&b_i8),
        &mut o_i8,
        1,
        RocmBitwiseOp::LogicalRightShift,
        DType::I8,
    )
    .expect("i8 lshr");
    assert_eq!(ctx.copy_to_host_bytes(&o_i8).expect("d2h i8"), vec![127u8]);

    let a_i16 = ctx.alloc_from_bytes(&(-1i16).to_le_bytes()).expect("a_i16");
    let b_i16 = ctx.alloc_from_bytes(&1i16.to_le_bytes()).expect("b_i16");
    let mut o_i16 = ctx.alloc_zeroed(2).expect("o_i16");
    ctx.launch_bitwise_int(
        &a_i16,
        Some(&b_i16),
        &mut o_i16,
        1,
        RocmBitwiseOp::LogicalRightShift,
        DType::I16,
    )
    .expect("i16 lshr");
    let got_i16 = ctx.copy_to_host_bytes(&o_i16).expect("d2h i16");
    assert_eq!(i16::from_le_bytes([got_i16[0], got_i16[1]]), i16::MAX);

    let a_i32 = ctx.alloc_from_bytes(&(-1i32).to_le_bytes()).expect("a_i32");
    let b_i32 = ctx.alloc_from_bytes(&1i32.to_le_bytes()).expect("b_i32");
    let mut o_i32 = ctx.alloc_zeroed(4).expect("o_i32");
    ctx.launch_bitwise_int(
        &a_i32,
        Some(&b_i32),
        &mut o_i32,
        1,
        RocmBitwiseOp::LogicalRightShift,
        DType::I32,
    )
    .expect("i32 lshr");
    let got_i32 = ctx.copy_to_host_bytes(&o_i32).expect("d2h i32");
    assert_eq!(
        i32::from_le_bytes([got_i32[0], got_i32[1], got_i32[2], got_i32[3]]),
        i32::MAX
    );

    let a_i64 = ctx.alloc_from_bytes(&(-1i64).to_le_bytes()).expect("a_i64");
    let b_i64 = ctx.alloc_from_bytes(&1i64.to_le_bytes()).expect("b_i64");
    let mut o_i64 = ctx.alloc_zeroed(8).expect("o_i64");
    ctx.launch_bitwise_int(
        &a_i64,
        Some(&b_i64),
        &mut o_i64,
        1,
        RocmBitwiseOp::LogicalRightShift,
        DType::I64,
    )
    .expect("i64 lshr");
    let got_i64 = ctx.copy_to_host_bytes(&o_i64).expect("d2h i64");
    assert_eq!(
        i64::from_le_bytes([
            got_i64[0], got_i64[1], got_i64[2], got_i64[3], got_i64[4], got_i64[5], got_i64[6],
            got_i64[7],
        ]),
        i64::MAX
    );
}
