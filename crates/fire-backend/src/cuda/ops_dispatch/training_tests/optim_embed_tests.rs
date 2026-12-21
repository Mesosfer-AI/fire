use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{bf16_bytes, f16_bytes, f32_bytes, read_bf16s, read_f16s, read_f32s};
use crate::cuda::kernels_nanochat::FireAdamwBatch;
use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
use crate::cuda::CudaContext;
use crate::{BinaryOp, StorageBuffer, TensorView};

fn check_adamw_f32_step(ctx: &CudaContext) -> FireResult<()> {
    let values: Vec<f32> = (0..259).map(|i| (i as f32 - 129.0) / 16.0).collect();
    let gradients: Vec<f32> = (0..259).map(|i| (i % 13 - 6) as f32 / 11.0).collect();
    let upload = |data: &[f32]| {
        ctx.alloc_from_bytes(&f32_bytes(data))
            .map(StorageBuffer::Cuda)
    };
    let read = |buf: &StorageBuffer| match buf {
        StorageBuffer::Cuda(buf) => read_f32s(buf),
        _ => unreachable!("CUDA fixture"),
    };
    let mut param = upload(&values)?;
    let grad = upload(&gradients)?;
    let mut first = upload(&vec![0.0; values.len()])?;
    let mut second = upload(&vec![0.0; values.len()])?;
    let alloc_calls = ctx.memory_stats().alloc_calls;

    assert!(matches!(
        crate::run_adamw_f32_cuda(
            &mut param,
            &grad,
            &mut first,
            &mut second,
            [DType::F32; 4],
            values.len() + 1,
            [1.0, 0.2, 0.01, 1.0, 1e-8, -0.01]
        ),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        crate::run_adamw_f32_cuda(
            &mut param,
            &grad,
            &mut first,
            &mut second,
            [DType::F32; 4],
            values.len(),
            [1.0, 0.2, 0.01, 0.0, 1e-8, -0.01]
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(read(&param), values);
    assert_eq!(read(&first), vec![0.0; values.len()]);
    assert_eq!(read(&second), vec![0.0; values.len()]);

    let mut expected_param = values;
    let mut expected_first = vec![0.0_f32; expected_param.len()];
    let mut expected_second = vec![0.0_f32; expected_param.len()];
    // The second step uses different coefficients and exercises the other lerp branch.
    for coefficients in [
        [0.998, 0.2, 0.01, 0.01, 1e-8, -0.01],
        [0.999, 0.7, 0.05, 0.09, 1e-8, -0.02],
    ] {
        crate::run_adamw_f32_cuda(
            &mut param,
            &grad,
            &mut first,
            &mut second,
            [DType::F32; 4],
            expected_param.len(),
            coefficients,
        )?;
        ctx.synchronize()?;
        let [decay, first_weight, second_weight, bias2, eps, step] = coefficients;
        for (i, &g) in gradients.iter().enumerate() {
            expected_first[i] = (1.0 - first_weight) * expected_first[i] + first_weight * g;
            expected_second[i] =
                (1.0 - second_weight) * expected_second[i] + second_weight * (g * g);
            let denom = (expected_second[i] / bias2).sqrt() + eps;
            expected_param[i] = expected_param[i] * decay + step * (expected_first[i] / denom);
        }
        for (buf, expected) in [
            (&param, &expected_param),
            (&first, &expected_first),
            (&second, &expected_second),
        ] {
            for (got, &expected) in read(buf).iter().zip(expected) {
                assert!(
                    (got - expected).abs() <= 1e-6 * expected.abs().max(1.0),
                    "{got} vs {expected}"
                );
            }
        }
        assert_eq!(read(&grad), gradients);
    }

    assert_eq!(ctx.memory_stats().alloc_calls, alloc_calls);
    Ok(())
}

#[test]
fn cuda_adamw_f32_step_matches_reference_without_allocating() -> FireResult<()> {
    let ordinal = 917;
    let ctx = new_mock_cuda_context(ordinal)?;
    let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());
    check_adamw_f32_step(&ctx)
}

#[test]
#[ignore = "requires a real CUDA device and NVRTC"]
fn cuda_adamw_f32_step_real_device_matches_reference_without_allocating() -> FireResult<()> {
    let ctx = crate::cuda::cuda_context_for_ordinal(0)?;
    check_adamw_f32_step(&ctx)
}

fn check_adamw_f32_multi_step(ctx: &CudaContext) -> FireResult<()> {
    assert_eq!(std::mem::size_of::<FireAdamwBatch>(), 1216);
    assert_eq!(std::mem::align_of::<FireAdamwBatch>(), 8);
    assert_eq!(std::mem::offset_of!(FireAdamwBatch, first_block), 1088);
    assert_eq!(std::mem::offset_of!(FireAdamwBatch, dtypes), 1152);

    let upload = |data: &[f32]| {
        ctx.alloc_from_bytes(&f32_bytes(data))
            .map(StorageBuffer::Cuda)
    };
    let read = |buf: &StorageBuffer| match buf {
        StorageBuffer::Cuda(buf) => read_f32s(buf),
        _ => unreachable!("CUDA fixture"),
    };

    // Empty slice succeeds as a no-op.
    crate::run_adamw_f32_multi_cuda(&mut [])?;

    // Validation checks: short buffer, invalid coefficients, and aliasing leave buffers intact.
    {
        let orig_p = vec![1.0f32, -2.0, 3.0, 4.0];
        let orig_g = vec![0.5f32, -0.25, 1.0, -0.5];
        let mut p = upload(&orig_p)?;
        let g = upload(&orig_g)?;
        let mut m = upload(&[0.0; 4])?;
        let mut v = upload(&[0.0; 4])?;
        assert!(matches!(
            crate::run_adamw_f32_multi_cuda(&mut [crate::AdamwF32MultiItem {
                param: &mut p,
                grad: &g,
                first: &mut m,
                second: &mut v,
                dtypes: [DType::F32; 4],
                numel: 5,
                coefficients: [0.99, 0.1, 0.01, 1.0, 1e-8, -0.01, 1.0],
            }]),
            Err(FireError::ShapeMismatch(_))
        ));
        for bad_coeffs in [
            [0.99, 0.1, 0.01, 0.0, 1e-8, -0.01, 1.0],
            [0.99, 0.1, 0.01, 1.0, -1e-8, -0.01, 1.0],
            [0.99, 0.1, 0.01, 1.0, 1e-8, -0.01, f32::NAN],
            [0.99, 0.1, 0.01, 1.0, 1e-8, -0.01, f32::INFINITY],
        ] {
            assert!(matches!(
                crate::run_adamw_f32_multi_cuda(&mut [crate::AdamwF32MultiItem {
                    param: &mut p,
                    grad: &g,
                    first: &mut m,
                    second: &mut v,
                    dtypes: [DType::F32; 4],
                    numel: 4,
                    coefficients: bad_coeffs,
                }]),
                Err(FireError::InvalidArgument(_))
            ));
        }
        assert_eq!(read(&p), orig_p);
        assert_eq!(read(&m), vec![0.0; 4]);
        assert_eq!(read(&v), vec![0.0; 4]);
    }

    // 18 items span >16 batch chunks, include a 0-element item, and test grad_scale = 1/256 and 1.0.
    let sizes = [
        1usize, 7, 255, 256, 259, 0, 513, 1024, 1025, 2049, 13, 64, 128, 300, 17, 31, 1023, 1500,
    ];
    struct Fixture {
        p_multi: StorageBuffer,
        g_multi: StorageBuffer,
        m_multi: StorageBuffer,
        v_multi: StorageBuffer,
        p_single: StorageBuffer,
        g_single: StorageBuffer,
        m_single: StorageBuffer,
        v_single: StorageBuffer,
        numel: usize,
        coeffs7: [f32; 7],
    }
    let mut fixtures = Vec::with_capacity(sizes.len());
    for (idx, &n) in sizes.iter().enumerate() {
        let p_vals: Vec<f32> = (0..n)
            .map(|i| ((i + idx * 7) as f32 - 31.0) / 17.0)
            .collect();
        let g_vals: Vec<f32> = (0..n)
            .map(|i| (((i * 3 + idx) % 19) as f32 - 9.0) * 1.37)
            .collect();
        let m_vals: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.01).collect();
        let v_vals: Vec<f32> = (0..n).map(|i| (i % 5 + 1) as f32 * 0.002).collect();
        let grad_scale = if idx % 2 == 0 { 1.0f32 / 256.0 } else { 1.0f32 };
        let first_w = if idx % 3 == 0 { 0.7f32 } else { 0.2f32 };
        let second_w = if idx % 4 == 0 { 0.6f32 } else { 0.01f32 };
        let coeffs7 = [0.998, first_w, second_w, 0.09, 1e-8, -0.015, grad_scale];
        let g_prescaled: Vec<f32> = if grad_scale == 1.0 {
            g_vals.clone()
        } else {
            g_vals.iter().map(|&x| x * grad_scale).collect()
        };
        fixtures.push(Fixture {
            p_multi: upload(&p_vals)?,
            g_multi: upload(&g_vals)?,
            m_multi: upload(&m_vals)?,
            v_multi: upload(&v_vals)?,
            p_single: upload(&p_vals)?,
            g_single: upload(&g_prescaled)?,
            m_single: upload(&m_vals)?,
            v_single: upload(&v_vals)?,
            numel: n,
            coeffs7,
        });
    }

    let alloc_calls = ctx.memory_stats().alloc_calls;
    {
        let mut items: Vec<crate::AdamwF32MultiItem<'_>> = fixtures
            .iter_mut()
            .map(|f| crate::AdamwF32MultiItem {
                param: &mut f.p_multi,
                grad: &f.g_multi,
                first: &mut f.m_multi,
                second: &mut f.v_multi,
                dtypes: [DType::F32; 4],
                numel: f.numel,
                coefficients: f.coeffs7,
            })
            .collect();
        crate::run_adamw_f32_multi_cuda(&mut items)?;
    }
    assert_eq!(ctx.memory_stats().alloc_calls, alloc_calls);

    for f in &mut fixtures {
        let c6 = [
            f.coeffs7[0],
            f.coeffs7[1],
            f.coeffs7[2],
            f.coeffs7[3],
            f.coeffs7[4],
            f.coeffs7[5],
        ];
        crate::run_adamw_f32_cuda(
            &mut f.p_single,
            &f.g_single,
            &mut f.m_single,
            &mut f.v_single,
            [DType::F32; 4],
            f.numel,
            c6,
        )?;
    }
    ctx.synchronize()?;

    for (idx, f) in fixtures.iter().enumerate() {
        for (label, got, exp) in [
            ("param", read(&f.p_multi), read(&f.p_single)),
            ("first", read(&f.m_multi), read(&f.m_single)),
            ("second", read(&f.v_multi), read(&f.v_single)),
        ] {
            let got_bits: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            let exp_bits: Vec<u32> = exp.iter().map(|v| v.to_bits()).collect();
            assert_eq!(
                got_bits, exp_bits,
                "bit-for-bit mismatch on item {idx} ({label}, numel={}, grad_scale={})",
                f.numel, f.coeffs7[6]
            );
        }
    }
    Ok(())
}

#[test]
fn cuda_adamw_f32_multi_step_matches_single_bit_for_bit() -> FireResult<()> {
    let ordinal = 918;
    let ctx = new_mock_cuda_context(ordinal)?;
    let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());
    check_adamw_f32_multi_step(&ctx)
}

#[test]
#[ignore = "requires a real CUDA device and NVRTC"]
fn cuda_adamw_f32_multi_step_real_device_matches_single_bit_for_bit() -> FireResult<()> {
    let ctx = crate::cuda::cuda_context_for_ordinal(0)?;
    check_adamw_f32_multi_step(&ctx)
}

#[test]
fn cuda_adamw_multi_dtype_bf16_f16_and_mixed_matches_single_and_validates() -> FireResult<()> {
    let ordinal = 920;
    let ctx = new_mock_cuda_context(ordinal)?;
    let _guard = MockCudaContextGuard::install(ordinal, ctx.clone());

    let upload_typed = |vals: &[f32], dtype: DType| -> FireResult<StorageBuffer> {
        let raw = match dtype {
            DType::F32 => f32_bytes(vals),
            DType::F16 => f16_bytes(vals),
            DType::BF16 => bf16_bytes(vals),
            other => unreachable!("unsupported test dtype {other}"),
        };
        ctx.alloc_from_bytes(&raw).map(StorageBuffer::Cuda)
    };
    let read_typed = |buf: &StorageBuffer, dtype: DType| -> Vec<f32> {
        match dtype {
            DType::F32 => buf.copy_to_host_f32().expect("d2h f32"),
            DType::F16 => read_f16s(buf),
            DType::BF16 => read_bf16s(buf),
            other => unreachable!("unsupported test dtype {other}"),
        }
    };

    // Per-buffer byte capacity validation (2-byte BF16 vs 4-byte F32) and dtype rejection.
    {
        let mut p_bf16 = upload_typed(&[1.0, 2.0, 3.0, 4.0], DType::BF16)?;
        let g_bf16 = upload_typed(&[0.5, -0.5, 0.25, -0.25], DType::BF16)?;
        let mut m_small = upload_typed(&[0.0; 4], DType::BF16)?;
        let mut v_f32 = upload_typed(&[0.0; 4], DType::F32)?;
        assert!(matches!(
            crate::run_adamw_f32_cuda(
                &mut p_bf16,
                &g_bf16,
                &mut m_small,
                &mut v_f32,
                [DType::BF16, DType::BF16, DType::F32, DType::F32],
                4,
                [0.99, 0.2, 0.05, 0.1, 1e-8, -0.01],
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            crate::run_adamw_f32_cuda(
                &mut p_bf16,
                &g_bf16,
                &mut m_small,
                &mut v_f32,
                [DType::I32, DType::BF16, DType::BF16, DType::F32],
                4,
                [0.99, 0.2, 0.05, 0.1, 1e-8, -0.01],
            ),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            crate::run_adamw_f32_multi_cuda(&mut [crate::AdamwF32MultiItem {
                param: &mut p_bf16,
                grad: &g_bf16,
                first: &mut m_small,
                second: &mut v_f32,
                dtypes: [DType::BF16, DType::F64, DType::BF16, DType::F32],
                numel: 4,
                coefficients: [0.99, 0.2, 0.05, 0.1, 1e-8, -0.01, 1.0],
            }]),
            Err(FireError::DTypeMismatch(_))
        ));
    }

    // Batched multi-dtype execution across BF16, F16, F32, and mixed quadruples with zero allocs.
    let cases: [([DType; 4], usize, [f32; 7]); 4] = [
        (
            [DType::BF16; 4],
            19,
            [0.998, 0.2, 0.05, 0.09, 1e-8, -0.01, 1.0],
        ),
        (
            [DType::F16; 4],
            17,
            [0.997, 0.7, 0.04, 0.08, 1e-8, -0.015, 0.5],
        ),
        (
            [DType::BF16, DType::BF16, DType::F32, DType::F32],
            23,
            [0.999, 0.2, 0.6, 0.12, 1e-8, -0.02, 1.0 / 256.0],
        ),
        (
            [DType::F32; 4],
            15,
            [0.996, 0.3, 0.02, 0.1, 1e-8, -0.012, 1.0],
        ),
    ];

    struct MultiDtypeFixture {
        p_multi: StorageBuffer,
        g_multi: StorageBuffer,
        m_multi: StorageBuffer,
        v_multi: StorageBuffer,
        p_single: StorageBuffer,
        g_single: StorageBuffer,
        m_single: StorageBuffer,
        v_single: StorageBuffer,
        dtypes: [DType; 4],
        numel: usize,
        coeffs7: [f32; 7],
    }

    let mut fixtures = Vec::with_capacity(cases.len());
    for (idx, (dtypes, n, coeffs7)) in cases.into_iter().enumerate() {
        let p_vals: Vec<f32> = (0..n)
            .map(|i| ((i + idx * 5) as f32 - 9.0) * 0.25)
            .collect();
        let g_vals: Vec<f32> = (0..n)
            .map(|i| ((i * 3 + idx) % 13) as f32 * 0.25 - 1.5)
            .collect();
        let m_vals: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.02).collect();
        let v_vals: Vec<f32> = (0..n).map(|i| (i % 4 + 1) as f32 * 0.01).collect();
        let grad_scale = coeffs7[6];
        // Pre-quantize gradient in g_dtype, scale in FP32, then pass as F32 for single-step parity.
        let g_single_vals: Vec<f32> = g_vals
            .iter()
            .map(|&x| {
                let q = match dtypes[1] {
                    DType::F32 => x,
                    DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(x)),
                    DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(x)),
                    _ => x,
                };
                if grad_scale == 1.0 {
                    q
                } else {
                    q * grad_scale
                }
            })
            .collect();
        fixtures.push(MultiDtypeFixture {
            p_multi: upload_typed(&p_vals, dtypes[0])?,
            g_multi: upload_typed(&g_vals, dtypes[1])?,
            m_multi: upload_typed(&m_vals, dtypes[2])?,
            v_multi: upload_typed(&v_vals, dtypes[3])?,
            p_single: upload_typed(&p_vals, dtypes[0])?,
            g_single: upload_typed(&g_single_vals, DType::F32)?,
            m_single: upload_typed(&m_vals, dtypes[2])?,
            v_single: upload_typed(&v_vals, dtypes[3])?,
            dtypes,
            numel: n,
            coeffs7,
        });
    }

    let allocs = ctx.memory_stats().alloc_calls;
    {
        let mut items: Vec<crate::AdamwF32MultiItem<'_>> = fixtures
            .iter_mut()
            .map(|f| crate::AdamwF32MultiItem {
                param: &mut f.p_multi,
                grad: &f.g_multi,
                first: &mut f.m_multi,
                second: &mut f.v_multi,
                dtypes: f.dtypes,
                numel: f.numel,
                coefficients: f.coeffs7,
            })
            .collect();
        crate::run_adamw_f32_multi_cuda(&mut items)?;
    }
    assert_eq!(ctx.memory_stats().alloc_calls, allocs);

    for f in &mut fixtures {
        let c6 = [
            f.coeffs7[0],
            f.coeffs7[1],
            f.coeffs7[2],
            f.coeffs7[3],
            f.coeffs7[4],
            f.coeffs7[5],
        ];
        let single_dtypes = [f.dtypes[0], DType::F32, f.dtypes[2], f.dtypes[3]];
        crate::run_adamw_f32_cuda(
            &mut f.p_single,
            &f.g_single,
            &mut f.m_single,
            &mut f.v_single,
            single_dtypes,
            f.numel,
            c6,
        )?;
    }
    ctx.synchronize()?;

    for (idx, f) in fixtures.iter().enumerate() {
        for (label, dt, got, exp) in [
            ("param", f.dtypes[0], &f.p_multi, &f.p_single),
            ("first", f.dtypes[2], &f.m_multi, &f.m_single),
            ("second", f.dtypes[3], &f.v_multi, &f.v_single),
        ] {
            let got_bits: Vec<u32> = read_typed(got, dt).iter().map(|v| v.to_bits()).collect();
            let exp_bits: Vec<u32> = read_typed(exp, dt).iter().map(|v| v.to_bits()).collect();
            assert_eq!(got_bits, exp_bits, "mismatch item {idx} {label} ({dt})");
        }
    }
    Ok(())
}

#[test]
fn cuda_embedding_bwd_deterministic_catalog_and_mock_parity() -> FireResult<()> {
    let catalog = crate::cuda::kernels_nanochat::nanochat_cuda_kernel_catalog();
    assert!(catalog
        .iter()
        .any(|&(name, _)| name == "fire_cuda_embedding_bwd_sort"));
    assert!(catalog
        .iter()
        .any(|&(name, _)| name == "fire_cuda_embedding_bwd_det"));

    let ctx = new_mock_cuda_context(0)?;
    // Non-power-of-two count (7 -> p2 = 8) with duplicate tokens and negative/high OOB indices.
    let idx_i64: Vec<i64> = vec![2, -1, 0, 2, 5, 0, 2];
    let go_vals: Vec<f32> = vec![
        1.0, 10.0, // row 0 -> tok 2
        99.0, 99.0, // row 1 -> OOB (-1)
        3.0, 30.0, // row 2 -> tok 0
        2.0, 20.0, // row 3 -> tok 2
        88.0, 88.0, // row 4 -> OOB (5)
        4.0, 40.0, // row 5 -> tok 0
        5.0, 50.0, // row 6 -> tok 2
    ];
    let sh_idx = Shape::new(&[7]);
    let st_idx = Strides::contiguous(&sh_idx);
    let sh_go = Shape::new(&[7, 2]);
    let st_go = Strides::contiguous(&sh_go);
    let idx_sb = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(
            &idx_i64
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )?,
    );
    let go_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&go_vals))?);
    let v_idx = TensorView {
        buf: &idx_sb,
        shape: &sh_idx,
        strides: &st_idx,
        offset: 0,
        dtype: DType::I64,
    };
    let v_go = TensorView {
        buf: &go_sb,
        shape: &sh_go,
        strides: &st_go,
        offset: 0,
        dtype: DType::F32,
    };
    let gw = ctx.run_embedding_backward_with_mode(v_go, v_idx, 4, 2, true)?;
    assert_eq!(
        read_f32s(&gw),
        vec![
            7.0, 70.0, // tok 0: rows 2 + 5
            0.0, 0.0, // tok 1: absent
            8.0, 80.0, // tok 2: rows 0 + 3 + 6
            0.0, 0.0, // tok 3: absent
        ]
    );

    // Single-index edge case (n_indices = 1 -> p2 = 1) with I32 indices.
    let idx_one = StorageBuffer::Cuda(ctx.alloc_from_bytes(&1i32.to_le_bytes())?);
    let go_one = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.5, -2.5]))?);
    let sh_one = Shape::new(&[1]);
    let st_one = Strides::contiguous(&sh_one);
    let sh_go_one = Shape::new(&[1, 2]);
    let st_go_one = Strides::contiguous(&sh_go_one);
    let gw_one = ctx.run_embedding_backward_with_mode(
        TensorView {
            buf: &go_one,
            shape: &sh_go_one,
            strides: &st_go_one,
            offset: 0,
            dtype: DType::F32,
        },
        TensorView {
            buf: &idx_one,
            shape: &sh_one,
            strides: &st_one,
            offset: 0,
            dtype: DType::I32,
        },
        3,
        2,
        true,
    )?;
    assert_eq!(read_f32s(&gw_one), vec![0.0, 0.0, 1.5, -2.5, 0.0, 0.0]);
    Ok(())
}

fn check_cuda_scalar_broadcast(ctx: &CudaContext) -> FireResult<()> {
    let shape = Shape::new(&[2, 1, 3]);
    let scalar_shape = Shape::new(&[1]);
    let scalar = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[7.0, 15.0]))?);
    let data = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[
        9.0,
        -0.0,
        f32::from_bits(1),
        -2.0,
        30.0,
        1.0,
        -8.0,
        12.0,
    ]))?);
    let scalar_strides = Strides::contiguous(&scalar_shape);
    let scalar_view = TensorView {
        buf: &scalar,
        shape: &scalar_shape,
        strides: &scalar_strides,
        offset: 1,
        dtype: DType::F32,
    };
    for layout in [[3, 3, 1], [4, 3, 1]] {
        let strides = Strides::new(&layout.map(|s| s as usize));
        let view = TensorView {
            buf: &data,
            shape: &shape,
            strides: &strides,
            offset: 1,
            dtype: DType::F32,
        };
        for (a, b, a_strides, b_strides) in [
            (view, scalar_view, layout, [0; 3]),
            (scalar_view, view, [0; 3], layout),
        ] {
            for op in [BinaryOp::Mul, BinaryOp::Div] {
                let actual = ctx.run_binary_broadcast(op, a, b, &shape)?;
                let mut generic = ctx.alloc_uninit(6 * 4)?;
                ctx.launch_binary_broadcast(
                    ctx.require_cuda_buf_nc(&a, "scalar broadcast test", "a")?,
                    ctx.require_cuda_buf_nc(&b, "scalar broadcast test", "b")?,
                    &mut generic,
                    a.offset,
                    b.offset,
                    shape.dims(),
                    &a_strides,
                    &b_strides,
                    op,
                    a.dtype,
                )?;
                ctx.synchronize()?;
                assert_eq!(actual.read_to_host_bytes()?, generic.read_to_host_bytes()?);
            }
        }
    }
    Ok(())
}

#[test]
fn cuda_scalar_broadcast_matches_generic_indexing() -> FireResult<()> {
    let ctx = new_mock_cuda_context(0)?;
    check_cuda_scalar_broadcast(&ctx)
}

#[test]
#[ignore = "requires a real CUDA device and NVRTC"]
fn cuda_scalar_broadcast_real_device_matches_generic_indexing() -> FireResult<()> {
    let ctx = crate::cuda::cuda_context_for_ordinal(0)?;
    check_cuda_scalar_broadcast(&ctx)
}
