use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};

use fire_alloc::ExternalCpuBuffer;
use fire_types::{DType, Device, FireError, Shape};

use super::*;
use crate::{meta, StorageBuffer, TensorView};

struct ExternalCtx {
    buf: Box<[u8]>,
    dropped: &'static AtomicBool,
}

unsafe extern "C" fn test_external_deleter(ctx: *mut c_void) {
    if !ctx.is_null() {
        // SAFETY: `ctx` was created via `Box::into_raw(Box::new(ExternalCtx { .. }))` once.
        let boxed = unsafe { Box::from_raw(ctx.cast::<ExternalCtx>()) };
        boxed.dropped.store(true, Ordering::SeqCst);
    }
}

#[test]
fn external_cpu_storage_buffer_preserves_pointer_and_runs_deleter() {
    static DROPPED: AtomicBool = AtomicBool::new(false);
    DROPPED.store(false, Ordering::SeqCst);

    let mut owner = Box::new(ExternalCtx {
        buf: vec![1u8, 2, 3, 4, 5, 6, 7, 8].into_boxed_slice(),
        dropped: &DROPPED,
    });
    let expected_ptr = owner.buf.as_mut_ptr();
    let len = owner.buf.len();
    let ctx_ptr = Box::into_raw(owner).cast::<c_void>();

    // SAFETY: `expected_ptr` stays valid for `len` bytes until `test_external_deleter` frees `owner`.
    let ext = unsafe {
        ExternalCpuBuffer::from_raw(expected_ptr, len, ctx_ptr, Some(test_external_deleter))
    };
    let mut storage = storage_buffer_from_external_cpu(ext);
    assert_eq!(storage.device(), Device::Cpu);
    assert_eq!(storage.byte_len(), 8);
    assert_eq!(storage_buffer_cpu_ptr(&storage).unwrap(), expected_ptr);
    assert_eq!(
        storage_buffer_cpu_mut_ptr(&mut storage).unwrap(),
        expected_ptr
    );
    assert!(!DROPPED.load(Ordering::SeqCst));

    drop(storage);
    assert!(
        DROPPED.load(Ordering::SeqCst),
        "dropping external CPU StorageBuffer must invoke its custom deleter"
    );

    let mut meta_buf = meta::alloc_zeroed(16);
    assert!(matches!(
        storage_buffer_cpu_ptr(&meta_buf),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        storage_buffer_cpu_mut_ptr(&mut meta_buf),
        Err(FireError::DeviceMismatch(_))
    ));
}

#[test]
fn rocm_reexports_are_callable_at_crate_root() {
    let count = crate::rocm_device_count();
    assert_eq!(crate::rocm_is_available(), count > 0);
    let _ver = crate::rocm_driver_version();
    assert!(!crate::rocm_device_name(0).is_empty());
}

#[test]
fn wave7_dispatch_cpu_and_meta_smoke_checks() {
    use fire_types::Strides;

    let shape = Shape::new(&[4]);
    let strides = Strides::contiguous(&shape);
    let f32_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let cpu_buf = StorageBuffer::from_bytes(Device::Cpu, &f32_bytes).expect("cpu buf");
    let vx = TensorView {
        buf: &cpu_buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };

    let cs = run_cumsum(vx, 0).expect("cpu cumsum");
    assert_eq!(cs.copy_to_host_f32().unwrap(), vec![1.0, 3.0, 6.0, 10.0]);

    let cp = run_cumprod(vx, 0).expect("cpu cumprod");
    assert_eq!(cp.copy_to_host_f32().unwrap(), vec![1.0, 2.0, 6.0, 24.0]);

    let fl = run_flip(vx, &[0]).expect("cpu flip");
    assert_eq!(fl.copy_to_host_f32().unwrap(), vec![4.0, 3.0, 2.0, 1.0]);

    let rl = run_roll(vx, &[1], Some(&[0])).expect("cpu roll");
    assert_eq!(rl.copy_to_host_f32().unwrap(), vec![4.0, 1.0, 2.0, 3.0]);

    // Meta dry-run returns exact logical byte sizes with zero allocation.
    let meta_a = meta::empty_output(&Shape::new(&[2, 3]), DType::F8E4M3Fn);
    let meta_b = meta::empty_output(&Shape::new(&[3, 4]), DType::F8E4M3Fn);
    let sa = Shape::new(&[2, 3]);
    let sb = Shape::new(&[3, 4]);
    let sta = Strides::contiguous(&sa);
    let stb = Strides::contiguous(&sb);
    let va = TensorView {
        buf: &meta_a,
        shape: &sa,
        strides: &sta,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let vb = TensorView {
        buf: &meta_b,
        shape: &sb,
        strides: &stb,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let mm = run_scaled_mm(va, vb, 1.0, 1.0, None, DType::BF16, false).expect("meta scaled_mm");
    assert_eq!(mm.device(), Device::Meta);
    assert_eq!(mm.byte_len(), 2 * 4 * 2);
}

#[test]
fn f64_scalar_exact_integer_preservation_cpu_and_igpu() {
    use fire_types::Strides;

    let devices: Vec<Device> = if crate::igpu_is_available() {
        vec![Device::Cpu, Device::Igpu]
    } else {
        vec![Device::Cpu]
    };

    let i32_big: i32 = 16_777_217; // 2^24 + 1 (not exactly representable in f32!)
    let i64_big: i64 = 1_000_000_000_003; // > 2^39 (heavily truncated if cast to f32!)

    let shape = Shape::new(&[4]);
    let strides = Strides::contiguous(&shape);
    let idx_shape = Shape::new(&[1]);
    let idx_strides = Strides::contiguous(&idx_shape);
    let idx_bytes: Vec<u8> = 2i64.to_le_bytes().to_vec();

    for dev in devices {
        let idx_buf = StorageBuffer::from_bytes(dev, &idx_bytes).expect("idx buf");
        let v_idx = TensorView {
            buf: &idx_buf,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::I64,
        };

        // --- I32: 16_777_217 ---
        let x32_buf = StorageBuffer::alloc_zeroed(dev, 4 * 4).expect("x32");
        let vx32 = TensorView {
            buf: &x32_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::I32,
        };

        let sc32 = run_scatter_scalar(vx32, 0, v_idx, f64::from(i32_big))
            .expect("scatter_scalar i32")
            .copy_to_host_i32()
            .expect("d2h");
        assert_eq!(sc32, vec![0, 0, i32_big, 0], "dev={dev}");

        let fl32 = run_index_fill(vx32, 0, v_idx, f64::from(i32_big))
            .expect("index_fill i32")
            .copy_to_host_i32()
            .expect("d2h");
        assert_eq!(fl32, vec![0, 0, i32_big, 0], "dev={dev}");

        let src32_one = StorageBuffer::from_bytes(dev, &1i32.to_le_bytes()).expect("src32 1");
        let v_src32_one = TensorView {
            buf: &src32_one,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let ia32 = run_index_add(vx32, 0, v_idx, v_src32_one, f64::from(i32_big))
            .expect("index_add i32 alpha=2^24+1")
            .copy_to_host_i32()
            .expect("d2h");
        assert_eq!(ia32, vec![0, 0, i32_big, 0], "dev={dev}");

        // --- I64: 1_000_000_000_003 ---
        let x64_buf = StorageBuffer::alloc_zeroed(dev, 4 * 8).expect("x64");
        let vx64 = TensorView {
            buf: &x64_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::I64,
        };

        let sc64 = run_scatter_scalar(vx64, 0, v_idx, i64_big as f64)
            .expect("scatter_scalar i64")
            .copy_to_host_i64()
            .expect("d2h");
        assert_eq!(sc64, vec![0, 0, i64_big, 0], "dev={dev}");

        let fl64 = run_index_fill(vx64, 0, v_idx, i64_big as f64)
            .expect("index_fill i64")
            .copy_to_host_i64()
            .expect("d2h");
        assert_eq!(fl64, vec![0, 0, i64_big, 0], "dev={dev}");

        let src64_one = StorageBuffer::from_bytes(dev, &1i64.to_le_bytes()).expect("src64 1");
        let v_src64_one = TensorView {
            buf: &src64_one,
            shape: &idx_shape,
            strides: &idx_strides,
            offset: 0,
            dtype: DType::I64,
        };
        let ia64 = run_index_add(vx64, 0, v_idx, v_src64_one, i64_big as f64)
            .expect("index_add i64 alpha=1e12+3")
            .copy_to_host_i64()
            .expect("d2h");
        assert_eq!(ia64, vec![0, 0, i64_big, 0], "dev={dev}");
    }
}

#[test]
fn igpu_zero_fallback_for_ints_fp8_and_f64_scatter_fill() {
    use fire_types::Strides;

    if !crate::igpu_is_available() {
        return;
    }

    let fb_before = crate::execution_stats().cpu_fallback_ops;
    let igpu_before = crate::execution_stats().igpu_ops;

    let shape = Shape::new(&[4]);
    let strides = Strides::contiguous(&shape);
    let idx_shape = Shape::new(&[2]);
    let idx_strides = Strides::contiguous(&idx_shape);
    let idx_bytes: Vec<u8> = [0i64, 2i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx_buf = StorageBuffer::from_bytes(Device::Igpu, &idx_bytes).expect("idx");
    let v_idx = TensorView {
        buf: &idx_buf,
        shape: &idx_shape,
        strides: &idx_strides,
        offset: 0,
        dtype: DType::I64,
    };

    // 1) I32 scatter_add & index_add
    let x32 = StorageBuffer::alloc_zeroed(Device::Igpu, 16).expect("x32");
    let src32_bytes: Vec<u8> = [5i32, 7i32].iter().flat_map(|v| v.to_le_bytes()).collect();
    let s32 = StorageBuffer::from_bytes(Device::Igpu, &src32_bytes).expect("s32");
    let vx32 = TensorView {
        buf: &x32,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::I32,
    };
    let vs32 = TensorView {
        buf: &s32,
        shape: &idx_shape,
        strides: &idx_strides,
        offset: 0,
        dtype: DType::I32,
    };
    assert_eq!(
        run_scatter_add_hp(vx32, 0, v_idx, vs32)
            .expect("i32 scatter_add")
            .copy_to_host_i32()
            .unwrap(),
        vec![5, 0, 7, 0]
    );
    assert_eq!(
        run_index_add(vx32, 0, v_idx, vs32, 2.0)
            .expect("i32 index_add")
            .copy_to_host_i32()
            .unwrap(),
        vec![10, 0, 14, 0]
    );

    // 2) I64 scatter_add & index_add
    let x64 = StorageBuffer::alloc_zeroed(Device::Igpu, 32).expect("x64");
    let src64_bytes: Vec<u8> = [100i64, 200i64]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let s64 = StorageBuffer::from_bytes(Device::Igpu, &src64_bytes).expect("s64");
    let vx64 = TensorView {
        buf: &x64,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::I64,
    };
    let vs64 = TensorView {
        buf: &s64,
        shape: &idx_shape,
        strides: &idx_strides,
        offset: 0,
        dtype: DType::I64,
    };
    assert_eq!(
        run_scatter_add_hp(vx64, 0, v_idx, vs64)
            .expect("i64 scatter_add")
            .copy_to_host_i64()
            .unwrap(),
        vec![100, 0, 200, 0]
    );
    assert_eq!(
        run_index_add(vx64, 0, v_idx, vs64, 3.0)
            .expect("i64 index_add")
            .copy_to_host_i64()
            .unwrap(),
        vec![300, 0, 600, 0]
    );

    // 3) F8E4M3Fn cumsum, scatter_add, index_add, and FP8-bias scaled_mm
    let fp8_vals = [
        DType::f32_to_f8e4m3fn_bits(1.0),
        DType::f32_to_f8e4m3fn_bits(2.0),
        DType::f32_to_f8e4m3fn_bits(3.0),
        DType::f32_to_f8e4m3fn_bits(4.0),
    ];
    let x_fp8 = StorageBuffer::from_bytes(Device::Igpu, &fp8_vals).expect("x_fp8");
    let vx_fp8 = TensorView {
        buf: &x_fp8,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let cs_fp8 = run_cumsum(vx_fp8, 0)
        .expect("fp8 cumsum")
        .copy_to_host_bytes()
        .unwrap();
    let cs_f32: Vec<f32> = cs_fp8
        .into_iter()
        .map(DType::f8e4m3fn_bits_to_f32)
        .collect();
    assert_eq!(cs_f32, vec![1.0, 3.0, 6.0, 10.0]);

    let s_fp8 = StorageBuffer::from_bytes(Device::Igpu, &fp8_vals[..2]).expect("s_fp8");
    let vs_fp8 = TensorView {
        buf: &s_fp8,
        shape: &idx_shape,
        strides: &idx_strides,
        offset: 0,
        dtype: DType::F8E4M3Fn,
    };
    let _ = run_scatter_add_hp(vx_fp8, 0, v_idx, vs_fp8).expect("fp8 scatter_add");
    let _ = run_index_add(vx_fp8, 0, v_idx, vs_fp8, 1.0).expect("fp8 index_add");

    // 4) F64 scatter_scalar & index_fill natively on iGPU
    let x_f64 = StorageBuffer::alloc_zeroed(Device::Igpu, 32).expect("x_f64");
    let vx_f64 = TensorView {
        buf: &x_f64,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F64,
    };
    let pi = std::f64::consts::PI;
    assert_eq!(
        run_scatter_scalar(vx_f64, 0, v_idx, pi)
            .expect("f64 scatter_scalar")
            .copy_to_host_f64()
            .unwrap(),
        vec![pi, 0.0, pi, 0.0]
    );
    assert_eq!(
        run_index_fill(vx_f64, 0, v_idx, pi)
            .expect("f64 index_fill")
            .copy_to_host_f64()
            .unwrap(),
        vec![pi, 0.0, pi, 0.0]
    );

    let fb_after = crate::execution_stats().cpu_fallback_ops;
    let igpu_after = crate::execution_stats().igpu_ops;
    assert_eq!(
        fb_after - fb_before,
        0,
        "all I32/I64/F8E4M3Fn/F64 native ops must have ZERO CPU fallbacks"
    );
    assert!(igpu_after >= igpu_before + 9);
}

#[test]
fn meta_scatter_and_index_ops_validate_shapes_and_overflow() {
    use fire_types::Strides;

    let s_2x3 = Shape::new(&[2, 3]);
    let st_2x3 = Strides::contiguous(&s_2x3);
    let meta_x = meta::empty_output(&s_2x3, DType::F32);
    let vx = TensorView {
        buf: &meta_x,
        shape: &s_2x3,
        strides: &st_2x3,
        offset: 0,
        dtype: DType::F32,
    };

    // Wrong rank index for scatter/scatter_scalar/scatter_add (1-D index vs 2-D self)
    let s_2 = Shape::new(&[2]);
    let st_2 = Strides::contiguous(&s_2);
    let meta_idx_1d = meta::empty_output(&s_2, DType::I64);
    let v_idx_1d = TensorView {
        buf: &meta_idx_1d,
        shape: &s_2,
        strides: &st_2,
        offset: 0,
        dtype: DType::I64,
    };
    assert!(matches!(
        run_scatter(vx, 0, v_idx_1d, vx),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        run_scatter_scalar(vx, 0, v_idx_1d, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        run_scatter_add_hp(vx, 0, v_idx_1d, vx),
        Err(FireError::ShapeMismatch(_))
    ));

    // 2-D index must be rejected by index_add, index_copy, index_fill on Meta
    let meta_idx_2d = meta::empty_output(&s_2x3, DType::I64);
    let v_idx_2d = TensorView {
        buf: &meta_idx_2d,
        shape: &s_2x3,
        strides: &st_2x3,
        offset: 0,
        dtype: DType::I64,
    };
    assert!(matches!(
        run_index_add(vx, 0, v_idx_2d, vx, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        run_index_copy(vx, 0, v_idx_2d, vx),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        run_index_fill(vx, 0, v_idx_2d, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));

    // Valid 1-D index length 2 with mismatched source shape [1, 3] for dim 0
    let s_1x3 = Shape::new(&[1, 3]);
    let st_1x3 = Strides::contiguous(&s_1x3);
    let meta_bad_src = meta::empty_output(&s_1x3, DType::F32);
    let v_bad_src = TensorView {
        buf: &meta_bad_src,
        shape: &s_1x3,
        strides: &st_1x3,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(matches!(
        run_index_add(vx, 0, v_idx_1d, v_bad_src, 1.0),
        Err(FireError::ShapeMismatch(_))
    ));
    assert!(matches!(
        run_index_copy(vx, 0, v_idx_1d, v_bad_src),
        Err(FireError::ShapeMismatch(_))
    ));

    // Overflowing byte sizes on Meta must return Err (never silently saturate).
    let huge_classes = (usize::MAX / 8) + 1;
    assert!(run_one_hot(v_idx_1d, huge_classes).is_err());
    assert!(run_repeat(vx, &[usize::MAX / 4, 1]).is_err());
}

#[test]
fn scaled_mm_k_zero_nan_and_inf_scale_parity_cpu_and_igpu() {
    use fire_types::Strides;

    let devices: Vec<Device> = if crate::igpu_is_available() {
        vec![Device::Cpu, Device::Igpu]
    } else {
        vec![Device::Cpu]
    };

    let sa = Shape::new(&[2, 0]);
    let sb = Shape::new(&[0, 3]);
    let sta = Strides::contiguous(&sa);
    let stb = Strides::contiguous(&sb);

    for dev in devices {
        let a = StorageBuffer::alloc_zeroed(dev, 0).expect("a");
        let b = StorageBuffer::alloc_zeroed(dev, 0).expect("b");
        let va = TensorView {
            buf: &a,
            shape: &sa,
            strides: &sta,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };
        let vb = TensorView {
            buf: &b,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::F8E4M3Fn,
        };

        let out_nan = run_scaled_mm(va, vb, f32::NAN, 1.0, None, DType::F32, false)
            .expect("k=0 nan scale")
            .copy_to_host_f32()
            .expect("d2h");
        assert!(
            out_nan.iter().all(|v| v.is_nan()),
            "k=0 with NaN scale must yield NaN on {dev}, got {out_nan:?}"
        );

        let out_inf = run_scaled_mm(va, vb, f32::INFINITY, 1.0, None, DType::F32, false)
            .expect("k=0 inf scale")
            .copy_to_host_f32()
            .expect("d2h");
        assert!(
            out_inf.iter().all(|v| v.is_nan()),
            "k=0 with Inf scale must yield 0.0*Inf = NaN on {dev}, got {out_inf:?}"
        );
    }
}

#[test]
fn fp8_quantize_dual_and_pair_cuda_dispatch_validation_and_mock_parity() {
    use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};
    use fire_types::Strides;

    let ord = 971usize;
    let ord_other = 972usize;
    let ctx = new_mock_cuda_context(ord).expect("mock cuda 971");
    let _guard = MockCudaContextGuard::install(ord, ctx.clone());
    let ctx_other = new_mock_cuda_context(ord_other).expect("mock cuda 972");
    let _guard_other = MockCudaContextGuard::install(ord_other, ctx_other.clone());

    let shape = Shape::new(&[4, 6]);
    let strides = Strides::contiguous(&shape);
    let a_bytes: Vec<u8> = (0..24)
        .flat_map(|i| ((i as f32) * 0.5 - 5.0).to_le_bytes())
        .collect();
    let b_bytes: Vec<u8> = (0..24)
        .flat_map(|i| ((i as f32) * -0.75 + 4.0).to_le_bytes())
        .collect();

    let cpu_buf = StorageBuffer::from_bytes(Device::Cpu, &a_bytes).expect("cpu");
    let cuda_a = StorageBuffer::Cuda(ctx.alloc_from_bytes(&a_bytes).expect("cuda a"));
    let cuda_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&b_bytes).expect("cuda b"));
    let cuda_other = StorageBuffer::Cuda(ctx_other.alloc_from_bytes(&b_bytes).expect("cuda other"));

    let v_cpu = TensorView {
        buf: &cpu_buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    let v_a = TensorView {
        buf: &cuda_a,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    let v_b = TensorView {
        buf: &cuda_b,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };
    let v_other = TensorView {
        buf: &cuda_other,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };

    assert!(matches!(
        run_fp8_quantize_dual_cuda(v_cpu, DType::F8E4M3Fn),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        run_fp8_quantize_pair_cuda(v_cpu, v_cpu, DType::F8E4M3Fn, false, false),
        Err(FireError::DeviceMismatch(_))
    ));
    assert!(matches!(
        run_fp8_quantize_pair_cuda(v_a, v_other, DType::F8E4M3Fn, false, false),
        Err(FireError::DeviceMismatch(_))
    ));

    let (ref_aq, ref_ainv) =
        crate::run_fp8_quantize_cuda(v_a, DType::F8E4M3Fn, false).expect("ref aq");
    let (ref_aqt, _) = crate::run_fp8_quantize_cuda(v_a, DType::F8E4M3Fn, true).expect("ref aqt");
    let (ref_bq, ref_binv) =
        crate::run_fp8_quantize_cuda(v_b, DType::F8E4M3Fn, false).expect("ref bq");
    let (ref_bqt, _) = crate::run_fp8_quantize_cuda(v_b, DType::F8E4M3Fn, true).expect("ref bqt");

    let ops_before = crate::execution_stats().cuda_ops;
    let (dq, dqt, dinv) = run_fp8_quantize_dual_cuda(v_a, DType::F8E4M3Fn).expect("dual dispatch");
    assert_eq!(dq.device(), Device::Cuda(ord));
    assert_eq!(dqt.device(), Device::Cuda(ord));
    assert_eq!(dinv.device(), Device::Cuda(ord));
    assert_eq!(
        dq.copy_to_host_bytes().expect("dq"),
        ref_aq.copy_to_host_bytes().expect("ref aq")
    );
    assert_eq!(
        dqt.copy_to_host_bytes().expect("dqt"),
        ref_aqt.copy_to_host_bytes().expect("ref aqt")
    );
    assert_eq!(
        dinv.copy_to_host_bytes().expect("dinv"),
        ref_ainv.copy_to_host_bytes().expect("ref ainv")
    );

    let (aq, aqt, ainv, bq, bqt, binv) =
        run_fp8_quantize_pair_cuda(v_a, v_b, DType::F8E4M3Fn, true, true).expect("pair dispatch");
    assert_eq!(aq.device(), Device::Cuda(ord));
    assert_eq!(bq.device(), Device::Cuda(ord));
    assert_eq!(
        aq.copy_to_host_bytes().expect("aq"),
        ref_aq.copy_to_host_bytes().expect("ref aq")
    );
    assert_eq!(
        aqt.expect("aqt").copy_to_host_bytes().expect("aqt d2h"),
        ref_aqt.copy_to_host_bytes().expect("ref aqt")
    );
    assert_eq!(
        ainv.copy_to_host_bytes().expect("ainv"),
        ref_ainv.copy_to_host_bytes().expect("ref ainv")
    );
    assert_eq!(
        bq.copy_to_host_bytes().expect("bq"),
        ref_bq.copy_to_host_bytes().expect("ref bq")
    );
    assert_eq!(
        bqt.expect("bqt").copy_to_host_bytes().expect("bqt d2h"),
        ref_bqt.copy_to_host_bytes().expect("ref bqt")
    );
    assert_eq!(
        binv.copy_to_host_bytes().expect("binv"),
        ref_binv.copy_to_host_bytes().expect("ref binv")
    );
    assert!(crate::execution_stats().cuda_ops >= ops_before + 2);
}
