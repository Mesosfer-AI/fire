use super::*;
use fire_alloc::ExternalCpuBuffer;

/// Builds an intentionally 1-byte-misaligned (`ptr % 4 == 1`) `StorageBuffer::Cpu`
/// wrapping `payload` inside a heap-allocated `Vec<u8>` freed by its custom deleter.
fn misaligned_external_cpu_buffer(payload: &[u8]) -> StorageBuffer {
    // SAFETY: Passed as the `ExternalCpuBuffer` deleter; `ctx` is either null or the raw
    // pointer produced by `Box::into_raw(Box::new(backing))` below and freed exactly once.
    unsafe extern "C" fn drop_backing_vec(ctx: *mut std::ffi::c_void) {
        if !ctx.is_null() {
            // SAFETY: `ctx` was produced by `Box::into_raw(Box::new(backing))`.
            let _ = unsafe { Box::from_raw(ctx.cast::<Vec<u8>>()) };
        }
    }

    // Allocate with extra slack so we can pick an offset with `addr % 4 == 1`.
    let mut backing = vec![0xAAu8; payload.len() + 8];
    let base = backing.as_ptr() as usize;
    let shift = (5 - (base % 4)) % 4;
    let shift = if shift == 0 { 1 } else { shift };
    assert_eq!(
        (base + shift) % 4,
        1,
        "test buffer must be 1-byte misaligned"
    );
    backing[shift..shift + payload.len()].copy_from_slice(payload);

    let raw_box = Box::into_raw(Box::new(backing));
    // SAFETY: `raw_box` owns the `Vec<u8>` until `drop_backing_vec` runs; `ptr` points inside
    // its allocation for `payload.len()` bytes.
    let data_ptr = unsafe { (*raw_box).as_mut_ptr().add(shift) };
    assert_eq!((data_ptr as usize) % 4, 1);
    // SAFETY: `data_ptr` is valid for `payload.len()` bytes inside the boxed `Vec<u8>` owned
    // by `raw_box`, and `drop_backing_vec` reclaims `raw_box` on drop.
    let ext = unsafe {
        ExternalCpuBuffer::from_raw(
            data_ptr,
            payload.len(),
            raw_box.cast::<std::ffi::c_void>(),
            Some(drop_backing_vec),
        )
    };
    StorageBuffer::Cpu(PooledCpuBuffer::from_external(ext))
}

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[test]
fn unaligned_external_cpu_buffer_works_across_host_copy_and_compute_ops() {
    let f_vals = [1.0f32, -2.0, 3.0, 4.0];
    let g_vals = [2.0f32, 1.0, -1.0, 0.5];
    let i_vals = [10i32, -20, 16_777_217, i32::MAX];

    let buf_f = misaligned_external_cpu_buffer(&f32_bytes(&f_vals));
    let buf_g = misaligned_external_cpu_buffer(&f32_bytes(&g_vals));
    let buf_i = misaligned_external_cpu_buffer(&i32_bytes(&i_vals));

    // 1) copy_to_host_f32 / copy_to_host_i32 must decode unaligned bytes without panicking.
    assert_eq!(buf_f.copy_to_host_f32().expect("unaligned f32"), f_vals);
    assert_eq!(buf_i.copy_to_host_i32().expect("unaligned i32"), i_vals);

    let shape_1d = Shape::new(&[4]);
    let strides_1d = Strides::contiguous(&shape_1d);
    let vx = TensorView {
        buf: &buf_f,
        shape: &shape_1d,
        strides: &strides_1d,
        offset: 0,
        dtype: DType::F32,
    };
    let vy = TensorView {
        buf: &buf_g,
        shape: &shape_1d,
        strides: &strides_1d,
        offset: 0,
        dtype: DType::F32,
    };

    // 2) run_unary (Neg)
    let neg = run_unary(UnaryOp::Neg, vx)
        .expect("unaligned unary")
        .copy_to_host_f32()
        .expect("d2h");
    assert_eq!(neg, vec![-1.0, 2.0, -3.0, -4.0]);

    // 3) run_binary (Add)
    let add = run_binary(BinaryOp::Add, vx, vy, &shape_1d)
        .expect("unaligned binary")
        .copy_to_host_f32()
        .expect("d2h");
    assert_eq!(add, vec![3.0, -1.0, 2.0, 4.5]);

    // 4) run_clamp
    let clamped = run_clamp(vx, Some(0.0), Some(3.0))
        .expect("unaligned clamp")
        .copy_to_host_f32()
        .expect("d2h");
    assert_eq!(clamped, vec![1.0, 0.0, 3.0, 3.0]);

    // 5) run_atan2
    let atan2_out = run_atan2(vx, vy)
        .expect("unaligned atan2")
        .copy_to_host_f32()
        .expect("d2h");
    for (idx, (&a, &b)) in f_vals.iter().zip(g_vals.iter()).enumerate() {
        assert!((atan2_out[idx] - a.atan2(b)).abs() < 1e-6);
    }

    // 6) run_lerp_scalar
    let lerp_out = run_lerp_scalar(vx, vy, 0.5)
        .expect("unaligned lerp")
        .copy_to_host_f32()
        .expect("d2h");
    assert_eq!(lerp_out, vec![1.5, -0.5, 1.0, 2.25]);

    // 7) run_matmul (2x2 @ 2x2)
    let shape_2d = Shape::new(&[2, 2]);
    let strides_2d = Strides::contiguous(&shape_2d);
    let va = TensorView {
        buf: &buf_f,
        shape: &shape_2d,
        strides: &strides_2d,
        offset: 0,
        dtype: DType::F32,
    };
    let vb = TensorView {
        buf: &buf_g,
        shape: &shape_2d,
        strides: &strides_2d,
        offset: 0,
        dtype: DType::F32,
    };
    let (mm_shape, mm_buf) = run_matmul(va, vb).expect("unaligned matmul");
    assert_eq!(mm_shape.dims(), &[2, 2]);
    let mm = mm_buf.copy_to_host_f32().expect("d2h");
    // [[1, -2], [3, 4]] @ [[2, 1], [-1, 0.5]] = [[4, 0], [2, 5]]
    assert_eq!(mm, vec![4.0, 0.0, 2.0, 5.0]);
}

#[test]
fn set_profiler_hook_drops_previous_outside_lock_and_updates_active_flag() {
    use std::sync::atomic::AtomicUsize;

    struct ReentrantDropGuard {
        dropped: Arc<AtomicUsize>,
    }
    impl Drop for ReentrantDropGuard {
        fn drop(&mut self) {
            // Would deadlock if `set_profiler_hook` dropped `prev` while holding the write lock.
            emit_profiler_event("drop_reentry", Device::Cpu, 1, 8);
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }
    struct ResetHookOnExit;
    impl Drop for ResetHookOnExit {
        fn drop(&mut self) {
            set_profiler_hook(None);
        }
    }
    let _reset = ResetHookOnExit;

    let dropped = Arc::new(AtomicUsize::new(0));
    let seen_a = Arc::new(AtomicUsize::new(0));
    let seen_b = Arc::new(AtomicUsize::new(0));

    let guard_a = ReentrantDropGuard {
        dropped: Arc::clone(&dropped),
    };
    let seen_a_cb = Arc::clone(&seen_a);
    set_profiler_hook(Some(Arc::new(move |op, _, _, _| {
        let _keep = &guard_a;
        if op == "probe_a" {
            seen_a_cb.fetch_add(1, Ordering::SeqCst);
        }
    })));
    assert!(PROFILER_ACTIVE.load(Ordering::Acquire));
    emit_profiler_event("probe_a", Device::Cpu, 0, 0);
    assert_eq!(seen_a.load(Ordering::SeqCst), 1);

    // Replacing hook A with hook B must drop hook A outside the write lock, allowing
    // hook A's Drop to emit into hook B without deadlocking.
    let seen_b_cb = Arc::clone(&seen_b);
    set_profiler_hook(Some(Arc::new(move |op, _, _, _| {
        if op == "drop_reentry" {
            seen_b_cb.fetch_add(1, Ordering::SeqCst);
        }
    })));
    assert_eq!(dropped.load(Ordering::SeqCst), 1);
    assert_eq!(seen_b.load(Ordering::SeqCst), 1);

    set_profiler_hook(None);
    assert!(!PROFILER_ACTIVE.load(Ordering::Acquire));
}

#[test]
fn storage_buffer_rocm_mock_roundtrip_and_unavailable_guards() {
    let drv = rocm::pool::mock_vram::mock_driver();
    let ctx = rocm::RocmContext::from_parts(0, drv, None, None, None).expect("mock rocm ctx");

    let f_vals = [1.5f32, -2.25, 3.0, 4.75];
    let mut sb_f = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&f32_bytes(&f_vals))
            .expect("alloc f32 rocm"),
    );
    assert_eq!(sb_f.device(), Device::Rocm(0));
    assert_eq!(sb_f.byte_len(), 16);
    assert_eq!(sb_f.copy_to_host_f32().expect("d2h f32"), f_vals);

    let f_vals2 = [9.0f32, -8.5, 7.25, 6.0];
    sb_f.write_from_host_bytes(&f32_bytes(&f_vals2))
        .expect("h2d f32");
    assert_eq!(sb_f.copy_to_host_f32().expect("d2h f32 updated"), f_vals2);

    let mut sb_dst = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("alloc dst rocm"));
    sb_dst.copy_from_device(&sb_f).expect("d2d rocm");
    assert_eq!(sb_dst.copy_to_host_f32().expect("d2h dst"), f_vals2);

    let i32_vals = [-10i32, 0, 42, i32::MAX];
    let sb_i32 = StorageBuffer::Rocm(
        ctx.alloc_from_bytes(&i32_bytes(&i32_vals))
            .expect("alloc i32 rocm"),
    );
    assert_eq!(sb_i32.copy_to_host_i32().expect("d2h i32"), i32_vals);

    let i8_bytes = [0u8, 1u8, 0xFFu8, 0x80u8];
    let sb_i8 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i8_bytes).expect("alloc i8 rocm"));
    assert_eq!(
        sb_i8.copy_to_host_i8().expect("d2h i8"),
        vec![0i8, 1, -1, -128]
    );
    assert_eq!(
        sb_i8.copy_to_host_bool().expect("d2h bool"),
        vec![false, true, true, true]
    );

    let i64_vals = [-9_000_000_000i64, 123_456_789_012i64];
    let mut i64_bytes = Vec::with_capacity(16);
    for v in i64_vals {
        i64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sb_i64 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i64_bytes).expect("alloc i64 rocm"));
    assert_eq!(sb_i64.copy_to_host_i64().expect("d2h i64"), i64_vals);

    let f64_vals = [1.25f64, -3.5f64];
    let mut f64_bytes = Vec::with_capacity(16);
    for v in f64_vals {
        f64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sb_f64 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f64_bytes).expect("alloc f64 rocm"));
    assert_eq!(sb_f64.copy_to_host_f64().expect("d2h f64"), f64_vals);

    // Unavailable CUDA / ROCm devices must return BackendUnavailable cleanly (never panic).
    if !cuda::cuda_is_available() {
        assert!(matches!(
            StorageBuffer::alloc_zeroed(Device::Cuda(0), 16),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            StorageBuffer::from_bytes(Device::Cuda(0), &[1, 2, 3, 4]),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            synchronize(Device::Cuda(0)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert_eq!(memory_stats(Device::Cuda(0)).active_bytes, 0);
        reset_peak_memory(Device::Cuda(0));
        empty_cache(Device::Cuda(0));
    }
    if !rocm::rocm_is_available() {
        assert!(matches!(
            StorageBuffer::alloc_zeroed(Device::Rocm(0), 16),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            StorageBuffer::from_bytes(Device::Rocm(0), &[1, 2, 3, 4]),
            Err(FireError::BackendUnavailable(_))
        ));
        assert!(matches!(
            synchronize(Device::Rocm(0)),
            Err(FireError::BackendUnavailable(_))
        ));
        assert_eq!(memory_stats(Device::Rocm(0)).active_bytes, 0);
        reset_peak_memory(Device::Rocm(0));
        empty_cache(Device::Rocm(0));
    }
}

#[test]
fn pinned_storage_buffer_async_copy_and_new_int_host_copies() {
    let pz = StorageBuffer::alloc_pinned_zeroed(16).expect("pinned zeroed");
    assert!(pz.is_pinned());
    assert_eq!(pz.device(), Device::Cpu);
    assert_eq!(pz.byte_len(), 16);
    assert!(pz
        .copy_to_host_bytes()
        .expect("bytes")
        .iter()
        .all(|&b| b == 0));

    let unpinned = StorageBuffer::alloc_zeroed(Device::Cpu, 16).expect("unpinned");
    assert!(!unpinned.is_pinned());

    let i16_vals = [-32768i16, -1, 0, 1234, 32767];
    let mut i16_bytes = Vec::with_capacity(i16_vals.len() * 2);
    for v in i16_vals {
        i16_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sb_i16 = StorageBuffer::from_pinned_bytes(&i16_bytes).expect("pinned i16");
    assert!(sb_i16.is_pinned());
    assert_eq!(sb_i16.copy_to_host_i16().expect("host i16"), i16_vals);

    let u16_vals = [0u16, 1, 255, 65535];
    let mut u16_bytes = Vec::with_capacity(u16_vals.len() * 2);
    for v in u16_vals {
        u16_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sb_u16 = StorageBuffer::from_bytes(Device::Cpu, &u16_bytes).expect("u16");
    assert_eq!(sb_u16.copy_to_host_u16().expect("host u16"), u16_vals);

    let u32_vals = [0u32, 42, u32::MAX];
    let mut u32_bytes = Vec::with_capacity(u32_vals.len() * 4);
    for v in u32_vals {
        u32_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sb_u32 = StorageBuffer::from_bytes(Device::Cpu, &u32_bytes).expect("u32");
    assert_eq!(sb_u32.copy_to_host_u32().expect("host u32"), u32_vals);

    let u64_vals = [0u64, 9_000_000_000, u64::MAX];
    let mut u64_bytes = Vec::with_capacity(u64_vals.len() * 8);
    for v in u64_vals {
        u64_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let sb_u64 = StorageBuffer::from_bytes(Device::Cpu, &u64_bytes).expect("u64");
    assert_eq!(sb_u64.copy_to_host_u64().expect("host u64"), u64_vals);

    // Meta copy_to_device_async preserves zero-byte length and rejects materialization.
    let to_meta = sb_i16
        .copy_to_device_async(Device::Meta, true)
        .expect("cpu to meta");
    assert_eq!(to_meta.device(), Device::Meta);
    assert_eq!(to_meta.byte_len(), i16_bytes.len());
    assert!(matches!(
        to_meta.copy_to_device_async(Device::Cpu, true),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        to_meta.copy_to_host_i16(),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        to_meta.copy_to_host_u16(),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        to_meta.copy_to_host_u32(),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        to_meta.copy_to_host_u64(),
        Err(FireError::InvalidArgument(_))
    ));

    // Async D2H on mock ROCm buffer returns pinned host buffer with exact bytes.
    let drv = rocm::pool::mock_vram::mock_driver_with_async();
    let ctx = rocm::RocmContext::from_parts(0, drv, None, None, None).expect("mock rocm");
    let rocm_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&u32_bytes).expect("rocm alloc"));
    let d2h_async = rocm_buf
        .copy_to_device_async(Device::Cpu, true)
        .expect("rocm async d2h");
    assert!(d2h_async.is_pinned());
    assert_eq!(d2h_async.copy_to_host_u32().expect("d2h u32"), u32_vals);

    // Verify re-exported stream/event/graph symbols compile and work cleanly.
    let cs = current_cuda_stream(0);
    assert!(cs.is_default());
    let rs = current_rocm_stream(0);
    assert!(rs.is_default());
    let _cg = CudaGraph::new(0);
    let _hg = HipGraph::new(0);
}
