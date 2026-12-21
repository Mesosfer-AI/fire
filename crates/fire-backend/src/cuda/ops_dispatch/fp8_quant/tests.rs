use std::sync::Arc;

use fire_types::{DType, FireResult, Shape, Strides};

use super::launchers::Fp8AmaxBacking;
use super::{
    CUDA_FP8_QUANT_SRC, FP8_AMAX_RING_BYTES, FP8_AMAX_SLOT_BYTES, FP8_E4M3_MAX, FP8_E5M2_MAX,
    FP8_EPS,
};
use crate::cuda::ops_dispatch::new_mock_cuda_context;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CudaContext, FP8_AMAX_RING_SLOTS};
use crate::{StorageBuffer, TensorView};

fn encode_float_bytes(vals: &[f32], dtype: DType) -> Vec<u8> {
    match dtype {
        DType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        DType::F16 => vals
            .iter()
            .flat_map(|&v| DType::f32_to_f16_bits(v).to_le_bytes())
            .collect(),
        DType::BF16 => vals
            .iter()
            .flat_map(|&v| DType::f32_to_bf16_bits(v).to_le_bytes())
            .collect(),
        other => panic!("unsupported test input dtype {other}"),
    }
}

fn make_pattern_vals(len: usize, offset: usize, seed: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(offset + len);
    for i in 0..offset {
        out.push((i as f32 + 1.0) * 100.0);
    }
    for i in 0..len {
        let x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.25 + seed;
        out.push(x);
    }
    out
}

fn read_f32_scalar(buf: &CudaBuffer) -> f32 {
    let raw = buf.read_to_host_bytes().expect("inv_scale d2h");
    assert_eq!(raw.len(), 4);
    f32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]])
}

fn fp8_bits_is_nan(bits: u8, fp8_dtype: DType) -> bool {
    match fp8_dtype {
        DType::F8E4M3Fn => DType::f8e4m3fn_bits_to_f32(bits).is_nan(),
        DType::F8E5M2 => DType::f8e5m2_bits_to_f32(bits).is_nan(),
        other => panic!("unsupported fp8 dtype {other}"),
    }
}

#[test]
fn fp8_quant_cuda_source_is_standalone_and_declares_entries() {
    assert!(!CUDA_FP8_QUANT_SRC.contains("#include"));
    assert!(!CUDA_FP8_QUANT_SRC.contains("fire_cuda_fp8_quant_cast_t"));
    assert!(CUDA_FP8_QUANT_SRC.contains("__shared__ float s_scale;"));
    assert!(CUDA_FP8_QUANT_SRC.contains("cvt.rn.satfinite.e4m3x2.f32"));
    assert!(CUDA_FP8_QUANT_SRC.contains("cvt.rn.satfinite.e5m2x2.f32"));
    for entry in [
        "fire_cuda_fp8_amax",
        "fire_cuda_fp8_amax_pair",
        "fire_cuda_fp8_quant_cast",
        "fire_cuda_fp8_quant_dual",
    ] {
        assert!(!entry.contains("fused"));
        let sig = format!(r#"extern "C" __global__ void {entry}("#);
        assert!(
            CUDA_FP8_QUANT_SRC.contains(&sig),
            "missing kernel signature {sig}"
        );
    }
}

#[test]
fn fp8_dual_swizzle_is_bijective_transpose_with_zero_bank_conflicts() {
    let swz = |idx: usize| ((idx & 1) << 4) ^ (idx & 15);
    let mut smem = [[(usize::MAX, usize::MAX, usize::MAX); 64]; 16];

    // Verify store bijection and 0-way bank conflicts across all 8 warps.
    for (ty, row) in smem.iter_mut().enumerate() {
        let swz_s = swz(ty);
        for tx in 0..16 {
            for j in 0..4 {
                let col = (j * 16 + tx) ^ swz_s;
                assert!(col < 64);
                assert_eq!(row[col], (usize::MAX, usize::MAX, usize::MAX));
                row[col] = (tx, ty, j);
            }
        }
    }
    for warp in 0..8 {
        for j in 0..4 {
            let mut seen = [false; 32];
            for half in 0..2 {
                let ty = warp * 2 + half;
                let swz_s = swz(ty);
                for tx in 0..16 {
                    let col = (j * 16 + tx) ^ swz_s;
                    let bank = (ty * 64 + col) % 32;
                    assert!(!seen[bank], "store bank conflict at warp={warp} j={j}");
                    seen[bank] = true;
                }
            }
            assert!(seen.iter().all(|&b| b));
        }
    }

    // Verify transposed load identity and 0-way bank conflicts across all 8 warps.
    for ty in 0..16 {
        for (tx, row) in smem.iter().enumerate() {
            let swz_l = swz(tx);
            for k in 0..4 {
                let col = (k * 16 + ty) ^ swz_l;
                assert_eq!(row[col], (ty, tx, k));
            }
        }
    }
    for warp in 0..8 {
        for k in 0..4 {
            let mut seen = [false; 32];
            for half in 0..2 {
                let ty = warp * 2 + half;
                for tx in 0..16 {
                    let swz_l = swz(tx);
                    let col = (k * 16 + ty) ^ swz_l;
                    let bank = (tx * 64 + col) % 32;
                    assert!(!seen[bank], "load bank conflict at warp={warp} k={k}");
                    seen[bank] = true;
                }
            }
            assert!(seen.iter().all(|&b| b));
        }
    }
}

#[test]
fn fp8_amax_ring_batches_256_slots_and_protects_in_flight_leases() -> FireResult<()> {
    use std::ffi::{c_char, c_int};
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crate::cuda::async_rt::{set_current_cuda_stream, CudaGraph, CudaStream};
    use crate::cuda::driver::{
        CuDevice, CuDevicePtr, CuResult, CuStream, LoadedCudaDriver, CUDA_SUCCESS,
    };
    use crate::cuda::pool::mock_vram::{
        mock_async_symbols, mock_runtime_symbols, MOCK_ASYNC_TEST_LOCK,
    };

    static ASYNC_MEMSETS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn count_1024(c: *mut c_int) -> CuResult {
        // SAFETY: Valid output slot.
        unsafe { *c = 1024 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn dev_1024(d: *mut CuDevice, o: c_int) -> CuResult {
        if !(0..1024).contains(&o) {
            return 101;
        }
        // SAFETY: Valid output slot.
        unsafe { *d = o };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn ring_dev_name(
        name: *mut c_char,
        len: c_int,
        _dev: CuDevice,
    ) -> CuResult {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let label = b"Test L4 Ring\0";
        let n = label.len().min(len as usize);
        // SAFETY: Caller provides writable `name` buffer of at least `len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
        }
        CUDA_SUCCESS
    }
    unsafe extern "system" fn track_memset_async(
        ptr: CuDevicePtr,
        uc: u8,
        n: usize,
        st: CuStream,
    ) -> CuResult {
        ASYNC_MEMSETS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to mock async memset.
        unsafe { (mock_async_symbols().cu_memset_d8_async.unwrap())(ptr, uc, n, st) }
    }

    let _lock = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    ASYNC_MEMSETS.store(0, Ordering::Relaxed);

    let ord = 874usize;
    let mut r_syms = mock_runtime_symbols();
    r_syms.cu_device_get_count = count_1024;
    r_syms.cu_device_get = dev_1024;
    r_syms.cu_device_get_name = ring_dev_name;
    let mut a_syms = mock_async_symbols();
    a_syms.cu_memset_d8_async = Some(track_memset_async);
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(r_syms, a_syms));
    let ctx = CudaContext::from_parts(ord, Arc::clone(&drv), None, None, None)?;

    let prev = set_current_cuda_stream(CudaStream::default_for(ord));

    // 256 sequential acquisitions use 1 allocation + 1 async memset with 8-byte slot stride.
    let first = ctx.acquire_fp8_amax_slot(8)?;
    let base_ptr = first.ptr;
    drop(first);
    assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 1);
    for slot in 1..FP8_AMAX_RING_SLOTS {
        let lease = ctx.acquire_fp8_amax_slot(4)?;
        assert_eq!(lease.ptr, base_ptr + (slot * FP8_AMAX_SLOT_BYTES) as u64);
        drop(lease);
    }
    assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 1);

    // Call 257 wraps cleanly with 1 in-place async memset and reuses `base_ptr`.
    let wrap = ctx.acquire_fp8_amax_slot(8)?;
    assert_eq!(wrap.ptr, base_ptr);
    assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 2);

    // Hold `wrap` (in-flight slot 0) across exhaustion of the remaining 255 slots; wrap #2
    // must allocate a distinct epoch buffer rather than zeroing `wrap`'s live buffer.
    for _ in 1..FP8_AMAX_RING_SLOTS {
        let lease = ctx.acquire_fp8_amax_slot(4)?;
        drop(lease);
    }
    let next_epoch = ctx.acquire_fp8_amax_slot(8)?;
    assert_ne!(next_epoch.ptr, base_ptr);
    assert_eq!(ASYNC_MEMSETS.load(Ordering::Relaxed), 3);
    drop(wrap);
    drop(next_epoch);

    // Capturing stream bypasses the ring and allocates a dedicated per-call buffer.
    let graph = CudaGraph::new_with_driver(ord, Arc::clone(&drv));
    graph.capture_begin(None)?;
    let cap_lease = ctx.acquire_fp8_amax_slot(8)?;
    assert!(matches!(cap_lease._backing, Fp8AmaxBacking::Owned(_)));
    drop(cap_lease);
    graph.capture_end()?;

    // Non-default stream bypasses the ring as well.
    let user_stream = CudaStream::new_with_driver(ord, 0, Arc::clone(&drv))?;
    let _ = set_current_cuda_stream(user_stream);
    let nondef_lease = ctx.acquire_fp8_amax_slot(8)?;
    assert!(matches!(nondef_lease._backing, Fp8AmaxBacking::Owned(_)));
    drop(nondef_lease);

    let _ = set_current_cuda_stream(prev);

    // `empty_cache()` releases the ring slab cleanly.
    ctx.empty_cache();
    assert_eq!(ctx.memory_stats().active_bytes, 0);

    // Verify `Fp8AmaxRing` bypasses `CudaTrainingPlan` capture, replay, and arena retention.
    crate::cuda::pool::plan::begin_capture_for_pool(Arc::clone(&ctx.pool));
    let cap_slot = ctx.acquire_fp8_amax_slot(8)?;
    let cap_tensor = ctx.alloc_uninit(4096)?;
    drop(cap_slot);
    drop(cap_tensor);
    let frozen = crate::cuda::pool::plan::training_plan(2)?;
    assert_eq!(frozen[0], 4096); // only the 4096 B tensor recorded, never the 2048 B ring
    assert_eq!(frozen[2], 1);

    // Step 1 replay hits on cursor 0 with 0 misses despite `ring.buf` already warm.
    crate::cuda::pool::plan::training_plan(3)?;
    let rep1_slot = ctx.acquire_fp8_amax_slot(8)?;
    let rep1_tensor = ctx.alloc_uninit(4096)?;
    drop(rep1_slot);
    drop(rep1_tensor);
    let st1 = crate::cuda::pool::plan::training_plan(4)?;
    assert_eq!(st1[3], 1); // hits
    assert_eq!(st1[4], 0); // misses

    // Even after `empty_cache()`, re-allocating the ring during replay stays unplanned and
    // never retains the frozen training arena past `training_plan(0)`.
    ctx.empty_cache();
    crate::cuda::pool::plan::training_plan(3)?;
    let rep2_slot = ctx.acquire_fp8_amax_slot(8)?;
    let rep2_tensor = ctx.alloc_uninit(4096)?;
    drop(rep2_slot);
    drop(rep2_tensor);
    let st2 = crate::cuda::pool::plan::training_plan(4)?;
    assert_eq!(st2[3], 2); // hits
    assert_eq!(st2[4], 0); // misses

    crate::cuda::pool::plan::training_plan(0)?;
    assert_eq!(ctx.memory_stats().active_bytes, FP8_AMAX_RING_BYTES);
    ctx.empty_cache();
    assert_eq!(ctx.memory_stats().active_bytes, 0);
    drop(ctx);
    Ok(())
}

#[test]
fn run_fp8_quantize_mock_f32_f16_bf16_transpose_and_edge_cases() {
    let ctx = new_mock_cuda_context(71).expect("mock cuda");
    let shape = Shape::new(&[3, 5]);
    let strides = Strides::contiguous(&shape);
    let vals: Vec<f32> = (0..15).map(|i| (i as f32) * 1.5 - 7.0).collect();
    let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes).expect("alloc"));
    let view = TensorView {
        buf: &buf,
        shape: &shape,
        strides: &strides,
        offset: 0,
        dtype: DType::F32,
    };

    let (q_buf, s_buf) = ctx
        .run_fp8_quantize(view, DType::F8E4M3Fn, false)
        .expect("quant f32->e4m3");
    let q_bytes = q_buf.read_to_host_bytes().expect("q d2h");
    let inv_scale = read_f32_scalar(&s_buf);
    assert_eq!(q_bytes.len(), 15);
    let expected_inv = (14.0_f64 / 448.0_f64) as f32;
    assert!((inv_scale - expected_inv).abs() < 1e-6);

    let (qt_buf, st_buf) = ctx
        .run_fp8_quantize(view, DType::F8E5M2, true)
        .expect("quant transpose f32->e5m2");
    let qt_bytes = qt_buf.read_to_host_bytes().expect("qt d2h");
    let inv_t = read_f32_scalar(&st_buf);
    let (q_e5, _) = ctx
        .run_fp8_quantize(view, DType::F8E5M2, false)
        .expect("quant e5m2");
    let q_e5_bytes = q_e5.read_to_host_bytes().expect("q e5 d2h");
    for r in 0..3 {
        for c in 0..5 {
            assert_eq!(qt_bytes[c * 3 + r], q_e5_bytes[r * 5 + c]);
        }
    }
    assert!((inv_t - (14.0_f64 / 57344.0_f64) as f32).abs() < 1e-8);

    let empty_shape = Shape::new(&[0, 4]);
    let empty_strides = Strides::contiguous(&empty_shape);
    let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
    let empty_view = TensorView {
        buf: &empty_buf,
        shape: &empty_shape,
        strides: &empty_strides,
        offset: 0,
        dtype: DType::BF16,
    };
    let (eq, es) = ctx
        .run_fp8_quantize(empty_view, DType::F8E4M3Fn, true)
        .expect("empty quant");
    assert_eq!(eq.len(), 0);
    let empty_inv = read_f32_scalar(&es);
    assert_eq!(
        empty_inv.to_bits(),
        ((1e-12_f64 / 448.0_f64) as f32).to_bits()
    );

    let nan_bytes: Vec<u8> = [1.0f32, f32::NAN, -2.0f32]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let nan_shape = Shape::new(&[3]);
    let nan_strides = Strides::contiguous(&nan_shape);
    let nan_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&nan_bytes).expect("nan"));
    let nan_view = TensorView {
        buf: &nan_buf,
        shape: &nan_shape,
        strides: &nan_strides,
        offset: 0,
        dtype: DType::F32,
    };
    let (nq, ns) = ctx
        .run_fp8_quantize(nan_view, DType::F8E4M3Fn, false)
        .expect("nan quant");
    assert!(read_f32_scalar(&ns).is_nan());
    for b in nq.read_to_host_bytes().expect("nq d2h") {
        assert!(DType::f8e4m3fn_bits_to_f32(b).is_nan());
    }

    assert!(ctx
        .run_fp8_quantize(nan_view, DType::F8E4M3Fn, true)
        .is_err());
    assert!(ctx.run_fp8_quantize(view, DType::F32, false).is_err());
}

#[test]
fn run_fp8_quantize_dual_matches_single_across_shapes_dtypes_and_edge_cases() {
    let ctx = new_mock_cuda_context(72).expect("mock cuda");
    let cases: &[([usize; 2], usize)] = &[
        ([64, 64], 0),
        ([128, 192], 0),
        ([67, 71], 0),
        ([3, 5], 0),
        ([64, 64], 3),
        ([67, 71], 5),
        ([3, 5], 7),
    ];

    for in_dtype in [DType::F32, DType::F16, DType::BF16] {
        for fp8_dtype in [DType::F8E4M3Fn, DType::F8E5M2] {
            for &(dims, offset) in cases {
                let shape = Shape::new(&dims);
                let strides = Strides::contiguous(&shape);
                let vals = make_pattern_vals(dims[0] * dims[1], offset, 0.35);
                let bytes = encode_float_bytes(&vals, in_dtype);
                let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bytes).expect("alloc"));
                let view = TensorView {
                    buf: &buf,
                    shape: &shape,
                    strides: &strides,
                    offset,
                    dtype: in_dtype,
                };

                let (dq, dqt, dinv) = ctx
                    .run_fp8_quantize_dual(view, fp8_dtype)
                    .expect("dual quant");
                let (sq, sinv) = ctx
                    .run_fp8_quantize(view, fp8_dtype, false)
                    .expect("single q");
                let (sqt, stinv) = ctx
                    .run_fp8_quantize(view, fp8_dtype, true)
                    .expect("single qt");

                assert_eq!(
                    dq.read_to_host_bytes().expect("dq"),
                    sq.read_to_host_bytes().expect("sq"),
                    "q mismatch for {dims:?} off={offset} {in_dtype}->{fp8_dtype}"
                );
                assert_eq!(
                    dqt.read_to_host_bytes().expect("dqt"),
                    sqt.read_to_host_bytes().expect("sqt"),
                    "qt mismatch for {dims:?} off={offset} {in_dtype}->{fp8_dtype}"
                );
                assert_eq!(
                    read_f32_scalar(&dinv).to_bits(),
                    read_f32_scalar(&sinv).to_bits()
                );
                assert_eq!(
                    read_f32_scalar(&dinv).to_bits(),
                    read_f32_scalar(&stinv).to_bits()
                );
            }
        }
    }

    let empty_shape = Shape::new(&[0, 4]);
    let empty_strides = Strides::contiguous(&empty_shape);
    let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
    for in_dtype in [DType::F32, DType::F16, DType::BF16] {
        for (fp8_dtype, fp8_max) in [
            (DType::F8E4M3Fn, FP8_E4M3_MAX),
            (DType::F8E5M2, FP8_E5M2_MAX),
        ] {
            let empty_view = TensorView {
                buf: &empty_buf,
                shape: &empty_shape,
                strides: &empty_strides,
                offset: 0,
                dtype: in_dtype,
            };
            let (eq, eqt, einv) = ctx
                .run_fp8_quantize_dual(empty_view, fp8_dtype)
                .expect("empty dual");
            assert_eq!(eq.len(), 0);
            assert_eq!(eqt.len(), 0);
            assert_eq!(
                read_f32_scalar(&einv).to_bits(),
                ((FP8_EPS / fp8_max) as f32).to_bits()
            );
        }
    }

    let nan_shape = Shape::new(&[2, 3]);
    let nan_strides = Strides::contiguous(&nan_shape);
    let nan_vals = [1.0f32, -2.5, f32::NAN, 0.5, 3.0, -1.0];
    for in_dtype in [DType::F32, DType::F16, DType::BF16] {
        let nan_buf = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&encode_float_bytes(&nan_vals, in_dtype))
                .expect("nan buf"),
        );
        let nan_view = TensorView {
            buf: &nan_buf,
            shape: &nan_shape,
            strides: &nan_strides,
            offset: 0,
            dtype: in_dtype,
        };
        for fp8_dtype in [DType::F8E4M3Fn, DType::F8E5M2] {
            let (nq, nqt, ninv) = ctx
                .run_fp8_quantize_dual(nan_view, fp8_dtype)
                .expect("nan dual");
            assert!(read_f32_scalar(&ninv).is_nan());
            for b in nq.read_to_host_bytes().expect("nq") {
                assert!(fp8_bits_is_nan(b, fp8_dtype));
            }
            for b in nqt.read_to_host_bytes().expect("nqt") {
                assert!(fp8_bits_is_nan(b, fp8_dtype));
            }
        }
    }

    let s1d = Shape::new(&[6]);
    let st1d = Strides::contiguous(&s1d);
    let b1d = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&encode_float_bytes(&nan_vals, DType::F32))
            .expect("1d"),
    );
    let v1d = TensorView {
        buf: &b1d,
        shape: &s1d,
        strides: &st1d,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(ctx.run_fp8_quantize_dual(v1d, DType::F8E4M3Fn).is_err());

    let v2d = TensorView {
        buf: &b1d,
        shape: &nan_shape,
        strides: &nan_strides,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(ctx.run_fp8_quantize_dual(v2d, DType::F16).is_err());
}

#[test]
fn run_fp8_quantize_pair_all_modes_shapes_dtypes_offsets_empty_and_nan() {
    let ctx = new_mock_cuda_context(73).expect("mock cuda");
    let modes = [(false, false), (true, false), (false, true), (true, true)];
    let shape_pairs: &[([usize; 2], usize, [usize; 2], usize)] = &[
        ([64, 64], 0, [128, 192], 0),
        ([67, 71], 0, [3, 5], 0),
        ([64, 64], 3, [67, 71], 5),
        ([3, 5], 4, [64, 64], 0),
    ];
    let dtype_pairs = [
        (DType::F32, DType::F32),
        (DType::F16, DType::F16),
        (DType::BF16, DType::BF16),
        (DType::F16, DType::BF16),
    ];

    for (a_dtype, b_dtype) in dtype_pairs {
        for fp8_dtype in [DType::F8E4M3Fn, DType::F8E5M2] {
            for &(a_dims, a_off, b_dims, b_off) in shape_pairs {
                let a_shape = Shape::new(&a_dims);
                let a_strides = Strides::contiguous(&a_shape);
                let a_vals = make_pattern_vals(a_dims[0] * a_dims[1], a_off, 0.2);
                let a_buf = StorageBuffer::Cuda(
                    ctx.alloc_from_bytes(&encode_float_bytes(&a_vals, a_dtype))
                        .expect("a buf"),
                );
                let a_view = TensorView {
                    buf: &a_buf,
                    shape: &a_shape,
                    strides: &a_strides,
                    offset: a_off,
                    dtype: a_dtype,
                };

                let b_shape = Shape::new(&b_dims);
                let b_strides = Strides::contiguous(&b_shape);
                let b_vals = make_pattern_vals(b_dims[0] * b_dims[1], b_off, -0.45);
                let b_buf = StorageBuffer::Cuda(
                    ctx.alloc_from_bytes(&encode_float_bytes(&b_vals, b_dtype))
                        .expect("b buf"),
                );
                let b_view = TensorView {
                    buf: &b_buf,
                    shape: &b_shape,
                    strides: &b_strides,
                    offset: b_off,
                    dtype: b_dtype,
                };

                let (ref_aq, ref_ainv) = ctx
                    .run_fp8_quantize(a_view, fp8_dtype, false)
                    .expect("ref aq");
                let (ref_aqt, _) = ctx
                    .run_fp8_quantize(a_view, fp8_dtype, true)
                    .expect("ref aqt");
                let (ref_bq, ref_binv) = ctx
                    .run_fp8_quantize(b_view, fp8_dtype, false)
                    .expect("ref bq");
                let (ref_bqt, _) = ctx
                    .run_fp8_quantize(b_view, fp8_dtype, true)
                    .expect("ref bqt");

                let ref_aq_b = ref_aq.read_to_host_bytes().expect("ref aq d2h");
                let ref_aqt_b = ref_aqt.read_to_host_bytes().expect("ref aqt d2h");
                let ref_ainv_bits = read_f32_scalar(&ref_ainv).to_bits();
                let ref_bq_b = ref_bq.read_to_host_bytes().expect("ref bq d2h");
                let ref_bqt_b = ref_bqt.read_to_host_bytes().expect("ref bqt d2h");
                let ref_binv_bits = read_f32_scalar(&ref_binv).to_bits();

                for (need_a_t, need_b_t) in modes {
                    let (aq, aqt, ainv, bq, bqt, binv) = ctx
                        .run_fp8_quantize_pair(a_view, b_view, fp8_dtype, need_a_t, need_b_t)
                        .expect("pair quant");

                    assert_eq!(aq.read_to_host_bytes().expect("aq"), ref_aq_b);
                    assert_eq!(read_f32_scalar(&ainv).to_bits(), ref_ainv_bits);
                    match (need_a_t, aqt) {
                        (true, Some(t)) => {
                            assert_eq!(t.read_to_host_bytes().expect("aqt"), ref_aqt_b);
                        }
                        (false, None) => {}
                        other => panic!("unexpected a_qt state: {other:?}"),
                    }

                    assert_eq!(bq.read_to_host_bytes().expect("bq"), ref_bq_b);
                    assert_eq!(read_f32_scalar(&binv).to_bits(), ref_binv_bits);
                    match (need_b_t, bqt) {
                        (true, Some(t)) => {
                            assert_eq!(t.read_to_host_bytes().expect("bqt"), ref_bqt_b);
                        }
                        (false, None) => {}
                        other => panic!("unexpected b_qt state: {other:?}"),
                    }
                }
            }
        }
    }

    let empty_shape = Shape::new(&[0, 4]);
    let empty_strides = Strides::contiguous(&empty_shape);
    let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
    let empty_view = TensorView {
        buf: &empty_buf,
        shape: &empty_shape,
        strides: &empty_strides,
        offset: 0,
        dtype: DType::BF16,
    };
    let small_shape = Shape::new(&[3, 5]);
    let small_strides = Strides::contiguous(&small_shape);
    let small_vals = make_pattern_vals(15, 0, 0.1);
    let small_buf = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&encode_float_bytes(&small_vals, DType::F32))
            .expect("small"),
    );
    let small_view = TensorView {
        buf: &small_buf,
        shape: &small_shape,
        strides: &small_strides,
        offset: 0,
        dtype: DType::F32,
    };
    let (ref_sq, ref_sinv) = ctx
        .run_fp8_quantize(small_view, DType::F8E4M3Fn, false)
        .expect("ref small q");
    let (ref_sqt, _) = ctx
        .run_fp8_quantize(small_view, DType::F8E4M3Fn, true)
        .expect("ref small qt");
    let empty_inv_bits = ((FP8_EPS / FP8_E4M3_MAX) as f32).to_bits();

    for (need_a_t, need_b_t) in modes {
        let (aq, aqt, ainv, bq, bqt, binv) = ctx
            .run_fp8_quantize_pair(empty_view, small_view, DType::F8E4M3Fn, need_a_t, need_b_t)
            .expect("empty+nonempty");
        assert_eq!(aq.len(), 0);
        assert_eq!(aqt.as_ref().map(CudaBuffer::len), need_a_t.then_some(0));
        assert_eq!(read_f32_scalar(&ainv).to_bits(), empty_inv_bits);
        assert_eq!(
            bq.read_to_host_bytes().expect("bq"),
            ref_sq.read_to_host_bytes().expect("ref sq")
        );
        assert_eq!(
            read_f32_scalar(&binv).to_bits(),
            read_f32_scalar(&ref_sinv).to_bits()
        );
        if need_b_t {
            assert_eq!(
                bqt.expect("bqt").read_to_host_bytes().expect("bqt d2h"),
                ref_sqt.read_to_host_bytes().expect("ref sqt")
            );
        }

        let (aq2, aqt2, ainv2, bq2, bqt2, binv2) = ctx
            .run_fp8_quantize_pair(small_view, empty_view, DType::F8E4M3Fn, need_a_t, need_b_t)
            .expect("nonempty+empty");
        assert_eq!(
            aq2.read_to_host_bytes().expect("aq2"),
            ref_sq.read_to_host_bytes().expect("ref sq")
        );
        assert_eq!(
            read_f32_scalar(&ainv2).to_bits(),
            read_f32_scalar(&ref_sinv).to_bits()
        );
        if need_a_t {
            assert_eq!(
                aqt2.expect("aqt2").read_to_host_bytes().expect("aqt2 d2h"),
                ref_sqt.read_to_host_bytes().expect("ref sqt")
            );
        }
        assert_eq!(bq2.len(), 0);
        assert_eq!(bqt2.as_ref().map(CudaBuffer::len), need_b_t.then_some(0));
        assert_eq!(read_f32_scalar(&binv2).to_bits(), empty_inv_bits);

        let (eq1, eqt1, einv1, eq2, eqt2, einv2) = ctx
            .run_fp8_quantize_pair(empty_view, empty_view, DType::F8E4M3Fn, need_a_t, need_b_t)
            .expect("empty+empty");
        assert_eq!(eq1.len(), 0);
        assert_eq!(eq2.len(), 0);
        assert_eq!(eqt1.as_ref().map(CudaBuffer::len), need_a_t.then_some(0));
        assert_eq!(eqt2.as_ref().map(CudaBuffer::len), need_b_t.then_some(0));
        assert_eq!(read_f32_scalar(&einv1).to_bits(), empty_inv_bits);
        assert_eq!(read_f32_scalar(&einv2).to_bits(), empty_inv_bits);
    }

    let nan_shape = Shape::new(&[2, 3]);
    let nan_strides = Strides::contiguous(&nan_shape);
    let nan_buf = StorageBuffer::Cuda(
        ctx.alloc_from_bytes(&encode_float_bytes(
            &[1.0f32, f32::NAN, -3.0, 2.0, 0.5, -1.5],
            DType::F32,
        ))
        .expect("nan"),
    );
    let nan_view = TensorView {
        buf: &nan_buf,
        shape: &nan_shape,
        strides: &nan_strides,
        offset: 0,
        dtype: DType::F32,
    };
    let (aq, aqt, ainv, bq, bqt, binv) = ctx
        .run_fp8_quantize_pair(nan_view, small_view, DType::F8E5M2, true, true)
        .expect("nan+clean pair");
    assert!(read_f32_scalar(&ainv).is_nan());
    for b in aq.read_to_host_bytes().expect("aq") {
        assert!(fp8_bits_is_nan(b, DType::F8E5M2));
    }
    for b in aqt.expect("aqt").read_to_host_bytes().expect("aqt") {
        assert!(fp8_bits_is_nan(b, DType::F8E5M2));
    }
    assert!(read_f32_scalar(&binv).is_finite());
    let (ref_b_e5, ref_binv_e5) = ctx
        .run_fp8_quantize(small_view, DType::F8E5M2, false)
        .expect("ref b e5");
    let (ref_bt_e5, _) = ctx
        .run_fp8_quantize(small_view, DType::F8E5M2, true)
        .expect("ref bt e5");
    assert_eq!(
        bq.read_to_host_bytes().expect("bq"),
        ref_b_e5.read_to_host_bytes().expect("ref b e5")
    );
    assert_eq!(
        bqt.expect("bqt").read_to_host_bytes().expect("bqt"),
        ref_bt_e5.read_to_host_bytes().expect("ref bt e5")
    );
    assert_eq!(
        read_f32_scalar(&binv).to_bits(),
        read_f32_scalar(&ref_binv_e5).to_bits()
    );

    let (aq_c, _, ainv_c, bq_n, bqt_n, binv_n) = ctx
        .run_fp8_quantize_pair(small_view, nan_view, DType::F8E4M3Fn, false, true)
        .expect("clean+nan pair");
    assert!(read_f32_scalar(&ainv_c).is_finite());
    assert_eq!(
        aq_c.read_to_host_bytes().expect("aq_c"),
        ref_sq.read_to_host_bytes().expect("ref sq")
    );
    assert!(read_f32_scalar(&binv_n).is_nan());
    for b in bq_n.read_to_host_bytes().expect("bq_n") {
        assert!(fp8_bits_is_nan(b, DType::F8E4M3Fn));
    }
    for b in bqt_n.expect("bqt_n").read_to_host_bytes().expect("bqt_n") {
        assert!(fp8_bits_is_nan(b, DType::F8E4M3Fn));
    }

    let s1d = Shape::new(&[15]);
    let st1d = Strides::contiguous(&s1d);
    let v1d = TensorView {
        buf: &small_buf,
        shape: &s1d,
        strides: &st1d,
        offset: 0,
        dtype: DType::F32,
    };
    assert!(ctx
        .run_fp8_quantize_pair(v1d, small_view, DType::F8E4M3Fn, false, true)
        .is_ok());
    assert!(ctx
        .run_fp8_quantize_pair(v1d, small_view, DType::F8E4M3Fn, true, false)
        .is_err());
    assert!(ctx
        .run_fp8_quantize_pair(small_view, v1d, DType::F8E4M3Fn, false, true)
        .is_err());
    assert!(ctx
        .run_fp8_quantize_pair(small_view, small_view, DType::BF16, false, false)
        .is_err());
}
