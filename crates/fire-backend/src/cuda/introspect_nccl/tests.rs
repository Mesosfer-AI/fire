use std::ffi::{c_char, c_int, c_uint, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use fire_types::FireError;

use super::device_mem_rng::cuda_rng_table;
use super::*;
use crate::cuda::driver::{CuDevice, CuResult, CuStream, TotalMemFn, CUDA_SUCCESS};
use crate::cuda::ops_dispatch::{new_mock_cuda_context, MockCudaContextGuard};

static MOCK_NCCL_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_NCCL_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_NVTX_PUSH_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_NVTX_POP_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_NVTX_MARK_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "system" fn mock_cu_init_ok(_flags: c_uint) -> CuResult {
    CUDA_SUCCESS
}
unsafe extern "system" fn mock_cu_count_two(count: *mut c_int) -> CuResult {
    if count.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointer.
    unsafe { *count = 2 };
    CUDA_SUCCESS
}
unsafe extern "system" fn mock_cu_device_get(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
    if dev.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointer.
    unsafe { *dev = ordinal + 100 };
    CUDA_SUCCESS
}
unsafe extern "system" fn mock_cu_device_name(
    name: *mut c_char,
    len: c_int,
    dev: CuDevice,
) -> CuResult {
    if name.is_null() || len <= 0 {
        return 1;
    }
    let s: &[u8] = if dev == 100 {
        b"Mock NVIDIA H100 80GB\0"
    } else {
        b"Mock NVIDIA RTX 4090\0"
    };
    let n = s.len().min(len as usize);
    // SAFETY: Checked non-null buffer with `n <= len`.
    unsafe { ptr::copy_nonoverlapping(s.as_ptr(), name.cast::<u8>(), n) };
    CUDA_SUCCESS
}
unsafe extern "system" fn mock_cu_total_mem_v2(bytes: *mut usize, dev: CuDevice) -> CuResult {
    if bytes.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointer.
    unsafe {
        *bytes = if dev == 100 {
            80usize * 1024 * 1024 * 1024
        } else {
            24usize * 1024 * 1024 * 1024
        };
    }
    CUDA_SUCCESS
}
unsafe extern "system" fn mock_cu_device_attr(
    pi: *mut c_int,
    attrib: c_int,
    dev: CuDevice,
) -> CuResult {
    if pi.is_null() {
        return 1;
    }
    let val = match attrib {
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => {
            if dev == 100 {
                9
            } else {
                8
            }
        }
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => {
            if dev == 100 {
                0
            } else {
                9
            }
        }
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => {
            if dev == 100 {
                132
            } else {
                128
            }
        }
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
        CU_DEVICE_ATTRIBUTE_WARP_SIZE => 32,
        _ => return 1,
    };
    // SAFETY: Checked non-null pointer.
    unsafe { *pi = val };
    CUDA_SUCCESS
}
unsafe extern "system" fn mock_cu_mem_get_info_v2(free: *mut usize, total: *mut usize) -> CuResult {
    if free.is_null() || total.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointers.
    unsafe {
        *free = 72usize * 1024 * 1024 * 1024;
        *total = 80usize * 1024 * 1024 * 1024;
    }
    CUDA_SUCCESS
}

unsafe extern "system" fn mock_nccl_get_version(ver: *mut c_int) -> NcclResult {
    if ver.is_null() {
        return 4;
    }
    // SAFETY: Checked non-null pointer.
    unsafe { *ver = 22105 };
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_get_unique_id(uid: *mut NcclUniqueId) -> NcclResult {
    if uid.is_null() {
        return 4;
    }
    // SAFETY: Checked non-null pointer.
    unsafe {
        (*uid).internal[0] = 42;
        (*uid).internal[1] = 7;
    }
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_comm_init_rank(
    comm: *mut NcclComm,
    nranks: c_int,
    _uid: NcclUniqueId,
    rank: c_int,
) -> NcclResult {
    if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
        return 4;
    }
    MOCK_NCCL_INIT_CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: Checked non-null pointer.
    unsafe { *comm = 0xCC01usize as NcclComm };
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_comm_destroy(comm: NcclComm) -> NcclResult {
    if comm.is_null() {
        return 4;
    }
    MOCK_NCCL_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_all_reduce(
    _s: *const c_void,
    _r: *mut c_void,
    _c: usize,
    _dt: NcclDataType,
    _op: NcclRedOp,
    _comm: NcclComm,
    _st: CuStream,
) -> NcclResult {
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_broadcast(
    _s: *const c_void,
    _r: *mut c_void,
    _c: usize,
    _dt: NcclDataType,
    _root: c_int,
    _comm: NcclComm,
    _st: CuStream,
) -> NcclResult {
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_send(
    _s: *const c_void,
    _c: usize,
    _dt: NcclDataType,
    _peer: c_int,
    _comm: NcclComm,
    _st: CuStream,
) -> NcclResult {
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_recv(
    _r: *mut c_void,
    _c: usize,
    _dt: NcclDataType,
    _peer: c_int,
    _comm: NcclComm,
    _st: CuStream,
) -> NcclResult {
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_group_start() -> NcclResult {
    NCCL_SUCCESS
}
unsafe extern "system" fn mock_nccl_group_end() -> NcclResult {
    NCCL_SUCCESS
}

unsafe extern "system" fn mock_nvtx_push(_msg: *const c_char) -> c_int {
    MOCK_NVTX_PUSH_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
}
unsafe extern "system" fn mock_nvtx_pop() -> c_int {
    MOCK_NVTX_POP_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
}
unsafe extern "system" fn mock_nvtx_mark(_msg: *const c_char) {
    MOCK_NVTX_MARK_CALLS.fetch_add(1, Ordering::Relaxed);
}

#[test]
fn device_properties_and_mem_get_info_mock_symbols_and_hooks() {
    let syms = CudaIntrospectSymbols {
        cu_init: mock_cu_init_ok,
        cu_device_get_count: mock_cu_count_two,
        cu_device_get: mock_cu_device_get,
        cu_device_get_name: mock_cu_device_name,
        cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2)),
        cu_device_get_attribute: Some(mock_cu_device_attr),
        cu_device_compute_capability: None,
        cu_mem_get_info_v2: Some(mock_cu_mem_get_info_v2),
        cu_mem_get_info_v1: None,
    };

    // SAFETY: Valid local mock C-ABI symbols.
    let p0 = unsafe { cuda_get_device_properties_with_symbols(0, &syms) }.expect("p0");
    assert_eq!(p0.ordinal, 0);
    assert_eq!(p0.name, "Mock NVIDIA H100 80GB");
    assert_eq!((p0.major, p0.minor), (9, 0));
    assert_eq!(p0.total_memory, 80u64 * 1024 * 1024 * 1024);
    assert_eq!(p0.multi_processor_count, 132);
    assert_eq!(p0.max_threads_per_block, 1024);
    assert_eq!(p0.warp_size, 32);

    // SAFETY: Valid local mock C-ABI symbols.
    let p1 = unsafe { cuda_get_device_properties_with_symbols(1, &syms) }.expect("p1");
    assert_eq!(p1.name, "Mock NVIDIA RTX 4090");
    assert_eq!((p1.major, p1.minor), (8, 9));

    // Out-of-range ordinal returns BackendUnavailable.
    // SAFETY: Valid local mock C-ABI symbols.
    assert!(matches!(
        unsafe { cuda_get_device_properties_with_symbols(2, &syms) },
        Err(FireError::BackendUnavailable(_))
    ));

    // SAFETY: Valid local mock C-ABI symbols.
    let (free_b, total_b) = unsafe { cuda_mem_get_info_with_symbols(&syms) }.expect("mem_info");
    assert_eq!(free_b, 72u64 * 1024 * 1024 * 1024);
    assert_eq!(total_b, 80u64 * 1024 * 1024 * 1024);

    // Mock hook roundtrip on high synthetic ordinal (avoids clashing with ordinal 0).
    let ord = 97usize;
    let synthetic =
        CudaDeviceProperties::new(ord, "Synthetic Test GPU", 8, 6, 16 << 30, 68, 1024, 32);
    install_mock_device_properties(synthetic.clone());
    assert_eq!(
        cuda_get_device_properties(ord).expect("hook props"),
        synthetic
    );
    remove_mock_device_properties(ord);
    assert!(matches!(
        cuda_get_device_properties(ord),
        Err(FireError::BackendUnavailable(_))
    ));

    install_mock_mem_info(ord, 12 << 30, 16 << 30);
    assert_eq!(
        cuda_mem_get_info(ord).expect("hook mem"),
        (12 << 30, 16 << 30)
    );
    remove_mock_mem_info(ord);
    assert!(matches!(
        cuda_mem_get_info(ord),
        Err(FireError::BackendUnavailable(_))
    ));
}

#[test]
fn rich_memory_stats_peak_reset_and_summary_track_mock_context() {
    let ord = 98usize;
    let ctx = new_mock_cuda_context(ord).expect("mock ctx");
    let _guard = MockCudaContextGuard::install(ord, ctx.clone());

    let s0 = cuda_memory_stats(ord);
    assert_eq!(s0.allocated_bytes_current, 0);

    let b1 = ctx.alloc_zeroed(4096).expect("b1");
    let b2 = ctx.alloc_zeroed(8192).expect("b2");
    let s1 = cuda_memory_stats(ord);
    assert_eq!(s1.allocated_bytes_current, 12288);
    assert!(s1.allocated_bytes_peak >= 12288);
    assert!(s1.reserved_bytes_current >= 12288);
    assert!(s1.reserved_bytes_peak >= s1.reserved_bytes_current);
    assert!(s1.num_allocs >= 2);

    let (free_b, total_b) = cuda_mem_get_info(ord).expect("mock ctx mem_get_info");
    assert!(total_b >= s1.reserved_bytes_current);
    assert_eq!(free_b, total_b - s1.reserved_bytes_current);

    drop(b2);
    let s2 = cuda_memory_stats(ord);
    assert_eq!(s2.allocated_bytes_current, 4096);
    assert!(s2.allocated_bytes_peak >= 12288);
    assert!(s2.num_frees >= 1);

    cuda_reset_peak_memory_stats(ord);
    let s3 = cuda_memory_stats(ord);
    assert_eq!(s3.allocated_bytes_peak, 4096);
    assert_eq!(s3.reserved_bytes_peak, s3.reserved_bytes_current);

    let summary = cuda_memory_summary(ord);
    assert!(summary.contains("Fire CUDA Memory Summary"));
    assert!(summary.contains("Allocated memory"));
    assert!(summary.contains("Reserved memory"));

    drop(b1);
    let s4 = cuda_memory_stats(ord);
    assert_eq!(s4.allocated_bytes_current, 0);
    assert_eq!(s4.num_frees, s4.num_allocs);
}

#[test]
fn per_device_cuda_rng_seed_state_roundtrip_and_isolation() {
    let ord_a = 90usize;
    let ord_b = 91usize;

    cuda_manual_seed(ord_a, 1234);
    cuda_manual_seed(ord_b, 5678);
    assert_eq!(cuda_initial_seed(ord_a), 1234);
    assert_eq!(cuda_initial_seed(ord_b), 5678);

    let first_a = with_cuda_rng(ord_a, |g| g.next_u64());
    let saved_a = cuda_get_rng_state(ord_a);
    assert_eq!(saved_a.len(), CUDA_RNG_STATE_BYTES);
    let expected_seq: Vec<u64> = (0..4)
        .map(|_| with_cuda_rng(ord_a, |g| g.next_u64()))
        .collect();

    // Advancing ord_b must not perturb ord_a; reseeding ord_a diverges until state is restored.
    let _ = with_cuda_rng(ord_b, |g| g.next_u64());
    cuda_manual_seed(ord_a, 9999);
    assert_ne!(with_cuda_rng(ord_a, |g| g.next_u64()), first_a);

    cuda_set_rng_state(ord_a, &saved_a).expect("restore state");
    assert_eq!(cuda_initial_seed(ord_a), 1234);
    let replayed: Vec<u64> = (0..4)
        .map(|_| with_cuda_rng(ord_a, |g| g.next_u64()))
        .collect();
    assert_eq!(replayed, expected_seq);

    // Invalid lengths are rejected cleanly without mutating state.
    assert!(matches!(
        cuda_set_rng_state(ord_a, &[0u8; 8]),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(cuda_initial_seed(ord_a), 1234);

    // `cuda_get_rng_state_all` returns states covering seeded ordinals.
    let all_states = cuda_get_rng_state_all();
    assert!(all_states.len() > ord_b);
    assert_eq!(all_states[ord_a].len(), CUDA_RNG_STATE_BYTES);

    // `cuda_manual_seed_all` updates existing and newly accessed ordinals.
    cuda_manual_seed_all(777);
    assert_eq!(cuda_initial_seed(ord_a), 777);
    assert_eq!(cuda_initial_seed(ord_b), 777);
    assert_eq!(cuda_initial_seed(92), 777);
}

#[test]
fn nvtx_fallback_stack_and_mock_symbols_work_safely() {
    // Test fallback stack directly on a clean worker thread.
    std::thread::spawn(|| {
        assert_eq!(nvtx_current_depth(), 0);
        if !nvtx_is_available() {
            assert_eq!(nvtx_range_pop(), -1);
            assert_eq!(nvtx_range_push("outer"), 0);
            assert_eq!(nvtx_current_depth(), 1);
            assert_eq!(nvtx_range_push("inner\0nul"), 1);
            assert_eq!(nvtx_current_depth(), 2);
            nvtx_mark("step_done\0mark");
            assert_eq!(nvtx_range_pop(), 1);
            assert_eq!(nvtx_range_pop(), 0);
            assert_eq!(nvtx_range_pop(), -1);
            assert_eq!(nvtx_current_depth(), 0);
        }
    })
    .join()
    .expect("nvtx thread");

    // Missing library candidates return None cleanly.
    assert!(LoadedNvtx::try_load_from_candidates(&["__fire_missing_nvtx__.dll"]).is_none());

    // Mock NVTX symbols exercise the FFI dispatch path directly.
    let before_push = MOCK_NVTX_PUSH_CALLS.load(Ordering::Relaxed);
    let before_pop = MOCK_NVTX_POP_CALLS.load(Ordering::Relaxed);
    let before_mark = MOCK_NVTX_MARK_CALLS.load(Ordering::Relaxed);
    // SAFETY: Local mock C-ABI functions satisfy the NVTX symbol contract for `'static`.
    let mock = unsafe {
        LoadedNvtx::from_symbols(NvtxSymbols {
            nvtx_range_push_a: mock_nvtx_push,
            nvtx_range_pop: mock_nvtx_pop,
            nvtx_mark_a: mock_nvtx_mark,
        })
    };
    let _ = mock.range_push("fwd");
    mock.mark("checkpoint");
    let _ = mock.range_pop();
    assert_eq!(
        MOCK_NVTX_PUSH_CALLS.load(Ordering::Relaxed),
        before_push + 1
    );
    assert_eq!(MOCK_NVTX_POP_CALLS.load(Ordering::Relaxed), before_pop + 1);
    assert_eq!(
        MOCK_NVTX_MARK_CALLS.load(Ordering::Relaxed),
        before_mark + 1
    );
}

#[test]
fn nccl_missing_candidates_and_mock_symbols_roundtrip() {
    let missing = NcclLib::try_load_from_candidates(&[
        "__fire_missing_nccl_0__.dll",
        "__fire_missing_libnccl_1__.so.2",
    ]);
    assert!(missing.is_none());

    let avail1 = nccl_is_available();
    let avail2 = nccl_is_available();
    assert_eq!(avail1, avail2);
    let caps_host = nccl_capabilities();
    assert_eq!(caps_host.available, avail1);
    assert_eq!(caps_host.version, nccl_version());

    let before_init = MOCK_NCCL_INIT_CALLS.load(Ordering::Relaxed);
    let before_destroy = MOCK_NCCL_DESTROY_CALLS.load(Ordering::Relaxed);

    // SAFETY: Local mock C-ABI functions satisfy the NCCL 2.x symbol contract for `'static`.
    let nccl = unsafe {
        NcclLib::from_symbols(NcclSymbols {
            nccl_get_version: mock_nccl_get_version,
            nccl_get_unique_id: mock_nccl_get_unique_id,
            nccl_comm_init_rank: mock_nccl_comm_init_rank,
            nccl_comm_destroy: mock_nccl_comm_destroy,
            nccl_all_reduce: Some(mock_nccl_all_reduce),
            nccl_broadcast: Some(mock_nccl_broadcast),
            nccl_all_gather: None,
            nccl_reduce_scatter: None,
            nccl_send: Some(mock_nccl_send),
            nccl_recv: Some(mock_nccl_recv),
            nccl_group_start: Some(mock_nccl_group_start),
            nccl_group_end: Some(mock_nccl_group_end),
        })
    };

    assert_eq!(nccl.version(), Some(22105));
    let caps = nccl.capabilities();
    assert!(caps.available);
    assert_eq!(caps.version, Some(22105));
    assert!(caps.has_all_reduce);
    assert!(caps.has_broadcast);
    assert!(!caps.has_all_gather);
    assert!(!caps.has_reduce_scatter);
    assert!(caps.has_p2p);
    assert!(caps.has_group);

    let mut uid = NcclUniqueId::default();
    // SAFETY: Valid mock symbol and output struct.
    let rc_uid = unsafe { (nccl.symbols.nccl_get_unique_id)(&mut uid) };
    assert!(nccl_check(rc_uid, "ncclGetUniqueId").is_ok());
    assert_eq!(uid.internal[0], 42);

    let mut comm: NcclComm = ptr::null_mut();
    // SAFETY: Valid mock symbol and output handle slot.
    let rc_init = unsafe { (nccl.symbols.nccl_comm_init_rank)(&mut comm, 2, uid, 0) };
    assert!(nccl_check(rc_init, "ncclCommInitRank").is_ok());
    assert!(!comm.is_null());

    // SAFETY: Valid mock handle created above.
    let rc_destroy = unsafe { (nccl.symbols.nccl_comm_destroy)(comm) };
    assert!(nccl_check(rc_destroy, "ncclCommDestroy").is_ok());
    assert!(matches!(
        nccl_check(4, "ncclAllReduce"),
        Err(FireError::BackendError(_))
    ));

    assert_eq!(
        MOCK_NCCL_INIT_CALLS.load(Ordering::Relaxed),
        before_init + 1
    );
    assert_eq!(
        MOCK_NCCL_DESTROY_CALLS.load(Ordering::Relaxed),
        before_destroy + 1
    );
}

#[test]
fn wave14_introspect_nccl_audit_a14_04_regressions() {
    // [C2] Debug formatting of NcclSymbols and NcclLib must not invoke FFI `ncclGetVersion`.
    static VER_CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn counting_nccl_get_version(ver: *mut c_int) -> NcclResult {
        VER_CALLS.fetch_add(1, Ordering::Relaxed);
        if ver.is_null() {
            return 4;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *ver = 22105 };
        NCCL_SUCCESS
    }

    let syms = NcclSymbols {
        nccl_get_version: counting_nccl_get_version,
        nccl_get_unique_id: mock_nccl_get_unique_id,
        nccl_comm_init_rank: mock_nccl_comm_init_rank,
        nccl_comm_destroy: mock_nccl_comm_destroy,
        nccl_all_reduce: Some(mock_nccl_all_reduce),
        nccl_broadcast: None,
        nccl_all_gather: None,
        nccl_reduce_scatter: None,
        nccl_send: Some(mock_nccl_send),
        nccl_recv: Some(mock_nccl_recv),
        nccl_group_start: None,
        nccl_group_end: None,
    };
    let before = VER_CALLS.load(Ordering::Relaxed);
    let dbg_syms = format!("{syms:?}");
    assert!(dbg_syms.contains("has_all_reduce: true"));
    assert!(dbg_syms.contains("has_p2p: true"));
    assert!(dbg_syms.contains("has_group: false"));
    assert_eq!(VER_CALLS.load(Ordering::Relaxed), before);

    // SAFETY: Local mock C-ABI functions satisfy the NCCL 2.x contract for `'static`.
    let lib = unsafe { NcclLib::from_symbols(syms) };
    let dbg_lib = format!("{lib:?}");
    assert!(dbg_lib.contains("dynamic_lib_loaded: false"));
    assert_eq!(VER_CALLS.load(Ordering::Relaxed), before);

    // Explicit unsafe query invokes `ncclGetVersion`.
    // SAFETY: Valid local mock symbol.
    assert_eq!(unsafe { syms.query_version() }, Some(22105));
    assert_eq!(VER_CALLS.load(Ordering::Relaxed), before + 1);

    // [M6] Active 0-byte allocations must not be falsely counted as freed.
    let ord_zero = 99usize;
    let ctx_zero = new_mock_cuda_context(ord_zero).expect("mock ctx zero");
    let _guard_zero = MockCudaContextGuard::install(ord_zero, ctx_zero.clone());
    let live_zero = ctx_zero.alloc_zeroed(0).expect("0-byte alloc");
    let sz = cuda_memory_stats(ord_zero);
    assert_eq!(sz.allocated_bytes_current, 0);
    assert_eq!(sz.num_allocs, 1);
    assert_eq!(sz.num_frees, 0);
    drop(live_zero);

    // [m3] `cuda_get_rng_state_all()` must not insert absent ordinals into `guard.generators`.
    let sparse_ord = 123usize;
    cuda_manual_seed(sparse_ord, 4242);
    let len_before = cuda_rng_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .generators
        .len();
    let all = cuda_get_rng_state_all();
    assert!(all.len() > sparse_ord);
    let len_after = cuda_rng_table()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .generators
        .len();
    assert_eq!(len_before, len_after);
}
