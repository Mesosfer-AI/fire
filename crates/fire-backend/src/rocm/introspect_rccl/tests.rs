use std::ffi::{c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicUsize, Ordering};

use fire_types::{FireError, Generator};

use super::device_mem_rng::rocm_rng_table;
use super::*;
use crate::rocm::driver::{HipError, HipStream, HIP_SUCCESS};
use crate::rocm::ops_dispatch::{new_mock_rocm_context, MockRocmContextGuard};

static MOCK_RCCL_INIT_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_RCCL_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_ROCTX_PUSH_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_ROCTX_POP_CALLS: AtomicUsize = AtomicUsize::new(0);
static MOCK_ROCTX_MARK_CALLS: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" fn mock_hip_count_two(count: *mut c_int) -> HipError {
    if count.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointer.
    unsafe { *count = 2 };
    HIP_SUCCESS
}
unsafe extern "C" fn mock_hip_device_name(name: *mut c_char, len: c_int, dev: c_int) -> HipError {
    if name.is_null() || len <= 0 {
        return 1;
    }
    let s: &[u8] = if dev == 0 {
        b"Mock AMD Instinct MI300X\0"
    } else {
        b"Mock AMD Radeon RX 7900 XTX\0"
    };
    let n = s.len().min(len as usize);
    // SAFETY: Checked non-null buffer with `n <= len`.
    unsafe { ptr::copy_nonoverlapping(s.as_ptr(), name.cast::<u8>(), n) };
    HIP_SUCCESS
}
unsafe extern "C" fn mock_hip_total_mem(bytes: *mut usize, dev: c_int) -> HipError {
    if bytes.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointer.
    unsafe {
        *bytes = if dev == 0 {
            192usize * 1024 * 1024 * 1024
        } else {
            24usize * 1024 * 1024 * 1024
        };
    }
    HIP_SUCCESS
}
unsafe extern "C" fn mock_hip_device_attr(pi: *mut c_int, attrib: c_int, dev: c_int) -> HipError {
    if pi.is_null() {
        return 1;
    }
    let val = match attrib {
        HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => {
            if dev == 0 {
                9
            } else {
                11
            }
        }
        HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => {
            if dev == 0 {
                4
            } else {
                0
            }
        }
        HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => {
            if dev == 0 {
                304
            } else {
                96
            }
        }
        HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
        HIP_DEVICE_ATTRIBUTE_WARP_SIZE => {
            if dev == 0 {
                64
            } else {
                32
            }
        }
        _ => return 1,
    };
    // SAFETY: Checked non-null pointer.
    unsafe { *pi = val };
    HIP_SUCCESS
}
unsafe extern "C" fn mock_hip_mem_get_info(free: *mut usize, total: *mut usize) -> HipError {
    if free.is_null() || total.is_null() {
        return 1;
    }
    // SAFETY: Checked non-null pointers.
    unsafe {
        *free = 180usize * 1024 * 1024 * 1024;
        *total = 192usize * 1024 * 1024 * 1024;
    }
    HIP_SUCCESS
}

unsafe extern "C" fn mock_rccl_get_version(ver: *mut c_int) -> RcclResult {
    if ver.is_null() {
        return 4;
    }
    // SAFETY: Checked non-null pointer.
    unsafe { *ver = 22105 };
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_get_unique_id(uid: *mut RcclUniqueId) -> RcclResult {
    if uid.is_null() {
        return 4;
    }
    // SAFETY: Checked non-null pointer.
    unsafe {
        (*uid).internal[0] = 42;
        (*uid).internal[1] = 7;
    }
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_comm_init_rank(
    comm: *mut RcclComm,
    nranks: c_int,
    _uid: RcclUniqueId,
    rank: c_int,
) -> RcclResult {
    if comm.is_null() || nranks <= 0 || rank < 0 || rank >= nranks {
        return 4;
    }
    MOCK_RCCL_INIT_CALLS.fetch_add(1, Ordering::Relaxed);
    // SAFETY: Checked non-null pointer.
    unsafe { *comm = 0xCC01usize as RcclComm };
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_comm_destroy(comm: RcclComm) -> RcclResult {
    if comm.is_null() {
        return 4;
    }
    MOCK_RCCL_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_all_reduce(
    _s: *const c_void,
    _r: *mut c_void,
    _c: usize,
    _dt: RcclDataType,
    _op: RcclRedOp,
    _comm: RcclComm,
    _st: HipStream,
) -> RcclResult {
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_broadcast(
    _s: *const c_void,
    _r: *mut c_void,
    _c: usize,
    _dt: RcclDataType,
    _root: c_int,
    _comm: RcclComm,
    _st: HipStream,
) -> RcclResult {
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_send(
    _s: *const c_void,
    _c: usize,
    _dt: RcclDataType,
    _peer: c_int,
    _comm: RcclComm,
    _st: HipStream,
) -> RcclResult {
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_recv(
    _r: *mut c_void,
    _c: usize,
    _dt: RcclDataType,
    _peer: c_int,
    _comm: RcclComm,
    _st: HipStream,
) -> RcclResult {
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_group_start() -> RcclResult {
    RCCL_SUCCESS
}
unsafe extern "C" fn mock_rccl_group_end() -> RcclResult {
    RCCL_SUCCESS
}

unsafe extern "C" fn mock_roctx_push(_msg: *const c_char) -> c_int {
    MOCK_ROCTX_PUSH_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
}
unsafe extern "C" fn mock_roctx_pop() -> c_int {
    MOCK_ROCTX_POP_CALLS.fetch_add(1, Ordering::Relaxed) as c_int
}
unsafe extern "C" fn mock_roctx_mark(_msg: *const c_char) {
    MOCK_ROCTX_MARK_CALLS.fetch_add(1, Ordering::Relaxed);
}

#[test]
fn rocm_device_properties_and_mem_get_info_mock_symbols_and_hooks() {
    // Verify AMD ROCm `hipDeviceAttribute_t` enum discriminants match `hip_runtime_api.h`.
    assert_eq!(HIP_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, 56);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_WARP_SIZE, 87);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, 63);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, 23);
    assert_eq!(HIP_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, 61);

    let syms = RocmIntrospectSymbols {
        hip_get_device_count: mock_hip_count_two,
        hip_get_device: None,
        hip_set_device: None,
        hip_device_get_name: Some(mock_hip_device_name),
        hip_device_total_mem: Some(mock_hip_total_mem),
        hip_device_get_attribute: Some(mock_hip_device_attr),
        hip_mem_get_info: Some(mock_hip_mem_get_info),
    };

    // SAFETY: Valid local mock C-ABI symbols.
    let p0 = unsafe { rocm_get_device_properties_with_symbols(0, &syms) }.expect("p0");
    assert_eq!(p0.ordinal, 0);
    assert_eq!(p0.name, "Mock AMD Instinct MI300X");
    assert_eq!((p0.major, p0.minor), (9, 4));
    assert_eq!(p0.total_memory, 192u64 * 1024 * 1024 * 1024);
    assert_eq!(p0.multi_processor_count, 304);
    assert_eq!(p0.max_threads_per_block, 1024);
    assert_eq!(p0.warp_size, 64);

    // SAFETY: Valid local mock C-ABI symbols.
    let p1 = unsafe { rocm_get_device_properties_with_symbols(1, &syms) }.expect("p1");
    assert_eq!(p1.name, "Mock AMD Radeon RX 7900 XTX");
    assert_eq!((p1.major, p1.minor), (11, 0));
    assert_eq!(p1.warp_size, 32);

    // SAFETY: Valid local mock C-ABI symbols.
    assert!(matches!(
        unsafe { rocm_get_device_properties_with_symbols(2, &syms) },
        Err(FireError::BackendUnavailable(_))
    ));

    // SAFETY: Valid local mock C-ABI symbols.
    let (free_b, total_b) = unsafe { rocm_mem_get_info_with_symbols(&syms) }.expect("mem_info");
    assert_eq!(free_b, 180u64 * 1024 * 1024 * 1024);
    assert_eq!(total_b, 192u64 * 1024 * 1024 * 1024);

    let ord = 957usize;
    let synthetic =
        RocmDeviceProperties::new(ord, "Synthetic ROCm GPU", 9, 4, 64 << 30, 120, 1024, 64);
    install_mock_rocm_device_properties(synthetic.clone());
    assert_eq!(
        rocm_get_device_properties(ord).expect("hook props"),
        synthetic
    );
    remove_mock_rocm_device_properties(ord);
    assert!(matches!(
        rocm_get_device_properties(ord),
        Err(FireError::BackendUnavailable(_))
    ));

    install_mock_rocm_mem_info(ord, 48 << 30, 64 << 30);
    assert_eq!(
        rocm_mem_get_info(ord).expect("hook mem"),
        (48 << 30, 64 << 30)
    );
    remove_mock_rocm_mem_info(ord);
    assert!(matches!(
        rocm_mem_get_info(ord),
        Err(FireError::BackendUnavailable(_))
    ));
}

#[test]
fn rocm_rich_memory_stats_peak_reset_and_summary_track_mock_context() {
    let ord = 958usize;
    let ctx = new_mock_rocm_context(ord).expect("mock ctx");
    let _guard = MockRocmContextGuard::install(ord, ctx.clone());

    let s0 = rocm_memory_stats(ord);
    assert_eq!(s0.allocated_bytes_current, 0);

    let b1 = ctx.alloc_zeroed(4096).expect("b1");
    let b2 = ctx.alloc_zeroed(8192).expect("b2");
    let s1 = rocm_memory_stats(ord);
    assert_eq!(s1.allocated_bytes_current, 12288);
    assert!(s1.allocated_bytes_peak >= 12288);
    assert!(s1.reserved_bytes_current >= 12288);
    assert!(s1.reserved_bytes_peak >= s1.reserved_bytes_current);
    assert!(s1.num_allocs >= 2);

    let (free_b, total_b) = rocm_mem_get_info(ord).expect("mock ctx mem_get_info");
    assert!(total_b >= s1.reserved_bytes_current);
    assert_eq!(free_b, total_b - s1.reserved_bytes_current);

    drop(b2);
    let s2 = rocm_memory_stats(ord);
    assert_eq!(s2.allocated_bytes_current, 4096);
    assert!(s2.allocated_bytes_peak >= 12288);
    assert!(s2.num_frees >= 1);

    rocm_reset_peak_memory_stats(ord);
    let s3 = rocm_memory_stats(ord);
    assert_eq!(s3.allocated_bytes_peak, 4096);
    assert_eq!(s3.reserved_bytes_peak, s3.reserved_bytes_current);

    let summary = rocm_memory_summary(ord);
    assert!(summary.contains("Fire ROCm Memory Summary"));
    assert!(summary.contains("Allocated memory"));
    assert!(summary.contains("Reserved memory"));

    drop(b1);
}

#[test]
fn rocm_per_device_rng_roctx_and_rccl_probe_work_cleanly() {
    let ord_a = 959usize;
    let ord_b = 960usize;
    rocm_manual_seed(ord_a, 12345);
    rocm_manual_seed(ord_b, 67890);
    assert_eq!(rocm_initial_seed(ord_a), 12345);
    assert_eq!(rocm_initial_seed(ord_b), 67890);

    let state_a = rocm_get_rng_state(ord_a);
    assert_eq!(state_a.len(), ROCM_RNG_STATE_BYTES);
    let v1 = with_rocm_rng(ord_a, Generator::next_u64);
    let v2 = with_rocm_rng(ord_a, Generator::next_u64);
    assert_ne!(v1, v2);
    rocm_set_rng_state(ord_a, &state_a).expect("restore");
    assert_eq!(with_rocm_rng(ord_a, Generator::next_u64), v1);
    assert!(matches!(
        rocm_set_rng_state(ord_a, &[0u8; 4]),
        Err(FireError::InvalidArgument(_))
    ));

    rocm_manual_seed_all(777);
    assert_eq!(rocm_initial_seed(ord_a), 777);
    assert_eq!(rocm_initial_seed(ord_b), 777);
    let all = rocm_get_rng_state_all();
    assert!(all.len() > ord_b);
    let refs: Vec<&[u8]> = all.iter().map(Vec::as_slice).collect();
    rocm_set_rng_state_all(&refs).expect("set_rng_state_all");

    // ROCTX TLS stack + injected symbols
    let d0 = roctx_current_depth();
    assert_eq!(roctx_range_push("rocm_outer"), d0 as i32);
    assert_eq!(roctx_range_push("rocm_inner"), (d0 + 1) as i32);
    roctx_mark("rocm_mark");
    assert_eq!(roctx_current_depth(), d0 + 2);
    assert_eq!(roctx_range_pop(), (d0 + 1) as i32);
    assert_eq!(roctx_range_pop(), d0 as i32);

    // SAFETY: Local mock ROCTX functions satisfy the C-ABI for the test lifetime.
    let injected_roctx = unsafe {
        LoadedRoctx::from_symbols(RoctxSymbols {
            roctx_range_push_a: mock_roctx_push,
            roctx_range_pop: mock_roctx_pop,
            roctx_mark_a: mock_roctx_mark,
        })
    };
    let p_before = MOCK_ROCTX_PUSH_CALLS.load(Ordering::Relaxed);
    let _ = injected_roctx.range_push("inj");
    let _ = injected_roctx.range_pop();
    injected_roctx.mark("inj_m");
    assert_eq!(MOCK_ROCTX_PUSH_CALLS.load(Ordering::Relaxed), p_before + 1);

    // Missing RCCL returns None cleanly.
    assert!(RcclLib::try_load_from_candidates(&[
        "__fire_missing_rccl_0__.dll",
        "__fire_missing_librccl_1__.so",
    ])
    .is_none());

    // Cached probe consistency.
    let avail = rccl_is_available();
    assert_eq!(rccl_is_available(), avail);
    assert_eq!(rccl_capabilities().available, avail);
    assert_eq!(rccl_version(), rccl_capabilities().version);

    // Injected RCCL symbols test.
    let rccl_syms = RcclSymbols {
        nccl_get_version: mock_rccl_get_version,
        nccl_get_unique_id: mock_rccl_get_unique_id,
        nccl_comm_init_rank: mock_rccl_comm_init_rank,
        nccl_comm_destroy: mock_rccl_comm_destroy,
        nccl_all_reduce: Some(mock_rccl_all_reduce),
        nccl_broadcast: Some(mock_rccl_broadcast),
        nccl_all_gather: None,
        nccl_reduce_scatter: None,
        nccl_send: Some(mock_rccl_send),
        nccl_recv: Some(mock_rccl_recv),
        nccl_group_start: Some(mock_rccl_group_start),
        nccl_group_end: Some(mock_rccl_group_end),
    };
    let dbg_str = format!("{rccl_syms:?}");
    assert!(dbg_str.contains("has_all_reduce: true"));
    assert!(dbg_str.contains("has_all_gather: false"));
    // SAFETY: Local mock RCCL functions satisfy the C-ABI for the test lifetime.
    let mock_rccl = unsafe { RcclLib::from_symbols(rccl_syms) };
    assert_eq!(mock_rccl.version(), Some(22105));
    let caps = mock_rccl.capabilities();
    assert!(
        caps.available
            && caps.has_all_reduce
            && caps.has_broadcast
            && caps.has_p2p
            && caps.has_group
    );
    assert!(!caps.has_all_gather && !caps.has_reduce_scatter);
    rccl_check(RCCL_SUCCESS, "ok").expect("rccl_check ok");
    assert!(rccl_check(2, "err").is_err());
}

#[test]
fn rocm_mem_info_fallback_checks_set_device_and_restores_prior_device() {
    use std::sync::atomic::AtomicI32;

    static CURRENT_DEV: AtomicI32 = AtomicI32::new(0);
    static MEM_INFO_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MEM_INFO_SEEN_DEV: AtomicI32 = AtomicI32::new(-1);

    unsafe extern "C" fn mock_get_dev(dev: *mut c_int) -> HipError {
        if dev.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null pointer.
        unsafe { *dev = CURRENT_DEV.load(Ordering::Relaxed) };
        HIP_SUCCESS
    }
    unsafe extern "C" fn mock_set_dev_ok(dev: c_int) -> HipError {
        CURRENT_DEV.store(dev, Ordering::Relaxed);
        HIP_SUCCESS
    }
    unsafe extern "C" fn mock_set_dev_fail(_dev: c_int) -> HipError {
        101
    }
    unsafe extern "C" fn mock_mem_info_track(free: *mut usize, total: *mut usize) -> HipError {
        MEM_INFO_CALLS.fetch_add(1, Ordering::Relaxed);
        MEM_INFO_SEEN_DEV.store(CURRENT_DEV.load(Ordering::Relaxed), Ordering::Relaxed);
        // SAFETY: Caller passes valid aligned pointers.
        unsafe {
            *free = 10usize << 30;
            *total = 24usize << 30;
        }
        HIP_SUCCESS
    }

    // Case 1: set_device succeeds -> mem_info sees ordinal 1, then prior device 0 is restored.
    CURRENT_DEV.store(0, Ordering::Relaxed);
    MEM_INFO_CALLS.store(0, Ordering::Relaxed);
    let syms_ok = RocmIntrospectSymbols {
        hip_get_device_count: mock_hip_count_two,
        hip_get_device: Some(mock_get_dev),
        hip_set_device: Some(mock_set_dev_ok),
        hip_device_get_name: Some(mock_hip_device_name),
        hip_device_total_mem: None,
        hip_device_get_attribute: Some(mock_hip_device_attr),
        hip_mem_get_info: Some(mock_mem_info_track),
    };
    // SAFETY: Valid local mock C-ABI symbols.
    let p1 = unsafe { rocm_get_device_properties_with_symbols(1, &syms_ok) }.expect("p1");
    assert_eq!(p1.total_memory, 24u64 << 30);
    assert_eq!(MEM_INFO_CALLS.load(Ordering::Relaxed), 1);
    assert_eq!(MEM_INFO_SEEN_DEV.load(Ordering::Relaxed), 1);
    assert_eq!(CURRENT_DEV.load(Ordering::Relaxed), 0);

    // Case 2: set_device fails -> mem_info is NOT invoked and total_memory == 0.
    MEM_INFO_CALLS.store(0, Ordering::Relaxed);
    let syms_fail = RocmIntrospectSymbols {
        hip_set_device: Some(mock_set_dev_fail),
        ..syms_ok
    };
    // SAFETY: Valid local mock C-ABI symbols.
    let p1_fail =
        unsafe { rocm_get_device_properties_with_symbols(1, &syms_fail) }.expect("p1_fail");
    assert_eq!(p1_fail.total_memory, 0);
    assert_eq!(MEM_INFO_CALLS.load(Ordering::Relaxed), 0);
}

#[test]
fn rccl_symbols_debug_does_not_invoke_ffi_and_rng_get_all_is_non_mutating() {
    static VERSION_CALLS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "C" fn counting_version(ver: *mut c_int) -> RcclResult {
        VERSION_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Caller passes aligned pointer.
        unsafe { *ver = 22105 };
        RCCL_SUCCESS
    }
    let syms = RcclSymbols {
        nccl_get_version: counting_version,
        nccl_get_unique_id: mock_rccl_get_unique_id,
        nccl_comm_init_rank: mock_rccl_comm_init_rank,
        nccl_comm_destroy: mock_rccl_comm_destroy,
        nccl_all_reduce: Some(mock_rccl_all_reduce),
        nccl_broadcast: None,
        nccl_all_gather: None,
        nccl_reduce_scatter: None,
        nccl_send: None,
        nccl_recv: None,
        nccl_group_start: None,
        nccl_group_end: None,
    };
    let _ = format!("{syms:?}");
    assert_eq!(
        VERSION_CALLS.load(Ordering::Relaxed),
        0,
        "Debug for RcclSymbols must not invoke nccl_get_version FFI"
    );

    // Verify rocm_get_rng_state_all does not insert absent ordinals into the table.
    let absent_ord = 962usize;
    let sparse_ord = 963usize;
    rocm_manual_seed(sparse_ord, 999);
    let all = rocm_get_rng_state_all();
    assert!(all.len() > sparse_ord);
    assert!(
        !rocm_rng_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .generators
            .contains_key(&absent_ord),
        "rocm_get_rng_state_all must not mutate the RNG table for absent ordinals"
    );
}
