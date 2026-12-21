use self::mock_vram::{is_live_ptr, mock_driver};
use super::*;

pub(crate) mod mock_vram {
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Mutex, OnceLock};

    use crate::cuda::driver::{
        CUevent, CUgraph, CUgraphExec, CuContext, CuDevice, CuDevicePtr, CuFunction, CuModule,
        CuResult, CuStream, CuStreamCaptureMode, CudaAsyncSymbols, CudaRuntimeSymbols,
        LoadedCudaDriver, TotalMemFn, CUDA_SUCCESS,
    };

    const POISON_BYTE: u8 = 0xCC;

    static NEXT_PTR: AtomicU64 = AtomicU64::new(0x1000_0000);
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x2000);
    pub(crate) static LAUNCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static MODULE_LOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static MODULE_UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static CTX_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static MOCK_ASYNC_TEST_LOCK: Mutex<()> = Mutex::new(());
    pub(crate) static ASYNC_HTOD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static ASYNC_DTOH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_PRIORITY_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_QUERY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static STREAM_WAIT_EVENT_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_CREATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_RECORD_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_QUERY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static EVENT_ELAPSED_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static PINNED_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static PINNED_FREE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_BEGIN_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_END_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_INSTANTIATE_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_INSTANTIATE_V2_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_LAUNCH_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
    pub(crate) static GRAPH_EXEC_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);

    fn vram_table() -> &'static Mutex<HashMap<CuDevicePtr, Vec<u8>>> {
        static TABLE: OnceLock<Mutex<HashMap<CuDevicePtr, Vec<u8>>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn pinned_table() -> &'static Mutex<HashMap<usize, std::alloc::Layout>> {
        static TABLE: OnceLock<Mutex<HashMap<usize, std::alloc::Layout>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(crate) fn is_live_ptr(ptr: CuDevicePtr) -> bool {
        vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .contains_key(&ptr)
    }

    unsafe extern "system" fn mock_cu_init(_flags: c_uint) -> CuResult {
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_driver_ver(ver: *mut c_int) -> CuResult {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *ver = 12060 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_count(count: *mut c_int) -> CuResult {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = 1 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_get(dev: *mut CuDevice, ordinal: c_int) -> CuResult {
        if dev.is_null() || !(0..1).contains(&ordinal) {
            return 101;
        }
        // SAFETY: Checked non-null.
        unsafe { *dev = ordinal };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_device_name(
        name: *mut c_char,
        len: c_int,
        _dev: CuDevice,
    ) -> CuResult {
        if name.is_null() || len <= 0 {
            return 1;
        }
        let label = b"Mock CUDA RTX 5090\0";
        let n = label.len().min(len as usize);
        // SAFETY: `name` has at least `len` writable bytes and `n <= len`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_total_mem_v2(bytes: *mut usize, _dev: CuDevice) -> CuResult {
        if bytes.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *bytes = 24 * 1024 * 1024 * 1024usize };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_create(
        pctx: *mut CuContext,
        _flags: c_uint,
        _dev: CuDevice,
    ) -> CuResult {
        if pctx.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *pctx = id as CuContext };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_destroy(ctx: CuContext) -> CuResult {
        if ctx.is_null() {
            return 1;
        }
        CTX_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_set_current(_ctx: CuContext) -> CuResult {
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_alloc(
        dptr: *mut CuDevicePtr,
        bytesize: usize,
    ) -> CuResult {
        if dptr.is_null() || bytesize == 0 {
            return 1;
        }
        let addr = NEXT_PTR.fetch_add(0x10_0000, Ordering::Relaxed);
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        table.insert(addr, vec![POISON_BYTE; bytesize]);
        // SAFETY: Checked non-null.
        unsafe { *dptr = addr };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_free(dptr: CuDevicePtr) -> CuResult {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        if table.remove(&dptr).is_some() {
            CUDA_SUCCESS
        } else {
            1
        }
    }

    unsafe extern "system" fn mock_cu_memcpy_htod(
        dst_device: CuDevicePtr,
        src_host: *const c_void,
        byte_count: usize,
    ) -> CuResult {
        if src_host.is_null() && byte_count > 0 {
            return 1;
        }
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&dst_device) else {
            return 1;
        };
        if byte_count > buf.len() {
            return 1;
        }
        // SAFETY: `src_host` is non-null with `byte_count` readable bytes; `buf` has >= `byte_count`.
        unsafe {
            ptr::copy_nonoverlapping(src_host.cast::<u8>(), buf.as_mut_ptr(), byte_count);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_dtoh(
        dst_host: *mut c_void,
        src_device: CuDevicePtr,
        byte_count: usize,
    ) -> CuResult {
        if dst_host.is_null() && byte_count > 0 {
            return 1;
        }
        let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get(&src_device) else {
            return 1;
        };
        if byte_count > buf.len() {
            return 1;
        }
        // SAFETY: `dst_host` is non-null with `byte_count` writable bytes; `buf` has >= `byte_count`.
        unsafe {
            ptr::copy_nonoverlapping(buf.as_ptr(), dst_host.cast::<u8>(), byte_count);
        }
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_dtod(
        dst_device: CuDevicePtr,
        src_device: CuDevicePtr,
        byte_count: usize,
    ) -> CuResult {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        fn locate(
            table: &HashMap<CuDevicePtr, Vec<u8>>,
            address: CuDevicePtr,
            byte_count: usize,
        ) -> Option<(CuDevicePtr, std::ops::Range<usize>)> {
            table
                .iter()
                .filter_map(|(&base, bytes)| {
                    let start = usize::try_from(address.checked_sub(base)?).ok()?;
                    let end = start.checked_add(byte_count)?;
                    (end <= bytes.len()).then_some((base, start..end))
                })
                .max_by_key(|(base, _)| *base)
        }
        let Some((src_base, src_range)) = locate(&table, src_device, byte_count) else {
            return 1;
        };
        let Some((dst_base, dst_range)) = locate(&table, dst_device, byte_count) else {
            return 1;
        };
        let src_copy = table[&src_base][src_range].to_vec();
        table.get_mut(&dst_base).expect("located buffer")[dst_range].copy_from_slice(&src_copy);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_dtod_async(
        dst_device: CuDevicePtr,
        src_device: CuDevicePtr,
        byte_count: usize,
        stream: CuStream,
    ) -> CuResult {
        if stream.is_null() {
            return 1;
        }
        // SAFETY: The mock validates that both ranges exist before copying their bytes.
        unsafe { mock_cu_memcpy_dtod(dst_device, src_device, byte_count) }
    }

    unsafe extern "system" fn mock_cu_memset_d8_async(
        dst_device: CuDevicePtr,
        uc: u8,
        n: usize,
        stream: CuStream,
    ) -> CuResult {
        if stream.is_null() {
            return 1;
        }
        // SAFETY: The mock validates range ownership before filling bytes.
        unsafe { mock_cu_memset_d8(dst_device, uc, n) }
    }

    unsafe extern "system" fn mock_cu_memset_d8(
        dst_device: CuDevicePtr,
        uc: u8,
        n: usize,
    ) -> CuResult {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&dst_device) else {
            return 1;
        };
        if n > buf.len() {
            return 1;
        }
        buf[..n].fill(uc);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_module_load_data(
        module: *mut CuModule,
        image: *const c_void,
    ) -> CuResult {
        if module.is_null() || image.is_null() {
            return 1;
        }
        MODULE_LOAD_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *module = id as CuModule };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_module_unload(hmod: CuModule) -> CuResult {
        if hmod.is_null() {
            return 1;
        }
        MODULE_UNLOAD_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_module_get_function(
        hfunc: *mut CuFunction,
        hmod: CuModule,
        name: *const c_char,
    ) -> CuResult {
        if hfunc.is_null() || hmod.is_null() || name.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *hfunc = id as CuFunction };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_launch_kernel(
        f: CuFunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        _shared_mem_bytes: c_uint,
        _h_stream: CuStream,
        _kernel_params: *mut *mut c_void,
        _extra: *mut *mut c_void,
    ) -> CuResult {
        if f.is_null()
            || grid_dim_x == 0
            || grid_dim_y == 0
            || grid_dim_z == 0
            || block_dim_x == 0
            || block_dim_y == 0
            || block_dim_z == 0
        {
            return 1;
        }
        LAUNCH_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_create(
        ph_stream: *mut CuStream,
        _flags: c_uint,
    ) -> CuResult {
        if ph_stream.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_stream = id as CuStream };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_destroy(h_stream: CuStream) -> CuResult {
        if h_stream.is_null() {
            return 1;
        }
        STREAM_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_synchronize(h_stream: CuStream) -> CuResult {
        if h_stream.is_null() {
            return 1;
        }
        SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_ctx_synchronize() -> CuResult {
        SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    pub(crate) fn mock_runtime_symbols() -> CudaRuntimeSymbols {
        CudaRuntimeSymbols {
            cu_init: mock_cu_init,
            cu_driver_get_version: Some(mock_cu_driver_ver),
            cu_device_get_count: mock_cu_device_count,
            cu_device_get: mock_cu_device_get,
            cu_device_get_name: mock_cu_device_name,
            cu_device_total_mem: Some(TotalMemFn::V2(mock_cu_total_mem_v2)),
            cu_ctx_create: mock_cu_ctx_create,
            cu_ctx_destroy: mock_cu_ctx_destroy,
            cu_ctx_set_current: mock_cu_ctx_set_current,
            cu_mem_alloc: mock_cu_mem_alloc,
            cu_mem_free: mock_cu_mem_free,
            cu_memcpy_htod: mock_cu_memcpy_htod,
            cu_memcpy_dtoh: mock_cu_memcpy_dtoh,
            cu_memcpy_dtod: mock_cu_memcpy_dtod,
            cu_memset_d8: mock_cu_memset_d8,
            cu_module_load_data: mock_cu_module_load_data,
            cu_module_unload: mock_cu_module_unload,
            cu_module_get_function: mock_cu_module_get_function,
            cu_launch_kernel: mock_cu_launch_kernel,
            cu_stream_create: mock_cu_stream_create,
            cu_stream_destroy: mock_cu_stream_destroy,
            cu_stream_synchronize: mock_cu_stream_synchronize,
            cu_ctx_synchronize: mock_cu_ctx_synchronize,
        }
    }

    unsafe extern "system" fn mock_cu_stream_create_with_priority(
        ph_stream: *mut CuStream,
        _flags: c_uint,
        _priority: c_int,
    ) -> CuResult {
        if ph_stream.is_null() {
            return 1;
        }
        STREAM_PRIORITY_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_stream = id as CuStream };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_query(_h_stream: CuStream) -> CuResult {
        STREAM_QUERY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_wait_event(
        _h_stream: CuStream,
        h_event: CUevent,
        _flags: c_uint,
    ) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        STREAM_WAIT_EVENT_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_create(
        ph_event: *mut CUevent,
        _flags: c_uint,
    ) -> CuResult {
        if ph_event.is_null() {
            return 1;
        }
        EVENT_CREATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_event = id as CUevent };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_destroy(h_event: CUevent) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_record(
        h_event: CUevent,
        _h_stream: CuStream,
    ) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_RECORD_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_synchronize(h_event: CUevent) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_SYNC_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_query(h_event: CUevent) -> CuResult {
        if h_event.is_null() {
            return 1;
        }
        EVENT_QUERY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_event_elapsed_time(
        p_ms: *mut f32,
        h_start: CUevent,
        h_end: CUevent,
    ) -> CuResult {
        if p_ms.is_null() || h_start.is_null() || h_end.is_null() {
            return 1;
        }
        EVENT_ELAPSED_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *p_ms = 1.25f32 };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_alloc_host(
        pp: *mut *mut c_void,
        bytesize: usize,
    ) -> CuResult {
        if pp.is_null() || bytesize == 0 {
            return 1;
        }
        let Ok(layout) = std::alloc::Layout::from_size_align(bytesize, 64) else {
            return 2;
        };
        // SAFETY: `bytesize > 0` and alignment 64 is a valid power of two.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if raw.is_null() {
            return 2;
        }
        pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(raw as usize, layout);
        PINNED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *pp = raw.cast::<c_void>() };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_mem_free_host(p: *mut c_void) -> CuResult {
        if p.is_null() {
            return CUDA_SUCCESS;
        }
        let layout = pinned_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(p as usize));
        let Some(layout) = layout else {
            return 1;
        };
        PINNED_FREE_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `p` was allocated via `std::alloc::alloc_zeroed(layout)` and removed once here.
        unsafe { std::alloc::dealloc(p.cast::<u8>(), layout) };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_memcpy_htod_async(
        dst_device: CuDevicePtr,
        src_host: *const c_void,
        byte_count: usize,
        _h_stream: CuStream,
    ) -> CuResult {
        ASYNC_HTOD_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding validated host/device copy parameters to mock H2D handler.
        unsafe { mock_cu_memcpy_htod(dst_device, src_host, byte_count) }
    }

    unsafe extern "system" fn mock_cu_memcpy_dtoh_async(
        dst_host: *mut c_void,
        src_device: CuDevicePtr,
        byte_count: usize,
        _h_stream: CuStream,
    ) -> CuResult {
        ASYNC_DTOH_CALLS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding validated host/device copy parameters to mock D2H handler.
        unsafe { mock_cu_memcpy_dtoh(dst_host, src_device, byte_count) }
    }

    unsafe extern "system" fn mock_cu_stream_begin_capture(
        h_stream: CuStream,
        _mode: CuStreamCaptureMode,
    ) -> CuResult {
        if h_stream.is_null() {
            return 1;
        }
        GRAPH_BEGIN_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_stream_end_capture(
        h_stream: CuStream,
        ph_graph: *mut CUgraph,
    ) -> CuResult {
        if h_stream.is_null() || ph_graph.is_null() {
            return 1;
        }
        GRAPH_END_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_graph = id as CUgraph };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_instantiate_with_flags(
        ph_exec: *mut CUgraphExec,
        h_graph: CUgraph,
        _flags: u64,
    ) -> CuResult {
        if ph_exec.is_null() || h_graph.is_null() {
            return 1;
        }
        GRAPH_INSTANTIATE_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_exec = id as CUgraphExec };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_instantiate_v2(
        ph_exec: *mut CUgraphExec,
        h_graph: CUgraph,
        _ph_err: *mut *mut c_void,
        _log: *mut c_char,
        _buf_sz: usize,
    ) -> CuResult {
        if ph_exec.is_null() || h_graph.is_null() {
            return 1;
        }
        GRAPH_INSTANTIATE_V2_CALLS.fetch_add(1, Ordering::Relaxed);
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *ph_exec = id as CUgraphExec };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_launch(
        h_exec: CUgraphExec,
        _h_stream: CuStream,
    ) -> CuResult {
        if h_exec.is_null() {
            return 1;
        }
        GRAPH_LAUNCH_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_destroy(h_graph: CUgraph) -> CuResult {
        if h_graph.is_null() {
            return 1;
        }
        GRAPH_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    unsafe extern "system" fn mock_cu_graph_exec_destroy(h_exec: CUgraphExec) -> CuResult {
        if h_exec.is_null() {
            return 1;
        }
        GRAPH_EXEC_DESTROY_CALLS.fetch_add(1, Ordering::Relaxed);
        CUDA_SUCCESS
    }

    pub(crate) fn mock_async_symbols() -> CudaAsyncSymbols {
        CudaAsyncSymbols {
            cu_stream_create_with_priority: Some(mock_cu_stream_create_with_priority),
            cu_stream_query: Some(mock_cu_stream_query),
            cu_stream_wait_event: Some(mock_cu_stream_wait_event),
            cu_event_create: Some(mock_cu_event_create),
            cu_event_destroy: Some(mock_cu_event_destroy),
            cu_event_record: Some(mock_cu_event_record),
            cu_event_synchronize: Some(mock_cu_event_synchronize),
            cu_event_query: Some(mock_cu_event_query),
            cu_event_elapsed_time: Some(mock_cu_event_elapsed_time),
            cu_mem_alloc_host: Some(mock_cu_mem_alloc_host),
            cu_mem_free_host: Some(mock_cu_mem_free_host),
            cu_memcpy_htod_async: Some(mock_cu_memcpy_htod_async),
            cu_memcpy_dtoh_async: Some(mock_cu_memcpy_dtoh_async),
            cu_memcpy_dtod_async: Some(mock_cu_memcpy_dtod_async),
            cu_memset_d8_async: Some(mock_cu_memset_d8_async),
            cu_stream_begin_capture: Some(mock_cu_stream_begin_capture),
            cu_stream_end_capture: Some(mock_cu_stream_end_capture),
            cu_graph_instantiate_with_flags: Some(mock_cu_graph_instantiate_with_flags),
            cu_graph_instantiate_v2: Some(mock_cu_graph_instantiate_v2),
            cu_graph_launch: Some(mock_cu_graph_launch),
            cu_graph_destroy: Some(mock_cu_graph_destroy),
            cu_graph_exec_destroy: Some(mock_cu_graph_exec_destroy),
        }
    }

    pub(crate) fn mock_driver() -> std::sync::Arc<LoadedCudaDriver> {
        std::sync::Arc::new(LoadedCudaDriver::from_symbols(mock_runtime_symbols()))
    }

    pub(crate) fn mock_driver_with_async() -> std::sync::Arc<LoadedCudaDriver> {
        std::sync::Arc::new(LoadedCudaDriver::from_symbols_with_async(
            mock_runtime_symbols(),
            mock_async_symbols(),
        ))
    }
}

#[test]
fn cuda_buffer_copy_device_range_respects_offsets_and_logical_lengths() {
    let handle = CudaRuntimeHandle::new(
        0,
        mock_vram::mock_driver_with_async(),
        0xCAFEusize as CuContext,
        0xF00Dusize as CuStream,
    );
    let pool = CudaSlabPool::new(handle);
    let source = pool.alloc_from_bytes(&[10, 20, 30, 40]).expect("source");
    let mut destination = pool
        .alloc_from_bytes(&[1, 2, 3, 4, 5])
        .expect("destination");
    assert!(destination.can_copy_async_on_default_stream());

    destination
        .copy_from_device_range(2, &source, 1, 2)
        .expect("copy middle of source into destination");
    assert_eq!(
        destination.read_to_host_bytes().expect("read destination"),
        [1, 2, 20, 30, 5]
    );

    assert!(matches!(
        destination.copy_from_device_range(4, &source, 1, 2),
        Err(FireError::OutOfBounds(_))
    ));
    assert!(matches!(
        destination.copy_from_device_range(0, &source, 3, 2),
        Err(FireError::OutOfBounds(_))
    ));
    assert!(matches!(
        destination.copy_from_device_range(usize::MAX, &source, 0, 2),
        Err(FireError::OutOfBounds(_))
    ));
    destination
        .copy_from_device_range(5, &source, 4, 0)
        .expect("empty copy at end of buffers");
    assert_eq!(
        destination.read_to_host_bytes().expect("read destination"),
        [1, 2, 20, 30, 5]
    );
}

#[test]
fn training_pool_reuses_aligned_slabs_within_idle_cap() {
    let handle = CudaRuntimeHandle::new(
        0,
        mock_driver(),
        0xCAFEusize as CuContext,
        0xF00Dusize as CuStream,
    );
    let quantum = 256 * 1024;
    let pool = CudaSlabPool::configured(handle, 3 * quantum, true);
    let first = pool.alloc_uninit(2 * quantum + 1).unwrap();
    let second = pool.alloc_uninit(3 * quantum).unwrap();
    let ptr = first.device_ptr();
    assert_eq!(first.capacity(), 3 * quantum);
    drop(first);
    drop(second);
    assert_eq!(pool.stats().reserved_pooled_bytes, 3 * quantum);
    let reused = pool.alloc_uninit(3 * quantum - 1).unwrap();
    assert_eq!(reused.device_ptr(), ptr);
    assert_eq!(reused.len(), 3 * quantum - 1);
    assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    assert!(pool.alloc_uninit(usize::MAX).is_err());
}

#[test]
fn cuda_slab_pool_reuses_slabs_zeroes_memory_and_empties_cache() {
    let driver = mock_driver();
    let handle =
        CudaRuntimeHandle::new(0, driver, 0xCAFEusize as CuContext, 0xF00Dusize as CuStream);
    let pool = CudaSlabPool::new(handle);

    // 1) Initial alloc_zeroed clears uninitialized poison bytes (0xCC -> 0x00).
    let mut buf1 = pool.alloc_zeroed(300).expect("alloc_zeroed 300");
    let ptr1 = buf1.device_ptr();
    assert_ne!(ptr1, 0);
    assert_eq!(buf1.len(), 300);
    assert_eq!(buf1.capacity(), 512);
    assert!(is_live_ptr(ptr1));
    assert!(buf1
        .read_to_host_bytes()
        .expect("d2h")
        .iter()
        .all(|&b| b == 0));

    // 2) Write non-zero pattern H2D -> verify D2H round-trip byte integrity.
    let pattern: Vec<u8> = (0..300).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
    buf1.write_from_host_bytes(&pattern).expect("h2d");
    assert_eq!(buf1.read_to_host_bytes().expect("d2h"), pattern);

    let st_live = pool.stats();
    assert_eq!(st_live.active_bytes, 300);
    assert_eq!(st_live.peak_active_bytes, 300);
    assert_eq!(st_live.reserved_pooled_bytes, 0);
    assert_eq!(st_live.alloc_calls, 1);
    assert_eq!(st_live.pool_hits, 0);

    // 3) Drop returns slab to pool (remains live in mock VRAM, tracked as reserved).
    drop(buf1);
    assert!(is_live_ptr(ptr1));
    let st_pooled = pool.stats();
    assert_eq!(st_pooled.active_bytes, 0);
    assert_eq!(st_pooled.reserved_pooled_bytes, 512);

    // 4) Next alloc_zeroed in same 512B bucket reuses exact `ptr1` AND zeroes stale bytes!
    let buf2 = pool.alloc_zeroed(400).expect("reused alloc_zeroed 400");
    assert_eq!(
        buf2.device_ptr(),
        ptr1,
        "slab pool must reuse freed CuDevicePtr"
    );
    assert_eq!(pool.stats().pool_hits, 1);
    assert_eq!(pool.stats().active_bytes, 400);
    assert_eq!(pool.stats().peak_active_bytes, 400);
    assert_eq!(pool.stats().reserved_pooled_bytes, 0);
    assert!(
        buf2.read_to_host_bytes()
            .expect("d2h zeroed")
            .iter()
            .all(|&b| b == 0),
        "reused slab must be freshly zeroed via cuMemsetD8_v2"
    );

    // 5) reset_peak lowers peak to current active bytes.
    drop(buf2);
    assert_eq!(pool.stats().active_bytes, 0);
    assert_eq!(pool.stats().reserved_pooled_bytes, 512);
    pool.reset_peak();
    assert_eq!(pool.stats().peak_active_bytes, 0);

    // 6) empty_cache invokes cuMemFree_v2 on all pooled slabs and drops reserved bytes to 0.
    pool.empty_cache();
    assert!(
        !is_live_ptr(ptr1),
        "empty_cache must free pooled VRAM pointer"
    );
    let st_empty = pool.stats();
    assert_eq!(st_empty.active_bytes, 0);
    assert_eq!(st_empty.reserved_pooled_bytes, 0);
}

#[test]
fn cuda_buffer_h2d_d2d_d2h_and_validation_checks() {
    let driver = mock_driver();
    let handle0 = CudaRuntimeHandle::new(
        0,
        Arc::clone(&driver),
        0xBEEFusize as CuContext,
        0x1111usize as CuStream,
    );
    let handle0_other = CudaRuntimeHandle::new(
        0,
        Arc::clone(&driver),
        0xBEE2usize as CuContext,
        0x2222usize as CuStream,
    );
    let handle1 =
        CudaRuntimeHandle::new(1, driver, 0xBEE3usize as CuContext, 0x3333usize as CuStream);
    let pool0 = CudaSlabPool::new(handle0);
    let pool0_other = CudaSlabPool::new(handle0_other);
    let pool1 = CudaSlabPool::new(handle1);

    let payload: Vec<u8> = (0..1024).map(|i| (i ^ 0x5A) as u8).collect();
    let src = pool0.alloc_from_bytes(&payload).expect("alloc_from_bytes");
    assert_eq!(src.ordinal(), 0);
    assert_eq!(src.read_to_host_bytes().expect("d2h src"), payload);

    let mut dst = pool0.alloc_zeroed(1024).expect("alloc_zeroed dst");
    assert_ne!(src.device_ptr(), dst.device_ptr());
    dst.copy_from_device(&src).expect("d2d copy");
    assert_eq!(dst.read_to_host_bytes().expect("d2h dst"), payload);

    // Self-copy is a safe no-op.
    let mut self_copy = pool0.alloc_from_bytes(&[1, 2, 3, 4]).expect("small");
    assert!(self_copy.write_from_host_bytes(&[9, 8]).is_err());
    let mut wrong_len = pool0.alloc_zeroed(8).expect("8B");
    assert!(matches!(
        wrong_len.copy_from_device(&self_copy),
        Err(FireError::ShapeMismatch(_))
    ));
    let mut wrong_dev = pool1.alloc_zeroed(4).expect("dev1");
    assert!(matches!(
        wrong_dev.copy_from_device(&self_copy),
        Err(FireError::DeviceMismatch(_))
    ));
    // Distinct pool/context on the SAME ordinal must also be rejected!
    let mut same_ord_diff_pool = pool0_other.alloc_zeroed(4).expect("dev0 other pool");
    assert!(matches!(
        same_ord_diff_pool.copy_from_device(&self_copy),
        Err(FireError::DeviceMismatch(_))
    ));

    // Zero-length allocations work cleanly without touching cuMemAlloc.
    let mut empty = pool0.alloc_zeroed(0).expect("zero-len");
    assert!(empty.is_empty());
    assert_eq!(empty.device_ptr(), 0);
    assert!(empty.read_to_host_bytes().expect("empty d2h").is_empty());
    empty.write_from_host_bytes(&[]).expect("empty h2d");
    let empty2 = pool0.alloc_from_bytes(&[]).expect("empty from_bytes");
    empty.copy_from_device(&empty2).expect("empty d2d");

    let src_ptr = src.device_ptr();
    let dst_ptr = dst.device_ptr();
    drop((
        src,
        dst,
        self_copy,
        wrong_len,
        wrong_dev,
        same_ord_diff_pool,
        empty,
        empty2,
    ));
    pool0.empty_cache();
    pool0_other.empty_cache();
    pool1.empty_cache();
    assert!(!is_live_ptr(src_ptr));
    assert!(!is_live_ptr(dst_ptr));
}
