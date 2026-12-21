//! Optional NVTX profiling runtime and NVIDIA NCCL dynamic collective loader.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::sync::OnceLock;

use fire_types::{FireError, FireResult};
use libloading::Library;

use crate::cuda::driver::CuStream;

// 4. NVTX Runtime Wrapper (`libnvToolsExt.so.1` / `nvToolsExt64_1.dll`)

pub type FnNvtxRangePushA = unsafe extern "system" fn(message: *const c_char) -> c_int;
pub type FnNvtxRangePop = unsafe extern "system" fn() -> c_int;
pub type FnNvtxMarkA = unsafe extern "system" fn(message: *const c_char);

/// Resolved NVIDIA Tools Extension (NVTX) C-ABI symbol table.
#[derive(Clone, Copy)]
pub struct NvtxSymbols {
    pub nvtx_range_push_a: FnNvtxRangePushA,
    pub nvtx_range_pop: FnNvtxRangePop,
    pub nvtx_mark_a: FnNvtxMarkA,
}

impl fmt::Debug for NvtxSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvtxSymbols").finish_non_exhaustive()
    }
}

/// Owned NVTX shared library handle paired with resolved range/mark function pointers.
pub struct LoadedNvtx {
    symbols: NvtxSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedNvtx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedNvtx")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// Returns platform-standard NVIDIA NVTX shared library filenames.
pub fn nvtx_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nvToolsExt64_1.dll", "nvToolsExt32_1.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libnvToolsExt.so.1", "libnvToolsExt.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libnvToolsExt.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libnvToolsExt.so.1", "libnvToolsExt.so"]
    }
}

impl LoadedNvtx {
    /// Attempts to dynamically load NVTX using tiered CUDA library discovery.
    pub fn try_load() -> Option<Self> {
        let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
            nvtx_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::None,
        )?;
        Self::from_library(loaded.lib)
    }

    /// Attempts to dynamically load NVTX from `candidates`.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Attempting to load optional NVIDIA NVTX shared library by filename;
            // absence cleanly activates the thread-local fallback stack.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        Self::from_library(loaded?)
    }

    fn from_library(lib: Library) -> Option<Self> {
        let nvtx_range_push_a = load_introspect_sym!(lib, b"nvtxRangePushA\0", FnNvtxRangePushA)?;
        let nvtx_range_pop = load_introspect_sym!(lib, b"nvtxRangePop\0", FnNvtxRangePop)?;
        let nvtx_mark_a = load_introspect_sym!(lib, b"nvtxMarkA\0", FnNvtxMarkA)?;
        Some(Self {
            symbols: NvtxSymbols {
                nvtx_range_push_a,
                nvtx_range_pop,
                nvtx_mark_a,
            },
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedNvtx`] from injected symbols (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid, non-null NVTX C-ABI entry point
    /// matching its declared signature (`nvtxRangePushA`, `nvtxRangePop`, `nvtxMarkA`) and must
    /// remain valid and thread-safe to invoke for the entire lifetime of the returned [`LoadedNvtx`].
    pub unsafe fn from_symbols(symbols: NvtxSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Pushes a range via this NVTX handle.
    pub fn range_push(&self, msg: &str) -> i32 {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`; `c_msg` is NUL-terminated.
        unsafe { (self.symbols.nvtx_range_push_a)(c_msg.as_ptr()) }
    }

    /// Pops a range via this NVTX handle.
    pub fn range_pop(&self) -> i32 {
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`.
        unsafe { (self.symbols.nvtx_range_pop)() }
    }

    /// Emits an instantaneous marker via this NVTX handle.
    pub fn mark(&self, msg: &str) {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`; `c_msg` is NUL-terminated.
        unsafe { (self.symbols.nvtx_mark_a)(c_msg.as_ptr()) };
    }
}

fn sanitize_c_string(msg: &str) -> CString {
    match CString::new(msg) {
        Ok(s) => s,
        Err(_) => {
            let clean: Vec<u8> = msg.bytes().filter(|&b| b != 0).collect();
            CString::new(clean).unwrap_or_default()
        }
    }
}

static NVTX_CACHE: OnceLock<Option<LoadedNvtx>> = OnceLock::new();

fn loaded_nvtx() -> Option<&'static LoadedNvtx> {
    NVTX_CACHE.get_or_init(LoadedNvtx::try_load).as_ref()
}

thread_local! {
    static NVTX_TLS_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static NVTX_TLS_MARK_COUNT: RefCell<u64> = const { RefCell::new(0) };
}

/// Returns `true` if the native NVIDIA NVTX library (`libnvToolsExt.so.1` / `nvToolsExt64_1.dll`)
/// was dynamically loaded on this host.
pub fn nvtx_is_available() -> bool {
    loaded_nvtx().is_some()
}

/// Returns the current thread-local NVTX range nesting depth.
pub fn nvtx_current_depth() -> usize {
    NVTX_TLS_STACK.try_with(|s| s.borrow().len()).unwrap_or(0)
}

/// Pushes a named NVTX profiling range onto the calling thread's stack (`torch.cuda.nvtx.range_push`).
///
/// Returns the zero-based depth of the started range (`0` for outermost, `1` for first nested, ...).
/// Works safely via a thread-local fallback stack even when the CUDA toolkit is absent.
pub fn nvtx_range_push(msg: &str) -> i32 {
    let fallback_depth = NVTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            let depth = stack.len();
            stack.push(msg.to_string());
            i32::try_from(depth).unwrap_or(i32::MAX)
        })
        .unwrap_or(0);
    if let Some(nvtx) = loaded_nvtx() {
        nvtx.range_push(msg)
    } else {
        fallback_depth
    }
}

/// Pops the most recent NVTX profiling range on the calling thread (`torch.cuda.nvtx.range_pop`).
///
/// Returns the zero-based depth of the ended range, or `-1` if the range stack is empty.
pub fn nvtx_range_pop() -> i32 {
    let fallback_depth = NVTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            if stack.pop().is_some() {
                i32::try_from(stack.len()).unwrap_or(i32::MAX)
            } else {
                -1
            }
        })
        .unwrap_or(-1);
    if let Some(nvtx) = loaded_nvtx() {
        nvtx.range_pop()
    } else {
        fallback_depth
    }
}

/// Emits an instantaneous NVTX profiling marker (`torch.cuda.nvtx.mark`).
///
/// Always safe even when `libnvToolsExt` is not installed on the host.
pub fn nvtx_mark(msg: &str) {
    let _ = NVTX_TLS_MARK_COUNT.try_with(|cell| {
        let mut c = cell.borrow_mut();
        *c = c.saturating_add(1);
    });
    if let Some(nvtx) = loaded_nvtx() {
        nvtx.mark(msg);
    }
}

// 5. Optional NVIDIA NCCL (`libnccl.so.2` / `nccl64_2.dll`) Dynamic Loader

/// NCCL status code (`ncclResult_t`); `0` (`NCCL_SUCCESS`) indicates success.
pub type NcclResult = c_int;

/// Opaque NCCL communicator handle (`ncclComm_t`).
pub type NcclComm = *mut c_void;

/// NCCL element data type enum (`ncclDataType_t`).
pub type NcclDataType = c_int;

/// NCCL collective reduction operator enum (`ncclRedOp_t`).
pub type NcclRedOp = c_int;

/// NCCL success status (`ncclSuccess`).
pub const NCCL_SUCCESS: NcclResult = 0;

/// Fixed-size 128-byte NCCL unique communicator rendezvous ID (`ncclUniqueId`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for NcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

impl fmt::Debug for NcclUniqueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclUniqueId")
            .field("len", &self.internal.len())
            .finish()
    }
}

// NCCL 2.x C-ABI function pointer signatures

pub type FnNcclGetVersion = unsafe extern "system" fn(version: *mut c_int) -> NcclResult;
pub type FnNcclGetUniqueId = unsafe extern "system" fn(unique_id: *mut NcclUniqueId) -> NcclResult;
pub type FnNcclCommInitRank = unsafe extern "system" fn(
    comm: *mut NcclComm,
    nranks: c_int,
    comm_id: NcclUniqueId,
    rank: c_int,
) -> NcclResult;
pub type FnNcclCommDestroy = unsafe extern "system" fn(comm: NcclComm) -> NcclResult;
pub type FnNcclAllReduce = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: NcclDataType,
    op: NcclRedOp,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclBroadcast = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: NcclDataType,
    root: c_int,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclAllGather = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    sendcount: usize,
    datatype: NcclDataType,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclReduceScatter = unsafe extern "system" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    recvcount: usize,
    datatype: NcclDataType,
    op: NcclRedOp,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclSend = unsafe extern "system" fn(
    sendbuff: *const c_void,
    count: usize,
    datatype: NcclDataType,
    peer: c_int,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclRecv = unsafe extern "system" fn(
    recvbuff: *mut c_void,
    count: usize,
    datatype: NcclDataType,
    peer: c_int,
    comm: NcclComm,
    stream: CuStream,
) -> NcclResult;
pub type FnNcclGroupStart = unsafe extern "system" fn() -> NcclResult;
pub type FnNcclGroupEnd = unsafe extern "system" fn() -> NcclResult;

/// Runtime availability, version, and collective symbol capability summary for NVIDIA NCCL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct NcclCapabilities {
    pub available: bool,
    pub version: Option<i32>,
    pub has_all_reduce: bool,
    pub has_broadcast: bool,
    pub has_all_gather: bool,
    pub has_reduce_scatter: bool,
    pub has_p2p: bool,
    pub has_group: bool,
}

/// Resolved NVIDIA NCCL 2.x C-ABI function pointer table.
#[derive(Clone, Copy)]
pub struct NcclSymbols {
    pub nccl_get_version: FnNcclGetVersion,
    pub nccl_get_unique_id: FnNcclGetUniqueId,
    pub nccl_comm_init_rank: FnNcclCommInitRank,
    pub nccl_comm_destroy: FnNcclCommDestroy,
    pub nccl_all_reduce: Option<FnNcclAllReduce>,
    pub nccl_broadcast: Option<FnNcclBroadcast>,
    pub nccl_all_gather: Option<FnNcclAllGather>,
    pub nccl_reduce_scatter: Option<FnNcclReduceScatter>,
    pub nccl_send: Option<FnNcclSend>,
    pub nccl_recv: Option<FnNcclRecv>,
    pub nccl_group_start: Option<FnNcclGroupStart>,
    pub nccl_group_end: Option<FnNcclGroupEnd>,
}

impl NcclSymbols {
    /// Queries the NCCL runtime version integer via `ncclGetVersion` (e.g. `22105` for 2.21.5).
    ///
    /// # Safety
    /// `self.nccl_get_version` must be a valid C-ABI function pointer adhering to the
    /// `ncclGetVersion(int*) -> ncclResult_t` contract and safe to invoke with a valid aligned
    /// `*mut c_int` on the calling thread.
    pub unsafe fn query_version(&self) -> Option<i32> {
        let mut ver: c_int = 0;
        // SAFETY: Caller guarantees `self.nccl_get_version` is a valid `ncclGetVersion` symbol
        // and `&mut ver` is aligned and writable.
        let rc = unsafe { (self.nccl_get_version)(&mut ver) };
        (rc == NCCL_SUCCESS && ver > 0).then_some(ver)
    }

    /// Summarizes which NCCL collective and point-to-point entry points are available.
    ///
    /// # Safety
    /// `self.nccl_get_version` must satisfy the safety contract of [`Self::query_version`].
    pub unsafe fn capabilities(&self) -> NcclCapabilities {
        // SAFETY: Caller upholds the `query_version` safety contract.
        let version = unsafe { self.query_version() };
        NcclCapabilities {
            available: true,
            version,
            has_all_reduce: self.nccl_all_reduce.is_some(),
            has_broadcast: self.nccl_broadcast.is_some(),
            has_all_gather: self.nccl_all_gather.is_some(),
            has_reduce_scatter: self.nccl_reduce_scatter.is_some(),
            has_p2p: self.nccl_send.is_some() && self.nccl_recv.is_some(),
            has_group: self.nccl_group_start.is_some() && self.nccl_group_end.is_some(),
        }
    }
}

impl fmt::Debug for NcclSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclSymbols")
            .field("has_all_reduce", &self.nccl_all_reduce.is_some())
            .field("has_broadcast", &self.nccl_broadcast.is_some())
            .field("has_all_gather", &self.nccl_all_gather.is_some())
            .field("has_reduce_scatter", &self.nccl_reduce_scatter.is_some())
            .field(
                "has_p2p",
                &(self.nccl_send.is_some() && self.nccl_recv.is_some()),
            )
            .field(
                "has_group",
                &(self.nccl_group_start.is_some() && self.nccl_group_end.is_some()),
            )
            .finish()
    }
}

/// Owned NVIDIA NCCL shared library handle paired with resolved NCCL 2.x symbols.
pub struct NcclLib {
    pub(super) symbols: NcclSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for NcclLib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NcclLib")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .finish()
    }
}

/// Returns platform-standard NVIDIA NCCL shared library filenames.
pub fn nccl_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["nccl64_2.dll", "nccl.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libnccl.so.2", "libnccl.so"]
    }
    #[cfg(target_os = "macos")]
    {
        &["libnccl.dylib"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
    {
        &["libnccl.so.2", "libnccl.so"]
    }
}

impl NcclLib {
    /// Attempts to dynamically load NVIDIA NCCL using tiered CUDA library discovery.
    pub fn try_load() -> Option<Self> {
        let loaded = crate::cuda::lib_discovery::load_cuda_library_tiered(
            nccl_library_candidates(),
            None,
            crate::cuda::lib_discovery::CudaCompanionKind::None,
        )?;
        Self::from_library(loaded.lib)
    }

    /// Attempts to dynamically load NVIDIA NCCL from `candidates` and resolve symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional NVIDIA NCCL shared library by standard filename;
            // absence cleanly returns `None`.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        Self::from_library(loaded?)
    }

    fn from_library(lib: Library) -> Option<Self> {
        let nccl_get_version = load_introspect_sym!(lib, b"ncclGetVersion\0", FnNcclGetVersion)?;
        let nccl_get_unique_id =
            load_introspect_sym!(lib, b"ncclGetUniqueId\0", FnNcclGetUniqueId)?;
        let nccl_comm_init_rank =
            load_introspect_sym!(lib, b"ncclCommInitRank\0", FnNcclCommInitRank)?;
        let nccl_comm_destroy = load_introspect_sym!(lib, b"ncclCommDestroy\0", FnNcclCommDestroy)?;

        let symbols = NcclSymbols {
            nccl_get_version,
            nccl_get_unique_id,
            nccl_comm_init_rank,
            nccl_comm_destroy,
            nccl_all_reduce: load_introspect_sym!(lib, b"ncclAllReduce\0", FnNcclAllReduce),
            nccl_broadcast: load_introspect_sym!(lib, b"ncclBroadcast\0", FnNcclBroadcast),
            nccl_all_gather: load_introspect_sym!(lib, b"ncclAllGather\0", FnNcclAllGather),
            nccl_reduce_scatter: load_introspect_sym!(
                lib,
                b"ncclReduceScatter\0",
                FnNcclReduceScatter
            ),
            nccl_send: load_introspect_sym!(lib, b"ncclSend\0", FnNcclSend),
            nccl_recv: load_introspect_sym!(lib, b"ncclRecv\0", FnNcclRecv),
            nccl_group_start: load_introspect_sym!(lib, b"ncclGroupStart\0", FnNcclGroupStart),
            nccl_group_end: load_introspect_sym!(lib, b"ncclGroupEnd\0", FnNcclGroupEnd),
        };

        Some(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs an [`NcclLib`] from an injected symbol table (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid, non-null NCCL 2.x C-ABI entry point
    /// adhering to its declared signature and must remain valid and safe to invoke for the entire
    /// lifetime of the returned [`NcclLib`].
    pub unsafe fn from_symbols(symbols: NcclSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Queries the NCCL runtime version integer for this instance.
    #[inline]
    pub fn version(&self) -> Option<i32> {
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`.
        unsafe { self.symbols.query_version() }
    }

    /// Returns the collective capability summary for this loaded NCCL instance.
    #[inline]
    pub fn capabilities(&self) -> NcclCapabilities {
        // SAFETY: `self.symbols` is private and upheld valid for `self`'s lifetime by
        // `try_load_from_candidates` or `unsafe fn from_symbols`.
        unsafe { self.symbols.capabilities() }
    }
}

/// Converts a raw NCCL status code (`ncclResult_t`) into `FireResult<()>`.
#[inline]
pub fn nccl_check(status: NcclResult, op: &str) -> FireResult<()> {
    if status == NCCL_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "NCCL '{op}' failed with ncclResult_t {status}"
        )))
    }
}

static NCCL_CACHE: OnceLock<Option<NcclLib>> = OnceLock::new();

/// Returns the cached process-wide [`NcclLib`] handle, if NCCL was dynamically loaded.
pub fn loaded_nccl() -> Option<&'static NcclLib> {
    NCCL_CACHE.get_or_init(NcclLib::try_load).as_ref()
}

/// Returns `true` if NVIDIA NCCL (`libnccl.so.2` / `nccl64_2.dll`) is dynamically available.
pub fn nccl_is_available() -> bool {
    loaded_nccl().is_some()
}

/// Returns the runtime NCCL version integer (e.g. `22105` for 2.21.5), or `None` if unavailable.
pub fn nccl_version() -> Option<i32> {
    loaded_nccl().and_then(NcclLib::version)
}

/// Probes and returns cached NVIDIA NCCL collective capability flags.
pub fn nccl_capabilities() -> NcclCapabilities {
    loaded_nccl().map(NcclLib::capabilities).unwrap_or_default()
}
