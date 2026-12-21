//! Optional AMD ROCTX profiling runtime wrapper and runtime-loaded AMD RCCL dynamic loader.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;
use std::sync::OnceLock;

use fire_types::{FireError, FireResult};
use libloading::Library;

use crate::rocm::driver::HipStream;

pub type FnRoctxRangePushA = unsafe extern "C" fn(message: *const c_char) -> c_int;
pub type FnRoctxRangePop = unsafe extern "C" fn() -> c_int;
pub type FnRoctxMarkA = unsafe extern "C" fn(message: *const c_char);

/// Resolved AMD ROCm TX (ROCTX) C-ABI symbol table.
#[derive(Clone, Copy)]
pub struct RoctxSymbols {
    pub roctx_range_push_a: FnRoctxRangePushA,
    pub roctx_range_pop: FnRoctxRangePop,
    pub roctx_mark_a: FnRoctxMarkA,
}

impl fmt::Debug for RoctxSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RoctxSymbols").finish_non_exhaustive()
    }
}

/// Owned ROCTX shared library handle paired with resolved range/mark function pointers.
pub struct LoadedRoctx {
    symbols: RoctxSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for LoadedRoctx {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LoadedRoctx")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .finish()
    }
}

/// Returns platform-standard AMD ROCTX shared library filenames.
pub fn roctx_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["roctx64.dll", "libroctx64.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &[
            "librocprofiler-sdk-roctx.so.1",
            "librocprofiler-sdk-roctx.so",
            "libroctx64.so.4",
            "libroctx64.so.1",
            "libroctx64.so",
        ]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &[
            "librocprofiler-sdk-roctx.so.1",
            "librocprofiler-sdk-roctx.so",
            "libroctx64.so.4",
            "libroctx64.so.1",
            "libroctx64.so",
        ]
    }
}

impl LoadedRoctx {
    /// Attempts to dynamically load ROCTX from platform-standard shared libraries.
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(roctx_library_candidates())
    }

    /// Attempts to dynamically load ROCTX from `candidates`.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Attempting to load optional AMD ROCTX shared library by filename;
            // absence cleanly activates the thread-local fallback stack.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;
        let roctx_range_push_a =
            load_rocm_introspect_sym!(lib, b"roctxRangePushA\0", FnRoctxRangePushA)?;
        let roctx_range_pop = load_rocm_introspect_sym!(lib, b"roctxRangePop\0", FnRoctxRangePop)?;
        let roctx_mark_a = load_rocm_introspect_sym!(lib, b"roctxMarkA\0", FnRoctxMarkA)?;
        Some(Self {
            symbols: RoctxSymbols {
                roctx_range_push_a,
                roctx_range_pop,
                roctx_mark_a,
            },
            _lib: Some(lib),
        })
    }

    /// Constructs a [`LoadedRoctx`] from injected symbols (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid ROCTX C-ABI entry point that remains
    /// valid for the entire lifetime of the returned [`LoadedRoctx`].
    pub unsafe fn from_symbols(symbols: RoctxSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Pushes a range via this ROCTX handle.
    pub fn range_push(&self, msg: &str) -> i32 {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols.roctx_range_push_a` is valid and `c_msg` is NUL-terminated.
        unsafe { (self.symbols.roctx_range_push_a)(c_msg.as_ptr()) }
    }

    /// Pops a range via this ROCTX handle.
    pub fn range_pop(&self) -> i32 {
        // SAFETY: `self.symbols.roctx_range_pop` is a valid no-argument C-ABI symbol.
        unsafe { (self.symbols.roctx_range_pop)() }
    }

    /// Emits an instantaneous marker via this ROCTX handle.
    pub fn mark(&self, msg: &str) {
        let c_msg = sanitize_c_string(msg);
        // SAFETY: `self.symbols.roctx_mark_a` is valid and `c_msg` is NUL-terminated.
        unsafe { (self.symbols.roctx_mark_a)(c_msg.as_ptr()) };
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

static ROCTX_CACHE: OnceLock<Option<LoadedRoctx>> = OnceLock::new();

fn loaded_roctx() -> Option<&'static LoadedRoctx> {
    ROCTX_CACHE.get_or_init(LoadedRoctx::try_load).as_ref()
}

thread_local! {
    static ROCTX_TLS_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static ROCTX_TLS_MARK_COUNT: RefCell<u64> = const { RefCell::new(0) };
}

/// Returns `true` if the native AMD ROCTX library (`libroctx64.so` / `roctx64.dll`) was loaded.
pub fn roctx_is_available() -> bool {
    loaded_roctx().is_some()
}

/// Returns the current thread-local ROCTX range nesting depth.
pub fn roctx_current_depth() -> usize {
    ROCTX_TLS_STACK.try_with(|s| s.borrow().len()).unwrap_or(0)
}

/// Pushes a named ROCTX profiling range onto the calling thread's stack.
///
/// Returns the zero-based depth of the started range (`0` for outermost, `1` for first nested, ...).
/// Works safely via a thread-local fallback stack even when ROCm TX is absent.
pub fn roctx_range_push(msg: &str) -> i32 {
    let fallback_depth = ROCTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            let depth = stack.len();
            stack.push(msg.to_string());
            i32::try_from(depth).unwrap_or(i32::MAX)
        })
        .unwrap_or(0);
    if let Some(roctx) = loaded_roctx() {
        roctx.range_push(msg)
    } else {
        fallback_depth
    }
}

/// Pops the most recent ROCTX profiling range on the calling thread.
///
/// Returns the zero-based depth of the ended range, or `-1` if the range stack is empty.
pub fn roctx_range_pop() -> i32 {
    let fallback_depth = ROCTX_TLS_STACK
        .try_with(|cell| {
            let mut stack = cell.borrow_mut();
            if stack.pop().is_some() {
                i32::try_from(stack.len()).unwrap_or(i32::MAX)
            } else {
                -1
            }
        })
        .unwrap_or(-1);
    if let Some(roctx) = loaded_roctx() {
        roctx.range_pop()
    } else {
        fallback_depth
    }
}

/// Emits an instantaneous ROCTX profiling marker (always safe even without `libroctx64`).
pub fn roctx_mark(msg: &str) {
    let _ = ROCTX_TLS_MARK_COUNT.try_with(|cell| {
        let mut c = cell.borrow_mut();
        *c = c.saturating_add(1);
    });
    if let Some(roctx) = loaded_roctx() {
        roctx.mark(msg);
    }
}

/// RCCL / NCCL status code (`ncclResult_t`); `0` (`RCCL_SUCCESS`) indicates success.
pub type RcclResult = c_int;

/// Opaque RCCL communicator handle (`ncclComm_t`).
pub type RcclComm = *mut c_void;

/// RCCL element data type enum (`ncclDataType_t`).
pub type RcclDataType = c_int;

/// RCCL collective reduction operator enum (`ncclRedOp_t`).
pub type RcclRedOp = c_int;

/// RCCL success status (`ncclSuccess`).
pub const RCCL_SUCCESS: RcclResult = 0;

/// Fixed-size 128-byte RCCL unique communicator rendezvous ID (`ncclUniqueId`).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct RcclUniqueId {
    pub internal: [c_char; 128],
}

impl Default for RcclUniqueId {
    fn default() -> Self {
        Self { internal: [0; 128] }
    }
}

impl fmt::Debug for RcclUniqueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcclUniqueId")
            .field("len", &self.internal.len())
            .finish()
    }
}

pub type FnRcclGetVersion = unsafe extern "C" fn(version: *mut c_int) -> RcclResult;
pub type FnRcclGetUniqueId = unsafe extern "C" fn(unique_id: *mut RcclUniqueId) -> RcclResult;
pub type FnRcclCommInitRank = unsafe extern "C" fn(
    comm: *mut RcclComm,
    nranks: c_int,
    comm_id: RcclUniqueId,
    rank: c_int,
) -> RcclResult;
pub type FnRcclCommDestroy = unsafe extern "C" fn(comm: RcclComm) -> RcclResult;
pub type FnRcclAllReduce = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: RcclDataType,
    op: RcclRedOp,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclBroadcast = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    count: usize,
    datatype: RcclDataType,
    root: c_int,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclAllGather = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    sendcount: usize,
    datatype: RcclDataType,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclReduceScatter = unsafe extern "C" fn(
    sendbuff: *const c_void,
    recvbuff: *mut c_void,
    recvcount: usize,
    datatype: RcclDataType,
    op: RcclRedOp,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclSend = unsafe extern "C" fn(
    sendbuff: *const c_void,
    count: usize,
    datatype: RcclDataType,
    peer: c_int,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclRecv = unsafe extern "C" fn(
    recvbuff: *mut c_void,
    count: usize,
    datatype: RcclDataType,
    peer: c_int,
    comm: RcclComm,
    stream: HipStream,
) -> RcclResult;
pub type FnRcclGroupStart = unsafe extern "C" fn() -> RcclResult;
pub type FnRcclGroupEnd = unsafe extern "C" fn() -> RcclResult;

/// Runtime availability, version, and collective symbol capability summary for AMD RCCL.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RcclCapabilities {
    pub available: bool,
    pub version: Option<i32>,
    pub has_all_reduce: bool,
    pub has_broadcast: bool,
    pub has_all_gather: bool,
    pub has_reduce_scatter: bool,
    pub has_p2p: bool,
    pub has_group: bool,
}

/// Resolved AMD RCCL C-ABI function pointer table.
#[derive(Clone, Copy)]
pub struct RcclSymbols {
    pub nccl_get_version: FnRcclGetVersion,
    pub nccl_get_unique_id: FnRcclGetUniqueId,
    pub nccl_comm_init_rank: FnRcclCommInitRank,
    pub nccl_comm_destroy: FnRcclCommDestroy,
    pub nccl_all_reduce: Option<FnRcclAllReduce>,
    pub nccl_broadcast: Option<FnRcclBroadcast>,
    pub nccl_all_gather: Option<FnRcclAllGather>,
    pub nccl_reduce_scatter: Option<FnRcclReduceScatter>,
    pub nccl_send: Option<FnRcclSend>,
    pub nccl_recv: Option<FnRcclRecv>,
    pub nccl_group_start: Option<FnRcclGroupStart>,
    pub nccl_group_end: Option<FnRcclGroupEnd>,
}

impl RcclSymbols {
    /// Queries the RCCL runtime version integer via `ncclGetVersion` (e.g. `22105` for 2.21.5).
    ///
    /// # Safety
    /// `self.nccl_get_version` must be a valid RCCL `ncclGetVersion` C-ABI function pointer for
    /// the duration of this call.
    pub unsafe fn query_version(&self) -> Option<i32> {
        let mut ver: c_int = 0;
        // SAFETY: Caller guarantees `self.nccl_get_version` is valid and `&mut ver` is aligned.
        let rc = unsafe { (self.nccl_get_version)(&mut ver) };
        (rc == RCCL_SUCCESS && ver > 0).then_some(ver)
    }

    /// Summarizes which RCCL collective and point-to-point entry points are available.
    ///
    /// # Safety
    /// `self.nccl_get_version` must be a valid RCCL `ncclGetVersion` C-ABI function pointer for
    /// the duration of this call.
    pub unsafe fn capabilities(&self) -> RcclCapabilities {
        RcclCapabilities {
            available: true,
            // SAFETY: Forwarded from caller's precondition on `self.nccl_get_version`.
            version: unsafe { self.query_version() },
            has_all_reduce: self.nccl_all_reduce.is_some(),
            has_broadcast: self.nccl_broadcast.is_some(),
            has_all_gather: self.nccl_all_gather.is_some(),
            has_reduce_scatter: self.nccl_reduce_scatter.is_some(),
            has_p2p: self.nccl_send.is_some() && self.nccl_recv.is_some(),
            has_group: self.nccl_group_start.is_some() && self.nccl_group_end.is_some(),
        }
    }
}

impl fmt::Debug for RcclSymbols {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcclSymbols")
            .field("has_all_reduce", &self.nccl_all_reduce.is_some())
            .field("has_broadcast", &self.nccl_broadcast.is_some())
            .field("has_all_gather", &self.nccl_all_gather.is_some())
            .field("has_reduce_scatter", &self.nccl_reduce_scatter.is_some())
            .field("has_send", &self.nccl_send.is_some())
            .field("has_recv", &self.nccl_recv.is_some())
            .field("has_group_start", &self.nccl_group_start.is_some())
            .field("has_group_end", &self.nccl_group_end.is_some())
            .finish()
    }
}

/// Owned AMD RCCL shared library handle paired with resolved RCCL symbols.
pub struct RcclLib {
    symbols: RcclSymbols,
    _lib: Option<Library>,
}

impl fmt::Debug for RcclLib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RcclLib")
            .field("dynamic_lib_loaded", &self._lib.is_some())
            .field("symbols", &self.symbols)
            .finish()
    }
}

/// Returns platform-standard AMD RCCL shared library filenames (`librccl.so` / `rccl.dll`).
pub fn rccl_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "windows")]
    {
        &["rccl.dll", "librccl.dll"]
    }
    #[cfg(target_os = "linux")]
    {
        &["librccl.so.1", "librccl.so"]
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    {
        &["librccl.so.1", "librccl.so"]
    }
}

impl RcclLib {
    /// Attempts to dynamically load AMD RCCL from platform-standard shared library names.
    pub fn try_load() -> Option<Self> {
        Self::try_load_from_candidates(rccl_library_candidates())
    }

    /// Attempts to dynamically load AMD RCCL from `candidates` and resolve symbols.
    pub fn try_load_from_candidates(candidates: &[&str]) -> Option<Self> {
        let mut loaded = None;
        for name in candidates {
            // SAFETY: Loading optional AMD RCCL shared library by standard filename;
            // absence cleanly returns `None`.
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;

        let nccl_get_version =
            load_rocm_introspect_sym!(lib, b"ncclGetVersion\0", FnRcclGetVersion)?;
        let nccl_get_unique_id =
            load_rocm_introspect_sym!(lib, b"ncclGetUniqueId\0", FnRcclGetUniqueId)?;
        let nccl_comm_init_rank =
            load_rocm_introspect_sym!(lib, b"ncclCommInitRank\0", FnRcclCommInitRank)?;
        let nccl_comm_destroy =
            load_rocm_introspect_sym!(lib, b"ncclCommDestroy\0", FnRcclCommDestroy)?;

        let symbols = RcclSymbols {
            nccl_get_version,
            nccl_get_unique_id,
            nccl_comm_init_rank,
            nccl_comm_destroy,
            nccl_all_reduce: load_rocm_introspect_sym!(lib, b"ncclAllReduce\0", FnRcclAllReduce),
            nccl_broadcast: load_rocm_introspect_sym!(lib, b"ncclBroadcast\0", FnRcclBroadcast),
            nccl_all_gather: load_rocm_introspect_sym!(lib, b"ncclAllGather\0", FnRcclAllGather),
            nccl_reduce_scatter: load_rocm_introspect_sym!(
                lib,
                b"ncclReduceScatter\0",
                FnRcclReduceScatter
            ),
            nccl_send: load_rocm_introspect_sym!(lib, b"ncclSend\0", FnRcclSend),
            nccl_recv: load_rocm_introspect_sym!(lib, b"ncclRecv\0", FnRcclRecv),
            nccl_group_start: load_rocm_introspect_sym!(lib, b"ncclGroupStart\0", FnRcclGroupStart),
            nccl_group_end: load_rocm_introspect_sym!(lib, b"ncclGroupEnd\0", FnRcclGroupEnd),
        };

        Some(Self {
            symbols,
            _lib: Some(lib),
        })
    }

    /// Constructs an [`RcclLib`] from an injected symbol table (for unit tests).
    ///
    /// # Safety
    /// Every function pointer in `symbols` must be a valid RCCL C-ABI entry point that remains
    /// valid for the entire lifetime of the returned [`RcclLib`].
    pub unsafe fn from_symbols(symbols: RcclSymbols) -> Self {
        Self {
            symbols,
            _lib: None,
        }
    }

    /// Queries the RCCL runtime version integer for this instance.
    #[inline]
    pub fn version(&self) -> Option<i32> {
        // SAFETY: `self.symbols` is private and can only come from `try_load*` (backed by `_lib`)
        // or `unsafe fn from_symbols`, so `nccl_get_version` is valid for `&self`.
        unsafe { self.symbols.query_version() }
    }

    /// Returns the collective capability summary for this loaded RCCL instance.
    #[inline]
    pub fn capabilities(&self) -> RcclCapabilities {
        // SAFETY: `self.symbols` is private and guaranteed valid for `&self`.
        unsafe { self.symbols.capabilities() }
    }
}

/// Converts a raw RCCL status code (`ncclResult_t`) into `FireResult<()>`.
#[inline]
pub fn rccl_check(status: RcclResult, op: &str) -> FireResult<()> {
    if status == RCCL_SUCCESS {
        Ok(())
    } else {
        Err(FireError::BackendError(format!(
            "RCCL '{op}' failed with ncclResult_t {status}"
        )))
    }
}

static RCCL_CACHE: OnceLock<Option<RcclLib>> = OnceLock::new();

/// Returns the cached process-wide [`RcclLib`] handle, if RCCL was dynamically loaded.
pub fn loaded_rccl() -> Option<&'static RcclLib> {
    RCCL_CACHE.get_or_init(RcclLib::try_load).as_ref()
}

/// Returns `true` if AMD RCCL (`librccl.so` / `rccl.dll`) is dynamically available.
pub fn rccl_is_available() -> bool {
    loaded_rccl().is_some()
}

/// Returns the runtime RCCL version integer (e.g. `22105` for 2.21.5), or `None` if unavailable.
pub fn rccl_version() -> Option<i32> {
    loaded_rccl().and_then(RcclLib::version)
}

/// Probes and returns cached AMD RCCL collective capability flags.
pub fn rccl_capabilities() -> RcclCapabilities {
    loaded_rccl().map(RcclLib::capabilities).unwrap_or_default()
}
