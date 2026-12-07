//! AMD ROCm asynchronous execution runtime: [`RocmStream`], thread-local current stream
//! registry ([`current_rocm_stream`] / [`set_current_rocm_stream`]), [`RocmEvent`] timing and
//! synchronization, [`HipGraph`] stream capture & replay, and driver-pinned host memory
//! allocation helpers ([`try_alloc_rocm_pinned_host_zeroed`] / [`try_alloc_rocm_pinned_host`]).
//!
//! When a live AMD HIP runtime (`amdhip64.dll` / `libamdhip64.so`) with at least one GPU is
//! present, operations delegate directly to dynamically loaded HIP driver symbols. On hosts
//! without AMD ROCm hardware, streams, events, and graphs operate in deterministic
//! software/mock mode (using monotonic `Instant` timestamps for event timing), while pinned
//! host helpers return `None` so callers fall back cleanly to page-aligned CPU memory.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use fire_alloc::{ExternalCpuBuffer, PooledCpuBuffer};
use fire_types::{FireError, FireResult};

use crate::rocm::driver::{
    hip_check, HipEvent, HipGraphExecRaw, HipGraphRaw, HipStream, LoadedHipDriver,
    HIP_EVENT_DEFAULT, HIP_EVENT_DISABLE_TIMING, HIP_HOST_MALLOC_DEFAULT,
    HIP_STREAM_CAPTURE_MODE_GLOBAL, HIP_STREAM_NON_BLOCKING, HIP_SUCCESS,
};

static NEXT_ROCM_STREAM_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ROCM_EVENT_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_HIP_CAPTURE_ID: AtomicU64 = AtomicU64::new(1);

struct ActiveHipCapture {
    ordinal: usize,
    stream_id: u64,
    raw_stream: usize,
}

static ACTIVE_HIP_CAPTURES: OnceLock<Mutex<HashMap<u64, ActiveHipCapture>>> = OnceLock::new();

#[inline]
fn active_hip_captures() -> &'static Mutex<HashMap<u64, ActiveHipCapture>> {
    ACTIVE_HIP_CAPTURES.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns `true` if a [`HipGraph`] stream capture is currently active on `rocm:<ordinal>` for
/// `stream_id` or `raw_stream`, signalling kernel launchers to skip `hipStreamSynchronize`.
pub(crate) fn is_rocm_capture_active(
    ordinal: usize,
    stream_id: u64,
    raw_stream: HipStream,
) -> bool {
    let Some(map) = ACTIVE_HIP_CAPTURES.get() else {
        return false;
    };
    let raw_addr = raw_stream as usize;
    let guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard.values().any(|cap| {
        cap.ordinal == ordinal
            && (cap.stream_id == stream_id || (raw_addr != 0 && cap.raw_stream == raw_addr))
    })
}

static LIVE_HIP_DRIVER: OnceLock<Option<Arc<LoadedHipDriver>>> = OnceLock::new();

#[inline]
fn live_hip_driver() -> Option<&'static Arc<LoadedHipDriver>> {
    LIVE_HIP_DRIVER
        .get_or_init(|| {
            if !crate::rocm::rocm_is_available() {
                return None;
            }
            let driver = LoadedHipDriver::load().ok()?;
            // SAFETY: `hip_init` is a valid non-null entry point resolved from the HIP runtime.
            let init_res = unsafe { (driver.symbols.hip_init)(0) };
            if init_res != HIP_SUCCESS {
                return None;
            }
            Some(Arc::new(driver))
        })
        .as_ref()
}

#[inline]
fn validate_ordinal(ordinal: usize) -> FireResult<()> {
    c_int::try_from(ordinal).map(|_| ()).map_err(|_| {
        FireError::InvalidArgument(format!("ROCm device ordinal {ordinal} overflows c_int"))
    })
}

// ============================================================================
// RocmStream & Thread-Local Current Stream Registry
// ============================================================================

struct RocmStreamInner {
    ordinal: usize,
    stream_id: u64,
    priority: i32,
    is_default: bool,
    raw: HipStream,
    driver: Option<Arc<LoadedHipDriver>>,
}

// SAFETY: `HipStream` (`hipStream_t`) is an opaque thread-safe AMD HIP stream handle whose
// lifetime is reference-counted by `Arc<RocmStreamInner>` and destroyed once on final drop.
unsafe impl Send for RocmStreamInner {}
// SAFETY: All metadata fields are immutable and AMD HIP stream operations are thread-safe after
// binding the owning device via `hipSetDevice`.
unsafe impl Sync for RocmStreamInner {}

impl Drop for RocmStreamInner {
    fn drop(&mut self) {
        if self.is_default || self.raw.is_null() {
            return;
        }
        if let Some(driver) = &self.driver {
            let _ = driver.set_device(self.ordinal);
            // SAFETY: `self.raw` is a non-null, non-default `hipStream_t` exclusively owned by
            // `RocmStreamInner` and destroyed once here on final `Arc` drop.
            unsafe {
                let _ = driver.stream_destroy(self.raw);
            }
        }
        self.raw = ptr::null_mut();
    }
}

/// Reference-counted AMD ROCm HIP execution stream handle (`Clone + Send + Sync`).
///
/// Dropping the last clone of a non-default stream automatically destroys its underlying
/// `hipStream_t` via `hipStreamDestroy`. Default streams (`stream_id == 0`) represent the HIP
/// default stream (`NULL`) and are never destroyed.
#[derive(Clone)]
pub struct RocmStream {
    inner: Arc<RocmStreamInner>,
}

impl RocmStream {
    /// Creates a new non-default ROCm stream on `rocm:<ordinal>` with the requested `priority`.
    ///
    /// On hosts with a live ROCm runtime, creates a non-blocking HIP stream via
    /// `hipStreamCreateWithPriority` / `hipStreamCreateWithFlags` / `hipStreamCreate`.
    /// On hosts without ROCm hardware, returns a software-mode stream handle.
    pub fn new(ordinal: usize, priority: i32) -> FireResult<Self> {
        Self::new_with_driver_opt(ordinal, priority, live_hip_driver().cloned())
    }

    /// Creates a [`RocmStream`] bound to an explicit [`LoadedHipDriver`] (used in unit tests).
    #[allow(dead_code)]
    pub(crate) fn new_with_driver(
        ordinal: usize,
        priority: i32,
        driver: Arc<LoadedHipDriver>,
    ) -> FireResult<Self> {
        Self::new_with_driver_opt(ordinal, priority, Some(driver))
    }

    fn new_with_driver_opt(
        ordinal: usize,
        priority: i32,
        driver: Option<Arc<LoadedHipDriver>>,
    ) -> FireResult<Self> {
        validate_ordinal(ordinal)?;
        let raw = if let Some(ref drv) = driver {
            drv.set_device(ordinal)?;
            if priority != 0 && drv.async_symbols.hip_stream_create_with_priority.is_some() {
                drv.stream_create_with_priority(HIP_STREAM_NON_BLOCKING, priority)?
            } else if drv.async_symbols.hip_stream_create_with_flags.is_some() {
                drv.stream_create_with_flags(HIP_STREAM_NON_BLOCKING)?
            } else if drv.async_symbols.hip_stream_create_with_priority.is_some() {
                drv.stream_create_with_priority(HIP_STREAM_NON_BLOCKING, priority)?
            } else {
                let mut stream: HipStream = ptr::null_mut();
                // SAFETY: Device is bound via `hipSetDevice` and `&mut stream` is a valid slot.
                let res = unsafe { (drv.symbols.hip_stream_create)(&mut stream) };
                hip_check(res, "hipStreamCreate")?;
                if stream.is_null() {
                    return Err(FireError::BackendError(
                        "hipStreamCreate returned null hipStream_t".into(),
                    ));
                }
                stream
            }
        } else {
            ptr::null_mut()
        };

        let stream_id = NEXT_ROCM_STREAM_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(RocmStreamInner {
                ordinal,
                stream_id,
                priority,
                is_default: false,
                raw,
                driver,
            }),
        })
    }

    /// Returns a handle to the default HIP stream (`stream_id == 0`, `raw_handle == null`) for
    /// `rocm:<ordinal>`.
    pub fn default_for(ordinal: usize) -> Self {
        Self {
            inner: Arc::new(RocmStreamInner {
                ordinal,
                stream_id: 0,
                priority: 0,
                is_default: true,
                raw: ptr::null_mut(),
                driver: None,
            }),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn default_for_with_driver(ordinal: usize, driver: Arc<LoadedHipDriver>) -> Self {
        Self {
            inner: Arc::new(RocmStreamInner {
                ordinal,
                stream_id: 0,
                priority: 0,
                is_default: true,
                raw: ptr::null_mut(),
                driver: Some(driver),
            }),
        }
    }

    /// Returns the zero-based ROCm device ordinal (`rocm:<ordinal>`).
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    /// Returns the stream identifier (`0` for the default stream, unique positive IDs otherwise).
    #[inline]
    pub fn stream_id(&self) -> u64 {
        self.inner.stream_id
    }

    /// Returns the requested HIP stream priority (`0` for default priority).
    #[inline]
    pub fn priority(&self) -> i32 {
        self.inner.priority
    }

    /// Returns `true` if this handle represents the default stream on its device.
    #[inline]
    pub fn is_default(&self) -> bool {
        self.inner.is_default
    }

    /// Returns the underlying `hipStream_t` handle (`null` for the default stream or software mode).
    #[inline]
    pub fn raw_handle(&self) -> HipStream {
        self.inner.raw
    }

    /// Blocks the calling host thread until all queued work on this stream completes
    /// (`hipStreamSynchronize`).
    pub fn synchronize(&self) -> FireResult<()> {
        if let Some(driver) = &self.inner.driver {
            driver.set_device(self.inner.ordinal)?;
            // SAFETY: Device is bound and `self.inner.raw` is a live `hipStream_t` or null default.
            return unsafe { driver.stream_synchronize(self.inner.raw) };
        }
        if self.inner.is_default {
            if let Some(driver) = live_hip_driver() {
                driver.set_device(self.inner.ordinal)?;
                // SAFETY: Device is bound and null denotes the HIP default stream.
                return unsafe { driver.stream_synchronize(ptr::null_mut()) };
            }
        }
        Ok(())
    }

    /// Returns `true` if all queued work on this stream has completed (`hipStreamQuery`).
    pub fn query(&self) -> FireResult<bool> {
        if let Some(driver) = &self.inner.driver {
            driver.set_device(self.inner.ordinal)?;
            // SAFETY: Device is bound and `self.inner.raw` is a live `hipStream_t` or null default.
            return unsafe { driver.stream_query(self.inner.raw) };
        }
        if self.inner.is_default {
            if let Some(driver) = live_hip_driver() {
                driver.set_device(self.inner.ordinal)?;
                // SAFETY: Device is bound and null denotes the HIP default stream.
                return unsafe { driver.stream_query(ptr::null_mut()) };
            }
        }
        Ok(true)
    }

    /// Enqueues a stream wait on `event` (`hipStreamWaitEvent`) so subsequent work on `self`
    /// executes only after `event` completes.
    pub fn wait_event(&self, event: &RocmEvent) -> FireResult<()> {
        if event.inner.raw.is_null() {
            return Ok(());
        }
        if let Some(driver) = self.inner.driver.as_ref().or(event.inner.driver.as_ref()) {
            driver.set_device(self.inner.ordinal)?;
            // SAFETY: Device is bound, `self.inner.raw` is valid or null, and `event.inner.raw`
            // is a live non-null `hipEvent_t` kept alive by `event`.
            unsafe {
                driver.stream_wait_event(self.inner.raw, event.inner.raw, 0)?;
            }
        }
        Ok(())
    }

    /// Makes future work on `self` wait for all currently queued work on `other` by recording an
    /// event on `other` and waiting for it on `self`.
    pub fn wait_stream(&self, other: &Self) -> FireResult<()> {
        if self.ordinal() == other.ordinal() && self.stream_id() == other.stream_id() {
            return Ok(());
        }
        let event = other.record_event(None)?;
        self.wait_event(&event)
    }

    /// Records `event` (or allocates and records a fresh non-timing [`RocmEvent`] when `None`)
    /// on this stream and returns the recorded event handle.
    pub fn record_event(&self, event: Option<&RocmEvent>) -> FireResult<RocmEvent> {
        let target = match event {
            Some(existing) => existing.clone(),
            None => {
                let drv = self.inner.driver.clone().or_else(|| {
                    self.inner
                        .is_default
                        .then(|| live_hip_driver().cloned())
                        .flatten()
                });
                RocmEvent::new_with_driver_opt(self.inner.ordinal, false, drv)?
            }
        };
        target.record(Some(self))?;
        Ok(target)
    }
}

impl PartialEq for RocmStream {
    fn eq(&self, other: &Self) -> bool {
        self.inner.ordinal == other.inner.ordinal
            && self.inner.stream_id == other.inner.stream_id
            && self.inner.is_default == other.inner.is_default
    }
}

impl Eq for RocmStream {}

impl fmt::Debug for RocmStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmStream")
            .field("ordinal", &self.inner.ordinal)
            .field("stream_id", &self.inner.stream_id)
            .field("priority", &self.inner.priority)
            .field("is_default", &self.inner.is_default)
            .field("raw", &format_args!("0x{:x}", self.inner.raw as usize))
            .finish()
    }
}

thread_local! {
    static CURRENT_ROCM_STREAMS: RefCell<HashMap<usize, RocmStream>> = RefCell::new(HashMap::new());
}

/// Returns the calling thread's current [`RocmStream`] for `rocm:<ordinal>` (defaulting to
/// [`RocmStream::default_for`]).
pub fn current_rocm_stream(ordinal: usize) -> RocmStream {
    CURRENT_ROCM_STREAMS
        .try_with(|cell| cell.borrow().get(&ordinal).cloned())
        .ok()
        .flatten()
        .unwrap_or_else(|| RocmStream::default_for(ordinal))
}

/// Sets the calling thread's current [`RocmStream`] for `stream.ordinal()` and returns the
/// previously active stream on that device.
pub fn set_current_rocm_stream(stream: RocmStream) -> RocmStream {
    let ordinal = stream.ordinal();
    CURRENT_ROCM_STREAMS
        .try_with(|cell| cell.borrow_mut().insert(ordinal, stream))
        .ok()
        .flatten()
        .unwrap_or_else(|| RocmStream::default_for(ordinal))
}

// ============================================================================
// RocmEvent
// ============================================================================

struct RocmEventState {
    recorded: bool,
    recorded_at: Option<Instant>,
}

struct RocmEventInner {
    ordinal: usize,
    event_id: u64,
    enable_timing: bool,
    raw: HipEvent,
    driver: Option<Arc<LoadedHipDriver>>,
    state: Mutex<RocmEventState>,
}

// SAFETY: `HipEvent` (`hipEvent_t`) is an opaque thread-safe AMD HIP event handle owned by
// `Arc<RocmEventInner>` and destroyed once on final drop; mutable recording state is behind `Mutex`.
unsafe impl Send for RocmEventInner {}
// SAFETY: Interior state mutation is serialized by `Mutex<RocmEventState>`, and HIP event calls
// bind the owning device via `hipSetDevice`.
unsafe impl Sync for RocmEventInner {}

impl Drop for RocmEventInner {
    fn drop(&mut self) {
        if self.raw.is_null() {
            return;
        }
        if let Some(driver) = &self.driver {
            let _ = driver.set_device(self.ordinal);
            // SAFETY: `self.raw` is a non-null `hipEvent_t` exclusively owned by `RocmEventInner`
            // and destroyed once here on final `Arc` drop.
            unsafe {
                let _ = driver.event_destroy(self.raw);
            }
        }
        self.raw = ptr::null_mut();
    }
}

/// Reference-counted AMD ROCm HIP synchronization & timing event (`Clone + Send + Sync`).
///
/// Uses `hipEventElapsedTime` when backed by a live AMD HIP driver and falls back to monotonic
/// host `Instant` deltas in mock/software mode.
#[derive(Clone)]
pub struct RocmEvent {
    inner: Arc<RocmEventInner>,
}

impl RocmEvent {
    /// Creates a new ROCm event on `rocm:<ordinal>` with optional timing support.
    pub fn new(ordinal: usize, enable_timing: bool) -> FireResult<Self> {
        Self::new_with_driver_opt(ordinal, enable_timing, live_hip_driver().cloned())
    }

    /// Creates a [`RocmEvent`] bound to an explicit [`LoadedHipDriver`] (used in unit tests).
    #[allow(dead_code)]
    pub(crate) fn new_with_driver(
        ordinal: usize,
        enable_timing: bool,
        driver: Arc<LoadedHipDriver>,
    ) -> FireResult<Self> {
        Self::new_with_driver_opt(ordinal, enable_timing, Some(driver))
    }

    fn new_with_driver_opt(
        ordinal: usize,
        enable_timing: bool,
        driver: Option<Arc<LoadedHipDriver>>,
    ) -> FireResult<Self> {
        validate_ordinal(ordinal)?;
        let (raw, active_driver) = if let Some(drv) = driver {
            if drv.async_symbols.hip_event_create_with_flags.is_some() {
                drv.set_device(ordinal)?;
                let flags = if enable_timing {
                    HIP_EVENT_DEFAULT
                } else {
                    HIP_EVENT_DISABLE_TIMING
                };
                let handle = drv.event_create_with_flags(flags)?;
                (handle, Some(drv))
            } else {
                (ptr::null_mut(), None)
            }
        } else {
            (ptr::null_mut(), None)
        };

        let event_id = NEXT_ROCM_EVENT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(RocmEventInner {
                ordinal,
                event_id,
                enable_timing,
                raw,
                driver: active_driver,
                state: Mutex::new(RocmEventState {
                    recorded: false,
                    recorded_at: None,
                }),
            }),
        })
    }

    /// Returns the zero-based ROCm device ordinal (`rocm:<ordinal>`).
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    /// Returns `true` if timing was enabled when creating this event.
    #[inline]
    pub fn enable_timing(&self) -> bool {
        self.inner.enable_timing
    }

    /// Returns the unique event identifier assigned at creation.
    #[inline]
    pub fn event_id(&self) -> u64 {
        self.inner.event_id
    }

    /// Returns the underlying `hipEvent_t` handle (`null` in software/mock mode).
    #[inline]
    pub fn raw_handle(&self) -> HipEvent {
        self.inner.raw
    }

    /// Records this event on `stream` (or on [`current_rocm_stream`] for `self.ordinal()` when
    /// `None`).
    pub fn record(&self, stream: Option<&RocmStream>) -> FireResult<()> {
        let target = match stream {
            Some(s) => {
                if s.ordinal() != self.inner.ordinal {
                    return Err(FireError::DeviceMismatch(format!(
                        "RocmEvent::record device mismatch: event on rocm:{} vs stream on rocm:{}",
                        self.inner.ordinal,
                        s.ordinal()
                    )));
                }
                s.clone()
            }
            None => current_rocm_stream(self.inner.ordinal),
        };

        if let Some(driver) = &self.inner.driver {
            if !self.inner.raw.is_null() {
                driver.set_device(self.inner.ordinal)?;
                // SAFETY: Device is bound, `self.inner.raw` is a live `hipEvent_t`, and
                // `target.raw_handle()` is a valid or null `hipStream_t` on the same ordinal.
                unsafe {
                    driver.event_record(self.inner.raw, target.raw_handle())?;
                }
            }
        }

        let mut guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.recorded = true;
        guard.recorded_at = Some(Instant::now());
        Ok(())
    }

    /// Makes future work submitted to `stream` (or [`current_rocm_stream`] when `None`) wait for
    /// this event (`hipStreamWaitEvent`).
    pub fn wait(&self, stream: Option<&RocmStream>) -> FireResult<()> {
        let target = match stream {
            Some(s) => s.clone(),
            None => current_rocm_stream(self.inner.ordinal),
        };
        target.wait_event(self)
    }

    /// Blocks the calling host thread until this event completes (`hipEventSynchronize`).
    pub fn synchronize(&self) -> FireResult<()> {
        if let Some(driver) = &self.inner.driver {
            if !self.inner.raw.is_null() {
                driver.set_device(self.inner.ordinal)?;
                // SAFETY: Device is bound and `self.inner.raw` is a live non-null `hipEvent_t`.
                unsafe {
                    driver.event_synchronize(self.inner.raw)?;
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if all work preceding this event has completed (`hipEventQuery`).
    ///
    /// Unrecorded events report `Ok(true)` immediately, matching PyTorch semantics.
    pub fn query(&self) -> FireResult<bool> {
        let recorded = self
            .inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .recorded;
        if !recorded {
            return Ok(true);
        }
        if let Some(driver) = &self.inner.driver {
            if !self.inner.raw.is_null() {
                driver.set_device(self.inner.ordinal)?;
                // SAFETY: Device is bound and `self.inner.raw` is a live non-null `hipEvent_t`.
                return unsafe { driver.event_query(self.inner.raw) };
            }
        }
        Ok(true)
    }

    /// Returns elapsed time in milliseconds between `self` (start) and `end`.
    ///
    /// Rejects timing-disabled events, unrecorded events, and cross-device pairs.
    pub fn elapsed_time(&self, end: &Self) -> FireResult<f64> {
        if !self.inner.enable_timing || !end.inner.enable_timing {
            return Err(FireError::InvalidArgument(
                "RocmEvent::elapsed_time requires both start and end events to have enable_timing=true"
                    .into(),
            ));
        }
        if self.inner.ordinal != end.inner.ordinal {
            return Err(FireError::DeviceMismatch(format!(
                "RocmEvent::elapsed_time device mismatch: start on rocm:{} vs end on rocm:{}",
                self.inner.ordinal, end.inner.ordinal
            )));
        }

        // Lock separately so `ev.elapsed_time(&ev)` never self-deadlocks.
        let (start_recorded, start_at) = {
            let guard = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            (guard.recorded, guard.recorded_at)
        };
        let (end_recorded, end_at) = {
            let guard = end.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            (guard.recorded, guard.recorded_at)
        };

        if !start_recorded || !end_recorded {
            return Err(FireError::InvalidArgument(
                "RocmEvent::elapsed_time requires both start and end events to be recorded first"
                    .into(),
            ));
        }

        if let Some(driver) = &self.inner.driver {
            if !self.inner.raw.is_null()
                && !end.inner.raw.is_null()
                && driver.async_symbols.hip_event_elapsed_time.is_some()
            {
                driver.set_device(self.inner.ordinal)?;
                // SAFETY: Device is bound and both `self.inner.raw` and `end.inner.raw` are
                // live, recorded, timing-enabled `hipEvent_t` handles on the same ordinal.
                let ms = unsafe { driver.event_elapsed_time(self.inner.raw, end.inner.raw)? };
                return Ok(f64::from(ms));
            }
        }

        match (start_at, end_at) {
            (Some(s), Some(e)) => {
                if e >= s {
                    Ok(e.duration_since(s).as_secs_f64() * 1000.0)
                } else {
                    Ok(-(s.duration_since(e).as_secs_f64() * 1000.0))
                }
            }
            _ => Err(FireError::InvalidArgument(
                "RocmEvent::elapsed_time missing recorded timestamp".into(),
            )),
        }
    }
}

impl PartialEq for RocmEvent {
    fn eq(&self, other: &Self) -> bool {
        self.inner.ordinal == other.inner.ordinal && self.inner.event_id == other.inner.event_id
    }
}

impl Eq for RocmEvent {}

impl fmt::Debug for RocmEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RocmEvent")
            .field("ordinal", &self.inner.ordinal)
            .field("event_id", &self.inner.event_id)
            .field("enable_timing", &self.inner.enable_timing)
            .field("raw", &format_args!("0x{:x}", self.inner.raw as usize))
            .finish()
    }
}

// ============================================================================
// HipGraph
// ============================================================================

struct HipGraphState {
    capturing: bool,
    captured: bool,
    replay_count: u64,
    capture_stream: Option<RocmStream>,
    active_capture_id: Option<u64>,
    prev_tls_stream: Option<(std::thread::ThreadId, RocmStream)>,
    raw_graph: HipGraphRaw,
    raw_exec: HipGraphExecRaw,
}

/// AMD ROCm HIP Graph capture & replay handle (`Send + Sync`).
///
/// Dropping [`HipGraph`] automatically frees any instantiated `hipGraphExec_t` and captured
/// `hipGraph_t` handles via `hipGraphExecDestroy` and `hipGraphDestroy`.
pub struct HipGraph {
    ordinal: usize,
    driver: Option<Arc<LoadedHipDriver>>,
    state: Mutex<HipGraphState>,
}

// SAFETY: Raw `hipGraph_t` and `hipGraphExec_t` handles are exclusively owned inside
// `Mutex<HipGraphState>` and destroyed once in `reset()` / `Drop`.
unsafe impl Send for HipGraph {}
// SAFETY: All interior mutations and handle accesses are serialized by `Mutex<HipGraphState>`.
unsafe impl Sync for HipGraph {}

impl HipGraph {
    /// Creates an empty [`HipGraph`] targeting `rocm:<ordinal>`.
    pub fn new(ordinal: usize) -> Self {
        Self::new_with_driver_opt(ordinal, live_hip_driver().cloned())
    }

    /// Creates a [`HipGraph`] bound to an explicit [`LoadedHipDriver`] (used in unit tests).
    #[allow(dead_code)]
    pub(crate) fn new_with_driver(ordinal: usize, driver: Arc<LoadedHipDriver>) -> Self {
        Self::new_with_driver_opt(ordinal, Some(driver))
    }

    fn new_with_driver_opt(ordinal: usize, driver: Option<Arc<LoadedHipDriver>>) -> Self {
        Self {
            ordinal,
            driver,
            state: Mutex::new(HipGraphState {
                capturing: false,
                captured: false,
                replay_count: 0,
                capture_stream: None,
                active_capture_id: None,
                prev_tls_stream: None,
                raw_graph: ptr::null_mut(),
                raw_exec: ptr::null_mut(),
            }),
        }
    }

    /// Returns the zero-based ROCm device ordinal (`rocm:<ordinal>`).
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }

    /// Returns `true` if stream capture is currently active on this graph.
    pub fn is_capturing(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .capturing
    }

    /// Returns `true` if a graph has been captured and instantiated cleanly.
    pub fn is_captured(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .captured
    }

    /// Returns the number of times [`HipGraph::replay`] has succeeded since the last capture/reset.
    pub fn replay_count(&self) -> u64 {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .replay_count
    }

    /// Begins HIP stream capture on `stream` (or on a dedicated/current stream when `None`).
    ///
    /// When `stream` is `None`, installs the active capture stream as the calling thread's
    /// [`current_rocm_stream`] and automatically restores the previous thread-local stream on
    /// [`HipGraph::capture_end`], [`HipGraph::reset`], or [`Drop`].
    pub fn capture_begin(&self, stream: Option<&RocmStream>) -> FireResult<()> {
        validate_ordinal(self.ordinal)?;
        let install_tls = stream.is_none();
        let target_stream = match stream {
            Some(s) => {
                if s.ordinal() != self.ordinal {
                    return Err(FireError::DeviceMismatch(format!(
                        "HipGraph::capture_begin device mismatch: graph on rocm:{} vs stream on rocm:{}",
                        self.ordinal,
                        s.ordinal()
                    )));
                }
                if self.driver.is_some() && (s.is_default() || s.raw_handle().is_null()) {
                    return Err(FireError::InvalidArgument(
                        "HIP Graph capture cannot run on default stream 0; provide a non-default RocmStream"
                            .into(),
                    ));
                }
                s.clone()
            }
            None => {
                let cur = current_rocm_stream(self.ordinal);
                if self.driver.is_some() && (cur.is_default() || cur.raw_handle().is_null()) {
                    // AMD HIP does not permit stream capture on the legacy NULL default stream.
                    RocmStream::new_with_driver_opt(self.ordinal, 0, self.driver.clone())?
                } else {
                    cur
                }
            }
        };

        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.capturing {
            return Err(FireError::InvalidArgument(
                "HipGraph::capture_begin called while graph is already capturing".into(),
            ));
        }

        // Release any prior captured graph before starting a fresh capture.
        self.destroy_handles_locked(&mut state);
        state.captured = false;
        state.replay_count = 0;

        if let Some(driver) = &self.driver {
            if driver.async_symbols.hip_stream_begin_capture.is_some() {
                driver.set_device(self.ordinal)?;
                // SAFETY: Device is bound and `target_stream.raw_handle()` is a live non-default
                // `hipStream_t` on `self.ordinal`.
                unsafe {
                    driver.stream_begin_capture(
                        target_stream.raw_handle(),
                        HIP_STREAM_CAPTURE_MODE_GLOBAL,
                    )?;
                }
            }
        }

        let capture_id = NEXT_HIP_CAPTURE_ID.fetch_add(1, Ordering::Relaxed);
        active_hip_captures()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(
                capture_id,
                ActiveHipCapture {
                    ordinal: self.ordinal,
                    stream_id: target_stream.stream_id(),
                    raw_stream: target_stream.raw_handle() as usize,
                },
            );
        state.active_capture_id = Some(capture_id);
        if install_tls {
            let prev = set_current_rocm_stream(target_stream.clone());
            state.prev_tls_stream = Some((std::thread::current().id(), prev));
        }
        state.capturing = true;
        state.capture_stream = Some(target_stream);
        Ok(())
    }

    fn release_capture_tracking_locked(state: &mut HipGraphState) {
        if let Some(capture_id) = state.active_capture_id.take() {
            if let Some(map) = ACTIVE_HIP_CAPTURES.get() {
                map.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .remove(&capture_id);
            }
        }
        if let Some((tid, prev_stream)) = state.prev_tls_stream.take() {
            if tid == std::thread::current().id() {
                let _ = set_current_rocm_stream(prev_stream);
            }
        }
    }

    /// Ends active HIP stream capture and instantiates the executable graph (`hipGraphInstantiate`).
    pub fn capture_end(&self) -> FireResult<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !state.capturing {
            return Err(FireError::InvalidArgument(
                "HipGraph::capture_end called without an active capture_begin".into(),
            ));
        }
        state.capturing = false;
        Self::release_capture_tracking_locked(&mut state);

        if let Some(driver) = &self.driver {
            if driver.async_symbols.hip_stream_end_capture.is_some() {
                let raw_stream = state
                    .capture_stream
                    .as_ref()
                    .map_or(ptr::null_mut(), RocmStream::raw_handle);
                driver.set_device(self.ordinal)?;
                // SAFETY: Device is bound and `raw_stream` is the stream started in `capture_begin`.
                let raw_graph = unsafe { driver.stream_end_capture(raw_stream)? };
                // SAFETY: `raw_graph` was just returned non-null by `hipStreamEndCapture`.
                match unsafe { driver.graph_instantiate(raw_graph) } {
                    Ok(raw_exec) => {
                        state.raw_graph = raw_graph;
                        state.raw_exec = raw_exec;
                    }
                    Err(err) => {
                        // SAFETY: Destroy newly captured graph on instantiation failure.
                        unsafe {
                            let _ = driver.graph_destroy(raw_graph);
                        }
                        return Err(err);
                    }
                }
            }
        }

        state.captured = true;
        Ok(())
    }

    /// Replays the captured HIP graph on its capture stream (`hipGraphLaunch`).
    pub fn replay(&self) -> FireResult<()> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.capturing {
            return Err(FireError::InvalidArgument(
                "HipGraph::replay cannot be called while graph capture is in progress".into(),
            ));
        }
        if !state.captured {
            return Err(FireError::InvalidArgument(
                "HipGraph::replay called before graph was captured".into(),
            ));
        }

        if let Some(driver) = &self.driver {
            if !state.raw_exec.is_null() {
                let raw_stream = state
                    .capture_stream
                    .as_ref()
                    .map_or(ptr::null_mut(), RocmStream::raw_handle);
                driver.set_device(self.ordinal)?;
                // SAFETY: Device is bound, `state.raw_exec` is an instantiated `hipGraphExec_t`
                // owned by `self`, and `raw_stream` is valid or null.
                unsafe {
                    driver.graph_launch(state.raw_exec, raw_stream)?;
                }
            }
        }

        state.replay_count = state.replay_count.saturating_add(1);
        Ok(())
    }

    /// Resets this graph, aborting any active capture and destroying `hipGraphExec_t` and
    /// `hipGraph_t` handles cleanly.
    pub fn reset(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Self::release_capture_tracking_locked(&mut state);
        if state.capturing {
            if let Some(driver) = &self.driver {
                if driver.async_symbols.hip_stream_end_capture.is_some() {
                    let raw_stream = state
                        .capture_stream
                        .as_ref()
                        .map_or(ptr::null_mut(), RocmStream::raw_handle);
                    let _ = driver.set_device(self.ordinal);
                    // SAFETY: Aborting active capture on `raw_stream` started by `self`.
                    if let Ok(aborted_graph) = unsafe { driver.stream_end_capture(raw_stream) } {
                        // SAFETY: Destroy the aborted `hipGraph_t` returned above.
                        unsafe {
                            let _ = driver.graph_destroy(aborted_graph);
                        }
                    }
                }
            }
            state.capturing = false;
        }
        self.destroy_handles_locked(&mut state);
        state.captured = false;
        state.replay_count = 0;
        state.capture_stream = None;
    }

    fn destroy_handles_locked(&self, state: &mut HipGraphState) {
        let exec = std::mem::replace(&mut state.raw_exec, ptr::null_mut());
        let graph = std::mem::replace(&mut state.raw_graph, ptr::null_mut());
        if exec.is_null() && graph.is_null() {
            return;
        }
        if let Some(driver) = &self.driver {
            let _ = driver.set_device(self.ordinal);
            if !exec.is_null() {
                // SAFETY: `exec` is exclusively owned by `self` and destroyed once here.
                unsafe {
                    let _ = driver.graph_exec_destroy(exec);
                }
            }
            if !graph.is_null() {
                // SAFETY: `graph` is exclusively owned by `self` and destroyed once here.
                unsafe {
                    let _ = driver.graph_destroy(graph);
                }
            }
        }
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        self.reset();
    }
}

impl fmt::Debug for HipGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        f.debug_struct("HipGraph")
            .field("ordinal", &self.ordinal)
            .field("is_capturing", &state.capturing)
            .field("is_captured", &state.captured)
            .field("replay_count", &state.replay_count)
            .finish()
    }
}

// ============================================================================
// Driver-Pinned Host Memory Helpers (`hipHostMalloc` / `hipHostFree`)
// ============================================================================

struct RocmPinnedDeleterCtx {
    driver: Arc<LoadedHipDriver>,
    raw_ptr: *mut c_void,
}

unsafe extern "C" fn rocm_pinned_host_deleter(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` was allocated via `Box::into_raw(Box::new(RocmPinnedDeleterCtx { .. }))` and
    // `ExternalCpuBuffer::drop` invokes this deleter at most once.
    let boxed = unsafe { Box::from_raw(ctx.cast::<RocmPinnedDeleterCtx>()) };
    if !boxed.raw_ptr.is_null() {
        // SAFETY: `boxed.raw_ptr` was allocated by `hipHostMalloc` and is freed once here.
        unsafe {
            let _ = boxed.driver.host_free(boxed.raw_ptr);
        }
    }
    // `boxed.driver` drops after `hipHostFree` returns, keeping the HIP library loaded during free.
}

fn alloc_pinned_host_with_driver(
    driver: &Arc<LoadedHipDriver>,
    byte_len: usize,
    init_bytes: Option<&[u8]>,
) -> Option<PooledCpuBuffer> {
    if byte_len == 0 {
        return None;
    }
    if driver.async_symbols.hip_host_malloc.is_none()
        || driver.async_symbols.hip_host_free.is_none()
    {
        return None;
    }

    let raw_ptr = driver.host_malloc(byte_len, HIP_HOST_MALLOC_DEFAULT).ok()?;
    if raw_ptr.is_null() {
        return None;
    }

    match init_bytes {
        Some(src) => {
            if src.len() != byte_len {
                // SAFETY: `raw_ptr` was allocated by `hipHostMalloc` above and is not yet shared.
                unsafe {
                    let _ = driver.host_free(raw_ptr);
                }
                return None;
            }
            // SAFETY: `raw_ptr` is non-null with `byte_len` writable bytes and does not overlap `src`.
            unsafe {
                ptr::copy_nonoverlapping(src.as_ptr(), raw_ptr.cast::<u8>(), byte_len);
            }
        }
        None => {
            // SAFETY: `raw_ptr` is non-null with `byte_len` writable bytes freshly allocated by `hipHostMalloc`.
            unsafe {
                ptr::write_bytes(raw_ptr.cast::<u8>(), 0, byte_len);
            }
        }
    }

    let ctx_ptr = Box::into_raw(Box::new(RocmPinnedDeleterCtx {
        driver: Arc::clone(driver),
        raw_ptr,
    }));

    // SAFETY: `raw_ptr` is valid for `byte_len` initialized bytes until `rocm_pinned_host_deleter`
    // invokes `hipHostFree(raw_ptr)` and reclaims `ctx_ptr`.
    let ext = unsafe {
        ExternalCpuBuffer::new_pinned(
            raw_ptr.cast::<u8>(),
            byte_len,
            ctx_ptr.cast::<c_void>(),
            Some(rocm_pinned_host_deleter),
        )
    };
    match ext {
        Ok(buf) => Some(PooledCpuBuffer::from_external(buf)),
        Err(_) => {
            // SAFETY: `ExternalCpuBuffer::new_pinned` failed before taking ownership of `ctx_ptr`.
            let _ = unsafe { Box::from_raw(ctx_ptr) };
            // SAFETY: `raw_ptr` was allocated by `hipHostMalloc` above and `ExternalCpuBuffer`
            // rejected ownership, so we free it once here.
            unsafe {
                let _ = driver.host_free(raw_ptr);
            }
            None
        }
    }
}

/// Allocates `byte_len` zero-initialized bytes of ROCm driver-pinned (page-locked) host memory
/// via `hipHostMalloc`, wrapped in [`PooledCpuBuffer`] with a `hipHostFree` deleter.
///
/// Returns `None` when `byte_len == 0` or no live ROCm driver with `hipHostMalloc` / `hipHostFree`
/// is loaded.
pub fn try_alloc_rocm_pinned_host_zeroed(byte_len: usize) -> Option<PooledCpuBuffer> {
    if byte_len == 0 {
        return None;
    }
    let driver = live_hip_driver()?;
    alloc_pinned_host_with_driver(driver, byte_len, None)
}

/// Allocates ROCm driver-pinned (page-locked) host memory via `hipHostMalloc` initialized with a
/// copy of `bytes`, wrapped in [`PooledCpuBuffer`] with a `hipHostFree` deleter.
///
/// Returns `None` when `bytes.is_empty()` or no live ROCm driver with `hipHostMalloc` /
/// `hipHostFree` is loaded.
pub fn try_alloc_rocm_pinned_host(bytes: &[u8]) -> Option<PooledCpuBuffer> {
    if bytes.is_empty() {
        return None;
    }
    let driver = live_hip_driver()?;
    alloc_pinned_host_with_driver(driver, bytes.len(), Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::driver::HipError;
    use crate::rocm::pool::mock_vram::{self, is_live_host_pinned_ptr};
    use std::ffi::c_uint;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    #[test]
    fn software_mode_stream_registry_and_event_timing() {
        // Default stream properties and thread-local current stream swap.
        let def = current_rocm_stream(0);
        assert!(def.is_default());
        assert_eq!(def.stream_id(), 0);
        assert_eq!(def.ordinal(), 0);
        assert_eq!(def.priority(), 0);
        assert!(def.raw_handle().is_null());

        let s1 = RocmStream::new(0, -1).expect("create software stream");
        assert!(!s1.is_default());
        assert_ne!(s1.stream_id(), 0);
        assert_eq!(s1.priority(), -1);
        assert!(s1.query().expect("query"));
        s1.synchronize().expect("sync");

        let prev = set_current_rocm_stream(s1.clone());
        assert_eq!(prev, def);
        assert_eq!(current_rocm_stream(0), s1);
        let restored = set_current_rocm_stream(prev);
        assert_eq!(restored, s1);
        assert_eq!(current_rocm_stream(0), def);

        // Event validation: disabled timing and unrecorded events must be rejected.
        let no_time = RocmEvent::new(0, false).expect("no-timing event");
        assert!(!no_time.enable_timing());
        no_time.record(Some(&s1)).expect("record no_time");
        assert!(matches!(
            no_time.elapsed_time(&no_time),
            Err(FireError::InvalidArgument(_))
        ));

        let start = RocmEvent::new(0, true).expect("start event");
        let end = RocmEvent::new(0, true).expect("end event");
        assert!(start.enable_timing());
        assert_ne!(start.event_id(), end.event_id());
        assert!(matches!(
            start.elapsed_time(&end),
            Err(FireError::InvalidArgument(_))
        ));

        start.record(Some(&s1)).expect("record start");
        std::thread::sleep(Duration::from_millis(5));
        let recorded_end = s1.record_event(Some(&end)).expect("record_event end");
        assert_eq!(recorded_end, end);
        let ms = start.elapsed_time(&end).expect("elapsed ms");
        assert!(ms >= 0.0, "expected non-negative elapsed time, got {ms}");

        // Self elapsed_time must succeed without deadlock.
        let zero_ms = start.elapsed_time(&start).expect("self elapsed");
        assert!((zero_ms - 0.0).abs() < 1e-9);

        // Cross-device event errors.
        let other_dev_ev = RocmEvent::new(1, true).expect("dev 1 event");
        assert!(matches!(
            other_dev_ev.record(Some(&s1)),
            Err(FireError::DeviceMismatch(_))
        ));
        other_dev_ev.record(None).expect("record dev 1");
        assert!(matches!(
            start.elapsed_time(&other_dev_ev),
            Err(FireError::DeviceMismatch(_))
        ));

        // Cross-stream wait works cleanly.
        let s2 = RocmStream::new(0, 0).expect("s2");
        s2.wait_stream(&s1).expect("wait_stream");
        end.wait(Some(&s2)).expect("event wait");
        end.synchronize().expect("event sync");
        assert!(end.query().expect("event query"));
    }

    #[test]
    fn mock_driver_stream_event_graph_and_pinned_host_lifecycle() {
        static LOCAL_STREAM_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_STREAM_WAIT_EVENTS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_EVENT_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_HOST_FREES: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_GRAPH_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_GRAPH_DESTROYS: AtomicUsize = AtomicUsize::new(0);
        static LOCAL_GRAPH_EXEC_DESTROYS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn track_stream_destroy(stream: HipStream) -> HipError {
            LOCAL_STREAM_DESTROYS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_vram::mock_runtime_symbols().hip_stream_destroy)(stream) }
        }

        unsafe extern "C" fn track_stream_wait_event(
            stream: HipStream,
            event: HipEvent,
            flags: c_uint,
        ) -> HipError {
            LOCAL_STREAM_WAIT_EVENTS.fetch_add(1, Ordering::Relaxed);
            let f = mock_vram::mock_async_symbols()
                .hip_stream_wait_event
                .expect("mock wait_event");
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { f(stream, event, flags) }
        }

        unsafe extern "C" fn track_event_destroy(event: HipEvent) -> HipError {
            LOCAL_EVENT_DESTROYS.fetch_add(1, Ordering::Relaxed);
            let f = mock_vram::mock_async_symbols()
                .hip_event_destroy
                .expect("mock event_destroy");
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { f(event) }
        }

        unsafe extern "C" fn track_host_free(ptr: *mut c_void) -> HipError {
            LOCAL_HOST_FREES.fetch_add(1, Ordering::Relaxed);
            let f = mock_vram::mock_async_symbols()
                .hip_host_free
                .expect("mock host_free");
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { f(ptr) }
        }

        unsafe extern "C" fn track_graph_launch(
            exec: HipGraphExecRaw,
            stream: HipStream,
        ) -> HipError {
            LOCAL_GRAPH_LAUNCHES.fetch_add(1, Ordering::Relaxed);
            let f = mock_vram::mock_async_symbols()
                .hip_graph_launch
                .expect("mock graph_launch");
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { f(exec, stream) }
        }

        unsafe extern "C" fn track_graph_destroy(graph: HipGraphRaw) -> HipError {
            LOCAL_GRAPH_DESTROYS.fetch_add(1, Ordering::Relaxed);
            let f = mock_vram::mock_async_symbols()
                .hip_graph_destroy
                .expect("mock graph_destroy");
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { f(graph) }
        }

        unsafe extern "C" fn track_graph_exec_destroy(exec: HipGraphExecRaw) -> HipError {
            LOCAL_GRAPH_EXEC_DESTROYS.fetch_add(1, Ordering::Relaxed);
            let f = mock_vram::mock_async_symbols()
                .hip_graph_exec_destroy
                .expect("mock graph_exec_destroy");
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { f(exec) }
        }

        let mut async_syms = mock_vram::mock_async_symbols();
        async_syms.hip_stream_destroy = Some(track_stream_destroy);
        async_syms.hip_stream_wait_event = Some(track_stream_wait_event);
        async_syms.hip_event_destroy = Some(track_event_destroy);
        async_syms.hip_host_free = Some(track_host_free);
        async_syms.hip_graph_launch = Some(track_graph_launch);
        async_syms.hip_graph_destroy = Some(track_graph_destroy);
        async_syms.hip_graph_exec_destroy = Some(track_graph_exec_destroy);
        let drv = Arc::new(LoadedHipDriver::from_symbols_with_async(
            mock_vram::mock_runtime_symbols(),
            async_syms,
        ));

        // 1) Stream clone refcounting: hipStreamDestroy runs only on last clone drop.
        let s1 = RocmStream::new_with_driver(0, -1, Arc::clone(&drv)).expect("mock stream");
        assert!(!s1.raw_handle().is_null());
        let s1_clone = s1.clone();
        drop(s1);
        assert_eq!(LOCAL_STREAM_DESTROYS.load(Ordering::Relaxed), 0);
        assert!(s1_clone.query().expect("mock query"));
        s1_clone.synchronize().expect("mock sync");

        // 2) Event record, wait, elapsed_time via hipEventElapsedTime, and drop.
        let ev_start = RocmEvent::new_with_driver(0, true, Arc::clone(&drv)).expect("ev_start");
        let ev_end = RocmEvent::new_with_driver(0, true, Arc::clone(&drv)).expect("ev_end");
        assert!(!ev_start.raw_handle().is_null());
        ev_start.record(Some(&s1_clone)).expect("record start");
        ev_end.record(Some(&s1_clone)).expect("record end");
        s1_clone.wait_event(&ev_end).expect("wait_event");
        assert_eq!(LOCAL_STREAM_WAIT_EVENTS.load(Ordering::Relaxed), 1);
        let hw_ms = ev_start.elapsed_time(&ev_end).expect("hipEventElapsedTime");
        assert!((hw_ms - 1.25).abs() < 1e-6);
        drop(ev_start);
        drop(ev_end);
        assert_eq!(LOCAL_EVENT_DESTROYS.load(Ordering::Relaxed), 2);

        // 3) HipGraph capture, replay, validation errors, reset, and Drop cleanup.
        let graph = HipGraph::new_with_driver(0, Arc::clone(&drv));
        assert_eq!(graph.ordinal(), 0);
        assert!(!graph.is_capturing());
        assert!(!graph.is_captured());
        assert_eq!(graph.replay_count(), 0);
        assert!(matches!(
            graph.capture_end(),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(graph.replay(), Err(FireError::InvalidArgument(_))));

        // Explicit default stream 0 must be rejected on driver-backed graphs.
        let def_stream = RocmStream::default_for(0);
        assert!(matches!(
            graph.capture_begin(Some(&def_stream)),
            Err(FireError::InvalidArgument(_))
        ));

        graph.capture_begin(Some(&s1_clone)).expect("capture_begin");
        assert!(graph.is_capturing());
        assert!(matches!(
            graph.capture_begin(Some(&s1_clone)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(graph.replay(), Err(FireError::InvalidArgument(_))));

        graph.capture_end().expect("capture_end");
        assert!(!graph.is_capturing());
        assert!(graph.is_captured());

        graph.replay().expect("replay 1");
        graph.replay().expect("replay 2");
        assert_eq!(graph.replay_count(), 2);
        assert_eq!(LOCAL_GRAPH_LAUNCHES.load(Ordering::Relaxed), 2);

        drop(graph);
        assert_eq!(LOCAL_GRAPH_DESTROYS.load(Ordering::Relaxed), 1);
        assert_eq!(LOCAL_GRAPH_EXEC_DESTROYS.load(Ordering::Relaxed), 1);

        drop(s1_clone);
        assert_eq!(LOCAL_STREAM_DESTROYS.load(Ordering::Relaxed), 1);

        // 4) Driver-pinned host allocation via hipHostMalloc + ExternalCpuBuffer + hipHostFree.
        let zeroed = alloc_pinned_host_with_driver(&drv, 128, None).expect("pinned zeroed");
        assert!(zeroed.is_pinned());
        assert!(zeroed.is_external());
        assert_eq!(zeroed.len(), 128);
        assert!(zeroed.as_slice().iter().all(|&b| b == 0));
        let z_ptr = zeroed.as_ptr();
        assert!(is_live_host_pinned_ptr(z_ptr));
        drop(zeroed);
        assert!(!is_live_host_pinned_ptr(z_ptr));
        assert_eq!(LOCAL_HOST_FREES.load(Ordering::Relaxed), 1);

        let payload = [9u8, 8, 7, 6, 5, 4, 3, 2];
        let copied = alloc_pinned_host_with_driver(&drv, payload.len(), Some(&payload))
            .expect("pinned copy");
        assert!(copied.is_pinned());
        assert_eq!(copied.as_slice(), &payload);
        let c_ptr = copied.as_ptr();
        assert!(is_live_host_pinned_ptr(c_ptr));
        drop(copied);
        assert!(!is_live_host_pinned_ptr(c_ptr));
        assert_eq!(LOCAL_HOST_FREES.load(Ordering::Relaxed), 2);

        // Zero-length or missing-symbol pinned allocation cleanly returns None.
        assert!(alloc_pinned_host_with_driver(&drv, 0, None).is_none());
        let bare_drv = mock_vram::mock_driver();
        assert!(alloc_pinned_host_with_driver(&bare_drv, 64, None).is_none());
        assert!(try_alloc_rocm_pinned_host_zeroed(0).is_none());
        assert!(try_alloc_rocm_pinned_host(&[]).is_none());
    }

    #[test]
    fn live_host_pinned_helpers_match_rocm_availability() {
        let zeroed = try_alloc_rocm_pinned_host_zeroed(64);
        let copied = try_alloc_rocm_pinned_host(&[1, 2, 3, 4]);
        if !crate::rocm::rocm_is_available() {
            assert!(zeroed.is_none());
            assert!(copied.is_none());
        } else {
            if let Some(buf) = zeroed {
                assert!(buf.is_pinned());
                assert!(buf.as_slice().iter().all(|&b| b == 0));
            }
            if let Some(buf) = copied {
                assert!(buf.is_pinned());
                assert_eq!(buf.as_slice(), &[1, 2, 3, 4]);
            }
        }
    }
}
