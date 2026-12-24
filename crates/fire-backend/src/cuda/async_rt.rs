//! CUDA async execution runtime: [`CudaStream`], thread-local current stream management,
//! [`CudaEvent`] synchronization/timing, [`CudaGraph`] capture/replay state machine, and
//! driver-pinned host allocation helpers (`cuMemAllocHost_v2` / `cuMemFreeHost`).
//!
//! When a live NVIDIA CUDA driver and physical GPU are present, operations bind the owning
//! device context and dispatch directly through the CUDA Driver API. On hosts without physical
//! NVIDIA GPUs, streams, events, and graphs operate in a deterministic software/mock mode while
//! driver-pinned host allocation helpers return `None` cleanly so callers can fall back to
//! page-aligned host memory.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fire_alloc::{ExternalCpuBuffer, PooledCpuBuffer};
use fire_types::{FireError, FireResult};

use crate::cuda::driver::{
    CUevent, CUgraph, CUgraphExec, CUstream, CudaDriver, CU_EVENT_DEFAULT, CU_EVENT_DISABLE_TIMING,
    CU_STREAM_CAPTURE_MODE_RELAXED, CU_STREAM_NON_BLOCKING,
};
use crate::cuda::existing_cuda_context;
use crate::cuda::pool::graph_capture::{begin_capture_pool, end_capture_pool, GraphCapturePool};
use crate::cuda::pool::CudaRuntimeHandle;

static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_EVENT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static CURRENT_CUDA_STREAMS: RefCell<HashMap<usize, CudaStream>> =
        RefCell::new(HashMap::new());
}

/// Returns the owning [`CudaRuntimeHandle`] for `ordinal` iff a live physical CUDA driver library
/// and device are active on this host.
fn live_cuda_handle(ordinal: usize) -> Option<Arc<CudaRuntimeHandle>> {
    // Cached OnceLock probe avoids touching `dlopen` on non-NVIDIA hosts and isolates software
    // mode from unit-test mock contexts installed into `CUDA_CONTEXT_REGISTRY`.
    crate::cuda::cuda_device_info(ordinal)?;
    let ctx = crate::cuda::ops_dispatch::cuda_context_for_ordinal(ordinal).ok()?;
    if ctx.handle.driver.is_live_library() {
        Some(Arc::clone(&ctx.handle))
    } else {
        None
    }
}

/// Returns an already-initialized live CUDA context handle (on any ordinal) or lazily initializes
/// `cuda:0` when physical CUDA hardware is available.
fn live_pinned_handle() -> Option<Arc<CudaRuntimeHandle>> {
    for ctx in crate::cuda::ops_dispatch::existing_cuda_contexts() {
        if ctx.handle.driver.is_live_library() {
            return Some(Arc::clone(&ctx.handle));
        }
    }
    live_cuda_handle(0)
}

fn ensure_driver(
    a: &Arc<CudaDriver>,
    b: Option<&Arc<CudaDriver>>,
    same_ctx: bool,
    op: &str,
) -> FireResult<()> {
    if same_ctx
        && b.is_some_and(|d| Arc::ptr_eq(a, d) || (a.is_live_library() && d.is_live_library()))
    {
        return Ok(());
    }
    Err(FireError::InvalidArgument(format!(
        "{op} cannot mix distinct CUDA driver instances"
    )))
}

// CudaStream & Thread-Local Current Stream

struct CudaStreamInner {
    id: u64,
    ordinal: usize,
    priority: i32,
    raw: Option<CUstream>,
    is_default: bool,
    capturing: AtomicBool,
    driver: Option<Arc<CudaDriver>>,
    ctx_handle: Option<Arc<CudaRuntimeHandle>>,
}

// SAFETY: CUDA Driver stream handles are thread-safe to submit, synchronize, query, and destroy
// when the owning CUDA context is bound prior to driver calls; `capturing` is atomic and
// `driver`/`ctx_handle` are `Send + Sync`.
unsafe impl Send for CudaStreamInner {}
// SAFETY: `capturing` uses atomic operations and no other interior mutability exists; destruction
// runs only once in `Drop` when the final `Arc` reference is released.
unsafe impl Sync for CudaStreamInner {}

impl Drop for CudaStreamInner {
    fn drop(&mut self) {
        if self.is_default {
            return;
        }
        if let (Some(driver), Some(raw)) = (&self.driver, self.raw.take()) {
            if let Some(ref handle) = self.ctx_handle {
                let _ = handle.bind_context();
            }
            // SAFETY: `raw` was created by `driver` on the bound context, taken once here on final
            // `Arc` drop, and will never be used or destroyed again.
            let _ = unsafe { driver.stream_destroy(raw) };
        }
    }
}

/// Handle to a CUDA execution stream (default stream 0 or a dedicated non-default stream).
///
/// Cheaply `Clone`able and `Send + Sync`. Non-default `CUstream` handles are automatically
/// destroyed via `cuStreamDestroy_v2` when the final clone drops.
#[derive(Clone)]
pub struct CudaStream {
    inner: Arc<CudaStreamInner>,
}

impl CudaStream {
    /// Creates a new non-default CUDA stream on `cuda:<ordinal>` with stream `priority`.
    ///
    /// Uses `cuStreamCreateWithPriority` (falling back to `cuStreamCreate`) when a live CUDA
    /// driver is available, or returns a deterministic software/mock stream handle with a unique
    /// monotonic [`Self::stream_id`] on hosts without physical NVIDIA GPUs.
    pub fn new(ordinal: usize, priority: i32) -> FireResult<Self> {
        if let Some(ctx_handle) = live_cuda_handle(ordinal) {
            let driver = Arc::clone(&ctx_handle.driver);
            return Self::new_with_driver_and_handle(ordinal, priority, driver, Some(ctx_handle));
        }

        let id = NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(CudaStreamInner {
                id,
                ordinal,
                priority,
                raw: None,
                is_default: false,
                capturing: AtomicBool::new(false),
                driver: None,
                ctx_handle: None,
            }),
        })
    }

    fn new_with_driver_and_handle(
        ordinal: usize,
        priority: i32,
        driver: Arc<CudaDriver>,
        ctx_handle: Option<Arc<CudaRuntimeHandle>>,
    ) -> FireResult<Self> {
        if let Some(ref handle) = ctx_handle {
            handle.bind_context()?;
        }
        let raw = match driver.stream_create_with_priority(CU_STREAM_NON_BLOCKING, priority) {
            Ok(stream) => stream,
            Err(FireError::BackendUnavailable(_)) => {
                driver.stream_create(CU_STREAM_NON_BLOCKING)?
            }
            Err(err) => return Err(err),
        };
        let id = NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(CudaStreamInner {
                id,
                ordinal,
                priority,
                raw: Some(raw),
                is_default: false,
                capturing: AtomicBool::new(false),
                driver: Some(driver),
                ctx_handle,
            }),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_with_driver(
        ordinal: usize,
        priority: i32,
        driver: Arc<CudaDriver>,
    ) -> FireResult<Self> {
        Self::new_with_driver_and_handle(ordinal, priority, driver, None)
    }

    /// Returns the default stream handle (`stream_id == 0`, `raw == None`) for `cuda:<ordinal>`.
    pub fn default_for(ordinal: usize) -> Self {
        Self {
            inner: Arc::new(CudaStreamInner {
                id: 0,
                ordinal,
                priority: 0,
                raw: None,
                is_default: true,
                capturing: AtomicBool::new(false),
                driver: None,
                ctx_handle: None,
            }),
        }
    }

    /// Returns the zero-based CUDA device ordinal (`cuda:<ordinal>`) owning this stream.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    /// Returns the unique stream identifier (`0` for the default stream, monotonic `>= 1` for
    /// user-created streams).
    #[inline]
    pub fn stream_id(&self) -> u64 {
        self.inner.id
    }

    /// Returns the stream priority requested at creation time (`0` for default streams).
    #[inline]
    pub fn priority(&self) -> i32 {
        self.inner.priority
    }

    /// Returns `true` if this handle represents the default stream (`stream 0`).
    #[inline]
    pub fn is_default(&self) -> bool {
        self.inner.is_default
    }

    /// Returns `true` if this stream is currently capturing operations into a [`CudaGraph`].
    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.inner.capturing.load(Ordering::Acquire)
    }

    #[inline]
    pub(crate) fn set_capturing(&self, capturing: bool) {
        self.inner.capturing.store(capturing, Ordering::Release);
    }

    /// Returns the underlying raw `CUstream` handle (null for default stream 0 or software mode).
    #[inline]
    pub fn raw_handle(&self) -> CUstream {
        self.inner.raw.unwrap_or(ptr::null_mut())
    }

    /// Blocks the calling host thread until all work enqueued on this stream completes.
    pub fn synchronize(&self) -> FireResult<()> {
        if let Some(ref driver) = self.inner.driver {
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Context is bound above and `self.raw_handle()` is owned and kept live by `self`.
            return unsafe { driver.stream_synchronize(self.raw_handle()) };
        }
        if self.inner.is_default {
            if let Some(handle) = live_cuda_handle(self.inner.ordinal) {
                handle.bind_context()?;
                // SAFETY: `self.inner.ordinal`'s context is bound; null denotes default stream 0.
                return unsafe { handle.driver.stream_synchronize(ptr::null_mut()) };
            }
        }
        Ok(())
    }

    /// Non-blocking completion check (`true` if all prior work on this stream has completed).
    pub fn query(&self) -> FireResult<bool> {
        if let Some(ref driver) = self.inner.driver {
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Context is bound above and `self.raw_handle()` is owned and kept live by `self`.
            return unsafe { driver.stream_query(self.raw_handle()) };
        }
        if self.inner.is_default {
            if let Some(handle) = live_cuda_handle(self.inner.ordinal) {
                handle.bind_context()?;
                // SAFETY: `self.inner.ordinal`'s context is bound; null denotes default stream 0.
                return unsafe { handle.driver.stream_query(ptr::null_mut()) };
            }
        }
        Ok(true)
    }

    /// Enqueues a device-side dependency making future work on `self` wait for `event`.
    pub fn wait_event(&self, event: &CudaEvent) -> FireResult<()> {
        let ev = &event.inner;
        let Some(raw_event) = ev.raw else {
            return Ok(());
        };
        let op = "CudaStream::wait_event";
        if let Some(ref driver) = self.inner.driver {
            let same_ctx = self.inner.ctx_handle.is_some() == ev.ctx_handle.is_some();
            ensure_driver(driver, ev.driver.as_ref(), same_ctx, op)?;
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: `self`'s context is bound above; `self.raw_handle()` and `raw_event` are
            // alive on compatible drivers for this call.
            return unsafe { driver.stream_wait_event(self.raw_handle(), raw_event, 0) };
        }
        if self.inner.is_default {
            let live_ev =
                ev.ctx_handle.is_some() && ev.driver.as_ref().is_some_and(|d| d.is_live_library());
            if !live_ev {
                if ev.ordinal != self.inner.ordinal {
                    return Err(FireError::DeviceMismatch(format!(
                        "{op} device mismatch: stream cuda:{} vs event cuda:{}",
                        self.inner.ordinal, ev.ordinal
                    )));
                }
                if let Some(ref handle) = ev.ctx_handle {
                    handle.bind_context()?;
                }
                return match ev.driver {
                    // SAFETY: Mock event on matching ordinal; null denotes default stream 0.
                    Some(ref d) => unsafe { d.stream_wait_event(ptr::null_mut(), raw_event, 0) },
                    None => Ok(()),
                };
            }
            if let Some(handle) = live_cuda_handle(self.inner.ordinal) {
                let drv = &handle.driver;
                ensure_driver(drv, ev.driver.as_ref(), true, op)?;
                handle.bind_context()?;
                // SAFETY: `self.inner.ordinal`'s live context is bound above; null denotes default
                // stream 0 and `raw_event` is alive on a compatible live driver.
                return unsafe { drv.stream_wait_event(ptr::null_mut(), raw_event, 0) };
            }
        }
        Ok(())
    }

    /// Makes all future work submitted to `self` wait for all prior work on `other`.
    pub fn wait_stream(&self, other: &Self) -> FireResult<()> {
        if self.inner.ordinal == other.inner.ordinal && self.inner.id == other.inner.id {
            return Ok(());
        }
        let event = other.record_event(None)?;
        self.wait_event(&event)
    }

    /// Records `event` (or creates a new non-timing event when `None`) on this stream and returns
    /// the recorded [`CudaEvent`].
    pub fn record_event(&self, event: Option<&CudaEvent>) -> FireResult<CudaEvent> {
        if let Some(existing) = event {
            existing.record(Some(self))?;
            return Ok(existing.clone());
        }
        let created = if let Some(ref driver) = self.inner.driver {
            CudaEvent::new_with_driver_and_handle(
                self.inner.ordinal,
                false,
                Arc::clone(driver),
                self.inner.ctx_handle.clone(),
            )?
        } else {
            CudaEvent::new(self.inner.ordinal, false)?
        };
        created.record(Some(self))?;
        Ok(created)
    }
}

impl PartialEq for CudaStream {
    fn eq(&self, other: &Self) -> bool {
        self.inner.ordinal == other.inner.ordinal && self.inner.id == other.inner.id
    }
}

impl Eq for CudaStream {}

impl fmt::Debug for CudaStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaStream")
            .field("id", &self.inner.id)
            .field("ordinal", &self.inner.ordinal)
            .field("priority", &self.inner.priority)
            .field("is_default", &self.inner.is_default)
            .field("is_capturing", &self.is_capturing())
            .field("has_raw_handle", &self.inner.raw.is_some())
            .finish()
    }
}

/// Returns the calling thread's current [`CudaStream`] for `cuda:<ordinal>` (defaults to
/// [`CudaStream::default_for`]).
pub fn current_cuda_stream(ordinal: usize) -> CudaStream {
    CURRENT_CUDA_STREAMS
        .try_with(|cell| {
            cell.borrow()
                .get(&ordinal)
                .cloned()
                .unwrap_or_else(|| CudaStream::default_for(ordinal))
        })
        .unwrap_or_else(|_| CudaStream::default_for(ordinal))
}

/// Sets the calling thread's current [`CudaStream`] for `stream.ordinal()` and returns the
/// previously active stream so callers/context managers can restore it deterministically.
pub fn set_current_cuda_stream(stream: CudaStream) -> CudaStream {
    let ordinal = stream.ordinal();
    CURRENT_CUDA_STREAMS
        .try_with(|cell| {
            cell.borrow_mut()
                .insert(ordinal, stream)
                .unwrap_or_else(|| CudaStream::default_for(ordinal))
        })
        .unwrap_or_else(|_| CudaStream::default_for(ordinal))
}

// CudaEvent

struct CudaEventInner {
    id: u64,
    ordinal: usize,
    enable_timing: bool,
    raw: Option<CUevent>,
    recorded: Mutex<Option<Instant>>,
    driver: Option<Arc<CudaDriver>>,
    ctx_handle: Option<Arc<CudaRuntimeHandle>>,
}

// SAFETY: CUDA event handles are thread-safe across driver calls when context is bound;
// `recorded` is guarded by a `Mutex` and `driver`/`ctx_handle` are `Send + Sync`.
unsafe impl Send for CudaEventInner {}
// SAFETY: Interior mutation is serialized via `Mutex<Option<Instant>>`; destruction executes once
// on final `Arc` drop.
unsafe impl Sync for CudaEventInner {}

impl Drop for CudaEventInner {
    fn drop(&mut self) {
        if let (Some(driver), Some(raw)) = (&self.driver, self.raw.take()) {
            if let Some(ref handle) = self.ctx_handle {
                let _ = handle.bind_context();
            }
            // SAFETY: `raw` was created by `driver` on the bound context, taken once here on final
            // `Arc` drop, and will never be used or destroyed again.
            let _ = unsafe { driver.event_destroy(raw) };
        }
    }
}

/// CUDA synchronization and timing event (`CUevent`) with safe software/mock fallback on
/// non-NVIDIA hosts.
#[derive(Clone)]
pub struct CudaEvent {
    inner: Arc<CudaEventInner>,
}

impl CudaEvent {
    /// Creates a new CUDA event on `cuda:<ordinal>` with optional timing support.
    pub fn new(ordinal: usize, enable_timing: bool) -> FireResult<Self> {
        if let Some(ctx_handle) = live_cuda_handle(ordinal) {
            let driver = Arc::clone(&ctx_handle.driver);
            return Self::new_with_driver_and_handle(
                ordinal,
                enable_timing,
                driver,
                Some(ctx_handle),
            );
        }

        let id = NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(CudaEventInner {
                id,
                ordinal,
                enable_timing,
                raw: None,
                recorded: Mutex::new(None),
                driver: None,
                ctx_handle: None,
            }),
        })
    }

    fn new_with_driver_and_handle(
        ordinal: usize,
        enable_timing: bool,
        driver: Arc<CudaDriver>,
        ctx_handle: Option<Arc<CudaRuntimeHandle>>,
    ) -> FireResult<Self> {
        if let Some(ref handle) = ctx_handle {
            handle.bind_context()?;
        }
        let flags = if enable_timing {
            CU_EVENT_DEFAULT
        } else {
            CU_EVENT_DISABLE_TIMING
        };
        let raw = driver.event_create(flags)?;
        let id = NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            inner: Arc::new(CudaEventInner {
                id,
                ordinal,
                enable_timing,
                raw: Some(raw),
                recorded: Mutex::new(None),
                driver: Some(driver),
                ctx_handle,
            }),
        })
    }

    #[cfg(test)]
    pub(crate) fn new_with_driver(
        ordinal: usize,
        enable_timing: bool,
        driver: Arc<CudaDriver>,
    ) -> FireResult<Self> {
        Self::new_with_driver_and_handle(ordinal, enable_timing, driver, None)
    }

    /// Returns the zero-based CUDA device ordinal associated with this event.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    /// Returns `true` if GPU/host timing was enabled for this event.
    #[inline]
    pub fn enable_timing(&self) -> bool {
        self.inner.enable_timing
    }

    /// Returns the unique monotonic event identifier.
    #[inline]
    pub fn event_id(&self) -> u64 {
        self.inner.id
    }

    /// Returns the underlying raw `CUevent` handle (null in software/mock mode).
    #[inline]
    pub fn raw_handle(&self) -> CUevent {
        self.inner.raw.unwrap_or(ptr::null_mut())
    }

    /// Records this event in `stream` (or the thread's current stream for `self.ordinal()` when
    /// `stream` is `None`).
    pub fn record(&self, stream: Option<&CudaStream>) -> FireResult<()> {
        if let Some(s) = stream {
            if s.ordinal() != self.inner.ordinal {
                return Err(FireError::DeviceMismatch(format!(
                    "CudaEvent::record device mismatch: event cuda:{} vs stream cuda:{}",
                    self.inner.ordinal,
                    s.ordinal()
                )));
            }
        }
        if let (Some(driver), Some(raw_event)) = (&self.inner.driver, self.inner.raw) {
            let held_stream;
            let target = match stream {
                Some(s) => s,
                None => {
                    held_stream = current_cuda_stream(self.inner.ordinal);
                    &held_stream
                }
            };
            if !target.inner.is_default {
                let st = &target.inner;
                let same_ctx = self.inner.ctx_handle.is_some() == st.ctx_handle.is_some();
                ensure_driver(driver, st.driver.as_ref(), same_ctx, "CudaEvent::record")?;
            }
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Event context is bound above; `raw_event` is owned by `self` and
            // `target.raw_handle()` is null (default stream 0) or alive on a compatible driver.
            unsafe { driver.event_record(raw_event, target.raw_handle())? };
        }
        let rec = &self.inner.recorded;
        *rec.lock().unwrap_or_else(|e| e.into_inner()) = Some(Instant::now());
        Ok(())
    }

    /// Makes all future work submitted to `stream` (or the current stream when `None`) wait for
    /// this event.
    pub fn wait(&self, stream: Option<&CudaStream>) -> FireResult<()> {
        match stream {
            Some(s) => s.wait_event(self),
            None => current_cuda_stream(self.inner.ordinal).wait_event(self),
        }
    }

    /// Blocks the host thread until all work captured before this event completes.
    pub fn synchronize(&self) -> FireResult<()> {
        if let (Some(driver), Some(raw_event)) = (&self.inner.driver, self.inner.raw) {
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Event context is bound above and `raw_event` is owned and kept live by `self`.
            return unsafe { driver.event_synchronize(raw_event) };
        }
        Ok(())
    }

    /// Non-blocking completion check (`true` if unrecorded or completed, matching PyTorch).
    pub fn query(&self) -> FireResult<bool> {
        let is_recorded = self
            .inner
            .recorded
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some();
        if !is_recorded {
            return Ok(true);
        }
        if let (Some(driver), Some(raw_event)) = (&self.inner.driver, self.inner.raw) {
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Event context is bound above and `raw_event` is owned and kept live by `self`.
            return unsafe { driver.event_query(raw_event) };
        }
        Ok(true)
    }

    /// Returns elapsed time in milliseconds between `self` (start) and `end`.
    ///
    /// Rejects events created without `enable_timing` or events that were never recorded.
    pub fn elapsed_time(&self, end: &Self) -> FireResult<f64> {
        if !self.enable_timing() || !end.enable_timing() {
            return Err(FireError::InvalidArgument(
                "Event timing is not enabled".into(),
            ));
        }

        // Acquire locks sequentially (never nested) to make AB/BA deadlocks impossible.
        let rec = &self.inner.recorded;
        let start_ts = *rec.lock().unwrap_or_else(|e| e.into_inner());
        let end_ts = *end.inner.recorded.lock().unwrap_or_else(|e| e.into_inner());

        let (Some(start_instant), Some(end_instant)) = (start_ts, end_ts) else {
            return Err(FireError::InvalidArgument(
                "Event has not been recorded".into(),
            ));
        };

        if self.inner.ordinal != end.inner.ordinal {
            return Err(FireError::DeviceMismatch(format!(
                "CudaEvent::elapsed_time device mismatch: cuda:{} vs cuda:{}",
                self.inner.ordinal, end.inner.ordinal
            )));
        }

        let op = "CudaEvent::elapsed_time";
        if self.inner.raw.is_some() != end.inner.raw.is_some() {
            return Err(FireError::InvalidArgument(format!(
                "{op} cannot mix distinct CUDA driver instances"
            )));
        }
        if let (Some(driver), Some(raw_start), Some(raw_end)) =
            (&self.inner.driver, self.inner.raw, end.inner.raw)
        {
            let ev = &end.inner;
            let same_ctx = self.inner.ctx_handle.is_some() == ev.ctx_handle.is_some();
            ensure_driver(driver, ev.driver.as_ref(), same_ctx, op)?;
            if let Some(ref handle) = self.inner.ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Both events belong to the same ordinal and compatible driver/context
            // (bound above) and are kept live by `&self` and `end`.
            let ms = unsafe { driver.event_elapsed_time(raw_start, raw_end)? };
            return Ok(f64::from(ms));
        }

        if end_instant >= start_instant {
            Ok(end_instant
                .saturating_duration_since(start_instant)
                .as_secs_f64()
                * 1000.0)
        } else {
            Ok(-(start_instant
                .saturating_duration_since(end_instant)
                .as_secs_f64()
                * 1000.0))
        }
    }
}

impl PartialEq for CudaEvent {
    fn eq(&self, other: &Self) -> bool {
        self.inner.ordinal == other.inner.ordinal && self.inner.id == other.inner.id
    }
}

impl Eq for CudaEvent {}

impl fmt::Debug for CudaEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaEvent")
            .field("id", &self.inner.id)
            .field("ordinal", &self.inner.ordinal)
            .field("enable_timing", &self.inner.enable_timing)
            .field("has_raw_handle", &self.inner.raw.is_some())
            .finish()
    }
}

// CudaGraph

enum CudaGraphState {
    Idle,
    Capturing {
        stream_id: u64,
        stream: CudaStream,
        prev_tls_stream: Option<CudaStream>,
        driver: Option<Arc<CudaDriver>>,
        ctx_handle: Option<Arc<CudaRuntimeHandle>>,
        capture_pool: Option<Arc<GraphCapturePool>>,
    },
    Captured {
        raw_graph: Option<CUgraph>,
        raw_exec: Option<CUgraphExec>,
        replay_stream: Option<CudaStream>,
        extra_replay_streams: Vec<CudaStream>,
        driver: Option<Arc<CudaDriver>>,
        ctx_handle: Option<Arc<CudaRuntimeHandle>>,
        capture_pool: Option<Arc<GraphCapturePool>>,
        replay_count: u64,
    },
}

fn finish_capture_stream(
    stream: &CudaStream,
    prev_tls_stream: Option<CudaStream>,
    capture_pool: Option<&Arc<GraphCapturePool>>,
) {
    stream.set_capturing(false);
    if let Some(prev) = prev_tls_stream {
        if current_cuda_stream(stream.ordinal()) == *stream {
            let _ = set_current_cuda_stream(prev);
        }
    }
    if let Some(gp) = capture_pool {
        end_capture_pool(stream.ordinal(), gp);
    }
}

fn destroy_graph_state(state: CudaGraphState) {
    match state {
        CudaGraphState::Idle => {}
        CudaGraphState::Capturing {
            stream,
            prev_tls_stream,
            driver,
            ctx_handle,
            capture_pool,
            ..
        } => {
            if let Some(driver) = driver {
                if let Some(ref handle) = ctx_handle {
                    let _ = handle.bind_context();
                }
                // SAFETY: `stream` is the live non-default `CUstream` currently in capture mode on
                // the bound context; any returned `CUgraph` is immediately destroyed once.
                if let Ok(raw_graph) = unsafe { driver.stream_end_capture(stream.raw_handle()) } {
                    // SAFETY: `raw_graph` was just returned by `stream_end_capture` on `driver`.
                    let _ = unsafe { driver.graph_destroy(raw_graph) };
                }
            }
            finish_capture_stream(&stream, prev_tls_stream, capture_pool.as_ref());
            drop(capture_pool);
        }
        CudaGraphState::Captured {
            raw_graph,
            raw_exec,
            replay_stream,
            extra_replay_streams,
            driver,
            ctx_handle,
            capture_pool,
            ..
        } => {
            if let Some(driver) = driver {
                if let Some(ref handle) = ctx_handle {
                    let stream_guard = handle.stream.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = handle.bind_context();
                    if !(*stream_guard).is_null() {
                        // SAFETY: Context is bound and `*stream_guard` is the live default stream;
                        // drain pending replays before destroying handles and reclaiming slabs.
                        let _ = unsafe { driver.stream_synchronize(*stream_guard) };
                    }
                    drop(stream_guard);
                    if let Some(ref rs) = replay_stream {
                        if !rs.is_default() && !rs.raw_handle().is_null() {
                            // SAFETY: Context is bound and `rs` is alive across synchronization.
                            let _ = unsafe { driver.stream_synchronize(rs.raw_handle()) };
                        }
                    }
                    for s in &extra_replay_streams {
                        if !s.is_default() && !s.raw_handle().is_null() {
                            // SAFETY: Context is bound and `s` is kept alive by `extra_replay_streams`.
                            let _ = unsafe { driver.stream_synchronize(s.raw_handle()) };
                        }
                    }
                }
                if let Some(exec) = raw_exec {
                    // SAFETY: `exec` is owned exclusively by this state and destroyed once here.
                    let _ = unsafe { driver.graph_exec_destroy(exec) };
                }
                if let Some(graph) = raw_graph {
                    // SAFETY: `graph` is owned exclusively by this state and destroyed once here.
                    let _ = unsafe { driver.graph_destroy(graph) };
                }
            }
            drop(extra_replay_streams);
            drop(replay_stream);
            drop(capture_pool);
        }
    }
}

/// Thread-safe CUDA Graph capture & replay controller (`Idle` -> `Capturing` -> `Captured`).
///
/// Automatically destroys any live `CUgraphExec` and `CUgraph` handles on [`Self::reset`] and
/// [`Drop`].
pub struct CudaGraph {
    ordinal: usize,
    state: Mutex<CudaGraphState>,
    driver_override: Option<Arc<CudaDriver>>,
    #[cfg(test)]
    ctx_handle_override: Option<Arc<CudaRuntimeHandle>>,
}

// SAFETY: All interior state transitions and raw `CUgraph`/`CUgraphExec` handles are strictly
// serialized behind `Mutex<CudaGraphState>`, and `driver_override` is `Arc<CudaDriver>` (`Send + Sync`).
unsafe impl Send for CudaGraph {}
// SAFETY: All accesses synchronize through `self.state` (`Mutex`) and bind the owning CUDA context
// before invoking driver APIs.
unsafe impl Sync for CudaGraph {}

impl CudaGraph {
    /// Creates a new idle [`CudaGraph`] targeting `cuda:<ordinal>`.
    pub fn new(ordinal: usize) -> Self {
        Self {
            ordinal,
            state: Mutex::new(CudaGraphState::Idle),
            driver_override: None,
            #[cfg(test)]
            ctx_handle_override: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn new_with_driver(ordinal: usize, driver: Arc<CudaDriver>) -> Self {
        Self {
            ordinal,
            state: Mutex::new(CudaGraphState::Idle),
            driver_override: Some(driver),
            ctx_handle_override: None,
        }
    }

    #[cfg(test)]
    pub(crate) fn new_with_handle(ordinal: usize, handle: Arc<CudaRuntimeHandle>) -> Self {
        let driver = Arc::clone(&handle.driver);
        Self {
            ordinal,
            state: Mutex::new(CudaGraphState::Idle),
            driver_override: Some(driver),
            ctx_handle_override: Some(handle),
        }
    }

    /// Begins graph capture on `stream` (or the thread's current stream when `None`).
    ///
    /// Rejects nested capture calls. On live CUDA drivers, explicitly passing default stream 0 is
    /// rejected per CUDA Graph rules; passing `None` when the current stream is default stream 0
    /// automatically allocates a dedicated non-default capture stream.
    pub fn capture_begin(&self, stream: Option<&CudaStream>) -> FireResult<()> {
        if let Some(s) = stream {
            if s.ordinal() != self.ordinal {
                return Err(FireError::DeviceMismatch(format!(
                    "CudaGraph::capture_begin device mismatch: graph cuda:{} vs stream cuda:{}",
                    self.ordinal,
                    s.ordinal()
                )));
            }
        }

        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if matches!(*guard, CudaGraphState::Capturing { .. }) {
            return Err(FireError::InvalidArgument(
                "CudaGraph is already capturing".into(),
            ));
        }

        // Destroy any previously captured graph before starting a fresh capture.
        let previous = std::mem::replace(&mut *guard, CudaGraphState::Idle);
        destroy_graph_state(previous);

        let driver_and_ctx: Option<(Arc<CudaDriver>, Option<Arc<CudaRuntimeHandle>>)> =
            if let Some(ref drv) = self.driver_override {
                #[cfg(test)]
                let handle = self.ctx_handle_override.clone();
                #[cfg(not(test))]
                let handle = None;
                Some((Arc::clone(drv), handle))
            } else {
                live_cuda_handle(self.ordinal).map(|h| (Arc::clone(&h.driver), Some(h)))
            };

        if let Some((driver, ctx_handle)) = driver_and_ctx {
            let (capture_stream, created_dedicated) = match stream {
                Some(s) => {
                    if s.is_default() || s.raw_handle().is_null() {
                        return Err(FireError::InvalidArgument(
                            "CUDA Graph capture cannot run on default stream 0; provide a non-default CudaStream"
                                .into(),
                        ));
                    }
                    (s.clone(), false)
                }
                None => {
                    let cur = current_cuda_stream(self.ordinal);
                    if !cur.is_default() && !cur.raw_handle().is_null() {
                        (cur, false)
                    } else {
                        let dedicated = CudaStream::new_with_driver_and_handle(
                            self.ordinal,
                            0,
                            Arc::clone(&driver),
                            ctx_handle.clone(),
                        )?;
                        (dedicated, true)
                    }
                }
            };

            if !created_dedicated {
                let cap = &capture_stream.inner;
                let op = "CudaGraph::capture_begin";
                ensure_driver(&driver, cap.driver.as_ref(), true, op)?;
            }

            if let Some(ref handle) = ctx_handle {
                handle.bind_context()?;
            }
            // SAFETY: Context is bound above and `capture_stream` is a live non-default `CUstream`
            // kept alive inside `CudaGraphState::Capturing` until capture ends or resets.
            unsafe {
                driver.stream_begin_capture(
                    capture_stream.raw_handle(),
                    CU_STREAM_CAPTURE_MODE_RELAXED,
                )?;
            }

            let prev_tls_stream = if created_dedicated {
                Some(set_current_cuda_stream(capture_stream.clone()))
            } else {
                None
            };
            capture_stream.set_capturing(true);
            let capture_pool = existing_cuda_context(self.ordinal)
                .map(|ctx| begin_capture_pool(self.ordinal, Arc::clone(&ctx.pool)));

            *guard = CudaGraphState::Capturing {
                stream_id: capture_stream.stream_id(),
                stream: capture_stream,
                prev_tls_stream,
                driver: Some(driver),
                ctx_handle,
                capture_pool,
            };
        } else {
            let (capture_stream, prev_tls_stream) = match stream {
                Some(s) => (s.clone(), None),
                None => {
                    let cur = current_cuda_stream(self.ordinal);
                    if cur.is_default() {
                        let prev = set_current_cuda_stream(cur.clone());
                        (cur, Some(prev))
                    } else {
                        (cur, None)
                    }
                }
            };
            capture_stream.set_capturing(true);
            let capture_pool = existing_cuda_context(self.ordinal)
                .map(|ctx| begin_capture_pool(self.ordinal, Arc::clone(&ctx.pool)));
            *guard = CudaGraphState::Capturing {
                stream_id: capture_stream.stream_id(),
                stream: capture_stream,
                prev_tls_stream,
                driver: None,
                ctx_handle: None,
                capture_pool,
            };
        }

        Ok(())
    }

    /// Finalizes stream capture (`cuStreamEndCapture` + `cuGraphInstantiate*`) and transitions the
    /// graph to the `Captured` state.
    pub fn capture_end(&self) -> FireResult<()> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !matches!(*guard, CudaGraphState::Capturing { .. }) {
            return Err(FireError::InvalidArgument(
                "CudaGraph is not currently capturing".into(),
            ));
        }

        let current = std::mem::replace(&mut *guard, CudaGraphState::Idle);
        let CudaGraphState::Capturing {
            stream,
            prev_tls_stream,
            driver,
            ctx_handle,
            capture_pool,
            ..
        } = current
        else {
            return Err(FireError::InvalidArgument(
                "CudaGraph is not currently capturing".into(),
            ));
        };

        if let Some(driver) = driver {
            let capture_res = (|| -> FireResult<(CUgraph, CUgraphExec)> {
                if let Some(ref handle) = ctx_handle {
                    handle.bind_context()?;
                }
                // SAFETY: Context is bound above and `stream` is the live `CUstream` currently
                // capturing this graph.
                let raw_graph = unsafe { driver.stream_end_capture(stream.raw_handle()) }?;
                // SAFETY: `raw_graph` was freshly returned by `stream_end_capture` on `driver`.
                let raw_exec = match unsafe { driver.graph_instantiate(raw_graph, 0) } {
                    Ok(exec) => exec,
                    Err(err) => {
                        // SAFETY: `raw_graph` has not been destroyed yet and will not be reused.
                        let _ = unsafe { driver.graph_destroy(raw_graph) };
                        return Err(err);
                    }
                };
                Ok((raw_graph, raw_exec))
            })();
            finish_capture_stream(&stream, prev_tls_stream, capture_pool.as_ref());
            let (raw_graph, raw_exec) = capture_res?;
            *guard = CudaGraphState::Captured {
                raw_graph: Some(raw_graph),
                raw_exec: Some(raw_exec),
                replay_stream: Some(stream),
                extra_replay_streams: Vec::new(),
                driver: Some(driver),
                ctx_handle,
                capture_pool,
                replay_count: 0,
            };
        } else {
            finish_capture_stream(&stream, prev_tls_stream, capture_pool.as_ref());
            *guard = CudaGraphState::Captured {
                raw_graph: None,
                raw_exec: None,
                replay_stream: Some(stream),
                extra_replay_streams: Vec::new(),
                driver: None,
                ctx_handle: None,
                capture_pool,
                replay_count: 0,
            };
        }

        Ok(())
    }

    /// Replays the captured graph (`cuGraphLaunch` on live hardware) and increments
    /// [`Self::replay_count`].
    pub fn replay(&self) -> FireResult<()> {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *guard {
            CudaGraphState::Idle => Err(FireError::InvalidArgument(
                "CudaGraph has not been captured".into(),
            )),
            CudaGraphState::Capturing { .. } => Err(FireError::InvalidArgument(
                "CudaGraph cannot replay while capturing".into(),
            )),
            CudaGraphState::Captured {
                raw_exec,
                replay_stream,
                extra_replay_streams,
                driver,
                ctx_handle,
                replay_count,
                ..
            } => {
                if let (Some(driver), Some(exec)) = (driver.as_ref(), *raw_exec) {
                    let cur = current_cuda_stream(self.ordinal);
                    if !cur.is_default() && !cur.raw_handle().is_null() {
                        let op = "CudaGraph::replay";
                        ensure_driver(driver, cur.inner.driver.as_ref(), true, op)?;
                        if let Some(ref handle) = ctx_handle {
                            handle.bind_context()?;
                        }
                        // SAFETY: Context is bound above, `exec` is owned by `self.state` (locked),
                        // and `cur.raw_handle()` is kept live by `cur` across launch.
                        unsafe { driver.graph_launch(exec, cur.raw_handle())? };
                        let cur_id = cur.stream_id();
                        let same_as_cap = replay_stream
                            .as_ref()
                            .is_some_and(|rs| rs.stream_id() == cur_id);
                        if !same_as_cap
                            && !extra_replay_streams.iter().any(|s| s.stream_id() == cur_id)
                        {
                            extra_replay_streams.push(cur);
                        }
                    } else if let Some(ref handle) = ctx_handle {
                        let stream_guard = handle.stream.lock().unwrap_or_else(|e| e.into_inner());
                        handle.bind_context()?;
                        let fallback_stream = replay_stream
                            .as_ref()
                            .map_or(ptr::null_mut(), CudaStream::raw_handle);
                        let launch_stream = if !(*stream_guard).is_null() {
                            *stream_guard
                        } else {
                            fallback_stream
                        };
                        // SAFETY: Context is bound above, `exec` is owned by `self.state` (locked),
                        // and `launch_stream` is kept live by `stream_guard` or `replay_stream`.
                        unsafe { driver.graph_launch(exec, launch_stream)? };
                    } else {
                        let launch_stream = replay_stream
                            .as_ref()
                            .map_or(ptr::null_mut(), CudaStream::raw_handle);
                        // SAFETY: `exec` is owned by `self.state` (locked) and `launch_stream` is
                        // null or kept live by `replay_stream` across launch.
                        unsafe { driver.graph_launch(exec, launch_stream)? };
                    }
                }
                *replay_count = replay_count.saturating_add(1);
                Ok(())
            }
        }
    }

    /// Destroys any captured `CUgraphExec`/`CUgraph` handles and returns the graph to `Idle`.
    pub fn reset(&self) {
        let previous = {
            let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::replace(&mut *guard, CudaGraphState::Idle)
        };
        destroy_graph_state(previous);
    }

    /// Returns `true` if this graph is currently recording stream operations.
    pub fn is_capturing(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        matches!(*guard, CudaGraphState::Capturing { .. })
    }

    /// Returns `true` if this graph holds an instantiated capture ready for [`Self::replay`].
    pub fn is_captured(&self) -> bool {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        matches!(*guard, CudaGraphState::Captured { .. })
    }

    /// Returns the number of successful [`Self::replay`] invocations for the current capture.
    pub fn replay_count(&self) -> u64 {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        match *guard {
            CudaGraphState::Captured { replay_count, .. } => replay_count,
            CudaGraphState::Idle | CudaGraphState::Capturing { .. } => 0,
        }
    }

    /// Returns the zero-based CUDA device ordinal targeted by this graph.
    #[inline]
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
}

impl Drop for CudaGraph {
    fn drop(&mut self) {
        self.reset();
    }
}

impl fmt::Debug for CudaGraph {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let mut ds = f.debug_struct("CudaGraph");
        ds.field("ordinal", &self.ordinal);
        match &*guard {
            CudaGraphState::Idle => {
                ds.field("state", &"Idle");
            }
            CudaGraphState::Capturing { stream_id, .. } => {
                ds.field("state", &"Capturing")
                    .field("stream_id", stream_id);
            }
            CudaGraphState::Captured {
                raw_graph,
                raw_exec,
                replay_count,
                ..
            } => {
                ds.field("state", &"Captured")
                    .field("has_raw_graph", &raw_graph.is_some())
                    .field("has_raw_exec", &raw_exec.is_some())
                    .field("replay_count", replay_count);
            }
        }
        ds.finish()
    }
}

// Driver-Pinned Host Allocation Helpers (`cuMemAllocHost_v2` / `cuMemFreeHost`)

struct CudaPinnedDeleterCtx {
    ptr: *mut c_void,
    driver: Arc<CudaDriver>,
    ctx_handle: Option<Arc<CudaRuntimeHandle>>,
}

unsafe extern "C" fn cuda_pinned_deleter(ctx: *mut c_void) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: `ctx` was produced via `Box::into_raw` in `alloc_pinned_via_driver` and is invoked
    // at most once by `ExternalCpuBuffer::drop`.
    let state = unsafe { Box::from_raw(ctx.cast::<CudaPinnedDeleterCtx>()) };
    if let Some(ref handle) = state.ctx_handle {
        let _ = handle.bind_context();
    }
    // SAFETY: `state.ptr` was allocated by `cuMemAllocHost_v2` on `state.driver`, the owning
    // `ExternalCpuBuffer` is dropping with no remaining host references, and this deleter runs
    // at most once.
    let _ = unsafe { state.driver.mem_free_host(state.ptr) };
}

fn alloc_pinned_via_driver(
    driver: &Arc<CudaDriver>,
    ctx_handle: Option<Arc<CudaRuntimeHandle>>,
    byte_len: usize,
    init_bytes: Option<&[u8]>,
) -> Option<PooledCpuBuffer> {
    if byte_len == 0 {
        return None;
    }
    if driver.async_symbols.cu_mem_alloc_host.is_none()
        || driver.async_symbols.cu_mem_free_host.is_none()
    {
        return None;
    }
    if let Some(ref handle) = ctx_handle {
        handle.bind_context().ok()?;
    }

    let raw_ptr = driver.mem_alloc_host(byte_len).ok()?;
    if raw_ptr.is_null() {
        return None;
    }

    if let Some(src) = init_bytes {
        let copy_len = src.len().min(byte_len);
        // SAFETY: `raw_ptr` is a freshly allocated non-null buffer of `byte_len` writable bytes
        // returned by `cuMemAllocHost_v2` and does not overlap `src`.
        unsafe {
            ptr::copy_nonoverlapping(src.as_ptr(), raw_ptr.cast::<u8>(), copy_len);
        }
        if copy_len < byte_len {
            // SAFETY: Remaining `byte_len - copy_len` bytes are within the same allocation.
            unsafe {
                ptr::write_bytes(raw_ptr.cast::<u8>().add(copy_len), 0, byte_len - copy_len);
            }
        }
    } else {
        // SAFETY: `raw_ptr` is a freshly allocated non-null buffer of `byte_len` writable bytes
        // returned by `cuMemAllocHost_v2`.
        unsafe {
            ptr::write_bytes(raw_ptr.cast::<u8>(), 0, byte_len);
        }
    }

    let deleter_ctx = Box::into_raw(Box::new(CudaPinnedDeleterCtx {
        ptr: raw_ptr,
        driver: Arc::clone(driver),
        ctx_handle,
    }))
    .cast::<c_void>();

    // SAFETY: `raw_ptr` is non-null and valid for reads/writes of `byte_len` bytes until
    // `cuda_pinned_deleter(deleter_ctx)` calls `cuMemFreeHost(raw_ptr)` on drop.
    let ext = unsafe {
        ExternalCpuBuffer::new_pinned(
            raw_ptr.cast::<u8>(),
            byte_len,
            deleter_ctx,
            Some(cuda_pinned_deleter),
        )
    };
    match ext {
        Ok(buffer) => Some(PooledCpuBuffer::from_external(buffer)),
        Err(_) => {
            // SAFETY: `new_pinned` failed before taking ownership of `deleter_ctx`; reclaim and
            // free the host allocation immediately to avoid leaking.
            unsafe { cuda_pinned_deleter(deleter_ctx) };
            None
        }
    }
}

/// Attempts to allocate `byte_len` zero-initialized bytes of CUDA driver-pinned host memory via
/// `cuMemAllocHost_v2`, wrapped in a [`PooledCpuBuffer`] whose destructor invokes `cuMemFreeHost`.
///
/// Returns `None` cleanly when `byte_len == 0` or no live CUDA driver/device is present.
pub fn try_alloc_cuda_pinned_host_zeroed(byte_len: usize) -> Option<PooledCpuBuffer> {
    if byte_len == 0 {
        return None;
    }
    let handle = live_pinned_handle()?;
    let driver = Arc::clone(&handle.driver);
    alloc_pinned_via_driver(&driver, Some(handle), byte_len, None)
}

/// Attempts to allocate CUDA driver-pinned host memory via `cuMemAllocHost_v2` initialized from
/// `bytes`, wrapped in a [`PooledCpuBuffer`] whose destructor invokes `cuMemFreeHost`.
///
/// Returns `None` cleanly when `bytes.is_empty()` or no live CUDA driver/device is present.
pub fn try_alloc_cuda_pinned_host(bytes: &[u8]) -> Option<PooledCpuBuffer> {
    if bytes.is_empty() {
        return None;
    }
    let handle = live_pinned_handle()?;
    let driver = Arc::clone(&handle.driver);
    alloc_pinned_via_driver(&driver, Some(handle), bytes.len(), Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::pool::mock_vram::{
        mock_driver, mock_driver_with_async, EVENT_CREATE_CALLS, EVENT_DESTROY_CALLS,
        EVENT_ELAPSED_CALLS, EVENT_RECORD_CALLS, GRAPH_BEGIN_CALLS, GRAPH_DESTROY_CALLS,
        GRAPH_END_CALLS, GRAPH_EXEC_DESTROY_CALLS, GRAPH_INSTANTIATE_CALLS, GRAPH_LAUNCH_CALLS,
        MOCK_ASYNC_TEST_LOCK, PINNED_ALLOC_CALLS, PINNED_FREE_CALLS, STREAM_DESTROY_CALLS,
        STREAM_PRIORITY_CREATE_CALLS, STREAM_WAIT_EVENT_CALLS,
    };

    const SW_ORD: usize = usize::MAX - 2;

    #[test]
    fn software_stream_tls_restore_and_isolation() {
        let def0 = current_cuda_stream(SW_ORD);
        assert!(def0.is_default());
        assert_eq!(def0.stream_id(), 0);
        assert_eq!(def0.ordinal(), SW_ORD);
        assert_eq!(def0.priority(), 0);

        let s1 = CudaStream::new(SW_ORD, -1).expect("new stream s1");
        let s2 = CudaStream::new(SW_ORD, 0).expect("new stream s2");
        assert!(!s1.is_default());
        assert_ne!(s1.stream_id(), 0);
        assert_ne!(s1.stream_id(), s2.stream_id());
        assert_eq!(s1.priority(), -1);
        assert!(s1.query().expect("query"));
        s1.synchronize().expect("sync");
        s1.wait_stream(&s2).expect("wait_stream");

        let prev = set_current_cuda_stream(s1.clone());
        assert_eq!(prev, def0);
        assert_eq!(current_cuda_stream(SW_ORD), s1);
        // Ordinal SW_ORD + 1 remains independent on default stream.
        assert!(current_cuda_stream(SW_ORD + 1).is_default());

        // Worker thread sees its own default stream.
        let worker_default = std::thread::spawn(|| current_cuda_stream(SW_ORD).is_default())
            .join()
            .expect("join worker");
        assert!(worker_default);

        let restored = set_current_cuda_stream(prev);
        assert_eq!(restored, s1);
        assert_eq!(current_cuda_stream(SW_ORD), def0);
    }

    #[test]
    fn software_event_recording_query_and_timing_validation() {
        let start = CudaEvent::new(SW_ORD, true).expect("start event");
        let end = CudaEvent::new(SW_ORD, true).expect("end event");
        let no_timing = CudaEvent::new(SW_ORD, false).expect("no-timing event");

        assert!(start.enable_timing());
        assert!(!no_timing.enable_timing());
        assert_ne!(start.event_id(), end.event_id());
        // Unrecorded events query as true (PyTorch semantics).
        assert!(start.query().expect("unrecorded query"));

        // Unrecorded events fail elapsed_time cleanly.
        assert!(matches!(
            start.elapsed_time(&end),
            Err(FireError::InvalidArgument(ref m)) if m == "Event has not been recorded"
        ));

        // Timing-disabled events fail elapsed_time cleanly.
        no_timing.record(None).expect("record no_timing");
        start.record(None).expect("record start");
        assert!(matches!(
            no_timing.elapsed_time(&start),
            Err(FireError::InvalidArgument(ref m)) if m == "Event timing is not enabled"
        ));

        std::thread::sleep(std::time::Duration::from_millis(2));
        end.record(None).expect("record end");
        assert!(end.query().expect("recorded query"));
        end.synchronize().expect("sync end");
        end.wait(None).expect("wait end");

        let forward_ms = start.elapsed_time(&end).expect("forward elapsed_time");
        assert!(forward_ms >= 0.0);
        let reverse_ms = end.elapsed_time(&start).expect("reverse elapsed_time");
        assert!(reverse_ms <= 0.0);
    }

    #[test]
    fn software_graph_state_machine_lifecycle() {
        let graph = CudaGraph::new(SW_ORD);
        assert_eq!(graph.ordinal(), SW_ORD);
        assert!(!graph.is_capturing());
        assert!(!graph.is_captured());
        assert_eq!(graph.replay_count(), 0);

        // Invalid transitions fail cleanly.
        assert!(matches!(
            graph.capture_end(),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(graph.replay(), Err(FireError::InvalidArgument(_))));

        let stream = CudaStream::new(SW_ORD, 0).expect("stream");
        graph.capture_begin(Some(&stream)).expect("capture_begin");
        assert!(graph.is_capturing());
        assert!(!graph.is_captured());

        // Double capture and replay while capturing fail cleanly.
        assert!(matches!(
            graph.capture_begin(Some(&stream)),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(graph.replay(), Err(FireError::InvalidArgument(_))));

        graph.capture_end().expect("capture_end");
        assert!(!graph.is_capturing());
        assert!(graph.is_captured());
        assert_eq!(graph.replay_count(), 0);

        graph.replay().expect("replay 1");
        graph.replay().expect("replay 2");
        assert_eq!(graph.replay_count(), 2);

        graph.reset();
        assert!(!graph.is_capturing());
        assert!(!graph.is_captured());
        assert_eq!(graph.replay_count(), 0);
    }

    #[test]
    fn driver_backed_stream_event_graph_and_pinned_host_lifecycle() {
        let _test_guard = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let drv = mock_driver_with_async();

        let sp_before = STREAM_PRIORITY_CREATE_CALLS.load(Ordering::Relaxed);
        let sd_before = STREAM_DESTROY_CALLS.load(Ordering::Relaxed);
        let sw_before = STREAM_WAIT_EVENT_CALLS.load(Ordering::Relaxed);
        let ec_before = EVENT_CREATE_CALLS.load(Ordering::Relaxed);
        let ed_before = EVENT_DESTROY_CALLS.load(Ordering::Relaxed);
        let er_before = EVENT_RECORD_CALLS.load(Ordering::Relaxed);
        let ee_before = EVENT_ELAPSED_CALLS.load(Ordering::Relaxed);
        let gb_before = GRAPH_BEGIN_CALLS.load(Ordering::Relaxed);
        let ge_before = GRAPH_END_CALLS.load(Ordering::Relaxed);
        let gi_before = GRAPH_INSTANTIATE_CALLS.load(Ordering::Relaxed);
        let gl_before = GRAPH_LAUNCH_CALLS.load(Ordering::Relaxed);
        let gd_before = GRAPH_DESTROY_CALLS.load(Ordering::Relaxed);
        let ged_before = GRAPH_EXEC_DESTROY_CALLS.load(Ordering::Relaxed);
        let pa_before = PINNED_ALLOC_CALLS.load(Ordering::Relaxed);
        let pf_before = PINNED_FREE_CALLS.load(Ordering::Relaxed);

        {
            let s1 = CudaStream::new_with_driver(0, -1, Arc::clone(&drv)).expect("s1");
            let s2 = CudaStream::new_with_driver(0, 0, Arc::clone(&drv)).expect("s2");
            assert!(!s1.raw_handle().is_null());

            let e1 = CudaEvent::new_with_driver(0, true, Arc::clone(&drv)).expect("e1");
            let e2 = CudaEvent::new_with_driver(0, true, Arc::clone(&drv)).expect("e2");
            let e1_ret = s1.record_event(Some(&e1)).expect("record e1");
            assert_eq!(e1_ret, e1);
            s2.wait_event(&e1).expect("wait_event");
            e2.record(Some(&s2)).expect("record e2");
            let elapsed = e1.elapsed_time(&e2).expect("driver elapsed_time");
            assert!((elapsed - 1.25).abs() < 1e-6);

            let graph = CudaGraph::new_with_driver(0, Arc::clone(&drv));
            // Explicit default stream 0 must be rejected on driver-backed graphs.
            let default_s = CudaStream::default_for(0);
            assert!(matches!(
                graph.capture_begin(Some(&default_s)),
                Err(FireError::InvalidArgument(_))
            ));
            graph.capture_begin(Some(&s1)).expect("graph begin");
            graph.capture_end().expect("graph end");
            graph.replay().expect("graph replay");
            assert_eq!(graph.replay_count(), 1);
            graph.reset();

            let pinned_zero =
                alloc_pinned_via_driver(&drv, None, 128, None).expect("pinned zeroed");
            assert!(pinned_zero.is_pinned());
            assert!(pinned_zero.is_external());
            assert_eq!(pinned_zero.len(), 128);
            assert!(pinned_zero.as_slice().iter().all(|&b| b == 0));

            let src_bytes = [10u8, 20, 30, 40, 50];
            let pinned_copy =
                alloc_pinned_via_driver(&drv, None, src_bytes.len(), Some(&src_bytes))
                    .expect("pinned copy");
            assert!(pinned_copy.is_pinned());
            assert_eq!(pinned_copy.as_slice(), &src_bytes);
        }

        // Zero-length or missing-symbol pinned allocation cleanly returns None.
        assert!(alloc_pinned_via_driver(&drv, None, 0, None).is_none());
        let no_async = mock_driver();
        assert!(alloc_pinned_via_driver(&no_async, None, 64, None).is_none());
        assert!(try_alloc_cuda_pinned_host_zeroed(0).is_none());
        assert!(try_alloc_cuda_pinned_host(&[]).is_none());

        assert_eq!(
            STREAM_PRIORITY_CREATE_CALLS.load(Ordering::Relaxed),
            sp_before + 2
        );
        assert_eq!(STREAM_DESTROY_CALLS.load(Ordering::Relaxed), sd_before + 2);
        assert_eq!(
            STREAM_WAIT_EVENT_CALLS.load(Ordering::Relaxed),
            sw_before + 1
        );
        assert_eq!(EVENT_CREATE_CALLS.load(Ordering::Relaxed), ec_before + 2);
        assert_eq!(EVENT_DESTROY_CALLS.load(Ordering::Relaxed), ed_before + 2);
        assert_eq!(EVENT_RECORD_CALLS.load(Ordering::Relaxed), er_before + 2);
        assert_eq!(EVENT_ELAPSED_CALLS.load(Ordering::Relaxed), ee_before + 1);
        assert_eq!(GRAPH_BEGIN_CALLS.load(Ordering::Relaxed), gb_before + 1);
        assert_eq!(GRAPH_END_CALLS.load(Ordering::Relaxed), ge_before + 1);
        assert_eq!(
            GRAPH_INSTANTIATE_CALLS.load(Ordering::Relaxed),
            gi_before + 1
        );
        assert_eq!(GRAPH_LAUNCH_CALLS.load(Ordering::Relaxed), gl_before + 1);
        assert_eq!(GRAPH_DESTROY_CALLS.load(Ordering::Relaxed), gd_before + 1);
        assert_eq!(
            GRAPH_EXEC_DESTROY_CALLS.load(Ordering::Relaxed),
            ged_before + 1
        );
        assert_eq!(PINNED_ALLOC_CALLS.load(Ordering::Relaxed), pa_before + 2);
        assert_eq!(PINNED_FREE_CALLS.load(Ordering::Relaxed), pf_before + 2);
    }

    #[test]
    fn graph_capture_flag_tls_auto_install_and_ordinal_validation() {
        let _test_guard = MOCK_ASYNC_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let drv = mock_driver_with_async();
        let is_bad_arg = |r: FireResult<()>| matches!(r, Err(FireError::InvalidArgument(_)));
        let is_dev_mis = |r: FireResult<()>| matches!(r, Err(FireError::DeviceMismatch(_)));

        // Cross-ordinal validation on `CudaEvent::record` and `CudaGraph::capture_begin`.
        let ev0 = CudaEvent::new_with_driver(0, false, Arc::clone(&drv)).expect("ev0");
        let st1 = CudaStream::new_with_driver(1, 0, Arc::clone(&drv)).expect("st1");
        let graph0 = CudaGraph::new_with_driver(0, Arc::clone(&drv));
        assert!(is_dev_mis(ev0.record(Some(&st1))));
        assert!(is_dev_mis(graph0.capture_begin(Some(&st1))));

        // Default stream wait_event on matching ordinal works cleanly; cross-ordinal rejects.
        let sw_before = STREAM_WAIT_EVENT_CALLS.load(Ordering::Relaxed);
        CudaStream::default_for(0)
            .wait_event(&ev0)
            .expect("default stream wait_event");
        assert_eq!(
            STREAM_WAIT_EVENT_CALLS.load(Ordering::Relaxed),
            sw_before + 1
        );
        assert!(is_dev_mis(CudaStream::default_for(1).wait_event(&ev0)));

        // Distinct mock drivers cannot mix across wait_event, record, elapsed_time, or capture.
        let drv2 = mock_driver_with_async();
        let st0 = CudaStream::new_with_driver(0, 0, Arc::clone(&drv)).expect("st0");
        let st0_b = CudaStream::new_with_driver(0, 0, Arc::clone(&drv2)).expect("st0_b");
        let ev_a = CudaEvent::new_with_driver(0, true, Arc::clone(&drv)).expect("ev_a");
        let ev_b = CudaEvent::new_with_driver(0, true, Arc::clone(&drv2)).expect("ev_b");
        ev_a.record(None).expect("ev_a record");
        ev_b.record(None).expect("ev_b record");
        assert!(is_bad_arg(st0.wait_event(&ev_b)));
        assert!(is_bad_arg(ev_b.record(Some(&st0))));
        assert!(is_bad_arg(ev_a.elapsed_time(&ev_b).map(|_| ())));
        assert!(is_bad_arg(graph0.capture_begin(Some(&st0_b))));

        // `capture_begin(None)` on default stream 0 allocates dedicated capture stream, installs
        // it into TLS with `is_capturing() == true`, and restores default stream on `capture_end`,
        // `reset`, and `Drop`.
        let prev = set_current_cuda_stream(CudaStream::default_for(0));
        assert!(current_cuda_stream(0).is_default());

        // 1) Restore on `capture_end()`.
        graph0.capture_begin(None).expect("capture_begin(None) 1");
        let cap1 = current_cuda_stream(0);
        assert!(!cap1.is_default() && !cap1.raw_handle().is_null() && cap1.is_capturing());
        graph0.capture_end().expect("capture_end 1");
        assert!(!cap1.is_capturing() && current_cuda_stream(0).is_default());

        // 2) Restore on `reset()` while actively capturing.
        graph0.capture_begin(None).expect("capture_begin(None) 2");
        let cap2 = current_cuda_stream(0);
        assert!(!cap2.is_default() && cap2.is_capturing());
        graph0.reset();
        assert!(!cap2.is_capturing() && current_cuda_stream(0).is_default());

        // 3) Restore on `Drop` while actively capturing.
        let cap3 = {
            let scoped_graph = CudaGraph::new_with_driver(0, Arc::clone(&drv));
            scoped_graph.capture_begin(None).expect("capture_begin 3");
            let cap = current_cuda_stream(0);
            assert!(!cap.is_default() && cap.is_capturing());
            cap
        };
        assert!(!cap3.is_capturing() && current_cuda_stream(0).is_default());

        let _ = set_current_cuda_stream(prev);
    }
}
