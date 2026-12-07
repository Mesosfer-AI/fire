//! Thread-safe hierarchical profiler and Chrome Trace Event JSON exporter (`torch.profiler` equivalent).
//!
//! Integrates directly with `fire_backend::set_profiler_hook` for zero-overhead backend kernel
//! timing and `fire_backend::memory_stats` for slab allocator memory-delta tracking.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use fire_types::{Device, FireError, FireResult};
use serde_json::{Map, Value};

/// Bounded per-session event capacity to guarantee bounded memory usage during long runs.
const MAX_SESSION_EVENTS: usize = 500_000;

/// Compute activity domains selectable in [`ProfilerConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProfilerActivity {
    /// Host CPU ops, user scopes, and Meta dry-run ops.
    Cpu,
    /// Accelerator device ops (OpenCL iGPU, CUDA, ROCm).
    Device,
}

/// Step-level profiler state transitions matching `torch.profiler.ProfilerAction`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ProfilerAction {
    /// Do not profile this step.
    None,
    /// Warm up profiler state without recording trace output.
    Warmup,
    /// Record events for this step.
    Record,
    /// Record events for this step and flush/save the trace at step end.
    RecordAndSave,
}

impl ProfilerAction {
    /// Returns the PyTorch enum variant name (`"NONE"`, `"WARMUP"`, `"RECORD"`, `"RECORD_AND_SAVE"`).
    #[inline]
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "NONE",
            Self::Warmup => "WARMUP",
            Self::Record => "RECORD",
            Self::RecordAndSave => "RECORD_AND_SAVE",
        }
    }
}

/// Step-to-[`ProfilerAction`] state machine matching `torch.profiler.schedule`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfilerSchedule {
    wait: usize,
    warmup: usize,
    active: usize,
    repeat: usize,
    skip_first: usize,
    cycle_len: usize,
}

impl ProfilerSchedule {
    /// Creates a validated profiler schedule matching
    /// `torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first)`.
    pub fn new(
        wait: usize,
        warmup: usize,
        active: usize,
        repeat: usize,
        skip_first: usize,
    ) -> FireResult<Self> {
        if active == 0 {
            return Err(FireError::InvalidArgument(
                "ProfilerSchedule: active must be >= 1, got 0".into(),
            ));
        }
        let cycle_len = wait
            .checked_add(warmup)
            .and_then(|s| s.checked_add(active))
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "ProfilerSchedule: wait + warmup + active overflows usize".into(),
                )
            })?;
        Ok(Self {
            wait,
            warmup,
            active,
            repeat,
            skip_first,
            cycle_len,
        })
    }

    #[inline]
    pub fn wait(&self) -> usize {
        self.wait
    }

    #[inline]
    pub fn warmup(&self) -> usize {
        self.warmup
    }

    #[inline]
    pub fn active(&self) -> usize {
        self.active
    }

    #[inline]
    pub fn repeat(&self) -> usize {
        self.repeat
    }

    #[inline]
    pub fn skip_first(&self) -> usize {
        self.skip_first
    }

    /// Returns the [`ProfilerAction`] for zero-based `step`, matching PyTorch's schedule state machine.
    pub fn action(&self, step: usize) -> ProfilerAction {
        if step < self.skip_first {
            return ProfilerAction::None;
        }
        let adj = step - self.skip_first;
        if self.repeat > 0 && adj / self.cycle_len >= self.repeat {
            return ProfilerAction::None;
        }
        let mod_step = adj % self.cycle_len;
        if mod_step < self.wait {
            ProfilerAction::None
        } else if mod_step < self.wait + self.warmup {
            ProfilerAction::Warmup
        } else if mod_step < self.cycle_len - 1 {
            ProfilerAction::Record
        } else {
            ProfilerAction::RecordAndSave
        }
    }
}

/// Configuration options for [`ProfileSession::start`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfilerConfig {
    /// Enabled activity domains (must be non-empty).
    pub activities: Vec<ProfilerActivity>,
    /// Whether to record input tensor shapes on instrumented scopes.
    pub record_shapes: bool,
    /// Whether to capture slab-pool memory byte deltas (`fire_backend::memory_stats`).
    pub profile_memory: bool,
    /// Whether to capture logical hierarchical scope call stacks on events.
    pub with_stack: bool,
}

impl Default for ProfilerConfig {
    fn default() -> Self {
        Self {
            activities: vec![ProfilerActivity::Cpu, ProfilerActivity::Device],
            record_shapes: false,
            profile_memory: false,
            with_stack: false,
        }
    }
}

impl ProfilerConfig {
    /// Returns a default configuration with CPU and Device activities enabled.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the profiled activity list.
    pub fn with_activities(mut self, activities: Vec<ProfilerActivity>) -> Self {
        self.activities = activities;
        self
    }

    /// Enables or disables input shape recording.
    pub fn with_record_shapes(mut self, enabled: bool) -> Self {
        self.record_shapes = enabled;
        self
    }

    /// Enables or disables allocator memory-delta tracking.
    pub fn with_profile_memory(mut self, enabled: bool) -> Self {
        self.profile_memory = enabled;
        self
    }

    /// Enables or disables hierarchical scope stack capture.
    pub fn with_stack(mut self, enabled: bool) -> Self {
        self.with_stack = enabled;
        self
    }

    #[inline]
    fn tracks_device(&self, device: Device) -> bool {
        match device {
            Device::Cpu | Device::Meta => self.activities.contains(&ProfilerActivity::Cpu),
            Device::Igpu | Device::Cuda(_) | Device::Rocm(_) => {
                self.activities.contains(&ProfilerActivity::Device)
            }
        }
    }
}

/// Single captured timing and memory profiling event.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileEvent {
    pub name: String,
    pub category: String,
    pub device: Device,
    pub start_us: u64,
    pub duration_us: u64,
    pub thread_id: u64,
    pub input_shapes: Vec<Vec<usize>>,
    pub memory_bytes_delta: i64,
}

/// Aggregated per-operator profile statistics returned by [`ProfileSession::key_averages`].
#[derive(Debug, Clone, PartialEq)]
pub struct OpProfileRow {
    pub name: String,
    pub calls: usize,
    pub total_us: u64,
    pub avg_us: f64,
    pub max_us: u64,
    pub memory_bytes_delta: i64,
}

struct RecordedEntry {
    event: ProfileEvent,
    stack: Vec<String>,
}

struct SessionState {
    id: u64,
    config: ProfilerConfig,
    origin: Instant,
    active: AtomicBool,
    entries: Mutex<Vec<RecordedEntry>>,
}

impl SessionState {
    fn new(id: u64, config: ProfilerConfig) -> Self {
        Self {
            id,
            config,
            origin: Instant::now(),
            active: AtomicBool::new(true),
            entries: Mutex::new(Vec::new()),
        }
    }

    fn elapsed_us(&self) -> u64 {
        let micros = self.origin.elapsed().as_micros();
        u64::try_from(micros).unwrap_or(u64::MAX)
    }

    fn push_entry(&self, event: ProfileEvent, stack: Vec<String>) {
        if !self.active.load(Ordering::Acquire) {
            return;
        }
        if let Ok(mut guard) = self.entries.lock() {
            if guard.len() < MAX_SESSION_EVENTS {
                guard.push(RecordedEntry { event, stack });
            }
        }
    }
}

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_THREAD_ID: AtomicU64 = AtomicU64::new(1);
static GLOBAL_SESSIONS: OnceLock<Mutex<Vec<Arc<SessionState>>>> = OnceLock::new();

thread_local! {
    static THREAD_NUM_ID: u64 = NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed);
    static TLS_SESSIONS: RefCell<Vec<Arc<SessionState>>> = const { RefCell::new(Vec::new()) };
    static TLS_SCOPE_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn current_thread_id() -> u64 {
    THREAD_NUM_ID.try_with(|&id| id).unwrap_or(0)
}

#[inline]
fn current_scope_stack() -> Vec<String> {
    TLS_SCOPE_STACK
        .try_with(|s| s.borrow().clone())
        .unwrap_or_default()
}

#[inline]
fn global_sessions() -> &'static Mutex<Vec<Arc<SessionState>>> {
    GLOBAL_SESSIONS.get_or_init(|| Mutex::new(Vec::new()))
}

fn current_active_session() -> Option<Arc<SessionState>> {
    let tls = TLS_SESSIONS
        .try_with(|stack| {
            stack
                .borrow()
                .iter()
                .rev()
                .find(|s| s.active.load(Ordering::Acquire))
                .cloned()
        })
        .ok()
        .flatten();
    if tls.is_some() {
        return tls;
    }
    global_sessions().lock().ok().and_then(|g| {
        g.iter()
            .rev()
            .find(|s| s.active.load(Ordering::Acquire))
            .cloned()
    })
}

#[inline]
fn active_memory_bytes(device: Device) -> usize {
    fire_backend::memory_stats(device).active_bytes
}

#[inline]
fn saturating_bytes_delta(start: usize, end: usize) -> i64 {
    let diff = end as i128 - start as i128;
    diff.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

fn dispatch_backend_event(op_name: &str, device: Device, duration_us: u64, bytes: usize) {
    let Some(state) = current_active_session() else {
        return;
    };
    if !state.config.tracks_device(device) {
        return;
    }
    let end_us = state.elapsed_us();
    let start_us = end_us.saturating_sub(duration_us);
    let category = match device {
        Device::Cpu | Device::Meta => "cpu_op",
        Device::Igpu | Device::Cuda(_) | Device::Rocm(_) => "device_op",
    };
    let memory_bytes_delta = if state.config.profile_memory {
        i64::try_from(bytes).unwrap_or(i64::MAX)
    } else {
        0
    };
    let stack = if state.config.with_stack {
        current_scope_stack()
    } else {
        Vec::new()
    };
    state.push_entry(
        ProfileEvent {
            name: op_name.to_string(),
            category: category.to_string(),
            device,
            start_us,
            duration_us,
            thread_id: current_thread_id(),
            input_shapes: Vec::new(),
            memory_bytes_delta,
        },
        stack,
    );
}

fn unregister_session(session_id: u64) {
    let _ = TLS_SESSIONS.try_with(|stack| {
        if let Ok(mut guard) = stack.try_borrow_mut() {
            guard.retain(|s| s.id != session_id);
        }
    });
    if let Ok(mut guard) = global_sessions().lock() {
        guard.retain(|s| s.id != session_id && s.active.load(Ordering::Acquire));
        if guard.is_empty() {
            fire_backend::set_profiler_hook(None);
        }
    }
}

/// Active profiling session that captures backend ops and hierarchical [`record_function`] scopes.
///
/// Automatically restores or clears the global `fire_backend` profiler hook when [`Self::stop`]
/// is called or when the session is dropped (even across nested or out-of-order lifetimes).
pub struct ProfileSession {
    state: Arc<SessionState>,
}

impl std::fmt::Debug for ProfileSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProfileSession")
            .field("id", &self.state.id)
            .field("active", &self.is_active())
            .field("config", &self.state.config)
            .finish()
    }
}

impl ProfileSession {
    /// Starts a new profiling session and installs the backend profiler hook.
    pub fn start(config: ProfilerConfig) -> FireResult<Self> {
        if config.activities.is_empty() {
            return Err(FireError::InvalidArgument(
                "ProfilerConfig must enable at least one ProfilerActivity".to_string(),
            ));
        }

        let id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
        let state = Arc::new(SessionState::new(id, config));

        let _ = TLS_SESSIONS.try_with(|stack| {
            if let Ok(mut guard) = stack.try_borrow_mut() {
                guard.push(Arc::clone(&state));
            }
        });

        let mut global = global_sessions().lock().map_err(|_| {
            FireError::BackendError("Profiler session registry lock poisoned".into())
        })?;
        let was_empty = global.is_empty();
        global.push(Arc::clone(&state));
        if was_empty {
            fire_backend::set_profiler_hook(Some(Arc::new(dispatch_backend_event)));
        }
        drop(global);

        Ok(Self { state })
    }

    /// Returns `true` if this session is still actively recording events.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.state.active.load(Ordering::Acquire)
    }

    /// Returns the session configuration.
    #[inline]
    pub fn config(&self) -> &ProfilerConfig {
        &self.state.config
    }

    /// Stops recording and unregisters this session cleanly (idempotent).
    ///
    /// Captured events remain available via [`Self::events`], [`Self::key_averages`],
    /// and [`Self::export_chrome_trace_json`].
    pub fn stop(&mut self) {
        if self.state.active.swap(false, Ordering::AcqRel) {
            unregister_session(self.state.id);
        }
    }

    /// Starts an RAII hierarchical timing scope explicitly bound to this session.
    pub fn record_function(&self, name: &str) -> RecordScope {
        self.record_function_with_shapes(name, Vec::new())
    }

    /// Starts an RAII hierarchical timing scope with optional input tensor shapes bound to this session.
    pub fn record_function_with_shapes(
        &self,
        name: &str,
        input_shapes: Vec<Vec<usize>>,
    ) -> RecordScope {
        let session = self.is_active().then(|| Arc::clone(&self.state));
        RecordScope::start(session, name, input_shapes)
    }

    /// Appends a custom [`ProfileEvent`] directly to this session if still active.
    pub fn record_event(&self, event: ProfileEvent) {
        let stack = if self.state.config.with_stack {
            current_scope_stack()
        } else {
            Vec::new()
        };
        self.state.push_entry(event, stack);
    }

    /// Returns a snapshot of all events captured during this session.
    pub fn events(&self) -> Vec<ProfileEvent> {
        self.state
            .entries
            .lock()
            .map(|guard| guard.iter().map(|e| e.event.clone()).collect())
            .unwrap_or_default()
    }

    /// Aggregates events by operator/scope name, sorted descending by `total_us`.
    pub fn key_averages(&self) -> Vec<OpProfileRow> {
        struct Acc {
            calls: usize,
            total_us: u64,
            max_us: u64,
            memory_bytes_delta: i64,
        }

        let events = self.events();
        let mut by_name: HashMap<String, Acc> = HashMap::new();
        for ev in events {
            let entry = by_name.entry(ev.name).or_insert(Acc {
                calls: 0,
                total_us: 0,
                max_us: 0,
                memory_bytes_delta: 0,
            });
            entry.calls = entry.calls.saturating_add(1);
            entry.total_us = entry.total_us.saturating_add(ev.duration_us);
            entry.max_us = entry.max_us.max(ev.duration_us);
            entry.memory_bytes_delta = entry
                .memory_bytes_delta
                .saturating_add(ev.memory_bytes_delta);
        }

        let mut rows: Vec<OpProfileRow> = by_name
            .into_iter()
            .map(|(name, acc)| OpProfileRow {
                name,
                calls: acc.calls,
                total_us: acc.total_us,
                avg_us: if acc.calls == 0 {
                    0.0
                } else {
                    acc.total_us as f64 / acc.calls as f64
                },
                max_us: acc.max_us,
                memory_bytes_delta: acc.memory_bytes_delta,
            })
            .collect();

        rows.sort_by(|a, b| {
            b.total_us
                .cmp(&a.total_us)
                .then_with(|| a.name.cmp(&b.name))
        });
        rows
    }

    /// Formats [`Self::key_averages`] as a human-readable aligned ASCII report table.
    pub fn format_table(&self) -> String {
        let rows = self.key_averages();
        let name_width = rows.iter().map(|r| r.name.len()).max().unwrap_or(4).max(16);

        let mut out = String::new();
        let _ = writeln!(
            out,
            "{:<name_width$}  {:>7}  {:>11}  {:>11}  {:>11}  {:>14}",
            "Name", "Calls", "Total (us)", "Avg (us)", "Max (us)", "Mem Delta (B)"
        );
        let sep_len = name_width + 2 + 7 + 2 + 11 + 2 + 11 + 2 + 11 + 2 + 14;
        for _ in 0..sep_len {
            out.push('-');
        }
        out.push('\n');

        let mut grand_calls = 0usize;
        let mut grand_us = 0u64;
        let mut grand_mem = 0i64;
        for row in &rows {
            grand_calls = grand_calls.saturating_add(row.calls);
            grand_us = grand_us.saturating_add(row.total_us);
            grand_mem = grand_mem.saturating_add(row.memory_bytes_delta);
            let _ = writeln!(
                out,
                "{:<name_width$}  {:>7}  {:>11}  {:>11.2}  {:>11}  {:>14}",
                row.name, row.calls, row.total_us, row.avg_us, row.max_us, row.memory_bytes_delta
            );
        }
        for _ in 0..sep_len {
            out.push('-');
        }
        out.push('\n');
        let _ = writeln!(
            out,
            "{:<name_width$}  {:>7}  {:>11}  {:>11}  {:>11}  {:>14}",
            "TOTAL", grand_calls, grand_us, "-", "-", grand_mem
        );
        out
    }

    /// Serializes all captured events into standard Chrome Trace Event Format JSON
    /// (`{"traceEvents": [...]}`) compatible with Perfetto and `chrome://tracing`.
    pub fn export_chrome_trace_json(&self) -> FireResult<String> {
        let guard = self.state.entries.lock().map_err(|_| {
            FireError::BackendError("Profiler session event buffer lock poisoned".into())
        })?;

        let mut trace_events = Vec::with_capacity(guard.len());
        for entry in guard.iter() {
            let ev = &entry.event;
            let mut args = Map::new();
            args.insert("device".to_string(), Value::String(ev.device.to_string()));
            args.insert(
                "memory_bytes_delta".to_string(),
                Value::from(ev.memory_bytes_delta),
            );
            if !ev.input_shapes.is_empty() {
                let shapes_val: Vec<Value> = ev
                    .input_shapes
                    .iter()
                    .map(|shape| {
                        Value::Array(shape.iter().map(|&d| Value::from(d as u64)).collect())
                    })
                    .collect();
                args.insert("input_shapes".to_string(), Value::Array(shapes_val));
            }
            if !entry.stack.is_empty() {
                let stack_val: Vec<Value> = entry
                    .stack
                    .iter()
                    .map(|frame| Value::String(frame.clone()))
                    .collect();
                args.insert("stack".to_string(), Value::Array(stack_val));
            }

            let mut obj = Map::new();
            obj.insert("name".to_string(), Value::String(ev.name.clone()));
            obj.insert("cat".to_string(), Value::String(ev.category.clone()));
            obj.insert("ph".to_string(), Value::String("X".to_string()));
            obj.insert("ts".to_string(), Value::from(ev.start_us));
            obj.insert("dur".to_string(), Value::from(ev.duration_us));
            obj.insert("pid".to_string(), Value::from(1u64));
            obj.insert("tid".to_string(), Value::from(ev.thread_id));
            obj.insert("args".to_string(), Value::Object(args));
            trace_events.push(Value::Object(obj));
        }
        drop(guard);

        let mut root = Map::new();
        root.insert("traceEvents".to_string(), Value::Array(trace_events));
        root.insert(
            "displayTimeUnit".to_string(),
            Value::String("ms".to_string()),
        );

        serde_json::to_string_pretty(&Value::Object(root))
            .map_err(|e| FireError::IoError(format!("Failed to serialize Chrome trace JSON: {e}")))
    }

    /// Exports captured profiling events to a Chrome Trace Event Format JSON file at `path`.
    pub fn export_chrome_trace(&self, path: &Path) -> FireResult<()> {
        let json = self.export_chrome_trace_json()?;
        fs::write(path, json).map_err(|e| {
            FireError::IoError(format!(
                "Failed to write Chrome trace to '{}': {e}",
                path.display()
            ))
        })
    }
}

impl Drop for ProfileSession {
    fn drop(&mut self) {
        self.stop();
    }
}

/// RAII scope guard created by [`record_function`] or [`ProfileSession::record_function`].
///
/// Measures wall-clock duration via [`Instant`] and CPU slab-pool memory delta via
/// `fire_backend::memory_stats(Device::Cpu)`, recording a [`ProfileEvent`] on drop.
pub struct RecordScope {
    session: Option<Arc<SessionState>>,
    name: String,
    start_instant: Instant,
    start_us: u64,
    start_mem_bytes: usize,
    input_shapes: Vec<Vec<usize>>,
    stack_snapshot: Vec<String>,
    pushed_stack: bool,
}

impl RecordScope {
    fn start(
        session: Option<Arc<SessionState>>,
        name: &str,
        input_shapes: Vec<Vec<usize>>,
    ) -> Self {
        let Some(state) = session else {
            return Self {
                session: None,
                name: String::new(),
                start_instant: Instant::now(),
                start_us: 0,
                start_mem_bytes: 0,
                input_shapes: Vec::new(),
                stack_snapshot: Vec::new(),
                pushed_stack: false,
            };
        };

        if !state.config.tracks_device(Device::Cpu) {
            return Self {
                session: None,
                name: String::new(),
                start_instant: Instant::now(),
                start_us: 0,
                start_mem_bytes: 0,
                input_shapes: Vec::new(),
                stack_snapshot: Vec::new(),
                pushed_stack: false,
            };
        }

        let start_us = state.elapsed_us();
        let start_mem_bytes = if state.config.profile_memory {
            active_memory_bytes(Device::Cpu)
        } else {
            0
        };
        let shapes = if state.config.record_shapes {
            input_shapes
        } else {
            Vec::new()
        };

        let mut pushed_stack = false;
        let stack_snapshot = if state.config.with_stack {
            TLS_SCOPE_STACK
                .try_with(|s| {
                    if let Ok(mut guard) = s.try_borrow_mut() {
                        let parent = guard.clone();
                        guard.push(name.to_string());
                        pushed_stack = true;
                        parent
                    } else {
                        Vec::new()
                    }
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        Self {
            session: Some(state),
            name: name.to_string(),
            start_instant: Instant::now(),
            start_us,
            start_mem_bytes,
            input_shapes: shapes,
            stack_snapshot,
            pushed_stack,
        }
    }
}

impl Drop for RecordScope {
    fn drop(&mut self) {
        if self.pushed_stack {
            let _ = TLS_SCOPE_STACK.try_with(|s| {
                if let Ok(mut guard) = s.try_borrow_mut() {
                    let _ = guard.pop();
                }
            });
        }
        let Some(state) = self.session.take() else {
            return;
        };
        let duration_us =
            u64::try_from(self.start_instant.elapsed().as_micros()).unwrap_or(u64::MAX);
        let memory_bytes_delta = if state.config.profile_memory {
            let end_mem = active_memory_bytes(Device::Cpu);
            saturating_bytes_delta(self.start_mem_bytes, end_mem)
        } else {
            0
        };
        let event = ProfileEvent {
            name: std::mem::take(&mut self.name),
            category: "user_annotation".to_string(),
            device: Device::Cpu,
            start_us: self.start_us,
            duration_us,
            thread_id: current_thread_id(),
            input_shapes: std::mem::take(&mut self.input_shapes),
            memory_bytes_delta,
        };
        let stack = std::mem::take(&mut self.stack_snapshot);
        state.push_entry(event, stack);
    }
}

/// Starts a thread-local / session-aware RAII profiler scope (`torch.profiler.record_function`).
///
/// Becomes a near-zero-cost no-op when no [`ProfileSession`] is active.
pub fn record_function(name: &str) -> RecordScope {
    RecordScope::start(current_active_session(), name, Vec::new())
}

/// Starts a session-aware RAII profiler scope recording optional input tensor shapes.
pub fn record_function_with_shapes(name: &str, input_shapes: Vec<Vec<usize>>) -> RecordScope {
    RecordScope::start(current_active_session(), name, input_shapes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_tensor::Tensor;
    use fire_types::DType;

    #[test]
    fn profile_session_captures_scopes_backend_ops_and_chrome_trace_json() {
        let cfg = ProfilerConfig::default()
            .with_record_shapes(true)
            .with_profile_memory(true)
            .with_stack(true);
        let mut session = ProfileSession::start(cfg).expect("start profiler session");

        let kept: Tensor;
        {
            let _outer = record_function("forward_pass");
            let a = Tensor::ones(&[32, 32], DType::F32, Device::Cpu).expect("a");
            let b = Tensor::ones(&[32, 32], DType::F32, Device::Cpu).expect("b");
            {
                let _inner =
                    record_function_with_shapes("linear_matmul", vec![vec![32, 32], vec![32, 32]]);
                kept = a.matmul(&b).expect("matmul");
            }
        }
        assert_eq!(kept.dims(), &[32, 32]);
        session.stop();
        assert!(!session.is_active());

        let events = session.events();
        assert!(events
            .iter()
            .any(|e| e.name == "forward_pass" && e.category == "user_annotation"));
        let matmul_scope = events
            .iter()
            .find(|e| e.name == "linear_matmul")
            .expect("linear_matmul scope present");
        assert_eq!(matmul_scope.input_shapes, vec![vec![32, 32], vec![32, 32]]);
        assert!(matmul_scope.memory_bytes_delta > 0);
        assert!(events.iter().any(|e| e.category == "cpu_op"));

        let averages = session.key_averages();
        assert!(!averages.is_empty());
        for pair in averages.windows(2) {
            assert!(pair[0].total_us >= pair[1].total_us);
        }

        let table = session.format_table();
        assert!(table.contains("forward_pass"));
        assert!(table.contains("linear_matmul"));
        assert!(table.contains("TOTAL"));

        let json_str = session
            .export_chrome_trace_json()
            .expect("chrome trace json");
        let parsed: Value = serde_json::from_str(&json_str).expect("valid json");
        let trace_events = parsed["traceEvents"].as_array().expect("traceEvents array");
        assert_eq!(trace_events.len(), events.len());
        for ev in trace_events {
            assert_eq!(ev["ph"], "X");
            assert_eq!(ev["pid"], 1);
            assert!(ev["ts"].is_u64());
            assert!(ev["dur"].is_u64());
            assert!(ev["tid"].is_u64());
            assert!(ev["args"].is_object());
        }

        let trace_path = std::env::temp_dir().join(format!(
            "fire_export_chrome_trace_{}.json",
            std::process::id()
        ));
        session
            .export_chrome_trace(&trace_path)
            .expect("write chrome trace file");
        let disk_str = fs::read_to_string(&trace_path).expect("read trace file");
        let disk_json: Value = serde_json::from_str(&disk_str).expect("valid disk json");
        assert_eq!(
            disk_json["traceEvents"].as_array().map(Vec::len),
            Some(events.len())
        );
        let _ = fs::remove_file(&trace_path);
    }

    #[test]
    fn nested_and_dropped_sessions_never_leave_stale_hooks() {
        {
            let outer = ProfileSession::start(ProfilerConfig::default()).expect("outer");
            {
                let _s1 = record_function("outer_before");
            }
            {
                let inner = ProfileSession::start(ProfilerConfig::default()).expect("inner");
                {
                    let _s2 = record_function("inner_scope");
                }
                assert!(inner.events().iter().any(|e| e.name == "inner_scope"));
            }
            {
                let _s3 = record_function("outer_after");
            }
            let outer_names: Vec<String> = outer.events().into_iter().map(|e| e.name).collect();
            assert!(outer_names.contains(&"outer_before".to_string()));
            assert!(outer_names.contains(&"outer_after".to_string()));
        }
        // After both sessions drop, record_function is a silent no-op and backend ops succeed cleanly.
        let _noop = record_function("outside_any_session");
        let t = Tensor::zeros(&[2, 2], DType::F32, Device::Cpu).expect("zeros");
        let _ = t.relu().expect("relu");
    }

    #[test]
    fn empty_activities_rejected() {
        let err = ProfileSession::start(ProfilerConfig::default().with_activities(Vec::new()))
            .expect_err("empty activities must fail");
        assert!(matches!(err, FireError::InvalidArgument(_)));
    }

    #[test]
    fn profiler_schedule_validation_and_pytorch_parity() {
        assert!(matches!(
            ProfilerSchedule::new(1, 1, 0, 0, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ProfilerSchedule::new(usize::MAX, 0, 1, 0, 0),
            Err(FireError::InvalidArgument(_))
        ));

        assert_eq!(ProfilerAction::None.name(), "NONE");
        assert_eq!(ProfilerAction::Warmup.name(), "WARMUP");
        assert_eq!(ProfilerAction::Record.name(), "RECORD");
        assert_eq!(ProfilerAction::RecordAndSave.name(), "RECORD_AND_SAVE");

        // (wait=0, warmup=0, active=1, repeat=0, skip_first=0) -> always RECORD_AND_SAVE.
        let s0 = ProfilerSchedule::new(0, 0, 1, 0, 0).expect("s0");
        for step in 0..6 {
            assert_eq!(s0.action(step), ProfilerAction::RecordAndSave);
        }

        // (wait=1, warmup=1, active=3, repeat=2, skip_first=0)
        let s1 = ProfilerSchedule::new(1, 1, 3, 2, 0).expect("s1");
        let seq1: Vec<&str> = (0..12).map(|step| s1.action(step).name()).collect();
        assert_eq!(
            seq1,
            vec![
                "NONE",
                "WARMUP",
                "RECORD",
                "RECORD",
                "RECORD_AND_SAVE",
                "NONE",
                "WARMUP",
                "RECORD",
                "RECORD",
                "RECORD_AND_SAVE",
                "NONE",
                "NONE",
            ]
        );

        // (wait=1, warmup=2, active=2, repeat=1, skip_first=3)
        let s2 = ProfilerSchedule::new(1, 2, 2, 1, 3).expect("s2");
        let seq2: Vec<&str> = (0..10).map(|step| s2.action(step).name()).collect();
        assert_eq!(
            seq2,
            vec![
                "NONE",
                "NONE",
                "NONE",
                "NONE",
                "WARMUP",
                "WARMUP",
                "RECORD",
                "RECORD_AND_SAVE",
                "NONE",
                "NONE",
            ]
        );

        // (wait=2, warmup=0, active=1, repeat=3, skip_first=1)
        let s3 = ProfilerSchedule::new(2, 0, 1, 3, 1).expect("s3");
        let seq3: Vec<&str> = (0..12).map(|step| s3.action(step).name()).collect();
        assert_eq!(
            seq3,
            vec![
                "NONE",
                "NONE",
                "NONE",
                "RECORD_AND_SAVE",
                "NONE",
                "NONE",
                "RECORD_AND_SAVE",
                "NONE",
                "NONE",
                "RECORD_AND_SAVE",
                "NONE",
                "NONE",
            ]
        );

        // (wait=0, warmup=2, active=3, repeat=0, skip_first=2) -> infinite repeat.
        let s4 = ProfilerSchedule::new(0, 2, 3, 0, 2).expect("s4");
        let seq4: Vec<&str> = (0..15).map(|step| s4.action(step).name()).collect();
        assert_eq!(
            seq4,
            vec![
                "NONE",
                "NONE",
                "WARMUP",
                "WARMUP",
                "RECORD",
                "RECORD",
                "RECORD_AND_SAVE",
                "WARMUP",
                "WARMUP",
                "RECORD",
                "RECORD",
                "RECORD_AND_SAVE",
                "WARMUP",
                "WARMUP",
                "RECORD",
            ]
        );
    }
}
