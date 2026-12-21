//! Backend profiler hooks, global execution counters, device telemetry, and cache controls.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use fire_alloc::{CpuSlabPool, MemoryStatsSnapshot};
use fire_types::{Device, FireError, FireResult};

use crate::igpu::{self, IgpuContext};
use crate::{cuda, rocm};

/// Lightweight callback signature for backend profiling hooks (`op_name`, `device`, `duration_us`, `bytes`).
pub type ProfilerHookFn = Arc<dyn Fn(&str, Device, u64, usize) + Send + Sync>;

pub(crate) static PROFILER_ACTIVE: AtomicBool = AtomicBool::new(false);
static PROFILER_HOOK: OnceLock<RwLock<Option<ProfilerHookFn>>> = OnceLock::new();

/// Installs or clears the global backend profiler hook (zero overhead when inactive).
pub fn set_profiler_hook(hook: Option<ProfilerHookFn>) {
    let cell = PROFILER_HOOK.get_or_init(|| RwLock::new(None));
    let active = hook.is_some();
    let prev = {
        let mut guard = cell.write().unwrap_or_else(|e| e.into_inner());
        let prev = std::mem::replace(&mut *guard, hook);
        PROFILER_ACTIVE.store(active, Ordering::Release);
        prev
    };
    drop(prev);
}

/// Emits a backend profiling event if a profiler session is currently active.
#[inline]
pub fn emit_profiler_event(op_name: &str, device: Device, duration_us: u64, bytes: usize) {
    if !PROFILER_ACTIVE.load(Ordering::Acquire) {
        return;
    }
    if let Some(cell) = PROFILER_HOOK.get() {
        let cb = cell.read().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some(f) = cb {
            f(op_name, device, duration_us, bytes);
        }
    }
}

/// Global execution telemetry counters tracking real backend dispatch and OpenCL compilation.
#[derive(Debug, Clone, Default)]
pub struct BackendExecutionStats {
    pub cpu_ops: u64,
    pub igpu_ops: u64,
    pub cuda_ops: u64,
    pub rocm_ops: u64,
    pub meta_ops: u64,
    pub cpu_fallback_ops: u64,
    pub last_kernel_compile_us: u64,
    pub last_kernel_cache_hit: bool,
}

static CPU_OPS: AtomicU64 = AtomicU64::new(0);
static IGPU_OPS: AtomicU64 = AtomicU64::new(0);
static CUDA_OPS: AtomicU64 = AtomicU64::new(0);
static ROCM_OPS: AtomicU64 = AtomicU64::new(0);
static META_OPS: AtomicU64 = AtomicU64::new(0);
static CPU_FALLBACK_OPS: AtomicU64 = AtomicU64::new(0);
static LAST_KERNEL_COMPILE_US: AtomicU64 = AtomicU64::new(0);
static LAST_KERNEL_CACHE_HIT: AtomicBool = AtomicBool::new(false);

static CPU_POOL: OnceLock<Arc<CpuSlabPool>> = OnceLock::new();
static IGPU_CTX: OnceLock<Option<Arc<IgpuContext>>> = OnceLock::new();

#[inline]
pub(crate) fn cpu_pool() -> &'static Arc<CpuSlabPool> {
    CPU_POOL.get_or_init(CpuSlabPool::new)
}

fn igpu_ctx() -> Option<&'static Arc<IgpuContext>> {
    IGPU_CTX
        .get_or_init(|| IgpuContext::try_new().ok())
        .as_ref()
}

pub(crate) fn require_igpu() -> FireResult<&'static Arc<IgpuContext>> {
    igpu_ctx().ok_or_else(|| {
        FireError::BackendUnavailable("OpenCL iGPU backend is not available on this host".into())
    })
}

pub(crate) fn unsupported_device_err(device: Device) -> FireError {
    FireError::BackendUnavailable(format!(
        "Backend for device '{device}' is not available in this build"
    ))
}

#[inline]
pub(crate) fn record_cpu_op() {
    CPU_OPS.fetch_add(1, Ordering::Relaxed);
    emit_profiler_event("cpu_op", Device::Cpu, 0, 0);
}

#[inline]
pub(crate) fn record_igpu_op(compile_us: u64, cache_hit: bool) {
    IGPU_OPS.fetch_add(1, Ordering::Relaxed);
    record_kernel_compile(compile_us, cache_hit);
    emit_profiler_event("igpu_op", Device::Igpu, compile_us, 0);
}

#[inline]
pub(crate) fn record_cuda_op(ordinal: usize) {
    CUDA_OPS.fetch_add(1, Ordering::Relaxed);
    emit_profiler_event("cuda_op", Device::Cuda(ordinal), 0, 0);
}

#[inline]
pub(crate) fn record_rocm_op(ordinal: usize) {
    ROCM_OPS.fetch_add(1, Ordering::Relaxed);
    emit_profiler_event("rocm_op", Device::Rocm(ordinal), 0, 0);
}

#[inline]
pub(crate) fn record_kernel_compile(compile_us: u64, cache_hit: bool) {
    LAST_KERNEL_COMPILE_US.store(compile_us, Ordering::Relaxed);
    LAST_KERNEL_CACHE_HIT.store(cache_hit, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_meta_op() {
    META_OPS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub(crate) fn record_fallback_op() {
    CPU_FALLBACK_OPS.fetch_add(1, Ordering::Relaxed);
}

/// Explicitly records an accelerator-to-CPU host fallback executed by upper crates
/// (`fire-tensor` autograd/in-place/cast or `fire-optim`) so CPU fallbacks are never hidden.
#[inline]
pub fn record_cpu_fallback_op() {
    record_fallback_op();
}

/// Returns a snapshot of global backend dispatch and OpenCL compilation counters.
pub fn execution_stats() -> BackendExecutionStats {
    BackendExecutionStats {
        cpu_ops: CPU_OPS.load(Ordering::Relaxed),
        igpu_ops: IGPU_OPS.load(Ordering::Relaxed),
        cuda_ops: CUDA_OPS.load(Ordering::Relaxed),
        rocm_ops: ROCM_OPS.load(Ordering::Relaxed),
        meta_ops: META_OPS.load(Ordering::Relaxed),
        cpu_fallback_ops: CPU_FALLBACK_OPS.load(Ordering::Relaxed),
        last_kernel_compile_us: LAST_KERNEL_COMPILE_US.load(Ordering::Relaxed),
        last_kernel_cache_hit: LAST_KERNEL_CACHE_HIT.load(Ordering::Relaxed),
    }
}

/// Resets all global execution telemetry counters to zero.
pub fn reset_execution_stats() {
    CPU_OPS.store(0, Ordering::Relaxed);
    IGPU_OPS.store(0, Ordering::Relaxed);
    CUDA_OPS.store(0, Ordering::Relaxed);
    ROCM_OPS.store(0, Ordering::Relaxed);
    META_OPS.store(0, Ordering::Relaxed);
    CPU_FALLBACK_OPS.store(0, Ordering::Relaxed);
    LAST_KERNEL_COMPILE_US.store(0, Ordering::Relaxed);
    LAST_KERNEL_CACHE_HIT.store(false, Ordering::Relaxed);
}

/// Returns `true` if a live OpenCL iGPU device was discovered and initialized.
pub fn igpu_is_available() -> bool {
    igpu_ctx().is_some()
}

/// Returns a human-readable device name string for telemetry and diagnostics.
pub fn device_name(device: Device) -> String {
    match device {
        Device::Cpu => String::from("CPU (64B-aligned slab pool)"),
        Device::Igpu => match igpu_ctx() {
            Some(ctx) => ctx.device_name().to_string(),
            None => String::from("igpu (unavailable)"),
        },
        Device::Meta => String::from("Meta (0-byte dry-run)"),
        Device::Cuda(i) => cuda::cuda_device_name(i),
        Device::Rocm(i) => rocm::rocm_device_name(i),
    }
}

/// Returns allocator telemetry for `device` (`Cpu`, `Igpu`, `Cuda`, `Rocm` tracked independently).
pub fn memory_stats(device: Device) -> MemoryStatsSnapshot {
    match device {
        Device::Cpu => cpu_pool().stats(),
        Device::Igpu => match IGPU_CTX.get().and_then(Option::as_ref) {
            Some(ctx) => ctx.memory_stats(),
            None => MemoryStatsSnapshot::default(),
        },
        Device::Cuda(ord) => cuda::existing_cuda_context(ord)
            .map(|ctx| ctx.memory_stats())
            .unwrap_or_default(),
        Device::Rocm(ord) => rocm::existing_rocm_context(ord)
            .map(|ctx| ctx.memory_stats())
            .unwrap_or_default(),
        Device::Meta => MemoryStatsSnapshot::default(),
    }
}

/// Resets the peak active byte high-water mark for `device`.
pub fn reset_peak_memory(device: Device) {
    match device {
        Device::Cpu => cpu_pool().reset_peak(),
        Device::Igpu => {
            if let Some(ctx) = IGPU_CTX.get().and_then(Option::as_ref) {
                ctx.reset_peak_memory();
            }
        }
        Device::Cuda(ord) => {
            if let Some(ctx) = cuda::existing_cuda_context(ord) {
                ctx.reset_peak_memory();
            }
        }
        Device::Rocm(ord) => {
            if let Some(ctx) = rocm::existing_rocm_context(ord) {
                ctx.reset_peak_memory();
            }
        }
        Device::Meta => {}
    }
}

/// Releases all idle cached slab buffers for `device`.
pub fn empty_cache(device: Device) {
    match device {
        Device::Cpu => cpu_pool().empty_cache(),
        Device::Igpu => {
            if let Some(ctx) = IGPU_CTX.get().and_then(Option::as_ref) {
                ctx.empty_cache();
            }
        }
        Device::Cuda(ord) => {
            if let Some(ctx) = cuda::existing_cuda_context(ord) {
                ctx.empty_cache();
            }
        }
        Device::Rocm(ord) => {
            if let Some(ctx) = rocm::existing_rocm_context(ord) {
                ctx.empty_cache();
            }
        }
        Device::Meta => {}
    }
}

/// Clears in-memory and on-disk compiled kernel caches across OpenCL, CUDA PTX, and ROCm HSACO.
pub fn clear_kernel_cache() {
    if let Some(ctx) = IGPU_CTX.get().and_then(Option::as_ref) {
        ctx.clear_kernel_cache();
    } else {
        igpu::cache::clear_disk_cache_dir();
    }
    let cuda_ctxs = cuda::existing_cuda_contexts();
    if cuda_ctxs.is_empty() {
        cuda::nvrtc::clear_disk_cache_dir();
    } else {
        for ctx in cuda_ctxs {
            ctx.clear_kernel_cache();
        }
    }
    let rocm_ctxs = rocm::existing_rocm_contexts();
    if rocm_ctxs.is_empty() {
        rocm::hiprtc::clear_disk_cache_dir();
    } else {
        for ctx in rocm_ctxs {
            ctx.clear_kernel_cache();
        }
    }
}

/// Synchronizes all pending commands on `device` (`clFinish`/`cuStreamSynchronize`/`hipStreamSynchronize`, no-op on `Cpu`/`Meta`).
pub fn synchronize(device: Device) -> FireResult<()> {
    match device {
        Device::Cpu | Device::Meta => Ok(()),
        Device::Igpu => require_igpu()?.synchronize(),
        Device::Cuda(ord) => cuda::cuda_context_for_ordinal(ord)?.synchronize(),
        Device::Rocm(ord) => rocm::rocm_context_for_ordinal(ord)?.synchronize(),
    }
}
