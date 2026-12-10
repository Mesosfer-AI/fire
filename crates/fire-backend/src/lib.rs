//! Pluggable CPU, Intel/portable OpenCL 3.0 iGPU, and zero-byte Meta compute backends for Fire.

pub mod cpu;
pub mod cuda;
pub mod dispatch_adv_quant;
pub mod dispatch_adv_vision;
pub mod dispatch_comp_special;
pub mod dispatch_comp_tensor;
pub mod dispatch_cuda_rocm;
pub mod dispatch_cuda_rocm_wave12;
pub mod dispatch_cuda_rocm_wave13;
pub mod dispatch_cuda_rocm_wave14;
pub mod dispatch_dropin;
mod dispatch_ext;
mod dispatch_hp;
pub mod dispatch_longtail;
pub mod dispatch_med;
pub mod dispatch_surface;
pub mod dispatch_wave14;
pub mod igpu;
pub mod meta;
pub mod rocm;

pub use dispatch_adv_quant::*;
pub use dispatch_adv_vision::*;
pub use dispatch_comp_special::*;
pub use dispatch_comp_tensor::*;
pub use dispatch_dropin::*;
pub use dispatch_ext::*;
pub use dispatch_hp::*;
pub use dispatch_longtail::*;
pub use dispatch_med::*;
pub use dispatch_surface::*;
pub use dispatch_wave14::*;

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

/// Lightweight callback signature for backend profiling hooks (`op_name`, `device`, `duration_us`, `bytes`).
pub type ProfilerHookFn = Arc<dyn Fn(&str, Device, u64, usize) + Send + Sync>;

static PROFILER_ACTIVE: AtomicBool = AtomicBool::new(false);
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

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

pub use cuda::async_rt::{
    current_cuda_stream, set_current_cuda_stream, CudaEvent, CudaGraph, CudaStream,
};
pub use cuda::introspect_nccl::{
    cuda_get_device_properties, cuda_get_rng_state, cuda_get_rng_state_all, cuda_initial_seed,
    cuda_manual_seed, cuda_manual_seed_all, cuda_mem_get_info, cuda_memory_stats,
    cuda_memory_summary, cuda_reset_peak_memory_stats, cuda_set_rng_state, cuda_set_rng_state_all,
    nccl_capabilities, nccl_is_available, nccl_version, nvtx_current_depth, nvtx_is_available,
    nvtx_mark, nvtx_range_pop, nvtx_range_push, CudaDeviceProperties, CudaMemoryStats,
    NcclCapabilities,
};
pub use fire_alloc::MemoryStatsSnapshot;
pub use igpu::pool::IgpuBuffer;
pub use igpu::IgpuContext;
pub use rocm::async_rt::{
    current_rocm_stream, set_current_rocm_stream, HipGraph, RocmEvent, RocmStream,
};
pub use rocm::introspect_rccl::{
    rccl_capabilities, rccl_is_available, rccl_version, rocm_get_device_properties,
    rocm_get_rng_state, rocm_get_rng_state_all, rocm_initial_seed, rocm_manual_seed,
    rocm_manual_seed_all, rocm_mem_get_info, rocm_memory_stats, rocm_memory_summary,
    rocm_reset_peak_memory_stats, rocm_set_rng_state, rocm_set_rng_state_all, roctx_current_depth,
    roctx_is_available, roctx_mark, roctx_range_pop, roctx_range_push, RcclCapabilities,
    RocmDeviceProperties, RocmMemoryStats,
};
pub use rocm::{RocmBuffer, RocmContext};

/// Elementwise unary operation codes supported across CPU, OpenCL iGPU, and Meta backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOp {
    Neg,
    Abs,
    Exp,
    Log,
    Sqrt,
    Rsqrt,
    Silu,
    Gelu,
    Relu,
    Tanh,
    Sigmoid,
    Sin,
    Cos,
    Square,
    Reciprocal,
    Asin,
    Acos,
    Atan,
    Sinh,
    Cosh,
    Erf,
    Erfc,
    Expm1,
    Log1p,
    Floor,
    Ceil,
    Round,
    Trunc,
    Sign,
    Acosh,
    Asinh,
    Atanh,
}

/// Elementwise broadcast binary operation codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Maximum,
    Minimum,
}

/// Axis reduction operation codes (`Var` uses Welford population variance with `unbiased=false`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceOp {
    Sum,
    Mean,
    Var,
    Max,
}

/// Accumulator-style instruction inside a fused pointwise chain.
#[derive(Debug, Clone, Copy)]
pub enum FusedStep {
    LoadInput(usize),
    AddConst(f32),
    MulConst(f32),
    Unary(UnaryOp),
    BinaryWithInput(BinaryOp, usize),
}

#[inline]
fn canon_f32_bits(v: f32) -> u32 {
    if v == 0.0 {
        0.0f32.to_bits()
    } else if v.is_nan() {
        f32::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

impl PartialEq for FusedStep {
    fn eq(&self, other: &Self) -> bool {
        match (*self, *other) {
            (Self::LoadInput(a), Self::LoadInput(b)) => a == b,
            (Self::AddConst(a), Self::AddConst(b)) => canon_f32_bits(a) == canon_f32_bits(b),
            (Self::MulConst(a), Self::MulConst(b)) => canon_f32_bits(a) == canon_f32_bits(b),
            (Self::Unary(a), Self::Unary(b)) => a == b,
            (Self::BinaryWithInput(op_a, ia), Self::BinaryWithInput(op_b, ib)) => {
                op_a == op_b && ia == ib
            }
            _ => false,
        }
    }
}

impl Eq for FusedStep {}

impl Hash for FusedStep {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match *self {
            Self::LoadInput(i) => i.hash(state),
            Self::AddConst(c) | Self::MulConst(c) => canon_f32_bits(c).hash(state),
            Self::Unary(op) => op.hash(state),
            Self::BinaryWithInput(op, i) => {
                op.hash(state);
                i.hash(state);
            }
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
fn cpu_pool() -> &'static Arc<CpuSlabPool> {
    CPU_POOL.get_or_init(CpuSlabPool::new)
}

fn igpu_ctx() -> Option<&'static Arc<IgpuContext>> {
    IGPU_CTX
        .get_or_init(|| IgpuContext::try_new().ok())
        .as_ref()
}

fn require_igpu() -> FireResult<&'static Arc<IgpuContext>> {
    igpu_ctx().ok_or_else(|| {
        FireError::BackendUnavailable("OpenCL iGPU backend is not available on this host".into())
    })
}

fn unsupported_device_err(device: Device) -> FireError {
    FireError::BackendUnavailable(format!(
        "Backend for device '{device}' is not available in this build"
    ))
}

#[inline]
fn record_cpu_op() {
    CPU_OPS.fetch_add(1, Ordering::Relaxed);
    emit_profiler_event("cpu_op", Device::Cpu, 0, 0);
}

#[inline]
fn record_igpu_op(compile_us: u64, cache_hit: bool) {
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
fn record_kernel_compile(compile_us: u64, cache_hit: bool) {
    LAST_KERNEL_COMPILE_US.store(compile_us, Ordering::Relaxed);
    LAST_KERNEL_CACHE_HIT.store(cache_hit, Ordering::Relaxed);
}

#[inline]
fn record_meta_op() {
    META_OPS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn record_fallback_op() {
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

/// Backing storage allocation owned by a `fire_tensor::Storage`.
#[derive(Debug)]
pub enum StorageBuffer {
    Cpu(PooledCpuBuffer),
    Igpu(IgpuBuffer),
    Cuda(cuda::CudaBuffer),
    Rocm(rocm::RocmBuffer),
    Meta { byte_len: usize },
}

impl StorageBuffer {
    /// Allocates a zero-initialized buffer of `byte_len` bytes on `device`.
    pub fn alloc_zeroed(device: Device, byte_len: usize) -> FireResult<Self> {
        match device {
            Device::Cpu => Ok(Self::Cpu(cpu_pool().alloc_zeroed(byte_len)?)),
            Device::Igpu => Ok(Self::Igpu(require_igpu()?.alloc_zeroed(byte_len)?)),
            Device::Cuda(ord) => Ok(Self::Cuda(
                cuda::cuda_context_for_ordinal(ord)?.alloc_zeroed(byte_len)?,
            )),
            Device::Rocm(ord) => Ok(Self::Rocm(
                rocm::rocm_context_for_ordinal(ord)?.alloc_zeroed(byte_len)?,
            )),
            Device::Meta => Ok(meta::alloc_zeroed(byte_len)),
        }
    }

    /// Allocates an uninitialized pooled buffer on `Device::Cuda` (for callers guaranteed to
    /// overwrite every byte asynchronously before any read) and zeroed on other devices.
    pub fn alloc_uninit_cuda_or_zeroed(device: Device, byte_len: usize) -> FireResult<Self> {
        match device {
            Device::Cuda(ord) => Ok(Self::Cuda(
                cuda::cuda_context_for_ordinal(ord)?.alloc_uninit(byte_len)?,
            )),
            other => Self::alloc_zeroed(other, byte_len),
        }
    }

    /// Allocates a buffer on `device` populated with `bytes`.
    pub fn from_bytes(device: Device, bytes: &[u8]) -> FireResult<Self> {
        match device {
            Device::Cpu => Ok(Self::Cpu(cpu_pool().alloc_from_bytes(bytes)?)),
            Device::Igpu => Ok(Self::Igpu(require_igpu()?.alloc_from_bytes(bytes)?)),
            Device::Cuda(ord) => Ok(Self::Cuda(
                cuda::cuda_context_for_ordinal(ord)?.alloc_from_bytes(bytes)?,
            )),
            Device::Rocm(ord) => Ok(Self::Rocm(
                rocm::rocm_context_for_ordinal(ord)?.alloc_from_bytes(bytes)?,
            )),
            Device::Meta => Ok(meta::alloc_zeroed(bytes.len())),
        }
    }

    /// Allocates a zero-initialized pinned (page-locked or 4096-byte page-aligned) host buffer.
    pub fn alloc_pinned_zeroed(byte_len: usize) -> FireResult<Self> {
        if let Some(buf) = cuda::async_rt::try_alloc_cuda_pinned_host_zeroed(byte_len) {
            return Ok(Self::Cpu(buf));
        }
        if let Some(buf) = rocm::async_rt::try_alloc_rocm_pinned_host_zeroed(byte_len) {
            return Ok(Self::Cpu(buf));
        }
        Ok(Self::Cpu(cpu_pool().alloc_pinned_zeroed(byte_len)?))
    }

    /// Allocates a pinned (page-locked or 4096-byte page-aligned) host buffer initialized with `bytes`.
    pub fn from_pinned_bytes(bytes: &[u8]) -> FireResult<Self> {
        if let Some(buf) = cuda::async_rt::try_alloc_cuda_pinned_host(bytes) {
            return Ok(Self::Cpu(buf));
        }
        if let Some(buf) = rocm::async_rt::try_alloc_rocm_pinned_host(bytes) {
            return Ok(Self::Cpu(buf));
        }
        Ok(Self::Cpu(cpu_pool().alloc_pinned_from_bytes(bytes)?))
    }

    /// Returns `true` if this buffer resides in pinned host memory.
    #[inline]
    pub fn is_pinned(&self) -> bool {
        matches!(self, Self::Cpu(b) if b.is_pinned())
    }

    #[inline]
    pub fn device(&self) -> Device {
        match self {
            Self::Cpu(_) => Device::Cpu,
            Self::Igpu(_) => Device::Igpu,
            Self::Cuda(b) => Device::Cuda(b.ordinal()),
            Self::Rocm(b) => Device::Rocm(b.ordinal()),
            Self::Meta { .. } => Device::Meta,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match self {
            Self::Cpu(b) => b.len(),
            Self::Igpu(b) => b.len(),
            Self::Cuda(b) => b.len(),
            Self::Rocm(b) => b.len(),
            Self::Meta { byte_len } => *byte_len,
        }
    }

    /// Copies the entire buffer contents to host RAM as raw bytes.
    pub fn copy_to_host_bytes(&self) -> FireResult<Vec<u8>> {
        match self {
            Self::Cpu(b) => Ok(b.as_slice().to_vec()),
            Self::Igpu(b) => b.read_to_host_bytes(),
            Self::Cuda(b) => b.read_to_host_bytes(),
            Self::Rocm(b) => b.read_to_host_bytes(),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot copy bytes from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<f32>`.
    pub fn copy_to_host_f32(&self) -> FireResult<Vec<f32>> {
        match self {
            Self::Cpu(b) => {
                if !b.len().is_multiple_of(4) {
                    return Err(FireError::DTypeMismatch(format!(
                        "CPU buffer length {} is not a multiple of 4 for f32",
                        b.len()
                    )));
                }
                if (b.as_ptr() as usize).is_multiple_of(4) {
                    Ok(b.as_f32_slice().to_vec())
                } else {
                    cpu::bytes_to_f32_vec(b.as_slice())
                }
            }
            Self::Igpu(b) => cpu::bytes_to_f32_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_f32_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_f32_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read f32 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<i32>`.
    pub fn copy_to_host_i32(&self) -> FireResult<Vec<i32>> {
        match self {
            Self::Cpu(b) => {
                if !b.len().is_multiple_of(4) {
                    return Err(FireError::DTypeMismatch(format!(
                        "CPU buffer length {} is not a multiple of 4 for i32",
                        b.len()
                    )));
                }
                if (b.as_ptr() as usize).is_multiple_of(4) {
                    Ok(b.as_i32_slice().to_vec())
                } else {
                    cpu::bytes_to_i32_vec(b.as_slice())
                }
            }
            Self::Igpu(b) => cpu::bytes_to_i32_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_i32_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_i32_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read i32 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<i8>`.
    pub fn copy_to_host_i8(&self) -> FireResult<Vec<i8>> {
        match self {
            Self::Cpu(b) => Ok(b.as_i8_slice().to_vec()),
            Self::Igpu(b) => Ok(b
                .read_to_host_bytes()?
                .into_iter()
                .map(|byte| byte as i8)
                .collect()),
            Self::Cuda(b) => Ok(b
                .read_to_host_bytes()?
                .into_iter()
                .map(|byte| byte as i8)
                .collect()),
            Self::Rocm(b) => Ok(b
                .read_to_host_bytes()?
                .into_iter()
                .map(|byte| byte as i8)
                .collect()),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read i8 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<i64>`.
    pub fn copy_to_host_i64(&self) -> FireResult<Vec<i64>> {
        match self {
            Self::Cpu(b) => cpu::bytes_to_i64_vec(b.as_slice()),
            Self::Igpu(b) => cpu::bytes_to_i64_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_i64_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_i64_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read i64 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<i16>`.
    pub fn copy_to_host_i16(&self) -> FireResult<Vec<i16>> {
        match self {
            Self::Cpu(b) => cpu::bytes_to_i16_vec(b.as_slice()),
            Self::Igpu(b) => cpu::bytes_to_i16_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_i16_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_i16_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read i16 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<u16>`.
    pub fn copy_to_host_u16(&self) -> FireResult<Vec<u16>> {
        match self {
            Self::Cpu(b) => cpu::bytes_to_u16_vec(b.as_slice()),
            Self::Igpu(b) => cpu::bytes_to_u16_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_u16_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_u16_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read u16 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<u32>`.
    pub fn copy_to_host_u32(&self) -> FireResult<Vec<u32>> {
        match self {
            Self::Cpu(b) => cpu::bytes_to_u32_vec(b.as_slice()),
            Self::Igpu(b) => cpu::bytes_to_u32_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_u32_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_u32_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read u32 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<u64>`.
    pub fn copy_to_host_u64(&self) -> FireResult<Vec<u64>> {
        match self {
            Self::Cpu(b) => cpu::bytes_to_u64_vec(b.as_slice()),
            Self::Igpu(b) => cpu::bytes_to_u64_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_u64_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_u64_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read u64 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<f64>`.
    pub fn copy_to_host_f64(&self) -> FireResult<Vec<f64>> {
        match self {
            Self::Cpu(b) => cpu::bytes_to_f64_vec(b.as_slice()),
            Self::Igpu(b) => cpu::bytes_to_f64_vec(&b.read_to_host_bytes()?),
            Self::Cuda(b) => cpu::bytes_to_f64_vec(&b.read_to_host_bytes()?),
            Self::Rocm(b) => cpu::bytes_to_f64_vec(&b.read_to_host_bytes()?),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read f64 values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Copies buffer contents to host RAM as `Vec<bool>`.
    pub fn copy_to_host_bool(&self) -> FireResult<Vec<bool>> {
        match self {
            Self::Cpu(b) => Ok(b.as_slice().iter().map(|&byte| byte != 0).collect()),
            Self::Igpu(b) => Ok(b
                .read_to_host_bytes()?
                .into_iter()
                .map(|byte| byte != 0)
                .collect()),
            Self::Cuda(b) => Ok(b
                .read_to_host_bytes()?
                .into_iter()
                .map(|byte| byte != 0)
                .collect()),
            Self::Rocm(b) => Ok(b
                .read_to_host_bytes()?
                .into_iter()
                .map(|byte| byte != 0)
                .collect()),
            Self::Meta { .. } => Err(FireError::InvalidArgument(
                "Cannot read bool values from a zero-byte Meta tensor".into(),
            )),
        }
    }

    /// Borrows raw CPU bytes directly without copying (returns `DeviceMismatch` if non-CPU).
    pub fn cpu_bytes(&self) -> FireResult<&[u8]> {
        match self {
            Self::Cpu(b) => Ok(b.as_slice()),
            other => Err(FireError::DeviceMismatch(format!(
                "StorageBuffer is on {}, cannot borrow CPU bytes",
                other.device()
            ))),
        }
    }

    /// Mutably borrows raw CPU bytes directly without copying (returns `DeviceMismatch` if non-CPU).
    pub fn cpu_bytes_mut(&mut self) -> FireResult<&mut [u8]> {
        match self {
            Self::Cpu(b) => Ok(b.as_mut_slice()),
            other => Err(FireError::DeviceMismatch(format!(
                "StorageBuffer is on {}, cannot mutably borrow CPU bytes",
                other.device()
            ))),
        }
    }

    /// Overwrites this buffer in-place from a host byte slice of matching length.
    pub fn write_from_host_bytes(&mut self, bytes: &[u8]) -> FireResult<()> {
        if bytes.len() != self.byte_len() {
            return Err(FireError::ShapeMismatch(format!(
                "write_from_host_bytes mismatch: buffer has {} bytes, input has {} bytes",
                self.byte_len(),
                bytes.len()
            )));
        }
        match self {
            Self::Cpu(b) => {
                b.as_mut_slice().copy_from_slice(bytes);
                Ok(())
            }
            Self::Igpu(b) => b.write_from_host_bytes(bytes),
            Self::Cuda(b) => b.write_from_host_bytes(bytes),
            Self::Rocm(b) => b.write_from_host_bytes(bytes),
            Self::Meta { .. } => Ok(()),
        }
    }

    /// Copies bytes directly from another `StorageBuffer` on the same device (zero host copy on GPU).
    pub fn copy_from_device(&mut self, src: &StorageBuffer) -> FireResult<()> {
        if self.byte_len() != src.byte_len() {
            return Err(FireError::ShapeMismatch(format!(
                "copy_from_device byte mismatch: dst {} vs src {}",
                self.byte_len(),
                src.byte_len()
            )));
        }
        match (self, src) {
            (Self::Cpu(dst), Self::Cpu(s)) => {
                dst.as_mut_slice().copy_from_slice(s.as_slice());
                Ok(())
            }
            (Self::Igpu(dst), Self::Igpu(s)) => require_igpu()?.copy_buffer(s, dst),
            (Self::Cuda(dst), Self::Cuda(s)) => dst.copy_from_device(s),
            (Self::Rocm(dst), Self::Rocm(s)) => dst.copy_from_device(s),
            (Self::Meta { .. }, Self::Meta { .. }) => Ok(()),
            (d, s) => Err(FireError::DeviceMismatch(format!(
                "copy_from_device device mismatch: {} vs {}",
                d.device(),
                s.device()
            ))),
        }
    }

    /// Copies this buffer to `target`, using asynchronous stream DMA transfers when `non_blocking`
    /// is `true` and transferring between pinned host memory and `Device::Cuda` / `Device::Rocm`.
    pub fn copy_to_device_async(&self, target: Device, non_blocking: bool) -> FireResult<Self> {
        if target == Device::Meta {
            return Ok(meta::alloc_zeroed(self.byte_len()));
        }
        if matches!(self, Self::Meta { .. }) {
            return Err(FireError::InvalidArgument(format!(
                "Cannot copy materialized data from Meta device to {target}"
            )));
        }

        if non_blocking {
            match (self, target) {
                (Self::Cpu(b), Device::Cuda(ord)) if b.is_pinned() => {
                    let ctx = cuda::cuda_context_for_ordinal(ord)?;
                    let mut dst = ctx.alloc_zeroed(b.len())?;
                    let stream = cuda::async_rt::current_cuda_stream(ord);
                    // SAFETY: `stream` belongs to CUDA ordinal `ord`, `dst` is uniquely owned,
                    // and both `b` and `dst` remain live and unmodified until `stream.synchronize()`
                    // completes immediately below.
                    unsafe { dst.write_from_host_async(b.as_slice(), stream.raw_handle()) }?;
                    stream.synchronize()?;
                    return Ok(Self::Cuda(dst));
                }
                (Self::Cpu(b), Device::Rocm(ord)) if b.is_pinned() => {
                    let ctx = rocm::rocm_context_for_ordinal(ord)?;
                    let mut dst = ctx.alloc_zeroed(b.len())?;
                    let stream = rocm::async_rt::current_rocm_stream(ord);
                    // SAFETY: `stream` belongs to ROCm ordinal `ord`, `dst` is uniquely owned,
                    // and both `b` and `dst` remain live and unmodified until `stream.synchronize()`
                    // completes immediately below.
                    unsafe { dst.write_from_host_async(b.as_slice(), stream.raw_handle()) }?;
                    stream.synchronize()?;
                    return Ok(Self::Rocm(dst));
                }
                (Self::Cuda(b), Device::Cpu) => {
                    let mut host = Self::alloc_pinned_zeroed(b.len())?;
                    let stream = cuda::async_rt::current_cuda_stream(b.ordinal());
                    // SAFETY: `stream` belongs to `b.ordinal()`, `host` is uniquely owned and
                    // unaccessed until `stream.synchronize()` completes immediately below, and
                    // `b` remains live for the duration of the transfer.
                    unsafe { b.read_to_host_async(host.cpu_bytes_mut()?, stream.raw_handle()) }?;
                    stream.synchronize()?;
                    return Ok(host);
                }
                (Self::Rocm(b), Device::Cpu) => {
                    let mut host = Self::alloc_pinned_zeroed(b.len())?;
                    let stream = rocm::async_rt::current_rocm_stream(b.ordinal());
                    // SAFETY: `stream` belongs to `b.ordinal()`, `host` is uniquely owned and
                    // unaccessed until `stream.synchronize()` completes immediately below, and
                    // `b` remains live for the duration of the transfer.
                    unsafe { b.read_to_host_async(host.cpu_bytes_mut()?, stream.raw_handle()) }?;
                    stream.synchronize()?;
                    return Ok(host);
                }
                _ => {}
            }
        }

        if self.device() == target {
            return match self {
                Self::Cpu(b) => Ok(Self::Cpu(cpu_pool().alloc_from_bytes(b.as_slice())?)),
                Self::Igpu(_) | Self::Cuda(_) | Self::Rocm(_) => {
                    let mut dst = Self::alloc_zeroed(target, self.byte_len())?;
                    dst.copy_from_device(self)?;
                    Ok(dst)
                }
                Self::Meta { byte_len } => Ok(meta::alloc_zeroed(*byte_len)),
            };
        }

        let bytes = self.copy_to_host_bytes()?;
        Self::from_bytes(target, &bytes)
    }
}

/// Lightweight borrowed descriptor of a tensor view passed into backend kernels.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'a> {
    pub buf: &'a StorageBuffer,
    pub shape: &'a Shape,
    pub strides: &'a Strides,
    pub offset: usize,
    pub dtype: DType,
}

impl<'a> TensorView<'a> {
    #[inline]
    pub fn device(&self) -> Device {
        self.buf.device()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    #[inline]
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(self.shape)
    }

    #[inline]
    pub fn is_dense_zero_offset(&self) -> bool {
        self.offset == 0 && self.is_contiguous()
    }
}

fn ensure_same_device(a: Device, b: Device, op: &str) -> FireResult<()> {
    if a == b {
        Ok(())
    } else {
        Err(FireError::DeviceMismatch(format!(
            "{op} inputs must be on the same device, got {a} and {b}"
        )))
    }
}

fn host_copy_buffer(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    let bytes = view.buf.copy_to_host_bytes()?;
    StorageBuffer::from_bytes(Device::Cpu, &bytes)
}

fn rebind_view<'a>(view: TensorView<'a>, buf: &'a StorageBuffer) -> TensorView<'a> {
    TensorView {
        buf,
        shape: view.shape,
        strides: view.strides,
        offset: view.offset,
        dtype: view.dtype,
    }
}

/// Copies any strided/offset/broadcast tensor view into dense contiguous storage on the same device.
pub fn materialize_contiguous(view: TensorView<'_>) -> FireResult<StorageBuffer> {
    match view.device() {
        Device::Cpu => {
            let out = cpu::materialize_contiguous(cpu_pool(), view)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if let Some((buf, cu, hit)) = ctx.materialize_contiguous(view)? {
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(buf));
            }
            let h = host_copy_buffer(view)?;
            let cpu_out = cpu::materialize_contiguous(cpu_pool(), rebind_view(view, &h))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(view.shape, view.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm::run_cuda_or_rocm_materialize(view),
    }
}

/// Dispatches an elementwise unary kernel on `x.device()`.
pub fn run_unary(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    let i16_ok = x.dtype == DType::I16 && matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign);
    if !i16_ok {
        cpu::ensure_float_dtype(x.dtype, "unary")?;
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_unary(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (out, cu, hit) = ctx.run_unary(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let h = host_copy_buffer(x)?;
            let cpu_out = cpu::elementwise::run_unary(cpu_pool(), op, rebind_view(x, &h))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm::run_cuda_or_rocm_unary(op, x),
    }
}

/// Dispatches an elementwise broadcast binary kernel on `a.device()`.
pub fn run_binary(
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Binary op dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    if a.dtype != DType::I16 {
        cpu::ensure_float_dtype(a.dtype, "binary")?;
    }
    match a.device() {
        Device::Cpu => {
            let out = cpu::elementwise::run_binary(cpu_pool(), op, a, b, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) || a.dtype == DType::I16 {
                let (out, cu, hit) = ctx.run_binary(op, a, b, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = cpu::elementwise::run_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, out_shape)?;
            let _ = b.strides.expand(b.shape, out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(out_shape, a.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_binary(op, a, b, out_shape)
        }
    }
}

/// Dispatches an axis reduction (`Sum`, `Mean`, Welford `Var`, `Max`) along `dim`.
pub fn run_reduce(
    op: ReduceOp,
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let i16_ok = x.dtype == DType::I16 && matches!(op, ReduceOp::Sum | ReduceOp::Max);
    if !i16_ok {
        cpu::ensure_float_dtype(x.dtype, "reduce")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_reduce(cpu_pool(), op, x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_reduce(op, x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::reduce::run_reduce(cpu_pool(), op, rebind_view(x, &h), dim, keepdim)?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 && matches!(op, ReduceOp::Max) {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_reduce(op, x, dim, keepdim)
        }
    }
}

/// Dispatches `argmax` along `dim`, producing compact `DType::I32` indices.
pub fn run_argmax(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.dtype != DType::I16 {
        cpu::ensure_float_dtype(x.dtype, "argmax")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::reduce::run_argmax(cpu_pool(), x, dim, keepdim)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) || x.dtype == DType::I16 {
                let (shape, out, cu, hit) = ctx.run_argmax(x, dim, keepdim)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let h = host_copy_buffer(x)?;
            let (shape, cpu_out) =
                cpu::reduce::run_argmax(cpu_pool(), rebind_view(x, &h), dim, keepdim)?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let out_shape = cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
            if x.shape.dims()[dim] == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute argmax over an empty dimension".into(),
                ));
            }
            record_meta_op();
            let buf = meta::empty_output(&out_shape, DType::I32);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_argmax(x, dim, keepdim)
        }
    }
}

/// Dispatches numerically stable `softmax` (`log=false`) or `log_softmax` (`log=true`) along `dim`.
pub fn run_softmax(x: TensorView<'_>, dim: usize, log: bool) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, if log { "log_softmax" } else { "softmax" })?;
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "Softmax dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = cpu::reduce::run_softmax(cpu_pool(), x, dim, log)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_softmax(x, dim, log)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let h = host_copy_buffer(x)?;
            let cpu_out = cpu::reduce::run_softmax(cpu_pool(), rebind_view(x, &h), dim, log)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_softmax(x, dim, log)
        }
    }
}

/// Dispatches tiled 2D or 3D batched matrix multiplication `a @ b`.
pub fn run_matmul(a: TensorView<'_>, b: TensorView<'_>) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "matmul")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "Matmul dtype mismatch: {} vs {}",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "matmul")?;
    match a.device() {
        Device::Cpu => {
            let (shape, out) = cpu::matmul::run_matmul(cpu_pool(), a, b)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (shape, out, cu, hit) = ctx.run_matmul(a, b)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let (shape, cpu_out) =
                cpu::matmul::run_matmul(cpu_pool(), rebind_view(a, &ha), rebind_view(b, &hb))?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let out_shape = Shape::matmul_output(a.shape, b.shape)?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, a.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => dispatch_cuda_rocm::run_cuda_or_rocm_matmul(a, b),
    }
}

/// Dispatches fused `RMSNorm` along the last dimension.
pub fn run_rms_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), weight.device(), "rms_norm")?;
    if x.dtype != weight.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "RMSNorm dtype mismatch: {} vs {}",
            x.dtype, weight.dtype
        )));
    }
    cpu::ensure_float_dtype(x.dtype, "rms_norm")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::fused::run_rms_norm(cpu_pool(), x, weight, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_rms_norm(x, weight, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let cpu_out = cpu::fused::run_rms_norm(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
                eps,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let Some(&d) = x.shape.dims().last() else {
                return Err(FireError::ShapeMismatch(
                    "RMSNorm requires input rank >= 1".into(),
                ));
            };
            if weight.shape.dims() != [d] {
                return Err(FireError::ShapeMismatch(format!(
                    "RMSNorm weight shape {} must match last dim [{d}]",
                    weight.shape
                )));
            }
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_rms_norm(x, weight, eps)
        }
    }
}

/// Dispatches `LayerNorm` along the last dimension.
pub fn run_layer_norm(
    x: TensorView<'_>,
    weight: TensorView<'_>,
    bias: TensorView<'_>,
    eps: f32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(x.device(), weight.device(), "layer_norm")?;
    ensure_same_device(x.device(), bias.device(), "layer_norm")?;
    if x.dtype != weight.dtype || x.dtype != bias.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "LayerNorm dtype mismatch: {}, {}, {}",
            x.dtype, weight.dtype, bias.dtype
        )));
    }
    cpu::ensure_float_dtype(x.dtype, "layer_norm")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::fused::run_layer_norm(cpu_pool(), x, weight, bias, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_layer_norm(x, weight, bias, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(weight)?;
            let hb = host_copy_buffer(bias)?;
            let cpu_out = cpu::fused::run_layer_norm(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(weight, &hw),
                rebind_view(bias, &hb),
                eps,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let Some(&d) = x.shape.dims().last() else {
                return Err(FireError::ShapeMismatch(
                    "LayerNorm requires input rank >= 1".into(),
                ));
            };
            if weight.shape.dims() != [d] || bias.shape.dims() != [d] {
                return Err(FireError::ShapeMismatch(format!(
                    "LayerNorm weight {} and bias {} must match last dim [{d}]",
                    weight.shape, bias.shape
                )));
            }
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_layer_norm(x, weight, bias, eps)
        }
    }
}

/// Dispatches chunked online mean `cross_entropy` loss over `logits [N, V]` and `I32` `targets [N]`.
pub fn run_cross_entropy(logits: TensorView<'_>, targets: TensorView<'_>) -> FireResult<f32> {
    ensure_same_device(logits.device(), targets.device(), "cross_entropy")?;
    match logits.device() {
        Device::Cpu => {
            let loss = cpu::fused::run_cross_entropy(logits, targets)?;
            record_cpu_op();
            Ok(loss)
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (loss, cu, hit) = ctx.run_cross_entropy(logits, targets)?;
                record_igpu_op(cu, hit);
                return Ok(loss);
            }
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let loss =
                cpu::fused::run_cross_entropy(rebind_view(logits, &hl), rebind_view(targets, &ht))?;
            record_fallback_op();
            Ok(loss)
        }
        Device::Meta => {
            let _ = cpu::fused::validate_cross_entropy(&logits, &targets)?;
            record_meta_op();
            Ok(0.0)
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_cross_entropy(logits, targets)
        }
    }
}

/// Dispatches chunked online `cross_entropy_backward` gradient wrt `logits`.
pub fn run_cross_entropy_backward(
    logits: TensorView<'_>,
    targets: TensorView<'_>,
    grad_loss: f32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(logits.device(), targets.device(), "cross_entropy_backward")?;
    match logits.device() {
        Device::Cpu => {
            let out =
                cpu::fused::run_cross_entropy_backward(cpu_pool(), logits, targets, grad_loss)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(logits.dtype) {
                let (out, cu, hit) = ctx.run_cross_entropy_backward(logits, targets, grad_loss)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hl = host_copy_buffer(logits)?;
            let ht = host_copy_buffer(targets)?;
            let cpu_out = cpu::fused::run_cross_entropy_backward(
                cpu_pool(),
                rebind_view(logits, &hl),
                rebind_view(targets, &ht),
                grad_loss,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = cpu::fused::validate_cross_entropy(&logits, &targets)?;
            record_meta_op();
            Ok(meta::empty_output(logits.shape, logits.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_cross_entropy_backward(logits, targets, grad_loss)
        }
    }
}

/// Dispatches block-tiled Flash-style scaled dot-product attention (`[B, H, T, D]`).
pub fn run_sdpa(
    q: TensorView<'_>,
    k: TensorView<'_>,
    v: TensorView<'_>,
    is_causal: bool,
) -> FireResult<StorageBuffer> {
    ensure_same_device(q.device(), k.device(), "sdpa")?;
    ensure_same_device(q.device(), v.device(), "sdpa")?;
    match q.device() {
        Device::Cpu => {
            let out = cpu::fused::run_sdpa(cpu_pool(), q, k, v, is_causal)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(q.dtype) {
                let (out, cu, hit) = ctx.run_sdpa(q, k, v, is_causal)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hq = host_copy_buffer(q)?;
            let hk = host_copy_buffer(k)?;
            let hv = host_copy_buffer(v)?;
            let cpu_out = cpu::fused::run_sdpa(
                cpu_pool(),
                rebind_view(q, &hq),
                rebind_view(k, &hk),
                rebind_view(v, &hv),
                is_causal,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let (b, h, t_q, _, _, d_v) = cpu::fused::validate_sdpa(&q, &k, &v)?;
            record_meta_op();
            Ok(meta::empty_output(&Shape::new(&[b, h, t_q, d_v]), q.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_sdpa(q, k, v, is_causal)
        }
    }
}

/// Dispatches `I32` embedding lookup over `weight [V, D]` and `indices [...]`.
pub fn run_embedding(
    weight: TensorView<'_>,
    indices: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(weight.device(), indices.device(), "embedding")?;
    match weight.device() {
        Device::Cpu => {
            let (shape, out) = cpu::fused::run_embedding(cpu_pool(), weight, indices)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(weight.dtype) {
                let (shape, out, cu, hit) = ctx.run_embedding(weight, indices)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hw = host_copy_buffer(weight)?;
            let hi = host_copy_buffer(indices)?;
            let (shape, cpu_out) = cpu::fused::run_embedding(
                cpu_pool(),
                rebind_view(weight, &hw),
                rebind_view(indices, &hi),
            )?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let (_, _, out_shape) = cpu::fused::validate_embedding(&weight, &indices)?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, weight.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_embedding(weight, indices)
        }
    }
}

/// Dispatches weight-only symmetric per-channel Int8 linear layer.
pub fn run_int8_linear(
    x: TensorView<'_>,
    w_q: TensorView<'_>,
    scales: TensorView<'_>,
    bias: Option<TensorView<'_>>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), w_q.device(), "int8_linear")?;
    ensure_same_device(x.device(), scales.device(), "int8_linear")?;
    if let Some(b) = bias {
        ensure_same_device(x.device(), b.device(), "int8_linear")?;
    }
    match x.device() {
        Device::Cpu => {
            let (shape, out) = cpu::fused::run_int8_linear(cpu_pool(), x, w_q, scales, bias)?;
            record_cpu_op();
            Ok((shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (shape, out, cu, hit) = ctx.run_int8_linear(x, w_q, scales, bias)?;
                record_igpu_op(cu, hit);
                return Ok((shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hw = host_copy_buffer(w_q)?;
            let hs = host_copy_buffer(scales)?;
            let hb = bias.map(host_copy_buffer).transpose()?;
            let bias_view = match (bias, hb.as_ref()) {
                (Some(bv), Some(buf)) => Some(rebind_view(bv, buf)),
                _ => None,
            };
            let (shape, cpu_out) = cpu::fused::run_int8_linear(
                cpu_pool(),
                rebind_view(x, &hx),
                rebind_view(w_q, &hw),
                rebind_view(scales, &hs),
                bias_view,
            )?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((shape, gpu))
        }
        Device::Meta => {
            let (_, _, _, out_shape) =
                cpu::fused::validate_int8_linear(&x, &w_q, &scales, bias.as_ref())?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_int8_linear(x, w_q, scales, bias)
        }
    }
}

/// Precompiles and caches a fused pointwise kernel ahead of execution.
pub fn precompile_fused_pointwise(
    steps: &[FusedStep],
    num_inputs: usize,
    device: Device,
) -> FireResult<(u64, bool)> {
    cpu::elementwise::validate_fused_steps(steps, num_inputs)?;
    match device {
        Device::Cpu | Device::Meta => Ok((0, true)),
        Device::Igpu => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.precompile_fused_pointwise(steps, num_inputs)?;
            record_kernel_compile(cu, hit);
            Ok((cu, hit))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_precompile_fused(steps, num_inputs, device)
        }
    }
}

/// Executes a fused pointwise chain in a single CPU loop or dynamically JIT-compiled OpenCL C kernel.
pub fn run_fused_pointwise(
    steps: &[FusedStep],
    inputs: &[TensorView<'_>],
    out_shape: &Shape,
    device: Device,
) -> FireResult<(StorageBuffer, u64, bool)> {
    cpu::elementwise::validate_fused_steps(steps, inputs.len())?;
    for inp in inputs {
        ensure_same_device(device, inp.device(), "fused_pointwise")?;
    }
    let dtype = inputs.first().map_or(DType::F32, |v| v.dtype);
    cpu::ensure_float_dtype(dtype, "fused_pointwise")?;
    for inp in inputs {
        if inp.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Fused pointwise input dtype mismatch: expected {dtype}, got {}",
                inp.dtype
            )));
        }
    }

    match device {
        Device::Cpu => {
            let out = cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, inputs, out_shape)?;
            record_cpu_op();
            Ok((StorageBuffer::Cpu(out), 0, true))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            let all_native = inputs.iter().all(|v| is_igpu_native_float(v.dtype));
            if all_native {
                let (out, cu, hit) = ctx.run_fused_pointwise(steps, inputs, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok((StorageBuffer::Igpu(out), cu, hit));
            }
            let host_bufs: Vec<StorageBuffer> = inputs
                .iter()
                .map(|&v| host_copy_buffer(v))
                .collect::<FireResult<Vec<_>>>()?;
            let host_views: Vec<TensorView<'_>> = inputs
                .iter()
                .zip(&host_bufs)
                .map(|(&v, b)| rebind_view(v, b))
                .collect();
            let cpu_out =
                cpu::elementwise::run_fused_pointwise(cpu_pool(), steps, &host_views, out_shape)?;
            record_fallback_op();
            let gpu = StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?;
            Ok((gpu, 0, true))
        }
        Device::Meta => {
            for inp in inputs {
                let _ = inp.strides.expand(inp.shape, out_shape)?;
            }
            record_meta_op();
            Ok((meta::empty_output(out_shape, dtype), 0, true))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            dispatch_cuda_rocm::run_cuda_or_rocm_fused_pointwise(steps, inputs, out_shape, device)
        }
    }
}

/// Fills a strided view in-place on `Device::Cuda(_)` across all 17 dtypes with zero host fallback.
pub fn run_fill_strided_cuda(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    val: f64,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.run_fill_strided(d, shape, strides, offset, dtype, val)?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Fills a strided view in-place on `Device::Cuda(_)` with a raw byte pattern (`elem_bytes` in
/// `1, 2, 4, 8, 16`) with zero host fallback.
pub fn run_fill_pattern_strided_cuda(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    pat: [u8; 16],
    elem_bytes: usize,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_fill_strided(d, shape, strides, offset, elem_bytes, pat)?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_pattern_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Copies dense contiguous bytes from `src` into a strided destination view on `Device::Cuda(_)`
/// across all 17 dtypes with zero host fallback.
pub fn run_copy_into_strided_cuda(
    dst: &mut StorageBuffer,
    dst_shape: &Shape,
    dst_strides: &Strides,
    dst_offset: usize,
    dtype: DType,
    src: &StorageBuffer,
) -> FireResult<()> {
    ensure_same_device(dst.device(), src.device(), "run_copy_into_strided_cuda")?;
    match (dst, src) {
        (StorageBuffer::Cuda(d), StorageBuffer::Cuda(s)) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_copy_into_strided(
                d,
                dst_shape,
                dst_strides,
                dst_offset,
                dtype.byte_size(),
                s,
                0,
            )?;
            record_cuda_op(ord);
            Ok(())
        }
        (d, s) => Err(FireError::DeviceMismatch(format!(
            "run_copy_into_strided_cuda requires Cuda buffers, got {} and {}",
            d.device(),
            s.device()
        ))),
    }
}

/// Updates a contiguous CUDA range with scalar-weight lerp against a separate source.
pub fn run_lerp_scalar_inplace_cuda(
    dst: &mut StorageBuffer,
    dst_offset: usize,
    end: TensorView<'_>,
    weight: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), end.device(), "run_lerp_scalar_inplace_cuda")?;
    let StorageBuffer::Cuda(dst) = dst else {
        return Err(FireError::DeviceMismatch(
            "run_lerp_scalar_inplace_cuda requires CUDA buffers".into(),
        ));
    };
    let ordinal = dst.ordinal();
    cuda::cuda_context_for_ordinal(ordinal)?
        .launch_lerp_scalar_inplace(dst, dst_offset, end, weight)?;
    record_cuda_op(ordinal);
    Ok(())
}

/// Runs a single in-place AdamW update on separate dense FP32 CUDA buffers.
/// Coefficients are `[decay, first_weight, second_weight, bias_correction2, epsilon, negative_step_size]`.
pub fn run_adamw_f32_cuda(
    param: &mut StorageBuffer,
    grad: &StorageBuffer,
    first: &mut StorageBuffer,
    second: &mut StorageBuffer,
    numel: usize,
    coefficients: [f32; 6],
) -> FireResult<()> {
    let (
        StorageBuffer::Cuda(param),
        StorageBuffer::Cuda(grad),
        StorageBuffer::Cuda(first),
        StorageBuffer::Cuda(second),
    ) = (param, grad, first, second)
    else {
        return Err(FireError::DeviceMismatch(
            "run_adamw_f32_cuda requires CUDA buffers".into(),
        ));
    };
    let ordinal = param.ordinal();
    cuda::cuda_context_for_ordinal(ordinal)?.launch_adamw_f32_step(
        param,
        grad,
        first,
        second,
        numel,
        coefficients,
    )?;
    if numel != 0 {
        record_cuda_op(ordinal);
    }
    Ok(())
}

/// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
/// (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)` with zero host fallback.
#[allow(clippy::too_many_arguments)]
pub fn run_axpy_strided_cuda(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    rhs: TensorView<'_>,
    alpha: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), rhs.device(), "run_axpy_strided_cuda")?;
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_axpy_strided(d, shape, strides, offset, dtype, rhs, alpha)?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_axpy_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Runs half-split Rotary Positional Embedding (RoPE) forward on 4D `[B, H, T, D]` tensors
/// (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_apply_rope_cuda(
    x: TensorView<'_>,
    theta: f32,
    offset: usize,
) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_apply_rope(x, theta, offset)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_apply_rope_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs half-split Rotary Positional Embedding (RoPE) backward on 4D `[B, H, T, D]` tensors
/// (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_apply_rope_backward_cuda(
    grad_out: TensorView<'_>,
    theta: f32,
    offset: usize,
) -> FireResult<StorageBuffer> {
    match grad_out.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_apply_rope_backward(grad_out, theta, offset)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_apply_rope_backward_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs broadcast elementwise `pow(a, b)` (`F32`/`F16`/`BF16`) natively on `Device::Cuda(_)`
/// with zero host fallback.
pub fn run_pow_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "run_pow_cuda")?;
    match a.device() {
        Device::Cuda(ord) => dispatch_cuda_rocm::run_cuda_pow(ord, a, b, out_shape),
        other => Err(FireError::DeviceMismatch(format!(
            "run_pow_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs broadcast elementwise comparison (`0=Eq..5=Ge`, `rank <= 8`, all 15 non-complex dtypes)
/// natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_compare_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "run_compare_cuda")?;
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_compare_broadcast_p2(a, b, out_shape, cmp_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_compare_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs strided scalar `f64` comparison (`0=Eq..5=Ge`, `rank <= 8`, all 15 non-complex dtypes)
/// natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_compare_scalar_cuda(
    a: TensorView<'_>,
    val: f64,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_compare_scalar_f64_p2(a, val, cmp_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_compare_scalar_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs strided exact `i64` scalar comparison (`0=Eq..5=Ge`, `rank <= 8`, all 15 non-complex
/// dtypes) natively on `Device::Cuda(_)` with zero host fallback.
pub fn run_compare_scalar_i64_cuda(
    a: TensorView<'_>,
    val: i64,
    cmp_code: u32,
) -> FireResult<StorageBuffer> {
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_compare_scalar_i64_p2(a, val, cmp_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_compare_scalar_i64_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs strided `logical_not` (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
pub fn run_logical_not_cuda(x: TensorView<'_>) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_logical_not_p2(x)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_logical_not_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs broadcast `logical_and` (`0`), `logical_or` (`1`), or `logical_xor` (`2`) (`rank <= 8`,
/// all 17 dtypes including mixed dtypes) natively on `Device::Cuda(_)`.
pub fn run_logical_binary_cuda(
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
    op_code: u32,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "run_logical_binary_cuda")?;
    match a.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_logical_binary_p2(a, b, out_shape, op_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_logical_binary_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs strided `isnan` (`0`) / `isinf` (`1`) (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
pub fn run_float_pred_cuda(x: TensorView<'_>, pred_code: u32) -> FireResult<StorageBuffer> {
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_float_pred_p2(x, pred_code)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_float_pred_cuda requires Cuda input, got {other}"
        ))),
    }
}

/// Runs 3-way broadcast `where(cond, x, y)` (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
pub fn run_where_cuda(
    cond: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(cond.device(), x.device(), "run_where_cuda")?;
    ensure_same_device(x.device(), y.device(), "run_where_cuda")?;
    match x.device() {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_where_broadcast_p2(cond, x, y, out_shape)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_where_cuda requires Cuda inputs, got {other}"
        ))),
    }
}

/// Runs strided in-place `masked_fill_(mask, pattern)` (`rank <= 8`, all 17 dtypes) natively on `Device::Cuda(_)`.
#[allow(clippy::too_many_arguments)]
pub fn run_masked_fill_strided_cuda(
    dst: &mut StorageBuffer,
    dst_shape: &Shape,
    dst_strides: &Strides,
    dst_offset: usize,
    dtype: DType,
    mask: TensorView<'_>,
    pattern: [u8; 16],
) -> FireResult<()> {
    ensure_same_device(dst.device(), mask.device(), "run_masked_fill_strided_cuda")?;
    match dst {
        StorageBuffer::Cuda(d) => {
            let ord = d.ordinal();
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            ctx.launch_masked_fill_strided_p2(
                d,
                dst_shape,
                dst_strides,
                dst_offset,
                dtype.byte_size(),
                mask,
                pattern,
            )?;
            record_cuda_op(ord);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_masked_fill_strided_cuda requires Cuda buffer, got {}",
            other.device()
        ))),
    }
}

/// Generates a 1D `arange` float sequence directly on `Device::Cuda(_)` with zero host upload.
pub fn run_arange_f64_cuda(
    device: Device,
    n: usize,
    start: f64,
    step: f64,
    dtype: DType,
) -> FireResult<StorageBuffer> {
    match device {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_arange_p2(n, start, step, 0, 0, false, dtype)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_arange_f64_cuda requires Cuda device, got {other}"
        ))),
    }
}

/// Generates a 1D `arange_i64` integer sequence directly on `Device::Cuda(_)` with zero host upload.
pub fn run_arange_i64_cuda(
    device: Device,
    n: usize,
    start: i64,
    step: i64,
    dtype: DType,
) -> FireResult<StorageBuffer> {
    match device {
        Device::Cuda(ord) => {
            let ctx = cuda::cuda_context_for_ordinal(ord)?;
            let out = ctx.run_arange_p2(n, 0.0, 0.0, start, step, true, dtype)?;
            record_cuda_op(ord);
            Ok(StorageBuffer::Cuda(out))
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_arange_i64_cuda requires Cuda device, got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_alloc::ExternalCpuBuffer;

    /// Builds an intentionally 1-byte-misaligned (`ptr % 4 == 1`) `StorageBuffer::Cpu`
    /// wrapping `payload` inside a heap-allocated `Vec<u8>` freed by its custom deleter.
    fn misaligned_external_cpu_buffer(payload: &[u8]) -> StorageBuffer {
        // SAFETY: Passed as the `ExternalCpuBuffer` deleter; `ctx` is either null or the raw
        // pointer produced by `Box::into_raw(Box::new(backing))` below and freed exactly once.
        unsafe extern "C" fn drop_backing_vec(ctx: *mut std::ffi::c_void) {
            if !ctx.is_null() {
                // SAFETY: `ctx` was produced by `Box::into_raw(Box::new(backing))`.
                let _ = unsafe { Box::from_raw(ctx.cast::<Vec<u8>>()) };
            }
        }

        // Allocate with extra slack so we can pick an offset with `addr % 4 == 1`.
        let mut backing = vec![0xAAu8; payload.len() + 8];
        let base = backing.as_ptr() as usize;
        let shift = (5 - (base % 4)) % 4;
        let shift = if shift == 0 { 1 } else { shift };
        assert_eq!(
            (base + shift) % 4,
            1,
            "test buffer must be 1-byte misaligned"
        );
        backing[shift..shift + payload.len()].copy_from_slice(payload);

        let raw_box = Box::into_raw(Box::new(backing));
        // SAFETY: `raw_box` owns the `Vec<u8>` until `drop_backing_vec` runs; `ptr` points inside
        // its allocation for `payload.len()` bytes.
        let data_ptr = unsafe { (*raw_box).as_mut_ptr().add(shift) };
        assert_eq!((data_ptr as usize) % 4, 1);
        // SAFETY: `data_ptr` is valid for `payload.len()` bytes inside the boxed `Vec<u8>` owned
        // by `raw_box`, and `drop_backing_vec` reclaims `raw_box` on drop.
        let ext = unsafe {
            ExternalCpuBuffer::from_raw(
                data_ptr,
                payload.len(),
                raw_box.cast::<std::ffi::c_void>(),
                Some(drop_backing_vec),
            )
        };
        StorageBuffer::Cpu(PooledCpuBuffer::from_external(ext))
    }

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn unaligned_external_cpu_buffer_works_across_host_copy_and_compute_ops() {
        let f_vals = [1.0f32, -2.0, 3.0, 4.0];
        let g_vals = [2.0f32, 1.0, -1.0, 0.5];
        let i_vals = [10i32, -20, 16_777_217, i32::MAX];

        let buf_f = misaligned_external_cpu_buffer(&f32_bytes(&f_vals));
        let buf_g = misaligned_external_cpu_buffer(&f32_bytes(&g_vals));
        let buf_i = misaligned_external_cpu_buffer(&i32_bytes(&i_vals));

        // 1) copy_to_host_f32 / copy_to_host_i32 must decode unaligned bytes without panicking.
        assert_eq!(buf_f.copy_to_host_f32().expect("unaligned f32"), f_vals);
        assert_eq!(buf_i.copy_to_host_i32().expect("unaligned i32"), i_vals);

        let shape_1d = Shape::new(&[4]);
        let strides_1d = Strides::contiguous(&shape_1d);
        let vx = TensorView {
            buf: &buf_f,
            shape: &shape_1d,
            strides: &strides_1d,
            offset: 0,
            dtype: DType::F32,
        };
        let vy = TensorView {
            buf: &buf_g,
            shape: &shape_1d,
            strides: &strides_1d,
            offset: 0,
            dtype: DType::F32,
        };

        // 2) run_unary (Neg)
        let neg = run_unary(UnaryOp::Neg, vx)
            .expect("unaligned unary")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(neg, vec![-1.0, 2.0, -3.0, -4.0]);

        // 3) run_binary (Add)
        let add = run_binary(BinaryOp::Add, vx, vy, &shape_1d)
            .expect("unaligned binary")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(add, vec![3.0, -1.0, 2.0, 4.5]);

        // 4) run_clamp
        let clamped = run_clamp(vx, Some(0.0), Some(3.0))
            .expect("unaligned clamp")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(clamped, vec![1.0, 0.0, 3.0, 3.0]);

        // 5) run_atan2
        let atan2_out = run_atan2(vx, vy)
            .expect("unaligned atan2")
            .copy_to_host_f32()
            .expect("d2h");
        for (idx, (&a, &b)) in f_vals.iter().zip(g_vals.iter()).enumerate() {
            assert!((atan2_out[idx] - a.atan2(b)).abs() < 1e-6);
        }

        // 6) run_lerp_scalar
        let lerp_out = run_lerp_scalar(vx, vy, 0.5)
            .expect("unaligned lerp")
            .copy_to_host_f32()
            .expect("d2h");
        assert_eq!(lerp_out, vec![1.5, -0.5, 1.0, 2.25]);

        // 7) run_matmul (2x2 @ 2x2)
        let shape_2d = Shape::new(&[2, 2]);
        let strides_2d = Strides::contiguous(&shape_2d);
        let va = TensorView {
            buf: &buf_f,
            shape: &shape_2d,
            strides: &strides_2d,
            offset: 0,
            dtype: DType::F32,
        };
        let vb = TensorView {
            buf: &buf_g,
            shape: &shape_2d,
            strides: &strides_2d,
            offset: 0,
            dtype: DType::F32,
        };
        let (mm_shape, mm_buf) = run_matmul(va, vb).expect("unaligned matmul");
        assert_eq!(mm_shape.dims(), &[2, 2]);
        let mm = mm_buf.copy_to_host_f32().expect("d2h");
        // [[1, -2], [3, 4]] @ [[2, 1], [-1, 0.5]] = [[4, 0], [2, 5]]
        assert_eq!(mm, vec![4.0, 0.0, 2.0, 5.0]);
    }

    #[test]
    fn set_profiler_hook_drops_previous_outside_lock_and_updates_active_flag() {
        use std::sync::atomic::AtomicUsize;

        struct ReentrantDropGuard {
            dropped: Arc<AtomicUsize>,
        }
        impl Drop for ReentrantDropGuard {
            fn drop(&mut self) {
                // Would deadlock if `set_profiler_hook` dropped `prev` while holding the write lock.
                emit_profiler_event("drop_reentry", Device::Cpu, 1, 8);
                self.dropped.fetch_add(1, Ordering::SeqCst);
            }
        }
        struct ResetHookOnExit;
        impl Drop for ResetHookOnExit {
            fn drop(&mut self) {
                set_profiler_hook(None);
            }
        }
        let _reset = ResetHookOnExit;

        let dropped = Arc::new(AtomicUsize::new(0));
        let seen_a = Arc::new(AtomicUsize::new(0));
        let seen_b = Arc::new(AtomicUsize::new(0));

        let guard_a = ReentrantDropGuard {
            dropped: Arc::clone(&dropped),
        };
        let seen_a_cb = Arc::clone(&seen_a);
        set_profiler_hook(Some(Arc::new(move |op, _, _, _| {
            let _keep = &guard_a;
            if op == "probe_a" {
                seen_a_cb.fetch_add(1, Ordering::SeqCst);
            }
        })));
        assert!(PROFILER_ACTIVE.load(Ordering::Acquire));
        emit_profiler_event("probe_a", Device::Cpu, 0, 0);
        assert_eq!(seen_a.load(Ordering::SeqCst), 1);

        // Replacing hook A with hook B must drop hook A outside the write lock, allowing
        // hook A's Drop to emit into hook B without deadlocking.
        let seen_b_cb = Arc::clone(&seen_b);
        set_profiler_hook(Some(Arc::new(move |op, _, _, _| {
            if op == "drop_reentry" {
                seen_b_cb.fetch_add(1, Ordering::SeqCst);
            }
        })));
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert_eq!(seen_b.load(Ordering::SeqCst), 1);

        set_profiler_hook(None);
        assert!(!PROFILER_ACTIVE.load(Ordering::Acquire));
    }

    #[test]
    fn storage_buffer_rocm_mock_roundtrip_and_unavailable_guards() {
        let drv = rocm::pool::mock_vram::mock_driver();
        let ctx = rocm::RocmContext::from_parts(0, drv, None, None, None).expect("mock rocm ctx");

        let f_vals = [1.5f32, -2.25, 3.0, 4.75];
        let mut sb_f = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&f_vals))
                .expect("alloc f32 rocm"),
        );
        assert_eq!(sb_f.device(), Device::Rocm(0));
        assert_eq!(sb_f.byte_len(), 16);
        assert_eq!(sb_f.copy_to_host_f32().expect("d2h f32"), f_vals);

        let f_vals2 = [9.0f32, -8.5, 7.25, 6.0];
        sb_f.write_from_host_bytes(&f32_bytes(&f_vals2))
            .expect("h2d f32");
        assert_eq!(sb_f.copy_to_host_f32().expect("d2h f32 updated"), f_vals2);

        let mut sb_dst = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("alloc dst rocm"));
        sb_dst.copy_from_device(&sb_f).expect("d2d rocm");
        assert_eq!(sb_dst.copy_to_host_f32().expect("d2h dst"), f_vals2);

        let i32_vals = [-10i32, 0, 42, i32::MAX];
        let sb_i32 = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&i32_bytes(&i32_vals))
                .expect("alloc i32 rocm"),
        );
        assert_eq!(sb_i32.copy_to_host_i32().expect("d2h i32"), i32_vals);

        let i8_bytes = [0u8, 1u8, 0xFFu8, 0x80u8];
        let sb_i8 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i8_bytes).expect("alloc i8 rocm"));
        assert_eq!(
            sb_i8.copy_to_host_i8().expect("d2h i8"),
            vec![0i8, 1, -1, -128]
        );
        assert_eq!(
            sb_i8.copy_to_host_bool().expect("d2h bool"),
            vec![false, true, true, true]
        );

        let i64_vals = [-9_000_000_000i64, 123_456_789_012i64];
        let mut i64_bytes = Vec::with_capacity(16);
        for v in i64_vals {
            i64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sb_i64 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i64_bytes).expect("alloc i64 rocm"));
        assert_eq!(sb_i64.copy_to_host_i64().expect("d2h i64"), i64_vals);

        let f64_vals = [1.25f64, -3.5f64];
        let mut f64_bytes = Vec::with_capacity(16);
        for v in f64_vals {
            f64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sb_f64 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f64_bytes).expect("alloc f64 rocm"));
        assert_eq!(sb_f64.copy_to_host_f64().expect("d2h f64"), f64_vals);

        // Unavailable CUDA / ROCm devices must return BackendUnavailable cleanly (never panic).
        if !cuda::cuda_is_available() {
            assert!(matches!(
                StorageBuffer::alloc_zeroed(Device::Cuda(0), 16),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                StorageBuffer::from_bytes(Device::Cuda(0), &[1, 2, 3, 4]),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                synchronize(Device::Cuda(0)),
                Err(FireError::BackendUnavailable(_))
            ));
            assert_eq!(memory_stats(Device::Cuda(0)).active_bytes, 0);
            reset_peak_memory(Device::Cuda(0));
            empty_cache(Device::Cuda(0));
        }
        if !rocm::rocm_is_available() {
            assert!(matches!(
                StorageBuffer::alloc_zeroed(Device::Rocm(0), 16),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                StorageBuffer::from_bytes(Device::Rocm(0), &[1, 2, 3, 4]),
                Err(FireError::BackendUnavailable(_))
            ));
            assert!(matches!(
                synchronize(Device::Rocm(0)),
                Err(FireError::BackendUnavailable(_))
            ));
            assert_eq!(memory_stats(Device::Rocm(0)).active_bytes, 0);
            reset_peak_memory(Device::Rocm(0));
            empty_cache(Device::Rocm(0));
        }
    }

    #[test]
    fn pinned_storage_buffer_async_copy_and_new_int_host_copies() {
        let pz = StorageBuffer::alloc_pinned_zeroed(16).expect("pinned zeroed");
        assert!(pz.is_pinned());
        assert_eq!(pz.device(), Device::Cpu);
        assert_eq!(pz.byte_len(), 16);
        assert!(pz
            .copy_to_host_bytes()
            .expect("bytes")
            .iter()
            .all(|&b| b == 0));

        let unpinned = StorageBuffer::alloc_zeroed(Device::Cpu, 16).expect("unpinned");
        assert!(!unpinned.is_pinned());

        let i16_vals = [-32768i16, -1, 0, 1234, 32767];
        let mut i16_bytes = Vec::with_capacity(i16_vals.len() * 2);
        for v in i16_vals {
            i16_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sb_i16 = StorageBuffer::from_pinned_bytes(&i16_bytes).expect("pinned i16");
        assert!(sb_i16.is_pinned());
        assert_eq!(sb_i16.copy_to_host_i16().expect("host i16"), i16_vals);

        let u16_vals = [0u16, 1, 255, 65535];
        let mut u16_bytes = Vec::with_capacity(u16_vals.len() * 2);
        for v in u16_vals {
            u16_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sb_u16 = StorageBuffer::from_bytes(Device::Cpu, &u16_bytes).expect("u16");
        assert_eq!(sb_u16.copy_to_host_u16().expect("host u16"), u16_vals);

        let u32_vals = [0u32, 42, u32::MAX];
        let mut u32_bytes = Vec::with_capacity(u32_vals.len() * 4);
        for v in u32_vals {
            u32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sb_u32 = StorageBuffer::from_bytes(Device::Cpu, &u32_bytes).expect("u32");
        assert_eq!(sb_u32.copy_to_host_u32().expect("host u32"), u32_vals);

        let u64_vals = [0u64, 9_000_000_000, u64::MAX];
        let mut u64_bytes = Vec::with_capacity(u64_vals.len() * 8);
        for v in u64_vals {
            u64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let sb_u64 = StorageBuffer::from_bytes(Device::Cpu, &u64_bytes).expect("u64");
        assert_eq!(sb_u64.copy_to_host_u64().expect("host u64"), u64_vals);

        // Meta copy_to_device_async preserves zero-byte length and rejects materialization.
        let to_meta = sb_i16
            .copy_to_device_async(Device::Meta, true)
            .expect("cpu to meta");
        assert_eq!(to_meta.device(), Device::Meta);
        assert_eq!(to_meta.byte_len(), i16_bytes.len());
        assert!(matches!(
            to_meta.copy_to_device_async(Device::Cpu, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            to_meta.copy_to_host_i16(),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            to_meta.copy_to_host_u16(),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            to_meta.copy_to_host_u32(),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            to_meta.copy_to_host_u64(),
            Err(FireError::InvalidArgument(_))
        ));

        // Async D2H on mock ROCm buffer returns pinned host buffer with exact bytes.
        let drv = rocm::pool::mock_vram::mock_driver_with_async();
        let ctx = rocm::RocmContext::from_parts(0, drv, None, None, None).expect("mock rocm");
        let rocm_buf = StorageBuffer::Rocm(ctx.alloc_from_bytes(&u32_bytes).expect("rocm alloc"));
        let d2h_async = rocm_buf
            .copy_to_device_async(Device::Cpu, true)
            .expect("rocm async d2h");
        assert!(d2h_async.is_pinned());
        assert_eq!(d2h_async.copy_to_host_u32().expect("d2h u32"), u32_vals);

        // Verify re-exported stream/event/graph symbols compile and work cleanly.
        let cs = current_cuda_stream(0);
        assert!(cs.is_default());
        let rs = current_rocm_stream(0);
        assert!(rs.is_default());
        let _cg = CudaGraph::new(0);
        let _hg = HipGraph::new(0);
    }
}
