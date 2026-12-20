//! Pluggable CPU, Intel/portable OpenCL 3.0 iGPU, and zero-byte Meta compute backends for Fire.

pub mod cpu;
pub mod cuda;
pub mod dispatch_adv_quant;
pub mod dispatch_adv_vision;
pub mod dispatch_comp_special;
pub mod dispatch_comp_tensor;
pub mod dispatch_cuda_rocm;
mod dispatch_cuda_strided;
pub mod dispatch_dropin;
mod dispatch_ext;
pub mod dispatch_flex_sparse;
pub mod dispatch_gpu_flex_sparse;
pub mod dispatch_gpu_reduce_spatial;
pub mod dispatch_gpu_spatial_bwd;
mod dispatch_hp;
pub mod dispatch_longtail;
pub mod dispatch_med;
pub mod dispatch_surface;
pub mod igpu;
pub mod meta;
pub mod rocm;

pub use dispatch_adv_quant::*;
pub use dispatch_adv_vision::*;
pub use dispatch_comp_special::*;
pub use dispatch_comp_tensor::*;
pub use dispatch_cuda_strided::*;
pub use dispatch_dropin::*;
pub use dispatch_ext::*;
pub use dispatch_flex_sparse::*;
pub use dispatch_hp::*;
pub use dispatch_longtail::*;
pub use dispatch_med::*;
pub use dispatch_surface::*;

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

/// Runs a single in-place AdamW update on separate dense `F32`/`F16`/`BF16` CUDA buffers.
/// Coefficients are `[decay, first_weight, second_weight, bias_correction2, epsilon, negative_step_size]`.
#[allow(clippy::too_many_arguments)]
pub fn run_adamw_f32_cuda(
    param: &mut StorageBuffer,
    grad: &StorageBuffer,
    first: &mut StorageBuffer,
    second: &mut StorageBuffer,
    dtypes: [DType; 4],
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
        dtypes,
        numel,
        coefficients,
    )?;
    if numel != 0 {
        record_cuda_op(ordinal);
    }
    Ok(())
}

/// One parameter, gradient, and moment quadruple (`F32`/`F16`/`BF16`) with 7 FP32 coefficients
/// for batched CUDA AdamW.
///
/// Coefficients are `[decay, first_weight, second_weight, bias_correction2, epsilon, negative_step_size, grad_scale]`.
pub struct AdamwF32MultiItem<'a> {
    pub param: &'a mut StorageBuffer,
    pub grad: &'a StorageBuffer,
    pub first: &'a mut StorageBuffer,
    pub second: &'a mut StorageBuffer,
    pub dtypes: [DType; 4],
    pub numel: usize,
    pub coefficients: [f32; 7],
}

/// Runs a batched in-place scaled AdamW update across packed `F32`/`F16`/`BF16` CUDA buffers on one device.
pub fn run_adamw_f32_multi_cuda(items: &mut [AdamwF32MultiItem<'_>]) -> FireResult<()> {
    if items.is_empty() {
        return Ok(());
    }
    let mut ordinal: Option<usize> = None;
    let mut cuda_items = Vec::with_capacity(items.len());
    for item in items.iter_mut() {
        let (
            StorageBuffer::Cuda(param),
            StorageBuffer::Cuda(grad),
            StorageBuffer::Cuda(first),
            StorageBuffer::Cuda(second),
        ) = (
            &mut *item.param,
            item.grad,
            &mut *item.first,
            &mut *item.second,
        )
        else {
            return Err(FireError::DeviceMismatch(
                "run_adamw_f32_multi_cuda requires CUDA buffers".into(),
            ));
        };
        let ord = *ordinal.get_or_insert_with(|| param.ordinal());
        if param.ordinal() != ord
            || grad.ordinal() != ord
            || first.ordinal() != ord
            || second.ordinal() != ord
        {
            return Err(FireError::DeviceMismatch(format!(
                "run_adamw_f32_multi_cuda requires all buffers on cuda:{ord}"
            )));
        }
        cuda_items.push(cuda::ops_dispatch::CudaAdamwF32MultiItem {
            param,
            grad,
            first,
            second,
            dtypes: item.dtypes,
            numel: item.numel,
            coefficients: item.coefficients,
        });
    }
    let Some(ord) = ordinal else {
        return Ok(());
    };
    let launches =
        cuda::cuda_context_for_ordinal(ord)?.launch_adamw_f32_multi_step(&mut cuda_items)?;
    for _ in 0..launches {
        record_cuda_op(ord);
    }
    Ok(())
}

/// Mutable or read-only storage borrow for one item in [`run_unscale_check_inf_cuda`].
pub enum UnscaleCudaBuf<'a> {
    Mut(&'a mut StorageBuffer),
    Ref(&'a StorageBuffer),
}

/// One contiguous CUDA gradient view passed to [`run_unscale_check_inf_cuda`].
pub struct UnscaleCudaItem<'a> {
    pub buf: UnscaleCudaBuf<'a>,
    pub offset: usize,
    pub numel: usize,
    pub dtype: DType,
    pub read_only: bool,
}

/// Runs batched CUDA `GradScaler` unscaling and `Inf`/`NaN` overflow detection across contiguous
/// `F32`/`F16`/`BF16` views on a single CUDA device.
pub fn run_unscale_check_inf_cuda(
    items: &mut [UnscaleCudaItem<'_>],
    inv_scale: f32,
) -> FireResult<bool> {
    if !inv_scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "run_unscale_check_inf_cuda: inv_scale must be finite, got {inv_scale}"
        )));
    }
    if items.is_empty() {
        return Ok(false);
    }
    let mut ordinal: Option<usize> = None;
    let mut cuda_items = Vec::with_capacity(items.len());
    for item in items.iter_mut() {
        let (cuda_buf, buf_ord) = match &mut item.buf {
            UnscaleCudaBuf::Mut(StorageBuffer::Cuda(buf)) => {
                let o = buf.ordinal();
                (cuda::ops_dispatch::CudaUnscaleBuf::Mut(buf), o)
            }
            UnscaleCudaBuf::Ref(StorageBuffer::Cuda(buf)) => {
                let o = buf.ordinal();
                (cuda::ops_dispatch::CudaUnscaleBuf::Ref(buf), o)
            }
            _ => {
                return Err(FireError::DeviceMismatch(
                    "run_unscale_check_inf_cuda requires CUDA buffers".into(),
                ));
            }
        };
        let ord = *ordinal.get_or_insert(buf_ord);
        if buf_ord != ord {
            return Err(FireError::DeviceMismatch(format!(
                "run_unscale_check_inf_cuda requires all buffers on cuda:{ord}"
            )));
        }
        cuda_items.push(cuda::ops_dispatch::CudaUnscaleItem {
            buf: cuda_buf,
            offset: item.offset,
            numel: item.numel,
            dtype: item.dtype,
            read_only: item.read_only,
        });
    }
    let Some(ord) = ordinal else {
        return Ok(false);
    };
    let (found_inf, launches) = cuda::cuda_context_for_ordinal(ord)?
        .launch_unscale_check_inf(&mut cuda_items, inv_scale)?;
    for _ in 0..launches {
        record_cuda_op(ord);
    }
    Ok(found_inf)
}

/// Parameters for one batched in-place FP32 CUDA Muon optimizer step via [`run_muon_f32_cuda_step`].
pub struct MuonF32CudaParams<'a> {
    pub weights: &'a mut StorageBuffer,
    pub mom: &'a mut StorageBuffer,
    pub var: &'a mut StorageBuffer,
    pub work: &'a mut StorageBuffer,
    pub grads: &'a [(&'a StorageBuffer, usize)],
    pub start_idx: usize,
    pub rows: usize,
    pub cols: usize,
    pub mu: f32,
    pub beta: f32,
    pub lr: f32,
    pub wd: f32,
    pub coeffs: &'a [[f32; 3]],
    pub steps: usize,
    pub chunk: usize,
    pub compact: bool,
    pub tc_level: u8,
    pub grad_scale: f32,
}

/// Runs a batched in-place FP32 CUDA Muon optimizer step across stacked weights/moments/variance,
/// scratch workspace, and per-matrix gradient views on a single CUDA device.
pub fn run_muon_f32_cuda_step(params: &mut MuonF32CudaParams<'_>) -> FireResult<()> {
    if params.grads.is_empty() {
        return Ok(());
    }
    let (
        StorageBuffer::Cuda(weights),
        StorageBuffer::Cuda(mom),
        StorageBuffer::Cuda(var),
        StorageBuffer::Cuda(work),
    ) = (
        &mut *params.weights,
        &mut *params.mom,
        &mut *params.var,
        &mut *params.work,
    )
    else {
        return Err(FireError::DeviceMismatch(
            "run_muon_f32_cuda_step requires CUDA buffers".into(),
        ));
    };
    let ord = weights.ordinal();
    if mom.ordinal() != ord || var.ordinal() != ord || work.ordinal() != ord {
        return Err(FireError::DeviceMismatch(format!(
            "run_muon_f32_cuda_step requires all buffers on cuda:{ord}"
        )));
    }
    let mut cuda_grads = Vec::with_capacity(params.grads.len());
    for &(grad_buf, grad_off) in params.grads {
        let StorageBuffer::Cuda(g) = grad_buf else {
            return Err(FireError::DeviceMismatch(
                "run_muon_f32_cuda_step requires CUDA gradient buffers".into(),
            ));
        };
        if g.ordinal() != ord {
            return Err(FireError::DeviceMismatch(format!(
                "run_muon_f32_cuda_step requires all buffers on cuda:{ord}"
            )));
        }
        cuda_grads.push((g, grad_off));
    }
    let mut cuda_params = cuda::ops_dispatch::CudaMuonStepParams {
        weights,
        mom,
        var,
        work,
        grads: &cuda_grads,
        start_idx: params.start_idx,
        rows: params.rows,
        cols: params.cols,
        mu: params.mu,
        beta: params.beta,
        lr: params.lr,
        wd: params.wd,
        coeffs: params.coeffs,
        steps: params.steps,
        chunk: params.chunk,
        compact: params.compact,
        tc_level: params.tc_level,
        grad_scale: params.grad_scale,
    };
    let launches = cuda::cuda_context_for_ordinal(ord)?.launch_muon_f32_step(&mut cuda_params)?;
    for _ in 0..launches {
        record_cuda_op(ord);
    }
    Ok(())
}

#[cfg(test)]
mod lib_tests;
