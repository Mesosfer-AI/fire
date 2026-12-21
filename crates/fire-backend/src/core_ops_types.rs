//! Core operation enums, storage buffer ownership, tensor views, and CUDA optimizer batch structs.

use std::hash::{Hash, Hasher};

use fire_alloc::PooledCpuBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::igpu::pool::IgpuBuffer;
use crate::{cpu, cpu_pool, cuda, meta, require_igpu, rocm};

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

/// Mutable or read-only storage borrow for one item in [`crate::run_unscale_check_inf_cuda`].
pub enum UnscaleCudaBuf<'a> {
    Mut(&'a mut StorageBuffer),
    Ref(&'a StorageBuffer),
}

/// One contiguous CUDA gradient view passed to [`crate::run_unscale_check_inf_cuda`].
pub struct UnscaleCudaItem<'a> {
    pub buf: UnscaleCudaBuf<'a>,
    pub offset: usize,
    pub numel: usize,
    pub dtype: DType,
    pub read_only: bool,
}

/// Parameters for one batched in-place FP32 CUDA Muon optimizer step via [`crate::run_muon_f32_cuda_step`].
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
