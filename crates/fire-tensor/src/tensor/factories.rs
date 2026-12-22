//! Tensor factory constructors (`from_*`, `zeros`, `ones`, `empty`, `full*`, `*_like`,
//! `arange`, `linspace`, random generators, `multinomial`, and `deterministic_sin`).

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use fire_alloc::ExternalCpuBuffer;
use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape, Strides};

use crate::storage::Storage;
use crate::tensor::{checked_byte_len, next_tensor_id, Tensor, TensorInner};

/// Encodes a scalar `f64` value into little-endian bytes for any supported `DType`.
pub(crate) fn encode_scalar(val: f64, dtype: DType) -> ([u8; 16], usize) {
    let mut buf = [0u8; 16];
    match dtype {
        DType::F64 => {
            buf[..8].copy_from_slice(&val.to_le_bytes());
            (buf, 8)
        }
        DType::F32 => {
            buf[..4].copy_from_slice(&(val as f32).to_le_bytes());
            (buf, 4)
        }
        DType::F16 => {
            buf[..2].copy_from_slice(&DType::f32_to_f16_bits(val as f32).to_le_bytes());
            (buf, 2)
        }
        DType::BF16 => {
            buf[..2].copy_from_slice(&DType::f32_to_bf16_bits(val as f32).to_le_bytes());
            (buf, 2)
        }
        DType::F8E4M3Fn => {
            buf[0] = DType::f32_to_f8e4m3fn_bits(val as f32);
            (buf, 1)
        }
        DType::F8E5M2 => {
            buf[0] = DType::f32_to_f8e5m2_bits(val as f32);
            (buf, 1)
        }
        DType::I64 => {
            buf[..8].copy_from_slice(&(val as i64).to_le_bytes());
            (buf, 8)
        }
        DType::I32 => {
            buf[..4].copy_from_slice(&(val as i32).to_le_bytes());
            (buf, 4)
        }
        DType::I16 => {
            buf[..2].copy_from_slice(&(val as i16).to_le_bytes());
            (buf, 2)
        }
        DType::I8 => {
            buf[0] = (val as i8) as u8;
            (buf, 1)
        }
        DType::U64 => {
            buf[..8].copy_from_slice(&(val as u64).to_le_bytes());
            (buf, 8)
        }
        DType::U32 => {
            buf[..4].copy_from_slice(&(val as u32).to_le_bytes());
            (buf, 4)
        }
        DType::U16 => {
            buf[..2].copy_from_slice(&(val as u16).to_le_bytes());
            (buf, 2)
        }
        DType::U8 => {
            buf[0] = val as u8;
            (buf, 1)
        }
        DType::Bool => {
            buf[0] = u8::from(val != 0.0);
            (buf, 1)
        }
        DType::Complex64 => {
            buf[..4].copy_from_slice(&(val as f32).to_le_bytes());
            (buf, 8)
        }
        DType::Complex128 => {
            buf[..8].copy_from_slice(&val.to_le_bytes());
            (buf, 16)
        }
    }
}

/// Encodes an exact 64-bit signed integer scalar into little-endian bytes for any supported `DType`.
pub(crate) fn encode_scalar_i64(val: i64, dtype: DType) -> ([u8; 16], usize) {
    let mut buf = [0u8; 16];
    match dtype {
        DType::I64 => {
            buf[..8].copy_from_slice(&val.to_le_bytes());
            (buf, 8)
        }
        DType::I32 => {
            buf[..4].copy_from_slice(&(val as i32).to_le_bytes());
            (buf, 4)
        }
        DType::I16 => {
            buf[..2].copy_from_slice(&(val as i16).to_le_bytes());
            (buf, 2)
        }
        DType::I8 => {
            buf[0] = (val as i8) as u8;
            (buf, 1)
        }
        DType::U64 => {
            buf[..8].copy_from_slice(&(val as u64).to_le_bytes());
            (buf, 8)
        }
        DType::U32 => {
            buf[..4].copy_from_slice(&(val as u32).to_le_bytes());
            (buf, 4)
        }
        DType::U16 => {
            buf[..2].copy_from_slice(&(val as u16).to_le_bytes());
            (buf, 2)
        }
        DType::U8 => {
            buf[0] = val as u8;
            (buf, 1)
        }
        DType::Bool => {
            buf[0] = u8::from(val != 0);
            (buf, 1)
        }
        DType::F64
        | DType::F32
        | DType::F16
        | DType::BF16
        | DType::F8E4M3Fn
        | DType::F8E5M2
        | DType::Complex64
        | DType::Complex128 => encode_scalar(val as f64, dtype),
    }
}

impl Tensor {
    fn from_typed_slice<T: Copy, const N: usize>(
        data: &[T],
        shape: &[usize],
        dtype: DType,
        device: Device,
        op: &str,
        to_le: impl Fn(T) -> [u8; N],
    ) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.numel();
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, dtype)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &v in data {
                bytes.extend_from_slice(&to_le(v));
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    fn from_f32_sampler(
        shape: &[usize],
        device: Device,
        mut sample: impl FnMut() -> f32,
    ) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, DType::F32)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32));
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for _ in 0..numel {
            bytes.extend_from_slice(&sample().to_le_bytes());
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32))
    }

    /// Creates a contiguous `F32` tensor from host `f32` values on `device`.
    pub fn from_f32(data: &[f32], shape: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(
            data,
            shape,
            DType::F32,
            device,
            "from_f32",
            f32::to_le_bytes,
        )
    }

    /// Creates a contiguous `F64` tensor from host `f64` values on `device`.
    pub fn from_f64(data: &[f64], shape: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(
            data,
            shape,
            DType::F64,
            device,
            "from_f64",
            f64::to_le_bytes,
        )
    }

    /// Creates a contiguous `I32` tensor from host `i32` values on `device`.
    pub fn from_i32(data: &[i32], shape: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(
            data,
            shape,
            DType::I32,
            device,
            "from_i32",
            i32::to_le_bytes,
        )
    }

    /// Creates a contiguous `I64` tensor from host `i64` values on `device`.
    pub fn from_i64(data: &[i64], shape: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(
            data,
            shape,
            DType::I64,
            device,
            "from_i64",
            i64::to_le_bytes,
        )
    }

    /// Creates a contiguous `I16` tensor from host `i16` values on `device`.
    pub fn from_i16(data: &[i16], dims: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(data, dims, DType::I16, device, "from_i16", i16::to_le_bytes)
    }

    /// Creates a contiguous `U16` tensor from host `u16` values on `device`.
    pub fn from_u16(data: &[u16], dims: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(data, dims, DType::U16, device, "from_u16", u16::to_le_bytes)
    }

    /// Creates a contiguous `U32` tensor from host `u32` values on `device`.
    pub fn from_u32(data: &[u32], dims: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(data, dims, DType::U32, device, "from_u32", u32::to_le_bytes)
    }

    /// Creates a contiguous `U64` tensor from host `u64` values on `device`.
    pub fn from_u64(data: &[u64], dims: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(data, dims, DType::U64, device, "from_u64", u64::to_le_bytes)
    }

    /// Creates a contiguous `I8` tensor from host `i8` values on `device`.
    pub fn from_i8(data: &[i8], shape: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(data, shape, DType::I8, device, "from_i8", |v| [v as u8])
    }

    /// Creates a contiguous `Bool` tensor from host `bool` values on `device`.
    pub fn from_bool(data: &[bool], shape: &[usize], device: Device) -> FireResult<Self> {
        Self::from_typed_slice(data, shape, DType::Bool, device, "from_bool", |v| {
            [u8::from(v)]
        })
    }

    /// Creates a contiguous tensor from raw little-endian bytes for `dtype` on `device`.
    pub fn from_bytes(
        bytes: &[u8],
        shape: &[usize],
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let expected = checked_byte_len(shape_obj.numel(), dtype)?;
        if bytes.len() != expected {
            return Err(FireError::ShapeMismatch(format!(
                "from_bytes: expected {expected} bytes for shape {shape_obj} ({dtype}), got {}",
                bytes.len()
            )));
        }
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, expected)?
        } else {
            StorageBuffer::from_bytes(device, bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates a zero-filled tensor of `shape` and `dtype` on `device`.
    pub fn zeros(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let byte_len = checked_byte_len(shape_obj.numel(), dtype)?;
        let buf = StorageBuffer::alloc_zeroed(device, byte_len)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates a safely zeroed pooled tensor of `shape` and `dtype` on `device`.
    pub fn empty(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self> {
        Self::zeros(shape, dtype, device)
    }

    /// Allocates a contiguous pooled tensor matching `self`'s shape, with optional `dtype` and
    /// `device` overrides (matching `torch.empty_like`).
    pub fn empty_like(&self, dtype: Option<DType>, device: Option<Device>) -> FireResult<Self> {
        Self::empty(
            self.dims(),
            dtype.unwrap_or(self.dtype()),
            device.unwrap_or(self.device()),
        )
    }

    /// Constructs a tensor directly from an existing `Storage` and explicit strided layout metadata.
    pub fn from_storage_with_meta(
        storage: Storage,
        shape: Shape,
        strides: Strides,
        storage_offset: usize,
        dtype: DType,
    ) -> Self {
        let weak_storage = storage.downgrade();
        let storage_owner = Some(crate::tensor::make_storage_owner(storage));
        Self {
            inner: Arc::new(TensorInner {
                id: next_tensor_id(),
                storage: weak_storage,
                shape,
                strides,
                storage_offset,
                is_view: false,
                view_base_is_leaf_req_grad: false,
                is_inference: crate::autograd::is_inference_mode(),
                dtype,
                requires_grad: false,
                retains_grad: AtomicBool::new(false),
                has_hooks: AtomicBool::new(false),
                grad_owner_alive: AtomicBool::new(true),
                grad: Mutex::new(None),
                grad_fn: None,
            }),
            storage_owner,
            leaf_grad_owner: None,
        }
    }

    /// Wraps an externally owned CPU buffer (e.g. DLPack or NumPy) as a zero-copy `Tensor`,
    /// validating that all indexed elements lie within the buffer's byte length.
    pub fn from_external_cpu(
        ext: ExternalCpuBuffer,
        shape: Shape,
        strides: Strides,
        offset: usize,
        dtype: DType,
    ) -> FireResult<Self> {
        Self::from_external_cpu_with_readonly(ext, shape, strides, offset, dtype, false)
    }

    /// Wraps an externally owned CPU buffer (e.g. DLPack or NumPy) as a zero-copy `Tensor`
    /// with optional read-only enforcement, validating that all indexed elements lie within
    /// the buffer's byte length.
    pub fn from_external_cpu_with_readonly(
        ext: ExternalCpuBuffer,
        shape: Shape,
        strides: Strides,
        offset: usize,
        dtype: DType,
        read_only: bool,
    ) -> FireResult<Self> {
        let rank = shape.rank();
        if strides.as_slice().len() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "from_external_cpu: strides len {} does not match shape rank {rank}",
                strides.as_slice().len()
            )));
        }
        let numel = shape.checked_numel()?;
        if numel > 0 {
            let mut max_elem = offset;
            for (&dim, &st) in shape.dims().iter().zip(strides.as_slice()) {
                let span = dim.saturating_sub(1).checked_mul(st).ok_or_else(|| {
                    FireError::OutOfBounds("from_external_cpu: stride span overflow".into())
                })?;
                max_elem = max_elem.checked_add(span).ok_or_else(|| {
                    FireError::OutOfBounds("from_external_cpu: element offset overflow".into())
                })?;
            }
            let min_elems = max_elem.checked_add(1).ok_or_else(|| {
                FireError::OutOfBounds("from_external_cpu: element count overflow".into())
            })?;
            let required_bytes = checked_byte_len(min_elems, dtype)?;
            if required_bytes > ext.len() {
                return Err(FireError::OutOfBounds(format!(
                    "from_external_cpu: view requires {required_bytes} bytes, but external buffer has {} bytes",
                    ext.len()
                )));
            }
        } else {
            let offset_bytes = checked_byte_len(offset, dtype)?;
            if offset_bytes > ext.len() {
                return Err(FireError::OutOfBounds(format!(
                    "from_external_cpu: storage offset {offset} ({offset_bytes} bytes) exceeds external buffer length {}",
                    ext.len()
                )));
            }
        }
        let buf = fire_backend::storage_buffer_from_external_cpu(ext);
        let storage = if read_only {
            Storage::from_buffer_read_only(buf)
        } else {
            Storage::from_buffer(buf)
        };
        Ok(Self::from_storage_with_meta(
            storage, shape, strides, offset, dtype,
        ))
    }

    /// Returns the raw CPU data address (including `storage_offset`) as `usize` for zero-copy
    /// DLPack / NumPy interop (returns `DeviceMismatch` for non-CPU tensors).
    pub fn cpu_data_ptr(&self) -> FireResult<usize> {
        if self.device() != Device::Cpu {
            return Err(FireError::DeviceMismatch(format!(
                "cpu_data_ptr() requires a CPU tensor, got {}",
                self.device()
            )));
        }
        let base_ptr =
            self.with_storage(|s| s.with_buffer(fire_backend::storage_buffer_cpu_ptr))?;
        let byte_off = checked_byte_len(self.storage_offset(), self.dtype())?;
        (base_ptr as usize)
            .checked_add(byte_off)
            .ok_or_else(|| FireError::OutOfBounds("cpu_data_ptr(): pointer offset overflow".into()))
    }

    /// Allocates a zero-filled tensor matching `self`'s shape, dtype, and device.
    pub fn zeros_like(&self) -> FireResult<Self> {
        Self::zeros(self.dims(), self.dtype(), self.device())
    }

    /// Allocates a tensor filled with `1` in `dtype` on `device`.
    pub fn ones(shape: &[usize], dtype: DType, device: Device) -> FireResult<Self> {
        Self::full_with_dtype(shape, 1.0, dtype, device)
    }

    /// Allocates a one-filled tensor matching `self`'s shape, dtype, and device.
    pub fn ones_like(&self) -> FireResult<Self> {
        Self::ones(self.dims(), self.dtype(), self.device())
    }

    /// Allocates an `F32` tensor filled with constant `val` on `device`.
    pub fn full(shape: &[usize], val: f32, device: Device) -> FireResult<Self> {
        Self::full_with_dtype(shape, f64::from(val), DType::F32, device)
    }

    pub(crate) fn full_pattern(
        shape: &[usize],
        pat: [u8; 16],
        width: usize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        if matches!(device, Device::Cuda(_)) {
            if numel == 0 || pat[..width].iter().all(|&b| b == 0) {
                let buf = StorageBuffer::alloc_zeroed(device, byte_len)?;
                return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
            }
            if shape_obj.rank() <= 8 {
                let mut buf = StorageBuffer::alloc_uninit_cuda_or_zeroed(device, byte_len)?;
                let strides = Strides::contiguous(&shape_obj);
                fire_backend::run_fill_pattern_strided_cuda(
                    &mut buf, &shape_obj, &strides, 0, pat, width,
                )?;
                return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
            }
        }
        let mut bytes = Vec::with_capacity(byte_len);
        if width == 1 {
            bytes.resize(numel, pat[0]);
        } else {
            let slice = &pat[..width];
            for _ in 0..numel {
                bytes.extend_from_slice(slice);
            }
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates a tensor of `shape` and `dtype` filled with constant `val` on `device`.
    pub fn full_with_dtype(
        shape: &[usize],
        val: f64,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let (pat, width) = encode_scalar(val, dtype);
        Self::full_pattern(shape, pat, width, dtype, device)
    }

    /// Allocates a tensor of `shape` and `dtype` filled with exact 64-bit integer `val` on `device`.
    pub fn full_i64(shape: &[usize], val: i64, dtype: DType, device: Device) -> FireResult<Self> {
        let (pat, width) = encode_scalar_i64(val, dtype);
        Self::full_pattern(shape, pat, width, dtype, device)
    }

    /// Allocates a constant-filled tensor matching `self`'s shape, dtype, and device.
    pub fn full_like(&self, val: f64) -> FireResult<Self> {
        Self::full_with_dtype(self.dims(), val, self.dtype(), self.device())
    }

    /// Creates a 1-D tensor with values in `[start, end)` spaced by `step` (PyTorch parity).
    pub fn arange(
        start: f64,
        end: f64,
        step: f64,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        if !start.is_finite() || !end.is_finite() || !step.is_finite() || step == 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "arange(): start ({start}), end ({end}), and non-zero step ({step}) must be finite"
            )));
        }
        if (step > 0.0 && end < start) || (step < 0.0 && end > start) {
            return Err(FireError::InvalidArgument(
                "upper bound and lower bound inconsistent with step sign".into(),
            ));
        }
        let len = if start == end {
            0usize
        } else {
            let span = (end - start) / step;
            if !span.is_finite() || span < 0.0 || span >= usize::MAX as f64 {
                return Err(FireError::InvalidArgument(format!(
                    "arange(): invalid range ({start}, {end}, {step})"
                )));
            }
            span.ceil() as usize
        };
        let shape_obj = Shape::try_new(&[len])?;
        let byte_len = checked_byte_len(len, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        if matches!(device, Device::Cuda(_)) && len > 0 && !dtype.is_complex() {
            let buf = fire_backend::run_arange_f64_cuda(device, len, start, step, dtype)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for i in 0..len {
            let (pat, width) = encode_scalar(start + (i as f64) * step, dtype);
            bytes.extend_from_slice(&pat[..width]);
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Creates a 1-D tensor with exact integer values in `[start, end)` spaced by `step`.
    pub fn arange_i64(
        start: i64,
        end: i64,
        step: i64,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        if step == 0 {
            return Err(FireError::InvalidArgument(
                "arange_i64(): step cannot be 0".into(),
            ));
        }
        if (step > 0 && end < start) || (step < 0 && end > start) {
            return Err(FireError::InvalidArgument(
                "upper bound and lower bound inconsistent with step sign".into(),
            ));
        }
        let count_i128 = if start == end {
            0i128
        } else if step > 0 {
            (i128::from(end) - i128::from(start) - 1) / i128::from(step) + 1
        } else {
            (i128::from(start) - i128::from(end) - 1) / (-i128::from(step)) + 1
        };
        let len = usize::try_from(count_i128).map_err(|_| {
            FireError::InvalidArgument(format!(
                "arange_i64(): range ({start}, {end}, {step}) overflows usize"
            ))
        })?;
        let shape_obj = Shape::try_new(&[len])?;
        let byte_len = checked_byte_len(len, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        if matches!(device, Device::Cuda(_)) && len > 0 && !dtype.is_complex() {
            let buf = fire_backend::run_arange_i64_cuda(device, len, start, step, dtype)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for i in 0..len {
            let v = (i128::from(start) + (i as i128) * i128::from(step)) as i64;
            let (pat, width) = encode_scalar_i64(v, dtype);
            bytes.extend_from_slice(&pat[..width]);
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Creates a 1-D tensor of `steps` evenly spaced values from `start` to `end` inclusive.
    pub fn linspace(
        start: f64,
        end: f64,
        steps: usize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        let shape_obj = Shape::try_new(&[steps])?;
        let byte_len = checked_byte_len(steps, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        let mut bytes = Vec::with_capacity(byte_len);
        if steps == 1 {
            let (pat, width) = encode_scalar(start, dtype);
            bytes.extend_from_slice(&pat[..width]);
        } else if steps > 1 {
            let denom = (steps - 1) as f64;
            for i in 0..steps {
                let v = if i + 1 == steps {
                    end
                } else {
                    start + (end - start) * (i as f64) / denom
                };
                let (pat, width) = encode_scalar(v, dtype);
                bytes.extend_from_slice(&pat[..width]);
            }
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates an `F32` tensor sampled uniformly in `[0, 1)` using `rng`.
    pub fn rand_with_gen(shape: &[usize], rng: &mut Generator, device: Device) -> FireResult<Self> {
        Self::from_f32_sampler(shape, device, || rng.next_uniform_f32(0.0, 1.0))
    }

    /// Allocates a standard-normal `N(0, 1)` `F32` tensor using `rng`.
    pub fn randn_with_gen(
        shape: &[usize],
        rng: &mut Generator,
        device: Device,
    ) -> FireResult<Self> {
        Self::from_f32_sampler(shape, device, || rng.next_normal_f32())
    }

    /// Allocates a deterministic standard-normal `N(0, 1)` `F32` tensor seeded by `seed`.
    pub fn randn(shape: &[usize], seed: u64, device: Device) -> FireResult<Self> {
        let mut rng = Generator::new(seed);
        Self::randn_with_gen(shape, &mut rng, device)
    }

    /// Allocates an integer tensor with uniform samples in `[low, high)` using `rng`.
    pub fn randint_with_gen(
        shape: &[usize],
        low: i64,
        high: i64,
        dtype: DType,
        rng: &mut Generator,
        device: Device,
    ) -> FireResult<Self> {
        if low >= high {
            return Err(FireError::InvalidArgument(format!(
                "randint(): low ({low}) must be less than high ({high})"
            )));
        }
        let (dtype_min, dtype_max) = match dtype {
            DType::I8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
            DType::U8 => (0, i64::from(u8::MAX)),
            DType::I16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
            DType::U16 => (0, i64::from(u16::MAX)),
            DType::I32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
            DType::U32 => (0, i64::from(u32::MAX)),
            DType::I64 => (i64::MIN, i64::MAX),
            DType::U64 => (0, i64::MAX),
            _ => {
                return Err(FireError::DTypeMismatch(format!(
                    "randint() requires integer dtype, got {dtype}"
                )));
            }
        };
        if low < dtype_min || high - 1 > dtype_max {
            return Err(FireError::InvalidArgument(format!(
                "randint(): range [{low}, {high}) is out of bounds for {dtype} ([{dtype_min}, {dtype_max}])"
            )));
        }
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        let mut bytes = Vec::with_capacity(byte_len);
        for _ in 0..numel {
            let v = rng.next_i64_range(low, high);
            let (pat, width) = encode_scalar_i64(v, dtype);
            bytes.extend_from_slice(&pat[..width]);
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Allocates a tensor of Bernoulli(`p`) samples (`0`/`1` or `false`/`true`) using `rng`.
    pub fn bernoulli_with_gen(
        shape: &[usize],
        p: f32,
        dtype: DType,
        rng: &mut Generator,
        device: Device,
    ) -> FireResult<Self> {
        if !(0.0..=1.0).contains(&p) {
            return Err(FireError::InvalidArgument(format!(
                "bernoulli(): probability p must be in [0, 1], got {p}"
            )));
        }
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, dtype)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, dtype));
        }
        let (zero_pat, width) = encode_scalar(0.0, dtype);
        let (one_pat, _) = encode_scalar(1.0, dtype);
        let mut bytes = Vec::with_capacity(byte_len);
        for _ in 0..numel {
            let pat = if rng.next_bernoulli(p) {
                &one_pat[..width]
            } else {
                &zero_pat[..width]
            };
            bytes.extend_from_slice(pat);
        }
        let buf = StorageBuffer::from_bytes(device, &bytes)?;
        Ok(Self::from_storage_buffer(buf, shape_obj, dtype))
    }

    /// Draws `num_samples` `I32` category indices per row from 1-D `[C]` or 2-D `[B, C]` weights.
    pub fn multinomial(
        &self,
        num_samples: usize,
        replacement: bool,
        rng: &mut Generator,
    ) -> FireResult<Self> {
        if !self.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "multinomial() requires floating-point weights, got {}",
                self.dtype()
            )));
        }
        if num_samples == 0 {
            return Err(FireError::InvalidArgument(
                "multinomial(): num_samples must be > 0".into(),
            ));
        }
        let (num_categories, out_shape) = match self.dims() {
            [c] => (*c, Shape::try_new(&[num_samples])?),
            [b, c] => (*c, Shape::try_new(&[*b, num_samples])?),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "multinomial() expects a 1D or 2D tensor, got shape {}",
                    self.shape()
                )));
            }
        };
        if num_categories == 0 {
            return Err(FireError::InvalidArgument(
                "multinomial(): categories dimension must be > 0".into(),
            ));
        }
        if num_categories > i32::MAX as usize {
            return Err(FireError::InvalidArgument(
                "multinomial(): categories dimension exceeds I32 range".into(),
            ));
        }
        if !replacement && num_samples > num_categories {
            return Err(FireError::InvalidArgument(format!(
                "multinomial(): cannot sample {num_samples} items without replacement from {num_categories} categories"
            )));
        }
        if self.device() == Device::Meta {
            let byte_len = checked_byte_len(out_shape.numel(), DType::I32)?;
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, out_shape, DType::I32));
        }
        if matches!(self.device(), Device::Cuda(_)) {
            let rows = match self.dims() {
                [_] => 1usize,
                [b, _] => *b,
                _ => {
                    return Err(FireError::ShapeMismatch(format!(
                        "multinomial() expects 1D or 2D weights, got shape {}",
                        self.shape()
                    )));
                }
            };
            let total_samples = rows.checked_mul(num_samples).ok_or_else(|| {
                FireError::InvalidArgument("multinomial(): output size overflow".into())
            })?;
            let (shape, buf) = if replacement || num_samples == 1 {
                let mut uniforms = Vec::with_capacity(total_samples);
                for _ in 0..total_samples {
                    uniforms.push(rng.next_uniform_f32(0.0, 1.0));
                }
                self.with_view(|v| {
                    fire_backend::run_multinomial_cuda(
                        v,
                        num_samples,
                        replacement,
                        fire_backend::MultinomialRngInput::Uniforms(&uniforms),
                    )
                })?
            } else {
                let seed = rng.next_u64();
                self.with_view(|v| {
                    fire_backend::run_multinomial_cuda(
                        v,
                        num_samples,
                        replacement,
                        fire_backend::MultinomialRngInput::Seed(seed),
                    )
                })?
            };
            return Ok(Self::from_storage_buffer(buf, shape, DType::I32));
        }

        crate::record_host_fallback(self.device());
        let weights = self.to_f64_vec()?;
        let mut indices = Vec::with_capacity(out_shape.numel());
        for row in weights.chunks_exact(num_categories) {
            sample_multinomial_row(row, num_samples, replacement, rng, &mut indices)?;
        }
        Tensor::from_i32(&indices, out_shape.dims(), self.device())
    }

    /// Allocates a bit-identical deterministic sinusoidal `F32` tensor shared with the oracle.
    pub fn deterministic_sin(
        shape: &[usize],
        seed: f64,
        scale: f64,
        device: Device,
    ) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.numel();
        let byte_len = checked_byte_len(numel, DType::F32)?;
        if device == Device::Meta {
            let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
            return Ok(Self::from_storage_buffer(buf, shape_obj, DType::F32));
        }
        let vals = Generator::deterministic_sin_f32(numel, seed, scale);
        Self::from_f32(&vals, shape, device)
    }
}

fn sample_multinomial_row(
    row: &[f64],
    num_samples: usize,
    replacement: bool,
    rng: &mut Generator,
    out: &mut Vec<i32>,
) -> FireResult<()> {
    let mut total = 0.0f64;
    let mut num_nonzero = 0usize;
    for &w in row {
        if !w.is_finite() || w < 0.0 {
            return Err(FireError::InvalidArgument(
                "multinomial(): weights must be finite and non-negative".into(),
            ));
        }
        if w > 0.0 {
            total += w;
            num_nonzero += 1;
        }
    }
    if total <= 0.0 || !total.is_finite() {
        return Err(FireError::InvalidArgument(
            "multinomial(): row weight sum must be positive and finite".into(),
        ));
    }
    if !replacement && num_samples > num_nonzero {
        return Err(FireError::InvalidArgument(format!(
            "multinomial(): cannot sample {num_samples} items without replacement from {num_nonzero} positive weights"
        )));
    }

    if replacement {
        let mut cdf = Vec::with_capacity(row.len());
        let mut acc = 0.0f64;
        for &w in row {
            acc += w;
            cdf.push(acc / total);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let last_pos = row.iter().rposition(|&w| w > 0.0).unwrap_or(0);
        for _ in 0..num_samples {
            let u = f64::from(rng.next_uniform_f32(0.0, 1.0));
            let pos = cdf.partition_point(|&c| c <= u);
            let chosen = if pos < row.len() && row[pos] > 0.0 {
                pos
            } else {
                last_pos
            };
            out.push(chosen as i32);
        }
        return Ok(());
    }

    // Exact Gumbel-top-k race: ordering by ln(w_i) - ln(-ln(U_i)) matches
    // sequential weighted sampling without replacement in O(C + k log k).
    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(num_nonzero);
    for (idx, &w) in row.iter().enumerate() {
        if w > 0.0 {
            let u = f64::from(rng.next_f32());
            let gumbel = -(-u.ln()).ln();
            scored.push((w.ln() + gumbel, idx));
        }
    }
    let cmp = |a: &(f64, usize), b: &(f64, usize)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
    if num_samples < scored.len() {
        scored.select_nth_unstable_by(num_samples, cmp);
        scored[..num_samples].sort_by(cmp);
    } else {
        scored.sort_by(cmp);
    }
    for &(_, idx) in &scored[..num_samples] {
        out.push(idx as i32);
    }
    Ok(())
}
