//! OpenCL 3.0 NEO integrated/portable GPU backend with pooled memory and two-tier kernel caching.

pub mod cache;
pub mod dropin_kernels;
pub mod dropin_ops;
pub mod ffi;
pub mod flex_sparse_kernels;
pub mod flex_sparse_ops;
pub mod kernels;
pub mod kernels_comp_tensor;
pub mod kernels_ext;
pub mod kernels_fft;
pub mod kernels_grid_pool_adv;
pub mod kernels_hp;
pub mod kernels_losses_act;
pub mod kernels_quant_adv;
pub mod kernels_spatial;
pub mod kernels_special;
pub mod longtail_kernels;
pub mod longtail_ops;
pub mod pool;
pub mod surface_kernels;
pub mod surface_ops;

use std::mem::size_of;
use std::ptr;
use std::sync::{Arc, Mutex};

use fire_alloc::MemoryStatsSnapshot;
use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::fused::validate_int8_linear;
use crate::igpu::cache::KernelCache;
use crate::igpu::ffi::{
    cl_check, ClBool, ClCommandQueue, ClDeviceId, ClDeviceType, ClInt, ClKernel, ClMem,
    ClPlatformId, ClUint, OpenClLib, CL_DEVICE_HOST_UNIFIED_MEMORY, CL_DEVICE_MAX_WORK_GROUP_SIZE,
    CL_DEVICE_NAME, CL_DEVICE_TYPE_ALL, CL_DEVICE_TYPE_GPU, CL_DRIVER_VERSION, CL_SUCCESS,
};
use crate::igpu::kernels::{
    binary_op_code, build_fused_opencl_source, int_dtype_code, matmul_tiled_source, unary_op_code,
    ARGMAX_SRC, BINARY_BROADCAST_SRC, BINARY_DENSE_SRC, BINARY_INT_DENSE_SRC,
    CAST_F32_TO_DTYPE_SRC, FILL_FLOAT_SRC, INT8_LINEAR_SRC, REDUCE_INT_SRC, REDUCE_SRC,
    RMS_NORM_SRC, SOFTMAX_SRC, STRIDED_COPY_BYTES_ND_SRC, STRIDED_COPY_BYTES_SRC, UNARY_INT_SRC,
    UNARY_SRC,
};
use crate::igpu::pool::{IgpuBuffer, IgpuSlabPool, OpenClHandle};
use crate::{BinaryOp, FusedStep, ReduceOp, StorageBuffer, TensorView, UnaryOp};

const CL_DEVICE_EXTENSIONS: ClUint = 0x1030;

/// Thread-safe OpenCL iGPU runtime owning the device handle, slab pool, and compiled kernel cache.
pub struct IgpuContext {
    pub(crate) handle: Arc<OpenClHandle>,
    pub(crate) pool: Arc<IgpuSlabPool>,
    cache: Mutex<KernelCache>,
    fp64_supported: bool,
}

impl IgpuContext {
    /// Probes for an OpenCL GPU device, initializes context + command queue, and returns an `Arc`.
    pub fn try_new() -> FireResult<Arc<Self>> {
        let lib = Arc::new(OpenClLib::load()?);
        let dev = discover_gpu_device(&lib)?;

        let mut err: ClInt = 0;
        // SAFETY: `&dev.device` is a valid discovered OpenCL GPU device ID.
        let context = unsafe {
            (lib.cl_create_context)(
                ptr::null(),
                1,
                &dev.device,
                ptr::null(),
                ptr::null_mut(),
                &mut err,
            )
        };
        cl_check(err, "clCreateContext")?;
        if context.is_null() {
            return Err(FireError::BackendUnavailable(
                "clCreateContext returned null context".into(),
            ));
        }

        let queue = match create_command_queue(&lib, context, dev.device) {
            Ok(q) => q,
            Err(e) => {
                // SAFETY: `context` was just created and is being cleaned up on error.
                unsafe {
                    let _ = (lib.cl_release_context)(context);
                }
                return Err(e);
            }
        };

        let handle = Arc::new(OpenClHandle {
            lib,
            device: dev.device,
            context,
            queue: Mutex::new(queue),
            device_name: dev.name,
            driver_version: dev.driver_version,
            host_unified: dev.host_unified,
            max_work_group_size: dev.max_work_group_size,
        });
        let pool = IgpuSlabPool::new(Arc::clone(&handle));
        let cache = Mutex::new(KernelCache::new(Arc::clone(&handle)));

        Ok(Arc::new(Self {
            handle,
            pool,
            cache,
            fp64_supported: dev.fp64_supported,
        }))
    }

    pub fn device_name(&self) -> &str {
        &self.handle.device_name
    }

    pub fn host_unified(&self) -> bool {
        self.handle.host_unified
    }

    /// Returns `true` if the OpenCL device advertises the `cl_khr_fp64` extension.
    pub fn supports_fp64(&self) -> bool {
        self.fp64_supported
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> FireResult<IgpuBuffer> {
        self.pool.alloc_zeroed(bytes)
    }

    pub fn alloc_from_bytes(&self, data: &[u8]) -> FireResult<IgpuBuffer> {
        self.pool.alloc_from_bytes(data)
    }

    /// Copies all bytes from `src` to `dst` directly on device using `clEnqueueCopyBuffer`.
    pub fn copy_buffer(&self, src: &IgpuBuffer, dst: &mut IgpuBuffer) -> FireResult<()> {
        self.pool.copy_buffer(src, dst)
    }

    pub fn memory_stats(&self) -> MemoryStatsSnapshot {
        self.pool.stats()
    }

    pub fn reset_peak_memory(&self) {
        self.pool.reset_peak();
    }

    pub fn empty_cache(&self) {
        self.pool.empty_cache();
    }

    pub fn clear_kernel_cache(&self) {
        // Lock queue before cache so no in-flight kernel uses handles being released.
        let _queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache.clear();
    }

    /// Blocks until all queued OpenCL commands on the iGPU queue complete (`clFinish`).
    pub fn synchronize(&self) -> FireResult<()> {
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        // SAFETY: `queue` is a valid OpenCL command queue serialized by holding `queue_guard`.
        let st = unsafe { (self.handle.lib.cl_finish)(queue) };
        drop(queue_guard);
        cl_check(st, "clFinish")
    }

    /// Materializes any contiguous or strided/broadcast iGPU view of any dtype and rank natively on device.
    pub(crate) fn materialize_contiguous(
        &self,
        view: TensorView<'_>,
    ) -> FireResult<Option<(IgpuBuffer, u64, bool)>> {
        let src = require_igpu_buf(&view)?;
        let elem_size = view.dtype.byte_size();
        let numel = view.shape.numel();
        let out_bytes = numel * elem_size;

        if numel == 0 {
            return Ok(Some((self.pool.alloc_zeroed(0)?, 0, true)));
        }

        if view.is_contiguous() {
            let start = view
                .offset
                .checked_mul(elem_size)
                .ok_or_else(|| FireError::OutOfBounds("Contiguous view offset overflow".into()))?;
            let end = start
                .checked_add(out_bytes)
                .ok_or_else(|| FireError::OutOfBounds("Contiguous view end overflow".into()))?;
            if end > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "Contiguous iGPU view {start}..{end} exceeds buffer length {}",
                    src.len()
                )));
            }
            let out = self.pool.alloc_uninit(out_bytes)?;
            self.pool
                .copy_buffer_range(src, start, &out, 0, out_bytes)?;
            return Ok(Some((out, 0, true)));
        }

        let (out, cu, hit) =
            self.strided_copy_any(src, elem_size, view.offset, view.shape, view.strides)?;
        Ok(Some((out, cu, hit)))
    }

    /// Runs a unary op natively on iGPU for `F32`, `F16`, `BF16`, and integer dtypes (`Neg`/`Abs`/`Sign`).
    pub fn run_unary(&self, op: UnaryOp, x: TensorView<'_>) -> FireResult<(IgpuBuffer, u64, bool)> {
        if x.dtype.is_integer() {
            if !matches!(op, UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign) {
                return Err(FireError::DTypeMismatch(format!(
                    "OpenCL iGPU integer unary kernel only supports Neg, Abs, and Sign; got {op:?} for {}",
                    x.dtype
                )));
            }
            let int_code = int_dtype_code(x.dtype)?;
            let elem_size = x.dtype.byte_size();
            let numel = x.shape.numel();
            if numel == 0 {
                return Ok((self.pool.alloc_zeroed(0)?, 0, true));
            }
            let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
            let out = self.pool.alloc_uninit(numel * elem_size)?;
            let out_mem = require_raw_mem(&out)?;
            let n_u32 = to_u32(numel, "unary_int numel")?;
            let code = unary_op_code(op);
            let (compile_us, hit) =
                self.launch_cached_kernel("unary_int", UNARY_INT_SRC, &[numel], None, |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, code)?;
                    ctx.set_arg_i32(k, 5, int_code)
                })?;
            return Ok((out, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "unary numel")?;
        let code = unary_op_code(op);

        let (compile_us, hit) =
            self.launch_cached_kernel("unary_float", UNARY_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, code)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            })?;
        Ok((out, compile_us, hit))
    }

    /// Runs a binary op with native OpenCL broadcasting and fast dense path for `F32`, `F16`, `BF16`, and integer dtypes.
    pub fn run_binary(
        &self,
        op: BinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Binary op dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let is_int = a.dtype.is_integer();
        let dtype_code = if is_int {
            int_dtype_code(a.dtype)?
        } else {
            float_dtype_code(a.dtype)?
        };
        let elem_size = a.dtype.byte_size();
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, out_shape, &b_strides, elem_size, b_buf.len())?;

        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "binary numel")?;
        let code = binary_op_code(op);

        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        let (dense_name, dense_src) = if is_int {
            ("binary_dense_int", BINARY_INT_DENSE_SRC)
        } else {
            ("binary_dense_float", BINARY_DENSE_SRC)
        };
        let div0_buf = if is_int {
            Some(if op == BinaryOp::Div {
                self.pool.alloc_zeroed(4)?
            } else {
                self.pool.alloc_uninit(4)?
            })
        } else {
            None
        };
        let div0_mem = div0_buf.as_ref().map(require_raw_mem).transpose()?;

        let (compile_us, hit) = if dense_same_shape {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "binary a_off")?;
            let b_off = to_u32(b.offset, "binary b_off")?;
            self.launch_cached_kernel(dense_name, dense_src, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, a_off)?;
                ctx.set_arg_u32(k, 4, b_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_i32(k, 7, dtype_code)?;
                if let Some(dm) = div0_mem {
                    ctx.set_arg_mem(k, 8, dm)?;
                }
                Ok(())
            })?
        } else if out_shape.rank() <= 6 {
            let (bcast_name, bcast_src) = if is_int {
                ("binary_broadcast_int", BINARY_INT_DENSE_SRC)
            } else {
                ("binary_broadcast_float", BINARY_BROADCAST_SRC)
            };
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "binary a_off")?;
            let b_off = to_u32(b.offset, "binary b_off")?;
            let dims6 = pack_u32_6(out_shape.dims(), "binary dims")?;
            let as6 = pack_u32_6(a_strides.as_slice(), "binary a_strides")?;
            let bs6 = pack_u32_6(b_strides.as_slice(), "binary b_strides")?;
            let rank = to_u32(out_shape.rank(), "binary rank")?;
            self.launch_cached_kernel(bcast_name, bcast_src, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, rank)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, code)?;
                ctx.set_arg_i32(k, 8, dtype_code)?;
                for i in 0..6 {
                    ctx.set_arg_u32(k, (9 + i) as u32, dims6[i])?;
                    ctx.set_arg_u32(k, (15 + i) as u32, as6[i])?;
                    ctx.set_arg_u32(k, (21 + i) as u32, bs6[i])?;
                }
                if let Some(dm) = div0_mem {
                    ctx.set_arg_mem(k, 27, dm)?;
                }
                Ok(())
            })?
        } else {
            // Rank > 6 broadcast path: materialize both expanded views on device, then run dense kernel.
            let (a_mat, _, _) =
                self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_strides)?;
            let (b_mat, _, _) =
                self.strided_copy_any(b_buf, elem_size, b.offset, out_shape, &b_strides)?;
            let a_mem = require_raw_mem(&a_mat)?;
            let b_mem = require_raw_mem(&b_mat)?;
            self.launch_cached_kernel(dense_name, dense_src, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_i32(k, 7, dtype_code)?;
                if let Some(dm) = div0_mem {
                    ctx.set_arg_mem(k, 8, dm)?;
                }
                Ok(())
            })?
        };

        if is_int && op == BinaryOp::Div {
            if let Some(buf) = div0_buf {
                let bytes = buf.read_to_host_bytes()?;
                if bytes.len() >= 4
                    && u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) != 0
                {
                    return Err(FireError::InvalidArgument(
                        "binary Div: integer division by zero".into(),
                    ));
                }
            }
        }
        Ok((out, compile_us, hit))
    }

    /// Runs axis reduction (`Sum`, `Mean`, Welford `Var`, `Max`) natively on iGPU for `F32`, `F16`, `BF16`,
    /// plus integer `Sum` and `Max` across all 8 integer dtypes.
    pub fn run_reduce(
        &self,
        op: ReduceOp,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if x.dtype.is_integer() {
            let int_op_code = match op {
                ReduceOp::Sum => 0u32,
                ReduceOp::Max => 2u32,
                ReduceOp::Mean | ReduceOp::Var => {
                    return Err(FireError::DTypeMismatch(format!(
                        "OpenCL iGPU integer reduction does not support {op:?} for {}",
                        x.dtype
                    )));
                }
            };
            return self.run_int_reduce(x, dim, keepdim, int_op_code, x.dtype);
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 && matches!(op, ReduceOp::Max) {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if reduce_len == 0 {
            let fill_val = match op {
                ReduceOp::Sum => 0.0f32,
                ReduceOp::Mean | ReduceOp::Var => f32::NAN,
                ReduceOp::Max => {
                    return Err(FireError::InvalidArgument(
                        "Cannot compute max over an empty dimension".into(),
                    ));
                }
            };
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, fill_val)?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let op_code: u32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Var => 2,
            ReduceOp::Max => 3,
        };

        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "reduce outer")?;
        let len_u32 = to_u32(reduce_len, "reduce len")?;
        let inner_u32 = to_u32(inner, "reduce inner")?;
        let _ = to_u32(total, "reduce total")?;

        let (compile_us, hit) =
            self.launch_cached_kernel("reduce_float", REDUCE_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, op_code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            })?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs axis integer reduction (`op_code`: `0=Sum, 1=Prod, 2=Max, 3=Min`) natively on iGPU
    /// across all 8 integer dtypes with configurable integer `out_dtype`.
    pub fn run_int_reduce(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        op_code: u32,
        out_dtype: DType,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let in_code = int_dtype_code(x.dtype)?;
        let out_code = int_dtype_code(out_dtype)?;
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 && (op_code == 2 || op_code == 3) {
            return Err(FireError::InvalidArgument(
                "Cannot compute max/min over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        let out_elem = out_dtype.byte_size();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if reduce_len == 0 {
            if op_code == 0 {
                return Ok((
                    out_shape,
                    self.pool.alloc_zeroed(out_numel * out_elem)?,
                    0,
                    true,
                ));
            }
            let mut out = self.pool.alloc_zeroed(out_numel * out_elem)?;
            let full_strides = Strides::contiguous(&out_shape);
            let (cu, hit) =
                self.run_fill_strided(&mut out, &out_shape, &full_strides, 0, out_dtype, 1.0)?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;

        let out = self.pool.alloc_uninit(out_numel * out_elem)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "reduce_int outer")?;
        let len_u32 = to_u32(reduce_len, "reduce_int len")?;
        let inner_u32 = to_u32(inner, "reduce_int inner")?;
        let _ = to_u32(total, "reduce_int total")?;

        let (compile_us, hit) =
            self.launch_cached_kernel("reduce_int", REDUCE_INT_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, op_code)?;
                ctx.set_arg_i32(k, 7, in_code)?;
                ctx.set_arg_i32(k, 8, out_code)
            })?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs axis `argmax` natively on iGPU for `F32`, `F16`, `BF16`, and all 8 integer dtypes,
    /// outputting compact `DType::I32` indices.
    pub fn run_argmax(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute argmax over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;

        let out = self.pool.alloc_uninit(out_numel * 4)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "argmax outer")?;
        let len_u32 = to_u32(reduce_len, "argmax len")?;
        let inner_u32 = to_u32(inner, "argmax inner")?;
        let _ = to_u32(total, "argmax total")?;

        if x.dtype.is_integer() {
            let int_code = int_dtype_code(x.dtype)?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 0u32)?;
                    ctx.set_arg_u32(k, 8, 0u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, out, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("argmax_float", ARGMAX_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            })?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs numerically stable `softmax` or `log_softmax` along any axis natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_softmax(
        &self,
        x: TensorView<'_>,
        dim: usize,
        log: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "Softmax dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let reduce_len = dims[dim];
        let inner: usize = dims[dim + 1..].iter().product();
        let total_slices = outer * inner;

        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "softmax outer")?;
        let len_u32 = to_u32(reduce_len, "softmax reduce_len")?;
        let inner_u32 = to_u32(inner, "softmax inner")?;
        let _ = to_u32(total_slices, "softmax total_slices")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "softmax_float",
            SOFTMAX_SRC,
            &[total_slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, u32::from(log))?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out, compile_us, hit))
    }

    /// Runs local-memory tiled 2D or 3D batched matrix multiplication natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_matmul(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Matmul dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        let out_shape = Shape::matmul_output(a.shape, b.shape)?;
        let (batch, m, k, n) = if a.shape.rank() == 2 {
            (1, a.shape.dims()[0], a.shape.dims()[1], b.shape.dims()[1])
        } else {
            (
                a.shape.dims()[0],
                a.shape.dims()[1],
                a.shape.dims()[2],
                b.shape.dims()[2],
            )
        };

        let out_bytes = out_shape.numel() * elem_size;
        if batch == 0 || m == 0 || n == 0 || k == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, elem_size, b_buf.len())?;

        let a_s = a.strides.as_slice();
        let b_s = b.strides.as_slice();
        let (sa_b, sa_r, sa_c) = if a.shape.rank() == 2 {
            (0, a_s[0], a_s[1])
        } else {
            (a_s[0], a_s[1], a_s[2])
        };
        let (sb_b, sb_r, sb_c) = if b.shape.rank() == 2 {
            (0, b_s[0], b_s[1])
        } else {
            (b_s[0], b_s[1], b_s[2])
        };

        let a_mem = require_raw_mem(a_buf)?;
        let b_mem = require_raw_mem(b_buf)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let tile = self.tile_size_2d();
        let src = matmul_tiled_source(tile);
        let global = [n.div_ceil(tile) * tile, m.div_ceil(tile) * tile, batch];
        let local = [tile, tile, 1];

        let batch_u32 = to_u32(batch, "matmul batch")?;
        let m_u32 = to_u32(m, "matmul M")?;
        let n_u32 = to_u32(n, "matmul N")?;
        let k_u32 = to_u32(k, "matmul K")?;
        let a_off_u32 = to_u32(a.offset, "matmul a_off")?;
        let sa_b_u32 = to_u32(sa_b, "matmul sa_b")?;
        let sa_r_u32 = to_u32(sa_r, "matmul sa_r")?;
        let sa_c_u32 = to_u32(sa_c, "matmul sa_c")?;
        let b_off_u32 = to_u32(b.offset, "matmul b_off")?;
        let sb_b_u32 = to_u32(sb_b, "matmul sb_b")?;
        let sb_r_u32 = to_u32(sb_r, "matmul sb_r")?;
        let sb_c_u32 = to_u32(sb_c, "matmul sb_c")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "matmul_tiled_float",
            &src,
            &global,
            Some(&local),
            |ctx, k_handle| {
                ctx.set_arg_mem(k_handle, 0, a_mem)?;
                ctx.set_arg_mem(k_handle, 1, b_mem)?;
                ctx.set_arg_mem(k_handle, 2, out_mem)?;
                ctx.set_arg_u32(k_handle, 3, batch_u32)?;
                ctx.set_arg_u32(k_handle, 4, m_u32)?;
                ctx.set_arg_u32(k_handle, 5, n_u32)?;
                ctx.set_arg_u32(k_handle, 6, k_u32)?;
                ctx.set_arg_u32(k_handle, 7, a_off_u32)?;
                ctx.set_arg_u32(k_handle, 8, sa_b_u32)?;
                ctx.set_arg_u32(k_handle, 9, sa_r_u32)?;
                ctx.set_arg_u32(k_handle, 10, sa_c_u32)?;
                ctx.set_arg_u32(k_handle, 11, b_off_u32)?;
                ctx.set_arg_u32(k_handle, 12, sb_b_u32)?;
                ctx.set_arg_u32(k_handle, 13, sb_r_u32)?;
                ctx.set_arg_u32(k_handle, 14, sb_c_u32)?;
                ctx.set_arg_i32(k_handle, 15, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs fused `RMSNorm` along the last dimension natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_rms_norm(
        &self,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_rms_norm_opt(x, Some(weight), eps)
    }

    /// Runs fused `RMSNorm` with optional learnable `weight` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_rms_norm_opt(
        &self,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let Some(&d) = x.shape.dims().last() else {
            return Err(FireError::ShapeMismatch(
                "RMSNorm requires input rank >= 1".into(),
            ));
        };
        if let Some(w) = weight {
            if w.dtype != x.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "RMSNorm dtype mismatch: {} vs {}",
                    x.dtype, w.dtype
                )));
            }
            if w.shape.dims() != [d] {
                return Err(FireError::ShapeMismatch(format!(
                    "RMSNorm weight shape {} must match last dim [{d}]",
                    w.shape
                )));
            }
        }
        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            return Ok((self.pool.alloc_zeroed(numel * elem_size)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, has_weight, _w_tmp) = match weight {
            Some(w) => {
                let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
                (wm, wo, 1u32, wt)
            }
            None => (x_mem, 0u32, 0u32, None),
        };

        let rows = numel / d;
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let rows_u32 = to_u32(rows, "rms_norm rows")?;
        let d_u32 = to_u32(d, "rms_norm d")?;

        let (compile_us, hit) =
            self.launch_cached_kernel("rms_norm_float", RMS_NORM_SRC, &[rows], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, has_weight)?;
                ctx.set_arg_u32(k, 6, rows_u32)?;
                ctx.set_arg_u32(k, 7, d_u32)?;
                ctx.set_arg_f32(k, 8, eps)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            })?;
        Ok((out, compile_us, hit))
    }

    /// Runs weight-only symmetric Int8 linear natively on iGPU (`F32`/`F16`/`BF16` activations).
    pub(crate) fn run_int8_linear(
        &self,
        x: TensorView<'_>,
        w_q: TensorView<'_>,
        scales: TensorView<'_>,
        bias: Option<TensorView<'_>>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let (m, n, k, out_shape) = validate_int8_linear(&x, &w_q, &scales, bias.as_ref())?;
        if m == 0 || n == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (s_mem, s_off, _s_tmp) = self.ensure_contiguous_igpu(scales)?;
        let (x_mem, x_off, _x_tmp) = if k > 0 {
            self.ensure_contiguous_igpu(x)?
        } else {
            (s_mem, 0u32, None)
        };
        let (w_mem, w_off, _w_tmp) = if k > 0 {
            self.ensure_contiguous_igpu(w_q)?
        } else {
            (s_mem, 0u32, None)
        };
        let (b_mem, b_off, has_bias, _b_tmp) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (s_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(out_shape.numel() * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let m_u32 = to_u32(m, "int8 M")?;
        let n_u32 = to_u32(n, "int8 N")?;
        let k_u32 = to_u32(k, "int8 K")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "int8_linear_float",
            INT8_LINEAR_SRC,
            &[n, m],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, w_mem)?;
                ctx.set_arg_mem(kh, 2, s_mem)?;
                ctx.set_arg_mem(kh, 3, b_mem)?;
                ctx.set_arg_u32(kh, 4, has_bias)?;
                ctx.set_arg_mem(kh, 5, out_mem)?;
                ctx.set_arg_u32(kh, 6, x_off)?;
                ctx.set_arg_u32(kh, 7, w_off)?;
                ctx.set_arg_u32(kh, 8, s_off)?;
                ctx.set_arg_u32(kh, 9, b_off)?;
                ctx.set_arg_u32(kh, 10, m_u32)?;
                ctx.set_arg_u32(kh, 11, n_u32)?;
                ctx.set_arg_u32(kh, 12, k_u32)?;
                ctx.set_arg_i32(kh, 13, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Precompiles and caches the dynamic OpenCL C shader for a fused pointwise chain.
    pub(crate) fn precompile_fused_pointwise(
        &self,
        steps: &[FusedStep],
        num_inputs: usize,
    ) -> FireResult<(u64, bool)> {
        let src = build_fused_opencl_source(steps, num_inputs);
        self.precompile_kernel("fused_pointwise", &src)
    }

    /// Compiles/reuses and executes a single fused OpenCL C kernel for `steps` over `inputs` (`F32`/`F16`/`BF16`).
    pub(crate) fn run_fused_pointwise(
        &self,
        steps: &[FusedStep],
        inputs: &[TensorView<'_>],
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype = inputs.first().map_or(DType::F32, |v| v.dtype);
        let dtype_code = float_dtype_code(dtype)?;
        let elem_size = dtype.byte_size();
        let numel = out_shape.numel();
        let src = build_fused_opencl_source(steps, inputs.len());
        if numel == 0 {
            let (cu, hit) = self.precompile_kernel("fused_pointwise", &src)?;
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        }

        let mut temp_bufs: Vec<IgpuBuffer> = Vec::new();
        let mut input_mems: Vec<ClMem> = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let expanded = inp.strides.expand(inp.shape, out_shape)?;
            let src_buf = require_igpu_buf(inp)?;
            validate_view_bounds(inp.offset, out_shape, &expanded, elem_size, src_buf.len())?;
            if inp.shape == out_shape && inp.is_dense_zero_offset() {
                input_mems.push(require_raw_mem(src_buf)?);
            } else {
                let (mat, _, _) =
                    self.strided_copy_any(src_buf, elem_size, inp.offset, out_shape, &expanded)?;
                input_mems.push(require_raw_mem(&mat)?);
                temp_bufs.push(mat);
            }
        }

        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "fused numel")?;

        let (compile_us, hit) =
            self.launch_cached_kernel("fused_pointwise", &src, &[numel], None, |ctx, k| {
                for (idx, &mem) in input_mems.iter().enumerate() {
                    ctx.set_arg_mem(k, idx as u32, mem)?;
                }
                ctx.set_arg_mem(k, input_mems.len() as u32, out_mem)?;
                ctx.set_arg_u32(k, (input_mems.len() + 1) as u32, n_u32)?;
                ctx.set_arg_i32(k, (input_mems.len() + 2) as u32, dtype_code)
            })?;
        drop(temp_bufs);
        Ok((out, compile_us, hit))
    }

    /// Precompiles a kernel into `self.cache` without exposing a raw `ClKernel` outside the lock.
    pub(crate) fn precompile_kernel(&self, name: &str, src: &str) -> FireResult<(u64, bool)> {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let (_, compile_us, hit) = cache.get_or_build(name, src)?;
        Ok((compile_us, hit))
    }

    /// Looks up or compiles a cached kernel and executes it atomically under the `queue -> cache`
    /// lock order (matching [`Self::clear_kernel_cache`]), eliminating any UAF race between kernel
    /// launch and cache eviction.
    pub(crate) fn launch_cached_kernel<F>(
        &self,
        name: &str,
        src: &str,
        global: &[usize],
        local: Option<&[usize]>,
        bind_args: F,
    ) -> FireResult<(u64, bool)>
    where
        F: FnOnce(&Self, ClKernel) -> FireResult<()>,
    {
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let (kernel, compile_us, hit) = cache.get_or_build(name, src)?;
        bind_args(self, kernel)?;
        let queue = *queue_guard;
        let local_ptr = local.map_or(ptr::null(), |l| l.as_ptr());
        // SAFETY: `queue` and `kernel` are valid, `queue_guard` serializes arg binding and queue
        // submission, `cache` remains locked until `clFinish` completes so `clear_kernel_cache`
        // cannot release `kernel` while in use, all kernel args were bound by `bind_args`, and
        // `global`/`local_ptr` match `work_dim`.
        let st = unsafe {
            (self.handle.lib.cl_enqueue_nd_range_kernel)(
                queue,
                kernel,
                global.len() as ClUint,
                ptr::null(),
                global.as_ptr(),
                local_ptr,
                0,
                ptr::null(),
                ptr::null_mut(),
            )
        };
        cl_check(st, "clEnqueueNDRangeKernel")?;
        // SAFETY: Valid OpenCL command queue still serialized by `queue_guard`.
        let fin = unsafe { (self.handle.lib.cl_finish)(queue) };
        drop(cache);
        drop(queue_guard);
        cl_check(fin, "clFinish(kernel)")?;
        Ok((compile_us, hit))
    }

    /// Returns `(cl_mem, elem_offset, owned_temp)` for a non-empty `view`, materializing strided layouts on device.
    pub(crate) fn ensure_contiguous_igpu(
        &self,
        view: TensorView<'_>,
    ) -> FireResult<(ClMem, u32, Option<IgpuBuffer>)> {
        let src_buf = require_igpu_buf(&view)?;
        let elem_size = view.dtype.byte_size();
        validate_view_bounds(
            view.offset,
            view.shape,
            view.strides,
            elem_size,
            src_buf.len(),
        )?;
        if view.is_contiguous() {
            Ok((
                require_raw_mem(src_buf)?,
                to_u32(view.offset, "contiguous offset")?,
                None,
            ))
        } else {
            let (mat, _, _) =
                self.strided_copy_any(src_buf, elem_size, view.offset, view.shape, view.strides)?;
            let m = require_raw_mem(&mat)?;
            Ok((m, 0u32, Some(mat)))
        }
    }

    /// Copies any strided/broadcast layout of any element byte width and rank into dense device storage.
    pub(crate) fn strided_copy_any(
        &self,
        src: &IgpuBuffer,
        elem_bytes: usize,
        src_off: usize,
        out_shape: &Shape,
        strides: &Strides,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        validate_view_bounds(src_off, out_shape, strides, elem_bytes, src.len())?;
        let src_mem = require_raw_mem(src)?;
        let dst = self.pool.alloc_uninit(numel * elem_bytes)?;
        let dst_mem = require_raw_mem(&dst)?;
        let n_u32 = to_u32(numel, "strided_copy numel")?;
        let eb_u32 = to_u32(elem_bytes, "strided_copy elem_bytes")?;
        let rank_u32 = to_u32(out_shape.rank(), "strided_copy rank")?;
        let off_u32 = to_u32(src_off, "strided_copy src_off")?;

        if out_shape.rank() <= 8 {
            let dims8 = pack_u32_8(out_shape.dims(), "strided_copy dims")?;
            let strides8 = pack_u32_8(strides.as_slice(), "strided_copy strides")?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "strided_copy_bytes",
                STRIDED_COPY_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, dst_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, strides8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((dst, compile_us, hit));
        }

        // Arbitrary rank > 8: pack `[dims..., strides...]` as little-endian u32 metadata on device.
        let mut meta_bytes = Vec::with_capacity(out_shape.rank() * 8);
        for &d in out_shape.dims() {
            meta_bytes.extend_from_slice(&to_u32(d, "strided_copy_nd dim")?.to_le_bytes());
        }
        for &s in strides.as_slice() {
            meta_bytes.extend_from_slice(&to_u32(s, "strided_copy_nd stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (compile_us, hit) = self.launch_cached_kernel(
            "strided_copy_bytes_nd",
            STRIDED_COPY_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, dst_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((dst, compile_us, hit))
    }

    /// Allocates and fills a device float buffer (`F32`/`F16`/`BF16`) with `value`.
    pub(crate) fn fill_float_buf(
        &self,
        numel: usize,
        dtype: DType,
        value: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        let elem_size = dtype.byte_size();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if value.to_bits() == 0 {
            return Ok((self.pool.alloc_zeroed(numel * elem_size)?, 0, true));
        }
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "fill numel")?;
        let (compile_us, hit) =
            self.launch_cached_kernel("fill_float", FILL_FLOAT_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_f32(k, 2, value)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            })?;
        Ok((out, compile_us, hit))
    }

    /// Converts a contiguous `F32` device buffer into target float `dtype` (`F32`/`F16`/`BF16`).
    pub(crate) fn cast_f32_to_dtype(
        &self,
        src_f32: &IgpuBuffer,
        numel: usize,
        dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let src_mem = require_raw_mem(src_f32)?;
        let out = self.pool.alloc_uninit(numel * dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "cast numel")?;
        let (compile_us, hit) = self.launch_cached_kernel(
            "cast_f32_to_dtype",
            CAST_F32_TO_DTYPE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, n_u32)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, compile_us, hit))
    }

    #[inline]
    pub(crate) fn tile_size_2d(&self) -> usize {
        if self.handle.max_work_group_size >= 256 {
            16
        } else if self.handle.max_work_group_size >= 64 {
            8
        } else if self.handle.max_work_group_size >= 16 {
            4
        } else {
            1
        }
    }

    #[inline]
    pub(crate) fn reduce_wg_size(&self, work_len: usize) -> usize {
        if work_len >= 16 && self.handle.max_work_group_size >= 64 {
            64
        } else {
            1
        }
    }

    pub(crate) fn set_arg_mem(&self, kernel: ClKernel, idx: u32, mem: ClMem) -> FireResult<()> {
        // SAFETY: `kernel` is a valid compiled ClKernel; `&mem` points to a `ClMem` handle for the call.
        let st = unsafe {
            (self.handle.lib.cl_set_kernel_arg)(
                kernel,
                idx,
                size_of::<ClMem>(),
                (&mem as *const ClMem).cast(),
            )
        };
        cl_check(st, "clSetKernelArg(mem)")
    }

    pub(crate) fn set_arg_u32(&self, kernel: ClKernel, idx: u32, val: u32) -> FireResult<()> {
        // SAFETY: `kernel` is valid; `&val` points to a 4-byte `u32` matching OpenCL `uint`.
        let st = unsafe {
            (self.handle.lib.cl_set_kernel_arg)(
                kernel,
                idx,
                size_of::<u32>(),
                (&val as *const u32).cast(),
            )
        };
        cl_check(st, "clSetKernelArg(u32)")
    }

    pub(crate) fn set_arg_i32(&self, kernel: ClKernel, idx: u32, val: i32) -> FireResult<()> {
        // SAFETY: `kernel` is valid; `&val` points to a 4-byte `i32` matching OpenCL `int`.
        let st = unsafe {
            (self.handle.lib.cl_set_kernel_arg)(
                kernel,
                idx,
                size_of::<i32>(),
                (&val as *const i32).cast(),
            )
        };
        cl_check(st, "clSetKernelArg(i32)")
    }

    pub(crate) fn set_arg_i64(&self, kernel: ClKernel, idx: u32, val: i64) -> FireResult<()> {
        // SAFETY: `kernel` is valid; `&val` points to an 8-byte `i64` matching OpenCL `long`.
        let st = unsafe {
            (self.handle.lib.cl_set_kernel_arg)(
                kernel,
                idx,
                size_of::<i64>(),
                (&val as *const i64).cast(),
            )
        };
        cl_check(st, "clSetKernelArg(i64)")
    }

    pub(crate) fn set_arg_u64(&self, kernel: ClKernel, idx: u32, val: u64) -> FireResult<()> {
        // SAFETY: `kernel` is valid; `&val` points to an 8-byte `u64` matching OpenCL `ulong`.
        let st = unsafe {
            (self.handle.lib.cl_set_kernel_arg)(
                kernel,
                idx,
                size_of::<u64>(),
                (&val as *const u64).cast(),
            )
        };
        cl_check(st, "clSetKernelArg(u64)")
    }

    pub(crate) fn set_arg_f32(&self, kernel: ClKernel, idx: u32, val: f32) -> FireResult<()> {
        // SAFETY: `kernel` is valid; `&val` points to a 4-byte `f32` matching OpenCL `float`.
        let st = unsafe {
            (self.handle.lib.cl_set_kernel_arg)(
                kernel,
                idx,
                size_of::<f32>(),
                (&val as *const f32).cast(),
            )
        };
        cl_check(st, "clSetKernelArg(f32)")
    }
}

struct DiscoveredDevice {
    device: ClDeviceId,
    name: String,
    driver_version: String,
    host_unified: bool,
    max_work_group_size: usize,
    fp64_supported: bool,
}

fn discover_gpu_device(lib: &OpenClLib) -> FireResult<DiscoveredDevice> {
    let mut num_platforms: ClUint = 0;
    // SAFETY: Querying available platform count.
    let st = unsafe { (lib.cl_get_platform_ids)(0, ptr::null_mut(), &mut num_platforms) };
    if st != CL_SUCCESS || num_platforms == 0 {
        return Err(FireError::BackendUnavailable(
            "No OpenCL platforms available".into(),
        ));
    }

    let mut platforms: Vec<ClPlatformId> = vec![ptr::null_mut(); num_platforms as usize];
    // SAFETY: `platforms` holds `num_platforms` slots.
    cl_check(
        unsafe {
            (lib.cl_get_platform_ids)(num_platforms, platforms.as_mut_ptr(), ptr::null_mut())
        },
        "clGetPlatformIDs",
    )?;

    let mut candidates = collect_opencl_devices(lib, &platforms, CL_DEVICE_TYPE_GPU);
    if candidates.is_empty() && std::env::var("FIRE_OPENCL_ALLOW_CPU_ICD").as_deref() == Ok("1") {
        candidates = collect_opencl_devices(lib, &platforms, CL_DEVICE_TYPE_ALL);
    }

    if candidates.is_empty() {
        return Err(FireError::BackendUnavailable(
            "No OpenCL GPU devices found".into(),
        ));
    }

    // Prefer unified-memory integrated GPUs (e.g., Intel UHD Graphics) when multiple GPUs exist.
    if let Some(idx) = candidates.iter().position(|d| d.host_unified) {
        return Ok(candidates.swap_remove(idx));
    }
    Ok(candidates.remove(0))
}

fn collect_opencl_devices(
    lib: &OpenClLib,
    platforms: &[ClPlatformId],
    device_type: ClDeviceType,
) -> Vec<DiscoveredDevice> {
    let mut candidates = Vec::new();
    for &platform in platforms {
        let mut num_devs: ClUint = 0;
        // SAFETY: Querying OpenCL device count on a valid platform handle.
        let dev_st = unsafe {
            (lib.cl_get_device_ids)(platform, device_type, 0, ptr::null_mut(), &mut num_devs)
        };
        if dev_st != CL_SUCCESS || num_devs == 0 {
            continue;
        }
        let mut devs: Vec<ClDeviceId> = vec![ptr::null_mut(); num_devs as usize];
        // SAFETY: `devs` has capacity `num_devs`.
        let dev_st2 = unsafe {
            (lib.cl_get_device_ids)(
                platform,
                device_type,
                num_devs,
                devs.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        if dev_st2 != CL_SUCCESS {
            continue;
        }
        for device in devs {
            if device.is_null() {
                continue;
            }
            let name = query_device_string(lib, device, CL_DEVICE_NAME);
            let driver_version = query_device_string(lib, device, CL_DRIVER_VERSION);
            let host_unified = query_device_bool(lib, device, CL_DEVICE_HOST_UNIFIED_MEMORY);
            let max_work_group_size =
                query_device_usize(lib, device, CL_DEVICE_MAX_WORK_GROUP_SIZE).max(1);
            let extensions = query_device_string(lib, device, CL_DEVICE_EXTENSIONS);
            let fp64_supported = extensions
                .split_whitespace()
                .any(|ext| ext == "cl_khr_fp64");
            candidates.push(DiscoveredDevice {
                device,
                name,
                driver_version,
                host_unified,
                max_work_group_size,
                fp64_supported,
            });
        }
    }
    candidates
}

fn create_command_queue(
    lib: &OpenClLib,
    context: crate::igpu::ffi::ClContext,
    device: ClDeviceId,
) -> FireResult<ClCommandQueue> {
    let mut err: ClInt = 0;
    if let Some(create_props) = lib.cl_create_command_queue_with_properties {
        // SAFETY: Valid OpenCL 2.0/3.0 context & device; null properties requests default in-order queue.
        let q = unsafe { create_props(context, device, ptr::null(), &mut err) };
        if err == CL_SUCCESS && !q.is_null() {
            return Ok(q);
        }
    }
    if let Some(create_legacy) = lib.cl_create_command_queue {
        // SAFETY: Valid OpenCL 1.2 fallback with default in-order queue properties (`0`).
        let q = unsafe { create_legacy(context, device, 0, &mut err) };
        cl_check(err, "clCreateCommandQueue")?;
        if !q.is_null() {
            return Ok(q);
        }
    }
    Err(FireError::BackendUnavailable(
        "Failed to create OpenCL command queue".into(),
    ))
}

fn query_device_string(lib: &OpenClLib, device: ClDeviceId, param: ClUint) -> String {
    let mut size: usize = 0;
    // SAFETY: Querying string size with null destination buffer.
    let st = unsafe { (lib.cl_get_device_info)(device, param, 0, ptr::null_mut(), &mut size) };
    if st != CL_SUCCESS || size == 0 {
        return String::from("OpenCL GPU");
    }
    let mut buf = vec![0u8; size];
    // SAFETY: `buf` has exact size `size` returned by `clGetDeviceInfo`.
    let st2 = unsafe {
        (lib.cl_get_device_info)(
            device,
            param,
            size,
            buf.as_mut_ptr().cast(),
            ptr::null_mut(),
        )
    };
    if st2 != CL_SUCCESS {
        return String::from("OpenCL GPU");
    }
    String::from_utf8_lossy(&buf)
        .trim_end_matches('\0')
        .trim()
        .to_string()
}

fn query_device_bool(lib: &OpenClLib, device: ClDeviceId, param: ClUint) -> bool {
    let mut val: ClBool = 0;
    // SAFETY: Querying a `ClBool` (`u32`) device info parameter.
    let st = unsafe {
        (lib.cl_get_device_info)(
            device,
            param,
            size_of::<ClBool>(),
            (&mut val as *mut ClBool).cast(),
            ptr::null_mut(),
        )
    };
    st == CL_SUCCESS && val != 0
}

fn query_device_usize(lib: &OpenClLib, device: ClDeviceId, param: ClUint) -> usize {
    let mut val: usize = 0;
    // SAFETY: Querying a `size_t` (`usize`) device info parameter.
    let st = unsafe {
        (lib.cl_get_device_info)(
            device,
            param,
            size_of::<usize>(),
            (&mut val as *mut usize).cast(),
            ptr::null_mut(),
        )
    };
    if st == CL_SUCCESS {
        val
    } else {
        64
    }
}

#[inline]
pub(crate) fn float_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU float kernel requires F32, F16, or BF16, got {other}"
        ))),
    }
}

#[inline]
pub(crate) fn index_is_i64(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} indices must be I32 or I64, got {other}"
        ))),
    }
}

pub(crate) fn require_igpu_buf<'a>(view: &TensorView<'a>) -> FireResult<&'a IgpuBuffer> {
    match view.buf {
        StorageBuffer::Igpu(buf) => Ok(buf),
        other => Err(FireError::DeviceMismatch(format!(
            "Expected iGPU buffer, got {:?}",
            other.device()
        ))),
    }
}

pub(crate) fn require_raw_mem(buf: &IgpuBuffer) -> FireResult<ClMem> {
    buf.raw_mem().ok_or_else(|| {
        FireError::InvalidArgument(
            "Attempted to pass empty zero-byte iGPU buffer to OpenCL kernel".into(),
        )
    })
}

#[inline]
pub(crate) fn to_u32(val: usize, label: &str) -> FireResult<u32> {
    u32::try_from(val).map_err(|_| {
        FireError::InvalidArgument(format!(
            "OpenCL argument '{label}' value {val} exceeds u32::MAX"
        ))
    })
}

#[inline]
pub(crate) fn to_i32(val: isize, label: &str) -> FireResult<i32> {
    i32::try_from(val).map_err(|_| {
        FireError::InvalidArgument(format!(
            "OpenCL argument '{label}' value {val} exceeds i32 range"
        ))
    })
}

pub(crate) fn pack_u32_6(slice: &[usize], label: &str) -> FireResult<[u32; 6]> {
    if slice.len() > 6 {
        return Err(FireError::InvalidArgument(format!(
            "OpenCL kernel '{label}' supports rank <= 6, got {}",
            slice.len()
        )));
    }
    let mut arr = [1u32; 6];
    for (slot, &v) in arr.iter_mut().zip(slice.iter()) {
        *slot = to_u32(v, label)?;
    }
    Ok(arr)
}

pub(crate) fn pack_u32_8(slice: &[usize], label: &str) -> FireResult<[u32; 8]> {
    if slice.len() > 8 {
        return Err(FireError::InvalidArgument(format!(
            "OpenCL kernel '{label}' supports rank <= 8, got {}",
            slice.len()
        )));
    }
    let mut arr = [1u32; 8];
    for (slot, &v) in arr.iter_mut().zip(slice.iter()) {
        *slot = to_u32(v, label)?;
    }
    Ok(arr)
}

pub(crate) fn validate_view_bounds(
    offset: usize,
    shape: &Shape,
    strides: &Strides,
    elem_bytes: usize,
    buf_bytes: usize,
) -> FireResult<()> {
    if shape.numel() == 0 {
        return Ok(());
    }
    let mut max_elem = offset;
    for (&d, &s) in shape.dims().iter().zip(strides.as_slice().iter()) {
        if d > 1 {
            let span = (d - 1).checked_mul(s).ok_or_else(|| {
                FireError::OutOfBounds("Strided view offset overflows usize".into())
            })?;
            max_elem = max_elem.checked_add(span).ok_or_else(|| {
                FireError::OutOfBounds("Strided view max index overflows usize".into())
            })?;
        }
    }
    let end_bytes = max_elem
        .checked_add(1)
        .and_then(|n| n.checked_mul(elem_bytes))
        .ok_or_else(|| FireError::OutOfBounds("View byte end overflows usize".into()))?;
    if end_bytes > buf_bytes {
        return Err(FireError::OutOfBounds(format!(
            "iGPU view end byte {end_bytes} exceeds buffer length {buf_bytes}"
        )));
    }
    Ok(())
}

pub(crate) fn reduce_output_shape_local(
    shape: &Shape,
    dim: usize,
    keepdim: bool,
) -> FireResult<Shape> {
    let dims = shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "Reduction dimension {dim} out of range for shape {shape}"
        )));
    }
    let mut out_dims = Vec::with_capacity(if keepdim { dims.len() } else { dims.len() - 1 });
    for (i, &d) in dims.iter().enumerate() {
        if i == dim {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(d);
        }
    }
    Ok(Shape::from(out_dims))
}
