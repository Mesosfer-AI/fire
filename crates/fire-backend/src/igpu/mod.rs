//! OpenCL 3.0 NEO integrated/portable GPU backend with pooled memory and two-tier kernel caching.

pub mod cache;
pub mod ffi;
pub mod kernels;
pub mod pool;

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
    binary_op_code, build_fused_opencl_source, matmul_tiled_source, unary_op_code, ARGMAX_SRC,
    BINARY_BROADCAST_SRC, BINARY_DENSE_SRC, INT8_LINEAR_SRC, REDUCE_SRC, RMS_NORM_SRC, SOFTMAX_SRC,
    STRIDED_COPY_SRC, UNARY_SRC,
};
use crate::igpu::pool::{IgpuBuffer, IgpuSlabPool, OpenClHandle};
use crate::{BinaryOp, FusedStep, ReduceOp, StorageBuffer, TensorView, UnaryOp};

/// Thread-safe OpenCL iGPU runtime owning the device handle, slab pool, and compiled kernel cache.
pub struct IgpuContext {
    handle: Arc<OpenClHandle>,
    pool: Arc<IgpuSlabPool>,
    cache: Mutex<KernelCache>,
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
        }))
    }

    pub fn device_name(&self) -> &str {
        &self.handle.device_name
    }

    pub fn host_unified(&self) -> bool {
        self.handle.host_unified
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> FireResult<IgpuBuffer> {
        self.pool.alloc_zeroed(bytes)
    }

    pub fn alloc_from_bytes(&self, data: &[u8]) -> FireResult<IgpuBuffer> {
        self.pool.alloc_from_bytes(data)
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

    /// Materializes a contiguous or rank <= 6 strided `f32` iGPU view natively on device.
    ///
    /// Returns `Ok(None)` if the view requires host fallback (e.g., strided non-`f32` or rank > 6).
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
            let start = view.offset * elem_size;
            if start + out_bytes > src.len() {
                return Err(FireError::OutOfBounds(format!(
                    "Contiguous iGPU view {start}..{} exceeds buffer length {}",
                    start + out_bytes,
                    src.len()
                )));
            }
            let out = self.pool.alloc_uninit(out_bytes)?;
            self.pool
                .copy_buffer_range(src, start, &out, 0, out_bytes)?;
            return Ok(Some((out, 0, true)));
        }

        if view.dtype == DType::F32 && view.shape.rank() <= 6 {
            let (out, cu, hit) =
                self.strided_copy_f32(src, view.offset, view.shape, view.strides)?;
            return Ok(Some((out, cu, hit)));
        }

        Ok(None)
    }

    /// Runs a unary op natively on iGPU (`F32`, contiguous or strided up to rank 6).
    pub(crate) fn run_unary(
        &self,
        op: UnaryOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let src_buf = require_igpu_buf(&x)?;
        let owned_tmp: Option<IgpuBuffer>;
        let (x_mem, x_off) = if x.is_contiguous() {
            owned_tmp = None;
            (require_raw_mem(src_buf)?, to_u32(x.offset, "unary x_off")?)
        } else {
            let (mat, _, _) = self.strided_copy_f32(src_buf, x.offset, x.shape, x.strides)?;
            let m = require_raw_mem(&mat)?;
            owned_tmp = Some(mat);
            (m, 0u32)
        };

        let out = self.pool.alloc_uninit(numel * 4)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "unary numel")?;
        let code = unary_op_code(op);

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("unary_f32", UNARY_SRC)?;
            self.set_arg_mem(kernel, 0, x_mem)?;
            self.set_arg_mem(kernel, 1, out_mem)?;
            self.set_arg_u32(kernel, 2, x_off)?;
            self.set_arg_u32(kernel, 3, n_u32)?;
            self.set_arg_u32(kernel, 4, code)?;
            self.enqueue_and_finish(kernel, &[numel], None)?;
            (cu, hit)
        };
        drop(owned_tmp);
        Ok((out, compile_us, hit))
    }

    /// Runs a binary op with native OpenCL broadcasting (rank <= 6) and fast dense path.
    pub(crate) fn run_binary(
        &self,
        op: BinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_mem = require_raw_mem(require_igpu_buf(&a)?)?;
        let b_mem = require_raw_mem(require_igpu_buf(&b)?)?;
        let out = self.pool.alloc_uninit(numel * 4)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "binary numel")?;
        let a_off = to_u32(a.offset, "binary a_off")?;
        let b_off = to_u32(b.offset, "binary b_off")?;
        let code = binary_op_code(op);

        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            if dense_same_shape {
                let (kernel, cu, hit) = cache.get_or_build("binary_dense_f32", BINARY_DENSE_SRC)?;
                self.set_arg_mem(kernel, 0, a_mem)?;
                self.set_arg_mem(kernel, 1, b_mem)?;
                self.set_arg_mem(kernel, 2, out_mem)?;
                self.set_arg_u32(kernel, 3, a_off)?;
                self.set_arg_u32(kernel, 4, b_off)?;
                self.set_arg_u32(kernel, 5, n_u32)?;
                self.set_arg_u32(kernel, 6, code)?;
                self.enqueue_and_finish(kernel, &[numel], None)?;
                (cu, hit)
            } else {
                let dims6 = pack_u32_6(out_shape.dims(), "binary dims")?;
                let as6 = pack_u32_6(a_strides.as_slice(), "binary a_strides")?;
                let bs6 = pack_u32_6(b_strides.as_slice(), "binary b_strides")?;
                let rank = to_u32(out_shape.rank(), "binary rank")?;
                let (kernel, cu, hit) =
                    cache.get_or_build("binary_broadcast_f32", BINARY_BROADCAST_SRC)?;
                self.set_arg_mem(kernel, 0, a_mem)?;
                self.set_arg_mem(kernel, 1, b_mem)?;
                self.set_arg_mem(kernel, 2, out_mem)?;
                self.set_arg_u32(kernel, 3, n_u32)?;
                self.set_arg_u32(kernel, 4, rank)?;
                self.set_arg_u32(kernel, 5, a_off)?;
                self.set_arg_u32(kernel, 6, b_off)?;
                self.set_arg_u32(kernel, 7, code)?;
                for i in 0..6 {
                    self.set_arg_u32(kernel, (8 + i) as u32, dims6[i])?;
                    self.set_arg_u32(kernel, (14 + i) as u32, as6[i])?;
                    self.set_arg_u32(kernel, (20 + i) as u32, bs6[i])?;
                }
                self.enqueue_and_finish(kernel, &[numel], None)?;
                (cu, hit)
            }
        };
        Ok((out, compile_us, hit))
    }

    /// Runs axis reduction (`Sum`, `Mean`, Welford `Var`, `Max`) natively on iGPU.
    pub(crate) fn run_reduce(
        &self,
        op: ReduceOp,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_shape = crate::cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 && matches!(op, ReduceOp::Max) {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 || reduce_len == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_numel * 4)?, 0, true));
        }

        let src_buf = require_igpu_buf(&x)?;
        let owned_tmp: Option<IgpuBuffer>;
        let (x_mem, x_off) = if x.is_contiguous() {
            owned_tmp = None;
            (require_raw_mem(src_buf)?, to_u32(x.offset, "reduce x_off")?)
        } else {
            let (mat, _, _) = self.strided_copy_f32(src_buf, x.offset, x.shape, x.strides)?;
            let m = require_raw_mem(&mat)?;
            owned_tmp = Some(mat);
            (m, 0u32)
        };

        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let op_code: u32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Var => 2,
            ReduceOp::Max => 3,
        };

        let out = self.pool.alloc_uninit(out_numel * 4)?;
        let out_mem = require_raw_mem(&out)?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("reduce_f32", REDUCE_SRC)?;
            self.set_arg_mem(kernel, 0, x_mem)?;
            self.set_arg_mem(kernel, 1, out_mem)?;
            self.set_arg_u32(kernel, 2, x_off)?;
            self.set_arg_u32(kernel, 3, to_u32(outer, "reduce outer")?)?;
            self.set_arg_u32(kernel, 4, to_u32(reduce_len, "reduce len")?)?;
            self.set_arg_u32(kernel, 5, to_u32(inner, "reduce inner")?)?;
            self.set_arg_u32(kernel, 6, op_code)?;
            self.enqueue_and_finish(kernel, &[total], None)?;
            (cu, hit)
        };
        drop(owned_tmp);
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs axis `argmax` natively on iGPU, outputting compact `DType::I32` indices.
    pub(crate) fn run_argmax(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_shape = crate::cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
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

        let src_buf = require_igpu_buf(&x)?;
        let owned_tmp: Option<IgpuBuffer>;
        let (x_mem, x_off) = if x.is_contiguous() {
            owned_tmp = None;
            (require_raw_mem(src_buf)?, to_u32(x.offset, "argmax x_off")?)
        } else {
            let (mat, _, _) = self.strided_copy_f32(src_buf, x.offset, x.shape, x.strides)?;
            let m = require_raw_mem(&mat)?;
            owned_tmp = Some(mat);
            (m, 0u32)
        };

        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;

        let out = self.pool.alloc_uninit(out_numel * 4)?;
        let out_mem = require_raw_mem(&out)?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("argmax_f32", ARGMAX_SRC)?;
            self.set_arg_mem(kernel, 0, x_mem)?;
            self.set_arg_mem(kernel, 1, out_mem)?;
            self.set_arg_u32(kernel, 2, x_off)?;
            self.set_arg_u32(kernel, 3, to_u32(outer, "argmax outer")?)?;
            self.set_arg_u32(kernel, 4, to_u32(reduce_len, "argmax len")?)?;
            self.set_arg_u32(kernel, 5, to_u32(inner, "argmax inner")?)?;
            self.enqueue_and_finish(kernel, &[total], None)?;
            (cu, hit)
        };
        drop(owned_tmp);
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs numerically stable `softmax` or `log_softmax` along any axis natively on iGPU.
    pub(crate) fn run_softmax(
        &self,
        x: TensorView<'_>,
        dim: usize,
        log: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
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

        let src_buf = require_igpu_buf(&x)?;
        let owned_tmp: Option<IgpuBuffer>;
        let (x_mem, x_off) = if x.is_contiguous() {
            owned_tmp = None;
            (
                require_raw_mem(src_buf)?,
                to_u32(x.offset, "softmax x_off")?,
            )
        } else {
            let (mat, _, _) = self.strided_copy_f32(src_buf, x.offset, x.shape, x.strides)?;
            let m = require_raw_mem(&mat)?;
            owned_tmp = Some(mat);
            (m, 0u32)
        };

        let outer: usize = dims[..dim].iter().product();
        let reduce_len = dims[dim];
        let inner: usize = dims[dim + 1..].iter().product();
        let total_slices = outer * inner;

        let out = self.pool.alloc_uninit(numel * 4)?;
        let out_mem = require_raw_mem(&out)?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("softmax_f32", SOFTMAX_SRC)?;
            self.set_arg_mem(kernel, 0, x_mem)?;
            self.set_arg_mem(kernel, 1, out_mem)?;
            self.set_arg_u32(kernel, 2, x_off)?;
            self.set_arg_u32(kernel, 3, to_u32(outer, "softmax outer")?)?;
            self.set_arg_u32(kernel, 4, to_u32(reduce_len, "softmax reduce_len")?)?;
            self.set_arg_u32(kernel, 5, to_u32(inner, "softmax inner")?)?;
            self.set_arg_u32(kernel, 6, u32::from(log))?;
            self.enqueue_and_finish(kernel, &[total_slices], None)?;
            (cu, hit)
        };
        drop(owned_tmp);
        Ok((out, compile_us, hit))
    }

    /// Runs local-memory tiled 2D or 3D batched matrix multiplication natively on iGPU.
    pub(crate) fn run_matmul(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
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

        let out_bytes = out_shape.numel() * 4;
        if batch == 0 || m == 0 || n == 0 || k == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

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

        let a_mem = require_raw_mem(require_igpu_buf(&a)?)?;
        let b_mem = require_raw_mem(require_igpu_buf(&b)?)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let tile = if self.handle.max_work_group_size >= 256 {
            16usize
        } else {
            8usize
        };
        let src = matmul_tiled_source(tile);
        let global = [n.div_ceil(tile) * tile, m.div_ceil(tile) * tile, batch];
        let local = [tile, tile, 1];

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("matmul_tiled_f32", &src)?;
            self.set_arg_mem(kernel, 0, a_mem)?;
            self.set_arg_mem(kernel, 1, b_mem)?;
            self.set_arg_mem(kernel, 2, out_mem)?;
            self.set_arg_u32(kernel, 3, to_u32(batch, "matmul batch")?)?;
            self.set_arg_u32(kernel, 4, to_u32(m, "matmul M")?)?;
            self.set_arg_u32(kernel, 5, to_u32(n, "matmul N")?)?;
            self.set_arg_u32(kernel, 6, to_u32(k, "matmul K")?)?;
            self.set_arg_u32(kernel, 7, to_u32(a.offset, "matmul a_off")?)?;
            self.set_arg_u32(kernel, 8, to_u32(sa_b, "matmul sa_b")?)?;
            self.set_arg_u32(kernel, 9, to_u32(sa_r, "matmul sa_r")?)?;
            self.set_arg_u32(kernel, 10, to_u32(sa_c, "matmul sa_c")?)?;
            self.set_arg_u32(kernel, 11, to_u32(b.offset, "matmul b_off")?)?;
            self.set_arg_u32(kernel, 12, to_u32(sb_b, "matmul sb_b")?)?;
            self.set_arg_u32(kernel, 13, to_u32(sb_r, "matmul sb_r")?)?;
            self.set_arg_u32(kernel, 14, to_u32(sb_c, "matmul sb_c")?)?;
            self.enqueue_and_finish(kernel, &global, Some(&local))?;
            (cu, hit)
        };
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs fused `RMSNorm` along the last dimension natively on iGPU.
    pub(crate) fn run_rms_norm(
        &self,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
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
        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            return Ok((self.pool.alloc_zeroed(numel * 4)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let w_buf = require_igpu_buf(&weight)?;
        let x_tmp: Option<IgpuBuffer>;
        let (x_mem, x_off) = if x.is_contiguous() {
            x_tmp = None;
            (require_raw_mem(x_buf)?, to_u32(x.offset, "rms_norm x_off")?)
        } else {
            let (mat, _, _) = self.strided_copy_f32(x_buf, x.offset, x.shape, x.strides)?;
            let m = require_raw_mem(&mat)?;
            x_tmp = Some(mat);
            (m, 0u32)
        };

        let w_tmp: Option<IgpuBuffer>;
        let (w_mem, w_off) = if weight.is_contiguous() {
            w_tmp = None;
            (
                require_raw_mem(w_buf)?,
                to_u32(weight.offset, "rms_norm w_off")?,
            )
        } else {
            let (mat, _, _) =
                self.strided_copy_f32(w_buf, weight.offset, weight.shape, weight.strides)?;
            let m = require_raw_mem(&mat)?;
            w_tmp = Some(mat);
            (m, 0u32)
        };

        let rows = numel / d;
        let out = self.pool.alloc_uninit(numel * 4)?;
        let out_mem = require_raw_mem(&out)?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("rms_norm_f32", RMS_NORM_SRC)?;
            self.set_arg_mem(kernel, 0, x_mem)?;
            self.set_arg_mem(kernel, 1, w_mem)?;
            self.set_arg_mem(kernel, 2, out_mem)?;
            self.set_arg_u32(kernel, 3, x_off)?;
            self.set_arg_u32(kernel, 4, w_off)?;
            self.set_arg_u32(kernel, 5, to_u32(rows, "rms_norm rows")?)?;
            self.set_arg_u32(kernel, 6, to_u32(d, "rms_norm d")?)?;
            self.set_arg_f32(kernel, 7, eps)?;
            self.enqueue_and_finish(kernel, &[rows], None)?;
            (cu, hit)
        };
        drop((x_tmp, w_tmp));
        Ok((out, compile_us, hit))
    }

    /// Runs weight-only symmetric Int8 linear natively on iGPU.
    pub(crate) fn run_int8_linear(
        &self,
        x: TensorView<'_>,
        w_q: TensorView<'_>,
        scales: TensorView<'_>,
        bias: Option<TensorView<'_>>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let (m, n, k, out_shape) = validate_int8_linear(&x, &w_q, &scales, bias.as_ref())?;
        if m == 0 || n == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        let x_tmp: Option<IgpuBuffer>;
        let (x_mem, x_off) = if x.is_contiguous() {
            x_tmp = None;
            (require_raw_mem(x_buf)?, to_u32(x.offset, "int8 x_off")?)
        } else {
            let (mat, _, _) = self.strided_copy_f32(x_buf, x.offset, x.shape, x.strides)?;
            let mem = require_raw_mem(&mat)?;
            x_tmp = Some(mat);
            (mem, 0u32)
        };

        let w_mem = require_raw_mem(require_igpu_buf(&w_q)?)?;
        let s_mem = require_raw_mem(require_igpu_buf(&scales)?)?;
        let (b_mem, b_off, has_bias) = match bias {
            Some(bv) => (
                require_raw_mem(require_igpu_buf(&bv)?)?,
                to_u32(bv.offset, "int8 b_off")?,
                1u32,
            ),
            None => (s_mem, 0u32, 0u32),
        };

        let out = self.pool.alloc_uninit(out_shape.numel() * 4)?;
        let out_mem = require_raw_mem(&out)?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("int8_linear_f32", INT8_LINEAR_SRC)?;
            self.set_arg_mem(kernel, 0, x_mem)?;
            self.set_arg_mem(kernel, 1, w_mem)?;
            self.set_arg_mem(kernel, 2, s_mem)?;
            self.set_arg_mem(kernel, 3, b_mem)?;
            self.set_arg_u32(kernel, 4, has_bias)?;
            self.set_arg_mem(kernel, 5, out_mem)?;
            self.set_arg_u32(kernel, 6, x_off)?;
            self.set_arg_u32(kernel, 7, to_u32(w_q.offset, "int8 w_off")?)?;
            self.set_arg_u32(kernel, 8, to_u32(scales.offset, "int8 s_off")?)?;
            self.set_arg_u32(kernel, 9, b_off)?;
            self.set_arg_u32(kernel, 10, to_u32(m, "int8 M")?)?;
            self.set_arg_u32(kernel, 11, to_u32(n, "int8 N")?)?;
            self.set_arg_u32(kernel, 12, to_u32(k, "int8 K")?)?;
            self.enqueue_and_finish(kernel, &[n, m], None)?;
            (cu, hit)
        };
        drop(x_tmp);
        Ok((out_shape, out, compile_us, hit))
    }

    /// Precompiles and caches the dynamic OpenCL C shader for a fused pointwise chain.
    pub(crate) fn precompile_fused_pointwise(
        &self,
        steps: &[FusedStep],
        num_inputs: usize,
    ) -> FireResult<(u64, bool)> {
        let src = build_fused_opencl_source(steps, num_inputs);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        let (_, compile_us, hit) = cache.get_or_build("fused_pointwise", &src)?;
        Ok((compile_us, hit))
    }

    /// Compiles/reuses and executes a single fused OpenCL C kernel for `steps` over `inputs`.
    pub(crate) fn run_fused_pointwise(
        &self,
        steps: &[FusedStep],
        inputs: &[TensorView<'_>],
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let numel = out_shape.numel();
        let src = build_fused_opencl_source(steps, inputs.len());
        if numel == 0 {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (_, cu, hit) = cache.get_or_build("fused_pointwise", &src)?;
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        }

        let mut temp_bufs: Vec<IgpuBuffer> = Vec::new();
        let mut input_mems: Vec<ClMem> = Vec::with_capacity(inputs.len());
        for inp in inputs {
            let expanded = inp.strides.expand(inp.shape, out_shape)?;
            let src_buf = require_igpu_buf(inp)?;
            if inp.shape == out_shape && inp.is_dense_zero_offset() {
                input_mems.push(require_raw_mem(src_buf)?);
            } else {
                let (mat, _, _) =
                    self.strided_copy_f32(src_buf, inp.offset, out_shape, &expanded)?;
                input_mems.push(require_raw_mem(&mat)?);
                temp_bufs.push(mat);
            }
        }

        let out = self.pool.alloc_uninit(numel * 4)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "fused numel")?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("fused_pointwise", &src)?;
            for (idx, &mem) in input_mems.iter().enumerate() {
                self.set_arg_mem(kernel, idx as u32, mem)?;
            }
            self.set_arg_mem(kernel, input_mems.len() as u32, out_mem)?;
            self.set_arg_u32(kernel, (input_mems.len() + 1) as u32, n_u32)?;
            self.enqueue_and_finish(kernel, &[numel], None)?;
            (cu, hit)
        };
        drop(temp_bufs);
        Ok((out, compile_us, hit))
    }

    fn strided_copy_f32(
        &self,
        src: &IgpuBuffer,
        src_off: usize,
        out_shape: &Shape,
        strides: &Strides,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let dims6 = pack_u32_6(out_shape.dims(), "strided_copy dims")?;
        let strides6 = pack_u32_6(strides.as_slice(), "strided_copy strides")?;
        let src_mem = require_raw_mem(src)?;
        let dst = self.pool.alloc_uninit(numel * 4)?;
        let dst_mem = require_raw_mem(&dst)?;

        let (compile_us, hit) = {
            let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
            let (kernel, cu, hit) = cache.get_or_build("strided_copy_f32", STRIDED_COPY_SRC)?;
            self.set_arg_mem(kernel, 0, src_mem)?;
            self.set_arg_mem(kernel, 1, dst_mem)?;
            self.set_arg_u32(kernel, 2, to_u32(numel, "strided_copy numel")?)?;
            self.set_arg_u32(kernel, 3, to_u32(out_shape.rank(), "strided_copy rank")?)?;
            self.set_arg_u32(kernel, 4, to_u32(src_off, "strided_copy src_off")?)?;
            for i in 0..6 {
                self.set_arg_u32(kernel, (5 + i) as u32, dims6[i])?;
                self.set_arg_u32(kernel, (11 + i) as u32, strides6[i])?;
            }
            self.enqueue_and_finish(kernel, &[numel], None)?;
            (cu, hit)
        };
        Ok((dst, compile_us, hit))
    }

    fn set_arg_mem(&self, kernel: ClKernel, idx: u32, mem: ClMem) -> FireResult<()> {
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

    fn set_arg_u32(&self, kernel: ClKernel, idx: u32, val: u32) -> FireResult<()> {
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

    fn set_arg_f32(&self, kernel: ClKernel, idx: u32, val: f32) -> FireResult<()> {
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

    fn enqueue_and_finish(
        &self,
        kernel: ClKernel,
        global: &[usize],
        local: Option<&[usize]>,
    ) -> FireResult<()> {
        let queue_guard = self.handle.queue.lock().unwrap_or_else(|e| e.into_inner());
        let queue = *queue_guard;
        let local_ptr = local.map_or(ptr::null(), |l| l.as_ptr());
        // SAFETY: `queue` and `kernel` are valid, `queue_guard` serializes command queue access,
        // all args are bound, `global` has length `work_dim`, and `local_ptr` is null or matches.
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
        drop(queue_guard);
        cl_check(fin, "clFinish(kernel)")
    }
}

struct DiscoveredDevice {
    device: ClDeviceId,
    name: String,
    driver_version: String,
    host_unified: bool,
    max_work_group_size: usize,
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
                query_device_usize(lib, device, CL_DEVICE_MAX_WORK_GROUP_SIZE).max(64);
            candidates.push(DiscoveredDevice {
                device,
                name,
                driver_version,
                host_unified,
                max_work_group_size,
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

fn require_igpu_buf<'a>(view: &TensorView<'a>) -> FireResult<&'a IgpuBuffer> {
    match view.buf {
        StorageBuffer::Igpu(buf) => Ok(buf),
        other => Err(FireError::DeviceMismatch(format!(
            "Expected iGPU buffer, got {:?}",
            other.device()
        ))),
    }
}

fn require_raw_mem(buf: &IgpuBuffer) -> FireResult<ClMem> {
    buf.raw_mem().ok_or_else(|| {
        FireError::InvalidArgument(
            "Attempted to pass empty zero-byte iGPU buffer to OpenCL kernel".into(),
        )
    })
}

#[inline]
fn to_u32(val: usize, label: &str) -> FireResult<u32> {
    u32::try_from(val).map_err(|_| {
        FireError::InvalidArgument(format!(
            "OpenCL argument '{label}' value {val} exceeds u32::MAX"
        ))
    })
}

fn pack_u32_6(slice: &[usize], label: &str) -> FireResult<[u32; 6]> {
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
