//! 17-dtype native CUDA cast, contiguous copy, integer compare/reduce, where, gather,
//! and index_select launchers.

use fire_types::{DType, FireError, FireResult};

use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_block as grid_1d, is_mock_cuda,
    BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_moe_dtype17::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

impl CudaContext {
    // Wave 13 17-DType Native CUDA Primitives (`I16`, `U16`, `U32`, `U64` + All 17 DTypes)

    fn validate_strided_bounds_cuda(
        &self,
        buf: &CudaBuffer,
        view: &TensorView<'_>,
        op: &str,
        label: &str,
    ) -> FireResult<()> {
        let numel = view.shape.checked_numel()?;
        if numel == 0 {
            return Ok(());
        }
        let dims = view.shape.dims();
        let strides = view.strides.as_slice();
        if dims.len() != strides.len() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: '{label}' shape rank {} does not match strides len {}",
                dims.len(),
                strides.len()
            )));
        }
        let mut max_elem = view.offset;
        for (&d, &s) in dims.iter().zip(strides.iter()) {
            if d > 1 {
                let span = (d - 1).checked_mul(s).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{label}' stride span overflow"))
                })?;
                max_elem = max_elem.checked_add(span).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{label}' max element offset overflow"))
                })?;
            }
        }
        let req_elems = max_elem.checked_add(1).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: '{label}' required element count overflow"))
        })?;
        self.ensure_buf_capacity(
            buf,
            checked_elem_bytes(req_elems, view.dtype.byte_size(), op, label)?,
            op,
            label,
        )
    }

    /// Native 17x17 dtype cast (`DType::ALL x DType::ALL`) on CUDA supporting contiguous and
    /// arbitrarily strided views with zero CPU fallback.
    pub fn run_cast_dtype(&self, x: TensorView<'_>, dst_dtype: DType) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_cast_dtype";
        if x.dtype == dst_dtype {
            return self.run_contiguous_copy(x);
        }
        let src_buf = match x.buf {
            StorageBuffer::Cuda(b) => b,
            other => {
                return Err(FireError::DeviceMismatch(format!(
                    "{OP}: expected Device::Cuda storage, got {}",
                    other.device()
                )));
            }
        };
        self.ensure_pool(src_buf, OP, "x")?;
        self.validate_strided_bounds_cuda(src_buf, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, dst_dtype.byte_size(), OP, "out")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let mut out = self.pool.alloc_uninit(out_bytes)?;

        let is_contig = x.is_contiguous();
        let rank = x.shape.rank();
        if rank <= 8 {
            self.launch_cast_strided_p2(
                src_buf,
                &mut out,
                x.offset,
                x.shape.dims(),
                x.strides.as_slice(),
                is_contig,
                x.dtype,
                dst_dtype,
            )?;
            return Ok(out);
        }
        let meta_buf = if is_contig {
            None
        } else {
            let mut meta_bytes = Vec::with_capacity(rank.saturating_mul(16));
            for &d in x.shape.dims() {
                meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
            }
            for &s in x.strides.as_slice() {
                meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
            }
            Some(self.pool.alloc_from_bytes(&meta_bytes)?)
        };

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut contig_i32 = i32::from(is_contig);
        let mut src_dt = cuda_wave13_dtype17_code(x.dtype);
        let mut dst_dt = cuda_wave13_dtype17_code(dst_dtype);
        let grid = grid_1d(numel, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut contig_i32),
            arg_ptr(&mut src_dt),
            arg_ptr(&mut dst_dt),
        ];
        // SAFETY: All non-null device buffers belong to `self.pool` with validated capacities;
        // `meta_ptr` is only dereferenced when `is_contig == 0 && rank > 0`; `args` matches
        // `cast_17dtype_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "cast_17dtype_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype N-D contiguous copy materializing any strided or offset CUDA view on-device
    /// with zero CPU fallback.
    pub fn run_contiguous_copy(&self, x: TensorView<'_>) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_contiguous_copy";
        let src_buf = match x.buf {
            StorageBuffer::Cuda(b) => b,
            other => {
                return Err(FireError::DeviceMismatch(format!(
                    "{OP}: expected Device::Cuda storage, got {}",
                    other.device()
                )));
            }
        };
        self.ensure_pool(src_buf, OP, "x")?;
        self.validate_strided_bounds_cuda(src_buf, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = checked_elem_bytes(numel, elem_bytes, OP, "out")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if x.is_dense_zero_offset() && src_buf.len() == out_bytes {
            self.copy_device_to_device(src_buf, &mut out)?;
            return Ok(out);
        }

        let rank = x.shape.rank();
        if rank <= 8 {
            self.launch_strided_to_dense_p2(
                src_buf,
                &mut out,
                x.offset,
                x.shape.dims(),
                x.strides.as_slice(),
                elem_bytes,
            )?;
            return Ok(out);
        }
        let meta_buf = if rank > 0 {
            let mut meta_bytes = Vec::with_capacity(rank.saturating_mul(16));
            for &d in x.shape.dims() {
                meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
            }
            for &s in x.strides.as_slice() {
                meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
            }
            Some(self.pool.alloc_from_bytes(&meta_bytes)?)
        } else {
            None
        };

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(numel, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All non-null device buffers belong to `self.pool` with validated capacities;
        // `meta_ptr` is only dereferenced when `rank > 0`; `args` matches
        // `contiguous_copy_17dtype_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "contiguous_copy_17dtype_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native elementwise comparison (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`) producing `DType::Bool`
    /// across all real scalar dtypes including `I16`, `U16`, `U32`, `U64`.
    pub fn run_int_compare(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        cmp_code: u32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_int_compare";
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid cmp_code {cmp_code} (expected 0..=5)"
            )));
        }
        if a.dtype != b.dtype || a.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires matching real scalar dtypes, got {} and {}",
                a.dtype, b.dtype
            )));
        }
        if a.shape != b.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: shape mismatch {} vs {}",
                a.shape, b.shape
            )));
        }
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match a.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "a")?;
                    self.validate_strided_bounds_cuda(buf, &a, OP, "a")?;
                    (buf, a.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'a', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match b.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "b")?;
                    self.validate_strided_bounds_cuda(buf, &b, OP, "b")?;
                    (buf, b.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'b', got {}",
                        other.device()
                    )));
                }
            },
        };
        let n = a.shape.checked_numel()?;
        let out = self.pool.alloc_zeroed(n)?;
        if n == 0 {
            return Ok(out);
        }

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut cmp = cmp_code;
        let mut dt17 = cuda_wave13_dtype17_code(a.dtype);
        let grid = grid_1d(n, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut cmp),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_compare_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_compare_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) across all signed/unsigned
    /// integer dtypes (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) with configurable
    /// integer output dtype.
    pub fn run_int_reduce17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        op_code: u32,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_int_reduce17";
        if op_code > 3 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid op_code {op_code} (expected 0=Sum, 1=Prod, 2=Max, 3=Min)"
            )));
        }
        if !x.dtype.is_integer() || !out_dtype.is_integer() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires integer input and output dtypes, got {} -> {out_dtype}",
                x.dtype
            )));
        }
        let rank = x.shape.rank();
        let (outer, axis, inner) = if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for 0-D scalar"
                )));
            }
            (1usize, 1usize, 1usize)
        } else {
            if dim >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for shape {}",
                    x.shape
                )));
            }
            let dims = x.shape.dims();
            let o = dims[..dim].iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
            })?;
            let inn = dims[dim + 1..].iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
            })?;
            (o, dims[dim], inn)
        };
        if axis == 0 && (op_code == 2 || op_code == 3) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot compute integer max/min over empty dimension {dim}"
            )));
        }
        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match x.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "x")?;
                    self.validate_strided_bounds_cuda(buf, &x, OP, "x")?;
                    (buf, x.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'x', got {}",
                        other.device()
                    )));
                }
            },
        };
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow")))?;
        let out_bytes = checked_elem_bytes(slices, out_dtype.byte_size(), OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if slices == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_u32 = op_code;
        let mut in_dt = cuda_wave13_dtype17_code(x.dtype);
        let mut out_dt = cuda_wave13_dtype17_code(out_dtype);
        let grid = grid_1d(slices, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut op_u32),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_reduce_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_reduce_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype `where(cond, a, b)` selection on CUDA with zero CPU fallback.
    pub fn run_where17(
        &self,
        cond: TensorView<'_>,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_where17";
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cond must have dtype Bool, got {}",
                cond.dtype
            )));
        }
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: a ({}) and b ({}) dtype mismatch",
                a.dtype, b.dtype
            )));
        }
        if cond.shape != a.shape || a.shape != b.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: shape mismatch cond={}, a={}, b={}",
                cond.shape, a.shape, b.shape
            )));
        }
        let c_owned = (!cond.is_contiguous())
            .then(|| self.run_contiguous_copy(cond))
            .transpose()?;
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (c_buf, c_off_sz) = match c_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match cond.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "cond")?;
                    self.validate_strided_bounds_cuda(buf, &cond, OP, "cond")?;
                    (buf, cond.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'cond', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match a.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "a")?;
                    self.validate_strided_bounds_cuda(buf, &a, OP, "a")?;
                    (buf, a.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'a', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match b.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "b")?;
                    self.validate_strided_bounds_cuda(buf, &b, OP, "b")?;
                    (buf, b.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'b', got {}",
                        other.device()
                    )));
                }
            },
        };
        let n = a.shape.checked_numel()?;
        let elem_bytes = a.dtype.byte_size();
        let out_bytes = checked_elem_bytes(n, elem_bytes, OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if n == 0 {
            return Ok(out);
        }

        let mut c_ptr = c_buf.device_ptr();
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut c_off = checked_u64(c_off_sz, OP, "c_offset")?;
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(n, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut c_ptr),
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut c_off),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_where_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_where_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype bounds-checked `gather(x, dim, index)` on CUDA supporting `I32`/`I64` indices.
    pub fn run_gather17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_gather17";
        let mut idx_is_i64: i32 = match index.dtype {
            DType::I32 => 0,
            DType::I64 => 1,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: index must be I32 or I64, got {other}"
                )));
            }
        };
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank || index.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible x={}, index={}, dim={dim}",
                x.shape, index.shape
            )));
        }
        let xd = x.shape.dims();
        let id = index.shape.dims();
        for d in 0..rank {
            if d != dim && id[d] != xd[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index shape {} must match x shape {} along dim {d}",
                    index.shape, x.shape
                )));
            }
        }
        let outer = xd[..dim].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
        })?;
        let inner = xd[dim + 1..].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
        })?;
        let src_dim = xd[dim];
        let idx_dim = id[dim];

        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let i_owned = (!index.is_contiguous())
            .then(|| self.run_contiguous_copy(index))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match x.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "x")?;
                    self.validate_strided_bounds_cuda(buf, &x, OP, "x")?;
                    (buf, x.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'x', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (i_buf, i_off_sz) = match i_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match index.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "index")?;
                    self.validate_strided_bounds_cuda(buf, &index, OP, "index")?;
                    (buf, index.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'index', got {}",
                        other.device()
                    )));
                }
            },
        };

        let total = index.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = checked_elem_bytes(total, elem_bytes, OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }
        let err_flag = self.pool.alloc_zeroed(4)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut idx_ptr = i_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut src_dim_u64 = checked_u64(src_dim, OP, "src_dim")?;
        let mut idx_dim_u64 = checked_u64(idx_dim, OP, "idx_dim")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(total, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut src_dim_u64),
            arg_ptr(&mut idx_dim_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_gather_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_gather_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let x_bytes = x_buf.read_to_host_bytes()?;
            let i_bytes = i_buf.read_to_host_bytes()?;
            let mut out_host = vec![0u8; out_bytes];
            for o in 0..outer {
                for j in 0..idx_dim {
                    for inn in 0..inner {
                        let out_elem = (o * idx_dim + j) * inner + inn;
                        let i_elem = i_off_sz + out_elem;
                        let raw_idx = if idx_is_i64 != 0 {
                            let s = i_elem * 8;
                            i64::from_le_bytes([
                                i_bytes[s],
                                i_bytes[s + 1],
                                i_bytes[s + 2],
                                i_bytes[s + 3],
                                i_bytes[s + 4],
                                i_bytes[s + 5],
                                i_bytes[s + 6],
                                i_bytes[s + 7],
                            ])
                        } else {
                            let s = i_elem * 4;
                            i64::from(i32::from_le_bytes([
                                i_bytes[s],
                                i_bytes[s + 1],
                                i_bytes[s + 2],
                                i_bytes[s + 3],
                            ]))
                        };
                        if raw_idx < 0 || (raw_idx as usize) >= src_dim {
                            return Err(FireError::OutOfBounds(format!(
                                "{OP}: gather index {raw_idx} out of bounds for dim {dim} size {src_dim}"
                            )));
                        }
                        let src_elem = x_off_sz + (o * src_dim + (raw_idx as usize)) * inner + inn;
                        let s0 = src_elem * elem_bytes;
                        let d0 = out_elem * elem_bytes;
                        out_host[d0..d0 + elem_bytes]
                            .copy_from_slice(&x_bytes[s0..s0 + elem_bytes]);
                    }
                }
            }
            out.write_from_host_bytes(&out_host)?;
        } else if !capturing {
            let raw_flag = err_flag.read_to_host_bytes()?;
            if raw_flag.len() >= 4
                && u32::from_le_bytes([raw_flag[0], raw_flag[1], raw_flag[2], raw_flag[3]]) != 0
            {
                return Err(FireError::OutOfBounds(format!(
                    "{OP}: gather index out of bounds for dim {dim} size {src_dim}"
                )));
            }
        }
        Ok(out)
    }

    /// Native 17-dtype bounds-checked `index_select(x, dim, index)` on CUDA supporting `I32`/`I64`
    /// 1D index tensors across all 17 dtypes (including `I16`, `U16`, `U32`, `U64`).
    pub fn run_index_select17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_index_select17";
        let mut idx_is_i64: i32 = match index.dtype {
            DType::I32 => 0,
            DType::I64 => 1,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: index must be I32 or I64, got {other}"
                )));
            }
        };
        if index.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: index must be 1D, got {}",
                index.shape
            )));
        }
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let xd = x.shape.dims();
        let outer = xd[..dim].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
        })?;
        let inner = xd[dim + 1..].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
        })?;
        let src_dim = xd[dim];
        let idx_len = index.shape.dims()[0];

        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let i_owned = (!index.is_contiguous())
            .then(|| self.run_contiguous_copy(index))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match x.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "x")?;
                    self.validate_strided_bounds_cuda(buf, &x, OP, "x")?;
                    (buf, x.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'x', got {}",
                        other.device()
                    )));
                }
            },
        };
        let (i_buf, i_off_sz) = match i_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => match index.buf {
                StorageBuffer::Cuda(buf) => {
                    self.ensure_pool(buf, OP, "index")?;
                    self.validate_strided_bounds_cuda(buf, &index, OP, "index")?;
                    (buf, index.offset)
                }
                other => {
                    return Err(FireError::DeviceMismatch(format!(
                        "{OP}: expected Device::Cuda for 'index', got {}",
                        other.device()
                    )));
                }
            },
        };

        let total = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: output numel overflow")))?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = checked_elem_bytes(total, elem_bytes, OP, "out")?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }
        let err_flag = self.pool.alloc_zeroed(4)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut idx_ptr = i_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut src_dim_u64 = checked_u64(src_dim, OP, "src_dim")?;
        let mut idx_len_u64 = checked_u64(idx_len, OP, "idx_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid = grid_1d(total, BLOCK_1D, OP)?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut src_dim_u64),
            arg_ptr(&mut idx_len_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All device buffers belong to `self.pool` with validated bounds; `args` matches
        // `int17_index_select_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "int17_index_select_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let raw_flag = err_flag.read_to_host_bytes()?;
        if raw_flag.len() >= 4
            && u32::from_le_bytes([raw_flag[0], raw_flag[1], raw_flag[2], raw_flag[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: index_select index out of bounds for dim {dim} size {src_dim}"
            )));
        }
        Ok(out)
    }
}
