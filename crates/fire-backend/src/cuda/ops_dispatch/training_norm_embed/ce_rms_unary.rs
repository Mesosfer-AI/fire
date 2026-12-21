//! Fused extended cross-entropy, RMSNorm backward, and analytical unary backward CUDA
//! kernel launchers.

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::training_pointwise::{grid_rows_strided, index_is_i64, read_err_flag};
use super::super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    ensure_buf_capacity, grid_1d_strided, CudaBufRef, BLOCK_1D,
};
use crate::cpu::fused::{
    validate_cross_entropy_ext, validate_cross_entropy_ext_backward, validate_rms_norm_backward,
};
use crate::cpu::write_float_at;
use crate::cuda::kernels::cuda_unary_op_code;
use crate::cuda::kernels_nanochat::{
    cuda_nanochat_float_dtype_code, CUDA_NANOCHAT_CE_EXT_FWD_SRC,
    CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC, CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
    CUDA_NANOCHAT_RMS_NORM_BWD_SRC, CUDA_NANOCHAT_TANH_BWD_SRC, CUDA_NANOCHAT_UNARY_BWD_SRC,
};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{CrossEntropyOpts, ReductionMode, TensorView, UnaryOp};

impl CudaContext {
    fn count_valid_targets_contig(
        &self,
        t_buf: &CudaBuffer,
        t_off_sz: usize,
        numel: usize,
        ignore_index: i64,
        mut idx_is_i64: i32,
    ) -> FireResult<usize> {
        const OP: &str = "CudaContext::run_count_valid_targets";
        let count_buf = self.pool.alloc_zeroed(8)?;
        let blocks = numel.div_ceil(BLOCK_1D as usize).clamp(1, 1024);
        let grid = [checked_u32(blocks, OP, "grid_x")?, 1, 1];

        let mut t_ptr = t_buf.device_ptr();
        let mut out_ptr = count_buf.device_ptr();
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut vocab_u64 = 0u64;
        let mut ign = ignore_index;

        let mut args = [
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut t_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut idx_is_i64),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_count_valid_targets` in `CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_count_valid_targets",
                CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let raw = count_buf.read_to_host_bytes()?;
        if raw.len() < 8 {
            return Err(FireError::BackendError(format!(
                "{OP}: short counter readback ({} bytes, expected 8)",
                raw.len()
            )));
        }
        let count = u64::from_le_bytes([
            raw[0], raw[1], raw[2], raw[3], raw[4], raw[5], raw[6], raw[7],
        ]);
        usize::try_from(count).map_err(|_| {
            FireError::InvalidArgument(format!("{OP}: valid target count {count} overflows usize"))
        })
    }

    /// Counts elements in `I32`/`I64` `targets` not equal to `ignore_index` on CUDA, reading back
    /// only a single 8-byte `u64` counter.
    pub fn run_count_valid_targets(
        &self,
        targets: TensorView<'_>,
        ignore_index: i64,
    ) -> FireResult<usize> {
        const OP: &str = "CudaContext::run_count_valid_targets";
        let idx_is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        let numel = targets.shape.checked_numel()?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;
        if numel == 0 {
            return Ok(0);
        }
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;
        self.count_valid_targets_contig(t_ref.as_buf(), t_off_sz, numel, ignore_index, idx_is_i64)
    }

    /// Runs extended cross-entropy forward (`ignore_index`, `label_smoothing`,
    /// `ReductionMode::{None, Mean, Sum}`) natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64`
    /// targets) with on-device reduction and atomic bounds checking.
    pub fn run_cross_entropy_ext(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_cross_entropy_ext";
        let (n, v) = validate_cross_entropy_ext(&logits, &targets, opts)?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(logits.dtype)?;
        let mut idx_is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        let _ = self.require_cuda_buf_nc(&logits, OP, "logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;

        let out_shape = match opts.reduction {
            ReductionMode::None => Shape::new(&[n]),
            ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
        };
        let elem_bytes = logits.dtype.byte_size();
        if n == 0 {
            return match opts.reduction {
                ReductionMode::None => Ok((out_shape, self.pool.alloc_zeroed(0)?)),
                ReductionMode::Sum => Ok((out_shape, self.pool.alloc_zeroed(elem_bytes)?)),
                ReductionMode::Mean => {
                    let mut nan_bytes = [0u8; 4];
                    write_float_at(&mut nan_bytes[..elem_bytes], logits.dtype, 0, f32::NAN)?;
                    Ok((
                        out_shape,
                        self.pool.alloc_from_bytes(&nan_bytes[..elem_bytes])?,
                    ))
                }
            };
        }

        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(logits, OP, "logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;

        let row_loss = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, 4, OP, "row_loss")?)?;
        let row_valid = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, 4, OP, "row_valid")?)?;
        let err_flag = self.pool.alloc_zeroed(4)?;

        let grid = grid_rows_strided(n, OP)?;
        let mut l_ptr = l_ref.device_ptr();
        let mut t_ptr = t_ref.device_ptr();
        let mut rl_ptr = row_loss.device_ptr();
        let mut rv_ptr = row_valid.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut l_off = checked_u64(l_off_sz, OP, "l_off")?;
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut rows_u64 = checked_u64(n, OP, "rows")?;
        let mut vocab_u64 = checked_u64(v, OP, "vocab")?;
        let mut ign = opts.ignore_index;
        let mut smooth = opts.label_smoothing;

        let mut args = [
            arg_ptr(&mut l_ptr),
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut rl_ptr),
            arg_ptr(&mut rv_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut l_off),
            arg_ptr(&mut t_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut smooth),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_ce_ext_fwd` in `CUDA_NANOCHAT_CE_EXT_FWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_ce_ext_fwd",
                CUDA_NANOCHAT_CE_EXT_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if read_err_flag(&err_flag)? {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_ext target out of bounds for vocab size {v}"
            )));
        }

        match opts.reduction {
            ReductionMode::None => {
                let out = self.cast_f32_buf_on_device_nc(row_loss, n, logits.dtype)?;
                Ok((out_shape, out))
            }
            ReductionMode::Mean | ReductionMode::Sum => {
                let out = self.pool.alloc_uninit(elem_bytes)?;
                let mut out_ptr = out.device_ptr();
                let mut is_mean = u32::from(opts.reduction == ReductionMode::Mean);
                let mut fin_args = [
                    arg_ptr(&mut rl_ptr),
                    arg_ptr(&mut rv_ptr),
                    arg_ptr(&mut out_ptr),
                    arg_ptr(&mut rows_u64),
                    arg_ptr(&mut is_mean),
                    arg_ptr(&mut dtype_code),
                ];
                // SAFETY: `row_loss`, `row_valid`, and `out` belong to `self.pool` with validated
                // capacities; `fin_args` matches `fire_cuda_ce_reduce_finalize`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_ce_reduce_finalize",
                        CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC,
                        &[],
                        [1, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut fin_args,
                    )?;
                }
                Ok((out_shape, out))
            }
        }
    }

    /// Runs extended cross-entropy backward wrt `logits` natively on CUDA (`scale = 1.0`).
    pub fn run_cross_entropy_ext_backward(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<CudaBuffer> {
        self.run_cross_entropy_ext_backward_scaled(grad_out, logits, targets, opts, 1.0)
    }

    /// Runs extended cross-entropy backward wrt `logits` natively on CUDA with an extra `f32`
    /// `scale` multiplier applied in `f32` op-math (`F32`/`F16`/`BF16`, `I32`/`I64` targets).
    pub fn run_cross_entropy_ext_backward_scaled(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
        scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_cross_entropy_ext_backward_scaled";
        let (n, v) = validate_cross_entropy_ext_backward(&grad_out, &logits, &targets, opts)?;
        let dtype_code = cuda_nanochat_float_dtype_code(logits.dtype)?;
        let idx_is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&logits, OP, "logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;

        let out_elems = n
            .checked_mul(v)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: n*v overflow")))?;
        let out_bytes = checked_elem_bytes(out_elems, logits.dtype.byte_size(), OP, "grad_logits")?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(logits, OP, "logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;

        let valid_count_buf: Option<CudaBuffer> = if opts.reduction == ReductionMode::Mean {
            let count_buf = self.pool.alloc_zeroed(8)?;
            let c_grid = grid_1d_strided(n, OP)?;
            let mut t_ptr_c = t_ref.device_ptr();
            let mut c_out_ptr = count_buf.device_ptr();
            let mut t_off_c = checked_u64(t_off_sz, OP, "t_off")?;
            let mut n_u64_c = checked_u64(n, OP, "n")?;
            let mut vocab_u64_c = checked_u64(v, OP, "vocab")?;
            let mut ign_c = opts.ignore_index;
            let mut is_i64_c = idx_is_i64;
            let mut c_args = [
                arg_ptr(&mut t_ptr_c),
                arg_ptr(&mut c_out_ptr),
                arg_ptr(&mut t_off_c),
                arg_ptr(&mut n_u64_c),
                arg_ptr(&mut vocab_u64_c),
                arg_ptr(&mut ign_c),
                arg_ptr(&mut is_i64_c),
            ];
            // SAFETY: Validated pool buffers; `c_args` matches `fire_cuda_count_valid_targets`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_count_valid_targets",
                    CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
                    &[],
                    c_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut c_args,
                )?;
            }
            Some(count_buf)
        } else {
            None
        };

        let mut grad_logits = self.pool.alloc_uninit(out_bytes)?;
        let red_mode: u32 = match opts.reduction {
            ReductionMode::None => 0,
            ReductionMode::Mean => 1,
            ReductionMode::Sum => 2,
        };
        let _ = self.launch_ce_ext_bwd_p3(
            go_ref.as_buf(),
            go_off_sz,
            l_ref.as_buf(),
            l_off_sz,
            t_ref.as_buf(),
            t_off_sz,
            valid_count_buf.as_ref(),
            &mut grad_logits,
            n,
            v,
            opts.ignore_index,
            opts.label_smoothing,
            scale,
            red_mode,
            idx_is_i64,
            dtype_code,
        )?;
        Ok(grad_logits)
    }

    /// Runs fused shared-memory `RMSNorm` backward on CUDA (`F32`/`F16`/`BF16`), returning
    /// `(grad_x, Option<grad_weight>)` with on-device `F32 -> dtype` cast for `grad_weight`.
    pub fn run_rms_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        eps: f32,
    ) -> FireResult<(CudaBuffer, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_rms_norm_backward";
        let dim = validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&x, OP, "x")?;
        if let Some(w) = weight.as_ref() {
            let _ = self.require_cuda_buf_nc(w, OP, "weight")?;
        }

        let numel = x.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 || dim == 0 {
            let grad_x = self
                .pool
                .alloc_zeroed(checked_elem_bytes(numel, elem_bytes, OP, "grad_x")?)?;
            let grad_w = match weight {
                Some(_) => Some(self.pool.alloc_zeroed(checked_elem_bytes(
                    dim,
                    elem_bytes,
                    OP,
                    "grad_weight",
                )?)?),
                None => None,
            };
            return Ok((grad_x, grad_w));
        }

        let rows = numel / dim;
        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let (w_ref, w_off_sz) = match weight {
            Some(wv) => {
                let (r, off) = self.ensure_contiguous_cuda_nc(wv, OP, "weight")?;
                (Some(r), off)
            }
            None => (None, 0usize),
        };

        let grad_x = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, elem_bytes, OP, "grad_x")?)?;
        let grad_w_f32 = match weight {
            Some(_) => {
                Some(
                    self.pool
                        .alloc_zeroed(checked_elem_bytes(dim, 4, OP, "grad_w_f32")?)?,
                )
            }
            None => None,
        };

        let mut go_ptr = go_ref.device_ptr();
        let mut x_ptr = x_ref.device_ptr();
        let mut w_ptr = w_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr);
        let mut gx_ptr = grad_x.device_ptr();
        let mut gw_ptr = grad_w_f32.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_f32 = eps;
        let mut has_weight = i32::from(weight.is_some());

        // Each warp loads four adjacent columns per lane. Use the existing
        // scalar kernel for unaligned narrow views and weighted RMSNorm.
        let vector_bytes = (4 * elem_bytes) as u64;
        let specialized = dim == 128
            && weight.is_none()
            && matches!(x.dtype, DType::F16 | DType::F32)
            && (go_off_sz | x_off_sz) & 3 == 0
            && (go_ptr | x_ptr | gx_ptr) % vector_bytes == 0
            && std::env::var_os("FIRE_CUDA_RMS128_BWD").as_deref()
                != Some(std::ffi::OsStr::new("0"));
        let (kernel, blocks) = if specialized {
            (
                "fire_cuda_rms_norm_bwd128",
                rows.div_ceil((BLOCK_1D / 32) as usize),
            )
        } else {
            ("fire_cuda_rms_norm_bwd", rows)
        };
        let grid = grid_rows_strided(blocks, OP)?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut gw_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut eps_f32),
            arg_ptr(&mut has_weight),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated capacities; `weight`
        // and `grad_w_f32` are only dereferenced when `has_weight != 0`; `args` matches
        // both kernels in `CUDA_NANOCHAT_RMS_NORM_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                kernel,
                CUDA_NANOCHAT_RMS_NORM_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let grad_w = match grad_w_f32 {
            Some(buf_f32) => Some(self.cast_f32_buf_on_device_nc(buf_f32, dim, x.dtype)?),
            None => None,
        };
        Ok((grad_x, grad_w))
    }

    /// Launches `fire_cuda_unary_bwd` over `n` contiguous elements for any of the 32 [`UnaryOp`]
    /// variants across `F32`/`F16`/`BF16`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_unary_bwd(
        &self,
        grad_out: &CudaBuffer,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        go_offset: usize,
        x_offset: usize,
        n: usize,
        op: UnaryOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_unary_bwd";
        self.ensure_pool_nc(grad_out, OP, "grad_out")?;
        self.ensure_pool_nc(x, OP, "x")?;
        self.ensure_pool_nc(out, OP, "out")?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        ensure_buf_capacity(
            grad_out,
            checked_range_bytes(go_offset, n, elem_bytes, OP, "grad_out")?,
            OP,
            "grad_out",
        )?;
        ensure_buf_capacity(
            x,
            checked_range_bytes(x_offset, n, elem_bytes, OP, "x")?,
            OP,
            "x",
        )?;
        ensure_buf_capacity(
            out,
            checked_elem_bytes(n, elem_bytes, OP, "out")?,
            OP,
            "out",
        )?;
        if n == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        let grid = grid_1d_strided(n, OP)?;
        let mut go_ptr = grad_out.device_ptr();
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut go_off = checked_u64(go_offset, OP, "go_offset")?;
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = cuda_unary_op_code(op);

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut op_code),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_unary_bwd` in `CUDA_NANOCHAT_UNARY_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_unary_bwd",
                CUDA_NANOCHAT_UNARY_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Runs analytical unary backward for any [`UnaryOp`] natively on CUDA (`F32`/`F16`/`BF16`),
    /// materializing strided inputs via `run_contiguous_copy`.
    pub fn run_unary_backward(
        &self,
        op: UnaryOp,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_unary_backward";
        let _ = cuda_nanochat_float_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "unary_backward dtype mismatch: grad_out={} vs x={}",
                grad_out.dtype, x.dtype
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "unary_backward shape mismatch: grad_out={} vs x={}",
                grad_out.shape, x.shape
            )));
        }

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&x, OP, "x")?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        if matches!(
            op,
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign
        ) {
            return self.pool.alloc_zeroed(out_bytes);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        self.launch_unary_bwd(
            go_ref.as_buf(),
            x_ref.as_buf(),
            &mut out,
            go_off_sz,
            x_off_sz,
            numel,
            op,
            x.dtype,
        )?;
        Ok(out)
    }

    /// Computes the FP32 tanh input gradient using the saved forward output.
    pub(crate) fn run_tanh_backward_from_output_f32(
        &self,
        grad_out: TensorView<'_>,
        output: TensorView<'_>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_tanh_backward_from_output_f32";
        if grad_out.dtype != DType::F32 || output.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: expected FP32 inputs"
            )));
        }
        if grad_out.shape != output.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: input shapes differ"
            )));
        }
        let (grad, grad_offset) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (output_ref, output_offset) = self.ensure_contiguous_cuda_nc(output, OP, "output")?;
        let n = output.shape.checked_numel()?;
        let grad_in = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, 4, OP, "grad_in")?)?;
        if n == 0 {
            return Ok(grad_in);
        }
        let mut grad_ptr = grad.device_ptr();
        let mut output_ptr = output_ref.device_ptr();
        let mut grad_in_ptr = grad_in.device_ptr();
        let mut grad_offset = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut output_offset = checked_u64(output_offset, OP, "output_offset")?;
        let mut elements = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut grad_ptr),
            arg_ptr(&mut output_ptr),
            arg_ptr(&mut grad_in_ptr),
            arg_ptr(&mut grad_offset),
            arg_ptr(&mut output_offset),
            arg_ptr(&mut elements),
        ];
        // SAFETY: Both inputs have validated pool buffers and ranges. `grad_in` owns a
        // fresh allocation for n elements and `args` matches the kernel signature.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_tanh_bwd_from_output_f32",
                CUDA_NANOCHAT_TANH_BWD_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(grad_in)
    }
}
