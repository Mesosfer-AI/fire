//! FP16/BF16 NanoChat logits to FP32 loss input. Recompute tanh from the saved
//! 16-bit input in backward to avoid keeping a full FP32 activation alive.
use super::*;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::{
    CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC, CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
};
use crate::{CrossEntropyOpts, ReductionMode};

#[inline]
fn logits_16bit_dtype_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: raw_logits must be F16 or BF16, got {other}"
        ))),
    }
}

#[inline]
fn validate_label_smoothing(label_smoothing: f32, op: &str) -> FireResult<()> {
    if !(0.0..=1.0).contains(&label_smoothing) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: label_smoothing must be in [0.0, 1.0], got {label_smoothing}"
        )));
    }
    Ok(())
}

const SOFTCAP: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_softcap15(
    const unsigned char* x, const float* grad, unsigned char* out,
    unsigned long long xo, unsigned long long go, unsigned long long n,
    int logits_dtype) {
    const unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float y = tanhf(__fdiv_rn(fire_load_elem(x, xo + i, logits_dtype), 15.f));
        if (grad) {
            // Preserve each FP32 rounding boundary of eager backward.
            float dy = __fsub_rn(1.f, __fmul_rn(y, y));
            float g = __fmul_rn(__fmul_rn(grad[go + i], 15.f), dy);
            fire_store_elem(out, i, logits_dtype, __fdiv_rn(g, 15.f));
        } else {
            ((float*)out)[i] = __fmul_rn(y, 15.f);
        }
    }
}
"#
);

impl crate::cuda::CudaContext {
    pub(crate) fn run_softcap15(
        &self,
        x: TensorView<'_>,
        grad: Option<TensorView<'_>>,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "softcap15";
        if !matches!(x.dtype, DType::F16 | DType::BF16)
            || grad.is_some_and(|g| g.dtype != DType::F32)
        {
            return Err(FireError::DTypeMismatch(
                "softcap15 requires FP16 or BF16 logits and FP32 gradient".into(),
            ));
        }
        if grad.is_some_and(|g| g.shape != x.shape) {
            return Err(FireError::ShapeMismatch("softcap15 gradient shape".into()));
        }
        let n = x.shape.checked_numel()?;
        let (input, offset) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let upstream = grad
            .map(|g| self.ensure_contiguous_cuda_nc(g, OP, "grad"))
            .transpose()?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let out = self.pool.alloc_uninit(checked_elem_bytes(
            n,
            if grad.is_some() { 2 } else { 4 },
            OP,
            "out",
        )?)?;
        let mut xp = input.as_buf().device_ptr();
        let (mut gp, grad_offset) = upstream
            .as_ref()
            .map_or((0, 0), |(buf, off)| (buf.as_buf().device_ptr(), *off));
        let mut yp = out.device_ptr();
        let mut xo = checked_u64(offset, OP, "offset")?;
        let mut go = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut logits_dt: i32 = match x.dtype {
            DType::F16 => 1,
            DType::BF16 => 2,
            _ => unreachable!(),
        };
        let mut args = [
            arg_ptr(&mut xp),
            arg_ptr(&mut gp),
            arg_ptr(&mut yp),
            arg_ptr(&mut xo),
            arg_ptr(&mut go),
            arg_ptr(&mut count),
            arg_ptr(&mut logits_dt),
        ];
        // SAFETY: contiguous views have checked capacities and offsets. Null gp selects forward.
        unsafe {
            self.launch_cached_kernel(
                "fire_softcap15",
                SOFTCAP,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Fused CUDA backward for `cross_entropy(softcap15(raw), targets)` writing FP16/BF16
    /// gradients directly without materializing full FP32 logits or FP32 `grad_softcap`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_softcap15_ce_ext_backward_scaled(
        &self,
        grad_out: TensorView<'_>,
        raw_logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
        rows: usize,
        vocab: usize,
        scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_softcap15_ce_ext_backward_scaled";
        if grad_out.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out must be F32, got {}",
                grad_out.dtype
            )));
        }
        if !matches!(raw_logits.dtype, DType::F16 | DType::BF16) {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: raw_logits must be F16 or BF16, got {}",
                raw_logits.dtype
            )));
        }
        let idx_is_i64: i32 = match targets.dtype {
            DType::I32 => 0,
            DType::I64 => 1,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: targets must be I32 or I64, got {other}"
                )))
            }
        };
        validate_label_smoothing(opts.label_smoothing, OP)?;
        if vocab == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: vocab must be > 0"
            )));
        }
        let expected_elems = rows
            .checked_mul(vocab)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*vocab overflow")))?;
        if raw_logits.shape.checked_numel()? != expected_elems {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: raw_logits numel {} does not match rows*vocab ({rows}*{vocab})",
                raw_logits.shape.numel()
            )));
        }
        if targets.shape.dims() != [rows] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: targets shape {} must match [{rows}]",
                targets.shape
            )));
        }
        match opts.reduction {
            ReductionMode::None if grad_out.shape.dims() != [rows] => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: grad_out shape {} must match [{rows}] for reduction=none",
                    grad_out.shape
                )));
            }
            ReductionMode::Mean | ReductionMode::Sum if grad_out.shape.numel() != 1 => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: grad_out must be scalar for mean/sum reduction, got {}",
                    grad_out.shape
                )));
            }
            _ => {}
        }

        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&raw_logits, OP, "raw_logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;
        if rows == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(raw_logits, OP, "raw_logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;

        let valid_count_buf: Option<CudaBuffer> = if opts.reduction == ReductionMode::Mean {
            let count_buf = self.pool.alloc_zeroed(8)?;
            let c_grid = grid_1d_strided(rows, OP)?;
            let mut t_ptr_c = t_ref.device_ptr();
            let mut c_out_ptr = count_buf.device_ptr();
            let mut t_off_c = checked_u64(t_off_sz, OP, "t_off")?;
            let mut n_u64_c = checked_u64(rows, OP, "rows")?;
            let mut vocab_u64_c = checked_u64(vocab, OP, "vocab")?;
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

        let out_bytes = checked_elem_bytes(expected_elems, 2, OP, "grad_raw_logits")?;
        let grad_raw = self.pool.alloc_uninit(out_bytes)?;
        let red_mode: u32 = match opts.reduction {
            ReductionMode::None => 0,
            ReductionMode::Mean => 1,
            ReductionMode::Sum => 2,
        };
        let grid = [checked_u32(rows.clamp(1, MAX_GRID_X), OP, "grid_x")?, 1, 1];
        let mut go_ptr = go_ref.device_ptr();
        let mut l_ptr = l_ref.device_ptr();
        let mut t_ptr = t_ref.device_ptr();
        let mut vc_ptr = valid_count_buf
            .as_ref()
            .map_or(0u64, CudaBuffer::device_ptr);
        let mut gl_ptr = grad_raw.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut l_off = checked_u64(l_off_sz, OP, "l_off")?;
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut vocab_u64 = checked_u64(vocab, OP, "vocab")?;
        let mut ign = opts.ignore_index;
        let mut smooth = opts.label_smoothing;
        let mut ext_scale = scale;
        let mut rmode = red_mode;
        let mut is_i64 = idx_is_i64;
        let mut logits_dt: i32 = match raw_logits.dtype {
            DType::F16 => 1,
            DType::BF16 => 2,
            _ => unreachable!(),
        };
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut l_ptr),
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut vc_ptr),
            arg_ptr(&mut gl_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut l_off),
            arg_ptr(&mut t_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut smooth),
            arg_ptr(&mut ext_scale),
            arg_ptr(&mut rmode),
            arg_ptr(&mut is_i64),
            arg_ptr(&mut logits_dt),
        ];
        // SAFETY: Validated pool buffers; `args` matches `fire_cuda_softcap15_ce_ext_bwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_softcap15_ce_ext_bwd",
                SOFTCAP15_CE_BWD,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(grad_raw)
    }

    /// Single-pass vectorized CUDA forward for `cross_entropy(softcap15(raw_logits), targets)`
    /// returning `(loss_shape, loss_f32, lse_f32, valid_count_u64)` with zero host sync stalls.
    pub(crate) fn run_softcap15_ce_forward(
        &self,
        raw_logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_softcap15_ce_forward";
        let mut logits_dt = logits_16bit_dtype_code(raw_logits.dtype, OP)?;
        let mut is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        validate_label_smoothing(opts.label_smoothing, OP)?;
        if raw_logits.shape.rank() != 2 || targets.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expects raw_logits [N, V] and targets [N], got {} and {}",
                raw_logits.shape, targets.shape
            )));
        }
        let rows = raw_logits.shape.dims()[0];
        let vocab = raw_logits.shape.dims()[1];
        if targets.shape.dims()[0] != rows {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: targets shape {} must match [{rows}]",
                targets.shape
            )));
        }
        if vocab == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: vocab must be > 0"
            )));
        }
        let _ = raw_logits.shape.checked_numel()?;
        let _ = self.require_cuda_buf_nc(&raw_logits, OP, "raw_logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;

        let loss_shape = match opts.reduction {
            ReductionMode::None => Shape::new(&[rows]),
            ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
        };
        if rows == 0 {
            let loss_buf = match opts.reduction {
                ReductionMode::None => self.pool.alloc_zeroed(0)?,
                ReductionMode::Sum => self.pool.alloc_zeroed(4)?,
                ReductionMode::Mean => self.pool.alloc_from_bytes(&f32::NAN.to_le_bytes())?,
            };
            let lse_buf = self.pool.alloc_zeroed(0)?;
            let valid_count = self.pool.alloc_zeroed(8)?;
            return Ok((loss_shape, loss_buf, lse_buf, valid_count));
        }

        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(raw_logits, OP, "raw_logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;

        let row_bytes = checked_elem_bytes(rows, 4, OP, "row_loss")?;
        let row_loss = self.pool.alloc_uninit(row_bytes)?;
        let row_valid = self.pool.alloc_uninit(row_bytes)?;
        let lse_out = self.pool.alloc_uninit(row_bytes)?;
        let valid_count = self.pool.alloc_zeroed(8)?;

        let grid = grid_rows_strided(rows, OP)?;
        let mut l_ptr = l_ref.device_ptr();
        let mut t_ptr = t_ref.device_ptr();
        let mut rl_ptr = row_loss.device_ptr();
        let mut rv_ptr = row_valid.device_ptr();
        let mut lse_ptr = lse_out.device_ptr();
        let mut vc_ptr = valid_count.device_ptr();
        let mut l_off = checked_u64(l_off_sz, OP, "l_off")?;
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut vocab_u64 = checked_u64(vocab, OP, "vocab")?;
        let mut ign = opts.ignore_index;
        let mut smooth = opts.label_smoothing;

        let mut args = [
            arg_ptr(&mut l_ptr),
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut rl_ptr),
            arg_ptr(&mut rv_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut vc_ptr),
            arg_ptr(&mut l_off),
            arg_ptr(&mut t_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut smooth),
            arg_ptr(&mut is_i64),
            arg_ptr(&mut logits_dt),
        ];
        // SAFETY: Validated pool buffers; `args` matches `fire_cuda_softcap15_ce_fwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_softcap15_ce_fwd",
                CUDA_SOFTCAP15_CE_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let loss_buf = match opts.reduction {
            ReductionMode::None => row_loss,
            ReductionMode::Mean | ReductionMode::Sum => {
                let out = self.pool.alloc_uninit(4)?;
                let mut out_ptr = out.device_ptr();
                let mut is_mean = u32::from(opts.reduction == ReductionMode::Mean);
                let mut out_dt: i32 = 0;
                let mut fin_args = [
                    arg_ptr(&mut rl_ptr),
                    arg_ptr(&mut rv_ptr),
                    arg_ptr(&mut out_ptr),
                    arg_ptr(&mut rows_u64),
                    arg_ptr(&mut is_mean),
                    arg_ptr(&mut out_dt),
                ];
                // SAFETY: Validated pool buffers; `fin_args` matches `fire_cuda_ce_reduce_finalize`.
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
                out
            }
        };

        Ok((loss_shape, loss_buf, lse_out, valid_count))
    }

    /// Single-pass vectorized CUDA backward for `cross_entropy(softcap15(raw_logits), targets)`
    /// consuming saved FP32 `lse` and `u64` `valid_count` in one launch with zero shared memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_softcap15_ce_backward_lse(
        &self,
        grad_out: TensorView<'_>,
        raw_logits: TensorView<'_>,
        targets: TensorView<'_>,
        lse: TensorView<'_>,
        valid_count: TensorView<'_>,
        opts: CrossEntropyOpts,
        rows: usize,
        vocab: usize,
        scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_softcap15_ce_backward_lse";
        if grad_out.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out must be F32, got {}",
                grad_out.dtype
            )));
        }
        let mut logits_dt = logits_16bit_dtype_code(raw_logits.dtype, OP)?;
        let mut is_i64 = index_is_i64(targets.dtype, OP, "targets")?;
        if lse.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: lse must be F32, got {}",
                lse.dtype
            )));
        }
        if valid_count.dtype != DType::U64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: valid_count must be U64, got {}",
                valid_count.dtype
            )));
        }
        validate_label_smoothing(opts.label_smoothing, OP)?;
        if vocab == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: vocab must be > 0"
            )));
        }
        let expected_elems = rows
            .checked_mul(vocab)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*vocab overflow")))?;
        if raw_logits.shape.checked_numel()? != expected_elems {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: raw_logits numel {} does not match rows*vocab ({rows}*{vocab})",
                raw_logits.shape.numel()
            )));
        }
        if targets.shape.dims() != [rows] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: targets shape {} must match [{rows}]",
                targets.shape
            )));
        }
        if lse.shape.dims() != [rows] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lse shape {} must match [{rows}]",
                lse.shape
            )));
        }
        if valid_count.shape.dims() != [1] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: valid_count shape {} must match [1]",
                valid_count.shape
            )));
        }
        match opts.reduction {
            ReductionMode::None if grad_out.shape.dims() != [rows] => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: grad_out shape {} must match [{rows}] for reduction=none",
                    grad_out.shape
                )));
            }
            ReductionMode::Mean | ReductionMode::Sum if grad_out.shape.numel() != 1 => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: grad_out must be scalar for mean/sum reduction, got {}",
                    grad_out.shape
                )));
            }
            _ => {}
        }

        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&raw_logits, OP, "raw_logits")?;
        let _ = self.require_cuda_buf_nc(&targets, OP, "targets")?;
        let _ = self.require_cuda_buf_nc(&lse, OP, "lse")?;
        let _ = self.require_cuda_buf_nc(&valid_count, OP, "valid_count")?;
        if rows == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (l_ref, l_off_sz) = self.ensure_contiguous_cuda_nc(raw_logits, OP, "raw_logits")?;
        let (t_ref, t_off_sz) = self.ensure_contiguous_cuda_nc(targets, OP, "targets")?;
        let (lse_ref, lse_off_sz) = self.ensure_contiguous_cuda_nc(lse, OP, "lse")?;
        let (vc_ref, vc_off_sz) = self.ensure_contiguous_cuda_nc(valid_count, OP, "valid_count")?;

        let out_bytes = checked_elem_bytes(expected_elems, 2, OP, "grad_raw_logits")?;
        let grad_raw = self.pool.alloc_uninit(out_bytes)?;
        let grid = grid_rows_strided(rows, OP)?;

        let mut go_ptr = go_ref.device_ptr();
        let mut l_ptr = l_ref.device_ptr();
        let mut t_ptr = t_ref.device_ptr();
        let mut lse_ptr = lse_ref.device_ptr();
        let mut vc_ptr = vc_ref.device_ptr();
        let mut gl_ptr = grad_raw.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut l_off = checked_u64(l_off_sz, OP, "l_off")?;
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut lse_off = checked_u64(lse_off_sz, OP, "lse_off")?;
        let mut vc_off = checked_u64(vc_off_sz, OP, "vc_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut vocab_u64 = checked_u64(vocab, OP, "vocab")?;
        let mut ign = opts.ignore_index;
        let mut smooth = opts.label_smoothing;
        let mut ext_scale = scale;
        let mut rmode: u32 = match opts.reduction {
            ReductionMode::None => 0,
            ReductionMode::Mean => 1,
            ReductionMode::Sum => 2,
        };

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut l_ptr),
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut vc_ptr),
            arg_ptr(&mut gl_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut l_off),
            arg_ptr(&mut t_off),
            arg_ptr(&mut lse_off),
            arg_ptr(&mut vc_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut smooth),
            arg_ptr(&mut ext_scale),
            arg_ptr(&mut rmode),
            arg_ptr(&mut is_i64),
            arg_ptr(&mut logits_dt),
        ];
        // SAFETY: Validated pool buffers; `args` matches `fire_cuda_softcap15_ce_bwd_lse`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_softcap15_ce_bwd_lse",
                CUDA_SOFTCAP15_CE_BWD_LSE_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(grad_raw)
    }
}

const SOFTCAP15_CE_BWD: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_sc15_max_nan(float a, float b) {
    if (isnan(a)) return a;
    if (isnan(b)) return b;
    return (b > a) ? b : a;
}

extern "C" __global__ void fire_cuda_softcap15_ce_ext_bwd(
    const float* __restrict__ grad_out,
    const unsigned char* __restrict__ raw_logits,
    const unsigned char* __restrict__ targets,
    const unsigned long long* __restrict__ valid_count_ptr,
    unsigned char* __restrict__ grad_raw_logits,
    unsigned long long go_off,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    float ext_scale,
    unsigned int red_mode,
    int idx_is_i64,
    int logits_dtype
) {
    __shared__ float s_buf[8];
    __shared__ float s_sum[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long valid_count =
        (red_mode == 1u && valid_count_ptr != 0) ? valid_count_ptr[0] : 1ULL;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        unsigned long long out_base = r * vocab;
        if (target == ignore_index
            || target < 0LL
            || (unsigned long long)target >= vocab
            || (red_mode == 1u && valid_count == 0ULL)) {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                fire_store_elem(grad_raw_logits, out_base + c, logits_dtype, 0.0f);
            }
            __syncthreads();
            continue;
        }

        unsigned long long in_base = l_off + r * vocab;

        // Pass 1: warp-shuffle row max over softcapped FP32 logits with NaN propagation.
        float local_max = __uint_as_float(0xFF800000u);
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float y = tanhf(__fdiv_rn(fire_load_elem(raw_logits, in_base + c, logits_dtype), 15.f));
            float z = __fmul_rn(y, 15.f);
            local_max = fire_sc15_max_nan(local_max, z);
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fire_sc15_max_nan(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if (lane == 0u) {
            s_buf[warp_id] = local_max;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float wm = (lane < 8u) ? s_buf[lane] : __uint_as_float(0xFF800000u);
            for (int off = 4; off > 0; off >>= 1) {
                wm = fire_sc15_max_nan(wm, __shfl_down_sync(0xffffffffu, wm, off));
            }
            if (lane == 0u) {
                s_buf[0] = wm;
            }
        }
        __syncthreads();
        float row_max = s_buf[0];

        // Pass 2: warp-shuffle sum_exp.
        float local_sum = 0.0f;
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float y = tanhf(__fdiv_rn(fire_load_elem(raw_logits, in_base + c, logits_dtype), 15.f));
            float z = __fmul_rn(y, 15.f);
            local_sum += expf(z - row_max);
        }
        for (int off = 16; off > 0; off >>= 1) {
            local_sum += __shfl_down_sync(0xffffffffu, local_sum, off);
        }
        if (lane == 0u) {
            s_sum[warp_id] = local_sum;
        }
        __syncthreads();
        if (warp_id == 0u) {
            float ws = (lane < 8u) ? s_sum[lane] : 0.0f;
            for (int off = 4; off > 0; off >>= 1) {
                ws += __shfl_down_sync(0xffffffffu, ws, off);
            }
            if (lane == 0u) {
                s_sum[0] = ws;
            }
        }
        __syncthreads();
        float sum_exp = s_sum[0];

        float row_scale = 0.0f;
        if (red_mode == 0u) {
            row_scale = grad_out[go_off + r] * ext_scale;
        } else if (red_mode == 1u) {
            row_scale = (grad_out[go_off] / (float)valid_count) * ext_scale;
        } else {
            row_scale = grad_out[go_off] * ext_scale;
        }

        float inv_sum = 1.0f / sum_exp;
        float smooth_w = label_smoothing / (float)vocab;
        float target_w = 1.0f - label_smoothing;
        unsigned long long target_u = (unsigned long long)target;

        // Pass 3: fused CE + softcap15 derivative directly to FP16/BF16 matching unfused rounding.
        for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
            float y = tanhf(__fdiv_rn(fire_load_elem(raw_logits, in_base + c, logits_dtype), 15.f));
            float z = __fmul_rn(y, 15.f);
            float p = expf(z - row_max) * inv_sum;
            float q = (c == target_u) ? (smooth_w + target_w) : smooth_w;
            float g_ce = row_scale * (p - q);
            float dy = __fsub_rn(1.f, __fmul_rn(y, y));
            float g = __fmul_rn(__fmul_rn(g_ce, 15.f), dy);
            fire_store_elem(grad_raw_logits, out_base + c, logits_dtype, __fdiv_rn(g, 15.f));
        }
        __syncthreads();
    }
}
"#
);

pub(crate) const CUDA_SOFTCAP15_CE_FWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float fire_sc15_unpack_16(unsigned short bits, int logits_dtype) {
    return (logits_dtype == 1) ? fire_f16_to_f32(bits) : fire_bf16_to_f32(bits);
}

__device__ __forceinline__ float fire_sc15_cap(float x) {
    return __fmul_rn(tanhf(__fdiv_rn(x, 15.f)), 15.f);
}

__device__ __forceinline__ void fire_sc15_online_push(float& m, float& d, float z) {
    if (isnan(m)) {
        return;
    }
    if (isnan(z)) {
        m = z;
        d = z;
        return;
    }
    if (z > m) {
        d = (d == 0.0f) ? 1.0f : (d * expf(m - z) + 1.0f);
        m = z;
    } else {
        d += expf(z - m);
    }
}

__device__ __forceinline__ void fire_sc15_online_merge(float& m, float& d, float om, float od) {
    if (isnan(m) || isnan(d) || isnan(om) || isnan(od)) {
        float qnan = __int_as_float(0x7FC00000);
        m = qnan;
        d = qnan;
        return;
    }
    if (od == 0.0f) {
        return;
    }
    if (d == 0.0f) {
        m = om;
        d = od;
        return;
    }
    if (om > m) {
        d = d * expf(m - om) + od;
        m = om;
    } else {
        d = d + od * expf(om - m);
    }
}

extern "C" __global__ void fire_cuda_softcap15_ce_fwd(
    const unsigned char* __restrict__ raw_logits,
    const unsigned char* __restrict__ targets,
    float* __restrict__ row_loss,
    unsigned int* __restrict__ row_valid,
    float* __restrict__ lse_out,
    unsigned long long* __restrict__ valid_count,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    int idx_is_i64,
    int logits_dtype
) {
    __shared__ float s_m[8];
    __shared__ float s_d[8];
    __shared__ float s_z[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long block_valid = 0ULL;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        if (target == ignore_index) {
            if (tid == 0u) {
                row_loss[r] = 0.0f;
                row_valid[r] = 0u;
                lse_out[r] = 0.0f;
            }
            __syncthreads();
            continue;
        }
        if (target < 0LL || (unsigned long long)target >= vocab) {
            if (tid == 0u) {
                float qnan = __int_as_float(0x7FC00000);
                row_loss[r] = qnan;
                row_valid[r] = 1u;
                lse_out[r] = qnan;
            }
            __syncthreads();
            continue;
        }

        const unsigned char* row_ptr = raw_logits + (l_off + r * vocab) * 2ULL;
        const unsigned short* row_u16 = (const unsigned short*)row_ptr;
        float m = __uint_as_float(0xFF800000u);
        float d = 0.0f;
        float sum_z = 0.0f;

        if ((((unsigned long long)row_ptr) & 15ULL) == 0ULL) {
            const uint4* row_v4 = (const uint4*)row_ptr;
            unsigned long long vec_count = vocab >> 3ULL;
            for (unsigned long long vi = (unsigned long long)tid; vi < vec_count; vi += 256ULL) {
                uint4 v = row_v4[vi];
                unsigned short h[8];
                h[0] = (unsigned short)(v.x & 0xFFFFu);
                h[1] = (unsigned short)(v.x >> 16u);
                h[2] = (unsigned short)(v.y & 0xFFFFu);
                h[3] = (unsigned short)(v.y >> 16u);
                h[4] = (unsigned short)(v.z & 0xFFFFu);
                h[5] = (unsigned short)(v.z >> 16u);
                h[6] = (unsigned short)(v.w & 0xFFFFu);
                h[7] = (unsigned short)(v.w >> 16u);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float z = fire_sc15_cap(fire_sc15_unpack_16(h[k], logits_dtype));
                    fire_sc15_online_push(m, d, z);
                    sum_z += z;
                }
            }
            for (unsigned long long c = (vocab & ~7ULL) + (unsigned long long)tid;
                 c < vocab;
                 c += 256ULL) {
                float z = fire_sc15_cap(fire_sc15_unpack_16(row_u16[c], logits_dtype));
                fire_sc15_online_push(m, d, z);
                sum_z += z;
            }
        } else {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                float z = fire_sc15_cap(fire_sc15_unpack_16(row_u16[c], logits_dtype));
                fire_sc15_online_push(m, d, z);
                sum_z += z;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float om = __shfl_down_sync(0xffffffffu, m, off);
            float od = __shfl_down_sync(0xffffffffu, d, off);
            float oz = __shfl_down_sync(0xffffffffu, sum_z, off);
            fire_sc15_online_merge(m, d, om, od);
            sum_z += oz;
        }
        if (lane == 0u) {
            s_m[warp_id] = m;
            s_d[warp_id] = d;
            s_z[warp_id] = sum_z;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float wm = (lane < 8u) ? s_m[lane] : __uint_as_float(0xFF800000u);
            float wd = (lane < 8u) ? s_d[lane] : 0.0f;
            float wz = (lane < 8u) ? s_z[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float om = __shfl_down_sync(0xffffffffu, wm, off);
                float od = __shfl_down_sync(0xffffffffu, wd, off);
                float oz = __shfl_down_sync(0xffffffffu, wz, off);
                fire_sc15_online_merge(wm, wd, om, od);
                wz += oz;
            }
            if (lane == 0u) {
                float lse = wm + logf(wd);
                lse_out[r] = lse;
                float x_t = fire_sc15_unpack_16(row_u16[(unsigned long long)target], logits_dtype);
                float tz = fire_sc15_cap(x_t);
                float nll = (label_smoothing < 1.0f)
                    ? (1.0f - label_smoothing) * (lse - tz)
                    : 0.0f;
                float smooth = (label_smoothing > 0.0f)
                    ? label_smoothing * (lse - wz / (float)vocab)
                    : 0.0f;
                row_loss[r] = nll + smooth;
                row_valid[r] = 1u;
                block_valid += 1ULL;
            }
        }
        __syncthreads();
    }

    if (tid == 0u && block_valid > 0ULL) {
        atomicAdd(valid_count, block_valid);
    }
}
"#
);

pub(crate) const CUDA_SOFTCAP15_CE_BWD_LSE_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ unsigned short fire_sc15_bwd_elem(
    unsigned short raw_bits,
    unsigned long long c,
    unsigned long long target_u,
    float row_lse,
    float row_scale,
    float target_w,
    float smooth_term,
    int logits_dtype
) {
    float x = (logits_dtype == 1) ? fire_f16_to_f32(raw_bits) : fire_bf16_to_f32(raw_bits);
    float y = tanhf(__fdiv_rn(x, 15.f));
    float z = __fmul_rn(y, 15.f);
    float p = expf(z - row_lse);
    float q = ((c == target_u) ? target_w : 0.0f) + smooth_term;
    float g_ce = row_scale * (p - q);
    float dy = __fsub_rn(1.f, __fmul_rn(y, y));
    float g = __fdiv_rn(__fmul_rn(__fmul_rn(g_ce, 15.f), dy), 15.f);
    return (logits_dtype == 1) ? fire_f32_to_f16(g) : fire_f32_to_bf16(g);
}

extern "C" __global__ void fire_cuda_softcap15_ce_bwd_lse(
    const float* __restrict__ grad_out,
    const unsigned char* __restrict__ raw_logits,
    const unsigned char* __restrict__ targets,
    const float* __restrict__ lse,
    const unsigned long long* __restrict__ valid_count_ptr,
    unsigned char* __restrict__ grad_raw_logits,
    unsigned long long go_off,
    unsigned long long l_off,
    unsigned long long t_off,
    unsigned long long lse_off,
    unsigned long long vc_off,
    unsigned long long rows,
    unsigned long long vocab,
    long long ignore_index,
    float label_smoothing,
    float ext_scale,
    unsigned int red_mode,
    int idx_is_i64,
    int logits_dtype
) {
    unsigned int tid = threadIdx.x;
    unsigned long long vc =
        (red_mode == 1u && valid_count_ptr != 0) ? valid_count_ptr[vc_off] : 1ULL;
    unsigned long long vec_count = vocab >> 3ULL;
    unsigned long long vec_elems = vocab & ~7ULL;
    float smooth_term = label_smoothing / (float)vocab;
    float target_w = 1.0f - label_smoothing;

    for (unsigned long long r = (unsigned long long)blockIdx.x;
         r < rows;
         r += (unsigned long long)gridDim.x) {
        long long target = (idx_is_i64 != 0)
            ? ((const long long*)targets)[t_off + r]
            : (long long)(((const int*)targets)[t_off + r]);

        unsigned char* out_row = grad_raw_logits + (r * vocab) * 2ULL;
        unsigned short* out_u16 = (unsigned short*)out_row;
        int out_aligned = ((((unsigned long long)out_row) & 15ULL) == 0ULL) ? 1 : 0;

        if (target == ignore_index
            || target < 0LL
            || (unsigned long long)target >= vocab
            || (red_mode == 1u && vc == 0ULL)) {
            if (out_aligned != 0) {
                uint4* out_v4 = (uint4*)out_row;
                uint4 zero_v4 = {0u, 0u, 0u, 0u};
                for (unsigned long long vi = (unsigned long long)tid; vi < vec_count; vi += 256ULL) {
                    out_v4[vi] = zero_v4;
                }
                for (unsigned long long c = vec_elems + (unsigned long long)tid;
                     c < vocab;
                     c += 256ULL) {
                    out_u16[c] = (unsigned short)0u;
                }
            } else {
                for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                    out_u16[c] = (unsigned short)0u;
                }
            }
            continue;
        }

        const unsigned char* in_row = raw_logits + (l_off + r * vocab) * 2ULL;
        const unsigned short* in_u16 = (const unsigned short*)in_row;
        float row_lse = lse[lse_off + r];
        float go = (red_mode == 0u) ? grad_out[go_off + r] : grad_out[go_off];
        float row_scale = (red_mode == 1u)
            ? (go / (float)vc) * ext_scale
            : go * ext_scale;
        unsigned long long target_u = (unsigned long long)target;

        if (out_aligned != 0 && ((((unsigned long long)in_row) & 15ULL) == 0ULL)) {
            const uint4* in_v4 = (const uint4*)in_row;
            uint4* out_v4 = (uint4*)out_row;
            for (unsigned long long vi = (unsigned long long)tid; vi < vec_count; vi += 256ULL) {
                uint4 vin = in_v4[vi];
                unsigned long long base_c = vi << 3ULL;
                unsigned short h_in[8];
                h_in[0] = (unsigned short)(vin.x & 0xFFFFu);
                h_in[1] = (unsigned short)(vin.x >> 16u);
                h_in[2] = (unsigned short)(vin.y & 0xFFFFu);
                h_in[3] = (unsigned short)(vin.y >> 16u);
                h_in[4] = (unsigned short)(vin.z & 0xFFFFu);
                h_in[5] = (unsigned short)(vin.z >> 16u);
                h_in[6] = (unsigned short)(vin.w & 0xFFFFu);
                h_in[7] = (unsigned short)(vin.w >> 16u);
                unsigned short h_out[8];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    h_out[k] = fire_sc15_bwd_elem(
                        h_in[k],
                        base_c + (unsigned long long)k,
                        target_u,
                        row_lse,
                        row_scale,
                        target_w,
                        smooth_term,
                        logits_dtype
                    );
                }
                uint4 vout;
                vout.x = (unsigned int)h_out[0] | (((unsigned int)h_out[1]) << 16u);
                vout.y = (unsigned int)h_out[2] | (((unsigned int)h_out[3]) << 16u);
                vout.z = (unsigned int)h_out[4] | (((unsigned int)h_out[5]) << 16u);
                vout.w = (unsigned int)h_out[6] | (((unsigned int)h_out[7]) << 16u);
                out_v4[vi] = vout;
            }
            for (unsigned long long c = vec_elems + (unsigned long long)tid;
                 c < vocab;
                 c += 256ULL) {
                out_u16[c] = fire_sc15_bwd_elem(
                    in_u16[c],
                    c,
                    target_u,
                    row_lse,
                    row_scale,
                    target_w,
                    smooth_term,
                    logits_dtype
                );
            }
        } else {
            for (unsigned long long c = (unsigned long long)tid; c < vocab; c += 256ULL) {
                out_u16[c] = fire_sc15_bwd_elem(
                    in_u16[c],
                    c,
                    target_u,
                    row_lse,
                    row_scale,
                    target_w,
                    smooth_term,
                    logits_dtype
                );
            }
        }
    }
}
"#
);

#[cfg(test)]
mod tests {
    use super::{
        CUDA_SOFTCAP15_CE_BWD_LSE_SRC, CUDA_SOFTCAP15_CE_FWD_SRC, SOFTCAP, SOFTCAP15_CE_BWD,
    };

    #[test]
    fn softcap_kernels_parameterize_logits_dtype_without_hardcoded_f16() {
        assert!(SOFTCAP.contains("int logits_dtype"));
        assert!(SOFTCAP.contains("fire_load_elem(x, xo + i, logits_dtype)"));
        assert!(SOFTCAP.contains("fire_store_elem(out, i, logits_dtype,"));
        assert!(!SOFTCAP.contains("fire_load_elem(x, xo + i, 1)"));
        assert!(!SOFTCAP.contains("fire_store_elem(out, i, 1,"));

        assert!(SOFTCAP15_CE_BWD.contains("int logits_dtype"));
        assert_eq!(
            SOFTCAP15_CE_BWD
                .matches("fire_load_elem(raw_logits, in_base + c, logits_dtype)")
                .count(),
            3
        );
        assert_eq!(
            SOFTCAP15_CE_BWD
                .matches("fire_store_elem(grad_raw_logits, out_base + c, logits_dtype,")
                .count(),
            2
        );
        assert!(!SOFTCAP15_CE_BWD.contains("fire_load_elem(raw_logits, in_base + c, 1)"));
        assert!(!SOFTCAP15_CE_BWD.contains("fire_store_elem(grad_raw_logits, out_base + c, 1,"));
    }

    #[test]
    fn softcap15_ce_lse_kernels_satisfy_nvrtc_and_vectorized_invariants() {
        for (name, src) in [
            ("fire_cuda_softcap15_ce_fwd", CUDA_SOFTCAP15_CE_FWD_SRC),
            (
                "fire_cuda_softcap15_ce_bwd_lse",
                CUDA_SOFTCAP15_CE_BWD_LSE_SRC,
            ),
        ] {
            assert!(!name.contains("fused"));
            assert!(!src.contains("#include"));
            assert!(src.contains(&format!("void {name}(")));
            assert!(src.contains("int logits_dtype"));
            assert!(src.contains("uint4"));
            assert!(src.contains("fire_f16_to_f32"));
            assert!(src.contains("fire_bf16_to_f32"));
        }
        assert!(CUDA_SOFTCAP15_CE_FWD_SRC.contains("__shared__ float s_m[8]"));
        assert!(CUDA_SOFTCAP15_CE_FWD_SRC.contains("atomicAdd(valid_count, block_valid)"));
        assert_eq!(
            CUDA_SOFTCAP15_CE_FWD_SRC
                .matches("block_valid += 1ULL;")
                .count(),
            1
        );
        assert!(!CUDA_SOFTCAP15_CE_BWD_LSE_SRC.contains("__shared__"));
        assert!(CUDA_SOFTCAP15_CE_BWD_LSE_SRC.contains("fire_f32_to_f16"));
        assert!(CUDA_SOFTCAP15_CE_BWD_LSE_SRC.contains("fire_f32_to_bf16"));
    }
}
