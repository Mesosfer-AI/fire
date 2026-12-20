//! FP16/BF16 NanoChat logits to FP32 loss input. Recompute tanh from the saved
//! 16-bit input in backward to avoid keeping a full FP32 activation alive.
use super::*;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC;
use crate::{CrossEntropyOpts, ReductionMode};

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

#[cfg(test)]
mod tests {
    use super::{SOFTCAP, SOFTCAP15_CE_BWD};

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
}
