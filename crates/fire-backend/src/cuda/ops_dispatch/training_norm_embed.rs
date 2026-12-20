//! Fused extended cross-entropy, RMSNorm backward, analytical unary backward, fused residual
//! MLP/ReLU^2 blocks, embedding forward/backward (including deterministic mode), and RoPE.

use fire_types::{DType, FireError, FireResult, Shape};

use super::training_pointwise::{grid_rows_strided, index_is_i64, read_err_flag};
use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    ensure_buf_capacity, grid_1d_strided, CudaBufRef, BLOCK_1D,
};
use crate::cpu::fused::{
    validate_cross_entropy_ext, validate_cross_entropy_ext_backward, validate_embedding,
    validate_embedding_backward, validate_rms_norm_backward,
};
use crate::cpu::write_float_at;
use crate::cuda::kernels::{cuda_dtype_header_str, cuda_unary_op_code};
use crate::cuda::kernels_nanochat::{
    cuda_nanochat_float_dtype_code, CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC,
    CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC, CUDA_NANOCHAT_CE_EXT_FWD_SRC,
    CUDA_NANOCHAT_CE_REDUCE_FINALIZE_SRC, CUDA_NANOCHAT_COUNT_VALID_TARGETS_SRC,
    CUDA_NANOCHAT_EMBEDDING_BWD_DET_SRC, CUDA_NANOCHAT_EMBEDDING_BWD_SORT_SRC,
    CUDA_NANOCHAT_EMBEDDING_BWD_SRC, CUDA_NANOCHAT_EMBEDDING_FWD_SRC,
    CUDA_NANOCHAT_RMS_NORM_BWD_SRC, CUDA_NANOCHAT_TANH_BWD_SRC, CUDA_NANOCHAT_UNARY_BWD_SRC,
};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{CrossEntropyOpts, ReductionMode, TensorView, UnaryOp};

pub(super) const EMBED_DET_MAX_INDICES: usize = 4096;
const EMBED_DET_SORT_THREADS: u32 = 512;

pub(crate) type WeightedResidualBwdCudaOut = (
    Option<CudaBuffer>,
    Option<CudaBuffer>,
    Option<CudaBuffer>,
    Option<CudaBuffer>,
);

/// Fused backward for weighted residual `sx * x + sb * branch` across `F32`/`F16`/`BF16`.
///
/// Computes optional `dx`, `db`, and warp-reduced FP32 `dsx`/`dsb` scalar gradients in one launch.
pub(crate) const CUDA_WEIGHTED_RESIDUAL_BWD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_weighted_residual_bwd(
    const unsigned char* grad, const unsigned char* x, const unsigned char* branch,
    const unsigned char* sx, const unsigned char* sb,
    unsigned char* dx, unsigned char* db, float* dsx, float* dsb,
    unsigned long long go, unsigned long long xo, unsigned long long bo,
    unsigned long long sx_off, unsigned long long sb_off, unsigned long long n,
    int grad_dt, int x_dt, int b_dt, int sx_dt, int sb_dt) {
    float sa = sx ? fire_load_elem(sx, sx_off, sx_dt) : 1.f;
    float s_b = sb ? fire_load_elem(sb, sb_off, sb_dt) : 1.f;
    float acc_sx = 0.f;
    float acc_sb = 0.f;
    unsigned long long stride = (unsigned long long)blockDim.x * gridDim.x;
    for (unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        float g = fire_load_elem(grad, go + i, grad_dt);
        if (dx) fire_store_elem(dx, i, x_dt, __fmul_rn(g, sa));
        if (db) fire_store_elem(db, i, b_dt, __fmul_rn(g, s_b));
        if (dsx) acc_sx += __fmul_rn(g, fire_load_elem(x, xo + i, x_dt));
        if (dsb) acc_sb += __fmul_rn(g, fire_load_elem(branch, bo + i, b_dt));
    }
    if (dsx || dsb) {
        for (int d = 16; d; d >>= 1) {
            if (dsx) acc_sx += __shfl_down_sync(0xffffffffu, acc_sx, d);
            if (dsb) acc_sb += __shfl_down_sync(0xffffffffu, acc_sb, d);
        }
        if ((threadIdx.x & 31) == 0) {
            if (dsx) atomicAdd(dsx, acc_sx);
            if (dsb) atomicAdd(dsb, acc_sb);
        }
    }
}
"#
);

/// Fused forward and backward for `v + (scale * sigmoid(gate)) * ve` across `F32`/`F16`/`BF16`.
///
/// Uses one warp per row with warp-shuffle reduction for `dgate` (zero atomics, zero scratch).
pub(crate) const CUDA_SIGMOID_GATED_ADD_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_sigmoid_gated_add_fwd(
    const unsigned char* v, const unsigned char* ve, const unsigned char* gate,
    unsigned char* out,
    unsigned long long vo, unsigned long long veo, unsigned long long go,
    unsigned long long rows, unsigned long long dim,
    int dt, int g_dt, float scale) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (threadIdx.x >> 5u);
         row < rows; row += step) {
        float gl = (lane == 0u) ? fire_load_elem(gate, go + row, g_dt) : 0.f;
        gl = __shfl_sync(0xffffffffu, gl, 0);
        float sig = 1.f / (1.f + expf(-gl));
        float g = scale * sig;
        unsigned long long base = row * dim;
        for (unsigned long long d = lane; d < dim; d += 32ULL) {
            float val = fire_load_elem(v, vo + base + d, dt)
                      + g * fire_load_elem(ve, veo + base + d, dt);
            fire_store_elem(out, base + d, dt, val);
        }
    }
}

extern "C" __global__ void fire_sigmoid_gated_add_bwd(
    const unsigned char* grad_out, const unsigned char* ve, const unsigned char* gate,
    unsigned char* dve, unsigned char* dgate,
    unsigned long long goo, unsigned long long veo, unsigned long long go,
    unsigned long long rows, unsigned long long dim,
    int dt, int g_dt, float scale) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (threadIdx.x >> 5u);
         row < rows; row += step) {
        float gl = (lane == 0u) ? fire_load_elem(gate, go + row, g_dt) : 0.f;
        gl = __shfl_sync(0xffffffffu, gl, 0);
        float sig = 1.f / (1.f + expf(-gl));
        float g = scale * sig;
        float dg_factor = g * (1.f - sig);
        float acc = 0.f;
        unsigned long long base = row * dim;
        for (unsigned long long d = lane; d < dim; d += 32ULL) {
            float dy = fire_load_elem(grad_out, goo + base + d, dt);
            if (dve) fire_store_elem(dve, base + d, dt, dy * g);
            if (dgate) acc += dy * fire_load_elem(ve, veo + base + d, dt);
        }
        if (dgate) {
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            }
            if (lane == 0u) fire_store_elem(dgate, row, g_dt, acc * dg_factor);
        }
    }
}
"#
);

fn validate_sigmoid_gated_add_shapes(
    main_shape: &Shape,
    gate_shape: &Shape,
    scale: f32,
    op: &str,
) -> FireResult<(usize, usize, usize)> {
    if !scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: scale must be finite, got {scale}"
        )));
    }
    let dims = main_shape.dims();
    if dims.len() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expects rank >= 2, got {main_shape}"
        )));
    }
    let dim = dims[dims.len() - 1];
    if dim == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: last dim must be >= 1, got {main_shape}"
        )));
    }
    if gate_shape.dims() != &dims[..dims.len() - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: gate shape {gate_shape} must match leading dims of {main_shape}"
        )));
    }
    let n = main_shape.checked_numel()?;
    let rows = gate_shape.checked_numel()?;
    Ok((rows, dim, n))
}

impl CudaContext {
    // 4. Fused Extended Cross-Entropy Forward, Backward, & Valid Target Count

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

    // 5. Fused RMSNorm Backward (`run_rms_norm_backward`)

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

    // 6. Analytical Unary Backward (`launch_unary_bwd`, `run_unary_backward`)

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

    fn validate_scalar_cuda_view(
        &self,
        view: TensorView<'_>,
        op: &str,
        label: &str,
    ) -> FireResult<(u64, u64, i32)> {
        let dt = cuda_nanochat_float_dtype_code(view.dtype)?;
        if !view.shape.dims().is_empty() {
            return Err(FireError::ShapeMismatch("expected scalar scale".into()));
        }
        let buf = self.require_cuda_buf_nc(&view, op, label)?;
        let end = checked_range_bytes(view.offset, 1, view.dtype.byte_size(), op, label)?;
        ensure_buf_capacity(buf, end, op, label)?;
        Ok((buf.device_ptr(), checked_u64(view.offset, op, label)?, dt))
    }

    pub(crate) fn run_residual_rms768(
        &self,
        x: TensorView<'_>,
        branch: TensorView<'_>,
        mut eps: f32,
        norm_dtype: DType,
        scales: Option<[TensorView<'_>; 2]>,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "residual_rms768";
        let mut x_dtype = cuda_nanochat_float_dtype_code(x.dtype)?;
        let mut branch_dtype = cuda_nanochat_float_dtype_code(branch.dtype)?;
        let mut norm_dt_code = cuda_nanochat_float_dtype_code(norm_dtype)?;
        let Some(&dim) = x.shape.dims().last() else {
            return Err(FireError::ShapeMismatch(
                "residual_rms_norm expects at least 1D inputs".into(),
            ));
        };
        if x.shape != branch.shape || dim == 0 {
            return Err(FireError::ShapeMismatch(
                "residual_rms_norm expects matching non-empty last dimension".into(),
            ));
        }
        let (mut sx, mut sx_off, mut sx_dtype) = (0u64, 0u64, 0i32);
        let (mut sb, mut sb_off, mut sb_dtype) = (0u64, 0u64, 0i32);
        if let Some([sa_view, sb_view]) = scales {
            (sx, sx_off, sx_dtype) = self.validate_scalar_cuda_view(sa_view, OP, "scale_x")?;
            (sb, sb_off, sb_dtype) = self.validate_scalar_cuda_view(sb_view, OP, "scale_b")?;
        }
        let n = x.shape.checked_numel()?;
        let (a, ao) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let (b, bo) = self.ensure_contiguous_cuda_nc(branch, OP, "branch")?;
        let residual =
            self.pool
                .alloc_uninit(checked_elem_bytes(n, x.dtype.byte_size(), OP, "residual")?)?;
        let normalized = self.pool.alloc_uninit(checked_elem_bytes(
            n,
            norm_dtype.byte_size(),
            OP,
            "normalized",
        )?)?;
        if n == 0 {
            return Ok((residual, normalized));
        }
        let mut ap = a.as_buf().device_ptr();
        let mut bp = b.as_buf().device_ptr();
        let mut rp = residual.device_ptr();
        let mut yp = normalized.device_ptr();
        let mut xo = checked_u64(ao, OP, "x offset")?;
        let mut bo = checked_u64(bo, OP, "branch offset")?;
        let row_count = n / dim;
        let mut rows = checked_u64(row_count, OP, "rows")?;
        let grid = grid_rows_strided(row_count, OP)?;
        if dim == 768 {
            let mut args = [
                arg_ptr(&mut ap),
                arg_ptr(&mut bp),
                arg_ptr(&mut rp),
                arg_ptr(&mut yp),
                arg_ptr(&mut xo),
                arg_ptr(&mut bo),
                arg_ptr(&mut rows),
                arg_ptr(&mut x_dtype),
                arg_ptr(&mut branch_dtype),
                arg_ptr(&mut norm_dt_code),
                arg_ptr(&mut eps),
                arg_ptr(&mut sx),
                arg_ptr(&mut sx_off),
                arg_ptr(&mut sx_dtype),
                arg_ptr(&mut sb),
                arg_ptr(&mut sb_off),
                arg_ptr(&mut sb_dtype),
            ];
            // SAFETY: Input and scale ranges are validated above; each block writes complete rows.
            unsafe {
                self.launch_cached_kernel(
                    "fire_residual_rms768",
                    crate::cuda::kernels_nanochat::CUDA_RESIDUAL_RMS768_SRC,
                    &[],
                    grid,
                    [256, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let mut dim_u64 = checked_u64(dim, OP, "dim")?;
            let mut args = [
                arg_ptr(&mut ap),
                arg_ptr(&mut bp),
                arg_ptr(&mut rp),
                arg_ptr(&mut yp),
                arg_ptr(&mut xo),
                arg_ptr(&mut bo),
                arg_ptr(&mut rows),
                arg_ptr(&mut dim_u64),
                arg_ptr(&mut x_dtype),
                arg_ptr(&mut branch_dtype),
                arg_ptr(&mut norm_dt_code),
                arg_ptr(&mut eps),
                arg_ptr(&mut sx),
                arg_ptr(&mut sx_off),
                arg_ptr(&mut sx_dtype),
                arg_ptr(&mut sb),
                arg_ptr(&mut sb_off),
                arg_ptr(&mut sb_dtype),
            ];
            // SAFETY: Input and scale ranges are validated above; each block reduces and writes complete rows.
            unsafe {
                self.launch_cached_kernel(
                    "fire_residual_rms_norm",
                    crate::cuda::kernels_nanochat::CUDA_RESIDUAL_RMS768_SRC,
                    &[],
                    grid,
                    [256, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }
        Ok((residual, normalized))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_weighted_residual_bwd(
        &self,
        grad: TensorView<'_>,
        x: Option<TensorView<'_>>,
        branch: Option<TensorView<'_>>,
        sx: Option<TensorView<'_>>,
        sb: Option<TensorView<'_>>,
        need_dx: bool,
        need_db: bool,
        need_dsx: bool,
        need_dsb: bool,
        dx_dtype: DType,
        db_dtype: DType,
    ) -> FireResult<WeightedResidualBwdCudaOut> {
        const OP: &str = "weighted_residual_bwd";
        let mut grad_dt = cuda_nanochat_float_dtype_code(grad.dtype)?;
        let mut x_dt = cuda_nanochat_float_dtype_code(dx_dtype)?;
        let mut b_dt = cuda_nanochat_float_dtype_code(db_dtype)?;
        let _ = self.require_cuda_buf_nc(&grad, OP, "grad")?;
        if need_dsx && x.is_none() {
            return Err(FireError::InvalidArgument(
                "weighted_residual_bwd requires x when need_dsx is true".into(),
            ));
        }
        if need_dsb && branch.is_none() {
            return Err(FireError::InvalidArgument(
                "weighted_residual_bwd requires branch when need_dsb is true".into(),
            ));
        }
        if let Some(xv) = x {
            if xv.dtype != dx_dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: x dtype {} != dx_dtype {dx_dtype}",
                    xv.dtype
                )));
            }
            if xv.shape != grad.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: x shape {} != grad shape {}",
                    xv.shape, grad.shape
                )));
            }
            let _ = self.require_cuda_buf_nc(&xv, OP, "x")?;
        }
        if let Some(bv) = branch {
            if bv.dtype != db_dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: branch dtype {} != db_dtype {db_dtype}",
                    bv.dtype
                )));
            }
            if bv.shape != grad.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: branch shape {} != grad shape {}",
                    bv.shape, grad.shape
                )));
            }
            let _ = self.require_cuda_buf_nc(&bv, OP, "branch")?;
        }
        let (mut sx_ptr, mut sx_off, mut sx_dt) = match sx {
            Some(sv) => self.validate_scalar_cuda_view(sv, OP, "sx")?,
            None => (0u64, 0u64, 0i32),
        };
        let (mut sb_ptr, mut sb_off, mut sb_dt) = match sb {
            Some(sv) => self.validate_scalar_cuda_view(sv, OP, "sb")?,
            None => (0u64, 0u64, 0i32),
        };

        let n = grad.shape.checked_numel()?;
        if !(need_dx || need_db || need_dsx || need_dsb) {
            return Ok((None, None, None, None));
        }
        let dx = if need_dx {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(n, dx_dtype.byte_size(), OP, "dx")?)?,
            )
        } else {
            None
        };
        let db = if need_db {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(n, db_dtype.byte_size(), OP, "db")?)?,
            )
        } else {
            None
        };
        let dsx = if need_dsx {
            Some(self.pool.alloc_zeroed(4)?)
        } else {
            None
        };
        let dsb = if need_dsb {
            Some(self.pool.alloc_zeroed(4)?)
        } else {
            None
        };
        if n == 0 {
            return Ok((dx, db, dsx, dsb));
        }

        let (g_ref, g_off) = self.ensure_contiguous_cuda_nc(grad, OP, "grad")?;
        let x_ref = if need_dsx {
            x.map(|v| self.ensure_contiguous_cuda_nc(v, OP, "x"))
                .transpose()?
        } else {
            None
        };
        let b_ref = if need_dsb {
            branch
                .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "branch"))
                .transpose()?
        } else {
            None
        };

        let mut g_ptr = g_ref.device_ptr();
        let (mut x_ptr, x_off_sz) = x_ref
            .as_ref()
            .map_or((0u64, 0usize), |(b, off)| (b.device_ptr(), *off));
        let (mut b_ptr, b_off_sz) = b_ref
            .as_ref()
            .map_or((0u64, 0usize), |(b, off)| (b.device_ptr(), *off));
        let mut dx_ptr = dx.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut db_ptr = db.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dsx_ptr = dsx.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dsb_ptr = dsb.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut go = checked_u64(g_off, OP, "go")?;
        let mut xo = checked_u64(x_off_sz, OP, "xo")?;
        let mut bo = checked_u64(b_off_sz, OP, "bo")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut g_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut sx_ptr),
            arg_ptr(&mut sb_ptr),
            arg_ptr(&mut dx_ptr),
            arg_ptr(&mut db_ptr),
            arg_ptr(&mut dsx_ptr),
            arg_ptr(&mut dsb_ptr),
            arg_ptr(&mut go),
            arg_ptr(&mut xo),
            arg_ptr(&mut bo),
            arg_ptr(&mut sx_off),
            arg_ptr(&mut sb_off),
            arg_ptr(&mut count),
            arg_ptr(&mut grad_dt),
            arg_ptr(&mut x_dt),
            arg_ptr(&mut b_dt),
            arg_ptr(&mut sx_dt),
            arg_ptr(&mut sb_dt),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated capacities and offsets;
        // `dsx`/`dsb` are zeroed 4-byte F32 buffers; `args` matches `fire_weighted_residual_bwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_weighted_residual_bwd",
                CUDA_WEIGHTED_RESIDUAL_BWD_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok((dx, db, dsx, dsb))
    }

    pub(crate) fn run_mlp_residual4(
        &self,
        stream: TensorView<'_>,
        projection: Option<TensorView<'_>>,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "mlp_residual4";
        let mut stream_dtype = cuda_nanochat_float_dtype_code(stream.dtype)?;
        let mut out_dt_code = cuda_nanochat_float_dtype_code(out_dtype)?;
        let mut projection_dtype = match projection {
            Some(p) => cuda_nanochat_float_dtype_code(p.dtype)?,
            None => 0,
        };
        if projection.is_some_and(|p| p.shape != stream.shape) {
            return Err(FireError::ShapeMismatch(
                "MLP projection must match residual".into(),
            ));
        }
        let n = stream.shape.checked_numel()?;
        let (s, so) = self.ensure_contiguous_cuda_nc(stream, OP, "stream")?;
        let p = projection
            .map(|v| self.ensure_contiguous_cuda_nc(v, OP, "projection"))
            .transpose()?;
        let out =
            self.pool
                .alloc_uninit(checked_elem_bytes(n, out_dtype.byte_size(), OP, "out")?)?;
        if n == 0 {
            return Ok(out);
        }
        let mut sp = s.as_buf().device_ptr();
        let (mut pp, po) = p
            .as_ref()
            .map_or((0, 0), |(b, off)| (b.as_buf().device_ptr(), *off));
        let mut dst = out.device_ptr();
        let mut so = checked_u64(so, OP, "stream offset")?;
        let mut po = checked_u64(po, OP, "projection offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut sp),
            arg_ptr(&mut pp),
            arg_ptr(&mut dst),
            arg_ptr(&mut so),
            arg_ptr(&mut po),
            arg_ptr(&mut count),
            arg_ptr(&mut stream_dtype),
            arg_ptr(&mut projection_dtype),
            arg_ptr(&mut out_dt_code),
        ];
        // SAFETY: Checked contiguous views and output capacity; null pp selects gradient output.
        unsafe {
            self.launch_cached_kernel(
                "fire_mlp_residual4",
                crate::cuda::kernels_nanochat::CUDA_MLP_RESIDUAL_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_scaled_relu2(
        &self,
        x: TensorView<'_>,
        grad: Option<TensorView<'_>>,
        mut scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "scaled_relu2";
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        if grad.is_some_and(|g| g.dtype != x.dtype) {
            return Err(FireError::DTypeMismatch(
                "scaled_relu2 gradient dtype must match input".into(),
            ));
        }
        if grad.is_some_and(|g| g.shape != x.shape) {
            return Err(FireError::ShapeMismatch(
                "scaled_relu2 gradient shape".into(),
            ));
        }
        let n = x.shape.checked_numel()?;
        let (input, offset) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let upstream = grad
            .map(|g| self.ensure_contiguous_cuda_nc(g, OP, "grad"))
            .transpose()?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let out = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, x.dtype.byte_size(), OP, "out")?)?;
        let mut xp = input.as_buf().device_ptr();
        let (mut gp, grad_offset) = upstream
            .as_ref()
            .map_or((0, 0), |(buf, off)| (buf.as_buf().device_ptr(), *off));
        let mut yp = out.device_ptr();
        let mut xo = checked_u64(offset, OP, "offset")?;
        let mut go = checked_u64(grad_offset, OP, "grad_offset")?;
        let mut count = checked_u64(n, OP, "n")?;
        let mut args = [
            arg_ptr(&mut xp),
            arg_ptr(&mut gp),
            arg_ptr(&mut yp),
            arg_ptr(&mut xo),
            arg_ptr(&mut go),
            arg_ptr(&mut count),
            arg_ptr(&mut dtype_code),
            arg_ptr(&mut scale),
        ];
        // SAFETY: Contiguous views have checked capacities and offsets; null gp selects forward.
        unsafe {
            self.launch_cached_kernel(
                "fire_scaled_relu2",
                crate::cuda::kernels_nanochat::CUDA_SCALED_RELU2_SRC,
                &[],
                grid_1d_strided(n, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_sigmoid_gated_add_fwd(
        &self,
        v: TensorView<'_>,
        ve: TensorView<'_>,
        gate: TensorView<'_>,
        mut scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "sigmoid_gated_add";
        let (rows, dim, n) = validate_sigmoid_gated_add_shapes(v.shape, gate.shape, scale, OP)?;
        if v.shape != ve.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: v shape {} != ve shape {}",
                v.shape, ve.shape
            )));
        }
        if v.dtype != ve.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: v dtype {} != ve dtype {}",
                v.dtype, ve.dtype
            )));
        }
        let mut dt = cuda_nanochat_float_dtype_code(v.dtype)?;
        let mut g_dt = cuda_nanochat_float_dtype_code(gate.dtype)?;
        let _ = self.require_cuda_buf_nc(&v, OP, "v")?;
        let _ = self.require_cuda_buf_nc(&ve, OP, "ve")?;
        let _ = self.require_cuda_buf_nc(&gate, OP, "gate")?;
        let out = self
            .pool
            .alloc_uninit(checked_elem_bytes(n, v.dtype.byte_size(), OP, "out")?)?;
        if n == 0 {
            return Ok(out);
        }
        let (v_ref, vo_sz) = self.ensure_contiguous_cuda_nc(v, OP, "v")?;
        let (ve_ref, veo_sz) = self.ensure_contiguous_cuda_nc(ve, OP, "ve")?;
        let (g_ref, go_sz) = self.ensure_contiguous_cuda_nc(gate, OP, "gate")?;
        let mut v_ptr = v_ref.device_ptr();
        let mut ve_ptr = ve_ref.device_ptr();
        let mut g_ptr = g_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut vo = checked_u64(vo_sz, OP, "vo")?;
        let mut veo = checked_u64(veo_sz, OP, "veo")?;
        let mut go = checked_u64(go_sz, OP, "go")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut args = [
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut ve_ptr),
            arg_ptr(&mut g_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut vo),
            arg_ptr(&mut veo),
            arg_ptr(&mut go),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut dt),
            arg_ptr(&mut g_dt),
            arg_ptr(&mut scale),
        ];
        // SAFETY: All input and output buffers belong to `self.pool` with validated contiguous
        // ranges; `args` matches `fire_sigmoid_gated_add_fwd` (12 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_sigmoid_gated_add_fwd",
                CUDA_SIGMOID_GATED_ADD_SRC,
                &[],
                grid_rows_strided(rows.div_ceil(8), OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    pub(crate) fn run_sigmoid_gated_add_bwd(
        &self,
        grad_out: TensorView<'_>,
        ve: Option<TensorView<'_>>,
        gate: TensorView<'_>,
        need_dve: bool,
        need_dgate: bool,
        mut scale: f32,
    ) -> FireResult<(Option<CudaBuffer>, Option<CudaBuffer>)> {
        const OP: &str = "sigmoid_gated_add_bwd";
        let (rows, dim, n) =
            validate_sigmoid_gated_add_shapes(grad_out.shape, gate.shape, scale, OP)?;
        let mut dt = cuda_nanochat_float_dtype_code(grad_out.dtype)?;
        let mut g_dt = cuda_nanochat_float_dtype_code(gate.dtype)?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&gate, OP, "gate")?;
        if need_dgate && ve.is_none() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires ve when need_dgate is true"
            )));
        }
        if let Some(vev) = ve {
            if vev.shape != grad_out.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: ve shape {} != grad_out shape {}",
                    vev.shape, grad_out.shape
                )));
            }
            if vev.dtype != grad_out.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: ve dtype {} != grad_out dtype {}",
                    vev.dtype, grad_out.dtype
                )));
            }
            let _ = self.require_cuda_buf_nc(&vev, OP, "ve")?;
        }
        if !need_dve && !need_dgate {
            return Ok((None, None));
        }
        let dve = need_dve
            .then(|| {
                self.pool.alloc_uninit(checked_elem_bytes(
                    n,
                    grad_out.dtype.byte_size(),
                    OP,
                    "dve",
                )?)
            })
            .transpose()?;
        let dgate = need_dgate
            .then(|| {
                self.pool.alloc_uninit(checked_elem_bytes(
                    rows,
                    gate.dtype.byte_size(),
                    OP,
                    "dgate",
                )?)
            })
            .transpose()?;
        if n == 0 {
            return Ok((dve, dgate));
        }
        let (go_ref, goo_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let ve_ref = if need_dgate {
            ve.map(|v| self.ensure_contiguous_cuda_nc(v, OP, "ve"))
                .transpose()?
        } else {
            None
        };
        let (g_ref, go_sz) = self.ensure_contiguous_cuda_nc(gate, OP, "gate")?;
        let mut go_ptr = go_ref.device_ptr();
        let (mut ve_ptr, veo_sz) = ve_ref
            .as_ref()
            .map_or((0u64, 0usize), |(b, off)| (b.device_ptr(), *off));
        let mut g_ptr = g_ref.device_ptr();
        let mut dve_ptr = dve.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut dg_ptr = dgate.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut goo = checked_u64(goo_sz, OP, "goo")?;
        let mut veo = checked_u64(veo_sz, OP, "veo")?;
        let mut go = checked_u64(go_sz, OP, "go")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut ve_ptr),
            arg_ptr(&mut g_ptr),
            arg_ptr(&mut dve_ptr),
            arg_ptr(&mut dg_ptr),
            arg_ptr(&mut goo),
            arg_ptr(&mut veo),
            arg_ptr(&mut go),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut dt),
            arg_ptr(&mut g_dt),
            arg_ptr(&mut scale),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated contiguous ranges;
        // `ve` is non-null whenever `dgate` is non-null; `args` matches `fire_sigmoid_gated_add_bwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_sigmoid_gated_add_bwd",
                CUDA_SIGMOID_GATED_ADD_SRC,
                &[],
                grid_rows_strided(rows.div_ceil(8), OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok((dve, dgate))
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

    // 7. Native Embedding Forward & Backward (`run_embedding`, `run_embedding_backward`)

    /// Runs async embedding lookup natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64` indices),
    /// returning `(out_shape, out)`. Out-of-bounds indices write zero without host readback sync.
    pub fn run_embedding(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_embedding";
        let (vocab, dim, out_shape) = validate_embedding(&weight, &indices)?;
        let _ = cuda_nanochat_float_dtype_code(weight.dtype)?;
        let mut idx_is_i64 = index_is_i64(indices.dtype, OP, "indices")?;
        let _ = self.require_cuda_buf_nc(&weight, OP, "weight")?;
        let _ = self.require_cuda_buf_nc(&indices, OP, "indices")?;

        let elem_bytes = weight.dtype.byte_size();
        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, elem_bytes, OP, "out")?;
        let n_indices = indices.shape.checked_numel()?;
        if n_indices == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?));
        }

        let (w_ref, w_off_sz) = self.ensure_contiguous_cuda_nc(weight, OP, "weight")?;
        let (i_ref, i_off_sz) = self.ensure_contiguous_cuda_nc(indices, OP, "indices")?;
        let out = self.pool.alloc_uninit(out_bytes)?;

        let work_items = if dim == 0 { n_indices } else { out_numel };
        let grid = grid_1d_strided(work_items, OP)?;
        let mut w_ptr = w_ref.device_ptr();
        let mut i_ptr = i_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = 0u64;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut n_idx_u64 = checked_u64(n_indices, OP, "num_indices")?;
        let mut vocab_u64 = checked_u64(vocab, OP, "vocab_size")?;
        let mut dim_u64 = checked_u64(dim, OP, "embed_dim")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;

        let mut args = [
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut i_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut w_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut n_idx_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut idx_is_i64),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_embedding_fwd` in `CUDA_NANOCHAT_EMBEDDING_FWD_SRC` (`err_ptr == 0` disables
        // synchronous host readback, matching PyTorch CUDA async embedding semantics).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_embedding_fwd",
                CUDA_NANOCHAT_EMBEDDING_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        Ok((out_shape, out))
    }

    /// Runs async atomic embedding backward natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64`
    /// indices), accumulating into `F32` via hardware `atomicAdd` (avoiding `BF16`/`F16` gradient
    /// swamping on frequent tokens) and casting on-device when `dtype != F32`. Out-of-bounds
    /// indices are skipped without host readback sync.
    pub fn run_embedding_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
    ) -> FireResult<CudaBuffer> {
        let deterministic = std::env::var_os("FIRE_CUDA_DETERMINISTIC_EMBED_BWD").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        self.run_embedding_backward_with_mode(
            grad_out,
            indices,
            vocab_size,
            embed_dim,
            deterministic,
        )
    }

    pub(crate) fn run_embedding_backward_with_mode(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
        deterministic: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_embedding_backward";
        let total_weight_elems =
            validate_embedding_backward(&grad_out, &indices, vocab_size, embed_dim)?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(grad_out.dtype)?;
        let mut idx_is_i64 = index_is_i64(indices.dtype, OP, "indices")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&indices, OP, "indices")?;

        let n_indices = indices.shape.checked_numel()?;
        if n_indices == 0 {
            let out_bytes =
                checked_elem_bytes(total_weight_elems, grad_out.dtype.byte_size(), OP, "grad_w")?;
            return self.pool.alloc_zeroed(out_bytes);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (i_ref, i_off_sz) = self.ensure_contiguous_cuda_nc(indices, OP, "indices")?;

        let grad_w_f32 =
            self.pool
                .alloc_zeroed(checked_elem_bytes(total_weight_elems, 4, OP, "grad_w_f32")?)?;

        let work_items = if embed_dim == 0 {
            n_indices
        } else {
            n_indices.checked_mul(embed_dim).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: num_indices * embed_dim overflow"))
            })?
        };
        let grid = grid_1d_strided(work_items, OP)?;

        let mut go_ptr = go_ref.device_ptr();
        let mut i_ptr = i_ref.device_ptr();
        let mut gw_ptr = grad_w_f32.device_ptr();
        let mut err_ptr = 0u64;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut idx_off = checked_u64(i_off_sz, OP, "idx_off")?;
        let mut n_idx_u64 = checked_u64(n_indices, OP, "num_indices")?;
        let mut vocab_u64 = checked_u64(vocab_size, OP, "vocab_size")?;
        let mut dim_u64 = checked_u64(embed_dim, OP, "embed_dim")?;

        let use_deterministic = deterministic
            && embed_dim > 0
            && n_indices <= EMBED_DET_MAX_INDICES
            && vocab_size < (u32::MAX as usize);

        if use_deterministic {
            let p2 = n_indices.next_power_of_two();
            let mut p2_u32 = checked_u32(p2, OP, "p2")?;
            let sorted_kv =
                self.pool
                    .alloc_uninit(checked_elem_bytes(n_indices, 8, OP, "sorted_kv")?)?;
            let mut kv_ptr = sorted_kv.device_ptr();
            let mut sort_args = [
                arg_ptr(&mut i_ptr),
                arg_ptr(&mut idx_off),
                arg_ptr(&mut n_idx_u64),
                arg_ptr(&mut p2_u32),
                arg_ptr(&mut vocab_u64),
                arg_ptr(&mut idx_is_i64),
                arg_ptr(&mut kv_ptr),
            ];
            // SAFETY: `indices` and `sorted_kv` belong to `self.pool` with validated capacities,
            // `n_indices <= 4096` and `p2 <= 4096`, and `sort_args` matches `fire_cuda_embedding_bwd_sort`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_embedding_bwd_sort",
                    CUDA_NANOCHAT_EMBEDDING_BWD_SORT_SRC,
                    &[],
                    [1, 1, 1],
                    [EMBED_DET_SORT_THREADS, 1, 1],
                    0,
                    &mut sort_args,
                )?;
            }

            let mut det_args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut kv_ptr),
                arg_ptr(&mut gw_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut n_idx_u64),
                arg_ptr(&mut dim_u64),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: `grad_out`, `sorted_kv`, and zeroed `grad_w_f32` belong to `self.pool` with
            // validated capacities; `det_args` matches `fire_cuda_embedding_bwd_det`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_embedding_bwd_det",
                    CUDA_NANOCHAT_EMBEDDING_BWD_DET_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut det_args,
                )?;
            }
        } else {
            let mut args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut i_ptr),
                arg_ptr(&mut gw_ptr),
                arg_ptr(&mut err_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut idx_off),
                arg_ptr(&mut n_idx_u64),
                arg_ptr(&mut vocab_u64),
                arg_ptr(&mut dim_u64),
                arg_ptr(&mut idx_is_i64),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
            // `fire_cuda_embedding_bwd` in `CUDA_NANOCHAT_EMBEDDING_BWD_SRC` (`err_ptr == 0` disables
            // synchronous host readback).
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_embedding_bwd",
                    CUDA_NANOCHAT_EMBEDDING_BWD_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        self.cast_f32_buf_on_device_nc(grad_w_f32, total_weight_elems, grad_out.dtype)
    }

    // 8. Half-Split RoPE Forward & Backward (`run_apply_rope`, `run_apply_rope_backward`)

    fn run_apply_rope_impl(
        &self,
        input: TensorView<'_>,
        theta: f32,
        offset: usize,
        backward: bool,
    ) -> FireResult<CudaBuffer> {
        let op = if backward {
            "CudaContext::run_apply_rope_backward"
        } else {
            "CudaContext::run_apply_rope"
        };
        let mut dtype_code = cuda_nanochat_float_dtype_code(input.dtype)?;
        if input.shape.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects 4D input [B, H, T, D], got {}",
                input.shape
            )));
        }
        let dims = input.shape.dims();
        let (batch, heads, seq_len, head_dim) = (dims[0], dims[1], dims[2], dims[3]);
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: requires positive even head_dim D, got shape {}",
                input.shape
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires finite theta > 0, got {theta}"
            )));
        }
        let _ = offset.checked_add(seq_len).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: position overflow: offset={offset}, seq_len={seq_len}"
            ))
        })?;

        let _ = self.require_cuda_buf_nc(&input, op, "input")?;
        let numel = input.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, input.dtype.byte_size(), op, "out")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let (in_ref, in_off_sz) = self.ensure_contiguous_cuda_nc(input, op, "input")?;
        let bh_total = batch
            .checked_mul(heads)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: B * H overflow")))?;
        let total_pairs = numel / 2;
        let grid = grid_1d_strided(total_pairs, op)?;

        let mut in_ptr = in_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut in_off = checked_u64(in_off_sz, op, "in_off")?;
        let mut bh_u64 = checked_u64(bh_total, op, "bh_total")?;
        let mut seq_u64 = checked_u64(seq_len, op, "seq_len")?;
        let mut dim_u64 = checked_u64(head_dim, op, "head_dim")?;
        let mut pos_off = checked_u64(offset, op, "pos_offset")?;
        let mut theta_f32 = theta;

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut bh_u64),
            arg_ptr(&mut seq_u64),
            arg_ptr(&mut dim_u64),
            arg_ptr(&mut pos_off),
            arg_ptr(&mut theta_f32),
            arg_ptr(&mut dtype_code),
        ];
        let (kname, ksrc) = if backward {
            ("fire_cuda_apply_rope_bwd", CUDA_NANOCHAT_APPLY_ROPE_BWD_SRC)
        } else {
            ("fire_cuda_apply_rope_fwd", CUDA_NANOCHAT_APPLY_ROPE_FWD_SRC)
        };
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_apply_rope_fwd` / `fire_cuda_apply_rope_bwd`.
        unsafe {
            self.launch_cached_kernel(kname, ksrc, &[], grid, [BLOCK_1D, 1, 1], 0, &mut args)?;
        }
        Ok(out)
    }

    /// Runs half-split Rotary Positional Embedding (RoPE) forward natively on CUDA for 4D
    /// `[B, H, T, D]` tensors (`F32`/`F16`/`BF16`).
    pub fn run_apply_rope(
        &self,
        x: TensorView<'_>,
        theta: f32,
        offset: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_apply_rope_impl(x, theta, offset, false)
    }

    /// Runs half-split Rotary Positional Embedding (RoPE) backward natively on CUDA for 4D
    /// `[B, H, T, D]` tensors (`F32`/`F16`/`BF16`).
    pub fn run_apply_rope_backward(
        &self,
        grad_out: TensorView<'_>,
        theta: f32,
        offset: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_apply_rope_impl(grad_out, theta, offset, true)
    }
}

#[cfg(test)]
mod residual_rms_tests {
    use fire_types::{DType, FireError, FireResult, Shape, Strides};

    use super::{CUDA_SIGMOID_GATED_ADD_SRC, CUDA_WEIGHTED_RESIDUAL_BWD_SRC};
    use crate::cuda::kernels_nanochat::{
        CUDA_MLP_RESIDUAL_SRC, CUDA_RESIDUAL_RMS768_SRC, CUDA_SCALED_RELU2_SRC,
    };
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
    use crate::{StorageBuffer, TensorView};

    #[test]
    fn residual_rms_cuda_source_defines_both_standalone_kernels() {
        for (src, name, expected_params) in [
            (CUDA_RESIDUAL_RMS768_SRC, "fire_residual_rms768", 17usize),
            (CUDA_RESIDUAL_RMS768_SRC, "fire_residual_rms_norm", 18usize),
            (
                CUDA_WEIGHTED_RESIDUAL_BWD_SRC,
                "fire_weighted_residual_bwd",
                20usize,
            ),
            (
                CUDA_SIGMOID_GATED_ADD_SRC,
                "fire_sigmoid_gated_add_fwd",
                12usize,
            ),
            (
                CUDA_SIGMOID_GATED_ADD_SRC,
                "fire_sigmoid_gated_add_bwd",
                13usize,
            ),
            (CUDA_MLP_RESIDUAL_SRC, "fire_mlp_residual4", 9usize),
            (CUDA_SCALED_RELU2_SRC, "fire_scaled_relu2", 8usize),
        ] {
            assert!(
                !src.contains("#include"),
                "source for '{name}' must compile standalone without #include directives"
            );
            assert!(
                !name.contains("fused"),
                "kernel '{name}' must not contain 'fused' so fast_modules caching applies"
            );
            let sig = format!(r#"extern "C" __global__ void {name}("#);
            let pos = src
                .find(&sig)
                .unwrap_or_else(|| panic!("missing kernel signature '{sig}'"));
            let after = &src[pos + sig.len()..];
            let close = after
                .find(')')
                .unwrap_or_else(|| panic!("missing closing ')' for '{name}'"));
            let param_count = after[..close].split(',').count();
            assert_eq!(param_count, expected_params, "param count for '{name}'");
        }
    }

    #[test]
    fn run_residual_rms_dispatches_general_and_d12_widths_on_mock_cuda() -> FireResult<()> {
        let ctx = new_mock_cuda_context(931)?;
        let scalar_shape = Shape::new(&[]);
        let scalar_strides = Strides::contiguous(&scalar_shape);
        let scale_bank: Vec<u8> = [0.25f32, 0.5, 0.75, 1.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let scale_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&scale_bank)?);
        let vsx = TensorView {
            buf: &scale_buf,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 1,
            dtype: DType::F32,
        };
        let vsb = TensorView {
            buf: &scale_buf,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 3,
            dtype: DType::F32,
        };

        for dim in [64usize, 384, 768, 1024] {
            let rows = 2usize;
            let n = rows * dim;
            let shape = Shape::new(&[rows, dim]);
            let strides = Strides::contiguous(&shape);
            let x_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 4)?);
            let b_f16_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 2)?);
            let b_f32_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 4)?);
            let x_bf16_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 2)?);
            let b_bf16_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(n * 2)?);
            let vx = TensorView {
                buf: &x_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::F32,
            };
            let vb_f16 = TensorView {
                buf: &b_f16_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::F16,
            };
            let vb_f32 = TensorView {
                buf: &b_f32_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::F32,
            };
            let vx_bf16 = TensorView {
                buf: &x_bf16_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::BF16,
            };
            let vb_bf16 = TensorView {
                buf: &b_bf16_buf,
                shape: &shape,
                strides: &strides,
                offset: 0,
                dtype: DType::BF16,
            };

            let before_unweighted = mock_cuda_launch_count();
            let (res, norm) = ctx.run_residual_rms768(vx, vb_f16, 1e-6, DType::F16, None)?;
            assert_eq!(res.len(), n * 4);
            assert_eq!(norm.len(), n * 2);
            assert!(mock_cuda_launch_count() > before_unweighted);

            let before_weighted = mock_cuda_launch_count();
            let (res_w, norm_w) =
                ctx.run_residual_rms768(vx, vb_f32, 1e-6, DType::F16, Some([vsx, vsb]))?;
            assert_eq!(res_w.len(), n * 4);
            assert_eq!(norm_w.len(), n * 2);
            assert!(mock_cuda_launch_count() > before_weighted);

            let before_bf16 = mock_cuda_launch_count();
            let (res_bf, norm_bf) =
                ctx.run_residual_rms768(vx_bf16, vb_bf16, 1e-6, DType::BF16, Some([vsx, vsb]))?;
            assert_eq!(res_bf.len(), n * 2);
            assert_eq!(norm_bf.len(), n * 2);
            assert!(mock_cuda_launch_count() > before_bf16);
        }

        // Reject 0D scalars.
        assert!(matches!(
            ctx.run_residual_rms768(vsx, vsb, 1e-6, DType::F16, None),
            Err(FireError::ShapeMismatch(_))
        ));

        // Reject dim == 0.
        let zero_shape = Shape::new(&[2, 0]);
        let zero_strides = Strides::contiguous(&zero_shape);
        let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0)?);
        let vz = TensorView {
            buf: &empty_buf,
            shape: &zero_shape,
            strides: &zero_strides,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(matches!(
            ctx.run_residual_rms768(vz, vz, 1e-6, DType::F16, None),
            Err(FireError::ShapeMismatch(_))
        ));

        // Reject shape mismatch.
        let sh64 = Shape::new(&[2, 64]);
        let st64 = Strides::contiguous(&sh64);
        let sh128 = Shape::new(&[2, 128]);
        let st128 = Strides::contiguous(&sh128);
        let buf64 = StorageBuffer::Cuda(ctx.alloc_zeroed(2 * 64 * 4)?);
        let buf128 = StorageBuffer::Cuda(ctx.alloc_zeroed(2 * 128 * 2)?);
        let vx64 = TensorView {
            buf: &buf64,
            shape: &sh64,
            strides: &st64,
            offset: 0,
            dtype: DType::F32,
        };
        let vb128 = TensorView {
            buf: &buf128,
            shape: &sh128,
            strides: &st128,
            offset: 0,
            dtype: DType::F16,
        };
        assert!(matches!(
            ctx.run_residual_rms768(vx64, vb128, 1e-6, DType::F16, None),
            Err(FireError::ShapeMismatch(_))
        ));

        Ok(())
    }
}
