//! Native FP32 CUDA Muon optimizer kernels and batched Newton-Schulz dispatcher with optional
//! BF16/FP16 Tensor Core acceleration (`tc_level` 0/1/2) and compact workspace aliasing.

use fire_types::{FireError, FireResult};

use super::muon_fast::{checked_i32, checked_ptr_add, use_bf16_tc, MuonLoopSession, MUON_OP};
use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, ensure_buf_capacity, BLOCK_1D,
};
use crate::cuda::driver::{CUBLAS_OP_N, CUBLAS_OP_T};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;

/// Maximum number of matrices dispatched in a single batched Muon CUDA step.
pub(crate) const MUON_MAX_BATCH: usize = 64;

/// Maximum number of Newton-Schulz iteration steps supported per Muon CUDA step.
pub(crate) const MUON_MAX_STEPS: usize = 16;

/// By-value batch of gradient device pointers passed to `fire_cuda_muon_nesterov`.
///
/// Exact C ABI layout: `512` bytes, `8`-byte aligned.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MuonGradBatch {
    pub data: [u64; MUON_MAX_BATCH],
}

impl Default for MuonGradBatch {
    fn default() -> Self {
        Self {
            data: [0; MUON_MAX_BATCH],
        }
    }
}

/// Computes the exact minimum number of FP32 elements required in `work` for a batched Muon step.
pub(crate) fn required_muon_work_f32_elems(
    batch: usize,
    rows: usize,
    cols: usize,
    chunk: usize,
    compact: bool,
    tc_level: u8,
) -> FireResult<usize> {
    if tc_level > 2 {
        return Err(FireError::InvalidArgument(format!(
            "{MUON_OP}: tc_level must be in 0..=2, got {tc_level}"
        )));
    }
    let d = rows.min(cols);
    let l = rows.max(cols);
    let mat_elems = d.checked_mul(l).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: rows*cols overflow ({rows} * {cols})"))
    })?;
    let size = batch.checked_mul(mat_elems).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{MUON_OP}: batch*rows*cols overflow ({batch} * {mat_elems})"
        ))
    })?;
    let dd = d.checked_mul(d).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: d*d overflow ({d} * {d})"))
    })?;
    let small = batch.checked_mul(dd).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: batch*d*d overflow ({batch} * {dd})"))
    })?;
    let ext_mult: usize = if compact {
        1
    } else if chunk > 1 {
        4
    } else {
        2
    };
    let two_size = size.checked_mul(2).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: 2*size overflow ({size})"))
    })?;
    let ext_elems = ext_mult.checked_mul(small).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{MUON_OP}: external scratch overflow ({ext_mult} * {small})"
        ))
    })?;
    let sums_elems = batch.checked_mul(l).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: sums size overflow ({batch} * {l})"))
    })?;
    let norms_offset = two_size
        .checked_add(ext_elems)
        .and_then(|v| v.checked_add(sums_elems))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: workspace norms_offset overflow"))
        })?;

    if tc_level == 0 {
        return norms_offset.checked_add(batch).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: workspace element count overflow"))
        });
    }

    let norms_padded = batch.checked_next_multiple_of(8).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: norms_padded overflow ({batch})"))
    })?;
    let extra_small_mult: usize = if tc_level == 2 && chunk > 1 { 2 } else { 1 };
    let fp16_elems = extra_small_mult
        .checked_mul(small)
        .and_then(|v| size.checked_add(v))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: workspace FP16 element count overflow"))
        })?;
    let fp16_f32_slots = fp16_elems.div_ceil(2);
    norms_offset
        .checked_add(norms_padded)
        .and_then(|v| v.checked_add(fp16_f32_slots))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: workspace element count overflow"))
        })
}

/// Standalone NVRTC CUDA C++ source for `fire_cuda_muon_nesterov` with zero `#include`
/// directives, lazily compiled via `CudaContext::launch_cached_kernel`.
pub const CUDA_MUON_OPT_SRC: &str = r#"
__device__ __forceinline__ float muon_sum_block(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    __shared__ float partial[8];
    int t = (int)threadIdx.x;
    for (int i = 16; i; i /= 2) {
        x += __shfl_down_sync(0xffffffffu, x, i);
    }
    if ((t & 31) == 0) {
        partial[t >> 5] = x;
    }
    __syncthreads();
    x = (t < 8) ? partial[t] : 0.0f;
    for (int i = 4; i; i /= 2) {
        x += __shfl_down_sync(0xffffffffu, x, i);
    }
    return x;
#else
    __shared__ float partial[256];
    int t = (int)threadIdx.x;
    partial[t] = x;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (t < stride) {
            partial[t] += partial[t + stride];
        }
        __syncthreads();
    }
    return partial[0];
#endif
}

struct MuonGradBatch {
    unsigned long long data[64];
};

extern "C" __global__ void fire_cuda_muon_nesterov(
    MuonGradBatch grads,
    float* mom,
    float* x,
    float* sums,
    int rows,
    int cols,
    float mu,
    float grad_scale
) {
    int row = (int)blockIdx.x;
    const float* src = (const float*)grads.data[row / rows]
        + (long long)(row % rows) * (long long)cols;
    float s = 0.0f;
    for (int j = (int)threadIdx.x; j < cols; j += 256) {
        long long i = (long long)row * (long long)cols + (long long)j;
        float raw = src[j];
        float g = (grad_scale == 1.0f) ? raw : __fmul_rn(raw, grad_scale);
        float m = mom[i] + (1.0f - mu) * (g - mom[i]);
        mom[i] = m;
        float xi = m - (1.0f - mu) * (m - g);
        x[i] = xi;
        s += __fmul_rn(xi, xi);
    }
    s = muon_sum_block(s);
    if (threadIdx.x == 0) {
        sums[row] = s;
    }
}
"#;

/// Parameters for [`CudaContext::launch_muon_f32_step`].
pub struct CudaMuonStepParams<'a> {
    pub weights: &'a mut CudaBuffer,
    pub mom: &'a mut CudaBuffer,
    pub var: &'a mut CudaBuffer,
    pub work: &'a mut CudaBuffer,
    pub grads: &'a [(&'a CudaBuffer, usize)],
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

impl CudaContext {
    /// Executes one batched in-place FP32 CUDA Muon optimizer step across `p.grads.len()`
    /// matrices of shape `[rows, cols]`, returning the total kernel + cuBLAS launch count.
    pub(crate) fn launch_muon_f32_step(&self, p: &mut CudaMuonStepParams<'_>) -> FireResult<usize> {
        if self.cublas.is_none() {
            return Err(FireError::BackendUnavailable(format!(
                "{MUON_OP}: cuBLAS is not available on cuda:{}",
                self.ordinal
            )));
        }

        let batch = p.grads.len();
        if !(1..=MUON_MAX_BATCH).contains(&batch) {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: batch must be in 1..={MUON_MAX_BATCH}, got {batch}"
            )));
        }
        if p.rows < 32 || !p.rows.is_multiple_of(32) || p.cols < 32 || !p.cols.is_multiple_of(32) {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: rows ({}) and cols ({}) must be >= 32 and multiples of 32",
                p.rows, p.cols
            )));
        }
        if !p.mu.is_finite() || !(0.0..1.0).contains(&p.mu) {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: mu must be finite in [0.0, 1.0), got {}",
                p.mu
            )));
        }
        if !p.beta.is_finite() || !(0.0..1.0).contains(&p.beta) {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: beta must be finite in [0.0, 1.0), got {}",
                p.beta
            )));
        }
        if !p.lr.is_finite() || p.lr < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: lr must be finite and >= 0.0, got {}",
                p.lr
            )));
        }
        if !p.wd.is_finite() || p.wd < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: wd must be finite and >= 0.0, got {}",
                p.wd
            )));
        }
        if !p.grad_scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: grad_scale must be finite, got {}",
                p.grad_scale
            )));
        }
        let max_steps = p.coeffs.len().min(MUON_MAX_STEPS);
        if p.steps == 0 || p.steps > max_steps {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: steps must be in 1..={max_steps}, got {}",
                p.steps
            )));
        }
        if p.chunk == 0 || p.chunk > p.steps {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: chunk must be in 1..={}, got {}",
                p.steps, p.chunk
            )));
        }
        for (idx, triple) in p.coeffs[..p.steps].iter().enumerate() {
            if triple.iter().any(|v| !v.is_finite()) {
                return Err(FireError::InvalidArgument(format!(
                    "{MUON_OP}: coeffs[{idx}] contains non-finite value"
                )));
            }
        }
        if p.tc_level > 2 {
            return Err(FireError::InvalidArgument(format!(
                "{MUON_OP}: tc_level must be in 0..=2, got {}",
                p.tc_level
            )));
        }

        let d = p.rows.min(p.cols);
        let l = p.rows.max(p.cols);
        let wide = p.rows < p.cols;
        if p.compact && p.chunk > 1 {
            let min_l = d.checked_mul(3).ok_or_else(|| {
                FireError::InvalidArgument(format!("{MUON_OP}: compact 3*d overflow ({d})"))
            })?;
            if l < min_l {
                return Err(FireError::InvalidArgument(format!(
                    "{MUON_OP}: compact mode with chunk={} requires max(rows, cols) >= 3 * min(rows, cols) (got l={l}, d={d})",
                    p.chunk
                )));
            }
        }

        let mat_elems = p.rows.checked_mul(p.cols).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{MUON_OP}: rows*cols overflow ({} * {})",
                p.rows, p.cols
            ))
        })?;
        let size = batch.checked_mul(mat_elems).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: size overflow ({batch} * {mat_elems})"))
        })?;
        let dd = d.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: d*d overflow ({d} * {d})"))
        })?;
        let small = batch.checked_mul(dd).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: small overflow ({batch} * {dd})"))
        })?;
        let batch_rows = batch.checked_mul(p.rows).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{MUON_OP}: batch*rows overflow ({batch} * {})",
                p.rows
            ))
        })?;
        let batch_l = batch.checked_mul(l).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: batch*l overflow ({batch} * {l})"))
        })?;
        let end_idx = p.start_idx.checked_add(batch).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{MUON_OP}: start_idx + batch overflow ({} + {batch})",
                p.start_idx
            ))
        })?;

        let rows_i32 = checked_i32(p.rows, "rows")?;
        let cols_i32 = checked_i32(p.cols, "cols")?;
        let d_i32 = checked_i32(d, "d")?;
        let l_i32 = checked_i32(l, "l")?;
        let _size_i32 = checked_i32(size, "size")?;
        let _small_i32 = checked_i32(small, "small")?;
        let batch_i32 = checked_i32(batch, "batch")?;
        let batch_rows_u32 = checked_u32(batch_rows, MUON_OP, "batch*rows")?;
        let cols_tiles_u32 = checked_u32(p.cols / 32, MUON_OP, "cols_tiles")?;
        let batch_u32 = checked_u32(batch, MUON_OP, "batch")?;
        let size_vec4_blocks = checked_u32(size / 1024, MUON_OP, "size_vec4_blocks")?;
        let small_blocks = checked_u32(small / (BLOCK_1D as usize), MUON_OP, "small_blocks")?;

        self.ensure_pool_nc(p.weights, MUON_OP, "weights")?;
        self.ensure_pool_nc(p.mom, MUON_OP, "mom")?;
        self.ensure_pool_nc(p.var, MUON_OP, "var")?;
        self.ensure_pool_nc(p.work, MUON_OP, "work")?;

        let stacked_mat_elems = end_idx.checked_mul(mat_elems).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{MUON_OP}: (start_idx + batch) * rows * cols overflow"
            ))
        })?;
        let stacked_mat_bytes = checked_elem_bytes(stacked_mat_elems, 4, MUON_OP, "weights/mom")?;
        ensure_buf_capacity(p.weights, stacked_mat_bytes, MUON_OP, "weights")?;
        ensure_buf_capacity(p.mom, stacked_mat_bytes, MUON_OP, "mom")?;

        let stacked_var_elems = end_idx.checked_mul(l).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: (start_idx + batch) * l overflow"))
        })?;
        let stacked_var_bytes = checked_elem_bytes(stacked_var_elems, 4, MUON_OP, "var")?;
        ensure_buf_capacity(p.var, stacked_var_bytes, MUON_OP, "var")?;

        let work_req_elems =
            required_muon_work_f32_elems(batch, p.rows, p.cols, p.chunk, p.compact, p.tc_level)?;
        let work_req_bytes = checked_elem_bytes(work_req_elems, 4, MUON_OP, "work")?;
        ensure_buf_capacity(p.work, work_req_bytes, MUON_OP, "work")?;

        let mut grad_batch = MuonGradBatch::default();
        for (idx, &(grad_buf, grad_off)) in p.grads.iter().enumerate() {
            self.ensure_pool_nc(grad_buf, MUON_OP, "grad")?;
            let grad_req_bytes = checked_range_bytes(grad_off, mat_elems, 4, MUON_OP, "grad")?;
            ensure_buf_capacity(grad_buf, grad_req_bytes, MUON_OP, "grad")?;
            let grad_off_bytes = checked_elem_bytes(grad_off, 4, MUON_OP, "grad_offset")?;
            grad_batch.data[idx] = checked_ptr_add(grad_buf.device_ptr(), grad_off_bytes, "grad")?;
        }

        let start_mat_elems = p.start_idx.checked_mul(mat_elems).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: start_idx * rows * cols overflow"))
        })?;
        let start_mat_bytes = checked_elem_bytes(start_mat_elems, 4, MUON_OP, "weights_offset")?;
        let weights_ptr = checked_ptr_add(p.weights.device_ptr(), start_mat_bytes, "weights")?;
        let mom_ptr = checked_ptr_add(p.mom.device_ptr(), start_mat_bytes, "mom")?;

        let start_var_elems = p.start_idx.checked_mul(l).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: start_idx * l overflow"))
        })?;
        let start_var_bytes = checked_elem_bytes(start_var_elems, 4, MUON_OP, "var_offset")?;
        let var_ptr = checked_ptr_add(p.var.device_ptr(), start_var_bytes, "var")?;

        let work_base = p.work.device_ptr();
        let size_bytes = checked_elem_bytes(size, 4, MUON_OP, "work.size")?;
        let small_bytes = checked_elem_bytes(small, 4, MUON_OP, "work.small")?;
        let two_small_bytes = small_bytes.checked_mul(2).ok_or_else(|| {
            FireError::InvalidArgument(format!("{MUON_OP}: 2*small_bytes overflow"))
        })?;
        let mut x_ptr = work_base;
        let mut y_ptr = checked_ptr_add(x_ptr, size_bytes, "work.y")?;
        let external_ptr = checked_ptr_add(y_ptr, size_bytes, "work.external")?;
        let ext_mult: usize = if p.compact {
            1
        } else if p.chunk > 1 {
            4
        } else {
            2
        };
        let ext_bytes = checked_elem_bytes(
            ext_mult.checked_mul(small).ok_or_else(|| {
                FireError::InvalidArgument(format!("{MUON_OP}: ext_mult*small overflow"))
            })?,
            4,
            MUON_OP,
            "work.ext",
        )?;
        let sums_ptr = checked_ptr_add(external_ptr, ext_bytes, "work.sums")?;
        let sums_bytes = checked_elem_bytes(batch_l, 4, MUON_OP, "work.sums_bytes")?;
        let norms_ptr = checked_ptr_add(sums_ptr, sums_bytes, "work.norms")?;

        let tc = p.tc_level >= 1;
        let tc_full = p.tc_level == 2;
        let use_bf16 = use_bf16_tc(self, tc);
        let (sx_ptr, sm_ptr, s2_ptr) = if tc {
            let norms_padded = batch.checked_next_multiple_of(8).ok_or_else(|| {
                FireError::InvalidArgument(format!("{MUON_OP}: norms_padded overflow"))
            })?;
            let norms_padded_bytes =
                checked_elem_bytes(norms_padded, 4, MUON_OP, "work.norms_padded")?;
            let sx = checked_ptr_add(norms_ptr, norms_padded_bytes, "work.sx")?;
            let sx_bytes = checked_elem_bytes(size, 2, MUON_OP, "work.sx_bytes")?;
            let sm = checked_ptr_add(sx, sx_bytes, "work.sm")?;
            let s2 = if tc_full && p.chunk > 1 {
                let sm_bytes = checked_elem_bytes(small, 2, MUON_OP, "work.sm_bytes")?;
                checked_ptr_add(sm, sm_bytes, "work.s2")?
            } else {
                0u64
            };
            (sx, sm, s2)
        } else {
            (0u64, 0u64, 0u64)
        };

        let mut launches = 0usize;

        // Pre-loop: Nesterov update, scale prep from row sums, and vectorized equilibrate/normalize/pack.
        {
            let mut mom_arg = mom_ptr;
            let mut x_arg = x_ptr;
            let mut sums_arg = sums_ptr;
            let mut rows_arg = rows_i32;
            let mut cols_arg = cols_i32;
            let mut mu_arg = p.mu;
            let mut gs_arg = p.grad_scale;
            let mut args = [
                arg_ptr(&mut grad_batch),
                arg_ptr(&mut mom_arg),
                arg_ptr(&mut x_arg),
                arg_ptr(&mut sums_arg),
                arg_ptr(&mut rows_arg),
                arg_ptr(&mut cols_arg),
                arg_ptr(&mut mu_arg),
                arg_ptr(&mut gs_arg),
            ];
            // SAFETY: All pointers in `grad_batch`, `mom_arg`, `x_arg`, and `sums_arg` were
            // validated for pool ownership and byte capacity; arguments match
            // `fire_cuda_muon_nesterov`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_nesterov",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    [batch_rows_u32, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            launches += 1;
        }
        launches += self.launch_muon_pre_loop(
            x_ptr,
            sums_ptr,
            norms_ptr,
            sx_ptr,
            rows_i32,
            cols_i32,
            batch_u32,
            size_vec4_blocks,
            use_bf16,
        )?;

        let (ta_gram, tb_gram) = if p.rows <= p.cols {
            (CUBLAS_OP_T, CUBLAS_OP_N)
        } else {
            (CUBLAS_OP_N, CUBLAS_OP_T)
        };

        // Chunked Polar Express / Newton-Schulz loop under a single stream + cuBLAS lock hold.
        let mut session = MuonLoopSession::enter(self, tc, use_bf16, p.chunk == 1)?;
        for start in (0..p.steps).step_by(p.chunk) {
            let end = p.steps.min(start + p.chunk);
            let g_ptr = if p.compact { y_ptr } else { external_ptr };
            let m_ptr = if p.compact && p.chunk == 1 {
                external_ptr
            } else {
                checked_ptr_add(g_ptr, small_bytes, "work.m")?
            };
            let mut acc_ptr = 0u64;
            let mut tmp_ptr = 0u64;
            if p.chunk > 1 {
                acc_ptr = if p.compact {
                    external_ptr
                } else {
                    checked_ptr_add(m_ptr, small_bytes, "work.acc")?
                };
                tmp_ptr = if p.compact {
                    checked_ptr_add(y_ptr, two_small_bytes, "work.tmp")?
                } else {
                    checked_ptr_add(acc_ptr, small_bytes, "work.tmp")?
                };
                // After `end - start - 1` accumulator swaps, final `acc` must land in `external`.
                if p.compact && (end - start).is_multiple_of(2) {
                    std::mem::swap(&mut acc_ptr, &mut tmp_ptr);
                }
            }

            if tc {
                if start > 0 && p.chunk > 1 {
                    launches += session.pack_16(x_ptr, sx_ptr, size)?;
                }
                launches += if start == 0 {
                    session.gemm_tc_with_bf16_fallback(
                        x_ptr, sx_ptr, g_ptr, d_i32, d_i32, l_i32, ta_gram, tb_gram, batch_i32,
                        size,
                    )?
                } else {
                    session.gemm_tc(
                        sx_ptr, sx_ptr, g_ptr, d_i32, d_i32, l_i32, ta_gram, tb_gram, batch_i32,
                    )?
                };
            } else {
                launches += session.gemm_f32(
                    x_ptr, x_ptr, g_ptr, d_i32, d_i32, l_i32, ta_gram, tb_gram, batch_i32,
                )?;
            }

            let mut transform_ptr = 0u64;
            for j in start..end {
                if tc {
                    let sg_ptr = if s2_ptr != 0 { s2_ptr } else { sm_ptr };
                    launches += session.pack_16(g_ptr, sg_ptr, small)?;
                    launches += session.gemm_tc(
                        sg_ptr,
                        sg_ptr,
                        m_ptr,
                        d_i32,
                        d_i32,
                        d_i32,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        batch_i32,
                    )?;
                } else {
                    launches += session.gemm_f32(
                        g_ptr,
                        g_ptr,
                        m_ptr,
                        d_i32,
                        d_i32,
                        d_i32,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        batch_i32,
                    )?;
                }

                let fuse_sm = tc_full || (tc && p.chunk == 1);
                let poly_a = if p.chunk == 1 { 0.0f32 } else { p.coeffs[j][0] };
                let poly_b = p.coeffs[j][1];
                let poly_c = p.coeffs[j][2];
                let poly_acc_out = if p.chunk > 1 && j == start {
                    acc_ptr
                } else {
                    0u64
                };
                let poly_sm_out = if fuse_sm { sm_ptr } else { 0u64 };
                let write_m = i32::from(!fuse_sm);
                launches += session.poly_16(
                    m_ptr,
                    g_ptr,
                    d_i32,
                    poly_a,
                    poly_b,
                    poly_c,
                    poly_acc_out,
                    poly_sm_out,
                    write_m,
                    small_blocks,
                )?;

                if p.chunk == 1 {
                    transform_ptr = m_ptr;
                } else if tc_full {
                    if j + 1 < end {
                        launches += session.gemm_tc(
                            sm_ptr,
                            s2_ptr,
                            tmp_ptr,
                            d_i32,
                            d_i32,
                            d_i32,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            batch_i32,
                        )?;
                        launches += session.pack_16(tmp_ptr, s2_ptr, small)?;
                        launches += session.gemm_tc(
                            s2_ptr,
                            sm_ptr,
                            g_ptr,
                            d_i32,
                            d_i32,
                            d_i32,
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            batch_i32,
                        )?;
                    }
                    if j > start {
                        launches += session.pack_16(acc_ptr, s2_ptr, small)?;
                        launches += session.gemm_tc(
                            sm_ptr,
                            s2_ptr,
                            tmp_ptr,
                            d_i32,
                            d_i32,
                            d_i32,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            batch_i32,
                        )?;
                        std::mem::swap(&mut acc_ptr, &mut tmp_ptr);
                    }
                    transform_ptr = acc_ptr;
                } else {
                    if j > start {
                        launches += session.gemm_f32(
                            m_ptr,
                            acc_ptr,
                            tmp_ptr,
                            d_i32,
                            d_i32,
                            d_i32,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            batch_i32,
                        )?;
                        std::mem::swap(&mut acc_ptr, &mut tmp_ptr);
                    }
                    transform_ptr = acc_ptr;
                    if j + 1 < end {
                        launches += session.gemm_f32(
                            m_ptr,
                            g_ptr,
                            tmp_ptr,
                            d_i32,
                            d_i32,
                            d_i32,
                            CUBLAS_OP_N,
                            CUBLAS_OP_N,
                            batch_i32,
                        )?;
                        launches += session.gemm_f32(
                            tmp_ptr,
                            m_ptr,
                            g_ptr,
                            d_i32,
                            d_i32,
                            d_i32,
                            CUBLAS_OP_N,
                            CUBLAS_OP_T,
                            batch_i32,
                        )?;
                    }
                }
            }

            if tc {
                if p.chunk > 1 && !(tc_full && end - start == 1) {
                    launches += session.pack_16(transform_ptr, sm_ptr, small)?;
                }
                if p.rows <= p.cols {
                    launches += session.gemm_tc(
                        sx_ptr,
                        sm_ptr,
                        y_ptr,
                        l_i32,
                        d_i32,
                        d_i32,
                        CUBLAS_OP_N,
                        CUBLAS_OP_T,
                        batch_i32,
                    )?;
                } else {
                    launches += session.gemm_tc(
                        sm_ptr,
                        sx_ptr,
                        y_ptr,
                        d_i32,
                        l_i32,
                        d_i32,
                        CUBLAS_OP_N,
                        CUBLAS_OP_N,
                        batch_i32,
                    )?;
                }
            } else if p.rows <= p.cols {
                launches += session.gemm_f32(
                    x_ptr,
                    transform_ptr,
                    y_ptr,
                    l_i32,
                    d_i32,
                    d_i32,
                    CUBLAS_OP_N,
                    CUBLAS_OP_T,
                    batch_i32,
                )?;
            } else {
                launches += session.gemm_f32(
                    transform_ptr,
                    x_ptr,
                    y_ptr,
                    d_i32,
                    l_i32,
                    d_i32,
                    CUBLAS_OP_N,
                    CUBLAS_OP_N,
                    batch_i32,
                )?;
            }

            if p.chunk == 1 {
                let res_sx_out = if tc && start + 1 < p.steps {
                    sx_ptr
                } else {
                    0u64
                };
                launches += session.residual_16(
                    y_ptr,
                    x_ptr,
                    p.coeffs[start][0],
                    res_sx_out,
                    size_vec4_blocks,
                )?;
            }
            std::mem::swap(&mut x_ptr, &mut y_ptr);
        }
        session.finish()?;

        // Post-loop: coalesced axis reduction, L1-resident NorMuon variance EMA, and vec4 update.
        launches += self.launch_muon_post_loop(
            weights_ptr,
            x_ptr,
            sums_ptr,
            var_ptr,
            rows_i32,
            cols_i32,
            d_i32,
            l_i32,
            wide,
            batch_rows_u32,
            cols_tiles_u32,
            batch_u32,
            size_vec4_blocks,
            p.beta,
            p.lr,
            p.wd,
        )?;

        Ok(launches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{c_char, c_int, c_void};
    use std::mem::{align_of, size_of};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::cuda::driver::{
        CuDevicePtr, CuResult, CuStream, CublasHandle, CublasOperation, CublasStatus,
        CublasSymbols, LoadedCublas, LoadedCudaDriver, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_STATUS_SUCCESS, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F,
        CUDA_SUCCESS,
    };
    use crate::cuda::nvrtc::{
        NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS,
    };
    use crate::cuda::pool::mock_vram::mock_runtime_symbols;

    const MUON_KERNEL_NAMES: [&str; 1] = ["fire_cuda_muon_nesterov"];

    const SAMPLE_COEFFS: [[f32; 3]; 5] = [
        [3.4445, -4.7750, 2.0315],
        [3.4445, -4.7750, 2.0315],
        [3.4445, -4.7750, 2.0315],
        [3.4445, -4.7750, 2.0315],
        [3.4445, -4.7750, 2.0315],
    ];

    static MOCK_NEXT_ADDR: AtomicU64 = AtomicU64::new(0x1000_0000);
    static MOCK_NEXT_CUBLAS: AtomicUsize = AtomicUsize::new(0x9000);
    static MOCK_WORK_BOUNDS: Mutex<(u64, u64)> = Mutex::new((0, 0));
    static MOCK_TC_GEMM_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_SGEMM_SB_CALLS: AtomicUsize = AtomicUsize::new(0);
    static MOCK_SGEMM_SINGLE_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn muon_mock_alloc(dptr: *mut CuDevicePtr, bytesize: usize) -> CuResult {
        if dptr.is_null() || bytesize == 0 {
            return 1;
        }
        let span = (bytesize as u64)
            .checked_next_multiple_of(256)
            .unwrap_or(bytesize as u64)
            .max(256);
        let addr = MOCK_NEXT_ADDR.fetch_add(span, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *dptr = addr };
        CUDA_SUCCESS
    }

    unsafe extern "system" fn muon_mock_free(dptr: CuDevicePtr) -> CuResult {
        if dptr == 0 {
            1
        } else {
            CUDA_SUCCESS
        }
    }

    unsafe extern "C" fn muon_mock_nvrtc_create(
        prog: *mut NvrtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> NvrtcResult {
        if prog.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *prog = 0x77usize as NvrtcProgram };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn muon_mock_nvrtc_compile(
        _prog: NvrtcProgram,
        _n: c_int,
        _opts: *const *const c_char,
    ) -> NvrtcResult {
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn muon_mock_nvrtc_ptx_size(
        _prog: NvrtcProgram,
        sz: *mut usize,
    ) -> NvrtcResult {
        if sz.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn muon_mock_nvrtc_ptx(_prog: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        if buf.is_null() {
            return 1;
        }
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes matching `muon_mock_nvrtc_ptx_size`.
        unsafe { ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len()) };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn muon_mock_nvrtc_log_size(
        _prog: NvrtcProgram,
        sz: *mut usize,
    ) -> NvrtcResult {
        if sz.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn muon_mock_nvrtc_log(
        _prog: NvrtcProgram,
        _buf: *mut c_char,
    ) -> NvrtcResult {
        NVRTC_SUCCESS
    }

    unsafe extern "C" fn muon_mock_nvrtc_destroy(prog: *mut NvrtcProgram) -> NvrtcResult {
        if prog.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *prog = ptr::null_mut() };
        NVRTC_SUCCESS
    }

    fn validate_mock_gemm_ranges(
        a: u64,
        a_bytes: u64,
        b: u64,
        b_bytes: u64,
        c: u64,
        c_bytes: u64,
    ) -> bool {
        let (lo, hi) = *MOCK_WORK_BOUNDS.lock().unwrap_or_else(|e| e.into_inner());
        if lo == 0 && hi == 0 {
            return true;
        }
        let in_bounds = |p: u64, len: u64| p >= lo && p.checked_add(len).is_some_and(|e| e <= hi);
        let disjoint = |p1: u64, l1: u64, p2: u64, l2: u64| p1 + l1 <= p2 || p2 + l2 <= p1;
        in_bounds(a, a_bytes)
            && in_bounds(b, b_bytes)
            && in_bounds(c, c_bytes)
            && disjoint(c, c_bytes, a, a_bytes)
            && disjoint(c, c_bytes, b, b_bytes)
    }

    unsafe extern "system" fn muon_mock_cublas_create(handle: *mut CublasHandle) -> CublasStatus {
        if handle.is_null() {
            return 1;
        }
        let id = MOCK_NEXT_CUBLAS.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *handle = id as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn muon_mock_cublas_destroy(handle: CublasHandle) -> CublasStatus {
        if handle.is_null() {
            1
        } else {
            CUBLAS_STATUS_SUCCESS
        }
    }

    unsafe extern "system" fn muon_mock_cublas_set_stream(
        handle: CublasHandle,
        stream: CuStream,
    ) -> CublasStatus {
        if handle.is_null() || stream.is_null() {
            1
        } else {
            CUBLAS_STATUS_SUCCESS
        }
    }

    unsafe extern "system" fn muon_mock_cublas_sgemm(
        handle: CublasHandle,
        transa: CublasOperation,
        transb: CublasOperation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        b: *const f32,
        ldb: c_int,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
    ) -> CublasStatus {
        if handle.is_null()
            || alpha.is_null()
            || beta.is_null()
            || a.is_null()
            || b.is_null()
            || c.is_null()
            || m <= 0
            || n <= 0
            || k <= 0
        {
            return 7;
        }
        let min_lda = if transa == CUBLAS_OP_T { k } else { m };
        let min_ldb = if transb == CUBLAS_OP_T { n } else { k };
        if lda < min_lda || ldb < min_ldb || ldc < m {
            return 7;
        }
        let a_bytes = (m as u64) * (k as u64) * 4;
        let b_bytes = (n as u64) * (k as u64) * 4;
        let c_bytes = (m as u64) * (n as u64) * 4;
        if !validate_mock_gemm_ranges(
            a as usize as u64,
            a_bytes,
            b as usize as u64,
            b_bytes,
            c as usize as u64,
            c_bytes,
        ) {
            return 7;
        }
        MOCK_SGEMM_SINGLE_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn muon_mock_cublas_sgemm_sb(
        handle: CublasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const f32,
        a: *const f32,
        lda: c_int,
        stride_a: i64,
        b: *const f32,
        ldb: c_int,
        stride_b: i64,
        beta: *const f32,
        c: *mut f32,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
    ) -> CublasStatus {
        if handle.is_null()
            || alpha.is_null()
            || beta.is_null()
            || a.is_null()
            || b.is_null()
            || c.is_null()
            || m <= 0
            || n <= 0
            || k <= 0
            || batch_count <= 0
        {
            return 7;
        }
        let min_lda = if transa == CUBLAS_OP_T { k } else { m };
        let min_ldb = if transb == CUBLAS_OP_T { n } else { k };
        if lda < min_lda
            || ldb < min_ldb
            || ldc < m
            || stride_a != i64::from(m) * i64::from(k)
            || stride_b != i64::from(n) * i64::from(k)
            || stride_c != i64::from(m) * i64::from(n)
        {
            return 7;
        }
        let b_u = batch_count as u64;
        if !validate_mock_gemm_ranges(
            a as usize as u64,
            b_u * (stride_a as u64) * 4,
            b as usize as u64,
            b_u * (stride_b as u64) * 4,
            c as usize as u64,
            b_u * (stride_c as u64) * 4,
        ) {
            return 7;
        }
        MOCK_SGEMM_SB_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    unsafe extern "system" fn muon_mock_cublas_gemm_sb_ex(
        handle: CublasHandle,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        a_type: c_int,
        lda: c_int,
        stride_a: i64,
        b: *const c_void,
        b_type: c_int,
        ldb: c_int,
        stride_b: i64,
        beta: *const c_void,
        c: *mut c_void,
        c_type: c_int,
        ldc: c_int,
        stride_c: i64,
        batch_count: c_int,
        compute_type: c_int,
        algo: c_int,
    ) -> CublasStatus {
        if handle.is_null()
            || alpha.is_null()
            || beta.is_null()
            || a.is_null()
            || b.is_null()
            || c.is_null()
            || m <= 0
            || n <= 0
            || k <= 0
            || batch_count <= 0
            || (a_type != CUDA_R_16F && a_type != CUDA_R_16BF)
            || b_type != a_type
            || c_type != CUDA_R_32F
            || (compute_type != CUBLAS_COMPUTE_32F && compute_type != CUDA_R_32F)
            || (algo != CUBLAS_GEMM_DEFAULT_TENSOR_OP && algo != CUBLAS_GEMM_DEFAULT)
        {
            return 7;
        }
        let min_lda = if transa == CUBLAS_OP_T { k } else { m };
        let min_ldb = if transb == CUBLAS_OP_T { n } else { k };
        if lda < min_lda
            || ldb < min_ldb
            || ldc < m
            || stride_a != i64::from(m) * i64::from(k)
            || stride_b != i64::from(n) * i64::from(k)
            || stride_c != i64::from(m) * i64::from(n)
        {
            return 7;
        }
        let b_u = batch_count as u64;
        if !validate_mock_gemm_ranges(
            a as usize as u64,
            b_u * (stride_a as u64) * 2,
            b as usize as u64,
            b_u * (stride_b as u64) * 2,
            c as usize as u64,
            b_u * (stride_c as u64) * 4,
        ) {
            return 7;
        }
        MOCK_TC_GEMM_CALLS.fetch_add(1, Ordering::Relaxed);
        CUBLAS_STATUS_SUCCESS
    }

    fn make_mock_muon_context(
        with_strided_sb: bool,
        with_set_stream: bool,
        with_cublas: bool,
    ) -> FireResult<Arc<CudaContext>> {
        let mut syms = mock_runtime_symbols();
        syms.cu_mem_alloc = muon_mock_alloc;
        syms.cu_mem_free = muon_mock_free;
        let driver = Arc::new(LoadedCudaDriver::from_symbols(syms));
        let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
            nvrtc_create_program: muon_mock_nvrtc_create,
            nvrtc_compile_program: muon_mock_nvrtc_compile,
            nvrtc_get_ptx_size: muon_mock_nvrtc_ptx_size,
            nvrtc_get_ptx: muon_mock_nvrtc_ptx,
            nvrtc_get_program_log_size: muon_mock_nvrtc_log_size,
            nvrtc_get_program_log: muon_mock_nvrtc_log,
            nvrtc_destroy_program: muon_mock_nvrtc_destroy,
        });
        let cublas = with_cublas.then(|| {
            LoadedCublas::from_symbols(CublasSymbols {
                cublas_create: muon_mock_cublas_create,
                cublas_destroy: muon_mock_cublas_destroy,
                cublas_set_stream: with_set_stream.then_some(muon_mock_cublas_set_stream),
                cublas_set_workspace: None,
                cublas_sgemm: muon_mock_cublas_sgemm,
                cublas_sgemm_strided_batched: with_strided_sb.then_some(muon_mock_cublas_sgemm_sb),
                cublas_gemm_ex: None,
                cublas_gemm_strided_batched_ex: Some(muon_mock_cublas_gemm_sb_ex),
            })
        });
        let cache_dir = std::env::temp_dir().join(format!(
            "fire_muon_unit_cache_{}_{}_{}_{}",
            std::process::id(),
            u8::from(with_strided_sb),
            u8::from(with_set_stream),
            u8::from(with_cublas),
        ));
        CudaContext::from_parts(0, driver, Some(nvrtc), cublas, Some(cache_dir))
    }

    fn assert_balanced_delimiters(src: &str) {
        let mut stack: Vec<char> = Vec::new();
        let mut in_string = false;
        let mut escape = false;
        let mut chars = src.chars().peekable();
        while let Some(ch) = chars.next() {
            if in_string {
                if escape {
                    escape = false;
                } else if ch == '\\' {
                    escape = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            if ch == '"' {
                in_string = true;
                continue;
            }
            if ch == '/' && chars.peek() == Some(&'/') {
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                continue;
            }
            match ch {
                '{' | '(' | '[' => stack.push(ch),
                '}' => assert_eq!(stack.pop(), Some('{')),
                ')' => assert_eq!(stack.pop(), Some('(')),
                ']' => assert_eq!(stack.pop(), Some('[')),
                _ => {}
            }
        }
        assert!(!in_string);
        assert!(stack.is_empty(), "unclosed delimiters: {stack:?}");
    }

    #[test]
    fn muon_abi_and_standalone_nvrtc_source_are_valid() {
        assert_eq!(size_of::<MuonGradBatch>(), 512);
        assert_eq!(align_of::<MuonGradBatch>(), 8);
        assert!(
            !CUDA_MUON_OPT_SRC.contains("#include"),
            "CUDA_MUON_OPT_SRC must compile standalone without #include directives"
        );
        assert_balanced_delimiters(CUDA_MUON_OPT_SRC);
        for name in MUON_KERNEL_NAMES {
            assert!(
                !name.contains("fused"),
                "kernel '{name}' must not contain 'fused' so fast_modules caching applies"
            );
            let sig = format!(r#"extern "C" __global__ void {name}("#);
            assert!(
                CUDA_MUON_OPT_SRC.contains(&sig),
                "missing kernel signature '{sig}'"
            );
        }
    }

    #[test]
    fn required_muon_work_f32_elems_matches_d12_and_general_shapes() -> FireResult<()> {
        // D12 square (768, 768), batch=12, chunk=1, compact=true.
        let sq_size = 12 * 768 * 768;
        let sq_small = sq_size;
        let sq_base = 2 * sq_size + sq_small + 12 * 768;
        assert_eq!(
            required_muon_work_f32_elems(12, 768, 768, 1, true, 0)?,
            sq_base + 12
        );
        assert_eq!(
            required_muon_work_f32_elems(12, 768, 768, 1, true, 1)?,
            sq_base + 16 + (sq_size + sq_small) / 2
        );
        assert_eq!(
            required_muon_work_f32_elems(12, 768, 768, 1, true, 2)?,
            sq_base + 16 + (sq_size + sq_small) / 2
        );

        // D12 MLP (768, 3072), batch=12, chunk=3, compact=true.
        let mlp_size = 12 * 768 * 3072;
        let mlp_small = 12 * 768 * 768;
        let mlp_base = 2 * mlp_size + mlp_small + 12 * 3072;
        assert_eq!(
            required_muon_work_f32_elems(12, 768, 3072, 3, true, 0)?,
            mlp_base + 12
        );
        assert_eq!(
            required_muon_work_f32_elems(12, 768, 3072, 3, true, 1)?,
            mlp_base + 16 + (mlp_size + mlp_small) / 2
        );
        assert_eq!(
            required_muon_work_f32_elems(12, 768, 3072, 3, true, 2)?,
            mlp_base + 16 + (mlp_size + 2 * mlp_small) / 2
        );

        // General non-compact (64, 128), batch=4, chunk=3 and chunk=1.
        let gen_size = 4 * 64 * 128;
        let gen_small = 4 * 64 * 64;
        let gen_base_c3 = 2 * gen_size + 4 * gen_small + 4 * 128;
        let gen_base_c1 = 2 * gen_size + 2 * gen_small + 4 * 128;
        assert_eq!(
            required_muon_work_f32_elems(4, 64, 128, 3, false, 0)?,
            gen_base_c3 + 4
        );
        assert_eq!(
            required_muon_work_f32_elems(4, 64, 128, 3, false, 1)?,
            gen_base_c3 + 8 + (gen_size + gen_small) / 2
        );
        assert_eq!(
            required_muon_work_f32_elems(4, 64, 128, 3, false, 2)?,
            gen_base_c3 + 8 + (gen_size + 2 * gen_small) / 2
        );
        assert_eq!(
            required_muon_work_f32_elems(4, 64, 128, 1, false, 0)?,
            gen_base_c1 + 4
        );
        assert!(required_muon_work_f32_elems(4, 64, 128, 3, false, 3).is_err());
        Ok(())
    }

    #[test]
    fn mock_launch_muon_f32_step_validates_modes_bounds_and_errors() -> FireResult<()> {
        let ctx = make_mock_muon_context(true, true, true)?;

        let cases: &[(usize, usize, usize, usize, usize, usize, bool)] = &[
            // (batch, start_idx, rows, cols, steps, chunk, compact)
            (2, 0, 768, 768, 5, 1, true),
            (2, 1, 768, 3072, 5, 3, true),
            (2, 0, 3072, 768, 5, 3, true),
            (2, 0, 768, 3072, 4, 3, true),
            (3, 1, 64, 128, 5, 3, false),
        ];

        for &(batch, start_idx, rows, cols, steps, chunk, compact) in cases {
            let l = rows.max(cols);
            let mat_elems = rows * cols;
            let total_slots = start_idx + batch;
            let mut weights = ctx.alloc_uninit(total_slots * mat_elems * 4)?;
            let mut mom = ctx.alloc_uninit(total_slots * mat_elems * 4)?;
            let mut var = ctx.alloc_uninit(total_slots * l * 4)?;
            let mut grad_bufs = Vec::with_capacity(batch);
            for _ in 0..batch {
                grad_bufs.push(ctx.alloc_uninit(mat_elems * 4)?);
            }
            let grad_refs: Vec<(&CudaBuffer, usize)> = grad_bufs.iter().map(|b| (b, 0)).collect();

            for tc_level in 0u8..=2u8 {
                let work_elems =
                    required_muon_work_f32_elems(batch, rows, cols, chunk, compact, tc_level)?;
                let mut work = ctx.alloc_uninit(work_elems * 4)?;
                {
                    let mut bounds = MOCK_WORK_BOUNDS.lock().unwrap_or_else(|e| e.into_inner());
                    *bounds = (
                        work.device_ptr(),
                        work.device_ptr() + (work_elems * 4) as u64,
                    );
                }

                let tc_before = MOCK_TC_GEMM_CALLS.load(Ordering::Relaxed);
                let sgemm_before = MOCK_SGEMM_SB_CALLS.load(Ordering::Relaxed);
                let mut params = CudaMuonStepParams {
                    weights: &mut weights,
                    mom: &mut mom,
                    var: &mut var,
                    work: &mut work,
                    grads: &grad_refs,
                    start_idx,
                    rows,
                    cols,
                    mu: 0.95,
                    beta: 0.95,
                    lr: 0.02,
                    wd: 0.01,
                    coeffs: &SAMPLE_COEFFS,
                    steps,
                    chunk,
                    compact,
                    tc_level,
                    grad_scale: 1.0,
                };
                let launches = ctx.launch_muon_f32_step(&mut params)?;
                assert!(launches > 0);
                let tc_delta = MOCK_TC_GEMM_CALLS.load(Ordering::Relaxed) - tc_before;
                let sgemm_delta = MOCK_SGEMM_SB_CALLS.load(Ordering::Relaxed) - sgemm_before;
                if tc_level == 0 {
                    assert_eq!(tc_delta, 0);
                    assert!(sgemm_delta > 0);
                } else if tc_level == 2 || chunk == 1 {
                    assert!(tc_delta > 0);
                    assert_eq!(sgemm_delta, 0);
                } else {
                    assert!(tc_delta > 0);
                    assert!(sgemm_delta > 0);
                }
            }
        }

        {
            let mut bounds = MOCK_WORK_BOUNDS.lock().unwrap_or_else(|e| e.into_inner());
            *bounds = (0, 0);
        }

        // Validation failure cases.
        let mut weights = ctx.alloc_uninit(2 * 64 * 128 * 4)?;
        let mut mom = ctx.alloc_uninit(2 * 64 * 128 * 4)?;
        let mut var = ctx.alloc_uninit(2 * 128 * 4)?;
        let g0 = ctx.alloc_uninit(64 * 128 * 4)?;
        let grad_refs = [(&g0, 0usize)];
        let req_tc2 = required_muon_work_f32_elems(1, 64, 128, 3, false, 2)?;
        let mut tiny_work = ctx.alloc_uninit((req_tc2 - 1) * 4)?;
        let mut ok_work = ctx.alloc_uninit(req_tc2 * 4)?;

        // Undersized workspace.
        assert!(matches!(
            ctx.launch_muon_f32_step(&mut CudaMuonStepParams {
                weights: &mut weights,
                mom: &mut mom,
                var: &mut var,
                work: &mut tiny_work,
                grads: &grad_refs,
                start_idx: 0,
                rows: 64,
                cols: 128,
                mu: 0.95,
                beta: 0.95,
                lr: 0.02,
                wd: 0.01,
                coeffs: &SAMPLE_COEFFS,
                steps: 5,
                chunk: 3,
                compact: false,
                tc_level: 2,
                grad_scale: 1.0,
            }),
            Err(FireError::ShapeMismatch(_))
        ));

        // Unaligned dimensions.
        assert!(matches!(
            ctx.launch_muon_f32_step(&mut CudaMuonStepParams {
                weights: &mut weights,
                mom: &mut mom,
                var: &mut var,
                work: &mut ok_work,
                grads: &grad_refs,
                start_idx: 0,
                rows: 48,
                cols: 128,
                mu: 0.95,
                beta: 0.95,
                lr: 0.02,
                wd: 0.01,
                coeffs: &SAMPLE_COEFFS,
                steps: 5,
                chunk: 3,
                compact: false,
                tc_level: 0,
                grad_scale: 1.0,
            }),
            Err(FireError::InvalidArgument(_))
        ));

        // Invalid tc_level.
        assert!(matches!(
            ctx.launch_muon_f32_step(&mut CudaMuonStepParams {
                weights: &mut weights,
                mom: &mut mom,
                var: &mut var,
                work: &mut ok_work,
                grads: &grad_refs,
                start_idx: 0,
                rows: 64,
                cols: 128,
                mu: 0.95,
                beta: 0.95,
                lr: 0.02,
                wd: 0.01,
                coeffs: &SAMPLE_COEFFS,
                steps: 5,
                chunk: 3,
                compact: false,
                tc_level: 3,
                grad_scale: 1.0,
            }),
            Err(FireError::InvalidArgument(_))
        ));

        // Compact with chunk > 1 and l < 3 * d (128 < 192).
        assert!(matches!(
            ctx.launch_muon_f32_step(&mut CudaMuonStepParams {
                weights: &mut weights,
                mom: &mut mom,
                var: &mut var,
                work: &mut ok_work,
                grads: &grad_refs,
                start_idx: 0,
                rows: 64,
                cols: 128,
                mu: 0.95,
                beta: 0.95,
                lr: 0.02,
                wd: 0.01,
                coeffs: &SAMPLE_COEFFS,
                steps: 5,
                chunk: 3,
                compact: true,
                tc_level: 0,
                grad_scale: 1.0,
            }),
            Err(FireError::InvalidArgument(_))
        ));

        // Fallback path when cublasSgemmStridedBatched and cublasSetStream_v2 are absent.
        let ctx_fallback = make_mock_muon_context(false, false, true)?;
        let mut fw = ctx_fallback.alloc_uninit(2 * 64 * 128 * 4)?;
        let mut fm = ctx_fallback.alloc_uninit(2 * 64 * 128 * 4)?;
        let mut fv = ctx_fallback.alloc_uninit(2 * 128 * 4)?;
        let fg0 = ctx_fallback.alloc_uninit(64 * 128 * 4)?;
        let fg1 = ctx_fallback.alloc_uninit(64 * 128 * 4)?;
        let fwork_elems = required_muon_work_f32_elems(2, 64, 128, 1, false, 0)?;
        let mut fwork = ctx_fallback.alloc_uninit(fwork_elems * 4)?;
        {
            let mut bounds = MOCK_WORK_BOUNDS.lock().unwrap_or_else(|e| e.into_inner());
            *bounds = (
                fwork.device_ptr(),
                fwork.device_ptr() + (fwork_elems * 4) as u64,
            );
        }
        let sgemm_single_before = MOCK_SGEMM_SINGLE_CALLS.load(Ordering::Relaxed);
        let fallback_launches = ctx_fallback.launch_muon_f32_step(&mut CudaMuonStepParams {
            weights: &mut fw,
            mom: &mut fm,
            var: &mut fv,
            work: &mut fwork,
            grads: &[(&fg0, 0), (&fg1, 0)],
            start_idx: 0,
            rows: 64,
            cols: 128,
            mu: 0.95,
            beta: 0.95,
            lr: 0.02,
            wd: 0.01,
            coeffs: &SAMPLE_COEFFS,
            steps: 2,
            chunk: 1,
            compact: false,
            tc_level: 0,
            grad_scale: 1.0,
        })?;
        {
            let mut bounds = MOCK_WORK_BOUNDS.lock().unwrap_or_else(|e| e.into_inner());
            *bounds = (0, 0);
        }
        assert!(fallback_launches > 0);
        assert!(MOCK_SGEMM_SINGLE_CALLS.load(Ordering::Relaxed) > sgemm_single_before);

        // Missing cuBLAS returns BackendUnavailable cleanly.
        let ctx_no_cublas = make_mock_muon_context(false, false, false)?;
        let mut nw = ctx_no_cublas.alloc_uninit(64 * 128 * 4)?;
        let mut nm = ctx_no_cublas.alloc_uninit(64 * 128 * 4)?;
        let mut nv = ctx_no_cublas.alloc_uninit(128 * 4)?;
        let ng = ctx_no_cublas.alloc_uninit(64 * 128 * 4)?;
        let mut nwork = ctx_no_cublas.alloc_uninit(req_tc2 * 4)?;
        assert!(matches!(
            ctx_no_cublas.launch_muon_f32_step(&mut CudaMuonStepParams {
                weights: &mut nw,
                mom: &mut nm,
                var: &mut nv,
                work: &mut nwork,
                grads: &[(&ng, 0)],
                start_idx: 0,
                rows: 64,
                cols: 128,
                mu: 0.95,
                beta: 0.95,
                lr: 0.02,
                wd: 0.01,
                coeffs: &SAMPLE_COEFFS,
                steps: 5,
                chunk: 3,
                compact: false,
                tc_level: 0,
                grad_scale: 1.0,
            }),
            Err(FireError::BackendUnavailable(_))
        ));

        Ok(())
    }
}
