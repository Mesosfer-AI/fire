//! Native FP32 CUDA Muon optimizer kernels and batched Newton-Schulz dispatcher with optional
//! FP16 Tensor Core acceleration (`tc_level` 0/1/2) and compact workspace aliasing.

use std::ffi::{c_int, c_void};

use fire_types::{FireError, FireResult};

use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, ensure_buf_capacity,
    grid_1d_unclamped, BLOCK_1D,
};
use crate::cuda::async_rt;
use crate::cuda::driver::{
    cu_check, cublas_check, CublasOperation, CublasStatus, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUDA_R_16F,
    CUDA_R_32F,
};
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;

/// Maximum number of matrices dispatched in a single batched Muon CUDA step.
pub(crate) const MUON_MAX_BATCH: usize = 64;

/// Maximum number of Newton-Schulz iteration steps supported per Muon CUDA step.
pub(crate) const MUON_MAX_STEPS: usize = 16;

const MUON_OP: &str = "CudaContext::launch_muon_f32_step";

const EX_ATTEMPTS: [(c_int, c_int); 4] = [
    (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
    (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
    (CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
    (CUDA_R_32F, CUBLAS_GEMM_DEFAULT),
];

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

/// Standalone NVRTC CUDA C++ source for all 12 Muon optimizer kernels with zero `#include`
/// directives, lazily compiled via `CudaContext::launch_cached_kernel`.
pub const CUDA_MUON_OPT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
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

__device__ __forceinline__ unsigned short muon_f32_to_f16_rn(float v) {
#if defined(__CUDA_ARCH__) && !defined(FIRE_SOFT_FP16)
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    return fire_f32_to_f16(v);
#endif
}

struct MuonGradBatch {
    unsigned long long data[64];
};

struct __align__(16) MuonFloat4 {
    float x;
    float y;
    float z;
    float w;
};

struct __align__(8) MuonHalf4 {
    unsigned short x;
    unsigned short y;
    unsigned short z;
    unsigned short w;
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

extern "C" __global__ void fire_cuda_muon_partial_norm(
    const float* x,
    float* parts,
    int n
) {
    float s = 0.0f;
    long long base = (long long)blockIdx.y * (long long)n;
    long long stride = (long long)gridDim.x * 256LL;
    for (long long i = (long long)blockIdx.x * 256LL + (long long)threadIdx.x; i < (long long)n; i += stride) {
        float v = x[base + i];
        s += __fmul_rn(v, v);
    }
    s = muon_sum_block(s);
    if (threadIdx.x == 0) {
        parts[(long long)blockIdx.y * (long long)gridDim.x + (long long)blockIdx.x] = s;
    }
}

extern "C" __global__ void fire_cuda_muon_finish_norm(
    const float* parts,
    float* norms,
    int chunks
) {
    int i = (int)threadIdx.x;
    float s = muon_sum_block(
        (i < chunks) ? parts[(long long)blockIdx.x * (long long)chunks + (long long)i] : 0.0f
    );
    if (i == 0) {
        norms[blockIdx.x] = sqrtf(s);
    }
}

extern "C" __global__ void fire_cuda_muon_equilibrate(
    float* x,
    const float* sums,
    const float* norms,
    int rows,
    int cols
) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int row = i / cols;
    float target = norms[row / rows] / sqrtf((float)rows);
    x[i] *= target / fmaxf(sqrtf(sums[row]), 1e-6f);
}

extern "C" __global__ void fire_cuda_muon_normalize(
    float* x,
    const float* norms,
    int n,
    unsigned short* sx_out
) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    float val = x[i] / (__fmul_rn(norms[i / n], 1.01f) + 1e-6f);
    x[i] = val;
    if (sx_out != 0) {
        sx_out[i] = muon_f32_to_f16_rn(val);
    }
}

extern "C" __global__ void fire_cuda_muon_polynomial(
    float* m,
    const float* g,
    int d,
    float a,
    float b,
    float c,
    float* acc_out,
    unsigned short* sm_out,
    int write_m
) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    float val = (__fmul_rn(c, m[i]) + __fmul_rn(b, g[i]))
        + ((i % d == (i / d) % d) ? a : 0.0f);
    if (write_m != 0) {
        m[i] = val;
    }
    if (acc_out != 0) {
        acc_out[i] = val;
    }
    if (sm_out != 0) {
        sm_out[i] = muon_f32_to_f16_rn(val);
    }
}

extern "C" __global__ void fire_cuda_muon_residual(
    float* y,
    const float* x,
    float a,
    unsigned short* sx_out
) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    float val = y[i] + __fmul_rn(a, x[i]);
    y[i] = val;
    if (sx_out != 0) {
        sx_out[i] = muon_f32_to_f16_rn(val);
    }
}

extern "C" __global__ void fire_cuda_muon_energy(
    const float* x,
    float* sums,
    const float* norms,
    int d,
    int l,
    int wide
) {
    int j = (int)blockIdx.x;
    int b = j / l;
    float norm = sqrtf((float)d) / fmaxf(norms[b], 1e-6f);
    float s = 0.0f;
    for (int k = (int)threadIdx.x; k < d; k += 256) {
        int idx = (wide != 0) ? ((b * d + k) * l + (j % l)) : (j * d + k);
        float v = x[idx] * norm;
        s += __fmul_rn(v, v);
    }
    s = muon_sum_block(s);
    if (threadIdx.x == 0) {
        sums[j] = s / (float)d;
    }
}

extern "C" __global__ void fire_cuda_muon_variance(
    float* sums,
    float* v,
    float beta,
    int d,
    int l
) {
    int base = (int)blockIdx.x * l;
    float before = 0.0f;
    float after = 0.0f;
    for (int i = (int)threadIdx.x; i < l; i += 256) {
        int j = base + i;
        float mean = sums[j];
        v[j] += (1.0f - beta) * (mean - v[j]);
        float inv = rsqrtf(fmaxf(v[j], 1e-10f));
        before += mean;
        after += __fmul_rn(__fmul_rn(mean, (float)d), __fmul_rn(inv, inv));
        sums[j] = inv;
    }
    before = muon_sum_block(before);
    __syncthreads();
    after = muon_sum_block(after);
    __shared__ float ratio;
    if (threadIdx.x == 0) {
        ratio = sqrtf(before * (float)d) / fmaxf(sqrtf(after), 1e-10f);
    }
    __syncthreads();
    for (int i = (int)threadIdx.x; i < l; i += 256) {
        sums[base + i] *= ratio;
    }
}

extern "C" __global__ void fire_cuda_muon_update(
    float* p,
    const float* x,
    const float* f,
    const float* norms,
    int d,
    int l,
    int wide,
    float lr,
    float wd
) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int b = i / (l * d);
    float norm = sqrtf((float)d) / fmaxf(norms[b], 1e-6f);
    float g = (x[i] * norm) * f[(wide != 0) ? (b * l + (i % l)) : (i / d)];
    float decay = __fmul_rn(__fmul_rn(lr * wd, p[i]), (float)(g * p[i] >= 0.0f));
    p[i] -= __fmul_rn(lr, g) + decay;
}

extern "C" __global__ void fire_cuda_muon_pack_half(
    const float* src,
    unsigned short* dst,
    int n
) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) {
        dst[i] = muon_f32_to_f16_rn(src[i]);
    }
}

extern "C" __global__ void fire_cuda_muon_pack_half_vec4(
    const float* src,
    unsigned short* dst,
    int n4
) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n4) {
        MuonFloat4 v = ((const MuonFloat4*)src)[i];
        MuonHalf4 out;
        out.x = muon_f32_to_f16_rn(v.x);
        out.y = muon_f32_to_f16_rn(v.y);
        out.z = muon_f32_to_f16_rn(v.z);
        out.w = muon_f32_to_f16_rn(v.w);
        ((MuonHalf4*)dst)[i] = out;
    }
}
"#
);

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

#[inline]
fn checked_i32(val: usize, name: &str) -> FireResult<i32> {
    i32::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{MUON_OP}: {name} ({val}) overflows i32")))
}

#[inline]
fn checked_ptr_add(base: u64, byte_off: usize, label: &str) -> FireResult<u64> {
    if base == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{MUON_OP}: null device pointer for {label}"
        )));
    }
    let off_u64 = u64::try_from(byte_off).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{MUON_OP}: byte offset {byte_off} overflows u64 for {label}"
        ))
    })?;
    base.checked_add(off_u64).ok_or_else(|| {
        FireError::InvalidArgument(format!("{MUON_OP}: device pointer overflow for {label}"))
    })
}

impl CudaContext {
    #[allow(clippy::too_many_arguments)]
    fn muon_tc_gemm_col_major(
        &self,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        m: i32,
        n: i32,
        k: i32,
        ta: CublasOperation,
        tb: CublasOperation,
        batch: i32,
    ) -> FireResult<usize> {
        let cublas_mutex = self.cublas.as_ref().ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "{MUON_OP}: cuBLAS is not available on cuda:{}",
                self.ordinal
            ))
        })?;

        let lda = if ta == CUBLAS_OP_T { k } else { m };
        let ldb = if tb == CUBLAS_OP_T { n } else { k };
        let ldc = m;
        let stride_a = i64::from(m) * i64::from(k);
        let stride_b = i64::from(n) * i64::from(k);
        let stride_c = i64::from(m) * i64::from(n);
        let alpha = 1.0f32;
        let beta = 0.0f32;
        let alpha_ptr = (&alpha as *const f32).cast::<c_void>();
        let beta_ptr = (&beta as *const f32).cast::<c_void>();

        // Lock order: `stream` -> `cublas`, matching `cublas.rs`.
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let state = cublas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;

        let cur = async_rt::current_cuda_stream(self.ordinal);
        let cur_raw = cur.raw_handle();
        let launch_stream = if !cur.is_default() && !cur_raw.is_null() {
            cur_raw
        } else {
            *stream_guard
        };
        let is_capturing = cur.is_capturing();

        if let Some(set_stream) = state.lib.symbols.cublas_set_stream {
            // SAFETY: Valid cuBLAS handle and live stream on bound context.
            let st_stream = unsafe { set_stream(state.handle, launch_stream) };
            cublas_check(st_stream, "cublasSetStream_v2")?;
        } else if !is_capturing {
            // SAFETY: `launch_stream` is valid on the bound context; drain before stream-0 cuBLAS.
            let pre_sync =
                unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
            cu_check(pre_sync, "cuStreamSynchronize")?;
        }

        let syms = state.lib.symbols;
        let calls = if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
            let mut succeeded = false;
            let mut last_status: Option<CublasStatus> = None;
            for (compute_type, algo) in EX_ATTEMPTS {
                // SAFETY: Valid cuBLAS handle on bound context; device addresses and strides were
                // validated against `work`'s allocation bounds before dispatch.
                let status = unsafe {
                    gemm_sb_ex(
                        state.handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha_ptr,
                        a_ptr as *const c_void,
                        CUDA_R_16F,
                        lda,
                        stride_a,
                        b_ptr as *const c_void,
                        CUDA_R_16F,
                        ldb,
                        stride_b,
                        beta_ptr,
                        c_ptr as *mut c_void,
                        CUDA_R_32F,
                        ldc,
                        stride_c,
                        batch,
                        compute_type,
                        algo,
                    )
                };
                if status == CUBLAS_STATUS_SUCCESS {
                    succeeded = true;
                    break;
                }
                last_status = Some(status);
            }
            if !succeeded {
                if let Some(st) = last_status {
                    return cublas_check(st, "cublasGemmStridedBatchedEx").map(|()| 0);
                }
                return Err(FireError::BackendError(format!(
                    "{MUON_OP}: cublasGemmStridedBatchedEx failed"
                )));
            }
            1
        } else if let Some(gemm_ex) = syms.cublas_gemm_ex {
            let mut winning_mode: Option<(c_int, c_int)> = None;
            let mut last_status: Option<CublasStatus> = None;
            for (compute_type, algo) in EX_ATTEMPTS {
                // SAFETY: Valid cuBLAS handle and validated batch-0 pointers.
                let status = unsafe {
                    gemm_ex(
                        state.handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha_ptr,
                        a_ptr as *const c_void,
                        CUDA_R_16F,
                        lda,
                        b_ptr as *const c_void,
                        CUDA_R_16F,
                        ldb,
                        beta_ptr,
                        c_ptr as *mut c_void,
                        CUDA_R_32F,
                        ldc,
                        compute_type,
                        algo,
                    )
                };
                if status == CUBLAS_STATUS_SUCCESS {
                    winning_mode = Some((compute_type, algo));
                    break;
                }
                last_status = Some(status);
            }
            let Some((compute_type, algo)) = winning_mode else {
                if let Some(st) = last_status {
                    return cublas_check(st, "cublasGemmEx").map(|()| 0);
                }
                return Err(FireError::BackendError(format!(
                    "{MUON_OP}: cublasGemmEx failed"
                )));
            };
            let batch_u = usize::try_from(batch).map_err(|_| {
                FireError::InvalidArgument(format!("{MUON_OP}: negative batch {batch}"))
            })?;
            let sa_bytes = usize::try_from(stride_a)
                .ok()
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{MUON_OP}: stride_a byte overflow"))
                })?;
            let sb_bytes = usize::try_from(stride_b)
                .ok()
                .and_then(|v| v.checked_mul(2))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{MUON_OP}: stride_b byte overflow"))
                })?;
            let sc_bytes = usize::try_from(stride_c)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{MUON_OP}: stride_c byte overflow"))
                })?;
            for bi in 1..batch_u {
                let a_bi = checked_ptr_add(a_ptr, bi * sa_bytes, "tc_gemm.A")?;
                let b_bi = checked_ptr_add(b_ptr, bi * sb_bytes, "tc_gemm.B")?;
                let c_bi = checked_ptr_add(c_ptr, bi * sc_bytes, "tc_gemm.C")?;
                // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                let status = unsafe {
                    gemm_ex(
                        state.handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha_ptr,
                        a_bi as *const c_void,
                        CUDA_R_16F,
                        lda,
                        b_bi as *const c_void,
                        CUDA_R_16F,
                        ldb,
                        beta_ptr,
                        c_bi as *mut c_void,
                        CUDA_R_32F,
                        ldc,
                        compute_type,
                        algo,
                    )
                };
                cublas_check(status, "cublasGemmEx")?;
            }
            batch_u
        } else {
            return Err(FireError::BackendUnavailable(format!(
                "{MUON_OP}: cuBLAS GemmStridedBatchedEx/GemmEx is unavailable for TC mode"
            )));
        };

        if is_capturing {
            Ok(calls)
        } else if syms.cublas_set_stream.is_some() {
            if cur.is_default() {
                Ok(calls)
            } else {
                // SAFETY: Non-default user stream synchronizes before releasing locks.
                let post_sync =
                    unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
                cu_check(post_sync, "cuStreamSynchronize")?;
                Ok(calls)
            }
        } else {
            // SAFETY: cuBLAS executed on stream 0; synchronize context before releasing locks.
            let post_sync = unsafe { (self.handle.driver.symbols.cu_ctx_synchronize)() };
            cu_check(post_sync, "cuCtxSynchronize")?;
            Ok(calls)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn muon_sgemm_strided_col_major(
        &self,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        m: i32,
        n: i32,
        k: i32,
        ta: CublasOperation,
        tb: CublasOperation,
        batch: i32,
    ) -> FireResult<usize> {
        let cublas_mutex = self.cublas.as_ref().ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "{MUON_OP}: cuBLAS is not available on cuda:{}",
                self.ordinal
            ))
        })?;

        let lda = if ta == CUBLAS_OP_T { k } else { m };
        let ldb = if tb == CUBLAS_OP_T { n } else { k };
        let ldc = m;
        let stride_a = i64::from(m) * i64::from(k);
        let stride_b = i64::from(n) * i64::from(k);
        let stride_c = i64::from(m) * i64::from(n);
        let one = 1.0f32;
        let zero = 0.0f32;

        // Lock order: `stream` -> `cublas`, matching `cublas.rs`.
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let state = cublas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;

        let cur = async_rt::current_cuda_stream(self.ordinal);
        let cur_raw = cur.raw_handle();
        let launch_stream = if !cur.is_default() && !cur_raw.is_null() {
            cur_raw
        } else {
            *stream_guard
        };
        let is_capturing = cur.is_capturing();

        if let Some(set_stream) = state.lib.symbols.cublas_set_stream {
            // SAFETY: Valid cuBLAS handle and live stream on bound context.
            let st_stream = unsafe { set_stream(state.handle, launch_stream) };
            cublas_check(st_stream, "cublasSetStream_v2")?;
        } else if !is_capturing {
            // SAFETY: `launch_stream` is valid on the bound context; drain before stream-0 cuBLAS.
            let pre_sync =
                unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
            cu_check(pre_sync, "cuStreamSynchronize")?;
        }

        let syms = state.lib.symbols;
        let calls = if let Some(sgemm_sb) = syms.cublas_sgemm_strided_batched {
            // SAFETY: Valid cuBLAS handle on bound context; all batched bounds validated above.
            let status = unsafe {
                sgemm_sb(
                    state.handle,
                    ta,
                    tb,
                    m,
                    n,
                    k,
                    &one,
                    a_ptr as *const f32,
                    lda,
                    stride_a,
                    b_ptr as *const f32,
                    ldb,
                    stride_b,
                    &zero,
                    c_ptr as *mut f32,
                    ldc,
                    stride_c,
                    batch,
                )
            };
            cublas_check(status, "cublasSgemmStridedBatched")?;
            1
        } else {
            let batch_u = usize::try_from(batch).map_err(|_| {
                FireError::InvalidArgument(format!("{MUON_OP}: negative batch {batch}"))
            })?;
            let sa_bytes = usize::try_from(stride_a)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{MUON_OP}: stride_a byte overflow"))
                })?;
            let sb_bytes = usize::try_from(stride_b)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{MUON_OP}: stride_b byte overflow"))
                })?;
            let sc_bytes = usize::try_from(stride_c)
                .ok()
                .and_then(|v| v.checked_mul(4))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{MUON_OP}: stride_c byte overflow"))
                })?;
            for bi in 0..batch_u {
                let a_bi = checked_ptr_add(a_ptr, bi * sa_bytes, "sgemm.A")?;
                let b_bi = checked_ptr_add(b_ptr, bi * sb_bytes, "sgemm.B")?;
                let c_bi = checked_ptr_add(c_ptr, bi * sc_bytes, "sgemm.C")?;
                // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                let status = unsafe {
                    (syms.cublas_sgemm)(
                        state.handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        &one,
                        a_bi as *const f32,
                        lda,
                        b_bi as *const f32,
                        ldb,
                        &zero,
                        c_bi as *mut f32,
                        ldc,
                    )
                };
                cublas_check(status, "cublasSgemm_v2")?;
            }
            batch_u
        };

        if is_capturing {
            Ok(calls)
        } else if syms.cublas_set_stream.is_some() {
            if cur.is_default() {
                Ok(calls)
            } else {
                // SAFETY: Non-default user stream synchronizes before releasing locks.
                let post_sync =
                    unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
                cu_check(post_sync, "cuStreamSynchronize")?;
                Ok(calls)
            }
        } else {
            // SAFETY: cuBLAS executed on stream 0; synchronize context before releasing locks.
            let post_sync = unsafe { (self.handle.driver.symbols.cu_ctx_synchronize)() };
            cu_check(post_sync, "cuCtxSynchronize")?;
            Ok(calls)
        }
    }

    fn launch_muon_pack_half(&self, src_ptr: u64, dst_ptr: u64, n: usize) -> FireResult<usize> {
        if n == 0 {
            return Ok(0);
        }
        if n.is_multiple_of(4) && src_ptr.is_multiple_of(16) && dst_ptr.is_multiple_of(8) {
            let n4 = n >> 2;
            let mut src = src_ptr;
            let mut dst = dst_ptr;
            let mut n4_i32 = checked_i32(n4, "pack_half_vec4.n4")?;
            let grid = grid_1d_unclamped(n4, MUON_OP)?;
            let mut args = [arg_ptr(&mut src), arg_ptr(&mut dst), arg_ptr(&mut n4_i32)];
            // SAFETY: `src` is 16-byte aligned and `dst` is 8-byte aligned within validated `work`
            // bounds; arguments match `fire_cuda_muon_pack_half_vec4`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_pack_half_vec4",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let mut src = src_ptr;
            let mut dst = dst_ptr;
            let mut n_i32 = checked_i32(n, "pack_half.n")?;
            let grid = grid_1d_unclamped(n, MUON_OP)?;
            let mut args = [arg_ptr(&mut src), arg_ptr(&mut dst), arg_ptr(&mut n_i32)];
            // SAFETY: `src` and `dst` are within validated `work` bounds; arguments match
            // `fire_cuda_muon_pack_half`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_pack_half",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }
        Ok(1)
    }

    fn launch_muon_norms_of(
        &self,
        x_ptr: u64,
        parts_ptr: u64,
        norms_ptr: u64,
        batch: usize,
        n: usize,
    ) -> FireResult<usize> {
        let chunks = if n < 4096 { 1 } else { (n / 256).min(256) };
        let chunks_u32 = checked_u32(chunks, MUON_OP, "partial_norm.chunks")?;
        let batch_u32 = checked_u32(batch, MUON_OP, "partial_norm.batch")?;
        let mut x = x_ptr;
        let mut parts = parts_ptr;
        let mut n_i32 = checked_i32(n, "partial_norm.n")?;
        let mut partial_args = [arg_ptr(&mut x), arg_ptr(&mut parts), arg_ptr(&mut n_i32)];
        // SAFETY: `x` holds `batch * n` floats and `parts` holds at least `batch * chunks` floats
        // inside validated `work`; arguments match `fire_cuda_muon_partial_norm`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_partial_norm",
                CUDA_MUON_OPT_SRC,
                &[],
                [chunks_u32, batch_u32, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut partial_args,
            )?;
        }

        let mut parts2 = parts_ptr;
        let mut norms = norms_ptr;
        let mut chunks_i32 = checked_i32(chunks, "finish_norm.chunks")?;
        let mut finish_args = [
            arg_ptr(&mut parts2),
            arg_ptr(&mut norms),
            arg_ptr(&mut chunks_i32),
        ];
        // SAFETY: `parts2` and `norms` reside within validated `work`; arguments match
        // `fire_cuda_muon_finish_norm`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_finish_norm",
                CUDA_MUON_OPT_SRC,
                &[],
                [batch_u32, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut finish_args,
            )?;
        }
        Ok(2)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_muon_polynomial(
        &self,
        m_ptr: u64,
        g_ptr: u64,
        d_i32: i32,
        a: f32,
        b: f32,
        c: f32,
        acc_out_ptr: u64,
        sm_out_ptr: u64,
        write_m: i32,
        small_blocks: u32,
    ) -> FireResult<usize> {
        let mut m = m_ptr;
        let mut g = g_ptr;
        let mut d = d_i32;
        let mut a_v = a;
        let mut b_v = b;
        let mut c_v = c;
        let mut acc_out = acc_out_ptr;
        let mut sm_out = sm_out_ptr;
        let mut wm = write_m;
        let mut args = [
            arg_ptr(&mut m),
            arg_ptr(&mut g),
            arg_ptr(&mut d),
            arg_ptr(&mut a_v),
            arg_ptr(&mut b_v),
            arg_ptr(&mut c_v),
            arg_ptr(&mut acc_out),
            arg_ptr(&mut sm_out),
            arg_ptr(&mut wm),
        ];
        // SAFETY: All non-zero device pointers reside within validated `work` bounds and cover
        // `small = small_blocks * 256` elements; arguments match `fire_cuda_muon_polynomial`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_polynomial",
                CUDA_MUON_OPT_SRC,
                &[],
                [small_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(1)
    }

    fn launch_muon_residual(
        &self,
        y_ptr: u64,
        x_ptr: u64,
        a: f32,
        sx_out_ptr: u64,
        size_blocks: u32,
    ) -> FireResult<usize> {
        let mut y = y_ptr;
        let mut x = x_ptr;
        let mut a_v = a;
        let mut sx_out = sx_out_ptr;
        let mut args = [
            arg_ptr(&mut y),
            arg_ptr(&mut x),
            arg_ptr(&mut a_v),
            arg_ptr(&mut sx_out),
        ];
        // SAFETY: `y`, `x`, and optional `sx_out` reside within validated `work` bounds and cover
        // `size = size_blocks * 256` elements; arguments match `fire_cuda_muon_residual`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_residual",
                CUDA_MUON_OPT_SRC,
                &[],
                [size_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(1)
    }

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
        let mat_elems_i32 = checked_i32(mat_elems, "mat_elems")?;
        let _size_i32 = checked_i32(size, "size")?;
        let _small_i32 = checked_i32(small, "small")?;
        let batch_i32 = checked_i32(batch, "batch")?;
        let batch_rows_u32 = checked_u32(batch_rows, MUON_OP, "batch*rows")?;
        let batch_l_u32 = checked_u32(batch_l, MUON_OP, "batch*l")?;
        let batch_u32 = checked_u32(batch, MUON_OP, "batch")?;
        let size_blocks = checked_u32(size / (BLOCK_1D as usize), MUON_OP, "size_blocks")?;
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

        // Nesterov momentum update and row-norm accumulation.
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

        launches += self.launch_muon_norms_of(x_ptr, y_ptr, norms_ptr, batch, mat_elems)?;

        // Row equilibration.
        {
            let mut x_arg = x_ptr;
            let mut sums_arg = sums_ptr;
            let mut norms_arg = norms_ptr;
            let mut rows_arg = rows_i32;
            let mut cols_arg = cols_i32;
            let mut args = [
                arg_ptr(&mut x_arg),
                arg_ptr(&mut sums_arg),
                arg_ptr(&mut norms_arg),
                arg_ptr(&mut rows_arg),
                arg_ptr(&mut cols_arg),
            ];
            // SAFETY: `x`, `sums`, and `norms` reside within validated `work` bounds; arguments
            // match `fire_cuda_muon_equilibrate`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_equilibrate",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    [size_blocks, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            launches += 1;
        }

        launches += self.launch_muon_norms_of(x_ptr, y_ptr, norms_ptr, batch, mat_elems)?;

        // Matrix normalization (and initial FP16 pack into `sx` when TC is enabled).
        {
            let mut x_arg = x_ptr;
            let mut norms_arg = norms_ptr;
            let mut n_arg = mat_elems_i32;
            let mut sx_arg = if tc { sx_ptr } else { 0u64 };
            let mut args = [
                arg_ptr(&mut x_arg),
                arg_ptr(&mut norms_arg),
                arg_ptr(&mut n_arg),
                arg_ptr(&mut sx_arg),
            ];
            // SAFETY: `x`, `norms`, and optional `sx` reside within validated `work` bounds;
            // arguments match `fire_cuda_muon_normalize`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_normalize",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    [size_blocks, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            launches += 1;
        }

        let (ta_gram, tb_gram) = if p.rows <= p.cols {
            (CUBLAS_OP_T, CUBLAS_OP_N)
        } else {
            (CUBLAS_OP_N, CUBLAS_OP_T)
        };

        // Chunked Newton-Schulz orthogonalization loop.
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
                    launches += self.launch_muon_pack_half(x_ptr, sx_ptr, size)?;
                }
                launches += self.muon_tc_gemm_col_major(
                    sx_ptr, sx_ptr, g_ptr, d_i32, d_i32, l_i32, ta_gram, tb_gram, batch_i32,
                )?;
            } else {
                launches += self.muon_sgemm_strided_col_major(
                    x_ptr, x_ptr, g_ptr, d_i32, d_i32, l_i32, ta_gram, tb_gram, batch_i32,
                )?;
            }

            let mut transform_ptr = 0u64;
            for j in start..end {
                if tc {
                    let sg_ptr = if s2_ptr != 0 { s2_ptr } else { sm_ptr };
                    launches += self.launch_muon_pack_half(g_ptr, sg_ptr, small)?;
                    launches += self.muon_tc_gemm_col_major(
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
                    launches += self.muon_sgemm_strided_col_major(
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
                launches += self.launch_muon_polynomial(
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
                        launches += self.muon_tc_gemm_col_major(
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
                        launches += self.launch_muon_pack_half(tmp_ptr, s2_ptr, small)?;
                        launches += self.muon_tc_gemm_col_major(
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
                        launches += self.launch_muon_pack_half(acc_ptr, s2_ptr, small)?;
                        launches += self.muon_tc_gemm_col_major(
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
                        launches += self.muon_sgemm_strided_col_major(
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
                        launches += self.muon_sgemm_strided_col_major(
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
                        launches += self.muon_sgemm_strided_col_major(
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
                    launches += self.launch_muon_pack_half(transform_ptr, sm_ptr, small)?;
                }
                if p.rows <= p.cols {
                    launches += self.muon_tc_gemm_col_major(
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
                    launches += self.muon_tc_gemm_col_major(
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
                launches += self.muon_sgemm_strided_col_major(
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
                launches += self.muon_sgemm_strided_col_major(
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
                launches += self.launch_muon_residual(
                    y_ptr,
                    x_ptr,
                    p.coeffs[start][0],
                    res_sx_out,
                    size_blocks,
                )?;
            }
            std::mem::swap(&mut x_ptr, &mut y_ptr);
        }

        // Epilogue: re-normalize, track second moment along long axis, and apply cautious decay.
        launches += self.launch_muon_norms_of(x_ptr, y_ptr, norms_ptr, batch, mat_elems)?;

        let wide_i32 = i32::from(wide);
        {
            let mut x_arg = x_ptr;
            let mut sums_arg = sums_ptr;
            let mut norms_arg = norms_ptr;
            let mut d_arg = d_i32;
            let mut l_arg = l_i32;
            let mut wide_arg = wide_i32;
            let mut args = [
                arg_ptr(&mut x_arg),
                arg_ptr(&mut sums_arg),
                arg_ptr(&mut norms_arg),
                arg_ptr(&mut d_arg),
                arg_ptr(&mut l_arg),
                arg_ptr(&mut wide_arg),
            ];
            // SAFETY: `x`, `sums`, and `norms` reside within validated `work` bounds; arguments
            // match `fire_cuda_muon_energy`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_energy",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    [batch_l_u32, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            launches += 1;
        }

        {
            let mut sums_arg = sums_ptr;
            let mut v_arg = var_ptr;
            let mut beta_arg = p.beta;
            let mut d_arg = d_i32;
            let mut l_arg = l_i32;
            let mut args = [
                arg_ptr(&mut sums_arg),
                arg_ptr(&mut v_arg),
                arg_ptr(&mut beta_arg),
                arg_ptr(&mut d_arg),
                arg_ptr(&mut l_arg),
            ];
            // SAFETY: `sums` resides within `work` and `v` points to validated `var` slice;
            // arguments match `fire_cuda_muon_variance`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_variance",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    [batch_u32, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            launches += 1;
        }

        {
            let mut p_arg = weights_ptr;
            let mut x_arg = x_ptr;
            let mut f_arg = sums_ptr;
            let mut norms_arg = norms_ptr;
            let mut d_arg = d_i32;
            let mut l_arg = l_i32;
            let mut wide_arg = wide_i32;
            let mut lr_arg = p.lr;
            let mut wd_arg = p.wd;
            let mut args = [
                arg_ptr(&mut p_arg),
                arg_ptr(&mut x_arg),
                arg_ptr(&mut f_arg),
                arg_ptr(&mut norms_arg),
                arg_ptr(&mut d_arg),
                arg_ptr(&mut l_arg),
                arg_ptr(&mut wide_arg),
                arg_ptr(&mut lr_arg),
                arg_ptr(&mut wd_arg),
            ];
            // SAFETY: `p` points to validated `weights` slice and `x`/`f`/`norms` reside within
            // validated `work` bounds; arguments match `fire_cuda_muon_update`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_muon_update",
                    CUDA_MUON_OPT_SRC,
                    &[],
                    [size_blocks, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
            launches += 1;
        }

        Ok(launches)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_char;
    use std::mem::{align_of, size_of};
    use std::ptr;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use crate::cuda::driver::{
        CuDevicePtr, CuResult, CuStream, CublasHandle, CublasSymbols, LoadedCublas,
        LoadedCudaDriver, CUDA_SUCCESS,
    };
    use crate::cuda::nvrtc::{
        NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS,
    };
    use crate::cuda::pool::mock_vram::mock_runtime_symbols;

    const MUON_KERNEL_NAMES: [&str; 12] = [
        "fire_cuda_muon_nesterov",
        "fire_cuda_muon_partial_norm",
        "fire_cuda_muon_finish_norm",
        "fire_cuda_muon_equilibrate",
        "fire_cuda_muon_normalize",
        "fire_cuda_muon_polynomial",
        "fire_cuda_muon_residual",
        "fire_cuda_muon_energy",
        "fire_cuda_muon_variance",
        "fire_cuda_muon_update",
        "fire_cuda_muon_pack_half",
        "fire_cuda_muon_pack_half_vec4",
    ];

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
            || a_type != CUDA_R_16F
            || b_type != CUDA_R_16F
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
