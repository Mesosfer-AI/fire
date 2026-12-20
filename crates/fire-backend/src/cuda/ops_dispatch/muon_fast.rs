//! Fast CUDA Muon optimizer kernels (pre-loop scale prep and vectorized equilibrate/normalize/pack,
//! BF16/FP16 Polar Express kernels, coalesced post-loop axis reduction, NorMuon variance update,
//! and vectorized cautious weight update) plus single-lock-hold [`MuonLoopSession`].

use std::ffi::{c_int, c_uint, c_void};
use std::ptr;
use std::sync::atomic::Ordering;
use std::sync::{MutexGuard, OnceLock};

use fire_types::{FireError, FireResult};

use super::{arg_ptr, grid_1d_unclamped, BLOCK_1D};
use crate::cuda::async_rt;
use crate::cuda::driver::{
    cu_check, cublas_check, CuFunction, CuStream, CublasOperation, CublasStatus,
    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_OP_T,
    CUBLAS_STATUS_SUCCESS, CUDA_R_16BF, CUDA_R_16F, CUDA_R_32F,
};
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::{soft_fp16_requested, CublasState, CudaContext};

pub(super) const MUON_OP: &str = "CudaContext::launch_muon_f32_step";

pub(super) const EX_ATTEMPTS: [(c_int, c_int); 4] = [
    (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
    (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
    (CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
    (CUDA_R_32F, CUBLAS_GEMM_DEFAULT),
];

#[inline]
pub(super) fn checked_i32(val: usize, name: &str) -> FireResult<i32> {
    i32::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{MUON_OP}: {name} ({val}) overflows i32")))
}

#[inline]
pub(super) fn checked_ptr_add(base: u64, byte_off: usize, label: &str) -> FireResult<u64> {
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

#[inline]
fn col_major_layout(
    m: i32,
    n: i32,
    k: i32,
    ta: CublasOperation,
    tb: CublasOperation,
) -> (i32, i32, i64, i64, i64) {
    let lda = if ta == CUBLAS_OP_T { k } else { m };
    let ldb = if tb == CUBLAS_OP_T { n } else { k };
    (
        lda,
        ldb,
        i64::from(m) * i64::from(k),
        i64::from(n) * i64::from(k),
        i64::from(m) * i64::from(n),
    )
}

#[inline]
fn checked_stride_bytes(stride: i64, elem_bytes: usize, label: &str) -> FireResult<usize> {
    usize::try_from(stride)
        .ok()
        .and_then(|v| v.checked_mul(elem_bytes))
        .ok_or_else(|| FireError::InvalidArgument(format!("{MUON_OP}: {label} byte overflow")))
}

/// Returns `true` when Tensor Core Muon steps should use native BF16 (`sm_80+` and supported).
#[inline]
pub(crate) fn use_bf16_tc(ctx: &CudaContext, tc: bool) -> bool {
    tc && ctx.compute_capability().0 >= 8 && !ctx.bf16_gemm_ex_unsupported.load(Ordering::Relaxed)
}

/// Standalone NVRTC CUDA C++ source for fast Muon pre-loop, Polar Express, and post-loop kernels.
pub(super) const CUDA_MUON_FAST_SRC: &str = concat!(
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

__device__ __forceinline__ unsigned short muon_f32_to_bf16_rn(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    return fire_f32_to_bf16(v);
#endif
}

__device__ __forceinline__ unsigned short muon_pack_elem16(float v, int is_bf16) {
    return (is_bf16 != 0) ? muon_f32_to_bf16_rn(v) : muon_f32_to_f16_rn(v);
}

__device__ __forceinline__ float muon_cautious_step(
    float pv, float xv, float sv, float lr, float lr_wd
) {
    float g = __fmul_rn(xv, sv);
    float decay = __fmul_rn(__fmul_rn(lr_wd, pv), (float)(g * pv >= 0.0f));
    return pv - (__fmul_rn(lr, g) + decay);
}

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

extern "C" __global__ void fire_cuda_muon_prep_scales(
    float* sums, float* norms, int rows
) {
    int b = (int)blockIdx.x;
    int base = b * rows;
    float tot = 0.0f;
    for (int r = (int)threadIdx.x; r < rows; r += 256) {
        tot += sums[base + r];
    }
    tot = muon_sum_block(tot);
    __shared__ float s_target;
    if (threadIdx.x == 0) {
        s_target = sqrtf(tot) / sqrtf((float)rows);
    }
    __syncthreads();
    float target = s_target;

    float eq_tot = 0.0f;
    for (int r = (int)threadIdx.x; r < rows; r += 256) {
        float sr = sums[base + r];
        float rms_r = sqrtf(sr);
        float eq = target / fmaxf(rms_r, 1e-6f);
        sums[base + r] = eq;
        float eq_rms = __fmul_rn(eq, rms_r);
        eq_tot += __fmul_rn(eq_rms, eq_rms);
    }
    __syncthreads();
    eq_tot = muon_sum_block(eq_tot);
    if (threadIdx.x == 0) {
        norms[b] = __fmul_rn(sqrtf(eq_tot), 1.01f) + 1e-6f;
    }
}

extern "C" __global__ void fire_cuda_muon_eq_norm_pack(
    float* x, const float* sums, const float* norms, unsigned short* sx,
    int rows, int cols, int is_bf16
) {
    int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int cols4 = cols >> 2;
    int row = i4 / cols4;
    int b = row / rows;
    float eq = sums[row];
    float denom = norms[b];
    MuonFloat4 v = ((const MuonFloat4*)x)[i4];
    MuonFloat4 out;
    out.x = (v.x * eq) / denom;
    out.y = (v.y * eq) / denom;
    out.z = (v.z * eq) / denom;
    out.w = (v.w * eq) / denom;
    ((MuonFloat4*)x)[i4] = out;
    if (sx != 0) {
        MuonHalf4 h;
        h.x = muon_pack_elem16(out.x, is_bf16);
        h.y = muon_pack_elem16(out.y, is_bf16);
        h.z = muon_pack_elem16(out.z, is_bf16);
        h.w = muon_pack_elem16(out.w, is_bf16);
        ((MuonHalf4*)sx)[i4] = h;
    }
}

extern "C" __global__ void fire_cuda_muon_pack_16(
    const float* src, unsigned short* dst, int n4, int is_bf16
) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n4) {
        MuonFloat4 v = ((const MuonFloat4*)src)[i];
        MuonHalf4 out;
        out.x = muon_pack_elem16(v.x, is_bf16);
        out.y = muon_pack_elem16(v.y, is_bf16);
        out.z = muon_pack_elem16(v.z, is_bf16);
        out.w = muon_pack_elem16(v.w, is_bf16);
        ((MuonHalf4*)dst)[i] = out;
    }
}

extern "C" __global__ void fire_cuda_muon_poly_16(
    float* m, const float* g, int d, float a, float b, float c,
    float* acc, unsigned short* sm, int write_m, int is_bf16
) {
    int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    float val = (__fmul_rn(c, m[i]) + __fmul_rn(b, g[i]))
        + ((i % d == (i / d) % d) ? a : 0.0f);
    if (write_m != 0) m[i] = val;
    if (acc != 0) acc[i] = val;
    if (sm != 0) sm[i] = muon_pack_elem16(val, is_bf16);
}

extern "C" __global__ void fire_cuda_muon_residual_16(
    float* y, const float* x, float a, unsigned short* sx, int is_bf16
) {
    int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    MuonFloat4 yv = ((const MuonFloat4*)y)[i4];
    MuonFloat4 xv = ((const MuonFloat4*)x)[i4];
    MuonFloat4 out;
    out.x = yv.x + __fmul_rn(a, xv.x);
    out.y = yv.y + __fmul_rn(a, xv.y);
    out.z = yv.z + __fmul_rn(a, xv.z);
    out.w = yv.w + __fmul_rn(a, xv.w);
    ((MuonFloat4*)y)[i4] = out;
    if (sx != 0) {
        MuonHalf4 h;
        h.x = muon_pack_elem16(out.x, is_bf16);
        h.y = muon_pack_elem16(out.y, is_bf16);
        h.z = muon_pack_elem16(out.z, is_bf16);
        h.w = muon_pack_elem16(out.w, is_bf16);
        ((MuonHalf4*)sx)[i4] = h;
    }
}

extern "C" __global__ void fire_cuda_muon_axis_sq(
    const float* x, float* sums, int rows, int cols, int wide
) {
    __shared__ float sh[8][32];
    if (wide != 0) {
        int tx = (int)threadIdx.x;
        int ty = (int)threadIdx.y;
        int col = (int)blockIdx.x * 32 + tx;
        int b = (int)blockIdx.y;
        long long base = (long long)b * (long long)rows * (long long)cols + (long long)col;
        float s = 0.0f;
        for (int r = ty; r < rows; r += 8) {
            float v = x[base + (long long)r * (long long)cols];
            s += __fmul_rn(v, v);
        }
        sh[ty][tx] = s;
        __syncthreads();
        if (ty < 4) sh[ty][tx] += sh[ty + 4][tx];
        __syncthreads();
        if (ty < 2) sh[ty][tx] += sh[ty + 2][tx];
        __syncthreads();
        if (ty == 0) {
            sums[(long long)b * (long long)cols + (long long)col] = sh[0][tx] + sh[1][tx];
        }
    } else {
        int row = (int)blockIdx.x;
        int cols4 = cols >> 2;
        const MuonFloat4* row_ptr = ((const MuonFloat4*)x) + (long long)row * (long long)cols4;
        float s = 0.0f;
        for (int j4 = (int)threadIdx.x; j4 < cols4; j4 += 256) {
            MuonFloat4 v = row_ptr[j4];
            s += __fmul_rn(v.x, v.x) + __fmul_rn(v.y, v.y)
                + __fmul_rn(v.z, v.z) + __fmul_rn(v.w, v.w);
        }
        s = muon_sum_block(s);
        if (threadIdx.x == 0) sums[row] = s;
    }
}

extern "C" __global__ void fire_cuda_muon_norm_var(
    float* sums, float* var, int d, int l, float beta2
) {
    int base = (int)blockIdx.x * l;
    float raw_tot = 0.0f;
    for (int i = (int)threadIdx.x; i < l; i += 256) {
        raw_tot += sums[base + i];
    }
    raw_tot = muon_sum_block(raw_tot);
    __shared__ float s_norm_b;
    __shared__ float s_scale_mean;
    if (threadIdx.x == 0) {
        float nb = sqrtf((float)d) / fmaxf(sqrtf(raw_tot), 1e-6f);
        s_norm_b = nb;
        s_scale_mean = __fmul_rn(nb, nb) / (float)d;
    }
    __syncthreads();
    float norm_b = s_norm_b;
    float scale_mean = s_scale_mean;

    float before = 0.0f;
    float after = 0.0f;
    for (int i = (int)threadIdx.x; i < l; i += 256) {
        int j = base + i;
        float mean = __fmul_rn(sums[j], scale_mean);
        float vj = var[j];
        vj += (1.0f - beta2) * (mean - vj);
        var[j] = vj;
        float step = rsqrtf(fmaxf(vj, 1e-10f));
        float mean_d = __fmul_rn(mean, (float)d);
        before += mean_d;
        after += __fmul_rn(mean_d, __fmul_rn(step, step));
        sums[j] = step;
    }
    __syncthreads();
    before = muon_sum_block(before);
    __syncthreads();
    after = muon_sum_block(after);
    __shared__ float s_ratio;
    if (threadIdx.x == 0) {
        s_ratio = sqrtf(before) / fmaxf(sqrtf(after), 1e-10f);
    }
    __syncthreads();
    float scale = __fmul_rn(s_ratio, norm_b);
    for (int i = (int)threadIdx.x; i < l; i += 256) {
        sums[base + i] = __fmul_rn(sums[base + i], scale);
    }
}

extern "C" __global__ void fire_cuda_muon_update_vec4(
    float* p, const float* x, const float* scales,
    int rows, int cols, int wide, float lr, float wd
) {
    int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    int cols4 = cols >> 2;
    int row = i4 / cols4;
    MuonFloat4 f;
    if (wide != 0) {
        int col4 = i4 - row * cols4;
        int b = row / rows;
        f = ((const MuonFloat4*)scales)[b * cols4 + col4];
    } else {
        float s = scales[row];
        f.x = s;
        f.y = s;
        f.z = s;
        f.w = s;
    }
    MuonFloat4 pv = ((const MuonFloat4*)p)[i4];
    MuonFloat4 xv = ((const MuonFloat4*)x)[i4];
    float lr_wd = lr * wd;
    MuonFloat4 out;
    out.x = muon_cautious_step(pv.x, xv.x, f.x, lr, lr_wd);
    out.y = muon_cautious_step(pv.y, xv.y, f.y, lr, lr_wd);
    out.z = muon_cautious_step(pv.z, xv.z, f.z, lr, lr_wd);
    out.w = muon_cautious_step(pv.w, xv.w, f.w, lr, lr_wd);
    ((MuonFloat4*)p)[i4] = out;
}
"#
);

/// Holds `handle.stream` and `cublas` locks continuously across the Polar Express loop, avoiding
/// per-GEMM lock churn, repeated `cuCtxSetCurrent`, and redundant `cublasSetStream_v2` calls.
pub(super) struct MuonLoopSession<'a> {
    ctx: &'a CudaContext,
    // Drop order is declaration order: release `cublas` before `_stream_guard`.
    cublas: MutexGuard<'a, CublasState>,
    _stream_guard: MutexGuard<'a, CuStream>,
    _cur_stream: async_rt::CudaStream,
    launch_stream: CuStream,
    is_capturing: bool,
    is_default_stream: bool,
    use_bf16: bool,
    finished: bool,
    tc_mode: Option<(c_int, c_int)>,
    fn_pack_16: Option<CuFunction>,
    fn_poly_16: CuFunction,
    fn_residual_16: Option<CuFunction>,
}

enum TcGemmOutcome {
    Ok(usize),
    Bf16Unsupported,
}

impl<'a> MuonLoopSession<'a> {
    pub(super) fn enter(
        ctx: &'a CudaContext,
        tc: bool,
        use_bf16: bool,
        need_residual: bool,
    ) -> FireResult<Self> {
        let cublas_mutex = ctx.cublas.as_ref().ok_or_else(|| {
            FireError::BackendUnavailable(format!(
                "{MUON_OP}: cuBLAS is not available on cuda:{}",
                ctx.ordinal
            ))
        })?;

        // Lock order: `stream` -> (`modules` -> `ptx_cache`, then drop) -> `cublas`.
        // Holding `stream_guard` continuously prevents `clear_kernel_cache` from unloading
        // any resolved `CUmodule` while raw `cuLaunchKernel` runs inside this session.
        let stream_guard = ctx.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        ctx.handle.bind_context()?;

        let arch_opt = use_bf16.then(|| ctx.nvrtc_compute_arch_flag((8, 0)));
        let arch_slice: [&str; 1];
        let opts: &[&str] = if let Some(ref flag) = arch_opt {
            arch_slice = [flag.as_str()];
            &arch_slice
        } else {
            &[]
        };
        let fn_poly_16 =
            ctx.resolve_muon_kernel_locked("fire_cuda_muon_poly_16", CUDA_MUON_FAST_SRC, opts)?;
        let fn_pack_16 = if tc {
            Some(ctx.resolve_muon_kernel_locked(
                "fire_cuda_muon_pack_16",
                CUDA_MUON_FAST_SRC,
                opts,
            )?)
        } else {
            None
        };
        let fn_residual_16 = if need_residual {
            Some(ctx.resolve_muon_kernel_locked(
                "fire_cuda_muon_residual_16",
                CUDA_MUON_FAST_SRC,
                opts,
            )?)
        } else {
            None
        };

        let mut cublas = cublas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        let cur = async_rt::current_cuda_stream(ctx.ordinal);
        let cur_raw = cur.raw_handle();
        let is_default_stream = cur.is_default() || cur_raw.is_null();
        let launch_stream = if is_default_stream {
            *stream_guard
        } else {
            cur_raw
        };
        let stream_id = if is_default_stream {
            0
        } else {
            cur.stream_id()
        };
        let is_capturing = cur.is_capturing();
        cublas.ensure_stream(*stream_guard, stream_id, launch_stream, is_capturing)?;

        Ok(Self {
            ctx,
            cublas,
            _stream_guard: stream_guard,
            _cur_stream: cur,
            launch_stream,
            is_capturing,
            is_default_stream,
            use_bf16,
            finished: false,
            tc_mode: None,
            fn_pack_16,
            fn_poly_16,
            fn_residual_16,
        })
    }

    unsafe fn launch_raw(
        &self,
        func: CuFunction,
        grid: [u32; 3],
        block: [u32; 3],
        args: &mut [*mut c_void],
    ) -> FireResult<usize> {
        let params_ptr = if args.is_empty() {
            ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        // SAFETY: Context is bound, `_stream_guard` keeps all cached `CUmodule`s alive,
        // `launch_stream` is live for this session, and caller guarantees `args` matches ABI.
        let res = unsafe {
            (self.ctx.handle.driver.symbols.cu_launch_kernel)(
                func,
                grid[0] as c_uint,
                grid[1] as c_uint,
                grid[2] as c_uint,
                block[0] as c_uint,
                block[1] as c_uint,
                block[2] as c_uint,
                0,
                self.launch_stream,
                params_ptr,
                ptr::null_mut(),
            )
        };
        cu_check(res, "cuLaunchKernel")?;
        Ok(1)
    }

    fn sync_stream0_boundary(&self, post: bool) -> FireResult<()> {
        if self.cublas.lib.symbols.cublas_set_stream.is_none()
            && !self.is_capturing
            && !self.is_default_stream
        {
            if post {
                // SAFETY: Stream-0 cuBLAS ran on bound context; sync before next stream kernel.
                let st = unsafe { (self.ctx.handle.driver.symbols.cu_ctx_synchronize)() };
                cu_check(st, "cuCtxSynchronize")?;
            } else {
                // SAFETY: `launch_stream` is live on bound context; drain before stream-0 cuBLAS.
                let st = unsafe {
                    (self.ctx.handle.driver.symbols.cu_stream_synchronize)(self.launch_stream)
                };
                cu_check(st, "cuStreamSynchronize")?;
            }
        }
        Ok(())
    }

    pub(super) fn pack_16(&self, src_ptr: u64, dst_ptr: u64, n: usize) -> FireResult<usize> {
        if n == 0 {
            return Ok(0);
        }
        let func = self.fn_pack_16.ok_or_else(|| {
            FireError::BackendError(format!("{MUON_OP}: fire_cuda_muon_pack_16 not resolved"))
        })?;
        let n4 = n >> 2;
        let (mut src, mut dst) = (src_ptr, dst_ptr);
        let mut n4_i32 = checked_i32(n4, "pack_16.n4")?;
        let mut bf16 = i32::from(self.use_bf16);
        let grid = grid_1d_unclamped(n4, MUON_OP)?;
        let mut args = [
            arg_ptr(&mut src),
            arg_ptr(&mut dst),
            arg_ptr(&mut n4_i32),
            arg_ptr(&mut bf16),
        ];
        // SAFETY: `src` is 16B aligned and `dst` is 8B aligned in validated `work`.
        unsafe { self.launch_raw(func, grid, [BLOCK_1D, 1, 1], &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn poly_16(
        &self,
        m_ptr: u64,
        g_ptr: u64,
        d_i32: i32,
        a: f32,
        b: f32,
        c: f32,
        acc_ptr: u64,
        sm_ptr: u64,
        write_m: i32,
        small_blocks: u32,
    ) -> FireResult<usize> {
        let (mut m, mut g, mut d) = (m_ptr, g_ptr, d_i32);
        let (mut a_v, mut b_v, mut c_v) = (a, b, c);
        let (mut acc, mut sm, mut wm) = (acc_ptr, sm_ptr, write_m);
        let mut bf16 = i32::from(self.use_bf16);
        let mut args = [
            arg_ptr(&mut m),
            arg_ptr(&mut g),
            arg_ptr(&mut d),
            arg_ptr(&mut a_v),
            arg_ptr(&mut b_v),
            arg_ptr(&mut c_v),
            arg_ptr(&mut acc),
            arg_ptr(&mut sm),
            arg_ptr(&mut wm),
            arg_ptr(&mut bf16),
        ];
        // SAFETY: Non-zero device pointers lie within validated `work` bounds.
        unsafe {
            self.launch_raw(
                self.fn_poly_16,
                [small_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                &mut args,
            )
        }
    }

    pub(super) fn residual_16(
        &self,
        y_ptr: u64,
        x_ptr: u64,
        a: f32,
        sx_ptr: u64,
        size_vec4_blocks: u32,
    ) -> FireResult<usize> {
        let func = self.fn_residual_16.ok_or_else(|| {
            FireError::BackendError(format!(
                "{MUON_OP}: fire_cuda_muon_residual_16 not resolved"
            ))
        })?;
        let (mut y, mut x, mut a_v, mut sx) = (y_ptr, x_ptr, a, sx_ptr);
        let mut bf16 = i32::from(self.use_bf16);
        let mut args = [
            arg_ptr(&mut y),
            arg_ptr(&mut x),
            arg_ptr(&mut a_v),
            arg_ptr(&mut sx),
            arg_ptr(&mut bf16),
        ];
        // SAFETY: `y`/`x` are 16B aligned and optional `sx` is 8B aligned in validated `work`.
        unsafe { self.launch_raw(func, [size_vec4_blocks, 1, 1], [BLOCK_1D, 1, 1], &mut args) }
    }

    fn fail_tc_gemm(&self, op: &str, last_status: Option<CublasStatus>) -> FireResult<usize> {
        if self.use_bf16 && matches!(last_status, Some(8) | Some(15)) {
            self.ctx
                .bf16_gemm_ex_unsupported
                .store(true, Ordering::Relaxed);
        }
        if let Some(st) = last_status {
            return cublas_check(st, op).map(|()| 0);
        }
        Err(FireError::BackendError(format!("{MUON_OP}: {op} failed")))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_tc_with_bf16_fallback(
        &mut self,
        x_ptr: u64,
        sx_ptr: u64,
        c_ptr: u64,
        m: i32,
        n: i32,
        k: i32,
        ta: CublasOperation,
        tb: CublasOperation,
        batch: i32,
        size: usize,
    ) -> FireResult<usize> {
        match self.gemm_tc_inner(sx_ptr, sx_ptr, c_ptr, m, n, k, ta, tb, batch, true)? {
            TcGemmOutcome::Ok(calls) => Ok(calls),
            TcGemmOutcome::Bf16Unsupported => {
                let pack_calls = self.pack_16(x_ptr, sx_ptr, size)?;
                let retry_calls = self.gemm_tc(sx_ptr, sx_ptr, c_ptr, m, n, k, ta, tb, batch)?;
                Ok(pack_calls + retry_calls)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_tc(
        &mut self,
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
        match self.gemm_tc_inner(a_ptr, b_ptr, c_ptr, m, n, k, ta, tb, batch, false)? {
            TcGemmOutcome::Ok(calls) => Ok(calls),
            TcGemmOutcome::Bf16Unsupported => unreachable!("allow_bf16_fallback is false"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_tc_inner(
        &mut self,
        a_ptr: u64,
        b_ptr: u64,
        c_ptr: u64,
        m: i32,
        n: i32,
        k: i32,
        ta: CublasOperation,
        tb: CublasOperation,
        batch: i32,
        allow_bf16_fallback: bool,
    ) -> FireResult<TcGemmOutcome> {
        self.sync_stream0_boundary(false)?;
        let elem_type = if self.use_bf16 {
            CUDA_R_16BF
        } else {
            CUDA_R_16F
        };
        let (lda, ldb, stride_a, stride_b, stride_c) = col_major_layout(m, n, k, ta, tb);
        let (alpha, beta) = (1.0f32, 0.0f32);
        let alpha_ptr = (&alpha as *const f32).cast::<c_void>();
        let beta_ptr = (&beta as *const f32).cast::<c_void>();
        let syms = self.cublas.lib.symbols;
        let handle = self.cublas.handle;
        let cached_mode = self.tc_mode;
        let first_modes: &[(c_int, c_int)] = cached_mode.as_slice();

        let calls = if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
            let mut succeeded = false;
            let mut last_status: Option<CublasStatus> = None;
            let mut saw_bf16_unsupported = false;
            for &(compute_type, algo) in first_modes.iter().chain(EX_ATTEMPTS.iter()) {
                // SAFETY: Valid cuBLAS handle on bound context; device ranges validated by caller.
                let status = unsafe {
                    gemm_sb_ex(
                        handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha_ptr,
                        a_ptr as *const c_void,
                        elem_type,
                        lda,
                        stride_a,
                        b_ptr as *const c_void,
                        elem_type,
                        ldb,
                        stride_b,
                        beta_ptr,
                        c_ptr as *mut c_void,
                        CUDA_R_32F,
                        m,
                        stride_c,
                        batch,
                        compute_type,
                        algo,
                    )
                };
                if status == CUBLAS_STATUS_SUCCESS {
                    self.tc_mode = Some((compute_type, algo));
                    succeeded = true;
                    break;
                }
                if matches!(status, 8 | 15) {
                    saw_bf16_unsupported = true;
                }
                last_status = Some(status);
            }
            if !succeeded {
                if self.use_bf16 && saw_bf16_unsupported {
                    self.ctx
                        .bf16_gemm_ex_unsupported
                        .store(true, Ordering::Relaxed);
                    if allow_bf16_fallback {
                        self.use_bf16 = false;
                        self.tc_mode = None;
                        return Ok(TcGemmOutcome::Bf16Unsupported);
                    }
                }
                return self
                    .fail_tc_gemm("cublasGemmStridedBatchedEx", last_status)
                    .map(TcGemmOutcome::Ok);
            }
            1
        } else if let Some(gemm_ex) = syms.cublas_gemm_ex {
            let mut winning_mode: Option<(c_int, c_int)> = None;
            let mut last_status: Option<CublasStatus> = None;
            let mut saw_bf16_unsupported = false;
            for &(compute_type, algo) in first_modes.iter().chain(EX_ATTEMPTS.iter()) {
                // SAFETY: Valid cuBLAS handle and validated batch-0 pointers.
                let status = unsafe {
                    gemm_ex(
                        handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha_ptr,
                        a_ptr as *const c_void,
                        elem_type,
                        lda,
                        b_ptr as *const c_void,
                        elem_type,
                        ldb,
                        beta_ptr,
                        c_ptr as *mut c_void,
                        CUDA_R_32F,
                        m,
                        compute_type,
                        algo,
                    )
                };
                if status == CUBLAS_STATUS_SUCCESS {
                    winning_mode = Some((compute_type, algo));
                    self.tc_mode = winning_mode;
                    break;
                }
                if matches!(status, 8 | 15) {
                    saw_bf16_unsupported = true;
                }
                last_status = Some(status);
            }
            let Some((compute_type, algo)) = winning_mode else {
                if self.use_bf16 && saw_bf16_unsupported {
                    self.ctx
                        .bf16_gemm_ex_unsupported
                        .store(true, Ordering::Relaxed);
                    if allow_bf16_fallback {
                        self.use_bf16 = false;
                        self.tc_mode = None;
                        return Ok(TcGemmOutcome::Bf16Unsupported);
                    }
                }
                return self
                    .fail_tc_gemm("cublasGemmEx", last_status)
                    .map(TcGemmOutcome::Ok);
            };
            let batch_u = usize::try_from(batch).map_err(|_| {
                FireError::InvalidArgument(format!("{MUON_OP}: negative batch {batch}"))
            })?;
            let sa_bytes = checked_stride_bytes(stride_a, 2, "stride_a")?;
            let sb_bytes = checked_stride_bytes(stride_b, 2, "stride_b")?;
            let sc_bytes = checked_stride_bytes(stride_c, 4, "stride_c")?;
            for bi in 1..batch_u {
                let a_bi = checked_ptr_add(a_ptr, bi * sa_bytes, "tc_gemm.A")?;
                let b_bi = checked_ptr_add(b_ptr, bi * sb_bytes, "tc_gemm.B")?;
                let c_bi = checked_ptr_add(c_ptr, bi * sc_bytes, "tc_gemm.C")?;
                // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                let status = unsafe {
                    gemm_ex(
                        handle,
                        ta,
                        tb,
                        m,
                        n,
                        k,
                        alpha_ptr,
                        a_bi as *const c_void,
                        elem_type,
                        lda,
                        b_bi as *const c_void,
                        elem_type,
                        ldb,
                        beta_ptr,
                        c_bi as *mut c_void,
                        CUDA_R_32F,
                        m,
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

        self.sync_stream0_boundary(true)?;
        Ok(TcGemmOutcome::Ok(calls))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_f32(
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
        self.sync_stream0_boundary(false)?;
        let (lda, ldb, stride_a, stride_b, stride_c) = col_major_layout(m, n, k, ta, tb);
        let (one, zero) = (1.0f32, 0.0f32);
        let syms = self.cublas.lib.symbols;
        let handle = self.cublas.handle;

        let calls = if let Some(sgemm_sb) = syms.cublas_sgemm_strided_batched {
            // SAFETY: Valid cuBLAS handle on bound context; all batched bounds validated above.
            let status = unsafe {
                sgemm_sb(
                    handle,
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
                    m,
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
            let sa_bytes = checked_stride_bytes(stride_a, 4, "stride_a")?;
            let sb_bytes = checked_stride_bytes(stride_b, 4, "stride_b")?;
            let sc_bytes = checked_stride_bytes(stride_c, 4, "stride_c")?;
            for bi in 0..batch_u {
                let a_bi = checked_ptr_add(a_ptr, bi * sa_bytes, "sgemm.A")?;
                let b_bi = checked_ptr_add(b_ptr, bi * sb_bytes, "sgemm.B")?;
                let c_bi = checked_ptr_add(c_ptr, bi * sc_bytes, "sgemm.C")?;
                // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                let status = unsafe {
                    (syms.cublas_sgemm)(
                        handle,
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
                        m,
                    )
                };
                cublas_check(status, "cublasSgemm_v2")?;
            }
            batch_u
        };

        self.sync_stream0_boundary(true)?;
        Ok(calls)
    }

    pub(super) fn finish(mut self) -> FireResult<()> {
        self.finished = true;
        if !self.is_capturing {
            if self.cublas.lib.symbols.cublas_set_stream.is_some() {
                if !self.is_default_stream {
                    // SAFETY: Non-default user stream synchronizes once before releasing locks.
                    let st = unsafe {
                        (self.ctx.handle.driver.symbols.cu_stream_synchronize)(self.launch_stream)
                    };
                    cu_check(st, "cuStreamSynchronize")?;
                }
            } else {
                // SAFETY: cuBLAS executed on stream 0; synchronize context before releasing locks.
                let st = unsafe { (self.ctx.handle.driver.symbols.cu_ctx_synchronize)() };
                cu_check(st, "cuCtxSynchronize")?;
            }
        }
        Ok(())
    }
}

impl Drop for MuonLoopSession<'_> {
    fn drop(&mut self) {
        if !self.finished
            && !self.is_capturing
            && (!self.is_default_stream || self.cublas.lib.symbols.cublas_set_stream.is_none())
        {
            if self.cublas.lib.symbols.cublas_set_stream.is_some() {
                if !self.launch_stream.is_null() {
                    // SAFETY: Best-effort drain of non-default stream before releasing locks on error.
                    unsafe {
                        let _ = (self.ctx.handle.driver.symbols.cu_stream_synchronize)(
                            self.launch_stream,
                        );
                    }
                }
            } else {
                // SAFETY: Best-effort drain of stream-0 cuBLAS before releasing locks on error.
                unsafe {
                    let _ = (self.ctx.handle.driver.symbols.cu_ctx_synchronize)();
                }
            }
        }
    }
}

impl CudaContext {
    fn resolve_muon_kernel_locked(
        &self,
        kernel_name: &str,
        source: &str,
        options: &[&str],
    ) -> FireResult<CuFunction> {
        let mut mods = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        static SOFT_FP16: OnceLock<bool> = OnceLock::new();
        let mut control;
        let opts = if *SOFT_FP16.get_or_init(|| {
            soft_fp16_requested(std::env::var_os("FIRE_CUDA_NATIVE_FP16").as_deref())
        }) {
            control = options.to_vec();
            control.push("-DFIRE_SOFT_FP16=1");
            &control[..]
        } else {
            options
        };
        let ptx_hash = {
            let cache = self.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
            cache.cache_key(kernel_name, source, opts)
        };
        let mod_key = (ptx_hash, kernel_name.to_string());
        if let Some(loaded) = mods.get(&mod_key) {
            return Ok(loaded.function);
        }
        let compiler = self.nvrtc.as_ref().ok_or_else(|| {
            FireError::BackendUnavailable(
                "NVRTC runtime library is not available to compile CUDA kernels".into(),
            )
        })?;
        let mut cache = self.ptx_cache.lock().unwrap_or_else(|e| e.into_inner());
        let (ptx, _compile_us, tier) = cache.get_or_compile(compiler, kernel_name, source, opts)?;
        let loaded = match self.load_module_and_function(&ptx, kernel_name) {
            Ok(m) => m,
            Err(_) if tier == PtxCacheHit::Disk => {
                let (fresh_ptx, _, _) =
                    cache.recompile_and_store(compiler, kernel_name, source, opts)?;
                self.load_module_and_function(&fresh_ptx, kernel_name)?
            }
            Err(err) => return Err(err),
        };
        drop(cache);
        let func = loaded.function;
        mods.insert(mod_key, loaded);
        Ok(func)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_muon_pre_loop(
        &self,
        x_ptr: u64,
        sums_ptr: u64,
        norms_ptr: u64,
        sx_ptr: u64,
        rows_i32: i32,
        cols_i32: i32,
        batch_u32: u32,
        size_vec4_blocks: u32,
        use_bf16: bool,
    ) -> FireResult<usize> {
        let (mut sums, mut norms, mut rows) = (sums_ptr, norms_ptr, rows_i32);
        let mut prep_args = [arg_ptr(&mut sums), arg_ptr(&mut norms), arg_ptr(&mut rows)];
        // SAFETY: `sums` (>= `batch * rows`) and `norms` (`batch`) reside in validated `work`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_prep_scales",
                CUDA_MUON_FAST_SRC,
                &[],
                [batch_u32, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut prep_args,
            )?;
        }

        let arch_opt = use_bf16.then(|| self.nvrtc_compute_arch_flag((8, 0)));
        let arch_slice: [&str; 1];
        let opts: &[&str] = if let Some(ref flag) = arch_opt {
            arch_slice = [flag.as_str()];
            &arch_slice
        } else {
            &[]
        };
        let (mut x, mut sx, mut cols, mut bf16) = (x_ptr, sx_ptr, cols_i32, i32::from(use_bf16));
        let mut pack_args = [
            arg_ptr(&mut x),
            arg_ptr(&mut sums),
            arg_ptr(&mut norms),
            arg_ptr(&mut sx),
            arg_ptr(&mut rows),
            arg_ptr(&mut cols),
            arg_ptr(&mut bf16),
        ];
        // SAFETY: `x` (16B aligned) and optional `sx` (8B aligned) reside in validated `work`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_eq_norm_pack",
                CUDA_MUON_FAST_SRC,
                opts,
                [size_vec4_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut pack_args,
            )?;
        }
        Ok(2)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_muon_post_loop(
        &self,
        weights_ptr: u64,
        x_ptr: u64,
        sums_ptr: u64,
        var_ptr: u64,
        rows_i32: i32,
        cols_i32: i32,
        d_i32: i32,
        l_i32: i32,
        wide: bool,
        batch_rows_u32: u32,
        cols_tiles_u32: u32,
        batch_u32: u32,
        size_vec4_blocks: u32,
        beta: f32,
        lr: f32,
        wd: f32,
    ) -> FireResult<usize> {
        let (mut x, mut sums, mut var, mut p) = (x_ptr, sums_ptr, var_ptr, weights_ptr);
        let (mut rows, mut cols, mut d, mut l) = (rows_i32, cols_i32, d_i32, l_i32);
        let (mut wide_arg, mut beta_arg, mut lr_arg, mut wd_arg) = (i32::from(wide), beta, lr, wd);

        let (grid, block) = if wide {
            ([cols_tiles_u32, batch_u32, 1], [32, 8, 1])
        } else {
            ([batch_rows_u32, 1, 1], [BLOCK_1D, 1, 1])
        };
        let mut sq_args = [
            arg_ptr(&mut x),
            arg_ptr(&mut sums),
            arg_ptr(&mut rows),
            arg_ptr(&mut cols),
            arg_ptr(&mut wide_arg),
        ];
        // SAFETY: `x` (16B aligned) and `sums` (`batch * l`) reside in validated `work`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_axis_sq",
                CUDA_MUON_FAST_SRC,
                &[],
                grid,
                block,
                0,
                &mut sq_args,
            )?;
        }

        let mut nv_args = [
            arg_ptr(&mut sums),
            arg_ptr(&mut var),
            arg_ptr(&mut d),
            arg_ptr(&mut l),
            arg_ptr(&mut beta_arg),
        ];
        // SAFETY: `sums` (`work`) and `var` slices were validated by caller.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_norm_var",
                CUDA_MUON_FAST_SRC,
                &[],
                [batch_u32, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut nv_args,
            )?;
        }

        let mut up_args = [
            arg_ptr(&mut p),
            arg_ptr(&mut x),
            arg_ptr(&mut sums),
            arg_ptr(&mut rows),
            arg_ptr(&mut cols),
            arg_ptr(&mut wide_arg),
            arg_ptr(&mut lr_arg),
            arg_ptr(&mut wd_arg),
        ];
        // SAFETY: `p`, `x`, and `sums` are 16B aligned within validated `weights` and `work`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_muon_update_vec4",
                CUDA_MUON_FAST_SRC,
                &[],
                [size_vec4_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut up_args,
            )?;
        }
        Ok(3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use crate::cuda::driver::LoadedCudaDriver;
    use crate::cuda::pool::mock_vram::mock_runtime_symbols;

    const FAST_KERNEL_NAMES: [&str; 8] = [
        "fire_cuda_muon_prep_scales",
        "fire_cuda_muon_eq_norm_pack",
        "fire_cuda_muon_pack_16",
        "fire_cuda_muon_poly_16",
        "fire_cuda_muon_residual_16",
        "fire_cuda_muon_axis_sq",
        "fire_cuda_muon_norm_var",
        "fire_cuda_muon_update_vec4",
    ];

    fn assert_balanced(src: &str) {
        let (mut st, mut in_s, mut esc) = (Vec::new(), false, false);
        let mut it = src.chars().peekable();
        while let Some(c) = it.next() {
            if in_s {
                if esc {
                    esc = false;
                } else if c == '\\' {
                    esc = true;
                } else if c == '"' {
                    in_s = false;
                }
                continue;
            }
            if c == '"' {
                in_s = true;
                continue;
            }
            if c == '/' && it.peek() == Some(&'/') {
                while it.next().is_some_and(|x| x != '\n') {}
                continue;
            }
            match c {
                '{' | '(' | '[' => st.push(c),
                '}' => assert_eq!(st.pop(), Some('{')),
                ')' => assert_eq!(st.pop(), Some('(')),
                ']' => assert_eq!(st.pop(), Some('[')),
                _ => {}
            }
        }
        assert!(!in_s && st.is_empty(), "unbalanced delimiters: {st:?}");
    }

    #[test]
    fn fast_nvrtc_source_and_helpers_are_valid() -> FireResult<()> {
        assert!(!CUDA_MUON_FAST_SRC.contains("#include"));
        assert!(CUDA_MUON_FAST_SRC.contains("cvt.rn.bf16.f32"));
        assert!(CUDA_MUON_FAST_SRC.contains("__CUDA_ARCH__ >= 800"));
        assert_balanced(CUDA_MUON_FAST_SRC);
        for name in FAST_KERNEL_NAMES {
            assert!(!name.contains("fused"));
            assert!(CUDA_MUON_FAST_SRC.contains(&format!(r#"extern "C" __global__ void {name}("#)));
        }
        assert!(checked_ptr_add(0, 16, "null").is_err());
        assert!(checked_ptr_add(u64::MAX, 1, "overflow").is_err());
        assert_eq!(checked_ptr_add(0x1000, 32, "ok")?, 0x1020);
        assert_eq!(checked_i32(42, "ok")?, 42);

        let driver = Arc::new(LoadedCudaDriver::from_symbols(mock_runtime_symbols()));
        let ctx = CudaContext::from_parts(0, driver, None, None, None)?;
        assert!(!use_bf16_tc(&ctx, false));
        assert_eq!(use_bf16_tc(&ctx, true), ctx.compute_capability().0 >= 8);
        ctx.bf16_gemm_ex_unsupported.store(true, Ordering::Relaxed);
        assert!(!use_bf16_tc(&ctx, true));
        Ok(())
    }

    #[test]
    fn fast_pre_and_post_loop_math_matches_reference() {
        for &(rows, cols) in &[(4usize, 8usize), (8, 4), (4, 4)] {
            let x0: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    if i / cols == 1 {
                        0.0
                    } else {
                        (i as f32 + 1.0) * 0.125
                    }
                })
                .collect();
            let rsums: Vec<f32> = x0
                .chunks_exact(cols)
                .map(|r| r.iter().map(|v| v * v).sum())
                .collect();
            let norm0 = x0.iter().map(|v| v * v).sum::<f32>().sqrt();
            let mut x_ref = x0.clone();
            for (row, &sr) in x_ref.chunks_exact_mut(cols).zip(&rsums) {
                let eq = (norm0 / (rows as f32).sqrt()) / sr.sqrt().max(1e-6);
                row.iter_mut().for_each(|v| *v *= eq);
            }
            let d_ref = x_ref.iter().map(|v| v * v).sum::<f32>().sqrt() * 1.01 + 1e-6;
            x_ref.iter_mut().for_each(|v| *v /= d_ref);

            let tgt = rsums.iter().sum::<f32>().sqrt() / (rows as f32).sqrt();
            let eqs: Vec<f32> = rsums.iter().map(|&sr| tgt / sr.sqrt().max(1e-6)).collect();
            let d_fast = eqs
                .iter()
                .zip(&rsums)
                .map(|(&e, &sr)| {
                    let eq_rms = e * sr.sqrt();
                    eq_rms * eq_rms
                })
                .sum::<f32>()
                .sqrt()
                * 1.01
                + 1e-6;
            let mut x_fast = x0;
            for (row, &eq) in x_fast.chunks_exact_mut(cols).zip(&eqs) {
                row.iter_mut().for_each(|v| *v = (*v * eq) / d_fast);
            }
            for (a, b) in x_ref.iter().zip(&x_fast) {
                assert!((a - b).abs() < 1e-6);
            }

            let (wide, d, l) = (rows < cols, rows.min(cols), rows.max(cols));
            let (beta, lr, wd) = (0.95f32, 0.02f32, 0.01f32);
            let p0: Vec<f32> = (0..rows * cols).map(|i| (i as f32 - 10.0) * 0.05).collect();
            let nb = (d as f32).sqrt() / x_ref.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
            let asums: Vec<f32> = (0..l)
                .map(|j| {
                    (0..d)
                        .map(|k| x_ref[if wide { k * l + j } else { j * d + k }].powi(2))
                        .sum()
                })
                .collect();
            let (mut vr, mut vf, mut fr, mut ff) = (
                vec![0.25f32; l],
                vec![0.25f32; l],
                vec![0.0; l],
                vec![0.0; l],
            );
            let (mut br, mut ar, mut bf, mut af) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            let sm = (nb * nb) / (d as f32);
            for j in 0..l {
                let mr = (0..d)
                    .map(|k| (x_ref[if wide { k * l + j } else { j * d + k }] * nb).powi(2))
                    .sum::<f32>()
                    / (d as f32);
                vr[j] += (1.0 - beta) * (mr - vr[j]);
                let ir = vr[j].max(1e-10).sqrt().recip();
                br += mr;
                ar += mr * (d as f32) * ir * ir;
                fr[j] = ir;

                let mf = asums[j] * sm;
                vf[j] += (1.0 - beta) * (mf - vf[j]);
                let step = vf[j].max(1e-10).sqrt().recip();
                bf += mf * (d as f32);
                af += mf * (d as f32) * step * step;
                ff[j] = step;
            }
            let rr = (br * (d as f32)).sqrt() / ar.sqrt().max(1e-10);
            let sf = (bf.sqrt() / af.sqrt().max(1e-10)) * nb;
            for (i, &pi) in p0.iter().enumerate() {
                let idx = if wide { i % l } else { i / d };
                let gr = (x_ref[i] * nb) * (fr[idx] * rr);
                let gf = x_ref[i] * (ff[idx] * sf);
                let pr = pi - (lr * gr + if gr * pi >= 0.0 { lr * wd * pi } else { 0.0 });
                let pf = pi - (lr * gf + if gf * pi >= 0.0 { lr * wd * pi } else { 0.0 });
                assert!((pr - pf).abs() < 1e-6);
            }
            for (a, b) in vr.iter().zip(&vf) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }
}
