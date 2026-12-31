//! Native CUDA zero-fallback kernels and dispatchers for `isin` (exact 15-dtype + mixed),
//! axis scans (`cumsum`, `cumsum_backward`, `cumprod`), `index_fill`, `tril`/`triu`, and
//! `any`/`all` across all supported dtypes with deterministic mock-CUDA host simulation.

use fire_types::{DType, FireError, FireResult, Shape};

use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, is_mock_cuda, BLOCK_1D, MAX_GRID_X,
};
use crate::cpu::comp_tensor_ops as cpu_comp_ops;
use crate::cpu::scan_transform as cpu_scan;
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_moe_dtype17::cuda_wave13_dtype17_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

const _: () = assert!(BLOCK_1D == 256);

#[repr(C)]
#[derive(Clone, Copy)]
struct FillPat16 {
    bytes: [u8; 16],
}

pub(crate) const CUDA_ISIN_EXACT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ int fire_isin_is_float(int dt) {
    return (dt == 0 || dt == 1 || dt == 2 || dt == 8 || dt == 9 || dt == 10) ? 1 : 0;
}

__device__ __forceinline__ double fire_isin_load_f64(const unsigned char* src, unsigned long long idx, int dt) {
    if (dt == 0) return (double)(((const float*)src)[idx]);
    if (dt == 1) return (double)fire_f16_to_f32(((const unsigned short*)src)[idx]);
    if (dt == 2) return (double)fire_bf16_to_f32(((const unsigned short*)src)[idx]);
    if (dt == 8) return ((const double*)src)[idx];
    if (dt == 9) return (double)fire_f8e4m3fn_to_f32(src[idx]);
    return (double)fire_f8e5m2_to_f32(src[idx]);
}

__device__ __forceinline__ void fire_isin_load_int(
    const unsigned char* src, unsigned long long idx, int dt, int& is_neg, unsigned long long& mag
) {
    if (dt == 3 || dt == 4 || dt == 7 || dt == 13) {
        long long s = (dt == 3) ? (long long)(((const int*)src)[idx])
            : (dt == 4) ? (long long)(((const signed char*)src)[idx])
            : (dt == 7) ? ((const long long*)src)[idx]
            : (long long)(((const short*)src)[idx]);
        if (s < 0LL) {
            is_neg = 1;
            mag = 0ULL - (unsigned long long)s;
        } else {
            is_neg = 0;
            mag = (unsigned long long)s;
        }
    } else {
        is_neg = 0;
        mag = (dt == 5) ? (unsigned long long)src[idx]
            : (dt == 6) ? ((src[idx] != (unsigned char)0u) ? 1ULL : 0ULL)
            : (dt == 14) ? (unsigned long long)(((const unsigned short*)src)[idx])
            : (dt == 15) ? (unsigned long long)(((const unsigned int*)src)[idx])
            : ((const unsigned long long*)src)[idx];
    }
}

__device__ __forceinline__ unsigned long long fire_isin_f64_bits(double d) {
    union { double f; unsigned long long u; } v;
    v.f = d;
    return v.u;
}

__device__ __forceinline__ int fire_isin_f64_is_finite(double d) {
    return (fire_isin_f64_bits(d) & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}

__device__ __forceinline__ int fire_isin_f64_is_nan(double d) {
    return (fire_isin_f64_bits(d) & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL;
}

__device__ __forceinline__ int fire_isin_exact_int_eq_f64(int is_neg, unsigned long long mag, double d) {
    if (!fire_isin_f64_is_finite(d) || floor(d) != d) return 0;
    if (d == 0.0) return (!is_neg && mag == 0ULL) ? 1 : 0;
    if (d < 0.0) {
        double ad = -d;
        if (!is_neg || ad > 9223372036854775808.0) return 0;
        return ((unsigned long long)ad == mag) ? 1 : 0;
    }
    if (is_neg || d >= 18446744073709551616.0) return 0;
    return ((unsigned long long)d == mag) ? 1 : 0;
}

extern "C" __global__ void fire_cuda_isin_exact(
    const unsigned char* __restrict__ elements,
    const unsigned char* __restrict__ test_elements,
    unsigned char* __restrict__ out_bool,
    unsigned long long elem_off,
    unsigned long long test_off,
    unsigned long long num_elements,
    unsigned long long num_test,
    int elem_dt,
    int test_dt,
    int invert
) {
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int e_flt = fire_isin_is_float(elem_dt);
    int t_flt = fire_isin_is_float(test_dt);
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         idx < num_elements;
         idx += stride) {
        int found = 0;
        if (num_test > 0ULL) {
            if (e_flt && t_flt) {
                double ev = fire_isin_load_f64(elements, elem_off + idx, elem_dt);
                if (!fire_isin_f64_is_nan(ev)) {
                    for (unsigned long long t = 0ULL; t < num_test; ++t) {
                        double tv = fire_isin_load_f64(test_elements, test_off + t, test_dt);
                        if (ev == tv) { found = 1; break; }
                    }
                }
            } else if (!e_flt && !t_flt) {
                int en = 0;
                unsigned long long em = 0ULL;
                fire_isin_load_int(elements, elem_off + idx, elem_dt, en, em);
                for (unsigned long long t = 0ULL; t < num_test; ++t) {
                    int tn = 0;
                    unsigned long long tm = 0ULL;
                    fire_isin_load_int(test_elements, test_off + t, test_dt, tn, tm);
                    if (en == tn && em == tm) { found = 1; break; }
                }
            } else if (!e_flt && t_flt) {
                int en = 0;
                unsigned long long em = 0ULL;
                fire_isin_load_int(elements, elem_off + idx, elem_dt, en, em);
                for (unsigned long long t = 0ULL; t < num_test; ++t) {
                    double tv = fire_isin_load_f64(test_elements, test_off + t, test_dt);
                    if (fire_isin_exact_int_eq_f64(en, em, tv)) { found = 1; break; }
                }
            } else {
                double ev = fire_isin_load_f64(elements, elem_off + idx, elem_dt);
                if (fire_isin_f64_is_finite(ev) && floor(ev) == ev) {
                    for (unsigned long long t = 0ULL; t < num_test; ++t) {
                        int tn = 0;
                        unsigned long long tm = 0ULL;
                        fire_isin_load_int(test_elements, test_off + t, test_dt, tn, tm);
                        if (fire_isin_exact_int_eq_f64(tn, tm, ev)) { found = 1; break; }
                    }
                }
            }
        }
        int res = (invert != 0) ? (found == 0) : (found != 0);
        out_bool[idx] = res ? (unsigned char)1u : (unsigned char)0u;
    }
}
"#
);

pub(crate) const CUDA_SCAN_AXIS_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ double fire_scan_load_f64(const unsigned char* x, unsigned long long idx, int dt) {
    if (dt == 0) return (double)(((const float*)x)[idx]);
    if (dt == 1) return (double)fire_f16_to_f32(((const unsigned short*)x)[idx]);
    if (dt == 2) return (double)fire_bf16_to_f32(((const unsigned short*)x)[idx]);
    if (dt == 8) return ((const double*)x)[idx];
    if (dt == 9) return (double)fire_f8e4m3fn_to_f32(x[idx]);
    return (double)fire_f8e5m2_to_f32(x[idx]);
}

__device__ __forceinline__ void fire_scan_store_f64(unsigned char* out, unsigned long long idx, int dt, double v) {
    if (dt == 0) ((float*)out)[idx] = (float)v;
    else if (dt == 1) ((unsigned short*)out)[idx] = fire_f32_to_f16((float)v);
    else if (dt == 2) ((unsigned short*)out)[idx] = fire_f32_to_bf16((float)v);
    else if (dt == 8) ((double*)out)[idx] = v;
    else if (dt == 9) out[idx] = fire_f32_to_f8e4m3fn((float)v);
    else out[idx] = fire_f32_to_f8e5m2((float)v);
}

__device__ __forceinline__ unsigned long long fire_scan_load_u64(const unsigned char* x, unsigned long long idx, int dt) {
    if (dt == 3) return (unsigned long long)(long long)(((const int*)x)[idx]);
    if (dt == 4) return (unsigned long long)(long long)(((const signed char*)x)[idx]);
    if (dt == 5) return (unsigned long long)x[idx];
    if (dt == 6) return (x[idx] != (unsigned char)0u) ? 1ULL : 0ULL;
    if (dt == 7) return (unsigned long long)(((const long long*)x)[idx]);
    if (dt == 13) return (unsigned long long)(long long)(((const short*)x)[idx]);
    if (dt == 14) return (unsigned long long)(((const unsigned short*)x)[idx]);
    if (dt == 15) return (unsigned long long)(((const unsigned int*)x)[idx]);
    return ((const unsigned long long*)x)[idx];
}

__device__ __forceinline__ void fire_scan_store_u64(unsigned char* out, unsigned long long idx, int dt, unsigned long long v) {
    if (dt == 3) ((int*)out)[idx] = (int)v;
    else if (dt == 4) ((signed char*)out)[idx] = (signed char)v;
    else if (dt == 5) out[idx] = (unsigned char)v;
    else if (dt == 6) out[idx] = (v != 0ULL) ? (unsigned char)1u : (unsigned char)0u;
    else if (dt == 7) ((long long*)out)[idx] = (long long)v;
    else if (dt == 13) ((short*)out)[idx] = (short)v;
    else if (dt == 14) ((unsigned short*)out)[idx] = (unsigned short)v;
    else if (dt == 15) ((unsigned int*)out)[idx] = (unsigned int)v;
    else ((unsigned long long*)out)[idx] = v;
}

extern "C" __global__ void fire_cuda_scan_axis(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int reverse,
    int is_prod,
    int dt
) {
    unsigned long long total_slices = outer * inner;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int is_flt = (dt == 0 || dt == 1 || dt == 2 || dt == 8 || dt == 9 || dt == 10) ? 1 : 0;
    for (unsigned long long slice = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         slice < total_slices;
         slice += stride) {
        if (axis == 0ULL) continue;
        unsigned long long o = slice / inner;
        unsigned long long i = slice - o * inner;
        unsigned long long base = o * axis * inner + i;
        if (is_flt) {
            double acc = (is_prod != 0) ? 1.0 : 0.0;
            for (unsigned long long step = 0ULL; step < axis; ++step) {
                unsigned long long a = (reverse != 0) ? (axis - 1ULL - step) : step;
                unsigned long long pos = base + a * inner;
                double v = fire_scan_load_f64(x, x_off + pos, dt);
                acc = (is_prod != 0) ? (acc * v) : (acc + v);
                fire_scan_store_f64(out, pos, dt, acc);
            }
        } else {
            unsigned long long acc = (is_prod != 0) ? 1ULL : 0ULL;
            for (unsigned long long step = 0ULL; step < axis; ++step) {
                unsigned long long a = (reverse != 0) ? (axis - 1ULL - step) : step;
                unsigned long long pos = base + a * inner;
                unsigned long long v = fire_scan_load_u64(x, x_off + pos, dt);
                acc = (is_prod != 0) ? (acc * v) : (acc + v);
                fire_scan_store_u64(out, pos, dt, acc);
            }
        }
    }
}
"#
);

pub(crate) const CUDA_INDEX_FILL_SRC: &str = r#"
struct FillPat16 {
    unsigned char bytes[16];
};

extern "C" __global__ void fire_cuda_index_fill(
    const unsigned char* __restrict__ index_buf,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ oob_flag,
    unsigned long long idx_off,
    unsigned long long outer,
    unsigned long long x_dim,
    unsigned long long idx_len,
    unsigned long long inner,
    unsigned int elem_bytes,
    int idx_is_i64,
    FillPat16 pat
) {
    unsigned long long total = outer * idx_len * inner;
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long idx_inner = idx_len * inner;
    unsigned long long eb = (unsigned long long)elem_bytes;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < total;
         gid += stride) {
        unsigned long long o = gid / idx_inner;
        unsigned long long rem = gid - o * idx_inner;
        unsigned long long k = rem / inner;
        unsigned long long i = rem - k * inner;
        long long raw = (idx_is_i64 != 0)
            ? ((const long long*)index_buf)[idx_off + k]
            : (long long)(((const int*)index_buf)[idx_off + k]);
        if (raw < 0LL) raw += (long long)x_dim;
        if (raw < 0LL || raw >= (long long)x_dim) {
            atomicExch(oob_flag, 1u);
            continue;
        }
        unsigned long long dst_elem = (o * x_dim + (unsigned long long)raw) * inner + i;
        unsigned long long d0 = dst_elem * eb;
        for (unsigned long long b = 0ULL; b < eb; ++b) {
            out[d0 + b] = pat.bytes[b];
        }
    }
}
"#;

pub(crate) const CUDA_INDEX_OOB_CHECK_SRC: &str = r#"
extern "C" __global__ void fire_cuda_index_oob_check(
    const unsigned char* __restrict__ index_buf,
    unsigned int* __restrict__ oob_flag,
    unsigned long long idx_off,
    unsigned long long idx_len,
    unsigned long long x_dim,
    int idx_is_i64
) {
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (unsigned long long k = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         k < idx_len;
         k += stride) {
        long long raw = (idx_is_i64 != 0)
            ? ((const long long*)index_buf)[idx_off + k]
            : (long long)(((const int*)index_buf)[idx_off + k]);
        if (raw < 0LL) raw += (long long)x_dim;
        if (raw < 0LL || raw >= (long long)x_dim) {
            atomicExch(oob_flag, 1u);
        }
    }
}
"#;

pub(crate) const CUDA_TRIL_TRIU_SRC: &str = r#"
extern "C" __global__ void fire_cuda_tril_triu(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ out,
    unsigned long long src_off,
    unsigned long long numel,
    unsigned long long rows,
    unsigned long long cols,
    long long diag,
    unsigned int elem_bytes,
    int is_upper
) {
    unsigned long long stride = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned long long mat_elems = rows * cols;
    unsigned long long eb = (unsigned long long)elem_bytes;
    for (unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         gid < numel;
         gid += stride) {
        unsigned long long m = gid % mat_elems;
        unsigned long long r = m / cols;
        unsigned long long c = m - r * cols;
        long long diff = (long long)c - (long long)r;
        int keep = (is_upper != 0) ? (diff >= diag) : (diff <= diag);
        unsigned long long s0 = (src_off + gid) * eb;
        unsigned long long d0 = gid * eb;
        if (keep) {
            for (unsigned long long b = 0ULL; b < eb; ++b) {
                out[d0 + b] = src[s0 + b];
            }
        } else {
            for (unsigned long long b = 0ULL; b < eb; ++b) {
                out[d0 + b] = (unsigned char)0u;
            }
        }
    }
}
"#;

pub(crate) const CUDA_ANY_ALL_SRC: &str = r#"
__device__ __forceinline__ int fire_elem_truthy(const unsigned char* src, unsigned long long idx, int dt) {
    if (dt == 0) return (((const unsigned int*)src)[idx] & 0x7FFFFFFFu) != 0u ? 1 : 0;
    if (dt == 1 || dt == 2) return (((const unsigned short*)src)[idx] & 0x7FFFu) != 0u ? 1 : 0;
    if (dt == 8) return (((const unsigned long long*)src)[idx] & 0x7FFFFFFFFFFFFFFFULL) != 0ULL ? 1 : 0;
    if (dt == 9 || dt == 10) return (src[idx] & 0x7Fu) != 0u ? 1 : 0;
    if (dt == 11) {
        const unsigned int* p = ((const unsigned int*)src) + idx * 2ULL;
        return (((p[0] & 0x7FFFFFFFu) | (p[1] & 0x7FFFFFFFu)) != 0u) ? 1 : 0;
    }
    if (dt == 12) {
        const unsigned long long* p = ((const unsigned long long*)src) + idx * 2ULL;
        return (((p[0] & 0x7FFFFFFFFFFFFFFFULL) | (p[1] & 0x7FFFFFFFFFFFFFFFULL)) != 0ULL) ? 1 : 0;
    }
    if (dt == 4 || dt == 5 || dt == 6) return (src[idx] != (unsigned char)0u) ? 1 : 0;
    if (dt == 13 || dt == 14) return (((const unsigned short*)src)[idx] != (unsigned short)0u) ? 1 : 0;
    if (dt == 3 || dt == 15) return (((const unsigned int*)src)[idx] != 0u) ? 1 : 0;
    return (((const unsigned long long*)src)[idx] != 0ULL) ? 1 : 0;
}

extern "C" __global__ void fire_cuda_any_all(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ out,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    int dt,
    int is_all
) {
    __shared__ int s_warp[8];
    unsigned long long total_slices = outer * inner;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5u;
    for (unsigned long long slice = (unsigned long long)blockIdx.x;
         slice < total_slices;
         slice += (unsigned long long)gridDim.x) {
        if (axis == 0ULL) {
            if (tid == 0u) out[slice] = (is_all != 0) ? (unsigned char)1u : (unsigned char)0u;
            __syncthreads();
            continue;
        }
        unsigned long long o = slice / inner;
        unsigned long long i = slice - o * inner;
        unsigned long long base = src_off + o * axis * inner + i;
        int acc = (is_all != 0) ? 1 : 0;
        for (unsigned long long k = (unsigned long long)tid; k < axis; k += 256ULL) {
            int t = fire_elem_truthy(src, base + k * inner, dt);
            if (is_all != 0) acc &= t;
            else acc |= t;
        }
        for (int off = 16; off > 0; off >>= 1) {
            int ov = __shfl_down_sync(0xFFFFFFFFu, acc, off);
            if (is_all != 0) acc &= ov;
            else acc |= ov;
        }
        if (lane == 0u) s_warp[warp] = acc;
        __syncthreads();
        if (warp == 0u) {
            acc = (lane < 8u) ? s_warp[lane] : ((is_all != 0) ? 1 : 0);
            for (int off = 4; off > 0; off >>= 1) {
                int ov = __shfl_down_sync(0xFFFFFFFFu, acc, off);
                if (is_all != 0) acc &= ov;
                else acc |= ov;
            }
            if (lane == 0u) out[slice] = (acc != 0) ? (unsigned char)1u : (unsigned char)0u;
        }
        __syncthreads();
    }
}
"#;

#[inline]
fn grid_1d_clamped(total: usize, op: &str) -> FireResult<u32> {
    let blocks = total.div_ceil(BLOCK_1D as usize).clamp(1, MAX_GRID_X);
    checked_u32(blocks, op, "grid_x")
}

#[inline]
fn elem_truthy_host(raw: &[u8], idx: usize, dtype: DType) -> bool {
    let eb = dtype.byte_size();
    let s = &raw[idx * eb..idx * eb + eb];
    match dtype {
        DType::F32 => (u32::from_le_bytes([s[0], s[1], s[2], s[3]]) & 0x7FFF_FFFF) != 0,
        DType::F16 | DType::BF16 => (u16::from_le_bytes([s[0], s[1]]) & 0x7FFF) != 0,
        DType::F64 => {
            (u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                & 0x7FFF_FFFF_FFFF_FFFF)
                != 0
        }
        DType::F8E4M3Fn | DType::F8E5M2 => (s[0] & 0x7F) != 0,
        DType::Complex64 => {
            let re = u32::from_le_bytes([s[0], s[1], s[2], s[3]]) & 0x7FFF_FFFF;
            let im = u32::from_le_bytes([s[4], s[5], s[6], s[7]]) & 0x7FFF_FFFF;
            (re | im) != 0
        }
        DType::Complex128 => {
            let re = u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                & 0x7FFF_FFFF_FFFF_FFFF;
            let im = u64::from_le_bytes([s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]])
                & 0x7FFF_FFFF_FFFF_FFFF;
            (re | im) != 0
        }
        _ => s.iter().any(|&b| b != 0),
    }
}

impl CudaContext {
    /// Runs exact elementwise `isin(elements, test_elements, invert)` natively on CUDA
    /// across all 15 non-complex dtypes (including exact 64-bit integer and mixed pairs).
    pub fn run_isin_cuda(
        &self,
        elements: TensorView<'_>,
        test_elements: TensorView<'_>,
        invert: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_isin_cuda";
        cpu_comp_ops::ensure_real_scalar_dtype(elements.dtype, "isin")?;
        cpu_comp_ops::ensure_real_scalar_dtype(test_elements.dtype, "isin")?;
        let _ = self.require_cuda_buf_p2(&elements, OP, "elements")?;
        let _ = self.require_cuda_buf_p2(&test_elements, OP, "test_elements")?;

        let n = elements.shape.checked_numel()?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let m = test_elements.shape.checked_numel()?;
        let (e_buf, e_off_sz) = self.ensure_contig_p2(elements, OP, "elements")?;
        let (t_buf, t_off_sz) = self.ensure_contig_p2(test_elements, OP, "test_elements")?;
        let mut out = self.pool.alloc_uninit(n)?;

        let mut ep = e_buf.device_ptr();
        let mut tp = t_buf.device_ptr();
        let mut op_ptr = out.device_ptr();
        let mut eoff = checked_u64(e_off_sz, OP, "elem_off")?;
        let mut toff = checked_u64(t_off_sz, OP, "test_off")?;
        let mut n_u64 = checked_u64(n, OP, "num_elements")?;
        let mut m_u64 = checked_u64(m, OP, "num_test")?;
        let mut e_dt = cuda_wave13_dtype17_code(elements.dtype);
        let mut t_dt = cuda_wave13_dtype17_code(test_elements.dtype);
        let mut inv_i32 = i32::from(invert);
        let gx = grid_1d_clamped(n, OP)?;
        let mut args = [
            arg_ptr(&mut ep),
            arg_ptr(&mut tp),
            arg_ptr(&mut op_ptr),
            arg_ptr(&mut eoff),
            arg_ptr(&mut toff),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut m_u64),
            arg_ptr(&mut e_dt),
            arg_ptr(&mut t_dt),
            arg_ptr(&mut inv_i32),
        ];
        // SAFETY: Buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_isin_exact` in `CUDA_ISIN_EXACT_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_isin_exact",
                CUDA_ISIN_EXACT_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let eb_host = e_buf.as_buf().read_to_host_bytes()?;
            let tb_host = t_buf.as_buf().read_to_host_bytes()?;
            let e_cpu = StorageBuffer::from_bytes(fire_types::Device::Cpu, &eb_host)?;
            let t_cpu = StorageBuffer::from_bytes(fire_types::Device::Cpu, &tb_host)?;
            let e_st = fire_types::Strides::contiguous(elements.shape);
            let t_st = fire_types::Strides::contiguous(test_elements.shape);
            let ev = TensorView {
                buf: &e_cpu,
                shape: elements.shape,
                strides: &e_st,
                offset: e_off_sz,
                dtype: elements.dtype,
            };
            let tv = TensorView {
                buf: &t_cpu,
                shape: test_elements.shape,
                strides: &t_st,
                offset: t_off_sz,
                dtype: test_elements.dtype,
            };
            let cpu_out = cpu_comp_ops::run_isin(crate::cpu_pool(), ev, tv, invert)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// Runs `cumsum` (`reverse=false, is_prod=false`), `cumsum_backward` (`reverse=true,
    /// is_prod=false`), or `cumprod` (`reverse=false, is_prod=true`) natively on CUDA across
    /// all 15 non-complex dtypes.
    pub fn run_scan_axis_cuda(
        &self,
        x: TensorView<'_>,
        dim: usize,
        reverse: bool,
        is_prod: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_scan_axis_cuda";
        if x.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: unsupported complex dtype {}",
                x.dtype
            )));
        }
        let _ = self.require_cuda_buf_p2(&x, OP, "x")?;
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dimension {dim} out of range for 0-D scalar"
                )));
            }
            return self.run_contiguous_copy(x);
        }
        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let (x_buf, x_off_sz) = self.ensure_contig_p2(x, OP, "x")?;
        let dims = x.shape.dims();
        let prod = |s: &[usize]| -> FireResult<usize> {
            s.iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dim overflow")))
        };
        let outer = prod(&dims[..dim])?;
        let axis = dims[dim];
        let inner = prod(&dims[dim + 1..])?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slice overflow")))?;

        let mut out =
            self.pool
                .alloc_uninit(checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?)?;
        let mut xp = x_buf.device_ptr();
        let mut op_ptr = out.device_ptr();
        let mut xoff = checked_u64(x_off_sz, OP, "x_off")?;
        let mut o_u64 = checked_u64(outer, OP, "outer")?;
        let mut a_u64 = checked_u64(axis, OP, "axis")?;
        let mut i_u64 = checked_u64(inner, OP, "inner")?;
        let mut rev_i32 = i32::from(reverse);
        let mut prod_i32 = i32::from(is_prod);
        let mut dt_i32 = cuda_wave13_dtype17_code(x.dtype);
        let gx = grid_1d_clamped(slices, OP)?;
        let mut args = [
            arg_ptr(&mut xp),
            arg_ptr(&mut op_ptr),
            arg_ptr(&mut xoff),
            arg_ptr(&mut o_u64),
            arg_ptr(&mut a_u64),
            arg_ptr(&mut i_u64),
            arg_ptr(&mut rev_i32),
            arg_ptr(&mut prod_i32),
            arg_ptr(&mut dt_i32),
        ];
        // SAFETY: `x_buf` and `out` belong to `self.pool` with validated capacities; `args`
        // matches `fire_cuda_scan_axis` in `CUDA_SCAN_AXIS_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_scan_axis",
                CUDA_SCAN_AXIS_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let xb = x_buf.as_buf().read_to_host_bytes()?;
            let x_cpu = StorageBuffer::from_bytes(fire_types::Device::Cpu, &xb)?;
            let x_st = fire_types::Strides::contiguous(x.shape);
            let xv = TensorView {
                buf: &x_cpu,
                shape: x.shape,
                strides: &x_st,
                offset: x_off_sz,
                dtype: x.dtype,
            };
            let cpu_out = if is_prod {
                cpu_scan::run_cumprod(crate::cpu_pool(), xv, dim)?
            } else if reverse {
                cpu_scan::run_cumsum_backward(crate::cpu_pool(), xv, dim)?
            } else {
                cpu_scan::run_cumsum(crate::cpu_pool(), xv, dim)?
            };
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// Runs `index_fill(dim, index, value)` natively on CUDA across all 17 dtypes with
    /// negative-index normalization and atomic OOB detection.
    pub fn run_index_fill_cuda(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        value: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_index_fill_cuda";
        let mut idx_is_i64 = match index.dtype {
            DType::I32 => 0i32,
            DType::I64 => 1i32,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "index_fill: index must have dtype I32 or I64, got {other}"
                )));
            }
        };
        if index.shape.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_fill: index must be 0-D or 1-D, got {}",
                index.shape
            )));
        }
        let _ = self.require_cuda_buf_p2(&x, OP, "x")?;
        let _ = self.require_cuda_buf_p2(&index, OP, "index")?;
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "index_fill: dimension {dim} out of range for 0-D scalar"
                )));
            }
        } else if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "index_fill: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let mut out = if x.shape.checked_numel()? == 0 {
            self.pool.alloc_zeroed(0)?
        } else {
            self.run_contiguous_copy(x)?
        };
        let idx_len = index.shape.checked_numel()?;
        if idx_len == 0 {
            return Ok(out);
        }
        let (outer, x_dim, inner) = if rank == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            let prod = |s: &[usize]| -> FireResult<usize> {
                s.iter()
                    .try_fold(1usize, |a, &v| a.checked_mul(v))
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dim overflow")))
            };
            (prod(&d[..dim])?, d[dim], prod(&d[dim + 1..])?)
        };
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_fill: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_buf, idx_off_sz) = self.ensure_contig_p2(index, OP, "index")?;
        let oob_flag = self.pool.alloc_zeroed(4)?;
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: work overflow")))?;

        let mut ip = idx_buf.device_ptr();
        let mut oob_ptr = oob_flag.device_ptr();
        let mut ioff = checked_u64(idx_off_sz, OP, "idx_off")?;
        let mut xdim_u64 = checked_u64(x_dim, OP, "x_dim")?;
        let mut idxlen_u64 = checked_u64(idx_len, OP, "idx_len")?;

        if total_work == 0 {
            let gx = grid_1d_clamped(idx_len, OP)?;
            let mut args = [
                arg_ptr(&mut ip),
                arg_ptr(&mut oob_ptr),
                arg_ptr(&mut ioff),
                arg_ptr(&mut idxlen_u64),
                arg_ptr(&mut xdim_u64),
                arg_ptr(&mut idx_is_i64),
            ];
            // SAFETY: Validated pool buffers; `args` matches `fire_cuda_index_oob_check`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_index_oob_check",
                    CUDA_INDEX_OOB_CHECK_SRC,
                    &[],
                    [gx, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let (raw_pat, eb) = cpu_scan::encode_scalar_f64(value, x.dtype);
            let mut pat = FillPat16 { bytes: raw_pat };
            let mut op_ptr = out.device_ptr();
            let mut o_u64 = checked_u64(outer, OP, "outer")?;
            let mut i_u64 = checked_u64(inner, OP, "inner")?;
            let mut eb_u32 = checked_u32(eb, OP, "elem_bytes")?;
            let gx = grid_1d_clamped(total_work, OP)?;
            let mut args = [
                arg_ptr(&mut ip),
                arg_ptr(&mut op_ptr),
                arg_ptr(&mut oob_ptr),
                arg_ptr(&mut ioff),
                arg_ptr(&mut o_u64),
                arg_ptr(&mut xdim_u64),
                arg_ptr(&mut idxlen_u64),
                arg_ptr(&mut i_u64),
                arg_ptr(&mut eb_u32),
                arg_ptr(&mut idx_is_i64),
                arg_ptr(&mut pat),
            ];
            // SAFETY: Validated pool buffers; `args` matches `fire_cuda_index_fill`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_index_fill",
                    CUDA_INDEX_FILL_SRC,
                    &[],
                    [gx, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let ob = out.read_to_host_bytes()?;
            let ib = idx_buf.as_buf().read_to_host_bytes()?;
            let x_cpu = StorageBuffer::from_bytes(fire_types::Device::Cpu, &ob)?;
            let i_cpu = StorageBuffer::from_bytes(fire_types::Device::Cpu, &ib)?;
            let x_st = fire_types::Strides::contiguous(x.shape);
            let i_st = fire_types::Strides::contiguous(index.shape);
            let xv = TensorView {
                buf: &x_cpu,
                shape: x.shape,
                strides: &x_st,
                offset: 0,
                dtype: x.dtype,
            };
            let iv = TensorView {
                buf: &i_cpu,
                shape: index.shape,
                strides: &i_st,
                offset: idx_off_sz,
                dtype: index.dtype,
            };
            let cpu_out = cpu_scan::run_index_fill(crate::cpu_pool(), xv, dim, iv, value)?;
            if !cpu_out.is_empty() {
                out.write_from_host_bytes(cpu_out.as_slice())?;
            }
            return Ok(out);
        }
        if !capturing {
            self.check_oob_flag(&oob_flag, "index_fill", x_dim)?;
        }
        Ok(out)
    }

    /// Runs `tril` (`upper == false`) or `triu` (`upper == true`) natively on CUDA across all 17 dtypes.
    pub fn run_tril_triu_cuda(
        &self,
        x: TensorView<'_>,
        diagonal: isize,
        upper: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_tril_triu_cuda";
        let name = if upper { "triu" } else { "tril" };
        if x.shape.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{name}() requires a tensor with at least 2 dimensions, got shape {}",
                x.shape
            )));
        }
        let _ = self.require_cuda_buf_p2(&x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }

        let (x_buf, x_off_sz) = self.ensure_contig_p2(x, OP, "x")?;
        let dims = x.shape.dims();
        let rows = dims[dims.len() - 2];
        let cols = dims[dims.len() - 1];
        let eb = x.dtype.byte_size();
        let mut out = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, eb, OP, "out")?)?;

        let mut sp = x_buf.device_ptr();
        let mut op_ptr = out.device_ptr();
        let mut soff = checked_u64(x_off_sz, OP, "src_off")?;
        let mut n_u64 = checked_u64(numel, OP, "numel")?;
        let mut r_u64 = checked_u64(rows, OP, "rows")?;
        let mut c_u64 = checked_u64(cols, OP, "cols")?;
        let mut diag_i64 = diagonal as i64;
        let mut eb_u32 = checked_u32(eb, OP, "elem_bytes")?;
        let mut up_i32 = i32::from(upper);
        let gx = grid_1d_clamped(numel, OP)?;
        let mut args = [
            arg_ptr(&mut sp),
            arg_ptr(&mut op_ptr),
            arg_ptr(&mut soff),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut r_u64),
            arg_ptr(&mut c_u64),
            arg_ptr(&mut diag_i64),
            arg_ptr(&mut eb_u32),
            arg_ptr(&mut up_i32),
        ];
        // SAFETY: Validated pool buffers; `args` matches `fire_cuda_tril_triu`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_tril_triu",
                CUDA_TRIL_TRIU_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let src_bytes = x_buf.as_buf().read_to_host_bytes()?;
            let mut dst = vec![0u8; numel * eb];
            let mat = rows * cols;
            let batch = numel / mat;
            let d = diagonal as i128;
            for b in 0..batch {
                let b_base = b * mat;
                for r in 0..rows {
                    for c in 0..cols {
                        let diff = c as i128 - r as i128;
                        let keep = if upper { diff >= d } else { diff <= d };
                        if keep {
                            let flat = b_base + r * cols + c;
                            let s0 = (x_off_sz + flat) * eb;
                            let d0 = flat * eb;
                            dst[d0..d0 + eb].copy_from_slice(&src_bytes[s0..s0 + eb]);
                        }
                    }
                }
            }
            out.write_from_host_bytes(&dst)?;
        }
        Ok(out)
    }

    /// Runs `any` (`is_all == false`) or `all` (`is_all == true`) globally (`dim == None`) or
    /// along `dim` natively on CUDA across all 17 dtypes, returning `(out_shape, bool_buf)`.
    pub fn run_any_all_cuda(
        &self,
        x: TensorView<'_>,
        dim: Option<usize>,
        keepdim: bool,
        is_all: bool,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_any_all_cuda";
        let _ = self.require_cuda_buf_p2(&x, OP, "x")?;
        let (out_shape, outer, axis, inner) = match dim {
            None => {
                let shape = if keepdim {
                    Shape::from(vec![1usize; x.shape.rank()])
                } else {
                    Shape::new(&[])
                };
                (shape, 1usize, x.shape.checked_numel()?, 1usize)
            }
            Some(d) => {
                let shape = crate::cpu::reduce::reduce_output_shape(x.shape, d, keepdim)?;
                let dims = x.shape.dims();
                let prod = |s: &[usize]| -> FireResult<usize> {
                    s.iter()
                        .try_fold(1usize, |a, &v| a.checked_mul(v))
                        .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dim overflow")))
                };
                (shape, prod(&dims[..d])?, dims[d], prod(&dims[d + 1..])?)
            }
        };
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?));
        }
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slice overflow")))?;

        let (x_buf, x_off_sz) = self.ensure_contig_p2(x, OP, "x")?;
        let mut out = self.pool.alloc_uninit(out_numel)?;
        let mut sp = x_buf.device_ptr();
        let mut op_ptr = out.device_ptr();
        let mut soff = checked_u64(x_off_sz, OP, "src_off")?;
        let mut o_u64 = checked_u64(outer, OP, "outer")?;
        let mut a_u64 = checked_u64(axis, OP, "axis")?;
        let mut i_u64 = checked_u64(inner, OP, "inner")?;
        let mut dt_i32 = cuda_wave13_dtype17_code(x.dtype);
        let mut all_i32 = i32::from(is_all);
        let gx = checked_u32(slices.min(MAX_GRID_X), OP, "grid_x")?;
        let mut args = [
            arg_ptr(&mut sp),
            arg_ptr(&mut op_ptr),
            arg_ptr(&mut soff),
            arg_ptr(&mut o_u64),
            arg_ptr(&mut a_u64),
            arg_ptr(&mut i_u64),
            arg_ptr(&mut dt_i32),
            arg_ptr(&mut all_i32),
        ];
        // SAFETY: Validated pool buffers; `args` matches `fire_cuda_any_all`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_any_all",
                CUDA_ANY_ALL_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let mut dst = vec![u8::from(is_all); slices];
            if axis > 0 {
                let src_bytes = x_buf.as_buf().read_to_host_bytes()?;
                for o in 0..outer {
                    for i in 0..inner {
                        let base = x_off_sz + o * axis * inner + i;
                        let mut acc = is_all;
                        for k in 0..axis {
                            let t = elem_truthy_host(&src_bytes, base + k * inner, x.dtype);
                            if is_all {
                                acc &= t;
                            } else {
                                acc |= t;
                            }
                        }
                        dst[o * inner + i] = u8::from(acc);
                    }
                }
            }
            out.write_from_host_bytes(&dst)?;
        }
        Ok((out_shape, out))
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, FireError, Shape, Strides};

    use super::{
        CUDA_ANY_ALL_SRC, CUDA_INDEX_FILL_SRC, CUDA_INDEX_OOB_CHECK_SRC, CUDA_ISIN_EXACT_SRC,
        CUDA_SCAN_AXIS_SRC, CUDA_TRIL_TRIU_SRC,
    };
    use crate::cuda::ops_dispatch::{
        mock_cuda_thread_launch_count, new_mock_cuda_context, MockCudaContextGuard,
    };
    use crate::{
        execution_stats, run_any_all_cuda, run_cumprod, run_cumsum, run_cumsum_backward,
        run_index_fill, run_isin, run_tril_triu_cuda, StorageBuffer, TensorView,
    };

    fn tv<'a>(b: &'a StorageBuffer, s: &'a Shape, t: &'a Strides, d: DType) -> TensorView<'a> {
        TensorView {
            buf: b,
            shape: s,
            strides: t,
            offset: 0,
            dtype: d,
        }
    }

    #[test]
    fn scan_index_pred_cuda_sources_are_standalone_and_balanced() {
        for (name, src) in [
            ("fire_cuda_isin_exact", CUDA_ISIN_EXACT_SRC),
            ("fire_cuda_scan_axis", CUDA_SCAN_AXIS_SRC),
            ("fire_cuda_index_fill", CUDA_INDEX_FILL_SRC),
            ("fire_cuda_index_oob_check", CUDA_INDEX_OOB_CHECK_SRC),
            ("fire_cuda_tril_triu", CUDA_TRIL_TRIU_SRC),
            ("fire_cuda_any_all", CUDA_ANY_ALL_SRC),
        ] {
            assert!(!src.contains("#include"), "{name} must have zero #include");
            assert!(!name.contains("fused"), "{name} must not contain 'fused'");
            let sig = format!(r#"extern "C" __global__ void {name}("#);
            assert!(src.contains(&sig), "{name} missing expected signature");
            let (mut stk, mut in_s, mut esc) = (Vec::new(), false, false);
            for ch in src.chars() {
                match (in_s, ch) {
                    (true, _) => (esc, in_s) = (!esc && ch == '\\', esc || ch != '"'),
                    (false, '"') => in_s = true,
                    (false, '{' | '(' | '[') => stk.push(ch),
                    (false, '}') => assert_eq!(stk.pop(), Some('{'), "{name} unbalanced '}}'"),
                    (false, ')') => assert_eq!(stk.pop(), Some('('), "{name} unbalanced ')'"),
                    (false, ']') => assert_eq!(stk.pop(), Some('['), "{name} unbalanced ']'"),
                    _ => {}
                }
            }
            assert!(!in_s && stk.is_empty(), "{name} unclosed delimiters");
        }
    }

    #[test]
    fn run_isin_cumsum_index_fill_tril_any_all_cuda_parity_and_launches() {
        let ord = 943usize;
        let ctx = new_mock_cuda_context(ord).expect("mock cuda");
        let _guard = MockCudaContextGuard::install(ord, ctx.clone());

        // 1. Exact 64-bit integer & mixed (I64, F64) isin (values > 2^53 and > 2^24)
        let big = (1i64 << 55) + 1;
        let e_bytes: Vec<u8> = [big, big + 1, 16_777_217i64, -5]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let t_bytes: Vec<u8> = [big, 16_777_217i64]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let (esh, est) = (Shape::new(&[4]), Strides::new(&[1]));
        let (tsh, tst) = (Shape::new(&[2]), Strides::new(&[1]));
        let eb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&e_bytes).expect("e"));
        let tb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&t_bytes).expect("t"));
        let lb = mock_cuda_thread_launch_count();
        let cb = execution_stats().cuda_ops;
        let res = run_isin(
            tv(&eb, &esh, &est, DType::I64),
            tv(&tb, &tsh, &tst, DType::I64),
            false,
        )
        .expect("isin");
        let inv = run_isin(
            tv(&eb, &esh, &est, DType::I64),
            tv(&tb, &tsh, &tst, DType::I64),
            true,
        )
        .expect("isin inv");
        assert_eq!(res.copy_to_host_bytes().expect("d2h"), vec![1, 0, 1, 0]);
        assert_eq!(inv.copy_to_host_bytes().expect("d2h"), vec![0, 1, 0, 1]);
        assert_eq!(mock_cuda_thread_launch_count(), lb + 2);
        assert!(execution_stats().cuda_ops >= cb + 2);

        // Mixed (I64, F32): 16_777_217i64 != 16_777_216.0f32
        let tf_bytes: Vec<u8> = [16_777_216.0f32, -5.0f32]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let tfb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&tf_bytes).expect("tf"));
        let mix = run_isin(
            tv(&eb, &esh, &est, DType::I64),
            tv(&tfb, &tsh, &tst, DType::F32),
            false,
        )
        .expect("mixed isin");
        assert_eq!(mix.copy_to_host_bytes().expect("d2h"), vec![0, 0, 0, 1]);

        // 2. cumsum, cumsum_backward, cumprod (float + i64)
        let x_bytes: Vec<u8> = [1i64, 2, 3, 4, 5, 6]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        let (xsh, xst) = (Shape::new(&[2, 3]), Strides::new(&[3, 1]));
        let xb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&x_bytes).expect("x"));
        let xv = tv(&xb, &xsh, &xst, DType::I64);
        let cs = run_cumsum(xv, 1).expect("cumsum");
        let cs_bwd = run_cumsum_backward(xv, 1).expect("cumsum_bwd");
        let cp = run_cumprod(xv, 1).expect("cumprod");
        let to_i64s = |b: &StorageBuffer| -> Vec<i64> {
            b.copy_to_host_bytes()
                .expect("d2h")
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(i64::from_le_bytes)
                .collect()
        };
        assert_eq!(to_i64s(&cs), vec![1, 3, 6, 4, 9, 15]);
        assert_eq!(to_i64s(&cs_bwd), vec![6, 5, 3, 15, 11, 6]);
        assert_eq!(to_i64s(&cp), vec![1, 2, 6, 4, 20, 120]);

        // 3. index_fill (negative index + OOB error)
        let idx_bytes: Vec<u8> = [-1i32, 0].into_iter().flat_map(i32::to_le_bytes).collect();
        let ib = StorageBuffer::Cuda(ctx.alloc_from_bytes(&idx_bytes).expect("idx"));
        let filled = run_index_fill(xv, 1, tv(&ib, &tsh, &tst, DType::I32), -9.0).expect("fill");
        assert_eq!(to_i64s(&filled), vec![-9, 2, -9, -9, 5, -9]);
        let bad_idx_bytes: Vec<u8> = [9i32].into_iter().flat_map(i32::to_le_bytes).collect();
        let bib = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bad_idx_bytes).expect("bad idx"));
        let (bsh, bst) = (Shape::new(&[1]), Strides::new(&[1]));
        assert!(matches!(
            run_index_fill(xv, 1, tv(&bib, &bsh, &bst, DType::I32), 0.0),
            Err(FireError::OutOfBounds(_))
        ));

        // 4. tril / triu
        let tr_in: Vec<u8> = [1i32, 2, 3, 4, 5, 6, 7, 8, 9]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let (trsh, trst) = (Shape::new(&[3, 3]), Strides::new(&[3, 1]));
        let trb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&tr_in).expect("tr"));
        let tril_out =
            run_tril_triu_cuda(tv(&trb, &trsh, &trst, DType::I32), 0, false).expect("tril");
        let triu_out =
            run_tril_triu_cuda(tv(&trb, &trsh, &trst, DType::I32), 1, true).expect("triu");
        let to_i32s = |b: &StorageBuffer| -> Vec<i32> {
            b.copy_to_host_bytes()
                .expect("d2h")
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(i32::from_le_bytes)
                .collect()
        };
        assert_eq!(to_i32s(&tril_out), vec![1, 0, 0, 4, 5, 0, 7, 8, 9]);
        assert_eq!(to_i32s(&triu_out), vec![0, 2, 3, 0, 0, 6, 0, 0, 0]);

        // 5. any / all (-0.0 is falsy, NaN is truthy, dim reduction + global)
        let f_in: Vec<u8> = [-0.0f32, 0.0, f32::NAN, -0.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let (fsh, fst) = (Shape::new(&[2, 2]), Strides::new(&[2, 1]));
        let fb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f_in).expect("f"));
        let fv = tv(&fb, &fsh, &fst, DType::F32);
        let (sa, any_all) = run_any_all_cuda(fv, None, false, false).expect("any");
        let (sl, all_all) = run_any_all_cuda(fv, None, false, true).expect("all");
        let (sd, any_d1) = run_any_all_cuda(fv, Some(1), true, false).expect("any_dim");
        assert_eq!(sa.dims(), &[] as &[usize]);
        assert_eq!(sl.dims(), &[] as &[usize]);
        assert_eq!(sd.dims(), &[2, 1]);
        assert_eq!(any_all.copy_to_host_bytes().expect("d2h"), vec![1]);
        assert_eq!(all_all.copy_to_host_bytes().expect("d2h"), vec![0]);
        assert_eq!(any_d1.copy_to_host_bytes().expect("d2h"), vec![0, 1]);

        // 6. Audit regressions: keepdim global any_all, empty-axis any_all, empty-work OOB index_fill,
        //    and non-contiguous run_int_unary_cuda.
        let (sak, any_keep) = run_any_all_cuda(fv, None, true, false).expect("any keepdim");
        assert_eq!(sak.dims(), &[1, 1]);
        assert_eq!(any_keep.copy_to_host_bytes().expect("d2h"), vec![1]);

        let empty_b = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
        let (esh, est) = (Shape::new(&[2, 0]), Strides::new(&[0, 1]));
        let ev = tv(&empty_b, &esh, &est, DType::Bool);
        let (s_ea, ea) = run_any_all_cuda(ev, Some(1), false, false).expect("empty any");
        let (s_el, el) = run_any_all_cuda(ev, Some(1), false, true).expect("empty all");
        assert_eq!(s_ea.dims(), &[2]);
        assert_eq!(s_el.dims(), &[2]);
        assert_eq!(ea.copy_to_host_bytes().expect("d2h"), vec![0, 0]);
        assert_eq!(el.copy_to_host_bytes().expect("d2h"), vec![1, 1]);
        assert!(matches!(
            run_index_fill(ev, 0, tv(&bib, &bsh, &bst, DType::I32), 0.0),
            Err(FireError::OutOfBounds(_))
        ));

        let mat_in: Vec<u8> = [1i32, 2, 3, 4]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        let mat_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mat_in).expect("mat"));
        let (msh, mst_t) = (Shape::new(&[2, 2]), Strides::new(&[1, 2]));
        let neg_t =
            crate::run_int_unary_cuda(crate::UnaryOp::Neg, tv(&mat_b, &msh, &mst_t, DType::I32))
                .expect("non-contig neg");
        assert_eq!(to_i32s(&neg_t), vec![-1, -3, -2, -4]);
    }
}
