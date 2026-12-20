//! On-device CUDA dynamic FP8 tensorwise quantization kernels (`fire_cuda_fp8_amax`,
//! `fire_cuda_fp8_quant_cast`, `fire_cuda_fp8_quant_cast_t`) with zero D2H host syncs.

use fire_types::{DType, FireError, FireResult};

use super::{
    arg_ptr, checked_u32, checked_u64, grid_1d_strided, is_mock_cuda, BLOCK_1D, MAX_GRID_X,
};
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

const FP8_AMAX_MAX_BLOCKS: usize = 1024;
const FP8_EPS: f64 = 1e-12;
const FP8_E4M3_MAX: f64 = 448.0;
const FP8_E5M2_MAX: f64 = 57344.0;

/// Standalone NVRTC CUDA C++ source for on-device FP8 dynamic tensorwise quantization
/// (`fire_cuda_fp8_amax`, `fire_cuda_fp8_quant_cast`, `fire_cuda_fp8_quant_cast_t`) with zero
/// `#include` directives.
pub const CUDA_FP8_QUANT_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ unsigned int fire_fp8_umax(unsigned int a, unsigned int b) {
    return (a > b) ? a : b;
}

__device__ __forceinline__ unsigned int fire_fp8_abs_bits(float v) {
    unsigned int u = __float_as_uint(v) & 0x7FFFFFFFu;
    if (u > 0x7F800000u) {
        u = 0x7FC00000u;
    }
    return u;
}

__device__ __forceinline__ unsigned int fire_fp8_abs_u16_pair(unsigned int pair, int in_dt) {
    unsigned short lo = (unsigned short)(pair & 0xFFFFu);
    unsigned short hi = (unsigned short)(pair >> 16u);
    float f0 = (in_dt == 1) ? fire_f16_to_f32(lo) : fire_bf16_to_f32(lo);
    float f1 = (in_dt == 1) ? fire_f16_to_f32(hi) : fire_bf16_to_f32(hi);
    return fire_fp8_umax(fire_fp8_abs_bits(f0), fire_fp8_abs_bits(f1));
}

__device__ __forceinline__ unsigned char fire_fp8_quant_elem(
    float v,
    float scale,
    float fp8_max,
    int out_dt
) {
    float vs = v * scale;
    float q = (isnan(v) || isnan(vs)) ? vs : fminf(fmaxf(vs, -fp8_max), fp8_max);
    return (out_dt == 3) ? fire_f32_to_f8e4m3fn(q) : fire_f32_to_f8e5m2(q);
}

__device__ __forceinline__ unsigned int fire_fp8_quant_u16_quad(
    unsigned int p0,
    unsigned int p1,
    float scale,
    float fp8_max,
    int in_dt,
    int out_dt
) {
    unsigned short h0 = (unsigned short)(p0 & 0xFFFFu);
    unsigned short h1 = (unsigned short)(p0 >> 16u);
    unsigned short h2 = (unsigned short)(p1 & 0xFFFFu);
    unsigned short h3 = (unsigned short)(p1 >> 16u);
    float f0 = (in_dt == 1) ? fire_f16_to_f32(h0) : fire_bf16_to_f32(h0);
    float f1 = (in_dt == 1) ? fire_f16_to_f32(h1) : fire_bf16_to_f32(h1);
    float f2 = (in_dt == 1) ? fire_f16_to_f32(h2) : fire_bf16_to_f32(h2);
    float f3 = (in_dt == 1) ? fire_f16_to_f32(h3) : fire_bf16_to_f32(h3);
    unsigned int b0 = (unsigned int)fire_fp8_quant_elem(f0, scale, fp8_max, out_dt);
    unsigned int b1 = (unsigned int)fire_fp8_quant_elem(f1, scale, fp8_max, out_dt);
    unsigned int b2 = (unsigned int)fire_fp8_quant_elem(f2, scale, fp8_max, out_dt);
    unsigned int b3 = (unsigned int)fire_fp8_quant_elem(f3, scale, fp8_max, out_dt);
    return b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
}

extern "C" __global__ void fire_cuda_fp8_amax(
    const unsigned char* __restrict__ x,
    unsigned int* __restrict__ amax_bits,
    unsigned long long x_off,
    unsigned long long n,
    int in_dt
) {
    unsigned int tid = threadIdx.x;
    unsigned long long gid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)tid;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    unsigned int local_max = 0u;

    if (in_dt == 0) {
        const unsigned char* base = x + x_off * 4ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL) {
            unsigned long long n_vec = n >> 2ULL;
            const float4* xv = (const float4*)base;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                float4 v = xv[i];
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.x));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.y));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.z));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(v.w));
            }
            unsigned long long tail = n_vec << 2ULL;
            const float* xf = (const float*)base;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(xf[i]));
            }
        } else {
            const float* xf = (const float*)base;
            for (unsigned long long i = gid; i < n; i += stride) {
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(xf[i]));
            }
        }
    } else {
        const unsigned char* base = x + x_off * 2ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL) {
            unsigned long long n_vec = n >> 3ULL;
            const uint4* xv = (const uint4*)base;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                uint4 v = xv[i];
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.x, in_dt));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.y, in_dt));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.z, in_dt));
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_u16_pair(v.w, in_dt));
            }
            unsigned long long tail = n_vec << 3ULL;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(fv));
            }
        } else {
            for (unsigned long long i = gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                local_max = fire_fp8_umax(local_max, fire_fp8_abs_bits(fv));
            }
        }
    }

    __shared__ unsigned int sm[8];
    unsigned int lane = tid & 31u;
    unsigned int wid = tid >> 5u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        unsigned int other = __shfl_down_sync(0xffffffffu, local_max, off);
        local_max = fire_fp8_umax(local_max, other);
    }
    if (lane == 0u) {
        sm[wid] = local_max;
    }
    __syncthreads();

    if (wid == 0u) {
        unsigned int blk = (lane < 8u) ? sm[lane] : 0u;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            unsigned int other = __shfl_down_sync(0xffffffffu, blk, off);
            blk = fire_fp8_umax(blk, other);
        }
        if (tid == 0u) {
            atomicMax(amax_bits, blk);
        }
    }
}

extern "C" __global__ void fire_cuda_fp8_quant_cast(
    const unsigned char* __restrict__ x,
    const unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ out,
    float* __restrict__ inv_scale_out,
    unsigned long long x_off,
    unsigned long long n,
    float fp8_max,
    int in_dt,
    int out_dt
) {
    double amax = (double)__uint_as_float(*amax_bits);
    double clamped = isnan(amax) ? amax : (amax > 1e-12 ? amax : 1e-12);
    double scale_d = (double)fp8_max / clamped;
    float scale = (float)scale_d;
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        inv_scale_out[0] = (float)(1.0 / scale_d);
    }

    unsigned long long gid =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x +
        (unsigned long long)threadIdx.x;
    unsigned long long stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;

    if (in_dt == 0) {
        const unsigned char* base = x + x_off * 4ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL &&
            (((unsigned long long)out) & 3ULL) == 0ULL) {
            unsigned long long n_vec = n >> 2ULL;
            const float4* xv = (const float4*)base;
            uchar4* ov = (uchar4*)out;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                float4 v = xv[i];
                uchar4 q4;
                q4.x = fire_fp8_quant_elem(v.x, scale, fp8_max, out_dt);
                q4.y = fire_fp8_quant_elem(v.y, scale, fp8_max, out_dt);
                q4.z = fire_fp8_quant_elem(v.z, scale, fp8_max, out_dt);
                q4.w = fire_fp8_quant_elem(v.w, scale, fp8_max, out_dt);
                ov[i] = q4;
            }
            unsigned long long tail = n_vec << 2ULL;
            const float* xf = (const float*)base;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                out[i] = fire_fp8_quant_elem(xf[i], scale, fp8_max, out_dt);
            }
        } else {
            const float* xf = (const float*)base;
            for (unsigned long long i = gid; i < n; i += stride) {
                out[i] = fire_fp8_quant_elem(xf[i], scale, fp8_max, out_dt);
            }
        }
    } else {
        const unsigned char* base = x + x_off * 2ULL;
        if ((((unsigned long long)base) & 15ULL) == 0ULL &&
            (((unsigned long long)out) & 7ULL) == 0ULL) {
            unsigned long long n_vec = n >> 3ULL;
            const uint4* xv = (const uint4*)base;
            uint2* ov = (uint2*)out;
            for (unsigned long long i = gid; i < n_vec; i += stride) {
                uint4 v = xv[i];
                uint2 q8;
                q8.x = fire_fp8_quant_u16_quad(v.x, v.y, scale, fp8_max, in_dt, out_dt);
                q8.y = fire_fp8_quant_u16_quad(v.z, v.w, scale, fp8_max, in_dt, out_dt);
                ov[i] = q8;
            }
            unsigned long long tail = n_vec << 3ULL;
            for (unsigned long long i = tail + gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                out[i] = fire_fp8_quant_elem(fv, scale, fp8_max, out_dt);
            }
        } else {
            for (unsigned long long i = gid; i < n; i += stride) {
                float fv = fire_load_elem(x, x_off + i, in_dt);
                out[i] = fire_fp8_quant_elem(fv, scale, fp8_max, out_dt);
            }
        }
    }
}

extern "C" __global__ void fire_cuda_fp8_quant_cast_t(
    const unsigned char* __restrict__ x,
    const unsigned int* __restrict__ amax_bits,
    unsigned char* __restrict__ out,
    float* __restrict__ inv_scale_out,
    unsigned long long x_off,
    unsigned long long rows,
    unsigned long long cols,
    float fp8_max,
    int in_dt,
    int out_dt
) {
    __shared__ unsigned char tile[32][33];

    double amax = (double)__uint_as_float(*amax_bits);
    double clamped = isnan(amax) ? amax : (amax > 1e-12 ? amax : 1e-12);
    double scale_d = (double)fp8_max / clamped;
    float scale = (float)scale_d;
    if (blockIdx.x == 0u && blockIdx.y == 0u && threadIdx.x == 0u && threadIdx.y == 0u) {
        inv_scale_out[0] = (float)(1.0 / scale_d);
    }

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned long long in_col =
        (unsigned long long)blockIdx.x * 32ULL + (unsigned long long)tx;
    unsigned long long out_row_base = (unsigned long long)blockIdx.x * 32ULL;
    unsigned long long y_step = (unsigned long long)gridDim.y * 32ULL;

    for (unsigned long long row_base = (unsigned long long)blockIdx.y * 32ULL;
         row_base < rows;
         row_base += y_step) {
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            unsigned int r_local = ty + k * 8u;
            unsigned long long in_row = row_base + (unsigned long long)r_local;
            if (in_row < rows && in_col < cols) {
                float v = fire_load_elem(x, x_off + in_row * cols + in_col, in_dt);
                tile[r_local][tx] = fire_fp8_quant_elem(v, scale, fp8_max, out_dt);
            }
        }
        __syncthreads();

        unsigned long long out_col = row_base + (unsigned long long)tx;
        #pragma unroll
        for (unsigned int k = 0u; k < 4u; ++k) {
            unsigned int c_local = ty + k * 8u;
            unsigned long long out_row = out_row_base + (unsigned long long)c_local;
            if (out_row < cols && out_col < rows) {
                out[out_row * rows + out_col] = tile[tx][c_local];
            }
        }
        if (row_base + y_step < rows) {
            __syncthreads();
        }
    }
}
"#
);

#[allow(clippy::too_many_arguments)]
fn mock_fp8_quantize_fill(
    x_buf: &CudaBuffer,
    x_off: usize,
    in_dtype: DType,
    fp8_dtype: DType,
    fp8_max: f32,
    transpose_dims: Option<(usize, usize)>,
    n: usize,
    out_buf: &mut CudaBuffer,
    inv_scale_buf: &mut CudaBuffer,
) -> FireResult<()> {
    let x_raw = x_buf.read_to_host_bytes()?;
    let mut amax_bits = 0u32;
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let v = crate::cpu::read_float_at(&x_raw, in_dtype, x_off + i)?;
        let mut u = v.to_bits() & 0x7FFF_FFFF;
        if u > 0x7F80_0000 {
            u = 0x7FC0_0000;
        }
        if u > amax_bits {
            amax_bits = u;
        }
        vals.push(v);
    }
    let amax = f64::from(f32::from_bits(amax_bits));
    let clamped = if amax.is_nan() {
        amax
    } else {
        amax.max(FP8_EPS)
    };
    let scale_d = f64::from(fp8_max) / clamped;
    let scale = scale_d as f32;
    let inv_scale = (1.0_f64 / scale_d) as f32;

    let quant = |v: f32| -> u8 {
        let vs = v * scale;
        let q = if v.is_nan() || vs.is_nan() {
            vs
        } else {
            vs.clamp(-fp8_max, fp8_max)
        };
        match fp8_dtype {
            DType::F8E4M3Fn => DType::f32_to_f8e4m3fn_bits(q),
            DType::F8E5M2 => DType::f32_to_f8e5m2_bits(q),
            _ => unreachable!("validated fp8_dtype"),
        }
    };

    let out = if let Some((rows, cols)) = transpose_dims {
        let mut t = vec![0u8; n];
        for r in 0..rows {
            for c in 0..cols {
                t[c * rows + r] = quant(vals[r * cols + c]);
            }
        }
        t
    } else {
        vals.into_iter().map(quant).collect()
    };

    out_buf.write_from_host_bytes(&out)?;
    inv_scale_buf.write_from_host_bytes(&inv_scale.to_le_bytes())
}

impl CudaContext {
    /// Dynamically quantizes an `F32`/`F16`/`BF16` CUDA tensor into `F8E4M3Fn` or `F8E5M2`
    /// entirely on-device with zero D2H host syncs, returning `(fp8_out, inv_scale_f32_buf)`.
    ///
    /// When `transpose` is `true`, requires a 2D `[M, N]` input and writes contiguous `[N, M]`
    /// quantized FP8 bytes via shared-memory tiled transpose.
    pub fn run_fp8_quantize(
        &self,
        x: TensorView<'_>,
        fp8_dtype: DType,
        transpose: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fp8_quantize";
        let mut in_dt = match x.dtype {
            DType::F32 => 0i32,
            DType::F16 => 1i32,
            DType::BF16 => 2i32,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: input dtype must be F32, F16, or BF16, got {other}"
                )));
            }
        };
        let (mut out_dt, fp8_max_f64) = match fp8_dtype {
            DType::F8E4M3Fn => (3i32, FP8_E4M3_MAX),
            DType::F8E5M2 => (4i32, FP8_E5M2_MAX),
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: target fp8_dtype must be F8E4M3Fn or F8E5M2, got {other}"
                )));
            }
        };
        if transpose && x.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: transpose requires 2D input [M, N], got {}",
                x.shape
            )));
        }

        let n = x.shape.checked_numel()?;
        let (x_ref, x_off_sz) = self.ensure_contiguous_cuda_nc(x, OP, "x")?;
        let mut fp8_max = fp8_max_f64 as f32;

        if n == 0 {
            let inv_scale = (FP8_EPS / fp8_max_f64) as f32;
            let out_buf = self.pool.alloc_zeroed(0)?;
            let inv_scale_buf = self.pool.alloc_from_bytes(&inv_scale.to_le_bytes())?;
            return Ok((out_buf, inv_scale_buf));
        }

        let amax_buf = self.pool.alloc_zeroed(std::mem::size_of::<u32>())?;
        let mut inv_scale_buf = self.pool.alloc_uninit(std::mem::size_of::<f32>())?;
        let mut out_buf = self.pool.alloc_uninit(n)?;

        let vec_elems = if x.dtype == DType::F32 {
            4usize
        } else {
            8usize
        };
        let n_vec = n.div_ceil(vec_elems);
        let grid_amax_x = checked_u32(
            n_vec
                .div_ceil(BLOCK_1D as usize)
                .clamp(1, FP8_AMAX_MAX_BLOCKS),
            OP,
            "grid_amax_x",
        )?;

        let mut x_ptr = x_ref.device_ptr();
        let mut amax_ptr = amax_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut inv_scale_ptr = inv_scale_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;

        let mut amax_args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut amax_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut in_dt),
        ];
        // SAFETY: `x_ptr` and `amax_ptr` belong to `self.pool` with validated capacities;
        // `amax_buf` is 4-byte zero-initialized; `amax_args` matches `fire_cuda_fp8_amax`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fp8_amax",
                CUDA_FP8_QUANT_SRC,
                &[],
                [grid_amax_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut amax_args,
            )?;
        }

        if transpose {
            let rows = x.shape.dims()[0];
            let cols = x.shape.dims()[1];
            let mut rows_u64 = checked_u64(rows, OP, "rows")?;
            let mut cols_u64 = checked_u64(cols, OP, "cols")?;
            let grid_x = checked_u32(cols.div_ceil(32).max(1), OP, "grid_x")?;
            let grid_y = checked_u32(rows.div_ceil(32).clamp(1, MAX_GRID_X), OP, "grid_y")?;
            let mut cast_t_args = [
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut amax_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut inv_scale_ptr),
                arg_ptr(&mut x_off),
                arg_ptr(&mut rows_u64),
                arg_ptr(&mut cols_u64),
                arg_ptr(&mut fp8_max),
                arg_ptr(&mut in_dt),
                arg_ptr(&mut out_dt),
            ];
            // SAFETY: All device pointers belong to `self.pool` with validated capacities;
            // `cast_t_args` matches `fire_cuda_fp8_quant_cast_t` on the same FIFO stream.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_fp8_quant_cast_t",
                    CUDA_FP8_QUANT_SRC,
                    &[],
                    [grid_x, grid_y, 1],
                    [32, 8, 1],
                    0,
                    &mut cast_t_args,
                )?;
            }
        } else {
            let grid_cast = grid_1d_strided(n_vec, OP)?;
            let mut cast_args = [
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut amax_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut inv_scale_ptr),
                arg_ptr(&mut x_off),
                arg_ptr(&mut n_u64),
                arg_ptr(&mut fp8_max),
                arg_ptr(&mut in_dt),
                arg_ptr(&mut out_dt),
            ];
            // SAFETY: All device pointers belong to `self.pool` with validated capacities;
            // `cast_args` matches `fire_cuda_fp8_quant_cast` on the same FIFO stream.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_fp8_quant_cast",
                    CUDA_FP8_QUANT_SRC,
                    &[],
                    grid_cast,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut cast_args,
                )?;
            }
        }

        if is_mock_cuda(self)
            && !crate::cuda::async_rt::current_cuda_stream(self.ordinal).is_capturing()
        {
            let t_dims = if transpose {
                Some((x.shape.dims()[0], x.shape.dims()[1]))
            } else {
                None
            };
            mock_fp8_quantize_fill(
                x_ref.as_buf(),
                x_off_sz,
                x.dtype,
                fp8_dtype,
                fp8_max,
                t_dims,
                n,
                &mut out_buf,
                &mut inv_scale_buf,
            )?;
        }

        Ok((out_buf, inv_scale_buf))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::new_mock_cuda_context;
    use crate::StorageBuffer;
    use fire_types::{Shape, Strides};

    #[test]
    fn fp8_quant_cuda_source_is_standalone_and_declares_entries() {
        assert!(!CUDA_FP8_QUANT_SRC.contains("#include"));
        for entry in [
            "fire_cuda_fp8_amax",
            "fire_cuda_fp8_quant_cast",
            "fire_cuda_fp8_quant_cast_t",
        ] {
            assert!(!entry.contains("fused"));
            let sig = format!(r#"extern "C" __global__ void {entry}("#);
            assert!(
                CUDA_FP8_QUANT_SRC.contains(&sig),
                "missing kernel signature {sig}"
            );
        }
    }

    #[test]
    fn run_fp8_quantize_mock_f32_f16_bf16_transpose_and_edge_cases() {
        let ctx = new_mock_cuda_context(71).expect("mock cuda");
        let shape = Shape::new(&[3, 5]);
        let strides = Strides::contiguous(&shape);
        let vals: Vec<f32> = (0..15).map(|i| (i as f32) * 1.5 - 7.0).collect();
        let f32_bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes).expect("alloc"));
        let view = TensorView {
            buf: &buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F32,
        };

        let (q_buf, s_buf) = ctx
            .run_fp8_quantize(view, DType::F8E4M3Fn, false)
            .expect("quant f32->e4m3");
        let q_bytes = q_buf.read_to_host_bytes().expect("q d2h");
        let s_raw = s_buf.read_to_host_bytes().expect("s d2h");
        let inv_scale = f32::from_le_bytes([s_raw[0], s_raw[1], s_raw[2], s_raw[3]]);
        assert_eq!(q_bytes.len(), 15);
        let expected_inv = (14.0_f64 / 448.0_f64) as f32;
        assert!((inv_scale - expected_inv).abs() < 1e-6);

        let (qt_buf, st_buf) = ctx
            .run_fp8_quantize(view, DType::F8E5M2, true)
            .expect("quant transpose f32->e5m2");
        let qt_bytes = qt_buf.read_to_host_bytes().expect("qt d2h");
        let st_raw = st_buf.read_to_host_bytes().expect("st d2h");
        let inv_t = f32::from_le_bytes([st_raw[0], st_raw[1], st_raw[2], st_raw[3]]);
        let (q_e5, _) = ctx
            .run_fp8_quantize(view, DType::F8E5M2, false)
            .expect("quant e5m2");
        let q_e5_bytes = q_e5.read_to_host_bytes().expect("q e5 d2h");
        for r in 0..3 {
            for c in 0..5 {
                assert_eq!(qt_bytes[c * 3 + r], q_e5_bytes[r * 5 + c]);
            }
        }
        assert!((inv_t - (14.0_f64 / 57344.0_f64) as f32).abs() < 1e-8);

        let empty_shape = Shape::new(&[0, 4]);
        let empty_strides = Strides::contiguous(&empty_shape);
        let empty_buf = StorageBuffer::Cuda(ctx.alloc_zeroed(0).expect("empty"));
        let empty_view = TensorView {
            buf: &empty_buf,
            shape: &empty_shape,
            strides: &empty_strides,
            offset: 0,
            dtype: DType::BF16,
        };
        let (eq, es) = ctx
            .run_fp8_quantize(empty_view, DType::F8E4M3Fn, true)
            .expect("empty quant");
        assert_eq!(eq.len(), 0);
        let es_raw = es.read_to_host_bytes().expect("es d2h");
        let empty_inv = f32::from_le_bytes([es_raw[0], es_raw[1], es_raw[2], es_raw[3]]);
        assert_eq!(
            empty_inv.to_bits(),
            ((1e-12_f64 / 448.0_f64) as f32).to_bits()
        );

        let nan_bytes: Vec<u8> = [1.0f32, f32::NAN, -2.0f32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let nan_shape = Shape::new(&[3]);
        let nan_strides = Strides::contiguous(&nan_shape);
        let nan_buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&nan_bytes).expect("nan"));
        let nan_view = TensorView {
            buf: &nan_buf,
            shape: &nan_shape,
            strides: &nan_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let (nq, ns) = ctx
            .run_fp8_quantize(nan_view, DType::F8E4M3Fn, false)
            .expect("nan quant");
        let ns_raw = ns.read_to_host_bytes().expect("ns d2h");
        assert!(f32::from_le_bytes([ns_raw[0], ns_raw[1], ns_raw[2], ns_raw[3]]).is_nan());
        for b in nq.read_to_host_bytes().expect("nq d2h") {
            assert!(DType::f8e4m3fn_bits_to_f32(b).is_nan());
        }

        assert!(ctx
            .run_fp8_quantize(nan_view, DType::F8E4M3Fn, true)
            .is_err());
        assert!(ctx.run_fp8_quantize(view, DType::F32, false).is_err());
    }
}
