//! Single-tensor fused half-split RoPE + unweighted RMSNorm + scale CUDA forward/backward.

use fire_types::{DType, FireError, FireResult};

use super::super::training_pointwise::grid_rows_strided;
use super::super::{
    arg_ptr, checked_elem_bytes, checked_u64, is_mock_cuda, validate_strided_cuda_bounds, BLOCK_1D,
};
use super::{
    mock_rope_rms_norm_bwd_one, mock_rope_rms_norm_fwd_one, resolve_rope_cos_sin_4d_strides,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

const CUDA_ROPE_RMS_NORM_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
extern "C" __global__ void fire_cuda_rope_rms_norm_fwd128(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ out,
    float* __restrict__ rstd_out,
    unsigned long long x_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long x_s2,
    unsigned long long x_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float eps,
    float scale,
    float sin_sign,
    int dtype_code
) {
    (void)dim; (void)x_s3; (void)c_s3; (void)s_s3;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long rows = d0 * d1 * d2;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;

    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (unsigned long long)(threadIdx.x >> 5u);
         row < rows;
         row += step) {
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long x_base = x_off + i0 * x_s0 + i1 * x_s1 + i2 * x_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;
        unsigned long long k0 = (unsigned long long)(lane << 1u);
        unsigned long long k1 = k0 + 1ULL;

        float x1_0 = fire_load_elem(x, x_base + k0, dtype_code);
        float x1_1 = fire_load_elem(x, x_base + k1, dtype_code);
        float x2_0 = fire_load_elem(x, x_base + 64ULL + k0, dtype_code);
        float x2_1 = fire_load_elem(x, x_base + 64ULL + k1, dtype_code);

        float c0 = fire_load_elem(cos_t, c_base + k0, dtype_code);
        float c1 = fire_load_elem(cos_t, c_base + k1, dtype_code);
        float s0 = fire_load_elem(sin_t, s_base + k0, dtype_code) * sin_sign;
        float s1 = fire_load_elem(sin_t, s_base + k1, dtype_code) * sin_sign;

        float r1_0 = x1_0 * c0 + x2_0 * s0;
        float r2_0 = -x1_0 * s0 + x2_0 * c0;
        float r1_1 = x1_1 * c1 + x2_1 * s1;
        float r2_1 = -x1_1 * s1 + x2_1 * c1;

        float sq = r1_0 * r1_0 + r1_1 * r1_1 + r2_0 * r2_0 + r2_1 * r2_1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        float rstd = rsqrtf(sq * (1.0f / 128.0f) + eps);
        if (lane == 0u) {
            rstd_out[row] = rstd;
        }
        float eff = rstd * scale;
        unsigned long long out_base = row * 128ULL;
        fire_store_elem(out, out_base + k0, dtype_code, r1_0 * eff);
        fire_store_elem(out, out_base + k1, dtype_code, r1_1 * eff);
        fire_store_elem(out, out_base + 64ULL + k0, dtype_code, r2_0 * eff);
        fire_store_elem(out, out_base + 64ULL + k1, dtype_code, r2_1 * eff);
    }
}

extern "C" __global__ void fire_cuda_rope_rms_norm_fwd(
    const unsigned char* __restrict__ x,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ out,
    float* __restrict__ rstd_out,
    unsigned long long x_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long x_s0,
    unsigned long long x_s1,
    unsigned long long x_s2,
    unsigned long long x_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float eps,
    float scale,
    float sin_sign,
    int dtype_code
) {
    __shared__ float s_sq[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long half = dim >> 1ULL;
    unsigned long long rows = d0 * d1 * d2;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long x_base = x_off + i0 * x_s0 + i1 * x_s1 + i2 * x_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;

        float local_sq = 0.0f;
        for (unsigned long long k = (unsigned long long)tid; k < half; k += 256ULL) {
            float x1 = fire_load_elem(x, x_base + k * x_s3, dtype_code);
            float x2 = fire_load_elem(x, x_base + (k + half) * x_s3, dtype_code);
            float c = fire_load_elem(cos_t, c_base + k * c_s3, dtype_code);
            float s = fire_load_elem(sin_t, s_base + k * s_s3, dtype_code) * sin_sign;
            float r1 = x1 * c + x2 * s;
            float r2 = -x1 * s + x2 * c;
            local_sq += r1 * r1 + r2 * r2;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_sq += __shfl_down_sync(0xffffffffu, local_sq, off);
        }
        if (lane == 0u) {
            s_sq[warp_id] = local_sq;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float w_sq = (lane < 8u) ? s_sq[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                w_sq += __shfl_down_sync(0xffffffffu, w_sq, off);
            }
            if (lane == 0u) {
                float rstd = rsqrtf(w_sq / (float)dim + eps);
                s_sq[0] = rstd;
                rstd_out[row] = rstd;
            }
        }
        __syncthreads();

        float eff = s_sq[0] * scale;
        unsigned long long out_base = row * dim;
        for (unsigned long long k = (unsigned long long)tid; k < half; k += 256ULL) {
            float x1 = fire_load_elem(x, x_base + k * x_s3, dtype_code);
            float x2 = fire_load_elem(x, x_base + (k + half) * x_s3, dtype_code);
            float c = fire_load_elem(cos_t, c_base + k * c_s3, dtype_code);
            float s = fire_load_elem(sin_t, s_base + k * s_s3, dtype_code) * sin_sign;
            float r1 = x1 * c + x2 * s;
            float r2 = -x1 * s + x2 * c;
            fire_store_elem(out, out_base + k, dtype_code, r1 * eff);
            fire_store_elem(out, out_base + k + half, dtype_code, r2 * eff);
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_cuda_rope_rms_norm_bwd128(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ y,
    const float* __restrict__ rstd_in,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long y_off,
    unsigned long long rstd_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long go_s0,
    unsigned long long go_s1,
    unsigned long long go_s2,
    unsigned long long go_s3,
    unsigned long long y_s0,
    unsigned long long y_s1,
    unsigned long long y_s2,
    unsigned long long y_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float scale,
    float sin_sign,
    int dtype_code
) {
    (void)dim; (void)go_s3; (void)y_s3; (void)c_s3; (void)s_s3;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long rows = d0 * d1 * d2;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    float inv_scale = (scale != 0.0f && isfinite(1.0f / scale)) ? (1.0f / scale) : 0.0f;

    for (unsigned long long row = (unsigned long long)blockIdx.x * (unsigned long long)warps + (unsigned long long)(threadIdx.x >> 5u);
         row < rows;
         row += step) {
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long go_base = go_off + i0 * go_s0 + i1 * go_s1 + i2 * go_s2;
        unsigned long long y_base = y_off + i0 * y_s0 + i1 * y_s1 + i2 * y_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;
        unsigned long long k0 = (unsigned long long)(lane << 1u);
        unsigned long long k1 = k0 + 1ULL;

        float u1_0 = fire_load_elem(y, y_base + k0, dtype_code) * inv_scale;
        float u1_1 = fire_load_elem(y, y_base + k1, dtype_code) * inv_scale;
        float u2_0 = fire_load_elem(y, y_base + 64ULL + k0, dtype_code) * inv_scale;
        float u2_1 = fire_load_elem(y, y_base + 64ULL + k1, dtype_code) * inv_scale;

        float gy1_0 = fire_load_elem(grad_out, go_base + k0, dtype_code);
        float gy1_1 = fire_load_elem(grad_out, go_base + k1, dtype_code);
        float gy2_0 = fire_load_elem(grad_out, go_base + 64ULL + k0, dtype_code);
        float gy2_1 = fire_load_elem(grad_out, go_base + 64ULL + k1, dtype_code);

        float dot = gy1_0 * u1_0 + gy1_1 * u1_1 + gy2_0 * u2_0 + gy2_1 * u2_1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }
        float delta = dot * (1.0f / 128.0f);
        float sr = scale * rstd_in[rstd_off + row];

        float gr1_0 = sr * (gy1_0 - u1_0 * delta);
        float gr1_1 = sr * (gy1_1 - u1_1 * delta);
        float gr2_0 = sr * (gy2_0 - u2_0 * delta);
        float gr2_1 = sr * (gy2_1 - u2_1 * delta);

        float c0 = fire_load_elem(cos_t, c_base + k0, dtype_code);
        float c1 = fire_load_elem(cos_t, c_base + k1, dtype_code);
        float s0 = fire_load_elem(sin_t, s_base + k0, dtype_code) * sin_sign;
        float s1 = fire_load_elem(sin_t, s_base + k1, dtype_code) * sin_sign;

        unsigned long long gx_base = row * 128ULL;
        fire_store_elem(grad_x, gx_base + k0, dtype_code, gr1_0 * c0 - gr2_0 * s0);
        fire_store_elem(grad_x, gx_base + k1, dtype_code, gr1_1 * c1 - gr2_1 * s1);
        fire_store_elem(grad_x, gx_base + 64ULL + k0, dtype_code, gr1_0 * s0 + gr2_0 * c0);
        fire_store_elem(grad_x, gx_base + 64ULL + k1, dtype_code, gr1_1 * s1 + gr2_1 * c1);
    }
}

extern "C" __global__ void fire_cuda_rope_rms_norm_bwd(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ y,
    const float* __restrict__ rstd_in,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    unsigned char* __restrict__ grad_x,
    unsigned long long go_off,
    unsigned long long y_off,
    unsigned long long rstd_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long d0,
    unsigned long long d1,
    unsigned long long d2,
    unsigned long long dim,
    unsigned long long go_s0,
    unsigned long long go_s1,
    unsigned long long go_s2,
    unsigned long long go_s3,
    unsigned long long y_s0,
    unsigned long long y_s1,
    unsigned long long y_s2,
    unsigned long long y_s3,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long c_s2,
    unsigned long long c_s3,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long s_s2,
    unsigned long long s_s3,
    float scale,
    float sin_sign,
    int dtype_code
) {
    __shared__ float s_dot[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp_id = tid >> 5u;
    unsigned long long half = dim >> 1ULL;
    unsigned long long rows = d0 * d1 * d2;
    float inv_scale = (scale == 0.0f) ? 0.0f : (1.0f / scale);
    int zero_grad = (scale == 0.0f || !isfinite(inv_scale)) ? 1 : 0;

    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < rows;
         row += (unsigned long long)gridDim.x) {
        unsigned long long gx_base = row * dim;
        if (zero_grad != 0) {
            for (unsigned long long j = (unsigned long long)tid; j < dim; j += 256ULL) {
                fire_store_elem(grad_x, gx_base + j, dtype_code, 0.0f);
            }
            continue;
        }
        unsigned long long i2 = row % d2;
        unsigned long long tmp = row / d2;
        unsigned long long i1 = tmp % d1;
        unsigned long long i0 = tmp / d1;

        unsigned long long go_base = go_off + i0 * go_s0 + i1 * go_s1 + i2 * go_s2;
        unsigned long long y_base = y_off + i0 * y_s0 + i1 * y_s1 + i2 * y_s2;
        unsigned long long c_base = cos_off + i0 * c_s0 + i1 * c_s1 + i2 * c_s2;
        unsigned long long s_base = sin_off + i0 * s_s0 + i1 * s_s1 + i2 * s_s2;

        float local_dot = 0.0f;
        for (unsigned long long j = (unsigned long long)tid; j < dim; j += 256ULL) {
            float uj = fire_load_elem(y, y_base + j * y_s3, dtype_code) * inv_scale;
            float gyj = fire_load_elem(grad_out, go_base + j * go_s3, dtype_code);
            local_dot += gyj * uj;
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_dot += __shfl_down_sync(0xffffffffu, local_dot, off);
        }
        if (lane == 0u) {
            s_dot[warp_id] = local_dot;
        }
        __syncthreads();

        if (warp_id == 0u) {
            float w_dot = (lane < 8u) ? s_dot[lane] : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                w_dot += __shfl_down_sync(0xffffffffu, w_dot, off);
            }
            if (lane == 0u) {
                s_dot[0] = w_dot / (float)dim;
            }
        }
        __syncthreads();

        float delta = s_dot[0];
        float sr = scale * rstd_in[rstd_off + row];
        for (unsigned long long k = (unsigned long long)tid; k < half; k += 256ULL) {
            float u1 = fire_load_elem(y, y_base + k * y_s3, dtype_code) * inv_scale;
            float u2 = fire_load_elem(y, y_base + (k + half) * y_s3, dtype_code) * inv_scale;
            float gy1 = fire_load_elem(grad_out, go_base + k * go_s3, dtype_code);
            float gy2 = fire_load_elem(grad_out, go_base + (k + half) * go_s3, dtype_code);
            float gr1 = sr * (gy1 - u1 * delta);
            float gr2 = sr * (gy2 - u2 * delta);
            float c = fire_load_elem(cos_t, c_base + k * c_s3, dtype_code);
            float s = fire_load_elem(sin_t, s_base + k * s_s3, dtype_code) * sin_sign;
            fire_store_elem(grad_x, gx_base + k, dtype_code, gr1 * c - gr2 * s);
            fire_store_elem(grad_x, gx_base + k + half, dtype_code, gr1 * s + gr2 * c);
        }
        __syncthreads();
    }
}
"#
);

fn validate_4d_even_dims(view: &TensorView<'_>, op: &str, label: &str) -> FireResult<[usize; 4]> {
    if view.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' must be 4D, got {}",
            view.shape
        )));
    }
    let d = view.shape.dims();
    if d[3] < 2 || !d[3].is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' last dim must be positive and even, got {}",
            view.shape
        )));
    }
    Ok([d[0], d[1], d[2], d[3]])
}

impl CudaContext {
    /// Runs fused half-split RoPE + unweighted RMSNorm + scale forward on CUDA (`F32`/`F16`/`BF16`),
    /// returning `(y [D0, D1, D2, D] in x.dtype, rstd [D0, D1, D2] in F32)`.
    pub fn run_rope_rms_norm(
        &self,
        x: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        eps: f32,
        scale: f32,
        conj: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_rope_rms_norm";
        let dims = validate_4d_even_dims(&x, OP, "x")?;
        if cos.dtype != x.dtype || sin.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch x={}, cos={}, sin={}",
                x.dtype, cos.dtype, sin.dtype
            )));
        }
        if cos.shape != sin.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cos shape {} != sin shape {}",
                cos.shape, sin.shape
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: eps must be finite and >= 0, got {eps}"
            )));
        }
        if !scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite, got {scale}"
            )));
        }
        let mut dtype_code = cuda_nanochat_float_dtype_code(x.dtype)?;
        let c_st = resolve_rope_cos_sin_4d_strides(&dims, &cos, OP, "cos")?;
        let s_st = resolve_rope_cos_sin_4d_strides(&dims, &sin, OP, "sin")?;
        let x_buf = self.require_cuda_buf_nc(&x, OP, "x")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        validate_strided_cuda_bounds(x_buf, &x, OP, "x")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;

        let rows = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: row count overflow")))?;
        let numel = rows
            .checked_mul(dims[3])
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel overflow")))?;
        let mut out =
            self.pool
                .alloc_uninit(checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?)?;
        let mut rstd = self
            .pool
            .alloc_uninit(checked_elem_bytes(rows, 4, OP, "rstd")?)?;
        if numel == 0 {
            return Ok((out, rstd));
        }

        let x_st = x.strides.as_slice();
        let mut x_ptr = x_buf.device_ptr();
        let mut cos_ptr = cos_buf.device_ptr();
        let mut sin_ptr = sin_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut rstd_ptr = rstd.device_ptr();
        let mut x_off = checked_u64(x.offset, OP, "x_off")?;
        let mut cos_off = checked_u64(cos.offset, OP, "cos_off")?;
        let mut sin_off = checked_u64(sin.offset, OP, "sin_off")?;
        let mut d0 = checked_u64(dims[0], OP, "d0")?;
        let mut d1 = checked_u64(dims[1], OP, "d1")?;
        let mut d2 = checked_u64(dims[2], OP, "d2")?;
        let mut dim = checked_u64(dims[3], OP, "dim")?;
        let mut x_s0 = checked_u64(x_st[0], OP, "x_s0")?;
        let mut x_s1 = checked_u64(x_st[1], OP, "x_s1")?;
        let mut x_s2 = checked_u64(x_st[2], OP, "x_s2")?;
        let mut x_s3 = checked_u64(x_st[3], OP, "x_s3")?;
        let mut c_s0 = checked_u64(c_st[0], OP, "c_s0")?;
        let mut c_s1 = checked_u64(c_st[1], OP, "c_s1")?;
        let mut c_s2 = checked_u64(c_st[2], OP, "c_s2")?;
        let mut c_s3 = checked_u64(c_st[3], OP, "c_s3")?;
        let mut s_s0 = checked_u64(s_st[0], OP, "s_s0")?;
        let mut s_s1 = checked_u64(s_st[1], OP, "s_s1")?;
        let mut s_s2 = checked_u64(s_st[2], OP, "s_s2")?;
        let mut s_s3 = checked_u64(s_st[3], OP, "s_s3")?;
        let mut eps_f = eps;
        let mut scale_f = scale;
        let mut sin_sign: f32 = if conj { 1.0 } else { -1.0 };

        let warp128 = dims[3] == 128 && x_st[3] == 1 && c_st[3] == 1 && s_st[3] == 1;
        let (kernel, blocks) = if warp128 {
            (
                "fire_cuda_rope_rms_norm_fwd128",
                rows.div_ceil((BLOCK_1D / 32) as usize),
            )
        } else {
            ("fire_cuda_rope_rms_norm_fwd", rows)
        };
        let grid = grid_rows_strided(blocks, OP)?;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut cos_ptr),
            arg_ptr(&mut sin_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut rstd_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut cos_off),
            arg_ptr(&mut sin_off),
            arg_ptr(&mut d0),
            arg_ptr(&mut d1),
            arg_ptr(&mut d2),
            arg_ptr(&mut dim),
            arg_ptr(&mut x_s0),
            arg_ptr(&mut x_s1),
            arg_ptr(&mut x_s2),
            arg_ptr(&mut x_s3),
            arg_ptr(&mut c_s0),
            arg_ptr(&mut c_s1),
            arg_ptr(&mut c_s2),
            arg_ptr(&mut c_s3),
            arg_ptr(&mut s_s0),
            arg_ptr(&mut s_s1),
            arg_ptr(&mut s_s2),
            arg_ptr(&mut s_s3),
            arg_ptr(&mut eps_f),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut sin_sign),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_rope_rms_norm_fwd128` and `fire_cuda_rope_rms_norm_fwd`.
        unsafe {
            self.launch_cached_kernel(
                kernel,
                CUDA_ROPE_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let cos_bytes = cos_buf.read_to_host_bytes()?;
            let sin_bytes = sin_buf.read_to_host_bytes()?;
            mock_rope_rms_norm_fwd_one(
                x_buf, &x, &cos_bytes, cos.offset, c_st, &sin_bytes, sin.offset, s_st, dims, eps,
                scale, sin_sign, dtype_code, &mut out, &mut rstd,
            )?;
        }
        Ok((out, rstd))
    }

    /// Runs fused half-split RoPE + unweighted RMSNorm + scale backward on CUDA from saved output `y`
    /// and saved `rstd`, supporting strided `grad_out` (such as transposed SDPA gradients) with zero copy.
    #[allow(clippy::too_many_arguments)]
    pub fn run_rope_rms_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        y: TensorView<'_>,
        rstd: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        scale: f32,
        conj: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_rope_rms_norm_backward";
        let dims = validate_4d_even_dims(&y, OP, "y")?;
        if grad_out.shape != y.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} != y shape {}",
                grad_out.shape, y.shape
            )));
        }
        if grad_out.dtype != y.dtype || cos.dtype != y.dtype || sin.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: dtype mismatch grad_out={}, y={}, cos={}, sin={}",
                grad_out.dtype, y.dtype, cos.dtype, sin.dtype
            )));
        }
        if rstd.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: rstd must be F32 on CUDA, got {}",
                rstd.dtype
            )));
        }
        let rows = dims[0]
            .checked_mul(dims[1])
            .and_then(|v| v.checked_mul(dims[2]))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: row count overflow")))?;
        if rstd.shape.checked_numel()? != rows {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: rstd numel {} != rows {rows}",
                rstd.shape
            )));
        }
        if cos.shape != sin.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cos shape {} != sin shape {}",
                cos.shape, sin.shape
            )));
        }
        if !scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite, got {scale}"
            )));
        }
        let mut dtype_code = cuda_nanochat_float_dtype_code(y.dtype)?;
        let c_st = resolve_rope_cos_sin_4d_strides(&dims, &cos, OP, "cos")?;
        let s_st = resolve_rope_cos_sin_4d_strides(&dims, &sin, OP, "sin")?;
        let go_buf = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let y_buf = self.require_cuda_buf_nc(&y, OP, "y")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        validate_strided_cuda_bounds(go_buf, &grad_out, OP, "grad_out")?;
        validate_strided_cuda_bounds(y_buf, &y, OP, "y")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;
        let (rstd_ref, rstd_off_sz) = self.ensure_contiguous_cuda_nc(rstd, OP, "rstd")?;

        let numel = rows
            .checked_mul(dims[3])
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel overflow")))?;
        let mut grad_x = self.pool.alloc_uninit(checked_elem_bytes(
            numel,
            y.dtype.byte_size(),
            OP,
            "grad_x",
        )?)?;
        if numel == 0 {
            return Ok(grad_x);
        }

        let go_st = grad_out.strides.as_slice();
        let y_st = y.strides.as_slice();
        let mut go_ptr = go_buf.device_ptr();
        let mut y_ptr = y_buf.device_ptr();
        let mut rstd_ptr = rstd_ref.device_ptr();
        let mut cos_ptr = cos_buf.device_ptr();
        let mut sin_ptr = sin_buf.device_ptr();
        let mut gx_ptr = grad_x.device_ptr();
        let mut go_off = checked_u64(grad_out.offset, OP, "go_off")?;
        let mut y_off = checked_u64(y.offset, OP, "y_off")?;
        let mut rstd_off = checked_u64(rstd_off_sz, OP, "rstd_off")?;
        let mut cos_off = checked_u64(cos.offset, OP, "cos_off")?;
        let mut sin_off = checked_u64(sin.offset, OP, "sin_off")?;
        let mut d0 = checked_u64(dims[0], OP, "d0")?;
        let mut d1 = checked_u64(dims[1], OP, "d1")?;
        let mut d2 = checked_u64(dims[2], OP, "d2")?;
        let mut dim = checked_u64(dims[3], OP, "dim")?;
        let mut go_s0 = checked_u64(go_st[0], OP, "go_s0")?;
        let mut go_s1 = checked_u64(go_st[1], OP, "go_s1")?;
        let mut go_s2 = checked_u64(go_st[2], OP, "go_s2")?;
        let mut go_s3 = checked_u64(go_st[3], OP, "go_s3")?;
        let mut y_s0 = checked_u64(y_st[0], OP, "y_s0")?;
        let mut y_s1 = checked_u64(y_st[1], OP, "y_s1")?;
        let mut y_s2 = checked_u64(y_st[2], OP, "y_s2")?;
        let mut y_s3 = checked_u64(y_st[3], OP, "y_s3")?;
        let mut c_s0 = checked_u64(c_st[0], OP, "c_s0")?;
        let mut c_s1 = checked_u64(c_st[1], OP, "c_s1")?;
        let mut c_s2 = checked_u64(c_st[2], OP, "c_s2")?;
        let mut c_s3 = checked_u64(c_st[3], OP, "c_s3")?;
        let mut s_s0 = checked_u64(s_st[0], OP, "s_s0")?;
        let mut s_s1 = checked_u64(s_st[1], OP, "s_s1")?;
        let mut s_s2 = checked_u64(s_st[2], OP, "s_s2")?;
        let mut s_s3 = checked_u64(s_st[3], OP, "s_s3")?;
        let mut scale_f = scale;
        let mut sin_sign: f32 = if conj { 1.0 } else { -1.0 };

        let warp128 = dims[3] == 128
            && scale != 0.0
            && (1.0f32 / scale).is_finite()
            && go_st[3] == 1
            && y_st[3] == 1
            && c_st[3] == 1
            && s_st[3] == 1;
        let (kernel, blocks) = if warp128 {
            (
                "fire_cuda_rope_rms_norm_bwd128",
                rows.div_ceil((BLOCK_1D / 32) as usize),
            )
        } else {
            ("fire_cuda_rope_rms_norm_bwd", rows)
        };
        let grid = grid_rows_strided(blocks, OP)?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut y_ptr),
            arg_ptr(&mut rstd_ptr),
            arg_ptr(&mut cos_ptr),
            arg_ptr(&mut sin_ptr),
            arg_ptr(&mut gx_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut y_off),
            arg_ptr(&mut rstd_off),
            arg_ptr(&mut cos_off),
            arg_ptr(&mut sin_off),
            arg_ptr(&mut d0),
            arg_ptr(&mut d1),
            arg_ptr(&mut d2),
            arg_ptr(&mut dim),
            arg_ptr(&mut go_s0),
            arg_ptr(&mut go_s1),
            arg_ptr(&mut go_s2),
            arg_ptr(&mut go_s3),
            arg_ptr(&mut y_s0),
            arg_ptr(&mut y_s1),
            arg_ptr(&mut y_s2),
            arg_ptr(&mut y_s3),
            arg_ptr(&mut c_s0),
            arg_ptr(&mut c_s1),
            arg_ptr(&mut c_s2),
            arg_ptr(&mut c_s3),
            arg_ptr(&mut s_s0),
            arg_ptr(&mut s_s1),
            arg_ptr(&mut s_s2),
            arg_ptr(&mut s_s3),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut sin_sign),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_rope_rms_norm_bwd128` and `fire_cuda_rope_rms_norm_bwd`.
        unsafe {
            self.launch_cached_kernel(
                kernel,
                CUDA_ROPE_RMS_NORM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let cos_bytes = cos_buf.read_to_host_bytes()?;
            let sin_bytes = sin_buf.read_to_host_bytes()?;
            mock_rope_rms_norm_bwd_one(
                go_buf,
                &grad_out,
                y_buf,
                &y,
                rstd_ref.as_buf(),
                rstd_off_sz,
                &cos_bytes,
                cos.offset,
                c_st,
                &sin_bytes,
                sin.offset,
                s_st,
                dims,
                scale,
                sin_sign,
                dtype_code,
                &mut grad_x,
            )?;
        }
        Ok(grad_x)
    }
}
