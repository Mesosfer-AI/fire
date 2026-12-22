//! Device-cursor dual QK half-split RoPE + unweighted RMSNorm + scale forward CUDA kernel.

use fire_types::{DType, FireError, FireResult};

use super::super::mock_math::{load_float_elem, store_float_elem};
use super::super::training_pointwise::grid_rows_strided;
use super::super::{
    arg_ptr, checked_elem_bytes, checked_u64, is_mock_cuda, validate_strided_cuda_bounds, BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

/// Standalone NVRTC source defining `fire_cuda_qk_rope_rms_norm_pos_fwd` (34 args), indexing
/// `cos`/`sin` on-device from `cache_seqlens[b] + t` with zero host synchronization.
pub(crate) const CUDA_QK_ROPE_RMS_NORM_POS_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ void fire_qk_rope_pos_head128(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_base,
    unsigned long long row_idx,
    unsigned long long j0,
    unsigned long long j1,
    float c0,
    float c1,
    float s0,
    float s1,
    float eps,
    float scale,
    int dt
) {
    float x1_0 = fire_load_elem(x, x_base + j0, dt);
    float x1_1 = fire_load_elem(x, x_base + j1, dt);
    float x2_0 = fire_load_elem(x, x_base + 64ULL + j0, dt);
    float x2_1 = fire_load_elem(x, x_base + 64ULL + j1, dt);
    float r1_0 = x1_0 * c0 + x2_0 * s0;
    float r2_0 = -x1_0 * s0 + x2_0 * c0;
    float r1_1 = x1_1 * c1 + x2_1 * s1;
    float r2_1 = -x1_1 * s1 + x2_1 * c1;
    float sq = r1_0 * r1_0 + r1_1 * r1_1 + r2_0 * r2_0 + r2_1 * r2_1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    float eff = rsqrtf(sq * (1.0f / 128.0f) + eps) * scale;
    unsigned long long out_base = row_idx * 128ULL;
    fire_store_elem(out, out_base + j0, dt, r1_0 * eff);
    fire_store_elem(out, out_base + j1, dt, r1_1 * eff);
    fire_store_elem(out, out_base + 64ULL + j0, dt, r2_0 * eff);
    fire_store_elem(out, out_base + 64ULL + j1, dt, r2_1 * eff);
}

__device__ __forceinline__ void fire_qk_rope_pos_head_gen(
    const unsigned char* __restrict__ x,
    unsigned char* __restrict__ out,
    unsigned long long x_base,
    unsigned long long row_idx,
    unsigned long long d_dim,
    unsigned long long half_d,
    unsigned int lane,
    const float c_reg[4],
    const float s_reg[4],
    float eps,
    float scale,
    int dt
) {
    float r1[4];
    float r2[4];
    float sq = 0.0f;
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned long long j = (unsigned long long)lane + (unsigned long long)(i * 32u);
        if (j < half_d) {
            float x1 = fire_load_elem(x, x_base + j, dt);
            float x2 = fire_load_elem(x, x_base + half_d + j, dt);
            float a = x1 * c_reg[i] + x2 * s_reg[i];
            float b = -x1 * s_reg[i] + x2 * c_reg[i];
            r1[i] = a;
            r2[i] = b;
            sq += a * a + b * b;
        } else {
            r1[i] = 0.0f;
            r2[i] = 0.0f;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
    }
    float eff = rsqrtf(sq / (float)d_dim + eps) * scale;
    unsigned long long out_base = row_idx * d_dim;
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        unsigned long long j = (unsigned long long)lane + (unsigned long long)(i * 32u);
        if (j < half_d) {
            fire_store_elem(out, out_base + j, dt, r1[i] * eff);
            fire_store_elem(out, out_base + half_d + j, dt, r2[i] * eff);
        }
    }
}

extern "C" __global__ void fire_cuda_qk_rope_rms_norm_pos_fwd(
    const unsigned char* __restrict__ q,
    const unsigned char* __restrict__ k,
    const unsigned char* __restrict__ cos_t,
    const unsigned char* __restrict__ sin_t,
    const int* __restrict__ cache_seqlens,
    unsigned char* __restrict__ yq,
    unsigned char* __restrict__ yk,
    unsigned long long q_off,
    unsigned long long k_off,
    unsigned long long cos_off,
    unsigned long long sin_off,
    unsigned long long pos_off,
    unsigned long long b_dim,
    unsigned long long t_dim,
    unsigned long long h_q,
    unsigned long long h_k,
    unsigned long long d_dim,
    unsigned long long t_rot,
    unsigned long long q_s0,
    unsigned long long q_s1,
    unsigned long long q_s2,
    unsigned long long k_s0,
    unsigned long long k_s1,
    unsigned long long k_s2,
    unsigned long long c_s0,
    unsigned long long c_s1,
    unsigned long long s_s0,
    unsigned long long s_s1,
    unsigned long long pos_s0,
    float eps,
    float scale_q,
    float scale_k,
    float sin_sign,
    int dtype_code
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warps = blockDim.x >> 5u;
    unsigned long long total_bt = b_dim * t_dim;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)warps;
    unsigned long long half_d = d_dim >> 1ULL;

    for (unsigned long long bt = (unsigned long long)blockIdx.x * (unsigned long long)warps
             + (unsigned long long)(threadIdx.x >> 5u);
         bt < total_bt;
         bt += step) {
        unsigned long long b = bt / t_dim;
        unsigned long long t = bt - b * t_dim;
        int pos0 = cache_seqlens[pos_off + b * pos_s0];
        long long abs_t = (long long)pos0 + (long long)t;
        if (abs_t < 0LL) abs_t = 0LL;
        long long max_t = (t_rot > 0ULL) ? ((long long)t_rot - 1LL) : 0LL;
        if (abs_t > max_t) abs_t = max_t;
        unsigned long long u_abs_t = (unsigned long long)abs_t;

        unsigned long long c_base = cos_off + b * c_s0 + u_abs_t * c_s1;
        unsigned long long s_base = sin_off + b * s_s0 + u_abs_t * s_s1;
        unsigned long long q_bt = q_off + b * q_s0 + t * q_s1;
        unsigned long long k_bt = k_off + b * k_s0 + t * k_s1;
        unsigned long long q_row = bt * h_q;
        unsigned long long k_row = bt * h_k;

        if (d_dim == 128ULL) {
            unsigned long long j0 = (unsigned long long)lane;
            unsigned long long j1 = j0 + 32ULL;
            float c0 = fire_load_elem(cos_t, c_base + j0, dtype_code);
            float c1 = fire_load_elem(cos_t, c_base + j1, dtype_code);
            float s0 = fire_load_elem(sin_t, s_base + j0, dtype_code) * sin_sign;
            float s1 = fire_load_elem(sin_t, s_base + j1, dtype_code) * sin_sign;
            for (unsigned long long h = 0ULL; h < h_q; ++h) {
                fire_qk_rope_pos_head128(
                    q, yq, q_bt + h * q_s2, q_row + h, j0, j1,
                    c0, c1, s0, s1, eps, scale_q, dtype_code);
            }
            for (unsigned long long h = 0ULL; h < h_k; ++h) {
                fire_qk_rope_pos_head128(
                    k, yk, k_bt + h * k_s2, k_row + h, j0, j1,
                    c0, c1, s0, s1, eps, scale_k, dtype_code);
            }
        } else {
            float c_reg[4];
            float s_reg[4];
            #pragma unroll
            for (unsigned int i = 0u; i < 4u; ++i) {
                unsigned long long j = (unsigned long long)lane + (unsigned long long)(i * 32u);
                if (j < half_d) {
                    c_reg[i] = fire_load_elem(cos_t, c_base + j, dtype_code);
                    s_reg[i] = fire_load_elem(sin_t, s_base + j, dtype_code) * sin_sign;
                } else {
                    c_reg[i] = 0.0f;
                    s_reg[i] = 0.0f;
                }
            }
            for (unsigned long long h = 0ULL; h < h_q; ++h) {
                fire_qk_rope_pos_head_gen(
                    q, yq, q_bt + h * q_s2, q_row + h, d_dim, half_d, lane,
                    c_reg, s_reg, eps, scale_q, dtype_code);
            }
            for (unsigned long long h = 0ULL; h < h_k; ++h) {
                fire_qk_rope_pos_head_gen(
                    k, yk, k_bt + h * k_s2, k_row + h, d_dim, half_d, lane,
                    c_reg, s_reg, eps, scale_k, dtype_code);
            }
        }
    }
}
"#
);

fn resolve_pos_cos_sin_strides(
    b_dim: usize,
    half_d: usize,
    cs: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<(usize, usize, usize)> {
    let dims = cs.shape.dims();
    let st = cs.strides.as_slice();
    if dims.len() != st.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' rank {} != strides len {}",
            dims.len(),
            st.len()
        )));
    }
    match dims {
        [t_rot, last] => {
            if *last != half_d {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: '{label}' last dim ({last}) must equal head_dim/2 ({half_d})"
                )));
            }
            if st[1] != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: '{label}' last-dim stride must be 1, got {}",
                    st[1]
                )));
            }
            let s1 = if *t_rot <= 1 { 0 } else { st[0] };
            Ok((*t_rot, 0, s1))
        }
        [cb, t_rot, last] => {
            if (*cb != 1 && *cb != b_dim) || *last != half_d {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: '{label}' shape {} incompatible with [1|{b_dim}, T_rot, {half_d}]",
                    cs.shape
                )));
            }
            if st[2] != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: '{label}' last-dim stride must be 1, got {}",
                    st[2]
                )));
            }
            let s0 = if *cb <= 1 { 0 } else { st[0] };
            let s1 = if *t_rot <= 1 { 0 } else { st[1] };
            Ok((*t_rot, s0, s1))
        }
        [cb, t_rot, ch, last] => {
            if (*cb != 1 && *cb != b_dim) || *ch != 1 || *last != half_d {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: '{label}' shape {} incompatible with [1|{b_dim}, T_rot, 1, {half_d}]",
                    cs.shape
                )));
            }
            if st[3] != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: '{label}' last-dim stride must be 1, got {}",
                    st[3]
                )));
            }
            let s0 = if *cb <= 1 { 0 } else { st[0] };
            let s1 = if *t_rot <= 1 { 0 } else { st[1] };
            Ok((*t_rot, s0, s1))
        }
        _ => Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' must have rank 2, 3, or 4, got {}",
            cs.shape
        ))),
    }
}

#[inline]
fn read_i32_le(buf: &[u8], idx: usize) -> i32 {
    let s = idx.saturating_mul(4);
    buf.get(s..s + 4)
        .map_or(0, |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[allow(clippy::too_many_arguments)]
fn mock_qk_rope_pos_one(
    x_buf: &CudaBuffer,
    x_off: usize,
    x_st: [usize; 3],
    cos_bytes: &[u8],
    cos_off: usize,
    c_st: [usize; 2],
    sin_bytes: &[u8],
    sin_off: usize,
    s_st: [usize; 2],
    positions: &[usize],
    b_dim: usize,
    t_dim: usize,
    h_dim: usize,
    d_dim: usize,
    eps: f32,
    scale: f32,
    sin_sign: f32,
    dtype_code: i32,
    eb: usize,
    out: &mut CudaBuffer,
) -> FireResult<()> {
    let half_d = d_dim / 2;
    let x_bytes = x_buf.read_to_host_bytes()?;
    let mut out_host = vec![0u8; b_dim * t_dim * h_dim * d_dim * eb];
    let mut rot = vec![0.0f32; d_dim];
    for (b, &pos0) in positions.iter().enumerate() {
        for t in 0..t_dim {
            let abs_t = pos0 + t;
            let c_base = cos_off + b * c_st[0] + abs_t * c_st[1];
            let s_base = sin_off + b * s_st[0] + abs_t * s_st[1];
            for h in 0..h_dim {
                let row = (b * t_dim + t) * h_dim + h;
                let x_base = x_off + b * x_st[0] + t * x_st[1] + h * x_st[2];
                let mut sq = 0.0f32;
                for j in 0..half_d {
                    let x1 = load_float_elem(&x_bytes, x_base + j, dtype_code);
                    let x2 = load_float_elem(&x_bytes, x_base + half_d + j, dtype_code);
                    let c = load_float_elem(cos_bytes, c_base + j, dtype_code);
                    let s = load_float_elem(sin_bytes, s_base + j, dtype_code) * sin_sign;
                    let r1 = x1 * c + x2 * s;
                    let r2 = -x1 * s + x2 * c;
                    rot[j] = r1;
                    rot[j + half_d] = r2;
                    sq += r1 * r1 + r2 * r2;
                }
                let eff = (1.0f32 / (sq / (d_dim as f32) + eps).sqrt()) * scale;
                let out_base = row * d_dim;
                for (j, &rj) in rot.iter().enumerate() {
                    store_float_elem(&mut out_host, out_base + j, dtype_code, rj * eff);
                }
            }
        }
    }
    out.write_from_host_bytes(&out_host)
}

impl CudaContext {
    /// Applies half-split RoPE + unweighted RMSNorm + scale to 4D `[B, T, H_q, D]` `q` and
    /// `[B, T, H_k, D]` `k` in a single launch, indexing `cos`/`sin` on-device via `cache_seqlens`
    /// (`[B]`, `DType::I32`) at `cache_seqlens[b] + t` with zero host sync.
    #[allow(clippy::too_many_arguments)]
    pub fn run_qk_rope_rms_norm_pos(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        cos: TensorView<'_>,
        sin: TensorView<'_>,
        cache_seqlens: TensorView<'_>,
        eps: f32,
        scale_q: f32,
        scale_k: f32,
        conj: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_qk_rope_rms_norm_pos";
        let mut dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        if k.dtype != q.dtype || cos.dtype != q.dtype || sin.dtype != q.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: q/k/cos/sin dtypes must match, got {}, {}, {}, {}",
                q.dtype, k.dtype, cos.dtype, sin.dtype
            )));
        }
        if cache_seqlens.dtype != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cache_seqlens must have dtype I32, got {}",
                cache_seqlens.dtype
            )));
        }
        if !eps.is_finite() || eps < 0.0 || !scale_q.is_finite() || !scale_k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: eps ({eps}) must be finite >= 0 and scale_q ({scale_q}) / scale_k ({scale_k}) must be finite"
            )));
        }
        let (qd, kd) = (q.shape.dims(), k.shape.dims());
        let (qs, ks) = (q.strides.as_slice(), k.strides.as_slice());
        if qd.len() != 4 || kd.len() != 4 || qs.len() != 4 || ks.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q and k must be 4D [B, T, H, D], got {} and {}",
                q.shape, k.shape
            )));
        }
        let (b_dim, t_dim, h_q, d_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let h_k = kd[2];
        if kd[0] != b_dim || kd[1] != t_dim || kd[3] != d_dim {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q {} and k {} must share [B, T, *, D]",
                q.shape, k.shape
            )));
        }
        if d_dim < 2 || !d_dim.is_multiple_of(2) || d_dim > 256 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: head_dim ({d_dim}) must be even and in 2..=256"
            )));
        }
        if qs[3] != 1 || ks[3] != 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: q/k last-dim strides must be 1, got {} and {}",
                qs[3], ks[3]
            )));
        }
        if cos.shape != sin.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cos {} and sin {} shapes must match",
                cos.shape, sin.shape
            )));
        }
        let half_d = d_dim / 2;
        let (t_rot, c_s0, c_s1) = resolve_pos_cos_sin_strides(b_dim, half_d, &cos, OP, "cos")?;
        let (_, s_s0, s_s1) = resolve_pos_cos_sin_strides(b_dim, half_d, &sin, OP, "sin")?;
        if cache_seqlens.shape.dims() != [b_dim] || cache_seqlens.strides.as_slice().len() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cache_seqlens must be 1D [{b_dim}], got {}",
                cache_seqlens.shape
            )));
        }

        let q_buf = self.require_cuda_buf_nc(&q, OP, "q")?;
        let k_buf = self.require_cuda_buf_nc(&k, OP, "k")?;
        let cos_buf = self.require_cuda_buf_nc(&cos, OP, "cos")?;
        let sin_buf = self.require_cuda_buf_nc(&sin, OP, "sin")?;
        let pos_buf = self.require_cuda_buf_nc(&cache_seqlens, OP, "cache_seqlens")?;
        validate_strided_cuda_bounds(q_buf, &q, OP, "q")?;
        validate_strided_cuda_bounds(k_buf, &k, OP, "k")?;
        validate_strided_cuda_bounds(cos_buf, &cos, OP, "cos")?;
        validate_strided_cuda_bounds(sin_buf, &sin, OP, "sin")?;
        validate_strided_cuda_bounds(pos_buf, &cache_seqlens, OP, "cache_seqlens")?;

        let bt_total = b_dim
            .checked_mul(t_dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: B*T overflow")))?;
        let numel_q = bt_total
            .checked_mul(h_q)
            .and_then(|v| v.checked_mul(d_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel_q overflow")))?;
        let numel_k = bt_total
            .checked_mul(h_k)
            .and_then(|v| v.checked_mul(d_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel_k overflow")))?;
        let eb = q.dtype.byte_size();
        let mut yq = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel_q, eb, OP, "yq")?)?;
        let mut yk = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel_k, eb, OP, "yk")?)?;
        if numel_q == 0 && numel_k == 0 {
            return Ok((yq, yk));
        }
        if t_rot == 0 {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: cos/sin rotary length T_rot must be > 0 for non-empty q/k"
            )));
        }

        let q_s0 = if b_dim <= 1 { 0 } else { qs[0] };
        let q_s1 = if t_dim <= 1 { 0 } else { qs[1] };
        let q_s2 = if h_q <= 1 { 0 } else { qs[2] };
        let k_s0 = if b_dim <= 1 { 0 } else { ks[0] };
        let k_s1 = if t_dim <= 1 { 0 } else { ks[1] };
        let k_s2 = if h_k <= 1 { 0 } else { ks[2] };
        let pos_s0 = if b_dim <= 1 {
            0
        } else {
            cache_seqlens.strides.as_slice()[0]
        };

        let sin_sign: f32 = if conj { 1.0 } else { -1.0 };
        let mut u: [u64; 29] = [
            q_buf.device_ptr(),
            k_buf.device_ptr(),
            cos_buf.device_ptr(),
            sin_buf.device_ptr(),
            pos_buf.device_ptr(),
            yq.device_ptr(),
            yk.device_ptr(),
            checked_u64(q.offset, OP, "q_off")?,
            checked_u64(k.offset, OP, "k_off")?,
            checked_u64(cos.offset, OP, "cos_off")?,
            checked_u64(sin.offset, OP, "sin_off")?,
            checked_u64(cache_seqlens.offset, OP, "pos_off")?,
            checked_u64(b_dim, OP, "b_dim")?,
            checked_u64(t_dim, OP, "t_dim")?,
            checked_u64(h_q, OP, "h_q")?,
            checked_u64(h_k, OP, "h_k")?,
            checked_u64(d_dim, OP, "d_dim")?,
            checked_u64(t_rot, OP, "t_rot")?,
            checked_u64(q_s0, OP, "q_s0")?,
            checked_u64(q_s1, OP, "q_s1")?,
            checked_u64(q_s2, OP, "q_s2")?,
            checked_u64(k_s0, OP, "k_s0")?,
            checked_u64(k_s1, OP, "k_s1")?,
            checked_u64(k_s2, OP, "k_s2")?,
            checked_u64(c_s0, OP, "c_s0")?,
            checked_u64(c_s1, OP, "c_s1")?,
            checked_u64(s_s0, OP, "s_s0")?,
            checked_u64(s_s1, OP, "s_s1")?,
            checked_u64(pos_s0, OP, "pos_s0")?,
        ];
        let mut f = [eps, scale_q, scale_k, sin_sign];
        let mut args = [std::ptr::null_mut(); 34];
        for (slot, val) in args[..29].iter_mut().zip(u.iter_mut()) {
            *slot = arg_ptr(val);
        }
        for (slot, val) in args[29..33].iter_mut().zip(f.iter_mut()) {
            *slot = arg_ptr(val);
        }
        args[33] = arg_ptr(&mut dtype_code);

        let grid = grid_rows_strided(bt_total.div_ceil((BLOCK_1D / 32) as usize), OP)?;
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_qk_rope_rms_norm_pos_fwd` (34 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_qk_rope_rms_norm_pos_fwd",
                CUDA_QK_ROPE_RMS_NORM_POS_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let pos_bytes = pos_buf.read_to_host_bytes()?;
            let mut positions = Vec::with_capacity(b_dim);
            for b in 0..b_dim {
                let pos0 = read_i32_le(&pos_bytes, cache_seqlens.offset + b * pos_s0);
                if pos0 < 0 {
                    return Err(FireError::OutOfBounds(format!(
                        "{OP}: cache_seqlens[{b}] = {pos0} must be >= 0"
                    )));
                }
                let pos_u = pos0 as usize;
                let end_pos = pos_u.checked_add(t_dim).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "{OP}: cache_seqlens[{b}] ({pos_u}) + T ({t_dim}) overflows usize"
                    ))
                })?;
                if end_pos > t_rot {
                    return Err(FireError::OutOfBounds(format!(
                        "{OP}: cache_seqlens[{b}] ({pos_u}) + T ({t_dim}) = {end_pos} exceeds T_rot ({t_rot})"
                    )));
                }
                positions.push(pos_u);
            }
            let (cb, sb) = (cos_buf.read_to_host_bytes()?, sin_buf.read_to_host_bytes()?);
            if numel_q > 0 {
                mock_qk_rope_pos_one(
                    q_buf,
                    q.offset,
                    [q_s0, q_s1, q_s2],
                    &cb,
                    cos.offset,
                    [c_s0, c_s1],
                    &sb,
                    sin.offset,
                    [s_s0, s_s1],
                    &positions,
                    b_dim,
                    t_dim,
                    h_q,
                    d_dim,
                    eps,
                    scale_q,
                    sin_sign,
                    dtype_code,
                    eb,
                    &mut yq,
                )?;
            }
            if numel_k > 0 {
                mock_qk_rope_pos_one(
                    k_buf,
                    k.offset,
                    [k_s0, k_s1, k_s2],
                    &cb,
                    cos.offset,
                    [c_s0, c_s1],
                    &sb,
                    sin.offset,
                    [s_s0, s_s1],
                    &positions,
                    b_dim,
                    t_dim,
                    h_k,
                    d_dim,
                    eps,
                    scale_k,
                    sin_sign,
                    dtype_code,
                    eb,
                    &mut yk,
                )?;
            }
        }
        Ok((yq, yk))
    }
}

#[cfg(test)]
mod tests {
    use super::CUDA_QK_ROPE_RMS_NORM_POS_SRC;

    #[test]
    fn qk_rope_pos_cuda_source_contract() {
        let src = CUDA_QK_ROPE_RMS_NORM_POS_SRC;
        let name = "fire_cuda_qk_rope_rms_norm_pos_fwd";
        assert!(!src.contains("#include"));
        assert!(!name.contains("fused"));
        let sig = format!(r#"extern "C" __global__ void {name}("#);
        let pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("missing signature '{sig}'"));
        let after = &src[pos + sig.len()..];
        let close = after
            .find(')')
            .unwrap_or_else(|| panic!("missing ')' for '{name}'"));
        assert_eq!(after[..close].split(',').count(), 34);
    }
}
