//! Row-parallel embedding lookup with inline dtype casting, row-parallel atomic
//! embedding backward, deterministic bitonic-sort embedding backward, and vectorized
//! `F32 -> F16/BF16` gradient casting on CUDA.

use fire_types::{DType, FireError, FireResult, Shape};

use super::mock_math::{load_float_elem, read_f32_le, store_float_elem, write_f32_le};
use super::training_pointwise::{grid_rows_strided, index_is_i64};
use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_strided, is_mock_cuda, BLOCK_1D,
};
use crate::cpu::fused::{validate_embedding, validate_embedding_backward};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::{
    cuda_nanochat_float_dtype_code, CUDA_NANOCHAT_EMBEDDING_BWD_DET_SRC,
    CUDA_NANOCHAT_EMBEDDING_BWD_SORT_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

pub(super) const EMBED_DET_MAX_INDICES: usize = 4096;
const EMBED_DET_SORT_THREADS: u32 = 512;

/// Standalone NVRTC source defining `fire_cuda_embed_cast_fwd` (12 args),
/// `fire_cuda_embed_bwd_row` (11 args), and `fire_cuda_cast_f32_to_16_vec4` (4 args).
pub(crate) const CUDA_EMBED_FAST_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
__device__ __forceinline__ float4 fire_embed_load_vec4(
    const unsigned char* buf,
    unsigned long long vec_idx,
    int dt
) {
    if (dt == 0) {
        return ((const float4*)buf)[vec_idx];
    }
    uint2 raw = ((const uint2*)buf)[vec_idx];
    unsigned short h0 = (unsigned short)(raw.x & 0xFFFFu);
    unsigned short h1 = (unsigned short)(raw.x >> 16u);
    unsigned short h2 = (unsigned short)(raw.y & 0xFFFFu);
    unsigned short h3 = (unsigned short)(raw.y >> 16u);
    if (dt == 1) {
        float4 v = {
            fire_f16_to_f32(h0),
            fire_f16_to_f32(h1),
            fire_f16_to_f32(h2),
            fire_f16_to_f32(h3)
        };
        return v;
    }
    float4 v = {
        fire_bf16_to_f32(h0),
        fire_bf16_to_f32(h1),
        fire_bf16_to_f32(h2),
        fire_bf16_to_f32(h3)
    };
    return v;
}

__device__ __forceinline__ void fire_embed_store_vec4(
    unsigned char* buf,
    unsigned long long vec_idx,
    int dt,
    float4 v
) {
    if (dt == 0) {
        ((float4*)buf)[vec_idx] = v;
        return;
    }
    unsigned int lo, hi;
    if (dt == 1) {
        lo = (unsigned int)fire_f32_to_f16(v.x) | ((unsigned int)fire_f32_to_f16(v.y) << 16u);
        hi = (unsigned int)fire_f32_to_f16(v.z) | ((unsigned int)fire_f32_to_f16(v.w) << 16u);
    } else {
        lo = (unsigned int)fire_f32_to_bf16(v.x) | ((unsigned int)fire_f32_to_bf16(v.y) << 16u);
        hi = (unsigned int)fire_f32_to_bf16(v.z) | ((unsigned int)fire_f32_to_bf16(v.w) << 16u);
    }
    uint2 packed = {lo, hi};
    ((uint2*)buf)[vec_idx] = packed;
}

extern "C" __global__ void fire_cuda_embed_cast_fwd(
    const unsigned char* __restrict__ weight,
    const unsigned char* __restrict__ indices,
    unsigned char* __restrict__ out,
    unsigned int* __restrict__ err_flag,
    unsigned long long w_off,
    unsigned long long idx_off,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int idx_is_i64,
    int w_dt,
    int out_dt
) {
    if (embed_dim == 0ULL) {
        if (threadIdx.x == 0u) {
            for (unsigned long long row = (unsigned long long)blockIdx.x;
                 row < num_indices;
                 row += (unsigned long long)gridDim.x) {
                long long raw_idx = (idx_is_i64 != 0)
                    ? ((const long long*)indices)[idx_off + row]
                    : (long long)(((const int*)indices)[idx_off + row]);
                if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
                    if (err_flag != 0) {
                        atomicOr(err_flag, 1u);
                    }
                }
            }
        }
        return;
    }

    int use_vec4 = ((embed_dim & 3ULL) == 0ULL
        && (w_off & 3ULL) == 0ULL
        && ((((unsigned long long)weight) | ((unsigned long long)out)) & 15ULL) == 0ULL) ? 1 : 0;

    __shared__ long long s_tok;
    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < num_indices;
         row += (unsigned long long)gridDim.x) {
        if (threadIdx.x == 0u) {
            long long raw_idx = (idx_is_i64 != 0)
                ? ((const long long*)indices)[idx_off + row]
                : (long long)(((const int*)indices)[idx_off + row]);
            if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
                if (err_flag != 0) {
                    atomicOr(err_flag, 1u);
                }
                s_tok = -1LL;
            } else {
                s_tok = raw_idx;
            }
        }
        __syncthreads();
        long long tok = s_tok;

        if (use_vec4 != 0) {
            unsigned long long dim4 = embed_dim >> 2ULL;
            unsigned long long out_base = row * dim4;
            if (tok < 0LL) {
                if (out_dt == 0) {
                    float4 z = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (unsigned long long v = (unsigned long long)threadIdx.x;
                         v < dim4;
                         v += (unsigned long long)blockDim.x) {
                        ((float4*)out)[out_base + v] = z;
                    }
                } else {
                    uint2 z = {0u, 0u};
                    for (unsigned long long v = (unsigned long long)threadIdx.x;
                         v < dim4;
                         v += (unsigned long long)blockDim.x) {
                        ((uint2*)out)[out_base + v] = z;
                    }
                }
            } else {
                unsigned long long w_base = (w_off >> 2ULL) + (unsigned long long)tok * dim4;
                if (w_dt == out_dt) {
                    if (w_dt == 0) {
                        for (unsigned long long v = (unsigned long long)threadIdx.x;
                             v < dim4;
                             v += (unsigned long long)blockDim.x) {
                            ((float4*)out)[out_base + v] = ((const float4*)weight)[w_base + v];
                        }
                    } else {
                        for (unsigned long long v = (unsigned long long)threadIdx.x;
                             v < dim4;
                             v += (unsigned long long)blockDim.x) {
                            ((uint2*)out)[out_base + v] = ((const uint2*)weight)[w_base + v];
                        }
                    }
                } else {
                    for (unsigned long long v = (unsigned long long)threadIdx.x;
                         v < dim4;
                         v += (unsigned long long)blockDim.x) {
                        float4 vals = fire_embed_load_vec4(weight, w_base + v, w_dt);
                        fire_embed_store_vec4(out, out_base + v, out_dt, vals);
                    }
                }
            }
        } else {
            unsigned long long out_base = row * embed_dim;
            if (tok < 0LL) {
                if (out_dt == 0) {
                    for (unsigned long long c = (unsigned long long)threadIdx.x;
                         c < embed_dim;
                         c += (unsigned long long)blockDim.x) {
                        ((unsigned int*)out)[out_base + c] = 0u;
                    }
                } else {
                    for (unsigned long long c = (unsigned long long)threadIdx.x;
                         c < embed_dim;
                         c += (unsigned long long)blockDim.x) {
                        ((unsigned short*)out)[out_base + c] = 0u;
                    }
                }
            } else {
                unsigned long long w_base = w_off + (unsigned long long)tok * embed_dim;
                if (w_dt == out_dt) {
                    if (w_dt == 0) {
                        for (unsigned long long c = (unsigned long long)threadIdx.x;
                             c < embed_dim;
                             c += (unsigned long long)blockDim.x) {
                            ((unsigned int*)out)[out_base + c] = ((const unsigned int*)weight)[w_base + c];
                        }
                    } else {
                        for (unsigned long long c = (unsigned long long)threadIdx.x;
                             c < embed_dim;
                             c += (unsigned long long)blockDim.x) {
                            ((unsigned short*)out)[out_base + c] = ((const unsigned short*)weight)[w_base + c];
                        }
                    }
                } else {
                    for (unsigned long long c = (unsigned long long)threadIdx.x;
                         c < embed_dim;
                         c += (unsigned long long)blockDim.x) {
                        float val = fire_load_elem(weight, w_base + c, w_dt);
                        fire_store_elem(out, out_base + c, out_dt, val);
                    }
                }
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_cuda_embed_bwd_row(
    const unsigned char* __restrict__ grad_out,
    const unsigned char* __restrict__ indices,
    float* __restrict__ grad_weight_f32,
    unsigned int* __restrict__ err_flag,
    unsigned long long go_off,
    unsigned long long idx_off,
    unsigned long long num_indices,
    unsigned long long vocab_size,
    unsigned long long embed_dim,
    int idx_is_i64,
    int dtype_code
) {
    if (embed_dim == 0ULL) {
        if (threadIdx.x == 0u) {
            for (unsigned long long row = (unsigned long long)blockIdx.x;
                 row < num_indices;
                 row += (unsigned long long)gridDim.x) {
                long long raw_idx = (idx_is_i64 != 0)
                    ? ((const long long*)indices)[idx_off + row]
                    : (long long)(((const int*)indices)[idx_off + row]);
                if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
                    if (err_flag != 0) {
                        atomicOr(err_flag, 1u);
                    }
                }
            }
        }
        return;
    }

    __shared__ long long s_tok;
    for (unsigned long long row = (unsigned long long)blockIdx.x;
         row < num_indices;
         row += (unsigned long long)gridDim.x) {
        if (threadIdx.x == 0u) {
            long long raw_idx = (idx_is_i64 != 0)
                ? ((const long long*)indices)[idx_off + row]
                : (long long)(((const int*)indices)[idx_off + row]);
            if (raw_idx < 0LL || (unsigned long long)raw_idx >= vocab_size) {
                if (err_flag != 0) {
                    atomicOr(err_flag, 1u);
                }
                s_tok = -1LL;
            } else {
                s_tok = raw_idx;
            }
        }
        __syncthreads();
        long long tok = s_tok;
        if (tok >= 0LL) {
            unsigned long long go_base = go_off + row * embed_dim;
            unsigned long long gw_base = (unsigned long long)tok * embed_dim;
            for (unsigned long long col = (unsigned long long)threadIdx.x;
                 col < embed_dim;
                 col += (unsigned long long)blockDim.x) {
                float go_val = fire_load_elem(grad_out, go_base + col, dtype_code);
                atomicAdd(&grad_weight_f32[gw_base + col], go_val);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void fire_cuda_cast_f32_to_16_vec4(
    const float* __restrict__ src,
    unsigned char* __restrict__ dst,
    unsigned long long n,
    int dst_dt
) {
    unsigned long long gid = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
        + (unsigned long long)threadIdx.x;
    unsigned long long step = (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    int aligned = ((((unsigned long long)src) & 15ULL) == 0ULL
        && (((unsigned long long)dst) & 7ULL) == 0ULL) ? 1 : 0;

    if (aligned != 0) {
        unsigned long long vec_n = n >> 2ULL;
        for (unsigned long long i = gid; i < vec_n; i += step) {
            float4 v = ((const float4*)src)[i];
            unsigned int lo, hi;
            if (dst_dt == 1) {
                lo = (unsigned int)fire_f32_to_f16(v.x) | ((unsigned int)fire_f32_to_f16(v.y) << 16u);
                hi = (unsigned int)fire_f32_to_f16(v.z) | ((unsigned int)fire_f32_to_f16(v.w) << 16u);
            } else {
                lo = (unsigned int)fire_f32_to_bf16(v.x) | ((unsigned int)fire_f32_to_bf16(v.y) << 16u);
                hi = (unsigned int)fire_f32_to_bf16(v.z) | ((unsigned int)fire_f32_to_bf16(v.w) << 16u);
            }
            uint2 packed = {lo, hi};
            ((uint2*)dst)[i] = packed;
        }
        if (blockIdx.x == 0u) {
            unsigned long long tail_start = vec_n << 2ULL;
            unsigned long long idx = tail_start + (unsigned long long)threadIdx.x;
            if (idx < n) {
                unsigned short h = (dst_dt == 1)
                    ? fire_f32_to_f16(src[idx])
                    : fire_f32_to_bf16(src[idx]);
                ((unsigned short*)dst)[idx] = h;
            }
        }
    } else {
        for (unsigned long long i = gid; i < n; i += step) {
            unsigned short h = (dst_dt == 1)
                ? fire_f32_to_f16(src[i])
                : fire_f32_to_bf16(src[i]);
            ((unsigned short*)dst)[i] = h;
        }
    }
}
"#
);

#[inline]
fn mock_read_index(buf: &[u8], idx: usize, is_i64: bool) -> i64 {
    if is_i64 {
        let s = idx.saturating_mul(8);
        buf.get(s..s + 8).map_or(-1, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    } else {
        let s = idx.saturating_mul(4);
        buf.get(s..s + 4).map_or(-1, |b| {
            i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        })
    }
}

impl CudaContext {
    fn run_embedding_cast_impl(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
        out_dtype: DType,
        op: &str,
    ) -> FireResult<(Shape, CudaBuffer)> {
        let (vocab, dim, out_shape) = validate_embedding(&weight, &indices)?;
        let mut w_dt = cuda_nanochat_float_dtype_code(weight.dtype)?;
        let mut out_dt = cuda_nanochat_float_dtype_code(out_dtype)?;
        let mut idx_is_i64 = index_is_i64(indices.dtype, op, "indices")?;
        let _ = self.require_cuda_buf_nc(&weight, op, "weight")?;
        let _ = self.require_cuda_buf_nc(&indices, op, "indices")?;

        let out_elem_bytes = out_dtype.byte_size();
        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, out_elem_bytes, op, "out")?;
        let n_indices = indices.shape.checked_numel()?;
        if n_indices == 0 || dim == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?));
        }

        let (w_ref, w_off_sz) = self.ensure_contiguous_cuda_nc(weight, op, "weight")?;
        let (i_ref, i_off_sz) = self.ensure_contiguous_cuda_nc(indices, op, "indices")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;

        let mut w_ptr = w_ref.device_ptr();
        let mut i_ptr = i_ref.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = 0u64;
        let mut w_off = checked_u64(w_off_sz, op, "w_off")?;
        let mut idx_off = checked_u64(i_off_sz, op, "idx_off")?;
        let mut n_idx_u64 = checked_u64(n_indices, op, "num_indices")?;
        let mut vocab_u64 = checked_u64(vocab, op, "vocab_size")?;
        let mut dim_u64 = checked_u64(dim, op, "embed_dim")?;

        let vec4_ok = dim.is_multiple_of(4)
            && w_off_sz.is_multiple_of(4)
            && w_ptr.is_multiple_of(16)
            && out_ptr.is_multiple_of(16);
        let block_x = if vec4_ok {
            let dim4 = dim / 4;
            checked_u32(dim4.min(256).div_ceil(32) * 32, op, "block_x")?
        } else {
            checked_u32(dim.min(256).div_ceil(32) * 32, op, "block_x")?
        };
        let grid = grid_rows_strided(n_indices, op)?;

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
            arg_ptr(&mut w_dt),
            arg_ptr(&mut out_dt),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `fire_cuda_embed_cast_fwd` (12 parameters) with `err_ptr == 0` for async OOB zeroing.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_embed_cast_fwd",
                CUDA_EMBED_FAST_SRC,
                &[],
                grid,
                [block_x, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let w_bytes = w_ref.as_buf().read_to_host_bytes()?;
            let i_bytes = i_ref.as_buf().read_to_host_bytes()?;
            let is_i64 = idx_is_i64 != 0;
            let w_eb = weight.dtype.byte_size();
            let mut out_host = vec![0u8; out_bytes];
            for row in 0..n_indices {
                let raw = mock_read_index(&i_bytes, i_off_sz.saturating_add(row), is_i64);
                if raw < 0 || (raw as u64) >= (vocab as u64) {
                    continue;
                }
                let tok = raw as usize;
                let w_row = w_off_sz + tok * dim;
                let out_row = row * dim;
                if w_dt == out_dt {
                    let sb = w_row * w_eb;
                    let db = out_row * out_elem_bytes;
                    let row_bytes = dim * w_eb;
                    if let (Some(src_sl), Some(dst_sl)) = (
                        w_bytes.get(sb..sb + row_bytes),
                        out_host.get_mut(db..db + row_bytes),
                    ) {
                        dst_sl.copy_from_slice(src_sl);
                    }
                } else {
                    for col in 0..dim {
                        let v = load_float_elem(&w_bytes, w_row + col, w_dt);
                        store_float_elem(&mut out_host, out_row + col, out_dt, v);
                    }
                }
            }
            out.write_from_host_bytes(&out_host)?;
        }

        Ok((out_shape, out))
    }

    fn cast_f32_to_16_vec4(
        &self,
        src: &CudaBuffer,
        n: usize,
        dst_dtype: DType,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        if !matches!(dst_dtype, DType::F16 | DType::BF16) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: cast_f32_to_16_vec4 expects F16 or BF16, got {dst_dtype}"
            )));
        }
        let mut dst_dt = cuda_nanochat_float_dtype_code(dst_dtype)?;
        let out_bytes = checked_elem_bytes(n, 2, op, "grad_w")?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let vec_work = (n / 4).max(1);
        let grid = grid_1d_strided(vec_work, op)?;

        let mut src_ptr = src.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, op, "n")?;
        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut dst_dt),
        ];
        // SAFETY: `src` holds at least `n` FP32 elements and `out` holds `n` 16-bit elements in
        // `self.pool`; `args` matches `fire_cuda_cast_f32_to_16_vec4` (4 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_cast_f32_to_16_vec4",
                CUDA_EMBED_FAST_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let src_bytes = src.read_to_host_bytes()?;
            let mut out_host = vec![0u8; out_bytes];
            for i in 0..n {
                store_float_elem(&mut out_host, i, dst_dt, read_f32_le(&src_bytes, i));
            }
            out.write_from_host_bytes(&out_host)?;
        }

        Ok(out)
    }

    /// Runs async embedding lookup natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64` indices),
    /// returning `(out_shape, out)`. Out-of-bounds indices write zero without host readback sync.
    pub fn run_embedding(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer)> {
        self.run_embedding_cast_impl(weight, indices, weight.dtype, "CudaContext::run_embedding")
    }

    /// Runs async embedding lookup with inline dtype cast (`F32`/`F16`/`BF16` -> `out_dtype`) in
    /// one row-parallel launch, avoiding a separate cast pass. Out-of-bounds indices write zero.
    pub fn run_embedding_cast(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        let (_, out) = self.run_embedding_cast_impl(
            weight,
            indices,
            out_dtype,
            "CudaContext::run_embedding_cast",
        )?;
        Ok(out)
    }

    /// Runs async atomic embedding backward natively on CUDA (`F32`/`F16`/`BF16`, `I32`/`I64`
    /// indices), returning `grad_weight` in `grad_out.dtype`.
    pub fn run_embedding_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
    ) -> FireResult<CudaBuffer> {
        self.run_embedding_backward_typed(grad_out, indices, vocab_size, embed_dim, grad_out.dtype)
    }

    /// Runs async embedding backward natively on CUDA, accumulating into `F32` and returning
    /// `grad_weight` in `out_dtype` (zero cast when `out_dtype == DType::F32`, vectorized vec4
    /// cast when `out_dtype` is `F16` or `BF16`).
    pub fn run_embedding_backward_typed(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        let deterministic = std::env::var_os("FIRE_CUDA_DETERMINISTIC_EMBED_BWD").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        self.run_embedding_backward_with_mode_typed(
            grad_out,
            indices,
            vocab_size,
            embed_dim,
            deterministic,
            out_dtype,
        )
    }

    #[cfg(test)]
    pub(crate) fn run_embedding_backward_with_mode(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
        deterministic: bool,
    ) -> FireResult<CudaBuffer> {
        self.run_embedding_backward_with_mode_typed(
            grad_out,
            indices,
            vocab_size,
            embed_dim,
            deterministic,
            grad_out.dtype,
        )
    }

    fn run_embedding_backward_with_mode_typed(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
        deterministic: bool,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_embedding_backward";
        let total_weight_elems =
            validate_embedding_backward(&grad_out, &indices, vocab_size, embed_dim)?;
        let mut dtype_code = cuda_nanochat_float_dtype_code(grad_out.dtype)?;
        let _ = cuda_nanochat_float_dtype_code(out_dtype)?;
        let mut idx_is_i64 = index_is_i64(indices.dtype, OP, "indices")?;
        let _ = self.require_cuda_buf_nc(&grad_out, OP, "grad_out")?;
        let _ = self.require_cuda_buf_nc(&indices, OP, "indices")?;

        let n_indices = indices.shape.checked_numel()?;
        if n_indices == 0 || total_weight_elems == 0 {
            let out_bytes =
                checked_elem_bytes(total_weight_elems, out_dtype.byte_size(), OP, "grad_w")?;
            return self.pool.alloc_zeroed(out_bytes);
        }

        let (go_ref, go_off_sz) = self.ensure_contiguous_cuda_nc(grad_out, OP, "grad_out")?;
        let (i_ref, i_off_sz) = self.ensure_contiguous_cuda_nc(indices, OP, "indices")?;

        let mut grad_w_f32 =
            self.pool
                .alloc_zeroed(checked_elem_bytes(total_weight_elems, 4, OP, "grad_w_f32")?)?;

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
            let work_items = n_indices.checked_mul(embed_dim).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: num_indices * embed_dim overflow"))
            })?;
            let det_grid = grid_1d_strided(work_items, OP)?;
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
                    det_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut det_args,
                )?;
            }
        } else {
            let row_grid = grid_rows_strided(n_indices, OP)?;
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
            // `fire_cuda_embed_bwd_row` (11 parameters) with `err_ptr == 0` for async OOB skip.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_embed_bwd_row",
                    CUDA_EMBED_FAST_SRC,
                    &[],
                    row_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }

            if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
                let go_bytes = go_ref.as_buf().read_to_host_bytes()?;
                let i_bytes = i_ref.as_buf().read_to_host_bytes()?;
                let is_i64 = idx_is_i64 != 0;
                let mut gw_host = vec![0u8; total_weight_elems * 4];
                for row in 0..n_indices {
                    let raw = mock_read_index(&i_bytes, i_off_sz.saturating_add(row), is_i64);
                    if raw < 0 || (raw as u64) >= (vocab_size as u64) {
                        continue;
                    }
                    let tok = raw as usize;
                    for col in 0..embed_dim {
                        let g = load_float_elem(
                            &go_bytes,
                            go_off_sz + row * embed_dim + col,
                            dtype_code,
                        );
                        let dst_idx = tok * embed_dim + col;
                        let prev = read_f32_le(&gw_host, dst_idx);
                        write_f32_le(&mut gw_host, dst_idx, prev + g);
                    }
                }
                grad_w_f32.write_from_host_bytes(&gw_host)?;
            }
        }

        if out_dtype == DType::F32 {
            Ok(grad_w_f32)
        } else {
            self.cast_f32_to_16_vec4(&grad_w_f32, total_weight_elems, out_dtype, OP)
        }
    }
}

#[cfg(test)]
mod embed_fast_tests {
    use fire_types::{DType, FireResult, Shape, Strides};

    use super::CUDA_EMBED_FAST_SRC;
    use crate::cuda::ops_dispatch::new_mock_cuda_context;
    use crate::{StorageBuffer, TensorView};

    #[test]
    fn embed_fast_cuda_source_contract() {
        assert!(!CUDA_EMBED_FAST_SRC.contains("#include"));
        for (name, expected_params) in [
            ("fire_cuda_embed_cast_fwd", 12usize),
            ("fire_cuda_embed_bwd_row", 11usize),
            ("fire_cuda_cast_f32_to_16_vec4", 4usize),
        ] {
            assert!(!name.contains("fused"));
            let sig = format!(r#"extern "C" __global__ void {name}("#);
            let pos = CUDA_EMBED_FAST_SRC
                .find(&sig)
                .unwrap_or_else(|| panic!("missing signature '{sig}'"));
            let after = &CUDA_EMBED_FAST_SRC[pos + sig.len()..];
            let close = after
                .find(')')
                .unwrap_or_else(|| panic!("missing ')' for '{name}'"));
            assert_eq!(after[..close].split(',').count(), expected_params);
        }
    }

    #[test]
    fn embed_cast_fwd_and_typed_bwd_mock_parity() -> FireResult<()> {
        let ctx = new_mock_cuda_context(951)?;
        let w_vals: Vec<f32> = (0..20).map(|i| (i as f32 - 9.0) * 0.25).collect();
        let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let w_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&w_bytes)?);
        let w_sh = Shape::new(&[5, 4]);
        let w_st = Strides::contiguous(&w_sh);
        let w_v = TensorView {
            buf: &w_sb,
            shape: &w_sh,
            strides: &w_st,
            offset: 0,
            dtype: DType::F32,
        };

        let idx_vals: [i64; 4] = [3, -1, 1, 5];
        let idx_bytes: Vec<u8> = idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let idx_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&idx_bytes)?);
        let idx_sh = Shape::new(&[4]);
        let idx_st = Strides::contiguous(&idx_sh);
        let idx_v = TensorView {
            buf: &idx_sb,
            shape: &idx_sh,
            strides: &idx_st,
            offset: 0,
            dtype: DType::I64,
        };

        let out_bf16 = ctx.run_embedding_cast(w_v, idx_v, DType::BF16)?;
        let got_bf16: Vec<f32> = out_bf16
            .read_to_host_bytes()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| DType::bf16_bits_to_f32(u16::from_le_bytes(c)))
            .collect();
        assert_eq!(got_bf16.len(), 16);
        assert_eq!(&got_bf16[0..4], &w_vals[12..16]);
        assert_eq!(&got_bf16[4..8], &[0.0, 0.0, 0.0, 0.0]);
        assert_eq!(&got_bf16[8..12], &w_vals[4..8]);
        assert_eq!(&got_bf16[12..16], &[0.0, 0.0, 0.0, 0.0]);

        let go_vals: Vec<f32> = (0..16).map(|i| (i + 1) as f32 * 0.5).collect();
        let go_bf16_bytes: Vec<u8> = go_vals
            .iter()
            .flat_map(|&v| DType::f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        let go_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&go_bf16_bytes)?);
        let go_sh = Shape::new(&[4, 4]);
        let go_st = Strides::contiguous(&go_sh);
        let go_v = TensorView {
            buf: &go_sb,
            shape: &go_sh,
            strides: &go_st,
            offset: 0,
            dtype: DType::BF16,
        };

        // F32 output skips cast; F16 output exercises vec4 cast including non-multiple-of-4 vocab.
        let gw_f32 = ctx.run_embedding_backward_typed(go_v, idx_v, 5, 4, DType::F32)?;
        let got_f32: Vec<f32> = gw_f32
            .read_to_host_bytes()?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        assert_eq!(&got_f32[4..8], &go_vals[8..12]);
        assert_eq!(&got_f32[12..16], &go_vals[0..4]);

        let gw_f16 = ctx.run_embedding_backward_typed(go_v, idx_v, 5, 4, DType::F16)?;
        let got_f16: Vec<f32> = gw_f16
            .read_to_host_bytes()?
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| DType::f16_bits_to_f32(u16::from_le_bytes(c)))
            .collect();
        assert_eq!(got_f16, got_f32);
        Ok(())
    }
}
