//! Native CUDA `argmax` and `argmin` axis-reduction kernel (`fire_cuda_argext`)
//! across all 15 non-complex dtypes with deterministic mock-CUDA simulation.

use fire_types::{DType, FireError, FireResult, Shape};

use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, is_mock_cuda, BLOCK_1D, MAX_GRID_X,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_moe_dtype17::cuda_wave13_dtype17_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

const _: () = assert!(BLOCK_1D == 256);

macro_rules! cuda_argext_helpers_str {
    () => {
        concat!(
            cuda_dtype_header_str!(),
            r#"
__device__ __forceinline__ unsigned long long fire_argext_f64_to_u64(double d) {
    union { unsigned long long i; double f; } x; x.f = d; return x.i;
}
__device__ __forceinline__ unsigned long long fire_argext_f32_key(float v, int is_min) {
    unsigned int b = __float_as_uint(v);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) return 0xFFFFFFFFFFFFFFFFULL;
    if ((b & 0x7FFFFFFFu) == 0u) b = 0u;
    unsigned int o = ((b & 0x80000000u) != 0u) ? ~b : (b ^ 0x80000000u);
    return (unsigned long long)((is_min != 0) ? ~o : o);
}
__device__ __forceinline__ unsigned long long fire_argext_f64_key(double v, int is_min) {
    unsigned long long b = fire_argext_f64_to_u64(v);
    if ((b & 0x7FFFFFFFFFFFFFFFULL) > 0x7FF0000000000000ULL) return 0xFFFFFFFFFFFFFFFFULL;
    if ((b & 0x7FFFFFFFFFFFFFFFULL) == 0ULL) b = 0ULL;
    unsigned long long o = ((b & 0x8000000000000000ULL) != 0ULL) ? ~b : (b ^ 0x8000000000000000ULL);
    return (is_min != 0) ? ~o : o;
}
__device__ __forceinline__ unsigned long long fire_argext_key_u64(
    const unsigned char* src, unsigned long long idx, int dt, int is_min
) {
    if (dt == 0) return fire_argext_f32_key(((const float*)src)[idx], is_min);
    if (dt == 1) return fire_argext_f32_key(fire_f16_to_f32(((const unsigned short*)src)[idx]), is_min);
    if (dt == 2) return fire_argext_f32_key(fire_bf16_to_f32(((const unsigned short*)src)[idx]), is_min);
    if (dt == 8) return fire_argext_f64_key(((const double*)src)[idx], is_min);
    if (dt == 9) return fire_argext_f32_key(fire_f8e4m3fn_to_f32(src[idx]), is_min);
    if (dt == 10) return fire_argext_f32_key(fire_f8e5m2_to_f32(src[idx]), is_min);
    unsigned long long o = 0ULL;
    if (dt == 3 || dt == 4 || dt == 7 || dt == 13) {
        long long s = (dt == 3) ? (long long)(((const int*)src)[idx])
            : (dt == 4) ? (long long)(((const signed char*)src)[idx])
            : (dt == 7) ? ((const long long*)src)[idx] : (long long)(((const short*)src)[idx]);
        o = ((unsigned long long)s) ^ 0x8000000000000000ULL;
    } else {
        o = (dt == 5) ? (unsigned long long)src[idx]
            : (dt == 6) ? ((src[idx] != (unsigned char)0u) ? 1ULL : 0ULL)
            : (dt == 14) ? (unsigned long long)(((const unsigned short*)src)[idx])
            : (dt == 15) ? (unsigned long long)(((const unsigned int*)src)[idx])
            : ((const unsigned long long*)src)[idx];
    }
    return (is_min != 0) ? ~o : o;
}
__device__ __forceinline__ int fire_argext_better(unsigned long long ck, int ci, unsigned long long bk, int bi) {
    return (ci >= 0) && (bi < 0 || ck > bk || (ck == bk && ci < bi));
}
__device__ __forceinline__ void fire_argext_warp_reduce(unsigned long long& k, int& i, int start) {
    for (int off = start; off > 0; off >>= 1) {
        unsigned int lo = __shfl_down_sync(0xFFFFFFFFu, (unsigned int)(k & 0xFFFFFFFFULL), off);
        unsigned int hi = __shfl_down_sync(0xFFFFFFFFu, (unsigned int)(k >> 32u), off);
        unsigned long long ok = ((unsigned long long)hi << 32u) | (unsigned long long)lo;
        int oi = __shfl_down_sync(0xFFFFFFFFu, i, off);
        if (fire_argext_better(ok, oi, k, i)) { k = ok; i = oi; }
    }
}
"#
        )
    };
}

/// Standalone zero-`#include` NVRTC CUDA C++ source for `fire_cuda_argext`
/// (1-pass warp-shuffle + 8-warp shared-memory block reduction, 15 non-complex dtypes).
pub(crate) const CUDA_ARGEXT_SRC: &str = concat!(
    cuda_argext_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_argext(
    const unsigned char* __restrict__ src, long long* __restrict__ out, unsigned long long src_off,
    unsigned long long outer, unsigned long long axis, unsigned long long inner, int dt, int is_min
) {
    __shared__ unsigned long long s_keys[8];
    __shared__ int s_idxs[8];
    unsigned long long total_slices = outer * inner;
    unsigned int tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    for (unsigned long long slice = (unsigned long long)blockIdx.x; slice < total_slices; slice += (unsigned long long)gridDim.x) {
        unsigned long long o = slice / inner, i = slice - o * inner;
        unsigned long long base = src_off + o * axis * inner + i, best_key = 0ULL;
        int best_idx = -1;
        for (unsigned long long k = (unsigned long long)tid; k < axis; k += 256ULL) {
            unsigned long long ck = fire_argext_key_u64(src, base + k * inner, dt, is_min);
            if (fire_argext_better(ck, (int)k, best_key, best_idx)) { best_key = ck; best_idx = (int)k; }
        }
        fire_argext_warp_reduce(best_key, best_idx, 16);
        if (lane == 0u) { s_keys[warp] = best_key; s_idxs[warp] = best_idx; }
        __syncthreads();
        if (warp == 0u) {
            best_key = (lane < 8u) ? s_keys[lane] : 0ULL;
            best_idx = (lane < 8u) ? s_idxs[lane] : -1;
            fire_argext_warp_reduce(best_key, best_idx, 4);
            if (lane == 0u) out[slice] = (long long)best_idx;
        }
        __syncthreads();
    }
}
"#
);

/// Standalone zero-`#include` NVRTC CUDA C++ source for `fire_cuda_argext_val`
/// (1-pass `max_dim`/`min_dim` returning both winning element bytes and `I64` indices).
pub(crate) const CUDA_ARGEXT_VAL_SRC: &str = concat!(
    cuda_argext_helpers_str!(),
    r#"
extern "C" __global__ void fire_cuda_argext_val(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ out_vals,
    long long* __restrict__ out_idxs,
    unsigned long long src_off,
    unsigned long long outer,
    unsigned long long axis,
    unsigned long long inner,
    unsigned int elem_bytes,
    int dt,
    int is_min
) {
    __shared__ unsigned long long s_keys[8];
    __shared__ int s_idxs[8];
    unsigned long long total_slices = outer * inner;
    unsigned int tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    for (unsigned long long slice = (unsigned long long)blockIdx.x; slice < total_slices; slice += (unsigned long long)gridDim.x) {
        unsigned long long o = slice / inner, i = slice - o * inner;
        unsigned long long base = src_off + o * axis * inner + i, best_key = 0ULL;
        int best_idx = -1;
        for (unsigned long long k = (unsigned long long)tid; k < axis; k += 256ULL) {
            unsigned long long ck = fire_argext_key_u64(src, base + k * inner, dt, is_min);
            if (fire_argext_better(ck, (int)k, best_key, best_idx)) { best_key = ck; best_idx = (int)k; }
        }
        fire_argext_warp_reduce(best_key, best_idx, 16);
        if (lane == 0u) { s_keys[warp] = best_key; s_idxs[warp] = best_idx; }
        __syncthreads();
        if (warp == 0u) {
            best_key = (lane < 8u) ? s_keys[lane] : 0ULL;
            best_idx = (lane < 8u) ? s_idxs[lane] : -1;
            fire_argext_warp_reduce(best_key, best_idx, 4);
            if (lane == 0u) {
                out_idxs[slice] = (long long)best_idx;
                unsigned long long eb = (unsigned long long)elem_bytes;
                unsigned long long src_b = (base + (unsigned long long)best_idx * inner) * eb;
                unsigned long long dst_b = slice * eb;
                for (unsigned long long b = 0ULL; b < eb; ++b) {
                    out_vals[dst_b + b] = src[src_b + b];
                }
            }
        }
        __syncthreads();
    }
}
"#
);

#[inline]
fn f64_argext_key_u64(v: f64, is_min: bool) -> u64 {
    let mut bits = v.to_bits();
    let mag = bits & 0x7FFF_FFFF_FFFF_FFFF;
    if mag > 0x7FF0_0000_0000_0000 {
        return u64::MAX;
    }
    if mag == 0 {
        bits = 0;
    }
    let ord = bits ^ ((bits >> 63).wrapping_neg() | (1u64 << 63));
    ord ^ u64::from(is_min).wrapping_neg()
}

#[inline]
fn read_le<const N: usize>(b: &[u8], i: usize) -> [u8; N] {
    let mut a = [0u8; N];
    a.copy_from_slice(&b[i * N..i * N + N]);
    a
}

#[inline]
fn elem_argext_key_u64(raw: &[u8], i: usize, dtype: DType, is_min: bool) -> u64 {
    let flip = u64::from(is_min).wrapping_neg();
    let fk = |v: f32| f64_argext_key_u64(f64::from(v), is_min);
    let sk = |v: i64| ((v as u64) ^ (1u64 << 63)) ^ flip;
    match dtype {
        DType::F32 => fk(f32::from_le_bytes(read_le::<4>(raw, i))),
        DType::F16 => fk(DType::f16_bits_to_f32(u16::from_le_bytes(read_le(raw, i)))),
        DType::BF16 => fk(DType::bf16_bits_to_f32(u16::from_le_bytes(read_le(raw, i)))),
        DType::F64 => f64_argext_key_u64(f64::from_le_bytes(read_le(raw, i)), is_min),
        DType::F8E4M3Fn => fk(DType::f8e4m3fn_bits_to_f32(raw[i])),
        DType::F8E5M2 => fk(DType::f8e5m2_bits_to_f32(raw[i])),
        DType::I8 => sk(i64::from(raw[i] as i8)),
        DType::I16 => sk(i64::from(i16::from_le_bytes(read_le(raw, i)))),
        DType::I32 => sk(i64::from(i32::from_le_bytes(read_le(raw, i)))),
        DType::I64 => sk(i64::from_le_bytes(read_le(raw, i))),
        DType::U8 => u64::from(raw[i]) ^ flip,
        DType::Bool => u64::from(raw[i] != 0) ^ flip,
        DType::U16 => u64::from(u16::from_le_bytes(read_le(raw, i))) ^ flip,
        DType::U32 => u64::from(u32::from_le_bytes(read_le(raw, i))) ^ flip,
        DType::U64 => u64::from_le_bytes(read_le(raw, i)) ^ flip,
        DType::Complex64 | DType::Complex128 => 0,
    }
}

fn simulate_argext_host(
    raw: &[u8],
    src_off: usize,
    dims: [usize; 3],
    dtype: DType,
    is_min: bool,
) -> FireResult<Vec<u8>> {
    let [outer, axis, inner] = dims;
    let req = outer
        .checked_mul(axis)
        .and_then(|v| v.checked_mul(inner))
        .and_then(|v| src_off.checked_add(v))
        .and_then(|v| v.checked_mul(dtype.byte_size()))
        .ok_or_else(|| FireError::OutOfBounds("argext: host simulation overflow".into()))?;
    if raw.len() < req {
        return Err(FireError::ShapeMismatch(format!(
            "argext: len {} < {req}",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(outer.saturating_mul(inner).saturating_mul(8));
    for o in 0..outer {
        for i in 0..inner {
            let base = src_off + o * axis * inner + i;
            let (mut best_key, mut best_idx) = (0u64, -1i32);
            for k in 0..axis {
                let ck = elem_argext_key_u64(raw, base + k * inner, dtype, is_min);
                let ci = k as i32;
                if best_idx < 0 || ck > best_key || (ck == best_key && ci < best_idx) {
                    (best_key, best_idx) = (ck, ci);
                }
            }
            out.extend_from_slice(&i64::from(best_idx).to_le_bytes());
        }
    }
    Ok(out)
}

fn simulate_argext_val_host(
    raw: &[u8],
    src_off: usize,
    dims: [usize; 3],
    dtype: DType,
    is_min: bool,
) -> FireResult<(Vec<u8>, Vec<u8>)> {
    let [outer, axis, inner] = dims;
    let eb = dtype.byte_size();
    let req = outer
        .checked_mul(axis)
        .and_then(|v| v.checked_mul(inner))
        .and_then(|v| src_off.checked_add(v))
        .and_then(|v| v.checked_mul(eb))
        .ok_or_else(|| FireError::OutOfBounds("argext_val: host simulation overflow".into()))?;
    if raw.len() < req {
        return Err(FireError::ShapeMismatch(format!(
            "argext_val: len {} < {req}",
            raw.len()
        )));
    }
    let slices = outer.saturating_mul(inner);
    let mut vals = Vec::with_capacity(slices.saturating_mul(eb));
    let mut idxs = Vec::with_capacity(slices.saturating_mul(8));
    for o in 0..outer {
        for i in 0..inner {
            let base = src_off + o * axis * inner + i;
            let (mut best_key, mut best_idx) = (0u64, -1i32);
            for k in 0..axis {
                let ck = elem_argext_key_u64(raw, base + k * inner, dtype, is_min);
                let ci = k as i32;
                if best_idx < 0 || ck > best_key || (ck == best_key && ci < best_idx) {
                    (best_key, best_idx) = (ck, ci);
                }
            }
            let win = (base + (best_idx as usize) * inner) * eb;
            vals.extend_from_slice(&raw[win..win + eb]);
            idxs.extend_from_slice(&i64::from(best_idx).to_le_bytes());
        }
    }
    Ok((vals, idxs))
}

impl CudaContext {
    /// Runs `argmax` (`is_min == false`) or `argmin` (`is_min == true`) along `dim` natively on
    /// CUDA across all 15 non-complex dtypes, returning `(out_shape, i64_indices_buf)`.
    pub fn run_argext_cuda(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_min: bool,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_argext_cuda";
        let op = if is_min { "argmin" } else { "argmax" };
        if x.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: unsupported complex {}",
                x.dtype
            )));
        }
        let mut dt_i32 = cuda_wave13_dtype17_code(x.dtype);
        let _ = self.require_cuda_buf_p2(&x, OP, "x")?;
        let out_shape = crate::cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let axis = dims[dim];
        if axis == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Cannot compute {op} over an empty dimension"
            )));
        }
        i32::try_from(axis - 1).map_err(|_| {
            FireError::InvalidArgument(format!("{OP}: {op} axis {axis} overflows I32"))
        })?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?));
        }

        let (x_buf, x_off_sz) = self.ensure_contig_p2(x, OP, "x")?;
        let prod = |s: &[usize]| -> FireResult<usize> {
            s.iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dim overflow")))
        };
        let (outer, inner) = (prod(&dims[..dim])?, prod(&dims[dim + 1..])?);
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slice overflow")))?;

        let mut out = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "out")?)?;
        let (mut sp, mut op_ptr) = (x_buf.device_ptr(), out.device_ptr());
        let mut soff = checked_u64(x_off_sz, OP, "src_off")?;
        let mut o_u64 = checked_u64(outer, OP, "outer")?;
        let mut a_u64 = checked_u64(axis, OP, "axis")?;
        let mut i_u64 = checked_u64(inner, OP, "inner")?;
        let mut min_i32 = i32::from(is_min);
        let gx = checked_u32(slices.min(MAX_GRID_X), OP, "grid_x")?;
        let mut args = [
            arg_ptr(&mut sp),
            arg_ptr(&mut op_ptr),
            arg_ptr(&mut soff),
            arg_ptr(&mut o_u64),
            arg_ptr(&mut a_u64),
            arg_ptr(&mut i_u64),
            arg_ptr(&mut dt_i32),
            arg_ptr(&mut min_i32),
        ];
        // SAFETY: `x_buf` and `out` belong to `self.pool` with validated capacities covering
        // `x_off_sz + outer * axis * inner` inputs and `slices` `i64` outputs; `args` matches
        // `fire_cuda_argext` in `CUDA_ARGEXT_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_argext",
                CUDA_ARGEXT_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let src_bytes = x_buf.as_buf().read_to_host_bytes()?;
            let out_bytes =
                simulate_argext_host(&src_bytes, x_off_sz, [outer, axis, inner], x.dtype, is_min)?;
            out.write_from_host_bytes(&out_bytes)?;
        }
        Ok((out_shape, out))
    }

    /// Runs `max(dim)` (`is_min == false`) or `min(dim)` (`is_min == true`) in 1 pass natively on
    /// CUDA across all 15 non-complex dtypes, returning `(out_shape, vals_buf, i64_indices_buf)`.
    pub fn run_argext_val_cuda(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_min: bool,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_argext_val_cuda";
        let op = if is_min { "min" } else { "max" };
        if x.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: unsupported complex {}",
                x.dtype
            )));
        }
        let mut dt_i32 = cuda_wave13_dtype17_code(x.dtype);
        let _ = self.require_cuda_buf_p2(&x, OP, "x")?;
        let out_shape = crate::cpu::reduce::reduce_output_shape(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let axis = dims[dim];
        if axis == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Cannot compute {op} over an empty dimension"
            )));
        }
        i32::try_from(axis - 1).map_err(|_| {
            FireError::InvalidArgument(format!("{OP}: {op} axis {axis} overflows I32"))
        })?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
            ));
        }

        let (x_buf, x_off_sz) = self.ensure_contig_p2(x, OP, "x")?;
        let prod = |s: &[usize]| -> FireResult<usize> {
            s.iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dim overflow")))
        };
        let (outer, inner) = (prod(&dims[..dim])?, prod(&dims[dim + 1..])?);
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slice overflow")))?;

        let eb = x.dtype.byte_size();
        let mut out_vals = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, eb, OP, "out_vals")?)?;
        let mut out_idxs = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "out_idxs")?)?;
        let mut sp = x_buf.device_ptr();
        let mut vp = out_vals.device_ptr();
        let mut ip = out_idxs.device_ptr();
        let mut soff = checked_u64(x_off_sz, OP, "src_off")?;
        let mut o_u64 = checked_u64(outer, OP, "outer")?;
        let mut a_u64 = checked_u64(axis, OP, "axis")?;
        let mut i_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(eb, OP, "elem_bytes")?;
        let mut min_i32 = i32::from(is_min);
        let gx = checked_u32(slices.min(MAX_GRID_X), OP, "grid_x")?;
        let mut args = [
            arg_ptr(&mut sp),
            arg_ptr(&mut vp),
            arg_ptr(&mut ip),
            arg_ptr(&mut soff),
            arg_ptr(&mut o_u64),
            arg_ptr(&mut a_u64),
            arg_ptr(&mut i_u64),
            arg_ptr(&mut eb_u32),
            arg_ptr(&mut dt_i32),
            arg_ptr(&mut min_i32),
        ];
        // SAFETY: `x_buf`, `out_vals`, and `out_idxs` belong to `self.pool` with validated
        // capacities; `args` matches `fire_cuda_argext_val` in `CUDA_ARGEXT_VAL_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_argext_val",
                CUDA_ARGEXT_VAL_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let src_bytes = x_buf.as_buf().read_to_host_bytes()?;
            let (val_bytes, idx_bytes) = simulate_argext_val_host(
                &src_bytes,
                x_off_sz,
                [outer, axis, inner],
                x.dtype,
                is_min,
            )?;
            out_vals.write_from_host_bytes(&val_bytes)?;
            out_idxs.write_from_host_bytes(&idx_bytes)?;
        }
        Ok((out_shape, out_vals, out_idxs))
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, Shape, Strides};

    use super::{f64_argext_key_u64, CUDA_ARGEXT_SRC};
    use crate::cuda::async_rt::{set_current_cuda_stream, CudaGraph, CudaStream};
    use crate::cuda::ops_dispatch::{
        mock_cuda_thread_launch_count, new_mock_cuda_context, MockCudaContextGuard,
    };
    use crate::cuda::CudaContext;
    use crate::{execution_stats, run_argmax, run_argmin, StorageBuffer, TensorView};

    fn i64s(b: &[u8]) -> Vec<i64> {
        b.as_chunks::<8>()
            .0
            .iter()
            .copied()
            .map(i64::from_le_bytes)
            .collect()
    }

    fn tv<'a>(b: &'a StorageBuffer, s: &'a Shape, t: &'a Strides, d: DType) -> TensorView<'a> {
        TensorView {
            buf: b,
            shape: s,
            strides: t,
            offset: 0,
            dtype: d,
        }
    }

    fn ck_le<T: Copy, const N: usize>(
        c: &CudaContext,
        dt: DType,
        enc: impl Fn(T) -> [u8; N],
        vals: &[T],
        (emax, emin): (i64, i64),
    ) {
        let bytes: Vec<u8> = vals.iter().copied().flat_map(enc).collect();
        let (sh, st) = (Shape::new(&[vals.len()]), Strides::new(&[1]));
        let buf = StorageBuffer::Cuda(c.alloc_from_bytes(&bytes).expect("alloc"));
        let v = tv(&buf, &sh, &st, dt);
        let (s_mx, mx) = c.run_argext_cuda(v, 0, true, false).expect("mx");
        let (s_mn, mn) = c.run_argext_cuda(v, 0, false, true).expect("mn");
        assert_eq!((s_mx.dims(), s_mn.dims()), (&[1][..], &[][..]));
        assert_eq!(i64s(&mx.read_to_host_bytes().expect("d2h")), vec![emax]);
        assert_eq!(i64s(&mn.read_to_host_bytes().expect("d2h")), vec![emin]);
    }

    #[test]
    fn argext_kernel_hygiene_and_bijection() {
        assert!(!CUDA_ARGEXT_SRC.contains("#include"));
        assert!(CUDA_ARGEXT_SRC.contains(r#"extern "C" __global__ void fire_cuda_argext("#));
        let (mut stk, mut in_s, mut esc) = (Vec::new(), false, false);
        for c in CUDA_ARGEXT_SRC.chars() {
            match (in_s, c) {
                (true, _) => (esc, in_s) = (!esc && c == '\\', esc || c != '"'),
                (false, '"') => in_s = true,
                (false, '{' | '(' | '[') => stk.push(c),
                (false, '}') => assert_eq!(stk.pop(), Some('{')),
                (false, ')') => assert_eq!(stk.pop(), Some('(')),
                (false, ']') => assert_eq!(stk.pop(), Some('[')),
                _ => {}
            }
        }
        assert!(!in_s && stk.is_empty());
        let (inf, sub) = (f64::INFINITY, f64::from_bits(1));
        let qn = f64::from_bits(0xFFF8_0001_0000_0001);
        let vs = [-inf, -1.0, -sub, -0.0, 0.0, sub, 1.0, inf];
        for min in [false, true] {
            let nk = f64_argext_key_u64(f64::NAN, min);
            assert!(vs.iter().all(|&v| nk > f64_argext_key_u64(v, min)));
            assert_eq!(f64_argext_key_u64(qn, min), u64::MAX);
            for w in vs.windows(2) {
                let (a, b) = (f64_argext_key_u64(w[0], min), f64_argext_key_u64(w[1], min));
                assert!((w[0] == w[1] && a == b) || (min && a > b) || (!min && a < b));
            }
        }
    }

    #[test]
    fn run_argext_cuda_dtypes_nan_ties_strided_and_validation() {
        let c = new_mock_cuda_context(940).expect("mock cuda");
        let (inf, qn, hi) = (f32::INFINITY, f32::from_bits(0xFFC0_0001), 1i64 << 55);
        let f32c = |v: &[f32], exp| ck_le(&c, DType::F32, f32::to_le_bytes, v, exp);
        f32c(&[1.0, inf, -inf, f32::NAN, qn, 9.0], (3, 3));
        f32c(&[-0.0, 0.0, -1.0, -1.0], (0, 2));
        f32c(&[0.0, -0.0, 1.0, 1.0], (2, 0));
        f32c(&[5.0; 4], (0, 0));
        let fv = [0.5f32, -2.0, 3.0, 3.0, -2.0];
        let f16 = |v: f32| DType::f32_to_f16_bits(v).to_le_bytes();
        let bf16 = |v: f32| DType::f32_to_bf16_bits(v).to_le_bytes();
        ck_le(&c, DType::F16, f16, &fv, (2, 1));
        ck_le(&c, DType::BF16, bf16, &fv, (2, 1));
        let v64 = [1.0f64, f64::NAN, -9.0, 9.0, f64::NAN];
        ck_le(&c, DType::F64, f64::to_le_bytes, &v64, (1, 1));
        let v16 = [i16::MIN, 7, i16::MAX, i16::MAX, i16::MIN];
        ck_le(&c, DType::I16, i16::to_le_bytes, &v16, (2, 0));
        let v32 = [0i32, i32::MIN, 42, i32::MAX, i32::MIN];
        ck_le(&c, DType::I32, i32::to_le_bytes, &v32, (3, 1));
        let v64i = [i64::MIN, hi + 1, hi + 2, i64::MAX, i64::MIN];
        ck_le(&c, DType::I64, i64::to_le_bytes, &v64i, (3, 0));
        let v64u = [u64::MAX, 0, 5, u64::MAX, 0];
        ck_le(&c, DType::U64, u64::to_le_bytes, &v64u, (0, 1));

        let m = [1.0f32, 9.0, 4.0, 8.0, 2.0, 6.0];
        let mat: Vec<u8> = m.into_iter().flat_map(f32::to_le_bytes).collect();
        let bt = StorageBuffer::Cuda(c.alloc_from_bytes(&mat).expect("bt"));
        let (sh, st) = (Shape::new(&[3, 2]), Strides::new(&[1, 3]));
        let view = tv(&bt, &sh, &st, DType::F32);
        let (s_mx, mx) = c.run_argext_cuda(view, 1, true, false).expect("mx");
        let (s_mn, mn) = c.run_argext_cuda(view, 1, false, true).expect("mn");
        assert_eq!((s_mx.dims(), s_mn.dims()), (&[3, 1][..], &[3][..]));
        assert_eq!(i64s(&mx.read_to_host_bytes().expect("d2h")), vec![1, 0, 1]);
        assert_eq!(i64s(&mn.read_to_host_bytes().expect("d2h")), vec![0, 1, 0]);
        let (se, te) = (Shape::new(&[2, 0]), Strides::new(&[0, 1]));
        let (sc, tc) = (Shape::new(&[1]), Strides::new(&[1]));
        let ev = tv(&bt, &se, &te, DType::F32);
        assert!(c.run_argext_cuda(ev, 1, false, false).is_err());
        let cv = tv(&bt, &sc, &tc, DType::Complex64);
        assert!(matches!(
            c.run_argext_cuda(cv, 0, false, false),
            Err(FireError::DTypeMismatch(_))
        ));
    }

    #[test]
    fn run_argext_cuda_vocab32768_graph_capture_and_zero_fallback() {
        let ord = 941usize;
        let ctx = new_mock_cuda_context(ord).expect("mock cuda");
        let _guard = MockCudaContextGuard::install(ord, ctx.clone());
        let v = 32_768usize;
        let mut logits = vec![-1.0f32; 2 * v];
        (logits[12_345], logits[20_000], logits[3_210]) = (42.5, 42.5, -99.0);
        (logits[v + 32_767], logits[v + 7]) = (17.0, -50.0);
        let bytes: Vec<u8> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
        let (sh, st) = (Shape::new(&[2, v]), Strides::new(&[v, 1]));
        let bv = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bytes).expect("v"));
        let view = tv(&bv, &sh, &st, DType::F32);
        let got = |b: &StorageBuffer| i64s(&b.copy_to_host_bytes().expect("d2h"));

        let before = execution_stats();
        let lt_before = mock_cuda_thread_launch_count();
        let (s_mx, out_mx) = run_argmax(view, 1, false).expect("argmax");
        let (s_mn, out_mn) = run_argmin(view, 1, true).expect("argmin");
        let lt_after = mock_cuda_thread_launch_count();
        let after = execution_stats();
        assert_eq!((s_mx.dims(), s_mn.dims()), (&[2][..], &[2, 1][..]));
        assert_eq!(got(&out_mx), vec![12_345, 32_767]);
        assert_eq!(got(&out_mn), vec![3_210, 7]);
        assert_eq!(lt_after, lt_before + 2);
        assert!(after.cuda_ops >= before.cuda_ops + 2);

        let stream = CudaStream::new(ord, 0).expect("stream");
        let prev = set_current_cuda_stream(stream.clone());
        let graph = CudaGraph::new(ord);
        graph.capture_begin(Some(&stream)).expect("begin");
        let lb = mock_cuda_thread_launch_count();
        let (cap_sh, cap_buf) = ctx.run_argext_cuda(view, 1, false, false).expect("cap");
        let la = mock_cuda_thread_launch_count();
        graph.capture_end().expect("end");
        set_current_cuda_stream(prev);
        assert_eq!((cap_sh.dims(), cap_buf.len()), (&[2][..], 16));
        assert_eq!(la, lb + 1);
        let unavail =
            crate::dispatch_cuda_rocm::ensure_discrete_gpu_ready(Device::Cuda(usize::MAX));
        assert!(matches!(unavail, Err(FireError::BackendUnavailable(_))));
    }

    #[test]
    fn run_max_min_dim_cuda_all_15_dtypes_nan_ties_and_zero_fallback() {
        use super::CUDA_ARGEXT_VAL_SRC;
        use crate::{run_max_dim, run_min_dim};

        assert!(!CUDA_ARGEXT_VAL_SRC.contains("#include"));
        assert!(!CUDA_ARGEXT_VAL_SRC.contains("fused"));
        assert!(CUDA_ARGEXT_VAL_SRC.contains(r#"extern "C" __global__ void fire_cuda_argext_val("#));

        let ord = 942usize;
        let ctx = new_mock_cuda_context(ord).expect("mock cuda");
        let _guard = MockCudaContextGuard::install(ord, ctx.clone());

        let check_pair = |dt: DType,
                          bytes: &[u8],
                          dims: &[usize],
                          dim: usize,
                          exp_max: (&[u8], &[i64]),
                          exp_min: (&[u8], &[i64])| {
            let sh = Shape::new(dims);
            let st = Strides::contiguous(&sh);
            let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(bytes).expect("alloc"));
            let v = tv(&buf, &sh, &st, dt);
            let lb = mock_cuda_thread_launch_count();
            let cb = execution_stats().cuda_ops;
            let (s_mx, v_mx, i_mx) = run_max_dim(v, dim, false).expect("run_max_dim");
            let (s_mn, v_mn, i_mn) = run_min_dim(v, dim, true).expect("run_min_dim");
            let la = mock_cuda_thread_launch_count();
            let ca = execution_stats().cuda_ops;
            assert_eq!(la, lb + 2, "dtype={dt}: expected 2 CUDA launches");
            assert!(ca >= cb + 2, "dtype={dt}: expected cuda_ops += 2");
            assert_eq!(
                v_mx.copy_to_host_bytes().expect("d2h"),
                exp_max.0,
                "max vals dtype={dt}"
            );
            assert_eq!(
                i64s(&i_mx.copy_to_host_bytes().expect("d2h")),
                exp_max.1,
                "max idxs dtype={dt}"
            );
            assert_eq!(
                v_mn.copy_to_host_bytes().expect("d2h"),
                exp_min.0,
                "min vals dtype={dt}"
            );
            assert_eq!(
                i64s(&i_mn.copy_to_host_bytes().expect("d2h")),
                exp_min.1,
                "min idxs dtype={dt}"
            );
            assert_eq!(s_mx.rank() + 1, s_mn.rank());
        };

        let f32_in: Vec<u8> = [1.0f32, 9.5, -2.0, 9.5]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        check_pair(
            DType::F32,
            &f32_in,
            &[4],
            0,
            (&9.5f32.to_le_bytes(), &[1]),
            (&(-2.0f32).to_le_bytes(), &[2]),
        );

        let f16_in: Vec<u8> = [0.5f32, -2.0, 3.0]
            .into_iter()
            .flat_map(|v| DType::f32_to_f16_bits(v).to_le_bytes())
            .collect();
        check_pair(
            DType::F16,
            &f16_in,
            &[3],
            0,
            (&DType::f32_to_f16_bits(3.0).to_le_bytes(), &[2]),
            (&DType::f32_to_f16_bits(-2.0).to_le_bytes(), &[1]),
        );

        let bf16_in: Vec<u8> = [0.5f32, -2.0, 3.0]
            .into_iter()
            .flat_map(|v| DType::f32_to_bf16_bits(v).to_le_bytes())
            .collect();
        check_pair(
            DType::BF16,
            &bf16_in,
            &[3],
            0,
            (&DType::f32_to_bf16_bits(3.0).to_le_bytes(), &[2]),
            (&DType::f32_to_bf16_bits(-2.0).to_le_bytes(), &[1]),
        );

        let f64_in: Vec<u8> = [1.0f64, -9.0, 4.0]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        check_pair(
            DType::F64,
            &f64_in,
            &[3],
            0,
            (&4.0f64.to_le_bytes(), &[2]),
            (&(-9.0f64).to_le_bytes(), &[1]),
        );

        let f8e4: Vec<u8> = [1.0f32, -4.0, 2.0]
            .into_iter()
            .map(DType::f32_to_f8e4m3fn_bits)
            .collect();
        check_pair(
            DType::F8E4M3Fn,
            &f8e4,
            &[3],
            0,
            (&[DType::f32_to_f8e4m3fn_bits(2.0)], &[2]),
            (&[DType::f32_to_f8e4m3fn_bits(-4.0)], &[1]),
        );

        let f8e5: Vec<u8> = [1.0f32, -4.0, 2.0]
            .into_iter()
            .map(DType::f32_to_f8e5m2_bits)
            .collect();
        check_pair(
            DType::F8E5M2,
            &f8e5,
            &[3],
            0,
            (&[DType::f32_to_f8e5m2_bits(2.0)], &[2]),
            (&[DType::f32_to_f8e5m2_bits(-4.0)], &[1]),
        );

        let i8_in: Vec<u8> = [-5i8, 12, -120].into_iter().map(|v| v as u8).collect();
        check_pair(
            DType::I8,
            &i8_in,
            &[3],
            0,
            (&[12u8], &[1]),
            (&[(-120i8) as u8], &[2]),
        );
        check_pair(
            DType::U8,
            &[5u8, 250, 1],
            &[3],
            0,
            (&[250u8], &[1]),
            (&[1u8], &[2]),
        );
        check_pair(
            DType::Bool,
            &[0u8, 1, 1],
            &[3],
            0,
            (&[1u8], &[1]),
            (&[0u8], &[0]),
        );

        let i16_in: Vec<u8> = [-300i16, 1200, 1200]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        check_pair(
            DType::I16,
            &i16_in,
            &[3],
            0,
            (&1200i16.to_le_bytes(), &[1]),
            (&(-300i16).to_le_bytes(), &[0]),
        );
        let u16_in: Vec<u8> = [10u16, 65000, 3]
            .into_iter()
            .flat_map(u16::to_le_bytes)
            .collect();
        check_pair(
            DType::U16,
            &u16_in,
            &[3],
            0,
            (&65000u16.to_le_bytes(), &[1]),
            (&3u16.to_le_bytes(), &[2]),
        );

        let i32_in: Vec<u8> = [i32::MIN, 42, i32::MAX]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        check_pair(
            DType::I32,
            &i32_in,
            &[3],
            0,
            (&i32::MAX.to_le_bytes(), &[2]),
            (&i32::MIN.to_le_bytes(), &[0]),
        );
        let u32_in: Vec<u8> = [u32::MAX, 0, 7]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect();
        check_pair(
            DType::U32,
            &u32_in,
            &[3],
            0,
            (&u32::MAX.to_le_bytes(), &[0]),
            (&0u32.to_le_bytes(), &[1]),
        );

        let hi = (1i64 << 55) + 7;
        let i64_in: Vec<u8> = [i64::MIN, hi, hi + 1]
            .into_iter()
            .flat_map(i64::to_le_bytes)
            .collect();
        check_pair(
            DType::I64,
            &i64_in,
            &[3],
            0,
            (&(hi + 1).to_le_bytes(), &[2]),
            (&i64::MIN.to_le_bytes(), &[0]),
        );
        let u64_in: Vec<u8> = [u64::MAX - 1, u64::MAX, 5]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        check_pair(
            DType::U64,
            &u64_in,
            &[3],
            0,
            (&u64::MAX.to_le_bytes(), &[1]),
            (&5u64.to_le_bytes(), &[2]),
        );

        // NaN propagation wins both max and min with first NaN index.
        let nan_in: Vec<u8> = [1.0f32, f32::NAN, 99.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        let sh = Shape::new(&[3]);
        let st = Strides::contiguous(&sh);
        let nb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&nan_in).expect("nan"));
        let nv = tv(&nb, &sh, &st, DType::F32);
        let (_, v_mx, i_mx) = run_max_dim(nv, 0, false).expect("nan max");
        let (_, v_mn, i_mn) = run_min_dim(nv, 0, false).expect("nan min");
        assert!(
            f32::from_le_bytes(v_mx.copy_to_host_bytes().expect("d2h").try_into().unwrap())
                .is_nan()
        );
        assert!(
            f32::from_le_bytes(v_mn.copy_to_host_bytes().expect("d2h").try_into().unwrap())
                .is_nan()
        );
        assert_eq!(i64s(&i_mx.copy_to_host_bytes().expect("d2h")), vec![1]);
        assert_eq!(i64s(&i_mn.copy_to_host_bytes().expect("d2h")), vec![1]);
    }
}
