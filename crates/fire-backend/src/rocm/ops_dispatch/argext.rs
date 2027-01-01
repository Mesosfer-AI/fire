//! Native ROCm `argmax` and `argmin` axis-reduction kernel (`fire_hip_argext`)
//! across all 15 non-complex dtypes with deterministic mock-ROCm simulation.

use fire_types::{DType, FireError, FireResult, Shape};

use super::flex_attention::arg_ptr;
use super::{
    checked_bytes, checked_u32, checked_u64, ensure_contiguous_rocm_w13, is_mock_rocm,
    require_rocm_view_w13, BLOCK_1D,
};
use crate::rocm::async_rt::{current_rocm_stream, is_rocm_capture_active};
use crate::rocm::kernels::hip_dtype_header_str;
use crate::rocm::kernels_moe_dtype17::wave13_dtype17_code;
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::TensorView;

const _: () = assert!(BLOCK_1D == 256);
const MAX_GRID_X: usize = 65_535;

macro_rules! hip_argext_helpers_str {
    () => {
        concat!(
            hip_dtype_header_str!(),
            r#"
__device__ __forceinline__ unsigned long long fire_argext_f64_to_u64(double d) {
    union { unsigned long long i; double f; } x; x.f = d; return x.i;
}
__device__ __forceinline__ unsigned long long fire_argext_f32_key(float v, int is_min) {
    unsigned int b = fire_f32_to_u32(v);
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
"#
        )
    };
}

/// Standalone zero-`#include` HIPRTC C++ source for `fire_hip_argext`
/// (256-thread shared-memory binary tree reduction across all 15 non-complex dtypes).
pub(crate) const HIP_ARGEXT_SRC: &str = concat!(
    hip_argext_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_argext(
    const unsigned char* __restrict__ src, long long* __restrict__ out, unsigned long long src_off,
    unsigned long long outer, unsigned long long axis, unsigned long long inner, int dt, int is_min
) {
    __shared__ unsigned long long s_keys[256];
    __shared__ int s_idxs[256];
    unsigned long long total_slices = outer * inner;
    unsigned int tid = threadIdx.x;
    for (unsigned long long slice = (unsigned long long)blockIdx.x; slice < total_slices; slice += (unsigned long long)gridDim.x) {
        unsigned long long o = slice / inner, i = slice - o * inner;
        unsigned long long base = src_off + o * axis * inner + i, best_key = 0ULL;
        int best_idx = -1;
        for (unsigned long long k = (unsigned long long)tid; k < axis; k += 256ULL) {
            unsigned long long ck = fire_argext_key_u64(src, base + k * inner, dt, is_min);
            if (fire_argext_better(ck, (int)k, best_key, best_idx)) { best_key = ck; best_idx = (int)k; }
        }
        s_keys[tid] = best_key;
        s_idxs[tid] = best_idx;
        __syncthreads();
        for (unsigned int off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                unsigned long long ok = s_keys[tid + off];
                int oi = s_idxs[tid + off];
                if (fire_argext_better(ok, oi, s_keys[tid], s_idxs[tid])) {
                    s_keys[tid] = ok;
                    s_idxs[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) out[slice] = (long long)s_idxs[0];
        __syncthreads();
    }
}
"#
);

/// Standalone zero-`#include` HIPRTC C++ source for `fire_hip_argext_val`
/// (1-pass `max_dim`/`min_dim` returning winning element bytes and `I64` indices).
pub(crate) const HIP_ARGEXT_VAL_SRC: &str = concat!(
    hip_argext_helpers_str!(),
    r#"
extern "C" __global__ void fire_hip_argext_val(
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
    __shared__ unsigned long long s_keys[256];
    __shared__ int s_idxs[256];
    unsigned long long total_slices = outer * inner;
    unsigned int tid = threadIdx.x;
    for (unsigned long long slice = (unsigned long long)blockIdx.x; slice < total_slices; slice += (unsigned long long)gridDim.x) {
        unsigned long long o = slice / inner, i = slice - o * inner;
        unsigned long long base = src_off + o * axis * inner + i, best_key = 0ULL;
        int best_idx = -1;
        for (unsigned long long k = (unsigned long long)tid; k < axis; k += 256ULL) {
            unsigned long long ck = fire_argext_key_u64(src, base + k * inner, dt, is_min);
            if (fire_argext_better(ck, (int)k, best_key, best_idx)) { best_key = ck; best_idx = (int)k; }
        }
        s_keys[tid] = best_key;
        s_idxs[tid] = best_idx;
        __syncthreads();
        for (unsigned int off = 128u; off > 0u; off >>= 1u) {
            if (tid < off) {
                unsigned long long ok = s_keys[tid + off];
                int oi = s_idxs[tid + off];
                if (fire_argext_better(ok, oi, s_keys[tid], s_idxs[tid])) {
                    s_keys[tid] = ok;
                    s_idxs[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0u) {
            int win_idx = s_idxs[0];
            out_idxs[slice] = (long long)win_idx;
            unsigned long long eb = (unsigned long long)elem_bytes;
            unsigned long long src_b = (base + (unsigned long long)win_idx * inner) * eb;
            unsigned long long dst_b = slice * eb;
            for (unsigned long long b = 0ULL; b < eb; ++b) {
                out_vals[dst_b + b] = src[src_b + b];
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

impl RocmContext {
    /// Runs `argmax` (`is_min == false`) or `argmin` (`is_min == true`) along `dim` natively on
    /// ROCm across all 15 non-complex dtypes, returning `(out_shape, i64_indices_buf)`.
    pub fn run_argext_rocm(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_min: bool,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_argext_rocm";
        let op = if is_min { "argmin" } else { "argmax" };
        if x.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: unsupported complex {}",
                x.dtype
            )));
        }
        let mut dt_i32 = wave13_dtype17_code(x.dtype);
        let _ = require_rocm_view_w13(self, &x, OP, "x")?;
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
            return Ok((out_shape, self.alloc_zeroed(0)?));
        }

        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let prod = |s: &[usize]| -> FireResult<usize> {
            s.iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dim overflow")))
        };
        let (outer, inner) = (prod(&dims[..dim])?, prod(&dims[dim + 1..])?);
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slice overflow")))?;

        let out = self.pool.alloc_uninit(checked_bytes(out_numel, 8, OP)?)?;
        let mut sp = x_buf.device_ptr();
        let mut op_ptr = out.device_ptr();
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
        // `fire_hip_argext` in `HIP_ARGEXT_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_argext",
                HIP_ARGEXT_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let cur = current_rocm_stream(self.ordinal());
        if is_mock_rocm(self)
            && !is_rocm_capture_active(self.ordinal(), cur.stream_id(), cur.raw_handle())
        {
            let src_bytes = x_buf.as_buf().read_to_host_bytes()?;
            let out_bytes =
                simulate_argext_host(&src_bytes, x_off_sz, [outer, axis, inner], x.dtype, is_min)?;
            out.write_from_host_bytes(&out_bytes)?;
        }
        Ok((out_shape, out))
    }

    /// Runs `max(dim)` (`is_min == false`) or `min(dim)` (`is_min == true`) in 1 pass natively on
    /// ROCm across all 15 non-complex dtypes, returning `(out_shape, vals_buf, i64_indices_buf)`.
    pub fn run_argext_val_rocm(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_min: bool,
    ) -> FireResult<(Shape, RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_argext_val_rocm";
        let op = if is_min { "min" } else { "max" };
        if x.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: unsupported complex {}",
                x.dtype
            )));
        }
        let mut dt_i32 = wave13_dtype17_code(x.dtype);
        let _ = require_rocm_view_w13(self, &x, OP, "x")?;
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
            return Ok((out_shape, self.alloc_zeroed(0)?, self.alloc_zeroed(0)?));
        }

        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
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
        let out_vals = self.pool.alloc_uninit(checked_bytes(out_numel, eb, OP)?)?;
        let out_idxs = self.pool.alloc_uninit(checked_bytes(out_numel, 8, OP)?)?;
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
        // capacities; `args` matches `fire_hip_argext_val` in `HIP_ARGEXT_VAL_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_argext_val",
                HIP_ARGEXT_VAL_SRC,
                &[],
                [gx, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let cur = current_rocm_stream(self.ordinal());
        if is_mock_rocm(self)
            && !is_rocm_capture_active(self.ordinal(), cur.stream_id(), cur.raw_handle())
        {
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

    use super::{f64_argext_key_u64, HIP_ARGEXT_SRC};
    use crate::rocm::async_rt::{set_current_rocm_stream, HipGraph, RocmStream};
    use crate::rocm::ops_dispatch::{
        mock_rocm_launch_count, new_mock_rocm_context, MockRocmContextGuard,
    };
    use crate::rocm::RocmContext;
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
        c: &RocmContext,
        dt: DType,
        enc: impl Fn(T) -> [u8; N],
        vals: &[T],
        (emax, emin): (i64, i64),
    ) {
        let bytes: Vec<u8> = vals.iter().copied().flat_map(enc).collect();
        let (sh, st) = (Shape::new(&[vals.len()]), Strides::new(&[1]));
        let buf = StorageBuffer::Rocm(c.alloc_from_bytes(&bytes).expect("alloc"));
        let v = tv(&buf, &sh, &st, dt);
        let (s_mx, mx) = c.run_argext_rocm(v, 0, true, false).expect("mx");
        let (s_mn, mn) = c.run_argext_rocm(v, 0, false, true).expect("mn");
        assert_eq!((s_mx.dims(), s_mn.dims()), (&[1][..], &[][..]));
        assert_eq!(i64s(&mx.read_to_host_bytes().expect("d2h")), vec![emax]);
        assert_eq!(i64s(&mn.read_to_host_bytes().expect("d2h")), vec![emin]);
    }

    #[test]
    fn argext_rocm_kernel_hygiene_and_bijection() {
        assert!(!HIP_ARGEXT_SRC.contains("#include"));
        assert!(!HIP_ARGEXT_SRC.contains("__float_as_uint"));
        assert!(!HIP_ARGEXT_SRC.contains("__shfl_down_sync"));
        assert!(HIP_ARGEXT_SRC.contains("fire_f32_to_u32"));
        assert!(HIP_ARGEXT_SRC.contains(r#"extern "C" __global__ void fire_hip_argext("#));
        let (mut stk, mut in_s, mut esc) = (Vec::new(), false, false);
        for c in HIP_ARGEXT_SRC.chars() {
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
    fn run_argext_rocm_dtypes_nan_ties_strided_and_validation() {
        let c = new_mock_rocm_context(991).expect("mock rocm");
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

        let f8_43 = |v: f32| [DType::f32_to_f8e4m3fn_bits(v)];
        let f8_52 = |v: f32| [DType::f32_to_f8e5m2_bits(v)];
        ck_le(
            &c,
            DType::F8E4M3Fn,
            f8_43,
            &[1.0, f32::NAN, -2.0, 3.0],
            (1, 1),
        );
        ck_le(
            &c,
            DType::F8E5M2,
            f8_52,
            &[1.0, -2.0, f32::NAN, 3.0],
            (2, 2),
        );
        ck_le(&c, DType::F8E4M3Fn, f8_43, &fv, (2, 1));
        ck_le(&c, DType::F8E5M2, f8_52, &fv, (2, 1));

        let v64 = [1.0f64, f64::NAN, -9.0, 9.0, f64::NAN];
        ck_le(&c, DType::F64, f64::to_le_bytes, &v64, (1, 1));
        ck_le(
            &c,
            DType::I8,
            |v: i8| [v as u8],
            &[i8::MIN, -3, i8::MAX, i8::MAX, i8::MIN],
            (2, 0),
        );
        ck_le(
            &c,
            DType::U8,
            |v: u8| [v],
            &[10u8, u8::MAX, 0, u8::MAX, 0],
            (1, 2),
        );
        ck_le(&c, DType::Bool, |v: u8| [v], &[0u8, 2, 1, 0], (1, 0));
        let v16 = [i16::MIN, 7, i16::MAX, i16::MAX, i16::MIN];
        ck_le(&c, DType::I16, i16::to_le_bytes, &v16, (2, 0));
        let v16u = [u16::MAX, 0, 7, u16::MAX, 0];
        ck_le(&c, DType::U16, u16::to_le_bytes, &v16u, (0, 1));
        let v32 = [0i32, i32::MIN, 42, i32::MAX, i32::MIN];
        ck_le(&c, DType::I32, i32::to_le_bytes, &v32, (3, 1));
        let v32u = [10u32, u32::MAX, 0, u32::MAX, 0];
        ck_le(&c, DType::U32, u32::to_le_bytes, &v32u, (1, 2));
        let v64i = [i64::MIN, hi + 1, hi + 2, i64::MAX, i64::MIN];
        ck_le(&c, DType::I64, i64::to_le_bytes, &v64i, (3, 0));
        let v64u = [u64::MAX, 0, 5, u64::MAX, 0];
        ck_le(&c, DType::U64, u64::to_le_bytes, &v64u, (0, 1));

        let m = [1.0f32, 9.0, 4.0, 8.0, 2.0, 6.0];
        let mat: Vec<u8> = m.into_iter().flat_map(f32::to_le_bytes).collect();
        let bt = StorageBuffer::Rocm(c.alloc_from_bytes(&mat).expect("bt"));
        let (sh, st) = (Shape::new(&[3, 2]), Strides::new(&[1, 3]));
        let view = tv(&bt, &sh, &st, DType::F32);
        let (s_mx, mx) = c.run_argext_rocm(view, 1, true, false).expect("mx");
        let (s_mn, mn) = c.run_argext_rocm(view, 1, false, true).expect("mn");
        assert_eq!((s_mx.dims(), s_mn.dims()), (&[3, 1][..], &[3][..]));
        assert_eq!(i64s(&mx.read_to_host_bytes().expect("d2h")), vec![1, 0, 1]);
        assert_eq!(i64s(&mn.read_to_host_bytes().expect("d2h")), vec![0, 1, 0]);

        let (sz_sh, sz_st) = (Shape::new(&[0, 3]), Strides::new(&[3, 1]));
        let (s_empty, b_empty) = c
            .run_argext_rocm(tv(&bt, &sz_sh, &sz_st, DType::F32), 1, false, false)
            .expect("empty slices");
        assert_eq!((s_empty.dims(), b_empty.len()), (&[0][..], 0));

        let (se, te) = (Shape::new(&[2, 0]), Strides::new(&[0, 1]));
        let (sc, tc) = (Shape::new(&[1]), Strides::new(&[1]));
        let ev = tv(&bt, &se, &te, DType::F32);
        assert!(c.run_argext_rocm(ev, 1, false, false).is_err());
        assert!(c.run_argext_rocm(view, 5, false, false).is_err());
        for cdt in [DType::Complex64, DType::Complex128] {
            let cv = tv(&bt, &sc, &tc, cdt);
            assert!(matches!(
                c.run_argext_rocm(cv, 0, false, false),
                Err(FireError::DTypeMismatch(_))
            ));
        }
    }

    #[test]
    fn run_argext_rocm_vocab32768_graph_capture_and_zero_fallback() {
        let ord = 992usize;
        let ctx = new_mock_rocm_context(ord).expect("mock rocm");
        let _guard = MockRocmContextGuard::install(ord, ctx.clone());
        let v = 32_768usize;
        let mut logits = vec![-1.0f32; 2 * v];
        (logits[12_345], logits[20_000], logits[3_210]) = (42.5, 42.5, -99.0);
        (logits[v + 32_767], logits[v + 7]) = (17.0, -50.0);
        let bytes: Vec<u8> = logits.into_iter().flat_map(f32::to_le_bytes).collect();
        let (sh, st) = (Shape::new(&[2, v]), Strides::new(&[v, 1]));
        let bv = StorageBuffer::Rocm(ctx.alloc_from_bytes(&bytes).expect("v"));
        let view = tv(&bv, &sh, &st, DType::F32);
        let got = |b: &StorageBuffer| i64s(&b.copy_to_host_bytes().expect("d2h"));

        let before = execution_stats();
        let lt_before = mock_rocm_launch_count();
        let (s_mx, out_mx) = run_argmax(view, 1, false).expect("argmax");
        let (s_mn, out_mn) = run_argmin(view, 1, true).expect("argmin");
        let lt_after = mock_rocm_launch_count();
        let after = execution_stats();
        assert_eq!((s_mx.dims(), s_mn.dims()), (&[2][..], &[2, 1][..]));
        assert_eq!(got(&out_mx), vec![12_345, 32_767]);
        assert_eq!(got(&out_mn), vec![3_210, 7]);
        assert!(lt_after >= lt_before + 2);
        assert!(after.rocm_ops >= before.rocm_ops + 2);
        assert_eq!(after.cpu_fallback_ops, before.cpu_fallback_ops);

        let stream = RocmStream::new(ord, 0).expect("stream");
        let prev = set_current_rocm_stream(stream.clone());
        let graph = HipGraph::new(ord);
        graph.capture_begin(Some(&stream)).expect("begin");
        let lb = mock_rocm_launch_count();
        let (cap_sh, cap_buf) = ctx.run_argext_rocm(view, 1, false, false).expect("cap");
        let la = mock_rocm_launch_count();
        graph.capture_end().expect("end");
        set_current_rocm_stream(prev);
        assert_eq!((cap_sh.dims(), cap_buf.len()), (&[2][..], 16));
        assert!(la > lb);
        let unavail =
            crate::dispatch_cuda_rocm::ensure_discrete_gpu_ready(Device::Rocm(usize::MAX));
        assert!(matches!(unavail, Err(FireError::BackendUnavailable(_))));
    }
}
