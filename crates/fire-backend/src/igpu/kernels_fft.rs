//! OpenCL iGPU zero-fallback kernels for `Complex64` arithmetic, overlap-add, and arbitrary-length 1D FFT.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::fft::{checked_dim_product, ComplexBinaryOp, ComplexUnaryOp, FftNorm};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    pack_u32_8, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds, IgpuContext,
};
use crate::TensorView;

// ============================================================================
// OpenCL C 1.2 / 3.0 Kernel Sources (64-bit ulong indexing, zero fp64 ext)
// ============================================================================

/// Packs `(real, imag)` or computes `polar(abs, angle)` from two contiguous `F32` buffers into `Complex64`.
const COMPLEX_PACK_POLAR_SRC: &str = r#"
__kernel void complex_pack_polar_c64(
    const __global float* a,
    const __global float* b,
    __global float* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint is_polar
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float av = a[(ulong)a_off + gid];
    float bv = b[(ulong)b_off + gid];
    ulong dst = 2ul * gid;
    if (is_polar != 0u) {
        out[dst] = av * cos(bv);
        out[dst + 1ul] = av * sin(bv);
    } else {
        out[dst] = av;
        out[dst + 1ul] = bv;
    }
}
"#;

/// Unary `Complex64` ops: `0=real`, `1=imag`, `2=conj`, `3=abs`, `4=angle`, `5=neg`.
const COMPLEX_UNARY_SRC: &str = r#"
__kernel void complex_unary_c64(
    const __global float* x,
    __global float* out,
    const uint x_off,
    const uint numel,
    const uint op_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong src = 2ul * ((ulong)x_off + gid);
    float re = x[src];
    float im = x[src + 1ul];
    if (op_code == 0u) {
        out[gid] = re;
    } else if (op_code == 1u) {
        out[gid] = im;
    } else if (op_code == 2u) {
        ulong dst = 2ul * gid;
        out[dst] = re;
        out[dst + 1ul] = -im;
    } else if (op_code == 3u) {
        out[gid] = hypot(re, im);
    } else if (op_code == 4u) {
        out[gid] = atan2(im, re);
    } else {
        ulong dst = 2ul * gid;
        out[dst] = -re;
        out[dst + 1ul] = -im;
    }
}
"#;

/// Analytical Wirtinger backwards for `complex_abs` (`mode=0`) and `angle` (`mode=1`) on `Complex64`.
const COMPLEX_ABS_ANGLE_BWD_SRC: &str = r#"
__kernel void complex_abs_angle_bwd_c64(
    const __global float* grad_out,
    const __global float* x,
    __global float* out,
    const uint g_off,
    const uint x_off,
    const uint numel,
    const uint mode
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    float g = grad_out[(ulong)g_off + gid];
    ulong x_idx = 2ul * ((ulong)x_off + gid);
    float re = x[x_idx];
    float im = x[x_idx + 1ul];
    float r = hypot(re, im);
    ulong dst = 2ul * gid;
    if (r == 0.0f) {
        out[dst] = 0.0f;
        out[dst + 1ul] = 0.0f;
    } else if (mode == 0u) {
        float inv_r = 1.0f / r;
        out[dst] = g * (re * inv_r);
        out[dst + 1ul] = g * (im * inv_r);
    } else {
        float inv_r = 1.0f / r;
        out[dst] = -(g * (im * inv_r)) * inv_r;
        out[dst + 1ul] = (g * (re * inv_r)) * inv_r;
    }
}
"#;

/// Dense binary `Complex64` ops (`0=add`, `1=sub`, `2=mul`, `3=div` with Smith's algorithm).
const COMPLEX_BINARY_DENSE_SRC: &str = r#"
static inline float2 fire_cbin(float ar, float ai, float br, float bi, uint op_code) {
    if (op_code == 0u) {
        return (float2)(ar + br, ai + bi);
    } else if (op_code == 1u) {
        return (float2)(ar - br, ai - bi);
    } else if (op_code == 2u) {
        return (float2)(ar * br - ai * bi, ar * bi + ai * br);
    } else {
        if (fabs(br) >= fabs(bi)) {
            float r = bi / br;
            float d = br + bi * r;
            return (float2)((ar + ai * r) / d, (ai - ar * r) / d);
        } else {
            float r = br / bi;
            float d = bi + br * r;
            return (float2)((ar * r + ai) / d, (ai * r - ar) / d);
        }
    }
}

__kernel void complex_binary_dense_c64(
    const __global float* a,
    const __global float* b,
    __global float* out,
    const uint a_off,
    const uint b_off,
    const uint numel,
    const uint op_code
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong ia = 2ul * ((ulong)a_off + gid);
    ulong ib = 2ul * ((ulong)b_off + gid);
    float2 res = fire_cbin(a[ia], a[ia + 1ul], b[ib], b[ib + 1ul], op_code);
    ulong dst = 2ul * gid;
    out[dst] = res.x;
    out[dst + 1ul] = res.y;
}
"#;

/// Broadcast/strided binary `Complex64` ops up to rank 8.
const COMPLEX_BINARY_BCAST_SRC: &str = r#"
static inline float2 fire_cbin_b(float ar, float ai, float br, float bi, uint op_code) {
    if (op_code == 0u) {
        return (float2)(ar + br, ai + bi);
    } else if (op_code == 1u) {
        return (float2)(ar - br, ai - bi);
    } else if (op_code == 2u) {
        return (float2)(ar * br - ai * bi, ar * bi + ai * br);
    } else {
        if (fabs(br) >= fabs(bi)) {
            float r = bi / br;
            float d = br + bi * r;
            return (float2)((ar + ai * r) / d, (ai - ar * r) / d);
        } else {
            float r = br / bi;
            float d = bi + br * r;
            return (float2)((ar * r + ai) / d, (ai * r - ar) / d);
        }
    }
}

__kernel void complex_binary_bcast_c64(
    const __global float* a,
    const __global float* b,
    __global float* out,
    const uint numel,
    const uint rank,
    const uint a_off,
    const uint b_off,
    const uint op_code,
    const uint d0, const uint d1, const uint d2, const uint d3,
    const uint d4, const uint d5, const uint d6, const uint d7,
    const uint as0, const uint as1, const uint as2, const uint as3,
    const uint as4, const uint as5, const uint as6, const uint as7,
    const uint bs0, const uint bs1, const uint bs2, const uint bs3,
    const uint bs4, const uint bs5, const uint bs6, const uint bs7
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    uint dims[8] = {d0, d1, d2, d3, d4, d5, d6, d7};
    uint a_s[8] = {as0, as1, as2, as3, as4, as5, as6, as7};
    uint b_s[8] = {bs0, bs1, bs2, bs3, bs4, bs5, bs6, bs7};
    ulong rem = gid;
    ulong ia = (ulong)a_off;
    ulong ib = (ulong)b_off;
    for (int i = (int)rank - 1; i >= 0; --i) {
        ulong dim = (ulong)dims[i];
        ulong coord = rem % dim;
        rem /= dim;
        ia += coord * (ulong)a_s[i];
        ib += coord * (ulong)b_s[i];
    }
    ulong fa = 2ul * ia;
    ulong fb = 2ul * ib;
    float2 res = fire_cbin_b(a[fa], a[fa + 1ul], b[fb], b[fb + 1ul], op_code);
    ulong dst = 2ul * gid;
    out[dst] = res.x;
    out[dst + 1ul] = res.y;
}
"#;

/// Scales interior one-sided FFT frequency bins `1 .. (n - 1)/2 + 1` along `dim` by `factor`.
const SCALE_RFFT_BINS_SRC: &str = r#"
__kernel void scale_rfft_bins_c64(
    const __global float* x,
    __global float* out,
    const uint x_off,
    const uint numel,
    const uint axis_len,
    const uint inner,
    const uint interior_end,
    const float factor
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)numel) return;
    ulong k = (gid / (ulong)inner) % (ulong)axis_len;
    float s = (k >= 1ul && k < (ulong)interior_end) ? factor : 1.0f;
    ulong src = 2ul * ((ulong)x_off + gid);
    ulong dst = 2ul * gid;
    out[dst] = x[src] * s;
    out[dst + 1ul] = x[src + 1ul] * s;
}
"#;

/// Deterministic zero-atomic overlap-add from `[B, n_frames, n_fft]` to `[B, out_len]` (`F32` or `Complex64`).
const OVERLAP_ADD_SRC: &str = r#"
__kernel void overlap_add_f32_c64(
    const __global float* frames,
    __global float* out,
    const uint f_off,
    const uint batch,
    const uint n_frames,
    const uint n_fft,
    const uint hop,
    const uint out_len,
    const uint comps
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)batch * (ulong)out_len;
    if (gid >= total) return;
    ulong b = gid / (ulong)out_len;
    ulong pos = gid % (ulong)out_len;
    ulong t_min = (pos + 1ul > (ulong)n_fft)
        ? ((pos - (ulong)n_fft + (ulong)hop) / (ulong)hop)
        : 0ul;
    ulong t_max = pos / (ulong)hop;
    if (t_max >= (ulong)n_frames) {
        t_max = (ulong)n_frames - 1ul;
    }
    float acc_r = 0.0f;
    float acc_i = 0.0f;
    if (t_min <= t_max) {
        for (ulong t = t_min; t <= t_max; ++t) {
            ulong k = pos - t * (ulong)hop;
            ulong elem = (ulong)f_off + (b * (ulong)n_frames + t) * (ulong)n_fft + k;
            if (comps == 2u) {
                acc_r += frames[2ul * elem];
                acc_i += frames[2ul * elem + 1ul];
            } else {
                acc_r += frames[elem];
            }
        }
    }
    if (comps == 2u) {
        out[2ul * gid] = acc_r;
        out[2ul * gid + 1ul] = acc_i;
    } else {
        out[gid] = acc_r;
    }
}
"#;

/// Gathers slices along `dim` into contiguous `(total_slices, buf_len)` `Complex64` buffer,
/// supporting complex/real/Hermitian-expanded inputs and optional Bluestein pre-chirp modulation.
/// `mode`: `0=complex`, `1=real`, `2=hermitian_complex`, `3=hermitian_real`.
const FFT_GATHER_SLICES_SRC: &str = r#"
__kernel void fft_gather_slices_c64(
    const __global float* src,
    __global float* dst,
    const uint src_off,
    const uint total_slices,
    const uint in_len,
    const uint inner,
    const uint fft_n,
    const uint buf_len,
    const uint mode,
    const uint apply_chirp,
    const float chirp_sign
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)total_slices * (ulong)buf_len;
    if (gid >= total) return;
    ulong slice = gid / (ulong)buf_len;
    ulong k = gid % (ulong)buf_len;
    ulong dst_idx = 2ul * gid;
    if (k >= (ulong)fft_n) {
        dst[dst_idx] = 0.0f;
        dst[dst_idx + 1ul] = 0.0f;
        return;
    }
    ulong o = slice / (ulong)inner;
    ulong inn = slice % (ulong)inner;
    ulong slice_base = (ulong)src_off + o * (ulong)in_len * (ulong)inner + inn;
    float re = 0.0f;
    float im = 0.0f;
    if (mode == 0u) {
        if (k < (ulong)in_len) {
            ulong s = 2ul * (slice_base + k * (ulong)inner);
            re = src[s];
            im = src[s + 1ul];
        }
    } else if (mode == 1u) {
        if (k < (ulong)in_len) {
            re = src[slice_base + k * (ulong)inner];
        }
    } else {
        ulong half_plus = (ulong)(fft_n / 2u) + 1ul;
        if (k == 0ul) {
            if (in_len > 0u) {
                re = (mode == 2u) ? src[2ul * slice_base] : src[slice_base];
            }
        } else if ((fft_n & 1u) == 0u && k == (ulong)(fft_n / 2u)) {
            if (k < (ulong)in_len) {
                ulong elem = slice_base + k * (ulong)inner;
                re = (mode == 2u) ? src[2ul * elem] : src[elem];
            }
        } else if (k < half_plus) {
            if (k < (ulong)in_len) {
                ulong elem = slice_base + k * (ulong)inner;
                if (mode == 2u) {
                    re = src[2ul * elem];
                    im = src[2ul * elem + 1ul];
                } else {
                    re = src[elem];
                }
            }
        } else {
            ulong mirror = (ulong)fft_n - k;
            if (mirror < (ulong)in_len) {
                ulong elem = slice_base + mirror * (ulong)inner;
                if (mode == 2u) {
                    re = src[2ul * elem];
                    im = -src[2ul * elem + 1ul];
                } else {
                    re = src[elem];
                }
            }
        }
    }
    if (apply_chirp != 0u) {
        ulong two_n = 2ul * (ulong)fft_n;
        ulong rem = (k * k) % two_n;
        float angle = chirp_sign * ((float)rem / (float)fft_n);
        float wc = cospi(angle);
        float ws = sinpi(angle);
        float nr = re * wc - im * ws;
        float ni = re * ws + im * wc;
        re = nr;
        im = ni;
    }
    dst[dst_idx] = re;
    dst[dst_idx + 1ul] = im;
}
"#;

/// Single Stockham auto-sort radix-2 butterfly stage on `(total_slices, m)` `Complex64`.
const FFT_STOCKHAM_STAGE_SRC: &str = r#"
__kernel void fft_stockham_stage_c64(
    const __global float* in_buf,
    __global float* out_buf,
    const uint total_slices,
    const uint m,
    const uint q,
    const float sign
) {
    ulong half_m = (ulong)(m >> 1u);
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_slices * half_m) return;
    ulong slice = gid / half_m;
    ulong tid = gid % half_m;
    ulong k = tid % (ulong)q;
    ulong j = tid / (ulong)q;
    ulong base = slice * (ulong)m;
    ulong idx_a = base + j * (ulong)q + k;
    ulong idx_b = idx_a + half_m;
    float ar = in_buf[2ul * idx_a];
    float ai = in_buf[2ul * idx_a + 1ul];
    float br = in_buf[2ul * idx_b];
    float bi = in_buf[2ul * idx_b + 1ul];
    float angle = sign * ((float)k / (float)q);
    float wc = cospi(angle);
    float ws = sinpi(angle);
    float tr = br * wc - bi * ws;
    float ti = br * ws + bi * wc;
    ulong out_a = base + j * (2ul * (ulong)q) + k;
    ulong out_b = out_a + (ulong)q;
    out_buf[2ul * out_a] = ar + tr;
    out_buf[2ul * out_a + 1ul] = ai + ti;
    out_buf[2ul * out_b] = ar - tr;
    out_buf[2ul * out_b + 1ul] = ai - ti;
}
"#;

/// Populates the Bluestein chirp convolution sequence `b[0..m]` on device.
const FFT_BLUESTEIN_BUILD_B_SRC: &str = r#"
__kernel void fft_bluestein_build_b_c64(
    __global float* b_buf,
    const uint fft_n,
    const uint m,
    const float chirp_sign
) {
    ulong k = (ulong)get_global_id(0);
    if (k >= (ulong)m) return;
    ulong dst = 2ul * k;
    if (k == 0ul) {
        b_buf[dst] = 1.0f;
        b_buf[dst + 1ul] = 0.0f;
        return;
    }
    ulong j = 0ul;
    if (k < (ulong)fft_n) {
        j = k;
    } else if (k > (ulong)m - (ulong)fft_n) {
        j = (ulong)m - k;
    } else {
        b_buf[dst] = 0.0f;
        b_buf[dst + 1ul] = 0.0f;
        return;
    }
    ulong two_n = 2ul * (ulong)fft_n;
    ulong rem = (j * j) % two_n;
    float angle = -chirp_sign * ((float)rem / (float)fft_n);
    b_buf[dst] = cospi(angle);
    b_buf[dst + 1ul] = sinpi(angle);
}
"#;

/// Multiplies every transformed slice `a_fft[slice, k]` by `b_fft[k]` in-place/out-of-place.
const FFT_BLUESTEIN_MUL_B_SRC: &str = r#"
__kernel void fft_bluestein_mul_b_c64(
    const __global float* a_fft,
    const __global float* b_fft,
    __global float* out_buf,
    const uint total_slices,
    const uint m
) {
    ulong gid = (ulong)get_global_id(0);
    if (gid >= (ulong)total_slices * (ulong)m) return;
    ulong k = gid % (ulong)m;
    ulong ia = 2ul * gid;
    ulong ib = 2ul * k;
    float ar = a_fft[ia];
    float ai = a_fft[ia + 1ul];
    float br = b_fft[ib];
    float bi = b_fft[ib + 1ul];
    out_buf[ia] = ar * br - ai * bi;
    out_buf[ia + 1ul] = ar * bi + ai * br;
}
"#;

/// Scatters `(total_slices, buf_len)` back into `(outer, out_axis_len, inner)` with optional
/// Bluestein post-chirp modulation, norm scaling, and real/complex output selection.
const FFT_SCATTER_SLICES_SRC: &str = r#"
__kernel void fft_scatter_slices_c64(
    const __global float* src,
    __global float* dst,
    const uint total_slices,
    const uint inner,
    const uint fft_n,
    const uint buf_len,
    const uint out_axis_len,
    const uint apply_chirp,
    const float chirp_sign,
    const float scale,
    const uint out_is_real
) {
    ulong gid = (ulong)get_global_id(0);
    ulong total = (ulong)total_slices * (ulong)out_axis_len;
    if (gid >= total) return;
    ulong slice = gid / (ulong)out_axis_len;
    ulong k = gid % (ulong)out_axis_len;
    ulong s_idx = 2ul * (slice * (ulong)buf_len + k);
    float re = src[s_idx];
    float im = src[s_idx + 1ul];
    if (apply_chirp != 0u) {
        ulong two_n = 2ul * (ulong)fft_n;
        ulong rem = (k * k) % two_n;
        float angle = chirp_sign * ((float)rem / (float)fft_n);
        float wc = cospi(angle);
        float ws = sinpi(angle);
        float nr = re * wc - im * ws;
        float ni = re * ws + im * wc;
        re = nr;
        im = ni;
    }
    re *= scale;
    im *= scale;
    ulong o = slice / (ulong)inner;
    ulong inn = slice % (ulong)inner;
    ulong dst_elem = (o * (ulong)out_axis_len + k) * (ulong)inner + inn;
    if (out_is_real != 0u) {
        dst[dst_elem] = re;
    } else {
        dst[2ul * dst_elem] = re;
        dst[2ul * dst_elem + 1ul] = im;
    }
}
"#;

#[inline]
const fn complex_unary_code(op: ComplexUnaryOp) -> u32 {
    match op {
        ComplexUnaryOp::Real => 0,
        ComplexUnaryOp::Imag => 1,
        ComplexUnaryOp::Conj => 2,
        ComplexUnaryOp::Abs => 3,
        ComplexUnaryOp::Angle => 4,
        ComplexUnaryOp::Neg => 5,
    }
}

#[inline]
const fn complex_binary_code(op: ComplexBinaryOp) -> u32 {
    match op {
        ComplexBinaryOp::Add => 0,
        ComplexBinaryOp::Sub => 1,
        ComplexBinaryOp::Mul => 2,
        ComplexBinaryOp::Div => 3,
    }
}

impl IgpuContext {
    /// Packs `F32` `(a, b)` into `Complex64` (`is_polar == false` -> `(a, b)`, `true` -> `(a cos b, a sin b)`).
    pub(crate) fn run_complex_pack_or_polar_c64(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        is_polar: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != DType::F32 || b.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "iGPU complex/polar requires F32 inputs, got {} and {}",
                a.dtype, b.dtype
            )));
        }
        let numel = a.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = numel
            .checked_mul(DType::Complex64.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("Complex64 output byte overflow".into()))?;
        let (a_mem, a_off, _a_tmp) = self.ensure_contiguous_igpu(a)?;
        let (b_mem, b_off, _b_tmp) = self.ensure_contiguous_igpu(b)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "complex_pack numel")?;
        let polar_u32 = u32::from(is_polar);

        let (cu, hit) = self.launch_cached_kernel(
            "complex_pack_polar_c64",
            COMPLEX_PACK_POLAR_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, a_off)?;
                ctx.set_arg_u32(k, 4, b_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, polar_u32)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Executes unary `Complex64` operations (`Real`, `Imag`, `Conj`, `Abs`, `Angle`, `Neg`) natively on iGPU.
    pub(crate) fn run_complex_unary_c64(
        &self,
        op: ComplexUnaryOp,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if x.dtype != DType::Complex64 {
            return Err(FireError::DTypeMismatch(format!(
                "iGPU complex unary requires Complex64, got {}",
                x.dtype
            )));
        }
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_dtype = match op {
            ComplexUnaryOp::Real
            | ComplexUnaryOp::Imag
            | ComplexUnaryOp::Abs
            | ComplexUnaryOp::Angle => DType::F32,
            ComplexUnaryOp::Conj | ComplexUnaryOp::Neg => DType::Complex64,
        };
        let out_bytes = numel.checked_mul(out_dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument("Complex unary output byte overflow".into())
        })?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "complex_unary numel")?;
        let op_code = complex_unary_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "complex_unary_c64",
            COMPLEX_UNARY_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, op_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Executes analytical `complex_abs` (`is_angle == false`) or `angle` (`is_angle == true`)
    /// backward natively on iGPU for `F32` `grad_out` and `Complex64` `x`.
    pub(crate) fn run_complex_abs_or_angle_bwd_c64(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        is_angle: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if grad_out.dtype != DType::F32 || x.dtype != DType::Complex64 {
            return Err(FireError::DTypeMismatch(format!(
                "iGPU complex abs/angle backward requires F32 grad_out and Complex64 x, got {} and {}",
                grad_out.dtype, x.dtype
            )));
        }
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = numel
            .checked_mul(DType::Complex64.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("Complex backward byte overflow".into()))?;
        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "complex_bwd numel")?;
        let mode = u32::from(is_angle);

        let (cu, hit) = self.launch_cached_kernel(
            "complex_abs_angle_bwd_c64",
            COMPLEX_ABS_ANGLE_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, g_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, mode)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Executes broadcast binary `Complex64` ops (`Add`, `Sub`, `Mul`, `Div`) natively on iGPU.
    pub(crate) fn run_complex_binary_c64(
        &self,
        op: ComplexBinaryOp,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != DType::Complex64 || b.dtype != DType::Complex64 {
            return Err(FireError::DTypeMismatch(format!(
                "iGPU complex binary requires Complex64 inputs, got {} and {}",
                a.dtype, b.dtype
            )));
        }
        let elem_size = DType::Complex64.byte_size();
        let a_strides = a.strides.expand(a.shape, out_shape)?;
        let b_strides = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, out_shape, &b_strides, elem_size, b_buf.len())?;

        let out_bytes = numel
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::InvalidArgument("Complex binary byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "complex_binary numel")?;
        let code = complex_binary_code(op);

        let dense_same_shape =
            a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

        if dense_same_shape {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "complex_binary a_off")?;
            let b_off = to_u32(b.offset, "complex_binary b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "complex_binary_dense_c64",
                COMPLEX_BINARY_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "complex_binary a_off")?;
            let b_off = to_u32(b.offset, "complex_binary b_off")?;
            let dims8 = pack_u32_8(out_shape.dims(), "complex_binary dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "complex_binary a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "complex_binary b_strides")?;
            let rank = to_u32(out_shape.rank(), "complex_binary rank")?;
            let (cu, hit) = self.launch_cached_kernel(
                "complex_binary_bcast_c64",
                COMPLEX_BINARY_BCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_u32(k, 7, code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (8 + i) as u32, dims8[i])?;
                        ctx.set_arg_u32(k, (16 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (24 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 8: materialize both broadcast views natively on device then execute dense kernel.
        let (a_mat, _, _) =
            self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_strides)?;
        let (b_mat, _, _) =
            self.strided_copy_any(b_buf, elem_size, b.offset, out_shape, &b_strides)?;
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu, hit) = self.launch_cached_kernel(
            "complex_binary_dense_c64",
            COMPLEX_BINARY_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Scales interior one-sided FFT bins `1 .. (fft_n - 1)/2 + 1` along `dim` natively on iGPU.
    pub(crate) fn run_scale_rfft_bins_c64(
        &self,
        x: TensorView<'_>,
        dim: usize,
        fft_n: usize,
        factor: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if x.dtype != DType::Complex64 {
            return Err(FireError::DTypeMismatch(format!(
                "iGPU scale_rfft_bins requires Complex64, got {}",
                x.dtype
            )));
        }
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "iGPU scale_rfft_bins: dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let axis_len = dims[dim];
        let inner = checked_dim_product(&dims[dim + 1..], "scale_rfft_bins")?;
        let interior_end = if fft_n > 1 { (fft_n - 1) / 2 + 1 } else { 1 };
        let out_bytes = numel
            .checked_mul(DType::Complex64.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("scale_rfft_bins byte overflow".into()))?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(numel, "scale_rfft_bins numel")?;
        let axis_u32 = to_u32(axis_len, "scale_rfft_bins axis_len")?;
        let inner_u32 = to_u32(inner, "scale_rfft_bins inner")?;
        let end_u32 = to_u32(interior_end, "scale_rfft_bins interior_end")?;

        let (cu, hit) = self.launch_cached_kernel(
            "scale_rfft_bins_c64",
            SCALE_RFFT_BINS_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, axis_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, end_u32)?;
                ctx.set_arg_f32(k, 7, factor)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Executes deterministic zero-atomic overlap-add `[B, n_frames, n_fft] -> [B, out_len]`
    /// natively on iGPU for `F32` and `Complex64`.
    pub(crate) fn run_overlap_add_igpu(
        &self,
        frames: TensorView<'_>,
        hop: usize,
        out_len: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let comps: u32 = match frames.dtype {
            DType::F32 => 1,
            DType::Complex64 => 2,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "iGPU overlap_add requires F32 or Complex64, got {other}"
                )));
            }
        };
        let dims = frames.shape.dims();
        if dims.len() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "overlap_add expects 3D [B, n_frames, n_fft], got {}",
                frames.shape
            )));
        }
        if hop == 0 {
            return Err(FireError::InvalidArgument(
                "overlap_add: hop_length must be > 0".into(),
            ));
        }
        let (batch, n_frames, n_fft) = (dims[0], dims[1], dims[2]);
        let total = batch.checked_mul(out_len).ok_or_else(|| {
            FireError::InvalidArgument("overlap_add output numel overflow".into())
        })?;
        let out_bytes = total
            .checked_mul(frames.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("overlap_add output byte overflow".into()))?;
        if total == 0 || n_frames == 0 || n_fft == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        let (f_mem, f_off, _f_tmp) = self.ensure_contiguous_igpu(frames)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let b_u32 = to_u32(batch, "overlap_add batch")?;
        let nf_u32 = to_u32(n_frames, "overlap_add n_frames")?;
        let nfft_u32 = to_u32(n_fft, "overlap_add n_fft")?;
        let hop_u32 = to_u32(hop, "overlap_add hop")?;
        let ol_u32 = to_u32(out_len, "overlap_add out_len")?;
        let _ = to_u32(total, "overlap_add total")?;

        let (cu, hit) = self.launch_cached_kernel(
            "overlap_add_f32_c64",
            OVERLAP_ADD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, f_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, f_off)?;
                ctx.set_arg_u32(k, 3, b_u32)?;
                ctx.set_arg_u32(k, 4, nf_u32)?;
                ctx.set_arg_u32(k, 5, nfft_u32)?;
                ctx.set_arg_u32(k, 6, hop_u32)?;
                ctx.set_arg_u32(k, 7, ol_u32)?;
                ctx.set_arg_u32(k, 8, comps)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs Stockham auto-sort radix-2 FFT of power-of-2 length `m` on `total_slices` contiguous
    /// `Complex64` rows in `buf_a`, ping-ponging with `buf_b`. Returns `(result_in_b, cu, hit)`.
    fn run_stockham_radix2_c64(
        &self,
        buf_a: &IgpuBuffer,
        buf_b: &IgpuBuffer,
        total_slices: usize,
        m: usize,
        inverse: bool,
    ) -> FireResult<(bool, u64, bool)> {
        let mem_a = require_raw_mem(buf_a)?;
        let mem_b = require_raw_mem(buf_b)?;
        let half_m = m >> 1;
        let global = total_slices.checked_mul(half_m).ok_or_else(|| {
            FireError::InvalidArgument("Stockham FFT global size overflow".into())
        })?;
        let slices_u32 = to_u32(total_slices, "fft total_slices")?;
        let m_u32 = to_u32(m, "fft m")?;
        let sign: f32 = if inverse { 1.0 } else { -1.0 };

        let mut in_is_b = false;
        let mut q = 1usize;
        let mut last_cu = 0u64;
        let mut all_hit = true;
        while q < m {
            let q_u32 = to_u32(q, "fft q")?;
            let (in_mem, out_mem) = if in_is_b {
                (mem_b, mem_a)
            } else {
                (mem_a, mem_b)
            };
            let (cu, hit) = self.launch_cached_kernel(
                "fft_stockham_stage_c64",
                FFT_STOCKHAM_STAGE_SRC,
                &[global],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, in_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, slices_u32)?;
                    ctx.set_arg_u32(k, 3, m_u32)?;
                    ctx.set_arg_u32(k, 4, q_u32)?;
                    ctx.set_arg_f32(k, 5, sign)
                },
            )?;
            last_cu = last_cu.saturating_add(cu);
            all_hit &= hit;
            in_is_b = !in_is_b;
            q <<= 1;
        }
        Ok((in_is_b, last_cu, all_hit))
    }

    /// Core arbitrary-length 1D FFT/IFFT/RFFT/IRFFT engine on OpenCL iGPU (`Complex64` / `F32`)
    /// using Stockham radix-2 for power-of-2 sizes and Bluestein chirp-z `O(N log N)` for all
    /// non-power-of-2 / prime sizes, with zero CPU fallback.
    ///
    /// `gather_mode`: `0=complex`, `1=real`, `2=hermitian_complex`, `3=hermitian_real`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_fft_1d_engine_c64(
        &self,
        x: TensorView<'_>,
        dim: usize,
        fft_n: usize,
        out_axis_len: usize,
        inverse: bool,
        norm: FftNorm,
        gather_mode: u32,
        out_is_real: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if fft_n == 0 {
            return Err(FireError::InvalidArgument(
                "Invalid number of FFT data points (0) specified".into(),
            ));
        }
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "iGPU fft_1d: dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let outer = checked_dim_product(&dims[..dim], "fft_1d")?;
        let in_len = dims[dim];
        let inner = checked_dim_product(&dims[dim + 1..], "fft_1d")?;
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument("FFT slice count overflow".into()))?;
        let out_numel = total_slices
            .checked_mul(out_axis_len)
            .ok_or_else(|| FireError::InvalidArgument("FFT output numel overflow".into()))?;
        let out_elem_bytes = if out_is_real {
            DType::F32.byte_size()
        } else {
            DType::Complex64.byte_size()
        };
        let out_bytes = out_numel
            .checked_mul(out_elem_bytes)
            .ok_or_else(|| FireError::InvalidArgument("FFT output byte overflow".into()))?;

        if total_slices == 0 || out_axis_len == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        // If `in_len == 0` (possible when `n` was explicitly specified for zero-padding),
        // avoid passing a zero-byte `cl_mem` by providing a dummy 8-byte zeroed device buffer.
        let (src_mem, src_off, _src_tmp, _dummy_buf) = if x.shape.numel() == 0 {
            let dummy = self.pool.alloc_zeroed(8)?;
            let m = require_raw_mem(&dummy)?;
            (m, 0u32, None, Some(dummy))
        } else {
            let (m, off, tmp) = self.ensure_contiguous_igpu(x)?;
            (m, off, tmp, None)
        };

        let is_pow2 = fft_n.is_power_of_two();
        let use_bluestein = fft_n > 1 && !is_pow2;
        let buf_len = if use_bluestein {
            fft_n
                .checked_mul(2)
                .and_then(|v| v.checked_sub(1))
                .and_then(usize::checked_next_power_of_two)
                .ok_or_else(|| {
                    FireError::InvalidArgument("FFT length overflows Bluestein padded size".into())
                })?
        } else {
            fft_n
        };

        let scratch_elems = total_slices
            .checked_mul(buf_len)
            .ok_or_else(|| FireError::InvalidArgument("FFT scratch element overflow".into()))?;
        let scratch_bytes = scratch_elems
            .checked_mul(DType::Complex64.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("FFT scratch byte overflow".into()))?;

        let buf_a = self.pool.alloc_uninit(scratch_bytes)?;
        let mem_a = require_raw_mem(&buf_a)?;

        let total_slices_u32 = to_u32(total_slices, "fft total_slices")?;
        let in_len_u32 = to_u32(in_len, "fft in_len")?;
        let inner_u32 = to_u32(inner, "fft inner")?;
        let fft_n_u32 = to_u32(fft_n, "fft n")?;
        let buf_len_u32 = to_u32(buf_len, "fft buf_len")?;
        let out_axis_u32 = to_u32(out_axis_len, "fft out_axis_len")?;
        let chirp_sign: f32 = if inverse { 1.0 } else { -1.0 };
        let apply_chirp_u32 = u32::from(use_bluestein);

        // Step 1: Gather (+ pad/truncate/Hermitian expand + optional Bluestein pre-chirp).
        let (mut total_cu, mut all_hit) = self.launch_cached_kernel(
            "fft_gather_slices_c64",
            FFT_GATHER_SLICES_SRC,
            &[scratch_elems],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, mem_a)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, total_slices_u32)?;
                ctx.set_arg_u32(k, 4, in_len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, fft_n_u32)?;
                ctx.set_arg_u32(k, 7, buf_len_u32)?;
                ctx.set_arg_u32(k, 8, gather_mode)?;
                ctx.set_arg_u32(k, 9, apply_chirp_u32)?;
                ctx.set_arg_f32(k, 10, chirp_sign)
            },
        )?;

        // Step 2: Execute radix-2 Stockham or Bluestein chirp-z convolution on device.
        let buf_b_opt: Option<IgpuBuffer>;
        let result_in_b: bool;
        let final_scale: f32;

        if fft_n == 1 {
            buf_b_opt = None;
            result_in_b = false;
            final_scale = norm.scale(1, inverse) as f32;
        } else if is_pow2 {
            let buf_b = self.pool.alloc_uninit(scratch_bytes)?;
            let (res_b, cu, hit) =
                self.run_stockham_radix2_c64(&buf_a, &buf_b, total_slices, buf_len, inverse)?;
            total_cu = total_cu.saturating_add(cu);
            all_hit &= hit;
            buf_b_opt = Some(buf_b);
            result_in_b = res_b;
            final_scale = norm.scale(fft_n, inverse) as f32;
        } else {
            // Bluestein chirp-z:
            //   1. Build chirp sequence b[0..buf_len] and run radix-2 FFT(b) on device.
            //   2. Run radix-2 FFT(a) on all slices.
            //   3. Pointwise multiply A * B.
            //   4. Run radix-2 IFFT(A * B).
            let b_bytes = buf_len
                .checked_mul(DType::Complex64.byte_size())
                .ok_or_else(|| FireError::InvalidArgument("Bluestein b buffer overflow".into()))?;
            let b_a = self.pool.alloc_uninit(b_bytes)?;
            let b_b = self.pool.alloc_uninit(b_bytes)?;
            let b_a_mem = require_raw_mem(&b_a)?;

            let (cu1, hit1) = self.launch_cached_kernel(
                "fft_bluestein_build_b_c64",
                FFT_BLUESTEIN_BUILD_B_SRC,
                &[buf_len],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, b_a_mem)?;
                    ctx.set_arg_u32(k, 1, fft_n_u32)?;
                    ctx.set_arg_u32(k, 2, buf_len_u32)?;
                    ctx.set_arg_f32(k, 3, chirp_sign)
                },
            )?;
            total_cu = total_cu.saturating_add(cu1);
            all_hit &= hit1;

            let (b_in_b, cu2, hit2) =
                self.run_stockham_radix2_c64(&b_a, &b_b, 1, buf_len, false)?;
            total_cu = total_cu.saturating_add(cu2);
            all_hit &= hit2;
            let b_fft_mem = require_raw_mem(if b_in_b { &b_b } else { &b_a })?;

            let buf_b = self.pool.alloc_uninit(scratch_bytes)?;
            let (a_in_b, cu3, hit3) =
                self.run_stockham_radix2_c64(&buf_a, &buf_b, total_slices, buf_len, false)?;
            total_cu = total_cu.saturating_add(cu3);
            all_hit &= hit3;

            let (a_fft_mem, prod_mem) = if a_in_b {
                (require_raw_mem(&buf_b)?, mem_a)
            } else {
                (mem_a, require_raw_mem(&buf_b)?)
            };
            let (cu4, hit4) = self.launch_cached_kernel(
                "fft_bluestein_mul_b_c64",
                FFT_BLUESTEIN_MUL_B_SRC,
                &[scratch_elems],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_fft_mem)?;
                    ctx.set_arg_mem(k, 1, b_fft_mem)?;
                    ctx.set_arg_mem(k, 2, prod_mem)?;
                    ctx.set_arg_u32(k, 3, total_slices_u32)?;
                    ctx.set_arg_u32(k, 4, buf_len_u32)
                },
            )?;
            total_cu = total_cu.saturating_add(cu4);
            all_hit &= hit4;
            drop(b_a);
            drop(b_b);

            // Inverse radix-2 FFT starting from the buffer holding the pointwise product.
            let (res_b, cu5, hit5) = if a_in_b {
                // Product is in `buf_a`.
                self.run_stockham_radix2_c64(&buf_a, &buf_b, total_slices, buf_len, true)?
            } else {
                // Product is in `buf_b`: pass `(buf_b, buf_a)` so output flag flips cleanly.
                let (in_second, cu, hit) =
                    self.run_stockham_radix2_c64(&buf_b, &buf_a, total_slices, buf_len, true)?;
                (!in_second, cu, hit)
            };
            total_cu = total_cu.saturating_add(cu5);
            all_hit &= hit5;
            buf_b_opt = Some(buf_b);
            result_in_b = res_b;
            final_scale = (norm.scale(fft_n, inverse) / (buf_len as f64)) as f32;
        }

        // Step 3: Post-chirp (if Bluestein), scale, and scatter to output layout.
        let res_mem = if result_in_b {
            match buf_b_opt.as_ref() {
                Some(b) => require_raw_mem(b)?,
                None => {
                    return Err(FireError::BackendError(
                        "Missing FFT scratch buffer B".into(),
                    ));
                }
            }
        } else {
            mem_a
        };
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let out_is_real_u32 = u32::from(out_is_real);

        let (cu_sc, hit_sc) = self.launch_cached_kernel(
            "fft_scatter_slices_c64",
            FFT_SCATTER_SLICES_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, res_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, total_slices_u32)?;
                ctx.set_arg_u32(k, 3, inner_u32)?;
                ctx.set_arg_u32(k, 4, fft_n_u32)?;
                ctx.set_arg_u32(k, 5, buf_len_u32)?;
                ctx.set_arg_u32(k, 6, out_axis_u32)?;
                ctx.set_arg_u32(k, 7, apply_chirp_u32)?;
                ctx.set_arg_f32(k, 8, chirp_sign)?;
                ctx.set_arg_f32(k, 9, final_scale)?;
                ctx.set_arg_u32(k, 10, out_is_real_u32)
            },
        )?;
        total_cu = total_cu.saturating_add(cu_sc);
        all_hit &= hit_sc;
        drop(buf_b_opt);
        drop(buf_a);
        Ok((out, total_cu, all_hit))
    }
}
