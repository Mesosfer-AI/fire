//! Complex arithmetic, deterministic overlap-add, and arbitrary-length Cooley-Tukey / Bluestein
//! FFT kernels on CPU with unified CPU / OpenCL iGPU / Meta backend dispatchers.

use std::f64::consts::PI;
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::{materialize_contiguous, read_f64_at, require_cpu_buf, write_f64_at};
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::{
    cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

/// FFT normalization mode matching PyTorch `torch.fft.*(..., norm=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FftNorm {
    /// Forward unnormalized (`1`), inverse scaled by `1 / N` (PyTorch default).
    #[default]
    Backward,
    /// Both forward and inverse scaled by `1 / sqrt(N)` (orthonormal / unitary).
    Ortho,
    /// Forward scaled by `1 / N`, inverse unnormalized (`1`).
    Forward,
}

impl FftNorm {
    /// Dual normalization mode used by reverse-mode Wirtinger autograd
    /// (`Backward <-> Forward`, `Ortho -> Ortho`).
    #[inline]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Backward => Self::Forward,
            Self::Forward => Self::Backward,
            Self::Ortho => Self::Ortho,
        }
    }

    /// Multiplicative scale factor for a 1D transform of length `n`.
    #[inline]
    pub fn scale(self, n: usize, inverse: bool) -> f64 {
        let nf = n as f64;
        match (self, inverse) {
            (Self::Backward, false) | (Self::Forward, true) => 1.0,
            (Self::Backward, true) | (Self::Forward, false) => 1.0 / nf,
            (Self::Ortho, _) => 1.0 / nf.sqrt(),
        }
    }

    /// Parses PyTorch norm strings (`"backward"`, `"ortho"`, `"forward"`).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "backward" => Ok(Self::Backward),
            "ortho" => Ok(Self::Ortho),
            "forward" => Ok(Self::Forward),
            _ => Err(FireError::InvalidArgument(format!(
                "Invalid FFT norm '{name}'; expected 'backward', 'ortho', or 'forward'"
            ))),
        }
    }
}

/// Unary operations on complex tensors dispatched natively across CPU and OpenCL iGPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexUnaryOp {
    Real,
    Imag,
    Conj,
    Abs,
    Angle,
    Neg,
}

/// Binary arithmetic operations on complex tensors dispatched natively across CPU and OpenCL iGPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ComplexBinaryOp {
    Add,
    Sub,
    Mul,
    Div,
}

#[inline]
fn checked_bytes(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel.checked_mul(dtype.byte_size()).ok_or_else(|| {
        FireError::InvalidArgument(format!("{op}: byte size overflow for {numel} x {dtype}"))
    })
}

#[inline]
pub(crate) fn checked_dim_product(dims: &[usize], op: &str) -> FireResult<usize> {
    dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op}: dimension product overflow for {dims:?}"))
        })
    })
}

/// Reads a complex or real scalar at element index `elem_idx` as `(re, im)` in `f64`.
#[inline]
fn read_complex_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<(f64, f64)> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex element index {elem_idx} overflows offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex element index {elem_idx} overflows end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Complex element index {elem_idx} ({start}..{end}) exceeds buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
            ]);
            let im = f32::from_le_bytes([
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
            Ok((f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                bytes[start],
                bytes[start + 1],
                bytes[start + 2],
                bytes[start + 3],
                bytes[start + 4],
                bytes[start + 5],
                bytes[start + 6],
                bytes[start + 7],
            ]);
            let im = f64::from_le_bytes([
                bytes[start + 8],
                bytes[start + 9],
                bytes[start + 10],
                bytes[start + 11],
                bytes[start + 12],
                bytes[start + 13],
                bytes[start + 14],
                bytes[start + 15],
            ]);
            Ok((re, im))
        }
        DType::F32 | DType::F64 => Ok((read_f64_at(bytes, dtype, elem_idx)?, 0.0)),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected complex or F32/F64 dtype, got {other}"
        ))),
    }
}

/// Writes `(re, im)` at element index `elem_idx` in `Complex64` or `Complex128`.
#[inline]
fn write_complex_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    re: f64,
    im: f64,
) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex output index {elem_idx} overflows offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex output index {elem_idx} overflows end"))
    })?;
    if end > bytes.len() {
        return Err(FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} ({start}..{end}) exceeds buffer of {} bytes",
            bytes.len()
        )));
    }
    match dtype {
        DType::Complex64 => {
            bytes[start..start + 4].copy_from_slice(&(re as f32).to_le_bytes());
            bytes[start + 4..end].copy_from_slice(&(im as f32).to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            bytes[start..start + 8].copy_from_slice(&re.to_le_bytes());
            bytes[start + 8..end].copy_from_slice(&im.to_le_bytes());
            Ok(())
        }
        other => Err(FireError::DTypeMismatch(format!(
            "Expected complex output dtype, got {other}"
        ))),
    }
}

/// Overflow-safe complex division (Smith's algorithm).
#[inline]
fn cdiv_f64(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    if br.abs() >= bi.abs() {
        let r = bi / br;
        let d = br + bi * r;
        ((ar + ai * r) / d, (ai - ar * r) / d)
    } else {
        let r = br / bi;
        let d = bi + br * r;
        ((ar * r + ai) / d, (ai * r - ar) / d)
    }
}

#[inline]
fn cmul_f64(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}

// ============================================================================
// CPU Complex Arithmetic, Bin Scaling & Overlap-Add Kernels
// ============================================================================

/// Packs matching-shape real `(a, b)` (`F32 -> Complex64`, `F64 -> Complex128`), optionally polar.
pub fn run_complex_pack_or_polar_cpu(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    is_polar: bool,
) -> FireResult<PooledCpuBuffer> {
    let out_dtype = match a.dtype {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "complex/polar requires F32 or F64 inputs, got {other}"
            )));
        }
    };
    let numel = a.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, out_dtype, "complex_pack_or_polar")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let a_buf = require_cpu_buf(&a)?;
    let b_buf = require_cpu_buf(&b)?;
    let a_bytes = a_buf.as_slice();
    let b_bytes = b_buf.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();

    let a_dense = a.is_contiguous();
    let b_dense = b.is_contiguous();
    for flat in 0..numel {
        let ia = if a_dense {
            a.offset + flat
        } else {
            a.strides.offset_for_flat(a.shape, a.offset, flat)
        };
        let ib = if b_dense {
            b.offset + flat
        } else {
            b.strides.offset_for_flat(b.shape, b.offset, flat)
        };
        let av = read_f64_at(a_bytes, a.dtype, ia)?;
        let bv = read_f64_at(b_bytes, b.dtype, ib)?;
        let (re, im) = if is_polar {
            let (s, c) = bv.sin_cos();
            (av * c, av * s)
        } else {
            (av, bv)
        };
        write_complex_at(dst, out_dtype, flat, re, im)?;
    }
    Ok(out)
}

/// Runs a unary complex operation (`Real`, `Imag`, `Conj`, `Abs`, `Angle`, `Neg`) on CPU.
pub fn run_complex_unary_cpu(
    pool: &Arc<CpuSlabPool>,
    op: ComplexUnaryOp,
    x: TensorView<'_>,
) -> FireResult<PooledCpuBuffer> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "complex unary op requires Complex64 or Complex128, got {}",
            x.dtype
        )));
    }
    let out_dtype = match op {
        ComplexUnaryOp::Real
        | ComplexUnaryOp::Imag
        | ComplexUnaryOp::Abs
        | ComplexUnaryOp::Angle => x.dtype.real_dtype(),
        ComplexUnaryOp::Conj | ComplexUnaryOp::Neg => x.dtype,
    };
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, out_dtype, "complex_unary")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let src = require_cpu_buf(&x)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let dense = x.is_contiguous();

    for flat in 0..numel {
        let ix = if dense {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let (re, im) = read_complex_at(src, x.dtype, ix)?;
        match op {
            ComplexUnaryOp::Real => write_f64_at(dst, out_dtype, flat, re)?,
            ComplexUnaryOp::Imag => write_f64_at(dst, out_dtype, flat, im)?,
            ComplexUnaryOp::Abs => write_f64_at(dst, out_dtype, flat, re.hypot(im))?,
            ComplexUnaryOp::Angle => write_f64_at(dst, out_dtype, flat, im.atan2(re))?,
            ComplexUnaryOp::Conj => write_complex_at(dst, out_dtype, flat, re, -im)?,
            ComplexUnaryOp::Neg => write_complex_at(dst, out_dtype, flat, -re, -im)?,
        }
    }
    Ok(out)
}

/// Runs analytical Wirtinger backward for `complex_abs` (`is_angle == false`) or `angle` (`true`) on CPU.
pub fn run_complex_abs_or_angle_bwd_cpu(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    is_angle: bool,
) -> FireResult<PooledCpuBuffer> {
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, x.dtype, "complex_abs_angle_bwd")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let g_dense = grad_out.is_contiguous();
    let x_dense = x.is_contiguous();

    for flat in 0..numel {
        let ig = if g_dense {
            grad_out.offset + flat
        } else {
            grad_out
                .strides
                .offset_for_flat(grad_out.shape, grad_out.offset, flat)
        };
        let ix = if x_dense {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let g = read_f64_at(g_bytes, grad_out.dtype, ig)?;
        let (re, im) = read_complex_at(x_bytes, x.dtype, ix)?;
        let r = re.hypot(im);
        let (gr, gi) = if r == 0.0 {
            (0.0, 0.0)
        } else if !is_angle {
            let inv_r = 1.0 / r;
            (g * (re * inv_r), g * (im * inv_r))
        } else {
            let inv_r = 1.0 / r;
            (-(g * (im * inv_r)) * inv_r, (g * (re * inv_r)) * inv_r)
        };
        write_complex_at(dst, x.dtype, flat, gr, gi)?;
    }
    Ok(out)
}

/// Runs broadcasted binary complex arithmetic (`Add`, `Sub`, `Mul`, `Div`) on CPU.
pub fn run_complex_binary_cpu(
    pool: &Arc<CpuSlabPool>,
    op: ComplexBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<PooledCpuBuffer> {
    let a_strides = a.strides.expand(a.shape, out_shape)?;
    let b_strides = b.strides.expand(b.shape, out_shape)?;
    let numel = out_shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, a.dtype, "complex_binary")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let dense =
        a.shape == out_shape && b.shape == out_shape && a.is_contiguous() && b.is_contiguous();

    for flat in 0..numel {
        let (ia, ib) = if dense {
            (a.offset + flat, b.offset + flat)
        } else {
            (
                a_strides.offset_for_flat(out_shape, a.offset, flat),
                b_strides.offset_for_flat(out_shape, b.offset, flat),
            )
        };
        let (ar, ai) = read_complex_at(a_bytes, a.dtype, ia)?;
        let (br, bi) = read_complex_at(b_bytes, b.dtype, ib)?;
        let (or, oi) = match op {
            ComplexBinaryOp::Add => (ar + br, ai + bi),
            ComplexBinaryOp::Sub => (ar - br, ai - bi),
            ComplexBinaryOp::Mul => cmul_f64(ar, ai, br, bi),
            ComplexBinaryOp::Div => cdiv_f64(ar, ai, br, bi),
        };
        write_complex_at(dst, a.dtype, flat, or, oi)?;
    }
    Ok(out)
}

/// Scales interior one-sided FFT bins `1 .. (fft_n - 1)/2 + 1` along `dim` by `factor` on CPU.
pub fn run_scale_rfft_bins_cpu(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    fft_n: usize,
    factor: f64,
) -> FireResult<PooledCpuBuffer> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "scale_rfft_bins requires complex input, got {}",
            x.dtype
        )));
    }
    let dims = x.shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "scale_rfft_bins: dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_bytes(numel, x.dtype, "scale_rfft_bins")?;
    if numel == 0 {
        return pool.alloc_zeroed(0);
    }
    let axis_len = dims[dim];
    let inner = checked_dim_product(&dims[dim + 1..], "scale_rfft_bins")?;
    let interior_end = if fft_n > 1 { (fft_n - 1) / 2 + 1 } else { 1 };
    let src = require_cpu_buf(&x)?.as_slice();
    let mut out = pool.alloc_zeroed(out_bytes)?;
    let dst = out.as_mut_slice();
    let dense = x.is_contiguous();

    for flat in 0..numel {
        let ix = if dense {
            x.offset + flat
        } else {
            x.strides.offset_for_flat(x.shape, x.offset, flat)
        };
        let k = (flat / inner) % axis_len;
        let (re, im) = read_complex_at(src, x.dtype, ix)?;
        if k >= 1 && k < interior_end {
            write_complex_at(dst, x.dtype, flat, re * factor, im * factor)?;
        } else {
            write_complex_at(dst, x.dtype, flat, re, im)?;
        }
    }
    Ok(out)
}

/// Deterministic overlap-add `[B, n_frames, n_fft] -> [B, out_len]` on CPU for `F32`/`F64`/`Complex64`/`Complex128`.
pub fn run_overlap_add_cpu(
    pool: &Arc<CpuSlabPool>,
    frames: TensorView<'_>,
    hop: usize,
    out_len: usize,
) -> FireResult<PooledCpuBuffer> {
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
    let total = batch
        .checked_mul(out_len)
        .ok_or_else(|| FireError::InvalidArgument("overlap_add output numel overflow".into()))?;
    let out_bytes = checked_bytes(total, frames.dtype, "overlap_add")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if total == 0 || n_frames == 0 || n_fft == 0 {
        return Ok(out);
    }

    let contig_holder;
    let (src_bytes, src_off) = if frames.is_contiguous() {
        (require_cpu_buf(&frames)?.as_slice(), frames.offset)
    } else {
        contig_holder = materialize_contiguous(pool, frames)?;
        (contig_holder.as_slice(), 0usize)
    };
    let dst = out.as_mut_slice();
    let is_complex = frames.dtype.is_complex();

    for b in 0..batch {
        for pos in 0..out_len {
            let t_min = if pos + 1 > n_fft {
                (pos - n_fft + hop) / hop
            } else {
                0
            };
            let t_max = (pos / hop).min(n_frames - 1);
            let mut acc_r = 0.0f64;
            let mut acc_i = 0.0f64;
            if t_min <= t_max {
                for t in t_min..=t_max {
                    let k = pos - t * hop;
                    let elem = src_off + (b * n_frames + t) * n_fft + k;
                    if is_complex {
                        let (re, im) = read_complex_at(src_bytes, frames.dtype, elem)?;
                        acc_r += re;
                        acc_i += im;
                    } else {
                        acc_r += read_f64_at(src_bytes, frames.dtype, elem)?;
                    }
                }
            }
            let out_idx = b * out_len + pos;
            if is_complex {
                write_complex_at(dst, frames.dtype, out_idx, acc_r, acc_i)?;
            } else {
                write_f64_at(dst, frames.dtype, out_idx, acc_r)?;
            }
        }
    }
    Ok(out)
}

// ============================================================================
// Exact Arbitrary-Length 1D CPU FFT Engine (Radix-2 Cooley-Tukey + Bluestein)
// ============================================================================

/// Precomputed `f64`-precision twiddle plan for a 1D FFT of arbitrary length `n >= 1`.
enum CpuFftPlan {
    Trivial,
    Radix2 {
        n: usize,
        stage_twiddles: Vec<Vec<(f64, f64)>>,
    },
    Bluestein {
        n: usize,
        m: usize,
        chirp: Vec<(f64, f64)>,
        b_fft: Vec<(f64, f64)>,
        fwd_twiddles: Vec<Vec<(f64, f64)>>,
        inv_twiddles: Vec<Vec<(f64, f64)>>,
    },
}

fn build_radix2_twiddles(n: usize, inverse: bool) -> Vec<Vec<(f64, f64)>> {
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut stages = Vec::new();
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let step = sign * 2.0 * PI / (len as f64);
        let mut tw = Vec::with_capacity(half);
        for k in 0..half {
            let (s, c) = (step * (k as f64)).sin_cos();
            tw.push((c, s));
        }
        stages.push(tw);
        len <<= 1;
    }
    stages
}

fn radix2_inplace_with_twiddles(buf: &mut [(f64, f64)], stages: &[Vec<(f64, f64)>]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    // Iterative Cooley-Tukey butterfly stages with exact precomputed f64 twiddles.
    for tw in stages {
        let half = tw.len();
        let len = half << 1;
        let mut base = 0usize;
        while base < n {
            for (k, &(wc, ws)) in tw.iter().enumerate() {
                let (ur, ui) = buf[base + k];
                let (vr, vi) = buf[base + k + half];
                let tr = vr * wc - vi * ws;
                let ti = vr * ws + vi * wc;
                buf[base + k] = (ur + tr, ui + ti);
                buf[base + k + half] = (ur - tr, ui - ti);
            }
            base += len;
        }
    }
}

impl CpuFftPlan {
    fn new(n: usize, inverse: bool) -> FireResult<Self> {
        if n == 0 {
            return Err(FireError::InvalidArgument(
                "Invalid number of FFT data points (0) specified".into(),
            ));
        }
        if n == 1 {
            return Ok(Self::Trivial);
        }
        if n.is_power_of_two() {
            return Ok(Self::Radix2 {
                n,
                stage_twiddles: build_radix2_twiddles(n, inverse),
            });
        }
        // Arbitrary non-power-of-2 / prime length: exact Bluestein chirp-z O(N log N).
        let m = n
            .checked_mul(2)
            .and_then(|v| v.checked_sub(1))
            .and_then(usize::checked_next_power_of_two)
            .ok_or_else(|| {
                FireError::InvalidArgument("FFT length overflows Bluestein padded size".into())
            })?;
        let sign = if inverse { 1.0 } else { -1.0 };
        let two_n = (n as u128) * 2;
        let nf = n as f64;

        let mut chirp = Vec::with_capacity(n);
        for k in 0..n {
            let ku = k as u128;
            let rem = (ku * ku) % two_n;
            let angle = sign * PI * (rem as f64) / nf;
            let (s, c) = angle.sin_cos();
            chirp.push((c, s));
        }

        let mut b_fft = vec![(0.0f64, 0.0f64); m];
        b_fft[0] = (1.0, 0.0);
        for k in 1..n {
            let (cr, ci) = chirp[k];
            let conj_w = (cr, -ci);
            b_fft[k] = conj_w;
            b_fft[m - k] = conj_w;
        }
        let fwd_twiddles = build_radix2_twiddles(m, false);
        let inv_twiddles = build_radix2_twiddles(m, true);
        radix2_inplace_with_twiddles(&mut b_fft, &fwd_twiddles);

        Ok(Self::Bluestein {
            n,
            m,
            chirp,
            b_fft,
            fwd_twiddles,
            inv_twiddles,
        })
    }

    fn execute(&self, data: &mut [(f64, f64)], scratch: &mut Vec<(f64, f64)>) {
        match self {
            Self::Trivial => {}
            Self::Radix2 { n, stage_twiddles } => {
                debug_assert_eq!(data.len(), *n);
                radix2_inplace_with_twiddles(data, stage_twiddles);
            }
            Self::Bluestein {
                n,
                m,
                chirp,
                b_fft,
                fwd_twiddles,
                inv_twiddles,
            } => {
                debug_assert_eq!(data.len(), *n);
                scratch.clear();
                scratch.resize(*m, (0.0, 0.0));
                for k in 0..*n {
                    scratch[k] = cmul_f64(data[k].0, data[k].1, chirp[k].0, chirp[k].1);
                }
                radix2_inplace_with_twiddles(scratch, fwd_twiddles);
                for (a, &(br, bi)) in scratch.iter_mut().zip(b_fft.iter()) {
                    *a = cmul_f64(a.0, a.1, br, bi);
                }
                radix2_inplace_with_twiddles(scratch, inv_twiddles);
                let inv_m = 1.0 / (*m as f64);
                for k in 0..*n {
                    let (cr, ci) = cmul_f64(scratch[k].0, scratch[k].1, chirp[k].0, chirp[k].1);
                    data[k] = (cr * inv_m, ci * inv_m);
                }
            }
        }
    }
}

/// Core CPU 1D FFT/IFFT/RFFT/IRFFT executor over arbitrary `dim`, length `fft_n`, and `norm`.
///
/// `hermitian_input == true` performs `irfft` (expands one-sided spectrum to full Hermitian length
/// `fft_n`, runs inverse FFT, and writes real part); otherwise runs complex/real-to-complex FFT.
#[allow(clippy::too_many_arguments)]
fn run_fft_1d_core_cpu(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    dim: usize,
    fft_n: usize,
    out_axis_len: usize,
    inverse: bool,
    norm: FftNorm,
    hermitian_input: bool,
    out_dtype: DType,
) -> FireResult<PooledCpuBuffer> {
    let dims = x.shape.dims();
    if dim >= dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "fft_1d: dim {dim} out of range for shape {}",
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
    let out_bytes = checked_bytes(out_numel, out_dtype, "fft_1d")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if total_slices == 0 || out_axis_len == 0 {
        return Ok(out);
    }

    let contig_holder;
    let (src_bytes, src_off) = if x.is_contiguous() {
        (require_cpu_buf(&x)?.as_slice(), x.offset)
    } else {
        contig_holder = materialize_contiguous(pool, x)?;
        (contig_holder.as_slice(), 0usize)
    };

    let plan = CpuFftPlan::new(fft_n, inverse)?;
    let scale = norm.scale(fft_n, inverse);
    let dst = out.as_mut_slice();
    let out_is_complex = out_dtype.is_complex();

    let mut lane = vec![(0.0f64, 0.0f64); fft_n];
    let mut scratch = Vec::new();
    let half_plus = fft_n / 2 + 1;
    let mirror_limit = fft_n.div_ceil(2);

    for o in 0..outer {
        let in_outer_base = src_off + o * in_len * inner;
        let out_outer_base = o * out_axis_len * inner;
        for inn in 0..inner {
            if hermitian_input {
                lane.fill((0.0, 0.0));
                let copy_n = in_len.min(half_plus);
                for (k, slot) in lane.iter_mut().enumerate().take(copy_n) {
                    *slot = read_complex_at(src_bytes, x.dtype, in_outer_base + k * inner + inn)?;
                }
                // Enforce Hermitian symmetry (real DC and real even-N Nyquist, matching PyTorch).
                lane[0].1 = 0.0;
                if fft_n.is_multiple_of(2) {
                    lane[fft_n / 2].1 = 0.0;
                }
                for k in 1..mirror_limit {
                    let (re, im) = lane[k];
                    lane[fft_n - k] = (re, -im);
                }
            } else {
                let copy_n = in_len.min(fft_n);
                for (k, slot) in lane.iter_mut().enumerate().take(copy_n) {
                    *slot = read_complex_at(src_bytes, x.dtype, in_outer_base + k * inner + inn)?;
                }
                lane[copy_n..].fill((0.0, 0.0));
            }

            plan.execute(&mut lane, &mut scratch);

            for (k, &(re, im)) in lane.iter().take(out_axis_len).enumerate() {
                let dst_idx = out_outer_base + k * inner + inn;
                if out_is_complex {
                    write_complex_at(dst, out_dtype, dst_idx, re * scale, im * scale)?;
                } else {
                    write_f64_at(dst, out_dtype, dst_idx, re * scale)?;
                }
            }
        }
    }

    Ok(out)
}

// ============================================================================
// Unified CPU / OpenCL iGPU / Meta Backend Dispatchers
// ============================================================================

/// Dispatches `complex(real, imag)` (`is_polar=false`) or `polar(abs, angle)` (`is_polar=true`).
pub fn dispatch_complex_pack_or_polar(
    a: TensorView<'_>,
    b: TensorView<'_>,
    is_polar: bool,
) -> FireResult<(DType, StorageBuffer)> {
    let op_name = if is_polar { "polar" } else { "complex" };
    ensure_same_device(a.device(), b.device(), op_name)?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    if a.shape != b.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: shape mismatch ({} vs {})",
            a.shape, b.shape
        )));
    }
    let out_dtype = match a.dtype {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name}: expected F32 or F64 inputs, got {other}"
            )));
        }
    };
    match a.device() {
        Device::Cpu => {
            let out = run_complex_pack_or_polar_cpu(cpu_pool(), a, b, is_polar)?;
            record_cpu_op();
            Ok((out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if a.dtype == DType::F32 {
                let (out, cu, hit) = ctx.run_complex_pack_or_polar_c64(a, b, is_polar)?;
                record_igpu_op(cu, hit);
                return Ok((out_dtype, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = run_complex_pack_or_polar_cpu(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                is_polar,
            )?;
            record_fallback_op();
            Ok((
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_dtype, meta::empty_output(a.shape, out_dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let ha = host_copy_buffer(a)?;
                let hb = host_copy_buffer(b)?;
                run_complex_pack_or_polar_cpu(
                    cpu_pool(),
                    rebind_view(a, &ha),
                    rebind_view(b, &hb),
                    is_polar,
                )
            })?;
            Ok((out_dtype, out))
        }
    }
}

/// Dispatches unary complex operations (`Real`, `Imag`, `Conj`, `Abs`, `Angle`, `Neg`).
pub fn dispatch_complex_unary(
    op: ComplexUnaryOp,
    x: TensorView<'_>,
) -> FireResult<(DType, StorageBuffer)> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "complex unary op requires Complex64 or Complex128, got {}",
            x.dtype
        )));
    }
    let out_dtype = match op {
        ComplexUnaryOp::Real
        | ComplexUnaryOp::Imag
        | ComplexUnaryOp::Abs
        | ComplexUnaryOp::Angle => x.dtype.real_dtype(),
        ComplexUnaryOp::Conj | ComplexUnaryOp::Neg => x.dtype,
    };
    match x.device() {
        Device::Cpu => {
            let out = run_complex_unary_cpu(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok((out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_unary_c64(op, x)?;
                record_igpu_op(cu, hit);
                return Ok((out_dtype, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_complex_unary_cpu(cpu_pool(), op, rebind_view(x, &hx))?;
            record_fallback_op();
            Ok((
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((out_dtype, meta::empty_output(x.shape, out_dtype)))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                run_complex_unary_cpu(cpu_pool(), op, rebind_view(x, &hx))
            })?;
            Ok((out_dtype, out))
        }
    }
}

/// Dispatches analytical Wirtinger backward for `complex_abs` (`is_angle=false`) or `angle` (`true`).
pub fn dispatch_complex_abs_or_angle_bwd(
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    is_angle: bool,
) -> FireResult<StorageBuffer> {
    let op_name = if is_angle {
        "angle_backward"
    } else {
        "complex_abs_backward"
    };
    ensure_same_device(grad_out.device(), x.device(), op_name)?;
    if !x.dtype.is_complex() || grad_out.dtype != x.dtype.real_dtype() {
        return Err(FireError::DTypeMismatch(format!(
            "{op_name}: expected real grad_out matching complex x, got {} and {}",
            grad_out.dtype, x.dtype
        )));
    }
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: shape mismatch ({} vs {})",
            grad_out.shape, x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = run_complex_abs_or_angle_bwd_cpu(cpu_pool(), grad_out, x, is_angle)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_abs_or_angle_bwd_c64(grad_out, x, is_angle)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_complex_abs_or_angle_bwd_cpu(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                is_angle,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hg = host_copy_buffer(grad_out)?;
            let hx = host_copy_buffer(x)?;
            run_complex_abs_or_angle_bwd_cpu(
                cpu_pool(),
                rebind_view(grad_out, &hg),
                rebind_view(x, &hx),
                is_angle,
            )
        }),
    }
}

/// Dispatches broadcasted binary complex arithmetic (`Add`, `Sub`, `Mul`, `Div`).
pub fn dispatch_complex_binary(
    op: ComplexBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    ensure_same_device(a.device(), b.device(), "complex_binary")?;
    if !a.dtype.is_complex() || a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "complex_binary: expected matching complex dtypes, got {} and {}",
            a.dtype, b.dtype
        )));
    }
    match a.device() {
        Device::Cpu => {
            let out = run_complex_binary_cpu(cpu_pool(), op, a, b, out_shape)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if a.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_complex_binary_c64(op, a, b, out_shape)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = run_complex_binary_cpu(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, out_shape)?;
            let _ = b.strides.expand(b.shape, out_shape)?;
            record_meta_op();
            Ok(meta::empty_output(out_shape, a.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            run_complex_binary_cpu(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_shape,
            )
        }),
    }
}

/// Dispatches interior one-sided FFT bin scaling (`1 .. (fft_n - 1)/2 + 1`) along `dim`.
pub fn dispatch_scale_rfft_bins(
    x: TensorView<'_>,
    dim: usize,
    fft_n: usize,
    factor: f64,
) -> FireResult<StorageBuffer> {
    if !x.dtype.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "scale_rfft_bins requires complex input, got {}",
            x.dtype
        )));
    }
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "scale_rfft_bins dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    match x.device() {
        Device::Cpu => {
            let out = run_scale_rfft_bins_cpu(cpu_pool(), x, dim, fft_n, factor)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::Complex64 {
                let (out, cu, hit) = ctx.run_scale_rfft_bins_c64(x, dim, fft_n, factor as f32)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                run_scale_rfft_bins_cpu(cpu_pool(), rebind_view(x, &hx), dim, fft_n, factor)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            run_scale_rfft_bins_cpu(cpu_pool(), rebind_view(x, &hx), dim, fft_n, factor)
        }),
    }
}

/// Dispatches deterministic overlap-add `[B, n_frames, n_fft] -> [B, out_len]`.
pub fn dispatch_overlap_add(
    frames: TensorView<'_>,
    hop: usize,
    out_len: usize,
) -> FireResult<(Shape, StorageBuffer)> {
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
    if !matches!(
        frames.dtype,
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(FireError::DTypeMismatch(format!(
            "overlap_add requires F32, F64, Complex64, or Complex128, got {}",
            frames.dtype
        )));
    }
    let out_shape = Shape::try_new(&[dims[0], out_len])?;
    match frames.device() {
        Device::Cpu => {
            let out = run_overlap_add_cpu(cpu_pool(), frames, hop, out_len)?;
            record_cpu_op();
            Ok((out_shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if matches!(frames.dtype, DType::F32 | DType::Complex64) {
                let (out, cu, hit) = ctx.run_overlap_add_igpu(frames, hop, out_len)?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, StorageBuffer::Igpu(out)));
            }
            let hf = host_copy_buffer(frames)?;
            let cpu_out = run_overlap_add_cpu(cpu_pool(), rebind_view(frames, &hf), hop, out_len)?;
            record_fallback_op();
            Ok((
                out_shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                meta::empty_output(&out_shape, frames.dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hf = host_copy_buffer(frames)?;
                run_overlap_add_cpu(cpu_pool(), rebind_view(frames, &hf), hop, out_len)
            })?;
            Ok((out_shape, out))
        }
    }
}

/// Dispatches 1D `fft` (`inverse = false`) or `ifft` (`inverse = true`) along `dim`.
pub fn dispatch_fft_1d(
    x: TensorView<'_>,
    fft_n: usize,
    dim: usize,
    inverse: bool,
    norm: FftNorm,
) -> FireResult<(Shape, DType, StorageBuffer)> {
    let op_name = if inverse { "ifft" } else { "fft" };
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    if fft_n == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: Invalid number of data points (0) specified"
        )));
    }
    let out_dtype = match x.dtype {
        DType::F32 | DType::Complex64 => DType::Complex64,
        DType::F64 | DType::Complex128 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name}: expected F32, F64, Complex64, or Complex128, got {other}"
            )));
        }
    };
    let mut out_dims = x.shape.dims().to_vec();
    out_dims[dim] = fft_n;
    let out_shape = Shape::try_new(&out_dims)?;

    match x.device() {
        Device::Cpu => {
            let out = run_fft_1d_core_cpu(
                cpu_pool(),
                x,
                dim,
                fft_n,
                fft_n,
                inverse,
                norm,
                false,
                out_dtype,
            )?;
            record_cpu_op();
            Ok((out_shape, out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if matches!(x.dtype, DType::F32 | DType::Complex64) {
                let gather_mode = if x.dtype == DType::Complex64 {
                    0u32
                } else {
                    1u32
                };
                let (out, cu, hit) = ctx.run_fft_1d_engine_c64(
                    x,
                    dim,
                    fft_n,
                    fft_n,
                    inverse,
                    norm,
                    gather_mode,
                    false,
                )?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, out_dtype, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_fft_1d_core_cpu(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                fft_n,
                fft_n,
                inverse,
                norm,
                false,
                out_dtype,
            )?;
            record_fallback_op();
            Ok((
                out_shape,
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                out_dtype,
                meta::empty_output(&out_shape, out_dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            if fft_n == x.shape.dims()[dim] {
                if let Some(res) = crate::dispatch_gpu_reduce_spatial::try_run_fft1d_gpu(
                    x,
                    dim,
                    inverse,
                    norm.scale(fft_n, inverse),
                ) {
                    return Ok((out_shape, out_dtype, res?));
                }
            }
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                run_fft_1d_core_cpu(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    dim,
                    fft_n,
                    fft_n,
                    inverse,
                    norm,
                    false,
                    out_dtype,
                )
            })?;
            Ok((out_shape, out_dtype, out))
        }
    }
}

/// Dispatches 1D real-to-complex `rfft` along `dim`.
pub fn dispatch_rfft_1d(
    x: TensorView<'_>,
    fft_n: usize,
    dim: usize,
    norm: FftNorm,
) -> FireResult<(Shape, DType, StorageBuffer)> {
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "rfft: dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    if fft_n == 0 {
        return Err(FireError::InvalidArgument(
            "rfft: Invalid number of data points (0) specified".into(),
        ));
    }
    let out_dtype = match x.dtype {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "rfft: expected real F32 or F64 input, got {other}"
            )));
        }
    };
    let out_axis_len = fft_n / 2 + 1;
    let mut out_dims = x.shape.dims().to_vec();
    out_dims[dim] = out_axis_len;
    let out_shape = Shape::try_new(&out_dims)?;

    match x.device() {
        Device::Cpu => {
            let out = run_fft_1d_core_cpu(
                cpu_pool(),
                x,
                dim,
                fft_n,
                out_axis_len,
                false,
                norm,
                false,
                out_dtype,
            )?;
            record_cpu_op();
            Ok((out_shape, out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if x.dtype == DType::F32 {
                let (out, cu, hit) = ctx.run_fft_1d_engine_c64(
                    x,
                    dim,
                    fft_n,
                    out_axis_len,
                    false,
                    norm,
                    1u32,
                    false,
                )?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, out_dtype, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_fft_1d_core_cpu(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                fft_n,
                out_axis_len,
                false,
                norm,
                false,
                out_dtype,
            )?;
            record_fallback_op();
            Ok((
                out_shape,
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                out_dtype,
                meta::empty_output(&out_shape, out_dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                run_fft_1d_core_cpu(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    dim,
                    fft_n,
                    out_axis_len,
                    false,
                    norm,
                    false,
                    out_dtype,
                )
            })?;
            Ok((out_shape, out_dtype, out))
        }
    }
}

/// Dispatches 1D complex-to-real `irfft` along `dim`.
pub fn dispatch_irfft_1d(
    x: TensorView<'_>,
    fft_n: usize,
    dim: usize,
    norm: FftNorm,
) -> FireResult<(Shape, DType, StorageBuffer)> {
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "irfft: dim {dim} out of range for shape {}",
            x.shape
        )));
    }
    if fft_n == 0 {
        return Err(FireError::InvalidArgument(
            "irfft: Invalid number of data points (0) specified".into(),
        ));
    }
    let out_dtype = match x.dtype {
        DType::F32 | DType::Complex64 => DType::F32,
        DType::F64 | DType::Complex128 => DType::F64,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "irfft: expected Complex64, Complex128, F32, or F64 input, got {other}"
            )));
        }
    };
    let mut out_dims = x.shape.dims().to_vec();
    out_dims[dim] = fft_n;
    let out_shape = Shape::try_new(&out_dims)?;

    match x.device() {
        Device::Cpu => {
            let out = run_fft_1d_core_cpu(
                cpu_pool(),
                x,
                dim,
                fft_n,
                fft_n,
                true,
                norm,
                true,
                out_dtype,
            )?;
            record_cpu_op();
            Ok((out_shape, out_dtype, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if matches!(x.dtype, DType::F32 | DType::Complex64) {
                let gather_mode = if x.dtype == DType::Complex64 {
                    2u32
                } else {
                    3u32
                };
                let (out, cu, hit) =
                    ctx.run_fft_1d_engine_c64(x, dim, fft_n, fft_n, true, norm, gather_mode, true)?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, out_dtype, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = run_fft_1d_core_cpu(
                cpu_pool(),
                rebind_view(x, &hx),
                dim,
                fft_n,
                fft_n,
                true,
                norm,
                true,
                out_dtype,
            )?;
            record_fallback_op();
            Ok((
                out_shape,
                out_dtype,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            record_meta_op();
            Ok((
                out_shape.clone(),
                out_dtype,
                meta::empty_output(&out_shape, out_dtype),
            ))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                run_fft_1d_core_cpu(
                    cpu_pool(),
                    rebind_view(x, &hx),
                    dim,
                    fft_n,
                    fft_n,
                    true,
                    norm,
                    true,
                    out_dtype,
                )
            })?;
            Ok((out_shape, out_dtype, out))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::Strides;

    fn pack_c64_bytes(vals: &[(f32, f32)]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 8);
        for &(r, i) in vals {
            out.extend_from_slice(&r.to_le_bytes());
            out.extend_from_slice(&i.to_le_bytes());
        }
        out
    }

    fn decode_c64_bytes(bytes: &[u8]) -> Vec<(f32, f32)> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                (
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                    f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                )
            })
            .collect()
    }

    fn pack_f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn cpu_and_igpu_fft_and_complex64_zero_fallback() -> FireResult<()> {
        let sig_c: Vec<(f32, f32)> = (0..7)
            .map(|k| ((k as f32 * 0.7 + 0.1).sin(), (k as f32 * 1.1 - 0.3).cos()))
            .collect();
        let sig_r: Vec<f32> = (0..8).map(|k| (k as f32 * 0.5 + 0.2).sin()).collect();
        let shape7 = Shape::new(&[7]);
        let st7 = Strides::contiguous(&shape7);
        let shape8 = Shape::new(&[8]);
        let st8 = Strides::contiguous(&shape8);

        let buf_c_cpu = StorageBuffer::from_bytes(Device::Cpu, &pack_c64_bytes(&sig_c))?;
        let vc_cpu = TensorView {
            buf: &buf_c_cpu,
            shape: &shape7,
            strides: &st7,
            offset: 0,
            dtype: DType::Complex64,
        };
        let (s_f7, dt_f7, b_f7_cpu) = dispatch_fft_1d(vc_cpu, 7, 0, false, FftNorm::Backward)?;
        assert_eq!(s_f7.dims(), &[7]);
        assert_eq!(dt_f7, DType::Complex64);
        let vf7_cpu = TensorView {
            buf: &b_f7_cpu,
            shape: &s_f7,
            strides: &st7,
            offset: 0,
            dtype: DType::Complex64,
        };
        let (_, _, b_i7_cpu) = dispatch_fft_1d(vf7_cpu, 7, 0, true, FftNorm::Backward)?;
        let rec_cpu = decode_c64_bytes(&b_i7_cpu.copy_to_host_bytes()?);
        for (idx, (&(ar, ai), &(br, bi))) in rec_cpu.iter().zip(&sig_c).enumerate() {
            assert!(
                (ar - br).abs() < 1e-5 && (ai - bi).abs() < 1e-5,
                "CPU Bluestein N=7 roundtrip mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
            );
        }

        if !crate::igpu_is_available() {
            return Ok(());
        }

        let buf_c_gpu = StorageBuffer::from_bytes(Device::Igpu, &pack_c64_bytes(&sig_c))?;
        let buf_r_gpu = StorageBuffer::from_bytes(Device::Igpu, &pack_f32_bytes(&sig_r))?;
        let vc_gpu = TensorView {
            buf: &buf_c_gpu,
            shape: &shape7,
            strides: &st7,
            offset: 0,
            dtype: DType::Complex64,
        };
        let vr_gpu = TensorView {
            buf: &buf_r_gpu,
            shape: &shape8,
            strides: &st8,
            offset: 0,
            dtype: DType::F32,
        };

        let before = crate::execution_stats();

        // Pointwise Complex64 ops on iGPU
        let b_mul = dispatch_complex_binary(ComplexBinaryOp::Mul, vc_gpu, vc_gpu, &shape7)?;
        let b_div = dispatch_complex_binary(
            ComplexBinaryOp::Div,
            TensorView {
                buf: &b_mul,
                shape: &shape7,
                strides: &st7,
                offset: 0,
                dtype: DType::Complex64,
            },
            vc_gpu,
            &shape7,
        )?;
        let (_, b_abs) = dispatch_complex_unary(ComplexUnaryOp::Abs, vc_gpu)?;
        let (_, b_ang) = dispatch_complex_unary(ComplexUnaryOp::Angle, vc_gpu)?;
        let _b_pol = dispatch_complex_pack_or_polar(
            TensorView {
                buf: &b_abs,
                shape: &shape7,
                strides: &st7,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &b_ang,
                shape: &shape7,
                strides: &st7,
                offset: 0,
                dtype: DType::F32,
            },
            true,
        )?;

        // Prime N=7, N=3 (odd log2 Bluestein), N=5, and power-of-2 N=8 rfft/irfft on iGPU
        let (_, _, b_f7_gpu) = dispatch_fft_1d(vc_gpu, 7, 0, false, FftNorm::Backward)?;
        let (_, _, b_f3_gpu) = dispatch_fft_1d(vc_gpu, 3, 0, false, FftNorm::Ortho)?;
        let (s_r8, _, b_r8_gpu) = dispatch_rfft_1d(vr_gpu, 8, 0, FftNorm::Ortho)?;
        let st5 = Strides::contiguous(&s_r8);
        let (_, _, b_ir8_gpu) = dispatch_irfft_1d(
            TensorView {
                buf: &b_r8_gpu,
                shape: &s_r8,
                strides: &st5,
                offset: 0,
                dtype: DType::Complex64,
            },
            8,
            0,
            FftNorm::Ortho,
        )?;

        let after = crate::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "Expected zero CPU fallbacks on live iGPU for Complex64 + FFT kernels"
        );
        assert!(after.igpu_ops > before.igpu_ops);

        // Verify numerical parity with CPU!
        let f7_cpu = decode_c64_bytes(&b_f7_cpu.copy_to_host_bytes()?);
        let f7_gpu = decode_c64_bytes(&b_f7_gpu.copy_to_host_bytes()?);
        for (idx, (&(ar, ai), &(br, bi))) in f7_gpu.iter().zip(&f7_cpu).enumerate() {
            assert!(
                (ar - br).abs() < 1e-4 && (ai - bi).abs() < 1e-4,
                "iGPU vs CPU Bluestein N=7 mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
            );
        }
        let (_, _, b_f3_cpu) = dispatch_fft_1d(vc_cpu, 3, 0, false, FftNorm::Ortho)?;
        let f3_cpu = decode_c64_bytes(&b_f3_cpu.copy_to_host_bytes()?);
        let f3_gpu = decode_c64_bytes(&b_f3_gpu.copy_to_host_bytes()?);
        for (idx, (&(ar, ai), &(br, bi))) in f3_gpu.iter().zip(&f3_cpu).enumerate() {
            assert!(
                (ar - br).abs() < 1e-4 && (ai - bi).abs() < 1e-4,
                "iGPU vs CPU Bluestein N=3 mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
            );
        }
        let div_gpu = decode_c64_bytes(&b_div.copy_to_host_bytes()?);
        for (idx, (&(ar, ai), &(br, bi))) in div_gpu.iter().zip(&sig_c).enumerate() {
            assert!(
                (ar - br).abs() < 1e-4 && (ai - bi).abs() < 1e-4,
                "iGPU (z*z)/z mismatch at {idx}: ({ar},{ai}) vs ({br},{bi})"
            );
        }
        let ir8_gpu = b_ir8_gpu.copy_to_host_f32()?;
        for (idx, (&a, &b)) in ir8_gpu.iter().zip(&sig_r).enumerate() {
            assert!(
                (a - b).abs() < 1e-4,
                "iGPU irfft(rfft) N=8 mismatch at {idx}: {a} vs {b}"
            );
        }
        Ok(())
    }

    #[test]
    fn fft_helpers_reject_oob_dim_and_zero_hop() -> FireResult<()> {
        let pool = crate::cpu_pool();
        let c_s = Shape::new(&[4]);
        let c_st = Strides::contiguous(&c_s);
        let c_b = StorageBuffer::from_bytes(Device::Cpu, &pack_c64_bytes(&[(1.0, 0.0); 4]))?;
        let vc = TensorView {
            buf: &c_b,
            shape: &c_s,
            strides: &c_st,
            offset: 0,
            dtype: DType::Complex64,
        };
        assert!(matches!(
            run_scale_rfft_bins_cpu(pool, vc, 1, 6, 2.0),
            Err(FireError::InvalidArgument(_))
        ));

        let f_s = Shape::new(&[1, 2, 4]);
        let f_st = Strides::contiguous(&f_s);
        let f_b = StorageBuffer::from_bytes(Device::Cpu, &pack_f32_bytes(&[1.0; 8]))?;
        let vf = TensorView {
            buf: &f_b,
            shape: &f_s,
            strides: &f_st,
            offset: 0,
            dtype: DType::F32,
        };
        assert!(matches!(
            run_overlap_add_cpu(pool, vf, 0, 8),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }
}
