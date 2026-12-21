use std::f64::consts::PI;
use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::cpu::{materialize_contiguous, require_cpu_buf, write_f64_at};
use crate::dispatch_cuda_rocm::run_discrete_gpu_host_fallback;
use crate::{
    cpu_pool, host_copy_buffer, meta, rebind_view, record_cpu_op, record_fallback_op,
    record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

use super::{
    checked_bytes, checked_dim_product, cmul_f64, read_complex_at, write_complex_at, FftNorm,
};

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
