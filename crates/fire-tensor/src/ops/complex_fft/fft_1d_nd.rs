//! Differentiable 1D, 2D, and N-D discrete Fourier transforms (`fire.fft`).

use std::sync::Arc;

pub use fire_backend::cpu::fft::FftNorm;
use fire_backend::cpu::fft::{
    dispatch_fft_1d, dispatch_irfft_1d, dispatch_rfft_1d, dispatch_scale_rfft_bins,
};
use fire_types::{DType, FireError, FireResult, Shape};

use super::complex_arith::{complex, conj, real, view_as_complex, view_as_real};
use crate::autograd::{is_grad_enabled, GradNode, SavedSlot};
use crate::tensor::Tensor;

/// Zero-pads the right side of axis `dim` by `right_pad` elements for a real floating-point tensor.
fn pad_right_real_dim(t: &Tensor, dim: usize, right_pad: usize) -> FireResult<Tensor> {
    if right_pad == 0 {
        return Ok(t.clone());
    }
    let rank = t.rank();
    let num_pairs = rank.checked_sub(dim).ok_or_else(|| {
        FireError::InvalidArgument(format!("pad_right_real_dim: dim {dim} >= rank {rank}"))
    })?;
    let pad_isize = isize::try_from(right_pad).map_err(|_| {
        FireError::InvalidArgument(format!(
            "pad_right_real_dim: right_pad {right_pad} overflows"
        ))
    })?;
    let mut pairs = vec![0isize; num_pairs * 2];
    pairs[num_pairs * 2 - 1] = pad_isize;
    t.pad(&pairs, 0.0)
}

/// Crops or right-zero-pads `t` (real or complex) along `dim` so its length matches `target_len`.
/// Runs with zero CPU fallback on iGPU and preserves autograd for both real and complex tensors.
fn crop_or_pad_along_dim(t: &Tensor, dim: usize, target_len: usize) -> FireResult<Tensor> {
    let cur_len = t.dims()[dim];
    if cur_len == target_len {
        return Ok(t.clone());
    }
    if t.dtype().is_complex() {
        let as_real = view_as_real(t)?;
        let adjusted = if cur_len > target_len {
            as_real.narrow(dim as isize, 0, target_len)?.contiguous()?
        } else {
            pad_right_real_dim(&as_real, dim, target_len - cur_len)?
        };
        view_as_complex(&adjusted)
    } else if cur_len > target_len {
        t.narrow(dim as isize, 0, target_len)?.contiguous()
    } else {
        pad_right_real_dim(t, dim, target_len - cur_len)
    }
}

/// Resolves PyTorch `(s, dim)` pairs for N-D FFT functions (`fftn`, `ifftn`, `rfftn`, `irfftn`).
fn resolve_nd_fft_dims(
    shape: &Shape,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    op_name: &str,
) -> FireResult<(Vec<usize>, Vec<Option<usize>>)> {
    let rank = shape.rank();
    let dims: Vec<usize> = match (dim, s) {
        (Some(ds), _) => {
            let mut seen = vec![false; rank];
            let mut resolved = Vec::with_capacity(ds.len());
            for &d in ds {
                let u = shape.resolve_dim(d)?;
                if seen[u] {
                    return Err(FireError::InvalidArgument(format!(
                        "{op_name}: duplicate dimension {d} (resolved {u})"
                    )));
                }
                seen[u] = true;
                resolved.push(u);
            }
            resolved
        }
        (None, Some(sizes)) => {
            if sizes.len() > rank {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: s length ({}) exceeds tensor rank ({rank})",
                    sizes.len()
                )));
            }
            ((rank - sizes.len())..rank).collect()
        }
        (None, None) => (0..rank).collect(),
    };

    let sizes: Vec<Option<usize>> = match s {
        Some(sv) => {
            if sv.len() != dims.len() {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: s length ({}) must match dim length ({})",
                    sv.len(),
                    dims.len()
                )));
            }
            sv.iter().copied().map(Some).collect()
        }
        None => vec![None; dims.len()],
    };
    Ok((dims, sizes))
}

/// Scales interior one-sided FFT bins `1 .. (fft_n - 1)/2 + 1` along `dim` by `factor` (differentiable).
fn scale_rfft_bins(x: &Tensor, dim: usize, fft_n: usize, factor: f64) -> FireResult<Tensor> {
    let buf = x.with_view(|vx| dispatch_scale_rfft_bins(vx, dim, fft_n, factor))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ScaleRfftBinsBackward {
            input: SavedSlot::new(x.clone()),
            dim,
            fft_n,
            factor,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        x.dtype(),
        grad_fn,
    ))
}

struct ScaleRfftBinsBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
    fft_n: usize,
    factor: f64,
}

impl GradNode for ScaleRfftBinsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(scale_rfft_bins(
            grad_output,
            self.dim,
            self.fft_n,
            self.factor,
        )?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct Fft1dBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
    fft_n: usize,
    in_len: usize,
    inverse: bool,
    norm: FftNorm,
    input_is_real: bool,
}

impl GradNode for Fft1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let dual_norm = self.norm.opposite();
        let raw = if self.inverse {
            fft(grad_output, Some(self.fft_n), self.dim as isize, dual_norm)?
        } else {
            ifft(grad_output, Some(self.fft_n), self.dim as isize, dual_norm)?
        };
        let sized = crop_or_pad_along_dim(&raw, self.dim, self.in_len)?;
        let gx = if self.input_is_real {
            real(&sized)?
        } else {
            sized
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct Rfft1dBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
    fft_n: usize,
    in_len: usize,
    norm: FftNorm,
}

impl GradNode for Rfft1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        // PyTorch Wirtinger adjoint of `rfft`: halve interior frequency bins
        // `1 .. (n - 1) / 2 + 1` (leaving DC k=0 and even-N Nyquist k=n/2 at 1.0),
        // then run `irfft(grad_scaled, Some(n), dim, opposite_norm)` and crop/pad to `in_len`.
        let scaled = scale_rfft_bins(grad_output, self.dim, self.fft_n, 0.5)?;
        let raw = irfft(
            &scaled,
            Some(self.fft_n),
            self.dim as isize,
            self.norm.opposite(),
        )?;
        let gx = crop_or_pad_along_dim(&raw, self.dim, self.in_len)?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct Irfft1dBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
    fft_n: usize,
    in_len: usize,
    norm: FftNorm,
    input_is_real: bool,
}

impl GradNode for Irfft1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        // Exact adjoint of `irfft`: run `rfft(grad_output, Some(n), dim, opposite_norm)`,
        // double interior frequency bins `1 .. (n - 1) / 2 + 1`, and crop/pad to `in_len`.
        let raw = rfft(
            grad_output,
            Some(self.fft_n),
            self.dim as isize,
            self.norm.opposite(),
        )?;
        let scaled = scale_rfft_bins(&raw, self.dim, self.fft_n, 2.0)?;
        let sized = crop_or_pad_along_dim(&scaled, self.dim, self.in_len)?;
        let gx = if self.input_is_real {
            real(&sized)?
        } else {
            sized
        };
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

fn fft_1d_impl(
    x: &Tensor,
    n: Option<usize>,
    dim: isize,
    inverse: bool,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let d = x.shape().resolve_dim(dim)?;
    let in_len = x.dims()[d];
    let fft_n = n.unwrap_or(in_len);
    let (out_shape, out_dtype, buf) =
        x.with_view(|vx| dispatch_fft_1d(vx, fft_n, d, inverse, norm))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(Fft1dBackward {
            input: SavedSlot::new(x.clone()),
            dim: d,
            fft_n,
            in_len,
            inverse,
            norm,
            input_is_real: !x.dtype().is_complex(),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 1D discrete Fourier transform along `dim`, matching `torch.fft.fft`.
pub fn fft(x: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> FireResult<Tensor> {
    fft_1d_impl(x, n, dim, false, norm)
}

/// 1D inverse discrete Fourier transform along `dim`, matching `torch.fft.ifft`.
pub fn ifft(x: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> FireResult<Tensor> {
    fft_1d_impl(x, n, dim, true, norm)
}

/// 1D real-to-complex FFT along `dim`, matching `torch.fft.rfft`.
pub fn rfft(x: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> FireResult<Tensor> {
    let d = x.shape().resolve_dim(dim)?;
    let in_len = x.dims()[d];
    let fft_n = n.unwrap_or(in_len);
    let (out_shape, out_dtype, buf) = x.with_view(|vx| dispatch_rfft_1d(vx, fft_n, d, norm))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(Rfft1dBackward {
            input: SavedSlot::new(x.clone()),
            dim: d,
            fft_n,
            in_len,
            norm,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 1D complex-to-real inverse FFT along `dim`, matching `torch.fft.irfft`.
pub fn irfft(x: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> FireResult<Tensor> {
    let d = x.shape().resolve_dim(dim)?;
    let in_len = x.dims()[d];
    let fft_n = match n {
        Some(v) => v,
        None => in_len
            .saturating_sub(1)
            .checked_mul(2)
            .ok_or_else(|| FireError::InvalidArgument("irfft: default length overflow".into()))?,
    };
    let (out_shape, out_dtype, buf) = x.with_view(|vx| dispatch_irfft_1d(vx, fft_n, d, norm))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(Irfft1dBackward {
            input: SavedSlot::new(x.clone()),
            dim: d,
            fft_n,
            in_len,
            norm,
            input_is_real: !x.dtype().is_complex(),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf, out_shape, out_dtype, grad_fn,
    ))
}

/// 1D FFT of a Hermitian-symmetric signal producing a real output, matching `torch.fft.hfft`.
pub fn hfft(x: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> FireResult<Tensor> {
    irfft(&conj(x)?, n, dim, norm.opposite())
}

/// 1D inverse of `hfft` mapping a real signal to its one-sided Hermitian spectrum,
/// matching `torch.fft.ihfft`.
pub fn ihfft(x: &Tensor, n: Option<usize>, dim: isize, norm: FftNorm) -> FireResult<Tensor> {
    conj(&rfft(x, n, dim, norm.opposite())?)
}

/// N-D forward discrete Fourier transform, matching `torch.fft.fftn`.
pub fn fftn(
    x: &Tensor,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let (dims, sizes) = resolve_nd_fft_dims(x.shape(), s, dim, "fftn")?;
    if dims.is_empty() {
        return match x.dtype() {
            DType::Complex64 | DType::Complex128 => Ok(x.clone()),
            DType::F32 | DType::F64 => {
                let z = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
                complex(x, &z)
            }
            other => Err(FireError::DTypeMismatch(format!(
                "fftn: unsupported dtype {other}"
            ))),
        };
    }
    let mut cur = x.clone();
    for (d, sz) in dims.into_iter().zip(sizes) {
        cur = fft(&cur, sz, d as isize, norm)?;
    }
    Ok(cur)
}

/// N-D inverse discrete Fourier transform, matching `torch.fft.ifftn`.
pub fn ifftn(
    x: &Tensor,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let (dims, sizes) = resolve_nd_fft_dims(x.shape(), s, dim, "ifftn")?;
    if dims.is_empty() {
        return match x.dtype() {
            DType::Complex64 | DType::Complex128 => Ok(x.clone()),
            DType::F32 | DType::F64 => {
                let z = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
                complex(x, &z)
            }
            other => Err(FireError::DTypeMismatch(format!(
                "ifftn: unsupported dtype {other}"
            ))),
        };
    }
    let mut cur = x.clone();
    for (d, sz) in dims.into_iter().zip(sizes) {
        cur = ifft(&cur, sz, d as isize, norm)?;
    }
    Ok(cur)
}

/// N-D real-to-complex discrete Fourier transform, matching `torch.fft.rfftn`.
pub fn rfftn(
    x: &Tensor,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    if !matches!(x.dtype(), DType::F32 | DType::F64) {
        return Err(FireError::DTypeMismatch(format!(
            "rfftn: expected real F32 or F64 input, got {}",
            x.dtype()
        )));
    }
    let (dims, sizes) = resolve_nd_fft_dims(x.shape(), s, dim, "rfftn")?;
    let Some((&last_dim, rest_dims)) = dims.split_last() else {
        let z = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
        return complex(x, &z);
    };
    let last_sz = sizes[sizes.len() - 1];
    let mut cur = rfft(x, last_sz, last_dim as isize, norm)?;
    for (&d, &sz) in rest_dims.iter().zip(&sizes[..rest_dims.len()]) {
        cur = fft(&cur, sz, d as isize, norm)?;
    }
    Ok(cur)
}

/// N-D complex-to-real inverse discrete Fourier transform, matching `torch.fft.irfftn`.
pub fn irfftn(
    x: &Tensor,
    s: Option<&[usize]>,
    dim: Option<&[isize]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    if !matches!(
        x.dtype(),
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(FireError::DTypeMismatch(format!(
            "irfftn: expected Complex64, Complex128, F32, or F64 input, got {}",
            x.dtype()
        )));
    }
    let (dims, sizes) = resolve_nd_fft_dims(x.shape(), s, dim, "irfftn")?;
    let Some((&last_dim, rest_dims)) = dims.split_last() else {
        return real(x);
    };
    let mut cur = x.clone();
    for (&d, &sz) in rest_dims.iter().zip(&sizes[..rest_dims.len()]) {
        cur = ifft(&cur, sz, d as isize, norm)?;
    }
    let last_sz = sizes[sizes.len() - 1];
    irfft(&cur, last_sz, last_dim as isize, norm)
}

/// 2D forward discrete Fourier transform (defaults to `dim = [-2, -1]`), matching `torch.fft.fft2`.
pub fn fft2(
    x: &Tensor,
    s: Option<[usize; 2]>,
    dim: Option<[isize; 2]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let ds = dim.unwrap_or([-2, -1]);
    fftn(x, s.as_ref().map(|a| a.as_slice()), Some(&ds), norm)
}

/// 2D inverse discrete Fourier transform (defaults to `dim = [-2, -1]`), matching `torch.fft.ifft2`.
pub fn ifft2(
    x: &Tensor,
    s: Option<[usize; 2]>,
    dim: Option<[isize; 2]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let ds = dim.unwrap_or([-2, -1]);
    ifftn(x, s.as_ref().map(|a| a.as_slice()), Some(&ds), norm)
}

/// 2D real-to-complex FFT (defaults to `dim = [-2, -1]`), matching `torch.fft.rfft2`.
pub fn rfft2(
    x: &Tensor,
    s: Option<[usize; 2]>,
    dim: Option<[isize; 2]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let ds = dim.unwrap_or([-2, -1]);
    rfftn(x, s.as_ref().map(|a| a.as_slice()), Some(&ds), norm)
}

/// 2D complex-to-real inverse FFT (defaults to `dim = [-2, -1]`), matching `torch.fft.irfft2`.
pub fn irfft2(
    x: &Tensor,
    s: Option<[usize; 2]>,
    dim: Option<[isize; 2]>,
    norm: FftNorm,
) -> FireResult<Tensor> {
    let ds = dim.unwrap_or([-2, -1]);
    irfftn(x, s.as_ref().map(|a| a.as_slice()), Some(&ds), norm)
}
