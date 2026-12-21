//! Complex arithmetic, deterministic overlap-add, and arbitrary-length Cooley-Tukey / Bluestein
//! FFT kernels on CPU with unified CPU / OpenCL iGPU / Meta backend dispatchers.

mod complex_ops;
mod fft_kernels;
#[cfg(test)]
mod tests;

pub use complex_ops::{
    dispatch_complex_abs_or_angle_bwd, dispatch_complex_binary, dispatch_complex_pack_or_polar,
    dispatch_complex_unary, dispatch_overlap_add, dispatch_scale_rfft_bins,
    run_complex_abs_or_angle_bwd_cpu, run_complex_binary_cpu, run_complex_pack_or_polar_cpu,
    run_complex_unary_cpu, run_overlap_add_cpu, run_scale_rfft_bins_cpu,
};
pub use fft_kernels::{dispatch_fft_1d, dispatch_irfft_1d, dispatch_rfft_1d};

use fire_types::{DType, FireError, FireResult};

use crate::cpu::read_f64_at;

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

#[inline]
fn cmul_f64(ar: f64, ai: f64, br: f64, bi: f64) -> (f64, f64) {
    (ar * br - ai * bi, ar * bi + ai * br)
}
