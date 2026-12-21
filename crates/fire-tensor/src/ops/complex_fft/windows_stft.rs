//! FFT frequency/shift utilities, standard spectral window generators, and differentiable
//! `stft` / `istft`.

use std::f64::consts::PI;
use std::sync::Arc;

use fire_backend::cpu::fft::{dispatch_overlap_add, FftNorm};
use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::complex_arith::{real, view_as_complex, view_as_real};
use super::fft_1d_nd::{fft, ifft, irfft, rfft};
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

/// Padding mode for centered STFT (`torch.stft(..., center=True, pad_mode=...)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum StftPadMode {
    #[default]
    Reflect,
    Constant,
    Replicate,
}

impl StftPadMode {
    /// Parses PyTorch pad mode names (`"reflect"`, `"constant"`, `"replicate"`).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.to_ascii_lowercase().as_str() {
            "reflect" => Ok(Self::Reflect),
            "constant" => Ok(Self::Constant),
            "replicate" => Ok(Self::Replicate),
            _ => Err(FireError::InvalidArgument(format!(
                "Invalid STFT pad_mode '{name}'; expected 'reflect', 'constant', or 'replicate'"
            ))),
        }
    }
}

/// Encodes a host `Vec<f64>` into a 1D tensor of `dtype` on `device` (supporting `Meta` cleanly).
fn f64_vec_to_1d_tensor(vals: &[f64], dtype: DType, device: Device) -> FireResult<Tensor> {
    let shape = Shape::try_new(&[vals.len()])?;
    let byte_len = checked_byte_len(vals.len(), dtype)?;
    if device == Device::Meta {
        let buf = StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?;
        return Ok(Tensor::from_storage_buffer(buf, shape, dtype));
    }
    let mut bytes = Vec::with_capacity(byte_len);
    for &v in vals {
        let (pat, width) = encode_scalar(v, dtype);
        bytes.extend_from_slice(&pat[..width]);
    }
    let buf = StorageBuffer::from_bytes(device, &bytes)?;
    Ok(Tensor::from_storage_buffer(buf, shape, dtype))
}

struct Frame1dBackward {
    input: SavedSlot<Tensor>,
    input_len: usize,
    hop: usize,
}

impl GradNode for Frame1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(overlap_add_1d(
            grad_output,
            self.hop,
            self.input_len,
        )?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct OverlapAddBackward {
    input: SavedSlot<Tensor>,
    n_frames: usize,
    n_fft: usize,
    hop: usize,
}

impl GradNode for OverlapAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(frame_1d_exact(
            grad_output,
            self.n_frames,
            self.n_fft,
            self.hop,
        )?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

fn fftshift_impl(x: &Tensor, dim: Option<&[isize]>, inverse: bool) -> FireResult<Tensor> {
    let resolved: Vec<usize> = match dim {
        None => (0..x.rank()).collect(),
        Some(ds) => {
            let mut out = Vec::with_capacity(ds.len());
            for &d in ds {
                out.push(x.shape().resolve_dim(d)?);
            }
            out
        }
    };
    if resolved.is_empty() {
        return Ok(x.clone());
    }
    let mut shifts = Vec::with_capacity(resolved.len());
    let mut dims_isize = Vec::with_capacity(resolved.len());
    for &d in &resolved {
        let half = (x.dims()[d] / 2) as isize;
        shifts.push(if inverse { -half } else { half });
        dims_isize.push(d as isize);
    }
    if x.dtype().is_complex() {
        let r = view_as_real(x)?;
        let rolled = r.roll(&shifts, Some(&dims_isize))?;
        view_as_complex(&rolled)
    } else {
        x.roll(&shifts, Some(&dims_isize))
    }
}

/// Reorders n-dimensional FFT data so negative frequencies precede positive frequencies,
/// matching `torch.fft.fftshift`.
pub fn fftshift(x: &Tensor, dim: Option<&[isize]>) -> FireResult<Tensor> {
    fftshift_impl(x, dim, false)
}

/// Inverse of [`fftshift`], matching `torch.fft.ifftshift`.
pub fn ifftshift(x: &Tensor, dim: Option<&[isize]>) -> FireResult<Tensor> {
    fftshift_impl(x, dim, true)
}

/// Computes discrete Fourier transform sample frequencies for signal length `n` and sample spacing `d`,
/// matching `torch.fft.fftfreq`. Rejects `n == 0` with `InvalidArgument`.
pub fn fftfreq(n: usize, d: f64, dtype: DType, device: Device) -> FireResult<Tensor> {
    if n == 0 {
        return Err(FireError::InvalidArgument(
            "fftfreq(): n must be > 0".into(),
        ));
    }
    if !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "fftfreq(): expected floating-point dtype, got {dtype}"
        )));
    }
    let scale = 1.0 / (d * (n as f64));
    let pos_len = n.div_ceil(2);
    let mut vals = Vec::with_capacity(n);
    for k in 0..pos_len {
        vals.push((k as f64) * scale);
    }
    for k in pos_len..n {
        vals.push(((k as isize - n as isize) as f64) * scale);
    }
    f64_vec_to_1d_tensor(&vals, dtype, device)
}

/// Computes one-sided real FFT sample frequencies for signal length `n` and sample spacing `d`,
/// matching `torch.fft.rfftfreq`. Rejects `n == 0` with `InvalidArgument`.
pub fn rfftfreq(n: usize, d: f64, dtype: DType, device: Device) -> FireResult<Tensor> {
    if n == 0 {
        return Err(FireError::InvalidArgument(
            "rfftfreq(): n must be > 0".into(),
        ));
    }
    if !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "rfftfreq(): expected floating-point dtype, got {dtype}"
        )));
    }
    let out_len = n / 2 + 1;
    let scale = 1.0 / (d * (n as f64));
    let mut vals = Vec::with_capacity(out_len);
    for k in 0..out_len {
        vals.push((k as f64) * scale);
    }
    f64_vec_to_1d_tensor(&vals, dtype, device)
}

fn validate_window_dtype(op: &str, dtype: DType) -> FireResult<()> {
    if !dtype.is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}(): expected floating-point dtype, got {dtype}"
        )));
    }
    Ok(())
}

/// Hann window function matching `torch.hann_window(n, periodic=periodic)`.
pub fn hann_window(n: usize, periodic: bool, dtype: DType, device: Device) -> FireResult<Tensor> {
    validate_window_dtype("hann_window", dtype)?;
    if n == 0 {
        return f64_vec_to_1d_tensor(&[], dtype, device);
    }
    if n == 1 {
        return f64_vec_to_1d_tensor(&[1.0], dtype, device);
    }
    let denom = if periodic { n as f64 } else { (n - 1) as f64 };
    let mut vals = Vec::with_capacity(n);
    for k in 0..n {
        vals.push(0.5 - 0.5 * (2.0 * PI * (k as f64) / denom).cos());
    }
    f64_vec_to_1d_tensor(&vals, dtype, device)
}

/// Generalized Hamming window function (`alpha - beta * cos(2*pi*k/denom)`),
/// matching `torch.hamming_window(n, periodic=periodic, alpha=alpha, beta=beta)`.
pub fn hamming_window(
    n: usize,
    periodic: bool,
    alpha: f64,
    beta: f64,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("hamming_window", dtype)?;
    if n == 0 {
        return f64_vec_to_1d_tensor(&[], dtype, device);
    }
    if n == 1 {
        return f64_vec_to_1d_tensor(&[1.0], dtype, device);
    }
    let denom = if periodic { n as f64 } else { (n - 1) as f64 };
    let mut vals = Vec::with_capacity(n);
    for k in 0..n {
        vals.push(alpha - beta * (2.0 * PI * (k as f64) / denom).cos());
    }
    f64_vec_to_1d_tensor(&vals, dtype, device)
}

/// Blackman window function (`0.42 - 0.5*cos(2*pi*k/denom) + 0.08*cos(4*pi*k/denom)`),
/// matching `torch.blackman_window(n, periodic=periodic)`.
pub fn blackman_window(
    n: usize,
    periodic: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("blackman_window", dtype)?;
    if n == 0 {
        return f64_vec_to_1d_tensor(&[], dtype, device);
    }
    if n == 1 {
        return f64_vec_to_1d_tensor(&[1.0], dtype, device);
    }
    let denom = if periodic { n as f64 } else { (n - 1) as f64 };
    let mut vals = Vec::with_capacity(n);
    for k in 0..n {
        let phase = 2.0 * PI * (k as f64) / denom;
        vals.push(0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos());
    }
    f64_vec_to_1d_tensor(&vals, dtype, device)
}

/// Bartlett triangular window function (`1 - |2*k/denom - 1|`),
/// matching `torch.bartlett_window(n, periodic=periodic)`.
pub fn bartlett_window(
    n: usize,
    periodic: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    validate_window_dtype("bartlett_window", dtype)?;
    if n == 0 {
        return f64_vec_to_1d_tensor(&[], dtype, device);
    }
    if n == 1 {
        return f64_vec_to_1d_tensor(&[1.0], dtype, device);
    }
    let denom = if periodic { n as f64 } else { (n - 1) as f64 };
    let mut vals = Vec::with_capacity(n);
    for k in 0..n {
        vals.push(1.0 - ((2.0 * (k as f64) / denom) - 1.0).abs());
    }
    f64_vec_to_1d_tensor(&vals, dtype, device)
}

/// Zero-copy strided 1D framing `[B, L] -> [B, n_frames, n_fft]` with exact overlap-add backward.
fn frame_1d_exact(sig: &Tensor, n_frames: usize, n_fft: usize, hop: usize) -> FireResult<Tensor> {
    let dims = sig.dims();
    if dims.len() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "frame_1d expects 2D [B, L] signal, got {}",
            sig.shape()
        )));
    }
    let (batch, seq_len) = (dims[0], dims[1]);
    if n_frames > 0 {
        let max_end = (n_frames - 1)
            .checked_mul(hop)
            .and_then(|v| v.checked_add(n_fft))
            .ok_or_else(|| FireError::InvalidArgument("frame_1d window bounds overflow".into()))?;
        if max_end > seq_len {
            return Err(FireError::InvalidArgument(format!(
                "frame_1d: required length {max_end} exceeds signal length {seq_len}"
            )));
        }
    }
    let s = sig.strides().as_slice();
    let hop_stride = hop
        .checked_mul(s[1])
        .ok_or_else(|| FireError::InvalidArgument("frame_1d hop stride overflow".into()))?;
    let frame_shape = Shape::try_new(&[batch, n_frames, n_fft])?;
    let frame_strides = Strides::new(&[s[0], hop_stride, s[1]]);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && sig.requires_grad() {
        Some(Arc::new(Frame1dBackward {
            input: SavedSlot::new(sig.clone()),
            input_len: seq_len,
            hop,
        }))
    } else {
        None
    };
    Ok(sig.make_view_tensor(frame_shape, frame_strides, sig.storage_offset(), grad_fn))
}

/// Differentiable overlap-add `[B, n_frames, n_fft] -> [B, out_len]` with zero CPU fallback on iGPU.
fn overlap_add_1d(frames: &Tensor, hop: usize, out_len: usize) -> FireResult<Tensor> {
    let dims = frames.dims();
    if dims.len() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "overlap_add_1d expects 3D [B, n_frames, n_fft], got {}",
            frames.shape()
        )));
    }
    let (n_frames, n_fft) = (dims[1], dims[2]);
    let (out_shape, buf) = frames.with_view(|vf| dispatch_overlap_add(vf, hop, out_len))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && frames.requires_grad() {
        Some(Arc::new(OverlapAddBackward {
            input: SavedSlot::new(frames.clone()),
            n_frames,
            n_fft,
            hop,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        out_shape,
        frames.dtype(),
        grad_fn,
    ))
}

/// Differentiably pads a 2D `[B, L]` real or complex signal on both sides by `pad` samples.
fn pad_signal_1d(sig: &Tensor, pad: usize, mode: StftPadMode) -> FireResult<Tensor> {
    if pad == 0 {
        return Ok(sig.clone());
    }
    if sig.dtype().is_complex() {
        let as_real = view_as_real(sig)?; // [B, L, 2]
        let seq_len = as_real.dims()[1];
        let padded = match mode {
            StftPadMode::Constant => {
                let p = isize::try_from(pad).map_err(|_| {
                    FireError::InvalidArgument("stft: pad size overflows isize".into())
                })?;
                as_real.pad(&[0, 0, p, p], 0.0)?
            }
            StftPadMode::Reflect => {
                if pad >= seq_len {
                    return Err(FireError::InvalidArgument(format!(
                        "stft: reflect pad ({pad}) must be < input length ({seq_len})"
                    )));
                }
                let left = as_real.narrow(1, 1, pad)?.flip(&[1])?;
                let right = as_real.narrow(1, seq_len - 1 - pad, pad)?.flip(&[1])?;
                Tensor::cat(&[&left, &as_real, &right], 1)?
            }
            StftPadMode::Replicate => {
                if seq_len == 0 {
                    return Err(FireError::InvalidArgument(
                        "stft: replicate pad requires non-empty signal".into(),
                    ));
                }
                let b = as_real.dims()[0];
                let left = as_real
                    .narrow(1, 0, 1)?
                    .expand(&[b, pad, 2])?
                    .contiguous()?;
                let right = as_real
                    .narrow(1, seq_len - 1, 1)?
                    .expand(&[b, pad, 2])?
                    .contiguous()?;
                Tensor::cat(&[&left, &as_real, &right], 1)?
            }
        };
        return view_as_complex(&padded);
    }

    let seq_len = sig.dims()[1];
    match mode {
        StftPadMode::Constant => {
            let p = isize::try_from(pad)
                .map_err(|_| FireError::InvalidArgument("stft: pad size overflows isize".into()))?;
            sig.pad(&[p, p], 0.0)
        }
        StftPadMode::Reflect => {
            if pad >= seq_len {
                return Err(FireError::InvalidArgument(format!(
                    "stft: reflect pad ({pad}) must be < input length ({seq_len})"
                )));
            }
            let left = sig.narrow(1, 1, pad)?.flip(&[1])?;
            let right = sig.narrow(1, seq_len - 1 - pad, pad)?.flip(&[1])?;
            Tensor::cat(&[&left, sig, &right], 1)
        }
        StftPadMode::Replicate => {
            if seq_len == 0 {
                return Err(FireError::InvalidArgument(
                    "stft: replicate pad requires non-empty signal".into(),
                ));
            }
            let b = sig.dims()[0];
            let left = sig.narrow(1, 0, 1)?.expand(&[b, pad])?.contiguous()?;
            let right = sig
                .narrow(1, seq_len - 1, 1)?
                .expand(&[b, pad])?
                .contiguous()?;
            Tensor::cat(&[&left, sig, &right], 1)
        }
    }
}

/// Validates and center-pads a 1D STFT/ISTFT window to length `n_fft`.
fn prepare_stft_window(
    window: Option<&Tensor>,
    win_len: usize,
    n_fft: usize,
    real_dtype: DType,
    device: Device,
    op_name: &str,
) -> FireResult<Tensor> {
    let base = match window {
        Some(w) => {
            if w.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "{op_name}: window device {} does not match input device {device}",
                    w.device()
                )));
            }
            if w.dims() != [win_len] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op_name}: window shape {} must be 1D with length win_length ({win_len})",
                    w.shape()
                )));
            }
            if w.dtype() != real_dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{op_name}: window dtype {} must match real dtype {real_dtype}",
                    w.dtype()
                )));
            }
            w.clone()
        }
        None => Tensor::ones(&[win_len], real_dtype, device)?,
    };
    if win_len == n_fft {
        return Ok(base);
    }
    let left = (n_fft - win_len) / 2;
    let right = n_fft - win_len - left;
    let l_i = isize::try_from(left)
        .map_err(|_| FireError::InvalidArgument(format!("{op_name}: window left pad overflow")))?;
    let r_i = isize::try_from(right)
        .map_err(|_| FireError::InvalidArgument(format!("{op_name}: window right pad overflow")))?;
    base.pad(&[l_i, r_i], 0.0)
}

/// Differentiable Short-Time Fourier Transform supporting 1D `[L]` and 2D `[B, L]` inputs,
/// matching `torch.stft`.
#[allow(clippy::too_many_arguments)]
pub fn stft(
    input: &Tensor,
    n_fft: usize,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: Option<&Tensor>,
    center: bool,
    pad_mode: StftPadMode,
    normalized: bool,
    onesided: Option<bool>,
    return_complex: bool,
) -> FireResult<Tensor> {
    if !matches!(
        input.dtype(),
        DType::F32 | DType::F64 | DType::Complex64 | DType::Complex128
    ) {
        return Err(FireError::DTypeMismatch(format!(
            "stft(): expected F32, F64, Complex64, or Complex128 input, got {}",
            input.dtype()
        )));
    }
    if n_fft == 0 {
        return Err(FireError::InvalidArgument(
            "stft(): n_fft must be > 0".into(),
        ));
    }
    let hop = hop_length.unwrap_or(n_fft / 4);
    if hop == 0 {
        return Err(FireError::InvalidArgument(
            "stft(): hop_length must be > 0".into(),
        ));
    }
    let win_len = win_length.unwrap_or(n_fft);
    if win_len == 0 || win_len > n_fft {
        return Err(FireError::InvalidArgument(format!(
            "stft(): expected 0 < win_length ({win_len}) <= n_fft ({n_fft})"
        )));
    }
    let is_complex_input = input.dtype().is_complex();
    let use_onesided = onesided.unwrap_or(!is_complex_input);
    if is_complex_input && use_onesided {
        return Err(FireError::InvalidArgument(
            "stft(): onesided=true is not supported for complex inputs".into(),
        ));
    }

    let (was_1d, mut sig) = match input.rank() {
        1 => (true, input.unsqueeze(0)?),
        2 => (false, input.clone()),
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "stft(): expected 1D [L] or 2D [B, L] input, got rank {r} ({})",
                input.shape()
            )));
        }
    };

    if center {
        sig = pad_signal_1d(&sig, n_fft / 2, pad_mode)?;
    }
    let padded_len = sig.dims()[1];
    if padded_len < n_fft {
        return Err(FireError::InvalidArgument(format!(
            "stft(): n_fft ({n_fft}) exceeds padded signal length ({padded_len})"
        )));
    }

    let n_frames = (padded_len - n_fft) / hop + 1;
    let frames = frame_1d_exact(&sig, n_frames, n_fft, hop)?;

    let windowed = if window.is_some() || win_len < n_fft {
        let win = prepare_stft_window(
            window,
            win_len,
            n_fft,
            input.dtype().real_dtype(),
            input.device(),
            "stft",
        )?;
        if is_complex_input {
            let frames_real = view_as_real(&frames)?;
            let w_bcast = win.reshape(&[1, 1, n_fft, 1])?;
            view_as_complex(&frames_real.mul(&w_bcast)?)?
        } else {
            let w_bcast = win.reshape(&[1, 1, n_fft])?;
            frames.mul(&w_bcast)?
        }
    } else {
        frames
    };

    let norm = if normalized {
        FftNorm::Ortho
    } else {
        FftNorm::Backward
    };
    let spec_btf = if use_onesided {
        rfft(&windowed, Some(n_fft), -1, norm)?
    } else {
        fft(&windowed, Some(n_fft), -1, norm)?
    };
    // Output shape: `[B, freq, n_frames]` (or `[freq, n_frames]` for 1D input).
    let mut out = spec_btf.transpose(1, 2)?;
    if was_1d {
        out = out.squeeze_dim(0)?;
    }
    if return_complex {
        Ok(out)
    } else {
        view_as_real(&out)
    }
}

/// Differentiable Inverse Short-Time Fourier Transform matching `torch.istft`.
///
/// Accepts complex `[freq, n_frames]` / `[B, freq, n_frames]` or real `[freq, n_frames, 2]` /
/// `[B, freq, n_frames, 2]` spectrograms and reconstructs a real time-domain signal.
#[allow(clippy::too_many_arguments)]
pub fn istft(
    input: &Tensor,
    n_fft: usize,
    hop_length: Option<usize>,
    win_length: Option<usize>,
    window: Option<&Tensor>,
    center: bool,
    normalized: bool,
    onesided: Option<bool>,
    length: Option<usize>,
) -> FireResult<Tensor> {
    if n_fft == 0 {
        return Err(FireError::InvalidArgument(
            "istft(): n_fft must be > 0".into(),
        ));
    }
    let hop = hop_length.unwrap_or(n_fft / 4);
    if hop == 0 {
        return Err(FireError::InvalidArgument(
            "istft(): hop_length must be > 0".into(),
        ));
    }
    let win_len = win_length.unwrap_or(n_fft);
    if win_len == 0 || win_len > n_fft {
        return Err(FireError::InvalidArgument(format!(
            "istft(): expected 0 < win_length ({win_len}) <= n_fft ({n_fft})"
        )));
    }

    // Normalize input into complex `[B, freq, n_frames]`.
    let spec_c = if input.dtype().is_complex() {
        input.clone()
    } else if matches!(input.dtype(), DType::F32 | DType::F64) {
        view_as_complex(input)?
    } else {
        return Err(FireError::DTypeMismatch(format!(
            "istft(): expected Complex64, Complex128, F32, or F64 input, got {}",
            input.dtype()
        )));
    };
    let (was_unbatched, spec_3d) = match spec_c.rank() {
        2 => (true, spec_c.unsqueeze(0)?),
        3 => (false, spec_c),
        r => {
            return Err(FireError::ShapeMismatch(format!(
                "istft(): expected 2D [F, T] or 3D [B, F, T] complex spectrogram, got rank {r} ({})",
                spec_c.shape()
            )));
        }
    };

    let freq = spec_3d.dims()[1];
    let n_frames = spec_3d.dims()[2];
    if n_frames == 0 {
        return Err(FireError::InvalidArgument(
            "istft(): spectrogram must have n_frames > 0".into(),
        ));
    }
    let onesided_freq = n_fft / 2 + 1;
    let use_onesided = match onesided {
        Some(true) => {
            if freq != onesided_freq {
                return Err(FireError::ShapeMismatch(format!(
                    "istft(): expected {onesided_freq} frequency bins for onesided=true with n_fft={n_fft}, got {freq}"
                )));
            }
            true
        }
        Some(false) => {
            if freq != n_fft {
                return Err(FireError::ShapeMismatch(format!(
                    "istft(): expected {n_fft} frequency bins for onesided=false with n_fft={n_fft}, got {freq}"
                )));
            }
            false
        }
        None => {
            if freq == onesided_freq {
                true
            } else if freq == n_fft {
                false
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "istft(): frequency bins ({freq}) must be n_fft/2+1 ({onesided_freq}) or n_fft ({n_fft})"
                )));
            }
        }
    };

    let real_dtype = spec_3d.dtype().real_dtype();
    let device = spec_3d.device();
    let norm = if normalized {
        FftNorm::Ortho
    } else {
        FftNorm::Backward
    };

    let spec_btf = spec_3d.transpose(1, 2)?;
    let frames = if use_onesided {
        irfft(&spec_btf, Some(n_fft), -1, norm)?
    } else {
        real(&ifft(&spec_btf, Some(n_fft), -1, norm)?)?
    };

    let win = prepare_stft_window(window, win_len, n_fft, real_dtype, device, "istft")?;
    let weighted = frames.mul(&win.reshape(&[1, 1, n_fft])?)?;

    let expected_signal_len = (n_frames - 1)
        .checked_mul(hop)
        .and_then(|v| v.checked_add(n_fft))
        .ok_or_else(|| FireError::InvalidArgument("istft(): output length overflow".into()))?;

    let y_full = overlap_add_1d(&weighted, hop, expected_signal_len)?;

    // Compute window-squared overlap-add envelope for NOLA normalization (differentiable wrt `window`).
    let w_sq = win.square()?;
    let w_sq_frames = w_sq
        .reshape(&[1, 1, n_fft])?
        .expand(&[1, n_frames, n_fft])?;
    let env_full = overlap_add_1d(&w_sq_frames, hop, expected_signal_len)?;

    let (start, out_len) = if center {
        let pad = n_fft / 2;
        match length {
            Some(target_len) => {
                let end = pad.checked_add(target_len).ok_or_else(|| {
                    FireError::InvalidArgument("istft(): start + length overflow".into())
                })?;
                if end > expected_signal_len {
                    return Err(FireError::InvalidArgument(format!(
                        "istft(): requested length {target_len} exceeds reconstructible length {}",
                        expected_signal_len.saturating_sub(pad)
                    )));
                }
                (pad, target_len)
            }
            None => {
                let trim = pad.checked_mul(2).ok_or_else(|| {
                    FireError::InvalidArgument("istft(): center trim overflow".into())
                })?;
                if trim > expected_signal_len {
                    return Err(FireError::InvalidArgument(format!(
                        "istft(): expected_signal_len ({expected_signal_len}) < 2 * (n_fft / 2) ({trim})"
                    )));
                }
                (pad, expected_signal_len - trim)
            }
        }
    } else {
        let target_len = length.unwrap_or(expected_signal_len);
        if target_len > expected_signal_len {
            return Err(FireError::InvalidArgument(format!(
                "istft(): requested length {target_len} exceeds expected_signal_len {expected_signal_len}"
            )));
        }
        (0, target_len)
    };

    let y_trim = y_full.narrow(1, start, out_len)?;
    let env_trim = env_full.narrow(1, start, out_len)?;

    if device != Device::Meta && out_len > 0 {
        let min_env = no_grad(|| -> FireResult<f64> {
            let (min_t, _) = env_trim.min_dim(1, false)?;
            Ok(f64::from(min_t.item_f32()?))
        })?;
        if !min_env.is_finite() || min_env <= 1e-11 {
            return Err(FireError::InvalidArgument(format!(
                "istft(): window overlap-add (NOLA) condition failed (min envelope = {min_env:e})"
            )));
        }
    }

    let mut out = if out_len == 0 {
        y_trim.contiguous()?
    } else {
        y_trim.div(&env_trim)?
    };
    if was_unbatched {
        out = out.squeeze_dim(0)?;
    }
    Ok(out)
}
