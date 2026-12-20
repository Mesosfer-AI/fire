//! Complex tensor operations (`Complex64` / `Complex128`), window functions, and differentiable
//! `fire.fft` (`fft`, `ifft`, `rfft`, `irfft`, `hfft`, `ihfft`, `fft2`, `ifft2`, `rfft2`,
//! `irfft2`, `fftn`, `ifftn`, `rfftn`, `irfftn`, `fftshift`, `ifftshift`, `fftfreq`, `rfftfreq`,
//! `stft`, `istft`) matching PyTorch 2.14.1 forward and Wirtinger autograd semantics.

use std::f64::consts::PI;
use std::sync::Arc;

pub use fire_backend::cpu::fft::FftNorm;
use fire_backend::cpu::fft::{
    dispatch_complex_abs_or_angle_bwd, dispatch_complex_binary, dispatch_complex_pack_or_polar,
    dispatch_complex_unary, dispatch_fft_1d, dispatch_irfft_1d, dispatch_overlap_add,
    dispatch_rfft_1d, dispatch_scale_rfft_bins, ComplexBinaryOp, ComplexUnaryOp,
};
use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::validate_same_device;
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

// ============================================================================
// Internal Helpers (Zero-Fallback Real/Complex Broadcast Reduction & Pad/Crop)
// ============================================================================

/// Reduces a broadcasted complex gradient tensor back to `target_shape` without CPU fallback on iGPU.
fn reduce_complex_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if !grad.dtype().is_complex() {
        return reduce_grad_to_shape(grad, target_shape);
    }
    let target_dims = target_shape.dims();
    if grad.rank() < target_dims.len() {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce complex gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }
    // Reinterpret complex `[...]` as real `[..., 2]`, reduce leading & broadcasted axes on the
    // real tensor natively (zero iGPU fallback + higher-order differentiable), then view back.
    let mut cur = view_as_real(grad)?;
    let target_real_rank = target_dims.len() + 1;
    while cur.rank() > target_real_rank {
        cur = cur.sum_dim(0, false)?;
    }
    for (dim, &target_size) in target_dims.iter().enumerate() {
        let cur_size = cur.dims()[dim];
        if target_size == 1 && cur_size != 1 {
            cur = cur.sum_dim(dim as isize, true)?;
        } else if target_size != cur_size {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce complex gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }
    view_as_complex(&cur)
}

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

/// Promotes a pair of tensors where at least one is complex to a common complex dtype (`Complex64` or `Complex128`).
fn promote_complex_pair(op: &str, a: &Tensor, b: &Tensor) -> FireResult<(Tensor, Tensor, DType)> {
    validate_same_device(op, a, b)?;
    if !a.dtype().is_complex() && !b.dtype().is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires at least one complex input, got {} and {}",
            a.dtype(),
            b.dtype()
        )));
    }
    let target = DType::promote(a.dtype(), b.dtype());
    if !target.is_complex() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: cannot promote {} and {} to a complex dtype",
            a.dtype(),
            b.dtype()
        )));
    }
    let convert = |t: &Tensor| -> FireResult<Tensor> {
        if t.dtype() == target {
            return Ok(t.clone());
        }
        let target_real = target.real_dtype();
        if t.dtype().is_complex() {
            let re = real(t)?.to_dtype(target_real)?;
            let im = imag(t)?.to_dtype(target_real)?;
            complex(&re, &im)
        } else if t.dtype().is_floating_point() {
            let re = if t.dtype() == target_real {
                t.clone()
            } else {
                t.to_dtype(target_real)?
            };
            let im = Tensor::zeros(re.dims(), target_real, re.device())?;
            complex(&re, &im)
        } else {
            Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported operand dtype {}",
                t.dtype()
            )))
        }
    };
    Ok((convert(a)?, convert(b)?, target))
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

// ============================================================================
// Autograd Backward Nodes (Every Node Uses SavedSlot + release_variables())
// ============================================================================

struct ComplexPackBackward {
    state: SavedSlot<(Tensor, Tensor)>,
}

impl GradNode for ComplexPackBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(r, i)| vec![r.clone(), i.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (re, im) = self.state.get()?;
        let gr = if re.requires_grad() {
            Some(real(grad_output)?)
        } else {
            None
        };
        let gi = if im.requires_grad() {
            Some(imag(grad_output)?)
        } else {
            None
        };
        Ok(vec![gr, gi])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct PolarBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
}

impl GradNode for PolarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(abs, ang, _, _)| vec![abs.clone(), ang.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (abs_orig, ang_orig, saved_abs, saved_ang) = self.state.get()?;
        let abs_val = saved_abs.check_and_get()?;
        let ang_val = saved_ang.check_and_get()?;
        let gr = real(grad_output)?;
        let gi = imag(grad_output)?;
        let cos_a = ang_val.cos()?;
        let sin_a = ang_val.sin()?;

        let g_abs = if abs_orig.requires_grad() {
            Some(gr.mul(&cos_a)?.add(&gi.mul(&sin_a)?)?)
        } else {
            None
        };
        let g_ang = if ang_orig.requires_grad() {
            Some(abs_val.mul(&gi.mul(&cos_a)?.sub(&gr.mul(&sin_a)?)?)?)
        } else {
            None
        };
        Ok(vec![g_abs, g_ang])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ViewAsRealBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ViewAsRealBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(view_as_complex(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ViewAsComplexBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ViewAsComplexBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(view_as_real(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct RealPartBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for RealPartBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let zeros = Tensor::zeros(
            grad_output.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        Ok(vec![Some(complex(grad_output, &zeros)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ImagPartBackward {
    input: SavedSlot<Tensor>,
    input_is_complex: bool,
}

impl GradNode for ImagPartBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let zeros = Tensor::zeros(
            grad_output.dims(),
            grad_output.dtype(),
            grad_output.device(),
        )?;
        if self.input_is_complex {
            Ok(vec![Some(complex(&zeros, grad_output)?)])
        } else {
            Ok(vec![Some(zeros)])
        }
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ConjBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ConjBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(conj(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ComplexNegBackward {
    input: SavedSlot<Tensor>,
}

impl GradNode for ComplexNegBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(complex_neg(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct ComplexAbsBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
}

impl GradNode for ComplexAbsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_saved, |vg, vx| {
                dispatch_complex_abs_or_angle_bwd(vg, vx, false)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))]);
        }
        // Higher-order differentiable path (`create_graph = true`).
        let r = complex_abs(x_saved)?;
        let is_zero = r.eq_scalar(0.0)?;
        let safe_r = r.masked_fill(&is_zero, 1.0)?;
        let scale = grad_output.div(&safe_r)?.masked_fill(&is_zero, 0.0)?;
        let gr = scale.mul(&real(x_saved)?)?;
        let gi = scale.mul(&imag(x_saved)?)?;
        Ok(vec![Some(complex(&gr, &gi)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AngleBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_is_complex: bool,
}

impl GradNode for AngleBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_x) = self.state.get()?;
        let x_saved = saved_x.check_and_get()?;
        if !self.input_is_complex {
            return Ok(vec![Some(Tensor::zeros(
                x_orig.dims(),
                x_orig.dtype(),
                x_orig.device(),
            )?)]);
        }
        if !is_grad_enabled() {
            let buf = Tensor::with_two_views(grad_output, x_saved, |vg, vx| {
                dispatch_complex_abs_or_angle_bwd(vg, vx, true)
            })?;
            return Ok(vec![Some(Tensor::from_storage_buffer(
                buf,
                x_orig.shape().clone(),
                x_orig.dtype(),
            ))]);
        }
        // Higher-order differentiable path (`create_graph = true`).
        let re = real(x_saved)?;
        let im = imag(x_saved)?;
        let r2 = re.square()?.add(&im.square()?)?;
        let is_zero = r2.eq_scalar(0.0)?;
        let safe_r2 = r2.masked_fill(&is_zero, 1.0)?;
        let scale = grad_output.div(&safe_r2)?.masked_fill(&is_zero, 0.0)?;
        let gr = scale.mul(&im)?.neg()?;
        let gi = scale.mul(&re)?;
        Ok(vec![Some(complex(&gr, &gi)?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexAddSubBackward {
    state: SavedSlot<(Tensor, Tensor)>,
    is_sub: bool,
}

impl GradNode for ComplexAddSubBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b) = self.state.get()?;
        let ga = if a.requires_grad() {
            Some(reduce_complex_grad_to_shape(grad_output, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let g = if self.is_sub {
                complex_neg(grad_output)?
            } else {
                grad_output.clone()
            };
            Some(reduce_complex_grad_to_shape(&g, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexMulBackward {
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
}

impl GradNode for ComplexMulBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved rhs in ComplexMulBackward".into())
                })?
                .check_and_get()?;
            let raw = complex_mul(grad_output, &conj(b_val)?)?;
            Some(reduce_complex_grad_to_shape(&raw, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved lhs in ComplexMulBackward".into())
                })?
                .check_and_get()?;
            let raw = complex_mul(grad_output, &conj(a_val)?)?;
            Some(reduce_complex_grad_to_shape(&raw, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ComplexDivBackward {
    state: SavedSlot<(Tensor, Tensor, Option<SavedTensor>, Option<SavedTensor>)>,
}

impl GradNode for ComplexDivBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a, b, saved_a, saved_b) = self.state.get()?;
        let ga = if a.requires_grad() {
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved rhs in ComplexDivBackward".into())
                })?
                .check_and_get()?;
            let raw = complex_div(grad_output, &conj(b_val)?)?;
            Some(reduce_complex_grad_to_shape(&raw, a.shape())?)
        } else {
            None
        };
        let gb = if b.requires_grad() {
            let a_val = saved_a
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved lhs in ComplexDivBackward".into())
                })?
                .check_and_get()?;
            let b_val = saved_b
                .as_ref()
                .ok_or_else(|| {
                    FireError::BackendError("Missing saved rhs in ComplexDivBackward".into())
                })?
                .check_and_get()?;
            // Equivalent to `-grad_out * conj(a / (b * b))` while avoiding `b * b` overflow.
            let g_over_conj_b = complex_div(grad_output, &conj(b_val)?)?;
            let conj_ratio = conj(&complex_div(a_val, b_val)?)?;
            let raw = complex_neg(&complex_mul(&g_over_conj_b, &conj_ratio)?)?;
            Some(reduce_complex_grad_to_shape(&raw, b.shape())?)
        } else {
            None
        };
        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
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

// ============================================================================
// 1. Complex Tensor Primitives
// ============================================================================

/// Constructs a complex tensor from matching-shape real and imaginary parts
/// (`F32 -> Complex64`, `F64 -> Complex128`), matching `torch.complex`.
pub fn complex(real: &Tensor, imag: &Tensor) -> FireResult<Tensor> {
    let (out_dtype, buf) = Tensor::with_two_views(real, imag, |vr, vi| {
        dispatch_complex_pack_or_polar(vr, vi, false)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (real.requires_grad() || imag.requires_grad()) {
            Some(Arc::new(ComplexPackBackward {
                state: SavedSlot::new((real.clone(), imag.clone())),
            }))
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        real.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Constructs a complex tensor from polar coordinates `abs * cos(angle) + i * abs * sin(angle)`
/// (`F32 -> Complex64`, `F64 -> Complex128`), matching `torch.polar`.
pub fn polar(abs: &Tensor, angle: &Tensor) -> FireResult<Tensor> {
    let (out_dtype, buf) = Tensor::with_two_views(abs, angle, |va, vang| {
        dispatch_complex_pack_or_polar(va, vang, true)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (abs.requires_grad() || angle.requires_grad()) {
            Some(Arc::new(PolarBackward {
                state: SavedSlot::new((
                    abs.clone(),
                    angle.clone(),
                    SavedTensor::save(abs)?,
                    SavedTensor::save(angle)?,
                )),
            }))
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        abs.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Zero-copy view of a complex tensor `[...]` (`Complex64`/`Complex128`) as a real tensor
/// `[..., 2]` (`F32`/`F64`), matching `torch.view_as_real`.
pub fn view_as_real(x: &Tensor) -> FireResult<Tensor> {
    let real_dtype = match x.dtype() {
        DType::Complex64 => DType::F32,
        DType::Complex128 => DType::F64,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "view_as_real() requires a complex tensor, got {other}"
            )));
        }
    };
    let mut new_dims = Vec::with_capacity(x.rank() + 1);
    new_dims.extend_from_slice(x.dims());
    new_dims.push(2);
    let new_shape = Shape::try_new(&new_dims)?;

    let mut new_strides = Vec::with_capacity(x.rank() + 1);
    for &s in x.strides().as_slice() {
        let doubled = s
            .checked_mul(2)
            .ok_or_else(|| FireError::OutOfBounds("view_as_real() stride overflow".into()))?;
        new_strides.push(doubled);
    }
    new_strides.push(1);
    let new_offset = x
        .storage_offset()
        .checked_mul(2)
        .ok_or_else(|| FireError::OutOfBounds("view_as_real() storage offset overflow".into()))?;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ViewAsRealBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(x.make_view_tensor_with_dtype(
        new_shape,
        Strides::new(&new_strides),
        new_offset,
        real_dtype,
        grad_fn,
    ))
}

/// Views a real tensor `[..., 2]` (`F32`/`F64`) as a complex tensor `[...]`
/// (`Complex64`/`Complex128`), rejecting last dim != 2 with `InvalidArgument`,
/// matching `torch.view_as_complex`.
pub fn view_as_complex(x: &Tensor) -> FireResult<Tensor> {
    let complex_dtype = match x.dtype() {
        DType::F32 => DType::Complex64,
        DType::F64 => DType::Complex128,
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "view_as_complex() requires F32 or F64 input, got {other}"
            )));
        }
    };
    let dims = x.dims();
    if dims.is_empty() || dims[dims.len() - 1] != 2 {
        return Err(FireError::InvalidArgument(format!(
            "view_as_complex() requires tensor with last dimension == 2, got shape {}",
            x.shape()
        )));
    }
    let out_shape = Shape::try_new(&dims[..dims.len() - 1])?;

    // Check if zero-copy reinterpretation is valid (`last_stride == 1`, even offset & leading strides).
    let strides = x.strides().as_slice();
    let zero_copy_ok = x.storage_offset().is_multiple_of(2)
        && strides[strides.len() - 1] == 1
        && strides[..strides.len() - 1]
            .iter()
            .all(|&s| s.is_multiple_of(2));

    let src = if zero_copy_ok {
        x.clone()
    } else {
        // Always allocate fresh contiguous storage when not zero-copy (`contiguous()` can return
        // `x.clone()` when `is_dense_packed()` is true with odd size-1 strides such as `[1, 2]`).
        no_grad(|| x.clone_tensor())?
    };
    let src_strides = src.strides().as_slice();
    let mut new_strides = Vec::with_capacity(out_shape.rank());
    for &s in &src_strides[..src_strides.len() - 1] {
        new_strides.push(s / 2);
    }
    let new_offset = src.storage_offset() / 2;

    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ViewAsComplexBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    if zero_copy_ok {
        Ok(x.make_view_tensor_with_dtype(
            out_shape,
            Strides::new(&new_strides),
            new_offset,
            complex_dtype,
            grad_fn,
        ))
    } else {
        let raw = Tensor::from_storage_with_meta(
            src.storage().clone(),
            out_shape,
            Strides::new(&new_strides),
            new_offset,
            complex_dtype,
        );
        if let Some(node) = grad_fn {
            Ok(raw.attach_grad_fn(node))
        } else {
            Ok(raw)
        }
    }
}

/// Returns the real part of a complex tensor, or a view/clone for real inputs.
pub fn real(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return Ok(x.clone());
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Real, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(RealPartBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Returns the imaginary part of a complex tensor, or a zeros tensor for real inputs.
pub fn imag(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        let raw = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
        if is_grad_enabled() && x.requires_grad() && x.dtype().supports_autograd() {
            return Ok(raw.attach_grad_fn(Arc::new(ImagPartBackward {
                input: SavedSlot::new(x.clone()),
                input_is_complex: false,
            })));
        }
        return Ok(raw);
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Imag, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ImagPartBackward {
            input: SavedSlot::new(x.clone()),
            input_is_complex: true,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise complex conjugate `(re, -im)` (identity for real inputs), matching `torch.conj`.
pub fn conj(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return Ok(x.clone());
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Conj, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ConjBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise negation `-x` for complex tensors (delegates to `x.neg()` for real floats).
pub fn complex_neg(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return x.neg();
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Neg, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ComplexNegBackward {
            input: SavedSlot::new(x.clone()),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise complex magnitude `hypot(re, im)` (delegates to `x.abs()` for real floats),
/// with exact Wirtinger backward `grad_x = complex(g * re / r, g * im / r)` (`0` at `r == 0`).
pub fn complex_abs(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        return x.abs();
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Abs, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(ComplexAbsBackward {
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

/// Elementwise phase angle `atan2(im, re)` in `[-pi, pi]`, with exact Wirtinger backward
/// `grad_x = complex(-g * im / r^2, g * re / r^2)` (`0` at `r == 0`).
pub fn angle(x: &Tensor) -> FireResult<Tensor> {
    if !x.dtype().is_complex() {
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "angle() requires floating-point or complex tensor, got {}",
                x.dtype()
            )));
        }
        let raw = no_grad(|| -> FireResult<Tensor> {
            let zeros = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
            zeros.atan2(x)
        })?;
        if is_grad_enabled() && x.requires_grad() {
            return Ok(raw.attach_grad_fn(Arc::new(AngleBackward {
                state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
                input_is_complex: false,
            })));
        }
        return Ok(raw);
    }
    let (out_dtype, buf) = x.with_view(|vx| dispatch_complex_unary(ComplexUnaryOp::Angle, vx))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(AngleBackward {
            state: SavedSlot::new((x.clone(), SavedTensor::save(x)?)),
            input_is_complex: true,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        buf,
        x.shape().clone(),
        out_dtype,
        grad_fn,
    ))
}

fn complex_binary_impl(
    a: &Tensor,
    b: &Tensor,
    op: ComplexBinaryOp,
    name: &str,
) -> FireResult<Tensor> {
    let (lhs, rhs, out_dtype) = promote_complex_pair(name, a, b)?;
    let out_shape = Shape::broadcast(lhs.shape(), rhs.shape())?;
    let buf = Tensor::with_two_views(&lhs, &rhs, |va, vb| {
        dispatch_complex_binary(op, va, vb, &out_shape)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (lhs.requires_grad() || rhs.requires_grad()) {
            match op {
                ComplexBinaryOp::Add => Some(Arc::new(ComplexAddSubBackward {
                    state: SavedSlot::new((lhs.clone(), rhs.clone())),
                    is_sub: false,
                })),
                ComplexBinaryOp::Sub => Some(Arc::new(ComplexAddSubBackward {
                    state: SavedSlot::new((lhs.clone(), rhs.clone())),
                    is_sub: true,
                })),
                ComplexBinaryOp::Mul => Some(Arc::new(ComplexMulBackward {
                    state: SavedSlot::new((
                        lhs.clone(),
                        rhs.clone(),
                        rhs.requires_grad()
                            .then(|| SavedTensor::save(&lhs))
                            .transpose()?,
                        lhs.requires_grad()
                            .then(|| SavedTensor::save(&rhs))
                            .transpose()?,
                    )),
                })),
                ComplexBinaryOp::Div => Some(Arc::new(ComplexDivBackward {
                    state: SavedSlot::new((
                        lhs.clone(),
                        rhs.clone(),
                        rhs.requires_grad()
                            .then(|| SavedTensor::save(&lhs))
                            .transpose()?,
                        (lhs.requires_grad() || rhs.requires_grad())
                            .then(|| SavedTensor::save(&rhs))
                            .transpose()?,
                    )),
                })),
            }
        } else {
            None
        };
    Ok(Tensor::from_buffer_with_grad(
        buf, out_shape, out_dtype, grad_fn,
    ))
}

/// Broadcasted complex addition `a + b` with exact Wirtinger autograd.
pub fn complex_add(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Add, "complex_add")
}

/// Broadcasted complex subtraction `a - b` with exact Wirtinger autograd.
pub fn complex_sub(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Sub, "complex_sub")
}

/// Broadcasted complex multiplication `a * b` with exact Wirtinger autograd
/// (`grad_a = grad_out * conj(b)`, `grad_b = grad_out * conj(a)`).
pub fn complex_mul(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Mul, "complex_mul")
}

/// Broadcasted complex division `a / b` with exact Wirtinger autograd
/// (`grad_a = grad_out / conj(b)`, `grad_b = -grad_out * conj(a / (b * b))`).
pub fn complex_div(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    complex_binary_impl(a, b, ComplexBinaryOp::Div, "complex_div")
}

// Inherent convenience methods on `Tensor`.
impl Tensor {
    /// Constructs a contiguous `Complex64` tensor from `(re, im)` `f32` pairs on `device`.
    pub fn from_c64(data: &[(f32, f32)], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.checked_numel()?;
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_c64: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, DType::Complex64)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &(re, im) in data {
                bytes.extend_from_slice(&re.to_le_bytes());
                bytes.extend_from_slice(&im.to_le_bytes());
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::Complex64))
    }

    /// Constructs a contiguous `Complex128` tensor from `(re, im)` `f64` pairs on `device`.
    pub fn from_c128(data: &[(f64, f64)], shape: &[usize], device: Device) -> FireResult<Self> {
        let shape_obj = Shape::try_new(shape)?;
        let numel = shape_obj.checked_numel()?;
        if data.len() != numel {
            return Err(FireError::ShapeMismatch(format!(
                "from_c128: expected {numel} elements for shape {shape_obj}, got {}",
                data.len()
            )));
        }
        let byte_len = checked_byte_len(numel, DType::Complex128)?;
        let buf = if device == Device::Meta {
            StorageBuffer::alloc_zeroed(Device::Meta, byte_len)?
        } else {
            let mut bytes = Vec::with_capacity(byte_len);
            for &(re, im) in data {
                bytes.extend_from_slice(&re.to_le_bytes());
                bytes.extend_from_slice(&im.to_le_bytes());
            }
            StorageBuffer::from_bytes(device, &bytes)?
        };
        Ok(Self::from_storage_buffer(buf, shape_obj, DType::Complex128))
    }

    /// Returns the real part of this tensor.
    pub fn real(&self) -> FireResult<Self> {
        real(self)
    }

    /// Returns the imaginary part of this tensor.
    pub fn imag(&self) -> FireResult<Self> {
        imag(self)
    }

    /// Returns the elementwise complex conjugate of this tensor.
    pub fn conj(&self) -> FireResult<Self> {
        conj(self)
    }

    /// Returns the elementwise phase angle `atan2(im, re)` of this tensor.
    pub fn angle(&self) -> FireResult<Self> {
        angle(self)
    }

    /// Returns the elementwise magnitude `hypot(re, im)` (or `|x|` for real inputs).
    pub fn complex_abs(&self) -> FireResult<Self> {
        complex_abs(self)
    }

    /// Zero-copy view of a complex tensor `[...]` as real `[..., 2]`.
    pub fn view_as_real(&self) -> FireResult<Self> {
        view_as_real(self)
    }

    /// Views a real tensor `[..., 2]` as complex `[...]`.
    pub fn view_as_complex(&self) -> FireResult<Self> {
        view_as_complex(self)
    }

    /// Copies logical complex elements (`Complex64` or `Complex128`) to a host `Vec<(f32, f32)>`.
    pub fn to_c64_vec(&self) -> FireResult<Vec<(f32, f32)>> {
        match self.dtype() {
            DType::Complex64 => {
                let bytes = self.to_bytes()?;
                let (chunks, _) = bytes.as_chunks::<8>();
                Ok(chunks
                    .iter()
                    .map(|c| {
                        (
                            f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                            f32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                        )
                    })
                    .collect())
            }
            DType::Complex128 => Ok(self
                .to_c128_vec()?
                .into_iter()
                .map(|(r, i)| (r as f32, i as f32))
                .collect()),
            other => Err(FireError::DTypeMismatch(format!(
                "to_c64_vec() requires Complex64 or Complex128 dtype, got {other}"
            ))),
        }
    }

    /// Copies logical complex elements (`Complex128` or `Complex64`) to a host `Vec<(f64, f64)>`.
    pub fn to_c128_vec(&self) -> FireResult<Vec<(f64, f64)>> {
        match self.dtype() {
            DType::Complex128 => {
                let bytes = self.to_bytes()?;
                let (chunks, _) = bytes.as_chunks::<16>();
                Ok(chunks
                    .iter()
                    .map(|c| {
                        (
                            f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]),
                            f64::from_le_bytes([
                                c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15],
                            ]),
                        )
                    })
                    .collect())
            }
            DType::Complex64 => Ok(self
                .to_c64_vec()?
                .into_iter()
                .map(|(r, i)| (f64::from(r), f64::from(i)))
                .collect()),
            other => Err(FireError::DTypeMismatch(format!(
                "to_c128_vec() requires Complex64 or Complex128 dtype, got {other}"
            ))),
        }
    }
}

// ============================================================================
// 2. 1D, 2D, and N-D Differentiable FFTs (`fire.fft`)
// ============================================================================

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

// ============================================================================
// 3. Shift, Frequency Grid, and Window Generators
// ============================================================================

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

// ============================================================================
// 4. Differentiable STFT & ISTFT
// ============================================================================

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

// ============================================================================
// Unit Tests (CPU, Exact PyTorch Parity, Finite-Difference Gradcheck & Live iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_f64_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            let diff = (a - b).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got {a:.12}, expected {b:.12} (diff={diff:.3e}, tol={tol:.3e})"
            );
        }
    }

    fn assert_c128_close(label: &str, got: &[(f64, f64)], expected: &[(f64, f64)], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&(ar, ai), &(br, bi))) in got.iter().zip(expected).enumerate() {
            let dr = (ar - br).abs();
            let di = (ai - bi).abs();
            assert!(
                dr <= tol && di <= tol,
                "{label}[{i}]: got ({ar:.12}, {ai:.12}), expected ({br:.12}, {bi:.12}) (diff=({dr:.3e}, {di:.3e}), tol={tol:.3e})"
            );
        }
    }

    /// Naive reference O(N^2) DFT in f64 for exact oracle verification of arbitrary lengths.
    fn reference_dft_1d(input: &[(f64, f64)], inverse: bool, norm: FftNorm) -> Vec<(f64, f64)> {
        let n = input.len();
        let sign = if inverse { 1.0 } else { -1.0 };
        let scale = norm.scale(n, inverse);
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let mut sum_r = 0.0;
            let mut sum_i = 0.0;
            for (j, &(xr, xi)) in input.iter().enumerate() {
                let angle = sign * 2.0 * PI * ((j * k) as f64) / (n as f64);
                let (s, c) = angle.sin_cos();
                sum_r += xr * c - xi * s;
                sum_i += xr * s + xi * c;
            }
            out.push((sum_r * scale, sum_i * scale));
        }
        out
    }

    #[test]
    fn complex_primitives_forward_and_wirtinger_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        };

        let re_a = Tensor::from_f64(&[1.2, -0.7, 0.5, 2.1], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let im_a = Tensor::from_f64(&[-0.4, 1.3, -1.1, 0.8], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let re_b = Tensor::from_f64(&[0.9, -1.5], &[1, 2], Device::Cpu)?.with_requires_grad(true);
        let im_b = Tensor::from_f64(&[0.6, 0.7], &[1, 2], Device::Cpu)?.with_requires_grad(true);

        // 1. complex, view_as_real, view_as_complex, conj, real, imag (each verified by gradcheck)
        gradcheck(
            |xs| {
                let z = complex(&xs[0], &xs[1])?;
                let c = conj(&z)?;
                let vr = view_as_real(&c)?;
                let vc = view_as_complex(&vr)?;
                real(&vc)
            },
            &[&re_a, &im_a],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let z = complex(&xs[0], &xs[1])?;
                let c = conj(&z)?;
                let vr = view_as_real(&c)?;
                let vc = view_as_complex(&vr)?;
                imag(&vc)
            },
            &[&re_a, &im_a],
            cfg,
        )?;

        // 2. polar(abs, angle)
        let abs_t =
            Tensor::from_f64(&[1.5, 2.3, 0.8, 3.1], &[4], Device::Cpu)?.with_requires_grad(true);
        let ang_t =
            Tensor::from_f64(&[0.3, -1.1, 2.2, -0.5], &[4], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| view_as_real(&polar(&xs[0], &xs[1])?),
            &[&abs_t, &ang_t],
            cfg,
        )?;

        // 3. complex_abs & angle (nonzero inputs + exact 0 gradient at origin)
        gradcheck(
            |xs| complex_abs(&complex(&xs[0], &xs[1])?),
            &[&re_a, &im_a],
            cfg,
        )?;
        gradcheck(|xs| angle(&complex(&xs[0], &xs[1])?), &[&re_a, &im_a], cfg)?;
        let z0 = Tensor::from_c128(&[(0.0, 0.0), (3.0, 4.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let a0 = complex_abs(&z0)?;
        assert_f64_close("abs_origin", &a0.to_f64_vec()?, &[0.0, 5.0], 1e-12);
        let g_abs0 = grad(&[&a0.sum_dims(&[], false)?], &[&z0], None, false, false)?[0]
            .clone()
            .expect("g_abs0");
        assert_c128_close(
            "abs_origin_grad",
            &g_abs0.to_c128_vec()?,
            &[(0.0, 0.0), (0.6, 0.8)],
            1e-12,
        );

        let z1 = Tensor::from_c128(&[(0.0, 0.0), (3.0, 4.0)], &[2], Device::Cpu)?
            .with_requires_grad(true);
        let ang1 = angle(&z1)?;
        let g_ang1 = grad(&[&ang1.sum_dims(&[], false)?], &[&z1], None, false, false)?[0]
            .clone()
            .expect("g_ang1");
        assert_c128_close(
            "angle_origin_grad",
            &g_ang1.to_c128_vec()?,
            &[(0.0, 0.0), (-4.0 / 25.0, 3.0 / 25.0)],
            1e-12,
        );

        // 4. complex_add, complex_sub, complex_mul, complex_div with broadcasting
        gradcheck(
            |xs| {
                let za = complex(&xs[0], &xs[1])?;
                let zb = complex(&xs[2], &xs[3])?;
                view_as_real(&complex_add(&za, &zb)?)
            },
            &[&re_a, &im_a, &re_b, &im_b],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let za = complex(&xs[0], &xs[1])?;
                let zb = complex(&xs[2], &xs[3])?;
                view_as_real(&complex_sub(&za, &zb)?)
            },
            &[&re_a, &im_a, &re_b, &im_b],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let za = complex(&xs[0], &xs[1])?;
                let zb = complex(&xs[2], &xs[3])?;
                view_as_real(&complex_mul(&za, &zb)?)
            },
            &[&re_a, &im_a, &re_b, &im_b],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let za = complex(&xs[0], &xs[1])?;
                let zb = complex(&xs[2], &xs[3])?;
                view_as_real(&complex_div(&za, &zb)?)
            },
            &[&re_a, &im_a, &re_b, &im_b],
            cfg,
        )?;

        // 5. Real inputs for real() and imag()
        let x_real = Tensor::from_f64(&[2.0, -3.5], &[2], Device::Cpu)?;
        assert_f64_close(
            "real(real)",
            &x_real.real()?.to_f64_vec()?,
            &[2.0, -3.5],
            1e-12,
        );
        assert_f64_close(
            "imag(real)",
            &x_real.imag()?.to_f64_vec()?,
            &[0.0, 0.0],
            1e-12,
        );

        // 6. view_as_complex rejects last dim != 2 with InvalidArgument
        let bad_shape = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?;
        assert!(matches!(
            view_as_complex(&bad_shape),
            Err(FireError::InvalidArgument(_))
        ));
        let scalar_real = Tensor::from_f32(&[1.0], &[], Device::Cpu)?;
        assert!(matches!(
            view_as_complex(&scalar_real),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn fft_ifft_rfft_irfft_pow2_and_prime_lengths_exact_oracle() -> FireResult<()> {
        for &n in &[1usize, 2, 4, 5, 6, 7, 8, 13, 15, 16] {
            let signal_c: Vec<(f64, f64)> = (0..n)
                .map(|k| {
                    let kf = k as f64;
                    ((kf * 0.73 + 0.2).sin(), (kf * 1.19 - 0.5).cos())
                })
                .collect();
            let signal_r: Vec<f64> = (0..n).map(|k| ((k as f64) * 0.61 + 0.3).sin()).collect();

            let x_c = Tensor::from_c128(&signal_c, &[n], Device::Cpu)?;
            let x_r = Tensor::from_f64(&signal_r, &[n], Device::Cpu)?;

            for &norm in &[FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
                let y = fft(&x_c, None, -1, norm)?;
                let expected_y = reference_dft_1d(&signal_c, false, norm);
                assert_c128_close(
                    &format!("fft n={n} {norm:?}"),
                    &y.to_c128_vec()?,
                    &expected_y,
                    1e-11,
                );

                let x_rec = ifft(&y, None, -1, norm)?;
                assert_c128_close(
                    &format!("ifft roundtrip n={n} {norm:?}"),
                    &x_rec.to_c128_vec()?,
                    &signal_c,
                    1e-11,
                );

                let yr = rfft(&x_r, None, -1, norm)?;
                assert_eq!(yr.dims(), &[n / 2 + 1]);
                let signal_r_as_c: Vec<(f64, f64)> = signal_r.iter().map(|&v| (v, 0.0)).collect();
                let expected_yr = &reference_dft_1d(&signal_r_as_c, false, norm)[..n / 2 + 1];
                assert_c128_close(
                    &format!("rfft n={n} {norm:?}"),
                    &yr.to_c128_vec()?,
                    expected_yr,
                    1e-11,
                );

                let xr_rec = irfft(&yr, Some(n), -1, norm)?;
                assert_f64_close(
                    &format!("irfft roundtrip n={n} {norm:?}"),
                    &xr_rec.to_f64_vec()?,
                    &signal_r,
                    1e-11,
                );

                // hfft / ihfft roundtrip
                let h_spec = ihfft(&x_r, Some(n), -1, norm)?;
                let h_rec = hfft(&h_spec, Some(n), -1, norm)?;
                assert_f64_close(
                    &format!("hfft/ihfft n={n} {norm:?}"),
                    &h_rec.to_f64_vec()?,
                    &signal_r,
                    1e-11,
                );
            }
        }
        Ok(())
    }

    #[test]
    fn rfft_backward_exact_pytorch_vector_and_full_fft_gradchecks() -> FireResult<()> {
        // Exact PyTorch reference vector:
        // x = [1, 2, 3, 4], gy = [1 + 0.5j, 2 - 1j, 3 + 0.25j] => grad_x == [6.0, -1.0, 2.0, -3.0].
        let x =
            Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let y = rfft(&x, None, -1, FftNorm::Backward)?;
        let gy = Tensor::from_c128(&[(1.0, 0.5), (2.0, -1.0), (3.0, 0.25)], &[3], Device::Cpu)?;
        let gx = grad(&[&y], &[&x], Some(&[gy]), false, false)?[0]
            .clone()
            .expect("grad_x");
        assert_f64_close(
            "rfft exact PyTorch backward",
            &gx.to_f64_vec()?,
            &[6.0, -1.0, 2.0, -3.0],
            1e-12,
        );

        let cfg = GradcheckConfig {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        };

        // Finite-difference gradcheck for fft, ifft, rfft, irfft, hfft, ihfft on prime & pow2 lengths
        // including zero-padding (n > L), truncation (n < L), and dim=0 across all 3 norms!
        for &(in_len, opt_n) in &[
            (4, None),
            (5, None),
            (6, None),
            (7, None),
            (5, Some(8)),
            (7, Some(4)),
        ] {
            let re_vals: Vec<f64> = (0..2 * in_len)
                .map(|i| ((i as f64) * 0.43 + 0.1).sin())
                .collect();
            let im_vals: Vec<f64> = (0..2 * in_len)
                .map(|i| ((i as f64) * 0.71 - 0.3).cos())
                .collect();
            let re =
                Tensor::from_f64(&re_vals, &[2, in_len], Device::Cpu)?.with_requires_grad(true);
            let im =
                Tensor::from_f64(&im_vals, &[2, in_len], Device::Cpu)?.with_requires_grad(true);

            for &norm in &[FftNorm::Backward, FftNorm::Ortho, FftNorm::Forward] {
                gradcheck(
                    |xs| view_as_real(&fft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm)?),
                    &[&re, &im],
                    cfg,
                )?;
                gradcheck(
                    |xs| view_as_real(&ifft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm)?),
                    &[&re, &im],
                    cfg,
                )?;
                gradcheck(
                    |xs| view_as_real(&rfft(&xs[0], opt_n, -1, norm)?),
                    &[&re],
                    cfg,
                )?;
                gradcheck(
                    |xs| irfft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm),
                    &[&re, &im],
                    cfg,
                )?;
                gradcheck(
                    |xs| hfft(&complex(&xs[0], &xs[1])?, opt_n, -1, norm),
                    &[&re, &im],
                    cfg,
                )?;
                gradcheck(
                    |xs| view_as_real(&ihfft(&xs[0], opt_n, -1, norm)?),
                    &[&re],
                    cfg,
                )?;
            }
        }

        // Non-last dimension (dim = 0) and 3D fftn / ifftn / rfftn / irfftn gradchecks
        let re_dim0 = Tensor::from_f64(
            &(0..15)
                .map(|i| ((i as f64) * 0.29 + 0.1).sin())
                .collect::<Vec<_>>(),
            &[5, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| view_as_real(&rfft(&xs[0], None, 0, FftNorm::Ortho)?),
            &[&re_dim0],
            cfg,
        )?;
        let re3 = Tensor::from_f64(
            &(0..24)
                .map(|i| ((i as f64) * 0.19 - 0.4).cos())
                .collect::<Vec<_>>(),
            &[2, 3, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let r3 = rfftn(&xs[0], None, None, FftNorm::Ortho)?;
                irfftn(&r3, Some(&[2, 3, 4]), None, FftNorm::Ortho)
            },
            &[&re3],
            cfg,
        )?;

        // 2D & N-D FFT + shift gradchecks
        let re2 = Tensor::from_f64(
            &(0..15)
                .map(|i| ((i as f64) * 0.37).sin())
                .collect::<Vec<_>>(),
            &[3, 5],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let im2 = Tensor::from_f64(
            &(0..15)
                .map(|i| ((i as f64) * 0.59).cos())
                .collect::<Vec<_>>(),
            &[3, 5],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                let z = complex(&xs[0], &xs[1])?;
                let f = fft2(&z, None, None, FftNorm::Ortho)?;
                let shifted = fftshift(&f, None)?;
                let unshifted = ifftshift(&shifted, None)?;
                view_as_real(&ifft2(&unshifted, None, None, FftNorm::Ortho)?)
            },
            &[&re2, &im2],
            cfg,
        )?;
        gradcheck(
            |xs| {
                let r2 = rfft2(&xs[0], Some([4, 7]), None, FftNorm::Backward)?;
                irfft2(&r2, Some([4, 7]), None, FftNorm::Backward)
            },
            &[&re2],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn windows_fftfreq_and_fftshift_exact_pytorch_parity() -> FireResult<()> {
        // Periodic vs symmetric windows
        assert_f64_close(
            "hann periodic=true n=4",
            &hann_window(4, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.5, 1.0, 0.5],
            1e-12,
        );
        assert_f64_close(
            "hann periodic=false n=4",
            &hann_window(4, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.75, 0.75, 0.0],
            1e-12,
        );
        assert_f64_close(
            "hann n=1",
            &hann_window(1, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[1.0],
            1e-12,
        );
        assert_eq!(hann_window(0, true, DType::F64, Device::Cpu)?.numel(), 0);

        assert_f64_close(
            "hamming periodic=true n=4",
            &hamming_window(4, true, 0.54, 0.46, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.08, 0.54, 1.0, 0.54],
            1e-12,
        );
        assert_f64_close(
            "blackman periodic=false n=5",
            &blackman_window(5, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.34, 1.0, 0.34, 0.0],
            1e-12,
        );
        assert_f64_close(
            "bartlett periodic=false n=4",
            &bartlett_window(4, false, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 2.0 / 3.0, 2.0 / 3.0, 0.0],
            1e-12,
        );
        assert_f64_close(
            "bartlett periodic=true n=4",
            &bartlett_window(4, true, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.5, 1.0, 0.5],
            1e-12,
        );

        // fftfreq & rfftfreq
        assert_f64_close(
            "fftfreq n=4",
            &fftfreq(4, 1.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.25, -0.5, -0.25],
            1e-12,
        );
        assert_f64_close(
            "fftfreq n=5",
            &fftfreq(5, 0.5, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.4, 0.8, -0.8, -0.4],
            1e-12,
        );
        assert_f64_close(
            "rfftfreq n=5",
            &rfftfreq(5, 1.0, DType::F64, Device::Cpu)?.to_f64_vec()?,
            &[0.0, 0.2, 0.4],
            1e-12,
        );
        assert!(matches!(
            fftfreq(0, 1.0, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            rfftfreq(0, 1.0, DType::F32, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));

        // fftshift / ifftshift on odd & even lengths
        let odd = Tensor::from_f64(&[0.0, 1.0, 2.0, -2.0, -1.0], &[5], Device::Cpu)?;
        let sh = fftshift(&odd, None)?;
        assert_f64_close(
            "fftshift odd",
            &sh.to_f64_vec()?,
            &[-2.0, -1.0, 0.0, 1.0, 2.0],
            1e-12,
        );
        assert_f64_close(
            "ifftshift odd",
            &ifftshift(&sh, None)?.to_f64_vec()?,
            &[0.0, 1.0, 2.0, -2.0, -1.0],
            1e-12,
        );
        Ok(())
    }

    #[test]
    fn stft_istft_roundtrip_and_differentiable_gradcheck() -> FireResult<()> {
        let len = 32usize;
        let sig_1d: Vec<f64> = (0..len)
            .map(|i| ((i as f64) * 0.27).sin() + 0.5 * ((i as f64) * 0.83).cos())
            .collect();
        let x1 = Tensor::from_f64(&sig_1d, &[len], Device::Cpu)?.with_requires_grad(true);
        let win = hann_window(8, true, DType::F64, Device::Cpu)?;

        // 1D centered STFT -> ISTFT exact reconstruction
        let spec = stft(
            &x1,
            8,
            Some(2),
            Some(8),
            Some(&win),
            true,
            StftPadMode::Reflect,
            false,
            Some(true),
            true,
        )?;
        assert_eq!(spec.dims(), &[5, 17]);
        assert_eq!(spec.dtype(), DType::Complex128);

        let rec = istft(
            &spec,
            8,
            Some(2),
            Some(8),
            Some(&win),
            true,
            false,
            Some(true),
            Some(len),
        )?;
        assert_eq!(rec.dims(), &[len]);
        assert_f64_close("1D stft->istft", &rec.to_f64_vec()?, &sig_1d, 1e-11);

        // 2D batched [B, L] with return_complex = false and non-power-of-2 n_fft = 6
        let sig_2d: Vec<f64> = (0..2 * 18)
            .map(|i| ((i as f64) * 0.41 - 0.2).sin())
            .collect();
        let x2 = Tensor::from_f64(&sig_2d, &[2, 18], Device::Cpu)?.with_requires_grad(true);
        let win6 = hann_window(6, true, DType::F64, Device::Cpu)?;
        let spec2 = stft(
            &x2,
            6,
            Some(2),
            Some(6),
            Some(&win6),
            true,
            StftPadMode::Reflect,
            true,
            Some(true),
            false,
        )?;
        assert_eq!(spec2.dims(), &[2, 4, 10, 2]);
        assert_eq!(spec2.dtype(), DType::F64);
        let rec2 = istft(
            &spec2,
            6,
            Some(2),
            Some(6),
            Some(&win6),
            true,
            true,
            Some(true),
            Some(18),
        )?;
        assert_f64_close(
            "2D stft->istft prime n_fft=6",
            &rec2.to_f64_vec()?,
            &sig_2d,
            1e-11,
        );

        // Finite-difference gradcheck through STFT (reflect pad + framing + window + rfft) and ISTFT
        let cfg = GradcheckConfig {
            eps: 1e-6,
            atol: 1e-5,
            rtol: 1e-3,
        };
        let x_gc = Tensor::from_f64(&sig_1d[..14], &[14], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |xs| {
                stft(
                    &xs[0],
                    6,
                    Some(2),
                    Some(6),
                    Some(&win6),
                    true,
                    StftPadMode::Reflect,
                    true,
                    Some(true),
                    false,
                )
            },
            &[&x_gc],
            cfg,
        )?;
        let spec_gc = no_grad(|| {
            stft(
                &x_gc,
                6,
                Some(2),
                Some(6),
                Some(&win6),
                true,
                StftPadMode::Reflect,
                true,
                Some(true),
                false,
            )
        })?
        .with_requires_grad(true);
        gradcheck(
            |xs| {
                istft(
                    &xs[0],
                    6,
                    Some(2),
                    Some(6),
                    Some(&win6),
                    true,
                    true,
                    Some(true),
                    Some(14),
                )
            },
            &[&spec_gc],
            cfg,
        )?;
        Ok(())
    }

    #[test]
    fn meta_device_and_saved_slot_release_semantics() -> FireResult<()> {
        let dev = Device::Meta;
        let r_m = Tensor::zeros(&[2, 5], DType::F32, dev)?;
        let i_m = Tensor::zeros(&[2, 5], DType::F32, dev)?;
        let z_m = complex(&r_m, &i_m)?;
        assert_eq!(z_m.dtype(), DType::Complex64);
        assert_eq!(z_m.dims(), &[2, 5]);
        assert_eq!(view_as_real(&z_m)?.dims(), &[2, 5, 2]);
        assert_eq!(fft(&z_m, Some(7), -1, FftNorm::Ortho)?.dims(), &[2, 7]);
        assert_eq!(rfft(&r_m, Some(6), -1, FftNorm::Backward)?.dims(), &[2, 4]);
        assert_eq!(
            irfft(
                &rfft(&r_m, Some(6), -1, FftNorm::Backward)?,
                Some(6),
                -1,
                FftNorm::Backward
            )?
            .dims(),
            &[2, 6]
        );
        let win_m = hann_window(4, true, DType::F32, dev)?;
        let sig_m = Tensor::zeros(&[2, 12], DType::F32, dev)?;
        let stft_m = stft(
            &sig_m,
            4,
            Some(2),
            Some(4),
            Some(&win_m),
            true,
            StftPadMode::Reflect,
            false,
            Some(true),
            true,
        )?;
        assert_eq!(stft_m.dims(), &[2, 3, 7]);
        let rec_m = istft(
            &stft_m,
            4,
            Some(2),
            Some(4),
            Some(&win_m),
            true,
            false,
            Some(true),
            Some(12),
        )?;
        assert_eq!(rec_m.dims(), &[2, 12]);

        // Verify SavedSlot releases variables when retain_graph=false (second backward errors).
        let x =
            Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let y = complex_abs(&rfft(&x, None, -1, FftNorm::Ortho)?)?.sum_dims(&[], false)?;
        y.backward()?;
        assert!(y.backward().is_err());
        Ok(())
    }

    #[test]
    fn igpu_complex64_pointwise_and_fft_zero_cpu_fallback() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let dev = Device::Igpu;

        let re_a_cpu =
            Tensor::from_f32(&[1.5, -2.0, 0.5, 3.0, -1.0, 2.5, 0.25], &[7], Device::Cpu)?;
        let im_a_cpu = Tensor::from_f32(
            &[-0.5, 1.0, 2.0, -1.5, 0.75, -0.25, 1.25],
            &[7],
            Device::Cpu,
        )?;
        let re_b_cpu =
            Tensor::from_f32(&[0.5, 1.5, -1.0, 2.0, 0.5, -1.25, 0.75], &[7], Device::Cpu)?;
        let im_b_cpu =
            Tensor::from_f32(&[1.0, -0.5, 0.25, 0.5, -1.5, 0.5, -0.5], &[7], Device::Cpu)?;

        let re_a = re_a_cpu.to_device(dev)?.with_requires_grad(true);
        let im_a = im_a_cpu.to_device(dev)?.with_requires_grad(true);
        let re_b = re_b_cpu.to_device(dev)?.with_requires_grad(true);
        let im_b = im_b_cpu.to_device(dev)?.with_requires_grad(true);

        let before = fire_backend::execution_stats();

        // Pointwise Complex64 ops + Wirtinger backward on iGPU
        let prod = complex_mul(&complex(&re_a, &im_a)?, &complex(&re_b, &im_b)?)?;
        let sum_ab = complex_add(&prod, &complex(&re_b, &im_b)?)?;
        let diff_ab = complex_sub(&sum_ab, &complex(&re_a, &im_a)?)?;
        let quot = complex_div(&diff_ab, &complex(&re_b, &im_b)?)?;
        let c_conj = conj(&quot)?;
        let mag = complex_abs(&c_conj)?;
        let ang = angle(&complex(&re_a, &im_a)?)?;
        let pol = polar(&mag, &ang)?;
        let loss_pt = view_as_real(&pol)?.sum_dims(&[], false)?;
        let _grads_pt = grad(
            &[&loss_pt],
            &[&re_a, &im_a, &re_b, &im_b],
            None,
            false,
            false,
        )?;

        // Power-of-2 (N=8) & Prime-length (N=3, 5, 6, 7) fft/ifft/rfft/irfft + dim=0 on iGPU
        let x_pow2_cpu = Tensor::from_f32(
            &[1.0, -2.0, 3.0, 0.5, -1.5, 2.0, -0.5, 4.0],
            &[8],
            Device::Cpu,
        )?;
        let x_pow2 = x_pow2_cpu.to_device(dev)?.with_requires_grad(true);
        let y_r8 = rfft(&x_pow2, None, -1, FftNorm::Ortho)?;
        let x_r8 = irfft(&y_r8, Some(8), -1, FftNorm::Ortho)?;
        let _g_r8 = grad(
            &[&x_r8.sum_dims(&[], false)?],
            &[&x_pow2],
            None,
            false,
            false,
        )?;

        let y_f7 = fft(&complex(&re_a, &im_a)?, None, -1, FftNorm::Backward)?;
        let y_i7 = ifft(&y_f7, None, -1, FftNorm::Backward)?;
        let y_f3 = fft(&complex(&re_a, &im_a)?, Some(3), -1, FftNorm::Ortho)?; // odd log2(m=8)=3 Bluestein path
        let y_f5 = fft(&complex(&re_a, &im_a)?, Some(5), -1, FftNorm::Forward)?;
        let y_r7 = rfft(&re_a, None, -1, FftNorm::Backward)?;
        let x_ir7 = irfft(&y_r7, Some(7), -1, FftNorm::Backward)?;
        let _g_f7 = grad(
            &[&real(&y_i7)?.sum_dims(&[], false)?],
            &[&re_a, &im_a],
            None,
            false,
            false,
        )?;
        let _g_f5 = grad(
            &[&complex_abs(&y_f5)?.sum_dims(&[], false)?],
            &[&re_a, &im_a],
            None,
            false,
            false,
        )?;
        let _g_r7 = grad(
            &[&x_ir7.sum_dims(&[], false)?],
            &[&re_a],
            None,
            false,
            false,
        )?;

        // 2D non-last-dim (dim = 0) FFT on iGPU
        let mat_cpu = Tensor::from_f32(
            &(0..15)
                .map(|i| ((i as f32) * 0.4).sin())
                .collect::<Vec<_>>(),
            &[5, 3],
            Device::Cpu,
        )?;
        let mat_gpu = mat_cpu.to_device(dev)?;
        let mat_f0_gpu = rfft(&mat_gpu, None, 0, FftNorm::Ortho)?;

        // STFT / ISTFT on iGPU
        let win = hann_window(8, true, DType::F32, dev)?;
        let sig_gpu = Tensor::from_f32(
            &(0..24)
                .map(|i| ((i as f32) * 0.3).sin())
                .collect::<Vec<_>>(),
            &[24],
            dev,
        )?
        .with_requires_grad(true);
        let stft_gpu = stft(
            &sig_gpu,
            8,
            Some(2),
            Some(8),
            Some(&win),
            true,
            StftPadMode::Reflect,
            false,
            Some(true),
            true,
        )?;
        let rec_gpu = istft(
            &stft_gpu,
            8,
            Some(2),
            Some(8),
            Some(&win),
            true,
            false,
            Some(true),
            Some(24),
        )?;

        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "Expected zero CPU fallbacks on Device::Igpu for Complex64 ops, FFT, and STFT/ISTFT"
        );
        assert!(
            after.igpu_ops > before.igpu_ops,
            "Expected native OpenCL iGPU kernel launches"
        );

        // Verify numerical parity between CPU and iGPU across pow2, prime (N=3, 5, 7), dim=0, and STFT!
        let z_cpu = complex(&re_a_cpu, &im_a_cpu)?;
        let y_f7_cpu = fft(&z_cpu, None, -1, FftNorm::Backward)?;
        let y_f3_cpu = fft(&z_cpu, Some(3), -1, FftNorm::Ortho)?;
        let mat_f0_cpu = rfft(&mat_cpu, None, 0, FftNorm::Ortho)?;
        assert_c128_close(
            "iGPU vs CPU fft N=7",
            &y_f7.to_c128_vec()?,
            &y_f7_cpu.to_c128_vec()?,
            1e-4,
        );
        assert_c128_close(
            "iGPU vs CPU fft N=3",
            &y_f3.to_c128_vec()?,
            &y_f3_cpu.to_c128_vec()?,
            1e-4,
        );
        assert_c128_close(
            "iGPU vs CPU rfft dim=0 N=5",
            &mat_f0_gpu.to_c128_vec()?,
            &mat_f0_cpu.to_c128_vec()?,
            1e-4,
        );
        assert_c128_close(
            "iGPU ifft(fft) N=7 roundtrip",
            &y_i7.to_c128_vec()?,
            &z_cpu.to_c128_vec()?,
            1e-4,
        );
        assert_f64_close(
            "iGPU irfft(rfft) N=7 roundtrip",
            &x_ir7.to_f64_vec()?,
            &re_a_cpu.to_f64_vec()?,
            1e-4,
        );
        assert_f64_close(
            "iGPU irfft(rfft) N=8 roundtrip",
            &x_r8.to_f64_vec()?,
            &x_pow2_cpu.to_f64_vec()?,
            1e-4,
        );
        assert_f64_close(
            "iGPU stft->istft roundtrip",
            &rec_gpu.to_f64_vec()?,
            &(0..24)
                .map(|i| f64::from(((i as f32) * 0.3).sin()))
                .collect::<Vec<_>>(),
            1e-4,
        );
        Ok(())
    }

    #[test]
    fn istft_window_gradcheck_f64() -> FireResult<()> {
        let n_fft = 8usize;
        let hop = 2usize;
        let n_frames = 5usize;
        let freq = n_fft / 2 + 1;
        let spec_re = Tensor::from_f64(
            &(0..(2 * freq * n_frames))
                .map(|i| ((i as f64) * 0.37 + 0.1).sin())
                .collect::<Vec<_>>(),
            &[2, freq, n_frames],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let spec_im = Tensor::from_f64(
            &(0..(2 * freq * n_frames))
                .map(|i| ((i as f64) * 0.29 - 0.2).cos())
                .collect::<Vec<_>>(),
            &[2, freq, n_frames],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        // Non-uniform positive window so both numerator (`frames * win`) and denominator (`env_trim`)
        // contribute non-zero gradients wrt `window` while satisfying NOLA under finite perturbations.
        let win = Tensor::from_f64(
            &[0.35, 0.55, 0.85, 1.05, 1.15, 0.95, 0.65, 0.45],
            &[n_fft],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let cfg = GradcheckConfig::default();
        for center in [true, false] {
            gradcheck(
                |xs| {
                    let spec = complex(&xs[0], &xs[1])?;
                    istft(
                        &spec,
                        n_fft,
                        Some(hop),
                        Some(n_fft),
                        Some(&xs[2]),
                        center,
                        false,
                        Some(true),
                        None,
                    )
                },
                &[&spec_re, &spec_im, &win],
                cfg,
            )?;
        }
        Ok(())
    }
}
