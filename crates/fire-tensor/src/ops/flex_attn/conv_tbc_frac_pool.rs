//! Time-Batch-Channel 1D convolution (`conv_tbc`) and 2D/3D fractional max pooling with indices.

use std::sync::Arc;

use fire_backend::dispatch_flex_sparse::{self, conv_tbc_output_shape};
use fire_types::{DType, Device, FireError, FireResult, Generator, Shape};

use super::threshold_rrelu_samplers::{f64_vec_to_tensor, with_opt_generator};
use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

#[inline]
fn uniform_01_for_dtype(rng: &mut Generator, dtype: DType) -> f64 {
    let u = rng.next_u64();
    match dtype {
        DType::F64 => ((u >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
        DType::F32 => ((u >> 40) as f64) * (1.0 / ((1u64 << 24) as f64)),
        DType::F16 => ((u >> 53) as f64) * (1.0 / ((1u64 << 11) as f64)),
        DType::BF16 => ((u >> 56) as f64) * (1.0 / ((1u64 << 8) as f64)),
        DType::F8E4M3Fn => ((u >> 60) as f64) * (1.0 / ((1u64 << 4) as f64)),
        DType::F8E5M2 => ((u >> 61) as f64) * (1.0 / ((1u64 << 3) as f64)),
        _ => ((u >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)),
    }
}

struct ConvTbcBackward {
    state: SavedSlot<(Tensor, Tensor, Tensor, SavedTensor, SavedTensor)>,
    pad: usize,
}

impl GradNode for ConvTbcBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, wt, bias, _, _)| vec![inp.clone(), wt.clone(), bias.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (inp_orig, wt_orig, bias_orig, saved_inp, saved_wt) = self.state.get()?;
        let inp = saved_inp.check_and_get()?;
        let wt = saved_wt.check_and_get()?;

        let (di_buf, dw_buf, db_buf) =
            Tensor::with_three_views(grad_output, inp, wt, |vgo, vx, vw| {
                dispatch_flex_sparse::run_conv_tbc_bwd(vgo, vx, vw, self.pad)
            })?;

        let di = inp_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(di_buf, inp.shape().clone(), inp.dtype()));
        let dw = wt_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dw_buf, wt.shape().clone(), wt.dtype()));
        let db = bias_orig.requires_grad().then(|| {
            Tensor::from_storage_buffer(db_buf, bias_orig.shape().clone(), bias_orig.dtype())
        });
        Ok(vec![di, dw, db])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// 1D Time-Batch-Channel convolution (`[T, B, C_in]`, `[K, C_in, C_out]`, `[C_out]`, `pad`),
/// matching `torch.conv_tbc` with full reverse-mode autograd.
pub fn conv_tbc(input: &Tensor, weight: &Tensor, bias: &Tensor, pad: usize) -> FireResult<Tensor> {
    validate_same_device("conv_tbc", input, weight)?;
    validate_same_device("conv_tbc", input, bias)?;
    let x = autocast_low_precision(input)?;
    let w = autocast_low_precision(weight)?;
    let b = autocast_low_precision(bias)?;
    validate_same_dtype("conv_tbc", &x, &w)?;
    validate_same_dtype("conv_tbc", &x, &b)?;
    validate_float_dtype("conv_tbc", &x)?;

    let out_shape = conv_tbc_output_shape(x.shape(), w.shape(), pad)?;
    let out_buf = Tensor::with_three_views(&x, &w, &b, |vx, vw, vb| {
        dispatch_flex_sparse::run_conv_tbc_fwd(vx, vw, vb, pad)
    })?;

    let out_dtype = x.dtype();
    let grad_fn: Option<Arc<dyn GradNode>> =
        if is_grad_enabled() && (x.requires_grad() || w.requires_grad() || b.requires_grad()) {
            let saved_x = SavedTensor::save(&x)?;
            let saved_w = SavedTensor::save(&w)?;
            Some(Arc::new(ConvTbcBackward {
                state: SavedSlot::new((x, w, b, saved_x, saved_w)),
                pad,
            }))
        } else {
            None
        };

    Ok(Tensor::from_buffer_with_grad(
        out_buf, out_shape, out_dtype, grad_fn,
    ))
}

struct FractionalMaxPool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    in_shape_4d: [usize; 4],
    orig_shape: Shape,
}

impl GradNode for FractionalMaxPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_idx) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let idx = saved_idx.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, idx, |vgo, vi| {
            dispatch_flex_sparse::run_fractional_max_pool2d_bwd(vgo, vi, self.in_shape_4d)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.orig_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct FractionalMaxPool3dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    in_shape_5d: [usize; 5],
    orig_shape: Shape,
}

impl GradNode for FractionalMaxPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, saved_idx) = self.state.get()?;
        if !x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let idx = saved_idx.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, idx, |vgo, vi| {
            dispatch_flex_sparse::run_fractional_max_pool3d_bwd(vgo, vi, self.in_shape_5d)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.orig_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

pub(super) fn generate_random_samples_tensor(
    shape: &[usize],
    dtype: DType,
    device: Device,
    generator: Option<&mut Generator>,
) -> FireResult<Tensor> {
    let s = Shape::try_new(shape)?;
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    let vals = with_opt_generator(generator, |rng| {
        let mut out = Vec::with_capacity(s.numel());
        for _ in 0..s.numel() {
            // Sample strictly on the target dtype's representable [0, 1) grid so values never round to 1.0.
            out.push(uniform_01_for_dtype(rng, dtype));
        }
        Ok(out)
    })?;
    f64_vec_to_tensor(&vals, shape, dtype, device)
}

/// Differentiable 2D fractional max pooling returning `(output, indices [I64])`, matching
/// `torch.nn.functional.fractional_max_pool2d(..., return_indices=True)`.
///
/// Accepts 3D `[C, H, W]` or 4D `[N, C, H, W]` input. When `random_samples` is `Some`, it must
/// have shape `[C, 2]` (3D) or `[N, C, 2]` (4D) with entries `[sample_W, sample_H]` in `[0, 1)`.
pub fn fractional_max_pool2d_with_indices(
    input: &Tensor,
    kernel_size: [usize; 2],
    output_size: [usize; 2],
    random_samples: Option<&Tensor>,
    generator: Option<&mut Generator>,
) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("fractional_max_pool2d_with_indices", input)?;
    let (unbatched, n, c, h_in, w_in) = match input.dims() {
        [c, h, w] => (true, 1usize, *c, *h, *w),
        [n, c, h, w] => (false, *n, *c, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool2d_with_indices expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                input.shape()
            )));
        }
    };
    let rs_owned = match random_samples {
        Some(rs) => {
            validate_same_device("fractional_max_pool2d_with_indices", input, rs)?;
            rs.clone()
        }
        None => {
            let rs_shape: Vec<usize> = if unbatched { vec![c, 2] } else { vec![n, c, 2] };
            no_grad(|| {
                generate_random_samples_tensor(&rs_shape, input.dtype(), input.device(), generator)
            })?
        }
    };

    let (out_buf, idx_buf) = Tensor::with_two_views(input, &rs_owned, |vx, vrs| {
        dispatch_flex_sparse::run_fractional_max_pool2d_fwd(vx, kernel_size, output_size, vrs)
    })?;

    let out_shape = if unbatched {
        Shape::new(&[c, output_size[0], output_size[1]])
    } else {
        Shape::new(&[n, c, output_size[0], output_size[1]])
    };
    let indices = Tensor::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        let saved_idx = SavedTensor::save(&indices)?;
        Some(Arc::new(FractionalMaxPool2dBackward {
            state: SavedSlot::new((input.clone(), saved_idx)),
            in_shape_4d: [n, c, h_in, w_in],
            orig_shape: input.shape().clone(),
        }))
    } else {
        None
    };
    let out = Tensor::from_buffer_with_grad(out_buf, out_shape, input.dtype(), grad_fn);
    Ok((out, indices))
}

/// Differentiable 3D fractional max pooling returning `(output, indices [I64])`, matching
/// `torch.nn.functional.fractional_max_pool3d(..., return_indices=True)`.
///
/// Accepts 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` input. When `random_samples` is `Some`, it
/// must have shape `[C, 3]` (4D) or `[N, C, 3]` (5D) with entries `[sample_D, sample_H, sample_W]`.
pub fn fractional_max_pool3d_with_indices(
    input: &Tensor,
    kernel_size: [usize; 3],
    output_size: [usize; 3],
    random_samples: Option<&Tensor>,
    generator: Option<&mut Generator>,
) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("fractional_max_pool3d_with_indices", input)?;
    let (unbatched, n, c, d_in, h_in, w_in) = match input.dims() {
        [c, d, h, w] => (true, 1usize, *c, *d, *h, *w),
        [n, c, d, h, w] => (false, *n, *c, *d, *h, *w),
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "fractional_max_pool3d_with_indices expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                input.shape()
            )));
        }
    };
    let rs_owned = match random_samples {
        Some(rs) => {
            validate_same_device("fractional_max_pool3d_with_indices", input, rs)?;
            rs.clone()
        }
        None => {
            let rs_shape: Vec<usize> = if unbatched { vec![c, 3] } else { vec![n, c, 3] };
            no_grad(|| {
                generate_random_samples_tensor(&rs_shape, input.dtype(), input.device(), generator)
            })?
        }
    };

    let (out_buf, idx_buf) = Tensor::with_two_views(input, &rs_owned, |vx, vrs| {
        dispatch_flex_sparse::run_fractional_max_pool3d_fwd(vx, kernel_size, output_size, vrs)
    })?;

    let out_shape = if unbatched {
        Shape::new(&[c, output_size[0], output_size[1], output_size[2]])
    } else {
        Shape::new(&[n, c, output_size[0], output_size[1], output_size[2]])
    };
    let indices = Tensor::from_storage_buffer(idx_buf, out_shape.clone(), DType::I64);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && input.requires_grad() {
        let saved_idx = SavedTensor::save(&indices)?;
        Some(Arc::new(FractionalMaxPool3dBackward {
            state: SavedSlot::new((input.clone(), saved_idx)),
            in_shape_5d: [n, c, d_in, h_in, w_in],
            orig_shape: input.shape().clone(),
        }))
    } else {
        None
    };
    let out = Tensor::from_buffer_with_grad(out_buf, out_shape, input.dtype(), grad_fn);
    Ok((out, indices))
}
