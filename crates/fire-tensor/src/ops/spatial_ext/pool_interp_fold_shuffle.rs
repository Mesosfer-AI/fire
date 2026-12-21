use std::sync::Arc;

use fire_backend::cpu::spatial_ext as be;
pub use fire_backend::cpu::spatial_ext::InterpolateMode;
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::validate_float_dtype;
use crate::tensor::Tensor;

struct AdaptiveAvgPool2dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for AdaptiveAvgPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output
            .with_view(|vgo| be::run_adaptive_avg_pool2d_backward(vgo, &self.input_shape))?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct AdaptiveMaxPool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for AdaptiveMaxPool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            be::run_adaptive_max_pool2d_backward(vgo, vi, &self.input_shape)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct InterpolateBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    mode: InterpolateMode,
    align_corners: bool,
}

impl GradNode for InterpolateBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            be::run_interpolate_backward(vgo, &self.input_shape, self.mode, self.align_corners)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            self.input_shape.clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct UnfoldIm2ColBackward {
    input: SavedSlot<Tensor>,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
}

impl GradNode for UnfoldIm2ColBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (gx_shape, gx_buf) = grad_output.with_view(|vgo| {
            be::run_fold_col2im(
                vgo,
                self.output_size,
                self.kernel_size,
                self.dilation,
                self.padding,
                self.stride,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            gx_shape,
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct FoldCol2ImBackward {
    input: SavedSlot<Tensor>,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
}

impl GradNode for FoldCol2ImBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (gx_shape, gx_buf) = grad_output.with_view(|vgo| {
            be::run_unfold_im2col(
                vgo,
                self.kernel_size,
                self.dilation,
                self.padding,
                self.stride,
            )
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gx_buf,
            gx_shape,
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

/// 2D adaptive average pooling over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching
/// `torch.nn.functional.adaptive_avg_pool2d`.
pub fn adaptive_avg_pool2d(x: &Tensor, output_size: [usize; 2]) -> FireResult<Tensor> {
    validate_float_dtype("adaptive_avg_pool2d", x)?;
    let (out_shape, out_buf) = x.with_view(|vx| be::run_adaptive_avg_pool2d(vx, output_size))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(AdaptiveAvgPool2dBackward {
            input: SavedSlot::new(x.clone()),
            input_shape: x.shape().clone(),
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// 2D adaptive max pooling over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs returning
/// `(values, i32_argmax_indices)`, matching `torch.nn.functional.adaptive_max_pool2d`.
pub fn adaptive_max_pool2d(x: &Tensor, output_size: [usize; 2]) -> FireResult<(Tensor, Tensor)> {
    validate_float_dtype("adaptive_max_pool2d", x)?;
    let (out_shape, val_buf, idx_buf) =
        x.with_view(|vx| be::run_adaptive_max_pool2d(vx, output_size))?;
    let indices = Tensor::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(AdaptiveMaxPool2dBackward {
            state: SavedSlot::new((x.clone(), SavedTensor::save(&indices)?)),
            input_shape: x.shape().clone(),
        }))
    } else {
        None
    };
    let values = Tensor::from_buffer_with_grad(val_buf, out_shape, x.dtype(), grad_fn);
    Ok((values, indices))
}

/// Spatial interpolation matching `torch.nn.functional.interpolate` across `Nearest`, `Linear`,
/// `Bilinear`, `Bicubic`, and `Trilinear` modes.
pub fn interpolate(
    x: &Tensor,
    size: Option<&[usize]>,
    scale_factor: Option<&[f64]>,
    mode: InterpolateMode,
    align_corners: Option<bool>,
) -> FireResult<Tensor> {
    validate_float_dtype("interpolate", x)?;
    let rank = x.rank();
    let valid_rank = match mode {
        InterpolateMode::Nearest => matches!(rank, 3..=5),
        InterpolateMode::Linear => rank == 3,
        InterpolateMode::Bilinear | InterpolateMode::Bicubic => rank == 4,
        InterpolateMode::Trilinear => rank == 5,
    };
    if !valid_rank {
        return Err(FireError::ShapeMismatch(format!(
            "interpolate({mode:?}): unsupported input rank {rank} for shape {}",
            x.shape()
        )));
    }
    if mode == InterpolateMode::Nearest && align_corners.is_some() {
        return Err(FireError::InvalidArgument(
            "interpolate: align_corners option can only be set with linear, bilinear, bicubic, or trilinear modes"
                .into(),
        ));
    }
    let ac = align_corners.unwrap_or(false);
    let spatial_dims = rank - 2;
    let in_spatial = &x.dims()[2..];

    let out_spatial: Vec<usize> = match (size, scale_factor) {
        (Some(_), Some(_)) => {
            return Err(FireError::InvalidArgument(
                "interpolate: only one of size or scale_factor should be defined".into(),
            ));
        }
        (None, None) => {
            return Err(FireError::InvalidArgument(
                "interpolate: either size or scale_factor should be defined".into(),
            ));
        }
        (Some(sz), None) => {
            if sz.len() == 1 {
                vec![sz[0]; spatial_dims]
            } else if sz.len() == spatial_dims {
                sz.to_vec()
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "interpolate: size length {} must be 1 or match spatial dims ({spatial_dims})",
                    sz.len()
                )));
            }
        }
        (None, Some(sf)) => {
            let factors: Vec<f64> = if sf.len() == 1 {
                vec![sf[0]; spatial_dims]
            } else if sf.len() == spatial_dims {
                sf.to_vec()
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "interpolate: scale_factor length {} must be 1 or match spatial dims ({spatial_dims})",
                    sf.len()
                )));
            };
            let mut computed = Vec::with_capacity(spatial_dims);
            for (&in_d, &f) in in_spatial.iter().zip(factors.iter()) {
                if !f.is_finite() || f <= 0.0 {
                    return Err(FireError::InvalidArgument(format!(
                        "interpolate: scale_factor must be finite and > 0, got {f}"
                    )));
                }
                let out_f = ((in_d as f64) * f).floor();
                if !out_f.is_finite() || out_f < 1.0 || out_f > (usize::MAX as f64) {
                    return Err(FireError::InvalidArgument(format!(
                        "interpolate: computed output size {out_f} from input dim {in_d} and scale_factor {f} is invalid"
                    )));
                }
                computed.push(out_f as usize);
            }
            computed
        }
    };

    let (out_shape, out_buf) = x.with_view(|vx| be::run_interpolate(vx, &out_spatial, mode, ac))?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(InterpolateBackward {
            input: SavedSlot::new(x.clone()),
            input_shape: x.shape().clone(),
            mode,
            align_corners: ac,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Extracts sliding local 2D blocks (`im2col`) from 3D `[C, H, W]` or 4D `[N, C, H, W]` input
/// into `[C * kH * kW, L]` or `[N, C * kH * kW, L]`, matching `torch.nn.functional.unfold`.
pub fn unfold_im2col(
    x: &Tensor,
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<Tensor> {
    validate_float_dtype("unfold_im2col", x)?;
    let (out_shape, out_buf) =
        x.with_view(|vx| be::run_unfold_im2col(vx, kernel_size, dilation, padding, stride))?;
    let dims = x.dims();
    let spatial = if x.rank() == 4 {
        [dims[2], dims[3]]
    } else {
        [dims[1], dims[2]]
    };
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(UnfoldIm2ColBackward {
            input: SavedSlot::new(x.clone()),
            output_size: spatial,
            kernel_size,
            dilation,
            padding,
            stride,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Combines sliding local 2D blocks (`col2im`) from 2D `[C * kH * kW, L]` or 3D
/// `[N, C * kH * kW, L]` input into `[C, H, W]` or `[N, C, H, W]`, matching
/// `torch.nn.functional.fold`.
pub fn fold_col2im(
    x: &Tensor,
    output_size: [usize; 2],
    kernel_size: [usize; 2],
    dilation: [usize; 2],
    padding: [usize; 2],
    stride: [usize; 2],
) -> FireResult<Tensor> {
    validate_float_dtype("fold_col2im", x)?;
    let (out_shape, out_buf) = x.with_view(|vx| {
        be::run_fold_col2im(vx, output_size, kernel_size, dilation, padding, stride)
    })?;
    let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && x.requires_grad() {
        Some(Arc::new(FoldCol2ImBackward {
            input: SavedSlot::new(x.clone()),
            kernel_size,
            dilation,
            padding,
            stride,
        }))
    } else {
        None
    };
    Ok(Tensor::from_buffer_with_grad(
        out_buf,
        out_shape,
        x.dtype(),
        grad_fn,
    ))
}

/// Rearranges elements of `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]`,
/// matching `torch.nn.functional.pixel_shuffle`.
pub fn pixel_shuffle(x: &Tensor, upscale_factor: usize) -> FireResult<Tensor> {
    if upscale_factor == 0 {
        return Err(FireError::InvalidArgument(
            "pixel_shuffle expects a positive upscale_factor, got 0".into(),
        ));
    }
    let rank = x.rank();
    if rank < 3 {
        return Err(FireError::InvalidArgument(format!(
            "pixel_shuffle expects input to have at least 3 dimensions, got rank {rank} ({})",
            x.shape()
        )));
    }
    let r = upscale_factor;
    let r2 = r.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "pixel_shuffle: upscale_factor^2 overflow for r={r}"
        ))
    })?;
    let dims = x.dims();
    let batch = &dims[..rank - 3];
    let c_in = dims[rank - 3];
    let h = dims[rank - 2];
    let w = dims[rank - 1];
    if !c_in.is_multiple_of(r2) {
        return Err(FireError::InvalidArgument(format!(
            "pixel_shuffle expects input channel dimension ({c_in}) to be divisible by upscale_factor^2 ({r2})"
        )));
    }
    let c_out = c_in / r2;
    let h_out = h.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument("pixel_shuffle: output height overflow".into())
    })?;
    let w_out = w
        .checked_mul(r)
        .ok_or_else(|| FireError::InvalidArgument("pixel_shuffle: output width overflow".into()))?;

    let nb = batch.len();
    let mut view_shape = Vec::with_capacity(nb + 5);
    view_shape.extend_from_slice(batch);
    view_shape.extend_from_slice(&[c_out, r, r, h, w]);

    let mut perm = Vec::with_capacity(nb + 5);
    for i in 0..nb {
        perm.push(i);
    }
    // [..., c_out, r_h, r_w, h, w] -> [..., c_out, h, r_h, w, r_w]
    perm.extend_from_slice(&[nb, nb + 3, nb + 1, nb + 4, nb + 2]);

    let mut out_shape = Vec::with_capacity(nb + 3);
    out_shape.extend_from_slice(batch);
    out_shape.extend_from_slice(&[c_out, h_out, w_out]);

    x.reshape(&view_shape)?
        .permute(&perm)?
        .clone_tensor()?
        .reshape(&out_shape)
}

/// Rearranges elements of `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]`,
/// matching `torch.nn.functional.pixel_unshuffle`.
pub fn pixel_unshuffle(x: &Tensor, downscale_factor: usize) -> FireResult<Tensor> {
    if downscale_factor == 0 {
        return Err(FireError::InvalidArgument(
            "pixel_unshuffle expects a positive downscale_factor, got 0".into(),
        ));
    }
    let rank = x.rank();
    if rank < 3 {
        return Err(FireError::InvalidArgument(format!(
            "pixel_unshuffle expects input to have at least 3 dimensions, got rank {rank} ({})",
            x.shape()
        )));
    }
    let r = downscale_factor;
    let r2 = r.checked_mul(r).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "pixel_unshuffle: downscale_factor^2 overflow for r={r}"
        ))
    })?;
    let dims = x.dims();
    let batch = &dims[..rank - 3];
    let c_in = dims[rank - 3];
    let h = dims[rank - 2];
    let w = dims[rank - 1];
    if !h.is_multiple_of(r) || !w.is_multiple_of(r) {
        return Err(FireError::InvalidArgument(format!(
            "pixel_unshuffle expects input height ({h}) and width ({w}) to be divisible by downscale_factor ({r})"
        )));
    }
    let c_out = c_in.checked_mul(r2).ok_or_else(|| {
        FireError::InvalidArgument("pixel_unshuffle: output channels overflow".into())
    })?;
    let h_out = h / r;
    let w_out = w / r;

    let nb = batch.len();
    let mut view_shape = Vec::with_capacity(nb + 5);
    view_shape.extend_from_slice(batch);
    view_shape.extend_from_slice(&[c_in, h_out, r, w_out, r]);

    let mut perm = Vec::with_capacity(nb + 5);
    for i in 0..nb {
        perm.push(i);
    }
    // [..., c_in, h_out, r_h, w_out, r_w] -> [..., c_in, r_h, r_w, h_out, w_out]
    perm.extend_from_slice(&[nb, nb + 2, nb + 4, nb + 1, nb + 3]);

    let mut out_shape = Vec::with_capacity(nb + 3);
    out_shape.extend_from_slice(batch);
    out_shape.extend_from_slice(&[c_out, h_out, w_out]);

    x.reshape(&view_shape)?
        .permute(&perm)?
        .clone_tensor()?
        .reshape(&out_shape)
}

impl Tensor {
    /// 2D adaptive average pooling matching `torch.nn.functional.adaptive_avg_pool2d`.
    pub fn adaptive_avg_pool2d(&self, output_size: [usize; 2]) -> FireResult<Self> {
        adaptive_avg_pool2d(self, output_size)
    }

    /// 2D adaptive max pooling returning `(values, i32_argmax_indices)`.
    pub fn adaptive_max_pool2d(&self, output_size: [usize; 2]) -> FireResult<(Self, Self)> {
        adaptive_max_pool2d(self, output_size)
    }

    /// Spatial interpolation matching `torch.nn.functional.interpolate`.
    pub fn interpolate(
        &self,
        size: Option<&[usize]>,
        scale_factor: Option<&[f64]>,
        mode: InterpolateMode,
        align_corners: Option<bool>,
    ) -> FireResult<Self> {
        interpolate(self, size, scale_factor, mode, align_corners)
    }

    /// Extracts sliding 2D local blocks (`im2col`) matching `torch.nn.functional.unfold`.
    pub fn unfold_im2col(
        &self,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        unfold_im2col(self, kernel_size, dilation, padding, stride)
    }

    /// Accumulates sliding 2D local blocks (`col2im`) matching `torch.nn.functional.fold`.
    pub fn fold_col2im(
        &self,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        fold_col2im(self, output_size, kernel_size, dilation, padding, stride)
    }

    /// Rearranges `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]`.
    pub fn pixel_shuffle(&self, upscale_factor: usize) -> FireResult<Self> {
        pixel_shuffle(self, upscale_factor)
    }

    /// Rearranges `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]`.
    pub fn pixel_unshuffle(&self, downscale_factor: usize) -> FireResult<Self> {
        pixel_unshuffle(self, downscale_factor)
    }
}
