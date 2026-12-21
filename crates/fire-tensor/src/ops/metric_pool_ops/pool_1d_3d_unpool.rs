use std::sync::Arc;

pub use fire_backend::{MaxUnpool2dParams, Pool1dParams, Pool3dParams};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device};
use crate::tensor::Tensor;

fn validate_pool1d_rank(op: &str, x: &Tensor) -> FireResult<()> {
    if x.rank() != 2 && x.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    Ok(())
}

fn validate_pool3d_rank(op: &str, x: &Tensor) -> FireResult<()> {
    if x.rank() != 4 && x.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 4D [C, D, H, W] or 5D [N, C, D, H, W] input, got {}",
            x.shape()
        )));
    }
    Ok(())
}

struct MaxPool1dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for MaxPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_pool1d_backward(vgo, vi, &self.input_shape)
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

struct AvgPool1dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    params: Pool1dParams,
}

impl GradNode for AvgPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_avg_pool1d_backward(vgo, &self.input_shape, self.params)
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

struct AdaptiveAvgPool1dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for AdaptiveAvgPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_adaptive_avg_pool1d_backward(vgo, &self.input_shape)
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

struct AdaptiveMaxPool1dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for AdaptiveMaxPool1dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_adaptive_max_pool1d_backward(vgo, vi, &self.input_shape)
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

struct MaxPool3dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for MaxPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_pool3d_backward(vgo, vi, &self.input_shape)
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

struct AvgPool3dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    params: Pool3dParams,
}

impl GradNode for AvgPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_avg_pool3d_backward(vgo, &self.input_shape, self.params)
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

struct AdaptiveAvgPool3dBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
}

impl GradNode for AdaptiveAvgPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx_buf = grad_output.with_view(|vgo| {
            fire_backend::run_adaptive_avg_pool3d_backward(vgo, &self.input_shape)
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

struct AdaptiveMaxPool3dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
}

impl GradNode for AdaptiveMaxPool3dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_adaptive_max_pool3d_backward(vgo, vi, &self.input_shape)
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

struct MaxUnpool2dBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    input_shape: Shape,
    params: MaxUnpool2dParams,
}

impl GradNode for MaxUnpool2dBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_indices) = self.state.get()?;
        let indices = saved_indices.check_and_get()?;
        let gx_buf = Tensor::with_two_views(grad_output, indices, |vgo, vi| {
            fire_backend::run_max_unpool2d_backward(vgo, vi, &self.input_shape, self.params)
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

impl Tensor {
    /// 1D max pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs matching
    /// `torch.nn.functional.max_pool1d`.
    pub fn max_pool1d(
        &self,
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        let (values, _) =
            self.max_pool1d_with_indices(kernel_size, stride, padding, dilation, ceil_mode)?;
        Ok(values)
    }

    /// 1D max pooling returning `(values, i32_argmax_indices)` matching
    /// `torch.nn.functional.max_pool1d(..., return_indices=True)`.
    pub fn max_pool1d_with_indices(
        &self,
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("max_pool1d", self)?;
        validate_pool1d_rank("max_pool1d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size == 0 || stride == 0 || dilation == 0 {
            return Err(FireError::InvalidArgument(format!(
                "max_pool1d requires positive kernel_size ({kernel_size}), stride ({stride}), and dilation ({dilation})"
            )));
        }
        let params = Pool1dParams {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            count_include_pad: false,
        };
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_pool1d(vx, params))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxPool1dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 1D average pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs matching
    /// `torch.nn.functional.avg_pool1d`.
    pub fn avg_pool1d(
        &self,
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        validate_float_dtype("avg_pool1d", self)?;
        validate_pool1d_rank("avg_pool1d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size == 0 || stride == 0 {
            return Err(FireError::InvalidArgument(format!(
                "avg_pool1d requires positive kernel_size ({kernel_size}) and stride ({stride})"
            )));
        }
        let params = Pool1dParams {
            kernel_size,
            stride,
            padding,
            dilation: 1,
            ceil_mode,
            count_include_pad,
        };
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_avg_pool1d(vx, params))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AvgPool1dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                params,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 1D adaptive average pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs matching
    /// `torch.nn.functional.adaptive_avg_pool1d`.
    pub fn adaptive_avg_pool1d(&self, output_size: usize) -> FireResult<Self> {
        validate_float_dtype("adaptive_avg_pool1d", self)?;
        validate_pool1d_rank("adaptive_avg_pool1d", self)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_avg_pool1d(vx, output_size))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveAvgPool1dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 1D adaptive max pooling over 2D `[C, L]` or 3D `[N, C, L]` inputs returning
    /// `(values, i32_argmax_indices)`, matching `torch.nn.functional.adaptive_max_pool1d`.
    pub fn adaptive_max_pool1d(&self, output_size: usize) -> FireResult<(Self, Self)> {
        validate_float_dtype("adaptive_max_pool1d", self)?;
        validate_pool1d_rank("adaptive_max_pool1d", self)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_max_pool1d(vx, output_size))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveMaxPool1dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 3D max pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.max_pool3d`.
    pub fn max_pool3d(
        &self,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
    ) -> FireResult<Self> {
        let (values, _) =
            self.max_pool3d_with_indices(kernel_size, stride, padding, dilation, ceil_mode)?;
        Ok(values)
    }

    /// 3D max pooling returning `(values, i32_argmax_indices)` matching
    /// `torch.nn.functional.max_pool3d(..., return_indices=True)`.
    pub fn max_pool3d_with_indices(
        &self,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
    ) -> FireResult<(Self, Self)> {
        validate_float_dtype("max_pool3d", self)?;
        validate_pool3d_rank("max_pool3d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size.contains(&0) || stride.contains(&0) || dilation.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "max_pool3d requires positive kernel_size ({kernel_size:?}), stride ({stride:?}), and dilation ({dilation:?})"
            )));
        }
        let params = Pool3dParams {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            count_include_pad: false,
        };
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_max_pool3d(vx, params))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxPool3dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// 3D average pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.avg_pool3d`.
    pub fn avg_pool3d(
        &self,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        validate_float_dtype("avg_pool3d", self)?;
        validate_pool3d_rank("avg_pool3d", self)?;
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size.contains(&0) || stride.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "avg_pool3d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        let params = Pool3dParams {
            kernel_size,
            stride,
            padding,
            dilation: [1, 1, 1],
            ceil_mode,
            count_include_pad,
        };
        let (out_shape, out_buf) = self.with_view(|vx| fire_backend::run_avg_pool3d(vx, params))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AvgPool3dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
                params,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 3D adaptive average pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs matching
    /// `torch.nn.functional.adaptive_avg_pool3d`.
    pub fn adaptive_avg_pool3d(&self, output_size: [usize; 3]) -> FireResult<Self> {
        validate_float_dtype("adaptive_avg_pool3d", self)?;
        validate_pool3d_rank("adaptive_avg_pool3d", self)?;
        let (out_shape, out_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_avg_pool3d(vx, output_size))?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveAvgPool3dBackward {
                input: SavedSlot::new(self.clone()),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// 3D adaptive max pooling over 4D `[C, D, H, W]` or 5D `[N, C, D, H, W]` inputs returning
    /// `(values, i32_argmax_indices)`, matching `torch.nn.functional.adaptive_max_pool3d`.
    pub fn adaptive_max_pool3d(&self, output_size: [usize; 3]) -> FireResult<(Self, Self)> {
        validate_float_dtype("adaptive_max_pool3d", self)?;
        validate_pool3d_rank("adaptive_max_pool3d", self)?;
        let (out_shape, val_buf, idx_buf) =
            self.with_view(|vx| fire_backend::run_adaptive_max_pool3d(vx, output_size))?;
        let indices = Self::from_storage_buffer(idx_buf, out_shape.clone(), DType::I32);
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AdaptiveMaxPool3dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(&indices)?)),
                input_shape: self.shape().clone(),
            }))
        } else {
            None
        };
        let values = Self::from_buffer_with_grad(val_buf, out_shape, self.dtype(), grad_fn);
        Ok((values, indices))
    }

    /// Partial inverse of 2D max pooling over 3D `[C, H, W]` or 4D `[N, C, H, W]` inputs matching
    /// `torch.nn.functional.max_unpool2d`.
    pub fn max_unpool2d(
        &self,
        indices: &Tensor,
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        output_size: Option<[usize; 2]>,
    ) -> FireResult<Self> {
        validate_same_device("max_unpool2d", self, indices)?;
        validate_float_dtype("max_unpool2d", self)?;
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "max_unpool2d: indices must be I32 or I64, got {}",
                indices.dtype()
            )));
        }
        if self.rank() != 3 && self.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "max_unpool2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
                self.shape()
            )));
        }
        if self.shape() != indices.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "max_unpool2d: input shape {} does not match indices shape {}",
                self.shape(),
                indices.shape()
            )));
        }
        let stride = stride.unwrap_or(kernel_size);
        if kernel_size.contains(&0) || stride.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "max_unpool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        let params = MaxUnpool2dParams {
            kernel_size,
            stride,
            padding,
            output_size,
        };
        let (out_shape, out_buf) = Tensor::with_two_views(self, indices, |vx, vi| {
            fire_backend::run_max_unpool2d(vx, vi, params)
        })?;
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(MaxUnpool2dBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(indices)?)),
                input_shape: self.shape().clone(),
                params,
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }
}
