use std::sync::Arc;

pub use fire_backend::{GridSampleMode, GridSamplePaddingMode};
use fire_types::{FireError, FireResult};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

struct AffineGridBackward {
    theta: SavedSlot<Tensor>,
    size: Vec<usize>,
    align_corners: bool,
}

impl GradNode for AffineGridBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.theta.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let theta_orig = self.theta.get()?;
        if !theta_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let (gt_shape, gt_buf) = grad_output.with_view(|vgo| {
            fire_backend::run_affine_grid_backward(vgo, &self.size, self.align_corners)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gt_buf,
            gt_shape,
            theta_orig.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.theta.release();
    }
}

struct GridSampleBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    mode: GridSampleMode,
    padding_mode: GridSamplePaddingMode,
    align_corners: bool,
}

impl GradNode for GridSampleBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, grd, _, _)| vec![inp.clone(), grd.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (input_orig, grid_orig, saved_input, saved_grid) = self.state.get()?;
        let need_input = input_orig.requires_grad();
        let need_grid = grid_orig.requires_grad();
        if !need_input && !need_grid {
            return Ok(vec![None, None]);
        }
        let inp = saved_input.check_and_get()?;
        let grd = saved_grid.check_and_get()?;
        let (gi_buf, gg_buf) = Tensor::with_three_views(grad_output, inp, grd, |vgo, vi, vg| {
            fire_backend::run_grid_sample_backward(
                vgo,
                vi,
                vg,
                self.mode,
                self.padding_mode,
                self.align_corners,
                need_input,
                need_grid,
            )
        })?;

        let gi = if need_input {
            let buf = gi_buf.ok_or_else(|| {
                FireError::BackendError(
                    "grid_sample_backward omitted required input gradient".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                inp.shape().clone(),
                inp.dtype(),
            ))
        } else {
            None
        };

        let gg = if need_grid {
            let buf = gg_buf.ok_or_else(|| {
                FireError::BackendError(
                    "grid_sample_backward omitted required grid gradient".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                grd.shape().clone(),
                grd.dtype(),
            ))
        } else {
            None
        };

        Ok(vec![gi, gg])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Generates a 2D (`[N, H, W, 2]`) or 3D (`[N, D, H, W, 3]`) sampling grid from a batch
    /// of affine transformation matrices `self` (`[N, 2, 3]` for 4D `size = [N, C, H, W]`
    /// or `[N, 3, 4]` for 5D `size = [N, C, D, H, W]`), matching `torch.nn.functional.affine_grid`.
    pub fn affine_grid(&self, size: &[usize], align_corners: bool) -> FireResult<Self> {
        validate_float_dtype("affine_grid", self)?;
        let (rows, cols) = match size.len() {
            4 => (2usize, 3usize),
            5 => (3usize, 4usize),
            other => {
                return Err(FireError::InvalidArgument(format!(
                    "affine_grid: size must be 4D or 5D, got {other}D ({size:?})"
                )));
            }
        };
        if size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "affine_grid: expected non-zero positive output size, got {size:?}"
            )));
        }
        let expected_theta = [size[0], rows, cols];
        if self.dims() != expected_theta {
            return Err(FireError::ShapeMismatch(format!(
                "affine_grid: expected theta shape {expected_theta:?} for size {size:?}, got {}",
                self.shape()
            )));
        }

        let (out_shape, out_buf) =
            self.with_view(|vt| fire_backend::run_affine_grid(vt, size, align_corners))?;

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(AffineGridBackward {
                theta: SavedSlot::new(self.clone()),
                size: size.to_vec(),
                align_corners,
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

    /// Samples spatial (4D `[N, C, H_in, W_in]` with `[N, H_out, W_out, 2]` grid) or volumetric
    /// (5D `[N, C, D_in, H_in, W_in]` with `[N, D_out, H_out, W_out, 3]` grid) tensors using
    /// `mode` (`Bilinear`, `Nearest`, `Bicubic`) and `padding_mode` (`Zeros`, `Border`, `Reflection`),
    /// matching `torch.nn.functional.grid_sample`.
    ///
    /// Differentiable with respect to both `self` (`input`) and `grid`.
    pub fn grid_sample(
        &self,
        grid: &Tensor,
        mode: GridSampleMode,
        padding_mode: GridSamplePaddingMode,
        align_corners: bool,
    ) -> FireResult<Self> {
        validate_same_device("grid_sample", self, grid)?;
        validate_same_dtype("grid_sample", self, grid)?;
        validate_float_dtype("grid_sample", self)?;

        match self.rank() {
            4 => {
                if grid.rank() != 4 || grid.dims()[0] != self.dims()[0] || grid.dims()[3] != 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "grid_sample: expected 4D grid of shape [{}, H_out, W_out, 2] for 4D input {}, got {}",
                        self.dims()[0],
                        self.shape(),
                        grid.shape()
                    )));
                }
                if self.dims()[2] == 0 || self.dims()[3] == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "grid_sample: expected non-empty input spatial dimensions, got {}",
                        self.shape()
                    )));
                }
            }
            5 => {
                if mode == GridSampleMode::Bicubic {
                    return Err(FireError::InvalidArgument(
                        "grid_sample: bicubic mode only supports 4D inputs, not 5D".into(),
                    ));
                }
                if grid.rank() != 5 || grid.dims()[0] != self.dims()[0] || grid.dims()[4] != 3 {
                    return Err(FireError::ShapeMismatch(format!(
                        "grid_sample: expected 5D grid of shape [{}, D_out, H_out, W_out, 3] for 5D input {}, got {}",
                        self.dims()[0],
                        self.shape(),
                        grid.shape()
                    )));
                }
                if self.dims()[2] == 0 || self.dims()[3] == 0 || self.dims()[4] == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "grid_sample: expected non-empty input spatial dimensions, got {}",
                        self.shape()
                    )));
                }
            }
            other => {
                return Err(FireError::InvalidArgument(format!(
                    "grid_sample: expected 4D or 5D input, got {other}D shape {}",
                    self.shape()
                )));
            }
        }

        let (out_shape, out_buf) = Tensor::with_two_views(self, grid, |vi, vg| {
            fire_backend::run_grid_sample(vi, vg, mode, padding_mode, align_corners)
        })?;

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && (self.requires_grad() || grid.requires_grad()) {
                let saved_input = SavedTensor::save(self)?;
                let saved_grid = SavedTensor::save(grid)?;
                Some(Arc::new(GridSampleBackward {
                    state: SavedSlot::new((self.clone(), grid.clone(), saved_input, saved_grid)),
                    mode,
                    padding_mode,
                    align_corners,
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
