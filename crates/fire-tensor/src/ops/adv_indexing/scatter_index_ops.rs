use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::indexing::{attach_if_grad, pad_prefix_zeros, validate_index_dtype};
use crate::ops::{scalar_const_f64_like, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Gathers gradients along `dim` using an index tensor already validated to be non-negative
/// and within `0..grad_out.dims()[dim]` during the forward pass, avoiding CPU fallback on iGPU.
pub(crate) fn gather_validated_for_backward(
    grad_out: &Tensor,
    dim: usize,
    index: &Tensor,
) -> FireResult<Tensor> {
    if grad_out.rank() == 0 {
        return grad_out.clone_tensor();
    }
    let mut narrowed = grad_out.clone();
    for (k, (&id, &gd)) in index.dims().iter().zip(grad_out.dims()).enumerate() {
        if k != dim && id < gd {
            narrowed = narrowed.narrow(k as isize, 0, id)?;
        }
    }
    narrowed.take_along_dim(index, dim as isize)
}

/// Selects slices along `dim` for a 0-D or 1-D index tensor already validated during forward,
/// using `take_along_dim` for zero-fallback iGPU execution and higher-order autograd support.
fn index_select_validated(
    grad_out: &Tensor,
    dim: usize,
    index: &Tensor,
    target_shape: &Shape,
) -> FireResult<Tensor> {
    if grad_out.rank() == 0 {
        return if target_shape.rank() == 0 {
            grad_out.clone_tensor()
        } else {
            grad_out
                .unsqueeze(0)?
                .expand(target_shape.dims())?
                .clone_tensor()
        };
    }
    let mut idx_shape = vec![1usize; grad_out.rank()];
    idx_shape[dim] = index.numel();
    let idx_view = no_grad(|| index.reshape(&idx_shape))?;
    grad_out.take_along_dim(&idx_view, dim as isize)
}

/// Wraps negative indices in `[-dim_size, dim_size)` to `[0, dim_size)` for `scatter_add`,
/// executing purely on-device with zero CPU fallback on `Device::Igpu` when `dim_size <= 2^24`.
fn normalize_take_indices_for_scatter(indices: &Tensor, dim_size: usize) -> FireResult<Tensor> {
    let dev = indices.device();
    if dev == Device::Meta || indices.numel() == 0 || dim_size == 0 {
        return Ok(indices.clone());
    }
    if dev == Device::Igpu && dim_size <= 16_777_216 && indices.rank() <= 8 {
        return no_grad(|| -> FireResult<Tensor> {
            let idx_f = indices.to_dtype(DType::F32)?;
            let neg = idx_f.lt_scalar(0.0)?;
            let dim_t = Tensor::full(&[], dim_size as f32, dev)?;
            let shifted = idx_f.add(&dim_t)?;
            let norm_f = Tensor::where_cond(&neg, &shifted, &idx_f)?;
            norm_f.to_dtype(DType::I32)
        });
    }
    crate::record_host_fallback(dev);
    let raw = decode_index_tensor_i64(indices, "take_along_dim")?;
    let lim = dim_size as i128;
    if dim_size <= i32::MAX as usize {
        let mut norm = Vec::with_capacity(raw.len());
        for v in raw {
            let r = i128::from(v);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "take_along_dim: index {v} out of bounds for size {dim_size}"
                )));
            }
            norm.push(n as i32);
        }
        Tensor::from_i32(&norm, indices.dims(), dev)
    } else {
        let mut norm = Vec::with_capacity(raw.len());
        for v in raw {
            let r = i128::from(v);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "take_along_dim: index {v} out of bounds for size {dim_size}"
                )));
            }
            norm.push(n as i64);
        }
        Tensor::from_i64(&norm, indices.dims(), dev)
    }
}

fn validate_scatter_shapes(
    op: &str,
    dst: &Tensor,
    dim: isize,
    index: &Tensor,
    src: Option<&Tensor>,
) -> FireResult<usize> {
    validate_same_device(op, dst, index)?;
    validate_index_dtype(op, index)?;
    if let Some(s) = src {
        validate_same_device(op, dst, s)?;
        validate_same_dtype(op, dst, s)?;
    }
    let d_opt = dst.shape().resolve_dim_or_scalar(dim)?;
    if index.rank() != dst.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} != input rank {}",
            index.rank(),
            dst.rank()
        )));
    }
    if let Some(s) = src {
        if s.rank() != dst.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} != input rank {}",
                s.rank(),
                dst.rank()
            )));
        }
    }
    let Some(d) = d_opt else {
        return Ok(0);
    };
    for (k, (&id, &sd)) in index.dims().iter().zip(dst.dims()).enumerate() {
        if k != d && id > sd {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {k}",
                index.shape(),
                dst.shape()
            )));
        }
    }
    if let Some(s) = src {
        for (k, (&id, &src_d)) in index.dims().iter().zip(s.dims()).enumerate() {
            if id > src_d {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {k}",
                    index.shape(),
                    s.shape()
                )));
            }
        }
    }
    Ok(d)
}

fn validate_index_1d_source(
    op: &str,
    dst: &Tensor,
    dim: isize,
    index: &Tensor,
    source: &Tensor,
) -> FireResult<usize> {
    validate_same_device(op, dst, index)?;
    validate_same_device(op, dst, source)?;
    validate_same_dtype(op, dst, source)?;
    validate_index_dtype(op, index)?;
    let d_opt = dst.shape().resolve_dim_or_scalar(dim)?;
    if index.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape()
        )));
    }
    let idx_len = index.numel();
    let Some(d) = d_opt else {
        if source.rank() > 1 || source.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index len {idx_len}",
                source.shape()
            )));
        }
        return Ok(0);
    };
    if source.rank() != dst.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} != input rank {}",
            source.rank(),
            dst.rank()
        )));
    }
    for k in 0..dst.rank() {
        let expected = if k == d { idx_len } else { dst.dims()[k] };
        if source.dims()[k] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} expected size {expected} at dim {k} for self {}",
                source.shape(),
                dst.shape()
            )));
        }
    }
    Ok(d)
}

pub(super) fn decode_index_tensor_i64(t: &Tensor, op: &str) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        DType::I64 => t.to_i64_vec(),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: expected I32 or I64 index tensor, got {other}"
        ))),
    }
}

struct ScatterBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for ScatterBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        let g_self = if dst.requires_grad() {
            if idx.numel() == 0 {
                Some(grad_out.clone())
            } else {
                Some(grad_out.scatter_scalar(self.dim as isize, idx, 0.0)?)
            }
        } else {
            None
        };
        let g_src = if src.requires_grad() {
            if idx.numel() == 0 {
                Some(Tensor::zeros(
                    src.dims(),
                    grad_out.dtype(),
                    grad_out.device(),
                )?)
            } else {
                let gath = gather_validated_for_backward(grad_out, self.dim, idx)?;
                Some(if gath.shape() == src.shape() {
                    gath
                } else {
                    pad_prefix_zeros(&gath, src.shape())?
                })
            }
        } else {
            None
        };
        Ok(vec![g_self, g_src])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ScatterScalarBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for ScatterScalarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, _)| vec![dst.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        if idx.numel() == 0 {
            return Ok(vec![Some(grad_out.clone())]);
        }
        Ok(vec![Some(grad_out.scatter_scalar(
            self.dim as isize,
            idx,
            0.0,
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct TakeAlongDimBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
    out_shape: Shape,
}

impl GradNode for TakeAlongDimBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        if x.rank() == 0 {
            return Ok(vec![Some(grad_out.clone())]);
        }
        if x.numel() == 0 || self.out_shape.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                x.dims(),
                grad_out.dtype(),
                grad_out.device(),
            )?)]);
        }
        let norm_idx = normalize_take_indices_for_scatter(idx, x.dims()[self.dim])?;
        let idx_expanded = no_grad(|| norm_idx.expand(self.out_shape.dims()))?;
        let mut bcast_self_dims = self.out_shape.dims().to_vec();
        bcast_self_dims[self.dim] = x.dims()[self.dim];
        let zeros = Tensor::zeros(&bcast_self_dims, grad_out.dtype(), grad_out.device())?;
        let scattered = zeros.scatter_add(self.dim as isize, &idx_expanded, grad_out)?;
        let grad_x = reduce_grad_to_shape(&scattered, x.shape())?;
        Ok(vec![Some(grad_x)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct IndexAddBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor)>,
    dim: usize,
    alpha: f64,
}

impl GradNode for IndexAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        let g_self = dst.requires_grad().then(|| grad_out.clone());
        let g_source = if src.requires_grad() {
            let selected = index_select_validated(grad_out, self.dim, idx, src.shape())?;
            let scaled = if self.alpha == 1.0 {
                selected
            } else {
                let scale = scalar_const_f64_like(self.alpha, &selected)?;
                selected.mul(&scale)?
            };
            Some(scaled)
        } else {
            None
        };
        Ok(vec![g_self, g_source])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct IndexCopyBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for IndexCopyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        let g_self = if dst.requires_grad() {
            Some(grad_out.index_fill(self.dim as isize, idx, 0.0)?)
        } else {
            None
        };
        let g_source = if src.requires_grad() {
            Some(index_select_validated(
                grad_out,
                self.dim,
                idx,
                src.shape(),
            )?)
        } else {
            None
        };
        Ok(vec![g_self, g_source])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct IndexFillBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for IndexFillBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, _)| vec![dst.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        Ok(vec![Some(grad_out.index_fill(
            self.dim as isize,
            idx,
            0.0,
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Out-of-place scatter writing elements from `src` into a copy of `self` along `dim`
    /// at positions given by `index`, matching `torch.scatter(self, dim, index, src)`.
    pub fn scatter(&self, dim: isize, index: &Tensor, src: &Tensor) -> FireResult<Tensor> {
        let d = validate_scatter_shapes("scatter", self, dim, index, Some(src))?;
        let buf = Tensor::with_three_views(self, index, src, |vx, vi, vs| {
            fire_backend::run_scatter(vx, d, vi, vs)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad() || src.requires_grad(), || {
            Ok(ScatterBackward {
                state: SavedSlot::new((self.clone(), src.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

    /// Out-of-place scatter filling scalar `value` into a copy of `self` along `dim`
    /// at positions given by `index`, matching `torch.scatter(self, dim, index, value)`.
    pub fn scatter_scalar(&self, dim: isize, index: &Tensor, value: f64) -> FireResult<Tensor> {
        let d = validate_scatter_shapes("scatter_scalar", self, dim, index, None)?;
        let buf = Tensor::with_two_views(self, index, |vx, vi| {
            fire_backend::run_scatter_scalar(vx, d, vi, value)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(ScatterScalarBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

    /// Gathers values along `dim` with negative index normalization and broadcasting across
    /// all non-`dim` axes, matching `torch.take_along_dim(self, indices, dim)`.
    pub fn take_along_dim(&self, indices: &Tensor, dim: isize) -> FireResult<Tensor> {
        validate_same_device("take_along_dim", self, indices)?;
        validate_index_dtype("take_along_dim", indices)?;
        let d_opt = self.shape().resolve_dim_or_scalar(dim)?;
        if indices.rank() != self.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "take_along_dim: input rank {} must match indices rank {}",
                self.rank(),
                indices.rank()
            )));
        }
        let (d, out_shape) = if let Some(d) = d_opt {
            let mut out_dims = Vec::with_capacity(self.rank());
            for k in 0..self.rank() {
                if k == d {
                    out_dims.push(indices.dims()[k]);
                } else {
                    let xd = self.dims()[k];
                    let id = indices.dims()[k];
                    if xd == id {
                        out_dims.push(xd);
                    } else if xd == 1 {
                        out_dims.push(id);
                    } else if id == 1 {
                        out_dims.push(xd);
                    } else {
                        return Err(FireError::ShapeMismatch(format!(
                            "take_along_dim: cannot broadcast non-dim axis {k} ({xd} vs {id}) for shapes {} and {}",
                            self.shape(),
                            indices.shape()
                        )));
                    }
                }
            }
            (d, Shape::try_new(&out_dims)?)
        } else {
            (0, Shape::scalar())
        };

        let buf = Tensor::with_two_views(self, indices, |vx, vi| {
            fire_backend::run_take_along_dim(vx, vi, d)
        })?;
        let raw = Tensor::from_storage_buffer(buf, out_shape.clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(TakeAlongDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(indices)?)),
                dim: d,
                out_shape,
            })
        })
    }

    /// Out-of-place scaled accumulation `out[index] += alpha * source` along `dim`,
    /// matching `torch.index_add(self, dim, index, source, alpha=alpha)`.
    pub fn index_add(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        alpha: f64,
    ) -> FireResult<Tensor> {
        let d = validate_index_1d_source("index_add", self, dim, index, source)?;
        let buf = Tensor::with_three_views(self, index, source, |vx, vi, vs| {
            fire_backend::run_index_add(vx, d, vi, vs, alpha)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad() || source.requires_grad(), || {
            Ok(IndexAddBackward {
                state: SavedSlot::new((self.clone(), source.clone(), SavedTensor::save(index)?)),
                dim: d,
                alpha,
            })
        })
    }

    /// Out-of-place slice copy `out[index] = source` along `dim`,
    /// matching `torch.index_copy(self, dim, index, source)`.
    pub fn index_copy(&self, dim: isize, index: &Tensor, source: &Tensor) -> FireResult<Tensor> {
        let d = validate_index_1d_source("index_copy", self, dim, index, source)?;
        let buf = Tensor::with_three_views(self, index, source, |vx, vi, vs| {
            fire_backend::run_index_copy(vx, d, vi, vs)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad() || source.requires_grad(), || {
            Ok(IndexCopyBackward {
                state: SavedSlot::new((self.clone(), source.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

    /// Out-of-place slice fill `out[index] = value` along `dim`,
    /// matching `torch.index_fill(self, dim, index, value)`.
    pub fn index_fill(&self, dim: isize, index: &Tensor, value: f64) -> FireResult<Tensor> {
        validate_same_device("index_fill", self, index)?;
        validate_index_dtype("index_fill", index)?;
        let d_opt = self.shape().resolve_dim_or_scalar(dim)?;
        if index.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_fill: index must be 0-D or 1-D, got {}",
                index.shape()
            )));
        }
        let d = d_opt.unwrap_or(0);
        let buf = Tensor::with_two_views(self, index, |vx, vi| {
            fire_backend::run_index_fill(vx, d, vi, value)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(IndexFillBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }
}
