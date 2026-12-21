use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::compare::decode_bytes_to_i64;
use crate::tensor::Tensor;

struct CumsumBackward {
    input: SavedSlot<Tensor>,
    dim: usize,
}

impl GradNode for CumsumBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if is_grad_enabled() {
            let d = self.dim as isize;
            let gx = grad_output.flip(&[d])?.cumsum(d)?.flip(&[d])?;
            return Ok(vec![Some(gx)]);
        }
        let buf = grad_output.with_view(|vg| fire_backend::run_cumsum_backward(vg, self.dim))?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            grad_output.shape().clone(),
            grad_output.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct CumprodBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for CumprodBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(inp, _, _)| vec![inp.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_x, saved_y) = self.state.get()?;
        let x = saved_x.check_and_get()?;
        let y = saved_y.check_and_get()?;
        if is_grad_enabled() {
            if x.device() == Device::Meta || x.numel() == 0 {
                return Ok(vec![Some(Tensor::zeros(x.dims(), x.dtype(), x.device())?)]);
            }
            let d = self.dim as isize;
            let y_graph = x.cumprod(d)?;
            let has_zero = no_grad(|| -> FireResult<bool> {
                let zero_cnt = x
                    .eq_scalar(0.0)?
                    .to_dtype(DType::F32)?
                    .sum_dims(&[], false)?;
                Ok(zero_cnt.item_f32()? > 0.0)
            })?;
            if !has_zero {
                let rev_sum = grad_output
                    .mul(&y_graph)?
                    .flip(&[d])?
                    .cumsum(d)?
                    .flip(&[d])?;
                return Ok(vec![Some(rev_sum.div(x)?)]);
            }
            let n = x.dims()[self.dim];
            let mut one_dims = x.dims().to_vec();
            one_dims[self.dim] = 1;
            let ones_slice = Tensor::ones(&one_dims, x.dtype(), x.device())?;
            let mut grad_slices = Vec::with_capacity(n);
            for i in 0..n {
                let g_tail = grad_output.narrow(d, i, n - i)?;
                let suffix = if i + 1 < n {
                    let tail_prod = x.narrow(d, i + 1, n - 1 - i)?.cumprod(d)?;
                    Tensor::cat(&[&ones_slice, &tail_prod], d)?
                } else {
                    ones_slice.clone()
                };
                let weighted = g_tail.mul(&suffix)?.sum_dim(d, true)?;
                let slice_grad = if i == 0 {
                    weighted
                } else {
                    let prefix = y_graph.narrow(d, i - 1, 1)?;
                    weighted.mul(&prefix)?
                };
                grad_slices.push(slice_grad);
            }
            let refs: Vec<&Tensor> = grad_slices.iter().collect();
            return Ok(vec![Some(Tensor::cat(&refs, d)?)]);
        }
        let buf = Tensor::with_three_views(grad_output, x, y, |vg, vx, vy| {
            fire_backend::run_cumprod_backward(vg, vx, vy, self.dim)
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            buf,
            x.shape().clone(),
            x.dtype(),
        ))])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct RollBackward {
    input: SavedSlot<Tensor>,
    shifts: Vec<isize>,
    dims: Option<Vec<isize>>,
}

impl GradNode for RollBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let neg_shifts: Vec<isize> = match &self.dims {
            None => {
                let n = grad_output.numel() as i128;
                self.shifts
                    .iter()
                    .map(|&s| {
                        if n == 0 {
                            0
                        } else {
                            (-(s as i128)).rem_euclid(n) as isize
                        }
                    })
                    .collect()
            }
            Some(ds) => {
                let mut out = Vec::with_capacity(self.shifts.len());
                for (&s, &d) in self.shifts.iter().zip(ds.iter()) {
                    let dim_size = match grad_output.shape().resolve_dim_or_scalar(d)? {
                        Some(u) => grad_output.dims()[u],
                        None => 1,
                    };
                    let neg = if dim_size == 0 {
                        0
                    } else {
                        (-(s as i128)).rem_euclid(dim_size as i128) as isize
                    };
                    out.push(neg);
                }
                out
            }
        };
        let gx = grad_output.roll(&neg_shifts, self.dims.as_deref())?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct FlipBackward {
    input: SavedSlot<Tensor>,
    dims: Vec<isize>,
}

impl GradNode for FlipBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        Ok(vec![Some(grad_output.flip(&self.dims)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct RepeatBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    repeats: Vec<usize>,
}

impl GradNode for RepeatBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        if self.input_shape.numel() == 0 || grad_output.numel() == 0 {
            let z = Tensor::zeros(
                self.input_shape.dims(),
                grad_output.dtype(),
                grad_output.device(),
            )?;
            return Ok(vec![Some(z)]);
        }
        let in_rank = self.input_shape.rank();
        let out_rank = self.repeats.len();
        let pad = out_rank - in_rank;
        let in_dims = self.input_shape.dims();

        let mut interleaved_dims = Vec::with_capacity(out_rank + in_rank);
        let mut sum_axes = Vec::with_capacity(out_rank);
        for (d, &r) in self.repeats.iter().enumerate() {
            if d < pad {
                sum_axes.push(interleaved_dims.len() as isize);
                interleaved_dims.push(r);
            } else {
                let s = in_dims[d - pad];
                if r > 1 {
                    sum_axes.push(interleaved_dims.len() as isize);
                    interleaved_dims.push(r);
                    interleaved_dims.push(s);
                } else {
                    interleaved_dims.push(s);
                }
            }
        }
        if sum_axes.is_empty() {
            return Ok(vec![Some(grad_output.clone())]);
        }
        let gx = grad_output
            .reshape(&interleaved_dims)?
            .sum_dims(&sum_axes, false)?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct DiagonalBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    offset: isize,
    dim1: usize,
    dim2: usize,
}

impl GradNode for DiagonalBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = diagonal_scatter(
            grad_output,
            &self.input_shape,
            self.offset,
            self.dim1,
            self.dim2,
        )?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

struct DiagonalScatterBackward {
    input: SavedSlot<Tensor>,
    offset: isize,
    dim1: usize,
    dim2: usize,
}

impl GradNode for DiagonalScatterBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let gx = grad_output
            .diagonal(self.offset, self.dim1 as isize, self.dim2 as isize)?
            .contiguous()?;
        Ok(vec![Some(gx)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

/// Scatters `src` onto the `(dim1, dim2)` diagonal at `offset` inside a zero-initialized tensor
/// of `target_shape`. Runs natively on CPU and iGPU (zero host fallback via strided `copy_`),
/// and attaches `DiagonalScatterBackward` when autograd is enabled for higher-order differentiation.
fn diagonal_scatter(
    src: &Tensor,
    target_shape: &Shape,
    offset: isize,
    dim1: usize,
    dim2: usize,
) -> FireResult<Tensor> {
    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = Tensor::zeros(target_shape.dims(), src.dtype(), src.device())?;
        if src.numel() > 0 {
            let diag_view = out.diagonal(offset, dim1 as isize, dim2 as isize)?;
            diag_view.copy_(src)?;
        }
        Ok(out)
    })?;

    if is_grad_enabled() && src.requires_grad() && src.dtype().is_floating_point() {
        let node = DiagonalScatterBackward {
            input: SavedSlot::new(src.clone()),
            offset,
            dim1,
            dim2,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    } else {
        Ok(raw_out)
    }
}

impl Tensor {
    /// Cumulative sum of elements along `dim`, matching `torch.cumsum`.
    pub fn cumsum(&self, dim: isize) -> FireResult<Self> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return self.clone_tensor();
        };
        let out_buf = self.with_view(|vx| fire_backend::run_cumsum(vx, d))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(CumsumBackward {
                    input: SavedSlot::new(self.clone()),
                    dim: d,
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Cumulative product of elements along `dim`, matching `torch.cumprod` (with zero-safe backward).
    pub fn cumprod(&self, dim: isize) -> FireResult<Self> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return self.clone_tensor();
        };
        let out_buf = self.with_view(|vx| fire_backend::run_cumprod(vx, d))?;
        let raw_out = Self::from_storage_buffer(out_buf, self.shape().clone(), self.dtype());
        if !is_grad_enabled() || !self.requires_grad() || !self.dtype().is_floating_point() {
            return Ok(raw_out);
        }
        let node = CumprodBackward {
            state: SavedSlot::new((
                self.clone(),
                SavedTensor::save(self)?,
                SavedTensor::save(&raw_out)?,
            )),
            dim: d,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }

    /// Circularly shifts elements along `dims` (or flattened tensor when `dims` is `None`),
    /// matching `torch.roll`.
    pub fn roll(&self, shifts: &[isize], dims: Option<&[isize]>) -> FireResult<Self> {
        if shifts.is_empty() {
            return Err(FireError::InvalidArgument(
                "roll(): shifts cannot be empty".into(),
            ));
        }
        let resolved_dims: Option<Vec<usize>> = match dims {
            None => {
                if shifts.len() != 1 {
                    return Err(FireError::InvalidArgument(format!(
                        "roll(): dims must be specified when {} shifts are given",
                        shifts.len()
                    )));
                }
                None
            }
            Some(ds) => {
                if shifts.len() != ds.len() {
                    return Err(FireError::InvalidArgument(format!(
                        "roll(): shifts length ({}) must match dims length ({})",
                        shifts.len(),
                        ds.len()
                    )));
                }
                let mut r = Vec::with_capacity(ds.len());
                for &d in ds {
                    match self.shape().resolve_dim_or_scalar(d)? {
                        Some(u) => r.push(u),
                        None => r.push(0),
                    }
                }
                Some(r)
            }
        };

        let out_buf =
            self.with_view(|vx| fire_backend::run_roll(vx, shifts, resolved_dims.as_deref()))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(RollBackward {
                    input: SavedSlot::new(self.clone()),
                    shifts: shifts.to_vec(),
                    dims: dims.map(|ds| ds.to_vec()),
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Reverses the order of elements along each unique dimension in `dims`, matching `torch.flip`.
    ///
    /// Duplicate dimensions are rejected with `FireError::InvalidArgument`.
    pub fn flip(&self, dims: &[isize]) -> FireResult<Self> {
        let rank = self.rank();
        let mut seen = vec![false; rank];
        let mut resolved = Vec::with_capacity(dims.len());
        for &d in dims {
            let u = self.shape().resolve_dim(d)?;
            if seen[u] {
                return Err(FireError::InvalidArgument(format!(
                    "flip(): duplicate dimension {d} (resolved {u})"
                )));
            }
            seen[u] = true;
            resolved.push(u);
        }

        let out_buf = self.with_view(|vx| fire_backend::run_flip(vx, &resolved))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(FlipBackward {
                    input: SavedSlot::new(self.clone()),
                    dims: resolved.into_iter().map(|u| u as isize).collect(),
                }))
            } else {
                None
            };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            self.shape().clone(),
            self.dtype(),
            grad_fn,
        ))
    }

    /// Repeats this tensor along each dimension (`repeats.len() >= self.rank()`),
    /// matching `Tensor.repeat`.
    pub fn repeat(&self, repeats: &[usize]) -> FireResult<Self> {
        let in_rank = self.rank();
        let out_rank = repeats.len();
        if out_rank < in_rank {
            return Err(FireError::ShapeMismatch(format!(
                "repeat(): number of repeat dimensions ({out_rank}) cannot be smaller than tensor rank ({in_rank})"
            )));
        }
        let pad = out_rank - in_rank;
        let in_dims = self.dims();
        let mut out_dims = Vec::with_capacity(out_rank);
        for (d, &r) in repeats.iter().enumerate() {
            let sz = if d < pad {
                r
            } else {
                r.checked_mul(in_dims[d - pad]).ok_or_else(|| {
                    FireError::InvalidArgument(format!("repeat(): output dim {d} overflows usize"))
                })?
            };
            out_dims.push(sz);
        }
        let out_shape = Shape::try_new(&out_dims)?;
        let out_buf = self.with_view(|vx| fire_backend::run_repeat(vx, repeats))?;
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(RepeatBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    repeats: repeats.to_vec(),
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

    /// Tiles this tensor according to `reps`, matching `torch.tile` (prepending `1`s when
    /// `reps.len() < self.rank()`, or prepending singleton input dims when `reps.len() > self.rank()`).
    pub fn tile(&self, reps: &[usize]) -> FireResult<Self> {
        let rank = self.rank();
        if reps.len() < rank {
            let mut padded = vec![1usize; rank - reps.len()];
            padded.extend_from_slice(reps);
            self.repeat(&padded)
        } else {
            self.repeat(reps)
        }
    }

    /// Removes dimension `dim` and returns a vector of zero-copy `select` views along it,
    /// matching `torch.unbind`.
    pub fn unbind(&self, dim: isize) -> FireResult<Vec<Self>> {
        let d = self.shape().resolve_dim(dim)?;
        let size = self.dims()[d];
        let mut out = Vec::with_capacity(size);
        for i in 0..size {
            out.push(self.select(d as isize, i as isize)?);
        }
        Ok(out)
    }

    /// Moves dimensions at `source` to positions `destination` (zero-copy `permute` view),
    /// matching `torch.movedim`.
    pub fn movedim(&self, source: &[isize], destination: &[isize]) -> FireResult<Self> {
        if source.len() != destination.len() {
            return Err(FireError::InvalidArgument(format!(
                "movedim(): source length ({}) must match destination length ({})",
                source.len(),
                destination.len()
            )));
        }
        let rank = self.rank();
        let mut src_seen = vec![false; rank];
        let mut dst_seen = vec![false; rank];
        let mut dst_slots: Vec<Option<usize>> = vec![None; rank];

        for (&s_raw, &d_raw) in source.iter().zip(destination) {
            let s = self.shape().resolve_dim(s_raw)?;
            let d = self.shape().resolve_dim(d_raw)?;
            if src_seen[s] {
                return Err(FireError::InvalidArgument(format!(
                    "movedim(): duplicate source dimension {s_raw} (resolved {s})"
                )));
            }
            if dst_seen[d] {
                return Err(FireError::InvalidArgument(format!(
                    "movedim(): duplicate destination dimension {d_raw} (resolved {d})"
                )));
            }
            src_seen[s] = true;
            dst_seen[d] = true;
            dst_slots[d] = Some(s);
        }

        let mut remaining = (0..rank).filter(|&i| !src_seen[i]);
        let mut perm = Vec::with_capacity(rank);
        for slot in dst_slots {
            match slot {
                Some(s) => perm.push(s),
                None => {
                    let next = remaining.next().ok_or_else(|| {
                        FireError::InvalidArgument("movedim(): internal permutation error".into())
                    })?;
                    perm.push(next);
                }
            }
        }
        self.permute(&perm)
    }

    /// Swaps `axis0` and `axis1` via zero-copy `transpose`, matching `torch.swapaxes`.
    pub fn swapaxes(&self, axis0: isize, axis1: isize) -> FireResult<Self> {
        self.transpose(axis0, axis1)
    }

    /// Returns a true zero-copy strided view of the diagonal elements taken along `(dim1, dim2)`
    /// with `offset`, sharing exact backing `Storage` and matching `torch.diagonal` layout verbatim.
    pub fn diagonal(&self, offset: isize, dim1: isize, dim2: isize) -> FireResult<Self> {
        let rank = self.rank();
        if rank < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "diagonal() requires a tensor with at least 2 dimensions, got shape {}",
                self.shape()
            )));
        }
        let d1 = self.shape().resolve_dim(dim1)?;
        let d2 = self.shape().resolve_dim(dim2)?;
        if d1 == d2 {
            return Err(FireError::InvalidArgument(format!(
                "diagonal(): dim1 ({dim1}) and dim2 ({dim2}) cannot be identical"
            )));
        }

        let dims = self.dims();
        let strides = self.strides().as_slice();
        let size1 = dims[d1];
        let size2 = dims[d2];
        let stride1 = strides[d1];
        let stride2 = strides[d2];

        let (diag_size, new_offset) = if offset >= 0 {
            let off = offset as usize;
            let len = size1.min(size2.saturating_sub(off));
            let next_off = if len == 0 {
                self.storage_offset()
            } else {
                let delta = off.checked_mul(stride2).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?;
                self.storage_offset().checked_add(delta).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?
            };
            (len, next_off)
        } else {
            let neg_off = offset.unsigned_abs();
            let len = size2.min(size1.saturating_sub(neg_off));
            let next_off = if len == 0 {
                self.storage_offset()
            } else {
                let delta = neg_off.checked_mul(stride1).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?;
                self.storage_offset().checked_add(delta).ok_or_else(|| {
                    FireError::OutOfBounds("diagonal(): storage offset overflow".into())
                })?
            };
            (len, next_off)
        };

        let mut new_dims = Vec::with_capacity(rank - 1);
        let mut new_strides = Vec::with_capacity(rank - 1);
        for i in 0..rank {
            if i != d1 && i != d2 {
                new_dims.push(dims[i]);
                new_strides.push(strides[i]);
            }
        }
        let diag_stride = stride1
            .checked_add(stride2)
            .ok_or_else(|| FireError::OutOfBounds("diagonal(): diag stride overflow".into()))?;
        new_dims.push(diag_size);
        new_strides.push(diag_stride);

        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                Some(Arc::new(DiagonalBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    offset,
                    dim1: d1,
                    dim2: d2,
                }))
            } else {
                None
            };

        Ok(self.make_view_tensor(
            Shape::from(new_dims),
            Strides::new(&new_strides),
            new_offset,
            grad_fn,
        ))
    }

    /// Constructs a 2D diagonal matrix from a 1D vector or extracts a 1D diagonal from a 2D matrix,
    /// matching `torch.diag`.
    pub fn diag(&self, diagonal: isize) -> FireResult<Self> {
        match self.rank() {
            1 => {
                let n = self.dims()[0];
                let m = n.checked_add(diagonal.unsigned_abs()).ok_or_else(|| {
                    FireError::InvalidArgument("diag(): matrix dimension overflow".into())
                })?;
                let target_shape = Shape::try_new(&[m, m])?;
                diagonal_scatter(self, &target_shape, diagonal, 0, 1)
            }
            2 => self.diagonal(diagonal, 0, 1)?.contiguous(),
            r => Err(FireError::ShapeMismatch(format!(
                "diag() expects a 1D or 2D tensor, got {r}D shape {}",
                self.shape()
            ))),
        }
    }

    /// Computes the sum of the main diagonal of a 2D matrix, matching `torch.trace`.
    pub fn trace(&self) -> FireResult<Self> {
        if self.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "trace() expects a 2D tensor, got {}D shape {}",
                self.rank(),
                self.shape()
            )));
        }
        if self.dtype().is_floating_point() {
            return self.diagonal(0, 0, 1)?.sum_dims(&[], false);
        }
        if self.device() == Device::Meta {
            return Tensor::zeros(&[], DType::I64, Device::Meta);
        }
        crate::record_host_fallback(self.device());
        let diag = self.diagonal(0, 0, 1)?;
        let vals = decode_bytes_to_i64(&diag.to_bytes()?, diag.dtype())?;
        let sum: i64 = vals.into_iter().fold(0i64, i64::wrapping_add);
        Tensor::from_i64(&[sum], &[], self.device())
    }
}
