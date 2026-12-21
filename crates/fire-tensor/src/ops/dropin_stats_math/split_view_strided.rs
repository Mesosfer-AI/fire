//! View, splitting (`hsplit`, `vsplit`, `dsplit`), rank-promotion (`atleast_*d`, `ravel`),
//! and strided view (`as_strided`, overlap detection) helpers.

use std::sync::Arc;

use fire_types::{Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::ops::scalar_const_f64_like;
use crate::tensor::Tensor;

/// Splits `x` along `dim` into `sections` equal-size zero-copy `narrow` views, requiring
/// `x.dims()[dim] % sections == 0` (matching PyTorch `hsplit` / `vsplit` / `dsplit`).
fn split_sections_exact(
    op: &str,
    x: &Tensor,
    dim: usize,
    sections: usize,
) -> FireResult<Vec<Tensor>> {
    if sections == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): number of sections must be > 0"
        )));
    }
    let dim_size = x.dims()[dim];
    if !dim_size.is_multiple_of(sections) {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): dimension {dim} of size {dim_size} is not divisible by {sections}"
        )));
    }
    let sec_len = dim_size / sections;
    let d_i = dim as isize;
    let mut out = Vec::with_capacity(sections);
    for i in 0..sections {
        let start = if sec_len == 0 { 0 } else { i * sec_len };
        out.push(x.narrow(d_i, start, sec_len)?);
    }
    Ok(out)
}

/// Splits `x` along `dim` at explicit boundary `indices`, returning `indices.len() + 1`
/// zero-copy `narrow` views (matching PyTorch `hsplit` / `vsplit` / `dsplit`).
fn split_at_indices(x: &Tensor, dim: usize, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    let dim_size = x.dims()[dim];
    let d_i = dim as isize;
    let mut out = Vec::with_capacity(indices.len() + 1);
    let mut start = 0usize;
    for &raw_end in indices {
        let end = raw_end.min(dim_size);
        let len = end.saturating_sub(start);
        let safe_start = if len == 0 { 0 } else { start };
        out.push(x.narrow(d_i, safe_start, len)?);
        start = end;
    }
    let tail_len = dim_size.saturating_sub(start);
    let safe_start = if tail_len == 0 { 0 } else { start };
    out.push(x.narrow(d_i, safe_start, tail_len)?);
    Ok(out)
}

#[inline]
fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Checks whether a strided tensor layout maps more than one logical coordinate to the same
/// physical storage slot (pure metadata inspection; reads no tensor buffer data).
pub(crate) fn layout_has_overlap(shape: &Shape, strides: &Strides, offset: usize) -> bool {
    let numel = shape.numel();
    if numel <= 1 {
        return false;
    }
    if strides.is_contiguous(shape) {
        return false;
    }

    // Collect non-singleton `(stride, dim)` axes inline up to rank 8 (zero heap allocation for
    // typical tensors) while catching zero-stride broadcast axes immediately.
    let mut stack_axes = [(0usize, 0usize); 8];
    let mut stack_len = 0usize;
    let mut heap_axes: Vec<(usize, usize)> = Vec::new();
    for (&d, &s) in shape.dims().iter().zip(strides.as_slice()) {
        if d <= 1 {
            continue;
        }
        if s == 0 {
            return true;
        }
        if heap_axes.is_empty() && stack_len < stack_axes.len() {
            stack_axes[stack_len] = (s, d);
            stack_len += 1;
        } else {
            if heap_axes.is_empty() {
                heap_axes.reserve(shape.rank());
                heap_axes.extend_from_slice(&stack_axes[..stack_len]);
            }
            heap_axes.push((s, d));
        }
    }
    let axes: &mut [(usize, usize)] = if heap_axes.is_empty() {
        &mut stack_axes[..stack_len]
    } else {
        heap_axes.as_mut_slice()
    };
    axes.sort_unstable_by_key(|&(s, _)| s);

    // O(rank log rank) disjoint-interval check: handles transpose, t, permute, narrow, slice,
    // select, diagonal, view_as_real, and non-overlapping unfold with zero heap allocation.
    let mut max_offset = 0usize;
    let mut disjoint = true;
    for &(s, d) in axes.iter() {
        if s <= max_offset {
            disjoint = false;
            break;
        }
        let Some(span) = (d - 1)
            .checked_mul(s)
            .and_then(|v| max_offset.checked_add(v))
        else {
            return true;
        };
        max_offset = span;
    }
    if disjoint {
        return false;
    }

    // O(rank^2) pairwise gcd overlap check: exact for all 2-axis layouts and catches overlapping
    // unfold / 2-axis overlapping as_strided views with zero allocation even for huge Meta tensors.
    for i in 0..axes.len() {
        let (si, di) = axes[i];
        for &(sj, dj) in &axes[(i + 1)..] {
            let g = gcd_usize(si, sj);
            let a = sj / g;
            let b = si / g;
            if a < di && b < dj {
                return true;
            }
        }
    }
    if axes.len() <= 2 {
        return false;
    }

    // Bounded fallback for >= 3-axis interleaved layouts without pairwise overlap: never OOM.
    if numel > 65_536 {
        return true;
    }
    let mut seen = std::collections::HashSet::with_capacity(numel.min(4096));
    for flat in 0..numel {
        let pos = strides.offset_for_flat(shape, offset, flat);
        if !seen.insert(pos) {
            return true;
        }
    }
    false
}

/// Computes `I64` physical storage indices for every logical element of `(shape, strides, offset)`.
fn build_physical_indices(
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    device: Device,
) -> FireResult<Tensor> {
    let numel = shape.numel();
    let mut phys = Vec::with_capacity(numel);
    for flat in 0..numel {
        let p = strides.offset_for_flat(shape, offset, flat);
        let p_i64 = i64::try_from(p).map_err(|_| {
            FireError::InvalidArgument(format!("as_strided(): storage index {p} overflows i64"))
        })?;
        phys.push(p_i64);
    }
    Tensor::from_i64(&phys, &[numel], device)
}

/// Analytical reverse-mode backward for `as_strided`: scatter-adds `grad_output` across physical
/// storage slots (handling arbitrary overlapping strides and offsets accurately) and projects back
/// to the input view's geometry with zero OpenCL iGPU fallback.
struct AsStridedBackward {
    input: SavedSlot<Tensor>,
    input_shape: Shape,
    input_strides: Strides,
    input_offset: usize,
    storage_numel: usize,
    out_shape: Shape,
    out_strides: Strides,
    out_offset: usize,
}

impl AsStridedBackward {
    fn backward_real(&self, grad_real: &Tensor) -> FireResult<Tensor> {
        let dev = grad_real.device();
        let dt = grad_real.dtype();
        let out_numel = self.out_shape.numel();
        let in_numel = self.input_shape.numel();

        let out_phys =
            build_physical_indices(&self.out_shape, &self.out_strides, self.out_offset, dev)?;
        let grad_flat = grad_real.reshape(&[out_numel])?;
        let mut grad_storage =
            Tensor::zeros(&[self.storage_numel], dt, dev)?.scatter_add(0, &out_phys, &grad_flat)?;

        if self.input_offset == 0
            && self.input_strides.is_contiguous(&self.input_shape)
            && in_numel == self.storage_numel
        {
            return grad_storage.reshape(self.input_shape.dims());
        }

        if layout_has_overlap(&self.input_shape, &self.input_strides, self.input_offset) {
            let mult = no_grad(|| -> FireResult<Tensor> {
                let in_phys = build_physical_indices(
                    &self.input_shape,
                    &self.input_strides,
                    self.input_offset,
                    dev,
                )?;
                let ones = Tensor::ones(&[in_numel], dt, dev)?;
                let raw_mult = Tensor::zeros(&[self.storage_numel], dt, dev)?
                    .scatter_add(0, &in_phys, &ones)?;
                let one_s = scalar_const_f64_like(1.0, &raw_mult)?;
                raw_mult.maximum(&one_s)
            })?;
            grad_storage = grad_storage.div(&mult)?;
        }

        grad_storage
            .as_strided(
                self.input_shape.dims(),
                self.input_strides.as_slice(),
                Some(self.input_offset),
            )?
            .contiguous()
    }
}

impl GradNode for AsStridedBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.input.with_ref(|t| vec![t.clone()]).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let dev = grad_output.device();
        let dt = grad_output.dtype();
        let out_numel = self.out_shape.numel();
        let in_numel = self.input_shape.numel();
        if dev == Device::Meta || out_numel == 0 || in_numel == 0 || self.storage_numel == 0 {
            return Ok(vec![Some(Tensor::zeros(self.input_shape.dims(), dt, dev)?)]);
        }
        if dt.is_complex() {
            let g_re = self.backward_real(&grad_output.real()?)?;
            let g_im = self.backward_real(&grad_output.imag()?)?;
            return Ok(vec![Some(crate::ops::complex_fft::complex(&g_re, &g_im)?)]);
        }
        Ok(vec![Some(self.backward_real(grad_output)?)])
    }

    fn release_variables(&self) {
        self.input.release();
    }
}

impl Tensor {
    /// Horizontally splits `self` into `sections` equal views (`dim = 0` for 1-D, `dim = 1` for
    /// rank >= 2; rejects 0-D), matching `torch.hsplit(input, sections)`.
    pub fn hsplit_sections(&self, sections: usize) -> FireResult<Vec<Self>> {
        if self.rank() == 0 {
            return Err(FireError::InvalidArgument(
                "hsplit(): requires a tensor with at least 1 dimension, got 0-D".into(),
            ));
        }
        let dim = if self.rank() == 1 { 0 } else { 1 };
        split_sections_exact("hsplit", self, dim, sections)
    }

    /// Horizontally splits `self` at explicit boundary `indices` (`dim = 0` for 1-D, `dim = 1` for
    /// rank >= 2; rejects 0-D), matching `torch.hsplit(input, indices)`.
    pub fn hsplit_indices(&self, indices: &[usize]) -> FireResult<Vec<Self>> {
        if self.rank() == 0 {
            return Err(FireError::InvalidArgument(
                "hsplit(): requires a tensor with at least 1 dimension, got 0-D".into(),
            ));
        }
        let dim = if self.rank() == 1 { 0 } else { 1 };
        split_at_indices(self, dim, indices)
    }

    /// Vertically splits `self` along `dim = 0` into `sections` equal views (requires rank >= 2),
    /// matching `torch.vsplit(input, sections)`.
    pub fn vsplit_sections(&self, sections: usize) -> FireResult<Vec<Self>> {
        if self.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "vsplit(): requires a tensor with at least 2 dimensions, got {}D",
                self.rank()
            )));
        }
        split_sections_exact("vsplit", self, 0, sections)
    }

    /// Vertically splits `self` along `dim = 0` at explicit boundary `indices` (requires rank >= 2),
    /// matching `torch.vsplit(input, indices)`.
    pub fn vsplit_indices(&self, indices: &[usize]) -> FireResult<Vec<Self>> {
        if self.rank() < 2 {
            return Err(FireError::InvalidArgument(format!(
                "vsplit(): requires a tensor with at least 2 dimensions, got {}D",
                self.rank()
            )));
        }
        split_at_indices(self, 0, indices)
    }

    /// Depth-splits `self` along `dim = 2` into `sections` equal views (requires rank >= 3),
    /// matching `torch.dsplit(input, sections)`.
    pub fn dsplit_sections(&self, sections: usize) -> FireResult<Vec<Self>> {
        if self.rank() < 3 {
            return Err(FireError::InvalidArgument(format!(
                "dsplit(): requires a tensor with at least 3 dimensions, got {}D",
                self.rank()
            )));
        }
        split_sections_exact("dsplit", self, 2, sections)
    }

    /// Depth-splits `self` along `dim = 2` at explicit boundary `indices` (requires rank >= 3),
    /// matching `torch.dsplit(input, indices)`.
    pub fn dsplit_indices(&self, indices: &[usize]) -> FireResult<Vec<Self>> {
        if self.rank() < 3 {
            return Err(FireError::InvalidArgument(format!(
                "dsplit(): requires a tensor with at least 3 dimensions, got {}D",
                self.rank()
            )));
        }
        split_at_indices(self, 2, indices)
    }

    /// Returns a zero-copy view with at least 1 dimension (`[] -> [1]`), matching `torch.atleast_1d`.
    pub fn atleast_1d(&self) -> FireResult<Self> {
        if self.rank() == 0 {
            self.unsqueeze(0)
        } else {
            Ok(self.clone())
        }
    }

    /// Returns a zero-copy view with at least 2 dimensions (`[] -> [1, 1]`, `[N] -> [1, N]`),
    /// matching `torch.atleast_2d`.
    pub fn atleast_2d(&self) -> FireResult<Self> {
        match self.rank() {
            0 => self.unsqueeze(0)?.unsqueeze(0),
            1 => self.unsqueeze(0),
            _ => Ok(self.clone()),
        }
    }

    /// Returns a zero-copy view with at least 3 dimensions (`[] -> [1, 1, 1]`, `[N] -> [1, N, 1]`,
    /// `[H, W] -> [H, W, 1]`), matching `torch.atleast_3d`.
    pub fn atleast_3d(&self) -> FireResult<Self> {
        match self.rank() {
            0 => self.unsqueeze(0)?.unsqueeze(0)?.unsqueeze(0),
            1 => self.unsqueeze(0)?.unsqueeze(2),
            2 => self.unsqueeze(2),
            _ => Ok(self.clone()),
        }
    }

    /// Returns a 1-D zero-copy view when `self` is contiguous, or a contiguous 1-D reshaped copy
    /// otherwise, matching `torch.ravel`.
    pub fn ravel(&self) -> FireResult<Self> {
        self.reshape(&[self.numel()])
    }

    /// Constructs a zero-copy strided view sharing `self`'s backing storage with explicit `size`,
    /// `stride`, and optional `storage_offset` (defaulting to `self.storage_offset()`), with
    /// overlap-accurate reverse-mode autograd matching `torch.as_strided`.
    pub fn as_strided(
        &self,
        size: &[usize],
        stride: &[usize],
        storage_offset: Option<usize>,
    ) -> FireResult<Self> {
        if size.len() != stride.len() {
            return Err(FireError::InvalidArgument(format!(
                "as_strided(): size length ({}) must match stride length ({})",
                size.len(),
                stride.len()
            )));
        }
        let target_shape = Shape::try_new(size)?;
        let offset = storage_offset.unwrap_or_else(|| self.storage_offset());
        let storage_numel = self.storage_numel();
        let numel = target_shape.checked_numel()?;

        if numel > 0 {
            let mut max_idx = offset;
            for (&sz, &st) in size.iter().zip(stride.iter()) {
                let span = sz.saturating_sub(1).checked_mul(st).ok_or_else(|| {
                    FireError::InvalidArgument("as_strided(): stride span overflow".into())
                })?;
                max_idx = max_idx.checked_add(span).ok_or_else(|| {
                    FireError::InvalidArgument("as_strided(): storage index overflow".into())
                })?;
            }
            if max_idx >= storage_numel {
                return Err(FireError::InvalidArgument(format!(
                    "as_strided(): max accessed storage index {max_idx} exceeds storage capacity {storage_numel}"
                )));
            }
        } else if offset > storage_numel {
            return Err(FireError::InvalidArgument(format!(
                "as_strided(): storage offset {offset} exceeds storage capacity {storage_numel}"
            )));
        }

        let target_strides = Strides::new(stride);
        let grad_fn: Option<Arc<dyn GradNode>> =
            if is_grad_enabled() && self.requires_grad() && self.dtype().supports_autograd() {
                Some(Arc::new(AsStridedBackward {
                    input: SavedSlot::new(self.clone()),
                    input_shape: self.shape().clone(),
                    input_strides: self.strides().clone(),
                    input_offset: self.storage_offset(),
                    storage_numel,
                    out_shape: target_shape.clone(),
                    out_strides: target_strides.clone(),
                    out_offset: offset,
                }))
            } else {
                None
            };

        Ok(self.make_view_tensor(target_shape, target_strides, offset, grad_fn))
    }
}

/// Free-function wrapper for [`Tensor::hsplit_sections`].
pub fn hsplit_sections(x: &Tensor, sections: usize) -> FireResult<Vec<Tensor>> {
    x.hsplit_sections(sections)
}

/// Free-function wrapper for [`Tensor::hsplit_indices`].
pub fn hsplit_indices(x: &Tensor, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    x.hsplit_indices(indices)
}

/// Free-function wrapper for [`Tensor::vsplit_sections`].
pub fn vsplit_sections(x: &Tensor, sections: usize) -> FireResult<Vec<Tensor>> {
    x.vsplit_sections(sections)
}

/// Free-function wrapper for [`Tensor::vsplit_indices`].
pub fn vsplit_indices(x: &Tensor, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    x.vsplit_indices(indices)
}

/// Free-function wrapper for [`Tensor::dsplit_sections`].
pub fn dsplit_sections(x: &Tensor, sections: usize) -> FireResult<Vec<Tensor>> {
    x.dsplit_sections(sections)
}

/// Free-function wrapper for [`Tensor::dsplit_indices`].
pub fn dsplit_indices(x: &Tensor, indices: &[usize]) -> FireResult<Vec<Tensor>> {
    x.dsplit_indices(indices)
}

/// Free-function wrapper for [`Tensor::atleast_1d`].
pub fn atleast_1d(x: &Tensor) -> FireResult<Tensor> {
    x.atleast_1d()
}

/// Free-function wrapper for [`Tensor::atleast_2d`].
pub fn atleast_2d(x: &Tensor) -> FireResult<Tensor> {
    x.atleast_2d()
}

/// Free-function wrapper for [`Tensor::atleast_3d`].
pub fn atleast_3d(x: &Tensor) -> FireResult<Tensor> {
    x.atleast_3d()
}

/// Free-function wrapper for [`Tensor::ravel`].
pub fn ravel(x: &Tensor) -> FireResult<Tensor> {
    x.ravel()
}

/// Free-function wrapper for [`Tensor::as_strided`].
pub fn as_strided(
    x: &Tensor,
    size: &[usize],
    stride: &[usize],
    storage_offset: Option<usize>,
) -> FireResult<Tensor> {
    x.as_strided(size, stride, storage_offset)
}
