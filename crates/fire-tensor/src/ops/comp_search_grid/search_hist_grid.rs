use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::ops::compare::decode_bytes_to_i64;
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::factories::encode_scalar_i64;
use crate::tensor::{checked_byte_len, Tensor};

/// Bin specification for [`histogram`], matching `torch.histogram(input, bins=...)`.
#[derive(Debug, Clone, Copy)]
pub enum HistogramBins<'a> {
    /// Number of equal-width bins spanning `range` (or `[min(input), max(input)]`).
    Count(usize),
    /// Explicit monotonically non-decreasing 1-D tensor of `B + 1` bin edges.
    Edges(&'a Tensor),
}

/// Coordinate indexing convention for [`meshgrid`], matching `torch.meshgrid(..., indexing=...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshgridIndexing {
    /// Matrix indexing (`"ij"`): output grid `k` varies along dimension `k`.
    Ij,
    /// Cartesian indexing (`"xy"`): swaps the first two dimensions when `tensors.len() >= 2`.
    Xy,
}

struct BlockDiagBackward {
    inputs: SavedSlot<Vec<Tensor>>,
    orig_shapes: Vec<Shape>,
    spans: Vec<(usize, usize, usize, usize)>,
}

impl GradNode for BlockDiagBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.inputs.with_ref(Clone::clone).unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let inputs = self.inputs.get()?;
        let mut grads = Vec::with_capacity(inputs.len());
        for ((inp, orig_shape), &(r_off, r_len, c_off, c_len)) in
            inputs.iter().zip(&self.orig_shapes).zip(&self.spans)
        {
            if inp.requires_grad() {
                let slice = grad_output
                    .narrow(0, r_off, r_len)?
                    .narrow(1, c_off, c_len)?;
                let g = if orig_shape.rank() == 2 {
                    slice
                } else {
                    slice.reshape(orig_shape.dims())?
                };
                grads.push(Some(g));
            } else {
                grads.push(None);
            }
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.inputs.release();
    }
}

/// Finds insertion indices in `sorted_sequence` that preserve sorted order for each element in
/// `values` (`right = false` lower bound, `right = true` upper bound), matching
/// `torch.searchsorted`.
///
/// Returns `DType::I32` when `out_int32` is `true`, otherwise `DType::I64`, with the exact shape
/// of `values`. Executes natively on CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn searchsorted(
    sorted_sequence: &Tensor,
    values: &Tensor,
    out_int32: bool,
    right: bool,
) -> FireResult<Tensor> {
    let out_buf = Tensor::with_two_views(sorted_sequence, values, |vb, vv| {
        fire_backend::run_searchsorted(vb, vv, right, out_int32)
    })?;
    let out_dtype = if out_int32 { DType::I32 } else { DType::I64 };
    Ok(Tensor::from_storage_buffer(
        out_buf,
        values.shape().clone(),
        out_dtype,
    ))
}

/// Returns the bucket indices for each value in `input` according to 1-D sorted `boundaries`,
/// matching `torch.bucketize`.
///
/// Rejects non-1-D `boundaries` with `FireError::ShapeMismatch`. Executes natively on CPU,
/// OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn bucketize(
    input: &Tensor,
    boundaries: &Tensor,
    out_int32: bool,
    right: bool,
) -> FireResult<Tensor> {
    if boundaries.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "bucketize(): boundaries tensor must be 1D, got shape {}",
            boundaries.shape()
        )));
    }
    searchsorted(boundaries, input, out_int32, right)
}

/// Computes the 1-D uniform histogram of `input` into `bins` equal-width bins over `[min, max]`
/// (auto-ranging from finite inputs when `min == 0.0 && max == 0.0`), matching `torch.histc`.
///
/// Executes natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn histc(input: &Tensor, bins: usize, min: f64, max: f64) -> FireResult<Tensor> {
    let out_buf = input.with_view(|vx| fire_backend::run_histc(vx, bins, min, max))?;
    Ok(Tensor::from_storage_buffer(
        out_buf,
        Shape::new(&[bins]),
        input.dtype(),
    ))
}

/// Computes a general 1-D histogram `(hist, bin_edges)` supporting uniform bin counts (with
/// optional `range`) or explicit monotonic `bin_edges`, optional element `weight`, and
/// probability `density` normalization, matching `torch.histogram`.
///
/// Executes natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0` for `F32`/`F16`/`BF16`),
/// and Meta.
pub fn histogram(
    input: &Tensor,
    bins: HistogramBins<'_>,
    range: Option<(f64, f64)>,
    weight: Option<&Tensor>,
    density: bool,
) -> FireResult<(Tensor, Tensor)> {
    let mut lock_tensors: Vec<&Tensor> = Vec::with_capacity(3);
    lock_tensors.push(input);
    let edges_idx = match bins {
        HistogramBins::Edges(e) => {
            let idx = lock_tensors.len();
            lock_tensors.push(e);
            Some(idx)
        }
        HistogramBins::Count(_) => None,
    };
    let weight_idx = match weight {
        Some(w) => {
            let idx = lock_tensors.len();
            lock_tensors.push(w);
            Some(idx)
        }
        None => None,
    };
    let num_bins = match bins {
        HistogramBins::Count(n) => n,
        HistogramBins::Edges(_) => 0,
    };

    let (hist_buf, edges_buf) = Tensor::with_views(&lock_tensors, |views| {
        let vin = *views
            .first()
            .ok_or_else(|| FireError::BackendError("histogram: missing input view".into()))?;
        let vedges = match edges_idx {
            Some(i) => Some(*views.get(i).ok_or_else(|| {
                FireError::BackendError("histogram: missing bin_edges view".into())
            })?),
            None => None,
        };
        let vweight =
            match weight_idx {
                Some(i) => Some(*views.get(i).ok_or_else(|| {
                    FireError::BackendError("histogram: missing weight view".into())
                })?),
                None => None,
            };
        fire_backend::run_histogram(vin, vedges, num_bins, range, vweight, density)
    })?;

    let b_count = match bins {
        HistogramBins::Count(n) => n,
        HistogramBins::Edges(e) => e.numel().saturating_sub(1),
    };
    let dtype = input.dtype();
    Ok((
        Tensor::from_storage_buffer(hist_buf, Shape::new(&[b_count]), dtype),
        Tensor::from_storage_buffer(edges_buf, Shape::new(&[b_count + 1]), dtype),
    ))
}

/// Tests whether each element of `elements` is present in `test_elements` (or absent when
/// `invert = true`), returning a `DType::Bool` tensor of `elements.shape()`, matching `torch.isin`.
///
/// Executes natively across CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta.
pub fn isin(
    elements: &Tensor,
    test_elements: &Tensor,
    _assume_unique: bool,
    invert: bool,
) -> FireResult<Tensor> {
    let out_buf = Tensor::with_two_views(elements, test_elements, |ve, vt| {
        fire_backend::run_isin(ve, vt, invert)
    })?;
    Ok(Tensor::from_storage_buffer(
        out_buf,
        elements.shape().clone(),
        DType::Bool,
    ))
}

/// Constructs coordinate grids from 0-D or 1-D input tensors using zero-copy `unsqueeze` +
/// `expand` views, matching `torch.meshgrid(*tensors, indexing=...)`.
///
/// Preserves full autograd and executes with zero data copies or OpenCL iGPU fallbacks.
pub fn meshgrid(tensors: &[&Tensor], indexing: MeshgridIndexing) -> FireResult<Vec<Tensor>> {
    let Some(&first) = tensors.first() else {
        return Err(FireError::InvalidArgument(
            "meshgrid(): expects a non-empty list of 0D or 1D tensors".into(),
        ));
    };
    let mut normalized = Vec::with_capacity(tensors.len());
    for (idx, &t) in tensors.iter().enumerate() {
        validate_same_device("meshgrid", first, t)?;
        validate_same_dtype("meshgrid", first, t)?;
        if t.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "meshgrid(): input {idx} must be 0D or 1D, got shape {}",
                t.shape()
            )));
        }
        normalized.push(if t.rank() == 0 {
            t.unsqueeze(0)?
        } else {
            t.clone()
        });
    }

    let k = normalized.len();
    let mut grid_shape: Vec<usize> = normalized.iter().map(|t| t.dims()[0]).collect();
    let mut axis_map: Vec<usize> = (0..k).collect();
    if indexing == MeshgridIndexing::Xy && k >= 2 {
        grid_shape.swap(0, 1);
        axis_map.swap(0, 1);
    }

    let mut out = Vec::with_capacity(k);
    for (i, t) in normalized.into_iter().enumerate() {
        let target_axis = axis_map[i];
        let mut cur = t;
        for _ in 0..target_axis {
            cur = cur.unsqueeze(0)?;
        }
        for _ in (target_axis + 1)..k {
            cur = cur.unsqueeze(-1)?;
        }
        out.push(cur.expand(&grid_shape)?);
    }
    Ok(out)
}

/// Computes the Cartesian product of 1-D input tensors, matching `torch.cartesian_prod`.
///
/// For a single 1-D tensor `[N]`, returns an independent clone of shape `[N]`. For `K >= 2`
/// 1-D tensors, returns shape `[N_0 * ... * N_{K-1}, K]` via `meshgrid(Ij)` + `stack`,
/// preserving full autograd and native OpenCL iGPU execution (`cpu_fallback_ops == 0`).
pub fn cartesian_prod(tensors: &[&Tensor]) -> FireResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Err(FireError::InvalidArgument(
            "cartesian_prod(): expects a non-empty list of 1D tensors".into(),
        ));
    };
    for (idx, &t) in tensors.iter().enumerate() {
        if t.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "cartesian_prod(): input {idx} must be 1D, got shape {}",
                t.shape()
            )));
        }
    }
    if tensors.len() == 1 {
        return first.clone_tensor();
    }

    let grids = meshgrid(tensors, MeshgridIndexing::Ij)?;
    let mut total_rows = 1usize;
    for &t in tensors {
        total_rows = total_rows.checked_mul(t.dims()[0]).ok_or_else(|| {
            FireError::InvalidArgument("cartesian_prod(): output row count overflow".into())
        })?;
    }
    let grid_refs: Vec<&Tensor> = grids.iter().collect();
    let stacked = Tensor::stack(&grid_refs, -1)?;
    stacked.reshape(&[total_rows, tensors.len()])
}

/// Creates a 2-D block-diagonal matrix from 0-D, 1-D, or 2-D tensors, matching
/// `torch.block_diag`.
///
/// Promotes 0-D scalars `[]` to `[1, 1]` and 1-D vectors `[N]` to `[1, N]`. Executes natively on
/// CPU, OpenCL iGPU (`cpu_fallback_ops == 0` via strided device copy), and Meta, with full first-
/// and higher-order autograd.
pub fn block_diag(tensors: &[&Tensor]) -> FireResult<Tensor> {
    let Some(&first) = tensors.first() else {
        return Tensor::zeros(&[1, 0], DType::F32, Device::Cpu);
    };

    let device = first.device();
    let mut common_dtype = first.dtype();
    let mut total_rows = 0usize;
    let mut total_cols = 0usize;
    let mut orig_shapes = Vec::with_capacity(tensors.len());
    let mut spans = Vec::with_capacity(tensors.len());

    for (idx, &t) in tensors.iter().enumerate() {
        validate_same_device("block_diag", first, t)?;
        common_dtype = DType::promote(common_dtype, t.dtype());
        let (r, c) = match t.rank() {
            0 => (1, 1),
            1 => (1, t.dims()[0]),
            2 => (t.dims()[0], t.dims()[1]),
            rank => {
                return Err(FireError::ShapeMismatch(format!(
                    "block_diag(): input {idx} must be 0D, 1D, or 2D, got {rank}D shape {}",
                    t.shape()
                )));
            }
        };
        spans.push((total_rows, r, total_cols, c));
        orig_shapes.push(t.shape().clone());
        total_rows = total_rows.checked_add(r).ok_or_else(|| {
            FireError::InvalidArgument("block_diag(): total row count overflow".into())
        })?;
        total_cols = total_cols.checked_add(c).ok_or_else(|| {
            FireError::InvalidArgument("block_diag(): total column count overflow".into())
        })?;
    }

    let mut promoted = Vec::with_capacity(tensors.len());
    for &t in tensors {
        if t.dtype() == common_dtype {
            promoted.push(t.clone());
        } else if common_dtype.is_complex() && t.dtype().supports_autograd() {
            let target_real = common_dtype.real_dtype();
            if t.dtype().is_complex() {
                let re = t.real()?.to_dtype(target_real)?;
                let im = t.imag()?.to_dtype(target_real)?;
                promoted.push(crate::ops::complex_fft::complex(&re, &im)?);
            } else {
                let re = if t.dtype() == target_real {
                    t.clone()
                } else {
                    t.to_dtype(target_real)?
                };
                let im = Tensor::zeros(re.dims(), target_real, re.device())?;
                promoted.push(crate::ops::complex_fft::complex(&re, &im)?);
            }
        } else if common_dtype.supports_autograd() {
            promoted.push(t.to_dtype(common_dtype)?);
        } else {
            promoted.push(no_grad(|| t.to_dtype(common_dtype))?);
        }
    }

    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = Tensor::zeros(&[total_rows, total_cols], common_dtype, device)?;
        for (t, &(r_off, r_len, c_off, c_len)) in promoted.iter().zip(&spans) {
            if r_len == 0 || c_len == 0 {
                continue;
            }
            let block_2d = match t.rank() {
                0 => t.unsqueeze(0)?.unsqueeze(0)?,
                1 => t.unsqueeze(0)?,
                _ => t.clone(),
            };
            let dst = out.narrow(0, r_off, r_len)?.narrow(1, c_off, c_len)?;
            dst.copy_(&block_2d)?;
        }
        Ok(out)
    })?;

    if is_grad_enabled()
        && common_dtype.supports_autograd()
        && promoted.iter().any(Tensor::requires_grad)
    {
        let node = BlockDiagBackward {
            inputs: SavedSlot::new(promoted),
            orig_shapes,
            spans,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    } else {
        Ok(raw_out)
    }
}

/// Generates a Vandermonde matrix `[M, N]` from a 1-D tensor `x` of length `M` (where
/// `N = n.unwrap_or(M)`), matching `torch.vander`.
///
/// Columns hold powers `[x^0, x^1, ..., x^{N-1}]` when `increasing = true`, or descending powers
/// `[x^{N-1}, ..., x^1, x^0]` when `increasing = false`. Uses logarithmic-depth non-mutating
/// multiplications and `stack` for floating-point/complex inputs, providing full first- and
/// higher-order autograd (`gradcheck`-verified even at `x = 0.0`) and native OpenCL iGPU execution
/// (`cpu_fallback_ops == 0`).
pub fn vander(x: &Tensor, n: Option<usize>, increasing: bool) -> FireResult<Tensor> {
    if x.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "vander(): expects a 1D tensor, got shape {}",
            x.shape()
        )));
    }
    let m = x.dims()[0];
    let cols = n.unwrap_or(m);
    let dt = x.dtype();
    let device = x.device();

    if dt.is_floating_point() || dt.is_complex() {
        if cols == 0 {
            return Tensor::zeros(&[m, 0], dt, device);
        }
        if cols == 1 {
            return Tensor::ones(&[m, 1], dt, device);
        }
        let mut powers: Vec<Tensor> = Vec::with_capacity(cols);
        powers.push(Tensor::ones(&[m], dt, device)?);
        powers.push(x.clone());
        for k in 2..cols {
            let half = k / 2;
            let p = powers[half].mul(&powers[k - half])?;
            powers.push(p);
        }
        if !increasing {
            powers.reverse();
        }
        let col_refs: Vec<&Tensor> = powers.iter().collect();
        return Tensor::stack(&col_refs, 1);
    }

    if !(dt.is_integer() || dt == DType::Bool) {
        return Err(FireError::DTypeMismatch(format!(
            "vander(): unsupported dtype {dt}"
        )));
    }
    let out_dtype = DType::I64;
    let out_shape = Shape::try_new(&[m, cols])?;
    if device == Device::Meta || m == 0 || cols == 0 {
        return Tensor::zeros(out_shape.dims(), out_dtype, device);
    }

    crate::record_host_fallback(device);
    let xs = decode_bytes_to_i64(&x.to_bytes()?, dt)?;
    let total = out_shape.checked_numel()?;
    let mut bytes = Vec::with_capacity(checked_byte_len(total, out_dtype)?);
    let mut row_pows = vec![1i64; cols];
    for &xv in &xs {
        let mut acc = 1i64;
        for slot in &mut row_pows {
            *slot = acc;
            acc = acc.wrapping_mul(xv);
        }
        if increasing {
            for &val in &row_pows {
                let (pat, w) = encode_scalar_i64(val, out_dtype);
                bytes.extend_from_slice(&pat[..w]);
            }
        } else {
            for &val in row_pows.iter().rev() {
                let (pat, w) = encode_scalar_i64(val, out_dtype);
                bytes.extend_from_slice(&pat[..w]);
            }
        }
    }
    Tensor::from_bytes(&bytes, &[m, cols], out_dtype, device)
}

impl Tensor {
    /// Binary search along the innermost dimension of `self`, matching `torch.searchsorted`.
    pub fn searchsorted(&self, values: &Tensor, out_int32: bool, right: bool) -> FireResult<Self> {
        searchsorted(self, values, out_int32, right)
    }

    /// Bucketizes elements of `self` into 1-D sorted `boundaries`, matching `torch.bucketize`.
    pub fn bucketize(&self, boundaries: &Tensor, out_int32: bool, right: bool) -> FireResult<Self> {
        bucketize(self, boundaries, out_int32, right)
    }

    /// Uniform 1-D histogram matching `torch.histc`.
    pub fn histc(&self, bins: usize, min: f64, max: f64) -> FireResult<Self> {
        histc(self, bins, min, max)
    }

    /// General 1-D histogram `(hist, bin_edges)` matching `torch.histogram`.
    pub fn histogram(
        &self,
        bins: HistogramBins<'_>,
        range: Option<(f64, f64)>,
        weight: Option<&Tensor>,
        density: bool,
    ) -> FireResult<(Self, Self)> {
        histogram(self, bins, range, weight, density)
    }

    /// Elementwise set membership matching `torch.isin`.
    pub fn isin(
        &self,
        test_elements: &Tensor,
        assume_unique: bool,
        invert: bool,
    ) -> FireResult<Self> {
        isin(self, test_elements, assume_unique, invert)
    }

    /// Coordinate grid builder matching `torch.meshgrid`.
    pub fn meshgrid(tensors: &[&Tensor], indexing: MeshgridIndexing) -> FireResult<Vec<Self>> {
        meshgrid(tensors, indexing)
    }

    /// Cartesian product of 1-D tensors matching `torch.cartesian_prod`.
    pub fn cartesian_prod(tensors: &[&Tensor]) -> FireResult<Self> {
        cartesian_prod(tensors)
    }

    /// Block-diagonal matrix builder matching `torch.block_diag`.
    pub fn block_diag(tensors: &[&Tensor]) -> FireResult<Self> {
        block_diag(tensors)
    }

    /// Vandermonde matrix builder matching `torch.vander`.
    pub fn vander(&self, n: Option<usize>, increasing: bool) -> FireResult<Self> {
        vander(self, n, increasing)
    }
}
