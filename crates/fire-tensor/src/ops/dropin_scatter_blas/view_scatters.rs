//! Functional view-scatters (`select_scatter`, `slice_scatter`, `diagonal_scatter`).

use std::sync::Arc;

use fire_types::{DType, FireError, FireResult};

use crate::autograd::no_grad;
use crate::custom_fn::{apply_custom_function_multi, CustomBackwardCallback};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Out-of-place inverse of [`Tensor::select`]: replaces slice `index` along `dim` in a copy of
/// `input` with `src`, matching `torch.select_scatter`.
///
/// Implemented purely via `narrow` + `unsqueeze` + `cat` for exact first- and higher-order
/// autograd and zero OpenCL iGPU fallback.
pub fn select_scatter(
    input: &Tensor,
    src: &Tensor,
    dim: isize,
    index: isize,
) -> FireResult<Tensor> {
    validate_same_device("select_scatter", input, src)?;
    validate_same_dtype("select_scatter", input, src)?;
    if input.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "select_scatter() cannot be applied to a 0-dim tensor".into(),
        ));
    }
    let d = input.shape().resolve_dim(dim)?;
    let dim_size = input.dims()[d];
    let size_i128 = dim_size as i128;
    let idx_i128 = index as i128;
    if idx_i128 < -size_i128 || idx_i128 >= size_i128 {
        return Err(FireError::OutOfBounds(format!(
            "select_scatter(): index {index} out of range for dimension {d} of size {dim_size}"
        )));
    }
    let idx = if idx_i128 < 0 {
        (idx_i128 + size_i128) as usize
    } else {
        idx_i128 as usize
    };

    let mut expected_dims = input.dims().to_vec();
    expected_dims.remove(d);
    if src.dims() != expected_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "select_scatter(): expected src shape {expected_dims:?} for input {} dim {d}, got {}",
            input.shape(),
            src.shape()
        )));
    }

    if input.dtype().is_complex() {
        return input
            .view_as_real()?
            .select_scatter(&src.view_as_real()?, d as isize, idx as isize)?
            .view_as_complex();
    }

    let src_slice = src.unsqueeze(d as isize)?;
    if dim_size == 1 {
        // Keep `input` connected to the autograd graph via a zero-length narrow so `grad_input`
        // receives exact zeros rather than disconnecting `input`.
        let empty_in = input.narrow(d as isize, 0, 0)?;
        return Tensor::cat(&[&empty_in, &src_slice], d as isize);
    }

    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
    if idx > 0 {
        parts.push(input.narrow(d as isize, 0, idx)?);
    }
    parts.push(src_slice);
    if idx + 1 < dim_size {
        parts.push(input.narrow(d as isize, idx + 1, dim_size - idx - 1)?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, d as isize)
}

/// Out-of-place inverse of [`Tensor::slice`]: replaces slice `[start:end:step]` along `dim` in a
/// copy of `input` with `src`, matching `torch.slice_scatter`.
///
/// Uses `narrow` + `cat` when `step == 1` and `index_copy` when `step > 1`, delivering exact
/// first- and higher-order autograd with zero OpenCL iGPU fallback.
pub fn slice_scatter(
    input: &Tensor,
    src: &Tensor,
    dim: isize,
    start: Option<isize>,
    end: Option<isize>,
    step: usize,
) -> FireResult<Tensor> {
    validate_same_device("slice_scatter", input, src)?;
    validate_same_dtype("slice_scatter", input, src)?;
    if input.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "slice_scatter() cannot be applied to a 0-dim tensor".into(),
        ));
    }
    if step == 0 {
        return Err(FireError::InvalidArgument(
            "slice_scatter(): step must be >= 1".into(),
        ));
    }
    let d = input.shape().resolve_dim(dim)?;
    let dim_size = input.dims()[d];
    let size = dim_size as i128;
    let resolve_bound = |bound: Option<isize>, default: i128| -> usize {
        let mut v = bound.map_or(default, |b| b as i128);
        if v < 0 {
            v += size;
        }
        v.clamp(0, size) as usize
    };
    let start_val = resolve_bound(start, 0);
    let end_val = resolve_bound(end, size).max(start_val);
    let slice_len = (end_val - start_val).div_ceil(step);

    let mut expected_dims = input.dims().to_vec();
    expected_dims[d] = slice_len;
    if src.dims() != expected_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "slice_scatter(): expected src shape {expected_dims:?} for input {} slice [{start_val}:{end_val}:{step}] along dim {d}, got {}",
            input.shape(),
            src.shape()
        )));
    }

    if input.dtype().is_complex() {
        return input
            .view_as_real()?
            .slice_scatter(&src.view_as_real()?, d as isize, start, end, step)?
            .view_as_complex();
    }

    if step == 1 {
        if slice_len == 0 {
            return Tensor::cat(&[input, src], d as isize);
        }
        if slice_len == dim_size {
            let empty_in = input.narrow(d as isize, 0, 0)?;
            return Tensor::cat(&[&empty_in, src], d as isize);
        }
        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if start_val > 0 {
            parts.push(input.narrow(d as isize, 0, start_val)?);
        }
        parts.push(src.clone());
        if end_val < dim_size {
            parts.push(input.narrow(d as isize, end_val, dim_size - end_val)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        return Tensor::cat(&refs, d as isize);
    }

    let idx_dt = if dim_size <= i32::MAX as usize {
        DType::I32
    } else {
        DType::I64
    };
    let idx_t = if slice_len == 0 {
        Tensor::zeros(&[0], idx_dt, input.device())?
    } else {
        let start_i64 = i64::try_from(start_val).map_err(|_| {
            FireError::InvalidArgument("slice_scatter(): start exceeds i64::MAX".into())
        })?;
        let end_i64 = i64::try_from(end_val).map_err(|_| {
            FireError::InvalidArgument("slice_scatter(): end exceeds i64::MAX".into())
        })?;
        let step_i64 = i64::try_from(step).map_err(|_| {
            FireError::InvalidArgument("slice_scatter(): step exceeds i64::MAX".into())
        })?;
        Tensor::arange_i64(start_i64, end_i64, step_i64, idx_dt, input.device())?
    };
    input.index_copy(d as isize, &idx_t, src)
}

/// Out-of-place inverse of [`Tensor::diagonal`]: scatters `src` onto the `(dim1, dim2)` diagonal
/// at `offset` inside a copy of `input`, matching `torch.diagonal_scatter`.
///
/// Runs natively on CPU, OpenCL iGPU (`cpu_fallback_ops == 0` via strided device `copy_`), and
/// Meta with exact first- and higher-order analytical autograd.
pub fn diagonal_scatter(
    input: &Tensor,
    src: &Tensor,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> FireResult<Tensor> {
    validate_same_device("diagonal_scatter", input, src)?;
    validate_same_dtype("diagonal_scatter", input, src)?;
    if input.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "diagonal_scatter() requires a tensor with at least 2 dimensions, got shape {}",
            input.shape()
        )));
    }
    let d1 = input.shape().resolve_dim(dim1)?;
    let d2 = input.shape().resolve_dim(dim2)?;
    if d1 == d2 {
        return Err(FireError::InvalidArgument(format!(
            "diagonal_scatter(): dim1 ({dim1}) and dim2 ({dim2}) cannot be identical"
        )));
    }
    let expected_diag = no_grad(|| input.diagonal(offset, d1 as isize, d2 as isize))?;
    if src.shape() != expected_diag.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "diagonal_scatter(): expected src shape {} for input {} diagonal(offset={offset}, dim1={d1}, dim2={d2}), got {}",
            expected_diag.shape(),
            input.shape(),
            src.shape()
        )));
    }

    if input.dtype().is_complex() {
        let re = input
            .real()?
            .diagonal_scatter(&src.real()?, offset, d1 as isize, d2 as isize)?;
        let im = input
            .imag()?
            .diagonal_scatter(&src.imag()?, offset, d1 as isize, d2 as isize)?;
        return crate::ops::complex_fft::complex(&re, &im);
    }

    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = input.clone_tensor()?;
        if src.numel() > 0 {
            let diag_view = out.diagonal(offset, d1 as isize, d2 as isize)?;
            diag_view.copy_(src)?;
        }
        Ok(out)
    })?;

    let input_req = input.requires_grad();
    let src_req = src.requires_grad();
    let src_shape = src.shape().clone();

    let cb: CustomBackwardCallback = Arc::new(move |_saved, grad_out| {
        let g_in = if input_req {
            let zeros_diag = Tensor::zeros(src_shape.dims(), grad_out.dtype(), grad_out.device())?;
            Some(grad_out.diagonal_scatter(&zeros_diag, offset, d1 as isize, d2 as isize)?)
        } else {
            None
        };
        let g_src = if src_req {
            Some(
                grad_out
                    .diagonal(offset, d1 as isize, d2 as isize)?
                    .contiguous()?,
            )
        } else {
            None
        };
        Ok(vec![g_in, g_src])
    });

    apply_custom_function_multi(&[input.clone(), src.clone()], raw_out, &[], cb)
}

impl Tensor {
    /// Functional slice-selection scatter matching `torch.select_scatter`.
    pub fn select_scatter(&self, src: &Tensor, dim: isize, index: isize) -> FireResult<Tensor> {
        select_scatter(self, src, dim, index)
    }

    /// Functional strided-slice scatter matching `torch.slice_scatter`.
    pub fn slice_scatter(
        &self,
        src: &Tensor,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> FireResult<Tensor> {
        slice_scatter(self, src, dim, start, end, step)
    }

    /// Functional diagonal scatter matching `torch.diagonal_scatter`.
    pub fn diagonal_scatter(
        &self,
        src: &Tensor,
        offset: isize,
        dim1: isize,
        dim2: isize,
    ) -> FireResult<Tensor> {
        diagonal_scatter(self, src, offset, dim1, dim2)
    }
}
