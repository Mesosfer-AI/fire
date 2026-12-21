//! Differentiable grouped matrix multiplication (`grouped_mm`, `scaled_grouped_mm`) for MoE
//! and ragged/batched GEMM workloads, matching PyTorch `torch.nn.functional.grouped_mm` and
//! `torch._scaled_grouped_mm` with native backend forward/backward and full `create_graph = true`
//! (`gradgradcheck`) support.

mod grouped_gemm;
mod scaled_fp8_grouped;

pub use grouped_gemm::grouped_mm;
pub use scaled_fp8_grouped::scaled_grouped_mm;

#[cfg(test)]
mod tests;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::reduce_grad_to_shape;
use crate::ops::validate_same_device;
use crate::tensor::Tensor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GroupedMmMode {
    Batched3d3d {
        g: usize,
        m: usize,
        k: usize,
        n: usize,
    },
    Ragged2d3d {
        total_m: usize,
        g: usize,
        k: usize,
        n: usize,
    },
    Ragged3d2d {
        g: usize,
        m: usize,
        k: usize,
        total_n: usize,
    },
    Ragged2d2d {
        m: usize,
        total_k: usize,
        g: usize,
        n: usize,
    },
}

#[inline]
fn is_grouped_mm_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16)
}

#[inline]
pub(super) fn is_fp8_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

pub(super) fn check_non_inference_output(op: &str, out: &Tensor) -> FireResult<()> {
    if out.is_inference() {
        return Err(FireError::InvalidArgument(format!(
            "{op}(): cannot attach autograd graph to inference output"
        )));
    }
    Ok(())
}

fn validate_offs_tensor(offs: &Tensor, device: Device, op: &str) -> FireResult<()> {
    if offs.device() != device {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: offs device ({}) does not match input device ({device})",
            offs.device()
        )));
    }
    if offs.dtype() != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: offs must have dtype I32, got {}",
            offs.dtype()
        )));
    }
    if offs.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: offs must be 1D, got shape {}",
            offs.shape()
        )));
    }
    Ok(())
}

pub(super) fn classify_grouped_mm(
    mat_a: &Tensor,
    mat_b: &Tensor,
    offs: Option<&Tensor>,
    bias: Option<&Tensor>,
    out_dtype: Option<DType>,
    allow_fp8: bool,
    op: &str,
) -> FireResult<(GroupedMmMode, Shape, DType)> {
    validate_same_device(op, mat_a, mat_b)?;
    let device = mat_a.device();
    if let Some(o) = offs {
        validate_offs_tensor(o, device, op)?;
    }
    if let Some(b) = bias {
        validate_same_device(op, mat_a, b)?;
        if !is_grouped_mm_float(b.dtype()) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: bias requires F32, F64, F16, or BF16 dtype, got {}",
                b.dtype()
            )));
        }
    }

    if allow_fp8 {
        if !mat_a.dtype().is_floating_point() || !mat_b.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected floating-point inputs, got {} and {}",
                mat_a.dtype(),
                mat_b.dtype()
            )));
        }
        if !is_fp8_dtype(mat_a.dtype())
            && !is_fp8_dtype(mat_b.dtype())
            && mat_a.dtype() != mat_b.dtype()
        {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: mat_a ({}) and mat_b ({}) dtypes must match",
                mat_a.dtype(),
                mat_b.dtype()
            )));
        }
    } else {
        if !is_grouped_mm_float(mat_a.dtype()) || !is_grouped_mm_float(mat_b.dtype()) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: requires F32, F64, F16, or BF16 inputs, got {} and {}",
                mat_a.dtype(),
                mat_b.dtype()
            )));
        }
        if mat_a.dtype() != mat_b.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: mat_a ({}) and mat_b ({}) dtypes must match",
                mat_a.dtype(),
                mat_b.dtype()
            )));
        }
    }

    let resolved_out_dtype = match out_dtype {
        Some(dt) => dt,
        None => {
            if is_fp8_dtype(mat_a.dtype()) || is_fp8_dtype(mat_b.dtype()) {
                DType::F32
            } else {
                mat_a.dtype()
            }
        }
    };
    if !is_grouped_mm_float(resolved_out_dtype) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: out_dtype must be F32, F64, F16, or BF16, got {resolved_out_dtype}"
        )));
    }

    let a_dims = mat_a.dims();
    let b_dims = mat_b.dims();
    let (mode, out_shape) = match (a_dims.len(), b_dims.len()) {
        (3, 3) => {
            if offs.is_some() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: offs must be None when both mat_a and mat_b are 3D"
                )));
            }
            let (g_a, m, k_a) = (a_dims[0], a_dims[1], a_dims[2]);
            let (g_b, k_b, n) = (b_dims[0], b_dims[1], b_dims[2]);
            if g_a != g_b || k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 3D shapes {} and {}",
                    mat_a.shape(),
                    mat_b.shape()
                )));
            }
            (
                GroupedMmMode::Batched3d3d {
                    g: g_a,
                    m,
                    k: k_a,
                    n,
                },
                Shape::try_new(&[g_a, m, n])?,
            )
        }
        (2, 3) => {
            let ov = offs.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: offs is required for 2D x 3D grouped_mm"))
            })?;
            let (total_m, k_a) = (a_dims[0], a_dims[1]);
            let (g, k_b, n) = (b_dims[0], b_dims[1], b_dims[2]);
            if k_a != k_b || ov.dims()[0] != g {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 2D x 3D shapes {}, {}, offs {}",
                    mat_a.shape(),
                    mat_b.shape(),
                    ov.shape()
                )));
            }
            (
                GroupedMmMode::Ragged2d3d {
                    total_m,
                    g,
                    k: k_a,
                    n,
                },
                Shape::try_new(&[total_m, n])?,
            )
        }
        (3, 2) => {
            let ov = offs.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: offs is required for 3D x 2D grouped_mm"))
            })?;
            let (g, m, k_a) = (a_dims[0], a_dims[1], a_dims[2]);
            let (k_b, total_n) = (b_dims[0], b_dims[1]);
            if k_a != k_b || ov.dims()[0] != g {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 3D x 2D shapes {}, {}, offs {}",
                    mat_a.shape(),
                    mat_b.shape(),
                    ov.shape()
                )));
            }
            (
                GroupedMmMode::Ragged3d2d {
                    g,
                    m,
                    k: k_a,
                    total_n,
                },
                Shape::try_new(&[m, total_n])?,
            )
        }
        (2, 2) => {
            let ov = offs.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: offs is required for 2D x 2D grouped_mm"))
            })?;
            let (m, total_k_a) = (a_dims[0], a_dims[1]);
            let (total_k_b, n) = (b_dims[0], b_dims[1]);
            if total_k_a != total_k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 2D x 2D shapes {} and {}",
                    mat_a.shape(),
                    mat_b.shape()
                )));
            }
            let g = ov.dims()[0];
            (
                GroupedMmMode::Ragged2d2d {
                    m,
                    total_k: total_k_a,
                    g,
                    n,
                },
                Shape::try_new(&[g, m, n])?,
            )
        }
        (ra, rb) => {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: mat_a and mat_b must be 2D or 3D, got ranks ({ra}, {rb})"
            )));
        }
    };

    Ok((mode, out_shape, resolved_out_dtype))
}

pub(super) fn dbias_canonical_shape(mode: GroupedMmMode) -> FireResult<Shape> {
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. }
        | GroupedMmMode::Ragged2d3d { g, n, .. }
        | GroupedMmMode::Ragged2d2d { g, n, .. } => Shape::try_new(&[g, n]),
        GroupedMmMode::Ragged3d2d { total_n, .. } => Shape::try_new(&[total_n]),
    }
}

pub(super) fn read_group_ends(
    offs: &Tensor,
    expected_g: usize,
    total_dim: usize,
    op: &str,
) -> FireResult<Vec<usize>> {
    let raw = offs.to_i32_vec()?;
    if raw.len() != expected_g {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: offs length {} does not match group count {expected_g}",
            raw.len()
        )));
    }
    let mut ends = Vec::with_capacity(expected_g);
    let mut prev = 0usize;
    for (g, &val) in raw.iter().enumerate() {
        if val < 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs[{g}] = {val} must be non-negative"
            )));
        }
        let end = val as usize;
        if end < prev || end > total_dim {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs[{g}] = {end} must be monotonically non-decreasing in [0, {total_dim}]"
            )));
        }
        ends.push(end);
        prev = end;
    }
    Ok(ends)
}

/// Reduces `[total_m, cols]` to `[G, cols]` by summing each group span in `ends` (differentiable).
pub(super) fn reduce_groups_dim0(t: &Tensor, ends: &[usize]) -> FireResult<Tensor> {
    let g_count = ends.len();
    let cols = t.dims()[1];
    if g_count == 0 {
        return Tensor::zeros(&[0, cols], t.dtype(), t.device());
    }
    let mut rows = Vec::with_capacity(g_count);
    let mut start = 0usize;
    for &end in ends {
        let len = end.saturating_sub(start);
        if len > 0 {
            rows.push(t.narrow(0, start, len)?.sum_dim(0, false)?);
        } else {
            rows.push(Tensor::zeros(&[cols], t.dtype(), t.device())?);
        }
        start = end;
    }
    let refs: Vec<&Tensor> = rows.iter().collect();
    Tensor::stack(&refs, 0)
}

/// Reduces `[rows, total_n]` to `[rows, G]` by summing each group span in `ends` (differentiable).
pub(super) fn reduce_groups_dim1(t: &Tensor, ends: &[usize]) -> FireResult<Tensor> {
    let rows = t.dims()[0];
    let g_count = ends.len();
    if g_count == 0 {
        return Tensor::zeros(&[rows, 0], t.dtype(), t.device());
    }
    let mut cols = Vec::with_capacity(g_count);
    let mut start = 0usize;
    for &end in ends {
        let len = end.saturating_sub(start);
        if len > 0 {
            cols.push(t.narrow(1, start, len)?.sum_dim(1, false)?);
        } else {
            cols.push(Tensor::zeros(&[rows], t.dtype(), t.device())?);
        }
        start = end;
    }
    let refs: Vec<&Tensor> = cols.iter().collect();
    Tensor::stack(&refs, 1)
}

/// Reduces canonical backend `dbias` (or differentiable `grad_output`) to the exact `bias` shape and dtype.
pub(super) fn reduce_canonical_dbias(
    dbias_canon: Tensor,
    bias_shape: &Shape,
    bias_dtype: DType,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
    op: &str,
) -> FireResult<Tensor> {
    let reduced = match mode {
        GroupedMmMode::Ragged3d2d { g, total_n, .. } if bias_shape.dims() == [g, 1] && g != 1 => {
            if dbias_canon.device() == Device::Meta {
                Tensor::zeros(&[g, 1], dbias_canon.dtype(), Device::Meta)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_n, op)?;
                reduce_groups_dim1(&dbias_canon.reshape(&[1, total_n])?, &ends)?.reshape(&[g, 1])?
            }
        }
        GroupedMmMode::Ragged3d2d { .. } if bias_shape.rank() == 2 && bias_shape.dims()[0] == 1 => {
            reduce_grad_to_shape(&dbias_canon.unsqueeze(0)?, bias_shape)?
        }
        _ => reduce_grad_to_shape(&dbias_canon, bias_shape)?,
    };
    if reduced.dtype() == bias_dtype {
        Ok(reduced)
    } else {
        reduced.to_dtype(bias_dtype)
    }
}

/// Computes differentiable `dbias` directly from `grad_output` (used under `create_graph = true`
/// and in `ScaledGroupedMmBackward`).
pub(super) fn compute_dbias_graph(
    grad_output: &Tensor,
    bias_shape: &Shape,
    bias_dtype: DType,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
    op: &str,
) -> FireResult<Tensor> {
    if grad_output.device() == Device::Meta {
        return Tensor::zeros(bias_shape.dims(), bias_dtype, Device::Meta);
    }
    let canon = match mode {
        GroupedMmMode::Batched3d3d { .. } | GroupedMmMode::Ragged2d2d { .. } => {
            grad_output.sum_dim(1, false)?
        }
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_m, op)?;
            reduce_groups_dim0(grad_output, &ends)?
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_n, op)?;
            let last_end = ends.last().copied().unwrap_or(0);
            if bias_shape.dims() == [g, 1] {
                let per_col = grad_output.sum_dim(0, true)?;
                let g_col = reduce_groups_dim1(&per_col, &ends)?.reshape(&[g, 1])?;
                return if g_col.dtype() == bias_dtype {
                    Ok(g_col)
                } else {
                    g_col.to_dtype(bias_dtype)
                };
            }
            let sum_all = grad_output.sum_dim(0, false)?;
            if last_end < total_n {
                let active = if last_end > 0 {
                    sum_all.narrow(0, 0, last_end)?
                } else {
                    Tensor::zeros(&[0], sum_all.dtype(), sum_all.device())?
                };
                let pad_zeros =
                    Tensor::zeros(&[total_n - last_end], sum_all.dtype(), sum_all.device())?;
                Tensor::cat(&[&active, &pad_zeros], 0)?
            } else {
                sum_all
            }
        }
    };
    reduce_canonical_dbias(canon, bias_shape, bias_dtype, mode, offs, op)
}

/// Computes differentiable `(dA, dB)` via native `grouped_mm` / `matmul` graph ops so arbitrary
/// higher-order differentiation (`create_graph = true`) works across all 4 grouped GEMM modes.
pub(super) fn compute_da_db_graph(
    grad_output: &Tensor,
    a: &Tensor,
    b: &Tensor,
    offs: Option<&Tensor>,
    mode: GroupedMmMode,
    need_da: bool,
    need_db: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>)> {
    let g_work = if grad_output.dtype() == a.dtype() {
        grad_output.clone()
    } else {
        grad_output.to_dtype(a.dtype())?
    };

    let (da, db) = match mode {
        GroupedMmMode::Batched3d3d { .. } => {
            let da = if need_da {
                Some(g_work.matmul(&b.transpose(-2, -1)?)?)
            } else {
                None
            };
            let db = if need_db {
                Some(a.transpose(-2, -1)?.matmul(&g_work)?)
            } else {
                None
            };
            (da, db)
        }
        GroupedMmMode::Ragged2d3d { .. } => {
            let da = if need_da {
                Some(grouped_mm(
                    &g_work,
                    &b.transpose(-2, -1)?,
                    offs,
                    None,
                    Some(a.dtype()),
                )?)
            } else {
                None
            };
            let db = if need_db {
                Some(grouped_mm(
                    &a.transpose(0, 1)?,
                    &g_work,
                    offs,
                    None,
                    Some(b.dtype()),
                )?)
            } else {
                None
            };
            (da, db)
        }
        GroupedMmMode::Ragged3d2d { .. } => {
            let da = if need_da {
                Some(grouped_mm(
                    &g_work,
                    &b.transpose(0, 1)?,
                    offs,
                    None,
                    Some(a.dtype()),
                )?)
            } else {
                None
            };
            let db = if need_db {
                Some(grouped_mm(
                    &a.transpose(-2, -1)?,
                    &g_work,
                    offs,
                    None,
                    Some(b.dtype()),
                )?)
            } else {
                None
            };
            (da, db)
        }
        GroupedMmMode::Ragged2d2d { .. } => {
            let da = if need_da {
                Some(grouped_mm(
                    &g_work,
                    &b.transpose(0, 1)?,
                    offs,
                    None,
                    Some(a.dtype()),
                )?)
            } else {
                None
            };
            let db = if need_db {
                Some(grouped_mm(
                    &a.transpose(0, 1)?,
                    &g_work,
                    offs,
                    None,
                    Some(b.dtype()),
                )?)
            } else {
                None
            };
            (da, db)
        }
    };
    Ok((da, db))
}
