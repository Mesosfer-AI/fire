use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::{
    check_non_inference_output, classify_grouped_mm, compute_da_db_graph, compute_dbias_graph,
    dbias_canonical_shape, grouped_mm, is_fp8_dtype, read_group_ends, reduce_canonical_dbias,
    reduce_groups_dim0, reduce_groups_dim1, GroupedMmMode,
};
use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::validate_same_device;
use crate::tensor::Tensor;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ScaleKind {
    Scalar,
    PerGroup,
    PerAxis,
    PerGroupAxis,
}

/// Expands `[G, cols]` across a ragged row dimension `total_m` according to `ends` (differentiable).
fn expand_groups_dim0(v: &Tensor, ends: &[usize], total_m: usize) -> FireResult<Tensor> {
    let cols = v.dims()[1];
    if total_m == 0 {
        return Tensor::zeros(&[0, cols], v.dtype(), v.device());
    }
    let mut parts = Vec::with_capacity(ends.len() + 1);
    let mut start = 0usize;
    for (g, &end) in ends.iter().enumerate() {
        let len = end.saturating_sub(start);
        if len > 0 {
            parts.push(v.narrow(0, g, 1)?.expand(&[len, cols])?);
        }
        start = end;
    }
    if start < total_m {
        parts.push(Tensor::zeros(
            &[total_m - start, cols],
            v.dtype(),
            v.device(),
        )?);
    }
    if parts.is_empty() {
        return Tensor::zeros(&[total_m, cols], v.dtype(), v.device());
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 0)
}

/// Expands `[rows, G]` across a ragged column dimension `total_n` according to `ends` (differentiable).
fn expand_groups_dim1(v: &Tensor, ends: &[usize], total_n: usize) -> FireResult<Tensor> {
    let rows = v.dims()[0];
    if total_n == 0 {
        return Tensor::zeros(&[rows, 0], v.dtype(), v.device());
    }
    let mut parts = Vec::with_capacity(ends.len() + 1);
    let mut start = 0usize;
    for (g, &end) in ends.iter().enumerate() {
        let len = end.saturating_sub(start);
        if len > 0 {
            parts.push(v.narrow(1, g, 1)?.expand(&[rows, len])?);
        }
        start = end;
    }
    if start < total_n {
        parts.push(Tensor::zeros(
            &[rows, total_n - start],
            v.dtype(),
            v.device(),
        )?);
    }
    if parts.is_empty() {
        return Tensor::zeros(&[rows, total_n], v.dtype(), v.device());
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, 1)
}

/// Classifies `scale_a` with the exact precedence of `fire_backend::cpu::longtail_ops`.
pub(super) fn classify_scale_a(
    scale: &Tensor,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<ScaleKind> {
    let dims = scale.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok(ScaleKind::Scalar);
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, m, .. } | GroupedMmMode::Ragged3d2d { g, m, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok(ScaleKind::PerGroup);
                }
                if dims[0] == m {
                    return Ok(ScaleKind::PerAxis);
                }
            } else if dims.len() == 2 {
                if (dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1) {
                    return Ok(ScaleKind::PerGroupAxis);
                }
            } else if dims.len() == 3
                && dims[2] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                return Ok(ScaleKind::PerGroupAxis);
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with groups={g}, rows={m}",
                scale.shape()
            )))
        }
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            if dims.len() == 1 || (dims.len() == 2 && dims[1] == 1) {
                if dims[0] == total_m {
                    return Ok(ScaleKind::PerAxis);
                }
                if dims[0] == g {
                    return Ok(ScaleKind::PerGroup);
                }
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with total_m={total_m}, groups={g}",
                scale.shape()
            )))
        }
        GroupedMmMode::Ragged2d2d { m, g, .. } => {
            if dims.len() == 1 {
                if dims[0] == m {
                    return Ok(ScaleKind::PerAxis);
                }
                if dims[0] == g {
                    return Ok(ScaleKind::PerGroup);
                }
            } else if dims.len() == 2 {
                if dims[0] == m && dims[1] == 1 {
                    return Ok(ScaleKind::PerAxis);
                }
                if (dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1) {
                    return Ok(ScaleKind::PerGroupAxis);
                }
            } else if dims.len() == 3
                && dims[2] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                return Ok(ScaleKind::PerGroupAxis);
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with rows={m}, groups={g}",
                scale.shape()
            )))
        }
    }
}

/// Classifies `scale_b` with the exact precedence of `fire_backend::cpu::longtail_ops`.
pub(super) fn classify_scale_b(
    scale: &Tensor,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<ScaleKind> {
    let dims = scale.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok(ScaleKind::Scalar);
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. } | GroupedMmMode::Ragged2d3d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok(ScaleKind::PerGroup);
                }
                if dims[0] == n {
                    return Ok(ScaleKind::PerAxis);
                }
            } else if dims.len() == 2 {
                if (dims[0] == g || dims[0] == 1) && (dims[1] == n || dims[1] == 1) {
                    return Ok(ScaleKind::PerGroupAxis);
                }
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                return Ok(ScaleKind::PerGroupAxis);
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape()
            )))
        }
        GroupedMmMode::Ragged2d2d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == n {
                    return Ok(ScaleKind::PerAxis);
                }
                if dims[0] == g {
                    return Ok(ScaleKind::PerGroup);
                }
            } else if dims.len() == 2 {
                if (dims[0] == g || dims[0] == 1) && (dims[1] == n || dims[1] == 1) {
                    return Ok(ScaleKind::PerGroupAxis);
                }
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                return Ok(ScaleKind::PerGroupAxis);
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape()
            )))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            if dims.len() == 1 {
                if dims[0] == total_n {
                    return Ok(ScaleKind::PerAxis);
                }
                if dims[0] == g {
                    return Ok(ScaleKind::PerGroup);
                }
            } else if dims.len() == 2 {
                if dims[0] == 1 && dims[1] == total_n {
                    return Ok(ScaleKind::PerAxis);
                }
                if dims[0] == g && dims[1] == 1 {
                    return Ok(ScaleKind::PerGroup);
                }
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, total_n={total_n}",
                scale.shape()
            )))
        }
    }
}

/// Aligns `scale_a` into a differentiable tensor broadcastable to `out_shape`.
pub(super) fn align_scale_a_to_output(
    scale_a: &Tensor,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
    out_shape: &Shape,
    op: &str,
) -> FireResult<Tensor> {
    let kind = classify_scale_a(scale_a, mode, op)?;
    let dims = scale_a.dims();
    match (mode, kind) {
        (_, ScaleKind::Scalar) => scale_a.reshape(&[]),
        (
            GroupedMmMode::Batched3d3d { g, .. } | GroupedMmMode::Ragged2d2d { g, .. },
            ScaleKind::PerGroup,
        ) => scale_a.reshape(&[g, 1, 1]),
        (
            GroupedMmMode::Batched3d3d { m, .. } | GroupedMmMode::Ragged2d2d { m, .. },
            ScaleKind::PerAxis,
        ) => scale_a.reshape(&[1, m, 1]),
        (
            GroupedMmMode::Batched3d3d { .. } | GroupedMmMode::Ragged2d2d { .. },
            ScaleKind::PerGroupAxis,
        ) => {
            if dims.len() == 2 {
                scale_a.reshape(&[dims[0], dims[1], 1])
            } else {
                Ok(scale_a.clone())
            }
        }
        (GroupedMmMode::Ragged2d3d { total_m, .. }, ScaleKind::PerAxis) => {
            scale_a.reshape(&[total_m, 1])
        }
        (GroupedMmMode::Ragged2d3d { total_m, g, .. }, ScaleKind::PerGroup) => {
            if scale_a.device() == Device::Meta {
                return Tensor::zeros(&[total_m, 1], scale_a.dtype(), Device::Meta);
            }
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_m, op)?;
            expand_groups_dim0(&scale_a.reshape(&[g, 1])?, &ends, total_m)
        }
        (GroupedMmMode::Ragged2d3d { .. }, ScaleKind::PerGroupAxis) => {
            Err(FireError::ShapeMismatch(format!(
                "{op}: unexpected scale_a shape {}",
                scale_a.shape()
            )))
        }
        (GroupedMmMode::Ragged3d2d { m, .. }, ScaleKind::PerAxis) => scale_a.reshape(&[m, 1]),
        (GroupedMmMode::Ragged3d2d { g, total_n, .. }, ScaleKind::PerGroup) => {
            if scale_a.device() == Device::Meta {
                return Tensor::zeros(&[1, total_n], scale_a.dtype(), Device::Meta);
            }
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_n, op)?;
            expand_groups_dim1(&scale_a.reshape(&[1, g])?, &ends, total_n)
        }
        (GroupedMmMode::Ragged3d2d { g, m, total_n, .. }, ScaleKind::PerGroupAxis) => {
            if scale_a.device() == Device::Meta {
                return Tensor::zeros(out_shape.dims(), scale_a.dtype(), Device::Meta);
            }
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_n, op)?;
            let g_dim = dims[0];
            let m_dim = dims[1];
            let s2 = scale_a.reshape(&[g_dim, m_dim])?;
            if g_dim == 1 {
                s2.transpose(0, 1)
            } else {
                // [g, m_dim] -> transpose to [m_dim, g] -> expand along dim 1 to [m_dim, total_n]
                let _ = m;
                expand_groups_dim1(&s2.transpose(0, 1)?, &ends, total_n)
            }
        }
    }
}

/// Aligns `scale_b` into a differentiable tensor broadcastable to `out_shape`.
pub(super) fn align_scale_b_to_output(
    scale_b: &Tensor,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
    out_shape: &Shape,
    op: &str,
) -> FireResult<Tensor> {
    let kind = classify_scale_b(scale_b, mode, op)?;
    let dims = scale_b.dims();
    match (mode, kind) {
        (_, ScaleKind::Scalar) => scale_b.reshape(&[]),
        (
            GroupedMmMode::Batched3d3d { n, .. } | GroupedMmMode::Ragged2d2d { n, .. },
            ScaleKind::PerAxis,
        ) => scale_b.reshape(&[1, 1, n]),
        (
            GroupedMmMode::Batched3d3d { g, .. } | GroupedMmMode::Ragged2d2d { g, .. },
            ScaleKind::PerGroup,
        ) => scale_b.reshape(&[g, 1, 1]),
        (
            GroupedMmMode::Batched3d3d { .. } | GroupedMmMode::Ragged2d2d { .. },
            ScaleKind::PerGroupAxis,
        ) => {
            if dims.len() == 2 {
                scale_b.reshape(&[dims[0], 1, dims[1]])
            } else {
                Ok(scale_b.clone())
            }
        }
        (GroupedMmMode::Ragged2d3d { n, .. }, ScaleKind::PerAxis) => scale_b.reshape(&[1, n]),
        (GroupedMmMode::Ragged2d3d { total_m, g, .. }, ScaleKind::PerGroup) => {
            if scale_b.device() == Device::Meta {
                return Tensor::zeros(&[total_m, 1], scale_b.dtype(), Device::Meta);
            }
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_m, op)?;
            expand_groups_dim0(&scale_b.reshape(&[g, 1])?, &ends, total_m)
        }
        (GroupedMmMode::Ragged2d3d { total_m, g, n, .. }, ScaleKind::PerGroupAxis) => {
            if scale_b.device() == Device::Meta {
                return Tensor::zeros(out_shape.dims(), scale_b.dtype(), Device::Meta);
            }
            let g_dim = dims[0];
            let n_dim = if dims.len() == 2 { dims[1] } else { dims[2] };
            let s2 = scale_b.reshape(&[g_dim, n_dim])?;
            if g_dim == 1 {
                Ok(s2)
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_m, op)?;
                let _ = n;
                expand_groups_dim0(&s2, &ends, total_m)
            }
        }
        (GroupedMmMode::Ragged3d2d { total_n, .. }, ScaleKind::PerAxis) => {
            scale_b.reshape(&[1, total_n])
        }
        (GroupedMmMode::Ragged3d2d { g, total_n, .. }, ScaleKind::PerGroup) => {
            if scale_b.device() == Device::Meta {
                return Tensor::zeros(&[1, total_n], scale_b.dtype(), Device::Meta);
            }
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let ends = read_group_ends(ov, g, total_n, op)?;
            expand_groups_dim1(&scale_b.reshape(&[1, g])?, &ends, total_n)
        }
        (GroupedMmMode::Ragged3d2d { .. }, ScaleKind::PerGroupAxis) => {
            Err(FireError::ShapeMismatch(format!(
                "{op}: unexpected scale_b shape {}",
                scale_b.shape()
            )))
        }
    }
}

/// Reduces output-shaped gradient `g_out` (`out_shape`) back to `scale_a`'s exact shape.
fn reduce_grad_to_scale_a(
    g_out: &Tensor,
    scale_a: &Tensor,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
    op: &str,
) -> FireResult<Tensor> {
    let kind = classify_scale_a(scale_a, mode, op)?;
    let target = scale_a.shape();
    let dims = target.dims();
    let raw = match (mode, kind) {
        (_, ScaleKind::Scalar) => g_out.sum_dims(&[], false)?,
        (
            GroupedMmMode::Batched3d3d { g, .. } | GroupedMmMode::Ragged2d2d { g, .. },
            ScaleKind::PerGroup,
        ) => g_out.sum_dims(&[1, 2], false)?.reshape(&[g])?,
        (
            GroupedMmMode::Batched3d3d { m, .. } | GroupedMmMode::Ragged2d2d { m, .. },
            ScaleKind::PerAxis,
        ) => g_out.sum_dims(&[0, 2], false)?.reshape(&[m])?,
        (
            GroupedMmMode::Batched3d3d { .. } | GroupedMmMode::Ragged2d2d { .. },
            ScaleKind::PerGroupAxis,
        ) => {
            let gn = g_out.sum_dim(2, false)?;
            let target_2d = Shape::try_new(&[dims[0], dims[1]])?;
            reduce_grad_to_shape(&gn, &target_2d)?
        }
        (GroupedMmMode::Ragged2d3d { total_m, .. }, ScaleKind::PerAxis) => {
            g_out.sum_dim(1, false)?.reshape(&[total_m])?
        }
        (GroupedMmMode::Ragged2d3d { total_m, g, .. }, ScaleKind::PerGroup) => {
            if g_out.device() == Device::Meta {
                Tensor::zeros(dims, g_out.dtype(), Device::Meta)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_m, op)?;
                let per_row = g_out.sum_dim(1, true)?;
                reduce_groups_dim0(&per_row, &ends)?
            }
        }
        (GroupedMmMode::Ragged2d3d { .. }, ScaleKind::PerGroupAxis) => {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: unexpected scale_a shape {target}"
            )));
        }
        (GroupedMmMode::Ragged3d2d { m, .. }, ScaleKind::PerAxis) => {
            g_out.sum_dim(1, false)?.reshape(&[m])?
        }
        (GroupedMmMode::Ragged3d2d { g, total_n, .. }, ScaleKind::PerGroup) => {
            if g_out.device() == Device::Meta {
                Tensor::zeros(dims, g_out.dtype(), Device::Meta)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_n, op)?;
                let per_col = g_out.sum_dim(0, true)?;
                reduce_groups_dim1(&per_col, &ends)?
            }
        }
        (GroupedMmMode::Ragged3d2d { g, total_n, .. }, ScaleKind::PerGroupAxis) => {
            let g_dim = dims[0];
            let m_dim = dims[1];
            if g_out.device() == Device::Meta {
                Tensor::zeros(dims, g_out.dtype(), Device::Meta)?
            } else if g_dim == 1 {
                let per_row = g_out.sum_dim(1, false)?;
                let target_m = Shape::try_new(&[m_dim])?;
                reduce_grad_to_shape(&per_row, &target_m)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_n, op)?;
                let mg = reduce_groups_dim1(g_out, &ends)?; // [M, G]
                let gm = mg.transpose(0, 1)?; // [G, M]
                let target_gm = Shape::try_new(&[g_dim, m_dim])?;
                reduce_grad_to_shape(&gm, &target_gm)?
            }
        }
    };
    let reshaped = if raw.shape() == target {
        raw
    } else {
        raw.reshape(dims)?
    };
    if reshaped.dtype() == scale_a.dtype() {
        Ok(reshaped)
    } else {
        reshaped.to_dtype(scale_a.dtype())
    }
}

/// Reduces output-shaped gradient `g_out` (`out_shape`) back to `scale_b`'s exact shape.
fn reduce_grad_to_scale_b(
    g_out: &Tensor,
    scale_b: &Tensor,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
    op: &str,
) -> FireResult<Tensor> {
    let kind = classify_scale_b(scale_b, mode, op)?;
    let target = scale_b.shape();
    let dims = target.dims();
    let raw = match (mode, kind) {
        (_, ScaleKind::Scalar) => g_out.sum_dims(&[], false)?,
        (
            GroupedMmMode::Batched3d3d { n, .. } | GroupedMmMode::Ragged2d2d { n, .. },
            ScaleKind::PerAxis,
        ) => g_out.sum_dims(&[0, 1], false)?.reshape(&[n])?,
        (
            GroupedMmMode::Batched3d3d { g, .. } | GroupedMmMode::Ragged2d2d { g, .. },
            ScaleKind::PerGroup,
        ) => g_out.sum_dims(&[1, 2], false)?.reshape(&[g])?,
        (
            GroupedMmMode::Batched3d3d { .. } | GroupedMmMode::Ragged2d2d { .. },
            ScaleKind::PerGroupAxis,
        ) => {
            let gn = g_out.sum_dim(1, false)?;
            let n_dim = if dims.len() == 2 { dims[1] } else { dims[2] };
            let target_2d = Shape::try_new(&[dims[0], n_dim])?;
            reduce_grad_to_shape(&gn, &target_2d)?
        }
        (GroupedMmMode::Ragged2d3d { n, .. }, ScaleKind::PerAxis) => {
            g_out.sum_dim(0, false)?.reshape(&[n])?
        }
        (GroupedMmMode::Ragged2d3d { total_m, g, .. }, ScaleKind::PerGroup) => {
            if g_out.device() == Device::Meta {
                Tensor::zeros(dims, g_out.dtype(), Device::Meta)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_m, op)?;
                let per_row = g_out.sum_dim(1, true)?;
                reduce_groups_dim0(&per_row, &ends)?
            }
        }
        (GroupedMmMode::Ragged2d3d { total_m, g, .. }, ScaleKind::PerGroupAxis) => {
            let g_dim = dims[0];
            let n_dim = if dims.len() == 2 { dims[1] } else { dims[2] };
            if g_out.device() == Device::Meta {
                Tensor::zeros(dims, g_out.dtype(), Device::Meta)?
            } else if g_dim == 1 {
                let per_col = g_out.sum_dim(0, true)?; // [1, N]
                let target_2d = Shape::try_new(&[1, n_dim])?;
                reduce_grad_to_shape(&per_col, &target_2d)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_m, op)?;
                let gn = reduce_groups_dim0(g_out, &ends)?; // [G, N]
                let target_2d = Shape::try_new(&[g_dim, n_dim])?;
                reduce_grad_to_shape(&gn, &target_2d)?
            }
        }
        (GroupedMmMode::Ragged3d2d { total_n, .. }, ScaleKind::PerAxis) => {
            g_out.sum_dim(0, false)?.reshape(&[total_n])?
        }
        (GroupedMmMode::Ragged3d2d { g, total_n, .. }, ScaleKind::PerGroup) => {
            if g_out.device() == Device::Meta {
                Tensor::zeros(dims, g_out.dtype(), Device::Meta)?
            } else {
                let ov =
                    offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
                let ends = read_group_ends(ov, g, total_n, op)?;
                let per_col = g_out.sum_dim(0, true)?;
                reduce_groups_dim1(&per_col, &ends)?
            }
        }
        (GroupedMmMode::Ragged3d2d { .. }, ScaleKind::PerGroupAxis) => {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: unexpected scale_b shape {target}"
            )));
        }
    };
    let reshaped = if raw.shape() == target {
        raw
    } else {
        raw.reshape(dims)?
    };
    if reshaped.dtype() == scale_b.dtype() {
        Ok(reshaped)
    } else {
        reshaped.to_dtype(scale_b.dtype())
    }
}

type ScaledGroupedMmSavedState = (
    Tensor,
    Tensor,
    Tensor,
    Tensor,
    Option<Tensor>,
    SavedTensor,
    SavedTensor,
    SavedTensor,
    SavedTensor,
    Option<SavedTensor>,
);

struct ScaledGroupedMmBackward {
    state: SavedSlot<ScaledGroupedMmSavedState>,
    mode: GroupedMmMode,
    out_shape: Shape,
    out_dtype: DType,
}

impl GradNode for ScaledGroupedMmBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, sa, sb, bias, _, _, _, _, _)| {
                let mut ins = vec![a.clone(), b.clone(), sa.clone(), sb.clone()];
                if let Some(bv) = bias {
                    ins.push(bv.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let op = "scaled_grouped_mm_backward";
        let (
            a_orig,
            b_orig,
            sa_orig,
            sb_orig,
            bias_opt,
            saved_a,
            saved_b,
            saved_sa,
            saved_sb,
            saved_offs,
        ) = self.state.get()?;

        let need_da = a_orig.requires_grad();
        let need_db = b_orig.requires_grad();
        let need_dsa = sa_orig.requires_grad();
        let need_dsb = sb_orig.requires_grad();
        let need_dbias = bias_opt.as_ref().is_some_and(Tensor::requires_grad);

        if !need_da && !need_db && !need_dsa && !need_dsb && !need_dbias {
            let mut empty = vec![None, None, None, None];
            if bias_opt.is_some() {
                empty.push(None);
            }
            return Ok(empty);
        }

        let a_val = saved_a.check_and_get()?;
        let b_val = saved_b.check_and_get()?;
        let sa_val = saved_sa.check_and_get()?;
        let sb_val = saved_sb.check_and_get()?;
        let offs_val = saved_offs
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;

        let out_dt = self.out_dtype;
        let sa_cast = if sa_val.dtype() == out_dt {
            sa_val.clone()
        } else {
            sa_val.to_dtype(out_dt)?
        };
        let sb_cast = if sb_val.dtype() == out_dt {
            sb_val.clone()
        } else {
            sb_val.to_dtype(out_dt)?
        };
        let sa_out = align_scale_a_to_output(&sa_cast, self.mode, offs_val, &self.out_shape, op)?;
        let sb_out = align_scale_b_to_output(&sb_cast, self.mode, offs_val, &self.out_shape, op)?;

        let a_has_fp8 = is_fp8_dtype(a_val.dtype()) || is_fp8_dtype(b_val.dtype());
        let (a_work, b_work) = if a_has_fp8 || a_val.dtype() != b_val.dtype() {
            let aw = if a_val.dtype() == out_dt {
                a_val.clone()
            } else {
                a_val.to_dtype(out_dt)?
            };
            let bw = if b_val.dtype() == out_dt {
                b_val.clone()
            } else {
                b_val.to_dtype(out_dt)?
            };
            (aw, bw)
        } else {
            (a_val.clone(), b_val.clone())
        };

        let (da, db) = if need_da || need_db {
            let g_scaled = grad_output.mul(&sa_out)?.mul(&sb_out)?;
            let (raw_da, raw_db) = if !is_grad_enabled() {
                let mut tensors: Vec<&Tensor> = vec![&g_scaled, &a_work, &b_work];
                let offs_idx = offs_val.map(|o| {
                    let idx = tensors.len();
                    tensors.push(o);
                    idx
                });
                let (da_buf, db_buf, _) = Tensor::with_views(&tensors, |views| {
                    let voffs = offs_idx.map(|i| views[i]);
                    fire_backend::run_grouped_mm_backward(
                        views[0], views[1], views[2], voffs, need_da, need_db, false,
                    )
                })?;
                let da_t = if need_da {
                    let buf = da_buf.ok_or_else(|| {
                        FireError::BackendError(format!("{op}: omitted required dA buffer"))
                    })?;
                    Some(Tensor::from_storage_buffer(
                        buf,
                        a_work.shape().clone(),
                        a_work.dtype(),
                    ))
                } else {
                    None
                };
                let db_t = if need_db {
                    let buf = db_buf.ok_or_else(|| {
                        FireError::BackendError(format!("{op}: omitted required dB buffer"))
                    })?;
                    Some(Tensor::from_storage_buffer(
                        buf,
                        b_work.shape().clone(),
                        b_work.dtype(),
                    ))
                } else {
                    None
                };
                (da_t, db_t)
            } else {
                compute_da_db_graph(
                    &g_scaled, &a_work, &b_work, offs_val, self.mode, need_da, need_db,
                )?
            };

            let da_final = match raw_da {
                Some(t) if t.dtype() != a_orig.dtype() => Some(t.to_dtype(a_orig.dtype())?),
                other => other,
            };
            let db_final = match raw_db {
                Some(t) if t.dtype() != b_orig.dtype() => Some(t.to_dtype(b_orig.dtype())?),
                other => other,
            };
            (da_final, db_final)
        } else {
            (None, None)
        };

        let (dsa, dsb) = if need_dsa || need_dsb {
            let unscaled = grouped_mm(&a_work, &b_work, offs_val, None, Some(out_dt))?;
            let gu = grad_output.mul(&unscaled)?;
            let dsa = if need_dsa {
                let g_sa_out = gu.mul(&sb_out)?;
                Some(reduce_grad_to_scale_a(
                    &g_sa_out, &sa_orig, self.mode, offs_val, op,
                )?)
            } else {
                None
            };
            let dsb = if need_dsb {
                let g_sb_out = gu.mul(&sa_out)?;
                Some(reduce_grad_to_scale_b(
                    &g_sb_out, &sb_orig, self.mode, offs_val, op,
                )?)
            } else {
                None
            };
            (dsa, dsb)
        } else {
            (None, None)
        };

        let mut grads = vec![da, db, dsa, dsb];
        if let Some(ref bv) = bias_opt {
            let dbias = if need_dbias {
                if !is_grad_enabled() {
                    let mut tensors: Vec<&Tensor> = vec![grad_output, &a_work, &b_work];
                    let offs_idx = offs_val.map(|o| {
                        let idx = tensors.len();
                        tensors.push(o);
                        idx
                    });
                    let (_, _, dbias_buf) = Tensor::with_views(&tensors, |views| {
                        let voffs = offs_idx.map(|i| views[i]);
                        fire_backend::run_grouped_mm_backward(
                            views[0], views[1], views[2], voffs, false, false, true,
                        )
                    })?;
                    let buf = dbias_buf.ok_or_else(|| {
                        FireError::BackendError(format!("{op}: omitted required dbias buffer"))
                    })?;
                    let canon_shape = dbias_canonical_shape(self.mode)?;
                    let canon_t =
                        Tensor::from_storage_buffer(buf, canon_shape, grad_output.dtype());
                    Some(reduce_canonical_dbias(
                        canon_t,
                        bv.shape(),
                        bv.dtype(),
                        self.mode,
                        offs_val,
                        op,
                    )?)
                } else {
                    Some(compute_dbias_graph(
                        grad_output,
                        bv.shape(),
                        bv.dtype(),
                        self.mode,
                        offs_val,
                        op,
                    )?)
                }
            } else {
                None
            };
            grads.push(dbias);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Scaled grouped matrix multiplication supporting FP8 and standard float inputs with scalar,
/// per-group, per-row, and per-column scales (`scale_a`, `scale_b`), optional `offs`, optional
/// `bias`, and optional `out_dtype`, matching `torch._scaled_grouped_mm`.
pub fn scaled_grouped_mm(
    mat_a: &Tensor,
    mat_b: &Tensor,
    scale_a: &Tensor,
    scale_b: &Tensor,
    offs: Option<&Tensor>,
    bias: Option<&Tensor>,
    out_dtype: Option<DType>,
) -> FireResult<Tensor> {
    let op = "scaled_grouped_mm";
    validate_same_device(op, mat_a, scale_a)?;
    validate_same_device(op, mat_a, scale_b)?;
    if !scale_a.dtype().is_floating_point() || !scale_b.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: scale_a ({}) and scale_b ({}) must have floating-point dtypes",
            scale_a.dtype(),
            scale_b.dtype()
        )));
    }
    let (mode, _, resolved_out_dtype) =
        classify_grouped_mm(mat_a, mat_b, offs, bias, out_dtype, true, op)?;
    let _ = classify_scale_a(scale_a, mode, op)?;
    let _ = classify_scale_b(scale_b, mode, op)?;

    let mut tensors: Vec<&Tensor> = vec![mat_a, mat_b, scale_a, scale_b];
    let offs_idx = offs.map(|o| {
        let idx = tensors.len();
        tensors.push(o);
        idx
    });
    let bias_idx = bias.map(|b| {
        let idx = tensors.len();
        tensors.push(b);
        idx
    });

    let (out_shape, out_buf) = Tensor::with_views(&tensors, |views| {
        let voffs = offs_idx.map(|i| views[i]);
        let vbias = bias_idx.map(|i| views[i]);
        fire_backend::run_scaled_grouped_mm(
            views[0], views[1], views[2], views[3], voffs, vbias, out_dtype,
        )
    })?;

    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape.clone(), resolved_out_dtype);
    let need_grad = is_grad_enabled()
        && (mat_a.requires_grad()
            || mat_b.requires_grad()
            || scale_a.requires_grad()
            || scale_b.requires_grad()
            || bias.is_some_and(Tensor::requires_grad));
    if !need_grad {
        return Ok(raw_out);
    }
    check_non_inference_output(op, &raw_out)?;
    let node = ScaledGroupedMmBackward {
        state: SavedSlot::new((
            mat_a.clone(),
            mat_b.clone(),
            scale_a.clone(),
            scale_b.clone(),
            bias.cloned(),
            SavedTensor::save(mat_a)?,
            SavedTensor::save(mat_b)?,
            SavedTensor::save(scale_a)?,
            SavedTensor::save(scale_b)?,
            offs.map(SavedTensor::save).transpose()?,
        )),
        mode,
        out_shape,
        out_dtype: resolved_out_dtype,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}
