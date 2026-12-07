//! Differentiable grouped matrix multiplication (`grouped_mm`, `scaled_grouped_mm`) for MoE
//! and ragged/batched GEMM workloads, matching PyTorch `torch.nn.functional.grouped_mm` and
//! `torch._scaled_grouped_mm` with native backend forward/backward and full `create_graph = true`
//! (`gradgradcheck`) support.

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::validate_same_device;
use crate::tensor::Tensor;

// ============================================================================
// Mode & Scale Classification
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupedMmMode {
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ScaleKind {
    Scalar,
    PerGroup,
    PerAxis,
    PerGroupAxis,
}

#[inline]
fn is_grouped_mm_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16)
}

#[inline]
fn is_fp8_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

fn check_non_inference_output(op: &str, out: &Tensor) -> FireResult<()> {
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

fn classify_grouped_mm(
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

fn dbias_canonical_shape(mode: GroupedMmMode) -> FireResult<Shape> {
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. }
        | GroupedMmMode::Ragged2d3d { g, n, .. }
        | GroupedMmMode::Ragged2d2d { g, n, .. } => Shape::try_new(&[g, n]),
        GroupedMmMode::Ragged3d2d { total_n, .. } => Shape::try_new(&[total_n]),
    }
}

fn read_group_ends(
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

/// Reduces `[total_m, cols]` to `[G, cols]` by summing each group span in `ends` (differentiable).
fn reduce_groups_dim0(t: &Tensor, ends: &[usize]) -> FireResult<Tensor> {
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

/// Reduces `[rows, total_n]` to `[rows, G]` by summing each group span in `ends` (differentiable).
fn reduce_groups_dim1(t: &Tensor, ends: &[usize]) -> FireResult<Tensor> {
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

/// Classifies `scale_a` with the exact precedence of `fire_backend::cpu::longtail_ops`.
fn classify_scale_a(scale: &Tensor, mode: GroupedMmMode, op: &str) -> FireResult<ScaleKind> {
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
fn classify_scale_b(scale: &Tensor, mode: GroupedMmMode, op: &str) -> FireResult<ScaleKind> {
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
fn align_scale_a_to_output(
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
fn align_scale_b_to_output(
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

/// Reduces canonical backend `dbias` (or differentiable `grad_output`) to the exact `bias` shape and dtype.
fn reduce_canonical_dbias(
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
fn compute_dbias_graph(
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
fn compute_da_db_graph(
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

// ============================================================================
// Autograd Backward Nodes
// ============================================================================

type GroupedMmSavedState = (
    Tensor,
    Tensor,
    Option<Tensor>,
    SavedTensor,
    SavedTensor,
    Option<SavedTensor>,
);

struct GroupedMmBackward {
    state: SavedSlot<GroupedMmSavedState>,
    mode: GroupedMmMode,
}

impl GradNode for GroupedMmBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, bias, _, _, _)| {
                let mut ins = vec![a.clone(), b.clone()];
                if let Some(bv) = bias {
                    ins.push(bv.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, bias_opt, saved_a, saved_b, saved_offs) = self.state.get()?;
        let need_da = a_orig.requires_grad();
        let need_db = b_orig.requires_grad();
        let need_dbias = bias_opt.as_ref().is_some_and(Tensor::requires_grad);

        if !need_da && !need_db && !need_dbias {
            let mut empty = vec![None, None];
            if bias_opt.is_some() {
                empty.push(None);
            }
            return Ok(empty);
        }

        let a_val = saved_a.check_and_get()?;
        let b_val = saved_b.check_and_get()?;
        let offs_val = saved_offs
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;

        if !is_grad_enabled() {
            let mut tensors: Vec<&Tensor> = vec![grad_output, a_val, b_val];
            let offs_idx = offs_val.map(|o| {
                let idx = tensors.len();
                tensors.push(o);
                idx
            });
            let (da_buf, db_buf, dbias_buf) = Tensor::with_views(&tensors, |views| {
                let voffs = offs_idx.map(|i| views[i]);
                fire_backend::run_grouped_mm_backward(
                    views[0], views[1], views[2], voffs, need_da, need_db, need_dbias,
                )
            })?;

            let da = if need_da {
                let buf = da_buf.ok_or_else(|| {
                    FireError::BackendError("grouped_mm_backward omitted required dA buffer".into())
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    a_orig.shape().clone(),
                    a_orig.dtype(),
                ))
            } else {
                None
            };
            let db = if need_db {
                let buf = db_buf.ok_or_else(|| {
                    FireError::BackendError("grouped_mm_backward omitted required dB buffer".into())
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b_orig.shape().clone(),
                    b_orig.dtype(),
                ))
            } else {
                None
            };

            let mut grads = vec![da, db];
            if let Some(ref bv) = bias_opt {
                let dbias = if need_dbias {
                    let buf = dbias_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grouped_mm_backward omitted required dbias buffer".into(),
                        )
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
                        "grouped_mm_backward",
                    )?)
                } else {
                    None
                };
                grads.push(dbias);
            }
            return Ok(grads);
        }

        let (da, db) = compute_da_db_graph(
            grad_output,
            a_val,
            b_val,
            offs_val,
            self.mode,
            need_da,
            need_db,
        )?;
        let mut grads = vec![da, db];
        if let Some(ref bv) = bias_opt {
            let dbias = if need_dbias {
                Some(compute_dbias_graph(
                    grad_output,
                    bv.shape(),
                    bv.dtype(),
                    self.mode,
                    offs_val,
                    "grouped_mm_backward",
                )?)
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

// ============================================================================
// Public Operations
// ============================================================================

/// Grouped matrix multiplication across batched 3D×3D and ragged 2D×3D / 3D×2D / 2D×2D layouts,
/// matching `torch.nn.functional.grouped_mm`.
///
/// Supports optional 1-D `I32` cumulative group offsets `offs`, optional `bias`, explicit
/// `out_dtype`, native GPU/CPU forward & backward, and `create_graph = true` (`gradgradcheck`).
pub fn grouped_mm(
    mat_a: &Tensor,
    mat_b: &Tensor,
    offs: Option<&Tensor>,
    bias: Option<&Tensor>,
    out_dtype: Option<DType>,
) -> FireResult<Tensor> {
    let (mode, _, resolved_out_dtype) =
        classify_grouped_mm(mat_a, mat_b, offs, bias, out_dtype, false, "grouped_mm")?;

    let mut tensors: Vec<&Tensor> = vec![mat_a, mat_b];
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
        fire_backend::run_grouped_mm(views[0], views[1], voffs, vbias, out_dtype)
    })?;

    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, resolved_out_dtype);
    let need_grad = is_grad_enabled()
        && (mat_a.requires_grad()
            || mat_b.requires_grad()
            || bias.is_some_and(Tensor::requires_grad));
    if !need_grad {
        return Ok(raw_out);
    }
    check_non_inference_output("grouped_mm", &raw_out)?;
    let node = GroupedMmBackward {
        state: SavedSlot::new((
            mat_a.clone(),
            mat_b.clone(),
            bias.cloned(),
            SavedTensor::save(mat_a)?,
            SavedTensor::save(mat_b)?,
            offs.map(SavedTensor::save).transpose()?,
        )),
        mode,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad_ext;

    #[test]
    fn classify_scale_ragged2d2d_prefers_per_axis_over_per_group_when_equal() -> FireResult<()> {
        let s3 = Tensor::ones(&[3], DType::F32, Device::Cpu)?;
        let s4 = Tensor::ones(&[4], DType::F32, Device::Cpu)?;
        let s3_1 = Tensor::ones(&[3, 1], DType::F32, Device::Cpu)?;
        let s3_3 = Tensor::ones(&[3, 3], DType::F32, Device::Cpu)?;

        // Ragged2d2d: scale_b 1D [N] checks N before G.
        let m_gn_eq = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 3,
            n: 3,
        };
        assert_eq!(classify_scale_b(&s3, m_gn_eq, "test")?, ScaleKind::PerAxis);
        let out_shape = Shape::try_new(&[3, 2, 3])?;
        assert_eq!(
            align_scale_b_to_output(&s3, m_gn_eq, None, &out_shape, "test")?.dims(),
            &[1, 1, 3]
        );

        let m_gn_diff = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 3,
            n: 4,
        };
        assert_eq!(
            classify_scale_b(&s4, m_gn_diff, "test")?,
            ScaleKind::PerAxis
        );
        assert_eq!(
            classify_scale_b(&s3, m_gn_diff, "test")?,
            ScaleKind::PerGroup
        );

        // Batched3d3d and Ragged2d3d keep G before N for 1D scale_b.
        let m_batched = GroupedMmMode::Batched3d3d {
            g: 3,
            m: 2,
            k: 4,
            n: 3,
        };
        assert_eq!(
            classify_scale_b(&s3, m_batched, "test")?,
            ScaleKind::PerGroup
        );
        let m_2d3d = GroupedMmMode::Ragged2d3d {
            total_m: 5,
            g: 3,
            k: 4,
            n: 3,
        };
        assert_eq!(classify_scale_b(&s3, m_2d3d, "test")?, ScaleKind::PerGroup);

        // Ragged2d2d: scale_a 2D [M, 1] resolves cleanly as PerAxis even when G == M.
        let m_gm_eq = GroupedMmMode::Ragged2d2d {
            m: 3,
            total_k: 4,
            g: 3,
            n: 2,
        };
        assert_eq!(
            classify_scale_a(&s3_1, m_gm_eq, "test")?,
            ScaleKind::PerAxis
        );
        let out_gm_eq = Shape::try_new(&[3, 3, 2])?;
        assert_eq!(
            align_scale_a_to_output(&s3_1, m_gm_eq, None, &out_gm_eq, "test")?.dims(),
            &[1, 3, 1]
        );
        assert_eq!(
            classify_scale_a(&s3_3, m_gm_eq, "test")?,
            ScaleKind::PerGroupAxis
        );
        // When G != M, [G, 1] still classifies as PerGroupAxis (scales along group dim).
        let m_gm_diff = GroupedMmMode::Ragged2d2d {
            m: 4,
            total_k: 4,
            g: 3,
            n: 2,
        };
        assert_eq!(
            classify_scale_a(&s3_1, m_gm_diff, "test")?,
            ScaleKind::PerGroupAxis
        );

        // End-to-end Ragged2d2d forward + backward with G == M == N == 2, scale_a [2, 1], scale_b [2].
        let a = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5],
            &[2, 4],
            Device::Cpu,
        )?;
        let b = Tensor::from_f64(
            &[0.5, -1.0, 1.5, 0.25, 2.0, 0.5, -0.5, 1.0],
            &[4, 2],
            Device::Cpu,
        )?;
        let offs = Tensor::from_i32(&[2, 4], &[2], Device::Cpu)?;
        let sa = Tensor::from_f64(&[2.0, 3.0], &[2, 1], Device::Cpu)?.with_requires_grad(true);
        let sb = Tensor::from_f64(&[5.0, 7.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let y = scaled_grouped_mm(&a, &b, &sa, &sb, Some(&offs), None, None)?;
        let unscaled = grouped_mm(&a, &b, Some(&offs), None, None)?;
        let expected = unscaled
            .mul(&sa.reshape(&[1, 2, 1])?)?
            .mul(&sb.reshape(&[1, 1, 2])?)?;
        let y_v = y.to_f64_vec()?;
        let e_v = expected.to_f64_vec()?;
        for (i, (&yv, &ev)) in y_v.iter().zip(e_v.iter()).enumerate() {
            assert!(
                (yv - ev).abs() < 1e-12,
                "scaled_grouped_mm[{i}]: {yv} vs {ev}"
            );
        }
        let grads = grad_ext(
            &[y.sum_dims(&[], false)?],
            &[sa.clone(), sb.clone()],
            None,
            false,
            false,
            false,
        )?;
        let exp_dsa = unscaled
            .mul(&sb.reshape(&[1, 1, 2])?)?
            .sum_dims(&[0, 2], false)?
            .reshape(&[2, 1])?;
        let exp_dsb = unscaled
            .mul(&sa.reshape(&[1, 2, 1])?)?
            .sum_dims(&[0, 1], false)?;
        assert_eq!(grads[0].as_ref().expect("dsa").dims(), &[2, 1]);
        assert_eq!(grads[1].as_ref().expect("dsb").dims(), &[2]);
        for (got, exp) in grads[0]
            .as_ref()
            .expect("dsa")
            .to_f64_vec()?
            .iter()
            .zip(exp_dsa.to_f64_vec()?.iter())
        {
            assert!((got - exp).abs() < 1e-12, "dsa {got} vs {exp}");
        }
        for (got, exp) in grads[1]
            .as_ref()
            .expect("dsb")
            .to_f64_vec()?
            .iter()
            .zip(exp_dsb.to_f64_vec()?.iter())
        {
            assert!((got - exp).abs() < 1e-12, "dsb {got} vs {exp}");
        }
        Ok(())
    }

    #[test]
    fn ragged3d2d_2d_bias_backward_first_and_second_order() -> FireResult<()> {
        // 1. G = 2, M = 2, K = 2, total_n = 4, offs = [2, 3] (col 3 is inactive trailing padding).
        let a = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -0.5],
            &[2, 2, 2],
            Device::Cpu,
        )?;
        let b = Tensor::from_f64(
            &[0.5, -1.0, 1.5, 9.0, 2.0, 0.25, -0.5, 9.0],
            &[2, 4],
            Device::Cpu,
        )?;
        let offs = Tensor::from_i32(&[2, 3], &[2], Device::Cpu)?;
        let weights = Tensor::from_f64(
            &[1.0, 2.0, 3.0, 10.0, 4.0, 5.0, 6.0, 20.0],
            &[2, 4],
            Device::Cpu,
        )?;

        // [1, total_n] bias: expected dbias = [[1+4, 2+5, 3+6, 0]] = [[5, 7, 9, 0]]
        for create_graph in [false, true] {
            let bias = Tensor::from_f64(&[0.1, 0.2, 0.3, 0.4], &[1, 4], Device::Cpu)?
                .with_requires_grad(true);
            let y = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
            let loss = y.mul(&weights)?.sum_dims(&[], false)?;
            let grads = grad_ext(
                &[loss],
                std::slice::from_ref(&bias),
                None,
                false,
                create_graph,
                false,
            )?;
            let db = grads[0].as_ref().expect("dbias [1, 4]");
            assert_eq!(db.dims(), &[1, 4]);
            assert_eq!(db.to_f64_vec()?, vec![5.0, 7.0, 9.0, 0.0]);
        }

        // [1, 1] bias with G = 2: expected dbias = [[5 + 7 + 9]] = [[21]]
        for create_graph in [false, true] {
            let bias = Tensor::from_f64(&[0.5], &[1, 1], Device::Cpu)?.with_requires_grad(true);
            let y = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
            let loss = y.mul(&weights)?.sum_dims(&[], false)?;
            let grads = grad_ext(
                &[loss],
                std::slice::from_ref(&bias),
                None,
                false,
                create_graph,
                false,
            )?;
            let db = grads[0].as_ref().expect("dbias [1, 1]");
            assert_eq!(db.dims(), &[1, 1]);
            assert_eq!(db.to_f64_vec()?, vec![21.0]);
        }

        // [g, 1] bias with G = 2: group 0 cols [0,1] -> 5+7=12, group 1 col [2] -> 9
        for create_graph in [false, true] {
            let bias =
                Tensor::from_f64(&[0.5, -0.5], &[2, 1], Device::Cpu)?.with_requires_grad(true);
            let y = grouped_mm(&a, &b, Some(&offs), Some(&bias), None)?;
            let loss = y.mul(&weights)?.sum_dims(&[], false)?;
            let grads = grad_ext(
                &[loss],
                std::slice::from_ref(&bias),
                None,
                false,
                create_graph,
                false,
            )?;
            let db = grads[0].as_ref().expect("dbias [2, 1]");
            assert_eq!(db.dims(), &[2, 1]);
            assert_eq!(db.to_f64_vec()?, vec![12.0, 9.0]);
        }

        // 2. Edge case: G = 1, total_n = 1, bias [1, 1]
        let a1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2], Device::Cpu)?;
        let b1 = Tensor::from_f64(&[0.5, -1.0], &[2, 1], Device::Cpu)?;
        let offs1 = Tensor::from_i32(&[1], &[1], Device::Cpu)?;
        let w1 = Tensor::from_f64(&[2.5, 3.5], &[2, 1], Device::Cpu)?;
        for create_graph in [false, true] {
            let bias = Tensor::from_f64(&[0.25], &[1, 1], Device::Cpu)?.with_requires_grad(true);
            let y = grouped_mm(&a1, &b1, Some(&offs1), Some(&bias), None)?;
            let loss = y.mul(&w1)?.sum_dims(&[], false)?;
            let grads = grad_ext(
                &[loss],
                std::slice::from_ref(&bias),
                None,
                false,
                create_graph,
                false,
            )?;
            let db = grads[0].as_ref().expect("dbias [1, 1] g=1");
            assert_eq!(db.dims(), &[1, 1]);
            assert_eq!(db.to_f64_vec()?, vec![6.0]);
        }

        // 3. Edge case: G = 0, bias [0, 1]
        let a0 = Tensor::zeros(&[0, 2, 2], DType::F64, Device::Cpu)?;
        let b0 = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        let offs0 = Tensor::from_i32(&[], &[0], Device::Cpu)?;
        for create_graph in [false, true] {
            let bias = Tensor::zeros(&[0, 1], DType::F64, Device::Cpu)?.with_requires_grad(true);
            let y = grouped_mm(&a0, &b0, Some(&offs0), Some(&bias), None)?;
            let loss = y.sum_dims(&[], false)?;
            let grads = grad_ext(
                &[loss],
                std::slice::from_ref(&bias),
                None,
                false,
                create_graph,
                false,
            )?;
            let db = grads[0].as_ref().expect("dbias [0, 1] g=0");
            assert_eq!(db.dims(), &[0, 1]);
            assert_eq!(db.numel(), 0);
        }

        Ok(())
    }
}
