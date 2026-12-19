use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, read_f64_at, read_i32_at, require_cpu_buf, write_f64_at};
use crate::TensorView;

use super::{checked_byte_len, idx_2d, idx_3d, is_grouped_mm_float, validate_view_strides};

// Grouped GEMM (MoE): `grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`

/// Validated layout mode for grouped matrix multiplication (`torch.nn.functional.grouped_mm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupedMmMode {
    /// 3D × 3D batched GEMM: `[G, M, K] @ [G, K, N] -> [G, M, N]` (`offs == None`).
    Batched3d3d {
        g: usize,
        m: usize,
        k: usize,
        n: usize,
    },
    /// 2D × 3D ragged-M GEMM: `[TotalM, K] @ [G, K, N] -> [TotalM, N]` (`offs` slices dim 0 of A).
    Ragged2d3d {
        total_m: usize,
        g: usize,
        k: usize,
        n: usize,
    },
    /// 3D × 2D ragged-N GEMM: `[G, M, K] @ [K, TotalN] -> [M, TotalN]` (`offs` slices dim 1 of B).
    Ragged3d2d {
        g: usize,
        m: usize,
        k: usize,
        total_n: usize,
    },
    /// 2D × 2D ragged-K GEMM: `[M, TotalK] @ [TotalK, N] -> [G, M, N]` (`offs` slices dim 1 of A & dim 0 of B).
    Ragged2d2d {
        m: usize,
        total_k: usize,
        g: usize,
        n: usize,
    },
}

/// Returns the canonical gradient shape for `dbias` in `grouped_mm_backward`.
pub fn grouped_mm_dbias_shape(mode: GroupedMmMode) -> FireResult<Shape> {
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. }
        | GroupedMmMode::Ragged2d3d { g, n, .. }
        | GroupedMmMode::Ragged2d2d { g, n, .. } => Shape::try_new(&[g, n]),
        GroupedMmMode::Ragged3d2d { total_n, .. } => Shape::try_new(&[total_n]),
    }
}

#[derive(Debug, Clone, Copy)]
enum BiasLayout {
    None,
    BroadcastGn {
        offset: usize,
        g_stride: usize,
        n_stride: usize,
    },
    PerColTotalN {
        offset: usize,
        n_stride: usize,
    },
    PerGroupScalar {
        offset: usize,
        g_stride: usize,
    },
}

fn resolve_bias_layout(
    bias: Option<&TensorView<'_>>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<BiasLayout> {
    let Some(bv) = bias else {
        return Ok(BiasLayout::None);
    };
    validate_view_strides(bv, op)?;
    if !is_grouped_mm_float(bv.dtype) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: bias requires F32, F64, F16, or BF16 dtype, got {}",
            bv.dtype
        )));
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. }
        | GroupedMmMode::Ragged2d3d { g, n, .. }
        | GroupedMmMode::Ragged2d2d { g, n, .. } => {
            let target = Shape::try_new(&[g, n])?;
            let expanded = bv.strides.expand(bv.shape, &target).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: bias shape {} is not broadcastable to [{g}, {n}]",
                    bv.shape
                ))
            })?;
            let es = expanded.as_slice();
            Ok(BiasLayout::BroadcastGn {
                offset: bv.offset,
                g_stride: es[0],
                n_stride: es[1],
            })
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            let dims = bv.shape.dims();
            let s = bv.strides.as_slice();
            if dims.len() == 2 && dims[0] == g && dims[1] == 1 {
                return Ok(BiasLayout::PerGroupScalar {
                    offset: bv.offset,
                    g_stride: s[0],
                });
            }
            if dims.len() == 2 && dims[0] == 1 && (dims[1] == total_n || dims[1] == 1) {
                return Ok(BiasLayout::PerColTotalN {
                    offset: bv.offset,
                    n_stride: if dims[1] == 1 { 0 } else { s[1] },
                });
            }
            let target = Shape::try_new(&[total_n])?;
            let expanded = bv.strides.expand(bv.shape, &target).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: bias shape {} is not broadcastable to [{total_n}] or [{g}, 1]",
                    bv.shape
                ))
            })?;
            Ok(BiasLayout::PerColTotalN {
                offset: bv.offset,
                n_stride: expanded.as_slice()[0],
            })
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum ScaleLayout {
    Scalar {
        offset: usize,
    },
    PerGroup {
        offset: usize,
        g_stride: usize,
    },
    PerAxis {
        offset: usize,
        a_stride: usize,
    },
    PerGroupAxis {
        offset: usize,
        g_stride: usize,
        a_stride: usize,
    },
}

impl ScaleLayout {
    #[inline]
    fn read_f64(
        self,
        bytes: &[u8],
        dtype: DType,
        g_idx: usize,
        axis_idx: usize,
        op: &str,
    ) -> FireResult<f64> {
        let elem_idx = match self {
            Self::Scalar { offset } => offset,
            Self::PerGroup { offset, g_stride } => g_idx
                .checked_mul(g_stride)
                .and_then(|v| offset.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: scale index overflow")))?,
            Self::PerAxis { offset, a_stride } => axis_idx
                .checked_mul(a_stride)
                .and_then(|v| offset.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: scale index overflow")))?,
            Self::PerGroupAxis {
                offset,
                g_stride,
                a_stride,
            } => g_idx
                .checked_mul(g_stride)
                .and_then(|v| offset.checked_add(v))
                .and_then(|v| {
                    axis_idx
                        .checked_mul(a_stride)
                        .and_then(|w| v.checked_add(w))
                })
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: scale index overflow")))?,
        };
        read_f64_at(bytes, dtype, elem_idx)
    }
}

fn resolve_scale_a_layout(
    scale: &TensorView<'_>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<ScaleLayout> {
    validate_view_strides(scale, op)?;
    ensure_float_dtype(scale.dtype, op)?;
    let dims = scale.shape.dims();
    let s = scale.strides.as_slice();
    let off = scale.offset;

    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok(ScaleLayout::Scalar { offset: off });
    }

    match mode {
        GroupedMmMode::Batched3d3d { g, m, .. } | GroupedMmMode::Ragged3d2d { g, m, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
                if dims[0] == m {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
            } else if (dims.len() == 2 || (dims.len() == 3 && dims[2] == 1))
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                return Ok(ScaleLayout::PerGroupAxis {
                    offset: off,
                    g_stride: if dims[0] == 1 { 0 } else { s[0] },
                    a_stride: if dims[1] == 1 { 0 } else { s[1] },
                });
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with groups={g}, rows={m}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            if dims.len() == 1 || (dims.len() == 2 && dims[1] == 1) {
                if dims[0] == total_m {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
                if dims[0] == g {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with total_m={total_m}, groups={g}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d2d { m, g, .. } => {
            if dims.len() == 1 {
                if dims[0] == m {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
                if dims[0] == g {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
            } else if dims.len() == 2 {
                if dims[0] == m && dims[1] == 1 {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
                if (dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1) {
                    return Ok(ScaleLayout::PerGroupAxis {
                        offset: off,
                        g_stride: if dims[0] == 1 { 0 } else { s[0] },
                        a_stride: if dims[1] == 1 { 0 } else { s[1] },
                    });
                }
            } else if dims.len() == 3
                && dims[2] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                return Ok(ScaleLayout::PerGroupAxis {
                    offset: off,
                    g_stride: if dims[0] == 1 { 0 } else { s[0] },
                    a_stride: if dims[1] == 1 { 0 } else { s[1] },
                });
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with rows={m}, groups={g}",
                scale.shape
            )))
        }
    }
}

fn resolve_scale_b_layout(
    scale: &TensorView<'_>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<ScaleLayout> {
    validate_view_strides(scale, op)?;
    ensure_float_dtype(scale.dtype, op)?;
    let dims = scale.shape.dims();
    let s = scale.strides.as_slice();
    let off = scale.offset;

    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok(ScaleLayout::Scalar { offset: off });
    }

    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. } | GroupedMmMode::Ragged2d3d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
                if dims[0] == n {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                return Ok(ScaleLayout::PerGroupAxis {
                    offset: off,
                    g_stride: if dims[0] == 1 { 0 } else { s[0] },
                    a_stride: if dims[1] == 1 { 0 } else { s[1] },
                });
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                return Ok(ScaleLayout::PerGroupAxis {
                    offset: off,
                    g_stride: if dims[0] == 1 { 0 } else { s[0] },
                    a_stride: if dims[2] == 1 { 0 } else { s[2] },
                });
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d2d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == n {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
                if dims[0] == g {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                return Ok(ScaleLayout::PerGroupAxis {
                    offset: off,
                    g_stride: if dims[0] == 1 { 0 } else { s[0] },
                    a_stride: if dims[1] == 1 { 0 } else { s[1] },
                });
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                return Ok(ScaleLayout::PerGroupAxis {
                    offset: off,
                    g_stride: if dims[0] == 1 { 0 } else { s[0] },
                    a_stride: if dims[2] == 1 { 0 } else { s[2] },
                });
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            if dims.len() == 1 {
                if dims[0] == total_n {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[0],
                    });
                }
                if dims[0] == g {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
            } else if dims.len() == 2 {
                if dims[0] == 1 && dims[1] == total_n {
                    return Ok(ScaleLayout::PerAxis {
                        offset: off,
                        a_stride: s[1],
                    });
                }
                if dims[0] == g && dims[1] == 1 {
                    return Ok(ScaleLayout::PerGroup {
                        offset: off,
                        g_stride: s[0],
                    });
                }
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, total_n={total_n}",
                scale.shape
            )))
        }
    }
}

fn validate_grouped_mm_core(
    mat_a: &TensorView<'_>,
    mat_b: &TensorView<'_>,
    offs: Option<&TensorView<'_>>,
    bias: Option<&TensorView<'_>>,
    out_dtype: Option<DType>,
    allow_fp8: bool,
    op: &str,
) -> FireResult<(GroupedMmMode, Shape, DType, BiasLayout)> {
    validate_view_strides(mat_a, op)?;
    validate_view_strides(mat_b, op)?;

    if allow_fp8 {
        ensure_float_dtype(mat_a.dtype, op)?;
        ensure_float_dtype(mat_b.dtype, op)?;
        let a_fp8 = matches!(mat_a.dtype, DType::F8E4M3Fn | DType::F8E5M2);
        let b_fp8 = matches!(mat_b.dtype, DType::F8E4M3Fn | DType::F8E5M2);
        if !a_fp8 && !b_fp8 && mat_a.dtype != mat_b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: mat_a ({}) and mat_b ({}) dtypes must match",
                mat_a.dtype, mat_b.dtype
            )));
        }
    } else {
        if !is_grouped_mm_float(mat_a.dtype) || !is_grouped_mm_float(mat_b.dtype) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: requires F32, F64, F16, or BF16 inputs, got {} and {}",
                mat_a.dtype, mat_b.dtype
            )));
        }
        if mat_a.dtype != mat_b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: mat_a ({}) and mat_b ({}) dtypes must match",
                mat_a.dtype, mat_b.dtype
            )));
        }
    }

    let resolved_out_dtype = match out_dtype {
        Some(dt) => dt,
        None => {
            if matches!(mat_a.dtype, DType::F8E4M3Fn | DType::F8E5M2)
                || matches!(mat_b.dtype, DType::F8E4M3Fn | DType::F8E5M2)
            {
                DType::F32
            } else {
                mat_a.dtype
            }
        }
    };
    if !is_grouped_mm_float(resolved_out_dtype) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: out_dtype must be F32, F64, F16, or BF16, got {resolved_out_dtype}"
        )));
    }

    let a_dims = mat_a.shape.dims();
    let b_dims = mat_b.shape.dims();
    let a_rank = a_dims.len();
    let b_rank = b_dims.len();
    if !(a_rank == 2 || a_rank == 3) || !(b_rank == 2 || b_rank == 3) {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: mat_a and mat_b must be 2D or 3D, got {} and {}",
            mat_a.shape, mat_b.shape
        )));
    }

    let (mode, out_shape) = match (a_rank, b_rank) {
        (3, 3) => {
            if offs.is_some() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: offs must be None when both mat_a and mat_b are 3D"
                )));
            }
            let (g_a, m, k_a) = (a_dims[0], a_dims[1], a_dims[2]);
            let (g_b, k_b, n) = (b_dims[0], b_dims[1], b_dims[2]);
            if g_a != g_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: batch/group dim mismatch {} vs {}",
                    mat_a.shape, mat_b.shape
                )));
            }
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: contraction dim mismatch {} vs {}",
                    mat_a.shape, mat_b.shape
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
            validate_offs_meta(ov, op)?;
            let (total_m, k_a) = (a_dims[0], a_dims[1]);
            let (g, k_b, n) = (b_dims[0], b_dims[1], b_dims[2]);
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: contraction dim mismatch {} vs {}",
                    mat_a.shape, mat_b.shape
                )));
            }
            if ov.shape.dims()[0] != g {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: offs length {} must match mat_b group dim {g}",
                    ov.shape.dims()[0]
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
            validate_offs_meta(ov, op)?;
            let (g, m, k_a) = (a_dims[0], a_dims[1], a_dims[2]);
            let (k_b, total_n) = (b_dims[0], b_dims[1]);
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: contraction dim mismatch {} vs {}",
                    mat_a.shape, mat_b.shape
                )));
            }
            if ov.shape.dims()[0] != g {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: offs length {} must match mat_a group dim {g}",
                    ov.shape.dims()[0]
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
            validate_offs_meta(ov, op)?;
            let (m, total_k_a) = (a_dims[0], a_dims[1]);
            let (total_k_b, n) = (b_dims[0], b_dims[1]);
            if total_k_a != total_k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: contraction dim mismatch {} vs {}",
                    mat_a.shape, mat_b.shape
                )));
            }
            let g = ov.shape.dims()[0];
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
        _ => {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: unsupported ranks ({a_rank}, {b_rank})"
            )));
        }
    };

    let bias_layout = resolve_bias_layout(bias, mode, op)?;
    Ok((mode, out_shape, resolved_out_dtype, bias_layout))
}

fn validate_offs_meta(ov: &TensorView<'_>, op: &str) -> FireResult<()> {
    validate_view_strides(ov, op)?;
    if ov.dtype != DType::I32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: offs must have dtype I32, got {}",
            ov.dtype
        )));
    }
    if ov.shape.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: offs must be 1D, got shape {}",
            ov.shape
        )));
    }
    Ok(())
}

fn read_and_validate_offs_cpu(
    ov: TensorView<'_>,
    expected_groups: usize,
    total_dim: usize,
    op: &str,
) -> FireResult<Vec<usize>> {
    let offs_buf = require_cpu_buf(&ov)?;
    let bytes = offs_buf.as_slice();
    let stride = ov.strides.as_slice()[0];
    let mut ends = Vec::with_capacity(expected_groups);
    let mut prev = 0usize;
    for g in 0..expected_groups {
        let elem_idx = g
            .checked_mul(stride)
            .and_then(|v| ov.offset.checked_add(v))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs index overflow")))?;
        let raw = read_i32_at(bytes, elem_idx)?;
        if raw < 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs[{g}] = {raw} must be non-negative"
            )));
        }
        let end = raw as usize;
        if end < prev {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs must be monotonically non-decreasing, got offs[{g}] = {end} < prev {prev}"
            )));
        }
        if end > total_dim {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs[{g}] = {end} exceeds ragged dimension {total_dim}"
            )));
        }
        ends.push(end);
        prev = end;
    }
    Ok(ends)
}

#[inline]
fn read_bias_f64(
    bias: Option<(&[u8], DType)>,
    layout: BiasLayout,
    g_idx: usize,
    col_idx: usize,
    op: &str,
) -> FireResult<f64> {
    let Some((bytes, dtype)) = bias else {
        return Ok(0.0);
    };
    match layout {
        BiasLayout::None => Ok(0.0),
        BiasLayout::BroadcastGn {
            offset,
            g_stride,
            n_stride,
        } => {
            let elem_idx = g_idx
                .checked_mul(g_stride)
                .and_then(|v| offset.checked_add(v))
                .and_then(|v| col_idx.checked_mul(n_stride).and_then(|w| v.checked_add(w)))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: bias index overflow")))?;
            read_f64_at(bytes, dtype, elem_idx)
        }
        BiasLayout::PerColTotalN { offset, n_stride } => {
            let elem_idx = col_idx
                .checked_mul(n_stride)
                .and_then(|v| offset.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: bias index overflow")))?;
            read_f64_at(bytes, dtype, elem_idx)
        }
        BiasLayout::PerGroupScalar { offset, g_stride } => {
            let elem_idx = g_idx
                .checked_mul(g_stride)
                .and_then(|v| offset.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: bias index overflow")))?;
            read_f64_at(bytes, dtype, elem_idx)
        }
    }
}

/// Validates shapes, ranks, dtypes, `offs` metadata, and optional `bias` for `grouped_mm`.
pub fn validate_grouped_mm(
    mat_a: &TensorView<'_>,
    mat_b: &TensorView<'_>,
    offs: Option<&TensorView<'_>>,
    bias: Option<&TensorView<'_>>,
    out_dtype: Option<DType>,
) -> FireResult<(GroupedMmMode, Shape, DType)> {
    let (mode, out_shape, resolved_out_dtype, _) =
        validate_grouped_mm_core(mat_a, mat_b, offs, bias, out_dtype, false, "grouped_mm")?;
    Ok((mode, out_shape, resolved_out_dtype))
}

/// Validates shapes, ranks, dtypes, scales, `offs` metadata, and optional `bias` for `scaled_grouped_mm`.
#[allow(clippy::too_many_arguments)]
pub fn validate_scaled_grouped_mm(
    mat_a: &TensorView<'_>,
    mat_b: &TensorView<'_>,
    scale_a: &TensorView<'_>,
    scale_b: &TensorView<'_>,
    offs: Option<&TensorView<'_>>,
    bias: Option<&TensorView<'_>>,
    out_dtype: Option<DType>,
) -> FireResult<(GroupedMmMode, Shape, DType)> {
    let (mode, out_shape, resolved_out_dtype, _) = validate_grouped_mm_core(
        mat_a,
        mat_b,
        offs,
        bias,
        out_dtype,
        true,
        "scaled_grouped_mm",
    )?;
    let _ = resolve_scale_a_layout(scale_a, mode, "scaled_grouped_mm")?;
    let _ = resolve_scale_b_layout(scale_b, mode, "scaled_grouped_mm")?;
    Ok((mode, out_shape, resolved_out_dtype))
}

#[allow(clippy::too_many_arguments)]
fn run_grouped_mm_impl(
    pool: &Arc<CpuSlabPool>,
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    scales: Option<(TensorView<'_>, TensorView<'_>, ScaleLayout, ScaleLayout)>,
    offs: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    mode: GroupedMmMode,
    out_shape: Shape,
    out_dtype: DType,
    bias_layout: BiasLayout,
    op: &str,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let a_bytes = require_cpu_buf(&mat_a)?.as_slice();
    let b_bytes = require_cpu_buf(&mat_b)?.as_slice();
    let bias_data = match bias {
        Some(bv) => Some((require_cpu_buf(&bv)?.as_slice(), bv.dtype)),
        None => None,
    };
    let scale_data = match scales {
        Some((sa, sb, la, lb)) => Some((
            require_cpu_buf(&sa)?.as_slice(),
            sa.dtype,
            la,
            require_cpu_buf(&sb)?.as_slice(),
            sb.dtype,
            lb,
        )),
        None => None,
    };

    let group_ends: Option<Vec<usize>> = match mode {
        GroupedMmMode::Batched3d3d { .. } => None,
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            Some(read_and_validate_offs_cpu(ov, g, total_m, op)?)
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            Some(read_and_validate_offs_cpu(ov, g, total_n, op)?)
        }
        GroupedMmMode::Ragged2d2d { total_k, g, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            Some(read_and_validate_offs_cpu(ov, g, total_k, op)?)
        }
    };

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, out_dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }
    let out_slice = out.as_mut_slice();

    let eval_scale = |g_idx: usize, row_idx: usize, col_idx: usize| -> FireResult<f64> {
        if let Some((sa_bytes, sa_dt, la, sb_bytes, sb_dt, lb)) = scale_data {
            let va = la.read_f64(sa_bytes, sa_dt, g_idx, row_idx, op)?;
            let vb = lb.read_f64(sb_bytes, sb_dt, g_idx, col_idx, op)?;
            Ok(va * vb)
        } else {
            Ok(1.0)
        }
    };

    match mode {
        GroupedMmMode::Batched3d3d { g, m, k, n } => {
            for b in 0..g {
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let va =
                                read_f64_at(a_bytes, mat_a.dtype, idx_3d(&mat_a, b, r, p, op)?)?;
                            let vb =
                                read_f64_at(b_bytes, mat_b.dtype, idx_3d(&mat_b, b, p, c, op)?)?;
                            acc += va * vb;
                        }
                        let sc = eval_scale(b, r, c)?;
                        let bv = read_bias_f64(bias_data, bias_layout, b, c, op)?;
                        let flat = (b * m + r) * n + c;
                        write_f64_at(out_slice, out_dtype, flat, acc * sc + bv)?;
                    }
                }
            }
        }
        GroupedMmMode::Ragged2d3d { g, k, n, .. } => {
            let ends = group_ends
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let mut start = 0usize;
            for (b, &end) in ends.iter().enumerate().take(g) {
                for r in start..end {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let va = read_f64_at(a_bytes, mat_a.dtype, idx_2d(&mat_a, r, p, op)?)?;
                            let vb =
                                read_f64_at(b_bytes, mat_b.dtype, idx_3d(&mat_b, b, p, c, op)?)?;
                            acc += va * vb;
                        }
                        let sc = eval_scale(b, r, c)?;
                        let bv = read_bias_f64(bias_data, bias_layout, b, c, op)?;
                        let flat = r * n + c;
                        write_f64_at(out_slice, out_dtype, flat, acc * sc + bv)?;
                    }
                }
                start = end;
            }
        }
        GroupedMmMode::Ragged3d2d { g, m, k, total_n } => {
            let ends = group_ends
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let mut start = 0usize;
            for (b, &end) in ends.iter().enumerate().take(g) {
                for r in 0..m {
                    for c in start..end {
                        let mut acc = 0.0f64;
                        for p in 0..k {
                            let va =
                                read_f64_at(a_bytes, mat_a.dtype, idx_3d(&mat_a, b, r, p, op)?)?;
                            let vb = read_f64_at(b_bytes, mat_b.dtype, idx_2d(&mat_b, p, c, op)?)?;
                            acc += va * vb;
                        }
                        let sc = eval_scale(b, r, c)?;
                        let bv = read_bias_f64(bias_data, bias_layout, b, c, op)?;
                        let flat = r * total_n + c;
                        write_f64_at(out_slice, out_dtype, flat, acc * sc + bv)?;
                    }
                }
                start = end;
            }
        }
        GroupedMmMode::Ragged2d2d { m, g, n, .. } => {
            let ends = group_ends
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            let mut start = 0usize;
            for (b, &end) in ends.iter().enumerate().take(g) {
                for r in 0..m {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for p in start..end {
                            let va = read_f64_at(a_bytes, mat_a.dtype, idx_2d(&mat_a, r, p, op)?)?;
                            let vb = read_f64_at(b_bytes, mat_b.dtype, idx_2d(&mat_b, p, c, op)?)?;
                            acc += va * vb;
                        }
                        let sc = eval_scale(b, r, c)?;
                        let bv = read_bias_f64(bias_data, bias_layout, b, c, op)?;
                        let flat = (b * m + r) * n + c;
                        write_f64_at(out_slice, out_dtype, flat, acc * sc + bv)?;
                    }
                }
                start = end;
            }
        }
    }

    Ok((out_shape, out))
}

/// Executes grouped GEMM (`Batched3d3d`, `Ragged2d3d`, `Ragged3d2d`, `Ragged2d2d`) on CPU
/// in `f64` accumulation precision for `F32`, `F64`, `F16`, and `BF16`.
pub fn run_grouped_mm(
    pool: &Arc<CpuSlabPool>,
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    offs: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_dtype: Option<DType>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (mode, out_shape, resolved_out_dtype, bias_layout) = validate_grouped_mm_core(
        &mat_a,
        &mat_b,
        offs.as_ref(),
        bias.as_ref(),
        out_dtype,
        false,
        "grouped_mm",
    )?;
    run_grouped_mm_impl(
        pool,
        mat_a,
        mat_b,
        None,
        offs,
        bias,
        mode,
        out_shape,
        resolved_out_dtype,
        bias_layout,
        "grouped_mm",
    )
}

/// Executes scaled grouped GEMM (supporting FP8/float inputs and scalar, per-group `[G]`,
/// per-row `[TotalM]`/`[G, M]`, and per-col `[N]`/`[G, N]` scales) on CPU.
#[allow(clippy::too_many_arguments)]
pub fn run_scaled_grouped_mm(
    pool: &Arc<CpuSlabPool>,
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    scale_a: TensorView<'_>,
    scale_b: TensorView<'_>,
    offs: Option<TensorView<'_>>,
    bias: Option<TensorView<'_>>,
    out_dtype: Option<DType>,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let (mode, out_shape, resolved_out_dtype, bias_layout) = validate_grouped_mm_core(
        &mat_a,
        &mat_b,
        offs.as_ref(),
        bias.as_ref(),
        out_dtype,
        true,
        "scaled_grouped_mm",
    )?;
    let layout_a = resolve_scale_a_layout(&scale_a, mode, "scaled_grouped_mm")?;
    let layout_b = resolve_scale_b_layout(&scale_b, mode, "scaled_grouped_mm")?;
    run_grouped_mm_impl(
        pool,
        mat_a,
        mat_b,
        Some((scale_a, scale_b, layout_a, layout_b)),
        offs,
        bias,
        mode,
        out_shape,
        resolved_out_dtype,
        bias_layout,
        "scaled_grouped_mm",
    )
}

/// Computes exact mathematical gradients `(dA, dB, dbias)` for `grouped_mm` across all 4 modes.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn run_grouped_mm_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    mat_a: TensorView<'_>,
    mat_b: TensorView<'_>,
    offs: Option<TensorView<'_>>,
    need_da: bool,
    need_db: bool,
    need_dbias: bool,
) -> FireResult<(
    Option<PooledCpuBuffer>,
    Option<PooledCpuBuffer>,
    Option<PooledCpuBuffer>,
)> {
    let op = "grouped_mm_backward";
    validate_view_strides(&grad_out, op)?;
    let (mode, expected_out_shape, _, _) = validate_grouped_mm_core(
        &mat_a,
        &mat_b,
        offs.as_ref(),
        None,
        Some(grad_out.dtype),
        false,
        op,
    )?;
    if grad_out.shape != &expected_out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match expected forward output shape {expected_out_shape}",
            grad_out.shape
        )));
    }

    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let a_bytes = require_cpu_buf(&mat_a)?.as_slice();
    let b_bytes = require_cpu_buf(&mat_b)?.as_slice();

    let group_ends: Option<Vec<usize>> = match mode {
        GroupedMmMode::Batched3d3d { .. } => None,
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            Some(read_and_validate_offs_cpu(ov, g, total_m, op)?)
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            Some(read_and_validate_offs_cpu(ov, g, total_n, op)?)
        }
        GroupedMmMode::Ragged2d2d { total_k, g, .. } => {
            let ov =
                offs.ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            Some(read_and_validate_offs_cpu(ov, g, total_k, op)?)
        }
    };

    let mut da_buf = if need_da {
        let bytes = checked_byte_len(mat_a.shape.checked_numel()?, mat_a.dtype, op)?;
        Some(pool.alloc_zeroed(bytes)?)
    } else {
        None
    };
    let mut db_buf = if need_db {
        let bytes = checked_byte_len(mat_b.shape.checked_numel()?, mat_b.dtype, op)?;
        Some(pool.alloc_zeroed(bytes)?)
    } else {
        None
    };
    let dbias_shape = grouped_mm_dbias_shape(mode)?;
    let mut dbias_buf = if need_dbias {
        let bytes = checked_byte_len(dbias_shape.checked_numel()?, grad_out.dtype, op)?;
        Some(pool.alloc_zeroed(bytes)?)
    } else {
        None
    };

    match mode {
        GroupedMmMode::Batched3d3d { g, m, k, n } => {
            if let Some(ref mut da) = da_buf {
                let dst = da.as_mut_slice();
                for b in 0..g {
                    for r in 0..m {
                        for p in 0..k {
                            let mut acc = 0.0f64;
                            for c in 0..n {
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_3d(&grad_out, b, r, c, op)?,
                                )?;
                                let vb = read_f64_at(
                                    b_bytes,
                                    mat_b.dtype,
                                    idx_3d(&mat_b, b, p, c, op)?,
                                )?;
                                acc += vg * vb;
                            }
                            write_f64_at(dst, mat_a.dtype, (b * m + r) * k + p, acc)?;
                        }
                    }
                }
            }
            if let Some(ref mut db) = db_buf {
                let dst = db.as_mut_slice();
                for b in 0..g {
                    for p in 0..k {
                        for c in 0..n {
                            let mut acc = 0.0f64;
                            for r in 0..m {
                                let va = read_f64_at(
                                    a_bytes,
                                    mat_a.dtype,
                                    idx_3d(&mat_a, b, r, p, op)?,
                                )?;
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_3d(&grad_out, b, r, c, op)?,
                                )?;
                                acc += va * vg;
                            }
                            write_f64_at(dst, mat_b.dtype, (b * k + p) * n + c, acc)?;
                        }
                    }
                }
            }
            if let Some(ref mut dbias) = dbias_buf {
                let dst = dbias.as_mut_slice();
                for b in 0..g {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for r in 0..m {
                            acc += read_f64_at(
                                g_bytes,
                                grad_out.dtype,
                                idx_3d(&grad_out, b, r, c, op)?,
                            )?;
                        }
                        write_f64_at(dst, grad_out.dtype, b * n + c, acc)?;
                    }
                }
            }
        }
        GroupedMmMode::Ragged2d3d { g, k, n, .. } => {
            let ends = group_ends
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            if let Some(ref mut da) = da_buf {
                let dst = da.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for r in start..end {
                        for p in 0..k {
                            let mut acc = 0.0f64;
                            for c in 0..n {
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_2d(&grad_out, r, c, op)?,
                                )?;
                                let vb = read_f64_at(
                                    b_bytes,
                                    mat_b.dtype,
                                    idx_3d(&mat_b, b, p, c, op)?,
                                )?;
                                acc += vg * vb;
                            }
                            write_f64_at(dst, mat_a.dtype, r * k + p, acc)?;
                        }
                    }
                    start = end;
                }
            }
            if let Some(ref mut db) = db_buf {
                let dst = db.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for p in 0..k {
                        for c in 0..n {
                            let mut acc = 0.0f64;
                            for r in start..end {
                                let va =
                                    read_f64_at(a_bytes, mat_a.dtype, idx_2d(&mat_a, r, p, op)?)?;
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_2d(&grad_out, r, c, op)?,
                                )?;
                                acc += va * vg;
                            }
                            write_f64_at(dst, mat_b.dtype, (b * k + p) * n + c, acc)?;
                        }
                    }
                    start = end;
                }
            }
            if let Some(ref mut dbias) = dbias_buf {
                let dst = dbias.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for r in start..end {
                            acc +=
                                read_f64_at(g_bytes, grad_out.dtype, idx_2d(&grad_out, r, c, op)?)?;
                        }
                        write_f64_at(dst, grad_out.dtype, b * n + c, acc)?;
                    }
                    start = end;
                }
            }
        }
        GroupedMmMode::Ragged3d2d { g, m, k, total_n } => {
            let ends = group_ends
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            if let Some(ref mut da) = da_buf {
                let dst = da.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for r in 0..m {
                        for p in 0..k {
                            let mut acc = 0.0f64;
                            for c in start..end {
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_2d(&grad_out, r, c, op)?,
                                )?;
                                let vb =
                                    read_f64_at(b_bytes, mat_b.dtype, idx_2d(&mat_b, p, c, op)?)?;
                                acc += vg * vb;
                            }
                            write_f64_at(dst, mat_a.dtype, (b * m + r) * k + p, acc)?;
                        }
                    }
                    start = end;
                }
            }
            if let Some(ref mut db) = db_buf {
                let dst = db.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for p in 0..k {
                        for c in start..end {
                            let mut acc = 0.0f64;
                            for r in 0..m {
                                let va = read_f64_at(
                                    a_bytes,
                                    mat_a.dtype,
                                    idx_3d(&mat_a, b, r, p, op)?,
                                )?;
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_2d(&grad_out, r, c, op)?,
                                )?;
                                acc += va * vg;
                            }
                            write_f64_at(dst, mat_b.dtype, p * total_n + c, acc)?;
                        }
                    }
                    start = end;
                }
            }
            if let Some(ref mut dbias) = dbias_buf {
                let dst = dbias.as_mut_slice();
                let mut start = 0usize;
                for &end in ends.iter().take(g) {
                    for c in start..end {
                        let mut acc = 0.0f64;
                        for r in 0..m {
                            acc +=
                                read_f64_at(g_bytes, grad_out.dtype, idx_2d(&grad_out, r, c, op)?)?;
                        }
                        write_f64_at(dst, grad_out.dtype, c, acc)?;
                    }
                    start = end;
                }
            }
        }
        GroupedMmMode::Ragged2d2d { m, total_k, g, n } => {
            let ends = group_ends
                .as_ref()
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: missing offs")))?;
            if let Some(ref mut da) = da_buf {
                let dst = da.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for r in 0..m {
                        for p in start..end {
                            let mut acc = 0.0f64;
                            for c in 0..n {
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_3d(&grad_out, b, r, c, op)?,
                                )?;
                                let vb =
                                    read_f64_at(b_bytes, mat_b.dtype, idx_2d(&mat_b, p, c, op)?)?;
                                acc += vg * vb;
                            }
                            write_f64_at(dst, mat_a.dtype, r * total_k + p, acc)?;
                        }
                    }
                    start = end;
                }
            }
            if let Some(ref mut db) = db_buf {
                let dst = db.as_mut_slice();
                let mut start = 0usize;
                for (b, &end) in ends.iter().enumerate().take(g) {
                    for p in start..end {
                        for c in 0..n {
                            let mut acc = 0.0f64;
                            for r in 0..m {
                                let va =
                                    read_f64_at(a_bytes, mat_a.dtype, idx_2d(&mat_a, r, p, op)?)?;
                                let vg = read_f64_at(
                                    g_bytes,
                                    grad_out.dtype,
                                    idx_3d(&grad_out, b, r, c, op)?,
                                )?;
                                acc += va * vg;
                            }
                            write_f64_at(dst, mat_b.dtype, p * n + c, acc)?;
                        }
                    }
                    start = end;
                }
            }
            if let Some(ref mut dbias) = dbias_buf {
                let dst = dbias.as_mut_slice();
                for b in 0..g {
                    for c in 0..n {
                        let mut acc = 0.0f64;
                        for r in 0..m {
                            acc += read_f64_at(
                                g_bytes,
                                grad_out.dtype,
                                idx_3d(&grad_out, b, r, c, op)?,
                            )?;
                        }
                        write_f64_at(dst, grad_out.dtype, b * n + c, acc)?;
                    }
                }
            }
        }
    }

    Ok((da_buf, db_buf, dbias_buf))
}
