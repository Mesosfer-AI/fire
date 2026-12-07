#![forbid(unsafe_code)]
//! Wave 13 CPU kernels and validators for grouped GEMM / MoE (`grouped_mm`, `scaled_grouped_mm`,
//! `grouped_mm_backward`), Kronecker product (`kron`), `renorm` + analytical VJP (`renorm_backward`),
//! `hardshrink` + `hardshrink_backward`, and `unfold1d_view_backward`.
//!
//! Zero `unsafe` code and zero panics in production paths.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, read_f64_at, read_i32_at, require_cpu_buf, write_f64_at};
use crate::dispatch_surface::axis_layout;
use crate::TensorView;

/// Exact PyTorch `RenormKernel.cpp` denominator epsilon (`1e-7`).
const RENORM_EPS: f64 = 1e-7;

// ============================================================================
// Shared Validation & Element-Access Helpers
// ============================================================================

#[inline]
fn validate_view_strides(view: &TensorView<'_>, op: &str) -> FireResult<()> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: stride rank {} does not match shape rank {}",
            view.strides.as_slice().len(),
            view.shape.rank()
        )));
    }
    Ok(())
}

#[inline]
fn checked_byte_len(numel: usize, dtype: DType, op: &str) -> FireResult<usize> {
    numel
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: byte size overflows usize")))
}

#[inline]
fn is_grouped_mm_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16)
}

#[inline]
fn view_elem_offset(view: &TensorView<'_>, flat: usize, op: &str) -> FireResult<usize> {
    if view.is_contiguous() {
        view.offset
            .checked_add(flat)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: contiguous index overflow")))
    } else {
        Ok(view.strides.offset_for_flat(view.shape, view.offset, flat))
    }
}

#[inline]
fn idx_2d(view: &TensorView<'_>, r: usize, c: usize, op: &str) -> FireResult<usize> {
    let s = view.strides.as_slice();
    r.checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| c.checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: 2D index ({r}, {c}) overflow")))
}

#[inline]
fn idx_3d(view: &TensorView<'_>, b: usize, r: usize, c: usize, op: &str) -> FireResult<usize> {
    let s = view.strides.as_slice();
    b.checked_mul(s[0])
        .and_then(|v| view.offset.checked_add(v))
        .and_then(|v| r.checked_mul(s[1]).and_then(|w| v.checked_add(w)))
        .and_then(|v| c.checked_mul(s[2]).and_then(|w| v.checked_add(w)))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: 3D index ({b}, {r}, {c}) overflow")))
}

#[inline]
fn sign_f64(x: f64) -> f64 {
    if x.is_nan() {
        f64::NAN
    } else if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[inline]
fn read_complex_f64_at(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<(f64, f64)> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Complex index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex index {elem_idx} (bytes {start}..{end}) out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    match dtype {
        DType::Complex64 => {
            let re = f32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]);
            let im = f32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]);
            Ok((f64::from(re), f64::from(im)))
        }
        DType::Complex128 => {
            let re = f64::from_le_bytes([
                slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
            ]);
            let im = f64::from_le_bytes([
                slice[8], slice[9], slice[10], slice[11], slice[12], slice[13], slice[14],
                slice[15],
            ]);
            Ok((re, im))
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected complex dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_complex_f64_at(
    bytes: &mut [u8],
    dtype: DType,
    elem_idx: usize,
    re: f64,
    im: f64,
) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} overflows byte end"
        ))
    })?;
    let byte_len = bytes.len();
    let slot = bytes.get_mut(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Complex output index {elem_idx} out of bounds for buffer of {byte_len} bytes"
        ))
    })?;
    match dtype {
        DType::Complex64 => {
            slot[0..4].copy_from_slice(&(re as f32).to_le_bytes());
            slot[4..8].copy_from_slice(&(im as f32).to_le_bytes());
            Ok(())
        }
        DType::Complex128 => {
            slot[0..8].copy_from_slice(&re.to_le_bytes());
            slot[8..16].copy_from_slice(&im.to_le_bytes());
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected complex dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn read_any_as_complex_f64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<(f64, f64)> {
    if dtype.is_complex() {
        read_complex_f64_at(bytes, dtype, elem_idx)
    } else {
        Ok((read_scalar_as_f64(bytes, dtype, elem_idx)?, 0.0))
    }
}

#[inline]
fn read_scalar_as_f64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<f64> {
    if dtype.is_floating_point() {
        return read_f64_at(bytes, dtype, elem_idx);
    }
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Scalar index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Scalar index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Scalar index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    match dtype {
        DType::I8 => Ok(f64::from(slice[0] as i8)),
        DType::U8 => Ok(f64::from(slice[0])),
        DType::Bool => Ok(if slice[0] != 0 { 1.0 } else { 0.0 }),
        DType::I16 => Ok(f64::from(i16::from_le_bytes([slice[0], slice[1]]))),
        DType::U16 => Ok(f64::from(u16::from_le_bytes([slice[0], slice[1]]))),
        DType::I32 => Ok(f64::from(i32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::U32 => Ok(f64::from(u32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::I64 => Ok(i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as f64),
        DType::U64 => Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as f64),
        _ => Err(FireError::DTypeMismatch(format!(
            "Cannot read {dtype} as real scalar"
        ))),
    }
}

/// Reads any integer or `Bool` element into two's-complement `u64` (sign-extending signed types
/// and zero-extending unsigned/bool types) for exact low-bit wrapping multiplication.
#[inline]
fn read_int_or_bool_as_u64(bytes: &[u8], dtype: DType, elem_idx: usize) -> FireResult<u64> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Integer index {elem_idx} overflows byte offset"))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!("Integer index {elem_idx} overflows byte end"))
    })?;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer index {elem_idx} out of bounds for buffer of {} bytes",
            bytes.len()
        ))
    })?;
    match dtype {
        DType::I8 => Ok(i64::from(slice[0] as i8) as u64),
        DType::U8 => Ok(u64::from(slice[0])),
        DType::Bool => Ok(u64::from(slice[0] != 0)),
        DType::I16 => Ok(i64::from(i16::from_le_bytes([slice[0], slice[1]])) as u64),
        DType::U16 => Ok(u64::from(u16::from_le_bytes([slice[0], slice[1]]))),
        DType::I32 => {
            Ok(i64::from(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])) as u64)
        }
        DType::U32 => Ok(u64::from(u32::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3],
        ]))),
        DType::I64 => Ok(i64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ]) as u64),
        DType::U64 => Ok(u64::from_le_bytes([
            slice[0], slice[1], slice[2], slice[3], slice[4], slice[5], slice[6], slice[7],
        ])),
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected integer or Bool dtype, got {dtype}"
        ))),
    }
}

#[inline]
fn write_int_from_u64(bytes: &mut [u8], dtype: DType, elem_idx: usize, val: u64) -> FireResult<()> {
    let stride = dtype.byte_size();
    let start = elem_idx.checked_mul(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer output index {elem_idx} overflows byte offset"
        ))
    })?;
    let end = start.checked_add(stride).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer output index {elem_idx} overflows byte end"
        ))
    })?;
    let byte_len = bytes.len();
    let slot = bytes.get_mut(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "Integer output index {elem_idx} out of bounds for buffer of {byte_len} bytes"
        ))
    })?;
    match dtype {
        DType::I8 => {
            slot[0] = (val as i8) as u8;
            Ok(())
        }
        DType::U8 => {
            slot[0] = val as u8;
            Ok(())
        }
        DType::I16 => {
            slot.copy_from_slice(&(val as i16).to_le_bytes());
            Ok(())
        }
        DType::U16 => {
            slot.copy_from_slice(&(val as u16).to_le_bytes());
            Ok(())
        }
        DType::I32 => {
            slot.copy_from_slice(&(val as i32).to_le_bytes());
            Ok(())
        }
        DType::U32 => {
            slot.copy_from_slice(&(val as u32).to_le_bytes());
            Ok(())
        }
        DType::I64 => {
            slot.copy_from_slice(&(val as i64).to_le_bytes());
            Ok(())
        }
        DType::U64 => {
            slot.copy_from_slice(&val.to_le_bytes());
            Ok(())
        }
        _ => Err(FireError::DTypeMismatch(format!(
            "Expected integer dtype, got {dtype}"
        ))),
    }
}

// ============================================================================
// 1. Grouped GEMM (MoE): `grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`
// ============================================================================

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

// ============================================================================
// 2. Kronecker Product (`kron`)
// ============================================================================

/// Validates input views and `out_dtype`, returning the left-padded Kronecker product output shape.
pub fn validate_kron(
    a: &TensorView<'_>,
    b: &TensorView<'_>,
    out_dtype: DType,
) -> FireResult<Shape> {
    let op = "kron";
    validate_view_strides(a, op)?;
    validate_view_strides(b, op)?;

    if !out_dtype.is_complex() && (a.dtype.is_complex() || b.dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: complex inputs ({}, {}) require a complex out_dtype, got {out_dtype}",
            a.dtype, b.dtype
        )));
    }
    if !(out_dtype.is_floating_point() || out_dtype.is_complex())
        && (a.dtype.is_floating_point() || b.dtype.is_floating_point())
    {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: floating-point inputs ({}, {}) require floating-point or complex out_dtype, got {out_dtype}",
            a.dtype, b.dtype
        )));
    }
    if out_dtype == DType::Bool && (a.dtype != DType::Bool || b.dtype != DType::Bool) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: Bool out_dtype requires Bool inputs, got {} and {}",
            a.dtype, b.dtype
        )));
    }

    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let max_rank = a_dims.len().max(b_dims.len());
    let pad_a = max_rank - a_dims.len();
    let pad_b = max_rank - b_dims.len();

    let mut out_dims = Vec::with_capacity(max_rank);
    for k in 0..max_rank {
        let da = if k < pad_a { 1 } else { a_dims[k - pad_a] };
        let db = if k < pad_b { 1 } else { b_dims[k - pad_b] };
        let dk = da.checked_mul(db).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "{op}: output dimension {k} overflows usize ({da} * {db})"
            ))
        })?;
        out_dims.push(dk);
    }
    Shape::try_new(&out_dims)
}

/// Computes the Kronecker product `kron(a, b)` on CPU across float, complex, integer, and `Bool` dtypes.
pub fn run_kron(
    pool: &Arc<CpuSlabPool>,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_dtype: DType,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    let op = "kron";
    let out_shape = validate_kron(&a, &b, out_dtype)?;
    let a_bytes = require_cpu_buf(&a)?.as_slice();
    let b_bytes = require_cpu_buf(&b)?.as_slice();

    let out_numel = out_shape.checked_numel()?;
    let out_bytes = checked_byte_len(out_numel, out_dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }
    let out_slice = out.as_mut_slice();

    let a_dims = a.shape.dims();
    let b_dims = b.shape.dims();
    let a_strides = a.strides.as_slice();
    let b_strides = b.strides.as_slice();
    let max_rank = a_dims.len().max(b_dims.len());
    let pad_a = max_rank - a_dims.len();
    let pad_b = max_rank - b_dims.len();

    let mut padded_a_strides = Vec::with_capacity(max_rank);
    let mut padded_b_dims = Vec::with_capacity(max_rank);
    let mut padded_b_strides = Vec::with_capacity(max_rank);
    let out_dims = out_shape.dims();
    for k in 0..max_rank {
        padded_a_strides.push(if k < pad_a { 0 } else { a_strides[k - pad_a] });
        padded_b_dims.push(if k < pad_b { 1 } else { b_dims[k - pad_b] });
        padded_b_strides.push(if k < pad_b { 0 } else { b_strides[k - pad_b] });
    }

    for flat in 0..out_numel {
        let mut rem = flat;
        let mut a_idx = a.offset;
        let mut b_idx = b.offset;
        for d in (0..max_rank).rev() {
            let od = out_dims[d];
            let coord = rem % od;
            rem /= od;
            let bd = padded_b_dims[d];
            let a_coord = coord / bd;
            let b_coord = coord % bd;
            a_idx = a_coord
                .checked_mul(padded_a_strides[d])
                .and_then(|v| a_idx.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: a index overflow")))?;
            b_idx = b_coord
                .checked_mul(padded_b_strides[d])
                .and_then(|v| b_idx.checked_add(v))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: b index overflow")))?;
        }

        if out_dtype.is_complex() {
            let (ar, ai) = read_any_as_complex_f64(a_bytes, a.dtype, a_idx)?;
            let (br, bi) = read_any_as_complex_f64(b_bytes, b.dtype, b_idx)?;
            let re = ar * br - ai * bi;
            let im = ar * bi + ai * br;
            write_complex_f64_at(out_slice, out_dtype, flat, re, im)?;
        } else if out_dtype.is_floating_point() {
            let va = read_scalar_as_f64(a_bytes, a.dtype, a_idx)?;
            let vb = read_scalar_as_f64(b_bytes, b.dtype, b_idx)?;
            write_f64_at(out_slice, out_dtype, flat, va * vb)?;
        } else if out_dtype == DType::Bool {
            let va = read_int_or_bool_as_u64(a_bytes, a.dtype, a_idx)? != 0;
            let vb = read_int_or_bool_as_u64(b_bytes, b.dtype, b_idx)? != 0;
            out_slice[flat] = u8::from(va && vb);
        } else {
            let va = read_int_or_bool_as_u64(a_bytes, a.dtype, a_idx)?;
            let vb = read_int_or_bool_as_u64(b_bytes, b.dtype, b_idx)?;
            write_int_from_u64(out_slice, out_dtype, flat, va.wrapping_mul(vb))?;
        }
    }

    Ok((out_shape, out))
}

// ============================================================================
// 3. `renorm` & `renorm_backward`
// ============================================================================

/// Validates arguments for `renorm` / `renorm_backward`.
pub fn validate_renorm(x: &TensorView<'_>, p: f64, dim: usize, maxnorm: f64) -> FireResult<()> {
    let op = "renorm";
    ensure_float_dtype(x.dtype, op)?;
    validate_view_strides(x, op)?;
    if x.shape.rank() == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: requires tensor with rank >= 1, got shape {}",
            x.shape
        )));
    }
    if dim >= x.shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if p.is_nan() || p <= 0.0 || p == f64::NEG_INFINITY {
        return Err(FireError::InvalidArgument(format!(
            "{op}: p must be strictly positive finite or +inf, got {p}"
        )));
    }
    if !maxnorm.is_finite() || maxnorm < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: maxnorm must be non-negative and finite, got {maxnorm}"
        )));
    }
    Ok(())
}

/// Computes the slice `p`-norm along all dimensions except `dim` for slice index `slice_i` in `f64`
/// with overflow-safe scaling.
#[allow(clippy::too_many_arguments)]
fn compute_slice_pnorm(
    x: &TensorView<'_>,
    x_bytes: &[u8],
    outer: usize,
    axis_len: usize,
    inner: usize,
    slice_i: usize,
    p: f64,
    op: &str,
) -> FireResult<f64> {
    let mut max_abs = 0.0f64;
    let mut has_nan = false;
    for o in 0..outer {
        let base = (o * axis_len + slice_i) * inner;
        for k in 0..inner {
            let elem_idx = view_elem_offset(x, base + k, op)?;
            let v = read_f64_at(x_bytes, x.dtype, elem_idx)?;
            if v.is_nan() {
                has_nan = true;
            } else {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
        }
    }
    if has_nan {
        return Ok(f64::NAN);
    }
    if p == f64::INFINITY || max_abs == 0.0 || max_abs.is_infinite() {
        return Ok(max_abs);
    }
    if p == 1.0 {
        let mut sum = 0.0f64;
        for o in 0..outer {
            let base = (o * axis_len + slice_i) * inner;
            for k in 0..inner {
                let elem_idx = view_elem_offset(x, base + k, op)?;
                sum += read_f64_at(x_bytes, x.dtype, elem_idx)?.abs();
            }
        }
        return Ok(sum);
    }
    if p == 2.0 {
        let mut sum_sq = 0.0f64;
        for o in 0..outer {
            let base = (o * axis_len + slice_i) * inner;
            for k in 0..inner {
                let elem_idx = view_elem_offset(x, base + k, op)?;
                let scaled = read_f64_at(x_bytes, x.dtype, elem_idx)?.abs() / max_abs;
                sum_sq += scaled * scaled;
            }
        }
        return Ok(max_abs * sum_sq.sqrt());
    }
    let mut sum_p = 0.0f64;
    for o in 0..outer {
        let base = (o * axis_len + slice_i) * inner;
        for k in 0..inner {
            let elem_idx = view_elem_offset(x, base + k, op)?;
            let scaled = read_f64_at(x_bytes, x.dtype, elem_idx)?.abs() / max_abs;
            sum_p += scaled.powf(p);
        }
    }
    Ok(max_abs * sum_p.powf(1.0 / p))
}

/// Applies PyTorch-exact `renorm(x, p, dim, maxnorm)` on CPU (`eps = 1e-7`).
pub fn run_renorm(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    p: f64,
    dim: usize,
    maxnorm: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "renorm";
    validate_renorm(&x, p, dim, maxnorm)?;
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;

    for i in 0..axis_len {
        let norm = compute_slice_pnorm(&x, x_bytes, outer, axis_len, inner, i, p, op)?;
        let scale = if norm > maxnorm {
            maxnorm / (norm + RENORM_EPS)
        } else {
            1.0
        };
        for o in 0..outer {
            let base = (o * axis_len + i) * inner;
            for k in 0..inner {
                let flat = base + k;
                let elem_idx = view_elem_offset(&x, flat, op)?;
                let v = read_f64_at(x_bytes, x.dtype, elem_idx)?;
                write_f64_at(out_slice, x.dtype, flat, v * scale)?;
            }
        }
    }
    Ok(out)
}

/// Computes the exact PyTorch-parity VJP for `renorm(x, p, dim, maxnorm)` on CPU.
pub fn run_renorm_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    p: f64,
    dim: usize,
    maxnorm: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "renorm_backward";
    validate_renorm(&x, p, dim, maxnorm)?;
    validate_view_strides(&grad_out, op)?;
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match x shape {}",
            grad_out.shape, x.shape
        )));
    }
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: grad_out dtype {} does not match x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }

    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;

    for i in 0..axis_len {
        let norm = compute_slice_pnorm(&x, x_bytes, outer, axis_len, inner, i, p, op)?;
        if norm.is_nan() || norm <= maxnorm {
            for o in 0..outer {
                let base = (o * axis_len + i) * inner;
                for k in 0..inner {
                    let flat = base + k;
                    let g_idx = view_elem_offset(&grad_out, flat, op)?;
                    let g_val = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                    write_f64_at(out_slice, x.dtype, flat, g_val)?;
                }
            }
            continue;
        }

        let mut dot_gx = 0.0f64;
        let mut inf_ties = 0usize;
        for o in 0..outer {
            let base = (o * axis_len + i) * inner;
            for k in 0..inner {
                let flat = base + k;
                let g_idx = view_elem_offset(&grad_out, flat, op)?;
                let x_idx = view_elem_offset(&x, flat, op)?;
                let g_val = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                let x_val = read_f64_at(x_bytes, x.dtype, x_idx)?;
                dot_gx += g_val * x_val;
                if p == f64::INFINITY && (x_val.abs() == norm || x_val.is_nan()) {
                    inf_ties += 1;
                }
            }
        }

        let invnorm = 1.0 / (norm + RENORM_EPS);
        let scale = maxnorm * invnorm;

        for o in 0..outer {
            let base = (o * axis_len + i) * inner;
            for k in 0..inner {
                let flat = base + k;
                let g_idx = view_elem_offset(&grad_out, flat, op)?;
                let x_idx = view_elem_offset(&x, flat, op)?;
                let g_val = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                let x_val = read_f64_at(x_bytes, x.dtype, x_idx)?;

                let nb = if p == 1.0 {
                    sign_f64(x_val) * dot_gx
                } else if p == 2.0 {
                    if norm == 0.0 {
                        0.0
                    } else {
                        dot_gx * (x_val / norm)
                    }
                } else if p == f64::INFINITY {
                    if (x_val.abs() == norm || x_val.is_nan()) && inf_ties > 0 {
                        sign_f64(x_val) * (dot_gx / (inf_ties as f64))
                    } else {
                        0.0
                    }
                } else if x_val == 0.0 || norm == 0.0 {
                    0.0
                } else {
                    sign_f64(x_val) * (x_val.abs() / norm).powf(p - 1.0) * dot_gx
                };

                let dx_val = scale * (g_val - invnorm * nb);
                write_f64_at(out_slice, x.dtype, flat, dx_val)?;
            }
        }
    }

    Ok(out)
}

// ============================================================================
// 4. `hardshrink` & `hardshrink_backward`
// ============================================================================

/// Validates arguments for `hardshrink` / `hardshrink_backward`.
pub fn validate_hardshrink(x: &TensorView<'_>, lambd: f64) -> FireResult<()> {
    let op = "hardshrink";
    ensure_float_dtype(x.dtype, op)?;
    validate_view_strides(x, op)?;
    if lambd.is_nan() || lambd < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: lambd must be >= 0.0 (and non-NaN), got {lambd}"
        )));
    }
    Ok(())
}

/// Applies `hardshrink(x, lambd)`: outputs `x` where `|x| > lambd` (or NaN), else `0.0`.
pub fn run_hardshrink(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    lambd: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "hardshrink";
    validate_hardshrink(&x, lambd)?;
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    for flat in 0..numel {
        let x_idx = view_elem_offset(&x, flat, op)?;
        let v = read_f64_at(x_bytes, x.dtype, x_idx)?;
        let res = if (-lambd..=lambd).contains(&v) {
            0.0
        } else {
            v
        };
        write_f64_at(out_slice, x.dtype, flat, res)?;
    }
    Ok(out)
}

/// Applies `hardshrink_backward(grad_out, x, lambd)`: outputs `grad_out` where `|x| > lambd`, else `0.0`.
pub fn run_hardshrink_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    x: TensorView<'_>,
    lambd: f64,
) -> FireResult<PooledCpuBuffer> {
    let op = "hardshrink_backward";
    validate_hardshrink(&x, lambd)?;
    validate_view_strides(&grad_out, op)?;
    if grad_out.shape != x.shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match x shape {}",
            grad_out.shape, x.shape
        )));
    }
    if grad_out.dtype != x.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: grad_out dtype {} does not match x dtype {}",
            grad_out.dtype, x.dtype
        )));
    }
    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let x_bytes = require_cpu_buf(&x)?.as_slice();
    let numel = x.shape.checked_numel()?;
    let out_bytes = checked_byte_len(numel, x.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if numel == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();
    for flat in 0..numel {
        let g_idx = view_elem_offset(&grad_out, flat, op)?;
        let x_idx = view_elem_offset(&x, flat, op)?;
        let g = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
        let v = read_f64_at(x_bytes, x.dtype, x_idx)?;
        let res = if (-lambd..=lambd).contains(&v) {
            0.0
        } else {
            g
        };
        write_f64_at(out_slice, x.dtype, flat, res)?;
    }
    Ok(out)
}

// ============================================================================
// 5. `unfold1d_view_backward`
// ============================================================================

/// Validates `unfold1d_view_backward` inputs and returns `(outer, in_dim_len, inner, num_windows)`.
pub fn validate_unfold1d_view_backward(
    grad_out: &TensorView<'_>,
    in_shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<(usize, usize, usize, usize)> {
    let op = "unfold1d_view_backward";
    if !(grad_out.dtype.is_floating_point() || grad_out.dtype.is_complex()) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires floating-point or complex dtype, got {}",
            grad_out.dtype
        )));
    }
    validate_view_strides(grad_out, op)?;

    let in_dims = in_shape.dims();
    let in_rank = in_dims.len();
    if in_rank == 0 || dim >= in_rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for input shape {in_shape}"
        )));
    }
    if step == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: step must be > 0, got 0"
        )));
    }
    let in_dim_len = in_dims[dim];
    if size > in_dim_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: window size {size} exceeds dimension {dim} length {in_dim_len}"
        )));
    }
    let num_windows = (in_dim_len - size) / step + 1;

    let mut expected_grad_dims = Vec::with_capacity(in_rank + 1);
    for (d, &len) in in_dims.iter().enumerate() {
        expected_grad_dims.push(if d == dim { num_windows } else { len });
    }
    expected_grad_dims.push(size);
    if grad_out.shape.dims() != expected_grad_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out shape {} does not match expected unfolded shape {:?}",
            grad_out.shape,
            expected_grad_dims.as_slice()
        )));
    }
    let (outer, axis_len, inner) = axis_layout(in_shape, dim)?;
    Ok((outer, axis_len, inner, num_windows))
}

/// Scatter-adds `grad_out[..., w, ..., k]` into `dx[..., w * step + k, ...]` on CPU
/// for `F32`, `F64`, `F16`, `BF16`, `Complex64`, and `Complex128` (plus FP8).
pub fn run_unfold1d_view_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<PooledCpuBuffer> {
    let op = "unfold1d_view_backward";
    let (outer, in_dim_len, inner, num_windows) =
        validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
    let g_bytes = require_cpu_buf(&grad_out)?.as_slice();
    let in_numel = in_shape.checked_numel()?;
    let out_bytes = checked_byte_len(in_numel, grad_out.dtype, op)?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if in_numel == 0 || size == 0 || num_windows == 0 {
        return Ok(out);
    }
    let out_slice = out.as_mut_slice();

    if grad_out.dtype.is_complex() {
        let mut acc = vec![(0.0f64, 0.0f64); in_numel];
        for o in 0..outer {
            for w in 0..num_windows {
                let g_ow = (o * num_windows + w) * inner;
                let w_step = w * step;
                for i in 0..inner {
                    let g_base = (g_ow + i) * size;
                    for k in 0..size {
                        let g_idx = view_elem_offset(&grad_out, g_base + k, op)?;
                        let (re, im) = read_complex_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                        let dst_flat = (o * in_dim_len + (w_step + k)) * inner + i;
                        acc[dst_flat].0 += re;
                        acc[dst_flat].1 += im;
                    }
                }
            }
        }
        for (idx, &(re, im)) in acc.iter().enumerate() {
            write_complex_f64_at(out_slice, grad_out.dtype, idx, re, im)?;
        }
    } else {
        let mut acc = vec![0.0f64; in_numel];
        for o in 0..outer {
            for w in 0..num_windows {
                let g_ow = (o * num_windows + w) * inner;
                let w_step = w * step;
                for i in 0..inner {
                    let g_base = (g_ow + i) * size;
                    for k in 0..size {
                        let g_idx = view_elem_offset(&grad_out, g_base + k, op)?;
                        let v = read_f64_at(g_bytes, grad_out.dtype, g_idx)?;
                        let dst_flat = (o * in_dim_len + (w_step + k)) * inner + i;
                        acc[dst_flat] += v;
                    }
                }
            }
        }
        for (idx, &val) in acc.iter().enumerate() {
            write_f64_at(out_slice, grad_out.dtype, idx, val)?;
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::bytes_to_f64_vec;
    use crate::StorageBuffer;
    use fire_types::Strides;

    fn make_f64_buf(pool: &Arc<CpuSlabPool>, vals: &[f64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::Cpu(pool.alloc_from_bytes(&bytes).expect("alloc f64"))
    }

    fn make_i32_buf(pool: &Arc<CpuSlabPool>, vals: &[i32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::Cpu(pool.alloc_from_bytes(&bytes).expect("alloc i32"))
    }

    fn view<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn grouped_mm_all_four_modes_and_gradcheck() {
        let pool = CpuSlabPool::new();

        // 1. Ragged2d3d with an empty middle group: A [5, 2], B [3, 2, 2], offs [2, 2, 4]
        let a_vals = vec![1.0, -0.5, 0.25, 2.0, 9.0, 9.0, -1.0, 0.5, 7.0, 7.0];
        let b_vals = vec![
            0.5, -1.0, 1.5, 0.25, // group 0
            3.0, 4.0, 5.0, 6.0, // group 1 (empty)
            -0.75, 2.0, 0.5, -0.5, // group 2
        ];
        let bias_vals = vec![0.1, -0.2, 0.3, 0.4, -0.5, 0.6];
        let offs_vals = vec![2i32, 2, 4];

        let sa = Shape::new(&[5, 2]);
        let sb = Shape::new(&[3, 2, 2]);
        let sbias = Shape::new(&[3, 2]);
        let soffs = Shape::new(&[3]);
        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);
        let stbias = Strides::contiguous(&sbias);
        let stoffs = Strides::contiguous(&soffs);

        let ba = make_f64_buf(&pool, &a_vals);
        let bb = make_f64_buf(&pool, &b_vals);
        let bbias = make_f64_buf(&pool, &bias_vals);
        let boffs = make_i32_buf(&pool, &offs_vals);

        let (out_shape, out_buf) = run_grouped_mm(
            &pool,
            view(&ba, &sa, &sta, DType::F64),
            view(&bb, &sb, &stb, DType::F64),
            Some(view(&boffs, &soffs, &stoffs, DType::I32)),
            Some(view(&bbias, &sbias, &stbias, DType::F64)),
            None,
        )
        .expect("grouped_mm 2d3d");
        assert_eq!(out_shape.dims(), &[5, 2]);
        let out = bytes_to_f64_vec(out_buf.as_slice()).expect("f64");
        // Trailing row 4 (beyond offs[2]=4) must stay zero.
        assert_eq!(out[8], 0.0);
        assert_eq!(out[9], 0.0);

        // Numerical finite-difference gradcheck for da, db, dbias.
        let g_vals = vec![0.3, -0.7, 1.1, 0.2, -0.4, 0.8, 0.5, -0.9, 1.2, -1.3];
        let sg = Shape::new(&[5, 2]);
        let stg = Strides::contiguous(&sg);
        let bg = make_f64_buf(&pool, &g_vals);
        let (da_opt, db_opt, dbias_opt) = run_grouped_mm_backward(
            &pool,
            view(&bg, &sg, &stg, DType::F64),
            view(&ba, &sa, &sta, DType::F64),
            view(&bb, &sb, &stb, DType::F64),
            Some(view(&boffs, &soffs, &stoffs, DType::I32)),
            true,
            true,
            true,
        )
        .expect("grouped_mm_bwd 2d3d");
        let da = bytes_to_f64_vec(da_opt.expect("da").as_slice()).expect("da f64");
        let db = bytes_to_f64_vec(db_opt.expect("db").as_slice()).expect("db f64");
        let dbias = bytes_to_f64_vec(dbias_opt.expect("dbias").as_slice()).expect("dbias f64");

        let eps = 1e-6;
        let eval_loss = |av: &[f64], bv: &[f64], biv: &[f64]| -> f64 {
            let ta = make_f64_buf(&pool, av);
            let tb = make_f64_buf(&pool, bv);
            let tbi = make_f64_buf(&pool, biv);
            let (_, ob) = run_grouped_mm(
                &pool,
                view(&ta, &sa, &sta, DType::F64),
                view(&tb, &sb, &stb, DType::F64),
                Some(view(&boffs, &soffs, &stoffs, DType::I32)),
                Some(view(&tbi, &sbias, &stbias, DType::F64)),
                None,
            )
            .expect("loss eval");
            bytes_to_f64_vec(ob.as_slice())
                .expect("f64")
                .iter()
                .zip(g_vals.iter())
                .map(|(y, g)| y * g)
                .sum()
        };

        for idx in 0..a_vals.len() {
            let mut ap = a_vals.clone();
            let mut am = a_vals.clone();
            ap[idx] += eps;
            am[idx] -= eps;
            let num = (eval_loss(&ap, &b_vals, &bias_vals) - eval_loss(&am, &b_vals, &bias_vals))
                / (2.0 * eps);
            assert!((da[idx] - num).abs() < 1e-7, "da[{idx}] mismatch");
        }
        for idx in 0..b_vals.len() {
            let mut bp = b_vals.clone();
            let mut bm = b_vals.clone();
            bp[idx] += eps;
            bm[idx] -= eps;
            let num = (eval_loss(&a_vals, &bp, &bias_vals) - eval_loss(&a_vals, &bm, &bias_vals))
                / (2.0 * eps);
            assert!((db[idx] - num).abs() < 1e-7, "db[{idx}] mismatch");
        }
        for idx in 0..bias_vals.len() {
            let mut bip = bias_vals.clone();
            let mut bim = bias_vals.clone();
            bip[idx] += eps;
            bim[idx] -= eps;
            let num = (eval_loss(&a_vals, &b_vals, &bip) - eval_loss(&a_vals, &b_vals, &bim))
                / (2.0 * eps);
            assert!((dbias[idx] - num).abs() < 1e-7, "dbias[{idx}] mismatch");
        }
    }

    #[test]
    fn renorm_and_backward_gradcheck_p1_p2_p3() {
        let pool = CpuSlabPool::new();
        let x_vals = vec![3.0, -4.0, 0.2, 0.3, -2.5, 1.5];
        let g_vals = vec![0.4, -0.7, 0.9, -0.1, 0.6, 0.2];
        let shape = Shape::new(&[3, 2]);
        let strides = Strides::contiguous(&shape);
        let bx = make_f64_buf(&pool, &x_vals);
        let bg = make_f64_buf(&pool, &g_vals);

        for &p in &[1.0f64, 2.0, 3.0] {
            let maxnorm = 1.5;
            let dx_buf = run_renorm_backward(
                &pool,
                view(&bg, &shape, &strides, DType::F64),
                view(&bx, &shape, &strides, DType::F64),
                p,
                0,
                maxnorm,
            )
            .expect("renorm_bwd");
            let dx = bytes_to_f64_vec(dx_buf.as_slice()).expect("dx");

            let eps = 1e-6;
            for idx in 0..x_vals.len() {
                let mut xp = x_vals.clone();
                let mut xm = x_vals.clone();
                xp[idx] += eps;
                xm[idx] -= eps;
                let bp = make_f64_buf(&pool, &xp);
                let bm = make_f64_buf(&pool, &xm);
                let yp = bytes_to_f64_vec(
                    run_renorm(
                        &pool,
                        view(&bp, &shape, &strides, DType::F64),
                        p,
                        0,
                        maxnorm,
                    )
                    .expect("yp")
                    .as_slice(),
                )
                .expect("yp f64");
                let ym = bytes_to_f64_vec(
                    run_renorm(
                        &pool,
                        view(&bm, &shape, &strides, DType::F64),
                        p,
                        0,
                        maxnorm,
                    )
                    .expect("ym")
                    .as_slice(),
                )
                .expect("ym f64");
                let lp: f64 = yp.iter().zip(g_vals.iter()).map(|(y, g)| y * g).sum();
                let lm: f64 = ym.iter().zip(g_vals.iter()).map(|(y, g)| y * g).sum();
                let num = (lp - lm) / (2.0 * eps);
                assert!(
                    (dx[idx] - num).abs() < 1e-6,
                    "renorm_backward mismatch at p={p}, idx={idx}: analytical={} vs num={num}",
                    dx[idx]
                );
            }
        }
    }

    #[test]
    fn kron_hardshrink_and_unfold1d_backward_smoke() {
        let pool = CpuSlabPool::new();
        // kron 2x2 x 2x2
        let a_vals = vec![1.0, 2.0, 3.0, 4.0];
        let b_vals = vec![0.0, 5.0, 6.0, 7.0];
        let s2 = Shape::new(&[2, 2]);
        let st2 = Strides::contiguous(&s2);
        let ba = make_f64_buf(&pool, &a_vals);
        let bb = make_f64_buf(&pool, &b_vals);
        let (ks, kb) = run_kron(
            &pool,
            view(&ba, &s2, &st2, DType::F64),
            view(&bb, &s2, &st2, DType::F64),
            DType::F64,
        )
        .expect("kron");
        assert_eq!(ks.dims(), &[4, 4]);
        let kv = bytes_to_f64_vec(kb.as_slice()).expect("kron f64");
        assert_eq!(
            kv,
            vec![
                0.0, 5.0, 0.0, 10.0, 6.0, 7.0, 12.0, 14.0, 0.0, 15.0, 0.0, 20.0, 18.0, 21.0, 24.0,
                28.0
            ]
        );

        // hardshrink + backward
        let hx_vals = vec![-1.0, -0.5, 0.0, 0.5, 1.5];
        let hg_vals = vec![2.0, 3.0, 4.0, 5.0, 6.0];
        let s5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&s5);
        let bhx = make_f64_buf(&pool, &hx_vals);
        let bhg = make_f64_buf(&pool, &hg_vals);
        let hy = bytes_to_f64_vec(
            run_hardshrink(&pool, view(&bhx, &s5, &st5, DType::F64), 0.5)
                .expect("hardshrink")
                .as_slice(),
        )
        .expect("hy");
        assert_eq!(hy, vec![-1.0, 0.0, 0.0, 0.0, 1.5]);
        let hdx = bytes_to_f64_vec(
            run_hardshrink_backward(
                &pool,
                view(&bhg, &s5, &st5, DType::F64),
                view(&bhx, &s5, &st5, DType::F64),
                0.5,
            )
            .expect("hardshrink_bwd")
            .as_slice(),
        )
        .expect("hdx");
        assert_eq!(hdx, vec![2.0, 0.0, 0.0, 0.0, 6.0]);

        // unfold1d_view_backward: in_shape [5], dim=0, size=3, step=1 -> grad_out [3, 3]
        let ug_vals = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
        let sug = Shape::new(&[3, 3]);
        let stug = Strides::contiguous(&sug);
        let bug = make_f64_buf(&pool, &ug_vals);
        let udx = bytes_to_f64_vec(
            run_unfold1d_view_backward(&pool, view(&bug, &sug, &stug, DType::F64), &s5, 0, 3, 1)
                .expect("unfold_bwd")
                .as_slice(),
        )
        .expect("udx");
        // dx[0]=1, dx[1]=2+4=6, dx[2]=3+5+7=15, dx[3]=6+8=14, dx[4]=9
        assert_eq!(udx, vec![1.0, 6.0, 15.0, 14.0, 9.0]);
    }
}
