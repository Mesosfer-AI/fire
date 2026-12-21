//! CPU kernels for constant, reflect, replicate, and circular trailing-dimension padding.

use std::sync::Arc;

use fire_alloc::{CpuSlabPool, PooledCpuBuffer};
use fire_types::{FireError, FireResult, Shape};

use crate::cpu::{ensure_float_dtype, require_cpu_buf, try_as_f32_slice};
use crate::dispatch_med::PadMode;
use crate::TensorView;

use super::{checked_byte_len, f64_vec_to_cpu_buf, read_view_f64};

// Extended Padding Modes (Constant / Reflect / Replicate / Circular)

/// Validates padding arguments and computes the output [`Shape`] for `mode`.
pub(crate) fn validate_pad_mode(
    in_shape: &Shape,
    pad: &[isize],
    mode: PadMode,
) -> FireResult<Shape> {
    if !pad.len().is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "pad_with_mode: pad length ({}) must be even",
            pad.len()
        )));
    }
    let ndim_pad = pad.len() / 2;
    let rank = in_shape.rank();
    if mode != PadMode::Constant && !matches!(ndim_pad, 1..=3) {
        return Err(FireError::InvalidArgument(format!(
            "pad_with_mode({mode:?}): pad length must be 2 (1D), 4 (2D), or 6 (3D), got {}",
            pad.len()
        )));
    }
    if ndim_pad > rank {
        return Err(FireError::InvalidArgument(format!(
            "pad_with_mode({mode:?}): pad length ({}) exceeds 2 * input rank ({rank})",
            pad.len()
        )));
    }

    let in_dims = in_shape.dims();
    let mut out_dims = in_dims.to_vec();
    for i in 0..ndim_pad {
        let d = rank - 1 - i;
        let dim_size = in_dims[d];
        let dim_i = dim_size as i128;
        let left = pad[2 * i] as i128;
        let right = pad[2 * i + 1] as i128;

        match mode {
            PadMode::Constant => {
                let crop_l = (-left).max(0);
                let crop_r = (-right).max(0);
                if dim_i - crop_l - crop_r < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Constant): negative padding ({left}, {right}) exceeds dim {d} size {dim_size}"
                    )));
                }
            }
            PadMode::Reflect => {
                if dim_size == 0 || left >= dim_i || right >= dim_i {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Reflect): requires left ({left}) < dim_size ({dim_size}) and right ({right}) < dim_size ({dim_size}) at dim {d}"
                    )));
                }
            }
            PadMode::Replicate => {
                if dim_size == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Replicate): requires dim_size >= 1 at dim {d}, got 0"
                    )));
                }
            }
            PadMode::Circular => {
                if dim_size == 0 || left > dim_i || right > dim_i {
                    return Err(FireError::InvalidArgument(format!(
                        "pad_with_mode(Circular): requires dim_size >= 1 and left ({left}) <= {dim_size}, right ({right}) <= {dim_size} at dim {d}"
                    )));
                }
            }
        }

        let new_dim = dim_i + left + right;
        let min_out = match mode {
            PadMode::Reflect | PadMode::Replicate => 1i128,
            PadMode::Constant | PadMode::Circular => 0i128,
        };
        if new_dim < min_out || new_dim > usize::MAX as i128 {
            return Err(FireError::InvalidArgument(format!(
                "pad_with_mode({mode:?}): output size {new_dim} at dim {d} is invalid (must be >= {min_out})"
            )));
        }
        out_dims[d] = new_dim as usize;
    }

    Shape::try_new(&out_dims)
}

/// Maps a 1D output coordinate `out_coord` back to its source input coordinate for `mode`.
#[inline]
pub(crate) fn map_pad_coord(
    out_coord: usize,
    in_dim: usize,
    pad_left: isize,
    mode: PadMode,
) -> Option<usize> {
    let rel = (out_coord as i128) - (pad_left as i128);
    let dim = in_dim as i128;
    match mode {
        PadMode::Constant => {
            if rel < 0 || rel >= dim {
                None
            } else {
                Some(rel as usize)
            }
        }
        PadMode::Reflect => {
            let mapped = if rel < 0 {
                -rel
            } else if rel >= dim {
                2 * (dim - 1) - rel
            } else {
                rel
            };
            Some(mapped as usize)
        }
        PadMode::Replicate => Some(rel.clamp(0, dim - 1) as usize),
        PadMode::Circular => Some(rel.rem_euclid(dim) as usize),
    }
}

/// Packed 3D padding geometry `(outer, in3, out3, pad_left3)`.
pub(crate) type PackedPad3d = (usize, [usize; 3], [usize; 3], [isize; 3]);

/// Packs arbitrary-rank 1D/2D/3D trailing padding parameters into canonical `(outer, in3, out3, pad_left3)`.
pub(crate) fn pack_pad_3d(
    in_shape: &Shape,
    out_shape: &Shape,
    pad: &[isize],
) -> FireResult<PackedPad3d> {
    let ndim_pad = pad.len() / 2;
    let rank = in_shape.rank();
    let leading = rank - ndim_pad;
    let in_dims = in_shape.dims();
    let out_dims = out_shape.dims();

    let mut outer = 1usize;
    for &d in &in_dims[..leading] {
        outer = outer.checked_mul(d).ok_or_else(|| {
            FireError::InvalidArgument("pad_with_mode: outer size overflow".into())
        })?;
    }

    let mut in3 = [1usize; 3];
    let mut out3 = [1usize; 3];
    let mut pl3 = [0isize; 3];
    for i in 0..ndim_pad {
        let slot = 2 - i;
        let dim_idx = rank - 1 - i;
        in3[slot] = in_dims[dim_idx];
        out3[slot] = out_dims[dim_idx];
        pl3[slot] = pad[2 * i];
    }
    Ok((outer, in3, out3, pl3))
}

/// Executes non-constant (or constant) 1D/2D/3D trailing-dimension padding on CPU.
pub(crate) fn run_pad_mode(
    pool: &Arc<CpuSlabPool>,
    x: TensorView<'_>,
    pad: &[isize],
    mode: PadMode,
    value: f64,
) -> FireResult<(Shape, PooledCpuBuffer)> {
    ensure_float_dtype(x.dtype, "pad_with_mode")?;
    if mode == PadMode::Constant {
        return crate::cpu::conv_pool::run_pad(pool, x, pad, value);
    }

    let out_shape = validate_pad_mode(x.shape, pad, mode)?;
    let out_numel = out_shape.numel();
    let out_bytes = checked_byte_len(out_numel, x.dtype, "pad_with_mode")?;
    let mut out = pool.alloc_zeroed(out_bytes)?;
    if out_numel == 0 {
        return Ok((out_shape, out));
    }

    let src_buf = require_cpu_buf(&x)?;
    let (outer, [id0, id1, id2], [od0, od1, od2], [pl0, pl1, pl2]) =
        pack_pad_3d(x.shape, &out_shape, pad)?;
    let elem_size = x.dtype.byte_size();
    let dense_x = if x.is_contiguous() {
        None
    } else {
        Some(crate::cpu::materialize_contiguous(pool, x)?)
    };
    let (src_bytes, src_base_elem) = match &dense_x {
        Some(buf) => (buf.as_slice(), 0usize),
        None => (src_buf.as_slice(), x.offset),
    };
    let dst_bytes = out.as_mut_slice();

    let in_plane0 = id1
        .checked_mul(id2)
        .ok_or_else(|| FireError::InvalidArgument("pad_with_mode: input stride overflow".into()))?;
    let in_outer_stride = id0.checked_mul(in_plane0).ok_or_else(|| {
        FireError::InvalidArgument("pad_with_mode: input outer stride overflow".into())
    })?;

    let mut dst_idx = 0usize;
    for o in 0..outer {
        let in_o_base = src_base_elem
            .checked_add(o.checked_mul(in_outer_stride).ok_or_else(|| {
                FireError::OutOfBounds("pad_with_mode: input offset overflow".into())
            })?)
            .ok_or_else(|| FireError::OutOfBounds("pad_with_mode: input offset overflow".into()))?;
        for oz in 0..od0 {
            let iz = map_pad_coord(oz, id0, pl0, mode).ok_or_else(|| {
                FireError::InvalidArgument("pad_with_mode: unmapped coordinate".into())
            })?;
            let in_z_base = in_o_base + iz * in_plane0;
            for oy in 0..od1 {
                let iy = map_pad_coord(oy, id1, pl1, mode).ok_or_else(|| {
                    FireError::InvalidArgument("pad_with_mode: unmapped coordinate".into())
                })?;
                let in_y_base = in_z_base + iy * id2;
                for ox in 0..od2 {
                    let ix = map_pad_coord(ox, id2, pl2, mode).ok_or_else(|| {
                        FireError::InvalidArgument("pad_with_mode: unmapped coordinate".into())
                    })?;
                    let src_elem = in_y_base + ix;
                    let s_start = src_elem.checked_mul(elem_size).ok_or_else(|| {
                        FireError::OutOfBounds("pad_with_mode: src byte offset overflow".into())
                    })?;
                    let s_end = s_start.checked_add(elem_size).ok_or_else(|| {
                        FireError::OutOfBounds("pad_with_mode: src byte end overflow".into())
                    })?;
                    let src_slice = src_bytes.get(s_start..s_end).ok_or_else(|| {
                        FireError::OutOfBounds(format!(
                            "pad_with_mode: src bytes {s_start}..{s_end} exceed storage length {}",
                            src_bytes.len()
                        ))
                    })?;
                    let d_start = dst_idx * elem_size;
                    dst_bytes[d_start..d_start + elem_size].copy_from_slice(src_slice);
                    dst_idx += 1;
                }
            }
        }
    }

    Ok((out_shape, out))
}

/// Executes backward pass of `pad_with_mode` on CPU, accumulating mirrored/replicated/wrapped gradients.
pub(crate) fn run_pad_mode_backward(
    pool: &Arc<CpuSlabPool>,
    grad_out: TensorView<'_>,
    in_shape: &Shape,
    pad: &[isize],
    mode: PadMode,
) -> FireResult<PooledCpuBuffer> {
    ensure_float_dtype(grad_out.dtype, "pad_with_mode_backward")?;
    let expected_out = validate_pad_mode(in_shape, pad, mode)?;
    if grad_out.shape != &expected_out {
        return Err(FireError::ShapeMismatch(format!(
            "pad_with_mode_backward: grad_out shape {} does not match expected {expected_out}",
            grad_out.shape
        )));
    }
    if mode == PadMode::Constant {
        let neg_pad: Vec<isize> = pad
            .iter()
            .map(|&p| {
                p.checked_neg().ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "pad_with_mode_backward: pad negation overflow for {p}"
                    ))
                })
            })
            .collect::<FireResult<_>>()?;
        let (_, buf) = crate::cpu::conv_pool::run_pad(pool, grad_out, &neg_pad, 0.0)?;
        return Ok(buf);
    }

    let in_numel = in_shape.numel();
    let in_bytes = checked_byte_len(in_numel, grad_out.dtype, "pad_with_mode_backward")?;
    if in_numel == 0 || grad_out.numel() == 0 {
        return pool.alloc_zeroed(in_bytes);
    }

    let go_buf = require_cpu_buf(&grad_out)?;
    let go_f32 = try_as_f32_slice(go_buf, grad_out.dtype);
    let go_bytes = go_buf.as_slice();
    let (outer, [id0, id1, id2], [od0, od1, od2], [pl0, pl1, pl2]) =
        pack_pad_3d(in_shape, &expected_out, pad)?;

    let mut acc = vec![0.0f64; in_numel];
    let in_plane0 = id1.checked_mul(id2).ok_or_else(|| {
        FireError::InvalidArgument("pad_with_mode_backward: input stride overflow".into())
    })?;
    let in_outer_stride = id0.checked_mul(in_plane0).ok_or_else(|| {
        FireError::InvalidArgument("pad_with_mode_backward: input outer stride overflow".into())
    })?;

    let mut go_flat = 0usize;
    for o in 0..outer {
        let in_o_base = o * in_outer_stride;
        for oz in 0..od0 {
            let iz = map_pad_coord(oz, id0, pl0, mode).ok_or_else(|| {
                FireError::InvalidArgument("pad_with_mode_backward: unmapped coordinate".into())
            })?;
            let in_z_base = in_o_base + iz * in_plane0;
            for oy in 0..od1 {
                let iy = map_pad_coord(oy, id1, pl1, mode).ok_or_else(|| {
                    FireError::InvalidArgument("pad_with_mode_backward: unmapped coordinate".into())
                })?;
                let in_y_base = in_z_base + iy * id2;
                for ox in 0..od2 {
                    let ix = map_pad_coord(ox, id2, pl2, mode).ok_or_else(|| {
                        FireError::InvalidArgument(
                            "pad_with_mode_backward: unmapped coordinate".into(),
                        )
                    })?;
                    let gv = read_view_f64(&grad_out, go_bytes, go_f32, go_flat)?;
                    acc[in_y_base + ix] += gv;
                    go_flat += 1;
                }
            }
        }
    }

    f64_vec_to_cpu_buf(pool, grad_out.dtype, &acc, "pad_with_mode_backward")
}
