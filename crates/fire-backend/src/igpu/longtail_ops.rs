#![forbid(unsafe_code)]
//! Wave 13 OpenCL 3.0 iGPU host wrappers (`cpu_fallback_ops == 0` for all native iGPU dtypes)
//! for grouped GEMM / MoE (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`),
//! N-D Kronecker product (`kron`), `renorm` + `renorm_backward`, `hardshrink` +
//! `hardshrink_backward`, and race-free gather-based `unfold1d_view_backward`.
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::longtail_ops::{
    grouped_mm_dbias_shape, validate_grouped_mm, validate_hardshrink, validate_kron,
    validate_renorm, validate_scaled_grouped_mm, validate_unfold1d_view_backward, GroupedMmMode,
};
use crate::dispatch_surface::{axis_layout, checked_out_bytes};
use crate::igpu::ffi::ClMem;
use crate::igpu::longtail_kernels::{
    longtail_dtype_code, longtail_float_or_fp8_code, longtail_unfold_dtype_code, GROUPED_MM_SRC,
    HARDSHRINK_SRC, KRON_FP64_SRC, KRON_SRC, RENORM_SRC, UNFOLD1D_BWD_FP64_SRC, UNFOLD1D_BWD_SRC,
    VALIDATE_OFFS_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds, IgpuContext};
use crate::TensorView;

#[inline]
fn validate_igpu_view<'a>(view: &TensorView<'a>) -> FireResult<&'a IgpuBuffer> {
    let buf = require_igpu_buf(view)?;
    validate_view_bounds(
        view.offset,
        view.shape,
        view.strides,
        view.dtype.byte_size(),
        buf.len(),
    )?;
    Ok(buf)
}

#[inline]
fn mem_or_dummy(buf: &IgpuBuffer, dummy: ClMem) -> ClMem {
    buf.raw_mem().unwrap_or(dummy)
}

#[inline]
fn view_strides_3(view: &TensorView<'_>, label: &str) -> FireResult<(u32, u32, u32, u32)> {
    let off = to_u32(view.offset, label)?;
    let s = view.strides.as_slice();
    let s0 = if !s.is_empty() {
        to_u32(s[0], label)?
    } else {
        0
    };
    let s1 = if s.len() >= 2 {
        to_u32(s[1], label)?
    } else {
        0
    };
    let s2 = if s.len() >= 3 {
        to_u32(s[2], label)?
    } else {
        0
    };
    Ok((off, s0, s1, s2))
}

#[inline]
fn mode_dims(mode: GroupedMmMode) -> (u32, usize, usize, usize, usize, Option<usize>) {
    match mode {
        GroupedMmMode::Batched3d3d { g, m, k, n } => (0, g, m, k, n, None),
        GroupedMmMode::Ragged2d3d { total_m, g, k, n } => (1, g, total_m, k, n, Some(total_m)),
        GroupedMmMode::Ragged3d2d { g, m, k, total_n } => (2, g, m, k, total_n, Some(total_n)),
        GroupedMmMode::Ragged2d2d { m, total_k, g, n } => (3, g, m, total_k, n, Some(total_k)),
    }
}

/// Resolves broadcast `(has_bias, off, g_stride, c_stride, dtype_code)` matching
/// `cpu::longtail_ops::resolve_bias_layout`.
fn resolve_igpu_bias_strides(
    bias: Option<TensorView<'_>>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<(u32, u32, u32, u32, i32)> {
    let Some(bv) = bias else {
        return Ok((0, 0, 0, 0, 0));
    };
    let code = longtail_float_or_fp8_code(bv.dtype)?;
    let off = to_u32(bv.offset, "grouped_mm bias offset")?;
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
            Ok((
                1,
                off,
                to_u32(es[0], "grouped_mm bias g_stride")?,
                to_u32(es[1], "grouped_mm bias c_stride")?,
                code,
            ))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            let dims = bv.shape.dims();
            let s = bv.strides.as_slice();
            if dims.len() == 2 && dims[0] == g && dims[1] == 1 {
                return Ok((1, off, to_u32(s[0], "grouped_mm bias g_stride")?, 0, code));
            }
            if dims.len() == 2 && dims[0] == 1 && (dims[1] == total_n || dims[1] == 1) {
                let cs = if dims[1] == 1 {
                    0
                } else {
                    to_u32(s[1], "grouped_mm bias c_stride")?
                };
                return Ok((1, off, 0, cs, code));
            }
            let target = Shape::try_new(&[total_n])?;
            let expanded = bv.strides.expand(bv.shape, &target).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: bias shape {} is not broadcastable to [{total_n}] or [{g}, 1]",
                    bv.shape
                ))
            })?;
            Ok((
                1,
                off,
                0,
                to_u32(expanded.as_slice()[0], "grouped_mm bias c_stride")?,
                code,
            ))
        }
    }
}

/// Resolves `(off, g_stride, a_stride, dtype_code)` matching `cpu::longtail_ops::resolve_scale_a_layout`.
fn resolve_igpu_scale_a_strides(
    scale: &TensorView<'_>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<(u32, u32, u32, i32)> {
    let code = longtail_float_or_fp8_code(scale.dtype)?;
    let off = to_u32(scale.offset, "scaled_grouped_mm scale_a offset")?;
    let dims = scale.shape.dims();
    let s = scale.strides.as_slice();

    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok((off, 0, 0, code));
    }

    match mode {
        GroupedMmMode::Batched3d3d { g, m, .. } | GroupedMmMode::Ragged3d2d { g, m, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok((off, to_u32(s[0], "scale_a g_stride")?, 0, code));
                }
                if dims[0] == m {
                    return Ok((off, 0, to_u32(s[0], "scale_a a_stride")?, code));
                }
            } else if (dims.len() == 2 || (dims.len() == 3 && dims[2] == 1))
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                let gs = if dims[0] == 1 {
                    0
                } else {
                    to_u32(s[0], "scale_a g_stride")?
                };
                let as_ = if dims[1] == 1 {
                    0
                } else {
                    to_u32(s[1], "scale_a a_stride")?
                };
                return Ok((off, gs, as_, code));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with groups={g}, rows={m}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            if dims.len() == 1 || (dims.len() == 2 && dims[1] == 1) {
                if dims[0] == total_m {
                    return Ok((off, 0, to_u32(s[0], "scale_a a_stride")?, code));
                }
                if dims[0] == g {
                    return Ok((off, to_u32(s[0], "scale_a g_stride")?, 0, code));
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
                    return Ok((off, 0, to_u32(s[0], "scale_a a_stride")?, code));
                }
                if dims[0] == g {
                    return Ok((off, to_u32(s[0], "scale_a g_stride")?, 0, code));
                }
            } else if dims.len() == 2 {
                if dims[0] == m && dims[1] == 1 {
                    return Ok((off, 0, to_u32(s[0], "scale_a a_stride")?, code));
                }
                if (dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1) {
                    let gs = if dims[0] == 1 {
                        0
                    } else {
                        to_u32(s[0], "scale_a g_stride")?
                    };
                    let as_ = if dims[1] == 1 {
                        0
                    } else {
                        to_u32(s[1], "scale_a a_stride")?
                    };
                    return Ok((off, gs, as_, code));
                }
            } else if dims.len() == 3
                && dims[2] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                let gs = if dims[0] == 1 {
                    0
                } else {
                    to_u32(s[0], "scale_a g_stride")?
                };
                let as_ = if dims[1] == 1 {
                    0
                } else {
                    to_u32(s[1], "scale_a a_stride")?
                };
                return Ok((off, gs, as_, code));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with rows={m}, groups={g}",
                scale.shape
            )))
        }
    }
}

/// Resolves `(off, g_stride, a_stride, dtype_code)` matching `cpu::longtail_ops::resolve_scale_b_layout`.
fn resolve_igpu_scale_b_strides(
    scale: &TensorView<'_>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<(u32, u32, u32, i32)> {
    let code = longtail_float_or_fp8_code(scale.dtype)?;
    let off = to_u32(scale.offset, "scaled_grouped_mm scale_b offset")?;
    let dims = scale.shape.dims();
    let s = scale.strides.as_slice();

    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok((off, 0, 0, code));
    }

    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. } | GroupedMmMode::Ragged2d3d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok((off, to_u32(s[0], "scale_b g_stride")?, 0, code));
                }
                if dims[0] == n {
                    return Ok((off, 0, to_u32(s[0], "scale_b a_stride")?, code));
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                let gs = if dims[0] == 1 {
                    0
                } else {
                    to_u32(s[0], "scale_b g_stride")?
                };
                let as_ = if dims[1] == 1 {
                    0
                } else {
                    to_u32(s[1], "scale_b a_stride")?
                };
                return Ok((off, gs, as_, code));
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                let gs = if dims[0] == 1 {
                    0
                } else {
                    to_u32(s[0], "scale_b g_stride")?
                };
                let as_ = if dims[2] == 1 {
                    0
                } else {
                    to_u32(s[2], "scale_b a_stride")?
                };
                return Ok((off, gs, as_, code));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d2d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == n {
                    return Ok((off, 0, to_u32(s[0], "scale_b a_stride")?, code));
                }
                if dims[0] == g {
                    return Ok((off, to_u32(s[0], "scale_b g_stride")?, 0, code));
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                let gs = if dims[0] == 1 {
                    0
                } else {
                    to_u32(s[0], "scale_b g_stride")?
                };
                let as_ = if dims[1] == 1 {
                    0
                } else {
                    to_u32(s[1], "scale_b a_stride")?
                };
                return Ok((off, gs, as_, code));
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                let gs = if dims[0] == 1 {
                    0
                } else {
                    to_u32(s[0], "scale_b g_stride")?
                };
                let as_ = if dims[2] == 1 {
                    0
                } else {
                    to_u32(s[2], "scale_b a_stride")?
                };
                return Ok((off, gs, as_, code));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            if dims.len() == 1 {
                if dims[0] == total_n {
                    return Ok((off, 0, to_u32(s[0], "scale_b a_stride")?, code));
                }
                if dims[0] == g {
                    return Ok((off, to_u32(s[0], "scale_b g_stride")?, 0, code));
                }
            } else if dims.len() == 2 {
                if dims[0] == 1 && dims[1] == total_n {
                    return Ok((off, 0, to_u32(s[1], "scale_b a_stride")?, code));
                }
                if dims[0] == g && dims[1] == 1 {
                    return Ok((off, to_u32(s[0], "scale_b g_stride")?, 0, code));
                }
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, total_n={total_n}",
                scale.shape
            )))
        }
    }
}

#[inline]
fn validate_grad_view(grad_out: &TensorView<'_>, x: &TensorView<'_>, op: &str) -> FireResult<()> {
    if grad_out.strides.as_slice().len() != grad_out.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: grad_out stride rank {} does not match shape rank {}",
            grad_out.strides.as_slice().len(),
            grad_out.shape.rank()
        )));
    }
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
    Ok(())
}

#[inline]
fn resolve_renorm_p(p: f64) -> (u32, f32) {
    if p == 1.0 {
        (1, 1.0)
    } else if p == 2.0 {
        (2, 2.0)
    } else if p.is_infinite() || !(p as f32).is_finite() {
        (3, f32::INFINITY)
    } else {
        (4, p as f32)
    }
}

impl IgpuContext {
    fn alloc_u32_meta_buf(&self, vals: &[u32]) -> FireResult<IgpuBuffer> {
        if vals.is_empty() {
            return self.pool.alloc_zeroed(4);
        }
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.pool.alloc_from_bytes(&bytes)
    }

    /// Validates ragged `offs` contents on device (`0 <= offs[0] <= ... <= offs[G-1] <= total_dim`).
    fn validate_offs_on_device(
        &self,
        ov: TensorView<'_>,
        num_groups: usize,
        total_dim: usize,
        dummy_mem: ClMem,
        op: &str,
    ) -> FireResult<(ClMem, u32, u32, u64, bool)> {
        let offs_buf = validate_igpu_view(&ov)?;
        let offs_off = to_u32(ov.offset, "offs offset")?;
        let offs_stride = to_u32(ov.strides.as_slice()[0], "offs stride")?;
        if num_groups == 0 {
            return Ok((dummy_mem, 0, 0, 0, true));
        }
        let offs_mem = require_raw_mem(offs_buf)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let g_u32 = to_u32(num_groups, "offs num_groups")?;
        let total_u32 = to_u32(total_dim, "offs total_dim")?;
        let (cu, hit) = self.launch_cached_kernel(
            "validate_offs_i32",
            VALIDATE_OFFS_SRC,
            &[num_groups],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, offs_mem)?;
                ctx.set_arg_mem(k, 1, err_mem)?;
                ctx.set_arg_u32(k, 2, offs_off)?;
                ctx.set_arg_u32(k, 3, offs_stride)?;
                ctx.set_arg_u32(k, 4, g_u32)?;
                ctx.set_arg_u32(k, 5, total_u32)
            },
        )?;
        let bytes = err_buf.read_to_host_bytes()?;
        let flags = if bytes.len() >= 4 {
            u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
        } else {
            0
        };
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs contains a negative value"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs must be monotonically non-decreasing"
            )));
        }
        if (flags & 4u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs exceeds ragged dimension {total_dim}"
            )));
        }
        Ok((offs_mem, offs_off, offs_stride, cu, hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_grouped_mm_impl(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        scales: Option<(TensorView<'_>, TensorView<'_>)>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_dtype: Option<DType>,
        op: &str,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let (mode, out_shape, resolved_out_dtype) = if let Some((sa, sb)) = scales {
            validate_scaled_grouped_mm(
                &mat_a,
                &mat_b,
                &sa,
                &sb,
                offs.as_ref(),
                bias.as_ref(),
                out_dtype,
            )?
        } else {
            validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), bias.as_ref(), out_dtype)?
        };

        let a_code = longtail_float_or_fp8_code(mat_a.dtype)?;
        let b_code = longtail_float_or_fp8_code(mat_b.dtype)?;
        let out_code = longtail_float_or_fp8_code(resolved_out_dtype)?;
        let a_buf = validate_igpu_view(&mat_a)?;
        let b_buf = validate_igpu_view(&mat_b)?;
        let (has_bias, bias_off, bias_gs, bias_cs, bias_code) =
            resolve_igpu_bias_strides(bias, mode, op)?;
        let bias_buf = bias.as_ref().map(validate_igpu_view).transpose()?;

        let (
            has_scales,
            sa_off,
            sa_gs,
            sa_as,
            sa_code,
            sb_off,
            sb_gs,
            sb_as,
            sb_code,
            sa_buf,
            sb_buf,
        ) = if let Some((sa, sb)) = scales {
            let (sao, sags, saas, sac) = resolve_igpu_scale_a_strides(&sa, mode, op)?;
            let (sbo, sbgs, sbas, sbc) = resolve_igpu_scale_b_strides(&sb, mode, op)?;
            let sab = validate_igpu_view(&sa)?;
            let sbb = validate_igpu_view(&sb)?;
            (
                1u32,
                sao,
                sags,
                saas,
                sac,
                sbo,
                sbgs,
                sbas,
                sbc,
                Some(sab),
                Some(sbb),
            )
        } else {
            (0u32, 0, 0, 0, 0, 0, 0, 0, 0, None, None)
        };

        let (mode_code, dim_g, dim_m, dim_k, dim_n, ragged_total) = mode_dims(mode);
        let dummy_buf = self.pool.alloc_zeroed(4)?;
        let dummy_mem = require_raw_mem(&dummy_buf)?;

        let mut total_cu = 0u64;
        let mut all_hit = true;
        let (offs_mem, offs_off, offs_stride) = match (offs, ragged_total) {
            (Some(ov), Some(total_dim)) => {
                let (om, oo, os, cu, hit) =
                    self.validate_offs_on_device(ov, dim_g, total_dim, dummy_mem, op)?;
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                (om, oo, os)
            }
            _ => (dummy_mem, 0u32, 0u32),
        };

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_out_bytes(out_numel, resolved_out_dtype, op)?;
        if out_numel == 0 || dim_g == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(out_bytes)?,
                total_cu,
                all_hit,
            ));
        }

        let (a_off, a_s0, a_s1, a_s2) = view_strides_3(&mat_a, "grouped_mm mat_a")?;
        let (b_off, b_s0, b_s1, b_s2) = view_strides_3(&mat_b, "grouped_mm mat_b")?;
        let meta = [
            mode_code,
            to_u32(out_numel, "grouped_mm out_numel")?,
            to_u32(dim_g, "grouped_mm g")?,
            to_u32(dim_m, "grouped_mm m")?,
            to_u32(dim_k, "grouped_mm k")?,
            to_u32(dim_n, "grouped_mm n")?,
            a_off,
            a_s0,
            a_s1,
            a_s2,
            b_off,
            b_s0,
            b_s1,
            b_s2,
            offs_off,
            offs_stride,
            has_scales,
            sa_off,
            sa_gs,
            sa_as,
            sb_off,
            sb_gs,
            sb_as,
            has_bias,
            bias_off,
            bias_gs,
            bias_cs,
            a_code as u32,
            b_code as u32,
            sa_code as u32,
            sb_code as u32,
            bias_code as u32,
            out_code as u32,
        ];
        let meta_buf = self.alloc_u32_meta_buf(&meta)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let a_mem = mem_or_dummy(a_buf, dummy_mem);
        let b_mem = mem_or_dummy(b_buf, dummy_mem);
        let sa_mem = sa_buf.map_or(dummy_mem, |buf| mem_or_dummy(buf, dummy_mem));
        let sb_mem = sb_buf.map_or(dummy_mem, |buf| mem_or_dummy(buf, dummy_mem));
        let bias_mem = bias_buf.map_or(dummy_mem, |buf| mem_or_dummy(buf, dummy_mem));

        let (cu, hit) = self.launch_cached_kernel(
            "grouped_mm_fwd",
            GROUPED_MM_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, offs_mem)?;
                ctx.set_arg_mem(k, 3, sa_mem)?;
                ctx.set_arg_mem(k, 4, sb_mem)?;
                ctx.set_arg_mem(k, 5, bias_mem)?;
                ctx.set_arg_mem(k, 6, out_mem)?;
                ctx.set_arg_mem(k, 7, meta_mem)
            },
        )?;
        drop(meta_buf);
        drop(dummy_buf);
        Ok((out_shape, out, total_cu.saturating_add(cu), all_hit && hit))
    }

    // ========================================================================
    // 1. Grouped GEMM (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`)
    // ========================================================================

    /// Executes native OpenCL iGPU grouped GEMM across all 4 modes (`Batched3d3d`, `Ragged2d3d`,
    /// `Ragged3d2d`, `Ragged2d2d`) with optional `offs`, `bias`, and `out_dtype`.
    pub fn run_grouped_mm(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_dtype: Option<DType>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        self.run_grouped_mm_impl(mat_a, mat_b, None, offs, bias, out_dtype, "grouped_mm")
    }

    /// Executes native OpenCL iGPU scaled grouped GEMM (supporting FP8/F16/BF16/F32 inputs and
    /// scalar/per-group/per-axis scales) with zero CPU fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn run_scaled_grouped_mm(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        scale_a: TensorView<'_>,
        scale_b: TensorView<'_>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_dtype: Option<DType>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        self.run_grouped_mm_impl(
            mat_a,
            mat_b,
            Some((scale_a, scale_b)),
            offs,
            bias,
            out_dtype,
            "scaled_grouped_mm",
        )
    }

    /// Executes native OpenCL iGPU grouped GEMM backward `(dA, dB, dbias)` with zero races
    /// and zero CPU fallback across all 4 modes.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn run_grouped_mm_backward(
        &self,
        grad_out: TensorView<'_>,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        offs: Option<TensorView<'_>>,
        need_da: bool,
        need_db: bool,
        need_dbias: bool,
    ) -> FireResult<(
        Option<IgpuBuffer>,
        Option<IgpuBuffer>,
        Option<IgpuBuffer>,
        u64,
        bool,
    )> {
        let op = "grouped_mm_backward";
        if grad_out.strides.as_slice().len() != grad_out.shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out stride rank {} does not match shape rank {}",
                grad_out.strides.as_slice().len(),
                grad_out.shape.rank()
            )));
        }
        let (mode, expected_out_shape, _) =
            validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), None, Some(grad_out.dtype))?;
        if grad_out.shape != &expected_out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} does not match expected forward output shape {expected_out_shape}",
                grad_out.shape
            )));
        }

        let go_code = longtail_float_or_fp8_code(grad_out.dtype)?;
        let a_code = longtail_float_or_fp8_code(mat_a.dtype)?;
        let b_code = longtail_float_or_fp8_code(mat_b.dtype)?;

        let go_buf = validate_igpu_view(&grad_out)?;
        let a_buf = validate_igpu_view(&mat_a)?;
        let b_buf = validate_igpu_view(&mat_b)?;

        let (mode_code, dim_g, dim_m, dim_k, dim_n, ragged_total) = mode_dims(mode);
        let dummy_buf = self.pool.alloc_zeroed(4)?;
        let dummy_mem = require_raw_mem(&dummy_buf)?;

        let mut total_cu = 0u64;
        let mut all_hit = true;
        let (offs_mem, offs_off, offs_stride) = match (offs, ragged_total) {
            (Some(ov), Some(total_dim)) => {
                let (om, oo, os, cu, hit) =
                    self.validate_offs_on_device(ov, dim_g, total_dim, dummy_mem, op)?;
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                (om, oo, os)
            }
            _ => (dummy_mem, 0u32, 0u32),
        };

        let (go_off, go_s0, go_s1, go_s2) = view_strides_3(&grad_out, "grouped_mm_bwd grad_out")?;
        let (a_off, a_s0, a_s1, a_s2) = view_strides_3(&mat_a, "grouped_mm_bwd mat_a")?;
        let (b_off, b_s0, b_s1, b_s2) = view_strides_3(&mat_b, "grouped_mm_bwd mat_b")?;

        let go_mem = mem_or_dummy(go_buf, dummy_mem);
        let a_mem = mem_or_dummy(a_buf, dummy_mem);
        let b_mem = mem_or_dummy(b_buf, dummy_mem);

        let dim_g_u32 = to_u32(dim_g, "grouped_mm_bwd g")?;
        let dim_m_u32 = to_u32(dim_m, "grouped_mm_bwd m")?;
        let dim_k_u32 = to_u32(dim_k, "grouped_mm_bwd k")?;
        let dim_n_u32 = to_u32(dim_n, "grouped_mm_bwd n")?;

        let da_out = if need_da {
            let da_numel = mat_a.shape.checked_numel()?;
            let da_bytes = checked_out_bytes(da_numel, mat_a.dtype, op)?;
            if da_numel == 0 || dim_g == 0 {
                Some(self.pool.alloc_zeroed(da_bytes)?)
            } else {
                let meta = [
                    mode_code,
                    to_u32(da_numel, "grouped_mm_bwd da_numel")?,
                    dim_g_u32,
                    dim_m_u32,
                    dim_k_u32,
                    dim_n_u32,
                    go_off,
                    go_s0,
                    go_s1,
                    go_s2,
                    a_off,
                    a_s0,
                    a_s1,
                    a_s2,
                    b_off,
                    b_s0,
                    b_s1,
                    b_s2,
                    offs_off,
                    offs_stride,
                    go_code as u32,
                    a_code as u32,
                    b_code as u32,
                    a_code as u32,
                ];
                let meta_buf = self.alloc_u32_meta_buf(&meta)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let out = self.pool.alloc_uninit(da_bytes)?;
                let out_mem = require_raw_mem(&out)?;
                let (cu, hit) = self.launch_cached_kernel(
                    "grouped_mm_bwd_da",
                    GROUPED_MM_SRC,
                    &[da_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, b_mem)?;
                        ctx.set_arg_mem(k, 2, offs_mem)?;
                        ctx.set_arg_mem(k, 3, out_mem)?;
                        ctx.set_arg_mem(k, 4, meta_mem)
                    },
                )?;
                drop(meta_buf);
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                Some(out)
            }
        } else {
            None
        };

        let db_out = if need_db {
            let db_numel = mat_b.shape.checked_numel()?;
            let db_bytes = checked_out_bytes(db_numel, mat_b.dtype, op)?;
            if db_numel == 0 || dim_g == 0 {
                Some(self.pool.alloc_zeroed(db_bytes)?)
            } else {
                let meta = [
                    mode_code,
                    to_u32(db_numel, "grouped_mm_bwd db_numel")?,
                    dim_g_u32,
                    dim_m_u32,
                    dim_k_u32,
                    dim_n_u32,
                    go_off,
                    go_s0,
                    go_s1,
                    go_s2,
                    a_off,
                    a_s0,
                    a_s1,
                    a_s2,
                    b_off,
                    b_s0,
                    b_s1,
                    b_s2,
                    offs_off,
                    offs_stride,
                    go_code as u32,
                    a_code as u32,
                    b_code as u32,
                    b_code as u32,
                ];
                let meta_buf = self.alloc_u32_meta_buf(&meta)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let out = self.pool.alloc_uninit(db_bytes)?;
                let out_mem = require_raw_mem(&out)?;
                let (cu, hit) = self.launch_cached_kernel(
                    "grouped_mm_bwd_db",
                    GROUPED_MM_SRC,
                    &[db_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, a_mem)?;
                        ctx.set_arg_mem(k, 2, offs_mem)?;
                        ctx.set_arg_mem(k, 3, out_mem)?;
                        ctx.set_arg_mem(k, 4, meta_mem)
                    },
                )?;
                drop(meta_buf);
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                Some(out)
            }
        } else {
            None
        };

        let dbias_out = if need_dbias {
            let dbias_shape = grouped_mm_dbias_shape(mode)?;
            let dbias_numel = dbias_shape.checked_numel()?;
            let dbias_bytes = checked_out_bytes(dbias_numel, grad_out.dtype, op)?;
            if dbias_numel == 0 || dim_g == 0 {
                Some(self.pool.alloc_zeroed(dbias_bytes)?)
            } else {
                let meta = [
                    mode_code,
                    to_u32(dbias_numel, "grouped_mm_bwd dbias_numel")?,
                    dim_g_u32,
                    dim_m_u32,
                    dim_k_u32,
                    dim_n_u32,
                    go_off,
                    go_s0,
                    go_s1,
                    go_s2,
                    a_off,
                    a_s0,
                    a_s1,
                    a_s2,
                    b_off,
                    b_s0,
                    b_s1,
                    b_s2,
                    offs_off,
                    offs_stride,
                    go_code as u32,
                    a_code as u32,
                    b_code as u32,
                    go_code as u32,
                ];
                let meta_buf = self.alloc_u32_meta_buf(&meta)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let out = self.pool.alloc_uninit(dbias_bytes)?;
                let out_mem = require_raw_mem(&out)?;
                let (cu, hit) = self.launch_cached_kernel(
                    "grouped_mm_bwd_dbias",
                    GROUPED_MM_SRC,
                    &[dbias_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, offs_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_mem(k, 3, meta_mem)
                    },
                )?;
                drop(meta_buf);
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                Some(out)
            }
        } else {
            None
        };

        drop(dummy_buf);
        Ok((da_out, db_out, dbias_out, total_cu, all_hit))
    }

    // ========================================================================
    // 2. Kronecker Product (`kron`)
    // ========================================================================

    /// Executes native OpenCL iGPU N-D Kronecker product `kron(a, b)` across arbitrary ranks
    /// and mixed dtypes (all 15 non-FP64 dtypes natively, plus `F64`/`Complex128` when
    /// `self.supports_fp64()` is true).
    pub fn run_kron(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_dtype: DType,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let op = "kron";
        let out_shape = validate_kron(&a, &b, out_dtype)?;
        let a_buf = validate_igpu_view(&a)?;
        let b_buf = validate_igpu_view(&b)?;

        let needs_fp64 = matches!(a.dtype, DType::F64 | DType::Complex128)
            || matches!(b.dtype, DType::F64 | DType::Complex128)
            || matches!(out_dtype, DType::F64 | DType::Complex128);
        if needs_fp64 && !self.supports_fp64() {
            return Err(FireError::DTypeMismatch(format!(
                "OpenCL iGPU kron requires cl_khr_fp64 for ({}, {}) -> {out_dtype}",
                a.dtype, b.dtype
            )));
        }

        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_dims = a.shape.dims();
        let b_dims = b.shape.dims();
        let a_strides = a.strides.as_slice();
        let b_strides = b.strides.as_slice();
        let out_dims = out_shape.dims();
        let max_rank = a_dims.len().max(b_dims.len());
        let pad_a = max_rank - a_dims.len();
        let pad_b = max_rank - b_dims.len();

        let mut meta = Vec::with_capacity(max_rank * 4);
        for &od in out_dims {
            meta.push(to_u32(od, "kron out_dim")?);
        }
        for k in 0..max_rank {
            let bd = if k < pad_b { 1 } else { b_dims[k - pad_b] };
            meta.push(to_u32(bd, "kron b_dim")?);
        }
        for k in 0..max_rank {
            let ast = if k < pad_a { 0 } else { a_strides[k - pad_a] };
            meta.push(to_u32(ast, "kron a_stride")?);
        }
        for k in 0..max_rank {
            let bst = if k < pad_b { 0 } else { b_strides[k - pad_b] };
            meta.push(to_u32(bst, "kron b_stride")?);
        }

        let meta_buf = self.alloc_u32_meta_buf(&meta)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let a_mem = require_raw_mem(a_buf)?;
        let b_mem = require_raw_mem(b_buf)?;
        let out_bytes = checked_out_bytes(out_numel, out_dtype, op)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(out_numel, "kron out_numel")?;
        let rank_u32 = to_u32(max_rank, "kron rank")?;
        let a_off = to_u32(a.offset, "kron a_off")?;
        let b_off = to_u32(b.offset, "kron b_off")?;
        let a_code = longtail_dtype_code(a.dtype);
        let b_code = longtail_dtype_code(b.dtype);
        let out_code = longtail_dtype_code(out_dtype);

        let (kname, ksrc) = if needs_fp64 {
            ("kron_fp64", KRON_FP64_SRC)
        } else {
            ("kron_any", KRON_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[out_numel], None, |ctx, k| {
            ctx.set_arg_mem(k, 0, a_mem)?;
            ctx.set_arg_mem(k, 1, b_mem)?;
            ctx.set_arg_mem(k, 2, out_mem)?;
            ctx.set_arg_mem(k, 3, meta_mem)?;
            ctx.set_arg_u32(k, 4, n_u32)?;
            ctx.set_arg_u32(k, 5, rank_u32)?;
            ctx.set_arg_u32(k, 6, a_off)?;
            ctx.set_arg_u32(k, 7, b_off)?;
            ctx.set_arg_i32(k, 8, a_code)?;
            ctx.set_arg_i32(k, 9, b_code)?;
            ctx.set_arg_i32(k, 10, out_code)
        })?;
        drop(meta_buf);
        Ok((out_shape, out, cu, hit))
    }

    // ========================================================================
    // 3. `renorm` & `renorm_backward`
    // ========================================================================

    /// Executes native OpenCL iGPU `renorm(x, p, dim, maxnorm)` (`eps = 1e-7`) across
    /// `F32`, `F16`, `BF16`, `F8E4M3Fn`, and `F8E5M2` with zero CPU fallback.
    pub fn run_renorm(
        &self,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "renorm";
        validate_renorm(&x, p, dim, maxnorm)?;
        let dtype_code = longtail_float_or_fp8_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = require_igpu_buf(&x)?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (p_mode, p_val) = resolve_renorm_p(p);
        let maxnorm_f32 = (maxnorm as f32).min(f32::MAX);

        let scales_bytes = checked_out_bytes(axis_len, DType::F32, op)?;
        let scales_buf = self.pool.alloc_uninit(scales_bytes)?;
        let scales_mem = require_raw_mem(&scales_buf)?;
        let out_bytes = checked_out_bytes(numel, x.dtype, op)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let outer_u32 = to_u32(outer, "renorm outer")?;
        let axis_u32 = to_u32(axis_len, "renorm axis_len")?;
        let inner_u32 = to_u32(inner, "renorm inner")?;
        let numel_u32 = to_u32(numel, "renorm numel")?;
        let wg = self.reduce_wg_size(outer.saturating_mul(inner));
        let global_slices = axis_len
            .checked_mul(wg)
            .ok_or_else(|| FireError::InvalidArgument("renorm global work size overflow".into()))?;

        let (cu1, hit1) = self.launch_cached_kernel(
            "renorm_slice_scale",
            RENORM_SRC,
            &[global_slices],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, scales_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, axis_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, p_mode)?;
                ctx.set_arg_f32(k, 7, p_val)?;
                ctx.set_arg_f32(k, 8, maxnorm_f32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;

        let (cu2, hit2) =
            self.launch_cached_kernel("renorm_apply_fwd", RENORM_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, scales_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, numel_u32)?;
                ctx.set_arg_u32(k, 5, axis_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            })?;
        drop(scales_buf);
        Ok((out, cu1.saturating_add(cu2), hit1 && hit2))
    }

    /// Executes native OpenCL iGPU analytical `renorm_backward(grad_out, x, p, dim, maxnorm)`
    /// across `F32`, `F16`, `BF16`, `F8E4M3Fn`, and `F8E5M2` with zero CPU fallback.
    pub fn run_renorm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "renorm_backward";
        validate_renorm(&x, p, dim, maxnorm)?;
        validate_grad_view(&grad_out, &x, op)?;
        let dtype_code = longtail_float_or_fp8_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = require_igpu_buf(&grad_out)?;
            let _ = require_igpu_buf(&x)?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (p_mode, p_val) = resolve_renorm_p(p);
        let maxnorm_f32 = (maxnorm as f32).min(f32::MAX);

        let stat_bytes = checked_out_bytes(axis_len, DType::F32, op)?;
        let norms_buf = self.pool.alloc_uninit(stat_bytes)?;
        let dots_buf = self.pool.alloc_uninit(stat_bytes)?;
        let ties_buf = self.pool.alloc_uninit(stat_bytes)?;
        let norms_mem = require_raw_mem(&norms_buf)?;
        let dots_mem = require_raw_mem(&dots_buf)?;
        let ties_mem = require_raw_mem(&ties_buf)?;

        let out_bytes = checked_out_bytes(numel, x.dtype, op)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let outer_u32 = to_u32(outer, "renorm_bwd outer")?;
        let axis_u32 = to_u32(axis_len, "renorm_bwd axis_len")?;
        let inner_u32 = to_u32(inner, "renorm_bwd inner")?;
        let numel_u32 = to_u32(numel, "renorm_bwd numel")?;
        let wg = self.reduce_wg_size(outer.saturating_mul(inner));
        let global_slices = axis_len.checked_mul(wg).ok_or_else(|| {
            FireError::InvalidArgument("renorm_backward global work size overflow".into())
        })?;

        let (cu1, hit1) = self.launch_cached_kernel(
            "renorm_bwd_stats",
            RENORM_SRC,
            &[global_slices],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, norms_mem)?;
                ctx.set_arg_mem(k, 3, dots_mem)?;
                ctx.set_arg_mem(k, 4, ties_mem)?;
                ctx.set_arg_u32(k, 5, g_off)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, outer_u32)?;
                ctx.set_arg_u32(k, 8, axis_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_u32(k, 10, p_mode)?;
                ctx.set_arg_f32(k, 11, p_val)?;
                ctx.set_arg_f32(k, 12, maxnorm_f32)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;

        let (cu2, hit2) =
            self.launch_cached_kernel("renorm_apply_bwd", RENORM_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, norms_mem)?;
                ctx.set_arg_mem(k, 3, dots_mem)?;
                ctx.set_arg_mem(k, 4, ties_mem)?;
                ctx.set_arg_mem(k, 5, out_mem)?;
                ctx.set_arg_u32(k, 6, g_off)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, numel_u32)?;
                ctx.set_arg_u32(k, 9, axis_u32)?;
                ctx.set_arg_u32(k, 10, inner_u32)?;
                ctx.set_arg_u32(k, 11, p_mode)?;
                ctx.set_arg_f32(k, 12, p_val)?;
                ctx.set_arg_f32(k, 13, maxnorm_f32)?;
                ctx.set_arg_i32(k, 14, dtype_code)
            })?;
        drop(norms_buf);
        drop(dots_buf);
        drop(ties_buf);
        Ok((out, cu1.saturating_add(cu2), hit1 && hit2))
    }

    // ========================================================================
    // 4. `hardshrink` & `hardshrink_backward`
    // ========================================================================

    /// Executes native OpenCL iGPU `hardshrink(x, lambd)` across `F32`, `F16`, `BF16`,
    /// `F8E4M3Fn`, `F8E5M2`, and pure-bit IEEE-754 `F64` with zero CPU fallback.
    pub fn run_hardshrink(
        &self,
        x: TensorView<'_>,
        lambd: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "hardshrink";
        validate_hardshrink(&x, lambd)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = require_igpu_buf(&x)?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = checked_out_bytes(numel, x.dtype, op)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "hardshrink numel")?;

        if x.dtype == DType::F64 {
            let lambd_abs_bits = lambd.abs().to_bits();
            let (cu, hit) = self.launch_cached_kernel(
                "hardshrink_f64_bits_fwd",
                HARDSHRINK_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u64(k, 4, lambd_abs_bits)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let dtype_code = longtail_float_or_fp8_code(x.dtype)?;
        let lambd_f32 = if lambd.is_finite() {
            (lambd as f32).min(f32::MAX)
        } else {
            f32::INFINITY
        };
        let (cu, hit) = self.launch_cached_kernel(
            "hardshrink_fwd",
            HARDSHRINK_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_f32(k, 4, lambd_f32)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Executes native OpenCL iGPU `hardshrink_backward(grad_out, x, lambd)` across `F32`, `F16`,
    /// `BF16`, `F8E4M3Fn`, `F8E5M2`, and pure-bit IEEE-754 `F64` with zero CPU fallback.
    pub fn run_hardshrink_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lambd: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "hardshrink_backward";
        validate_hardshrink(&x, lambd)?;
        validate_grad_view(&grad_out, &x, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = require_igpu_buf(&grad_out)?;
            let _ = require_igpu_buf(&x)?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = checked_out_bytes(numel, x.dtype, op)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "hardshrink_bwd numel")?;

        if x.dtype == DType::F64 {
            let lambd_abs_bits = lambd.abs().to_bits();
            let (cu, hit) = self.launch_cached_kernel(
                "hardshrink_f64_bits_bwd",
                HARDSHRINK_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, g_mem)?;
                    ctx.set_arg_mem(k, 1, x_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, g_off)?;
                    ctx.set_arg_u32(k, 4, x_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u64(k, 6, lambd_abs_bits)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let dtype_code = longtail_float_or_fp8_code(x.dtype)?;
        let lambd_f32 = if lambd.is_finite() {
            (lambd as f32).min(f32::MAX)
        } else {
            f32::INFINITY
        };
        let (cu, hit) = self.launch_cached_kernel(
            "hardshrink_bwd",
            HARDSHRINK_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, g_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_f32(k, 6, lambd_f32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 5. `unfold1d_view_backward`
    // ========================================================================

    /// Executes native OpenCL iGPU race-free gather-by-input-index `unfold1d_view_backward`
    /// across `F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, `Complex64` (plus `F64`/`Complex128`
    /// when `self.supports_fp64()` is true), with zero atomics and zero CPU fallback.
    pub fn run_unfold1d_view_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "unfold1d_view_backward";
        let (_outer, in_dim_len, inner, num_windows) =
            validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
        let dtype_code = longtail_unfold_dtype_code(grad_out.dtype, self.supports_fp64())?;
        let in_numel = in_shape.checked_numel()?;
        let out_bytes = checked_out_bytes(in_numel, grad_out.dtype, op)?;
        if in_numel == 0 || size == 0 || num_windows == 0 {
            let _ = require_igpu_buf(&grad_out)?;
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let in_numel_u32 = to_u32(in_numel, "unfold1d_bwd in_numel")?;
        let in_dim_u32 = to_u32(in_dim_len, "unfold1d_bwd in_dim_len")?;
        let inner_u32 = to_u32(inner, "unfold1d_bwd inner")?;
        let num_win_u32 = to_u32(num_windows, "unfold1d_bwd num_windows")?;
        let size_u32 = to_u32(size, "unfold1d_bwd size")?;
        let step_u32 = to_u32(step, "unfold1d_bwd step")?;

        if dtype_code == 15 || dtype_code == 16 {
            let is_c128 = i32::from(dtype_code == 16);
            let (cu, hit) = self.launch_cached_kernel(
                "unfold1d_bwd_gather_fp64",
                UNFOLD1D_BWD_FP64_SRC,
                &[in_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, g_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, g_off)?;
                    ctx.set_arg_u32(k, 3, in_numel_u32)?;
                    ctx.set_arg_u32(k, 4, in_dim_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_u32(k, 6, num_win_u32)?;
                    ctx.set_arg_u32(k, 7, size_u32)?;
                    ctx.set_arg_u32(k, 8, step_u32)?;
                    ctx.set_arg_i32(k, 9, is_c128)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let (cu, hit) = self.launch_cached_kernel(
            "unfold1d_bwd_gather",
            UNFOLD1D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, g_off)?;
                ctx.set_arg_u32(k, 3, in_numel_u32)?;
                ctx.set_arg_u32(k, 4, in_dim_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, num_win_u32)?;
                ctx.set_arg_u32(k, 7, size_u32)?;
                ctx.set_arg_u32(k, 8, step_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }
}
