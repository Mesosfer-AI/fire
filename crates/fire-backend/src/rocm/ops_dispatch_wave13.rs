//! Wave 13 ROCm runtime dispatch helpers for the 12 standalone HIPRTC kernels (`56 -> 68`).
//!
//! Exposes 15 public `RocmContext::run_*` native launchers covering:
//! - Vision & spatial backward / sliding-window ops (`run_conv3d_backward`,
//!   `run_conv_transpose2d_backward`, `run_im2col_unfold2d`, `run_col2im_fold2d`,
//!   `run_adaptive_avg_pool2d_backward`, `run_adaptive_max_pool2d_backward`)
//! - Long-tail MoE, Kronecker, Renorm, Hardshrink, and 1D Unfold backward ops
//!   (`run_grouped_mm`, `run_scaled_grouped_mm`, `run_grouped_mm_backward`, `run_kron`,
//!   `run_renorm`, `run_renorm_backward`, `run_hardshrink`, `run_hardshrink_backward`,
//!   `run_unfold1d_view_backward`)
//!
//! All methods validate ROCm pool ownership, dtype/shape contracts, and bounds before launching
//! compiled HIPRTC kernels via `RocmContext::launch_cached_kernel`, executing with
//! `cpu_fallback_ops == 0` on both live AMD ROCm hardware and host-RAM mock ROCm drivers.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cpu::longtail_ops::{
    self as cpu_lt, grouped_mm_dbias_shape, validate_grouped_mm, validate_hardshrink,
    validate_kron, validate_renorm, validate_scaled_grouped_mm, validate_unfold1d_view_backward,
    GroupedMmMode,
};
use crate::cpu::spatial_ext::{
    validate_adaptive_max_pool2d_backward, validate_adaptive_pool2d_backward,
    validate_conv3d_backward, validate_conv_transpose2d_backward, validate_fold_col2im,
    validate_unfold_im2col, Conv3dParams, ConvTranspose2dParams,
};
use crate::cpu::{read_f64_at, write_f64_at};
use crate::dispatch_surface::axis_layout;
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels_wave13::{
    wave13_dtype17_code, wave13_float_dtype_code, HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
    HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC, HIP_WAVE13_COL2IM_FOLD2D_SRC,
    HIP_WAVE13_CONV3D_BWD_BIAS_SRC, HIP_WAVE13_CONV3D_BWD_INPUT_SRC,
    HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC, HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC, HIP_WAVE13_GROUPED_MM_SRC,
    HIP_WAVE13_IM2COL_UNFOLD2D_SRC, HIP_WAVE13_KRON_ND_SRC, HIP_WAVE13_RENORM_LP_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{cpu_pool, rebind_view, StorageBuffer, TensorView};

const BLOCK_1D: u32 = 256;
const MOCK_ROCM_DEVICE_NAME: &str = "Mock ROCm GPU";

// ============================================================================
// Shared Validation, Pool-Ownership, & On-Device Contiguous Helpers
// ============================================================================

#[inline]
fn is_mock_rocm(ctx: &RocmContext) -> bool {
    ctx.device_name() == MOCK_ROCM_DEVICE_NAME
}

#[inline]
fn checked_grid_1d(n: usize, op: &str) -> FireResult<u32> {
    let blocks = n.div_ceil(BLOCK_1D as usize);
    u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: 1D grid size ({blocks} blocks for {n} items) overflows u32"
        ))
    })
}

#[inline]
fn checked_u64(v: usize, op: &str, label: &str) -> FireResult<u64> {
    u64::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u64")))
}

#[inline]
fn checked_u32(v: usize, op: &str, label: &str) -> FireResult<u32> {
    u32::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u32")))
}

#[inline]
fn checked_bytes(elems: usize, elem_bytes: usize, op: &str) -> FireResult<usize> {
    elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflows usize")))
}

enum RocmBufRef<'a> {
    Borrowed(&'a RocmBuffer),
    Owned(RocmBuffer),
}

impl RocmBufRef<'_> {
    #[inline]
    fn as_buf(&self) -> &RocmBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    fn device_ptr(&self) -> HipDevicePtr {
        self.as_buf().device_ptr()
    }
}

fn require_rocm_view<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<&'a RocmBuffer> {
    let StorageBuffer::Rocm(buf) = view.buf else {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' expected Device::Rocm storage, got {}",
            view.buf.device()
        )));
    };
    if !buf.belongs_to_pool(&ctx.pool) {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' buffer on rocm:{} does not belong to context rocm:{}",
            buf.ordinal(),
            ctx.ordinal()
        )));
    }
    let numel = view.shape.checked_numel()?;
    if numel == 0 {
        return Ok(buf);
    }
    let dims = view.shape.dims();
    let strides = view.strides.as_slice();
    if dims.len() != strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{name}' strides len {} != rank {}",
            strides.len(),
            dims.len()
        )));
    }
    let mut max_elem = view.offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        if d > 1 {
            let span = (d - 1).checked_mul(s).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{name}' stride span overflow"))
            })?;
            max_elem = max_elem.checked_add(span).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{name}' max element overflow"))
            })?;
        }
    }
    let needed_elems = max_elem
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' element bound overflow")))?;
    let needed_bytes = checked_bytes(needed_elems, view.dtype.byte_size(), op)?;
    if needed_bytes > buf.len() {
        return Err(FireError::OutOfBounds(format!(
            "{op}: '{name}' requires {needed_bytes} bytes, buffer has {}",
            buf.len()
        )));
    }
    Ok(buf)
}

/// Returns a contiguous ROCm buffer and element offset for `view`, materializing strided inputs
/// purely on-device via `RocmContext::run_contiguous_copy` with zero host fallback.
fn ensure_contiguous_rocm_w13<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<(RocmBufRef<'a>, usize)> {
    let buf = require_rocm_view(ctx, view, op, name)?;
    if view.is_contiguous() {
        return Ok((RocmBufRef::Borrowed(buf), view.offset));
    }
    if view.shape.checked_numel()? == 0 {
        return Ok((RocmBufRef::Owned(ctx.alloc_zeroed(0)?), 0));
    }
    let dense = ctx.run_contiguous_copy(*view)?;
    Ok((RocmBufRef::Owned(dense), 0))
}

fn rocm_view_to_cpu_storage(
    view: TensorView<'_>,
    op: &str,
    name: &str,
) -> FireResult<StorageBuffer> {
    let StorageBuffer::Rocm(buf) = view.buf else {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' expected Device::Rocm storage, got {}",
            view.buf.device()
        )));
    };
    let bytes = buf.read_to_host_bytes()?;
    Ok(StorageBuffer::Cpu(cpu_pool().alloc_from_bytes(&bytes)?))
}

fn pack_u64_le(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len().saturating_mul(8));
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn read_err_flag_u32(flag_buf: &RocmBuffer) -> FireResult<u32> {
    let bytes = flag_buf.read_to_host_bytes()?;
    if bytes.len() >= 4 {
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    } else {
        Ok(0)
    }
}

fn validate_offs_values_rocm(
    offs_buf: &RocmBuffer,
    offs_offset: usize,
    expected_groups: usize,
    total_dim: usize,
    op: &str,
) -> FireResult<()> {
    let bytes = offs_buf.read_to_host_bytes()?;
    let mut prev = 0usize;
    for g in 0..expected_groups {
        let idx = offs_offset
            .checked_add(g)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs index overflow")))?;
        let start = idx
            .checked_mul(4)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs byte offset overflow")))?;
        let end = start
            .checked_add(4)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs byte end overflow")))?;
        let sl = bytes.get(start..end).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: offs[{g}] out of bounds for {} bytes",
                bytes.len()
            ))
        })?;
        let raw = i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]);
        if raw < 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs[{g}] = {raw} must be non-negative"
            )));
        }
        let end_val = raw as usize;
        if end_val < prev {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs must be monotonically non-decreasing, got offs[{g}] = {end_val} < prev {prev}"
            )));
        }
        if end_val > total_dim {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offs[{g}] = {end_val} exceeds ragged dimension {total_dim}"
            )));
        }
        prev = end_val;
    }
    Ok(())
}

/// Computes `(g_stride, axis_stride)` on a contiguous materialized scale/bias buffer.
fn resolve_contig_scale_a_strides(shape: &Shape, mode: GroupedMmMode) -> FireResult<(u64, u64)> {
    let dims = shape.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok((0, 0));
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, m, .. } | GroupedMmMode::Ragged3d2d { g, m, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok((1, 0));
                }
                if dims[0] == m {
                    return Ok((0, 1));
                }
            } else if dims.len() == 2 || (dims.len() == 3 && dims[2] == 1) {
                let gs = if dims[0] == 1 { 0 } else { dims[1] as u64 };
                let as_ = if dims[1] == 1 { 0 } else { 1 };
                return Ok((gs, as_));
            }
        }
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            if dims.len() == 1 || (dims.len() == 2 && dims[1] == 1) {
                if dims[0] == total_m {
                    return Ok((0, 1));
                }
                if dims[0] == g {
                    return Ok((1, 0));
                }
            }
        }
        GroupedMmMode::Ragged2d2d { m, g, .. } => {
            if dims.len() == 1 {
                if dims[0] == m {
                    return Ok((0, 1));
                }
                if dims[0] == g {
                    return Ok((1, 0));
                }
            } else if dims.len() == 2 {
                if dims[0] == m && dims[1] == 1 {
                    return Ok((0, 1));
                }
                if (dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1) {
                    let gs = if dims[0] == 1 { 0 } else { dims[1] as u64 };
                    let as_ = if dims[1] == 1 { 0 } else { 1 };
                    return Ok((gs, as_));
                }
            } else if dims.len() == 3 && dims[2] == 1 {
                let gs = if dims[0] == 1 { 0 } else { dims[1] as u64 };
                let as_ = if dims[1] == 1 { 0 } else { 1 };
                return Ok((gs, as_));
            }
        }
    }
    Err(FireError::ShapeMismatch(format!(
        "scaled_grouped_mm: unsupported scale_a shape {shape}"
    )))
}

fn resolve_contig_scale_b_strides(shape: &Shape, mode: GroupedMmMode) -> FireResult<(u64, u64)> {
    let dims = shape.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok((0, 0));
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. } | GroupedMmMode::Ragged2d3d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok((1, 0));
                }
                if dims[0] == n {
                    return Ok((0, 1));
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { dims[1] as u64 };
                let as_ = if dims[1] == 1 { 0 } else { 1 };
                return Ok((gs, as_));
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { dims[2] as u64 };
                let as_ = if dims[2] == 1 { 0 } else { 1 };
                return Ok((gs, as_));
            }
        }
        GroupedMmMode::Ragged2d2d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == n {
                    return Ok((0, 1));
                }
                if dims[0] == g {
                    return Ok((1, 0));
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { dims[1] as u64 };
                let as_ = if dims[1] == 1 { 0 } else { 1 };
                return Ok((gs, as_));
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { dims[2] as u64 };
                let as_ = if dims[2] == 1 { 0 } else { 1 };
                return Ok((gs, as_));
            }
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            if dims.len() == 1 {
                if dims[0] == total_n {
                    return Ok((0, 1));
                }
                if dims[0] == g {
                    return Ok((1, 0));
                }
            } else if dims.len() == 2 {
                if dims[0] == 1 && dims[1] == total_n {
                    return Ok((0, 1));
                }
                if dims[0] == g && dims[1] == 1 {
                    return Ok((1, 0));
                }
            }
        }
    }
    Err(FireError::ShapeMismatch(format!(
        "scaled_grouped_mm: unsupported scale_b shape {shape}"
    )))
}

fn resolve_contig_bias_strides(shape: &Shape, mode: GroupedMmMode) -> FireResult<(u64, u64)> {
    let dims = shape.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] {
        return Ok((0, 0));
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. }
        | GroupedMmMode::Ragged2d3d { g, n, .. }
        | GroupedMmMode::Ragged2d2d { g, n, .. } => {
            let target = Shape::try_new(&[g, n])?;
            let expanded = Strides::contiguous(shape).expand(shape, &target)?;
            let es = expanded.as_slice();
            Ok((es[0] as u64, es[1] as u64))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            if dims == [total_n] || dims == [1, total_n] {
                Ok((0, 1))
            } else if dims == [g] || dims == [g, 1] {
                Ok((1, 0))
            } else {
                Err(FireError::ShapeMismatch(format!(
                    "grouped_mm: unsupported bias shape {shape} for Ragged3d2d"
                )))
            }
        }
    }
}

#[inline]
fn grouped_mode_params(mode: GroupedMmMode) -> (i32, usize, usize, usize, usize) {
    match mode {
        GroupedMmMode::Batched3d3d { g, m, k, n } => (0, g, m, k, n),
        GroupedMmMode::Ragged2d3d { total_m, g, k, n } => (1, g, total_m, k, n),
        GroupedMmMode::Ragged3d2d { g, m, k, total_n } => (2, g, m, k, total_n),
        GroupedMmMode::Ragged2d2d { m, total_k, g, n } => (3, g, m, total_k, n),
    }
}

// ============================================================================
// Mock-ROCm Exact Simulators for the 6 Vision / Spatial Ops (Zero Fallback)
// ============================================================================

mod mock_spatial {
    use super::*;

    #[inline]
    fn adapt_start(idx: usize, in_sz: usize, out_sz: usize) -> usize {
        (idx * in_sz) / out_sz
    }

    #[inline]
    fn adapt_end(idx: usize, in_sz: usize, out_sz: usize) -> usize {
        ((idx + 1) * in_sz).div_ceil(out_sz)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_conv3d_backward(
        go_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        w_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        gw_buf: &RocmBuffer,
        gb_buf: Option<&RocmBuffer>,
        go_off: usize,
        x_off: usize,
        w_off: usize,
        x_dims: &[usize],
        w_dims: &[usize],
        o_dims: &[usize],
        params: Conv3dParams,
        dtype: DType,
    ) -> FireResult<()> {
        let (batch, c_in, d_in, h_in, w_in) =
            (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
        let (c_out, c_in_g, k_d, k_h, k_w) =
            (w_dims[0], w_dims[1], w_dims[2], w_dims[3], w_dims[4]);
        let (d_out, h_out, w_out) = (o_dims[2], o_dims[3], o_dims[4]);
        let c_out_g = c_out / params.groups;

        let go_b = go_buf.read_to_host_bytes()?;
        let x_b = x_buf.read_to_host_bytes()?;
        let w_b = w_buf.read_to_host_bytes()?;

        let mut gx_b = vec![0u8; gx_buf.len()];
        let mut gw_b = vec![0u8; gw_buf.len()];

        let hw_in = h_in * w_in;
        let dhw_in = d_in * hw_in;
        let hw_out = h_out * w_out;
        let dhw_out = d_out * hw_out;
        let k_hw = k_h * k_w;
        let k_dhw = k_d * k_hw;

        // grad_x
        for n in 0..batch {
            for ic in 0..c_in {
                let g = ic / c_in_g;
                let icl = ic - g * c_in_g;
                for id in 0..d_in {
                    for ih in 0..h_in {
                        for iw in 0..w_in {
                            let mut acc = 0.0f64;
                            for ocl in 0..c_out_g {
                                let oc = g * c_out_g + ocl;
                                let go_base = go_off + (n * c_out + oc) * dhw_out;
                                let w_base = w_off + (oc * c_in_g + icl) * k_dhw;
                                for tkd in 0..k_d {
                                    let num_d = id as isize + params.padding[0] as isize
                                        - (tkd * params.dilation[0]) as isize;
                                    if num_d < 0
                                        || !(num_d as usize).is_multiple_of(params.stride[0])
                                    {
                                        continue;
                                    }
                                    let od = (num_d as usize) / params.stride[0];
                                    if od >= d_out {
                                        continue;
                                    }
                                    for tkh in 0..k_h {
                                        let num_h = ih as isize + params.padding[1] as isize
                                            - (tkh * params.dilation[1]) as isize;
                                        if num_h < 0
                                            || !(num_h as usize).is_multiple_of(params.stride[1])
                                        {
                                            continue;
                                        }
                                        let oh = (num_h as usize) / params.stride[1];
                                        if oh >= h_out {
                                            continue;
                                        }
                                        for tkw in 0..k_w {
                                            let num_w = iw as isize + params.padding[2] as isize
                                                - (tkw * params.dilation[2]) as isize;
                                            if num_w < 0
                                                || !(num_w as usize)
                                                    .is_multiple_of(params.stride[2])
                                            {
                                                continue;
                                            }
                                            let ow = (num_w as usize) / params.stride[2];
                                            if ow >= w_out {
                                                continue;
                                            }
                                            let gv = read_f64_at(
                                                &go_b,
                                                dtype,
                                                go_base + od * hw_out + oh * w_out + ow,
                                            )?;
                                            let wv = read_f64_at(
                                                &w_b,
                                                dtype,
                                                w_base + tkd * k_hw + tkh * k_w + tkw,
                                            )?;
                                            acc += gv * wv;
                                        }
                                    }
                                }
                            }
                            let dst = (n * c_in + ic) * dhw_in + id * hw_in + ih * w_in + iw;
                            write_f64_at(&mut gx_b, dtype, dst, acc)?;
                        }
                    }
                }
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)?;

        // grad_w
        for oc in 0..c_out {
            let g = oc / c_out_g;
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                for tkd in 0..k_d {
                    for tkh in 0..k_h {
                        for tkw in 0..k_w {
                            let mut acc = 0.0f64;
                            for n in 0..batch {
                                let go_base = go_off + (n * c_out + oc) * dhw_out;
                                let x_base = x_off + (n * c_in + ic) * dhw_in;
                                for od in 0..d_out {
                                    let id = (od * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || (id as usize) >= d_in {
                                        continue;
                                    }
                                    for oh in 0..h_out {
                                        let ih = (oh * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || (ih as usize) >= h_in {
                                            continue;
                                        }
                                        for ow in 0..w_out {
                                            let iw = (ow * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || (iw as usize) >= w_in {
                                                continue;
                                            }
                                            let gv = read_f64_at(
                                                &go_b,
                                                dtype,
                                                go_base + od * hw_out + oh * w_out + ow,
                                            )?;
                                            let xv = read_f64_at(
                                                &x_b,
                                                dtype,
                                                x_base
                                                    + (id as usize) * hw_in
                                                    + (ih as usize) * w_in
                                                    + (iw as usize),
                                            )?;
                                            acc += gv * xv;
                                        }
                                    }
                                }
                            }
                            let dst = (oc * c_in_g + icl) * k_dhw + tkd * k_hw + tkh * k_w + tkw;
                            write_f64_at(&mut gw_b, dtype, dst, acc)?;
                        }
                    }
                }
            }
        }
        gw_buf.write_from_host_bytes(&gw_b)?;

        if let Some(gb) = gb_buf {
            let mut gb_b = vec![0u8; gb.len()];
            for oc in 0..c_out {
                let mut acc = 0.0f64;
                for n in 0..batch {
                    let base = go_off + (n * c_out + oc) * dhw_out;
                    for s in 0..dhw_out {
                        acc += read_f64_at(&go_b, dtype, base + s)?;
                    }
                }
                write_f64_at(&mut gb_b, dtype, oc, acc)?;
            }
            gb.write_from_host_bytes(&gb_b)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_conv_transpose2d_backward(
        go_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        w_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        gw_buf: &RocmBuffer,
        gb_buf: Option<&RocmBuffer>,
        go_off: usize,
        x_off: usize,
        w_off: usize,
        x_dims: &[usize],
        w_dims: &[usize],
        o_dims: &[usize],
        params: ConvTranspose2dParams,
        dtype: DType,
    ) -> FireResult<()> {
        let (batch, c_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3]);
        let (c_out_g, k_h, k_w) = (w_dims[1], w_dims[2], w_dims[3]);
        let (c_out, h_out, w_out) = (o_dims[1], o_dims[2], o_dims[3]);
        let c_in_g = c_in / params.groups;

        let go_b = go_buf.read_to_host_bytes()?;
        let x_b = x_buf.read_to_host_bytes()?;
        let w_b = w_buf.read_to_host_bytes()?;

        let mut gx_b = vec![0u8; gx_buf.len()];
        let mut gw_b = vec![0u8; gw_buf.len()];
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;
        let k_hw = k_h * k_w;

        // grad_x
        for n in 0..batch {
            for ic in 0..c_in {
                let g = ic / c_in_g;
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let mut acc = 0.0f64;
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let go_base = go_off + (n * c_out + oc) * hw_out;
                            let w_base = w_off + (ic * c_out_g + ocl) * k_hw;
                            for tkh in 0..k_h {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || (oh as usize) >= h_out {
                                    continue;
                                }
                                for tkw in 0..k_w {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow < 0 || (ow as usize) >= w_out {
                                        continue;
                                    }
                                    let gv = read_f64_at(
                                        &go_b,
                                        dtype,
                                        go_base + (oh as usize) * w_out + (ow as usize),
                                    )?;
                                    let wv = read_f64_at(&w_b, dtype, w_base + tkh * k_w + tkw)?;
                                    acc += gv * wv;
                                }
                            }
                        }
                        let dst = (n * c_in + ic) * hw_in + ih * w_in + iw;
                        write_f64_at(&mut gx_b, dtype, dst, acc)?;
                    }
                }
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)?;

        // grad_w
        for ic in 0..c_in {
            let g = ic / c_in_g;
            for ocl in 0..c_out_g {
                let oc = g * c_out_g + ocl;
                for tkh in 0..k_h {
                    for tkw in 0..k_w {
                        let mut acc = 0.0f64;
                        for n in 0..batch {
                            let x_base = x_off + (n * c_in + ic) * hw_in;
                            let go_base = go_off + (n * c_out + oc) * hw_out;
                            for ih in 0..h_in {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || (oh as usize) >= h_out {
                                    continue;
                                }
                                for iw in 0..w_in {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow < 0 || (ow as usize) >= w_out {
                                        continue;
                                    }
                                    let xv = read_f64_at(&x_b, dtype, x_base + ih * w_in + iw)?;
                                    let gv = read_f64_at(
                                        &go_b,
                                        dtype,
                                        go_base + (oh as usize) * w_out + (ow as usize),
                                    )?;
                                    acc += xv * gv;
                                }
                            }
                        }
                        let dst = (ic * c_out_g + ocl) * k_hw + tkh * k_w + tkw;
                        write_f64_at(&mut gw_b, dtype, dst, acc)?;
                    }
                }
            }
        }
        gw_buf.write_from_host_bytes(&gw_b)?;

        if let Some(gb) = gb_buf {
            let mut gb_b = vec![0u8; gb.len()];
            for oc in 0..c_out {
                let mut acc = 0.0f64;
                for n in 0..batch {
                    let base = go_off + (n * c_out + oc) * hw_out;
                    for s in 0..hw_out {
                        acc += read_f64_at(&go_b, dtype, base + s)?;
                    }
                }
                write_f64_at(&mut gb_b, dtype, oc, acc)?;
            }
            gb.write_from_host_bytes(&gb_b)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_im2col_unfold2d(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
        h_out: usize,
        w_out: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let x_b = x_buf.read_to_host_bytes()?;
        let mut out_b = vec![0u8; out_buf.len()];
        let [k_h, k_w] = kernel_size;
        let col_ch = channels * k_h * k_w;
        let l_len = h_out * w_out;
        let hw_in = h_in * w_in;

        for n in 0..batch {
            for ch in 0..channels {
                for tkh in 0..k_h {
                    for tkw in 0..k_w {
                        let row = (ch * k_h + tkh) * k_w + tkw;
                        for oh in 0..h_out {
                            let ih =
                                (oh * stride[0] + tkh * dilation[0]) as isize - padding[0] as isize;
                            for ow in 0..w_out {
                                let iw = (ow * stride[1] + tkw * dilation[1]) as isize
                                    - padding[1] as isize;
                                let val = if ih >= 0
                                    && (ih as usize) < h_in
                                    && iw >= 0
                                    && (iw as usize) < w_in
                                {
                                    let src = x_off
                                        + (n * channels + ch) * hw_in
                                        + (ih as usize) * w_in
                                        + (iw as usize);
                                    read_f64_at(&x_b, dtype, src)?
                                } else {
                                    0.0
                                };
                                let dst = (n * col_ch + row) * l_len + oh * w_out + ow;
                                write_f64_at(&mut out_b, dtype, dst, val)?;
                            }
                        }
                    }
                }
            }
        }
        out_buf.write_from_host_bytes(&out_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_col2im_fold2d(
        col_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        col_off: usize,
        batch: usize,
        channels: usize,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
        h_blocks: usize,
        w_blocks: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let col_b = col_buf.read_to_host_bytes()?;
        let mut out_b = vec![0u8; out_buf.len()];
        let [h_img, w_img] = output_size;
        let [k_h, k_w] = kernel_size;
        let col_ch = channels * k_h * k_w;
        let l_len = h_blocks * w_blocks;
        let hw_img = h_img * w_img;

        for n in 0..batch {
            let col_n = col_off + n * col_ch * l_len;
            for ch in 0..channels {
                for ih in 0..h_img {
                    for iw in 0..w_img {
                        let mut acc = 0.0f64;
                        for tkh in 0..k_h {
                            let num_h =
                                ih as isize + padding[0] as isize - (tkh * dilation[0]) as isize;
                            if num_h < 0 || !(num_h as usize).is_multiple_of(stride[0]) {
                                continue;
                            }
                            let oh = (num_h as usize) / stride[0];
                            if oh >= h_blocks {
                                continue;
                            }
                            for tkw in 0..k_w {
                                let num_w = iw as isize + padding[1] as isize
                                    - (tkw * dilation[1]) as isize;
                                if num_w < 0 || !(num_w as usize).is_multiple_of(stride[1]) {
                                    continue;
                                }
                                let ow = (num_w as usize) / stride[1];
                                if ow >= w_blocks {
                                    continue;
                                }
                                let row = ((ch * k_h + tkh) * k_w + tkw) * l_len;
                                let pos = oh * w_blocks + ow;
                                acc += read_f64_at(&col_b, dtype, col_n + row + pos)?;
                            }
                        }
                        let dst = (n * channels + ch) * hw_img + ih * w_img + iw;
                        write_f64_at(&mut out_b, dtype, dst, acc)?;
                    }
                }
            }
        }
        out_buf.write_from_host_bytes(&out_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_adaptive_avg_pool2d_backward(
        go_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        go_off: usize,
        planes: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let go_b = go_buf.read_to_host_bytes()?;
        let mut gx_b = vec![0u8; gx_buf.len()];
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;

        for p in 0..planes {
            let go_p = go_off + p * hw_out;
            let mut acc_plane = vec![0.0f64; hw_in];
            for oh in 0..h_out {
                let ih0 = adapt_start(oh, h_in, h_out);
                let ih1 = adapt_end(oh, h_in, h_out);
                for ow in 0..w_out {
                    let iw0 = adapt_start(ow, w_in, w_out);
                    let iw1 = adapt_end(ow, w_in, w_out);
                    let area = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                    let gv = read_f64_at(&go_b, dtype, go_p + oh * w_out + ow)? / area;
                    for ih in ih0..ih1 {
                        for iw in iw0..iw1 {
                            acc_plane[ih * w_in + iw] += gv;
                        }
                    }
                }
            }
            for (k, &v) in acc_plane.iter().enumerate() {
                write_f64_at(&mut gx_b, dtype, p * hw_in + k, v)?;
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_adaptive_max_pool2d_backward(
        go_buf: &RocmBuffer,
        idx_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        go_off: usize,
        idx_off: usize,
        planes: usize,
        out_plane: usize,
        in_plane: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let go_b = go_buf.read_to_host_bytes()?;
        let idx_b = idx_buf.read_to_host_bytes()?;
        let mut gx_b = vec![0u8; gx_buf.len()];

        for p in 0..planes {
            let mut acc_plane = vec![0.0f64; in_plane];
            for o in 0..out_plane {
                let pos = p * out_plane + o;
                let byte_pos = (idx_off + pos).checked_mul(4).ok_or_else(|| {
                    FireError::OutOfBounds(
                        "adaptive_max_pool2d_backward: index byte offset overflow".into(),
                    )
                })?;
                let sl = idx_b.get(byte_pos..byte_pos + 4).ok_or_else(|| {
                    FireError::OutOfBounds(
                        "adaptive_max_pool2d_backward: index buffer out of bounds".into(),
                    )
                })?;
                let raw_idx = i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]);
                if raw_idx < 0 || (raw_idx as usize) >= in_plane {
                    return Err(FireError::OutOfBounds(format!(
                        "adaptive_max_pool2d_backward: index {raw_idx} out of bounds for spatial plane {in_plane}"
                    )));
                }
                let gv = read_f64_at(&go_b, dtype, go_off + pos)?;
                acc_plane[raw_idx as usize] += gv;
            }
            for (k, &v) in acc_plane.iter().enumerate() {
                write_f64_at(&mut gx_b, dtype, p * in_plane + k, v)?;
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)
    }
}

// ============================================================================
// 15 Wave 13 Native Launchers on `RocmContext`
// ============================================================================

impl RocmContext {
    // ------------------------------------------------------------------------
    // 1. Conv3d Backward (`conv3d_bwd_{input,weight,bias}_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC 3D convolution backward (`grad_x`, `grad_w`, `Option<grad_bias>`).
    pub fn run_conv3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv3dParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_conv3d_backward";
        let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm_w13(self, &w, OP, "w")?;

        let x_dims = x.shape.dims();
        let w_dims = w.shape.dims();
        let o_dims = out_shape.dims();
        let c_out = o_dims[1];

        let gx_numel = x.shape.checked_numel()?;
        let gw_numel = w.shape.checked_numel()?;
        let es = x.dtype.byte_size();
        let gx = self.alloc_zeroed(checked_bytes(gx_numel, es, OP)?)?;
        let gw = self.alloc_zeroed(checked_bytes(gw_numel, es, OP)?)?;
        let gb = if has_bias {
            Some(self.alloc_zeroed(checked_bytes(c_out, es, OP)?)?)
        } else {
            None
        };

        let mut batch_u = checked_u32(x_dims[0], OP, "batch")?;
        let mut c_in_u = checked_u32(x_dims[1], OP, "c_in")?;
        let mut d_in_u = checked_u32(x_dims[2], OP, "d_in")?;
        let mut h_in_u = checked_u32(x_dims[3], OP, "h_in")?;
        let mut w_in_u = checked_u32(x_dims[4], OP, "w_in")?;
        let mut c_out_u = checked_u32(c_out, OP, "c_out")?;
        let mut k_d_u = checked_u32(w_dims[2], OP, "k_d")?;
        let mut k_h_u = checked_u32(w_dims[3], OP, "k_h")?;
        let mut k_w_u = checked_u32(w_dims[4], OP, "k_w")?;
        let mut d_out_u = checked_u32(o_dims[2], OP, "d_out")?;
        let mut h_out_u = checked_u32(o_dims[3], OP, "h_out")?;
        let mut w_out_u = checked_u32(o_dims[4], OP, "w_out")?;
        let mut st_d_u = checked_u32(params.stride[0], OP, "stride_d")?;
        let mut st_h_u = checked_u32(params.stride[1], OP, "stride_h")?;
        let mut st_w_u = checked_u32(params.stride[2], OP, "stride_w")?;
        let mut pad_d_u = checked_u32(params.padding[0], OP, "pad_d")?;
        let mut pad_h_u = checked_u32(params.padding[1], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(params.padding[2], OP, "pad_w")?;
        let mut dil_d_u = checked_u32(params.dilation[0], OP, "dil_d")?;
        let mut dil_h_u = checked_u32(params.dilation[1], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(params.dilation[2], OP, "dil_w")?;
        let mut grp_u = checked_u32(params.groups, OP, "groups")?;

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut gw_ptr = gw.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;

        if gx_numel > 0 {
            let grid_x = checked_grid_1d(gx_numel, OP)?;
            let mut args: [*mut c_void; 28] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut w_ptr as *mut HipDevicePtr).cast(),
                (&mut gx_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut w_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut d_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_d_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut d_out_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_d_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_d_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_d_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv3d_bwd_input_kernel` in `HIP_WAVE13_CONV3D_BWD_INPUT_SRC`;
            // all buffers belong to `self.pool` and were bounds-verified above.
            unsafe {
                self.launch_cached_kernel(
                    "conv3d_bwd_input_kernel",
                    HIP_WAVE13_CONV3D_BWD_INPUT_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if gw_numel > 0 {
            let grid_w = checked_grid_1d(gw_numel, OP)?;
            let mut args: [*mut c_void; 28] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut gw_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut x_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut d_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_d_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut d_out_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_d_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_d_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_d_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv3d_bwd_weight_kernel` in `HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC`;
            // all buffers belong to `self.pool` and were bounds-verified above.
            unsafe {
                self.launch_cached_kernel(
                    "conv3d_bwd_weight_kernel",
                    HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC,
                    &[],
                    [grid_w, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if let Some(ref gb_buf) = gb {
            if c_out > 0 {
                let mut gb_ptr = gb_buf.device_ptr();
                let mut spatial = checked_u64(
                    o_dims[2]
                        .checked_mul(o_dims[3])
                        .and_then(|v| v.checked_mul(o_dims[4]))
                        .ok_or_else(|| {
                            FireError::InvalidArgument(format!("{OP}: output spatial overflow"))
                        })?,
                    OP,
                    "spatial",
                )?;
                let grid_b = checked_grid_1d(c_out, OP)?;
                let mut args: [*mut c_void; 7] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut gb_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut batch_u as *mut u32).cast(),
                    (&mut c_out_u as *mut u32).cast(),
                    (&mut spatial as *mut u64).cast(),
                    (&mut dtype_code as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `conv3d_bwd_bias_kernel` in `HIP_WAVE13_CONV3D_BWD_BIAS_SRC`.
                unsafe {
                    self.launch_cached_kernel(
                        "conv3d_bwd_bias_kernel",
                        HIP_WAVE13_CONV3D_BWD_BIAS_SRC,
                        &[],
                        [grid_b, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_conv3d_backward(
                go_buf.as_buf(),
                x_buf.as_buf(),
                w_buf.as_buf(),
                &gx,
                &gw,
                gb.as_ref(),
                go_off_sz,
                x_off_sz,
                w_off_sz,
                x_dims,
                w_dims,
                o_dims,
                params,
                x.dtype,
            )?;
        }

        Ok((gx, gw, gb))
    }

    // ------------------------------------------------------------------------
    // 2. ConvTranspose2d Backward (`conv_transpose2d_bwd_{input,weight}_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC 2D transposed convolution backward (`grad_x`, `grad_w`, `Option<grad_bias>`).
    pub fn run_conv_transpose2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose2dParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_conv_transpose2d_backward";
        let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm_w13(self, &w, OP, "w")?;

        let x_dims = x.shape.dims();
        let w_dims = w.shape.dims();
        let o_dims = out_shape.dims();
        let c_out = o_dims[1];

        let gx_numel = x.shape.checked_numel()?;
        let gw_numel = w.shape.checked_numel()?;
        let es = x.dtype.byte_size();
        let gx = self.alloc_zeroed(checked_bytes(gx_numel, es, OP)?)?;
        let gw = self.alloc_zeroed(checked_bytes(gw_numel, es, OP)?)?;
        let gb = if has_bias {
            Some(self.alloc_zeroed(checked_bytes(c_out, es, OP)?)?)
        } else {
            None
        };

        let mut batch_u = checked_u32(x_dims[0], OP, "batch")?;
        let mut c_in_u = checked_u32(x_dims[1], OP, "c_in")?;
        let mut h_in_u = checked_u32(x_dims[2], OP, "h_in")?;
        let mut w_in_u = checked_u32(x_dims[3], OP, "w_in")?;
        let mut c_out_u = checked_u32(c_out, OP, "c_out")?;
        let mut k_h_u = checked_u32(w_dims[2], OP, "k_h")?;
        let mut k_w_u = checked_u32(w_dims[3], OP, "k_w")?;
        let mut h_out_u = checked_u32(o_dims[2], OP, "h_out")?;
        let mut w_out_u = checked_u32(o_dims[3], OP, "w_out")?;
        let mut st_h_u = checked_u32(params.stride[0], OP, "stride_h")?;
        let mut st_w_u = checked_u32(params.stride[1], OP, "stride_w")?;
        let mut pad_h_u = checked_u32(params.padding[0], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(params.padding[1], OP, "pad_w")?;
        let mut dil_h_u = checked_u32(params.dilation[0], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(params.dilation[1], OP, "dil_w")?;
        let mut grp_u = checked_u32(params.groups, OP, "groups")?;

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut gw_ptr = gw.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;

        if gx_numel > 0 {
            let grid_x = checked_grid_1d(gx_numel, OP)?;
            let mut args: [*mut c_void; 22] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut w_ptr as *mut HipDevicePtr).cast(),
                (&mut gx_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut w_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv_transpose2d_bwd_input_kernel`.
            unsafe {
                self.launch_cached_kernel(
                    "conv_transpose2d_bwd_input_kernel",
                    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if gw_numel > 0 {
            let grid_w = checked_grid_1d(gw_numel, OP)?;
            let mut args: [*mut c_void; 22] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut gw_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut x_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv_transpose2d_bwd_weight_kernel`.
            unsafe {
                self.launch_cached_kernel(
                    "conv_transpose2d_bwd_weight_kernel",
                    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
                    &[],
                    [grid_w, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if let Some(ref gb_buf) = gb {
            if c_out > 0 {
                let mut gb_ptr = gb_buf.device_ptr();
                let mut spatial = checked_u64(
                    o_dims[2].checked_mul(o_dims[3]).ok_or_else(|| {
                        FireError::InvalidArgument(format!("{OP}: output spatial overflow"))
                    })?,
                    OP,
                    "spatial",
                )?;
                let grid_b = checked_grid_1d(c_out, OP)?;
                let mut args: [*mut c_void; 7] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut gb_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut batch_u as *mut u32).cast(),
                    (&mut c_out_u as *mut u32).cast(),
                    (&mut spatial as *mut u64).cast(),
                    (&mut dtype_code as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `conv3d_bwd_bias_kernel`.
                unsafe {
                    self.launch_cached_kernel(
                        "conv3d_bwd_bias_kernel",
                        HIP_WAVE13_CONV3D_BWD_BIAS_SRC,
                        &[],
                        [grid_b, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_conv_transpose2d_backward(
                go_buf.as_buf(),
                x_buf.as_buf(),
                w_buf.as_buf(),
                &gx,
                &gw,
                gb.as_ref(),
                go_off_sz,
                x_off_sz,
                w_off_sz,
                x_dims,
                w_dims,
                o_dims,
                params,
                x.dtype,
            )?;
        }

        Ok((gx, gw, gb))
    }

    // ------------------------------------------------------------------------
    // 3. Im2Col Unfold 2D (`im2col_unfold2d_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC 2D sliding-window extraction (`F.unfold` / `im2col`).
    pub fn run_im2col_unfold2d(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_im2col_unfold2d";
        let (out_shape, h_out, w_out) =
            validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let dims = x.shape.dims();
        let (batch, channels, h_in, w_in) = if dims.len() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (1, dims[0], dims[1], dims[2])
        };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, x.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut batch_u = checked_u32(batch, OP, "batch")?;
        let mut ch_u = checked_u32(channels, OP, "channels")?;
        let mut h_in_u = checked_u32(h_in, OP, "h_in")?;
        let mut w_in_u = checked_u32(w_in, OP, "w_in")?;
        let mut k_h_u = checked_u32(kernel_size[0], OP, "k_h")?;
        let mut k_w_u = checked_u32(kernel_size[1], OP, "k_w")?;
        let mut h_out_u = checked_u32(h_out, OP, "h_out")?;
        let mut w_out_u = checked_u32(w_out, OP, "w_out")?;
        let mut st_h_u = checked_u32(stride[0], OP, "stride_h")?;
        let mut st_w_u = checked_u32(stride[1], OP, "stride_w")?;
        let mut pad_h_u = checked_u32(padding[0], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(padding[1], OP, "pad_w")?;
        let mut dil_h_u = checked_u32(dilation[0], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(dilation[1], OP, "dil_w")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 18] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut batch_u as *mut u32).cast(),
            (&mut ch_u as *mut u32).cast(),
            (&mut h_in_u as *mut u32).cast(),
            (&mut w_in_u as *mut u32).cast(),
            (&mut k_h_u as *mut u32).cast(),
            (&mut k_w_u as *mut u32).cast(),
            (&mut h_out_u as *mut u32).cast(),
            (&mut w_out_u as *mut u32).cast(),
            (&mut st_h_u as *mut u32).cast(),
            (&mut st_w_u as *mut u32).cast(),
            (&mut pad_h_u as *mut u32).cast(),
            (&mut pad_w_u as *mut u32).cast(),
            (&mut dil_h_u as *mut u32).cast(),
            (&mut dil_w_u as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `im2col_unfold2d_kernel` in `HIP_WAVE13_IM2COL_UNFOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "im2col_unfold2d_kernel",
                HIP_WAVE13_IM2COL_UNFOLD2D_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_im2col_unfold2d(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                batch,
                channels,
                h_in,
                w_in,
                kernel_size,
                dilation,
                padding,
                stride,
                h_out,
                w_out,
                x.dtype,
            )?;
        }

        Ok((out_shape, out))
    }

    // ------------------------------------------------------------------------
    // 4. Col2Im Fold 2D (`col2im_fold2d_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC 2D sliding-window accumulation (`F.fold` / `col2im`).
    pub fn run_col2im_fold2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_col2im_fold2d";
        let (out_shape, h_blocks, w_blocks) =
            validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (col_buf, col_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let o_dims = out_shape.dims();
        let (batch, channels) = if o_dims.len() == 4 {
            (o_dims[0], o_dims[1])
        } else {
            (1, o_dims[0])
        };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, x.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let mut col_ptr = col_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut col_off = checked_u64(col_off_sz, OP, "col_offset")?;
        let mut batch_u = checked_u32(batch, OP, "batch")?;
        let mut ch_u = checked_u32(channels, OP, "channels")?;
        let mut h_img_u = checked_u32(output_size[0], OP, "h_out_img")?;
        let mut w_img_u = checked_u32(output_size[1], OP, "w_out_img")?;
        let mut k_h_u = checked_u32(kernel_size[0], OP, "k_h")?;
        let mut k_w_u = checked_u32(kernel_size[1], OP, "k_w")?;
        let mut h_blk_u = checked_u32(h_blocks, OP, "h_blocks")?;
        let mut w_blk_u = checked_u32(w_blocks, OP, "w_blocks")?;
        let mut st_h_u = checked_u32(stride[0], OP, "stride_h")?;
        let mut st_w_u = checked_u32(stride[1], OP, "stride_w")?;
        let mut pad_h_u = checked_u32(padding[0], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(padding[1], OP, "pad_w")?;
        let mut dil_h_u = checked_u32(dilation[0], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(dilation[1], OP, "dil_w")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 18] = [
            (&mut col_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut col_off as *mut u64).cast(),
            (&mut batch_u as *mut u32).cast(),
            (&mut ch_u as *mut u32).cast(),
            (&mut h_img_u as *mut u32).cast(),
            (&mut w_img_u as *mut u32).cast(),
            (&mut k_h_u as *mut u32).cast(),
            (&mut k_w_u as *mut u32).cast(),
            (&mut h_blk_u as *mut u32).cast(),
            (&mut w_blk_u as *mut u32).cast(),
            (&mut st_h_u as *mut u32).cast(),
            (&mut st_w_u as *mut u32).cast(),
            (&mut pad_h_u as *mut u32).cast(),
            (&mut pad_w_u as *mut u32).cast(),
            (&mut dil_h_u as *mut u32).cast(),
            (&mut dil_w_u as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `col2im_fold2d_kernel` in `HIP_WAVE13_COL2IM_FOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "col2im_fold2d_kernel",
                HIP_WAVE13_COL2IM_FOLD2D_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_col2im_fold2d(
                col_buf.as_buf(),
                &out,
                col_off_sz,
                batch,
                channels,
                output_size,
                kernel_size,
                dilation,
                padding,
                stride,
                h_blocks,
                w_blocks,
                x.dtype,
            )?;
        }

        Ok((out_shape, out))
    }

    // ------------------------------------------------------------------------
    // 5. Adaptive Avg Pool 2D Backward (`adaptive_avg_pool2d_bwd_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC 2D adaptive average pooling backward.
    pub fn run_adaptive_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_adaptive_avg_pool2d_backward";
        validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
        let mut dtype_code = wave13_float_dtype_code(grad_out.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;

        let in_dims = in_shape.dims();
        let go_dims = grad_out.shape.dims();
        let (planes, h_in, w_in, h_out, w_out) = if in_dims.len() == 4 {
            (
                in_dims[0]
                    .checked_mul(in_dims[1])
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: planes overflow")))?,
                in_dims[2],
                in_dims[3],
                go_dims[2],
                go_dims[3],
            )
        } else {
            (in_dims[0], in_dims[1], in_dims[2], go_dims[1], go_dims[2])
        };

        let in_numel = in_shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(in_numel, grad_out.dtype.byte_size(), OP)?)?;
        if in_numel == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut planes_u = checked_u64(planes, OP, "planes")?;
        let mut h_in_u = checked_u64(h_in, OP, "h_in")?;
        let mut w_in_u = checked_u64(w_in, OP, "w_in")?;
        let mut h_out_u = checked_u64(h_out, OP, "h_out")?;
        let mut w_out_u = checked_u64(w_out, OP, "w_out")?;
        let grid_x = checked_grid_1d(in_numel, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut planes_u as *mut u64).cast(),
            (&mut h_in_u as *mut u64).cast(),
            (&mut w_in_u as *mut u64).cast(),
            (&mut h_out_u as *mut u64).cast(),
            (&mut w_out_u as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `adaptive_avg_pool2d_bwd_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "adaptive_avg_pool2d_bwd_kernel",
                HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_adaptive_avg_pool2d_backward(
                go_buf.as_buf(),
                &gx,
                go_off_sz,
                planes,
                h_in,
                w_in,
                h_out,
                w_out,
                grad_out.dtype,
            )?;
        }

        Ok(gx)
    }

    // ------------------------------------------------------------------------
    // 6. Adaptive Max Pool 2D Backward (`adaptive_max_pool2d_bwd_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC bounds-checked 2D adaptive max pooling backward.
    pub fn run_adaptive_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_adaptive_max_pool2d_backward";
        validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
        let mut dtype_code = wave13_float_dtype_code(grad_out.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (idx_buf, idx_off_sz) = ensure_contiguous_rocm_w13(self, &indices, OP, "indices")?;

        let in_dims = in_shape.dims();
        let go_dims = grad_out.shape.dims();
        let (planes, h_in, w_in, h_out, w_out) = if in_dims.len() == 4 {
            (
                in_dims[0]
                    .checked_mul(in_dims[1])
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: planes overflow")))?,
                in_dims[2],
                in_dims[3],
                go_dims[2],
                go_dims[3],
            )
        } else {
            (in_dims[0], in_dims[1], in_dims[2], go_dims[1], go_dims[2])
        };

        let in_numel = in_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        let in_plane = h_in
            .checked_mul(w_in)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: in_plane overflow")))?;
        let out_plane = h_out
            .checked_mul(w_out)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out_plane overflow")))?;

        let out = self.alloc_zeroed(checked_bytes(in_numel, grad_out.dtype.byte_size(), OP)?)?;
        if in_numel == 0 || out_numel == 0 {
            return Ok(out);
        }

        let err_flag = self.alloc_zeroed(4)?;

        let mut go_ptr = go_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut gx_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_offset")?;
        let mut planes_u = checked_u64(planes, OP, "planes")?;
        let mut in_plane_u = checked_u64(in_plane, OP, "in_plane")?;
        let mut out_plane_u = checked_u64(out_plane, OP, "out_plane")?;
        let grid_in = checked_grid_1d(in_numel, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut idx_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut idx_off as *mut u64).cast(),
            (&mut planes_u as *mut u64).cast(),
            (&mut in_plane_u as *mut u64).cast(),
            (&mut out_plane_u as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches atomic-free gather `adaptive_max_pool2d_bwd_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "adaptive_max_pool2d_bwd_kernel",
                HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
                &[],
                [grid_in, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if read_err_flag_u32(&err_flag)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "adaptive_max_pool2d_backward: index out of bounds for spatial plane {in_plane}"
            )));
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_adaptive_max_pool2d_backward(
                go_buf.as_buf(),
                idx_buf.as_buf(),
                &out,
                go_off_sz,
                idx_off_sz,
                planes,
                out_plane,
                in_plane,
                grad_out.dtype,
            )?;
        }

        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 7–9. Grouped MM, Scaled Grouped MM, & Grouped MM Backward
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_grouped_mm_impl(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        scales: Option<(TensorView<'_>, TensorView<'_>)>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        mode: GroupedMmMode,
        out_shape: Shape,
        out_dtype: DType,
        op: &str,
    ) -> FireResult<(Shape, RocmBuffer)> {
        let mut a_dt = wave13_float_dtype_code(mat_a.dtype)?;
        let mut b_dt = wave13_float_dtype_code(mat_b.dtype)?;
        let mut out_dt = wave13_float_dtype_code(out_dtype)?;

        let (a_buf, a_off_sz) = ensure_contiguous_rocm_w13(self, &mat_a, op, "mat_a")?;
        let (b_buf, b_off_sz) = ensure_contiguous_rocm_w13(self, &mat_b, op, "mat_b")?;

        let (mut mode_code, g_usize, dim_m_sz, dim_k_sz, dim_n_sz) = grouped_mode_params(mode);

        let (offs_buf_opt, offs_off_sz) = match offs {
            Some(ov) => {
                let (ob, oo) = ensure_contiguous_rocm_w13(self, &ov, op, "offs")?;
                let ragged_total = match mode {
                    GroupedMmMode::Ragged2d3d { total_m, .. } => total_m,
                    GroupedMmMode::Ragged3d2d { total_n, .. } => total_n,
                    GroupedMmMode::Ragged2d2d { total_k, .. } => total_k,
                    GroupedMmMode::Batched3d3d { .. } => 0,
                };
                validate_offs_values_rocm(ob.as_buf(), oo, g_usize, ragged_total, op)?;
                (Some(ob), oo)
            }
            None => (None, 0),
        };

        let (
            sa_buf_opt,
            sa_off_sz,
            mut sa_g_s,
            mut sa_a_s,
            mut sa_dt,
            sb_buf_opt,
            sb_off_sz,
            mut sb_g_s,
            mut sb_a_s,
            mut sb_dt,
            mut has_scales,
        ) = if let Some((sa, sb)) = scales {
            let (sab, sao) = ensure_contiguous_rocm_w13(self, &sa, op, "scale_a")?;
            let (sbb, sbo) = ensure_contiguous_rocm_w13(self, &sb, op, "scale_b")?;
            let (sags, saas) = resolve_contig_scale_a_strides(sa.shape, mode)?;
            let (sbgs, sbas) = resolve_contig_scale_b_strides(sb.shape, mode)?;
            (
                Some(sab),
                sao,
                sags,
                saas,
                wave13_float_dtype_code(sa.dtype)?,
                Some(sbb),
                sbo,
                sbgs,
                sbas,
                wave13_float_dtype_code(sb.dtype)?,
                1i32,
            )
        } else {
            (None, 0, 0u64, 0u64, 0i32, None, 0, 0u64, 0u64, 0i32, 0i32)
        };

        let (bias_buf_opt, bias_off_sz, mut bias_g_s, mut bias_n_s, mut bias_dt, mut has_bias) =
            if let Some(bv) = bias {
                let (bb, bo) = ensure_contiguous_rocm_w13(self, &bv, op, "bias")?;
                let (bgs, bns) = resolve_contig_bias_strides(bv.shape, mode)?;
                (
                    Some(bb),
                    bo,
                    bgs,
                    bns,
                    wave13_float_dtype_code(bv.dtype)?,
                    1i32,
                )
            } else {
                (None, 0, 0u64, 0u64, 0i32, 0i32)
            };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, out_dtype.byte_size(), op)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        // Compute offset-adjusted `offs` device pointer if `offs_off_sz > 0`.
        let offs_dense_owned = if let (Some(ref ob), true) = (&offs_buf_opt, offs_off_sz > 0) {
            let bytes = ob.as_buf().read_to_host_bytes()?;
            let start = offs_off_sz.checked_mul(4).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: offs byte offset overflow"))
            })?;
            let end = start
                .checked_add(g_usize.saturating_mul(4))
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs byte end overflow")))?;
            let sl = bytes
                .get(start..end)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs slice out of bounds")))?;
            Some(self.alloc_from_bytes(sl)?)
        } else {
            None
        };

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut offs_ptr = match (&offs_dense_owned, &offs_buf_opt) {
            (Some(owned), _) => owned.device_ptr(),
            (None, Some(ob)) => ob.device_ptr(),
            (None, None) => ptr::null_mut(),
        };
        let mut sa_ptr = sa_buf_opt
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut sb_ptr = sb_buf_opt
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut bias_ptr = bias_buf_opt
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut out_ptr = out.device_ptr();

        let mut a_off = checked_u64(a_off_sz, op, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, op, "b_offset")?;
        let mut sa_off = checked_u64(sa_off_sz, op, "sa_offset")?;
        let mut sb_off = checked_u64(sb_off_sz, op, "sb_offset")?;
        let mut bias_off = checked_u64(bias_off_sz, op, "bias_offset")?;
        let mut g_u = checked_u32(g_usize, op, "num_groups")?;
        let mut dim_m_u = checked_u64(dim_m_sz, op, "dim_m")?;
        let mut dim_k_u = checked_u64(dim_k_sz, op, "dim_k")?;
        let mut dim_n_u = checked_u64(dim_n_sz, op, "dim_n")?;
        let grid_x = checked_grid_1d(out_numel, op)?;

        let mut args: [*mut c_void; 31] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut offs_ptr as *mut HipDevicePtr).cast(),
            (&mut sa_ptr as *mut HipDevicePtr).cast(),
            (&mut sb_ptr as *mut HipDevicePtr).cast(),
            (&mut bias_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut sa_off as *mut u64).cast(),
            (&mut sb_off as *mut u64).cast(),
            (&mut bias_off as *mut u64).cast(),
            (&mut sa_g_s as *mut u64).cast(),
            (&mut sa_a_s as *mut u64).cast(),
            (&mut sb_g_s as *mut u64).cast(),
            (&mut sb_a_s as *mut u64).cast(),
            (&mut bias_g_s as *mut u64).cast(),
            (&mut bias_n_s as *mut u64).cast(),
            (&mut g_u as *mut u32).cast(),
            (&mut dim_m_u as *mut u64).cast(),
            (&mut dim_k_u as *mut u64).cast(),
            (&mut dim_n_u as *mut u64).cast(),
            (&mut mode_code as *mut i32).cast(),
            (&mut has_scales as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut a_dt as *mut i32).cast(),
            (&mut b_dt as *mut i32).cast(),
            (&mut sa_dt as *mut i32).cast(),
            (&mut sb_dt as *mut i32).cast(),
            (&mut bias_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `grouped_mm_kernel` in `HIP_WAVE13_GROUPED_MM_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "grouped_mm_kernel",
                HIP_WAVE13_GROUPED_MM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let ha = rocm_view_to_cpu_storage(mat_a, op, "mat_a")?;
            let hb = rocm_view_to_cpu_storage(mat_b, op, "mat_b")?;
            let ho = offs
                .map(|ov| rocm_view_to_cpu_storage(ov, op, "offs"))
                .transpose()?;
            let hbias = bias
                .map(|bv| rocm_view_to_cpu_storage(bv, op, "bias"))
                .transpose()?;
            let ov = match (offs, ho.as_ref()) {
                (Some(v), Some(b)) => Some(rebind_view(v, b)),
                _ => None,
            };
            let bv = match (bias, hbias.as_ref()) {
                (Some(v), Some(b)) => Some(rebind_view(v, b)),
                _ => None,
            };
            let (_, cpu_out) = if let Some((sa, sb)) = scales {
                let hsa = rocm_view_to_cpu_storage(sa, op, "scale_a")?;
                let hsb = rocm_view_to_cpu_storage(sb, op, "scale_b")?;
                cpu_lt::run_scaled_grouped_mm(
                    cpu_pool(),
                    rebind_view(mat_a, &ha),
                    rebind_view(mat_b, &hb),
                    rebind_view(sa, &hsa),
                    rebind_view(sb, &hsb),
                    ov,
                    bv,
                    Some(out_dtype),
                )?
            } else {
                cpu_lt::run_grouped_mm(
                    cpu_pool(),
                    rebind_view(mat_a, &ha),
                    rebind_view(mat_b, &hb),
                    ov,
                    bv,
                    Some(out_dtype),
                )?
            };
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok((out_shape, out))
    }

    /// Launches native HIPRTC grouped GEMM (`Batched3d3d`, `Ragged2d3d`, `Ragged3d2d`, `Ragged2d2d`).
    pub fn run_grouped_mm(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_dtype: Option<DType>,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_grouped_mm";
        let (mode, out_shape, resolved_out_dtype) =
            validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), bias.as_ref(), out_dtype)?;
        self.run_grouped_mm_impl(
            mat_a,
            mat_b,
            None,
            offs,
            bias,
            mode,
            out_shape,
            resolved_out_dtype,
            OP,
        )
    }

    /// Launches native HIPRTC scaled grouped GEMM (supports FP8/float inputs and per-group/row/col scales).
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
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_scaled_grouped_mm";
        let (mode, out_shape, resolved_out_dtype) = validate_scaled_grouped_mm(
            &mat_a,
            &mat_b,
            &scale_a,
            &scale_b,
            offs.as_ref(),
            bias.as_ref(),
            out_dtype,
        )?;
        self.run_grouped_mm_impl(
            mat_a,
            mat_b,
            Some((scale_a, scale_b)),
            offs,
            bias,
            mode,
            out_shape,
            resolved_out_dtype,
            OP,
        )
    }

    /// Launches native HIPRTC grouped GEMM backward (`(Option<dA>, Option<dB>, Option<dbias>)`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_grouped_mm_backward(
        &self,
        grad_out: TensorView<'_>,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        offs: Option<TensorView<'_>>,
        need_da: bool,
        need_db: bool,
        need_dbias: bool,
    ) -> FireResult<(Option<RocmBuffer>, Option<RocmBuffer>, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_grouped_mm_backward";
        let (mode, expected_out_shape, _) =
            validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), None, Some(grad_out.dtype))?;
        if grad_out.shape != &expected_out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} does not match expected forward output shape {expected_out_shape}",
                grad_out.shape
            )));
        }

        let mut go_dt = wave13_float_dtype_code(grad_out.dtype)?;
        let mut a_dt = wave13_float_dtype_code(mat_a.dtype)?;
        let mut b_dt = wave13_float_dtype_code(mat_b.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (a_buf, a_off_sz) = ensure_contiguous_rocm_w13(self, &mat_a, OP, "mat_a")?;
        let (b_buf, b_off_sz) = ensure_contiguous_rocm_w13(self, &mat_b, OP, "mat_b")?;

        let (mut mode_code, g_usize, dim_m_sz, dim_k_sz, dim_n_sz) = grouped_mode_params(mode);

        let (offs_buf_opt, offs_off_sz) = match offs {
            Some(ov) => {
                let (ob, oo) = ensure_contiguous_rocm_w13(self, &ov, OP, "offs")?;
                let ragged_total = match mode {
                    GroupedMmMode::Ragged2d3d { total_m, .. } => total_m,
                    GroupedMmMode::Ragged3d2d { total_n, .. } => total_n,
                    GroupedMmMode::Ragged2d2d { total_k, .. } => total_k,
                    GroupedMmMode::Batched3d3d { .. } => 0,
                };
                validate_offs_values_rocm(ob.as_buf(), oo, g_usize, ragged_total, OP)?;
                (Some(ob), oo)
            }
            None => (None, 0),
        };

        let offs_dense_owned = if let (Some(ref ob), true) = (&offs_buf_opt, offs_off_sz > 0) {
            let bytes = ob.as_buf().read_to_host_bytes()?;
            let start = offs_off_sz.checked_mul(4).ok_or_else(|| {
                FireError::OutOfBounds(format!("{OP}: offs byte offset overflow"))
            })?;
            let end = start
                .checked_add(g_usize.saturating_mul(4))
                .ok_or_else(|| FireError::OutOfBounds(format!("{OP}: offs byte end overflow")))?;
            let sl = bytes
                .get(start..end)
                .ok_or_else(|| FireError::OutOfBounds(format!("{OP}: offs slice out of bounds")))?;
            Some(self.alloc_from_bytes(sl)?)
        } else {
            None
        };

        let da = if need_da {
            let n = mat_a.shape.checked_numel()?;
            Some(self.alloc_zeroed(checked_bytes(n, mat_a.dtype.byte_size(), OP)?)?)
        } else {
            None
        };
        let db = if need_db {
            let n = mat_b.shape.checked_numel()?;
            Some(self.alloc_zeroed(checked_bytes(n, mat_b.dtype.byte_size(), OP)?)?)
        } else {
            None
        };
        let dbias_shape = grouped_mm_dbias_shape(mode)?;
        let dbias = if need_dbias {
            let n = dbias_shape.checked_numel()?;
            Some(self.alloc_zeroed(checked_bytes(n, grad_out.dtype.byte_size(), OP)?)?)
        } else {
            None
        };

        let mut go_ptr = go_buf.device_ptr();
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut offs_ptr = match (&offs_dense_owned, &offs_buf_opt) {
            (Some(owned), _) => owned.device_ptr(),
            (None, Some(ob)) => ob.device_ptr(),
            (None, None) => ptr::null_mut(),
        };
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut g_u = checked_u32(g_usize, OP, "num_groups")?;
        let mut dim_m_u = checked_u64(dim_m_sz, OP, "dim_m")?;
        let mut dim_k_u = checked_u64(dim_k_sz, OP, "dim_k")?;
        let mut dim_n_u = checked_u64(dim_n_sz, OP, "dim_n")?;

        if let Some(ref da_buf) = da {
            let a_numel = mat_a.shape.checked_numel()?;
            if a_numel > 0 {
                let mut da_ptr = da_buf.device_ptr();
                let grid_a = checked_grid_1d(a_numel, OP)?;
                let mut args: [*mut c_void; 14] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut b_ptr as *mut HipDevicePtr).cast(),
                    (&mut offs_ptr as *mut HipDevicePtr).cast(),
                    (&mut da_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut b_off as *mut u64).cast(),
                    (&mut g_u as *mut u32).cast(),
                    (&mut dim_m_u as *mut u64).cast(),
                    (&mut dim_k_u as *mut u64).cast(),
                    (&mut dim_n_u as *mut u64).cast(),
                    (&mut mode_code as *mut i32).cast(),
                    (&mut go_dt as *mut i32).cast(),
                    (&mut b_dt as *mut i32).cast(),
                    (&mut a_dt as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `grouped_mm_bwd_a_kernel`.
                unsafe {
                    self.launch_cached_kernel(
                        "grouped_mm_bwd_a_kernel",
                        HIP_WAVE13_GROUPED_MM_SRC,
                        &[],
                        [grid_a, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if let Some(ref db_buf) = db {
            let b_numel = mat_b.shape.checked_numel()?;
            if b_numel > 0 {
                let mut db_ptr = db_buf.device_ptr();
                let grid_b = checked_grid_1d(b_numel, OP)?;
                let mut args: [*mut c_void; 14] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut a_ptr as *mut HipDevicePtr).cast(),
                    (&mut offs_ptr as *mut HipDevicePtr).cast(),
                    (&mut db_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut a_off as *mut u64).cast(),
                    (&mut g_u as *mut u32).cast(),
                    (&mut dim_m_u as *mut u64).cast(),
                    (&mut dim_k_u as *mut u64).cast(),
                    (&mut dim_n_u as *mut u64).cast(),
                    (&mut mode_code as *mut i32).cast(),
                    (&mut go_dt as *mut i32).cast(),
                    (&mut a_dt as *mut i32).cast(),
                    (&mut b_dt as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `grouped_mm_bwd_b_kernel`.
                unsafe {
                    self.launch_cached_kernel(
                        "grouped_mm_bwd_b_kernel",
                        HIP_WAVE13_GROUPED_MM_SRC,
                        &[],
                        [grid_b, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if let Some(ref dbias_buf) = dbias {
            let db_numel = dbias_shape.checked_numel()?;
            if db_numel > 0 {
                let mut dbias_ptr = dbias_buf.device_ptr();
                let grid_bias = checked_grid_1d(db_numel, OP)?;
                let mut args: [*mut c_void; 9] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut offs_ptr as *mut HipDevicePtr).cast(),
                    (&mut dbias_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut g_u as *mut u32).cast(),
                    (&mut dim_m_u as *mut u64).cast(),
                    (&mut dim_n_u as *mut u64).cast(),
                    (&mut mode_code as *mut i32).cast(),
                    (&mut go_dt as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `grouped_mm_bwd_bias_kernel`.
                unsafe {
                    self.launch_cached_kernel(
                        "grouped_mm_bwd_bias_kernel",
                        HIP_WAVE13_GROUPED_MM_SRC,
                        &[],
                        [grid_bias, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let ha = rocm_view_to_cpu_storage(mat_a, OP, "mat_a")?;
            let hb = rocm_view_to_cpu_storage(mat_b, OP, "mat_b")?;
            let ho = offs
                .map(|ov| rocm_view_to_cpu_storage(ov, OP, "offs"))
                .transpose()?;
            let ov = match (offs, ho.as_ref()) {
                (Some(v), Some(b)) => Some(rebind_view(v, b)),
                _ => None,
            };
            let (cda, cdb, cdbias) = cpu_lt::run_grouped_mm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(mat_a, &ha),
                rebind_view(mat_b, &hb),
                ov,
                need_da,
                need_db,
                need_dbias,
            )?;
            if let (Some(dst), Some(src)) = (&da, &cda) {
                dst.write_from_host_bytes(src.as_slice())?;
            }
            if let (Some(dst), Some(src)) = (&db, &cdb) {
                dst.write_from_host_bytes(src.as_slice())?;
            }
            if let (Some(dst), Some(src)) = (&dbias, &cdbias) {
                dst.write_from_host_bytes(src.as_slice())?;
            }
        }

        Ok((da, db, dbias))
    }

    // ------------------------------------------------------------------------
    // 10. N-D Kronecker Product (`kron_nd_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC N-D Kronecker product across all 17 Fire dtypes.
    pub fn run_kron(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_dtype: DType,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_kron";
        let out_shape = validate_kron(&a, &b, out_dtype)?;
        let a_buf = require_rocm_view(self, &a, OP, "a")?;
        let b_buf = require_rocm_view(self, &b, OP, "b")?;

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, out_dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let rank = out_shape.rank();
        let a_dims = a.shape.dims();
        let b_dims = b.shape.dims();
        let a_strides = a.strides.as_slice();
        let b_strides = b.strides.as_slice();
        let a_pad = rank.saturating_sub(a_dims.len());
        let b_pad = rank.saturating_sub(b_dims.len());

        let mut meta = Vec::with_capacity(rank.saturating_mul(4).max(1));
        for d in 0..rank {
            meta.push(out_shape.dims()[d] as u64);
        }
        for d in 0..rank {
            let bd = if d < b_pad { 1 } else { b_dims[d - b_pad] };
            meta.push(bd as u64);
        }
        for d in 0..rank {
            let as_d = if d < a_pad { 0 } else { a_strides[d - a_pad] };
            meta.push(as_d as u64);
        }
        for d in 0..rank {
            let bs_d = if d < b_pad { 0 } else { b_strides[d - b_pad] };
            meta.push(bs_d as u64);
        }
        if meta.is_empty() {
            meta.push(0);
        }
        let meta_buf = self.alloc_from_bytes(&pack_u64_le(&meta))?;

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut a_off = checked_u64(a.offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b.offset, OP, "b_offset")?;
        let mut total_u = checked_u64(out_numel, OP, "total")?;
        let mut rank_u = checked_u32(rank, OP, "rank")?;
        let mut a_dt = wave13_dtype17_code(a.dtype);
        let mut b_dt = wave13_dtype17_code(b.dtype);
        let mut out_dt = wave13_dtype17_code(out_dtype);
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 11] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut total_u as *mut u64).cast(),
            (&mut rank_u as *mut u32).cast(),
            (&mut a_dt as *mut i32).cast(),
            (&mut b_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `kron_nd_kernel` in `HIP_WAVE13_KRON_ND_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "kron_nd_kernel",
                HIP_WAVE13_KRON_ND_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let ha = rocm_view_to_cpu_storage(a, OP, "a")?;
            let hb = rocm_view_to_cpu_storage(b, OP, "b")?;
            let (_, cpu_out) = cpu_lt::run_kron(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_dtype,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok((out_shape, out))
    }

    // ------------------------------------------------------------------------
    // 11–12. Renorm Lp Forward & Backward (`renorm_lp_kernel`, `renorm_lp_bwd_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC `renorm(x, p, dim, maxnorm)` matching PyTorch's `eps = 1e-7`.
    pub fn run_renorm(
        &self,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_renorm";
        validate_renorm(&x, p, dim, maxnorm)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (outer, dim_size, inner) = axis_layout(x.shape, dim)?;

        let numel = x.shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 || dim_size == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u = checked_u64(outer, OP, "outer")?;
        let mut dim_u = checked_u64(dim_size, OP, "dim_size")?;
        let mut inner_u = checked_u64(inner, OP, "inner")?;
        let mut p_val = p;
        let mut p_is_inf = i32::from(p.is_infinite());
        let mut maxnorm_val = maxnorm;
        let grid_x = checked_grid_1d(dim_size, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u as *mut u64).cast(),
            (&mut dim_u as *mut u64).cast(),
            (&mut inner_u as *mut u64).cast(),
            (&mut p_val as *mut f64).cast(),
            (&mut p_is_inf as *mut i32).cast(),
            (&mut maxnorm_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `renorm_lp_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_renorm(cpu_pool(), rebind_view(x, &hx), p, dim, maxnorm)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Launches native HIPRTC analytical VJP for `renorm(x, p, dim, maxnorm)`.
    pub fn run_renorm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_renorm_backward";
        validate_renorm(&x, p, dim, maxnorm)?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} does not match x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out dtype {} does not match x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (outer, dim_size, inner) = axis_layout(x.shape, dim)?;

        let numel = x.shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 || dim_size == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u = checked_u64(outer, OP, "outer")?;
        let mut dim_u = checked_u64(dim_size, OP, "dim_size")?;
        let mut inner_u = checked_u64(inner, OP, "inner")?;
        let mut p_val = p;
        let mut p_is_inf = i32::from(p.is_infinite());
        let mut maxnorm_val = maxnorm;
        let grid_x = checked_grid_1d(dim_size, OP)?;

        let mut args: [*mut c_void; 12] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u as *mut u64).cast(),
            (&mut dim_u as *mut u64).cast(),
            (&mut inner_u as *mut u64).cast(),
            (&mut p_val as *mut f64).cast(),
            (&mut p_is_inf as *mut i32).cast(),
            (&mut maxnorm_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `renorm_lp_bwd_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_bwd_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_renorm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                p,
                dim,
                maxnorm,
            )?;
            gx.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(gx)
    }

    // ------------------------------------------------------------------------
    // 13–14. Hardshrink Forward & Backward (`hardshrink_{fwd,bwd}_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC `hardshrink(x, lambd)`.
    pub fn run_hardshrink(&self, x: TensorView<'_>, lambd: f64) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_hardshrink";
        validate_hardshrink(&x, lambd)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut n_u = checked_u64(numel, OP, "n")?;
        let mut lambd_val = lambd;
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 6] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut n_u as *mut u64).cast(),
            (&mut lambd_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `hardshrink_fwd_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_fwd_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_hardshrink(cpu_pool(), rebind_view(x, &hx), lambd)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Launches native HIPRTC `hardshrink_backward(grad_out, x, lambd)`.
    pub fn run_hardshrink_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lambd: f64,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_hardshrink_backward";
        validate_hardshrink(&x, lambd)?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} does not match x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out dtype {} does not match x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(numel, x.dtype.byte_size(), OP)?)?;
        if numel == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut n_u = checked_u64(numel, OP, "n")?;
        let mut lambd_val = lambd;
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut n_u as *mut u64).cast(),
            (&mut lambd_val as *mut f64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `hardshrink_bwd_kernel` in `HIP_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_bwd_kernel",
                HIP_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let hx = rocm_view_to_cpu_storage(x, OP, "x")?;
            let cpu_out = cpu_lt::run_hardshrink_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                lambd,
            )?;
            gx.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(gx)
    }

    // ------------------------------------------------------------------------
    // 15. Unfold 1D View Backward (`unfold1d_view_bwd_kernel`)
    // ------------------------------------------------------------------------

    /// Launches native HIPRTC backward for `Tensor.unfold(dim, size, step)` (float & complex).
    pub fn run_unfold1d_view_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_unfold1d_view_backward";
        let (outer, dim_len, inner, num_windows) =
            validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
        let mut dtype_code = match grad_out.dtype {
            DType::Complex64 => 6,
            DType::Complex128 => 7,
            other => wave13_float_dtype_code(other)?,
        };
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;

        let in_numel = in_shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(in_numel, grad_out.dtype.byte_size(), OP)?)?;
        if in_numel == 0 || num_windows == 0 || size == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut outer_u = checked_u64(outer, OP, "outer")?;
        let mut dim_len_u = checked_u64(dim_len, OP, "dim_len")?;
        let mut inner_u = checked_u64(inner, OP, "inner")?;
        let mut nwin_u = checked_u64(num_windows, OP, "num_windows")?;
        let mut size_u = checked_u64(size, OP, "win_size")?;
        let mut step_u = checked_u64(step, OP, "step")?;
        let grid_x = checked_grid_1d(in_numel, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut outer_u as *mut u64).cast(),
            (&mut dim_len_u as *mut u64).cast(),
            (&mut inner_u as *mut u64).cast(),
            (&mut nwin_u as *mut u64).cast(),
            (&mut size_u as *mut u64).cast(),
            (&mut step_u as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `unfold1d_view_bwd_kernel` in `HIP_WAVE13_COL2IM_FOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "unfold1d_view_bwd_kernel",
                HIP_WAVE13_COL2IM_FOLD2D_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            let hgo = rocm_view_to_cpu_storage(grad_out, OP, "grad_out")?;
            let cpu_out = cpu_lt::run_unfold1d_view_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                dim,
                size,
                step,
            )?;
            gx.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(gx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution_stats;
    use crate::rocm::ops_dispatch::new_mock_rocm_context;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn read_f32s(buf: &RocmBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("read_to_host_bytes");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    fn read_i16s(buf: &RocmBuffer) -> Vec<i16> {
        let bytes = buf.read_to_host_bytes().expect("read_to_host_bytes");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(i16::from_le_bytes)
            .collect()
    }

    fn make_view<'a>(
        storage: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf: storage,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn mock_rocm_wave13_vision_pool_and_longtail_zero_fallback() {
        let ctx = new_mock_rocm_context(913).expect("mock rocm ctx");
        let before = execution_stats();

        // 1. Conv3d backward
        let sx = Shape::new(&[1, 1, 2, 2, 2]);
        let stx = Strides::contiguous(&sx);
        let sw = Shape::new(&[1, 1, 2, 2, 2]);
        let stw = Strides::contiguous(&sw);
        let sgo = Shape::new(&[1, 1, 1, 1, 1]);
        let stgo = Strides::contiguous(&sgo);
        let bx = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
                .expect("x"),
        );
        let bw = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("w"));
        let bgo = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[2.0])).expect("go"));
        let (gx, gw, gb) = ctx
            .run_conv3d_backward(
                make_view(&bgo, &sgo, &stgo, DType::F32),
                make_view(&bx, &sx, &stx, DType::F32),
                make_view(&bw, &sw, &stw, DType::F32),
                true,
                Conv3dParams {
                    stride: [1, 1, 1],
                    padding: [0, 0, 0],
                    dilation: [1, 1, 1],
                    groups: 1,
                },
            )
            .expect("conv3d_bwd");
        assert_eq!(read_f32s(&gx), vec![2.0; 8]);
        assert_eq!(
            read_f32s(&gw),
            vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
        );
        assert_eq!(read_f32s(&gb.expect("gb")), vec![2.0]);

        // 2. ConvTranspose2d backward
        let sct_x = Shape::new(&[1, 1, 1, 1]);
        let stct_x = Strides::contiguous(&sct_x);
        let sct_w = Shape::new(&[1, 1, 2, 2]);
        let stct_w = Strides::contiguous(&sct_w);
        let sct_go = Shape::new(&[1, 1, 2, 2]);
        let stct_go = Strides::contiguous(&sct_go);
        let bct_x = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[3.0])).expect("ctx"));
        let bct_w = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("ctw"),
        );
        let bct_go = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
                .expect("ctgo"),
        );
        let (ct_gx, ct_gw, ct_gb) = ctx
            .run_conv_transpose2d_backward(
                make_view(&bct_go, &sct_go, &stct_go, DType::F32),
                make_view(&bct_x, &sct_x, &stct_x, DType::F32),
                make_view(&bct_w, &sct_w, &stct_w, DType::F32),
                true,
                ConvTranspose2dParams {
                    stride: [1, 1],
                    padding: [0, 0],
                    output_padding: [0, 0],
                    dilation: [1, 1],
                    groups: 1,
                },
            )
            .expect("conv_transpose2d_bwd");
        assert_eq!(read_f32s(&ct_gx), vec![10.0]);
        assert_eq!(read_f32s(&ct_gw), vec![3.0; 4]);
        assert_eq!(read_f32s(&ct_gb.expect("ct_gb")), vec![4.0]);

        // 3 & 4. Im2Col Unfold2D + Col2Im Fold2D
        let simg = Shape::new(&[1, 1, 3, 3]);
        let stimg = Strides::contiguous(&simg);
        let bimg = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
                .expect("img"),
        );
        let (u_shape, u_buf) = ctx
            .run_im2col_unfold2d(
                make_view(&bimg, &simg, &stimg, DType::F32),
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("unfold2d");
        assert_eq!(u_shape, Shape::new(&[1, 4, 4]));
        let u_st = Strides::contiguous(&u_shape);
        let u_stor = StorageBuffer::Rocm(u_buf);
        let (f_shape, f_buf) = ctx
            .run_col2im_fold2d(
                make_view(&u_stor, &u_shape, &u_st, DType::F32),
                [3, 3],
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("fold2d");
        assert_eq!(f_shape, simg);
        // Center pixel appears in 4 windows (5*4=20), edges in 2, corners in 1.
        assert_eq!(
            read_f32s(&f_buf),
            vec![1.0, 4.0, 3.0, 8.0, 20.0, 12.0, 7.0, 16.0, 9.0]
        );

        // 5 & 6. Adaptive avg/max pool2d backward
        let sp_in = Shape::new(&[1, 1, 2, 2]);
        let sp_go = Shape::new(&[1, 1, 1, 1]);
        let stp_go = Strides::contiguous(&sp_go);
        let bp_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[4.0])).expect("pgo"));
        let bp_idx = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[3])).expect("pidx"));
        let avg_gx = ctx
            .run_adaptive_avg_pool2d_backward(
                make_view(&bp_go, &sp_go, &stp_go, DType::F32),
                &sp_in,
            )
            .expect("avg_bwd");
        assert_eq!(read_f32s(&avg_gx), vec![1.0, 1.0, 1.0, 1.0]);
        let max_gx = ctx
            .run_adaptive_max_pool2d_backward(
                make_view(&bp_go, &sp_go, &stp_go, DType::F32),
                make_view(&bp_idx, &sp_go, &stp_go, DType::I32),
                &sp_in,
            )
            .expect("max_bwd");
        assert_eq!(read_f32s(&max_gx), vec![0.0, 0.0, 0.0, 4.0]);

        // 7–9. Grouped MM (ragged 2D x 3D) + backward
        let sa = Shape::new(&[3, 2]);
        let sta = Strides::contiguous(&sa);
        let sb = Shape::new(&[2, 2, 2]);
        let stb = Strides::contiguous(&sb);
        let soffs = Shape::new(&[2]);
        let stoffs = Strides::contiguous(&soffs);
        let sbias = Shape::new(&[2, 2]);
        let stbias = Strides::contiguous(&sbias);
        let ba = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
                .expect("a"),
        );
        let bb = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
                .expect("b"),
        );
        let boffs = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[1, 3])).expect("offs"));
        let bbias = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[0.5, -0.5, 1.0, -1.0]))
                .expect("bias"),
        );
        let (gm_shape, gm_out) = ctx
            .run_grouped_mm(
                make_view(&ba, &sa, &sta, DType::F32),
                make_view(&bb, &sb, &stb, DType::F32),
                Some(make_view(&boffs, &soffs, &stoffs, DType::I32)),
                Some(make_view(&bbias, &sbias, &stbias, DType::F32)),
                None,
            )
            .expect("grouped_mm");
        assert_eq!(gm_shape, Shape::new(&[3, 2]));
        assert_eq!(read_f32s(&gm_out), vec![1.5, 1.5, 7.0, 7.0, 11.0, 11.0]);
        let bgo_gm =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("go_gm"));
        let stgm = Strides::contiguous(&gm_shape);
        let (da, db, dbias) = ctx
            .run_grouped_mm_backward(
                make_view(&bgo_gm, &gm_shape, &stgm, DType::F32),
                make_view(&ba, &sa, &sta, DType::F32),
                make_view(&bb, &sb, &stb, DType::F32),
                Some(make_view(&boffs, &soffs, &stoffs, DType::I32)),
                true,
                true,
                true,
            )
            .expect("grouped_mm_bwd");
        assert_eq!(
            read_f32s(&da.expect("da")),
            vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
        );
        assert_eq!(
            read_f32s(&db.expect("db")),
            vec![1.0, 1.0, 2.0, 2.0, 8.0, 8.0, 10.0, 10.0]
        );
        assert_eq!(read_f32s(&dbias.expect("dbias")), vec![1.0, 1.0, 2.0, 2.0]);

        // 10. Kron (I16)
        let sk = Shape::new(&[2]);
        let stk = Strides::contiguous(&sk);
        let bka = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i16_bytes(&[2, -3])).expect("ka"));
        let bkb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i16_bytes(&[4, 5])).expect("kb"));
        let (k_shape, k_out) = ctx
            .run_kron(
                make_view(&bka, &sk, &stk, DType::I16),
                make_view(&bkb, &sk, &stk, DType::I16),
                DType::I16,
            )
            .expect("kron");
        assert_eq!(k_shape, Shape::new(&[4]));
        assert_eq!(read_i16s(&k_out), vec![8, 10, -12, -15]);

        // 11–14. Renorm + Hardshrink (fwd + bwd)
        let sr = Shape::new(&[2, 2]);
        let str_ = Strides::contiguous(&sr);
        let br = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[3.0, 4.0, 0.25, -0.5]))
                .expect("r"),
        );
        let ren = ctx
            .run_renorm(make_view(&br, &sr, &str_, DType::F32), 2.0, 0, 2.5)
            .expect("renorm");
        let ren_v = read_f32s(&ren);
        assert!((ren_v[0] - 1.5).abs() < 1e-4);
        assert!((ren_v[1] - 2.0).abs() < 1e-4);
        assert!((ren_v[2] - 0.25).abs() < 1e-6);

        let hs = ctx
            .run_hardshrink(make_view(&br, &sr, &str_, DType::F32), 0.5)
            .expect("hardshrink");
        assert_eq!(read_f32s(&hs), vec![3.0, 4.0, 0.0, 0.0]);
        let hs_go = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("hgo"),
        );
        let hs_gx = ctx
            .run_hardshrink_backward(
                make_view(&hs_go, &sr, &str_, DType::F32),
                make_view(&br, &sr, &str_, DType::F32),
                0.5,
            )
            .expect("hardshrink_bwd");
        assert_eq!(read_f32s(&hs_gx), vec![1.0, 2.0, 0.0, 0.0]);

        // 15. Unfold1d view backward
        let su_in = Shape::new(&[5]);
        let su_go = Shape::new(&[3, 3]);
        let stu_go = Strides::contiguous(&su_go);
        let bu_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 9])).expect("ugo"));
        let u1d_gx = ctx
            .run_unfold1d_view_backward(
                make_view(&bu_go, &su_go, &stu_go, DType::F32),
                &su_in,
                0,
                3,
                1,
            )
            .expect("unfold1d_bwd");
        assert_eq!(read_f32s(&u1d_gx), vec![1.0, 2.0, 3.0, 2.0, 1.0]);

        let after = execution_stats();
        assert_eq!(
            after.cpu_fallback_ops, before.cpu_fallback_ops,
            "Wave 13 ROCm native launchers must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn r13_03_scale_b_ragged2d2d_and_adaptive_max_pool_fp64_regression() {
        // 1. Lockstep A13-07/A13-02: Ragged2d2d 1D scale_b prefers PerAxis (n) before PerGroup (g)
        let mode_eq = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 3,
            n: 3,
        };
        assert_eq!(
            resolve_contig_scale_b_strides(&Shape::new(&[3]), mode_eq).expect("g==n"),
            (0, 1),
            "Ragged2d2d 1D scale_b when n == g must select PerAxis (0, 1)"
        );
        let mode_diff = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 2,
            n: 3,
        };
        assert_eq!(
            resolve_contig_scale_b_strides(&Shape::new(&[3]), mode_diff).expect("n"),
            (0, 1)
        );
        assert_eq!(
            resolve_contig_scale_b_strides(&Shape::new(&[2]), mode_diff).expect("g"),
            (1, 0)
        );

        // 2. MAJOR-7: adaptive_max_pool2d_backward preserves FP64 range (> f32::MAX) and precision
        let ctx = new_mock_rocm_context(929).expect("mock rocm ctx");
        let sp_in = Shape::new(&[1, 1, 1, 2]);
        let sp_go = Shape::new(&[1, 1, 1, 2]);
        let stp_go = Strides::contiguous(&sp_go);
        let vals_f64 = [1.0e200f64, 1.0e200f64];
        let go_bytes: Vec<u8> = vals_f64.iter().flat_map(|v| v.to_le_bytes()).collect();
        let bp_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&go_bytes).expect("f64 go"));
        let bp_idx = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[1, 1])).expect("idx"));
        let max_gx = ctx
            .run_adaptive_max_pool2d_backward(
                make_view(&bp_go, &sp_go, &stp_go, DType::F64),
                make_view(&bp_idx, &sp_go, &stp_go, DType::I32),
                &sp_in,
            )
            .expect("f64 adaptive_max_pool2d_backward");
        let got: Vec<f64> = max_gx
            .read_to_host_bytes()
            .expect("d2h f64")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        assert_eq!(got, vec![0.0, 2.0e200]);
    }

    #[test]
    fn ragged2d2d_2d_scale_a_resolves_per_axis_before_per_group() {
        let mode_eq = GroupedMmMode::Ragged2d2d {
            m: 3,
            total_k: 4,
            g: 3,
            n: 2,
        };
        assert_eq!(
            resolve_contig_scale_a_strides(&Shape::new(&[3, 1]), mode_eq),
            Ok((0, 1)),
            "Ragged2d2d 2D [m, 1] scale_a when m == g must resolve to PerAxis (0, 1)"
        );

        let mode_diff = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 3,
            n: 2,
        };
        assert_eq!(
            resolve_contig_scale_a_strides(&Shape::new(&[3, 1]), mode_diff),
            Ok((1, 0)),
            "Ragged2d2d 2D [g, 1] scale_a when g != m resolves to PerGroupAxis (1, 0)"
        );
    }
}
