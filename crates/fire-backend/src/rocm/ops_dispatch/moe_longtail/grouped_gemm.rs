//! ROCm runtime dispatch for MoE grouped matmul (forward, scaled, and backward).

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm_w13,
    is_mock_rocm, RocmBufRef, BLOCK_1D,
};
use super::rocm_view_to_cpu_storage;
use crate::cpu::longtail_ops::{
    self as cpu_lt, grouped_mm_dbias_shape, validate_grouped_mm, validate_scaled_grouped_mm,
    GroupedMmMode,
};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels_moe_dtype17::HIP_WAVE13_GROUPED_MM_SRC;
use crate::rocm::kernels_spatial_bwd::wave13_float_dtype_code;
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{cpu_pool, rebind_view, TensorView};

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
pub(super) fn resolve_contig_scale_a_strides(
    shape: &Shape,
    mode: GroupedMmMode,
) -> FireResult<(u64, u64)> {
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

pub(super) fn resolve_contig_scale_b_strides(
    shape: &Shape,
    mode: GroupedMmMode,
) -> FireResult<(u64, u64)> {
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

impl RocmContext {
    // 7–9. Grouped MM, Scaled Grouped MM, & Grouped MM Backward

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
}
