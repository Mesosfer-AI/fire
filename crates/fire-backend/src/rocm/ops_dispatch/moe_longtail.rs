//! ROCm runtime dispatch for MoE grouped matmul (fwd/scaled/bwd), Kronecker product,
//! Lp renorm (fwd/bwd), hardshrink (fwd/bwd), and 1D unfold view backward.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm_w13,
    is_mock_rocm, pack_u64_slice_bytes as pack_u64_le, require_rocm_view_w13 as require_rocm_view,
    RocmBufRef, BLOCK_1D,
};
use crate::cpu::longtail_ops::{
    self as cpu_lt, grouped_mm_dbias_shape, validate_grouped_mm, validate_hardshrink,
    validate_kron, validate_renorm, validate_scaled_grouped_mm, validate_unfold1d_view_backward,
    GroupedMmMode,
};
use crate::dispatch_surface::axis_layout;
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels_moe_dtype17::{
    wave13_dtype17_code, HIP_WAVE13_GROUPED_MM_SRC, HIP_WAVE13_KRON_ND_SRC,
    HIP_WAVE13_RENORM_LP_SRC,
};
use crate::rocm::kernels_spatial_bwd::{wave13_float_dtype_code, HIP_WAVE13_COL2IM_FOLD2D_SRC};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{cpu_pool, rebind_view, StorageBuffer, TensorView};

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

    // 10. N-D Kronecker Product (`kron_nd_kernel`)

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

    // 11–12. Renorm Lp Forward & Backward (`renorm_lp_kernel`, `renorm_lp_bwd_kernel`)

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

    // 13–14. Hardshrink Forward & Backward (`hardshrink_{fwd,bwd}_kernel`)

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

    // 15. Unfold 1D View Backward (`unfold1d_view_bwd_kernel`)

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
    use crate::cpu::spatial_ext::{Conv3dParams, ConvTranspose2dParams};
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
