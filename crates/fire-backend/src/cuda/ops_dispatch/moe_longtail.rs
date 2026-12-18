//! MoE grouped GEMM (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`) and long-tail
//! (`kron`, `renorm`, `hardshrink`, `unfold1d_view_backward`) CUDA dispatchers plus unit tests.

use fire_types::{DType, FireError, FireResult, Shape};

use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, cuda_view_to_cpu,
    grid_1d_strided as grid_1d, is_mock_cuda, u64_slice_to_le_bytes, validate_strided_cuda_bounds,
    BLOCK_1D,
};
use crate::cpu::longtail_ops::{
    self, grouped_mm_dbias_shape, validate_grouped_mm, validate_hardshrink, validate_kron,
    validate_renorm, validate_scaled_grouped_mm, validate_unfold1d_view_backward, GroupedMmMode,
};
use crate::cpu::read_i32_at;
use crate::cuda::kernels_moe_dtype17::{
    cuda_wave13_dtype17_code, cuda_wave13_float_dtype_code, CUDA_WAVE13_GROUPED_MM_SRC,
    CUDA_WAVE13_KRON_ND_SRC, CUDA_WAVE13_RENORM_LP_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_surface::axis_layout;
use crate::{cpu_pool, rebind_view, TensorView};

fn validate_cuda_offs(
    buf: &CudaBuffer,
    offset: usize,
    expected_groups: usize,
    total_dim: usize,
    op: &str,
) -> FireResult<()> {
    let bytes = buf.read_to_host_bytes()?;
    let mut prev = 0usize;
    for g in 0..expected_groups {
        let elem_idx = offset
            .checked_add(g)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: offs index overflow")))?;
        let raw = read_i32_at(&bytes, elem_idx)?;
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
        prev = end;
    }
    Ok(())
}

/// Encoded bias layout descriptors matching `grouped_mm_kernel` parameters
/// `(mode: 0=None, 1=BroadcastGn, 2=PerColTotalN, 3=PerGroupScalar; g_stride; n_stride)`.
fn encode_bias_layout_for_kernel(
    bias: Option<&TensorView<'_>>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<(u32, u64, u64)> {
    let Some(bv) = bias else {
        return Ok((0, 0, 0));
    };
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
                checked_u64(es[0], op, "bias_g_stride")?,
                checked_u64(es[1], op, "bias_n_stride")?,
            ))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            let dims = bv.shape.dims();
            let s = bv.strides.as_slice();
            if dims.len() == 2 && dims[0] == g && dims[1] == 1 {
                return Ok((3, checked_u64(s[0], op, "bias_g_stride")?, 0));
            }
            if dims.len() == 2 && dims[0] == 1 && (dims[1] == total_n || dims[1] == 1) {
                let ns = if dims[1] == 1 { 0 } else { s[1] };
                return Ok((2, 0, checked_u64(ns, op, "bias_n_stride")?));
            }
            let target = Shape::try_new(&[total_n])?;
            let expanded = bv.strides.expand(bv.shape, &target).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: bias shape {} is not broadcastable to [{total_n}] or [{g}, 1]",
                    bv.shape
                ))
            })?;
            Ok((
                2,
                0,
                checked_u64(expanded.as_slice()[0], op, "bias_n_stride")?,
            ))
        }
    }
}

/// Encoded scale layout descriptor matching `grouped_mm_kernel` parameters
/// `(mode: 0=None, 1=Scalar, 2=PerGroup, 3=PerAxis, 4=PerGroupAxis; g_stride; axis_stride)`.
fn encode_scale_a_layout_for_kernel(
    scale: &TensorView<'_>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<(u32, u64, u64)> {
    let dims = scale.shape.dims();
    let s = scale.strides.as_slice();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok((1, 0, 0));
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, m, .. } | GroupedMmMode::Ragged3d2d { g, m, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok((2, checked_u64(s[0], op, "sa_gs")?, 0));
                }
                if dims[0] == m {
                    return Ok((3, 0, checked_u64(s[0], op, "sa_as")?));
                }
            } else if (dims.len() == 2 || (dims.len() == 3 && dims[2] == 1))
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { s[0] };
                let a_s = if dims[1] == 1 { 0 } else { s[1] };
                return Ok((
                    4,
                    checked_u64(gs, op, "sa_gs")?,
                    checked_u64(a_s, op, "sa_as")?,
                ));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with groups={g}, rows={m}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d3d { total_m, g, .. } => {
            if dims.len() == 1 || (dims.len() == 2 && dims[1] == 1) {
                if dims[0] == total_m {
                    return Ok((3, 0, checked_u64(s[0], op, "sa_as")?));
                }
                if dims[0] == g {
                    return Ok((2, checked_u64(s[0], op, "sa_gs")?, 0));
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
                    return Ok((3, 0, checked_u64(s[0], op, "sa_as")?));
                }
                if dims[0] == g {
                    return Ok((2, checked_u64(s[0], op, "sa_gs")?, 0));
                }
            } else if dims.len() == 2 {
                if dims[0] == m && dims[1] == 1 {
                    return Ok((3, 0, checked_u64(s[0], op, "sa_as")?));
                }
                if (dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1) {
                    let gs = if dims[0] == 1 { 0 } else { s[0] };
                    let a_s = if dims[1] == 1 { 0 } else { s[1] };
                    return Ok((
                        4,
                        checked_u64(gs, op, "sa_gs")?,
                        checked_u64(a_s, op, "sa_as")?,
                    ));
                }
            } else if dims.len() == 3
                && dims[2] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == m || dims[1] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { s[0] };
                let a_s = if dims[1] == 1 { 0 } else { s[1] };
                return Ok((
                    4,
                    checked_u64(gs, op, "sa_gs")?,
                    checked_u64(a_s, op, "sa_as")?,
                ));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_a shape {} incompatible with rows={m}, groups={g}",
                scale.shape
            )))
        }
    }
}

fn encode_scale_b_layout_for_kernel(
    scale: &TensorView<'_>,
    mode: GroupedMmMode,
    op: &str,
) -> FireResult<(u32, u64, u64)> {
    let dims = scale.shape.dims();
    let s = scale.strides.as_slice();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok((1, 0, 0));
    }
    match mode {
        GroupedMmMode::Batched3d3d { g, n, .. } | GroupedMmMode::Ragged2d3d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == g {
                    return Ok((2, checked_u64(s[0], op, "sb_gs")?, 0));
                }
                if dims[0] == n {
                    return Ok((3, 0, checked_u64(s[0], op, "sb_as")?));
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { s[0] };
                let a_s = if dims[1] == 1 { 0 } else { s[1] };
                return Ok((
                    4,
                    checked_u64(gs, op, "sb_gs")?,
                    checked_u64(a_s, op, "sb_as")?,
                ));
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { s[0] };
                let a_s = if dims[2] == 1 { 0 } else { s[2] };
                return Ok((
                    4,
                    checked_u64(gs, op, "sb_gs")?,
                    checked_u64(a_s, op, "sb_as")?,
                ));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged2d2d { g, n, .. } => {
            if dims.len() == 1 {
                if dims[0] == n {
                    return Ok((3, 0, checked_u64(s[0], op, "sb_as")?));
                }
                if dims[0] == g {
                    return Ok((2, checked_u64(s[0], op, "sb_gs")?, 0));
                }
            } else if dims.len() == 2
                && (dims[0] == g || dims[0] == 1)
                && (dims[1] == n || dims[1] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { s[0] };
                let a_s = if dims[1] == 1 { 0 } else { s[1] };
                return Ok((
                    4,
                    checked_u64(gs, op, "sb_gs")?,
                    checked_u64(a_s, op, "sb_as")?,
                ));
            } else if dims.len() == 3
                && dims[1] == 1
                && (dims[0] == g || dims[0] == 1)
                && (dims[2] == n || dims[2] == 1)
            {
                let gs = if dims[0] == 1 { 0 } else { s[0] };
                let a_s = if dims[2] == 1 { 0 } else { s[2] };
                return Ok((
                    4,
                    checked_u64(gs, op, "sb_gs")?,
                    checked_u64(a_s, op, "sb_as")?,
                ));
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, cols={n}",
                scale.shape
            )))
        }
        GroupedMmMode::Ragged3d2d { g, total_n, .. } => {
            if dims.len() == 1 {
                if dims[0] == total_n {
                    return Ok((3, 0, checked_u64(s[0], op, "sb_as")?));
                }
                if dims[0] == g {
                    return Ok((2, checked_u64(s[0], op, "sb_gs")?, 0));
                }
            } else if dims.len() == 2 {
                if dims[0] == 1 && dims[1] == total_n {
                    return Ok((3, 0, checked_u64(s[1], op, "sb_as")?));
                }
                if dims[0] == g && dims[1] == 1 {
                    return Ok((2, checked_u64(s[0], op, "sb_gs")?, 0));
                }
            }
            Err(FireError::ShapeMismatch(format!(
                "{op}: scale_b shape {} incompatible with groups={g}, total_n={total_n}",
                scale.shape
            )))
        }
    }
}

impl CudaContext {
    // 5. MoE Grouped GEMM (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`)

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_mm_core(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        scale_a: Option<TensorView<'_>>,
        scale_b: Option<TensorView<'_>>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        mode: GroupedMmMode,
        out_shape: Shape,
        out_dtype: DType,
        op: &str,
    ) -> FireResult<(Shape, CudaBuffer)> {
        let mut a_dt = cuda_wave13_float_dtype_code(mat_a.dtype)?;
        let mut b_dt = cuda_wave13_float_dtype_code(mat_b.dtype)?;
        let mut out_dt = cuda_wave13_float_dtype_code(out_dtype)?;
        let mut bias_dt = match bias.as_ref() {
            Some(bv) => cuda_wave13_float_dtype_code(bv.dtype)?,
            None => 0,
        };
        let mut sa_dt = match scale_a.as_ref() {
            Some(sv) => cuda_wave13_float_dtype_code(sv.dtype)?,
            None => 0,
        };
        let mut sb_dt = match scale_b.as_ref() {
            Some(sv) => cuda_wave13_float_dtype_code(sv.dtype)?,
            None => 0,
        };

        let (a_buf, a_off_sz) = self.ensure_contiguous_cuda_w13(mat_a, op, "mat_a")?;
        let (b_buf, b_off_sz) = self.ensure_contiguous_cuda_w13(mat_b, op, "mat_b")?;
        let offs_pair = match offs {
            Some(ov) => Some(self.ensure_contiguous_cuda_w13(ov, op, "offs")?),
            None => None,
        };

        // Keep original strided buffers for bias/scales so encoded strides match device addresses.
        let bias_buf_opt = match bias.as_ref() {
            Some(bv) => {
                let buf = self.require_cuda_buf_w13(bv, op, "bias")?;
                validate_strided_cuda_bounds(buf, bv, op, "bias")?;
                Some(buf)
            }
            None => None,
        };
        let sa_buf_opt = match scale_a.as_ref() {
            Some(sv) => {
                let buf = self.require_cuda_buf_w13(sv, op, "scale_a")?;
                validate_strided_cuda_bounds(buf, sv, op, "scale_a")?;
                Some(buf)
            }
            None => None,
        };
        let sb_buf_opt = match scale_b.as_ref() {
            Some(sv) => {
                let buf = self.require_cuda_buf_w13(sv, op, "scale_b")?;
                validate_strided_cuda_bounds(buf, sv, op, "scale_b")?;
                Some(buf)
            }
            None => None,
        };

        let (mode_code, groups, dim_m, dim_k, dim_n, ragged_bound) = match mode {
            GroupedMmMode::Batched3d3d { g, m, k, n } => (0u32, g, m, k, n, 0usize),
            GroupedMmMode::Ragged2d3d { total_m, g, k, n } => (1u32, g, total_m, k, n, total_m),
            GroupedMmMode::Ragged3d2d { g, m, k, total_n } => (2u32, g, m, k, total_n, total_n),
            GroupedMmMode::Ragged2d2d { m, total_k, g, n } => (3u32, g, m, total_k, n, total_k),
        };

        if let Some((ref obuf, o_off)) = offs_pair {
            validate_cuda_offs(obuf.as_buf(), o_off, groups, ragged_bound, op)?;
        }

        let (mut bias_mode, mut bias_gs, mut bias_ns) =
            encode_bias_layout_for_kernel(bias.as_ref(), mode, op)?;
        let (mut sa_mode, mut sa_gs, mut sa_as) = match scale_a.as_ref() {
            Some(sv) => encode_scale_a_layout_for_kernel(sv, mode, op)?,
            None => (0, 0, 0),
        };
        let (mut sb_mode, mut sb_gs, mut sb_as) = match scale_b.as_ref() {
            Some(sv) => encode_scale_b_layout_for_kernel(sv, mode, op)?,
            None => (0, 0, 0),
        };

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, out_dtype.byte_size(), op, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut offs_ptr = offs_pair.as_ref().map_or(0u64, |(b, _)| b.device_ptr());
        let mut bias_ptr = bias_buf_opt.map_or(0u64, CudaBuffer::device_ptr);
        let mut sa_ptr = sa_buf_opt.map_or(0u64, CudaBuffer::device_ptr);
        let mut sb_ptr = sb_buf_opt.map_or(0u64, CudaBuffer::device_ptr);
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_off_sz, op, "a_off")?;
        let mut b_off = checked_u64(b_off_sz, op, "b_off")?;
        let mut offs_off = checked_u64(offs_pair.as_ref().map_or(0, |(_, o)| *o), op, "offs_off")?;
        let mut bias_off = checked_u64(bias.as_ref().map_or(0, |v| v.offset), op, "bias_off")?;
        let mut sa_off = checked_u64(scale_a.as_ref().map_or(0, |v| v.offset), op, "sa_off")?;
        let mut sb_off = checked_u64(scale_b.as_ref().map_or(0, |v| v.offset), op, "sb_off")?;
        let mut mode_u32 = mode_code;
        let mut groups_u64 = checked_u64(groups, op, "groups")?;
        let mut m_u64 = checked_u64(dim_m, op, "dim_m")?;
        let mut k_u64 = checked_u64(dim_k, op, "dim_k")?;
        let mut n_u64 = checked_u64(dim_n, op, "dim_n")?;
        let mut offs_is_i64 = i32::from(offs.as_ref().is_some_and(|v| v.dtype == DType::I64));

        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut offs_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut sa_ptr),
            arg_ptr(&mut sb_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut offs_off),
            arg_ptr(&mut bias_off),
            arg_ptr(&mut sa_off),
            arg_ptr(&mut sb_off),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut groups_u64),
            arg_ptr(&mut m_u64),
            arg_ptr(&mut k_u64),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut offs_is_i64),
            arg_ptr(&mut bias_mode),
            arg_ptr(&mut bias_gs),
            arg_ptr(&mut bias_ns),
            arg_ptr(&mut sa_mode),
            arg_ptr(&mut sa_gs),
            arg_ptr(&mut sa_as),
            arg_ptr(&mut sb_mode),
            arg_ptr(&mut sb_gs),
            arg_ptr(&mut sb_as),
            arg_ptr(&mut a_dt),
            arg_ptr(&mut b_dt),
            arg_ptr(&mut out_dt),
            arg_ptr(&mut bias_dt),
            arg_ptr(&mut sa_dt),
            arg_ptr(&mut sb_dt),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated bounds; null optional
        // pointers (`offs`, `bias`, `scale_a`, `scale_b`) are guarded by mode flags inside
        // `grouped_mm_kernel` in `CUDA_WAVE13_GROUPED_MM_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "grouped_mm_kernel",
                CUDA_WAVE13_GROUPED_MM_SRC,
                &[],
                grid_1d(out_numel, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let ha = cuda_view_to_cpu(mat_a)?;
            let hb = cuda_view_to_cpu(mat_b)?;
            let ho = offs.map(cuda_view_to_cpu).transpose()?;
            let hbias = bias.map(cuda_view_to_cpu).transpose()?;
            let ov = offs.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
            let bv = bias.zip(hbias.as_ref()).map(|(v, b)| rebind_view(v, b));
            let (_, cpu_out) = match (scale_a, scale_b) {
                (Some(sa), Some(sb)) => {
                    let hsa = cuda_view_to_cpu(sa)?;
                    let hsb = cuda_view_to_cpu(sb)?;
                    longtail_ops::run_scaled_grouped_mm(
                        cpu_pool(),
                        rebind_view(mat_a, &ha),
                        rebind_view(mat_b, &hb),
                        rebind_view(sa, &hsa),
                        rebind_view(sb, &hsb),
                        ov,
                        bv,
                        Some(out_dtype),
                    )?
                }
                _ => longtail_ops::run_grouped_mm(
                    cpu_pool(),
                    rebind_view(mat_a, &ha),
                    rebind_view(mat_b, &hb),
                    ov,
                    bv,
                    Some(out_dtype),
                )?,
            };
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok((out_shape, out))
    }

    /// Executes MoE grouped GEMM across all 4 rank layouts (`3D×3D`, `2D×3D`, `3D×2D`, `2D×2D`)
    /// with optional `offs`, `bias`, and `out_dtype` natively on CUDA.
    pub fn run_grouped_mm(
        &self,
        mat_a: TensorView<'_>,
        mat_b: TensorView<'_>,
        offs: Option<TensorView<'_>>,
        bias: Option<TensorView<'_>>,
        out_dtype: Option<DType>,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_grouped_mm";
        let (mode, out_shape, resolved_out_dtype) =
            validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), bias.as_ref(), out_dtype)?;
        self.launch_grouped_mm_core(
            mat_a,
            mat_b,
            None,
            None,
            offs,
            bias,
            mode,
            out_shape,
            resolved_out_dtype,
            OP,
        )
    }

    /// Executes scaled MoE grouped GEMM (supporting FP8/float inputs plus scalar, per-group,
    /// per-row, and per-col `scale_a`/`scale_b`) natively on CUDA.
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
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_scaled_grouped_mm";
        let (mode, out_shape, resolved_out_dtype) = validate_scaled_grouped_mm(
            &mat_a,
            &mat_b,
            &scale_a,
            &scale_b,
            offs.as_ref(),
            bias.as_ref(),
            out_dtype,
        )?;
        self.launch_grouped_mm_core(
            mat_a,
            mat_b,
            Some(scale_a),
            Some(scale_b),
            offs,
            bias,
            mode,
            out_shape,
            resolved_out_dtype,
            OP,
        )
    }

    /// Executes MoE grouped GEMM backward `(Option<dA>, Option<dB>, Option<dBias>)` natively on
    /// CUDA across all 4 rank layouts via `grouped_mm_bwd_a_kernel`, `grouped_mm_bwd_b_kernel`,
    /// and `grouped_mm_bwd_bias_kernel`.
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
    ) -> FireResult<(Option<CudaBuffer>, Option<CudaBuffer>, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_grouped_mm_backward";
        let (mode, expected_out_shape, _) =
            validate_grouped_mm(&mat_a, &mat_b, offs.as_ref(), None, Some(grad_out.dtype))?;
        if grad_out.shape != &expected_out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out shape {} does not match expected forward output shape {expected_out_shape}",
                grad_out.shape
            )));
        }

        let mut go_dt = cuda_wave13_float_dtype_code(grad_out.dtype)?;
        let mut a_dt = cuda_wave13_float_dtype_code(mat_a.dtype)?;
        let mut b_dt = cuda_wave13_float_dtype_code(mat_b.dtype)?;

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (a_buf, a_off_sz) = self.ensure_contiguous_cuda_w13(mat_a, OP, "mat_a")?;
        let (b_buf, b_off_sz) = self.ensure_contiguous_cuda_w13(mat_b, OP, "mat_b")?;
        let offs_pair = match offs {
            Some(ov) => Some(self.ensure_contiguous_cuda_w13(ov, OP, "offs")?),
            None => None,
        };

        let (mode_code, groups, dim_m, dim_k, dim_n, ragged_bound) = match mode {
            GroupedMmMode::Batched3d3d { g, m, k, n } => (0u32, g, m, k, n, 0usize),
            GroupedMmMode::Ragged2d3d { total_m, g, k, n } => (1u32, g, total_m, k, n, total_m),
            GroupedMmMode::Ragged3d2d { g, m, k, total_n } => (2u32, g, m, k, total_n, total_n),
            GroupedMmMode::Ragged2d2d { m, total_k, g, n } => (3u32, g, m, total_k, n, total_k),
        };

        if let Some((ref obuf, o_off)) = offs_pair {
            validate_cuda_offs(obuf.as_buf(), o_off, groups, ragged_bound, OP)?;
        }

        let a_numel = mat_a.shape.checked_numel()?;
        let b_numel = mat_b.shape.checked_numel()?;
        let dbias_shape = grouped_mm_dbias_shape(mode)?;
        let dbias_numel = dbias_shape.checked_numel()?;

        let mut grad_a = if need_da {
            Some(self.pool.alloc_zeroed(checked_elem_bytes(
                a_numel,
                mat_a.dtype.byte_size(),
                OP,
                "grad_a",
            )?)?)
        } else {
            None
        };
        let mut grad_b = if need_db {
            Some(self.pool.alloc_zeroed(checked_elem_bytes(
                b_numel,
                mat_b.dtype.byte_size(),
                OP,
                "grad_b",
            )?)?)
        } else {
            None
        };
        let mut grad_bias = if need_dbias {
            Some(self.pool.alloc_zeroed(checked_elem_bytes(
                dbias_numel,
                grad_out.dtype.byte_size(),
                OP,
                "grad_bias",
            )?)?)
        } else {
            None
        };

        let mut go_ptr = go_buf.device_ptr();
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut offs_ptr = offs_pair.as_ref().map_or(0u64, |(b, _)| b.device_ptr());
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut a_off = checked_u64(a_off_sz, OP, "a_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut offs_off = checked_u64(offs_pair.as_ref().map_or(0, |(_, o)| *o), OP, "offs_off")?;
        let mut mode_u32 = mode_code;
        let mut groups_u64 = checked_u64(groups, OP, "groups")?;
        let mut m_u64 = checked_u64(dim_m, OP, "dim_m")?;
        let mut k_u64 = checked_u64(dim_k, OP, "dim_k")?;
        let mut n_u64 = checked_u64(dim_n, OP, "dim_n")?;
        let mut offs_is_i64 = i32::from(offs.as_ref().is_some_and(|v| v.dtype == DType::I64));

        if let Some(ref mut da_buf) = grad_a {
            if a_numel > 0 {
                let mut da_ptr = da_buf.device_ptr();
                let mut out_dt = a_dt;
                let mut args = [
                    arg_ptr(&mut go_ptr),
                    arg_ptr(&mut b_ptr),
                    arg_ptr(&mut offs_ptr),
                    arg_ptr(&mut da_ptr),
                    arg_ptr(&mut go_off),
                    arg_ptr(&mut b_off),
                    arg_ptr(&mut offs_off),
                    arg_ptr(&mut mode_u32),
                    arg_ptr(&mut groups_u64),
                    arg_ptr(&mut m_u64),
                    arg_ptr(&mut k_u64),
                    arg_ptr(&mut n_u64),
                    arg_ptr(&mut offs_is_i64),
                    arg_ptr(&mut go_dt),
                    arg_ptr(&mut b_dt),
                    arg_ptr(&mut out_dt),
                ];
                // SAFETY: All non-null buffers belong to `self.pool` with validated bounds;
                // `args` matches `grouped_mm_bwd_a_kernel` in `CUDA_WAVE13_GROUPED_MM_SRC`.
                unsafe {
                    self.launch_cached_kernel(
                        "grouped_mm_bwd_a_kernel",
                        CUDA_WAVE13_GROUPED_MM_SRC,
                        &[],
                        grid_1d(a_numel, OP)?,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if let Some(ref mut db_buf) = grad_b {
            if b_numel > 0 {
                let mut db_ptr = db_buf.device_ptr();
                let mut out_dt = b_dt;
                let mut args = [
                    arg_ptr(&mut go_ptr),
                    arg_ptr(&mut a_ptr),
                    arg_ptr(&mut offs_ptr),
                    arg_ptr(&mut db_ptr),
                    arg_ptr(&mut go_off),
                    arg_ptr(&mut a_off),
                    arg_ptr(&mut offs_off),
                    arg_ptr(&mut mode_u32),
                    arg_ptr(&mut groups_u64),
                    arg_ptr(&mut m_u64),
                    arg_ptr(&mut k_u64),
                    arg_ptr(&mut n_u64),
                    arg_ptr(&mut offs_is_i64),
                    arg_ptr(&mut go_dt),
                    arg_ptr(&mut a_dt),
                    arg_ptr(&mut out_dt),
                ];
                // SAFETY: All non-null buffers belong to `self.pool` with validated bounds;
                // `args` matches `grouped_mm_bwd_b_kernel` in `CUDA_WAVE13_GROUPED_MM_SRC`.
                unsafe {
                    self.launch_cached_kernel(
                        "grouped_mm_bwd_b_kernel",
                        CUDA_WAVE13_GROUPED_MM_SRC,
                        &[],
                        grid_1d(b_numel, OP)?,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if let Some(ref mut dbi_buf) = grad_bias {
            if dbias_numel > 0 {
                let mut dbi_ptr = dbi_buf.device_ptr();
                let mut out_dt = go_dt;
                let mut args = [
                    arg_ptr(&mut go_ptr),
                    arg_ptr(&mut offs_ptr),
                    arg_ptr(&mut dbi_ptr),
                    arg_ptr(&mut go_off),
                    arg_ptr(&mut offs_off),
                    arg_ptr(&mut mode_u32),
                    arg_ptr(&mut groups_u64),
                    arg_ptr(&mut m_u64),
                    arg_ptr(&mut n_u64),
                    arg_ptr(&mut offs_is_i64),
                    arg_ptr(&mut go_dt),
                    arg_ptr(&mut out_dt),
                ];
                // SAFETY: All non-null buffers belong to `self.pool` with validated bounds;
                // `args` matches `grouped_mm_bwd_bias_kernel` in `CUDA_WAVE13_GROUPED_MM_SRC`.
                unsafe {
                    self.launch_cached_kernel(
                        "grouped_mm_bwd_bias_kernel",
                        CUDA_WAVE13_GROUPED_MM_SRC,
                        &[],
                        grid_1d(dbias_numel, OP)?,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if is_mock_cuda(self) && (need_da || need_db || need_dbias) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let ha = cuda_view_to_cpu(mat_a)?;
            let hb = cuda_view_to_cpu(mat_b)?;
            let ho = offs.map(cuda_view_to_cpu).transpose()?;
            let ov = offs.zip(ho.as_ref()).map(|(v, b)| rebind_view(v, b));
            let (c_da, c_db, c_dbias) = longtail_ops::run_grouped_mm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(mat_a, &ha),
                rebind_view(mat_b, &hb),
                ov,
                need_da,
                need_db,
                need_dbias,
            )?;
            if let (Some(dst), Some(src)) = (grad_a.as_mut(), c_da.as_ref()) {
                dst.write_from_host_bytes(src.as_slice())?;
            }
            if let (Some(dst), Some(src)) = (grad_b.as_mut(), c_db.as_ref()) {
                dst.write_from_host_bytes(src.as_slice())?;
            }
            if let (Some(dst), Some(src)) = (grad_bias.as_mut(), c_dbias.as_ref()) {
                dst.write_from_host_bytes(src.as_slice())?;
            }
        }

        Ok((grad_a, grad_b, grad_bias))
    }

    // 6. N-D Kronecker Product (`run_kron`)

    /// Computes N-D Kronecker product `kron(a, b)` across all 17 dtypes natively on CUDA via
    /// `kron_nd_kernel`.
    pub fn run_kron(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_dtype: DType,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_kron";
        let out_shape = validate_kron(&a, &b, out_dtype)?;
        let a_buf = self.require_cuda_buf_w13(&a, OP, "a")?;
        let b_buf = self.require_cuda_buf_w13(&b, OP, "b")?;
        validate_strided_cuda_bounds(a_buf, &a, OP, "a")?;
        validate_strided_cuda_bounds(b_buf, &b, OP, "b")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, out_dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let a_dims = a.shape.dims();
        let b_dims = b.shape.dims();
        let a_strides = a.strides.as_slice();
        let b_strides = b.strides.as_slice();
        let out_dims = out_shape.dims();
        let max_rank = a_dims.len().max(b_dims.len());
        let pad_a = max_rank - a_dims.len();
        let pad_b = max_rank - b_dims.len();

        let meta_buf = if max_rank > 0 {
            let mut meta = Vec::with_capacity(max_rank.saturating_mul(4));
            for &d in out_dims {
                meta.push(checked_u64(d, OP, "out_dim")?);
            }
            for k in 0..max_rank {
                let st = if k < pad_a { 0 } else { a_strides[k - pad_a] };
                meta.push(checked_u64(st, OP, "a_stride")?);
            }
            for k in 0..max_rank {
                let bd = if k < pad_b { 1 } else { b_dims[k - pad_b] };
                meta.push(checked_u64(bd, OP, "b_dim")?);
            }
            for k in 0..max_rank {
                let st = if k < pad_b { 0 } else { b_strides[k - pad_b] };
                meta.push(checked_u64(st, OP, "b_stride")?);
            }
            Some(self.pool.alloc_from_bytes(&u64_slice_to_le_bytes(&meta))?)
        } else {
            None
        };

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.as_ref().map_or(0u64, CudaBuffer::device_ptr);
        let mut a_off = checked_u64(a.offset, OP, "a_off")?;
        let mut b_off = checked_u64(b.offset, OP, "b_off")?;
        let mut out_n = checked_u64(out_numel, OP, "out_numel")?;
        let mut rank_u32 = checked_u32(max_rank, OP, "max_rank")?;
        let mut a_dt = cuda_wave13_dtype17_code(a.dtype);
        let mut b_dt = cuda_wave13_dtype17_code(b.dtype);
        let mut out_dt = cuda_wave13_dtype17_code(out_dtype);

        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut meta_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut out_n),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut a_dt),
            arg_ptr(&mut b_dt),
            arg_ptr(&mut out_dt),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated bounds; `meta_ptr`
        // is only dereferenced when `max_rank > 0`; `args` matches `kron_nd_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "kron_nd_kernel",
                CUDA_WAVE13_KRON_ND_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let ha = cuda_view_to_cpu(a)?;
            let hb = cuda_view_to_cpu(b)?;
            let (_, cpu_out) = longtail_ops::run_kron(
                cpu_pool(),
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                out_dtype,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok((out_shape, out))
    }

    // 7. `renorm` Forward & Backward

    /// Executes PyTorch-exact sub-tensor Lp norm clamping `renorm(x, p, dim, maxnorm)` natively
    /// on CUDA via `renorm_lp_kernel`.
    pub fn run_renorm(
        &self,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_renorm";
        validate_renorm(&x, p, dim, maxnorm)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut p_f64 = p;
        let mut maxnorm_f64 = maxnorm;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut p_f64),
            arg_ptr(&mut maxnorm_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `renorm_lp_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(axis_len, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out =
                longtail_ops::run_renorm(cpu_pool(), rebind_view(x, &hx), p, dim, maxnorm)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Executes exact PyTorch-parity VJP `renorm_backward(grad_out, x, p, dim, maxnorm)` natively
    /// on CUDA via `renorm_lp_bwd_kernel`.
    pub fn run_renorm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        p: f64,
        dim: usize,
        maxnorm: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_renorm_backward";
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
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(grad_in);
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut p_f64 = p;
        let mut maxnorm_f64 = maxnorm;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut p_f64),
            arg_ptr(&mut maxnorm_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `renorm_lp_bwd_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "renorm_lp_bwd_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(axis_len, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = longtail_ops::run_renorm_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                p,
                dim,
                maxnorm,
            )?;
            grad_in.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(grad_in)
    }

    // 8. `hardshrink` Forward & Backward

    /// Executes `hardshrink(x, lambd)` natively on CUDA via `hardshrink_fwd_kernel`.
    pub fn run_hardshrink(&self, x: TensorView<'_>, lambd: f64) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_hardshrink";
        validate_hardshrink(&x, lambd)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut lambd_f64 = lambd;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut lambd_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `hardshrink_fwd_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_fwd_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = longtail_ops::run_hardshrink(cpu_pool(), rebind_view(x, &hx), lambd)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(out)
    }

    /// Executes `hardshrink_backward(grad_out, x, lambd)` natively on CUDA via
    /// `hardshrink_bwd_kernel`.
    pub fn run_hardshrink_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        lambd: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_hardshrink_backward";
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
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let numel = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(numel, x.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(grad_in);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut lambd_f64 = lambd;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut lambd_f64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `hardshrink_bwd_kernel` in `CUDA_WAVE13_RENORM_LP_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "hardshrink_bwd_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let hx = cuda_view_to_cpu(x)?;
            let cpu_out = longtail_ops::run_hardshrink_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                rebind_view(x, &hx),
                lambd,
            )?;
            grad_in.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(grad_in)
    }

    // 9. `unfold1d_view_backward`

    /// Executes `Tensor::unfold(dim, size, step)` view backward natively on CUDA via race-free
    /// gather-by-input-element `unfold1d_view_backward_kernel` (all float + complex dtypes).
    pub fn run_unfold1d_view_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_unfold1d_view_backward";
        let (outer, in_dim_len, inner, num_windows) =
            validate_unfold1d_view_backward(&grad_out, in_shape, dim, size, step)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;

        let in_numel = in_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(in_numel, grad_out.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if in_numel == 0 || size == 0 || num_windows == 0 {
            return Ok(grad_in);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut in_dim_u64 = checked_u64(in_dim_len, OP, "in_dim_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut nw_u64 = checked_u64(num_windows, OP, "num_windows")?;
        let mut sz_u64 = checked_u64(size, OP, "size")?;
        let mut st_u64 = checked_u64(step, OP, "step")?;
        let mut dt17 = cuda_wave13_dtype17_code(grad_out.dtype);

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut in_dim_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut nw_u64),
            arg_ptr(&mut sz_u64),
            arg_ptr(&mut st_u64),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `unfold1d_view_backward_kernel` in `CUDA_WAVE13_KRON_ND_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "unfold1d_view_backward_kernel",
                CUDA_WAVE13_KRON_ND_SRC,
                &[],
                grid_1d(in_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let hgo = cuda_view_to_cpu(grad_out)?;
            let cpu_out = longtail_ops::run_unfold1d_view_backward(
                cpu_pool(),
                rebind_view(grad_out, &hgo),
                in_shape,
                dim,
                size,
                step,
            )?;
            grad_in.write_from_host_bytes(cpu_out.as_slice())?;
        }

        Ok(grad_in)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::spatial_ext::{Conv3dParams, ConvTranspose2dParams};
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
    use crate::StorageBuffer;
    use fire_types::Strides;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn i16_bytes(vals: &[i16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn read_f32s(buf: &CudaBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn read_i16s(buf: &CudaBuffer) -> Vec<i16> {
        let bytes = buf.read_to_host_bytes().expect("d2h");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| i16::from_le_bytes(*c))
            .collect()
    }

    fn view_of<'a>(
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
    fn wave13_cuda_spatial_and_longtail_kernels_execute_on_mock_context() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let launches_before = mock_cuda_launch_count();

        // 1. conv3d_backward
        let x_sh = Shape::new(&[1, 1, 2, 2, 2]);
        let x_st = Strides::contiguous(&x_sh);
        let w_sh = Shape::new(&[1, 1, 2, 2, 2]);
        let w_st = Strides::contiguous(&w_sh);
        let go_sh = Shape::new(&[1, 1, 1, 1, 1]);
        let go_st = Strides::contiguous(&go_sh);
        let xb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
                .expect("x"),
        );
        let wb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("w"));
        let gob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[2.0])).expect("go"));
        let (gx, gw, gb) = ctx
            .run_conv3d_backward(
                view_of(&gob, &go_sh, &go_st, DType::F32),
                view_of(&xb, &x_sh, &x_st, DType::F32),
                view_of(&wb, &w_sh, &w_st, DType::F32),
                true,
                Conv3dParams::default(),
            )
            .expect("conv3d_bwd");
        assert_eq!(read_f32s(&gx), vec![2.0; 8]);
        assert_eq!(
            read_f32s(&gw),
            vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]
        );
        assert_eq!(read_f32s(&gb.expect("gb")), vec![2.0]);

        // 2. conv_transpose2d_backward
        let tx_sh = Shape::new(&[1, 1, 2, 2]);
        let tx_st = Strides::contiguous(&tx_sh);
        let tw_sh = Shape::new(&[1, 1, 2, 2]);
        let tw_st = Strides::contiguous(&tw_sh);
        let tgo_sh = Shape::new(&[1, 1, 3, 3]);
        let tgo_st = Strides::contiguous(&tgo_sh);
        let txb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("tx"),
        );
        let twb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("tw"));
        let tgob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 9])).expect("tgo"));
        let (tgx, tgw, tgb) = ctx
            .run_conv_transpose2d_backward(
                view_of(&tgob, &tgo_sh, &tgo_st, DType::F32),
                view_of(&txb, &tx_sh, &tx_st, DType::F32),
                view_of(&twb, &tw_sh, &tw_st, DType::F32),
                true,
                ConvTranspose2dParams::default(),
            )
            .expect("conv_transpose2d_bwd");
        assert_eq!(read_f32s(&tgx), vec![4.0; 4]);
        assert_eq!(read_f32s(&tgw), vec![10.0; 4]);
        assert_eq!(read_f32s(&tgb.expect("tgb")), vec![9.0]);

        // 3. im2col_unfold2d + col2im_fold2d
        let img_sh = Shape::new(&[1, 1, 3, 3]);
        let img_st = Strides::contiguous(&img_sh);
        let img_b = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]))
                .expect("img"),
        );
        let (col_sh, col_buf) = ctx
            .run_im2col_unfold2d(
                view_of(&img_b, &img_sh, &img_st, DType::F32),
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("unfold2d");
        assert_eq!(col_sh.dims(), &[1, 4, 4]);
        let col_st = Strides::contiguous(&col_sh);
        let col_sb = StorageBuffer::Cuda(col_buf);
        let (fold_sh, fold_buf) = ctx
            .run_col2im_fold2d(
                view_of(&col_sb, &col_sh, &col_st, DType::F32),
                [3, 3],
                [2, 2],
                [1, 1],
                [0, 0],
                [1, 1],
            )
            .expect("fold2d");
        assert_eq!(fold_sh.dims(), &[1, 1, 3, 3]);
        // Center pixel appears in 4 windows: 5 * 4 = 20.
        assert_eq!(read_f32s(&fold_buf)[4], 20.0);

        // 4. adaptive_avg_pool2d_backward + adaptive_max_pool2d_backward
        let pool_in = Shape::new(&[1, 1, 2, 2]);
        let pool_go_sh = Shape::new(&[1, 1, 1, 1]);
        let pool_go_st = Strides::contiguous(&pool_go_sh);
        let pool_go_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[8.0])).expect("pgo"));
        let avg_gi = ctx
            .run_adaptive_avg_pool2d_backward(
                view_of(&pool_go_b, &pool_go_sh, &pool_go_st, DType::F32),
                &pool_in,
            )
            .expect("adaptive_avg_bwd");
        assert_eq!(read_f32s(&avg_gi), vec![2.0, 2.0, 2.0, 2.0]);

        let idx_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[3])).expect("pidx"));
        let max_gi = ctx
            .run_adaptive_max_pool2d_backward(
                view_of(&pool_go_b, &pool_go_sh, &pool_go_st, DType::F32),
                view_of(&idx_b, &pool_go_sh, &pool_go_st, DType::I32),
                &pool_in,
            )
            .expect("adaptive_max_bwd");
        assert_eq!(read_f32s(&max_gi), vec![0.0, 0.0, 0.0, 8.0]);

        // 5. grouped_mm (2D x 3D ragged) + scaled_grouped_mm + grouped_mm_backward
        let a_sh = Shape::new(&[3, 2]);
        let a_st = Strides::contiguous(&a_sh);
        let b_sh = Shape::new(&[2, 2, 2]);
        let b_st = Strides::contiguous(&b_sh);
        let o_sh = Shape::new(&[2]);
        let o_st = Strides::contiguous(&o_sh);
        let ab = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
                .expect("a"),
        );
        let bb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
                .expect("b"),
        );
        let ob = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i32_bytes(&[1, 3])).expect("offs"));
        let (gmm_sh, gmm_buf) = ctx
            .run_grouped_mm(
                view_of(&ab, &a_sh, &a_st, DType::F32),
                view_of(&bb, &b_sh, &b_st, DType::F32),
                Some(view_of(&ob, &o_sh, &o_st, DType::I32)),
                None,
                None,
            )
            .expect("grouped_mm");
        assert_eq!(gmm_sh.dims(), &[3, 2]);
        assert_eq!(read_f32s(&gmm_buf), vec![1.0, 2.0, 6.0, 8.0, 10.0, 12.0]);

        let sc_sh = Shape::new(&[1]);
        let sc_st = Strides::contiguous(&sc_sh);
        let sc_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("scale"));
        let (_, sgmm_buf) = ctx
            .run_scaled_grouped_mm(
                view_of(&ab, &a_sh, &a_st, DType::F32),
                view_of(&bb, &b_sh, &b_st, DType::F32),
                view_of(&sc_b, &sc_sh, &sc_st, DType::F32),
                view_of(&sc_b, &sc_sh, &sc_st, DType::F32),
                Some(view_of(&ob, &o_sh, &o_st, DType::I32)),
                None,
                Some(DType::F32),
            )
            .expect("scaled_grouped_mm");
        assert_eq!(read_f32s(&sgmm_buf), vec![0.25, 0.5, 1.5, 2.0, 2.5, 3.0]);

        let gmm_go_st = Strides::contiguous(&gmm_sh);
        let gmm_go_b =
            StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("ggo"));
        let (da, db, dbias) = ctx
            .run_grouped_mm_backward(
                view_of(&gmm_go_b, &gmm_sh, &gmm_go_st, DType::F32),
                view_of(&ab, &a_sh, &a_st, DType::F32),
                view_of(&bb, &b_sh, &b_st, DType::F32),
                Some(view_of(&ob, &o_sh, &o_st, DType::I32)),
                true,
                true,
                true,
            )
            .expect("grouped_mm_bwd");
        assert_eq!(
            read_f32s(&da.expect("da")),
            vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
        );
        assert_eq!(read_f32s(&db.expect("db")).len(), 8);
        assert_eq!(read_f32s(&dbias.expect("dbias")), vec![1.0, 1.0, 2.0, 2.0]);

        // 6. kron (including I16!)
        let k_sh = Shape::new(&[2]);
        let k_st = Strides::contiguous(&k_sh);
        let ka = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i16_bytes(&[2, -3])).expect("ka"));
        let kb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&i16_bytes(&[4, 5])).expect("kb"));
        let (k_out_sh, k_out) = ctx
            .run_kron(
                view_of(&ka, &k_sh, &k_st, DType::I16),
                view_of(&kb, &k_sh, &k_st, DType::I16),
                DType::I16,
            )
            .expect("kron i16");
        assert_eq!(k_out_sh.dims(), &[4]);
        assert_eq!(read_i16s(&k_out), vec![8, 10, -12, -15]);

        // 7. renorm fwd/bwd + hardshrink fwd/bwd + unfold1d_view_backward
        let r_sh = Shape::new(&[2, 2]);
        let r_st = Strides::contiguous(&r_sh);
        let rb = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[3.0, 4.0, 0.5, 0.0]))
                .expect("rb"),
        );
        let r_out = ctx
            .run_renorm(view_of(&rb, &r_sh, &r_st, DType::F32), 2.0, 0, 1.0)
            .expect("renorm");
        let r_vals = read_f32s(&r_out);
        assert!((r_vals[0] - 0.6).abs() < 1e-4);
        assert!((r_vals[1] - 0.8).abs() < 1e-4);
        assert!((r_vals[2] - 0.5).abs() < 1e-5);
        let r_go = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("rgo"));
        let r_gi = ctx
            .run_renorm_backward(
                view_of(&r_go, &r_sh, &r_st, DType::F32),
                view_of(&rb, &r_sh, &r_st, DType::F32),
                2.0,
                0,
                1.0,
            )
            .expect("renorm_bwd");
        assert_eq!(read_f32s(&r_gi).len(), 4);

        let hs_out = ctx
            .run_hardshrink(view_of(&rb, &r_sh, &r_st, DType::F32), 1.0)
            .expect("hardshrink");
        assert_eq!(read_f32s(&hs_out), vec![3.0, 4.0, 0.0, 0.0]);
        let hs_gi = ctx
            .run_hardshrink_backward(
                view_of(&r_go, &r_sh, &r_st, DType::F32),
                view_of(&rb, &r_sh, &r_st, DType::F32),
                1.0,
            )
            .expect("hardshrink_bwd");
        assert_eq!(read_f32s(&hs_gi), vec![1.0, 1.0, 0.0, 0.0]);

        let u_in_sh = Shape::new(&[4]);
        let u_go_sh = Shape::new(&[3, 2]);
        let u_go_st = Strides::contiguous(&u_go_sh);
        let u_go_b = StorageBuffer::Cuda(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 6])).expect("ugo"));
        let u_gi = ctx
            .run_unfold1d_view_backward(
                view_of(&u_go_b, &u_go_sh, &u_go_st, DType::F32),
                &u_in_sh,
                0,
                2,
                1,
            )
            .expect("unfold1d_bwd");
        assert_eq!(read_f32s(&u_gi), vec![1.0, 2.0, 2.0, 1.0]);

        assert!(
            mock_cuda_launch_count() > launches_before,
            "every Wave 13 CUDA op must launch NVRTC kernels"
        );
    }

    #[test]
    fn ragged2d2d_1d_scale_b_resolves_per_axis_before_per_group() {
        let ctx = new_mock_cuda_context(0).expect("mock ctx");
        let sh = Shape::new(&[3]);
        let st = Strides::contiguous(&sh);
        let buf = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0]))
                .expect("sb"),
        );
        let sb_view = view_of(&buf, &sh, &st, DType::F32);

        let r2d2d = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 3,
            n: 3,
        };
        assert_eq!(
            encode_scale_b_layout_for_kernel(&sb_view, r2d2d, "test").expect("r2d2d scale_b"),
            (3, 0, 1),
            "Ragged2d2d 1D scale_b when g == n must resolve to PerAxis (mode 3) before PerGroup"
        );

        let batched = GroupedMmMode::Batched3d3d {
            g: 3,
            m: 2,
            k: 4,
            n: 3,
        };
        assert_eq!(
            encode_scale_b_layout_for_kernel(&sb_view, batched, "test").expect("batched scale_b"),
            (2, 1, 0),
            "Batched3d3d 1D scale_b when g == n continues to resolve to PerGroup (mode 2)"
        );
    }

    #[test]
    fn ragged2d2d_2d_scale_a_resolves_per_axis_before_per_group() {
        let ctx = new_mock_cuda_context(0).expect("mock ctx");
        let sh = Shape::new(&[3, 1]);
        let st = Strides::contiguous(&sh);
        let buf = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0]))
                .expect("sa"),
        );
        let sa_view = view_of(&buf, &sh, &st, DType::F32);

        let r2d2d_eq = GroupedMmMode::Ragged2d2d {
            m: 3,
            total_k: 4,
            g: 3,
            n: 2,
        };
        assert_eq!(
            encode_scale_a_layout_for_kernel(&sa_view, r2d2d_eq, "test").expect("r2d2d scale_a"),
            (3, 0, 1),
            "Ragged2d2d 2D [m, 1] scale_a when m == g must resolve to PerAxis (mode 3) before PerGroupAxis"
        );

        let r2d2d_diff = GroupedMmMode::Ragged2d2d {
            m: 2,
            total_k: 4,
            g: 3,
            n: 2,
        };
        assert_eq!(
            encode_scale_a_layout_for_kernel(&sa_view, r2d2d_diff, "test")
                .expect("r2d2d [g, 1] scale_a"),
            (4, 1, 0),
            "Ragged2d2d 2D [g, 1] scale_a when g != m resolves to PerGroupAxis (mode 4)"
        );
    }
}
