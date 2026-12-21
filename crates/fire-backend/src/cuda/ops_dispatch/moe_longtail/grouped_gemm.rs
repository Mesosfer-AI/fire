//! MoE grouped GEMM (`grouped_mm`, `scaled_grouped_mm`, `grouped_mm_backward`) CUDA
//! dispatchers and scale/bias layout encoders.

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::{
    arg_ptr, checked_elem_bytes, checked_u64, cuda_view_to_cpu, grid_1d_strided as grid_1d,
    is_mock_cuda, validate_strided_cuda_bounds, BLOCK_1D,
};
use crate::cpu::longtail_ops::{
    self, grouped_mm_dbias_shape, validate_grouped_mm, validate_scaled_grouped_mm, GroupedMmMode,
};
use crate::cpu::read_i32_at;
use crate::cuda::kernels_moe_dtype17::{cuda_wave13_float_dtype_code, CUDA_WAVE13_GROUPED_MM_SRC};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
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
pub(super) fn encode_scale_a_layout_for_kernel(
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

pub(super) fn encode_scale_b_layout_for_kernel(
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
}
