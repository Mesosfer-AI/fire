use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::grid_pool_adv::{
    validate_adaptive_pool1d, validate_adaptive_pool1d_backward, validate_adaptive_pool3d,
    validate_adaptive_pool3d_backward, validate_affine_grid, validate_affine_grid_backward,
    validate_avg_pool1d_backward, validate_avg_pool3d_backward, validate_grid_sample,
    validate_grid_sample_backward, validate_max_pool1d_backward, validate_max_pool3d_backward,
    validate_max_unpool2d, validate_max_unpool2d_backward, validate_pool1d, validate_pool3d,
};
use crate::cpu::spatial_ext::checked_bytes;
use crate::dispatch_adv_vision::{
    GridSampleMode, GridSamplePaddingMode, MaxUnpool2dParams, Pool1dParams, Pool3dParams,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{float_dtype_code, index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use super::sources::{
    ADAPTIVE_AVG_POOL1D_BWD_SRC, ADAPTIVE_AVG_POOL1D_FWD_SRC, ADAPTIVE_AVG_POOL3D_BWD_SRC,
    ADAPTIVE_AVG_POOL3D_FWD_SRC, ADAPTIVE_MAX_POOL1D_FWD_SRC, ADAPTIVE_MAX_POOL3D_FWD_SRC,
    AFFINE_GRID_4D_BWD_SRC, AFFINE_GRID_4D_FWD_SRC, AFFINE_GRID_5D_BWD_SRC, AFFINE_GRID_5D_FWD_SRC,
    AVG_POOL1D_BWD_SRC, AVG_POOL1D_FWD_SRC, AVG_POOL3D_BWD_SRC, AVG_POOL3D_FWD_SRC,
    GRID_SAMPLE_4D_BWD_SRC, GRID_SAMPLE_4D_FWD_SRC, GRID_SAMPLE_5D_BWD_SRC, GRID_SAMPLE_5D_FWD_SRC,
    MAX_POOL1D_FWD_SRC, MAX_POOL3D_FWD_SRC, MAX_POOL_ND_BWD_F32_SRC, MAX_UNPOOL2D_BWD_SRC,
    MAX_UNPOOL2D_FWD_F32_SRC,
};

#[inline]
fn grid_sample_mode_code(mode: GridSampleMode) -> i32 {
    match mode {
        GridSampleMode::Bilinear => 0,
        GridSampleMode::Nearest => 1,
        GridSampleMode::Bicubic => 2,
    }
}

#[inline]
fn grid_sample_pad_code(pad: GridSamplePaddingMode) -> i32 {
    match pad {
        GridSamplePaddingMode::Zeros => 0,
        GridSamplePaddingMode::Border => 1,
        GridSamplePaddingMode::Reflection => 2,
    }
}

impl IgpuContext {
    pub fn run_affine_grid(
        &self,
        theta: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(theta.dtype)?;
        let out_shape = validate_affine_grid(&theta, size)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (th_mem, th_off, _tht) = self.ensure_contiguous_igpu(theta)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            out_numel,
            theta.dtype.byte_size(),
            "affine_grid out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let ac_u32 = u32::from(align_corners);

        if size.len() == 4 {
            let n_u32 = to_u32(size[0], "affine_grid N")?;
            let h_u32 = to_u32(size[2], "affine_grid H")?;
            let w_u32 = to_u32(size[3], "affine_grid W")?;
            let spatial_total = size[0] * size[2] * size[3];
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_4d_fwd_float",
                AFFINE_GRID_4D_FWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, th_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, th_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, h_u32)?;
                    ctx.set_arg_u32(k, 5, w_u32)?;
                    ctx.set_arg_u32(k, 6, ac_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        } else {
            let n_u32 = to_u32(size[0], "affine_grid N")?;
            let d_u32 = to_u32(size[2], "affine_grid D")?;
            let h_u32 = to_u32(size[3], "affine_grid H")?;
            let w_u32 = to_u32(size[4], "affine_grid W")?;
            let spatial_total = size[0] * size[2] * size[3] * size[4];
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_5d_fwd_float",
                AFFINE_GRID_5D_FWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, th_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, th_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, d_u32)?;
                    ctx.set_arg_u32(k, 5, h_u32)?;
                    ctx.set_arg_u32(k, 6, w_u32)?;
                    ctx.set_arg_u32(k, 7, ac_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        }
    }

    pub fn run_affine_grid_backward(
        &self,
        grad_grid: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_grid.dtype)?;
        let out_shape = validate_affine_grid_backward(&grad_grid, size)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 || grad_grid.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(
                out_numel,
                grad_grid.dtype.byte_size(),
                "affine_grid_backward out",
            )?;
            return Ok((out_shape, self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let (gg_mem, gg_off, _ggt) = self.ensure_contiguous_igpu(grad_grid)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            out_numel,
            grad_grid.dtype.byte_size(),
            "affine_grid_backward out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let ac_u32 = u32::from(align_corners);

        if size.len() == 4 {
            let n_u32 = to_u32(size[0], "affine_grid_bwd N")?;
            let h_u32 = to_u32(size[2], "affine_grid_bwd H")?;
            let w_u32 = to_u32(size[3], "affine_grid_bwd W")?;
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_4d_bwd_float",
                AFFINE_GRID_4D_BWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, gg_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, gg_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, h_u32)?;
                    ctx.set_arg_u32(k, 5, w_u32)?;
                    ctx.set_arg_u32(k, 6, ac_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        } else {
            let n_u32 = to_u32(size[0], "affine_grid_bwd N")?;
            let d_u32 = to_u32(size[2], "affine_grid_bwd D")?;
            let h_u32 = to_u32(size[3], "affine_grid_bwd H")?;
            let w_u32 = to_u32(size[4], "affine_grid_bwd W")?;
            let (cu, hit) = self.launch_cached_kernel(
                "affine_grid_5d_bwd_float",
                AFFINE_GRID_5D_BWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, gg_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, gg_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, d_u32)?;
                    ctx.set_arg_u32(k, 5, h_u32)?;
                    ctx.set_arg_u32(k, 6, w_u32)?;
                    ctx.set_arg_u32(k, 7, ac_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        }
    }

    pub fn run_grid_sample(
        &self,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: GridSampleMode,
        padding_mode: GridSamplePaddingMode,
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        let out_shape = validate_grid_sample(&input, &grid, mode, padding_mode, align_corners)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (inp_mem, inp_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (grd_mem, grd_off, _gt) = self.ensure_contiguous_igpu(grid)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            out_numel,
            input.dtype.byte_size(),
            "grid_sample out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let mode_code = grid_sample_mode_code(mode);
        let pad_code = grid_sample_pad_code(padding_mode);
        let ac_u32 = u32::from(align_corners);
        let in_d = input.shape.dims();
        let g_d = grid.shape.dims();

        if input.shape.rank() == 4 {
            let n_u32 = to_u32(in_d[0], "grid_sample N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample C")?;
            let hi_u32 = to_u32(in_d[2], "grid_sample H_in")?;
            let wi_u32 = to_u32(in_d[3], "grid_sample W_in")?;
            let ho_u32 = to_u32(g_d[1], "grid_sample H_out")?;
            let wo_u32 = to_u32(g_d[2], "grid_sample W_out")?;
            let (cu, hit) = self.launch_cached_kernel(
                "grid_sample_4d_fwd_float",
                GRID_SAMPLE_4D_FWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inp_mem)?;
                    ctx.set_arg_mem(k, 1, grd_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, inp_off)?;
                    ctx.set_arg_u32(k, 4, grd_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, c_u32)?;
                    ctx.set_arg_u32(k, 7, hi_u32)?;
                    ctx.set_arg_u32(k, 8, wi_u32)?;
                    ctx.set_arg_u32(k, 9, ho_u32)?;
                    ctx.set_arg_u32(k, 10, wo_u32)?;
                    ctx.set_arg_i32(k, 11, mode_code)?;
                    ctx.set_arg_i32(k, 12, pad_code)?;
                    ctx.set_arg_u32(k, 13, ac_u32)?;
                    ctx.set_arg_i32(k, 14, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        } else {
            let n_u32 = to_u32(in_d[0], "grid_sample5d N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample5d C")?;
            let di_u32 = to_u32(in_d[2], "grid_sample5d D_in")?;
            let hi_u32 = to_u32(in_d[3], "grid_sample5d H_in")?;
            let wi_u32 = to_u32(in_d[4], "grid_sample5d W_in")?;
            let do_u32 = to_u32(g_d[1], "grid_sample5d D_out")?;
            let ho_u32 = to_u32(g_d[2], "grid_sample5d H_out")?;
            let wo_u32 = to_u32(g_d[3], "grid_sample5d W_out")?;
            let (cu, hit) = self.launch_cached_kernel(
                "grid_sample_5d_fwd_float",
                GRID_SAMPLE_5D_FWD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inp_mem)?;
                    ctx.set_arg_mem(k, 1, grd_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, inp_off)?;
                    ctx.set_arg_u32(k, 4, grd_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, c_u32)?;
                    ctx.set_arg_u32(k, 7, di_u32)?;
                    ctx.set_arg_u32(k, 8, hi_u32)?;
                    ctx.set_arg_u32(k, 9, wi_u32)?;
                    ctx.set_arg_u32(k, 10, do_u32)?;
                    ctx.set_arg_u32(k, 11, ho_u32)?;
                    ctx.set_arg_u32(k, 12, wo_u32)?;
                    ctx.set_arg_i32(k, 13, mode_code)?;
                    ctx.set_arg_i32(k, 14, pad_code)?;
                    ctx.set_arg_u32(k, 15, ac_u32)?;
                    ctx.set_arg_i32(k, 16, dtype_code)
                },
            )?;
            Ok((out_shape, out, cu, hit))
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_grid_sample_backward(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: GridSampleMode,
        padding_mode: GridSamplePaddingMode,
        align_corners: bool,
        need_grad_input: bool,
        need_grad_grid: bool,
    ) -> FireResult<(Option<IgpuBuffer>, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        let _out_shape = validate_grid_sample_backward(
            &grad_out,
            &input,
            &grid,
            mode,
            padding_mode,
            align_corners,
        )?;
        if !need_grad_input && !need_grad_grid {
            return Ok((None, None, 0, true));
        }

        let elem_size = input.dtype.byte_size();
        let in_numel = input.shape.checked_numel()?;
        let grid_numel = grid.shape.checked_numel()?;
        if in_numel == 0 || grid_numel == 0 {
            let gi = if need_grad_input {
                Some(self.pool.alloc_zeroed(checked_bytes(
                    in_numel,
                    elem_size,
                    "grid_sample_bwd gi",
                )?)?)
            } else {
                None
            };
            let gg = if need_grad_grid {
                Some(self.pool.alloc_zeroed(checked_bytes(
                    grid_numel,
                    elem_size,
                    "grid_sample_bwd gg",
                )?)?)
            } else {
                None
            };
            return Ok((gi, gg, 0, true));
        }

        if mode == GridSampleMode::Nearest && !need_grad_input {
            let gg = self.pool.alloc_zeroed(checked_bytes(
                grid_numel,
                elem_size,
                "grid_sample_bwd gg",
            )?)?;
            return Ok((None, Some(gg), 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (inp_mem, inp_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (grd_mem, grd_off, _gt) = self.ensure_contiguous_igpu(grid)?;

        let grad_in_f32 = if need_grad_input {
            Some(self.pool.alloc_zeroed(checked_bytes(
                in_numel,
                4,
                "grid_sample_bwd grad_in_f32",
            )?)?)
        } else {
            None
        };
        let gi_mem = match grad_in_f32.as_ref() {
            Some(b) => require_raw_mem(b)?,
            None => go_mem,
        };

        let grad_grid_buf = if need_grad_grid {
            Some(self.pool.alloc_uninit(checked_bytes(
                grid_numel,
                elem_size,
                "grid_sample_bwd grad_grid",
            )?)?)
        } else {
            None
        };
        let gg_mem = match grad_grid_buf.as_ref() {
            Some(b) => require_raw_mem(b)?,
            None => go_mem,
        };

        let mode_code = grid_sample_mode_code(mode);
        let pad_code = grid_sample_pad_code(padding_mode);
        let ac_u32 = u32::from(align_corners);
        let need_gi_u32 = u32::from(need_grad_input);
        let need_gg_u32 = u32::from(need_grad_grid);
        let in_d = input.shape.dims();
        let g_d = grid.shape.dims();

        let (mut cu, mut hit) = if input.shape.rank() == 4 {
            let n_u32 = to_u32(in_d[0], "grid_sample_bwd N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample_bwd C")?;
            let hi_u32 = to_u32(in_d[2], "grid_sample_bwd H_in")?;
            let wi_u32 = to_u32(in_d[3], "grid_sample_bwd W_in")?;
            let ho_u32 = to_u32(g_d[1], "grid_sample_bwd H_out")?;
            let wo_u32 = to_u32(g_d[2], "grid_sample_bwd W_out")?;
            let spatial_total = in_d[0] * g_d[1] * g_d[2];
            self.launch_cached_kernel(
                "grid_sample_4d_bwd_f32",
                GRID_SAMPLE_4D_BWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, inp_mem)?;
                    ctx.set_arg_mem(k, 2, grd_mem)?;
                    ctx.set_arg_mem(k, 3, gi_mem)?;
                    ctx.set_arg_mem(k, 4, gg_mem)?;
                    ctx.set_arg_u32(k, 5, go_off)?;
                    ctx.set_arg_u32(k, 6, inp_off)?;
                    ctx.set_arg_u32(k, 7, grd_off)?;
                    ctx.set_arg_u32(k, 8, n_u32)?;
                    ctx.set_arg_u32(k, 9, c_u32)?;
                    ctx.set_arg_u32(k, 10, hi_u32)?;
                    ctx.set_arg_u32(k, 11, wi_u32)?;
                    ctx.set_arg_u32(k, 12, ho_u32)?;
                    ctx.set_arg_u32(k, 13, wo_u32)?;
                    ctx.set_arg_i32(k, 14, mode_code)?;
                    ctx.set_arg_i32(k, 15, pad_code)?;
                    ctx.set_arg_u32(k, 16, ac_u32)?;
                    ctx.set_arg_u32(k, 17, need_gi_u32)?;
                    ctx.set_arg_u32(k, 18, need_gg_u32)?;
                    ctx.set_arg_i32(k, 19, dtype_code)
                },
            )?
        } else {
            let n_u32 = to_u32(in_d[0], "grid_sample5d_bwd N")?;
            let c_u32 = to_u32(in_d[1], "grid_sample5d_bwd C")?;
            let di_u32 = to_u32(in_d[2], "grid_sample5d_bwd D_in")?;
            let hi_u32 = to_u32(in_d[3], "grid_sample5d_bwd H_in")?;
            let wi_u32 = to_u32(in_d[4], "grid_sample5d_bwd W_in")?;
            let do_u32 = to_u32(g_d[1], "grid_sample5d_bwd D_out")?;
            let ho_u32 = to_u32(g_d[2], "grid_sample5d_bwd H_out")?;
            let wo_u32 = to_u32(g_d[3], "grid_sample5d_bwd W_out")?;
            let spatial_total = in_d[0] * g_d[1] * g_d[2] * g_d[3];
            self.launch_cached_kernel(
                "grid_sample_5d_bwd_f32",
                GRID_SAMPLE_5D_BWD_SRC,
                &[spatial_total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, inp_mem)?;
                    ctx.set_arg_mem(k, 2, grd_mem)?;
                    ctx.set_arg_mem(k, 3, gi_mem)?;
                    ctx.set_arg_mem(k, 4, gg_mem)?;
                    ctx.set_arg_u32(k, 5, go_off)?;
                    ctx.set_arg_u32(k, 6, inp_off)?;
                    ctx.set_arg_u32(k, 7, grd_off)?;
                    ctx.set_arg_u32(k, 8, n_u32)?;
                    ctx.set_arg_u32(k, 9, c_u32)?;
                    ctx.set_arg_u32(k, 10, di_u32)?;
                    ctx.set_arg_u32(k, 11, hi_u32)?;
                    ctx.set_arg_u32(k, 12, wi_u32)?;
                    ctx.set_arg_u32(k, 13, do_u32)?;
                    ctx.set_arg_u32(k, 14, ho_u32)?;
                    ctx.set_arg_u32(k, 15, wo_u32)?;
                    ctx.set_arg_i32(k, 16, mode_code)?;
                    ctx.set_arg_i32(k, 17, pad_code)?;
                    ctx.set_arg_u32(k, 18, ac_u32)?;
                    ctx.set_arg_u32(k, 19, need_gi_u32)?;
                    ctx.set_arg_u32(k, 20, need_gg_u32)?;
                    ctx.set_arg_i32(k, 21, dtype_code)
                },
            )?
        };

        let grad_in_out = match grad_in_f32 {
            Some(buf_f32) if input.dtype == DType::F32 => Some(buf_f32),
            Some(buf_f32) => {
                let (casted, cu2, hit2) =
                    self.cast_f32_to_dtype(&buf_f32, in_numel, input.dtype)?;
                cu += cu2;
                hit = hit && hit2;
                Some(casted)
            }
            None => None,
        };

        Ok((grad_in_out, grad_grid_buf, cu, hit))
    }

    fn run_max_pool_nd_backward_igpu(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        out_plane_size: usize,
        in_plane_size: usize,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        if total_out == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), op_name)?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }
        if in_plane_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op_name} index out of bounds for empty spatial plane"
            )));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in_f32 = self
            .pool
            .alloc_zeroed(checked_bytes(in_numel, 4, op_name)?)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let total_u32 = to_u32(total_out, op_name)?;
        let out_ps_u32 = to_u32(out_plane_size, op_name)?;
        let in_ps_u32 = to_u32(in_plane_size, op_name)?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool_nd_bwd_f32",
            MAX_POOL_ND_BWD_F32_SRC,
            &[total_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, err_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, out_ps_u32)?;
                ctx.set_arg_u32(k, 8, in_ps_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&err_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op_name} index out of bounds for plane size {in_plane_size}"
            )));
        }
        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    pub fn run_max_pool1d(
        &self,
        x: TensorView<'_>,
        params: Pool1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool1d(&x, params, false, "max_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };
        if l_in > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "max_pool1d input length {l_in} exceeds i32::MAX"
            )));
        }
        let l_out = out_shape.dims()[out_shape.rank() - 1];

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "max_pool1d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "max_pool1d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "max_pool1d planes")?;
        let li_u32 = to_u32(l_in, "max_pool1d L_in")?;
        let lo_u32 = to_u32(l_out, "max_pool1d L_out")?;
        let k_u32 = to_u32(params.kernel_size, "max_pool1d k")?;
        let s_u32 = to_u32(params.stride, "max_pool1d s")?;
        let p_u32 = to_u32(params.padding, "max_pool1d p")?;
        let d_u32 = to_u32(params.dilation, "max_pool1d d")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool1d_fwd_float",
            MAX_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, li_u32)?;
                ctx.set_arg_u32(k, 6, lo_u32)?;
                ctx.set_arg_u32(k, 7, k_u32)?;
                ctx.set_arg_u32(k, 8, s_u32)?;
                ctx.set_arg_u32(k, 9, p_u32)?;
                ctx.set_arg_u32(k, 10, d_u32)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    pub fn run_max_pool1d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_max_pool1d_backward(&grad_out, &indices, in_shape, op_name)?;
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (l_in, l_out) = if in_shape.rank() == 2 {
            (in_d[1], go_d[1])
        } else {
            (in_d[2], go_d[2])
        };
        self.run_max_pool_nd_backward_igpu(grad_out, indices, in_shape, l_out, l_in, op_name)
    }

    pub fn run_avg_pool1d(
        &self,
        x: TensorView<'_>,
        params: Pool1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool1d(&x, params, true, "avg_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };
        let l_out = out_shape.dims()[out_shape.rank() - 1];

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "avg_pool1d out")?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "avg_pool1d planes")?;
        let li_u32 = to_u32(l_in, "avg_pool1d L_in")?;
        let lo_u32 = to_u32(l_out, "avg_pool1d L_out")?;
        let k_u32 = to_u32(params.kernel_size, "avg_pool1d k")?;
        let s_u32 = to_u32(params.stride, "avg_pool1d s")?;
        let p_u32 = to_u32(params.padding, "avg_pool1d p")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool1d_fwd_float",
            AVG_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_u32(k, 6, k_u32)?;
                ctx.set_arg_u32(k, 7, s_u32)?;
                ctx.set_arg_u32(k, 8, p_u32)?;
                ctx.set_arg_u32(k, 9, cip_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_avg_pool1d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        params: Pool1dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_avg_pool1d_backward(&grad_out, in_shape, params)?;
        let in_numel = in_shape.checked_numel()?;
        if in_numel == 0 || grad_out.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), "avg_pool1d_backward")?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let (planes, l_in) = if in_shape.rank() == 2 {
            (in_d[0], in_d[1])
        } else {
            (in_d[0] * in_d[1], in_d[2])
        };
        let l_out = out_shape.dims()[out_shape.rank() - 1];

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool1d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "avg_pool1d_bwd planes")?;
        let li_u32 = to_u32(l_in, "avg_pool1d_bwd L_in")?;
        let lo_u32 = to_u32(l_out, "avg_pool1d_bwd L_out")?;
        let k_u32 = to_u32(params.kernel_size, "avg_pool1d_bwd k")?;
        let s_u32 = to_u32(params.stride, "avg_pool1d_bwd s")?;
        let p_u32 = to_u32(params.padding, "avg_pool1d_bwd p")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool1d_bwd_float",
            AVG_POOL1D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_u32(k, 6, k_u32)?;
                ctx.set_arg_u32(k, 7, s_u32)?;
                ctx.set_arg_u32(k, 8, p_u32)?;
                ctx.set_arg_u32(k, 9, cip_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_avg_pool1d(
        &self,
        x: TensorView<'_>,
        output_size: usize,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_avg_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_avg_pool1d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool1d planes")?;
        let li_u32 = to_u32(l_in, "adaptive_avg_pool1d L_in")?;
        let lo_u32 = to_u32(output_size, "adaptive_avg_pool1d L_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool1d_fwd_float",
            ADAPTIVE_AVG_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_adaptive_avg_pool1d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_pool1d_backward(&grad_out, in_shape, "adaptive_avg_pool1d_backward")?;
        let in_numel = in_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        if in_numel == 0 || out_numel == 0 {
            let bytes = checked_bytes(
                in_numel,
                grad_out.dtype.byte_size(),
                "adaptive_avg_pool1d_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, l_in, l_out) = if in_shape.rank() == 2 {
            (in_d[0], in_d[1], go_d[1])
        } else {
            (in_d[0] * in_d[1], in_d[2], go_d[2])
        };

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool1d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool1d_bwd planes")?;
        let li_u32 = to_u32(l_in, "adaptive_avg_pool1d_bwd L_in")?;
        let lo_u32 = to_u32(l_out, "adaptive_avg_pool1d_bwd L_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool1d_bwd_float",
            ADAPTIVE_AVG_POOL1D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, li_u32)?;
                ctx.set_arg_u32(k, 5, lo_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_max_pool1d(
        &self,
        x: TensorView<'_>,
        output_size: usize,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool1d(&x, output_size, "adaptive_max_pool1d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, l_in) = if x.shape.rank() == 2 {
            (dims[0], dims[1])
        } else {
            (dims[0] * dims[1], dims[2])
        };
        if l_in > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "adaptive_max_pool1d input length {l_in} exceeds i32::MAX"
            )));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_max_pool1d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "adaptive_max_pool1d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "adaptive_max_pool1d planes")?;
        let li_u32 = to_u32(l_in, "adaptive_max_pool1d L_in")?;
        let lo_u32 = to_u32(output_size, "adaptive_max_pool1d L_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool1d_fwd_float",
            ADAPTIVE_MAX_POOL1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, li_u32)?;
                ctx.set_arg_u32(k, 6, lo_u32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    pub fn run_max_pool3d(
        &self,
        x: TensorView<'_>,
        params: Pool3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool3d(&x, params, false, "max_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };
        let in_dhw = d_in
            .checked_mul(h_in)
            .and_then(|v| v.checked_mul(w_in))
            .ok_or_else(|| {
                FireError::InvalidArgument("max_pool3d spatial volume overflow".into())
            })?;
        if in_dhw > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
            )));
        }
        let out_d = out_shape.dims();
        let (d_out, h_out, w_out) = (
            out_d[out_shape.rank() - 3],
            out_d[out_shape.rank() - 2],
            out_d[out_shape.rank() - 1],
        );

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "max_pool3d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "max_pool3d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "max_pool3d planes")?;
        let di_u32 = to_u32(d_in, "max_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "max_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "max_pool3d W_in")?;
        let do_u32 = to_u32(d_out, "max_pool3d D_out")?;
        let ho_u32 = to_u32(h_out, "max_pool3d H_out")?;
        let wo_u32 = to_u32(w_out, "max_pool3d W_out")?;
        let kd_u32 = to_u32(params.kernel_size[0], "max_pool3d kd")?;
        let kh_u32 = to_u32(params.kernel_size[1], "max_pool3d kh")?;
        let kw_u32 = to_u32(params.kernel_size[2], "max_pool3d kw")?;
        let sd_u32 = to_u32(params.stride[0], "max_pool3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "max_pool3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "max_pool3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "max_pool3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "max_pool3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "max_pool3d pw")?;
        let dd_u32 = to_u32(params.dilation[0], "max_pool3d dd")?;
        let dh_u32 = to_u32(params.dilation[1], "max_pool3d dh")?;
        let dw_u32 = to_u32(params.dilation[2], "max_pool3d dw")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool3d_fwd_float",
            MAX_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, di_u32)?;
                ctx.set_arg_u32(k, 6, hi_u32)?;
                ctx.set_arg_u32(k, 7, wi_u32)?;
                ctx.set_arg_u32(k, 8, do_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, sd_u32)?;
                ctx.set_arg_u32(k, 15, sh_u32)?;
                ctx.set_arg_u32(k, 16, sw_u32)?;
                ctx.set_arg_u32(k, 17, pd_u32)?;
                ctx.set_arg_u32(k, 18, ph_u32)?;
                ctx.set_arg_u32(k, 19, pw_u32)?;
                ctx.set_arg_u32(k, 20, dd_u32)?;
                ctx.set_arg_u32(k, 21, dh_u32)?;
                ctx.set_arg_u32(k, 22, dw_u32)?;
                ctx.set_arg_i32(k, 23, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    pub fn run_max_pool3d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let _ = float_dtype_code(grad_out.dtype)?;
        validate_max_pool3d_backward(&grad_out, &indices, in_shape, op_name)?;
        let in_numel = in_shape.checked_numel()?;
        if grad_out.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), op_name)?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let mul3 = |a: usize, b: usize, c: usize| -> FireResult<usize> {
            a.checked_mul(b)
                .and_then(|ab| ab.checked_mul(c))
                .ok_or_else(|| {
                    FireError::InvalidArgument(format!("{op_name}: spatial size overflow"))
                })
        };
        let (in_dhw, out_dhw) = if in_shape.rank() == 4 {
            (
                mul3(in_d[1], in_d[2], in_d[3])?,
                mul3(go_d[1], go_d[2], go_d[3])?,
            )
        } else {
            let _planes = in_d[0].checked_mul(in_d[1]).ok_or_else(|| {
                FireError::InvalidArgument(format!("{op_name}: plane count overflow"))
            })?;
            (
                mul3(in_d[2], in_d[3], in_d[4])?,
                mul3(go_d[2], go_d[3], go_d[4])?,
            )
        };
        self.run_max_pool_nd_backward_igpu(grad_out, indices, in_shape, out_dhw, in_dhw, op_name)
    }

    pub fn run_avg_pool3d(
        &self,
        x: TensorView<'_>,
        params: Pool3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool3d(&x, params, true, "avg_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };
        let out_d = out_shape.dims();
        let (d_out, h_out, w_out) = (
            out_d[out_shape.rank() - 3],
            out_d[out_shape.rank() - 2],
            out_d[out_shape.rank() - 1],
        );

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "avg_pool3d out")?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "avg_pool3d planes")?;
        let di_u32 = to_u32(d_in, "avg_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "avg_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "avg_pool3d W_in")?;
        let do_u32 = to_u32(d_out, "avg_pool3d D_out")?;
        let ho_u32 = to_u32(h_out, "avg_pool3d H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool3d W_out")?;
        let kd_u32 = to_u32(params.kernel_size[0], "avg_pool3d kd")?;
        let kh_u32 = to_u32(params.kernel_size[1], "avg_pool3d kh")?;
        let kw_u32 = to_u32(params.kernel_size[2], "avg_pool3d kw")?;
        let sd_u32 = to_u32(params.stride[0], "avg_pool3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "avg_pool3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "avg_pool3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "avg_pool3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "avg_pool3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "avg_pool3d pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool3d_fwd_float",
            AVG_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_u32(k, 10, kd_u32)?;
                ctx.set_arg_u32(k, 11, kh_u32)?;
                ctx.set_arg_u32(k, 12, kw_u32)?;
                ctx.set_arg_u32(k, 13, sd_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, pd_u32)?;
                ctx.set_arg_u32(k, 17, ph_u32)?;
                ctx.set_arg_u32(k, 18, pw_u32)?;
                ctx.set_arg_u32(k, 19, cip_u32)?;
                ctx.set_arg_i32(k, 20, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_avg_pool3d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        params: Pool3dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_avg_pool3d_backward(&grad_out, in_shape, params)?;
        let in_numel = in_shape.checked_numel()?;
        if in_numel == 0 || grad_out.shape.checked_numel()? == 0 {
            let bytes = checked_bytes(in_numel, grad_out.dtype.byte_size(), "avg_pool3d_backward")?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let (planes, d_in, h_in, w_in) = if in_shape.rank() == 4 {
            (in_d[0], in_d[1], in_d[2], in_d[3])
        } else {
            (in_d[0] * in_d[1], in_d[2], in_d[3], in_d[4])
        };
        let out_d = out_shape.dims();
        let (d_out, h_out, w_out) = (
            out_d[out_shape.rank() - 3],
            out_d[out_shape.rank() - 2],
            out_d[out_shape.rank() - 1],
        );

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "avg_pool3d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "avg_pool3d_bwd planes")?;
        let di_u32 = to_u32(d_in, "avg_pool3d_bwd D_in")?;
        let hi_u32 = to_u32(h_in, "avg_pool3d_bwd H_in")?;
        let wi_u32 = to_u32(w_in, "avg_pool3d_bwd W_in")?;
        let do_u32 = to_u32(d_out, "avg_pool3d_bwd D_out")?;
        let ho_u32 = to_u32(h_out, "avg_pool3d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool3d_bwd W_out")?;
        let kd_u32 = to_u32(params.kernel_size[0], "avg_pool3d_bwd kd")?;
        let kh_u32 = to_u32(params.kernel_size[1], "avg_pool3d_bwd kh")?;
        let kw_u32 = to_u32(params.kernel_size[2], "avg_pool3d_bwd kw")?;
        let sd_u32 = to_u32(params.stride[0], "avg_pool3d_bwd sd")?;
        let sh_u32 = to_u32(params.stride[1], "avg_pool3d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[2], "avg_pool3d_bwd sw")?;
        let pd_u32 = to_u32(params.padding[0], "avg_pool3d_bwd pd")?;
        let ph_u32 = to_u32(params.padding[1], "avg_pool3d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[2], "avg_pool3d_bwd pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (cu, hit) = self.launch_cached_kernel(
            "avg_pool3d_bwd_float",
            AVG_POOL3D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_u32(k, 10, kd_u32)?;
                ctx.set_arg_u32(k, 11, kh_u32)?;
                ctx.set_arg_u32(k, 12, kw_u32)?;
                ctx.set_arg_u32(k, 13, sd_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, pd_u32)?;
                ctx.set_arg_u32(k, 17, ph_u32)?;
                ctx.set_arg_u32(k, 18, pw_u32)?;
                ctx.set_arg_u32(k, 19, cip_u32)?;
                ctx.set_arg_i32(k, 20, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_avg_pool3d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 3],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_avg_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_avg_pool3d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool3d planes")?;
        let di_u32 = to_u32(d_in, "adaptive_avg_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "adaptive_avg_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "adaptive_avg_pool3d W_in")?;
        let do_u32 = to_u32(output_size[0], "adaptive_avg_pool3d D_out")?;
        let ho_u32 = to_u32(output_size[1], "adaptive_avg_pool3d H_out")?;
        let wo_u32 = to_u32(output_size[2], "adaptive_avg_pool3d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool3d_fwd_float",
            ADAPTIVE_AVG_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    pub fn run_adaptive_avg_pool3d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_pool3d_backward(&grad_out, in_shape, "adaptive_avg_pool3d_backward")?;
        let in_numel = in_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        if in_numel == 0 || out_numel == 0 {
            let bytes = checked_bytes(
                in_numel,
                grad_out.dtype.byte_size(),
                "adaptive_avg_pool3d_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, d_in, h_in, w_in, d_out, h_out, w_out) = if in_shape.rank() == 4 {
            (
                in_d[0], in_d[1], in_d[2], in_d[3], go_d[1], go_d[2], go_d[3],
            )
        } else {
            (
                in_d[0] * in_d[1],
                in_d[2],
                in_d[3],
                in_d[4],
                go_d[2],
                go_d[3],
                go_d[4],
            )
        };

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool3d_backward",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool3d_bwd planes")?;
        let di_u32 = to_u32(d_in, "adaptive_avg_pool3d_bwd D_in")?;
        let hi_u32 = to_u32(h_in, "adaptive_avg_pool3d_bwd H_in")?;
        let wi_u32 = to_u32(w_in, "adaptive_avg_pool3d_bwd W_in")?;
        let do_u32 = to_u32(d_out, "adaptive_avg_pool3d_bwd D_out")?;
        let ho_u32 = to_u32(h_out, "adaptive_avg_pool3d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_avg_pool3d_bwd W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool3d_bwd_float",
            ADAPTIVE_AVG_POOL3D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, di_u32)?;
                ctx.set_arg_u32(k, 5, hi_u32)?;
                ctx.set_arg_u32(k, 6, wi_u32)?;
                ctx.set_arg_u32(k, 7, do_u32)?;
                ctx.set_arg_u32(k, 8, ho_u32)?;
                ctx.set_arg_u32(k, 9, wo_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    pub fn run_adaptive_max_pool3d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 3],
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool3d(&x, output_size, "adaptive_max_pool3d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let dims = x.shape.dims();
        let (planes, d_in, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (dims[0] * dims[1], dims[2], dims[3], dims[4])
        };
        let in_dhw = d_in
            .checked_mul(h_in)
            .and_then(|v| v.checked_mul(w_in))
            .ok_or_else(|| {
                FireError::InvalidArgument("adaptive_max_pool3d spatial volume overflow".into())
            })?;
        if in_dhw > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "adaptive_max_pool3d spatial volume {in_dhw} exceeds i32::MAX"
            )));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_max_pool3d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "adaptive_max_pool3d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "adaptive_max_pool3d planes")?;
        let di_u32 = to_u32(d_in, "adaptive_max_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "adaptive_max_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "adaptive_max_pool3d W_in")?;
        let do_u32 = to_u32(output_size[0], "adaptive_max_pool3d D_out")?;
        let ho_u32 = to_u32(output_size[1], "adaptive_max_pool3d H_out")?;
        let wo_u32 = to_u32(output_size[2], "adaptive_max_pool3d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool3d_fwd_float",
            ADAPTIVE_MAX_POOL3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, di_u32)?;
                ctx.set_arg_u32(k, 6, hi_u32)?;
                ctx.set_arg_u32(k, 7, wi_u32)?;
                ctx.set_arg_u32(k, 8, do_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    pub fn run_max_unpool2d(
        &self,
        x: TensorView<'_>,
        indices: TensorView<'_>,
        params: MaxUnpool2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_max_unpool2d(&x, &indices, params)?;
        let is_i64 = index_is_i64(indices.dtype, "max_unpool2d")?;
        let total_in = x.shape.checked_numel()?;
        let total_out = out_shape.checked_numel()?;
        if total_in == 0 {
            let bytes = checked_bytes(total_out, x.dtype.byte_size(), "max_unpool2d out")?;
            return Ok((out_shape, self.pool.alloc_zeroed(bytes)?, 0, true));
        }

        let dims = x.shape.dims();
        let out_d = out_shape.dims();
        let (in_hw, out_hw) = if x.shape.rank() == 3 {
            (dims[1] * dims[2], out_d[1] * out_d[2])
        } else {
            (dims[2] * dims[3], out_d[2] * out_d[3])
        };
        if out_hw == 0 {
            return Err(FireError::OutOfBounds(
                "max_unpool2d index out of bounds for empty output spatial plane".into(),
            ));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let out_f32 =
            self.pool
                .alloc_zeroed(checked_bytes(total_out, 4, "max_unpool2d out_f32")?)?;
        let out_mem = require_raw_mem(&out_f32)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let total_u32 = to_u32(total_in, "max_unpool2d total_in")?;
        let in_ps_u32 = to_u32(in_hw, "max_unpool2d in_plane")?;
        let out_ps_u32 = to_u32(out_hw, "max_unpool2d out_plane")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_unpool2d_fwd_f32",
            MAX_UNPOOL2D_FWD_F32_SRC,
            &[total_in],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, err_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, in_ps_u32)?;
                ctx.set_arg_u32(k, 8, out_ps_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&err_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "max_unpool2d index out of bounds for H_out*W_out={out_hw}"
            )));
        }
        if x.dtype == DType::F32 {
            return Ok((out_shape, out_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&out_f32, total_out, x.dtype)?;
        Ok((out_shape, casted, cu + cu2, hit && hit2))
    }

    pub fn run_max_unpool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
        params: MaxUnpool2dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_max_unpool2d_backward(&grad_out, &indices, in_shape, params)?;
        let is_i64 = index_is_i64(indices.dtype, "max_unpool2d_backward")?;
        let total_in = in_shape.checked_numel()?;
        if total_in == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let in_d = in_shape.dims();
        let out_d = out_shape.dims();
        let (in_hw, out_hw) = if in_shape.rank() == 3 {
            (in_d[1] * in_d[2], out_d[1] * out_d[2])
        } else {
            (in_d[2] * in_d[3], out_d[2] * out_d[3])
        };
        if out_hw == 0 {
            return Err(FireError::OutOfBounds(
                "max_unpool2d_backward index out of bounds for empty output spatial plane".into(),
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in = self.pool.alloc_uninit(checked_bytes(
            total_in,
            grad_out.dtype.byte_size(),
            "max_unpool2d_backward grad_in",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let total_u32 = to_u32(total_in, "max_unpool2d_bwd total_in")?;
        let in_ps_u32 = to_u32(in_hw, "max_unpool2d_bwd in_plane")?;
        let out_ps_u32 = to_u32(out_hw, "max_unpool2d_bwd out_plane")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_unpool2d_bwd_float",
            MAX_UNPOOL2D_BWD_SRC,
            &[total_in],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, err_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, in_ps_u32)?;
                ctx.set_arg_u32(k, 8, out_ps_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&err_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "max_unpool2d_backward index out of bounds for H_out*W_out={out_hw}"
            )));
        }
        Ok((grad_in, cu, hit))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{require_igpu, StorageBuffer};
    use fire_types::Strides;

    #[test]
    fn test_m6_igpu_max_pool3d_backward_zero_batch_large_spatial_no_overflow() {
        if !crate::igpu_is_available() {
            return;
        }
        let ctx = require_igpu().expect("igpu ctx");
        let in_shape = Shape::new(&[0, 1, 1_000_000_000, 1_000_000_000, 1_000_000_000]);
        let go_shape = Shape::new(&[0, 1, 500_000_000, 500_000_000, 500_000_000]);
        let go_strides = Strides::contiguous(&go_shape);
        let go_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).unwrap());
        let idx_buf = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).unwrap());
        let vgo = TensorView {
            buf: &go_buf,
            shape: &go_shape,
            strides: &go_strides,
            offset: 0,
            dtype: DType::F32,
        };
        let vidx = TensorView {
            buf: &idx_buf,
            shape: &go_shape,
            strides: &go_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let (out, _, _) = ctx
            .run_max_pool3d_backward(vgo, vidx, &in_shape, "max_pool3d_backward")
            .expect("iGPU zero-batch 5D max_pool3d_backward must not overflow");
        assert_eq!(out.len(), 0);
    }
}
