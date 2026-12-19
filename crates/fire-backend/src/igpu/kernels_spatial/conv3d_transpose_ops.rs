use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::spatial_ext::{
    checked_bytes, validate_conv3d, validate_conv3d_backward, validate_conv_transpose1d,
    validate_conv_transpose1d_backward, validate_conv_transpose2d,
    validate_conv_transpose2d_backward, validate_conv_transpose3d,
    validate_conv_transpose3d_backward, Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams,
    ConvTranspose3dParams,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{float_dtype_code, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use super::conv3d_transpose_src::{
    CONV3D_BWD_W_SRC, CONV3D_BWD_X_SRC, CONV3D_FWD_SRC, CONV_BWD_BIAS_SPATIAL_SRC,
    CONV_FILL_BIAS_SPATIAL_SRC, CONV_T1D_BWD_W_SRC, CONV_T1D_BWD_X_SRC, CONV_T1D_FWD_SRC,
    CONV_T2D_BWD_W_SRC, CONV_T2D_BWD_X_SRC, CONV_T2D_FWD_SRC, CONV_T3D_BWD_W_SRC,
    CONV_T3D_BWD_X_SRC, CONV_T3D_FWD_SRC,
};

impl IgpuContext {
    #[allow(clippy::too_many_arguments)]
    fn fill_conv_bias_only(
        &self,
        bias: Option<TensorView<'_>>,
        n: usize,
        c_out: usize,
        spatial: usize,
        dtype: DType,
        dtype_code: i32,
        ctx_label: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let total = n
            .checked_mul(c_out)
            .and_then(|v| v.checked_mul(spatial))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("{ctx_label}: output numel overflow"))
            })?;
        let out_bytes = checked_bytes(total, dtype.byte_size(), ctx_label)?;
        let Some(bv) = bias else {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        };
        let (b_mem, b_off, _bt) = self.ensure_contiguous_igpu(bv)?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(n, "conv_fill_bias N")?;
        let co_u32 = to_u32(c_out, "conv_fill_bias C_out")?;
        let sp_u32 = to_u32(spatial, "conv_fill_bias spatial")?;
        let (cu, hit) = self.launch_cached_kernel(
            "conv_fill_bias_spatial_float",
            CONV_FILL_BIAS_SPATIAL_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, b_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, b_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, co_u32)?;
                ctx.set_arg_u32(k, 5, sp_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs 3D convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv3d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: Conv3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv3d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv3d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) =
                self.fill_conv_bias_only(bias, n, c_out, spatial, x.dtype, dtype_code, "conv3d")?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self
            .pool
            .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "conv3d")?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv3d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv3d C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv3d D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv3d H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv3d W_in")?;
        let co_u32 = to_u32(w.shape.dims()[0], "conv3d C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv3d K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv3d K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv3d K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv3d D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv3d H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv3d W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv3d pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv3d dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv3d dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv3d dw")?;
        let grp_u32 = to_u32(params.groups, "conv3d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv3d_fwd_float",
            CONV3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, di_u32)?;
                ctx.set_arg_u32(k, 11, hi_u32)?;
                ctx.set_arg_u32(k, 12, wi_u32)?;
                ctx.set_arg_u32(k, 13, co_u32)?;
                ctx.set_arg_u32(k, 14, kd_u32)?;
                ctx.set_arg_u32(k, 15, kh_u32)?;
                ctx.set_arg_u32(k, 16, kw_u32)?;
                ctx.set_arg_u32(k, 17, do_u32)?;
                ctx.set_arg_u32(k, 18, ho_u32)?;
                ctx.set_arg_u32(k, 19, wo_u32)?;
                ctx.set_arg_u32(k, 20, sd_u32)?;
                ctx.set_arg_u32(k, 21, sh_u32)?;
                ctx.set_arg_u32(k, 22, sw_u32)?;
                ctx.set_arg_u32(k, 23, pd_u32)?;
                ctx.set_arg_u32(k, 24, ph_u32)?;
                ctx.set_arg_u32(k, 25, pw_u32)?;
                ctx.set_arg_u32(k, 26, dd_u32)?;
                ctx.set_arg_u32(k, 27, dh_u32)?;
                ctx.set_arg_u32(k, 28, dw_u32)?;
                ctx.set_arg_u32(k, 29, grp_u32)?;
                ctx.set_arg_i32(k, 30, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 3D convolution backward natively on iGPU returning `(grad_x, grad_w, Option<grad_bias>, compile_us, hit)`.
    pub fn run_conv3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv3dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = w.shape.dims()[0];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx =
                self.pool
                    .alloc_zeroed(checked_bytes(x_numel, elem_size, "conv3d_backward gx")?)?;
            let gw =
                self.pool
                    .alloc_zeroed(checked_bytes(w_numel, elem_size, "conv3d_backward gw")?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv3d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv3d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv3d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv3d_bwd C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv3d_bwd D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv3d_bwd H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv3d_bwd W_in")?;
        let co_u32 = to_u32(c_out, "conv3d_bwd C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv3d_bwd K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv3d_bwd K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv3d_bwd K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv3d_bwd D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv3d_bwd H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv3d_bwd W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv3d_bwd sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv3d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv3d_bwd sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv3d_bwd pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv3d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv3d_bwd pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv3d_bwd dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv3d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv3d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv3d_bwd groups")?;

        let gx =
            self.pool
                .alloc_uninit(checked_bytes(x_numel, elem_size, "conv3d_backward gx")?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv3d_bwd_x_float",
            CONV3D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let gw =
            self.pool
                .alloc_uninit(checked_bytes(w_numel, elem_size, "conv3d_backward gw")?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv3d_bwd_w_float",
            CONV3D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let spatial = out_shape.dims()[2] * out_shape.dims()[3] * out_shape.dims()[4];
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn run_conv_bwd_bias_spatial(
        &self,
        go_mem: crate::igpu::ffi::ClMem,
        go_off: u32,
        n_u32: u32,
        c_out: usize,
        spatial: usize,
        elem_size: usize,
        dtype_code: i32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if c_out == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let gb_buf = self
            .pool
            .alloc_uninit(checked_bytes(c_out, elem_size, "conv_bwd_bias")?)?;
        let gb_mem = require_raw_mem(&gb_buf)?;
        let co_u32 = to_u32(c_out, "conv_bwd_bias C_out")?;
        let sp_u32 = to_u32(spatial, "conv_bwd_bias spatial")?;
        let (cu, hit) = self.launch_cached_kernel(
            "conv_bwd_bias_spatial_float",
            CONV_BWD_BIAS_SPATIAL_SRC,
            &[c_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gb_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, co_u32)?;
                ctx.set_arg_u32(k, 5, sp_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((gb_buf, cu, hit))
    }

    /// Runs 1D transposed convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv_transpose1d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: ConvTranspose1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv_transpose1d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv_t1d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) = self.fill_conv_bias_only(
                bias,
                n,
                c_out,
                spatial,
                x.dtype,
                dtype_code,
                "conv_transpose1d",
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "conv_transpose1d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t1d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t1d C_in")?;
        let li_u32 = to_u32(x.shape.dims()[2], "conv_t1d L_in")?;
        let co_u32 = to_u32(out_shape.dims()[1], "conv_t1d C_out")?;
        let k_u32 = to_u32(w.shape.dims()[2], "conv_t1d K")?;
        let lo_u32 = to_u32(out_shape.dims()[2], "conv_t1d L_out")?;
        let s_u32 = to_u32(params.stride, "conv_t1d stride")?;
        let p_u32 = to_u32(params.padding, "conv_t1d padding")?;
        let d_u32 = to_u32(params.dilation, "conv_t1d dilation")?;
        let g_u32 = to_u32(params.groups, "conv_t1d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv_t1d_fwd_float",
            CONV_T1D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, li_u32)?;
                ctx.set_arg_u32(k, 11, co_u32)?;
                ctx.set_arg_u32(k, 12, k_u32)?;
                ctx.set_arg_u32(k, 13, lo_u32)?;
                ctx.set_arg_u32(k, 14, s_u32)?;
                ctx.set_arg_u32(k, 15, p_u32)?;
                ctx.set_arg_u32(k, 16, d_u32)?;
                ctx.set_arg_u32(k, 17, g_u32)?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 1D transposed convolution backward natively on iGPU.
    pub fn run_conv_transpose1d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose1dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv_transpose1d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = out_shape.dims()[1];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(checked_bytes(
                x_numel,
                elem_size,
                "conv_transpose1d_backward gx",
            )?)?;
            let gw = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                elem_size,
                "conv_transpose1d_backward gw",
            )?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose1d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv_t1d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t1d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t1d_bwd C_in")?;
        let li_u32 = to_u32(x.shape.dims()[2], "conv_t1d_bwd L_in")?;
        let co_u32 = to_u32(c_out, "conv_t1d_bwd C_out")?;
        let k_u32 = to_u32(w.shape.dims()[2], "conv_t1d_bwd K")?;
        let lo_u32 = to_u32(out_shape.dims()[2], "conv_t1d_bwd L_out")?;
        let s_u32 = to_u32(params.stride, "conv_t1d_bwd stride")?;
        let p_u32 = to_u32(params.padding, "conv_t1d_bwd padding")?;
        let d_u32 = to_u32(params.dilation, "conv_t1d_bwd dilation")?;
        let g_u32 = to_u32(params.groups, "conv_t1d_bwd groups")?;

        let gx = self.pool.alloc_uninit(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose1d_backward gx",
        )?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv_t1d_bwd_x_float",
            CONV_T1D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, li_u32)?;
                ctx.set_arg_u32(k, 8, co_u32)?;
                ctx.set_arg_u32(k, 9, k_u32)?;
                ctx.set_arg_u32(k, 10, lo_u32)?;
                ctx.set_arg_u32(k, 11, s_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, d_u32)?;
                ctx.set_arg_u32(k, 14, g_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose1d_backward gw",
        )?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv_t1d_bwd_w_float",
            CONV_T1D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, li_u32)?;
                ctx.set_arg_u32(k, 8, co_u32)?;
                ctx.set_arg_u32(k, 9, k_u32)?;
                ctx.set_arg_u32(k, 10, lo_u32)?;
                ctx.set_arg_u32(k, 11, s_u32)?;
                ctx.set_arg_u32(k, 12, p_u32)?;
                ctx.set_arg_u32(k, 13, d_u32)?;
                ctx.set_arg_u32(k, 14, g_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem,
                go_off,
                n_u32,
                c_out,
                out_shape.dims()[2],
                elem_size,
                dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 2D transposed convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv_transpose2d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: ConvTranspose2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv_transpose2d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv_t2d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) = self.fill_conv_bias_only(
                bias,
                n,
                c_out,
                spatial,
                x.dtype,
                dtype_code,
                "conv_transpose2d",
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "conv_transpose2d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t2d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t2d C_in")?;
        let hi_u32 = to_u32(x.shape.dims()[2], "conv_t2d H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[3], "conv_t2d W_in")?;
        let co_u32 = to_u32(out_shape.dims()[1], "conv_t2d C_out")?;
        let kh_u32 = to_u32(w.shape.dims()[2], "conv_t2d K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[3], "conv_t2d K_w")?;
        let ho_u32 = to_u32(out_shape.dims()[2], "conv_t2d H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[3], "conv_t2d W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv_t2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv_t2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv_t2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv_t2d pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv_t2d dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv_t2d dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t2d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv_t2d_fwd_float",
            CONV_T2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, hi_u32)?;
                ctx.set_arg_u32(k, 11, wi_u32)?;
                ctx.set_arg_u32(k, 12, co_u32)?;
                ctx.set_arg_u32(k, 13, kh_u32)?;
                ctx.set_arg_u32(k, 14, kw_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sh_u32)?;
                ctx.set_arg_u32(k, 18, sw_u32)?;
                ctx.set_arg_u32(k, 19, ph_u32)?;
                ctx.set_arg_u32(k, 20, pw_u32)?;
                ctx.set_arg_u32(k, 21, dh_u32)?;
                ctx.set_arg_u32(k, 22, dw_u32)?;
                ctx.set_arg_u32(k, 23, grp_u32)?;
                ctx.set_arg_i32(k, 24, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 2D transposed convolution backward natively on iGPU.
    pub fn run_conv_transpose2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose2dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = out_shape.dims()[1];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(checked_bytes(
                x_numel,
                elem_size,
                "conv_transpose2d_backward gx",
            )?)?;
            let gw = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                elem_size,
                "conv_transpose2d_backward gw",
            )?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose2d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv_t2d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t2d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t2d_bwd C_in")?;
        let hi_u32 = to_u32(x.shape.dims()[2], "conv_t2d_bwd H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[3], "conv_t2d_bwd W_in")?;
        let co_u32 = to_u32(c_out, "conv_t2d_bwd C_out")?;
        let kh_u32 = to_u32(w.shape.dims()[2], "conv_t2d_bwd K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[3], "conv_t2d_bwd K_w")?;
        let ho_u32 = to_u32(out_shape.dims()[2], "conv_t2d_bwd H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[3], "conv_t2d_bwd W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv_t2d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv_t2d_bwd sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv_t2d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv_t2d_bwd pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv_t2d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv_t2d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t2d_bwd groups")?;

        let gx = self.pool.alloc_uninit(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose2d_backward gx",
        )?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv_t2d_bwd_x_float",
            CONV_T2D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, hi_u32)?;
                ctx.set_arg_u32(k, 8, wi_u32)?;
                ctx.set_arg_u32(k, 9, co_u32)?;
                ctx.set_arg_u32(k, 10, kh_u32)?;
                ctx.set_arg_u32(k, 11, kw_u32)?;
                ctx.set_arg_u32(k, 12, ho_u32)?;
                ctx.set_arg_u32(k, 13, wo_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, ph_u32)?;
                ctx.set_arg_u32(k, 17, pw_u32)?;
                ctx.set_arg_u32(k, 18, dh_u32)?;
                ctx.set_arg_u32(k, 19, dw_u32)?;
                ctx.set_arg_u32(k, 20, grp_u32)?;
                ctx.set_arg_i32(k, 21, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose2d_backward gw",
        )?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv_t2d_bwd_w_float",
            CONV_T2D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, hi_u32)?;
                ctx.set_arg_u32(k, 8, wi_u32)?;
                ctx.set_arg_u32(k, 9, co_u32)?;
                ctx.set_arg_u32(k, 10, kh_u32)?;
                ctx.set_arg_u32(k, 11, kw_u32)?;
                ctx.set_arg_u32(k, 12, ho_u32)?;
                ctx.set_arg_u32(k, 13, wo_u32)?;
                ctx.set_arg_u32(k, 14, sh_u32)?;
                ctx.set_arg_u32(k, 15, sw_u32)?;
                ctx.set_arg_u32(k, 16, ph_u32)?;
                ctx.set_arg_u32(k, 17, pw_u32)?;
                ctx.set_arg_u32(k, 18, dh_u32)?;
                ctx.set_arg_u32(k, 19, dw_u32)?;
                ctx.set_arg_u32(k, 20, grp_u32)?;
                ctx.set_arg_i32(k, 21, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem,
                go_off,
                n_u32,
                c_out,
                out_shape.dims()[2] * out_shape.dims()[3],
                elem_size,
                dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 3D transposed convolution forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_conv_transpose3d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: ConvTranspose3dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_conv_transpose3d(&x, &w, bias.as_ref(), params)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv_t3d total")?;
        if x.shape.numel() == 0 || w.shape.numel() == 0 {
            let n = out_shape.dims()[0];
            let c_out = out_shape.dims()[1];
            let spatial = total / (n * c_out);
            let (out, cu, hit) = self.fill_conv_bias_only(
                bias,
                n,
                c_out,
                spatial,
                x.dtype,
                dtype_code,
                "conv_transpose3d",
            )?;
            return Ok((out_shape, out, cu, hit));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;
        let (b_mem, b_off, has_bias, _bt) = match bias {
            Some(bv) => {
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, bt)
            }
            None => (w_mem, 0u32, 0u32, None),
        };

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "conv_transpose3d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t3d N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t3d C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv_t3d D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv_t3d H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv_t3d W_in")?;
        let co_u32 = to_u32(out_shape.dims()[1], "conv_t3d C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv_t3d K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv_t3d K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv_t3d K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv_t3d D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv_t3d H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv_t3d W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv_t3d sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv_t3d sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv_t3d sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv_t3d pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv_t3d ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv_t3d pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv_t3d dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv_t3d dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv_t3d dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t3d groups")?;

        let (cu, hit) = self.launch_cached_kernel(
            "conv_t3d_fwd_float",
            CONV_T3D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_bias)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, ci_u32)?;
                ctx.set_arg_u32(k, 10, di_u32)?;
                ctx.set_arg_u32(k, 11, hi_u32)?;
                ctx.set_arg_u32(k, 12, wi_u32)?;
                ctx.set_arg_u32(k, 13, co_u32)?;
                ctx.set_arg_u32(k, 14, kd_u32)?;
                ctx.set_arg_u32(k, 15, kh_u32)?;
                ctx.set_arg_u32(k, 16, kw_u32)?;
                ctx.set_arg_u32(k, 17, do_u32)?;
                ctx.set_arg_u32(k, 18, ho_u32)?;
                ctx.set_arg_u32(k, 19, wo_u32)?;
                ctx.set_arg_u32(k, 20, sd_u32)?;
                ctx.set_arg_u32(k, 21, sh_u32)?;
                ctx.set_arg_u32(k, 22, sw_u32)?;
                ctx.set_arg_u32(k, 23, pd_u32)?;
                ctx.set_arg_u32(k, 24, ph_u32)?;
                ctx.set_arg_u32(k, 25, pw_u32)?;
                ctx.set_arg_u32(k, 26, dd_u32)?;
                ctx.set_arg_u32(k, 27, dh_u32)?;
                ctx.set_arg_u32(k, 28, dw_u32)?;
                ctx.set_arg_u32(k, 29, grp_u32)?;
                ctx.set_arg_i32(k, 30, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs 3D transposed convolution backward natively on iGPU.
    pub fn run_conv_transpose3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose3dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv_transpose3d_backward(&grad_out, &x, &w, params)?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let c_out = out_shape.dims()[1];
        if go_numel == 0 || x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(checked_bytes(
                x_numel,
                elem_size,
                "conv_transpose3d_backward gx",
            )?)?;
            let gw = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                elem_size,
                "conv_transpose3d_backward gw",
            )?)?;
            if !has_bias {
                return Ok((gx, gw, None, 0, true));
            }
            if go_numel == 0 {
                let gb = self.pool.alloc_zeroed(checked_bytes(
                    c_out,
                    elem_size,
                    "conv_transpose3d_backward gb",
                )?)?;
                return Ok((gx, gw, Some(gb), 0, true));
            }
            let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
            let n = out_shape.dims()[0];
            let n_u32 = to_u32(n, "conv_t3d_bwd N")?;
            let spatial = go_numel / (n * c_out);
            let (gb, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            return Ok((gx, gw, Some(gb), cu_b, hit_b));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let n_u32 = to_u32(x.shape.dims()[0], "conv_t3d_bwd N")?;
        let ci_u32 = to_u32(x.shape.dims()[1], "conv_t3d_bwd C_in")?;
        let di_u32 = to_u32(x.shape.dims()[2], "conv_t3d_bwd D_in")?;
        let hi_u32 = to_u32(x.shape.dims()[3], "conv_t3d_bwd H_in")?;
        let wi_u32 = to_u32(x.shape.dims()[4], "conv_t3d_bwd W_in")?;
        let co_u32 = to_u32(c_out, "conv_t3d_bwd C_out")?;
        let kd_u32 = to_u32(w.shape.dims()[2], "conv_t3d_bwd K_d")?;
        let kh_u32 = to_u32(w.shape.dims()[3], "conv_t3d_bwd K_h")?;
        let kw_u32 = to_u32(w.shape.dims()[4], "conv_t3d_bwd K_w")?;
        let do_u32 = to_u32(out_shape.dims()[2], "conv_t3d_bwd D_out")?;
        let ho_u32 = to_u32(out_shape.dims()[3], "conv_t3d_bwd H_out")?;
        let wo_u32 = to_u32(out_shape.dims()[4], "conv_t3d_bwd W_out")?;
        let sd_u32 = to_u32(params.stride[0], "conv_t3d_bwd sd")?;
        let sh_u32 = to_u32(params.stride[1], "conv_t3d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[2], "conv_t3d_bwd sw")?;
        let pd_u32 = to_u32(params.padding[0], "conv_t3d_bwd pd")?;
        let ph_u32 = to_u32(params.padding[1], "conv_t3d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[2], "conv_t3d_bwd pw")?;
        let dd_u32 = to_u32(params.dilation[0], "conv_t3d_bwd dd")?;
        let dh_u32 = to_u32(params.dilation[1], "conv_t3d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[2], "conv_t3d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv_t3d_bwd groups")?;

        let gx = self.pool.alloc_uninit(checked_bytes(
            x_numel,
            elem_size,
            "conv_transpose3d_backward gx",
        )?)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv_t3d_bwd_x_float",
            CONV_T3D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(checked_bytes(
            w_numel,
            elem_size,
            "conv_transpose3d_backward gw",
        )?)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv_t3d_bwd_w_float",
            CONV_T3D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, ci_u32)?;
                ctx.set_arg_u32(k, 7, di_u32)?;
                ctx.set_arg_u32(k, 8, hi_u32)?;
                ctx.set_arg_u32(k, 9, wi_u32)?;
                ctx.set_arg_u32(k, 10, co_u32)?;
                ctx.set_arg_u32(k, 11, kd_u32)?;
                ctx.set_arg_u32(k, 12, kh_u32)?;
                ctx.set_arg_u32(k, 13, kw_u32)?;
                ctx.set_arg_u32(k, 14, do_u32)?;
                ctx.set_arg_u32(k, 15, ho_u32)?;
                ctx.set_arg_u32(k, 16, wo_u32)?;
                ctx.set_arg_u32(k, 17, sd_u32)?;
                ctx.set_arg_u32(k, 18, sh_u32)?;
                ctx.set_arg_u32(k, 19, sw_u32)?;
                ctx.set_arg_u32(k, 20, pd_u32)?;
                ctx.set_arg_u32(k, 21, ph_u32)?;
                ctx.set_arg_u32(k, 22, pw_u32)?;
                ctx.set_arg_u32(k, 23, dd_u32)?;
                ctx.set_arg_u32(k, 24, dh_u32)?;
                ctx.set_arg_u32(k, 25, dw_u32)?;
                ctx.set_arg_u32(k, 26, grp_u32)?;
                ctx.set_arg_i32(k, 27, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let spatial = out_shape.dims()[2] * out_shape.dims()[3] * out_shape.dims()[4];
            let (gb_buf, cu_b, hit_b) = self.run_conv_bwd_bias_spatial(
                go_mem, go_off, n_u32, c_out, spatial, elem_size, dtype_code,
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }
}
