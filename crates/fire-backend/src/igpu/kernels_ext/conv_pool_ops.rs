use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::conv_pool::{
    validate_avg_pool2d_backward, validate_conv1d, validate_conv1d_backward, validate_conv2d,
    validate_conv2d_backward, validate_max_pool2d_backward, validate_pad, validate_pool2d,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, pack_u32_8, require_igpu_buf, require_raw_mem, to_i32, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::{Conv1dParams, Conv2dParams, Pool2dParams, TensorView};

use super::conv_pool_src::{
    AVG_POOL2D_BWD_SRC, AVG_POOL2D_FWD_SRC, CONV1D_BWD_W_SRC, CONV1D_BWD_X_SRC, CONV1D_FWD_SRC,
    CONV2D_BWD_W_SRC, CONV2D_BWD_X_SRC, CONV2D_FWD_SRC, CONV_BWD_BIAS_SRC, MAX_POOL2D_BWD_F32_SRC,
    MAX_POOL2D_FWD_SRC, PAD_CONST_ND_SRC, PAD_CONST_SRC,
};

impl IgpuContext {
    /// Runs 1D convolution forward natively on iGPU (`F32`/`F16`/`BF16`, groups, stride, padding, dilation).
    pub fn run_conv1d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: Conv1dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv1d(&x, &w, bias.as_ref(), params)?;
        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let l_in = x.shape.dims()[2];
        let c_out = w.shape.dims()[0];
        let k = w.shape.dims()[2];
        let l_out = out_shape.dims()[2];
        let total = out_shape.numel();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv1d total")?;

        let empty_in = x.shape.numel() == 0 || w.shape.numel() == 0;
        if empty_in && bias.is_none() {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(total * elem_size)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _xt, w_mem, w_off, _wt, b_mem, b_off, has_bias, _bt) = if empty_in {
            let bv = bias.ok_or_else(|| FireError::BackendError("conv1d missing bias".into()))?;
            let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
            (bm, 0u32, None, bm, 0u32, None, bm, bo, 1u32, bt)
        } else {
            let (xm, xo, xt) = self.ensure_contiguous_igpu(x)?;
            let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
            let (bm, bo, hb, bt) = match bias {
                Some(bv) => {
                    let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                    (bm, bo, 1u32, bt)
                }
                None => (wm, 0u32, 0u32, None),
            };
            (xm, xo, xt, wm, wo, wt, bm, bo, hb, bt)
        };

        let out = self.pool.alloc_uninit(total * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(n, "conv1d N")?;
        let c_in_u32 = to_u32(c_in, "conv1d C_in")?;
        let l_in_u32 = to_u32(l_in, "conv1d L_in")?;
        let c_out_u32 = to_u32(c_out, "conv1d C_out")?;
        let k_u32 = to_u32(k, "conv1d K")?;
        let l_out_u32 = to_u32(l_out, "conv1d L_out")?;
        let stride_u32 = to_u32(params.stride, "conv1d stride")?;
        let pad_u32 = to_u32(params.padding, "conv1d padding")?;
        let dil_u32 = to_u32(params.dilation, "conv1d dilation")?;
        let grp_u32 = to_u32(params.groups, "conv1d groups")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "conv1d_fwd_float",
            CONV1D_FWD_SRC,
            &[total],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, w_mem)?;
                ctx.set_arg_mem(kh, 2, b_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, w_off)?;
                ctx.set_arg_u32(kh, 6, b_off)?;
                ctx.set_arg_u32(kh, 7, has_bias)?;
                ctx.set_arg_u32(kh, 8, n_u32)?;
                ctx.set_arg_u32(kh, 9, c_in_u32)?;
                ctx.set_arg_u32(kh, 10, l_in_u32)?;
                ctx.set_arg_u32(kh, 11, c_out_u32)?;
                ctx.set_arg_u32(kh, 12, k_u32)?;
                ctx.set_arg_u32(kh, 13, l_out_u32)?;
                ctx.set_arg_u32(kh, 14, stride_u32)?;
                ctx.set_arg_u32(kh, 15, pad_u32)?;
                ctx.set_arg_u32(kh, 16, dil_u32)?;
                ctx.set_arg_u32(kh, 17, grp_u32)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 1D convolution backward natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_conv1d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv1dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let expected_go = validate_conv1d_backward(&grad_out, &x, &w, params)?;

        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let l_in = x.shape.dims()[2];
        let c_out = w.shape.dims()[0];
        let k = w.shape.dims()[2];
        let l_out = expected_go.dims()[2];
        let x_numel = x.shape.numel();
        let w_numel = w.shape.numel();
        let go_numel = grad_out.shape.numel();

        if go_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let gb = if has_bias {
                Some(self.pool.alloc_zeroed(c_out * elem_size)?)
            } else {
                None
            };
            return Ok((gx, gw, gb, 0, true));
        }

        let _ = to_u32(go_numel, "conv1d_bwd go_numel")?;
        let n_u32 = to_u32(n, "conv1d_bwd N")?;
        let c_in_u32 = to_u32(c_in, "conv1d_bwd C_in")?;
        let l_in_u32 = to_u32(l_in, "conv1d_bwd L_in")?;
        let c_out_u32 = to_u32(c_out, "conv1d_bwd C_out")?;
        let k_u32 = to_u32(k, "conv1d_bwd K")?;
        let l_out_u32 = to_u32(l_out, "conv1d_bwd L_out")?;
        let stride_u32 = to_u32(params.stride, "conv1d_bwd stride")?;
        let pad_u32 = to_u32(params.padding, "conv1d_bwd padding")?;
        let dil_u32 = to_u32(params.dilation, "conv1d_bwd dilation")?;
        let grp_u32 = to_u32(params.groups, "conv1d_bwd groups")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        if x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let mut total_cu = 0u64;
            let mut all_hit = true;
            let gb = if has_bias {
                let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
                let gb_mem = require_raw_mem(&gb_buf)?;
                let (cu_b, hit_b) = self.launch_cached_kernel(
                    "conv_bwd_bias_float",
                    CONV_BWD_BIAS_SRC,
                    &[c_out],
                    None,
                    |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, go_mem)?;
                        ctx.set_arg_mem(kh, 1, gb_mem)?;
                        ctx.set_arg_u32(kh, 2, go_off)?;
                        ctx.set_arg_u32(kh, 3, n_u32)?;
                        ctx.set_arg_u32(kh, 4, c_out_u32)?;
                        ctx.set_arg_u32(kh, 5, l_out_u32)?;
                        ctx.set_arg_i32(kh, 6, dtype_code)
                    },
                )?;
                total_cu += cu_b;
                all_hit &= hit_b;
                Some(gb_buf)
            } else {
                None
            };
            return Ok((gx, gw, gb, total_cu, all_hit));
        }

        let _ = to_u32(x_numel, "conv1d_bwd x_numel")?;
        let _ = to_u32(w_numel, "conv1d_bwd w_numel")?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let gx = self.pool.alloc_uninit(x_numel * elem_size)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv1d_bwd_x_float",
            CONV1D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, w_mem)?;
                ctx.set_arg_mem(kh, 2, gx_mem)?;
                ctx.set_arg_u32(kh, 3, go_off)?;
                ctx.set_arg_u32(kh, 4, w_off)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, c_in_u32)?;
                ctx.set_arg_u32(kh, 7, l_in_u32)?;
                ctx.set_arg_u32(kh, 8, c_out_u32)?;
                ctx.set_arg_u32(kh, 9, k_u32)?;
                ctx.set_arg_u32(kh, 10, l_out_u32)?;
                ctx.set_arg_u32(kh, 11, stride_u32)?;
                ctx.set_arg_u32(kh, 12, pad_u32)?;
                ctx.set_arg_u32(kh, 13, dil_u32)?;
                ctx.set_arg_u32(kh, 14, grp_u32)?;
                ctx.set_arg_i32(kh, 15, dtype_code)
            },
        )?;

        let gw = self.pool.alloc_uninit(w_numel * elem_size)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv1d_bwd_w_float",
            CONV1D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, x_mem)?;
                ctx.set_arg_mem(kh, 2, gw_mem)?;
                ctx.set_arg_u32(kh, 3, go_off)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, c_in_u32)?;
                ctx.set_arg_u32(kh, 7, l_in_u32)?;
                ctx.set_arg_u32(kh, 8, c_out_u32)?;
                ctx.set_arg_u32(kh, 9, k_u32)?;
                ctx.set_arg_u32(kh, 10, l_out_u32)?;
                ctx.set_arg_u32(kh, 11, stride_u32)?;
                ctx.set_arg_u32(kh, 12, pad_u32)?;
                ctx.set_arg_u32(kh, 13, dil_u32)?;
                ctx.set_arg_u32(kh, 14, grp_u32)?;
                ctx.set_arg_i32(kh, 15, dtype_code)
            },
        )?;

        let mut total_cu = cu_x + cu_w;
        let mut all_hit = hit_x && hit_w;
        let gb = if has_bias {
            let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
            let gb_mem = require_raw_mem(&gb_buf)?;
            let (cu_b, hit_b) = self.launch_cached_kernel(
                "conv_bwd_bias_float",
                CONV_BWD_BIAS_SRC,
                &[c_out],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, gb_mem)?;
                    ctx.set_arg_u32(kh, 2, go_off)?;
                    ctx.set_arg_u32(kh, 3, n_u32)?;
                    ctx.set_arg_u32(kh, 4, c_out_u32)?;
                    ctx.set_arg_u32(kh, 5, l_out_u32)?;
                    ctx.set_arg_i32(kh, 6, dtype_code)
                },
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 2D convolution forward natively on iGPU (`F32`/`F16`/`BF16`, groups, stride, padding, dilation).
    pub fn run_conv2d(
        &self,
        x: TensorView<'_>,
        w: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        params: Conv2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_conv2d(&x, &w, bias.as_ref(), params)?;
        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let h_in = x.shape.dims()[2];
        let w_in = x.shape.dims()[3];
        let c_out = w.shape.dims()[0];
        let k_h = w.shape.dims()[2];
        let k_w = w.shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let total = out_shape.numel();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "conv2d total")?;

        let empty_in = x.shape.numel() == 0 || w.shape.numel() == 0;
        if empty_in && bias.is_none() {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(total * elem_size)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _xt, w_mem, w_off, _wt, b_mem, b_off, has_bias, _bt) = if empty_in {
            let bv = bias.ok_or_else(|| FireError::BackendError("conv2d missing bias".into()))?;
            let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
            (bm, 0u32, None, bm, 0u32, None, bm, bo, 1u32, bt)
        } else {
            let (xm, xo, xt) = self.ensure_contiguous_igpu(x)?;
            let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
            let (bm, bo, hb, bt) = match bias {
                Some(bv) => {
                    let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                    (bm, bo, 1u32, bt)
                }
                None => (wm, 0u32, 0u32, None),
            };
            (xm, xo, xt, wm, wo, wt, bm, bo, hb, bt)
        };

        let out = self.pool.alloc_uninit(total * elem_size)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(n, "conv2d N")?;
        let c_in_u32 = to_u32(c_in, "conv2d C_in")?;
        let h_in_u32 = to_u32(h_in, "conv2d H_in")?;
        let w_in_u32 = to_u32(w_in, "conv2d W_in")?;
        let c_out_u32 = to_u32(c_out, "conv2d C_out")?;
        let kh_u32 = to_u32(k_h, "conv2d K_h")?;
        let kw_u32 = to_u32(k_w, "conv2d K_w")?;
        let ho_u32 = to_u32(h_out, "conv2d H_out")?;
        let wo_u32 = to_u32(w_out, "conv2d W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv2d pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv2d dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv2d dw")?;
        let grp_u32 = to_u32(params.groups, "conv2d groups")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "conv2d_fwd_float",
            CONV2D_FWD_SRC,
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
                ctx.set_arg_u32(k, 9, c_in_u32)?;
                ctx.set_arg_u32(k, 10, h_in_u32)?;
                ctx.set_arg_u32(k, 11, w_in_u32)?;
                ctx.set_arg_u32(k, 12, c_out_u32)?;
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
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 2D convolution backward natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_conv2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv2dParams,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let expected_go = validate_conv2d_backward(&grad_out, &x, &w, params)?;

        let n = x.shape.dims()[0];
        let c_in = x.shape.dims()[1];
        let h_in = x.shape.dims()[2];
        let w_in = x.shape.dims()[3];
        let c_out = w.shape.dims()[0];
        let k_h = w.shape.dims()[2];
        let k_w = w.shape.dims()[3];
        let h_out = expected_go.dims()[2];
        let w_out = expected_go.dims()[3];
        let x_numel = x.shape.numel();
        let w_numel = w.shape.numel();
        let go_numel = grad_out.shape.numel();

        if go_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let gb = if has_bias {
                Some(self.pool.alloc_zeroed(c_out * elem_size)?)
            } else {
                None
            };
            return Ok((gx, gw, gb, 0, true));
        }

        let _ = to_u32(go_numel, "conv2d_bwd go_numel")?;
        let n_u32 = to_u32(n, "conv2d_bwd N")?;
        let c_in_u32 = to_u32(c_in, "conv2d_bwd C_in")?;
        let h_in_u32 = to_u32(h_in, "conv2d_bwd H_in")?;
        let w_in_u32 = to_u32(w_in, "conv2d_bwd W_in")?;
        let c_out_u32 = to_u32(c_out, "conv2d_bwd C_out")?;
        let kh_u32 = to_u32(k_h, "conv2d_bwd K_h")?;
        let kw_u32 = to_u32(k_w, "conv2d_bwd K_w")?;
        let ho_u32 = to_u32(h_out, "conv2d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "conv2d_bwd W_out")?;
        let sh_u32 = to_u32(params.stride[0], "conv2d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[1], "conv2d_bwd sw")?;
        let ph_u32 = to_u32(params.padding[0], "conv2d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[1], "conv2d_bwd pw")?;
        let dh_u32 = to_u32(params.dilation[0], "conv2d_bwd dh")?;
        let dw_u32 = to_u32(params.dilation[1], "conv2d_bwd dw")?;
        let grp_u32 = to_u32(params.groups, "conv2d_bwd groups")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        if x_numel == 0 || w_numel == 0 {
            let gx = self.pool.alloc_zeroed(x_numel * elem_size)?;
            let gw = self.pool.alloc_zeroed(w_numel * elem_size)?;
            let mut total_cu = 0u64;
            let mut all_hit = true;
            let gb = if has_bias {
                let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
                let gb_mem = require_raw_mem(&gb_buf)?;
                let spatial_u32 = to_u32(h_out * w_out, "conv2d_bwd spatial")?;
                let (cu_b, hit_b) = self.launch_cached_kernel(
                    "conv_bwd_bias_float",
                    CONV_BWD_BIAS_SRC,
                    &[c_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gb_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, c_out_u32)?;
                        ctx.set_arg_u32(k, 5, spatial_u32)?;
                        ctx.set_arg_i32(k, 6, dtype_code)
                    },
                )?;
                total_cu += cu_b;
                all_hit &= hit_b;
                Some(gb_buf)
            } else {
                None
            };
            return Ok((gx, gw, gb, total_cu, all_hit));
        }

        let _ = to_u32(x_numel, "conv2d_bwd x_numel")?;
        let _ = to_u32(w_numel, "conv2d_bwd w_numel")?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(w)?;

        let gx = self.pool.alloc_uninit(x_numel * elem_size)?;
        let gx_mem = require_raw_mem(&gx)?;
        let (cu_x, hit_x) = self.launch_cached_kernel(
            "conv2d_bwd_x_float",
            CONV2D_BWD_X_SRC,
            &[x_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, gx_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, c_in_u32)?;
                ctx.set_arg_u32(k, 7, h_in_u32)?;
                ctx.set_arg_u32(k, 8, w_in_u32)?;
                ctx.set_arg_u32(k, 9, c_out_u32)?;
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

        let gw = self.pool.alloc_uninit(w_numel * elem_size)?;
        let gw_mem = require_raw_mem(&gw)?;
        let (cu_w, hit_w) = self.launch_cached_kernel(
            "conv2d_bwd_w_float",
            CONV2D_BWD_W_SRC,
            &[w_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, c_in_u32)?;
                ctx.set_arg_u32(k, 7, h_in_u32)?;
                ctx.set_arg_u32(k, 8, w_in_u32)?;
                ctx.set_arg_u32(k, 9, c_out_u32)?;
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
            let gb_buf = self.pool.alloc_uninit(c_out * elem_size)?;
            let gb_mem = require_raw_mem(&gb_buf)?;
            let spatial_u32 = to_u32(h_out * w_out, "conv2d_bwd spatial")?;
            let (cu_b, hit_b) = self.launch_cached_kernel(
                "conv_bwd_bias_float",
                CONV_BWD_BIAS_SRC,
                &[c_out],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, gb_mem)?;
                    ctx.set_arg_u32(k, 2, go_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, c_out_u32)?;
                    ctx.set_arg_u32(k, 5, spatial_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?;
            total_cu += cu_b;
            all_hit &= hit_b;
            Some(gb_buf)
        } else {
            None
        };
        Ok((gx, gw, gb, total_cu, all_hit))
    }

    /// Runs 2D max pooling forward natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_max_pool2d(
        &self,
        x: TensorView<'_>,
        params: Pool2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool2d(&x, params)?;
        let n = x.shape.dims()[0];
        let c = x.shape.dims()[1];
        let h = x.shape.dims()[2];
        let w = x.shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let planes = n * c;
        let total = out_shape.numel();
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        let _ = to_u32(total, "max_pool2d total")?;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(total * x.dtype.byte_size())?;
        let idxs = self.pool.alloc_uninit(total * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "max_pool2d planes")?;
        let h_u32 = to_u32(h, "max_pool2d H")?;
        let w_u32 = to_u32(w, "max_pool2d W")?;
        let ho_u32 = to_u32(h_out, "max_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "max_pool2d W_out")?;
        let kh_u32 = to_u32(params.kernel_size[0], "max_pool2d kh")?;
        let kw_u32 = to_u32(params.kernel_size[1], "max_pool2d kw")?;
        let sh_u32 = to_u32(params.stride[0], "max_pool2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "max_pool2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "max_pool2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "max_pool2d pw")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "max_pool2d_fwd_float",
            MAX_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, ho_u32)?;
                ctx.set_arg_u32(k, 8, wo_u32)?;
                ctx.set_arg_u32(k, 9, kh_u32)?;
                ctx.set_arg_u32(k, 10, kw_u32)?;
                ctx.set_arg_u32(k, 11, sh_u32)?;
                ctx.set_arg_u32(k, 12, sw_u32)?;
                ctx.set_arg_u32(k, 13, ph_u32)?;
                ctx.set_arg_u32(k, 14, pw_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, compile_us, hit))
    }

    /// Runs 2D max pooling backward natively on iGPU using portable `atomic_add_f32` accumulation
    /// with atomic out-of-bounds index verification.
    pub fn run_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_max_pool2d_backward(&grad_out, &indices, in_shape, grad_out.dtype)?;
        let h_in = in_shape.dims()[2];
        let w_in = in_shape.dims()[3];
        let h_out = grad_out.shape.dims()[2];
        let w_out = grad_out.shape.dims()[3];

        let in_numel = in_shape.numel();
        let total_out = grad_out.shape.numel();
        if total_out == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(in_numel * grad_out.dtype.byte_size())?,
                0,
                true,
            ));
        }
        let in_plane_size = h_in * w_in;
        if in_plane_size == 0 {
            return Err(FireError::OutOfBounds(
                "max_pool2d_backward index out of bounds for empty spatial plane".into(),
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in_f32 = self.pool.alloc_zeroed(in_numel * 4)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let total_u32 = to_u32(total_out, "max_pool2d_bwd total_out")?;
        let out_ps_u32 = to_u32(h_out * w_out, "max_pool2d_bwd out_plane_size")?;
        let in_ps_u32 = to_u32(in_plane_size, "max_pool2d_bwd in_plane_size")?;

        let (cu, hit) = self.launch_cached_kernel(
            "max_pool2d_bwd_f32",
            MAX_POOL2D_BWD_F32_SRC,
            &[total_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, out_ps_u32)?;
                ctx.set_arg_u32(k, 8, in_ps_u32)?;
                ctx.set_arg_i32(k, 9, 0)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "max_pool2d_backward index out of bounds for plane size {in_plane_size}"
            )));
        }

        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs 2D average pooling forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_avg_pool2d(
        &self,
        x: TensorView<'_>,
        params: Pool2dParams,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pool2d(&x, params)?;
        let n = x.shape.dims()[0];
        let c = x.shape.dims()[1];
        let h = x.shape.dims()[2];
        let w = x.shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let planes = n * c;
        let total = out_shape.numel();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "avg_pool2d total")?;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(total * x.dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "avg_pool2d planes")?;
        let h_u32 = to_u32(h, "avg_pool2d H")?;
        let w_u32 = to_u32(w, "avg_pool2d W")?;
        let ho_u32 = to_u32(h_out, "avg_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool2d W_out")?;
        let kh_u32 = to_u32(params.kernel_size[0], "avg_pool2d kh")?;
        let kw_u32 = to_u32(params.kernel_size[1], "avg_pool2d kw")?;
        let sh_u32 = to_u32(params.stride[0], "avg_pool2d sh")?;
        let sw_u32 = to_u32(params.stride[1], "avg_pool2d sw")?;
        let ph_u32 = to_u32(params.padding[0], "avg_pool2d ph")?;
        let pw_u32 = to_u32(params.padding[1], "avg_pool2d pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (compile_us, hit) = self.launch_cached_kernel(
            "avg_pool2d_fwd_float",
            AVG_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_u32(k, 8, kh_u32)?;
                ctx.set_arg_u32(k, 9, kw_u32)?;
                ctx.set_arg_u32(k, 10, sh_u32)?;
                ctx.set_arg_u32(k, 11, sw_u32)?;
                ctx.set_arg_u32(k, 12, ph_u32)?;
                ctx.set_arg_u32(k, 13, pw_u32)?;
                ctx.set_arg_u32(k, 14, cip_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 2D average pooling backward natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        params: Pool2dParams,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let out_shape = validate_avg_pool2d_backward(&grad_out, in_shape, params)?;
        let n = in_shape.dims()[0];
        let c = in_shape.dims()[1];
        let h = in_shape.dims()[2];
        let w = in_shape.dims()[3];
        let h_out = out_shape.dims()[2];
        let w_out = out_shape.dims()[3];
        let planes = n * c;

        let in_numel = in_shape.numel();
        if in_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if grad_out.shape.numel() == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(in_numel * grad_out.dtype.byte_size())?,
                0,
                true,
            ));
        }
        let _ = to_u32(in_numel, "avg_pool2d_bwd in_numel")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self
            .pool
            .alloc_uninit(in_numel * grad_out.dtype.byte_size())?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "avg_pool2d_bwd planes")?;
        let h_u32 = to_u32(h, "avg_pool2d_bwd H")?;
        let w_u32 = to_u32(w, "avg_pool2d_bwd W")?;
        let ho_u32 = to_u32(h_out, "avg_pool2d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "avg_pool2d_bwd W_out")?;
        let kh_u32 = to_u32(params.kernel_size[0], "avg_pool2d_bwd kh")?;
        let kw_u32 = to_u32(params.kernel_size[1], "avg_pool2d_bwd kw")?;
        let sh_u32 = to_u32(params.stride[0], "avg_pool2d_bwd sh")?;
        let sw_u32 = to_u32(params.stride[1], "avg_pool2d_bwd sw")?;
        let ph_u32 = to_u32(params.padding[0], "avg_pool2d_bwd ph")?;
        let pw_u32 = to_u32(params.padding[1], "avg_pool2d_bwd pw")?;
        let cip_u32 = u32::from(params.count_include_pad);

        let (compile_us, hit) = self.launch_cached_kernel(
            "avg_pool2d_bwd_float",
            AVG_POOL2D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_u32(k, 8, kh_u32)?;
                ctx.set_arg_u32(k, 9, kw_u32)?;
                ctx.set_arg_u32(k, 10, sh_u32)?;
                ctx.set_arg_u32(k, 11, sw_u32)?;
                ctx.set_arg_u32(k, 12, ph_u32)?;
                ctx.set_arg_u32(k, 13, pw_u32)?;
                ctx.set_arg_u32(k, 14, cip_u32)?;
                ctx.set_arg_i32(k, 15, dtype_code)
            },
        )?;
        Ok((grad_in, compile_us, hit))
    }

    /// Runs constant N-D padding (PyTorch last-dim-first pairs, including negative crop) natively on iGPU.
    pub fn run_pad(
        &self,
        x: TensorView<'_>,
        pad: &[isize],
        value: f32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let out_shape = validate_pad(&x, pad)?;
        let rank = x.shape.rank();
        let in_dims = x.shape.dims();
        let out_dims = out_shape.dims();
        let mut pad_left = vec![0isize; rank];
        for p in 0..(pad.len() / 2) {
            let dim_idx = rank - 1 - p;
            pad_left[dim_idx] = pad[2 * p];
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if x.shape.numel() == 0 {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, value)?;
            return Ok((out_shape, out, cu, hit));
        }

        let src_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, src_buf.len())?;
        let x_mem = require_raw_mem(src_buf)?;
        let x_off = to_u32(x.offset, "pad x_off")?;
        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let out_n_u32 = to_u32(out_numel, "pad out_numel")?;
        let rank_u32 = to_u32(rank, "pad rank")?;

        if rank <= 8 {
            let od8 = pack_u32_8(out_dims, "pad out_dims")?;
            let id8 = pack_u32_8(in_dims, "pad in_dims")?;
            let is8 = pack_u32_8(x.strides.as_slice(), "pad in_strides")?;
            let mut pl8 = [0i32; 8];
            for (slot, &v) in pl8.iter_mut().zip(pad_left.iter()) {
                *slot = to_i32(v, "pad left")?;
            }
            let (compile_us, hit) = self.launch_cached_kernel(
                "pad_const_float",
                PAD_CONST_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, out_n_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_f32(k, 5, value)?;
                    ctx.set_arg_i32(k, 6, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (7 + i) as u32, od8[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (23 + i) as u32, is8[i])?;
                        ctx.set_arg_i32(k, (31 + i) as u32, pl8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, compile_us, hit));
        }

        let mut meta_bytes = Vec::with_capacity(rank * 16);
        for &d in out_dims {
            meta_bytes.extend_from_slice(&to_i32(d as isize, "pad_nd od")?.to_le_bytes());
        }
        for &d in in_dims {
            meta_bytes.extend_from_slice(&to_i32(d as isize, "pad_nd id")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&to_i32(s as isize, "pad_nd is")?.to_le_bytes());
        }
        for &pl in &pad_left {
            meta_bytes.extend_from_slice(&to_i32(pl, "pad_nd pl")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (compile_us, hit) = self.launch_cached_kernel(
            "pad_const_nd_float",
            PAD_CONST_ND_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, out_n_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_f32(k, 6, value)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        drop(meta_buf);
        Ok((out_shape, out, compile_us, hit))
    }
}
