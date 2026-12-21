use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::losses_act::{
    pack_pad_3d, validate_ctc_loss, validate_ext_activation_params, validate_nll_loss,
    validate_pad_mode, validate_pointwise_loss_param, validate_prelu_shapes,
};
use crate::dispatch_med::{ExtActivationOp, LossReduction, PadMode, PointwiseLossOp};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{float_dtype_code, index_is_i64, require_raw_mem, to_i32, to_u32, IgpuContext};
use crate::TensorView;

use super::sources::{
    CTC_LOSS_BWD_SRC, CTC_LOSS_FWD_SRC, EXT_ACT_BWD_SRC, EXT_ACT_FWD_SRC, NLL_LOSS_BWD_SRC,
    NLL_LOSS_ELEM_FWD_SRC, NLL_LOSS_REDUCE_SRC, PAD_MODE_BWD_SRC, PAD_MODE_FWD_SRC,
    POINTWISE_LOSS_BWD_SRC, POINTWISE_LOSS_FWD_SRC, PRELU_BWD_SRC, PRELU_FWD_SRC,
};

#[inline]
fn pad_mode_code(mode: PadMode) -> u32 {
    match mode {
        PadMode::Constant => 0,
        PadMode::Reflect => 1,
        PadMode::Replicate => 2,
        PadMode::Circular => 3,
    }
}

#[inline]
fn ext_act_code(op: ExtActivationOp) -> u32 {
    match op {
        ExtActivationOp::LeakyRelu => 0,
        ExtActivationOp::Elu => 1,
        ExtActivationOp::Selu => 2,
        ExtActivationOp::Celu => 3,
        ExtActivationOp::Mish => 4,
        ExtActivationOp::Hardswish => 5,
        ExtActivationOp::Hardsigmoid => 6,
        ExtActivationOp::Hardtanh => 7,
        ExtActivationOp::Softplus => 8,
        ExtActivationOp::Softsign => 9,
        ExtActivationOp::LogSigmoid => 10,
    }
}

#[inline]
fn pointwise_loss_code(op: PointwiseLossOp) -> u32 {
    match op {
        PointwiseLossOp::SmoothL1 => 0,
        PointwiseLossOp::Huber => 1,
        PointwiseLossOp::BinaryCrossEntropy => 2,
        PointwiseLossOp::KlDiv => 3,
        PointwiseLossOp::KlDivLogTarget => 4,
    }
}

fn read_u32_flag(buf: &IgpuBuffer) -> FireResult<u32> {
    let bytes = buf.read_to_host_bytes()?;
    if bytes.len() < 4 {
        return Err(FireError::InvalidArgument(
            "OpenCL flag buffer shorter than 4 bytes".into(),
        ));
    }
    Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn pack_usize_u32_bytes(slice: &[usize], label: &str) -> FireResult<Vec<u8>> {
    let mut bytes = Vec::with_capacity(slice.len().saturating_mul(4));
    for &v in slice {
        bytes.extend_from_slice(&to_u32(v, label)?.to_le_bytes());
    }
    Ok(bytes)
}

impl IgpuContext {
    /// Runs non-constant 1D/2D/3D padding natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_pad_mode(
        &self,
        x: TensorView<'_>,
        pad: &[isize],
        mode: PadMode,
        value: f64,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if mode == PadMode::Constant {
            return self.run_pad(x, pad, value as f32);
        }
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_pad_mode(x.shape, pad, mode)?;
        let out_numel = out_shape.numel();
        let elem_size = x.dtype.byte_size();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (_outer, [id0, id1, id2], [od0, od1, od2], [pl0, pl1, pl2]) =
            pack_pad_3d(x.shape, &out_shape, pad)?;

        let out_bytes = out_numel
            .checked_mul(elem_size)
            .ok_or_else(|| FireError::InvalidArgument("pad_mode: output byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let out_n = to_u32(out_numel, "pad_mode out_numel")?;
        let (id0_u, id1_u, id2_u) = (
            to_u32(id0, "pad_mode id0")?,
            to_u32(id1, "pad_mode id1")?,
            to_u32(id2, "pad_mode id2")?,
        );
        let (od0_u, od1_u, od2_u) = (
            to_u32(od0, "pad_mode od0")?,
            to_u32(od1, "pad_mode od1")?,
            to_u32(od2, "pad_mode od2")?,
        );
        let (pl0_i, pl1_i, pl2_i) = (
            to_i32(pl0, "pad_mode pl0")?,
            to_i32(pl1, "pad_mode pl1")?,
            to_i32(pl2, "pad_mode pl2")?,
        );
        let mode_code = pad_mode_code(mode);

        let (cu, hit) = self.launch_cached_kernel(
            "pad_mode_fwd",
            PAD_MODE_FWD_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, out_n)?;
                ctx.set_arg_u32(k, 4, id0_u)?;
                ctx.set_arg_u32(k, 5, id1_u)?;
                ctx.set_arg_u32(k, 6, id2_u)?;
                ctx.set_arg_u32(k, 7, od0_u)?;
                ctx.set_arg_u32(k, 8, od1_u)?;
                ctx.set_arg_u32(k, 9, od2_u)?;
                ctx.set_arg_i32(k, 10, pl0_i)?;
                ctx.set_arg_i32(k, 11, pl1_i)?;
                ctx.set_arg_i32(k, 12, pl2_i)?;
                ctx.set_arg_u32(k, 13, mode_code)?;
                ctx.set_arg_i32(k, 14, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs backward pass of non-constant 1D/2D/3D padding natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_pad_mode_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        pad: &[isize],
        mode: PadMode,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if mode == PadMode::Constant {
            let neg_pad: Vec<isize> = pad
                .iter()
                .map(|&p| {
                    p.checked_neg().ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "pad_mode_bwd: negation overflow for {p}"
                        ))
                    })
                })
                .collect::<FireResult<_>>()?;
            let (_, buf, cu, hit) = self.run_pad(grad_out, &neg_pad, 0.0f32)?;
            return Ok((buf, cu, hit));
        }

        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let expected_out = validate_pad_mode(in_shape, pad, mode)?;
        if grad_out.shape != &expected_out {
            return Err(FireError::ShapeMismatch(format!(
                "pad_mode_bwd: grad_out shape {} does not match expected {expected_out}",
                grad_out.shape
            )));
        }

        let in_numel = in_shape.numel();
        let out_numel = expected_out.numel();
        let in_bytes = in_numel
            .checked_mul(grad_out.dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument("pad_mode_bwd: input byte overflow".into())
            })?;
        if in_numel == 0 || out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (_outer, [id0, id1, id2], [od0, od1, od2], [pl0, pl1, pl2]) =
            pack_pad_3d(in_shape, &expected_out, pad)?;

        let acc_bytes = in_numel
            .checked_mul(4)
            .ok_or_else(|| FireError::InvalidArgument("pad_mode_bwd: f32 acc overflow".into()))?;
        let acc_f32 = self.pool.alloc_zeroed(acc_bytes)?;
        let acc_mem = require_raw_mem(&acc_f32)?;

        let out_n = to_u32(out_numel, "pad_mode_bwd out_numel")?;
        let (id0_u, id1_u, id2_u) = (
            to_u32(id0, "pad_mode_bwd id0")?,
            to_u32(id1, "pad_mode_bwd id1")?,
            to_u32(id2, "pad_mode_bwd id2")?,
        );
        let (od0_u, od1_u, od2_u) = (
            to_u32(od0, "pad_mode_bwd od0")?,
            to_u32(od1, "pad_mode_bwd od1")?,
            to_u32(od2, "pad_mode_bwd od2")?,
        );
        let (pl0_i, pl1_i, pl2_i) = (
            to_i32(pl0, "pad_mode_bwd pl0")?,
            to_i32(pl1, "pad_mode_bwd pl1")?,
            to_i32(pl2, "pad_mode_bwd pl2")?,
        );
        let mode_code = pad_mode_code(mode);

        let (cu, hit) = self.launch_cached_kernel(
            "pad_mode_bwd",
            PAD_MODE_BWD_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, acc_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, out_n)?;
                ctx.set_arg_u32(k, 4, id0_u)?;
                ctx.set_arg_u32(k, 5, id1_u)?;
                ctx.set_arg_u32(k, 6, id2_u)?;
                ctx.set_arg_u32(k, 7, od0_u)?;
                ctx.set_arg_u32(k, 8, od1_u)?;
                ctx.set_arg_u32(k, 9, od2_u)?;
                ctx.set_arg_i32(k, 10, pl0_i)?;
                ctx.set_arg_i32(k, 11, pl1_i)?;
                ctx.set_arg_i32(k, 12, pl2_i)?;
                ctx.set_arg_u32(k, 13, mode_code)?;
                ctx.set_arg_i32(k, 14, dtype_code)
            },
        )?;

        if grad_out.dtype == DType::F32 {
            Ok((acc_f32, cu, hit))
        } else {
            let (casted, _, _) = self.cast_f32_to_dtype(&acc_f32, in_numel, grad_out.dtype)?;
            Ok((casted, cu, hit))
        }
    }

    /// Runs an extended unary activation forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_ext_activation(
        &self,
        op: ExtActivationOp,
        x: TensorView<'_>,
        p0: f64,
        p1: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        validate_ext_activation_params(op, p0, p1)?;
        let numel = x.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("ext_act: byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "ext_act numel")?;
        let code = ext_act_code(op);

        let (cu, hit) =
            self.launch_cached_kernel("ext_act_fwd", EXT_ACT_FWD_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, code)?;
                ctx.set_arg_f32(k, 5, p0 as f32)?;
                ctx.set_arg_f32(k, 6, p1 as f32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            })?;
        Ok((out, cu, hit))
    }

    /// Runs an extended unary activation backward natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_ext_activation_backward(
        &self,
        op: ExtActivationOp,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        p0: f64,
        p1: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        validate_ext_activation_params(op, p0, p1)?;
        let numel = x.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = numel
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("ext_act_bwd: byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "ext_act_bwd numel")?;
        let code = ext_act_code(op);

        let (cu, hit) =
            self.launch_cached_kernel("ext_act_bwd", EXT_ACT_BWD_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, code)?;
                ctx.set_arg_f32(k, 7, p0 as f32)?;
                ctx.set_arg_f32(k, 8, p1 as f32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            })?;
        Ok((out, cu, hit))
    }

    /// Runs `prelu(x, weight)` forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_prelu(
        &self,
        x: TensorView<'_>,
        weight: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let (channels, inner) = validate_prelu_shapes(x.shape, weight.shape)?;
        let numel = x.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(weight)?;
        let out_bytes = numel
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("prelu: byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "prelu numel")?;
        let c_u32 = to_u32(channels, "prelu channels")?;
        let i_u32 = to_u32(inner, "prelu inner")?;

        let (cu, hit) =
            self.launch_cached_kernel("prelu_fwd", PRELU_FWD_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, c_u32)?;
                ctx.set_arg_u32(k, 7, i_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out, cu, hit))
    }

    /// Runs `prelu` backward natively on iGPU (`F32`/`F16`/`BF16`), returning `(grad_x, grad_weight)`.
    pub(crate) fn run_prelu_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let (channels, inner) = validate_prelu_shapes(x.shape, weight.shape)?;
        let numel = x.numel();
        let w_numel = weight.numel();
        let gw_bytes = w_numel
            .checked_mul(weight.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("prelu_bwd: grad_w byte overflow".into()))?;
        if numel == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(gw_bytes)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _w_tmp) = self.ensure_contiguous_igpu(weight)?;

        let gx_bytes = numel
            .checked_mul(x.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("prelu_bwd: grad_x byte overflow".into()))?;
        let grad_x = self.pool.alloc_uninit(gx_bytes)?;
        let gx_mem = require_raw_mem(&grad_x)?;

        let gw_f32_bytes = w_numel
            .checked_mul(4)
            .ok_or_else(|| FireError::InvalidArgument("prelu_bwd: f32 grad_w overflow".into()))?;
        let grad_w_f32 = self.pool.alloc_zeroed(gw_f32_bytes)?;
        let gw_mem = require_raw_mem(&grad_w_f32)?;

        let n_u32 = to_u32(numel, "prelu_bwd numel")?;
        let c_u32 = to_u32(channels, "prelu_bwd channels")?;
        let i_u32 = to_u32(inner, "prelu_bwd inner")?;

        let (cu, hit) =
            self.launch_cached_kernel("prelu_bwd", PRELU_BWD_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, gx_mem)?;
                ctx.set_arg_mem(k, 4, gw_mem)?;
                ctx.set_arg_u32(k, 5, go_off)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, c_u32)?;
                ctx.set_arg_u32(k, 10, i_u32)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            })?;

        let grad_w = if weight.dtype == DType::F32 {
            grad_w_f32
        } else {
            let (casted, _, _) = self.cast_f32_to_dtype(&grad_w_f32, w_numel, weight.dtype)?;
            casted
        };
        Ok((grad_x, grad_w, cu, hit))
    }

    /// Runs unreduced pointwise binary loss natively on iGPU (`F32`/`F16`/`BF16`).
    pub(crate) fn run_pointwise_loss_elem(
        &self,
        op: PointwiseLossOp,
        input: TensorView<'_>,
        target: TensorView<'_>,
        param: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        validate_pointwise_loss_param(op, param)?;
        let numel = input.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (t_mem, t_off, _t_tmp) = self.ensure_contiguous_igpu(target)?;
        let out_bytes = numel
            .checked_mul(input.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("pointwise_loss: byte overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(numel, "pointwise_loss numel")?;
        let code = pointwise_loss_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "pointwise_loss_fwd",
            POINTWISE_LOSS_FWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, t_off)?;
                ctx.set_arg_u32(k, 6, n_u32)?;
                ctx.set_arg_u32(k, 7, code)?;
                ctx.set_arg_f32(k, 8, param as f32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;

        if op == PointwiseLossOp::BinaryCrossEntropy && read_u32_flag(&oob_buf)? != 0 {
            return Err(FireError::InvalidArgument(
                "binary_cross_entropy: all elements of input and target must be in [0, 1]".into(),
            ));
        }
        Ok((out, cu, hit))
    }

    /// Runs pointwise binary loss backward natively on iGPU (`F32`/`F16`/`BF16`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_pointwise_loss_elem_backward(
        &self,
        op: PointwiseLossOp,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        target: TensorView<'_>,
        param: f64,
        need_input: bool,
        need_target: bool,
    ) -> FireResult<(Option<IgpuBuffer>, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        validate_pointwise_loss_param(op, param)?;
        let numel = input.numel();
        if numel == 0 || (!need_input && !need_target) {
            let gx = need_input.then(|| self.pool.alloc_zeroed(0)).transpose()?;
            let gt = need_target.then(|| self.pool.alloc_zeroed(0)).transpose()?;
            return Ok((gx, gt, 0, true));
        }

        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(input)?;
        let (t_mem, t_off, _t_tmp) = self.ensure_contiguous_igpu(target)?;

        let out_bytes = numel.checked_mul(input.dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument("pointwise_loss_bwd: byte overflow".into())
        })?;
        let grad_x = need_input
            .then(|| self.pool.alloc_uninit(out_bytes))
            .transpose()?;
        let grad_t = need_target
            .then(|| self.pool.alloc_uninit(out_bytes))
            .transpose()?;
        let gx_mem = match &grad_x {
            Some(b) => require_raw_mem(b)?,
            None => x_mem,
        };
        let gt_mem = match &grad_t {
            Some(b) => require_raw_mem(b)?,
            None => t_mem,
        };

        let n_u32 = to_u32(numel, "pointwise_loss_bwd numel")?;
        let code = pointwise_loss_code(op);

        let (cu, hit) = self.launch_cached_kernel(
            "pointwise_loss_bwd",
            POINTWISE_LOSS_BWD_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, t_mem)?;
                ctx.set_arg_mem(k, 3, gx_mem)?;
                ctx.set_arg_mem(k, 4, gt_mem)?;
                ctx.set_arg_u32(k, 5, g_off)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, t_off)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_u32(k, 9, code)?;
                ctx.set_arg_f32(k, 10, param as f32)?;
                ctx.set_arg_u32(k, 11, u32::from(need_input))?;
                ctx.set_arg_u32(k, 12, u32::from(need_target))?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;
        Ok((grad_x, grad_t, cu, hit))
    }

    /// Runs `nll_loss` forward natively on iGPU (`F32`/`F16`/`BF16`, `I32`/`I64` targets).
    pub(crate) fn run_nll_loss(
        &self,
        input: TensorView<'_>,
        target: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        ignore_index: i64,
        reduction: LossReduction,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(input.dtype)?;
        let target_is_i64 = index_is_i64(target.dtype, "nll_loss")?;
        let layout = validate_nll_loss(
            input.shape,
            input.dtype,
            target.shape,
            target.dtype,
            weight.as_ref().map(|w| (w.shape, w.dtype)),
            reduction,
        )?;

        let total_positions = layout.batch.checked_mul(layout.spatial).ok_or_else(|| {
            FireError::InvalidArgument("nll_loss: position count overflow".into())
        })?;
        let tw_zero = self.pool.alloc_zeroed(4)?;

        if total_positions == 0 {
            let out = if reduction == LossReduction::Mean {
                let (buf, cu, hit) = self.fill_float_buf(1, input.dtype, f32::NAN)?;
                return Ok((layout.out_shape, buf, tw_zero, cu, hit));
            } else {
                let out_bytes = layout
                    .out_shape
                    .numel()
                    .saturating_mul(input.dtype.byte_size());
                self.pool.alloc_zeroed(out_bytes)?
            };
            return Ok((layout.out_shape, out, tw_zero, 0, true));
        }

        let (t_mem, t_off, _t_tmp) = self.ensure_contiguous_igpu(target)?;
        let (x_mem, x_off, _x_tmp) = if input.numel() > 0 {
            self.ensure_contiguous_igpu(input)?
        } else {
            (t_mem, 0u32, None)
        };
        let (w_mem, w_off, has_weight, _w_tmp) = match weight {
            Some(wv) if wv.numel() > 0 => {
                let (wm, wo, wt) = self.ensure_contiguous_igpu(wv)?;
                (wm, wo, 1u32, wt)
            }
            _ => (t_mem, 0u32, 0u32, None),
        };

        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let classes_u32 = to_u32(layout.classes, "nll_loss classes")?;
        let spatial_u32 = to_u32(layout.spatial, "nll_loss spatial")?;
        let total_u32 = to_u32(total_positions, "nll_loss total_pos")?;

        if reduction == LossReduction::None {
            let out_bytes = total_positions
                .checked_mul(input.dtype.byte_size())
                .ok_or_else(|| {
                    FireError::InvalidArgument("nll_loss: output byte overflow".into())
                })?;
            let out_elem = self.pool.alloc_uninit(out_bytes)?;
            let out_elem_mem = require_raw_mem(&out_elem)?;
            let dummy_f32 = self.pool.alloc_zeroed(4)?;
            let dummy_mem = require_raw_mem(&dummy_f32)?;

            let (cu, hit) = self.launch_cached_kernel(
                "nll_loss_elem_fwd",
                NLL_LOSS_ELEM_FWD_SRC,
                &[total_positions],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, t_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, out_elem_mem)?;
                    ctx.set_arg_mem(k, 4, dummy_mem)?;
                    ctx.set_arg_mem(k, 5, dummy_mem)?;
                    ctx.set_arg_mem(k, 6, oob_mem)?;
                    ctx.set_arg_u32(k, 7, x_off)?;
                    ctx.set_arg_u32(k, 8, t_off)?;
                    ctx.set_arg_u32(k, 9, w_off)?;
                    ctx.set_arg_u32(k, 10, has_weight)?;
                    ctx.set_arg_u32(k, 11, 0u32)?;
                    ctx.set_arg_u32(k, 12, classes_u32)?;
                    ctx.set_arg_u32(k, 13, spatial_u32)?;
                    ctx.set_arg_u32(k, 14, total_u32)?;
                    ctx.set_arg_i64(k, 15, ignore_index)?;
                    ctx.set_arg_i32(k, 16, target_is_i64)?;
                    ctx.set_arg_i32(k, 17, dtype_code)
                },
            )?;
            if read_u32_flag(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "nll_loss: target index out of bounds for {} classes",
                    layout.classes
                )));
            }
            return Ok((layout.out_shape, out_elem, tw_zero, cu, hit));
        }

        // Reduced (Mean or Sum): compute per-position f32 losses + weights, then reduce on device.
        let scratch_bytes = total_positions
            .checked_mul(4)
            .ok_or_else(|| FireError::InvalidArgument("nll_loss: scratch byte overflow".into()))?;
        let elem_losses = self.pool.alloc_uninit(scratch_bytes)?;
        let elem_weights = self.pool.alloc_uninit(scratch_bytes)?;
        let el_mem = require_raw_mem(&elem_losses)?;
        let ew_mem = require_raw_mem(&elem_weights)?;

        let (cu1, hit1) = self.launch_cached_kernel(
            "nll_loss_elem_fwd",
            NLL_LOSS_ELEM_FWD_SRC,
            &[total_positions],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, el_mem)?;
                ctx.set_arg_mem(k, 4, el_mem)?;
                ctx.set_arg_mem(k, 5, ew_mem)?;
                ctx.set_arg_mem(k, 6, oob_mem)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, t_off)?;
                ctx.set_arg_u32(k, 9, w_off)?;
                ctx.set_arg_u32(k, 10, has_weight)?;
                ctx.set_arg_u32(k, 11, 1u32)?;
                ctx.set_arg_u32(k, 12, classes_u32)?;
                ctx.set_arg_u32(k, 13, spatial_u32)?;
                ctx.set_arg_u32(k, 14, total_u32)?;
                ctx.set_arg_i64(k, 15, ignore_index)?;
                ctx.set_arg_i32(k, 16, target_is_i64)?;
                ctx.set_arg_i32(k, 17, dtype_code)
            },
        )?;
        if read_u32_flag(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "nll_loss: target index out of bounds for {} classes",
                layout.classes
            )));
        }

        let out_scalar = self.pool.alloc_uninit(input.dtype.byte_size())?;
        let out_scalar_mem = require_raw_mem(&out_scalar)?;
        let tw_mem = require_raw_mem(&tw_zero)?;
        let wg = self.reduce_wg_size(total_positions);
        let is_mean = u32::from(reduction == LossReduction::Mean);

        let (cu2, hit2) = self.launch_cached_kernel(
            "nll_loss_reduce",
            NLL_LOSS_REDUCE_SRC,
            &[wg],
            Some(&[wg]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, el_mem)?;
                ctx.set_arg_mem(k, 1, ew_mem)?;
                ctx.set_arg_mem(k, 2, out_scalar_mem)?;
                ctx.set_arg_mem(k, 3, tw_mem)?;
                ctx.set_arg_u32(k, 4, total_u32)?;
                ctx.set_arg_u32(k, 5, is_mean)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        Ok((
            layout.out_shape,
            out_scalar,
            tw_zero,
            cu1.max(cu2),
            hit1 && hit2,
        ))
    }

    /// Runs `nll_loss` backward natively on iGPU (`F32`/`F16`/`BF16`, `I32`/`I64` targets).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_nll_loss_backward(
        &self,
        grad_out: TensorView<'_>,
        input_shape: &Shape,
        dtype: DType,
        target: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        total_weight: TensorView<'_>,
        ignore_index: i64,
        reduction: LossReduction,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(dtype)?;
        let target_is_i64 = index_is_i64(target.dtype, "nll_loss_backward")?;
        let layout = validate_nll_loss(
            input_shape,
            dtype,
            target.shape,
            target.dtype,
            weight.as_ref().map(|w| (w.shape, w.dtype)),
            reduction,
        )?;
        if grad_out.dtype != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "nll_loss_backward: grad_out dtype ({}) must match input dtype ({dtype})",
                grad_out.dtype
            )));
        }
        if grad_out.shape != &layout.out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "nll_loss_backward: grad_out shape {} does not match expected {}",
                grad_out.shape, layout.out_shape
            )));
        }
        if total_weight.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "nll_loss_backward: iGPU kernel requires F32 total_weight, got {}",
                total_weight.dtype
            )));
        }
        if total_weight.numel() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "nll_loss_backward: total_weight must have 1 element, got shape {}",
                total_weight.shape
            )));
        }

        let in_numel = input_shape.numel();
        let in_bytes = in_numel
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("nll_loss_backward: byte overflow".into()))?;
        let grad_in = self.pool.alloc_zeroed(in_bytes)?;
        let total_positions = layout.batch.saturating_mul(layout.spatial);
        if in_numel == 0 || total_positions == 0 {
            return Ok((grad_in, 0, true));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (t_mem, t_off, _t_tmp) = self.ensure_contiguous_igpu(target)?;
        let (w_mem, w_off, has_weight, _w_tmp) = match weight {
            Some(wv) => {
                let (wm, wo, wt) = self.ensure_contiguous_igpu(wv)?;
                (wm, wo, 1u32, wt)
            }
            None => (go_mem, 0u32, 0u32, None),
        };
        let (tw_mem, tw_off, _tw_tmp) = self.ensure_contiguous_igpu(total_weight)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let red_code: u32 = match reduction {
            LossReduction::None => 0,
            LossReduction::Mean => 1,
            LossReduction::Sum => 2,
            LossReduction::BatchMean => unreachable!(),
        };
        let classes_u32 = to_u32(layout.classes, "nll_loss_bwd classes")?;
        let spatial_u32 = to_u32(layout.spatial, "nll_loss_bwd spatial")?;
        let total_u32 = to_u32(total_positions, "nll_loss_bwd total_pos")?;

        let (cu, hit) = self.launch_cached_kernel(
            "nll_loss_bwd",
            NLL_LOSS_BWD_SRC,
            &[total_positions],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, tw_mem)?;
                ctx.set_arg_mem(k, 4, gi_mem)?;
                ctx.set_arg_mem(k, 5, oob_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, t_off)?;
                ctx.set_arg_u32(k, 8, w_off)?;
                ctx.set_arg_u32(k, 9, tw_off)?;
                ctx.set_arg_u32(k, 10, has_weight)?;
                ctx.set_arg_u32(k, 11, red_code)?;
                ctx.set_arg_u32(k, 12, classes_u32)?;
                ctx.set_arg_u32(k, 13, spatial_u32)?;
                ctx.set_arg_u32(k, 14, total_u32)?;
                ctx.set_arg_i64(k, 15, ignore_index)?;
                ctx.set_arg_i32(k, 16, target_is_i64)?;
                ctx.set_arg_i32(k, 17, dtype_code)
            },
        )?;
        if read_u32_flag(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "nll_loss_backward: target index out of bounds for {} classes",
                layout.classes
            )));
        }
        Ok((grad_in, cu, hit))
    }

    /// Runs CTC forward alpha DP natively on iGPU (`F32`/`F16`/`BF16`, `I32`/`I64` targets).
    ///
    /// Returns `(loss_out [N], raw_nll_f32 [N], log_alpha_f32 [N, T, 2*Smax+1], compile_us, cache_hit)`.
    pub(crate) fn run_ctc_loss(
        &self,
        log_probs: TensorView<'_>,
        targets: TensorView<'_>,
        input_lengths: &[usize],
        target_lengths: &[usize],
        blank: usize,
        zero_infinity: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(log_probs.dtype)?;
        let target_is_i64 = index_is_i64(targets.dtype, "ctc_loss")?;
        let layout = validate_ctc_loss(
            log_probs.shape,
            log_probs.dtype,
            targets.shape,
            targets.dtype,
            input_lengths,
            target_lengths,
            blank,
        )?;

        let (lp_mem, lp_off, _lp_tmp) = self.ensure_contiguous_igpu(log_probs)?;
        let (t_mem, t_off, _t_tmp) = if targets.numel() > 0 {
            self.ensure_contiguous_igpu(targets)?
        } else {
            (lp_mem, 0u32, None)
        };

        let il_buf = self
            .pool
            .alloc_from_bytes(&pack_usize_u32_bytes(input_lengths, "ctc input_lengths")?)?;
        let tl_buf = self
            .pool
            .alloc_from_bytes(&pack_usize_u32_bytes(target_lengths, "ctc target_lengths")?)?;
        let off_buf = self.pool.alloc_from_bytes(&pack_usize_u32_bytes(
            &layout.tg_batch_offsets,
            "ctc tg_batch_offsets",
        )?)?;
        let il_mem = require_raw_mem(&il_buf)?;
        let tl_mem = require_raw_mem(&tl_buf)?;
        let off_mem = require_raw_mem(&off_buf)?;

        let loss_bytes = layout
            .batch
            .checked_mul(log_probs.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("ctc_loss: loss byte overflow".into()))?;
        let raw_nll_bytes = layout
            .batch
            .checked_mul(4)
            .ok_or_else(|| FireError::InvalidArgument("ctc_loss: raw_nll byte overflow".into()))?;
        let alpha_bytes = layout
            .batch
            .checked_mul(layout.max_t)
            .and_then(|v| v.checked_mul(layout.s_len))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                FireError::InvalidArgument("ctc_loss: log_alpha byte overflow".into())
            })?;

        let loss_out = self.pool.alloc_uninit(loss_bytes)?;
        let raw_nll_out = self.pool.alloc_uninit(raw_nll_bytes)?;
        let log_alpha_out = self.pool.alloc_uninit(alpha_bytes)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;

        let loss_mem = require_raw_mem(&loss_out)?;
        let nll_mem = require_raw_mem(&raw_nll_out)?;
        let alpha_mem = require_raw_mem(&log_alpha_out)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let max_t_u32 = to_u32(layout.max_t, "ctc max_t")?;
        let batch_u32 = to_u32(layout.batch, "ctc batch")?;
        let classes_u32 = to_u32(layout.classes, "ctc classes")?;
        let s_len_u32 = to_u32(layout.s_len, "ctc s_len")?;
        let blank_u32 = to_u32(blank, "ctc blank")?;

        let (cu, hit) = self.launch_cached_kernel(
            "ctc_loss_fwd",
            CTC_LOSS_FWD_SRC,
            &[layout.batch],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, lp_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, il_mem)?;
                ctx.set_arg_mem(k, 3, tl_mem)?;
                ctx.set_arg_mem(k, 4, off_mem)?;
                ctx.set_arg_mem(k, 5, loss_mem)?;
                ctx.set_arg_mem(k, 6, nll_mem)?;
                ctx.set_arg_mem(k, 7, alpha_mem)?;
                ctx.set_arg_mem(k, 8, oob_mem)?;
                ctx.set_arg_u32(k, 9, lp_off)?;
                ctx.set_arg_u32(k, 10, t_off)?;
                ctx.set_arg_u32(k, 11, max_t_u32)?;
                ctx.set_arg_u32(k, 12, batch_u32)?;
                ctx.set_arg_u32(k, 13, classes_u32)?;
                ctx.set_arg_u32(k, 14, s_len_u32)?;
                ctx.set_arg_u32(k, 15, blank_u32)?;
                ctx.set_arg_u32(k, 16, u32::from(zero_infinity))?;
                ctx.set_arg_i32(k, 17, target_is_i64)?;
                ctx.set_arg_i32(k, 18, dtype_code)
            },
        )?;
        if read_u32_flag(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "ctc_loss: target label out of bounds for {} classes",
                layout.classes
            )));
        }
        Ok((loss_out, raw_nll_out, log_alpha_out, cu, hit))
    }

    /// Runs CTC backward beta DP natively on iGPU (`F32`/`F16`/`BF16`, `I32`/`I64` targets).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_ctc_loss_backward(
        &self,
        grad_out: TensorView<'_>,
        log_probs: TensorView<'_>,
        targets: TensorView<'_>,
        raw_nll: TensorView<'_>,
        log_alpha: TensorView<'_>,
        input_lengths: &[usize],
        target_lengths: &[usize],
        blank: usize,
        zero_infinity: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(log_probs.dtype)?;
        let target_is_i64 = index_is_i64(targets.dtype, "ctc_loss_backward")?;
        let layout = validate_ctc_loss(
            log_probs.shape,
            log_probs.dtype,
            targets.shape,
            targets.dtype,
            input_lengths,
            target_lengths,
            blank,
        )?;
        if grad_out.dtype != log_probs.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "ctc_loss_backward: grad_out dtype ({}) must match log_probs dtype ({})",
                grad_out.dtype, log_probs.dtype
            )));
        }
        if grad_out.shape.dims() != [layout.batch] {
            return Err(FireError::ShapeMismatch(format!(
                "ctc_loss_backward: grad_out shape {} must match [N={}]",
                grad_out.shape, layout.batch
            )));
        }
        if raw_nll.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "ctc_loss_backward: iGPU kernel requires F32 raw_nll, got {}",
                raw_nll.dtype
            )));
        }
        if log_alpha.dtype != DType::F32 {
            return Err(FireError::DTypeMismatch(format!(
                "ctc_loss_backward: iGPU kernel requires F32 log_alpha, got {}",
                log_alpha.dtype
            )));
        }
        if raw_nll.shape.dims() != [layout.batch] {
            return Err(FireError::ShapeMismatch(format!(
                "ctc_loss_backward: raw_nll shape {} must match [N={}]",
                raw_nll.shape, layout.batch
            )));
        }
        if log_alpha.shape.dims() != [layout.batch, layout.max_t, layout.s_len] {
            return Err(FireError::ShapeMismatch(format!(
                "ctc_loss_backward: log_alpha shape {} must match [N={}, T={}, S={}]",
                log_alpha.shape, layout.batch, layout.max_t, layout.s_len
            )));
        }

        let (go_mem, go_off, _go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (lp_mem, lp_off, _lp_tmp) = self.ensure_contiguous_igpu(log_probs)?;
        let (t_mem, t_off, _t_tmp) = if targets.numel() > 0 {
            self.ensure_contiguous_igpu(targets)?
        } else {
            (lp_mem, 0u32, None)
        };
        let (nll_mem, nll_off, _nll_tmp) = self.ensure_contiguous_igpu(raw_nll)?;
        let (alpha_mem, alpha_off, _a_tmp) = self.ensure_contiguous_igpu(log_alpha)?;

        let il_buf = self.pool.alloc_from_bytes(&pack_usize_u32_bytes(
            input_lengths,
            "ctc_bwd input_lengths",
        )?)?;
        let tl_buf = self.pool.alloc_from_bytes(&pack_usize_u32_bytes(
            target_lengths,
            "ctc_bwd target_lengths",
        )?)?;
        let off_buf = self.pool.alloc_from_bytes(&pack_usize_u32_bytes(
            &layout.tg_batch_offsets,
            "ctc_bwd tg_batch_offsets",
        )?)?;
        let il_mem = require_raw_mem(&il_buf)?;
        let tl_mem = require_raw_mem(&tl_buf)?;
        let off_mem = require_raw_mem(&off_buf)?;

        let beta_bytes = layout
            .batch
            .checked_mul(2)
            .and_then(|v| v.checked_mul(layout.s_len))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| FireError::InvalidArgument("ctc_bwd: beta scratch overflow".into()))?;
        let ga_bytes = log_probs
            .numel()
            .checked_mul(4)
            .ok_or_else(|| FireError::InvalidArgument("ctc_bwd: grad_acc overflow".into()))?;
        let gi_bytes = log_probs
            .numel()
            .checked_mul(log_probs.dtype.byte_size())
            .ok_or_else(|| FireError::InvalidArgument("ctc_bwd: grad_in overflow".into()))?;

        let beta_scratch = self.pool.alloc_uninit(beta_bytes)?;
        let grad_acc = self.pool.alloc_uninit(ga_bytes)?;
        let grad_in = self.pool.alloc_uninit(gi_bytes)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;

        let beta_mem = require_raw_mem(&beta_scratch)?;
        let ga_mem = require_raw_mem(&grad_acc)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let max_t_u32 = to_u32(layout.max_t, "ctc_bwd max_t")?;
        let batch_u32 = to_u32(layout.batch, "ctc_bwd batch")?;
        let classes_u32 = to_u32(layout.classes, "ctc_bwd classes")?;
        let s_len_u32 = to_u32(layout.s_len, "ctc_bwd s_len")?;
        let blank_u32 = to_u32(blank, "ctc_bwd blank")?;

        let (cu, hit) = self.launch_cached_kernel(
            "ctc_loss_bwd",
            CTC_LOSS_BWD_SRC,
            &[layout.batch],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, lp_mem)?;
                ctx.set_arg_mem(k, 2, t_mem)?;
                ctx.set_arg_mem(k, 3, nll_mem)?;
                ctx.set_arg_mem(k, 4, alpha_mem)?;
                ctx.set_arg_mem(k, 5, il_mem)?;
                ctx.set_arg_mem(k, 6, tl_mem)?;
                ctx.set_arg_mem(k, 7, off_mem)?;
                ctx.set_arg_mem(k, 8, beta_mem)?;
                ctx.set_arg_mem(k, 9, ga_mem)?;
                ctx.set_arg_mem(k, 10, gi_mem)?;
                ctx.set_arg_mem(k, 11, oob_mem)?;
                ctx.set_arg_u32(k, 12, go_off)?;
                ctx.set_arg_u32(k, 13, lp_off)?;
                ctx.set_arg_u32(k, 14, t_off)?;
                ctx.set_arg_u32(k, 15, nll_off)?;
                ctx.set_arg_u32(k, 16, alpha_off)?;
                ctx.set_arg_u32(k, 17, max_t_u32)?;
                ctx.set_arg_u32(k, 18, batch_u32)?;
                ctx.set_arg_u32(k, 19, classes_u32)?;
                ctx.set_arg_u32(k, 20, s_len_u32)?;
                ctx.set_arg_u32(k, 21, blank_u32)?;
                ctx.set_arg_u32(k, 22, u32::from(zero_infinity))?;
                ctx.set_arg_i32(k, 23, target_is_i64)?;
                ctx.set_arg_i32(k, 24, dtype_code)
            },
        )?;
        if read_u32_flag(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "ctc_loss_backward: target label out of bounds for {} classes",
                layout.classes
            )));
        }
        Ok((grad_in, cu, hit))
    }
}
