//! Reverse-mode AOT backward rules for 1D/2D/3D convolutions and transposed convolutions,
//! pooling, batch/group/instance normalization, padding, interpolation, grid sampling, and affine grids.

use fire_backend::cpu::spatial_ext::{
    Conv3dParams, ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire_backend::{BinaryOp, Conv1dParams, Conv2dParams, Pool2dParams};
use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult, Shape};

use super::bwd_core_math_norm::reduce_sum_axes;
use super::schedule_liveness::CompiledTrainingGraph;
use crate::executor::{
    build_adaptive_pool_1d_matrix, build_pad_axis_indices, cast_if_needed, decode_grid_sample_mode,
    decode_grid_sample_padding_mode, decode_interpolate_mode, get_env, run_binary_op,
    run_matmul_any, scalar_const_like, with_tensor_views,
};
use crate::ir::{norm_acc_dtype, IrOp, IrPadMode, ValueId};

impl CompiledTrainingGraph {
    pub(super) fn bwd_spatial_conv_pool(
        &self,
        fwd_id: ValueId,
        grad_out: &Tensor,
        aux_saved: Option<&Tensor>,
        fwd_env: &[Option<Tensor>],
        runtime_shapes: &[Shape],
        grad_env: &mut [Option<Tensor>],
    ) -> FireResult<bool> {
        let node = &self.fwd_graph.nodes[fwd_id];
        match &node.op {
            IrOp::Conv1d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = Conv1dParams {
                    stride: *stride,
                    padding: *padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_conv1d_backward(vs[0], vs[1], vs[2], need_b, params)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv1d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb =
                        Tensor::from_storage_buffer(buf, runtime_shapes[b_id].clone(), tx.dtype());
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::Conv2d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = Conv2dParams {
                    stride: *stride,
                    padding: *padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_conv2d_backward(vs[0], vs[1], vs[2], need_b, params)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv2d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb =
                        Tensor::from_storage_buffer(buf, runtime_shapes[b_id].clone(), tx.dtype());
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::MaxPool2d { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let indices = aux_saved.ok_or_else(|| {
                    FireError::BackendError(
                        "Missing saved argmax indices for MaxPool2d backward".into(),
                    )
                })?;
                let in_shape = &runtime_shapes[*input];
                let gx_buf = with_tensor_views(&[grad_out, indices], |vs| {
                    fire_backend::run_max_pool2d_backward(vs[0], vs[1], in_shape)
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::AvgPool2d {
                input,
                kernel_size,
                stride,
                padding,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let params = Pool2dParams {
                    kernel_size: *kernel_size,
                    stride: *stride,
                    padding: *padding,
                    count_include_pad: true,
                };
                let gx_buf = grad_out.with_view(|vgo| {
                    fire_backend::run_avg_pool2d_backward(vgo, in_shape, params)
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::AdaptiveAvgPool2d { input, output_size } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let rank = in_shape.rank();
                let (h_in, w_in) = (in_shape.dims()[rank - 2], in_shape.dims()[rank - 1]);
                let [oh, ow] = *output_size;
                let gx = if in_shape.numel() == 0 || grad_out.device() == Device::Meta {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else if oh == 1 && ow == 1 {
                    let expanded = grad_out.expand(in_shape.dims())?;
                    let scale = scalar_const_like(1.0 / (h_in * w_in) as f64, grad_out)?;
                    run_binary_op(BinaryOp::Mul, &expanded, &scale)?
                } else if h_in == oh && w_in == ow {
                    grad_out.clone()
                } else if rank == 4 && h_in.is_multiple_of(oh) && w_in.is_multiple_of(ow) {
                    let params = Pool2dParams {
                        kernel_size: [h_in / oh, w_in / ow],
                        stride: [h_in / oh, w_in / ow],
                        padding: [0, 0],
                        count_include_pad: true,
                    };
                    let gx_buf = grad_out.with_view(|vgo| {
                        fire_backend::run_avg_pool2d_backward(vgo, in_shape, params)
                    })?;
                    Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype())
                } else {
                    let m_w_t = build_adaptive_pool_1d_matrix(
                        w_in,
                        ow,
                        false,
                        grad_out.dtype(),
                        grad_out.device(),
                    )?;
                    let m_h_t = build_adaptive_pool_1d_matrix(
                        h_in,
                        oh,
                        true,
                        grad_out.dtype(),
                        grad_out.device(),
                    )?;
                    let tmp = run_matmul_any(grad_out, &m_w_t)?;
                    run_matmul_any(&m_h_t, &tmp)?
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::BatchNorm2d {
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                eps,
                ..
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = weight.is_some_and(|w| self.val_needs_grad[w]);
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 {
                    if need_x {
                        let z =
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if let (Some(w_id), true) = (*weight, need_w) {
                        let z = Tensor::zeros(
                            runtime_shapes[w_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, w_id, z)?;
                    }
                    if let (Some(b_id), true) = (*bias, need_b) {
                        let z = Tensor::zeros(
                            runtime_shapes[b_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, b_id, z)?;
                    }
                    return Ok(true);
                }

                let (n, c, h, w) = (
                    in_shape.dims()[0],
                    in_shape.dims()[1],
                    in_shape.dims()[2],
                    in_shape.dims()[3],
                );
                let m = n.saturating_mul(h).saturating_mul(w);
                let acc_dtype = norm_acc_dtype(grad_out.dtype());
                let g_acc = cast_if_needed(grad_out, acc_dtype)?;
                let g_ch = g_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;

                if let (Some(b_id), true) = (*bias, need_b) {
                    let gb = g_ch.sum_dim(1, false)?;
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }

                if need_x || need_w {
                    let tx = get_env(fwd_env, *input)?;
                    let x_acc = cast_if_needed(tx, acc_dtype)?;
                    let x_ch = x_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;
                    let eps_t =
                        Tensor::full_with_dtype(&[1], f64::from(*eps), acc_dtype, tx.device())?;

                    let (invstd_c, x_hat) = if *training {
                        let mean_c = x_ch.mean_dim(1, true)?;
                        let centered = x_ch.sub(&mean_c)?;
                        let var_c = centered.mul(&centered)?.mean_dim(1, true)?;
                        let invstd = var_c.add(&eps_t)?.rsqrt()?;
                        let x_hat = centered.mul(&invstd)?;
                        (invstd, x_hat)
                    } else {
                        let rm_id = running_mean.ok_or_else(|| {
                            FireError::BackendError(
                                "Missing running_mean for eval BatchNorm2d backward".into(),
                            )
                        })?;
                        let rv_id = running_var.ok_or_else(|| {
                            FireError::BackendError(
                                "Missing running_var for eval BatchNorm2d backward".into(),
                            )
                        })?;
                        let rm = cast_if_needed(get_env(fwd_env, rm_id)?, acc_dtype)?
                            .reshape(&[c, 1])?;
                        let rv = cast_if_needed(get_env(fwd_env, rv_id)?, acc_dtype)?
                            .reshape(&[c, 1])?;
                        let invstd = rv.add(&eps_t)?.rsqrt()?;
                        let x_hat = x_ch.sub(&rm)?.mul(&invstd)?;
                        (invstd, x_hat)
                    };

                    if let (Some(w_id), true) = (*weight, need_w) {
                        let gw = g_ch.mul(&x_hat)?.sum_dim(1, false)?;
                        self.accumulate_grad(grad_env, w_id, gw)?;
                    }

                    if need_x {
                        let dy = match weight {
                            Some(w_id) => {
                                let w_acc = cast_if_needed(get_env(fwd_env, *w_id)?, acc_dtype)?
                                    .reshape(&[c, 1])?;
                                g_ch.mul(&w_acc)?
                            }
                            None => g_ch,
                        };
                        let dx_ch = if *training {
                            let dy_mean = dy.mean_dim(1, true)?;
                            let dy_xhat_mean = dy.mul(&x_hat)?.mean_dim(1, true)?;
                            invstd_c.mul(&dy.sub(&dy_mean)?.sub(&x_hat.mul(&dy_xhat_mean)?)?)?
                        } else {
                            dy.mul(&invstd_c)?
                        };
                        let dx = dx_ch
                            .reshape(&[c, n, h, w])?
                            .permute(&[1, 0, 2, 3])?
                            .contiguous()?;
                        self.accumulate_grad(grad_env, *input, dx)?;
                    }
                }
                Ok(true)
            }

            IrOp::GroupNorm {
                input,
                weight,
                bias,
                num_groups,
                eps,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = weight.is_some_and(|w| self.val_needs_grad[w]);
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 {
                    if need_x {
                        let z =
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if let (Some(w_id), true) = (*weight, need_w) {
                        let z = Tensor::zeros(
                            runtime_shapes[w_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, w_id, z)?;
                    }
                    if let (Some(b_id), true) = (*bias, need_b) {
                        let z = Tensor::zeros(
                            runtime_shapes[b_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, b_id, z)?;
                    }
                    return Ok(true);
                }

                let rank = in_shape.rank();
                let (n, c) = (in_shape.dims()[0], in_shape.dims()[1]);
                let spatial: usize = in_shape.dims()[2..].iter().copied().product();
                let group_elems = (c / *num_groups) * spatial;
                let acc_dtype = norm_acc_dtype(grad_out.dtype());
                let g_acc = cast_if_needed(grad_out, acc_dtype)?;
                let reduce_axes: Vec<usize> = (0..rank).filter(|&ax| ax != 1).collect();

                if let (Some(b_id), true) = (*bias, need_b) {
                    let gb = reduce_sum_axes(&g_acc, &reduce_axes)?;
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }

                if need_x || need_w {
                    let tx = get_env(fwd_env, *input)?;
                    let x_acc = cast_if_needed(tx, acc_dtype)?;
                    let x_grouped = x_acc.reshape(&[n, *num_groups, group_elems])?;
                    let mean = x_grouped.mean_dim(2, true)?;
                    let centered = x_grouped.sub(&mean)?;
                    let var = centered.mul(&centered)?.mean_dim(2, true)?;
                    let eps_t =
                        Tensor::full_with_dtype(&[1], f64::from(*eps), acc_dtype, tx.device())?;
                    let invstd = var.add(&eps_t)?.rsqrt()?;
                    let x_hat_g = centered.mul(&invstd)?;

                    if let (Some(w_id), true) = (*weight, need_w) {
                        let x_hat_nd = x_hat_g.reshape(in_shape.dims())?;
                        let gw = reduce_sum_axes(&g_acc.mul(&x_hat_nd)?, &reduce_axes)?;
                        self.accumulate_grad(grad_env, w_id, gw)?;
                    }

                    if need_x {
                        let dy_nd = match weight {
                            Some(w_id) => {
                                let mut aff = vec![1usize; rank];
                                aff[1] = c;
                                let w_acc = cast_if_needed(get_env(fwd_env, *w_id)?, acc_dtype)?
                                    .reshape(&aff)?;
                                g_acc.mul(&w_acc)?
                            }
                            None => g_acc,
                        };
                        let dy_g = dy_nd.reshape(&[n, *num_groups, group_elems])?;
                        let dy_mean = dy_g.mean_dim(2, true)?;
                        let dy_xhat_mean = dy_g.mul(&x_hat_g)?.mean_dim(2, true)?;
                        let dx_g =
                            invstd.mul(&dy_g.sub(&dy_mean)?.sub(&x_hat_g.mul(&dy_xhat_mean)?)?)?;
                        let dx = dx_g.reshape(in_shape.dims())?;
                        self.accumulate_grad(grad_env, *input, dx)?;
                    }
                }
                Ok(true)
            }

            IrOp::Pad {
                input, pad, mode, ..
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if *mode == IrPadMode::Constant {
                    let pad_neg: Vec<isize> = pad
                        .iter()
                        .map(|&p| {
                            p.checked_neg().ok_or_else(|| {
                                FireError::InvalidArgument(format!(
                                    "pad backward negation overflow for {p}"
                                ))
                            })
                        })
                        .collect::<FireResult<_>>()?;
                    let (out_shape, buf) =
                        grad_out.with_view(|vg| fire_backend::run_pad(vg, &pad_neg, 0.0))?;
                    Tensor::from_storage_buffer(buf, out_shape, grad_out.dtype())
                } else if in_shape.numel() == 0
                    || grad_out.numel() == 0
                    || grad_out.device() == Device::Meta
                {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let rank = in_shape.rank();
                    let l_pad = pad.len() / 2;
                    let mut cur = grad_out.clone();
                    for k in (0..l_pad).rev() {
                        let left = pad[2 * k];
                        let right = pad[2 * k + 1];
                        if left == 0 && right == 0 {
                            continue;
                        }
                        let axis = rank - 1 - k;
                        let in_len = in_shape.dims()[axis];
                        let idx_vals = build_pad_axis_indices(in_len, left, right, *mode)?;
                        let mut next_dims = cur.dims().to_vec();
                        next_dims[axis] = in_len;
                        let mut idx_shape = vec![1usize; rank];
                        idx_shape[axis] = idx_vals.len();
                        let idx_t = Tensor::from_i32(&idx_vals, &idx_shape, cur.device())?
                            .expand(cur.dims())?;
                        let zeros = Tensor::zeros(&next_dims, cur.dtype(), cur.device())?;
                        cur = zeros.scatter_add(axis as isize, &idx_t, &cur)?;
                    }
                    cur
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Conv3d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|b| self.val_needs_grad[b]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = Conv3dParams {
                    stride: *stride,
                    padding: *padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::cpu::spatial_ext::run_conv3d_backward(
                        vs[0], vs[1], vs[2], need_b, params,
                    )
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv3d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb =
                        Tensor::from_storage_buffer(buf, runtime_shapes[b_id].clone(), tx.dtype());
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::Interpolate {
                input,
                mode,
                align_corners,
                ..
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let interp_mode = decode_interpolate_mode(*mode)?;
                let gx_buf = grad_out.with_view(|vgo| {
                    fire_backend::cpu::spatial_ext::run_interpolate_backward(
                        vgo,
                        in_shape,
                        interp_mode,
                        *align_corners,
                    )
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::GridSample {
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            } => {
                let need_input = self.val_needs_grad[*input];
                let need_grid = self.val_needs_grad[*grid];
                if !need_input && !need_grid {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tg = get_env(fwd_env, *grid)?;
                let gs_mode = decode_grid_sample_mode(*mode)?;
                let gs_pad = decode_grid_sample_padding_mode(*padding_mode)?;
                let (gi_buf, gg_buf) = with_tensor_views(&[grad_out, tx, tg], |vs| {
                    fire_backend::run_grid_sample_backward(
                        vs[0],
                        vs[1],
                        vs[2],
                        gs_mode,
                        gs_pad,
                        *align_corners,
                        need_input,
                        need_grid,
                    )
                })?;
                if need_input {
                    let buf = gi_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grid_sample_backward omitted required input gradient".into(),
                        )
                    })?;
                    let gi = Tensor::from_storage_buffer(buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gi)?;
                }
                if need_grid {
                    let buf = gg_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grid_sample_backward omitted required grid gradient".into(),
                        )
                    })?;
                    let gg = Tensor::from_storage_buffer(buf, tg.shape().clone(), tg.dtype());
                    self.accumulate_grad(grad_env, *grid, gg)?;
                }
                Ok(true)
            }

            IrOp::ConvTranspose1d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = ConvTranspose1dParams {
                    stride: *stride,
                    padding: *padding,
                    output_padding: *output_padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::cpu::spatial_ext::run_conv_transpose1d_backward(
                        vs[0], vs[1], vs[2], need_b, params,
                    )
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv_transpose1d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb = Tensor::from_storage_buffer(
                        buf,
                        runtime_shapes[b_id].clone(),
                        grad_out.dtype(),
                    );
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::ConvTranspose2d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = ConvTranspose2dParams {
                    stride: *stride,
                    padding: *padding,
                    output_padding: *output_padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::cpu::spatial_ext::run_conv_transpose2d_backward(
                        vs[0], vs[1], vs[2], need_b, params,
                    )
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv_transpose2d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb = Tensor::from_storage_buffer(
                        buf,
                        runtime_shapes[b_id].clone(),
                        grad_out.dtype(),
                    );
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::ConvTranspose3d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let params = ConvTranspose3dParams {
                    stride: *stride,
                    padding: *padding,
                    output_padding: *output_padding,
                    dilation: *dilation,
                    groups: *groups,
                };
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::cpu::spatial_ext::run_conv_transpose3d_backward(
                        vs[0], vs[1], vs[2], need_b, params,
                    )
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let buf = gb_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "conv_transpose3d_backward omitted required bias gradient".into(),
                        )
                    })?;
                    let gb = Tensor::from_storage_buffer(
                        buf,
                        runtime_shapes[b_id].clone(),
                        grad_out.dtype(),
                    );
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::InstanceNorm {
                input,
                weight,
                bias,
                eps,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = weight.is_some_and(|w| self.val_needs_grad[w]);
                let need_b = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 {
                    if need_x {
                        let z =
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if let (Some(w_id), true) = (*weight, need_w) {
                        let z = Tensor::zeros(
                            runtime_shapes[w_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, w_id, z)?;
                    }
                    if let (Some(b_id), true) = (*bias, need_b) {
                        let z = Tensor::zeros(
                            runtime_shapes[b_id].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, b_id, z)?;
                    }
                    return Ok(true);
                }

                let rank = in_shape.rank();
                let (n, c) = (in_shape.dims()[0], in_shape.dims()[1]);
                let spatial: usize = in_shape.dims()[2..].iter().copied().product();
                let acc_dtype = norm_acc_dtype(grad_out.dtype());
                let g_acc = cast_if_needed(grad_out, acc_dtype)?;
                let reduce_axes: Vec<usize> = (0..rank).filter(|&ax| ax != 1).collect();

                if let (Some(b_id), true) = (*bias, need_b) {
                    let gb = reduce_sum_axes(&g_acc, &reduce_axes)?;
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }

                if need_x || need_w {
                    let tx = get_env(fwd_env, *input)?;
                    let x_acc = cast_if_needed(tx, acc_dtype)?;
                    let x_flat = x_acc.reshape(&[n, c, spatial])?;
                    let mean = x_flat.mean_dim(2, true)?;
                    let centered = x_flat.sub(&mean)?;
                    let var = centered.mul(&centered)?.mean_dim(2, true)?;
                    let eps_t =
                        Tensor::full_with_dtype(&[1], f64::from(*eps), acc_dtype, tx.device())?;
                    let invstd = var.add(&eps_t)?.rsqrt()?;
                    let x_hat = centered.mul(&invstd)?;

                    if let (Some(w_id), true) = (*weight, need_w) {
                        let x_hat_nd = x_hat.reshape(in_shape.dims())?;
                        let gw = reduce_sum_axes(&g_acc.mul(&x_hat_nd)?, &reduce_axes)?;
                        self.accumulate_grad(grad_env, w_id, gw)?;
                    }

                    if need_x {
                        let dy_nd = match weight {
                            Some(w_id) => {
                                let mut aff = vec![1usize; rank];
                                aff[1] = c;
                                let w_acc = cast_if_needed(get_env(fwd_env, *w_id)?, acc_dtype)?
                                    .reshape(&aff)?;
                                g_acc.mul(&w_acc)?
                            }
                            None => g_acc,
                        };
                        let dy_flat = dy_nd.reshape(&[n, c, spatial])?;
                        let dy_mean = dy_flat.mean_dim(2, true)?;
                        let dy_xhat_mean = dy_flat.mul(&x_hat)?.mean_dim(2, true)?;
                        let dx_flat =
                            invstd.mul(&dy_flat.sub(&dy_mean)?.sub(&x_hat.mul(&dy_xhat_mean)?)?)?;
                        let dx = dx_flat.reshape(in_shape.dims())?;
                        self.accumulate_grad(grad_env, *input, dx)?;
                    }
                }
                Ok(true)
            }

            IrOp::AdaptiveMaxPool2d { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let indices = aux_saved.ok_or_else(|| {
                    FireError::BackendError(
                        "Missing saved argmax indices for AdaptiveMaxPool2d backward".into(),
                    )
                })?;
                let in_shape = &runtime_shapes[*input];
                let gx_buf = with_tensor_views(&[grad_out, indices], |vs| {
                    fire_backend::cpu::spatial_ext::run_adaptive_max_pool2d_backward(
                        vs[0], vs[1], in_shape,
                    )
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, in_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::AffineGrid {
                theta,
                size,
                align_corners,
            } => {
                if !self.val_needs_grad[*theta] {
                    return Ok(true);
                }
                let mut eff_size = size.clone();
                if let (Some(dst), Some(&batch)) = (eff_size.first_mut(), grad_out.dims().first()) {
                    *dst = batch;
                }
                let (gt_shape, gt_buf) = grad_out.with_view(|vgo| {
                    fire_backend::run_affine_grid_backward(vgo, &eff_size, *align_corners)
                })?;
                let gt = Tensor::from_storage_buffer(gt_buf, gt_shape, grad_out.dtype());
                self.accumulate_grad(grad_env, *theta, gt)?;
                Ok(true)
            }

            _ => Ok(false),
        }
    }
}
