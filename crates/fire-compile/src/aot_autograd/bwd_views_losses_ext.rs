//! Reverse-mode AOT backward rules for clamping, masking, indexing, extended activations,
//! scalar losses, view/shape transforms, extrema/logsumexp reductions, scans, and fused ternary ops.

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult, Shape};

use super::bwd_core_math_norm::{
    extrema_reduce_backward, reduce_grad_to_shape, resolve_usize_reduce_dims, restore_reduced_shape,
};
use super::schedule_liveness::CompiledTrainingGraph;
use crate::executor::{
    cast_if_needed, dim_usize_to_isize, get_env, run_binary_op, run_softplus_fwd, run_unary_op,
    scalar_const_like, with_tensor_views, SELU_ALPHA, SELU_SCALE,
};
use crate::ir::{IrOp, ValueId};

impl CompiledTrainingGraph {
    pub(super) fn bwd_views_losses_ext(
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
            IrOp::Clamp { input, min, max } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let gx_buf = with_tensor_views(&[grad_out, tx], |vs| {
                    fire_backend::run_clamp_backward(vs[0], vs[1], *min, *max)
                })?;
                let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Where { condition, x, y } => {
                let need_x = self.val_needs_grad[*x];
                let need_y = self.val_needs_grad[*y];
                if !need_x && !need_y {
                    return Ok(true);
                }
                let cond = get_env(fwd_env, *condition)?;
                let zeros = Tensor::zeros(grad_out.dims(), grad_out.dtype(), grad_out.device())?;
                if need_x {
                    let gx = reduce_grad_to_shape(
                        &Tensor::where_cond(cond, grad_out, &zeros)?,
                        &runtime_shapes[*x],
                    )?;
                    self.accumulate_grad(grad_env, *x, gx)?;
                }
                if need_y {
                    let gy = reduce_grad_to_shape(
                        &Tensor::where_cond(cond, &zeros, grad_out)?,
                        &runtime_shapes[*y],
                    )?;
                    self.accumulate_grad(grad_env, *y, gy)?;
                }
                Ok(true)
            }

            IrOp::Gather { input, dim, index } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    grad_out.clone()
                } else if in_shape.numel() == 0 || grad_out.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let d = in_shape.resolve_dim(*dim)?;
                    let ti = get_env(fwd_env, *index)?;
                    let zeros =
                        Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    zeros.scatter_add(d as isize, ti, grad_out)?
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::IndexSelect { input, dim, index } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    reduce_grad_to_shape(grad_out, in_shape)?
                } else if in_shape.numel() == 0 || grad_out.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let d = in_shape.resolve_dim(*dim)?;
                    let ti = get_env(fwd_env, *index)?;
                    let mut idx_shape = vec![1usize; in_shape.rank()];
                    idx_shape[d] = ti.dims()[0];
                    let idx_exp = ti.reshape(&idx_shape)?.expand(grad_out.dims())?;
                    let zeros =
                        Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    zeros.scatter_add(d as isize, &idx_exp, grad_out)?
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::LeakyRelu { x, negative_slope } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let pos = tx.gt_scalar(0.0)?;
                let slope = scalar_const_like(*negative_slope, grad_out)?;
                let neg_g = run_binary_op(BinaryOp::Mul, grad_out, &slope)?;
                let gx = Tensor::where_cond(&pos, grad_out, &neg_g)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Elu { x, alpha } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let pos = tx.gt_scalar(0.0)?;
                let zero = scalar_const_like(0.0, tx)?;
                let x_neg = Tensor::where_cond(&pos, &zero, tx)?;
                let alpha_t = scalar_const_like(*alpha, tx)?;
                let neg_deriv = run_binary_op(
                    BinaryOp::Mul,
                    &alpha_t,
                    &run_unary_op(UnaryOp::Exp, &x_neg)?,
                )?;
                let neg_g = run_binary_op(BinaryOp::Mul, grad_out, &neg_deriv)?;
                let gx = Tensor::where_cond(&pos, grad_out, &neg_g)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Selu { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let pos = tx.gt_scalar(0.0)?;
                let zero = scalar_const_like(0.0, tx)?;
                let x_neg = Tensor::where_cond(&pos, &zero, tx)?;
                let scale_t = scalar_const_like(SELU_SCALE, grad_out)?;
                let sa_t = scalar_const_like(SELU_SCALE * SELU_ALPHA, tx)?;
                let pos_g = run_binary_op(BinaryOp::Mul, grad_out, &scale_t)?;
                let neg_deriv =
                    run_binary_op(BinaryOp::Mul, &sa_t, &run_unary_op(UnaryOp::Exp, &x_neg)?)?;
                let neg_g = run_binary_op(BinaryOp::Mul, grad_out, &neg_deriv)?;
                let gx = Tensor::where_cond(&pos, &pos_g, &neg_g)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Mish { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let sp = run_softplus_fwd(tx, 1.0, 20.0)?;
                let t = run_unary_op(UnaryOp::Tanh, &sp)?;
                let s = run_unary_op(UnaryOp::Sigmoid, tx)?;
                let one = scalar_const_like(1.0, tx)?;
                let sech2 =
                    run_binary_op(BinaryOp::Sub, &one, &run_unary_op(UnaryOp::Square, &t)?)?;
                let x_sech2 = run_binary_op(BinaryOp::Mul, tx, &sech2)?;
                let deriv = run_binary_op(
                    BinaryOp::Add,
                    &t,
                    &run_binary_op(BinaryOp::Mul, &x_sech2, &s)?,
                )?;
                let gx = run_binary_op(BinaryOp::Mul, grad_out, &deriv)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Hardswish { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let le_neg3 = tx.le_scalar(-3.0)?;
                let ge_pos3 = tx.ge_scalar(3.0)?;
                let zero = scalar_const_like(0.0, grad_out)?;
                let two = scalar_const_like(2.0, tx)?;
                let three = scalar_const_like(3.0, tx)?;
                let inv6 = scalar_const_like(1.0 / 6.0, tx)?;
                let two_x_p3 = run_binary_op(
                    BinaryOp::Add,
                    &run_binary_op(BinaryOp::Mul, &two, tx)?,
                    &three,
                )?;
                let mid_deriv = run_binary_op(BinaryOp::Mul, &two_x_p3, &inv6)?;
                let mid_g = run_binary_op(BinaryOp::Mul, grad_out, &mid_deriv)?;
                let hi_or_mid = Tensor::where_cond(&ge_pos3, grad_out, &mid_g)?;
                let gx = Tensor::where_cond(&le_neg3, &zero, &hi_or_mid)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Hardsigmoid { x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let in_range = tx.gt_scalar(-3.0)?.logical_and(&tx.lt_scalar(3.0)?)?;
                let zero = scalar_const_like(0.0, grad_out)?;
                let inv6 = scalar_const_like(1.0 / 6.0, grad_out)?;
                let mid_g = run_binary_op(BinaryOp::Mul, grad_out, &inv6)?;
                let gx = Tensor::where_cond(&in_range, &mid_g, &zero)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Softplus { x, beta, threshold } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let beta_t = scalar_const_like(*beta, tx)?;
                let bx = run_binary_op(BinaryOp::Mul, tx, &beta_t)?;
                let above = bx.gt_scalar(*threshold)?;
                let sig_bx = run_unary_op(UnaryOp::Sigmoid, &bx)?;
                let below_g = run_binary_op(BinaryOp::Mul, grad_out, &sig_bx)?;
                let gx = Tensor::where_cond(&above, grad_out, &below_g)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::MseLoss { input, target } => {
                let need_i = self.val_needs_grad[*input];
                let need_t = self.val_needs_grad[*target];
                if !need_i && !need_t {
                    return Ok(true);
                }
                let ti = get_env(fwd_env, *input)?;
                let tt = get_env(fwd_env, *target)?;
                let diff = run_binary_op(BinaryOp::Sub, ti, tt)?;
                let numel = diff.numel();
                if numel == 0 {
                    if need_i {
                        let z = Tensor::zeros(
                            runtime_shapes[*input].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if need_t {
                        let z = Tensor::zeros(
                            runtime_shapes[*target].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *target, z)?;
                    }
                    return Ok(true);
                }
                let scale = scalar_const_like(2.0 / numel as f64, &diff)?;
                let g_scaled = run_binary_op(BinaryOp::Mul, grad_out, &scale)?;
                let d_diff = run_binary_op(BinaryOp::Mul, &g_scaled, &diff)?;
                if need_i {
                    let gi = reduce_grad_to_shape(&d_diff, &runtime_shapes[*input])?;
                    self.accumulate_grad(grad_env, *input, gi)?;
                }
                if need_t {
                    let neg_d = run_unary_op(UnaryOp::Neg, &d_diff)?;
                    let gt = reduce_grad_to_shape(&neg_d, &runtime_shapes[*target])?;
                    self.accumulate_grad(grad_env, *target, gt)?;
                }
                Ok(true)
            }

            IrOp::BceWithLogitsLoss { input, target } => {
                let need_i = self.val_needs_grad[*input];
                let need_t = self.val_needs_grad[*target];
                if !need_i && !need_t {
                    return Ok(true);
                }
                let bcast_shape =
                    Shape::broadcast(&runtime_shapes[*input], &runtime_shapes[*target])?;
                let numel = bcast_shape.numel();
                if numel == 0 {
                    if need_i {
                        let z = Tensor::zeros(
                            runtime_shapes[*input].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if need_t {
                        let z = Tensor::zeros(
                            runtime_shapes[*target].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *target, z)?;
                    }
                    return Ok(true);
                }
                let dt = grad_out.dtype();
                let tx = cast_if_needed(get_env(fwd_env, *input)?, dt)?;
                let inv_n = scalar_const_like(1.0 / numel as f64, grad_out)?;
                let g_scaled = run_binary_op(BinaryOp::Mul, grad_out, &inv_n)?;
                if need_i {
                    let tt = cast_if_needed(get_env(fwd_env, *target)?, dt)?;
                    let sig = run_unary_op(UnaryOp::Sigmoid, &tx)?;
                    let diff = run_binary_op(BinaryOp::Sub, &sig, &tt)?;
                    let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &diff)?;
                    let gi = reduce_grad_to_shape(&raw, &runtime_shapes[*input])?;
                    self.accumulate_grad(grad_env, *input, gi)?;
                }
                if need_t {
                    let neg_x = run_unary_op(UnaryOp::Neg, &tx)?.expand(bcast_shape.dims())?;
                    let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &neg_x)?;
                    let gt = reduce_grad_to_shape(&raw, &runtime_shapes[*target])?;
                    self.accumulate_grad(grad_env, *target, gt)?;
                }
                Ok(true)
            }

            IrOp::KlDivLoss {
                input,
                target,
                batchmean,
                log_target,
            } => {
                let need_i = self.val_needs_grad[*input];
                let need_t = self.val_needs_grad[*target];
                if !need_i && !need_t {
                    return Ok(true);
                }
                let bcast_shape =
                    Shape::broadcast(&runtime_shapes[*input], &runtime_shapes[*target])?;
                let denom = if *batchmean {
                    let Some(&batch) = runtime_shapes[*input].dims().first() else {
                        return Err(FireError::InvalidArgument(
                            "KlDivLoss with batchmean=true requires input rank >= 1".into(),
                        ));
                    };
                    batch
                } else {
                    bcast_shape.numel()
                };
                if denom == 0 || bcast_shape.numel() == 0 {
                    if need_i {
                        let z = Tensor::zeros(
                            runtime_shapes[*input].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *input, z)?;
                    }
                    if need_t {
                        let z = Tensor::zeros(
                            runtime_shapes[*target].dims(),
                            grad_out.dtype(),
                            grad_out.device(),
                        )?;
                        self.accumulate_grad(grad_env, *target, z)?;
                    }
                    return Ok(true);
                }
                let dt = grad_out.dtype();
                let denom_t = scalar_const_like(denom as f64, grad_out)?;
                let g_scaled = run_binary_op(BinaryOp::Div, grad_out, &denom_t)?;
                let tt = cast_if_needed(get_env(fwd_env, *target)?, dt)?;

                if *log_target {
                    let exp_t = run_unary_op(UnaryOp::Exp, &tt)?;
                    if need_i {
                        let neg_exp =
                            run_unary_op(UnaryOp::Neg, &exp_t)?.expand(bcast_shape.dims())?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &neg_exp)?;
                        let gi = reduce_grad_to_shape(&raw, &runtime_shapes[*input])?;
                        self.accumulate_grad(grad_env, *input, gi)?;
                    }
                    if need_t {
                        let tx = cast_if_needed(get_env(fwd_env, *input)?, dt)?;
                        let one = scalar_const_like(1.0, &tt)?;
                        let inner = run_binary_op(
                            BinaryOp::Add,
                            &run_binary_op(BinaryOp::Sub, &tt, &tx)?,
                            &one,
                        )?;
                        let deriv = run_binary_op(BinaryOp::Mul, &exp_t, &inner)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &deriv)?;
                        let gt = reduce_grad_to_shape(&raw, &runtime_shapes[*target])?;
                        self.accumulate_grad(grad_env, *target, gt)?;
                    }
                } else {
                    let is_zero = tt.eq_scalar(0.0)?;
                    let zero = scalar_const_like(0.0, &tt)?;
                    if need_i {
                        let neg_t = run_unary_op(UnaryOp::Neg, &tt)?;
                        let masked = Tensor::where_cond(&is_zero, &zero, &neg_t)?
                            .expand(bcast_shape.dims())?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &masked)?;
                        let gi = reduce_grad_to_shape(&raw, &runtime_shapes[*input])?;
                        self.accumulate_grad(grad_env, *input, gi)?;
                    }
                    if need_t {
                        let tx = cast_if_needed(get_env(fwd_env, *input)?, dt)?;
                        let one = scalar_const_like(1.0, &tt)?;
                        let safe_t = Tensor::where_cond(&is_zero, &one, &tt)?;
                        let log_t = run_unary_op(UnaryOp::Log, &safe_t)?;
                        let deriv = run_binary_op(
                            BinaryOp::Sub,
                            &run_binary_op(BinaryOp::Add, &log_t, &one)?,
                            &tx,
                        )?;
                        let masked = Tensor::where_cond(&is_zero, &zero, &deriv)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &masked)?;
                        let gt = reduce_grad_to_shape(&raw, &runtime_shapes[*target])?;
                        self.accumulate_grad(grad_env, *target, gt)?;
                    }
                }
                Ok(true)
            }

            IrOp::Permute { input, dims } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let rank = dims.len();
                let mut seen = vec![false; rank];
                let mut inv_dims = vec![0usize; rank];
                for (out_idx, &src_dim) in dims.iter().enumerate() {
                    if src_dim >= rank || seen[src_dim] {
                        return Err(FireError::InvalidArgument(format!(
                            "Permute backward: invalid permutation {dims:?} for rank {rank}"
                        )));
                    }
                    seen[src_dim] = true;
                    inv_dims[src_dim] = out_idx;
                }
                let gx = grad_out.permute(&inv_dims)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Slice {
                input,
                dim,
                start,
                step,
                ..
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if grad_out.numel() == 0
                    || in_shape.numel() == 0
                    || grad_out.device() == Device::Meta
                {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let rank = in_shape.rank();
                    if *dim >= rank {
                        return Err(FireError::InvalidArgument(format!(
                            "Slice backward: dim {dim} out of range for shape {in_shape}"
                        )));
                    }
                    if *step == 0 {
                        return Err(FireError::InvalidArgument(
                            "Slice backward: step must be positive".into(),
                        ));
                    }
                    let dim_size = in_shape.dims()[*dim];
                    let start_val = (*start).min(dim_size);
                    let out_len = grad_out.dims()[*dim];
                    let mut cur = if *step == 1 || out_len <= 1 {
                        grad_out.clone()
                    } else {
                        let expanded =
                            grad_out.unsqueeze(dim_usize_to_isize(*dim + 1, "Slice backward")?)?;
                        let mut step_pad = vec![0isize; 2 * (rank - *dim)];
                        let step_pair = step_pad.len() - 2;
                        step_pad[step_pair + 1] = isize::try_from(*step - 1).map_err(|_| {
                            FireError::InvalidArgument(
                                "Slice backward: step exceeds isize::MAX".into(),
                            )
                        })?;
                        let dilated = expanded.pad(&step_pad, 0.0)?;
                        let mut flat_dims = grad_out.dims().to_vec();
                        flat_dims[*dim] = out_len.checked_mul(*step).ok_or_else(|| {
                            FireError::InvalidArgument(
                                "Slice backward: dilated size overflow".into(),
                            )
                        })?;
                        dilated.reshape(&flat_dims)?
                    };
                    let avail = dim_size.saturating_sub(start_val);
                    if cur.dims()[*dim] > avail {
                        cur = cur.narrow(dim_usize_to_isize(*dim, "Slice backward")?, 0, avail)?;
                    }
                    let right = avail.saturating_sub(cur.dims()[*dim]);
                    if start_val == 0 && right == 0 {
                        cur
                    } else {
                        let mut pad_pairs = vec![0isize; 2 * (rank - *dim)];
                        let pair_start = pad_pairs.len() - 2;
                        pad_pairs[pair_start] = start_val as isize;
                        pad_pairs[pair_start + 1] = right as isize;
                        cur.pad(&pad_pairs, 0.0)?
                    }
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Select { input, dim, index } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if grad_out.numel() == 0
                    || in_shape.numel() == 0
                    || grad_out.device() == Device::Meta
                {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let rank = in_shape.rank();
                    if *dim >= rank {
                        return Err(FireError::InvalidArgument(format!(
                            "Select backward: dim {dim} out of range for shape {in_shape}"
                        )));
                    }
                    let dim_size = in_shape.dims()[*dim];
                    if *index >= dim_size {
                        return Err(FireError::OutOfBounds(format!(
                            "Select backward: index {index} out of range for dim {dim} of size {dim_size}"
                        )));
                    }
                    let unsqueezed =
                        grad_out.unsqueeze(dim_usize_to_isize(*dim, "Select backward")?)?;
                    let left = *index;
                    let right = dim_size - *index - 1;
                    if left == 0 && right == 0 {
                        unsqueezed
                    } else {
                        let mut pad_pairs = vec![0isize; 2 * (rank - *dim)];
                        let pair_start = pad_pairs.len() - 2;
                        pad_pairs[pair_start] = left as isize;
                        pad_pairs[pair_start + 1] = right as isize;
                        unsqueezed.pad(&pad_pairs, 0.0)?
                    }
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Unsqueeze { input, dim } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let d = dim_usize_to_isize(*dim, "Unsqueeze backward")?;
                let gx = grad_out.squeeze_dim(d)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Squeeze { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let gx = grad_out.reshape(runtime_shapes[*input].dims())?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Cat { inputs, dim } => {
                let d = dim_usize_to_isize(*dim, "Cat backward")?;
                let mut offset = 0usize;
                for &inp_id in inputs {
                    let inp_shape = &runtime_shapes[inp_id];
                    if *dim >= inp_shape.rank() {
                        return Err(FireError::InvalidArgument(format!(
                            "Cat backward: dim {dim} out of range for shape {inp_shape}"
                        )));
                    }
                    let len = inp_shape.dims()[*dim];
                    if self.val_needs_grad[inp_id] {
                        let slice = grad_out.narrow(d, offset, len)?;
                        self.accumulate_grad(grad_env, inp_id, slice)?;
                    }
                    offset = offset.checked_add(len).ok_or_else(|| {
                        FireError::InvalidArgument("Cat backward: offset overflow".into())
                    })?;
                }
                Ok(true)
            }

            IrOp::Stack { inputs, dim } => {
                let d = dim_usize_to_isize(*dim, "Stack backward")?;
                for (i, &inp_id) in inputs.iter().enumerate() {
                    if self.val_needs_grad[inp_id] {
                        let idx = isize::try_from(i).map_err(|_| {
                            FireError::InvalidArgument(format!(
                                "Stack backward: index {i} exceeds isize::MAX"
                            ))
                        })?;
                        let gi = grad_out.select(d, idx)?;
                        self.accumulate_grad(grad_env, inp_id, gi)?;
                    }
                }
                Ok(true)
            }

            IrOp::LogSoftmax { input, dim } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let y = get_env(fwd_env, fwd_id)?;
                if y.numel() == 0 || grad_out.device() == Device::Meta {
                    let z = Tensor::zeros(y.dims(), y.dtype(), y.device())?;
                    self.accumulate_grad(grad_env, *input, z)?;
                    return Ok(true);
                }
                let d = y
                    .shape()
                    .resolve_dim(dim_usize_to_isize(*dim, "LogSoftmax backward")?)?;
                let (sum_shape, sum_buf) = grad_out
                    .with_view(|vg| fire_backend::run_reduce(ReduceOp::Sum, vg, d, true))?;
                let sum_g = Tensor::from_storage_buffer(sum_buf, sum_shape, grad_out.dtype());
                let probs = run_unary_op(UnaryOp::Exp, y)?;
                let prod = run_binary_op(BinaryOp::Mul, &probs, &sum_g)?;
                let gx = run_binary_op(BinaryOp::Sub, grad_out, &prod)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::LogSumExp {
                input,
                dims,
                keepdim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                if in_shape.numel() == 0 || grad_out.device() == Device::Meta {
                    let z = Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    self.accumulate_grad(grad_env, *input, z)?;
                    return Ok(true);
                }
                if in_shape.rank() == 0 {
                    let gx = grad_out.reshape(&[])?;
                    self.accumulate_grad(grad_env, *input, gx)?;
                    return Ok(true);
                }
                let resolved = resolve_usize_reduce_dims(in_shape, dims, "LogSumExp backward")?;
                let tx = get_env(fwd_env, *input)?;
                let lse = get_env(fwd_env, fwd_id)?;
                let g_restored = restore_reduced_shape(grad_out, in_shape, &resolved, *keepdim)?;
                let lse_restored = restore_reduced_shape(lse, in_shape, &resolved, *keepdim)?;
                let diff = run_binary_op(BinaryOp::Sub, tx, &lse_restored)?;
                let prob = run_unary_op(UnaryOp::Exp, &diff)?;
                let gx = run_binary_op(BinaryOp::Mul, &g_restored, &prob)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Amax {
                input,
                dims,
                keepdim,
            }
            | IrOp::Amin {
                input,
                dims,
                keepdim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let resolved = resolve_usize_reduce_dims(in_shape, dims, "Amax/Amin backward")?;
                let tx = get_env(fwd_env, *input)?;
                let ty = get_env(fwd_env, fwd_id)?;
                let gx = extrema_reduce_backward(
                    tx,
                    ty,
                    grad_out,
                    in_shape,
                    dims.is_empty(),
                    &resolved,
                    *keepdim,
                )?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                value,
            } => {
                let need_in = self.val_needs_grad[*input];
                let need_t1 = self.val_needs_grad[*tensor1];
                let need_t2 = self.val_needs_grad[*tensor2];
                if !need_in && !need_t1 && !need_t2 {
                    return Ok(true);
                }
                let promoted_dt = node.dtype;
                let g = cast_if_needed(grad_out, promoted_dt)?;
                if need_in {
                    let gi = reduce_grad_to_shape(&g, &runtime_shapes[*input])?;
                    let grad_input = cast_if_needed(&gi, self.fwd_graph.nodes[*input].dtype)?;
                    self.accumulate_grad(grad_env, *input, grad_input)?;
                }
                if need_t1 || need_t2 {
                    let val_t = scalar_const_like(*value, &g)?;
                    let g_scaled = run_binary_op(BinaryOp::Mul, &g, &val_t)?;
                    if need_t1 {
                        let t2 = cast_if_needed(get_env(fwd_env, *tensor2)?, promoted_dt)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &t2)?;
                        let gt1 = reduce_grad_to_shape(&raw, &runtime_shapes[*tensor1])?;
                        let grad_t1 = cast_if_needed(&gt1, self.fwd_graph.nodes[*tensor1].dtype)?;
                        self.accumulate_grad(grad_env, *tensor1, grad_t1)?;
                    }
                    if need_t2 {
                        let t1 = cast_if_needed(get_env(fwd_env, *tensor1)?, promoted_dt)?;
                        let raw = run_binary_op(BinaryOp::Mul, &g_scaled, &t1)?;
                        let gt2 = reduce_grad_to_shape(&raw, &runtime_shapes[*tensor2])?;
                        let grad_t2 = cast_if_needed(&gt2, self.fwd_graph.nodes[*tensor2].dtype)?;
                        self.accumulate_grad(grad_env, *tensor2, grad_t2)?;
                    }
                }
                Ok(true)
            }

            IrOp::Cdist { x1, x2, p } => {
                let need_1 = self.val_needs_grad[*x1];
                let need_2 = self.val_needs_grad[*x2];
                if !need_1 && !need_2 {
                    return Ok(true);
                }
                let tx1 = get_env(fwd_env, *x1)?;
                let tx2 = get_env(fwd_env, *x2)?;
                let tdist = get_env(fwd_env, fwd_id)?;
                let (gx1_buf, gx2_buf) = with_tensor_views(&[grad_out, tx1, tx2, tdist], |vs| {
                    fire_backend::run_cdist_backward(vs[0], vs[1], vs[2], vs[3], *p)
                })?;
                if need_1 {
                    let raw =
                        Tensor::from_storage_buffer(gx1_buf, tx1.shape().clone(), tx1.dtype());
                    let gx1 = reduce_grad_to_shape(&raw, &runtime_shapes[*x1])?;
                    self.accumulate_grad(grad_env, *x1, gx1)?;
                }
                if need_2 {
                    let raw =
                        Tensor::from_storage_buffer(gx2_buf, tx2.shape().clone(), tx2.dtype());
                    let gx2 = reduce_grad_to_shape(&raw, &runtime_shapes[*x2])?;
                    self.accumulate_grad(grad_env, *x2, gx2)?;
                }
                Ok(true)
            }

            IrOp::Kron { a, b } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                if !need_a && !need_b {
                    return Ok(true);
                }
                let shape_a = &runtime_shapes[*a];
                let shape_b = &runtime_shapes[*b];
                let dt = node.dtype;
                let dev = grad_out.device();
                if grad_out.numel() == 0 {
                    if need_a {
                        self.accumulate_grad(
                            grad_env,
                            *a,
                            Tensor::zeros(shape_a.dims(), self.fwd_graph.nodes[*a].dtype, dev)?,
                        )?;
                    }
                    if need_b {
                        self.accumulate_grad(
                            grad_env,
                            *b,
                            Tensor::zeros(shape_b.dims(), self.fwd_graph.nodes[*b].dtype, dev)?,
                        )?;
                    }
                    return Ok(true);
                }

                let g = cast_if_needed(grad_out, dt)?;
                let max_dim = shape_a.rank().max(shape_b.rank());
                if max_dim == 0 {
                    if need_a {
                        let tb = cast_if_needed(get_env(fwd_env, *b)?, dt)?;
                        let ga = run_binary_op(BinaryOp::Mul, &g, &tb)?;
                        self.accumulate_grad(grad_env, *a, ga)?;
                    }
                    if need_b {
                        let ta = cast_if_needed(get_env(fwd_env, *a)?, dt)?;
                        let gb = run_binary_op(BinaryOp::Mul, &g, &ta)?;
                        self.accumulate_grad(grad_env, *b, gb)?;
                    }
                    return Ok(true);
                }

                let pad_a = max_dim - shape_a.rank();
                let pad_b = max_dim - shape_b.rank();
                let mut interleaved = Vec::with_capacity(2 * max_dim);
                let mut a_view_dims = Vec::with_capacity(2 * max_dim);
                let mut b_view_dims = Vec::with_capacity(2 * max_dim);
                for i in 0..max_dim {
                    let da = if i >= pad_a {
                        shape_a.dims()[i - pad_a]
                    } else {
                        1
                    };
                    let db = if i >= pad_b {
                        shape_b.dims()[i - pad_b]
                    } else {
                        1
                    };
                    interleaved.push(da);
                    interleaved.push(db);
                    a_view_dims.push(da);
                    a_view_dims.push(1);
                    b_view_dims.push(1);
                    b_view_dims.push(db);
                }
                let g_res = g.reshape(&interleaved)?;

                if need_a {
                    let tb = cast_if_needed(get_env(fwd_env, *b)?, dt)?;
                    let b_res = tb.reshape(&b_view_dims)?;
                    let mut acc = run_binary_op(BinaryOp::Mul, &g_res, &b_res)?;
                    for d in (0..max_dim).rev() {
                        let (s, buf) = acc.with_view(|v| {
                            fire_backend::run_reduce(ReduceOp::Sum, v, 2 * d + 1, false)
                        })?;
                        acc = Tensor::from_storage_buffer(buf, s, dt);
                    }
                    let ga = acc.reshape(shape_a.dims())?;
                    self.accumulate_grad(grad_env, *a, ga)?;
                }
                if need_b {
                    let ta = cast_if_needed(get_env(fwd_env, *a)?, dt)?;
                    let a_res = ta.reshape(&a_view_dims)?;
                    let mut acc = run_binary_op(BinaryOp::Mul, &g_res, &a_res)?;
                    for d in (0..max_dim).rev() {
                        let (s, buf) = acc.with_view(|v| {
                            fire_backend::run_reduce(ReduceOp::Sum, v, 2 * d, false)
                        })?;
                        acc = Tensor::from_storage_buffer(buf, s, dt);
                    }
                    let gb = acc.reshape(shape_b.dims())?;
                    self.accumulate_grad(grad_env, *b, gb)?;
                }
                Ok(true)
            }

            IrOp::Unfold {
                input,
                dim,
                size,
                step,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    if *size == 1 {
                        grad_out.reshape(&[])?
                    } else {
                        Tensor::zeros(&[], grad_out.dtype(), grad_out.device())?
                    }
                } else if *size == 0 || grad_out.numel() == 0 || in_shape.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let buf = grad_out.with_view(|vg| {
                        fire_backend::run_unfold1d_view_backward(vg, in_shape, *dim, *size, *step)
                    })?;
                    Tensor::from_storage_buffer(buf, in_shape.clone(), grad_out.dtype())
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Cumsum { input, dim } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    grad_out.clone()
                } else {
                    let buf =
                        grad_out.with_view(|vg| fire_backend::run_cumsum_backward(vg, *dim))?;
                    Tensor::from_storage_buffer(buf, in_shape.clone(), grad_out.dtype())
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Topk { input, k, dim, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if in_shape.rank() == 0 {
                    if *k == 0 {
                        Tensor::zeros(&[], grad_out.dtype(), grad_out.device())?
                    } else {
                        grad_out.reshape(&[])?
                    }
                } else if *k == 0 || grad_out.numel() == 0 || in_shape.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let indices = aux_saved.ok_or_else(|| {
                        FireError::BackendError(
                            "Missing saved indices tensor for Topk backward".into(),
                        )
                    })?;
                    let d = dim_usize_to_isize(*dim, "Topk")?;
                    let zeros =
                        Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?;
                    zeros.scatter_add(d, indices, grad_out)?
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::ScatterAdd {
                input,
                dim,
                index,
                src,
            } => {
                let need_in = self.val_needs_grad[*input];
                let need_src = self.val_needs_grad[*src];
                if !need_in && !need_src {
                    return Ok(true);
                }
                if need_in {
                    self.accumulate_grad(grad_env, *input, grad_out.clone())?;
                }
                if need_src {
                    let tidx = get_env(fwd_env, *index)?;
                    let src_shape = &runtime_shapes[*src];
                    let g_src = if tidx.numel() == 0 {
                        Tensor::zeros(src_shape.dims(), grad_out.dtype(), grad_out.device())?
                    } else {
                        let d = dim_usize_to_isize(*dim, "ScatterAdd")?;
                        let gath = grad_out.gather(d, tidx)?;
                        if gath.shape() == src_shape {
                            gath
                        } else {
                            pad_prefix_zeros(&gath, src_shape)?
                        }
                    };
                    self.accumulate_grad(grad_env, *src, g_src)?;
                }
                Ok(true)
            }

            IrOp::Triu { input, diagonal } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let gx = grad_out.triu(*diagonal)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Tril { input, diagonal } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let gx = grad_out.tril(*diagonal)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::MaskedFill { input, mask, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let tmask = get_env(fwd_env, *mask)?;
                let zero = scalar_const_like(0.0, grad_out)?;
                let zeroed = Tensor::where_cond(tmask, &zero, grad_out)?;
                let gx = reduce_grad_to_shape(&zeroed, &runtime_shapes[*input])?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Roll {
                input,
                shifts,
                dims,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let gx = if dims.is_empty() {
                    let n = grad_out.numel() as i128;
                    let neg_shifts: Vec<isize> = shifts
                        .iter()
                        .map(|&s| {
                            if n == 0 {
                                0
                            } else {
                                (-(s as i128)).rem_euclid(n) as isize
                            }
                        })
                        .collect();
                    grad_out.roll(&neg_shifts, None)?
                } else {
                    let mut neg_shifts = Vec::with_capacity(shifts.len());
                    let mut dims_i = Vec::with_capacity(dims.len());
                    for (&s, &d) in shifts.iter().zip(dims.iter()) {
                        let dim_size = if grad_out.rank() == 0 {
                            1
                        } else {
                            grad_out.dims()[d]
                        };
                        let neg = if dim_size == 0 {
                            0
                        } else {
                            (-(s as i128)).rem_euclid(dim_size as i128) as isize
                        };
                        neg_shifts.push(neg);
                        dims_i.push(dim_usize_to_isize(d, "Roll")?);
                    }
                    grad_out.roll(&neg_shifts, Some(&dims_i))?
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Flip { input, dims } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let dims_i: Vec<isize> = dims
                    .iter()
                    .map(|&d| dim_usize_to_isize(d, "Flip"))
                    .collect::<FireResult<_>>()?;
                let gx = grad_out.flip(&dims_i)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::RepeatInterleave {
                input,
                repeats,
                dim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let gx = if *repeats == 0 || in_shape.numel() == 0 {
                    Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                } else {
                    let mut reshaped = in_shape.dims().to_vec();
                    reshaped.insert(*dim + 1, *repeats);
                    let r = grad_out.reshape(&reshaped)?;
                    let (s, buf) = r.with_view(|vr| {
                        fire_backend::run_reduce(ReduceOp::Sum, vr, *dim + 1, false)
                    })?;
                    Tensor::from_storage_buffer(buf, s, grad_out.dtype())
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Addcdiv {
                input,
                tensor1,
                tensor2,
                value,
            } => {
                let need_in = self.val_needs_grad[*input];
                let need_t1 = self.val_needs_grad[*tensor1];
                let need_t2 = self.val_needs_grad[*tensor2];
                if !need_in && !need_t1 && !need_t2 {
                    return Ok(true);
                }
                let promoted_dt = node.dtype;
                let g = cast_if_needed(grad_out, promoted_dt)?;
                if need_in {
                    let gi = reduce_grad_to_shape(&g, &runtime_shapes[*input])?;
                    let grad_input = cast_if_needed(&gi, self.fwd_graph.nodes[*input].dtype)?;
                    self.accumulate_grad(grad_env, *input, grad_input)?;
                }
                if need_t1 || need_t2 {
                    let val_t = scalar_const_like(*value, &g)?;
                    let g_scaled = run_binary_op(BinaryOp::Mul, &g, &val_t)?;
                    let t2 = cast_if_needed(get_env(fwd_env, *tensor2)?, promoted_dt)?;
                    if need_t1 {
                        let raw = run_binary_op(BinaryOp::Div, &g_scaled, &t2)?;
                        let gt1 = reduce_grad_to_shape(&raw, &runtime_shapes[*tensor1])?;
                        let grad_t1 = cast_if_needed(&gt1, self.fwd_graph.nodes[*tensor1].dtype)?;
                        self.accumulate_grad(grad_env, *tensor1, grad_t1)?;
                    }
                    if need_t2 {
                        let t1 = cast_if_needed(get_env(fwd_env, *tensor1)?, promoted_dt)?;
                        let g_t1 = run_binary_op(BinaryOp::Mul, &g_scaled, &t1)?;
                        let num = run_unary_op(UnaryOp::Neg, &g_t1)?;
                        let t2_sq = run_unary_op(UnaryOp::Square, &t2)?;
                        let raw = run_binary_op(BinaryOp::Div, &num, &t2_sq)?;
                        let gt2 = reduce_grad_to_shape(&raw, &runtime_shapes[*tensor2])?;
                        let grad_t2 = cast_if_needed(&gt2, self.fwd_graph.nodes[*tensor2].dtype)?;
                        self.accumulate_grad(grad_env, *tensor2, grad_t2)?;
                    }
                }
                Ok(true)
            }

            _ => Ok(false),
        }
    }
}

/// Embeds `src` into the prefix corner `[0..src.dims[k]]` of a zero tensor of `target` shape
/// using native `Tensor::pad` (zero iGPU CPU fallback).
fn pad_prefix_zeros(src: &Tensor, target: &Shape) -> FireResult<Tensor> {
    if src.shape() == target {
        return Ok(src.clone());
    }
    if src.numel() == 0 {
        return Tensor::zeros(target.dims(), src.dtype(), src.device());
    }
    let rank = target.rank();
    let mut pad_pairs = Vec::with_capacity(2 * rank);
    for d in (0..rank).rev() {
        let s_d = src.dims()[d];
        let t_d = target.dims()[d];
        if t_d < s_d {
            return Err(FireError::ShapeMismatch(format!(
                "pad_prefix_zeros: source shape {} exceeds target {target} at dim {d}",
                src.shape()
            )));
        }
        pad_pairs.push(0isize);
        pad_pairs.push((t_d - s_d) as isize);
    }
    src.pad(&pad_pairs, 0.0)
}
