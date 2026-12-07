//! Wave 14 Group 37B: Joint AOT Forward-Backward lowering for all 24 new [`IrOp`] variants.
//!
//! Together with the 51 non-`Input` ops in `aot_autograd.rs`, this completes exact analytical
//! AOT training-graph lowering for all 75 non-`Input` [`IrOp`] variants across CPU, OpenCL iGPU,
//! CUDA, ROCm, and Meta backends.

use fire_backend::cpu::longtail_ops::{grouped_mm_dbias_shape, GroupedMmMode};
use fire_backend::cpu::spatial_ext::{
    ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire_backend::{BinaryOp, CrossEntropyOpts, ReduceOp, ReductionMode, SdpaOpts, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::{
    cast_if_needed, dim_usize_to_isize, get_env, infer_sdpa_shape, norm_acc_dtype,
    reduce_grad_to_shape, reduce_sum_axes, run_binary_op, run_matmul_any, run_unary_op,
    scalar_const_like, with_tensor_views, CompiledTrainingGraph,
};
use crate::ir::{IrNode, IrOp, ValueId};
use crate::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};

#[inline]
fn push_unique(vec: &mut Vec<ValueId>, id: ValueId) {
    if !vec.contains(&id) {
        vec.push(id);
    }
}

/// Forward differentiability override for Wave 14 ops that accept non-differentiable
/// index/offset/target/mask operands (`GroupedMm`, `ScaledGroupedMm`, `LinearCrossEntropy`,
/// `ScatterAdd`, `MaskedFill`). Returns `None` for all other ops.
pub(super) fn wave14_val_needs_grad(node: &IrNode, val_needs_grad: &[bool]) -> Option<bool> {
    let float_out = node.dtype.is_floating_point();
    match &node.op {
        IrOp::GroupedMm { a, b, bias, .. } => Some(
            (val_needs_grad[*a] || val_needs_grad[*b] || bias.is_some_and(|bi| val_needs_grad[bi]))
                && float_out,
        ),
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            bias,
            ..
        } => Some(
            (val_needs_grad[*a]
                || val_needs_grad[*b]
                || val_needs_grad[*scale_a]
                || val_needs_grad[*scale_b]
                || bias.is_some_and(|bi| val_needs_grad[bi]))
                && float_out,
        ),
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            ..
        } => Some(
            (val_needs_grad[*hidden]
                || val_needs_grad[*weight]
                || bias.is_some_and(|bi| val_needs_grad[bi]))
                && float_out,
        ),
        IrOp::ScatterAdd { input, src, .. } => {
            Some((val_needs_grad[*input] || val_needs_grad[*src]) && float_out)
        }
        IrOp::MaskedFill { input, .. } => Some(val_needs_grad[*input] && float_out),
        _ => None,
    }
}

/// Returns `(forward_ids_to_save, needs_auxiliary_saved_tensor)` for any Wave 14 [`IrOp`],
/// or `None` if `op` is not a Wave 14 op.
pub(super) fn required_saved_for_wave14_op(
    node_id: ValueId,
    op: &IrOp,
    val_needs_grad: &[bool],
) -> Option<(Vec<ValueId>, bool)> {
    let spec = match op {
        IrOp::GroupedMm { a, b, offs, .. } => {
            let mut saved = vec![*a];
            push_unique(&mut saved, *b);
            if let Some(o) = *offs {
                push_unique(&mut saved, o);
            }
            (saved, false)
        }
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            offs,
            bias,
        } => {
            let mut saved = vec![*a];
            push_unique(&mut saved, *b);
            push_unique(&mut saved, *scale_a);
            push_unique(&mut saved, *scale_b);
            if let Some(o) = *offs {
                push_unique(&mut saved, o);
            }
            if let Some(bi) = *bias {
                push_unique(&mut saved, bi);
            }
            (saved, false)
        }
        IrOp::RoPE { x, cos, sin } => {
            let mut saved = Vec::new();
            if val_needs_grad[*x] {
                push_unique(&mut saved, *cos);
                push_unique(&mut saved, *sin);
            }
            if val_needs_grad[*cos] || val_needs_grad[*sin] {
                push_unique(&mut saved, *x);
            }
            (saved, false)
        }
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            targets,
            ..
        } => {
            let mut saved = vec![*hidden];
            push_unique(&mut saved, *weight);
            if let Some(bi) = *bias {
                push_unique(&mut saved, bi);
            }
            push_unique(&mut saved, *targets);
            (saved, false)
        }
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            ..
        } => {
            let uses_sdpa_aux = matches!(
                *score_mod_code,
                FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW
            );
            let mut saved = vec![*q];
            push_unique(&mut saved, *k);
            push_unique(&mut saved, *v);
            if uses_sdpa_aux {
                push_unique(&mut saved, node_id);
            }
            (saved, uses_sdpa_aux)
        }
        IrOp::ConvTranspose1d { input, weight, .. }
        | IrOp::ConvTranspose2d { input, weight, .. }
        | IrOp::ConvTranspose3d { input, weight, .. } => {
            let mut saved = vec![*input];
            push_unique(&mut saved, *weight);
            (saved, false)
        }
        IrOp::InstanceNorm { input, weight, .. } => {
            let need_x = val_needs_grad[*input];
            let need_w = weight.is_some_and(|w| val_needs_grad[w]);
            let mut saved = Vec::new();
            if need_x || need_w {
                saved.push(*input);
                if need_x {
                    if let Some(w) = *weight {
                        push_unique(&mut saved, w);
                    }
                }
            }
            (saved, false)
        }
        IrOp::AdaptiveMaxPool2d { .. } | IrOp::Topk { .. } => (Vec::new(), true),
        IrOp::AffineGrid { .. }
        | IrOp::Unfold { .. }
        | IrOp::Cumsum { .. }
        | IrOp::Triu { .. }
        | IrOp::Tril { .. }
        | IrOp::Roll { .. }
        | IrOp::Flip { .. }
        | IrOp::RepeatInterleave { .. } => (Vec::new(), false),
        IrOp::Cdist { x1, x2, .. } => {
            let mut saved = vec![*x1];
            push_unique(&mut saved, *x2);
            push_unique(&mut saved, node_id);
            (saved, false)
        }
        IrOp::Kron { a, b } => {
            let mut saved = Vec::new();
            if val_needs_grad[*a] {
                push_unique(&mut saved, *b);
            }
            if val_needs_grad[*b] {
                push_unique(&mut saved, *a);
            }
            (saved, false)
        }
        IrOp::ScatterAdd { index, src, .. } => {
            if val_needs_grad[*src] {
                (vec![*index], false)
            } else {
                (Vec::new(), false)
            }
        }
        IrOp::MaskedFill { mask, .. } => (vec![*mask], false),
        IrOp::Addcdiv {
            tensor1, tensor2, ..
        } => {
            let mut saved = Vec::new();
            if val_needs_grad[*tensor2] {
                push_unique(&mut saved, *tensor1);
                push_unique(&mut saved, *tensor2);
            } else if val_needs_grad[*tensor1] {
                push_unique(&mut saved, *tensor2);
            }
            (saved, false)
        }
        _ => return None,
    };
    Some(spec)
}

/// Computes `(shape, dtype)` for auxiliary forward buffers saved by Wave 14 ops
/// (`FlexAttention` LSE, `AdaptiveMaxPool2d` argmax indices, `Topk` indices).
pub(super) fn wave14_aux_buffer_spec(node: &IrNode) -> Option<(Shape, DType)> {
    match &node.op {
        IrOp::FlexAttention { .. } if node.shape.rank() == 4 => Some((
            Shape::new(&[
                node.shape.dims()[0],
                node.shape.dims()[1],
                node.shape.dims()[2],
            ]),
            norm_acc_dtype(node.dtype),
        )),
        IrOp::AdaptiveMaxPool2d { .. } | IrOp::Topk { .. } => {
            Some((node.shape.clone(), DType::I32))
        }
        _ => None,
    }
}

/// Executes forward pass with auxiliary buffer materialization for Wave 14 ops that require
/// auxiliary backward state (`FlexAttention` modes `0..=2`, `AdaptiveMaxPool2d`, `Topk`).
/// Returns `Ok(None)` when `op` does not produce an auxiliary buffer here.
pub(super) fn exec_wave14_fwd_with_aux(
    op: &IrOp,
    fwd_env: &[Option<Tensor>],
) -> FireResult<Option<(Tensor, Tensor)>> {
    match op {
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            window,
            enable_gqa,
            ..
        } if matches!(
            *score_mod_code,
            FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW
        ) =>
        {
            let tq = get_env(fwd_env, *q)?;
            let tk = get_env(fwd_env, *k)?;
            let tv = get_env(fwd_env, *v)?;
            let out_shape = infer_sdpa_shape(tq.shape(), tk.shape(), tv.shape(), *enable_gqa)?;
            let lse_shape = Shape::new(&[tq.dims()[0], tq.dims()[1], tq.dims()[2]]);
            let opts = SdpaOpts {
                is_causal: *score_mod_code != FLEX_SCORE_MOD_NOOP,
                enable_gqa: *enable_gqa,
                window_size: (*score_mod_code == FLEX_SCORE_MOD_SLIDING_WINDOW).then_some(*window),
                scale: None,
            };
            let (out_buf, lse_buf) = with_tensor_views(&[tq, tk, tv], |vs| {
                fire_backend::run_sdpa_ext(vs[0], vs[1], vs[2], opts)
            })?;
            let out = Tensor::from_storage_buffer(out_buf, out_shape, tq.dtype());
            let lse = Tensor::from_storage_buffer(lse_buf, lse_shape, norm_acc_dtype(tq.dtype()));
            Ok(Some((out, lse)))
        }
        IrOp::AdaptiveMaxPool2d { input, output_size } => {
            let tx = get_env(fwd_env, *input)?;
            let (vals, indices) = tx.adaptive_max_pool2d(*output_size)?;
            Ok(Some((vals, indices)))
        }
        IrOp::Topk {
            input,
            k,
            dim,
            largest,
        } => {
            let tx = get_env(fwd_env, *input)?;
            let d = dim_usize_to_isize(*dim, "Topk")?;
            let (vals, indices) = tx.topk(*k, d, *largest, true)?;
            Ok(Some((vals, indices)))
        }
        _ => Ok(None),
    }
}

impl CompiledTrainingGraph {
    /// Executes the exact reverse-mode VJP for any of the 24 Wave 14 [`IrOp`] variants.
    /// Returns `Ok(true)` if `node.op` was handled, or `Ok(false)` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn execute_wave14_backward_step(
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
            IrOp::GroupedMm { a, b, offs, bias } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                let need_bias = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_a && !need_b && !need_bias {
                    return Ok(true);
                }
                let ta = get_env(fwd_env, *a)?;
                let tb = get_env(fwd_env, *b)?;
                let to = offs.map(|id| get_env(fwd_env, id)).transpose()?;
                let mut tensors: Vec<&Tensor> = vec![grad_out, ta, tb];
                let offs_idx = to.map(|o| {
                    let idx = tensors.len();
                    tensors.push(o);
                    idx
                });
                let (da_buf, db_buf, dbias_buf) = with_tensor_views(&tensors, |vs| {
                    let voffs = offs_idx.map(|i| vs[i]);
                    fire_backend::run_grouped_mm_backward(
                        vs[0], vs[1], vs[2], voffs, need_a, need_b, need_bias,
                    )
                })?;
                if need_a {
                    let buf = da_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grouped_mm_backward omitted required dA buffer".into(),
                        )
                    })?;
                    let da = Tensor::from_storage_buffer(buf, ta.shape().clone(), ta.dtype());
                    self.accumulate_grad(grad_env, *a, da)?;
                }
                if need_b {
                    let buf = db_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grouped_mm_backward omitted required dB buffer".into(),
                        )
                    })?;
                    let db = Tensor::from_storage_buffer(buf, tb.shape().clone(), tb.dtype());
                    self.accumulate_grad(grad_env, *b, db)?;
                }
                if let (Some(b_id), true) = (*bias, need_bias) {
                    let buf = dbias_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grouped_mm_backward omitted required dbias buffer".into(),
                        )
                    })?;
                    let mode =
                        infer_grouped_mm_mode(ta.shape(), tb.shape(), to.map(Tensor::shape))?;
                    let canon_shape = grouped_mm_dbias_shape(mode)?;
                    let canon = Tensor::from_storage_buffer(buf, canon_shape, grad_out.dtype());
                    let dbias =
                        reduce_canonical_grouped_mm_dbias(canon, &runtime_shapes[b_id], mode, to)?;
                    self.accumulate_grad(grad_env, b_id, dbias)?;
                }
                Ok(true)
            }

            IrOp::ScaledGroupedMm {
                a,
                b,
                scale_a,
                scale_b,
                offs,
                bias,
            } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                let need_sa = self.val_needs_grad[*scale_a];
                let need_sb = self.val_needs_grad[*scale_b];
                let need_bias = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_a && !need_b && !need_sa && !need_sb && !need_bias {
                    return Ok(true);
                }
                let ta = get_env(fwd_env, *a)?;
                let tb = get_env(fwd_env, *b)?;
                let tsa = get_env(fwd_env, *scale_a)?;
                let tsb = get_env(fwd_env, *scale_b)?;
                let to = offs.map(|id| get_env(fwd_env, id)).transpose()?;
                let tbi = bias.map(|id| get_env(fwd_env, id)).transpose()?;

                // Execute native `ScaledGroupedMmBackward` under isolated fresh leaves (distinct
                // tensor IDs even if operands share a `ValueId`) so all 4 layouts x 4 scale kinds
                // x FP8/mixed dtypes x bias shapes match eager autograd identically on CPU & iGPU.
                let grads = fire_tensor::enable_grad(|| -> FireResult<Vec<Option<Tensor>>> {
                    let la = ta.with_requires_grad(need_a);
                    let lb = tb.with_requires_grad(need_b);
                    let lsa = tsa.with_requires_grad(need_sa);
                    let lsb = tsb.with_requires_grad(need_sb);
                    let lbi = tbi.map(|bi| bi.with_requires_grad(need_bias));
                    let to_d = to.map(Tensor::detach);

                    let y = fire_tensor::scaled_grouped_mm(
                        &la,
                        &lb,
                        &lsa,
                        &lsb,
                        to_d.as_ref(),
                        lbi.as_ref(),
                        None,
                    )?;
                    let mut leaves: Vec<&Tensor> = Vec::with_capacity(5);
                    if need_a {
                        leaves.push(&la);
                    }
                    if need_b {
                        leaves.push(&lb);
                    }
                    if need_sa {
                        leaves.push(&lsa);
                    }
                    if need_sb {
                        leaves.push(&lsb);
                    }
                    if let (Some(ref bi), true) = (&lbi, need_bias) {
                        leaves.push(bi);
                    }
                    let go_c = cast_if_needed(&grad_out.detach(), y.dtype())?;
                    fire_tensor::grad(&[&y], &leaves, Some(&[go_c]), false, true)
                })?;

                let mut slot = 0usize;
                if need_a {
                    if let Some(g) = grads[slot].clone() {
                        self.accumulate_grad(grad_env, *a, g)?;
                    }
                    slot += 1;
                }
                if need_b {
                    if let Some(g) = grads[slot].clone() {
                        self.accumulate_grad(grad_env, *b, g)?;
                    }
                    slot += 1;
                }
                if need_sa {
                    if let Some(g) = grads[slot].clone() {
                        self.accumulate_grad(grad_env, *scale_a, g)?;
                    }
                    slot += 1;
                }
                if need_sb {
                    if let Some(g) = grads[slot].clone() {
                        self.accumulate_grad(grad_env, *scale_b, g)?;
                    }
                    slot += 1;
                }
                if let (Some(b_id), true) = (*bias, need_bias) {
                    if let Some(g) = grads[slot].clone() {
                        self.accumulate_grad(grad_env, b_id, g)?;
                    }
                }
                Ok(true)
            }

            IrOp::RoPE { x, cos, sin } => {
                let need_x = self.val_needs_grad[*x];
                let need_cos = self.val_needs_grad[*cos];
                let need_sin = self.val_needs_grad[*sin];
                if !need_x && !need_cos && !need_sin {
                    return Ok(true);
                }
                let x_shape = &runtime_shapes[*x];
                let cos_shape = &runtime_shapes[*cos];
                let sin_shape = &runtime_shapes[*sin];
                let x_dt = self.fwd_graph.nodes[*x].dtype;
                let dev = grad_out.device();
                if x_shape.numel() == 0 || dev == Device::Meta {
                    if need_x {
                        self.accumulate_grad(
                            grad_env,
                            *x,
                            Tensor::zeros(x_shape.dims(), x_dt, dev)?,
                        )?;
                    }
                    if need_cos {
                        self.accumulate_grad(
                            grad_env,
                            *cos,
                            Tensor::zeros(cos_shape.dims(), self.fwd_graph.nodes[*cos].dtype, dev)?,
                        )?;
                    }
                    if need_sin {
                        self.accumulate_grad(
                            grad_env,
                            *sin,
                            Tensor::zeros(sin_shape.dims(), self.fwd_graph.nodes[*sin].dtype, dev)?,
                        )?;
                    }
                    return Ok(true);
                }

                let rank = x_shape.rank();
                let last_axis = (rank - 1) as isize;
                let d = x_shape.dims()[rank - 1];
                let half = d / 2;
                let g = cast_if_needed(grad_out, x_dt)?;
                let half_table = cos_shape.dims().last().copied().unwrap_or(0) == half;

                if half_table {
                    let g1 = g.narrow(last_axis, 0, half)?;
                    let g2 = g.narrow(last_axis, half, half)?;
                    if need_x {
                        let cos_c = cast_if_needed(get_env(fwd_env, *cos)?, x_dt)?;
                        let sin_c = cast_if_needed(get_env(fwd_env, *sin)?, x_dt)?;
                        let dx1 = run_binary_op(
                            BinaryOp::Add,
                            &run_binary_op(BinaryOp::Mul, &g1, &cos_c)?,
                            &run_binary_op(BinaryOp::Mul, &g2, &sin_c)?,
                        )?;
                        let dx2 = run_binary_op(
                            BinaryOp::Sub,
                            &run_binary_op(BinaryOp::Mul, &g2, &cos_c)?,
                            &run_binary_op(BinaryOp::Mul, &g1, &sin_c)?,
                        )?;
                        let dx = Tensor::cat(&[&dx1, &dx2], last_axis)?;
                        self.accumulate_grad(grad_env, *x, dx)?;
                    }
                    if need_cos || need_sin {
                        let tx = get_env(fwd_env, *x)?;
                        let x1 = tx.narrow(last_axis, 0, half)?;
                        let x2 = tx.narrow(last_axis, half, half)?;
                        if need_cos {
                            let raw = run_binary_op(
                                BinaryOp::Add,
                                &run_binary_op(BinaryOp::Mul, &g1, &x1)?,
                                &run_binary_op(BinaryOp::Mul, &g2, &x2)?,
                            )?;
                            let dcos = reduce_grad_to_shape(&raw, cos_shape)?;
                            self.accumulate_grad(grad_env, *cos, dcos)?;
                        }
                        if need_sin {
                            let raw = run_binary_op(
                                BinaryOp::Sub,
                                &run_binary_op(BinaryOp::Mul, &g2, &x1)?,
                                &run_binary_op(BinaryOp::Mul, &g1, &x2)?,
                            )?;
                            let dsin = reduce_grad_to_shape(&raw, sin_shape)?;
                            self.accumulate_grad(grad_env, *sin, dsin)?;
                        }
                    }
                } else {
                    if need_x {
                        let cos_c = cast_if_needed(get_env(fwd_env, *cos)?, x_dt)?;
                        let sin_c = cast_if_needed(get_env(fwd_env, *sin)?, x_dt)?;
                        let gs = run_binary_op(BinaryOp::Mul, &g, &sin_c)?;
                        let gs1 = gs.narrow(last_axis, 0, half)?;
                        let gs2 = gs.narrow(last_axis, half, half)?;
                        let neg_gs1 = run_unary_op(UnaryOp::Neg, &gs1)?;
                        let rot_back = Tensor::cat(&[&gs2, &neg_gs1], last_axis)?;
                        let dx = run_binary_op(
                            BinaryOp::Add,
                            &run_binary_op(BinaryOp::Mul, &g, &cos_c)?,
                            &rot_back,
                        )?;
                        self.accumulate_grad(grad_env, *x, dx)?;
                    }
                    if need_cos || need_sin {
                        let tx = get_env(fwd_env, *x)?;
                        if need_cos {
                            let raw = run_binary_op(BinaryOp::Mul, &g, tx)?;
                            let dcos = reduce_grad_to_shape(&raw, cos_shape)?;
                            self.accumulate_grad(grad_env, *cos, dcos)?;
                        }
                        if need_sin {
                            let x1 = tx.narrow(last_axis, 0, half)?;
                            let x2 = tx.narrow(last_axis, half, half)?;
                            let neg_x2 = run_unary_op(UnaryOp::Neg, &x2)?;
                            let rotated = Tensor::cat(&[&neg_x2, &x1], last_axis)?;
                            let raw = run_binary_op(BinaryOp::Mul, &g, &rotated)?;
                            let dsin = reduce_grad_to_shape(&raw, sin_shape)?;
                            self.accumulate_grad(grad_env, *sin, dsin)?;
                        }
                    }
                }
                Ok(true)
            }

            IrOp::LinearCrossEntropy {
                hidden,
                weight,
                bias,
                targets,
                ignore_index,
                label_smoothing,
            } => {
                let need_x = self.val_needs_grad[*hidden];
                let need_w = self.val_needs_grad[*weight];
                let need_b = bias.is_some_and(|bi| self.val_needs_grad[bi]);
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *hidden)?;
                let tw = get_env(fwd_env, *weight)?;
                let tb = bias.map(|id| get_env(fwd_env, id)).transpose()?;
                let tt = get_env(fwd_env, *targets)?;
                let (n, d) = (tx.dims()[0], tx.dims()[1]);
                let v = tw.dims()[0];
                let dt = tx.dtype();
                let dev = tx.device();

                let opts = CrossEntropyOpts {
                    ignore_index: ignore_index.unwrap_or(i64::MIN),
                    reduction: ReductionMode::Mean,
                    label_smoothing: *label_smoothing as f32,
                };
                let total_valid = tt
                    .with_view(|vt| fire_backend::run_count_valid_targets(vt, opts.ignore_index))?;

                if dev == Device::Meta || n == 0 || total_valid == 0 {
                    if need_x {
                        self.accumulate_grad(grad_env, *hidden, Tensor::zeros(&[n, d], dt, dev)?)?;
                    }
                    if need_w {
                        self.accumulate_grad(grad_env, *weight, Tensor::zeros(&[v, d], dt, dev)?)?;
                    }
                    if let (Some(b_id), true) = (*bias, need_b) {
                        self.accumulate_grad(grad_env, b_id, Tensor::zeros(&[v], dt, dev)?)?;
                    }
                    return Ok(true);
                }

                let chunk_size = n.clamp(1, 256);
                let chunk_opts = CrossEntropyOpts {
                    reduction: ReductionMode::Sum,
                    ..opts
                };
                let scale = 1.0 / (total_valid as f64);
                let w_t = tw.t()?;
                let prealloc_gx = if need_x && d > 0 && chunk_size < n {
                    Some(Tensor::zeros(&[n, d], dt, dev)?)
                } else {
                    None
                };
                let mut grad_x: Option<Tensor> = None;
                let mut grad_w: Option<Tensor> = None;
                let mut grad_b: Option<Tensor> = None;

                for start in (0..n).step_by(chunk_size) {
                    let c = (n - start).min(chunk_size);
                    let x_c = tx.narrow(0, start, c)?;
                    let targets_c = tt.narrow(0, start, c)?;
                    let mut logits_c = run_matmul_any(&x_c, &w_t)?;
                    if let Some(bv) = tb {
                        logits_c = run_binary_op(BinaryOp::Add, &logits_c, bv)?;
                    }
                    let d_logits_buf =
                        with_tensor_views(&[grad_out, &logits_c, &targets_c], |vs| {
                            fire_backend::run_cross_entropy_ext_backward_scaled(
                                vs[0], vs[1], vs[2], chunk_opts, scale,
                            )
                        })?;
                    drop(logits_c);
                    let d_logits_c =
                        Tensor::from_storage_buffer(d_logits_buf, Shape::new(&[c, v]), dt);

                    if need_x && d > 0 {
                        let dx_c = run_matmul_any(&d_logits_c, tw)?;
                        if let Some(ref dst) = prealloc_gx {
                            dst.narrow(0, start, c)?.copy_(&dx_c)?;
                        } else {
                            grad_x = Some(dx_c);
                        }
                    }
                    if need_w && d > 0 {
                        let dw_c = run_matmul_any(&d_logits_c.t()?, &x_c)?;
                        grad_w = Some(match grad_w {
                            None => dw_c,
                            Some(acc) => run_binary_op(BinaryOp::Add, &acc, &dw_c)?,
                        });
                    }
                    if need_b {
                        let (db_shape, db_buf) = d_logits_c.with_view(|vd| {
                            fire_backend::run_reduce(ReduceOp::Sum, vd, 0, false)
                        })?;
                        let db_c = Tensor::from_storage_buffer(db_buf, db_shape, dt);
                        grad_b = Some(match grad_b {
                            None => db_c,
                            Some(acc) => run_binary_op(BinaryOp::Add, &acc, &db_c)?,
                        });
                    }
                }

                if need_x {
                    let gx = if d == 0 {
                        Tensor::zeros(&[n, 0], dt, dev)?
                    } else if let Some(dst) = prealloc_gx {
                        dst
                    } else {
                        match grad_x {
                            Some(g) => g,
                            None => Tensor::zeros(&[n, d], dt, dev)?,
                        }
                    };
                    self.accumulate_grad(grad_env, *hidden, gx)?;
                }
                if need_w {
                    let gw = if d == 0 {
                        Tensor::zeros(&[v, 0], dt, dev)?
                    } else {
                        match grad_w {
                            Some(g) => g,
                            None => Tensor::zeros(&[v, d], dt, dev)?,
                        }
                    };
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if let (Some(b_id), true) = (*bias, need_b) {
                    let gb = match grad_b {
                        Some(g) => g,
                        None => Tensor::zeros(&[v], dt, dev)?,
                    };
                    self.accumulate_grad(grad_env, b_id, gb)?;
                }
                Ok(true)
            }

            IrOp::FlexAttention {
                q,
                k,
                v,
                score_mod_code,
                param,
                window,
                enable_gqa,
            } => {
                let need_q = self.val_needs_grad[*q];
                let need_k = self.val_needs_grad[*k];
                let need_v = self.val_needs_grad[*v];
                if !need_q && !need_k && !need_v {
                    return Ok(true);
                }
                let tq = get_env(fwd_env, *q)?;
                let tk = get_env(fwd_env, *k)?;
                let tv = get_env(fwd_env, *v)?;

                match *score_mod_code {
                    FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW => {
                        let tout = get_env(fwd_env, fwd_id)?;
                        let tlse = aux_saved.ok_or_else(|| {
                            FireError::BackendError(
                                "Missing saved LSE tensor for FlexAttention backward".into(),
                            )
                        })?;
                        let opts = SdpaOpts {
                            is_causal: *score_mod_code != FLEX_SCORE_MOD_NOOP,
                            enable_gqa: *enable_gqa,
                            window_size: (*score_mod_code == FLEX_SCORE_MOD_SLIDING_WINDOW)
                                .then_some(*window),
                            scale: None,
                        };
                        let (dq_buf, dk_buf, dv_buf) =
                            with_tensor_views(&[grad_out, tq, tk, tv, tout, tlse], |vs| {
                                fire_backend::run_sdpa_ext_backward(
                                    vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], opts,
                                )
                            })?;
                        if need_q {
                            let dq =
                                Tensor::from_storage_buffer(dq_buf, tq.shape().clone(), tq.dtype());
                            self.accumulate_grad(grad_env, *q, dq)?;
                        }
                        if need_k {
                            let dk =
                                Tensor::from_storage_buffer(dk_buf, tk.shape().clone(), tk.dtype());
                            self.accumulate_grad(grad_env, *k, dk)?;
                        }
                        if need_v {
                            let dv =
                                Tensor::from_storage_buffer(dv_buf, tv.shape().clone(), tv.dtype());
                            self.accumulate_grad(grad_env, *v, dv)?;
                        }
                        Ok(true)
                    }
                    FLEX_SCORE_MOD_ALIBI
                    | FLEX_SCORE_MOD_SOFTCAP
                    | FLEX_SCORE_MOD_SOFTCAP_CAUSAL => {
                        let (b, hq, tq_len, d) =
                            (tq.dims()[0], tq.dims()[1], tq.dims()[2], tq.dims()[3]);
                        let (hkv, tk_len, dv_dim) = (tk.dims()[1], tk.dims()[2], tv.dims()[3]);
                        let dev = tq.device();
                        if grad_out.numel() == 0 || tk_len == 0 || dev == Device::Meta {
                            if need_q {
                                self.accumulate_grad(
                                    grad_env,
                                    *q,
                                    Tensor::zeros(tq.dims(), tq.dtype(), dev)?,
                                )?;
                            }
                            if need_k {
                                self.accumulate_grad(
                                    grad_env,
                                    *k,
                                    Tensor::zeros(tk.dims(), tk.dtype(), dev)?,
                                )?;
                            }
                            if need_v {
                                self.accumulate_grad(
                                    grad_env,
                                    *v,
                                    Tensor::zeros(tv.dims(), tv.dtype(), dev)?,
                                )?;
                            }
                            return Ok(true);
                        }

                        let acc_dtype = norm_acc_dtype(tq.dtype());
                        let q_acc = cast_if_needed(tq, acc_dtype)?;
                        let k_acc = cast_if_needed(tk, acc_dtype)?;
                        let v_acc = cast_if_needed(tv, acc_dtype)?;
                        let g_acc = cast_if_needed(grad_out, acc_dtype)?;

                        let grouped = *enable_gqa && hq != hkv;
                        let (q_work, k_work, kt_work, v_work, mut g_work) = if grouped {
                            let group = hq / hkv;
                            let kw = k_acc.unsqueeze(2)?;
                            (
                                q_acc.contiguous()?.reshape(&[b, hkv, group, tq_len, d])?,
                                kw.clone(),
                                kw.transpose(3, 4)?,
                                v_acc.unsqueeze(2)?,
                                g_acc
                                    .contiguous()?
                                    .reshape(&[b, hkv, group, tq_len, dv_dim])?,
                            )
                        } else {
                            (q_acc, k_acc.clone(), k_acc.transpose(2, 3)?, v_acc, g_acc)
                        };

                        let raw_scores = run_matmul_any(&q_work, &kt_work)?;
                        let scale_t = scalar_const_like(1.0 / (d as f64).sqrt(), &raw_scores)?;
                        let scaled = run_binary_op(BinaryOp::Mul, &raw_scores, &scale_t)?;

                        let mut row_valid_mask: Option<Tensor> = None;
                        let (mut scores, th_opt) = if *score_mod_code == FLEX_SCORE_MOD_ALIBI {
                            let bias_t =
                                build_alibi_bias(hq, hkv, tq_len, tk_len, grouped, acc_dtype, dev)?;
                            (run_binary_op(BinaryOp::Add, &scaled, &bias_t)?, None)
                        } else {
                            let inv_cap_t = scalar_const_like(1.0 / *param, &scaled)?;
                            let cap_t = scalar_const_like(*param, &scaled)?;
                            let div_cap = run_binary_op(BinaryOp::Mul, &scaled, &inv_cap_t)?;
                            let th = run_unary_op(UnaryOp::Tanh, &div_cap)?;
                            let capped = run_binary_op(BinaryOp::Mul, &th, &cap_t)?;
                            (capped, Some(th))
                        };

                        if *score_mod_code == FLEX_SCORE_MOD_SOFTCAP_CAUSAL {
                            let (mask_t, valid_t) = build_causal_additive_mask(
                                tq_len, tk_len, *window, grouped, acc_dtype, dev,
                            )?;
                            scores = run_binary_op(BinaryOp::Add, &scores, &mask_t)?;
                            row_valid_mask = valid_t;
                        }

                        let last_dim = scores.rank() - 1;
                        let probs_buf = scores
                            .with_view(|vs| fire_backend::run_softmax(vs, last_dim, false))?;
                        let probs = Tensor::from_storage_buffer(
                            probs_buf,
                            scores.shape().clone(),
                            acc_dtype,
                        );

                        if let Some(valid) = row_valid_mask {
                            g_work = run_binary_op(BinaryOp::Mul, &g_work, &valid)?;
                        }

                        if need_v {
                            let probs_t = probs.transpose(-2, -1)?;
                            let dv_work = run_matmul_any(&probs_t, &g_work)?;
                            let dv = if grouped {
                                let (s, buf) = dv_work.with_view(|vv| {
                                    fire_backend::run_reduce(ReduceOp::Sum, vv, 2, false)
                                })?;
                                Tensor::from_storage_buffer(buf, s, acc_dtype)
                            } else {
                                dv_work
                            };
                            self.accumulate_grad(grad_env, *v, dv)?;
                        }

                        if need_q || need_k {
                            let vt_work = v_work.transpose(-2, -1)?;
                            let dprobs = run_matmul_any(&g_work, &vt_work)?;
                            let dp_p = run_binary_op(BinaryOp::Mul, &dprobs, &probs)?;
                            let (dot_shape, dot_buf) = dp_p.with_view(|vd| {
                                fire_backend::run_reduce(ReduceOp::Sum, vd, last_dim, true)
                            })?;
                            let dot = Tensor::from_storage_buffer(dot_buf, dot_shape, acc_dtype);
                            let dscores = run_binary_op(
                                BinaryOp::Mul,
                                &probs,
                                &run_binary_op(BinaryOp::Sub, &dprobs, &dot)?,
                            )?;

                            let dscaled = if let Some(th) = th_opt {
                                let one = scalar_const_like(1.0, &th)?;
                                let th2 = run_unary_op(UnaryOp::Square, &th)?;
                                let deriv = run_binary_op(BinaryOp::Sub, &one, &th2)?;
                                run_binary_op(BinaryOp::Mul, &dscores, &deriv)?
                            } else {
                                dscores
                            };
                            let draw_scores = run_binary_op(BinaryOp::Mul, &dscaled, &scale_t)?;

                            if need_q {
                                let mut dq = run_matmul_any(&draw_scores, &k_work)?;
                                if grouped {
                                    dq = dq.reshape(&[b, hq, tq_len, d])?;
                                }
                                self.accumulate_grad(grad_env, *q, dq)?;
                            }
                            if need_k {
                                let draw_t = draw_scores.transpose(-2, -1)?;
                                let dk_work = run_matmul_any(&draw_t, &q_work)?;
                                let dk = if grouped {
                                    let (s, buf) = dk_work.with_view(|vk| {
                                        fire_backend::run_reduce(ReduceOp::Sum, vk, 2, false)
                                    })?;
                                    Tensor::from_storage_buffer(buf, s, acc_dtype)
                                } else {
                                    dk_work
                                };
                                self.accumulate_grad(grad_env, *k, dk)?;
                            }
                        }
                        Ok(true)
                    }
                    other => Err(FireError::InvalidArgument(format!(
                        "Unsupported FlexAttention score_mod_code {other}"
                    ))),
                }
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

fn infer_grouped_mm_mode(a: &Shape, b: &Shape, offs: Option<&Shape>) -> FireResult<GroupedMmMode> {
    match (a.rank(), b.rank()) {
        (3, 3) => Ok(GroupedMmMode::Batched3d3d {
            g: a.dims()[0],
            m: a.dims()[1],
            k: a.dims()[2],
            n: b.dims()[2],
        }),
        (2, 3) => Ok(GroupedMmMode::Ragged2d3d {
            total_m: a.dims()[0],
            g: b.dims()[0],
            k: a.dims()[1],
            n: b.dims()[2],
        }),
        (3, 2) => Ok(GroupedMmMode::Ragged3d2d {
            g: a.dims()[0],
            m: a.dims()[1],
            k: a.dims()[2],
            total_n: b.dims()[1],
        }),
        (2, 2) => {
            let g = offs
                .and_then(|o| o.dims().first().copied())
                .ok_or_else(|| {
                    FireError::InvalidArgument(
                        "grouped_mm_backward: 2D x 2D layout requires 1D offs".into(),
                    )
                })?;
            Ok(GroupedMmMode::Ragged2d2d {
                m: a.dims()[0],
                total_k: a.dims()[1],
                g,
                n: b.dims()[1],
            })
        }
        _ => Err(FireError::ShapeMismatch(format!(
            "grouped_mm_backward: unsupported operand shapes {a} and {b}"
        ))),
    }
}

fn reduce_canonical_grouped_mm_dbias(
    dbias_canon: Tensor,
    bias_shape: &Shape,
    mode: GroupedMmMode,
    offs: Option<&Tensor>,
) -> FireResult<Tensor> {
    match mode {
        GroupedMmMode::Ragged3d2d { g, total_n, .. } if bias_shape.dims() == [g, 1] && g != 1 => {
            if dbias_canon.device() == Device::Meta {
                return Tensor::zeros(&[g, 1], dbias_canon.dtype(), Device::Meta);
            }
            let ov = offs.ok_or_else(|| {
                FireError::InvalidArgument("grouped_mm_backward: missing offs".into())
            })?;
            let ends_i32 = ov.to_i32_vec()?;
            if ends_i32.len() != g {
                return Err(FireError::ShapeMismatch(format!(
                    "grouped_mm_backward: offs len {} != groups {g}",
                    ends_i32.len()
                )));
            }
            let mut prev = 0usize;
            let mut parts = Vec::with_capacity(g);
            for &raw_end in &ends_i32 {
                let end = usize::try_from(raw_end).map_err(|_| {
                    FireError::InvalidArgument(format!(
                        "grouped_mm_backward: negative offs value {raw_end}"
                    ))
                })?;
                if end < prev || end > total_n {
                    return Err(FireError::InvalidArgument(format!(
                        "grouped_mm_backward: invalid offs boundary {end} (prev={prev}, total_n={total_n})"
                    )));
                }
                let seg_sum = if end > prev {
                    let seg = dbias_canon.narrow(0, prev, end - prev)?;
                    let (s, buf) =
                        seg.with_view(|v| fire_backend::run_reduce(ReduceOp::Sum, v, 0, true))?;
                    Tensor::from_storage_buffer(buf, s, dbias_canon.dtype())
                } else {
                    Tensor::zeros(&[1], dbias_canon.dtype(), dbias_canon.device())?
                };
                parts.push(seg_sum);
                prev = end;
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            Tensor::cat(&refs, 0)?.reshape(&[g, 1])
        }
        GroupedMmMode::Ragged3d2d { .. } if bias_shape.rank() == 2 && bias_shape.dims()[0] == 1 => {
            reduce_grad_to_shape(&dbias_canon.unsqueeze(0)?, bias_shape)
        }
        _ => reduce_grad_to_shape(&dbias_canon, bias_shape),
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

fn build_alibi_bias(
    hq: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    grouped: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let mut vals = Vec::with_capacity(hq * tq * tk);
    for q_h in 0..hq {
        let slope = 2.0_f64.powf(-8.0 * ((q_h + 1) as f64) / (hq.max(1) as f64));
        for qi in 0..tq {
            for kj in 0..tk {
                vals.push(slope * ((kj as isize - qi as isize) as f64));
            }
        }
    }
    let shape: Vec<usize> = if grouped {
        vec![1, hkv, hq / hkv, tq, tk]
    } else {
        vec![1, hq, tq, tk]
    };
    upload_f64_slice(&vals, &shape, dtype, device)
}

fn build_causal_additive_mask(
    tq: usize,
    tk: usize,
    window: usize,
    grouped: bool,
    dtype: DType,
    device: Device,
) -> FireResult<(Tensor, Option<Tensor>)> {
    let mut mask_vals = vec![0.0f64; tq * tk];
    let mut row_valid = vec![1.0f64; tq];
    let mut any_empty_row = false;

    for (qi, valid_slot) in row_valid.iter_mut().enumerate().take(tq) {
        let k_min = if window > 0 {
            qi.saturating_sub(window - 1)
        } else {
            0
        };
        let k_max = qi.saturating_add(1).min(tk);
        if k_min >= k_max {
            any_empty_row = true;
            *valid_slot = 0.0;
            continue;
        }
        let row_base = qi * tk;
        for kj in 0..tk {
            if kj < k_min || kj >= k_max {
                mask_vals[row_base + kj] = f64::NEG_INFINITY;
            }
        }
    }

    let mask_shape: Vec<usize> = if grouped {
        vec![1, 1, 1, tq, tk]
    } else {
        vec![1, 1, tq, tk]
    };
    let mask_t = upload_f64_slice(&mask_vals, &mask_shape, dtype, device)?;
    let valid_t = if any_empty_row {
        let valid_shape: Vec<usize> = if grouped {
            vec![1, 1, 1, tq, 1]
        } else {
            vec![1, 1, tq, 1]
        };
        Some(upload_f64_slice(&row_valid, &valid_shape, dtype, device)?)
    } else {
        None
    };
    Ok((mask_t, valid_t))
}

fn upload_f64_slice(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if dtype == DType::F64 {
        Tensor::from_f64(vals, shape, device)
    } else {
        let f32_vals: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let t = Tensor::from_f32(&f32_vals, shape, device)?;
        cast_if_needed(&t, dtype)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_autograd::compile_training_graph;
    use crate::executor::CompiledGraph;
    use crate::ir::{GraphBuilder, SymDim};

    fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(
            got.len(),
            want.len(),
            "{label}: length mismatch ({} vs {})",
            got.len(),
            want.len()
        );
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}]: got {g}, want {w}, diff {}",
                (g - w).abs()
            );
        }
    }

    /// Weighted squared/linear scalar loss helper to make every element contribute non-uniformly.
    fn weighted_loss_graph(b: &mut GraphBuilder, y: ValueId, w: ValueId) -> ValueId {
        let prod = b.binary(BinaryOp::Mul, y, w).unwrap();
        b.reduce(ReduceOp::Sum, prod, vec![], false).unwrap()
    }

    fn weighted_loss_eager(y: &Tensor, w: &Tensor) -> Tensor {
        y.mul(w).unwrap().sum_dims(&[], false).unwrap()
    }

    fn eager_rope_ref(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let rank = x.rank();
        let last = (rank - 1) as isize;
        let half = x.dims()[rank - 1] / 2;
        let x1 = x.narrow(last, 0, half).unwrap();
        let x2 = x.narrow(last, half, half).unwrap();
        if *cos.dims().last().unwrap() == half {
            let y1 = x1.mul(cos).unwrap().sub(&x2.mul(sin).unwrap()).unwrap();
            let y2 = x2.mul(cos).unwrap().add(&x1.mul(sin).unwrap()).unwrap();
            Tensor::cat(&[&y1, &y2], last).unwrap()
        } else {
            let rot = Tensor::cat(&[&x2.neg().unwrap(), &x1], last).unwrap();
            x.mul(cos).unwrap().add(&rot.mul(sin).unwrap()).unwrap()
        }
    }

    fn eager_flex_attn_ref(
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        score_mod_code: u8,
        param: f64,
        window: usize,
        enable_gqa: bool,
    ) -> Tensor {
        let (b, hq, tq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
        let (hkv, tk, dv) = (k.dims()[1], k.dims()[2], v.dims()[3]);
        let grouped = enable_gqa && hq != hkv;
        let (qw, ktw, vw) = if grouped {
            let g = hq / hkv;
            (
                q.contiguous()
                    .unwrap()
                    .reshape(&[b, hkv, g, tq, d])
                    .unwrap(),
                k.unsqueeze(2).unwrap().transpose(3, 4).unwrap(),
                v.unsqueeze(2).unwrap(),
            )
        } else {
            (q.clone(), k.transpose(2, 3).unwrap(), v.clone())
        };
        let scale =
            upload_f64_slice(&[1.0 / (d as f64).sqrt()], &[1], q.dtype(), q.device()).unwrap();
        let scaled = qw.matmul(&ktw).unwrap().mul(&scale).unwrap();
        let mut scores = match score_mod_code {
            FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW => scaled,
            FLEX_SCORE_MOD_ALIBI => {
                let bias =
                    build_alibi_bias(hq, hkv, tq, tk, grouped, q.dtype(), q.device()).unwrap();
                scaled.add(&bias).unwrap()
            }
            FLEX_SCORE_MOD_SOFTCAP | FLEX_SCORE_MOD_SOFTCAP_CAUSAL => {
                let inv_c = upload_f64_slice(&[1.0 / param], &[1], q.dtype(), q.device()).unwrap();
                let c = upload_f64_slice(&[param], &[1], q.dtype(), q.device()).unwrap();
                scaled.mul(&inv_c).unwrap().tanh().unwrap().mul(&c).unwrap()
            }
            _ => unreachable!(),
        };
        let mut valid_opt = None;
        if matches!(
            score_mod_code,
            FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW | FLEX_SCORE_MOD_SOFTCAP_CAUSAL
        ) {
            let win = if score_mod_code == FLEX_SCORE_MOD_CAUSAL {
                0
            } else {
                window
            };
            let (mask, valid) =
                build_causal_additive_mask(tq, tk, win, grouped, q.dtype(), q.device()).unwrap();
            scores = scores.add(&mask).unwrap();
            valid_opt = valid;
        }
        let probs = scores.softmax(-1).unwrap();
        let mut out = probs.matmul(&vw).unwrap();
        if let Some(valid) = valid_opt {
            out = out.mul(&valid).unwrap();
        }
        if grouped {
            out = out.reshape(&[b, hq, tq, dv]).unwrap();
        }
        out
    }

    #[test]
    fn wave14_grouped_mm_and_scaled_grouped_mm_aot_backward_parity() {
        // 1a. GroupedMm batched 3D x 3D + bias
        let a = Tensor::deterministic_sin(&[2, 3, 4], 1.0, 0.5, Device::Cpu).unwrap();
        let b = Tensor::deterministic_sin(&[2, 4, 5], 2.0, 0.4, Device::Cpu).unwrap();
        let bias = Tensor::deterministic_sin(&[2, 5], 3.0, 0.3, Device::Cpu).unwrap();
        let w = Tensor::deterministic_sin(&[2, 3, 5], 4.0, 0.6, Device::Cpu).unwrap();

        let ea = a.with_requires_grad(true);
        let eb = b.with_requires_grad(true);
        let ebi = bias.with_requires_grad(true);
        let ey = fire_tensor::grouped_mm(&ea, &eb, None, Some(&ebi), None).unwrap();
        let eloss = weighted_loss_eager(&ey, &w);
        eloss.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let ia = gb.input(a.shape().clone(), DType::F32);
        let ib = gb.input(b.shape().clone(), DType::F32);
        let ibi = gb.input(bias.shape().clone(), DType::F32);
        let iw = gb.input(w.shape().clone(), DType::F32);
        let y = gb.grouped_mm(ia, ib, None, Some(ibi)).unwrap();
        let loss_id = weighted_loss_graph(&mut gb, y, iw);
        let compiled = compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2]).unwrap();
        let (loss, grads, _) = compiled.run_step(&[&a, &b, &bias, &w]).unwrap();
        assert_close(
            "gmm_loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-4,
        );
        assert_close(
            "gmm_da",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ea.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "gmm_db",
            &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &eb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "gmm_dbias",
            &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebi.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert!(grads[3].is_none());

        // 1b. GroupedMm Ragged3d2d with [G, 1] bias and non-differentiable `offs`
        let a3 = Tensor::deterministic_sin(&[2, 3, 4], 5.0, 0.5, Device::Cpu).unwrap();
        let b2 = Tensor::deterministic_sin(&[4, 5], 6.0, 0.4, Device::Cpu).unwrap();
        let offs = Tensor::from_i32(&[2, 5], &[2], Device::Cpu).unwrap();
        let bias_g1 = Tensor::deterministic_sin(&[2, 1], 7.0, 0.3, Device::Cpu).unwrap();
        let w_r = Tensor::deterministic_sin(&[3, 5], 8.0, 0.6, Device::Cpu).unwrap();

        let ea3 = a3.with_requires_grad(true);
        let eb2 = b2.with_requires_grad(true);
        let ebi_g1 = bias_g1.with_requires_grad(true);
        let ey_r = fire_tensor::grouped_mm(&ea3, &eb2, Some(&offs), Some(&ebi_g1), None).unwrap();
        let eloss_r = weighted_loss_eager(&ey_r, &w_r);
        eloss_r.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let ia3 = gb.input(a3.shape().clone(), DType::F32);
        let ib2 = gb.input(b2.shape().clone(), DType::F32);
        let io = gb.input(offs.shape().clone(), DType::I32);
        let ibi = gb.input(bias_g1.shape().clone(), DType::F32);
        let iw = gb.input(w_r.shape().clone(), DType::F32);
        let y = gb.grouped_mm(ia3, ib2, Some(io), Some(ibi)).unwrap();
        let loss_id = weighted_loss_graph(&mut gb, y, iw);
        // Request grad on slot 2 (`offs`) too — must yield None because `offs` is non-differentiable!
        let compiled =
            compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2, 3]).unwrap();
        let (loss_r, grads_r, _) = compiled
            .run_step(&[&a3, &b2, &offs, &bias_g1, &w_r])
            .unwrap();
        assert_close(
            "gmm_r3d2d_loss",
            &[loss_r.item_f32().unwrap()],
            &[eloss_r.item_f32().unwrap()],
            1e-4,
        );
        assert!(grads_r[2].is_none(), "offs must never receive a gradient");
        assert_close(
            "gmm_r3d2d_da",
            &grads_r[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ea3.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "gmm_r3d2d_db",
            &grads_r[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &eb2.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "gmm_r3d2d_dbias_g1",
            &grads_r[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebi_g1.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );

        // 2. ScaledGroupedMm Ragged2d3d with per-axis scale_a, per-group-axis scale_b, bias, offs
        let sa_in = Tensor::deterministic_sin(&[5, 4], 9.0, 0.5, Device::Cpu).unwrap();
        let sb_in = Tensor::deterministic_sin(&[2, 4, 3], 10.0, 0.4, Device::Cpu).unwrap();
        let sc_a = Tensor::deterministic_sin(&[5, 1], 11.0, 0.3, Device::Cpu).unwrap();
        let sc_b = Tensor::deterministic_sin(&[2, 1, 3], 12.0, 0.3, Device::Cpu).unwrap();
        let offs2 = Tensor::from_i32(&[2, 5], &[2], Device::Cpu).unwrap();
        let sbi = Tensor::deterministic_sin(&[2, 3], 13.0, 0.2, Device::Cpu).unwrap();
        let sw = Tensor::deterministic_sin(&[5, 3], 14.0, 0.5, Device::Cpu).unwrap();

        let esa = sa_in.with_requires_grad(true);
        let esb = sb_in.with_requires_grad(true);
        let esca = sc_a.with_requires_grad(true);
        let escb = sc_b.with_requires_grad(true);
        let esbi = sbi.with_requires_grad(true);
        let esy = fire_tensor::scaled_grouped_mm(
            &esa,
            &esb,
            &esca,
            &escb,
            Some(&offs2),
            Some(&esbi),
            None,
        )
        .unwrap();
        let esloss = weighted_loss_eager(&esy, &sw);
        esloss.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let ia = gb.input(sa_in.shape().clone(), DType::F32);
        let ib = gb.input(sb_in.shape().clone(), DType::F32);
        let isa = gb.input(sc_a.shape().clone(), DType::F32);
        let isb = gb.input(sc_b.shape().clone(), DType::F32);
        let io = gb.input(offs2.shape().clone(), DType::I32);
        let ibi = gb.input(sbi.shape().clone(), DType::F32);
        let iw = gb.input(sw.shape().clone(), DType::F32);
        let y = gb
            .scaled_grouped_mm(ia, ib, isa, isb, Some(io), Some(ibi))
            .unwrap();
        let loss_id = weighted_loss_graph(&mut gb, y, iw);
        let compiled =
            compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2, 3, 5]).unwrap();
        let (sloss, sgrads, _) = compiled
            .run_step(&[&sa_in, &sb_in, &sc_a, &sc_b, &offs2, &sbi, &sw])
            .unwrap();
        assert_close(
            "sgmm_loss",
            &[sloss.item_f32().unwrap()],
            &[esloss.item_f32().unwrap()],
            1e-4,
        );
        assert_close(
            "sgmm_da",
            &sgrads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &esa.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "sgmm_db",
            &sgrads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &esb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "sgmm_dsa",
            &sgrads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &esca.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "sgmm_dsb",
            &sgrads[3].as_ref().unwrap().to_f32_vec().unwrap(),
            &escb.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert!(sgrads[4].is_none());
        assert_close(
            "sgmm_dbias",
            &sgrads[5].as_ref().unwrap().to_f32_vec().unwrap(),
            &esbi.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
    }

    #[test]
    fn wave14_rope_linear_ce_and_flex_attention_aot_backward_parity() {
        // 3. RoPE (both D/2 and full D tables, differentiating wrt x, cos, sin)
        for &(cos_last, tag) in &[(4usize, "rope_half"), (8usize, "rope_full")] {
            let x = Tensor::deterministic_sin(&[2, 3, 4, 8], 15.0, 0.5, Device::Cpu).unwrap();
            let cos = Tensor::deterministic_sin(&[4, cos_last], 16.0, 0.7, Device::Cpu).unwrap();
            let sin = Tensor::deterministic_sin(&[4, cos_last], 17.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 3, 4, 8], 18.0, 0.4, Device::Cpu).unwrap();

            let ex = x.with_requires_grad(true);
            let ecos = cos.with_requires_grad(true);
            let esin = sin.with_requires_grad(true);
            let ey = eager_rope_ref(&ex, &ecos, &esin);
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let ic = gb.input(cos.shape().clone(), DType::F32);
            let is = gb.input(sin.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.rope(ix, ic, is).unwrap();
            let loss_id = weighted_loss_graph(&mut gb, y, iw);
            let compiled =
                compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &cos, &sin, &w]).unwrap();
            assert_close(
                tag,
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                &format!("{tag}_dx"),
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}_dcos"),
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ecos.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}_dsin"),
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &esin.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 4. LinearCrossEntropy with bias, ignore_index, and label_smoothing
        let h = Tensor::deterministic_sin(&[6, 5], 19.0, 0.5, Device::Cpu).unwrap();
        let wt = Tensor::deterministic_sin(&[9, 5], 20.0, 0.4, Device::Cpu).unwrap();
        let bi = Tensor::deterministic_sin(&[9], 21.0, 0.2, Device::Cpu).unwrap();
        let tgt = Tensor::from_i32(&[1, -100, 4, 8, -100, 0], &[6], Device::Cpu).unwrap();

        let eh = h.with_requires_grad(true);
        let ewt = wt.with_requires_grad(true);
        let ebi = bi.with_requires_grad(true);
        let opts = CrossEntropyOpts {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.1,
        };
        let eloss = eh
            .fused_linear_cross_entropy(&ewt, Some(&ebi), &tgt, opts, 3)
            .unwrap();
        eloss.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let ih = gb.input(h.shape().clone(), DType::F32);
        let iwt = gb.input(wt.shape().clone(), DType::F32);
        let ibi = gb.input(bi.shape().clone(), DType::F32);
        let itgt = gb.input(tgt.shape().clone(), DType::I32);
        let loss_id = gb
            .linear_cross_entropy(ih, iwt, Some(ibi), itgt, Some(-100), 0.1)
            .unwrap();
        let compiled =
            compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2, 3]).unwrap();
        let (loss, grads, _) = compiled.run_step(&[&h, &wt, &bi, &tgt]).unwrap();
        assert_close(
            "lce_loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-5,
        );
        assert!(grads[3].is_none(), "targets must not receive a gradient");
        assert_close(
            "lce_dh",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &eh.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "lce_dw",
            &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ewt.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
        assert_close(
            "lce_db",
            &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &ebi.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );

        // 5. FlexAttention across all 6 score_mod_codes (0..=5) with GQA enabled!
        let q = Tensor::deterministic_sin(&[1, 4, 5, 8], 22.0, 0.5, Device::Cpu).unwrap();
        let k = Tensor::deterministic_sin(&[1, 2, 5, 8], 23.0, 0.5, Device::Cpu).unwrap();
        let v = Tensor::deterministic_sin(&[1, 2, 5, 6], 24.0, 0.5, Device::Cpu).unwrap();
        let gw = Tensor::deterministic_sin(&[1, 4, 5, 6], 25.0, 0.4, Device::Cpu).unwrap();

        let cases = [
            (FLEX_SCORE_MOD_NOOP, 0.0, 0usize, "flex_noop"),
            (FLEX_SCORE_MOD_CAUSAL, 0.0, 0usize, "flex_causal"),
            (FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, 3usize, "flex_sw"),
            (FLEX_SCORE_MOD_ALIBI, 0.0, 0usize, "flex_alibi"),
            (FLEX_SCORE_MOD_SOFTCAP, 15.0, 0usize, "flex_softcap"),
            (
                FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
                15.0,
                3usize,
                "flex_softcap_causal",
            ),
        ];
        for (code, param, win, tag) in cases {
            let eq = q.with_requires_grad(true);
            let ek = k.with_requires_grad(true);
            let ev = v.with_requires_grad(true);
            let ey = eager_flex_attn_ref(&eq, &ek, &ev, code, param, win, true);
            let eloss = weighted_loss_eager(&ey, &gw);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let iq = gb.input(q.shape().clone(), DType::F32);
            let ik = gb.input(k.shape().clone(), DType::F32);
            let iv = gb.input(v.shape().clone(), DType::F32);
            let iw = gb.input(gw.shape().clone(), DType::F32);
            let y = gb
                .flex_attention(iq, ik, iv, code, param, win, true)
                .unwrap();
            let loss_id = weighted_loss_graph(&mut gb, y, iw);
            let compiled =
                compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&q, &k, &v, &gw]).unwrap();
            assert_close(
                tag,
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                &format!("{tag}_dq"),
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &eq.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}_dk"),
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ek.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}_dv"),
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &ev.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }
    }

    #[test]
    fn wave14_spatial_and_norm_ops_aot_backward_parity() {
        // 6. ConvTranspose1d
        {
            let x = Tensor::deterministic_sin(&[2, 4, 5], 30.0, 0.5, Device::Cpu).unwrap();
            let wt = Tensor::deterministic_sin(&[4, 3, 3], 31.0, 0.4, Device::Cpu).unwrap();
            let bi = Tensor::deterministic_sin(&[6], 32.0, 0.2, Device::Cpu).unwrap();
            let params = ConvTranspose1dParams {
                stride: 2,
                padding: 1,
                output_padding: 1,
                dilation: 1,
                groups: 2,
            };
            let ex = x.with_requires_grad(true);
            let ewt = wt.with_requires_grad(true);
            let ebi = bi.with_requires_grad(true);
            let ey = ex.conv_transpose1d(&ewt, Some(&ebi), params).unwrap();
            let w = Tensor::deterministic_sin(ey.dims(), 33.0, 0.5, Device::Cpu).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iwt = gb.input(wt.shape().clone(), DType::F32);
            let ibi = gb.input(bi.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb
                .conv_transpose1d(ix, iwt, Some(ibi), 2, 1, 1, 1, 2)
                .unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &wt, &bi, &w]).unwrap();
            assert_close(
                "ct1_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                "ct1_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "ct1_dw",
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ewt.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "ct1_db",
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &ebi.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 7. ConvTranspose2d
        {
            let x = Tensor::deterministic_sin(&[1, 2, 3, 4], 34.0, 0.5, Device::Cpu).unwrap();
            let wt = Tensor::deterministic_sin(&[2, 3, 3, 2], 35.0, 0.4, Device::Cpu).unwrap();
            let bi = Tensor::deterministic_sin(&[3], 36.0, 0.2, Device::Cpu).unwrap();
            let params = ConvTranspose2dParams {
                stride: [2, 1],
                padding: [1, 0],
                output_padding: [1, 0],
                dilation: [1, 2],
                groups: 1,
            };
            let ex = x.with_requires_grad(true);
            let ewt = wt.with_requires_grad(true);
            let ebi = bi.with_requires_grad(true);
            let ey = ex.conv_transpose2d(&ewt, Some(&ebi), params).unwrap();
            let w = Tensor::deterministic_sin(ey.dims(), 37.0, 0.5, Device::Cpu).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iwt = gb.input(wt.shape().clone(), DType::F32);
            let ibi = gb.input(bi.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb
                .conv_transpose2d(ix, iwt, Some(ibi), [2, 1], [1, 0], [1, 0], [1, 2], 1)
                .unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &wt, &bi, &w]).unwrap();
            assert_close(
                "ct2_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                "ct2_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "ct2_dw",
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ewt.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "ct2_db",
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &ebi.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 8. ConvTranspose3d
        {
            let x = Tensor::deterministic_sin(&[1, 2, 2, 3, 2], 38.0, 0.5, Device::Cpu).unwrap();
            let wt = Tensor::deterministic_sin(&[2, 2, 2, 2, 2], 39.0, 0.4, Device::Cpu).unwrap();
            let bi = Tensor::deterministic_sin(&[2], 40.0, 0.2, Device::Cpu).unwrap();
            let params = ConvTranspose3dParams {
                stride: [1, 2, 1],
                padding: [0, 1, 0],
                output_padding: [0, 1, 0],
                dilation: [1, 1, 1],
                groups: 1,
            };
            let ex = x.with_requires_grad(true);
            let ewt = wt.with_requires_grad(true);
            let ebi = bi.with_requires_grad(true);
            let ey = ex.conv_transpose3d(&ewt, Some(&ebi), params).unwrap();
            let w = Tensor::deterministic_sin(ey.dims(), 41.0, 0.5, Device::Cpu).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iwt = gb.input(wt.shape().clone(), DType::F32);
            let ibi = gb.input(bi.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb
                .conv_transpose3d(
                    ix,
                    iwt,
                    Some(ibi),
                    [1, 2, 1],
                    [0, 1, 0],
                    [0, 1, 0],
                    [1, 1, 1],
                    1,
                )
                .unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &wt, &bi, &w]).unwrap();
            assert_close(
                "ct3_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                "ct3_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "ct3_dw",
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ewt.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "ct3_db",
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &ebi.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 9. InstanceNorm (4D with affine and 5D without affine)
        {
            let x = Tensor::deterministic_sin(&[2, 3, 4, 3], 42.0, 0.6, Device::Cpu).unwrap();
            let wt = Tensor::deterministic_sin(&[3], 43.0, 0.5, Device::Cpu).unwrap();
            let bi = Tensor::deterministic_sin(&[3], 44.0, 0.2, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(x.dims(), 45.0, 0.5, Device::Cpu).unwrap();

            let ex = x.with_requires_grad(true);
            let ewt = wt.with_requires_grad(true);
            let ebi = bi.with_requires_grad(true);
            let ey = ex
                .instance_norm(None, None, Some(&ewt), Some(&ebi), true, 0.1, 1e-5)
                .unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iwt = gb.input(wt.shape().clone(), DType::F32);
            let ibi = gb.input(bi.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.instance_norm(ix, Some(iwt), Some(ibi), 1e-5).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &wt, &bi, &w]).unwrap();
            assert_close(
                "in4_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                "in4_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "in4_dw",
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ewt.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "in4_db",
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &ebi.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );

            // 5D InstanceNorm without affine parameters
            let x5 = Tensor::deterministic_sin(&[2, 2, 2, 3, 2], 45.5, 0.6, Device::Cpu).unwrap();
            let w5 = Tensor::deterministic_sin(x5.dims(), 45.7, 0.5, Device::Cpu).unwrap();
            let ex5 = x5.with_requires_grad(true);
            let ey5 = ex5
                .instance_norm3d(None, None, None, None, true, 0.1, 1e-5)
                .unwrap();
            let eloss5 = weighted_loss_eager(&ey5, &w5);
            eloss5.backward().unwrap();

            let mut gb5 = GraphBuilder::new();
            let ix5 = gb5.input(x5.shape().clone(), DType::F32);
            let iw5 = gb5.input(w5.shape().clone(), DType::F32);
            let y5 = gb5.instance_norm(ix5, None, None, 1e-5).unwrap();
            let lid5 = weighted_loss_graph(&mut gb5, y5, iw5);
            let compiled5 = compile_training_graph(gb5.finish(lid5).unwrap(), vec![0]).unwrap();
            let (loss5, grads5, _) = compiled5.run_step(&[&x5, &w5]).unwrap();
            assert_close(
                "in5_loss",
                &[loss5.item_f32().unwrap()],
                &[eloss5.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                "in5_dx",
                &grads5[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex5.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 10. AdaptiveMaxPool2d (non-divisible 5x5 -> 2x3)
        {
            let x = Tensor::deterministic_sin(&[2, 2, 5, 5], 46.0, 0.9, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 2, 2, 3], 47.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let (ey, _) = ex.adaptive_max_pool2d([2, 3]).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.adaptive_max_pool2d(ix, [2, 3]).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "amp2d_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "amp2d_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 11. AffineGrid (2D & 3D)
        for &(align, is_3d, tag) in &[
            (false, false, "ag2d_f"),
            (true, false, "ag2d_t"),
            (false, true, "ag3d_f"),
        ] {
            let (theta, size, out_dims): (Tensor, Vec<usize>, Vec<usize>) = if is_3d {
                (
                    Tensor::deterministic_sin(&[2, 3, 4], 48.0, 0.5, Device::Cpu).unwrap(),
                    vec![2, 1, 2, 3, 3],
                    vec![2, 2, 3, 3, 3],
                )
            } else {
                (
                    Tensor::deterministic_sin(&[2, 2, 3], 49.0, 0.5, Device::Cpu).unwrap(),
                    vec![2, 3, 4, 5],
                    vec![2, 4, 5, 2],
                )
            };
            let w = Tensor::deterministic_sin(&out_dims, 50.0, 0.4, Device::Cpu).unwrap();
            let et = theta.with_requires_grad(true);
            let ey = et.affine_grid(&size, align).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let it = gb.input(theta.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.affine_grid(it, size, align).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&theta, &w]).unwrap();
            assert_close(
                tag,
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                &format!("{tag}_dtheta"),
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &et.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }
    }

    #[test]
    fn wave14_remaining_13_ops_aot_backward_parity() {
        // 12. Cdist (p = 1.0, 2.0, +inf with batch broadcast)
        for &(p, tag) in &[
            (1.0, "cdist_1"),
            (2.0, "cdist_2"),
            (f64::INFINITY, "cdist_inf"),
        ] {
            let x1 = Tensor::deterministic_sin(&[2, 3, 4], 51.0, 0.7, Device::Cpu).unwrap();
            let x2 = Tensor::deterministic_sin(&[1, 5, 4], 52.0, 0.8, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 3, 5], 53.0, 0.5, Device::Cpu).unwrap();

            let ex1 = x1.with_requires_grad(true);
            let ex2 = x2.with_requires_grad(true);
            let ey = ex1.cdist(&ex2, p).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let i1 = gb.input(x1.shape().clone(), DType::F32);
            let i2 = gb.input(x2.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.cdist(i1, i2, p).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x1, &x2, &w]).unwrap();
            assert_close(
                tag,
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                &format!("{tag}_dx1"),
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex1.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                &format!("{tag}_dx2"),
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex2.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 13. Kron (mixed rank 1D x 2D)
        {
            let a = Tensor::deterministic_sin(&[3], 54.0, 0.6, Device::Cpu).unwrap();
            let b = Tensor::deterministic_sin(&[2, 4], 55.0, 0.5, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 12], 56.0, 0.4, Device::Cpu).unwrap();
            let ea = a.with_requires_grad(true);
            let eb = b.with_requires_grad(true);
            let ey = ea.kron(&eb).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ia = gb.input(a.shape().clone(), DType::F32);
            let ib = gb.input(b.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.kron(ia, ib).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&a, &b, &w]).unwrap();
            assert_close(
                "kron_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-4,
            );
            assert_close(
                "kron_da",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ea.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
            assert_close(
                "kron_db",
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &eb.grad().unwrap().to_f32_vec().unwrap(),
                1e-4,
            );
        }

        // 14. Unfold (overlapping windows)
        {
            let x = Tensor::deterministic_sin(&[2, 7], 57.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 3, 3], 58.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let ey = ex.unfold(1, 3, 2).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.unfold(ix, 1, 3, 2).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "unfold_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "unfold_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 15. Cumsum
        {
            let x = Tensor::deterministic_sin(&[2, 5, 3], 59.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 5, 3], 60.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let ey = ex.cumsum(1).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.cumsum(ix, 1).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "cumsum_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "cumsum_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 16. Topk (largest=true & largest=false)
        for &(largest, tag) in &[(true, "topk_max"), (false, "topk_min")] {
            let x = Tensor::deterministic_sin(&[3, 6], 61.0, 0.9, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[3, 3], 62.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let (ey, _) = ex.topk(3, 1, largest, true).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.topk(ix, 3, 1, largest).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                tag,
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                &format!("{tag}_dx"),
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 17. ScatterAdd (with index shape smaller than src shape + non-differentiable index)
        {
            let x = Tensor::deterministic_sin(&[2, 5], 63.0, 0.5, Device::Cpu).unwrap();
            let idx = Tensor::from_i32(&[0, 2, 2, 4, 1, 1], &[2, 3], Device::Cpu).unwrap();
            let src = Tensor::deterministic_sin(&[2, 4], 64.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 5], 65.0, 0.5, Device::Cpu).unwrap();

            let ex = x.with_requires_grad(true);
            let esrc = src.with_requires_grad(true);
            let ey = ex.scatter_add(1, &idx, &esrc).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let ii = gb.input(idx.shape().clone(), DType::I32);
            let isrc = gb.input(src.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.scatter_add(ix, 1, ii, isrc).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &idx, &src, &w]).unwrap();
            assert_close(
                "sa_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert!(grads[1].is_none(), "index must not receive a gradient");
            assert_close(
                "sa_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
            assert_close(
                "sa_dsrc",
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &esrc.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 18 & 19. Triu & Tril
        {
            let x = Tensor::deterministic_sin(&[2, 4, 4], 66.0, 0.5, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 4, 4], 67.0, 0.6, Device::Cpu).unwrap();

            let ex1 = x.with_requires_grad(true);
            let eloss1 = weighted_loss_eager(&ex1.triu(1).unwrap(), &w);
            eloss1.backward().unwrap();
            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.triu(ix, 1).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss1, grads1, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "triu_loss",
                &[loss1.item_f32().unwrap()],
                &[eloss1.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "triu_dx",
                &grads1[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex1.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );

            let ex2 = x.with_requires_grad(true);
            let eloss2 = weighted_loss_eager(&ex2.tril(-1).unwrap(), &w);
            eloss2.backward().unwrap();
            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.tril(ix, -1).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss2, grads2, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "tril_loss",
                &[loss2.item_f32().unwrap()],
                &[eloss2.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "tril_dx",
                &grads2[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex2.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 20. MaskedFill (broadcasted mask + non-differentiable mask)
        {
            let x = Tensor::deterministic_sin(&[2, 1, 4], 68.0, 0.5, Device::Cpu).unwrap();
            let mask = Tensor::from_bool(
                &[true, false, false, true, false, true, false, false],
                &[2, 4],
                Device::Cpu,
            )
            .unwrap()
            .unsqueeze(0)
            .unwrap();
            let w = Tensor::deterministic_sin(&[2, 2, 4], 69.0, 0.5, Device::Cpu).unwrap();

            let ex = x.with_requires_grad(true);
            let ey = ex.masked_fill(&mask, -9.0).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let im = gb.input(mask.shape().clone(), DType::Bool);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.masked_fill(ix, im, -9.0).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &mask, &w]).unwrap();
            assert_close(
                "mf_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert!(grads[1].is_none(), "mask must not receive a gradient");
            assert_close(
                "mf_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 21. Roll (per-axis and flattened)
        for &(dims_arg, shifts_arg, tag) in &[
            (&[0usize, 1][..], &[-1isize, 2][..], "roll_dims"),
            (&[][..], &[3isize][..], "roll_flat"),
        ] {
            let x = Tensor::deterministic_sin(&[3, 4], 70.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[3, 4], 71.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let dims_i: Vec<isize> = dims_arg.iter().map(|&d| d as isize).collect();
            let ey = if dims_arg.is_empty() {
                ex.roll(shifts_arg, None).unwrap()
            } else {
                ex.roll(shifts_arg, Some(&dims_i)).unwrap()
            };
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.roll(ix, shifts_arg.to_vec(), dims_arg.to_vec()).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                tag,
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                &format!("{tag}_dx"),
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 22. Flip
        {
            let x = Tensor::deterministic_sin(&[2, 3, 4], 72.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 3, 4], 73.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let ey = ex.flip(&[0, 2]).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.flip(ix, vec![0, 2]).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "flip_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "flip_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 23. RepeatInterleave
        {
            let x = Tensor::deterministic_sin(&[2, 3, 4], 74.0, 0.6, Device::Cpu).unwrap();
            let w = Tensor::deterministic_sin(&[2, 9, 4], 75.0, 0.5, Device::Cpu).unwrap();
            let ex = x.with_requires_grad(true);
            let ey = ex.repeat_interleave(3, 1).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ix = gb.input(x.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.repeat_interleave(ix, 3, 1).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&x, &w]).unwrap();
            assert_close(
                "ri_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "ri_dx",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ex.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }

        // 24. Addcdiv (broadcasting across all 3 inputs)
        {
            let inp = Tensor::deterministic_sin(&[2, 3], 76.0, 0.5, Device::Cpu).unwrap();
            let t1 = Tensor::deterministic_sin(&[2, 1], 77.0, 0.6, Device::Cpu).unwrap();
            // Shift t2 away from zero so division is well-conditioned.
            let t2 = Tensor::deterministic_sin(&[1, 3], 78.0, 0.3, Device::Cpu)
                .unwrap()
                .add(&Tensor::full(&[1], 2.0, Device::Cpu).unwrap())
                .unwrap();
            let w = Tensor::deterministic_sin(&[2, 3], 79.0, 0.5, Device::Cpu).unwrap();

            let ein = inp.with_requires_grad(true);
            let et1 = t1.with_requires_grad(true);
            let et2 = t2.with_requires_grad(true);
            let ey = ein.addcdiv(&et1, &et2, 0.75).unwrap();
            let eloss = weighted_loss_eager(&ey, &w);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let ii = gb.input(inp.shape().clone(), DType::F32);
            let i1 = gb.input(t1.shape().clone(), DType::F32);
            let i2 = gb.input(t2.shape().clone(), DType::F32);
            let iw = gb.input(w.shape().clone(), DType::F32);
            let y = gb.addcdiv(ii, i1, i2, 0.75).unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&inp, &t1, &t2, &w]).unwrap();
            assert_close(
                "acd_loss",
                &[loss.item_f32().unwrap()],
                &[eloss.item_f32().unwrap()],
                1e-5,
            );
            assert_close(
                "acd_din",
                &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
                &ein.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
            assert_close(
                "acd_dt1",
                &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
                &et1.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
            assert_close(
                "acd_dt2",
                &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
                &et2.grad().unwrap().to_f32_vec().unwrap(),
                1e-5,
            );
        }
    }

    #[test]
    fn wave14_multi_consumer_and_aliased_operand_grad_accumulation() {
        // Same input `x` feeds Cumsum, Flip, Roll, and self-aliased Kron(x, x) simultaneously!
        let x = Tensor::deterministic_sin(&[2, 2], 80.0, 0.5, Device::Cpu).unwrap();
        let w2 = Tensor::deterministic_sin(&[2, 2], 81.0, 0.4, Device::Cpu).unwrap();
        let w4 = Tensor::deterministic_sin(&[4, 4], 82.0, 0.3, Device::Cpu).unwrap();

        let ex = x.with_requires_grad(true);
        let p1 = ex.cumsum(1).unwrap().add(&ex.flip(&[0]).unwrap()).unwrap();
        let p2 = p1.add(&ex.roll(&[1], Some(&[1])).unwrap()).unwrap();
        let l1 = weighted_loss_eager(&p2, &w2);
        let l2 = weighted_loss_eager(&ex.kron(&ex).unwrap(), &w4);
        let eloss = l1.add(&l2).unwrap();
        eloss.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let ix = gb.input(x.shape().clone(), DType::F32);
        let iw2 = gb.input(w2.shape().clone(), DType::F32);
        let iw4 = gb.input(w4.shape().clone(), DType::F32);
        let cs = gb.cumsum(ix, 1).unwrap();
        let fl = gb.flip(ix, vec![0]).unwrap();
        let rl = gb.roll(ix, vec![1], vec![1]).unwrap();
        let s1 = gb.binary(BinaryOp::Add, cs, fl).unwrap();
        let s2 = gb.binary(BinaryOp::Add, s1, rl).unwrap();
        let gl1 = weighted_loss_graph(&mut gb, s2, iw2);
        let kr = gb.kron(ix, ix).unwrap();
        let gl2 = weighted_loss_graph(&mut gb, kr, iw4);
        let lid = gb.binary(BinaryOp::Add, gl1, gl2).unwrap();

        let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0]).unwrap();
        let (loss, grads, _) = compiled.run_step(&[&x, &w2, &w4]).unwrap();
        assert_close(
            "multi_loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-4,
        );
        assert_close(
            "multi_dx",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex.grad().unwrap().to_f32_vec().unwrap(),
            1e-4,
        );
    }

    #[test]
    fn wave14_igpu_aot_backward_parity_if_available() {
        if !fire_backend::igpu_is_available() {
            return;
        }
        let dev = Device::Igpu;
        let q = Tensor::deterministic_sin(&[1, 2, 4, 8], 90.0, 0.5, dev).unwrap();
        let k = Tensor::deterministic_sin(&[1, 2, 4, 8], 91.0, 0.5, dev).unwrap();
        let v = Tensor::deterministic_sin(&[1, 2, 4, 8], 92.0, 0.5, dev).unwrap();
        let mask = Tensor::from_bool(
            &[true, false, false, false, false, true, false, false],
            &[1, 1, 1, 8],
            dev,
        )
        .unwrap();
        let w = Tensor::deterministic_sin(&[1, 2, 4, 8], 93.0, 0.4, dev).unwrap();

        let eq = q.with_requires_grad(true);
        let ek = k.with_requires_grad(true);
        let ev = v.with_requires_grad(true);
        let att = eager_flex_attn_ref(&eq, &ek, &ev, FLEX_SCORE_MOD_SOFTCAP_CAUSAL, 20.0, 0, false);
        let mf = att.masked_fill(&mask, 0.0).unwrap();
        let eloss = weighted_loss_eager(&mf, &w);
        eloss.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let iq = gb.input(q.shape().clone(), DType::F32);
        let ik = gb.input(k.shape().clone(), DType::F32);
        let iv = gb.input(v.shape().clone(), DType::F32);
        let im = gb.input(mask.shape().clone(), DType::Bool);
        let iw = gb.input(w.shape().clone(), DType::F32);
        let a_id = gb
            .flex_attention(iq, ik, iv, FLEX_SCORE_MOD_SOFTCAP_CAUSAL, 20.0, 0, false)
            .unwrap();
        let mf_id = gb.masked_fill(a_id, im, 0.0).unwrap();
        let lid = weighted_loss_graph(&mut gb, mf_id, iw);
        let compiled = compile_training_graph(gb.finish(lid).unwrap(), vec![0, 1, 2]).unwrap();
        let (loss, grads, _) = compiled.run_step(&[&q, &k, &v, &mask, &w]).unwrap();
        assert_close(
            "igpu_loss",
            &[loss.item_f32().unwrap()],
            &[eloss.item_f32().unwrap()],
            1e-3,
        );
        assert_close(
            "igpu_dq",
            &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &eq.grad().unwrap().to_f32_vec().unwrap(),
            1e-3,
        );
        assert_close(
            "igpu_dk",
            &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
            &ek.grad().unwrap().to_f32_vec().unwrap(),
            1e-3,
        );
        assert_close(
            "igpu_dv",
            &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
            &ev.grad().unwrap().to_f32_vec().unwrap(),
            1e-3,
        );
    }

    fn assert_close_f64(label: &str, got: &[f64], want: &[f64], tol: f64) {
        assert_eq!(
            got.len(),
            want.len(),
            "{label}: length mismatch ({} vs {})",
            got.len(),
            want.len()
        );
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g - w).abs() <= tol,
                "{label}[{i}]: got {g}, want {w}, diff {}",
                (g - w).abs()
            );
        }
    }

    #[test]
    fn wave14_flex_attention_f64_aot_backward_parity() {
        let q = Tensor::deterministic_sin(&[1, 4, 5, 8], 101.0, 0.5, Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap();
        let k = Tensor::deterministic_sin(&[1, 2, 5, 8], 102.0, 0.5, Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap();
        let v = Tensor::deterministic_sin(&[1, 2, 5, 6], 103.0, 0.5, Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap();
        let gw = Tensor::deterministic_sin(&[1, 4, 5, 6], 104.0, 0.4, Device::Cpu)
            .unwrap()
            .to_dtype(DType::F64)
            .unwrap();

        let cases = [
            (FLEX_SCORE_MOD_NOOP, 0.0, 0usize, "flex_f64_noop"),
            (FLEX_SCORE_MOD_CAUSAL, 0.0, 0usize, "flex_f64_causal"),
            (FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, 3usize, "flex_f64_sw"),
        ];
        for (code, param, win, tag) in cases {
            let eq = q.with_requires_grad(true);
            let ek = k.with_requires_grad(true);
            let ev = v.with_requires_grad(true);
            let ey = eager_flex_attn_ref(&eq, &ek, &ev, code, param, win, true);
            let eloss = weighted_loss_eager(&ey, &gw);
            eloss.backward().unwrap();

            let mut gb = GraphBuilder::new();
            let iq = gb.input(q.shape().clone(), DType::F64);
            let ik = gb.input(k.shape().clone(), DType::F64);
            let iv = gb.input(v.shape().clone(), DType::F64);
            let iw = gb.input(gw.shape().clone(), DType::F64);
            let y = gb
                .flex_attention(iq, ik, iv, code, param, win, true)
                .unwrap();
            let lid = weighted_loss_graph(&mut gb, y, iw);
            let graph = gb.finish(lid).unwrap();

            // Verify joint liveness aux spec uses F64 LSE (8-byte elements, not F32).
            let flex_node = graph.node(y).unwrap();
            assert_eq!(
                wave14_aux_buffer_spec(flex_node),
                Some((Shape::new(&[1, 4, 5]), DType::F64)),
                "{tag}: aux LSE dtype must match norm_acc_dtype(F64)"
            );

            let compiled = compile_training_graph(graph, vec![0, 1, 2]).unwrap();
            let (loss, grads, _) = compiled.run_step(&[&q, &k, &v, &gw]).unwrap();
            assert_eq!(loss.dtype(), DType::F64);
            assert_close_f64(
                &format!("{tag}_loss"),
                &loss.to_f64_vec().unwrap(),
                &eloss.to_f64_vec().unwrap(),
                1e-10,
            );
            let dq = grads[0].as_ref().unwrap();
            let dk = grads[1].as_ref().unwrap();
            let dv = grads[2].as_ref().unwrap();
            assert_eq!(dq.dtype(), DType::F64);
            assert_eq!(dk.dtype(), DType::F64);
            assert_eq!(dv.dtype(), DType::F64);
            assert_close_f64(
                &format!("{tag}_dq"),
                &dq.to_f64_vec().unwrap(),
                &eq.grad().unwrap().to_f64_vec().unwrap(),
                1e-10,
            );
            assert_close_f64(
                &format!("{tag}_dk"),
                &dk.to_f64_vec().unwrap(),
                &ek.grad().unwrap().to_f64_vec().unwrap(),
                1e-10,
            );
            assert_close_f64(
                &format!("{tag}_dv"),
                &dv.to_f64_vec().unwrap(),
                &ev.grad().unwrap().to_f64_vec().unwrap(),
                1e-10,
            );
        }
    }

    #[test]
    fn wave14_affine_grid_dynamic_batch_rebinding_fwd_and_bwd() {
        struct AgCase {
            tag: &'static str,
            ex_theta: &'static [usize],
            ex_size: &'static [usize],
            ex_out: &'static [usize],
            align: bool,
        }
        let cases = [
            AgCase {
                tag: "ag2d_dyn",
                ex_theta: &[2, 2, 3],
                ex_size: &[2, 3, 4, 5],
                ex_out: &[2, 4, 5, 2],
                align: false,
            },
            AgCase {
                tag: "ag3d_dyn",
                ex_theta: &[2, 3, 4],
                ex_size: &[2, 1, 2, 3, 3],
                ex_out: &[2, 2, 3, 3, 3],
                align: true,
            },
        ];

        for &AgCase {
            tag,
            ex_theta,
            ex_size,
            ex_out,
            align,
        } in &cases
        {
            let mut theta_sym = vec![SymDim::Symbolic("B".into())];
            theta_sym.extend(ex_theta[1..].iter().map(|&d| SymDim::Static(d)));
            let mut out_sym = vec![SymDim::Symbolic("B".into())];
            out_sym.extend(ex_out[1..].iter().map(|&d| SymDim::Static(d)));

            // 1) Forward-only CompiledGraph with dynamic batch rebinding.
            let mut gb_fwd = GraphBuilder::new();
            let it_f = gb_fwd
                .input_sym(&theta_sym, Shape::new(ex_theta), DType::F32, Device::Cpu)
                .unwrap();
            let y_f = gb_fwd.affine_grid(it_f, ex_size.to_vec(), align).unwrap();
            let compiled_fwd =
                CompiledGraph::compile(gb_fwd.finish(y_f).unwrap(), Device::Cpu).unwrap();

            // 2) Joint AOT CompiledTrainingGraph with dynamic batch rebinding.
            let mut gb_trn = GraphBuilder::new();
            let it_t = gb_trn
                .input_sym(&theta_sym, Shape::new(ex_theta), DType::F32, Device::Cpu)
                .unwrap();
            let iw_t = gb_trn
                .input_sym(&out_sym, Shape::new(ex_out), DType::F32, Device::Cpu)
                .unwrap();
            let y_t = gb_trn.affine_grid(it_t, ex_size.to_vec(), align).unwrap();
            let lid = weighted_loss_graph(&mut gb_trn, y_t, iw_t);
            let compiled_trn =
                compile_training_graph(gb_trn.finish(lid).unwrap(), vec![0]).unwrap();

            for &dyn_b in &[5usize, 1usize] {
                let mut rt_theta_dims = ex_theta.to_vec();
                rt_theta_dims[0] = dyn_b;
                let mut rt_size = ex_size.to_vec();
                rt_size[0] = dyn_b;
                let mut rt_out_dims = ex_out.to_vec();
                rt_out_dims[0] = dyn_b;

                let theta = Tensor::deterministic_sin(
                    &rt_theta_dims,
                    110.0 + dyn_b as f64,
                    0.5,
                    Device::Cpu,
                )
                .unwrap();
                let w =
                    Tensor::deterministic_sin(&rt_out_dims, 120.0 + dyn_b as f64, 0.4, Device::Cpu)
                        .unwrap();

                let et = theta.with_requires_grad(true);
                let ey = et.affine_grid(&rt_size, align).unwrap();
                let eloss = weighted_loss_eager(&ey, &w);
                eloss.backward().unwrap();

                // Verify CompiledGraph forward parity at rebound batch size.
                let fwd_out = compiled_fwd.run_dynamic(&[&theta]).unwrap().remove(0);
                assert_eq!(
                    fwd_out.dims(),
                    rt_out_dims.as_slice(),
                    "{tag}_b{dyn_b}_fwd_shape"
                );
                assert_close(
                    &format!("{tag}_b{dyn_b}_fwd"),
                    &fwd_out.to_f32_vec().unwrap(),
                    &ey.to_f32_vec().unwrap(),
                    1e-5,
                );

                // Verify CompiledTrainingGraph forward+backward parity at rebound batch size.
                let (loss, grads, _) = compiled_trn.run_step(&[&theta, &w]).unwrap();
                assert_close(
                    &format!("{tag}_b{dyn_b}_loss"),
                    &[loss.item_f32().unwrap()],
                    &[eloss.item_f32().unwrap()],
                    1e-4,
                );
                let dtheta = grads[0].as_ref().unwrap();
                assert_eq!(
                    dtheta.dims(),
                    rt_theta_dims.as_slice(),
                    "{tag}_b{dyn_b}_bwd_shape"
                );
                assert_close(
                    &format!("{tag}_b{dyn_b}_dtheta"),
                    &dtheta.to_f32_vec().unwrap(),
                    &et.grad().unwrap().to_f32_vec().unwrap(),
                    1e-4,
                );
            }
        }
    }

    #[test]
    fn wave14_flex_attention_fp8_aux_lse_spec_and_joint_fwd_bwd() {
        for dt in [DType::F8E4M3Fn, DType::F8E5M2] {
            let q = Tensor::deterministic_sin(&[1, 2, 4, 4], 111.0, 0.4, Device::Cpu)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let k = Tensor::deterministic_sin(&[1, 2, 4, 4], 112.0, 0.4, Device::Cpu)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let v = Tensor::deterministic_sin(&[1, 2, 4, 4], 113.0, 0.4, Device::Cpu)
                .unwrap()
                .to_dtype(dt)
                .unwrap();
            let gw = Tensor::deterministic_sin(&[1, 2, 4, 4], 114.0, 0.3, Device::Cpu)
                .unwrap()
                .to_dtype(dt)
                .unwrap();

            for code in [FLEX_SCORE_MOD_NOOP, FLEX_SCORE_MOD_CAUSAL] {
                let mut gb = GraphBuilder::new();
                let iq = gb.input(q.shape().clone(), dt);
                let ik = gb.input(k.shape().clone(), dt);
                let iv = gb.input(v.shape().clone(), dt);
                let iw = gb.input(gw.shape().clone(), dt);
                let y = gb.flex_attention(iq, ik, iv, code, 0.0, 0, false).unwrap();
                let lid = weighted_loss_graph(&mut gb, y, iw);
                let graph = gb.finish(lid).unwrap();

                let flex_node = graph.node(y).unwrap();
                assert_eq!(
                    wave14_aux_buffer_spec(flex_node),
                    Some((Shape::new(&[1, 2, 4]), DType::F32)),
                    "FP8 ({dt}) aux LSE dtype must promote to F32"
                );

                let compiled = compile_training_graph(graph, vec![0, 1, 2]).unwrap();
                let (loss, grads, _) = compiled.run_step(&[&q, &k, &v, &gw]).unwrap();
                assert!(loss.item_f32().unwrap().is_finite());
                assert_eq!(grads[0].as_ref().unwrap().dtype(), dt);
                assert_eq!(grads[1].as_ref().unwrap().dtype(), dt);
                assert_eq!(grads[2].as_ref().unwrap().dtype(), dt);
            }
        }
    }
}
