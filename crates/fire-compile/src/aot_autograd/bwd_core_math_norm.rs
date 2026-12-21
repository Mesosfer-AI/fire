//! Reverse-mode AOT backward rules for core math, pointwise chains, matmul,
//! normalization, softmax, reductions, embedding, SDPA, and cross-entropy.

use fire_backend::{BinaryOp, CrossEntropyOpts, FusedStep, ReduceOp, SdpaOpts, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult, Shape};

use super::schedule_liveness::{
    binary_needs_a, binary_needs_b, unary_saves_input, unary_saves_output, CompiledTrainingGraph,
};
use crate::executor::{
    coerce_indices_to_i32, dim_usize_to_isize, get_env, run_binary_op, run_matmul_any,
    run_unary_op, scalar_const_like, with_tensor_views,
};
use crate::ir::{infer_reduce_shape, IrOp, ValueId};

impl CompiledTrainingGraph {
    pub(super) fn bwd_core_math_norm(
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
            IrOp::Input(_) => Ok(true),

            IrOp::Unary { op, x } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let saved = if unary_saves_output(*op) {
                    Some(get_env(fwd_env, fwd_id)?)
                } else if unary_saves_input(*op) {
                    Some(get_env(fwd_env, *x)?)
                } else {
                    None
                };
                let gx = unary_backward(*op, grad_out, saved)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Binary { op, a, b } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                let ta = if binary_needs_a(*op, need_a, need_b) {
                    Some(get_env(fwd_env, *a)?)
                } else {
                    None
                };
                let tb = if binary_needs_b(*op, need_a, need_b) {
                    Some(get_env(fwd_env, *b)?)
                } else {
                    None
                };
                let (ga, gb) = binary_backward(
                    *op,
                    grad_out,
                    ta,
                    tb,
                    &runtime_shapes[*a],
                    &runtime_shapes[*b],
                    need_a,
                    need_b,
                )?;
                if let Some(g) = ga {
                    self.accumulate_grad(grad_env, *a, g)?;
                }
                if let Some(g) = gb {
                    self.accumulate_grad(grad_env, *b, g)?;
                }
                Ok(true)
            }

            IrOp::FusedChain { steps, inputs } => {
                let mut inp_tensors = Vec::with_capacity(inputs.len());
                for &inp_id in inputs {
                    inp_tensors.push(get_env(fwd_env, inp_id)?);
                }
                // Replay the pointwise chain locally on device to obtain pre/post step states.
                let mut pre_states: Vec<Option<Tensor>> = Vec::with_capacity(steps.len());
                let mut post_states: Vec<Tensor> = Vec::with_capacity(steps.len());
                let mut acc: Option<Tensor> = None;

                for &step in steps {
                    let prev = acc.clone();
                    let next = match step {
                        FusedStep::LoadInput(idx) => inp_tensors[idx].clone(),
                        FusedStep::AddConst(c) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain AddConst without prior LoadInput".into(),
                                )
                            })?;
                            let c_t = scalar_const_like(f64::from(c), cur)?;
                            run_binary_op(BinaryOp::Add, cur, &c_t)?
                        }
                        FusedStep::MulConst(c) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain MulConst without prior LoadInput".into(),
                                )
                            })?;
                            let c_t = scalar_const_like(f64::from(c), cur)?;
                            run_binary_op(BinaryOp::Mul, cur, &c_t)?
                        }
                        FusedStep::Unary(uop) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain Unary without prior LoadInput".into(),
                                )
                            })?;
                            run_unary_op(uop, cur)?
                        }
                        FusedStep::BinaryWithInput(bop, idx) => {
                            let cur = prev.as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "FusedChain BinaryWithInput without prior LoadInput".into(),
                                )
                            })?;
                            run_binary_op(bop, cur, inp_tensors[idx])?
                        }
                    };
                    pre_states.push(prev);
                    post_states.push(next.clone());
                    acc = Some(next);
                }
                drop(acc);

                let mut cur_grad: Option<Tensor> = Some(grad_out.clone());
                for idx in (0..steps.len()).rev() {
                    let Some(g) = cur_grad.take() else {
                        break;
                    };
                    match steps[idx] {
                        FusedStep::LoadInput(slot) => {
                            let inp_id = inputs[slot];
                            if self.val_needs_grad[inp_id] {
                                let reduced = reduce_grad_to_shape(&g, &runtime_shapes[inp_id])?;
                                self.accumulate_grad(grad_env, inp_id, reduced)?;
                            }
                            cur_grad = None;
                        }
                        FusedStep::AddConst(_) => {
                            cur_grad = Some(g);
                        }
                        FusedStep::MulConst(c) => {
                            let c_t = scalar_const_like(f64::from(c), &g)?;
                            cur_grad = Some(run_binary_op(BinaryOp::Mul, &g, &c_t)?);
                        }
                        FusedStep::Unary(uop) => {
                            let saved = if unary_saves_output(uop) {
                                Some(&post_states[idx])
                            } else if unary_saves_input(uop) {
                                pre_states[idx].as_ref()
                            } else {
                                None
                            };
                            cur_grad = Some(unary_backward(uop, &g, saved)?);
                        }
                        FusedStep::BinaryWithInput(bop, slot) => {
                            let inp_id = inputs[slot];
                            let need_inp = self.val_needs_grad[inp_id];
                            let prev_acc = pre_states[idx].as_ref().ok_or_else(|| {
                                FireError::BackendError(
                                    "Missing pre-state for FusedChain BinaryWithInput".into(),
                                )
                            })?;
                            let (d_acc, d_inp) = binary_backward(
                                bop,
                                &g,
                                Some(prev_acc),
                                Some(inp_tensors[slot]),
                                prev_acc.shape(),
                                &runtime_shapes[inp_id],
                                true,
                                need_inp,
                            )?;
                            if let Some(di) = d_inp {
                                self.accumulate_grad(grad_env, inp_id, di)?;
                            }
                            cur_grad = match d_acc {
                                Some(da) if da.dtype() != prev_acc.dtype() => {
                                    Some(da.to_dtype(prev_acc.dtype())?)
                                }
                                other => other,
                            };
                        }
                    }
                }
                Ok(true)
            }

            IrOp::Matmul { a, b } => {
                let need_a = self.val_needs_grad[*a];
                let need_b = self.val_needs_grad[*b];
                let ta = need_b.then(|| get_env(fwd_env, *a)).transpose()?;
                let tb = need_a.then(|| get_env(fwd_env, *b)).transpose()?;
                let (ga, gb) = matmul_backward(
                    grad_out,
                    ta,
                    tb,
                    &runtime_shapes[*a],
                    &runtime_shapes[*b],
                    need_a,
                    need_b,
                )?;
                if let Some(g) = ga {
                    self.accumulate_grad(grad_env, *a, g)?;
                }
                if let Some(g) = gb {
                    self.accumulate_grad(grad_env, *b, g)?;
                }
                Ok(true)
            }

            IrOp::MatmulEpilogue {
                lhs,
                rhs,
                bias,
                activation,
            } => {
                let dz = match activation {
                    Some(act) => {
                        let saved = if unary_saves_output(*act) {
                            Some(get_env(fwd_env, fwd_id)?)
                        } else if unary_saves_input(*act) {
                            aux_saved
                        } else {
                            None
                        };
                        unary_backward(*act, grad_out, saved)?
                    }
                    None => grad_out.clone(),
                };

                if let Some(b_id) = bias {
                    if self.val_needs_grad[*b_id] {
                        let gb = reduce_grad_to_shape(&dz, &runtime_shapes[*b_id])?;
                        self.accumulate_grad(grad_env, *b_id, gb)?;
                    }
                }

                let need_lhs = self.val_needs_grad[*lhs];
                let need_rhs = self.val_needs_grad[*rhs];
                let tl = need_rhs.then(|| get_env(fwd_env, *lhs)).transpose()?;
                let tr = need_lhs.then(|| get_env(fwd_env, *rhs)).transpose()?;
                let (gl, gr) = matmul_backward(
                    &dz,
                    tl,
                    tr,
                    &runtime_shapes[*lhs],
                    &runtime_shapes[*rhs],
                    need_lhs,
                    need_rhs,
                )?;
                if let Some(g) = gl {
                    self.accumulate_grad(grad_env, *lhs, g)?;
                }
                if let Some(g) = gr {
                    self.accumulate_grad(grad_env, *rhs, g)?;
                }
                Ok(true)
            }

            IrOp::RmsNorm { x, weight, eps } => {
                let need_x = self.val_needs_grad[*x];
                let need_w = self.val_needs_grad[*weight];
                if !need_x && !need_w {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *x)?;
                let tw = get_env(fwd_env, *weight)?;
                let (gx_buf, gw_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_rms_norm_backward(vs[0], vs[1], Some(vs[2]), *eps)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *x, gx)?;
                }
                if need_w {
                    if let Some(gb) = gw_buf {
                        let gw = Tensor::from_storage_buffer(gb, tw.shape().clone(), tw.dtype());
                        self.accumulate_grad(grad_env, *weight, gw)?;
                    }
                }
                Ok(true)
            }

            IrOp::LayerNorm {
                input,
                weight,
                bias,
                eps,
            } => {
                let need_x = self.val_needs_grad[*input];
                let need_w = self.val_needs_grad[*weight];
                let need_b = self.val_needs_grad[*bias];
                if !need_x && !need_w && !need_b {
                    return Ok(true);
                }
                let tx = get_env(fwd_env, *input)?;
                let tw = get_env(fwd_env, *weight)?;
                let (gx_buf, gw_buf, gb_buf) = with_tensor_views(&[grad_out, tx, tw], |vs| {
                    fire_backend::run_layer_norm_backward(vs[0], vs[1], vs[2], *eps)
                })?;
                if need_x {
                    let gx = Tensor::from_storage_buffer(gx_buf, tx.shape().clone(), tx.dtype());
                    self.accumulate_grad(grad_env, *input, gx)?;
                }
                if need_w {
                    let gw = Tensor::from_storage_buffer(gw_buf, tw.shape().clone(), tw.dtype());
                    self.accumulate_grad(grad_env, *weight, gw)?;
                }
                if need_b {
                    let gb = Tensor::from_storage_buffer(
                        gb_buf,
                        runtime_shapes[*bias].clone(),
                        tw.dtype(),
                    );
                    self.accumulate_grad(grad_env, *bias, gb)?;
                }
                Ok(true)
            }

            IrOp::Softmax { x, dim } => {
                if !self.val_needs_grad[*x] {
                    return Ok(true);
                }
                let y = get_env(fwd_env, fwd_id)?;
                let d = y.shape().resolve_dim(*dim)?;
                let gy = run_binary_op(BinaryOp::Mul, grad_out, y)?;
                let (dot_shape, dot_buf) =
                    gy.with_view(|v| fire_backend::run_reduce(ReduceOp::Sum, v, d, true))?;
                let dot = Tensor::from_storage_buffer(dot_buf, dot_shape, y.dtype());
                let diff = run_binary_op(BinaryOp::Sub, grad_out, &dot)?;
                let gx = run_binary_op(BinaryOp::Mul, y, &diff)?;
                self.accumulate_grad(grad_env, *x, gx)?;
                Ok(true)
            }

            IrOp::Reshape { input, .. } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let gx = grad_out.reshape(runtime_shapes[*input].dims())?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Transpose { input, dim0, dim1 } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let gx = grad_out.transpose(*dim0, *dim1)?;
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Reduce {
                op,
                input,
                dims,
                keepdim,
            } => {
                if !self.val_needs_grad[*input] {
                    return Ok(true);
                }
                let in_shape = &runtime_shapes[*input];
                let (_, resolved) = infer_reduce_shape(in_shape, dims, *keepdim, *op)?;
                let g_restored = restore_reduced_shape(grad_out, in_shape, &resolved, *keepdim)?;
                let gx = match op {
                    ReduceOp::Sum => g_restored.expand(in_shape.dims())?.contiguous()?,
                    ReduceOp::Mean => {
                        let count: usize = resolved
                            .iter()
                            .map(|&d| in_shape.dims()[d])
                            .fold(1usize, usize::saturating_mul);
                        if count == 0 {
                            Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device())?
                        } else {
                            let expanded = g_restored.expand(in_shape.dims())?;
                            let scale = scalar_const_like(1.0 / count as f64, &expanded)?;
                            run_binary_op(BinaryOp::Mul, &expanded, &scale)?
                        }
                    }
                    ReduceOp::Var => {
                        let tx = get_env(fwd_env, *input)?;
                        let count: usize = resolved
                            .iter()
                            .map(|&d| in_shape.dims()[d])
                            .fold(1usize, usize::saturating_mul);
                        if count == 0 {
                            Tensor::zeros(in_shape.dims(), tx.dtype(), tx.device())?
                        } else {
                            let (m_shape, m_buf) = if dims.is_empty() {
                                tx.with_view(|vx| {
                                    fire_backend::run_reduce_dims(ReduceOp::Mean, vx, &[], true)
                                })?
                            } else {
                                tx.with_view(|vx| {
                                    fire_backend::run_reduce_dims(
                                        ReduceOp::Mean,
                                        vx,
                                        &resolved,
                                        true,
                                    )
                                })?
                            };
                            let mean = Tensor::from_storage_buffer(m_buf, m_shape, tx.dtype());
                            let centered = run_binary_op(BinaryOp::Sub, tx, &mean)?;
                            let scaled_g = run_binary_op(BinaryOp::Mul, &g_restored, &centered)?;
                            let factor = scalar_const_like(2.0 / count as f64, tx)?;
                            run_binary_op(BinaryOp::Mul, &scaled_g, &factor)?
                        }
                    }
                    ReduceOp::Max => {
                        let tx = get_env(fwd_env, *input)?;
                        let ty = get_env(fwd_env, fwd_id)?;
                        extrema_reduce_backward(
                            tx,
                            ty,
                            grad_out,
                            in_shape,
                            dims.is_empty(),
                            &resolved,
                            *keepdim,
                        )?
                    }
                };
                self.accumulate_grad(grad_env, *input, gx)?;
                Ok(true)
            }

            IrOp::Embedding { weight, indices } => {
                if !self.val_needs_grad[*weight] {
                    return Ok(true);
                }
                let w_shape = &runtime_shapes[*weight];
                if w_shape.rank() != 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Embedding weight must be 2D [V, D], got {w_shape}"
                    )));
                }
                let (vocab_size, embed_dim) = (w_shape.dims()[0], w_shape.dims()[1]);
                let ti = coerce_indices_to_i32(get_env(fwd_env, *indices)?, "embedding_backward")?;
                let gw_buf = with_tensor_views(&[grad_out, &ti], |vs| {
                    fire_backend::run_embedding_backward(vs[0], vs[1], vocab_size, embed_dim)
                })?;
                let gw = Tensor::from_storage_buffer(gw_buf, w_shape.clone(), grad_out.dtype());
                self.accumulate_grad(grad_env, *weight, gw)?;
                Ok(true)
            }

            IrOp::Sdpa {
                q,
                k,
                v,
                is_causal,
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
                let tout = get_env(fwd_env, fwd_id)?;
                let tlse = aux_saved.ok_or_else(|| {
                    FireError::BackendError("Missing saved LSE tensor for SDPA backward".into())
                })?;
                let opts = SdpaOpts {
                    is_causal: *is_causal,
                    enable_gqa: *enable_gqa,
                    window_size: None,
                    scale: None,
                };
                let (dq_buf, dk_buf, dv_buf) =
                    with_tensor_views(&[grad_out, tq, tk, tv, tout, tlse], |vs| {
                        fire_backend::run_sdpa_ext_backward(
                            vs[0], vs[1], vs[2], vs[3], vs[4], vs[5], opts,
                        )
                    })?;
                if need_q {
                    let dq = Tensor::from_storage_buffer(dq_buf, tq.shape().clone(), tq.dtype());
                    self.accumulate_grad(grad_env, *q, dq)?;
                }
                if need_k {
                    let dk = Tensor::from_storage_buffer(dk_buf, tk.shape().clone(), tk.dtype());
                    self.accumulate_grad(grad_env, *k, dk)?;
                }
                if need_v {
                    let dv = Tensor::from_storage_buffer(dv_buf, tv.shape().clone(), tv.dtype());
                    self.accumulate_grad(grad_env, *v, dv)?;
                }
                Ok(true)
            }

            IrOp::CrossEntropy { logits, targets } => {
                if !self.val_needs_grad[*logits] {
                    return Ok(true);
                }
                let tl = get_env(fwd_env, *logits)?;
                let tt = coerce_indices_to_i32(get_env(fwd_env, *targets)?, "cross_entropy_bwd")?;
                let gl_buf = with_tensor_views(&[grad_out, tl, &tt], |vs| {
                    fire_backend::run_cross_entropy_ext_backward(
                        vs[0],
                        vs[1],
                        vs[2],
                        CrossEntropyOpts::default(),
                    )
                })?;
                let gl = Tensor::from_storage_buffer(gl_buf, tl.shape().clone(), tl.dtype());
                self.accumulate_grad(grad_env, *logits, gl)?;
                Ok(true)
            }

            _ => Ok(false),
        }
    }
}

pub(super) fn reduce_sum_axes(t: &Tensor, axes: &[usize]) -> FireResult<Tensor> {
    if axes.is_empty() {
        return Ok(t.clone());
    }
    let (out_shape, buf) = if axes.len() == 1 {
        t.with_view(|vt| fire_backend::run_reduce(ReduceOp::Sum, vt, axes[0], false))?
    } else {
        t.with_view(|vt| fire_backend::run_reduce_dims(ReduceOp::Sum, vt, axes, false))?
    };
    Ok(Tensor::from_storage_buffer(buf, out_shape, t.dtype()))
}

/// 100% device-native reverse-mode VJP for all 32 `UnaryOp` variants (zero CPU fallback on iGPU).
fn unary_backward(op: UnaryOp, grad_out: &Tensor, saved: Option<&Tensor>) -> FireResult<Tensor> {
    let req = || {
        saved.ok_or_else(|| {
            FireError::BackendError(format!("Missing saved tensor for {op:?} backward"))
        })
    };

    match op {
        UnaryOp::Neg => run_unary_op(UnaryOp::Neg, grad_out),
        UnaryOp::Exp => run_binary_op(BinaryOp::Mul, grad_out, req()?),
        UnaryOp::Log => run_binary_op(BinaryOp::Div, grad_out, req()?),
        UnaryOp::Sqrt => {
            let y = req()?;
            let two = scalar_const_like(2.0, y)?;
            let denom = run_binary_op(BinaryOp::Mul, y, &two)?;
            run_binary_op(BinaryOp::Div, grad_out, &denom)
        }
        UnaryOp::Rsqrt => {
            let y = req()?;
            let y2 = run_unary_op(UnaryOp::Square, y)?;
            let y3 = run_binary_op(BinaryOp::Mul, &y2, y)?;
            let neg_half = scalar_const_like(-0.5, y)?;
            let scaled = run_binary_op(BinaryOp::Mul, &y3, &neg_half)?;
            run_binary_op(BinaryOp::Mul, grad_out, &scaled)
        }
        UnaryOp::Tanh => {
            let y = req()?;
            let one = scalar_const_like(1.0, y)?;
            let y2 = run_unary_op(UnaryOp::Square, y)?;
            let deriv = run_binary_op(BinaryOp::Sub, &one, &y2)?;
            run_binary_op(BinaryOp::Mul, grad_out, &deriv)
        }
        UnaryOp::Sigmoid => {
            let y = req()?;
            let one = scalar_const_like(1.0, y)?;
            let one_minus_y = run_binary_op(BinaryOp::Sub, &one, y)?;
            let deriv = run_binary_op(BinaryOp::Mul, y, &one_minus_y)?;
            run_binary_op(BinaryOp::Mul, grad_out, &deriv)
        }
        UnaryOp::Silu => {
            let x = req()?;
            let s = run_unary_op(UnaryOp::Sigmoid, x)?;
            let one = scalar_const_like(1.0, x)?;
            let one_minus_s = run_binary_op(BinaryOp::Sub, &one, &s)?;
            let x_oms = run_binary_op(BinaryOp::Mul, x, &one_minus_s)?;
            let inner = run_binary_op(BinaryOp::Add, &one, &x_oms)?;
            let deriv = run_binary_op(BinaryOp::Mul, &s, &inner)?;
            run_binary_op(BinaryOp::Mul, grad_out, &deriv)
        }
        UnaryOp::Relu | UnaryOp::Abs | UnaryOp::Gelu => {
            // Exact device-native unary backward (handles F16 subnormals, ±Inf, and NaN with 0 host fallback).
            let x = req()?;
            let buf = with_tensor_views(&[grad_out, x], |vs| {
                fire_backend::run_unary_backward(op, vs[0], vs[1])
            })?;
            Ok(Tensor::from_storage_buffer(
                buf,
                x.shape().clone(),
                x.dtype(),
            ))
        }
        UnaryOp::Sin => {
            let x = req()?;
            let c = run_unary_op(UnaryOp::Cos, x)?;
            run_binary_op(BinaryOp::Mul, grad_out, &c)
        }
        UnaryOp::Cos => {
            let x = req()?;
            let s = run_unary_op(UnaryOp::Sin, x)?;
            let prod = run_binary_op(BinaryOp::Mul, grad_out, &s)?;
            run_unary_op(UnaryOp::Neg, &prod)
        }
        UnaryOp::Square => {
            let x = req()?;
            let two = scalar_const_like(2.0, x)?;
            let two_x = run_binary_op(BinaryOp::Mul, &two, x)?;
            run_binary_op(BinaryOp::Mul, grad_out, &two_x)
        }
        UnaryOp::Reciprocal => {
            let y = req()?;
            let neg_y2 = run_unary_op(UnaryOp::Neg, &run_unary_op(UnaryOp::Square, y)?)?;
            run_binary_op(BinaryOp::Mul, grad_out, &neg_y2)
        }
        UnaryOp::Asin
        | UnaryOp::Acos
        | UnaryOp::Atan
        | UnaryOp::Sinh
        | UnaryOp::Cosh
        | UnaryOp::Erf
        | UnaryOp::Erfc
        | UnaryOp::Expm1
        | UnaryOp::Log1p
        | UnaryOp::Acosh
        | UnaryOp::Asinh
        | UnaryOp::Atanh => {
            let x = req()?;
            let buf = with_tensor_views(&[grad_out, x], |vs| {
                fire_backend::run_unary_backward_hp(op, vs[0], vs[1])
            })?;
            Ok(Tensor::from_storage_buffer(
                buf,
                x.shape().clone(),
                x.dtype(),
            ))
        }
        UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => {
            Tensor::zeros(grad_out.dims(), grad_out.dtype(), grad_out.device())
        }
    }
}

/// 100% device-native reverse-mode VJP for all 6 `BinaryOp` variants with broadcast reduction.
#[allow(clippy::too_many_arguments)]
fn binary_backward(
    op: BinaryOp,
    grad_out: &Tensor,
    a: Option<&Tensor>,
    b: Option<&Tensor>,
    shape_a: &Shape,
    shape_b: &Shape,
    need_a: bool,
    need_b: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>)> {
    let req_a =
        || a.ok_or_else(|| FireError::BackendError(format!("Missing LHS for {op:?} backward")));
    let req_b =
        || b.ok_or_else(|| FireError::BackendError(format!("Missing RHS for {op:?} backward")));

    match op {
        BinaryOp::Add => {
            let ga = need_a
                .then(|| reduce_grad_to_shape(grad_out, shape_a))
                .transpose()?;
            let gb = need_b
                .then(|| reduce_grad_to_shape(grad_out, shape_b))
                .transpose()?;
            Ok((ga, gb))
        }
        BinaryOp::Sub => {
            let ga = need_a
                .then(|| reduce_grad_to_shape(grad_out, shape_a))
                .transpose()?;
            let gb = if need_b {
                let neg_g = run_unary_op(UnaryOp::Neg, grad_out)?;
                Some(reduce_grad_to_shape(&neg_g, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Mul => {
            let ga = if need_a {
                let raw = run_binary_op(BinaryOp::Mul, grad_out, req_b()?)?;
                Some(reduce_grad_to_shape(&raw, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let raw = run_binary_op(BinaryOp::Mul, grad_out, req_a()?)?;
                Some(reduce_grad_to_shape(&raw, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Div => {
            let ga = if need_a {
                let raw = run_binary_op(BinaryOp::Div, grad_out, req_b()?)?;
                Some(reduce_grad_to_shape(&raw, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let ta = req_a()?;
                let tb = req_b()?;
                let tb_prom = if tb.dtype() == grad_out.dtype() {
                    tb.clone()
                } else {
                    tb.to_dtype(grad_out.dtype())?
                };
                let b_sq = run_unary_op(UnaryOp::Square, &tb_prom)?;
                let num = run_unary_op(UnaryOp::Neg, &run_binary_op(BinaryOp::Mul, grad_out, ta)?)?;
                let raw = run_binary_op(BinaryOp::Div, &num, &b_sq)?;
                Some(reduce_grad_to_shape(&raw, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        BinaryOp::Maximum | BinaryOp::Minimum => {
            if !need_a && !need_b {
                return Ok((None, None));
            }
            let ta_raw = req_a()?;
            let tb_raw = req_b()?;
            let dt = grad_out.dtype();
            let ta = if ta_raw.dtype() == dt {
                ta_raw.clone()
            } else {
                ta_raw.to_dtype(dt)?
            };
            let tb = if tb_raw.dtype() == dt {
                tb_raw.clone()
            } else {
                tb_raw.to_dtype(dt)?
            };
            let zeros = scalar_const_like(0.0, grad_out)?;
            let half = scalar_const_like(0.5, grad_out)?;
            let half_g = run_binary_op(BinaryOp::Mul, grad_out, &half)?;
            let eq_ab = ta.eq_tensor(&tb)?;
            let tie_or_zero = Tensor::where_cond(&eq_ab, &half_g, &zeros)?;
            let ga = if need_a {
                let a_wins = if matches!(op, BinaryOp::Maximum) {
                    ta.gt_tensor(&tb)?
                } else {
                    ta.lt_tensor(&tb)?
                };
                let raw = Tensor::where_cond(&a_wins, grad_out, &tie_or_zero)?;
                Some(reduce_grad_to_shape(&raw, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let b_wins = if matches!(op, BinaryOp::Maximum) {
                    ta.lt_tensor(&tb)?
                } else {
                    ta.gt_tensor(&tb)?
                };
                let raw = Tensor::where_cond(&b_wins, grad_out, &tie_or_zero)?;
                Some(reduce_grad_to_shape(&raw, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
    }
}

/// 100% device-native reverse-mode VJP for general 1D..N-D broadcasting `matmul`.
fn matmul_backward(
    grad_out: &Tensor,
    a: Option<&Tensor>,
    b: Option<&Tensor>,
    shape_a: &Shape,
    shape_b: &Shape,
    need_a: bool,
    need_b: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>)> {
    let ra = shape_a.rank();
    let rb = shape_b.rank();
    let req_a = || {
        a.ok_or_else(|| FireError::BackendError("Missing LHS tensor for Matmul backward".into()))
    };
    let req_b = || {
        b.ok_or_else(|| FireError::BackendError("Missing RHS tensor for Matmul backward".into()))
    };

    match (ra, rb) {
        (1, 1) => {
            let ga = if need_a {
                Some(run_binary_op(BinaryOp::Mul, grad_out, req_b()?)?)
            } else {
                None
            };
            let gb = if need_b {
                Some(run_binary_op(BinaryOp::Mul, grad_out, req_a()?)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        (1, _) => {
            let g_unsq = grad_out.unsqueeze(-2)?;
            let ga = if need_a {
                let bt = req_b()?.transpose(-2, -1)?;
                let full = run_matmul_any(&g_unsq, &bt)?.squeeze_dim(-2)?;
                Some(reduce_grad_to_shape(&full, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let a_col = req_a()?.unsqueeze(-1)?;
                let full = run_matmul_any(&a_col, &g_unsq)?;
                Some(reduce_grad_to_shape(&full, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        (_, 1) => {
            let g_unsq = grad_out.unsqueeze(-1)?;
            let ga = if need_a {
                let b_row = req_b()?.unsqueeze(0)?;
                let full = run_matmul_any(&g_unsq, &b_row)?;
                Some(reduce_grad_to_shape(&full, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let at = req_a()?.transpose(-2, -1)?;
                let full = run_matmul_any(&at, &g_unsq)?.squeeze_dim(-1)?;
                Some(reduce_grad_to_shape(&full, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
        _ => {
            let ga = if need_a {
                let bt = req_b()?.transpose(-2, -1)?;
                let full = run_matmul_any(grad_out, &bt)?;
                Some(reduce_grad_to_shape(&full, shape_a)?)
            } else {
                None
            };
            let gb = if need_b {
                let at = req_a()?.transpose(-2, -1)?;
                let full = run_matmul_any(&at, grad_out)?;
                Some(reduce_grad_to_shape(&full, shape_b)?)
            } else {
                None
            };
            Ok((ga, gb))
        }
    }
}

/// Resolves `usize` reduction axes into a sorted, deduplicated axis list.
///
/// An empty `dims` slice represents global reduction over all axes `0..in_shape.rank()`.
pub(super) fn resolve_usize_reduce_dims(
    in_shape: &Shape,
    dims: &[usize],
    op: &str,
) -> FireResult<Vec<usize>> {
    let rank = in_shape.rank();
    if dims.is_empty() {
        return Ok((0..rank).collect());
    }
    if rank == 0 {
        if dims.len() == 1 && dims[0] == 0 {
            return Ok(Vec::new());
        }
        return Err(FireError::InvalidArgument(format!(
            "{op}: reduction dims {dims:?} invalid for 0-D shape {in_shape}"
        )));
    }
    let mut resolved = Vec::with_capacity(dims.len());
    for &d in dims {
        if d >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{op}: reduction dim {d} out of range for shape {in_shape}"
            )));
        }
        if resolved.contains(&d) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: duplicate reduction dim {d} for shape {in_shape}"
            )));
        }
        resolved.push(d);
    }
    resolved.sort_unstable();
    Ok(resolved)
}

/// Device-native even tie-splitting reverse-mode VJP shared by `Reduce(Max)`, `Amax`, and `Amin`,
/// aligned with PyTorch 2.14.1 `value_selecting_reduction_backward` (`g_exp * mask / counts`).
pub(super) fn extrema_reduce_backward(
    tx: &Tensor,
    ty: &Tensor,
    grad_out: &Tensor,
    in_shape: &Shape,
    is_global: bool,
    resolved: &[usize],
    keepdim: bool,
) -> FireResult<Tensor> {
    if in_shape.numel() == 0 || grad_out.device() == Device::Meta {
        return Tensor::zeros(in_shape.dims(), grad_out.dtype(), grad_out.device());
    }
    if in_shape.rank() == 0 {
        return grad_out.reshape(&[]);
    }
    let g_restored = restore_reduced_shape(grad_out, in_shape, resolved, keepdim)?;
    let y_restored = restore_reduced_shape(ty, in_shape, resolved, keepdim)?;
    let mask = tx.eq_tensor(&y_restored)?.to_dtype(tx.dtype())?;
    let norm_dims: Vec<isize> = if is_global {
        Vec::new()
    } else {
        resolved
            .iter()
            .map(|&d| dim_usize_to_isize(d, "extrema_reduce_backward"))
            .collect::<FireResult<_>>()?
    };
    let counts = mask.sum_dims(&norm_dims, true)?;
    let g_exp = g_restored.expand(in_shape.dims())?;
    g_exp.mul(&mask)?.div(&counts)
}

/// Restores singleton dimensions of size `1` at every reduced axis when `keepdim == false`.
pub(super) fn restore_reduced_shape(
    t: &Tensor,
    in_shape: &Shape,
    resolved_dims: &[usize],
    keepdim: bool,
) -> FireResult<Tensor> {
    if keepdim {
        return Ok(t.clone());
    }
    let mut unsqueezed = Vec::with_capacity(in_shape.rank());
    for (axis, &sz) in in_shape.dims().iter().enumerate() {
        if resolved_dims.binary_search(&axis).is_ok() {
            unsqueezed.push(1);
        } else {
            unsqueezed.push(sz);
        }
    }
    t.reshape(&unsqueezed)
}

/// Reduces a broadcasted gradient tensor back to `target_shape` in a single native reduction call.
pub(super) fn reduce_grad_to_shape(grad: &Tensor, target_shape: &Shape) -> FireResult<Tensor> {
    if grad.shape() == target_shape {
        return Ok(grad.clone());
    }
    if grad.numel() == 0 {
        return Tensor::zeros(target_shape.dims(), grad.dtype(), grad.device());
    }
    let grad_rank = grad.rank();
    let target_dims = target_shape.dims();
    let target_rank = target_dims.len();
    if grad_rank < target_rank {
        return Err(FireError::ShapeMismatch(format!(
            "Cannot reduce gradient shape {} to higher-rank target {}",
            grad.shape(),
            target_shape
        )));
    }
    if target_rank == 0 {
        let (out_shape, buf) =
            grad.with_view(|vg| fire_backend::run_reduce_dims(ReduceOp::Sum, vg, &[], false))?;
        return Ok(Tensor::from_storage_buffer(buf, out_shape, grad.dtype()));
    }

    let leading = grad_rank - target_rank;
    let mut reduce_axes: Vec<usize> = (0..leading).collect();
    for (i, &target_sz) in target_dims.iter().enumerate() {
        let cur_sz = grad.dims()[leading + i];
        if target_sz == 1 && cur_sz != 1 {
            reduce_axes.push(leading + i);
        } else if target_sz != cur_sz {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot reduce gradient shape {} to target {}",
                grad.shape(),
                target_shape
            )));
        }
    }

    let reduced = if reduce_axes.is_empty() {
        grad.clone()
    } else if reduce_axes.len() == 1 {
        let d = reduce_axes[0];
        let (out_shape, buf) =
            grad.with_view(|vg| fire_backend::run_reduce(ReduceOp::Sum, vg, d, false))?;
        Tensor::from_storage_buffer(buf, out_shape, grad.dtype())
    } else {
        let (out_shape, buf) = grad.with_view(|vg| {
            fire_backend::run_reduce_dims(ReduceOp::Sum, vg, &reduce_axes, false)
        })?;
        Tensor::from_storage_buffer(buf, out_shape, grad.dtype())
    };
    if reduced.shape() == target_shape {
        Ok(reduced)
    } else {
        reduced.reshape(target_dims)
    }
}
