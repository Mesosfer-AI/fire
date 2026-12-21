//! Reverse-mode AOT backward rules for grouped/scaled MoE matmul, RoPE,
//! chunked fused linear cross-entropy, and flexible attention score-modification modes.

use fire_backend::cpu::longtail_ops::{grouped_mm_dbias_shape, GroupedMmMode};
use fire_backend::{BinaryOp, CrossEntropyOpts, ReduceOp, ReductionMode, SdpaOpts, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::bwd_core_math_norm::reduce_grad_to_shape;
use super::schedule_liveness::CompiledTrainingGraph;
use crate::executor::{
    cast_if_needed, get_env, run_binary_op, run_matmul_any, run_unary_op, scalar_const_like,
    with_tensor_views,
};
use crate::ir::{norm_acc_dtype, IrOp, ValueId};
use crate::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};

impl CompiledTrainingGraph {
    pub(super) fn bwd_attn_moe_ext(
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

pub(super) fn build_alibi_bias(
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

pub(super) fn build_causal_additive_mask(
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

pub(super) fn upload_f64_slice(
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
