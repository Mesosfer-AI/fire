use fire_backend::UnaryOp;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, Shape};

use super::compile_training_graph;
use crate::executor::{build_pad_axis_indices, CompiledGraph};
use crate::ir::{GraphBuilder, IrPadMode, SymDim};
use crate::liveness::{plan_joint_memory, plan_memory};
use crate::trace::{trace_fn, trace_fn_sym};

pub(super) fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w}, diff {}",
            (g - w).abs()
        );
    }
}

#[test]
fn compiled_joint_bwd_matches_eager_autograd_and_fuses_epilogue() {
    let x = Tensor::deterministic_sin(&[3, 4], 330.0, 0.7, Device::Cpu).unwrap();
    let w1 = Tensor::deterministic_sin(&[6, 4], 331.0, 0.5, Device::Cpu).unwrap();
    let b1 = Tensor::deterministic_sin(&[6], 332.0, 0.2, Device::Cpu).unwrap();
    let w2 = Tensor::deterministic_sin(&[5, 6], 333.0, 0.5, Device::Cpu).unwrap();
    let targets = Tensor::from_i32(&[1, 4, 2], &[3], Device::Cpu).unwrap();

    // Eager reference.
    let ex = x.with_requires_grad(true);
    let ew1 = w1.with_requires_grad(true);
    let eb1 = b1.with_requires_grad(true);
    let ew2 = w2.with_requires_grad(true);
    let eh = ex
        .matmul(&ew1.transpose(0, 1).unwrap())
        .unwrap()
        .add(&eb1)
        .unwrap()
        .silu()
        .unwrap();
    let elogits = eh.matmul(&ew2.transpose(0, 1).unwrap()).unwrap();
    let eloss = elogits.cross_entropy(&targets).unwrap();
    eloss.backward().unwrap();

    // Traced + AOT compiled training graph.
    let ir = trace_fn(&[&x, &w1, &b1, &w2, &targets], |ins| {
        let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
        let logits = h.linear(&ins[3], None)?;
        let loss = logits.cross_entropy(&ins[4])?;
        Ok(vec![loss])
    })
    .unwrap();

    let compiled = compile_training_graph(ir, vec![0, 1, 2, 3]).unwrap();
    let rep = compiled.report();
    assert!(
        rep.fused_ops >= 1,
        "expected MatmulEpilogue fusion: {rep:?}"
    );
    assert!(rep.bwd_nodes >= 4, "expected lowered bwd nodes: {rep:?}");
    assert!(rep.peak_planned_bytes <= rep.naive_bytes);

    let (loss, grads, _) = compiled.run_step(&[&x, &w1, &b1, &w2, &targets]).unwrap();
    assert_eq!(grads.len(), 5);
    assert!(grads[4].is_none());

    assert_close(
        "loss",
        &[loss.item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "grad_x",
        &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ex.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "grad_w1",
        &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &ew1.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "grad_b1",
        &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
        &eb1.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "grad_w2",
        &grads[3].as_ref().unwrap().to_f32_vec().unwrap(),
        &ew2.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
}

#[test]
fn symbolic_dynamic_rebind_and_multi_output_liveness() {
    let x_ex = Tensor::deterministic_sin(&[2, 4], 1.0, 0.5, Device::Cpu).unwrap();
    let w = Tensor::deterministic_sin(&[6, 4], 2.0, 0.5, Device::Cpu).unwrap();
    let b = Tensor::deterministic_sin(&[6], 3.0, 0.2, Device::Cpu).unwrap();

    let sym_b = vec![SymDim::Symbolic("B".into()), SymDim::Static(4)];
    let ir = trace_fn_sym(&[(&x_ex, Some(&sym_b)), (&w, None), (&b, None)], |ins| {
        let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
        let s = h.sum_dims(&[-1], false)?;
        Ok(vec![h, s])
    })
    .unwrap();

    let plan = plan_memory(&ir);
    assert!(plan.stats.num_allocated_slots <= plan.stats.num_ssa_intermediates);
    let joint = plan_joint_memory(&ir, &[ir.output()], 2);
    assert!(joint.planned_peak_bytes <= joint.unplanned_bytes);

    let compiled = CompiledGraph::compile(ir, Device::Cpu).unwrap();
    assert!(compiled.report().fused_groups >= 1);

    // Rebind B from 2 -> 5 without recompiling.
    let x_b5 = Tensor::deterministic_sin(&[5, 4], 4.0, 0.5, Device::Cpu).unwrap();
    let outs = compiled.run_dynamic(&[&x_b5, &w, &b]).unwrap();
    assert_eq!(outs.len(), 2);
    assert_eq!(outs[0].dims(), &[5, 6]);
    assert_eq!(outs[1].dims(), &[5]);

    let expected_h = x_b5
        .matmul(&w.transpose(0, 1).unwrap())
        .unwrap()
        .add(&b)
        .unwrap()
        .silu()
        .unwrap();
    let expected_s = expected_h.sum_dim(-1, false).unwrap();
    assert_close(
        "dynamic_h",
        &outs[0].to_f32_vec().unwrap(),
        &expected_h.to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "dynamic_s",
        &outs[1].to_f32_vec().unwrap(),
        &expected_s.to_f32_vec().unwrap(),
        1e-5,
    );

    // Static dimension mismatch (4 -> 5) must be rejected.
    let bad_x = Tensor::zeros(&[5, 5], DType::F32, Device::Cpu).unwrap();
    assert_eq!(
        compiled
            .run_dynamic(&[&bad_x, &w, &b])
            .unwrap_err()
            .error_code(),
        "SHAPE_MISMATCH"
    );
}

#[test]
fn fused_chain_norm_and_embedding_aot_backward_parity() {
    let w_emb = Tensor::deterministic_sin(&[8, 4], 10.0, 0.5, Device::Cpu).unwrap();
    let idx = Tensor::from_i32(&[1, 3, 1], &[3], Device::Cpu).unwrap();
    let scale = Tensor::deterministic_sin(&[3, 4], 11.0, 0.6, Device::Cpu).unwrap();
    let ln_w = Tensor::deterministic_sin(&[4], 12.0, 0.8, Device::Cpu).unwrap();
    let ln_b = Tensor::deterministic_sin(&[4], 13.0, 0.2, Device::Cpu).unwrap();

    let ew = w_emb.with_requires_grad(true);
    let es = scale.with_requires_grad(true);
    let elnw = ln_w.with_requires_grad(true);
    let elnb = ln_b.with_requires_grad(true);

    let e_out = ew
        .embedding(&idx)
        .unwrap()
        .mul(&es)
        .unwrap()
        .gelu()
        .unwrap()
        .layer_norm(&elnw, &elnb, 1e-5)
        .unwrap()
        .softmax(-1)
        .unwrap()
        .mul(&es)
        .unwrap()
        .sum_dim(0, false)
        .unwrap()
        .sum_dim(0, false)
        .unwrap();
    e_out.backward().unwrap();

    let ir = trace_fn(&[&w_emb, &idx, &scale, &ln_w, &ln_b], |ins| {
        let e = ins[0].embedding(&ins[1])?;
        let h = e.mul(&ins[2])?.gelu()?;
        let n = h.layer_norm(&ins[3], &ins[4], 1e-5)?;
        let p = n.softmax(-1)?.mul(&ins[2])?;
        let loss = p.sum_dims(&[], false)?;
        Ok(vec![loss])
    })
    .unwrap();

    let compiled = compile_training_graph(ir, vec![0, 2, 3, 4]).unwrap();
    assert!(compiled.report().fused_ops >= 1);
    let (loss, grads, _) = compiled
        .run_step(&[&w_emb, &idx, &scale, &ln_w, &ln_b])
        .unwrap();

    assert_close(
        "loss",
        &[loss.item_f32().unwrap()],
        &[e_out.item_f32().unwrap()],
        1e-4,
    );
    assert_close(
        "grad_emb",
        &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ew.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "grad_scale",
        &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
        &es.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "grad_ln_w",
        &grads[3].as_ref().unwrap().to_f32_vec().unwrap(),
        &elnw.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "grad_ln_b",
        &grads[4].as_ref().unwrap().to_f32_vec().unwrap(),
        &elnb.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );

    // Verify GraphBuilder direct construction backward-compatibility (`build` alias).
    let mut gb = GraphBuilder::new();
    let gx = gb.input(Shape::new(&[2, 4]), DType::F32);
    let gy = gb.unary(UnaryOp::Relu, gx);
    let built = gb.build(gy).unwrap();
    assert_eq!(built.outputs(), &[gy]);
}

#[allow(clippy::too_many_arguments)]
fn eager_batch_norm2d(
    x: &Tensor,
    w: Option<&Tensor>,
    b: Option<&Tensor>,
    rm: Option<&Tensor>,
    rv: Option<&Tensor>,
    training: bool,
    momentum: f32,
    eps: f32,
) -> Tensor {
    let (n, c, h, wd) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let m = n * h * wd;
    let eps_t = Tensor::full(&[1], eps, x.device()).unwrap();
    let (mean_4d, invstd_4d) = if training {
        let x_ch = x.permute(&[1, 0, 2, 3]).unwrap().reshape(&[c, m]).unwrap();
        let mean_c = x_ch.mean_dim(1, false).unwrap();
        let centered = x_ch.sub(&mean_c.unsqueeze(1).unwrap()).unwrap();
        let var_c = centered.mul(&centered).unwrap().mean_dim(1, false).unwrap();
        no_grad(|| {
            let mom = Tensor::full(&[1], momentum, x.device()).unwrap();
            let keep = Tensor::full(&[1], 1.0 - momentum, x.device()).unwrap();
            if let Some(rm_t) = rm {
                let next = rm_t
                    .detach()
                    .mul(&keep)
                    .unwrap()
                    .add(&mean_c.detach().mul(&mom).unwrap())
                    .unwrap();
                rm_t.copy_(&next).unwrap();
            }
            if let Some(rv_t) = rv {
                let bessel = Tensor::full(&[1], m as f32 / (m - 1) as f32, x.device()).unwrap();
                let unb = var_c.detach().mul(&bessel).unwrap();
                let next = rv_t
                    .detach()
                    .mul(&keep)
                    .unwrap()
                    .add(&unb.mul(&mom).unwrap())
                    .unwrap();
                rv_t.copy_(&next).unwrap();
            }
        });
        let invstd_c = var_c.add(&eps_t).unwrap().rsqrt().unwrap();
        (
            mean_c.reshape(&[1, c, 1, 1]).unwrap(),
            invstd_c.reshape(&[1, c, 1, 1]).unwrap(),
        )
    } else {
        let rm_t = rm.unwrap().detach();
        let rv_t = rv.unwrap().detach();
        (
            rm_t.reshape(&[1, c, 1, 1]).unwrap(),
            rv_t.add(&eps_t)
                .unwrap()
                .rsqrt()
                .unwrap()
                .reshape(&[1, c, 1, 1])
                .unwrap(),
        )
    };
    let mut out = x.sub(&mean_4d).unwrap().mul(&invstd_4d).unwrap();
    if let Some(wt) = w {
        out = out.mul(&wt.reshape(&[1, c, 1, 1]).unwrap()).unwrap();
    }
    if let Some(bi) = b {
        out = out.add(&bi.reshape(&[1, c, 1, 1]).unwrap()).unwrap();
    }
    out
}

fn eager_leaky_relu(x: &Tensor, negative_slope: f64) -> Tensor {
    let pos = x.gt_scalar(0.0).unwrap();
    let slope = Tensor::full_with_dtype(&[1], negative_slope, x.dtype(), x.device()).unwrap();
    let neg_part = x.mul(&slope).unwrap();
    Tensor::where_cond(&pos, x, &neg_part).unwrap()
}

pub(super) fn eager_softplus(x: &Tensor, beta: f64, threshold: f64) -> Tensor {
    let beta_t = Tensor::full_with_dtype(&[1], beta, x.dtype(), x.device()).unwrap();
    let bx = x.mul(&beta_t).unwrap();
    let above = bx.gt_scalar(threshold).unwrap();
    let zero = Tensor::full_with_dtype(&[1], 0.0, x.dtype(), x.device()).unwrap();
    let safe_bx = Tensor::where_cond(&above, &zero, &bx).unwrap();
    let sp = safe_bx
        .exp()
        .unwrap()
        .log1p()
        .unwrap()
        .div(&beta_t)
        .unwrap();
    Tensor::where_cond(&above, x, &sp).unwrap()
}

fn eager_pad_reflect_2d(x: &Tensor, pad: &[isize]) -> Tensor {
    let rank = x.rank();
    let l_pad = pad.len() / 2;
    let mut cur = x.clone();
    for k in 0..l_pad {
        let left = pad[2 * k];
        let right = pad[2 * k + 1];
        if left == 0 && right == 0 {
            continue;
        }
        let axis = rank - 1 - k;
        let idxs =
            build_pad_axis_indices(cur.dims()[axis], left, right, IrPadMode::Reflect).unwrap();
        let idx_t = Tensor::from_i32(&idxs, &[idxs.len()], cur.device()).unwrap();
        cur = cur.index_select(axis as isize, &idx_t).unwrap();
    }
    cur
}

pub(super) fn eager_mse_loss(input: &Tensor, target: &Tensor) -> Tensor {
    let diff = input.sub(target).unwrap();
    diff.square().unwrap().mean_dims(&[], false).unwrap()
}

#[test]
fn cnn_conv2d_bn_leaky_relu_maxpool_clamp_mse_fwd_and_bwd_parity() {
    let x = Tensor::deterministic_sin(&[2, 3, 6, 6], 101.0, 0.8, Device::Cpu).unwrap();
    let w = Tensor::deterministic_sin(&[4, 3, 3, 3], 102.0, 0.4, Device::Cpu).unwrap();
    let b = Tensor::deterministic_sin(&[4], 103.0, 0.2, Device::Cpu).unwrap();
    let bn_w = Tensor::deterministic_sin(&[4], 104.0, 0.5, Device::Cpu)
        .unwrap()
        .add(&Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap())
        .unwrap();
    let bn_b = Tensor::deterministic_sin(&[4], 105.0, 0.2, Device::Cpu).unwrap();
    let target = Tensor::deterministic_sin(&[2, 4, 3, 3], 106.0, 0.5, Device::Cpu).unwrap();

    let rm_eager = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
    let rv_eager = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();
    let rm_fwd = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
    let rv_fwd = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();
    let rm_train = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
    let rv_train = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();

    // Eager forward + backward reference.
    let ex = x.with_requires_grad(true);
    let ew = w.with_requires_grad(true);
    let eb = b.with_requires_grad(true);
    let ebn_w = bn_w.with_requires_grad(true);
    let ebn_b = bn_b.with_requires_grad(true);

    let ec = ex
        .conv2d(&ew, Some(&eb), [1, 1], [1, 1], [1, 1], 1)
        .unwrap();
    let ebn = eager_batch_norm2d(
        &ec,
        Some(&ebn_w),
        Some(&ebn_b),
        Some(&rm_eager),
        Some(&rv_eager),
        true,
        0.1,
        1e-5,
    );
    let eact = eager_leaky_relu(&ebn, 0.2);
    let (epool, _) = eact.max_pool2d([2, 2], [2, 2], [0, 0]).unwrap();
    let eclamped = epool.clamp(Some(-1.25), Some(1.25)).unwrap();
    let eloss = eager_mse_loss(&eclamped, &target);
    eloss.backward().unwrap();

    // Traced IR graph.
    let ir = trace_fn(
        &[&x, &w, &b, &bn_w, &bn_b, &rm_train, &rv_train, &target],
        |ins| {
            let c = ins[0].conv2d(&ins[1], Some(&ins[2]), [1, 1], [1, 1], [1, 1], 1)?;
            let bn = c.batch_norm2d(
                Some(&ins[3]),
                Some(&ins[4]),
                Some(&ins[5]),
                Some(&ins[6]),
                true,
                0.1,
                1e-5,
            )?;
            let act = bn.leaky_relu(0.2)?;
            let pool = act.max_pool2d([2, 2], [2, 2], [0, 0])?;
            let clamped = pool.clamp(Some(-1.25), Some(1.25))?;
            let loss = clamped.mse_loss(&ins[7])?;
            Ok(vec![loss])
        },
    )
    .unwrap();

    // 1. CompiledGraph forward parity + liveness stats.
    let compiled_fwd = CompiledGraph::compile(ir.clone(), Device::Cpu).unwrap();
    assert!(
        compiled_fwd.report().memory_plan.planned_peak_bytes
            < compiled_fwd.report().memory_plan.unplanned_bytes
    );
    let fwd_loss = compiled_fwd
        .run(&[&x, &w, &b, &bn_w, &bn_b, &rm_fwd, &rv_fwd, &target])
        .unwrap();
    assert_close(
        "cnn_fwd_loss",
        &[fwd_loss.item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );

    // 2. CompiledTrainingGraph forward + backward parity.
    let compiled_train = compile_training_graph(ir, vec![0, 1, 2, 3, 4]).unwrap();
    assert!(compiled_train.report().bwd_nodes >= 6);
    assert!(compiled_train.report().peak_planned_bytes <= compiled_train.report().naive_bytes);
    let (loss, grads, _) = compiled_train
        .run_step(&[&x, &w, &b, &bn_w, &bn_b, &rm_train, &rv_train, &target])
        .unwrap();
    assert!(grads[5].is_none());
    assert!(grads[6].is_none());
    assert!(grads[7].is_none());

    assert_close(
        "cnn_train_loss",
        &[loss.item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "cnn_running_mean",
        &rm_train.to_f32_vec().unwrap(),
        &rm_eager.to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "cnn_running_var",
        &rv_train.to_f32_vec().unwrap(),
        &rv_eager.to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "cnn_grad_x",
        &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ex.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "cnn_grad_w",
        &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &ew.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "cnn_grad_b",
        &grads[2].as_ref().unwrap().to_f32_vec().unwrap(),
        &eb.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "cnn_grad_bn_w",
        &grads[3].as_ref().unwrap().to_f32_vec().unwrap(),
        &ebn_w.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "cnn_grad_bn_b",
        &grads[4].as_ref().unwrap().to_f32_vec().unwrap(),
        &ebn_b.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );

    // 3. BatchNorm2d eval mode (`training=false`) forward + backward parity.
    let ex_ev = x.with_requires_grad(true);
    let ew_ev = w.with_requires_grad(true);
    let ebn_w_ev = bn_w.with_requires_grad(true);
    let ebn_b_ev = bn_b.with_requires_grad(true);
    let ec_ev = ex_ev
        .conv2d(&ew_ev, None, [1, 1], [1, 1], [1, 1], 1)
        .unwrap();
    let ebn_ev = eager_batch_norm2d(
        &ec_ev,
        Some(&ebn_w_ev),
        Some(&ebn_b_ev),
        Some(&rm_eager),
        Some(&rv_eager),
        false,
        0.1,
        1e-5,
    );
    let eloss_ev = ebn_ev.mean_dims(&[], false).unwrap();
    eloss_ev.backward().unwrap();

    let ir_ev = trace_fn(&[&x, &w, &bn_w, &bn_b, &rm_eager, &rv_eager], |ins| {
        let c = ins[0].conv2d(&ins[1], None, [1, 1], [1, 1], [1, 1], 1)?;
        let bn = c.batch_norm2d(
            Some(&ins[2]),
            Some(&ins[3]),
            Some(&ins[4]),
            Some(&ins[5]),
            false,
            0.1,
            1e-5,
        )?;
        Ok(vec![bn.mean_dims(&[], false)?])
    })
    .unwrap();
    let compiled_ev = compile_training_graph(ir_ev, vec![0, 1, 2, 3]).unwrap();
    let (loss_ev, grads_ev, _) = compiled_ev
        .run_step(&[&x, &w, &bn_w, &bn_b, &rm_eager, &rv_eager])
        .unwrap();
    assert_close(
        "bn_eval_loss",
        &[loss_ev.item_f32().unwrap()],
        &[eloss_ev.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "bn_eval_grad_x",
        &grads_ev[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ex_ev.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "bn_eval_grad_bn_w",
        &grads_ev[2].as_ref().unwrap().to_f32_vec().unwrap(),
        &ebn_w_ev.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "bn_eval_grad_bn_b",
        &grads_ev[3].as_ref().unwrap().to_f32_vec().unwrap(),
        &ebn_b_ev.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
}

#[test]
fn pad_reflect_where_index_select_softplus_fwd_and_bwd_parity() {
    let x = Tensor::deterministic_sin(&[2, 4, 4], 201.0, 1.2, Device::Cpu).unwrap();
    let alt = Tensor::deterministic_sin(&[2, 6, 6], 202.0, 0.9, Device::Cpu).unwrap();
    let cond = alt.gt_scalar(0.0).unwrap();
    let idx = Tensor::from_i32(&[0, 2, 5, 2], &[4], Device::Cpu).unwrap();

    // Eager reference.
    let ex = x.with_requires_grad(true);
    let ealt = alt.with_requires_grad(true);
    let epadded = eager_pad_reflect_2d(&ex, &[1, 1, 1, 1]);
    let ewhere = Tensor::where_cond(&cond, &epadded, &ealt).unwrap();
    let esel = ewhere.index_select(1, &idx).unwrap();
    let esp = eager_softplus(&esel, 1.5, 20.0);
    let eloss = esp.mean_dims(&[], false).unwrap();
    eloss.backward().unwrap();

    // Traced + CompiledGraph + CompiledTrainingGraph.
    let ir = trace_fn(&[&x, &alt, &cond, &idx], |ins| {
        let p = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Reflect, 0.0)?;
        let w = ins[2].where_cond(&p, &ins[1])?;
        let s = w.index_select(1, &ins[3])?;
        let sp = s.softplus(1.5, 20.0)?;
        Ok(vec![sp.mean_dims(&[], false)?])
    })
    .unwrap();

    let compiled_fwd = CompiledGraph::compile(ir.clone(), Device::Cpu).unwrap();
    let fwd_out = compiled_fwd.run(&[&x, &alt, &cond, &idx]).unwrap();
    assert_close(
        "pad_where_sel_sp_fwd",
        &[fwd_out.item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );

    let compiled_train = compile_training_graph(ir, vec![0, 1]).unwrap();
    let (loss, grads, _) = compiled_train.run_step(&[&x, &alt, &cond, &idx]).unwrap();
    assert!(grads[2].is_none());
    assert!(grads[3].is_none());

    assert_close(
        "pad_where_sel_sp_loss",
        &[loss.item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "pad_where_sel_sp_grad_x",
        &grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ex.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "pad_where_sel_sp_grad_alt",
        &grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &ealt.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
}

#[test]
fn symbolic_batch_resizing_for_cnn_and_pad_where_index_select_softplus() {
    // 1. Symbolic CNN (`B` traced at 2, executed dynamically at B=4).
    let x2 = Tensor::deterministic_sin(&[2, 3, 6, 6], 301.0, 0.7, Device::Cpu).unwrap();
    let w = Tensor::deterministic_sin(&[4, 3, 3, 3], 302.0, 0.4, Device::Cpu).unwrap();
    let b = Tensor::deterministic_sin(&[4], 303.0, 0.2, Device::Cpu).unwrap();
    let bn_w = Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap();
    let bn_b = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
    let t2 = Tensor::deterministic_sin(&[2, 4, 3, 3], 304.0, 0.5, Device::Cpu).unwrap();

    let sym_x = vec![
        SymDim::Symbolic("B".into()),
        SymDim::Static(3),
        SymDim::Static(6),
        SymDim::Static(6),
    ];
    let sym_t = vec![
        SymDim::Symbolic("B".into()),
        SymDim::Static(4),
        SymDim::Static(3),
        SymDim::Static(3),
    ];

    let cnn_ir = trace_fn_sym(
        &[
            (&x2, Some(&sym_x)),
            (&w, None),
            (&b, None),
            (&bn_w, None),
            (&bn_b, None),
            (&t2, Some(&sym_t)),
        ],
        |ins| {
            let c = ins[0].conv2d(&ins[1], Some(&ins[2]), [1, 1], [1, 1], [1, 1], 1)?;
            let bn = c.batch_norm2d(Some(&ins[3]), Some(&ins[4]), None, None, true, 0.1, 1e-5)?;
            let act = bn.leaky_relu(0.1)?;
            let pool = act.max_pool2d([2, 2], [2, 2], [0, 0])?;
            let cl = pool.clamp(Some(-1.0), Some(1.0))?;
            Ok(vec![cl.mse_loss(&ins[5])?])
        },
    )
    .unwrap();

    let compiled_cnn_fwd = CompiledGraph::compile(cnn_ir.clone(), Device::Cpu).unwrap();
    let compiled_cnn_train = compile_training_graph(cnn_ir, vec![0, 1, 2, 3, 4]).unwrap();

    // Resize batch B: 2 -> 4 without recompiling.
    let x4 = Tensor::deterministic_sin(&[4, 3, 6, 6], 311.0, 0.7, Device::Cpu).unwrap();
    let t4 = Tensor::deterministic_sin(&[4, 4, 3, 3], 312.0, 0.5, Device::Cpu).unwrap();

    let ex4 = x4.with_requires_grad(true);
    let ew = w.with_requires_grad(true);
    let eb = b.with_requires_grad(true);
    let ebn_w = bn_w.with_requires_grad(true);
    let ebn_b = bn_b.with_requires_grad(true);
    let ec = ex4
        .conv2d(&ew, Some(&eb), [1, 1], [1, 1], [1, 1], 1)
        .unwrap();
    let ebn = eager_batch_norm2d(&ec, Some(&ebn_w), Some(&ebn_b), None, None, true, 0.1, 1e-5);
    let (epool, _) = eager_leaky_relu(&ebn, 0.1)
        .max_pool2d([2, 2], [2, 2], [0, 0])
        .unwrap();
    let eloss = eager_mse_loss(&epool.clamp(Some(-1.0), Some(1.0)).unwrap(), &t4);
    eloss.backward().unwrap();

    let dyn_outs = compiled_cnn_fwd
        .run_dynamic(&[&x4, &w, &b, &bn_w, &bn_b, &t4])
        .unwrap();
    assert_close(
        "sym_cnn_fwd",
        &[dyn_outs[0].item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );

    let (loss4, grads4, _) = compiled_cnn_train
        .run_step(&[&x4, &w, &b, &bn_w, &bn_b, &t4])
        .unwrap();
    assert_close(
        "sym_cnn_loss",
        &[loss4.item_f32().unwrap()],
        &[eloss.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "sym_cnn_grad_x4",
        &grads4[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ex4.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "sym_cnn_grad_w",
        &grads4[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &ew.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );

    // 2. Symbolic `Pad(Reflect) -> Where -> IndexSelect -> Softplus` resized B: 2 -> 5.
    let px2 = Tensor::deterministic_sin(&[2, 4, 4], 320.0, 1.0, Device::Cpu).unwrap();
    let palt2 = Tensor::deterministic_sin(&[2, 6, 6], 321.0, 1.0, Device::Cpu).unwrap();
    let pcond2 = palt2.gt_scalar(0.0).unwrap();
    let pidx = Tensor::from_i32(&[1, 4, 2], &[3], Device::Cpu).unwrap();
    let sym_px = vec![
        SymDim::Symbolic("B".into()),
        SymDim::Static(4),
        SymDim::Static(4),
    ];
    let sym_pa = vec![
        SymDim::Symbolic("B".into()),
        SymDim::Static(6),
        SymDim::Static(6),
    ];

    let pad_ir = trace_fn_sym(
        &[
            (&px2, Some(&sym_px)),
            (&palt2, Some(&sym_pa)),
            (&pcond2, Some(&sym_pa)),
            (&pidx, None),
        ],
        |ins| {
            let p = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Reflect, 0.0)?;
            let wh = ins[2].where_cond(&p, &ins[1])?;
            let sel = wh.index_select(1, &ins[3])?;
            Ok(vec![sel.softplus(1.0, 20.0)?.mean_dims(&[], false)?])
        },
    )
    .unwrap();

    let compiled_pad_fwd = CompiledGraph::compile(pad_ir.clone(), Device::Cpu).unwrap();
    let compiled_pad_train = compile_training_graph(pad_ir, vec![0, 1]).unwrap();

    let px5 = Tensor::deterministic_sin(&[5, 4, 4], 330.0, 1.0, Device::Cpu).unwrap();
    let palt5 = Tensor::deterministic_sin(&[5, 6, 6], 331.0, 1.0, Device::Cpu).unwrap();
    let pcond5 = palt5.gt_scalar(0.0).unwrap();

    let epx5 = px5.with_requires_grad(true);
    let epalt5 = palt5.with_requires_grad(true);
    let ep_loss = eager_softplus(
        &Tensor::where_cond(
            &pcond5,
            &eager_pad_reflect_2d(&epx5, &[1, 1, 1, 1]),
            &epalt5,
        )
        .unwrap()
        .index_select(1, &pidx)
        .unwrap(),
        1.0,
        20.0,
    )
    .mean_dims(&[], false)
    .unwrap();
    ep_loss.backward().unwrap();

    let dyn_pad = compiled_pad_fwd
        .run_dynamic(&[&px5, &palt5, &pcond5, &pidx])
        .unwrap();
    assert_close(
        "sym_pad_fwd",
        &[dyn_pad[0].item_f32().unwrap()],
        &[ep_loss.item_f32().unwrap()],
        1e-5,
    );
    let (ploss5, pgrads5, _) = compiled_pad_train
        .run_step(&[&px5, &palt5, &pcond5, &pidx])
        .unwrap();
    assert_close(
        "sym_pad_loss",
        &[ploss5.item_f32().unwrap()],
        &[ep_loss.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "sym_pad_grad_x5",
        &pgrads5[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &epx5.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "sym_pad_grad_alt5",
        &pgrads5[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &epalt5.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
}

#[test]
fn conv1d_avg_adaptive_pool_group_norm_pad_modes_and_gather_parity() {
    // 1. Conv1d (groups=2, dilation=2) + GroupNorm + Gather.
    let x1 = Tensor::deterministic_sin(&[2, 4, 10], 401.0, 0.7, Device::Cpu).unwrap();
    let w1 = Tensor::deterministic_sin(&[6, 2, 3], 402.0, 0.4, Device::Cpu).unwrap();
    let b1 = Tensor::deterministic_sin(&[6], 403.0, 0.2, Device::Cpu).unwrap();
    let gn_w = Tensor::deterministic_sin(&[6], 404.0, 0.5, Device::Cpu)
        .unwrap()
        .add(&Tensor::ones(&[6], DType::F32, Device::Cpu).unwrap())
        .unwrap();
    let gn_b = Tensor::deterministic_sin(&[6], 405.0, 0.2, Device::Cpu).unwrap();
    let g_idx = Tensor::from_i32(
        &[
            0, 2, 1, 3, 2, 0, 1, 2, 0, 3, 1, 0, 2, 1, 3, 0, 1, 2, 0, 1, 3, 2, 0, 1,
        ],
        &[2, 6, 2],
        Device::Cpu,
    )
    .unwrap();

    let ex1 = x1.with_requires_grad(true);
    let ew1 = w1.with_requires_grad(true);
    let eb1 = b1.with_requires_grad(true);
    let egn_w = gn_w.with_requires_grad(true);
    let egn_b = gn_b.with_requires_grad(true);
    let ec1 = ex1.conv1d(&ew1, Some(&eb1), 2, 1, 2, 2).unwrap();
    // Eager GroupNorm (2 groups over 6 channels).
    let (n, c, l) = (ec1.dims()[0], ec1.dims()[1], ec1.dims()[2]);
    let g_t = ec1.reshape(&[n, 2, (c / 2) * l]).unwrap();
    let gm = g_t.mean_dim(2, true).unwrap();
    let gc = g_t.sub(&gm).unwrap();
    let gv = gc.mul(&gc).unwrap().mean_dim(2, true).unwrap();
    let eps_t = Tensor::full(&[1], 1e-5, Device::Cpu).unwrap();
    let egn = gc
        .mul(&gv.add(&eps_t).unwrap().rsqrt().unwrap())
        .unwrap()
        .reshape(&[n, c, l])
        .unwrap()
        .mul(&egn_w.reshape(&[1, c, 1]).unwrap())
        .unwrap()
        .add(&egn_b.reshape(&[1, c, 1]).unwrap())
        .unwrap();
    let egath = egn.gather(2, &g_idx).unwrap();
    let eloss1 = egath.sum_dims(&[], false).unwrap();
    eloss1.backward().unwrap();

    let ir1 = trace_fn(&[&x1, &w1, &b1, &gn_w, &gn_b, &g_idx], |ins| {
        let c = ins[0].conv1d(&ins[1], Some(&ins[2]), 2, 1, 2, 2)?;
        let gn = c.group_norm(2, Some(&ins[3]), Some(&ins[4]), 1e-5)?;
        let g = gn.gather(2, &ins[5])?;
        Ok(vec![g.sum_dims(&[], false)?])
    })
    .unwrap();
    let compiled1 = compile_training_graph(ir1, vec![0, 1, 2, 3, 4]).unwrap();
    let (loss1, grads1, _) = compiled1
        .run_step(&[&x1, &w1, &b1, &gn_w, &gn_b, &g_idx])
        .unwrap();
    assert_close(
        "conv1d_gn_gather_loss",
        &[loss1.item_f32().unwrap()],
        &[eloss1.item_f32().unwrap()],
        1e-4,
    );
    assert_close(
        "conv1d_grad_x",
        &grads1[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ex1.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "conv1d_grad_w",
        &grads1[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &ew1.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "conv1d_grad_b",
        &grads1[2].as_ref().unwrap().to_f32_vec().unwrap(),
        &eb1.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "gn_grad_w",
        &grads1[3].as_ref().unwrap().to_f32_vec().unwrap(),
        &egn_w.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );
    assert_close(
        "gn_grad_b",
        &grads1[4].as_ref().unwrap().to_f32_vec().unwrap(),
        &egn_b.grad().unwrap().to_f32_vec().unwrap(),
        1e-4,
    );

    // 2. AvgPool2d + AdaptiveAvgPool2d (non-divisible [5,5] -> [2,3] + global [1,1]) + Pad (Constant/Replicate/Circular).
    let x2 = Tensor::deterministic_sin(&[2, 2, 5, 5], 410.0, 0.8, Device::Cpu).unwrap();
    let wt2 = Tensor::deterministic_sin(&[2, 2, 2, 3], 411.0, 0.6, Device::Cpu).unwrap();

    let ir_adapt = trace_fn(&[&x2, &wt2], |ins| {
        let p1 = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Replicate, 0.0)?;
        let p2 = p1.pad_with_mode(&[-1, -1, -1, -1], IrPadMode::Constant, 0.0)?;
        let p3 = p2.pad_with_mode(&[1, 0, 0, 1], IrPadMode::Circular, 0.0)?;
        let ap = p3.avg_pool2d([2, 2], [1, 1], [0, 0])?;
        let ad = ap.adaptive_avg_pool2d([2, 3])?;
        let weighted = ad.mul(&ins[1])?;
        let gpool = weighted.adaptive_avg_pool2d([1, 1])?;
        Ok(vec![gpool.sum_dims(&[], false)?])
    })
    .unwrap();
    let compiled_adapt = compile_training_graph(ir_adapt.clone(), vec![0]).unwrap();
    let (loss_a, grads_a, _) = compiled_adapt.run_step(&[&x2, &wt2]).unwrap();
    let gx_a = grads_a[0].as_ref().unwrap().to_f32_vec().unwrap();

    // Finite-difference check against compiled forward graph (f64-like precision at eps=1e-3).
    let compiled_adapt_fwd = CompiledGraph::compile(ir_adapt, Device::Cpu).unwrap();
    let fwd_base = compiled_adapt_fwd
        .run(&[&x2, &wt2])
        .unwrap()
        .item_f32()
        .unwrap();
    assert_close(
        "adapt_loss_fwd_match",
        &[loss_a.item_f32().unwrap()],
        &[fwd_base],
        1e-5,
    );
    let x2_data = x2.to_f32_vec().unwrap();
    let eps = 1e-3_f32;
    for idx_i in [0usize, 7, 19, 31, 49] {
        let mut plus = x2_data.clone();
        let mut minus = x2_data.clone();
        plus[idx_i] += eps;
        minus[idx_i] -= eps;
        let tp = Tensor::from_f32(&plus, x2.dims(), Device::Cpu).unwrap();
        let tm = Tensor::from_f32(&minus, x2.dims(), Device::Cpu).unwrap();
        let lp = compiled_adapt_fwd
            .run(&[&tp, &wt2])
            .unwrap()
            .item_f32()
            .unwrap();
        let lm = compiled_adapt_fwd
            .run(&[&tm, &wt2])
            .unwrap()
            .item_f32()
            .unwrap();
        let fd = (lp - lm) / (2.0 * eps);
        assert!(
            (gx_a[idx_i] - fd).abs() < 2e-3,
            "finite-diff mismatch at idx {idx_i}: aot={}, fd={fd}",
            gx_a[idx_i]
        );
    }
}
