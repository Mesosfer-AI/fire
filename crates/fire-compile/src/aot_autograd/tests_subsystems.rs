use fire_backend::cpu::spatial_ext::Conv3dParams;
use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::compile_training_graph;
use super::tests_core::{assert_close, eager_mse_loss, eager_softplus};
use crate::executor::CompiledGraph;
use crate::ir::{GraphBuilder, IrGraph, IrOp, IrPadMode};
use crate::trace::{trace_fn, TracedTensor};

#[test]
fn extended_activations_losses_fusion_remapping_and_meta_parity() {
    let x = Tensor::from_f32(&[-4.0, -1.5, -0.2, 0.3, 1.8, 4.2], &[2, 3], Device::Cpu).unwrap();
    let w = Tensor::deterministic_sin(&[2, 3], 501.0, 0.7, Device::Cpu).unwrap();

    // Verify all 7 extended activations via finite-diff on AOT gradients.
    type ActBuilder = fn(&TracedTensor) -> FireResult<TracedTensor>;
    let cases: &[(&str, ActBuilder)] = &[
        ("leaky_relu", |t| t.leaky_relu(0.15)),
        ("elu", |t| t.elu(1.2)),
        ("selu", |t| t.selu()),
        ("mish", |t| t.mish()),
        ("hardswish", |t| t.hardswish()),
        ("hardsigmoid", |t| t.hardsigmoid()),
        ("softplus", |t| t.softplus(1.3, 20.0)),
    ];
    let x_vec = x.to_f32_vec().unwrap();
    let eps = 1e-3_f32;
    for &(name, act_fn) in cases {
        let ir = trace_fn(&[&x, &w], |ins| {
            let y = act_fn(&ins[0])?;
            Ok(vec![y.mul(&ins[1])?.sum_dims(&[], false)?])
        })
        .unwrap();
        let fwd = CompiledGraph::compile(ir.clone(), Device::Cpu).unwrap();
        let train = compile_training_graph(ir, vec![0]).unwrap();
        let (loss, grads, _) = train.run_step(&[&x, &w]).unwrap();
        let fwd_val = fwd.run(&[&x, &w]).unwrap().item_f32().unwrap();
        assert_close(name, &[loss.item_f32().unwrap()], &[fwd_val], 1e-5);
        let gx = grads[0].as_ref().unwrap().to_f32_vec().unwrap();
        for i in 0..x_vec.len() {
            let mut plus = x_vec.clone();
            let mut minus = x_vec.clone();
            plus[i] += eps;
            minus[i] -= eps;
            let tp = Tensor::from_f32(&plus, x.dims(), Device::Cpu).unwrap();
            let tm = Tensor::from_f32(&minus, x.dims(), Device::Cpu).unwrap();
            let lp = fwd.run(&[&tp, &w]).unwrap().item_f32().unwrap();
            let lm = fwd.run(&[&tm, &w]).unwrap().item_f32().unwrap();
            let fd = (lp - lm) / (2.0 * eps);
            assert!(
                (gx[i] - fd).abs() < 3e-3,
                "{name}[{i}] grad mismatch: aot={}, fd={fd}",
                gx[i]
            );
        }
    }

    // Verify BceWithLogitsLoss & KlDivLoss (both batchmean/mean and log_target=false/true, including target==0).
    let logits =
        Tensor::from_f32(&[-2.0, -0.3, 0.7, 2.5, -0.8, 1.1], &[2, 3], Device::Cpu).unwrap();
    let probs_t = Tensor::from_f32(&[0.0, 0.3, 0.7, 0.2, 0.5, 0.3], &[2, 3], Device::Cpu).unwrap();
    let log_q = logits.log_softmax(-1).unwrap();
    let log_p =
        Tensor::from_f32(&[-1.2, -0.9, -1.3, -0.5, -1.5, -1.6], &[2, 3], Device::Cpu).unwrap();

    // 1) BCE with logits (both input and target grads).
    let el = logits.with_requires_grad(true);
    let et = probs_t.with_requires_grad(true);
    let e_bce = el
        .relu()
        .unwrap()
        .sub(&el.mul(&et).unwrap())
        .unwrap()
        .add(
            &el.abs()
                .unwrap()
                .neg()
                .unwrap()
                .exp()
                .unwrap()
                .log1p()
                .unwrap(),
        )
        .unwrap()
        .mean_dims(&[], false)
        .unwrap();
    e_bce.backward().unwrap();

    let bce_ir = trace_fn(&[&logits, &probs_t], |ins| {
        Ok(vec![ins[0].bce_with_logits_loss(&ins[1])?])
    })
    .unwrap();
    let bce_train = compile_training_graph(bce_ir, vec![0, 1]).unwrap();
    let (bce_loss, bce_grads, _) = bce_train.run_step(&[&logits, &probs_t]).unwrap();
    assert_close(
        "bce_loss",
        &[bce_loss.item_f32().unwrap()],
        &[e_bce.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "bce_grad_input",
        &bce_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &el.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "bce_grad_target",
        &bce_grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &et.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );

    // 2) KL Div (batchmean=true, log_target=false with zero target entries) + (batchmean=false, log_target=true).
    let kl_ir_prob = trace_fn(&[&log_q, &probs_t], |ins| {
        Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
    })
    .unwrap();
    let kl_train_prob = compile_training_graph(kl_ir_prob, vec![0]).unwrap();
    let (kl_loss_p, kl_grads_p, _) = kl_train_prob.run_step(&[&log_q, &probs_t]).unwrap();
    let expected_kl_gi: Vec<f32> = probs_t
        .to_f32_vec()
        .unwrap()
        .iter()
        .map(|&p| -p / 2.0)
        .collect();
    assert!(kl_loss_p.item_f32().unwrap().is_finite());
    assert_close(
        "kl_prob_batchmean_grad_input",
        &kl_grads_p[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &expected_kl_gi,
        1e-5,
    );

    let elq = log_q.with_requires_grad(true);
    let elp = log_p.with_requires_grad(true);
    let e_kl_log = elp
        .exp()
        .unwrap()
        .mul(&elp.sub(&elq).unwrap())
        .unwrap()
        .mean_dims(&[], false)
        .unwrap();
    e_kl_log.backward().unwrap();
    let kl_ir_log = trace_fn(&[&log_q, &log_p], |ins| {
        Ok(vec![ins[0].kl_div_loss(&ins[1], false, true)?])
    })
    .unwrap();
    let kl_train_log = compile_training_graph(kl_ir_log, vec![0, 1]).unwrap();
    let (kl_loss_l, kl_grads_l, _) = kl_train_log.run_step(&[&log_q, &log_p]).unwrap();
    assert_close(
        "kl_log_target_loss",
        &[kl_loss_l.item_f32().unwrap()],
        &[e_kl_log.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "kl_log_target_grad_input",
        &kl_grads_l[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &elq.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "kl_log_target_grad_target",
        &kl_grads_l[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &elp.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );

    // 3) Fusion remapping: MatmulEpilogue + FusedChain feeding into Clamp -> Softplus -> MseLoss.
    let fx = Tensor::deterministic_sin(&[3, 4], 510.0, 0.7, Device::Cpu).unwrap();
    let fw = Tensor::deterministic_sin(&[5, 4], 511.0, 0.5, Device::Cpu).unwrap();
    let fb = Tensor::deterministic_sin(&[5], 512.0, 0.2, Device::Cpu).unwrap();
    let fres = Tensor::deterministic_sin(&[3, 5], 513.0, 0.4, Device::Cpu).unwrap();
    let ftgt = Tensor::deterministic_sin(&[3, 5], 514.0, 0.4, Device::Cpu).unwrap();

    let efx = fx.with_requires_grad(true);
    let efw = fw.with_requires_grad(true);
    let efb = fb.with_requires_grad(true);
    let efres = fres.with_requires_grad(true);
    let eh = efx
        .matmul(&efw.transpose(0, 1).unwrap())
        .unwrap()
        .add(&efb)
        .unwrap()
        .silu()
        .unwrap();
    let echain = eh.add(&efres).unwrap().relu().unwrap();
    let eout = eager_mse_loss(
        &eager_softplus(&echain.clamp(Some(-2.0), Some(2.0)).unwrap(), 1.0, 20.0),
        &ftgt,
    );
    eout.backward().unwrap();

    let fuse_ir = trace_fn(&[&fx, &fw, &fb, &fres, &ftgt], |ins| {
        let h = ins[0].linear(&ins[1], Some(&ins[2]))?.silu()?;
        let c = h.add(&ins[3])?.relu()?;
        let cl = c.clamp(Some(-2.0), Some(2.0))?.softplus(1.0, 20.0)?;
        Ok(vec![cl.mse_loss(&ins[4])?])
    })
    .unwrap();
    let fuse_train = compile_training_graph(fuse_ir, vec![0, 1, 2, 3]).unwrap();
    assert!(
        fuse_train.report().fused_ops >= 2,
        "expected both MatmulEpilogue and FusedChain fusions: {:?}",
        fuse_train.report()
    );
    let (floss, fgrads, _) = fuse_train.run_step(&[&fx, &fw, &fb, &fres, &ftgt]).unwrap();
    assert_close(
        "fusion_remap_loss",
        &[floss.item_f32().unwrap()],
        &[eout.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "fusion_remap_grad_x",
        &fgrads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &efx.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "fusion_remap_grad_res",
        &fgrads[3].as_ref().unwrap().to_f32_vec().unwrap(),
        &efres.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );

    // 4) Zero-byte Device::Meta dry-run through expanded IR ops.
    let mx = Tensor::zeros(&[2, 3, 6, 6], DType::F32, Device::Meta).unwrap();
    let mw = Tensor::zeros(&[4, 3, 3, 3], DType::F32, Device::Meta).unwrap();
    let mt = Tensor::zeros(&[2, 4, 3, 3], DType::F32, Device::Meta).unwrap();
    let meta_ir = trace_fn(&[&mx, &mw, &mt], |ins| {
        let p = ins[0].pad_with_mode(&[1, 1, 1, 1], IrPadMode::Reflect, 0.0)?;
        let c = p.conv2d(&ins[1], None, [1, 1], [0, 0], [1, 1], 1)?;
        let mp = c.max_pool2d([2, 2], [2, 2], [0, 0])?;
        let sp = mp.softplus(1.0, 20.0)?;
        Ok(vec![sp.mse_loss(&ins[2])?])
    })
    .unwrap();
    let meta_train = compile_training_graph(meta_ir, vec![0, 1]).unwrap();
    let (mloss, mgrads, _) = meta_train.run_step(&[&mx, &mw, &mt]).unwrap();
    assert_eq!(mloss.device(), Device::Meta);
    assert_eq!(mloss.dims(), &[] as &[usize]);
    assert_eq!(mgrads[0].as_ref().unwrap().dims(), &[2, 3, 6, 6]);
    assert_eq!(mgrads[1].as_ref().unwrap().dims(), &[4, 3, 3, 3]);
}

#[test]
fn softplus_and_mish_f16_high_x_no_overflow() {
    let x_f32 = Tensor::from_f32(&[-15.0, -1.5, 0.5, 15.0], &[4], Device::Cpu).unwrap();
    let x_f16 = x_f32.to_dtype(DType::F16).unwrap();

    // 1) Softplus forward + AOT backward on F16 with x = 15.0 (beta=1.0, threshold=20.0)
    let ex_sp = x_f16.with_requires_grad(true);
    let eager_sp = ex_sp.softplus(1.0, 20.0).unwrap();
    let eager_sp_loss = eager_sp.sum_dims(&[], false).unwrap();
    eager_sp_loss.backward().unwrap();

    let sp_ir = trace_fn(&[&x_f16], |ins| Ok(vec![ins[0].softplus(1.0, 20.0)?])).unwrap();
    let sp_compiled = CompiledGraph::compile(sp_ir, Device::Cpu).unwrap();
    let sp_out = sp_compiled.run(&[&x_f16]).unwrap();
    let sp_vals = sp_out.to_f32_vec().unwrap();
    assert!(
        sp_vals.iter().all(|v| v.is_finite()),
        "compiled F16 softplus overflowed: {sp_vals:?}"
    );
    assert_close(
        "f16_softplus_fwd",
        &sp_vals,
        &eager_sp.to_f32_vec().unwrap(),
        2e-2,
    );

    let sp_train_ir = trace_fn(&[&x_f16], |ins| {
        Ok(vec![ins[0].softplus(1.0, 20.0)?.sum_dims(&[], false)?])
    })
    .unwrap();
    let sp_train = compile_training_graph(sp_train_ir, vec![0]).unwrap();
    let (sp_loss, sp_grads, _) = sp_train.run_step(&[&x_f16]).unwrap();
    assert!(sp_loss.item_f32().unwrap().is_finite());
    let sp_gx = sp_grads[0].as_ref().unwrap().to_f32_vec().unwrap();
    assert!(
        sp_gx.iter().all(|v| v.is_finite()),
        "compiled F16 softplus grad overflowed: {sp_gx:?}"
    );
    assert_close(
        "f16_softplus_grad",
        &sp_gx,
        &ex_sp.grad().unwrap().to_f32_vec().unwrap(),
        2e-2,
    );

    // 2) Mish forward + AOT backward on F16 with x = 15.0
    let ex_mish = x_f16.with_requires_grad(true);
    let eager_mish = ex_mish.mish().unwrap();
    let eager_mish_loss = eager_mish.sum_dims(&[], false).unwrap();
    eager_mish_loss.backward().unwrap();

    let mish_ir = trace_fn(&[&x_f16], |ins| Ok(vec![ins[0].mish()?])).unwrap();
    let mish_compiled = CompiledGraph::compile(mish_ir, Device::Cpu).unwrap();
    let mish_out = mish_compiled.run(&[&x_f16]).unwrap();
    let mish_vals = mish_out.to_f32_vec().unwrap();
    assert!(
        mish_vals.iter().all(|v| v.is_finite()),
        "compiled F16 mish overflowed: {mish_vals:?}"
    );
    assert_close(
        "f16_mish_fwd",
        &mish_vals,
        &eager_mish.to_f32_vec().unwrap(),
        2e-2,
    );

    let mish_train_ir = trace_fn(&[&x_f16], |ins| {
        Ok(vec![ins[0].mish()?.sum_dims(&[], false)?])
    })
    .unwrap();
    let mish_train = compile_training_graph(mish_train_ir, vec![0]).unwrap();
    let (mish_loss, mish_grads, _) = mish_train.run_step(&[&x_f16]).unwrap();
    assert!(mish_loss.item_f32().unwrap().is_finite());
    let mish_gx = mish_grads[0].as_ref().unwrap().to_f32_vec().unwrap();
    assert!(
        mish_gx.iter().all(|v| v.is_finite()),
        "compiled F16 mish grad overflowed: {mish_gx:?}"
    );
    assert_close(
        "f16_mish_grad",
        &mish_gx,
        &ex_mish.grad().unwrap().to_f32_vec().unwrap(),
        2e-2,
    );
}

#[test]
fn kl_div_batchmean_broadcast_zero_batch_0d_and_neg_target() {
    use fire_tensor::ops::losses_ext::{kl_div, LossReduction};

    // 1) Broadcast case: input [1, 4], target [3, 4] -> BatchMean divides by input.dims()[0] == 1!
    let inp = Tensor::from_f32(&[-1.2, -0.7, -1.8, -0.5], &[1, 4], Device::Cpu).unwrap();
    let tgt = Tensor::from_f32(
        &[
            0.2, 0.3, 0.0, 0.5, //
            0.1, 0.4, 0.3, 0.2, //
            0.25, 0.25, 0.25, 0.25,
        ],
        &[3, 4],
        Device::Cpu,
    )
    .unwrap();

    let ei = inp.with_requires_grad(true);
    let et = tgt.with_requires_grad(true);
    let eager_loss = kl_div(&ei, &et, LossReduction::BatchMean, false).unwrap();
    eager_loss.backward().unwrap();

    let ir = trace_fn(&[&inp, &tgt], |ins| {
        Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
    })
    .unwrap();
    let train = compile_training_graph(ir, vec![0, 1]).unwrap();
    let (c_loss, c_grads, _) = train.run_step(&[&inp, &tgt]).unwrap();

    assert_close(
        "kl_bcast_batchmean_loss",
        &[c_loss.item_f32().unwrap()],
        &[eager_loss.item_f32().unwrap()],
        1e-5,
    );
    assert_close(
        "kl_bcast_batchmean_gi",
        &c_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
        &ei.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "kl_bcast_batchmean_gt",
        &c_grads[1].as_ref().unwrap().to_f32_vec().unwrap(),
        &et.grad().unwrap().to_f32_vec().unwrap(),
        1e-5,
    );

    // 2) Reject 0-D input with batchmean=true.
    let mut gb = GraphBuilder::new();
    let s0 = gb.input(Shape::scalar(), DType::F32);
    let s1 = gb.input(Shape::scalar(), DType::F32);
    assert!(matches!(
        gb.kl_div_loss(s0, s1, true, false),
        Err(FireError::InvalidArgument(_))
    ));

    // 3) Empty batch [0, 4] with batchmean=true produces NaN (0.0 / 0.0), matching eager & PyTorch.
    let empty_in = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu).unwrap();
    let empty_t = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu).unwrap();
    let empty_ir = trace_fn(&[&empty_in, &empty_t], |ins| {
        Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
    })
    .unwrap();
    let empty_compiled = CompiledGraph::compile(empty_ir, Device::Cpu).unwrap();
    let empty_out = empty_compiled.run(&[&empty_in, &empty_t]).unwrap();
    assert!(empty_out.item_f32().unwrap().is_nan());

    // 4) Negative target (log_target=false) yields NaN in forward and grad_target.
    let x_neg = Tensor::from_f32(&[-1.0, -0.5], &[1, 2], Device::Cpu).unwrap();
    let t_neg = Tensor::from_f32(&[0.0, -0.2], &[1, 2], Device::Cpu).unwrap();
    let neg_ir = trace_fn(&[&x_neg, &t_neg], |ins| {
        Ok(vec![ins[0].kl_div_loss(&ins[1], true, false)?])
    })
    .unwrap();
    let neg_train = compile_training_graph(neg_ir, vec![0, 1]).unwrap();
    let (neg_loss, neg_grads, _) = neg_train.run_step(&[&x_neg, &t_neg]).unwrap();
    assert!(neg_loss.item_f32().unwrap().is_nan());
    let neg_gt = neg_grads[1].as_ref().unwrap().to_f32_vec().unwrap();
    assert_eq!(neg_gt[0], 0.0);
    assert!(neg_gt[1].is_nan());
}

#[test]
fn pad_validation_parity_and_remaining_14_unary_aot_backwards() {
    // 1) IrOp::Pad validation parity: float dtype for all modes, ndim_pad in 1..=3, Circular <= in_sz.
    for mode in [
        IrPadMode::Reflect,
        IrPadMode::Replicate,
        IrPadMode::Circular,
    ] {
        let mut gb_int = GraphBuilder::new();
        let xi = gb_int.input(Shape::new(&[2, 4]), DType::I32);
        assert!(
            matches!(
                gb_int.pad(xi, vec![1, 1], mode, 0.0),
                Err(FireError::DTypeMismatch(_))
            ),
            "Pad({mode:?}) must reject integer dtype"
        );

        let mut gb_empty_pad = GraphBuilder::new();
        let xf = gb_empty_pad.input(Shape::new(&[2, 4]), DType::F32);
        assert!(
            matches!(
                gb_empty_pad.pad(xf, vec![], mode, 0.0),
                Err(FireError::InvalidArgument(_))
            ),
            "Pad({mode:?}) must reject 0-dim pad"
        );

        let mut gb_4d_pad = GraphBuilder::new();
        let x4 = gb_4d_pad.input(Shape::new(&[2, 3, 4, 5]), DType::F32);
        assert!(
            matches!(
                gb_4d_pad.pad(x4, vec![1, 1, 1, 1, 1, 1, 1, 1], mode, 0.0),
                Err(FireError::InvalidArgument(_))
            ),
            "Pad({mode:?}) must reject 4D pad"
        );
    }

    let mut gb_circ = GraphBuilder::new();
    let xc = gb_circ.input(Shape::new(&[1, 3]), DType::F32);
    assert!(matches!(
        gb_circ.pad(xc, vec![4, 0], IrPadMode::Circular, 0.0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        gb_circ.pad(xc, vec![0, 4], IrPadMode::Circular, 0.0),
        Err(FireError::InvalidArgument(_))
    ));

    // 2) All 14 remaining UnaryOp variants compile and match eager autograd in AOT backward.
    let x = Tensor::from_f32(&[-0.6, -0.25, 0.15, 0.7], &[4], Device::Cpu).unwrap();
    type EagerUnaryFn = fn(&Tensor) -> FireResult<Tensor>;
    let ops: [(UnaryOp, EagerUnaryFn); 14] = [
        (UnaryOp::Asin, Tensor::asin),
        (UnaryOp::Acos, Tensor::acos),
        (UnaryOp::Atan, Tensor::atan),
        (UnaryOp::Sinh, Tensor::sinh),
        (UnaryOp::Cosh, Tensor::cosh),
        (UnaryOp::Erf, Tensor::erf),
        (UnaryOp::Erfc, Tensor::erfc),
        (UnaryOp::Expm1, Tensor::expm1),
        (UnaryOp::Log1p, Tensor::log1p),
        (UnaryOp::Floor, Tensor::floor),
        (UnaryOp::Ceil, Tensor::ceil),
        (UnaryOp::Round, Tensor::round),
        (UnaryOp::Trunc, Tensor::trunc),
        (UnaryOp::Sign, Tensor::sign),
    ];

    for (uop, eager_fn) in ops {
        let ex = x.with_requires_grad(true);
        let ey = eager_fn(&ex).unwrap().sum_dims(&[], false).unwrap();
        ey.backward().unwrap();

        let mut gb = GraphBuilder::new();
        let ix = gb.input(x.shape().clone(), x.dtype());
        let uy = gb.unary(uop, ix);
        let loss = gb.reduce(ReduceOp::Sum, uy, vec![], false).unwrap();
        let ir = gb.finish(loss).unwrap();
        let train = compile_training_graph(ir, vec![0]).unwrap();
        let (c_loss, c_grads, _) = train.run_step(&[&x]).unwrap();

        assert_close(
            &format!("aot_unary_{uop:?}_loss"),
            &[c_loss.item_f32().unwrap()],
            &[ey.item_f32().unwrap()],
            1e-5,
        );
        assert_close(
            &format!("aot_unary_{uop:?}_grad"),
            &c_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &ex.grad().unwrap().to_f32_vec().unwrap(),
            1e-5,
        );
    }
}

#[test]
fn wave12_inverse_hyperbolic_unary_aot_backward() {
    type InvHypCase = (UnaryOp, [f32; 4], fn(f32) -> f32, fn(f32) -> f32);
    let cases: [InvHypCase; 3] = [
        (UnaryOp::Acosh, [1.25, 1.6, 2.2, 3.5], f32::acosh, |v| {
            1.0 / (v * v - 1.0).sqrt()
        }),
        (UnaryOp::Asinh, [-1.4, -0.3, 0.45, 2.1], f32::asinh, |v| {
            1.0 / (v * v + 1.0).sqrt()
        }),
        (UnaryOp::Atanh, [-0.65, -0.2, 0.15, 0.7], f32::atanh, |v| {
            1.0 / (1.0 - v * v)
        }),
    ];

    for (uop, vals, fwd_fn, deriv_fn) in cases {
        let x = Tensor::from_f32(&vals, &[4], Device::Cpu).unwrap();
        let mut gb = GraphBuilder::new();
        let ix = gb.input(x.shape().clone(), x.dtype());
        let uy = gb.unary(uop, ix);
        let loss = gb.reduce(ReduceOp::Sum, uy, vec![], false).unwrap();
        let ir = gb.finish(loss).unwrap();

        let train = compile_training_graph(ir, vec![0]).unwrap();
        let (c_loss, c_grads, _) = train.run_step(&[&x]).unwrap();

        let want_loss: f32 = vals.iter().copied().map(fwd_fn).sum();
        let want_grad: Vec<f32> = vals.iter().copied().map(deriv_fn).collect();
        assert_close(
            &format!("aot_unary_{uop:?}_loss"),
            &[c_loss.item_f32().unwrap()],
            &[want_loss],
            1e-5,
        );
        assert_close(
            &format!("aot_unary_{uop:?}_grad"),
            &c_grads[0].as_ref().unwrap().to_f32_vec().unwrap(),
            &want_grad,
            1e-5,
        );
    }
}

#[test]
fn wave12_all_15_new_irops_forward_and_aot_backward_match_eager() {
    use crate::ir::IrNode;
    use fire_backend::cpu::spatial_ext::InterpolateMode;
    use fire_backend::{GridSampleMode, GridSamplePaddingMode};

    fn build_ir_graph(inputs: &[&Tensor], extra_nodes: Vec<(IrOp, Shape, DType)>) -> IrGraph {
        let mut nodes = Vec::with_capacity(inputs.len() + extra_nodes.len());
        let mut input_ids = Vec::with_capacity(inputs.len());
        let mut input_sym_shapes = Vec::with_capacity(inputs.len());
        let mut input_devices = Vec::with_capacity(inputs.len());
        for (slot, t) in inputs.iter().enumerate() {
            nodes.push(IrNode {
                id: slot,
                op: IrOp::Input(slot),
                shape: t.shape().clone(),
                dtype: t.dtype(),
            });
            input_ids.push(slot);
            input_sym_shapes.push(None);
            input_devices.push(Some(t.device()));
        }
        for (op, shape, dtype) in extra_nodes {
            let id = nodes.len();
            nodes.push(IrNode {
                id,
                op,
                shape,
                dtype,
            });
        }
        let output = nodes.len() - 1;
        IrGraph {
            nodes,
            input_ids,
            input_sym_shapes,
            input_devices,
            output,
            outputs: vec![output],
        }
    }

    fn check_op_fwd_and_bwd(
        inputs: &[&Tensor],
        op: IrOp,
        eager_fn: impl FnOnce(&[Tensor]) -> Tensor,
        tol: f32,
        label: &str,
    ) {
        let eager_ins: Vec<Tensor> = inputs.iter().map(|t| t.with_requires_grad(true)).collect();
        let eager_out = eager_fn(&eager_ins);
        let out_shape = eager_out.shape().clone();
        let out_dtype = eager_out.dtype();
        let weights = if out_shape.rank() == 0 {
            Tensor::from_f32(&[1.37], &[], Device::Cpu).unwrap()
        } else {
            Tensor::deterministic_sin(out_shape.dims(), 912.0, 0.9, Device::Cpu).unwrap()
        };
        let eager_loss = eager_out
            .mul(&weights)
            .unwrap()
            .sum_dims(&[], false)
            .unwrap();
        eager_loss.backward().unwrap();

        // 1) Forward-only CompiledGraph parity.
        let fwd_ir = build_ir_graph(inputs, vec![(op.clone(), out_shape.clone(), out_dtype)]);
        let compiled = CompiledGraph::compile(fwd_ir, Device::Cpu).unwrap();
        let c_out = compiled.run(inputs).unwrap();
        assert_eq!(c_out.dims(), eager_out.dims(), "{label}: fwd shape");
        assert_close(
            &format!("{label}_fwd"),
            &c_out.to_f32_vec().unwrap(),
            &eager_out.to_f32_vec().unwrap(),
            tol,
        );

        // 2) Joint AOT forward+backward parity.
        let w_slot = inputs.len();
        let op_id = w_slot + 1;
        let mul_id = w_slot + 2;
        let mut train_inputs: Vec<&Tensor> = inputs.to_vec();
        train_inputs.push(&weights);
        let train_ir = build_ir_graph(
            &train_inputs,
            vec![
                (op, out_shape.clone(), out_dtype),
                (
                    IrOp::Binary {
                        op: BinaryOp::Mul,
                        a: op_id,
                        b: w_slot,
                    },
                    out_shape,
                    out_dtype,
                ),
                (
                    IrOp::Reduce {
                        op: ReduceOp::Sum,
                        input: mul_id,
                        dims: vec![],
                        keepdim: false,
                    },
                    Shape::scalar(),
                    out_dtype,
                ),
            ],
        );
        let grad_indices: Vec<usize> = (0..inputs.len()).collect();
        let train = compile_training_graph(train_ir, grad_indices).unwrap();
        let (c_loss, c_grads, _) = train.run_step(&train_inputs).unwrap();

        assert_close(
            &format!("{label}_loss"),
            &[c_loss.item_f32().unwrap()],
            &[eager_loss.item_f32().unwrap()],
            tol,
        );
        for (i, ein) in eager_ins.iter().enumerate() {
            let want = ein.grad().unwrap().to_f32_vec().unwrap();
            let got = c_grads[i].as_ref().unwrap().to_f32_vec().unwrap();
            assert_close(&format!("{label}_grad_{i}"), &got, &want, tol);
        }
    }

    // 1) Permute
    let x3 = Tensor::deterministic_sin(&[2, 3, 4], 1201.0, 0.8, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&x3],
        IrOp::Permute {
            input: 0,
            dims: vec![2, 0, 1],
        },
        |ins| ins[0].permute(&[2, 0, 1]).unwrap(),
        1e-5,
        "permute",
    );

    // 2) Slice (step=1 and step=2)
    let xs = Tensor::deterministic_sin(&[2, 7, 3], 1202.0, 0.7, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&xs],
        IrOp::Slice {
            input: 0,
            dim: 1,
            start: 2,
            end: 5,
            step: 1,
        },
        |ins| ins[0].slice(1, Some(2), Some(5), 1).unwrap(),
        1e-5,
        "slice_step1",
    );
    check_op_fwd_and_bwd(
        &[&xs],
        IrOp::Slice {
            input: 0,
            dim: 1,
            start: 1,
            end: 6,
            step: 2,
        },
        |ins| ins[0].slice(1, Some(1), Some(6), 2).unwrap(),
        1e-5,
        "slice_step2",
    );

    // 3) Select
    let xsel = Tensor::deterministic_sin(&[2, 4, 3], 1203.0, 0.6, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&xsel],
        IrOp::Select {
            input: 0,
            dim: 1,
            index: 2,
        },
        |ins| ins[0].select(1, 2).unwrap(),
        1e-5,
        "select",
    );

    // 4) Unsqueeze
    let x2 = Tensor::deterministic_sin(&[2, 3], 1204.0, 0.9, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&x2],
        IrOp::Unsqueeze { input: 0, dim: 1 },
        |ins| ins[0].unsqueeze(1).unwrap(),
        1e-5,
        "unsqueeze",
    );

    // 5) Squeeze (dim=None and dim=Some)
    let xsq = Tensor::deterministic_sin(&[1, 3, 1, 2], 1205.0, 0.8, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&xsq],
        IrOp::Squeeze {
            input: 0,
            dim: None,
        },
        |ins| ins[0].squeeze().unwrap(),
        1e-5,
        "squeeze_all",
    );
    check_op_fwd_and_bwd(
        &[&xsq],
        IrOp::Squeeze {
            input: 0,
            dim: Some(2),
        },
        |ins| ins[0].squeeze_dim(2).unwrap(),
        1e-5,
        "squeeze_dim",
    );

    // 6) Cat
    let ca = Tensor::deterministic_sin(&[2, 2, 3], 1206.0, 0.7, Device::Cpu).unwrap();
    let cb = Tensor::deterministic_sin(&[2, 4, 3], 1207.0, 0.7, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&ca, &cb],
        IrOp::Cat {
            inputs: vec![0, 1],
            dim: 1,
        },
        |ins| Tensor::cat(&[&ins[0], &ins[1]], 1).unwrap(),
        1e-5,
        "cat",
    );

    // 7) Stack
    let sa = Tensor::deterministic_sin(&[2, 3], 1208.0, 0.6, Device::Cpu).unwrap();
    let sb = Tensor::deterministic_sin(&[2, 3], 1209.0, 0.6, Device::Cpu).unwrap();
    let sc = Tensor::deterministic_sin(&[2, 3], 1210.0, 0.6, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&sa, &sb, &sc],
        IrOp::Stack {
            inputs: vec![0, 1, 2],
            dim: 1,
        },
        |ins| Tensor::stack(&[&ins[0], &ins[1], &ins[2]], 1).unwrap(),
        1e-5,
        "stack",
    );

    // 8) LogSoftmax
    let xlsm = Tensor::deterministic_sin(&[3, 5], 1211.0, 1.2, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&xlsm],
        IrOp::LogSoftmax { input: 0, dim: 1 },
        |ins| ins[0].log_softmax(1).unwrap(),
        1e-5,
        "log_softmax",
    );

    // 9) LogSumExp (single-dim keepdim=false and multi-dim keepdim=true)
    check_op_fwd_and_bwd(
        &[&x3],
        IrOp::LogSumExp {
            input: 0,
            dims: vec![1],
            keepdim: false,
        },
        |ins| ins[0].logsumexp(&[1], false).unwrap(),
        1e-5,
        "logsumexp_1d",
    );
    check_op_fwd_and_bwd(
        &[&x3],
        IrOp::LogSumExp {
            input: 0,
            dims: vec![0, 2],
            keepdim: true,
        },
        |ins| ins[0].logsumexp(&[0, 2], true).unwrap(),
        1e-5,
        "logsumexp_2d_keepdim",
    );

    // 10 & 11) Amax & Amin (including exact even tie-splitting and multi-dim)
    let xtie_max = Tensor::from_f32(&[2.0, 2.0, 1.0, 3.0, 1.0, 3.0], &[2, 3], Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&xtie_max],
        IrOp::Amax {
            input: 0,
            dims: vec![1],
            keepdim: false,
        },
        |ins| ins[0].amax(&[1], false).unwrap(),
        1e-5,
        "amax_ties",
    );
    check_op_fwd_and_bwd(
        &[&x3],
        IrOp::Amax {
            input: 0,
            dims: vec![0, 2],
            keepdim: true,
        },
        |ins| ins[0].amax(&[0, 2], true).unwrap(),
        1e-5,
        "amax_2d_keepdim",
    );

    let xtie_min = Tensor::from_f32(&[1.0, 1.0, 4.0, 2.0, 5.0, 2.0], &[2, 3], Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&xtie_min],
        IrOp::Amin {
            input: 0,
            dims: vec![1],
            keepdim: false,
        },
        |ins| ins[0].amin(&[1], false).unwrap(),
        1e-5,
        "amin_ties",
    );
    check_op_fwd_and_bwd(
        &[&x3],
        IrOp::Amin {
            input: 0,
            dims: vec![0, 2],
            keepdim: true,
        },
        |ins| ins[0].amin(&[0, 2], true).unwrap(),
        1e-5,
        "amin_2d_keepdim",
    );

    // 12) Conv3d
    let c3x = Tensor::deterministic_sin(&[1, 2, 3, 4, 4], 1212.0, 0.5, Device::Cpu).unwrap();
    let c3w = Tensor::deterministic_sin(&[3, 2, 2, 2, 2], 1213.0, 0.4, Device::Cpu).unwrap();
    let c3b = Tensor::deterministic_sin(&[3], 1214.0, 0.3, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&c3x, &c3w, &c3b],
        IrOp::Conv3d {
            input: 0,
            weight: 1,
            bias: Some(2),
            stride: [1, 1, 1],
            padding: [0, 0, 0],
            dilation: [1, 1, 1],
            groups: 1,
        },
        |ins| {
            ins[0]
                .conv3d(&ins[1], Some(&ins[2]), Conv3dParams::default())
                .unwrap()
        },
        1e-4,
        "conv3d",
    );

    // 13) Interpolate (Nearest, Bilinear, Bicubic)
    let ximg = Tensor::deterministic_sin(&[1, 2, 3, 4], 1215.0, 0.7, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&ximg],
        IrOp::Interpolate {
            input: 0,
            out_h: 5,
            out_w: 6,
            mode: 0,
            align_corners: false,
        },
        |ins| {
            ins[0]
                .interpolate(Some(&[5, 6]), None, InterpolateMode::Nearest, None)
                .unwrap()
        },
        1e-5,
        "interpolate_nearest",
    );
    check_op_fwd_and_bwd(
        &[&ximg],
        IrOp::Interpolate {
            input: 0,
            out_h: 5,
            out_w: 6,
            mode: 1,
            align_corners: true,
        },
        |ins| {
            ins[0]
                .interpolate(Some(&[5, 6]), None, InterpolateMode::Bilinear, Some(true))
                .unwrap()
        },
        1e-5,
        "interpolate_bilinear",
    );
    check_op_fwd_and_bwd(
        &[&ximg],
        IrOp::Interpolate {
            input: 0,
            out_h: 5,
            out_w: 6,
            mode: 2,
            align_corners: false,
        },
        |ins| {
            ins[0]
                .interpolate(Some(&[5, 6]), None, InterpolateMode::Bicubic, Some(false))
                .unwrap()
        },
        1e-4,
        "interpolate_bicubic",
    );

    // 14) GridSample (Bilinear+Zeros and Nearest+Border, wrt both input and grid)
    let gsx = Tensor::deterministic_sin(&[1, 2, 4, 4], 1216.0, 0.7, Device::Cpu).unwrap();
    let gsg = Tensor::from_f32(
        &[-0.63, -0.41, 0.37, -0.52, -0.29, 0.48, 0.61, 0.27],
        &[1, 2, 2, 2],
        Device::Cpu,
    )
    .unwrap();
    check_op_fwd_and_bwd(
        &[&gsx, &gsg],
        IrOp::GridSample {
            input: 0,
            grid: 1,
            mode: 0,
            padding_mode: 0,
            align_corners: false,
        },
        |ins| {
            ins[0]
                .grid_sample(
                    &ins[1],
                    GridSampleMode::Bilinear,
                    GridSamplePaddingMode::Zeros,
                    false,
                )
                .unwrap()
        },
        1e-5,
        "grid_sample_bilinear",
    );
    check_op_fwd_and_bwd(
        &[&gsx, &gsg],
        IrOp::GridSample {
            input: 0,
            grid: 1,
            mode: 1,
            padding_mode: 1,
            align_corners: true,
        },
        |ins| {
            ins[0]
                .grid_sample(
                    &ins[1],
                    GridSampleMode::Nearest,
                    GridSamplePaddingMode::Border,
                    true,
                )
                .unwrap()
        },
        1e-5,
        "grid_sample_nearest",
    );

    // 15) Addcmul (with broadcasting)
    let ac_in = Tensor::deterministic_sin(&[2, 3], 1217.0, 0.8, Device::Cpu).unwrap();
    let ac_t1 = Tensor::deterministic_sin(&[2, 1], 1218.0, 0.7, Device::Cpu).unwrap();
    let ac_t2 = Tensor::deterministic_sin(&[1, 3], 1219.0, 0.6, Device::Cpu).unwrap();
    check_op_fwd_and_bwd(
        &[&ac_in, &ac_t1, &ac_t2],
        IrOp::Addcmul {
            input: 0,
            tensor1: 1,
            tensor2: 2,
            value: 0.75,
        },
        |ins| ins[0].addcmul(&ins[1], &ins[2], 0.75).unwrap(),
        1e-5,
        "addcmul_bcast",
    );
}

#[test]
fn addcmul_mixed_dtype_f16_f32_forward_and_backward() {
    let inp_f16 = Tensor::from_f32(&[1.0, -2.0, 0.5, 3.0, -0.5, 2.0], &[2, 3], Device::Cpu)
        .expect("inp")
        .to_dtype(DType::F16)
        .expect("inp_f16");
    let t1_f32 = Tensor::from_f32(&[2.0, -1.5], &[2, 1], Device::Cpu).expect("t1");
    let t2_f32 = Tensor::from_f32(&[0.5, 1.5, -2.0], &[1, 3], Device::Cpu).expect("t2");
    let w_f32 = Tensor::from_f32(&[0.25, -0.5, 1.0, 0.75, -1.25, 0.5], &[2, 3], Device::Cpu)
        .expect("weights");

    // Eager reference in promoted F32.
    let einp = inp_f16
        .to_dtype(DType::F32)
        .expect("cast inp")
        .with_requires_grad(true);
    let et1 = t1_f32.with_requires_grad(true);
    let et2 = t2_f32.with_requires_grad(true);
    let eloss = einp
        .addcmul(&et1, &et2, 0.75)
        .expect("eager addcmul")
        .mul(&w_f32)
        .expect("mul")
        .sum_dims(&[], false)
        .expect("sum");
    eloss.backward().expect("eager bwd");

    // AOT compiled training graph with F16 input + F32 tensor1 + F32 tensor2.
    let mut gb = GraphBuilder::new();
    let i0 = gb.input(inp_f16.shape().clone(), DType::F16);
    let i1 = gb.input(t1_f32.shape().clone(), DType::F32);
    let i2 = gb.input(t2_f32.shape().clone(), DType::F32);
    let iw = gb.input(w_f32.shape().clone(), DType::F32);
    let ac = gb.addcmul(i0, i1, i2, 0.75).expect("ir addcmul");
    let prod = gb.binary(BinaryOp::Mul, ac, iw).expect("ir mul");
    let loss_id = gb
        .reduce(ReduceOp::Sum, prod, vec![], false)
        .expect("ir sum");
    let graph = gb.finish(loss_id).expect("finish");

    let train = compile_training_graph(graph, vec![0, 1, 2]).expect("compile");
    let (c_loss, c_grads, _) = train
        .run_step(&[&inp_f16, &t1_f32, &t2_f32, &w_f32])
        .expect("run_step");

    assert_eq!(c_loss.dtype(), DType::F32);
    assert_close(
        "mixed_addcmul_loss",
        &[c_loss.item_f32().expect("loss")],
        &[eloss.item_f32().expect("eloss")],
        1e-4,
    );
    let g0 = c_grads[0].as_ref().expect("g0");
    let g1 = c_grads[1].as_ref().expect("g1");
    let g2 = c_grads[2].as_ref().expect("g2");
    assert_eq!(
        g0.dtype(),
        DType::F16,
        "grad_input must be cast back to F16"
    );
    assert_eq!(g1.dtype(), DType::F32);
    assert_eq!(g2.dtype(), DType::F32);

    assert_close(
        "mixed_addcmul_g0",
        &g0.to_f32_vec().expect("g0 vec"),
        &einp.grad().expect("einp grad").to_f32_vec().expect("want"),
        1e-2,
    );
    assert_close(
        "mixed_addcmul_g1",
        &g1.to_f32_vec().expect("g1 vec"),
        &et1.grad().expect("et1 grad").to_f32_vec().expect("want"),
        1e-4,
    );
    assert_close(
        "mixed_addcmul_g2",
        &g2.to_f32_vec().expect("g2 vec"),
        &et2.grad().expect("et2 grad").to_f32_vec().expect("want"),
        1e-4,
    );
}

#[test]
fn amax_amin_aot_backward_propagates_nan_on_nan_slices() {
    // Row 0 contains NaN -> entire row gradient must be NaN (0.0 / 0.0), not 0.0.
    // Row 1 is clean with a 2-way tie -> even split [0.0, 0.5, 0.5].
    let x_max = Tensor::from_f32(&[f32::NAN, 1.0, 2.0, 3.0, 5.0, 5.0], &[2, 3], Device::Cpu)
        .expect("x_max");
    let mut gb_max = GraphBuilder::new();
    let ix = gb_max.input(x_max.shape().clone(), DType::F32);
    let am = gb_max.amax(ix, vec![1], false).expect("amax");
    let loss_max = gb_max
        .reduce(ReduceOp::Sum, am, vec![], false)
        .expect("sum");
    let train_max = compile_training_graph(gb_max.finish(loss_max).expect("finish"), vec![0])
        .expect("compile amax");
    let (_, grads_max, _) = train_max.run_step(&[&x_max]).expect("run amax");
    let gx_max = grads_max[0]
        .as_ref()
        .expect("amax grad")
        .to_f32_vec()
        .expect("vec");
    assert!(
        gx_max[0].is_nan(),
        "amax row 0[0] should be NaN: {gx_max:?}"
    );
    assert!(
        gx_max[1].is_nan(),
        "amax row 0[1] should be NaN: {gx_max:?}"
    );
    assert!(
        gx_max[2].is_nan(),
        "amax row 0[2] should be NaN: {gx_max:?}"
    );
    assert_close("amax_clean_row", &gx_max[3..6], &[0.0, 0.5, 0.5], 1e-6);

    let x_min = Tensor::from_f32(&[f32::NAN, 1.0, 2.0, 3.0, 1.0, 1.0], &[2, 3], Device::Cpu)
        .expect("x_min");
    let mut gb_min = GraphBuilder::new();
    let ix2 = gb_min.input(x_min.shape().clone(), DType::F32);
    let an = gb_min.amin(ix2, vec![1], false).expect("amin");
    let loss_min = gb_min
        .reduce(ReduceOp::Sum, an, vec![], false)
        .expect("sum");
    let train_min = compile_training_graph(gb_min.finish(loss_min).expect("finish"), vec![0])
        .expect("compile amin");
    let (_, grads_min, _) = train_min.run_step(&[&x_min]).expect("run amin");
    let gx_min = grads_min[0]
        .as_ref()
        .expect("amin grad")
        .to_f32_vec()
        .expect("vec");
    assert!(
        gx_min[0].is_nan(),
        "amin row 0[0] should be NaN: {gx_min:?}"
    );
    assert!(
        gx_min[1].is_nan(),
        "amin row 0[1] should be NaN: {gx_min:?}"
    );
    assert!(
        gx_min[2].is_nan(),
        "amin row 0[2] should be NaN: {gx_min:?}"
    );
    assert_close("amin_clean_row", &gx_min[3..6], &[0.0, 0.5, 0.5], 1e-6);

    // Global Amax over a NaN-contaminated tensor -> every gradient entry is NaN.
    let x_glob = Tensor::from_f32(&[f32::NAN, 1.0, 2.0], &[3], Device::Cpu).expect("x_glob");
    let mut gb_g = GraphBuilder::new();
    let ig = gb_g.input(x_glob.shape().clone(), DType::F32);
    let ag = gb_g.amax(ig, vec![], false).expect("global amax");
    let train_g =
        compile_training_graph(gb_g.finish(ag).expect("finish"), vec![0]).expect("compile g");
    let (_, grads_g, _) = train_g.run_step(&[&x_glob]).expect("run g");
    let gx_g = grads_g[0]
        .as_ref()
        .expect("global amax grad")
        .to_f32_vec()
        .expect("vec");
    assert!(
        gx_g.iter().all(|v| v.is_nan()),
        "global amax on NaN input should produce all NaNs: {gx_g:?}"
    );
}

#[test]
fn slice_backward_single_element_huge_step_avoids_dilation() {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu).expect("x");
    let mut gb = GraphBuilder::new();
    let ix = gb.input(x.shape().clone(), DType::F32);
    // 1-element slice at index 2 with huge step (would OOM or overflow if dilated).
    let sl = gb.slice(ix, 0, 2, 5, 1_000_000_000).expect("slice");
    let loss = gb.reduce(ReduceOp::Sum, sl, vec![], false).expect("sum");
    let train = compile_training_graph(gb.finish(loss).expect("finish"), vec![0]).expect("compile");
    let (out_loss, grads, _) = train.run_step(&[&x]).expect("run_step");
    assert_close(
        "slice_huge_step_loss",
        &[out_loss.item_f32().expect("loss")],
        &[3.0],
        1e-6,
    );
    let gx = grads[0].as_ref().expect("grad").to_f32_vec().expect("vec");
    assert_close(
        "slice_huge_step_grad",
        &gx,
        &[0.0, 0.0, 1.0, 0.0, 0.0],
        1e-6,
    );
}
