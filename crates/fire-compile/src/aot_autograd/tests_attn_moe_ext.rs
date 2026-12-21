use fire_backend::{BinaryOp, CrossEntropyOpts, ReduceOp, ReductionMode};
use fire_tensor::Tensor;
use fire_types::{DType, Device, Shape};

use super::bwd_attn_moe_ext::{build_alibi_bias, build_causal_additive_mask, upload_f64_slice};
use super::compile_training_graph;
use super::schedule_liveness::ext_aux_buffer_spec;
use super::tests_core::assert_close;
use crate::executor::CompiledGraph;
use crate::ir::{GraphBuilder, SymDim, ValueId};
use crate::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};

/// Weighted squared/linear scalar loss helper to make every element contribute non-uniformly.
pub(super) fn weighted_loss_graph(b: &mut GraphBuilder, y: ValueId, w: ValueId) -> ValueId {
    let prod = b.binary(BinaryOp::Mul, y, w).unwrap();
    b.reduce(ReduceOp::Sum, prod, vec![], false).unwrap()
}

pub(super) fn weighted_loss_eager(y: &Tensor, w: &Tensor) -> Tensor {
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
    let scale = upload_f64_slice(&[1.0 / (d as f64).sqrt()], &[1], q.dtype(), q.device()).unwrap();
    let scaled = qw.matmul(&ktw).unwrap().mul(&scale).unwrap();
    let mut scores = match score_mod_code {
        FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW => scaled,
        FLEX_SCORE_MOD_ALIBI => {
            let bias = build_alibi_bias(hq, hkv, tq, tk, grouped, q.dtype(), q.device()).unwrap();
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
    let compiled = compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2, 3]).unwrap();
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
    let esy =
        fire_tensor::scaled_grouped_mm(&esa, &esb, &esca, &escb, Some(&offs2), Some(&esbi), None)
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
        let compiled = compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2]).unwrap();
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
    let compiled = compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2, 3]).unwrap();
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
        let compiled = compile_training_graph(gb.finish(loss_id).unwrap(), vec![0, 1, 2]).unwrap();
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
            ext_aux_buffer_spec(flex_node),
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
        let compiled_trn = compile_training_graph(gb_trn.finish(lid).unwrap(), vec![0]).unwrap();

        for &dyn_b in &[5usize, 1usize] {
            let mut rt_theta_dims = ex_theta.to_vec();
            rt_theta_dims[0] = dyn_b;
            let mut rt_size = ex_size.to_vec();
            rt_size[0] = dyn_b;
            let mut rt_out_dims = ex_out.to_vec();
            rt_out_dims[0] = dyn_b;

            let theta =
                Tensor::deterministic_sin(&rt_theta_dims, 110.0 + dyn_b as f64, 0.5, Device::Cpu)
                    .unwrap();
            let w = Tensor::deterministic_sin(&rt_out_dims, 120.0 + dyn_b as f64, 0.4, Device::Cpu)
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
                ext_aux_buffer_spec(flex_node),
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
