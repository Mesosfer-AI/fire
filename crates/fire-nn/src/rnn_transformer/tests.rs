use fire_tensor::Tensor;
use fire_types::{DType, Device, FireResult};

use super::*;
use crate::module::Module;

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(exp.iter()).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn gru_cell_exact_pytorch_formula_and_bidirectional_gru_names() -> FireResult<()> {
    // Explicit scalar hand-verification of PyTorch GRU formula:
    // H=1, I=1, x=0.5, h=0.25
    // W_ih=[0.4, -0.2, 0.8], b_ih=[0.1, 0.2, -0.3]
    // W_hh=[-0.5, 0.6, 0.3], b_hh=[0.05, -0.1, 0.4]
    let mut cell = GRUCell::new(1, 1, true, 1, Device::Cpu)?;
    cell.weight_ih =
        Tensor::from_f32(&[0.4, -0.2, 0.8], &[3, 1], Device::Cpu)?.with_requires_grad(true);
    cell.weight_hh =
        Tensor::from_f32(&[-0.5, 0.6, 0.3], &[3, 1], Device::Cpu)?.with_requires_grad(true);
    cell.bias_ih =
        Some(Tensor::from_f32(&[0.1, 0.2, -0.3], &[3], Device::Cpu)?.with_requires_grad(true));
    cell.bias_hh =
        Some(Tensor::from_f32(&[0.05, -0.1, 0.4], &[3], Device::Cpu)?.with_requires_grad(true));

    let x = Tensor::from_f32(&[0.5], &[1, 1], Device::Cpu)?.with_requires_grad(true);
    let h = Tensor::from_f32(&[0.25], &[1, 1], Device::Cpu)?.with_requires_grad(true);
    let hy = cell.forward_step(&x, Some(&h))?;

    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let i_r = 0.5 * 0.4 + 0.1;
    let i_z = 0.5 * -0.2 + 0.2;
    let i_n = 0.5 * 0.8 - 0.3;
    let h_r = 0.25 * -0.5 + 0.05;
    let h_z = 0.25 * 0.6 - 0.1;
    let h_n = 0.25 * 0.3 + 0.4;
    let r = sigmoid(i_r + h_r);
    let z = sigmoid(i_z + h_z);
    let n = (i_n + r * h_n).tanh();
    let exp_hy = (1.0 - z) * n + z * 0.25;
    assert!((hy.item_f32()? - exp_hy).abs() < 1e-6);

    hy.backward()?;
    assert!(x.grad().is_some() && h.grad().is_some() && cell.weight_ih.grad().is_some());

    // 2-layer bidirectional GRU parameter names + forward/backward + state_dict + to_device_dtype
    let mut gru = GRU::new(4, 3, 2, true, true, 0.0, true, 5, Device::Cpu)?;
    let names: Vec<String> = gru.named_parameters().into_iter().map(|(k, _)| k).collect();
    assert_eq!(names.len(), 16);
    assert!(names.contains(&"weight_ih_l0".to_string()));
    assert!(names.contains(&"weight_hh_l0_reverse".to_string()));
    assert!(names.contains(&"bias_hh_l1_reverse".to_string()));

    let seq =
        Tensor::deterministic_sin(&[2, 5, 4], 1.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let (out, h_n) = gru.forward_seq(&seq, None)?;
    assert_eq!(out.dims(), &[2, 5, 6]);
    assert_eq!(h_n.dims(), &[4, 2, 3]);
    out.sum_dims(&[], false)?
        .add(&h_n.sum_dims(&[], false)?)?
        .backward()?;
    assert!(seq.grad().is_some());
    for p in gru.parameters() {
        assert!(p.grad().is_some());
    }

    let sd = gru.state_dict();
    let mut gru2 = GRU::new(4, 3, 2, true, true, 0.0, true, 99, Device::Cpu)?;
    gru2.load_state_dict(&sd, true)?;
    let (out2, _) = gru2.forward_seq(&seq.detach(), None)?;
    assert_close("gru.sd", &out2.to_f32_vec()?, &out.to_f32_vec()?, 1e-6);

    gru.to_device_dtype(None, Some(DType::F64))?;
    assert_eq!(gru.fwd_cells[0].weight_ih.dtype(), DType::F64);
    Ok(())
}

#[test]
fn rnn_and_lstm_gate_order_bidirectional_and_gradients() -> FireResult<()> {
    // Explicit LSTM gate-order [i, f, g, o] check
    let mut lcell = LSTMCell::new(1, 1, true, 2, Device::Cpu)?;
    lcell.weight_ih =
        Tensor::from_f32(&[0.5, -0.3, 0.7, 0.2], &[4, 1], Device::Cpu)?.with_requires_grad(true);
    lcell.weight_hh =
        Tensor::from_f32(&[0.1, 0.4, -0.2, 0.6], &[4, 1], Device::Cpu)?.with_requires_grad(true);
    lcell.bias_ih =
        Some(Tensor::from_f32(&[0.1, 0.2, -0.1, 0.3], &[4], Device::Cpu)?.with_requires_grad(true));
    lcell.bias_hh = Some(
        Tensor::from_f32(&[-0.05, 0.15, 0.05, -0.1], &[4], Device::Cpu)?.with_requires_grad(true),
    );
    let x = Tensor::from_f32(&[1.0], &[1, 1], Device::Cpu)?.with_requires_grad(true);
    let h = Tensor::from_f32(&[0.5], &[1, 1], Device::Cpu)?.with_requires_grad(true);
    let c = Tensor::from_f32(&[-0.4], &[1, 1], Device::Cpu)?.with_requires_grad(true);
    let (hy, cy) = lcell.forward_step(&x, Some((&h, &c)))?;

    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let gi = sigmoid(0.5 + 0.05 + 0.1 - 0.05);
    let gf = sigmoid(-0.3 + 0.2 + 0.2 + 0.15);
    let gg = (0.7 - 0.1 - 0.1 + 0.05f32).tanh();
    let go = sigmoid(0.2 + 0.3 + 0.3 - 0.1);
    let exp_c = gf * -0.4 + gi * gg;
    let exp_h = go * exp_c.tanh();
    assert!((cy.item_f32()? - exp_c).abs() < 1e-6);
    assert!((hy.item_f32()? - exp_h).abs() < 1e-6);
    hy.add(&cy)?.backward()?;
    assert!(x.grad().is_some() && h.grad().is_some() && c.grad().is_some());

    // Bidirectional 2-layer LSTM
    let lstm = LSTM::new(3, 4, 2, true, false, 0.0, true, 7, Device::Cpu)?;
    assert_eq!(lstm.named_parameters().len(), 16);
    let inp =
        Tensor::deterministic_sin(&[4, 2, 3], 2.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let (out, (hn, cn)) = lstm.forward_seq(&inp, None)?;
    assert_eq!(out.dims(), &[4, 2, 8]);
    assert_eq!(hn.dims(), &[4, 2, 4]);
    assert_eq!(cn.dims(), &[4, 2, 4]);
    out.sum_dims(&[], false)?
        .add(&hn.sum_dims(&[], false)?)?
        .add(&cn.sum_dims(&[], false)?)?
        .backward()?;
    assert!(inp.grad().is_some());

    // Bidirectional RNN with ReLU
    let rnn = RNN::new(
        3,
        5,
        2,
        RNNNonlinearity::Relu,
        false,
        true,
        0.0,
        true,
        9,
        Device::Cpu,
    )?;
    assert_eq!(rnn.named_parameters().len(), 8);
    let inp_bf =
        Tensor::deterministic_sin(&[2, 4, 3], 3.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let (r_out, r_hn) = rnn.forward_seq(&inp_bf, None)?;
    assert_eq!(r_out.dims(), &[2, 4, 10]);
    assert_eq!(r_hn.dims(), &[4, 2, 5]);
    r_out.sum_dims(&[], false)?.backward()?;
    assert!(inp_bf.grad().is_some());
    Ok(())
}

#[test]
fn multihead_attention_and_full_transformer_encoder_decoder() -> FireResult<()> {
    // MultiheadAttention: causal mask, key_padding_mask, need_weights, parameter names
    let mha = MultiheadAttention::new(8, 2, 0.0, true, true, 13, Device::Cpu)?;
    let mha_names: Vec<String> = mha.named_parameters().into_iter().map(|(k, _)| k).collect();
    assert_eq!(
        mha_names,
        vec![
            "in_proj_weight",
            "in_proj_bias",
            "out_proj.weight",
            "out_proj.bias"
        ]
    );
    assert_eq!(mha.in_proj_weight.dims(), &[24, 8]);

    let q = Tensor::deterministic_sin(&[2, 4, 8], 4.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let kpm = Tensor::from_bool(
        &[false, false, false, true, false, false, true, true],
        &[2, 4],
        Device::Cpu,
    )?;
    let (out, weights) = mha.forward_qkv(&q, &q, &q, Some(&kpm), None, true, true)?;
    assert_eq!(out.dims(), &[2, 4, 8]);
    let w = weights.expect("attn_weights");
    assert_eq!(w.dims(), &[2, 4, 4]);
    // Row sums of attention weights must equal 1.0, and masked key positions must be 0.0
    let wv = w.to_f32_vec()?;
    assert!(wv[3].abs() < 1e-6); // batch 0, query 0, padded key col 3
    assert!(wv[1].abs() < 1e-6); // batch 0, query 0, causal future col 1
    assert!((wv[0] - 1.0).abs() < 1e-5); // batch 0, query 0 attends solely to key 0
    out.sum_dims(&[], false)?.backward()?;
    assert!(q.grad().is_some() && mha.in_proj_weight.grad().is_some());

    // Full Transformer (encoder + decoder, pre-norm & post-norm, generate_square_subsequent_mask)
    let mut tr = Transformer::new(
        8,
        2,
        2,
        2,
        16,
        0.0,
        TransformerActivation::Gelu,
        1e-5,
        true,
        true,
        19,
        Device::Cpu,
    )?;
    let src =
        Tensor::deterministic_sin(&[2, 5, 8], 5.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let tgt =
        Tensor::deterministic_sin(&[2, 3, 8], 6.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let tgt_mask = Transformer::generate_square_subsequent_mask(3, DType::F32, Device::Cpu)?;
    let out_tr = tr.forward_src_tgt(
        &src,
        &tgt,
        None,
        Some(&tgt_mask),
        None,
        None,
        None,
        None,
        false,
        false,
        false,
    )?;
    assert_eq!(out_tr.dims(), &[2, 3, 8]);
    out_tr.sum_dims(&[], false)?.backward()?;
    assert!(src.grad().is_some() && tgt.grad().is_some());
    for p in tr.parameters() {
        assert!(
            p.grad().is_some(),
            "every Transformer parameter must receive a gradient"
        );
    }

    // State-dict round-trip, eval mode, and dtype conversion
    let sd = tr.state_dict();
    let mut tr2 = Transformer::new(
        8,
        2,
        2,
        2,
        16,
        0.0,
        TransformerActivation::Gelu,
        1e-5,
        true,
        true,
        999,
        Device::Cpu,
    )?;
    let rep = tr2.load_state_dict(&sd, true)?;
    assert!(rep.missing_keys.is_empty() && rep.unexpected_keys.is_empty());
    let out_tr2 = tr2.forward_src_tgt(
        &src.detach(),
        &tgt.detach(),
        None,
        Some(&tgt_mask),
        None,
        None,
        None,
        None,
        false,
        false,
        false,
    )?;
    assert_close(
        "transformer.sd",
        &out_tr2.to_f32_vec()?,
        &out_tr.to_f32_vec()?,
        1e-5,
    );

    tr.eval();
    assert!(!tr.is_training());
    assert!(!tr.encoder.is_training());
    assert!(!tr.decoder.is_training());
    tr.to_device_dtype(None, Some(DType::F64))?;
    assert_eq!(
        tr.encoder.layers[0].self_attn.in_proj_weight.dtype(),
        DType::F64
    );
    assert_eq!(
        tr.decoder.layers[0].multihead_attn.in_proj_weight.dtype(),
        DType::F64
    );

    // Post-norm + batch_first=false ([S, B, E] / [T, B, E]) Transformer
    let tr_post = Transformer::new(
        8,
        2,
        1,
        1,
        16,
        0.0,
        TransformerActivation::Relu,
        1e-5,
        false,
        false,
        23,
        Device::Cpu,
    )?;
    let src_sbe =
        Tensor::deterministic_sin(&[4, 2, 8], 7.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let tgt_tbe =
        Tensor::deterministic_sin(&[3, 2, 8], 8.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let out_post = tr_post.forward_src_tgt(
        &src_sbe, &tgt_tbe, None, None, None, None, None, None, false, true, false,
    )?;
    assert_eq!(out_post.dims(), &[3, 2, 8]);
    out_post.sum_dims(&[], false)?.backward()?;
    assert!(src_sbe.grad().is_some() && tgt_tbe.grad().is_some());
    Ok(())
}

#[test]
fn multihead_attention_returns_post_dropout_weights_in_train_mode() -> FireResult<()> {
    let mut mha = MultiheadAttention::new(4, 1, 0.5, true, true, 41, Device::Cpu)?;
    let q = Tensor::deterministic_sin(&[2, 6, 4], 42.0, 0.5, Device::Cpu)?;

    // In train mode with dropout=0.5, returned weights must reflect dropped entries (zeros)
    // matching the post-dropout weights actually applied to V (PyTorch parity).
    mha.train(true);
    let (_, w_train) = mha.forward_qkv(&q, &q, &q, None, None, true, false)?;
    let wt = w_train.expect("train weights").to_f32_vec()?;
    assert!(
        wt.contains(&0.0),
        "post-dropout train attention weights must contain dropped zeros"
    );

    // In eval mode, dropout is disabled so all softmax weights stay strictly positive and sum to 1.
    mha.eval();
    let (_, w_eval) = mha.forward_qkv(&q, &q, &q, None, None, true, false)?;
    let we = w_eval.expect("eval weights").to_f32_vec()?;
    assert!(
        we.iter().all(|&v| v > 0.0),
        "eval attention weights must have no dropped entries"
    );
    for row in we.as_chunks::<6>().0 {
        let sum: f32 = row.iter().sum();
        assert!(
            (sum - 1.0).abs() < 1e-5,
            "eval row sum expected 1.0, got {sum}"
        );
    }
    Ok(())
}
