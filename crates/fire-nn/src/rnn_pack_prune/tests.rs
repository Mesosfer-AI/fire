use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::*;
use crate::module::Module;
use crate::rnn_transformer::{RNNNonlinearity, GRU, LSTM, RNN};

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn pad_pack_unpack_roundtrip_and_autograd() -> FireResult<()> {
    let s0 =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let s1 = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let s2 = Tensor::from_f32(&[11.0, 12.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);

    let padded = pad_sequence(&[s0.clone(), s1.clone(), s2.clone()], true, -1.0)?;
    assert_eq!(padded.dims(), &[3, 3, 2]);
    assert_close(
        "pad_sequence",
        &padded.to_f32_vec()?,
        &[
            1.0, 2.0, 3.0, 4.0, -1.0, -1.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, -1.0, -1.0,
            -1.0, -1.0,
        ],
        1e-6,
    );

    let packed = pack_padded_sequence(&padded, &[2, 3, 1], true, false)?;
    assert_eq!(packed.batch_sizes, vec![3, 2, 1]);
    assert_eq!(packed.sorted_indices, Some(vec![1, 0, 2]));
    assert_eq!(packed.unsorted_indices, Some(vec![1, 0, 2]));
    assert_eq!(packed.data.dims(), &[6, 2]);

    let (unpacked, lens) = pad_packed_sequence(&packed, true, 0.0, Some(4))?;
    assert_eq!(lens, vec![2, 3, 1]);
    assert_eq!(unpacked.dims(), &[3, 4, 2]);

    // Weighted loss to verify autograd flows cleanly back to all 3 original sequences.
    let w_vals: Vec<f32> = (1..=24).map(|i| i as f32 * 0.1).collect();
    let w = Tensor::from_f32(&w_vals, &[3, 4, 2], Device::Cpu)?;
    unpacked.mul(&w)?.sum_dims(&[], false)?.backward()?;

    // s0 occupies batch 0, steps 0..2 -> w indices 0..4
    assert_close(
        "grad s0",
        &s0.grad().expect("s0 grad").to_f32_vec()?,
        &[0.1, 0.2, 0.3, 0.4],
        1e-5,
    );
    // s1 occupies batch 1, steps 0..3 -> w indices 8..14
    assert_close(
        "grad s1",
        &s1.grad().expect("s1 grad").to_f32_vec()?,
        &[0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
        1e-5,
    );
    // s2 occupies batch 2, step 0 -> w indices 16..18
    assert_close(
        "grad s2",
        &s2.grad().expect("s2 grad").to_f32_vec()?,
        &[1.7, 1.8],
        1e-5,
    );
    Ok(())
}

#[test]
fn pack_pad_rnn_matches_pytorch_golden_baseline() -> FireResult<()> {
    // Exact case `adv_pack_pad_rnn_unsorted` from `.migration/advanced_research/baseline.jsonl`!
    let s0 = Tensor::deterministic_sin(&[2, 3], 188.0, 0.7, Device::Cpu)?;
    let s1 = Tensor::deterministic_sin(&[4, 3], 189.0, 0.7, Device::Cpu)?;
    let s2 = Tensor::deterministic_sin(&[1, 3], 190.0, 0.7, Device::Cpu)?;
    let padded = pad_sequence(&[s0, s1, s2], true, 0.0)?;
    let packed = pack_padded_sequence(&padded, &[2, 4, 1], true, false)?;
    assert_eq!(packed.batch_sizes, vec![3, 2, 1, 1]);

    let w_ih = Tensor::deterministic_sin(&[2, 3], 191.0, 0.4, Device::Cpu)?;
    let w_hh = Tensor::deterministic_sin(&[2, 2], 192.0, 0.4, Device::Cpu)?;
    let b_ih = Tensor::deterministic_sin(&[2], 193.0, 0.1, Device::Cpu)?;
    let b_hh = Tensor::deterministic_sin(&[2], 194.0, 0.1, Device::Cpu)?;

    let rnn = RNN::new(
        3,
        2,
        1,
        RNNNonlinearity::Tanh,
        true,
        true,
        0.0,
        false,
        7,
        Device::Cpu,
    )?;
    no_grad(|| -> FireResult<()> {
        rnn.fwd_cells[0].weight_ih.copy_(&w_ih)?;
        rnn.fwd_cells[0].weight_hh.copy_(&w_hh)?;
        if let Some(ref b) = rnn.fwd_cells[0].bias_ih {
            b.copy_(&b_ih)?;
        }
        if let Some(ref b) = rnn.fwd_cells[0].bias_hh {
            b.copy_(&b_hh)?;
        }
        Ok(())
    })?;

    let (packed_out, _h_n) = rnn_forward_packed(&rnn, &packed, None)?;
    let (unpacked, out_lens) = pad_packed_sequence(&packed_out, true, 0.0, None)?;
    assert_eq!(out_lens, vec![2, 4, 1]);

    // Exact PyTorch 2.14.1 golden baseline values rounded to 3 decimals:
    let expected = [
        -0.256, 0.138, -0.084, -0.419, 0.0, 0.0, 0.0, 0.0, -0.09, -0.462, 0.198, -0.418, 0.067,
        -0.093, -0.183, 0.397, 0.034, -0.579, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    assert_close(
        "adv_pack_pad_rnn_unsorted",
        &unpacked.to_f32_vec()?,
        &expected,
        2e-3,
    );
    Ok(())
}

#[test]
fn packed_bidirectional_multilayer_lstm_and_gru_match_per_sequence() -> FireResult<()> {
    let s0 = Tensor::deterministic_sin(&[2, 3], 10.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let s1 = Tensor::deterministic_sin(&[4, 3], 11.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let s2 = Tensor::deterministic_sin(&[1, 3], 12.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let seqs = [s0.clone(), s1.clone(), s2.clone()];
    let lens = [2usize, 4, 1];

    let padded = pad_sequence(&seqs, true, 0.0)?;
    let packed = pack_padded_sequence(&padded, &lens, true, false)?;

    // 2-layer bidirectional LSTM with non-zero initial (h0, c0)
    let lstm = LSTM::new(3, 4, 2, true, true, 0.0, true, 42, Device::Cpu)?;
    let h0 =
        Tensor::deterministic_sin(&[4, 3, 4], 20.0, 0.5, Device::Cpu)?.with_requires_grad(true);
    let c0 =
        Tensor::deterministic_sin(&[4, 3, 4], 21.0, 0.5, Device::Cpu)?.with_requires_grad(true);

    let (p_out, (hn, cn)) = lstm_forward_packed(&lstm, &packed, Some((&h0, &c0)))?;
    let (u_out, out_lens) = pad_packed_sequence(&p_out, true, 0.0, None)?;
    assert_eq!(out_lens, vec![2, 4, 1]);
    assert_eq!(hn.dims(), &[4, 3, 4]);
    assert_eq!(cn.dims(), &[4, 3, 4]);

    for (i, seq) in seqs.iter().enumerate() {
        let h0_i = h0.narrow(1, i, 1)?;
        let c0_i = c0.narrow(1, i, 1)?;
        let (ref_o, (ref_h, ref_c)) = lstm.forward_seq(&seq.unsqueeze(0)?, Some((&h0_i, &c0_i)))?;
        let got_o = u_out.select(0, i as isize)?.narrow(0, 0, lens[i])?;
        let got_h = hn.narrow(1, i, 1)?;
        let got_c = cn.narrow(1, i, 1)?;
        assert_close(
            "bi-lstm out",
            &got_o.to_f32_vec()?,
            &ref_o.squeeze_dim(0)?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "bi-lstm h_n",
            &got_h.to_f32_vec()?,
            &ref_h.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "bi-lstm c_n",
            &got_c.to_f32_vec()?,
            &ref_c.to_f32_vec()?,
            1e-5,
        );
    }

    // Verify backward flows through packed LSTM to inputs, h0, c0, and weights.
    u_out
        .sum_dims(&[], false)?
        .add(&hn.sum_dims(&[], false)?)?
        .add(&cn.sum_dims(&[], false)?)?
        .backward()?;
    assert!(s0.grad().is_some());
    assert!(s1.grad().is_some());
    assert!(s2.grad().is_some());
    assert!(h0.grad().is_some());
    assert!(c0.grad().is_some());

    // 2-layer bidirectional GRU parity against single-sequence forward_seq
    let gru = GRU::new(3, 4, 2, true, true, 0.0, true, 99, Device::Cpu)?;
    let gh0 = Tensor::deterministic_sin(&[4, 3, 4], 30.0, 0.5, Device::Cpu)?;
    let padded_g = pad_sequence(&[s0.detach(), s1.detach(), s2.detach()], true, 0.0)?;
    let packed_g = pack_padded_sequence(&padded_g, &lens, true, false)?;
    let (gp_out, ghn) = gru_forward_packed(&gru, &packed_g, Some(&gh0))?;
    let (gu_out, _) = pad_packed_sequence(&gp_out, true, 0.0, None)?;
    for (i, seq) in seqs.iter().enumerate() {
        let h0_i = gh0.narrow(1, i, 1)?;
        let (ref_o, ref_h) = gru.forward_seq(&seq.detach().unsqueeze(0)?, Some(&h0_i))?;
        let got_o = gu_out.select(0, i as isize)?.narrow(0, 0, lens[i])?;
        let got_h = ghn.narrow(1, i, 1)?;
        assert_close(
            "bi-gru out",
            &got_o.to_f32_vec()?,
            &ref_o.squeeze_dim(0)?.to_f32_vec()?,
            1e-5,
        );
        assert_close(
            "bi-gru h_n",
            &got_h.to_f32_vec()?,
            &ref_h.to_f32_vec()?,
            1e-5,
        );
    }
    Ok(())
}

#[test]
fn pack_pad_validation_errors() -> FireResult<()> {
    let empty: &[Tensor] = &[];
    assert!(matches!(
        pad_sequence(empty, true, 0.0),
        Err(FireError::InvalidArgument(_))
    ));

    let x = Tensor::zeros(&[2, 4, 3], DType::F32, Device::Cpu)?;
    // Unsorted with enforce_sorted=true -> InvalidArgument
    assert!(matches!(
        pack_padded_sequence(&x, &[2, 4], true, true),
        Err(FireError::InvalidArgument(_))
    ));
    // Length 0 -> InvalidArgument
    assert!(matches!(
        pack_padded_sequence(&x, &[2, 0], true, true),
        Err(FireError::InvalidArgument(_))
    ));
    // Length > T_max -> InvalidArgument
    assert!(matches!(
        pack_padded_sequence(&x, &[5, 2], true, true),
        Err(FireError::InvalidArgument(_))
    ));
    // Mismatched lengths count -> InvalidArgument
    assert!(matches!(
        pack_padded_sequence(&x, &[2], true, true),
        Err(FireError::InvalidArgument(_))
    ));

    let packed = pack_padded_sequence(&x, &[4, 2], true, true)?;
    // total_length < max_seq_len -> InvalidArgument
    assert!(matches!(
        pad_packed_sequence(&packed, true, 0.0, Some(3)),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn prune_l1_ln_random_and_remove_match_pytorch_baselines() -> FireResult<()> {
    // 1. Exact golden baseline `adv_prune_l1_unstructured`
    let w1 = Tensor::from_f32(
        &[0.1, -0.9, 0.3, -0.05, 0.8, -0.2, 0.7, -0.4],
        &[2, 4],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let (p1, st1) = l1_unstructured(&w1, 0.5)?;
    assert_close(
        "l1_unstructured",
        &p1.to_f32_vec()?,
        &[0.0, -0.9, 0.0, 0.0, 0.8, 0.0, 0.7, -0.4],
        1e-6,
    );
    assert_eq!(st1.mask.sum_dims(&[], false)?.item_f32()? as usize, 4);
    // Autograd through pruned weight masks gradients to zero for pruned positions.
    p1.sum_dims(&[], false)?.backward()?;
    assert_close(
        "l1_unstructured grad",
        &w1.grad().expect("w1 grad").to_f32_vec()?,
        &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
        1e-6,
    );

    // 2. Exact golden baseline `adv_prune_ln_structured`
    let w2 = Tensor::from_f32(
        &[0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.3, 0.3, 0.3, 2.0, 2.0, 2.0],
        &[4, 3],
        Device::Cpu,
    )?;
    let (p2, st2) = ln_structured(&w2, 0.5, 2.0, 0)?;
    assert_close(
        "ln_structured",
        &p2.to_f32_vec()?,
        &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
        1e-6,
    );
    assert_eq!(st2.mask.dims(), &[4, 3]);
    assert_eq!(st2.mask.sum_dims(&[], false)?.item_f32()? as usize, 6);

    // 3. Round-half-to-even check matching PyTorch (5 * 0.5 = 2.5 -> 2 pruned, 3 kept)
    let w5 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
    let (_, st5) = l1_unstructured(&w5, 0.5)?;
    assert_eq!(st5.mask.sum_dims(&[], false)?.item_f32()? as usize, 3);

    // 4. random_unstructured determinism and exact count
    let mut rng_a = Generator::new(12345);
    let mut rng_b = Generator::new(12345);
    let (pr_a, st_a) = random_unstructured(&w2, 0.25, &mut rng_a)?;
    let (pr_b, st_b) = random_unstructured(&w2, 0.25, &mut rng_b)?;
    assert_eq!(st_a.mask.sum_dims(&[], false)?.item_f32()? as usize, 9);
    assert_close(
        "random deterministic",
        &pr_a.to_f32_vec()?,
        &pr_b.to_f32_vec()?,
        0.0,
    );
    assert_close(
        "random mask deterministic",
        &st_a.mask.to_f32_vec()?,
        &st_b.mask.to_f32_vec()?,
        0.0,
    );

    // 5. remove_prune permanently materializes orig * mask and preserves requires_grad
    let perm = remove_prune(&st1)?;
    assert!(perm.requires_grad());
    assert_close("remove_prune", &perm.to_f32_vec()?, &p1.to_f32_vec()?, 1e-6);

    // 6. Invalid amount errors
    assert!(matches!(
        l1_unstructured(&w2, 1.5),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        l1_unstructured(&w2, -0.1),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ln_structured(&w2, f64::NAN, 2.0, 0),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ln_structured(&w2, 0.5, f64::NAN, 0),
        Err(FireError::InvalidArgument(_))
    ));
    Ok(())
}

#[test]
fn live_igpu_zero_fallback_pack_pad_rnn_and_prune() -> FireResult<()> {
    if !fire_backend::igpu_is_available() {
        return Ok(());
    }

    // Build CPU reference RNN, LSTM, GRU and move clones onto iGPU.
    let rnn_cpu = RNN::new(
        3,
        4,
        2,
        RNNNonlinearity::Tanh,
        true,
        true,
        0.0,
        true,
        7,
        Device::Cpu,
    )?;
    let mut rnn_gpu = rnn_cpu.clone();
    rnn_gpu.to_device_dtype(Some(Device::Igpu), None)?;

    let lstm_cpu = LSTM::new(3, 4, 1, true, true, 0.0, true, 8, Device::Cpu)?;
    let mut lstm_gpu = lstm_cpu.clone();
    lstm_gpu.to_device_dtype(Some(Device::Igpu), None)?;

    let gru_cpu = GRU::new(3, 4, 1, true, true, 0.0, false, 9, Device::Cpu)?;
    let mut gru_gpu = gru_cpu.clone();
    gru_gpu.to_device_dtype(Some(Device::Igpu), None)?;

    let c0 = Tensor::deterministic_sin(&[2, 3], 70.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let c1 = Tensor::deterministic_sin(&[4, 3], 71.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let c2 = Tensor::deterministic_sin(&[1, 3], 72.0, 0.7, Device::Cpu)?.with_requires_grad(true);
    let cp = pack_padded_sequence(
        &pad_sequence(&[c0, c1, c2], true, 0.0)?,
        &[2, 4, 1],
        true,
        false,
    )?;
    let (cr_out, cr_hn) = rnn_forward_packed(&rnn_cpu, &cp, None)?;
    let (cr_unp, _) = pad_packed_sequence(&cr_out, true, 0.0, None)?;

    let g0 = Tensor::deterministic_sin(&[2, 3], 70.0, 0.7, Device::Igpu)?.with_requires_grad(true);
    let g1 = Tensor::deterministic_sin(&[4, 3], 71.0, 0.7, Device::Igpu)?.with_requires_grad(true);
    let g2 = Tensor::deterministic_sin(&[1, 3], 72.0, 0.7, Device::Igpu)?.with_requires_grad(true);
    let wg = Tensor::deterministic_sin(&[4, 3], 73.0, 1.0, Device::Igpu)?.with_requires_grad(true);

    let before = fire_backend::execution_stats();
    let gp = pack_padded_sequence(
        &pad_sequence(&[g0.clone(), g1.clone(), g2.clone()], true, 0.0)?,
        &[2, 4, 1],
        true,
        false,
    )?;
    let (gr_out, gr_hn) = rnn_forward_packed(&rnn_gpu, &gp, None)?;
    let (gr_unp, g_lens) = pad_packed_sequence(&gr_out, true, 0.0, None)?;
    assert_eq!(g_lens, vec![2, 4, 1]);
    gr_unp
        .sum_dims(&[], false)?
        .add(&gr_hn.sum_dims(&[], false)?)?
        .backward()?;

    let (gl_out, (gl_hn, gl_cn)) = lstm_forward_packed(&lstm_gpu, &gp, None)?;
    let _ = pad_packed_sequence(&gl_out, true, 0.0, None)?;
    let _ = (gl_hn, gl_cn);
    let (gg_out, _gg_hn) = gru_forward_packed(&gru_gpu, &gp, None)?;
    let _ = pad_packed_sequence(&gg_out, true, 0.0, None)?;

    let (p_l1, st_l1) = l1_unstructured(&wg, 0.5)?;
    let (p_ln, _st_ln) = ln_structured(&wg, 0.5, 2.0, 0)?;
    let mut rng = Generator::new(55);
    let (p_rnd, _st_rnd) = random_unstructured(&wg, 0.25, &mut rng)?;
    let _perm = remove_prune(&st_l1)?;
    p_l1.add(&p_ln)?
        .add(&p_rnd)?
        .sum_dims(&[], false)?
        .backward()?;

    let after = fire_backend::execution_stats();
    assert_eq!(
        after.cpu_fallback_ops - before.cpu_fallback_ops,
        0,
        "rnn_pack_prune triggered CPU fallback on iGPU"
    );
    assert_close(
        "iGPU vs CPU packed RNN out",
        &gr_unp.to_f32_vec()?,
        &cr_unp.to_f32_vec()?,
        1e-3,
    );
    assert_close(
        "iGPU vs CPU packed RNN h_n",
        &gr_hn.to_f32_vec()?,
        &cr_hn.to_f32_vec()?,
        1e-3,
    );
    Ok(())
}

#[test]
fn packed_multilayer_rnn_gru_lstm_dropout_train_vs_eval() -> FireResult<()> {
    let s0 = Tensor::deterministic_sin(&[4, 6], 110.0, 0.8, Device::Cpu)?;
    let s1 = Tensor::deterministic_sin(&[3, 6], 111.0, 0.8, Device::Cpu)?;
    let s2 = Tensor::deterministic_sin(&[2, 6], 112.0, 0.8, Device::Cpu)?;
    let padded = pad_sequence(&[s0, s1, s2], true, 0.0)?;
    let packed = pack_padded_sequence(&padded, &[4, 3, 2], true, false)?;

    // 1. 2-layer RNN with dropout=0.5
    let mut rnn = RNN::new(
        6,
        8,
        2,
        RNNNonlinearity::Tanh,
        true,
        true,
        0.5,
        false,
        17,
        Device::Cpu,
    )?;
    let (r_train1, _) = rnn_forward_packed(&rnn, &packed, None)?;
    let (r_train2, _) = rnn_forward_packed(&rnn, &packed, None)?;
    let r1 = r_train1.data.to_f32_vec()?;
    let r2 = r_train2.data.to_f32_vec()?;
    assert!(
        r1.iter().zip(&r2).any(|(a, b)| (a - b).abs() > 1e-5),
        "packed RNN train mode must sample distinct dropout masks across calls"
    );
    rnn.eval();
    let (r_eval1, _) = rnn_forward_packed(&rnn, &packed, None)?;
    let (r_eval2, _) = rnn_forward_packed(&rnn, &packed, None)?;
    assert_close(
        "packed RNN eval deterministic",
        &r_eval1.data.to_f32_vec()?,
        &r_eval2.data.to_f32_vec()?,
        0.0,
    );
    let rnn_nodrop = RNN::new(
        6,
        8,
        2,
        RNNNonlinearity::Tanh,
        true,
        true,
        0.0,
        false,
        17,
        Device::Cpu,
    )?;
    let (r_nodrop, _) = rnn_forward_packed(&rnn_nodrop, &packed, None)?;
    assert_close(
        "packed RNN eval matches zero dropout",
        &r_eval1.data.to_f32_vec()?,
        &r_nodrop.data.to_f32_vec()?,
        1e-6,
    );

    // 2. 2-layer GRU with dropout=0.5
    let mut gru = GRU::new(6, 8, 2, true, true, 0.5, false, 23, Device::Cpu)?;
    let (g_train1, _) = gru_forward_packed(&gru, &packed, None)?;
    let (g_train2, _) = gru_forward_packed(&gru, &packed, None)?;
    let g1 = g_train1.data.to_f32_vec()?;
    let g2 = g_train2.data.to_f32_vec()?;
    assert!(
        g1.iter().zip(&g2).any(|(a, b)| (a - b).abs() > 1e-5),
        "packed GRU train mode must sample distinct dropout masks across calls"
    );
    gru.eval();
    let (g_eval1, _) = gru_forward_packed(&gru, &packed, None)?;
    let (g_eval2, _) = gru_forward_packed(&gru, &packed, None)?;
    assert_close(
        "packed GRU eval deterministic",
        &g_eval1.data.to_f32_vec()?,
        &g_eval2.data.to_f32_vec()?,
        0.0,
    );
    let gru_nodrop = GRU::new(6, 8, 2, true, true, 0.0, false, 23, Device::Cpu)?;
    let (g_nodrop, _) = gru_forward_packed(&gru_nodrop, &packed, None)?;
    assert_close(
        "packed GRU eval matches zero dropout",
        &g_eval1.data.to_f32_vec()?,
        &g_nodrop.data.to_f32_vec()?,
        1e-6,
    );

    // 3. 2-layer LSTM with dropout=0.5
    let mut lstm = LSTM::new(6, 8, 2, true, true, 0.5, false, 31, Device::Cpu)?;
    let (l_train1, _) = lstm_forward_packed(&lstm, &packed, None)?;
    let (l_train2, _) = lstm_forward_packed(&lstm, &packed, None)?;
    let l1 = l_train1.data.to_f32_vec()?;
    let l2 = l_train2.data.to_f32_vec()?;
    assert!(
        l1.iter().zip(&l2).any(|(a, b)| (a - b).abs() > 1e-5),
        "packed LSTM train mode must sample distinct dropout masks across calls"
    );
    lstm.eval();
    let (l_eval1, _) = lstm_forward_packed(&lstm, &packed, None)?;
    let (l_eval2, _) = lstm_forward_packed(&lstm, &packed, None)?;
    assert_close(
        "packed LSTM eval deterministic",
        &l_eval1.data.to_f32_vec()?,
        &l_eval2.data.to_f32_vec()?,
        0.0,
    );
    let lstm_nodrop = LSTM::new(6, 8, 2, true, true, 0.0, false, 31, Device::Cpu)?;
    let (l_nodrop, _) = lstm_forward_packed(&lstm_nodrop, &packed, None)?;
    assert_close(
        "packed LSTM eval matches zero dropout",
        &l_eval1.data.to_f32_vec()?,
        &l_nodrop.data.to_f32_vec()?,
        1e-6,
    );
    Ok(())
}

#[test]
fn ln_structured_negative_n_preserves_nan_with_zero() -> FireResult<()> {
    // Row 0: [0.0, NaN] -> norm must remain NaN (sorted last by cmp_score_asc), NOT 0.0
    // Row 1: [0.0, 2.0] -> norm is 0.0 (smallest finite norm -> pruned first)
    // Row 2: [1.0, 1.0] -> norm is positive finite (~0.707)
    let w = Tensor::from_f32(&[0.0, f32::NAN, 0.0, 2.0, 1.0, 1.0], &[3, 2], Device::Cpu)?;
    let (_pruned, st) = ln_structured(&w, 1.0 / 3.0, -2.0, 0)?;
    // Exactly 1 row pruned: row 1 ([0.0, 2.0]) must be pruned, while row 0 ([0.0, NaN]) and row 2 are kept.
    assert_close(
        "ln_structured negative n NaN+zero mask",
        &st.mask.to_f32_vec()?,
        &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
        0.0,
    );
    Ok(())
}
