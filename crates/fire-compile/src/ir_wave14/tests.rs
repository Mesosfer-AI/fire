use fire_backend::cpu::spatial_ext::{
    ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_tensor::{grouped_mm, scaled_grouped_mm, Tensor};
use fire_types::{DType, Device, Shape};

use super::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};
use crate::executor::CompiledGraph;
use crate::ir::{GraphBuilder, ValueId};
use crate::liveness::plan_memory;
use crate::trace::trace_fn;

fn assert_close_f32(got: &Tensor, expected: &Tensor, tol: f32, label: &str) {
    assert_eq!(got.dims(), expected.dims(), "{label}: shape mismatch");
    assert_eq!(got.dtype(), expected.dtype(), "{label}: dtype mismatch");
    let gv = got.to_f32_vec().expect("got vec");
    let ev = expected.to_f32_vec().expect("exp vec");
    assert_eq!(gv.len(), ev.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in gv.iter().zip(&ev).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}: elem {i} mismatch: got {a}, expected {b} (tol {tol})"
        );
    }
}

#[test]
fn wave14_grouped_mm_and_scaled_grouped_mm_forward_parity() {
    let a = Tensor::from_f32(
        &(0..24).map(|i| (i as f32 - 10.0) * 0.1).collect::<Vec<_>>(),
        &[2, 3, 4],
        Device::Cpu,
    )
    .unwrap();
    let b = Tensor::from_f32(
        &(0..40)
            .map(|i| (i as f32 - 20.0) * 0.05)
            .collect::<Vec<_>>(),
        &[2, 4, 5],
        Device::Cpu,
    )
    .unwrap();
    let bias = Tensor::from_f32(&[0.1; 10], &[2, 5], Device::Cpu).unwrap();

    let g = trace_fn(&[&a, &b, &bias], |ins| {
        Ok(vec![ins[0].grouped_mm(&ins[1], None, Some(&ins[2]))?])
    })
    .unwrap();
    let cg = CompiledGraph::compile(g, Device::Cpu).unwrap();
    let out = cg.run(&[&a, &b, &bias]).unwrap();
    let eager = grouped_mm(&a, &b, None, Some(&bias), None).unwrap();
    assert_close_f32(&out, &eager, 1e-5, "grouped_mm");

    // Ragged 2D x 3D ScaledGroupedMm with offs and per-group scales.
    let a2 = Tensor::from_f32(
        &(0..20).map(|i| (i as f32 - 5.0) * 0.1).collect::<Vec<_>>(),
        &[5, 4],
        Device::Cpu,
    )
    .unwrap();
    let offs = Tensor::from_i32(&[2, 5], &[2], Device::Cpu).unwrap();
    let sa = Tensor::from_f32(&[0.5, 1.5], &[2], Device::Cpu).unwrap();
    let sb = Tensor::from_f32(&[2.0, 0.25], &[2], Device::Cpu).unwrap();
    let gs = trace_fn(&[&a2, &b, &sa, &sb, &offs, &bias], |ins| {
        Ok(vec![ins[0].scaled_grouped_mm(
            &ins[1],
            &ins[2],
            &ins[3],
            Some(&ins[4]),
            Some(&ins[5]),
        )?])
    })
    .unwrap();
    let cgs = CompiledGraph::compile(gs, Device::Cpu).unwrap();
    let out_s = cgs.run(&[&a2, &b, &sa, &sb, &offs, &bias]).unwrap();
    let eager_s = scaled_grouped_mm(&a2, &b, &sa, &sb, Some(&offs), Some(&bias), None).unwrap();
    assert_close_f32(&out_s, &eager_s, 1e-5, "scaled_grouped_mm");
}

#[test]
fn wave14_rope_linear_ce_and_flex_attention_forward_parity() {
    // 3. RoPE (both [T, D/2] half-split and [1, 1, T, D] full-dim tables)
    let x = Tensor::from_f32(
        &(0..32).map(|i| (i as f32 - 16.0) * 0.1).collect::<Vec<_>>(),
        &[1, 2, 4, 4],
        Device::Cpu,
    )
    .unwrap();
    let mut cos_vals = Vec::new();
    let mut sin_vals = Vec::new();
    for pos in 0..4 {
        for k in 0..2 {
            let angle = (pos as f32) / 10000.0f32.powf((2 * k) as f32 / 4.0);
            cos_vals.push(angle.cos());
            sin_vals.push(angle.sin());
        }
    }
    let cos = Tensor::from_f32(&cos_vals, &[4, 2], Device::Cpu).unwrap();
    let sin = Tensor::from_f32(&sin_vals, &[4, 2], Device::Cpu).unwrap();
    let g_rope = trace_fn(&[&x, &cos, &sin], |ins| {
        Ok(vec![ins[0].rope(&ins[1], &ins[2])?])
    })
    .unwrap();
    let out_rope = CompiledGraph::compile(g_rope, Device::Cpu)
        .unwrap()
        .run(&[&x, &cos, &sin])
        .unwrap();
    let x1 = x.narrow(3, 0, 2).unwrap();
    let x2 = x.narrow(3, 2, 2).unwrap();
    let c4 = cos.reshape(&[1, 1, 4, 2]).unwrap();
    let s4 = sin.reshape(&[1, 1, 4, 2]).unwrap();
    let y1 = x1.mul(&c4).unwrap().sub(&x2.mul(&s4).unwrap()).unwrap();
    let y2 = x2.mul(&c4).unwrap().add(&x1.mul(&s4).unwrap()).unwrap();
    let eager_rope = Tensor::cat(&[&y1, &y2], 3).unwrap();
    assert_close_f32(&out_rope, &eager_rope, 1e-5, "rope_half");

    // Full-dim [T, D] RoPE table produces identical output.
    let cos_full = Tensor::cat(&[&cos, &cos], 1).unwrap();
    let sin_full = Tensor::cat(&[&sin, &sin], 1).unwrap();
    let g_rope_full = trace_fn(&[&x, &cos_full, &sin_full], |ins| {
        Ok(vec![ins[0].rope(&ins[1], &ins[2])?])
    })
    .unwrap();
    let out_rope_full = CompiledGraph::compile(g_rope_full, Device::Cpu)
        .unwrap()
        .run(&[&x, &cos_full, &sin_full])
        .unwrap();
    assert_close_f32(&out_rope_full, &eager_rope, 1e-5, "rope_full");

    // 4. LinearCrossEntropy
    let hidden = Tensor::from_f32(
        &[
            0.3, -0.2, 0.5, 0.1, -0.4, 0.8, 0.2, -0.7, 0.6, 0.0, 0.1, -0.3,
        ],
        &[3, 4],
        Device::Cpu,
    )
    .unwrap();
    let weight = Tensor::from_f32(
        &(0..20)
            .map(|i| (i as f32 - 10.0) * 0.05)
            .collect::<Vec<_>>(),
        &[5, 4],
        Device::Cpu,
    )
    .unwrap();
    let bias = Tensor::from_f32(&[0.1, -0.1, 0.2, 0.0, -0.2], &[5], Device::Cpu).unwrap();
    let targets = Tensor::from_i32(&[1, -100, 3], &[3], Device::Cpu).unwrap();
    let g_lce = trace_fn(&[&hidden, &weight, &bias, &targets], |ins| {
        Ok(vec![ins[0].linear_cross_entropy(
            &ins[1],
            Some(&ins[2]),
            &ins[3],
            Some(-100),
            0.1,
        )?])
    })
    .unwrap();
    let out_lce = CompiledGraph::compile(g_lce, Device::Cpu)
        .unwrap()
        .run(&[&hidden, &weight, &bias, &targets])
        .unwrap();
    let eager_lce = hidden
        .fused_linear_cross_entropy(
            &weight,
            Some(&bias),
            &targets,
            CrossEntropyOpts {
                ignore_index: -100,
                reduction: ReductionMode::Mean,
                label_smoothing: 0.1,
            },
            3,
        )
        .unwrap();
    assert_close_f32(&out_lce, &eager_lce, 1e-5, "linear_cross_entropy");

    // 5. FlexAttention across all 6 IR score_mod codes (including GQA)
    let q = Tensor::from_f32(
        &(0..64)
            .map(|i| ((i as f32) * 0.13).sin())
            .collect::<Vec<_>>(),
        &[1, 4, 4, 4],
        Device::Cpu,
    )
    .unwrap();
    let k = Tensor::from_f32(
        &(0..32)
            .map(|i| ((i as f32) * 0.17).cos())
            .collect::<Vec<_>>(),
        &[1, 2, 4, 4],
        Device::Cpu,
    )
    .unwrap();
    let v = Tensor::from_f32(
        &(0..32)
            .map(|i| ((i as f32) * 0.11).sin())
            .collect::<Vec<_>>(),
        &[1, 2, 4, 4],
        Device::Cpu,
    )
    .unwrap();
    for &(code, param, window) in &[
        (FLEX_SCORE_MOD_NOOP, 0.0, 0),
        (FLEX_SCORE_MOD_CAUSAL, 0.0, 0),
        (FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, 2),
        (FLEX_SCORE_MOD_ALIBI, 0.0, 0),
        (FLEX_SCORE_MOD_SOFTCAP, 30.0, 0),
        (FLEX_SCORE_MOD_SOFTCAP_CAUSAL, 30.0, 0),
    ] {
        let gf = trace_fn(&[&q, &k, &v], |ins| {
            Ok(vec![ins[0].flex_attention(
                &ins[1], &ins[2], code, param, window, true,
            )?])
        })
        .unwrap();
        let out_f = CompiledGraph::compile(gf, Device::Cpu)
            .unwrap()
            .run(&[&q, &k, &v])
            .unwrap();
        assert_eq!(out_f.dims(), &[1, 4, 4, 4]);
        assert!(
            out_f.to_f32_vec().unwrap().iter().all(|v| v.is_finite()),
            "FlexAttention code {code} produced non-finite value"
        );
        if code == FLEX_SCORE_MOD_NOOP || code == FLEX_SCORE_MOD_CAUSAL {
            let g_sdpa = trace_fn(&[&q, &k, &v], |ins| {
                Ok(vec![ins[0].sdpa(
                    &ins[1],
                    &ins[2],
                    code == FLEX_SCORE_MOD_CAUSAL,
                    true,
                )?])
            })
            .unwrap();
            let exp_sdpa = CompiledGraph::compile(g_sdpa, Device::Cpu)
                .unwrap()
                .run(&[&q, &k, &v])
                .unwrap();
            assert_close_f32(&out_f, &exp_sdpa, 1e-5, "flex_attention_vs_sdpa");
        }
    }
}

#[test]
fn wave14_spatial_and_pooling_ops_forward_parity() {
    // 6. ConvTranspose1d
    let x1 = Tensor::from_f32(
        &(0..12).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
        &[1, 2, 6],
        Device::Cpu,
    )
    .unwrap();
    let w1 = Tensor::from_f32(
        &(0..18).map(|i| (i as f32 - 9.0) * 0.1).collect::<Vec<_>>(),
        &[2, 3, 3],
        Device::Cpu,
    )
    .unwrap();
    let b1 = Tensor::from_f32(&[0.1, -0.2, 0.3], &[3], Device::Cpu).unwrap();
    let g1 = trace_fn(&[&x1, &w1, &b1], |ins| {
        Ok(vec![ins[0].conv_transpose1d(
            &ins[1],
            Some(&ins[2]),
            2,
            1,
            1,
            1,
            1,
        )?])
    })
    .unwrap();
    let out1 = CompiledGraph::compile(g1, Device::Cpu)
        .unwrap()
        .run(&[&x1, &w1, &b1])
        .unwrap();
    let exp1 = x1
        .conv_transpose1d(
            &w1,
            Some(&b1),
            ConvTranspose1dParams {
                stride: 2,
                padding: 1,
                output_padding: 1,
                dilation: 1,
                groups: 1,
            },
        )
        .unwrap();
    assert_close_f32(&out1, &exp1, 1e-5, "conv_transpose1d");

    // 7. ConvTranspose2d
    let x2 = Tensor::from_f32(
        &(0..18).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
        &[1, 2, 3, 3],
        Device::Cpu,
    )
    .unwrap();
    let w2 = Tensor::from_f32(
        &(0..36)
            .map(|i| (i as f32 - 18.0) * 0.05)
            .collect::<Vec<_>>(),
        &[2, 2, 3, 3],
        Device::Cpu,
    )
    .unwrap();
    let b2 = Tensor::from_f32(&[0.2, -0.1], &[2], Device::Cpu).unwrap();
    let g2 = trace_fn(&[&x2, &w2, &b2], |ins| {
        Ok(vec![ins[0].conv_transpose2d(
            &ins[1],
            Some(&ins[2]),
            [2, 2],
            [1, 1],
            [1, 1],
            [1, 1],
            1,
        )?])
    })
    .unwrap();
    let out2 = CompiledGraph::compile(g2, Device::Cpu)
        .unwrap()
        .run(&[&x2, &w2, &b2])
        .unwrap();
    let exp2 = x2
        .conv_transpose2d(
            &w2,
            Some(&b2),
            ConvTranspose2dParams {
                stride: [2, 2],
                padding: [1, 1],
                output_padding: [1, 1],
                dilation: [1, 1],
                groups: 1,
            },
        )
        .unwrap();
    assert_close_f32(&out2, &exp2, 1e-5, "conv_transpose2d");

    // 8. ConvTranspose3d
    let x3 = Tensor::from_f32(
        &(0..16).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
        &[1, 2, 2, 2, 2],
        Device::Cpu,
    )
    .unwrap();
    let w3 = Tensor::from_f32(
        &(0..32)
            .map(|i| (i as f32 - 16.0) * 0.05)
            .collect::<Vec<_>>(),
        &[2, 2, 2, 2, 2],
        Device::Cpu,
    )
    .unwrap();
    let g3 = trace_fn(&[&x3, &w3], |ins| {
        Ok(vec![ins[0].conv_transpose3d(
            &ins[1],
            None,
            [1, 1, 1],
            [0, 0, 0],
            [0, 0, 0],
            [1, 1, 1],
            1,
        )?])
    })
    .unwrap();
    let out3 = CompiledGraph::compile(g3, Device::Cpu)
        .unwrap()
        .run(&[&x3, &w3])
        .unwrap();
    let exp3 = x3
        .conv_transpose3d(&w3, None, ConvTranspose3dParams::default())
        .unwrap();
    assert_close_f32(&out3, &exp3, 1e-5, "conv_transpose3d");

    // 9. InstanceNorm (4D)
    let in_w = Tensor::from_f32(&[1.2, 0.8], &[2], Device::Cpu).unwrap();
    let in_b = Tensor::from_f32(&[0.1, -0.3], &[2], Device::Cpu).unwrap();
    let gin = trace_fn(&[&x2, &in_w, &in_b], |ins| {
        Ok(vec![ins[0].instance_norm(
            Some(&ins[1]),
            Some(&ins[2]),
            1e-5,
        )?])
    })
    .unwrap();
    let out_in = CompiledGraph::compile(gin, Device::Cpu)
        .unwrap()
        .run(&[&x2, &in_w, &in_b])
        .unwrap();
    let exp_in = x2
        .instance_norm(None, None, Some(&in_w), Some(&in_b), true, 0.1, 1e-5)
        .unwrap();
    assert_close_f32(&out_in, &exp_in, 1e-5, "instance_norm");

    // InstanceNorm (5D volumetric)
    let gin5 = trace_fn(&[&x3], |ins| {
        Ok(vec![ins[0].instance_norm(None, None, 1e-5)?])
    })
    .unwrap();
    let out_in5 = CompiledGraph::compile(gin5, Device::Cpu)
        .unwrap()
        .run(&[&x3])
        .unwrap();
    let exp_in5 = x3
        .instance_norm3d(None, None, None, None, true, 0.1, 1e-5)
        .unwrap();
    assert_close_f32(&out_in5, &exp_in5, 1e-5, "instance_norm3d");

    // 10. AdaptiveMaxPool2d
    let x4 = Tensor::from_f32(
        &(0..32).map(|i| ((i * 7) % 19) as f32).collect::<Vec<_>>(),
        &[1, 2, 4, 4],
        Device::Cpu,
    )
    .unwrap();
    let gmp = trace_fn(&[&x4], |ins| Ok(vec![ins[0].adaptive_max_pool2d([2, 2])?])).unwrap();
    let out_mp = CompiledGraph::compile(gmp, Device::Cpu)
        .unwrap()
        .run(&[&x4])
        .unwrap();
    let (exp_mp, _) = x4.adaptive_max_pool2d([2, 2]).unwrap();
    assert_close_f32(&out_mp, &exp_mp, 1e-5, "adaptive_max_pool2d");

    // 11. AffineGrid
    let theta =
        Tensor::from_f32(&[1.0, 0.0, 0.1, 0.0, 1.0, -0.2], &[1, 2, 3], Device::Cpu).unwrap();
    let gag = trace_fn(&[&theta], |ins| {
        Ok(vec![ins[0].affine_grid(&[1, 2, 3, 4], false)?])
    })
    .unwrap();
    let out_ag = CompiledGraph::compile(gag, Device::Cpu)
        .unwrap()
        .run(&[&theta])
        .unwrap();
    let exp_ag = theta.affine_grid(&[1, 2, 3, 4], false).unwrap();
    assert_close_f32(&out_ag, &exp_ag, 1e-5, "affine_grid");
}

#[test]
fn wave14_remaining_13_ops_forward_parity() {
    // 12. Cdist
    let c1 = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3], Device::Cpu).unwrap();
    let c2 = Tensor::from_f32(
        &[1.0, 1.0, 1.0, 2.0, 0.0, -1.0, 3.0, 4.0, 5.0],
        &[3, 3],
        Device::Cpu,
    )
    .unwrap();
    let g = trace_fn(&[&c1, &c2], |ins| Ok(vec![ins[0].cdist(&ins[1], 2.0)?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&c1, &c2])
        .unwrap();
    assert_close_f32(&out, &c1.cdist(&c2, 2.0).unwrap(), 1e-5, "cdist");

    // 13. Kron
    let ka = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
    let kb = Tensor::from_f32(&[0.5, -1.0, 2.0, 0.25], &[2, 2], Device::Cpu).unwrap();
    let g = trace_fn(&[&ka, &kb], |ins| Ok(vec![ins[0].kron(&ins[1])?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&ka, &kb])
        .unwrap();
    assert_close_f32(&out, &ka.kron(&kb).unwrap(), 1e-5, "kron");

    // 14. Unfold
    let u = Tensor::from_f32(
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
        &[2, 6],
        Device::Cpu,
    )
    .unwrap();
    let g = trace_fn(&[&u], |ins| Ok(vec![ins[0].unfold(1, 3, 2)?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&u])
        .unwrap();
    assert_close_f32(&out, &u.unfold(1, 3, 2).unwrap(), 1e-5, "unfold");

    // 15. Cumsum
    let g = trace_fn(&[&u], |ins| Ok(vec![ins[0].cumsum(1)?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&u])
        .unwrap();
    assert_close_f32(&out, &u.cumsum(1).unwrap(), 1e-5, "cumsum");

    // 16. Topk
    let tk = Tensor::from_f32(
        &[3.0, 1.0, 4.0, 1.5, 5.0, 2.0, 9.0, -1.0],
        &[2, 4],
        Device::Cpu,
    )
    .unwrap();
    let g = trace_fn(&[&tk], |ins| Ok(vec![ins[0].topk(2, 1, true)?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&tk])
        .unwrap();
    assert_close_f32(&out, &tk.topk(2, 1, true, true).unwrap().0, 1e-5, "topk");

    // 17. ScatterAdd
    let base = Tensor::from_f32(&[1.0; 6], &[2, 3], Device::Cpu).unwrap();
    let idx = Tensor::from_i32(&[0, 2, 0, 1, 1, 2], &[2, 3], Device::Cpu).unwrap();
    let src = Tensor::from_f32(&[0.5, 1.5, 2.0, -1.0, 3.0, 0.25], &[2, 3], Device::Cpu).unwrap();
    let g = trace_fn(&[&base, &idx, &src], |ins| {
        Ok(vec![ins[0].scatter_add(1, &ins[1], &ins[2])?])
    })
    .unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&base, &idx, &src])
        .unwrap();
    assert_close_f32(
        &out,
        &base.scatter_add(1, &idx, &src).unwrap(),
        1e-5,
        "scatter_add",
    );

    // 18 & 19. Triu & Tril
    let m = Tensor::from_f32(
        &(1..=9).map(|i| i as f32).collect::<Vec<_>>(),
        &[3, 3],
        Device::Cpu,
    )
    .unwrap();
    let g = trace_fn(&[&m], |ins| Ok(vec![ins[0].triu(1)?, ins[0].tril(-1)?])).unwrap();
    let outs = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run_multi(&[&m])
        .unwrap();
    assert_close_f32(&outs[0], &m.triu(1).unwrap(), 1e-5, "triu");
    assert_close_f32(&outs[1], &m.tril(-1).unwrap(), 1e-5, "tril");

    // 20. MaskedFill
    let mask = Tensor::from_bool(
        &[true, false, true, false, true, false, false, false, true],
        &[3, 3],
        Device::Cpu,
    )
    .unwrap();
    let g = trace_fn(&[&m, &mask], |ins| {
        Ok(vec![ins[0].masked_fill(&ins[1], -9.0)?])
    })
    .unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&m, &mask])
        .unwrap();
    assert_close_f32(
        &out,
        &m.masked_fill(&mask, -9.0).unwrap(),
        1e-5,
        "masked_fill",
    );

    // 21. Roll (axis roll & flat roll)
    let g = trace_fn(&[&m], |ins| {
        let r1 = ins[0].roll(&[1, -1], &[0, 1])?;
        let r2 = ins[0].roll(&[2], &[])?;
        Ok(vec![r1, r2])
    })
    .unwrap();
    let outs = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run_multi(&[&m])
        .unwrap();
    assert_close_f32(
        &outs[0],
        &m.roll(&[1, -1], Some(&[0, 1])).unwrap(),
        1e-5,
        "roll_dims",
    );
    assert_close_f32(&outs[1], &m.roll(&[2], None).unwrap(), 1e-5, "roll_flat");

    // 22. Flip
    let g = trace_fn(&[&m], |ins| Ok(vec![ins[0].flip(&[0, 1])?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&m])
        .unwrap();
    assert_close_f32(&out, &m.flip(&[0, 1]).unwrap(), 1e-5, "flip");

    // 23. RepeatInterleave
    let g = trace_fn(&[&m], |ins| Ok(vec![ins[0].repeat_interleave(2, 1)?])).unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&m])
        .unwrap();
    assert_close_f32(
        &out,
        &m.repeat_interleave(2, 1).unwrap(),
        1e-5,
        "repeat_interleave",
    );

    // 24. Addcdiv
    let t1 = Tensor::from_f32(&[2.0, 4.0, 6.0], &[3, 1], Device::Cpu).unwrap();
    let t2 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu).unwrap();
    let g = trace_fn(&[&m, &t1, &t2], |ins| {
        Ok(vec![ins[0].addcdiv(&ins[1], &ins[2], 0.5)?])
    })
    .unwrap();
    let out = CompiledGraph::compile(g, Device::Cpu)
        .unwrap()
        .run(&[&m, &t1, &t2])
        .unwrap();
    assert_close_f32(&out, &m.addcdiv(&t1, &t2, 0.5).unwrap(), 1e-5, "addcdiv");
}

#[test]
fn wave14_liveness_and_operand_remapping_cover_all_new_ops() {
    let mut gb = GraphBuilder::new();
    let x = gb.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
    let cos = gb.input(Shape::new(&[4, 2]), DType::F32);
    let sin = gb.input(Shape::new(&[4, 2]), DType::F32);
    let mask = gb.input(Shape::new(&[1, 2, 4, 4]), DType::Bool);

    let r = gb.rope(x, cos, sin).unwrap();
    let attn = gb
        .flex_attention(r, r, r, FLEX_SCORE_MOD_CAUSAL, 0.0, 0, false)
        .unwrap();
    let norm = gb.instance_norm(attn, None, None, 1e-5).unwrap();
    let masked = gb.masked_fill(norm, mask, 0.0).unwrap();
    let upper = gb.triu(masked, 0).unwrap();
    let rolled = gb.roll(upper, vec![1], vec![3]).unwrap();
    let flipped = gb.flip(rolled, vec![2]).unwrap();
    let csum = gb.cumsum(flipped, 3).unwrap();
    let graph = gb.finish(csum).unwrap();

    let plan = plan_memory(&graph);
    assert_eq!(plan.stats.num_ssa_intermediates, 8);
    assert!(
        plan.stats.num_allocated_slots < plan.stats.num_ssa_intermediates,
        "expected slot reuse across sequential Wave 14 ops: {:?}",
        plan.stats
    );
    assert!(plan.release_after_step[attn].contains(&r));
    assert!(plan.release_after_step[norm].contains(&attn));
    assert!(plan.release_after_step[masked].contains(&norm));
    assert!(plan.release_after_step[upper].contains(&masked));
    assert!(plan.release_after_step[rolled].contains(&upper));
    assert!(plan.release_after_step[flipped].contains(&rolled));
    assert!(plan.release_after_step[csum].contains(&flipped));

    // Verify remap_operands shifts every operand id by +100 consistently with for_each_operand.
    for node in &graph.nodes {
        if node.is_input() {
            continue;
        }
        let orig_inputs = node.op.inputs();
        let remapped = node.op.remap_operands(|id| id + 100);
        let shifted: Vec<ValueId> = orig_inputs.iter().map(|&id| id + 100).collect();
        assert_eq!(remapped.inputs(), shifted);
    }
}

#[test]
fn wave14_graph_builder_rejects_invalid_shapes_dtypes_and_params() {
    let mut gb = GraphBuilder::new();
    let q = gb.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
    let odd = gb.input(Shape::new(&[1, 2, 4, 3]), DType::F32);
    let cos = gb.input(Shape::new(&[4, 2]), DType::F32);
    let sin = gb.input(Shape::new(&[4, 2]), DType::F32);
    let non_bool = gb.input(Shape::new(&[1, 2, 4, 4]), DType::I32);

    assert!(gb.rope(odd, cos, sin).is_err());
    assert!(gb
        .flex_attention(q, q, q, FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, 0, false)
        .is_err());
    assert!(gb
        .flex_attention(q, q, q, FLEX_SCORE_MOD_SOFTCAP, 0.0, 0, false)
        .is_err());
    assert!(gb.flex_attention(q, q, q, 99, 0.0, 0, false).is_err());
    assert!(gb.masked_fill(q, non_bool, 0.0).is_err());
}
