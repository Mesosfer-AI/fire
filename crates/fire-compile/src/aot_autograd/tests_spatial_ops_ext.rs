use fire_backend::cpu::spatial_ext::{
    ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device};

use super::compile_training_graph;
use super::tests_attn_moe_ext::{weighted_loss_eager, weighted_loss_graph};
use super::tests_core::assert_close;
use crate::ir::GraphBuilder;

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
