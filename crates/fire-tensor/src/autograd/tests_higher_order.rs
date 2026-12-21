use fire_types::{DType, Device, FireError, FireResult, Shape};

use super::tests_core::assert_close;
use super::{
    debug_consumed_tracker_has_id, debug_force_consumed_gc_and_len, grad_ext, inference_mode,
    no_grad, reduce_grad_to_shape,
};
use crate::tensor::Tensor;

fn deterministic_sin_weight(shape: &[usize], dtype: DType, device: Device) -> FireResult<Tensor> {
    let numel: usize = shape.iter().product();
    let vals: Vec<f32> = (0..numel)
        .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
        .collect();
    Tensor::from_f32(&vals, shape, device)?.to_dtype(dtype)
}

#[test]
fn create_graph_cubic_matches_pytorch_baseline_and_third_order() -> FireResult<()> {
    // Matches `hp_autograd_create_graph_cubic` (seed=450, scale=1.2).
    let x = Tensor::deterministic_sin(&[2, 3], 450.0, 1.2, Device::Cpu)?.with_requires_grad(true);
    let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
    let g1_list = grad_ext(
        std::slice::from_ref(&y),
        std::slice::from_ref(&x),
        None,
        false,
        true,
        false,
    )?;
    let g1 = g1_list[0].as_ref().expect("g1");
    assert!(g1.requires_grad());

    let wg = deterministic_sin_weight(g1.dims(), g1.dtype(), g1.device())?;
    let g2_list = grad_ext(
        &[g1.mul(&wg)?.sum_dims(&[], false)?],
        std::slice::from_ref(&x),
        None,
        false,
        false,
        false,
    )?;
    let g2 = g2_list[0].as_ref().expect("g2");
    assert!(!g2.requires_grad());

    assert!((y.item_f32()? - 4.853).abs() < 2e-3);
    assert_close(
        "cubic.grad1",
        &g1.to_f32_vec()?,
        &[0.02, 0.382, 1.674, 3.22, 4.212, 4.13],
        2e-3,
    );
    assert_close(
        "cubic.grad2",
        &g2.to_f32_vec()?,
        &[0.27, -0.456, 0.694, 3.118, 5.549, 6.714],
        2e-3,
    );

    // 3rd-order derivative of sum(x^3) is constant 6.0 everywhere.
    let x3 = Tensor::from_f32(&[1.5, -2.0, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
    let y3 = x3.mul(&x3)?.mul(&x3)?.sum_dims(&[], false)?;
    let d1 = grad_ext(&[y3], std::slice::from_ref(&x3), None, false, true, false)?[0]
        .clone()
        .expect("d1");
    let d2 = grad_ext(
        &[d1.sum_dims(&[], false)?],
        std::slice::from_ref(&x3),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("d2");
    let d3 = grad_ext(
        &[d2.sum_dims(&[], false)?],
        std::slice::from_ref(&x3),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("d3");
    assert_close("cubic.grad3", &d3.to_f32_vec()?, &[6.0, 6.0, 6.0], 1e-4);
    Ok(())
}

#[test]
fn create_graph_sin_sq_matches_pytorch_baseline() -> FireResult<()> {
    // Matches `hp_autograd_create_graph_sin_sq` (seed=451, scale=1.1).
    let x = Tensor::deterministic_sin(&[2, 3], 451.0, 1.1, Device::Cpu)?.with_requires_grad(true);
    let s = x.sin()?;
    let y = s.mul(&s)?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        std::slice::from_ref(&y),
        std::slice::from_ref(&x),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1");
    assert!(g1.requires_grad());

    let wg = deterministic_sin_weight(g1.dims(), g1.dtype(), g1.device())?;
    let g2 = grad_ext(
        &[g1.mul(&wg)?.sum_dims(&[], false)?],
        std::slice::from_ref(&x),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");

    assert!((y.item_f32()? - 3.248).abs() < 2e-3);
    assert_close(
        "sin_sq.grad1",
        &g1.to_f32_vec()?,
        &[0.939, 0.821, 0.842, 0.971, 0.946, 0.48],
        2e-3,
    );
    assert_close(
        "sin_sq.grad2",
        &g2.to_f32_vec()?,
        &[0.379, 0.243, -0.167, -0.242, 0.505, 1.673],
        2e-3,
    );
    Ok(())
}

#[test]
fn create_graph_quadratic_mm_matches_pytorch_baseline() -> FireResult<()> {
    // Matches `hp_autograd_create_graph_mm` (x seed=452 scale=0.8, w seed=453 scale=0.7).
    let x = Tensor::deterministic_sin(&[2, 3], 452.0, 0.8, Device::Cpu)?.with_requires_grad(true);
    let w = Tensor::deterministic_sin(&[3, 4], 453.0, 0.7, Device::Cpu)?;
    let proj = x.matmul(&w)?;
    let y = proj.mul(&proj)?.sum_dims(&[], false)?;
    let g1 = grad_ext(
        std::slice::from_ref(&y),
        std::slice::from_ref(&x),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1");
    assert!(g1.requires_grad());

    let wg = deterministic_sin_weight(g1.dims(), g1.dtype(), g1.device())?;
    let g2 = grad_ext(
        &[g1.mul(&wg)?.sum_dims(&[], false)?],
        std::slice::from_ref(&x),
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");

    assert!((y.item_f32()? - 0.963).abs() < 2e-3);
    assert_close(
        "quadratic_mm.grad1",
        &g1.to_f32_vec()?,
        &[1.587, 1.821, -1.257, 0.132, -0.46, -0.216],
        2e-3,
    );
    assert_close(
        "quadratic_mm.grad2",
        &g2.to_f32_vec()?,
        &[-1.568, -1.494, 1.297, 0.607, 1.547, -0.327],
        2e-3,
    );
    Ok(())
}

#[test]
fn backward_with_options_create_graph_jvp_hooks_and_guards() -> FireResult<()> {
    // 1. Tensor::backward_with_options with create_graph=true populates differentiable .grad
    let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
    y.backward_with_options(None, false, true)?;
    let g1 = x.grad().expect("g1");
    assert!(g1.requires_grad());
    assert_close("bwd_opts.g1", &g1.to_f32_vec()?, &[12.0, 27.0], 1e-5);
    x.zero_grad();
    g1.sum_dims(&[], false)?.backward()?;
    let g2 = x.grad().expect("g2");
    assert!(!g2.requires_grad());
    assert_close("bwd_opts.g2", &g2.to_f32_vec()?, &[12.0, -18.0], 1e-5);

    // 2. Forward-over-reverse JVP via grad_outputs requiring grad with create_graph=true
    let xj = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let yj = xj.mul(&xj)?; // y = [4, 9], J = diag(2*x) = diag(4, 6)
    let v = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let u = Tensor::from_f32(&[0.5, -2.0], &[2], Device::Cpu)?;
    let vjp = grad_ext(
        &[yj],
        &[xj],
        Some(std::slice::from_ref(&v)),
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("vjp");
    assert!(vjp.requires_grad());
    let jvp = grad_ext(&[vjp], &[v], Some(&[u]), false, false, false)?[0]
        .clone()
        .expect("jvp");
    // J * u = [4 * 0.5, 6 * -2.0] = [2.0, -12.0]
    assert_close("jvp", &jvp.to_f32_vec()?, &[2.0, -12.0], 1e-5);

    // 3. create_graph=true inside no_grad() still builds higher-order graph (PyTorch parity)
    let xn = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let yn = xn.mul(&xn)?.mul(&xn)?.sum_dims(&[], false)?;
    let gn1 = no_grad(|| grad_ext(&[yn], std::slice::from_ref(&xn), None, false, true, false))?[0]
        .clone()
        .expect("gn1");
    assert!(gn1.requires_grad());
    let gn2 = grad_ext(&[gn1], &[xn], None, false, false, false)?[0]
        .clone()
        .expect("gn2");
    assert_close("no_grad_create_graph", &gn2.to_f32_vec()?, &[18.0], 1e-5);

    // 4. create_graph=true inside inference_mode() returns InvalidArgument
    let xi = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let yi = xi.mul(&xi)?.sum_dims(&[], false)?;
    let err = inference_mode(|| grad_ext(&[yi], &[xi], None, false, true, false))
        .expect_err("create_graph inside inference_mode must fail");
    assert!(matches!(err, FireError::InvalidArgument(_)));

    // 5. Tensor hook transforms recorded inside create_graph=true
    let xh = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let _hh = xh.register_hook(|g| {
        let three = Tensor::full(&[1], 3.0, g.device())?;
        Ok(Some(g.mul(&three)?))
    })?;
    // y = x^2 -> raw g1 = 2x -> hooked g1 = 6x -> d(6x)/dx = 6 -> hooked g2 = 18!
    let yh = xh.mul(&xh)?.sum_dims(&[], false)?;
    let gh1 = grad_ext(&[yh], std::slice::from_ref(&xh), None, false, true, false)?[0]
        .clone()
        .expect("gh1");
    assert_close("hooked.g1", &gh1.to_f32_vec()?, &[12.0], 1e-5);
    let gh2 = grad_ext(&[gh1], std::slice::from_ref(&xh), None, false, false, false)?[0]
        .clone()
        .expect("gh2");
    assert_close("hooked.g2", &gh2.to_f32_vec()?, &[18.0], 1e-5);
    crate::hooks::unregister_tensor_hooks(xh.id());

    // 6. ConsumedGraphTracker: create_graph=true implies retain_graph=true, and a subsequent
    //    retain_graph=false, create_graph=false pass drains cleanly on GC.
    let xc = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let mid_id;
    {
        let mid = xc.mul(&xc)?;
        mid_id = mid.id();
        let loss = mid.mul(&xc)?.sum_dims(&[], false)?;
        let gc1 = grad_ext(&[loss], std::slice::from_ref(&xc), None, false, true, false)?[0]
            .clone()
            .expect("gc1");
        assert!(!debug_consumed_tracker_has_id(mid_id));
        let _gc2 = grad_ext(&[gc1], &[xc], None, false, false, false)?;
    }
    let _ = debug_force_consumed_gc_and_len();
    assert!(
        !debug_consumed_tracker_has_id(mid_id),
        "consumed node from higher-order pass leaked after drop + GC"
    );
    Ok(())
}

#[test]
fn backward_with_options_create_graph_breaks_leaf_grad_arc_cycle() -> FireResult<()> {
    let x_weak;
    {
        let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        x_weak = x.debug_weak_handle();
        let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
        y.backward_with_options(None, true, true)?;

        // Cloned user handle keeps `.grad()` alive after original handle drops.
        let x_clone = x.clone();
        drop(x);
        let g1 = x_clone.grad().expect("grad should stay alive for clone");
        assert!(g1.requires_grad());
        assert_close("cycle_test.g1", &g1.to_f32_vec()?, &[12.0, 27.0], 1e-5);
        drop(g1);
        // Intentionally drop `y` and `x_clone` WITHOUT calling `zero_grad()`.
    }
    assert_eq!(
        x_weak.strong_count(),
        0,
        "leaf TensorInner leaked via backward_with_options(create_graph=true) .grad cycle"
    );

    // Even if user keeps `g1` after dropping `x` and runs a 2nd create_graph backward on `g1`,
    // dropping `g1` still frees `x`'s TensorInner with zero leak.
    let x2_weak;
    {
        let g1 = {
            let x2 = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
            x2_weak = x2.debug_weak_handle();
            let y2 = x2.mul(&x2)?.mul(&x2)?.sum_dims(&[], false)?;
            y2.backward_with_options(None, true, true)?;
            x2.grad().expect("g1")
        };
        g1.sum_dims(&[], false)?
            .backward_with_options(None, true, true)?;
    }
    assert_eq!(
        x2_weak.strong_count(),
        0,
        "leaf TensorInner leaked after second backward on detached-leaf grad"
    );
    Ok(())
}

#[test]
fn retain_grad_on_create_graph_higher_order_grad_and_complex_reduce_grad() -> FireResult<()> {
    // 1. g1.retain_grad() works on higher-order gradients produced under create_graph=true
    //    and still drops cleanly with zero Arc cycles.
    let x_weak;
    let g1_weak;
    {
        let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        x_weak = x.debug_weak_handle();
        let y = x.mul(&x)?.mul(&x)?.sum_dims(&[], false)?;
        y.backward_with_options(None, true, true)?;

        let g1 = x.grad().expect("g1");
        g1_weak = g1.debug_weak_handle();
        g1.retain_grad()?;
        assert!(g1.retains_grad());

        let w = Tensor::from_f32(&[5.0, -2.0], &[2], Device::Cpu)?;
        g1.mul(&w)?
            .sum_dims(&[], false)?
            .backward_with_options(None, true, true)?;
        let gg1 = g1.grad().expect("retained grad on g1");
        assert_close("g1.retained_grad", &gg1.to_f32_vec()?, &[5.0, -2.0], 1e-5);
        drop(gg1);
        drop(g1);
    }
    assert_eq!(
        g1_weak.strong_count(),
        0,
        "g1 TensorInner leaked after retain_grad + create_graph"
    );
    assert_eq!(
        x_weak.strong_count(),
        0,
        "leaf TensorInner leaked after g1.retain_grad + create_graph"
    );

    // 2. Self-reference hook returning `target.clone()` (with LeafGradOwner) does not leak via self-cycle.
    let self_weak;
    {
        let xs = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        self_weak = xs.debug_weak_handle();
        let xs_for_hook = xs.clone();
        let h = xs.register_hook(move |_g| Ok(Some(xs_for_hook.clone())))?;
        xs.mul(&xs)?.sum_dims(&[], false)?.backward()?;
        h.remove();
        assert!(xs.grad().is_some());
    }
    assert_eq!(
        self_weak.strong_count(),
        0,
        "self-referential grad hook leaked TensorInner"
    );

    // 3. reduce_grad_to_shape preserves both real and imaginary parts for complex gradients.
    let re = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
    let im = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[2, 3], Device::Cpu)?;
    let c = crate::ops::complex_fft::complex(&re, &im)?;
    let reduced = reduce_grad_to_shape(&c, &Shape::new(&[1, 3]))?;
    assert_eq!(reduced.dims(), &[1, 3]);
    assert_eq!(reduced.dtype(), DType::Complex64);
    assert_close(
        "complex_reduce.re",
        &reduced.real()?.to_f32_vec()?,
        &[5.0, 7.0, 9.0],
        1e-5,
    );
    assert_close(
        "complex_reduce.im",
        &reduced.imag()?.to_f32_vec()?,
        &[50.0, 70.0, 90.0],
        1e-5,
    );
    Ok(())
}
