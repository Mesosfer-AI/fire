//! Unit tests for zero-copy views, storage versioning, autograd, and activation checkpointing.

use fire_types::{DType, Device, FireError, FireResult};

use crate::{checkpoint, is_grad_enabled, no_grad, NoGradGuard, Tensor};

#[test]
fn linear_fp32_grad_requires_cuda() -> FireResult<()> {
    let x = Tensor::ones(&[2, 3], DType::F16, Device::Cpu)?;
    let w = Tensor::ones(&[1, 3], DType::F32, Device::Cpu)?;
    assert!(matches!(
        x.linear_fp32_grad(&w, false),
        Err(FireError::DeviceMismatch(_))
    ));
    Ok(())
}

#[test]
#[ignore = "requires CUDA and cuBLAS"]
fn linear_fp32_grad_preserves_weight_sums_between_half_values() -> FireResult<()> {
    let dev = Device::Cuda(0);
    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&[2048., 2., 1., 3.], &[2, 2], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&[1., 2.], &[1, 2], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_eq!(y.to_f32_vec()?, vec![2052., 7.]);
        y.backward_with_grad(Tensor::ones(&[2, 1], y.dtype(), dev)?)?;
        let dx = x.grad().expect("activation gradient");
        let dw = w.grad().expect("weight gradient");
        assert_eq!(dx.dtype(), DType::F16);
        assert_eq!(dx.to_f32_vec()?, vec![1., 2., 1., 2.]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_eq!(dw.to_f32_vec()?, vec![2049., 5.]);
    }
    Ok(())
}

struct MockCudaGuard {
    ordinal: usize,
}

impl MockCudaGuard {
    fn install(ordinal: usize) -> FireResult<Self> {
        let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
        let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
        Ok(Self { ordinal })
    }
}

impl Drop for MockCudaGuard {
    fn drop(&mut self) {
        let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
    }
}

struct LinearRefOut {
    y: Vec<f32>,
    dx: Vec<f32>,
    dw: Vec<f32>,
}

fn linear_ref(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    rows: usize,
    in_f: usize,
    out_f: usize,
) -> LinearRefOut {
    let mut y = vec![0.0f32; rows * out_f];
    let mut dx = vec![0.0f32; rows * in_f];
    let mut dw = vec![0.0f32; out_f * in_f];
    for r in 0..rows {
        for m in 0..out_f {
            let mut acc = 0.0f32;
            for k in 0..in_f {
                acc += x[r * in_f + k] * w[m * in_f + k];
            }
            y[r * out_f + m] = acc;
        }
    }
    for r in 0..rows {
        for k in 0..in_f {
            let mut acc = 0.0f32;
            for m in 0..out_f {
                acc += dy[r * out_f + m] * w[m * in_f + k];
            }
            dx[r * in_f + k] = acc;
        }
    }
    for m in 0..out_f {
        for k in 0..in_f {
            let mut acc = 0.0f32;
            for r in 0..rows {
                acc += dy[r * out_f + m] * x[r * in_f + k];
            }
            dw[m * in_f + k] = acc;
        }
    }
    LinearRefOut { y, dx, dw }
}

fn assert_close_slice(got: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), expected.len(), "{label} length mismatch");
    for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
        assert!(
            (g - e).abs() <= tol,
            "{label}[{i}] mismatch: got {g}, expected {e} (tol {tol})"
        );
    }
}

#[test]
fn linear_fp32_grad_1d_forward_and_backward_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(701)?;
    let dev = Device::Cuda(701);
    let (in_f, out_f) = (16usize, 6usize);
    let x_vals: Vec<f32> = (0..in_f).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_vals, &w_vals, &dy_vals, 1, in_f, out_f);

    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x_vals, &[in_f], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_close_slice(&y.to_f32_vec()?, &expected.y, 1e-4, "1d y");

        let dy = Tensor::from_f32(&dy_vals, &[out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("1D activation gradient");
        let dw = w.grad().expect("1D weight gradient");
        assert_eq!(dx.dims(), &[in_f]);
        assert_eq!(dx.dtype(), DType::F16);
        assert_close_slice(&dx.to_f32_vec()?, &expected.dx, 1e-4, "1d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &expected.dw, 1e-4, "1d dw");
    }
    Ok(())
}

#[test]
fn linear_fp32_grad_3d_forward_and_backward_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(702)?;
    let dev = Device::Cuda(702);
    let (batch, seq, in_f, out_f) = (2usize, 5usize, 16usize, 6usize);
    let rows = batch * seq;
    let x_vals: Vec<f32> = (0..rows * in_f)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_vals, &w_vals, &dy_vals, rows, in_f, out_f);

    for fp32_out in [false, true] {
        let x = Tensor::from_f32(&x_vals, &[batch, seq, in_f], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[batch, seq, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_close_slice(&y.to_f32_vec()?, &expected.y, 1e-4, "3d y");

        let dy = Tensor::from_f32(&dy_vals, &[batch, seq, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx = x.grad().expect("3D activation gradient");
        let dw = w.grad().expect("3D weight gradient");
        assert_eq!(dx.dims(), &[batch, seq, in_f]);
        assert_eq!(dx.dtype(), DType::F16);
        assert_close_slice(&dx.to_f32_vec()?, &expected.dx, 1e-4, "3d dx");
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &expected.dw, 1e-4, "3d dw");
    }
    Ok(())
}

#[test]
fn linear_fp32_grad_non_contiguous_3d_forward_and_backward_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(703)?;
    let dev = Device::Cuda(703);
    let (batch, seq, in_f, out_f) = (2usize, 5usize, 16usize, 6usize);
    let rows = batch * seq;
    let base_vals: Vec<f32> = (0..batch * in_f * seq)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.25)
        .collect();
    let mut x_logical = vec![0.0f32; rows * in_f];
    for b in 0..batch {
        for t in 0..seq {
            for k in 0..in_f {
                x_logical[(b * seq + t) * in_f + k] = base_vals[(b * in_f + k) * seq + t];
            }
        }
    }
    let w_vals: Vec<f32> = (0..out_f * in_f)
        .map(|i| ((i % 5) as f32 - 2.0) * 0.5)
        .collect();
    let dy_vals: Vec<f32> = (0..rows * out_f)
        .map(|i| ((i % 3) as f32 - 1.0) * 0.5 + 0.25)
        .collect();
    let expected = linear_ref(&x_logical, &w_vals, &dy_vals, rows, in_f, out_f);
    let mut expected_dx_base = vec![0.0f32; batch * in_f * seq];
    for b in 0..batch {
        for t in 0..seq {
            for k in 0..in_f {
                expected_dx_base[(b * in_f + k) * seq + t] = expected.dx[(b * seq + t) * in_f + k];
            }
        }
    }

    for fp32_out in [false, true] {
        let base = Tensor::from_f32(&base_vals, &[batch, in_f, seq], dev)?
            .to_dtype(DType::F16)?
            .with_requires_grad(true);
        let x = base.transpose(1, 2)?;
        assert_eq!(x.dims(), &[batch, seq, in_f]);
        assert!(!x.is_contiguous());

        let w = Tensor::from_f32(&w_vals, &[out_f, in_f], dev)?.with_requires_grad(true);
        let y = x.linear_fp32_grad(&w, fp32_out)?;
        assert_eq!(y.dims(), &[batch, seq, out_f]);
        assert_eq!(y.dtype(), if fp32_out { DType::F32 } else { DType::F16 });
        assert_close_slice(&y.to_f32_vec()?, &expected.y, 1e-4, "transposed 3d y");

        let dy = Tensor::from_f32(&dy_vals, &[batch, seq, out_f], dev)?.to_dtype(y.dtype())?;
        y.backward_with_grad(dy)?;

        let dx_base = base.grad().expect("transposed 3D base gradient");
        let dw = w.grad().expect("transposed 3D weight gradient");
        assert_eq!(dx_base.dims(), &[batch, in_f, seq]);
        assert_eq!(dx_base.dtype(), DType::F16);
        assert_close_slice(
            &dx_base.to_f32_vec()?,
            &expected_dx_base,
            1e-4,
            "transposed 3d dx_base",
        );
        assert_eq!(dw.dims(), &[out_f, in_f]);
        assert_eq!(dw.dtype(), DType::F32);
        assert_close_slice(&dw.to_f32_vec()?, &expected.dw, 1e-4, "transposed 3d dw");
    }
    Ok(())
}

#[test]
fn linear_fp32_grad_rejects_invalid_shapes_on_mock_cuda() -> FireResult<()> {
    let _guard = MockCudaGuard::install(704)?;
    let dev = Device::Cuda(704);

    let x_3d = Tensor::zeros(&[2, 5, 16], DType::F16, dev)?;
    let w_bad_k = Tensor::zeros(&[6, 8], DType::F32, dev)?;
    assert!(matches!(
        x_3d.linear_fp32_grad(&w_bad_k, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let x_0d = Tensor::zeros(&[], DType::F16, dev)?;
    let w_ok = Tensor::zeros(&[6, 16], DType::F32, dev)?;
    assert!(matches!(
        x_0d.linear_fp32_grad(&w_ok, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let x_2d = Tensor::zeros(&[2, 16], DType::F16, dev)?;
    let w_1d = Tensor::zeros(&[16], DType::F32, dev)?;
    assert!(matches!(
        x_2d.linear_fp32_grad(&w_1d, false),
        Err(FireError::ShapeMismatch(_))
    ));

    let w_3d = Tensor::zeros(&[2, 6, 16], DType::F32, dev)?;
    assert!(matches!(
        x_2d.linear_fp32_grad(&w_3d, false),
        Err(FireError::ShapeMismatch(_))
    ));

    Ok(())
}

#[test]
fn copy_from_cpu_to_mock_cuda_dense_h2d_zero_fallback() -> FireResult<()> {
    let _guard = MockCudaGuard::install(705)?;
    let dev = Device::Cuda(705);

    let host_full = Tensor::from_i64(&[11, 22, 33, 44, 55, 66, 77, 88], &[8], Device::Cpu)?;
    let host_pinned = host_full.pin_memory()?;
    let gpu_full = Tensor::zeros(&[8], DType::I64, dev)?;
    let v0 = gpu_full.storage_version();

    let before_full = fire_backend::execution_stats();
    gpu_full.copy_(&host_pinned)?;
    let after_full = fire_backend::execution_stats();
    assert_eq!(gpu_full.storage_version(), v0 + 1);
    assert_eq!(gpu_full.to_i64_vec()?, vec![11, 22, 33, 44, 55, 66, 77, 88]);
    assert_eq!(
        after_full.cpu_fallback_ops - before_full.cpu_fallback_ops,
        0,
        "Expected zero CPU fallbacks for dense pinned CPU->CUDA copy_"
    );

    // Contiguous slice with non-zero storage_offset should also copy directly without fallback.
    let host_slice = host_full.narrow(0, 2, 4)?;
    assert_eq!(host_slice.storage_offset(), 2);
    assert!(host_slice.is_contiguous());
    let gpu_slice = Tensor::zeros(&[4], DType::I64, dev)?;
    let before_slice = fire_backend::execution_stats();
    gpu_slice.copy_(&host_slice)?;
    let after_slice = fire_backend::execution_stats();
    assert_eq!(gpu_slice.to_i64_vec()?, vec![33, 44, 55, 66]);
    assert_eq!(
        after_slice.cpu_fallback_ops - before_slice.cpu_fallback_ops,
        0,
        "Expected zero CPU fallbacks for offset CPU->CUDA copy_"
    );
    Ok(())
}

#[test]
fn view_aliasing_and_bounds() -> FireResult<()> {
    let base = Tensor::from_f32(
        &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
        &[4, 3],
        Device::Cpu,
    )?;
    assert!(!base.is_view());
    assert!(base.is_contiguous());
    assert_eq!(base.storage_numel(), 12);

    let narrowed = base.narrow(0, 1, 2)?;
    assert!(narrowed.is_view());
    assert_eq!(narrowed.storage_id(), base.storage_id());
    assert_eq!(narrowed.storage_offset(), 3);
    assert_eq!(narrowed.dims(), &[2, 3]);
    assert_eq!(narrowed.strides().as_slice(), &[3, 1]);
    assert!(narrowed.is_contiguous());
    assert_eq!(narrowed.to_f32_vec()?, vec![3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

    let reshaped = narrowed.reshape(&[6])?;
    assert!(reshaped.is_view());
    assert_eq!(reshaped.storage_id(), base.storage_id());
    assert_eq!(reshaped.storage_offset(), 3);

    let transposed = base.transpose(0, 1)?;
    assert!(transposed.is_view());
    assert!(!transposed.is_contiguous());
    assert_eq!(transposed.storage_id(), base.storage_id());
    assert_eq!(transposed.strides().as_slice(), &[1, 3]);

    let expanded = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu)?.expand(&[4, 3])?;
    assert!(expanded.is_view());
    assert_eq!(expanded.strides().as_slice(), &[0, 1]);
    assert_eq!(expanded.storage_numel(), 3);

    let err = base.narrow(0, 3, 2).expect_err("expected OutOfBounds");
    assert!(matches!(err, FireError::OutOfBounds(_)));
    Ok(())
}

#[test]
fn storage_version_mismatch_via_aliased_view() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let view = x.narrow(0, 0, 1)?;
    let y = x.mul(&x)?;
    let loss = y.sum_dim(0, false)?.sum_dim(0, false)?;

    let delta = Tensor::ones(&[1, 2], DType::F32, Device::Cpu)?;
    view.add_scaled_(&delta, 0.5)?;
    assert_eq!(x.storage_version(), 1);
    assert_eq!(view.storage_version(), 1);

    let err = loss.backward().expect_err("expected VersionMismatch");
    assert!(matches!(err, FireError::VersionMismatch(_)));
    Ok(())
}

#[test]
fn no_grad_guard_nesting() -> FireResult<()> {
    assert!(is_grad_enabled());
    let x = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let y = no_grad(|| {
        assert!(!is_grad_enabled());
        let _nested = NoGradGuard::new();
        assert!(!is_grad_enabled());
        x.mul(&x)
    })?;
    assert!(is_grad_enabled());
    assert!(!y.requires_grad());
    Ok(())
}

#[test]
fn autograd_mlp_checkpoint_matches_eager() -> FireResult<()> {
    let make_inputs = || -> FireResult<(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor)> {
        let x = Tensor::deterministic_sin(&[2, 4], 1.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let w1 =
            Tensor::deterministic_sin(&[6, 4], 2.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b1 = Tensor::deterministic_sin(&[6], 3.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let nw = Tensor::ones(&[6], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let w2 =
            Tensor::deterministic_sin(&[3, 6], 4.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let targets = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
        Ok((x, w1, b1, nw, w2, targets))
    };

    let (x1, w1_a, b1_a, nw_a, w2_a, tgt_a) = make_inputs()?;
    let h1 = x1.matmul(&w1_a.t()?)?.add(&b1_a)?;
    let h2 = h1.silu()?.rms_norm(&nw_a, 1e-5)?;
    let loss_a = h2.matmul(&w2_a.t()?)?.cross_entropy(&tgt_a)?;
    loss_a.backward()?;

    let (x2, w1_b, b1_b, nw_b, w2_b, tgt_b) = make_inputs()?;
    let h2_ckpt = checkpoint(
        |ins| {
            let h = ins[0].matmul(&ins[1].t()?)?.add(&ins[2])?;
            h.silu()?.rms_norm(&ins[3], 1e-5)
        },
        &[x2.clone(), w1_b.clone(), b1_b.clone(), nw_b.clone()],
    )?;
    let loss_b = h2_ckpt.matmul(&w2_b.t()?)?.cross_entropy(&tgt_b)?;
    loss_b.backward()?;

    assert!((loss_a.item_f32()? - loss_b.item_f32()?).abs() < 1e-6);
    for (ga, gb) in [
        (x1.grad(), x2.grad()),
        (w1_a.grad(), w1_b.grad()),
        (b1_a.grad(), b1_b.grad()),
        (nw_a.grad(), nw_b.grad()),
        (w2_a.grad(), w2_b.grad()),
    ] {
        let va = ga.expect("eager grad missing").to_f32_vec()?;
        let vb = gb.expect("checkpoint grad missing").to_f32_vec()?;
        assert_eq!(va.len(), vb.len());
        for (a, b) in va.iter().zip(&vb) {
            assert!((a - b).abs() < 1e-5, "grad mismatch: {a} vs {b}");
        }
    }
    Ok(())
}

#[test]
fn dtype_f16_bf16_roundtrip_and_meta_dry_run() -> FireResult<()> {
    let vals = [0.0f32, 1.5, -2.25, 0.125];
    let t = Tensor::from_f32(&vals, &[2, 2], Device::Cpu)?;
    let f16_back = t.to_dtype(DType::F16)?.to_f32_vec()?;
    let bf16_back = t.to_dtype(DType::BF16)?.to_f32_vec()?;
    for ((&orig, &h), &b) in vals.iter().zip(&f16_back).zip(&bf16_back) {
        assert!((orig - h).abs() < 1e-3);
        assert!((orig - b).abs() < 1e-2);
    }

    let mx = Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let mw = Tensor::ones(&[8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let mb = Tensor::zeros(&[8], DType::F32, Device::Meta)?.with_requires_grad(true);
    let my = mx
        .layer_norm(&mw, &mb, 1e-5)?
        .sum_dim(1, false)?
        .sum_dim(0, false)?;
    my.backward()?;
    assert!(mx.grad().is_some());
    assert!(mw.grad().is_some());
    assert!(mb.grad().is_some());
    Ok(())
}

#[test]
fn consumed_graph_tracker_cascading_gc_drains_dead_chains_and_keeps_live_siblings() -> FireResult<()>
{
    let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let one = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;

    // 1. Live sibling branch `c = a + x` where `a` is consumed via `b.backward()`.
    let a = x.mul(&x)?;
    let a_id = a.id();
    let b = a.sum_dims(&[], false)?;
    let b_id = b.id();
    let c = a.add(&x)?;
    b.backward()?;
    drop(b);
    drop(a);

    // 2. Deep 40-op consumed chain + partial `grad(&[&loss], &[&mid])` chain across an unconsumed bridge.
    let mut dead_ids: Vec<u64> = vec![b_id];
    for _ in 0..120 {
        let mut cur = x.add(&one)?;
        dead_ids.push(cur.id());
        for _ in 0..39 {
            cur = cur.add(&one)?;
            dead_ids.push(cur.id());
        }
        let loss = cur.sum_dims(&[], false)?;
        dead_ids.push(loss.id());
        loss.backward()?;
    }

    // Partial-graph `grad` stopping at `mid` (unconsumed upstream bridge above `x`).
    {
        let u1 = x.mul(&x)?;
        let mid = u1.add(&one)?;
        let h1 = mid.mul(&mid)?;
        let h2 = h1.add(&one)?;
        dead_ids.push(h1.id());
        dead_ids.push(h2.id());
        let g = crate::autograd::grad(&[&h2], &[&mid], None, false, false)?;
        assert!(g[0].is_some());
    }

    // Force cascading GC while `c` is still alive: all dead chains drain completely, while `a` stays tracked.
    let live_after_gc = crate::autograd::debug_force_consumed_gc_and_len();
    for id in &dead_ids {
        assert!(
            !crate::autograd::debug_consumed_tracker_has_id(*id),
            "Dead consumed node {id} leaked across cascading GC"
        );
    }
    assert!(
        crate::autograd::debug_consumed_tracker_has_id(a_id),
        "Consumed node `a` referenced by live sibling `c` must remain tracked"
    );
    assert!(crate::autograd::grad(&[&c], &[&x], None, false, false).is_err());

    // Dropping `c` releases the final reference to `a`; cascading GC removes `a` too.
    drop(c);
    let after_drop_c = crate::autograd::debug_force_consumed_gc_and_len();
    assert!(
        !crate::autograd::debug_consumed_tracker_has_id(a_id),
        "Consumed node `a` leaked after live sibling `c` was dropped"
    );
    // Other parallel unit tests share the process-global consumed tracker, so exact
    // monotonic equality `after_drop_c <= live_after_gc` is racy under parallel test runs.
    // Every dead node (`dead_ids`, >4,900 entries) and `a_id` was explicitly verified absent above,
    // and checking `< 512` confirms global tracker cardinality stays bounded far below `dead_ids.len()`.
    assert!(
        live_after_gc < 512 && after_drop_c < 512,
        "Unexpected consumed tracker size after GC: before={live_after_gc}, after={after_drop_c}"
    );
    Ok(())
}
