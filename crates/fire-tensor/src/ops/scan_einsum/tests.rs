use fire_types::{DType, Device, FireResult};

use crate::autograd::grad_ext;
use crate::tensor::Tensor;

fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
    assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
    for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() <= tol,
            "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
            (a - b).abs()
        );
    }
}

#[test]
fn empty_weighted_bincount_matches_pytorch_dtypes() -> FireResult<()> {
    let empty = Tensor::zeros(&[0], DType::I64, Device::Cpu)?;
    let unweighted = empty.bincount(None, 3)?;
    assert_eq!(unweighted.dtype(), DType::I64);
    assert_eq!(unweighted.dims(), &[3]);

    let w_f32 = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
    let out_f32 = empty.bincount(Some(&w_f32), 3)?;
    assert_eq!(out_f32.dtype(), DType::F32);
    assert_eq!(out_f32.dims(), &[3]);

    let w_f64 = Tensor::zeros(&[0], DType::F64, Device::Cpu)?;
    let out_f64 = empty.bincount(Some(&w_f64), 3)?;
    assert_eq!(out_f64.dtype(), DType::F64);
    assert_eq!(out_f64.dims(), &[3]);

    let w_i32 = Tensor::zeros(&[0], DType::I32, Device::Cpu)?;
    let out_i32 = empty.bincount(Some(&w_i32), 2)?;
    assert_eq!(out_i32.dtype(), DType::F64);
    assert_eq!(out_i32.dims(), &[2]);
    Ok(())
}

#[test]
fn unique_keeps_multiple_nans_distinct_sorted_and_unsorted() -> FireResult<()> {
    let t = Tensor::from_f32(
        &[f32::NAN, 1.0, f32::NAN, 1.0, -0.0, 0.0],
        &[6],
        Device::Cpu,
    )?;

    // Sorted: [0.0, 1.0, NaN, NaN], counts=[2, 2, 1, 1], inv=[2, 1, 3, 1, 0, 0]
    let (u_s, inv_s, cnt_s) = t.unique(true, true, true)?;
    let uv = u_s.to_f32_vec()?;
    assert_eq!(uv.len(), 4);
    assert_eq!(uv[0], 0.0);
    assert_eq!(uv[1], 1.0);
    assert!(uv[2].is_nan());
    assert!(uv[3].is_nan());
    assert_eq!(cnt_s.expect("cnt_s").to_i64_vec()?, vec![2, 2, 1, 1]);
    assert_eq!(inv_s.expect("inv_s").to_i64_vec()?, vec![2, 1, 3, 1, 0, 0]);

    // Unsorted: [NaN, 1.0, NaN, 0.0], counts=[1, 2, 1, 2], inv=[0, 1, 2, 1, 3, 3]
    let (u_u, inv_u, cnt_u) = t.unique(false, true, true)?;
    let uv_u = u_u.to_f32_vec()?;
    assert_eq!(uv_u.len(), 4);
    assert!(uv_u[0].is_nan());
    assert_eq!(uv_u[1], 1.0);
    assert!(uv_u[2].is_nan());
    assert_eq!(uv_u[3], 0.0);
    assert_eq!(cnt_u.expect("cnt_u").to_i64_vec()?, vec![1, 2, 1, 2]);
    assert_eq!(inv_u.expect("inv_u").to_i64_vec()?, vec![0, 1, 2, 1, 3, 3]);
    Ok(())
}

#[test]
fn cumprod_create_graph_second_order_nonzero_and_with_zeros() -> FireResult<()> {
    // y = cumprod([x0, x1, x2]) = [x0, x0*x1, x0*x1*x2], L = sum(y)
    // g1 = [1 + x1 + x1*x2, x0 + x0*x2, x0*x1]
    // d(sum(g1))/dx = [1 + x2 + x1, 1 + x2 + x0, x1 + x0]
    let x_nz = Tensor::from_f32(&[2.0, 3.0, 4.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let y_nz = x_nz.cumprod(0)?.sum_dims(&[], false)?;
    let g1_nz = grad_ext(
        &[y_nz],
        std::slice::from_ref(&x_nz),
        None,
        false,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1_nz");
    assert!(g1_nz.requires_grad());
    assert_close(
        "cumprod.nz.g1",
        &g1_nz.to_f32_vec()?,
        &[16.0, 10.0, 6.0],
        1e-4,
    );
    let g2_nz = grad_ext(
        &[g1_nz.sum_dims(&[], false)?],
        &[x_nz],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2_nz");
    assert_close(
        "cumprod.nz.g2",
        &g2_nz.to_f32_vec()?,
        &[8.0, 7.0, 5.0],
        1e-4,
    );

    // With zero in lane: x = [2.0, 0.0, 3.0]
    // g1 = [1 + 0 + 0, 2 + 6, 0] = [1, 8, 0]
    // d(sum(g1))/dx = [1 + 3 + 0, 1 + 3 + 2, 0 + 2] = [4, 6, 2]
    let x_z = Tensor::from_f32(&[2.0, 0.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
    let y_z = x_z.cumprod(0)?.sum_dims(&[], false)?;
    let g1_z = grad_ext(&[y_z], std::slice::from_ref(&x_z), None, false, true, false)?[0]
        .clone()
        .expect("g1_z");
    assert!(g1_z.requires_grad());
    assert_close("cumprod.z.g1", &g1_z.to_f32_vec()?, &[1.0, 8.0, 0.0], 1e-4);
    let g2_z = grad_ext(
        &[g1_z.sum_dims(&[], false)?],
        &[x_z],
        None,
        false,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2_z");
    assert_close("cumprod.z.g2", &g2_z.to_f32_vec()?, &[4.0, 6.0, 2.0], 1e-4);
    Ok(())
}

#[test]
fn roll_backward_handles_isize_min_without_wrapping_bug() -> FireResult<()> {
    // Length 5: isize::MIN on 64-bit is -2^63; (-2^63) mod 5 = 2, inverse shift is 3.
    let x =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?.with_requires_grad(true);
    let w = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5], Device::Cpu)?;

    let y = x.roll(&[isize::MIN], Some(&[0]))?;
    let shift = (isize::MIN as i128).rem_euclid(5) as usize;
    let mut expected_gx = vec![0.0f32; 5];
    let w_vals = w.to_f32_vec()?;
    for i in 0..5 {
        expected_gx[i] = w_vals[(i + shift) % 5];
    }
    y.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "roll.isize_min.dim",
        &x.grad().expect("gx").to_f32_vec()?,
        &expected_gx,
        1e-5,
    );

    let x_flat =
        Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?.with_requires_grad(true);
    let y_flat = x_flat.roll(&[isize::MIN], None)?;
    y_flat.mul(&w)?.sum_dims(&[], false)?.backward()?;
    assert_close(
        "roll.isize_min.flat",
        &x_flat.grad().expect("gx_flat").to_f32_vec()?,
        &expected_gx,
        1e-5,
    );
    Ok(())
}

#[test]
fn einsum_path_greedy_chooses_optimal_chain_order_and_reduces_flops() -> FireResult<()> {
    // Chain `ab,bc,cd->ad`: [50, 100] x [100, 100] x [100, 2]
    // Left-to-right (0, 1) then (0, 1): 2*50*100*100 + 2*50*100*2 = 1,020,000 FLOPs (intermediate 5000).
    // Optimal (1, 2) then (0, 1):       2*100*100*2  + 2*50*100*2 =    60,000 FLOPs (intermediate 200).
    let a = Tensor::zeros(&[50, 100], DType::F32, Device::Meta)?;
    let b = Tensor::zeros(&[100, 100], DType::F32, Device::Meta)?;
    let c = Tensor::zeros(&[100, 2], DType::F32, Device::Meta)?;
    let path = super::einsum_path("ab,bc,cd->ad", &[&a, &b, &c])?;
    assert_eq!(path.pairs, vec![(1, 2), (0, 1)]);
    assert_eq!(path.largest_intermediate, 200);
    assert_eq!(path.optimized_flops, 60_000);
    assert!(path.optimized_flops * 10 < path.naive_flops);

    // Symmetric bottleneck chain [2, 100] x [100, 100] x [100, 2]:
    // Avoids outer product (0, 2), keeps largest_intermediate == 200, beats naive_flops.
    let sa = Tensor::zeros(&[2, 100], DType::F32, Device::Meta)?;
    let sb = Tensor::zeros(&[100, 100], DType::F32, Device::Meta)?;
    let sc = Tensor::zeros(&[100, 2], DType::F32, Device::Meta)?;
    let spath = super::einsum_path("ab,bc,cd->ad", &[&sa, &sb, &sc])?;
    assert_ne!(spath.pairs[0], (0, 2));
    assert_eq!(spath.largest_intermediate, 200);
    assert_eq!(spath.optimized_flops, 40_800);
    assert!(spath.optimized_flops < spath.naive_flops);

    // 4-operand chain `ab,bc,cd,de->ae`: [32, 64] x [64, 64] x [64, 8] x [8, 2]
    // Greedy (mem_delta, flops) contracts (1, 2) first (mem_delta=-4096, flops=65_536 vs
    // (0, 1) mem_delta=-4096, flops=262_144), achieving >80x FLOP reduction vs naive.
    let m0 = Tensor::zeros(&[32, 64], DType::F32, Device::Meta)?;
    let m1 = Tensor::zeros(&[64, 64], DType::F32, Device::Meta)?;
    let m2 = Tensor::zeros(&[64, 8], DType::F32, Device::Meta)?;
    let m3 = Tensor::zeros(&[8, 2], DType::F32, Device::Meta)?;
    let p4 = super::einsum_path("ab,bc,cd,de->ae", &[&m0, &m1, &m2, &m3])?;
    assert_eq!(p4.pairs[0], (1, 2));
    assert_eq!(p4.largest_intermediate, 512);
    assert_eq!(p4.optimized_flops, 99_328);
    assert!(p4.optimized_flops * 50 < p4.naive_flops);

    // Tail-bottleneck 4-operand chain `[4, 8] x [8, 16] x [16, 64] x [64, 2]`:
    // Greedy contracts (2, 3) first (mem_delta=-1120), keeping largest_intermediate == 32.
    let t0 = Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?;
    let t1 = Tensor::zeros(&[8, 16], DType::F32, Device::Meta)?;
    let t2 = Tensor::zeros(&[16, 64], DType::F32, Device::Meta)?;
    let t3 = Tensor::zeros(&[64, 2], DType::F32, Device::Meta)?;
    let pt = super::einsum_path("ab,bc,cd,de->ae", &[&t0, &t1, &t2, &t3])?;
    assert_eq!(pt.pairs[0], (2, 3));
    assert_eq!(pt.largest_intermediate, 32);
    assert_eq!(pt.optimized_flops, 4_736);
    assert!(pt.optimized_flops * 50 < pt.naive_flops);

    // Prefers contracting shared indices over outer product for `i,j,ij->`.
    let vi = Tensor::zeros(&[10], DType::F32, Device::Meta)?;
    let vj = Tensor::zeros(&[10], DType::F32, Device::Meta)?;
    let mij = Tensor::zeros(&[10, 10], DType::F32, Device::Meta)?;
    let p_outer = super::einsum_path("i,j,ij->", &[&vi, &vj, &mij])?;
    assert_ne!(p_outer.pairs[0], (0, 1));
    assert_eq!(p_outer.largest_intermediate, 10);

    // Single-operand reduction and 2-operand matmul.
    let p1 = super::einsum_path("ij->i", &[&mij])?;
    assert!(p1.pairs.is_empty());
    assert_eq!(p1.optimized_flops, 100);
    let p2 = super::einsum_path("ab,bc->ac", &[&a, &b])?;
    assert_eq!(p2.pairs, vec![(0, 1)]);
    assert_eq!(p2.optimized_flops, p2.naive_flops);
    Ok(())
}

#[test]
fn einsum_multi_operand_greedy_parity_gradcheck_and_igpu_zero_fallback() -> FireResult<()> {
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    // 4-operand chain with asymmetric dims forcing non-left-to-right contraction order.
    let a = Tensor::from_f64(
        &(0..20).map(|i| (i as f64) * 0.11 - 0.9).collect::<Vec<_>>(),
        &[4, 5],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let b = Tensor::from_f64(
        &(0..30).map(|i| (i as f64) * 0.07 - 1.0).collect::<Vec<_>>(),
        &[5, 6],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let c = Tensor::from_f64(
        &(0..18).map(|i| (i as f64) * 0.13 - 0.6).collect::<Vec<_>>(),
        &[6, 3],
        Device::Cpu,
    )?
    .with_requires_grad(true);
    let d = Tensor::from_f64(
        &(0..6).map(|i| (i as f64) * 0.21 - 0.4).collect::<Vec<_>>(),
        &[3, 2],
        Device::Cpu,
    )?
    .with_requires_grad(true);

    let path = super::einsum_path("ab,bc,cd,de->ae", &[&a, &b, &c, &d])?;
    assert_eq!(path.pairs[0], (1, 2));
    assert!(path.optimized_flops < path.naive_flops);

    let out = super::einsum("ab,bc,cd,de->ae", &[&a, &b, &c, &d])?;
    let manual = a.matmul(&b)?.matmul(&c)?.matmul(&d)?;
    assert_eq!(out.dims(), &[4, 2]);
    for (i, (&got, &exp)) in out
        .to_f64_vec()?
        .iter()
        .zip(&manual.to_f64_vec()?)
        .enumerate()
    {
        assert!(
            (got - exp).abs() < 1e-11,
            "einsum 4-chain[{i}]: got {got}, expected {exp}"
        );
    }

    gradcheck(
        |ins| super::einsum("ab,bc,cd,de->ae", &[&ins[0], &ins[1], &ins[2], &ins[3]]),
        &[&a, &b, &c, &d],
        GradcheckConfig::default(),
    )?;

    // Hadamard + contraction: `ab,ab,bc->ac`.
    let h1 = Tensor::from_f64(&[0.5, -1.0, 2.0, 0.3, -0.7, 1.2], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let h2 = Tensor::from_f64(&[1.1, 0.4, -0.6, 0.8, -0.2, 1.5], &[2, 3], Device::Cpu)?
        .with_requires_grad(true);
    let h3 = Tensor::from_f64(&[0.2, -0.5, 1.3, 0.7, -1.1, 0.9], &[3, 2], Device::Cpu)?
        .with_requires_grad(true);
    let h_out = super::einsum("ab,ab,bc->ac", &[&h1, &h2, &h3])?;
    let h_ref = h1.mul(&h2)?.matmul(&h3)?;
    for (&got, &exp) in h_out.to_f64_vec()?.iter().zip(&h_ref.to_f64_vec()?) {
        assert!((got - exp).abs() < 1e-11);
    }
    gradcheck(
        |ins| super::einsum("ab,ab,bc->ac", &[&ins[0], &ins[1], &ins[2]]),
        &[&h1, &h2, &h3],
        GradcheckConfig::default(),
    )?;

    // Live OpenCL iGPU zero-fallback parity check.
    if fire_backend::igpu_is_available() {
        let ga = a
            .to_dtype(DType::F32)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let gb = b
            .to_dtype(DType::F32)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let gc = c
            .to_dtype(DType::F32)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let gd = d
            .to_dtype(DType::F32)?
            .to_device(Device::Igpu)?
            .with_requires_grad(true);

        let fb_before = fire_backend::execution_stats().cpu_fallback_ops;
        let gout = super::einsum("ab,bc,cd,de->ae", &[&ga, &gb, &gc, &gd])?;
        gout.sum_dims(&[], false)?.backward()?;
        let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "multi-operand einsum forward+backward on iGPU must have cpu_fallback_ops == 0"
        );

        let expected_f32: Vec<f32> = manual.to_f64_vec()?.into_iter().map(|v| v as f32).collect();
        assert_close(
            "igpu.einsum.4chain",
            &gout.to_f32_vec()?,
            &expected_f32,
            1e-3,
        );
    }
    Ok(())
}

#[test]
fn einsum_contract_pair_overflow_returns_err() -> FireResult<()> {
    let huge = (1usize << (usize::BITS / 2)) + 1;
    let a_zero = Tensor::empty(&[0, huge, huge], DType::F32, Device::Meta)?;
    let b_small = Tensor::empty(&[0, 2], DType::F32, Device::Meta)?;

    // Overflows `m` (left_only = i * j).
    let err_m = super::einsum("kij,kl->ijl", &[&a_zero, &b_small])
        .expect_err("overflow in m must return InvalidArgument");
    assert!(
        matches!(err_m, fire_types::FireError::InvalidArgument(ref s) if s.contains("overflow")),
        "unexpected m overflow error: {err_m:?}"
    );

    // Overflows `n` (right_only = j * l).
    let err_n = super::einsum("ki,kjl->ijl", &[&b_small, &a_zero])
        .expect_err("overflow in n must return InvalidArgument");
    assert!(
        matches!(err_n, fire_types::FireError::InvalidArgument(ref s) if s.contains("overflow")),
        "unexpected n overflow error: {err_n:?}"
    );

    // Overflows `k` (contracted = j * k).
    let err_k = super::einsum("ijk,ljk->il", &[&a_zero, &a_zero])
        .expect_err("overflow in k must return InvalidArgument");
    assert!(
        matches!(err_k, fire_types::FireError::InvalidArgument(ref s) if s.contains("overflow")),
        "unexpected k overflow error: {err_k:?}"
    );
    Ok(())
}
