#![forbid(unsafe_code)]
//! Wave 1 parity and unit test suite covering signed views, shape ops, aliasing/version bumps,
//! backward gradients, `I64`/`F64`/`Bool` dtypes, stateful `Generator` replay, comparisons,
//! indexing/sorting, invalid error contracts, and CPU + OpenCL iGPU execution.

use fire::backend::{execution_stats, igpu_is_available};
use fire::prelude::*;
use fire::tensor::CompareOp;
use fire::types::Generator;

fn assert_allclose(label: &str, actual: &[f32], expected: &[f32], rtol: f32, atol: f32) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch ({} vs {})",
        actual.len(),
        expected.len()
    );
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let tol = atol + rtol * e.abs();
        let diff = (a - e).abs();
        assert!(
            diff <= tol,
            "{label}[{idx}]: actual={a} expected={e} diff={diff} > tol={tol}"
        );
    }
}

fn weighted_loss(out: &Tensor, weights: &[f32]) -> Tensor {
    let w = Tensor::from_f32(weights, out.dims(), out.device()).expect("weights");
    out.mul(&w)
        .expect("mul")
        .flatten(0, -1)
        .expect("flatten")
        .sum_dim(0, false)
        .expect("sum")
}

#[test]
fn wave1_shape_views_aliasing_and_version_safety() {
    let base = Tensor::from_f32(
        &(0..24).map(|i| i as f32).collect::<Vec<_>>(),
        &[2, 3, 4],
        Device::Cpu,
    )
    .unwrap();

    // Signed view/reshape with -1 inference.
    let v = base.view_signed(&[4, -1]).unwrap();
    assert!(v.is_view());
    assert_eq!(v.storage_id(), base.storage_id());
    assert_eq!(v.dims(), &[4, 6]);

    let r = base
        .transpose(1, 2)
        .unwrap()
        .reshape_signed(&[-1, 6])
        .unwrap();
    assert_eq!(r.dims(), &[4, 6]);

    // unsqueeze / squeeze / squeeze_dim / flatten
    let u = base.unsqueeze(-2).unwrap();
    assert!(u.is_view());
    assert_eq!(u.storage_id(), base.storage_id());
    assert_eq!(u.dims(), &[2, 3, 1, 4]);

    let sq_dim = u.squeeze_dim(2).unwrap();
    assert!(sq_dim.is_view());
    assert_eq!(sq_dim.dims(), &[2, 3, 4]);

    let sq_all = base
        .unsqueeze(0)
        .unwrap()
        .unsqueeze(-1)
        .unwrap()
        .squeeze()
        .unwrap();
    assert_eq!(sq_all.dims(), &[2, 3, 4]);

    let fl = base.flatten(1, 2).unwrap();
    assert_eq!(fl.dims(), &[2, 12]);

    // select + stepped slice share storage with expected offset & stride.
    let sel = base.select(1, -1).unwrap();
    assert!(sel.is_view());
    assert_eq!(sel.storage_id(), base.storage_id());
    assert_eq!(sel.dims(), &[2, 4]);
    assert_eq!(sel.storage_offset(), 8);
    assert_eq!(
        sel.to_f32_vec().unwrap(),
        vec![8.0, 9.0, 10.0, 11.0, 20.0, 21.0, 22.0, 23.0]
    );

    let sl = base.slice(2, Some(1), Some(4), 2).unwrap();
    assert!(sl.is_view());
    assert_eq!(sl.storage_id(), base.storage_id());
    assert_eq!(sl.dims(), &[2, 3, 2]);
    assert_eq!(sl.strides().as_slice(), &[12, 4, 2]);
    assert_eq!(sl.storage_offset(), 1);
    assert_eq!(
        sl.to_f32_vec().unwrap(),
        vec![1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 23.0]
    );

    // chunk / split zero-copy views
    let chunks = base.chunk(2, 2).unwrap();
    assert_eq!(chunks.len(), 2);
    assert!(chunks[0].is_view() && chunks[1].is_view());
    assert_eq!(chunks[0].storage_id(), base.storage_id());
    assert_eq!(chunks[0].dims(), &[2, 3, 2]);

    let splits = base.split(3, 2).unwrap();
    assert_eq!(splits.len(), 2);
    assert_eq!(splits[0].dims(), &[2, 3, 3]);
    assert_eq!(splits[1].dims(), &[2, 3, 1]);

    // In-place fill_, zero_, copy_, masked_fill_ mutate aliased storage and bump version.
    let target = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu).unwrap();
    let alias = target.select(0, 1).unwrap();
    let v0 = target.storage_version();
    alias.fill_(9.0).unwrap();
    let v1 = target.storage_version();
    assert!(v1 > v0);
    assert_eq!(
        target.to_f32_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 9.0, 9.0, 9.0]
    );

    let src = Tensor::from_f32(&[7.0, 8.0, 10.0], &[3], Device::Cpu).unwrap();
    alias.copy_(&src).unwrap();
    let v2 = target.storage_version();
    assert!(v2 > v1);
    assert_eq!(
        target.to_f32_vec().unwrap(),
        vec![1.0, 2.0, 3.0, 7.0, 8.0, 10.0]
    );

    let mask = Tensor::from_bool(&[true, false, true], &[1, 3], Device::Cpu).unwrap();
    target.masked_fill_(&mask, -5.0).unwrap();
    let v3 = target.storage_version();
    assert!(v3 > v2);
    assert_eq!(
        target.to_f32_vec().unwrap(),
        vec![-5.0, 2.0, -5.0, -5.0, 8.0, -5.0]
    );

    target.zero_().unwrap();
    assert!(target.storage_version() > v3);
    assert_eq!(target.to_f32_vec().unwrap(), vec![0.0; 6]);

    // Autograd version check catches fill_, copy_, and masked_fill_ on saved tensor.
    for mode in 0..3 {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
            .unwrap()
            .with_requires_grad(true);
        let y = x
            .mul(&x)
            .unwrap()
            .flatten(0, -1)
            .unwrap()
            .sum_dim(0, false)
            .unwrap();
        let view = x.select(0, 0).unwrap();
        match mode {
            0 => view.fill_(5.0).unwrap(),
            1 => {
                let s = Tensor::from_f32(&[6.0, 7.0], &[2], Device::Cpu).unwrap();
                view.copy_(&s).unwrap();
            }
            _ => {
                let m = Tensor::from_bool(&[true, false], &[2], Device::Cpu).unwrap();
                view.masked_fill_(&m, 0.0).unwrap();
            }
        }
        let err = y.backward().expect_err("must detect in-place mutation");
        assert!(matches!(err, FireError::VersionMismatch(_)));
    }
}

#[test]
fn wave1_shape_and_indexing_backward_gradients() {
    // unsqueeze backward
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let y = x.unsqueeze(1).unwrap();
    let w = [2.0, -1.0, 3.0, 0.5];
    weighted_loss(&y, &w).backward().unwrap();
    assert_allclose(
        "unsqueeze_grad",
        &x.grad().unwrap().to_f32_vec().unwrap(),
        &w,
        1e-5,
        1e-5,
    );

    // select backward
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let y = x.select(1, 2).unwrap();
    weighted_loss(&y, &[1.5, -2.0]).backward().unwrap();
    assert_allclose(
        "select_grad",
        &x.grad().unwrap().to_f32_vec().unwrap(),
        &[0.0, 0.0, 1.5, 0.0, 0.0, -2.0],
        1e-5,
        1e-5,
    );

    // stepped slice backward
    let x = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let y = x.slice(0, Some(1), Some(6), 2).unwrap();
    weighted_loss(&y, &[10.0, 20.0, 30.0]).backward().unwrap();
    assert_allclose(
        "slice_grad",
        &x.grad().unwrap().to_f32_vec().unwrap(),
        &[0.0, 10.0, 0.0, 20.0, 0.0, 30.0],
        1e-5,
        1e-5,
    );

    // cat & stack backward
    let a = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let b = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let c = Tensor::cat(&[&a, &b], 0).unwrap();
    weighted_loss(&c, &[1.0, 2.0, 3.0, 4.0]).backward().unwrap();
    assert_allclose(
        "cat_grad_a",
        &a.grad().unwrap().to_f32_vec().unwrap(),
        &[1.0, 2.0],
        1e-5,
        1e-5,
    );
    assert_allclose(
        "cat_grad_b",
        &b.grad().unwrap().to_f32_vec().unwrap(),
        &[3.0, 4.0],
        1e-5,
        1e-5,
    );

    a.zero_grad();
    b.zero_grad();
    let st = Tensor::stack(&[&a, &b], 1).unwrap();
    assert_eq!(st.dims(), &[2, 2]);
    weighted_loss(&st, &[1.0, 10.0, 2.0, 20.0])
        .backward()
        .unwrap();
    assert_allclose(
        "stack_grad_a",
        &a.grad().unwrap().to_f32_vec().unwrap(),
        &[1.0, 2.0],
        1e-5,
        1e-5,
    );
    assert_allclose(
        "stack_grad_b",
        &b.grad().unwrap().to_f32_vec().unwrap(),
        &[10.0, 20.0],
        1e-5,
        1e-5,
    );

    // repeat_interleave backward
    let r_in = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let r_out = r_in.repeat_interleave(2, 0).unwrap();
    assert_eq!(
        r_out.to_f32_vec().unwrap(),
        vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    );
    weighted_loss(&r_out, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        .backward()
        .unwrap();
    assert_allclose(
        "repeat_interleave_grad",
        &r_in.grad().unwrap().to_f32_vec().unwrap(),
        &[3.0, 7.0, 11.0],
        1e-5,
        1e-5,
    );

    // triu & tril backward
    let m = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let tu = m.triu(0).unwrap();
    assert_eq!(tu.to_f32_vec().unwrap(), vec![1.0, 2.0, 0.0, 4.0]);
    weighted_loss(&tu, &[5.0, 6.0, 7.0, 8.0])
        .backward()
        .unwrap();
    assert_allclose(
        "triu_grad",
        &m.grad().unwrap().to_f32_vec().unwrap(),
        &[5.0, 6.0, 0.0, 8.0],
        1e-5,
        1e-5,
    );

    m.zero_grad();
    let tl = m.tril(0).unwrap();
    assert_eq!(tl.to_f32_vec().unwrap(), vec![1.0, 0.0, 3.0, 4.0]);
    weighted_loss(&tl, &[5.0, 6.0, 7.0, 8.0])
        .backward()
        .unwrap();
    assert_allclose(
        "tril_grad",
        &m.grad().unwrap().to_f32_vec().unwrap(),
        &[5.0, 0.0, 7.0, 8.0],
        1e-5,
        1e-5,
    );

    // where_cond backward
    let cond = Tensor::from_bool(&[true, false, false, true], &[2, 2], Device::Cpu).unwrap();
    let wx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let wy = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let wo = Tensor::where_cond(&cond, &wx, &wy).unwrap();
    assert_eq!(wo.to_f32_vec().unwrap(), vec![1.0, 20.0, 30.0, 4.0]);
    weighted_loss(&wo, &[2.0, 3.0, 4.0, 5.0])
        .backward()
        .unwrap();
    assert_allclose(
        "where_grad_x",
        &wx.grad().unwrap().to_f32_vec().unwrap(),
        &[2.0, 0.0, 0.0, 5.0],
        1e-5,
        1e-5,
    );
    assert_allclose(
        "where_grad_y",
        &wy.grad().unwrap().to_f32_vec().unwrap(),
        &[0.0, 3.0, 4.0, 0.0],
        1e-5,
        1e-5,
    );

    // masked_fill backward
    let mx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let mo = mx.masked_fill(&cond, -9.0).unwrap();
    assert_eq!(mo.to_f32_vec().unwrap(), vec![-9.0, 2.0, 3.0, -9.0]);
    weighted_loss(&mo, &[2.0, 3.0, 4.0, 5.0])
        .backward()
        .unwrap();
    assert_allclose(
        "masked_fill_grad",
        &mx.grad().unwrap().to_f32_vec().unwrap(),
        &[0.0, 3.0, 4.0, 0.0],
        1e-5,
        1e-5,
    );

    // index_select backward with duplicate indices
    let ix = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let idx = Tensor::from_i32(&[2, 0, 2], &[3], Device::Cpu).unwrap();
    let io = ix.index_select(0, &idx).unwrap();
    assert_eq!(io.to_f32_vec().unwrap(), vec![30.0, 10.0, 30.0]);
    weighted_loss(&io, &[1.0, 2.0, 5.0]).backward().unwrap();
    assert_allclose(
        "index_select_grad",
        &ix.grad().unwrap().to_f32_vec().unwrap(),
        &[2.0, 0.0, 6.0],
        1e-5,
        1e-5,
    );

    // gather backward with duplicate indices
    let gx = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let gidx = Tensor::from_i64(&[2, 2, 0, 1], &[2, 2], Device::Cpu).unwrap();
    let go = gx.gather(1, &gidx).unwrap();
    assert_eq!(go.to_f32_vec().unwrap(), vec![3.0, 3.0, 4.0, 5.0]);
    weighted_loss(&go, &[1.0, 4.0, 2.0, 3.0])
        .backward()
        .unwrap();
    assert_allclose(
        "gather_grad",
        &gx.grad().unwrap().to_f32_vec().unwrap(),
        &[0.0, 0.0, 5.0, 2.0, 3.0, 0.0],
        1e-5,
        1e-5,
    );

    // scatter_add backward (both self and src!)
    let sx = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let ssrc = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let so = sx.scatter_add(1, &gidx, &ssrc).unwrap();
    assert_eq!(so.to_f32_vec().unwrap(), vec![0.0, 0.0, 3.0, 3.0, 4.0, 0.0]);
    weighted_loss(&so, &[1.0, 2.0, 5.0, 7.0, 11.0, 13.0])
        .backward()
        .unwrap();
    assert_allclose(
        "scatter_add_grad_self",
        &sx.grad().unwrap().to_f32_vec().unwrap(),
        &[1.0, 2.0, 5.0, 7.0, 11.0, 13.0],
        1e-5,
        1e-5,
    );
    assert_allclose(
        "scatter_add_grad_src",
        &ssrc.grad().unwrap().to_f32_vec().unwrap(),
        &[5.0, 5.0, 7.0, 11.0],
        1e-5,
        1e-5,
    );

    // topk & sort backward
    let tx = Tensor::from_f32(&[3.0, 1.0, 5.0, 2.0], &[4], Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let (tv, ti) = tx.topk(2, 0, true, true).unwrap();
    assert_eq!(tv.to_f32_vec().unwrap(), vec![5.0, 3.0]);
    assert_eq!(ti.to_i32_vec().unwrap(), vec![2, 0]);
    weighted_loss(&tv, &[10.0, 20.0]).backward().unwrap();
    assert_allclose(
        "topk_grad",
        &tx.grad().unwrap().to_f32_vec().unwrap(),
        &[20.0, 0.0, 10.0, 0.0],
        1e-5,
        1e-5,
    );

    tx.zero_grad();
    let (sv, si) = tx.sort(0, false).unwrap();
    assert_eq!(sv.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 5.0]);
    assert_eq!(si.to_i32_vec().unwrap(), vec![1, 3, 0, 2]);
    assert_eq!(
        tx.argsort(0, false).unwrap().to_i32_vec().unwrap(),
        vec![1, 3, 0, 2]
    );
    weighted_loss(&sv, &[1.0, 2.0, 3.0, 4.0])
        .backward()
        .unwrap();
    assert_allclose(
        "sort_grad",
        &tx.grad().unwrap().to_f32_vec().unwrap(),
        &[3.0, 1.0, 4.0, 2.0],
        1e-5,
        1e-5,
    );
}

#[test]
fn wave1_dtypes_factories_comparisons_and_generator_replay() {
    // True 64-bit I64 & F64 precision + Bool
    let big_i64 = vec![1_i64 << 45, -(1_i64 << 42), 0, 42];
    let ti64 = Tensor::from_i64(&big_i64, &[2, 2], Device::Cpu).unwrap();
    assert_eq!(ti64.dtype(), DType::I64);
    assert_eq!(ti64.to_i64_vec().unwrap(), big_i64);
    assert_eq!(
        ti64.select(0, 0)
            .unwrap()
            .select(0, 0)
            .unwrap()
            .item_i64()
            .unwrap(),
        1_i64 << 45
    );

    let hi_f64 = vec![std::f64::consts::PI, -1.000_000_000_000_123_4];
    let tf64 = Tensor::from_f64(&hi_f64, &[2], Device::Cpu).unwrap();
    assert_eq!(tf64.dtype(), DType::F64);
    assert_eq!(tf64.to_f64_vec().unwrap(), hi_f64);

    let tb = Tensor::from_bool(&[true, false, true], &[3], Device::Cpu).unwrap();
    assert_eq!(tb.to_bool_vec().unwrap(), vec![true, false, true]);
    assert!(tb.select(0, 0).unwrap().item_bool().unwrap());
    assert!(!tb.select(0, 1).unwrap().item_bool().unwrap());

    // Factories: empty, *_like, full_with_dtype, arange, linspace
    let z = Tensor::empty(&[2, 3], DType::F64, Device::Cpu).unwrap();
    assert_eq!(z.zeros_like().unwrap().dims(), &[2, 3]);
    assert_eq!(z.ones_like().unwrap().to_f64_vec().unwrap(), vec![1.0; 6]);
    assert_eq!(
        z.full_like(3.5).unwrap().to_f64_vec().unwrap(),
        vec![3.5; 6]
    );
    assert_eq!(
        Tensor::full_with_dtype(&[3], 7.0, DType::I64, Device::Cpu)
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![7, 7, 7]
    );
    assert_eq!(
        Tensor::arange(1.0, 7.0, 2.0, DType::I64, Device::Cpu)
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![1, 3, 5]
    );
    assert_allclose(
        "linspace",
        &Tensor::linspace(0.0, 1.0, 5, DType::F32, Device::Cpu)
            .unwrap()
            .to_f32_vec()
            .unwrap(),
        &[0.0, 0.25, 0.5, 0.75, 1.0],
        1e-6,
        1e-6,
    );

    // Comparisons, float predicates, logical ops, any/all
    let a = Tensor::from_f32(&[1.0, f32::NAN, f32::INFINITY, -2.0], &[4], Device::Cpu).unwrap();
    assert_eq!(
        a.isnan().unwrap().to_bool_vec().unwrap(),
        vec![false, true, false, false]
    );
    assert_eq!(
        a.isinf().unwrap().to_bool_vec().unwrap(),
        vec![false, false, true, false]
    );
    let b = Tensor::from_f32(&[1.0, 0.0, 10.0, -5.0], &[4], Device::Cpu).unwrap();
    assert_eq!(
        a.compare(CompareOp::Eq, &b).unwrap().to_bool_vec().unwrap(),
        vec![true, false, false, false]
    );
    assert_eq!(
        a.gt_scalar(0.0).unwrap().to_bool_vec().unwrap(),
        vec![true, false, true, false]
    );
    let c1 = Tensor::from_bool(&[true, false, true], &[3], Device::Cpu).unwrap();
    let c2 = Tensor::from_bool(&[false, false, true], &[3], Device::Cpu).unwrap();
    assert_eq!(
        c1.logical_not().unwrap().to_bool_vec().unwrap(),
        vec![false, true, false]
    );
    assert_eq!(
        c1.logical_and(&c2).unwrap().to_bool_vec().unwrap(),
        vec![false, false, true]
    );
    assert_eq!(
        c1.logical_or(&c2).unwrap().to_bool_vec().unwrap(),
        vec![true, false, true]
    );
    assert!(c1.any().unwrap());
    assert!(!c1.all().unwrap());
    let grid = Tensor::from_bool(&[true, true, false, true], &[2, 2], Device::Cpu).unwrap();
    assert_eq!(
        grid.all_dim(1, false).unwrap().to_bool_vec().unwrap(),
        vec![true, false]
    );
    assert_eq!(grid.any_dim(1, true).unwrap().dims(), &[2, 1]);

    // Stateful Generator replay & multinomial
    let mut g = Generator::new(42);
    assert_eq!(g.initial_seed(), 42);
    let _ = Tensor::rand_with_gen(&[8], &mut g, Device::Cpu).unwrap();
    let saved_state = g.get_state();

    let r1 = Tensor::randn_with_gen(&[6], &mut g, Device::Cpu)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let ri1 = Tensor::randint_with_gen(&[6], -5, 10, DType::I64, &mut g, Device::Cpu)
        .unwrap()
        .to_i64_vec()
        .unwrap();
    let b1 = Tensor::bernoulli_with_gen(&[8], 0.4, DType::Bool, &mut g, Device::Cpu)
        .unwrap()
        .to_bool_vec()
        .unwrap();
    let probs = Tensor::from_f32(&[0.1, 0.2, 0.3, 0.4], &[4], Device::Cpu).unwrap();
    let m1 = probs
        .multinomial(3, false, &mut g)
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(m1.len(), 3);
    // Without replacement: all drawn indices must be distinct and in 0..4.
    assert!(m1.iter().all(|&x| (0..4).contains(&x)));
    assert_ne!(m1[0], m1[1]);
    assert_ne!(m1[0], m1[2]);
    assert_ne!(m1[1], m1[2]);

    g.set_state(saved_state);
    let r2 = Tensor::randn_with_gen(&[6], &mut g, Device::Cpu)
        .unwrap()
        .to_f32_vec()
        .unwrap();
    let ri2 = Tensor::randint_with_gen(&[6], -5, 10, DType::I64, &mut g, Device::Cpu)
        .unwrap()
        .to_i64_vec()
        .unwrap();
    let b2 = Tensor::bernoulli_with_gen(&[8], 0.4, DType::Bool, &mut g, Device::Cpu)
        .unwrap()
        .to_bool_vec()
        .unwrap();
    let m2 = probs
        .multinomial(3, false, &mut g)
        .unwrap()
        .to_i32_vec()
        .unwrap();
    assert_eq!(r1, r2);
    assert_eq!(ri1, ri2);
    assert_eq!(b1, b2);
    assert_eq!(m1, m2);

    // uniform_ & normal_ in-place replay
    g.manual_seed(99);
    let buf = Tensor::zeros(&[5], DType::F32, Device::Cpu).unwrap();
    buf.uniform_(-2.0, 2.0, &mut g).unwrap();
    let u_vals = buf.to_f32_vec().unwrap();
    assert!(u_vals.iter().all(|&v| (-2.0..2.0).contains(&v)));
    buf.normal_(1.0, 0.5, &mut g).unwrap();
    let n_vals = buf.to_f32_vec().unwrap();

    g.manual_seed(99);
    let buf2 = Tensor::zeros(&[5], DType::F32, Device::Cpu).unwrap();
    buf2.uniform_(-2.0, 2.0, &mut g).unwrap();
    assert_eq!(buf2.to_f32_vec().unwrap(), u_vals);
    buf2.normal_(1.0, 0.5, &mut g).unwrap();
    assert_eq!(buf2.to_f32_vec().unwrap(), n_vals);
}

#[test]
fn wave1_invalid_error_contracts_and_igpu_parity() {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu).unwrap();
    assert_eq!(
        x.reshape_signed(&[-1, -1]).unwrap_err().error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        x.reshape_signed(&[4, -1]).unwrap_err().error_code(),
        "SHAPE_MISMATCH"
    );
    assert_eq!(
        x.slice(1, Some(0), Some(3), 0).unwrap_err().error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(x.select(1, 5).unwrap_err().error_code(), "OUT_OF_BOUNDS");

    let bad_idx = Tensor::from_i32(&[0, 9], &[2], Device::Cpu).unwrap();
    assert_eq!(
        x.index_select(0, &bad_idx).unwrap_err().error_code(),
        "OUT_OF_BOUNDS"
    );

    let bad_gidx = Tensor::from_i32(&[0, 5, 1, 2], &[2, 2], Device::Cpu).unwrap();
    assert_eq!(
        x.gather(1, &bad_gidx).unwrap_err().error_code(),
        "OUT_OF_BOUNDS"
    );
    assert_eq!(
        x.topk(5, 1, true, true).unwrap_err().error_code(),
        "OUT_OF_BOUNDS"
    );

    let v1d = Tensor::zeros(&[4], DType::F32, Device::Cpu).unwrap();
    assert_eq!(v1d.triu(0).unwrap_err().error_code(), "SHAPE_MISMATCH");

    if !igpu_is_available() && std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
        return;
    }
    assert!(
        igpu_is_available(),
        "Expected local OpenCL iGPU to be available (set FIRE_ALLOW_NO_IGPU=1 on CPU-only runners)"
    );

    // CPU vs iGPU parity across Wave 1 views, shape ops, compare, indexing, and backward.
    let x_cpu = Tensor::deterministic_sin(&[2, 4], 55.0, 1.5, Device::Cpu)
        .unwrap()
        .with_requires_grad(true);
    let x_gpu = x_cpu
        .to_device(Device::Igpu)
        .unwrap()
        .with_requires_grad(true);
    let mask_cpu = x_cpu.lt_scalar(0.0).unwrap();
    let mask_gpu = x_gpu.lt_scalar(0.0).unwrap();
    assert_eq!(
        mask_cpu.to_bool_vec().unwrap(),
        mask_gpu.to_bool_vec().unwrap()
    );

    let mf_cpu = x_cpu.masked_fill(&mask_cpu, -10.0).unwrap();
    let mf_gpu = x_gpu.masked_fill(&mask_gpu, -10.0).unwrap();
    assert_allclose(
        "igpu_masked_fill",
        &mf_gpu.to_f32_vec().unwrap(),
        &mf_cpu.to_f32_vec().unwrap(),
        5e-5,
        5e-5,
    );

    let (tv_cpu, ti_cpu) = x_cpu.topk(2, -1, true, true).unwrap();
    let (tv_gpu, ti_gpu) = x_gpu.topk(2, -1, true, true).unwrap();
    assert_allclose(
        "igpu_topk_vals",
        &tv_gpu.to_f32_vec().unwrap(),
        &tv_cpu.to_f32_vec().unwrap(),
        5e-5,
        5e-5,
    );
    assert_eq!(ti_gpu.to_i32_vec().unwrap(), ti_cpu.to_i32_vec().unwrap());

    let w = [1.0, 2.0, 3.0, 4.0];
    weighted_loss(&tv_cpu, &w).backward().unwrap();
    weighted_loss(&tv_gpu, &w).backward().unwrap();
    assert_allclose(
        "igpu_topk_grad",
        &x_gpu.grad().unwrap().to_f32_vec().unwrap(),
        &x_cpu.grad().unwrap().to_f32_vec().unwrap(),
        5e-5,
        5e-5,
    );
}

#[test]
fn wave1_remediation_clone_overflow_and_i64_bounds() {
    // 1. clone_tensor allocates independent storage and supports autograd backward.
    let orig = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu).unwrap();
    let cloned = orig.clone_tensor().unwrap();
    assert_ne!(cloned.storage_id(), orig.storage_id());
    cloned.fill_(99.0).unwrap();
    assert_eq!(orig.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0]);
    assert_eq!(cloned.to_f32_vec().unwrap(), vec![99.0, 99.0, 99.0]);

    let leaf = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)
        .unwrap()
        .with_requires_grad_checked(true)
        .unwrap();
    let leaf_clone = leaf.clone_tensor().unwrap();
    assert_ne!(leaf_clone.storage_id(), leaf.storage_id());
    assert!(leaf_clone.requires_grad());
    weighted_loss(&leaf_clone, &[2.0, 3.0, 4.0])
        .backward()
        .unwrap();
    assert_allclose(
        "clone_tensor_grad",
        &leaf.grad().unwrap().to_f32_vec().unwrap(),
        &[2.0, 3.0, 4.0],
        1e-5,
        1e-5,
    );

    // Non-float requires_grad=true is rejected with DTYPE_MISMATCH.
    assert_eq!(
        Tensor::zeros(&[2], DType::I64, Device::Cpu)
            .unwrap()
            .with_requires_grad_checked(true)
            .unwrap_err()
            .error_code(),
        "DTYPE_MISMATCH"
    );
    assert_eq!(
        Tensor::zeros(&[2], DType::Bool, Device::Cpu)
            .unwrap()
            .with_requires_grad_checked(true)
            .unwrap_err()
            .error_code(),
        "DTYPE_MISMATCH"
    );

    // 2. embedding & cross_entropy with I64 index (1 << 32) raise OUT_OF_BOUNDS (never wrap to 0).
    let emb_w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
    let wrap_idx = Tensor::from_i64(&[1_i64 << 32], &[1], Device::Cpu).unwrap();
    assert_eq!(
        emb_w.embedding(&wrap_idx).unwrap_err().error_code(),
        "OUT_OF_BOUNDS"
    );
    let ok_idx = Tensor::from_i64(&[1, 0], &[2], Device::Cpu).unwrap();
    assert_eq!(
        emb_w.embedding(&ok_idx).unwrap().to_f32_vec().unwrap(),
        vec![3.0, 4.0, 1.0, 2.0]
    );

    let logits = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
    let wrap_tgt = Tensor::from_i64(&[0, 1_i64 << 32], &[2], Device::Cpu).unwrap();
    assert_eq!(
        logits.cross_entropy(&wrap_tgt).unwrap_err().error_code(),
        "OUT_OF_BOUNDS"
    );
    let ok_tgt = Tensor::from_i64(&[0, 1], &[2], Device::Cpu).unwrap();
    assert!(logits
        .cross_entropy(&ok_tgt)
        .unwrap()
        .item_f32()
        .unwrap()
        .is_finite());

    // 3. Overflowing shapes are rejected cleanly without wrapping numel to 0.
    let big_dim = 1_usize << (usize::BITS / 2 + 1);
    assert_eq!(
        Tensor::zeros(&[big_dim, big_dim], DType::F32, Device::Cpu)
            .unwrap_err()
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        Tensor::from_bytes(&[], &[big_dim, big_dim], DType::F32, Device::Cpu)
            .unwrap_err()
            .error_code(),
        "INVALID_ARGUMENT"
    );
}

#[test]
fn wave1_remediation_f64_and_pow_precision() {
    // 4. Full-precision F64 arithmetic, matmul, reduction, and backward (no f32 truncation).
    let a = Tensor::from_f64(&[1.0_f64, 1e100_f64], &[2], Device::Cpu).unwrap();
    let b = Tensor::from_f64(&[1e-12_f64, 1.0_f64], &[2], Device::Cpu).unwrap();
    let sum = a.add(&b).unwrap();
    assert_eq!(sum.dtype(), DType::F64);
    let sum_vals = sum.to_f64_vec().unwrap();
    assert!((sum_vals[0] - (1.0_f64 + 1e-12_f64)).abs() < 1e-15);
    assert!(sum_vals[1].is_finite() && (sum_vals[1] - 1e100_f64).abs() <= 1e86);

    let m1 = Tensor::from_f64(&[1.0 + 1e-12, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad_checked(true)
        .unwrap();
    let m2 = Tensor::from_f64(&[1.0, 1e-12, 0.0, 1.0], &[2, 2], Device::Cpu)
        .unwrap()
        .with_requires_grad_checked(true)
        .unwrap();
    let prod = m1.matmul(&m2).unwrap();
    assert_eq!(prod.dtype(), DType::F64);
    let prod_vals = prod.to_f64_vec().unwrap();
    assert!((prod_vals[0] - (1.0_f64 + 1e-12_f64)).abs() < 1e-15);
    assert!((prod_vals[1] - ((1.0_f64 + 1e-12_f64) * 1e-12_f64 + 2.0_f64)).abs() < 1e-15);

    let loss = prod.flatten(0, -1).unwrap().sum_dim(0, false).unwrap();
    assert_eq!(loss.dtype(), DType::F64);
    loss.backward().unwrap();
    let gm1 = m1.grad().unwrap();
    assert_eq!(gm1.dtype(), DType::F64);
    let gm1_vals = gm1.to_f64_vec().unwrap();
    let expected_gm1 = [1.0_f64 + 1e-12_f64, 1.0_f64, 1.0_f64 + 1e-12_f64, 1.0_f64];
    for (act, exp) in gm1_vals.iter().zip(expected_gm1.iter()) {
        assert!(
            (act - exp).abs() < 1e-14,
            "f64 grad mismatch: {act} vs {exp}"
        );
    }

    // 5. pow_scalar & pow_tensor edge cases (negative bases, 0^1.5 grad, x^0 grad, 0^0).
    let neg = Tensor::from_f32(&[-2.0, -3.0], &[2], Device::Cpu).unwrap();
    assert_allclose(
        "neg_pow_neg2",
        &neg.pow_scalar(-2.0).unwrap().to_f32_vec().unwrap(),
        &[0.25, 1.0 / 9.0],
        1e-5,
        1e-5,
    );
    assert_allclose(
        "neg_pow_4",
        &neg.pow_scalar(4.0).unwrap().to_f32_vec().unwrap(),
        &[16.0, 81.0],
        1e-5,
        1e-5,
    );
    let exp2 = Tensor::from_f32(&[2.0], &[1], Device::Cpu).unwrap();
    assert_allclose(
        "neg_pow_tensor2",
        &neg.pow_tensor(&exp2).unwrap().to_f32_vec().unwrap(),
        &[4.0, 9.0],
        1e-5,
        1e-5,
    );

    let z_base = Tensor::from_f32(&[0.0, 4.0], &[2], Device::Cpu)
        .unwrap()
        .with_requires_grad_checked(true)
        .unwrap();
    let z_pow = z_base.pow_scalar(1.5).unwrap();
    z_pow.sum_dim(0, false).unwrap().backward().unwrap();
    assert_allclose(
        "zero_pow_1_5_grad",
        &z_base.grad().unwrap().to_f32_vec().unwrap(),
        &[0.0, 3.0],
        1e-5,
        1e-5,
    );

    let x0 = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)
        .unwrap()
        .with_requires_grad_checked(true)
        .unwrap();
    let y0 = x0.pow_scalar(0.0).unwrap();
    assert!(y0.requires_grad());
    assert_eq!(y0.to_f32_vec().unwrap(), vec![1.0, 1.0]);
    y0.sum_dim(0, false).unwrap().backward().unwrap();
    assert_eq!(x0.grad().unwrap().to_f32_vec().unwrap(), vec![0.0, 0.0]);

    let zero_t = Tensor::from_f32(&[0.0], &[1], Device::Cpu).unwrap();
    assert_eq!(
        zero_t.pow_tensor(&zero_t).unwrap().to_f32_vec().unwrap(),
        vec![1.0]
    );
}

#[test]
fn wave1_remediation_i64_precision_and_edge_cases() {
    // 7. Exact I64 > 2^53 scalar compare, arange_i64, full_i64, fill_i64_, masked_fill_i64/f64.
    let big = (1_i64 << 53) + 1;
    let t_big = Tensor::from_i64(&[1_i64 << 53, big, big + 1], &[3], Device::Cpu).unwrap();
    assert_eq!(
        t_big
            .compare_scalar_i64(CompareOp::Eq, big)
            .unwrap()
            .to_bool_vec()
            .unwrap(),
        vec![false, true, false]
    );
    assert_eq!(
        Tensor::arange_i64(big, big + 4, 1, DType::I64, Device::Cpu)
            .unwrap()
            .to_i64_vec()
            .unwrap(),
        vec![big, big + 1, big + 2, big + 3]
    );
    let fi = Tensor::full_i64(&[2], big, DType::I64, Device::Cpu).unwrap();
    assert_eq!(fi.to_i64_vec().unwrap(), vec![big, big]);
    fi.fill_i64_(big + 2).unwrap();
    assert_eq!(fi.to_i64_vec().unwrap(), vec![big + 2, big + 2]);

    let m2 = Tensor::from_bool(&[false, true], &[2], Device::Cpu).unwrap();
    let i32_t = Tensor::from_i32(&[1, 2], &[2], Device::Cpu).unwrap();
    assert_eq!(
        i32_t
            .masked_fill_i64(&m2, 1_000_000_001)
            .unwrap()
            .to_i32_vec()
            .unwrap(),
        vec![1, 1_000_000_001]
    );
    let f64_t = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu).unwrap();
    let hi = 1.0_f64 + 1e-12_f64;
    let f64_filled = f64_t.masked_fill(&m2, hi).unwrap().to_f64_vec().unwrap();
    assert!((f64_filled[1] - hi).abs() < 1e-15);

    // 8a. chunk on dim_size == 0.
    let empty_mat = Tensor::zeros(&[0, 4], DType::F32, Device::Cpu).unwrap();
    let zero_chunks = empty_mat.chunk(3, 0).unwrap();
    assert_eq!(zero_chunks.len(), 3);
    for ch in &zero_chunks {
        assert_eq!(ch.dims(), &[0, 4]);
    }

    // 8b. Out-of-place masked_fill bidirectional broadcast (x=[1,4], mask=[2,4]) + backward.
    let bcast_x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4], Device::Cpu)
        .unwrap()
        .with_requires_grad_checked(true)
        .unwrap();
    let bcast_m = Tensor::from_bool(
        &[false, true, false, true, true, false, false, true],
        &[2, 4],
        Device::Cpu,
    )
    .unwrap();
    let bcast_out = bcast_x.masked_fill(&bcast_m, -5.0).unwrap();
    assert_eq!(bcast_out.dims(), &[2, 4]);
    assert_eq!(
        bcast_out.to_f32_vec().unwrap(),
        vec![1.0, -5.0, 3.0, -5.0, -5.0, 2.0, 3.0, -5.0]
    );
    weighted_loss(&bcast_out, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        .backward()
        .unwrap();
    assert_allclose(
        "masked_fill_bcast_grad",
        &bcast_x.grad().unwrap().to_f32_vec().unwrap(),
        &[1.0, 6.0, 10.0, 0.0],
        1e-5,
        1e-5,
    );

    // 8c. 0-D scalar transpose / any_dim / topk / sort / gather / scatter_add + any_tensor/all_tensor.
    let s0 = Tensor::from_f32(&[3.5], &[], Device::Cpu).unwrap();
    assert_eq!(s0.transpose(0, 0).unwrap().to_f32_vec().unwrap(), vec![3.5]);
    assert!(s0.any_dim(0, false).unwrap().item_bool().unwrap());
    let (tv0, ti0) = s0.topk(1, 0, true, true).unwrap();
    assert!(tv0.dims().is_empty());
    assert!(ti0.dims().is_empty());
    assert_eq!(tv0.item_f32().unwrap(), 3.5);
    assert_eq!(ti0.to_i32_vec().unwrap(), vec![0]);
    let (sv0, si0) = s0.sort(0, false).unwrap();
    assert!(sv0.dims().is_empty());
    assert!(si0.dims().is_empty());
    let idx0 = Tensor::from_i32(&[0], &[], Device::Cpu).unwrap();
    assert_eq!(s0.gather(0, &idx0).unwrap().item_f32().unwrap(), 3.5);
    let src0 = Tensor::from_f32(&[2.5], &[], Device::Cpu).unwrap();
    assert_eq!(
        s0.scatter_add(0, &idx0, &src0).unwrap().item_f32().unwrap(),
        6.0
    );

    let bf = Tensor::from_bool(&[false, true], &[2], Device::Cpu).unwrap();
    let any_t = bf.any_tensor().unwrap();
    let all_t = bf.all_tensor().unwrap();
    assert!(any_t.dims().is_empty());
    assert_eq!(any_t.dtype(), DType::Bool);
    assert!(any_t.item_bool().unwrap());
    assert!(all_t.dims().is_empty());
    assert_eq!(all_t.dtype(), DType::Bool);
    assert!(!all_t.item_bool().unwrap());

    // 8d. arange(5, 1, 1) error, randint narrow-int bounds, expand_signed(-1, 3), narrow_signed.
    assert_eq!(
        Tensor::arange(5.0, 1.0, 1.0, DType::F32, Device::Cpu)
            .unwrap_err()
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        Tensor::arange_i64(5, 1, 1, DType::I64, Device::Cpu)
            .unwrap_err()
            .error_code(),
        "INVALID_ARGUMENT"
    );
    let mut g = Generator::new(7);
    assert_eq!(
        Tensor::randint_with_gen(&[4], 0, 300, DType::U8, &mut g, Device::Cpu)
            .unwrap_err()
            .error_code(),
        "INVALID_ARGUMENT"
    );
    assert_eq!(
        Tensor::randint_with_gen(&[4], -200, 10, DType::I8, &mut g, Device::Cpu)
            .unwrap_err()
            .error_code(),
        "INVALID_ARGUMENT"
    );
    let col = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu).unwrap();
    let exp = col.expand_signed(&[-1, 3]).unwrap();
    assert_eq!(exp.dims(), &[2, 3]);
    assert_eq!(
        exp.to_f32_vec().unwrap(),
        vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]
    );
    let row = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu).unwrap();
    assert_eq!(
        row.narrow_signed(0, -2, 2).unwrap().to_f32_vec().unwrap(),
        vec![30.0, 40.0]
    );

    // 8e. scatter_add on I8 / U8 / Bool.
    let sc_idx = Tensor::from_i32(&[1, 1], &[2], Device::Cpu).unwrap();
    let x_i8 = Tensor::from_bytes(&[1_u8, 2, 3], &[3], DType::I8, Device::Cpu).unwrap();
    let s_i8 = Tensor::from_bytes(&[10_u8, 20], &[2], DType::I8, Device::Cpu).unwrap();
    assert_eq!(
        x_i8.scatter_add(0, &sc_idx, &s_i8)
            .unwrap()
            .to_bytes()
            .unwrap(),
        vec![1_u8, 32, 3]
    );
    let x_u8 = Tensor::from_bytes(&[1_u8, 2, 3], &[3], DType::U8, Device::Cpu).unwrap();
    let s_u8 = Tensor::from_bytes(&[10_u8, 20], &[2], DType::U8, Device::Cpu).unwrap();
    assert_eq!(
        x_u8.scatter_add(0, &sc_idx, &s_u8)
            .unwrap()
            .to_bytes()
            .unwrap(),
        vec![1_u8, 32, 3]
    );
    let x_b = Tensor::from_bool(&[false, false, true], &[3], Device::Cpu).unwrap();
    let b_idx = Tensor::from_i32(&[0, 1], &[2], Device::Cpu).unwrap();
    let s_b = Tensor::from_bool(&[true, false], &[2], Device::Cpu).unwrap();
    assert_eq!(
        x_b.scatter_add(0, &b_idx, &s_b)
            .unwrap()
            .to_bool_vec()
            .unwrap(),
        vec![true, false, true]
    );

    // 8f. Self-aliasing safety: copy_(self.T), add_scaled_(self), masked_fill_(self).
    let sq = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
    let sq_t = sq.transpose(0, 1).unwrap();
    sq.copy_(&sq_t).unwrap();
    assert_eq!(sq.to_f32_vec().unwrap(), vec![1.0, 3.0, 2.0, 4.0]);

    let vec_self = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu).unwrap();
    vec_self.add_scaled_(&vec_self, 2.0).unwrap();
    assert_eq!(vec_self.to_f32_vec().unwrap(), vec![3.0, 6.0, 9.0]);

    let bm = Tensor::from_bool(&[true, false, true], &[3], Device::Cpu).unwrap();
    bm.masked_fill_(&bm, 0.0).unwrap();
    assert_eq!(bm.to_bool_vec().unwrap(), vec![false, false, false]);

    // 8g. bool_reduce_dim empty axis fallback telemetry on iGPU.
    if igpu_is_available() {
        let empty_gpu = Tensor::zeros(&[2, 0], DType::Bool, Device::Igpu).unwrap();
        let fb_before_any = execution_stats().cpu_fallback_ops;
        let any_empty = empty_gpu.any_dim(1, false).unwrap();
        let fb_after_any = execution_stats().cpu_fallback_ops;
        assert_eq!(any_empty.to_bool_vec().unwrap(), vec![false, false]);
        assert!(fb_after_any > fb_before_any);

        let fb_before_all = execution_stats().cpu_fallback_ops;
        let all_empty = empty_gpu.all_dim(1, false).unwrap();
        let fb_after_all = execution_stats().cpu_fallback_ops;
        assert_eq!(all_empty.to_bool_vec().unwrap(), vec![true, true]);
        assert!(fb_after_all > fb_before_all);
    }
}
