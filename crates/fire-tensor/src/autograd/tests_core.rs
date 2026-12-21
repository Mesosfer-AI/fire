use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use fire_types::{Device, FireError, FireResult};

use super::engine::{
    accumulate_leaf_grad, build_topo_order_multi, precompute_topo_ancestors, AncestorGraph,
};
use super::{grad, grad_ext, no_grad};
use crate::tensor::Tensor;

pub(super) fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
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
fn ancestor_snapshot_keeps_branches_and_historical_ids_separate() {
    let graph = Arc::new(AncestorGraph {
        inputs: HashMap::from([
            (2, vec![1]),
            (3, vec![2]),
            (4, vec![2]),
            (5, vec![3, 4]),
            (6, vec![7]),
        ]),
        inherited: HashMap::from([(2, vec![6])]),
    });
    let mut reached = HashSet::new();
    graph.at(5).extend_set(&mut reached);
    assert_eq!(reached, HashSet::from([1, 2, 3, 4, 6]));
    assert!(!graph.at(3).any(|id| *id == 4));
    let mut merged = graph.at(5);
    merged.merge(graph.at(6));
    reached.clear();
    merged.extend_set(&mut reached);
    assert_eq!(reached, HashSet::from([1, 2, 3, 4, 6, 7]));
}

#[test]
fn ancestor_snapshot_stores_only_direct_edges_in_long_chain() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?.with_requires_grad(true);
    let mut y = x.clone();
    for _ in 0..938 {
        y = y.add(&x)?;
    }
    let topo = build_topo_order_multi(&[&y]);
    let graph = precompute_topo_ancestors(&topo);
    assert_eq!(graph.inputs.len(), 938);
    assert_eq!(graph.inputs.values().map(Vec::len).sum::<usize>(), 1876);
    assert!(graph.inherited.is_empty());
    let mut reached = HashSet::new();
    graph.at(y.id()).extend_set(&mut reached);
    assert_eq!(reached.len(), 938);
    assert!(reached.contains(&x.id()));
    assert!(!reached.contains(&y.id()));
    y.backward()?;
    Ok(())
}

#[test]
fn consumed_graph_tracker_does_not_pin_unconsumed_ancestors() -> FireResult<()> {
    let x = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let one = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?;
    let u_weak;
    let mid_weak;
    {
        let u = x.mul(&x)?;
        let mid = u.add(&one)?;
        let h = mid.mul(&mid)?.sum_dims(&[], false)?;
        u_weak = u.debug_weak_handle();
        mid_weak = mid.debug_weak_handle();
        // Partial `grad` consumes `h` and stops at `mid`; `u` and `mid` remain unconsumed.
        let g = grad(&[&h], &[&mid], None, false, false)?;
        assert!(g[0].is_some());
    }
    // Without even triggering ConsumedGraphTracker GC, unconsumed ancestors are already freed.
    assert_eq!(
        u_weak.strong_count(),
        0,
        "ConsumedGraphTracker strongly pinned unconsumed ancestor `u`"
    );
    assert_eq!(
        mid_weak.strong_count(),
        0,
        "ConsumedGraphTracker strongly pinned unconsumed ancestor `mid`"
    );
    Ok(())
}

#[test]
fn consumed_graph_tracker_catches_double_backward_after_unconsumed_intermediates_dropped(
) -> FireResult<()> {
    let x = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let one = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?;
    let a_weak;
    let b_weak;
    let c = {
        let a = x.mul(&x)?;
        let b = a.add(&one)?;
        let c = b.mul(&b)?;
        a_weak = a.debug_weak_handle();
        b_weak = b.debug_weak_handle();
        // Partial `grad` consumes `c` and stops at unconsumed `b`.
        let g = grad(&[&c.sum_dims(&[], false)?], &[&b], None, false, false)?;
        assert!(g[0].is_some());
        c
    };
    // Unconsumed intermediates `a` and `b` must drop immediately (zero strong pinning).
    assert_eq!(
        a_weak.strong_count(),
        0,
        "ConsumedGraphTracker strongly pinned dropped unconsumed ancestor `a`"
    );
    assert_eq!(
        b_weak.strong_count(),
        0,
        "ConsumedGraphTracker strongly pinned dropped unconsumed ancestor `b`"
    );

    // Even after `a` and `b` are dropped, `c + x` must detect that `c` was consumed on a
    // path from `x` and fail with the double-backward error instead of silently returning 1.
    let loss = c.add(&x)?.sum_dims(&[], false)?;
    let err = grad(&[&loss], &[&x], None, false, false)
        .expect_err("expected second-time backward error after dropping unconsumed intermediates");
    assert!(
        matches!(err, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
        "expected InvalidArgument containing 'second time', got {err:?}"
    );

    let err_unused = grad_ext(&[c.sum_dims(&[], false)?], &[x], None, false, false, true)
        .expect_err("expected second-time backward error even with allow_unused=true");
    assert!(
        matches!(err_unused, FireError::InvalidArgument(ref msg) if msg.contains("second time")),
        "expected InvalidArgument containing 'second time', got {err_unused:?}"
    );
    Ok(())
}

#[test]
fn retain_grad_non_leaf_accumulation_grad_isolation_and_cycle_safety() -> FireResult<()> {
    // 1. Non-grad tensor fails with InvalidArgument; leaf tensor is a no-op with retains_grad=false.
    let plain = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;
    let err = plain
        .retain_grad()
        .expect_err("retain_grad on requires_grad=false must fail");
    assert!(matches!(err, FireError::InvalidArgument(_)));
    assert!(!plain.retains_grad());

    let x = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
    x.retain_grad()?;
    assert!(!x.retains_grad());

    // 2. Non-leaf retain_grad populates .grad on backward(), accumulates on repeated backward(retain_graph=true),
    //    and is NOT written by autograd::grad.
    let mid = x.mul(&x)?; // mid = [4, 9]
    assert!(!mid.retains_grad());
    mid.retain_grad()?;
    assert!(mid.retains_grad());
    let y = mid.mul(&mid)?.sum_dims(&[], false)?; // y = sum(mid^2) => dy/dmid = 2*mid = [8, 18]

    let g_only = grad(&[&y], &[&x], None, true, false)?;
    assert!(g_only[0].is_some());
    assert!(
        mid.grad().is_none(),
        "autograd::grad must not write retained .grad"
    );

    y.backward_ext(true)?;
    let gm1 = mid.grad().expect("retained grad after first backward");
    assert_close("retain.gm1", &gm1.to_f32_vec()?, &[8.0, 18.0], 1e-5);

    y.backward()?;
    let gm2 = mid.grad().expect("retained grad after second backward");
    assert_close("retain.gm2", &gm2.to_f32_vec()?, &[16.0, 36.0], 1e-5);

    // 3. Cycle safety: create_graph=true retained .grad on non-leaf must not leak TensorInner on drop.
    let mid_weak;
    let x2_weak;
    {
        let x2 = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        x2_weak = x2.debug_weak_handle();
        let m2 = x2.mul(&x2)?;
        mid_weak = m2.debug_weak_handle();
        m2.retain_grad()?;
        let y2 = m2.mul(&m2)?.sum_dims(&[], false)?;
        y2.backward_with_options(None, true, true)?;
        let gm = m2.grad().expect("retained create_graph grad");
        assert!(gm.requires_grad());
        assert_close("retain_cg.gm", &gm.to_f32_vec()?, &[8.0, 18.0], 1e-5);
        // Differentiate through retained non-leaf grad back to x2: d(sum(2*x^2))/dx = 4*x = [8, -12].
        x2.zero_grad();
        gm.sum_dims(&[], false)?.backward()?;
        let gx2 = x2
            .grad()
            .expect("2nd order grad via retained non-leaf grad");
        assert_close("retain_cg.gx2", &gx2.to_f32_vec()?, &[8.0, -12.0], 1e-5);
        drop(gm);
        // Intentionally drop x2, m2, y2 without calling m2.zero_grad().
    }
    assert_eq!(
        mid_weak.strong_count(),
        0,
        "non-leaf TensorInner leaked via retained create_graph .grad cycle"
    );
    assert_eq!(
        x2_weak.strong_count(),
        0,
        "leaf TensorInner leaked via retained create_graph .grad cycle"
    );
    Ok(())
}

#[test]
fn mutual_grad_hook_cycle_self_set_grad_dead_owner_and_inplace_view_hooks() -> FireResult<()> {
    use std::sync::atomic::{AtomicBool, AtomicUsize};

    // 1. 2-tensor mutual gradient hook cycle (`a` hook returns `b`, `b` hook returns `a`)
    //    must break cleanly via strict monotonic ID DAG order on `.grad` LeafGradOwner edges.
    let a_weak;
    let b_weak;
    {
        let a = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        a_weak = a.debug_weak_handle();
        b_weak = b.debug_weak_handle();
        let a_for_b = a.clone();
        let b_for_a = b.clone();
        let ha = a.register_hook(move |_g| Ok(Some(b_for_a.clone())))?;
        let hb = b.register_hook(move |_g| Ok(Some(a_for_b.clone())))?;
        a.add(&b)?.sum_dims(&[], false)?.backward()?;
        ha.remove();
        hb.remove();
        assert!(a.grad().is_some());
        assert!(b.grad().is_some());
    }
    assert_eq!(
        a_weak.strong_count(),
        0,
        "2-tensor mutual grad hook cycle leaked tensor `a`"
    );
    assert_eq!(
        b_weak.strong_count(),
        0,
        "2-tensor mutual grad hook cycle leaked tensor `b`"
    );

    // 2. Direct `x.set_grad(Some(x.clone()))` must not leak via self-cycle.
    let self_set_weak;
    {
        let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
        self_set_weak = x.debug_weak_handle();
        x.set_grad(Some(x.clone()));
        assert!(x.grad().is_some());
    }
    assert_eq!(
        self_set_weak.strong_count(),
        0,
        "x.set_grad(Some(x.clone())) leaked TensorInner"
    );

    // 3. `set_grad_if_owner_alive` on a tensor whose `LeafGradOwner` has dropped returns
    //    `false`, does not store or leak the gradient, and skips post-accumulate hooks.
    let dead_leaf_weak;
    let grad_weak;
    let post_hook_ran = Arc::new(AtomicBool::new(false));
    let post_hook_flag = Arc::clone(&post_hook_ran);
    {
        let (_hook_handle, stripped_leaf) = {
            let leaf = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
            dead_leaf_weak = leaf.debug_weak_handle();
            let h = leaf.register_post_accumulate_grad_hook(Arc::new(move |_t| {
                post_hook_flag.store(true, Ordering::SeqCst);
                Ok(())
            }))?;
            (h, leaf.strip_grad_owner())
        };
        assert!(!stripped_leaf.is_grad_owner_alive());
        let g = Tensor::from_f32(&[5.0], &[1], Device::Cpu)?.with_requires_grad(true);
        grad_weak = g.debug_weak_handle();
        assert!(
            !stripped_leaf.set_grad_if_owner_alive(g),
            "set_grad_if_owner_alive must return false once LeafGradOwner dropped"
        );
        assert!(
            stripped_leaf.grad().is_none(),
            "set_grad_if_owner_alive must not populate .grad after LeafGradOwner dropped"
        );
        assert_eq!(
            grad_weak.strong_count(),
            0,
            "rejected gradient tensor must be dropped immediately without leaking"
        );

        let g2 = Tensor::from_f32(&[7.0], &[1], Device::Cpu)?;
        accumulate_leaf_grad(&stripped_leaf, g2)?;
        assert!(stripped_leaf.grad().is_none());
        assert!(
            !post_hook_ran.load(Ordering::SeqCst),
            "post-accumulate hook must not run when set_grad_if_owner_alive returns false"
        );
    }
    assert_eq!(
        dead_leaf_weak.strong_count(),
        0,
        "stripped leaf leaked after rejected set_grad_if_owner_alive"
    );

    // 4. `apply_inplace_view_metadata` preserves hooks on live clones sharing the old id
    //    by allocating a fresh id when `Arc::strong_count > 1`, and transfers them when unique.
    let shared_hits = Arc::new(AtomicUsize::new(0));
    let shared_hits_clone = Arc::clone(&shared_hits);
    let orig = Tensor::from_f32(&[2.0, 3.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let _h_shared = orig.register_hook(move |_g| {
        shared_hits_clone.fetch_add(1, Ordering::SeqCst);
        Ok(None)
    })?;
    let orig_id = orig.id();
    {
        let mut sibling = orig.clone();
        no_grad(|| sibling.squeeze_(Some(0)))?;
        assert_ne!(
            sibling.id(),
            orig_id,
            "inplace view mutator with live clones must allocate a fresh tensor id"
        );
    }
    orig.mul(&orig)?.sum_dims(&[], false)?.backward()?;
    assert_eq!(
        shared_hits.load(Ordering::SeqCst),
        1,
        "live clone must keep its hooks after sibling inplace view mutation drops"
    );

    let solo_hits = Arc::new(AtomicUsize::new(0));
    let solo_hits_clone = Arc::clone(&solo_hits);
    let mut solo = Tensor::from_f32(&[2.0, 3.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let _h_solo = solo.register_hook(move |_g| {
        solo_hits_clone.fetch_add(1, Ordering::SeqCst);
        Ok(None)
    })?;
    let solo_id = solo.id();
    no_grad(|| solo.squeeze_(Some(0)))?;
    assert_eq!(solo.id(), solo_id);
    solo.mul(&solo)?.sum_dims(&[], false)?.backward()?;
    assert_eq!(solo_hits.load(Ordering::SeqCst), 1);

    // 5. set_grad cycle safety on non-grad, mixed non-grad/grad, and dead-owner stripped handles.
    let non_grad_weak;
    {
        let ng = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?;
        non_grad_weak = ng.debug_weak_handle();
        ng.set_grad(Some(ng.clone()));
    }
    assert_eq!(
        non_grad_weak.strong_count(),
        0,
        "requires_grad=false set_grad self-cycle must not leak"
    );

    let (mix_a_weak, mix_b_weak);
    {
        let a = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?;
        let b = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?.with_requires_grad(true);
        mix_a_weak = a.debug_weak_handle();
        mix_b_weak = b.debug_weak_handle();
        a.set_grad(Some(b.clone()));
        b.set_grad(Some(a.clone()));
    }
    assert_eq!(mix_a_weak.strong_count(), 0);
    assert_eq!(mix_b_weak.strong_count(), 0);

    let dead_stripped_weak;
    {
        let stripped = {
            let x = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?.with_requires_grad(true);
            dead_stripped_weak = x.debug_weak_handle();
            x.set_grad(Some(x.clone()));
            x.grad().expect("grad")
        };
        stripped.set_grad(Some(stripped.clone()));
        assert!(stripped.grad().is_none());
    }
    assert_eq!(
        dead_stripped_weak.strong_count(),
        0,
        "dead-owner stripped handle set_grad must not leak"
    );

    // 6. Stripped handle mutated via apply_inplace_view_metadata maintains
    //    `grad_owner_alive == leaf_grad_owner.is_some()` and stays cycle-free.
    let stripped_view_weak;
    {
        let s = {
            let seed =
                Tensor::from_f32(&[2.0, 3.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
            let mut stripped = grad_ext(
                std::slice::from_ref(&seed),
                std::slice::from_ref(&seed),
                Some(std::slice::from_ref(&seed)),
                false,
                true,
                false,
            )?[0]
                .clone()
                .expect("stripped");
            no_grad(|| stripped.squeeze_(Some(0)))?;
            stripped
        };
        stripped_view_weak = s.debug_weak_handle();
        let y = s.mul(&s)?.sum_dims(&[], false)?;
        y.backward_with_options(None, true, true)?;
    }
    assert_eq!(
        stripped_view_weak.strong_count(),
        0,
        "stripped handle after inplace view mutation must remain cycle-free"
    );

    // 7. Shared clone retains_grad preserved when sibling mutates view under grad mode.
    let base_leaf = Tensor::from_f32(&[2.0, 3.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);
    let shared_mid = base_leaf.mul(&base_leaf)?;
    shared_mid.retain_grad()?;
    let mut sibling_mid = shared_mid.clone();
    sibling_mid.squeeze_(Some(0))?;
    assert!(
        shared_mid.retains_grad(),
        "original clone must keep retains_grad when sibling mutates view"
    );

    Ok(())
}

#[test]
fn autograd_graph_edges_release_intermediate_storage_during_forward() -> FireResult<()> {
    let x = Tensor::from_f32(&[0.25, -0.5, 0.75, 1.0], &[4], Device::Cpu)?.with_requires_grad(true);
    let two = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?;
    let one = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;

    let (loss, weak_a, weak_b, weak_d) = {
        let a = x.mul(&two)?;
        let weak_a = a.storage().downgrade();
        let b = a.add(&one)?;
        let weak_b = b.storage().downgrade();
        let c = b.reshape(&[2, 2])?;
        let d = c.tanh()?;
        let weak_d = d.storage().downgrade();
        let loss = d.sum_dims(&[], false)?;
        (loss, weak_a, weak_b, weak_d)
    };

    assert!(
        weak_a.upgrade().is_none(),
        "AddSubBackward edge must not pin upstream intermediate storage"
    );
    assert!(
        weak_b.upgrade().is_none(),
        "ReshapeBackward/UnaryBackward(Tanh) edge must not pin pre-tanh storage"
    );
    assert!(
        weak_d.upgrade().is_some(),
        "UnaryBackward(Tanh) SavedTensor must keep tanh output storage alive"
    );

    // Second-order grad through dropped intermediate `b`/`c` must still succeed via `y = tanh(c)`.
    let g1 = grad_ext(
        std::slice::from_ref(&loss),
        std::slice::from_ref(&x),
        None,
        true,
        true,
        false,
    )?[0]
        .clone()
        .expect("g1");
    let g2 = grad_ext(
        &[g1.sum_dims(&[], false)?],
        std::slice::from_ref(&x),
        None,
        true,
        false,
        false,
    )?[0]
        .clone()
        .expect("g2");

    let xs = [0.25f32, -0.5, 0.75, 1.0];
    let exp_g1: Vec<f32> = xs
        .iter()
        .map(|&v| {
            let t = (2.0 * v + 1.0).tanh();
            2.0 * (1.0 - t * t)
        })
        .collect();
    let exp_g2: Vec<f32> = xs
        .iter()
        .map(|&v| {
            let t = (2.0 * v + 1.0).tanh();
            -8.0 * t * (1.0 - t * t)
        })
        .collect();
    assert_close("edge_release.g1", &g1.to_f32_vec()?, &exp_g1, 1e-5);
    assert_close("edge_release.g2", &g2.to_f32_vec()?, &exp_g2, 1e-5);
    drop(g1);
    drop(g2);

    // Consuming backward must release tanh's SavedTensor storage immediately.
    loss.backward()?;
    assert!(
        weak_d.upgrade().is_none(),
        "backward(retain_graph=false) must release saved tanh output storage"
    );
    assert_close(
        "edge_release.leaf_grad",
        &x.grad().expect("leaf grad").to_f32_vec()?,
        &exp_g1,
        1e-5,
    );
    Ok(())
}

#[test]
fn conditional_binary_and_matmul_do_not_pin_unused_operand_storage() -> FireResult<()> {
    let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
    let scale = Tensor::from_f32(&[3.0], &[1], Device::Cpu)?;
    let denom = Tensor::from_f32(&[2.0], &[1], Device::Cpu)?;
    let w_frozen = Tensor::from_f32(&[1.0, 0.5, -0.5, 2.0], &[2, 2], Device::Cpu)?;

    let (loss, weak_m, weak_d, weak_mm) = {
        let m = x.mul(&scale)?;
        let weak_m = m.storage().downgrade();
        let d = m.div(&denom)?;
        let weak_d = d.storage().downgrade();
        let mm = d.matmul(&w_frozen)?;
        let weak_mm = mm.storage().downgrade();
        let c = Tensor::cat(&[&mm, &mm], 0)?;
        let loss = c.sum_dims(&[], false)?;
        (loss, weak_m, weak_d, weak_mm)
    };

    assert!(
        weak_m.upgrade().is_none(),
        "DivBackward must not save lhs when rhs does not require_grad"
    );
    assert!(
        weak_d.upgrade().is_none(),
        "MatmulBackward must not save lhs when rhs does not require_grad"
    );
    assert!(
        weak_mm.upgrade().is_none(),
        "CatBackward must not pin input storage"
    );

    loss.backward()?;
    // Each element of mm appears twice in cat, so d(loss)/d(mm) = 2,
    // d(loss)/d(d) = 2 * ones @ w_frozen^T = [3.0, 3.0; 3.0, 3.0],
    // d(loss)/d(x) = (3/2) * d(loss)/d(d) = [4.5, 4.5; 4.5, 4.5].
    assert_close(
        "cond_save.grad",
        &x.grad().expect("grad").to_f32_vec()?,
        &[4.5, 4.5, 4.5, 4.5],
        1e-5,
    );
    Ok(())
}
