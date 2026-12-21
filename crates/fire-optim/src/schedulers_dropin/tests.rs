use std::f64::consts::PI;

use fire_types::FireResult;

use super::*;
use crate::scheduler::{CosineAnnealingLR, LinearLR, StepLR};
use crate::schedulers_ext::ExponentialLR;

fn assert_near(label: &str, got: f64, expected: f64, tol: f64) {
    assert!(
        (got - expected).abs() <= tol,
        "{label}: got {got}, expected {expected} (diff={}, tol={tol})",
        (got - expected).abs()
    );
}

#[test]
fn constant_lr_pytorch_parity() -> FireResult<()> {
    let mut s = ConstantLR::new(0.1, 0.5, 3)?;
    assert_near("e0", s.get_last_lr(), 0.05, 1e-15);
    assert_near("e1", s.step(), 0.05, 1e-15);
    assert_near("e2", s.step(), 0.05, 1e-15);
    assert_near("e3", s.step(), 0.1, 1e-15);
    assert_near("e4", s.step(), 0.1, 1e-15);

    let sd = s.state_dict();
    let mut s2 = ConstantLR::with_defaults(0.2)?;
    s2.load_state_dict(&sd)?;
    assert_eq!(s2.last_epoch(), 4);
    assert_near("restored", s2.get_last_lr(), 0.1, 1e-15);
    Ok(())
}

#[test]
fn multiplicative_lr_pytorch_parity() -> FireResult<()> {
    let mut s = MultiplicativeLR::new(0.1, |epoch| if epoch % 2 == 1 { 0.5 } else { 0.8 })?;
    assert_near("e0", s.get_last_lr(), 0.1, 1e-15);
    assert_near("e1", s.step(), 0.05, 1e-15);
    assert_near("e2", s.step(), 0.04, 1e-15);
    assert_near("e3", s.step(), 0.02, 1e-15);
    assert_near("e4", s.step(), 0.016, 1e-15);
    Ok(())
}

#[test]
fn cosine_annealing_warm_restarts_integer_and_fractional_parity() -> FireResult<()> {
    let mut s = CosineAnnealingWarmRestarts::new(0.1, 2, 2, 0.01)?;
    assert_near("e0", s.get_last_lr(), 0.1, 1e-15);
    // e1: t_cur=1, t_i=2 -> cos(pi/2)=0 -> 0.055
    assert_near("e1", s.step(), 0.055, 1e-15);
    // e2: restart -> t_cur=0, t_i=4 -> 0.1
    assert_near("e2", s.step(), 0.1, 1e-15);
    assert_eq!(s.t_i(), 4);
    // e3: t_cur=1, t_i=4
    let expected_e3 = 0.01 + 0.5 * 0.09 * (1.0 + (PI * 1.0 / 4.0).cos());
    assert_near("e3", s.step(), expected_e3, 1e-15);
    // Fractional epoch 2.5 -> second cycle (t_i=4), t_cur=0.5
    let lr_frac = s.step_epoch(2.5)?;
    let expected_frac = 0.01 + 0.5 * 0.09 * (1.0 + (PI * 0.5 / 4.0).cos());
    assert_near("e2.5", lr_frac, expected_frac, 1e-15);
    assert_eq!(s.t_i(), 4);
    // Fractional restart at epoch 6.0 -> third cycle (t_i=8), t_cur=0.0
    assert_near("e6.0", s.step_epoch(6.0)?, 0.1, 1e-15);
    assert_eq!(s.t_i(), 8);
    Ok(())
}

#[test]
fn cyclic_lr_modes_pytorch_parity() -> FireResult<()> {
    // triangular: base=0.001, max=0.006, up=2, down=2
    let mut tri = CyclicLR::new(0.001, 0.006, 2, None, "triangular", 1.0)?;
    assert_near("tri0", tri.get_last_lr(), 0.001, 1e-15);
    assert_near("tri1", tri.step(), 0.0035, 1e-15);
    assert_near("tri2", tri.step(), 0.006, 1e-15);
    assert_near("tri3", tri.step(), 0.0035, 1e-15);
    assert_near("tri4", tri.step(), 0.001, 1e-15);
    assert_near("tri6", tri.lr_at(6), 0.006, 1e-15);

    // triangular2: cycle 2 peak halved -> 0.001 + 0.005 * 0.5 = 0.0035
    let tri2 = CyclicLR::new(0.001, 0.006, 2, Some(2), "triangular2", 1.0)?;
    assert_near("tri2 peak c1", tri2.lr_at(2), 0.006, 1e-15);
    assert_near("tri2 peak c2", tri2.lr_at(6), 0.0035, 1e-15);

    // exp_range: scaled by gamma^iter
    let expr = CyclicLR::new(0.001, 0.006, 2, Some(2), "exp_range", 0.9)?;
    assert_near(
        "exp_range iter 2",
        expr.lr_at(2),
        0.001 + 0.005 * 0.9_f64.powi(2),
        1e-15,
    );
    Ok(())
}

#[test]
fn chained_and_sequential_lr_pytorch_parity() -> FireResult<()> {
    // ChainedScheduler: ConstantLR(0.1, factor=0.5, total_iters=2) * ExponentialLR(0.1, gamma=0.9)
    let s1 = ConstantLR::new(0.1, 0.5, 2)?.into();
    let s2 = ExponentialLR::new(0.1, 0.9).into();
    let mut chain = ChainedScheduler::new(vec![s1, s2])?;
    assert_near("chain e0", chain.get_last_lr(), 0.05, 1e-15);
    assert_near("chain e1", chain.step(), 0.045, 1e-15);
    assert_near("chain e2", chain.step(), 0.081, 1e-15);
    assert_near("chain e3", chain.step(), 0.0729, 1e-15);

    // SequentialLR: LinearLR(0.1, 0.5 -> 1.0, 2) for [0, 2), then CosineAnnealingLR(0.1, 4, 0.0) for [2, ...)
    let warm = LinearLR::new(0.1, 0.5, 1.0, 2).into();
    let cos = CosineAnnealingLR::new(0.1, 4, 0.0).into();
    let mut seq = SequentialLR::new(vec![warm, cos], vec![2])?;
    assert_near("seq e0", seq.get_last_lr(), 0.05, 1e-15);
    assert_near("seq e1", seq.step(), 0.075, 1e-15);
    // Milestone 2: switches to CosineAnnealingLR at local epoch 0 -> 0.1
    assert_near("seq e2", seq.step(), 0.1, 1e-15);
    // Epoch 3 -> CosineAnnealingLR local epoch 1
    let c1 = 0.05 * (1.0 + (PI * 1.0 / 4.0).cos());
    assert_near("seq e3", seq.step(), c1, 1e-15);
    // Epoch 4 -> CosineAnnealingLR local epoch 2 -> 0.05
    assert_near("seq e4", seq.step(), 0.05, 1e-15);

    // Reject unsorted milestones
    assert!(SequentialLR::new(
        vec![
            StepLR::new(0.1, 2, 0.5).into(),
            StepLR::new(0.1, 2, 0.5).into(),
            StepLR::new(0.1, 2, 0.5).into(),
        ],
        vec![5, 5],
    )
    .is_err());
    Ok(())
}

#[test]
fn chained_scheduler_with_linear_lr_non_unit_factors_pytorch_parity() -> FireResult<()> {
    // PyTorch 2.14.1: LinearLR(base_lr=0.1, start_factor=0.2, end_factor=0.5, total_iters=5)
    let lin = LinearLR::new(0.1, 0.2, 0.5, 5);
    assert_near("LinearLR::base_lr", Scheduler::base_lr(&lin), 0.1, 1e-15);

    // CosineAnnealingLR with t_max=0 still reports exact base_lr (not eta_min).
    let cos0 = CosineAnnealingLR::new(0.1, 0, 0.01);
    assert_near(
        "CosineAnnealingLR(t_max=0)::base_lr",
        Scheduler::base_lr(&cos0),
        0.1,
        1e-15,
    );
    let step0 = StepLR::new(0.1, 2, 0.5);
    assert_near("StepLR::base_lr", Scheduler::base_lr(&step0), 0.1, 1e-15);

    // ChainedScheduler([LinearLR]) matches standalone LinearLR and reports base_lr = 0.1.
    let mut solo_chain = ChainedScheduler::new(vec![lin.into()])?;
    assert_near("solo_chain base_lr", solo_chain.base_lr(), 0.1, 1e-15);
    let expected_solo = [0.02, 0.026, 0.032, 0.038, 0.044, 0.05, 0.05, 0.05];
    assert_near("solo e0", solo_chain.get_last_lr(), expected_solo[0], 1e-15);
    for (idx, &exp_lr) in expected_solo.iter().enumerate().skip(1) {
        assert_near(&format!("solo e{idx}"), solo_chain.step(), exp_lr, 1e-15);
    }

    // ChainedScheduler([LinearLR, ExponentialLR]) and reversed order both match PyTorch 2.14.1.
    let expected_pair = [
        0.020000000000000004,
        0.023400000000000004,
        0.025920000000000006,
        0.027702000000000004,
        0.028868400000000006,
        0.029524500000000002,
        0.026572050000000003,
        0.023914845000000004,
    ];
    let mut chain_fwd = ChainedScheduler::new(vec![
        LinearLR::new(0.1, 0.2, 0.5, 5).into(),
        ExponentialLR::new(0.1, 0.9).into(),
    ])?;
    let mut chain_rev = ChainedScheduler::new(vec![
        ExponentialLR::new(0.1, 0.9).into(),
        LinearLR::new(0.1, 0.2, 0.5, 5).into(),
    ])?;
    assert_near("fwd base_lr", chain_fwd.base_lr(), 0.1, 1e-15);
    assert_near("rev base_lr", chain_rev.base_lr(), 0.1, 1e-15);
    assert_near("fwd e0", chain_fwd.get_last_lr(), expected_pair[0], 1e-15);
    assert_near("rev e0", chain_rev.get_last_lr(), expected_pair[0], 1e-15);
    for (idx, &exp_lr) in expected_pair.iter().enumerate().skip(1) {
        assert_near(&format!("fwd e{idx}"), chain_fwd.step(), exp_lr, 1e-15);
        assert_near(&format!("rev e{idx}"), chain_rev.step(), exp_lr, 1e-15);
    }
    Ok(())
}
