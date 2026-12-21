//! Wave 8 optimizer/scheduler, linear algebra, and compile/AOT handlers.

use fire_backend::{BinaryOp, ReduceOp};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder, IrPadMode};
use fire_optim::{
    clip_grad_value_, Adadelta, AdadeltaConfig, Adafactor, AdafactorConfig, Adagrad, AdagradConfig,
    Adam, AdamConfig, AnnealStrategy, AveragedModel, ExponentialLR, LambdaLR, LbfgsConfig,
    LineSearchFn, MultiStepLR, NAdam, NAdamConfig, OneCycleConfig, OneCycleLR, PlateauConfig,
    PlateauMode, PolynomialLR, RAdam, RAdamConfig, RMSprop, RMSpropConfig, ReduceLROnPlateau,
    LBFGS,
};
use fire_tensor::ops::linalg_full::{MatrixNormOrd, QrMode};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{
    canon_f32, canon_tensor, make_tensor, opt_bool, opt_f64, opt_isize, parse_signed_shape,
    req_field, req_str,
};
use super::{
    opt_str, opt_usize, parse_tensor_list, parse_usize_vec, require_grad, weighted_backward,
    weighted_or_scalar_backward,
};

fn req_f64(obj: &Value, key: &str) -> FireResult<f64> {
    req_field(obj, key)?
        .as_f64()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be a number")))
}

fn parse_f64_vec(val: &Value, key: &str) -> FireResult<Vec<f64>> {
    let arr = val
        .as_array()
        .ok_or_else(|| FireError::InvalidArgument(format!("Field '{key}' must be an array")))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.as_f64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Field '{key}' elements must be numbers"))
        })?;
        out.push(f);
    }
    Ok(out)
}

fn parse_betas(payload: &Value) -> FireResult<(f64, f64)> {
    match payload.get("betas") {
        None | Some(Value::Null) => Ok((0.9, 0.999)),
        Some(v) => {
            let arr = parse_f64_vec(v, "betas")?;
            if arr.len() != 2 {
                return Err(FireError::InvalidArgument(format!(
                    "Field 'betas' expected 2 floats, got {}",
                    arr.len()
                )));
            }
            Ok((arr[0], arr[1]))
        }
    }
}

fn diag_embed_last(v: &Tensor) -> FireResult<Tensor> {
    if v.rank() == 1 {
        return v.diag(0);
    }
    let k = v.dims()[v.rank() - 1];
    let idx = Tensor::arange_i64(0, k as i64, 1, DType::I32, v.device())?;
    let mask = idx.unsqueeze(1)?.eq_tensor(&idx.unsqueeze(0)?)?;
    let one = Tensor::ones(&[1, 1], v.dtype(), v.device())?;
    let zero = Tensor::zeros(&[1, 1], v.dtype(), v.device())?;
    let eye = Tensor::where_cond(&mask, &one, &zero)?;
    v.unsqueeze(-1)?.mul(&eye)
}

pub(super) fn eval_optim_sched_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "adam" | "rmsprop" | "adagrad" | "adadelta" | "nadam" | "radam" | "adafactor" => {
            let params: Vec<Tensor> = parse_tensor_list(payload, "params", device, false)?
                .into_iter()
                .map(|p| p.with_requires_grad(true))
                .collect();
            let grad_steps_val = req_field(payload, "grads_per_step")?
                .as_array()
                .ok_or_else(|| {
                    FireError::InvalidArgument("Field 'grads_per_step' must be an array".into())
                })?;
            let mut grad_steps: Vec<Vec<Tensor>> = Vec::with_capacity(grad_steps_val.len());
            for step_val in grad_steps_val {
                let arr = step_val.as_array().ok_or_else(|| {
                    FireError::InvalidArgument("grads_per_step entries must be arrays".into())
                })?;
                let mut row = Vec::with_capacity(arr.len());
                for gspec in arr {
                    row.push(make_tensor(gspec, device, false)?);
                }
                grad_steps.push(row);
            }

            let lr = opt_f64(payload, "lr", 1e-2)?;
            let eps = opt_f64(payload, "eps", 1e-8)?;
            let wd = opt_f64(payload, "weight_decay", 0.0)?;

            macro_rules! run_steps {
                ($opt:expr) => {
                    for step_grads in &grad_steps {
                        for (p, g) in params.iter().zip(step_grads.iter()) {
                            p.set_grad(Some(g.contiguous()?));
                        }
                        $opt.step()?;
                    }
                };
            }

            match fn_name {
                "adam" => {
                    let betas = parse_betas(payload)?;
                    let cfg = AdamConfig {
                        lr,
                        betas,
                        eps,
                        weight_decay: wd,
                        amsgrad: opt_bool(payload, "amsgrad", false)?,
                        maximize: false,
                    };
                    let mut opt = Adam::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "rmsprop" => {
                    let cfg = RMSpropConfig {
                        lr,
                        alpha: opt_f64(payload, "alpha", 0.99)?,
                        eps,
                        weight_decay: wd,
                        momentum: opt_f64(payload, "momentum", 0.0)?,
                        centered: opt_bool(payload, "centered", false)?,
                    };
                    let mut opt = RMSprop::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "adagrad" => {
                    let cfg = AdagradConfig {
                        lr,
                        lr_decay: opt_f64(payload, "lr_decay", 0.0)?,
                        weight_decay: wd,
                        initial_accumulator_value: opt_f64(
                            payload,
                            "initial_accumulator_value",
                            0.0,
                        )?,
                        eps,
                    };
                    let mut opt = Adagrad::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "adadelta" => {
                    let cfg = AdadeltaConfig {
                        lr,
                        rho: opt_f64(payload, "rho", 0.9)?,
                        eps,
                        weight_decay: wd,
                    };
                    let mut opt = Adadelta::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "nadam" => {
                    let betas = parse_betas(payload)?;
                    let cfg = NAdamConfig {
                        lr,
                        betas,
                        eps,
                        weight_decay: wd,
                        momentum_decay: opt_f64(payload, "momentum_decay", 0.004)?,
                        decoupled_weight_decay: opt_bool(payload, "decoupled_weight_decay", false)?,
                    };
                    let mut opt = NAdam::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "radam" => {
                    let betas = parse_betas(payload)?;
                    let cfg = RAdamConfig {
                        lr,
                        betas,
                        eps,
                        weight_decay: wd,
                        decoupled_weight_decay: opt_bool(payload, "decoupled_weight_decay", false)?,
                    };
                    let mut opt = RAdam::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                "adafactor" => {
                    let cfg = AdafactorConfig {
                        lr,
                        beta2_decay: opt_f64(payload, "beta2_decay", -0.8)?,
                        eps: (
                            opt_f64(payload, "eps1", 1e-30)?,
                            opt_f64(payload, "eps2", 1e-3)?,
                        ),
                        d: opt_f64(payload, "d", 1.0)?,
                        weight_decay: wd,
                    };
                    let mut opt = Adafactor::new(params.clone(), cfg)?;
                    run_steps!(opt);
                }
                _ => unreachable!(),
            }

            let mut out_params = Vec::with_capacity(params.len());
            for p in &params {
                out_params.push(canon_tensor(p)?);
            }
            Ok(json!({ "params": out_params }))
        }
        "lbfgs" => {
            let x = make_tensor(req_field(payload, "x0")?, device, false)?.with_requires_grad(true);
            let a_mat = make_tensor(req_field(payload, "a")?, device, false)?;
            let b_vec = make_tensor(req_field(payload, "b")?, device, false)?;
            let ls_fn = match payload.get("line_search_fn") {
                None | Some(Value::Null) => None,
                Some(v) => match v.as_str() {
                    Some("strong_wolfe") => Some(LineSearchFn::StrongWolfe),
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown LBFGS line_search_fn: {other:?}"
                        )))
                    }
                },
            };
            let cfg = LbfgsConfig {
                lr: opt_f64(payload, "lr", 1.0)?,
                max_iter: opt_usize(payload, "max_iter", 10)?,
                history_size: opt_usize(payload, "history_size", 10)?,
                line_search_fn: ls_fn,
                ..LbfgsConfig::default()
            };
            let mut opt = LBFGS::new(vec![x.clone()], cfg)?;
            let half = Tensor::full(&[], 0.5, device)?;
            let x_cl = x.clone();
            let a_cl = a_mat.clone();
            let b_cl = b_vec.clone();
            let half_cl = half.clone();
            let _ = opt.step(move || {
                x_cl.zero_grad();
                let ax = a_cl.matmul(&x_cl)?;
                let quad = x_cl.mul(&ax)?.sum_dims(&[], false)?.mul(&half_cl)?;
                let lin = b_cl.mul(&x_cl)?.sum_dims(&[], false)?;
                let loss = quad.sub(&lin)?;
                loss.backward()?;
                Ok(loss)
            })?;
            let final_loss = x
                .mul(&a_mat.matmul(&x)?)?
                .sum_dims(&[], false)?
                .mul(&half)?
                .sub(&b_vec.mul(&x)?.sum_dims(&[], false)?)?
                .item_f32()?;
            Ok(json!({
                "x": canon_tensor(&x)?,
                "loss": canon_f32(final_loss),
            }))
        }
        "ema" => {
            let steps = parse_tensor_list(payload, "param_steps", device, false)?;
            if steps.is_empty() {
                return Err(FireError::InvalidArgument(
                    "ema requires non-empty param_steps".into(),
                ));
            }
            let decay = opt_f64(payload, "decay", 0.9)?;
            let mut avg = AveragedModel::ema(&[steps[0].clone()], decay)?;
            for s in &steps {
                avg.update_parameters(std::slice::from_ref(s))?;
            }
            Ok(json!({ "averaged": canon_tensor(&avg.averaged_parameters()[0])? }))
        }
        "scheduler" => {
            let sched_name = req_str(payload, "sched")?;
            let base_lr = opt_f64(payload, "base_lr", 0.1)?;
            let steps = opt_usize(payload, "steps", 10)?;
            let mut lrs = Vec::with_capacity(steps);

            match sched_name {
                "onecycle" => {
                    let strategy = match opt_str(payload, "anneal_strategy", "cos")? {
                        "cos" => AnnealStrategy::Cos,
                        "linear" => AnnealStrategy::Linear,
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unknown anneal_strategy: {other}"
                            )))
                        }
                    };
                    let mut sch = OneCycleLR::new(OneCycleConfig {
                        max_lr: opt_f64(payload, "max_lr", 0.1)?,
                        total_steps: steps,
                        pct_start: opt_f64(payload, "pct_start", 0.3)?,
                        anneal_strategy: strategy,
                        div_factor: opt_f64(payload, "div_factor", 25.0)?,
                        final_div_factor: opt_f64(payload, "final_div_factor", 1e4)?,
                        three_phase: false,
                    })?;
                    for i in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        if i + 1 < steps {
                            let _ = sch.step();
                        }
                    }
                }
                "plateau" => {
                    let mode = match opt_str(payload, "mode", "min")? {
                        "min" => PlateauMode::Min,
                        "max" => PlateauMode::Max,
                        other => {
                            return Err(FireError::InvalidArgument(format!(
                                "Unknown plateau mode: {other}"
                            )))
                        }
                    };
                    let mut sch = ReduceLROnPlateau::new(
                        base_lr,
                        PlateauConfig {
                            mode,
                            factor: opt_f64(payload, "factor", 0.5)?,
                            patience: opt_usize(payload, "patience", 2)?,
                            threshold: opt_f64(payload, "threshold", 1e-4)?,
                            cooldown: opt_usize(payload, "cooldown", 0)?,
                            min_lr: opt_f64(payload, "min_lr", 0.0)?,
                            ..PlateauConfig::default()
                        },
                    )?;
                    let metrics = parse_f64_vec(req_field(payload, "metrics")?, "metrics")?;
                    for m in metrics {
                        let lr_now = sch.step(m);
                        lrs.push(canon_f32(lr_now as f32));
                    }
                }
                "exponential" => {
                    let mut sch = ExponentialLR::new(base_lr, opt_f64(payload, "gamma", 0.9)?);
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                "polynomial" => {
                    let mut sch = PolynomialLR::new(
                        base_lr,
                        opt_usize(payload, "total_iters", steps)?,
                        opt_f64(payload, "power", 1.0)?,
                    );
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                "multistep" => {
                    let milestones =
                        parse_usize_vec(req_field(payload, "milestones")?, "milestones")?;
                    let mut sch =
                        MultiStepLR::new(base_lr, milestones, opt_f64(payload, "gamma", 0.1)?);
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                "lambda" => {
                    let decay = opt_f64(payload, "decay", 0.95)?;
                    let mut sch = LambdaLR::new(base_lr, move |ep| decay.powi(ep as i32));
                    for _ in 0..steps {
                        lrs.push(canon_f32(sch.last_lr() as f32));
                        let _ = sch.step();
                    }
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown scheduler: {other}"
                    )))
                }
            }
            Ok(json!({ "lrs": lrs }))
        }
        "clip_grad_value" => {
            let cv = req_f64(payload, "clip_value")?;
            if cv < 0.0 {
                return Err(FireError::InvalidArgument("clip_value must be >= 0".into()));
            }
            let grad_specs = req_field(payload, "grads")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("Field 'grads' must be an array".into())
            })?;
            let mut params = Vec::with_capacity(grad_specs.len());
            for gspec in grad_specs {
                let g = make_tensor(gspec, device, false)?;
                let p = Tensor::zeros(g.dims(), g.dtype(), device)?.with_requires_grad(true);
                p.set_grad(Some(g));
                params.push(p);
            }
            clip_grad_value_(&params, cv)?;
            let mut out_grads = Vec::with_capacity(params.len());
            for p in &params {
                out_grads.push(require_grad(p, "grad")?);
            }
            Ok(json!({ "grads": out_grads }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_optim_sched_ops fn: {other}"
        ))),
    }
}

fn parse_matrix_norm_ord(val: Option<&Value>) -> FireResult<MatrixNormOrd> {
    match val {
        None | Some(Value::Null) => Ok(MatrixNormOrd::Fro),
        Some(v) => {
            if let Some(s) = v.as_str() {
                return match s {
                    "fro" => Ok(MatrixNormOrd::Fro),
                    "nuc" => Ok(MatrixNormOrd::Nuc),
                    "inf" => Ok(MatrixNormOrd::Inf),
                    "-inf" => Ok(MatrixNormOrd::NegInf),
                    other => Err(FireError::InvalidArgument(format!(
                        "Unknown matrix_norm ord: {other}"
                    ))),
                };
            }
            if let Some(n) = v.as_i64() {
                return match n {
                    1 => Ok(MatrixNormOrd::One),
                    -1 => Ok(MatrixNormOrd::NegOne),
                    2 => Ok(MatrixNormOrd::Two),
                    -2 => Ok(MatrixNormOrd::NegTwo),
                    other => Err(FireError::InvalidArgument(format!(
                        "Unsupported integer matrix_norm ord: {other}"
                    ))),
                };
            }
            Err(FireError::InvalidArgument(
                "matrix_norm ord must be string or integer".into(),
            ))
        }
    }
}

pub(super) fn eval_linalg_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;
    let backward = opt_bool(payload, "backward", true)?;

    let res: FireResult<Value> =
        match fn_name {
            "qr" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let mode_str = opt_str(payload, "mode", "reduced")?;
                let mode = match mode_str {
                    "reduced" => QrMode::Reduced,
                    "complete" => QrMode::Complete,
                    "r" => QrMode::R,
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown qr mode: {other}"
                        )))
                    }
                };
                let (q, r) = a.qr(mode)?;
                let mut out = Map::new();
                out.insert("q_shape".into(), json!(q.dims()));
                out.insert("r_shape".into(), json!(r.dims()));
                if mode == QrMode::R {
                    out.insert("r".into(), json!(canon_tensor(&r)?));
                } else {
                    let n = a.dims()[a.rank() - 1];
                    let recon = if mode == QrMode::Reduced {
                        q.matmul(&r)?
                    } else {
                        q.narrow(-1, 0, n)?.matmul(&r.narrow(-2, 0, n)?)?
                    };
                    let qtq = q.transpose(-2, -1)?.matmul(&q)?;
                    out.insert("recon".into(), json!(canon_tensor(&recon)?));
                    out.insert("qtq".into(), json!(canon_tensor(&qtq)?));
                    if backward && mode == QrMode::Reduced {
                        let r_cols = r.dims()[r.rank() - 1];
                        let w_vals: Vec<f32> = (1..=(r_cols * r_cols)).map(|v| v as f32).collect();
                        let w = Tensor::from_f32(&w_vals, &[r_cols, r_cols], device)?;
                        let rtr = r.transpose(-2, -1)?.matmul(&r)?;
                        let loss = rtr.mul(&w)?.sum_dims(&[], false)?;
                        loss.backward()?;
                        out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    }
                }
                Ok(Value::Object(out))
            })(),
            "svd" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let full_m = opt_bool(payload, "full_matrices", false)?;
                let (u, s, vh) = a.svd(full_m)?;
                let k = s.dims()[s.rank() - 1];
                let recon = u
                    .narrow(-1, 0, k)?
                    .matmul(&diag_embed_last(&s)?)?
                    .matmul(&vh.narrow(-2, 0, k)?)?;
                let utu = u.transpose(-2, -1)?.matmul(&u)?;
                let mut out = Map::new();
                out.insert("u_shape".into(), json!(u.dims()));
                out.insert("vh_shape".into(), json!(vh.dims()));
                out.insert("s".into(), json!(canon_tensor(&s)?));
                out.insert("recon".into(), json!(canon_tensor(&recon)?));
                out.insert("utu".into(), json!(canon_tensor(&utu)?));
                if backward {
                    weighted_backward(&s)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "svdvals" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let s = a.svdvals()?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(s.dims()));
                out.insert("values".into(), json!(canon_tensor(&s)?));
                if backward {
                    weighted_backward(&s)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "cholesky" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let upper = opt_bool(payload, "upper", false)?;
                let chol = a.cholesky(upper)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(chol.dims()));
                out.insert("values".into(), json!(canon_tensor(&chol)?));
                if backward {
                    weighted_backward(&chol)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "lu" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let (p, l_mat, u_mat) = a.lu()?;
                let recon = p.matmul(&l_mat)?.matmul(&u_mat)?;
                Ok(json!({
                    "p_shape": p.dims(),
                    "l_shape": l_mat.dims(),
                    "u_shape": u_mat.dims(),
                    "recon": canon_tensor(&recon)?,
                }))
            })(),
            "solve" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let sol = a.solve(&b)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(sol.dims()));
                out.insert("values".into(), json!(canon_tensor(&sol)?));
                if backward {
                    weighted_backward(&sol)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            "solve_triangular" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let upper = opt_bool(payload, "upper", false)?;
                let left = opt_bool(payload, "left", true)?;
                let unitri = opt_bool(payload, "unitriangular", false)?;
                let sol = a.solve_triangular(&b, upper, left, unitri)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(sol.dims()));
                out.insert("values".into(), json!(canon_tensor(&sol)?));
                if backward {
                    weighted_backward(&sol)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            "inv" | "pinv" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let res_t = if fn_name == "inv" {
                    a.inv()?
                } else {
                    let rcond = opt_f64(payload, "rcond", 1e-5)?;
                    a.pinv(Some(rcond), None, None)?
                };
                let mut out = Map::new();
                out.insert("shape".into(), json!(res_t.dims()));
                out.insert("values".into(), json!(canon_tensor(&res_t)?));
                if backward {
                    weighted_backward(&res_t)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "eigh" | "eigvalsh" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let uplo_s = opt_str(payload, "uplo", "L")?;
                let uplo = uplo_s
                    .chars()
                    .next()
                    .ok_or_else(|| FireError::InvalidArgument("Empty uplo".into()))?;
                let mut out = Map::new();
                let w = if fn_name == "eigh" {
                    let (w, v) = a.eigh(uplo)?;
                    let recon = v
                        .matmul(&diag_embed_last(&w)?)?
                        .matmul(&v.transpose(-2, -1)?)?;
                    let vtv = v.transpose(-2, -1)?.matmul(&v)?;
                    out.insert("eigenvalues".into(), json!(canon_tensor(&w)?));
                    out.insert("recon".into(), json!(canon_tensor(&recon)?));
                    out.insert("vtv".into(), json!(canon_tensor(&vtv)?));
                    w
                } else {
                    let w = a.eigvalsh(uplo)?;
                    out.insert("eigenvalues".into(), json!(canon_tensor(&w)?));
                    w
                };
                if backward {
                    weighted_backward(&w)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "det" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let d = a.det()?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(d.dims()));
                out.insert("values".into(), json!(canon_tensor(&d)?));
                if backward {
                    weighted_or_scalar_backward(&d)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "slogdet" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let (sign, lad) = a.slogdet()?;
                let mut out = Map::new();
                out.insert("sign".into(), json!(canon_tensor(&sign)?));
                out.insert("logabsdet".into(), json!(canon_tensor(&lad)?));
                if backward {
                    weighted_or_scalar_backward(&lad)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                }
                Ok(Value::Object(out))
            })(),
            "matrix_norm" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let ord = parse_matrix_norm_ord(payload.get("ord"))?;
                let keepdim = opt_bool(payload, "keepdim", false)?;
                let n = a.matrix_norm(ord, (-2, -1), keepdim)?;
                Ok(json!({
                    "shape": n.dims(),
                    "values": canon_tensor(&n)?,
                }))
            })(),
            "cond" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let ord = match payload.get("ord") {
                    None | Some(Value::Null) => None,
                    other => Some(parse_matrix_norm_ord(other)?),
                };
                let c = a.cond(ord)?;
                Ok(json!({
                    "shape": c.dims(),
                    "values": canon_tensor(&c)?,
                }))
            })(),
            "lstsq" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?;
                let b = make_tensor(req_field(payload, "b")?, device, false)?;
                let r = a.lstsq(&b, None)?;
                let rank_val =
                    r.rank.to_i64_vec()?.first().copied().ok_or_else(|| {
                        FireError::BackendError("lstsq returned empty rank".into())
                    })?;
                Ok(json!({
                    "solution_shape": r.solution.dims(),
                    "solution": canon_tensor(&r.solution)?,
                    "rank": rank_val,
                    "singular_values": canon_tensor(&r.singular_values)?,
                }))
            })(),
            "kron" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let k = a.kron(&b)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(k.dims()));
                out.insert("values".into(), json!(canon_tensor(&k)?));
                if backward {
                    weighted_backward(&k)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            "cross" => (|| {
                let a = make_tensor(req_field(payload, "a")?, device, false)?
                    .with_requires_grad(backward);
                let b = make_tensor(req_field(payload, "b")?, device, false)?
                    .with_requires_grad(backward);
                let dim = opt_isize(payload, "dim", -1)?;
                let c = a.cross(&b, dim)?;
                let mut out = Map::new();
                out.insert("shape".into(), json!(c.dims()));
                out.insert("values".into(), json!(canon_tensor(&c)?));
                if backward {
                    weighted_backward(&c)?;
                    out.insert("grad_a".into(), json!(require_grad(&a, "a")?));
                    out.insert("grad_b".into(), json!(require_grad(&b, "b")?));
                }
                Ok(Value::Object(out))
            })(),
            other => Err(FireError::InvalidArgument(format!(
                "Unknown med_linalg_ops fn: {other}"
            ))),
        };

    res.map_err(|e| match e {
        FireError::InvalidArgument(_) => e,
        other => FireError::InvalidArgument(other.to_string()),
    })
}

pub(super) fn eval_compile_aot_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = req_str(payload, "fn")?;

    match fn_name {
        "conv_bn_pool_train" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let cw = make_tensor(req_field(payload, "conv_w")?, device, false)?;
            let cb = make_tensor(req_field(payload, "conv_b")?, device, false)?;
            let bw = make_tensor(req_field(payload, "bn_w")?, device, false)?;
            let bb = make_tensor(req_field(payload, "bn_b")?, device, false)?;
            let bm = make_tensor(req_field(payload, "bn_mean")?, device, false)?;
            let bv = make_tensor(req_field(payload, "bn_var")?, device, false)?;
            let tgt = make_tensor(req_field(payload, "target")?, device, false)?;

            let mut gb = GraphBuilder::new();
            let vx = gb.input(x.shape().clone(), x.dtype());
            let vcw = gb.input(cw.shape().clone(), cw.dtype());
            let vcb = gb.input(cb.shape().clone(), cb.dtype());
            let vbw = gb.input(bw.shape().clone(), bw.dtype());
            let vbb = gb.input(bb.shape().clone(), bb.dtype());
            let vbm = gb.input(bm.shape().clone(), bm.dtype());
            let vbv = gb.input(bv.shape().clone(), bv.dtype());
            let vtgt = gb.input(tgt.shape().clone(), tgt.dtype());

            let h1 = gb.conv2d(vx, vcw, Some(vcb), [1, 1], [1, 1], [1, 1], 1)?;
            let h2 = gb.batch_norm2d(
                h1,
                Some(vbw),
                Some(vbb),
                Some(vbm),
                Some(vbv),
                false,
                0.1,
                1e-5,
            )?;
            let h3 = gb.leaky_relu(h2, 0.1)?;
            let h4 = gb.max_pool2d(h3, [2, 2], [2, 2], [0, 0])?;
            let h5 = gb.clamp(h4, Some(-2.0), Some(2.0))?;
            let vloss = gb.mse_loss(h5, vtgt)?;
            let ir = gb.finish(vloss)?;

            let compiled = compile_training_graph(ir, vec![0, 1, 2])?;
            let (loss, grads, _) = compiled.run_step(&[&x, &cw, &cb, &bw, &bb, &bm, &bv, &tgt])?;

            let gx = grads[0]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_x".into()))?;
            let gw = grads[1]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_w".into()))?;
            let gb_t = grads[2]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_b".into()))?;

            Ok(json!({
                "loss": canon_f32(loss.item_f32()?),
                "grad_x": canon_tensor(gx)?,
                "grad_w": canon_tensor(gw)?,
                "grad_b": canon_tensor(gb_t)?,
            }))
        }
        "where_gather_pad" => {
            let x = make_tensor(req_field(payload, "x")?, device, false)?;
            let other = make_tensor(req_field(payload, "other")?, device, false)?;
            let cond = make_tensor(req_field(payload, "cond")?, device, false)?;
            let indices = make_tensor(req_field(payload, "indices")?, device, true)?;
            let pad = parse_signed_shape(req_field(payload, "pad")?)?;

            // Forward compiled graph
            let mut gb_fwd = GraphBuilder::new();
            let vx = gb_fwd.input(x.shape().clone(), x.dtype());
            let vcond = gb_fwd.input(cond.shape().clone(), cond.dtype());
            let vother = gb_fwd.input(other.shape().clone(), other.dtype());
            let vidx = gb_fwd.input(indices.shape().clone(), indices.dtype());
            let vp = gb_fwd.pad(vx, pad.clone(), IrPadMode::Reflect, 0.0)?;
            let vw = gb_fwd.where_cond(vcond, vp, vother)?;
            let vg = gb_fwd.index_select(vw, 1, vidx)?;
            let vout = gb_fwd.softplus(vg, 1.0, 20.0)?;
            let fwd_ir = gb_fwd.finish(vout)?;

            let compiled_fwd = CompiledGraph::compile(fwd_ir, device)?;
            let out = compiled_fwd.run(&[&x, &cond, &other, &indices])?;

            // Joint AOT training graph with weighted scalar loss for grad_x
            let w_loss = Tensor::deterministic_sin(out.dims(), 77.0, 1.0, device)?;
            let mut gb_bwd = GraphBuilder::new();
            let bx = gb_bwd.input(x.shape().clone(), x.dtype());
            let bcond = gb_bwd.input(cond.shape().clone(), cond.dtype());
            let bother = gb_bwd.input(other.shape().clone(), other.dtype());
            let bidx = gb_bwd.input(indices.shape().clone(), indices.dtype());
            let bw_in = gb_bwd.input(w_loss.shape().clone(), w_loss.dtype());
            let bp = gb_bwd.pad(bx, pad, IrPadMode::Reflect, 0.0)?;
            let bw = gb_bwd.where_cond(bcond, bp, bother)?;
            let bg = gb_bwd.index_select(bw, 1, bidx)?;
            let bout = gb_bwd.softplus(bg, 1.0, 20.0)?;
            let bmul = gb_bwd.binary(BinaryOp::Mul, bout, bw_in)?;
            let bloss = gb_bwd.reduce(ReduceOp::Sum, bmul, vec![], false)?;
            let bwd_ir = gb_bwd.finish(bloss)?;

            let compiled_train = compile_training_graph(bwd_ir, vec![0])?;
            let (_, grads, _) = compiled_train.run_step(&[&x, &cond, &other, &indices, &w_loss])?;
            let gx = grads[0]
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing compiled grad_x".into()))?;

            Ok(json!({
                "shape": out.dims(),
                "values": canon_tensor(&out)?,
                "grad_x": canon_tensor(gx)?,
            }))
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unknown med_compile_aot_ops fn: {other}"
        ))),
    }
}
