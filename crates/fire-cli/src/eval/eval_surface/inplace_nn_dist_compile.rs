//! Wave 12 in-place, NN/autograd, distribution tails, and compile surface handlers.

use std::collections::BTreeMap;

use fire_backend::{BinaryOp, ReduceOp};
use fire_compile::{compile_training_graph, CompiledGraph, GraphBuilder, ValueId};
use fire_distributions::{
    AffineTransform, AnyTransform, CatTransform, ContinuousBernoulli, CorrCholeskyTransform,
    CumulativeDistributionTransform, Distribution, ExpTransform, FisherSnedecor, GeneralizedPareto,
    IndependentTransform, InverseGamma, Kumaraswamy, LKJCholesky, LogisticNormal,
    LowRankMultivariateNormal, OneHotCategoricalStraightThrough, SigmoidTransform,
    SoftmaxTransform, StackTransform, Transform,
};
use fire_func::{grad_and_value_with_graph, hessian_rev, jacrev, jvp, vjp, DualTensor};
use fire_nn::{
    fuse_conv_bn_weights, fuse_linear_bn_weights, parameters_to_vector, vector_to_parameters,
    LazyConvTranspose1d, LazyConvTranspose2d, LazyConvTranspose3d, LazyInstanceNorm1d,
    LazyInstanceNorm2d, LazyInstanceNorm3d,
};
use fire_tensor::autograd::grad_ext;
use fire_tensor::ops::spatial_ext::{conv3d, Conv3dParams};
use fire_tensor::{detect_anomaly, gradgradcheck, no_grad, GradgradcheckConfig, Tensor};
use fire_types::{DType, Device, FireError, FireResult};
use serde_json::{json, Map, Value};

use super::super::{opt_bool, opt_f64, opt_isize, req_field, req_isize, req_str};
use super::compile_graph::emit_compile_graph_body;
use super::{
    canon_f64, canon_float_vec, extract_f64_values, make_typed_tensor, opt_some_f64, opt_str,
    parse_float_item, parse_nonneg_shape, parse_nonneg_usize, req_f64, require_grad, scalar_f64,
    scalar_like_val, want_backward, weighted_backward, weighted_loss_weights,
};

pub(super) fn eval_surf_inplace_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let subop = opt_str(payload, "subop", "")?;

    match fn_name {
        "inplace_binary" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let y_raw = req_field(payload, "y")?;
            let alpha = opt_f64(payload, "alpha", 1.0)?;
            if y_raw.is_object() {
                let yt = make_typed_tensor(y_raw, device)?;
                match subop {
                    "add_" => {
                        x.add_(&yt, alpha)?;
                    }
                    "sub_" => {
                        x.sub_(&yt, alpha)?;
                    }
                    "mul_" => {
                        x.mul_(&yt)?;
                    }
                    "div_" => {
                        x.div_(&yt)?;
                    }
                    "pow_" => {
                        x.pow_(&yt)?;
                    }
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown inplace_binary subop '{other}'"
                        )));
                    }
                }
            } else {
                let y_s = parse_float_item(y_raw, "y")?;
                match subop {
                    "add_" => {
                        x.add_scalar_(y_s * alpha)?;
                    }
                    "sub_" => {
                        x.sub_scalar_(y_s * alpha)?;
                    }
                    "mul_" => {
                        x.mul_scalar_(y_s)?;
                    }
                    "div_" => {
                        x.div_scalar_(y_s)?;
                    }
                    "pow_" => {
                        x.pow_scalar_(y_s)?;
                    }
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unknown inplace_binary subop '{other}'"
                        )));
                    }
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_clamp" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            match subop {
                "clamp_" => {
                    let lo = opt_some_f64(payload, "min")?;
                    let hi = opt_some_f64(payload, "max")?;
                    x.clamp_(lo, hi)?;
                }
                "clamp_min_" => {
                    let lo = req_f64(payload, "min")?;
                    x.clamp_min_(lo)?;
                }
                "clamp_max_" => {
                    let hi = req_f64(payload, "max")?;
                    x.clamp_max_(hi)?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown inplace_clamp subop '{other}'"
                    )));
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_unary" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            match subop {
                "abs_" => {
                    x.abs_()?;
                }
                "neg_" => {
                    x.neg_()?;
                }
                "exp_" => {
                    x.exp_()?;
                }
                "log_" => {
                    x.log_()?;
                }
                "sqrt_" => {
                    x.sqrt_()?;
                }
                "rsqrt_" => {
                    x.rsqrt_()?;
                }
                "sin_" => {
                    x.sin_()?;
                }
                "cos_" => {
                    x.cos_()?;
                }
                "tanh_" => {
                    x.tanh_()?;
                }
                "sigmoid_" => {
                    x.sigmoid_()?;
                }
                "relu_" => {
                    x.relu_()?;
                }
                "silu_" => {
                    x.silu_()?;
                }
                "gelu_" => {
                    x.gelu_()?;
                }
                "floor_" => {
                    x.floor_()?;
                }
                "ceil_" => {
                    x.ceil_()?;
                }
                "round_" => {
                    x.round_()?;
                }
                "trunc_" => {
                    x.trunc_()?;
                }
                "reciprocal_" => {
                    x.reciprocal_()?;
                }
                "square_" => {
                    x.square_()?;
                }
                "erf_" => {
                    x.erf_()?;
                }
                "erfc_" => {
                    x.erfc_()?;
                }
                "expm1_" => {
                    x.expm1_()?;
                }
                "log1p_" => {
                    x.log1p_()?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown inplace_unary subop '{other}'"
                    )));
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_fused" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let t1 = make_typed_tensor(req_field(payload, "t1")?, device)?;
            let t2 = make_typed_tensor(req_field(payload, "t2")?, device)?;
            let val = opt_f64(payload, "value", 1.0)?;
            match subop {
                "addcmul_" => {
                    x.addcmul_(&t1, &t2, val)?;
                }
                "addcdiv_" => {
                    x.addcdiv_(&t1, &t2, val)?;
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown inplace_fused subop '{other}'"
                    )));
                }
            }
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "fill_diagonal_" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            if x.rank() < 2 {
                return Err(FireError::InvalidArgument(
                    "fill_diagonal_ requires tensor with ndim >= 2".into(),
                ));
            }
            let fill_val = req_f64(payload, "fill_value")?;
            let wrap = opt_bool(payload, "wrap", false)?;
            x.fill_diagonal_(fill_val, wrap)?;
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "index_put_" => {
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.clone_tensor()?;
            let idx_specs = req_field(payload, "indices")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("index_put_ requires non-empty indices list".into())
            })?;
            if idx_specs.is_empty() {
                return Err(FireError::InvalidArgument(
                    "index_put_ requires non-empty indices list".into(),
                ));
            }
            let mut idxs = Vec::with_capacity(idx_specs.len());
            for spec in idx_specs {
                idxs.push(make_typed_tensor(spec, device)?.to_dtype(DType::I64)?);
            }
            let vals = make_typed_tensor(req_field(payload, "values")?, device)?;
            let acc = opt_bool(payload, "accumulate", false)?;
            x.index_put_(&idxs, &vals, acc)?;
            Ok(json!({
                "shape": x.dims(),
                "values": canon_float_vec(&x)?,
            }))
        }

        "inplace_version_check" => {
            let mode = opt_str(payload, "mode", "")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let delta = opt_f64(payload, "delta", 1.0)?;
            match mode {
                "leaf_requires_grad" => {
                    let leaf = x.clone_tensor()?.with_requires_grad(true);
                    leaf.add_scalar_(delta)?;
                    Err(FireError::BackendError(
                        "Expected leaf in-place mutation to fail".into(),
                    ))
                }
                "non_leaf" => {
                    let base = x.clone_tensor()?.with_requires_grad(true);
                    let two = scalar_like_val(2.0, base.dtype(), base.device())?;
                    let y = base.mul(&two)?;
                    let v0 = y.storage_version();
                    y.add_scalar_(delta)?;
                    let v1 = y.storage_version();
                    Ok(json!({
                        "version_bumped": v1 > v0,
                        "delta_version": v1.saturating_sub(v0),
                        "shape": y.dims(),
                        "values": canon_float_vec(&y)?,
                    }))
                }
                "no_grad" => {
                    let t = x.clone_tensor()?.with_requires_grad(true);
                    let v0 = t.storage_version();
                    no_grad(|| t.add_scalar_(delta))?;
                    let v1 = t.storage_version();
                    Ok(json!({
                        "version_bumped": v1 > v0,
                        "delta_version": v1.saturating_sub(v0),
                        "shape": t.dims(),
                        "values": canon_float_vec(&t)?,
                    }))
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown inplace_version_check mode '{other}'"
                ))),
            }
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_inplace_ops fn '{other}'"
        ))),
    }
}

/// Applies evaluation-mode BatchNorm along axis 1 of `[N, C, ...]` matching `F.batch_norm(..., training=False)`.
fn eval_batch_norm_nd(
    y: &Tensor,
    bn_rm: &Tensor,
    bn_rv: &Tensor,
    bn_eps: f64,
    bn_w: Option<&Tensor>,
    bn_b: Option<&Tensor>,
) -> FireResult<Tensor> {
    let rank = y.rank();
    let c = y.dims()[1];
    let mut bcast_shape = vec![1usize; rank];
    bcast_shape[1] = c;

    let eps_t = scalar_like_val(bn_eps, y.dtype(), y.device())?;
    let inv_std = bn_rv.add(&eps_t)?.rsqrt()?;
    let rm_b = bn_rm.reshape(&bcast_shape)?;
    let inv_std_b = inv_std.reshape(&bcast_shape)?;

    let mut norm = y.sub(&rm_b)?.mul(&inv_std_b)?;
    if let Some(w) = bn_w {
        norm = norm.mul(&w.reshape(&bcast_shape)?)?;
    }
    if let Some(b) = bn_b {
        norm = norm.add(&b.reshape(&bcast_shape)?)?;
    }
    Ok(norm)
}

fn max_abs_diff(a: &Tensor, b: &Tensor) -> FireResult<f64> {
    let vals = extract_f64_values(&a.sub(b)?.abs()?)?;
    let mut m = 0.0f64;
    for v in vals {
        if v.is_nan() {
            return Ok(f64::NAN);
        }
        if v > m {
            m = v;
        }
    }
    Ok(m)
}

fn vec_poly_tensor(t: &Tensor) -> FireResult<Tensor> {
    let t0 = t.select(0, 0)?;
    let t1 = t.select(0, 1)?;
    let t2 = t.select(0, 2)?;
    let y0 = t0.mul(&t0)?.add(&t1.mul(&t2)?)?;
    let y1 = t1.sin()?.add(&t2.mul(&t2)?)?;
    let y2 = t0.mul(&t2)?.sub(&t1)?;
    Tensor::stack(&[&y0, &y1, &y2], 0)
}

fn vec_poly_dual(t: &DualTensor) -> FireResult<DualTensor> {
    let t0 = t.select(0, 0)?;
    let t1 = t.select(0, 1)?;
    let t2 = t.select(0, 2)?;
    let y0 = t0.mul(&t0)?.add(&t1.mul(&t2)?)?;
    let y1 = t1.sin()?.add(&t2.mul(&t2)?)?;
    let y2 = t0.mul(&t2)?.sub(&t1)?;
    DualTensor::stack(&[&y0, &y1, &y2], 0)
}

fn cubic_quad_tensor(t: &Tensor) -> FireResult<Tensor> {
    let Some(&n) = t.dims().first() else {
        return Err(FireError::InvalidArgument(
            "autograd_functional scalar test function requires ndim >= 1".into(),
        ));
    };
    let cube_sum = t.mul(t)?.mul(t)?.sum_dims(&[], false)?;
    if n < 2 {
        return Ok(cube_sum);
    }
    let left = t.narrow(0, 0, n - 1)?;
    let right = t.narrow(0, 1, n - 1)?;
    let half = scalar_like_val(0.5, t.dtype(), t.device())?;
    let pair_sum = left.mul(&right)?.sum_dims(&[], false)?.mul(&half)?;
    cube_sum.add(&pair_sum)
}

pub(super) fn eval_surf_nn_autograd_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let bwd = want_backward(payload)?;

    match fn_name {
        "params_vector_roundtrip" => {
            let arr = req_field(payload, "params")?.as_array().ok_or_else(|| {
                FireError::InvalidArgument("params_vector_roundtrip requires 'params' array".into())
            })?;
            let mut ps = Vec::with_capacity(arr.len());
            for spec in arr {
                ps.push(make_typed_tensor(spec, device)?);
            }
            let scale = opt_f64(payload, "scale", 1.0)?;
            let bias = opt_f64(payload, "bias", 0.0)?;
            let vec = parameters_to_vector(&ps)?;
            let sc = scalar_like_val(scale, vec.dtype(), vec.device())?;
            let bi = scalar_like_val(bias, vec.dtype(), vec.device())?;
            let vec_mod = vec.mul(&sc)?.add(&bi)?;
            let mut targets = Vec::with_capacity(ps.len());
            for p in &ps {
                targets.push(Tensor::zeros_like(p)?);
            }
            vector_to_parameters(&vec_mod, &targets)?;
            let mut reconstructed = Vec::with_capacity(targets.len());
            for t in &targets {
                reconstructed.push(json!({
                    "shape": t.dims(),
                    "values": canon_float_vec(t)?,
                }));
            }
            Ok(json!({
                "vector_shape": vec.dims(),
                "vector_values": canon_float_vec(&vec)?,
                "reconstructed": reconstructed,
            }))
        }

        "fuse_conv_bn" => {
            let conv_w = make_typed_tensor(req_field(payload, "conv_w")?, device)?;
            let conv_b = match payload.get("conv_b") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let bn_rm = make_typed_tensor(req_field(payload, "bn_rm")?, device)?;
            let bn_rv = make_typed_tensor(req_field(payload, "bn_rv")?, device)?;
            let bn_eps = opt_f64(payload, "bn_eps", 1e-5)?;
            let bn_w = match payload.get("bn_w") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let bn_b = match payload.get("bn_b") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            let stride = parse_nonneg_usize(opt_isize(payload, "stride", 1)?, "stride")?;
            let padding = parse_nonneg_usize(opt_isize(payload, "padding", 0)?, "padding")?;

            let rank = conv_w.rank();
            if !(3..=5).contains(&rank) {
                return Err(FireError::InvalidArgument(format!(
                    "fuse_conv_bn expects 3D/4D/5D conv_w, got {rank}D"
                )));
            }
            let c_out = conv_w.dims()[0];
            let c_in = conv_w.dims()[1];
            if bn_rm.dims() != [c_out]
                || bn_rv.dims() != [c_out]
                || bn_w.as_ref().is_some_and(|t| t.dims() != [c_out])
                || bn_b.as_ref().is_some_and(|t| t.dims() != [c_out])
                || conv_b.as_ref().is_some_and(|t| t.dims() != [c_out])
                || x.rank() != rank
                || x.dims()[1] != c_in
            {
                return Err(FireError::ShapeMismatch(
                    "fuse_conv_bn channel or rank mismatch".into(),
                ));
            }

            let (fused_w, fused_b) = fuse_conv_bn_weights(
                &conv_w,
                conv_b.as_ref(),
                &bn_rm,
                &bn_rv,
                bn_eps,
                bn_w.as_ref(),
                bn_b.as_ref(),
                false,
            )?;

            let apply_conv = |w: &Tensor, b: Option<&Tensor>| -> FireResult<Tensor> {
                match rank {
                    3 => x.conv1d(w, b, stride, padding, 1, 1),
                    4 => x.conv2d(w, b, [stride, stride], [padding, padding], [1, 1], 1),
                    _ => conv3d(
                        &x,
                        w,
                        b,
                        Conv3dParams {
                            stride: [stride; 3],
                            padding: [padding; 3],
                            dilation: [1; 3],
                            groups: 1,
                        },
                    ),
                }
            };

            let out_fused = apply_conv(&fused_w, Some(&fused_b))?;
            let conv_raw = apply_conv(&conv_w, conv_b.as_ref())?;
            let out_seq = eval_batch_norm_nd(
                &conv_raw,
                &bn_rm,
                &bn_rv,
                bn_eps,
                bn_w.as_ref(),
                bn_b.as_ref(),
            )?;
            let max_diff = max_abs_diff(&out_fused, &out_seq)?;

            Ok(json!({
                "fused_w_shape": fused_w.dims(),
                "fused_w_values": canon_float_vec(&fused_w)?,
                "fused_b_values": canon_float_vec(&fused_b)?,
                "out_shape": out_fused.dims(),
                "out_values": canon_float_vec(&out_fused)?,
                "seq_match": max_diff < 1e-4,
            }))
        }

        "fuse_linear_bn" => {
            let lin_w = make_typed_tensor(req_field(payload, "lin_w")?, device)?;
            let lin_b = match payload.get("lin_b") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let bn_rm = make_typed_tensor(req_field(payload, "bn_rm")?, device)?;
            let bn_rv = make_typed_tensor(req_field(payload, "bn_rv")?, device)?;
            let bn_eps = opt_f64(payload, "bn_eps", 1e-5)?;
            let bn_w = make_typed_tensor(req_field(payload, "bn_w")?, device)?;
            let bn_b = make_typed_tensor(req_field(payload, "bn_b")?, device)?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;

            if lin_w.rank() != 2
                || x.rank() != 2
                || x.dims()[1] != lin_w.dims()[1]
                || bn_rm.dims() != [lin_w.dims()[0]]
            {
                return Err(FireError::ShapeMismatch(
                    "fuse_linear_bn shape mismatch".into(),
                ));
            }
            let (fused_w, fused_b) = fuse_linear_bn_weights(
                &lin_w,
                lin_b.as_ref(),
                &bn_rm,
                &bn_rv,
                bn_eps,
                Some(&bn_w),
                Some(&bn_b),
            )?;
            let out_fused = x.matmul(&fused_w.t()?)?.add(&fused_b)?;
            let mut lin_raw = x.matmul(&lin_w.t()?)?;
            if let Some(ref lb) = lin_b {
                lin_raw = lin_raw.add(lb)?;
            }
            let out_seq =
                eval_batch_norm_nd(&lin_raw, &bn_rm, &bn_rv, bn_eps, Some(&bn_w), Some(&bn_b))?;
            let max_diff = max_abs_diff(&out_fused, &out_seq)?;

            Ok(json!({
                "fused_w_shape": fused_w.dims(),
                "fused_w_values": canon_float_vec(&fused_w)?,
                "fused_b_values": canon_float_vec(&fused_b)?,
                "out_shape": out_fused.dims(),
                "out_values": canon_float_vec(&out_fused)?,
                "seq_match": max_diff < 1e-4,
            }))
        }

        "lazy_conv_transpose" => {
            let dims = req_isize(payload, "dims")?;
            if !matches!(dims, 1..=3) {
                return Err(FireError::InvalidArgument(
                    "lazy_conv_transpose dims must be 1, 2, or 3".into(),
                ));
            }
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let w = make_typed_tensor(req_field(payload, "weight")?, device)?;
            let b = match payload.get("bias") {
                Some(v) if !v.is_null() => Some(make_typed_tensor(v, device)?),
                _ => None,
            };
            let stride = parse_nonneg_usize(opt_isize(payload, "stride", 1)?, "stride")?;
            let padding = parse_nonneg_usize(opt_isize(payload, "padding", 0)?, "padding")?;
            let out_pad =
                parse_nonneg_usize(opt_isize(payload, "output_padding", 0)?, "output_padding")?;
            let expected_w_rank = (dims as usize) + 2;
            if w.rank() != expected_w_rank {
                return Err(FireError::ShapeMismatch(format!(
                    "lazy_conv_transpose weight expected {expected_w_rank}D, got {:?}",
                    w.dims()
                )));
            }
            let out_channels = w.dims()[1];
            let has_bias = b.is_some();
            let mut state = BTreeMap::new();
            state.insert("weight".to_string(), w.clone());
            if let Some(ref bt) = b {
                state.insert("bias".to_string(), bt.clone());
            }

            let (mat_in_ch, w_shape, out) = match dims {
                1 => {
                    let mut m = LazyConvTranspose1d::new(
                        out_channels,
                        w.dims()[2],
                        stride,
                        padding,
                        out_pad,
                        1,
                        has_bias,
                        1,
                        0,
                        device,
                    )?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let in_c = m.in_channels().ok_or_else(|| {
                        FireError::BackendError("LazyConvTranspose1d did not materialize".into())
                    })?;
                    let ws = m
                        .state_dict()
                        .get("weight")
                        .map(|t| t.dims().to_vec())
                        .ok_or_else(|| {
                            FireError::BackendError("LazyConvTranspose1d missing weight".into())
                        })?;
                    (in_c, ws, out)
                }
                2 => {
                    let mut m = LazyConvTranspose2d::new(
                        out_channels,
                        [w.dims()[2], w.dims()[3]],
                        [stride, stride],
                        [padding, padding],
                        [out_pad, out_pad],
                        1,
                        has_bias,
                        [1, 1],
                        0,
                        device,
                    )?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let in_c = m.in_channels().ok_or_else(|| {
                        FireError::BackendError("LazyConvTranspose2d did not materialize".into())
                    })?;
                    let ws = m
                        .state_dict()
                        .get("weight")
                        .map(|t| t.dims().to_vec())
                        .ok_or_else(|| {
                            FireError::BackendError("LazyConvTranspose2d missing weight".into())
                        })?;
                    (in_c, ws, out)
                }
                _ => {
                    let mut m = LazyConvTranspose3d::new(
                        out_channels,
                        [w.dims()[2], w.dims()[3], w.dims()[4]],
                        [stride; 3],
                        [padding; 3],
                        [out_pad; 3],
                        1,
                        has_bias,
                        [1; 3],
                        0,
                        device,
                    )?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let in_c = m.in_channels().ok_or_else(|| {
                        FireError::BackendError("LazyConvTranspose3d did not materialize".into())
                    })?;
                    let ws = m
                        .state_dict()
                        .get("weight")
                        .map(|t| t.dims().to_vec())
                        .ok_or_else(|| {
                            FireError::BackendError("LazyConvTranspose3d missing weight".into())
                        })?;
                    (in_c, ws, out)
                }
            };

            let mut obj = Map::new();
            obj.insert("materialized_in_channels".into(), json!(mat_in_ch));
            obj.insert("weight_shape".into(), json!(w_shape));
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "lazy_instance_norm" => {
            let dims = req_isize(payload, "dims")?;
            if !matches!(dims, 1..=3) {
                return Err(FireError::InvalidArgument(
                    "lazy_instance_norm dims must be 1, 2, or 3".into(),
                ));
            }
            let x = make_typed_tensor(req_field(payload, "x")?, device)?.with_requires_grad(bwd);
            let w = make_typed_tensor(req_field(payload, "weight")?, device)?;
            let b = make_typed_tensor(req_field(payload, "bias")?, device)?;
            let eps = opt_f64(payload, "eps", 1e-5)?;
            let mut state = BTreeMap::new();
            state.insert("weight".to_string(), w);
            state.insert("bias".to_string(), b);

            let (mat_nf, out) = match dims {
                1 => {
                    let mut m = LazyInstanceNorm1d::new(eps as f32, 0.1, true, false, device)?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let nf = m.num_features().ok_or_else(|| {
                        FireError::BackendError("LazyInstanceNorm1d did not materialize".into())
                    })?;
                    (nf, out)
                }
                2 => {
                    let mut m = LazyInstanceNorm2d::new(eps as f32, 0.1, true, false, device)?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let nf = m.num_features().ok_or_else(|| {
                        FireError::BackendError("LazyInstanceNorm2d did not materialize".into())
                    })?;
                    (nf, out)
                }
                _ => {
                    let mut m = LazyInstanceNorm3d::new(eps, 0.1, true, false, device)?;
                    no_grad(|| m.forward(&x.detach()))?;
                    m.load_state_dict(&state, true)?;
                    let out = m.forward(&x)?;
                    let nf = m.num_features().ok_or_else(|| {
                        FireError::BackendError("LazyInstanceNorm3d did not materialize".into())
                    })?;
                    (nf, out)
                }
            };

            let mut obj = Map::new();
            obj.insert("materialized_num_features".into(), json!(mat_nf));
            obj.insert("shape".into(), json!(out.dims()));
            obj.insert("values".into(), json!(canon_float_vec(&out)?));
            if bwd {
                weighted_backward(&out)?;
                obj.insert("grad_x".into(), json!(require_grad(&x, "x")?));
            }
            Ok(Value::Object(obj))
        }

        "gradgradcheck_case" => {
            let target = req_str(payload, "target")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?
                .to_dtype(DType::F64)?
                .with_requires_grad(true);
            let val = opt_f64(payload, "value", 1.5)?;
            let inputs: Vec<Tensor> = match target {
                "asinh" | "logsumexp" | "sin_sq" => vec![x],
                "addcmul" => {
                    let t1 = make_typed_tensor(req_field(payload, "t1")?, device)?
                        .to_dtype(DType::F64)?
                        .with_requires_grad(true);
                    let t2 = make_typed_tensor(req_field(payload, "t2")?, device)?
                        .to_dtype(DType::F64)?
                        .with_requires_grad(true);
                    vec![x, t1, t2]
                }
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown gradgradcheck target '{other}'"
                    )));
                }
            };

            let eval_target = |ins: &[Tensor]| -> FireResult<Tensor> {
                match target {
                    "asinh" => ins[0].asinh(),
                    "logsumexp" => ins[0].logsumexp(&[-1], false),
                    "addcmul" => ins[0].addcmul(&ins[1], &ins[2], val),
                    "sin_sq" => ins[0].mul(&ins[0])?.sin(),
                    other => Err(FireError::InvalidArgument(format!(
                        "Unknown gradgradcheck target '{other}'"
                    ))),
                }
            };

            let cfg = GradgradcheckConfig {
                eps: 1e-6,
                atol: 1e-4,
                rtol: 1e-3,
            };
            let passed =
                gradgradcheck(|ins| Ok(vec![eval_target(ins)?]), &inputs, None, cfg).is_ok();

            let y = eval_target(&inputs)?;
            let y_sum = y.sum_dims(&[], false)?;
            let g1_raw = grad_ext(&[y_sum], &inputs, None, true, true, false)?;
            let mut g1_list = Vec::with_capacity(inputs.len());
            for (i, g_opt) in g1_raw.into_iter().enumerate() {
                let g = g_opt.ok_or_else(|| {
                    FireError::BackendError(format!("Missing first-order gradient for input {i}"))
                })?;
                g1_list.push(g);
            }

            let mut g2_loss: Option<Tensor> = None;
            for g in &g1_list {
                if g.requires_grad() {
                    let term = g.mul(g)?.sum_dims(&[], false)?;
                    g2_loss = match g2_loss {
                        Some(acc) => Some(acc.add(&term)?),
                        None => Some(term),
                    };
                }
            }
            let g2_list: Vec<Tensor> = match g2_loss {
                Some(loss) => {
                    let raw = grad_ext(&[loss], &inputs, None, false, false, true)?;
                    let mut out_g2 = Vec::with_capacity(inputs.len());
                    for (inp, g_opt) in inputs.iter().zip(raw) {
                        match g_opt {
                            Some(g) => out_g2.push(g),
                            None => out_g2.push(Tensor::zeros_like(inp)?),
                        }
                    }
                    out_g2
                }
                None => {
                    let mut out_g2 = Vec::with_capacity(inputs.len());
                    for inp in &inputs {
                        out_g2.push(Tensor::zeros_like(inp)?);
                    }
                    out_g2
                }
            };

            let mut first_grad = Vec::with_capacity(g1_list.len());
            for g in &g1_list {
                first_grad.push(canon_float_vec(g)?);
            }
            let mut second_grad = Vec::with_capacity(g2_list.len());
            for g in &g2_list {
                second_grad.push(canon_float_vec(g)?);
            }
            Ok(json!({
                "target": target,
                "passed": passed,
                "first_grad": first_grad,
                "second_grad": second_grad,
            }))
        }

        "autograd_functional" => {
            let subop = req_str(payload, "subop")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            match subop {
                "vjp" => {
                    let v = make_typed_tensor(req_field(payload, "v")?, device)?;
                    let (out, vjp_fn) =
                        vjp(|args| vec_poly_tensor(&args[0]), std::slice::from_ref(&x))?;
                    let deriv =
                        vjp_fn.apply(&v)?.into_iter().next().ok_or_else(|| {
                            FireError::BackendError("Missing VJP derivative".into())
                        })?;
                    Ok(json!({
                        "out_shape": out.dims(),
                        "out_values": canon_float_vec(&out)?,
                        "deriv_shape": deriv.dims(),
                        "deriv_values": canon_float_vec(&deriv)?,
                    }))
                }
                "jvp" => {
                    let v = make_typed_tensor(req_field(payload, "v")?, device)?;
                    let (out, deriv) = jvp(
                        |args| vec_poly_dual(&args[0]),
                        std::slice::from_ref(&x),
                        std::slice::from_ref(&v),
                    )?;
                    Ok(json!({
                        "out_shape": out.dims(),
                        "out_values": canon_float_vec(&out)?,
                        "deriv_shape": deriv.dims(),
                        "deriv_values": canon_float_vec(&deriv)?,
                    }))
                }
                "jacobian" => {
                    let jac = jacrev(
                        |args| vec_poly_tensor(&args[0]),
                        0,
                        std::slice::from_ref(&x),
                    )?;
                    Ok(json!({
                        "shape": jac.dims(),
                        "values": canon_float_vec(&jac)?,
                    }))
                }
                "hessian" => {
                    let hess = hessian_rev(
                        |args| cubic_quad_tensor(&args[0]),
                        0,
                        std::slice::from_ref(&x),
                    )?;
                    Ok(json!({
                        "shape": hess.dims(),
                        "values": canon_float_vec(&hess)?,
                    }))
                }
                "vhp" | "hvp" => {
                    let v = make_typed_tensor(req_field(payload, "v")?, device)?;
                    let x_leaf = x.detach().with_requires_grad_checked(true)?;
                    let (g1_vec, out) = grad_and_value_with_graph(
                        |args| cubic_quad_tensor(&args[0]),
                        &[0],
                        std::slice::from_ref(&x_leaf),
                        true,
                    )?;
                    let g1 = g1_vec.into_iter().next().ok_or_else(|| {
                        FireError::BackendError("Missing 1st-order gradient in vhp/hvp".into())
                    })?;
                    let deriv = if g1.requires_grad() {
                        let raw = grad_ext(
                            std::slice::from_ref(&g1),
                            std::slice::from_ref(&x_leaf),
                            Some(std::slice::from_ref(&v)),
                            false,
                            false,
                            true,
                        )?;
                        match raw.into_iter().next().flatten() {
                            Some(d) => d,
                            None => Tensor::zeros_like(&x_leaf)?,
                        }
                    } else {
                        Tensor::zeros_like(&x_leaf)?
                    };
                    let out_val = canon_f64(scalar_f64(&out)?)?;
                    Ok(json!({
                        "out_value": out_val,
                        "deriv_shape": deriv.dims(),
                        "deriv_values": canon_float_vec(&deriv)?,
                    }))
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown autograd_functional subop '{other}'"
                ))),
            }
        }

        "detect_anomaly_check" => {
            let trigger_nan = opt_bool(payload, "trigger_nan", true)?;
            let run_res = detect_anomaly(true, || -> FireResult<()> {
                if trigger_nan {
                    let x = Tensor::from_f32(&[0.0, 1.0], &[2], device)?.with_requires_grad(true);
                    x.div(&x)?.sum_dims(&[], false)?.backward()
                } else {
                    let x = Tensor::from_f32(&[1.0, 2.0], &[2], device)?.with_requires_grad(true);
                    x.mul(&x)?.sum_dims(&[], false)?.backward()
                }
            });
            Ok(json!({
                "trigger_nan": trigger_nan,
                "detected": run_res.is_err(),
            }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_nn_autograd_ops fn '{other}'"
        ))),
    }
}

fn eval_transform_impl(tr: &dyn Transform, x: &Tensor) -> FireResult<Value> {
    let y = tr.call(x)?;
    let x_rec = tr.inv(&y)?;
    let (ladj_shape, ladj_vals) = match tr.log_abs_det_jacobian(x, &y) {
        Ok(ladj) => (json!(ladj.dims()), json!(canon_float_vec(&ladj)?)),
        Err(_) => (Value::Null, Value::Null),
    };
    Ok(json!({
        "y_shape": y.dims(),
        "y_values": canon_float_vec(&y)?,
        "x_rec_shape": x_rec.dims(),
        "x_rec_values": canon_float_vec(&x_rec)?,
        "ladj_shape": ladj_shape,
        "ladj_values": ladj_vals,
    }))
}

fn opt_dist_stat(res: FireResult<Tensor>) -> FireResult<Value> {
    let Ok(t) = res else {
        return Ok(Value::Null);
    };
    let vals = extract_f64_values(&t)?;
    if !vals.iter().all(|v| v.is_finite()) {
        return Ok(Value::Null);
    }
    let mut rounded = Vec::with_capacity(vals.len());
    for v in vals {
        rounded.push(canon_f64(v)?);
    }
    Ok(json!({
        "shape": t.dims(),
        "values": rounded,
    }))
}

fn eval_dist_impl(dist: &dyn Distribution, val: &Tensor) -> FireResult<Value> {
    let lp = dist.log_prob(val)?;
    Ok(json!({
        "log_prob": {
            "shape": lp.dims(),
            "values": canon_float_vec(&lp)?,
        },
        "mean": opt_dist_stat(dist.mean())?,
        "variance": opt_dist_stat(dist.variance())?,
        "entropy": opt_dist_stat(dist.entropy())?,
    }))
}

pub(super) fn eval_surf_dist_tails_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;

    match fn_name {
        "transform_eval" => {
            let kind = req_str(payload, "kind")?;
            let x = make_typed_tensor(req_field(payload, "x")?, device)?;
            match kind {
                "softmax" => {
                    let tr = SoftmaxTransform::new();
                    eval_transform_impl(&tr, &x)
                }
                "corr_cholesky" => {
                    let tr = CorrCholeskyTransform::new();
                    eval_transform_impl(&tr, &x)
                }
                "cat" => {
                    let lengths: Vec<usize> = match payload.get("lengths") {
                        Some(v) if !v.is_null() => parse_nonneg_shape(v)?,
                        _ => vec![2, 2],
                    };
                    let loc = scalar_like_val(1.0, x.dtype(), x.device())?;
                    let scale = scalar_like_val(2.0, x.dtype(), x.device())?;
                    let aff = AffineTransform::new(loc, scale, 0)?;
                    let tr = CatTransform::<AnyTransform>::new(
                        vec![ExpTransform::new().into(), aff.into()],
                        -1,
                        lengths,
                    )?;
                    eval_transform_impl(&tr, &x)
                }
                "stack" => {
                    let tr = StackTransform::<AnyTransform>::new(
                        vec![ExpTransform::new().into(), SigmoidTransform::new().into()],
                        -1,
                    )?;
                    eval_transform_impl(&tr, &x)
                }
                "cdf_normal" => {
                    let loc =
                        scalar_like_val(opt_f64(payload, "loc", 0.0)?, x.dtype(), x.device())?;
                    let scale =
                        scalar_like_val(opt_f64(payload, "scale", 1.0)?, x.dtype(), x.device())?;
                    let tr = CumulativeDistributionTransform::from_normal(loc, scale)?;
                    eval_transform_impl(&tr, &x)
                }
                "independent" => {
                    let reint = parse_nonneg_usize(
                        opt_isize(payload, "reinterpreted_batch_ndims", 1)?,
                        "reinterpreted_batch_ndims",
                    )?;
                    let tr = IndependentTransform::new(ExpTransform::new(), reint);
                    eval_transform_impl(&tr, &x)
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown transform kind '{other}'"
                ))),
            }
        }

        "dist_eval" => {
            let kind = req_str(payload, "kind")?;
            let val = make_typed_tensor(req_field(payload, "value")?, device)?;
            match kind {
                "low_rank_mvn" => {
                    let dist = LowRankMultivariateNormal::new(
                        make_typed_tensor(req_field(payload, "loc")?, device)?,
                        make_typed_tensor(req_field(payload, "cov_factor")?, device)?,
                        make_typed_tensor(req_field(payload, "cov_diag")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "lkj_cholesky" => {
                    let dim = parse_nonneg_usize(req_isize(payload, "dim")?, "dim")?;
                    let conc_raw = req_field(payload, "concentration")?;
                    let conc = if conc_raw.is_object() {
                        make_typed_tensor(conc_raw, device)?
                    } else {
                        let c_val = parse_float_item(conc_raw, "concentration")?;
                        scalar_like_val(c_val, val.dtype(), val.device())?
                    };
                    let dist = LKJCholesky::new(dim, conc)?;
                    eval_dist_impl(&dist, &val)
                }
                "logistic_normal" => {
                    let dist = LogisticNormal::new(
                        make_typed_tensor(req_field(payload, "loc")?, device)?,
                        make_typed_tensor(req_field(payload, "scale")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "kumaraswamy" => {
                    let dist = Kumaraswamy::new(
                        make_typed_tensor(req_field(payload, "concentration1")?, device)?,
                        make_typed_tensor(req_field(payload, "concentration0")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "inverse_gamma" => {
                    let dist = InverseGamma::new(
                        make_typed_tensor(req_field(payload, "concentration")?, device)?,
                        make_typed_tensor(req_field(payload, "rate")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "fisher_snedecor" => {
                    let dist = FisherSnedecor::new(
                        make_typed_tensor(req_field(payload, "df1")?, device)?,
                        make_typed_tensor(req_field(payload, "df2")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "generalized_pareto" => {
                    let dist = GeneralizedPareto::new(
                        make_typed_tensor(req_field(payload, "loc")?, device)?,
                        make_typed_tensor(req_field(payload, "scale")?, device)?,
                        make_typed_tensor(req_field(payload, "concentration")?, device)?,
                    )?;
                    eval_dist_impl(&dist, &val)
                }
                "continuous_bernoulli" => {
                    let dist = ContinuousBernoulli::from_probs(make_typed_tensor(
                        req_field(payload, "probs")?,
                        device,
                    )?)?;
                    eval_dist_impl(&dist, &val)
                }
                "one_hot_cat_st" => {
                    let dist = OneHotCategoricalStraightThrough::from_probs(make_typed_tensor(
                        req_field(payload, "probs")?,
                        device,
                    )?)?;
                    eval_dist_impl(&dist, &val)
                }
                other => Err(FireError::InvalidArgument(format!(
                    "Unknown distribution kind '{other}'"
                ))),
            }
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_dist_tails_ops fn '{other}'"
        ))),
    }
}

pub(super) fn eval_surf_compile_ops(payload: &Value, device: Device) -> FireResult<Value> {
    let fn_name = opt_str(payload, "fn", "")?;
    let graph = opt_str(payload, "graph", "")?;
    let raw_inputs = payload
        .get("inputs")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            FireError::InvalidArgument("surf_compile_ops requires non-empty 'inputs' list".into())
        })?;
    if raw_inputs.is_empty() {
        return Err(FireError::InvalidArgument(
            "surf_compile_ops requires non-empty 'inputs' list".into(),
        ));
    }
    let default_params = Value::Object(Map::new());
    let params = match payload.get("params") {
        Some(v) if !v.is_null() => v,
        _ => &default_params,
    };

    let mut inputs = Vec::with_capacity(raw_inputs.len());
    for spec in raw_inputs {
        inputs.push(make_typed_tensor(spec, device)?);
    }
    let input_refs: Vec<&Tensor> = inputs.iter().collect();

    match fn_name {
        "compile_forward" => {
            let mut gb = GraphBuilder::new();
            let input_ids: Vec<ValueId> = inputs
                .iter()
                .map(|t| gb.input(t.shape().clone(), t.dtype()))
                .collect();
            let out_id = emit_compile_graph_body(&mut gb, graph, &inputs, &input_ids, params)?;
            let ir = gb.finish(out_id)?;
            let compiled = CompiledGraph::compile(ir, device)?;
            let out = compiled.run(&input_refs)?;
            Ok(json!({
                "shape": out.dims(),
                "values": canon_float_vec(&out)?,
            }))
        }

        "compile_aot_backward" => {
            // 1. Run compiled forward graph to obtain exact output shape and values.
            let mut fwd_gb = GraphBuilder::new();
            let fwd_input_ids: Vec<ValueId> = inputs
                .iter()
                .map(|t| fwd_gb.input(t.shape().clone(), t.dtype()))
                .collect();
            let fwd_out_id =
                emit_compile_graph_body(&mut fwd_gb, graph, &inputs, &fwd_input_ids, params)?;
            let fwd_ir = fwd_gb.finish(fwd_out_id)?;
            let compiled_fwd = CompiledGraph::compile(fwd_ir, device)?;
            let out = compiled_fwd.run(&input_refs)?;

            // 2. Build joint scalar-loss graph matching `_weighted_loss(out)` and execute real
            //    `compile_training_graph` AOT backward for all positional user inputs.
            let mut bwd_gb = GraphBuilder::new();
            let bwd_input_ids: Vec<ValueId> = inputs
                .iter()
                .map(|t| bwd_gb.input(t.shape().clone(), t.dtype()))
                .collect();
            let out_id =
                emit_compile_graph_body(&mut bwd_gb, graph, &inputs, &bwd_input_ids, params)?;

            let mut train_inputs = inputs.clone();
            let loss_id = if out.rank() == 0 {
                out_id
            } else {
                let w = weighted_loss_weights(&out)?;
                let w_id = bwd_gb.input(w.shape().clone(), w.dtype());
                train_inputs.push(w);
                let prod_id = bwd_gb.binary(BinaryOp::Mul, out_id, w_id)?;
                bwd_gb.reduce(ReduceOp::Sum, prod_id, Vec::new(), false)?
            };
            let loss_ir = bwd_gb.finish(loss_id)?;
            let grad_indices: Vec<usize> = (0..inputs.len()).collect();
            let trained = compile_training_graph(loss_ir, grad_indices)?;
            let train_refs: Vec<&Tensor> = train_inputs.iter().collect();
            let (loss_t, grads_opt, _report) = trained.run_step(&train_refs)?;

            let mut grads = Vec::with_capacity(inputs.len());
            for (idx, g_opt) in grads_opt.into_iter().take(inputs.len()).enumerate() {
                let g = g_opt.ok_or_else(|| {
                    FireError::BackendError(format!(
                        "compile_aot_backward missing gradient for input {idx}"
                    ))
                })?;
                grads.push(canon_float_vec(&g)?);
            }
            let loss_val = canon_f64(scalar_f64(&loss_t)?)?;
            Ok(json!({
                "loss": loss_val,
                "out_shape": out.dims(),
                "out_values": canon_float_vec(&out)?,
                "grads": grads,
            }))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_compile_ops fn '{other}'"
        ))),
    }
}
