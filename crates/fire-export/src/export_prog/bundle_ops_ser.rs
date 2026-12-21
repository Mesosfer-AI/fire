use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_compile::{IrOp, IrPadMode};
use fire_types::{FireError, FireResult};
use serde_json::{Map, Value};

fn f32_to_json(val: f32) -> FireResult<Value> {
    if !val.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "Cannot serialize non-finite f32 value {val} in program.json"
        )));
    }
    Ok(Value::from(f64::from(val)))
}

fn f64_to_json(val: f64) -> FireResult<Value> {
    if !val.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "Cannot serialize non-finite f64 value {val} in program.json"
        )));
    }
    Ok(Value::from(val))
}

fn f64_ext_to_json(val: f64) -> Value {
    if val.is_finite() {
        Value::from(val)
    } else if val.is_infinite() {
        if val.is_sign_positive() {
            Value::String("inf".to_string())
        } else {
            Value::String("-inf".to_string())
        }
    } else {
        Value::String("nan".to_string())
    }
}

fn opt_usize_to_json(v: Option<usize>) -> Value {
    match v {
        Some(id) => Value::from(id as u64),
        None => Value::Null,
    }
}

fn opt_i64_to_json(v: Option<i64>) -> Value {
    match v {
        Some(id) => Value::from(id),
        None => Value::Null,
    }
}

fn usize_pair_to_json(pair: [usize; 2]) -> Value {
    Value::Array(vec![
        Value::from(pair[0] as u64),
        Value::from(pair[1] as u64),
    ])
}

fn usize_triple_to_json(triple: [usize; 3]) -> Value {
    Value::Array(vec![
        Value::from(triple[0] as u64),
        Value::from(triple[1] as u64),
        Value::from(triple[2] as u64),
    ])
}

fn usize_vec_to_json(vals: &[usize]) -> Value {
    Value::Array(vals.iter().map(|&v| Value::from(v as u64)).collect())
}

fn isize_vec_to_json(vals: &[isize]) -> Value {
    Value::Array(vals.iter().map(|&v| Value::from(v as i64)).collect())
}

fn pad_mode_to_str(mode: IrPadMode) -> &'static str {
    match mode {
        IrPadMode::Constant => "Constant",
        IrPadMode::Reflect => "Reflect",
        IrPadMode::Replicate => "Replicate",
        IrPadMode::Circular => "Circular",
    }
}

pub(super) fn serialize_ir_op(op: &IrOp) -> FireResult<Value> {
    let mut obj = Map::new();
    match op {
        IrOp::Input(slot) => {
            obj.insert("kind".to_string(), Value::String("Input".to_string()));
            obj.insert("slot".to_string(), Value::from(*slot as u64));
        }
        IrOp::Unary { op, x } => {
            obj.insert("kind".to_string(), Value::String("Unary".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(unary_op_to_str(*op).to_string()),
            );
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Binary { op, a, b } => {
            obj.insert("kind".to_string(), Value::String("Binary".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(binary_op_to_str(*op).to_string()),
            );
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
        }
        IrOp::FusedChain { steps, inputs } => {
            obj.insert("kind".to_string(), Value::String("FusedChain".to_string()));
            let mut steps_json = Vec::with_capacity(steps.len());
            for step in steps {
                steps_json.push(serialize_fused_step(*step)?);
            }
            obj.insert("steps".to_string(), Value::Array(steps_json));
            obj.insert(
                "inputs".to_string(),
                Value::Array(inputs.iter().map(|&id| Value::from(id as u64)).collect()),
            );
        }
        IrOp::Matmul { a, b } => {
            obj.insert("kind".to_string(), Value::String("Matmul".to_string()));
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
        }
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            bias,
            activation,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("MatmulEpilogue".to_string()),
            );
            obj.insert("lhs".to_string(), Value::from(*lhs as u64));
            obj.insert("rhs".to_string(), Value::from(*rhs as u64));
            obj.insert(
                "bias".to_string(),
                match bias {
                    Some(id) => Value::from(*id as u64),
                    None => Value::Null,
                },
            );
            obj.insert(
                "activation".to_string(),
                match activation {
                    Some(act) => Value::String(unary_op_to_str(*act).to_string()),
                    None => Value::Null,
                },
            );
        }
        IrOp::RmsNorm { x, weight, eps } => {
            obj.insert("kind".to_string(), Value::String("RmsNorm".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::LayerNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            obj.insert("kind".to_string(), Value::String("LayerNorm".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), Value::from(*bias as u64));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::Softmax { x, dim } => {
            obj.insert("kind".to_string(), Value::String("Softmax".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("dim".to_string(), Value::from(*dim as i64));
        }
        IrOp::Reshape {
            input,
            target_shape,
        } => {
            obj.insert("kind".to_string(), Value::String("Reshape".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "target_shape".to_string(),
                Value::Array(
                    target_shape
                        .iter()
                        .map(|&d| Value::from(d as i64))
                        .collect(),
                ),
            );
        }
        IrOp::Transpose { input, dim0, dim1 } => {
            obj.insert("kind".to_string(), Value::String("Transpose".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim0".to_string(), Value::from(*dim0 as i64));
            obj.insert("dim1".to_string(), Value::from(*dim1 as i64));
        }
        IrOp::Reduce {
            op,
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("Reduce".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(reduce_op_to_str(*op).to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "dims".to_string(),
                Value::Array(dims.iter().map(|&d| Value::from(d as i64)).collect()),
            );
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Embedding { weight, indices } => {
            obj.insert("kind".to_string(), Value::String("Embedding".to_string()));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("indices".to_string(), Value::from(*indices as u64));
        }
        IrOp::Sdpa {
            q,
            k,
            v,
            is_causal,
            enable_gqa,
        } => {
            obj.insert("kind".to_string(), Value::String("Sdpa".to_string()));
            obj.insert("q".to_string(), Value::from(*q as u64));
            obj.insert("k".to_string(), Value::from(*k as u64));
            obj.insert("v".to_string(), Value::from(*v as u64));
            obj.insert("is_causal".to_string(), Value::Bool(*is_causal));
            obj.insert("enable_gqa".to_string(), Value::Bool(*enable_gqa));
        }
        IrOp::CrossEntropy { logits, targets } => {
            obj.insert(
                "kind".to_string(),
                Value::String("CrossEntropy".to_string()),
            );
            obj.insert("logits".to_string(), Value::from(*logits as u64));
            obj.insert("targets".to_string(), Value::from(*targets as u64));
        }
        IrOp::Conv1d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        } => {
            obj.insert("kind".to_string(), Value::String("Conv1d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), Value::from(*stride as u64));
            obj.insert("padding".to_string(), Value::from(*padding as u64));
            obj.insert("dilation".to_string(), Value::from(*dilation as u64));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::Conv2d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        } => {
            obj.insert("kind".to_string(), Value::String("Conv2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
            obj.insert("dilation".to_string(), usize_pair_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::MaxPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            obj.insert("kind".to_string(), Value::String("MaxPool2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("kernel_size".to_string(), usize_pair_to_json(*kernel_size));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
        }
        IrOp::AvgPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            obj.insert("kind".to_string(), Value::String("AvgPool2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("kernel_size".to_string(), usize_pair_to_json(*kernel_size));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
        }
        IrOp::AdaptiveAvgPool2d { input, output_size } => {
            obj.insert(
                "kind".to_string(),
                Value::String("AdaptiveAvgPool2d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("output_size".to_string(), usize_pair_to_json(*output_size));
        }
        IrOp::BatchNorm2d {
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training,
            momentum,
            eps,
        } => {
            obj.insert("kind".to_string(), Value::String("BatchNorm2d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), opt_usize_to_json(*weight));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("running_mean".to_string(), opt_usize_to_json(*running_mean));
            obj.insert("running_var".to_string(), opt_usize_to_json(*running_var));
            obj.insert("training".to_string(), Value::Bool(*training));
            obj.insert("momentum".to_string(), f32_to_json(*momentum)?);
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::GroupNorm {
            input,
            weight,
            bias,
            num_groups,
            eps,
        } => {
            obj.insert("kind".to_string(), Value::String("GroupNorm".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), opt_usize_to_json(*weight));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("num_groups".to_string(), Value::from(*num_groups as u64));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::Pad {
            input,
            pad,
            mode,
            value,
        } => {
            obj.insert("kind".to_string(), Value::String("Pad".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "pad".to_string(),
                Value::Array(pad.iter().map(|&p| Value::from(p as i64)).collect()),
            );
            obj.insert(
                "mode".to_string(),
                Value::String(pad_mode_to_str(*mode).to_string()),
            );
            obj.insert("value".to_string(), f64_to_json(*value)?);
        }
        IrOp::Clamp { input, min, max } => {
            obj.insert("kind".to_string(), Value::String("Clamp".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert(
                "min".to_string(),
                match min {
                    Some(v) => f64_to_json(*v)?,
                    None => Value::Null,
                },
            );
            obj.insert(
                "max".to_string(),
                match max {
                    Some(v) => f64_to_json(*v)?,
                    None => Value::Null,
                },
            );
        }
        IrOp::Where { condition, x, y } => {
            obj.insert("kind".to_string(), Value::String("Where".to_string()));
            obj.insert("condition".to_string(), Value::from(*condition as u64));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("y".to_string(), Value::from(*y as u64));
        }
        IrOp::Gather { input, dim, index } => {
            obj.insert("kind".to_string(), Value::String("Gather".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as i64));
            obj.insert("index".to_string(), Value::from(*index as u64));
        }
        IrOp::IndexSelect { input, dim, index } => {
            obj.insert("kind".to_string(), Value::String("IndexSelect".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as i64));
            obj.insert("index".to_string(), Value::from(*index as u64));
        }
        IrOp::LeakyRelu { x, negative_slope } => {
            obj.insert("kind".to_string(), Value::String("LeakyRelu".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("negative_slope".to_string(), f64_to_json(*negative_slope)?);
        }
        IrOp::Elu { x, alpha } => {
            obj.insert("kind".to_string(), Value::String("Elu".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("alpha".to_string(), f64_to_json(*alpha)?);
        }
        IrOp::Selu { x } => {
            obj.insert("kind".to_string(), Value::String("Selu".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Mish { x } => {
            obj.insert("kind".to_string(), Value::String("Mish".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Hardswish { x } => {
            obj.insert("kind".to_string(), Value::String("Hardswish".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Hardsigmoid { x } => {
            obj.insert("kind".to_string(), Value::String("Hardsigmoid".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
        }
        IrOp::Softplus { x, beta, threshold } => {
            obj.insert("kind".to_string(), Value::String("Softplus".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("beta".to_string(), f64_to_json(*beta)?);
            obj.insert("threshold".to_string(), f64_to_json(*threshold)?);
        }
        IrOp::MseLoss { input, target } => {
            obj.insert("kind".to_string(), Value::String("MseLoss".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("target".to_string(), Value::from(*target as u64));
        }
        IrOp::BceWithLogitsLoss { input, target } => {
            obj.insert(
                "kind".to_string(),
                Value::String("BceWithLogitsLoss".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("target".to_string(), Value::from(*target as u64));
        }
        IrOp::KlDivLoss {
            input,
            target,
            batchmean,
            log_target,
        } => {
            obj.insert("kind".to_string(), Value::String("KlDivLoss".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("target".to_string(), Value::from(*target as u64));
            obj.insert("batchmean".to_string(), Value::Bool(*batchmean));
            obj.insert("log_target".to_string(), Value::Bool(*log_target));
        }
        IrOp::Permute { input, dims } => {
            obj.insert("kind".to_string(), Value::String("Permute".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
        }
        IrOp::Slice {
            input,
            dim,
            start,
            end,
            step,
        } => {
            obj.insert("kind".to_string(), Value::String("Slice".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("start".to_string(), Value::from(*start as u64));
            obj.insert("end".to_string(), Value::from(*end as u64));
            obj.insert("step".to_string(), Value::from(*step as u64));
        }
        IrOp::Select { input, dim, index } => {
            obj.insert("kind".to_string(), Value::String("Select".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("index".to_string(), Value::from(*index as u64));
        }
        IrOp::Unsqueeze { input, dim } => {
            obj.insert("kind".to_string(), Value::String("Unsqueeze".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Squeeze { input, dim } => {
            obj.insert("kind".to_string(), Value::String("Squeeze".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), opt_usize_to_json(*dim));
        }
        IrOp::Cat { inputs, dim } => {
            obj.insert("kind".to_string(), Value::String("Cat".to_string()));
            obj.insert("inputs".to_string(), usize_vec_to_json(inputs));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Stack { inputs, dim } => {
            obj.insert("kind".to_string(), Value::String("Stack".to_string()));
            obj.insert("inputs".to_string(), usize_vec_to_json(inputs));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::LogSoftmax { input, dim } => {
            obj.insert("kind".to_string(), Value::String("LogSoftmax".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::LogSumExp {
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("LogSumExp".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Amax {
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("Amax".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Amin {
            input,
            dims,
            keepdim,
        } => {
            obj.insert("kind".to_string(), Value::String("Amin".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
            obj.insert("keepdim".to_string(), Value::Bool(*keepdim));
        }
        IrOp::Conv3d {
            input,
            weight,
            bias,
            stride,
            padding,
            dilation,
            groups,
        } => {
            obj.insert("kind".to_string(), Value::String("Conv3d".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_triple_to_json(*stride));
            obj.insert("padding".to_string(), usize_triple_to_json(*padding));
            obj.insert("dilation".to_string(), usize_triple_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::Interpolate {
            input,
            out_h,
            out_w,
            mode,
            align_corners,
        } => {
            obj.insert("kind".to_string(), Value::String("Interpolate".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("out_h".to_string(), Value::from(*out_h as u64));
            obj.insert("out_w".to_string(), Value::from(*out_w as u64));
            obj.insert("mode".to_string(), Value::from(u64::from(*mode)));
            obj.insert("align_corners".to_string(), Value::Bool(*align_corners));
        }
        IrOp::GridSample {
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
        } => {
            obj.insert("kind".to_string(), Value::String("GridSample".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("grid".to_string(), Value::from(*grid as u64));
            obj.insert("mode".to_string(), Value::from(u64::from(*mode)));
            obj.insert(
                "padding_mode".to_string(),
                Value::from(u64::from(*padding_mode)),
            );
            obj.insert("align_corners".to_string(), Value::Bool(*align_corners));
        }
        IrOp::Addcmul {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            obj.insert("kind".to_string(), Value::String("Addcmul".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("tensor1".to_string(), Value::from(*tensor1 as u64));
            obj.insert("tensor2".to_string(), Value::from(*tensor2 as u64));
            obj.insert("value".to_string(), f64_to_json(*value)?);
        }
        IrOp::GroupedMm { a, b, offs, bias } => {
            obj.insert("kind".to_string(), Value::String("GroupedMm".to_string()));
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
            obj.insert("offs".to_string(), opt_usize_to_json(*offs));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
        }
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            offs,
            bias,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ScaledGroupedMm".to_string()),
            );
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
            obj.insert("scale_a".to_string(), Value::from(*scale_a as u64));
            obj.insert("scale_b".to_string(), Value::from(*scale_b as u64));
            obj.insert("offs".to_string(), opt_usize_to_json(*offs));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
        }
        IrOp::RoPE { x, cos, sin } => {
            obj.insert("kind".to_string(), Value::String("RoPE".to_string()));
            obj.insert("x".to_string(), Value::from(*x as u64));
            obj.insert("cos".to_string(), Value::from(*cos as u64));
            obj.insert("sin".to_string(), Value::from(*sin as u64));
        }
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            targets,
            ignore_index,
            label_smoothing,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("LinearCrossEntropy".to_string()),
            );
            obj.insert("hidden".to_string(), Value::from(*hidden as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("targets".to_string(), Value::from(*targets as u64));
            obj.insert("ignore_index".to_string(), opt_i64_to_json(*ignore_index));
            obj.insert(
                "label_smoothing".to_string(),
                f64_to_json(*label_smoothing)?,
            );
        }
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            param,
            window,
            enable_gqa,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("FlexAttention".to_string()),
            );
            obj.insert("q".to_string(), Value::from(*q as u64));
            obj.insert("k".to_string(), Value::from(*k as u64));
            obj.insert("v".to_string(), Value::from(*v as u64));
            obj.insert(
                "score_mod_code".to_string(),
                Value::from(u64::from(*score_mod_code)),
            );
            obj.insert("param".to_string(), f64_ext_to_json(*param));
            obj.insert("window".to_string(), Value::from(*window as u64));
            obj.insert("enable_gqa".to_string(), Value::Bool(*enable_gqa));
        }
        IrOp::ConvTranspose1d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ConvTranspose1d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), Value::from(*stride as u64));
            obj.insert("padding".to_string(), Value::from(*padding as u64));
            obj.insert(
                "output_padding".to_string(),
                Value::from(*output_padding as u64),
            );
            obj.insert("dilation".to_string(), Value::from(*dilation as u64));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::ConvTranspose2d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ConvTranspose2d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_pair_to_json(*stride));
            obj.insert("padding".to_string(), usize_pair_to_json(*padding));
            obj.insert(
                "output_padding".to_string(),
                usize_pair_to_json(*output_padding),
            );
            obj.insert("dilation".to_string(), usize_pair_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::ConvTranspose3d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("ConvTranspose3d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), Value::from(*weight as u64));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("stride".to_string(), usize_triple_to_json(*stride));
            obj.insert("padding".to_string(), usize_triple_to_json(*padding));
            obj.insert(
                "output_padding".to_string(),
                usize_triple_to_json(*output_padding),
            );
            obj.insert("dilation".to_string(), usize_triple_to_json(*dilation));
            obj.insert("groups".to_string(), Value::from(*groups as u64));
        }
        IrOp::InstanceNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("InstanceNorm".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("weight".to_string(), opt_usize_to_json(*weight));
            obj.insert("bias".to_string(), opt_usize_to_json(*bias));
            obj.insert("eps".to_string(), f32_to_json(*eps)?);
        }
        IrOp::AdaptiveMaxPool2d { input, output_size } => {
            obj.insert(
                "kind".to_string(),
                Value::String("AdaptiveMaxPool2d".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("output_size".to_string(), usize_pair_to_json(*output_size));
        }
        IrOp::AffineGrid {
            theta,
            size,
            align_corners,
        } => {
            obj.insert("kind".to_string(), Value::String("AffineGrid".to_string()));
            obj.insert("theta".to_string(), Value::from(*theta as u64));
            obj.insert("size".to_string(), usize_vec_to_json(size));
            obj.insert("align_corners".to_string(), Value::Bool(*align_corners));
        }
        IrOp::Cdist { x1, x2, p } => {
            obj.insert("kind".to_string(), Value::String("Cdist".to_string()));
            obj.insert("x1".to_string(), Value::from(*x1 as u64));
            obj.insert("x2".to_string(), Value::from(*x2 as u64));
            obj.insert("p".to_string(), f64_ext_to_json(*p));
        }
        IrOp::Kron { a, b } => {
            obj.insert("kind".to_string(), Value::String("Kron".to_string()));
            obj.insert("a".to_string(), Value::from(*a as u64));
            obj.insert("b".to_string(), Value::from(*b as u64));
        }
        IrOp::Unfold {
            input,
            dim,
            size,
            step,
        } => {
            obj.insert("kind".to_string(), Value::String("Unfold".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("size".to_string(), Value::from(*size as u64));
            obj.insert("step".to_string(), Value::from(*step as u64));
        }
        IrOp::Cumsum { input, dim } => {
            obj.insert("kind".to_string(), Value::String("Cumsum".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Topk {
            input,
            k,
            dim,
            largest,
        } => {
            obj.insert("kind".to_string(), Value::String("Topk".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("k".to_string(), Value::from(*k as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("largest".to_string(), Value::Bool(*largest));
        }
        IrOp::ScatterAdd {
            input,
            dim,
            index,
            src,
        } => {
            obj.insert("kind".to_string(), Value::String("ScatterAdd".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
            obj.insert("index".to_string(), Value::from(*index as u64));
            obj.insert("src".to_string(), Value::from(*src as u64));
        }
        IrOp::Triu { input, diagonal } => {
            obj.insert("kind".to_string(), Value::String("Triu".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("diagonal".to_string(), Value::from(*diagonal as i64));
        }
        IrOp::Tril { input, diagonal } => {
            obj.insert("kind".to_string(), Value::String("Tril".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("diagonal".to_string(), Value::from(*diagonal as i64));
        }
        IrOp::MaskedFill { input, mask, value } => {
            obj.insert("kind".to_string(), Value::String("MaskedFill".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("mask".to_string(), Value::from(*mask as u64));
            obj.insert("value".to_string(), f64_ext_to_json(*value));
        }
        IrOp::Roll {
            input,
            shifts,
            dims,
        } => {
            obj.insert("kind".to_string(), Value::String("Roll".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("shifts".to_string(), isize_vec_to_json(shifts));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
        }
        IrOp::Flip { input, dims } => {
            obj.insert("kind".to_string(), Value::String("Flip".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("dims".to_string(), usize_vec_to_json(dims));
        }
        IrOp::RepeatInterleave {
            input,
            repeats,
            dim,
        } => {
            obj.insert(
                "kind".to_string(),
                Value::String("RepeatInterleave".to_string()),
            );
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("repeats".to_string(), Value::from(*repeats as u64));
            obj.insert("dim".to_string(), Value::from(*dim as u64));
        }
        IrOp::Addcdiv {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            obj.insert("kind".to_string(), Value::String("Addcdiv".to_string()));
            obj.insert("input".to_string(), Value::from(*input as u64));
            obj.insert("tensor1".to_string(), Value::from(*tensor1 as u64));
            obj.insert("tensor2".to_string(), Value::from(*tensor2 as u64));
            obj.insert("value".to_string(), f64_to_json(*value)?);
        }
    }
    Ok(Value::Object(obj))
}

fn serialize_fused_step(step: FusedStep) -> FireResult<Value> {
    let mut obj = Map::new();
    match step {
        FusedStep::LoadInput(idx) => {
            obj.insert("kind".to_string(), Value::String("LoadInput".to_string()));
            obj.insert("index".to_string(), Value::from(idx as u64));
        }
        FusedStep::AddConst(c) => {
            obj.insert("kind".to_string(), Value::String("AddConst".to_string()));
            obj.insert("value".to_string(), f32_to_json(c)?);
        }
        FusedStep::MulConst(c) => {
            obj.insert("kind".to_string(), Value::String("MulConst".to_string()));
            obj.insert("value".to_string(), f32_to_json(c)?);
        }
        FusedStep::Unary(uop) => {
            obj.insert("kind".to_string(), Value::String("Unary".to_string()));
            obj.insert(
                "op".to_string(),
                Value::String(unary_op_to_str(uop).to_string()),
            );
        }
        FusedStep::BinaryWithInput(bop, idx) => {
            obj.insert(
                "kind".to_string(),
                Value::String("BinaryWithInput".to_string()),
            );
            obj.insert(
                "op".to_string(),
                Value::String(binary_op_to_str(bop).to_string()),
            );
            obj.insert("index".to_string(), Value::from(idx as u64));
        }
    }
    Ok(Value::Object(obj))
}

fn unary_op_to_str(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Neg => "Neg",
        UnaryOp::Abs => "Abs",
        UnaryOp::Exp => "Exp",
        UnaryOp::Log => "Log",
        UnaryOp::Sqrt => "Sqrt",
        UnaryOp::Rsqrt => "Rsqrt",
        UnaryOp::Silu => "Silu",
        UnaryOp::Gelu => "Gelu",
        UnaryOp::Relu => "Relu",
        UnaryOp::Tanh => "Tanh",
        UnaryOp::Sigmoid => "Sigmoid",
        UnaryOp::Sin => "Sin",
        UnaryOp::Cos => "Cos",
        UnaryOp::Square => "Square",
        UnaryOp::Reciprocal => "Reciprocal",
        UnaryOp::Asin => "Asin",
        UnaryOp::Acos => "Acos",
        UnaryOp::Atan => "Atan",
        UnaryOp::Sinh => "Sinh",
        UnaryOp::Cosh => "Cosh",
        UnaryOp::Erf => "Erf",
        UnaryOp::Erfc => "Erfc",
        UnaryOp::Expm1 => "Expm1",
        UnaryOp::Log1p => "Log1p",
        UnaryOp::Floor => "Floor",
        UnaryOp::Ceil => "Ceil",
        UnaryOp::Round => "Round",
        UnaryOp::Trunc => "Trunc",
        UnaryOp::Sign => "Sign",
        UnaryOp::Acosh => "Acosh",
        UnaryOp::Asinh => "Asinh",
        UnaryOp::Atanh => "Atanh",
    }
}

fn binary_op_to_str(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "Add",
        BinaryOp::Sub => "Sub",
        BinaryOp::Mul => "Mul",
        BinaryOp::Div => "Div",
        BinaryOp::Maximum => "Maximum",
        BinaryOp::Minimum => "Minimum",
    }
}

fn reduce_op_to_str(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "Sum",
        ReduceOp::Mean => "Mean",
        ReduceOp::Var => "Var",
        ReduceOp::Max => "Max",
    }
}
