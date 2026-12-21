use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_compile::{IrOp, IrPadMode};
use fire_types::{FireError, FireResult};
use serde_json::{Map, Value};

fn str_to_pad_mode(s: &str) -> FireResult<IrPadMode> {
    match s {
        "Constant" => Ok(IrPadMode::Constant),
        "Reflect" => Ok(IrPadMode::Reflect),
        "Replicate" => Ok(IrPadMode::Replicate),
        "Circular" => Ok(IrPadMode::Circular),
        other => Err(FireError::UnknownOp(format!("Unknown IrPadMode '{other}'"))),
    }
}

pub(super) fn deserialize_ir_op(val: &Value) -> FireResult<IrOp> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("IR op must be a JSON object".into()))?;
    let kind = req_str(obj, "kind")?;
    match kind {
        "Input" => Ok(IrOp::Input(req_usize(obj, "slot")?)),
        "Unary" => Ok(IrOp::Unary {
            op: str_to_unary_op(req_str(obj, "op")?)?,
            x: req_usize(obj, "x")?,
        }),
        "Binary" => Ok(IrOp::Binary {
            op: str_to_binary_op(req_str(obj, "op")?)?,
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
        }),
        "FusedChain" => {
            let steps = req_array(obj, "steps")?
                .iter()
                .map(deserialize_fused_step)
                .collect::<FireResult<Vec<_>>>()?;
            let inputs = req_array(obj, "inputs")?
                .iter()
                .map(|v| json_to_usize(v, "FusedChain.inputs"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::FusedChain { steps, inputs })
        }
        "Matmul" => Ok(IrOp::Matmul {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
        }),
        "MatmulEpilogue" => {
            let bias = match obj.get("bias") {
                Some(v) if !v.is_null() => Some(json_to_usize(v, "MatmulEpilogue.bias")?),
                _ => None,
            };
            let activation = match obj.get("activation") {
                Some(v) if !v.is_null() => {
                    let s = v.as_str().ok_or_else(|| {
                        FireError::IoError(
                            "MatmulEpilogue.activation must be string or null".into(),
                        )
                    })?;
                    Some(str_to_unary_op(s)?)
                }
                _ => None,
            };
            Ok(IrOp::MatmulEpilogue {
                lhs: req_usize(obj, "lhs")?,
                rhs: req_usize(obj, "rhs")?,
                bias,
                activation,
            })
        }
        "RmsNorm" => Ok(IrOp::RmsNorm {
            x: req_usize(obj, "x")?,
            weight: req_usize(obj, "weight")?,
            eps: req_f32(obj, "eps")?,
        }),
        "LayerNorm" => Ok(IrOp::LayerNorm {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: req_usize(obj, "bias")?,
            eps: req_f32(obj, "eps")?,
        }),
        "Softmax" => Ok(IrOp::Softmax {
            x: req_usize(obj, "x")?,
            dim: req_isize(obj, "dim")?,
        }),
        "Reshape" => {
            let target_shape = req_array(obj, "target_shape")?
                .iter()
                .map(|v| json_to_isize(v, "Reshape.target_shape"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::Reshape {
                input: req_usize(obj, "input")?,
                target_shape,
            })
        }
        "Transpose" => Ok(IrOp::Transpose {
            input: req_usize(obj, "input")?,
            dim0: req_isize(obj, "dim0")?,
            dim1: req_isize(obj, "dim1")?,
        }),
        "Reduce" => {
            let dims = req_array(obj, "dims")?
                .iter()
                .map(|v| json_to_isize(v, "Reduce.dims"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::Reduce {
                op: str_to_reduce_op(req_str(obj, "op")?)?,
                input: req_usize(obj, "input")?,
                dims,
                keepdim: req_bool(obj, "keepdim")?,
            })
        }
        "Embedding" => Ok(IrOp::Embedding {
            weight: req_usize(obj, "weight")?,
            indices: req_usize(obj, "indices")?,
        }),
        "Sdpa" => Ok(IrOp::Sdpa {
            q: req_usize(obj, "q")?,
            k: req_usize(obj, "k")?,
            v: req_usize(obj, "v")?,
            is_causal: req_bool(obj, "is_causal")?,
            enable_gqa: req_bool(obj, "enable_gqa")?,
        }),
        "CrossEntropy" => Ok(IrOp::CrossEntropy {
            logits: req_usize(obj, "logits")?,
            targets: req_usize(obj, "targets")?,
        }),
        "Conv1d" => Ok(IrOp::Conv1d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize(obj, "stride")?,
            padding: req_usize(obj, "padding")?,
            dilation: req_usize(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "Conv2d" => Ok(IrOp::Conv2d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
            dilation: req_usize_pair(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "MaxPool2d" => Ok(IrOp::MaxPool2d {
            input: req_usize(obj, "input")?,
            kernel_size: req_usize_pair(obj, "kernel_size")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
        }),
        "AvgPool2d" => Ok(IrOp::AvgPool2d {
            input: req_usize(obj, "input")?,
            kernel_size: req_usize_pair(obj, "kernel_size")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
        }),
        "AdaptiveAvgPool2d" => Ok(IrOp::AdaptiveAvgPool2d {
            input: req_usize(obj, "input")?,
            output_size: req_usize_pair(obj, "output_size")?,
        }),
        "BatchNorm2d" => Ok(IrOp::BatchNorm2d {
            input: req_usize(obj, "input")?,
            weight: opt_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            running_mean: opt_usize(obj, "running_mean")?,
            running_var: opt_usize(obj, "running_var")?,
            training: req_bool(obj, "training")?,
            momentum: req_f32(obj, "momentum")?,
            eps: req_f32(obj, "eps")?,
        }),
        "GroupNorm" => Ok(IrOp::GroupNorm {
            input: req_usize(obj, "input")?,
            weight: opt_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            num_groups: req_usize(obj, "num_groups")?,
            eps: req_f32(obj, "eps")?,
        }),
        "Pad" => {
            let pad = req_array(obj, "pad")?
                .iter()
                .map(|v| json_to_isize(v, "Pad.pad"))
                .collect::<FireResult<Vec<_>>>()?;
            Ok(IrOp::Pad {
                input: req_usize(obj, "input")?,
                pad,
                mode: str_to_pad_mode(req_str(obj, "mode")?)?,
                value: req_f64(obj, "value")?,
            })
        }
        "Clamp" => Ok(IrOp::Clamp {
            input: req_usize(obj, "input")?,
            min: opt_f64(obj, "min")?,
            max: opt_f64(obj, "max")?,
        }),
        "Where" => Ok(IrOp::Where {
            condition: req_usize(obj, "condition")?,
            x: req_usize(obj, "x")?,
            y: req_usize(obj, "y")?,
        }),
        "Gather" => Ok(IrOp::Gather {
            input: req_usize(obj, "input")?,
            dim: req_isize(obj, "dim")?,
            index: req_usize(obj, "index")?,
        }),
        "IndexSelect" => Ok(IrOp::IndexSelect {
            input: req_usize(obj, "input")?,
            dim: req_isize(obj, "dim")?,
            index: req_usize(obj, "index")?,
        }),
        "LeakyRelu" => Ok(IrOp::LeakyRelu {
            x: req_usize(obj, "x")?,
            negative_slope: req_f64(obj, "negative_slope")?,
        }),
        "Elu" => Ok(IrOp::Elu {
            x: req_usize(obj, "x")?,
            alpha: req_f64(obj, "alpha")?,
        }),
        "Selu" => Ok(IrOp::Selu {
            x: req_usize(obj, "x")?,
        }),
        "Mish" => Ok(IrOp::Mish {
            x: req_usize(obj, "x")?,
        }),
        "Hardswish" => Ok(IrOp::Hardswish {
            x: req_usize(obj, "x")?,
        }),
        "Hardsigmoid" => Ok(IrOp::Hardsigmoid {
            x: req_usize(obj, "x")?,
        }),
        "Softplus" => Ok(IrOp::Softplus {
            x: req_usize(obj, "x")?,
            beta: req_f64(obj, "beta")?,
            threshold: req_f64(obj, "threshold")?,
        }),
        "MseLoss" => Ok(IrOp::MseLoss {
            input: req_usize(obj, "input")?,
            target: req_usize(obj, "target")?,
        }),
        "BceWithLogitsLoss" => Ok(IrOp::BceWithLogitsLoss {
            input: req_usize(obj, "input")?,
            target: req_usize(obj, "target")?,
        }),
        "KlDivLoss" => Ok(IrOp::KlDivLoss {
            input: req_usize(obj, "input")?,
            target: req_usize(obj, "target")?,
            batchmean: req_bool(obj, "batchmean")?,
            log_target: req_bool(obj, "log_target")?,
        }),
        "Permute" => Ok(IrOp::Permute {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
        }),
        "Slice" => Ok(IrOp::Slice {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            start: req_usize(obj, "start")?,
            end: req_usize(obj, "end")?,
            step: req_usize(obj, "step")?,
        }),
        "Select" => Ok(IrOp::Select {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            index: req_usize(obj, "index")?,
        }),
        "Unsqueeze" => Ok(IrOp::Unsqueeze {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Squeeze" => Ok(IrOp::Squeeze {
            input: req_usize(obj, "input")?,
            dim: opt_usize(obj, "dim")?,
        }),
        "Cat" => Ok(IrOp::Cat {
            inputs: req_usize_vec(obj, "inputs")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Stack" => Ok(IrOp::Stack {
            inputs: req_usize_vec(obj, "inputs")?,
            dim: req_usize(obj, "dim")?,
        }),
        "LogSoftmax" => Ok(IrOp::LogSoftmax {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
        }),
        "LogSumExp" => Ok(IrOp::LogSumExp {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
            keepdim: req_bool(obj, "keepdim")?,
        }),
        "Amax" => Ok(IrOp::Amax {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
            keepdim: req_bool(obj, "keepdim")?,
        }),
        "Amin" => Ok(IrOp::Amin {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
            keepdim: req_bool(obj, "keepdim")?,
        }),
        "Conv3d" => Ok(IrOp::Conv3d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_triple(obj, "stride")?,
            padding: req_usize_triple(obj, "padding")?,
            dilation: req_usize_triple(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "Interpolate" => Ok(IrOp::Interpolate {
            input: req_usize(obj, "input")?,
            out_h: req_usize(obj, "out_h")?,
            out_w: req_usize(obj, "out_w")?,
            mode: req_u8(obj, "mode")?,
            align_corners: req_bool(obj, "align_corners")?,
        }),
        "GridSample" => Ok(IrOp::GridSample {
            input: req_usize(obj, "input")?,
            grid: req_usize(obj, "grid")?,
            mode: req_u8(obj, "mode")?,
            padding_mode: req_u8(obj, "padding_mode")?,
            align_corners: req_bool(obj, "align_corners")?,
        }),
        "Addcmul" => Ok(IrOp::Addcmul {
            input: req_usize(obj, "input")?,
            tensor1: req_usize(obj, "tensor1")?,
            tensor2: req_usize(obj, "tensor2")?,
            value: req_f64(obj, "value")?,
        }),
        "GroupedMm" => Ok(IrOp::GroupedMm {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
            offs: opt_usize(obj, "offs")?,
            bias: opt_usize(obj, "bias")?,
        }),
        "ScaledGroupedMm" => Ok(IrOp::ScaledGroupedMm {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
            scale_a: req_usize(obj, "scale_a")?,
            scale_b: req_usize(obj, "scale_b")?,
            offs: opt_usize(obj, "offs")?,
            bias: opt_usize(obj, "bias")?,
        }),
        "RoPE" => Ok(IrOp::RoPE {
            x: req_usize(obj, "x")?,
            cos: req_usize(obj, "cos")?,
            sin: req_usize(obj, "sin")?,
        }),
        "LinearCrossEntropy" => Ok(IrOp::LinearCrossEntropy {
            hidden: req_usize(obj, "hidden")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            targets: req_usize(obj, "targets")?,
            ignore_index: opt_i64(obj, "ignore_index")?,
            label_smoothing: req_f64(obj, "label_smoothing")?,
        }),
        "FlexAttention" => Ok(IrOp::FlexAttention {
            q: req_usize(obj, "q")?,
            k: req_usize(obj, "k")?,
            v: req_usize(obj, "v")?,
            score_mod_code: req_u8(obj, "score_mod_code")?,
            param: req_f64_ext(obj, "param")?,
            window: req_usize(obj, "window")?,
            enable_gqa: req_bool(obj, "enable_gqa")?,
        }),
        "ConvTranspose1d" => Ok(IrOp::ConvTranspose1d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize(obj, "stride")?,
            padding: req_usize(obj, "padding")?,
            output_padding: req_usize(obj, "output_padding")?,
            dilation: req_usize(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "ConvTranspose2d" => Ok(IrOp::ConvTranspose2d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_pair(obj, "stride")?,
            padding: req_usize_pair(obj, "padding")?,
            output_padding: req_usize_pair(obj, "output_padding")?,
            dilation: req_usize_pair(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "ConvTranspose3d" => Ok(IrOp::ConvTranspose3d {
            input: req_usize(obj, "input")?,
            weight: req_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            stride: req_usize_triple(obj, "stride")?,
            padding: req_usize_triple(obj, "padding")?,
            output_padding: req_usize_triple(obj, "output_padding")?,
            dilation: req_usize_triple(obj, "dilation")?,
            groups: req_usize(obj, "groups")?,
        }),
        "InstanceNorm" => Ok(IrOp::InstanceNorm {
            input: req_usize(obj, "input")?,
            weight: opt_usize(obj, "weight")?,
            bias: opt_usize(obj, "bias")?,
            eps: req_f32(obj, "eps")?,
        }),
        "AdaptiveMaxPool2d" => Ok(IrOp::AdaptiveMaxPool2d {
            input: req_usize(obj, "input")?,
            output_size: req_usize_pair(obj, "output_size")?,
        }),
        "AffineGrid" => Ok(IrOp::AffineGrid {
            theta: req_usize(obj, "theta")?,
            size: req_usize_vec(obj, "size")?,
            align_corners: req_bool(obj, "align_corners")?,
        }),
        "Cdist" => Ok(IrOp::Cdist {
            x1: req_usize(obj, "x1")?,
            x2: req_usize(obj, "x2")?,
            p: req_f64_ext(obj, "p")?,
        }),
        "Kron" => Ok(IrOp::Kron {
            a: req_usize(obj, "a")?,
            b: req_usize(obj, "b")?,
        }),
        "Unfold" => Ok(IrOp::Unfold {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            size: req_usize(obj, "size")?,
            step: req_usize(obj, "step")?,
        }),
        "Cumsum" => Ok(IrOp::Cumsum {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Topk" => Ok(IrOp::Topk {
            input: req_usize(obj, "input")?,
            k: req_usize(obj, "k")?,
            dim: req_usize(obj, "dim")?,
            largest: req_bool(obj, "largest")?,
        }),
        "ScatterAdd" => Ok(IrOp::ScatterAdd {
            input: req_usize(obj, "input")?,
            dim: req_usize(obj, "dim")?,
            index: req_usize(obj, "index")?,
            src: req_usize(obj, "src")?,
        }),
        "Triu" => Ok(IrOp::Triu {
            input: req_usize(obj, "input")?,
            diagonal: req_isize(obj, "diagonal")?,
        }),
        "Tril" => Ok(IrOp::Tril {
            input: req_usize(obj, "input")?,
            diagonal: req_isize(obj, "diagonal")?,
        }),
        "MaskedFill" => Ok(IrOp::MaskedFill {
            input: req_usize(obj, "input")?,
            mask: req_usize(obj, "mask")?,
            value: req_f64_ext(obj, "value")?,
        }),
        "Roll" => Ok(IrOp::Roll {
            input: req_usize(obj, "input")?,
            shifts: req_isize_vec(obj, "shifts")?,
            dims: req_usize_vec(obj, "dims")?,
        }),
        "Flip" => Ok(IrOp::Flip {
            input: req_usize(obj, "input")?,
            dims: req_usize_vec(obj, "dims")?,
        }),
        "RepeatInterleave" => Ok(IrOp::RepeatInterleave {
            input: req_usize(obj, "input")?,
            repeats: req_usize(obj, "repeats")?,
            dim: req_usize(obj, "dim")?,
        }),
        "Addcdiv" => Ok(IrOp::Addcdiv {
            input: req_usize(obj, "input")?,
            tensor1: req_usize(obj, "tensor1")?,
            tensor2: req_usize(obj, "tensor2")?,
            value: req_f64(obj, "value")?,
        }),
        other => Err(FireError::UnknownOp(format!(
            "Unknown IR op kind '{other}' in program.json"
        ))),
    }
}

fn deserialize_fused_step(val: &Value) -> FireResult<FusedStep> {
    let obj = val
        .as_object()
        .ok_or_else(|| FireError::IoError("FusedStep must be a JSON object".into()))?;
    match req_str(obj, "kind")? {
        "LoadInput" => Ok(FusedStep::LoadInput(req_usize(obj, "index")?)),
        "AddConst" => Ok(FusedStep::AddConst(req_f32(obj, "value")?)),
        "MulConst" => Ok(FusedStep::MulConst(req_f32(obj, "value")?)),
        "Unary" => Ok(FusedStep::Unary(str_to_unary_op(req_str(obj, "op")?)?)),
        "BinaryWithInput" => Ok(FusedStep::BinaryWithInput(
            str_to_binary_op(req_str(obj, "op")?)?,
            req_usize(obj, "index")?,
        )),
        other => Err(FireError::UnknownOp(format!(
            "Unknown FusedStep kind '{other}' in program.json"
        ))),
    }
}

fn str_to_unary_op(s: &str) -> FireResult<UnaryOp> {
    match s {
        "Neg" => Ok(UnaryOp::Neg),
        "Abs" => Ok(UnaryOp::Abs),
        "Exp" => Ok(UnaryOp::Exp),
        "Log" => Ok(UnaryOp::Log),
        "Sqrt" => Ok(UnaryOp::Sqrt),
        "Rsqrt" => Ok(UnaryOp::Rsqrt),
        "Silu" => Ok(UnaryOp::Silu),
        "Gelu" => Ok(UnaryOp::Gelu),
        "Relu" => Ok(UnaryOp::Relu),
        "Tanh" => Ok(UnaryOp::Tanh),
        "Sigmoid" => Ok(UnaryOp::Sigmoid),
        "Sin" => Ok(UnaryOp::Sin),
        "Cos" => Ok(UnaryOp::Cos),
        "Square" => Ok(UnaryOp::Square),
        "Reciprocal" => Ok(UnaryOp::Reciprocal),
        "Asin" => Ok(UnaryOp::Asin),
        "Acos" => Ok(UnaryOp::Acos),
        "Atan" => Ok(UnaryOp::Atan),
        "Sinh" => Ok(UnaryOp::Sinh),
        "Cosh" => Ok(UnaryOp::Cosh),
        "Erf" => Ok(UnaryOp::Erf),
        "Erfc" => Ok(UnaryOp::Erfc),
        "Expm1" => Ok(UnaryOp::Expm1),
        "Log1p" => Ok(UnaryOp::Log1p),
        "Floor" => Ok(UnaryOp::Floor),
        "Ceil" => Ok(UnaryOp::Ceil),
        "Round" => Ok(UnaryOp::Round),
        "Trunc" => Ok(UnaryOp::Trunc),
        "Sign" => Ok(UnaryOp::Sign),
        "Acosh" => Ok(UnaryOp::Acosh),
        "Asinh" => Ok(UnaryOp::Asinh),
        "Atanh" => Ok(UnaryOp::Atanh),
        other => Err(FireError::UnknownOp(format!("Unknown UnaryOp '{other}'"))),
    }
}

fn str_to_binary_op(s: &str) -> FireResult<BinaryOp> {
    match s {
        "Add" => Ok(BinaryOp::Add),
        "Sub" => Ok(BinaryOp::Sub),
        "Mul" => Ok(BinaryOp::Mul),
        "Div" => Ok(BinaryOp::Div),
        "Maximum" => Ok(BinaryOp::Maximum),
        "Minimum" => Ok(BinaryOp::Minimum),
        other => Err(FireError::UnknownOp(format!("Unknown BinaryOp '{other}'"))),
    }
}

fn str_to_reduce_op(s: &str) -> FireResult<ReduceOp> {
    match s {
        "Sum" => Ok(ReduceOp::Sum),
        "Mean" => Ok(ReduceOp::Mean),
        "Var" => Ok(ReduceOp::Var),
        "Max" => Ok(ReduceOp::Max),
        other => Err(FireError::UnknownOp(format!("Unknown ReduceOp '{other}'"))),
    }
}

pub(super) fn req_str<'a>(obj: &'a Map<String, Value>, key: &str) -> FireResult<&'a str> {
    obj.get(key)
        .and_then(Value::as_str)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-string field '{key}'")))
}

pub(super) fn req_array<'a>(obj: &'a Map<String, Value>, key: &str) -> FireResult<&'a Vec<Value>> {
    obj.get(key)
        .and_then(Value::as_array)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-array field '{key}'")))
}

pub(super) fn req_u64(obj: &Map<String, Value>, key: &str) -> FireResult<u64> {
    obj.get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-integer field '{key}'")))
}

pub(super) fn req_usize(obj: &Map<String, Value>, key: &str) -> FireResult<usize> {
    let raw = req_u64(obj, key)?;
    usize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Field '{key}' value {raw} overflows usize")))
}

fn req_isize(obj: &Map<String, Value>, key: &str) -> FireResult<isize> {
    let raw = obj
        .get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-i64 field '{key}'")))?;
    isize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Field '{key}' value {raw} overflows isize")))
}

fn req_bool(obj: &Map<String, Value>, key: &str) -> FireResult<bool> {
    obj.get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-bool field '{key}'")))
}

fn req_f32(obj: &Map<String, Value>, key: &str) -> FireResult<f32> {
    let raw = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-numeric field '{key}'")))?;
    let val = raw as f32;
    if !val.is_finite() {
        return Err(FireError::IoError(format!(
            "Field '{key}' decoded to non-finite f32"
        )));
    }
    Ok(val)
}

fn req_f64(obj: &Map<String, Value>, key: &str) -> FireResult<f64> {
    let val = obj
        .get(key)
        .and_then(Value::as_f64)
        .ok_or_else(|| FireError::IoError(format!("Missing or non-numeric field '{key}'")))?;
    if !val.is_finite() {
        return Err(FireError::IoError(format!(
            "Field '{key}' decoded to non-finite f64"
        )));
    }
    Ok(val)
}

fn opt_f64(obj: &Map<String, Value>, key: &str) -> FireResult<Option<f64>> {
    match obj.get(key) {
        Some(v) if !v.is_null() => req_f64(obj, key).map(Some),
        _ => Ok(None),
    }
}

fn opt_usize(obj: &Map<String, Value>, key: &str) -> FireResult<Option<usize>> {
    match obj.get(key) {
        Some(v) if !v.is_null() => json_to_usize(v, key).map(Some),
        _ => Ok(None),
    }
}

fn opt_i64(obj: &Map<String, Value>, key: &str) -> FireResult<Option<i64>> {
    match obj.get(key) {
        Some(v) if !v.is_null() => v
            .as_i64()
            .ok_or_else(|| FireError::IoError(format!("Expected integer or null for '{key}'")))
            .map(Some),
        _ => Ok(None),
    }
}

fn req_f64_ext(obj: &Map<String, Value>, key: &str) -> FireResult<f64> {
    let val = obj
        .get(key)
        .ok_or_else(|| FireError::IoError(format!("Missing field '{key}'")))?;
    if let Some(num) = val.as_f64() {
        return Ok(num);
    }
    if let Some(s) = val.as_str() {
        return match s {
            "inf" | "+inf" | "Infinity" => Ok(f64::INFINITY),
            "-inf" | "-Infinity" => Ok(f64::NEG_INFINITY),
            "nan" | "NaN" => Ok(f64::NAN),
            other => Err(FireError::IoError(format!(
                "Invalid non-finite float string '{other}' for '{key}'"
            ))),
        };
    }
    Err(FireError::IoError(format!(
        "Field '{key}' must be numeric or 'inf'/'-inf'/'nan'"
    )))
}

fn req_isize_vec(obj: &Map<String, Value>, key: &str) -> FireResult<Vec<isize>> {
    req_array(obj, key)?
        .iter()
        .map(|v| json_to_isize(v, key))
        .collect()
}

fn req_usize_pair(obj: &Map<String, Value>, key: &str) -> FireResult<[usize; 2]> {
    let arr = req_array(obj, key)?;
    if arr.len() != 2 {
        return Err(FireError::IoError(format!(
            "Field '{key}' expected 2-element array, got {}",
            arr.len()
        )));
    }
    Ok([json_to_usize(&arr[0], key)?, json_to_usize(&arr[1], key)?])
}

fn req_usize_triple(obj: &Map<String, Value>, key: &str) -> FireResult<[usize; 3]> {
    let arr = req_array(obj, key)?;
    if arr.len() != 3 {
        return Err(FireError::IoError(format!(
            "Field '{key}' expected 3-element array, got {}",
            arr.len()
        )));
    }
    Ok([
        json_to_usize(&arr[0], key)?,
        json_to_usize(&arr[1], key)?,
        json_to_usize(&arr[2], key)?,
    ])
}

fn req_usize_vec(obj: &Map<String, Value>, key: &str) -> FireResult<Vec<usize>> {
    req_array(obj, key)?
        .iter()
        .map(|v| json_to_usize(v, key))
        .collect()
}

fn req_u8(obj: &Map<String, Value>, key: &str) -> FireResult<u8> {
    let raw = req_u64(obj, key)?;
    u8::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Field '{key}' value {raw} overflows u8")))
}

pub(super) fn json_to_usize(val: &Value, ctx: &str) -> FireResult<usize> {
    let raw = val
        .as_u64()
        .ok_or_else(|| FireError::IoError(format!("Expected non-negative integer for {ctx}")))?;
    usize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Value {raw} for {ctx} overflows usize")))
}

fn json_to_isize(val: &Value, ctx: &str) -> FireResult<isize> {
    let raw = val
        .as_i64()
        .ok_or_else(|| FireError::IoError(format!("Expected signed integer for {ctx}")))?;
    isize::try_from(raw)
        .map_err(|_| FireError::IoError(format!("Value {raw} for {ctx} overflows isize")))
}
