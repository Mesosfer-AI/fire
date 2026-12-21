use fire_backend::{FusedStep, ReduceOp};
use fire_compile::{IrGraph, IrNode, IrOp, SymDim};
use fire_types::{DType, FireError, FireResult};

use super::proto_emit::{
    binary_op_to_onnx, cast_if_dtype_differs, dtype_to_onnx_elem_type, encode_attr_float,
    encode_attr_int, encode_attr_ints, encode_attr_string, OnnxEmitter,
};

pub(super) fn lower_core_op(
    emitter: &mut OnnxEmitter,
    graph: &IrGraph,
    node: &IrNode,
    val_names: &[String],
    node_syms: &[Vec<SymDim>],
    out_name: &str,
) -> FireResult<bool> {
    match &node.op {
        IrOp::Matmul { a, b } => {
            let n = emitter.fresh_name("MatMul");
            emitter.emit_node(
                "MatMul",
                &n,
                &[&val_names[*a], &val_names[*b]],
                &[out_name],
                &[],
            );
        }
        IrOp::MatmulEpilogue {
            lhs,
            rhs,
            bias,
            activation,
        } => {
            let mm_out = if bias.is_none() && activation.is_none() {
                out_name.to_string()
            } else {
                emitter.fresh_name("mm")
            };
            let mm_name = emitter.fresh_name("MatMul");
            emitter.emit_node(
                "MatMul",
                &mm_name,
                &[&val_names[*lhs], &val_names[*rhs]],
                &[&mm_out],
                &[],
            );

            let post_bias = if let Some(b_id) = bias {
                let add_out = if activation.is_none() {
                    out_name.to_string()
                } else {
                    emitter.fresh_name("mm_bias")
                };
                let add_name = emitter.fresh_name("Add");
                emitter.emit_node(
                    "Add",
                    &add_name,
                    &[&mm_out, &val_names[*b_id]],
                    &[&add_out],
                    &[],
                );
                add_out
            } else {
                mm_out
            };

            if let Some(act) = activation {
                emitter.emit_unary(*act, &post_bias, out_name, node.dtype);
            }
        }
        IrOp::Binary { op, a, b } => {
            let op_type = binary_op_to_onnx(*op);
            let n = emitter.fresh_name(op_type);
            emitter.emit_node(
                op_type,
                &n,
                &[&val_names[*a], &val_names[*b]],
                &[out_name],
                &[],
            );
        }
        IrOp::Unary { op, x } => {
            emitter.emit_unary(*op, &val_names[*x], out_name, node.dtype);
        }
        IrOp::Softmax { x, dim } => {
            let n = emitter.fresh_name("Softmax");
            let axis_attr = encode_attr_int("axis", *dim as i64);
            emitter.emit_node("Softmax", &n, &[&val_names[*x]], &[out_name], &[axis_attr]);
        }
        IrOp::Reshape {
            input,
            target_shape,
        } => {
            let dims_i64: Vec<i64> = target_shape.iter().map(|&d| d as i64).collect();
            let shape_const = emitter.emit_i64_1d_const("reshape_shape", &dims_i64);
            let n = emitter.fresh_name("Reshape");
            emitter.emit_node(
                "Reshape",
                &n,
                &[&val_names[*input], &shape_const],
                &[out_name],
                &[],
            );
        }
        IrOp::Transpose { input, dim0, dim1 } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("Transpose references invalid ValueId {input}"))
            })?;
            let rank = in_node.shape.rank();
            let mut perm: Vec<i64> = (0..rank as i64).collect();
            if rank > 0 {
                let d0 = in_node.shape.resolve_dim(*dim0)?;
                let d1 = in_node.shape.resolve_dim(*dim1)?;
                perm.swap(d0, d1);
            }
            let n = emitter.fresh_name("Transpose");
            let perm_attr = encode_attr_ints("perm", &perm);
            emitter.emit_node(
                "Transpose",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &[perm_attr],
            );
        }
        IrOp::Reduce {
            op,
            input,
            dims,
            keepdim,
        } => {
            let axes_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
            let axes_const =
                (!axes_i64.is_empty()).then(|| emitter.emit_i64_1d_const("reduce_axes", &axes_i64));
            let keepdims_attr = encode_attr_int("keepdims", i64::from(*keepdim));

            match op {
                ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Max => {
                    let op_type = match op {
                        ReduceOp::Sum => "ReduceSum",
                        ReduceOp::Mean => "ReduceMean",
                        _ => "ReduceMax",
                    };
                    let n = emitter.fresh_name(op_type);
                    if let Some(ref axes) = axes_const {
                        emitter.emit_node(
                            op_type,
                            &n,
                            &[&val_names[*input], axes],
                            &[out_name],
                            &[keepdims_attr],
                        );
                    } else {
                        emitter.emit_node(
                            op_type,
                            &n,
                            &[&val_names[*input]],
                            &[out_name],
                            &[keepdims_attr],
                        );
                    }
                }
                ReduceOp::Var => {
                    // Population variance: ReduceMean((x - ReduceMean(x, keepdims=1))^2).
                    let mean_val = emitter.fresh_name("var_mean");
                    let mean_n = emitter.fresh_name("ReduceMean");
                    let keep1 = encode_attr_int("keepdims", 1);
                    if let Some(ref axes) = axes_const {
                        emitter.emit_node(
                            "ReduceMean",
                            &mean_n,
                            &[&val_names[*input], axes],
                            &[&mean_val],
                            &[keep1],
                        );
                    } else {
                        emitter.emit_node(
                            "ReduceMean",
                            &mean_n,
                            &[&val_names[*input]],
                            &[&mean_val],
                            &[keep1],
                        );
                    }
                    let diff_val = emitter.fresh_name("var_diff");
                    let sub_n = emitter.fresh_name("Sub");
                    emitter.emit_node(
                        "Sub",
                        &sub_n,
                        &[&val_names[*input], &mean_val],
                        &[&diff_val],
                        &[],
                    );
                    let sq_val = emitter.fresh_name("var_sq");
                    let mul_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul_n, &[&diff_val, &diff_val], &[&sq_val], &[]);
                    let out_n = emitter.fresh_name("ReduceMean");
                    if let Some(ref axes) = axes_const {
                        emitter.emit_node(
                            "ReduceMean",
                            &out_n,
                            &[&sq_val, axes],
                            &[out_name],
                            &[keepdims_attr],
                        );
                    } else {
                        emitter.emit_node(
                            "ReduceMean",
                            &out_n,
                            &[&sq_val],
                            &[out_name],
                            &[keepdims_attr],
                        );
                    }
                }
            }
        }
        IrOp::Embedding { weight, indices } => {
            let n = emitter.fresh_name("Gather");
            let axis_attr = encode_attr_int("axis", 0);
            emitter.emit_node(
                "Gather",
                &n,
                &[&val_names[*weight], &val_names[*indices]],
                &[out_name],
                &[axis_attr],
            );
        }
        IrOp::FusedChain { steps, inputs } => {
            lower_fused_chain(emitter, steps, inputs, val_names, out_name, node.dtype)?;
        }
        IrOp::CrossEntropy { logits, targets } => {
            let n = emitter.fresh_name("SoftmaxCrossEntropyLoss");
            let red_attr = encode_attr_string("reduction", b"mean");
            emitter.emit_node(
                "SoftmaxCrossEntropyLoss",
                &n,
                &[&val_names[*logits], &val_names[*targets]],
                &[out_name],
                &[red_attr],
            );
        }
        IrOp::Clamp { input, min, max } => {
            let min_name = min
                .map(|v| emitter.emit_scalar_const("clip_min", v, node.dtype))
                .unwrap_or_default();
            let max_name = max
                .map(|v| emitter.emit_scalar_const("clip_max", v, node.dtype))
                .unwrap_or_default();
            let n = emitter.fresh_name("Clip");
            emitter.emit_node(
                "Clip",
                &n,
                &[&val_names[*input], &min_name, &max_name],
                &[out_name],
                &[],
            );
        }
        IrOp::Where { condition, x, y } => {
            let n = emitter.fresh_name("Where");
            emitter.emit_node(
                "Where",
                &n,
                &[&val_names[*condition], &val_names[*x], &val_names[*y]],
                &[out_name],
                &[],
            );
        }
        IrOp::Gather { input, dim, index } => {
            let n = emitter.fresh_name("GatherElements");
            let axis_attr = encode_attr_int("axis", *dim as i64);
            emitter.emit_node(
                "GatherElements",
                &n,
                &[&val_names[*input], &val_names[*index]],
                &[out_name],
                &[axis_attr],
            );
        }
        IrOp::IndexSelect { input, dim, index } => {
            let n = emitter.fresh_name("Gather");
            let axis_attr = encode_attr_int("axis", *dim as i64);
            emitter.emit_node(
                "Gather",
                &n,
                &[&val_names[*input], &val_names[*index]],
                &[out_name],
                &[axis_attr],
            );
        }
        IrOp::LeakyRelu { x, negative_slope } => {
            let n = emitter.fresh_name("LeakyRelu");
            let alpha_attr = encode_attr_float("alpha", *negative_slope as f32);
            emitter.emit_node(
                "LeakyRelu",
                &n,
                &[&val_names[*x]],
                &[out_name],
                &[alpha_attr],
            );
        }
        IrOp::Elu { x, alpha } => {
            let n = emitter.fresh_name("Elu");
            let alpha_attr = encode_attr_float("alpha", *alpha as f32);
            emitter.emit_node("Elu", &n, &[&val_names[*x]], &[out_name], &[alpha_attr]);
        }
        IrOp::Selu { x } => {
            let n = emitter.fresh_name("Selu");
            let attrs = [
                encode_attr_float("alpha", 1.673_263_2_f32),
                encode_attr_float("gamma", 1.050_701_f32),
            ];
            emitter.emit_node("Selu", &n, &[&val_names[*x]], &[out_name], &attrs);
        }
        IrOp::Mish { x } => {
            let n = emitter.fresh_name("Mish");
            emitter.emit_node("Mish", &n, &[&val_names[*x]], &[out_name], &[]);
        }
        IrOp::Hardswish { x } => {
            let n = emitter.fresh_name("HardSwish");
            emitter.emit_node("HardSwish", &n, &[&val_names[*x]], &[out_name], &[]);
        }
        IrOp::Hardsigmoid { x } => {
            let n = emitter.fresh_name("HardSigmoid");
            let attrs = [
                encode_attr_float("alpha", 1.0_f32 / 6.0_f32),
                encode_attr_float("beta", 0.5_f32),
            ];
            emitter.emit_node("HardSigmoid", &n, &[&val_names[*x]], &[out_name], &attrs);
        }
        IrOp::Softplus {
            x,
            beta,
            threshold: _,
        } => {
            if (*beta - 1.0).abs() <= f64::EPSILON {
                let n = emitter.fresh_name("Softplus");
                emitter.emit_node("Softplus", &n, &[&val_names[*x]], &[out_name], &[]);
            } else {
                let beta_c = emitter.emit_scalar_const("sp_beta", *beta, node.dtype);
                let scaled = emitter.fresh_name("sp_scaled");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul_n, &[&val_names[*x], &beta_c], &[&scaled], &[]);
                let sp = emitter.fresh_name("sp_raw");
                let sp_n = emitter.fresh_name("Softplus");
                emitter.emit_node("Softplus", &sp_n, &[&scaled], &[&sp], &[]);
                let div_n = emitter.fresh_name("Div");
                emitter.emit_node("Div", &div_n, &[&sp, &beta_c], &[out_name], &[]);
            }
        }
        IrOp::MseLoss { input, target } => {
            let diff = emitter.fresh_name("mse_diff");
            let sub_n = emitter.fresh_name("Sub");
            emitter.emit_node(
                "Sub",
                &sub_n,
                &[&val_names[*input], &val_names[*target]],
                &[&diff],
                &[],
            );
            let sq = emitter.fresh_name("mse_sq");
            let mul_n = emitter.fresh_name("Mul");
            emitter.emit_node("Mul", &mul_n, &[&diff, &diff], &[&sq], &[]);
            let mean_n = emitter.fresh_name("ReduceMean");
            let kd = encode_attr_int("keepdims", 0);
            emitter.emit_node("ReduceMean", &mean_n, &[&sq], &[out_name], &[kd]);
        }
        IrOp::BceWithLogitsLoss { input, target } => {
            // mean(softplus(x) - x * target)
            let sp = emitter.fresh_name("bce_sp");
            let sp_n = emitter.fresh_name("Softplus");
            emitter.emit_node("Softplus", &sp_n, &[&val_names[*input]], &[&sp], &[]);
            let xt = emitter.fresh_name("bce_xt");
            let mul_n = emitter.fresh_name("Mul");
            emitter.emit_node(
                "Mul",
                &mul_n,
                &[&val_names[*input], &val_names[*target]],
                &[&xt],
                &[],
            );
            let elem = emitter.fresh_name("bce_elem");
            let sub_n = emitter.fresh_name("Sub");
            emitter.emit_node("Sub", &sub_n, &[&sp, &xt], &[&elem], &[]);
            let mean_n = emitter.fresh_name("ReduceMean");
            let kd = encode_attr_int("keepdims", 0);
            emitter.emit_node("ReduceMean", &mean_n, &[&elem], &[out_name], &[kd]);
        }
        IrOp::KlDivLoss {
            input,
            target,
            batchmean,
            log_target,
        } => {
            let elem = if *log_target {
                let exp_t = emitter.fresh_name("kl_exp_t");
                let exp_n = emitter.fresh_name("Exp");
                emitter.emit_node("Exp", &exp_n, &[&val_names[*target]], &[&exp_t], &[]);
                let diff = emitter.fresh_name("kl_diff");
                let sub_n = emitter.fresh_name("Sub");
                emitter.emit_node(
                    "Sub",
                    &sub_n,
                    &[&val_names[*target], &val_names[*input]],
                    &[&diff],
                    &[],
                );
                let out_e = emitter.fresh_name("kl_elem");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul_n, &[&exp_t, &diff], &[&out_e], &[]);
                out_e
            } else {
                let zero_c = emitter.emit_scalar_const("kl_zero", 0.0, node.dtype);
                let eps_c = emitter.emit_scalar_const("kl_eps", 1e-30, node.dtype);
                let pos_mask = emitter.fresh_name("kl_pos");
                let gt_n = emitter.fresh_name("Greater");
                emitter.emit_node(
                    "Greater",
                    &gt_n,
                    &[&val_names[*target], &zero_c],
                    &[&pos_mask],
                    &[],
                );
                let safe_t = emitter.fresh_name("kl_safe_t");
                let max_n = emitter.fresh_name("Max");
                emitter.emit_node(
                    "Max",
                    &max_n,
                    &[&val_names[*target], &eps_c],
                    &[&safe_t],
                    &[],
                );
                let log_t = emitter.fresh_name("kl_log_t");
                let log_n = emitter.fresh_name("Log");
                emitter.emit_node("Log", &log_n, &[&safe_t], &[&log_t], &[]);
                let diff = emitter.fresh_name("kl_diff");
                let sub_n = emitter.fresh_name("Sub");
                emitter.emit_node("Sub", &sub_n, &[&log_t, &val_names[*input]], &[&diff], &[]);
                let prod = emitter.fresh_name("kl_prod");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul_n, &[&val_names[*target], &diff], &[&prod], &[]);
                let masked = emitter.fresh_name("kl_elem");
                let where_n = emitter.fresh_name("Where");
                emitter.emit_node(
                    "Where",
                    &where_n,
                    &[&pos_mask, &prod, &zero_c],
                    &[&masked],
                    &[],
                );
                masked
            };
            let kd = encode_attr_int("keepdims", 0);
            if *batchmean {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "KlDivLoss references invalid ValueId {input}"
                    ))
                })?;
                let sum_val = emitter.fresh_name("kl_sum");
                let sum_n = emitter.fresh_name("ReduceSum");
                emitter.emit_node("ReduceSum", &sum_n, &[&elem], &[&sum_val], &[kd]);
                let batch_val = if in_node.shape.rank() == 0 {
                    emitter.emit_scalar_const("kl_batch", 1.0, node.dtype)
                } else {
                    let shape_val = emitter.fresh_name("kl_in_shape");
                    let shape_n = emitter.fresh_name("Shape");
                    emitter.emit_node("Shape", &shape_n, &[&val_names[*input]], &[&shape_val], &[]);
                    let zero_idx = emitter.emit_i64_scalar_const("kl_batch_idx", 0);
                    let batch_i64 = emitter.fresh_name("kl_batch_i64");
                    let gather_n = emitter.fresh_name("Gather");
                    let axis_attr = encode_attr_int("axis", 0);
                    emitter.emit_node(
                        "Gather",
                        &gather_n,
                        &[&shape_val, &zero_idx],
                        &[&batch_i64],
                        &[axis_attr],
                    );
                    let batch_fp = emitter.fresh_name("kl_batch_fp");
                    let cast_n = emitter.fresh_name("Cast");
                    let to_attr =
                        encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(node.dtype)));
                    emitter.emit_node("Cast", &cast_n, &[&batch_i64], &[&batch_fp], &[to_attr]);
                    batch_fp
                };
                let div_n = emitter.fresh_name("Div");
                emitter.emit_node("Div", &div_n, &[&sum_val, &batch_val], &[out_name], &[]);
            } else {
                let mean_n = emitter.fresh_name("ReduceMean");
                emitter.emit_node("ReduceMean", &mean_n, &[&elem], &[out_name], &[kd]);
            }
        }
        IrOp::Permute { input, dims } => {
            let perm: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
            let n = emitter.fresh_name("Transpose");
            let perm_attr = encode_attr_ints("perm", &perm);
            emitter.emit_node(
                "Transpose",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &[perm_attr],
            );
        }
        IrOp::Slice {
            input,
            dim,
            start,
            end,
            step,
        } => {
            if *step == 0 {
                return Err(FireError::InvalidArgument(
                    "Cannot export Slice with step == 0 to ONNX".into(),
                ));
            }
            let start_i64 = (*start).min(i64::MAX as usize) as i64;
            let end_i64 = (*end).min(i64::MAX as usize) as i64;
            let dim_i64 = i64::try_from(*dim).map_err(|_| {
                FireError::InvalidArgument(format!("Slice dim {dim} exceeds i64::MAX"))
            })?;
            let step_i64 = i64::try_from(*step).map_err(|_| {
                FireError::InvalidArgument(format!("Slice step {step} exceeds i64::MAX"))
            })?;
            let starts_c = emitter.emit_i64_1d_const("slice_starts", &[start_i64]);
            let ends_c = emitter.emit_i64_1d_const("slice_ends", &[end_i64]);
            let axes_c = emitter.emit_i64_1d_const("slice_axes", &[dim_i64]);
            let steps_c = emitter.emit_i64_1d_const("slice_steps", &[step_i64]);
            let n = emitter.fresh_name("Slice");
            emitter.emit_node(
                "Slice",
                &n,
                &[&val_names[*input], &starts_c, &ends_c, &axes_c, &steps_c],
                &[out_name],
                &[],
            );
        }
        IrOp::Select { input, dim, index } => {
            let idx_c = emitter.emit_i64_scalar_const("select_idx", *index as i64);
            let axis_attr = encode_attr_int("axis", *dim as i64);
            let n = emitter.fresh_name("Gather");
            emitter.emit_node(
                "Gather",
                &n,
                &[&val_names[*input], &idx_c],
                &[out_name],
                &[axis_attr],
            );
        }
        IrOp::Unsqueeze { input, dim } => {
            let axes_c = emitter.emit_i64_1d_const("unsqueeze_axes", &[*dim as i64]);
            let n = emitter.fresh_name("Unsqueeze");
            emitter.emit_node(
                "Unsqueeze",
                &n,
                &[&val_names[*input], &axes_c],
                &[out_name],
                &[],
            );
        }
        IrOp::Squeeze { input, dim } => match dim {
            None => {
                let n = emitter.fresh_name("Squeeze");
                emitter.emit_node("Squeeze", &n, &[&val_names[*input]], &[out_name], &[]);
            }
            Some(d) => {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "Squeeze references invalid ValueId {input}"
                    ))
                })?;
                let dim_sym = node_syms.get(*input).and_then(|s| s.get(*d));
                let should_squeeze = match dim_sym {
                    Some(SymDim::Symbolic(sym_name)) => {
                        if in_node.shape.dims().get(*d).copied() == Some(1) {
                            return Err(FireError::InvalidArgument(format!(
                                "Cannot export Squeeze(dim={d}) to ONNX on symbolic dimension '{sym_name}' with example size 1"
                            )));
                        }
                        false
                    }
                    Some(SymDim::Static(n)) => *n == 1,
                    None => in_node.shape.dims().get(*d).copied() == Some(1),
                };
                if should_squeeze {
                    let d_i64 = i64::try_from(*d).map_err(|_| {
                        FireError::InvalidArgument(format!("Squeeze dim {d} exceeds i64::MAX"))
                    })?;
                    let axes_c = emitter.emit_i64_1d_const("squeeze_axes", &[d_i64]);
                    let n = emitter.fresh_name("Squeeze");
                    emitter.emit_node(
                        "Squeeze",
                        &n,
                        &[&val_names[*input], &axes_c],
                        &[out_name],
                        &[],
                    );
                } else {
                    let n = emitter.fresh_name("Identity");
                    emitter.emit_node("Identity", &n, &[&val_names[*input]], &[out_name], &[]);
                }
            }
        },
        IrOp::Cat { inputs, dim } => {
            if inputs.is_empty() {
                return Err(FireError::InvalidArgument(
                    "Cannot export empty Cat to ONNX".into(),
                ));
            }
            let mut inp_refs = Vec::with_capacity(inputs.len());
            for &id in inputs {
                let name = val_names.get(id).ok_or_else(|| {
                    FireError::InvalidArgument(format!("Cat references invalid ValueId {id}"))
                })?;
                inp_refs.push(name.as_str());
            }
            let axis_attr = encode_attr_int("axis", *dim as i64);
            let n = emitter.fresh_name("Concat");
            emitter.emit_node("Concat", &n, &inp_refs, &[out_name], &[axis_attr]);
        }
        IrOp::Stack { inputs, dim } => {
            if inputs.is_empty() {
                return Err(FireError::InvalidArgument(
                    "Cannot export empty Stack to ONNX".into(),
                ));
            }
            let axes_c = emitter.emit_i64_1d_const("stack_axes", &[*dim as i64]);
            let mut unsq_names = Vec::with_capacity(inputs.len());
            for &id in inputs {
                let src_name = val_names.get(id).ok_or_else(|| {
                    FireError::InvalidArgument(format!("Stack references invalid ValueId {id}"))
                })?;
                let unsq_out = emitter.fresh_name("stack_unsq");
                let unsq_n = emitter.fresh_name("Unsqueeze");
                emitter.emit_node(
                    "Unsqueeze",
                    &unsq_n,
                    &[src_name.as_str(), &axes_c],
                    &[&unsq_out],
                    &[],
                );
                unsq_names.push(unsq_out);
            }
            let unsq_refs: Vec<&str> = unsq_names.iter().map(String::as_str).collect();
            let axis_attr = encode_attr_int("axis", *dim as i64);
            let concat_n = emitter.fresh_name("Concat");
            emitter.emit_node("Concat", &concat_n, &unsq_refs, &[out_name], &[axis_attr]);
        }
        IrOp::LogSoftmax { input, dim } => {
            let n = emitter.fresh_name("LogSoftmax");
            let axis_attr = encode_attr_int("axis", *dim as i64);
            emitter.emit_node(
                "LogSoftmax",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &[axis_attr],
            );
        }
        IrOp::LogSumExp {
            input,
            dims,
            keepdim,
        }
        | IrOp::Amax {
            input,
            dims,
            keepdim,
        }
        | IrOp::Amin {
            input,
            dims,
            keepdim,
        } => {
            let op_type = match &node.op {
                IrOp::LogSumExp { .. } => "ReduceLogSumExp",
                IrOp::Amax { .. } => "ReduceMax",
                _ => "ReduceMin",
            };
            let keepdims_attr = encode_attr_int("keepdims", i64::from(*keepdim));
            let n = emitter.fresh_name(op_type);
            if !dims.is_empty() {
                let axes_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
                let axes_c = emitter.emit_i64_1d_const("reduce_axes", &axes_i64);
                emitter.emit_node(
                    op_type,
                    &n,
                    &[&val_names[*input], &axes_c],
                    &[out_name],
                    &[keepdims_attr],
                );
            } else {
                emitter.emit_node(
                    op_type,
                    &n,
                    &[&val_names[*input]],
                    &[out_name],
                    &[keepdims_attr],
                );
            }
        }
        IrOp::Addcmul {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            let mut cast_operand = |id: usize, prefix: &str| -> FireResult<String> {
                let op_node = graph.node(id).ok_or_else(|| {
                    FireError::InvalidArgument(format!("Addcmul references invalid ValueId {id}"))
                })?;
                if op_node.dtype == node.dtype {
                    Ok(val_names[id].clone())
                } else {
                    let cast_out = emitter.fresh_name(prefix);
                    let cast_n = emitter.fresh_name("Cast");
                    let to_attr =
                        encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(node.dtype)));
                    emitter.emit_node("Cast", &cast_n, &[&val_names[id]], &[&cast_out], &[to_attr]);
                    Ok(cast_out)
                }
            };
            let inp_name = cast_operand(*input, "addcmul_in_cast")?;
            let t1_name = cast_operand(*tensor1, "addcmul_t1_cast")?;
            let t2_name = cast_operand(*tensor2, "addcmul_t2_cast")?;
            let prod = emitter.fresh_name("addcmul_prod");
            let mul1_n = emitter.fresh_name("Mul");
            emitter.emit_node("Mul", &mul1_n, &[&t1_name, &t2_name], &[&prod], &[]);
            let rhs = if (*value - 1.0).abs() <= f64::EPSILON {
                prod
            } else {
                let val_c = emitter.emit_scalar_const("addcmul_val", *value, node.dtype);
                let scaled = emitter.fresh_name("addcmul_scaled");
                let mul2_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul2_n, &[&prod, &val_c], &[&scaled], &[]);
                scaled
            };
            let add_n = emitter.fresh_name("Add");
            emitter.emit_node("Add", &add_n, &[&inp_name, &rhs], &[out_name], &[]);
        }
        IrOp::Addcdiv {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            let inp_name = cast_if_dtype_differs(
                emitter,
                graph,
                *input,
                val_names,
                node.dtype,
                "addcdiv_in_cast",
                "Addcdiv",
            )?;
            let t1_name = cast_if_dtype_differs(
                emitter,
                graph,
                *tensor1,
                val_names,
                node.dtype,
                "addcdiv_t1_cast",
                "Addcdiv",
            )?;
            let t2_name = cast_if_dtype_differs(
                emitter,
                graph,
                *tensor2,
                val_names,
                node.dtype,
                "addcdiv_t2_cast",
                "Addcdiv",
            )?;
            let quot = emitter.fresh_name("addcdiv_quot");
            let div_n = emitter.fresh_name("Div");
            emitter.emit_node("Div", &div_n, &[&t1_name, &t2_name], &[&quot], &[]);
            let rhs = if (*value - 1.0).abs() <= f64::EPSILON {
                quot
            } else {
                let val_c = emitter.emit_scalar_const("addcdiv_val", *value, node.dtype);
                let scaled = emitter.fresh_name("addcdiv_scaled");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul_n, &[&quot, &val_c], &[&scaled], &[]);
                scaled
            };
            let add_n = emitter.fresh_name("Add");
            emitter.emit_node("Add", &add_n, &[&inp_name, &rhs], &[out_name], &[]);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn lower_fused_chain(
    emitter: &mut OnnxEmitter,
    steps: &[FusedStep],
    inputs: &[usize],
    val_names: &[String],
    final_output: &str,
    dtype: DType,
) -> FireResult<()> {
    if steps.is_empty() {
        return Err(FireError::InvalidArgument(
            "Cannot export empty FusedChain to ONNX".into(),
        ));
    }

    // Find index of the last compute step so it can write directly to `final_output`.
    let last_compute_idx = steps
        .iter()
        .rposition(|s| !matches!(s, FusedStep::LoadInput(_)));

    let mut current: Option<String> = None;
    for (idx, &step) in steps.iter().enumerate() {
        let is_last = last_compute_idx == Some(idx);
        match step {
            FusedStep::LoadInput(inp_idx) => {
                let &vid = inputs.get(inp_idx).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "FusedChain LoadInput({inp_idx}) out of bounds (inputs={})",
                        inputs.len()
                    ))
                })?;
                current = Some(val_names[vid].clone());
            }
            FusedStep::AddConst(c) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain AddConst before LoadInput".into())
                })?;
                let c_name = emitter.emit_scalar_const("fused_add_c", f64::from(c), dtype);
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_add")
                };
                let n = emitter.fresh_name("Add");
                emitter.emit_node("Add", &n, &[cur, &c_name], &[&out], &[]);
                current = Some(out);
            }
            FusedStep::MulConst(c) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain MulConst before LoadInput".into())
                })?;
                let c_name = emitter.emit_scalar_const("fused_mul_c", f64::from(c), dtype);
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_mul")
                };
                let n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &n, &[cur, &c_name], &[&out], &[]);
                current = Some(out);
            }
            FusedStep::Unary(uop) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain Unary before LoadInput".into())
                })?;
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_unary")
                };
                emitter.emit_unary(uop, cur, &out, dtype);
                current = Some(out);
            }
            FusedStep::BinaryWithInput(bop, inp_idx) => {
                let cur = current.as_deref().ok_or_else(|| {
                    FireError::InvalidArgument("FusedChain BinaryWithInput before LoadInput".into())
                })?;
                let &vid = inputs.get(inp_idx).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "FusedChain BinaryWithInput input index {inp_idx} out of bounds"
                    ))
                })?;
                let out = if is_last {
                    final_output.to_string()
                } else {
                    emitter.fresh_name("fused_bin")
                };
                let op_type = binary_op_to_onnx(bop);
                let n = emitter.fresh_name(op_type);
                emitter.emit_node(op_type, &n, &[cur, &val_names[vid]], &[&out], &[]);
                current = Some(out);
            }
        }
    }

    if last_compute_idx.is_none() {
        let cur = current
            .ok_or_else(|| FireError::InvalidArgument("FusedChain produced no SSA value".into()))?;
        let n = emitter.fresh_name("Identity");
        emitter.emit_node("Identity", &n, &[&cur], &[final_output], &[]);
    }
    Ok(())
}
