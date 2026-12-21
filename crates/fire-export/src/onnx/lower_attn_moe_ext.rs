use fire_compile::ir_wave14::{
    FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL, FLEX_SCORE_MOD_NOOP,
    FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP, FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};
use fire_compile::{IrGraph, IrNode, IrOp, SymDim};
use fire_types::{FireError, FireResult};

use super::proto_emit::{
    dtype_to_onnx_elem_type, emit_typed_scalar_const, encode_attr_float, encode_attr_int,
    encode_attr_ints, encode_attr_string, encode_attr_tensor, encode_raw_tensor_proto, OnnxEmitter,
    FIRE_ONNX_DOMAIN,
};

pub(super) fn lower_attn_moe_ext_op(
    emitter: &mut OnnxEmitter,
    graph: &IrGraph,
    node: &IrNode,
    val_names: &[String],
    node_syms: &[Vec<SymDim>],
    out_name: &str,
) -> FireResult<bool> {
    match &node.op {
        IrOp::Sdpa {
            q,
            k,
            v,
            is_causal,
            enable_gqa,
        } => {
            if !*is_causal && !*enable_gqa {
                let q_node = graph.node(*q).ok_or_else(|| {
                    FireError::InvalidArgument(format!("SDPA references invalid q ValueId {q}"))
                })?;
                let head_dim = q_node.shape.dims().last().copied().unwrap_or(1).max(1);
                let scale = 1.0f64 / (head_dim as f64).sqrt();

                let k_t = emitter.fresh_name("sdpa_kt");
                let t_n = emitter.fresh_name("Transpose");
                let perm_attr = encode_attr_ints("perm", &[0, 1, 3, 2]);
                emitter.emit_node("Transpose", &t_n, &[&val_names[*k]], &[&k_t], &[perm_attr]);

                let scores = emitter.fresh_name("sdpa_scores");
                let mm1_n = emitter.fresh_name("MatMul");
                emitter.emit_node("MatMul", &mm1_n, &[&val_names[*q], &k_t], &[&scores], &[]);

                let scale_c = emitter.emit_scalar_const("sdpa_scale", scale, node.dtype);
                let scaled = emitter.fresh_name("sdpa_scaled");
                let mul_n = emitter.fresh_name("Mul");
                emitter.emit_node("Mul", &mul_n, &[&scores, &scale_c], &[&scaled], &[]);

                let probs = emitter.fresh_name("sdpa_probs");
                let sm_n = emitter.fresh_name("Softmax");
                let sm_attr = encode_attr_int("axis", -1);
                emitter.emit_node("Softmax", &sm_n, &[&scaled], &[&probs], &[sm_attr]);

                let mm2_n = emitter.fresh_name("MatMul");
                emitter.emit_node(
                    "MatMul",
                    &mm2_n,
                    &[&probs, &val_names[*v]],
                    &[out_name],
                    &[],
                );
            } else {
                let n = emitter.fresh_name("ScaledDotProductAttention");
                let attrs = [
                    encode_attr_int("is_causal", i64::from(*is_causal)),
                    encode_attr_int("enable_gqa", i64::from(*enable_gqa)),
                ];
                emitter.emit_node(
                    "ScaledDotProductAttention",
                    &n,
                    &[&val_names[*q], &val_names[*k], &val_names[*v]],
                    &[out_name],
                    &attrs,
                );
            }
        }
        IrOp::GroupedMm { a, b, offs, bias } => {
            let mut inputs: Vec<&str> = vec![&val_names[*a], &val_names[*b]];
            match (offs, bias) {
                (Some(o), Some(bi)) => {
                    inputs.push(&val_names[*o]);
                    inputs.push(&val_names[*bi]);
                }
                (Some(o), None) => {
                    inputs.push(&val_names[*o]);
                }
                (None, Some(bi)) => {
                    inputs.push("");
                    inputs.push(&val_names[*bi]);
                }
                (None, None) => {}
            }
            let n = emitter.fresh_name("GroupedMm");
            emitter.emit_domain_node(FIRE_ONNX_DOMAIN, "GroupedMm", &n, &inputs, &[out_name], &[]);
        }

        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            offs,
            bias,
        } => {
            let mut inputs: Vec<&str> = vec![
                &val_names[*a],
                &val_names[*b],
                &val_names[*scale_a],
                &val_names[*scale_b],
            ];
            match (offs, bias) {
                (Some(o), Some(bi)) => {
                    inputs.push(&val_names[*o]);
                    inputs.push(&val_names[*bi]);
                }
                (Some(o), None) => {
                    inputs.push(&val_names[*o]);
                }
                (None, Some(bi)) => {
                    inputs.push("");
                    inputs.push(&val_names[*bi]);
                }
                (None, None) => {}
            }
            let n = emitter.fresh_name("ScaledGroupedMm");
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "ScaledGroupedMm",
                &n,
                &inputs,
                &[out_name],
                &[],
            );
        }

        IrOp::RoPE { x, cos, sin } => {
            let n = emitter.fresh_name("RoPE");
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "RoPE",
                &n,
                &[&val_names[*x], &val_names[*cos], &val_names[*sin]],
                &[out_name],
                &[],
            );
        }

        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            targets,
            ignore_index,
            label_smoothing,
        } => {
            let bias_str = bias.map_or("", |id| val_names[id].as_str());
            let mut attrs = vec![encode_attr_float(
                "label_smoothing",
                *label_smoothing as f32,
            )];
            if let Some(ig) = *ignore_index {
                attrs.push(encode_attr_int("ignore_index", ig));
            }
            let n = emitter.fresh_name("LinearCrossEntropy");
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "LinearCrossEntropy",
                &n,
                &[
                    &val_names[*hidden],
                    &val_names[*weight],
                    bias_str,
                    &val_names[*targets],
                ],
                &[out_name],
                &attrs,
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
            let mod_name: &[u8] = match *score_mod_code {
                FLEX_SCORE_MOD_NOOP => b"noop",
                FLEX_SCORE_MOD_CAUSAL => b"causal",
                FLEX_SCORE_MOD_SLIDING_WINDOW => b"sliding_window",
                FLEX_SCORE_MOD_ALIBI => b"alibi",
                FLEX_SCORE_MOD_SOFTCAP => b"softcap",
                FLEX_SCORE_MOD_SOFTCAP_CAUSAL => b"softcap_causal",
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unsupported FlexAttention score_mod_code {other} for ONNX export"
                    )));
                }
            };
            let attrs = [
                encode_attr_int("score_mod_code", i64::from(*score_mod_code)),
                encode_attr_string("score_mod", mod_name),
                encode_attr_float("param", *param as f32),
                encode_attr_int("window", *window as i64),
                encode_attr_int("enable_gqa", i64::from(*enable_gqa)),
            ];
            let n = emitter.fresh_name("FlexAttention");
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "FlexAttention",
                &n,
                &[&val_names[*q], &val_names[*k], &val_names[*v]],
                &[out_name],
                &attrs,
            );
        }
        IrOp::Cdist { x1, x2, p } => {
            let n = emitter.fresh_name("Cdist");
            let p_attr = encode_attr_float("p", *p as f32);
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "Cdist",
                &n,
                &[&val_names[*x1], &val_names[*x2]],
                &[out_name],
                &[p_attr],
            );
        }

        IrOp::Kron { a, b } => {
            let n = emitter.fresh_name("Kron");
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "Kron",
                &n,
                &[&val_names[*a], &val_names[*b]],
                &[out_name],
                &[],
            );
        }

        IrOp::Unfold {
            input,
            dim,
            size,
            step,
        } => {
            let n = emitter.fresh_name("Unfold");
            let attrs = [
                encode_attr_int("dim", *dim as i64),
                encode_attr_int("size", *size as i64),
                encode_attr_int("step", *step as i64),
            ];
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "Unfold",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &attrs,
            );
        }

        IrOp::Cumsum { input, dim } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("Cumsum references invalid ValueId {input}"))
            })?;
            if in_node.shape.rank() == 0 {
                let n = emitter.fresh_name("Identity");
                emitter.emit_node("Identity", &n, &[&val_names[*input]], &[out_name], &[]);
            } else {
                let axis_c = emitter.emit_i64_scalar_const("cumsum_axis", *dim as i64);
                let n = emitter.fresh_name("CumSum");
                let attrs = [
                    encode_attr_int("exclusive", 0),
                    encode_attr_int("reverse", 0),
                ];
                emitter.emit_node(
                    "CumSum",
                    &n,
                    &[&val_names[*input], &axis_c],
                    &[out_name],
                    &attrs,
                );
            }
        }

        IrOp::Topk {
            input,
            k,
            dim,
            largest,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("Topk references invalid ValueId {input}"))
            })?;
            if in_node.shape.rank() == 0 {
                match *k {
                    0 => {
                        let tensor_proto = encode_raw_tensor_proto(
                            out_name,
                            &[0],
                            dtype_to_onnx_elem_type(node.dtype),
                            &[],
                        );
                        let attr = encode_attr_tensor("value", &tensor_proto);
                        let n = emitter.fresh_name("Constant");
                        emitter.emit_node("Constant", &n, &[], &[out_name], &[attr]);
                    }
                    1 => {
                        let n = emitter.fresh_name("Identity");
                        emitter.emit_node("Identity", &n, &[&val_names[*input]], &[out_name], &[]);
                    }
                    other => {
                        return Err(FireError::OutOfBounds(format!(
                            "Topk k ({other}) out of range for 0-D scalar"
                        )));
                    }
                }
            } else {
                let k_c = emitter.emit_i64_1d_const("topk_k", &[*k as i64]);
                let idx_out = emitter.fresh_name("topk_indices");
                let n = emitter.fresh_name("TopK");
                let attrs = [
                    encode_attr_int("axis", *dim as i64),
                    encode_attr_int("largest", i64::from(*largest)),
                    encode_attr_int("sorted", 1),
                ];
                emitter.emit_node(
                    "TopK",
                    &n,
                    &[&val_names[*input], &k_c],
                    &[out_name, &idx_out],
                    &attrs,
                );
            }
        }

        IrOp::ScatterAdd {
            input,
            dim,
            index,
            src,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("ScatterAdd references invalid ValueId {input}"))
            })?;
            let idx_node = graph.node(*index).ok_or_else(|| {
                FireError::InvalidArgument(format!("ScatterAdd references invalid ValueId {index}"))
            })?;
            let src_node = graph.node(*src).ok_or_else(|| {
                FireError::InvalidArgument(format!("ScatterAdd references invalid ValueId {src}"))
            })?;
            let rank = in_node.shape.rank();
            if rank == 0 {
                let n = emitter.fresh_name("Add");
                emitter.emit_node(
                    "Add",
                    &n,
                    &[&val_names[*input], &val_names[*src]],
                    &[out_name],
                    &[],
                );
            } else {
                let shapes_match = idx_node.shape == src_node.shape
                    && match (node_syms.get(*index), node_syms.get(*src)) {
                        (Some(si), Some(ss)) => si == ss,
                        (None, None) => true,
                        _ => false,
                    };
                let updates_name = if shapes_match {
                    val_names[*src].clone()
                } else {
                    let idx_shape = emitter.fresh_name("sa_idx_shape");
                    let shape_n = emitter.fresh_name("Shape");
                    emitter.emit_node("Shape", &shape_n, &[&val_names[*index]], &[&idx_shape], &[]);
                    let zeros: Vec<i64> = vec![0; rank];
                    let axes: Vec<i64> = (0..rank as i64).collect();
                    let starts_c = emitter.emit_i64_1d_const("sa_slice_starts", &zeros);
                    let axes_c = emitter.emit_i64_1d_const("sa_slice_axes", &axes);
                    let sliced = emitter.fresh_name("sa_src_sliced");
                    let slice_n = emitter.fresh_name("Slice");
                    emitter.emit_node(
                        "Slice",
                        &slice_n,
                        &[&val_names[*src], &starts_c, &idx_shape, &axes_c],
                        &[&sliced],
                        &[],
                    );
                    sliced
                };
                let n = emitter.fresh_name("ScatterElements");
                let attrs = [
                    encode_attr_int("axis", *dim as i64),
                    encode_attr_string("reduction", b"add"),
                ];
                emitter.emit_node(
                    "ScatterElements",
                    &n,
                    &[&val_names[*input], &val_names[*index], &updates_name],
                    &[out_name],
                    &attrs,
                );
            }
        }

        IrOp::Triu { input, diagonal } => {
            let k_c = emitter.emit_i64_scalar_const("trilu_k", *diagonal as i64);
            let n = emitter.fresh_name("Trilu");
            let upper_attr = encode_attr_int("upper", 1);
            emitter.emit_node(
                "Trilu",
                &n,
                &[&val_names[*input], &k_c],
                &[out_name],
                &[upper_attr],
            );
        }

        IrOp::Tril { input, diagonal } => {
            let k_c = emitter.emit_i64_scalar_const("trilu_k", *diagonal as i64);
            let n = emitter.fresh_name("Trilu");
            let upper_attr = encode_attr_int("upper", 0);
            emitter.emit_node(
                "Trilu",
                &n,
                &[&val_names[*input], &k_c],
                &[out_name],
                &[upper_attr],
            );
        }

        IrOp::MaskedFill { input, mask, value } => {
            let fill_c = emit_typed_scalar_const(emitter, "masked_fill_val", *value, node.dtype);
            let n = emitter.fresh_name("Where");
            emitter.emit_node(
                "Where",
                &n,
                &[&val_names[*mask], &fill_c, &val_names[*input]],
                &[out_name],
                &[],
            );
        }

        IrOp::Roll {
            input,
            shifts,
            dims,
        } => {
            let shifts_i64: Vec<i64> = shifts.iter().map(|&s| s as i64).collect();
            let dims_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
            let n = emitter.fresh_name("Roll");
            let attrs = [
                encode_attr_ints("shifts", &shifts_i64),
                encode_attr_ints("dims", &dims_i64),
            ];
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "Roll",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &attrs,
            );
        }

        IrOp::Flip { input, dims } => {
            let dims_i64: Vec<i64> = dims.iter().map(|&d| d as i64).collect();
            let n = emitter.fresh_name("Flip");
            let attrs = [encode_attr_ints("dims", &dims_i64)];
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "Flip",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &attrs,
            );
        }

        IrOp::RepeatInterleave {
            input,
            repeats,
            dim,
        } => {
            let n = emitter.fresh_name("RepeatInterleave");
            let attrs = [
                encode_attr_int("repeats", *repeats as i64),
                encode_attr_int("dim", *dim as i64),
            ];
            emitter.emit_domain_node(
                FIRE_ONNX_DOMAIN,
                "RepeatInterleave",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &attrs,
            );
        }
        _ => return Ok(false),
    }
    Ok(true)
}
