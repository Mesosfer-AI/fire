use fire_compile::{IrGraph, IrNode, IrOp, IrPadMode, SymDim};
use fire_types::{FireError, FireResult};

use super::proto_emit::{
    cast_if_dtype_differs, dtype_to_onnx_elem_type, encode_attr_float, encode_attr_int,
    encode_attr_ints, encode_attr_string, OnnxEmitter, FIRE_ONNX_DOMAIN,
};

pub(super) fn lower_spatial_nn_op(
    emitter: &mut OnnxEmitter,
    graph: &IrGraph,
    node: &IrNode,
    val_names: &[String],
    node_syms: &[Vec<SymDim>],
    out_name: &str,
    opset_version: i64,
) -> FireResult<bool> {
    match &node.op {
        IrOp::LayerNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            let n = emitter.fresh_name("LayerNormalization");
            let attrs = [
                encode_attr_int("axis", -1),
                encode_attr_float("epsilon", *eps),
            ];
            emitter.emit_node(
                "LayerNormalization",
                &n,
                &[&val_names[*input], &val_names[*weight], &val_names[*bias]],
                &[out_name],
                &attrs,
            );
        }
        IrOp::RmsNorm { x, weight, eps } => {
            let n = emitter.fresh_name("SimplifiedLayerNormalization");
            let attrs = [
                encode_attr_int("axis", -1),
                encode_attr_float("epsilon", *eps),
            ];
            emitter.emit_node(
                "SimplifiedLayerNormalization",
                &n,
                &[&val_names[*x], &val_names[*weight]],
                &[out_name],
                &attrs,
            );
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
            let n = emitter.fresh_name("Conv");
            let attrs = [
                encode_attr_ints("strides", &[*stride as i64]),
                encode_attr_ints("pads", &[*padding as i64, *padding as i64]),
                encode_attr_ints("dilations", &[*dilation as i64]),
                encode_attr_int("group", *groups as i64),
            ];
            if let Some(b_id) = bias {
                emitter.emit_node(
                    "Conv",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                    &[out_name],
                    &attrs,
                );
            } else {
                emitter.emit_node(
                    "Conv",
                    &n,
                    &[&val_names[*input], &val_names[*weight]],
                    &[out_name],
                    &attrs,
                );
            }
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
            let n = emitter.fresh_name("Conv");
            let attrs = [
                encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                encode_attr_ints(
                    "pads",
                    &[
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[0] as i64,
                        padding[1] as i64,
                    ],
                ),
                encode_attr_ints("dilations", &[dilation[0] as i64, dilation[1] as i64]),
                encode_attr_int("group", *groups as i64),
            ];
            if let Some(b_id) = bias {
                emitter.emit_node(
                    "Conv",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                    &[out_name],
                    &attrs,
                );
            } else {
                emitter.emit_node(
                    "Conv",
                    &n,
                    &[&val_names[*input], &val_names[*weight]],
                    &[out_name],
                    &attrs,
                );
            }
        }
        IrOp::MaxPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            let n = emitter.fresh_name("MaxPool");
            let attrs = [
                encode_attr_ints(
                    "kernel_shape",
                    &[kernel_size[0] as i64, kernel_size[1] as i64],
                ),
                encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                encode_attr_ints(
                    "pads",
                    &[
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[0] as i64,
                        padding[1] as i64,
                    ],
                ),
            ];
            emitter.emit_node("MaxPool", &n, &[&val_names[*input]], &[out_name], &attrs);
        }
        IrOp::AvgPool2d {
            input,
            kernel_size,
            stride,
            padding,
        } => {
            let n = emitter.fresh_name("AveragePool");
            let attrs = [
                encode_attr_ints(
                    "kernel_shape",
                    &[kernel_size[0] as i64, kernel_size[1] as i64],
                ),
                encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                encode_attr_ints(
                    "pads",
                    &[
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[0] as i64,
                        padding[1] as i64,
                    ],
                ),
            ];
            emitter.emit_node(
                "AveragePool",
                &n,
                &[&val_names[*input]],
                &[out_name],
                &attrs,
            );
        }
        IrOp::AdaptiveAvgPool2d { input, output_size } => {
            if *output_size == [1, 1] {
                let n = emitter.fresh_name("GlobalAveragePool");
                emitter.emit_node(
                    "GlobalAveragePool",
                    &n,
                    &[&val_names[*input]],
                    &[out_name],
                    &[],
                );
            } else {
                let in_node = graph.node(*input).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "AdaptiveAvgPool2d references invalid ValueId {input}"
                    ))
                })?;
                let dims = in_node.shape.dims();
                let divisible = dims.len() == 4
                    && dims[2] > 0
                    && dims[3] > 0
                    && output_size[0] > 0
                    && output_size[1] > 0
                    && dims[2].is_multiple_of(output_size[0])
                    && dims[3].is_multiple_of(output_size[1]);
                if divisible {
                    let sh = (dims[2] / output_size[0]) as i64;
                    let sw = (dims[3] / output_size[1]) as i64;
                    let n = emitter.fresh_name("AveragePool");
                    let attrs = [
                        encode_attr_ints("kernel_shape", &[sh, sw]),
                        encode_attr_ints("strides", &[sh, sw]),
                    ];
                    emitter.emit_node(
                        "AveragePool",
                        &n,
                        &[&val_names[*input]],
                        &[out_name],
                        &attrs,
                    );
                } else {
                    return Err(FireError::UnknownOp(format!(
                        "ONNX opset 18 cannot represent non-divisible AdaptiveAvgPool2d from {dims:?} to {output_size:?}"
                    )));
                }
            }
        }
        IrOp::BatchNorm2d {
            input,
            weight,
            bias,
            running_mean,
            running_var,
            training: _,
            momentum,
            eps,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "BatchNorm2d references invalid ValueId {input}"
                ))
            })?;
            let channels = in_node.shape.dims().get(1).copied().unwrap_or(1);
            let scale_name = match weight {
                Some(id) => val_names[*id].clone(),
                None => emitter.emit_1d_fill_const("bn_scale", channels, 1.0, node.dtype),
            };
            let bias_name = match bias {
                Some(id) => val_names[*id].clone(),
                None => emitter.emit_1d_fill_const("bn_bias", channels, 0.0, node.dtype),
            };
            let mean_name = match running_mean {
                Some(id) => val_names[*id].clone(),
                None => emitter.emit_1d_fill_const("bn_mean", channels, 0.0, node.dtype),
            };
            let var_name = match running_var {
                Some(id) => val_names[*id].clone(),
                None => emitter.emit_1d_fill_const("bn_var", channels, 1.0, node.dtype),
            };
            let n = emitter.fresh_name("BatchNormalization");
            let attrs = [
                encode_attr_float("epsilon", *eps),
                encode_attr_float("momentum", 1.0 - *momentum),
            ];
            emitter.emit_node(
                "BatchNormalization",
                &n,
                &[
                    &val_names[*input],
                    &scale_name,
                    &bias_name,
                    &mean_name,
                    &var_name,
                ],
                &[out_name],
                &attrs,
            );
        }
        IrOp::GroupNorm {
            input,
            weight,
            bias,
            num_groups,
            eps,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("GroupNorm references invalid ValueId {input}"))
            })?;
            let rank = in_node.shape.rank();
            if rank < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "GroupNorm expects rank >= 2 input [N, C, ...], got {}",
                    in_node.shape
                )));
            }
            // ONNX Opset 18 GroupNormalization requires scale and bias of shape [num_groups].
            // Apply per-channel affine weight/bias [C] afterwards via Reshape([1, -1, 1, ...]) + Mul/Add.
            let gn_scale = emitter.emit_1d_fill_const("gn_scale", *num_groups, 1.0, node.dtype);
            let gn_bias = emitter.emit_1d_fill_const("gn_bias", *num_groups, 0.0, node.dtype);
            let has_affine = weight.is_some() || bias.is_some();
            let mut cur = if has_affine {
                emitter.fresh_name("gn_norm")
            } else {
                out_name.to_string()
            };
            let n = emitter.fresh_name("GroupNormalization");
            let attrs = [
                encode_attr_float("epsilon", *eps),
                encode_attr_int("num_groups", *num_groups as i64),
            ];
            emitter.emit_node(
                "GroupNormalization",
                &n,
                &[&val_names[*input], &gn_scale, &gn_bias],
                &[&cur],
                &attrs,
            );
            if has_affine {
                let mut affine_shape = vec![1i64; rank];
                affine_shape[1] = -1;
                let shape_const = emitter.emit_i64_1d_const("gn_affine_shape", &affine_shape);
                if let Some(w_id) = weight {
                    let w_node = graph.node(*w_id).ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "GroupNorm references invalid weight ValueId {w_id}"
                        ))
                    })?;
                    let w_src = if w_node.dtype == node.dtype {
                        val_names[*w_id].clone()
                    } else {
                        let cast_out = emitter.fresh_name("gn_w_cast");
                        let cast_n = emitter.fresh_name("Cast");
                        let to_attr =
                            encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(node.dtype)));
                        emitter.emit_node(
                            "Cast",
                            &cast_n,
                            &[&val_names[*w_id]],
                            &[&cast_out],
                            &[to_attr],
                        );
                        cast_out
                    };
                    let w_reshaped = emitter.fresh_name("gn_w_reshaped");
                    let r_n = emitter.fresh_name("Reshape");
                    emitter.emit_node(
                        "Reshape",
                        &r_n,
                        &[&w_src, &shape_const],
                        &[&w_reshaped],
                        &[],
                    );
                    let mul_out = if bias.is_some() {
                        emitter.fresh_name("gn_scaled")
                    } else {
                        out_name.to_string()
                    };
                    let mul_n = emitter.fresh_name("Mul");
                    emitter.emit_node("Mul", &mul_n, &[&cur, &w_reshaped], &[&mul_out], &[]);
                    cur = mul_out;
                }
                if let Some(b_id) = bias {
                    let b_node = graph.node(*b_id).ok_or_else(|| {
                        FireError::InvalidArgument(format!(
                            "GroupNorm references invalid bias ValueId {b_id}"
                        ))
                    })?;
                    let b_src = if b_node.dtype == node.dtype {
                        val_names[*b_id].clone()
                    } else {
                        let cast_out = emitter.fresh_name("gn_b_cast");
                        let cast_n = emitter.fresh_name("Cast");
                        let to_attr =
                            encode_attr_int("to", i64::from(dtype_to_onnx_elem_type(node.dtype)));
                        emitter.emit_node(
                            "Cast",
                            &cast_n,
                            &[&val_names[*b_id]],
                            &[&cast_out],
                            &[to_attr],
                        );
                        cast_out
                    };
                    let b_reshaped = emitter.fresh_name("gn_b_reshaped");
                    let r_n = emitter.fresh_name("Reshape");
                    emitter.emit_node(
                        "Reshape",
                        &r_n,
                        &[&b_src, &shape_const],
                        &[&b_reshaped],
                        &[],
                    );
                    let add_n = emitter.fresh_name("Add");
                    emitter.emit_node("Add", &add_n, &[&cur, &b_reshaped], &[out_name], &[]);
                }
            }
        }
        IrOp::Pad {
            input,
            pad,
            mode,
            value,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("Pad references invalid ValueId {input}"))
            })?;
            let rank = in_node.shape.rank();
            let num_pairs = pad.len() / 2;
            let non_circular_mode: Option<&[u8]> = match mode {
                IrPadMode::Constant => Some(b"constant"),
                IrPadMode::Reflect => Some(b"reflect"),
                IrPadMode::Replicate => Some(b"edge"),
                IrPadMode::Circular => None,
            };
            if let Some(mode_bytes) = non_circular_mode {
                let mut onnx_pads = vec![0i64; rank.saturating_mul(2)];
                for pair_idx in 0..num_pairs {
                    if pair_idx >= rank {
                        break;
                    }
                    let axis = rank - 1 - pair_idx;
                    onnx_pads[axis] = pad[2 * pair_idx] as i64;
                    onnx_pads[rank + axis] = pad[2 * pair_idx + 1] as i64;
                }
                let pads_const = emitter.emit_i64_1d_const("pad_spec", &onnx_pads);
                let mode_attr = encode_attr_string("mode", mode_bytes);
                let n = emitter.fresh_name("Pad");
                if *mode == IrPadMode::Constant {
                    let val_const = emitter.emit_scalar_const("pad_val", *value, node.dtype);
                    emitter.emit_node(
                        "Pad",
                        &n,
                        &[&val_names[*input], &pads_const, &val_const],
                        &[out_name],
                        &[mode_attr],
                    );
                } else {
                    emitter.emit_node(
                        "Pad",
                        &n,
                        &[&val_names[*input], &pads_const],
                        &[out_name],
                        &[mode_attr],
                    );
                }
            } else {
                // ONNX Pad mode="wrap" requires opset 19+; lower via opset-18 Slice + Concat.
                let mut active_axes = Vec::new();
                for pair_idx in 0..num_pairs {
                    if pair_idx >= rank {
                        break;
                    }
                    let axis = (rank - 1 - pair_idx) as i64;
                    let left = pad[2 * pair_idx] as i64;
                    let right = pad[2 * pair_idx + 1] as i64;
                    if left != 0 || right != 0 {
                        active_axes.push((axis, left, right));
                    }
                }
                if active_axes.is_empty() {
                    let id_n = emitter.fresh_name("Identity");
                    emitter.emit_node("Identity", &id_n, &[&val_names[*input]], &[out_name], &[]);
                } else {
                    let mut cur = val_names[*input].clone();
                    for (idx, &(axis, left, right)) in active_axes.iter().enumerate() {
                        let is_last = idx + 1 == active_axes.len();
                        let step_out = if is_last {
                            out_name.to_string()
                        } else {
                            emitter.fresh_name("circ_pad")
                        };
                        let axes_c = emitter.emit_i64_1d_const("circ_axes", &[axis]);
                        let mut parts: Vec<String> = Vec::with_capacity(3);
                        if left > 0 {
                            let starts_c = emitter.emit_i64_1d_const("circ_l_starts", &[-left]);
                            let ends_c = emitter.emit_i64_1d_const("circ_l_ends", &[i64::MAX]);
                            let l_out = emitter.fresh_name("circ_left");
                            let s_n = emitter.fresh_name("Slice");
                            emitter.emit_node(
                                "Slice",
                                &s_n,
                                &[&cur, &starts_c, &ends_c, &axes_c],
                                &[&l_out],
                                &[],
                            );
                            parts.push(l_out);
                        }
                        if left < 0 || right < 0 {
                            let crop_l = (-left).max(0);
                            let crop_r = (-right).max(0);
                            let end = if crop_r > 0 { -crop_r } else { i64::MAX };
                            let starts_c = emitter.emit_i64_1d_const("circ_crop_starts", &[crop_l]);
                            let ends_c = emitter.emit_i64_1d_const("circ_crop_ends", &[end]);
                            let s_n = emitter.fresh_name("Slice");
                            if left <= 0 && right <= 0 {
                                emitter.emit_node(
                                    "Slice",
                                    &s_n,
                                    &[&cur, &starts_c, &ends_c, &axes_c],
                                    &[&step_out],
                                    &[],
                                );
                                cur = step_out;
                                continue;
                            }
                            let mid_out = emitter.fresh_name("circ_mid");
                            emitter.emit_node(
                                "Slice",
                                &s_n,
                                &[&cur, &starts_c, &ends_c, &axes_c],
                                &[&mid_out],
                                &[],
                            );
                            parts.push(mid_out);
                        } else {
                            parts.push(cur.clone());
                        }
                        if right > 0 {
                            let starts_c = emitter.emit_i64_1d_const("circ_r_starts", &[0]);
                            let ends_c = emitter.emit_i64_1d_const("circ_r_ends", &[right]);
                            let r_out = emitter.fresh_name("circ_right");
                            let s_n = emitter.fresh_name("Slice");
                            emitter.emit_node(
                                "Slice",
                                &s_n,
                                &[&cur, &starts_c, &ends_c, &axes_c],
                                &[&r_out],
                                &[],
                            );
                            parts.push(r_out);
                        }
                        let part_refs: Vec<&str> = parts.iter().map(String::as_str).collect();
                        let concat_n = emitter.fresh_name("Concat");
                        let axis_attr = encode_attr_int("axis", axis);
                        emitter.emit_node(
                            "Concat",
                            &concat_n,
                            &part_refs,
                            &[&step_out],
                            &[axis_attr],
                        );
                        cur = step_out;
                    }
                }
            }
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
            let n = emitter.fresh_name("Conv");
            let attrs = [
                encode_attr_ints(
                    "strides",
                    &[stride[0] as i64, stride[1] as i64, stride[2] as i64],
                ),
                encode_attr_ints(
                    "pads",
                    &[
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[2] as i64,
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[2] as i64,
                    ],
                ),
                encode_attr_ints(
                    "dilations",
                    &[dilation[0] as i64, dilation[1] as i64, dilation[2] as i64],
                ),
                encode_attr_int("group", *groups as i64),
            ];
            if let Some(b_id) = bias {
                emitter.emit_node(
                    "Conv",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                    &[out_name],
                    &attrs,
                );
            } else {
                emitter.emit_node(
                    "Conv",
                    &n,
                    &[&val_names[*input], &val_names[*weight]],
                    &[out_name],
                    &attrs,
                );
            }
        }
        IrOp::Interpolate {
            input,
            out_h,
            out_w,
            mode,
            align_corners,
        } => {
            let mode_bytes: &[u8] = match *mode {
                0 => b"nearest",
                1 => b"linear",
                2 => b"cubic",
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unsupported Interpolate mode {other} for ONNX export"
                    )));
                }
            };
            let coord_mode: &[u8] = if *mode == 0 {
                b"asymmetric"
            } else if *align_corners {
                b"align_corners"
            } else {
                b"half_pixel"
            };
            let mut attrs = vec![
                encode_attr_string("mode", mode_bytes),
                encode_attr_string("coordinate_transformation_mode", coord_mode),
            ];
            if *mode == 0 {
                attrs.push(encode_attr_string("nearest_mode", b"floor"));
            }
            let shape_val = emitter.fresh_name("interp_in_shape");
            let shape_n = emitter.fresh_name("Shape");
            emitter.emit_node("Shape", &shape_n, &[&val_names[*input]], &[&shape_val], &[]);
            let starts_c = emitter.emit_i64_1d_const("interp_nc_starts", &[0]);
            let ends_c = emitter.emit_i64_1d_const("interp_nc_ends", &[2]);
            let axes_c = emitter.emit_i64_1d_const("interp_nc_axes", &[0]);
            let nc_val = emitter.fresh_name("interp_nc");
            let slice_n = emitter.fresh_name("Slice");
            emitter.emit_node(
                "Slice",
                &slice_n,
                &[&shape_val, &starts_c, &ends_c, &axes_c],
                &[&nc_val],
                &[],
            );
            let hw_c = emitter.emit_i64_1d_const("interp_hw", &[*out_h as i64, *out_w as i64]);
            let sizes_val = emitter.fresh_name("interp_sizes");
            let concat_n = emitter.fresh_name("Concat");
            let axis0 = encode_attr_int("axis", 0);
            emitter.emit_node(
                "Concat",
                &concat_n,
                &[&nc_val, &hw_c],
                &[&sizes_val],
                &[axis0],
            );
            let resize_n = emitter.fresh_name("Resize");
            emitter.emit_node(
                "Resize",
                &resize_n,
                &[&val_names[*input], "", "", &sizes_val],
                &[out_name],
                &attrs,
            );
        }
        IrOp::GridSample {
            input,
            grid,
            mode,
            padding_mode,
            align_corners,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!("GridSample references invalid ValueId {input}"))
            })?;
            if in_node.shape.rank() == 5 && opset_version < 20 {
                return Err(FireError::UnknownOp(
                    "ONNX opset < 20 GridSample only supports 4D inputs; export with opset_version >= 20 for 5D GridSample".into(),
                ));
            }
            let mode_bytes: &[u8] = if opset_version >= 20 {
                match *mode {
                    0 => b"linear",
                    1 => b"nearest",
                    2 => b"cubic",
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unsupported GridSample mode {other} for ONNX export"
                        )));
                    }
                }
            } else {
                match *mode {
                    0 => b"bilinear",
                    1 => b"nearest",
                    2 => b"bicubic",
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "Unsupported GridSample mode {other} for ONNX export"
                        )));
                    }
                }
            };
            let pad_bytes: &[u8] = match *padding_mode {
                0 => b"zeros",
                1 => b"border",
                2 => b"reflection",
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unsupported GridSample padding_mode {other} for ONNX export"
                    )));
                }
            };
            let attrs = [
                encode_attr_string("mode", mode_bytes),
                encode_attr_string("padding_mode", pad_bytes),
                encode_attr_int("align_corners", i64::from(*align_corners)),
            ];
            let n = emitter.fresh_name("GridSample");
            emitter.emit_node(
                "GridSample",
                &n,
                &[&val_names[*input], &val_names[*grid]],
                &[out_name],
                &attrs,
            );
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
            let n = emitter.fresh_name("ConvTranspose");
            let attrs = [
                encode_attr_ints("strides", &[*stride as i64]),
                encode_attr_ints("pads", &[*padding as i64, *padding as i64]),
                encode_attr_ints("output_padding", &[*output_padding as i64]),
                encode_attr_ints("dilations", &[*dilation as i64]),
                encode_attr_int("group", *groups as i64),
            ];
            if let Some(b_id) = bias {
                emitter.emit_node(
                    "ConvTranspose",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                    &[out_name],
                    &attrs,
                );
            } else {
                emitter.emit_node(
                    "ConvTranspose",
                    &n,
                    &[&val_names[*input], &val_names[*weight]],
                    &[out_name],
                    &attrs,
                );
            }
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
            let n = emitter.fresh_name("ConvTranspose");
            let attrs = [
                encode_attr_ints("strides", &[stride[0] as i64, stride[1] as i64]),
                encode_attr_ints(
                    "pads",
                    &[
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[0] as i64,
                        padding[1] as i64,
                    ],
                ),
                encode_attr_ints(
                    "output_padding",
                    &[output_padding[0] as i64, output_padding[1] as i64],
                ),
                encode_attr_ints("dilations", &[dilation[0] as i64, dilation[1] as i64]),
                encode_attr_int("group", *groups as i64),
            ];
            if let Some(b_id) = bias {
                emitter.emit_node(
                    "ConvTranspose",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                    &[out_name],
                    &attrs,
                );
            } else {
                emitter.emit_node(
                    "ConvTranspose",
                    &n,
                    &[&val_names[*input], &val_names[*weight]],
                    &[out_name],
                    &attrs,
                );
            }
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
            let n = emitter.fresh_name("ConvTranspose");
            let attrs = [
                encode_attr_ints(
                    "strides",
                    &[stride[0] as i64, stride[1] as i64, stride[2] as i64],
                ),
                encode_attr_ints(
                    "pads",
                    &[
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[2] as i64,
                        padding[0] as i64,
                        padding[1] as i64,
                        padding[2] as i64,
                    ],
                ),
                encode_attr_ints(
                    "output_padding",
                    &[
                        output_padding[0] as i64,
                        output_padding[1] as i64,
                        output_padding[2] as i64,
                    ],
                ),
                encode_attr_ints(
                    "dilations",
                    &[dilation[0] as i64, dilation[1] as i64, dilation[2] as i64],
                ),
                encode_attr_int("group", *groups as i64),
            ];
            if let Some(b_id) = bias {
                emitter.emit_node(
                    "ConvTranspose",
                    &n,
                    &[&val_names[*input], &val_names[*weight], &val_names[*b_id]],
                    &[out_name],
                    &attrs,
                );
            } else {
                emitter.emit_node(
                    "ConvTranspose",
                    &n,
                    &[&val_names[*input], &val_names[*weight]],
                    &[out_name],
                    &attrs,
                );
            }
        }

        IrOp::InstanceNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "InstanceNorm references invalid ValueId {input}"
                ))
            })?;
            let channels = in_node.shape.dims().get(1).copied().unwrap_or(1);
            let scale_name = match weight {
                Some(w_id) => cast_if_dtype_differs(
                    emitter,
                    graph,
                    *w_id,
                    val_names,
                    node.dtype,
                    "in_w_cast",
                    "InstanceNorm",
                )?,
                None => emitter.emit_1d_fill_const("in_scale", channels, 1.0, node.dtype),
            };
            let bias_name = match bias {
                Some(b_id) => cast_if_dtype_differs(
                    emitter,
                    graph,
                    *b_id,
                    val_names,
                    node.dtype,
                    "in_b_cast",
                    "InstanceNorm",
                )?,
                None => emitter.emit_1d_fill_const("in_bias", channels, 0.0, node.dtype),
            };
            let n = emitter.fresh_name("InstanceNormalization");
            let eps_attr = encode_attr_float("epsilon", *eps);
            emitter.emit_node(
                "InstanceNormalization",
                &n,
                &[&val_names[*input], &scale_name, &bias_name],
                &[out_name],
                &[eps_attr],
            );
        }

        IrOp::AdaptiveMaxPool2d { input, output_size } => {
            let in_node = graph.node(*input).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "AdaptiveMaxPool2d references invalid ValueId {input}"
                ))
            })?;
            let dims = in_node.shape.dims();
            if *output_size == [1, 1] && dims.len() == 4 {
                let n = emitter.fresh_name("GlobalMaxPool");
                emitter.emit_node("GlobalMaxPool", &n, &[&val_names[*input]], &[out_name], &[]);
            } else if *output_size == [1, 1] && dims.len() == 3 {
                // ONNX GlobalMaxPool requires NCHW (4D for 2D spatial); wrap 3D [C, H, W]
                // with Unsqueeze(axis=0) -> GlobalMaxPool -> Squeeze(axis=0).
                let axis0 = emitter.emit_i64_1d_const("amp_axis0", &[0]);
                let unsq_out = emitter.fresh_name("amp_unsq");
                let unsq_n = emitter.fresh_name("Unsqueeze");
                emitter.emit_node(
                    "Unsqueeze",
                    &unsq_n,
                    &[&val_names[*input], &axis0],
                    &[&unsq_out],
                    &[],
                );
                let gmp_out = emitter.fresh_name("amp_gmp");
                let gmp_n = emitter.fresh_name("GlobalMaxPool");
                emitter.emit_node("GlobalMaxPool", &gmp_n, &[&unsq_out], &[&gmp_out], &[]);
                let sq_n = emitter.fresh_name("Squeeze");
                emitter.emit_node("Squeeze", &sq_n, &[&gmp_out, &axis0], &[out_name], &[]);
            } else {
                let spatial_static = matches!(
                    node_syms.get(*input).map(Vec::as_slice),
                    Some([_, _, SymDim::Static(_), SymDim::Static(_)])
                );
                let divisible = dims.len() == 4
                    && spatial_static
                    && dims[2] > 0
                    && dims[3] > 0
                    && output_size[0] > 0
                    && output_size[1] > 0
                    && dims[2].is_multiple_of(output_size[0])
                    && dims[3].is_multiple_of(output_size[1]);
                if divisible {
                    let sh = (dims[2] / output_size[0]) as i64;
                    let sw = (dims[3] / output_size[1]) as i64;
                    let n = emitter.fresh_name("MaxPool");
                    let attrs = [
                        encode_attr_ints("kernel_shape", &[sh, sw]),
                        encode_attr_ints("strides", &[sh, sw]),
                    ];
                    emitter.emit_node("MaxPool", &n, &[&val_names[*input]], &[out_name], &attrs);
                } else {
                    let n = emitter.fresh_name("AdaptiveMaxPool2d");
                    let attrs = [encode_attr_ints(
                        "output_size",
                        &[output_size[0] as i64, output_size[1] as i64],
                    )];
                    emitter.emit_domain_node(
                        FIRE_ONNX_DOMAIN,
                        "AdaptiveMaxPool2d",
                        &n,
                        &[&val_names[*input]],
                        &[out_name],
                        &attrs,
                    );
                }
            }
        }

        IrOp::AffineGrid {
            theta,
            size,
            align_corners,
        } => {
            let size_i64: Vec<i64> = size.iter().map(|&d| d as i64).collect();
            let ac_attr = encode_attr_int("align_corners", i64::from(*align_corners));
            let n = emitter.fresh_name("AffineGrid");
            if opset_version >= 20 {
                // Standard ONNX Opset-20 AffineGrid(theta, size, align_corners=0|1).
                // Construct `size` dynamically from runtime batch `Shape(theta)[0..1]` + `size[1..]`.
                let size_val = if size_i64.len() > 1 {
                    let shape_val = emitter.fresh_name("ag_theta_shape");
                    let shape_n = emitter.fresh_name("Shape");
                    emitter.emit_node("Shape", &shape_n, &[&val_names[*theta]], &[&shape_val], &[]);
                    let starts_c = emitter.emit_i64_1d_const("ag_n_starts", &[0]);
                    let ends_c = emitter.emit_i64_1d_const("ag_n_ends", &[1]);
                    let axes_c = emitter.emit_i64_1d_const("ag_n_axes", &[0]);
                    let batch_val = emitter.fresh_name("ag_batch");
                    let slice_n = emitter.fresh_name("Slice");
                    emitter.emit_node(
                        "Slice",
                        &slice_n,
                        &[&shape_val, &starts_c, &ends_c, &axes_c],
                        &[&batch_val],
                        &[],
                    );
                    let tail_c = emitter.emit_i64_1d_const("ag_size_tail", &size_i64[1..]);
                    let sizes_val = emitter.fresh_name("affine_grid_size");
                    let concat_n = emitter.fresh_name("Concat");
                    let axis0 = encode_attr_int("axis", 0);
                    emitter.emit_node(
                        "Concat",
                        &concat_n,
                        &[&batch_val, &tail_c],
                        &[&sizes_val],
                        &[axis0],
                    );
                    sizes_val
                } else {
                    emitter.emit_i64_1d_const("affine_grid_size", &size_i64)
                };
                emitter.emit_node(
                    "AffineGrid",
                    &n,
                    &[&val_names[*theta], &size_val],
                    &[out_name],
                    &[ac_attr],
                );
            } else {
                // Opset < 20 uses custom `ai.fire::AffineGrid`.
                let size_attr = encode_attr_ints("size", &size_i64);
                emitter.emit_domain_node(
                    FIRE_ONNX_DOMAIN,
                    "AffineGrid",
                    &n,
                    &[&val_names[*theta]],
                    &[out_name],
                    &[size_attr, ac_attr],
                );
            }
        }
        _ => return Ok(false),
    }
    Ok(true)
}
