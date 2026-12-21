//! Wave 12 IR graph builder helpers for compiled surface parity ops.

use fire_compile::{GraphBuilder, ValueId};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};
use serde_json::Value;

use super::super::{opt_bool, opt_f64, opt_isize, opt_some_isize, req_field, req_isize};
use super::{
    opt_str, parse_nonneg_usize, parse_positive_shape, validate_dim, validate_insertion_dim,
};

fn parse_usize_dims_param(params: &Value, key: &str, rank: usize) -> FireResult<Vec<usize>> {
    let arr = req_field(params, key)?.as_array().ok_or_else(|| {
        FireError::InvalidArgument(format!("Compile param '{key}' must be an integer list"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let d = item.as_i64().ok_or_else(|| {
            FireError::InvalidArgument(format!("Compile param '{key}' entries must be integers"))
        })?;
        let d_isize = isize::try_from(d).map_err(|_| {
            FireError::InvalidArgument(format!("Compile param '{key}' entry out of range"))
        })?;
        out.push(validate_dim(d_isize, rank)?);
    }
    Ok(out)
}

fn require_compile_inputs(graph: &str, inputs: &[Tensor], min_count: usize) -> FireResult<()> {
    if inputs.len() < min_count {
        return Err(FireError::InvalidArgument(format!(
            "Compile graph '{graph}' requires at least {min_count} inputs, got {}",
            inputs.len()
        )));
    }
    Ok(())
}

/// Emits the forward Wave 12 IR nodes for `graph` into `gb` given positional `input_ids`.
pub(super) fn emit_compile_graph_body(
    gb: &mut GraphBuilder,
    graph: &str,
    inputs: &[Tensor],
    input_ids: &[ValueId],
    params: &Value,
) -> FireResult<ValueId> {
    match graph {
        "permute" => {
            require_compile_inputs(graph, inputs, 1)?;
            let x = &inputs[0];
            let arr = req_field(params, "dims")?
                .as_array()
                .ok_or_else(|| FireError::InvalidArgument("permute requires 'dims' list".into()))?;
            if arr.len() != x.rank() {
                return Err(FireError::InvalidArgument(format!(
                    "permute dims length {} != ndim {}",
                    arr.len(),
                    x.rank()
                )));
            }
            let dims = parse_usize_dims_param(params, "dims", x.rank())?;
            gb.permute(input_ids[0], dims)
        }

        "slice" => {
            require_compile_inputs(graph, inputs, 1)?;
            let x = &inputs[0];
            let dim = validate_dim(req_isize(params, "dim")?, x.rank())?;
            let dim_len = x.dims()[dim] as isize;
            let raw_start = req_isize(params, "start")?;
            let raw_end = req_isize(params, "end")?;
            let step = opt_isize(params, "step", 1)?;
            if step <= 0 {
                return Err(FireError::InvalidArgument("slice step must be > 0".into()));
            }
            let norm = |raw: isize| -> usize {
                let shifted = if raw < 0 { raw + dim_len } else { raw };
                shifted.clamp(0, dim_len) as usize
            };
            gb.slice(
                input_ids[0],
                dim,
                norm(raw_start),
                norm(raw_end),
                step as usize,
            )
        }

        "select" => {
            require_compile_inputs(graph, inputs, 1)?;
            let x = &inputs[0];
            let dim = validate_dim(req_isize(params, "dim")?, x.rank())?;
            let dim_len = x.dims()[dim] as isize;
            let raw_idx = req_isize(params, "index")?;
            let resolved = if raw_idx < 0 {
                raw_idx + dim_len
            } else {
                raw_idx
            };
            if resolved < 0 || resolved >= dim_len {
                return Err(FireError::OutOfBounds(format!(
                    "select index {raw_idx} out of bounds for dim {dim} of size {dim_len}"
                )));
            }
            gb.select(input_ids[0], dim, resolved as usize)
        }

        "unsqueeze" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_insertion_dim(req_isize(params, "dim")?, inputs[0].rank())?;
            gb.unsqueeze(input_ids[0], dim)
        }

        "squeeze" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim_opt = match opt_some_isize(params, "dim")? {
                Some(d) => Some(validate_dim(d, inputs[0].rank())?),
                None => None,
            };
            gb.squeeze(input_ids[0], dim_opt)
        }

        "cat" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_dim(opt_isize(params, "dim", 0)?, inputs[0].rank())?;
            gb.cat(input_ids.to_vec(), dim)
        }

        "stack" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_insertion_dim(opt_isize(params, "dim", 0)?, inputs[0].rank())?;
            gb.stack(input_ids.to_vec(), dim)
        }

        "log_softmax" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dim = validate_dim(opt_isize(params, "dim", -1)?, inputs[0].rank())?;
            gb.log_softmax(input_ids[0], dim)
        }

        "logsumexp" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dims = parse_usize_dims_param(params, "dims", inputs[0].rank())?;
            let keepdim = opt_bool(params, "keepdim", false)?;
            gb.logsumexp(input_ids[0], dims, keepdim)
        }

        "amax" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dims = parse_usize_dims_param(params, "dims", inputs[0].rank())?;
            let keepdim = opt_bool(params, "keepdim", false)?;
            gb.amax(input_ids[0], dims, keepdim)
        }

        "amin" => {
            require_compile_inputs(graph, inputs, 1)?;
            let dims = parse_usize_dims_param(params, "dims", inputs[0].rank())?;
            let keepdim = opt_bool(params, "keepdim", false)?;
            gb.amin(input_ids[0], dims, keepdim)
        }

        "conv3d" => {
            require_compile_inputs(graph, inputs, 2)?;
            let bias_id = if input_ids.len() > 2 {
                Some(input_ids[2])
            } else {
                None
            };
            let stride = parse_nonneg_usize(opt_isize(params, "stride", 1)?, "stride")?;
            let padding = parse_nonneg_usize(opt_isize(params, "padding", 0)?, "padding")?;
            gb.conv3d(
                input_ids[0],
                input_ids[1],
                bias_id,
                [stride; 3],
                [padding; 3],
                [1; 3],
                1,
            )
        }

        "interpolate" => {
            require_compile_inputs(graph, inputs, 1)?;
            let size = parse_positive_shape(req_field(params, "size")?)?;
            if size.len() != 2 {
                return Err(FireError::InvalidArgument(
                    "interpolate size must be [out_h, out_w]".into(),
                ));
            }
            let mode_str = opt_str(params, "mode", "bilinear")?;
            let mode_u8: u8 = match mode_str {
                "nearest" => 0,
                "bilinear" => 1,
                "bicubic" => 2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown interpolate mode '{other}'"
                    )));
                }
            };
            let align_corners = if mode_u8 == 0 {
                false
            } else {
                opt_bool(params, "align_corners", false)?
            };
            gb.interpolate(input_ids[0], size[0], size[1], mode_u8, align_corners)
        }

        "grid_sample" => {
            require_compile_inputs(graph, inputs, 2)?;
            let mode_u8: u8 = match opt_str(params, "mode", "bilinear")? {
                "bilinear" => 0,
                "nearest" => 1,
                "bicubic" => 2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown grid_sample mode '{other}'"
                    )));
                }
            };
            let pad_u8: u8 = match opt_str(params, "padding_mode", "zeros")? {
                "zeros" => 0,
                "border" => 1,
                "reflection" => 2,
                other => {
                    return Err(FireError::InvalidArgument(format!(
                        "Unknown grid_sample padding_mode '{other}'"
                    )));
                }
            };
            let align_corners = opt_bool(params, "align_corners", false)?;
            gb.grid_sample(input_ids[0], input_ids[1], mode_u8, pad_u8, align_corners)
        }

        "addcmul" => {
            require_compile_inputs(graph, inputs, 3)?;
            let val = opt_f64(params, "value", 1.0)?;
            gb.addcmul(input_ids[0], input_ids[1], input_ids[2], val)
        }

        // Composed multi-op Wave 12 graphs
        "comp_permute_cat_lse_addcmul" => {
            require_compile_inputs(graph, inputs, 4)?;
            let val = opt_f64(params, "value", 0.5)?;
            let a_p = gb.permute(input_ids[0], vec![0, 2, 1])?;
            let cat_ab = gb.cat(vec![a_p, input_ids[1]], 1)?;
            let lse = gb.logsumexp(cat_ab, vec![2], true)?;
            gb.addcmul(input_ids[2], lse, input_ids[3], val)
        }

        "comp_conv3d_amax" => {
            require_compile_inputs(graph, inputs, 3)?;
            let y = gb.conv3d(
                input_ids[0],
                input_ids[1],
                Some(input_ids[2]),
                [1; 3],
                [0; 3],
                [1; 3],
                1,
            )?;
            gb.amax(y, vec![2, 3], false)
        }

        "comp_interpolate_grid_sample" => {
            require_compile_inputs(graph, inputs, 2)?;
            let up = gb.interpolate(input_ids[0], 4, 4, 1, false)?;
            gb.grid_sample(up, input_ids[1], 0, 0, false)
        }

        "comp_stack_log_softmax_amin" => {
            require_compile_inputs(graph, inputs, 2)?;
            let st = gb.stack(vec![input_ids[0], input_ids[1]], 1)?;
            let st_rank = inputs[0].rank() + 1;
            let ls = gb.log_softmax(st, st_rank - 1)?;
            gb.amin(ls, vec![1], false)
        }

        "comp_slice_select_unsq_sq" => {
            require_compile_inputs(graph, inputs, 1)?;
            let sl = gb.slice(input_ids[0], 1, 1, 4, 2)?;
            let sel = gb.select(sl, 1, 0)?;
            let u = gb.unsqueeze(sel, 1)?;
            gb.squeeze(u, Some(1))
        }

        other => Err(FireError::InvalidArgument(format!(
            "Unknown surf_compile_ops graph '{other}'"
        ))),
    }
}
