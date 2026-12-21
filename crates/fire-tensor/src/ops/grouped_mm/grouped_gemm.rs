use std::sync::Arc;

use fire_types::{DType, FireError, FireResult};

use super::{
    check_non_inference_output, classify_grouped_mm, compute_da_db_graph, compute_dbias_graph,
    dbias_canonical_shape, reduce_canonical_dbias, GroupedMmMode,
};
use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::tensor::Tensor;

type GroupedMmSavedState = (
    Tensor,
    Tensor,
    Option<Tensor>,
    SavedTensor,
    SavedTensor,
    Option<SavedTensor>,
);

struct GroupedMmBackward {
    state: SavedSlot<GroupedMmSavedState>,
    mode: GroupedMmMode,
}

impl GradNode for GroupedMmBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, bias, _, _, _)| {
                let mut ins = vec![a.clone(), b.clone()];
                if let Some(bv) = bias {
                    ins.push(bv.clone());
                }
                ins
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, bias_opt, saved_a, saved_b, saved_offs) = self.state.get()?;
        let need_da = a_orig.requires_grad();
        let need_db = b_orig.requires_grad();
        let need_dbias = bias_opt.as_ref().is_some_and(Tensor::requires_grad);

        if !need_da && !need_db && !need_dbias {
            let mut empty = vec![None, None];
            if bias_opt.is_some() {
                empty.push(None);
            }
            return Ok(empty);
        }

        let a_val = saved_a.check_and_get()?;
        let b_val = saved_b.check_and_get()?;
        let offs_val = saved_offs
            .as_ref()
            .map(SavedTensor::check_and_get)
            .transpose()?;

        if !is_grad_enabled() {
            let mut tensors: Vec<&Tensor> = vec![grad_output, a_val, b_val];
            let offs_idx = offs_val.map(|o| {
                let idx = tensors.len();
                tensors.push(o);
                idx
            });
            let (da_buf, db_buf, dbias_buf) = Tensor::with_views(&tensors, |views| {
                let voffs = offs_idx.map(|i| views[i]);
                fire_backend::run_grouped_mm_backward(
                    views[0], views[1], views[2], voffs, need_da, need_db, need_dbias,
                )
            })?;

            let da = if need_da {
                let buf = da_buf.ok_or_else(|| {
                    FireError::BackendError("grouped_mm_backward omitted required dA buffer".into())
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    a_orig.shape().clone(),
                    a_orig.dtype(),
                ))
            } else {
                None
            };
            let db = if need_db {
                let buf = db_buf.ok_or_else(|| {
                    FireError::BackendError("grouped_mm_backward omitted required dB buffer".into())
                })?;
                Some(Tensor::from_storage_buffer(
                    buf,
                    b_orig.shape().clone(),
                    b_orig.dtype(),
                ))
            } else {
                None
            };

            let mut grads = vec![da, db];
            if let Some(ref bv) = bias_opt {
                let dbias = if need_dbias {
                    let buf = dbias_buf.ok_or_else(|| {
                        FireError::BackendError(
                            "grouped_mm_backward omitted required dbias buffer".into(),
                        )
                    })?;
                    let canon_shape = dbias_canonical_shape(self.mode)?;
                    let canon_t =
                        Tensor::from_storage_buffer(buf, canon_shape, grad_output.dtype());
                    Some(reduce_canonical_dbias(
                        canon_t,
                        bv.shape(),
                        bv.dtype(),
                        self.mode,
                        offs_val,
                        "grouped_mm_backward",
                    )?)
                } else {
                    None
                };
                grads.push(dbias);
            }
            return Ok(grads);
        }

        let (da, db) = compute_da_db_graph(
            grad_output,
            a_val,
            b_val,
            offs_val,
            self.mode,
            need_da,
            need_db,
        )?;
        let mut grads = vec![da, db];
        if let Some(ref bv) = bias_opt {
            let dbias = if need_dbias {
                Some(compute_dbias_graph(
                    grad_output,
                    bv.shape(),
                    bv.dtype(),
                    self.mode,
                    offs_val,
                    "grouped_mm_backward",
                )?)
            } else {
                None
            };
            grads.push(dbias);
        }
        Ok(grads)
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Grouped matrix multiplication across batched 3D×3D and ragged 2D×3D / 3D×2D / 2D×2D layouts,
/// matching `torch.nn.functional.grouped_mm`.
///
/// Supports optional 1-D `I32` cumulative group offsets `offs`, optional `bias`, explicit
/// `out_dtype`, native GPU/CPU forward & backward, and `create_graph = true` (`gradgradcheck`).
pub fn grouped_mm(
    mat_a: &Tensor,
    mat_b: &Tensor,
    offs: Option<&Tensor>,
    bias: Option<&Tensor>,
    out_dtype: Option<DType>,
) -> FireResult<Tensor> {
    let (mode, _, resolved_out_dtype) =
        classify_grouped_mm(mat_a, mat_b, offs, bias, out_dtype, false, "grouped_mm")?;

    let mut tensors: Vec<&Tensor> = vec![mat_a, mat_b];
    let offs_idx = offs.map(|o| {
        let idx = tensors.len();
        tensors.push(o);
        idx
    });
    let bias_idx = bias.map(|b| {
        let idx = tensors.len();
        tensors.push(b);
        idx
    });

    let (out_shape, out_buf) = Tensor::with_views(&tensors, |views| {
        let voffs = offs_idx.map(|i| views[i]);
        let vbias = bias_idx.map(|i| views[i]);
        fire_backend::run_grouped_mm(views[0], views[1], voffs, vbias, out_dtype)
    })?;

    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, resolved_out_dtype);
    let need_grad = is_grad_enabled()
        && (mat_a.requires_grad()
            || mat_b.requires_grad()
            || bias.is_some_and(Tensor::requires_grad));
    if !need_grad {
        return Ok(raw_out);
    }
    check_non_inference_output("grouped_mm", &raw_out)?;
    let node = GroupedMmBackward {
        state: SavedSlot::new((
            mat_a.clone(),
            mat_b.clone(),
            bias.cloned(),
            SavedTensor::save(mat_a)?,
            SavedTensor::save(mat_b)?,
            offs.map(SavedTensor::save).transpose()?,
        )),
        mode,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}
