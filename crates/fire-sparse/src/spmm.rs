//! Differentiable `sparse_mm` / `sparse_addmm` and sparse arithmetic.

use std::sync::Arc;

use fire_backend::cpu::spatial_ext::run_csr_spmm_dispatch;
use fire_backend::TensorView;
use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::coo::SparseCooTensor;
use crate::csr::SparseCsrTensor;
use crate::{
    checked_mul_usize, indices_from_usize, preferred_index_dtype, read_indices_le,
    scalar_tensor_like, validate_same_device, validate_same_dtype,
};

fn validate_spmm_operands(
    sp_shape: &Shape,
    sp_dtype: DType,
    sp_device: Device,
    dense_b: &Tensor,
    op: &str,
) -> FireResult<(usize, usize, usize, Shape)> {
    if sp_shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: sparse matrix must be 2D, got {sp_shape}"
        )));
    }
    if dense_b.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: dense right-hand side must be 2D [K, N], got {}",
            dense_b.shape()
        )));
    }
    let m = sp_shape.dims()[0];
    let k = sp_shape.dims()[1];
    let kb = dense_b.dims()[0];
    let n = dense_b.dims()[1];
    if k != kb {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: inner dimension mismatch ({sp_shape} vs {})",
            dense_b.shape()
        )));
    }
    validate_same_device(sp_device, dense_b.device(), op)?;
    if !matches!(sp_device, Device::Cpu | Device::Igpu | Device::Meta) {
        return Err(FireError::BackendUnavailable(format!(
            "{op}: device '{sp_device}' is not supported (expected Cpu, Igpu, or Meta)"
        )));
    }
    validate_same_dtype(sp_dtype, dense_b.dtype(), op)?;
    if !matches!(sp_dtype, DType::F32 | DType::F64) {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected F32 or F64 dtype, got {sp_dtype}"
        )));
    }
    let out_shape = Shape::try_new(&[m, n])?;
    Ok((m, k, n, out_shape))
}

fn with_four_views<F, R>(a: &Tensor, b: &Tensor, c: &Tensor, d: &Tensor, f: F) -> FireResult<R>
where
    F: FnOnce(TensorView<'_>, TensorView<'_>, TensorView<'_>, TensorView<'_>) -> FireResult<R>,
{
    let orig = [a, b, c, d];
    let mut owned: [Option<Tensor>; 4] = [None, None, None, None];
    let mut seen_ids = [0u64; 4];
    for (i, &t) in orig.iter().enumerate() {
        let sid = t.storage_id();
        if seen_ids[..i].contains(&sid) {
            let cloned = no_grad(|| t.clone_tensor())?;
            seen_ids[i] = cloned.storage_id();
            owned[i] = Some(cloned);
        } else {
            seen_ids[i] = sid;
        }
    }
    let refs: [&Tensor; 4] = [
        owned[0].as_ref().unwrap_or(a),
        owned[1].as_ref().unwrap_or(b),
        owned[2].as_ref().unwrap_or(c),
        owned[3].as_ref().unwrap_or(d),
    ];
    let mut order = [0usize, 1, 2, 3];
    order.sort_by_key(|&i| refs[i].storage_id());
    refs[order[0]].with_view(|v0| {
        refs[order[1]].with_view(|v1| {
            refs[order[2]].with_view(|v2| {
                refs[order[3]].with_view(|v3| {
                    let ordered = [v0, v1, v2, v3];
                    let mut by_idx = [v0; 4];
                    for (pos, &orig_idx) in order.iter().enumerate() {
                        by_idx[orig_idx] = ordered[pos];
                    }
                    f(by_idx[0], by_idx[1], by_idx[2], by_idx[3])
                })
            })
        })
    })
}

fn spmm_csr_forward_raw(
    sp: &SparseCsrTensor,
    dense_b: &Tensor,
    m: usize,
    k: usize,
    n: usize,
    out_shape: Shape,
) -> FireResult<Tensor> {
    let buf = with_four_views(
        sp.crow_indices(),
        sp.col_indices(),
        sp.values(),
        dense_b,
        |vcrow, vcol, vval, vb| run_csr_spmm_dispatch(vcrow, vcol, vval, vb, m, k, n),
    )?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, sp.dtype()))
}

fn read_validated_crow(
    crow_indices: &Tensor,
    m: usize,
    nnz: usize,
    op: &str,
) -> FireResult<Vec<usize>> {
    let crow = read_indices_le(crow_indices, nnz, op)?;
    if crow.len() != m + 1 || crow[0] != 0 || crow[m] != nnz {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid CSR crow_indices bounds (len={}, nnz={nnz})",
            crow.len()
        )));
    }
    for (i, w) in crow.windows(2).enumerate() {
        if w[0] > w[1] {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-monotonic crow_indices at row {i} ({} > {})",
                w[0], w[1]
            )));
        }
    }
    Ok(crow)
}

/// Sampled Dense-Dense Matrix Multiplication (`SDDMM`) for CSR `grad_values`:
/// `grad_values[idx] = sum_{j=0..N-1} grad_out[row(idx), j] * dense_b[col(idx), j]`.
fn sddmm_csr(
    crow_indices: &Tensor,
    col_indices: &Tensor,
    grad_out: &Tensor,
    dense_b: &Tensor,
    m: usize,
    k: usize,
) -> FireResult<Tensor> {
    let nnz = col_indices.dims()[0];
    let n = grad_out.dims()[1];
    let dtype = grad_out.dtype();
    let device = grad_out.device();

    if device == Device::Meta {
        return Tensor::zeros(&[nnz], dtype, Device::Meta);
    }
    if nnz == 0 || m == 0 || k == 0 || n == 0 {
        return Tensor::zeros(&[nnz], dtype, device);
    }

    // Preserve differentiability when higher-order `create_graph = true` is active.
    if is_grad_enabled() && (grad_out.requires_grad() || dense_b.requires_grad()) {
        record_host_fallback(device);
        let crow = read_validated_crow(crow_indices, m, nnz, "sparse_mm_csr backward")?;
        let mut rows = Vec::with_capacity(nnz);
        for (r, w) in crow.windows(2).enumerate() {
            rows.resize(rows.len() + (w[1] - w[0]), r);
        }
        let r_dtype = preferred_index_dtype(m);
        let row_tensor =
            indices_from_usize(&rows, &[nnz], r_dtype, device, "sparse_mm_csr backward")?;
        let g_rows = grad_out.index_select(0, &row_tensor)?;
        let b_rows = dense_b.index_select(0, col_indices)?;
        return g_rows.mul(&b_rows)?.sum_dim(1, false);
    }

    record_host_fallback(device);
    let crow = read_validated_crow(crow_indices, m, nnz, "sparse_mm_csr backward")?;
    let cols = col_indices.to_index_usize_vec(k, "sparse_mm_csr backward")?;
    match dtype {
        DType::F32 => {
            let go = grad_out.to_f32_vec()?;
            let b = dense_b.to_f32_vec()?;
            let mut out = vec![0.0f32; nnz];
            for r in 0..m {
                let g_start = checked_mul_usize(r, n, "sparse_mm_csr backward")?;
                let g_row = &go[g_start..g_start + n];
                for idx in crow[r]..crow[r + 1] {
                    let b_start = checked_mul_usize(cols[idx], n, "sparse_mm_csr backward")?;
                    let b_row = &b[b_start..b_start + n];
                    let mut acc = 0.0f32;
                    for (&gv, &bv) in g_row.iter().zip(b_row) {
                        acc += gv * bv;
                    }
                    out[idx] = acc;
                }
            }
            Tensor::from_f32(&out, &[nnz], device)
        }
        DType::F64 => {
            let go = grad_out.to_f64_vec()?;
            let b = dense_b.to_f64_vec()?;
            let mut out = vec![0.0f64; nnz];
            for r in 0..m {
                let g_start = checked_mul_usize(r, n, "sparse_mm_csr backward")?;
                let g_row = &go[g_start..g_start + n];
                for idx in crow[r]..crow[r + 1] {
                    let b_start = checked_mul_usize(cols[idx], n, "sparse_mm_csr backward")?;
                    let b_row = &b[b_start..b_start + n];
                    let mut acc = 0.0f64;
                    for (&gv, &bv) in g_row.iter().zip(b_row) {
                        acc += gv * bv;
                    }
                    out[idx] = acc;
                }
            }
            Tensor::from_f64(&out, &[nnz], device)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "sparse_mm_csr backward: expected F32 or F64 dtype, got {other}"
        ))),
    }
}

/// Differentiable CSR sparse-dense matrix multiplication (`[M, K]_csr @ [K, N]_dense -> [M, N]_dense`).
///
/// Supports `DType::F32` and `DType::F64` on `Device::Cpu`, `Device::Igpu`, and `Device::Meta`,
/// and computes exact gradients wrt BOTH `sp.values()` (via SDDMM) and `dense_b` (via `sp^T @ grad_out`).
pub fn sparse_mm_csr(sp: &SparseCsrTensor, dense_b: &Tensor) -> FireResult<Tensor> {
    let (m, k, n, out_shape) = validate_spmm_operands(
        sp.shape(),
        sp.dtype(),
        sp.device(),
        dense_b,
        "sparse_mm_csr",
    )?;
    let out_raw = spmm_csr_forward_raw(sp, dense_b, m, k, n, out_shape)?;

    let values_req = sp.values().requires_grad();
    let b_req = dense_b.requires_grad();
    if !is_grad_enabled() || !(values_req || b_req) {
        return Ok(out_raw);
    }

    let mut saved = Vec::with_capacity(4);
    saved.push(sp.crow_indices().clone());
    saved.push(sp.col_indices().clone());
    let values_slot = if b_req {
        let slot = saved.len();
        saved.push(sp.values().clone());
        Some(slot)
    } else {
        None
    };
    let b_slot = if values_req {
        let slot = saved.len();
        saved.push(dense_b.clone());
        Some(slot)
    } else {
        None
    };

    apply_custom_function_multi(
        &[sp.values().clone(), dense_b.clone()],
        out_raw,
        &saved,
        Arc::new(move |saved_tensors, grad_out| {
            let crow = &saved_tensors[0];
            let col = &saved_tensors[1];

            let grad_values = match b_slot {
                Some(bi) => Some(sddmm_csr(crow, col, grad_out, &saved_tensors[bi], m, k)?),
                None => None,
            };

            let grad_b = match values_slot {
                Some(vi) => {
                    if grad_out.device() == Device::Meta {
                        Some(Tensor::zeros(
                            &[k, grad_out.dims()[1]],
                            grad_out.dtype(),
                            Device::Meta,
                        )?)
                    } else {
                        let sp_saved = SparseCsrTensor::from_validated_parts(
                            crow.clone(),
                            col.clone(),
                            saved_tensors[vi].clone(),
                            Shape::new(&[m, k]),
                        );
                        let sp_t = sp_saved.transpose_2d()?;
                        Some(sparse_mm_csr(&sp_t, grad_out)?)
                    }
                }
                None => None,
            };

            Ok(vec![grad_values, grad_b])
        }),
    )
}

/// Differentiable COO sparse-dense matrix multiplication (`[M, K]_coo @ [K, N]_dense -> [M, N]_dense`).
///
/// Coalesces and converts to CSR while preserving full autograd gradients wrt both `sp.values()`
/// (including uncoalesced duplicates) and `dense_b`.
pub fn sparse_mm_coo(sp: &SparseCooTensor, dense_b: &Tensor) -> FireResult<Tensor> {
    let (m, k, n, _out_shape) = validate_spmm_operands(
        sp.shape(),
        sp.dtype(),
        sp.device(),
        dense_b,
        "sparse_mm_coo",
    )?;
    if sp.device() == Device::Meta {
        let raw = Tensor::zeros(&[m, n], sp.dtype(), Device::Meta)?;
        let values_req = sp.values().requires_grad();
        let b_req = dense_b.requires_grad();
        if !is_grad_enabled() || !(values_req || b_req) {
            return Ok(raw);
        }
        let nnz = sp.nnz();
        let dtype = sp.dtype();
        return apply_custom_function_multi(
            &[sp.values().clone(), dense_b.clone()],
            raw,
            &[],
            Arc::new(move |_saved, _grad_out| {
                let gv = values_req
                    .then(|| Tensor::zeros(&[nnz], dtype, Device::Meta))
                    .transpose()?;
                let gb = b_req
                    .then(|| Tensor::zeros(&[k, n], dtype, Device::Meta))
                    .transpose()?;
                Ok(vec![gv, gb])
            }),
        );
    }

    let csr = SparseCsrTensor::from_coo(sp)?;
    sparse_mm_csr(&csr, dense_b)
}

/// Differentiable fused sparse matrix multiply-add `beta * bias + alpha * (sp @ dense_b)`,
/// matching `torch.sparse.addmm` / `torch.addmm` broadcasting and gradient semantics.
pub fn sparse_addmm(
    bias: &Tensor,
    sp: &SparseCsrTensor,
    dense_b: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    let (_m, _k, _n, out_shape) =
        validate_spmm_operands(sp.shape(), sp.dtype(), sp.device(), dense_b, "sparse_addmm")?;
    validate_same_device(bias.device(), sp.device(), "sparse_addmm")?;
    validate_same_dtype(bias.dtype(), sp.dtype(), "sparse_addmm")?;

    let bc_shape = Shape::broadcast(bias.shape(), &out_shape)?;
    if bc_shape != out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "sparse_addmm: bias shape {} cannot broadcast to output shape {out_shape}",
            bias.shape()
        )));
    }

    let mm = sparse_mm_csr(sp, dense_b)?;
    let scaled_mm = if alpha == 1.0 {
        mm
    } else {
        let a = scalar_tensor_like(alpha, &mm)?;
        mm.mul(&a)?
    };

    if beta == 0.0 && !(is_grad_enabled() && bias.requires_grad()) {
        return Ok(scaled_mm);
    }

    let scaled_bias = if beta == 1.0 {
        bias.clone()
    } else {
        let b = scalar_tensor_like(beta, bias)?;
        bias.mul(&b)?
    };
    scaled_bias.add(&scaled_mm)
}

#[cfg(test)]
mod tests {
    use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
    use fire_types::{DType, Device, FireError, FireResult, Shape};

    use super::{sparse_addmm, sparse_mm_coo, sparse_mm_csr};
    use crate::coo::SparseCooTensor;
    use crate::csr::SparseCsrTensor;

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn spmm_csr_forward_and_f64_gradcheck_both_inputs() -> FireResult<()> {
        let crow = Tensor::from_i32(&[0, 2, 3, 5], &[4], Device::Cpu)?;
        let col = Tensor::from_i32(&[0, 3, 2, 1, 3], &[5], Device::Cpu)?;
        let vals = Tensor::from_f64(&[1.25, -0.75, 2.0, -1.5, 0.5], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let b = Tensor::from_f64(
            &[
                0.4, -1.1, 0.7, //
                -0.3, 0.8, 1.2, //
                1.5, -0.5, 0.2, //
                -0.9, 0.6, -1.3,
            ],
            &[4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let sp =
            SparseCsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[3, 4]))?;
        let out_sp = sparse_mm_csr(&sp, &b)?;
        let out_dense = sp.to_dense()?.matmul(&b)?;
        let sp_vec = out_sp.to_f64_vec()?;
        let dn_vec = out_dense.to_f64_vec()?;
        for (i, (&g, &e)) in sp_vec.iter().zip(&dn_vec).enumerate() {
            assert!((g - e).abs() < 1e-12, "spmm_csr[{i}]: {g} vs {e}");
        }

        // Exact F64 finite-difference gradcheck wrt BOTH `sp.values()` and `dense_b`.
        gradcheck(
            |inputs| {
                let s = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    inputs[0].clone(),
                    Shape::new(&[3, 4]),
                )?;
                sparse_mm_csr(&s, &inputs[1])
            },
            &[&vals, &b],
            GradcheckConfig::default(),
        )?;

        // Also check when only one input requires_grad (the other frozen).
        let vals_frozen = vals.detach();
        gradcheck(
            |inputs| {
                let s = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    vals_frozen.clone(),
                    Shape::new(&[3, 4]),
                )?;
                sparse_mm_csr(&s, &inputs[0])
            },
            &[&b],
            GradcheckConfig::default(),
        )?;

        let b_frozen = b.detach();
        gradcheck(
            |inputs| {
                let s = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    inputs[0].clone(),
                    Shape::new(&[3, 4]),
                )?;
                sparse_mm_csr(&s, &b_frozen)
            },
            &[&vals],
            GradcheckConfig::default(),
        )?;

        Ok(())
    }

    #[test]
    fn spmm_coo_uncoalesced_and_sparse_addmm_gradcheck() -> FireResult<()> {
        // Uncoalesced COO with duplicate at (0, 2)
        let idx = Tensor::from_i32(&[0, 1, 0, 2, 2, 1, 2, 0], &[2, 4], Device::Cpu)?;
        let vals =
            Tensor::from_f64(&[1.0, -2.0, 0.5, 1.75], &[4], Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::from_f64(
            &[
                0.5, -0.25, //
                1.2, 0.8, //
                -0.6, 1.1,
            ],
            &[3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let coo = SparseCooTensor::new(idx.clone(), vals.clone(), Shape::new(&[3, 3]))?;
        let out_coo = sparse_mm_coo(&coo, &b)?;
        let out_ref = coo.to_dense()?.matmul(&b)?;
        for (&g, &e) in out_coo.to_f64_vec()?.iter().zip(&out_ref.to_f64_vec()?) {
            assert!((g - e).abs() < 1e-12, "spmm_coo mismatch: {g} vs {e}");
        }

        gradcheck(
            |inputs| {
                let c = SparseCooTensor::new(idx.clone(), inputs[0].clone(), Shape::new(&[3, 3]))?;
                sparse_mm_coo(&c, &inputs[1])
            },
            &[&vals, &b],
            GradcheckConfig::default(),
        )?;

        // sparse_addmm with broadcastable [N] bias and non-unit beta/alpha
        let bias = Tensor::from_f64(&[0.3, -0.9], &[2], Device::Cpu)?.with_requires_grad(true);
        let csr = SparseCsrTensor::from_coo(&coo)?;
        let crow = csr.crow_indices().clone();
        let col = csr.col_indices().clone();
        let csr_vals = csr.values().detach().with_requires_grad(true);

        let addmm_out = sparse_addmm(&bias, &csr, &b, 1.5, -2.0)?;
        let dense_ref = bias.addmm(&csr.to_dense()?, &b, 1.5, -2.0)?;
        for (&g, &e) in addmm_out.to_f64_vec()?.iter().zip(&dense_ref.to_f64_vec()?) {
            assert!((g - e).abs() < 1e-12, "sparse_addmm mismatch: {g} vs {e}");
        }

        gradcheck(
            |inputs| {
                let s = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    inputs[1].clone(),
                    Shape::new(&[3, 3]),
                )?;
                sparse_addmm(&inputs[0], &s, &inputs[2], 1.5, -2.0)
            },
            &[&bias, &csr_vals, &b],
            GradcheckConfig::default(),
        )?;

        Ok(())
    }

    #[test]
    fn spmm_f32_meta_and_error_checks() -> FireResult<()> {
        let crow = Tensor::from_i32(&[0, 1, 2], &[3], Device::Cpu)?;
        let col = Tensor::from_i32(&[1, 0], &[2], Device::Cpu)?;
        let vals = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let sp = SparseCsrTensor::new(crow, col, vals.clone(), Shape::new(&[2, 2]))?;
        let b =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let y = sparse_mm_csr(&sp, &b)?;
        // [[0, 2], [-3, 0]] @ [[1, 2], [3, 4]] = [[6, 8], [-3, -6]]
        assert_close_f32("spmm_f32", &y.to_f32_vec()?, &[6.0, 8.0, -3.0, -6.0], 1e-6);
        y.sum_dims(&[], false)?.backward()?;
        assert_close_f32(
            "spmm_f32.grad_vals",
            &vals
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f32_vec()?,
            &[7.0, 3.0],
            1e-6,
        );
        assert_close_f32(
            "spmm_f32.grad_b",
            &b.grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f32_vec()?,
            &[-3.0, -3.0, 2.0, 2.0],
            1e-6,
        );

        // Shape mismatch
        let bad_b = Tensor::zeros(&[3, 2], DType::F32, Device::Cpu)?;
        assert!(matches!(
            sparse_mm_csr(&sp, &bad_b),
            Err(FireError::ShapeMismatch(_))
        ));

        // Dtype mismatch (F32 vs F64)
        let f64_b = Tensor::zeros(&[2, 2], DType::F64, Device::Cpu)?;
        assert!(matches!(
            sparse_mm_csr(&sp, &f64_b),
            Err(FireError::DTypeMismatch(_))
        ));

        // Meta dry-run
        let m_crow = Tensor::zeros(&[5], DType::I32, Device::Meta)?;
        let m_col = Tensor::zeros(&[3], DType::I32, Device::Meta)?;
        let m_vals = Tensor::zeros(&[3], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_sp = SparseCsrTensor::new(m_crow, m_col, m_vals, Shape::new(&[4, 6]))?;
        let m_b = Tensor::zeros(&[6, 5], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_out = sparse_mm_csr(&m_sp, &m_b)?;
        assert_eq!(m_out.device(), Device::Meta);
        assert_eq!(m_out.dims(), &[4, 5]);
        assert!(m_out.requires_grad());
        Ok(())
    }

    #[test]
    fn spmm_saved_version_check_release_and_second_order_create_graph() -> FireResult<()> {
        use fire_tensor::autograd::grad_ext;

        // 1. SavedTensor detects in-place mutation of `dense_b` before backward.
        let crow = Tensor::from_i32(&[0, 1, 2], &[3], Device::Cpu)?;
        let col = Tensor::from_i32(&[1, 0], &[2], Device::Cpu)?;
        let vals = Tensor::from_f32(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let sp =
            SparseCsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[2, 2]))?;
        let b = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let y = sparse_mm_csr(&sp, &b)?;
        let ones = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?;
        b.add_scaled_(&ones, 1.0)?;
        let err = y
            .sum_dims(&[], false)?
            .backward()
            .err()
            .ok_or_else(|| FireError::BackendError("expected VersionMismatch".into()))?;
        assert!(matches!(err, FireError::VersionMismatch(_)));

        // 2. SavedSlot releases variables on retain_graph=false (second backward errors).
        let b2 =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let y2 = sparse_mm_csr(&sp, &b2)?;
        let loss2 = y2.sum_dims(&[], false)?;
        loss2.backward()?;
        assert!(loss2.backward().is_err());

        // 3. Second-order `create_graph = true` wrt both `sp.values()` and `dense_b`:
        //    y = sum((sp @ b)^2) => dy/dv_i = 2 * sum_j (sp @ b)[r_i, j] * b[c_i, j]
        //    For sp = [[0, v0], [v1, 0]] and b = [[1, 2], [3, 4]]:
        //    (sp @ b)[0] = [3*v0, 4*v0], (sp @ b)[1] = [1*v1, 2*v1]
        //    y = (9 + 16) * v0^2 + (1 + 4) * v1^2 = 25 * v0^2 + 5 * v1^2
        //    d2y/dv0^2 = 50, d2y/dv1^2 = 10!
        let v3 = Tensor::from_f64(&[2.0, -3.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let b3 =
            Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let sp3 = SparseCsrTensor::new(crow, col, v3.clone(), Shape::new(&[2, 2]))?;
        let out3 = sparse_mm_csr(&sp3, &b3)?;
        let loss3 = out3.mul(&out3)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[loss3],
            std::slice::from_ref(&v3),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
        assert!(g1.requires_grad());
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[v3],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
        let g2_vals = g2.to_f64_vec()?;
        assert!((g2_vals[0] - 50.0).abs() < 1e-10, "got {g2_vals:?}");
        assert!((g2_vals[1] - 10.0).abs() < 1e-10, "got {g2_vals:?}");

        // 4. sparse_addmm with beta = 0.0 ignores frozen NaN bias.
        let nan_bias = Tensor::from_f64(&[f64::NAN, f64::NAN], &[2], Device::Cpu)?;
        let out_b0 = sparse_addmm(&nan_bias, &sp3, &b3, 0.0, 2.0)?;
        for v in out_b0.to_f64_vec()? {
            assert!(v.is_finite(), "beta=0.0 must ignore NaN bias, got {v}");
        }
        Ok(())
    }

    #[test]
    fn spmm_csr_igpu_native_parity_when_available() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let crow_cpu = Tensor::from_i32(&[0, 2, 3, 5], &[4], Device::Cpu)?;
        let col_cpu = Tensor::from_i32(&[0, 3, 2, 1, 3], &[5], Device::Cpu)?;
        let vals_cpu = Tensor::from_f32(&[1.25, -0.75, 2.0, -1.5, 0.5], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let b_cpu =
            Tensor::deterministic_sin(&[4, 3], 13.0, 1.0, Device::Cpu)?.with_requires_grad(true);

        let sp_cpu = SparseCsrTensor::new(
            crow_cpu.clone(),
            col_cpu.clone(),
            vals_cpu.clone(),
            Shape::new(&[3, 4]),
        )?;
        let out_cpu = sparse_mm_csr(&sp_cpu, &b_cpu)?;
        out_cpu.sum_dims(&[], false)?.backward()?;

        let vals_gpu = vals_cpu
            .detach()
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let b_gpu = b_cpu
            .detach()
            .to_device(Device::Igpu)?
            .with_requires_grad(true);
        let sp_gpu = SparseCsrTensor::new(
            crow_cpu.to_device(Device::Igpu)?,
            col_cpu.to_device(Device::Igpu)?,
            vals_gpu.clone(),
            Shape::new(&[3, 4]),
        )?;
        let before_fb = fire_backend::execution_stats().cpu_fallback_ops;
        let out_gpu = sparse_mm_csr(&sp_gpu, &b_gpu)?;
        let after_fb = fire_backend::execution_stats().cpu_fallback_ops;
        assert_eq!(
            after_fb, before_fb,
            "sparse_mm_csr forward on Igpu F32 must execute natively without CPU fallback"
        );
        assert_close_f32(
            "igpu_spmm_fwd",
            &out_gpu.to_f32_vec()?,
            &out_cpu.to_f32_vec()?,
            1e-4,
        );

        out_gpu.sum_dims(&[], false)?.backward()?;
        assert_close_f32(
            "igpu_spmm_grad_vals",
            &vals_gpu
                .grad()
                .ok_or_else(|| FireError::BackendError("missing gpu grad_vals".into()))?
                .to_f32_vec()?,
            &vals_cpu
                .grad()
                .ok_or_else(|| FireError::BackendError("missing cpu grad_vals".into()))?
                .to_f32_vec()?,
            1e-4,
        );
        assert_close_f32(
            "igpu_spmm_grad_b",
            &b_gpu
                .grad()
                .ok_or_else(|| FireError::BackendError("missing gpu grad_b".into()))?
                .to_f32_vec()?,
            &b_cpu
                .grad()
                .ok_or_else(|| FireError::BackendError("missing cpu grad_b".into()))?
                .to_f32_vec()?,
            1e-4,
        );
        Ok(())
    }
}
