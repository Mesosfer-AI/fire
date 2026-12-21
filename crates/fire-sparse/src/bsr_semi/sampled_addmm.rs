use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::csr::SparseCsrTensor;
use crate::spmm::sparse_mm_csr;
use crate::{
    checked_mul_usize, read_indices_le, scalar_tensor_like, validate_float_dtype,
    validate_same_device, validate_same_dtype, with_five_views,
};

use super::bsr::{f64_vec_to_float_tensor, validate_compressed_ptrs, validate_supported_device};

/// Differentiable Sampled Dense-Dense Matrix Multiply-Add matching `torch.sparse.sampled_addmm`:
///
/// `out_val[p] = alpha * dot(mat1[row(p), :], mat2[:, col(p)]) + beta * input_val[p]`
///
/// evaluated strictly at the CSR sparsity pattern of `input` (`mat1: [M, K]`, `mat2: [K, N]`,
/// `input: [M, N]`), preserving `input.crow_indices()` and `input.col_indices()`.
///
/// Computes exact autograd gradients wrt `input.values()`, `mat1`, and `mat2`.
pub fn sampled_addmm(
    input: &SparseCsrTensor,
    mat1: &Tensor,
    mat2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<SparseCsrTensor> {
    let op = "sampled_addmm";
    if mat1.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: mat1 must be 2D [M, K], got {}",
            mat1.shape()
        )));
    }
    if mat2.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: mat2 must be 2D [K, N], got {}",
            mat2.shape()
        )));
    }
    let m = input.shape().dims()[0];
    let n = input.shape().dims()[1];
    let m1 = mat1.dims()[0];
    let k = mat1.dims()[1];
    let k2 = mat2.dims()[0];
    let n2 = mat2.dims()[1];
    if m1 != m || k != k2 || n2 != n {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: incompatible shapes input={}, mat1={}, mat2={}",
            input.shape(),
            mat1.shape(),
            mat2.shape()
        )));
    }

    let dtype = input.dtype();
    let device = input.device();
    validate_same_device(device, mat1.device(), op)?;
    validate_same_device(device, mat2.device(), op)?;
    validate_supported_device(device, op)?;
    validate_same_dtype(dtype, mat1.dtype(), op)?;
    validate_same_dtype(dtype, mat2.dtype(), op)?;
    validate_float_dtype(dtype, op)?;

    let nnz = input.nnz();
    let in_req = input.values().requires_grad();
    let m1_req = mat1.requires_grad();
    let m2_req = mat2.requires_grad();

    if device == Device::Meta || nnz == 0 {
        let raw = Tensor::zeros(&[nnz], dtype, device)?;
        let out_vals = if is_grad_enabled() && (in_req || m1_req || m2_req) {
            apply_custom_function_multi(
                &[input.values().clone(), mat1.clone(), mat2.clone()],
                raw,
                &[],
                Arc::new(move |_saved, _grad_out| {
                    let g_in = in_req
                        .then(|| Tensor::zeros(&[nnz], dtype, device))
                        .transpose()?;
                    let g_m1 = m1_req
                        .then(|| Tensor::zeros(&[m, k], dtype, device))
                        .transpose()?;
                    let g_m2 = m2_req
                        .then(|| Tensor::zeros(&[k, n], dtype, device))
                        .transpose()?;
                    Ok(vec![g_in, g_m1, g_m2])
                }),
            )?
        } else {
            raw
        };
        return Ok(SparseCsrTensor::from_validated_parts(
            input.crow_indices().clone(),
            input.col_indices().clone(),
            out_vals,
            input.shape().clone(),
        ));
    }

    let can_dispatch_backend = beta.is_finite()
        && alpha.is_finite()
        && (dtype != DType::F64
            || (f64::from(beta as f32) == beta && f64::from(alpha as f32) == alpha));
    let out_raw = if can_dispatch_backend {
        let out_buf = with_five_views(
            input.crow_indices(),
            input.col_indices(),
            input.values(),
            mat1,
            mat2,
            |vcrow, vcol, vval, vm1, vm2| {
                fire_backend::run_sampled_addmm_csr(
                    vcrow,
                    vcol,
                    vval,
                    vm1,
                    vm2,
                    m,
                    k,
                    n,
                    beta as f32,
                    alpha as f32,
                )
            },
        )?;
        Tensor::from_storage_buffer(out_buf, Shape::new(&[nnz]), dtype)
    } else {
        record_host_fallback(device);
        let (crow, cols) = input.extract_structure(op)?;
        let in_vals = if beta != 0.0 {
            Some(no_grad(|| input.values().to_f64_vec())?)
        } else {
            None
        };
        let (a_data, b_data) = if alpha != 0.0 && k > 0 {
            (
                Some(no_grad(|| mat1.to_f64_vec())?),
                Some(no_grad(|| mat2.to_f64_vec())?),
            )
        } else {
            (None, None)
        };
        let mut out = vec![0.0f64; nnz];
        for r in 0..m {
            let a_off = r * k;
            let start = crow[r];
            for (offset, &c) in cols[start..crow[r + 1]].iter().enumerate() {
                let p = start + offset;
                let mut acc = 0.0f64;
                if let (Some(ref a), Some(ref b)) = (&a_data, &b_data) {
                    let mut dot = 0.0f64;
                    for kk in 0..k {
                        dot += a[a_off + kk] * b[kk * n + c];
                    }
                    acc += alpha * dot;
                }
                if let Some(ref iv) = in_vals {
                    acc += beta * iv[p];
                }
                out[p] = acc;
            }
        }
        f64_vec_to_float_tensor(&out, &[nnz], dtype, device)?
    };

    let out_vals = if is_grad_enabled() && (in_req || m1_req || m2_req) {
        let mut saved = Vec::with_capacity(4);
        saved.push(input.crow_indices().clone());
        saved.push(input.col_indices().clone());
        let m1_slot = if m2_req && alpha != 0.0 {
            let slot = saved.len();
            saved.push(mat1.clone());
            Some(slot)
        } else {
            None
        };
        let m2_slot = if m1_req && alpha != 0.0 {
            let slot = saved.len();
            saved.push(mat2.clone());
            Some(slot)
        } else {
            None
        };

        apply_custom_function_multi(
            &[input.values().clone(), mat1.clone(), mat2.clone()],
            out_raw,
            &saved,
            Arc::new(move |saved_t, grad_out| {
                let crow_t = &saved_t[0];
                let col_t = &saved_t[1];
                let dev = grad_out.device();
                let dt = grad_out.dtype();

                let grad_in = if in_req {
                    if beta == 0.0 {
                        Some(Tensor::zeros(&[nnz], dt, dev)?)
                    } else if beta == 1.0 {
                        Some(grad_out.clone())
                    } else {
                        let b_s = scalar_tensor_like(beta, grad_out)?;
                        Some(grad_out.mul(&b_s)?)
                    }
                } else {
                    None
                };

                if !(m1_req || m2_req) {
                    return Ok(vec![grad_in, None, None]);
                }
                if alpha == 0.0 || k == 0 {
                    let g1 = m1_req
                        .then(|| Tensor::zeros(&[m, k], dt, dev))
                        .transpose()?;
                    let g2 = m2_req
                        .then(|| Tensor::zeros(&[k, n], dt, dev))
                        .transpose()?;
                    return Ok(vec![grad_in, g1, g2]);
                }

                // Higher-order `create_graph = true` path (upcasting non-F32/F64 float dtypes to
                // F32) and native iGPU `F32`/`F64` path via differentiable `sparse_mm_csr`.
                let higher_order = is_grad_enabled()
                    && (grad_out.requires_grad()
                        || m1_slot.is_some_and(|i| saved_t[i].requires_grad())
                        || m2_slot.is_some_and(|i| saved_t[i].requires_grad()));
                let use_spmm_path =
                    higher_order || (dev == Device::Igpu && matches!(dt, DType::F32 | DType::F64));
                if use_spmm_path {
                    let upcast = !matches!(dt, DType::F32 | DType::F64);
                    let go_work = if upcast {
                        grad_out.to_dtype(DType::F32)?
                    } else {
                        grad_out.clone()
                    };
                    let scaled_go = if alpha == 1.0 {
                        go_work
                    } else {
                        let a_s = scalar_tensor_like(alpha, &go_work)?;
                        go_work.mul(&a_s)?
                    };
                    let g_csr = SparseCsrTensor::from_validated_parts(
                        crow_t.clone(),
                        col_t.clone(),
                        scaled_go,
                        Shape::new(&[m, n]),
                    );
                    let g1 = match m2_slot {
                        Some(i2) => {
                            let m2_work = if upcast {
                                saved_t[i2].to_dtype(DType::F32)?.t()?
                            } else {
                                saved_t[i2].t()?
                            };
                            let raw_g1 = sparse_mm_csr(&g_csr, &m2_work)?;
                            Some(if upcast { raw_g1.to_dtype(dt)? } else { raw_g1 })
                        }
                        None => None,
                    };
                    let g2 = match m1_slot {
                        Some(i1) => {
                            let g_t = g_csr.transpose_2d()?;
                            let m1_work = if upcast {
                                saved_t[i1].to_dtype(DType::F32)?
                            } else {
                                saved_t[i1].clone()
                            };
                            let raw_g2 = sparse_mm_csr(&g_t, &m1_work)?.t()?;
                            Some(if upcast {
                                raw_g2.to_dtype(dt)?
                            } else {
                                raw_g2.contiguous()?
                            })
                        }
                        None => None,
                    };
                    return Ok(vec![grad_in, g1, g2]);
                }

                record_host_fallback(dev);
                let crow_h = read_indices_le(crow_t, nnz, "sampled_addmm backward")?;
                validate_compressed_ptrs(
                    &crow_h,
                    m,
                    nnz,
                    "sampled_addmm backward",
                    "crow_indices",
                )?;
                let cols_h = col_t.to_index_usize_vec(n, "sampled_addmm backward")?;
                let go = no_grad(|| grad_out.to_f64_vec())?;

                let g1 = match m2_slot {
                    Some(i2) => {
                        let b = no_grad(|| saved_t[i2].to_f64_vec())?;
                        let mut dm1 = vec![0.0f64; checked_mul_usize(m, k, op)?];
                        for r in 0..m {
                            let m1_off = r * k;
                            let start = crow_h[r];
                            for (offset, &c) in cols_h[start..crow_h[r + 1]].iter().enumerate() {
                                let scale = alpha * go[start + offset];
                                for kk in 0..k {
                                    dm1[m1_off + kk] += scale * b[kk * n + c];
                                }
                            }
                        }
                        Some(f64_vec_to_float_tensor(&dm1, &[m, k], dt, dev)?)
                    }
                    None => None,
                };
                let g2 = match m1_slot {
                    Some(i1) => {
                        let a = no_grad(|| saved_t[i1].to_f64_vec())?;
                        let mut dm2 = vec![0.0f64; checked_mul_usize(k, n, op)?];
                        for r in 0..m {
                            let m1_off = r * k;
                            let start = crow_h[r];
                            for (offset, &c) in cols_h[start..crow_h[r + 1]].iter().enumerate() {
                                let scale = alpha * go[start + offset];
                                for kk in 0..k {
                                    dm2[kk * n + c] += scale * a[m1_off + kk];
                                }
                            }
                        }
                        Some(f64_vec_to_float_tensor(&dm2, &[k, n], dt, dev)?)
                    }
                    None => None,
                };
                Ok(vec![grad_in, g1, g2])
            }),
        )?
    } else {
        out_raw
    };

    Ok(SparseCsrTensor::from_validated_parts(
        input.crow_indices().clone(),
        input.col_indices().clone(),
        out_vals,
        input.shape().clone(),
    ))
}
