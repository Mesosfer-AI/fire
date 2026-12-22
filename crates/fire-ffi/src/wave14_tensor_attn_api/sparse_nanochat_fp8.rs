//! Sparse BSR/BSC/CSR/2:4 semi-structured ops, NanoChat fused v2, and FP8 quantize/linear/QKV.

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_sparse::{
    bsc_mm, bsr_addmm, bsr_mm, sampled_addmm, semi_structured_linear, semi_structured_mm,
    SparseBscTensor, SparseBsrTensor, SparseSemiStructuredTensor,
};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult, Shape};

use super::{get_opt_tensor, SPARSE_BSC, SPARSE_BSR, SPARSE_SEMI};
use crate::handles::{
    catch_handle, catch_status, decode_dtype, get_tensor, insert_sparse_csr, insert_tensor,
    remove_tensor, validate_out_ptr, with_sparse_csr, write_out_scalar,
};

fn insert_tensor_pair(a: Tensor, b: Tensor) -> FireResult<(u64, u64)> {
    let ha = insert_tensor(a)?;
    match insert_tensor(b) {
        Ok(hb) => Ok((ha, hb)),
        Err(err) => {
            let _ = remove_tensor(ha);
            Err(err)
        }
    }
}

fn insert_tensor_triple(a: Tensor, b: Tensor, c: Tensor) -> FireResult<(u64, u64, u64)> {
    let (ha, hb) = insert_tensor_pair(a, b)?;
    match insert_tensor(c) {
        Ok(hc) => Ok((ha, hb, hc)),
        Err(err) => {
            let _ = remove_tensor(ha);
            let _ = remove_tensor(hb);
            Err(err)
        }
    }
}

fn check_disjoint_ranges(ranges: &[(&str, usize, usize)]) -> FireResult<()> {
    for i in 0..ranges.len() {
        let (na, a0, a_len) = ranges[i];
        let a1 = a0.checked_add(a_len).ok_or_else(|| {
            FireError::InvalidArgument(format!("Output pointer address overflow for '{na}'"))
        })?;
        for &(nb, b0, b_len) in &ranges[i + 1..] {
            let b1 = b0.checked_add(b_len).ok_or_else(|| {
                FireError::InvalidArgument(format!("Output pointer address overflow for '{nb}'"))
            })?;
            if a0 < b1 && b0 < a1 {
                return Err(FireError::InvalidArgument(format!(
                    "Overlapping output pointers for '{na}' and '{nb}'"
                )));
            }
        }
    }
    Ok(())
}

fn shape_2d_dims(shape: &Shape, op: &str) -> FireResult<(usize, usize)> {
    match shape.dims() {
        [rows, cols] => Ok((*rows, *cols)),
        _ => Err(FireError::ShapeMismatch(format!(
            "{op}: expected 2D shape, got {shape}"
        ))),
    }
}

/// Converts a 2D dense tensor `dense_id` into a `SparseBsrTensor` handle with blocksize
/// `(block_r, block_c)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_from_dense(
    dense_id: u64,
    block_r: usize,
    block_c: usize,
) -> u64 {
    catch_handle(|| {
        let dense = get_tensor(dense_id)?;
        SPARSE_BSR.insert(SparseBsrTensor::from_dense(&dense, (block_r, block_c))?)
    })
}

/// Constructs a 2D `SparseBsrTensor` handle from `(crow_id, col_id, values_id, rows, cols)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_new(
    crow_id: u64,
    col_id: u64,
    values_id: u64,
    rows: usize,
    cols: usize,
) -> u64 {
    catch_handle(|| {
        let crow = get_tensor(crow_id)?;
        let col = get_tensor(col_id)?;
        let vals = get_tensor(values_id)?;
        let shape = Shape::try_new(&[rows, cols])?;
        SPARSE_BSR.insert(SparseBsrTensor::new(crow, col, vals, shape)?)
    })
}

/// Materializes a `SparseBsrTensor` handle into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_to_dense(bsr_id: u64) -> u64 {
    catch_handle(|| {
        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        insert_tensor(bsr.to_dense()?)
    })
}

/// Exports cloned tensor handles (`crow_indices`, `col_indices`, `values`) and shape/blocksize
/// metadata from `SparseBsrTensor` `bsr_id` into caller-provided output pointers (`0` on success,
/// `-1` on error). Never leaks handles on validation or insertion failure.
///
/// # Safety
/// All seven output pointers must be non-null, disjoint, aligned, and writable for one scalar of
/// their respective type (may point to uninitialized memory).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_sparse_bsr_parts(
    bsr_id: u64,
    out_crow: *mut u64,
    out_col: *mut u64,
    out_values: *mut u64,
    out_rows: *mut usize,
    out_cols: *mut usize,
    out_br: *mut usize,
    out_bc: *mut usize,
) -> i32 {
    catch_status(|| {
        let u64_sz = validate_out_ptr(out_crow, 1, "out_crow")?;
        validate_out_ptr(out_col, 1, "out_col")?;
        validate_out_ptr(out_values, 1, "out_values")?;
        let usize_sz = validate_out_ptr(out_rows, 1, "out_rows")?;
        validate_out_ptr(out_cols, 1, "out_cols")?;
        validate_out_ptr(out_br, 1, "out_br")?;
        validate_out_ptr(out_bc, 1, "out_bc")?;
        check_disjoint_ranges(&[
            ("out_crow", out_crow as usize, u64_sz),
            ("out_col", out_col as usize, u64_sz),
            ("out_values", out_values as usize, u64_sz),
            ("out_rows", out_rows as usize, usize_sz),
            ("out_cols", out_cols as usize, usize_sz),
            ("out_br", out_br as usize, usize_sz),
            ("out_bc", out_bc as usize, usize_sz),
        ])?;

        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        let (rows, cols) = shape_2d_dims(bsr.shape(), "fire_w14_sparse_bsr_parts")?;
        let (br, bc) = bsr.blocksize();
        let (crow_h, col_h, vals_h) = insert_tensor_triple(
            bsr.crow_indices().clone(),
            bsr.col_indices().clone(),
            bsr.values().clone(),
        )?;

        // SAFETY: All seven output pointers were validated non-null, aligned, non-wrapping, and
        // mutually disjoint above; caller guarantees each is writable for one scalar.
        unsafe {
            write_out_scalar(out_crow, crow_h);
            write_out_scalar(out_col, col_h);
            write_out_scalar(out_values, vals_h);
            write_out_scalar(out_rows, rows);
            write_out_scalar(out_cols, cols);
            write_out_scalar(out_br, br);
            write_out_scalar(out_bc, bc);
        }
        Ok(())
    })
}

/// Computes differentiable BSR sparse-dense matrix multiplication `bsr @ dense`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_mm(bsr_id: u64, dense_id: u64) -> u64 {
    catch_handle(|| {
        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        let dense = get_tensor(dense_id)?;
        insert_tensor(bsr_mm(&bsr, &dense)?)
    })
}

/// Computes differentiable BSR matrix multiply-add `beta * bias + alpha * (bsr @ dense)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_addmm(
    bias_id: u64,
    bsr_id: u64,
    dense_id: u64,
    beta: f64,
    alpha: f64,
) -> u64 {
    catch_handle(|| {
        let bias = get_tensor(bias_id)?;
        let bsr = SPARSE_BSR.get_clone(bsr_id)?;
        let dense = get_tensor(dense_id)?;
        insert_tensor(bsr_addmm(&bias, &bsr, &dense, beta, alpha)?)
    })
}

/// Releases a `SparseBsrTensor` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsr_free(bsr_id: u64) -> i32 {
    catch_status(|| SPARSE_BSR.remove(bsr_id))
}

/// Converts a 2D dense tensor `dense_id` into a `SparseBscTensor` handle with blocksize
/// `(block_r, block_c)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_from_dense(
    dense_id: u64,
    block_r: usize,
    block_c: usize,
) -> u64 {
    catch_handle(|| {
        let dense = get_tensor(dense_id)?;
        SPARSE_BSC.insert(SparseBscTensor::from_dense(&dense, (block_r, block_c))?)
    })
}

/// Constructs a 2D `SparseBscTensor` handle from `(ccol_id, row_id, values_id, rows, cols)`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_new(
    ccol_id: u64,
    row_id: u64,
    values_id: u64,
    rows: usize,
    cols: usize,
) -> u64 {
    catch_handle(|| {
        let ccol = get_tensor(ccol_id)?;
        let row = get_tensor(row_id)?;
        let vals = get_tensor(values_id)?;
        let shape = Shape::try_new(&[rows, cols])?;
        SPARSE_BSC.insert(SparseBscTensor::new(ccol, row, vals, shape)?)
    })
}

/// Materializes a `SparseBscTensor` handle into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_to_dense(bsc_id: u64) -> u64 {
    catch_handle(|| {
        let bsc = SPARSE_BSC.get_clone(bsc_id)?;
        insert_tensor(bsc.to_dense()?)
    })
}

/// Exports cloned tensor handles (`ccol_indices`, `row_indices`, `values`) and shape/blocksize
/// metadata from `SparseBscTensor` `bsc_id` into caller-provided output pointers (`0` on success,
/// `-1` on error). Never leaks handles on validation or insertion failure.
///
/// # Safety
/// All seven output pointers must be non-null, disjoint, aligned, and writable for one scalar of
/// their respective type (may point to uninitialized memory).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_w14_sparse_bsc_parts(
    bsc_id: u64,
    out_ccol: *mut u64,
    out_row: *mut u64,
    out_values: *mut u64,
    out_rows: *mut usize,
    out_cols: *mut usize,
    out_br: *mut usize,
    out_bc: *mut usize,
) -> i32 {
    catch_status(|| {
        let u64_sz = validate_out_ptr(out_ccol, 1, "out_ccol")?;
        validate_out_ptr(out_row, 1, "out_row")?;
        validate_out_ptr(out_values, 1, "out_values")?;
        let usize_sz = validate_out_ptr(out_rows, 1, "out_rows")?;
        validate_out_ptr(out_cols, 1, "out_cols")?;
        validate_out_ptr(out_br, 1, "out_br")?;
        validate_out_ptr(out_bc, 1, "out_bc")?;
        check_disjoint_ranges(&[
            ("out_ccol", out_ccol as usize, u64_sz),
            ("out_row", out_row as usize, u64_sz),
            ("out_values", out_values as usize, u64_sz),
            ("out_rows", out_rows as usize, usize_sz),
            ("out_cols", out_cols as usize, usize_sz),
            ("out_br", out_br as usize, usize_sz),
            ("out_bc", out_bc as usize, usize_sz),
        ])?;

        let bsc = SPARSE_BSC.get_clone(bsc_id)?;
        let (rows, cols) = shape_2d_dims(bsc.shape(), "fire_w14_sparse_bsc_parts")?;
        let (br, bc) = bsc.blocksize();
        let (ccol_h, row_h, vals_h) = insert_tensor_triple(
            bsc.ccol_indices().clone(),
            bsc.row_indices().clone(),
            bsc.values().clone(),
        )?;

        // SAFETY: All seven output pointers were validated non-null, aligned, non-wrapping, and
        // mutually disjoint above; caller guarantees each is writable for one scalar.
        unsafe {
            write_out_scalar(out_ccol, ccol_h);
            write_out_scalar(out_row, row_h);
            write_out_scalar(out_values, vals_h);
            write_out_scalar(out_rows, rows);
            write_out_scalar(out_cols, cols);
            write_out_scalar(out_br, br);
            write_out_scalar(out_bc, bc);
        }
        Ok(())
    })
}

/// Computes differentiable BSC sparse-dense matrix multiplication `bsc @ dense`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_mm(bsc_id: u64, dense_id: u64) -> u64 {
    catch_handle(|| {
        let bsc = SPARSE_BSC.get_clone(bsc_id)?;
        let dense = get_tensor(dense_id)?;
        insert_tensor(bsc_mm(&bsc, &dense)?)
    })
}

/// Releases a `SparseBscTensor` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_bsc_free(bsc_id: u64) -> i32 {
    catch_status(|| SPARSE_BSC.remove(bsc_id))
}

/// Computes differentiable CSR sampled dense-dense matrix multiply-add
/// (`torch.sparse.sampled_addmm`), returning a new `SparseCsrTensor` handle in `handles.rs`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_sampled_addmm(
    csr_id: u64,
    mat1_id: u64,
    mat2_id: u64,
    beta: f64,
    alpha: f64,
) -> u64 {
    catch_handle(|| {
        let csr = with_sparse_csr(csr_id, |s| Ok(s.clone()))?;
        let mat1 = get_tensor(mat1_id)?;
        let mat2 = get_tensor(mat2_id)?;
        let out = sampled_addmm(&csr, &mat1, &mat2, beta, alpha)?;
        insert_sparse_csr(out)
    })
}

/// Packs a 2D dense tensor `dense_id` (`K % 4 == 0`) into a `2:4` `SparseSemiStructuredTensor`
/// handle (pruning each 4-element group to top-2 magnitude entries when `prune_to_2_4 != 0`).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_from_dense(dense_id: u64, prune_to_2_4: i32) -> u64 {
    catch_handle(|| {
        let dense = get_tensor(dense_id)?;
        SPARSE_SEMI.insert(SparseSemiStructuredTensor::from_dense(
            &dense,
            prune_to_2_4 != 0,
        )?)
    })
}

/// Decompresses a `2:4` `SparseSemiStructuredTensor` handle back into a dense 2D tensor handle.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_to_dense(semi_id: u64) -> u64 {
    catch_handle(|| {
        let semi = SPARSE_SEMI.get_clone(semi_id)?;
        insert_tensor(semi.to_dense()?)
    })
}

/// Exports cloned tensor handles (`compressed_values`, `metadata`) and logical shape `(rows, cols)`
/// from `SparseSemiStructuredTensor` `semi_id` (`0` on success, `-1` on error). Never leaks handles
/// on validation or insertion failure.
///
/// # Safety
/// All four output pointers must be non-null, disjoint, aligned, and writable for one scalar of
/// their respective type (may point to uninitialized memory).
#[no_mangle]
pub unsafe extern "C" fn fire_w14_sparse_semi_parts(
    semi_id: u64,
    out_comp: *mut u64,
    out_meta: *mut u64,
    out_rows: *mut usize,
    out_cols: *mut usize,
) -> i32 {
    catch_status(|| {
        let u64_sz = validate_out_ptr(out_comp, 1, "out_comp")?;
        validate_out_ptr(out_meta, 1, "out_meta")?;
        let usize_sz = validate_out_ptr(out_rows, 1, "out_rows")?;
        validate_out_ptr(out_cols, 1, "out_cols")?;
        check_disjoint_ranges(&[
            ("out_comp", out_comp as usize, u64_sz),
            ("out_meta", out_meta as usize, u64_sz),
            ("out_rows", out_rows as usize, usize_sz),
            ("out_cols", out_cols as usize, usize_sz),
        ])?;

        let semi = SPARSE_SEMI.get_clone(semi_id)?;
        let (rows, cols) = shape_2d_dims(semi.shape(), "fire_w14_sparse_semi_parts")?;
        let (comp_h, meta_h) =
            insert_tensor_pair(semi.compressed_values().clone(), semi.metadata().clone())?;

        // SAFETY: All four output pointers were validated non-null, aligned, non-wrapping, and
        // mutually disjoint above; caller guarantees each is writable for one scalar.
        unsafe {
            write_out_scalar(out_comp, comp_h);
            write_out_scalar(out_meta, meta_h);
            write_out_scalar(out_rows, rows);
            write_out_scalar(out_cols, cols);
        }
        Ok(())
    })
}

/// Computes differentiable `2:4` semi-structured sparse-dense matrix multiplication `semi @ rhs`.
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_mm(semi_id: u64, rhs_id: u64) -> u64 {
    catch_handle(|| {
        let semi = SPARSE_SEMI.get_clone(semi_id)?;
        let rhs = get_tensor(rhs_id)?;
        insert_tensor(semi_structured_mm(&semi, &rhs)?)
    })
}

/// Computes differentiable `2:4` semi-structured linear projection `input @ weight^T + bias`
/// (`bias_id == 0` omits bias).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_linear(
    input_id: u64,
    semi_weight_id: u64,
    bias_id: u64,
) -> u64 {
    catch_handle(|| {
        let inp = get_tensor(input_id)?;
        let semi = SPARSE_SEMI.get_clone(semi_weight_id)?;
        let bias = get_opt_tensor(bias_id)?;
        insert_tensor(semi_structured_linear(&inp, &semi, bias.as_ref())?)
    })
}

/// Releases a `SparseSemiStructuredTensor` handle (`0` on success, `-1` on error).
#[no_mangle]
pub extern "C" fn fire_w14_sparse_semi_free(semi_id: u64) -> i32 {
    catch_status(|| SPARSE_SEMI.remove(semi_id))
}

/// Computes fused `cross_entropy(15 * tanh(logits / 15), targets)` (`reduction`: `0=none, 1=mean, 2=sum`).
#[no_mangle]
pub extern "C" fn fire_softcap15_cross_entropy(
    logits: u64,
    targets: u64,
    ignore_index: i64,
    reduction: i32,
    label_smoothing: f32,
) -> u64 {
    catch_handle(|| {
        let tl = get_tensor(logits)?;
        let tt = get_tensor(targets)?;
        let red = match reduction {
            0 => ReductionMode::None,
            1 => ReductionMode::Mean,
            2 => ReductionMode::Sum,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown reduction mode code {reduction} (expected 0=none, 1=mean, 2=sum)"
                )));
            }
        };
        let opts = CrossEntropyOpts {
            ignore_index,
            reduction: red,
            label_smoothing,
        };
        insert_tensor(tl.softcap15_cross_entropy(&tt, opts)?)
    })
}

/// Runs embedding table lookup with fused output dtype cast (`out_dtype` code).
#[no_mangle]
pub extern "C" fn fire_embedding_cast(weight: u64, indices: u64, out_dtype: i32) -> u64 {
    catch_handle(|| {
        let w = get_tensor(weight)?;
        let idx = get_tensor(indices)?;
        let dt = decode_dtype(out_dtype)?;
        insert_tensor(w.embedding_cast(&idx, dt)?)
    })
}

/// Runs fused Q/K/V linear projections preserving FP32 master weights and weight gradients.
///
/// Writes the `K` and `V` output tensor handles into `*out_k` and `*out_v` and returns the `Q`
/// handle (`0` on error, rolling back all handles cleanly on partial failure).
///
/// # Safety
/// `out_k` and `out_v` must be non-null, disjoint, aligned, and writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_qkv_linear_fp32_grad(
    x: u64,
    wq: u64,
    wk: u64,
    wv: u64,
    out_k: *mut u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        let sz = validate_out_ptr(out_k, 1, "out_k")?;
        validate_out_ptr(out_v, 1, "out_v")?;
        check_disjoint_ranges(&[("out_k", out_k as usize, sz), ("out_v", out_v as usize, sz)])?;
        let tx = get_tensor(x)?;
        let twq = get_tensor(wq)?;
        let twk = get_tensor(wk)?;
        let twv = get_tensor(wv)?;
        let (q, k, v) = tx.qkv_linear_fp32_grad(&twq, &twk, &twv)?;
        let (hq, hk, hv) = insert_tensor_triple(q, k, v)?;
        // SAFETY: `out_k` and `out_v` were validated non-null, aligned, non-wrapping, and disjoint
        // above; caller guarantees each is writable for one `u64`.
        unsafe {
            write_out_scalar(out_k, hk);
            write_out_scalar(out_v, hv);
        }
        Ok(hq)
    })
}

/// Applies fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale.
///
/// Writes the `K` output handle to `*out_k` and returns the `Q` handle (`0` on error).
///
/// # Safety
/// `out_k` must be non-null, aligned, and writable for one `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_qk_rope_rms_norm(
    q: u64,
    k: u64,
    cos: u64,
    sin: u64,
    eps: f32,
    scale_q: f32,
    scale_k: f32,
    conj: i32,
    out_k: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_k, 1, "out_k")?;
        let tq = get_tensor(q)?;
        let tk = get_tensor(k)?;
        let tc = get_tensor(cos)?;
        let ts = get_tensor(sin)?;
        let (yq, yk) = tq.qk_rope_rms_norm(&tk, &tc, &ts, eps, scale_q, scale_k, conj != 0)?;
        let (hq, hk) = insert_tensor_pair(yq, yk)?;
        // SAFETY: `out_k` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees it is writable for one `u64`.
        unsafe { write_out_scalar(out_k, hk) };
        Ok(hq)
    })
}

/// Dynamically quantizes `x` into `fp8_dtype` (`F8E4M3Fn`/`F8E5M2`) with optional 2D transpose.
///
/// Writes the `[1] F32` inverse scale tensor handle to `*out_inv_scale` and returns the quantized
/// FP8 tensor handle (`0` on error).
///
/// # Safety
/// `out_inv_scale` must be non-null, aligned, and writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_fp8_quantize(
    x: u64,
    fp8_dtype: i32,
    transpose: i32,
    out_inv_scale: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_inv_scale, 1, "out_inv_scale")?;
        let tx = get_tensor(x)?;
        let dt = decode_dtype(fp8_dtype)?;
        let (q, inv_scale) = tx.fp8_quantize(dt, transpose != 0)?;
        let (hq, hs) = insert_tensor_pair(q, inv_scale)?;
        // SAFETY: `out_inv_scale` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees it is writable for one `u64`.
        unsafe { write_out_scalar(out_inv_scale, hs) };
        Ok(hq)
    })
}

/// Differentiable dynamic tensorwise FP8 linear projection `input @ weight^T + bias`.
///
/// Pass `bias == 0` for no bias and `out_dtype < 0` to inherit `x`'s dtype.
#[no_mangle]
pub extern "C" fn fire_fp8_linear(x: u64, weight: u64, bias: u64, out_dtype: i32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_tensor(weight)?;
        let tb = get_opt_tensor(bias)?;
        let dt_opt = if out_dtype < 0 {
            None
        } else {
            Some(decode_dtype(out_dtype)?)
        };
        insert_tensor(tx.fp8_linear(&tw, tb.as_ref(), dt_opt)?)
    })
}

/// Fused differentiable dynamic tensorwise FP8 Q/K/V linear projection.
///
/// Writes K and V tensor handles to `*out_k` and `*out_v` and returns the Q tensor handle (`0` on
/// error, rolling back all handles cleanly on partial failure).
///
/// # Safety
/// `out_k` and `out_v` must be non-null, disjoint, aligned, and writable for one `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_fp8_qkv_linear(
    x: u64,
    w_q: u64,
    w_k: u64,
    w_v: u64,
    out_k: *mut u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        let sz = validate_out_ptr(out_k, 1, "out_k")?;
        validate_out_ptr(out_v, 1, "out_v")?;
        check_disjoint_ranges(&[("out_k", out_k as usize, sz), ("out_v", out_v as usize, sz)])?;
        let tx = get_tensor(x)?;
        let twq = get_tensor(w_q)?;
        let twk = get_tensor(w_k)?;
        let twv = get_tensor(w_v)?;
        let (q, k, v) = tx.fp8_qkv_linear(&twq, &twk, &twv)?;
        let (hq, hk, hv) = insert_tensor_triple(q, k, v)?;
        // SAFETY: `out_k` and `out_v` were validated non-null, aligned, non-wrapping, and disjoint
        // above; caller guarantees each is writable for one `u64`.
        unsafe {
            write_out_scalar(out_k, hk);
            write_out_scalar(out_v, hv);
        }
        Ok(hq)
    })
}

/// Applies fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale using a device-resident
/// `cache_seqlens` (`[B]`, `I32`) offset cursor (`cache_seqlens == 0` delegates to
/// `qk_rope_rms_norm`).
///
/// Writes the `K` output handle to `*out_k` and returns the `Q` handle (`0` on error).
///
/// # Safety
/// `out_k` must be non-null, aligned, and writable for one `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_qk_rope_rms_norm_pos(
    q: u64,
    k: u64,
    cos: u64,
    sin: u64,
    cache_seqlens: u64,
    eps: f32,
    scale_q: f32,
    scale_k: f32,
    conj: i32,
    out_k: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_out_ptr(out_k, 1, "out_k")?;
        let tq = get_tensor(q)?;
        let tk = get_tensor(k)?;
        let tc = get_tensor(cos)?;
        let ts = get_tensor(sin)?;
        let (yq, yk) = if cache_seqlens == 0 {
            tq.qk_rope_rms_norm(&tk, &tc, &ts, eps, scale_q, scale_k, conj != 0)?
        } else {
            let tpos = get_tensor(cache_seqlens)?;
            tq.qk_rope_rms_norm_pos(&tk, &tc, &ts, &tpos, eps, scale_q, scale_k, conj != 0)?
        };
        let (hq, hk) = insert_tensor_pair(yq, yk)?;
        // SAFETY: `out_k` was validated non-null, aligned, and non-wrapping above; caller
        // guarantees it is writable for one `u64`.
        unsafe { write_out_scalar(out_k, hk) };
        Ok(hq)
    })
}

/// Runs FA3-compatible KV-cache attention in `[B, T, H, D]` layout with optional in-place
/// `k_new`/`v_new` append (`0` omits) at device-resident `cache_seqlens` (`[B]`, `I32`).
///
/// Pass `window_left < 0` for full causal attention and `has_scale == 0` for default `1/sqrt(D)`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_flash_attn_with_kvcache(
    q: u64,
    k_cache: u64,
    v_cache: u64,
    k_new: u64,
    v_new: u64,
    cache_seqlens: u64,
    causal: i32,
    window_left: i64,
    has_scale: i32,
    scale: f32,
) -> u64 {
    catch_handle(|| {
        let tq = get_tensor(q)?;
        let tkc = get_tensor(k_cache)?;
        let tvc = get_tensor(v_cache)?;
        let tkn = get_opt_tensor(k_new)?;
        let tvn = get_opt_tensor(v_new)?;
        let tpos = get_tensor(cache_seqlens)?;
        let scale_opt = if has_scale != 0 { Some(scale) } else { None };
        insert_tensor(tq.flash_attn_with_kvcache(
            &tkc,
            &tvc,
            tkn.as_ref(),
            tvn.as_ref(),
            &tpos,
            causal != 0,
            window_left,
            scale_opt,
        )?)
    })
}
