//! Block Compressed Sparse Row (`SparseBsrTensor`), Block Compressed Sparse Column
//! (`SparseBscTensor`), sampled dense-dense matrix multiply-add (`sampled_addmm`), and
//! `2:4` semi-structured sparsity (`SparseSemiStructuredTensor`).

use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::csr::SparseCsrTensor;
use crate::spmm::sparse_mm_csr;
use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, f32_vec_to_float_tensor,
    indices_from_usize, preferred_index_dtype, read_indices_le, scalar_tensor_like,
    validate_float_dtype, validate_index_dtype, validate_same_device, validate_same_dtype,
    with_five_views, with_four_views, with_three_views,
};

// ---------------------------------------------------------------------------
// Internal shared helpers
// ---------------------------------------------------------------------------

fn validate_supported_device(device: Device, op: &str) -> FireResult<()> {
    if !matches!(device, Device::Cpu | Device::Igpu | Device::Meta) {
        return Err(FireError::BackendUnavailable(format!(
            "{op}: device '{device}' is not supported (expected Cpu, Igpu, or Meta)"
        )));
    }
    Ok(())
}

fn f64_vec_to_float_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if device == Device::Meta {
        return Tensor::zeros(shape, dtype, Device::Meta);
    }
    if dtype == DType::F64 {
        Tensor::from_f64(vals, shape, device)
    } else {
        let v32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        f32_vec_to_float_tensor(&v32, shape, dtype, device)
    }
}

fn read_nonneg_indices(tensor: &Tensor, op: &str) -> FireResult<Vec<usize>> {
    match tensor.dtype() {
        DType::I32 => {
            let raw = tensor.to_i32_vec()?;
            let mut out = Vec::with_capacity(raw.len());
            for v in raw {
                let u = usize::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!("{op}: negative compressed pointer {v}"))
                })?;
                out.push(u);
            }
            Ok(out)
        }
        DType::I64 => {
            let raw = tensor.to_i64_vec()?;
            let mut out = Vec::with_capacity(raw.len());
            for v in raw {
                let u = usize::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!("{op}: negative compressed pointer {v}"))
                })?;
                out.push(u);
            }
            Ok(out)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: index tensor must have I32 or I64 dtype, got {other}"
        ))),
    }
}

fn validate_block_dims(
    shape: &Shape,
    r: usize,
    c: usize,
    op: &str,
) -> FireResult<(usize, usize, usize, usize)> {
    if shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: requires a 2D shape [M, K], got {shape}"
        )));
    }
    let _ = shape.checked_numel()?;
    if r == 0 || c == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: blocksize dimensions must be > 0, got ({r}, {c})"
        )));
    }
    let m = shape.dims()[0];
    let k = shape.dims()[1];
    if !m.is_multiple_of(r) || !k.is_multiple_of(c) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: shape {shape} is not divisible by blocksize ({r}, {c})"
        )));
    }
    Ok((m, k, m / r, k / c))
}

fn validate_compressed_ptrs(
    ptrs: &[usize],
    outer_len: usize,
    nnz: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    let expected_len = checked_add_usize(outer_len, 1, op)?;
    if ptrs.len() != expected_len {
        return Err(FireError::InvalidArgument(format!(
            "{op}: {label} length {} does not match expected {expected_len}",
            ptrs.len()
        )));
    }
    if ptrs[0] != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: {label}[0] must be 0, got {}",
            ptrs[0]
        )));
    }
    for (i, w) in ptrs.windows(2).enumerate() {
        if w[0] > w[1] {
            return Err(FireError::InvalidArgument(format!(
                "{op}: {label} must be non-decreasing, got {label}[{i}]={} > {label}[{}]={}",
                w[0],
                i + 1,
                w[1]
            )));
        }
    }
    if ptrs[outer_len] != nnz {
        return Err(FireError::InvalidArgument(format!(
            "{op}: {label}[{outer_len}] ({}) must equal nnz_blocks ({nnz})",
            ptrs[outer_len]
        )));
    }
    Ok(())
}

/// Validates in `O(outer + inner + nnz_blocks)` time via a stamp array that every compressed lane
/// has at most `inner_len` entries and contains no duplicate block coordinates.
fn validate_unique_lane_indices(
    ptrs: &[usize],
    minor: &[usize],
    inner_len: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if minor.is_empty() {
        return Ok(());
    }
    let mut seen = vec![0usize; inner_len];
    for (lane, w) in ptrs.windows(2).enumerate() {
        let start = w[0];
        let end = w[1];
        if end - start > inner_len {
            return Err(FireError::InvalidArgument(format!(
                "{op}: {label} lane {lane} has {} entries exceeding inner dimension {inner_len}",
                end - start
            )));
        }
        let stamp = checked_add_usize(lane, 1, op)?;
        for &idx in &minor[start..end] {
            let slot = seen.get_mut(idx).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "{op}: {label} index {idx} out of bounds for inner dimension {inner_len}"
                ))
            })?;
            if *slot == stamp {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: duplicate block coordinate ({lane}, {idx}) in {label}"
                )));
            }
            *slot = stamp;
        }
    }
    Ok(())
}

/// Inverts a compressed-major sparse structure `(ptr[outer+1], minor[nnz])` into the dual
/// compressed structure `(new_ptr[inner+1], new_minor[nnz], perm[nnz])` in `O(outer + inner + nnz)`
/// time via stable counting sort so each output lane's indices are non-decreasing.
fn invert_compressed_structure(
    outer_len: usize,
    inner_len: usize,
    ptr: &[usize],
    minor: &[usize],
    op: &str,
) -> FireResult<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let nnz = minor.len();
    let new_ptr_len = checked_add_usize(inner_len, 1, op)?;
    let mut counts = vec![0usize; inner_len];
    for &idx in minor {
        counts[idx] = checked_add_usize(counts[idx], 1, op)?;
    }
    let mut new_ptr = vec![0usize; new_ptr_len];
    for (i, &cnt) in counts.iter().enumerate() {
        new_ptr[i + 1] = checked_add_usize(new_ptr[i], cnt, op)?;
    }
    let mut next = new_ptr[..inner_len].to_vec();
    let mut new_minor = vec![0usize; nnz];
    let mut perm = vec![0usize; nnz];
    for (o, w) in ptr.windows(2).enumerate().take(outer_len) {
        let start = w[0];
        for (offset, &idx) in minor[start..w[1]].iter().enumerate() {
            let dst = next[idx];
            new_minor[dst] = o;
            perm[dst] = start + offset;
            next[idx] += 1;
        }
    }
    Ok((new_ptr, new_minor, perm))
}

fn validate_block_mm_operands(
    sp_shape: &Shape,
    sp_dtype: DType,
    sp_device: Device,
    dense: &Tensor,
    op: &str,
) -> FireResult<(usize, usize, usize, Shape)> {
    if sp_shape.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: sparse matrix must be 2D, got {sp_shape}"
        )));
    }
    if dense.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: dense right-hand side must be 2D [K, N], got {}",
            dense.shape()
        )));
    }
    let m = sp_shape.dims()[0];
    let k = sp_shape.dims()[1];
    let kb = dense.dims()[0];
    let n = dense.dims()[1];
    if k != kb {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: inner dimension mismatch ({sp_shape} vs {})",
            dense.shape()
        )));
    }
    validate_same_device(sp_device, dense.device(), op)?;
    validate_supported_device(sp_device, op)?;
    validate_same_dtype(sp_dtype, dense.dtype(), op)?;
    validate_float_dtype(sp_dtype, op)?;
    let out_shape = Shape::try_new(&[m, n])?;
    Ok((m, k, n, out_shape))
}

// ---------------------------------------------------------------------------
// 1. SparseBsrTensor, bsr_mm, bsr_addmm
// ---------------------------------------------------------------------------

/// Two-dimensional block-sparse matrix stored in Block Compressed Sparse Row (`BSR`) format.
///
/// Stores `crow_indices` (`I64 [M/R + 1]`), `col_indices` (`I64 [nnz_blocks]`), floating-point
/// `values` (`[nnz_blocks, R, C]`), and logical 2D `shape = [M, K]` where `M % R == 0` and
/// `K % C == 0`.
#[derive(Debug, Clone)]
pub struct SparseBsrTensor {
    crow_indices: Tensor,
    col_indices: Tensor,
    values: Tensor,
    shape: Shape,
}

impl SparseBsrTensor {
    /// Constructs a 2D BSR sparse tensor after validating shapes, blocksize divisibility,
    /// dtypes, device consistency, monotonic `crow_indices`, `crow[0] == 0`,
    /// `crow[M/R] == nnz_blocks`, and block column bounds `0 <= col < K/C`.
    pub fn new(
        crow_indices: Tensor,
        col_indices: Tensor,
        values: Tensor,
        shape: Shape,
    ) -> FireResult<Self> {
        let op = "SparseBsrTensor::new";
        if values.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects 3D values of shape [nnz_blocks, R, C], got {}",
                values.shape()
            )));
        }
        let nnz_blocks = values.dims()[0];
        let r = values.dims()[1];
        let c = values.dims()[2];
        let (_m, _k, mb, kb) = validate_block_dims(&shape, r, c, op)?;
        let expected_crow_len = checked_add_usize(mb, 1, op)?;

        if crow_indices.rank() != 1 || crow_indices.dims()[0] != expected_crow_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects crow_indices of shape [{expected_crow_len}], got {}",
                crow_indices.shape()
            )));
        }
        if col_indices.rank() != 1 || col_indices.dims()[0] != nnz_blocks {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects col_indices of shape [{nnz_blocks}], got {}",
                col_indices.shape()
            )));
        }

        validate_index_dtype(crow_indices.dtype(), op)?;
        validate_index_dtype(col_indices.dtype(), op)?;
        if crow_indices.dtype() != col_indices.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: crow_indices ({}) and col_indices ({}) must have the same dtype",
                crow_indices.dtype(),
                col_indices.dtype()
            )));
        }
        validate_float_dtype(values.dtype(), op)?;
        validate_same_device(crow_indices.device(), col_indices.device(), op)?;
        validate_same_device(crow_indices.device(), values.device(), op)?;
        validate_supported_device(values.device(), op)?;

        let device = values.device();
        if device != Device::Meta {
            record_host_fallback(device);
            let crow = read_nonneg_indices(&crow_indices, op)?;
            validate_compressed_ptrs(&crow, mb, nnz_blocks, op, "crow_indices")?;
            if nnz_blocks > 0 {
                let cols = col_indices.to_index_usize_vec(kb, op)?;
                validate_unique_lane_indices(&crow, &cols, kb, op, "col_indices")?;
            }
        }

        Ok(Self {
            crow_indices,
            col_indices,
            values,
            shape,
        })
    }

    pub(crate) fn from_validated_parts(
        crow_indices: Tensor,
        col_indices: Tensor,
        values: Tensor,
        shape: Shape,
    ) -> Self {
        Self {
            crow_indices,
            col_indices,
            values,
            shape,
        }
    }

    fn extract_structure(&self, op: &str) -> FireResult<(Vec<usize>, Vec<usize>)> {
        let (r, c) = self.blocksize();
        let mb = self.shape.dims()[0] / r;
        let kb = self.shape.dims()[1] / c;
        let nnz_blocks = self.nnz_blocks();
        let crow = read_indices_le(&self.crow_indices, nnz_blocks, op)?;
        validate_compressed_ptrs(&crow, mb, nnz_blocks, op, "crow_indices")?;
        let cols = if nnz_blocks == 0 {
            Vec::new()
        } else {
            self.col_indices.to_index_usize_vec(kb, op)?
        };
        Ok((crow, cols))
    }

    /// Returns the `[M/R + 1]` compressed block-row pointer tensor.
    #[inline]
    pub fn crow_indices(&self) -> &Tensor {
        &self.crow_indices
    }

    /// Returns the `[nnz_blocks]` block-column index tensor.
    #[inline]
    pub fn col_indices(&self) -> &Tensor {
        &self.col_indices
    }

    /// Returns the `[nnz_blocks, R, C]` floating-point block values tensor.
    #[inline]
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    /// Returns the logical 2D matrix shape `[M, K]`.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the `(R, C)` block dimensions.
    #[inline]
    pub fn blocksize(&self) -> (usize, usize) {
        (self.values.dims()[1], self.values.dims()[2])
    }

    /// Returns the floating-point element dtype of `values`.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }

    /// Returns the backing compute device.
    #[inline]
    pub fn device(&self) -> Device {
        self.values.device()
    }

    /// Returns the number of stored non-zero blocks (`values.dims()[0]`).
    #[inline]
    pub fn nnz_blocks(&self) -> usize {
        self.values.dims()[0]
    }

    /// Converts a 2D dense tensor `[M, K]` into a [`SparseBsrTensor`] with `blocksize = (R, C)`,
    /// retaining every block containing at least one non-zero element (`val != 0.0`) and
    /// preserving autograd gradients wrt `dense`.
    ///
    /// Supports `F32`, `F64`, `F16`, and `BF16` on `Device::Cpu`, `Device::Igpu`, and `Device::Meta`.
    pub fn from_dense(dense: &Tensor, blocksize: (usize, usize)) -> FireResult<Self> {
        let op = "SparseBsrTensor::from_dense";
        let (r, c) = blocksize;
        let (m, k, mb, kb) = validate_block_dims(dense.shape(), r, c, op)?;
        let dtype = dense.dtype();
        let device = dense.device();
        validate_float_dtype(dtype, op)?;
        validate_supported_device(device, op)?;

        let crow_len = checked_add_usize(mb, 1, op)?;
        let shape = Shape::new(&[m, k]);
        let total = dense.shape().checked_numel()?;

        if device == Device::Meta || total == 0 {
            let crow_indices = Tensor::zeros(&[crow_len], DType::I64, device)?;
            let col_indices = Tensor::zeros(&[0], DType::I64, device)?;
            let empty_vals = Tensor::zeros(&[0, r, c], dtype, device)?;
            let values = attach_zero_grad_like(dense, empty_vals)?;
            return Ok(Self {
                crow_indices,
                col_indices,
                values,
                shape,
            });
        }

        record_host_fallback(device);
        let need_grad = is_grad_enabled() && dense.requires_grad();
        let data = no_grad(|| dense.to_f64_vec())?;
        let mut crow = vec![0usize; crow_len];
        let mut cols = Vec::new();
        let mut flat_indices = Vec::new();
        let mut vals_f64: Vec<f64> = Vec::new();

        for br in 0..mb {
            let row_base = br * r;
            for bc in 0..kb {
                let col_base = bc * c;
                let mut has_nz = false;
                'scan: for dr in 0..r {
                    let off = (row_base + dr) * k + col_base;
                    for dc in 0..c {
                        if data[off + dc] != 0.0 {
                            has_nz = true;
                            break 'scan;
                        }
                    }
                }
                if has_nz {
                    cols.push(bc);
                    for dr in 0..r {
                        let off = (row_base + dr) * k + col_base;
                        for dc in 0..c {
                            if need_grad {
                                flat_indices.push(off + dc);
                            } else {
                                vals_f64.push(data[off + dc]);
                            }
                        }
                    }
                }
            }
            crow[br + 1] = cols.len();
        }

        let nnz_blocks = cols.len();
        let crow_indices = indices_from_usize(&crow, &[crow_len], DType::I64, device, op)?;
        let col_indices = indices_from_usize(&cols, &[nnz_blocks], DType::I64, device, op)?;

        let values = if nnz_blocks == 0 {
            let empty = Tensor::zeros(&[0, r, c], dtype, device)?;
            attach_zero_grad_like(dense, empty)?
        } else if need_grad {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor =
                indices_from_usize(&flat_indices, &[flat_indices.len()], f_dtype, device, op)?;
            dense
                .reshape(&[total])?
                .index_select(0, &flat_tensor)?
                .reshape(&[nnz_blocks, r, c])?
        } else {
            f64_vec_to_float_tensor(&vals_f64, &[nnz_blocks, r, c], dtype, device)?
        };

        Ok(Self {
            crow_indices,
            col_indices,
            values,
            shape,
        })
    }

    /// Materializes this BSR tensor into a dense `[M, K]` tensor, preserving autograd gradients
    /// wrt `self.values()`.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        let op = "SparseBsrTensor::to_dense";
        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let (r, c) = self.blocksize();
        let mb = m / r;
        let total = self.shape.checked_numel()?;
        let dtype = self.dtype();
        let device = self.device();
        let nnz_blocks = self.nnz_blocks();

        if device == Device::Meta || nnz_blocks == 0 || total == 0 {
            let zeros = Tensor::zeros(&[m, k], dtype, device)?;
            return attach_zero_grad_like(&self.values, zeros);
        }

        record_host_fallback(device);
        let (crow, cols) = self.extract_structure(op)?;
        let block_elems = checked_mul_usize(r, c, op)?;
        let val_numel = checked_mul_usize(nnz_blocks, block_elems, op)?;

        let mut flat_indices = Vec::with_capacity(val_numel);
        for br in 0..mb {
            let row_base = br * r;
            for &bc in &cols[crow[br]..crow[br + 1]] {
                let col_base = bc * c;
                for dr in 0..r {
                    let row_off = checked_mul_usize(row_base + dr, k, op)?;
                    let base = checked_add_usize(row_off, col_base, op)?;
                    for dc in 0..c {
                        flat_indices.push(base + dc);
                    }
                }
            }
        }

        let vals = no_grad(|| self.values.to_f64_vec())?;
        let mut dense = vec![0.0f64; total];
        for (&flat, &v) in flat_indices.iter().zip(&vals) {
            dense[flat] += v;
        }
        let dense_raw = f64_vec_to_float_tensor(&dense, &[m, k], dtype, device)?;

        if is_grad_enabled() && self.values.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor = indices_from_usize(&flat_indices, &[val_numel], f_dtype, device, op)?;
            apply_custom_function_multi(
                std::slice::from_ref(&self.values),
                dense_raw,
                std::slice::from_ref(&flat_tensor),
                Arc::new(move |saved, grad_out| {
                    let g_vals = grad_out
                        .reshape(&[total])?
                        .index_select(0, &saved[0])?
                        .reshape(&[nnz_blocks, r, c])?;
                    Ok(vec![Some(g_vals)])
                }),
            )
        } else {
            Ok(dense_raw)
        }
    }

    /// Converts this BSR tensor into BSC format (`[M, K]`, same `blocksize`) in
    /// `O(M/R + K/C + nnz_blocks)` time, preserving autograd gradients wrt `self.values()`.
    pub fn to_bsc(&self) -> FireResult<SparseBscTensor> {
        let op = "SparseBsrTensor::to_bsc";
        let (r, c) = self.blocksize();
        let mb = self.shape.dims()[0] / r;
        let kb = self.shape.dims()[1] / c;
        let ccol_len = checked_add_usize(kb, 1, op)?;
        let nnz_blocks = self.nnz_blocks();
        let device = self.device();

        if nnz_blocks == 0 {
            let ccol_indices = Tensor::zeros(&[ccol_len], DType::I64, device)?;
            let row_indices = Tensor::zeros(&[0], DType::I64, device)?;
            return Ok(SparseBscTensor::from_validated_parts(
                ccol_indices,
                row_indices,
                self.values.clone(),
                self.shape.clone(),
            ));
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires materialized indices on a non-Meta device when nnz_blocks > 0"
            )));
        }

        record_host_fallback(device);
        let (crow, cols) = self.extract_structure(op)?;
        let (ccol, rows, perm) = invert_compressed_structure(mb, kb, &crow, &cols, op)?;

        let ccol_indices = indices_from_usize(&ccol, &[ccol_len], DType::I64, device, op)?;
        let row_indices = indices_from_usize(&rows, &[nnz_blocks], DType::I64, device, op)?;
        let perm_dtype = preferred_index_dtype(nnz_blocks);
        let perm_tensor = indices_from_usize(&perm, &[nnz_blocks], perm_dtype, device, op)?;
        let values_bsc = self.values.index_select(0, &perm_tensor)?;

        Ok(SparseBscTensor::from_validated_parts(
            ccol_indices,
            row_indices,
            values_bsc,
            self.shape.clone(),
        ))
    }

    /// Transposes this 2D BSR matrix (`[M, K]` with blocksize `(R, C)` -> `[K, M]` with blocksize
    /// `(C, R)`), preserving autograd gradients wrt `self.values()`.
    pub fn transpose_2d(&self) -> FireResult<Self> {
        let op = "SparseBsrTensor::transpose_2d";
        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let (r, c) = self.blocksize();
        let mb = m / r;
        let kb = k / c;
        let crow_t_len = checked_add_usize(kb, 1, op)?;
        let nnz_blocks = self.nnz_blocks();
        let device = self.device();
        let out_shape = Shape::new(&[k, m]);

        if nnz_blocks == 0 {
            let crow_indices = Tensor::zeros(&[crow_t_len], DType::I64, device)?;
            let col_indices = Tensor::zeros(&[0], DType::I64, device)?;
            let values_t = self.values.transpose(1, 2)?;
            return Ok(Self {
                crow_indices,
                col_indices,
                values: values_t,
                shape: out_shape,
            });
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires materialized indices on a non-Meta device when nnz_blocks > 0"
            )));
        }

        record_host_fallback(device);
        let (crow, cols) = self.extract_structure(op)?;
        let (crow_t, col_t, perm) = invert_compressed_structure(mb, kb, &crow, &cols, op)?;

        let crow_indices = indices_from_usize(&crow_t, &[crow_t_len], DType::I64, device, op)?;
        let col_indices = indices_from_usize(&col_t, &[nnz_blocks], DType::I64, device, op)?;
        let perm_dtype = preferred_index_dtype(nnz_blocks);
        let perm_tensor = indices_from_usize(&perm, &[nnz_blocks], perm_dtype, device, op)?;
        let values_t = self.values.index_select(0, &perm_tensor)?.transpose(1, 2)?;

        Ok(Self {
            crow_indices,
            col_indices,
            values: values_t,
            shape: out_shape,
        })
    }
}

/// Computes BSR block SDDMM for `bsr_mm` backward wrt `bsr.values()`:
/// `grad_values[p, dr, dc] = sum_j grad_out[br*R + dr, j] * dense[bc*C + dc, j]`.
#[allow(clippy::too_many_arguments)]
fn sddmm_bsr(
    crow_indices: &Tensor,
    col_indices: &Tensor,
    grad_out: &Tensor,
    dense: &Tensor,
    m: usize,
    k: usize,
    r: usize,
    c: usize,
) -> FireResult<Tensor> {
    let op = "bsr_mm backward";
    let mb = m / r;
    let kb = k / c;
    let n = grad_out.dims()[1];
    let nnz_blocks = col_indices.dims()[0];
    let dtype = grad_out.dtype();
    let device = grad_out.device();

    if device == Device::Meta || nnz_blocks == 0 || m == 0 || k == 0 || n == 0 {
        return Tensor::zeros(&[nnz_blocks, r, c], dtype, device);
    }

    record_host_fallback(device);
    let crow = read_indices_le(crow_indices, nnz_blocks, op)?;
    validate_compressed_ptrs(&crow, mb, nnz_blocks, op, "crow_indices")?;

    // Differentiable path for higher-order autograd (`create_graph = true`).
    if is_grad_enabled() && (grad_out.requires_grad() || dense.requires_grad()) {
        let mut block_rows = Vec::with_capacity(nnz_blocks);
        for (br, w) in crow.windows(2).enumerate() {
            block_rows.resize(block_rows.len() + (w[1] - w[0]), br);
        }
        let br_dtype = preferred_index_dtype(mb);
        let br_tensor = indices_from_usize(&block_rows, &[nnz_blocks], br_dtype, device, op)?;
        let g_blocks = grad_out.reshape(&[mb, r, n])?.index_select(0, &br_tensor)?;
        let b_blocks = dense.reshape(&[kb, c, n])?.index_select(0, col_indices)?;
        return g_blocks.bmm(&b_blocks.transpose(1, 2)?);
    }

    let cols = col_indices.to_index_usize_vec(kb, op)?;
    let block_elems = checked_mul_usize(r, c, op)?;
    let out_numel = checked_mul_usize(nnz_blocks, block_elems, op)?;
    let go = no_grad(|| grad_out.to_f64_vec())?;
    let b = no_grad(|| dense.to_f64_vec())?;
    let mut out = vec![0.0f64; out_numel];

    for br in 0..mb {
        let row_base = br * r;
        let start = crow[br];
        for (offset, &bc) in cols[start..crow[br + 1]].iter().enumerate() {
            let p = start + offset;
            let col_base = bc * c;
            let out_base = p * block_elems;
            for dr in 0..r {
                let g_start = (row_base + dr) * n;
                let g_row = &go[g_start..g_start + n];
                for dc in 0..c {
                    let b_start = (col_base + dc) * n;
                    let b_row = &b[b_start..b_start + n];
                    let mut acc = 0.0f64;
                    for (&gv, &bv) in g_row.iter().zip(b_row) {
                        acc += gv * bv;
                    }
                    out[out_base + dr * c + dc] = acc;
                }
            }
        }
    }
    f64_vec_to_float_tensor(&out, &[nnz_blocks, r, c], dtype, device)
}

/// Differentiable BSR sparse-dense matrix multiplication (`[M, K]_bsr @ [K, N]_dense -> [M, N]`).
///
/// Computes exact gradients wrt both `bsr.values()` and `dense`, supporting `F32`, `F64`, `F16`,
/// and `BF16` on `Device::Cpu`, `Device::Igpu`, and `Device::Meta`.
pub fn bsr_mm(bsr: &SparseBsrTensor, dense: &Tensor) -> FireResult<Tensor> {
    let op = "bsr_mm";
    let (m, k, n, out_shape) =
        validate_block_mm_operands(bsr.shape(), bsr.dtype(), bsr.device(), dense, op)?;
    let (r, c) = bsr.blocksize();
    let mb = m / r;
    let nnz_blocks = bsr.nnz_blocks();
    let dtype = bsr.dtype();
    let device = bsr.device();
    let values_req = bsr.values().requires_grad();
    let dense_req = dense.requires_grad();

    if device == Device::Meta || nnz_blocks == 0 || m == 0 || k == 0 || n == 0 {
        let raw = Tensor::zeros(&[m, n], dtype, device)?;
        if !is_grad_enabled() || !(values_req || dense_req) {
            return Ok(raw);
        }
        return apply_custom_function_multi(
            &[bsr.values().clone(), dense.clone()],
            raw,
            &[],
            Arc::new(move |_saved, _grad_out| {
                let gv = values_req
                    .then(|| Tensor::zeros(&[nnz_blocks, r, c], dtype, device))
                    .transpose()?;
                let gd = dense_req
                    .then(|| Tensor::zeros(&[k, n], dtype, device))
                    .transpose()?;
                Ok(vec![gv, gd])
            }),
        );
    }

    let out_buf = with_four_views(
        bsr.crow_indices(),
        bsr.col_indices(),
        bsr.values(),
        dense,
        |vcrow, vcol, vval, vb| fire_backend::run_bsr_spmm(vcrow, vcol, vval, vb, mb, r, c, n),
    )?;
    let out_raw = Tensor::from_storage_buffer(out_buf, out_shape, dtype);

    if !is_grad_enabled() || !(values_req || dense_req) {
        return Ok(out_raw);
    }

    let mut saved = Vec::with_capacity(4);
    saved.push(bsr.crow_indices().clone());
    saved.push(bsr.col_indices().clone());
    let values_slot = if dense_req {
        let slot = saved.len();
        saved.push(bsr.values().clone());
        Some(slot)
    } else {
        None
    };
    let dense_slot = if values_req {
        let slot = saved.len();
        saved.push(dense.clone());
        Some(slot)
    } else {
        None
    };

    apply_custom_function_multi(
        &[bsr.values().clone(), dense.clone()],
        out_raw,
        &saved,
        Arc::new(move |saved_t, grad_out| {
            let crow_t = &saved_t[0];
            let col_t = &saved_t[1];

            let grad_values = match dense_slot {
                Some(di) => Some(sddmm_bsr(
                    crow_t,
                    col_t,
                    grad_out,
                    &saved_t[di],
                    m,
                    k,
                    r,
                    c,
                )?),
                None => None,
            };

            let grad_dense = match values_slot {
                Some(vi) => {
                    let bsr_saved = SparseBsrTensor::from_validated_parts(
                        crow_t.clone(),
                        col_t.clone(),
                        saved_t[vi].clone(),
                        Shape::new(&[m, k]),
                    );
                    let bsr_t = bsr_saved.transpose_2d()?;
                    Some(bsr_mm(&bsr_t, grad_out)?)
                }
                None => None,
            };

            Ok(vec![grad_values, grad_dense])
        }),
    )
}

/// Differentiable BSR matrix multiply-add `beta * input + alpha * (bsr @ dense)`.
///
/// Supports broadcasting `input` to `[M, N]`, short-circuits `beta == 0.0` so non-finite entries
/// in `input` do not pollute the output, and preserves autograd gradients wrt `input`,
/// `bsr.values()`, and `dense`.
pub fn bsr_addmm(
    input: &Tensor,
    bsr: &SparseBsrTensor,
    dense: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    let op = "bsr_addmm";
    let (_m, _k, _n, out_shape) =
        validate_block_mm_operands(bsr.shape(), bsr.dtype(), bsr.device(), dense, op)?;
    validate_same_device(input.device(), bsr.device(), op)?;
    validate_same_dtype(input.dtype(), bsr.dtype(), op)?;

    let bc_shape = Shape::broadcast(input.shape(), &out_shape)?;
    if bc_shape != out_shape {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: input shape {} cannot broadcast to output shape {out_shape}",
            input.shape()
        )));
    }

    let dtype = bsr.dtype();
    let device = bsr.device();
    let in_req = input.requires_grad();
    let val_req = bsr.values().requires_grad();
    let dense_req = dense.requires_grad();

    if alpha == 0.0 {
        if beta == 0.0 {
            let raw = Tensor::zeros(out_shape.dims(), dtype, device)?;
            if is_grad_enabled() && (in_req || val_req || dense_req) {
                let in_dims = input.dims().to_vec();
                let val_dims = bsr.values().dims().to_vec();
                let dense_dims = dense.dims().to_vec();
                return apply_custom_function_multi(
                    &[input.clone(), bsr.values().clone(), dense.clone()],
                    raw,
                    &[],
                    Arc::new(move |_saved, _grad_out| {
                        let g_in = in_req
                            .then(|| Tensor::zeros(&in_dims, dtype, device))
                            .transpose()?;
                        let g_val = val_req
                            .then(|| Tensor::zeros(&val_dims, dtype, device))
                            .transpose()?;
                        let g_dense = dense_req
                            .then(|| Tensor::zeros(&dense_dims, dtype, device))
                            .transpose()?;
                        Ok(vec![g_in, g_val, g_dense])
                    }),
                );
            }
            return Ok(raw);
        }

        let scaled_input = if beta == 1.0 {
            input.clone()
        } else {
            let b = scalar_tensor_like(beta, input)?;
            input.mul(&b)?
        };
        let base = scaled_input.expand(out_shape.dims())?.clone_tensor()?;
        if is_grad_enabled() && (val_req || dense_req) {
            let base_req = base.requires_grad();
            let val_dims = bsr.values().dims().to_vec();
            let dense_dims = dense.dims().to_vec();
            let raw = base.detach();
            return apply_custom_function_multi(
                &[base, bsr.values().clone(), dense.clone()],
                raw,
                &[],
                Arc::new(move |_saved, grad_out| {
                    let g_base = base_req.then(|| grad_out.clone());
                    let g_val = val_req
                        .then(|| Tensor::zeros(&val_dims, dtype, device))
                        .transpose()?;
                    let g_dense = dense_req
                        .then(|| Tensor::zeros(&dense_dims, dtype, device))
                        .transpose()?;
                    Ok(vec![g_base, g_val, g_dense])
                }),
            );
        }
        return Ok(base);
    }

    let mm = bsr_mm(bsr, dense)?;
    let scaled_mm = if alpha == 1.0 {
        mm
    } else {
        let a = scalar_tensor_like(alpha, &mm)?;
        mm.mul(&a)?
    };

    if beta == 0.0 {
        if is_grad_enabled() && input.requires_grad() {
            let in_dims = input.dims().to_vec();
            let in_dtype = input.dtype();
            let in_device = input.device();
            let mm_req = scaled_mm.requires_grad();
            let raw = scaled_mm.detach();
            return apply_custom_function_multi(
                &[input.clone(), scaled_mm],
                raw,
                &[],
                Arc::new(move |_saved, grad_out| {
                    let g_in = Tensor::zeros(&in_dims, in_dtype, in_device)?;
                    let g_mm = mm_req.then(|| grad_out.clone());
                    Ok(vec![Some(g_in), g_mm])
                }),
            );
        }
        return Ok(scaled_mm);
    }

    let scaled_input = if beta == 1.0 {
        input.clone()
    } else {
        let b = scalar_tensor_like(beta, input)?;
        input.mul(&b)?
    };
    scaled_input.add(&scaled_mm)
}

// ---------------------------------------------------------------------------
// 2. SparseBscTensor and bsc_mm
// ---------------------------------------------------------------------------

/// Two-dimensional block-sparse matrix stored in Block Compressed Sparse Column (`BSC`) format.
///
/// Stores `ccol_indices` (`I64 [K/C + 1]`), `row_indices` (`I64 [nnz_blocks]`), floating-point
/// `values` (`[nnz_blocks, R, C]`), and logical 2D `shape = [M, K]` where `M % R == 0` and
/// `K % C == 0`.
#[derive(Debug, Clone)]
pub struct SparseBscTensor {
    ccol_indices: Tensor,
    row_indices: Tensor,
    values: Tensor,
    shape: Shape,
}

impl SparseBscTensor {
    /// Constructs a 2D BSC sparse tensor after validating shapes, blocksize divisibility,
    /// dtypes, device consistency, monotonic `ccol_indices`, `ccol[0] == 0`,
    /// `ccol[K/C] == nnz_blocks`, and block row bounds `0 <= row < M/R`.
    pub fn new(
        ccol_indices: Tensor,
        row_indices: Tensor,
        values: Tensor,
        shape: Shape,
    ) -> FireResult<Self> {
        let op = "SparseBscTensor::new";
        if values.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects 3D values of shape [nnz_blocks, R, C], got {}",
                values.shape()
            )));
        }
        let nnz_blocks = values.dims()[0];
        let r = values.dims()[1];
        let c = values.dims()[2];
        let (_m, _k, mb, kb) = validate_block_dims(&shape, r, c, op)?;
        let expected_ccol_len = checked_add_usize(kb, 1, op)?;

        if ccol_indices.rank() != 1 || ccol_indices.dims()[0] != expected_ccol_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects ccol_indices of shape [{expected_ccol_len}], got {}",
                ccol_indices.shape()
            )));
        }
        if row_indices.rank() != 1 || row_indices.dims()[0] != nnz_blocks {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expects row_indices of shape [{nnz_blocks}], got {}",
                row_indices.shape()
            )));
        }

        validate_index_dtype(ccol_indices.dtype(), op)?;
        validate_index_dtype(row_indices.dtype(), op)?;
        if ccol_indices.dtype() != row_indices.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: ccol_indices ({}) and row_indices ({}) must have the same dtype",
                ccol_indices.dtype(),
                row_indices.dtype()
            )));
        }
        validate_float_dtype(values.dtype(), op)?;
        validate_same_device(ccol_indices.device(), row_indices.device(), op)?;
        validate_same_device(ccol_indices.device(), values.device(), op)?;
        validate_supported_device(values.device(), op)?;

        let device = values.device();
        if device != Device::Meta {
            record_host_fallback(device);
            let ccol = read_nonneg_indices(&ccol_indices, op)?;
            validate_compressed_ptrs(&ccol, kb, nnz_blocks, op, "ccol_indices")?;
            if nnz_blocks > 0 {
                let rows = row_indices.to_index_usize_vec(mb, op)?;
                validate_unique_lane_indices(&ccol, &rows, mb, op, "row_indices")?;
            }
        }

        Ok(Self {
            ccol_indices,
            row_indices,
            values,
            shape,
        })
    }

    pub(crate) fn from_validated_parts(
        ccol_indices: Tensor,
        row_indices: Tensor,
        values: Tensor,
        shape: Shape,
    ) -> Self {
        Self {
            ccol_indices,
            row_indices,
            values,
            shape,
        }
    }

    fn extract_structure(&self, op: &str) -> FireResult<(Vec<usize>, Vec<usize>)> {
        let (r, c) = self.blocksize();
        let mb = self.shape.dims()[0] / r;
        let kb = self.shape.dims()[1] / c;
        let nnz_blocks = self.nnz_blocks();
        let ccol = read_indices_le(&self.ccol_indices, nnz_blocks, op)?;
        validate_compressed_ptrs(&ccol, kb, nnz_blocks, op, "ccol_indices")?;
        let rows = if nnz_blocks == 0 {
            Vec::new()
        } else {
            self.row_indices.to_index_usize_vec(mb, op)?
        };
        Ok((ccol, rows))
    }

    /// Returns the `[K/C + 1]` compressed block-column pointer tensor.
    #[inline]
    pub fn ccol_indices(&self) -> &Tensor {
        &self.ccol_indices
    }

    /// Returns the `[nnz_blocks]` block-row index tensor.
    #[inline]
    pub fn row_indices(&self) -> &Tensor {
        &self.row_indices
    }

    /// Returns the `[nnz_blocks, R, C]` floating-point block values tensor.
    #[inline]
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    /// Returns the logical 2D matrix shape `[M, K]`.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the `(R, C)` block dimensions.
    #[inline]
    pub fn blocksize(&self) -> (usize, usize) {
        (self.values.dims()[1], self.values.dims()[2])
    }

    /// Returns the floating-point element dtype of `values`.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.values.dtype()
    }

    /// Returns the backing compute device.
    #[inline]
    pub fn device(&self) -> Device {
        self.values.device()
    }

    /// Returns the number of stored non-zero blocks (`values.dims()[0]`).
    #[inline]
    pub fn nnz_blocks(&self) -> usize {
        self.values.dims()[0]
    }

    /// Converts a 2D dense tensor `[M, K]` into a [`SparseBscTensor`] with `blocksize = (R, C)`,
    /// retaining every block containing at least one non-zero element (`val != 0.0`) and
    /// preserving autograd gradients wrt `dense`.
    pub fn from_dense(dense: &Tensor, blocksize: (usize, usize)) -> FireResult<Self> {
        let op = "SparseBscTensor::from_dense";
        let (r, c) = blocksize;
        let (m, k, mb, kb) = validate_block_dims(dense.shape(), r, c, op)?;
        let dtype = dense.dtype();
        let device = dense.device();
        validate_float_dtype(dtype, op)?;
        validate_supported_device(device, op)?;

        let ccol_len = checked_add_usize(kb, 1, op)?;
        let shape = Shape::new(&[m, k]);
        let total = dense.shape().checked_numel()?;

        if device == Device::Meta || total == 0 {
            let ccol_indices = Tensor::zeros(&[ccol_len], DType::I64, device)?;
            let row_indices = Tensor::zeros(&[0], DType::I64, device)?;
            let empty_vals = Tensor::zeros(&[0, r, c], dtype, device)?;
            let values = attach_zero_grad_like(dense, empty_vals)?;
            return Ok(Self {
                ccol_indices,
                row_indices,
                values,
                shape,
            });
        }

        record_host_fallback(device);
        let need_grad = is_grad_enabled() && dense.requires_grad();
        let data = no_grad(|| dense.to_f64_vec())?;
        let mut ccol = vec![0usize; ccol_len];
        let mut rows = Vec::new();
        let mut flat_indices = Vec::new();
        let mut vals_f64: Vec<f64> = Vec::new();

        for bc in 0..kb {
            let col_base = bc * c;
            for br in 0..mb {
                let row_base = br * r;
                let mut has_nz = false;
                'scan: for dr in 0..r {
                    let off = (row_base + dr) * k + col_base;
                    for dc in 0..c {
                        if data[off + dc] != 0.0 {
                            has_nz = true;
                            break 'scan;
                        }
                    }
                }
                if has_nz {
                    rows.push(br);
                    for dr in 0..r {
                        let off = (row_base + dr) * k + col_base;
                        for dc in 0..c {
                            if need_grad {
                                flat_indices.push(off + dc);
                            } else {
                                vals_f64.push(data[off + dc]);
                            }
                        }
                    }
                }
            }
            ccol[bc + 1] = rows.len();
        }

        let nnz_blocks = rows.len();
        let ccol_indices = indices_from_usize(&ccol, &[ccol_len], DType::I64, device, op)?;
        let row_indices = indices_from_usize(&rows, &[nnz_blocks], DType::I64, device, op)?;

        let values = if nnz_blocks == 0 {
            let empty = Tensor::zeros(&[0, r, c], dtype, device)?;
            attach_zero_grad_like(dense, empty)?
        } else if need_grad {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor =
                indices_from_usize(&flat_indices, &[flat_indices.len()], f_dtype, device, op)?;
            dense
                .reshape(&[total])?
                .index_select(0, &flat_tensor)?
                .reshape(&[nnz_blocks, r, c])?
        } else {
            f64_vec_to_float_tensor(&vals_f64, &[nnz_blocks, r, c], dtype, device)?
        };

        Ok(Self {
            ccol_indices,
            row_indices,
            values,
            shape,
        })
    }

    /// Materializes this BSC tensor into a dense `[M, K]` tensor, preserving autograd gradients
    /// wrt `self.values()`.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        let op = "SparseBscTensor::to_dense";
        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let (r, c) = self.blocksize();
        let kb = k / c;
        let total = self.shape.checked_numel()?;
        let dtype = self.dtype();
        let device = self.device();
        let nnz_blocks = self.nnz_blocks();

        if device == Device::Meta || nnz_blocks == 0 || total == 0 {
            let zeros = Tensor::zeros(&[m, k], dtype, device)?;
            return attach_zero_grad_like(&self.values, zeros);
        }

        record_host_fallback(device);
        let (ccol, rows) = self.extract_structure(op)?;
        let block_elems = checked_mul_usize(r, c, op)?;
        let val_numel = checked_mul_usize(nnz_blocks, block_elems, op)?;

        let mut flat_indices = Vec::with_capacity(val_numel);
        for bc in 0..kb {
            let col_base = bc * c;
            for &br in &rows[ccol[bc]..ccol[bc + 1]] {
                let row_base = br * r;
                for dr in 0..r {
                    let row_off = checked_mul_usize(row_base + dr, k, op)?;
                    let base = checked_add_usize(row_off, col_base, op)?;
                    for dc in 0..c {
                        flat_indices.push(base + dc);
                    }
                }
            }
        }

        let vals = no_grad(|| self.values.to_f64_vec())?;
        let mut dense = vec![0.0f64; total];
        for (&flat, &v) in flat_indices.iter().zip(&vals) {
            dense[flat] += v;
        }
        let dense_raw = f64_vec_to_float_tensor(&dense, &[m, k], dtype, device)?;

        if is_grad_enabled() && self.values.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor = indices_from_usize(&flat_indices, &[val_numel], f_dtype, device, op)?;
            apply_custom_function_multi(
                std::slice::from_ref(&self.values),
                dense_raw,
                std::slice::from_ref(&flat_tensor),
                Arc::new(move |saved, grad_out| {
                    let g_vals = grad_out
                        .reshape(&[total])?
                        .index_select(0, &saved[0])?
                        .reshape(&[nnz_blocks, r, c])?;
                    Ok(vec![Some(g_vals)])
                }),
            )
        } else {
            Ok(dense_raw)
        }
    }

    /// Converts this BSC tensor into BSR format (`[M, K]`, same `blocksize`) in
    /// `O(M/R + K/C + nnz_blocks)` time, preserving autograd gradients wrt `self.values()`.
    pub fn to_bsr(&self) -> FireResult<SparseBsrTensor> {
        let op = "SparseBscTensor::to_bsr";
        let (r, c) = self.blocksize();
        let mb = self.shape.dims()[0] / r;
        let kb = self.shape.dims()[1] / c;
        let crow_len = checked_add_usize(mb, 1, op)?;
        let nnz_blocks = self.nnz_blocks();
        let device = self.device();

        if nnz_blocks == 0 {
            let crow_indices = Tensor::zeros(&[crow_len], DType::I64, device)?;
            let col_indices = Tensor::zeros(&[0], DType::I64, device)?;
            return Ok(SparseBsrTensor::from_validated_parts(
                crow_indices,
                col_indices,
                self.values.clone(),
                self.shape.clone(),
            ));
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "{op}: requires materialized indices on a non-Meta device when nnz_blocks > 0"
            )));
        }

        record_host_fallback(device);
        let (ccol, rows) = self.extract_structure(op)?;
        let (crow, cols, perm) = invert_compressed_structure(kb, mb, &ccol, &rows, op)?;

        let crow_indices = indices_from_usize(&crow, &[crow_len], DType::I64, device, op)?;
        let col_indices = indices_from_usize(&cols, &[nnz_blocks], DType::I64, device, op)?;
        let perm_dtype = preferred_index_dtype(nnz_blocks);
        let perm_tensor = indices_from_usize(&perm, &[nnz_blocks], perm_dtype, device, op)?;
        let values_bsr = self.values.index_select(0, &perm_tensor)?;

        Ok(SparseBsrTensor::from_validated_parts(
            crow_indices,
            col_indices,
            values_bsr,
            self.shape.clone(),
        ))
    }
}

/// Differentiable BSC sparse-dense matrix multiplication (`[M, K]_bsc @ [K, N]_dense -> [M, N]`).
///
/// Computes exact gradients wrt both `bsc.values()` and `dense`, supporting `F32`, `F64`, `F16`,
/// and `BF16` on `Device::Cpu`, `Device::Igpu`, and `Device::Meta`.
pub fn bsc_mm(bsc: &SparseBscTensor, dense: &Tensor) -> FireResult<Tensor> {
    let op = "bsc_mm";
    let (m, k, n, _out_shape) =
        validate_block_mm_operands(bsc.shape(), bsc.dtype(), bsc.device(), dense, op)?;

    let device = bsc.device();
    let nnz_blocks = bsc.nnz_blocks();

    if device == Device::Meta || nnz_blocks == 0 || m == 0 || k == 0 || n == 0 {
        let (r, c) = bsc.blocksize();
        let dtype = bsc.dtype();
        let values_req = bsc.values().requires_grad();
        let dense_req = dense.requires_grad();
        let raw = Tensor::zeros(&[m, n], dtype, device)?;
        if !is_grad_enabled() || !(values_req || dense_req) {
            return Ok(raw);
        }
        return apply_custom_function_multi(
            &[bsc.values().clone(), dense.clone()],
            raw,
            &[],
            Arc::new(move |_saved, _grad_out| {
                let gv = values_req
                    .then(|| Tensor::zeros(&[nnz_blocks, r, c], dtype, device))
                    .transpose()?;
                let gd = dense_req
                    .then(|| Tensor::zeros(&[k, n], dtype, device))
                    .transpose()?;
                Ok(vec![gv, gd])
            }),
        );
    }

    let bsr = bsc.to_bsr()?;
    bsr_mm(&bsr, dense)
}

// ---------------------------------------------------------------------------
// 3. sampled_addmm (SDDMM)
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 4. SparseSemiStructuredTensor (2:4), semi_structured_mm, semi_structured_linear
// ---------------------------------------------------------------------------

#[inline]
fn decode_2_4_meta(byte: u8, op: &str) -> FireResult<(usize, usize)> {
    if (byte >> 4) != 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid 2:4 metadata byte 0x{byte:02x} (upper 4 bits must be 0)"
        )));
    }
    let i0 = (byte & 0b11) as usize;
    let i1 = ((byte >> 2) & 0b11) as usize;
    if i0 >= i1 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: invalid 2:4 metadata byte 0x{byte:02x} (requires strictly ordered indices 0 <= i0 < i1 <= 3, got ({i0}, {i1}))"
        )));
    }
    Ok((i0, i1))
}

#[inline]
fn select_2_4_pair(
    group: [f64; 4],
    prune_to_2_4: bool,
    row: usize,
    grp: usize,
) -> FireResult<(usize, usize)> {
    if !prune_to_2_4 {
        let nz = group.iter().filter(|&&v| v != 0.0).count();
        if nz > 2 {
            return Err(FireError::InvalidArgument(format!(
                "SparseSemiStructuredTensor::from_dense(): 4-element group at row {row}, block {grp} has {nz} non-zeros (expected <= 2 for 2:4 sparsity)"
            )));
        }
    }
    let mut idxs = [0usize, 1, 2, 3];
    idxs.sort_by(|&a, &b| {
        let ma = group[a].abs();
        let mb = group[b].abs();
        mb.total_cmp(&ma).then_with(|| a.cmp(&b))
    });
    let (i0, i1) = if idxs[0] < idxs[1] {
        (idxs[0], idxs[1])
    } else {
        (idxs[1], idxs[0])
    };
    Ok((i0, i1))
}

/// Two-dimensional `2:4` semi-structured sparse tensor compressed along its trailing dimension `K`
/// (where `K % 4 == 0`).
///
/// Stores `compressed_values` of shape `[M, K/2]` and `metadata` of shape `[M, K/4]` (`DType::U8`),
/// packing two 2-bit local indices `i0 | (i1 << 2)` (`0 <= i0 < i1 <= 3`) per 4-element group.
#[derive(Debug, Clone)]
pub struct SparseSemiStructuredTensor {
    compressed_values: Tensor,
    metadata: Tensor,
    shape: Shape,
}

impl SparseSemiStructuredTensor {
    /// Constructs a `2:4` semi-structured tensor from pre-packed `compressed_values [M, K/2]`,
    /// `metadata [M, K/4]` (`DType::U8`), and logical `shape = [M, K]` after validating shapes,
    /// dtypes, device consistency, and metadata bit encodings.
    pub fn new(compressed_values: Tensor, metadata: Tensor, shape: Shape) -> FireResult<Self> {
        let op = "SparseSemiStructuredTensor::new";
        if shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: requires a 2D shape [M, K], got {shape}"
            )));
        }
        let _ = shape.checked_numel()?;
        let m = shape.dims()[0];
        let k = shape.dims()[1];
        if !k.is_multiple_of(4) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: trailing dimension K ({k}) must be divisible by 4"
            )));
        }
        if compressed_values.rank() != 2 || compressed_values.dims() != [m, k / 2] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: compressed_values expected shape [{m}, {}], got {}",
                k / 2,
                compressed_values.shape()
            )));
        }
        if metadata.rank() != 2 || metadata.dims() != [m, k / 4] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: metadata expected shape [{m}, {}], got {}",
                k / 4,
                metadata.shape()
            )));
        }
        validate_float_dtype(compressed_values.dtype(), op)?;
        if metadata.dtype() != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: metadata must have U8 dtype, got {}",
                metadata.dtype()
            )));
        }
        validate_same_device(compressed_values.device(), metadata.device(), op)?;
        validate_supported_device(compressed_values.device(), op)?;

        let device = compressed_values.device();
        if device != Device::Meta && m > 0 && k > 0 {
            record_host_fallback(device);
            let meta_bytes = no_grad(|| metadata.to_bytes())?;
            for &b in &meta_bytes {
                let _ = decode_2_4_meta(b, op)?;
            }
        }

        Ok(Self {
            compressed_values,
            metadata,
            shape,
        })
    }

    /// Packs a 2D dense tensor `[M, K]` (`K % 4 == 0`) into `2:4` semi-structured format.
    ///
    /// - When `prune_to_2_4 == false`: validates that every contiguous 4-element group along `K`
    ///   has at most 2 non-zero entries (returning `FireError::InvalidArgument` otherwise).
    /// - When `prune_to_2_4 == true`: retains the 2 largest-magnitude elements per 4-element group
    ///   (breaking ties deterministically by lower local index).
    ///
    /// Preserves autograd connectivity wrt `dense` through the selected compressed positions.
    pub fn from_dense(dense: &Tensor, prune_to_2_4: bool) -> FireResult<Self> {
        let op = "SparseSemiStructuredTensor::from_dense";
        if dense.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: requires a 2D tensor [M, K], got {}",
                dense.shape()
            )));
        }
        let m = dense.dims()[0];
        let k = dense.dims()[1];
        let total = dense.shape().checked_numel()?;
        if !k.is_multiple_of(4) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: trailing dimension K ({k}) must be divisible by 4"
            )));
        }
        let dtype = dense.dtype();
        let device = dense.device();
        validate_float_dtype(dtype, op)?;
        validate_supported_device(device, op)?;

        let groups = k / 4;
        let comp_k = k / 2;
        let shape = Shape::new(&[m, k]);

        if device == Device::Meta || total == 0 {
            let comp_raw = Tensor::zeros(&[m, comp_k], dtype, device)?;
            let compressed_values = attach_zero_grad_like(dense, comp_raw)?;
            let metadata = Tensor::zeros(&[m, groups], DType::U8, device)?;
            return Ok(Self {
                compressed_values,
                metadata,
                shape,
            });
        }

        record_host_fallback(device);
        let need_grad = is_grad_enabled() && dense.requires_grad();
        let comp_numel = checked_mul_usize(m, comp_k, op)?;
        let meta_numel = checked_mul_usize(m, groups, op)?;
        let data = no_grad(|| dense.to_f64_vec())?;
        let mut meta_bytes = Vec::with_capacity(meta_numel);
        let mut flat_indices = if need_grad {
            Vec::with_capacity(comp_numel)
        } else {
            Vec::new()
        };
        let mut comp_vals = if !need_grad {
            Vec::with_capacity(comp_numel)
        } else {
            Vec::new()
        };

        for r in 0..m {
            let row_off = r * k;
            for g in 0..groups {
                let base = row_off + g * 4;
                let group = [data[base], data[base + 1], data[base + 2], data[base + 3]];
                let (i0, i1) = select_2_4_pair(group, prune_to_2_4, r, g)?;
                meta_bytes.push((i0 as u8) | ((i1 as u8) << 2));
                if need_grad {
                    flat_indices.push(base + i0);
                    flat_indices.push(base + i1);
                } else {
                    comp_vals.push(group[i0]);
                    comp_vals.push(group[i1]);
                }
            }
        }

        let metadata = Tensor::from_bytes(&meta_bytes, &[m, groups], DType::U8, device)?;
        let compressed_values = if need_grad {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor =
                indices_from_usize(&flat_indices, &[comp_numel], f_dtype, device, op)?;
            dense
                .reshape(&[total])?
                .index_select(0, &flat_tensor)?
                .reshape(&[m, comp_k])?
        } else {
            f64_vec_to_float_tensor(&comp_vals, &[m, comp_k], dtype, device)?
        };

        Ok(Self {
            compressed_values,
            metadata,
            shape,
        })
    }

    /// Returns the `[M, K/2]` packed compressed values tensor.
    #[inline]
    pub fn compressed_values(&self) -> &Tensor {
        &self.compressed_values
    }

    /// Returns the `[M, K/4]` `DType::U8` metadata tensor storing 2×2-bit indices per 4-block.
    #[inline]
    pub fn metadata(&self) -> &Tensor {
        &self.metadata
    }

    /// Returns the logical 2D matrix shape `[M, K]`.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the floating-point element dtype of `compressed_values`.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.compressed_values.dtype()
    }

    /// Returns the backing compute device.
    #[inline]
    pub fn device(&self) -> Device {
        self.compressed_values.device()
    }

    /// Decompresses this `2:4` semi-structured tensor back into a dense `[M, K]` tensor,
    /// preserving autograd gradients wrt `self.compressed_values()`.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        let op = "SparseSemiStructuredTensor::to_dense";
        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let total = self.shape.checked_numel()?;
        let groups = k / 4;
        let comp_k = k / 2;
        let dtype = self.dtype();
        let device = self.device();

        if device == Device::Meta || total == 0 {
            let zeros = Tensor::zeros(&[m, k], dtype, device)?;
            return attach_zero_grad_like(&self.compressed_values, zeros);
        }

        record_host_fallback(device);
        let meta_bytes = no_grad(|| self.metadata.to_bytes())?;
        let comp_numel = checked_mul_usize(m, comp_k, op)?;
        let mut flat_indices = Vec::with_capacity(comp_numel);
        for r in 0..m {
            let row_off = r * k;
            let meta_row = r * groups;
            for g in 0..groups {
                let (i0, i1) = decode_2_4_meta(meta_bytes[meta_row + g], op)?;
                let base = row_off + g * 4;
                flat_indices.push(base + i0);
                flat_indices.push(base + i1);
            }
        }

        let vals = no_grad(|| self.compressed_values.to_f64_vec())?;
        let mut dense = vec![0.0f64; total];
        for (&flat, &v) in flat_indices.iter().zip(&vals) {
            dense[flat] = v;
        }
        let dense_raw = f64_vec_to_float_tensor(&dense, &[m, k], dtype, device)?;

        if is_grad_enabled() && self.compressed_values.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor =
                indices_from_usize(&flat_indices, &[comp_numel], f_dtype, device, op)?;
            apply_custom_function_multi(
                std::slice::from_ref(&self.compressed_values),
                dense_raw,
                std::slice::from_ref(&flat_tensor),
                Arc::new(move |saved, grad_out| {
                    let g_comp = grad_out
                        .reshape(&[total])?
                        .index_select(0, &saved[0])?
                        .reshape(&[m, comp_k])?;
                    Ok(vec![Some(g_comp)])
                }),
            )
        } else {
            Ok(dense_raw)
        }
    }
}

/// Differentiable `2:4` semi-structured sparse-dense matrix multiplication
/// (`[M, K]_2:4 @ [K, N]_dense -> [M, N]_dense`).
///
/// Executes directly over the compressed `[M, K/2]` values and `[M, K/4]` metadata without
/// materializing `[M, K]`, and computes exact autograd gradients wrt both
/// `lhs.compressed_values()` and `rhs`.
pub fn semi_structured_mm(lhs: &SparseSemiStructuredTensor, rhs: &Tensor) -> FireResult<Tensor> {
    let op = "semi_structured_mm";
    let (m, k, n, out_shape) =
        validate_block_mm_operands(lhs.shape(), lhs.dtype(), lhs.device(), rhs, op)?;
    let groups = k / 4;
    let comp_k = k / 2;
    let dtype = lhs.dtype();
    let device = lhs.device();
    let comp_req = lhs.compressed_values().requires_grad();
    let rhs_req = rhs.requires_grad();

    if device == Device::Meta || m == 0 || k == 0 || n == 0 {
        let raw = Tensor::zeros(&[m, n], dtype, device)?;
        if !is_grad_enabled() || !(comp_req || rhs_req) {
            return Ok(raw);
        }
        return apply_custom_function_multi(
            &[lhs.compressed_values().clone(), rhs.clone()],
            raw,
            &[],
            Arc::new(move |_saved, _grad_out| {
                let gc = comp_req
                    .then(|| Tensor::zeros(&[m, comp_k], dtype, device))
                    .transpose()?;
                let gr = rhs_req
                    .then(|| Tensor::zeros(&[k, n], dtype, device))
                    .transpose()?;
                Ok(vec![gc, gr])
            }),
        );
    }

    let out_buf = with_three_views(
        lhs.compressed_values(),
        lhs.metadata(),
        rhs,
        |v0, v1, v2| fire_backend::run_semi_structured_2_4_mm(v0, v1, v2, m, k, n),
    )?;
    let out_raw = Tensor::from_storage_buffer(out_buf, out_shape, dtype);

    if !is_grad_enabled() || !(comp_req || rhs_req) {
        return Ok(out_raw);
    }

    let mut saved = Vec::with_capacity(3);
    saved.push(lhs.metadata().clone());
    let comp_slot = if rhs_req {
        let slot = saved.len();
        saved.push(lhs.compressed_values().clone());
        Some(slot)
    } else {
        None
    };
    let rhs_slot = if comp_req {
        let slot = saved.len();
        saved.push(rhs.clone());
        Some(slot)
    } else {
        None
    };

    apply_custom_function_multi(
        &[lhs.compressed_values().clone(), rhs.clone()],
        out_raw,
        &saved,
        Arc::new(move |saved_t, grad_out| {
            let meta_t = &saved_t[0];
            let dev = grad_out.device();
            let dt = grad_out.dtype();

            // Higher-order `create_graph = true` fallback using differentiable tensor ops.
            let higher_order = is_grad_enabled()
                && (grad_out.requires_grad()
                    || comp_slot.is_some_and(|i| saved_t[i].requires_grad())
                    || rhs_slot.is_some_and(|i| saved_t[i].requires_grad()));
            if higher_order {
                let meta_b = no_grad(|| meta_t.to_bytes())?;
                let total = checked_mul_usize(m, k, "semi_structured_mm backward")?;
                let grad_comp = match rhs_slot {
                    Some(ri) => {
                        let mut flat_idx = Vec::with_capacity(m * comp_k);
                        for r in 0..m {
                            for g in 0..groups {
                                let (i0, i1) = decode_2_4_meta(
                                    meta_b[r * groups + g],
                                    "semi_structured_mm backward",
                                )?;
                                flat_idx.push(r * k + g * 4 + i0);
                                flat_idx.push(r * k + g * 4 + i1);
                            }
                        }
                        let f_dtype = preferred_index_dtype(total);
                        let ft = indices_from_usize(
                            &flat_idx,
                            &[m * comp_k],
                            f_dtype,
                            dev,
                            "semi_structured_mm backward",
                        )?;
                        let full_g = grad_out.matmul(&saved_t[ri].t()?)?;
                        Some(
                            full_g
                                .reshape(&[total])?
                                .index_select(0, &ft)?
                                .reshape(&[m, comp_k])?,
                        )
                    }
                    None => None,
                };
                let grad_rhs = match comp_slot {
                    Some(ci) => {
                        let sp = SparseSemiStructuredTensor {
                            compressed_values: saved_t[ci].clone(),
                            metadata: meta_t.clone(),
                            shape: Shape::new(&[m, k]),
                        };
                        Some(sp.to_dense()?.t()?.matmul(grad_out)?)
                    }
                    None => None,
                };
                return Ok(vec![grad_comp, grad_rhs]);
            }

            record_host_fallback(dev);
            let meta_b = no_grad(|| meta_t.to_bytes())?;
            let go = no_grad(|| grad_out.to_f64_vec())?;

            let grad_comp = match rhs_slot {
                Some(ri) => {
                    let b = no_grad(|| saved_t[ri].to_f64_vec())?;
                    let mut dc = vec![0.0f64; checked_mul_usize(m, comp_k, op)?];
                    for r in 0..m {
                        let g_row = &go[r * n..(r + 1) * n];
                        let comp_row = r * comp_k;
                        let meta_row = r * groups;
                        for g in 0..groups {
                            let (i0, i1) = decode_2_4_meta(meta_b[meta_row + g], op)?;
                            let b0_row = &b[(g * 4 + i0) * n..(g * 4 + i0 + 1) * n];
                            let b1_row = &b[(g * 4 + i1) * n..(g * 4 + i1 + 1) * n];
                            let mut a0 = 0.0f64;
                            let mut a1 = 0.0f64;
                            for j in 0..n {
                                let gv = g_row[j];
                                a0 += gv * b0_row[j];
                                a1 += gv * b1_row[j];
                            }
                            dc[comp_row + 2 * g] = a0;
                            dc[comp_row + 2 * g + 1] = a1;
                        }
                    }
                    Some(f64_vec_to_float_tensor(&dc, &[m, comp_k], dt, dev)?)
                }
                None => None,
            };

            let grad_rhs = match comp_slot {
                Some(ci) => {
                    let comp_vals = no_grad(|| saved_t[ci].to_f64_vec())?;
                    let mut dr = vec![0.0f64; checked_mul_usize(k, n, op)?];
                    for r in 0..m {
                        let g_row = &go[r * n..(r + 1) * n];
                        let comp_row = r * comp_k;
                        let meta_row = r * groups;
                        for g in 0..groups {
                            let (i0, i1) = decode_2_4_meta(meta_b[meta_row + g], op)?;
                            let v0 = comp_vals[comp_row + 2 * g];
                            let v1 = comp_vals[comp_row + 2 * g + 1];
                            let r0_off = (g * 4 + i0) * n;
                            let r1_off = (g * 4 + i1) * n;
                            for j in 0..n {
                                let gv = g_row[j];
                                dr[r0_off + j] += v0 * gv;
                                dr[r1_off + j] += v1 * gv;
                            }
                        }
                    }
                    Some(f64_vec_to_float_tensor(&dr, &[k, n], dt, dev)?)
                }
                None => None,
            };

            Ok(vec![grad_comp, grad_rhs])
        }),
    )
}

/// Differentiable `2:4` semi-structured linear projection `y = input @ weight_2_4^T + bias`.
///
/// Accepts `input` of shape `[..., in_features]` (rank >= 1), `weight_2_4` of logical shape
/// `[out_features, in_features]` (`in_features % 4 == 0`), and optional 1D `bias [out_features]`.
/// Preserves full autograd gradients wrt `input`, `weight_2_4.compressed_values()`, and `bias`.
pub fn semi_structured_linear(
    input: &Tensor,
    weight_2_4: &SparseSemiStructuredTensor,
    bias: Option<&Tensor>,
) -> FireResult<Tensor> {
    let op = "semi_structured_linear";
    if input.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: input must have rank >= 1 [..., in_features], got scalar"
        )));
    }
    let out_features = weight_2_4.shape().dims()[0];
    let in_features = weight_2_4.shape().dims()[1];
    let last_dim = input.dims()[input.rank() - 1];
    if last_dim != in_features {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: input trailing dim ({last_dim}) does not match weight in_features ({in_features})"
        )));
    }
    validate_same_device(input.device(), weight_2_4.device(), op)?;
    validate_supported_device(input.device(), op)?;
    validate_same_dtype(input.dtype(), weight_2_4.dtype(), op)?;
    validate_float_dtype(input.dtype(), op)?;

    if let Some(b) = bias {
        if b.rank() != 1 || b.dims()[0] != out_features {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: bias expected shape [{out_features}], got {}",
                b.shape()
            )));
        }
        validate_same_device(b.device(), input.device(), op)?;
        validate_same_dtype(b.dtype(), input.dtype(), op)?;
    }

    let mut out_dims = input.dims().to_vec();
    out_dims[input.rank() - 1] = out_features;
    let batch = input.dims()[..input.rank() - 1]
        .iter()
        .try_fold(1usize, |acc, &d| checked_mul_usize(acc, d, op))?;

    let x_2d = input.reshape(&[batch, in_features])?;
    // (X @ W^T)^T = W @ X^T -> [out_features, batch], then transpose back to [batch, out_features].
    let y_t = semi_structured_mm(weight_2_4, &x_2d.t()?)?;
    let y = y_t.t()?.reshape(&out_dims)?;

    match bias {
        Some(b) => y.add(b),
        None => Ok(y),
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use fire_tensor::autograd::grad_ext;
    use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
    use fire_types::{DType, Device, FireError, FireResult, Shape};

    use super::*;

    const fn pack_2_4(i0: u8, i1: u8) -> u8 {
        i0 | (i1 << 2)
    }

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g:.15}, expected {e:.15} (diff={}, tol={tol})",
                (g - e).abs()
            );
        }
    }

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g}, expected {e} (diff={}, tol={tol})",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn bsr_validation_checks_all_invariants() -> FireResult<()> {
        let crow = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
        let col = Tensor::from_i64(&[1, 0], &[2], Device::Cpu)?;
        let vals = Tensor::from_f32(&[1.0; 12], &[2, 2, 3], Device::Cpu)?;

        // Valid [4, 6] with blocksize (2, 3)
        let bsr =
            SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[4, 6]))?;
        assert_eq!(bsr.shape().dims(), &[4, 6]);
        assert_eq!(bsr.blocksize(), (2, 3));
        assert_eq!(bsr.nnz_blocks(), 2);
        assert_eq!(bsr.dtype(), DType::F32);
        assert_eq!(bsr.device(), Device::Cpu);
        assert_eq!(bsr.crow_indices().dtype(), DType::I64);
        assert_eq!(bsr.col_indices().dtype(), DType::I64);

        // M % R != 0 or K % C != 0
        assert!(matches!(
            SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[5, 6])),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[4, 5])),
            Err(FireError::InvalidArgument(_))
        ));

        // crow[0] != 0
        let bad_start = Tensor::from_i64(&[1, 1, 2], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(bad_start, col.clone(), vals.clone(), Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // Non-monotonic crow
        let non_mono = Tensor::from_i64(&[0, 2, 1], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(non_mono, col.clone(), vals.clone(), Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // crow[last] != nnz_blocks
        let bad_end = Tensor::from_i64(&[0, 1, 3], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(bad_end, col.clone(), vals.clone(), Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // col >= K/C (K=3, C=3 => kb=1, col=1 is OOB)
        assert!(matches!(
            SparseBsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[4, 3])),
            Err(FireError::OutOfBounds(_))
        ));

        // Wrong values rank
        let vals_2d = Tensor::from_f32(&[1.0; 12], &[2, 6], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(crow, col, vals_2d, Shape::new(&[4, 6])),
            Err(FireError::ShapeMismatch(_))
        ));

        // Zero blocksize dimension in from_dense
        let dense = Tensor::zeros(&[4, 6], DType::F32, Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::from_dense(&dense, (0, 3)),
            Err(FireError::InvalidArgument(_))
        ));

        // Empty (all-zero) BSR preserves zero gradients
        let z_dense = Tensor::zeros(&[4, 6], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let z_bsr = SparseBsrTensor::from_dense(&z_dense, (2, 3))?;
        assert_eq!(z_bsr.nnz_blocks(), 0);
        let z_rhs = Tensor::ones(&[6, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let z_out = bsr_mm(&z_bsr, &z_rhs)?;
        assert_eq!(z_out.dims(), &[4, 2]);
        z_out.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "empty_bsr_grad_rhs",
            &z_rhs
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0; 12],
            1e-14,
        );
        Ok(())
    }

    #[test]
    fn bsr_from_dense_to_dense_dtypes_meta_and_gradcheck() -> FireResult<()> {
        // [4, 6] with blocksize (2, 3): block (0,0) all zeros, (0,1) nonzero, (1,0) nonzero, (1,1) all zeros
        let dense_data: Vec<f64> = vec![
            0.0, 0.0, 0.0, 1.5, 0.0, -2.0, // row 0
            0.0, 0.0, 0.0, 0.0, 3.0, 0.5, // row 1
            -1.0, 2.0, 0.0, 0.0, 0.0, 0.0, // row 2
            0.0, 0.0, 4.0, 0.0, 0.0, 0.0, // row 3
        ];
        let dense = Tensor::from_f64(&dense_data, &[4, 6], Device::Cpu)?;
        let bsr = SparseBsrTensor::from_dense(&dense, (2, 3))?;
        assert_eq!(bsr.nnz_blocks(), 2);
        assert_eq!(bsr.crow_indices().dtype(), DType::I64);
        assert_eq!(bsr.col_indices().dtype(), DType::I64);
        assert_eq!(bsr.crow_indices().to_i64_vec()?, vec![0, 1, 2]);
        assert_eq!(bsr.col_indices().to_i64_vec()?, vec![1, 0]);
        assert_eq!(bsr.values().dims(), &[2, 2, 3]);
        assert_close_f64(
            "bsr_roundtrip_f64",
            &bsr.to_dense()?.to_f64_vec()?,
            &dense_data,
            1e-14,
        );

        // Multi-dtype support: F32, F16, BF16
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let d_dt = dense.to_dtype(dt)?;
            let b_dt = SparseBsrTensor::from_dense(&d_dt, (2, 3))?;
            assert_eq!(b_dt.dtype(), dt);
            assert_eq!(b_dt.nnz_blocks(), 2);
            let rt = b_dt.to_dense()?;
            assert_eq!(rt.dtype(), dt);
            assert_close_f32(
                "bsr_roundtrip_dt",
                &rt.to_f32_vec()?,
                &d_dt.to_f32_vec()?,
                1e-3,
            );

            let rhs = Tensor::from_f32(&[0.5; 12], &[6, 2], Device::Cpu)?.to_dtype(dt)?;
            let mm_out = bsr_mm(&b_dt, &rhs)?;
            assert_eq!(mm_out.dtype(), dt);
            let ref_out = d_dt
                .to_dtype(DType::F32)?
                .matmul(&rhs.to_dtype(DType::F32)?)?;
            assert_close_f32(
                "bsr_mm_dt",
                &mm_out.to_f32_vec()?,
                &ref_out.to_f32_vec()?,
                5e-2,
            );
        }

        // Meta device support
        let m_dense = Tensor::zeros(&[4, 6], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_bsr = SparseBsrTensor::from_dense(&m_dense, (2, 3))?;
        assert_eq!(m_bsr.device(), Device::Meta);
        assert_eq!(m_bsr.blocksize(), (2, 3));
        assert_eq!(m_bsr.crow_indices().dims(), &[3]);
        assert_eq!(m_bsr.to_dense()?.dims(), &[4, 6]);
        let m_rhs = Tensor::zeros(&[6, 5], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_out = bsr_mm(&m_bsr, &m_rhs)?;
        assert_eq!(m_out.device(), Device::Meta);
        assert_eq!(m_out.dims(), &[4, 5]);
        assert!(m_out.requires_grad());

        // F64 gradcheck for bsr_mm and bsr_addmm wrt all inputs
        let crow = bsr.crow_indices().clone();
        let col = bsr.col_indices().clone();
        let vals = bsr.values().detach().with_requires_grad(true);
        let rhs = Tensor::from_f64(
            &[
                0.3, -1.2, 0.8, //
                -0.5, 0.9, 1.1, //
                1.4, -0.4, 0.2, //
                -0.7, 0.6, -1.3, //
                0.25, 1.5, -0.8, //
                -1.1, 0.4, 0.9,
            ],
            &[6, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let out_bsr = bsr_mm(&bsr, &rhs)?;
        let out_ref = dense.matmul(&rhs)?;
        assert_close_f64(
            "bsr_mm_f64",
            &out_bsr.to_f64_vec()?,
            &out_ref.to_f64_vec()?,
            1e-12,
        );

        gradcheck(
            |ins| {
                let s = SparseBsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[0].clone(),
                    Shape::new(&[4, 6]),
                )?;
                bsr_mm(&s, &ins[1])
            },
            &[&vals, &rhs],
            GradcheckConfig::default(),
        )?;

        // Gradcheck to_dense wrt BSR values
        gradcheck(
            |ins| {
                SparseBsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[0].clone(),
                    Shape::new(&[4, 6]),
                )?
                .to_dense()
            },
            &[&vals],
            GradcheckConfig::default(),
        )?;

        // bsr_addmm with broadcastable [3] bias and non-unit beta/alpha
        let bias = Tensor::from_f64(&[0.7, -0.4, 1.2], &[3], Device::Cpu)?.with_requires_grad(true);
        let addmm_out = bsr_addmm(&bias, &bsr, &rhs, 1.75, -0.6)?;
        let addmm_ref = bias.addmm(&dense, &rhs, 1.75, -0.6)?;
        assert_close_f64(
            "bsr_addmm_f64",
            &addmm_out.to_f64_vec()?,
            &addmm_ref.to_f64_vec()?,
            1e-12,
        );

        gradcheck(
            |ins| {
                let s = SparseBsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[1].clone(),
                    Shape::new(&[4, 6]),
                )?;
                bsr_addmm(&ins[0], &s, &ins[2], 1.75, -0.6)
            },
            &[&bias, &vals, &rhs],
            GradcheckConfig::default(),
        )?;

        // bsr_addmm with beta = 0.0 ignores NaN bias even when bias requires_grad
        let nan_bias = Tensor::from_f64(&[f64::NAN, f64::NAN, f64::NAN], &[3], Device::Cpu)?
            .with_requires_grad(true);
        let out_b0 = bsr_addmm(&nan_bias, &bsr, &rhs, 0.0, 2.0)?;
        for v in out_b0.to_f64_vec()? {
            assert!(v.is_finite(), "beta=0.0 must ignore NaN bias, got {v}");
        }
        out_b0.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "bsr_addmm_beta0_bias_grad",
            &nan_bias
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0, 0.0, 0.0],
            1e-14,
        );

        // Second-order create_graph check for bsr_mm
        let v2 = vals.detach().with_requires_grad(true);
        let r2 = rhs.detach().with_requires_grad(true);
        let s2 = SparseBsrTensor::new(crow, col, v2.clone(), Shape::new(&[4, 6]))?;
        let y2 = bsr_mm(&s2, &r2)?;
        let loss2 = y2.mul(&y2)?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[loss2],
            std::slice::from_ref(&v2),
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
            &[v2],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
        assert_eq!(g2.dims(), &[2, 2, 3]);
        Ok(())
    }

    #[test]
    fn bsc_validation_conversions_mm_and_gradcheck() -> FireResult<()> {
        let dense_data: Vec<f64> = vec![
            0.0, 0.0, 1.2, -0.5, 0.0, 0.0, // row 0
            0.0, 0.0, 0.3, 2.1, 0.0, 0.0, // row 1
            -1.5, 0.8, 0.0, 0.0, 3.0, -0.4, // row 2
            0.6, 1.9, 0.0, 0.0, -2.0, 0.7, // row 3
        ];
        let dense = Tensor::from_f64(&dense_data, &[4, 6], Device::Cpu)?;
        let bsc = SparseBscTensor::from_dense(&dense, (2, 2))?;
        assert_eq!(bsc.nnz_blocks(), 3);
        assert_eq!(bsc.blocksize(), (2, 2));
        assert_eq!(bsc.ccol_indices().dtype(), DType::I64);
        assert_eq!(bsc.row_indices().dtype(), DType::I64);
        assert_eq!(bsc.ccol_indices().to_i64_vec()?, vec![0, 1, 2, 3]);
        assert_eq!(bsc.row_indices().to_i64_vec()?, vec![1, 0, 1]);
        assert_close_f64(
            "bsc_to_dense",
            &bsc.to_dense()?.to_f64_vec()?,
            &dense_data,
            1e-14,
        );

        // BSC -> BSR -> BSC round-trip
        let bsr = bsc.to_bsr()?;
        assert_eq!(bsr.nnz_blocks(), 3);
        assert_close_f64(
            "bsc_to_bsr_dense",
            &bsr.to_dense()?.to_f64_vec()?,
            &dense_data,
            1e-14,
        );
        let bsc2 = bsr.to_bsc()?;
        assert_eq!(
            bsc2.ccol_indices().to_i64_vec()?,
            bsc.ccol_indices().to_i64_vec()?
        );
        assert_eq!(
            bsc2.row_indices().to_i64_vec()?,
            bsc.row_indices().to_i64_vec()?
        );
        assert_close_f64(
            "bsc_roundtrip_vals",
            &bsc2.values().to_f64_vec()?,
            &bsc.values().to_f64_vec()?,
            1e-14,
        );

        // bsc_mm forward parity and F64 gradcheck wrt BOTH bsc.values() and dense
        let rhs = Tensor::from_f64(
            &[
                0.5, -0.3, //
                1.2, 0.7, //
                -0.8, 1.4, //
                0.9, -1.1, //
                -0.4, 0.6, //
                1.3, -0.2,
            ],
            &[6, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let out_bsc = bsc_mm(&bsc, &rhs)?;
        let out_ref = dense.matmul(&rhs)?;
        assert_close_f64(
            "bsc_mm_f64",
            &out_bsc.to_f64_vec()?,
            &out_ref.to_f64_vec()?,
            1e-12,
        );

        let ccol = bsc.ccol_indices().clone();
        let rows = bsc.row_indices().clone();
        let vals = bsc.values().detach().with_requires_grad(true);
        gradcheck(
            |ins| {
                let s = SparseBscTensor::new(
                    ccol.clone(),
                    rows.clone(),
                    ins[0].clone(),
                    Shape::new(&[4, 6]),
                )?;
                bsc_mm(&s, &ins[1])
            },
            &[&vals, &rhs],
            GradcheckConfig::default(),
        )?;

        // Validation rejects non-monotonic ccol and OOB row
        assert!(matches!(
            SparseBscTensor::new(
                Tensor::from_i64(&[0, 2, 1, 3], &[4], Device::Cpu)?,
                rows.clone(),
                vals.detach(),
                Shape::new(&[4, 6]),
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            SparseBscTensor::new(
                ccol,
                Tensor::from_i64(&[1, 2, 1], &[3], Device::Cpu)?,
                vals.detach(),
                Shape::new(&[4, 6]),
            ),
            Err(FireError::OutOfBounds(_))
        ));

        // Meta dry-run for bsc_mm with nnz_blocks > 0
        let m_ccol = Tensor::zeros(&[4], DType::I64, Device::Meta)?;
        let m_rows = Tensor::zeros(&[2], DType::I64, Device::Meta)?;
        let m_vals = Tensor::zeros(&[2, 2, 2], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_bsc = SparseBscTensor::new(m_ccol, m_rows, m_vals, Shape::new(&[4, 6]))?;
        let m_rhs = Tensor::zeros(&[6, 3], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_out = bsc_mm(&m_bsc, &m_rhs)?;
        assert_eq!(m_out.device(), Device::Meta);
        assert_eq!(m_out.dims(), &[4, 3]);
        assert!(m_out.requires_grad());
        Ok(())
    }

    #[test]
    fn sampled_addmm_parity_edge_cases_and_gradcheck() -> FireResult<()> {
        // Sparsity pattern on [3, 4]:
        // row 0: cols 0, 3
        // row 1: (empty)
        // row 2: cols 1, 2, 3
        let crow = Tensor::from_i64(&[0, 2, 2, 5], &[4], Device::Cpu)?;
        let col = Tensor::from_i64(&[0, 3, 1, 2, 3], &[5], Device::Cpu)?;
        let in_vals = Tensor::from_f64(&[1.2, -0.8, 0.5, 2.3, -1.1], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let input = SparseCsrTensor::new(
            crow.clone(),
            col.clone(),
            in_vals.clone(),
            Shape::new(&[3, 4]),
        )?;

        let mat1 = Tensor::from_f64(
            &[
                0.7, -1.2, 0.4, //
                1.5, 0.3, -0.9, //
                -0.6, 1.1, 0.8,
            ],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let mat2 = Tensor::from_f64(
            &[
                1.0, -0.5, 0.2, 0.9, //
                -0.4, 1.3, -0.7, 0.6, //
                0.8, 0.1, 1.2, -1.4,
            ],
            &[3, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let beta = 1.5;
        let alpha = -0.75;
        let out = sampled_addmm(&input, &mat1, &mat2, beta, alpha)?;

        // Preserves exact CSR structure
        assert_eq!(out.crow_indices().to_i64_vec()?, vec![0, 2, 2, 5]);
        assert_eq!(out.col_indices().to_i64_vec()?, vec![0, 3, 1, 2, 3]);
        assert_eq!(out.shape().dims(), &[3, 4]);

        // Reference: mask dense (alpha * mat1 @ mat2 + beta * input_dense) at pattern
        let prod_dense = mat1.matmul(&mat2)?.to_f64_vec()?;
        let iv = in_vals.to_f64_vec()?;
        let coords = [(0usize, 0usize), (0, 3), (2, 1), (2, 2), (2, 3)];
        let expected_vals: Vec<f64> = coords
            .iter()
            .enumerate()
            .map(|(p, &(r, c))| alpha * prod_dense[r * 4 + c] + beta * iv[p])
            .collect();
        assert_close_f64(
            "sampled_addmm_vals",
            &out.values().to_f64_vec()?,
            &expected_vals,
            1e-12,
        );

        // Full F64 gradcheck wrt input.values(), mat1, and mat2 simultaneously
        gradcheck(
            |ins| {
                let sp = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[0].clone(),
                    Shape::new(&[3, 4]),
                )?;
                sampled_addmm(&sp, &ins[1], &ins[2], beta, alpha)?
                    .values()
                    .clone_tensor()
            },
            &[&in_vals, &mat1, &mat2],
            GradcheckConfig::default(),
        )?;

        // Also gradcheck through to_dense() and with beta=0.0
        gradcheck(
            |ins| {
                let sp = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[0].clone(),
                    Shape::new(&[3, 4]),
                )?;
                sampled_addmm(&sp, &ins[1], &ins[2], 0.0, 2.0)?.to_dense()
            },
            &[&in_vals, &mat1, &mat2],
            GradcheckConfig::default(),
        )?;

        // beta = 0.0 ignores NaN in input.values()
        let nan_in = SparseCsrTensor::new(
            crow.clone(),
            col.clone(),
            Tensor::from_f64(&[f64::NAN; 5], &[5], Device::Cpu)?,
            Shape::new(&[3, 4]),
        )?;
        let out_b0 = sampled_addmm(&nan_in, &mat1, &mat2, 0.0, 1.0)?;
        for v in out_b0.values().to_f64_vec()? {
            assert!(
                v.is_finite(),
                "sampled_addmm beta=0.0 must ignore NaN input"
            );
        }

        // Second-order create_graph check on sampled_addmm wrt mat1
        let m1_h = mat1.detach().with_requires_grad(true);
        let m2_h = mat2.detach().with_requires_grad(true);
        let in_h = SparseCsrTensor::new(
            crow,
            col,
            in_vals.detach().with_requires_grad(true),
            Shape::new(&[3, 4]),
        )?;
        let s_out = sampled_addmm(&in_h, &m1_h, &m2_h, 1.0, 1.0)?;
        let loss = s_out.values().mul(s_out.values())?.sum_dims(&[], false)?;
        let g1 = grad_ext(
            &[loss],
            std::slice::from_ref(&m1_h),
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
            &[m1_h],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
        assert_eq!(g2.dims(), &[3, 3]);

        // Shape mismatch check
        let bad_m2 = Tensor::zeros(&[2, 4], DType::F64, Device::Cpu)?;
        assert!(matches!(
            sampled_addmm(&input, &mat1, &bad_m2, 1.0, 1.0),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn semi_structured_2_4_validation_pruning_mm_linear_and_gradcheck() -> FireResult<()> {
        // 1. K % 4 != 0 rejected
        let bad_k = Tensor::zeros(&[2, 6], DType::F32, Device::Cpu)?;
        assert!(matches!(
            SparseSemiStructuredTensor::from_dense(&bad_k, false),
            Err(FireError::InvalidArgument(_))
        ));

        // 2. prune_to_2_4 = false rejects >2 non-zeros in any 4-element group
        let too_dense = Tensor::from_f32(
            &[1.0, 2.0, 3.0, 0.0, 0.0, 1.0, 0.0, 2.0],
            &[2, 4],
            Device::Cpu,
        )?;
        assert!(matches!(
            SparseSemiStructuredTensor::from_dense(&too_dense, false),
            Err(FireError::InvalidArgument(_))
        ));

        // 3. prune_to_2_4 = false accepts <=2 non-zeros (including 0 or 1 non-zero groups)
        let valid_2_4 = Tensor::from_f64(
            &[
                0.0, 1.5, 0.0, -2.5, 0.0, 0.0, 0.0, 0.0, // row 0: (1,3) and (0,1)
                3.0, 0.0, 0.0, 0.0, -0.5, 0.0, 4.0, 0.0, // row 1: (0,1) and (0,2)
            ],
            &[2, 8],
            Device::Cpu,
        )?;
        let sp_valid = SparseSemiStructuredTensor::from_dense(&valid_2_4, false)?;
        assert_eq!(sp_valid.shape().dims(), &[2, 8]);
        assert_eq!(sp_valid.compressed_values().dims(), &[2, 4]);
        assert_eq!(sp_valid.metadata().dims(), &[2, 2]);
        assert_eq!(sp_valid.metadata().dtype(), DType::U8);
        assert_eq!(
            sp_valid.metadata().to_bytes()?,
            vec![
                pack_2_4(1, 3),
                pack_2_4(0, 1),
                pack_2_4(0, 1),
                pack_2_4(0, 2),
            ]
        );
        assert_close_f64(
            "semi_roundtrip",
            &sp_valid.to_dense()?.to_f64_vec()?,
            &valid_2_4.to_f64_vec()?,
            1e-14,
        );

        // 4. prune_to_2_4 = true keeps 2 largest-magnitude elements, breaking ties by lower index
        let to_prune = Tensor::from_f64(
            &[
                1.0, 2.0, -2.0, 2.0, // tie among idx 1,2,3 (mag 2.0) -> keeps (1, 2)
                -3.0, 1.0, 4.0, -2.0, // top 2 are idx 0 (-3) and idx 2 (4) -> keeps (0, 2)
            ],
            &[2, 4],
            Device::Cpu,
        )?;
        let pruned = SparseSemiStructuredTensor::from_dense(&to_prune, true)?;
        assert_eq!(
            pruned.metadata().to_bytes()?,
            vec![pack_2_4(1, 2), pack_2_4(0, 2)]
        );
        assert_close_f64(
            "semi_pruned_comp",
            &pruned.compressed_values().to_f64_vec()?,
            &[2.0, -2.0, -3.0, 4.0],
            1e-14,
        );
        assert_close_f64(
            "semi_pruned_dense",
            &pruned.to_dense()?.to_f64_vec()?,
            &[0.0, 2.0, -2.0, 0.0, -3.0, 0.0, 4.0, 0.0],
            1e-14,
        );

        // 5. semi_structured_mm forward parity and F64 gradcheck wrt BOTH compressed_values and rhs
        let rhs = Tensor::from_f64(
            &[
                0.4, -0.9, 1.1, //
                -0.2, 0.7, 0.3, //
                1.3, -0.5, 0.8, //
                -1.1, 0.6, -0.4, //
                0.9, 1.2, -0.7, //
                -0.3, 0.2, 1.4, //
                0.5, -1.0, 0.6, //
                -0.8, 0.4, -1.2,
            ],
            &[8, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        let mm_out = semi_structured_mm(&sp_valid, &rhs)?;
        let mm_ref = valid_2_4.matmul(&rhs)?;
        assert_close_f64(
            "semi_mm_f64",
            &mm_out.to_f64_vec()?,
            &mm_ref.to_f64_vec()?,
            1e-12,
        );

        let comp_vals = sp_valid
            .compressed_values()
            .detach()
            .with_requires_grad(true);
        let meta = sp_valid.metadata().clone();
        gradcheck(
            |ins| {
                let s = SparseSemiStructuredTensor::new(
                    ins[0].clone(),
                    meta.clone(),
                    Shape::new(&[2, 8]),
                )?;
                semi_structured_mm(&s, &ins[1])
            },
            &[&comp_vals, &rhs],
            GradcheckConfig::default(),
        )?;

        // 6. semi_structured_linear (3D [2, 3, 8] and 1D [8]) with bias + F64 gradcheck
        let x3d = Tensor::from_f64(
            &(0..48)
                .map(|i| ((i as f64) * 0.17 - 2.0).sin())
                .collect::<Vec<_>>(),
            &[2, 3, 8],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let bias = Tensor::from_f64(&[0.35, -0.8], &[2], Device::Cpu)?.with_requires_grad(true);

        let lin_out = semi_structured_linear(&x3d, &sp_valid, Some(&bias))?;
        let lin_ref = x3d.matmul(&valid_2_4.t()?)?.add(&bias)?;
        assert_eq!(lin_out.dims(), &[2, 3, 2]);
        assert_close_f64(
            "semi_linear_3d",
            &lin_out.to_f64_vec()?,
            &lin_ref.to_f64_vec()?,
            1e-12,
        );

        let x1d = Tensor::from_f64(
            &[0.5, -0.3, 1.2, 0.8, -0.4, 0.9, 0.2, -1.1],
            &[8],
            Device::Cpu,
        )?;
        let lin_1d = semi_structured_linear(&x1d, &sp_valid, None)?;
        let lin_1d_ref = x1d.unsqueeze(0)?.matmul(&valid_2_4.t()?)?.squeeze()?;
        assert_eq!(lin_1d.dims(), &[2]);
        assert_close_f64(
            "semi_linear_1d",
            &lin_1d.to_f64_vec()?,
            &lin_1d_ref.to_f64_vec()?,
            1e-12,
        );

        gradcheck(
            |ins| {
                let w = SparseSemiStructuredTensor::new(
                    ins[1].clone(),
                    meta.clone(),
                    Shape::new(&[2, 8]),
                )?;
                semi_structured_linear(&ins[0], &w, Some(&ins[2]))
            },
            &[&x3d, &comp_vals, &bias],
            GradcheckConfig::default(),
        )?;

        // 7. F16/BF16 and Meta support
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let w_dt = SparseSemiStructuredTensor::from_dense(&valid_2_4.to_dtype(dt)?, false)?;
            assert_eq!(w_dt.dtype(), dt);
            let b_dt = rhs.detach().to_dtype(dt)?;
            let y_dt = semi_structured_mm(&w_dt, &b_dt)?;
            assert_eq!(y_dt.dtype(), dt);
            assert_close_f32(
                "semi_mm_dt",
                &y_dt.to_f32_vec()?,
                &mm_ref.to_f32_vec()?,
                5e-2,
            );
        }

        let m_w = SparseSemiStructuredTensor::from_dense(
            &Tensor::zeros(&[4, 8], DType::F32, Device::Meta)?,
            true,
        )?;
        let m_x = Tensor::zeros(&[2, 3, 8], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_b = Tensor::zeros(&[4], DType::F32, Device::Meta)?.with_requires_grad(true);
        let m_y = semi_structured_linear(&m_x, &m_w, Some(&m_b))?;
        assert_eq!(m_y.device(), Device::Meta);
        assert_eq!(m_y.dims(), &[2, 3, 4]);
        assert!(m_y.requires_grad());
        Ok(())
    }

    #[test]
    fn bsr_bsc_duplicate_block_coords_and_lane_overflow_rejected() -> FireResult<()> {
        // BSR: duplicate block col within the same block row
        let crow_dup = Tensor::from_i64(&[0, 2, 2], &[3], Device::Cpu)?;
        let col_dup = Tensor::from_i64(&[1, 1], &[2], Device::Cpu)?;
        let vals_2 = Tensor::from_f32(&[1.0; 12], &[2, 2, 3], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(crow_dup, col_dup, vals_2.clone(), Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // BSR: non-adjacent duplicate block col within the same block row
        let crow_nonadj = Tensor::from_i64(&[0, 3], &[2], Device::Cpu)?;
        let col_nonadj = Tensor::from_i64(&[0, 2, 0], &[3], Device::Cpu)?;
        let vals_3 = Tensor::from_f32(&[1.0; 18], &[3, 2, 3], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(crow_nonadj, col_nonadj, vals_3.clone(), Shape::new(&[2, 9])),
            Err(FireError::InvalidArgument(_))
        ));

        // BSR: lane count (3) exceeds kb (2)
        let crow_over = Tensor::from_i64(&[0, 3, 3], &[3], Device::Cpu)?;
        let col_over = Tensor::from_i64(&[0, 1, 0], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseBsrTensor::new(crow_over, col_over, vals_3, Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // BSR: same block col in *different* block rows and unsorted unique cols in one row succeed
        let crow_ok_diff = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
        let col_ok_diff = Tensor::from_i64(&[1, 1], &[2], Device::Cpu)?;
        assert!(SparseBsrTensor::new(
            crow_ok_diff,
            col_ok_diff,
            vals_2.clone(),
            Shape::new(&[4, 6])
        )
        .is_ok());

        let crow_ok_unsorted = Tensor::from_i64(&[0, 2], &[2], Device::Cpu)?;
        let col_ok_unsorted = Tensor::from_i64(&[2, 0], &[2], Device::Cpu)?;
        assert!(SparseBsrTensor::new(
            crow_ok_unsorted,
            col_ok_unsorted,
            vals_2.clone(),
            Shape::new(&[2, 9])
        )
        .is_ok());

        // BSC: duplicate block row within the same block column
        let ccol_dup = Tensor::from_i64(&[0, 2, 2], &[3], Device::Cpu)?;
        let row_dup = Tensor::from_i64(&[0, 0], &[2], Device::Cpu)?;
        assert!(matches!(
            SparseBscTensor::new(ccol_dup, row_dup, vals_2.clone(), Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // BSC: lane count (3) exceeds mb (2)
        let ccol_over = Tensor::from_i64(&[0, 3, 3], &[3], Device::Cpu)?;
        let row_over = Tensor::from_i64(&[0, 1, 0], &[3], Device::Cpu)?;
        let vals_3b = Tensor::from_f32(&[1.0; 18], &[3, 2, 3], Device::Cpu)?;
        assert!(matches!(
            SparseBscTensor::new(ccol_over, row_over, vals_3b, Shape::new(&[4, 6])),
            Err(FireError::InvalidArgument(_))
        ));

        // BSC: same block row in distinct block columns succeeds
        let ccol_ok = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
        let row_ok = Tensor::from_i64(&[1, 1], &[2], Device::Cpu)?;
        assert!(SparseBscTensor::new(ccol_ok, row_ok, vals_2, Shape::new(&[4, 6])).is_ok());
        Ok(())
    }

    #[test]
    fn bsr_mm_ieee754_zero_and_bsr_addmm_alpha_zero_and_bsc_empty() -> FireResult<()> {
        // [M1] Explicit 0.0 inside a stored BSR block obeys IEEE-754 0.0 * Inf = NaN
        let crow = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
        let col = Tensor::from_i64(&[0], &[1], Device::Cpu)?;
        let vals = Tensor::from_f64(&[0.0, 2.0, 1.0, 0.0], &[1, 2, 2], Device::Cpu)?;
        let bsr = SparseBsrTensor::new(crow, col, vals, Shape::new(&[2, 2]))?;
        let rhs_inf = Tensor::from_f64(&[f64::INFINITY, 1.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let out = bsr_mm(&bsr, &rhs_inf)?;
        let out_v = out.to_f64_vec()?;
        assert!(
            out_v[0].is_nan(),
            "explicit 0.0 * Inf inside BSR block must produce NaN, got {}",
            out_v[0]
        );
        assert!((out_v[1] - 8.0).abs() < 1e-12);

        // [M2] bsr_addmm alpha == 0.0 short-circuits before bsr_mm (both beta == 0.0 and beta != 0.0)
        let crow_nan = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
        let col_nan = Tensor::from_i64(&[0], &[1], Device::Cpu)?;
        let vals_nan = Tensor::from_f64(
            &[f64::NAN, 1.0, 2.0, f64::INFINITY],
            &[1, 2, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let bsr_nan = SparseBsrTensor::new(
            crow_nan.clone(),
            col_nan.clone(),
            vals_nan.clone(),
            Shape::new(&[2, 2]),
        )?;
        let dense_nan =
            Tensor::from_f64(&[f64::INFINITY, 1.0, f64::NAN, 2.0], &[2, 2], Device::Cpu)?
                .with_requires_grad(true);
        let input_nan = Tensor::from_f64(&[f64::NAN, f64::INFINITY], &[2], Device::Cpu)?
            .with_requires_grad(true);

        // alpha == 0.0, beta == 0.0: exact zeros output & exact zero grads
        let y00 = bsr_addmm(&input_nan, &bsr_nan, &dense_nan, 0.0, 0.0)?;
        assert_close_f64("bsr_addmm_a0_b0", &y00.to_f64_vec()?, &[0.0; 4], 1e-14);
        y00.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "a0_b0_gin",
            &input_nan
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0, 0.0],
            1e-14,
        );
        assert_close_f64(
            "a0_b0_gval",
            &vals_nan
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0; 4],
            1e-14,
        );
        assert_close_f64(
            "a0_b0_gdense",
            &dense_nan
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0; 4],
            1e-14,
        );

        // alpha == 0.0, beta == 2.5 with broadcastable input [2] -> [2, 2]
        let input_ok = Tensor::from_f64(&[1.5, -2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let vals_nan2 = vals_nan.detach().with_requires_grad(true);
        let bsr_nan2 =
            SparseBsrTensor::new(crow_nan, col_nan, vals_nan2.clone(), Shape::new(&[2, 2]))?;
        let dense_nan2 = dense_nan.detach().with_requires_grad(true);
        let y0b = bsr_addmm(&input_ok, &bsr_nan2, &dense_nan2, 2.5, 0.0)?;
        assert_close_f64(
            "bsr_addmm_a0_b25",
            &y0b.to_f64_vec()?,
            &[3.75, -5.0, 3.75, -5.0],
            1e-14,
        );
        y0b.sum_dims(&[], false)?.backward()?;
        // Each col element of [2] is broadcast across 2 rows => grad_input = [2 * 2.5, 2 * 2.5] = [5.0, 5.0]
        assert_close_f64(
            "a0_b25_gin",
            &input_ok
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[5.0, 5.0],
            1e-14,
        );
        assert_close_f64(
            "a0_b25_gval",
            &vals_nan2
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0; 4],
            1e-14,
        );
        assert_close_f64(
            "a0_b25_gdense",
            &dense_nan2
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0; 4],
            1e-14,
        );

        // [m2] bsc_mm empty short-circuit on CPU with autograd
        let empty_bsc =
            SparseBscTensor::from_dense(&Tensor::zeros(&[4, 6], DType::F64, Device::Cpu)?, (2, 3))?;
        let rhs_rg = Tensor::ones(&[6, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let bsc_empty_out = bsc_mm(&empty_bsc, &rhs_rg)?;
        assert_eq!(bsc_empty_out.dims(), &[4, 2]);
        assert_close_f64("bsc_empty", &bsc_empty_out.to_f64_vec()?, &[0.0; 8], 1e-14);
        bsc_empty_out.sum_dims(&[], false)?.backward()?;
        assert_close_f64(
            "bsc_empty_grad",
            &rhs_rg
                .grad()
                .ok_or_else(|| FireError::BackendError("missing grad".into()))?
                .to_f64_vec()?,
            &[0.0; 12],
            1e-14,
        );
        Ok(())
    }

    #[test]
    fn sampled_addmm_f64_non_dyadic_and_f16_bf16_higher_order() -> FireResult<()> {
        let crow = Tensor::from_i64(&[0, 1, 2], &[3], Device::Cpu)?;
        let col = Tensor::from_i64(&[1, 0], &[2], Device::Cpu)?;
        let vals = Tensor::from_f64(&[1.0, -2.0], &[2], Device::Cpu)?;
        let sp = SparseCsrTensor::new(crow.clone(), col.clone(), vals, Shape::new(&[2, 2]))?;
        let m1 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let m2 = Tensor::from_f64(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;

        // Non-dyadic F64 beta/alpha preserves full f64 precision via host fallback
        let beta = 0.1f64;
        let alpha = 0.3f64;
        let out = sampled_addmm(&sp, &m1, &m2, beta, alpha)?;
        let expected = [
            beta * 1.0 + alpha * (1.0 * 6.0 + 2.0 * 8.0),
            beta * (-2.0) + alpha * (3.0 * 5.0 + 4.0 * 7.0),
        ];
        assert_close_f64(
            "sampled_f64_nondyadic",
            &out.values().to_f64_vec()?,
            &expected,
            1e-14,
        );

        // [m1] Higher-order create_graph = true on F16 and BF16 via F32 upcast
        for dt in [DType::F16, DType::BF16] {
            let v_dt = Tensor::from_f32(&[1.0, -2.0], &[2], Device::Cpu)?
                .to_dtype(dt)?
                .with_requires_grad(true);
            let m1_dt = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?
                .to_dtype(dt)?
                .with_requires_grad(true);
            let m2_dt = Tensor::from_f32(&[0.5, -1.0, 1.5, 0.25], &[2, 2], Device::Cpu)?
                .to_dtype(dt)?
                .with_requires_grad(true);
            let sp_dt = SparseCsrTensor::new(crow.clone(), col.clone(), v_dt, Shape::new(&[2, 2]))?;
            let y_dt = sampled_addmm(&sp_dt, &m1_dt, &m2_dt, 1.0, 1.0)?;
            let loss_dt = y_dt.values().mul(y_dt.values())?.sum_dims(&[], false)?;
            let g1 = grad_ext(
                &[loss_dt],
                std::slice::from_ref(&m1_dt),
                None,
                false,
                true,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
            assert_eq!(g1.dtype(), dt);
            assert!(
                g1.requires_grad(),
                "sampled_addmm {dt} create_graph=true must keep g1 differentiable"
            );
            let g2 = grad_ext(
                &[g1.sum_dims(&[], false)?],
                &[m1_dt],
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
            assert_eq!(g2.dtype(), dt);
            assert_eq!(g2.dims(), &[2, 2]);
        }
        Ok(())
    }

    #[test]
    fn semi_structured_2_4_metadata_strict_validation() -> FireResult<()> {
        let comp = Tensor::from_f32(&[1.0, 2.0], &[1, 2], Device::Cpu)?;

        // Upper-bit-nonzero bytes must be rejected
        for byte in [0x14u8, 0x24, 0x48, 0x84, 0xf4, 0xff] {
            let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
            assert!(
                matches!(
                    SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])),
                    Err(FireError::InvalidArgument(_))
                ),
                "expected upper-bit-nonzero metadata byte 0x{byte:02x} to be rejected"
            );
        }

        // Duplicate index pairs (i0 == i1) must be rejected
        for byte in [0x00u8, 0x05, 0x0a, 0x0f] {
            let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
            assert!(
                matches!(
                    SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])),
                    Err(FireError::InvalidArgument(_))
                ),
                "expected duplicate metadata byte 0x{byte:02x} to be rejected"
            );
        }

        // Reversed index pairs (i0 > i1) must be rejected
        for byte in [0x01u8, 0x02, 0x03, 0x06, 0x07, 0x0b] {
            let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
            assert!(
                matches!(
                    SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])),
                    Err(FireError::InvalidArgument(_))
                ),
                "expected reversed metadata byte 0x{byte:02x} to be rejected"
            );
        }

        // All 6 canonical pairs (0 <= i0 < i1 <= 3) must be accepted
        for byte in [0x04u8, 0x08, 0x0c, 0x09, 0x0d, 0x0e] {
            let meta = Tensor::from_bytes(&[byte], &[1, 1], DType::U8, Device::Cpu)?;
            assert!(
                SparseSemiStructuredTensor::new(comp.clone(), meta, Shape::new(&[1, 4])).is_ok(),
                "expected canonical metadata byte 0x{byte:02x} to be accepted"
            );
        }
        Ok(())
    }

    #[test]
    fn bsr_bsc_sampled_and_semi_igpu_parity_when_available() -> FireResult<()> {
        let _guard = crate::IGPU_STATS_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !fire_backend::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return Ok(());
            }
            panic!(
                "Expected local OpenCL iGPU to be available (set FIRE_ALLOW_NO_IGPU=1 on CPU-only runners)"
            );
        }
        let dense_cpu = Tensor::from_f32(
            &[
                0.0, 1.5, 0.0, -2.0, //
                3.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 2.5, -1.0, //
                0.0, 0.0, 0.5, 4.0,
            ],
            &[4, 4],
            Device::Cpu,
        )?;
        let rhs_cpu = Tensor::from_f32(
            &[0.5, -0.3, 1.2, 0.7, -0.8, 1.4, 0.9, -1.1],
            &[4, 2],
            Device::Cpu,
        )?;

        let dense_gpu = dense_cpu.to_device(Device::Igpu)?;
        let rhs_gpu = rhs_cpu.to_device(Device::Igpu)?.with_requires_grad(true);

        // BSR on Igpu (forward + native dispatch telemetry + backward)
        let bsr_gpu = SparseBsrTensor::from_dense(&dense_gpu, (2, 2))?;
        let before_bsr = fire_backend::execution_stats();
        let bsr_out = bsr_mm(&bsr_gpu, &rhs_gpu)?;
        let after_bsr = fire_backend::execution_stats();
        assert!(
            after_bsr.igpu_ops > before_bsr.igpu_ops,
            "bsr_mm on Igpu must execute natively (before={}, after={})",
            before_bsr.igpu_ops,
            after_bsr.igpu_ops
        );
        assert_eq!(
            after_bsr.cpu_fallback_ops, before_bsr.cpu_fallback_ops,
            "bsr_mm on Igpu must run with zero CPU fallback"
        );
        let ref_out = dense_cpu.matmul(&rhs_cpu)?.to_f32_vec()?;
        assert_eq!(bsr_out.device(), Device::Igpu);
        assert_close_f32("igpu_bsr_mm", &bsr_out.to_f32_vec()?, &ref_out, 1e-4);
        bsr_out.sum_dims(&[], false)?.backward()?;
        let rhs_cpu_rg = rhs_cpu.detach().with_requires_grad(true);
        dense_cpu
            .matmul(&rhs_cpu_rg)?
            .sum_dims(&[], false)?
            .backward()?;
        assert_close_f32(
            "igpu_bsr_mm_grad_rhs",
            &rhs_gpu
                .grad()
                .ok_or_else(|| FireError::BackendError("missing gpu grad".into()))?
                .to_f32_vec()?,
            &rhs_cpu_rg
                .grad()
                .ok_or_else(|| FireError::BackendError("missing cpu grad".into()))?
                .to_f32_vec()?,
            1e-4,
        );

        // BSC on Igpu
        let bsc_gpu = SparseBscTensor::from_dense(&dense_gpu, (2, 2))?;
        let bsc_out = bsc_mm(&bsc_gpu, &rhs_gpu.detach())?;
        assert_eq!(bsc_out.device(), Device::Igpu);
        assert_close_f32("igpu_bsc_mm", &bsc_out.to_f32_vec()?, &ref_out, 1e-4);

        // sampled_addmm on Igpu (forward + native dispatch telemetry + backward wrt mat1)
        let csr_cpu = SparseCsrTensor::from_dense(&dense_cpu)?;
        let csr_gpu = SparseCsrTensor::from_dense(&dense_gpu)?;
        let m1_cpu = Tensor::from_f32(&[0.5; 12], &[4, 3], Device::Cpu)?;
        let m2_cpu = Tensor::from_f32(&[0.25; 12], &[3, 4], Device::Cpu)?;
        let m1_gpu = m1_cpu.to_device(Device::Igpu)?;
        let m2_gpu = m2_cpu.to_device(Device::Igpu)?;
        let s_cpu = sampled_addmm(&csr_cpu, &m1_cpu, &m2_cpu, 1.5, 2.0)?;
        let before_sampled = fire_backend::execution_stats();
        let s_gpu = sampled_addmm(&csr_gpu, &m1_gpu, &m2_gpu, 1.5, 2.0)?;
        let after_sampled = fire_backend::execution_stats();
        assert!(
            after_sampled.igpu_ops > before_sampled.igpu_ops,
            "sampled_addmm on Igpu must execute natively (before={}, after={})",
            before_sampled.igpu_ops,
            after_sampled.igpu_ops
        );
        assert_eq!(
            after_sampled.cpu_fallback_ops, before_sampled.cpu_fallback_ops,
            "sampled_addmm on Igpu must run with zero CPU fallback"
        );
        assert_eq!(s_gpu.device(), Device::Igpu);
        assert_close_f32(
            "igpu_sampled_addmm",
            &s_gpu.values().to_f32_vec()?,
            &s_cpu.values().to_f32_vec()?,
            1e-4,
        );

        let m1_gpu_rg = m1_gpu.detach().with_requires_grad(true);
        let s_gpu_rg = sampled_addmm(&csr_gpu, &m1_gpu_rg, &m2_gpu, 1.5, 2.0)?;
        let loss_s_gpu = s_gpu_rg.values().sum_dims(&[], false)?;
        let before_sampled_bwd = fire_backend::execution_stats();
        loss_s_gpu.backward()?;
        let after_sampled_bwd = fire_backend::execution_stats();
        assert!(
            after_sampled_bwd.igpu_ops > before_sampled_bwd.igpu_ops,
            "sampled_addmm backward wrt mat1 on Igpu must execute natively"
        );
        assert_eq!(
            after_sampled_bwd.cpu_fallback_ops, before_sampled_bwd.cpu_fallback_ops,
            "sampled_addmm backward wrt mat1 on Igpu must run with zero CPU fallback"
        );

        // 2:4 semi-structured on Igpu (forward + native dispatch telemetry)
        let semi_gpu = SparseSemiStructuredTensor::from_dense(&dense_gpu, false)?;
        let rhs_gpu_det = rhs_gpu.detach();
        let before_semi = fire_backend::execution_stats();
        let semi_out = semi_structured_mm(&semi_gpu, &rhs_gpu_det)?;
        let after_semi = fire_backend::execution_stats();
        assert!(
            after_semi.igpu_ops > before_semi.igpu_ops,
            "semi_structured_mm on Igpu must execute natively (before={}, after={})",
            before_semi.igpu_ops,
            after_semi.igpu_ops
        );
        assert_eq!(
            after_semi.cpu_fallback_ops, before_semi.cpu_fallback_ops,
            "semi_structured_mm on Igpu must run with zero CPU fallback"
        );
        assert_eq!(semi_out.device(), Device::Igpu);
        assert_close_f32("igpu_semi_mm", &semi_out.to_f32_vec()?, &ref_out, 1e-4);
        Ok(())
    }
}
