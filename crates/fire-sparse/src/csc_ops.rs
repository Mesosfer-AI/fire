//! Compressed Sparse Column (`SparseCscTensor`), diagonal matrix construction (`spdiags`),
//! differentiable sparse linear solve (`spsolve` / `spsolve_csc`), and sparse reductions/softmax
//! (`sparse_sum`, `sparse_softmax`, `sparse_log_softmax`).

use std::cmp::Ordering;
use std::collections::HashSet;
use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::coo::{build_coo_indices, SparseCooTensor};
use crate::csr::SparseCsrTensor;
use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, f32_vec_to_float_tensor,
    indices_from_usize, preferred_index_dtype, read_indices_le, validate_float_dtype,
    validate_index_dtype, validate_same_device, validate_same_dtype,
};

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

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

fn read_signed_i64_vec(tensor: &Tensor, op: &str) -> FireResult<Vec<i64>> {
    match tensor.dtype() {
        DType::I32 => Ok(tensor.to_i32_vec()?.into_iter().map(i64::from).collect()),
        DType::I64 => tensor.to_i64_vec(),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: offset tensor must have I32 or I64 dtype, got {other}"
        ))),
    }
}

// ---------------------------------------------------------------------------
// 1. SparseCscTensor
// ---------------------------------------------------------------------------

/// Two-dimensional sparse matrix stored in Compressed Sparse Column (`CSC`) format.
///
/// Stores `ccol_indices` (`[cols + 1]`), `row_indices` (`[nnz]`), floating-point `values`
/// (`[nnz]`), and logical 2D `shape = [rows, cols]`, matching PyTorch `torch.sparse_csc_tensor`.
#[derive(Debug, Clone)]
pub struct SparseCscTensor {
    ccol_indices: Tensor,
    row_indices: Tensor,
    values: Tensor,
    shape: Shape,
}

impl SparseCscTensor {
    /// Constructs a 2D CSC sparse tensor after validating shapes, dtypes, device consistency,
    /// `ccol_indices` length `cols + 1`, `ccol[0] == 0`, monotonicity `ccol[j] <= ccol[j + 1]`,
    /// `ccol[cols] == nnz`, `row_indices.len() == nnz`, and row bounds `0 <= row < rows`.
    pub fn new(
        ccol_indices: Tensor,
        row_indices: Tensor,
        values: Tensor,
        shape: Shape,
    ) -> FireResult<Self> {
        if shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCscTensor::new() requires a 2D shape [rows, cols], got {shape}"
            )));
        }
        let _ = shape.checked_numel()?;
        let rows = shape.dims()[0];
        let cols = shape.dims()[1];
        let expected_ccol_len = checked_add_usize(cols, 1, "SparseCscTensor::new")?;

        if ccol_indices.rank() != 1 || ccol_indices.dims()[0] != expected_ccol_len {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCscTensor::new() expects ccol_indices of shape [{expected_ccol_len}], got {}",
                ccol_indices.shape()
            )));
        }
        if row_indices.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCscTensor::new() expects 1D row_indices of shape [nnz], got {}",
                row_indices.shape()
            )));
        }
        if values.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCscTensor::new() expects 1D values of shape [nnz], got {}",
                values.shape()
            )));
        }
        let nnz = row_indices.dims()[0];
        if values.dims()[0] != nnz {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCscTensor::new() nnz mismatch: row_indices has {nnz} entries, values has {}",
                values.dims()[0]
            )));
        }

        validate_index_dtype(ccol_indices.dtype(), "SparseCscTensor::new")?;
        validate_index_dtype(row_indices.dtype(), "SparseCscTensor::new")?;
        if ccol_indices.dtype() != row_indices.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "SparseCscTensor::new() expects ccol_indices ({}) and row_indices ({}) to have the same dtype",
                ccol_indices.dtype(),
                row_indices.dtype()
            )));
        }
        validate_float_dtype(values.dtype(), "SparseCscTensor::new")?;
        validate_same_device(
            ccol_indices.device(),
            row_indices.device(),
            "SparseCscTensor::new",
        )?;
        validate_same_device(
            ccol_indices.device(),
            values.device(),
            "SparseCscTensor::new",
        )?;

        let device = values.device();
        if device != Device::Meta {
            record_host_fallback(device);
            let ccol = read_nonneg_indices(&ccol_indices, "SparseCscTensor::new")?;
            if ccol[0] != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "SparseCscTensor::new(): ccol_indices[0] must be 0, got {}",
                    ccol[0]
                )));
            }
            for (j, w) in ccol.windows(2).enumerate() {
                if w[0] > w[1] {
                    return Err(FireError::InvalidArgument(format!(
                        "SparseCscTensor::new(): ccol_indices must be non-decreasing, got ccol[{j}]={} > ccol[{}]={}",
                        w[0],
                        j + 1,
                        w[1]
                    )));
                }
            }
            if ccol[cols] != nnz {
                return Err(FireError::InvalidArgument(format!(
                    "SparseCscTensor::new(): ccol_indices[{cols}] ({}) must equal nnz ({nnz})",
                    ccol[cols]
                )));
            }
            if nnz > 0 {
                let _ = row_indices.to_index_usize_vec(rows, "SparseCscTensor::new")?;
            }
        }

        Ok(Self {
            ccol_indices,
            row_indices,
            values,
            shape,
        })
    }

    pub(crate) fn extract_structure(&self, op: &str) -> FireResult<(Vec<usize>, Vec<usize>)> {
        let rows = self.shape.dims()[0];
        let cols = self.shape.dims()[1];
        let nnz = self.nnz();
        let ccol = read_indices_le(&self.ccol_indices, nnz, op)?;
        if ccol.len() != cols + 1 || ccol[0] != 0 || ccol[cols] != nnz {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid CSC ccol_indices bounds (len={}, ccol[0]={}, ccol[cols]={}, nnz={nnz})",
                ccol.len(),
                ccol.first().copied().unwrap_or(0),
                ccol.last().copied().unwrap_or(0),
            )));
        }
        for (j, w) in ccol.windows(2).enumerate() {
            if w[0] > w[1] {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: non-monotonic ccol_indices at col {j} ({} > {})",
                    w[0], w[1]
                )));
            }
        }
        let row_vec = if nnz == 0 {
            Vec::new()
        } else {
            self.row_indices.to_index_usize_vec(rows, op)?
        };
        Ok((ccol, row_vec))
    }

    /// Returns the `[cols + 1]` compressed column-pointer tensor.
    #[inline]
    pub fn ccol_indices(&self) -> &Tensor {
        &self.ccol_indices
    }

    /// Returns the `[nnz]` row index tensor.
    #[inline]
    pub fn row_indices(&self) -> &Tensor {
        &self.row_indices
    }

    /// Returns the `[nnz]` floating-point values tensor.
    #[inline]
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    /// Returns the logical 2D matrix shape `[rows, cols]`.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the number of stored entries (`values.dims()[0]`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.dims()[0]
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

    /// Extracts all strictly non-zero entries (`val != 0.0`) from a 2D dense tensor into a
    /// `SparseCscTensor`, preserving autograd gradients wrt `dense`.
    pub fn from_dense(dense: &Tensor) -> FireResult<Self> {
        if dense.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCscTensor::from_dense() requires a 2D tensor, got {}",
                dense.shape()
            )));
        }
        let dtype = dense.dtype();
        let device = dense.device();
        validate_float_dtype(dtype, "SparseCscTensor::from_dense")?;
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCscTensor::from_dense() cannot materialize non-zero entries from a Meta tensor"
                    .into(),
            ));
        }

        let rows = dense.dims()[0];
        let cols = dense.dims()[1];
        let total = dense.shape().checked_numel()?;
        let ccol_len = checked_add_usize(cols, 1, "SparseCscTensor::from_dense")?;
        let shape = Shape::new(&[rows, cols]);

        if total == 0 {
            let idx_dtype = preferred_index_dtype(rows.max(cols));
            let ccol_indices = Tensor::zeros(&[ccol_len], idx_dtype, device)?;
            let row_indices = Tensor::zeros(&[0], idx_dtype, device)?;
            let empty_vals = Tensor::zeros(&[0], dtype, device)?;
            let values = attach_zero_grad_like(dense, empty_vals)?;
            return Ok(Self {
                ccol_indices,
                row_indices,
                values,
                shape,
            });
        }

        record_host_fallback(device);
        let mut ccol = vec![0usize; ccol_len];
        let mut row_list = Vec::new();
        let mut flat_indices = Vec::new();
        let mut vals_f64: Vec<f64> = Vec::new();
        let mut vals_f32: Vec<f32> = Vec::new();

        if dtype == DType::F64 {
            let data = dense.to_f64_vec()?;
            for c in 0..cols {
                for r in 0..rows {
                    let flat = r * cols + c;
                    let v = data[flat];
                    if v != 0.0 {
                        row_list.push(r);
                        flat_indices.push(flat);
                        vals_f64.push(v);
                    }
                }
                ccol[c + 1] = row_list.len();
            }
        } else {
            let data = dense.to_f32_vec()?;
            for c in 0..cols {
                for r in 0..rows {
                    let flat = r * cols + c;
                    let v = data[flat];
                    if v != 0.0 {
                        row_list.push(r);
                        flat_indices.push(flat);
                        vals_f32.push(v);
                    }
                }
                ccol[c + 1] = row_list.len();
            }
        }

        let nnz = row_list.len();
        let idx_dtype = preferred_index_dtype(rows.max(cols).max(nnz));
        let ccol_indices = indices_from_usize(
            &ccol,
            &[ccol_len],
            idx_dtype,
            device,
            "SparseCscTensor::from_dense",
        )?;
        let row_indices = indices_from_usize(
            &row_list,
            &[nnz],
            idx_dtype,
            device,
            "SparseCscTensor::from_dense",
        )?;

        let values = if nnz == 0 {
            let empty = Tensor::zeros(&[0], dtype, device)?;
            attach_zero_grad_like(dense, empty)?
        } else if is_grad_enabled() && dense.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor = indices_from_usize(
                &flat_indices,
                &[nnz],
                f_dtype,
                device,
                "SparseCscTensor::from_dense",
            )?;
            dense.reshape(&[total])?.index_select(0, &flat_tensor)?
        } else if dtype == DType::F64 {
            Tensor::from_f64(&vals_f64, &[nnz], device)?
        } else {
            f32_vec_to_float_tensor(&vals_f32, &[nnz], dtype, device)?
        };

        Ok(Self {
            ccol_indices,
            row_indices,
            values,
            shape,
        })
    }

    /// Materializes this CSC tensor into a dense `[rows, cols]` tensor, preserving autograd
    /// gradients wrt `self.values()`.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        let rows = self.shape.dims()[0];
        let cols = self.shape.dims()[1];
        let total = self.shape.checked_numel()?;
        let dtype = self.dtype();
        let device = self.device();
        let nnz = self.nnz();

        if device == Device::Meta {
            return Tensor::zeros(&[rows, cols], dtype, Device::Meta);
        }
        if nnz == 0 || total == 0 {
            let zeros = Tensor::zeros(&[rows, cols], dtype, device)?;
            return attach_zero_grad_like(&self.values, zeros);
        }

        record_host_fallback(device);
        let (ccol, row_list) = self.extract_structure("SparseCscTensor::to_dense")?;

        let mut flat_indices = Vec::with_capacity(nnz);
        for c in 0..cols {
            for &r in &row_list[ccol[c]..ccol[c + 1]] {
                let row_off = checked_mul_usize(r, cols, "SparseCscTensor::to_dense")?;
                let flat = checked_add_usize(row_off, c, "SparseCscTensor::to_dense")?;
                flat_indices.push(flat);
            }
        }

        let dense_raw = if dtype == DType::F64 {
            let vals = self.values.to_f64_vec()?;
            let mut dense = vec![0.0f64; total];
            for (&flat, &v) in flat_indices.iter().zip(&vals) {
                dense[flat] += v;
            }
            Tensor::from_f64(&dense, &[rows, cols], device)?
        } else {
            let vals = self.values.to_f32_vec()?;
            let mut dense = vec![0.0f32; total];
            for (&flat, &v) in flat_indices.iter().zip(&vals) {
                dense[flat] += v;
            }
            f32_vec_to_float_tensor(&dense, &[rows, cols], dtype, device)?
        };

        if is_grad_enabled() && self.values.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor = indices_from_usize(
                &flat_indices,
                &[nnz],
                f_dtype,
                device,
                "SparseCscTensor::to_dense",
            )?;
            apply_custom_function_multi(
                std::slice::from_ref(&self.values),
                dense_raw,
                std::slice::from_ref(&flat_tensor),
                Arc::new(move |saved, grad_out| {
                    let flat_g = grad_out.reshape(&[total])?;
                    let g_vals = flat_g.index_select(0, &saved[0])?;
                    Ok(vec![Some(g_vals)])
                }),
            )
        } else {
            Ok(dense_raw)
        }
    }

    /// Converts this CSC sparse tensor into COO format without copying `values`, preserving
    /// autograd and accurately marking `is_coalesced`.
    pub fn to_coo(&self) -> FireResult<SparseCooTensor> {
        let cols = self.shape.dims()[1];
        let nnz = self.nnz();
        let device = self.device();
        let idx_dtype = self.ccol_indices.dtype();

        if nnz == 0 {
            let indices = Tensor::zeros(&[2, 0], idx_dtype, device)?;
            return Ok(SparseCooTensor::from_validated_parts(
                indices,
                self.values.clone(),
                self.shape.clone(),
                true,
            ));
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCscTensor::to_coo() requires materialized ccol_indices on a non-Meta device when nnz > 0"
                    .into(),
            ));
        }

        record_host_fallback(device);
        let (ccol, rows) = self.extract_structure("SparseCscTensor::to_coo")?;
        let mut col_vec = Vec::with_capacity(nnz);
        for c in 0..cols {
            let count = ccol[c + 1] - ccol[c];
            col_vec.resize(col_vec.len() + count, c);
        }

        let strictly_row_major =
            (1..nnz).all(|i| (rows[i - 1], col_vec[i - 1]) < (rows[i], col_vec[i]));
        let indices = build_coo_indices(
            &rows,
            &col_vec,
            idx_dtype,
            device,
            "SparseCscTensor::to_coo",
        )?;
        Ok(SparseCooTensor::from_validated_parts(
            indices,
            self.values.clone(),
            self.shape.clone(),
            strictly_row_major,
        ))
    }

    /// Converts a COO sparse tensor into CSC format (coalescing duplicates first), preserving
    /// full autograd gradients wrt `coo.values()`.
    pub fn from_coo(coo: &SparseCooTensor) -> FireResult<Self> {
        let csr = SparseCsrTensor::from_coo(coo)?;
        Self::from_csr(&csr)
    }

    /// Converts a CSR sparse tensor into CSC format in `O(rows + cols + nnz)` time, preserving
    /// full autograd gradients wrt `csr.values()`.
    pub fn from_csr(csr: &SparseCsrTensor) -> FireResult<Self> {
        // CSR of A^T has identical compressed structure to CSC of A!
        let csr_t = csr.transpose_2d()?;
        Ok(Self {
            ccol_indices: csr_t.crow_indices().clone(),
            row_indices: csr_t.col_indices().clone(),
            values: csr_t.values().clone(),
            shape: csr.shape().clone(),
        })
    }

    /// Converts this CSC sparse tensor into CSR format in `O(rows + cols + nnz)` time, preserving
    /// full autograd gradients wrt `self.values()`.
    pub fn to_csr(&self) -> FireResult<SparseCsrTensor> {
        // Reinterpret CSC of A ([rows, cols]) as CSR of A^T ([cols, rows]), then transpose back.
        let rows = self.shape.dims()[0];
        let cols = self.shape.dims()[1];
        let as_csr_t = SparseCsrTensor::from_validated_parts(
            self.ccol_indices.clone(),
            self.row_indices.clone(),
            self.values.clone(),
            Shape::new(&[cols, rows]),
        );
        as_csr_t.transpose_2d()
    }
}

// ---------------------------------------------------------------------------
// 2. spdiags
// ---------------------------------------------------------------------------

/// Constructs a coalesced 2D [`SparseCooTensor`] of `shape = [M, N]` by placing rows of
/// `diagonals` (`[K, L]`) along the diagonals specified by signed `offsets` (`[K]`),
/// matching PyTorch `torch.sparse.spdiags` / SciPy `dia_matrix` indexing (`(j - d, j) <- diagonals[k, j]`).
///
/// Preserves full autograd gradients wrt `diagonals`.
pub fn spdiags(
    diagonals: &Tensor,
    offsets: &Tensor,
    shape: &[usize],
) -> FireResult<SparseCooTensor> {
    if shape.len() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "spdiags: expected 2D shape [M, N], got {shape:?}"
        )));
    }
    let out_shape = Shape::try_new(shape)?;
    let _ = out_shape.checked_numel()?;
    if diagonals.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "spdiags: `diagonals` must be 2D [K, L], got {}",
            diagonals.shape()
        )));
    }
    if offsets.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "spdiags: `offsets` must be 1D [K], got {}",
            offsets.shape()
        )));
    }
    let k_count = diagonals.dims()[0];
    let diag_len = diagonals.dims()[1];
    if offsets.dims()[0] != k_count {
        return Err(FireError::ShapeMismatch(format!(
            "spdiags: diagonals rows ({k_count}) != offsets length ({})",
            offsets.dims()[0]
        )));
    }
    validate_float_dtype(diagonals.dtype(), "spdiags")?;
    validate_index_dtype(offsets.dtype(), "spdiags")?;
    validate_same_device(diagonals.device(), offsets.device(), "spdiags")?;

    let m = shape[0];
    let n = shape[1];
    let dtype = diagonals.dtype();
    let device = diagonals.device();
    if device == Device::Meta {
        return Err(FireError::InvalidArgument(
            "spdiags: cannot materialize diagonal offsets from a Meta tensor".into(),
        ));
    }

    record_host_fallback(device);
    let offset_vals = read_signed_i64_vec(offsets, "spdiags")?;
    let mut seen_offsets = HashSet::with_capacity(offset_vals.len());
    for &d in &offset_vals {
        if !seen_offsets.insert(d) {
            return Err(FireError::InvalidArgument(format!(
                "spdiags: offsets must contain unique values, found duplicate {d}"
            )));
        }
    }

    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut flat_indices = Vec::new();

    for (k, &d) in offset_vals.iter().enumerate() {
        let j_start = d.max(0) as usize;
        let m_plus_d = (m as i64).saturating_add(d);
        let j_end_i64 = (n as i64).min(diag_len as i64).min(m_plus_d);
        if j_end_i64 <= j_start as i64 {
            continue;
        }
        let j_end = j_end_i64 as usize;
        let row_base = checked_mul_usize(k, diag_len, "spdiags")?;
        for j in j_start..j_end {
            let r = (j as i64 - d) as usize;
            rows.push(r);
            cols.push(j);
            flat_indices.push(checked_add_usize(row_base, j, "spdiags")?);
        }
    }

    let nnz = rows.len();
    let idx_dtype = preferred_index_dtype(m.max(n));
    let indices = build_coo_indices(&rows, &cols, idx_dtype, device, "spdiags")?;
    let total_diag_elems = checked_mul_usize(k_count, diag_len, "spdiags")?;

    let values = if nnz == 0 {
        let empty = Tensor::zeros(&[0], dtype, device)?;
        attach_zero_grad_like(diagonals, empty)?
    } else {
        let f_dtype = preferred_index_dtype(total_diag_elems);
        let flat_t = indices_from_usize(&flat_indices, &[nnz], f_dtype, device, "spdiags")?;
        diagonals
            .reshape(&[total_diag_elems])?
            .index_select(0, &flat_t)?
    };

    let coo = SparseCooTensor::from_validated_parts(indices, values, out_shape, false);
    coo.coalesce()
}

// ---------------------------------------------------------------------------
// 3. Differentiable Sparse Linear Solve (`spsolve` & `spsolve_csc`)
// ---------------------------------------------------------------------------

/// Sparse/banded-aware Gaussian elimination with partial pivoting solving `A x = b` in `f64`
/// for an `n x n` sparse matrix given as sorted per-row `(col, val)` lists and an `n x k`
/// row-major RHS `b`.
fn sparse_lu_solve_f64(
    n: usize,
    k: usize,
    mut rows: Vec<Vec<(usize, f64)>>,
    mut rhs: Vec<f64>,
) -> FireResult<Vec<f64>> {
    let mut col_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut max_abs = 0.0f64;
    for (r, row) in rows.iter().enumerate() {
        for &(c, v) in row {
            if !v.is_finite() {
                return Err(FireError::InvalidArgument(
                    "spsolve: matrix contains non-finite entries".into(),
                ));
            }
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            col_rows[c].push(r);
        }
    }
    if max_abs == 0.0 {
        return Err(FireError::InvalidArgument(
            "Singular matrix in spsolve".into(),
        ));
    }
    let pivot_tol = 1e-13 * max_abs;

    let mut active = vec![true; n];
    let mut seen = vec![0usize; n];
    let mut candidates: Vec<(usize, f64)> = Vec::new();
    type UpperRow = (usize, f64, Vec<(usize, f64)>);
    let mut upper: Vec<UpperRow> = Vec::with_capacity(n);
    let mut merged: Vec<(usize, f64)> = Vec::new();

    for col in 0..n {
        let stamp = col + 1;
        candidates.clear();
        let col_list = std::mem::take(&mut col_rows[col]);
        for r in col_list {
            if !active[r] || seen[r] == stamp {
                continue;
            }
            seen[r] = stamp;
            // All columns < col have already been eliminated, so `col` is at index 0 if present.
            if let Some(&(first_c, v)) = rows[r].first() {
                if first_c == col && v != 0.0 {
                    candidates.push((r, v));
                }
            }
        }

        let mut best_idx: Option<usize> = None;
        let mut best_abs = 0.0f64;
        for (idx, &(_, v)) in candidates.iter().enumerate() {
            let av = v.abs();
            if av > best_abs {
                best_abs = av;
                best_idx = Some(idx);
            }
        }

        let Some(p_idx) = best_idx else {
            return Err(FireError::InvalidArgument(
                "Singular matrix in spsolve".into(),
            ));
        };
        let (pivot_row, pivot_val) = candidates[p_idx];
        if !pivot_val.is_finite() || best_abs <= pivot_tol {
            return Err(FireError::InvalidArgument(
                "Singular matrix in spsolve".into(),
            ));
        }

        active[pivot_row] = false;
        let mut p_row_full = std::mem::take(&mut rows[pivot_row]);
        // Drop the leading pivot entry at column `col`.
        let u_row: Vec<(usize, f64)> = if p_row_full.len() > 1 {
            p_row_full.drain(1..).collect()
        } else {
            Vec::new()
        };

        let p_rhs_start = pivot_row * k;
        for &(r, a_rc) in &candidates {
            if r == pivot_row {
                continue;
            }
            let factor = a_rc / pivot_val;

            // Update RHS row r: rhs[r, :] -= factor * rhs[pivot_row, :]
            let r_rhs_start = r * k;
            for j in 0..k {
                let pv = rhs[p_rhs_start + j];
                rhs[r_rhs_start + j] -= factor * pv;
            }

            // Sparse sorted merge: rows[r][1..] - factor * u_row
            merged.clear();
            let r_tail = &rows[r][1..];
            let (mut i, mut j) = (0usize, 0usize);
            while i < r_tail.len() && j < u_row.len() {
                let (cr, vr) = r_tail[i];
                let (cu, vu) = u_row[j];
                match cr.cmp(&cu) {
                    Ordering::Less => {
                        merged.push((cr, vr));
                        i += 1;
                    }
                    Ordering::Greater => {
                        let nv = -factor * vu;
                        if nv != 0.0 {
                            merged.push((cu, nv));
                            col_rows[cu].push(r);
                        }
                        j += 1;
                    }
                    Ordering::Equal => {
                        let nv = vr - factor * vu;
                        if nv != 0.0 {
                            merged.push((cr, nv));
                        }
                        i += 1;
                        j += 1;
                    }
                }
            }
            while i < r_tail.len() {
                merged.push(r_tail[i]);
                i += 1;
            }
            while j < u_row.len() {
                let (cu, vu) = u_row[j];
                let nv = -factor * vu;
                if nv != 0.0 {
                    merged.push((cu, nv));
                    col_rows[cu].push(r);
                }
                j += 1;
            }
            rows[r].clear();
            rows[r].extend_from_slice(&merged);
        }

        upper.push((pivot_row, pivot_val, u_row));
    }

    // Back-substitution
    let mut x = vec![0.0f64; n * k];
    for col in (0..n).rev() {
        let (pivot_row, pivot_val, ref u_row) = upper[col];
        let p_rhs_start = pivot_row * k;
        let x_row_start = col * k;
        for j in 0..k {
            let mut sum = rhs[p_rhs_start + j];
            for &(c, u_val) in u_row {
                sum -= u_val * x[c * k + j];
            }
            x[x_row_start + j] = sum / pivot_val;
        }
    }
    Ok(x)
}

/// Builds deduplicated sorted sparse rows from CSR structure and values.
fn build_sorted_sparse_rows(
    n: usize,
    crow: &[usize],
    cols: &[usize],
    vals: &[f64],
) -> Vec<Vec<(usize, f64)>> {
    let mut rows = Vec::with_capacity(n);
    for r in 0..n {
        let start = crow[r];
        let end = crow[r + 1];
        let mut entries: Vec<(usize, f64)> =
            (start..end).map(|idx| (cols[idx], vals[idx])).collect();
        entries.sort_by_key(|&(c, _)| c);
        let mut dedup: Vec<(usize, f64)> = Vec::with_capacity(entries.len());
        for (c, v) in entries {
            if let Some(last) = dedup.last_mut() {
                if last.0 == c {
                    last.1 += v;
                    continue;
                }
            }
            dedup.push((c, v));
        }
        dedup.retain(|&(_, v)| v != 0.0);
        rows.push(dedup);
    }
    rows
}

/// Solves the sparse linear system `A x = b` where `A` is a square `[N, N]` [`SparseCsrTensor`]
/// and `b` is a dense 1-D `[N]` or 2-D `[N, K]` tensor, with full implicit-differentiation
/// autograd backward wrt both `a.values()` and `b`:
///
/// Given `grad_x`: solves `A^T z = grad_x`, then `grad_b = z` and
/// `grad_values[idx] = -sum_j z[row(idx), j] * x[col(idx), j]`.
pub fn spsolve(a: &SparseCsrTensor, b: &Tensor) -> FireResult<Tensor> {
    let n = a.shape().dims()[0];
    let cols_a = a.shape().dims()[1];
    if n != cols_a {
        return Err(FireError::ShapeMismatch(format!(
            "spsolve: matrix A must be square [N, N], got {}",
            a.shape()
        )));
    }
    if b.rank() != 1 && b.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "spsolve: right-hand side b must be 1D [N] or 2D [N, K], got {}",
            b.shape()
        )));
    }
    if b.dims()[0] != n {
        return Err(FireError::ShapeMismatch(format!(
            "spsolve: incompatible dimensions A={} and b={}",
            a.shape(),
            b.shape()
        )));
    }
    validate_same_device(a.device(), b.device(), "spsolve")?;
    validate_same_dtype(a.dtype(), b.dtype(), "spsolve")?;
    validate_float_dtype(a.dtype(), "spsolve")?;

    let dtype = a.dtype();
    let device = a.device();
    let is_1d = b.rank() == 1;
    let k = if is_1d { 1 } else { b.dims()[1] };
    let a_req = a.values().requires_grad();
    let b_req = b.requires_grad();

    if device == Device::Meta {
        let raw = Tensor::zeros(b.dims(), dtype, Device::Meta)?;
        if !is_grad_enabled() || !(a_req || b_req) {
            return Ok(raw);
        }
        let nnz = a.nnz();
        let b_dims = b.dims().to_vec();
        return apply_custom_function_multi(
            &[a.values().clone(), b.clone()],
            raw,
            &[],
            Arc::new(move |_saved, _grad_out| {
                let ga = a_req
                    .then(|| Tensor::zeros(&[nnz], dtype, Device::Meta))
                    .transpose()?;
                let gb = b_req
                    .then(|| Tensor::zeros(&b_dims, dtype, Device::Meta))
                    .transpose()?;
                Ok(vec![ga, gb])
            }),
        );
    }

    if n == 0 || k == 0 {
        let raw = Tensor::zeros(b.dims(), dtype, device)?;
        if !is_grad_enabled() || !(a_req || b_req) {
            return Ok(raw);
        }
        let nnz = a.nnz();
        let b_dims = b.dims().to_vec();
        return apply_custom_function_multi(
            &[a.values().clone(), b.clone()],
            raw,
            &[],
            Arc::new(move |_saved, _grad_out| {
                let ga = a_req
                    .then(|| Tensor::zeros(&[nnz], dtype, device))
                    .transpose()?;
                let gb = b_req
                    .then(|| Tensor::zeros(&b_dims, dtype, device))
                    .transpose()?;
                Ok(vec![ga, gb])
            }),
        );
    }

    if a.nnz() == 0 {
        return Err(FireError::InvalidArgument(
            "Singular matrix in spsolve".into(),
        ));
    }

    record_host_fallback(device);
    let (crow, col_vec) = a.extract_structure("spsolve")?;
    let a_vals = no_grad(|| a.values().to_f64_vec())?;
    let b_vals = no_grad(|| b.to_f64_vec())?;
    let sparse_rows = build_sorted_sparse_rows(n, &crow, &col_vec, &a_vals);
    let x_vals = sparse_lu_solve_f64(n, k, sparse_rows, b_vals)?;
    let x_raw = f64_vec_to_float_tensor(&x_vals, b.dims(), dtype, device)?;

    if !is_grad_enabled() || !(a_req || b_req) {
        return Ok(x_raw);
    }

    // Save CSR structure, values, and forward solution x for implicit differentiation.
    let saved = vec![
        a.crow_indices().clone(),
        a.col_indices().clone(),
        a.values().clone(),
        x_raw.clone(),
    ];

    apply_custom_function_multi(
        &[a.values().clone(), b.clone()],
        x_raw,
        &saved,
        Arc::new(move |saved_t, grad_x| {
            let crow_t = &saved_t[0];
            let col_t = &saved_t[1];
            let vals_t = &saved_t[2];
            let x_t = &saved_t[3];

            let a_saved = SparseCsrTensor::from_validated_parts(
                crow_t.clone(),
                col_t.clone(),
                vals_t.clone(),
                Shape::new(&[n, n]),
            );
            let a_t = a_saved.transpose_2d()?;
            // Adjoint solve: A^T z = grad_x (also differentiable for create_graph=true!).
            let z = spsolve(&a_t, grad_x)?;

            let grad_vals = if a_req {
                let nnz = col_t.dims()[0];
                let dev = grad_x.device();
                let crow_host = read_indices_le(crow_t, nnz, "spsolve backward")?;
                let mut expanded_rows = Vec::with_capacity(nnz);
                for (r, w) in crow_host.windows(2).enumerate() {
                    expanded_rows.resize(expanded_rows.len() + (w[1] - w[0]), r);
                }
                let r_dtype = preferred_index_dtype(n);
                let row_idx =
                    indices_from_usize(&expanded_rows, &[nnz], r_dtype, dev, "spsolve backward")?;
                let z_r = z.index_select(0, &row_idx)?;
                let x_c = x_t.index_select(0, col_t)?;
                let prod = z_r.mul(&x_c)?;
                let gv = if is_1d {
                    prod.neg()?
                } else {
                    prod.sum_dim(1, false)?.neg()?
                };
                Some(gv)
            } else {
                None
            };

            let grad_b = if b_req { Some(z) } else { None };
            Ok(vec![grad_vals, grad_b])
        }),
    )
}

/// Solves the sparse linear system `A x = b` for a square `[N, N]` [`SparseCscTensor`] `A`
/// and dense 1-D `[N]` or 2-D `[N, K]` tensor `b`, preserving full implicit-differentiation
/// autograd gradients wrt both `a.values()` and `b`.
pub fn spsolve_csc(a: &SparseCscTensor, b: &Tensor) -> FireResult<Tensor> {
    let csr = a.to_csr()?;
    spsolve(&csr, b)
}

// ---------------------------------------------------------------------------
// 4. Sparse Reductions & Sparse Softmax / Log-Softmax
// ---------------------------------------------------------------------------

/// Differentiable sum reduction over all or specified dimensions of a 2D [`SparseCooTensor`].
///
/// - `dim = None` or `Some(&[])` or `Some(&[0, 1])`: sums all elements into a 0-D scalar tensor.
/// - `dim = Some(&[0])` (or `&[-2]`): sums over rows, returning a 1-D `[N]` dense tensor.
/// - `dim = Some(&[1])` (or `&[-1]`): sums over columns, returning a 1-D `[M]` dense tensor.
pub fn sparse_sum(a: &SparseCooTensor, dim: Option<&[isize]>) -> FireResult<Tensor> {
    let dims = match dim {
        None | Some(&[]) => return a.sparse_sum(),
        Some(ds) => ds,
    };

    let mut reduce_row = false;
    let mut reduce_col = false;
    for &d in dims {
        let resolved = a.shape().resolve_dim(d)?;
        match resolved {
            0 => {
                if reduce_row {
                    return Err(FireError::InvalidArgument(
                        "sparse_sum: duplicate dimension 0".into(),
                    ));
                }
                reduce_row = true;
            }
            1 => {
                if reduce_col {
                    return Err(FireError::InvalidArgument(
                        "sparse_sum: duplicate dimension 1".into(),
                    ));
                }
                reduce_col = true;
            }
            other => {
                return Err(FireError::OutOfBounds(format!(
                    "sparse_sum: resolved dim {other} out of range for 2D SparseCooTensor"
                )));
            }
        }
    }

    if reduce_row && reduce_col {
        return a.sparse_sum();
    }

    let m = a.shape().dims()[0];
    let n = a.shape().dims()[1];
    let dtype = a.dtype();
    let device = a.device();
    let (out_len, keep_axis) = if reduce_row { (n, 1isize) } else { (m, 0isize) };

    if a.nnz() == 0 || out_len == 0 {
        let zeros = Tensor::zeros(&[out_len], dtype, device)?;
        return attach_zero_grad_like(a.values(), zeros);
    }

    let idx = no_grad(|| a.indices().select(0, keep_axis))?;
    let zeros = Tensor::zeros(&[out_len], dtype, device)?;
    zeros.scatter_add(0, &idx, a.values())
}

/// Shared implementation for `sparse_softmax` (`log = false`) and `sparse_log_softmax` (`log = true`).
fn sparse_softmax_impl(a: &SparseCooTensor, dim: isize, log: bool) -> FireResult<SparseCooTensor> {
    let op = if log {
        "sparse_log_softmax"
    } else {
        "sparse_softmax"
    };
    let d = a.shape().resolve_dim(dim)?;
    let coal = a.coalesce()?;
    let nnz = coal.nnz();
    let dtype = coal.dtype();
    let device = coal.device();

    if nnz == 0 {
        return Ok(coal);
    }

    let m = coal.shape().dims()[0];
    let n = coal.shape().dims()[1];
    // Reducing along dim 1 (columns) groups entries by row; reducing along dim 0 groups by col.
    let (group_axis, num_groups) = if d == 1 { (0isize, m) } else { (1isize, n) };

    if device == Device::Meta {
        let raw = Tensor::zeros(&[nnz], dtype, Device::Meta)?;
        let out_vals = attach_zero_grad_like(coal.values(), raw)?;
        return Ok(SparseCooTensor::from_validated_parts(
            coal.indices().clone(),
            out_vals,
            coal.shape().clone(),
            true,
        ));
    }

    record_host_fallback(device);
    let (rows, cols) = coal.extract_coords(op)?;
    let group_ids: &[usize] = if d == 1 { &rows } else { &cols };
    let vals_f64 = no_grad(|| coal.values().to_f64_vec())?;

    let mut group_max = vec![f64::NEG_INFINITY; num_groups];
    let mut group_has_entry = vec![false; num_groups];
    for (&g, &v) in group_ids.iter().zip(&vals_f64) {
        group_has_entry[g] = true;
        if v.is_nan() || v > group_max[g] {
            group_max[g] = v;
        }
    }

    let mut group_sum_exp = vec![0.0f64; num_groups];
    for (&g, &v) in group_ids.iter().zip(&vals_f64) {
        let gm = group_max[g];
        group_sum_exp[g] += (v - gm).exp();
    }

    let mut group_lse = vec![0.0f64; num_groups];
    for g in 0..num_groups {
        if group_has_entry[g] {
            group_lse[g] = group_max[g] + group_sum_exp[g].ln();
        }
    }

    let mut out_f64 = Vec::with_capacity(nnz);
    for (&g, &v) in group_ids.iter().zip(&vals_f64) {
        let shifted = v - group_lse[g];
        out_f64.push(if log { shifted } else { shifted.exp() });
    }

    let out_raw = f64_vec_to_float_tensor(&out_f64, &[nnz], dtype, device)?;
    let out_vals = if is_grad_enabled() && coal.values().requires_grad() {
        let group_idx_t = no_grad(|| coal.indices().select(0, group_axis))?;
        let saved_out = out_raw.clone();
        apply_custom_function_multi(
            std::slice::from_ref(coal.values()),
            out_raw,
            &[saved_out, group_idx_t],
            Arc::new(move |saved, grad_out| {
                let y = &saved[0];
                let g_idx = &saved[1];
                let dev = grad_out.device();
                let dt = grad_out.dtype();
                let zeros = Tensor::zeros(&[num_groups], dt, dev)?;
                if log {
                    let sum_g = zeros.scatter_add(0, g_idx, grad_out)?;
                    let sum_exp = sum_g.index_select(0, g_idx)?;
                    let grad_in = grad_out.sub(&y.exp()?.mul(&sum_exp)?)?;
                    Ok(vec![Some(grad_in)])
                } else {
                    let gp = grad_out.mul(y)?;
                    let dot_g = zeros.scatter_add(0, g_idx, &gp)?;
                    let dot_exp = dot_g.index_select(0, g_idx)?;
                    let grad_in = y.mul(&grad_out.sub(&dot_exp)?)?;
                    Ok(vec![Some(grad_in)])
                }
            }),
        )?
    } else {
        out_raw
    };

    Ok(SparseCooTensor::from_validated_parts(
        coal.indices().clone(),
        out_vals,
        coal.shape().clone(),
        true,
    ))
}

/// Differentiable sparse softmax along `dim`, matching PyTorch `torch.sparse.softmax`:
/// normalizes ONLY over stored non-zero entries sharing coordinates outside `dim`, leaving
/// unstored entries structurally zero.
pub fn sparse_softmax(a: &SparseCooTensor, dim: isize) -> FireResult<SparseCooTensor> {
    sparse_softmax_impl(a, dim, false)
}

/// Differentiable sparse log-softmax along `dim`, matching PyTorch `torch.sparse.log_softmax`:
/// normalizes ONLY over stored non-zero entries sharing coordinates outside `dim`, leaving
/// unstored entries structurally zero.
pub fn sparse_log_softmax(a: &SparseCooTensor, dim: isize) -> FireResult<SparseCooTensor> {
    sparse_softmax_impl(a, dim, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fire_tensor::{gradcheck, GradcheckConfig};

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&g, &e)) in got.iter().zip(expected).enumerate() {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g:.15}, expected {e:.15}, diff={} (tol={tol})",
                (g - e).abs()
            );
        }
    }

    #[test]
    fn csc_validation_conversions_and_gradcheck() -> FireResult<()> {
        let dense = Tensor::from_f64(
            &[
                0.0, 1.5, 0.0, //
                -2.0, 0.0, 3.0, //
                0.0, 4.0, -0.5,
            ],
            &[3, 3],
            Device::Cpu,
        )?;
        let csc = SparseCscTensor::from_dense(&dense)?;
        assert_eq!(csc.nnz(), 5);
        assert_eq!(csc.ccol_indices().to_i32_vec()?, vec![0, 1, 3, 5]);
        assert_eq!(csc.row_indices().to_i32_vec()?, vec![1, 0, 2, 1, 2]);
        assert_close(
            "csc_dense",
            &csc.to_dense()?.to_f64_vec()?,
            &dense.to_f64_vec()?,
            1e-14,
        );

        // CSC -> CSR -> CSC and CSC -> COO -> CSC round-trips
        let csr = csc.to_csr()?;
        assert_close(
            "csc_to_csr",
            &csr.to_dense()?.to_f64_vec()?,
            &dense.to_f64_vec()?,
            1e-14,
        );
        let csc2 = SparseCscTensor::from_csr(&csr)?;
        assert_close(
            "csr_to_csc",
            &csc2.to_dense()?.to_f64_vec()?,
            &dense.to_f64_vec()?,
            1e-14,
        );
        let coo = csc.to_coo()?;
        let csc3 = SparseCscTensor::from_coo(&coo)?;
        assert_close(
            "coo_to_csc",
            &csc3.to_dense()?.to_f64_vec()?,
            &dense.to_f64_vec()?,
            1e-14,
        );

        // Gradcheck to_dense wrt CSC values
        let ccol = csc.ccol_indices().clone();
        let row = csc.row_indices().clone();
        let vals = csc.values().detach().with_requires_grad(true);
        gradcheck(
            |ins| {
                SparseCscTensor::new(
                    ccol.clone(),
                    row.clone(),
                    ins[0].clone(),
                    Shape::new(&[3, 3]),
                )?
                .to_dense()
            },
            &[&vals],
            GradcheckConfig::default(),
        )?;

        // Validation rejects non-monotonic ccol and OOB row
        assert!(matches!(
            SparseCscTensor::new(
                Tensor::from_i32(&[0, 3, 2, 5], &[4], Device::Cpu)?,
                row.clone(),
                vals.detach(),
                Shape::new(&[3, 3]),
            ),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            SparseCscTensor::new(
                ccol,
                Tensor::from_i32(&[1, 0, 3, 1, 2], &[5], Device::Cpu)?,
                vals.detach(),
                Shape::new(&[3, 3]),
            ),
            Err(FireError::OutOfBounds(_))
        ));
        Ok(())
    }

    #[test]
    fn spdiags_pytorch_parity_and_gradcheck() -> FireResult<()> {
        // Exact PyTorch torch.sparse.spdiags documentation example!
        let diags = Tensor::from_f64(
            &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            &[3, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let offsets = Tensor::from_i32(&[0, -1, 2], &[3], Device::Cpu)?;
        let sp = spdiags(&diags, &offsets, &[3, 3])?;
        assert!(sp.is_coalesced());
        assert_close(
            "spdiags_doc",
            &sp.to_dense()?.to_f64_vec()?,
            &[0.0, 0.0, 8.0, 3.0, 1.0, 0.0, 0.0, 4.0, 2.0],
            1e-14,
        );

        gradcheck(
            |ins| spdiags(&ins[0], &offsets, &[3, 3])?.to_dense(),
            &[&diags],
            GradcheckConfig::default(),
        )?;
        Ok(())
    }

    #[test]
    fn spsolve_forward_pivoting_singular_and_gradcheck() -> FireResult<()> {
        // Matrix requiring row pivoting (A[0,0] == 0)
        // [[0, 2, 1], [1, 1, 0], [2, 0, 3]] @ [1, 2, 3]^T = [7, 3, 11]^T
        let crow = Tensor::from_i32(&[0, 2, 4, 6], &[4], Device::Cpu)?;
        let col = Tensor::from_i32(&[1, 2, 0, 1, 0, 2], &[6], Device::Cpu)?;
        let vals = Tensor::from_f64(&[2.0, 1.0, 1.0, 1.0, 2.0, 3.0], &[6], Device::Cpu)?
            .with_requires_grad(true);
        let b1 = Tensor::from_f64(&[7.0, 3.0, 11.0], &[3], Device::Cpu)?.with_requires_grad(true);

        let a = SparseCsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[3, 3]))?;
        let x1 = spsolve(&a, &b1)?;
        assert_close("spsolve_1d", &x1.to_f64_vec()?, &[1.0, 2.0, 3.0], 1e-12);

        // 2D multi-RHS solve + CSC solve parity
        let b2 = Tensor::from_f64(&[7.0, 1.0, 3.0, 2.0, 11.0, 5.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let x2 = spsolve(&a, &b2)?;
        let x2_csc = spsolve_csc(&SparseCscTensor::from_csr(&a)?, &b2)?;
        assert_close(
            "spsolve_2d_csc",
            &x2.to_f64_vec()?,
            &x2_csc.to_f64_vec()?,
            1e-12,
        );

        // Full F64 finite-difference gradcheck wrt BOTH sparse values and RHS (1D & 2D)!
        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| {
                let sp = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[0].clone(),
                    Shape::new(&[3, 3]),
                )?;
                spsolve(&sp, &ins[1])
            },
            &[&vals, &b1],
            cfg,
        )?;
        gradcheck(
            |ins| {
                let sp = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    ins[0].clone(),
                    Shape::new(&[3, 3]),
                )?;
                spsolve(&sp, &ins[1])
            },
            &[&vals, &b2],
            cfg,
        )?;

        // Singular matrix rejection
        let s_crow = Tensor::from_i32(&[0, 2, 4], &[3], Device::Cpu)?;
        let s_col = Tensor::from_i32(&[0, 1, 0, 1], &[4], Device::Cpu)?;
        let s_vals = Tensor::from_f64(&[1.0, 2.0, 2.0, 4.0], &[4], Device::Cpu)?;
        let s_a = SparseCsrTensor::new(s_crow, s_col, s_vals, Shape::new(&[2, 2]))?;
        let s_b = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        assert!(matches!(
            spsolve(&s_a, &s_b),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn sparse_sum_softmax_and_log_softmax_gradcheck() -> FireResult<()> {
        // Row 0: cols 0, 2 -> [1.0, 2.0] (col 1 unstored!)
        // Row 1: col 1     -> [5.0] (single stored entry -> softmax=1.0, log_softmax=0.0!)
        let idx = Tensor::from_i32(&[0, 0, 1, 0, 2, 1], &[2, 3], Device::Cpu)?;
        let vals = Tensor::from_f64(&[1.0, 2.0, 5.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let coo = SparseCooTensor::new(idx.clone(), vals.clone(), Shape::new(&[2, 3]))?;

        assert_close(
            "sum_all",
            &sparse_sum(&coo, None)?.to_f64_vec()?,
            &[8.0],
            1e-14,
        );
        assert_close(
            "sum_dim0",
            &sparse_sum(&coo, Some(&[0]))?.to_f64_vec()?,
            &[1.0, 5.0, 2.0],
            1e-14,
        );
        assert_close(
            "sum_dim1",
            &sparse_sum(&coo, Some(&[1]))?.to_f64_vec()?,
            &[3.0, 5.0],
            1e-14,
        );

        let sm = sparse_softmax(&coo, 1)?;
        let lsm = sparse_log_softmax(&coo, 1)?;
        let e1 = 1.0_f64.exp();
        let e2 = 2.0_f64.exp();
        let s01 = e1 + e2;
        assert_close(
            "sm_row",
            &sm.values().to_f64_vec()?,
            &[e1 / s01, e2 / s01, 1.0],
            1e-14,
        );
        assert_close(
            "lsm_row",
            &lsm.values().to_f64_vec()?,
            &[(e1 / s01).ln(), (e2 / s01).ln(), 0.0],
            1e-14,
        );
        // Unstored entry (0, 1) remains structurally 0 in dense output!
        assert_eq!(sm.to_dense()?.to_f64_vec()?[1], 0.0);

        let cfg = GradcheckConfig::default();
        gradcheck(
            |ins| {
                let c = SparseCooTensor::new(idx.clone(), ins[0].clone(), Shape::new(&[2, 3]))?;
                sparse_softmax(&c, 1)?.values().clone_tensor()
            },
            &[&vals],
            cfg,
        )?;
        gradcheck(
            |ins| {
                let c = SparseCooTensor::new(idx.clone(), ins[0].clone(), Shape::new(&[2, 3]))?;
                sparse_log_softmax(&c, 1)?.values().clone_tensor()
            },
            &[&vals],
            cfg,
        )?;
        gradcheck(
            |ins| {
                let c = SparseCooTensor::new(idx.clone(), ins[0].clone(), Shape::new(&[2, 3]))?;
                sparse_sum(&c, Some(&[1]))
            },
            &[&vals],
            cfg,
        )?;
        Ok(())
    }
}
