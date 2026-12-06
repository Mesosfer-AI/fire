//! Compressed Sparse Row (`CSR`) layout and conversions.

use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::coo::{build_coo_indices, SparseCooTensor};
use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, f32_vec_to_float_tensor,
    indices_from_usize, preferred_index_dtype, read_indices_le, validate_float_dtype,
    validate_index_dtype, validate_same_device,
};

/// Two-dimensional sparse matrix stored in Compressed Sparse Row (`CSR`) format.
///
/// Stores `crow_indices` (`[M + 1]`), `col_indices` (`[nnz]`), floating-point `values` (`[nnz]`),
/// and logical 2D `shape = [M, K]`, matching PyTorch `torch.sparse_csr_tensor` invariants.
#[derive(Debug, Clone)]
pub struct SparseCsrTensor {
    crow_indices: Tensor,
    col_indices: Tensor,
    values: Tensor,
    shape: Shape,
}

impl SparseCsrTensor {
    /// Constructs a 2D CSR sparse tensor after validating shapes, dtypes, device consistency,
    /// `crow_indices` length `M + 1`, `crow[0] == 0`, monotonicity `crow[i] <= crow[i + 1]`,
    /// `crow[M] == nnz`, `col_indices.len() == nnz`, and column bounds `0 <= col < K`.
    pub fn new(
        crow_indices: Tensor,
        col_indices: Tensor,
        values: Tensor,
        shape: Shape,
    ) -> FireResult<Self> {
        if shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCsrTensor::new() requires a 2D shape [M, K], got {shape}"
            )));
        }
        let _ = shape.checked_numel()?;
        let m = shape.dims()[0];
        let k = shape.dims()[1];
        let expected_crow_len = checked_add_usize(m, 1, "SparseCsrTensor::new")?;

        if crow_indices.rank() != 1 || crow_indices.dims()[0] != expected_crow_len {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCsrTensor::new() expects crow_indices of shape [{expected_crow_len}], got {}",
                crow_indices.shape()
            )));
        }
        if col_indices.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCsrTensor::new() expects 1D col_indices of shape [nnz], got {}",
                col_indices.shape()
            )));
        }
        if values.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCsrTensor::new() expects 1D values of shape [nnz], got {}",
                values.shape()
            )));
        }
        let nnz = col_indices.dims()[0];
        if values.dims()[0] != nnz {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCsrTensor::new() nnz mismatch: col_indices has {nnz} entries, values has {}",
                values.dims()[0]
            )));
        }

        validate_index_dtype(crow_indices.dtype(), "SparseCsrTensor::new")?;
        validate_index_dtype(col_indices.dtype(), "SparseCsrTensor::new")?;
        if crow_indices.dtype() != col_indices.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "SparseCsrTensor::new() expects crow_indices ({}) and col_indices ({}) to have the same dtype",
                crow_indices.dtype(),
                col_indices.dtype()
            )));
        }
        validate_float_dtype(values.dtype(), "SparseCsrTensor::new")?;
        validate_same_device(
            crow_indices.device(),
            col_indices.device(),
            "SparseCsrTensor::new",
        )?;
        validate_same_device(
            crow_indices.device(),
            values.device(),
            "SparseCsrTensor::new",
        )?;

        let device = values.device();
        if device != Device::Meta {
            record_host_fallback(device);
            let crow = read_crow_nonneg(&crow_indices, "SparseCsrTensor::new")?;
            if crow[0] != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "SparseCsrTensor::new(): crow_indices[0] must be 0, got {}",
                    crow[0]
                )));
            }
            for (i, w) in crow.windows(2).enumerate() {
                if w[0] > w[1] {
                    return Err(FireError::InvalidArgument(format!(
                        "SparseCsrTensor::new(): crow_indices must be non-decreasing, got crow[{i}]={} > crow[{}]={}",
                        w[0],
                        i + 1,
                        w[1]
                    )));
                }
            }
            if crow[m] != nnz {
                return Err(FireError::InvalidArgument(format!(
                    "SparseCsrTensor::new(): crow_indices[{m}] ({}) must equal nnz ({nnz})",
                    crow[m]
                )));
            }
            if nnz > 0 {
                let _ = col_indices.to_index_usize_vec(k, "SparseCsrTensor::new")?;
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

    pub(crate) fn extract_structure(&self, op: &str) -> FireResult<(Vec<usize>, Vec<usize>)> {
        let m = self.shape.dims()[0];
        let nnz = self.nnz();
        let k = self.shape.dims()[1];
        let crow = read_indices_le(&self.crow_indices, nnz, op)?;
        if crow.len() != m + 1 || crow[0] != 0 || crow[m] != nnz {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid CSR crow_indices bounds (len={}, crow[0]={}, crow[M]={}, nnz={nnz})",
                crow.len(),
                crow.first().copied().unwrap_or(0),
                crow.last().copied().unwrap_or(0),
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
        let cols = if nnz == 0 {
            Vec::new()
        } else {
            self.col_indices.to_index_usize_vec(k, op)?
        };
        Ok((crow, cols))
    }

    /// Returns the `[M + 1]` compressed row-pointer tensor.
    #[inline]
    pub fn crow_indices(&self) -> &Tensor {
        &self.crow_indices
    }

    /// Returns the `[nnz]` column index tensor.
    #[inline]
    pub fn col_indices(&self) -> &Tensor {
        &self.col_indices
    }

    /// Returns the `[nnz]` floating-point values tensor.
    #[inline]
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    /// Returns the logical 2D matrix shape `[M, K]`.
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

    /// Materializes this CSR tensor into a dense `[M, K]` tensor, preserving autograd gradients
    /// wrt `self.values()`.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let total = self.shape.checked_numel()?;
        let dtype = self.dtype();
        let device = self.device();
        let nnz = self.nnz();

        if device == Device::Meta {
            return Tensor::zeros(&[m, k], dtype, Device::Meta);
        }
        if nnz == 0 || total == 0 {
            let zeros = Tensor::zeros(&[m, k], dtype, device)?;
            return attach_zero_grad_like(&self.values, zeros);
        }

        record_host_fallback(device);
        let (crow, cols) = self.extract_structure("SparseCsrTensor::to_dense")?;

        let mut flat_indices = Vec::with_capacity(nnz);
        for r in 0..m {
            let row_off = checked_mul_usize(r, k, "SparseCsrTensor::to_dense")?;
            for &c in &cols[crow[r]..crow[r + 1]] {
                let flat = checked_add_usize(row_off, c, "SparseCsrTensor::to_dense")?;
                flat_indices.push(flat);
            }
        }

        let dense_raw = if dtype == DType::F64 {
            let vals = self.values.to_f64_vec()?;
            let mut dense = vec![0.0f64; total];
            for (&flat, &v) in flat_indices.iter().zip(&vals) {
                dense[flat] += v;
            }
            Tensor::from_f64(&dense, &[m, k], device)?
        } else {
            let vals = self.values.to_f32_vec()?;
            let mut dense = vec![0.0f32; total];
            for (&flat, &v) in flat_indices.iter().zip(&vals) {
                dense[flat] += v;
            }
            f32_vec_to_float_tensor(&dense, &[m, k], dtype, device)?
        };

        if is_grad_enabled() && self.values.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor = indices_from_usize(
                &flat_indices,
                &[nnz],
                f_dtype,
                device,
                "SparseCsrTensor::to_dense",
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

    /// Extracts all strictly non-zero entries (`val != 0.0`) from a 2D dense tensor into a
    /// `SparseCsrTensor`, preserving autograd gradients wrt `dense`.
    pub fn from_dense(dense: &Tensor) -> FireResult<Self> {
        if dense.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCsrTensor::from_dense() requires a 2D tensor, got {}",
                dense.shape()
            )));
        }
        let dtype = dense.dtype();
        let device = dense.device();
        validate_float_dtype(dtype, "SparseCsrTensor::from_dense")?;
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCsrTensor::from_dense() cannot materialize non-zero entries from a Meta tensor"
                    .into(),
            ));
        }

        let m = dense.dims()[0];
        let k = dense.dims()[1];
        let total = dense.shape().checked_numel()?;
        let crow_len = checked_add_usize(m, 1, "SparseCsrTensor::from_dense")?;
        let shape = Shape::new(&[m, k]);

        if total == 0 {
            let idx_dtype = preferred_index_dtype(m.max(k));
            let crow_indices = Tensor::zeros(&[crow_len], idx_dtype, device)?;
            let col_indices = Tensor::zeros(&[0], idx_dtype, device)?;
            let empty_vals = Tensor::zeros(&[0], dtype, device)?;
            let values = attach_zero_grad_like(dense, empty_vals)?;
            return Ok(Self {
                crow_indices,
                col_indices,
                values,
                shape,
            });
        }

        record_host_fallback(device);
        let mut crow = vec![0usize; crow_len];
        let mut cols = Vec::new();
        let mut flat_indices = Vec::new();
        let mut vals_f64: Vec<f64> = Vec::new();
        let mut vals_f32: Vec<f32> = Vec::new();

        if dtype == DType::F64 {
            let data = dense.to_f64_vec()?;
            for r in 0..m {
                let base = r * k;
                for c in 0..k {
                    let v = data[base + c];
                    if v != 0.0 {
                        cols.push(c);
                        flat_indices.push(base + c);
                        vals_f64.push(v);
                    }
                }
                crow[r + 1] = cols.len();
            }
        } else {
            let data = dense.to_f32_vec()?;
            for r in 0..m {
                let base = r * k;
                for c in 0..k {
                    let v = data[base + c];
                    if v != 0.0 {
                        cols.push(c);
                        flat_indices.push(base + c);
                        vals_f32.push(v);
                    }
                }
                crow[r + 1] = cols.len();
            }
        }

        let nnz = cols.len();
        let idx_dtype = preferred_index_dtype(m.max(k).max(nnz));
        let crow_indices = indices_from_usize(
            &crow,
            &[crow_len],
            idx_dtype,
            device,
            "SparseCsrTensor::from_dense",
        )?;
        let col_indices = indices_from_usize(
            &cols,
            &[nnz],
            idx_dtype,
            device,
            "SparseCsrTensor::from_dense",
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
                "SparseCsrTensor::from_dense",
            )?;
            dense.reshape(&[total])?.index_select(0, &flat_tensor)?
        } else if dtype == DType::F64 {
            Tensor::from_f64(&vals_f64, &[nnz], device)?
        } else {
            f32_vec_to_float_tensor(&vals_f32, &[nnz], dtype, device)?
        };

        Ok(Self {
            crow_indices,
            col_indices,
            values,
            shape,
        })
    }

    /// Converts a COO sparse tensor into CSR format (coalescing first to sort by `(row, col)` and
    /// sum duplicates), preserving autograd gradients wrt `coo.values()`.
    pub fn from_coo(coo: &SparseCooTensor) -> FireResult<Self> {
        let coalesced = coo.coalesce()?;
        let m = coalesced.shape().dims()[0];
        let crow_len = checked_add_usize(m, 1, "SparseCsrTensor::from_coo")?;
        let nnz = coalesced.nnz();
        let device = coalesced.device();
        let idx_dtype = if coalesced.indices().dtype() == DType::I64 || nnz > i32::MAX as usize {
            DType::I64
        } else {
            DType::I32
        };

        if nnz == 0 {
            let crow_indices = Tensor::zeros(&[crow_len], idx_dtype, device)?;
            let col_indices = Tensor::zeros(&[0], idx_dtype, device)?;
            return Ok(Self {
                crow_indices,
                col_indices,
                values: coalesced.values().clone(),
                shape: coalesced.shape().clone(),
            });
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCsrTensor::from_coo() requires materialized indices on a non-Meta device when nnz > 0"
                    .into(),
            ));
        }

        record_host_fallback(device);
        let (rows, cols) = coalesced.extract_coords("SparseCsrTensor::from_coo")?;
        let mut crow = vec![0usize; crow_len];
        for &r in &rows {
            crow[r + 1] = checked_add_usize(crow[r + 1], 1, "SparseCsrTensor::from_coo")?;
        }
        for r in 0..m {
            crow[r + 1] = checked_add_usize(crow[r + 1], crow[r], "SparseCsrTensor::from_coo")?;
        }

        let crow_indices = indices_from_usize(
            &crow,
            &[crow_len],
            idx_dtype,
            device,
            "SparseCsrTensor::from_coo",
        )?;
        let col_indices = indices_from_usize(
            &cols,
            &[nnz],
            idx_dtype,
            device,
            "SparseCsrTensor::from_coo",
        )?;

        Ok(Self {
            crow_indices,
            col_indices,
            values: coalesced.values().clone(),
            shape: coalesced.shape().clone(),
        })
    }

    /// Converts this CSR sparse tensor into COO format without copying `values`, preserving
    /// autograd and setting `is_coalesced` to `true` when every row's columns are strictly sorted.
    pub fn to_coo(&self) -> FireResult<SparseCooTensor> {
        let m = self.shape.dims()[0];
        let nnz = self.nnz();
        let device = self.device();
        let idx_dtype = self.crow_indices.dtype();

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
                "SparseCsrTensor::to_coo() requires materialized crow_indices on a non-Meta device when nnz > 0"
                    .into(),
            ));
        }

        record_host_fallback(device);
        let (crow, cols) = self.extract_structure("SparseCsrTensor::to_coo")?;
        let mut rows = Vec::with_capacity(nnz);
        let mut strictly_sorted = true;
        for r in 0..m {
            let start = crow[r];
            let end = crow[r + 1];
            let row_cols = &cols[start..end];
            if strictly_sorted && !row_cols.windows(2).all(|w| w[0] < w[1]) {
                strictly_sorted = false;
            }
            rows.resize(rows.len() + (end - start), r);
        }

        let indices =
            build_coo_indices(&rows, &cols, idx_dtype, device, "SparseCsrTensor::to_coo")?;
        Ok(SparseCooTensor::from_validated_parts(
            indices,
            self.values.clone(),
            self.shape.clone(),
            strictly_sorted,
        ))
    }

    /// Exact `O(M + K + nnz)` 2D transpose (`[M, K] -> [K, M]`) via CSR-to-CSC counting sort
    /// reinterpreted as CSR, preserving autograd gradients wrt `self.values()`.
    pub fn transpose_2d(&self) -> FireResult<Self> {
        let m = self.shape.dims()[0];
        let k = self.shape.dims()[1];
        let crow_t_len = checked_add_usize(k, 1, "SparseCsrTensor::transpose_2d")?;
        let nnz = self.nnz();
        let device = self.device();
        let idx_dtype = self.crow_indices.dtype();
        let out_shape = Shape::new(&[k, m]);

        if nnz == 0 {
            let crow_indices = Tensor::zeros(&[crow_t_len], idx_dtype, device)?;
            let col_indices = Tensor::zeros(&[0], idx_dtype, device)?;
            return Ok(Self {
                crow_indices,
                col_indices,
                values: self.values.clone(),
                shape: out_shape,
            });
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCsrTensor::transpose_2d() requires materialized indices on a non-Meta device when nnz > 0"
                    .into(),
            ));
        }

        record_host_fallback(device);
        let (crow, cols) = self.extract_structure("SparseCsrTensor::transpose_2d")?;

        let mut counts = vec![0usize; k];
        for &c in &cols {
            counts[c] = checked_add_usize(counts[c], 1, "SparseCsrTensor::transpose_2d")?;
        }
        let mut crow_t = vec![0usize; crow_t_len];
        for (c, &cnt) in counts.iter().enumerate() {
            crow_t[c + 1] = checked_add_usize(crow_t[c], cnt, "SparseCsrTensor::transpose_2d")?;
        }

        let mut next = crow_t[..k].to_vec();
        let mut col_t = vec![0usize; nnz];
        let mut perm = vec![0usize; nnz];
        for (r, w) in crow.windows(2).enumerate() {
            let row_start = w[0];
            for (offset, &c) in cols[row_start..w[1]].iter().enumerate() {
                let dst = next[c];
                col_t[dst] = r;
                perm[dst] = row_start + offset;
                next[c] += 1;
            }
        }

        let out_idx_dtype = if idx_dtype == DType::I64 || m > i32::MAX as usize {
            DType::I64
        } else {
            DType::I32
        };
        let crow_indices = indices_from_usize(
            &crow_t,
            &[crow_t_len],
            out_idx_dtype,
            device,
            "SparseCsrTensor::transpose_2d",
        )?;
        let col_indices = indices_from_usize(
            &col_t,
            &[nnz],
            out_idx_dtype,
            device,
            "SparseCsrTensor::transpose_2d",
        )?;

        let perm_dtype = preferred_index_dtype(nnz);
        let perm_tensor = indices_from_usize(
            &perm,
            &[nnz],
            perm_dtype,
            device,
            "SparseCsrTensor::transpose_2d",
        )?;
        let values_t = self.values.index_select(0, &perm_tensor)?;

        Ok(Self {
            crow_indices,
            col_indices,
            values: values_t,
            shape: out_shape,
        })
    }
}

fn read_crow_nonneg(tensor: &Tensor, op: &str) -> FireResult<Vec<usize>> {
    match tensor.dtype() {
        DType::I32 => {
            let raw = tensor.to_i32_vec()?;
            let mut out = Vec::with_capacity(raw.len());
            for v in raw {
                let u = usize::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!("{op}: negative crow index {v}"))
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
                    FireError::OutOfBounds(format!("{op}: negative crow index {v}"))
                })?;
                out.push(u);
            }
            Ok(out)
        }
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: crow_indices must have I32 or I64 dtype, got {other}"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
    use fire_types::{DType, Device, FireError, FireResult, Shape};

    use super::SparseCsrTensor;
    use crate::coo::SparseCooTensor;

    #[test]
    fn csr_validation_checks_all_invariants() -> FireResult<()> {
        let crow = Tensor::from_i32(&[0, 1, 3], &[3], Device::Cpu)?;
        let col = Tensor::from_i32(&[1, 0, 2], &[3], Device::Cpu)?;
        let vals = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu)?;

        // crow len != M + 1
        assert!(matches!(
            SparseCsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[3, 3])),
            Err(FireError::ShapeMismatch(_))
        ));

        // crow[0] != 0
        let bad_start = Tensor::from_i32(&[1, 2, 3], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseCsrTensor::new(bad_start, col.clone(), vals.clone(), Shape::new(&[2, 3])),
            Err(FireError::InvalidArgument(_))
        ));

        // Non-monotonic crow
        let non_mono = Tensor::from_i32(&[0, 3, 2, 3], &[4], Device::Cpu)?;
        assert!(matches!(
            SparseCsrTensor::new(non_mono, col.clone(), vals.clone(), Shape::new(&[3, 3])),
            Err(FireError::InvalidArgument(_))
        ));

        // crow[M] != nnz
        let bad_end = Tensor::from_i32(&[0, 1, 2], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseCsrTensor::new(bad_end, col.clone(), vals.clone(), Shape::new(&[2, 3])),
            Err(FireError::InvalidArgument(_))
        ));

        // col >= K
        assert!(matches!(
            SparseCsrTensor::new(crow.clone(), col.clone(), vals.clone(), Shape::new(&[2, 2])),
            Err(FireError::OutOfBounds(_))
        ));

        // Mismatched crow/col index dtypes
        let col_i64 = Tensor::from_i64(&[1, 0, 2], &[3], Device::Cpu)?;
        assert!(matches!(
            SparseCsrTensor::new(crow.clone(), col_i64, vals.clone(), Shape::new(&[2, 3])),
            Err(FireError::DTypeMismatch(_))
        ));

        // Valid CSR passes
        let csr = SparseCsrTensor::new(crow, col, vals, Shape::new(&[2, 3]))?;
        assert_eq!(csr.nnz(), 3);
        assert_eq!(csr.shape().dims(), &[2, 3]);
        assert_eq!(csr.dtype(), DType::F32);
        assert_eq!(csr.device(), Device::Cpu);
        Ok(())
    }

    #[test]
    fn csr_dense_coo_and_transpose_roundtrips_with_gradcheck() -> FireResult<()> {
        let dense = Tensor::from_f64(
            &[
                0.0, 1.5, 0.0, -2.0, //
                3.0, 0.0, 0.0, 0.0, //
                0.0, 0.0, 0.0, 0.0, //
                -0.5, 4.0, 0.0, 2.25,
            ],
            &[4, 4],
            Device::Cpu,
        )?;

        let csr = SparseCsrTensor::from_dense(&dense)?;
        assert_eq!(csr.nnz(), 6);
        assert_eq!(csr.crow_indices().to_i32_vec()?, vec![0, 2, 3, 3, 6]);
        assert_eq!(csr.col_indices().to_i32_vec()?, vec![1, 3, 0, 0, 1, 3]);
        assert_eq!(csr.to_dense()?.to_f64_vec()?, dense.to_f64_vec()?);

        // CSR -> COO -> CSR round-trip
        let coo = csr.to_coo()?;
        assert!(coo.is_coalesced());
        let csr2 = SparseCsrTensor::from_coo(&coo)?;
        assert_eq!(
            csr2.crow_indices().to_i32_vec()?,
            csr.crow_indices().to_i32_vec()?
        );
        assert_eq!(
            csr2.col_indices().to_i32_vec()?,
            csr.col_indices().to_i32_vec()?
        );
        assert_eq!(csr2.values().to_f64_vec()?, csr.values().to_f64_vec()?);

        // Exact CSC->CSR transpose parity with dense transpose
        let csr_t = csr.transpose_2d()?;
        assert_eq!(csr_t.shape().dims(), &[4, 4]);
        assert_eq!(csr_t.to_dense()?.to_f64_vec()?, dense.t()?.to_f64_vec()?);

        // Rectangular transpose [3, 2] -> [2, 3] + gradcheck wrt CSR values
        let crow = Tensor::from_i32(&[0, 1, 3, 4], &[4], Device::Cpu)?;
        let col = Tensor::from_i32(&[1, 0, 1, 0], &[4], Device::Cpu)?;
        let vals =
            Tensor::from_f64(&[1.2, -0.7, 2.5, 0.4], &[4], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |inputs| {
                let s = SparseCsrTensor::new(
                    crow.clone(),
                    col.clone(),
                    inputs[0].clone(),
                    Shape::new(&[3, 2]),
                )?;
                s.transpose_2d()?.to_dense()
            },
            &[&vals],
            GradcheckConfig::default(),
        )?;

        // Uncoalesced COO -> CSR -> dense parity
        let dup_idx = Tensor::from_i32(&[0, 1, 0, 1, 0, 1], &[2, 3], Device::Cpu)?;
        let dup_vals = Tensor::from_f32(&[2.0, 5.0, -0.5], &[3], Device::Cpu)?;
        let dup_coo = SparseCooTensor::new(dup_idx, dup_vals, Shape::new(&[2, 2]))?;
        let from_dup = SparseCsrTensor::from_coo(&dup_coo)?;
        assert_eq!(from_dup.nnz(), 2);
        assert_eq!(from_dup.to_dense()?.to_f32_vec()?, vec![0.0, 1.5, 5.0, 0.0]);
        Ok(())
    }
}
