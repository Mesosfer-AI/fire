//! Coordinate (`COO`) sparse tensor layout, coalescing, and dense conversion.

use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, f32_vec_to_float_tensor,
    indices_from_usize, preferred_index_dtype, scalar_tensor_like, validate_float_dtype,
    validate_index_dtype, validate_same_device, validate_same_dtype,
};

/// Two-dimensional sparse matrix stored in Coordinate (`COO`) format.
///
/// Stores `indices` of shape `[2, nnz]` (`I32` or `I64`), floating-point `values` of shape
/// `[nnz]`, logical 2D `shape = [M, N]`, and a coalesced flag matching PyTorch
/// `torch.sparse_coo_tensor` semantics.
#[derive(Debug, Clone)]
pub struct SparseCooTensor {
    indices: Tensor,
    values: Tensor,
    shape: Shape,
    is_coalesced: bool,
}

impl SparseCooTensor {
    /// Constructs a 2D COO sparse tensor after validating shapes, dtypes, device consistency, and
    /// coordinate bounds (`0 <= row < M`, `0 <= col < N`).
    ///
    /// Matches `torch.sparse_coo_tensor(indices, values, size)` by starting uncoalesced
    /// (`is_coalesced() == false`) until [`Self::coalesce`] is invoked.
    pub fn new(indices: Tensor, values: Tensor, shape: Shape) -> FireResult<Self> {
        if shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCooTensor::new() requires a 2D shape [M, N], got {shape}"
            )));
        }
        let _ = shape.checked_numel()?;
        if indices.rank() != 2 || indices.dims()[0] != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCooTensor::new() expects indices of shape [2, nnz], got {}",
                indices.shape()
            )));
        }
        if values.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCooTensor::new() expects 1D values of shape [nnz], got {}",
                values.shape()
            )));
        }
        let nnz = indices.dims()[1];
        if values.dims()[0] != nnz {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCooTensor::new() nnz mismatch: indices has {nnz} entries, values has {}",
                values.dims()[0]
            )));
        }
        validate_index_dtype(indices.dtype(), "SparseCooTensor::new")?;
        validate_float_dtype(values.dtype(), "SparseCooTensor::new")?;
        validate_same_device(indices.device(), values.device(), "SparseCooTensor::new")?;

        let m = shape.dims()[0];
        let n = shape.dims()[1];
        if indices.device() != Device::Meta && nnz > 0 {
            record_host_fallback(indices.device());
            let _ = extract_coo_coords(&indices, m, n, "SparseCooTensor::new")?;
        }

        Ok(Self {
            indices,
            values,
            shape,
            is_coalesced: false,
        })
    }

    pub(crate) fn from_validated_parts(
        indices: Tensor,
        values: Tensor,
        shape: Shape,
        is_coalesced: bool,
    ) -> Self {
        Self {
            indices,
            values,
            shape,
            is_coalesced,
        }
    }

    pub(crate) fn extract_coords(&self, op: &str) -> FireResult<(Vec<usize>, Vec<usize>)> {
        let m = self.shape.dims()[0];
        let n = self.shape.dims()[1];
        extract_coo_coords(&self.indices, m, n, op)
    }

    /// Returns `true` if coordinates are sorted lexicographically by `(row, col)` with unique keys.
    #[inline]
    pub fn is_coalesced(&self) -> bool {
        self.is_coalesced
    }

    /// Returns the number of stored entries (`values.dims()[0]`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.dims()[0]
    }

    /// Returns the logical 2D matrix shape `[M, N]`.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Returns the `[2, nnz]` coordinate index tensor.
    #[inline]
    pub fn indices(&self) -> &Tensor {
        &self.indices
    }

    /// Returns the `[nnz]` floating-point values tensor.
    #[inline]
    pub fn values(&self) -> &Tensor {
        &self.values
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

    /// Sorts entries lexicographically by `(row, col)` and sums duplicate coordinates, setting
    /// `is_coalesced = true` (matching `torch.sparse_coo_tensor(...).coalesce()`).
    ///
    /// Preserves explicit zero entries produced by cancelling duplicates (matching PyTorch) and
    /// propagates autograd gradients back to all contributing uncoalesced `values`.
    pub fn coalesce(&self) -> FireResult<Self> {
        if self.is_coalesced {
            return Ok(self.clone());
        }

        let nnz = self.nnz();
        let device = self.device();
        if nnz <= 1 {
            return Ok(Self {
                indices: self.indices.clone(),
                values: self.values.clone(),
                shape: self.shape.clone(),
                is_coalesced: true,
            });
        }
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCooTensor::coalesce() requires materialized indices on a non-Meta device when nnz >= 2"
                    .into(),
            ));
        }

        record_host_fallback(device);
        let (rows, cols) = self.extract_coords("SparseCooTensor::coalesce")?;

        let mut order: Vec<usize> = (0..nnz).collect();
        order.sort_by_key(|&i| (rows[i], cols[i]));

        let mut out_rows = Vec::with_capacity(nnz);
        let mut out_cols = Vec::with_capacity(nnz);
        let mut group_of_orig = vec![0usize; nnz];

        let dtype = self.dtype();
        let out_values_raw = if dtype == DType::F64 {
            let src_vals = self.values.to_f64_vec()?;
            let mut out_vals: Vec<f64> = Vec::with_capacity(nnz);
            let mut prev: Option<(usize, usize)> = None;
            for &orig_idx in &order {
                let key = (rows[orig_idx], cols[orig_idx]);
                if prev == Some(key) {
                    if let Some(last) = out_vals.last_mut() {
                        *last += src_vals[orig_idx];
                    }
                    group_of_orig[orig_idx] = out_vals.len().saturating_sub(1);
                } else {
                    let gid = out_vals.len();
                    out_rows.push(key.0);
                    out_cols.push(key.1);
                    out_vals.push(src_vals[orig_idx]);
                    group_of_orig[orig_idx] = gid;
                    prev = Some(key);
                }
            }
            Tensor::from_f64(&out_vals, &[out_vals.len()], device)?
        } else {
            let src_vals = self.values.to_f32_vec()?;
            let mut out_vals: Vec<f32> = Vec::with_capacity(nnz);
            let mut prev: Option<(usize, usize)> = None;
            for &orig_idx in &order {
                let key = (rows[orig_idx], cols[orig_idx]);
                if prev == Some(key) {
                    if let Some(last) = out_vals.last_mut() {
                        *last += src_vals[orig_idx];
                    }
                    group_of_orig[orig_idx] = out_vals.len().saturating_sub(1);
                } else {
                    let gid = out_vals.len();
                    out_rows.push(key.0);
                    out_cols.push(key.1);
                    out_vals.push(src_vals[orig_idx]);
                    group_of_orig[orig_idx] = gid;
                    prev = Some(key);
                }
            }
            f32_vec_to_float_tensor(&out_vals, &[out_vals.len()], dtype, device)?
        };

        let out_nnz = out_rows.len();
        let out_indices = build_coo_indices(
            &out_rows,
            &out_cols,
            self.indices.dtype(),
            device,
            "SparseCooTensor::coalesce",
        )?;

        let out_values = if is_grad_enabled() && self.values.requires_grad() {
            let g_dtype = preferred_index_dtype(out_nnz);
            let group_tensor = indices_from_usize(
                &group_of_orig,
                &[nnz],
                g_dtype,
                device,
                "SparseCooTensor::coalesce",
            )?;
            apply_custom_function_multi(
                std::slice::from_ref(&self.values),
                out_values_raw,
                std::slice::from_ref(&group_tensor),
                Arc::new(|saved, grad_out| {
                    let g_in = grad_out.index_select(0, &saved[0])?;
                    Ok(vec![Some(g_in)])
                }),
            )?
        } else {
            out_values_raw
        };

        Ok(Self {
            indices: out_indices,
            values: out_values,
            shape: self.shape.clone(),
            is_coalesced: true,
        })
    }

    /// Materializes this COO tensor into a dense `[M, N]` tensor, accumulating any uncoalesced
    /// duplicate coordinates and preserving autograd gradients wrt `self.values()`.
    pub fn to_dense(&self) -> FireResult<Tensor> {
        let m = self.shape.dims()[0];
        let n = self.shape.dims()[1];
        let total = self.shape.checked_numel()?;
        let dtype = self.dtype();
        let device = self.device();
        let nnz = self.nnz();

        if device == Device::Meta {
            return Tensor::zeros(&[m, n], dtype, Device::Meta);
        }
        if nnz == 0 || total == 0 {
            let zeros = Tensor::zeros(&[m, n], dtype, device)?;
            return attach_zero_grad_like(&self.values, zeros);
        }

        record_host_fallback(device);
        let (rows, cols) = self.extract_coords("SparseCooTensor::to_dense")?;

        let mut flat_indices = Vec::with_capacity(nnz);
        for (&r, &c) in rows.iter().zip(&cols) {
            let row_off = checked_mul_usize(r, n, "SparseCooTensor::to_dense")?;
            let flat = checked_add_usize(row_off, c, "SparseCooTensor::to_dense")?;
            flat_indices.push(flat);
        }

        let dense_raw = if dtype == DType::F64 {
            let src_vals = self.values.to_f64_vec()?;
            let mut dense = vec![0.0f64; total];
            for (&flat, &v) in flat_indices.iter().zip(&src_vals) {
                dense[flat] += v;
            }
            Tensor::from_f64(&dense, &[m, n], device)?
        } else {
            let src_vals = self.values.to_f32_vec()?;
            let mut dense = vec![0.0f32; total];
            for (&flat, &v) in flat_indices.iter().zip(&src_vals) {
                dense[flat] += v;
            }
            f32_vec_to_float_tensor(&dense, &[m, n], dtype, device)?
        };

        if is_grad_enabled() && self.values.requires_grad() {
            let f_dtype = preferred_index_dtype(total);
            let flat_tensor = indices_from_usize(
                &flat_indices,
                &[nnz],
                f_dtype,
                device,
                "SparseCooTensor::to_dense",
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
    /// coalesced `SparseCooTensor`, preserving autograd gradients wrt `dense`.
    pub fn from_dense(dense: &Tensor) -> FireResult<Self> {
        if dense.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCooTensor::from_dense() requires a 2D tensor, got {}",
                dense.shape()
            )));
        }
        let dtype = dense.dtype();
        let device = dense.device();
        validate_float_dtype(dtype, "SparseCooTensor::from_dense")?;
        if device == Device::Meta {
            return Err(FireError::InvalidArgument(
                "SparseCooTensor::from_dense() cannot materialize non-zero coordinates from a Meta tensor"
                    .into(),
            ));
        }

        let m = dense.dims()[0];
        let n = dense.dims()[1];
        let total = dense.shape().checked_numel()?;
        let shape = Shape::new(&[m, n]);
        let idx_dtype = preferred_index_dtype(m.max(n));

        if total == 0 {
            let indices = Tensor::zeros(&[2, 0], idx_dtype, device)?;
            let values_raw = Tensor::zeros(&[0], dtype, device)?;
            let values = attach_zero_grad_like(dense, values_raw)?;
            return Ok(Self {
                indices,
                values,
                shape,
                is_coalesced: true,
            });
        }

        record_host_fallback(device);
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut flat_indices = Vec::new();
        let mut vals_f64: Vec<f64> = Vec::new();
        let mut vals_f32: Vec<f32> = Vec::new();

        if dtype == DType::F64 {
            let data = dense.to_f64_vec()?;
            for r in 0..m {
                let base = r * n;
                for c in 0..n {
                    let v = data[base + c];
                    if v != 0.0 {
                        rows.push(r);
                        cols.push(c);
                        flat_indices.push(base + c);
                        vals_f64.push(v);
                    }
                }
            }
        } else {
            let data = dense.to_f32_vec()?;
            for r in 0..m {
                let base = r * n;
                for c in 0..n {
                    let v = data[base + c];
                    if v != 0.0 {
                        rows.push(r);
                        cols.push(c);
                        flat_indices.push(base + c);
                        vals_f32.push(v);
                    }
                }
            }
        }

        let nnz = rows.len();
        let indices = build_coo_indices(
            &rows,
            &cols,
            idx_dtype,
            device,
            "SparseCooTensor::from_dense",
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
                "SparseCooTensor::from_dense",
            )?;
            dense.reshape(&[total])?.index_select(0, &flat_tensor)?
        } else if dtype == DType::F64 {
            Tensor::from_f64(&vals_f64, &[nnz], device)?
        } else {
            f32_vec_to_float_tensor(&vals_f32, &[nnz], dtype, device)?
        };

        Ok(Self {
            indices,
            values,
            shape,
            is_coalesced: true,
        })
    }

    /// Transposes this 2D COO matrix (`[M, N] -> [N, M]`), swapping row/col coordinates and
    /// re-sorting via [`Self::coalesce`] so the result is coalesced.
    pub fn transpose_2d(&self) -> FireResult<Self> {
        let m = self.shape.dims()[0];
        let n = self.shape.dims()[1];
        let swapped_indices = no_grad(|| -> FireResult<Tensor> {
            let rows = self.indices.select(0, 0)?;
            let cols = self.indices.select(0, 1)?;
            Tensor::stack(&[&cols, &rows], 0)
        })?;
        let uncoalesced = Self {
            indices: swapped_indices,
            values: self.values.clone(),
            shape: Shape::new(&[n, m]),
            is_coalesced: false,
        };
        uncoalesced.coalesce()
    }

    /// Computes `self + alpha * other` by concatenating coordinates/values and coalescing.
    pub fn sparse_add(&self, other: &Self, alpha: f64) -> FireResult<Self> {
        if self.shape != other.shape {
            return Err(FireError::ShapeMismatch(format!(
                "SparseCooTensor::sparse_add() shape mismatch: {} vs {}",
                self.shape, other.shape
            )));
        }
        validate_same_device(self.device(), other.device(), "SparseCooTensor::sparse_add")?;
        validate_same_dtype(self.dtype(), other.dtype(), "SparseCooTensor::sparse_add")?;

        let idx_dtype = DType::promote(self.indices.dtype(), other.indices.dtype());
        let (lhs_idx, rhs_idx) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
            let a = if self.indices.dtype() == idx_dtype {
                self.indices.clone()
            } else {
                self.indices.to_dtype(idx_dtype)?
            };
            let b = if other.indices.dtype() == idx_dtype {
                other.indices.clone()
            } else {
                other.indices.to_dtype(idx_dtype)?
            };
            Ok((a, b))
        })?;

        let rhs_vals = if alpha == 1.0 {
            other.values.clone()
        } else {
            let scale = scalar_tensor_like(alpha, &other.values)?;
            other.values.mul(&scale)?
        };

        let combined_indices = no_grad(|| Tensor::cat(&[&lhs_idx, &rhs_idx], 1))?;
        let combined_values = Tensor::cat(&[&self.values, &rhs_vals], 0)?;
        let combined = Self {
            indices: combined_indices,
            values: combined_values,
            shape: self.shape.clone(),
            is_coalesced: false,
        };
        combined.coalesce()
    }

    /// Multiplies all stored values by `scalar`, preserving coordinate layout and `is_coalesced`.
    pub fn sparse_scale(&self, scalar: f64) -> FireResult<Self> {
        let scale = scalar_tensor_like(scalar, &self.values)?;
        let scaled_values = self.values.mul(&scale)?;
        Ok(Self {
            indices: self.indices.clone(),
            values: scaled_values,
            shape: self.shape.clone(),
            is_coalesced: self.is_coalesced,
        })
    }

    /// Sums all elements of this sparse tensor into a 0-D scalar tensor (differentiable).
    pub fn sparse_sum(&self) -> FireResult<Tensor> {
        if self.nnz() == 0 {
            let zero = Tensor::zeros(&[], self.dtype(), self.device())?;
            return attach_zero_grad_like(&self.values, zero);
        }
        self.values.sum_dims(&[], false)
    }
}

pub(crate) fn extract_coo_coords(
    indices: &Tensor,
    m: usize,
    n: usize,
    op: &str,
) -> FireResult<(Vec<usize>, Vec<usize>)> {
    let rows_t = indices.select(0, 0)?;
    let cols_t = indices.select(0, 1)?;
    let rows = rows_t.to_index_usize_vec(m, op)?;
    let cols = cols_t.to_index_usize_vec(n, op)?;
    Ok((rows, cols))
}

pub(crate) fn build_coo_indices(
    rows: &[usize],
    cols: &[usize],
    dtype: DType,
    device: Device,
    op: &str,
) -> FireResult<Tensor> {
    let nnz = rows.len();
    if cols.len() != nnz {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: row count ({nnz}) != col count ({})",
            cols.len()
        )));
    }
    let total = checked_mul_usize(2, nnz, op)?;
    let mut flat = Vec::with_capacity(total);
    flat.extend_from_slice(rows);
    flat.extend_from_slice(cols);
    indices_from_usize(&flat, &[2, nnz], dtype, device, op)
}

#[cfg(test)]
mod tests {
    use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
    use fire_types::{DType, Device, FireError, FireResult, Shape};

    use super::SparseCooTensor;

    #[test]
    fn coo_validation_rejects_bad_shapes_dtypes_devices_and_oob() -> FireResult<()> {
        let idx = Tensor::from_i32(&[0, 1, 0, 2], &[2, 2], Device::Cpu)?;
        let vals = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?;

        // Out-of-bounds column (2 >= N=2)
        assert!(matches!(
            SparseCooTensor::new(idx.clone(), vals.clone(), Shape::new(&[2, 2])),
            Err(FireError::OutOfBounds(_))
        ));

        // Negative row index
        let neg_idx = Tensor::from_i32(&[-1, 0, 0, 0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            SparseCooTensor::new(neg_idx, vals.clone(), Shape::new(&[2, 2])),
            Err(FireError::OutOfBounds(_))
        ));

        // Wrong shape rank
        assert!(matches!(
            SparseCooTensor::new(idx.clone(), vals.clone(), Shape::new(&[2, 3, 1])),
            Err(FireError::ShapeMismatch(_))
        ));

        // nnz mismatch
        let bad_vals = Tensor::from_f32(&[1.0], &[1], Device::Cpu)?;
        assert!(matches!(
            SparseCooTensor::new(idx.clone(), bad_vals, Shape::new(&[2, 3])),
            Err(FireError::ShapeMismatch(_))
        ));

        // Non-floating values
        let int_vals = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
        assert!(matches!(
            SparseCooTensor::new(idx.clone(), int_vals, Shape::new(&[2, 3])),
            Err(FireError::DTypeMismatch(_))
        ));

        // Non-integer indices
        let float_idx = Tensor::from_f32(&[0.0, 1.0, 0.0, 1.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            SparseCooTensor::new(float_idx, vals.clone(), Shape::new(&[2, 3])),
            Err(FireError::DTypeMismatch(_))
        ));

        // Device mismatch (Cpu vs Meta)
        let meta_vals = Tensor::zeros(&[2], DType::F32, Device::Meta)?;
        assert!(matches!(
            SparseCooTensor::new(idx, meta_vals, Shape::new(&[2, 3])),
            Err(FireError::DeviceMismatch(_))
        ));

        // Valid empty COO on 0-sized shape succeeds
        let empty_idx = Tensor::zeros(&[2, 0], DType::I32, Device::Cpu)?;
        let empty_vals = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        let empty_coo = SparseCooTensor::new(empty_idx, empty_vals, Shape::new(&[0, 3]))?;
        assert_eq!(empty_coo.nnz(), 0);
        assert!(!empty_coo.is_coalesced());
        let coalesced_empty = empty_coo.coalesce()?;
        assert!(coalesced_empty.is_coalesced());
        assert_eq!(coalesced_empty.sparse_sum()?.item_f32()?, 0.0);
        Ok(())
    }

    #[test]
    fn coo_coalesce_sorts_sums_duplicates_and_preserves_explicit_zero() -> FireResult<()> {
        // Unsorted with duplicates: (1, 0) appears twice (+3, -3 -> 0.0), (0, 2) appears twice (+1.5, +2.5 -> 4.0), (0, 1) once (-2.0).
        let idx = Tensor::from_i64(&[1, 0, 1, 0, 0, 0, 2, 0, 1, 2], &[2, 5], Device::Cpu)?;
        let vals = Tensor::from_f32(&[3.0, 1.5, -3.0, -2.0, 2.5], &[5], Device::Cpu)?;
        let coo = SparseCooTensor::new(idx, vals, Shape::new(&[2, 3]))?;
        assert!(!coo.is_coalesced());
        assert_eq!(coo.nnz(), 5);

        // Uncoalesced to_dense accumulates duplicates cleanly.
        let dense_uncoalesced = coo.to_dense()?.to_f32_vec()?;
        assert_eq!(dense_uncoalesced, vec![0.0, -2.0, 4.0, 0.0, 0.0, 0.0]);

        let coal = coo.coalesce()?;
        assert!(coal.is_coalesced());
        assert_eq!(coal.nnz(), 3);
        assert_eq!(coal.indices().dtype(), DType::I64);
        assert_eq!(coal.indices().to_i64_vec()?, vec![0, 0, 1, 1, 2, 0]);
        assert_eq!(coal.values().to_f32_vec()?, vec![-2.0, 4.0, 0.0]);
        assert_eq!(coal.to_dense()?.to_f32_vec()?, dense_uncoalesced);
        assert!((coal.sparse_sum()?.item_f32()? - 2.0).abs() < 1e-6);

        // from_dense omits explicit zeros and yields a coalesced COO.
        let rebuilt = SparseCooTensor::from_dense(&coal.to_dense()?)?;
        assert!(rebuilt.is_coalesced());
        assert_eq!(rebuilt.nnz(), 2);
        assert_eq!(rebuilt.to_dense()?.to_f32_vec()?, dense_uncoalesced);
        Ok(())
    }

    #[test]
    fn coo_transpose_add_scale_and_autograd_gradcheck() -> FireResult<()> {
        let idx_a = Tensor::from_i32(&[0, 1, 1, 2, 0, 2], &[2, 3], Device::Cpu)?;
        let vals_a =
            Tensor::from_f64(&[1.5, -2.0, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
        let idx_b = Tensor::from_i32(&[1, 0, 0, 2], &[2, 2], Device::Cpu)?;
        let vals_b = Tensor::from_f64(&[3.0, -1.25], &[2], Device::Cpu)?.with_requires_grad(true);

        let a = SparseCooTensor::new(idx_a.clone(), vals_a.clone(), Shape::new(&[2, 3]))?;
        let b = SparseCooTensor::new(idx_b.clone(), vals_b.clone(), Shape::new(&[2, 3]))?;

        let sum_ab = a.sparse_add(&b, 2.0)?;
        assert!(sum_ab.is_coalesced());
        let expected_dense = a
            .to_dense()?
            .add(&b.to_dense()?.mul(&Tensor::full_with_dtype(
                &[1],
                2.0,
                DType::F64,
                Device::Cpu,
            )?)?)?;
        assert_eq!(
            sum_ab.to_dense()?.to_f64_vec()?,
            expected_dense.to_f64_vec()?
        );

        let t = sum_ab.transpose_2d()?;
        assert!(t.is_coalesced());
        assert_eq!(t.shape().dims(), &[3, 2]);
        assert_eq!(
            t.to_dense()?.to_f64_vec()?,
            expected_dense.t()?.to_f64_vec()?
        );

        let scaled = t.sparse_scale(-0.5)?;
        assert!(scaled.is_coalesced());

        // Gradcheck coalesce + transpose + sparse_add + to_dense wrt both uncoalesced value tensors.
        let dup_idx = Tensor::from_i32(&[1, 0, 1, 0, 2, 0], &[2, 3], Device::Cpu)?;
        gradcheck(
            |inputs| {
                let s1 =
                    SparseCooTensor::new(dup_idx.clone(), inputs[0].clone(), Shape::new(&[2, 3]))?;
                let s2 =
                    SparseCooTensor::new(idx_b.clone(), inputs[1].clone(), Shape::new(&[2, 3]))?;
                s1.sparse_add(&s2, 1.5)?
                    .transpose_2d()?
                    .sparse_scale(0.75)?
                    .to_dense()
            },
            &[&vals_a, &vals_b],
            GradcheckConfig::default(),
        )?;

        Ok(())
    }
}
