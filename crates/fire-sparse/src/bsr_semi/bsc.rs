use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, indices_from_usize,
    preferred_index_dtype, read_indices_le, validate_float_dtype, validate_index_dtype,
    validate_same_device,
};

use super::bsr::{
    bsr_mm, f64_vec_to_float_tensor, invert_compressed_structure, read_nonneg_indices,
    validate_block_dims, validate_block_mm_operands, validate_compressed_ptrs,
    validate_supported_device, validate_unique_lane_indices, SparseBsrTensor,
};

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
