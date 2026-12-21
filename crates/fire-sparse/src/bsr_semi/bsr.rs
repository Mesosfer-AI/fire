use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, f32_vec_to_float_tensor,
    indices_from_usize, preferred_index_dtype, read_indices_le, scalar_tensor_like,
    validate_float_dtype, validate_index_dtype, validate_same_device, validate_same_dtype,
    with_four_views,
};

use super::bsc::SparseBscTensor;

pub(super) fn validate_supported_device(device: Device, op: &str) -> FireResult<()> {
    if !matches!(device, Device::Cpu | Device::Igpu | Device::Meta) {
        return Err(FireError::BackendUnavailable(format!(
            "{op}: device '{device}' is not supported (expected Cpu, Igpu, or Meta)"
        )));
    }
    Ok(())
}

pub(super) fn f64_vec_to_float_tensor(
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

pub(super) fn read_nonneg_indices(tensor: &Tensor, op: &str) -> FireResult<Vec<usize>> {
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

pub(super) fn validate_block_dims(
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

pub(super) fn validate_compressed_ptrs(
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
pub(super) fn validate_unique_lane_indices(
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
pub(super) fn invert_compressed_structure(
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

pub(super) fn validate_block_mm_operands(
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
