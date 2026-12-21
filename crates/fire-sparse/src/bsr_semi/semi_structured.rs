use std::sync::Arc;

use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, no_grad, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::{
    attach_zero_grad_like, checked_mul_usize, indices_from_usize, preferred_index_dtype,
    validate_float_dtype, validate_same_device, validate_same_dtype, with_three_views,
};

use super::bsr::{f64_vec_to_float_tensor, validate_block_mm_operands, validate_supported_device};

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
