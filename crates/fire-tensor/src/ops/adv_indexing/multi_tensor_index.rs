use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::scatter_index_ops::decode_index_tensor_i64;
use crate::autograd::{no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::indexing::{attach_if_grad, validate_index_dtype};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::{checked_byte_len, Tensor};

fn decode_float_bytes_to_f64(bytes: &[u8], dt: DType) -> FireResult<Vec<f64>> {
    let es = dt.byte_size();
    if !bytes.len().is_multiple_of(es) {
        return Err(FireError::InvalidArgument(format!(
            "Byte length {} is not a multiple of {dt} size {es}",
            bytes.len()
        )));
    }
    Ok(match dt {
        DType::F64 => bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| f64::from_le_bytes(c))
            .collect(),
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_le_bytes(c)))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f64::from(DType::f16_bits_to_f32(u16::from_le_bytes(c))))
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes(c))))
            .collect(),
        DType::F8E4M3Fn => bytes
            .iter()
            .map(|&b| f64::from(DType::f8e4m3fn_bits_to_f32(b)))
            .collect(),
        DType::F8E5M2 => bytes
            .iter()
            .map(|&b| f64::from(DType::f8e5m2_bits_to_f32(b)))
            .collect(),
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected floating-point dtype, got {other}"
            )));
        }
    })
}

fn encode_f64_slice_to_bytes(vals: &[f64], dt: DType) -> FireResult<Vec<u8>> {
    let mut out = Vec::with_capacity(checked_byte_len(vals.len(), dt)?);
    match dt {
        DType::F64 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::F32 => {
            for &v in vals {
                out.extend_from_slice(&(v as f32).to_le_bytes());
            }
        }
        DType::F16 => {
            for &v in vals {
                out.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes());
            }
        }
        DType::BF16 => {
            for &v in vals {
                out.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes());
            }
        }
        DType::F8E4M3Fn => {
            for &v in vals {
                out.push(DType::f32_to_f8e4m3fn_bits(v as f32));
            }
        }
        DType::F8E5M2 => {
            for &v in vals {
                out.push(DType::f32_to_f8e5m2_bits(v as f32));
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected floating-point dtype, got {other}"
            )));
        }
    }
    Ok(out)
}

fn decode_int_bytes_to_i64(bytes: &[u8], dt: DType) -> FireResult<Vec<i64>> {
    let es = dt.byte_size();
    if !bytes.len().is_multiple_of(es) {
        return Err(FireError::InvalidArgument(format!(
            "Byte length {} is not a multiple of {dt} size {es}",
            bytes.len()
        )));
    }
    match dt {
        DType::I64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect()),
        DType::I32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i64::from(i32::from_le_bytes(c)))
            .collect()),
        DType::I16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i64::from(i16::from_le_bytes(c)))
            .collect()),
        DType::I8 => Ok(bytes.iter().map(|&b| i64::from(b as i8)).collect()),
        DType::U64 => Ok(bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| u64::from_le_bytes(c) as i64)
            .collect()),
        DType::U32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i64::from(u32::from_le_bytes(c)))
            .collect()),
        DType::U16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| i64::from(u16::from_le_bytes(c)))
            .collect()),
        DType::U8 => Ok(bytes.iter().map(|&b| i64::from(b)).collect()),
        other => Err(FireError::DTypeMismatch(format!(
            "Expected integer dtype, got {other}"
        ))),
    }
}

fn encode_i64_slice_to_bytes(vals: &[i64], dt: DType) -> FireResult<Vec<u8>> {
    let mut out = Vec::with_capacity(checked_byte_len(vals.len(), dt)?);
    match dt {
        DType::I64 => {
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        DType::I32 => {
            for &v in vals {
                out.extend_from_slice(&(v as i32).to_le_bytes());
            }
        }
        DType::I16 => {
            for &v in vals {
                out.extend_from_slice(&(v as i16).to_le_bytes());
            }
        }
        DType::I8 => {
            for &v in vals {
                out.push((v as i8) as u8);
            }
        }
        DType::U64 => {
            for &v in vals {
                out.extend_from_slice(&(v as u64).to_le_bytes());
            }
        }
        DType::U32 => {
            for &v in vals {
                out.extend_from_slice(&(v as u32).to_le_bytes());
            }
        }
        DType::U16 => {
            for &v in vals {
                out.extend_from_slice(&(v as u16).to_le_bytes());
            }
        }
        DType::U8 => {
            for &v in vals {
                out.push(v as u8);
            }
        }
        other => {
            return Err(FireError::DTypeMismatch(format!(
                "Expected integer dtype, got {other}"
            )));
        }
    }
    Ok(out)
}

/// Validates multi-tensor advanced indexing arguments and computes `(bcast_shape, indexed_shape)`.
fn validate_adv_index_shapes(
    op: &str,
    dst: &Tensor,
    indices: &[Tensor],
) -> FireResult<(Shape, Shape)> {
    let k = indices.len();
    if k == 0 || k > dst.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected 1..={} index tensors for input shape {}, got {k}",
            dst.rank(),
            dst.shape()
        )));
    }
    for idx in indices {
        validate_same_device(op, dst, idx)?;
        validate_index_dtype(op, idx)?;
    }
    let mut bcast_shape = indices[0].shape().clone();
    for idx in &indices[1..] {
        bcast_shape = Shape::broadcast(&bcast_shape, idx.shape())?;
    }
    let mut out_dims = Vec::with_capacity(bcast_shape.rank() + (dst.rank() - k));
    out_dims.extend_from_slice(bcast_shape.dims());
    out_dims.extend_from_slice(&dst.dims()[k..]);
    let indexed_shape = Shape::try_new(&out_dims)?;
    Ok((bcast_shape, indexed_shape))
}

/// Decodes, normalizes negative indices, strictly bounds-checks every index tensor,
/// and computes flattened linear prefix offsets into `dst.dims()[..k]`.
fn compute_adv_flat_prefix(
    op: &str,
    dst_dims: &[usize],
    indices: &[Tensor],
    bcast_shape: &Shape,
) -> FireResult<Vec<usize>> {
    let k = indices.len();
    let mut norm_vecs: Vec<Vec<usize>> = Vec::with_capacity(k);
    let mut exp_strides: Vec<Strides> = Vec::with_capacity(k);

    for (d, idx) in indices.iter().enumerate() {
        let dim_size = dst_dims[d];
        let lim = dim_size as i128;
        let raw_vals = decode_index_tensor_i64(idx, op)?;
        let mut norm = Vec::with_capacity(raw_vals.len());
        for raw in raw_vals {
            let r = i128::from(raw);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: index {raw} is out of bounds for dimension {d} with size {dim_size}"
                )));
            }
            norm.push(n as usize);
        }
        let st = Strides::contiguous(idx.shape()).expand(idx.shape(), bcast_shape)?;
        norm_vecs.push(norm);
        exp_strides.push(st);
    }

    let mut prefix_strides = vec![1usize; k];
    for d in (0..k.saturating_sub(1)).rev() {
        prefix_strides[d] = prefix_strides[d + 1].saturating_mul(dst_dims[d + 1]);
    }

    let bcast_numel = bcast_shape.numel();
    let mut flat_prefix = vec![0usize; bcast_numel];
    for (b, slot) in flat_prefix.iter_mut().enumerate() {
        let mut lin = 0usize;
        for d in 0..k {
            let off = exp_strides[d].offset_for_flat(bcast_shape, 0, b);
            lin += norm_vecs[d][off] * prefix_strides[d];
        }
        *slot = lin;
    }
    Ok(flat_prefix)
}

/// Computes flattened 1-D `I32` prefix indices natively on `Device::Igpu` with zero CPU fallback,
/// normalizing negative indices and mapping any per-axis out-of-bounds entry to `prefix_numel`
/// so the downstream native kernel's atomic OOB detector reports `FireError::OutOfBounds`.
fn compute_adv_flat_prefix_igpu(
    dst_dims: &[usize],
    indices: &[Tensor],
    bcast_shape: &Shape,
    prefix_numel: usize,
) -> FireResult<Tensor> {
    no_grad(|| -> FireResult<Tensor> {
        let dev = Device::Igpu;
        let k = indices.len();
        let mut prefix_strides = vec![1usize; k];
        for d in (0..k.saturating_sub(1)).rev() {
            prefix_strides[d] = prefix_strides[d + 1].saturating_mul(dst_dims[d + 1]);
        }

        let mut flat_f = Tensor::zeros(bcast_shape.dims(), DType::F32, dev)?;
        let mut any_oob = Tensor::zeros(bcast_shape.dims(), DType::Bool, dev)?;
        for (d, idx) in indices.iter().enumerate() {
            let dim_size = dst_dims[d];
            if dim_size == 0 {
                return Err(FireError::OutOfBounds(format!(
                    "adv_index: index out of bounds for empty dimension {d}"
                )));
            }
            let dim_f = dim_size as f32;
            let raw_f = idx.to_dtype(DType::F32)?;
            let neg = raw_f.lt_scalar(0.0)?;
            let dim_t = Tensor::full(&[], dim_f, dev)?;
            let shifted = raw_f.add(&dim_t)?;
            let norm = Tensor::where_cond(&neg, &shifted, &raw_f)?;
            let oob_d = norm
                .lt_scalar(0.0)?
                .logical_or(&norm.ge_scalar(f64::from(dim_f))?)?;
            any_oob = any_oob.logical_or(&oob_d)?;
            let term = if prefix_strides[d] == 1 {
                norm
            } else {
                let st_t = Tensor::full(&[], prefix_strides[d] as f32, dev)?;
                norm.mul(&st_t)?
            };
            flat_f = flat_f.add(&term)?;
        }
        let oob_sentinel = Tensor::full(&[], prefix_numel as f32, dev)?;
        let checked = Tensor::where_cond(&any_oob, &oob_sentinel, &flat_f)?;
        checked.to_dtype(DType::I32)
    })
}

struct AdvIndexBackward {
    state: SavedSlot<(Tensor, Vec<SavedTensor>)>,
}

impl GradNode for AdvIndexBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, saved_indices) = self.state.get()?;
        let mut idxs = Vec::with_capacity(saved_indices.len());
        for s in &saved_indices {
            idxs.push(s.check_and_get()?.clone());
        }
        let zeros = Tensor::zeros(x.dims(), grad_out.dtype(), grad_out.device())?;
        let grad_x = zeros.adv_index_put(&idxs, grad_out, true)?;
        Ok(vec![Some(grad_x)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct AdvIndexPutBackward {
    state: SavedSlot<(Tensor, Tensor, Vec<SavedTensor>)>,
    accumulate: bool,
}

impl GradNode for AdvIndexPutBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, vals, _)| vec![dst.clone(), vals.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, vals, saved_indices) = self.state.get()?;
        let mut idxs = Vec::with_capacity(saved_indices.len());
        for s in &saved_indices {
            idxs.push(s.check_and_get()?.clone());
        }
        let g_self = if !dst.requires_grad() {
            None
        } else if self.accumulate {
            Some(grad_out.clone())
        } else {
            let zeros = Tensor::zeros(vals.dims(), grad_out.dtype(), grad_out.device())?;
            Some(grad_out.adv_index_put(&idxs, &zeros, false)?)
        };
        let g_values = if vals.requires_grad() {
            let gathered = grad_out.adv_index(&idxs)?;
            Some(reduce_grad_to_shape(&gathered, vals.shape())?)
        } else {
            None
        };
        Ok(vec![g_self, g_values])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Multi-tensor advanced indexing `self[idx_0, idx_1, ..., idx_{k-1}]` (`1 <= k <= rank`).
    ///
    /// Broadcasts all integer (`I32`/`I64`) index tensors to a common `bcast_shape`, normalizes
    /// negative indices (`i < 0 => i + dim_size`), strictly checks bounds (`FireError::OutOfBounds`),
    /// and returns a tensor of shape `[...bcast_shape, ...self.dims()[k..]]`.
    pub fn adv_index(&self, indices: &[Tensor]) -> FireResult<Tensor> {
        let (bcast_shape, out_shape) = validate_adv_index_shapes("adv_index", self, indices)?;
        let dt = self.dtype();
        let dev = self.device();
        let k = indices.len();

        let tail_numel: usize = self.dims()[k..].iter().copied().product();
        let prefix_numel: usize = self.dims()[..k].iter().copied().product();
        let bcast_numel = bcast_shape.numel();

        let raw = if dev == Device::Meta {
            Tensor::zeros(out_shape.dims(), dt, Device::Meta)?
        } else if dev == Device::Igpu
            && bcast_numel > 0
            && tail_numel > 0
            && prefix_numel > 0
            && prefix_numel < 16_777_216
            && bcast_shape.rank() <= 8
        {
            no_grad(|| -> FireResult<Tensor> {
                let flat_i32 =
                    compute_adv_flat_prefix_igpu(self.dims(), indices, &bcast_shape, prefix_numel)?;
                let flat_2d = flat_i32.reshape(&[bcast_numel, 1])?;
                let self_2d = self.contiguous()?.reshape(&[prefix_numel, tail_numel])?;
                let gathered = self_2d.take_along_dim(&flat_2d, 0)?;
                gathered.reshape(out_shape.dims())
            })?
        } else {
            crate::record_host_fallback(dev);
            let flat_prefix =
                compute_adv_flat_prefix("adv_index", self.dims(), indices, &bcast_shape)?;
            if out_shape.numel() == 0 {
                Tensor::zeros(out_shape.dims(), dt, dev)?
            } else {
                let src_bytes = self.to_bytes()?;
                let es = dt.byte_size();
                let slice_bytes = checked_byte_len(tail_numel, dt)?;
                let mut out_bytes = vec![0u8; checked_byte_len(out_shape.numel(), dt)?];
                for (b, &prefix) in flat_prefix.iter().enumerate() {
                    let src_start = prefix.checked_mul(slice_bytes).ok_or_else(|| {
                        FireError::OutOfBounds("adv_index src offset overflow".into())
                    })?;
                    let src_end = src_start.checked_add(slice_bytes).ok_or_else(|| {
                        FireError::OutOfBounds("adv_index src end overflow".into())
                    })?;
                    let dst_start = b * slice_bytes;
                    let src_slice = src_bytes.get(src_start..src_end).ok_or_else(|| {
                        FireError::OutOfBounds(format!(
                            "adv_index: prefix offset {prefix} out of bounds (elem_size={es})"
                        ))
                    })?;
                    out_bytes[dst_start..dst_start + slice_bytes].copy_from_slice(src_slice);
                }
                Tensor::from_bytes(&out_bytes, out_shape.dims(), dt, dev)?
            }
        };

        attach_if_grad(raw, self.requires_grad(), || {
            let mut saved = Vec::with_capacity(indices.len());
            for idx in indices {
                saved.push(SavedTensor::save(idx)?);
            }
            Ok(AdvIndexBackward {
                state: SavedSlot::new((self.clone(), saved)),
            })
        })
    }

    /// Out-of-place multi-tensor indexed assignment or accumulation,
    /// matching `torch.index_put(self, indices, values, accumulate=accumulate)`.
    pub fn adv_index_put(
        &self,
        indices: &[Tensor],
        values: &Tensor,
        accumulate: bool,
    ) -> FireResult<Tensor> {
        let (bcast_shape, indexed_shape) =
            validate_adv_index_shapes("adv_index_put", self, indices)?;
        validate_same_device("adv_index_put", self, values)?;
        validate_same_dtype("adv_index_put", self, values)?;
        let val_bcast = Shape::broadcast(&indexed_shape, values.shape())?;
        if val_bcast != indexed_shape {
            return Err(FireError::ShapeMismatch(format!(
                "adv_index_put: values shape {} cannot broadcast to indexed shape {}",
                values.shape(),
                indexed_shape
            )));
        }

        let dt = self.dtype();
        let dev = self.device();
        let k = indices.len();

        let tail_numel: usize = self.dims()[k..].iter().copied().product();
        let prefix_numel: usize = self.dims()[..k].iter().copied().product();
        let bcast_numel = bcast_shape.numel();
        let igpu_put_native = !accumulate || matches!(dt, DType::F32 | DType::F16 | DType::BF16);

        let raw = if dev == Device::Meta {
            Tensor::zeros(self.dims(), dt, Device::Meta)?
        } else if dev == Device::Igpu
            && igpu_put_native
            && bcast_numel > 0
            && tail_numel > 0
            && prefix_numel > 0
            && prefix_numel < 16_777_216
            && bcast_shape.rank() <= 8
        {
            no_grad(|| -> FireResult<Tensor> {
                let flat_i32 =
                    compute_adv_flat_prefix_igpu(self.dims(), indices, &bcast_shape, prefix_numel)?;
                let flat_1d = flat_i32.reshape(&[bcast_numel])?;
                let self_2d = self.contiguous()?.reshape(&[prefix_numel, tail_numel])?;
                let vals_2d = values
                    .expand(indexed_shape.dims())?
                    .contiguous()?
                    .reshape(&[bcast_numel, tail_numel])?;
                let updated = if accumulate {
                    self_2d.index_add(0, &flat_1d, &vals_2d, 1.0)?
                } else {
                    self_2d.index_copy(0, &flat_1d, &vals_2d)?
                };
                updated.reshape(self.dims())
            })?
        } else {
            crate::record_host_fallback(dev);
            let flat_prefix =
                compute_adv_flat_prefix("adv_index_put", self.dims(), indices, &bcast_shape)?;
            if flat_prefix.is_empty() || tail_numel == 0 {
                no_grad(|| self.clone_tensor())?
            } else {
                let mut out_bytes = self.to_bytes()?;
                let val_bytes = values.to_bytes()?;
                let val_strides =
                    Strides::contiguous(values.shape()).expand(values.shape(), &indexed_shape)?;

                if !accumulate {
                    let es = dt.byte_size();
                    for (b, &prefix) in flat_prefix.iter().enumerate() {
                        let dst_base = prefix * tail_numel;
                        let val_base = b * tail_numel;
                        for t in 0..tail_numel {
                            let dst_elem = dst_base + t;
                            let val_elem =
                                val_strides.offset_for_flat(&indexed_shape, 0, val_base + t);
                            let d0 = dst_elem * es;
                            let v0 = val_elem * es;
                            let src_chunk = val_bytes.get(v0..v0 + es).ok_or_else(|| {
                                FireError::OutOfBounds(
                                    "adv_index_put: value read out of bounds".into(),
                                )
                            })?;
                            let dst_chunk = out_bytes.get_mut(d0..d0 + es).ok_or_else(|| {
                                FireError::OutOfBounds(
                                    "adv_index_put: dst write out of bounds".into(),
                                )
                            })?;
                            dst_chunk.copy_from_slice(src_chunk);
                        }
                    }
                    Tensor::from_bytes(&out_bytes, self.dims(), dt, dev)?
                } else if dt.is_floating_point() {
                    let mut acc = decode_float_bytes_to_f64(&out_bytes, dt)?;
                    let vals_f = decode_float_bytes_to_f64(&val_bytes, dt)?;
                    for (b, &prefix) in flat_prefix.iter().enumerate() {
                        let dst_base = prefix * tail_numel;
                        let val_base = b * tail_numel;
                        for t in 0..tail_numel {
                            let dst_elem = dst_base + t;
                            let val_elem =
                                val_strides.offset_for_flat(&indexed_shape, 0, val_base + t);
                            acc[dst_elem] += vals_f[val_elem];
                        }
                    }
                    let encoded = encode_f64_slice_to_bytes(&acc, dt)?;
                    Tensor::from_bytes(&encoded, self.dims(), dt, dev)?
                } else if dt == DType::Bool {
                    for (b, &prefix) in flat_prefix.iter().enumerate() {
                        let dst_base = prefix * tail_numel;
                        let val_base = b * tail_numel;
                        for t in 0..tail_numel {
                            let dst_elem = dst_base + t;
                            let val_elem =
                                val_strides.offset_for_flat(&indexed_shape, 0, val_base + t);
                            out_bytes[dst_elem] |= u8::from(val_bytes[val_elem] != 0);
                        }
                    }
                    Tensor::from_bytes(&out_bytes, self.dims(), dt, dev)?
                } else {
                    let mut acc = decode_int_bytes_to_i64(&out_bytes, dt)?;
                    let vals_i = decode_int_bytes_to_i64(&val_bytes, dt)?;
                    for (b, &prefix) in flat_prefix.iter().enumerate() {
                        let dst_base = prefix * tail_numel;
                        let val_base = b * tail_numel;
                        for t in 0..tail_numel {
                            let dst_elem = dst_base + t;
                            let val_elem =
                                val_strides.offset_for_flat(&indexed_shape, 0, val_base + t);
                            acc[dst_elem] = acc[dst_elem].wrapping_add(vals_i[val_elem]);
                        }
                    }
                    let encoded = encode_i64_slice_to_bytes(&acc, dt)?;
                    Tensor::from_bytes(&encoded, self.dims(), dt, dev)?
                }
            }
        };

        attach_if_grad(raw, self.requires_grad() || values.requires_grad(), || {
            let mut saved = Vec::with_capacity(indices.len());
            for idx in indices {
                saved.push(SavedTensor::save(idx)?);
            }
            Ok(AdvIndexPutBackward {
                state: SavedSlot::new((self.clone(), values.clone(), saved)),
                accumulate,
            })
        })
    }
}
