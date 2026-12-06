//! Ragged `NestedTensor` storage, padding conversion, and padding-free varlen SDPA.

use std::sync::Arc;

use fire_backend::SdpaOpts;
use fire_tensor::custom_fn::apply_custom_function_multi;
use fire_tensor::{is_grad_enabled, record_host_fallback, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::{
    attach_zero_grad_like, checked_add_usize, checked_mul_usize, validate_float_dtype,
    validate_same_device, validate_same_dtype,
};

/// Sequence-axis layout for 3D variable-length attention tensors passed to [`varlen_sdpa_seqs`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarlenAttentionLayout {
    /// Each sequence has shape `[T_i, H, D]` (matching [`NestedTensor::unbind`]).
    SeqHeadDim,
    /// Each sequence has shape `[H, T_i, D]` (matching unbatched PyTorch 3D SDPA).
    HeadSeqDim,
}

/// Ragged / variable-length batch tensor stored as a single packed contiguous buffer along dim 0.
///
/// Matches PyTorch jagged `NestedTensor` storage (`values: [total_len, *tail_shape]`,
/// `offsets: [0, L_0, L_0 + L_1, ..., total_len]`, and per-item `lengths: [L_0, ..., L_{B-1}]`)
/// so pointwise, normalization, linear, and varlen attention ops waste zero compute on pad tokens.
#[derive(Debug, Clone)]
pub struct NestedTensor {
    values: Tensor,
    offsets: Vec<usize>,
    lengths: Vec<usize>,
    tail_shape: Shape,
    dtype: DType,
    device: Device,
}

/// Constructs a packed [`NestedTensor`] from a non-empty slice of variable-length tensors that
/// share identical trailing dimensions (`dims[1..]`), dtype, and device.
pub fn nested_tensor(tensors: &[Tensor]) -> FireResult<NestedTensor> {
    NestedTensor::from_tensors(tensors)
}

impl NestedTensor {
    /// Packs `tensors` (each of shape `[L_i, *tail_shape]`) into a contiguous [`NestedTensor`],
    /// preserving full autograd connectivity back to every input sequence.
    pub fn from_tensors(tensors: &[Tensor]) -> FireResult<Self> {
        let first = tensors.first().ok_or_else(|| {
            FireError::InvalidArgument(
                "nested_tensor() requires at least one sequence tensor".into(),
            )
        })?;
        if first.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "nested_tensor() requires each sequence tensor to have rank >= 1".into(),
            ));
        }

        let dtype = first.dtype();
        let device = first.device();
        let tail_dims = &first.dims()[1..];
        let tail_shape = Shape::try_new(tail_dims)?;

        let mut lengths = Vec::with_capacity(tensors.len());
        let mut offsets = Vec::with_capacity(tensors.len() + 1);
        offsets.push(0);
        let mut total_len = 0usize;

        for (i, t) in tensors.iter().enumerate() {
            if t.rank() == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "nested_tensor(): sequence[{i}] must have rank >= 1, got scalar"
                )));
            }
            validate_same_device(device, t.device(), "nested_tensor")?;
            validate_same_dtype(dtype, t.dtype(), "nested_tensor")?;
            if &t.dims()[1..] != tail_dims {
                return Err(FireError::ShapeMismatch(format!(
                    "nested_tensor(): sequence[{i}] tail shape {:?} does not match expected {:?}",
                    &t.dims()[1..],
                    tail_dims
                )));
            }
            let len = t.dims()[0];
            total_len = checked_add_usize(total_len, len, "nested_tensor")?;
            lengths.push(len);
            offsets.push(total_len);
        }

        let refs: Vec<&Tensor> = tensors.iter().collect();
        let values = Tensor::cat(&refs, 0)?.contiguous()?;
        Ok(Self {
            values,
            offsets,
            lengths,
            tail_shape,
            dtype,
            device,
        })
    }

    /// Wraps an existing packed `[total_len, *tail_shape]` tensor and per-item `lengths` into a
    /// [`NestedTensor`], validating that `sum(lengths) == values.dims()[0]`.
    pub fn from_packed(values: Tensor, lengths: Vec<usize>) -> FireResult<Self> {
        if values.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "NestedTensor::from_packed() requires values with rank >= 1".into(),
            ));
        }
        let mut offsets = Vec::with_capacity(lengths.len() + 1);
        offsets.push(0);
        let mut total_len = 0usize;
        for &l in &lengths {
            total_len = checked_add_usize(total_len, l, "NestedTensor::from_packed")?;
            offsets.push(total_len);
        }
        if total_len != values.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::from_packed(): sum of lengths ({total_len}) does not match values dim 0 ({})",
                values.dims()[0]
            )));
        }
        let tail_shape = Shape::try_new(&values.dims()[1..])?;
        let dtype = values.dtype();
        let device = values.device();
        let packed = values.contiguous()?;
        Ok(Self {
            values: packed,
            offsets,
            lengths,
            tail_shape,
            dtype,
            device,
        })
    }

    /// Number of variable-length sequences in the batch (`B`).
    #[inline]
    pub fn len(&self) -> usize {
        self.lengths.len()
    }

    /// Returns `true` if this nested tensor holds zero sequences.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    /// Per-sequence lengths `[L_0, L_1, ..., L_{B-1}]`.
    #[inline]
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// Cumulative offsets `[0, L_0, L_0 + L_1, ..., total_len]` of length `B + 1`.
    #[inline]
    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }

    /// Packed contiguous storage tensor of shape `[total_len, *tail_shape]`.
    #[inline]
    pub fn values(&self) -> &Tensor {
        &self.values
    }

    /// Common trailing shape shared by every sequence after ragged dim 0.
    #[inline]
    pub fn tail_shape(&self) -> &Shape {
        &self.tail_shape
    }

    /// Scalar element dtype of the packed values.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Backing compute device of the packed values.
    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    /// Sum of all sequence lengths (`values.dims()[0]`).
    #[inline]
    pub fn total_len(&self) -> usize {
        self.values.dims()[0]
    }

    /// Maximum sequence length across the batch (`0` if empty).
    #[inline]
    pub fn max_len(&self) -> usize {
        self.lengths.iter().copied().max().unwrap_or(0)
    }

    /// Splits this nested tensor into zero-copy `narrow` views into packed `values`.
    pub fn unbind(&self) -> FireResult<Vec<Tensor>> {
        let mut out = Vec::with_capacity(self.lengths.len());
        for (i, &len) in self.lengths.iter().enumerate() {
            out.push(self.values.narrow(0, self.offsets[i], len)?);
        }
        Ok(out)
    }

    /// Converts this jagged `NestedTensor` into a dense padded tensor of shape
    /// `[B, max_len, *tail_shape]` (or `output_size` if specified), matching
    /// `torch.nested.nested_tensor(...).to_padded_tensor(padding_value, output_size)` and
    /// preserving full autograd gradients wrt packed `self.values()`.
    pub fn to_padded_tensor(
        &self,
        padding_value: f64,
        output_size: Option<&[usize]>,
    ) -> FireResult<Tensor> {
        let batch = self.len();
        let max_len = self.max_len();
        let tail_dims = self.tail_shape.dims();
        let expected_rank = checked_add_usize(2, tail_dims.len(), "to_padded_tensor")?;

        let target_dims: Vec<usize> = match output_size {
            Some(sz) => {
                if sz.len() != expected_rank {
                    return Err(FireError::ShapeMismatch(format!(
                        "to_padded_tensor(): output_size rank ({}) must equal nested rank ({expected_rank})",
                        sz.len()
                    )));
                }
                if sz[0] < batch {
                    return Err(FireError::ShapeMismatch(format!(
                        "to_padded_tensor(): output_size[0] ({}) is smaller than batch size ({batch})",
                        sz[0]
                    )));
                }
                if sz[1] < max_len {
                    return Err(FireError::ShapeMismatch(format!(
                        "to_padded_tensor(): output_size[1] ({}) is smaller than max sequence length ({max_len})",
                        sz[1]
                    )));
                }
                for (k, (&out_d, &tail_d)) in sz[2..].iter().zip(tail_dims).enumerate() {
                    if out_d < tail_d {
                        return Err(FireError::ShapeMismatch(format!(
                            "to_padded_tensor(): output_size[{}] ({out_d}) is smaller than tail dim ({tail_d})",
                            k + 2
                        )));
                    }
                }
                sz.to_vec()
            }
            None => {
                let mut dims = Vec::with_capacity(expected_rank);
                dims.push(batch);
                dims.push(max_len);
                dims.extend_from_slice(tail_dims);
                dims
            }
        };

        let target_shape = Shape::try_new(&target_dims)?;
        let out_seq = target_dims[1];
        let out_tail = &target_dims[2..];
        let tail_numel = self.tail_shape.checked_numel()?;

        if self.device == Device::Meta {
            let raw = Tensor::zeros(&target_dims, self.dtype, Device::Meta)?;
            return self.attach_to_padded_backward(raw, out_tail);
        }

        if batch == 0 || target_shape.numel() == 0 || self.total_len() == 0 || tail_numel == 0 {
            let raw =
                Tensor::full_with_dtype(&target_dims, padding_value, self.dtype, self.device)?;
            return attach_zero_grad_like(&self.values, raw);
        }

        record_host_fallback(self.device);
        let mut dst =
            Tensor::full_with_dtype(&target_dims, padding_value, self.dtype, Device::Cpu)?
                .to_bytes()?;
        let src = self.values.to_bytes()?;
        let elem_size = self.dtype.byte_size();

        if out_tail == tail_dims {
            let row_bytes = checked_mul_usize(tail_numel, elem_size, "to_padded_tensor")?;
            let batch_bytes = checked_mul_usize(out_seq, row_bytes, "to_padded_tensor")?;
            for (b, &len) in self.lengths.iter().enumerate() {
                if len == 0 {
                    continue;
                }
                let src_off = checked_mul_usize(self.offsets[b], row_bytes, "to_padded_tensor")?;
                let copy_bytes = checked_mul_usize(len, row_bytes, "to_padded_tensor")?;
                let dst_off = checked_mul_usize(b, batch_bytes, "to_padded_tensor")?;
                dst[dst_off..dst_off + copy_bytes]
                    .copy_from_slice(&src[src_off..src_off + copy_bytes]);
            }
        } else {
            let out_tail_numel = Shape::try_new(out_tail)?.checked_numel()?;
            let mut out_tail_strides = vec![1usize; out_tail.len()];
            for k in (0..out_tail.len().saturating_sub(1)).rev() {
                out_tail_strides[k] = checked_mul_usize(
                    out_tail_strides[k + 1],
                    out_tail[k + 1],
                    "to_padded_tensor",
                )?;
            }
            for (b, &len) in self.lengths.iter().enumerate() {
                let dst_batch_base = checked_mul_usize(b, out_seq, "to_padded_tensor")?;
                for t in 0..len {
                    let src_row = checked_add_usize(self.offsets[b], t, "to_padded_tensor")?;
                    let src_row_base = checked_mul_usize(src_row, tail_numel, "to_padded_tensor")?;
                    let dst_row = checked_add_usize(dst_batch_base, t, "to_padded_tensor")?;
                    let dst_row_base =
                        checked_mul_usize(dst_row, out_tail_numel, "to_padded_tensor")?;
                    for tf in 0..tail_numel {
                        let mut rem = tf;
                        let mut out_tf = 0usize;
                        for k in (0..tail_dims.len()).rev() {
                            let c = rem % tail_dims[k];
                            rem /= tail_dims[k];
                            let step =
                                checked_mul_usize(c, out_tail_strides[k], "to_padded_tensor")?;
                            out_tf = checked_add_usize(out_tf, step, "to_padded_tensor")?;
                        }
                        let src_elem = checked_add_usize(src_row_base, tf, "to_padded_tensor")?;
                        let dst_elem = checked_add_usize(dst_row_base, out_tf, "to_padded_tensor")?;
                        let s_off = checked_mul_usize(src_elem, elem_size, "to_padded_tensor")?;
                        let d_off = checked_mul_usize(dst_elem, elem_size, "to_padded_tensor")?;
                        dst[d_off..d_off + elem_size]
                            .copy_from_slice(&src[s_off..s_off + elem_size]);
                    }
                }
            }
        }

        let out_raw = Tensor::from_bytes(&dst, &target_dims, self.dtype, self.device)?;
        self.attach_to_padded_backward(out_raw, out_tail)
    }

    fn attach_to_padded_backward(&self, out_raw: Tensor, out_tail: &[usize]) -> FireResult<Tensor> {
        if !is_grad_enabled() || !self.values.requires_grad() || !self.dtype.is_floating_point() {
            return Ok(out_raw);
        }
        if self.is_empty() {
            return attach_zero_grad_like(&self.values, out_raw);
        }

        let lengths = self.lengths.clone();
        let tail_dims = self.tail_shape.dims().to_vec();
        let out_tail_dims = out_tail.to_vec();
        apply_custom_function_multi(
            std::slice::from_ref(&self.values),
            out_raw,
            &[],
            Arc::new(move |_saved, grad_out| {
                let mut pieces = Vec::with_capacity(lengths.len());
                for (i, &len) in lengths.iter().enumerate() {
                    let mut piece = grad_out.select(0, i as isize)?.narrow(0, 0, len)?;
                    for (k, (&od, &td)) in out_tail_dims.iter().zip(&tail_dims).enumerate() {
                        if od > td {
                            piece = piece.narrow((1 + k) as isize, 0, td)?;
                        }
                    }
                    pieces.push(piece);
                }
                let refs: Vec<&Tensor> = pieces.iter().collect();
                let grad_values = Tensor::cat(&refs, 0)?;
                Ok(vec![Some(grad_values)])
            }),
        )
    }

    /// Extracts unpadded variable-length sequences from a dense padded `[B, max_len, *tail_shape]`
    /// tensor using per-item `lengths`, preserving full autograd gradients wrt `padded` (with zero
    /// gradients on padded positions).
    pub fn from_padded_tensor(padded: &Tensor, lengths: &[usize]) -> FireResult<Self> {
        if padded.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::from_padded_tensor() requires rank >= 2 [B, max_len, *tail], got {}",
                padded.shape()
            )));
        }
        let batch = padded.dims()[0];
        let max_len = padded.dims()[1];
        if lengths.len() != batch {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::from_padded_tensor(): lengths count ({}) does not match batch dim ({batch})",
                lengths.len()
            )));
        }

        let mut offsets = Vec::with_capacity(batch + 1);
        offsets.push(0);
        let mut total_len = 0usize;
        for (i, &len) in lengths.iter().enumerate() {
            if len > max_len {
                return Err(FireError::InvalidArgument(format!(
                    "NestedTensor::from_padded_tensor(): lengths[{i}] ({len}) exceeds padded sequence dim ({max_len})"
                )));
            }
            total_len = checked_add_usize(total_len, len, "from_padded_tensor")?;
            offsets.push(total_len);
        }

        let tail_dims = &padded.dims()[2..];
        let tail_shape = Shape::try_new(tail_dims)?;
        let dtype = padded.dtype();
        let device = padded.device();

        let values = if batch == 0 {
            let mut val_dims = Vec::with_capacity(1 + tail_dims.len());
            val_dims.push(0);
            val_dims.extend_from_slice(tail_dims);
            let empty = Tensor::zeros(&val_dims, dtype, device)?;
            attach_zero_grad_like(padded, empty)?
        } else {
            let mut seqs = Vec::with_capacity(batch);
            for (i, &len) in lengths.iter().enumerate() {
                seqs.push(padded.select(0, i as isize)?.narrow(0, 0, len)?);
            }
            let refs: Vec<&Tensor> = seqs.iter().collect();
            Tensor::cat(&refs, 0)?.contiguous()?
        };

        Ok(Self {
            values,
            offsets,
            lengths: lengths.to_vec(),
            tail_shape,
            dtype,
            device,
        })
    }

    /// Applies `f` directly to the packed `[total_len, *tail_shape]` values tensor without padding.
    ///
    /// `f` must return a tensor of rank >= 1 whose dim 0 equals `self.total_len()`.
    pub fn map_values(&self, f: impl FnOnce(&Tensor) -> FireResult<Tensor>) -> FireResult<Self> {
        let mapped = f(&self.values)?;
        if mapped.rank() == 0 || mapped.dims()[0] != self.total_len() {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::map_values() must preserve packed dim 0 ({}), got shape {}",
                self.total_len(),
                mapped.shape()
            )));
        }
        let packed = mapped.contiguous()?;
        let tail_shape = Shape::try_new(&packed.dims()[1..])?;
        let dtype = packed.dtype();
        let device = packed.device();
        Ok(Self {
            values: packed,
            offsets: self.offsets.clone(),
            lengths: self.lengths.clone(),
            tail_shape,
            dtype,
            device,
        })
    }

    /// Padding-free elementwise ReLU on packed values.
    pub fn relu(&self) -> FireResult<Self> {
        self.map_values(Tensor::relu)
    }

    /// Padding-free elementwise exact GELU on packed values.
    pub fn gelu(&self) -> FireResult<Self> {
        self.map_values(Tensor::gelu)
    }

    /// Padding-free elementwise SiLU on packed values.
    pub fn silu(&self) -> FireResult<Self> {
        self.map_values(Tensor::silu)
    }

    /// Padding-free elementwise addition of two `NestedTensor`s sharing identical ragged lengths.
    pub fn add_nested(&self, other: &Self) -> FireResult<Self> {
        if self.lengths != other.lengths {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::add_nested() ragged length mismatch: {:?} vs {:?}",
                self.lengths, other.lengths
            )));
        }
        if self.tail_shape.rank() != other.tail_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::add_nested() tail rank mismatch: {} vs {}",
                self.tail_shape, other.tail_shape
            )));
        }
        validate_same_device(self.device, other.device, "NestedTensor::add_nested")?;
        self.map_values(|v| v.add(&other.values))
    }

    /// Padding-free linear projection `values @ weight^T + bias` over the trailing feature axis,
    /// where `weight` has shape `[out_features, in_features]` and optional `bias` has shape
    /// `[out_features]`.
    pub fn linear(&self, weight: &Tensor, bias: Option<&Tensor>) -> FireResult<Self> {
        if self.tail_shape.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "NestedTensor::linear() requires tail_shape rank >= 1 ([..., in_features])".into(),
            ));
        }
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::linear() weight must be 2D [out_features, in_features], got {}",
                weight.shape()
            )));
        }
        let out_features = weight.dims()[0];
        let in_features = weight.dims()[1];
        let last_dim = self.values.dims()[self.values.rank() - 1];
        if last_dim != in_features {
            return Err(FireError::ShapeMismatch(format!(
                "NestedTensor::linear() trailing feature dim ({last_dim}) does not match weight in_features ({in_features})"
            )));
        }
        validate_same_device(self.device, weight.device(), "NestedTensor::linear")?;
        if let Some(b) = bias {
            if b.rank() != 1 || b.dims()[0] != out_features {
                return Err(FireError::ShapeMismatch(format!(
                    "NestedTensor::linear() bias expected shape [{out_features}], got {}",
                    b.shape()
                )));
            }
            validate_same_device(self.device, b.device(), "NestedTensor::linear")?;
        }

        self.map_values(|v| {
            let wt = weight.t()?;
            if v.rank() == 2 {
                let y = v.matmul(&wt)?;
                return match bias {
                    Some(b) => y.add(b),
                    None => Ok(y),
                };
            }
            let leading = &v.dims()[..v.rank() - 1];
            let rows = leading.iter().try_fold(1usize, |acc, &d| {
                checked_mul_usize(acc, d, "NestedTensor::linear")
            })?;
            let x2d = v.reshape(&[rows, in_features])?;
            let mut y2d = x2d.matmul(&wt)?;
            if let Some(b) = bias {
                y2d = y2d.add(b)?;
            }
            let mut out_dims = Vec::with_capacity(v.rank());
            out_dims.extend_from_slice(leading);
            out_dims.push(out_features);
            y2d.reshape(&out_dims)
        })
    }

    /// Padding-free RMS normalization over the trailing feature dimension.
    pub fn rms_norm(&self, weight: &Tensor, eps: f32) -> FireResult<Self> {
        if self.tail_shape.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "NestedTensor::rms_norm() requires tail_shape rank >= 1 so normalization operates on a non-ragged dimension"
                    .into(),
            ));
        }
        self.map_values(|v| v.rms_norm(weight, eps))
    }

    /// Padding-free Layer normalization over the trailing feature dimension.
    pub fn layer_norm(&self, weight: &Tensor, bias: &Tensor, eps: f32) -> FireResult<Self> {
        if self.tail_shape.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "NestedTensor::layer_norm() requires tail_shape rank >= 1 so normalization operates on a non-ragged dimension"
                    .into(),
            ));
        }
        self.map_values(|v| v.layer_norm(weight, bias, eps))
    }
}

/// Padding-free variable-length scaled dot-product attention over packed [`NestedTensor`]s.
///
/// Each sequence in `q`, `k`, `v` has shape `[T_i, H_q, D_qk]`, `[S_i, H_kv, D_qk]`, and
/// `[S_i, H_kv, D_v]` respectively (`k` and `v` share sequence lengths `S_i`, while `q` may have
/// distinct lengths `T_i` for cross-attention). Runs exact tiled `Tensor::sdpa_ext` per sequence
/// with zero cross-sequence padding and full autograd wrt `q.values()`, `k.values()`, `v.values()`.
pub fn nested_scaled_dot_product_attention(
    q: &NestedTensor,
    k: &NestedTensor,
    v: &NestedTensor,
    is_causal: bool,
    scale: Option<f32>,
    enable_gqa: bool,
) -> FireResult<NestedTensor> {
    if q.len() != k.len() || q.len() != v.len() {
        return Err(FireError::ShapeMismatch(format!(
            "nested_scaled_dot_product_attention(): batch size mismatch ({}, {}, {})",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    if k.lengths() != v.lengths() {
        return Err(FireError::ShapeMismatch(format!(
            "nested_scaled_dot_product_attention(): k lengths {:?} != v lengths {:?}",
            k.lengths(),
            v.lengths()
        )));
    }
    validate_same_device(
        q.device(),
        k.device(),
        "nested_scaled_dot_product_attention",
    )?;
    validate_same_device(
        q.device(),
        v.device(),
        "nested_scaled_dot_product_attention",
    )?;
    validate_same_dtype(q.dtype(), k.dtype(), "nested_scaled_dot_product_attention")?;
    validate_same_dtype(q.dtype(), v.dtype(), "nested_scaled_dot_product_attention")?;
    validate_float_dtype(q.dtype(), "nested_scaled_dot_product_attention")?;

    if q.tail_shape().rank() != 2 || k.tail_shape().rank() != 2 || v.tail_shape().rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "nested_scaled_dot_product_attention(): expected tail shapes [H, D], got {}, {}, {}",
            q.tail_shape(),
            k.tail_shape(),
            v.tail_shape()
        )));
    }

    let (hq, d_q) = (q.tail_shape().dims()[0], q.tail_shape().dims()[1]);
    let (hk, d_k) = (k.tail_shape().dims()[0], k.tail_shape().dims()[1]);
    let (hv, d_v) = (v.tail_shape().dims()[0], v.tail_shape().dims()[1]);
    validate_sdpa_heads_and_dims(
        hq,
        hk,
        hv,
        d_q,
        d_k,
        enable_gqa,
        "nested_scaled_dot_product_attention",
    )?;

    if q.is_empty() {
        let empty = Tensor::zeros(&[0, hq, d_v], q.dtype(), q.device())?;
        return NestedTensor::from_packed(empty, Vec::new());
    }

    let q_seqs = q.unbind()?;
    let k_seqs = k.unbind()?;
    let v_seqs = v.unbind()?;
    let out_seqs = varlen_sdpa_seqs_with_layout(
        &q_seqs,
        &k_seqs,
        &v_seqs,
        is_causal,
        scale,
        enable_gqa,
        VarlenAttentionLayout::SeqHeadDim,
    )?;
    NestedTensor::from_tensors(&out_seqs)
}

/// Padding-free variable-length SDPA over per-sequence 3D slices `&[Tensor]`.
///
/// Accepts either `[T_i, H, D]` (`SeqHeadDim`) or `[H, T_i, D]` (`HeadSeqDim`) sequences,
/// automatically inferring the layout from sequence/head variation across the batch (defaulting
/// to `[T_i, H, D]` if every sequence has identical dimensions; use
/// [`varlen_sdpa_seqs_with_layout`] when an explicit layout is desired).
pub fn varlen_sdpa_seqs(
    q: &[Tensor],
    k: &[Tensor],
    v: &[Tensor],
    is_causal: bool,
    scale: Option<f32>,
    enable_gqa: bool,
) -> FireResult<Vec<Tensor>> {
    if q.len() != k.len() || q.len() != v.len() {
        return Err(FireError::ShapeMismatch(format!(
            "varlen_sdpa_seqs(): sequence list length mismatch ({}, {}, {})",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    if q.is_empty() {
        return Ok(Vec::new());
    }
    for (i, ((qi, ki), vi)) in q.iter().zip(k).zip(v).enumerate() {
        if qi.rank() != 3 || ki.rank() != 3 || vi.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "varlen_sdpa_seqs(): item[{i}] expects 3D [T_i, H, D] or [H, T_i, D] tensors, got {}, {}, {}",
                qi.shape(),
                ki.shape(),
                vi.shape()
            )));
        }
    }

    let seq_head_ok = is_layout_compatible(q, k, v, enable_gqa, VarlenAttentionLayout::SeqHeadDim);
    let head_seq_ok = is_layout_compatible(q, k, v, enable_gqa, VarlenAttentionLayout::HeadSeqDim);

    let layout = match (seq_head_ok, head_seq_ok) {
        (false, true) => VarlenAttentionLayout::HeadSeqDim,
        (true, _) => VarlenAttentionLayout::SeqHeadDim,
        (false, false) => {
            return Err(FireError::ShapeMismatch(
                "varlen_sdpa_seqs(): sequence shapes are incompatible with both [T_i, H, D] and [H, T_i, D] layouts"
                    .into(),
            ));
        }
    };

    varlen_sdpa_seqs_with_layout(q, k, v, is_causal, scale, enable_gqa, layout)
}

/// Padding-free variable-length SDPA over per-sequence 3D slices with an explicit
/// [`VarlenAttentionLayout`], preserving full autograd gradients wrt every `q[i]`, `k[i]`, `v[i]`.
pub fn varlen_sdpa_seqs_with_layout(
    q: &[Tensor],
    k: &[Tensor],
    v: &[Tensor],
    is_causal: bool,
    scale: Option<f32>,
    enable_gqa: bool,
    layout: VarlenAttentionLayout,
) -> FireResult<Vec<Tensor>> {
    if q.len() != k.len() || q.len() != v.len() {
        return Err(FireError::ShapeMismatch(format!(
            "varlen_sdpa_seqs(): sequence list length mismatch ({}, {}, {})",
            q.len(),
            k.len(),
            v.len()
        )));
    }
    if q.is_empty() {
        return Ok(Vec::new());
    }

    let opts = SdpaOpts {
        is_causal,
        enable_gqa,
        window_size: None,
        scale,
    };

    let mut outputs = Vec::with_capacity(q.len());
    for (i, ((qi, ki), vi)) in q.iter().zip(k).zip(v).enumerate() {
        if qi.rank() != 3 || ki.rank() != 3 || vi.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "varlen_sdpa_seqs(): item[{i}] expects 3D tensors, got {}, {}, {}",
                qi.shape(),
                ki.shape(),
                vi.shape()
            )));
        }
        validate_same_device(qi.device(), ki.device(), "varlen_sdpa_seqs")?;
        validate_same_device(qi.device(), vi.device(), "varlen_sdpa_seqs")?;
        validate_same_dtype(qi.dtype(), ki.dtype(), "varlen_sdpa_seqs")?;
        validate_same_dtype(qi.dtype(), vi.dtype(), "varlen_sdpa_seqs")?;
        validate_float_dtype(qi.dtype(), "varlen_sdpa_seqs")?;

        let (q4, k4, v4) = match layout {
            VarlenAttentionLayout::SeqHeadDim => (
                qi.transpose(0, 1)?.unsqueeze(0)?,
                ki.transpose(0, 1)?.unsqueeze(0)?,
                vi.transpose(0, 1)?.unsqueeze(0)?,
            ),
            VarlenAttentionLayout::HeadSeqDim => {
                (qi.unsqueeze(0)?, ki.unsqueeze(0)?, vi.unsqueeze(0)?)
            }
        };

        let out4 = q4.sdpa_ext(&k4, &v4, opts)?;
        let out3 = match layout {
            VarlenAttentionLayout::SeqHeadDim => out4.squeeze_dim(0)?.transpose(0, 1)?,
            VarlenAttentionLayout::HeadSeqDim => out4.squeeze_dim(0)?,
        };
        outputs.push(out3);
    }
    Ok(outputs)
}

fn validate_sdpa_heads_and_dims(
    hq: usize,
    hk: usize,
    hv: usize,
    d_q: usize,
    d_k: usize,
    enable_gqa: bool,
    op: &str,
) -> FireResult<()> {
    if hk != hv {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: key head count ({hk}) != value head count ({hv})"
        )));
    }
    if d_q != d_k {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: query head dim ({d_q}) != key head dim ({d_k})"
        )));
    }
    if d_q == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: head dimension D cannot be 0"
        )));
    }
    if enable_gqa {
        if hk == 0 || !hq.is_multiple_of(hk) {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: GQA requires Hkv > 0 and Hq ({hq}) divisible by Hkv ({hk})"
            )));
        }
    } else if hq != hk {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: head count mismatch without enable_gqa (Hq={hq} vs Hkv={hk})"
        )));
    }
    Ok(())
}

fn is_layout_compatible(
    q: &[Tensor],
    k: &[Tensor],
    v: &[Tensor],
    enable_gqa: bool,
    layout: VarlenAttentionLayout,
) -> bool {
    let (h_ax, t_ax) = match layout {
        VarlenAttentionLayout::SeqHeadDim => (1usize, 0usize),
        VarlenAttentionLayout::HeadSeqDim => (0usize, 1usize),
    };
    let hq0 = q[0].dims()[h_ax];
    let hk0 = k[0].dims()[h_ax];
    let d0 = q[0].dims()[2];
    let dv0 = v[0].dims()[2];
    if d0 == 0 {
        return false;
    }

    for ((qi, ki), vi) in q.iter().zip(k).zip(v) {
        let (qd, kd, vd) = (qi.dims(), ki.dims(), vi.dims());
        if qd[h_ax] != hq0 || kd[h_ax] != hk0 || vd[h_ax] != hk0 {
            return false;
        }
        if kd[t_ax] != vd[t_ax] {
            return false;
        }
        if qd[2] != d0 || kd[2] != d0 || vd[2] != dv0 {
            return false;
        }
        if enable_gqa {
            if hk0 == 0 || !hq0.is_multiple_of(hk0) {
                return false;
            }
        } else if hq0 != hk0 {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use fire_backend::SdpaOpts;
    use fire_tensor::{gradcheck, GradcheckConfig, Tensor};
    use fire_types::{DType, Device, FireError, FireResult};

    use super::{
        nested_scaled_dot_product_attention, nested_tensor, varlen_sdpa_seqs,
        varlen_sdpa_seqs_with_layout, NestedTensor, VarlenAttentionLayout,
    };

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn nested_tensor_packing_unbind_padded_roundtrip_and_gradcheck() -> FireResult<()> {
        let s0 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let s1 = Tensor::from_f64(&[5.0, 6.0], &[1, 2], Device::Cpu)?;
        let s2 = Tensor::from_f64(&[7.0, 8.0, 9.0, 10.0, 11.0, 12.0], &[3, 2], Device::Cpu)?;

        let nt = nested_tensor(&[s0.clone(), s1.clone(), s2.clone()])?;
        assert_eq!(nt.len(), 3);
        assert_eq!(nt.lengths(), &[2, 1, 3]);
        assert_eq!(nt.offsets(), &[0, 2, 3, 6]);
        assert_eq!(nt.tail_shape().dims(), &[2]);
        assert_eq!(nt.values().dims(), &[6, 2]);
        assert_eq!(nt.dtype(), DType::F64);
        assert_eq!(nt.device(), Device::Cpu);

        // Zero-copy unbind views share backing storage with packed values.
        let unbound = nt.unbind()?;
        assert_eq!(unbound.len(), 3);
        for (u, orig) in unbound.iter().zip([&s0, &s1, &s2]) {
            assert!(u.is_view());
            assert_eq!(u.storage_id(), nt.values().storage_id());
            assert_eq!(u.shape(), orig.shape());
            assert_eq!(u.to_f64_vec()?, orig.to_f64_vec()?);
        }

        // Default to_padded_tensor: [3, 3, 2] padded with -1.0
        let padded = nt.to_padded_tensor(-1.0, None)?;
        assert_eq!(padded.dims(), &[3, 3, 2]);
        assert_eq!(
            padded.to_f64_vec()?,
            vec![
                1.0, 2.0, 3.0, 4.0, -1.0, -1.0, //
                5.0, 6.0, -1.0, -1.0, -1.0, -1.0, //
                7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ]
        );

        // Explicit output_size larger in seq & tail dims: [4, 4, 3]
        let padded_big = nt.to_padded_tensor(0.0, Some(&[4, 4, 3]))?;
        assert_eq!(padded_big.dims(), &[4, 4, 3]);
        assert_eq!(
            padded_big.select(0, 0)?.select(0, 1)?.to_f64_vec()?,
            vec![3.0, 4.0, 0.0]
        );
        assert_eq!(
            padded_big
                .select(0, 3)?
                .sum_dims(&[], false)?
                .to_f64_vec()?,
            vec![0.0]
        );

        // Round-trip from_padded_tensor
        let recovered = NestedTensor::from_padded_tensor(&padded, &[2, 1, 3])?;
        assert_eq!(recovered.lengths(), &[2, 1, 3]);
        assert_eq!(recovered.values().to_f64_vec()?, nt.values().to_f64_vec()?);

        // F64 gradcheck for to_padded_tensor (including oversized output_size) wrt packed values
        let packed_leaf = nt.values().detach().with_requires_grad(true);
        gradcheck(
            |inputs| {
                let n = NestedTensor::from_packed(inputs[0].clone(), vec![2, 1, 3])?;
                n.to_padded_tensor(-2.5, Some(&[4, 4, 3]))
            },
            &[&packed_leaf],
            GradcheckConfig::default(),
        )?;

        // F64 gradcheck for from_padded_tensor wrt dense padded input (pad positions get 0 grad!)
        let padded_leaf = padded.detach().with_requires_grad(true);
        gradcheck(
            |inputs| {
                let n = NestedTensor::from_padded_tensor(&inputs[0], &[2, 1, 3])?;
                Ok(n.values().clone())
            },
            &[&padded_leaf],
            GradcheckConfig::default(),
        )?;

        // Validation errors
        let bad_tail = Tensor::zeros(&[2, 3], DType::F64, Device::Cpu)?;
        assert!(matches!(
            nested_tensor(&[s0, bad_tail]),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            nt.to_padded_tensor(0.0, Some(&[3, 2, 2])),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            NestedTensor::from_padded_tensor(&padded, &[2, 4, 3]),
            Err(FireError::InvalidArgument(_))
        ));

        Ok(())
    }

    #[test]
    fn nested_jagged_ops_match_per_sequence_reference_and_backprop() -> FireResult<()> {
        let a0 = Tensor::from_f64(&[-1.0, 0.5, 2.0, -0.5, 1.5, -2.0], &[2, 3], Device::Cpu)?;
        let a1 = Tensor::from_f64(&[0.25, -1.25, 0.75], &[1, 3], Device::Cpu)?;
        let b0 = Tensor::from_f64(&[0.5, -0.5, 1.0, 2.0, -1.0, 0.5], &[2, 3], Device::Cpu)?;
        let b1 = Tensor::from_f64(&[-0.25, 0.75, 1.25], &[1, 3], Device::Cpu)?;

        let na = nested_tensor(&[a0.clone(), a1.clone()])?;
        let nb = nested_tensor(&[b0.clone(), b1.clone()])?;

        let lin_w = Tensor::from_f64(&[0.4, -0.2, 0.7, -0.5, 0.3, 0.8], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let lin_b = Tensor::from_f64(&[0.1, -0.3], &[2], Device::Cpu)?.with_requires_grad(true);
        let norm_w = Tensor::from_f64(&[1.1, 0.9], &[2], Device::Cpu)?.with_requires_grad(true);
        let norm_b = Tensor::from_f64(&[0.05, -0.05], &[2], Device::Cpu)?.with_requires_grad(true);

        // Chained jagged ops: relu + silu + gelu + add_nested + linear + rms_norm + layer_norm
        let out_nested = na
            .add_nested(&nb)?
            .relu()?
            .gelu()?
            .silu()?
            .linear(&lin_w, Some(&lin_b))?
            .rms_norm(&norm_w, 1e-5)?
            .layer_norm(&norm_w, &norm_b, 1e-5)?;

        let run_seq = |a: &Tensor, b: &Tensor| -> FireResult<Tensor> {
            a.add(b)?
                .relu()?
                .gelu()?
                .silu()?
                .matmul(&lin_w.t()?)?
                .add(&lin_b)?
                .rms_norm(&norm_w, 1e-5)?
                .layer_norm(&norm_w, &norm_b, 1e-5)
        };
        let ref0 = run_seq(&a0, &b0)?;
        let ref1 = run_seq(&a1, &b1)?;
        let out_seqs = out_nested.unbind()?;
        assert_close_f64(
            "jagged_seq0",
            &out_seqs[0].to_f64_vec()?,
            &ref0.to_f64_vec()?,
            1e-12,
        );
        assert_close_f64(
            "jagged_seq1",
            &out_seqs[1].to_f64_vec()?,
            &ref1.to_f64_vec()?,
            1e-12,
        );

        // Full gradcheck wrt packed values and linear weight
        let va = na.values().detach().with_requires_grad(true);
        let vb = nb.values().detach().with_requires_grad(true);
        gradcheck(
            |inputs| {
                let x = NestedTensor::from_packed(inputs[0].clone(), vec![2, 1])?;
                let y = NestedTensor::from_packed(inputs[1].clone(), vec![2, 1])?;
                let z = x
                    .add_nested(&y)?
                    .silu()?
                    .linear(&inputs[2], Some(&lin_b.detach()))?
                    .rms_norm(&norm_w.detach(), 1e-5)?;
                Ok(z.values().clone())
            },
            &[&va, &vb, &lin_w],
            GradcheckConfig::default(),
        )?;

        Ok(())
    }

    #[test]
    fn varlen_sdpa_nested_and_seqs_forward_backward_parity() -> FireResult<()> {
        // Variable sequence lengths [2, 4, 1], Hq=4, Hkv=2 (GQA), D=4, causal + custom scale!
        let make_seq = |t: usize, h: usize, d: usize, seed: f64| -> FireResult<Tensor> {
            let f32_t = Tensor::deterministic_sin(&[t, h, d], seed, 0.7, Device::Cpu)?;
            f32_t.to_dtype(DType::F64)
        };

        let lengths = [2usize, 4, 1];
        let q_list: Vec<Tensor> = lengths
            .iter()
            .enumerate()
            .map(|(i, &t)| make_seq(t, 4, 4, 10.0 + i as f64 * 3.1))
            .collect::<FireResult<_>>()?;
        let k_list: Vec<Tensor> = lengths
            .iter()
            .enumerate()
            .map(|(i, &t)| make_seq(t, 2, 4, 25.0 + i as f64 * 4.3))
            .collect::<FireResult<_>>()?;
        let v_list: Vec<Tensor> = lengths
            .iter()
            .enumerate()
            .map(|(i, &t)| make_seq(t, 2, 4, 41.0 + i as f64 * 2.7))
            .collect::<FireResult<_>>()?;

        let q_nt_raw = nested_tensor(&q_list)?;
        let k_nt_raw = nested_tensor(&k_list)?;
        let v_nt_raw = nested_tensor(&v_list)?;

        let q_packed = q_nt_raw.values().detach().with_requires_grad(true);
        let k_packed = k_nt_raw.values().detach().with_requires_grad(true);
        let v_packed = v_nt_raw.values().detach().with_requires_grad(true);

        let q_nt = NestedTensor::from_packed(q_packed.clone(), lengths.to_vec())?;
        let k_nt = NestedTensor::from_packed(k_packed.clone(), lengths.to_vec())?;
        let v_nt = NestedTensor::from_packed(v_packed.clone(), lengths.to_vec())?;

        let custom_scale = Some(0.35f32);
        let out_nt =
            nested_scaled_dot_product_attention(&q_nt, &k_nt, &v_nt, true, custom_scale, true)?;
        assert_eq!(out_nt.lengths(), &lengths);
        assert_eq!(out_nt.tail_shape().dims(), &[4, 4]);

        // Compare forward AND backward against independent per-sequence 4D Tensor::sdpa_ext!
        let opts = SdpaOpts {
            is_causal: true,
            enable_gqa: true,
            window_size: None,
            scale: custom_scale,
        };
        let proj_w = Tensor::deterministic_sin(out_nt.values().dims(), 99.0, 1.0, Device::Cpu)?
            .to_dtype(DType::F64)?;
        out_nt
            .values()
            .mul(&proj_w)?
            .sum_dims(&[], false)?
            .backward()?;

        let got_dq = q_packed
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad_q".into()))?
            .to_f64_vec()?;
        let got_dk = k_packed
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad_k".into()))?
            .to_f64_vec()?;
        let got_dv = v_packed
            .grad()
            .ok_or_else(|| FireError::BackendError("missing grad_v".into()))?
            .to_f64_vec()?;

        let out_unbound = out_nt.unbind()?;
        let proj_nt = NestedTensor::from_packed(proj_w, lengths.to_vec())?;
        let proj_unbound = proj_nt.unbind()?;

        let mut exp_dq = Vec::new();
        let mut exp_dk = Vec::new();
        let mut exp_dv = Vec::new();

        for i in 0..lengths.len() {
            let qi = q_list[i].detach().with_requires_grad(true);
            let ki = k_list[i].detach().with_requires_grad(true);
            let vi = v_list[i].detach().with_requires_grad(true);

            let o4 = qi.transpose(0, 1)?.unsqueeze(0)?.sdpa_ext(
                &ki.transpose(0, 1)?.unsqueeze(0)?,
                &vi.transpose(0, 1)?.unsqueeze(0)?,
                opts,
            )?;
            let o3 = o4.squeeze_dim(0)?.transpose(0, 1)?;
            assert_close_f64(
                &format!("varlen_fwd[{i}]"),
                &out_unbound[i].to_f64_vec()?,
                &o3.to_f64_vec()?,
                1e-12,
            );
            o3.mul(&proj_unbound[i])?.sum_dims(&[], false)?.backward()?;
            exp_dq.extend(
                qi.grad()
                    .ok_or_else(|| FireError::BackendError("missing ref dq".into()))?
                    .to_f64_vec()?,
            );
            exp_dk.extend(
                ki.grad()
                    .ok_or_else(|| FireError::BackendError("missing ref dk".into()))?
                    .to_f64_vec()?,
            );
            exp_dv.extend(
                vi.grad()
                    .ok_or_else(|| FireError::BackendError("missing ref dv".into()))?
                    .to_f64_vec()?,
            );
        }

        assert_close_f64("varlen_dq", &got_dq, &exp_dq, 1e-12);
        assert_close_f64("varlen_dk", &got_dk, &exp_dk, 1e-12);
        assert_close_f64("varlen_dv", &got_dv, &exp_dv, 1e-12);

        // Also test varlen_sdpa_seqs auto-detecting [H, T_i, D] layout and backpropagating to each leaf!
        let q_htd: Vec<Tensor> = q_list
            .iter()
            .map(|t| Ok(t.transpose(0, 1)?.contiguous()?.with_requires_grad(true)))
            .collect::<FireResult<_>>()?;
        let k_htd: Vec<Tensor> = k_list
            .iter()
            .map(|t| Ok(t.transpose(0, 1)?.contiguous()?.with_requires_grad(true)))
            .collect::<FireResult<_>>()?;
        let v_htd: Vec<Tensor> = v_list
            .iter()
            .map(|t| Ok(t.transpose(0, 1)?.contiguous()?.with_requires_grad(true)))
            .collect::<FireResult<_>>()?;

        let outs_htd = varlen_sdpa_seqs(&q_htd, &k_htd, &v_htd, true, custom_scale, true)?;
        let outs_explicit = varlen_sdpa_seqs_with_layout(
            &q_htd,
            &k_htd,
            &v_htd,
            true,
            custom_scale,
            true,
            VarlenAttentionLayout::HeadSeqDim,
        )?;
        let mut total_loss = Tensor::zeros(&[], DType::F64, Device::Cpu)?;
        for i in 0..lengths.len() {
            assert_eq!(outs_htd[i].dims(), &[4, lengths[i], 4]);
            assert_close_f64(
                &format!("htd_vs_nested[{i}]"),
                &outs_htd[i].transpose(0, 1)?.to_f64_vec()?,
                &out_unbound[i].to_f64_vec()?,
                1e-12,
            );
            assert_close_f64(
                &format!("htd_explicit[{i}]"),
                &outs_htd[i].to_f64_vec()?,
                &outs_explicit[i].to_f64_vec()?,
                1e-12,
            );
            let term = outs_htd[i]
                .mul(&proj_unbound[i].transpose(0, 1)?)?
                .sum_dims(&[], false)?;
            total_loss = total_loss.add(&term)?;
        }
        total_loss.backward()?;
        for i in 0..lengths.len() {
            assert!(q_htd[i].grad().is_some(), "missing grad for q_htd[{i}]");
            assert!(k_htd[i].grad().is_some(), "missing grad for k_htd[{i}]");
            assert!(v_htd[i].grad().is_some(), "missing grad for v_htd[{i}]");
        }

        // F64 gradcheck on nested_scaled_dot_product_attention (non-causal, smaller sizes for speed)
        let sq = Tensor::deterministic_sin(&[5, 2, 3], 3.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let sk = Tensor::deterministic_sin(&[5, 2, 3], 7.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let sv = Tensor::deterministic_sin(&[5, 2, 3], 11.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        gradcheck(
            |inputs| {
                let qn = NestedTensor::from_packed(inputs[0].clone(), vec![2, 3])?;
                let kn = NestedTensor::from_packed(inputs[1].clone(), vec![2, 3])?;
                let vn = NestedTensor::from_packed(inputs[2].clone(), vec![2, 3])?;
                let out = nested_scaled_dot_product_attention(&qn, &kn, &vn, false, None, false)?;
                Ok(out.values().clone())
            },
            &[&sq, &sk, &sv],
            GradcheckConfig::default(),
        )?;

        Ok(())
    }

    #[test]
    fn nested_zero_length_sequences_cross_attention_and_meta() -> FireResult<()> {
        // 1. Mixed zero-length sequence [2, 0, 3] through nested_tensor, to_padded, from_padded, SDPA.
        let s0 = Tensor::deterministic_sin(&[2, 2, 4], 1.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let s1 = Tensor::zeros(&[0, 2, 4], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let s2 = Tensor::deterministic_sin(&[3, 2, 4], 2.0, 0.5, Device::Cpu)?
            .to_dtype(DType::F64)?
            .with_requires_grad(true);
        let nt = nested_tensor(&[s0.clone(), s1.clone(), s2.clone()])?;
        assert_eq!(nt.lengths(), &[2, 0, 3]);
        assert_eq!(nt.offsets(), &[0, 2, 2, 5]);

        let padded = nt.to_padded_tensor(0.0, None)?;
        assert_eq!(padded.dims(), &[3, 3, 2, 4]);
        let roundtrip = NestedTensor::from_padded_tensor(&padded, &[2, 0, 3])?;
        assert_eq!(roundtrip.values().to_f64_vec()?, nt.values().to_f64_vec()?);

        // Cross-attention with distinct Q lengths [2, 0, 3] vs K/V lengths [4, 2, 1] and Dv != Dqk!
        let k_nt = nested_tensor(&[
            Tensor::deterministic_sin(&[4, 2, 4], 3.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?,
            Tensor::deterministic_sin(&[2, 2, 4], 4.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?,
            Tensor::deterministic_sin(&[1, 2, 4], 5.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?,
        ])?;
        let v_nt = nested_tensor(&[
            Tensor::deterministic_sin(&[4, 2, 6], 6.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?,
            Tensor::deterministic_sin(&[2, 2, 6], 7.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?,
            Tensor::deterministic_sin(&[1, 2, 6], 8.0, 0.5, Device::Cpu)?.to_dtype(DType::F64)?,
        ])?;
        let attn = nested_scaled_dot_product_attention(&nt, &k_nt, &v_nt, false, None, false)?;
        assert_eq!(attn.lengths(), &[2, 0, 3]);
        assert_eq!(attn.tail_shape().dims(), &[2, 6]);
        attn.values().sum_dims(&[], false)?.backward()?;
        assert!(s0.grad().is_some());
        assert!(s2.grad().is_some());

        // 2. Meta dry-run across nested ops + varlen SDPA.
        let mq = nested_tensor(&[
            Tensor::zeros(&[3, 2, 4], DType::F32, Device::Meta)?,
            Tensor::zeros(&[5, 2, 4], DType::F32, Device::Meta)?,
        ])?;
        let mpad = mq.to_padded_tensor(0.0, None)?;
        assert_eq!(mpad.dims(), &[2, 5, 2, 4]);
        assert_eq!(mpad.device(), Device::Meta);
        let mrec = NestedTensor::from_padded_tensor(&mpad, &[3, 5])?;
        let mw = Tensor::zeros(&[6, 4], DType::F32, Device::Meta)?;
        let mlin = mrec.linear(&mw, None)?;
        assert_eq!(mlin.values().dims(), &[8, 2, 6]);
        let mattn = nested_scaled_dot_product_attention(&mq, &mq, &mq, true, None, false)?;
        assert_eq!(mattn.values().dims(), &[8, 2, 4]);
        assert_eq!(mattn.device(), Device::Meta);

        // 3. Integer (I32) token-ID NestedTensor padding & unpadding round-trip.
        let tok0 = Tensor::from_i32(&[10, 20, 30], &[3], Device::Cpu)?;
        let tok1 = Tensor::from_i32(&[40], &[1], Device::Cpu)?;
        let tok_nt = nested_tensor(&[tok0, tok1])?;
        let tok_pad = tok_nt.to_padded_tensor(-100.0, None)?;
        assert_eq!(tok_pad.dtype(), DType::I32);
        assert_eq!(tok_pad.dims(), &[2, 3]);
        assert_eq!(tok_pad.to_i32_vec()?, vec![10, 20, 30, 40, -100, -100]);
        let tok_rec = NestedTensor::from_padded_tensor(&tok_pad, &[3, 1])?;
        assert_eq!(tok_rec.values().to_i32_vec()?, vec![10, 20, 30, 40]);
        Ok(())
    }
}
