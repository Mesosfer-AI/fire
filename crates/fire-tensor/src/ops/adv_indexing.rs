//! Differentiable scatter, `take_along_dim`, `index_add`/`index_copy`/`index_fill`,
//! and multi-tensor advanced indexing (`adv_index`, `adv_index_put`) operations
//! matching PyTorch 2.14.1 forward and backward semantics.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor};
use crate::ops::indexing::{attach_if_grad, pad_prefix_zeros, validate_index_dtype};
use crate::ops::{scalar_const_f64_like, validate_same_device, validate_same_dtype};
use crate::tensor::{checked_byte_len, Tensor};

/// Gathers gradients along `dim` using an index tensor already validated to be non-negative
/// and within `0..grad_out.dims()[dim]` during the forward pass, avoiding CPU fallback on iGPU.
pub(crate) fn gather_validated_for_backward(
    grad_out: &Tensor,
    dim: usize,
    index: &Tensor,
) -> FireResult<Tensor> {
    if grad_out.rank() == 0 {
        return grad_out.clone_tensor();
    }
    let mut narrowed = grad_out.clone();
    for (k, (&id, &gd)) in index.dims().iter().zip(grad_out.dims()).enumerate() {
        if k != dim && id < gd {
            narrowed = narrowed.narrow(k as isize, 0, id)?;
        }
    }
    narrowed.take_along_dim(index, dim as isize)
}

/// Selects slices along `dim` for a 0-D or 1-D index tensor already validated during forward,
/// using `take_along_dim` for zero-fallback iGPU execution and higher-order autograd support.
fn index_select_validated(
    grad_out: &Tensor,
    dim: usize,
    index: &Tensor,
    target_shape: &Shape,
) -> FireResult<Tensor> {
    if grad_out.rank() == 0 {
        return if target_shape.rank() == 0 {
            grad_out.clone_tensor()
        } else {
            grad_out
                .unsqueeze(0)?
                .expand(target_shape.dims())?
                .clone_tensor()
        };
    }
    let mut idx_shape = vec![1usize; grad_out.rank()];
    idx_shape[dim] = index.numel();
    let idx_view = no_grad(|| index.reshape(&idx_shape))?;
    grad_out.take_along_dim(&idx_view, dim as isize)
}

/// Wraps negative indices in `[-dim_size, dim_size)` to `[0, dim_size)` for `scatter_add`,
/// executing purely on-device with zero CPU fallback on `Device::Igpu` when `dim_size <= 2^24`.
fn normalize_take_indices_for_scatter(indices: &Tensor, dim_size: usize) -> FireResult<Tensor> {
    let dev = indices.device();
    if dev == Device::Meta || indices.numel() == 0 || dim_size == 0 {
        return Ok(indices.clone());
    }
    if dev == Device::Igpu && dim_size <= 16_777_216 && indices.rank() <= 8 {
        return no_grad(|| -> FireResult<Tensor> {
            let idx_f = indices.to_dtype(DType::F32)?;
            let neg = idx_f.lt_scalar(0.0)?;
            let dim_t = Tensor::full(&[], dim_size as f32, dev)?;
            let shifted = idx_f.add(&dim_t)?;
            let norm_f = Tensor::where_cond(&neg, &shifted, &idx_f)?;
            norm_f.to_dtype(DType::I32)
        });
    }
    crate::record_host_fallback(dev);
    let raw = decode_index_tensor_i64(indices, "take_along_dim")?;
    let lim = dim_size as i128;
    if dim_size <= i32::MAX as usize {
        let mut norm = Vec::with_capacity(raw.len());
        for v in raw {
            let r = i128::from(v);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "take_along_dim: index {v} out of bounds for size {dim_size}"
                )));
            }
            norm.push(n as i32);
        }
        Tensor::from_i32(&norm, indices.dims(), dev)
    } else {
        let mut norm = Vec::with_capacity(raw.len());
        for v in raw {
            let r = i128::from(v);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "take_along_dim: index {v} out of bounds for size {dim_size}"
                )));
            }
            norm.push(n as i64);
        }
        Tensor::from_i64(&norm, indices.dims(), dev)
    }
}

fn validate_scatter_shapes(
    op: &str,
    dst: &Tensor,
    dim: isize,
    index: &Tensor,
    src: Option<&Tensor>,
) -> FireResult<usize> {
    validate_same_device(op, dst, index)?;
    validate_index_dtype(op, index)?;
    if let Some(s) = src {
        validate_same_device(op, dst, s)?;
        validate_same_dtype(op, dst, s)?;
    }
    let d_opt = dst.shape().resolve_dim_or_scalar(dim)?;
    if index.rank() != dst.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} != input rank {}",
            index.rank(),
            dst.rank()
        )));
    }
    if let Some(s) = src {
        if s.rank() != dst.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} != input rank {}",
                s.rank(),
                dst.rank()
            )));
        }
    }
    let Some(d) = d_opt else {
        return Ok(0);
    };
    for (k, (&id, &sd)) in index.dims().iter().zip(dst.dims()).enumerate() {
        if k != d && id > sd {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {k}",
                index.shape(),
                dst.shape()
            )));
        }
    }
    if let Some(s) = src {
        for (k, (&id, &src_d)) in index.dims().iter().zip(s.dims()).enumerate() {
            if id > src_d {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {k}",
                    index.shape(),
                    s.shape()
                )));
            }
        }
    }
    Ok(d)
}

fn validate_index_1d_source(
    op: &str,
    dst: &Tensor,
    dim: isize,
    index: &Tensor,
    source: &Tensor,
) -> FireResult<usize> {
    validate_same_device(op, dst, index)?;
    validate_same_device(op, dst, source)?;
    validate_same_dtype(op, dst, source)?;
    validate_index_dtype(op, index)?;
    let d_opt = dst.shape().resolve_dim_or_scalar(dim)?;
    if index.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape()
        )));
    }
    let idx_len = index.numel();
    let Some(d) = d_opt else {
        if source.rank() > 1 || source.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index len {idx_len}",
                source.shape()
            )));
        }
        return Ok(0);
    };
    if source.rank() != dst.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} != input rank {}",
            source.rank(),
            dst.rank()
        )));
    }
    for k in 0..dst.rank() {
        let expected = if k == d { idx_len } else { dst.dims()[k] };
        if source.dims()[k] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} expected size {expected} at dim {k} for self {}",
                source.shape(),
                dst.shape()
            )));
        }
    }
    Ok(d)
}

fn decode_index_tensor_i64(t: &Tensor, op: &str) -> FireResult<Vec<i64>> {
    match t.dtype() {
        DType::I32 => Ok(t.to_i32_vec()?.into_iter().map(i64::from).collect()),
        DType::I64 => t.to_i64_vec(),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: expected I32 or I64 index tensor, got {other}"
        ))),
    }
}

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

struct ScatterBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for ScatterBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        let g_self = if dst.requires_grad() {
            if idx.numel() == 0 {
                Some(grad_out.clone())
            } else {
                Some(grad_out.scatter_scalar(self.dim as isize, idx, 0.0)?)
            }
        } else {
            None
        };
        let g_src = if src.requires_grad() {
            if idx.numel() == 0 {
                Some(Tensor::zeros(
                    src.dims(),
                    grad_out.dtype(),
                    grad_out.device(),
                )?)
            } else {
                let gath = gather_validated_for_backward(grad_out, self.dim, idx)?;
                Some(if gath.shape() == src.shape() {
                    gath
                } else {
                    pad_prefix_zeros(&gath, src.shape())?
                })
            }
        } else {
            None
        };
        Ok(vec![g_self, g_src])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct ScatterScalarBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for ScatterScalarBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, _)| vec![dst.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        if idx.numel() == 0 {
            return Ok(vec![Some(grad_out.clone())]);
        }
        Ok(vec![Some(grad_out.scatter_scalar(
            self.dim as isize,
            idx,
            0.0,
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct TakeAlongDimBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
    out_shape: Shape,
}

impl GradNode for TakeAlongDimBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        if x.rank() == 0 {
            return Ok(vec![Some(grad_out.clone())]);
        }
        if x.numel() == 0 || self.out_shape.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(
                x.dims(),
                grad_out.dtype(),
                grad_out.device(),
            )?)]);
        }
        let norm_idx = normalize_take_indices_for_scatter(idx, x.dims()[self.dim])?;
        let idx_expanded = no_grad(|| norm_idx.expand(self.out_shape.dims()))?;
        let mut bcast_self_dims = self.out_shape.dims().to_vec();
        bcast_self_dims[self.dim] = x.dims()[self.dim];
        let zeros = Tensor::zeros(&bcast_self_dims, grad_out.dtype(), grad_out.device())?;
        let scattered = zeros.scatter_add(self.dim as isize, &idx_expanded, grad_out)?;
        let grad_x = reduce_grad_to_shape(&scattered, x.shape())?;
        Ok(vec![Some(grad_x)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct IndexAddBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor)>,
    dim: usize,
    alpha: f64,
}

impl GradNode for IndexAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        let g_self = dst.requires_grad().then(|| grad_out.clone());
        let g_source = if src.requires_grad() {
            let selected = index_select_validated(grad_out, self.dim, idx, src.shape())?;
            let scaled = if self.alpha == 1.0 {
                selected
            } else {
                let scale = scalar_const_f64_like(self.alpha, &selected)?;
                selected.mul(&scale)?
            };
            Some(scaled)
        } else {
            None
        };
        Ok(vec![g_self, g_source])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct IndexCopyBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for IndexCopyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        let g_self = if dst.requires_grad() {
            Some(grad_out.index_fill(self.dim as isize, idx, 0.0)?)
        } else {
            None
        };
        let g_source = if src.requires_grad() {
            Some(index_select_validated(
                grad_out,
                self.dim,
                idx,
                src.shape(),
            )?)
        } else {
            None
        };
        Ok(vec![g_self, g_source])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct IndexFillBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    dim: usize,
}

impl GradNode for IndexFillBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(dst, _)| vec![dst.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_out: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (_, saved_idx) = self.state.get()?;
        let idx = saved_idx.check_and_get()?;
        Ok(vec![Some(grad_out.index_fill(
            self.dim as isize,
            idx,
            0.0,
        )?)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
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
    /// Out-of-place scatter writing elements from `src` into a copy of `self` along `dim`
    /// at positions given by `index`, matching `torch.scatter(self, dim, index, src)`.
    pub fn scatter(&self, dim: isize, index: &Tensor, src: &Tensor) -> FireResult<Tensor> {
        let d = validate_scatter_shapes("scatter", self, dim, index, Some(src))?;
        let buf = Tensor::with_three_views(self, index, src, |vx, vi, vs| {
            fire_backend::run_scatter(vx, d, vi, vs)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad() || src.requires_grad(), || {
            Ok(ScatterBackward {
                state: SavedSlot::new((self.clone(), src.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

    /// Out-of-place scatter filling scalar `value` into a copy of `self` along `dim`
    /// at positions given by `index`, matching `torch.scatter(self, dim, index, value)`.
    pub fn scatter_scalar(&self, dim: isize, index: &Tensor, value: f64) -> FireResult<Tensor> {
        let d = validate_scatter_shapes("scatter_scalar", self, dim, index, None)?;
        let buf = Tensor::with_two_views(self, index, |vx, vi| {
            fire_backend::run_scatter_scalar(vx, d, vi, value)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(ScatterScalarBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

    /// Gathers values along `dim` with negative index normalization and broadcasting across
    /// all non-`dim` axes, matching `torch.take_along_dim(self, indices, dim)`.
    pub fn take_along_dim(&self, indices: &Tensor, dim: isize) -> FireResult<Tensor> {
        validate_same_device("take_along_dim", self, indices)?;
        validate_index_dtype("take_along_dim", indices)?;
        let d_opt = self.shape().resolve_dim_or_scalar(dim)?;
        if indices.rank() != self.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "take_along_dim: input rank {} must match indices rank {}",
                self.rank(),
                indices.rank()
            )));
        }
        let (d, out_shape) = if let Some(d) = d_opt {
            let mut out_dims = Vec::with_capacity(self.rank());
            for k in 0..self.rank() {
                if k == d {
                    out_dims.push(indices.dims()[k]);
                } else {
                    let xd = self.dims()[k];
                    let id = indices.dims()[k];
                    if xd == id {
                        out_dims.push(xd);
                    } else if xd == 1 {
                        out_dims.push(id);
                    } else if id == 1 {
                        out_dims.push(xd);
                    } else {
                        return Err(FireError::ShapeMismatch(format!(
                            "take_along_dim: cannot broadcast non-dim axis {k} ({xd} vs {id}) for shapes {} and {}",
                            self.shape(),
                            indices.shape()
                        )));
                    }
                }
            }
            (d, Shape::try_new(&out_dims)?)
        } else {
            (0, Shape::scalar())
        };

        let buf = Tensor::with_two_views(self, indices, |vx, vi| {
            fire_backend::run_take_along_dim(vx, vi, d)
        })?;
        let raw = Tensor::from_storage_buffer(buf, out_shape.clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(TakeAlongDimBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(indices)?)),
                dim: d,
                out_shape,
            })
        })
    }

    /// Out-of-place scaled accumulation `out[index] += alpha * source` along `dim`,
    /// matching `torch.index_add(self, dim, index, source, alpha=alpha)`.
    pub fn index_add(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        alpha: f64,
    ) -> FireResult<Tensor> {
        let d = validate_index_1d_source("index_add", self, dim, index, source)?;
        let buf = Tensor::with_three_views(self, index, source, |vx, vi, vs| {
            fire_backend::run_index_add(vx, d, vi, vs, alpha)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad() || source.requires_grad(), || {
            Ok(IndexAddBackward {
                state: SavedSlot::new((self.clone(), source.clone(), SavedTensor::save(index)?)),
                dim: d,
                alpha,
            })
        })
    }

    /// Out-of-place slice copy `out[index] = source` along `dim`,
    /// matching `torch.index_copy(self, dim, index, source)`.
    pub fn index_copy(&self, dim: isize, index: &Tensor, source: &Tensor) -> FireResult<Tensor> {
        let d = validate_index_1d_source("index_copy", self, dim, index, source)?;
        let buf = Tensor::with_three_views(self, index, source, |vx, vi, vs| {
            fire_backend::run_index_copy(vx, d, vi, vs)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad() || source.requires_grad(), || {
            Ok(IndexCopyBackward {
                state: SavedSlot::new((self.clone(), source.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

    /// Out-of-place slice fill `out[index] = value` along `dim`,
    /// matching `torch.index_fill(self, dim, index, value)`.
    pub fn index_fill(&self, dim: isize, index: &Tensor, value: f64) -> FireResult<Tensor> {
        validate_same_device("index_fill", self, index)?;
        validate_index_dtype("index_fill", index)?;
        let d_opt = self.shape().resolve_dim_or_scalar(dim)?;
        if index.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_fill: index must be 0-D or 1-D, got {}",
                index.shape()
            )));
        }
        let d = d_opt.unwrap_or(0);
        let buf = Tensor::with_two_views(self, index, |vx, vi| {
            fire_backend::run_index_fill(vx, d, vi, value)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), self.dtype());
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(IndexFillBackward {
                state: SavedSlot::new((self.clone(), SavedTensor::save(index)?)),
                dim: d,
            })
        })
    }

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

#[cfg(test)]
mod tests {
    use fire_types::{DType, Device, FireError, FireResult};

    use crate::{no_grad, Tensor};

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "mismatch at {i}: actual={a}, expected={e}"
            );
        }
    }

    fn weighted_loss(t: &Tensor) -> FireResult<Tensor> {
        let w: Vec<f32> = (0..t.numel())
            .map(|i| (((i + 1) as f64) * 0.37 + 77.0 * 1.13).sin() as f32)
            .collect();
        let wt = Tensor::from_f32(&w, t.dims(), t.device())?;
        t.mul(&wt)?.sum_dims(&[], false)
    }

    #[test]
    fn scatter_and_scatter_scalar_forward_backward_and_oob() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[2, 0, 1, 2], &[2, 2], Device::Cpu)?;
        let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);

        let y = x.scatter(1, &idx, &src)?;
        assert_eq!(y.to_f32_vec()?, vec![20.0, 2.0, 10.0, 4.0, 30.0, 40.0]);
        let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        y.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            &x.grad().unwrap().to_f32_vec()?,
            &[0.0, 2.0, 0.0, 4.0, 0.0, 0.0],
            1e-5,
        );
        assert_close(
            &src.grad().unwrap().to_f32_vec()?,
            &[3.0, 1.0, 5.0, 6.0],
            1e-5,
        );

        let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let y2 = x2.scatter_scalar(1, &idx, -5.0)?;
        assert_eq!(y2.to_f32_vec()?, vec![-5.0, 2.0, -5.0, 4.0, -5.0, -5.0]);
        y2.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            &x2.grad().unwrap().to_f32_vec()?,
            &[0.0, 2.0, 0.0, 4.0, 0.0, 0.0],
            1e-5,
        );

        let bad_idx = Tensor::from_i32(&[0, 5], &[2, 1], Device::Cpu)?;
        let bad_src = Tensor::from_f32(&[1.0, 2.0], &[2, 1], Device::Cpu)?;
        assert!(matches!(
            x.scatter(1, &bad_idx, &bad_src),
            Err(FireError::OutOfBounds(_))
        ));
        Ok(())
    }

    #[test]
    fn take_along_dim_negative_and_broadcast_backward() -> FireResult<()> {
        // Broadcast along non-dim axis 0 ([1, 4] x [2, 3]) with negative indices and duplicates.
        let x = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[1, 4], Device::Cpu)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[-1, 0, -1, 1, 2, -4], &[2, 3], Device::Cpu)?;
        let y = x.take_along_dim(&idx, 1)?;
        assert_eq!(y.dims(), &[2, 3]);
        assert_eq!(y.to_f32_vec()?, vec![40.0, 10.0, 40.0, 20.0, 30.0, 10.0]);
        let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        y.mul(&w)?.sum_dims(&[], false)?.backward()?;
        // col 0 gets w[0,1]+w[1,2] = 2+6 = 8; col 1 gets 4; col 2 gets 5; col 3 gets 1+3 = 4
        assert_close(
            &x.grad().unwrap().to_f32_vec()?,
            &[8.0, 4.0, 5.0, 4.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn index_add_copy_fill_forward_and_backward() -> FireResult<()> {
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[0, 2, 0], &[3], Device::Cpu)?;
        let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y = x.index_add(0, &idx, &src, 0.5)?;
        assert_close(&y.to_f32_vec()?, &[31.0, 42.0, 3.0, 4.0, 20.0, 26.0], 1e-5);
        let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?;
        y.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            &x.grad().unwrap().to_f32_vec()?,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            1e-5,
        );
        assert_close(
            &src.grad().unwrap().to_f32_vec()?,
            &[0.5, 1.0, 2.5, 3.0, 0.5, 1.0],
            1e-5,
        );

        let x_c = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let idx_c = Tensor::from_i32(&[2, 0], &[2], Device::Cpu)?;
        let src_c = Tensor::from_f32(&[7.0, 8.0, 9.0, 10.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y_c = x_c.index_copy(0, &idx_c, &src_c)?;
        assert_close(&y_c.to_f32_vec()?, &[9.0, 10.0, 3.0, 4.0, 7.0, 8.0], 1e-5);
        y_c.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            &x_c.grad().unwrap().to_f32_vec()?,
            &[0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
            1e-5,
        );
        assert_close(
            &src_c.grad().unwrap().to_f32_vec()?,
            &[5.0, 6.0, 1.0, 2.0],
            1e-5,
        );

        let x_f = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y_f = x_f.index_fill(0, &idx_c, -2.5)?;
        assert_close(
            &y_f.to_f32_vec()?,
            &[-2.5, -2.5, 3.0, 4.0, -2.5, -2.5],
            1e-5,
        );
        y_f.mul(&w)?.sum_dims(&[], false)?.backward()?;
        assert_close(
            &x_f.grad().unwrap().to_f32_vec()?,
            &[0.0, 0.0, 3.0, 4.0, 0.0, 0.0],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn adv_index_and_adv_index_put_bcast_duplicates_and_oob() -> FireResult<()> {
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let x = Tensor::from_f32(&data, &[3, 4, 2], Device::Cpu)?.with_requires_grad(true);
        let i0 = Tensor::from_i32(&[0, 2], &[2, 1], Device::Cpu)?;
        let i1 = Tensor::from_i32(&[1, 3, -1], &[1, 3], Device::Cpu)?;
        let y = x.adv_index(&[i0.clone(), i1.clone()])?;
        assert_eq!(y.dims(), &[2, 3, 2]);
        // (0,1)->[2,3], (0,3)->[6,7], (0,3)->[6,7], (2,1)->[18,19], (2,3)->[22,23], (2,3)->[22,23]
        assert_eq!(
            y.to_f32_vec()?,
            vec![2.0, 3.0, 6.0, 7.0, 6.0, 7.0, 18.0, 19.0, 22.0, 23.0, 22.0, 23.0]
        );
        y.sum_dims(&[], false)?.backward()?;
        let gx = x.grad().unwrap().to_f32_vec()?;
        // (0,1) hit once, (0,3) hit twice, (2,1) hit once, (2,3) hit twice
        assert_close(&gx[2..4], &[1.0, 1.0], 1e-5);
        assert_close(&gx[6..8], &[2.0, 2.0], 1e-5);
        assert_close(&gx[18..20], &[1.0, 1.0], 1e-5);
        assert_close(&gx[22..24], &[2.0, 2.0], 1e-5);

        // adv_index_put accumulate=true and accumulate=false with broadcast values
        let x_p = Tensor::zeros(&[3, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let pi0 = Tensor::from_i32(&[0, 2, 0, 1], &[4], Device::Cpu)?;
        let pi1 = Tensor::from_i32(&[1, 3, 1, 0], &[4], Device::Cpu)?;
        let vals =
            Tensor::from_f32(&[0.5, -1.0, 0.25, 2.0], &[4], Device::Cpu)?.with_requires_grad(true);
        let out_acc = x_p.adv_index_put(&[pi0.clone(), pi1.clone()], &vals, true)?;
        let expected_acc = vec![
            0.0, 0.75, 0.0, 0.0, // row 0: (0,1) = 0.5 + 0.25
            2.0, 0.0, 0.0, 0.0, // row 1: (1,0) = 2.0
            0.0, 0.0, 0.0, -1.0, // row 2: (2,3) = -1.0
        ];
        assert_close(&out_acc.to_f32_vec()?, &expected_acc, 1e-5);
        weighted_loss(&out_acc)?.backward()?;
        assert!(x_p.grad().is_some());
        assert!(vals.grad().is_some());

        let x_ow = Tensor::ones(&[3, 4], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let scalar_v = Tensor::from_f32(&[5.0], &[], Device::Cpu)?.with_requires_grad(true);
        let out_ow = x_ow.adv_index_put(&[pi0.clone(), pi1.clone()], &scalar_v, false)?;
        let ow_vec = out_ow.to_f32_vec()?;
        assert_eq!(ow_vec[1], 5.0);
        assert_eq!(ow_vec[4], 5.0);
        assert_eq!(ow_vec[11], 5.0);
        assert_eq!(ow_vec[0], 1.0);
        out_ow.sum_dims(&[], false)?.backward()?;
        let gx_ow = x_ow.grad().unwrap().to_f32_vec()?;
        assert_eq!(gx_ow[1], 0.0);
        assert_eq!(gx_ow[4], 0.0);
        assert_eq!(gx_ow[11], 0.0);
        assert_eq!(gx_ow[0], 1.0);
        // grad_values reduces [1, 1, 1, 1] -> scalar 4.0
        assert_close(&scalar_v.grad().unwrap().to_f32_vec()?, &[4.0], 1e-5);

        // OOB error check
        let oob = Tensor::from_i32(&[0, 3], &[2], Device::Cpu)?;
        assert!(matches!(
            x.adv_index(&[oob]),
            Err(FireError::OutOfBounds(_))
        ));
        Ok(())
    }

    #[test]
    fn inplace_variants_leaf_guard_and_version_bump() -> FireResult<()> {
        let leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let idx = Tensor::from_i32(&[0, 1], &[2, 1], Device::Cpu)?;
        let src = Tensor::from_f32(&[9.0, 8.0], &[2, 1], Device::Cpu)?;
        let end = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2], Device::Cpu)?;

        // Leaf-with-grad guard rejects in-place mutation when grad is enabled
        assert!(matches!(
            leaf.scatter_(1, &idx, &src),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf.scatter_scalar_(1, &idx, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf.scatter_add_(1, &idx, &src),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf.lerp_scalar_(&end, 0.5),
            Err(FireError::InvalidArgument(_))
        ));

        // Inside no_grad, in-place mutation succeeds and bumps storage version
        let v0 = leaf.storage_version();
        no_grad(|| leaf.lerp_scalar_(&end, 0.5))?;
        assert_eq!(leaf.storage_version(), v0 + 1);
        assert_close(&leaf.to_f32_vec()?, &[3.0, 4.0, 5.0, 6.0], 1e-5);

        let t = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let idx1 = Tensor::from_i32(&[1], &[1], Device::Cpu)?;
        let row = Tensor::from_f32(&[10.0, 20.0], &[1, 2], Device::Cpu)?;
        t.index_add_(0, &idx1, &row, 0.5)?;
        assert_close(&t.to_f32_vec()?, &[1.0, 2.0, 8.0, 14.0], 1e-5);
        t.index_copy_(0, &idx1, &row)?;
        assert_close(&t.to_f32_vec()?, &[1.0, 2.0, 10.0, 20.0], 1e-5);
        t.index_fill_(0, &idx1, -1.0)?;
        assert_close(&t.to_f32_vec()?, &[1.0, 2.0, -1.0, -1.0], 1e-5);

        let a0 = Tensor::from_i32(&[0, 1], &[2], Device::Cpu)?;
        let a1 = Tensor::from_i32(&[1, 0], &[2], Device::Cpu)?;
        let av = Tensor::from_f32(&[100.0, 200.0], &[2], Device::Cpu)?;
        t.adv_index_put_(&[a0, a1], &av, false)?;
        assert_close(&t.to_f32_vec()?, &[1.0, 100.0, 200.0, -1.0], 1e-5);

        let w = Tensor::from_f32(&[0.5, 0.25, 0.5, 0.0], &[2, 2], Device::Cpu)?;
        let target = Tensor::from_f32(&[11.0, 104.0, 210.0, 99.0], &[2, 2], Device::Cpu)?;
        t.lerp_tensor_(&target, &w)?;
        assert_close(&t.to_f32_vec()?, &[6.0, 101.0, 205.0, -1.0], 1e-5);
        Ok(())
    }

    #[test]
    fn igpu_zero_fallback_scatter_index_and_inplace() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let dev = Device::Igpu;
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[2, 0, 1, 2], &[2, 2], dev)?;
        let src =
            Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], dev)?.with_requires_grad(true);
        let w = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?;

        let fb_before = fire_backend::execution_stats().cpu_fallback_ops;
        let y = x.scatter(1, &idx, &src)?;
        y.mul(&w)?.sum_dims(&[], false)?.backward()?;

        let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let s2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
        let y2 = x2.scatter_add(1, &idx, &s2)?;
        y2.mul(&w)?.sum_dims(&[], false)?.backward()?;

        let idx1 = Tensor::from_i32(&[0, 1, 0], &[3], dev)?;
        let src1 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[3, 3], dev)?
            .with_requires_grad(true);
        let x3 = Tensor::ones(&[2, 3], DType::F32, dev)?.with_requires_grad(true);
        let y3 = x3.index_add(0, &idx1, &src1, 0.5)?;
        y3.mul(&w)?.sum_dims(&[], false)?.backward()?;

        let t = Tensor::ones(&[2, 3], DType::F32, dev)?;
        t.scatter_(1, &idx, &src)?;
        t.scatter_add_(1, &idx, &src)?;
        t.index_add_(0, &idx1, &src1, 0.5)?;
        t.index_fill_(0, &idx1, 2.0)?;
        let end = Tensor::full(&[2, 3], 6.0, dev)?;
        t.lerp_scalar_(&end, 0.5)?;

        let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "expected zero iGPU host fallbacks for scatter/index/inplace ops"
        );
        assert_close(&t.to_f32_vec()?, &[4.0; 6], 1e-4);
        Ok(())
    }

    #[test]
    fn inplace_rejects_leaf_view_non_leaf_and_inference_tensor() -> FireResult<()> {
        use crate::autograd::inference_mode;

        let leaf =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let leaf_view = leaf.narrow(0, 0, 1)?;
        let non_leaf = leaf.mul(&leaf)?;
        let end_view = Tensor::ones(&[1, 2], DType::F32, Device::Cpu)?;
        let end_full = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?;
        let idx_view = Tensor::from_i32(&[0], &[1, 1], Device::Cpu)?;
        let idx_full = Tensor::from_i32(&[0, 1], &[2, 1], Device::Cpu)?;

        // Leaf-view and non-leaf tensors requiring grad must be rejected while grad is enabled.
        assert!(matches!(
            leaf_view.lerp_scalar_(&end_view, 0.5),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            leaf_view.scatter_scalar_(1, &idx_view, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            non_leaf.lerp_scalar_(&end_full, 0.5),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            non_leaf.scatter_scalar_(1, &idx_full, 0.0),
            Err(FireError::InvalidArgument(_))
        ));

        // Inference tensor mutated outside inference_mode must be rejected.
        let inf_t = inference_mode(|| Tensor::ones(&[2, 2], DType::F32, Device::Cpu))?;
        assert!(matches!(
            inf_t.lerp_scalar_(&end_full, 0.5),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn empty_index_scatter_backward_and_shape_validation() -> FireResult<()> {
        use crate::autograd::grad_ext;

        // 1. Valid empty index [2, 0] on dst [2, 3], src [2, 2]: backward returns exact zeros for src.
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let src = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let empty_idx = Tensor::zeros(&[2, 0], DType::I32, Device::Cpu)?;

        let y = x.scatter(1, &empty_idx, &src)?;
        y.sum_dims(&[], false)?.backward()?;
        assert_close(&x.grad().expect("gx").to_f32_vec()?, &[1.0; 6], 1e-5);
        assert_close(&src.grad().expect("gsrc").to_f32_vec()?, &[0.0; 4], 1e-5);

        let x2 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let src2 = Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y2 = x2.scatter_add(1, &empty_idx, &src2)?;
        y2.sum_dims(&[], false)?.backward()?;
        assert_close(&x2.grad().expect("gx2").to_f32_vec()?, &[1.0; 6], 1e-5);
        assert_close(&src2.grad().expect("gsrc2").to_f32_vec()?, &[0.0; 4], 1e-5);

        let x3 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let y3 = x3.scatter_scalar(1, &empty_idx, 9.0)?;
        y3.sum_dims(&[], false)?.backward()?;
        assert_close(&x3.grad().expect("gx3").to_f32_vec()?, &[1.0; 6], 1e-5);

        // 2. Empty index with invalid non-dim size [0, 5] vs dst [2, 3] (dim=0) rejected consistently.
        let bad_empty_idx = Tensor::zeros(&[0, 5], DType::I32, Device::Cpu)?;
        assert!(matches!(
            x.scatter(0, &bad_empty_idx, &src),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x.scatter_scalar(0, &bad_empty_idx, 0.0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            x.scatter_add(0, &bad_empty_idx, &src),
            Err(FireError::ShapeMismatch(_))
        ));

        // 3. `pad_prefix_zeros` via native `pad` preserves `create_graph = true` when src > idx.
        let x4 = Tensor::zeros(&[2, 3], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let src4 =
            Tensor::from_f32(&[2.0, 3.0, 4.0, 5.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let idx4 = Tensor::from_i32(&[1], &[1, 1], Device::Cpu)?;
        // y4[0, 1] = src4[0, 0]^2 => d/d(src4)[0, 0] = 2*src4[0, 0] (padded into [2, 2])
        let y4 = x4.scatter_add(1, &idx4, &src4.mul(&src4)?)?;
        let g1 = grad_ext(
            &[y4.sum_dims(&[], false)?],
            std::slice::from_ref(&src4),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .expect("g1");
        assert!(g1.requires_grad());
        assert_close(&g1.to_f32_vec()?, &[4.0, 0.0, 0.0, 0.0], 1e-5);
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            &[src4],
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .expect("g2");
        assert_close(&g2.to_f32_vec()?, &[2.0, 0.0, 0.0, 0.0], 1e-5);
        Ok(())
    }
}
