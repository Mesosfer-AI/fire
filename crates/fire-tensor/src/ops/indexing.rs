//! Differentiable selection, masking, indexing, scatter-add, top-k, and sorting operations.

use std::cmp::Ordering;
use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::adv_indexing::gather_validated_for_backward;
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i64};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

pub(crate) fn validate_index_dtype(op: &str, idx: &Tensor) -> FireResult<()> {
    if !matches!(idx.dtype(), DType::I32 | DType::I64) {
        let msg = format!("{op}: expected I32/I64 index, got {}", idx.dtype());
        return Err(FireError::DTypeMismatch(msg));
    }
    Ok(())
}

pub(crate) fn validate_gather_index(
    op: &str,
    t: &Tensor,
    dim: isize,
    idx: &Tensor,
) -> FireResult<Option<usize>> {
    validate_same_device(op, t, idx)?;
    let d_opt = t.shape().resolve_dim_or_scalar(dim)?;
    if idx.rank() != t.rank() {
        let msg = format!("{op}: index rank {} != input rank {}", idx.rank(), t.rank());
        return Err(FireError::ShapeMismatch(msg));
    }
    validate_index_dtype(op, idx)?;
    let Some(d) = d_opt else {
        return Ok(None);
    };
    if idx
        .dims()
        .iter()
        .zip(t.dims())
        .enumerate()
        .any(|(k, (&i, &s))| k != d && i > s)
    {
        let msg = format!("{op}: index {} exceeds input {}", idx.shape(), t.shape());
        return Err(FireError::ShapeMismatch(msg));
    }
    Ok(Some(d))
}

/// Ascending float order matching PyTorch `sort`/`topk` (NaNs > `+Inf`, `-0.0 == +0.0`).
#[inline]
fn cmp_f64_asc(a: &f64, b: &f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(b).unwrap_or(Ordering::Equal),
    }
}

#[inline]
fn map_coords(
    mut flat: usize,
    dims: &[usize],
    strides: &[usize],
    rep: Option<(usize, usize)>,
) -> usize {
    let mut out = 0usize;
    for k in (0..dims.len()).rev() {
        let c = flat % dims[k];
        flat /= dims[k];
        out += rep.filter(|&(d, _)| d == k).map_or(c, |(_, v)| v) * strides[k];
    }
    out
}

fn write_masked(
    raw: &mut [u8],
    t: &Tensor,
    mask: &[bool],
    mst: &Strides,
    fill: &[u8],
) -> FireResult<()> {
    let (es, dense, st) = (fill.len(), t.is_dense_packed(), t.strides());
    for flat in 0..t.numel() {
        if mask[mst.offset_for_flat(t.shape(), 0, flat)] {
            let off = if dense {
                flat
            } else {
                st.offset_for_flat(t.shape(), t.storage_offset(), flat)
            };
            let (s, e) = off
                .checked_mul(es)
                .and_then(|s| s.checked_add(es).map(|e| (s, e)))
                .ok_or_else(|| FireError::OutOfBounds("masked_fill_ offset overflow".into()))?;
            raw.get_mut(s..e)
                .ok_or_else(|| FireError::OutOfBounds("masked_fill_ out of bounds".into()))?
                .copy_from_slice(fill);
        }
    }
    Ok(())
}

/// Embeds `src` into the prefix corner `[0..src.dims[k]]` of a zero-initialized tensor using
/// native `Tensor::pad` (zero iGPU CPU fallback and differentiable for `create_graph = true`).
pub(crate) fn pad_prefix_zeros(src: &Tensor, target: &Shape) -> FireResult<Tensor> {
    if src.shape() == target {
        return Ok(src.clone());
    }
    if src.numel() == 0 {
        return Tensor::zeros(target.dims(), src.dtype(), src.device());
    }
    let rank = target.rank();
    if src.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "pad_prefix_zeros: source rank {} != target rank {rank}",
            src.rank()
        )));
    }
    let mut pad_pairs = Vec::with_capacity(2 * rank);
    for d in (0..rank).rev() {
        let s_d = src.dims()[d];
        let t_d = target.dims()[d];
        if t_d < s_d {
            return Err(FireError::ShapeMismatch(format!(
                "pad_prefix_zeros: source shape {} exceeds target shape {target} at dim {d}",
                src.shape()
            )));
        }
        pad_pairs.push(0isize);
        pad_pairs.push((t_d - s_d) as isize);
    }
    src.pad(&pad_pairs, 0.0)
}

fn topk_lanes<T: Copy>(
    keys: &[T],
    (outer, axis, inner): (usize, usize, usize),
    k: usize,
    largest: bool,
    cmp_asc: fn(&T, &T) -> Ordering,
) -> Vec<i32> {
    let mut idx = vec![0i32; outer * k * inner];
    let mut lane = Vec::with_capacity(axis);
    for o in 0..outer {
        for i in 0..inner {
            lane.clear();
            lane.extend((0..axis).map(|a| (keys[(o * axis + a) * inner + i], a)));
            lane.sort_by(|(va, ia), (vb, ib)| {
                let ord = if largest {
                    cmp_asc(vb, va)
                } else {
                    cmp_asc(va, vb)
                };
                ord.then_with(|| ia.cmp(ib))
            });
            for (j, &(_, a)) in lane.iter().take(k).enumerate() {
                idx[(o * k + j) * inner + i] = a as i32;
            }
        }
    }
    idx
}

#[inline]
pub(crate) fn attach_if_grad<G: GradNode + 'static>(
    out: Tensor,
    req: bool,
    f: impl FnOnce() -> FireResult<G>,
) -> FireResult<Tensor> {
    if is_grad_enabled() && out.dtype().is_floating_point() && req {
        Ok(out.attach_grad_fn(Arc::new(f()?)))
    } else {
        Ok(out)
    }
}

struct WhereBackward(SavedSlot<(Tensor, Tensor, SavedTensor)>);

impl GradNode for WhereBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, y, _)| vec![x.clone(), y.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, g: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, y, saved_c) = self.0.get()?;
        let c = saved_c.check_and_get()?;
        let z = Tensor::zeros(g.dims(), g.dtype(), g.device())?;
        let grad = |t: &Tensor, a, b| -> FireResult<Option<Tensor>> {
            Ok(if t.requires_grad() {
                Some(reduce_grad_to_shape(
                    &Tensor::where_cond(c, a, b)?,
                    t.shape(),
                )?)
            } else {
                None
            })
        };
        Ok(vec![grad(&x, g, &z)?, grad(&y, &z, g)?])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

struct MaskedFillBackward(SavedSlot<(Tensor, SavedTensor)>);

impl GradNode for MaskedFillBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, g: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, saved_mask) = self.0.get()?;
        let mask = saved_mask.check_and_get()?;
        let zeroed = g.masked_fill(mask, 0.0)?;
        Ok(vec![Some(reduce_grad_to_shape(&zeroed, x.shape())?)])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

struct MaskedSelectBackward(SavedSlot<(Tensor, SavedTensor)>, Shape);

impl GradNode for MaskedSelectBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, g: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, saved_mask) = self.0.get()?;
        let mask = saved_mask.check_and_get()?;
        let (dt, dev) = (g.dtype(), g.device());
        if self.1.numel() == 0 {
            return Ok(vec![Some(Tensor::zeros(x.dims(), dt, dev)?)]);
        }
        crate::record_host_fallback(dev);
        let (cv, gb, es) = (mask.to_bool_vec()?, g.to_bytes()?, dt.byte_size());
        let m_st = Strides::contiguous(mask.shape()).expand(mask.shape(), &self.1)?;
        let mut buf = vec![0u8; checked_byte_len(self.1.numel(), dt)?];
        let mut g_idx = 0usize;
        for flat in 0..self.1.numel() {
            if cv[m_st.offset_for_flat(&self.1, 0, flat)] {
                let (s, d) = (g_idx * es, flat * es);
                buf[d..d + es].copy_from_slice(&gb[s..s + es]);
                g_idx += 1;
            }
        }
        let scattered = Tensor::from_bytes(&buf, self.1.dims(), dt, dev)?;
        Ok(vec![Some(reduce_grad_to_shape(&scattered, x.shape())?)])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

/// Shared backward node for `index_select`, `gather`, `topk`, and `sort`.
struct ScatterValuesBackward(SavedSlot<(Tensor, SavedTensor)>, usize);

impl GradNode for ScatterValuesBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(x, _)| vec![x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, g: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x, saved_idx) = self.0.get()?;
        let idx = saved_idx.check_and_get()?;
        let z = Tensor::zeros(x.dims(), x.dtype(), x.device())?;
        Ok(vec![Some(z.scatter_add(self.1 as isize, idx, g)?)])
    }

    fn release_variables(&self) {
        self.0.release();
    }
}

struct ScatterAddBackward(SavedSlot<(Tensor, Tensor, SavedTensor)>, usize);

impl GradNode for ScatterAddBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.0
            .with_ref(|(dst, src, _)| vec![dst.clone(), src.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, g: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (dst, src, saved_idx) = self.0.get()?;
        let g_self = dst.requires_grad().then(|| g.clone());
        let g_src = if src.requires_grad() {
            let idx = saved_idx.check_and_get()?;
            if idx.numel() == 0 {
                Some(Tensor::zeros(src.dims(), g.dtype(), g.device())?)
            } else {
                let gath = gather_validated_for_backward(g, self.1, idx)?;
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
        self.0.release();
    }
}

impl Tensor {
    /// Broadcasted ternary selection `cond ? x : y` (differentiable wrt floating-point `x`, `y`).
    pub fn where_cond(cond: &Tensor, x: &Tensor, y: &Tensor) -> FireResult<Tensor> {
        validate_same_device("where_cond", cond, x)?;
        validate_same_device("where_cond", x, y)?;
        if cond.dtype() != DType::Bool {
            let msg = format!("where_cond: condition must be Bool, got {}", cond.dtype());
            return Err(FireError::DTypeMismatch(msg));
        }
        validate_same_dtype("where_cond", x, y)?;

        let out_shape = Shape::broadcast(cond.shape(), &Shape::broadcast(x.shape(), y.shape())?)?;
        let raw = if cond.device() == Device::Meta || out_shape.numel() == 0 {
            Tensor::zeros(out_shape.dims(), x.dtype(), cond.device())?
        } else if matches!(cond.device(), Device::Cuda(_)) {
            let buf = if out_shape.rank() <= 8 {
                Tensor::with_three_views(cond, x, y, |vc, vx, vy| {
                    fire_backend::run_where_cuda(vc, vx, vy, &out_shape)
                })?
            } else {
                let c_exp = cond.expand(out_shape.dims())?.contiguous()?;
                let x_exp = x.expand(out_shape.dims())?.contiguous()?;
                let y_exp = y.expand(out_shape.dims())?.contiguous()?;
                Tensor::with_three_views(&c_exp, &x_exp, &y_exp, |vc, vx, vy| {
                    fire_backend::dispatch_gpu_spatial_bwd::run_where17_gpu(vc, vx, vy)
                })?
            };
            Tensor::from_storage_buffer(buf, out_shape, x.dtype())
        } else if cond.device() == Device::Igpu
            && out_shape.rank() <= 8
            && matches!(
                x.dtype(),
                DType::F32 | DType::F16 | DType::BF16 | DType::Bool
            )
        {
            let buf = Tensor::with_three_views(cond, x, y, |vc, vx, vy| {
                fire_backend::run_where_igpu(vc, vx, vy, &out_shape)
            })?;
            Tensor::from_storage_buffer(buf, out_shape, x.dtype())
        } else {
            crate::record_host_fallback(cond.device());
            let (cv, xb, yb) = (cond.to_bool_vec()?, x.to_bytes()?, y.to_bytes()?);
            let es = x.dtype().byte_size();
            let c_st = Strides::contiguous(cond.shape()).expand(cond.shape(), &out_shape)?;
            let x_st = Strides::contiguous(x.shape()).expand(x.shape(), &out_shape)?;
            let y_st = Strides::contiguous(y.shape()).expand(y.shape(), &out_shape)?;
            let mut out = vec![0u8; checked_byte_len(out_shape.numel(), x.dtype())?];
            for (flat, dst) in out.chunks_exact_mut(es).enumerate() {
                let ci = c_st.offset_for_flat(&out_shape, 0, flat);
                let (src, st) = if cv[ci] { (&xb, &x_st) } else { (&yb, &y_st) };
                let off = st.offset_for_flat(&out_shape, 0, flat) * es;
                dst.copy_from_slice(&src[off..off + es]);
            }
            Tensor::from_bytes(&out, out_shape.dims(), x.dtype(), cond.device())?
        };
        attach_if_grad(raw, x.requires_grad() || y.requires_grad(), || {
            Ok(WhereBackward(SavedSlot::new((
                x.clone(),
                y.clone(),
                SavedTensor::save(cond)?,
            ))))
        })
    }

    fn masked_fill_bytes(&self, mask: &Tensor, fill: &[u8]) -> FireResult<Tensor> {
        validate_same_device("masked_fill", self, mask)?;
        if mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "masked_fill: expected Bool mask, got {}",
                mask.dtype()
            )));
        }
        let _ = Shape::broadcast(self.shape(), mask.shape())?;
        let mut pat16 = [0u8; 16];
        let copy_len = fill.len().min(16);
        pat16[..copy_len].copy_from_slice(&fill[..copy_len]);
        let fill_t = Tensor::full_pattern(&[], pat16, fill.len(), self.dtype(), self.device())?;
        let raw = no_grad(|| Tensor::where_cond(mask, &fill_t, self))?;
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(MaskedFillBackward(SavedSlot::new((
                self.clone(),
                SavedTensor::save(mask)?,
            ))))
        })
    }

    fn masked_fill_inplace_bytes(&self, mask: &Tensor, fill: &[u8]) -> FireResult<()> {
        self.storage().ensure_writable()?;
        validate_same_device("masked_fill_", self, mask)?;
        if mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "masked_fill_: expected Bool mask, got {}",
                mask.dtype()
            )));
        }
        if Shape::broadcast(self.shape(), mask.shape())? != *self.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "masked_fill_: mask shape {} cannot broadcast into {}",
                mask.shape(),
                self.shape()
            )));
        }
        let mst = Strides::contiguous(mask.shape()).expand(mask.shape(), self.shape())?;
        if self.device() == Device::Meta || self.numel() == 0 {
            self.storage().bump_version();
            return Ok(());
        }
        if matches!(self.device(), Device::Cuda(_)) && self.rank() <= 8 {
            // Clone `mask` before write-locking `self` whenever they share the same Storage RwLock.
            let mask_owned = if self.storage_id() == mask.storage_id() {
                Some(mask.clone_tensor()?)
            } else {
                None
            };
            let mask_ref = mask_owned.as_ref().unwrap_or(mask);
            let mut pat16 = [0u8; 16];
            let copy_len = fill.len().min(16);
            pat16[..copy_len].copy_from_slice(&fill[..copy_len]);
            self.storage().with_buffer_mut(|buf| {
                mask_ref.with_view(|mv| {
                    fire_backend::run_masked_fill_strided_cuda(
                        buf,
                        self.shape(),
                        self.strides(),
                        self.storage_offset(),
                        self.dtype(),
                        mv,
                        pat16,
                    )
                })
            })?;
            self.storage().bump_version();
            return Ok(());
        }
        // Read mask before write-locking `self` to avoid deadlock if `mask` aliases `self`.
        crate::record_host_fallback(self.device());
        let mask_vals = mask.to_bool_vec()?;
        self.storage().with_buffer_mut(|buf| {
            if self.device() == Device::Cpu {
                return write_masked(buf.cpu_bytes_mut()?, self, &mask_vals, &mst, fill);
            }
            let mut raw = buf.copy_to_host_bytes()?;
            write_masked(&mut raw, self, &mask_vals, &mst, fill)?;
            buf.write_from_host_bytes(&raw)
        })?;
        self.storage().bump_version();
        Ok(())
    }

    /// Returns a copy of `self` with elements where `mask` is `true` replaced by `value`
    /// (supporting bidirectional broadcasting between `self` and `mask`).
    pub fn masked_fill(&self, mask: &Tensor, value: f64) -> FireResult<Tensor> {
        let (pat, width) = encode_scalar(value, self.dtype());
        self.masked_fill_bytes(mask, &pat[..width])
    }

    /// Returns a copy of `self` with elements where `mask` is `true` replaced by exact `i64` `value`.
    pub fn masked_fill_i64(&self, mask: &Tensor, value: i64) -> FireResult<Tensor> {
        let (pat, width) = encode_scalar_i64(value, self.dtype());
        self.masked_fill_bytes(mask, &pat[..width])
    }

    /// In-place masked fill replacing elements where `mask` is `true`, bumping storage version.
    pub fn masked_fill_(&self, mask: &Tensor, value: f64) -> FireResult<()> {
        let (pat, width) = encode_scalar(value, self.dtype());
        self.masked_fill_inplace_bytes(mask, &pat[..width])
    }

    /// In-place masked fill with an exact 64-bit integer `value`, bumping storage version.
    pub fn masked_fill_i64_(&self, mask: &Tensor, value: i64) -> FireResult<()> {
        let (pat, width) = encode_scalar_i64(value, self.dtype());
        self.masked_fill_inplace_bytes(mask, &pat[..width])
    }

    /// Returns a 1-D tensor containing elements where broadcasted `mask` is `true`.
    pub fn masked_select(&self, mask: &Tensor) -> FireResult<Tensor> {
        validate_same_device("masked_select", self, mask)?;
        if mask.dtype() != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "masked_select: expected Bool mask, got {}",
                mask.dtype()
            )));
        }
        let out_shape = Shape::broadcast(self.shape(), mask.shape())?;
        if self.device() == Device::Meta {
            return Err(FireError::InvalidArgument(
                "Cannot call masked_select() on a Meta tensor".into(),
            ));
        }
        let raw = if out_shape.numel() == 0 {
            Tensor::zeros(&[0], self.dtype(), self.device())?
        } else {
            crate::record_host_fallback(self.device());
            let (cv, xb, es) = (
                mask.to_bool_vec()?,
                self.to_bytes()?,
                self.dtype().byte_size(),
            );
            let m_st = Strides::contiguous(mask.shape()).expand(mask.shape(), &out_shape)?;
            let x_st = Strides::contiguous(self.shape()).expand(self.shape(), &out_shape)?;
            let mut out = Vec::new();
            let mut count = 0usize;
            for flat in 0..out_shape.numel() {
                if cv[m_st.offset_for_flat(&out_shape, 0, flat)] {
                    let off = x_st.offset_for_flat(&out_shape, 0, flat) * es;
                    out.extend_from_slice(&xb[off..off + es]);
                    count += 1;
                }
            }
            Tensor::from_bytes(&out, &[count], self.dtype(), self.device())?
        };
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(MaskedSelectBackward(
                SavedSlot::new((self.clone(), SavedTensor::save(mask)?)),
                out_shape,
            ))
        })
    }

    /// Selects slices along `dim` using 1-D integer indices `index` (`I32` or `I64`).
    pub fn index_select(&self, dim: isize, index: &Tensor) -> FireResult<Tensor> {
        validate_same_device("index_select", self, index)?;
        let d_opt = self.shape().resolve_dim_or_scalar(dim)?;
        if index.rank() != 1 {
            let msg = format!("index_select: index must be 1-D, got {}", index.shape());
            return Err(FireError::ShapeMismatch(msg));
        }
        validate_index_dtype("index_select", index)?;
        let Some(d) = d_opt else {
            let n = index.dims()[0];
            if self.device() != Device::Meta && n > 0 {
                crate::record_host_fallback(self.device());
                let _ = index.to_index_usize_vec(1, "index_select")?;
            }
            return self.unsqueeze(0)?.expand(&[n])?.clone_tensor();
        };
        let (mut out_dims, mut idx_shape) = (self.dims().to_vec(), vec![1usize; self.rank()]);
        out_dims[d] = index.dims()[0];
        idx_shape[d] = index.dims()[0];
        if self.device() != Device::Meta && out_dims.contains(&0) && index.numel() > 0 {
            crate::record_host_fallback(self.device());
            let _ = index.to_index_usize_vec(self.dims()[d], "index_select")?;
        }
        let expanded = no_grad(|| index.reshape(&idx_shape)?.expand(&out_dims))?;
        self.gather(d as isize, &expanded)
    }

    /// Gathers values along `dim` specified by same-rank integer tensor `index` (`I32` or `I64`).
    pub fn gather(&self, dim: isize, index: &Tensor) -> FireResult<Tensor> {
        let Some(d) = validate_gather_index("gather", self, dim, index)? else {
            if self.device() != Device::Meta {
                crate::record_host_fallback(self.device());
                let _ = index.to_index_usize_vec(1, "gather")?;
            }
            return self.clone_tensor();
        };
        let raw = if self.device() == Device::Meta {
            Tensor::zeros(index.dims(), self.dtype(), Device::Meta)?
        } else if matches!(self.device(), Device::Cuda(_)) {
            if index.numel() == 0 {
                Tensor::zeros(index.dims(), self.dtype(), self.device())?
            } else {
                let mut src_aligned = self.clone();
                for (k, (&i_sz, &s_sz)) in index.dims().iter().zip(self.dims()).enumerate() {
                    if k != d && i_sz < s_sz {
                        src_aligned = src_aligned.narrow(k as isize, 0, i_sz)?;
                    }
                }
                let buf = Tensor::with_two_views(&src_aligned, index, |vx, vi| {
                    fire_backend::dispatch_gpu_spatial_bwd::run_gather17_gpu(vx, d, vi)
                })?;
                Tensor::from_storage_buffer(buf, index.shape().clone(), self.dtype())
            }
        } else {
            crate::record_host_fallback(self.device());
            let idx_vals = index.to_index_usize_vec(self.dims()[d], "gather")?;
            if index.numel() == 0 {
                Tensor::zeros(index.dims(), self.dtype(), self.device())?
            } else {
                let (sb, es, idims) = (self.to_bytes()?, self.dtype().byte_size(), index.dims());
                let src_st = Strides::contiguous(self.shape());
                let mut out = vec![0u8; checked_byte_len(index.numel(), self.dtype())?];
                for (flat, dst) in out.chunks_exact_mut(es).enumerate() {
                    let s =
                        map_coords(flat, idims, src_st.as_slice(), Some((d, idx_vals[flat]))) * es;
                    dst.copy_from_slice(&sb[s..s + es]);
                }
                Tensor::from_bytes(&out, idims, self.dtype(), self.device())?
            }
        };
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(ScatterValuesBackward(
                SavedSlot::new((self.clone(), SavedTensor::save(index)?)),
                d,
            ))
        })
    }

    /// Out-of-place scatter-add accumulating `src` into a copy of `self` along `dim` via `index`.
    pub fn scatter_add(&self, dim: isize, index: &Tensor, src: &Tensor) -> FireResult<Tensor> {
        let d_opt = validate_gather_index("scatter_add", self, dim, index)?;
        validate_same_device("scatter_add", self, src)?;
        validate_same_dtype("scatter_add", self, src)?;
        let dt = self.dtype();
        if src.rank() != self.rank() || index.dims().iter().zip(src.dims()).any(|(&i, &s)| i > s) {
            let msg = format!(
                "scatter_add: index {} incompatible with {}",
                index.shape(),
                src.shape()
            );
            return Err(FireError::ShapeMismatch(msg));
        }
        let d = d_opt.unwrap_or(0);
        let buf = Tensor::with_three_views(self, index, src, |vx, vi, vs| {
            fire_backend::run_scatter_add_hp(vx, d, vi, vs)
        })?;
        let raw = Tensor::from_storage_buffer(buf, self.shape().clone(), dt);
        attach_if_grad(raw, self.requires_grad() || src.requires_grad(), || {
            Ok(ScatterAddBackward(
                SavedSlot::new((self.clone(), src.clone(), SavedTensor::save(index)?)),
                d,
            ))
        })
    }

    fn topk_indices(&self, k: usize, d: usize, largest: bool) -> FireResult<Tensor> {
        let axis = self.dims()[d];
        if k > axis {
            let msg = format!("selected index k ({k}) out of range for dim {d} (size {axis})");
            return Err(FireError::OutOfBounds(msg));
        }
        if axis > i32::MAX as usize {
            return Err(FireError::OutOfBounds(format!(
                "topk: dim {d} size {axis} exceeds I32"
            )));
        }
        let mut out_dims = self.dims().to_vec();
        out_dims[d] = k;
        if self.device() == Device::Meta || out_dims.contains(&0) {
            return Tensor::zeros(&out_dims, DType::I32, self.device());
        }
        if matches!(self.device(), Device::Cuda(_)) {
            let (out_shape, _vals_buf, idxs_buf) =
                self.with_view(|v| fire_backend::run_topk_cuda(v, k, d, largest, true))?;
            return Ok(Tensor::from_storage_buffer(idxs_buf, out_shape, DType::I32));
        }
        crate::record_host_fallback(self.device());
        let sb = self.to_bytes()?;
        let (outer, inner): (usize, usize) = (
            self.dims()[..d].iter().product(),
            self.dims()[d + 1..].iter().product(),
        );
        let id = if self.dtype().is_floating_point() {
            let keys = decode_bytes_to_f64(&sb, self.dtype())?;
            topk_lanes(&keys, (outer, axis, inner), k, largest, cmp_f64_asc)
        } else if self.dtype() == DType::U64 {
            let keys: Vec<u64> = sb
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&c| u64::from_le_bytes(c))
                .collect();
            topk_lanes(&keys, (outer, axis, inner), k, largest, u64::cmp)
        } else {
            let keys = decode_bytes_to_i64(&sb, self.dtype())?;
            topk_lanes(&keys, (outer, axis, inner), k, largest, i64::cmp)
        };
        Tensor::from_i32(&id, &out_dims, self.device())
    }

    /// Returns the `k` largest (or smallest) values and their `I32` indices along `dim`.
    pub fn topk(
        &self,
        k: usize,
        dim: isize,
        largest: bool,
        sorted: bool,
    ) -> FireResult<(Tensor, Tensor)> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            if k > 1 {
                return Err(FireError::OutOfBounds(format!(
                    "selected index k ({k}) out of range for 0-D scalar"
                )));
            }
            if k == 0 {
                let idxs = Tensor::zeros(&[0], DType::I32, self.device())?;
                return Ok((self.index_select(0, &idxs)?, idxs));
            }
            return Ok((
                self.clone_tensor()?,
                Tensor::zeros(&[], DType::I32, self.device())?,
            ));
        };
        if matches!(self.device(), Device::Cuda(_)) {
            let (out_shape, vals_buf, idxs_buf) =
                self.with_view(|v| fire_backend::run_topk_cuda(v, k, d, largest, sorted))?;
            let idxs = Tensor::from_storage_buffer(idxs_buf, out_shape.clone(), DType::I32);
            if is_grad_enabled() && self.requires_grad() && self.dtype().is_floating_point() {
                drop(vals_buf);
                return Ok((self.gather(d as isize, &idxs)?, idxs));
            }
            let vals = Tensor::from_storage_buffer(vals_buf, out_shape, self.dtype());
            return Ok((vals, idxs));
        }
        let idxs = self.topk_indices(k, d, largest)?;
        Ok((self.gather(d as isize, &idxs)?, idxs))
    }

    /// Stably sorts elements along `dim`, returning `(sorted_values, i32_indices)`.
    pub fn sort(&self, dim: isize, descending: bool) -> FireResult<(Tensor, Tensor)> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return Ok((
                self.clone_tensor()?,
                Tensor::zeros(&[], DType::I32, self.device())?,
            ));
        };
        self.topk(self.dims()[d], dim, descending, true)
    }

    /// Returns `I32` indices that stably sort elements along `dim`.
    pub fn argsort(&self, dim: isize, descending: bool) -> FireResult<Tensor> {
        let Some(d) = self.shape().resolve_dim_or_scalar(dim)? else {
            return Tensor::zeros(&[], DType::I32, self.device());
        };
        self.topk_indices(self.dims()[d], d, descending)
    }
}
