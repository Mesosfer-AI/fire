//! Differentiable selection, masking, indexing, scatter-add, top-k, and sorting operations.

use std::cmp::Ordering;
use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use crate::autograd::{
    is_grad_enabled, no_grad, reduce_grad_to_shape, GradNode, SavedSlot, SavedTensor,
};
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i64, push_f64};
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::factories::{encode_scalar, encode_scalar_i64};
use crate::tensor::{checked_byte_len, Tensor};

fn validate_index_dtype(op: &str, idx: &Tensor) -> FireResult<()> {
    if !matches!(idx.dtype(), DType::I32 | DType::I64) {
        let msg = format!("{op}: expected I32/I64 index, got {}", idx.dtype());
        return Err(FireError::DTypeMismatch(msg));
    }
    Ok(())
}

fn validate_gather_index(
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

/// Embeds `src` into the prefix corner `[0..src.dims[k]]` of a zero-initialized tensor.
fn pad_prefix_zeros(src: &Tensor, target: &Shape) -> FireResult<Tensor> {
    if src.device() == Device::Meta || src.numel() == 0 {
        return Tensor::zeros(target.dims(), src.dtype(), src.device());
    }
    crate::record_host_fallback(src.device());
    let (sb, es) = (src.to_bytes()?, src.dtype().byte_size());
    let mut out = vec![0u8; checked_byte_len(target.numel(), src.dtype())?];
    let dst_st = Strides::contiguous(target);
    for (flat, chunk) in sb.chunks_exact(es).enumerate() {
        let off = map_coords(flat, src.dims(), dst_st.as_slice(), None) * es;
        out[off..off + es].copy_from_slice(chunk);
    }
    Tensor::from_bytes(&out, target.dims(), src.dtype(), src.device())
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

fn scatter_add_bytes(
    dt: DType,
    (self_b, src_b): (&[u8], &[u8]),
    idx_vals: &[usize],
    (idims, dst_s, src_s): (&[usize], &[usize], &[usize]),
    d: usize,
) -> FireResult<Vec<u8>> {
    let mut out = Vec::with_capacity(self_b.len());
    if dt.is_floating_point() {
        let mut acc = decode_bytes_to_f64(self_b, dt)?;
        let sv = decode_bytes_to_f64(src_b, dt)?;
        for (f, &di) in idx_vals.iter().enumerate() {
            let df = map_coords(f, idims, dst_s, Some((d, di)));
            acc[df] += sv[map_coords(f, idims, src_s, None)];
        }
        acc.into_iter().for_each(|v| push_f64(&mut out, v, dt));
    } else if dt == DType::Bool {
        let mut acc: Vec<bool> = self_b.iter().map(|&b| b != 0).collect();
        let sv: Vec<bool> = src_b.iter().map(|&b| b != 0).collect();
        for (f, &di) in idx_vals.iter().enumerate() {
            let df = map_coords(f, idims, dst_s, Some((d, di)));
            acc[df] |= sv[map_coords(f, idims, src_s, None)];
        }
        out.extend(acc.into_iter().map(u8::from));
    } else {
        let mut acc = decode_bytes_to_i64(self_b, dt)?;
        let sv = decode_bytes_to_i64(src_b, dt)?;
        for (f, &di) in idx_vals.iter().enumerate() {
            let df = map_coords(f, idims, dst_s, Some((d, di)));
            acc[df] = acc[df].wrapping_add(sv[map_coords(f, idims, src_s, None)]);
        }
        for v in acc {
            match dt {
                DType::I64 => out.extend_from_slice(&v.to_le_bytes()),
                DType::I32 => out.extend_from_slice(&(v as i32).to_le_bytes()),
                DType::I8 => out.push((v as i8) as u8),
                DType::U8 => out.push(v as u8),
                _ => unreachable!(),
            }
        }
    }
    Ok(out)
}

#[inline]
fn attach_if_grad<G: GradNode + 'static>(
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
            let gath = g.gather(self.1 as isize, saved_idx.check_and_get()?)?;
            Some(if gath.shape() == src.shape() {
                gath
            } else {
                pad_prefix_zeros(&gath, src.shape())?
            })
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
        let fill_t = Tensor::from_bytes(fill, &[], self.dtype(), self.device())?;
        let raw = no_grad(|| Tensor::where_cond(mask, &fill_t, self))?;
        attach_if_grad(raw, self.requires_grad(), || {
            Ok(MaskedFillBackward(SavedSlot::new((
                self.clone(),
                SavedTensor::save(mask)?,
            ))))
        })
    }

    fn masked_fill_inplace_bytes(&self, mask: &Tensor, fill: &[u8]) -> FireResult<()> {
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
        let Some(d) = d_opt else {
            if self.device() != Device::Meta {
                crate::record_host_fallback(self.device());
                let _ = index.to_index_usize_vec(1, "scatter_add")?;
            }
            if dt.is_floating_point() {
                return self.add(src);
            }
            if self.device() == Device::Meta {
                return Tensor::zeros(&[], dt, Device::Meta);
            }
            let out = scatter_add_bytes(
                dt,
                (&self.to_bytes()?, &src.to_bytes()?),
                &[0],
                (&[], &[], &[]),
                0,
            )?;
            return Tensor::from_bytes(&out, &[], dt, self.device());
        };

        let raw = if self.device() == Device::Meta {
            Tensor::zeros(self.dims(), dt, Device::Meta)?
        } else {
            crate::record_host_fallback(self.device());
            let idx_vals = index.to_index_usize_vec(self.dims()[d], "scatter_add")?;
            let self_b = self.to_bytes()?;
            if index.numel() == 0 {
                Tensor::from_bytes(&self_b, self.dims(), dt, self.device())?
            } else {
                let src_b = src.to_bytes()?;
                let dst_st = Strides::contiguous(self.shape());
                let src_st = Strides::contiguous(src.shape());
                let out = scatter_add_bytes(
                    dt,
                    (&self_b, &src_b),
                    &idx_vals,
                    (index.dims(), dst_st.as_slice(), src_st.as_slice()),
                    d,
                )?;
                Tensor::from_bytes(&out, self.dims(), dt, self.device())?
            }
        };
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
        crate::record_host_fallback(self.device());
        let sb = self.to_bytes()?;
        let (outer, inner): (usize, usize) = (
            self.dims()[..d].iter().product(),
            self.dims()[d + 1..].iter().product(),
        );
        let id = if self.dtype().is_floating_point() {
            let keys = decode_bytes_to_f64(&sb, self.dtype())?;
            topk_lanes(&keys, (outer, axis, inner), k, largest, cmp_f64_asc)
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
        let _ = sorted;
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
