//! Wave 11 Group 24B: Scatter/Segment Reductions, Functional View-Scatters, and BLAS Contractions.
//!
//! Provides PyTorch 2.14.1-compatible differentiable operations across CPU, OpenCL iGPU
//! (zero host CPU fallback), and Meta:
//! - Scatter / index / segment reductions: [`scatter_reduce`], [`index_reduce`], [`segment_reduce`],
//!   [`take`], [`put`], [`put_`], [`masked_scatter`], [`unique_consecutive`].
//! - Functional view-scatters: [`select_scatter`], [`slice_scatter`], [`diagonal_scatter`].
//! - BLAS & tensor contractions: [`bmm`], [`baddbmm`], [`mm`], [`mv`], [`dot`], [`vdot`],
//!   [`inner`], [`addr`], [`pdist`].

use std::sync::Arc;

pub use fire_backend::{ScatterReduceMode, SegmentReduceMode};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot};
use crate::custom_fn::{apply_custom_function_multi, CustomBackwardCallback};
use crate::ops::amp::autocast_low_precision;
use crate::ops::comp_search_grid::{tensordot, TensordotDims};
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i64};
use crate::ops::indexing::validate_index_dtype;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::factories::encode_scalar_i64;
use crate::tensor::{checked_byte_len, Tensor};

// ============================================================================
// Internal Helpers
// ============================================================================

/// Preserves `bias` in the autograd graph when `beta == 0.0` in [`baddbmm`] / [`addr`] without
/// evaluating `0.0 * bias` (preventing `0.0 * NaN = NaN` in both forward and backward).
struct ZeroBiasKeepRhsBackward {
    state: SavedSlot<(Tensor, Tensor)>,
}

impl GradNode for ZeroBiasKeepRhsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(bias, rhs)| vec![bias.clone(), rhs.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (bias, rhs) = self.state.get()?;
        let g_bias = if bias.requires_grad() {
            Some(Tensor::zeros_like(&bias)?)
        } else {
            None
        };
        let g_rhs = if rhs.requires_grad() {
            Some(grad_output.clone())
        } else {
            None
        };
        Ok(vec![g_bias, g_rhs])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Scales a real floating-point or complex tensor by a real `f64` factor while preserving autograd.
fn scale_tensor_f64(t: &Tensor, factor: f64) -> FireResult<Tensor> {
    if factor == 1.0 {
        return Ok(t.clone());
    }
    let c = scalar_const_f64_like(factor, t)?;
    t.mul(&c)
}

/// Decodes a validated `I32`/`I64` index tensor to a host `Vec<i64>`.
fn decode_index_vec_i64(index: &Tensor, op: &str) -> FireResult<Vec<i64>> {
    match index.dtype() {
        DType::I32 => Ok(index.to_i32_vec()?.into_iter().map(i64::from).collect()),
        DType::I64 => index.to_i64_vec(),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: expected I32 or I64 index tensor, got {other}"
        ))),
    }
}

/// Normalizes flat indices in `[-numel, numel)` to `[0, numel)` as a 1-D tensor `[K]`.
///
/// On `Device::Igpu` (for `numel <= 8_388_607`, where `[-numel, numel]` and `norm` are bit-exact
/// in IEEE-754 `f32`), runs completely on-device with zero CPU fallback, mapping out-of-bounds
/// entries to sentinel `numel` so downstream native scatter kernels report `FireError::OutOfBounds`.
fn normalize_flat_indices(index: &Tensor, numel: usize, op: &str) -> FireResult<Tensor> {
    let k = index.numel();
    let dev = index.device();
    if k == 0 {
        return Tensor::zeros(&[0], index.dtype(), dev);
    }
    if numel == 0 {
        return Err(FireError::OutOfBounds(format!(
            "{op}: cannot index into an empty tensor (numel=0) with {k} indices"
        )));
    }
    if dev == Device::Meta {
        return Tensor::zeros(&[k], index.dtype(), Device::Meta);
    }

    let flat_idx = no_grad(|| index.reshape(&[k]))?;
    if dev == Device::Igpu && numel <= 8_388_607 {
        return no_grad(|| -> FireResult<Tensor> {
            let n_f = numel as f32;
            let raw_f = flat_idx.to_dtype(DType::F32)?;
            let neg = raw_f.lt_scalar(0.0)?;
            let n_t = Tensor::full(&[], n_f, dev)?;
            let shifted = raw_f.add(&n_t)?;
            let norm = Tensor::where_cond(&neg, &shifted, &raw_f)?;
            let oob = norm
                .lt_scalar(0.0)?
                .logical_or(&norm.ge_scalar(f64::from(n_f))?)?;
            let checked = Tensor::where_cond(&oob, &n_t, &norm)?;
            checked.to_dtype(DType::I32)
        });
    }

    crate::record_host_fallback(dev);
    let raw = decode_index_vec_i64(&flat_idx, op)?;
    let lim = numel as i128;
    if numel <= i32::MAX as usize {
        let mut out = Vec::with_capacity(k);
        for v in raw {
            let r = i128::from(v);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: flat index {v} out of bounds for tensor of size {numel}"
                )));
            }
            out.push(n as i32);
        }
        Tensor::from_i32(&out, &[k], dev)
    } else {
        let mut out = Vec::with_capacity(k);
        for v in raw {
            let r = i128::from(v);
            let n = if r < 0 { r + lim } else { r };
            if n < 0 || n >= lim {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: flat index {v} out of bounds for tensor of size {numel}"
                )));
            }
            out.push(n as i64);
        }
        Tensor::from_i64(&out, &[k], dev)
    }
}

/// Validates `offsets` (`[S + 1]`, monotonic non-decreasing starting at `0` and ending at
/// `axis_size`) and converts it to 1-D `lengths` (`[S]`), running on-device with zero CPU
/// fallback on `Device::Igpu` when `axis_size <= 16_777_215`.
fn offsets_to_lengths(offsets: &Tensor, axis_size: usize) -> FireResult<Tensor> {
    validate_index_dtype("segment_reduce", offsets)?;
    if offsets.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "segment_reduce: offsets must be 1-D, got {}",
            offsets.shape()
        )));
    }
    let n_off = offsets.dims()[0];
    if n_off == 0 {
        return Err(FireError::InvalidArgument(
            "segment_reduce: offsets must have length >= 1 (S + 1)".into(),
        ));
    }
    let num_segments = n_off - 1;
    let dev = offsets.device();
    let dt = offsets.dtype();

    if dev == Device::Meta {
        return Tensor::zeros(&[num_segments], dt, Device::Meta);
    }

    if num_segments == 0 {
        let first = offsets.narrow(0, 0, 1)?.item_i64()?;
        if first != 0 || axis_size != 0 {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce: 1-element offsets must be [0] for axis_size 0, got [{first}] and axis_size {axis_size}"
            )));
        }
        return Tensor::zeros(&[0], dt, dev);
    }

    if dev == Device::Igpu && axis_size <= 16_777_215 {
        let first = offsets.narrow(0, 0, 1)?.item_i64()?;
        if first != 0 {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce: offsets must start at 0, got {first}"
            )));
        }
        let last = offsets.narrow(0, num_segments, 1)?.item_i64()?;
        if last != axis_size as i64 {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce: offsets must end at axis size {axis_size}, got {last}"
            )));
        }
        return no_grad(|| -> FireResult<Tensor> {
            let off_f = offsets.to_dtype(DType::F32)?;
            let max_off = off_f.max_dim(0, false)?.item_f32()?;
            let (min_off_t, _) = off_f.min_dim(0, false)?;
            let min_off = min_off_t.item_f32()?;
            if min_off < 0.0 || max_off > axis_size as f32 {
                return Err(FireError::InvalidArgument(format!(
                    "segment_reduce: offsets must lie in [0, {axis_size}]"
                )));
            }
            let hi = off_f.narrow(0, 1, num_segments)?;
            let lo = off_f.narrow(0, 0, num_segments)?;
            let diff_f = hi.sub(&lo)?;
            let (min_diff_t, _) = diff_f.min_dim(0, false)?;
            if min_diff_t.item_f32()? < 0.0 {
                return Err(FireError::InvalidArgument(
                    "segment_reduce: offsets must be monotonically non-decreasing".into(),
                ));
            }
            diff_f.to_dtype(dt)
        });
    }

    crate::record_host_fallback(dev);
    let raw = decode_index_vec_i64(offsets, "segment_reduce")?;
    let expected_end = i64::try_from(axis_size).map_err(|_| {
        FireError::InvalidArgument("segment_reduce: axis size exceeds i64::MAX".into())
    })?;
    if raw[0] != 0 {
        return Err(FireError::InvalidArgument(format!(
            "segment_reduce: offsets must start at 0, got {}",
            raw[0]
        )));
    }
    if raw[num_segments] != expected_end {
        return Err(FireError::InvalidArgument(format!(
            "segment_reduce: offsets must end at axis size {axis_size}, got {}",
            raw[num_segments]
        )));
    }
    let mut deltas = Vec::with_capacity(num_segments);
    for i in 0..num_segments {
        let lo = raw[i];
        let hi = raw[i + 1];
        if hi < lo || hi > expected_end {
            return Err(FireError::InvalidArgument(format!(
                "segment_reduce: offsets must be monotonically non-decreasing within [0, {axis_size}] at index {i} ({lo} -> {hi})"
            )));
        }
        let delta = hi.checked_sub(lo).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "segment_reduce: segment length overflow at index {i} ({lo} -> {hi})"
            ))
        })?;
        let _ = usize::try_from(delta).map_err(|_| {
            FireError::InvalidArgument(format!(
                "segment_reduce: segment length {delta} exceeds usize range at index {i}"
            ))
        })?;
        deltas.push(delta);
    }
    if dt == DType::I32 {
        let mut lens = Vec::with_capacity(num_segments);
        for delta in deltas {
            let len_i32 = i32::try_from(delta).map_err(|_| {
                FireError::InvalidArgument("segment_reduce: segment length exceeds i32::MAX".into())
            })?;
            lens.push(len_i32);
        }
        Tensor::from_i32(&lens, &[num_segments], dev)
    } else {
        Tensor::from_i64(&deltas, &[num_segments], dev)
    }
}

/// Counts `true` entries `T` in contiguous 1-D `mask_flat` (`[N]`, `Bool`) and builds a 1-D index
/// tensor `[N]` mapping each `true` position to its 0-based row-major rank in `0..T` (and each
/// `false` position to `0`), running natively with zero CPU fallback on `Device::Igpu` when
/// `N <= 16_777_215`.
fn compute_masked_scatter_indices(mask_flat: &Tensor) -> FireResult<(usize, Tensor)> {
    let n = mask_flat.numel();
    let dev = mask_flat.device();
    if n == 0 {
        return Ok((0, Tensor::zeros(&[0], DType::I32, dev)?));
    }
    if dev == Device::Igpu && n <= 16_777_215 {
        return no_grad(|| -> FireResult<(usize, Tensor)> {
            let mask_i32 = mask_flat.to_dtype(DType::I32)?;
            let prefix = mask_i32.cumsum(0)?;
            let t_count = prefix.narrow(0, n - 1, 1)?.item_i64()? as usize;
            if t_count == 0 {
                return Ok((0, Tensor::zeros(&[n], DType::I32, dev)?));
            }
            let prefix_f = prefix.to_dtype(DType::F32)?;
            let one_f = Tensor::full(&[1], 1.0f32, dev)?;
            let zero_f = Tensor::full(&[1], 0.0f32, dev)?;
            let idx_f = Tensor::where_cond(mask_flat, &prefix_f.sub(&one_f)?, &zero_f)?;
            let src_idx = idx_f.to_dtype(DType::I32)?;
            Ok((t_count, src_idx))
        });
    }

    crate::record_host_fallback(dev);
    let bools = mask_flat.to_bool_vec()?;
    let mut t_count = 0usize;
    if n <= i32::MAX as usize {
        let mut idx = Vec::with_capacity(n);
        for &b in &bools {
            if b {
                idx.push(t_count as i32);
                t_count += 1;
            } else {
                idx.push(0i32);
            }
        }
        Ok((t_count, Tensor::from_i32(&idx, &[n], dev)?))
    } else {
        let mut idx = Vec::with_capacity(n);
        for &b in &bools {
            if b {
                idx.push(t_count as i64);
                t_count += 1;
            } else {
                idx.push(0i64);
            }
        }
        Ok((t_count, Tensor::from_i64(&idx, &[n], dev)?))
    }
}

/// Typed host decoding for IEEE-exact element equality in [`unique_consecutive`].
enum UniqueValues {
    Float(Vec<f64>),
    Int(Vec<i64>),
    Complex(Vec<(f64, f64)>),
}

impl UniqueValues {
    fn decode(input: &Tensor, raw_bytes: &[u8]) -> FireResult<Self> {
        let dt = input.dtype();
        if dt.is_floating_point() {
            Ok(Self::Float(decode_bytes_to_f64(raw_bytes, dt)?))
        } else if dt.is_complex() {
            Ok(Self::Complex(input.to_c128_vec()?))
        } else {
            Ok(Self::Int(decode_bytes_to_i64(raw_bytes, dt)?))
        }
    }

    #[inline]
    fn elem_eq(&self, a: usize, b: usize) -> bool {
        match self {
            // IEEE equality: -0.0 == +0.0 is true, NaN == NaN is false (matching PyTorch).
            Self::Float(v) => v[a] == v[b],
            Self::Int(v) => v[a] == v[b],
            Self::Complex(v) => v[a].0 == v[b].0 && v[a].1 == v[b].1,
        }
    }
}

// ============================================================================
// 1. Scatter / Index / Segment Reductions
// ============================================================================

/// Out-of-place scatter reduction into a copy of `input` along `dim` using `index` and `src`,
/// matching `torch.scatter_reduce(input, dim, index, src, reduce=mode, include_self=include_self)`.
///
/// Executes natively on CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta with full analytical
/// reverse-mode autograd backed by `fire_backend::run_scatter_reduce_backward`.
pub fn scatter_reduce(
    input: &Tensor,
    dim: isize,
    index: &Tensor,
    src: &Tensor,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<Tensor> {
    validate_same_device("scatter_reduce", input, index)?;
    validate_same_device("scatter_reduce", input, src)?;
    validate_same_dtype("scatter_reduce", input, src)?;
    validate_index_dtype("scatter_reduce", index)?;
    if !(input.dtype().is_floating_point() || input.dtype().is_integer()) {
        return Err(FireError::DTypeMismatch(format!(
            "scatter_reduce: expected floating-point or integer dtype, got {}",
            input.dtype()
        )));
    }
    let d_opt = input.shape().resolve_dim_or_scalar(dim)?;
    if index.rank() != input.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "scatter_reduce: index rank {} != input rank {}",
            index.rank(),
            input.rank()
        )));
    }
    if src.rank() != input.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "scatter_reduce: src rank {} != input rank {}",
            src.rank(),
            input.rank()
        )));
    }
    let d = if let Some(d) = d_opt {
        for (k, (&id, &sd)) in index.dims().iter().zip(input.dims()).enumerate() {
            if k != d && id > sd {
                return Err(FireError::ShapeMismatch(format!(
                    "scatter_reduce: index shape {} exceeds self shape {} at dim {k}",
                    index.shape(),
                    input.shape()
                )));
            }
        }
        for (k, (&id, &src_d)) in index.dims().iter().zip(src.dims()).enumerate() {
            if id > src_d {
                return Err(FireError::ShapeMismatch(format!(
                    "scatter_reduce: index shape {} exceeds src shape {} at dim {k}",
                    index.shape(),
                    src.shape()
                )));
            }
        }
        d
    } else {
        0
    };

    let buf = Tensor::with_three_views(input, index, src, |vx, vi, vs| {
        fire_backend::run_scatter_reduce(vx, d, vi, vs, mode, include_self)
    })?;
    let raw_out = Tensor::from_storage_buffer(buf, input.shape().clone(), input.dtype());

    let input_req = input.requires_grad();
    let src_req = src.requires_grad();
    let input_shape = input.shape().clone();
    let src_shape = src.shape().clone();
    let dtype = input.dtype();

    let cb: CustomBackwardCallback = Arc::new(move |saved, grad_out| {
        let [s_in, s_out, s_idx, s_src] = saved else {
            return Err(FireError::BackendError(
                "scatter_reduce backward: expected 4 saved tensors".into(),
            ));
        };
        let (gin_buf, gsrc_buf) = Tensor::with_views(
            &[grad_out, s_in, s_out, s_idx, s_src],
            |views| match views {
                [vg, vin, vout, vidx, vsrc] => fire_backend::run_scatter_reduce_backward(
                    *vg,
                    *vin,
                    *vout,
                    d,
                    *vidx,
                    *vsrc,
                    mode,
                    include_self,
                ),
                _ => Err(FireError::BackendError(
                    "scatter_reduce backward: expected 5 tensor views".into(),
                )),
            },
        )?;
        let g_in =
            input_req.then(|| Tensor::from_storage_buffer(gin_buf, input_shape.clone(), dtype));
        let g_src =
            src_req.then(|| Tensor::from_storage_buffer(gsrc_buf, src_shape.clone(), dtype));
        Ok(vec![g_in, g_src])
    });

    apply_custom_function_multi(
        &[input.clone(), src.clone()],
        raw_out.clone(),
        &[input.clone(), raw_out, index.clone(), src.clone()],
        cb,
    )
}

/// Out-of-place 1-D indexed slice reduction along `dim`, matching
/// `torch.index_reduce(input, dim, index, source, reduce=mode, include_self=include_self)`.
///
/// Expands 1-D `index` (`[K]`) to `source.shape()` via zero-copy `reshape` + `expand` and
/// delegates directly to [`scatter_reduce`] for full autograd and zero OpenCL iGPU fallback.
pub fn index_reduce(
    input: &Tensor,
    dim: isize,
    index: &Tensor,
    source: &Tensor,
    mode: ScatterReduceMode,
    include_self: bool,
) -> FireResult<Tensor> {
    validate_same_device("index_reduce", input, index)?;
    validate_same_device("index_reduce", input, source)?;
    validate_same_dtype("index_reduce", input, source)?;
    validate_index_dtype("index_reduce", index)?;
    if index.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "index_reduce: index must be 1-D, got {}",
            index.shape()
        )));
    }
    let k = index.dims()[0];
    let Some(d) = input.shape().resolve_dim_or_scalar(dim)? else {
        if source.rank() != 1 || source.dims()[0] != k {
            return Err(FireError::ShapeMismatch(format!(
                "index_reduce: source shape {} incompatible with 0-D input and index len {k}",
                source.shape()
            )));
        }
        return input
            .unsqueeze(0)?
            .scatter_reduce(0, index, source, mode, include_self)?
            .squeeze_dim(0);
    };

    if source.rank() != input.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "index_reduce: source rank {} != input rank {}",
            source.rank(),
            input.rank()
        )));
    }
    for ax in 0..input.rank() {
        let expected = if ax == d { k } else { input.dims()[ax] };
        if source.dims()[ax] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "index_reduce: source shape {} expected size {expected} at dim {ax} for input {}",
                source.shape(),
                input.shape()
            )));
        }
    }

    let mut idx_shape = vec![1usize; input.rank()];
    idx_shape[d] = k;
    let expanded_idx = no_grad(|| index.reshape(&idx_shape)?.expand(source.dims()))?;
    input.scatter_reduce(d as isize, &expanded_idx, source, mode, include_self)
}

/// Variable-length segmented reduction along `axis` parameterized by either `lengths` (`[S]`) or
/// monotonic `offsets` (`[S + 1]`), matching `torch.segment_reduce`.
///
/// Executes natively on CPU, OpenCL iGPU (`cpu_fallback_ops == 0`), and Meta with full analytical
/// reverse-mode autograd backed by `fire_backend::run_segment_reduce_backward`.
pub fn segment_reduce(
    input: &Tensor,
    mode: SegmentReduceMode,
    lengths: Option<&Tensor>,
    offsets: Option<&Tensor>,
    axis: isize,
    initial: Option<f64>,
) -> FireResult<Tensor> {
    if !(input.dtype().is_floating_point() || input.dtype().is_integer()) {
        return Err(FireError::DTypeMismatch(format!(
            "segment_reduce: expected floating-point or integer dtype, got {}",
            input.dtype()
        )));
    }
    let d = input.shape().resolve_dim(axis)?;
    let lengths_t = match (lengths, offsets) {
        (Some(len_t), None) => {
            validate_same_device("segment_reduce", input, len_t)?;
            validate_index_dtype("segment_reduce", len_t)?;
            if len_t.rank() != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "segment_reduce: lengths must be 1-D, got {}",
                    len_t.shape()
                )));
            }
            len_t.clone()
        }
        (None, Some(off_t)) => {
            validate_same_device("segment_reduce", input, off_t)?;
            offsets_to_lengths(off_t, input.dims()[d])?
        }
        (Some(_), Some(_)) => {
            return Err(FireError::InvalidArgument(
                "segment_reduce: cannot specify both lengths and offsets".into(),
            ));
        }
        (None, None) => {
            return Err(FireError::InvalidArgument(
                "segment_reduce: exactly one of lengths or offsets must be provided".into(),
            ));
        }
    };

    let lengths_vec: Vec<usize> = if input.device() == Device::Meta {
        let s = lengths_t.dims()[0];
        let mut v = vec![0usize; s];
        if s > 0 {
            v[0] = input.dims()[d];
        }
        v
    } else {
        match lengths_t.dtype() {
            DType::I32 => lengths_t
                .to_i32_vec()?
                .into_iter()
                .map(|x| {
                    usize::try_from(x).map_err(|_| {
                        FireError::InvalidArgument(format!(
                            "segment_reduce: length must be non-negative, got {x}"
                        ))
                    })
                })
                .collect::<FireResult<Vec<_>>>()?,
            DType::I64 => lengths_t
                .to_i64_vec()?
                .into_iter()
                .map(|x| {
                    usize::try_from(x).map_err(|_| {
                        FireError::InvalidArgument(format!(
                            "segment_reduce: length must be non-negative, got {x}"
                        ))
                    })
                })
                .collect::<FireResult<Vec<_>>>()?,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "segment_reduce: lengths must be I32 or I64, got {other}"
                )));
            }
        }
    };

    let (out_shape, out_buf) = input
        .with_view(|vd| fire_backend::run_segment_reduce(vd, &lengths_vec, d, mode, initial))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, input.dtype());

    let data_shape = input.shape().clone();
    let dtype = input.dtype();
    let lengths_arc = Arc::new(lengths_vec);
    let cb: CustomBackwardCallback = Arc::new(move |saved, grad_out| {
        let [s_data, s_out] = saved else {
            return Err(FireError::BackendError(
                "segment_reduce backward: expected 2 saved tensors".into(),
            ));
        };
        let gdata_buf = Tensor::with_views(&[grad_out, s_data, s_out], |views| match views {
            [vg, vd, vo] => fire_backend::run_segment_reduce_backward(
                *vg,
                *vd,
                *vo,
                &lengths_arc,
                d,
                mode,
                initial,
            ),
            _ => Err(FireError::BackendError(
                "segment_reduce backward: expected 3 tensor views".into(),
            )),
        })?;
        Ok(vec![Some(Tensor::from_storage_buffer(
            gdata_buf,
            data_shape.clone(),
            dtype,
        ))])
    });

    apply_custom_function_multi(
        std::slice::from_ref(input),
        raw_out.clone(),
        &[input.clone(), raw_out],
        cb,
    )
}

/// Gathers elements from `input` treated as a flat 1-D tensor at flat positions `index`
/// (normalizing negative indices and strictly bounds-checking), returning a tensor with
/// `index.shape()`, matching `torch.take`.
///
/// Differentiable via flat `scatter_add` backward with zero OpenCL iGPU host fallback.
pub fn take(input: &Tensor, index: &Tensor) -> FireResult<Tensor> {
    validate_same_device("take", input, index)?;
    validate_index_dtype("take", index)?;
    let n = input.numel();
    let k = index.numel();
    if n == 0 && k > 0 {
        return Err(FireError::OutOfBounds(format!(
            "take: cannot index into empty tensor (numel=0) with {k} indices"
        )));
    }
    if input.dtype().is_complex() {
        let re = input.real()?.take(index)?;
        let im = input.imag()?.take(index)?;
        return crate::ops::complex_fft::complex(&re, &im);
    }
    let flat_in = input.reshape(&[n])?;
    let flat_idx = no_grad(|| index.reshape(&[k]))?;
    let gathered = flat_in.take_along_dim(&flat_idx, 0)?;
    if gathered.dims() == index.dims() {
        Ok(gathered)
    } else {
        gathered.reshape(index.dims())
    }
}

/// Out-of-place flat indexed write or accumulation into a copy of `input` at flat positions
/// `index` from `source`, matching `torch.put(input, index, source, accumulate=accumulate)`.
///
/// Supports negative flat indices with strict `OutOfBounds` checking, exact autograd backward
/// (including final-winner masking for duplicate indices when `accumulate == false`), and
/// native OpenCL iGPU execution (`cpu_fallback_ops == 0`).
pub fn put(
    input: &Tensor,
    index: &Tensor,
    source: &Tensor,
    accumulate: bool,
) -> FireResult<Tensor> {
    validate_same_device("put", input, index)?;
    validate_same_device("put", input, source)?;
    validate_same_dtype("put", input, source)?;
    validate_index_dtype("put", index)?;
    let k = index.numel();
    if k != source.numel() {
        return Err(FireError::ShapeMismatch(format!(
            "put: index numel ({k}) must match source numel ({})",
            source.numel()
        )));
    }
    let n = input.numel();
    if n == 0 && k > 0 {
        return Err(FireError::OutOfBounds(format!(
            "put: cannot put {k} elements into empty tensor (numel=0)"
        )));
    }
    if input.dtype().is_complex() {
        let re = input.real()?.put(index, &source.real()?, accumulate)?;
        let im = input.imag()?.put(index, &source.imag()?, accumulate)?;
        return crate::ops::complex_fft::complex(&re, &im);
    }

    let norm_idx = normalize_flat_indices(index, n, "put")?;

    if accumulate {
        let flat_in = input.reshape(&[n])?;
        let flat_src = source.reshape(&[k])?;
        let flat_out = flat_in.scatter_add(0, &norm_idx, &flat_src)?;
        return if flat_out.dims() == input.dims() {
            Ok(flat_out)
        } else {
            flat_out.reshape(input.dims())
        };
    }

    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let flat_in = input.reshape(&[n])?;
        let flat_src = source.reshape(&[k])?;
        let flat_out = flat_in.scatter(0, &norm_idx, &flat_src)?;
        if flat_out.dims() == input.dims() {
            Ok(flat_out)
        } else {
            flat_out.reshape(input.dims())
        }
    })?;

    let input_req = input.requires_grad();
    let src_req = source.requires_grad();
    let in_shape = input.shape().clone();
    let src_shape = source.shape().clone();

    let cb: CustomBackwardCallback = Arc::new(move |saved, grad_out| {
        let [s_idx] = saved else {
            return Err(FireError::BackendError(
                "put backward: expected 1 saved index tensor".into(),
            ));
        };
        let grad_flat = grad_out.reshape(&[n])?;
        let g_in = if !input_req {
            None
        } else if k == 0 {
            Some(grad_out.clone())
        } else {
            Some(
                grad_flat
                    .scatter_scalar(0, s_idx, 0.0)?
                    .reshape(in_shape.dims())?,
            )
        };
        let g_src = if !src_req {
            None
        } else if k == 0 {
            Some(Tensor::zeros(
                src_shape.dims(),
                grad_out.dtype(),
                grad_out.device(),
            )?)
        } else if grad_out.device() == Device::Meta {
            Some(
                grad_flat
                    .take_along_dim(s_idx, 0)?
                    .reshape(src_shape.dims())?,
            )
        } else {
            let dev = grad_out.device();
            // Compute the exact last-writer mask so duplicate indices route gradients only to
            // the winning source position (deterministically matching CPU forward semantics).
            let not_winner = no_grad(|| -> FireResult<Tensor> {
                let pos_dt = if dev == Device::Igpu && k <= 16_777_215 {
                    DType::F32
                } else {
                    DType::F64
                };
                let pos = Tensor::arange(0.0, k as f64, 1.0, pos_dt, dev)?;
                let init = Tensor::full_with_dtype(&[n], -1.0, pos_dt, dev)?;
                let last_writer =
                    init.scatter_reduce(0, s_idx, &pos, ScatterReduceMode::Amax, true)?;
                let winner_at_k = last_writer.take_along_dim(s_idx, 0)?;
                winner_at_k.ne_tensor(&pos)
            })?;
            let gathered = grad_flat.take_along_dim(s_idx, 0)?;
            let masked = gathered.masked_fill(&not_winner, 0.0)?;
            Some(masked.reshape(src_shape.dims())?)
        };
        Ok(vec![g_in, g_src])
    });

    apply_custom_function_multi(&[input.clone(), source.clone()], raw_out, &[norm_idx], cb)
}

/// In-place flat indexed write or accumulation into `input`, bumping storage version and
/// enforcing in-place autograd/inference/read-only safety guards, matching `Tensor.put_`.
pub fn put_(
    input: &mut Tensor,
    index: &Tensor,
    source: &Tensor,
    accumulate: bool,
) -> FireResult<()> {
    input.ensure_inplace_allowed("put_")?;
    let out = no_grad(|| input.put(index, source, accumulate))?;
    input.copy_(&out)
}

/// Copies elements from `source` into positions of a copy of `input` where broadcasted `Bool`
/// `mask` is `true` in row-major order, matching `torch.masked_scatter`.
///
/// Validates `source.numel() >= mask.true_count()`, provides exact analytical autograd for both
/// `input` and `source` (including higher-order `create_graph = true`), and runs natively on
/// OpenCL iGPU with zero host CPU fallback.
pub fn masked_scatter(input: &Tensor, mask: &Tensor, source: &Tensor) -> FireResult<Tensor> {
    validate_same_device("masked_scatter", input, mask)?;
    validate_same_device("masked_scatter", input, source)?;
    validate_same_dtype("masked_scatter", input, source)?;
    if mask.dtype() != DType::Bool {
        return Err(FireError::DTypeMismatch(format!(
            "masked_scatter: expected Bool mask, got {}",
            mask.dtype()
        )));
    }
    let mask_bcast = no_grad(|| mask.expand(input.dims()))?;
    if input.dtype().is_complex() {
        let re = input.real()?.masked_scatter(&mask_bcast, &source.real()?)?;
        let im = input.imag()?.masked_scatter(&mask_bcast, &source.imag()?)?;
        return crate::ops::complex_fft::complex(&re, &im);
    }

    let n = input.numel();
    if input.device() == Device::Meta {
        let raw_out = Tensor::zeros(input.dims(), input.dtype(), Device::Meta)?;
        let input_req = input.requires_grad();
        let src_req = source.requires_grad();
        let src_shape = source.shape().clone();
        let cb: CustomBackwardCallback = Arc::new(move |_saved, grad_out| {
            let g_in = input_req.then(|| grad_out.clone());
            let g_src = if src_req {
                Some(Tensor::zeros(
                    src_shape.dims(),
                    grad_out.dtype(),
                    Device::Meta,
                )?)
            } else {
                None
            };
            Ok(vec![g_in, g_src])
        });
        return apply_custom_function_multi(&[input.clone(), source.clone()], raw_out, &[], cb);
    }

    let mask_flat = no_grad(|| mask_bcast.contiguous()?.reshape(&[n]))?;
    let (t_count, src_idx) = compute_masked_scatter_indices(&mask_flat)?;
    if source.numel() < t_count {
        return Err(FireError::InvalidArgument(format!(
            "masked_scatter: number of elements of source ({}) is less than number of true entries in mask ({t_count})",
            source.numel()
        )));
    }

    if t_count == 0 {
        let raw_out = no_grad(|| input.clone_tensor())?;
        let input_req = input.requires_grad();
        let src_req = source.requires_grad();
        let src_shape = source.shape().clone();
        let cb: CustomBackwardCallback = Arc::new(move |_saved, grad_out| {
            let g_in = input_req.then(|| grad_out.clone());
            let g_src = if src_req {
                Some(Tensor::zeros(
                    src_shape.dims(),
                    grad_out.dtype(),
                    grad_out.device(),
                )?)
            } else {
                None
            };
            Ok(vec![g_in, g_src])
        });
        return apply_custom_function_multi(&[input.clone(), source.clone()], raw_out, &[], cb);
    }

    // Differentiable zero-fallback composition:
    //   gathered[i] = source_flat[src_idx[i]] (src_idx[i] = prefix[i]-1 when mask[i], else 0)
    //   out_flat    = where(mask_flat, gathered, input_flat)
    // Backward automatically yields:
    //   grad_input  = where(mask, 0, grad_out)
    //   grad_source = scatter_add(zeros_like(source_flat), src_idx, where(mask_flat, grad_out_flat, 0))
    let src_flat = source.reshape(&[source.numel()])?;
    let gathered = src_flat.take_along_dim(&src_idx, 0)?;
    let flat_in = input.reshape(&[n])?;
    let out_flat = Tensor::where_cond(&mask_flat, &gathered, &flat_in)?;
    if out_flat.dims() == input.dims() {
        Ok(out_flat)
    } else {
        out_flat.reshape(input.dims())
    }
}

/// Eliminates consecutive duplicate elements (flattened when `dim` is `None`, or slices along `d`
/// when `dim` is `Some(d)`), returning `(output, inverse_indices: I64, counts: I64)`, matching
/// `torch.unique_consecutive`.
pub fn unique_consecutive(
    input: &Tensor,
    return_inverse: bool,
    return_counts: bool,
    dim: Option<isize>,
) -> FireResult<(Tensor, Option<Tensor>, Option<Tensor>)> {
    if input.device() == Device::Meta {
        return Err(FireError::InvalidArgument(
            "unique_consecutive() is not supported on Meta device".into(),
        ));
    }
    let dt = input.dtype();
    let dev = input.device();
    let elem_size = dt.byte_size();

    let Some(raw_dim) = dim else {
        let numel = input.numel();
        if numel == 0 {
            let out = Tensor::zeros(&[0], dt, dev)?;
            let inv = if return_inverse {
                Some(Tensor::zeros(input.dims(), DType::I64, dev)?)
            } else {
                None
            };
            let cnt = if return_counts {
                Some(Tensor::zeros(&[0], DType::I64, dev)?)
            } else {
                None
            };
            return Ok((out, inv, cnt));
        }

        crate::record_host_fallback(dev);
        let raw_bytes = input.to_bytes()?;
        let decoded = UniqueValues::decode(input, &raw_bytes)?;

        let mut kept: Vec<usize> = Vec::with_capacity(numel);
        let mut inv: Vec<i64> = if return_inverse {
            vec![0i64; numel]
        } else {
            Vec::new()
        };
        let mut counts: Vec<i64> = Vec::new();

        kept.push(0);
        counts.push(1);
        let mut last_kept = 0usize;
        for i in 1..numel {
            if decoded.elem_eq(i, last_kept) {
                let run = kept.len() - 1;
                if let Some(slot) = inv.get_mut(i) {
                    *slot = run as i64;
                }
                counts[run] += 1;
            } else {
                let run = kept.len();
                kept.push(i);
                last_kept = i;
                if let Some(slot) = inv.get_mut(i) {
                    *slot = run as i64;
                }
                counts.push(1);
            }
        }

        let mut out_bytes = Vec::with_capacity(checked_byte_len(kept.len(), dt)?);
        for &idx in &kept {
            let start = idx * elem_size;
            let end = start + elem_size;
            let chunk = raw_bytes.get(start..end).ok_or_else(|| {
                FireError::OutOfBounds(
                    "unique_consecutive: element byte offset out of bounds".into(),
                )
            })?;
            out_bytes.extend_from_slice(chunk);
        }

        let out = Tensor::from_bytes(&out_bytes, &[kept.len()], dt, dev)?;
        let inv_t = if return_inverse {
            Some(Tensor::from_i64(&inv, input.dims(), dev)?)
        } else {
            None
        };
        let cnt_t = if return_counts {
            Some(Tensor::from_i64(&counts, &[counts.len()], dev)?)
        } else {
            None
        };
        return Ok((out, inv_t, cnt_t));
    };

    let d = input.shape().resolve_dim(raw_dim)?;
    let axis_len = input.dims()[d];
    if input
        .dims()
        .iter()
        .enumerate()
        .any(|(ax, &sz)| ax != d && sz == 0)
    {
        return Err(FireError::InvalidArgument(format!(
            "unique_consecutive(): cannot apply unique along dim {d} when another dimension has size 0 (shape {})",
            input.shape()
        )));
    }
    if axis_len == 0 {
        let out = input.clone_tensor()?;
        let inv = if return_inverse {
            Some(Tensor::zeros(&[0], DType::I64, dev)?)
        } else {
            None
        };
        let cnt = if return_counts {
            Some(Tensor::zeros(&[0], DType::I64, dev)?)
        } else {
            None
        };
        return Ok((out, inv, cnt));
    }

    crate::record_host_fallback(dev);
    let raw_bytes = input.to_bytes()?;
    let decoded = UniqueValues::decode(input, &raw_bytes)?;
    let outer: usize = input.dims()[..d].iter().copied().product();
    let inner: usize = input.dims()[d + 1..].iter().copied().product();

    let slices_equal = |s1: usize, s2: usize| -> bool {
        for o in 0..outer {
            let base1 = (o * axis_len + s1) * inner;
            let base2 = (o * axis_len + s2) * inner;
            for i in 0..inner {
                if !decoded.elem_eq(base1 + i, base2 + i) {
                    return false;
                }
            }
        }
        true
    };

    let mut kept: Vec<usize> = Vec::with_capacity(axis_len);
    let mut inv: Vec<i64> = if return_inverse {
        vec![0i64; axis_len]
    } else {
        Vec::new()
    };
    let mut counts: Vec<i64> = Vec::new();

    kept.push(0);
    counts.push(1);
    let mut last_kept = 0usize;
    for s in 1..axis_len {
        if slices_equal(s, last_kept) {
            let run = kept.len() - 1;
            if let Some(slot) = inv.get_mut(s) {
                *slot = run as i64;
            }
            counts[run] += 1;
        } else {
            let run = kept.len();
            kept.push(s);
            last_kept = s;
            if let Some(slot) = inv.get_mut(s) {
                *slot = run as i64;
            }
            counts.push(1);
        }
    }

    let mut out_dims = input.dims().to_vec();
    out_dims[d] = kept.len();
    let out_numel = Shape::try_new(&out_dims)?.checked_numel()?;
    let inner_bytes = inner.checked_mul(elem_size).ok_or_else(|| {
        FireError::InvalidArgument("unique_consecutive: inner byte length overflow".into())
    })?;
    let mut out_bytes = Vec::with_capacity(checked_byte_len(out_numel, dt)?);
    for o in 0..outer {
        for &s in &kept {
            let start = (o * axis_len + s) * inner_bytes;
            let end = start + inner_bytes;
            let slice = raw_bytes.get(start..end).ok_or_else(|| {
                FireError::OutOfBounds("unique_consecutive: slice byte offset out of bounds".into())
            })?;
            out_bytes.extend_from_slice(slice);
        }
    }

    let out = Tensor::from_bytes(&out_bytes, &out_dims, dt, dev)?;
    let inv_t = if return_inverse {
        Some(Tensor::from_i64(&inv, &[axis_len], dev)?)
    } else {
        None
    };
    let cnt_t = if return_counts {
        Some(Tensor::from_i64(&counts, &[counts.len()], dev)?)
    } else {
        None
    };
    Ok((out, inv_t, cnt_t))
}

// ============================================================================
// 2. Functional View-Scatters
// ============================================================================

/// Out-of-place inverse of [`Tensor::select`]: replaces slice `index` along `dim` in a copy of
/// `input` with `src`, matching `torch.select_scatter`.
///
/// Implemented purely via `narrow` + `unsqueeze` + `cat` for exact first- and higher-order
/// autograd and zero OpenCL iGPU fallback.
pub fn select_scatter(
    input: &Tensor,
    src: &Tensor,
    dim: isize,
    index: isize,
) -> FireResult<Tensor> {
    validate_same_device("select_scatter", input, src)?;
    validate_same_dtype("select_scatter", input, src)?;
    if input.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "select_scatter() cannot be applied to a 0-dim tensor".into(),
        ));
    }
    let d = input.shape().resolve_dim(dim)?;
    let dim_size = input.dims()[d];
    let size_i128 = dim_size as i128;
    let idx_i128 = index as i128;
    if idx_i128 < -size_i128 || idx_i128 >= size_i128 {
        return Err(FireError::OutOfBounds(format!(
            "select_scatter(): index {index} out of range for dimension {d} of size {dim_size}"
        )));
    }
    let idx = if idx_i128 < 0 {
        (idx_i128 + size_i128) as usize
    } else {
        idx_i128 as usize
    };

    let mut expected_dims = input.dims().to_vec();
    expected_dims.remove(d);
    if src.dims() != expected_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "select_scatter(): expected src shape {expected_dims:?} for input {} dim {d}, got {}",
            input.shape(),
            src.shape()
        )));
    }

    if input.dtype().is_complex() {
        return input
            .view_as_real()?
            .select_scatter(&src.view_as_real()?, d as isize, idx as isize)?
            .view_as_complex();
    }

    let src_slice = src.unsqueeze(d as isize)?;
    if dim_size == 1 {
        // Keep `input` connected to the autograd graph via a zero-length narrow so `grad_input`
        // receives exact zeros rather than disconnecting `input`.
        let empty_in = input.narrow(d as isize, 0, 0)?;
        return Tensor::cat(&[&empty_in, &src_slice], d as isize);
    }

    let mut parts: Vec<Tensor> = Vec::with_capacity(3);
    if idx > 0 {
        parts.push(input.narrow(d as isize, 0, idx)?);
    }
    parts.push(src_slice);
    if idx + 1 < dim_size {
        parts.push(input.narrow(d as isize, idx + 1, dim_size - idx - 1)?);
    }
    let refs: Vec<&Tensor> = parts.iter().collect();
    Tensor::cat(&refs, d as isize)
}

/// Out-of-place inverse of [`Tensor::slice`]: replaces slice `[start:end:step]` along `dim` in a
/// copy of `input` with `src`, matching `torch.slice_scatter`.
///
/// Uses `narrow` + `cat` when `step == 1` and `index_copy` when `step > 1`, delivering exact
/// first- and higher-order autograd with zero OpenCL iGPU fallback.
pub fn slice_scatter(
    input: &Tensor,
    src: &Tensor,
    dim: isize,
    start: Option<isize>,
    end: Option<isize>,
    step: usize,
) -> FireResult<Tensor> {
    validate_same_device("slice_scatter", input, src)?;
    validate_same_dtype("slice_scatter", input, src)?;
    if input.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "slice_scatter() cannot be applied to a 0-dim tensor".into(),
        ));
    }
    if step == 0 {
        return Err(FireError::InvalidArgument(
            "slice_scatter(): step must be >= 1".into(),
        ));
    }
    let d = input.shape().resolve_dim(dim)?;
    let dim_size = input.dims()[d];
    let size = dim_size as i128;
    let resolve_bound = |bound: Option<isize>, default: i128| -> usize {
        let mut v = bound.map_or(default, |b| b as i128);
        if v < 0 {
            v += size;
        }
        v.clamp(0, size) as usize
    };
    let start_val = resolve_bound(start, 0);
    let end_val = resolve_bound(end, size).max(start_val);
    let slice_len = (end_val - start_val).div_ceil(step);

    let mut expected_dims = input.dims().to_vec();
    expected_dims[d] = slice_len;
    if src.dims() != expected_dims.as_slice() {
        return Err(FireError::ShapeMismatch(format!(
            "slice_scatter(): expected src shape {expected_dims:?} for input {} slice [{start_val}:{end_val}:{step}] along dim {d}, got {}",
            input.shape(),
            src.shape()
        )));
    }

    if input.dtype().is_complex() {
        return input
            .view_as_real()?
            .slice_scatter(&src.view_as_real()?, d as isize, start, end, step)?
            .view_as_complex();
    }

    if step == 1 {
        if slice_len == 0 {
            return Tensor::cat(&[input, src], d as isize);
        }
        if slice_len == dim_size {
            let empty_in = input.narrow(d as isize, 0, 0)?;
            return Tensor::cat(&[&empty_in, src], d as isize);
        }
        let mut parts: Vec<Tensor> = Vec::with_capacity(3);
        if start_val > 0 {
            parts.push(input.narrow(d as isize, 0, start_val)?);
        }
        parts.push(src.clone());
        if end_val < dim_size {
            parts.push(input.narrow(d as isize, end_val, dim_size - end_val)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        return Tensor::cat(&refs, d as isize);
    }

    let idx_dt = if dim_size <= i32::MAX as usize {
        DType::I32
    } else {
        DType::I64
    };
    let idx_t = if slice_len == 0 {
        Tensor::zeros(&[0], idx_dt, input.device())?
    } else {
        let start_i64 = i64::try_from(start_val).map_err(|_| {
            FireError::InvalidArgument("slice_scatter(): start exceeds i64::MAX".into())
        })?;
        let end_i64 = i64::try_from(end_val).map_err(|_| {
            FireError::InvalidArgument("slice_scatter(): end exceeds i64::MAX".into())
        })?;
        let step_i64 = i64::try_from(step).map_err(|_| {
            FireError::InvalidArgument("slice_scatter(): step exceeds i64::MAX".into())
        })?;
        Tensor::arange_i64(start_i64, end_i64, step_i64, idx_dt, input.device())?
    };
    input.index_copy(d as isize, &idx_t, src)
}

/// Out-of-place inverse of [`Tensor::diagonal`]: scatters `src` onto the `(dim1, dim2)` diagonal
/// at `offset` inside a copy of `input`, matching `torch.diagonal_scatter`.
///
/// Runs natively on CPU, OpenCL iGPU (`cpu_fallback_ops == 0` via strided device `copy_`), and
/// Meta with exact first- and higher-order analytical autograd.
pub fn diagonal_scatter(
    input: &Tensor,
    src: &Tensor,
    offset: isize,
    dim1: isize,
    dim2: isize,
) -> FireResult<Tensor> {
    validate_same_device("diagonal_scatter", input, src)?;
    validate_same_dtype("diagonal_scatter", input, src)?;
    if input.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "diagonal_scatter() requires a tensor with at least 2 dimensions, got shape {}",
            input.shape()
        )));
    }
    let d1 = input.shape().resolve_dim(dim1)?;
    let d2 = input.shape().resolve_dim(dim2)?;
    if d1 == d2 {
        return Err(FireError::InvalidArgument(format!(
            "diagonal_scatter(): dim1 ({dim1}) and dim2 ({dim2}) cannot be identical"
        )));
    }
    let expected_diag = no_grad(|| input.diagonal(offset, d1 as isize, d2 as isize))?;
    if src.shape() != expected_diag.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "diagonal_scatter(): expected src shape {} for input {} diagonal(offset={offset}, dim1={d1}, dim2={d2}), got {}",
            expected_diag.shape(),
            input.shape(),
            src.shape()
        )));
    }

    if input.dtype().is_complex() {
        let re = input
            .real()?
            .diagonal_scatter(&src.real()?, offset, d1 as isize, d2 as isize)?;
        let im = input
            .imag()?
            .diagonal_scatter(&src.imag()?, offset, d1 as isize, d2 as isize)?;
        return crate::ops::complex_fft::complex(&re, &im);
    }

    let raw_out = no_grad(|| -> FireResult<Tensor> {
        let out = input.clone_tensor()?;
        if src.numel() > 0 {
            let diag_view = out.diagonal(offset, d1 as isize, d2 as isize)?;
            diag_view.copy_(src)?;
        }
        Ok(out)
    })?;

    let input_req = input.requires_grad();
    let src_req = src.requires_grad();
    let src_shape = src.shape().clone();

    let cb: CustomBackwardCallback = Arc::new(move |_saved, grad_out| {
        let g_in = if input_req {
            let zeros_diag = Tensor::zeros(src_shape.dims(), grad_out.dtype(), grad_out.device())?;
            Some(grad_out.diagonal_scatter(&zeros_diag, offset, d1 as isize, d2 as isize)?)
        } else {
            None
        };
        let g_src = if src_req {
            Some(
                grad_out
                    .diagonal(offset, d1 as isize, d2 as isize)?
                    .contiguous()?,
            )
        } else {
            None
        };
        Ok(vec![g_in, g_src])
    });

    apply_custom_function_multi(&[input.clone(), src.clone()], raw_out, &[], cb)
}

// ============================================================================
// 3. BLAS & Tensor Contraction Ops
// ============================================================================

/// Strict 3-D batched matrix multiplication `[B, M, K] @ [B, K, N] -> [B, M, N]` without batch
/// broadcasting, matching `torch.bmm`.
pub fn bmm(input: &Tensor, mat2: &Tensor) -> FireResult<Tensor> {
    validate_same_device("bmm", input, mat2)?;
    if input.rank() != 3 || mat2.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "bmm(): expected two 3D tensors [B, M, K] and [B, K, N], got {} and {}",
            input.shape(),
            mat2.shape()
        )));
    }
    if input.dims()[0] != mat2.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "bmm(): batch size mismatch ({} vs {})",
            input.shape(),
            mat2.shape()
        )));
    }
    if input.dims()[2] != mat2.dims()[1] {
        return Err(FireError::ShapeMismatch(format!(
            "bmm(): inner dimension mismatch ({} vs {})",
            input.shape(),
            mat2.shape()
        )));
    }
    input.matmul(mat2)
}

/// Batched matrix multiply-add `beta * input + alpha * (batch1 @ batch2)` with `beta == 0.0`
/// short-circuiting so NaNs in `input` do not pollute the output, matching `torch.baddbmm`.
pub fn baddbmm(
    input: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("baddbmm", input, batch1)?;
    validate_same_device("baddbmm", batch1, batch2)?;
    let is_complex =
        input.dtype().is_complex() || batch1.dtype().is_complex() || batch2.dtype().is_complex();
    let (bias, b1, b2) = if is_complex {
        validate_same_dtype("baddbmm", input, batch1)?;
        validate_same_dtype("baddbmm", batch1, batch2)?;
        (input.clone(), batch1.clone(), batch2.clone())
    } else {
        let bias = autocast_low_precision(input)?;
        let b1 = autocast_low_precision(batch1)?;
        let b2 = autocast_low_precision(batch2)?;
        validate_same_dtype("baddbmm", &bias, &b1)?;
        validate_same_dtype("baddbmm", &b1, &b2)?;
        validate_float_dtype("baddbmm", &bias)?;
        (bias, b1, b2)
    };

    let prod = b1.bmm(&b2)?;
    let bcast = Shape::broadcast(bias.shape(), prod.shape())?;
    if bcast != *prod.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "baddbmm(): input shape {} cannot broadcast to output shape {}",
            bias.shape(),
            prod.shape()
        )));
    }
    let rhs = scale_tensor_f64(&prod, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && bias.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((bias, rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(&bias, beta)?;
    lhs.add(&rhs)
}

/// Strict 2-D matrix multiplication `[M, K] @ [K, N] -> [M, N]`, matching `torch.mm`.
pub fn mm(input: &Tensor, mat2: &Tensor) -> FireResult<Tensor> {
    validate_same_device("mm", input, mat2)?;
    if input.rank() != 2 || mat2.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "mm(): expected two 2D tensors [M, K] and [K, N], got {} and {}",
            input.shape(),
            mat2.shape()
        )));
    }
    if input.dims()[1] != mat2.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "mm(): inner dimension mismatch ({} vs {})",
            input.shape(),
            mat2.shape()
        )));
    }
    input.matmul(mat2)
}

/// Strict 2-D matrix-vector product `[M, K] @ [K] -> [M]`, matching `torch.mv`.
pub fn mv(input: &Tensor, vec: &Tensor) -> FireResult<Tensor> {
    validate_same_device("mv", input, vec)?;
    if input.rank() != 2 || vec.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "mv(): expected 2D matrix and 1D vector, got {} and {}",
            input.shape(),
            vec.shape()
        )));
    }
    if input.dims()[1] != vec.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "mv(): size mismatch ({} vs {})",
            input.shape(),
            vec.shape()
        )));
    }
    input.matmul(&vec.unsqueeze(1)?)?.squeeze_dim(1)
}

/// Strict 1-D inner product `sum(input * other)` WITHOUT conjugating `input` for complex inputs,
/// matching `torch.dot`.
pub fn dot(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_device("dot", input, other)?;
    validate_same_dtype("dot", input, other)?;
    if input.rank() != 1 || other.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "dot(): expected two 1D tensors, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }
    if input.dims()[0] != other.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "dot(): inconsistent tensor size ({} vs {})",
            input.shape(),
            other.shape()
        )));
    }
    let dt = input.dtype();
    if dt.is_floating_point() {
        return input.mul(other)?.sum_dims(&[], false);
    }
    if dt.is_complex() {
        return input
            .mul(other)?
            .view_as_real()?
            .sum_dim(0, false)?
            .view_as_complex();
    }
    if dt.is_integer() {
        if input.device() == Device::Meta {
            return Tensor::zeros(&[], dt, Device::Meta);
        }
        crate::record_host_fallback(input.device());
        let a = decode_bytes_to_i64(&input.to_bytes()?, dt)?;
        let b = decode_bytes_to_i64(&other.to_bytes()?, dt)?;
        let acc = a
            .iter()
            .zip(&b)
            .fold(0i64, |sum, (&x, &y)| sum.wrapping_add(x.wrapping_mul(y)));
        let (pat, width) = encode_scalar_i64(acc, dt);
        return Tensor::from_bytes(&pat[..width], &[], dt, input.device());
    }
    Err(FireError::DTypeMismatch(format!(
        "dot(): unsupported dtype {dt}"
    )))
}

/// Strict 1-D Hermitian inner product: delegates to [`dot`] for real/integer tensors and computes
/// `sum(input.conj() * other)` (conjugating `input`) for `Complex64`/`Complex128`, matching
/// `torch.vdot`.
pub fn vdot(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_device("vdot", input, other)?;
    validate_same_dtype("vdot", input, other)?;
    if input.rank() != 1 || other.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "vdot(): expected two 1D tensors, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }
    if input.dims()[0] != other.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "vdot(): inconsistent tensor size ({} vs {})",
            input.shape(),
            other.shape()
        )));
    }
    if input.dtype().is_complex() {
        input.conj()?.dot(other)
    } else {
        input.dot(other)
    }
}

fn inner_integer(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_dtype("inner", input, other)?;
    let dt = input.dtype();
    let dev = input.device();
    let ra = input.rank();
    let rb = other.rank();

    if ra == 0 || rb == 0 {
        let out_dims = if ra == 0 { other.dims() } else { input.dims() };
        let out_shape = Shape::try_new(out_dims)?;
        let out_numel = out_shape.checked_numel()?;
        if dev == Device::Meta || out_numel == 0 {
            return Tensor::zeros(out_dims, dt, dev);
        }
        crate::record_host_fallback(dev);
        let a = decode_bytes_to_i64(&input.to_bytes()?, dt)?;
        let b = decode_bytes_to_i64(&other.to_bytes()?, dt)?;
        let mut out_bytes = Vec::with_capacity(checked_byte_len(out_numel, dt)?);
        if ra == 0 {
            let s = a[0];
            for &v in &b {
                let (pat, w) = encode_scalar_i64(s.wrapping_mul(v), dt);
                out_bytes.extend_from_slice(&pat[..w]);
            }
        } else {
            let s = b[0];
            for &v in &a {
                let (pat, w) = encode_scalar_i64(v.wrapping_mul(s), dt);
                out_bytes.extend_from_slice(&pat[..w]);
            }
        }
        return Tensor::from_bytes(&out_bytes, out_dims, dt, dev);
    }

    let k = input.dims()[ra - 1];
    if k != other.dims()[rb - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "inner(): last dimensions must match, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }

    let mut out_dims = Vec::with_capacity(ra + rb - 2);
    out_dims.extend_from_slice(&input.dims()[..ra - 1]);
    out_dims.extend_from_slice(&other.dims()[..rb - 1]);
    let out_shape = Shape::try_new(&out_dims)?;
    let out_numel = out_shape.checked_numel()?;
    let m: usize = input.dims()[..ra - 1].iter().copied().product();
    let n: usize = other.dims()[..rb - 1].iter().copied().product();

    if dev == Device::Meta || out_numel == 0 || k == 0 {
        return Tensor::zeros(&out_dims, dt, dev);
    }

    crate::record_host_fallback(dev);
    let a = decode_bytes_to_i64(&input.to_bytes()?, dt)?;
    let b = decode_bytes_to_i64(&other.to_bytes()?, dt)?;
    let mut out_bytes = Vec::with_capacity(checked_byte_len(out_numel, dt)?);
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let acc = a_row
                .iter()
                .zip(b_row)
                .fold(0i64, |sum, (&x, &y)| sum.wrapping_add(x.wrapping_mul(y)));
            let (pat, w) = encode_scalar_i64(acc, dt);
            out_bytes.extend_from_slice(&pat[..w]);
        }
    }
    Tensor::from_bytes(&out_bytes, &out_dims, dt, dev)
}

/// Generalized inner product contracting the last dimension of `input` and the last dimension of
/// `other` (or elementwise scaling when either operand is 0-D), matching `torch.inner`.
pub fn inner(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_device("inner", input, other)?;
    if input.dtype().is_integer() || other.dtype().is_integer() {
        return inner_integer(input, other);
    }
    let is_complex = input.dtype().is_complex() || other.dtype().is_complex();
    if is_complex {
        validate_same_dtype("inner", input, other)?;
    } else {
        validate_float_dtype("inner", input)?;
        validate_float_dtype("inner", other)?;
        if !crate::ops::amp::is_autocast_enabled() {
            validate_same_dtype("inner", input, other)?;
        }
    }

    if input.rank() == 0 || other.rank() == 0 {
        return input.mul(other);
    }

    let ra = input.rank();
    let rb = other.rank();
    let k = input.dims()[ra - 1];
    if k != other.dims()[rb - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "inner(): last dimensions must match, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }

    if !is_complex {
        return tensordot(input, other, TensordotDims::Axes(vec![-1], vec![-1]));
    }
    if ra == 1 && rb == 1 {
        return input.dot(other);
    }

    let mut out_dims = Vec::with_capacity(ra + rb - 2);
    out_dims.extend_from_slice(&input.dims()[..ra - 1]);
    out_dims.extend_from_slice(&other.dims()[..rb - 1]);
    let m: usize = input.dims()[..ra - 1].iter().copied().product();
    let n: usize = other.dims()[..rb - 1].iter().copied().product();
    let a_mat = input.reshape(&[m, k])?;
    let b_mat = other.reshape(&[n, k])?.transpose(0, 1)?;
    let prod = a_mat.matmul(&b_mat)?;
    if prod.dims() == out_dims.as_slice() {
        Ok(prod)
    } else {
        prod.reshape(&out_dims)
    }
}

/// Outer-product multiply-add `beta * input + alpha * outer(vec1, vec2)` with `beta == 0.0`
/// short-circuiting so NaNs in `input` do not pollute the output, matching `torch.addr`.
pub fn addr(
    input: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("addr", input, vec1)?;
    validate_same_device("addr", vec1, vec2)?;
    if vec1.rank() != 1 || vec2.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "addr(): expected 1D vec1 and vec2, got {} and {}",
            vec1.shape(),
            vec2.shape()
        )));
    }
    let is_complex =
        input.dtype().is_complex() || vec1.dtype().is_complex() || vec2.dtype().is_complex();
    validate_same_dtype("addr", input, vec1)?;
    validate_same_dtype("addr", vec1, vec2)?;
    if !is_complex {
        validate_float_dtype("addr", input)?;
    }
    let outer_shape = Shape::try_new(&[vec1.dims()[0], vec2.dims()[0]])?;
    let bcast = Shape::broadcast(input.shape(), &outer_shape)?;
    if bcast != outer_shape {
        return Err(FireError::ShapeMismatch(format!(
            "addr(): input shape {} cannot broadcast to outer product shape {outer_shape}",
            input.shape()
        )));
    }

    let prod = if is_complex {
        vec1.unsqueeze(1)?.mul(&vec2.unsqueeze(0)?)?
    } else {
        vec1.outer(vec2)?
    };
    let rhs = scale_tensor_f64(&prod, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && input.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((input.clone(), rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(input, beta)?;
    lhs.add(&rhs)
}

/// Computes the condensed 1-D vector (`[N*(N-1)/2]`) of pairwise `L_p` distances between every
/// pair of rows `(i, j)` (`i < j`) of 2-D floating-point matrix `input` (`[N, D]`), matching
/// `torch.nn.functional.pdist`.
///
/// Reuses `input.cdist(input, p)` plus differentiable upper-triangle extraction so both forward
/// and backward (including `create_graph = true`) run natively on CPU and OpenCL iGPU with zero
/// host CPU fallback.
pub fn pdist(input: &Tensor, p: f64) -> FireResult<Tensor> {
    validate_float_dtype("pdist", input)?;
    if input.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "pdist(): expected a 2D tensor [N, D], got {}",
            input.shape()
        )));
    }
    if p.is_nan() || p < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "pdist(): p must be >= 0.0, got {p}"
        )));
    }

    let n = input.dims()[0];
    let nn = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("pdist(): N * N overflow".into()))?;
    let num_pairs = if n < 2 {
        0
    } else {
        n.checked_mul(n - 1)
            .ok_or_else(|| FireError::InvalidArgument("pdist(): pair count overflow".into()))?
            / 2
    };

    let dev = input.device();
    let idx = if dev == Device::Meta || num_pairs == 0 {
        Tensor::zeros(&[num_pairs], DType::I32, dev)?
    } else if nn <= i32::MAX as usize {
        let mut flat_indices = Vec::with_capacity(num_pairs);
        for i in 0..n {
            let row_base = i * n;
            for j in (i + 1)..n {
                flat_indices.push((row_base + j) as i32);
            }
        }
        Tensor::from_i32(&flat_indices, &[num_pairs], dev)?
    } else {
        let mut flat_indices = Vec::with_capacity(num_pairs);
        for i in 0..n {
            let row_base = i * n;
            for j in (i + 1)..n {
                flat_indices.push((row_base + j) as i64);
            }
        }
        Tensor::from_i64(&flat_indices, &[num_pairs], dev)?
    };

    let dist_mat = input.cdist(input, p)?;
    dist_mat.reshape(&[nn])?.take_along_dim(&idx, 0)
}

// ============================================================================
// 4. Tensor Inherent Convenience Methods
// ============================================================================

impl Tensor {
    /// Out-of-place scatter reduction matching `torch.scatter_reduce`.
    pub fn scatter_reduce(
        &self,
        dim: isize,
        index: &Tensor,
        src: &Tensor,
        mode: ScatterReduceMode,
        include_self: bool,
    ) -> FireResult<Tensor> {
        scatter_reduce(self, dim, index, src, mode, include_self)
    }

    /// Out-of-place 1-D indexed slice reduction matching `torch.index_reduce`.
    pub fn index_reduce(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        mode: ScatterReduceMode,
        include_self: bool,
    ) -> FireResult<Tensor> {
        index_reduce(self, dim, index, source, mode, include_self)
    }

    /// Variable-length segmented reduction matching `torch.segment_reduce`.
    pub fn segment_reduce(
        &self,
        mode: SegmentReduceMode,
        lengths: Option<&Tensor>,
        offsets: Option<&Tensor>,
        axis: isize,
        initial: Option<f64>,
    ) -> FireResult<Tensor> {
        segment_reduce(self, mode, lengths, offsets, axis, initial)
    }

    /// Flat indexed gather matching `torch.take`.
    pub fn take(&self, index: &Tensor) -> FireResult<Tensor> {
        take(self, index)
    }

    /// Out-of-place flat indexed write or accumulation matching `torch.put`.
    pub fn put(&self, index: &Tensor, source: &Tensor, accumulate: bool) -> FireResult<Tensor> {
        put(self, index, source, accumulate)
    }

    /// In-place flat indexed write or accumulation matching `Tensor.put_`.
    pub fn put_(&mut self, index: &Tensor, source: &Tensor, accumulate: bool) -> FireResult<()> {
        put_(self, index, source, accumulate)
    }

    /// Masked row-major scatter matching `torch.masked_scatter`.
    pub fn masked_scatter(&self, mask: &Tensor, source: &Tensor) -> FireResult<Tensor> {
        masked_scatter(self, mask, source)
    }

    /// Consecutive deduplication matching `torch.unique_consecutive`.
    pub fn unique_consecutive(
        &self,
        return_inverse: bool,
        return_counts: bool,
        dim: Option<isize>,
    ) -> FireResult<(Tensor, Option<Tensor>, Option<Tensor>)> {
        unique_consecutive(self, return_inverse, return_counts, dim)
    }

    /// Functional slice-selection scatter matching `torch.select_scatter`.
    pub fn select_scatter(&self, src: &Tensor, dim: isize, index: isize) -> FireResult<Tensor> {
        select_scatter(self, src, dim, index)
    }

    /// Functional strided-slice scatter matching `torch.slice_scatter`.
    pub fn slice_scatter(
        &self,
        src: &Tensor,
        dim: isize,
        start: Option<isize>,
        end: Option<isize>,
        step: usize,
    ) -> FireResult<Tensor> {
        slice_scatter(self, src, dim, start, end, step)
    }

    /// Functional diagonal scatter matching `torch.diagonal_scatter`.
    pub fn diagonal_scatter(
        &self,
        src: &Tensor,
        offset: isize,
        dim1: isize,
        dim2: isize,
    ) -> FireResult<Tensor> {
        diagonal_scatter(self, src, offset, dim1, dim2)
    }

    /// Strict 3-D batched matrix multiplication matching `torch.bmm`.
    pub fn bmm(&self, mat2: &Tensor) -> FireResult<Tensor> {
        bmm(self, mat2)
    }

    /// Batched matrix multiply-add matching `torch.baddbmm`.
    pub fn baddbmm(
        &self,
        batch1: &Tensor,
        batch2: &Tensor,
        beta: f64,
        alpha: f64,
    ) -> FireResult<Tensor> {
        baddbmm(self, batch1, batch2, beta, alpha)
    }

    /// Strict 2-D matrix multiplication matching `torch.mm`.
    pub fn mm(&self, mat2: &Tensor) -> FireResult<Tensor> {
        mm(self, mat2)
    }

    /// Strict 2-D matrix-vector product matching `torch.mv`.
    pub fn mv(&self, vec: &Tensor) -> FireResult<Tensor> {
        mv(self, vec)
    }

    /// Strict 1-D unconjugated dot product matching `torch.dot`.
    pub fn dot(&self, other: &Tensor) -> FireResult<Tensor> {
        dot(self, other)
    }

    /// Strict 1-D Hermitian inner product matching `torch.vdot`.
    pub fn vdot(&self, other: &Tensor) -> FireResult<Tensor> {
        vdot(self, other)
    }

    /// Generalized last-dimension inner product matching `torch.inner`.
    pub fn inner(&self, other: &Tensor) -> FireResult<Tensor> {
        inner(self, other)
    }

    /// Outer-product multiply-add matching `torch.addr`.
    pub fn addr(&self, vec1: &Tensor, vec2: &Tensor, beta: f64, alpha: f64) -> FireResult<Tensor> {
        addr(self, vec1, vec2, beta, alpha)
    }

    /// Condensed 1-D pairwise `L_p` distances matching `torch.nn.functional.pdist`.
    pub fn pdist(&self, p: f64) -> FireResult<Tensor> {
        pdist(self, p)
    }
}

// ============================================================================
// 5. Unit Tests (Gradcheck, Complex Wirtinger, Edge Cases, Meta & OpenCL iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::autograd::grad_ext;
    use crate::ops::gradcheck::{gradcheck, GradcheckConfig};

    fn assert_close_f64(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    fn assert_close_f32(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn scatter_reduce_and_index_reduce_all_modes_gradcheck() -> FireResult<()> {
        let x = Tensor::from_f64(&[1.2, -0.7, 0.5, 2.1, -1.3, 0.9], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let src = Tensor::from_f64(&[0.6, 1.5, -0.4, 2.3, 0.8, -1.1], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[0, 2, 0, 1, 1, 2], &[2, 3], Device::Cpu)?;
        let cfg = GradcheckConfig::default();

        for mode in [
            ScatterReduceMode::Sum,
            ScatterReduceMode::Prod,
            ScatterReduceMode::Mean,
            ScatterReduceMode::Amax,
            ScatterReduceMode::Amin,
        ] {
            for include_self in [true, false] {
                gradcheck(
                    |ins| ins[0].scatter_reduce(1, &idx, &ins[1], mode, include_self),
                    &[&x, &src],
                    cfg,
                )?;
            }
        }

        // index_reduce with 1-D index [3] along dim 0 into [3, 2]
        let x2 = Tensor::from_f64(&[1.0, 2.0, -0.5, 0.8, 1.5, -1.2], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let src2 = Tensor::from_f64(&[0.4, -0.9, 1.3, 0.7, -0.2, 2.1], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let idx1d = Tensor::from_i32(&[0, 2, 0], &[3], Device::Cpu)?;
        for mode in [
            ScatterReduceMode::Sum,
            ScatterReduceMode::Prod,
            ScatterReduceMode::Mean,
            ScatterReduceMode::Amax,
            ScatterReduceMode::Amin,
        ] {
            gradcheck(
                |ins| ins[0].index_reduce(0, &idx1d, &ins[1], mode, true),
                &[&x2, &src2],
                cfg,
            )?;
        }

        // Validation errors
        let bad_idx_2d = Tensor::zeros(&[2, 2], DType::I32, Device::Cpu)?;
        assert!(matches!(
            x2.index_reduce(0, &bad_idx_2d, &src2, ScatterReduceMode::Sum, true),
            Err(FireError::ShapeMismatch(_))
        ));
        Ok(())
    }

    #[test]
    fn segment_reduce_lengths_and_offsets_gradcheck() -> FireResult<()> {
        let data = Tensor::from_f64(
            &[1.2, -0.4, 2.1, 0.7, -1.5, 0.9, 1.8, -0.6, 0.3, 2.4],
            &[5, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let lengths = Tensor::from_i32(&[2, 1, 2], &[3], Device::Cpu)?;
        let offsets = Tensor::from_i64(&[0, 2, 3, 5], &[4], Device::Cpu)?;
        let cfg = GradcheckConfig::default();

        for mode in [
            SegmentReduceMode::Sum,
            SegmentReduceMode::Prod,
            SegmentReduceMode::Mean,
            SegmentReduceMode::Max,
            SegmentReduceMode::Min,
        ] {
            let out_len = data.segment_reduce(mode, Some(&lengths), None, 0, None)?;
            let out_off = data.segment_reduce(mode, None, Some(&offsets), 0, None)?;
            assert_eq!(out_len.dims(), &[3, 2]);
            assert_close_f64(
                "segment_reduce.len_vs_off",
                &out_len.to_f64_vec()?,
                &out_off.to_f64_vec()?,
                1e-12,
            );
            gradcheck(
                |ins| ins[0].segment_reduce(mode, Some(&lengths), None, 0, None),
                &[&data],
                cfg,
            )?;
            gradcheck(
                |ins| ins[0].segment_reduce(mode, None, Some(&offsets), 0, Some(0.25)),
                &[&data],
                cfg,
            )?;
        }

        // Validation: neither or both lengths & offsets rejected; non-monotonic offsets rejected.
        assert!(matches!(
            data.segment_reduce(SegmentReduceMode::Sum, None, None, 0, None),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            data.segment_reduce(
                SegmentReduceMode::Sum,
                Some(&lengths),
                Some(&offsets),
                0,
                None
            ),
            Err(FireError::InvalidArgument(_))
        ));
        let bad_off = Tensor::from_i32(&[0, 3, 2, 5], &[4], Device::Cpu)?;
        assert!(matches!(
            data.segment_reduce(SegmentReduceMode::Sum, None, Some(&bad_off), 0, None),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn take_put_put_inplace_and_masked_scatter_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let x = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[-1, 0, 2, -6], &[2, 2], Device::Cpu)?;
        let taken = x.take(&idx)?;
        assert_eq!(taken.dims(), &[2, 2]);
        assert_close_f64("take", &taken.to_f64_vec()?, &[6.0, 1.0, 3.0, 1.0], 1e-12);
        gradcheck(|ins| ins[0].take(&idx), &[&x], cfg)?;

        // put accumulate=true & accumulate=false (including duplicate indices & negative indices)
        let src = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?
            .with_requires_grad(true);
        let put_acc = x.put(&idx, &src, true)?;
        // -1 -> 5 (+10), 0 -> 0 (+20+40), 2 -> 2 (+30)
        assert_close_f64(
            "put.acc",
            &put_acc.to_f64_vec()?,
            &[61.0, 2.0, 33.0, 4.0, 5.0, 16.0],
            1e-12,
        );
        gradcheck(|ins| ins[0].put(&idx, &ins[1], true), &[&x, &src], cfg)?;

        let put_ow = x.put(&idx, &src, false)?;
        // pos 0 overwritten by src[1]=20 then src[3]=40 (40 wins); pos 2 -> 30; pos 5 -> 10
        assert_close_f64(
            "put.ow",
            &put_ow.to_f64_vec()?,
            &[40.0, 2.0, 30.0, 4.0, 5.0, 10.0],
            1e-12,
        );
        gradcheck(|ins| ins[0].put(&idx, &ins[1], false), &[&x, &src], cfg)?;

        // In-place put_
        let mut x_mut = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], Device::Cpu)?;
        let v0 = x_mut.storage_version();
        x_mut.put_(&idx, &src, true)?;
        assert_eq!(x_mut.storage_version(), v0 + 1);
        assert_close_f64(
            "put_",
            &x_mut.to_f64_vec()?,
            &[61.0, 2.0, 33.0, 4.0, 5.0, 16.0],
            1e-12,
        );

        // OOB index error
        let oob = Tensor::from_i32(&[6], &[1], Device::Cpu)?;
        assert!(matches!(x.take(&oob), Err(FireError::OutOfBounds(_))));
        let one_src = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        assert!(matches!(
            x.put(&oob, &one_src, false),
            Err(FireError::OutOfBounds(_))
        ));

        // masked_scatter with broadcast mask and extra source elements
        let mask = Tensor::from_bool(&[true, false, true], &[1, 3], Device::Cpu)?;
        let msrc = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0, 50.0], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let ms_out = x.masked_scatter(&mask, &msrc)?;
        assert_close_f64(
            "masked_scatter",
            &ms_out.to_f64_vec()?,
            &[10.0, 2.0, 20.0, 30.0, 5.0, 40.0],
            1e-12,
        );
        gradcheck(
            |ins| ins[0].masked_scatter(&mask, &ins[1]),
            &[&x, &msrc],
            cfg,
        )?;

        // Insufficient source elements error
        let short_src = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?;
        assert!(matches!(
            x.masked_scatter(&mask, &short_src),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn unique_consecutive_flat_dim_and_nan() -> FireResult<()> {
        let a = Tensor::from_i32(&[1, 1, 2, 2, 3, 1, 1, 2], &[8], Device::Cpu)?;
        let (vals, inv, cnt) = a.unique_consecutive(true, true, None)?;
        assert_eq!(vals.to_i32_vec()?, vec![1, 2, 3, 1, 2]);
        assert_eq!(
            inv.ok_or_else(|| FireError::BackendError("missing inv".into()))?
                .to_i64_vec()?,
            vec![0, 0, 1, 1, 2, 3, 3, 4]
        );
        assert_eq!(
            cnt.ok_or_else(|| FireError::BackendError("missing cnt".into()))?
                .to_i64_vec()?,
            vec![2, 2, 1, 2, 1]
        );

        // Consecutive NaNs stay distinct; -0.0 and +0.0 collapse.
        let f = Tensor::from_f32(&[f32::NAN, f32::NAN, -0.0, 0.0, 1.0], &[5], Device::Cpu)?;
        let (fv, finv, fcnt) = f.unique_consecutive(true, true, None)?;
        assert_eq!(fv.dims(), &[4]);
        let f_out = fv.to_f32_vec()?;
        assert!(f_out[0].is_nan() && f_out[1].is_nan() && f_out[2] == 0.0 && f_out[3] == 1.0);
        assert_eq!(
            finv.ok_or_else(|| FireError::BackendError("missing finv".into()))?
                .to_i64_vec()?,
            vec![0, 1, 2, 2, 3]
        );
        assert_eq!(
            fcnt.ok_or_else(|| FireError::BackendError("missing fcnt".into()))?
                .to_i64_vec()?,
            vec![1, 1, 2, 1]
        );

        // Along dim = 0
        let m = Tensor::from_i32(&[1, 2, 1, 2, 3, 4, 1, 2], &[4, 2], Device::Cpu)?;
        let (mv, minv, mcnt) = m.unique_consecutive(true, true, Some(0))?;
        assert_eq!(mv.dims(), &[3, 2]);
        assert_eq!(mv.to_i32_vec()?, vec![1, 2, 3, 4, 1, 2]);
        assert_eq!(
            minv.ok_or_else(|| FireError::BackendError("missing minv".into()))?
                .to_i64_vec()?,
            vec![0, 0, 1, 2]
        );
        assert_eq!(
            mcnt.ok_or_else(|| FireError::BackendError("missing mcnt".into()))?
                .to_i64_vec()?,
            vec![2, 1, 1]
        );
        Ok(())
    }

    #[test]
    fn view_scatters_select_slice_diagonal_gradcheck_and_create_graph() -> FireResult<()> {
        let cfg = GradcheckConfig::default();
        let x = Tensor::from_f64(
            &(0..12).map(|i| (i as f64) * 0.5 - 2.0).collect::<Vec<_>>(),
            &[3, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);

        // select_scatter
        let s_row = Tensor::from_f64(&[10.0, 20.0, 30.0, 40.0], &[4], Device::Cpu)?
            .with_requires_grad(true);
        let y_sel = x.select_scatter(&s_row, 0, -2)?;
        assert_close_f64(
            "select_scatter.row1",
            &y_sel.select(0, 1)?.to_f64_vec()?,
            &[10.0, 20.0, 30.0, 40.0],
            1e-12,
        );
        gradcheck(
            |ins| ins[0].select_scatter(&ins[1], 0, -2),
            &[&x, &s_row],
            cfg,
        )?;

        // slice_scatter step == 1 and step == 2
        let s_s1 = Tensor::from_f64(&[1.1, 2.2, 3.3, 4.4, 5.5, 6.6], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let y_s1 = x.slice_scatter(&s_s1, 1, Some(1), Some(3), 1)?;
        assert_eq!(y_s1.dims(), &[3, 4]);
        gradcheck(
            |ins| ins[0].slice_scatter(&ins[1], 1, Some(1), Some(3), 1),
            &[&x, &s_s1],
            cfg,
        )?;

        let y_s2 = x.slice_scatter(&s_s1, 1, Some(0), Some(4), 2)?;
        assert_eq!(y_s2.dims(), &[3, 4]);
        gradcheck(
            |ins| ins[0].slice_scatter(&ins[1], 1, Some(0), Some(4), 2),
            &[&x, &s_s1],
            cfg,
        )?;

        // diagonal_scatter with offset = 1
        let d_src = Tensor::from_f64(&[9.0, 8.0, 7.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let y_diag = x.diagonal_scatter(&d_src, 1, 0, 1)?;
        assert_close_f64(
            "diagonal_scatter",
            &y_diag.diagonal(1, 0, 1)?.to_f64_vec()?,
            &[9.0, 8.0, 7.0],
            1e-12,
        );
        gradcheck(
            |ins| ins[0].diagonal_scatter(&ins[1], 1, 0, 1),
            &[&x, &d_src],
            cfg,
        )?;

        // Higher-order `create_graph = true` on diagonal_scatter: y = diagonal_scatter(x^2, d^2)
        let sq = x.mul(&x)?.diagonal_scatter(&d_src.mul(&d_src)?, 1, 0, 1)?;
        let g1 = grad_ext(
            &[sq.sum_dims(&[], false)?],
            std::slice::from_ref(&d_src),
            None,
            false,
            true,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g1".into()))?;
        assert!(g1.requires_grad());
        let g2 = grad_ext(
            &[g1.sum_dims(&[], false)?],
            std::slice::from_ref(&d_src),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing g2".into()))?;
        assert_close_f64("diagonal_scatter.g2", &g2.to_f64_vec()?, &[2.0; 3], 1e-10);
        Ok(())
    }

    #[test]
    fn blas_contractions_complex_vdot_nan_beta_and_pdist_gradcheck() -> FireResult<()> {
        let cfg = GradcheckConfig::default();

        // bmm & baddbmm (including beta == 0.0 NaN guard)
        let b1 = Tensor::from_f64(
            &(0..12).map(|i| (i as f64) * 0.2 - 1.0).collect::<Vec<_>>(),
            &[2, 2, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let b2 = Tensor::from_f64(
            &(0..12).map(|i| (i as f64) * 0.15 - 0.5).collect::<Vec<_>>(),
            &[2, 3, 2],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let bias = Tensor::from_f64(&[0.5, -0.3, 0.7, 0.2], &[1, 2, 2], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|ins| ins[0].bmm(&ins[1]), &[&b1, &b2], cfg)?;
        gradcheck(
            |ins| ins[0].baddbmm(&ins[1], &ins[2], 1.5, 0.75),
            &[&bias, &b1, &b2],
            cfg,
        )?;
        let nan_bias = Tensor::full_with_dtype(&[2, 2, 2], f64::NAN, DType::F64, Device::Cpu)?;
        let no_nan = nan_bias.baddbmm(&b1, &b2, 0.0, 2.0)?;
        assert!(no_nan.to_f64_vec()?.iter().all(|v| v.is_finite()));

        // Strict rank & batch mismatch rejections for bmm/mm/mv
        let bad_batch = Tensor::zeros(&[1, 3, 2], DType::F64, Device::Cpu)?;
        assert!(matches!(
            b1.bmm(&bad_batch),
            Err(FireError::ShapeMismatch(_))
        ));

        // mm & mv
        let m1 = Tensor::from_f64(&[1.0, 2.0, 3.0, -1.0, 0.5, 2.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let m2 = Tensor::from_f64(&[0.5, -1.0, 2.0, 1.5, -0.5, 0.25], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let v = Tensor::from_f64(&[1.0, -2.0, 0.5], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| ins[0].mm(&ins[1]), &[&m1, &m2], cfg)?;
        let mv_out = m1.mv(&v)?;
        assert_eq!(mv_out.dims(), &[2]);
        gradcheck(|ins| ins[0].mv(&ins[1]), &[&m1, &v], cfg)?;

        // dot & vdot (real and Complex128 verifying conj difference)
        let v2 = Tensor::from_f64(&[0.4, 1.2, -0.8], &[3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| ins[0].dot(&ins[1]), &[&v, &v2], cfg)?;
        gradcheck(|ins| ins[0].vdot(&ins[1]), &[&v, &v2], cfg)?;

        let c1 = Tensor::from_c128(&[(1.0, 2.0), (3.0, -1.0)], &[2], Device::Cpu)?;
        let c2 = Tensor::from_c128(&[(2.0, 1.0), (0.0, 4.0)], &[2], Device::Cpu)?;
        // dot: (1+2i)(2+i) + (3-i)(4i) = (0+5i) + (4+12i) = 4 + 17i
        let cdot = c1.dot(&c2)?.to_c128_vec()?;
        assert!((cdot[0].0 - 4.0).abs() < 1e-12 && (cdot[0].1 - 17.0).abs() < 1e-12);
        // vdot: (1-2i)(2+i) + (3+i)(4i) = (4-3i) + (-4+12i) = 0 + 9i
        let cvdot = c1.vdot(&c2)?.to_c128_vec()?;
        assert!((cvdot[0].0 - 0.0).abs() < 1e-12 && (cvdot[0].1 - 9.0).abs() < 1e-12);

        // inner (matrix-matrix and scalar-matrix)
        let m3 = Tensor::from_f64(&[0.3, -0.7, 1.1, 0.9, 0.2, -0.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        gradcheck(|ins| ins[0].inner(&ins[1]), &[&m1, &m3], cfg)?;
        let s0 = Tensor::from_f64(&[2.5], &[], Device::Cpu)?.with_requires_grad(true);
        gradcheck(|ins| ins[0].inner(&ins[1]), &[&s0, &m1], cfg)?;

        // addr (including beta == 0.0 NaN guard)
        let a_in =
            Tensor::from_f64(&[0.2, -0.4, 0.6], &[1, 3], Device::Cpu)?.with_requires_grad(true);
        gradcheck(
            |ins| ins[0].addr(&ins[1], &ins[2], 0.5, 1.5),
            &[&a_in, &v, &v2],
            cfg,
        )?;
        let nan_mat = Tensor::full_with_dtype(&[3, 3], f64::NAN, DType::F64, Device::Cpu)?;
        let addr_clean = nan_mat.addr(&v, &v2, 0.0, 1.0)?;
        assert!(addr_clean.to_f64_vec()?.iter().all(|x| x.is_finite()));

        // pdist (p = 1.0, 2.0, 1.5, inf)
        let pts = Tensor::from_f64(
            &[
                0.2, -0.8, 1.1, 1.5, 0.4, -0.3, -0.7, 1.3, 0.5, 2.0, -1.1, 0.9,
            ],
            &[4, 3],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let pd2 = pts.pdist(2.0)?;
        assert_eq!(pd2.dims(), &[6]);
        for p in [1.0, 2.0, 1.5, f64::INFINITY] {
            gradcheck(|ins| ins[0].pdist(p), &[&pts], cfg)?;
        }
        assert!(matches!(
            pts.pdist(-1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(v.pdist(2.0), Err(FireError::ShapeMismatch(_))));
        Ok(())
    }

    #[test]
    fn igpu_zero_fallback_dropin_scatter_blas() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }
        let dev = Device::Igpu;
        let x = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], dev)?
            .with_requires_grad(true);
        let idx = Tensor::from_i32(&[0, 2, 1, 0, 1, 2], &[2, 3], dev)?;
        let src = Tensor::from_f32(&[0.5, 1.5, -0.5, 2.0, -1.0, 0.25], &[2, 3], dev)?
            .with_requires_grad(true);
        let seg_data = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[4, 2], dev)?
            .with_requires_grad(true);
        let seg_off = Tensor::from_i32(&[0, 2, 4], &[3], dev)?;
        let flat_idx = Tensor::from_i32(&[-1, 0, 2], &[3], dev)?;
        let flat_src = Tensor::from_f32(&[9.0, 8.0, 7.0], &[3], dev)?.with_requires_grad(true);
        let mask = Tensor::from_bool(&[true, false, true, false, true, false], &[2, 3], dev)?;
        let row = Tensor::from_f32(&[10.0, 20.0, 30.0], &[3], dev)?.with_requires_grad(true);
        let slice_s =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], dev)?.with_requires_grad(true);
        let diag_s = Tensor::from_f32(&[9.0, 8.0], &[2], dev)?.with_requires_grad(true);
        let b1 = Tensor::from_f32(&[1.0; 12], &[2, 2, 3], dev)?.with_requires_grad(true);
        let b2 = Tensor::from_f32(&[0.5; 12], &[2, 3, 2], dev)?.with_requires_grad(true);
        let bias = Tensor::from_f32(&[0.1; 4], &[1, 2, 2], dev)?.with_requires_grad(true);
        let pts = Tensor::from_f32(&[0.1, 0.5, 1.2, -0.4, 2.0, 0.8], &[3, 2], dev)?
            .with_requires_grad(true);

        let fb_before = fire_backend::execution_stats().cpu_fallback_ops;

        let sr = x.scatter_reduce(1, &idx, &src, ScatterReduceMode::Sum, true)?;
        sr.sum_dims(&[], false)?.backward()?;

        let seg =
            seg_data.segment_reduce(SegmentReduceMode::Mean, None, Some(&seg_off), 0, None)?;
        seg.sum_dims(&[], false)?.backward()?;

        let tk = x.take(&flat_idx)?;
        tk.sum_dims(&[], false)?.backward()?;

        let pt = x.put(&flat_idx, &flat_src, false)?;
        pt.sum_dims(&[], false)?.backward()?;

        let ms = x.masked_scatter(&mask, &flat_src)?;
        ms.sum_dims(&[], false)?.backward()?;

        let ss = x.select_scatter(&row, 0, 1)?;
        ss.sum_dims(&[], false)?.backward()?;

        let sl = x.slice_scatter(&slice_s, 1, Some(0), Some(3), 2)?;
        sl.sum_dims(&[], false)?.backward()?;

        let ds = x.diagonal_scatter(&diag_s, 0, 0, 1)?;
        ds.sum_dims(&[], false)?.backward()?;

        let bb = bias.baddbmm(&b1, &b2, 1.0, 0.5)?;
        bb.sum_dims(&[], false)?.backward()?;

        let pd = pts.pdist(2.0)?;
        pd.sum_dims(&[], false)?.backward()?;

        let fb_after = fire_backend::execution_stats().cpu_fallback_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "expected zero iGPU host fallbacks for Wave 11 Group 24B ops"
        );
        assert_close_f32(
            "igpu.diag",
            &ds.diagonal(0, 0, 1)?.to_f32_vec()?,
            &[9.0, 8.0],
            1e-4,
        );
        Ok(())
    }

    #[test]
    fn wave11_remediation_offsets_overflow_beta0_grad_unique_empty_and_int_inner() -> FireResult<()>
    {
        // C1: crafted I64 offsets [0, i64::MAX, i64::MIN, 5] must error cleanly without panic/wrap
        let seg_data = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
        for bad_raw in [
            vec![0i64, i64::MAX, i64::MIN, 5],
            vec![0i64, 6, 5],
            vec![0i64, -1, 5],
        ] {
            let bad_off = Tensor::from_i64(&bad_raw, &[bad_raw.len()], Device::Cpu)?;
            assert!(
                matches!(
                    seg_data.segment_reduce(SegmentReduceMode::Sum, None, Some(&bad_off), 0, None,),
                    Err(FireError::InvalidArgument(_))
                ),
                "expected InvalidArgument for offsets {bad_raw:?}"
            );
        }

        // M4: baddbmm and addr preserve input in autograd when beta == 0.0 (even with NaN input)
        let nan_bias = Tensor::full_with_dtype(&[1, 2, 2], f64::NAN, DType::F64, Device::Cpu)?
            .with_requires_grad(true);
        let b1 = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let b2 = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let y_bb = nan_bias.baddbmm(&b1, &b2, 0.0, 2.0)?;
        assert!(y_bb.to_f64_vec()?.iter().all(|&v| (v - 4.0).abs() < 1e-12));
        let grads_bb = grad_ext(
            &[y_bb.sum_dims(&[], false)?],
            &[nan_bias.clone(), b1.clone(), b2.clone()],
            None,
            false,
            false,
            false,
        )?;
        let g_bias = grads_bb[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("baddbmm beta=0 dropped bias grad".into()))?;
        assert_eq!(g_bias.dims(), &[1, 2, 2]);
        assert_close_f64(
            "baddbmm.beta0.g_bias",
            &g_bias.to_f64_vec()?,
            &[0.0; 4],
            0.0,
        );
        let g_b1 = grads_bb[1]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("baddbmm beta=0 dropped b1 grad".into()))?;
        assert_close_f64("baddbmm.beta0.g_b1", &g_b1.to_f64_vec()?, &[4.0; 8], 1e-12);

        // When ONLY bias requires_grad and rhs does not, output still tracks bias with zero grad
        let b1_ng = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?;
        let b2_ng = Tensor::ones(&[2, 2, 2], DType::F64, Device::Cpu)?;
        let y_bb_only = nan_bias.baddbmm(&b1_ng, &b2_ng, 0.0, 1.0)?;
        assert!(y_bb_only.requires_grad());
        let g_only = grad_ext(
            &[y_bb_only.sum_dims(&[], false)?],
            std::slice::from_ref(&nan_bias),
            None,
            false,
            false,
            false,
        )?[0]
            .clone()
            .ok_or_else(|| FireError::BackendError("missing bias-only grad".into()))?;
        assert_close_f64(
            "baddbmm.beta0.bias_only",
            &g_only.to_f64_vec()?,
            &[0.0; 4],
            0.0,
        );

        let nan_addr = Tensor::full_with_dtype(&[2], f64::NAN, DType::F64, Device::Cpu)?
            .with_requires_grad(true);
        let v1 = Tensor::ones(&[2], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let v2 = Tensor::ones(&[2], DType::F64, Device::Cpu)?.with_requires_grad(true);
        let y_addr = nan_addr.addr(&v1, &v2, 0.0, 2.0)?;
        assert!(y_addr
            .to_f64_vec()?
            .iter()
            .all(|&v| (v - 2.0).abs() < 1e-12));
        let grads_addr = grad_ext(
            &[y_addr.sum_dims(&[], false)?],
            &[nan_addr.clone(), v1.clone(), v2.clone()],
            None,
            false,
            false,
            false,
        )?;
        let g_addr_in = grads_addr[0]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("addr beta=0 dropped input grad".into()))?;
        assert_eq!(g_addr_in.dims(), &[2]);
        assert_close_f64("addr.beta0.g_in", &g_addr_in.to_f64_vec()?, &[0.0; 2], 0.0);
        let g_v1 = grads_addr[1]
            .as_ref()
            .ok_or_else(|| FireError::BackendError("addr beta=0 dropped v1 grad".into()))?;
        assert_close_f64("addr.beta0.g_v1", &g_v1.to_f64_vec()?, &[4.0; 2], 1e-12);

        // Minor #6: unique_consecutive rejects unselected zero-sized dimensions
        let e_3_0 = Tensor::zeros(&[3, 0], DType::F32, Device::Cpu)?;
        assert!(matches!(
            e_3_0.unique_consecutive(true, true, Some(0)),
            Err(FireError::InvalidArgument(_))
        ));
        let (u_ok, _, _) = e_3_0.unique_consecutive(true, true, Some(1))?;
        assert_eq!(u_ok.dims(), &[3, 0]);
        let e_0_0 = Tensor::zeros(&[0, 0], DType::F32, Device::Cpu)?;
        assert!(matches!(
            e_0_0.unique_consecutive(true, true, Some(0)),
            Err(FireError::InvalidArgument(_))
        ));

        // Minor #5: inner supports integer dtypes (2D x 1D, 1D x 1D, 0D x 2D, and empty K=0)
        let ia = Tensor::from_i64(&[1, 2, 3, 4], &[2, 2], Device::Cpu)?;
        let ib = Tensor::from_i64(&[5, 6], &[2], Device::Cpu)?;
        let ic = ia.inner(&ib)?;
        assert_eq!(ic.dtype(), DType::I64);
        assert_eq!(ic.dims(), &[2]);
        assert_eq!(ic.to_i64_vec()?, vec![17, 39]);

        let i1 = Tensor::from_i32(&[1, 2], &[2], Device::Cpu)?;
        let i2 = Tensor::from_i32(&[3, 4], &[2], Device::Cpu)?;
        let idot = i1.inner(&i2)?;
        assert_eq!(idot.dims(), &[] as &[usize]);
        assert_eq!(idot.to_i32_vec()?, vec![11]);

        let i0 = Tensor::from_i64(&[2], &[], Device::Cpu)?;
        let iscaled = i0.inner(&ia)?;
        assert_eq!(iscaled.dims(), &[2, 2]);
        assert_eq!(iscaled.to_i64_vec()?, vec![2, 4, 6, 8]);

        let ik0_a = Tensor::zeros(&[2, 0], DType::I64, Device::Cpu)?;
        let ik0_b = Tensor::zeros(&[3, 0], DType::I64, Device::Cpu)?;
        let ik0_out = ik0_a.inner(&ik0_b)?;
        assert_eq!(ik0_out.dims(), &[2, 3]);
        assert_eq!(ik0_out.to_i64_vec()?, vec![0; 6]);
        Ok(())
    }
}
