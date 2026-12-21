//! Scatter, index, and segment reductions, flat take/put, masked scatter, and consecutive
//! deduplication.

use std::sync::Arc;

use fire_backend::{ScatterReduceMode, SegmentReduceMode};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::no_grad;
use crate::custom_fn::{apply_custom_function_multi, CustomBackwardCallback};
use crate::ops::compare::{decode_bytes_to_f64, decode_bytes_to_i64};
use crate::ops::indexing::validate_index_dtype;
use crate::ops::{validate_same_device, validate_same_dtype};
use crate::tensor::{checked_byte_len, Tensor};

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
}
