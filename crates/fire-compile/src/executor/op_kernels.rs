//! Operator forward kernel helpers, normalization, pooling, padding, and lock-safe tensor views.

use fire_backend::cpu::spatial_ext::InterpolateMode;
use fire_backend::{
    BinaryOp, GridSampleMode, GridSamplePaddingMode, Pool2dParams, ReduceOp, StorageBuffer,
    TensorView, UnaryOp,
};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::ir::{infer_adaptive_avg_pool2d_shape, infer_pad_shape, norm_acc_dtype, IrPadMode};

/// Runs a native device unary op without autograd tracking.
pub(crate) fn run_unary_op(op: UnaryOp, x: &Tensor) -> FireResult<Tensor> {
    let buf = x.with_view(|vx| fire_backend::run_unary(op, vx))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        x.dtype(),
    ))
}

/// Runs a native device binary op with automatic broadcasting and dtype promotion.
pub(crate) fn run_binary_op(op: BinaryOp, a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    run_binary_op_with_shape(op, a, b, None)
}

pub(super) fn run_binary_op_with_shape(
    op: BinaryOp,
    a: &Tensor,
    b: &Tensor,
    target_shape: Option<&Shape>,
) -> FireResult<Tensor> {
    let out_shape = match target_shape {
        Some(s) => s.clone(),
        None => Shape::broadcast(a.shape(), b.shape())?,
    };
    let out_dtype = DType::promote(a.dtype(), b.dtype());
    let a_cast = if a.dtype() == out_dtype {
        a.clone()
    } else {
        a.to_dtype(out_dtype)?
    };
    let b_cast = if b.dtype() == out_dtype {
        b.clone()
    } else {
        b.to_dtype(out_dtype)?
    };
    let buf = with_tensor_views(&[&a_cast, &b_cast], |vs| {
        fire_backend::run_binary(op, vs[0], vs[1], &out_shape)
    })?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, out_dtype))
}

/// Runs 2D/3D tiled `run_matmul` or general N-D broadcast `run_matmul_nd` on `a.device()`.
pub(crate) fn run_matmul_any(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    let out_dtype = DType::promote(a.dtype(), b.dtype());
    let a_cast = if a.dtype() == out_dtype {
        a.clone()
    } else {
        a.to_dtype(out_dtype)?
    };
    let b_cast = if b.dtype() == out_dtype {
        b.clone()
    } else {
        b.to_dtype(out_dtype)?
    };
    let fast_2d3d = a_cast.rank() == b_cast.rank()
        && (a_cast.rank() == 2 || (a_cast.rank() == 3 && a_cast.dims()[0] == b_cast.dims()[0]));
    let (out_shape, buf) = with_tensor_views(&[&a_cast, &b_cast], |vs| {
        if fast_2d3d {
            fire_backend::run_matmul(vs[0], vs[1])
        } else {
            fire_backend::run_matmul_nd(vs[0], vs[1])
        }
    })?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, out_dtype))
}

/// Executes `MatmulEpilogue` (`lhs @ rhs (+ bias) -> optional activation`), optionally
/// returning the pre-activation `z` tensor for AOT backward rules.
pub(crate) fn run_matmul_epilogue_parts(
    lhs: &Tensor,
    rhs: &Tensor,
    bias: Option<&Tensor>,
    activation: Option<UnaryOp>,
    keep_pre_act: bool,
) -> FireResult<(Tensor, Option<Tensor>)> {
    let pre_act = match bias {
        Some(b) => {
            let can_use_addmm = lhs.rank() == 2
                && rhs.rank() == 2
                && b.rank() <= 2
                && lhs.dtype() == rhs.dtype()
                && lhs.dtype() == b.dtype()
                && Shape::broadcast(&Shape::new(&[lhs.dims()[0], rhs.dims()[1]]), b.shape())
                    .is_ok_and(|s| s.dims() == [lhs.dims()[0], rhs.dims()[1]]);
            if can_use_addmm {
                let (out_shape, buf) = with_tensor_views(&[b, lhs, rhs], |vs| {
                    fire_backend::run_addmm(vs[0], vs[1], vs[2], 1.0, 1.0)
                })?;
                Tensor::from_storage_buffer(buf, out_shape, lhs.dtype())
            } else {
                let mm = run_matmul_any(lhs, rhs)?;
                run_binary_op(BinaryOp::Add, &mm, b)?
            }
        }
        None => run_matmul_any(lhs, rhs)?,
    };

    if let Some(act) = activation {
        let out = run_unary_op(act, &pre_act)?;
        let saved = keep_pre_act.then_some(pre_act);
        Ok((out, saved))
    } else {
        Ok((pre_act, None))
    }
}

/// Exact PyTorch SELU constants (`Klambauer et al. 2017`).
pub(crate) const SELU_ALPHA: f64 = 1.673_263_242_354_377_3;
pub(crate) const SELU_SCALE: f64 = 1.050_700_987_355_480_5;

#[inline]
pub(crate) fn cast_if_needed(t: &Tensor, target_dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == target_dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(target_dtype)
    }
}

pub(crate) fn scalar_const_like(val: f64, like: &Tensor) -> FireResult<Tensor> {
    let shape: &[usize] = if like.rank() == 0 { &[] } else { &[1] };
    Tensor::full_with_dtype(shape, val, like.dtype(), like.device())
}

pub(crate) fn run_clamp_op(x: &Tensor, min: Option<f64>, max: Option<f64>) -> FireResult<Tensor> {
    let buf = x.with_view(|vx| fire_backend::run_clamp(vx, min, max))?;
    Ok(Tensor::from_storage_buffer(
        buf,
        x.shape().clone(),
        x.dtype(),
    ))
}

pub(crate) fn run_global_reduce(x: &Tensor, op: ReduceOp) -> FireResult<Tensor> {
    let (out_shape, buf) = x.with_view(|vx| fire_backend::run_reduce_dims(op, vx, &[], false))?;
    Ok(Tensor::from_storage_buffer(buf, out_shape, x.dtype()))
}

pub(crate) fn run_softplus_fwd(x: &Tensor, beta: f64, threshold: f64) -> FireResult<Tensor> {
    let beta_t = scalar_const_like(beta, x)?;
    let bx = run_binary_op(BinaryOp::Mul, x, &beta_t)?;
    let above = bx.gt_scalar(threshold)?;
    let zero = scalar_const_like(0.0, x)?;
    let safe_bx = Tensor::where_cond(&above, &zero, &bx)?;
    let relu_bx = run_unary_op(UnaryOp::Relu, &safe_bx)?;
    let neg_abs_bx = run_unary_op(UnaryOp::Neg, &run_unary_op(UnaryOp::Abs, &safe_bx)?)?;
    let exp_neg_abs = run_unary_op(UnaryOp::Exp, &neg_abs_bx)?;
    let log1p_exp = run_unary_op(UnaryOp::Log1p, &exp_neg_abs)?;
    let numer = run_binary_op(BinaryOp::Add, &relu_bx, &log1p_exp)?;
    let sp = run_binary_op(BinaryOp::Div, &numer, &beta_t)?;
    Tensor::where_cond(&above, x, &sp)
}

/// Builds the 1D separable adaptive average pooling matrix matching PyTorch `adaptive_avg_pool2d`.
///
/// When `transpose == false`, returns `[out_size, in_size]` (`M_h`);
/// when `transpose == true`, returns `[in_size, out_size]` (`M_w`).
pub(crate) fn build_adaptive_pool_1d_matrix(
    in_size: usize,
    out_size: usize,
    transpose: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let (rows, cols) = if transpose {
        (in_size, out_size)
    } else {
        (out_size, in_size)
    };
    if device == Device::Meta {
        return Tensor::zeros(&[rows, cols], dtype, Device::Meta);
    }
    let mut vals = vec![0.0f64; rows * cols];
    for o in 0..out_size {
        let start = (o * in_size) / out_size;
        let end = ((o + 1) * in_size).div_ceil(out_size);
        let len = end.saturating_sub(start).max(1);
        let w = 1.0 / len as f64;
        for i in start..end {
            if transpose {
                vals[i * out_size + o] = w;
            } else {
                vals[o * in_size + i] = w;
            }
        }
    }
    if dtype == DType::F64 {
        Tensor::from_f64(&vals, &[rows, cols], device)
    } else {
        let f32_vals: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let t = Tensor::from_f32(&f32_vals, &[rows, cols], device)?;
        cast_if_needed(&t, dtype)
    }
}

/// Executes 3D/4D `AdaptiveAvgPool2d` forward matching PyTorch `torch.nn.functional.adaptive_avg_pool2d`.
pub(crate) fn run_adaptive_avg_pool2d_fwd(
    x: &Tensor,
    output_size: [usize; 2],
) -> FireResult<Tensor> {
    let out_shape = infer_adaptive_avg_pool2d_shape(x.shape(), output_size)?;
    let rank = x.rank();
    let dims = x.dims();
    let (h_in, w_in) = (dims[rank - 2], dims[rank - 1]);
    let [oh, ow] = output_size;

    if out_shape.numel() == 0 || x.device() == Device::Meta {
        return Tensor::zeros(out_shape.dims(), x.dtype(), x.device());
    }
    if oh == 1 && ow == 1 {
        let (r_shape, buf) = x.with_view(|vx| {
            fire_backend::run_reduce_dims(ReduceOp::Mean, vx, &[rank - 2, rank - 1], true)
        })?;
        return Ok(Tensor::from_storage_buffer(buf, r_shape, x.dtype()));
    }
    if h_in == oh && w_in == ow {
        return x.contiguous();
    }
    if rank == 4 && h_in.is_multiple_of(oh) && w_in.is_multiple_of(ow) {
        let params = Pool2dParams {
            kernel_size: [h_in / oh, w_in / ow],
            stride: [h_in / oh, w_in / ow],
            padding: [0, 0],
            count_include_pad: true,
        };
        let (p_shape, buf) = x.with_view(|vx| fire_backend::run_avg_pool2d(vx, params))?;
        return Ok(Tensor::from_storage_buffer(buf, p_shape, x.dtype()));
    }

    let m_w = build_adaptive_pool_1d_matrix(w_in, ow, true, x.dtype(), x.device())?;
    let m_h = build_adaptive_pool_1d_matrix(h_in, oh, false, x.dtype(), x.device())?;
    let tmp = run_matmul_any(x, &m_w)?;
    run_matmul_any(&m_h, &tmp)
}

/// Executes `BatchNorm2d` forward matching `torch.nn.functional.batch_norm`, updating optional
/// `running_mean` and `running_var` in place when `training == true`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_batch_norm2d_fwd(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f32,
    eps: f32,
) -> FireResult<Tensor> {
    if x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "BatchNorm2d expects 4D [N, C, H, W] input, got {}",
            x.shape()
        )));
    }
    let (n, c, h, w) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let m = n.saturating_mul(h).saturating_mul(w);
    if training && (c == 0 || m == 0 || (m <= 1 && running_var.is_some())) {
        return Err(FireError::InvalidArgument(format!(
            "BatchNorm2d requires C > 0 and N*H*W > 1 during training, got {}",
            x.shape()
        )));
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let x_acc = cast_if_needed(x, acc_dtype)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;

    let (mean_4d, invstd_4d) = if training {
        let x_ch = x_acc.permute(&[1, 0, 2, 3])?.reshape(&[c, m])?;
        let mean_c = x_ch.mean_dim(1, false)?;
        let centered = x_ch.sub(&mean_c.unsqueeze(1)?)?;
        let biased_var_c = centered.mul(&centered)?.mean_dim(1, false)?;

        if running_mean.is_some() || running_var.is_some() {
            let mom_t = Tensor::full_with_dtype(&[1], f64::from(momentum), acc_dtype, x.device())?;
            let keep_t =
                Tensor::full_with_dtype(&[1], 1.0 - f64::from(momentum), acc_dtype, x.device())?;
            if let Some(rm) = running_mean {
                let rm_acc = cast_if_needed(&rm.detach(), acc_dtype)?;
                let next_mean = rm_acc.mul(&keep_t)?.add(&mean_c.mul(&mom_t)?)?;
                rm.copy_(&cast_if_needed(&next_mean, rm.dtype())?)?;
            }
            if let Some(rv) = running_var {
                let bessel = (m as f64) / ((m - 1) as f64);
                let bessel_t = Tensor::full_with_dtype(&[1], bessel, acc_dtype, x.device())?;
                let unbiased_var = biased_var_c.mul(&bessel_t)?;
                let rv_acc = cast_if_needed(&rv.detach(), acc_dtype)?;
                let next_var = rv_acc.mul(&keep_t)?.add(&unbiased_var.mul(&mom_t)?)?;
                rv.copy_(&cast_if_needed(&next_var, rv.dtype())?)?;
            }
        }

        let invstd_c = biased_var_c.add(&eps_t)?.rsqrt()?;
        (
            mean_c.reshape(&[1, c, 1, 1])?,
            invstd_c.reshape(&[1, c, 1, 1])?,
        )
    } else {
        let rm = running_mean.ok_or_else(|| {
            FireError::InvalidArgument(
                "BatchNorm2d in eval mode (training=false) requires running_mean".into(),
            )
        })?;
        let rv = running_var.ok_or_else(|| {
            FireError::InvalidArgument(
                "BatchNorm2d in eval mode (training=false) requires running_var".into(),
            )
        })?;
        let rm_acc = cast_if_needed(&rm.detach(), acc_dtype)?;
        let rv_acc = cast_if_needed(&rv.detach(), acc_dtype)?;
        (
            rm_acc.reshape(&[1, c, 1, 1])?,
            rv_acc.add(&eps_t)?.rsqrt()?.reshape(&[1, c, 1, 1])?,
        )
    };

    let mut out = x_acc.sub(&mean_4d)?.mul(&invstd_4d)?;
    if let Some(wt) = weight {
        let wt_acc = cast_if_needed(wt, acc_dtype)?;
        out = out.mul(&wt_acc.reshape(&[1, c, 1, 1])?)?;
    }
    if let Some(bi) = bias {
        let bi_acc = cast_if_needed(bi, acc_dtype)?;
        out = out.add(&bi_acc.reshape(&[1, c, 1, 1])?)?;
    }
    cast_if_needed(&out, x_dtype)
}

/// Executes `GroupNorm` forward matching `torch.nn.functional.group_norm`.
pub(crate) fn run_group_norm_fwd(
    x: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    num_groups: usize,
    eps: f32,
) -> FireResult<Tensor> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "GroupNorm expects rank >= 2 [N, C, ...], got {}",
            x.shape()
        )));
    }
    let (n, c) = (x.dims()[0], x.dims()[1]);
    if num_groups == 0 || c == 0 || !c.is_multiple_of(num_groups) {
        return Err(FireError::InvalidArgument(format!(
            "GroupNorm requires C ({c}) > 0 divisible by num_groups ({num_groups}) > 0"
        )));
    }
    if x.numel() == 0 {
        return Ok(x.clone());
    }

    let x_dtype = x.dtype();
    let acc_dtype = norm_acc_dtype(x_dtype);
    let spatial: usize = x.dims()[2..].iter().copied().product();
    let group_elems = (c / num_groups) * spatial;

    let x_acc = cast_if_needed(x, acc_dtype)?;
    let x_grouped = x_acc.reshape(&[n, num_groups, group_elems])?;
    let mean = x_grouped.mean_dim(2, true)?;
    let centered = x_grouped.sub(&mean)?;
    let var = centered.mul(&centered)?.mean_dim(2, true)?;
    let eps_t = Tensor::full_with_dtype(&[1], f64::from(eps), acc_dtype, x.device())?;
    let invstd = var.add(&eps_t)?.rsqrt()?;
    let mut out = centered.mul(&invstd)?.reshape(x.dims())?;

    if weight.is_some() || bias.is_some() {
        let mut affine_dims = vec![1usize; x.rank()];
        affine_dims[1] = c;
        if let Some(wt) = weight {
            let wt_acc = cast_if_needed(wt, acc_dtype)?;
            out = out.mul(&wt_acc.reshape(&affine_dims)?)?;
        }
        if let Some(bi) = bias {
            let bi_acc = cast_if_needed(bi, acc_dtype)?;
            out = out.add(&bi_acc.reshape(&affine_dims)?)?;
        }
    }
    cast_if_needed(&out, x_dtype)
}

/// Builds the 1D source-index map for one axis padded with `Reflect`, `Replicate`, or `Circular`.
pub(crate) fn build_pad_axis_indices(
    in_len: usize,
    left: isize,
    right: isize,
    mode: IrPadMode,
) -> FireResult<Vec<i32>> {
    let in_sz = in_len as i128;
    let l = left as i128;
    let r = right as i128;
    let out_len_i = in_sz + l + r;
    if out_len_i < 0 {
        return Err(FireError::InvalidArgument(format!(
            "Pad ({left}, {right}) produces negative size for dim length {in_len}"
        )));
    }
    let out_len = out_len_i as usize;
    if out_len == 0 {
        return Ok(Vec::new());
    }
    if in_len == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{mode:?} padding requires non-empty input dimension"
        )));
    }
    let mut out = Vec::with_capacity(out_len);
    for j in 0..out_len {
        let s = j as i128 - l;
        let mapped = match mode {
            IrPadMode::Reflect => {
                if s < 0 {
                    -s
                } else if s >= in_sz {
                    2 * (in_sz - 1) - s
                } else {
                    s
                }
            }
            IrPadMode::Replicate => s.clamp(0, in_sz - 1),
            IrPadMode::Circular => s.rem_euclid(in_sz),
            IrPadMode::Constant => {
                return Err(FireError::InvalidArgument(
                    "build_pad_axis_indices called for IrPadMode::Constant".into(),
                ));
            }
        };
        if mapped < 0 || mapped >= in_sz {
            return Err(FireError::OutOfBounds(format!(
                "{mode:?} pad index {mapped} out of bounds for dim length {in_len}"
            )));
        }
        let idx_i32 = i32::try_from(mapped)
            .map_err(|_| FireError::OutOfBounds(format!("Pad index {mapped} exceeds I32 range")))?;
        out.push(idx_i32);
    }
    Ok(out)
}

/// Executes N-D padding for all four [`IrPadMode`] variants (`Constant`, `Reflect`, `Replicate`, `Circular`).
pub(crate) fn run_pad_fwd(
    x: &Tensor,
    pad: &[isize],
    mode: IrPadMode,
    value: f64,
) -> FireResult<Tensor> {
    let out_shape = infer_pad_shape(x.shape(), pad, mode)?;
    if mode == IrPadMode::Constant {
        let (p_shape, buf) = x.with_view(|vx| fire_backend::run_pad(vx, pad, value))?;
        return Ok(Tensor::from_storage_buffer(buf, p_shape, x.dtype()));
    }
    if out_shape.numel() == 0 || x.device() == Device::Meta {
        return Tensor::zeros(out_shape.dims(), x.dtype(), x.device());
    }
    let rank = x.rank();
    let l_pad = pad.len() / 2;
    let mut cur = x.clone();
    for k in 0..l_pad {
        let left = pad[2 * k];
        let right = pad[2 * k + 1];
        if left == 0 && right == 0 {
            continue;
        }
        let axis = rank - 1 - k;
        let idx_vals = build_pad_axis_indices(cur.dims()[axis], left, right, mode)?;
        let mut idx_shape = vec![1usize; rank];
        idx_shape[axis] = idx_vals.len();
        let idx_t = Tensor::from_i32(&idx_vals, &idx_shape, cur.device())?;
        cur = cur.take_along_dim(&idx_t, axis as isize)?;
    }
    Ok(cur)
}

/// Converts a `usize` axis index to `isize` without wrapping overflow.
#[inline]
pub(crate) fn dim_usize_to_isize(dim: usize, op: &str) -> FireResult<isize> {
    isize::try_from(dim)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: dim {dim} exceeds isize::MAX")))
}

pub(super) fn dims_usize_to_isize(dims: &[usize], op: &str) -> FireResult<Vec<isize>> {
    dims.iter().map(|&d| dim_usize_to_isize(d, op)).collect()
}

/// Decodes an [`IrOp::Interpolate`] mode byte (`0=Nearest, 1=Bilinear, 2=Bicubic`).
pub(crate) fn decode_interpolate_mode(mode: u8) -> FireResult<InterpolateMode> {
    match mode {
        0 => Ok(InterpolateMode::Nearest),
        1 => Ok(InterpolateMode::Bilinear),
        2 => Ok(InterpolateMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported IrOp::Interpolate mode code {other} (expected 0=Nearest, 1=Bilinear, 2=Bicubic)"
        ))),
    }
}

/// Decodes an [`IrOp::GridSample`] interpolation mode byte (`0=Bilinear, 1=Nearest, 2=Bicubic`).
pub(crate) fn decode_grid_sample_mode(mode: u8) -> FireResult<GridSampleMode> {
    match mode {
        0 => Ok(GridSampleMode::Bilinear),
        1 => Ok(GridSampleMode::Nearest),
        2 => Ok(GridSampleMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported IrOp::GridSample mode code {other} (expected 0=Bilinear, 1=Nearest, 2=Bicubic)"
        ))),
    }
}

/// Decodes an [`IrOp::GridSample`] padding mode byte (`0=Zeros, 1=Border, 2=Reflection`).
pub(crate) fn decode_grid_sample_padding_mode(
    padding_mode: u8,
) -> FireResult<GridSamplePaddingMode> {
    match padding_mode {
        0 => Ok(GridSamplePaddingMode::Zeros),
        1 => Ok(GridSamplePaddingMode::Border),
        2 => Ok(GridSamplePaddingMode::Reflection),
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported IrOp::GridSample padding_mode code {other} (expected 0=Zeros, 1=Border, 2=Reflection)"
        ))),
    }
}

/// Coerces `I32` or `I64` index tensors to `I32` with strict bounds validation.
pub(crate) fn coerce_indices_to_i32(indices: &Tensor, op: &str) -> FireResult<Tensor> {
    match indices.dtype() {
        DType::I32 => Ok(indices.clone()),
        DType::I64 => {
            if indices.device() == Device::Meta {
                return Tensor::zeros(indices.dims(), DType::I32, Device::Meta);
            }
            if indices.numel() == 0 {
                return Tensor::from_i32(&[], indices.dims(), indices.device());
            }
            let raw = indices.to_i64_vec()?;
            let mut vals = Vec::with_capacity(raw.len());
            for v in raw {
                let idx = i32::try_from(v).map_err(|_| {
                    FireError::OutOfBounds(format!("{op}: index {v} out of I32 bounds"))
                })?;
                vals.push(idx);
            }
            Tensor::from_i32(&vals, indices.dims(), indices.device())
        }
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: indices must be I32 or I64, got {other}"
        ))),
    }
}

/// Acquires `TensorView`s for an arbitrary slice of tensors in canonical ascending `storage_id`
/// order, acquiring each distinct storage lock at most once (deadlock-free for aliased views).
pub(crate) fn with_tensor_views<F, R>(tensors: &[&Tensor], f: F) -> FireResult<R>
where
    F: FnOnce(&[TensorView<'_>]) -> FireResult<R>,
{
    let mut unique: Vec<&Tensor> = Vec::with_capacity(tensors.len());
    for &t in tensors {
        if !unique.iter().any(|u| u.storage_id() == t.storage_id()) {
            unique.push(t);
        }
    }
    unique.sort_by_key(|t| t.storage_id());

    fn recurse<F, R>(
        tensors: &[&Tensor],
        unique: &[&Tensor],
        locked: &[(u64, &StorageBuffer)],
        f: F,
    ) -> FireResult<R>
    where
        F: FnOnce(&[TensorView<'_>]) -> FireResult<R>,
    {
        let Some((first, rest)) = unique.split_first() else {
            let mut views = Vec::with_capacity(tensors.len());
            for &t in tensors {
                let sid = t.storage_id();
                let buf = locked
                    .iter()
                    .find(|(id, _)| *id == sid)
                    .map(|(_, b)| *b)
                    .ok_or_else(|| {
                        FireError::BackendError(
                            "Missing locked storage in with_tensor_views".into(),
                        )
                    })?;
                views.push(TensorView {
                    buf,
                    shape: t.shape(),
                    strides: t.strides(),
                    offset: t.storage_offset(),
                    dtype: t.dtype(),
                });
            }
            return f(&views);
        };

        let sid = first.storage_id();
        first.with_view(|v| {
            let mut next: Vec<(u64, &StorageBuffer)> = Vec::with_capacity(locked.len() + 1);
            for &(id, b) in locked {
                next.push((id, b));
            }
            next.push((sid, v.buf));
            recurse(tensors, rest, &next, f)
        })
    }

    recurse(tensors, &unique, &[], f)
}
