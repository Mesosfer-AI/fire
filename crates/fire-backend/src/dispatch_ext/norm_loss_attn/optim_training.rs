//! CUDA fused training and transformer ops plus native OpenCL iGPU strided and integer dispatchers.

use fire_types::{DType, Device, FireError, FireResult, Shape, Strides};

use super::super::CrossEntropyOpts;
use crate::{
    cuda, ensure_same_device, record_cuda_op, record_igpu_op, require_igpu, StorageBuffer,
    TensorView, UnaryOp,
};

/// Computes FP32 tanh backward from the saved forward output on CUDA.
pub fn run_tanh_backward_from_output_cuda(
    grad_out: TensorView<'_>,
    output: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    ensure_same_device(
        grad_out.device(),
        output.device(),
        "tanh_backward_from_output",
    )?;
    let Device::Cuda(ordinal) = output.device() else {
        return Err(FireError::DeviceMismatch(
            "tanh_backward_from_output expects CUDA inputs".into(),
        ));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let grad_in = ctx.run_tanh_backward_from_output_f32(grad_out, output)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(grad_in))
}

/// Add a branch to the residual stream and produce its unweighted RMSNorm (`norm_dtype`).
pub fn run_residual_rms768_cuda(
    x: TensorView<'_>,
    branch: TensorView<'_>,
    eps: f32,
    norm_dtype: DType,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    run_weighted_residual_rms768_cuda(x, branch, eps, norm_dtype, None)
}

/// Mix two residual streams using optional device scalar weights, then normalize to `norm_dtype`.
pub fn run_weighted_residual_rms768_cuda(
    x: TensorView<'_>,
    branch: TensorView<'_>,
    eps: f32,
    norm_dtype: DType,
    scales: Option<[TensorView<'_>; 2]>,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    ensure_same_device(x.device(), branch.device(), "residual_rms768")?;
    if let Some(pair) = scales {
        for s in pair {
            ensure_same_device(x.device(), s.device(), "residual_rms768")?;
        }
    }
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(
            "residual_rms768 expects CUDA".into(),
        ));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let (sum, norm) = ctx.run_residual_rms768(x, branch, eps, norm_dtype, scales)?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(sum), StorageBuffer::Cuda(norm)))
}

/// Output tuple `(dx, db, dsx, dsb)` returned by [`run_weighted_residual_bwd_cuda`].
pub type WeightedResidualBwdOut = (
    Option<StorageBuffer>,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
);

/// Fused CUDA backward for weighted residual `sx * x + sb * branch` across `F32`/`F16`/`BF16`.
#[allow(clippy::too_many_arguments)]
pub fn run_weighted_residual_bwd_cuda(
    grad: TensorView<'_>,
    x: Option<TensorView<'_>>,
    branch: Option<TensorView<'_>>,
    sx: Option<TensorView<'_>>,
    sb: Option<TensorView<'_>>,
    need_dx: bool,
    need_db: bool,
    need_dsx: bool,
    need_dsb: bool,
    dx_dtype: DType,
    db_dtype: DType,
) -> FireResult<WeightedResidualBwdOut> {
    let Device::Cuda(ordinal) = grad.device() else {
        return Err(FireError::DeviceMismatch(
            "weighted_residual_bwd expects CUDA".into(),
        ));
    };
    for opt in [x, branch, sx, sb].into_iter().flatten() {
        ensure_same_device(grad.device(), opt.device(), "weighted_residual_bwd")?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let (dx, db, dsx, dsb) = ctx.run_weighted_residual_bwd(
        grad, x, branch, sx, sb, need_dx, need_db, need_dsx, need_dsb, dx_dtype, db_dtype,
    )?;
    record_cuda_op(ordinal);
    Ok((
        dx.map(StorageBuffer::Cuda),
        db.map(StorageBuffer::Cuda),
        dsx.map(StorageBuffer::Cuda),
        dsb.map(StorageBuffer::Cuda),
    ))
}

/// Add a restored projection (`4 * projection`) or return its `4 * grad` gradient in `out_dtype`.
pub fn run_mlp_residual4_cuda(
    stream: TensorView<'_>,
    projection: Option<TensorView<'_>>,
    out_dtype: DType,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = stream.device() else {
        return Err(FireError::DeviceMismatch(
            "mlp_residual4 expects CUDA".into(),
        ));
    };
    if let Some(p) = projection {
        ensure_same_device(stream.device(), p.device(), "mlp_residual4")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?
        .run_mlp_residual4(stream, projection, out_dtype)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// CUDA FP16/BF16 logit softcap, or its gradient with FP32 upstream.
pub fn run_softcap15_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch("softcap15 expects CUDA".into()));
    };
    if let Some(g) = grad {
        ensure_same_device(x.device(), g.device(), "softcap15")?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_softcap15(x, grad)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused CUDA backward for `cross_entropy(softcap15(raw_logits), targets)` returning `raw_logits` dtype gradients.
pub fn run_softcap15_ce_ext_backward_cuda(
    grad_out: TensorView<'_>,
    raw_logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
    rows: usize,
    vocab: usize,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = raw_logits.device() else {
        return Err(FireError::DeviceMismatch(
            "softcap15_ce_ext_backward expects CUDA".into(),
        ));
    };
    ensure_same_device(
        raw_logits.device(),
        grad_out.device(),
        "softcap15_ce_ext_backward",
    )?;
    ensure_same_device(
        raw_logits.device(),
        targets.device(),
        "softcap15_ce_ext_backward",
    )?;
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_softcap15_ce_ext_backward_scaled(
        grad_out, raw_logits, targets, opts, rows, vocab, scale,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

fn run_scaled_relu2_cuda_with_scale(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
    scale: f32,
    op: &str,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(format!("{op} expects CUDA")));
    };
    if let Some(g) = grad {
        ensure_same_device(x.device(), g.device(), op)?;
    }
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let out = ctx.run_scaled_relu2(x, grad, scale)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused scaled squared ReLU `(ReLU(x) / 2)^2`, or its VJP when `grad` is supplied.
pub fn run_scaled_relu2_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    run_scaled_relu2_cuda_with_scale(x, grad, 0.5, "scaled_relu2")
}

/// Fused squared ReLU `ReLU(x)^2`, or its VJP when `grad` is supplied.
pub fn run_relu2_cuda(
    x: TensorView<'_>,
    grad: Option<TensorView<'_>>,
) -> FireResult<StorageBuffer> {
    run_scaled_relu2_cuda_with_scale(x, grad, 1.0, "relu2")
}

/// Fused CUDA `v + (scale * sigmoid(gate)) * ve` across `F32`/`F16`/`BF16`.
pub fn run_sigmoid_gated_add_fwd_cuda(
    v: TensorView<'_>,
    ve: TensorView<'_>,
    gate: TensorView<'_>,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = v.device() else {
        return Err(FireError::DeviceMismatch(
            "sigmoid_gated_add expects CUDA".into(),
        ));
    };
    ensure_same_device(v.device(), ve.device(), "sigmoid_gated_add")?;
    ensure_same_device(v.device(), gate.device(), "sigmoid_gated_add")?;
    let out =
        cuda::cuda_context_for_ordinal(ordinal)?.run_sigmoid_gated_add_fwd(v, ve, gate, scale)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused CUDA backward for `sigmoid_gated_add`, returning `(Option<dve>, Option<dgate>)`.
pub fn run_sigmoid_gated_add_bwd_cuda(
    grad_out: TensorView<'_>,
    ve: Option<TensorView<'_>>,
    gate: TensorView<'_>,
    need_dve: bool,
    need_dgate: bool,
    scale: f32,
) -> FireResult<(Option<StorageBuffer>, Option<StorageBuffer>)> {
    let Device::Cuda(ordinal) = grad_out.device() else {
        return Err(FireError::DeviceMismatch(
            "sigmoid_gated_add_bwd expects CUDA".into(),
        ));
    };
    if let Some(vev) = ve {
        ensure_same_device(grad_out.device(), vev.device(), "sigmoid_gated_add_bwd")?;
    }
    ensure_same_device(grad_out.device(), gate.device(), "sigmoid_gated_add_bwd")?;
    let (dve, dgate) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_sigmoid_gated_add_bwd(grad_out, ve, gate, need_dve, need_dgate, scale)?;
    record_cuda_op(ordinal);
    Ok((dve.map(StorageBuffer::Cuda), dgate.map(StorageBuffer::Cuda)))
}

/// Fills a strided view in-place on `Device::Igpu` with zero host fallback.
pub fn run_fill_strided_igpu(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    val: f64,
) -> FireResult<()> {
    match dst {
        StorageBuffer::Igpu(d) => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.run_fill_strided(d, shape, strides, offset, dtype, val)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_fill_strided_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Executes in-place strided `dst[i] = dst[i] + alpha * rhs[i]` accumulating in `f32`
/// (`F32`/`F16`/`BF16`) natively on `Device::Igpu`.
#[allow(clippy::too_many_arguments)]
pub fn run_axpy_strided_igpu(
    dst: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    rhs: TensorView<'_>,
    alpha: f32,
) -> FireResult<()> {
    ensure_same_device(dst.device(), rhs.device(), "run_axpy_strided_igpu")?;
    match dst {
        StorageBuffer::Igpu(d) => {
            let ctx = require_igpu()?;
            let (cu, hit) = ctx.run_axpy_strided(d, shape, strides, offset, dtype, rhs, alpha)?;
            record_igpu_op(cu, hit);
            Ok(())
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_axpy_strided_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Multiplies `grad` in-place by `inv_scale` in `f32` (`F32`/`F16`/`BF16`) natively on
/// `Device::Igpu` and returns `true` if any non-finite (`NaN`/`±Inf`) element is observed.
pub fn run_unscale_check_inf_igpu(
    grad: &mut StorageBuffer,
    shape: &Shape,
    strides: &Strides,
    offset: usize,
    dtype: DType,
    inv_scale: f32,
) -> FireResult<bool> {
    match grad {
        StorageBuffer::Igpu(g) => {
            let ctx = require_igpu()?;
            let (found_inf, cu, hit) =
                ctx.run_unscale_check_inf(g, shape, strides, offset, dtype, inv_scale)?;
            record_igpu_op(cu, hit);
            Ok(found_inf)
        }
        other => Err(FireError::DeviceMismatch(format!(
            "run_unscale_check_inf_igpu requires Igpu buffer, got {}",
            other.device()
        ))),
    }
}

/// Runs broadcasted tensor or scalar comparison natively on `Device::Igpu`
/// (`op_code`: `0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`), returning a `DType::Bool` buffer.
pub fn run_compare_igpu(
    a: TensorView<'_>,
    b: Option<TensorView<'_>>,
    scalar: f64,
    op_code: u32,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_compare_igpu requires Igpu input, got {}",
            a.device()
        )));
    }
    if let Some(bv) = b {
        ensure_same_device(a.device(), bv.device(), "run_compare_igpu")?;
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_compare(a, b, scalar, op_code, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs broadcasted `where(cond, x, y)` natively on `Device::Igpu`.
pub fn run_where_igpu(
    cond: TensorView<'_>,
    x: TensorView<'_>,
    y: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if cond.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_where_igpu requires Igpu inputs, got {}",
            cond.device()
        )));
    }
    ensure_same_device(cond.device(), x.device(), "run_where_igpu")?;
    ensure_same_device(cond.device(), y.device(), "run_where_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_where(cond, x, y, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs broadcasted logical ops (`0=And, 1=Or, 2=Not`) natively on `Device::Igpu`,
/// returning a `DType::Bool` buffer.
pub fn run_logical_igpu(
    a: TensorView<'_>,
    b: Option<TensorView<'_>>,
    op_code: u32,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_logical_igpu requires Igpu input, got {}",
            a.device()
        )));
    }
    if let Some(bv) = b {
        ensure_same_device(a.device(), bv.device(), "run_logical_igpu")?;
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_logical(a, b, op_code, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer unary ops (`Neg`, `Abs`, `Sign`) natively on `Device::Igpu` across all 8 integer dtypes.
pub fn run_unary_int_igpu(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_unary_int_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_unary(op, x)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer broadcast binary ops (`Add`, `Sub`, `Mul`, `Div`, `Maximum`, `Minimum`) natively on `Device::Igpu`.
pub fn run_binary_int_igpu(
    op: crate::BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if a.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_binary_int_igpu requires Igpu inputs, got {}",
            a.device()
        )));
    }
    ensure_same_device(a.device(), b.device(), "run_binary_int_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_binary(op, a, b, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) natively on `Device::Igpu`.
pub fn run_int_reduce_igpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    op_code: u32,
    out_dtype: DType,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_reduce_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_int_reduce(x, dim, keepdim, op_code, out_dtype)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs integer `min(dim)`, `max(dim)`, `argmin(dim)`, `argmax(dim)` natively on `Device::Igpu`.
pub fn run_int_extremum_igpu(
    x: TensorView<'_>,
    dim: usize,
    keepdim: bool,
    is_min: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_extremum_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, vals, idxs, cu, hit) = if is_min {
        ctx.run_min_dim(x, dim, keepdim)?
    } else {
        ctx.run_max_dim(x, dim, keepdim)?
    };
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs `any` (`is_all = false`) or `all` (`is_all = true`) natively on `Device::Igpu` across all 17 dtypes.
pub fn run_any_all_igpu(
    x: TensorView<'_>,
    dim: Option<usize>,
    keepdim: bool,
    is_all: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_any_all_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_any_all(x, dim, keepdim, is_all)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs `gather(x, dim, index)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_gather_igpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_gather_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), index.device(), "run_gather_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_gather(x, dim, index)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs `index_select(x, dim, index)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_index_select_igpu(
    x: TensorView<'_>,
    dim: usize,
    index: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_index_select_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), index.device(), "run_index_select_igpu")?;
    let ctx = require_igpu()?;
    let (shape, out, cu, hit) = ctx.run_index_select(x, dim, index)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(out)))
}

/// Runs broadcasted `masked_fill(x, mask, value)` natively on `Device::Igpu` across all 17 dtypes.
pub fn run_masked_fill_igpu(
    x: TensorView<'_>,
    mask: TensorView<'_>,
    value: f64,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_masked_fill_igpu requires Igpu inputs, got {}",
            x.device()
        )));
    }
    ensure_same_device(x.device(), mask.device(), "run_masked_fill_igpu")?;
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_masked_fill(x, mask, value, out_shape)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs `tril` (`upper = false`) or `triu` (`upper = true`) natively on `Device::Igpu` across all 17 dtypes.
pub fn run_tril_triu_igpu(
    x: TensorView<'_>,
    diagonal: isize,
    upper: bool,
) -> FireResult<StorageBuffer> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_tril_triu_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (out, cu, hit) = ctx.run_tril_triu(x, diagonal, upper)?;
    record_igpu_op(cu, hit);
    Ok(StorageBuffer::Igpu(out))
}

/// Runs stable `sort` along `dim` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_sort_igpu(
    x: TensorView<'_>,
    dim: usize,
    descending: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_sort_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (vals, idxs, cu, hit) = ctx.run_sort(x, dim, descending)?;
    record_igpu_op(cu, hit);
    Ok((StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs stable `topk` along `dim` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_topk_igpu(
    x: TensorView<'_>,
    k: usize,
    dim: usize,
    largest: bool,
    sorted: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_topk_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (shape, vals, idxs, cu, hit) = ctx.run_topk(x, k, dim, largest, sorted)?;
    record_igpu_op(cu, hit);
    Ok((shape, StorageBuffer::Igpu(vals), StorageBuffer::Igpu(idxs)))
}

/// Runs `unique` natively on `Device::Igpu` across all 15 non-complex dtypes.
pub fn run_unique_igpu(
    x: TensorView<'_>,
    sorted: bool,
    return_inverse: bool,
    return_counts: bool,
) -> FireResult<(
    StorageBuffer,
    usize,
    Option<StorageBuffer>,
    Option<StorageBuffer>,
)> {
    if x.device() != Device::Igpu {
        return Err(FireError::DeviceMismatch(format!(
            "run_unique_igpu requires Igpu input, got {}",
            x.device()
        )));
    }
    let ctx = require_igpu()?;
    let (vals, uniq_len, inv, cnt, cu, hit) =
        ctx.run_unique(x, sorted, return_inverse, return_counts)?;
    record_igpu_op(cu, hit);
    Ok((
        StorageBuffer::Igpu(vals),
        uniq_len,
        inv.map(StorageBuffer::Igpu),
        cnt.map(StorageBuffer::Igpu),
    ))
}

/// Single-pass CUDA forward for `cross_entropy(softcap15(raw_logits), targets)`, returning
/// `(loss_shape, loss_f32, lse_f32, valid_count_u64)`.
pub fn run_softcap15_ce_forward_cuda(
    raw_logits: TensorView<'_>,
    targets: TensorView<'_>,
    opts: CrossEntropyOpts,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = raw_logits.device() else {
        return Err(FireError::DeviceMismatch(
            "softcap15_ce_forward expects CUDA".into(),
        ));
    };
    ensure_same_device(
        raw_logits.device(),
        targets.device(),
        "softcap15_ce_forward",
    )?;
    let (shape, loss, lse, vc) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_softcap15_ce_forward(raw_logits, targets, opts)?;
    record_cuda_op(ordinal);
    Ok((
        shape,
        StorageBuffer::Cuda(loss),
        StorageBuffer::Cuda(lse),
        StorageBuffer::Cuda(vc),
    ))
}

/// Single-pass CUDA backward for `cross_entropy(softcap15(raw_logits), targets)` consuming
/// saved FP32 `lse` and `u64` `valid_count`.
#[allow(clippy::too_many_arguments)]
pub fn run_softcap15_ce_backward_lse_cuda(
    grad_out: TensorView<'_>,
    raw_logits: TensorView<'_>,
    targets: TensorView<'_>,
    lse: TensorView<'_>,
    valid_count: TensorView<'_>,
    opts: CrossEntropyOpts,
    rows: usize,
    vocab: usize,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = raw_logits.device() else {
        return Err(FireError::DeviceMismatch(
            "softcap15_ce_backward_lse expects CUDA".into(),
        ));
    };
    for v in [grad_out, targets, lse, valid_count] {
        ensure_same_device(raw_logits.device(), v.device(), "softcap15_ce_backward_lse")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_softcap15_ce_backward_lse(
        grad_out,
        raw_logits,
        targets,
        lse,
        valid_count,
        opts,
        rows,
        vocab,
        scale,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale forward on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn run_qk_rope_rms_norm_cuda(
    q: TensorView<'_>,
    k: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    eps: f32,
    scale_q: f32,
    scale_k: f32,
    conj: bool,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = q.device() else {
        return Err(FireError::DeviceMismatch(
            "qk_rope_rms_norm expects CUDA".into(),
        ));
    };
    for v in [k, cos, sin] {
        ensure_same_device(q.device(), v.device(), "qk_rope_rms_norm")?;
    }
    let (yq, yk, rq, rk) = cuda::cuda_context_for_ordinal(ordinal)?
        .run_qk_rope_rms_norm(q, k, cos, sin, eps, scale_q, scale_k, conj)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(yq),
        StorageBuffer::Cuda(yk),
        StorageBuffer::Cuda(rq),
        StorageBuffer::Cuda(rk),
    ))
}

/// Fused dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale backward on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn run_qk_rope_rms_norm_backward_cuda(
    gq: TensorView<'_>,
    gk: TensorView<'_>,
    yq: TensorView<'_>,
    yk: TensorView<'_>,
    rstd_q: TensorView<'_>,
    rstd_k: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    scale_q: f32,
    scale_k: f32,
    conj: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = yq.device() else {
        return Err(FireError::DeviceMismatch(
            "qk_rope_rms_norm_backward expects CUDA".into(),
        ));
    };
    for v in [gq, gk, yk, rstd_q, rstd_k, cos, sin] {
        ensure_same_device(yq.device(), v.device(), "qk_rope_rms_norm_backward")?;
    }
    let (dq, dk) = cuda::cuda_context_for_ordinal(ordinal)?.run_qk_rope_rms_norm_backward(
        gq, gk, yq, yk, rstd_q, rstd_k, cos, sin, scale_q, scale_k, conj,
    )?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(dq), StorageBuffer::Cuda(dk)))
}

/// Splits `[..., dq + dk + dv]` into contiguous `(q, k, v)` in one CUDA launch.
pub fn run_qkv_split_last_dim_cuda(
    qkv: TensorView<'_>,
    dq: usize,
    dk: usize,
    dv: usize,
) -> FireResult<(StorageBuffer, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = qkv.device() else {
        return Err(FireError::DeviceMismatch(
            "qkv_split_last_dim expects CUDA".into(),
        ));
    };
    let (q, k, v) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_qkv_split_last_dim(qkv, dq, dk, dv)?;
    record_cuda_op(ordinal);
    Ok((
        StorageBuffer::Cuda(q),
        StorageBuffer::Cuda(k),
        StorageBuffer::Cuda(v),
    ))
}

/// Packs optional `(gq, gk, gv)` gradients into `[rows, dq + dk + dv]` in one CUDA launch,
/// inferring `dtype` from the first present gradient view.
#[allow(clippy::too_many_arguments)]
pub fn run_qkv_pack_last_dim_cuda(
    gq: Option<TensorView<'_>>,
    gk: Option<TensorView<'_>>,
    gv: Option<TensorView<'_>>,
    rows: usize,
    dq: usize,
    dk: usize,
    dv: usize,
) -> FireResult<StorageBuffer> {
    let first = gq.or(gk).or(gv).ok_or_else(|| {
        FireError::InvalidArgument(
            "qkv_pack_last_dim expects at least one present gradient slice".into(),
        )
    })?;
    let Device::Cuda(ordinal) = first.device() else {
        return Err(FireError::DeviceMismatch(
            "qkv_pack_last_dim expects CUDA".into(),
        ));
    };
    for v in [gq, gk, gv].into_iter().flatten() {
        ensure_same_device(first.device(), v.device(), "qkv_pack_last_dim")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_qkv_pack_last_dim(
        gq,
        gk,
        gv,
        rows,
        dq,
        dk,
        dv,
        first.dtype,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Dynamically quantizes an `F32`/`F16`/`BF16` CUDA tensor into `F8E4M3Fn`/`F8E5M2` on-device,
/// returning `(fp8_out, inv_scale_f32)`.
pub fn run_fp8_quantize_cuda(
    x: TensorView<'_>,
    fp8_dtype: DType,
    transpose: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(
            "fp8_quantize expects CUDA".into(),
        ));
    };
    let (q, inv_scale) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_fp8_quantize(x, fp8_dtype, transpose)?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(q), StorageBuffer::Cuda(inv_scale)))
}
