//! Native CUDA device-cursor KV-cache decode, RoPE+RMSNorm, `topk`, and `multinomial` dispatchers.

use fire_types::{Device, FireError, FireResult, Shape};

use crate::{
    cuda, ensure_same_device, record_cuda_op, BinaryOp, StorageBuffer, TensorView, UnaryOp,
};

pub use crate::cuda::MultinomialRngInput;

/// Device-cursor dual `(Q, K)` half-split RoPE + unweighted RMSNorm + scale forward on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn run_qk_rope_rms_norm_pos_cuda(
    q: TensorView<'_>,
    k: TensorView<'_>,
    cos: TensorView<'_>,
    sin: TensorView<'_>,
    cache_seqlens: TensorView<'_>,
    eps: f32,
    scale_q: f32,
    scale_k: f32,
    conj: bool,
) -> FireResult<(StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = q.device() else {
        return Err(FireError::DeviceMismatch(
            "qk_rope_rms_norm_pos expects CUDA".into(),
        ));
    };
    for v in [k, cos, sin, cache_seqlens] {
        ensure_same_device(q.device(), v.device(), "qk_rope_rms_norm_pos")?;
    }
    let (yq, yk) = cuda::cuda_context_for_ordinal(ordinal)?.run_qk_rope_rms_norm_pos(
        q,
        k,
        cos,
        sin,
        cache_seqlens,
        eps,
        scale_q,
        scale_k,
        conj,
    )?;
    record_cuda_op(ordinal);
    Ok((StorageBuffer::Cuda(yq), StorageBuffer::Cuda(yk)))
}

/// Native CUDA in-place KV-cache attention (`flash_attn_with_kvcache`) with device `cache_seqlens`.
#[allow(clippy::too_many_arguments)]
pub fn run_flash_attn_with_kvcache_cuda(
    q: TensorView<'_>,
    k_cache: TensorView<'_>,
    v_cache: TensorView<'_>,
    k_new: Option<TensorView<'_>>,
    v_new: Option<TensorView<'_>>,
    cache_seqlens: TensorView<'_>,
    causal: bool,
    window_left: i64,
    scale: f32,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = q.device() else {
        return Err(FireError::DeviceMismatch(
            "flash_attn_with_kvcache expects CUDA".into(),
        ));
    };
    for v in [k_cache, v_cache, cache_seqlens] {
        ensure_same_device(q.device(), v.device(), "flash_attn_with_kvcache")?;
    }
    if let Some(kn) = k_new {
        ensure_same_device(q.device(), kn.device(), "flash_attn_with_kvcache")?;
    }
    if let Some(vn) = v_new {
        ensure_same_device(q.device(), vn.device(), "flash_attn_with_kvcache")?;
    }
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_flash_attn_with_kvcache(
        q,
        k_cache,
        v_cache,
        k_new,
        v_new,
        cache_seqlens,
        causal,
        window_left,
        scale,
    )?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Runs stable `topk` along `dim` natively on CUDA across all 15 non-complex dtypes.
pub fn run_topk_cuda(
    x: TensorView<'_>,
    k: usize,
    dim: usize,
    largest: bool,
    sorted: bool,
) -> FireResult<(Shape, StorageBuffer, StorageBuffer)> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(format!(
            "run_topk_cuda requires CUDA input, got {}",
            x.device()
        )));
    };
    let (shape, vals, idxs) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_topk_cuda(x, k, dim, largest, sorted)?;
    record_cuda_op(ordinal);
    Ok((shape, StorageBuffer::Cuda(vals), StorageBuffer::Cuda(idxs)))
}

/// Draws `num_samples` `I64` category indices per row natively on CUDA (`cpu_fallback_ops == 0`).
pub fn run_multinomial_cuda(
    probs: TensorView<'_>,
    num_samples: usize,
    replacement: bool,
    rng_input: MultinomialRngInput<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    let Device::Cuda(ordinal) = probs.device() else {
        return Err(FireError::DeviceMismatch(format!(
            "run_multinomial_cuda requires CUDA input, got {}",
            probs.device()
        )));
    };
    let (shape, idxs) = cuda::cuda_context_for_ordinal(ordinal)?.run_multinomial_cuda(
        probs,
        num_samples,
        replacement,
        rng_input,
    )?;
    record_cuda_op(ordinal);
    Ok((shape, StorageBuffer::Cuda(idxs)))
}

/// Returns `true` if the active CUDA stream for `ordinal` on the current thread is capturing.
#[inline]
pub fn is_cuda_stream_capturing(ordinal: usize) -> bool {
    cuda::async_rt::current_cuda_stream(ordinal).is_capturing()
}

/// Pins a resource (such as a cached inference weight tensor) to the active CUDA Graph capture
/// pool on `ordinal` so it outlives the captured `CUgraphExec`.
#[inline]
pub fn pin_cuda_capture_resource(
    ordinal: usize,
    resource: Box<dyn std::any::Any + Send + Sync>,
) -> bool {
    cuda::pool::graph_capture::pin_resource(ordinal, resource)
}

/// Runs `tril` (`upper == false`) or `triu` (`upper == true`) natively on CUDA across all 17 dtypes.
pub fn run_tril_triu_cuda(
    x: TensorView<'_>,
    diagonal: isize,
    upper: bool,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(format!(
            "run_tril_triu_cuda requires CUDA input, got {}",
            x.device()
        )));
    };
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_tril_triu_cuda(x, diagonal, upper)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Runs `any` (`is_all == false`) or `all` (`is_all == true`) natively on CUDA across all 17 dtypes.
pub fn run_any_all_cuda(
    x: TensorView<'_>,
    dim: Option<usize>,
    keepdim: bool,
    is_all: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(format!(
            "run_any_all_cuda requires CUDA input, got {}",
            x.device()
        )));
    };
    let (shape, out) =
        cuda::cuda_context_for_ordinal(ordinal)?.run_any_all_cuda(x, dim, keepdim, is_all)?;
    record_cuda_op(ordinal);
    Ok((shape, StorageBuffer::Cuda(out)))
}

/// Runs broadcast integer binary (`Add`/`Sub`/`Mul`) natively on CUDA with telemetry recording.
pub fn run_int_binary_cuda(
    op: BinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
    out_shape: &Shape,
) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = a.device() else {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_binary_cuda requires CUDA input, got {}",
            a.device()
        )));
    };
    ensure_same_device(a.device(), b.device(), "run_int_binary_cuda")?;
    let out = cuda::cuda_context_for_ordinal(ordinal)?.run_binary_broadcast(op, a, b, out_shape)?;
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}

/// Runs integer unary (`Abs`/`Neg`) natively on CUDA with telemetry recording.
pub fn run_int_unary_cuda(op: UnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    let Device::Cuda(ordinal) = x.device() else {
        return Err(FireError::DeviceMismatch(format!(
            "run_int_unary_cuda requires CUDA input, got {}",
            x.device()
        )));
    };
    let ctx = cuda::cuda_context_for_ordinal(ordinal)?;
    let numel = x.shape.checked_numel()?;
    if numel == 0 {
        let out = ctx.alloc_zeroed(0)?;
        record_cuda_op(ordinal);
        return Ok(StorageBuffer::Cuda(out));
    }
    let byte_len = numel
        .checked_mul(x.dtype.byte_size())
        .ok_or_else(|| FireError::OutOfBounds("run_int_unary_cuda byte size overflow".into()))?;
    let mut out = ctx.alloc_uninit(byte_len)?;
    if x.is_contiguous() {
        let StorageBuffer::Cuda(cb) = x.buf else {
            return Err(FireError::DeviceMismatch(
                "run_int_unary_cuda expected CUDA storage".into(),
            ));
        };
        ctx.launch_unary(cb, &mut out, x.offset, numel, op, x.dtype)?;
    } else {
        let owned = ctx.run_contiguous_copy(x)?;
        ctx.launch_unary(&owned, &mut out, 0, numel, op, x.dtype)?;
    }
    record_cuda_op(ordinal);
    Ok(StorageBuffer::Cuda(out))
}
