//! Rotary Positional Embeddings (`RotaryEmbedding`, `apply_rotary_emb`) and preallocated
//! multi-layer autoregressive key-value cache (`KVCache`).

use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

/// Fused zero-fallback CUDA half-split RoPE forward with analytical (and higher-order) autograd.
fn apply_rotary_emb_cuda_fwd(x: &Tensor, theta: f32, offset: usize) -> FireResult<Tensor> {
    let out_buf = x.with_view(|vx| fire_backend::run_apply_rope_cuda(vx, theta, offset))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, x.shape().clone(), x.dtype());
    apply_custom_function(
        std::slice::from_ref(x),
        raw_out,
        &[],
        move |_saved, grad_out| {
            let dx = apply_rotary_emb_cuda_bwd(grad_out, theta, offset)?;
            Ok(vec![Some(dx)])
        },
    )
}

/// Fused zero-fallback CUDA half-split RoPE backward (inverse rotation), differentiable for
/// `create_graph = true` via the orthogonal adjoint `apply_rotary_emb_cuda_fwd`.
fn apply_rotary_emb_cuda_bwd(grad_out: &Tensor, theta: f32, offset: usize) -> FireResult<Tensor> {
    let dx_buf =
        grad_out.with_view(|vg| fire_backend::run_apply_rope_backward_cuda(vg, theta, offset))?;
    let raw_dx = Tensor::from_storage_buffer(dx_buf, grad_out.shape().clone(), grad_out.dtype());
    apply_custom_function(
        std::slice::from_ref(grad_out),
        raw_dx,
        &[],
        move |_saved, grad_dx| {
            let d_grad_out = apply_rotary_emb_cuda_fwd(grad_dx, theta, offset)?;
            Ok(vec![Some(d_grad_out)])
        },
    )
}

/// Validates RoPE parameters and computes `[seq_len, head_dim / 2]` `(cos, sin)` tables
/// in `F32` on `device` for positions `start_pos .. start_pos + seq_len`.
fn compute_cos_sin_tables(
    head_dim: usize,
    start_pos: usize,
    seq_len: usize,
    theta: f32,
    device: Device,
) -> FireResult<(Tensor, Tensor)> {
    let half = head_dim / 2;
    let total = seq_len.checked_mul(half).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "RotaryEmbedding table size overflow: seq_len={seq_len}, half={half}"
        ))
    })?;
    if device == Device::Meta || total == 0 {
        let cos = Tensor::zeros(&[seq_len, half], DType::F32, device)?;
        let sin = Tensor::zeros(&[seq_len, half], DType::F32, device)?;
        return Ok((cos, sin));
    }

    let inv_freq: Vec<f32> = (0..half)
        .map(|k| 1.0f32 / theta.powf((2 * k) as f32 / head_dim as f32))
        .collect();

    let mut cos_vals = Vec::with_capacity(total);
    let mut sin_vals = Vec::with_capacity(total);
    for p in 0..seq_len {
        let pos = (start_pos + p) as f32;
        for &freq in &inv_freq {
            let (s, c) = (pos * freq).sin_cos();
            cos_vals.push(c);
            sin_vals.push(s);
        }
    }

    let cos = Tensor::from_f32(&cos_vals, &[seq_len, half], device)?;
    let sin = Tensor::from_f32(&sin_vals, &[seq_len, half], device)?;
    Ok((cos, sin))
}

/// Applies half-split rotary rotation to `x [B, H, T, D]` given 2D `[T, D/2]` `cos`/`sin` tables.
fn apply_half_split_rope(x: &Tensor, cos_2d: &Tensor, sin_2d: &Tensor) -> FireResult<Tensor> {
    let t_len = x.dims()[2];
    let half = x.dims()[3] / 2;

    let cos = no_grad(|| -> FireResult<Tensor> {
        let c = cos_2d.reshape(&[1, 1, t_len, half])?;
        if c.dtype() == x.dtype() {
            Ok(c)
        } else {
            c.to_dtype(x.dtype())
        }
    })?;
    let sin = no_grad(|| -> FireResult<Tensor> {
        let s = sin_2d.reshape(&[1, 1, t_len, half])?;
        if s.dtype() == x.dtype() {
            Ok(s)
        } else {
            s.to_dtype(x.dtype())
        }
    })?;

    let x1 = x.narrow(3, 0, half)?;
    let x2 = x.narrow(3, half, half)?;
    let y1 = x1.mul(&cos)?.sub(&x2.mul(&sin)?)?;
    let y2 = x2.mul(&cos)?.add(&x1.mul(&sin)?)?;
    Tensor::cat(&[&y1, &y2], 3)
}

/// Standalone half-split Rotary Positional Embedding (RoPE) helper for 4D `[B, H, T, D]` tensors.
///
/// Computes `inv_freq[k] = theta^(-2k / D)` for `k in 0..D/2`, rotates `(x[..., :D/2], x[..., D/2:])`
/// by `(cos, sin)` starting at position `offset`, and remains fully differentiable under autograd.
pub fn apply_rotary_emb(x: &Tensor, theta: f32, offset: usize) -> FireResult<Tensor> {
    if x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "apply_rotary_emb expects 4D input [B, H, T, D], got {}",
            x.shape()
        )));
    }
    let head_dim = x.dims()[3];
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "apply_rotary_emb requires positive even head_dim D, got shape {}",
            x.shape()
        )));
    }
    if !theta.is_finite() || theta <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "apply_rotary_emb requires finite theta > 0, got {theta}"
        )));
    }
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "apply_rotary_emb requires floating-point tensor, got {}",
            x.dtype()
        )));
    }

    let t_len = x.dims()[2];
    let _end = offset.checked_add(t_len).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "apply_rotary_emb position overflow: offset={offset}, seq_len={t_len}"
        ))
    })?;

    if matches!(x.device(), Device::Cuda(_))
        && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
    {
        return apply_rotary_emb_cuda_fwd(x, theta, offset);
    }

    let (cos_2d, sin_2d) =
        no_grad(|| compute_cos_sin_tables(head_dim, offset, t_len, theta, x.device()))?;
    apply_half_split_rope(x, &cos_2d, &sin_2d)
}

/// Precomputed Rotary Positional Embedding (RoPE) cache for half-split rotation on `[B, H, T, D]`.
#[derive(Debug, Clone)]
pub struct RotaryEmbedding {
    head_dim: usize,
    max_seq_len: usize,
    theta: f32,
    cos_cache: Tensor,
    sin_cache: Tensor,
}

impl RotaryEmbedding {
    /// Precomputes `cos_cache` and `sin_cache` of shape `[max_seq_len, head_dim / 2]` on `device`.
    pub fn new(
        head_dim: usize,
        max_seq_len: usize,
        theta: f32,
        device: Device,
    ) -> FireResult<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FireError::InvalidArgument(format!(
                "RotaryEmbedding requires positive even head_dim, got {head_dim}"
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "RotaryEmbedding requires finite theta > 0, got {theta}"
            )));
        }

        let (cos_cache, sin_cache) =
            no_grad(|| compute_cos_sin_tables(head_dim, 0, max_seq_len, theta, device))?;

        Ok(Self {
            head_dim,
            max_seq_len,
            theta,
            cos_cache,
            sin_cache,
        })
    }

    /// Head dimension `D` (always positive and even).
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Precomputed maximum cached sequence length.
    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// RoPE base frequency parameter `theta`.
    #[inline]
    pub fn theta(&self) -> f32 {
        self.theta
    }

    /// Device on which the precomputed cos/sin caches reside.
    #[inline]
    pub fn device(&self) -> Device {
        self.cos_cache.device()
    }

    /// Returns a reference to the precomputed `[max_seq_len, head_dim / 2]` cosine cache.
    #[inline]
    pub fn cos_cache(&self) -> &Tensor {
        &self.cos_cache
    }

    /// Returns a reference to the precomputed `[max_seq_len, head_dim / 2]` sine cache.
    #[inline]
    pub fn sin_cache(&self) -> &Tensor {
        &self.sin_cache
    }

    /// Moves the precomputed cosine and sine caches to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let (cos_cache, sin_cache) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
            Ok((
                self.cos_cache.to_device(dev)?,
                self.sin_cache.to_device(dev)?,
            ))
        })?;
        Ok(Self {
            head_dim: self.head_dim,
            max_seq_len: self.max_seq_len,
            theta: self.theta,
            cos_cache,
            sin_cache,
        })
    }

    /// Applies half-split RoPE to `x` of shape `[B, H, T, D]` starting at position `offset`.
    ///
    /// Uses the precomputed cache when `offset + T <= max_seq_len` and computes exact
    /// `[offset..offset + T]` tables on the fly when extending beyond `max_seq_len`.
    pub fn apply(&self, x: &Tensor, offset: usize) -> FireResult<Tensor> {
        if x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "RotaryEmbedding::apply expects 4D input [B, H, T, {}], got {}",
                self.head_dim,
                x.shape()
            )));
        }
        if x.dims()[3] != self.head_dim {
            return Err(FireError::ShapeMismatch(format!(
                "RotaryEmbedding::apply expected head_dim {}, got shape {}",
                self.head_dim,
                x.shape()
            )));
        }
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "RotaryEmbedding::apply requires floating-point tensor, got {}",
                x.dtype()
            )));
        }
        if x.device() != self.cos_cache.device() {
            return Err(FireError::DeviceMismatch(format!(
                "RotaryEmbedding::apply input on {} does not match cache on {}",
                x.device(),
                self.cos_cache.device()
            )));
        }

        let t_len = x.dims()[2];
        let end = offset.checked_add(t_len).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "RotaryEmbedding::apply position overflow: offset={offset}, seq_len={t_len}"
            ))
        })?;

        if matches!(x.device(), Device::Cuda(_))
            && matches!(x.dtype(), DType::F32 | DType::F16 | DType::BF16)
        {
            return apply_rotary_emb_cuda_fwd(x, self.theta, offset);
        }

        let (cos_2d, sin_2d) = if end <= self.max_seq_len {
            no_grad(|| -> FireResult<(Tensor, Tensor)> {
                Ok((
                    self.cos_cache.narrow(0, offset, t_len)?,
                    self.sin_cache.narrow(0, offset, t_len)?,
                ))
            })?
        } else {
            no_grad(|| {
                compute_cos_sin_tables(self.head_dim, offset, t_len, self.theta, x.device())
            })?
        };

        apply_half_split_rope(x, &cos_2d, &sin_2d)
    }
}

/// Preallocated multi-layer autoregressive key-value cache (`[B, H_kv, max_seq_len, D]` per layer).
///
/// Follows the multi-layer cache protocol where `update` writes new tokens into
/// `seq_len .. seq_len + T_new` without advancing `seq_len`, and `advance(T_new)` is called
/// after the final layer processes the step (or `update_and_advance` for single-layer use).
#[derive(Debug, Clone)]
pub struct KVCache {
    n_layers: usize,
    batch_size: usize,
    n_kv_head: usize,
    max_seq_len: usize,
    head_dim: usize,
    dtype: DType,
    device: Device,
    k_layers: Vec<Tensor>,
    v_layers: Vec<Tensor>,
    seq_len: usize,
}

impl KVCache {
    /// Preallocates zeroed key and value buffers `[batch_size, n_kv_head, max_seq_len, head_dim]`
    /// for each of the `n_layers` Transformer layers.
    pub fn new(
        n_layers: usize,
        batch_size: usize,
        n_kv_head: usize,
        max_seq_len: usize,
        head_dim: usize,
        dtype: DType,
        device: Device,
    ) -> FireResult<Self> {
        if n_layers == 0 || batch_size == 0 || n_kv_head == 0 || max_seq_len == 0 || head_dim == 0 {
            return Err(FireError::InvalidArgument(format!(
                "KVCache dimensions must all be > 0 (got n_layers={n_layers}, batch_size={batch_size}, n_kv_head={n_kv_head}, max_seq_len={max_seq_len}, head_dim={head_dim})"
            )));
        }
        if !dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "KVCache requires floating-point dtype, got {dtype}"
            )));
        }

        let shape = [batch_size, n_kv_head, max_seq_len, head_dim];
        let mut k_layers = Vec::with_capacity(n_layers);
        let mut v_layers = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            k_layers.push(Tensor::zeros(&shape, dtype, device)?);
            v_layers.push(Tensor::zeros(&shape, dtype, device)?);
        }

        Ok(Self {
            n_layers,
            batch_size,
            n_kv_head,
            max_seq_len,
            head_dim,
            dtype,
            device,
            k_layers,
            v_layers,
            seq_len: 0,
        })
    }

    /// Writes `k` and `v` of shape `[B, H_kv, T_new, D]` into layer `layer_idx` at
    /// `[.., .., seq_len .. seq_len + T_new, ..]` and returns zero-copy narrowed views
    /// covering `[0 .. seq_len + T_new]`.
    ///
    /// Does not advance `seq_len`; call [`Self::advance`] once all layers finish the step.
    pub fn update(
        &mut self,
        layer_idx: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> FireResult<(Tensor, Tensor)> {
        if layer_idx >= self.n_layers {
            return Err(FireError::OutOfBounds(format!(
                "KVCache::update layer_idx {layer_idx} out of bounds for n_layers {}",
                self.n_layers
            )));
        }
        if k.shape() != v.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "KVCache::update key shape {} does not match value shape {}",
                k.shape(),
                v.shape()
            )));
        }
        if k.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "KVCache::update expects 4D [B, H_kv, T_new, D], got {}",
                k.shape()
            )));
        }
        let [b, h_kv, t_new, d] = [k.dims()[0], k.dims()[1], k.dims()[2], k.dims()[3]];
        if b != self.batch_size || h_kv != self.n_kv_head || d != self.head_dim {
            return Err(FireError::ShapeMismatch(format!(
                "KVCache::update expected [B={}, H_kv={}, T_new, D={}], got {}",
                self.batch_size,
                self.n_kv_head,
                self.head_dim,
                k.shape()
            )));
        }
        if k.device() != self.device || v.device() != self.device {
            return Err(FireError::DeviceMismatch(format!(
                "KVCache::update expected tensors on {}, got k={} and v={}",
                self.device,
                k.device(),
                v.device()
            )));
        }
        if k.dtype() != self.dtype || v.dtype() != self.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "KVCache::update expected dtype {}, got k={} and v={}",
                self.dtype,
                k.dtype(),
                v.dtype()
            )));
        }

        let new_end = self.seq_len.checked_add(t_new).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "KVCache::update sequence length overflow: seq_len={} + t_new={t_new}",
                self.seq_len
            ))
        })?;
        if new_end > self.max_seq_len {
            return Err(FireError::OutOfBounds(format!(
                "KVCache::update exceeds max_seq_len: {} > {}",
                new_end, self.max_seq_len
            )));
        }

        no_grad(|| -> FireResult<(Tensor, Tensor)> {
            if t_new > 0 {
                let k_dst = self.k_layers[layer_idx].narrow(2, self.seq_len, t_new)?;
                let v_dst = self.v_layers[layer_idx].narrow(2, self.seq_len, t_new)?;
                k_dst.copy_(k)?;
                v_dst.copy_(v)?;
            }
            let k_view = self.k_layers[layer_idx].narrow(2, 0, new_end)?;
            let v_view = self.v_layers[layer_idx].narrow(2, 0, new_end)?;
            Ok((k_view, v_view))
        })
    }

    /// Writes `k` and `v` into `layer_idx`, advances `seq_len` by `T_new`, and returns the
    /// narrowed `(k_view, v_view)` covering `[0 .. seq_len]`.
    pub fn update_and_advance(
        &mut self,
        layer_idx: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> FireResult<(Tensor, Tensor)> {
        let views = self.update(layer_idx, k, v)?;
        self.advance(k.dims()[2])?;
        Ok(views)
    }

    /// Advances the cached sequence cursor by `delta` tokens after all layers complete a step.
    pub fn advance(&mut self, delta: usize) -> FireResult<()> {
        let next = self.seq_len.checked_add(delta).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "KVCache::advance overflow: seq_len={} + delta={delta}",
                self.seq_len
            ))
        })?;
        if next > self.max_seq_len {
            return Err(FireError::OutOfBounds(format!(
                "KVCache::advance exceeds max_seq_len: {next} > {}",
                self.max_seq_len
            )));
        }
        self.seq_len = next;
        Ok(())
    }

    /// Returns the currently populated prefix views `(k, v)` of length `seq_len` for `layer_idx`.
    pub fn layer_views(&self, layer_idx: usize) -> FireResult<(Tensor, Tensor)> {
        if layer_idx >= self.n_layers {
            return Err(FireError::OutOfBounds(format!(
                "KVCache::layer_views layer_idx {layer_idx} out of bounds for n_layers {}",
                self.n_layers
            )));
        }
        no_grad(|| -> FireResult<(Tensor, Tensor)> {
            Ok((
                self.k_layers[layer_idx].narrow(2, 0, self.seq_len)?,
                self.v_layers[layer_idx].narrow(2, 0, self.seq_len)?,
            ))
        })
    }

    /// Number of cached tokens currently stored in the cache.
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Maximum sequence capacity allocated in this cache.
    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Number of Transformer layers backed by this cache.
    #[inline]
    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    /// Batch size allocated in this cache.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Number of KV attention heads allocated in this cache.
    #[inline]
    pub fn n_kv_head(&self) -> usize {
        self.n_kv_head
    }

    /// Per-head feature dimension allocated in this cache.
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Element dtype of the cached key and value tensors.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Device on which the cached key and value tensors reside.
    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    /// Resets the sequence cursor back to zero without reallocating storage.
    #[inline]
    pub fn reset(&mut self) {
        self.seq_len = 0;
    }
}
