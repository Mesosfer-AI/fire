//! Grouped-Query Causal Self-Attention (`CausalSelfAttention`), pre-norm SwiGLU
//! `TransformerBlock`, and full autoregressive `GPT` model supporting RoPE, QK-Norm,
//! sliding-window attention, and preallocated `KVCache` decoding.

use fire_backend::SdpaOpts;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::embedding::Embedding;
use crate::linear::Linear;
use crate::mlp_drop::{MlpActivation, MLP};
use crate::module::Module;
use crate::rope_kv::{KVCache, RotaryEmbedding};

const DEFAULT_RMS_EPS: f32 = 1e-5;

/// Multi-head / Grouped-Query causal self-attention block (`q_proj`, `k_proj`, `v_proj`, `o_proj`)
/// with optional RoPE, parameterless QK-Norm, sliding-window attention, and `KVCache` support.
#[derive(Debug, Clone)]
pub struct CausalSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    qk_norm: bool,
    window_size: Option<usize>,
    eps: f32,
}

impl CausalSelfAttention {
    /// Creates a standard multi-head `CausalSelfAttention` layer (`n_kv_heads == n_heads`,
    /// no bias, no QK-Norm, full causal context) with model width `dim` split across `n_heads`.
    pub fn new(dim: usize, n_heads: usize, seed: u64, device: Device) -> FireResult<Self> {
        Self::new_gqa(dim, n_heads, n_heads, false, false, None, seed, device)
    }

    /// Creates a configurable Grouped-Query `CausalSelfAttention` layer supporting `num_kv_heads`,
    /// optional projection biases, parameterless QK-Norm, and sliding-window attention.
    #[allow(clippy::too_many_arguments)]
    pub fn new_gqa(
        embed_dim: usize,
        num_heads: usize,
        num_kv_heads: usize,
        bias: bool,
        qk_norm: bool,
        window_size: Option<usize>,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if embed_dim == 0 || num_heads == 0 || !embed_dim.is_multiple_of(num_heads) {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention requires embed_dim > 0, num_heads > 0, and embed_dim % num_heads == 0 (got embed_dim={embed_dim}, num_heads={num_heads})"
            )));
        }
        if num_kv_heads == 0 || num_kv_heads > num_heads || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention requires 0 < num_kv_heads <= num_heads and num_heads % num_kv_heads == 0 (got num_heads={num_heads}, num_kv_heads={num_kv_heads})"
            )));
        }
        if let Some(0) = window_size {
            return Err(FireError::InvalidArgument(
                "CausalSelfAttention window_size must be >= 1 when specified".into(),
            ));
        }

        let head_dim = embed_dim / num_heads;
        let kv_dim = num_kv_heads * head_dim;
        let q_proj = Linear::new(embed_dim, embed_dim, bias, seed, device)?;
        let k_proj = Linear::new(embed_dim, kv_dim, bias, seed.wrapping_add(1), device)?;
        let v_proj = Linear::new(embed_dim, kv_dim, bias, seed.wrapping_add(2), device)?;
        let o_proj = Linear::new(embed_dim, embed_dim, bias, seed.wrapping_add(3), device)?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            dim: embed_dim,
            n_heads: num_heads,
            n_kv_heads: num_kv_heads,
            head_dim,
            qk_norm,
            window_size,
            eps: DEFAULT_RMS_EPS,
        })
    }

    /// Constructs a bias-free `CausalSelfAttention` layer from explicit weight tensors:
    /// `wq [D, D]`, `wk [H_kv * D_h, D]`, `wv [H_kv * D_h, D]`, and `wo [D, D]`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_qkv_weights(
        wq: Tensor,
        wk: Tensor,
        wv: Tensor,
        wo: Tensor,
        num_heads: usize,
        num_kv_heads: usize,
        qk_norm: bool,
        window_size: Option<usize>,
        eps: f32,
    ) -> FireResult<Self> {
        if num_heads == 0
            || num_kv_heads == 0
            || num_kv_heads > num_heads
            || !num_heads.is_multiple_of(num_kv_heads)
        {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention requires 0 < num_kv_heads <= num_heads and num_heads % num_kv_heads == 0 (got num_heads={num_heads}, num_kv_heads={num_kv_heads})"
            )));
        }
        if let Some(0) = window_size {
            return Err(FireError::InvalidArgument(
                "CausalSelfAttention window_size must be >= 1 when specified".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention eps must be finite and >= 0, got {eps}"
            )));
        }

        let q_proj = Linear::from_tensors(wq, None)?;
        let k_proj = Linear::from_tensors(wk, None)?;
        let v_proj = Linear::from_tensors(wv, None)?;
        let o_proj = Linear::from_tensors(wo, None)?;

        let dim = q_proj.in_features();
        if !dim.is_multiple_of(num_heads) {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention embed_dim {dim} must be divisible by num_heads {num_heads}"
            )));
        }
        let head_dim = dim / num_heads;
        let kv_dim = num_kv_heads * head_dim;

        if q_proj.out_features() != dim {
            return Err(FireError::ShapeMismatch(format!(
                "CausalSelfAttention wq must have shape [{dim}, {dim}], got [{}, {}]",
                q_proj.out_features(),
                q_proj.in_features()
            )));
        }
        if k_proj.in_features() != dim || k_proj.out_features() != kv_dim {
            return Err(FireError::ShapeMismatch(format!(
                "CausalSelfAttention wk must have shape [{kv_dim}, {dim}], got [{}, {}]",
                k_proj.out_features(),
                k_proj.in_features()
            )));
        }
        if v_proj.in_features() != dim || v_proj.out_features() != kv_dim {
            return Err(FireError::ShapeMismatch(format!(
                "CausalSelfAttention wv must have shape [{kv_dim}, {dim}], got [{}, {}]",
                v_proj.out_features(),
                v_proj.in_features()
            )));
        }
        if o_proj.in_features() != dim || o_proj.out_features() != dim {
            return Err(FireError::ShapeMismatch(format!(
                "CausalSelfAttention wo must have shape [{dim}, {dim}], got [{}, {}]",
                o_proj.out_features(),
                o_proj.in_features()
            )));
        }

        let dev = q_proj.weight().device();
        for (name, layer) in [("wk", &k_proj), ("wv", &v_proj), ("wo", &o_proj)] {
            if layer.weight().device() != dev {
                return Err(FireError::DeviceMismatch(format!(
                    "CausalSelfAttention {name} on {} differs from wq on {dev}",
                    layer.weight().device()
                )));
            }
        }

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            dim,
            n_heads: num_heads,
            n_kv_heads: num_kv_heads,
            head_dim,
            qk_norm,
            window_size,
            eps,
        })
    }

    /// Overrides the epsilon used by QK-Norm (defaults to `1e-5`).
    pub fn with_eps(mut self, eps: f32) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention eps must be finite and >= 0, got {eps}"
            )));
        }
        self.eps = eps;
        Ok(self)
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    #[inline]
    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    #[inline]
    pub fn n_kv_heads(&self) -> usize {
        self.n_kv_heads
    }

    #[inline]
    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    #[inline]
    pub fn qk_norm(&self) -> bool {
        self.qk_norm
    }

    #[inline]
    pub fn window_size(&self) -> Option<usize> {
        self.window_size
    }

    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    #[inline]
    pub fn q_proj(&self) -> &Linear {
        &self.q_proj
    }

    #[inline]
    pub fn k_proj(&self) -> &Linear {
        &self.k_proj
    }

    #[inline]
    pub fn v_proj(&self) -> &Linear {
        &self.v_proj
    }

    #[inline]
    pub fn o_proj(&self) -> &Linear {
        &self.o_proj
    }

    /// Moves all four projection layers to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        Ok(Self {
            q_proj: self.q_proj.to_device(dev)?,
            k_proj: self.k_proj.to_device(dev)?,
            v_proj: self.v_proj.to_device(dev)?,
            o_proj: self.o_proj.to_device(dev)?,
            dim: self.dim,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            qk_norm: self.qk_norm,
            window_size: self.window_size,
            eps: self.eps,
        })
    }

    /// Runs causal self-attention on 3D input `x [B, T, D]` with optional RoPE, QK-Norm,
    /// sliding-window masking, GQA, and preallocated `KVCache` state.
    ///
    /// When `kv_cache` is provided, writes the projected `(K, V)` into `layer_idx` and advances
    /// the cache cursor once the final layer (`layer_idx + 1 == cache.n_layers()`) completes.
    pub fn forward_with_rope_kv(
        &self,
        x: &Tensor,
        rope: Option<&RotaryEmbedding>,
        offset: usize,
        kv_cache: Option<&mut KVCache>,
        layer_idx: usize,
    ) -> FireResult<Tensor> {
        if x.rank() != 3 || x.dims()[2] != self.dim {
            return Err(FireError::ShapeMismatch(format!(
                "CausalSelfAttention expects 3D input [B, T, {}], got {}",
                self.dim,
                x.shape()
            )));
        }
        let b = x.dims()[0];
        let t = x.dims()[1];
        let d = self.dim;

        let mut q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let mut k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, t, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, t, self.n_kv_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;

        if let Some(rotary) = rope {
            q = rotary.apply(&q, offset)?;
            k = rotary.apply(&k, offset)?;
        }

        if self.qk_norm {
            q = q.rms_norm_opt(None, self.eps)?;
            k = k.rms_norm_opt(None, self.eps)?;
        }

        let enable_gqa = self.n_kv_heads != self.n_heads;
        let attn = if let Some(cache) = kv_cache {
            let cache_pos_before = cache.seq_len();
            let (k_ctx, v_ctx) = cache.update(layer_idx, &k, &v)?;
            let t_k = k_ctx.dims()[2];

            let out = if t == 1 && t_k > 1 {
                // Single-token autoregressive decode at absolute position `t_k - 1`:
                // `is_causal` must be `false` so query 0 attends to all cached keys (or the
                // most recent `window_size` keys when sliding-window attention is configured).
                let (k_win, v_win) = match self.window_size {
                    Some(w) if t_k > w => {
                        let start = t_k - w;
                        (k_ctx.narrow(2, start, w)?, v_ctx.narrow(2, start, w)?)
                    }
                    _ => (k_ctx, v_ctx),
                };
                q.sdpa_ext(
                    &k_win,
                    &v_win,
                    SdpaOpts {
                        is_causal: false,
                        enable_gqa,
                        window_size: None,
                        scale: None,
                    },
                )?
            } else if t == 0 || cache_pos_before == 0 {
                // Prefill from empty cache (`t_q == t_k`) or empty sequence.
                q.sdpa_ext(
                    &k_ctx,
                    &v_ctx,
                    SdpaOpts {
                        is_causal: true,
                        enable_gqa,
                        window_size: self.window_size,
                        scale: None,
                    },
                )?
            } else {
                // Multi-token continuation into a non-empty KV cache (`cache_pos_before > 0, t > 1`).
                let mut step_outs = Vec::with_capacity(t);
                for qi in 0..t {
                    let end = cache_pos_before + qi + 1;
                    let start = self.window_size.map_or(0, |w| end.saturating_sub(w));
                    let q_i = q.narrow(2, qi, 1)?;
                    let k_i = k_ctx.narrow(2, start, end - start)?;
                    let v_i = v_ctx.narrow(2, start, end - start)?;
                    step_outs.push(q_i.sdpa_ext(
                        &k_i,
                        &v_i,
                        SdpaOpts {
                            is_causal: false,
                            enable_gqa,
                            window_size: None,
                            scale: None,
                        },
                    )?);
                }
                let refs: Vec<&Tensor> = step_outs.iter().collect();
                Tensor::cat(&refs, 2)?
            };

            if layer_idx + 1 == cache.n_layers() {
                cache.advance(t)?;
            }
            out
        } else {
            q.sdpa_ext(
                &k,
                &v,
                SdpaOpts {
                    is_causal: true,
                    enable_gqa,
                    window_size: self.window_size,
                    scale: None,
                },
            )?
        };

        let merged = attn.transpose(1, 2)?.contiguous()?.reshape(&[b, t, d])?;
        self.o_proj.forward(&merged)
    }

    /// Computes causal multi-head/GQA attention on 3D input `x` of shape `[B, T, D]` without RoPE or KV cache.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_with_rope_kv(x, None, 0, None, 0)
    }

    /// Returns all projection parameter tensors in deterministic order (`q`, `k`, `v`, `o`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(8);
        params.extend(self.q_proj.parameters());
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.o_proj.parameters());
        params
    }

    /// Returns all named parameters prefixed by projection (`q_proj.*`, `k_proj.*`, `v_proj.*`, `o_proj.*`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(8);
        for (prefix, layer) in [
            ("q_proj", &self.q_proj),
            ("k_proj", &self.k_proj),
            ("v_proj", &self.v_proj),
            ("o_proj", &self.o_proj),
        ] {
            for (name, tensor) in layer.named_parameters() {
                out.push((format!("{prefix}.{name}"), tensor));
            }
        }
        out
    }
}

impl Module for CausalSelfAttention {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CausalSelfAttention::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        CausalSelfAttention::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        CausalSelfAttention::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.q_proj.to_device_dtype(device, dtype)?;
        self.k_proj.to_device_dtype(device, dtype)?;
        self.v_proj.to_device_dtype(device, dtype)?;
        self.o_proj.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

/// Configuration for a decoder-only [`GPT`] language model with RoPE, GQA, QK-Norm,
/// sliding-window attention, parameterless RMSNorm, and SwiGLU MLP blocks.
#[derive(Debug, Clone)]
pub struct GPTConfig {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub mlp_hidden: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub qk_norm: bool,
    pub window_size: Option<usize>,
}

impl Default for GPTConfig {
    fn default() -> Self {
        Self {
            vocab_size: 32768,
            max_seq_len: 2048,
            n_layer: 12,
            n_head: 6,
            n_kv_head: 6,
            n_embd: 768,
            mlp_hidden: 2048,
            rope_theta: 10000.0,
            rms_eps: DEFAULT_RMS_EPS,
            qk_norm: true,
            window_size: None,
        }
    }
}

impl GPTConfig {
    /// Per-head attention feature width (`n_embd / n_head`).
    #[inline]
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }

    /// Validates all architectural invariants required to instantiate [`GPT`].
    pub fn validate(&self) -> FireResult<()> {
        if self.vocab_size == 0
            || self.max_seq_len == 0
            || self.n_layer == 0
            || self.n_head == 0
            || self.n_kv_head == 0
            || self.n_embd == 0
            || self.mlp_hidden == 0
        {
            return Err(FireError::InvalidArgument(format!(
                "GPTConfig dimensions must all be > 0, got {self:?}"
            )));
        }
        if !self.n_embd.is_multiple_of(self.n_head) {
            return Err(FireError::InvalidArgument(format!(
                "GPTConfig n_embd ({}) must be divisible by n_head ({})",
                self.n_embd, self.n_head
            )));
        }
        if self.n_kv_head > self.n_head || !self.n_head.is_multiple_of(self.n_kv_head) {
            return Err(FireError::InvalidArgument(format!(
                "GPTConfig requires 0 < n_kv_head <= n_head and n_head % n_kv_head == 0 (got n_head={}, n_kv_head={})",
                self.n_head, self.n_kv_head
            )));
        }
        let head_dim = self.head_dim();
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(FireError::InvalidArgument(format!(
                "GPTConfig head_dim (n_embd / n_head = {head_dim}) must be positive and even for RoPE"
            )));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GPTConfig rope_theta must be finite and > 0, got {}",
                self.rope_theta
            )));
        }
        if !self.rms_eps.is_finite() || self.rms_eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GPTConfig rms_eps must be finite and >= 0, got {}",
                self.rms_eps
            )));
        }
        if let Some(0) = self.window_size {
            return Err(FireError::InvalidArgument(
                "GPTConfig window_size must be >= 1 when specified".into(),
            ));
        }
        Ok(())
    }
}

/// Pre-norm Transformer decoder block combining parameterless RMSNorm, GQA causal self-attention,
/// residual connections, and a SwiGLU feed-forward [`MLP`].
#[derive(Debug, Clone)]
pub struct TransformerBlock {
    pub attn: CausalSelfAttention,
    pub mlp: MLP,
    pub rms_eps: f32,
}

impl TransformerBlock {
    /// Creates a new `TransformerBlock` configured according to `config`.
    pub fn new(config: &GPTConfig, seed: u64, device: Device) -> FireResult<Self> {
        config.validate()?;
        let attn = CausalSelfAttention::new_gqa(
            config.n_embd,
            config.n_head,
            config.n_kv_head,
            false,
            config.qk_norm,
            config.window_size,
            seed,
            device,
        )?
        .with_eps(config.rms_eps)?;
        let mlp = MLP::new(
            config.n_embd,
            config.mlp_hidden,
            MlpActivation::SwiGLU,
            false,
            seed.wrapping_add(4),
            device,
        )?;
        Ok(Self {
            attn,
            mlp,
            rms_eps: config.rms_eps,
        })
    }

    /// Constructs a `TransformerBlock` from explicit attention and MLP submodules.
    pub fn from_parts(attn: CausalSelfAttention, mlp: MLP, rms_eps: f32) -> FireResult<Self> {
        if !rms_eps.is_finite() || rms_eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "TransformerBlock rms_eps must be finite and >= 0, got {rms_eps}"
            )));
        }
        if attn.dim() != mlp.in_dim() {
            return Err(FireError::ShapeMismatch(format!(
                "TransformerBlock attn dim {} does not match mlp in_dim {}",
                attn.dim(),
                mlp.in_dim()
            )));
        }
        Ok(Self { attn, mlp, rms_eps })
    }

    /// Runs the pre-norm Transformer block:
    /// `x = x + attn(rms_norm(x))` followed by `x = x + mlp(rms_norm(x))`.
    pub fn forward_block(
        &self,
        x: &Tensor,
        rope: Option<&RotaryEmbedding>,
        offset: usize,
        kv_cache: Option<&mut KVCache>,
        layer_idx: usize,
    ) -> FireResult<Tensor> {
        let h1 = x.rms_norm_opt(None, self.rms_eps)?;
        let attn_out = self
            .attn
            .forward_with_rope_kv(&h1, rope, offset, kv_cache, layer_idx)?;
        let x = x.add(&attn_out)?;
        let h2 = x.rms_norm_opt(None, self.rms_eps)?;
        let mlp_out = self.mlp.forward(&h2)?;
        x.add(&mlp_out)
    }

    /// Runs the block forward pass without RoPE or KV cache.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_block(x, None, 0, None, 0)
    }

    /// Moves attention and MLP submodules to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        Ok(Self {
            attn: self.attn.to_device(dev)?,
            mlp: self.mlp.to_device(dev)?,
            rms_eps: self.rms_eps,
        })
    }

    /// Returns all parameter tensors owned by this block (`attn` followed by `mlp`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = self.attn.parameters();
        params.extend(self.mlp.parameters());
        params
    }

    /// Returns named parameters prefixed by submodule (`attn.*`, `mlp.*`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::new();
        for (name, tensor) in self.attn.named_parameters() {
            out.push((format!("attn.{name}"), tensor));
        }
        for (name, tensor) in self.mlp.named_parameters() {
            out.push((format!("mlp.{name}"), tensor));
        }
        out
    }
}

impl Module for TransformerBlock {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        TransformerBlock::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        TransformerBlock::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        TransformerBlock::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.attn.to_device_dtype(device, dtype)?;
        self.mlp.to_device_dtype(device, dtype)?;
        Ok(())
    }
}

/// Decoder-only Transformer language model with untied token embeddings and LM head,
/// pre-norm parameterless RMSNorm, RoPE, QK-Norm, GQA, SwiGLU MLP blocks, and `KVCache` decoding.
#[derive(Debug, Clone)]
#[allow(clippy::upper_case_acronyms)]
pub struct GPT {
    pub config: GPTConfig,
    pub wte: Embedding,
    pub blocks: Vec<TransformerBlock>,
    pub lm_head: Linear,
    pub rope: RotaryEmbedding,
}

impl GPT {
    /// Initializes a deterministic `GPT` model from `config` on `device`.
    pub fn new(config: GPTConfig, seed: u64, device: Device) -> FireResult<Self> {
        config.validate()?;
        let wte = Embedding::new(config.vocab_size, config.n_embd, seed, device)?;
        let mut blocks = Vec::with_capacity(config.n_layer);
        for i in 0..config.n_layer {
            let block_seed = seed
                .wrapping_add(1)
                .wrapping_add((i as u64).wrapping_mul(16));
            blocks.push(TransformerBlock::new(&config, block_seed, device)?);
        }
        let lm_head_seed = seed
            .wrapping_add(1)
            .wrapping_add((config.n_layer as u64).wrapping_mul(16));
        let lm_head = Linear::new(
            config.n_embd,
            config.vocab_size,
            false,
            lm_head_seed,
            device,
        )?;
        let rope = RotaryEmbedding::new(
            config.head_dim(),
            config.max_seq_len,
            config.rope_theta,
            device,
        )?;

        Ok(Self {
            config,
            wte,
            blocks,
            lm_head,
            rope,
        })
    }

    /// Constructs a `GPT` model from explicit validated submodules.
    pub fn from_parts(
        config: GPTConfig,
        wte: Embedding,
        blocks: Vec<TransformerBlock>,
        lm_head: Linear,
        rope: RotaryEmbedding,
    ) -> FireResult<Self> {
        config.validate()?;
        if blocks.len() != config.n_layer {
            return Err(FireError::InvalidArgument(format!(
                "GPT expected {} blocks, got {}",
                config.n_layer,
                blocks.len()
            )));
        }
        if wte.vocab_size() != config.vocab_size || wte.embedding_dim() != config.n_embd {
            return Err(FireError::ShapeMismatch(format!(
                "GPT wte expected [{}, {}], got [{}, {}]",
                config.vocab_size,
                config.n_embd,
                wte.vocab_size(),
                wte.embedding_dim()
            )));
        }
        if lm_head.in_features() != config.n_embd || lm_head.out_features() != config.vocab_size {
            return Err(FireError::ShapeMismatch(format!(
                "GPT lm_head expected [{}, {}], got [{}, {}]",
                config.vocab_size,
                config.n_embd,
                lm_head.out_features(),
                lm_head.in_features()
            )));
        }
        if rope.head_dim() != config.head_dim() {
            return Err(FireError::ShapeMismatch(format!(
                "GPT rope head_dim {} does not match config head_dim {}",
                rope.head_dim(),
                config.head_dim()
            )));
        }
        Ok(Self {
            config,
            wte,
            blocks,
            lm_head,
            rope,
        })
    }

    /// Runs the forward pass on 2D integer `tokens [B, T]` with optional `kv_cache`,
    /// returning vocabulary logits of shape `[B, T, vocab_size]`.
    pub fn forward_logits(
        &self,
        tokens: &Tensor,
        mut kv_cache: Option<&mut KVCache>,
    ) -> FireResult<Tensor> {
        if tokens.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "GPT::forward_logits expects 2D token tensor [B, T], got {}",
                tokens.shape()
            )));
        }
        if let Some(ref cache) = kv_cache {
            if cache.n_layers() != self.blocks.len() {
                return Err(FireError::InvalidArgument(format!(
                    "GPT::forward_logits KVCache has {} layers, expected {}",
                    cache.n_layers(),
                    self.blocks.len()
                )));
            }
            if cache.batch_size() != tokens.dims()[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "GPT::forward_logits KVCache batch_size {} does not match tokens batch {}",
                    cache.batch_size(),
                    tokens.dims()[0]
                )));
            }
        }

        let offset = kv_cache.as_deref().map_or(0, KVCache::seq_len);
        let mut x = self.wte.forward_indices(tokens)?;
        for (layer_idx, block) in self.blocks.iter().enumerate() {
            x = block.forward_block(
                &x,
                Some(&self.rope),
                offset,
                kv_cache.as_deref_mut(),
                layer_idx,
            )?;
        }
        x = x.rms_norm_opt(None, self.config.rms_eps)?;
        self.lm_head.forward(&x)
    }

    /// Computes vocabulary logits `[B, T, V]` and scalar mean cross-entropy loss against
    /// 2D integer `targets [B, T]`.
    pub fn forward_loss(&self, tokens: &Tensor, targets: &Tensor) -> FireResult<(Tensor, Tensor)> {
        if tokens.rank() != 2 || targets.rank() != 2 || tokens.dims() != targets.dims() {
            return Err(FireError::ShapeMismatch(format!(
                "GPT::forward_loss expects matching 2D tokens and targets [B, T], got {} and {}",
                tokens.shape(),
                targets.shape()
            )));
        }
        let logits = self.forward_logits(tokens, None)?;
        let flat_len = tokens.dims()[0] * tokens.dims()[1];
        let flat_logits = logits.reshape(&[flat_len, self.config.vocab_size])?;
        let flat_targets = targets.reshape(&[flat_len])?;
        let loss = flat_logits.cross_entropy(&flat_targets)?;
        Ok((logits, loss))
    }

    /// Runs greedy argmax autoregressive decoding under `no_grad` using a preallocated [`KVCache`],
    /// returning `[B, T_prompt + max_new_tokens]` in the same integer dtype as `prompt`.
    pub fn generate(&self, prompt: &Tensor, max_new_tokens: usize) -> FireResult<Tensor> {
        if prompt.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "GPT::generate expects 2D prompt [B, T], got {}",
                prompt.shape()
            )));
        }
        if !matches!(prompt.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "GPT::generate expects I32 or I64 prompt tokens, got {}",
                prompt.dtype()
            )));
        }
        let batch_size = prompt.dims()[0];
        let prompt_len = prompt.dims()[1];
        if batch_size == 0 || prompt_len == 0 {
            return Err(FireError::InvalidArgument(format!(
                "GPT::generate requires non-empty prompt [B > 0, T > 0], got {}",
                prompt.shape()
            )));
        }
        if max_new_tokens == 0 {
            return Ok(prompt.clone());
        }

        let total_len = prompt_len.checked_add(max_new_tokens).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "GPT::generate sequence length overflow: prompt_len={prompt_len}, max_new_tokens={max_new_tokens}"
            ))
        })?;
        let device = self.wte.weight().device();
        if prompt.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "GPT::generate prompt on {} does not match model on {device}",
                prompt.device()
            )));
        }
        let cache_dtype = self.wte.weight().dtype();
        let prompt_dtype = prompt.dtype();

        no_grad(|| -> FireResult<Tensor> {
            let mut cache = KVCache::new(
                self.config.n_layer,
                batch_size,
                self.config.n_kv_head,
                total_len,
                self.config.head_dim(),
                cache_dtype,
                device,
            )?;

            let mut logits = self.forward_logits(prompt, Some(&mut cache))?;
            let mut generated = Vec::with_capacity(max_new_tokens + 1);
            generated.push(prompt.clone());

            for step in 0..max_new_tokens {
                let seq = logits.dims()[1];
                let last_logits = logits.narrow(1, seq - 1, 1)?.squeeze_dim(1)?;
                let next_i32 = last_logits.argmax_dim(-1, true)?;
                let next_out = if prompt_dtype == DType::I32 {
                    next_i32.clone()
                } else {
                    next_i32.to_dtype(prompt_dtype)?
                };
                generated.push(next_out);

                if step + 1 < max_new_tokens {
                    logits = self.forward_logits(&next_i32, Some(&mut cache))?;
                }
            }

            let refs: Vec<&Tensor> = generated.iter().collect();
            Tensor::cat(&refs, 1)
        })
    }

    /// Moves all parameters and the RoPE cache to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            blocks.push(block.to_device(dev)?);
        }
        Ok(Self {
            config: self.config.clone(),
            wte: self.wte.to_device(dev)?,
            blocks,
            lm_head: self.lm_head.to_device(dev)?,
            rope: self.rope.to_device(dev)?,
        })
    }

    /// Returns all trainable parameters (`wte`, `blocks[0..n_layer]`, `lm_head`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = self.wte.parameters();
        for block in &self.blocks {
            params.extend(block.parameters());
        }
        params.extend(self.lm_head.parameters());
        params
    }

    /// Returns named parameters (`wte.*`, `blocks.{i}.*`, `lm_head.*`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.named_parameters_with_prefix("")
    }

    /// Returns named parameters optionally prefixed with `prefix` (when non-empty).
    pub fn named_parameters_with_prefix(&self, prefix: &str) -> Vec<(String, Tensor)> {
        let fmt_key = |sub: &str, name: &str| {
            if prefix.is_empty() {
                format!("{sub}.{name}")
            } else {
                format!("{prefix}.{sub}.{name}")
            }
        };
        let mut out = Vec::new();
        for (name, tensor) in self.wte.named_parameters() {
            out.push((fmt_key("wte", &name), tensor));
        }
        for (idx, block) in self.blocks.iter().enumerate() {
            let block_key = format!("blocks.{idx}");
            for (name, tensor) in block.named_parameters() {
                out.push((fmt_key(&block_key, &name), tensor));
            }
        }
        for (name, tensor) in self.lm_head.named_parameters() {
            out.push((fmt_key("lm_head", &name), tensor));
        }
        out
    }
}

impl Module for GPT {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_logits(x, None)
    }

    fn parameters(&self) -> Vec<Tensor> {
        GPT::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        GPT::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.wte.to_device_dtype(device, dtype)?;
        for block in &mut self.blocks {
            block.to_device_dtype(device, dtype)?;
        }
        self.lm_head.to_device_dtype(device, dtype)?;
        if let Some(dev) = device {
            if dev != self.rope.device() {
                self.rope = self.rope.to_device(dev)?;
            }
        }
        Ok(())
    }
}
