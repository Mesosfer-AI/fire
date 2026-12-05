//! Multi-head causal self-attention backed by tiled Flash-style scaled dot-product attention.

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};

use crate::linear::Linear;
use crate::module::Module;

/// Multi-head causal self-attention block (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
#[derive(Debug, Clone)]
pub struct CausalSelfAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    dim: usize,
    n_heads: usize,
    head_dim: usize,
}

impl CausalSelfAttention {
    /// Creates a `CausalSelfAttention` layer with model width `dim` split across `n_heads`.
    pub fn new(dim: usize, n_heads: usize, seed: u64, device: Device) -> FireResult<Self> {
        if dim == 0 || n_heads == 0 || !dim.is_multiple_of(n_heads) {
            return Err(FireError::InvalidArgument(format!(
                "CausalSelfAttention requires dim > 0, n_heads > 0, and dim % n_heads == 0 (got dim={dim}, n_heads={n_heads})"
            )));
        }
        let head_dim = dim / n_heads;
        let q_proj = Linear::new(dim, dim, false, seed, device)?;
        let k_proj = Linear::new(dim, dim, false, seed.wrapping_add(1), device)?;
        let v_proj = Linear::new(dim, dim, false, seed.wrapping_add(2), device)?;
        let o_proj = Linear::new(dim, dim, false, seed.wrapping_add(3), device)?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            dim,
            n_heads,
            head_dim,
        })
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
    pub fn head_dim(&self) -> usize {
        self.head_dim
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
            head_dim: self.head_dim,
        })
    }

    /// Computes causal multi-head attention on 3D input `x` of shape `[B, T, D]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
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

        let q = self
            .q_proj
            .forward(x)?
            .reshape(&[b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(x)?
            .reshape(&[b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(x)?
            .reshape(&[b, t, self.n_heads, self.head_dim])?
            .transpose(1, 2)?
            .contiguous()?;

        let attn = q.sdpa(&k, &v, true)?;
        let merged = attn.transpose(1, 2)?.contiguous()?.reshape(&[b, t, d])?;
        self.o_proj.forward(&merged)
    }

    /// Returns all projection parameter tensors in deterministic order (`q`, `k`, `v`, `o`).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(4);
        params.extend(self.q_proj.parameters());
        params.extend(self.k_proj.parameters());
        params.extend(self.v_proj.parameters());
        params.extend(self.o_proj.parameters());
        params
    }

    /// Returns all named parameters prefixed by projection (`q_proj.*`, `k_proj.*`, `v_proj.*`, `o_proj.*`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut out = Vec::with_capacity(4);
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
}
