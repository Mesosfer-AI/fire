//! Token embedding table lookup using compact `I32` indices.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::module::{convert_tensor, Module};

/// Lookup table mapping integer token IDs (`DType::I32`) to dense vectors of size `dim`.
#[derive(Debug, Clone)]
pub struct Embedding {
    weight: Tensor,
    vocab_size: usize,
    embedding_dim: usize,
}

impl Embedding {
    /// Creates an `Embedding` table of shape `[vocab, dim]` initialized with deterministic
    /// scaled normal draws (`std = 1 / sqrt(dim)`). Allocates `0 B` on `Device::Meta`.
    pub fn new(vocab: usize, dim: usize, seed: u64, device: Device) -> FireResult<Self> {
        if vocab == 0 || dim == 0 {
            return Err(FireError::InvalidArgument(format!(
                "Embedding vocab and dim must be > 0, got vocab={vocab}, dim={dim}"
            )));
        }

        let weight = if device == Device::Meta {
            Tensor::zeros(&[vocab, dim], DType::F32, Device::Meta)?.with_requires_grad(true)
        } else {
            let scale = 1.0 / (dim as f32).sqrt();
            let mut rng = Generator::new(seed);
            let numel = vocab.checked_mul(dim).ok_or_else(|| {
                FireError::InvalidArgument(format!("Embedding size overflow: {vocab} * {dim}"))
            })?;
            let mut vals = Vec::with_capacity(numel);
            for _ in 0..numel {
                vals.push(rng.next_normal_f32() * scale);
            }
            Tensor::from_f32(&vals, &[vocab, dim], device)?.with_requires_grad(true)
        };

        Ok(Self {
            weight,
            vocab_size: vocab,
            embedding_dim: dim,
        })
    }

    /// Constructs an `Embedding` layer from an existing 2D `weight [vocab, dim]` tensor.
    pub fn from_weight(weight: Tensor) -> FireResult<Self> {
        if weight.rank() != 2 || weight.dims()[0] == 0 || weight.dims()[1] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "Embedding weight must be non-empty 2D [vocab, dim], got {}",
                weight.shape()
            )));
        }
        let vocab_size = weight.dims()[0];
        let embedding_dim = weight.dims()[1];
        Ok(Self {
            weight,
            vocab_size,
            embedding_dim,
        })
    }

    #[inline]
    pub fn weight(&self) -> &Tensor {
        &self.weight
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn embedding_dim(&self) -> usize {
        self.embedding_dim
    }

    /// Moves the embedding table to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        Ok(Self {
            weight,
            vocab_size: self.vocab_size,
            embedding_dim: self.embedding_dim,
        })
    }

    /// Gathers embeddings for `indices` (`DType::I32` or `DType::I64`), returning `[...indices.shape, dim]`.
    pub fn forward_indices(&self, indices: &Tensor) -> FireResult<Tensor> {
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "Embedding expects I32 or I64 indices, got {}",
                indices.dtype()
            )));
        }
        if indices.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "Embedding indices on {} do not match weight on {}",
                indices.device(),
                self.weight.device()
            )));
        }
        self.weight.embedding(indices)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

impl Module for Embedding {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        self.forward_indices(x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Embedding::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Embedding::named_parameters(self)
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        Ok(())
    }
}
