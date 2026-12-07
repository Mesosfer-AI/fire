//! Token embedding table lookup using compact `I32`/`I64` indices with optional `max_norm` row clamping.

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::module::{convert_tensor, Module};

/// Lookup table mapping integer token IDs (`DType::I32` or `DType::I64`) to dense vectors of size `dim`.
#[derive(Debug, Clone)]
pub struct Embedding {
    weight: Tensor,
    vocab_size: usize,
    embedding_dim: usize,
    max_norm: Option<f64>,
    norm_type: f64,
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
            max_norm: None,
            norm_type: 2.0,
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
            max_norm: None,
            norm_type: 2.0,
        })
    }

    /// Enables PyTorch-compatible in-place `max_norm` renorming of accessed embedding rows using
    /// the specified `L_p` `norm_type` (default `2.0`).
    ///
    /// During forward lookup, any unique accessed row whose `norm_type`-norm exceeds `max_norm`
    /// is rescaled in place outside autograd (`no_grad`) by `max_norm / (norm + 1e-7)`.
    pub fn with_max_norm(mut self, max_norm: f64, norm_type: f64) -> FireResult<Self> {
        if max_norm.is_nan() || max_norm < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Embedding max_norm must be >= 0 and non-NaN, got {max_norm}"
            )));
        }
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Embedding norm_type must be > 0 and non-NaN, got {norm_type}"
            )));
        }
        self.max_norm = Some(max_norm);
        self.norm_type = norm_type;
        Ok(self)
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

    #[inline]
    pub fn max_norm(&self) -> Option<f64> {
        self.max_norm
    }

    #[inline]
    pub fn norm_type(&self) -> f64 {
        self.norm_type
    }

    /// Moves the embedding table to `dev`, preserving `requires_grad`, `max_norm`, and `norm_type`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let weight = convert_tensor(&self.weight, Some(dev), None, true)?;
        Ok(Self {
            weight,
            vocab_size: self.vocab_size,
            embedding_dim: self.embedding_dim,
            max_norm: self.max_norm,
            norm_type: self.norm_type,
        })
    }

    fn renorm_accessed_rows(&self, indices: &Tensor, max_norm: f64) -> FireResult<()> {
        if !self.weight.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Embedding weight must be floating-point, got {}",
                self.weight.dtype()
            )));
        }
        if self.weight.device() == Device::Meta
            || indices.numel() == 0
            || self.embedding_dim == 0
            || max_norm == f64::INFINITY
        {
            return Ok(());
        }

        let raw_indices: Vec<i64> = match indices.dtype() {
            DType::I32 => indices.to_i32_vec()?.into_iter().map(i64::from).collect(),
            DType::I64 => indices.to_i64_vec()?,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "Embedding indices must be I32 or I64, got {other}"
                )));
            }
        };
        let mut unique_rows: Vec<usize> = Vec::with_capacity(raw_indices.len());
        for &raw_idx in &raw_indices {
            if raw_idx < 0 || (raw_idx as usize) >= self.vocab_size {
                return Err(FireError::OutOfBounds(format!(
                    "Embedding index {raw_idx} out of bounds for vocab size {}",
                    self.vocab_size
                )));
            }
            unique_rows.push(raw_idx as usize);
        }
        unique_rows.sort_unstable();
        unique_rows.dedup();

        let dev = self.weight.device();
        let dt = self.weight.dtype();
        let d = self.embedding_dim;
        let norm_type = self.norm_type;

        no_grad(|| -> FireResult<()> {
            let uniq_i64: Vec<i64> = unique_rows.iter().map(|&r| r as i64).collect();
            let uniq_idx = Tensor::from_i64(&uniq_i64, &[uniq_i64.len()], dev)?;
            let rows = self.weight.index_select(0, &uniq_idx)?;
            let row_vals = rows.to_f64_vec()?;

            let mut changed_idx: Vec<i64> = Vec::new();
            let mut changed_vals: Vec<f64> = Vec::new();
            for (pos, &row_id) in unique_rows.iter().enumerate() {
                let start = pos * d;
                let row = &row_vals[start..start + d];
                let norm = row_lp_norm(row, norm_type);
                if norm > max_norm {
                    changed_idx.push(row_id as i64);
                    if max_norm == 0.0 {
                        changed_vals.resize(changed_vals.len() + d, 0.0);
                    } else {
                        let scale = max_norm / (norm + 1e-7);
                        for &v in row {
                            changed_vals.push(v * scale);
                        }
                    }
                }
            }

            if !changed_idx.is_empty() {
                let dst_idx = Tensor::from_i64(&changed_idx, &[changed_idx.len()], dev)?;
                let scaled = f64_slice_to_tensor(&changed_vals, &[changed_idx.len(), d], dt, dev)?;
                self.weight.index_copy_(0, &dst_idx, &scaled)?;
            }
            Ok(())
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
        if let Some(max_norm) = self.max_norm {
            self.renorm_accessed_rows(indices, max_norm)?;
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

fn row_lp_norm(row: &[f64], norm_type: f64) -> f64 {
    let mut max_abs = 0.0_f64;
    for &v in row {
        if v.is_nan() {
            return f64::NAN;
        }
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 || !max_abs.is_finite() || norm_type == f64::INFINITY {
        return max_abs;
    }
    if norm_type == 1.0 {
        return max_abs * row.iter().map(|&v| v.abs() / max_abs).sum::<f64>();
    }
    if norm_type == 2.0 {
        let sum_sq: f64 = row
            .iter()
            .map(|&v| {
                let s = v / max_abs;
                s * s
            })
            .sum();
        return max_abs * sum_sq.sqrt();
    }
    let sum_p: f64 = row
        .iter()
        .map(|&v| (v.abs() / max_abs).powf(norm_type))
        .sum();
    max_abs * sum_p.powf(1.0 / norm_type)
}

fn f64_slice_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    match dtype {
        DType::F64 => Tensor::from_f64(vals, shape, device),
        DType::F32 => {
            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32s, shape, device)
        }
        other => {
            let t = Tensor::from_f64(vals, shape, Device::Cpu)?.to_dtype(other)?;
            if device == Device::Cpu {
                Ok(t)
            } else {
                t.to_device(device)
            }
        }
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

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{Device, FireError, FireResult};

    use super::*;

    #[test]
    fn embedding_max_norm_validation() -> FireResult<()> {
        let emb = Embedding::new(4, 3, 7, Device::Cpu)?;
        assert_eq!(emb.max_norm(), None);
        assert_eq!(emb.norm_type(), 2.0);
        assert!(matches!(
            emb.clone().with_max_norm(-0.1, 2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            emb.clone().with_max_norm(f64::NAN, 2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            emb.clone().with_max_norm(1.0, 0.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            emb.clone().with_max_norm(1.0, -2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            emb.with_max_norm(1.0, f64::NAN),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn embedding_max_norm_renorms_only_unique_accessed_rows_and_preserves_autograd(
    ) -> FireResult<()> {
        // Row 0: [3, 4] -> L2 norm = 5.0 (accessed twice -> clamped once to ~1.0)
        // Row 1: [6, 8] -> L2 norm = 10.0 (NOT accessed -> must stay untouched)
        // Row 2: [0.3, 0.4] -> L2 norm = 0.5 (accessed -> <= 1.0, untouched)
        let w = Tensor::from_f32(&[3.0, 4.0, 6.0, 8.0, 0.3, 0.4], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let emb = Embedding::from_weight(w)?.with_max_norm(1.0, 2.0)?;
        let idx = Tensor::from_i32(&[0, 0, 2], &[3], Device::Cpu)?;

        let out = emb.forward(&idx)?;
        let out_vals = out.to_f32_vec()?;
        let expected_scale = (1.0_f64 / (5.0_f64 + 1e-7)) as f32;
        assert!((out_vals[0] - 3.0 * expected_scale).abs() < 1e-6);
        assert!((out_vals[1] - 4.0 * expected_scale).abs() < 1e-6);
        assert!((out_vals[2] - 3.0 * expected_scale).abs() < 1e-6);
        assert!((out_vals[3] - 4.0 * expected_scale).abs() < 1e-6);
        assert!((out_vals[4] - 0.3).abs() < 1e-6);
        assert!((out_vals[5] - 0.4).abs() < 1e-6);

        // Weight table mutated in place: row 0 clamped, row 1 untouched, row 2 untouched.
        let w_vals = emb.weight().to_f32_vec()?;
        let row0_norm = (w_vals[0] * w_vals[0] + w_vals[1] * w_vals[1]).sqrt();
        assert!(row0_norm <= 1.0);
        assert!((w_vals[2] - 6.0).abs() < 1e-6);
        assert!((w_vals[3] - 8.0).abs() < 1e-6);
        assert!((w_vals[4] - 0.3).abs() < 1e-6);
        assert!((w_vals[5] - 0.4).abs() < 1e-6);

        // Autograd flows cleanly into embedding weights.
        out.sum_dims(&[], false)?.backward()?;
        let gw = emb.weight().grad().expect("weight grad").to_f32_vec()?;
        assert!((gw[0] - 2.0).abs() < 1e-6);
        assert!((gw[1] - 2.0).abs() < 1e-6);
        assert!((gw[2] - 0.0).abs() < 1e-6);
        assert!((gw[3] - 0.0).abs() < 1e-6);
        assert!((gw[4] - 1.0).abs() < 1e-6);
        assert!((gw[5] - 1.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn embedding_max_norm_l1_and_linf() -> FireResult<()> {
        let w1 = Tensor::from_f64(&[2.0, -3.0, 0.5, 0.2], &[2, 2], Device::Cpu)?;
        let emb1 = Embedding::from_weight(w1)?.with_max_norm(2.0, 1.0)?;
        let idx = Tensor::from_i64(&[0], &[1], Device::Cpu)?;
        let out1 = emb1.forward(&idx)?.to_f64_vec()?;
        let l1 = out1[0].abs() + out1[1].abs();
        assert!(l1 <= 2.0 && (l1 - 2.0).abs() < 1e-5);

        let winf = Tensor::from_f64(&[1.0, -4.0], &[1, 2], Device::Cpu)?;
        let embinf = Embedding::from_weight(winf)?.with_max_norm(1.5, f64::INFINITY)?;
        let outinf = embinf.forward(&idx)?.to_f64_vec()?;
        let linf = outinf[0].abs().max(outinf[1].abs());
        assert!(linf <= 1.5 && (linf - 1.5).abs() < 1e-5);

        // Extreme F64 L1 row scaled by max_abs avoids premature overflow.
        let extreme = Tensor::from_f64(&[1e308, -0.5e308], &[1, 2], Device::Cpu)?;
        let emb_ext = Embedding::from_weight(extreme)?.with_max_norm(1.0, 1.0)?;
        let out_ext = emb_ext.forward(&idx)?.to_f64_vec()?;
        assert!(out_ext[0].is_finite() && out_ext[1].is_finite());
        assert!((out_ext[0] - (2.0 / 3.0)).abs() < 1e-6);
        assert!((out_ext[1] - (-1.0 / 3.0)).abs() < 1e-6);
        Ok(())
    }
}
