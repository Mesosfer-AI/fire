//! `EmbeddingBag` and `EmbeddingBagMode` implementations matching `torch.nn.EmbeddingBag`.

use fire_tensor::{no_grad, CompareOp, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use super::{cast_dtype, validate_float_tensor};
use crate::module::{convert_tensor, Module};

/// Reduction mode for [`EmbeddingBag`], matching `torch.nn.EmbeddingBag`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EmbeddingBagMode {
    Sum,
    #[default]
    Mean,
    Max,
}

/// Computes sums, means, or maxima of bags of embeddings matching `torch.nn.EmbeddingBag`.
#[derive(Debug, Clone)]
pub struct EmbeddingBag {
    pub weight: Tensor,
    pub num_embeddings: usize,
    pub embedding_dim: usize,
    pub mode: EmbeddingBagMode,
    pub padding_idx: Option<usize>,
    training: bool,
}

impl EmbeddingBag {
    /// Creates an `EmbeddingBag` table `[num_embeddings, embedding_dim]` initialized from `N(0, 1)`.
    pub fn new(
        num_embeddings: usize,
        embedding_dim: usize,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if num_embeddings == 0 || embedding_dim == 0 {
            return Err(FireError::InvalidArgument(format!(
                "EmbeddingBag num_embeddings ({num_embeddings}) and embedding_dim ({embedding_dim}) must be > 0"
            )));
        }
        if let Some(pidx) = padding_idx {
            if pidx >= num_embeddings {
                return Err(FireError::OutOfBounds(format!(
                    "EmbeddingBag padding_idx ({pidx}) must be < num_embeddings ({num_embeddings})"
                )));
            }
        }
        let weight = if device == Device::Meta {
            Tensor::zeros(&[num_embeddings, embedding_dim], DType::F32, Device::Meta)?
                .with_requires_grad(true)
        } else {
            let mut rng = Generator::new(seed);
            let w = Tensor::randn_with_gen(&[num_embeddings, embedding_dim], &mut rng, device)?;
            if let Some(pidx) = padding_idx {
                no_grad(|| w.select(0, pidx as isize)?.zero_())?;
            }
            w.with_requires_grad(true)
        };
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
            training: true,
        })
    }

    /// Constructs an `EmbeddingBag` from an existing 2D `weight [num_embeddings, embedding_dim]`.
    pub fn from_weight(
        weight: Tensor,
        mode: EmbeddingBagMode,
        padding_idx: Option<usize>,
    ) -> FireResult<Self> {
        validate_float_tensor("EmbeddingBag weight", &weight)?;
        if weight.rank() != 2 || weight.dims()[0] == 0 || weight.dims()[1] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "EmbeddingBag weight must be non-empty 2D [V, D], got {}",
                weight.shape()
            )));
        }
        let num_embeddings = weight.dims()[0];
        let embedding_dim = weight.dims()[1];
        if let Some(pidx) = padding_idx {
            if pidx >= num_embeddings {
                return Err(FireError::OutOfBounds(format!(
                    "EmbeddingBag padding_idx ({pidx}) must be < num_embeddings ({num_embeddings})"
                )));
            }
        }
        Ok(Self {
            weight,
            num_embeddings,
            embedding_dim,
            mode,
            padding_idx,
            training: true,
        })
    }

    /// Runs `EmbeddingBag` on either 2D `input [B, L]` (`offsets = None`) or 1D `input [total]`
    /// with `offsets = Some([B])`, and optional `per_sample_weights` (only valid for `Sum` mode).
    pub fn forward_bags(
        &self,
        input: &Tensor,
        offsets: Option<&Tensor>,
        per_sample_weights: Option<&Tensor>,
    ) -> FireResult<Tensor> {
        if !matches!(input.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "EmbeddingBag input must be I32 or I64, got {}",
                input.dtype()
            )));
        }
        if input.device() != self.weight.device() {
            return Err(FireError::DeviceMismatch(format!(
                "EmbeddingBag input on {} differs from weight on {}",
                input.device(),
                self.weight.device()
            )));
        }
        if per_sample_weights.is_some() && self.mode != EmbeddingBagMode::Sum {
            return Err(FireError::InvalidArgument(
                "EmbeddingBag per_sample_weights is only supported when mode == Sum".into(),
            ));
        }

        let (flat_input, bag_ranges, num_bags) = match (input.rank(), offsets) {
            (2, None) => {
                let b = input.dims()[0];
                let l = input.dims()[1];
                let ranges: Vec<(usize, usize)> = (0..b).map(|i| (i * l, (i + 1) * l)).collect();
                (input.contiguous()?.reshape(&[b * l])?, ranges, b)
            }
            (1, Some(off)) => {
                if off.rank() != 1 || !matches!(off.dtype(), DType::I32 | DType::I64) {
                    return Err(FireError::ShapeMismatch(format!(
                        "EmbeddingBag offsets must be 1D I32/I64, got {} ({})",
                        off.shape(),
                        off.dtype()
                    )));
                }
                let b = off.dims()[0];
                let total = input.dims()[0];
                if input.device() == Device::Meta {
                    return Tensor::zeros(
                        &[b, self.embedding_dim],
                        self.weight.dtype(),
                        Device::Meta,
                    );
                }
                let off_vals = off.to_index_usize_vec(total + 1, "EmbeddingBag offsets")?;
                let mut ranges = Vec::with_capacity(b);
                for i in 0..b {
                    let s = off_vals[i];
                    let e = if i + 1 < b { off_vals[i + 1] } else { total };
                    if e < s {
                        return Err(FireError::InvalidArgument(format!(
                            "EmbeddingBag offsets must be monotonically non-decreasing: off[{i}]={s} > {e}"
                        )));
                    }
                    ranges.push((s, e));
                }
                (input.clone(), ranges, b)
            }
            (1, None) => {
                return Err(FireError::InvalidArgument(
                    "EmbeddingBag 1D input requires offsets".into(),
                ));
            }
            (2, Some(_)) => {
                return Err(FireError::InvalidArgument(
                    "EmbeddingBag 2D input cannot be passed with offsets".into(),
                ));
            }
            (r, _) => {
                return Err(FireError::ShapeMismatch(format!(
                    "EmbeddingBag expects 1D or 2D input, got rank {r}"
                )));
            }
        };

        if input.device() == Device::Meta || num_bags == 0 {
            return Tensor::zeros(
                &[num_bags, self.embedding_dim],
                self.weight.dtype(),
                self.weight.device(),
            );
        }

        let total = flat_input.dims()[0];
        let d = self.embedding_dim;
        if total == 0 {
            return Tensor::zeros(&[num_bags, d], self.weight.dtype(), self.weight.device());
        }

        let flat_ids = flat_input.to_index_usize_vec(self.num_embeddings, "EmbeddingBag")?;
        let mut emb = self.weight.embedding(&flat_input)?;

        if let Some(pidx) = self.padding_idx {
            let pad_mask = flat_input
                .compare_scalar_i64(CompareOp::Eq, pidx as i64)?
                .unsqueeze(1)?;
            emb = emb.masked_fill(&pad_mask, 0.0)?;
        }

        if let Some(psw) = per_sample_weights {
            if psw.shape() != input.shape() {
                return Err(FireError::ShapeMismatch(format!(
                    "EmbeddingBag per_sample_weights {} != input {}",
                    psw.shape(),
                    input.shape()
                )));
            }
            let psw_col = cast_dtype(&psw.contiguous()?.reshape(&[total, 1])?, emb.dtype())?;
            emb = emb.mul(&psw_col)?;
        }

        match self.mode {
            EmbeddingBagMode::Sum | EmbeddingBagMode::Mean => {
                let mut valid_counts = vec![0usize; num_bags];
                let mut active_pos = Vec::with_capacity(total);
                for (b, &(s, e)) in bag_ranges.iter().enumerate() {
                    for (pos, &id) in flat_ids.iter().enumerate().take(e).skip(s) {
                        if self.padding_idx != Some(id) {
                            valid_counts[b] += 1;
                            active_pos.push((pos, b));
                        }
                    }
                }
                // Scatter only elements belonging to some bag range [s..e).
                if active_pos.is_empty() {
                    return Tensor::zeros(&[num_bags, d], emb.dtype(), emb.device());
                }
                let pos_idx: Vec<i32> = active_pos.iter().map(|&(p, _)| p as i32).collect();
                let dst_bag: Vec<i32> = active_pos.iter().map(|&(_, b)| b as i32).collect();
                let pos_t = Tensor::from_i32(&pos_idx, &[pos_idx.len()], emb.device())?;
                let active_emb = emb.index_select(0, &pos_t)?;
                let dst_t = Tensor::from_i32(&dst_bag, &[dst_bag.len(), 1], emb.device())?
                    .expand(&[dst_bag.len(), d])?;
                let summed = Tensor::zeros(&[num_bags, d], emb.dtype(), emb.device())?
                    .scatter_add(0, &dst_t, &active_emb)?;

                if self.mode == EmbeddingBagMode::Sum {
                    Ok(summed)
                } else {
                    let denoms: Vec<f64> = valid_counts.iter().map(|&c| c.max(1) as f64).collect();
                    let denom_t = cast_dtype(
                        &Tensor::from_f64(&denoms, &[num_bags, 1], emb.device())?,
                        emb.dtype(),
                    )?;
                    summed.div(&denom_t)
                }
            }
            EmbeddingBagMode::Max => {
                let mut rows = Vec::with_capacity(num_bags);
                for &(s, e) in &bag_ranges {
                    let valid: Vec<i32> = (s..e)
                        .filter(|&pos| self.padding_idx != Some(flat_ids[pos]))
                        .map(|pos| pos as i32)
                        .collect();
                    if valid.is_empty() {
                        rows.push(Tensor::zeros(&[1, d], emb.dtype(), emb.device())?);
                    } else {
                        let idx_t = Tensor::from_i32(&valid, &[valid.len()], emb.device())?;
                        let bag_emb = emb.index_select(0, &idx_t)?;
                        rows.push(bag_emb.max_dim(0, true)?);
                    }
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Tensor::cat(&refs, 0)
            }
        }
    }

    /// Forward pass for 2D `input [B, L]` without offsets.
    pub fn forward(&self, input: &Tensor) -> FireResult<Tensor> {
        self.forward_bags(input, None, None)
    }

    pub fn parameters(&self) -> Vec<Tensor> {
        vec![self.weight.clone()]
    }

    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        vec![("weight".to_string(), self.weight.clone())]
    }
}

impl Module for EmbeddingBag {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        EmbeddingBag::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        EmbeddingBag::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        EmbeddingBag::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.weight = convert_tensor(&self.weight, device, dtype, true)?;
        Ok(())
    }
}
