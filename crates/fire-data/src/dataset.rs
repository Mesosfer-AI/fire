//! Map-style dataset abstraction and zero-copy `TensorDataset` matching PyTorch `torch.utils.data`.

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

/// Map-style dataset supporting random access by sample index across worker threads.
pub trait Dataset: Send + Sync {
    /// Sample type returned by [`Dataset::get`].
    type Item: Send;

    /// Total number of samples in this dataset.
    fn len(&self) -> usize;

    /// Returns `true` when the dataset contains zero samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieves the sample at `index`.
    fn get(&self, index: usize) -> FireResult<Self::Item>;
}

/// Dataset wrapping one or more tensors sharing the same first-dimension sample count.
///
/// Each sample `i` is extracted via zero-copy [`Tensor::select`] along dimension `0`.
#[derive(Debug, Clone)]
pub struct TensorDataset {
    tensors: Vec<Tensor>,
    num_samples: usize,
}

impl TensorDataset {
    /// Wraps `tensors` into a `TensorDataset` after verifying non-empty input, rank >= 1,
    /// and matching dimension-0 sample counts across all tensors.
    pub fn new(tensors: Vec<Tensor>) -> FireResult<Self> {
        let Some(first) = tensors.first() else {
            return Err(FireError::InvalidArgument(
                "TensorDataset requires at least one tensor".into(),
            ));
        };
        if first.rank() == 0 {
            return Err(FireError::ShapeMismatch(
                "TensorDataset requires tensors with rank >= 1, got 0-D tensor at index 0".into(),
            ));
        }
        let num_samples = first.dims()[0];
        for (idx, tensor) in tensors.iter().enumerate().skip(1) {
            if tensor.rank() == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "TensorDataset requires tensors with rank >= 1, got 0-D tensor at index {idx}"
                )));
            }
            let dim0 = tensor.dims()[0];
            if dim0 != num_samples {
                return Err(FireError::ShapeMismatch(format!(
                    "TensorDataset size mismatch at tensor {idx}: expected dim 0 size {num_samples}, got {dim0}"
                )));
            }
        }
        Ok(Self {
            tensors,
            num_samples,
        })
    }

    /// Returns the underlying tensors stored in this dataset.
    #[inline]
    pub fn tensors(&self) -> &[Tensor] {
        &self.tensors
    }
}

impl Dataset for TensorDataset {
    type Item = Vec<Tensor>;

    #[inline]
    fn len(&self) -> usize {
        self.num_samples
    }

    fn get(&self, index: usize) -> FireResult<Vec<Tensor>> {
        if index >= self.num_samples {
            return Err(FireError::OutOfBounds(format!(
                "TensorDataset index {index} out of bounds for length {}",
                self.num_samples
            )));
        }
        let idx = isize::try_from(index).map_err(|_| {
            FireError::OutOfBounds(format!(
                "TensorDataset index {index} exceeds addressable isize range"
            ))
        })?;
        self.tensors.iter().map(|t| t.select(0, idx)).collect()
    }
}
