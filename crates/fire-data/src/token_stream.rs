//! Causal LLM token stream dataset, binary `.bin` shard reader, and deterministic next-token
//! `(inputs, targets)` mini-batch loader.

use std::fs;
use std::path::Path;
use std::sync::Arc;

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};

use crate::dataset::Dataset;
use crate::sampler::{BatchSampler, RandomSampler, SequentialSampler};

/// Binary token shard integer encoding for [`TokenStreamDataset::from_bin_file`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenFileFormat {
    /// Little-endian unsigned 16-bit token IDs (`0..=65535`).
    U16Le,
    /// Little-endian unsigned 32-bit token IDs (must fit in `0..=i32::MAX`).
    U32Le,
    /// Little-endian signed 32-bit token IDs.
    I32Le,
}

impl TokenFileFormat {
    /// Returns the number of bytes per encoded token.
    #[inline]
    pub const fn byte_width(self) -> usize {
        match self {
            Self::U16Le => 2,
            Self::U32Le | Self::I32Le => 4,
        }
    }
}

/// Contiguous token stream segmented into causal next-token prediction samples `(x, y)` of
/// length `seq_len`, where `y[t] = tokens[start + t + 1]`.
#[derive(Debug, Clone)]
pub struct TokenStreamDataset {
    tokens: Vec<i32>,
    seq_len: usize,
}

impl TokenStreamDataset {
    /// Creates a `TokenStreamDataset` from an in-memory token sequence, validating `seq_len >= 1`.
    pub fn from_tokens(tokens: Vec<i32>, seq_len: usize) -> FireResult<Self> {
        if seq_len == 0 {
            return Err(FireError::InvalidArgument(
                "TokenStreamDataset: seq_len must be >= 1".into(),
            ));
        }
        Ok(Self { tokens, seq_len })
    }

    /// Reads a raw binary `.bin`/`.tok.bin` token shard from `path`, validating file-size
    /// alignment against `fmt` and `seq_len >= 1`.
    pub fn from_bin_file(
        path: impl AsRef<Path>,
        fmt: TokenFileFormat,
        seq_len: usize,
    ) -> FireResult<Self> {
        if seq_len == 0 {
            return Err(FireError::InvalidArgument(
                "TokenStreamDataset: seq_len must be >= 1".into(),
            ));
        }
        let path_ref = path.as_ref();
        let bytes = fs::read(path_ref).map_err(|e| {
            FireError::IoError(format!(
                "Failed to read token shard '{}': {e}",
                path_ref.display()
            ))
        })?;
        let width = fmt.byte_width();
        if !bytes.len().is_multiple_of(width) {
            return Err(FireError::InvalidArgument(format!(
                "Token shard '{}' byte length {} is not aligned to {width}-byte {:?} tokens",
                path_ref.display(),
                bytes.len(),
                fmt
            )));
        }

        let count = bytes.len() / width;
        let mut tokens = Vec::with_capacity(count);
        match fmt {
            TokenFileFormat::U16Le => {
                for &chunk in bytes.as_chunks::<2>().0 {
                    tokens.push(i32::from(u16::from_le_bytes(chunk)));
                }
            }
            TokenFileFormat::U32Le => {
                for (idx, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
                    let raw = u32::from_le_bytes(chunk);
                    let val = i32::try_from(raw).map_err(|_| {
                        FireError::InvalidArgument(format!(
                            "Token shard '{}': U32Le token {raw} at index {idx} exceeds i32::MAX",
                            path_ref.display()
                        ))
                    })?;
                    tokens.push(val);
                }
            }
            TokenFileFormat::I32Le => {
                for &chunk in bytes.as_chunks::<4>().0 {
                    tokens.push(i32::from_le_bytes(chunk));
                }
            }
        }
        Self::from_tokens(tokens, seq_len)
    }

    /// Returns the sequence length `T` of each causal sample.
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.seq_len
    }

    /// Returns the backing flat token sequence.
    #[inline]
    pub fn tokens(&self) -> &[i32] {
        &self.tokens
    }
}

impl Dataset for TokenStreamDataset {
    type Item = (Vec<i32>, Vec<i32>);

    #[inline]
    fn len(&self) -> usize {
        self.tokens.len().saturating_sub(1) / self.seq_len
    }

    fn get(&self, index: usize) -> FireResult<Self::Item> {
        let total = self.len();
        if index >= total {
            return Err(FireError::OutOfBounds(format!(
                "TokenStreamDataset index {index} out of bounds for length {total}"
            )));
        }
        let start = index * self.seq_len;
        let end = start + self.seq_len;
        let x = self.tokens[start..end].to_vec();
        let y = self.tokens[start + 1..end + 1].to_vec();
        Ok((x, y))
    }
}

/// Deterministic causal LLM mini-batch loader yielding `(x, y)` `I32` tensor pairs of shape
/// `[B, T]` on `device`.
#[derive(Debug, Clone)]
pub struct TokenBatchLoader {
    dataset: Arc<TokenStreamDataset>,
    batch_size: usize,
    drop_last: bool,
    shuffle: bool,
    seed: u64,
    device: Device,
    batches: Vec<Vec<usize>>,
    cursor: usize,
}

impl TokenBatchLoader {
    /// Creates a `TokenBatchLoader` directly from an in-memory token vector.
    pub fn from_tokens(
        tokens: Vec<i32>,
        batch_size: usize,
        seq_len: usize,
        drop_last: bool,
        shuffle: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if batch_size == 0 {
            return Err(FireError::InvalidArgument(
                "TokenBatchLoader: batch_size must be >= 1".into(),
            ));
        }
        let dataset = Arc::new(TokenStreamDataset::from_tokens(tokens, seq_len)?);
        Self::from_dataset(dataset, batch_size, drop_last, shuffle, seed, device)
    }

    /// Creates a `TokenBatchLoader` by reading a raw binary token shard from `path`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_bin_file(
        path: impl AsRef<Path>,
        fmt: TokenFileFormat,
        batch_size: usize,
        seq_len: usize,
        drop_last: bool,
        shuffle: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if batch_size == 0 {
            return Err(FireError::InvalidArgument(
                "TokenBatchLoader: batch_size must be >= 1".into(),
            ));
        }
        let dataset = Arc::new(TokenStreamDataset::from_bin_file(path, fmt, seq_len)?);
        Self::from_dataset(dataset, batch_size, drop_last, shuffle, seed, device)
    }

    /// Creates a `TokenBatchLoader` over an existing shared [`TokenStreamDataset`].
    pub fn from_dataset(
        dataset: Arc<TokenStreamDataset>,
        batch_size: usize,
        drop_last: bool,
        shuffle: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if batch_size == 0 {
            return Err(FireError::InvalidArgument(
                "TokenBatchLoader: batch_size must be >= 1".into(),
            ));
        }
        let batches = build_token_batches(dataset.len(), batch_size, drop_last, shuffle, seed);
        Ok(Self {
            dataset,
            batch_size,
            drop_last,
            shuffle,
            seed,
            device,
            batches,
            cursor: 0,
        })
    }

    /// Returns the total number of mini-batches in the current epoch.
    #[inline]
    pub fn num_batches(&self) -> usize {
        self.batches.len()
    }

    /// Returns `true` when the loader yields zero mini-batches.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.batches.is_empty()
    }

    /// Returns the configured mini-batch size `B`.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Returns the configured sequence length `T`.
    #[inline]
    pub fn seq_len(&self) -> usize {
        self.dataset.seq_len()
    }

    /// Returns the target device for yielded `(x, y)` tensors.
    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    /// Resets the epoch cursor to `0` and deterministically rebuilds the batch plan,
    /// advancing the epoch seed when `shuffle == true`.
    pub fn reset(&mut self) {
        if self.shuffle {
            self.seed = self.seed.wrapping_add(1);
        }
        self.batches = build_token_batches(
            self.dataset.len(),
            self.batch_size,
            self.drop_last,
            self.shuffle,
            self.seed,
        );
        self.cursor = 0;
    }

    /// Returns the next `(inputs, targets)` pair of contiguous `[B, T]` `I32` tensors on
    /// `self.device`, or `Ok(None)` when the epoch is exhausted.
    pub fn next_batch(&mut self) -> FireResult<Option<(Tensor, Tensor)>> {
        let Some(indices) = self.batches.get(self.cursor) else {
            return Ok(None);
        };
        let bsz = indices.len();
        let seq_len = self.dataset.seq_len();
        let total = bsz.checked_mul(seq_len).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "TokenBatchLoader: batch size {bsz} * seq_len {seq_len} overflows usize"
            ))
        })?;
        let mut x_flat = Vec::with_capacity(total);
        let mut y_flat = Vec::with_capacity(total);
        let tokens = self.dataset.tokens();

        for &sample_idx in indices {
            let start = sample_idx * seq_len;
            let end = start + seq_len;
            let x_slice = tokens.get(start..end).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "TokenBatchLoader: sample {sample_idx} input slice [{start}..{end}) out of bounds"
                ))
            })?;
            let y_slice = tokens.get(start + 1..end + 1).ok_or_else(|| {
                FireError::OutOfBounds(format!(
                    "TokenBatchLoader: sample {sample_idx} target slice [{}..{}) out of bounds",
                    start + 1,
                    end + 1
                ))
            })?;
            x_flat.extend_from_slice(x_slice);
            y_flat.extend_from_slice(y_slice);
        }

        let x = Tensor::from_i32(&x_flat, &[bsz, seq_len], self.device)?;
        let y = Tensor::from_i32(&y_flat, &[bsz, seq_len], self.device)?;
        self.cursor += 1;
        Ok(Some((x, y)))
    }

    /// Collects all remaining mini-batches in the current epoch into a `Vec`.
    pub fn collect_all_batches(&mut self) -> FireResult<Vec<(Tensor, Tensor)>> {
        let remaining = self.batches.len().saturating_sub(self.cursor);
        let mut out = Vec::with_capacity(remaining);
        while let Some(batch) = self.next_batch()? {
            out.push(batch);
        }
        Ok(out)
    }
}

fn build_token_batches(
    num_samples: usize,
    batch_size: usize,
    drop_last: bool,
    shuffle: bool,
    seed: u64,
) -> Vec<Vec<usize>> {
    if shuffle {
        BatchSampler::new(RandomSampler::new(num_samples, seed), batch_size, drop_last)
            .map(|mut bs| bs.batches())
            .unwrap_or_default()
    } else {
        BatchSampler::new(SequentialSampler::new(num_samples), batch_size, drop_last)
            .map(|mut bs| bs.batches())
            .unwrap_or_default()
    }
}
