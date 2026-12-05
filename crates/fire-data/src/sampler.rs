//! Sequential, deterministic Fisher-Yates random, and mini-batch index samplers
//! matching PyTorch `torch.utils.data.sampler`.

use fire_types::{FireError, FireResult, Generator};

/// Strategy for generating an ordered sequence of dataset sample indices for an epoch.
pub trait Sampler {
    /// Generates the sequence of sample indices for the next epoch.
    fn indices(&mut self) -> Vec<usize>;

    /// Total number of indices produced per epoch.
    fn len(&self) -> usize;

    /// Returns `true` when this sampler yields zero indices.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<S: Sampler + ?Sized> Sampler for &mut S {
    fn indices(&mut self) -> Vec<usize> {
        (**self).indices()
    }

    fn len(&self) -> usize {
        (**self).len()
    }
}

/// Samples elements sequentially in ascending order `0..len`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SequentialSampler {
    len: usize,
}

impl SequentialSampler {
    /// Creates a sequential sampler over `len` samples.
    pub fn new(len: usize) -> Self {
        Self { len }
    }
}

impl Sampler for SequentialSampler {
    fn indices(&mut self) -> Vec<usize> {
        (0..self.len).collect()
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

/// Samples elements without replacement using a deterministic unbiased Fisher-Yates shuffle
/// backed by `fire_types::Generator`.
#[derive(Debug, Clone)]
pub struct RandomSampler {
    len: usize,
    rng: Generator,
}

impl RandomSampler {
    /// Creates a deterministic random sampler over `len` samples seeded with `seed`.
    pub fn new(len: usize, seed: u64) -> Self {
        Self {
            len,
            rng: Generator::new(seed),
        }
    }

    /// Creates a random sampler backed by an existing [`Generator`].
    pub fn from_generator(len: usize, rng: Generator) -> Self {
        Self { len, rng }
    }

    /// Resets the underlying PRNG to `seed` for reproducible epoch shuffling.
    pub fn set_seed(&mut self, seed: u64) {
        self.rng.manual_seed(seed);
    }

    /// Returns the seed last supplied to [`Self::new`] or [`Self::set_seed`].
    #[inline]
    pub fn seed(&self) -> u64 {
        self.rng.initial_seed()
    }
}

impl Sampler for RandomSampler {
    fn indices(&mut self) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..self.len).collect();
        if self.len <= 1 {
            return idx;
        }
        // Unbiased Fisher-Yates shuffle via rejection sampling on `next_u64()`.
        for i in (1..self.len).rev() {
            let bound = (i + 1) as u64;
            let threshold = bound.wrapping_neg() % bound;
            let j = loop {
                let r = self.rng.next_u64();
                if r >= threshold {
                    break (r % bound) as usize;
                }
            };
            idx.swap(i, j);
        }
        idx
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

/// Wraps a [`Sampler`] to group sample indices into mini-batches of size `batch_size`.
#[derive(Debug, Clone)]
pub struct BatchSampler<S: Sampler> {
    sampler: S,
    batch_size: usize,
    drop_last: bool,
}

impl<S: Sampler> BatchSampler<S> {
    /// Creates a batch sampler validating that `batch_size >= 1`.
    pub fn new(sampler: S, batch_size: usize, drop_last: bool) -> FireResult<Self> {
        if batch_size == 0 {
            return Err(FireError::InvalidArgument(
                "BatchSampler: batch_size must be >= 1".into(),
            ));
        }
        Ok(Self {
            sampler,
            batch_size,
            drop_last,
        })
    }

    /// Returns the configured mini-batch size.
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Returns `true` if trailing incomplete batches are discarded.
    #[inline]
    pub fn drop_last(&self) -> bool {
        self.drop_last
    }

    /// Returns an immutable reference to the wrapped sampler.
    #[inline]
    pub fn sampler(&self) -> &S {
        &self.sampler
    }

    /// Returns a mutable reference to the wrapped sampler.
    #[inline]
    pub fn sampler_mut(&mut self) -> &mut S {
        &mut self.sampler
    }

    /// Returns the number of mini-batches produced per epoch.
    #[inline]
    pub fn num_batches(&self) -> usize {
        let n = self.sampler.len();
        if self.drop_last {
            n / self.batch_size
        } else {
            n.div_ceil(self.batch_size)
        }
    }

    /// Returns `true` when zero batches will be yielded per epoch.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_batches() == 0
    }

    /// Materializes all mini-batch index vectors for the next epoch.
    pub fn batches(&mut self) -> Vec<Vec<usize>> {
        let indices = self.sampler.indices();
        let mut out = Vec::with_capacity(self.num_batches());
        for chunk in indices.chunks(self.batch_size) {
            if self.drop_last && chunk.len() < self.batch_size {
                break;
            }
            out.push(chunk.to_vec());
        }
        out
    }
}
