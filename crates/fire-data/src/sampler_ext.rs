//! Extended PyTorch-compatible samplers: [`DistributedSampler`] and [`WeightedRandomSampler`].

use fire_types::{FireError, FireResult, Generator};

use crate::sampler::{RandomSampler, Sampler};

/// Returns a uniform 53-bit `f64` in `[0.0, 1.0)`.
#[inline]
fn next_unit_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Returns a uniform 52-bit `f64` strictly in `(0.0, 1.0)` (`[2^-53, 1.0 - 2^-53]`).
#[inline]
fn next_open_unit_f64(rng: &mut Generator) -> f64 {
    (((rng.next_u64() >> 12) as f64) + 0.5) * (1.0 / ((1u64 << 52) as f64))
}

/// Sampler that partitions dataset indices evenly across `num_replicas` distributed workers,
/// matching PyTorch `torch.utils.data.distributed.DistributedSampler`.
///
/// When `shuffle == true`, call [`Self::set_epoch`] at the beginning of each epoch so all ranks
/// deterministically share the same epoch permutation (`seed.wrapping_add(epoch as u64)`) while
/// changing the shuffle order across epochs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DistributedSampler {
    dataset_len: usize,
    num_replicas: usize,
    rank: usize,
    shuffle: bool,
    seed: u64,
    drop_last: bool,
    epoch: usize,
    num_samples: usize,
    total_size: usize,
}

impl DistributedSampler {
    /// Creates a distributed sampler for `rank` out of `num_replicas` workers over a dataset of
    /// length `dataset_len`.
    ///
    /// Validates `num_replicas >= 1`, `rank < num_replicas`, and that `total_size` does not
    /// overflow `usize`.
    pub fn new(
        dataset_len: usize,
        num_replicas: usize,
        rank: usize,
        shuffle: bool,
        seed: u64,
        drop_last: bool,
    ) -> FireResult<Self> {
        if num_replicas == 0 {
            return Err(FireError::InvalidArgument(
                "DistributedSampler: num_replicas must be >= 1".into(),
            ));
        }
        if rank >= num_replicas {
            return Err(FireError::InvalidArgument(format!(
                "DistributedSampler: rank {rank} must be < num_replicas {num_replicas}"
            )));
        }

        let num_samples = if drop_last && !dataset_len.is_multiple_of(num_replicas) {
            dataset_len / num_replicas
        } else {
            dataset_len.div_ceil(num_replicas)
        };
        let total_size = num_samples.checked_mul(num_replicas).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "DistributedSampler: total_size overflows usize for dataset_len={dataset_len}, num_replicas={num_replicas}"
            ))
        })?;

        Ok(Self {
            dataset_len,
            num_replicas,
            rank,
            shuffle,
            seed,
            drop_last,
            epoch: 0,
            num_samples,
            total_size,
        })
    }

    /// Sets the current epoch used to seed deterministic shuffling across all ranks.
    #[inline]
    pub fn set_epoch(&mut self, epoch: usize) {
        self.epoch = epoch;
    }

    /// Returns the currently configured epoch.
    #[inline]
    pub fn epoch(&self) -> usize {
        self.epoch
    }

    /// Returns the number of sample indices yielded for this rank per epoch.
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Returns the padded or truncated total number of sample indices across all ranks.
    #[inline]
    pub fn total_size(&self) -> usize {
        self.total_size
    }

    /// Returns this worker's zero-based rank in `0..num_replicas`.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the total number of participating distributed replicas.
    #[inline]
    pub fn num_replicas(&self) -> usize {
        self.num_replicas
    }

    /// Returns the underlying dataset length.
    #[inline]
    pub fn dataset_len(&self) -> usize {
        self.dataset_len
    }

    /// Returns `true` if sample indices are deterministically shuffled per epoch.
    #[inline]
    pub fn shuffle(&self) -> bool {
        self.shuffle
    }

    /// Returns the base deterministic PRNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Returns `true` if tail samples that do not divide evenly across replicas are dropped.
    #[inline]
    pub fn drop_last(&self) -> bool {
        self.drop_last
    }

    /// Generates this rank's deterministic sample indices for the current [`Self::epoch`].
    pub fn sample_indices(&self) -> Vec<usize> {
        if self.num_samples == 0 {
            return Vec::new();
        }

        let mut indices = if self.shuffle && self.dataset_len > 1 {
            let epoch_seed = self.seed.wrapping_add(self.epoch as u64);
            RandomSampler::new(self.dataset_len, epoch_seed).indices()
        } else {
            (0..self.dataset_len).collect()
        };

        if !self.drop_last {
            let orig_len = indices.len();
            if self.total_size > orig_len && orig_len > 0 {
                indices.reserve(self.total_size - orig_len);
                while indices.len() < self.total_size {
                    let remaining = self.total_size - indices.len();
                    let take = remaining.min(orig_len);
                    indices.extend_from_within(..take);
                }
            }
        } else {
            indices.truncate(self.total_size);
        }

        indices
            .into_iter()
            .skip(self.rank)
            .step_by(self.num_replicas)
            .collect()
    }
}

impl Sampler for DistributedSampler {
    fn indices(&mut self) -> Vec<usize> {
        self.sample_indices()
    }

    #[inline]
    fn len(&self) -> usize {
        self.num_samples
    }
}

/// Samples dataset indices with probability proportional to non-negative weights, with or without
/// replacement, matching PyTorch `torch.utils.data.WeightedRandomSampler`.
#[derive(Debug, Clone)]
pub struct WeightedRandomSampler {
    weights: Vec<f64>,
    positive_indices: Vec<usize>,
    cdf: Vec<f64>,
    log_weights: Vec<f64>,
    num_samples: usize,
    replacement: bool,
    seed: u64,
    epoch: u64,
}

impl WeightedRandomSampler {
    /// Creates a weighted random sampler over `weights`, drawing `num_samples` indices per call.
    ///
    /// # Validation
    /// - Every weight must be finite and `>= 0.0`.
    /// - When `num_samples > 0`, `weights` must be non-empty and contain at least one strictly
    ///   positive weight.
    /// - When `replacement == false`, `num_samples` must not exceed the number of strictly
    ///   positive weights.
    pub fn new(
        weights: &[f64],
        num_samples: usize,
        replacement: bool,
        seed: u64,
    ) -> FireResult<Self> {
        let mut positive_indices = Vec::new();
        let mut positive_weights = Vec::new();
        let mut max_weight = 0.0_f64;

        for (idx, &w) in weights.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "WeightedRandomSampler: weight at index {idx} must be finite and >= 0.0, got {w}"
                )));
            }
            if w > 0.0 {
                positive_indices.push(idx);
                positive_weights.push(w);
                if w > max_weight {
                    max_weight = w;
                }
            }
        }

        if num_samples > 0 {
            if weights.is_empty() {
                return Err(FireError::InvalidArgument(
                    "WeightedRandomSampler: weights must be non-empty when num_samples > 0".into(),
                ));
            }
            if positive_indices.is_empty() {
                return Err(FireError::InvalidArgument(
                    "WeightedRandomSampler: at least one weight must be strictly positive when num_samples > 0"
                        .into(),
                ));
            }
            if !replacement && num_samples > positive_indices.len() {
                return Err(FireError::InvalidArgument(format!(
                    "WeightedRandomSampler: cannot sample {num_samples} samples without replacement from {} positive-weight items",
                    positive_indices.len()
                )));
            }
        }

        // Precompute normalized CDF (scaled by max_weight to avoid overflow/underflow) for
        // replacement sampling, or log-weights for Gumbel-max sampling without replacement.
        let (cdf, log_weights) = if num_samples == 0 || positive_weights.is_empty() {
            (Vec::new(), Vec::new())
        } else if replacement {
            let mut scaled_sum = 0.0_f64;
            let mut prefix = Vec::with_capacity(positive_weights.len());
            for &w in &positive_weights {
                scaled_sum += w / max_weight;
                prefix.push(scaled_sum);
            }
            for c in &mut prefix {
                *c /= scaled_sum;
            }
            if let Some(last) = prefix.last_mut() {
                *last = 1.0;
            }
            (prefix, Vec::new())
        } else {
            let logs = positive_weights.iter().map(|&w| w.ln()).collect();
            (Vec::new(), logs)
        };

        Ok(Self {
            weights: weights.to_vec(),
            positive_indices,
            cdf,
            log_weights,
            num_samples,
            replacement,
            seed,
            epoch: 0,
        })
    }

    /// Returns the configured per-element non-negative weights.
    #[inline]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Returns the number of indices drawn per sample call.
    #[inline]
    pub fn num_samples(&self) -> usize {
        self.num_samples
    }

    /// Returns `true` if sampling is performed with replacement.
    #[inline]
    pub fn replacement(&self) -> bool {
        self.replacement
    }

    /// Returns the base deterministic PRNG seed.
    #[inline]
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Resets the base PRNG seed and epoch counter for reproducible sampling via [`Sampler`].
    #[inline]
    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.epoch = 0;
    }

    /// Draws `num_samples` indices deterministically using the sampler's configured base seed.
    pub fn sample_indices(&self) -> FireResult<Vec<usize>> {
        self.sample_indices_with_seed(self.seed)
    }

    /// Draws `num_samples` indices deterministically using `seed`.
    pub fn sample_indices_with_seed(&self, seed: u64) -> FireResult<Vec<usize>> {
        Ok(self.draw_indices(seed))
    }

    fn draw_indices(&self, seed: u64) -> Vec<usize> {
        if self.num_samples == 0 || self.positive_indices.is_empty() {
            return Vec::new();
        }

        let mut rng = Generator::new(seed);
        if self.replacement {
            let mut out = Vec::with_capacity(self.num_samples);
            let last_pos = self.positive_indices.len().saturating_sub(1);
            for _ in 0..self.num_samples {
                let u = next_unit_f64(&mut rng);
                let pos = self.cdf.partition_point(|&c| c <= u).min(last_pos);
                if let Some(&idx) = self.positive_indices.get(pos) {
                    out.push(idx);
                }
            }
            return out;
        }

        // Weighted sampling without replacement via Gumbel-max top-k keys:
        // key_i = ln(w_i) - ln(-ln(u_i)), monotonically equivalent to Efraimidis-Spirakis
        // u_i^(1 / w_i) while remaining numerically stable across the full f64 exponent range.
        let mut scored: Vec<(f64, usize)> = self
            .positive_indices
            .iter()
            .zip(self.log_weights.iter())
            .map(|(&idx, &log_w)| {
                let u = next_open_unit_f64(&mut rng);
                let key = log_w - (-u.ln()).ln();
                (key, idx)
            })
            .collect();

        let cmp =
            |a: &(f64, usize), b: &(f64, usize)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));

        let k = self.num_samples;
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, cmp);
            scored.truncate(k);
        }
        scored.sort_unstable_by(cmp);
        scored.into_iter().map(|(_, idx)| idx).collect()
    }
}

impl Sampler for WeightedRandomSampler {
    fn indices(&mut self) -> Vec<usize> {
        let draw_seed = self.seed.wrapping_add(self.epoch);
        self.epoch = self.epoch.wrapping_add(1);
        self.draw_indices(draw_seed)
    }

    #[inline]
    fn len(&self) -> usize {
        self.num_samples
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use crate::sampler::BatchSampler;

    use super::*;

    #[test]
    fn distributed_sampler_validation() {
        assert!(matches!(
            DistributedSampler::new(10, 0, 0, true, 0, false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            DistributedSampler::new(10, 2, 2, true, 0, false),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            DistributedSampler::new(10, 2, 5, false, 0, true),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            DistributedSampler::new(usize::MAX, 2, 0, false, 0, false),
            Err(FireError::InvalidArgument(_))
        ));
    }

    #[test]
    fn distributed_sampler_math_and_accessors() -> FireResult<()> {
        let s_div = DistributedSampler::new(8, 4, 2, true, 7, false)?;
        assert_eq!(s_div.dataset_len(), 8);
        assert_eq!(s_div.num_replicas(), 4);
        assert_eq!(s_div.rank(), 2);
        assert!(s_div.shuffle());
        assert_eq!(s_div.seed(), 7);
        assert!(!s_div.drop_last());
        assert_eq!(s_div.epoch(), 0);
        assert_eq!(s_div.num_samples(), 2);
        assert_eq!(s_div.total_size(), 8);
        assert_eq!(s_div.len(), 2);
        assert!(!s_div.is_empty());

        let s_pad = DistributedSampler::new(5, 2, 0, false, 0, false)?;
        assert_eq!(s_pad.num_samples(), 3);
        assert_eq!(s_pad.total_size(), 6);

        let s_drop = DistributedSampler::new(5, 2, 0, false, 0, true)?;
        assert_eq!(s_drop.num_samples(), 2);
        assert_eq!(s_drop.total_size(), 4);

        let s_small_pad = DistributedSampler::new(1, 4, 3, false, 0, false)?;
        assert_eq!(s_small_pad.num_samples(), 1);
        assert_eq!(s_small_pad.total_size(), 4);
        assert_eq!(s_small_pad.sample_indices(), vec![0]);

        let s_small_drop = DistributedSampler::new(1, 4, 3, false, 0, true)?;
        assert_eq!(s_small_drop.num_samples(), 0);
        assert_eq!(s_small_drop.total_size(), 0);
        assert!(s_small_drop.is_empty());
        assert!(s_small_drop.sample_indices().is_empty());

        let s_empty = DistributedSampler::new(0, 3, 1, true, 9, false)?;
        assert_eq!(s_empty.num_samples(), 0);
        assert_eq!(s_empty.total_size(), 0);
        assert!(s_empty.sample_indices().is_empty());
        Ok(())
    }

    #[test]
    fn distributed_sampler_no_shuffle_padding_and_drop_last() -> FireResult<()> {
        // Non-divisible with circular padding: [0, 1, 2, 3, 4, 0].
        let r0 = DistributedSampler::new(5, 2, 0, false, 0, false)?;
        let r1 = DistributedSampler::new(5, 2, 1, false, 0, false)?;
        assert_eq!(r0.sample_indices(), vec![0, 2, 4]);
        assert_eq!(r1.sample_indices(), vec![1, 3, 0]);

        // Non-divisible with drop_last: [0, 1, 2, 3].
        let d0 = DistributedSampler::new(5, 2, 0, false, 0, true)?;
        let d1 = DistributedSampler::new(5, 2, 1, false, 0, true)?;
        assert_eq!(d0.sample_indices(), vec![0, 2]);
        assert_eq!(d1.sample_indices(), vec![1, 3]);

        // Padding larger than dataset length: [0, 1] -> [0, 1, 0, 1, 0].
        let expected = [0, 1, 0, 1, 0];
        for (rank, &exp) in expected.iter().enumerate() {
            let s = DistributedSampler::new(2, 5, rank, false, 0, false)?;
            assert_eq!(s.sample_indices(), vec![exp]);
        }
        Ok(())
    }

    #[test]
    fn distributed_sampler_shuffle_determinism_and_epochs() -> FireResult<()> {
        let dataset_len = 11;
        let num_replicas = 3;
        let mut samplers: Vec<DistributedSampler> = (0..num_replicas)
            .map(|rank| DistributedSampler::new(dataset_len, num_replicas, rank, true, 42, false))
            .collect::<FireResult<Vec<_>>>()?;

        let per_rank_e0: Vec<Vec<usize>> = samplers.iter().map(|s| s.sample_indices()).collect();
        for shard in &per_rank_e0 {
            assert_eq!(shard.len(), 4);
        }

        // Reconstruct interleaved sequence across ranks: indices[rank::num_replicas].
        let mut reconstructed = Vec::with_capacity(12);
        for pos in 0..4 {
            for shard in &per_rank_e0 {
                reconstructed.push(shard[pos]);
            }
        }
        assert_eq!(reconstructed.len(), 12);
        // Circular pad wraps element 0 into slot 11.
        assert_eq!(reconstructed[11], reconstructed[0]);
        let mut base = reconstructed[..dataset_len].to_vec();
        base.sort_unstable();
        assert_eq!(base, (0..dataset_len).collect::<Vec<_>>());

        // Same epoch produces identical indices; changing epoch alters permutation.
        assert_eq!(samplers[0].indices(), per_rank_e0[0]);
        for s in &mut samplers {
            s.set_epoch(1);
            assert_eq!(s.epoch(), 1);
        }
        let r0_e1 = samplers[0].sample_indices();
        assert_ne!(r0_e1, per_rank_e0[0]);

        // Restoring epoch 0 reproduces epoch 0 identically.
        samplers[0].set_epoch(0);
        assert_eq!(samplers[0].sample_indices(), per_rank_e0[0]);

        // With drop_last=true, all ranks' shards are pairwise disjoint subsets of 0..dataset_len.
        let mut seen = HashSet::new();
        for rank in 0..num_replicas {
            let s = DistributedSampler::new(dataset_len, num_replicas, rank, true, 42, true)?;
            let shard = s.sample_indices();
            assert_eq!(shard.len(), 3);
            for idx in shard {
                assert!(idx < dataset_len);
                assert!(seen.insert(idx));
            }
        }
        assert_eq!(seen.len(), 9);
        Ok(())
    }

    #[test]
    fn distributed_sampler_single_replica_matches_random_sampler() -> FireResult<()> {
        let mut dist = DistributedSampler::new(10, 1, 0, true, 99, false)?;
        dist.set_epoch(3);
        let mut rand_sampler = RandomSampler::new(10, 99 + 3);
        assert_eq!(dist.sample_indices(), rand_sampler.indices());
        Ok(())
    }

    #[test]
    fn weighted_random_sampler_validation() -> FireResult<()> {
        // Empty weights allowed only when num_samples == 0.
        assert!(matches!(
            WeightedRandomSampler::new(&[], 1, true, 0),
            Err(FireError::InvalidArgument(_))
        ));
        let empty_ok = WeightedRandomSampler::new(&[], 0, true, 0)?;
        assert!(empty_ok.is_empty());
        assert!(empty_ok.sample_indices()?.is_empty());

        // All-zero weights allowed only when num_samples == 0.
        assert!(matches!(
            WeightedRandomSampler::new(&[0.0, 0.0], 1, true, 0),
            Err(FireError::InvalidArgument(_))
        ));
        let zeros_ok = WeightedRandomSampler::new(&[0.0, 0.0], 0, false, 0)?;
        assert!(zeros_ok.sample_indices()?.is_empty());

        // Negative, NaN, and infinite weights rejected even when num_samples == 0.
        assert!(matches!(
            WeightedRandomSampler::new(&[1.0, -0.1], 0, true, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            WeightedRandomSampler::new(&[1.0, f64::NAN], 1, true, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            WeightedRandomSampler::new(&[1.0, f64::INFINITY], 1, true, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            WeightedRandomSampler::new(&[f64::NEG_INFINITY, 1.0], 1, true, 0),
            Err(FireError::InvalidArgument(_))
        ));

        // Without replacement: num_samples must be <= count of positive weights.
        assert!(matches!(
            WeightedRandomSampler::new(&[1.0, 2.0], 3, false, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            WeightedRandomSampler::new(&[0.0, 1.0, 0.0, 2.0], 3, false, 0),
            Err(FireError::InvalidArgument(_))
        ));
        let exact_pos = WeightedRandomSampler::new(&[0.0, 1.0, 0.0, 2.0], 2, false, 5)?;
        let drawn = exact_pos.sample_indices()?;
        let mut sorted = drawn;
        sorted.sort_unstable();
        assert_eq!(sorted, vec![1, 3]);
        Ok(())
    }

    #[test]
    fn weighted_random_sampler_replacement_distribution_and_zeros() -> FireResult<()> {
        let weights = [0.0, 1.0, 0.0, 3.0, 6.0, 0.0];
        let total_draws = 20_000;
        let sampler = WeightedRandomSampler::new(&weights, total_draws, true, 1234)?;
        assert_eq!(sampler.weights(), &weights);
        assert_eq!(sampler.num_samples(), total_draws);
        assert!(sampler.replacement());
        assert_eq!(sampler.seed(), 1234);

        let samples = sampler.sample_indices()?;
        assert_eq!(samples.len(), total_draws);
        // Deterministic replay for the same seed.
        assert_eq!(samples, sampler.sample_indices()?);
        assert_eq!(samples, sampler.sample_indices_with_seed(1234)?);
        assert_ne!(samples, sampler.sample_indices_with_seed(5678)?);

        let mut counts = [0usize; 6];
        for idx in samples {
            counts[idx] += 1;
        }
        assert_eq!(counts[0], 0);
        assert_eq!(counts[2], 0);
        assert_eq!(counts[5], 0);

        let freq1 = counts[1] as f64 / total_draws as f64;
        let freq3 = counts[3] as f64 / total_draws as f64;
        let freq4 = counts[4] as f64 / total_draws as f64;
        assert!((freq1 - 0.1).abs() < 0.02, "freq1={freq1}");
        assert!((freq3 - 0.3).abs() < 0.02, "freq3={freq3}");
        assert!((freq4 - 0.6).abs() < 0.02, "freq4={freq4}");
        Ok(())
    }

    #[test]
    fn weighted_random_sampler_without_replacement_distinct_and_distribution() -> FireResult<()> {
        let weights = [0.0, 1.0, 2.0, 7.0, 0.0];
        let sampler = WeightedRandomSampler::new(&weights, 2, false, 0)?;
        assert!(!sampler.replacement());

        let trials = 10_000usize;
        let mut first_counts = [0usize; 5];
        let mut incl_counts = [0usize; 5];

        for seed in 0..trials as u64 {
            let drawn = sampler.sample_indices_with_seed(seed)?;
            assert_eq!(drawn.len(), 2);
            assert_ne!(drawn[0], drawn[1]);
            assert!(!drawn.contains(&0));
            assert!(!drawn.contains(&4));
            first_counts[drawn[0]] += 1;
            for idx in drawn {
                incl_counts[idx] += 1;
            }
        }

        // Exact analytical first-draw probabilities: 0.1, 0.2, 0.7.
        let p1_first = first_counts[1] as f64 / trials as f64;
        let p2_first = first_counts[2] as f64 / trials as f64;
        let p3_first = first_counts[3] as f64 / trials as f64;
        assert!((p1_first - 0.1).abs() < 0.03, "p1_first={p1_first}");
        assert!((p2_first - 0.2).abs() < 0.03, "p2_first={p2_first}");
        assert!((p3_first - 0.7).abs() < 0.03, "p3_first={p3_first}");

        // Exact analytical inclusion probabilities for k=2 without replacement:
        // P(1) = 0.1 + 0.2*(1/8) + 0.7*(1/3) = 43/120 ≈ 0.35833
        // P(2) = 0.2 + 0.1*(2/9) + 0.7*(2/3) = 31/45  ≈ 0.68889
        // P(3) = 0.7 + 0.1*(7/9) + 0.2*(7/8) = 343/360 ≈ 0.95278
        let p1_incl = incl_counts[1] as f64 / trials as f64;
        let p2_incl = incl_counts[2] as f64 / trials as f64;
        let p3_incl = incl_counts[3] as f64 / trials as f64;
        assert!((p1_incl - 43.0 / 120.0).abs() < 0.03, "p1_incl={p1_incl}");
        assert!((p2_incl - 31.0 / 45.0).abs() < 0.03, "p2_incl={p2_incl}");
        assert!((p3_incl - 343.0 / 360.0).abs() < 0.03, "p3_incl={p3_incl}");

        // Full permutation of all positive-weight indices.
        let full = WeightedRandomSampler::new(&[0.0, 1.0, 5.0, 2.0], 3, false, 77)?;
        let mut perm = full.sample_indices()?;
        perm.sort_unstable();
        assert_eq!(perm, vec![1, 2, 3]);
        Ok(())
    }

    #[test]
    fn weighted_random_sampler_extreme_scales() -> FireResult<()> {
        // Sum overflows f64::INFINITY if unscaled, yet relative weights are 1:1.
        let huge_rep = WeightedRandomSampler::new(&[1e308, 1e308], 2_000, true, 11)?;
        let huge_samples = huge_rep.sample_indices()?;
        let ones = huge_samples.iter().filter(|&&i| i == 1).count();
        let freq = ones as f64 / 2_000.0;
        assert!((freq - 0.5).abs() < 0.06, "huge freq={freq}");

        let huge_norep = WeightedRandomSampler::new(&[1e308, 1e308], 2, false, 11)?;
        let mut pair = huge_norep.sample_indices()?;
        pair.sort_unstable();
        assert_eq!(pair, vec![0, 1]);

        // Subnormal weights stay numerically well-behaved for both modes.
        let tiny_rep = WeightedRandomSampler::new(&[1e-320, 3e-320], 2_000, true, 19)?;
        let tiny_samples = tiny_rep.sample_indices()?;
        let tiny_ones = tiny_samples.iter().filter(|&&i| i == 1).count();
        let tiny_freq = tiny_ones as f64 / 2_000.0;
        assert!((tiny_freq - 0.75).abs() < 0.06, "tiny freq={tiny_freq}");

        let tiny_norep = WeightedRandomSampler::new(&[1e-320, 3e-320], 2, false, 19)?;
        let mut tiny_pair = tiny_norep.sample_indices()?;
        tiny_pair.sort_unstable();
        assert_eq!(tiny_pair, vec![0, 1]);
        Ok(())
    }

    #[test]
    fn sampler_trait_and_batch_sampler_integration() -> FireResult<()> {
        let dist = DistributedSampler::new(6, 2, 1, false, 0, false)?;
        let mut dist_batches = BatchSampler::new(dist, 2, false)?;
        assert_eq!(dist_batches.num_batches(), 2);
        assert_eq!(dist_batches.batches(), vec![vec![1, 3], vec![5]]);

        let mut weighted = WeightedRandomSampler::new(&[1.0, 2.0, 3.0, 4.0], 8, true, 314)?;
        assert_eq!(weighted.len(), 8);
        assert!(!weighted.is_empty());
        let expected_e0 = weighted.sample_indices()?;
        let epoch0 = weighted.indices();
        let epoch1 = weighted.indices();
        assert_eq!(epoch0, expected_e0);
        assert_ne!(epoch0, epoch1);

        weighted.set_seed(314);
        assert_eq!(weighted.indices(), expected_e0);

        let mut weighted_batches = BatchSampler::new(weighted, 3, true)?;
        assert_eq!(weighted_batches.num_batches(), 2);
        let batches = weighted_batches.batches();
        assert_eq!(batches.len(), 2);
        assert!(batches.iter().all(|b| b.len() == 3));
        Ok(())
    }
}
