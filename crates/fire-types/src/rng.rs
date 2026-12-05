//! Deterministic PRNG and exact cross-language synthetic tensor generators.

/// Lightweight SplitMix64 deterministic PRNG with Box-Muller Gaussian sampling and state control.
#[derive(Debug, Clone)]
pub struct Generator {
    seed: u64,
    state: u64,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    /// Resets the generator to a new deterministic seed.
    pub fn manual_seed(&mut self, seed: u64) {
        self.seed = seed;
        self.state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    }

    /// Returns the seed last supplied to [`Self::new`] or [`Self::manual_seed`].
    #[inline]
    pub fn initial_seed(&self) -> u64 {
        self.seed
    }

    /// Captures the internal 64-bit PRNG state for checkpointing or replay.
    #[inline]
    pub fn get_state(&self) -> u64 {
        self.state
    }

    /// Restores a previously captured internal 64-bit PRNG state.
    #[inline]
    pub fn set_state(&mut self, state: u64) {
        self.state = state;
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `(0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u64 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }

    /// Uniform float in `[low, high)`.
    #[inline]
    pub fn next_uniform_f32(&mut self, low: f32, high: f32) -> f32 {
        let u = ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let val = (f64::from(low) + u * (f64::from(high) - f64::from(low))) as f32;
        if low < high && val >= high {
            high.next_down()
        } else {
            val
        }
    }

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    /// Normal `N(mean, std^2)` sample.
    #[inline]
    pub fn next_normal_scaled_f32(&mut self, mean: f32, std: f32) -> f32 {
        mean + std * self.next_normal_f32()
    }

    /// Uniform integer in `[low, high)` (caller must ensure `low < high`).
    #[inline]
    pub fn next_i64_range(&mut self, low: i64, high: i64) -> i64 {
        debug_assert!(low < high);
        let span = (i128::from(high) - i128::from(low)) as u128;
        let offset = u128::from(self.next_u64()) % span;
        (i128::from(low) + offset as i128) as i64
    }

    /// Bernoulli trial returning `true` with probability `p` in `[0, 1]`.
    #[inline]
    pub fn next_bernoulli(&mut self, p: f32) -> bool {
        if p <= 0.0 {
            false
        } else if p >= 1.0 {
            true
        } else {
            self.next_uniform_f32(0.0, 1.0) < p
        }
    }

    /// Bit-identical sinusoidal synthetic generator shared with `scripts/pytorch_oracle_driver.py`.
    pub fn deterministic_sin_f32(numel: usize, seed: f64, scale: f64) -> Vec<f32> {
        (0..numel)
            .map(|i| (((i + 1) as f64 * 0.37 + seed * 1.13).sin() * scale) as f32)
            .collect()
    }

    /// Bit-identical modular integer generator shared with `scripts/pytorch_oracle_driver.py`.
    pub fn deterministic_mod_i32(numel: usize, seed: i64, modulus: i64) -> Vec<i32> {
        (0..numel)
            .map(|i| ((i as i64 * 7 + seed * 13).rem_euclid(modulus)) as i32)
            .collect()
    }
}
