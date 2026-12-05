//! Deterministic PRNG and exact cross-language synthetic tensor generators.

/// Lightweight SplitMix64 deterministic PRNG with Box-Muller Gaussian sampling.
#[derive(Debug, Clone)]
pub struct Generator {
    state: u64,
}

impl Generator {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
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

    /// Standard normal `N(0, 1)` sample via Box-Muller transform.
    pub fn next_normal_f32(&mut self) -> f32 {
        let u1 = self.next_f32();
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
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
