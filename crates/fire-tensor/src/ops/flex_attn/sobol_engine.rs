//! Bit-exact `SobolEngine` using Joe-Kuo D(6) direction numbers (`MAXDIM = 1111`, `MAXBIT = 30`).

use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator, Shape};

use super::sobol_tables::{
    SOBOL_INIT_FLAT, SOBOL_LARGEST_NUMBER, SOBOL_MAXBIT, SOBOL_MAXDIM, SOBOL_POLY,
};
use crate::tensor::factories::encode_scalar;
use crate::tensor::{checked_byte_len, Tensor};

/// Low-discrepancy Sobol quasi-random sequence generator matching
/// `torch.quasirandom.SobolEngine(dimension, scramble, seed)` bit-for-bit up to 1111 dimensions.
///
/// Uses the exact Joe & Kuo `new-joe-kuo-6.21201` primitive polynomials and initial direction
/// numbers from PyTorch (`SobolEngineOpsUtils.cpp`) with Bratley & Fox Algorithm 659 Gray-code
/// generation and optional Owen linear scrambling.
#[derive(Debug, Clone)]
pub struct SobolEngine {
    dimension: usize,
    scramble: bool,
    seed: Option<u64>,
    sobolstate: Vec<[i64; SOBOL_MAXBIT]>,
    shift: Vec<i64>,
    quasi: Vec<i64>,
    num_generated: usize,
}

impl SobolEngine {
    /// Maximum bit depth (`30`), supporting up to `2^30 = 1_073_741_824` points.
    pub const MAXBIT: usize = SOBOL_MAXBIT;
    /// Maximum supported dimensionality (`1111`) using exact Joe-Kuo D(6) direction numbers.
    pub const MAXDIM: usize = SOBOL_MAXDIM;

    /// Constructs a new [`SobolEngine`] with `dimension` in `1..=Self::MAXDIM`.
    pub fn new(dimension: usize, scramble: bool, seed: Option<u64>) -> FireResult<Self> {
        if dimension == 0 || dimension > Self::MAXDIM {
            return Err(FireError::InvalidArgument(format!(
                "Supported range of dimensionality for SobolEngine is [1, {}], got {dimension}",
                Self::MAXDIM
            )));
        }

        let mut sobolstate = vec![[0i64; SOBOL_MAXBIT]; dimension];

        // Row 0: all ones before 2^(MAXBIT - 1 - j) scaling.
        sobolstate[0] = [1i64; SOBOL_MAXBIT];

        // Rows 1..dimension: exact Bratley-Fox recurrence from PyTorch `SobolEngineOps.cpp`.
        let mut init_cursor = 0usize;
        for (d, row) in sobolstate.iter_mut().enumerate().skip(1) {
            let p = i64::from(SOBOL_POLY[d]);
            let m = (u16::BITS - SOBOL_POLY[d].leading_zeros()) as usize - 1;
            for slot in row.iter_mut().take(m) {
                *slot = i64::from(SOBOL_INIT_FLAT[init_cursor]);
                init_cursor += 1;
            }
            for j in m..SOBOL_MAXBIT {
                let mut newv = row[j - m];
                let mut pow2 = 1i64;
                for k in 0..m {
                    pow2 <<= 1;
                    if ((p >> (m - 1 - k)) & 1) != 0 {
                        newv ^= pow2 * row[j - k - 1];
                    }
                }
                row[j] = newv;
            }
        }

        // Scale column j by 2^(MAXBIT - 1 - j).
        for row in &mut sobolstate {
            for (j, slot) in row.iter_mut().enumerate() {
                *slot <<= SOBOL_MAXBIT - 1 - j;
            }
        }

        let mut shift = vec![0i64; dimension];
        if scramble {
            let mut scramble_fn = |rng: &mut Generator| -> FireResult<()> {
                // Random 30-bit digital shift per dimension.
                for s_slot in &mut shift {
                    *s_slot = (rng.next_u64() & ((1u64 << SOBOL_MAXBIT) - 1)) as i64;
                }
                // Owen linear scrambling via random unit-diagonal lower-triangular binary matrices.
                let mut ltm_dots = [0i64; SOBOL_MAXBIT];
                for row in &mut sobolstate {
                    for (p, dot_slot) in ltm_dots.iter_mut().enumerate() {
                        // Diagonal bit at column p corresponds to bit (MAXBIT - 1 - p).
                        let mut bits = 1i64 << (SOBOL_MAXBIT - 1 - p);
                        for k in 0..p {
                            if (rng.next_u64() & 1) != 0 {
                                bits |= 1i64 << (SOBOL_MAXBIT - 1 - k);
                            }
                        }
                        *dot_slot = bits;
                    }
                    for v_slot in row.iter_mut() {
                        let vdj = *v_slot;
                        let mut l = 1i64;
                        let mut t2 = 0i64;
                        for p in (0..SOBOL_MAXBIT).rev() {
                            let t1 = i64::from((ltm_dots[p] & vdj).count_ones() & 1);
                            t2 += t1 * l;
                            l <<= 1;
                        }
                        *v_slot = t2;
                    }
                }
                Ok(())
            };

            match seed {
                Some(s) => {
                    let mut rng = Generator::new(s);
                    scramble_fn(&mut rng)?;
                }
                None => with_default_generator(scramble_fn)?,
            }
        }

        let quasi = shift.clone();
        Ok(Self {
            dimension,
            scramble,
            seed,
            sobolstate,
            shift,
            quasi,
            num_generated: 0,
        })
    }

    /// Dimensionality of generated Sobol points.
    #[inline]
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Total number of Sobol points drawn or fast-forwarded since initialization / last [`Self::reset`].
    #[inline]
    pub fn num_generated(&self) -> usize {
        self.num_generated
    }

    /// Returns `true` if Owen scrambling is enabled.
    #[inline]
    pub fn scramble(&self) -> bool {
        self.scramble
    }

    /// Returns the optional scrambling seed passed to [`Self::new`].
    #[inline]
    pub fn seed(&self) -> Option<u64> {
        self.seed
    }

    /// Resets the engine state back to point 0 (preserving scrambling matrices & shift).
    pub fn reset(&mut self) -> &mut Self {
        self.quasi.copy_from_slice(&self.shift);
        self.num_generated = 0;
        self
    }

    /// Advances the Sobol state by `n` points without materializing an output tensor.
    pub fn fast_forward(&mut self, n: usize) -> FireResult<&mut Self> {
        if n == 0 {
            return Ok(self);
        }
        let next_total = self.num_generated.checked_add(n).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points"
            ))
        })?;
        if next_total > SOBOL_LARGEST_NUMBER {
            return Err(FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points (requested {next_total})"
            )));
        }

        let (start_g, steps) = if self.num_generated == 0 {
            (0usize, n - 1)
        } else {
            (self.num_generated - 1, n)
        };
        for step in 0..steps {
            let g = (start_g + step) as u64;
            let l = (!g).trailing_zeros() as usize;
            for (q_slot, row) in self.quasi.iter_mut().zip(&self.sobolstate) {
                *q_slot ^= row[l];
            }
        }
        self.num_generated = next_total;
        Ok(self)
    }

    /// Draws `n` points of shape `[n, dimension]` in `dtype` (`F32`, `F64`, `F16`, `BF16`) on `device`.
    pub fn draw(&mut self, n: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
        if !dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SobolEngine::draw requires a floating-point dtype, got {dtype}"
            )));
        }
        let next_total = self.num_generated.checked_add(n).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points"
            ))
        })?;
        if next_total > SOBOL_LARGEST_NUMBER {
            return Err(FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points (requested {next_total})"
            )));
        }
        let out_shape = Shape::try_new(&[n, self.dimension])?;
        if n == 0 {
            return Tensor::zeros(out_shape.dims(), dtype, device);
        }
        if device == Device::Meta {
            self.fast_forward(n)?;
            return Tensor::zeros(out_shape.dims(), dtype, Device::Meta);
        }

        let byte_len = checked_byte_len(out_shape.numel(), dtype)?;
        let mut bytes = Vec::with_capacity(byte_len);
        const RECIPD_F32: f32 = 1.0f32 / (SOBOL_LARGEST_NUMBER as f32);
        const RECIPD_F64: f64 = 1.0f64 / (SOBOL_LARGEST_NUMBER as f64);

        let push_quasi = |quasi: &[i64], dst: &mut Vec<u8>| match dtype {
            DType::F32 => {
                for &q in quasi {
                    let v = (q as f32) * RECIPD_F32;
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            DType::F64 => {
                for &q in quasi {
                    let v = (q as f64) * RECIPD_F64;
                    dst.extend_from_slice(&v.to_le_bytes());
                }
            }
            DType::F16 => {
                for &q in quasi {
                    let v = (q as f32) * RECIPD_F32;
                    dst.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
                }
            }
            DType::BF16 => {
                for &q in quasi {
                    let v = (q as f32) * RECIPD_F32;
                    dst.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            _ => {
                for &q in quasi {
                    let v = (q as f64) * RECIPD_F64;
                    let (pat, width) = encode_scalar(v, dtype);
                    dst.extend_from_slice(&pat[..width]);
                }
            }
        };

        let (start_g, steps) = if self.num_generated == 0 {
            push_quasi(&self.quasi, &mut bytes);
            (0usize, n - 1)
        } else {
            (self.num_generated - 1, n)
        };

        for step in 0..steps {
            let g = (start_g + step) as u64;
            let l = (!g).trailing_zeros() as usize;
            for (q_slot, row) in self.quasi.iter_mut().zip(&self.sobolstate) {
                *q_slot ^= row[l];
            }
            push_quasi(&self.quasi, &mut bytes);
        }

        self.num_generated = next_total;
        Tensor::from_bytes(&bytes, out_shape.dims(), dtype, device)
    }

    /// Draws `2^m` Sobol points verifying the Sobol balance invariant (`num_generated + 2^m` is a power of 2).
    pub fn draw_base2(&mut self, m: usize, dtype: DType, device: Device) -> FireResult<Tensor> {
        if m > Self::MAXBIT {
            return Err(FireError::InvalidArgument(format!(
                "SobolEngine::draw_base2 exponent m={m} exceeds MAXBIT={}",
                Self::MAXBIT
            )));
        }
        let n = 1usize << m;
        let total_n = self.num_generated.checked_add(n).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "SobolEngine can generate at most {SOBOL_LARGEST_NUMBER} points"
            ))
        })?;
        if total_n == 0 || (total_n & (total_n - 1)) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "The balance properties of Sobol' points require total_n to be a power of 2; {} points already generated, {} + 2^{m} = {total_n}",
                self.num_generated, self.num_generated
            )));
        }
        self.draw(n, dtype, device)
    }
}
