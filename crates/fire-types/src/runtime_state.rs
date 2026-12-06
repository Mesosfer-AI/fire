//! Thread-safe process-wide default RNG, default dtype/device, thread count, and matmul precision.

use std::fmt;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{DType, Device, FireError, FireResult, Generator};

/// Matrix multiplication precision mode mirroring `torch.set_float32_matmul_precision`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Float32MatmulPrecision {
    #[default]
    Highest = 0,
    High = 1,
    Medium = 2,
}

impl Float32MatmulPrecision {
    pub fn parse(s: &str) -> FireResult<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "highest" => Ok(Self::Highest),
            "high" => Ok(Self::High),
            "medium" => Ok(Self::Medium),
            other => Err(FireError::InvalidArgument(format!(
                "Unknown float32 matmul precision '{other}'; expected 'highest', 'high', or 'medium'"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Highest => "highest",
            Self::High => "high",
            Self::Medium => "medium",
        }
    }

    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::High,
            2 => Self::Medium,
            _ => Self::Highest,
        }
    }
}

impl fmt::Display for Float32MatmulPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

static DEFAULT_GENERATOR: OnceLock<Mutex<Generator>> = OnceLock::new();
static DEFAULT_DTYPE: OnceLock<Mutex<DType>> = OnceLock::new();
static DEFAULT_DEVICE: OnceLock<Mutex<Device>> = OnceLock::new();
static NUM_THREADS: AtomicUsize = AtomicUsize::new(0);
static MATMUL_PRECISION: AtomicU8 = AtomicU8::new(Float32MatmulPrecision::Highest as u8);

fn default_gen_lock() -> &'static Mutex<Generator> {
    DEFAULT_GENERATOR.get_or_init(|| Mutex::new(Generator::new(0)))
}

/// Runs `f` with exclusive mutable access to the unified process-wide default [`Generator`].
pub fn with_default_generator<F, R>(f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    let mut guard = default_gen_lock().lock().unwrap_or_else(|e| e.into_inner());
    f(&mut guard)
}

/// Sets the seed of the process-wide default RNG (`torch.manual_seed`).
pub fn manual_seed(seed: u64) -> u64 {
    let mut guard = default_gen_lock().lock().unwrap_or_else(|e| e.into_inner());
    guard.manual_seed(seed);
    seed
}

/// Reseeds the process-wide default RNG with a non-deterministic timestamp-mixed seed (`torch.seed`).
pub fn seed_random() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0x9E37_79B9_7F4A_7C15u64, |d| d.as_nanos() as u64);
    let mut guard = default_gen_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mixed = nanos ^ guard.next_u64().rotate_left(17);
    guard.manual_seed(mixed);
    mixed
}

/// Returns the seed last supplied to [`manual_seed`] or [`seed_random`] (`torch.initial_seed`).
pub fn initial_seed() -> u64 {
    let guard = default_gen_lock().lock().unwrap_or_else(|e| e.into_inner());
    guard.initial_seed()
}

/// Captures the 16-byte serialized state `[initial_seed_le, state_le]` of the default RNG.
pub fn get_rng_state_bytes() -> [u8; 16] {
    let guard = default_gen_lock().lock().unwrap_or_else(|e| e.into_inner());
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&guard.initial_seed().to_le_bytes());
    out[8..16].copy_from_slice(&guard.get_state().to_le_bytes());
    out
}

/// Restores the default RNG state from a 16-byte buffer previously returned by [`get_rng_state_bytes`].
pub fn set_rng_state_bytes(bytes: &[u8]) -> FireResult<()> {
    if bytes.len() != 16 {
        return Err(FireError::InvalidArgument(format!(
            "RNG state must contain exactly 16 bytes, got {}",
            bytes.len()
        )));
    }
    let mut seed_buf = [0u8; 8];
    let mut state_buf = [0u8; 8];
    seed_buf.copy_from_slice(&bytes[0..8]);
    state_buf.copy_from_slice(&bytes[8..16]);
    let seed = u64::from_le_bytes(seed_buf);
    let state = u64::from_le_bytes(state_buf);
    let mut guard = default_gen_lock().lock().unwrap_or_else(|e| e.into_inner());
    guard.manual_seed(seed);
    guard.set_state(state);
    Ok(())
}

/// Sets the process-wide default floating-point dtype (`torch.set_default_dtype`).
pub fn set_default_dtype(dtype: DType) -> FireResult<()> {
    if !matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16) {
        return Err(FireError::DTypeMismatch(format!(
            "Only floating-point dtypes (f32, f64, f16, bf16) are valid default dtypes, got {dtype}"
        )));
    }
    let cell = DEFAULT_DTYPE.get_or_init(|| Mutex::new(DType::F32));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    *guard = dtype;
    Ok(())
}

/// Returns the process-wide default floating-point dtype (`torch.get_default_dtype`).
pub fn get_default_dtype() -> DType {
    let cell = DEFAULT_DTYPE.get_or_init(|| Mutex::new(DType::F32));
    *cell.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets the process-wide default device (`torch.set_default_device`).
pub fn set_default_device(device: Device) {
    let cell = DEFAULT_DEVICE.get_or_init(|| Mutex::new(Device::Cpu));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    *guard = device;
}

/// Returns the process-wide default device (`torch.get_default_device`).
pub fn get_default_device() -> Device {
    let cell = DEFAULT_DEVICE.get_or_init(|| Mutex::new(Device::Cpu));
    *cell.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets the logical CPU thread count (`torch.set_num_threads`).
pub fn set_num_threads(threads: usize) -> FireResult<()> {
    if threads == 0 {
        return Err(FireError::InvalidArgument(
            "set_num_threads requires threads >= 1".into(),
        ));
    }
    NUM_THREADS.store(threads, Ordering::Relaxed);
    Ok(())
}

/// Returns the logical CPU thread count (`torch.get_num_threads`).
pub fn get_num_threads() -> usize {
    let current = NUM_THREADS.load(Ordering::Relaxed);
    if current > 0 {
        current
    } else {
        std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1)
    }
}

/// Sets the float32 matrix multiplication precision hint (`torch.set_float32_matmul_precision`).
pub fn set_float32_matmul_precision(precision: Float32MatmulPrecision) {
    MATMUL_PRECISION.store(precision as u8, Ordering::Relaxed);
}

/// Returns the float32 matrix multiplication precision hint (`torch.get_float32_matmul_precision`).
pub fn get_float32_matmul_precision() -> Float32MatmulPrecision {
    Float32MatmulPrecision::from_u8(MATMUL_PRECISION.load(Ordering::Relaxed))
}

#[cfg(test)]
mod tests {
    use super::*;

    static STATE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn float32_matmul_precision_parse_display_default_and_roundtrip() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = get_float32_matmul_precision();

        assert_eq!(
            Float32MatmulPrecision::default(),
            Float32MatmulPrecision::Highest
        );
        assert_eq!(
            Float32MatmulPrecision::parse("highest").ok(),
            Some(Float32MatmulPrecision::Highest)
        );
        assert_eq!(
            Float32MatmulPrecision::parse("  High ").ok(),
            Some(Float32MatmulPrecision::High)
        );
        assert_eq!(
            Float32MatmulPrecision::parse("MEDIUM").ok(),
            Some(Float32MatmulPrecision::Medium)
        );
        assert!(matches!(
            Float32MatmulPrecision::parse("low"),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(format!("{}", Float32MatmulPrecision::Highest), "highest");
        assert_eq!(format!("{}", Float32MatmulPrecision::High), "high");
        assert_eq!(format!("{}", Float32MatmulPrecision::Medium), "medium");

        for mode in [
            Float32MatmulPrecision::Highest,
            Float32MatmulPrecision::High,
            Float32MatmulPrecision::Medium,
        ] {
            set_float32_matmul_precision(mode);
            assert_eq!(get_float32_matmul_precision(), mode);
        }

        set_float32_matmul_precision(prev);
    }

    #[test]
    fn manual_seed_initial_seed_and_rng_state_bytes_roundtrip() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_before = get_rng_state_bytes();

        assert_eq!(manual_seed(42), 42);
        assert_eq!(initial_seed(), 42);

        let v0 = with_default_generator(|g| Ok(g.next_u64())).ok();
        let snapshot = get_rng_state_bytes();
        let seq1: Vec<u64> = (0..4)
            .filter_map(|_| with_default_generator(|g| Ok(g.next_u64())).ok())
            .collect();
        assert_eq!(seq1.len(), 4);

        // Reseed to something else, verify stream diverges, then restore snapshot.
        assert_eq!(manual_seed(999), 999);
        assert_eq!(initial_seed(), 999);
        let other = with_default_generator(|g| Ok(g.next_u64())).ok();
        assert_ne!(other, v0);

        assert!(set_rng_state_bytes(&snapshot).is_ok());
        assert_eq!(initial_seed(), 42);
        let seq2: Vec<u64> = (0..4)
            .filter_map(|_| with_default_generator(|g| Ok(g.next_u64())).ok())
            .collect();
        assert_eq!(seq1, seq2);

        assert!(set_rng_state_bytes(&saved_before).is_ok());
    }

    #[test]
    fn seed_random_updates_initial_seed_and_varies() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_before = get_rng_state_bytes();

        let s1 = seed_random();
        assert_eq!(initial_seed(), s1);
        let s2 = seed_random();
        assert_eq!(initial_seed(), s2);
        assert_ne!(s1, s2);

        assert!(set_rng_state_bytes(&saved_before).is_ok());
    }

    #[test]
    fn set_rng_state_bytes_rejects_invalid_length_without_corrupting_state() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let saved_before = get_rng_state_bytes();

        manual_seed(12345);
        let expected_state = get_rng_state_bytes();

        for bad in [&[][..], &[0u8; 8][..], &[1u8; 15][..], &[2u8; 17][..]] {
            assert!(matches!(
                set_rng_state_bytes(bad),
                Err(FireError::InvalidArgument(_))
            ));
        }
        assert_eq!(get_rng_state_bytes(), expected_state);
        assert_eq!(initial_seed(), 12345);

        assert!(set_rng_state_bytes(&saved_before).is_ok());
    }

    #[test]
    fn default_dtype_validation_and_roundtrip() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = get_default_dtype();

        for valid in [DType::F32, DType::F64, DType::F16, DType::BF16] {
            assert!(set_default_dtype(valid).is_ok());
            assert_eq!(get_default_dtype(), valid);
        }

        assert!(set_default_dtype(DType::F64).is_ok());
        for invalid in [
            DType::I64,
            DType::I32,
            DType::I8,
            DType::U8,
            DType::Bool,
            DType::F8E4M3Fn,
            DType::F8E5M2,
            DType::Complex64,
            DType::Complex128,
        ] {
            assert!(matches!(
                set_default_dtype(invalid),
                Err(FireError::DTypeMismatch(_))
            ));
            assert_eq!(get_default_dtype(), DType::F64);
        }

        assert!(set_default_dtype(prev).is_ok());
    }

    #[test]
    fn default_device_roundtrip() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = get_default_device();

        for dev in [
            Device::Cpu,
            Device::Igpu,
            Device::Cuda(0),
            Device::Rocm(1),
            Device::Meta,
        ] {
            set_default_device(dev);
            assert_eq!(get_default_device(), dev);
        }

        set_default_device(prev);
    }

    #[test]
    fn num_threads_validation_and_roundtrip() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = NUM_THREADS.load(Ordering::Relaxed);

        NUM_THREADS.store(0, Ordering::Relaxed);
        assert!(get_num_threads() >= 1);
        assert!(matches!(
            set_num_threads(0),
            Err(FireError::InvalidArgument(_))
        ));

        assert!(set_num_threads(4).is_ok());
        assert_eq!(get_num_threads(), 4);
        assert!(set_num_threads(1).is_ok());
        assert_eq!(get_num_threads(), 1);

        NUM_THREADS.store(prev, Ordering::Relaxed);
    }

    #[test]
    fn with_default_generator_propagates_errors() {
        let _guard = STATE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let res: FireResult<()> = with_default_generator(|_g| {
            Err(FireError::InvalidArgument("synthetic failure".into()))
        });
        assert!(matches!(res, Err(FireError::InvalidArgument(_))));
    }
}
