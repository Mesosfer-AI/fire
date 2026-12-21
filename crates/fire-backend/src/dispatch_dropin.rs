//! Drop-in backend dispatchers across `Device::Cpu`, native OpenCL 3.0 `Device::Igpu`
//! (`cpu_fallback_ops == 0`), `Device::Cuda`, `Device::Rocm`, and zero-byte `Device::Meta`.
//!
//! Zero `unsafe` code and zero panics in production paths.

mod pred_stats_scatter;
mod special_bessel_cheb;
#[cfg(test)]
mod tests;

pub use pred_stats_scatter::*;
pub use special_bessel_cheb::*;

/// Elementwise floating/integer predicate operations matching PyTorch 2.14.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropinPredOp {
    IsFinite,
    IsPosInf,
    IsNegInf,
    SignBit,
}

/// Interpolation modes for `quantile` / `nanquantile` matching PyTorch 2.14.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum QuantileInterp {
    Linear,
    Lower,
    Higher,
    Midpoint,
    Nearest,
}

/// Reduction modes for `scatter_reduce` matching PyTorch 2.14.1 (`sum`, `prod`, `mean`, `amax`, `amin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScatterReduceMode {
    Sum,
    Prod,
    Mean,
    Amax,
    Amin,
}

/// Reduction modes for ragged `segment_reduce` matching PyTorch 2.14.1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SegmentReduceMode {
    Sum,
    Prod,
    Mean,
    Max,
    Min,
}

/// Additional `torch.special.*` unary math operations (modified Bessel I0/I1/K0/K1/K0e/K1e,
/// spherical Bessel j0, Airy Ai, and Airy Ai').
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropinSpecialUnaryOp {
    ModifiedBesselI0,
    ModifiedBesselI1,
    ModifiedBesselK0,
    ModifiedBesselK1,
    ScaledModifiedBesselK0,
    ScaledModifiedBesselK1,
    SphericalBesselJ0,
    AiryAi,
    AiryAiPrime,
}

/// Third/fourth-kind and shifted Chebyshev polynomial families (`V`, `W`, `T*`, `U*`, `V*`, `W*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DropinChebKind {
    V,
    W,
    ShiftedT,
    ShiftedU,
    ShiftedV,
    ShiftedW,
}
