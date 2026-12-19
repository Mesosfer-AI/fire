#![forbid(unsafe_code)]
//! Backend dispatchers for complementary tensor, distance, search, histogram,
//! scan, float-manipulation, and integer/bitwise operations across CPU, OpenCL iGPU,
//! discrete GPUs, and Meta.

mod math_bitwise;
mod search_scan;
#[cfg(test)]
mod tests;

pub use math_bitwise::*;
pub use search_scan::*;
/// Complementary broadcasted floating-point binary operations with PyTorch 2.14.1 parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompFloatBinaryOp {
    Hypot,
    Copysign,
    Nextafter,
    Heaviside,
}

/// Complementary broadcasted integer and bitwise binary operations with PyTorch 2.14.1 parity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompIntBinaryOp {
    Gcd,
    Lcm,
    BitwiseAnd,
    BitwiseOr,
    BitwiseXor,
    BitwiseLeftShift,
    BitwiseRightShift,
}
