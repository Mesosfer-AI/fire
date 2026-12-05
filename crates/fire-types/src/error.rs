//! Structured error types and canonical migration contract error codes.

use std::fmt;

/// Result alias used across all Fire crates.
pub type FireResult<T> = Result<T, FireError>;

/// Structured runtime and contract errors for Fire operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FireError {
    ShapeMismatch(String),
    DTypeMismatch(String),
    DeviceMismatch(String),
    InvalidArgument(String),
    OutOfBounds(String),
    VersionMismatch(String),
    UnknownOp(String),
    BackendUnavailable(String),
    BackendError(String),
    IoError(String),
}

impl FireError {
    /// Canonical machine-readable error code matching `.migration/foundation/contracts.md`.
    pub fn error_code(&self) -> &'static str {
        match self {
            Self::ShapeMismatch(_) => "SHAPE_MISMATCH",
            Self::DTypeMismatch(_) => "DTYPE_MISMATCH",
            Self::DeviceMismatch(_) => "DEVICE_MISMATCH",
            Self::InvalidArgument(_) | Self::VersionMismatch(_) => "INVALID_ARGUMENT",
            Self::OutOfBounds(_) => "OUT_OF_BOUNDS",
            Self::UnknownOp(_) => "UNKNOWN_OP",
            Self::BackendUnavailable(_) => "BACKEND_UNAVAILABLE",
            Self::BackendError(_) => "BACKEND_ERROR",
            Self::IoError(_) => "IO_ERROR",
        }
    }
}

impl fmt::Display for FireError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShapeMismatch(m) => write!(f, "ShapeMismatch: {m}"),
            Self::DTypeMismatch(m) => write!(f, "DTypeMismatch: {m}"),
            Self::DeviceMismatch(m) => write!(f, "DeviceMismatch: {m}"),
            Self::InvalidArgument(m) => write!(f, "InvalidArgument: {m}"),
            Self::OutOfBounds(m) => write!(f, "OutOfBounds: {m}"),
            Self::VersionMismatch(m) => write!(f, "VersionMismatch: {m}"),
            Self::UnknownOp(m) => write!(f, "UnknownOp: {m}"),
            Self::BackendUnavailable(m) => write!(f, "BackendUnavailable: {m}"),
            Self::BackendError(m) => write!(f, "BackendError: {m}"),
            Self::IoError(m) => write!(f, "IoError: {m}"),
        }
    }
}

impl std::error::Error for FireError {}
