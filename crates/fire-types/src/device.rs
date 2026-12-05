//! Target compute device descriptors and execution provenance tracking.

use std::fmt;

use crate::error::{FireError, FireResult};

/// Execution device for tensors and compute operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    /// Host CPU with 64-byte aligned slab allocator.
    Cpu,
    /// Integrated / portable GPU via OpenCL 3.0 NEO (zero-copy unified memory on iGPU).
    Igpu,
    /// Discrete NVIDIA CUDA GPU (architecture slot; requires CUDA backend feature).
    Cuda(usize),
    /// Discrete AMD ROCm/HIP GPU (architecture slot; requires ROCm backend feature).
    Rocm(usize),
    /// Zero-byte dry-run shape/stride/memory planning device (`0 B` allocated).
    Meta,
}

/// Concrete backend that actually executed a kernel (prevents silent fallback hiding).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutedBackend {
    Cpu,
    IgpuOpenCl,
    Meta,
}

impl Device {
    /// Parses a device string (`"cpu"`, `"igpu"`, `"gpu"`, `"meta"`, `"cuda:0"`, `"rocm:0"`).
    pub fn parse(name: &str) -> FireResult<Self> {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "cpu" => Ok(Self::Cpu),
            "igpu" | "gpu" | "opencl" => Ok(Self::Igpu),
            "meta" => Ok(Self::Meta),
            "cuda" => Ok(Self::Cuda(0)),
            "rocm" | "hip" => Ok(Self::Rocm(0)),
            _ if lower.starts_with("cuda:") => {
                let idx = lower[5..].parse::<usize>().map_err(|_| {
                    FireError::InvalidArgument(format!("Invalid CUDA ordinal in '{name}'"))
                })?;
                Ok(Self::Cuda(idx))
            }
            _ if lower.starts_with("rocm:") => {
                let idx = lower[5..].parse::<usize>().map_err(|_| {
                    FireError::InvalidArgument(format!("Invalid ROCm ordinal in '{name}'"))
                })?;
                Ok(Self::Rocm(idx))
            }
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown device '{name}'"
            ))),
        }
    }

    /// Canonical short name for telemetry and JSON responses.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Igpu => "igpu",
            Self::Cuda(_) => "cuda",
            Self::Rocm(_) => "rocm",
            Self::Meta => "meta",
        }
    }
}

impl ExecutedBackend {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::IgpuOpenCl => "igpu_opencl",
            Self::Meta => "meta",
        }
    }
}

impl fmt::Display for Device {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cpu => f.write_str("cpu"),
            Self::Igpu => f.write_str("igpu"),
            Self::Cuda(i) => write!(f, "cuda:{i}"),
            Self::Rocm(i) => write!(f, "rocm:{i}"),
            Self::Meta => f.write_str("meta"),
        }
    }
}
