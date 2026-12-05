//! Stack-inline tensor shape representation (`SmallVec<[usize; 6]>`) and broadcasting algebra.

use smallvec::SmallVec;
use std::fmt;

use crate::error::{FireError, FireResult};

/// Tensor dimension sizes stored inline up to rank 6 without heap allocation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: SmallVec<[usize; 6]>,
}

impl Shape {
    /// Creates a shape from any dimension slice.
    pub fn new(dims: &[usize]) -> Self {
        Self {
            dims: SmallVec::from_slice(dims),
        }
    }

    /// Creates a 0-D scalar shape.
    pub fn scalar() -> Self {
        Self {
            dims: SmallVec::new(),
        }
    }

    #[inline]
    pub fn dims(&self) -> &[usize] {
        &self.dims
    }

    #[inline]
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Total number of logical elements (`1` for a 0-D scalar).
    pub fn numel(&self) -> usize {
        self.dims.iter().copied().product()
    }

    /// Resolves a possibly negative Python-style dimension index into `0..rank`.
    pub fn resolve_dim(&self, dim: isize) -> FireResult<usize> {
        let rank = self.dims.len() as isize;
        if rank == 0 || dim < -rank || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "Dimension {dim} out of range for shape {self}"
            )));
        }
        Ok(if dim < 0 {
            (dim + rank) as usize
        } else {
            dim as usize
        })
    }

    /// Computes PyTorch/NumPy broadcast output shape for two shapes.
    pub fn broadcast(a: &Self, b: &Self) -> FireResult<Self> {
        let out_rank = a.rank().max(b.rank());
        let mut out = SmallVec::with_capacity(out_rank);
        for i in 0..out_rank {
            let da = if i < out_rank - a.rank() {
                1
            } else {
                a.dims[i - (out_rank - a.rank())]
            };
            let db = if i < out_rank - b.rank() {
                1
            } else {
                b.dims[i - (out_rank - b.rank())]
            };
            if da == db {
                out.push(da);
            } else if da == 1 {
                out.push(db);
            } else if db == 1 {
                out.push(da);
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "Cannot broadcast shapes {a} and {b}"
                )));
            }
        }
        Ok(Self { dims: out })
    }

    /// Validates and computes output shape for 2D or 3D batched matrix multiplication.
    pub fn matmul_output(a: &Self, b: &Self) -> FireResult<Self> {
        if a.rank() != b.rank() || !(a.rank() == 2 || a.rank() == 3) {
            return Err(FireError::ShapeMismatch(format!(
                "Matmul requires matching 2D or 3D tensors, got {a} and {b}"
            )));
        }
        let m = a.dims[a.rank() - 2];
        let k_a = a.dims[a.rank() - 1];
        let k_b = b.dims[b.rank() - 2];
        let n = b.dims[b.rank() - 1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "Matmul inner dim mismatch: {a} vs {b}"
            )));
        }
        if a.rank() == 2 {
            Ok(Self::new(&[m, n]))
        } else {
            if a.dims[0] != b.dims[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "Batched matmul batch dim mismatch: {a} vs {b}"
                )));
            }
            Ok(Self::new(&[a.dims[0], m, n]))
        }
    }
}

impl From<&[usize]> for Shape {
    fn from(value: &[usize]) -> Self {
        Self::new(value)
    }
}

impl From<Vec<usize>> for Shape {
    fn from(value: Vec<usize>) -> Self {
        Self {
            dims: SmallVec::from_vec(value),
        }
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.dims.as_slice())
    }
}
