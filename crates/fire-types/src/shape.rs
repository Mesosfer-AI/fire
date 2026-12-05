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

    /// Creates a shape after verifying that the element count does not overflow `usize`.
    pub fn try_new(dims: &[usize]) -> FireResult<Self> {
        dims.iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("Shape {dims:?} numel overflows usize"))
            })?;
        Ok(Self::new(dims))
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

    /// Total number of logical elements (`1` for a 0-D scalar), saturating on overflow.
    pub fn numel(&self) -> usize {
        self.dims
            .iter()
            .copied()
            .fold(1usize, usize::saturating_mul)
    }

    /// Computes total logical elements with overflow checking.
    pub fn checked_numel(&self) -> FireResult<usize> {
        self.dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| {
                FireError::InvalidArgument(format!("Shape {self} numel overflows usize"))
            })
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

    /// Resolves `dim` into `Some(0..rank)` for rank >= 1, or `None` for a 0-D scalar (`0` or `-1`).
    pub fn resolve_dim_or_scalar(&self, dim: isize) -> FireResult<Option<usize>> {
        if self.rank() == 0 {
            if matches!(dim, -1 | 0) {
                return Ok(None);
            }
            return Err(FireError::InvalidArgument(format!(
                "Dimension {dim} out of range for shape {self}"
            )));
        }
        self.resolve_dim(dim).map(Some)
    }

    /// Resolves an insertion dimension index into `0..=rank` (matching PyTorch `unsqueeze`/`stack`).
    pub fn resolve_insertion_dim(&self, dim: isize) -> FireResult<usize> {
        let out_rank = (self.dims.len() + 1) as isize;
        if dim < -out_rank || dim >= out_rank {
            return Err(FireError::InvalidArgument(format!(
                "Insertion dimension {dim} out of range for shape {self} (expected [{}, {}])",
                -out_rank,
                out_rank - 1
            )));
        }
        Ok(if dim < 0 {
            (dim + out_rank) as usize
        } else {
            dim as usize
        })
    }

    /// Resolves a signed shape specification supporting at most one `-1` inferred dimension
    /// (matching PyTorch `at::infer_size_dv`).
    pub fn infer_dims(spec: &[isize], numel: usize) -> FireResult<Self> {
        let mut dims: SmallVec<[usize; 6]> = SmallVec::with_capacity(spec.len());
        let mut inferred_idx: Option<usize> = None;
        let mut known_product: usize = 1;

        for (i, &d) in spec.iter().enumerate() {
            if d == -1 {
                if inferred_idx.is_some() {
                    return Err(FireError::InvalidArgument(format!(
                        "Only one dimension can be inferred (-1), got {spec:?}"
                    )));
                }
                inferred_idx = Some(i);
                dims.push(0);
            } else if d < -1 {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid negative dimension {d} in shape {spec:?}"
                )));
            } else {
                let u = d as usize;
                known_product = known_product.checked_mul(u).ok_or_else(|| {
                    FireError::InvalidArgument(format!("Shape {spec:?} overflows usize"))
                })?;
                dims.push(u);
            }
        }

        if let Some(idx) = inferred_idx {
            if known_product == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "Cannot reshape tensor of {numel} elements into {spec:?} because -1 is ambiguous with a 0-sized dimension"
                )));
            }
            if !numel.is_multiple_of(known_product) {
                return Err(FireError::ShapeMismatch(format!(
                    "Shape {spec:?} is invalid for input of size {numel}"
                )));
            }
            dims[idx] = numel / known_product;
        } else if known_product != numel {
            return Err(FireError::ShapeMismatch(format!(
                "Shape {spec:?} ({known_product} elements) is invalid for input of size {numel}"
            )));
        }

        let shape = Self { dims };
        let _ = shape.checked_numel()?;
        Ok(shape)
    }

    /// Computes PyTorch/NumPy broadcast output shape for two shapes.
    pub fn broadcast(a: &Self, b: &Self) -> FireResult<Self> {
        let out_rank = a.rank().max(b.rank());
        let mut out: SmallVec<[usize; 6]> = SmallVec::with_capacity(out_rank);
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
        Self::try_new(&out)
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

#[cfg(test)]
mod tests {
    use super::Shape;

    #[test]
    fn infer_dims_and_insertion_dim_parity() {
        assert_eq!(Shape::infer_dims(&[2, -1], 6).unwrap().dims(), &[2, 3]);
        assert_eq!(Shape::infer_dims(&[-1], 12).unwrap().dims(), &[12]);
        assert_eq!(Shape::infer_dims(&[], 1).unwrap().dims(), &[] as &[usize]);
        assert!(Shape::infer_dims(&[-1, -1], 6).is_err());
        assert!(Shape::infer_dims(&[0, -1], 0).is_err());
        assert!(Shape::infer_dims(&[2, -1], 7).is_err());
        assert!(Shape::infer_dims(&[-2, 3], 6).is_err());

        let s = Shape::new(&[2, 3]);
        assert_eq!(s.resolve_insertion_dim(0).unwrap(), 0);
        assert_eq!(s.resolve_insertion_dim(2).unwrap(), 2);
        assert_eq!(s.resolve_insertion_dim(-1).unwrap(), 2);
        assert_eq!(s.resolve_insertion_dim(-3).unwrap(), 0);
        assert!(s.resolve_insertion_dim(3).is_err());
        assert!(s.resolve_insertion_dim(-4).is_err());

        assert!(Shape::try_new(&[usize::MAX, 2]).is_err());
        let overflow_shape = Shape::new(&[usize::MAX, 2]);
        assert!(overflow_shape.checked_numel().is_err());
        assert_eq!(overflow_shape.numel(), usize::MAX);

        let scalar = Shape::scalar();
        assert_eq!(scalar.resolve_dim_or_scalar(0).unwrap(), None);
        assert_eq!(scalar.resolve_dim_or_scalar(-1).unwrap(), None);
        assert!(scalar.resolve_dim_or_scalar(1).is_err());
        assert!(scalar.resolve_dim_or_scalar(-2).is_err());
        assert_eq!(s.resolve_dim_or_scalar(-1).unwrap(), Some(1));
    }
}
