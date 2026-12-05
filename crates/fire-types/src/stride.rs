//! Stride calculation, contiguity checks, zero-copy broadcast strides, and offset math.

use smallvec::SmallVec;

use crate::error::{FireError, FireResult};
use crate::shape::Shape;

/// Element strides per dimension stored inline up to rank 6.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides {
    strides: SmallVec<[usize; 6]>,
}

impl Strides {
    pub fn new(strides: &[usize]) -> Self {
        Self {
            strides: SmallVec::from_slice(strides),
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[usize] {
        &self.strides
    }

    /// Computes standard row-major C-contiguous strides for `shape`.
    pub fn contiguous(shape: &Shape) -> Self {
        let dims = shape.dims();
        let mut strides: SmallVec<[usize; 6]> = SmallVec::from_elem(1, dims.len());
        let mut acc = 1usize;
        for i in (0..dims.len()).rev() {
            strides[i] = acc;
            acc = acc.saturating_mul(dims[i].max(1));
        }
        Self { strides }
    }

    /// Returns true if `(shape, self)` represents a dense C-contiguous layout (matching PyTorch).
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        let dims = shape.dims();
        if dims.len() != self.strides.len() {
            return false;
        }
        if shape.numel() <= 1 {
            return true;
        }
        let mut expected = 1usize;
        for i in (0..dims.len()).rev() {
            if dims[i] == 1 {
                continue;
            }
            if self.strides[i] != expected {
                return false;
            }
            expected *= dims[i];
        }
        true
    }

    /// Computes zero-copy expanded strides (`stride = 0` for broadcast dimensions) matching PyTorch `.expand()`.
    pub fn expand(&self, src_shape: &Shape, target_shape: &Shape) -> FireResult<Self> {
        let src_dims = src_shape.dims();
        let tgt_dims = target_shape.dims();
        if tgt_dims.len() < src_dims.len() {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot expand {src_shape} to lower rank {target_shape}"
            )));
        }
        let pad = tgt_dims.len() - src_dims.len();
        let mut out = SmallVec::with_capacity(tgt_dims.len());
        for i in 0..tgt_dims.len() {
            if i < pad {
                out.push(0);
            } else {
                let sd = src_dims[i - pad];
                let td = tgt_dims[i];
                if sd == td {
                    out.push(self.strides[i - pad]);
                } else if sd == 1 {
                    out.push(0);
                } else {
                    return Err(FireError::ShapeMismatch(format!(
                        "Cannot expand dim {i} from {sd} to {td} ({src_shape} -> {target_shape})"
                    )));
                }
            }
        }
        Ok(Self { strides: out })
    }

    /// Computes zero-copy expanded shape and strides for signed target sizes (`-1` keeps input size).
    pub fn expand_signed(
        &self,
        src_shape: &Shape,
        target_spec: &[isize],
    ) -> FireResult<(Shape, Self)> {
        let src_dims = src_shape.dims();
        if target_spec.len() < src_dims.len() {
            return Err(FireError::ShapeMismatch(format!(
                "Cannot expand {src_shape} to lower rank {target_spec:?}"
            )));
        }
        let pad = target_spec.len() - src_dims.len();
        let mut resolved_dims = Vec::with_capacity(target_spec.len());
        for (i, &raw_d) in target_spec.iter().enumerate() {
            if raw_d < -1 {
                return Err(FireError::InvalidArgument(format!(
                    "Invalid expanded size {raw_d} at dim {i} in {target_spec:?}"
                )));
            } else if raw_d == -1 {
                if i < pad {
                    return Err(FireError::InvalidArgument(
                        "the expanded size of the tensor (-1) isn't allowed in a leading, non-existing dimension"
                            .into(),
                    ));
                }
                resolved_dims.push(src_dims[i - pad]);
            } else {
                resolved_dims.push(raw_d as usize);
            }
        }
        let target = Shape::try_new(&resolved_dims)?;
        let strides = self.expand(src_shape, &target)?;
        Ok((target, strides))
    }

    /// Maps a logical flat row-major index `flat` into a physical element offset inside storage.
    #[inline]
    pub fn offset_for_flat(&self, shape: &Shape, storage_offset: usize, mut flat: usize) -> usize {
        let dims = shape.dims();
        let mut pos = storage_offset;
        for d in (0..dims.len()).rev() {
            let dim_size = dims[d];
            if dim_size > 0 {
                let coord = flat % dim_size;
                flat /= dim_size;
                pos += coord * self.strides[d];
            }
        }
        pos
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contiguous_strides_preserve_outer_stride_across_zero_dim() {
        let shape = Shape::new(&[2, 0, 3]);
        assert_eq!(Strides::contiguous(&shape).as_slice(), &[3, 3, 1]);
    }
}
