//! SSA graph builder methods for pairwise distance, Kronecker product, unfold,
//! cumulative sum, top-k, scatter-add, triangular masks, masked fill, roll, flip, repeat, and addcdiv.

use fire_types::{DType, FireError, FireResult, Shape};

use super::shape_validators::{
    infer_cdist_shape, infer_kron_shape, infer_repeat_interleave_shape, infer_scatter_add_shape,
    infer_topk_shape, infer_unfold_shape, validate_flip_dims, validate_roll_args,
};
use crate::ir::{GraphBuilder, IrOp, ValueId};

impl GraphBuilder {
    /// Appends a batched pairwise p-norm distance node (`torch.cdist`).
    pub fn cdist(&mut self, x1: ValueId, x2: ValueId, p: f64) -> FireResult<ValueId> {
        let n1 = self.require_node(x1)?;
        let n2 = self.require_node(x2)?;
        if !n1.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Cdist requires floating-point dtype, got {}",
                n1.dtype
            )));
        }
        if n1.dtype != n2.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Cdist dtype mismatch: x1 {} vs x2 {}",
                n1.dtype, n2.dtype
            )));
        }
        let out_shape = infer_cdist_shape(&n1.shape, &n2.shape, p)?;
        let dtype = n1.dtype;
        Ok(self.push_node(IrOp::Cdist { x1, x2, p }, out_shape, dtype))
    }

    /// Appends an N-D Kronecker product node (`torch.kron`).
    pub fn kron(&mut self, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = infer_kron_shape(&na.shape, &nb.shape)?;
        let dtype = DType::promote(na.dtype, nb.dtype);
        Ok(self.push_node(IrOp::Kron { a, b }, out_shape, dtype))
    }

    /// Appends a sliding-window unfold node along `dim` (`Tensor::unfold`).
    pub fn unfold(
        &mut self,
        input: ValueId,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_unfold_shape(&nx.shape, dim, size, step)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::Unfold {
                input,
                dim,
                size,
                step,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a cumulative sum node along `dim` (`Tensor::cumsum`).
    pub fn cumsum(&mut self, input: ValueId, dim: usize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let rank = nx.shape.rank();
        if (rank == 0 && dim != 0) || (rank > 0 && dim >= rank) {
            return Err(FireError::InvalidArgument(format!(
                "Cumsum dim {dim} out of range for shape {}",
                nx.shape
            )));
        }
        let out_shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Cumsum { input, dim }, out_shape, dtype))
    }

    /// Appends a top-`k` values node along `dim` (`Tensor::topk`, emitting values).
    pub fn topk(
        &mut self,
        input: ValueId,
        k: usize,
        dim: usize,
        largest: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_topk_shape(&nx.shape, k, dim)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::Topk {
                input,
                k,
                dim,
                largest,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends an out-of-place scatter-add node (`Tensor::scatter_add`).
    pub fn scatter_add(
        &mut self,
        input: ValueId,
        dim: usize,
        index: ValueId,
        src: ValueId,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let ni = self.require_node(index)?;
        let ns = self.require_node(src)?;
        if !matches!(ni.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "ScatterAdd index must be I32 or I64, got {}",
                ni.dtype
            )));
        }
        if nx.dtype != ns.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "ScatterAdd src dtype {} does not match input dtype {}",
                ns.dtype, nx.dtype
            )));
        }
        let out_shape = infer_scatter_add_shape(&nx.shape, dim, &ni.shape, &ns.shape)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::ScatterAdd {
                input,
                dim,
                index,
                src,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends an upper-triangular masking node over the last two dimensions (`Tensor::triu`).
    pub fn triu(&mut self, input: ValueId, diagonal: isize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if nx.shape.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Triu requires rank >= 2, got {}",
                nx.shape
            )));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Triu { input, diagonal }, shape, dtype))
    }

    /// Appends a lower-triangular masking node over the last two dimensions (`Tensor::tril`).
    pub fn tril(&mut self, input: ValueId, diagonal: isize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if nx.shape.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Tril requires rank >= 2, got {}",
                nx.shape
            )));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Tril { input, diagonal }, shape, dtype))
    }

    /// Appends a masked fill node replacing `input` elements where `mask` is `true` with `value`.
    pub fn masked_fill(
        &mut self,
        input: ValueId,
        mask: ValueId,
        value: f64,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nm = self.require_node(mask)?;
        if nm.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "MaskedFill mask must be Bool, got {}",
                nm.dtype
            )));
        }
        let out_shape = Shape::broadcast(&nx.shape, &nm.shape)?;
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::MaskedFill { input, mask, value }, out_shape, dtype))
    }

    /// Appends a circular shift node along `dims` (pass empty `dims` with 1 shift for flat roll).
    pub fn roll(
        &mut self,
        input: ValueId,
        shifts: Vec<isize>,
        dims: Vec<usize>,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        validate_roll_args(&nx.shape, &shifts, &dims)?;
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::Roll {
                input,
                shifts,
                dims,
            },
            shape,
            dtype,
        ))
    }

    /// Appends an axis-reversal flip node along each unique dimension in `dims`.
    pub fn flip(&mut self, input: ValueId, dims: Vec<usize>) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        validate_flip_dims(&nx.shape, &dims)?;
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Flip { input, dims }, shape, dtype))
    }

    /// Appends a slice-repeating `repeat_interleave` node along `dim`.
    pub fn repeat_interleave(
        &mut self,
        input: ValueId,
        repeats: usize,
        dim: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_repeat_interleave_shape(&nx.shape, repeats, dim)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::RepeatInterleave {
                input,
                repeats,
                dim,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a fused divide-add node `input + value * tensor1 / tensor2` (`Tensor::addcdiv`).
    pub fn addcdiv(
        &mut self,
        input: ValueId,
        tensor1: ValueId,
        tensor2: ValueId,
        value: f64,
    ) -> FireResult<ValueId> {
        let ni = self.require_node(input)?;
        let nt1 = self.require_node(tensor1)?;
        let nt2 = self.require_node(tensor2)?;
        if !ni.dtype.is_floating_point()
            || !nt1.dtype.is_floating_point()
            || !nt2.dtype.is_floating_point()
        {
            return Err(FireError::DTypeMismatch(format!(
                "Addcdiv requires floating-point dtypes, got {}, {}, {}",
                ni.dtype, nt1.dtype, nt2.dtype
            )));
        }
        if !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Addcdiv value must be finite, got {value}"
            )));
        }
        let t12_shape = Shape::broadcast(&nt1.shape, &nt2.shape)?;
        let out_shape = Shape::broadcast(&ni.shape, &t12_shape)?;
        let dtype = DType::promote(ni.dtype, DType::promote(nt1.dtype, nt2.dtype));
        Ok(self.push_node(
            IrOp::Addcdiv {
                input,
                tensor1,
                tensor2,
                value,
            },
            out_shape,
            dtype,
        ))
    }
}
