use fire_backend::ScatterReduceMode;
use fire_types::{DType, FireError, FireResult};

use crate::autograd::{is_grad_enabled, is_inference_mode, no_grad};
use crate::ops::{comp_scan_bitwise, validate_same_device, CompareOp};
use crate::tensor::inplace_surface::check_inplace_broadcast_shape;
use crate::tensor::Tensor;

/// Parses a PyTorch `scatter_reduce_` / `index_reduce_` reduction mode string.
fn parse_scatter_reduce_mode(op: &str, reduce: &str) -> FireResult<ScatterReduceMode> {
    match reduce.trim().to_ascii_lowercase().as_str() {
        "sum" => Ok(ScatterReduceMode::Sum),
        "prod" => Ok(ScatterReduceMode::Prod),
        "mean" => Ok(ScatterReduceMode::Mean),
        "amax" => Ok(ScatterReduceMode::Amax),
        "amin" => Ok(ScatterReduceMode::Amin),
        _ => Err(FireError::InvalidArgument(format!(
            "{op}: unsupported reduce mode '{reduce}' (expected 'sum', 'prod', 'mean', 'amax', or 'amin')"
        ))),
    }
}

impl Tensor {
    /// PyTorch 2.x guard for in-place view mutators (`squeeze_`, `unsqueeze_`, `transpose_`,
    /// `t_`, `swapaxes_`, `swapdims_`).
    fn ensure_view_mutator_allowed(&self, op: &str) -> FireResult<()> {
        if self.is_inference() && !is_inference_mode() {
            return Err(FireError::InvalidArgument(format!(
                "Inplace update to inference tensor outside InferenceMode is not allowed in {op}"
            )));
        }
        if is_grad_enabled() && self.is_leaf() && self.requires_grad() {
            return Err(FireError::InvalidArgument(format!(
                "a leaf Variable that requires grad is being used in an in-place operation ({op})"
            )));
        }
        if is_grad_enabled() && self.view_base_is_leaf_req_grad() {
            return Err(FireError::InvalidArgument(format!(
                "a view of a leaf Variable that requires grad is being used in an in-place operation ({op})"
            )));
        }
        Ok(())
    }

    fn compare_inplace(&self, op: &str, cmp_op: CompareOp, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[other])?;
        validate_same_device(op, self, other)?;
        check_inplace_broadcast_shape(op, self.shape(), other.shape())?;
        let out = no_grad(|| self.compare(cmp_op, other))?;
        self.write_back_inplace(op, &out)
    }

    fn compare_scalar_inplace(&self, op: &str, cmp_op: CompareOp, s: f64) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[])?;
        let out = no_grad(|| match cmp_op {
            CompareOp::Eq => self.eq_scalar(s),
            CompareOp::Ne => self.ne_scalar(s),
            CompareOp::Lt => self.lt_scalar(s),
            CompareOp::Le => self.le_scalar(s),
            CompareOp::Gt => self.gt_scalar(s),
            CompareOp::Ge => self.ge_scalar(s),
        })?;
        self.write_back_inplace(op, &out)
    }

    fn bitwise_binary_inplace(
        &self,
        op: &str,
        other: &Tensor,
        allow_bool: bool,
        f: fn(&Tensor, &Tensor) -> FireResult<Tensor>,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[other])?;
        validate_same_device(op, self, other)?;
        let self_ok = self.dtype().is_integer() || (allow_bool && self.dtype() == DType::Bool);
        let other_ok = other.dtype().is_integer() || (allow_bool && other.dtype() == DType::Bool);
        if !self_ok || !other_ok {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported dtypes ({}, {})",
                self.dtype(),
                other.dtype()
            )));
        }
        if self.dtype() == DType::Bool && other.dtype().is_integer() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: result dtype {} cannot be cast back to Bool",
                DType::promote(self.dtype(), other.dtype())
            )));
        }
        check_inplace_broadcast_shape(op, self.shape(), other.shape())?;
        let out = no_grad(|| f(self, other))?;
        self.write_back_inplace(op, &out)
    }

    fn bitwise_scalar_inplace(
        &self,
        op: &str,
        s: i64,
        allow_bool: bool,
        f: fn(&Tensor, i64) -> FireResult<Tensor>,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed(op, &[])?;
        let self_ok = self.dtype().is_integer() || (allow_bool && self.dtype() == DType::Bool);
        if !self_ok {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: unsupported dtype {}",
                self.dtype()
            )));
        }
        if self.dtype() == DType::Bool && s != 0 && s != 1 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: result type Long can't be cast to the desired output type Bool for scalar {s}"
            )));
        }
        let out = no_grad(|| f(self, s))?;
        self.write_back_inplace(op, &out)
    }

    /// In-place `squeeze_` removing all size-1 dimensions (when `dim` is `None`) or dimension `d`
    /// (when `dim` is `Some(d)`), bumping the shared storage version (`torch.Tensor.squeeze_`).
    pub fn squeeze_(&mut self, dim: Option<isize>) -> FireResult<()> {
        self.ensure_view_mutator_allowed("squeeze_")?;
        let next = match dim {
            Some(d) => self.squeeze_dim(d)?,
            None => self.squeeze()?,
        };
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `unsqueeze_` inserting a size-1 dimension at `dim`, bumping the shared storage
    /// version (`torch.Tensor.unsqueeze_`).
    pub fn unsqueeze_(&mut self, dim: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("unsqueeze_")?;
        let next = self.unsqueeze(dim)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `transpose_` swapping dimensions `dim0` and `dim1`, bumping the shared storage
    /// version (`torch.Tensor.transpose_`).
    pub fn transpose_(&mut self, dim0: isize, dim1: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("transpose_")?;
        let next = self.transpose(dim0, dim1)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place 2-D matrix transpose `t_` (no-op for rank <= 1, error for rank > 2), bumping the
    /// shared storage version (`torch.Tensor.t_`).
    pub fn t_(&mut self) -> FireResult<()> {
        self.ensure_view_mutator_allowed("t_")?;
        let next = self.t()?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `swapaxes_` swapping `axis0` and `axis1`, bumping the shared storage version
    /// (`torch.Tensor.swapaxes_`).
    pub fn swapaxes_(&mut self, axis0: isize, axis1: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("swapaxes_")?;
        let next = self.transpose(axis0, axis1)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place `swapdims_` swapping `dim0` and `dim1`, bumping the shared storage version
    /// (`torch.Tensor.swapdims_`).
    pub fn swapdims_(&mut self, dim0: isize, dim1: isize) -> FireResult<()> {
        self.ensure_view_mutator_allowed("swapdims_")?;
        let next = self.transpose(dim0, dim1)?;
        self.apply_inplace_view_metadata(
            next.shape().clone(),
            next.strides().clone(),
            next.grad_fn(),
        )
    }

    /// In-place lower-triangular zeroing below `diagonal` (`torch.Tensor.tril_`).
    pub fn tril_(&self, diagonal: isize) -> FireResult<()> {
        self.ensure_value_inplace_allowed("tril_", &[])?;
        let out = no_grad(|| self.tril(diagonal))?;
        self.write_back_inplace("tril_", &out)
    }

    /// In-place upper-triangular zeroing above `diagonal` (`torch.Tensor.triu_`).
    pub fn triu_(&self, diagonal: isize) -> FireResult<()> {
        self.ensure_value_inplace_allowed("triu_", &[])?;
        let out = no_grad(|| self.triu(diagonal))?;
        self.write_back_inplace("triu_", &out)
    }

    /// In-place masked row-major scatter copying elements from `source` where `mask` is `true`
    /// (`torch.Tensor.masked_scatter_`).
    pub fn masked_scatter_(&self, mask: &Tensor, source: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("masked_scatter_", &[mask, source])?;
        validate_same_device("masked_scatter_", self, mask)?;
        validate_same_device("masked_scatter_", self, source)?;
        check_inplace_broadcast_shape("masked_scatter_", self.shape(), mask.shape())?;
        let out = no_grad(|| self.masked_scatter(mask, source))?;
        self.write_back_inplace("masked_scatter_", &out)
    }

    /// In-place scatter reduction (`"sum"`, `"prod"`, `"mean"`, `"amax"`, `"amin"`) along `dim`
    /// (`torch.Tensor.scatter_reduce_`).
    pub fn scatter_reduce_(
        &self,
        dim: isize,
        index: &Tensor,
        src: &Tensor,
        reduce: &str,
        include_self: bool,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("scatter_reduce_", &[src])?;
        let mode = parse_scatter_reduce_mode("scatter_reduce_", reduce)?;
        let out = no_grad(|| self.scatter_reduce(dim, index, src, mode, include_self))?;
        self.write_back_inplace("scatter_reduce_", &out)
    }

    /// In-place 1-D indexed slice reduction (`"sum"`, `"prod"`, `"mean"`, `"amax"`, `"amin"`)
    /// along `dim` (`torch.Tensor.index_reduce_`).
    pub fn index_reduce_(
        &self,
        dim: isize,
        index: &Tensor,
        source: &Tensor,
        reduce: &str,
        include_self: bool,
    ) -> FireResult<()> {
        self.ensure_value_inplace_allowed("index_reduce_", &[source])?;
        let mode = parse_scatter_reduce_mode("index_reduce_", reduce)?;
        let out = no_grad(|| self.index_reduce(dim, index, source, mode, include_self))?;
        self.write_back_inplace("index_reduce_", &out)
    }

    /// In-place elementwise bitwise AND (`torch.Tensor.bitwise_and_`).
    pub fn bitwise_and_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace("bitwise_and_", other, true, comp_scan_bitwise::bitwise_and)
    }

    /// In-place elementwise bitwise OR (`torch.Tensor.bitwise_or_`).
    pub fn bitwise_or_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace("bitwise_or_", other, true, comp_scan_bitwise::bitwise_or)
    }

    /// In-place elementwise bitwise XOR (`torch.Tensor.bitwise_xor_`).
    pub fn bitwise_xor_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace("bitwise_xor_", other, true, comp_scan_bitwise::bitwise_xor)
    }

    /// In-place elementwise bitwise NOT (`torch.Tensor.bitwise_not_`).
    pub fn bitwise_not_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("bitwise_not_", &[])?;
        let out = no_grad(|| comp_scan_bitwise::bitwise_not(self))?;
        self.write_back_inplace("bitwise_not_", &out)
    }

    /// In-place elementwise bitwise left shift `self <<= other`
    /// (`torch.Tensor.bitwise_left_shift_`).
    pub fn bitwise_left_shift_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace(
            "bitwise_left_shift_",
            other,
            false,
            comp_scan_bitwise::bitwise_left_shift,
        )
    }

    /// In-place elementwise bitwise right shift `self >>= other`
    /// (`torch.Tensor.bitwise_right_shift_`).
    pub fn bitwise_right_shift_(&self, other: &Tensor) -> FireResult<()> {
        self.bitwise_binary_inplace(
            "bitwise_right_shift_",
            other,
            false,
            comp_scan_bitwise::bitwise_right_shift,
        )
    }

    /// In-place scalar bitwise AND `self &= s` (`torch.Tensor.bitwise_and_(scalar)`).
    pub fn bitwise_and_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_and_",
            s,
            true,
            comp_scan_bitwise::bitwise_and_scalar,
        )
    }

    /// In-place scalar bitwise OR `self |= s` (`torch.Tensor.bitwise_or_(scalar)`).
    pub fn bitwise_or_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace("bitwise_or_", s, true, comp_scan_bitwise::bitwise_or_scalar)
    }

    /// In-place scalar bitwise XOR `self ^= s` (`torch.Tensor.bitwise_xor_(scalar)`).
    pub fn bitwise_xor_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_xor_",
            s,
            true,
            comp_scan_bitwise::bitwise_xor_scalar,
        )
    }

    /// In-place scalar bitwise left shift `self <<= s`
    /// (`torch.Tensor.bitwise_left_shift_(scalar)`).
    pub fn bitwise_left_shift_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_left_shift_",
            s,
            false,
            comp_scan_bitwise::bitwise_left_shift_scalar,
        )
    }

    /// In-place scalar bitwise right shift `self >>= s`
    /// (`torch.Tensor.bitwise_right_shift_(scalar)`).
    pub fn bitwise_right_shift_scalar_(&self, s: i64) -> FireResult<()> {
        self.bitwise_scalar_inplace(
            "bitwise_right_shift_",
            s,
            false,
            comp_scan_bitwise::bitwise_right_shift_scalar,
        )
    }

    /// In-place elementwise equality `self = (self == other)` cast to `self.dtype()`
    /// (`torch.Tensor.eq_`).
    pub fn eq_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("eq_", CompareOp::Eq, other)
    }

    /// In-place elementwise inequality `self = (self != other)` cast to `self.dtype()`
    /// (`torch.Tensor.ne_`).
    pub fn ne_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("ne_", CompareOp::Ne, other)
    }

    /// In-place elementwise less-than `self = (self < other)` cast to `self.dtype()`
    /// (`torch.Tensor.lt_`).
    pub fn lt_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("lt_", CompareOp::Lt, other)
    }

    /// In-place elementwise less-than-or-equal `self = (self <= other)` cast to `self.dtype()`
    /// (`torch.Tensor.le_`).
    pub fn le_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("le_", CompareOp::Le, other)
    }

    /// In-place elementwise greater-than `self = (self > other)` cast to `self.dtype()`
    /// (`torch.Tensor.gt_`).
    pub fn gt_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("gt_", CompareOp::Gt, other)
    }

    /// In-place elementwise greater-than-or-equal `self = (self >= other)` cast to `self.dtype()`
    /// (`torch.Tensor.ge_`).
    pub fn ge_(&self, other: &Tensor) -> FireResult<()> {
        self.compare_inplace("ge_", CompareOp::Ge, other)
    }

    /// In-place scalar equality `self = (self == s)` cast to `self.dtype()`
    /// (`torch.Tensor.eq_(scalar)`).
    pub fn eq_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("eq_", CompareOp::Eq, s)
    }

    /// In-place scalar inequality `self = (self != s)` cast to `self.dtype()`
    /// (`torch.Tensor.ne_(scalar)`).
    pub fn ne_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("ne_", CompareOp::Ne, s)
    }

    /// In-place scalar less-than `self = (self < s)` cast to `self.dtype()`
    /// (`torch.Tensor.lt_(scalar)`).
    pub fn lt_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("lt_", CompareOp::Lt, s)
    }

    /// In-place scalar less-than-or-equal `self = (self <= s)` cast to `self.dtype()`
    /// (`torch.Tensor.le_(scalar)`).
    pub fn le_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("le_", CompareOp::Le, s)
    }

    /// In-place scalar greater-than `self = (self > s)` cast to `self.dtype()`
    /// (`torch.Tensor.gt_(scalar)`).
    pub fn gt_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("gt_", CompareOp::Gt, s)
    }

    /// In-place scalar greater-than-or-equal `self = (self >= s)` cast to `self.dtype()`
    /// (`torch.Tensor.ge_(scalar)`).
    pub fn ge_scalar_(&self, s: f64) -> FireResult<()> {
        self.compare_scalar_inplace("ge_", CompareOp::Ge, s)
    }

    /// In-place elementwise logical AND cast to `self.dtype()` (`torch.Tensor.logical_and_`).
    pub fn logical_and_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_and_", &[other])?;
        validate_same_device("logical_and_", self, other)?;
        check_inplace_broadcast_shape("logical_and_", self.shape(), other.shape())?;
        let out = no_grad(|| self.logical_and(other))?;
        self.write_back_inplace("logical_and_", &out)
    }

    /// In-place elementwise logical OR cast to `self.dtype()` (`torch.Tensor.logical_or_`).
    pub fn logical_or_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_or_", &[other])?;
        validate_same_device("logical_or_", self, other)?;
        check_inplace_broadcast_shape("logical_or_", self.shape(), other.shape())?;
        let out = no_grad(|| self.logical_or(other))?;
        self.write_back_inplace("logical_or_", &out)
    }

    /// In-place elementwise logical XOR cast to `self.dtype()` (`torch.Tensor.logical_xor_`).
    pub fn logical_xor_(&self, other: &Tensor) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_xor_", &[other])?;
        validate_same_device("logical_xor_", self, other)?;
        check_inplace_broadcast_shape("logical_xor_", self.shape(), other.shape())?;
        let out = no_grad(|| self.logical_xor(other))?;
        self.write_back_inplace("logical_xor_", &out)
    }

    /// In-place elementwise logical NOT cast to `self.dtype()` (`torch.Tensor.logical_not_`).
    pub fn logical_not_(&self) -> FireResult<()> {
        self.ensure_value_inplace_allowed("logical_not_", &[])?;
        let out = no_grad(|| self.logical_not())?;
        self.write_back_inplace("logical_not_", &out)
    }
}
