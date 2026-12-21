//! BLAS and tensor contractions (`bmm`, `baddbmm`, `mm`, `mv`, `dot`, `vdot`, `inner`,
//! `addr`, `pdist`).

use std::sync::Arc;

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot};
use crate::ops::amp::autocast_low_precision;
use crate::ops::comp_search_grid::{tensordot, TensordotDims};
use crate::ops::compare::decode_bytes_to_i64;
use crate::ops::{
    scalar_const_f64_like, validate_float_dtype, validate_same_device, validate_same_dtype,
};
use crate::tensor::factories::encode_scalar_i64;
use crate::tensor::{checked_byte_len, Tensor};

/// Preserves `bias` in the autograd graph when `beta == 0.0` in [`baddbmm`] / [`addr`] without
/// evaluating `0.0 * bias` (preventing `0.0 * NaN = NaN` in both forward and backward).
struct ZeroBiasKeepRhsBackward {
    state: SavedSlot<(Tensor, Tensor)>,
}

impl GradNode for ZeroBiasKeepRhsBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(bias, rhs)| vec![bias.clone(), rhs.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (bias, rhs) = self.state.get()?;
        let g_bias = if bias.requires_grad() {
            Some(Tensor::zeros_like(&bias)?)
        } else {
            None
        };
        let g_rhs = if rhs.requires_grad() {
            Some(grad_output.clone())
        } else {
            None
        };
        Ok(vec![g_bias, g_rhs])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Scales a real floating-point or complex tensor by a real `f64` factor while preserving autograd.
fn scale_tensor_f64(t: &Tensor, factor: f64) -> FireResult<Tensor> {
    if factor == 1.0 {
        return Ok(t.clone());
    }
    let c = scalar_const_f64_like(factor, t)?;
    t.mul(&c)
}

/// Strict 3-D batched matrix multiplication `[B, M, K] @ [B, K, N] -> [B, M, N]` without batch
/// broadcasting, matching `torch.bmm`.
pub fn bmm(input: &Tensor, mat2: &Tensor) -> FireResult<Tensor> {
    validate_same_device("bmm", input, mat2)?;
    if input.rank() != 3 || mat2.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "bmm(): expected two 3D tensors [B, M, K] and [B, K, N], got {} and {}",
            input.shape(),
            mat2.shape()
        )));
    }
    if input.dims()[0] != mat2.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "bmm(): batch size mismatch ({} vs {})",
            input.shape(),
            mat2.shape()
        )));
    }
    if input.dims()[2] != mat2.dims()[1] {
        return Err(FireError::ShapeMismatch(format!(
            "bmm(): inner dimension mismatch ({} vs {})",
            input.shape(),
            mat2.shape()
        )));
    }
    input.matmul(mat2)
}

/// Batched matrix multiply-add `beta * input + alpha * (batch1 @ batch2)` with `beta == 0.0`
/// short-circuiting so NaNs in `input` do not pollute the output, matching `torch.baddbmm`.
pub fn baddbmm(
    input: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("baddbmm", input, batch1)?;
    validate_same_device("baddbmm", batch1, batch2)?;
    let is_complex =
        input.dtype().is_complex() || batch1.dtype().is_complex() || batch2.dtype().is_complex();
    let (bias, b1, b2) = if is_complex {
        validate_same_dtype("baddbmm", input, batch1)?;
        validate_same_dtype("baddbmm", batch1, batch2)?;
        (input.clone(), batch1.clone(), batch2.clone())
    } else {
        let bias = autocast_low_precision(input)?;
        let b1 = autocast_low_precision(batch1)?;
        let b2 = autocast_low_precision(batch2)?;
        validate_same_dtype("baddbmm", &bias, &b1)?;
        validate_same_dtype("baddbmm", &b1, &b2)?;
        validate_float_dtype("baddbmm", &bias)?;
        (bias, b1, b2)
    };

    let prod = b1.bmm(&b2)?;
    let bcast = Shape::broadcast(bias.shape(), prod.shape())?;
    if bcast != *prod.shape() {
        return Err(FireError::ShapeMismatch(format!(
            "baddbmm(): input shape {} cannot broadcast to output shape {}",
            bias.shape(),
            prod.shape()
        )));
    }
    let rhs = scale_tensor_f64(&prod, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && bias.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((bias, rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(&bias, beta)?;
    lhs.add(&rhs)
}

/// Strict 2-D matrix multiplication `[M, K] @ [K, N] -> [M, N]`, matching `torch.mm`.
pub fn mm(input: &Tensor, mat2: &Tensor) -> FireResult<Tensor> {
    validate_same_device("mm", input, mat2)?;
    if input.rank() != 2 || mat2.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "mm(): expected two 2D tensors [M, K] and [K, N], got {} and {}",
            input.shape(),
            mat2.shape()
        )));
    }
    if input.dims()[1] != mat2.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "mm(): inner dimension mismatch ({} vs {})",
            input.shape(),
            mat2.shape()
        )));
    }
    input.matmul(mat2)
}

/// Strict 2-D matrix-vector product `[M, K] @ [K] -> [M]`, matching `torch.mv`.
pub fn mv(input: &Tensor, vec: &Tensor) -> FireResult<Tensor> {
    validate_same_device("mv", input, vec)?;
    if input.rank() != 2 || vec.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "mv(): expected 2D matrix and 1D vector, got {} and {}",
            input.shape(),
            vec.shape()
        )));
    }
    if input.dims()[1] != vec.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "mv(): size mismatch ({} vs {})",
            input.shape(),
            vec.shape()
        )));
    }
    input.matmul(&vec.unsqueeze(1)?)?.squeeze_dim(1)
}

/// Strict 1-D inner product `sum(input * other)` WITHOUT conjugating `input` for complex inputs,
/// matching `torch.dot`.
pub fn dot(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_device("dot", input, other)?;
    validate_same_dtype("dot", input, other)?;
    if input.rank() != 1 || other.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "dot(): expected two 1D tensors, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }
    if input.dims()[0] != other.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "dot(): inconsistent tensor size ({} vs {})",
            input.shape(),
            other.shape()
        )));
    }
    let dt = input.dtype();
    if dt.is_floating_point() {
        return input.mul(other)?.sum_dims(&[], false);
    }
    if dt.is_complex() {
        return input
            .mul(other)?
            .view_as_real()?
            .sum_dim(0, false)?
            .view_as_complex();
    }
    if dt.is_integer() {
        if input.device() == Device::Meta {
            return Tensor::zeros(&[], dt, Device::Meta);
        }
        crate::record_host_fallback(input.device());
        let a = decode_bytes_to_i64(&input.to_bytes()?, dt)?;
        let b = decode_bytes_to_i64(&other.to_bytes()?, dt)?;
        let acc = a
            .iter()
            .zip(&b)
            .fold(0i64, |sum, (&x, &y)| sum.wrapping_add(x.wrapping_mul(y)));
        let (pat, width) = encode_scalar_i64(acc, dt);
        return Tensor::from_bytes(&pat[..width], &[], dt, input.device());
    }
    Err(FireError::DTypeMismatch(format!(
        "dot(): unsupported dtype {dt}"
    )))
}

/// Strict 1-D Hermitian inner product: delegates to [`dot`] for real/integer tensors and computes
/// `sum(input.conj() * other)` (conjugating `input`) for `Complex64`/`Complex128`, matching
/// `torch.vdot`.
pub fn vdot(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_device("vdot", input, other)?;
    validate_same_dtype("vdot", input, other)?;
    if input.rank() != 1 || other.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "vdot(): expected two 1D tensors, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }
    if input.dims()[0] != other.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "vdot(): inconsistent tensor size ({} vs {})",
            input.shape(),
            other.shape()
        )));
    }
    if input.dtype().is_complex() {
        input.conj()?.dot(other)
    } else {
        input.dot(other)
    }
}

fn inner_integer(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_dtype("inner", input, other)?;
    let dt = input.dtype();
    let dev = input.device();
    let ra = input.rank();
    let rb = other.rank();

    if ra == 0 || rb == 0 {
        let out_dims = if ra == 0 { other.dims() } else { input.dims() };
        let out_shape = Shape::try_new(out_dims)?;
        let out_numel = out_shape.checked_numel()?;
        if dev == Device::Meta || out_numel == 0 {
            return Tensor::zeros(out_dims, dt, dev);
        }
        crate::record_host_fallback(dev);
        let a = decode_bytes_to_i64(&input.to_bytes()?, dt)?;
        let b = decode_bytes_to_i64(&other.to_bytes()?, dt)?;
        let mut out_bytes = Vec::with_capacity(checked_byte_len(out_numel, dt)?);
        if ra == 0 {
            let s = a[0];
            for &v in &b {
                let (pat, w) = encode_scalar_i64(s.wrapping_mul(v), dt);
                out_bytes.extend_from_slice(&pat[..w]);
            }
        } else {
            let s = b[0];
            for &v in &a {
                let (pat, w) = encode_scalar_i64(v.wrapping_mul(s), dt);
                out_bytes.extend_from_slice(&pat[..w]);
            }
        }
        return Tensor::from_bytes(&out_bytes, out_dims, dt, dev);
    }

    let k = input.dims()[ra - 1];
    if k != other.dims()[rb - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "inner(): last dimensions must match, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }

    let mut out_dims = Vec::with_capacity(ra + rb - 2);
    out_dims.extend_from_slice(&input.dims()[..ra - 1]);
    out_dims.extend_from_slice(&other.dims()[..rb - 1]);
    let out_shape = Shape::try_new(&out_dims)?;
    let out_numel = out_shape.checked_numel()?;
    let m: usize = input.dims()[..ra - 1].iter().copied().product();
    let n: usize = other.dims()[..rb - 1].iter().copied().product();

    if dev == Device::Meta || out_numel == 0 || k == 0 {
        return Tensor::zeros(&out_dims, dt, dev);
    }

    crate::record_host_fallback(dev);
    let a = decode_bytes_to_i64(&input.to_bytes()?, dt)?;
    let b = decode_bytes_to_i64(&other.to_bytes()?, dt)?;
    let mut out_bytes = Vec::with_capacity(checked_byte_len(out_numel, dt)?);
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let b_row = &b[j * k..(j + 1) * k];
            let acc = a_row
                .iter()
                .zip(b_row)
                .fold(0i64, |sum, (&x, &y)| sum.wrapping_add(x.wrapping_mul(y)));
            let (pat, w) = encode_scalar_i64(acc, dt);
            out_bytes.extend_from_slice(&pat[..w]);
        }
    }
    Tensor::from_bytes(&out_bytes, &out_dims, dt, dev)
}

/// Generalized inner product contracting the last dimension of `input` and the last dimension of
/// `other` (or elementwise scaling when either operand is 0-D), matching `torch.inner`.
pub fn inner(input: &Tensor, other: &Tensor) -> FireResult<Tensor> {
    validate_same_device("inner", input, other)?;
    if input.dtype().is_integer() || other.dtype().is_integer() {
        return inner_integer(input, other);
    }
    let is_complex = input.dtype().is_complex() || other.dtype().is_complex();
    if is_complex {
        validate_same_dtype("inner", input, other)?;
    } else {
        validate_float_dtype("inner", input)?;
        validate_float_dtype("inner", other)?;
        if !crate::ops::amp::is_autocast_enabled() {
            validate_same_dtype("inner", input, other)?;
        }
    }

    if input.rank() == 0 || other.rank() == 0 {
        return input.mul(other);
    }

    let ra = input.rank();
    let rb = other.rank();
    let k = input.dims()[ra - 1];
    if k != other.dims()[rb - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "inner(): last dimensions must match, got {} and {}",
            input.shape(),
            other.shape()
        )));
    }

    if !is_complex {
        return tensordot(input, other, TensordotDims::Axes(vec![-1], vec![-1]));
    }
    if ra == 1 && rb == 1 {
        return input.dot(other);
    }

    let mut out_dims = Vec::with_capacity(ra + rb - 2);
    out_dims.extend_from_slice(&input.dims()[..ra - 1]);
    out_dims.extend_from_slice(&other.dims()[..rb - 1]);
    let m: usize = input.dims()[..ra - 1].iter().copied().product();
    let n: usize = other.dims()[..rb - 1].iter().copied().product();
    let a_mat = input.reshape(&[m, k])?;
    let b_mat = other.reshape(&[n, k])?.transpose(0, 1)?;
    let prod = a_mat.matmul(&b_mat)?;
    if prod.dims() == out_dims.as_slice() {
        Ok(prod)
    } else {
        prod.reshape(&out_dims)
    }
}

/// Outer-product multiply-add `beta * input + alpha * outer(vec1, vec2)` with `beta == 0.0`
/// short-circuiting so NaNs in `input` do not pollute the output, matching `torch.addr`.
pub fn addr(
    input: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: f64,
    alpha: f64,
) -> FireResult<Tensor> {
    validate_same_device("addr", input, vec1)?;
    validate_same_device("addr", vec1, vec2)?;
    if vec1.rank() != 1 || vec2.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "addr(): expected 1D vec1 and vec2, got {} and {}",
            vec1.shape(),
            vec2.shape()
        )));
    }
    let is_complex =
        input.dtype().is_complex() || vec1.dtype().is_complex() || vec2.dtype().is_complex();
    validate_same_dtype("addr", input, vec1)?;
    validate_same_dtype("addr", vec1, vec2)?;
    if !is_complex {
        validate_float_dtype("addr", input)?;
    }
    let outer_shape = Shape::try_new(&[vec1.dims()[0], vec2.dims()[0]])?;
    let bcast = Shape::broadcast(input.shape(), &outer_shape)?;
    if bcast != outer_shape {
        return Err(FireError::ShapeMismatch(format!(
            "addr(): input shape {} cannot broadcast to outer product shape {outer_shape}",
            input.shape()
        )));
    }

    let prod = if is_complex {
        vec1.unsqueeze(1)?.mul(&vec2.unsqueeze(0)?)?
    } else {
        vec1.outer(vec2)?
    };
    let rhs = scale_tensor_f64(&prod, alpha)?;
    if beta == 0.0 {
        if is_grad_enabled() && input.requires_grad() {
            let node = ZeroBiasKeepRhsBackward {
                state: SavedSlot::new((input.clone(), rhs.clone())),
            };
            return Ok(rhs.attach_grad_fn(Arc::new(node)));
        }
        return Ok(rhs);
    }
    let lhs = scale_tensor_f64(input, beta)?;
    lhs.add(&rhs)
}

/// Computes the condensed 1-D vector (`[N*(N-1)/2]`) of pairwise `L_p` distances between every
/// pair of rows `(i, j)` (`i < j`) of 2-D floating-point matrix `input` (`[N, D]`), matching
/// `torch.nn.functional.pdist`.
///
/// Reuses `input.cdist(input, p)` plus differentiable upper-triangle extraction so both forward
/// and backward (including `create_graph = true`) run natively on CPU and OpenCL iGPU with zero
/// host CPU fallback.
pub fn pdist(input: &Tensor, p: f64) -> FireResult<Tensor> {
    validate_float_dtype("pdist", input)?;
    if input.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "pdist(): expected a 2D tensor [N, D], got {}",
            input.shape()
        )));
    }
    if p.is_nan() || p < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "pdist(): p must be >= 0.0, got {p}"
        )));
    }

    let n = input.dims()[0];
    let nn = n
        .checked_mul(n)
        .ok_or_else(|| FireError::InvalidArgument("pdist(): N * N overflow".into()))?;
    let num_pairs = if n < 2 {
        0
    } else {
        n.checked_mul(n - 1)
            .ok_or_else(|| FireError::InvalidArgument("pdist(): pair count overflow".into()))?
            / 2
    };

    let dev = input.device();
    let idx = if dev == Device::Meta || num_pairs == 0 {
        Tensor::zeros(&[num_pairs], DType::I32, dev)?
    } else if nn <= i32::MAX as usize {
        let mut flat_indices = Vec::with_capacity(num_pairs);
        for i in 0..n {
            let row_base = i * n;
            for j in (i + 1)..n {
                flat_indices.push((row_base + j) as i32);
            }
        }
        Tensor::from_i32(&flat_indices, &[num_pairs], dev)?
    } else {
        let mut flat_indices = Vec::with_capacity(num_pairs);
        for i in 0..n {
            let row_base = i * n;
            for j in (i + 1)..n {
                flat_indices.push((row_base + j) as i64);
            }
        }
        Tensor::from_i64(&flat_indices, &[num_pairs], dev)?
    };

    let dist_mat = input.cdist(input, p)?;
    dist_mat.reshape(&[nn])?.take_along_dim(&idx, 0)
}

impl Tensor {
    /// Strict 3-D batched matrix multiplication matching `torch.bmm`.
    pub fn bmm(&self, mat2: &Tensor) -> FireResult<Tensor> {
        bmm(self, mat2)
    }

    /// Batched matrix multiply-add matching `torch.baddbmm`.
    pub fn baddbmm(
        &self,
        batch1: &Tensor,
        batch2: &Tensor,
        beta: f64,
        alpha: f64,
    ) -> FireResult<Tensor> {
        baddbmm(self, batch1, batch2, beta, alpha)
    }

    /// Strict 2-D matrix multiplication matching `torch.mm`.
    pub fn mm(&self, mat2: &Tensor) -> FireResult<Tensor> {
        mm(self, mat2)
    }

    /// Strict 2-D matrix-vector product matching `torch.mv`.
    pub fn mv(&self, vec: &Tensor) -> FireResult<Tensor> {
        mv(self, vec)
    }

    /// Strict 1-D unconjugated dot product matching `torch.dot`.
    pub fn dot(&self, other: &Tensor) -> FireResult<Tensor> {
        dot(self, other)
    }

    /// Strict 1-D Hermitian inner product matching `torch.vdot`.
    pub fn vdot(&self, other: &Tensor) -> FireResult<Tensor> {
        vdot(self, other)
    }

    /// Generalized last-dimension inner product matching `torch.inner`.
    pub fn inner(&self, other: &Tensor) -> FireResult<Tensor> {
        inner(self, other)
    }

    /// Outer-product multiply-add matching `torch.addr`.
    pub fn addr(&self, vec1: &Tensor, vec2: &Tensor, beta: f64, alpha: f64) -> FireResult<Tensor> {
        addr(self, vec1, vec2, beta, alpha)
    }

    /// Condensed 1-D pairwise `L_p` distances matching `torch.nn.functional.pdist`.
    pub fn pdist(&self, p: f64) -> FireResult<Tensor> {
        pdist(self, p)
    }
}
