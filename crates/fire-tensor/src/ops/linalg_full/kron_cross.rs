use std::sync::Arc;

use fire_types::{DType, FireError, FireResult, Shape};

use super::check_non_inference_outputs;
use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Maximum interleaved rank handled by the differentiable `reshape -> mul -> reshape` graph path
/// (matches OpenCL iGPU native strided/broadcast kernel rank ceiling of 8).
const KRON_GRAPH_MAX_RANK: usize = 8;

/// Sums a real floating-point or complex tensor along a single axis `dim` (dropping `dim`).
fn kron_sum_axis(t: &Tensor, dim: usize) -> FireResult<Tensor> {
    if t.dtype().is_complex() {
        let re = crate::ops::complex_fft::real(t)?.sum_dim(dim as isize, false)?;
        let im = crate::ops::complex_fft::imag(t)?.sum_dim(dim as isize, false)?;
        crate::ops::complex_fft::complex(&re, &im)
    } else {
        t.sum_dim(dim as isize, false)
    }
}

/// Casts a Kronecker backward gradient back to the original input's dtype (real projection when a
/// real input was promoted to complex).
fn kron_cast_grad_back(grad: Tensor, orig_dtype: DType) -> FireResult<Tensor> {
    if grad.dtype() == orig_dtype {
        return Ok(grad);
    }
    if grad.dtype().is_complex() {
        if orig_dtype.is_complex() {
            let rdt = orig_dtype.real_dtype();
            let re = crate::ops::complex_fft::real(&grad)?.to_dtype(rdt)?;
            let im = crate::ops::complex_fft::imag(&grad)?.to_dtype(rdt)?;
            crate::ops::complex_fft::complex(&re, &im)
        } else {
            crate::ops::complex_fft::real(&grad)?.to_dtype(orig_dtype)
        }
    } else {
        grad.to_dtype(orig_dtype)
    }
}

/// Differentiable backward for high-rank (`2 * max_dim > KRON_GRAPH_MAX_RANK`) Kronecker products.
struct KronBackward {
    state: SavedSlot<(Tensor, Tensor, SavedTensor, SavedTensor)>,
    out_dtype: DType,
}

impl GradNode for KronBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(a, b, _, _)| vec![a.clone(), b.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (a_orig, b_orig, saved_a, saved_b) = self.state.get()?;
        let need_a = a_orig.requires_grad();
        let need_b = b_orig.requires_grad();
        if !need_a && !need_b {
            return Ok(vec![None, None]);
        }
        if grad_output.numel() == 0 {
            let ga = need_a.then(|| Tensor::zeros_like(&a_orig)).transpose()?;
            let gb = need_b.then(|| Tensor::zeros_like(&b_orig)).transpose()?;
            return Ok(vec![ga, gb]);
        }

        let max_dim = a_orig.rank().max(b_orig.rank());
        let pad_a = max_dim - a_orig.rank();
        let pad_b = max_dim - b_orig.rank();
        let mut interleaved = Vec::with_capacity(2 * max_dim);
        let mut a_shape = Vec::with_capacity(2 * max_dim);
        let mut b_shape = Vec::with_capacity(2 * max_dim);
        for i in 0..max_dim {
            let da = if i >= pad_a {
                a_orig.dims()[i - pad_a]
            } else {
                1
            };
            let db = if i >= pad_b {
                b_orig.dims()[i - pad_b]
            } else {
                1
            };
            interleaved.push(da);
            interleaved.push(db);
            a_shape.push(da);
            a_shape.push(1);
            b_shape.push(1);
            b_shape.push(db);
        }

        let g_res = grad_output.reshape(&interleaved)?;
        let is_complex = self.out_dtype.is_complex();

        let ga = if need_a {
            let b_val = crate::ops::longtail_ops::promote_tensor_dtype(
                saved_b.check_and_get()?,
                self.out_dtype,
            )?;
            let b_eff = if is_complex { b_val.conj()? } else { b_val };
            let mut acc = g_res.mul(&b_eff.reshape(&b_shape)?)?;
            for d in (0..max_dim).rev() {
                acc = kron_sum_axis(&acc, 2 * d + 1)?;
            }
            Some(kron_cast_grad_back(
                acc.reshape(a_orig.dims())?,
                a_orig.dtype(),
            )?)
        } else {
            None
        };

        let gb = if need_b {
            let a_val = crate::ops::longtail_ops::promote_tensor_dtype(
                saved_a.check_and_get()?,
                self.out_dtype,
            )?;
            let a_eff = if is_complex { a_val.conj()? } else { a_val };
            let mut acc = g_res.mul(&a_eff.reshape(&a_shape)?)?;
            for d in (0..max_dim).rev() {
                acc = kron_sum_axis(&acc, 2 * d)?;
            }
            Some(kron_cast_grad_back(
                acc.reshape(b_orig.dims())?,
                b_orig.dtype(),
            )?)
        } else {
            None
        };

        Ok(vec![ga, gb])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

/// Computes the N-D Kronecker product of `a` and `b` (left-padding the shorter rank with `1`s)
/// across float, complex, integer (including `I16`/`U16`/`U32`/`U64`), and `Bool` dtypes with
/// PyTorch-matching dtype promotion and full reverse/higher-order autograd, matching `torch.kron`.
pub fn kron(a: &Tensor, b: &Tensor) -> FireResult<Tensor> {
    validate_same_device("kron", a, b)?;

    let out_dtype = DType::promote(a.dtype(), b.dtype());
    let max_dim = a.rank().max(b.rank());
    let need_grad = is_grad_enabled()
        && out_dtype.supports_autograd()
        && (a.requires_grad() || b.requires_grad());

    if need_grad && 2 * max_dim <= KRON_GRAPH_MAX_RANK {
        let a_p = crate::ops::longtail_ops::promote_tensor_dtype(a, out_dtype)?;
        let b_p = crate::ops::longtail_ops::promote_tensor_dtype(b, out_dtype)?;
        if max_dim == 0 {
            return a_p.mul(&b_p);
        }

        let pad_a = max_dim - a_p.rank();
        let pad_b = max_dim - b_p.rank();
        let mut a_shape = Vec::with_capacity(2 * max_dim);
        let mut b_shape = Vec::with_capacity(2 * max_dim);
        let mut out_shape = Vec::with_capacity(max_dim);

        for i in 0..max_dim {
            let da = if i >= pad_a { a_p.dims()[i - pad_a] } else { 1 };
            let db = if i >= pad_b { b_p.dims()[i - pad_b] } else { 1 };
            a_shape.push(da);
            a_shape.push(1);
            b_shape.push(1);
            b_shape.push(db);
            let prod = da.checked_mul(db).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "kron: output dimension {i} overflow ({da} * {db})"
                ))
            })?;
            out_shape.push(prod);
        }
        let _ = Shape::try_new(&out_shape)?;

        return a_p
            .reshape(&a_shape)?
            .mul(&b_p.reshape(&b_shape)?)?
            .reshape(&out_shape);
    }

    let (out_shape, out_buf) =
        Tensor::with_two_views(a, b, |va, vb| fire_backend::run_kron(va, vb, out_dtype))?;
    let raw_out = Tensor::from_storage_buffer(out_buf, out_shape, out_dtype);
    if !need_grad {
        return Ok(raw_out);
    }
    check_non_inference_outputs("kron", &[&raw_out])?;
    let node = KronBackward {
        state: SavedSlot::new((
            a.clone(),
            b.clone(),
            SavedTensor::save(a)?,
            SavedTensor::save(b)?,
        )),
        out_dtype,
    };
    Ok(raw_out.attach_grad_fn(Arc::new(node)))
}

/// Computes the 3-element vector cross product `a x b` along `dim` with broadcast support,
/// rejecting dimensions whose size is not `3`, matching `torch.linalg.cross`.
pub fn cross(a: &Tensor, b: &Tensor, dim: isize) -> FireResult<Tensor> {
    validate_same_device("cross", a, b)?;
    validate_same_dtype("cross", a, b)?;
    validate_float_dtype("cross", a)?;

    let out_shape = Shape::broadcast(a.shape(), b.shape())?;
    let rank = out_shape.rank();
    if rank == 0 {
        return Err(FireError::InvalidArgument(
            "cross: inputs must have at least 1 dimension of size 3".into(),
        ));
    }
    let d = out_shape.resolve_dim(dim)?;

    // Verify that both inputs have explicit size 3 along the target axis (not broadcast from 1).
    let a_axis_size = if d < rank - a.rank() {
        1
    } else {
        a.dims()[d - (rank - a.rank())]
    };
    let b_axis_size = if d < rank - b.rank() {
        1
    } else {
        b.dims()[d - (rank - b.rank())]
    };
    if a_axis_size != 3 || b_axis_size != 3 {
        return Err(FireError::InvalidArgument(format!(
            "cross: dimension {dim} (resolved {d}) must have size 3 in both inputs, \
             got {a_axis_size} and {b_axis_size}"
        )));
    }

    let a_exp = a.expand(out_shape.dims())?;
    let b_exp = b.expand(out_shape.dims())?;
    let d_isize = d as isize;
    let a0 = a_exp.select(d_isize, 0)?;
    let a1 = a_exp.select(d_isize, 1)?;
    let a2 = a_exp.select(d_isize, 2)?;
    let b0 = b_exp.select(d_isize, 0)?;
    let b1 = b_exp.select(d_isize, 1)?;
    let b2 = b_exp.select(d_isize, 2)?;

    let c0 = a1.mul(&b2)?.sub(&a2.mul(&b1)?)?;
    let c1 = a2.mul(&b0)?.sub(&a0.mul(&b2)?)?;
    let c2 = a0.mul(&b1)?.sub(&a1.mul(&b0)?)?;
    Tensor::stack(&[&c0, &c1, &c2], d_isize)
}

impl Tensor {
    /// N-D Kronecker product (see [`kron`]).
    pub fn kron(&self, other: &Tensor) -> FireResult<Tensor> {
        kron(self, other)
    }

    /// 3-element vector cross product along `dim` (see [`cross`]).
    pub fn cross(&self, other: &Tensor, dim: isize) -> FireResult<Tensor> {
        cross(self, other, dim)
    }
}
