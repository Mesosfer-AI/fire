//! Multi-tensor PyTorch-compatible `_foreach_*` and `_foreach_*_` operations with
//! atomic pre-validation before any in-place mutation and zero CPU fallback on `Device::Igpu`.

use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::no_grad;
use crate::ops::{scalar_const_f64_like, validate_float_dtype};
use crate::tensor::Tensor;

fn validate_unary_float_list(op: &str, tensors: &[Tensor], inplace: bool) -> FireResult<()> {
    for (i, t) in tensors.iter().enumerate() {
        if inplace {
            t.ensure_inplace_allowed(op)?;
        }
        validate_float_dtype(op, t).map_err(|_| {
            FireError::DTypeMismatch(format!(
                "{op}: tensor[{i}] expected floating-point dtype, got {}",
                t.dtype()
            ))
        })?;
    }
    Ok(())
}

fn validate_binary_float_lists(
    op: &str,
    a: &[Tensor],
    b: &[Tensor],
    inplace: bool,
) -> FireResult<()> {
    if a.len() != b.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: tensor lists must have the same length, got {} and {}",
            a.len(),
            b.len()
        )));
    }
    for (i, (ta, tb)) in a.iter().zip(b.iter()).enumerate() {
        if inplace {
            ta.ensure_inplace_allowed(op)?;
        }
        if ta.device() != tb.device() {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: pair {i} device mismatch ({} vs {})",
                ta.device(),
                tb.device()
            )));
        }
        if !ta.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: pair {i} lhs expected floating-point dtype, got {}",
                ta.dtype()
            )));
        }
        if !tb.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: pair {i} rhs expected floating-point dtype, got {}",
                tb.dtype()
            )));
        }
        if ta.dtype() != tb.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: pair {i} dtype mismatch ({} vs {})",
                ta.dtype(),
                tb.dtype()
            )));
        }
        let bcast = Shape::broadcast(ta.shape(), tb.shape()).map_err(|_| {
            FireError::ShapeMismatch(format!(
                "{op}: pair {i} shape mismatch ({} vs {})",
                ta.shape(),
                tb.shape()
            ))
        })?;
        if inplace && bcast != *ta.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: pair {i} rhs shape {} cannot broadcast in-place into lhs shape {}",
                tb.shape(),
                ta.shape()
            )));
        }
    }
    Ok(())
}

fn validate_ternary_float_lists(
    op: &str,
    start: &[Tensor],
    end: &[Tensor],
    weights: &[Tensor],
    inplace: bool,
) -> FireResult<()> {
    if start.len() != end.len() || start.len() != weights.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: tensor lists must have the same length, got {}, {}, and {}",
            start.len(),
            end.len(),
            weights.len()
        )));
    }
    for (i, ((s, e), w)) in start.iter().zip(end.iter()).zip(weights.iter()).enumerate() {
        if inplace {
            s.ensure_inplace_allowed(op)?;
        }
        if s.device() != e.device() || s.device() != w.device() {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: triple {i} device mismatch ({}, {}, {})",
                s.device(),
                e.device(),
                w.device()
            )));
        }
        if !s.dtype().is_floating_point()
            || !e.dtype().is_floating_point()
            || !w.dtype().is_floating_point()
        {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: triple {i} expected floating-point dtypes, got {}, {}, {}",
                s.dtype(),
                e.dtype(),
                w.dtype()
            )));
        }
        if s.dtype() != e.dtype() || s.dtype() != w.dtype() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: triple {i} dtype mismatch ({}, {}, {})",
                s.dtype(),
                e.dtype(),
                w.dtype()
            )));
        }
        let se = Shape::broadcast(s.shape(), e.shape()).map_err(|_| {
            FireError::ShapeMismatch(format!(
                "{op}: triple {i} shape mismatch ({} vs {})",
                s.shape(),
                e.shape()
            ))
        })?;
        let out = Shape::broadcast(&se, w.shape()).map_err(|_| {
            FireError::ShapeMismatch(format!(
                "{op}: triple {i} weight shape {} incompatible with {}",
                w.shape(),
                se
            ))
        })?;
        if inplace && out != *s.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: triple {i} broadcast shape {out} cannot write in-place into {}",
                s.shape()
            )));
        }
    }
    Ok(())
}

fn validate_copy_lists(dst: &[Tensor], src: &[Tensor]) -> FireResult<()> {
    if dst.len() != src.len() {
        return Err(FireError::InvalidArgument(format!(
            "foreach_copy_: tensor lists must have the same length, got {} and {}",
            dst.len(),
            src.len()
        )));
    }
    for (i, (d, s)) in dst.iter().zip(src.iter()).enumerate() {
        d.ensure_inplace_allowed("foreach_copy_")?;
        if s.device() == Device::Meta && d.device() != Device::Meta {
            return Err(FireError::InvalidArgument(format!(
                "foreach_copy_: pair {i} cannot copy Meta tensor into materialized {} tensor",
                d.device()
            )));
        }
        let bcast = Shape::broadcast(d.shape(), s.shape()).map_err(|_| {
            FireError::ShapeMismatch(format!(
                "foreach_copy_: pair {i} shape mismatch ({} vs {})",
                d.shape(),
                s.shape()
            ))
        })?;
        if bcast != *d.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "foreach_copy_: pair {i} src shape {} cannot broadcast into dst shape {}",
                s.shape(),
                d.shape()
            )));
        }
    }
    Ok(())
}

fn add_list_one(a: &Tensor, b: &Tensor, alpha: f64) -> FireResult<Tensor> {
    if alpha == 1.0 {
        a.add(b)
    } else if alpha == -1.0 {
        a.sub(b)
    } else {
        let scale = scalar_const_f64_like(alpha, b)?;
        a.add(&b.mul(&scale)?)
    }
}

fn sub_list_one(a: &Tensor, b: &Tensor, alpha: f64) -> FireResult<Tensor> {
    if alpha == 1.0 {
        a.sub(b)
    } else if alpha == -1.0 {
        a.add(b)
    } else {
        let scale = scalar_const_f64_like(alpha, b)?;
        a.sub(&b.mul(&scale)?)
    }
}

fn add_scaled_inplace_one(a: &Tensor, b: &Tensor, signed_alpha: f64) -> FireResult<()> {
    if matches!(a.dtype(), DType::F32 | DType::F16 | DType::BF16) {
        a.add_scaled_(b, signed_alpha as f32)
    } else {
        no_grad(|| {
            let res = add_list_one(a, b, signed_alpha)?;
            a.copy_(&res)
        })
    }
}

/// Out-of-place scalar addition `out[i] = tensors[i] + scalar`.
pub fn foreach_add_scalar(tensors: &[Tensor], scalar: f64) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_add_scalar", tensors, false)?;
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let s = scalar_const_f64_like(scalar, t)?;
        out.push(t.add(&s)?);
    }
    Ok(out)
}

/// In-place scalar addition `tensors[i] += scalar` with atomic pre-validation.
pub fn foreach_add_scalar_(tensors: &[Tensor], scalar: f64) -> FireResult<()> {
    validate_unary_float_list("foreach_add_scalar_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let s = scalar_const_f64_like(scalar, t)?;
            let res = t.add(&s)?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place scalar multiplication `out[i] = tensors[i] * scalar`.
pub fn foreach_mul_scalar(tensors: &[Tensor], scalar: f64) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_mul_scalar", tensors, false)?;
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let s = scalar_const_f64_like(scalar, t)?;
        out.push(t.mul(&s)?);
    }
    Ok(out)
}

/// In-place scalar multiplication `tensors[i] *= scalar` with atomic pre-validation.
pub fn foreach_mul_scalar_(tensors: &[Tensor], scalar: f64) -> FireResult<()> {
    validate_unary_float_list("foreach_mul_scalar_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let s = scalar_const_f64_like(scalar, t)?;
            let res = t.mul(&s)?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place scalar division `out[i] = tensors[i] / scalar`.
pub fn foreach_div_scalar(tensors: &[Tensor], scalar: f64) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_div_scalar", tensors, false)?;
    let mut out = Vec::with_capacity(tensors.len());
    for t in tensors {
        let s = scalar_const_f64_like(scalar, t)?;
        out.push(t.div(&s)?);
    }
    Ok(out)
}

/// In-place scalar division `tensors[i] /= scalar` with atomic pre-validation.
pub fn foreach_div_scalar_(tensors: &[Tensor], scalar: f64) -> FireResult<()> {
    validate_unary_float_list("foreach_div_scalar_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let s = scalar_const_f64_like(scalar, t)?;
            let res = t.div(&s)?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place scaled list addition `out[i] = a[i] + alpha * b[i]`.
pub fn foreach_add_list(a: &[Tensor], b: &[Tensor], alpha: f64) -> FireResult<Vec<Tensor>> {
    validate_binary_float_lists("foreach_add_list", a, b, false)?;
    let mut out = Vec::with_capacity(a.len());
    for (ta, tb) in a.iter().zip(b.iter()) {
        out.push(add_list_one(ta, tb, alpha)?);
    }
    Ok(out)
}

/// In-place scaled list addition `a[i] += alpha * b[i]` with atomic pre-validation.
pub fn foreach_add_list_(a: &[Tensor], b: &[Tensor], alpha: f64) -> FireResult<()> {
    validate_binary_float_lists("foreach_add_list_", a, b, true)?;
    for (ta, tb) in a.iter().zip(b.iter()) {
        add_scaled_inplace_one(ta, tb, alpha)?;
    }
    Ok(())
}

/// Out-of-place scaled list subtraction `out[i] = a[i] - alpha * b[i]`.
pub fn foreach_sub_list(a: &[Tensor], b: &[Tensor], alpha: f64) -> FireResult<Vec<Tensor>> {
    validate_binary_float_lists("foreach_sub_list", a, b, false)?;
    let mut out = Vec::with_capacity(a.len());
    for (ta, tb) in a.iter().zip(b.iter()) {
        out.push(sub_list_one(ta, tb, alpha)?);
    }
    Ok(out)
}

/// In-place scaled list subtraction `a[i] -= alpha * b[i]` with atomic pre-validation.
pub fn foreach_sub_list_(a: &[Tensor], b: &[Tensor], alpha: f64) -> FireResult<()> {
    validate_binary_float_lists("foreach_sub_list_", a, b, true)?;
    for (ta, tb) in a.iter().zip(b.iter()) {
        add_scaled_inplace_one(ta, tb, -alpha)?;
    }
    Ok(())
}

/// Out-of-place list multiplication `out[i] = a[i] * b[i]`.
pub fn foreach_mul_list(a: &[Tensor], b: &[Tensor]) -> FireResult<Vec<Tensor>> {
    validate_binary_float_lists("foreach_mul_list", a, b, false)?;
    let mut out = Vec::with_capacity(a.len());
    for (ta, tb) in a.iter().zip(b.iter()) {
        out.push(ta.mul(tb)?);
    }
    Ok(out)
}

/// In-place list multiplication `a[i] *= b[i]` with atomic pre-validation.
pub fn foreach_mul_list_(a: &[Tensor], b: &[Tensor]) -> FireResult<()> {
    validate_binary_float_lists("foreach_mul_list_", a, b, true)?;
    no_grad(|| {
        for (ta, tb) in a.iter().zip(b.iter()) {
            let res = ta.mul(tb)?;
            ta.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place list division `out[i] = a[i] / b[i]`.
pub fn foreach_div_list(a: &[Tensor], b: &[Tensor]) -> FireResult<Vec<Tensor>> {
    validate_binary_float_lists("foreach_div_list", a, b, false)?;
    let mut out = Vec::with_capacity(a.len());
    for (ta, tb) in a.iter().zip(b.iter()) {
        out.push(ta.div(tb)?);
    }
    Ok(out)
}

/// In-place list division `a[i] /= b[i]` with atomic pre-validation.
pub fn foreach_div_list_(a: &[Tensor], b: &[Tensor]) -> FireResult<()> {
    validate_binary_float_lists("foreach_div_list_", a, b, true)?;
    no_grad(|| {
        for (ta, tb) in a.iter().zip(b.iter()) {
            let res = ta.div(tb)?;
            ta.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place scalar linear interpolation `out[i] = lerp(start[i], end[i], weight)`.
pub fn foreach_lerp_scalar(
    start: &[Tensor],
    end: &[Tensor],
    weight: f64,
) -> FireResult<Vec<Tensor>> {
    validate_binary_float_lists("foreach_lerp_scalar", start, end, false)?;
    let mut out = Vec::with_capacity(start.len());
    for (s, e) in start.iter().zip(end.iter()) {
        out.push(s.lerp_scalar(e, weight)?);
    }
    Ok(out)
}

/// In-place scalar linear interpolation `start[i] = lerp(start[i], end[i], weight)`
/// with atomic pre-validation.
pub fn foreach_lerp_scalar_(start: &[Tensor], end: &[Tensor], weight: f64) -> FireResult<()> {
    validate_binary_float_lists("foreach_lerp_scalar_", start, end, true)?;
    no_grad(|| {
        for (s, e) in start.iter().zip(end.iter()) {
            let res = s.lerp_scalar(e, weight)?;
            s.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place tensor-weighted linear interpolation `out[i] = lerp(start[i], end[i], weights[i])`.
pub fn foreach_lerp_list(
    start: &[Tensor],
    end: &[Tensor],
    weights: &[Tensor],
) -> FireResult<Vec<Tensor>> {
    validate_ternary_float_lists("foreach_lerp_list", start, end, weights, false)?;
    let mut out = Vec::with_capacity(start.len());
    for ((s, e), w) in start.iter().zip(end.iter()).zip(weights.iter()) {
        out.push(s.lerp_tensor(e, w)?);
    }
    Ok(out)
}

/// In-place tensor-weighted linear interpolation `start[i] = lerp(start[i], end[i], weights[i])`
/// with atomic pre-validation.
pub fn foreach_lerp_list_(start: &[Tensor], end: &[Tensor], weights: &[Tensor]) -> FireResult<()> {
    validate_ternary_float_lists("foreach_lerp_list_", start, end, weights, true)?;
    no_grad(|| {
        for ((s, e), w) in start.iter().zip(end.iter()).zip(weights.iter()) {
            let res = s.lerp_tensor(e, w)?;
            s.copy_(&res)?;
        }
        Ok(())
    })
}

/// In-place multi-tensor copy `dst[i].copy_(src[i])` with atomic pre-validation.
pub fn foreach_copy_(dst: &[Tensor], src: &[Tensor]) -> FireResult<()> {
    validate_copy_lists(dst, src)?;
    no_grad(|| {
        for (d, s) in dst.iter().zip(src.iter()) {
            d.copy_(s)?;
        }
        Ok(())
    })
}

/// In-place zero-fill `tensors[i].zero_()` across all tensors with atomic pre-validation.
pub fn foreach_zero_(tensors: &[Tensor]) -> FireResult<()> {
    for t in tensors {
        t.ensure_inplace_allowed("foreach_zero_")?;
    }
    no_grad(|| {
        for t in tensors {
            t.zero_()?;
        }
        Ok(())
    })
}

/// Out-of-place elementwise negation `out[i] = -tensors[i]`.
pub fn foreach_neg(tensors: &[Tensor]) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_neg", tensors, false)?;
    tensors.iter().map(Tensor::neg).collect()
}

/// In-place elementwise negation `tensors[i] = -tensors[i]` with atomic pre-validation.
pub fn foreach_neg_(tensors: &[Tensor]) -> FireResult<()> {
    validate_unary_float_list("foreach_neg_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let res = t.neg()?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place elementwise absolute value `out[i] = |tensors[i]|`.
pub fn foreach_abs(tensors: &[Tensor]) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_abs", tensors, false)?;
    tensors.iter().map(Tensor::abs).collect()
}

/// In-place elementwise absolute value `tensors[i] = |tensors[i]|` with atomic pre-validation.
pub fn foreach_abs_(tensors: &[Tensor]) -> FireResult<()> {
    validate_unary_float_list("foreach_abs_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let res = t.abs()?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place elementwise square root `out[i] = sqrt(tensors[i])`.
pub fn foreach_sqrt(tensors: &[Tensor]) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_sqrt", tensors, false)?;
    tensors.iter().map(Tensor::sqrt).collect()
}

/// In-place elementwise square root `tensors[i] = sqrt(tensors[i])` with atomic pre-validation.
pub fn foreach_sqrt_(tensors: &[Tensor]) -> FireResult<()> {
    validate_unary_float_list("foreach_sqrt_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let res = t.sqrt()?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place elementwise reciprocal `out[i] = 1 / tensors[i]`.
pub fn foreach_reciprocal(tensors: &[Tensor]) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_reciprocal", tensors, false)?;
    tensors.iter().map(Tensor::reciprocal).collect()
}

/// In-place elementwise reciprocal `tensors[i] = 1 / tensors[i]` with atomic pre-validation.
pub fn foreach_reciprocal_(tensors: &[Tensor]) -> FireResult<()> {
    validate_unary_float_list("foreach_reciprocal_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let res = t.reciprocal()?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place lower-bound clamp `out[i] = clamp(tensors[i], min=Some(min))`.
pub fn foreach_clamp_min(tensors: &[Tensor], min: f64) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_clamp_min", tensors, false)?;
    tensors.iter().map(|t| t.clamp(Some(min), None)).collect()
}

/// In-place lower-bound clamp `tensors[i] = max(tensors[i], min)` with atomic pre-validation.
pub fn foreach_clamp_min_(tensors: &[Tensor], min: f64) -> FireResult<()> {
    validate_unary_float_list("foreach_clamp_min_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let res = t.clamp(Some(min), None)?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Out-of-place upper-bound clamp `out[i] = clamp(tensors[i], max=Some(max))`.
pub fn foreach_clamp_max(tensors: &[Tensor], max: f64) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_clamp_max", tensors, false)?;
    tensors.iter().map(|t| t.clamp(None, Some(max))).collect()
}

/// In-place upper-bound clamp `tensors[i] = min(tensors[i], max)` with atomic pre-validation.
pub fn foreach_clamp_max_(tensors: &[Tensor], max: f64) -> FireResult<()> {
    validate_unary_float_list("foreach_clamp_max_", tensors, true)?;
    no_grad(|| {
        for t in tensors {
            let res = t.clamp(None, Some(max))?;
            t.copy_(&res)?;
        }
        Ok(())
    })
}

/// Computes per-tensor Lp / Inf vector norms `out[i] = vector_norm(tensors[i], ord)`
/// matching PyTorch `torch._foreach_norm`.
pub fn foreach_norm(tensors: &[Tensor], ord: f64) -> FireResult<Vec<Tensor>> {
    validate_unary_float_list("foreach_norm", tensors, false)?;
    if ord < 0.0 || ord == f64::INFINITY {
        for (i, t) in tensors.iter().enumerate() {
            if t.numel() == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "foreach_norm: cannot compute norm with ord={ord} on empty tensor[{i}]"
                )));
            }
        }
    }
    tensors
        .iter()
        .map(|t| t.vector_norm(ord, &[], false))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(
                (a - e).abs() <= tol,
                "idx {i}: actual {a} != expected {e} (tol {tol})"
            );
        }
    }

    #[test]
    fn foreach_scalar_and_list_ops_cpu() {
        let a0 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu).unwrap();
        let a1 = Tensor::from_f32(&[-4.0, 9.0], &[2], Device::Cpu).unwrap();
        let b0 = Tensor::from_f32(&[2.0, 4.0, 6.0], &[3], Device::Cpu).unwrap();
        let b1 = Tensor::from_f32(&[1.0, 3.0], &[2], Device::Cpu).unwrap();

        let add_s = foreach_add_scalar(&[a0.clone(), a1.clone()], 2.5).unwrap();
        assert_close(&add_s[0].to_f32_vec().unwrap(), &[3.5, 4.5, 5.5], 1e-6);
        assert_close(&add_s[1].to_f32_vec().unwrap(), &[-1.5, 11.5], 1e-6);

        let mul_s = foreach_mul_scalar(&[a0.clone(), a1.clone()], 2.0).unwrap();
        assert_close(&mul_s[0].to_f32_vec().unwrap(), &[2.0, 4.0, 6.0], 1e-6);
        assert_close(&mul_s[1].to_f32_vec().unwrap(), &[-8.0, 18.0], 1e-6);

        let add_l =
            foreach_add_list(&[a0.clone(), a1.clone()], &[b0.clone(), b1.clone()], 0.5).unwrap();
        assert_close(&add_l[0].to_f32_vec().unwrap(), &[2.0, 4.0, 6.0], 1e-6);
        assert_close(&add_l[1].to_f32_vec().unwrap(), &[-3.5, 10.5], 1e-6);

        let sub_l =
            foreach_sub_list(&[a0.clone(), a1.clone()], &[b0.clone(), b1.clone()], 0.5).unwrap();
        assert_close(&sub_l[0].to_f32_vec().unwrap(), &[0.0, 0.0, 0.0], 1e-6);
        assert_close(&sub_l[1].to_f32_vec().unwrap(), &[-4.5, 7.5], 1e-6);

        let mul_l = foreach_mul_list(&[a0.clone(), a1.clone()], &[b0.clone(), b1.clone()]).unwrap();
        assert_close(&mul_l[0].to_f32_vec().unwrap(), &[2.0, 8.0, 18.0], 1e-6);
        assert_close(&mul_l[1].to_f32_vec().unwrap(), &[-4.0, 27.0], 1e-6);

        let div_l = foreach_div_list(&[b0.clone(), b1.clone()], &[a0.clone(), b1.clone()]).unwrap();
        assert_close(&div_l[0].to_f32_vec().unwrap(), &[2.0, 2.0, 2.0], 1e-6);
        assert_close(&div_l[1].to_f32_vec().unwrap(), &[1.0, 1.0], 1e-6);

        let lerp_s =
            foreach_lerp_scalar(std::slice::from_ref(&a0), std::slice::from_ref(&b0), 0.25)
                .unwrap();
        assert_close(&lerp_s[0].to_f32_vec().unwrap(), &[1.25, 2.5, 3.75], 1e-6);

        let w0 = Tensor::from_f32(&[0.0, 0.5, 1.0], &[3], Device::Cpu).unwrap();
        let lerp_l =
            foreach_lerp_list(std::slice::from_ref(&a0), std::slice::from_ref(&b0), &[w0]).unwrap();
        assert_close(&lerp_l[0].to_f32_vec().unwrap(), &[1.0, 3.0, 6.0], 1e-6);
    }

    #[test]
    fn foreach_inplace_unary_clamp_copy_zero_norm() {
        let t0 = Tensor::from_f32(&[-4.0, 1.0, 9.0], &[3], Device::Cpu).unwrap();
        let t1 = Tensor::from_f32(&[3.0, -4.0], &[2], Device::Cpu).unwrap();

        let norms_l2 = foreach_norm(&[t0.clone(), t1.clone()], 2.0).unwrap();
        assert!((norms_l2[0].item_f32().unwrap() - (98.0f32).sqrt()).abs() < 1e-5);
        assert!((norms_l2[1].item_f32().unwrap() - 5.0).abs() < 1e-5);

        let norms_inf = foreach_norm(&[t0.clone(), t1.clone()], f64::INFINITY).unwrap();
        assert_eq!(norms_inf[0].item_f32().unwrap(), 9.0);
        assert_eq!(norms_inf[1].item_f32().unwrap(), 4.0);

        foreach_abs_(&[t0.clone(), t1.clone()]).unwrap();
        assert_close(&t0.to_f32_vec().unwrap(), &[4.0, 1.0, 9.0], 1e-6);
        assert_close(&t1.to_f32_vec().unwrap(), &[3.0, 4.0], 1e-6);

        foreach_sqrt_(std::slice::from_ref(&t0)).unwrap();
        assert_close(&t0.to_f32_vec().unwrap(), &[2.0, 1.0, 3.0], 1e-6);

        foreach_neg_(std::slice::from_ref(&t0)).unwrap();
        assert_close(&t0.to_f32_vec().unwrap(), &[-2.0, -1.0, -3.0], 1e-6);

        foreach_clamp_min_(std::slice::from_ref(&t0), -1.5).unwrap();
        assert_close(&t0.to_f32_vec().unwrap(), &[-1.5, -1.0, -1.5], 1e-6);

        foreach_clamp_max_(std::slice::from_ref(&t1), 3.5).unwrap();
        assert_close(&t1.to_f32_vec().unwrap(), &[3.0, 3.5], 1e-6);

        foreach_reciprocal_(std::slice::from_ref(&t0)).unwrap();
        assert_close(
            &t0.to_f32_vec().unwrap(),
            &[-1.0 / 1.5, -1.0, -1.0 / 1.5],
            1e-5,
        );

        let dst = Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap();
        foreach_copy_(std::slice::from_ref(&dst), std::slice::from_ref(&t1)).unwrap();
        assert_close(&dst.to_f32_vec().unwrap(), &[3.0, 3.5], 1e-6);

        foreach_zero_(&[dst.clone(), t1.clone()]).unwrap();
        assert_close(&dst.to_f32_vec().unwrap(), &[0.0, 0.0], 1e-6);
        assert_close(&t1.to_f32_vec().unwrap(), &[0.0, 0.0], 1e-6);
    }

    #[test]
    fn foreach_atomic_prevalidation_never_mutates_prefix_on_error() {
        let a0 = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
        let a1 = Tensor::from_f32(&[3.0, 4.0], &[2], Device::Cpu).unwrap();
        let b0 = Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu).unwrap();
        let bad_shape = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Cpu).unwrap();
        let bad_dtype = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu).unwrap();
        let bad_dev = Tensor::zeros(&[2], DType::F32, Device::Meta).unwrap();
        let bad_int = Tensor::from_i32(&[1, 2], &[2], Device::Cpu).unwrap();

        let v0 = a0.storage_version();

        // List length mismatch
        assert!(matches!(
            foreach_add_list_(&[a0.clone(), a1.clone()], std::slice::from_ref(&b0), 1.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(a0.storage_version(), v0);
        assert_close(&a0.to_f32_vec().unwrap(), &[1.0, 2.0], 1e-6);

        // Pair 1 shape mismatch must not mutate pair 0
        assert!(matches!(
            foreach_add_list_(
                &[a0.clone(), a1.clone()],
                &[b0.clone(), bad_shape.clone()],
                1.0
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        assert_eq!(a0.storage_version(), v0);
        assert_close(&a0.to_f32_vec().unwrap(), &[1.0, 2.0], 1e-6);

        // Pair 1 dtype mismatch must not mutate pair 0
        assert!(matches!(
            foreach_mul_list_(&[a0.clone(), a1.clone()], &[b0.clone(), bad_dtype]),
            Err(FireError::DTypeMismatch(_))
        ));
        assert_eq!(a0.storage_version(), v0);

        // Pair 1 device mismatch must not mutate pair 0
        assert!(matches!(
            foreach_div_list_(&[a0.clone(), a1.clone()], &[b0.clone(), bad_dev.clone()]),
            Err(FireError::DeviceMismatch(_))
        ));
        assert_eq!(a0.storage_version(), v0);

        // Unary element 1 invalid dtype must not mutate element 0
        assert!(matches!(
            foreach_mul_scalar_(&[a0.clone(), bad_int], 5.0),
            Err(FireError::DTypeMismatch(_))
        ));
        assert_eq!(a0.storage_version(), v0);

        // Copy pair 1 Meta->CPU must not mutate pair 0
        assert!(matches!(
            foreach_copy_(&[a0.clone(), a1.clone()], &[b0.clone(), bad_dev]),
            Err(FireError::InvalidArgument(_))
        ));
        assert_eq!(a0.storage_version(), v0);

        // Copy pair 1 shape mismatch must not mutate pair 0
        assert!(matches!(
            foreach_copy_(&[a0.clone(), a1.clone()], &[b0, bad_shape]),
            Err(FireError::ShapeMismatch(_))
        ));
        assert_eq!(a0.storage_version(), v0);
    }

    #[test]
    fn foreach_igpu_zero_cpu_fallback() {
        if !fire_backend::igpu_is_available() {
            return;
        }
        let a0 = Tensor::from_f32(&[1.0, -2.0, 3.0, -4.0], &[2, 2], Device::Igpu).unwrap();
        let a1 = Tensor::from_f32(&[4.0, 9.0, 16.0], &[3], Device::Igpu).unwrap();
        let b0 = Tensor::from_f32(&[0.5, 1.5, -0.5, 2.5], &[2, 2], Device::Igpu).unwrap();
        let b1 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[3], Device::Igpu).unwrap();

        let before = fire_backend::execution_stats().cpu_fallback_ops;
        foreach_mul_scalar_(&[a0.clone(), a1.clone()], 1.5).unwrap();
        foreach_div_scalar_(&[a0.clone(), a1.clone()], 1.5).unwrap();
        foreach_add_list_(&[a0.clone(), a1.clone()], &[b0.clone(), b1.clone()], 0.5).unwrap();
        let _ =
            foreach_lerp_scalar(std::slice::from_ref(&a0), std::slice::from_ref(&b0), 0.3).unwrap();
        foreach_clamp_min_(&[a0.clone(), a1.clone()], 0.0).unwrap();
        let _ = foreach_norm(&[a0, a1], f64::INFINITY).unwrap();
        let after = fire_backend::execution_stats().cpu_fallback_ops;
        assert_eq!(
            after, before,
            "foreach ops on Device::Igpu must have zero CPU fallbacks"
        );
    }

    #[test]
    fn foreach_inplace_rejects_requires_grad_atomically_across_all_16_ops() -> FireResult<()> {
        let ok = Tensor::from_f32(&[4.0, 9.0], &[2], Device::Cpu)?;
        let leaf = Tensor::from_f32(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let leaf_view = leaf.narrow(0, 0, 2)?;
        let non_leaf = leaf.mul(&leaf)?;
        let rhs0 = Tensor::from_f32(&[2.0, 3.0], &[2], Device::Cpu)?;
        let rhs1 = Tensor::from_f32(&[1.0, 1.0], &[2], Device::Cpu)?;
        let w0 = Tensor::from_f32(&[0.5, 0.5], &[2], Device::Cpu)?;
        let w1 = Tensor::from_f32(&[0.5, 0.5], &[2], Device::Cpu)?;
        let v0 = ok.storage_version();

        for target in [&leaf, &leaf_view, &non_leaf] {
            let pair = [ok.clone(), target.clone()];
            let rhs = [rhs0.clone(), rhs1.clone()];
            let ws = [w0.clone(), w1.clone()];

            assert!(matches!(
                foreach_add_scalar_(&pair, 1.0),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_mul_scalar_(&pair, 2.0),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_div_scalar_(&pair, 2.0),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_add_list_(&pair, &rhs, 1.0),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_sub_list_(&pair, &rhs, 1.0),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_mul_list_(&pair, &rhs),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_div_list_(&pair, &rhs),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_lerp_scalar_(&pair, &rhs, 0.5),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_lerp_list_(&pair, &rhs, &ws),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_copy_(&pair, &rhs),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_zero_(&pair),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_neg_(&pair),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_abs_(&pair),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_sqrt_(&pair),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_reciprocal_(&pair),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_clamp_min_(&pair, 0.0),
                Err(FireError::InvalidArgument(_))
            ));
            assert!(matches!(
                foreach_clamp_max_(&pair, 5.0),
                Err(FireError::InvalidArgument(_))
            ));
        }

        // Strict atomicity: element 0 (`ok`) was NEVER mutated by any rejected call.
        assert_eq!(ok.storage_version(), v0);
        assert_close(&ok.to_f32_vec()?, &[4.0, 9.0], 1e-6);

        // Inside `no_grad`, in-place foreach on `leaf` succeeds normally.
        no_grad(|| foreach_add_scalar_(std::slice::from_ref(&leaf), 1.0))?;
        assert_close(&leaf.to_f32_vec()?, &[2.0, 3.0], 1e-6);
        Ok(())
    }

    #[test]
    fn foreach_div_scalar_and_inplace_atomic_rejection() -> FireResult<()> {
        use fire_backend::StorageBuffer;
        use fire_types::Strides;

        use crate::autograd::inference_mode;
        use crate::storage::Storage;

        // 1. Out-of-place and in-place scalar division
        let t0 = Tensor::from_f32(&[4.0, -8.0, 12.0], &[3], Device::Cpu)?;
        let t1 = Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu)?;
        let out = foreach_div_scalar(&[t0.clone(), t1.clone()], 4.0)?;
        assert_close(&out[0].to_f32_vec()?, &[1.0, -2.0, 3.0], 1e-6);
        assert_close(&out[1].to_f32_vec()?, &[2.5, 5.0], 1e-6);
        // Inputs untouched by out-of-place call.
        assert_close(&t0.to_f32_vec()?, &[4.0, -8.0, 12.0], 1e-6);

        foreach_div_scalar_(&[t0.clone(), t1.clone()], 2.0)?;
        assert_close(&t0.to_f32_vec()?, &[2.0, -4.0, 6.0], 1e-6);
        assert_close(&t1.to_f32_vec()?, &[5.0, 10.0], 1e-6);

        // 2. Atomic rejection before mutating writable tensor 0:
        //    leaf requiring grad, non-leaf requiring grad, read-only external, inference, non-float
        let writable = Tensor::from_f32(&[8.0, 16.0], &[2], Device::Cpu)?;
        let v0 = writable.storage_version();

        let leaf_grad = Tensor::from_f32(&[2.0, 4.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let non_leaf = leaf_grad.mul(&leaf_grad)?;
        let inf_t = inference_mode(|| Tensor::from_f32(&[2.0, 4.0], &[2], Device::Cpu))?;
        let int_t = Tensor::from_i32(&[2, 4], &[2], Device::Cpu)?;

        let mut ro_bytes = Vec::with_capacity(8);
        for v in [2.0f32, 4.0] {
            ro_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let ro_storage =
            Storage::from_buffer_read_only(StorageBuffer::from_bytes(Device::Cpu, &ro_bytes)?);
        let readonly = Tensor::from_storage_with_meta(
            ro_storage,
            Shape::new(&[2]),
            Strides::new(&[1]),
            0,
            DType::F32,
        );

        assert!(matches!(
            foreach_div_scalar_(&[writable.clone(), leaf_grad], 2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            foreach_div_scalar_(&[writable.clone(), non_leaf], 2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            foreach_div_scalar_(&[writable.clone(), readonly], 2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            foreach_div_scalar_(&[writable.clone(), inf_t], 2.0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            foreach_div_scalar_(&[writable.clone(), int_t.clone()], 2.0),
            Err(FireError::DTypeMismatch(_))
        ));
        assert!(matches!(
            foreach_div_scalar(&[writable.clone(), int_t], 2.0),
            Err(FireError::DTypeMismatch(_))
        ));

        // Writable tensor 0 must NEVER have been mutated by any rejected call.
        assert_eq!(writable.storage_version(), v0);
        assert_close(&writable.to_f32_vec()?, &[8.0, 16.0], 1e-6);
        Ok(())
    }
}
