//! Backend dispatch for `fire.special` (CPU + OpenCL iGPU + Meta).
//!
//! Dispatches all `SpecialUnaryOp`, `logit`, `polygamma`, `multigammaln`,
//! broadcasted `SpecialBinaryOp`, and broadcasted `OrthoPolyKind` (forward + exact
//! division-free derivative) kernels across CPU (`F64`/`F32`/`F16`/`BF16`),
//! native OpenCL iGPU (`F32`/`F16`/`BF16`, zero CPU fallback), and zero-byte Meta.

#[cfg(test)]
mod tests_ortho_poly;
#[cfg(test)]
mod tests_unary_binary;

use fire_types::{Device, FireError, FireResult, Shape};

#[cfg(test)]
use fire_types::DType;

use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_special_binary, run_cuda_or_rocm_special_logit,
    run_cuda_or_rocm_special_unary, run_discrete_gpu_host_fallback,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu, cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

/// Elementwise unary special math operations matching `torch.special.*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecialUnaryOp {
    /// Entropy: `x > 0 => -x * ln(x)`, `x == 0 => 0`, `x < 0 => -inf`.
    Entr,
    /// Overflow-safe logistic sigmoid `1 / (1 + exp(-x))`.
    Expit,
    /// Base-2 exponential `2^x`.
    Exp2,
    /// Scaled complementary error function `exp(x^2) * erfc(x)`.
    Erfcx,
    /// Standard normal cumulative distribution function `0.5 * erfc(-x / sqrt(2))`.
    Ndtr,
    /// Logarithm of standard normal CDF `ln(ndtr(x))` with tail precision.
    LogNdtr,
    /// Normalized sinc `sin(pi * x) / (pi * x)`.
    Sinc,
    /// Modified Bessel function of the first kind, order 0 (`I_0`).
    I0,
    /// Exponentially scaled `I_0`: `exp(-|x|) * I_0(x)`.
    I0e,
    /// Modified Bessel function of the first kind, order 1 (`I_1`).
    I1,
    /// Exponentially scaled `I_1`: `exp(-|x|) * I_1(x)`.
    I1e,
    /// Bessel function of the first kind, order 0 (`J_0`).
    BesselJ0,
    /// Bessel function of the first kind, order 1 (`J_1`).
    BesselJ1,
    /// Bessel function of the second kind, order 0 (`Y_0`).
    BesselY0,
    /// Bessel function of the second kind, order 1 (`Y_1`).
    BesselY1,
}

/// Broadcasted binary special math operations matching `torch.special.*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SpecialBinaryOp {
    /// `0` if `a == 0 && !b.is_nan()`, else `a * ln(b)`.
    Xlogy,
    /// `0` if `a == 0 && !b.is_nan()`, else `a * ln(1 + b)`.
    Xlog1py,
    /// Regularized lower incomplete gamma `P(a, x)`.
    Gammainc,
    /// Regularized upper incomplete gamma `Q(a, x) = 1 - P(a, x)`.
    Gammaincc,
    /// Hurwitz zeta function `zeta(x, q) = sum_{k>=0} (k + q)^(-x)`.
    Zeta,
}

/// Classical orthogonal polynomial families supporting forward evaluation and exact
/// division-free first derivatives via 3-term recurrences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OrthoPolyKind {
    /// Chebyshev polynomial of the first kind `T_n(x)`.
    ChebyshevT,
    /// Chebyshev polynomial of the second kind `U_n(x)`.
    ChebyshevU,
    /// Physicists' Hermite polynomial `H_n(x)`.
    HermiteH,
    /// Probabilists' Hermite polynomial `He_n(x)`.
    HermiteHe,
    /// Laguerre polynomial `L_n(x)`.
    LaguerreL,
    /// Legendre polynomial `P_n(x)`.
    LegendreP,
}

/// Dispatches an elementwise [`SpecialUnaryOp`] across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_special_unary(op: SpecialUnaryOp, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "special_unary")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::special_ops::run_special_unary(cpu_pool(), op, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_special_unary(op, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out = cpu::special_ops::run_special_unary(cpu_pool(), op, rebind_view(x, &hx))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_special_unary(op, x),
    }
}

/// Dispatches `logit(x, eps)` across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
///
/// Validates `eps` in `[0.0, 0.5]` when `Some`.
pub fn run_special_logit(x: TensorView<'_>, eps: Option<f64>) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "special_logit")?;
    cpu::special_ops::validate_logit_eps(eps)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::special_ops::run_special_logit(cpu_pool(), x, eps)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_special_logit(x, eps)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::special_ops::run_special_logit(cpu_pool(), rebind_view(x, &hx), eps)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        Device::Cuda(_) | Device::Rocm(_) => run_cuda_or_rocm_special_logit(x, eps),
    }
}

/// Dispatches `polygamma(n, x)` across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_special_polygamma(n: usize, x: TensorView<'_>) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "special_polygamma")?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::special_ops::run_special_polygamma(cpu_pool(), n, x)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_special_polygamma(n, x)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::special_ops::run_special_polygamma(cpu_pool(), n, rebind_view(x, &hx))?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::special_ops::run_special_polygamma(cpu_pool(), n, rebind_view(x, &hx))
        }),
    }
}

/// Dispatches multivariate log-gamma `multigammaln(x, p)` across CPU, OpenCL iGPU, and Meta.
///
/// Validates `p >= 1`.
pub fn run_special_multigammaln(x: TensorView<'_>, p: usize) -> FireResult<StorageBuffer> {
    cpu::ensure_float_dtype(x.dtype, "special_multigammaln")?;
    cpu::special_ops::validate_multigammaln_p(p)?;
    match x.device() {
        Device::Cpu => {
            let out = cpu::special_ops::run_special_multigammaln(cpu_pool(), x, p)?;
            record_cpu_op();
            Ok(StorageBuffer::Cpu(out))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) = ctx.run_special_multigammaln(x, p)?;
                record_igpu_op(cu, hit);
                return Ok(StorageBuffer::Igpu(out));
            }
            let hx = host_copy_buffer(x)?;
            let cpu_out =
                cpu::special_ops::run_special_multigammaln(cpu_pool(), rebind_view(x, &hx), p)?;
            record_fallback_op();
            StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())
        }
        Device::Meta => {
            record_meta_op();
            Ok(meta::empty_output(x.shape, x.dtype))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => run_discrete_gpu_host_fallback(dev, || {
            let hx = host_copy_buffer(x)?;
            cpu::special_ops::run_special_multigammaln(cpu_pool(), rebind_view(x, &hx), p)
        }),
    }
}

/// Dispatches a broadcasted [`SpecialBinaryOp`] across CPU, OpenCL iGPU (`F32`/`F16`/`BF16`), and Meta.
pub fn run_special_binary(
    op: SpecialBinaryOp,
    a: TensorView<'_>,
    b: TensorView<'_>,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(a.device(), b.device(), "special_binary")?;
    if a.dtype != b.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "special_binary: dtype mismatch ({} vs {})",
            a.dtype, b.dtype
        )));
    }
    cpu::ensure_float_dtype(a.dtype, "special_binary")?;
    let out_shape = Shape::broadcast(a.shape, b.shape)?;

    match a.device() {
        Device::Cpu => {
            let out = cpu::special_ops::run_special_binary(cpu_pool(), op, a, b, &out_shape)?;
            record_cpu_op();
            Ok((out_shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(a.dtype) {
                let (out, cu, hit) = ctx.run_special_binary(op, a, b, &out_shape)?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, StorageBuffer::Igpu(out)));
            }
            let ha = host_copy_buffer(a)?;
            let hb = host_copy_buffer(b)?;
            let cpu_out = cpu::special_ops::run_special_binary(
                cpu_pool(),
                op,
                rebind_view(a, &ha),
                rebind_view(b, &hb),
                &out_shape,
            )?;
            record_fallback_op();
            Ok((
                out_shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = a.strides.expand(a.shape, &out_shape)?;
            let _ = b.strides.expand(b.shape, &out_shape)?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, a.dtype);
            Ok((out_shape, buf))
        }
        Device::Cuda(_) | Device::Rocm(_) => {
            let out = run_cuda_or_rocm_special_binary(op, a, b, &out_shape)?;
            Ok((out_shape, out))
        }
    }
}

/// Dispatches a broadcasted orthogonal polynomial evaluation (`deriv = false`) or exact
/// division-free first derivative (`deriv = true`) across CPU, OpenCL iGPU, and Meta.
///
/// `n_view` must have integer dtype (`I32`, `I64`, `I8`, or `U8`); negative degrees return `0.0`
/// elementwise (both forward and derivative) matching PyTorch.
pub fn run_special_ortho_poly(
    kind: OrthoPolyKind,
    x: TensorView<'_>,
    n_view: TensorView<'_>,
    deriv: bool,
) -> FireResult<(Shape, StorageBuffer)> {
    ensure_same_device(x.device(), n_view.device(), "special_ortho_poly")?;
    cpu::ensure_float_dtype(x.dtype, "special_ortho_poly")?;
    cpu::special_ops::ensure_ortho_degree_dtype(n_view.dtype)?;
    let out_shape = Shape::broadcast(x.shape, n_view.shape)?;

    match x.device() {
        Device::Cpu => {
            let out = cpu::special_ops::run_special_ortho_poly(
                cpu_pool(),
                kind,
                x,
                n_view,
                &out_shape,
                deriv,
            )?;
            record_cpu_op();
            Ok((out_shape, StorageBuffer::Cpu(out)))
        }
        Device::Igpu => {
            let ctx = require_igpu()?;
            if is_igpu_native_float(x.dtype) {
                let (out, cu, hit) =
                    ctx.run_special_ortho_poly(kind, x, n_view, &out_shape, deriv)?;
                record_igpu_op(cu, hit);
                return Ok((out_shape, StorageBuffer::Igpu(out)));
            }
            let hx = host_copy_buffer(x)?;
            let hn = host_copy_buffer(n_view)?;
            let cpu_out = cpu::special_ops::run_special_ortho_poly(
                cpu_pool(),
                kind,
                rebind_view(x, &hx),
                rebind_view(n_view, &hn),
                &out_shape,
                deriv,
            )?;
            record_fallback_op();
            Ok((
                out_shape,
                StorageBuffer::from_bytes(Device::Igpu, cpu_out.as_slice())?,
            ))
        }
        Device::Meta => {
            let _ = x.strides.expand(x.shape, &out_shape)?;
            let _ = n_view.strides.expand(n_view.shape, &out_shape)?;
            record_meta_op();
            let buf = meta::empty_output(&out_shape, x.dtype);
            Ok((out_shape, buf))
        }
        dev @ (Device::Cuda(_) | Device::Rocm(_)) => {
            let out = run_discrete_gpu_host_fallback(dev, || {
                let hx = host_copy_buffer(x)?;
                let hn = host_copy_buffer(n_view)?;
                cpu::special_ops::run_special_ortho_poly(
                    cpu_pool(),
                    kind,
                    rebind_view(x, &hx),
                    rebind_view(n_view, &hn),
                    &out_shape,
                    deriv,
                )
            })?;
            Ok((out_shape, out))
        }
    }
}

#[cfg(test)]
fn make_float_buf(device: Device, vals: &[f64], dtype: DType) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        match dtype {
            DType::F64 => bytes.extend_from_slice(&v.to_le_bytes()),
            DType::F32 => bytes.extend_from_slice(&(v as f32).to_le_bytes()),
            DType::F16 => bytes.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
            DType::BF16 => {
                bytes.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes())
            }
            other => panic!("unsupported test float dtype {other}"),
        }
    }
    StorageBuffer::from_bytes(device, &bytes).expect("alloc float buf")
}

#[cfg(test)]
fn read_float_buf(buf: &StorageBuffer, dtype: DType) -> Vec<f64> {
    let bytes = buf.copy_to_host_bytes().expect("d2h");
    let stride = dtype.byte_size();
    let n = bytes.len() / stride;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let s = i * stride;
        let v = match dtype {
            DType::F64 => f64::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
                bytes[s + 4],
                bytes[s + 5],
                bytes[s + 6],
                bytes[s + 7],
            ]),
            DType::F32 => f64::from(f32::from_le_bytes([
                bytes[s],
                bytes[s + 1],
                bytes[s + 2],
                bytes[s + 3],
            ])),
            DType::F16 => f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([
                bytes[s],
                bytes[s + 1],
            ]))),
            DType::BF16 => f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([
                bytes[s],
                bytes[s + 1],
            ]))),
            other => panic!("unsupported test float dtype {other}"),
        };
        out.push(v);
    }
    out
}

#[cfg(test)]
fn make_int_buf(device: Device, vals: &[i64], dtype: DType) -> StorageBuffer {
    let mut bytes = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        match dtype {
            DType::I32 => bytes.extend_from_slice(&(v as i32).to_le_bytes()),
            DType::I64 => bytes.extend_from_slice(&v.to_le_bytes()),
            DType::I8 => bytes.push((v as i8) as u8),
            DType::U8 => bytes.push(v as u8),
            other => panic!("unsupported test int dtype {other}"),
        }
    }
    StorageBuffer::from_bytes(device, &bytes).expect("alloc int buf")
}

#[cfg(test)]
fn assert_close(got: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
    if expected.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got {got}");
        return;
    }
    if expected.is_infinite() {
        assert!(
            got.is_infinite() && got.is_sign_positive() == expected.is_sign_positive(),
            "{label}: expected {expected}, got {got}"
        );
        return;
    }
    let diff = (got - expected).abs();
    let tol = atol + rtol * expected.abs();
    assert!(
        diff <= tol,
        "{label}: got {got:.15e}, expected {expected:.15e} (diff={diff:.3e} > tol={tol:.3e})"
    );
}
