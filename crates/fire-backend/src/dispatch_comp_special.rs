//! Wave 10 Group 19 backend dispatch for `fire.special` (CPU + OpenCL iGPU + Meta).
//!
//! Dispatches all `SpecialUnaryOp`, `logit`, `polygamma`, `multigammaln`,
//! broadcasted `SpecialBinaryOp`, and broadcasted `OrthoPolyKind` (forward + exact
//! division-free derivative) kernels across CPU (`F64`/`F32`/`F16`/`BF16`),
//! native OpenCL iGPU (`F32`/`F16`/`BF16`, zero CPU fallback), and zero-byte Meta.

use fire_types::{Device, FireError, FireResult, Shape};

use crate::dispatch_cuda_rocm::{
    run_cuda_or_rocm_special_binary, run_cuda_or_rocm_special_logit,
    run_cuda_or_rocm_special_unary, run_discrete_gpu_host_fallback,
};
use crate::dispatch_ext::is_igpu_native_float;
use crate::{
    cpu, cpu_pool, ensure_same_device, host_copy_buffer, meta, rebind_view, record_cpu_op,
    record_fallback_op, record_igpu_op, record_meta_op, require_igpu, StorageBuffer, TensorView,
};

// ============================================================================
// Public Operation Enums
// ============================================================================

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

// ============================================================================
// Public Backend Dispatchers
// ============================================================================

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

// ============================================================================
// Unit Tests (CPU Exact PyTorch 2.14.1 Parity + OpenCL iGPU Zero-Fallback)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::special_ops::{
        bessel_j0_f64, bessel_j1_f64, bessel_y0_f64, bessel_y1_f64, digamma_f64, erfcx_f64,
        gammainc_f64, gammaincc_f64, i0_f64, i0e_f64, i1_f64, i1e_f64, lgamma_f64, log_ndtr_f64,
        ndtr_f64, ortho_poly_f64, polygamma_f64, trigamma_f64, zeta_f64,
    };
    use fire_types::{DType, Strides};

    fn make_float_buf(device: Device, vals: &[f64], dtype: DType) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * dtype.byte_size());
        for &v in vals {
            match dtype {
                DType::F64 => bytes.extend_from_slice(&v.to_le_bytes()),
                DType::F32 => bytes.extend_from_slice(&(v as f32).to_le_bytes()),
                DType::F16 => {
                    bytes.extend_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes())
                }
                DType::BF16 => {
                    bytes.extend_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes())
                }
                other => panic!("unsupported test float dtype {other}"),
            }
        }
        StorageBuffer::from_bytes(device, &bytes).expect("alloc float buf")
    }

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

    #[test]
    fn cpu_scalar_f64_pytorch_reference_accuracy() {
        // lgamma, digamma, trigamma, polygamma
        assert_close(lgamma_f64(1.0), 0.0, 1e-14, 1e-14, "lgamma(1)");
        assert_close(
            lgamma_f64(0.5),
            0.572_364_942_924_700_1,
            1e-14,
            1e-14,
            "lgamma(0.5)",
        );
        assert_close(
            lgamma_f64(10.0),
            12.801_827_480_081_47,
            1e-14,
            1e-14,
            "lgamma(10)",
        );
        assert_close(
            lgamma_f64(50.0),
            144.565_743_946_344_9,
            1e-14,
            1e-14,
            "lgamma(50)",
        );
        assert_close(lgamma_f64(0.0), f64::INFINITY, 0.0, 0.0, "lgamma(0)");
        assert_close(lgamma_f64(-2.0), f64::INFINITY, 0.0, 0.0, "lgamma(-2)");
        assert_close(
            lgamma_f64(-0.5),
            1.265_512_123_484_645_4,
            1e-14,
            1e-14,
            "lgamma(-0.5)",
        );

        assert_close(
            digamma_f64(1.0),
            -std::f64::consts::EULER_GAMMA,
            1e-14,
            1e-14,
            "digamma(1)",
        );
        assert_close(
            digamma_f64(0.5),
            -1.963_510_026_021_423_5,
            1e-14,
            1e-14,
            "digamma(0.5)",
        );
        assert_close(
            digamma_f64(-0.5),
            0.036_489_973_978_576_52,
            1e-14,
            1e-14,
            "digamma(-0.5)",
        );
        assert_close(
            digamma_f64(-2.5),
            1.103_156_640_645_243,
            1e-14,
            1e-14,
            "digamma(-2.5)",
        );
        assert!(digamma_f64(-1.0).is_nan());
        assert_close(digamma_f64(0.0), f64::NEG_INFINITY, 0.0, 0.0, "digamma(+0)");

        assert_close(
            trigamma_f64(1.0),
            1.644_934_066_848_226_4,
            1e-14,
            1e-14,
            "trigamma(1)",
        );
        assert_close(
            trigamma_f64(2.5),
            0.5 * std::f64::consts::PI * std::f64::consts::PI - 4.0 - 4.0 / 9.0,
            1e-14,
            1e-14,
            "trigamma(2.5)",
        );
        assert_close(
            trigamma_f64(-0.5),
            8.934_802_200_544_679,
            1e-14,
            1e-14,
            "trigamma(-0.5)",
        );
        assert_close(trigamma_f64(0.0), f64::INFINITY, 0.0, 0.0, "trigamma(0)");

        assert_close(
            polygamma_f64(2, 1.0),
            -2.404_113_806_319_188_5,
            1e-14,
            1e-14,
            "polygamma(2, 1.0)",
        );
        assert_close(
            polygamma_f64(2, 2.5),
            -0.236_204_051_641_727_36,
            1e-14,
            1e-14,
            "polygamma(2, 2.5)",
        );
        assert_close(
            polygamma_f64(2, -1.5),
            -0.236_204_051_641_727_36,
            1e-14,
            1e-14,
            "polygamma(2, -1.5)",
        );
        assert_close(
            polygamma_f64(3, 1.0),
            6.493_939_402_266_829,
            1e-14,
            1e-14,
            "polygamma(3, 1.0)",
        );
        assert_close(
            polygamma_f64(3, -0.5),
            193.409_091_034_002_4,
            1e-13,
            1e-13,
            "polygamma(3, -0.5)",
        );
        assert_close(
            polygamma_f64(4, 1.0),
            -24.886_266_123_440_88,
            1e-14,
            1e-14,
            "polygamma(4, 1.0)",
        );
        assert_close(polygamma_f64(2, 0.0), f64::NEG_INFINITY, 0.0, 0.0, "pg2(0)");
        assert_close(polygamma_f64(3, -1.0), f64::INFINITY, 0.0, 0.0, "pg3(-1)");

        // erfcx, ndtr, log_ndtr
        assert_close(erfcx_f64(0.0), 1.0, 1e-15, 1e-15, "erfcx(0)");
        assert_close(
            erfcx_f64(0.5),
            0.615_690_344_192_925_9,
            1e-14,
            1e-14,
            "erfcx(0.5)",
        );
        assert_close(
            erfcx_f64(2.5),
            0.210_806_364_061_144_27,
            1e-14,
            1e-14,
            "erfcx(2.5)",
        );
        assert_close(
            erfcx_f64(20.0),
            0.028_174_348_741_051_34,
            1e-14,
            1e-14,
            "erfcx(20)",
        );
        assert_close(
            erfcx_f64(1.0e100),
            0.564_189_583_547_756_3e-100,
            1e-14,
            0.0,
            "erfcx(1e100)",
        );
        assert_close(
            erfcx_f64(-2.0),
            108.940_904_389_977_86,
            1e-14,
            1e-14,
            "erfcx(-2)",
        );
        assert_close(
            erfcx_f64(-20.0),
            1.044_293_937_952_833e174,
            1e-13,
            0.0,
            "erfcx(-20)",
        );

        assert_close(ndtr_f64(0.0), 0.5, 1e-15, 1e-15, "ndtr(0)");
        assert_close(
            ndtr_f64(1.0),
            0.841_344_746_068_542_9,
            1e-14,
            1e-14,
            "ndtr(1)",
        );
        assert_close(
            ndtr_f64(-2.0),
            0.022_750_131_948_179_21,
            1e-14,
            1e-14,
            "ndtr(-2)",
        );

        assert_close(
            log_ndtr_f64(-20.0),
            -203.917_155_371_097_25,
            1e-14,
            1e-14,
            "log_ndtr(-20)",
        );
        assert_close(
            log_ndtr_f64(0.0),
            -std::f64::consts::LN_2,
            1e-15,
            1e-15,
            "log_ndtr(0)",
        );
        assert_close(
            log_ndtr_f64(20.0),
            -2.753_624_118_606_19e-89,
            1e-13,
            0.0,
            "log_ndtr(20)",
        );

        // Modified Bessel I0, I0e, I1, I1e
        assert_close(i0_f64(0.0), 1.0, 1e-15, 1e-15, "i0(0)");
        assert_close(
            i0_f64(-2.5),
            3.289_839_144_050_121_5,
            1e-14,
            1e-14,
            "i0(-2.5)",
        );
        assert_close(i0_f64(20.0), 43_558_282.559_553_53, 1e-14, 1e-14, "i0(20)");
        assert_close(
            i0e_f64(20.0),
            0.089_780_311_884_825_98,
            1e-14,
            1e-14,
            "i0e(20)",
        );
        assert_close(
            i0e_f64(1000.0),
            0.012_617_240_455_891_257,
            1e-14,
            1e-14,
            "i0e(1000)",
        );
        assert_close(
            i1_f64(-2.5),
            -2.516_716_245_288_704,
            1e-14,
            1e-14,
            "i1(-2.5)",
        );
        assert_close(i1_f64(20.0), 42_454_973.385_127_81, 1e-14, 1e-14, "i1(20)");
        assert_close(
            i1e_f64(-1000.0),
            -0.012_610_930_256_928_63,
            1e-14,
            1e-14,
            "i1e(-1000)",
        );

        // Bessel J0, J1, Y0, Y1
        assert_close(bessel_j0_f64(0.0), 1.0, 1e-15, 1e-15, "j0(0)");
        assert_close(
            bessel_j0_f64(1.0),
            0.765_197_686_557_966_6,
            1e-14,
            1e-14,
            "j0(1)",
        );
        assert_close(
            bessel_j0_f64(-5.0),
            -0.177_596_771_314_338_3,
            1e-14,
            1e-14,
            "j0(-5)",
        );
        assert_close(
            bessel_j0_f64(100.0),
            0.019_985_850_304_223_33,
            1e-14,
            1e-14,
            "j0(100)",
        );
        assert_close(bessel_j1_f64(0.0), 0.0, 1e-15, 1e-15, "j1(0)");
        assert_close(
            bessel_j1_f64(-2.0),
            -0.576_724_807_756_873_4,
            1e-14,
            1e-14,
            "j1(-2)",
        );
        assert_close(
            bessel_j1_f64(20.0),
            0.066_833_124_175_850_2,
            1e-14,
            1e-14,
            "j1(20)",
        );
        assert_close(bessel_y0_f64(0.0), f64::NEG_INFINITY, 0.0, 0.0, "y0(0)");
        assert!(bessel_y0_f64(-1.0).is_nan());
        assert_close(
            bessel_y0_f64(1.0),
            0.088_256_964_215_676_97,
            1e-14,
            1e-14,
            "y0(1)",
        );
        assert_close(
            bessel_y0_f64(100.0),
            -0.077_244_313_365_083_1,
            1e-14,
            1e-14,
            "y0(100)",
        );
        assert_close(bessel_y1_f64(0.0), f64::NEG_INFINITY, 0.0, 0.0, "y1(0)");
        assert!(bessel_y1_f64(-0.5).is_nan());
        assert_close(
            bessel_y1_f64(2.5),
            0.145_918_137_966_785_77,
            1e-14,
            1e-14,
            "y1(2.5)",
        );
        assert_close(
            bessel_y1_f64(20.0),
            -0.165_511_614_362_521_2,
            1e-14,
            1e-14,
            "y1(20)",
        );

        // Incomplete gamma P(a, x), Q(a, x)
        assert_close(
            gammainc_f64(0.5, 0.5),
            0.682_689_492_137_085_9,
            1e-14,
            1e-14,
            "P(0.5,0.5)",
        );
        assert_close(
            gammainc_f64(2.5, 2.5),
            0.584_119_813_004_492,
            1e-14,
            1e-14,
            "P(2.5,2.5)",
        );
        assert_close(
            gammaincc_f64(10.0, 20.0),
            0.004_995_412_308_307_58,
            1e-14,
            1e-14,
            "Q(10,20)",
        );
        assert_close(
            gammainc_f64(5.0, 3.0) + gammaincc_f64(5.0, 3.0),
            1.0,
            1e-15,
            1e-15,
            "P+Q=1",
        );
        assert_close(gammainc_f64(2.0, 0.0), 0.0, 0.0, 0.0, "P(2,0)");
        assert_close(gammaincc_f64(2.0, 0.0), 1.0, 0.0, 0.0, "Q(2,0)");
        assert_close(gammainc_f64(0.0, 1.0), 1.0, 0.0, 0.0, "P(0,1)");
        assert_close(gammaincc_f64(0.0, 1.0), 0.0, 0.0, 0.0, "Q(0,1)");
        assert_close(gammainc_f64(0.0, f64::INFINITY), 1.0, 0.0, 0.0, "P(0,inf)");
        assert_close(gammaincc_f64(0.0, f64::INFINITY), 0.0, 0.0, 0.0, "Q(0,inf)");
        assert!(gammainc_f64(0.0, 0.0).is_nan());
        assert!(gammaincc_f64(0.0, 0.0).is_nan());
        assert!(gammainc_f64(-1.0, 1.0).is_nan());
        assert!(gammaincc_f64(2.0, -1.0).is_nan());
        // Temme uniform asymptotic regime for large a near x ~= a
        assert_close(
            gammainc_f64(1.0e6, 1.0e6),
            0.500_132_980_760_871_7,
            1e-12,
            1e-12,
            "P(1e6,1e6)",
        );
        assert_close(
            gammaincc_f64(1.0e6, 1.0e6),
            0.499_867_019_239_128_3,
            1e-12,
            1e-12,
            "Q(1e6,1e6)",
        );
        assert_close(
            gammainc_f64(1.0e6, 1.0e6 + 500.0) + gammaincc_f64(1.0e6, 1.0e6 + 500.0),
            1.0,
            1e-14,
            1e-14,
            "P+Q=1 (1e6, 1e6+500)",
        );
        // Upper tail precision check: Q(1, 50) = exp(-50)
        assert_close(
            gammaincc_f64(1.0, 50.0),
            (-50.0f64).exp(),
            1e-13,
            0.0,
            "Q(1,50)",
        );

        // Hurwitz zeta (PyTorch Math.h domain fidelity)
        assert_close(
            zeta_f64(2.0, 1.0),
            1.644_934_066_848_226_4,
            1e-14,
            1e-14,
            "zeta(2,1)",
        );
        assert_close(
            zeta_f64(3.0, 1.5),
            0.414_398_322_117_160_05,
            1e-14,
            1e-14,
            "zeta(3,1.5)",
        );
        assert_close(
            zeta_f64(1.5, 0.25),
            10.213_055_360_466_601,
            1e-14,
            1e-14,
            "zeta(1.5,0.25)",
        );
        assert_close(zeta_f64(1.0, 1.0), f64::INFINITY, 0.0, 0.0, "zeta(1,1)");
        assert_close(
            zeta_f64(1.0, f64::INFINITY),
            f64::INFINITY,
            0.0,
            0.0,
            "zeta(1,+inf)",
        );
        assert!(zeta_f64(0.5, 1.0).is_nan());
        assert_close(zeta_f64(2.0, 0.0), f64::INFINITY, 0.0, 0.0, "zeta(2,0)");
        assert_close(zeta_f64(2.0, -1.0), f64::INFINITY, 0.0, 0.0, "zeta(2,-1)");
        assert_close(
            zeta_f64(2.0, -0.5),
            4.0 + 0.5 * std::f64::consts::PI * std::f64::consts::PI,
            1e-14,
            1e-14,
            "zeta(2,-0.5)",
        );
        assert_close(
            zeta_f64(3.0, -0.5),
            0.414_398_322_117_160_05,
            1e-14,
            1e-14,
            "zeta(3,-0.5)",
        );
        assert!(zeta_f64(2.5, -0.5).is_nan());
        assert_close(
            zeta_f64(2.0, -1000.5),
            2.0 * zeta_f64(2.0, 0.5) - zeta_f64(2.0, 1001.5),
            1e-13,
            1e-13,
            "zeta(2,-1000.5)",
        );

        // Large-n polygamma reflection guard (no O(n^2) allocation for n > 170)
        assert_close(
            polygamma_f64(200, -0.5),
            polygamma_f64(200, 1.5),
            1e-12,
            1e-12,
            "polygamma(200, -0.5)",
        );
        assert_close(
            polygamma_f64(201, -0.5),
            f64::INFINITY,
            0.0,
            0.0,
            "polygamma(201, -0.5)",
        );
        assert_close(
            polygamma_f64(1000, -0.25),
            f64::INFINITY,
            0.0,
            0.0,
            "polygamma(1000, -0.25)",
        );
        assert_close(
            polygamma_f64(1000, -0.75),
            f64::NEG_INFINITY,
            0.0,
            0.0,
            "polygamma(1000, -0.75)",
        );

        // Orthogonal polynomials + division-free derivatives verified against central finite differences
        let kinds = [
            OrthoPolyKind::ChebyshevT,
            OrthoPolyKind::ChebyshevU,
            OrthoPolyKind::HermiteH,
            OrthoPolyKind::HermiteHe,
            OrthoPolyKind::LaguerreL,
            OrthoPolyKind::LegendreP,
        ];
        let h = 1.0e-6;
        for kind in kinds {
            for n in 0..=6usize {
                for &x in &[-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0] {
                    let df = ortho_poly_f64(kind, x, n, true);
                    let fd = (ortho_poly_f64(kind, x + h, n, false)
                        - ortho_poly_f64(kind, x - h, n, false))
                        / (2.0 * h);
                    assert_close(df, fd, 1e-6, 1e-6, &format!("{kind:?}'(n={n}, x={x})"));
                }
            }
        }
    }

    #[test]
    fn cpu_tensor_dispatch_all_ops_and_validation() {
        let shape = Shape::new(&[6]);
        let strides = Strides::contiguous(&shape);
        let xs = [-2.0, -0.5, 0.0, 0.5, 1.0, 2.5];
        let x_buf = make_float_buf(Device::Cpu, &xs, DType::F64);
        let xv = TensorView {
            buf: &x_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F64,
        };

        // All 15 unary ops via dispatch
        let all_unary = [
            SpecialUnaryOp::Entr,
            SpecialUnaryOp::Expit,
            SpecialUnaryOp::Exp2,
            SpecialUnaryOp::Erfcx,
            SpecialUnaryOp::Ndtr,
            SpecialUnaryOp::LogNdtr,
            SpecialUnaryOp::Sinc,
            SpecialUnaryOp::I0,
            SpecialUnaryOp::I0e,
            SpecialUnaryOp::I1,
            SpecialUnaryOp::I1e,
            SpecialUnaryOp::BesselJ0,
            SpecialUnaryOp::BesselJ1,
            SpecialUnaryOp::BesselY0,
            SpecialUnaryOp::BesselY1,
        ];
        for op in all_unary {
            let out = run_special_unary(op, xv).expect("unary cpu f64");
            let vals = read_float_buf(&out, DType::F64);
            assert_eq!(vals.len(), xs.len());
            for (&got, &x) in vals.iter().zip(xs.iter()) {
                let exp = crate::cpu::special_ops::apply_special_unary_f64(op, x);
                assert_close(got, exp, 1e-14, 1e-14, &format!("{op:?}({x})"));
            }
        }

        // logit valid + invalid eps
        let p_vals = [-0.5, 0.0, 1e-6, 0.5, 1.0, 1.5];
        let p_buf = make_float_buf(Device::Cpu, &p_vals, DType::F64);
        let pv = TensorView {
            buf: &p_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F64,
        };
        let l_none = read_float_buf(
            &run_special_logit(pv, None).expect("logit none"),
            DType::F64,
        );
        assert!(l_none[0].is_nan());
        assert_eq!(l_none[1], f64::NEG_INFINITY);
        assert_close(
            l_none[2],
            -13.815_509_557_963_774,
            1e-12,
            1e-12,
            "logit(1e-6)",
        );
        assert_close(l_none[3], 0.0, 1e-15, 1e-15, "logit(0.5)");
        assert_eq!(l_none[4], f64::INFINITY);
        assert!(l_none[5].is_nan());

        let l_eps = read_float_buf(
            &run_special_logit(pv, Some(1e-6)).expect("logit eps"),
            DType::F64,
        );
        assert_close(
            l_eps[0],
            -13.815_509_557_963_774,
            1e-12,
            1e-12,
            "logit clamp lo",
        );
        assert_close(
            l_eps[5],
            13.815_509_557_935_02,
            1e-12,
            1e-12,
            "logit clamp hi",
        );

        let l_half = read_float_buf(
            &run_special_logit(pv, Some(0.5)).expect("logit eps=0.5"),
            DType::F64,
        );
        assert_eq!(l_half, vec![0.0; 6]);

        assert!(run_special_logit(pv, Some(-0.01)).is_err());
        assert!(run_special_logit(pv, Some(0.51)).is_err());
        assert!(run_special_logit(pv, Some(f64::NAN)).is_err());

        // polygamma & multigammaln
        let pg2 = read_float_buf(&run_special_polygamma(2, xv).expect("pg2"), DType::F64);
        assert_close(pg2[4], -2.404_113_806_319_188_5, 1e-14, 1e-14, "pg2(1.0)");
        assert_close(pg2[5], -0.236_204_051_641_727_36, 1e-14, 1e-14, "pg2(2.5)");

        let mg_vals = [1.0, 1.5, 2.0, 3.5, 5.0, 10.0];
        let mg_buf = make_float_buf(Device::Cpu, &mg_vals, DType::F64);
        let mgv = TensorView {
            buf: &mg_buf,
            shape: &shape,
            strides: &strides,
            offset: 0,
            dtype: DType::F64,
        };
        let mg3 = read_float_buf(&run_special_multigammaln(mgv, 3).expect("mg3"), DType::F64);
        assert_close(mg3[1], 2.168_677_534_063_555_5, 1e-13, 1e-13, "mg(1.5, 3)");
        assert_close(mg3[3], 3.895_898_482_154_044_5, 1e-13, 1e-13, "mg(3.5, 3)");
        assert_close(mg3[5], 36.812_858_632_398_14, 1e-13, 1e-13, "mg(10.0, 3)");
        assert!(run_special_multigammaln(mgv, 0).is_err());

        // Broadcast binary ops: [2, 1] x [1, 3] -> [2, 3]
        let sa = Shape::new(&[2, 1]);
        let sb = Shape::new(&[1, 3]);
        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);
        let a_buf = make_float_buf(Device::Cpu, &[2.0, 3.0], DType::F64);
        let b_buf = make_float_buf(Device::Cpu, &[0.5, 1.0, 1.5], DType::F64);
        let va = TensorView {
            buf: &a_buf,
            shape: &sa,
            strides: &sta,
            offset: 0,
            dtype: DType::F64,
        };
        let vb = TensorView {
            buf: &b_buf,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::F64,
        };
        let (zs, zb) = run_special_binary(SpecialBinaryOp::Zeta, va, vb).expect("zeta bcast");
        assert_eq!(zs.dims(), &[2, 3]);
        let zv = read_float_buf(&zb, DType::F64);
        assert_close(zv[1], 1.644_934_066_848_226_4, 1e-14, 1e-14, "zeta(2, 1)");
        assert_close(
            zv[5],
            0.414_398_322_117_160_05,
            1e-14,
            1e-14,
            "zeta(3, 1.5)",
        );

        // Negative ortho poly degree returns 0.0 elementwise across all 6 kinds & I32/I64/I8 (both deriv=false/true)
        let all_kinds = [
            OrthoPolyKind::ChebyshevT,
            OrthoPolyKind::ChebyshevU,
            OrthoPolyKind::HermiteH,
            OrthoPolyKind::HermiteHe,
            OrthoPolyKind::LaguerreL,
            OrthoPolyKind::LegendreP,
        ];
        for int_dt in [DType::I32, DType::I64, DType::I8] {
            let nb = make_int_buf(Device::Cpu, &[-1, -3, 0], int_dt);
            let sn = Shape::new(&[1, 3]);
            let stn = Strides::contiguous(&sn);
            let vn = TensorView {
                buf: &nb,
                shape: &sn,
                strides: &stn,
                offset: 0,
                dtype: int_dt,
            };
            for kind in all_kinds {
                for deriv in [false, true] {
                    let (os, ob) =
                        run_special_ortho_poly(kind, va, vn, deriv).expect("negative n returns 0");
                    assert_eq!(os.dims(), &[2, 3]);
                    let vals = read_float_buf(&ob, DType::F64);
                    // Columns 0 and 1 have n = -1 and n = -3 -> 0.0; column 2 has n = 0 -> 1.0 or 0.0
                    let expected_n0 = if deriv { 0.0 } else { 1.0 };
                    for row in 0..2 {
                        assert_eq!(vals[row * 3], 0.0, "{kind:?}({int_dt},deriv={deriv},n=-1)");
                        assert_eq!(
                            vals[row * 3 + 1],
                            0.0,
                            "{kind:?}({int_dt},deriv={deriv},n=-3)"
                        );
                        assert_eq!(
                            vals[row * 3 + 2],
                            expected_n0,
                            "{kind:?}({int_dt},deriv={deriv},n=0)"
                        );
                    }
                }
            }
        }

        // Large-n Hermite guard (n > 512 on F64, n > 128 on F32) & I64 n > i32::MAX terminate instantly
        let big_n_buf = make_int_buf(Device::Cpu, &[600, 3_000_000_000_i64], DType::I64);
        let s_big = Shape::new(&[2]);
        let st_big = Strides::contiguous(&s_big);
        let x_big_f64 = make_float_buf(Device::Cpu, &[0.5, 0.25], DType::F64);
        let vx_big = TensorView {
            buf: &x_big_f64,
            shape: &s_big,
            strides: &st_big,
            offset: 0,
            dtype: DType::F64,
        };
        let vn_big = TensorView {
            buf: &big_n_buf,
            shape: &s_big,
            strides: &st_big,
            offset: 0,
            dtype: DType::I64,
        };
        for kind in [OrthoPolyKind::HermiteH, OrthoPolyKind::HermiteHe] {
            for deriv in [false, true] {
                let (_, ob) = run_special_ortho_poly(kind, vx_big, vn_big, deriv)
                    .expect("large-n hermite f64");
                let vals = read_float_buf(&ob, DType::F64);
                assert!(vals[0].is_nan(), "{kind:?}(n=600,deriv={deriv}) -> NaN");
                assert!(vals[1].is_nan(), "{kind:?}(n=3e9,deriv={deriv}) -> NaN");
            }
        }
        for kind in [
            OrthoPolyKind::ChebyshevT,
            OrthoPolyKind::ChebyshevU,
            OrthoPolyKind::LaguerreL,
            OrthoPolyKind::LegendreP,
        ] {
            let (_, ob) = run_special_ortho_poly(kind, vx_big, vn_big, false)
                .expect("large-n non-hermite f64");
            let vals = read_float_buf(&ob, DType::F64);
            assert!(
                vals[0].is_finite() && vals[1].is_finite(),
                "{kind:?}(n=600,3e9) should complete cleanly without error"
            );
        }

        // Meta dry-run check
        let meta_x = StorageBuffer::alloc_zeroed(Device::Meta, 0).expect("meta x");
        let meta_n = StorageBuffer::alloc_zeroed(Device::Meta, 0).expect("meta n");
        let vm_x = TensorView {
            buf: &meta_x,
            shape: &sa,
            strides: &sta,
            offset: 0,
            dtype: DType::F32,
        };
        let vm_b = TensorView {
            buf: &meta_x,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::F32,
        };
        let vm_n = TensorView {
            buf: &meta_n,
            shape: &sb,
            strides: &stb,
            offset: 0,
            dtype: DType::I32,
        };
        let mu = run_special_unary(SpecialUnaryOp::Erfcx, vm_x).expect("meta unary");
        assert_eq!(mu.device(), Device::Meta);
        let (ms, mb) = run_special_binary(SpecialBinaryOp::Gammainc, vm_x, vm_b).expect("meta bin");
        assert_eq!(ms.dims(), &[2, 3]);
        assert_eq!(mb.device(), Device::Meta);
        let (mo_s, mo_b) =
            run_special_ortho_poly(OrthoPolyKind::ChebyshevT, vm_x, vm_n, true).expect("meta poly");
        assert_eq!(mo_s.dims(), &[2, 3]);
        assert_eq!(mo_b.device(), Device::Meta);
    }

    #[test]
    fn igpu_zero_fallback_and_cpu_parity_all_special_ops() {
        if !crate::igpu_is_available() {
            return;
        }

        let fb_before = crate::execution_stats().cpu_fallback_ops;
        let igpu_before = crate::execution_stats().igpu_ops;

        let xs = [-20.0, -2.5, -0.5, 0.0, 0.5, 1.0, 2.5, 20.0];
        let s8 = Shape::new(&[8]);
        let st8 = Strides::contiguous(&s8);

        let all_unary = [
            SpecialUnaryOp::Entr,
            SpecialUnaryOp::Expit,
            SpecialUnaryOp::Exp2,
            SpecialUnaryOp::Erfcx,
            SpecialUnaryOp::Ndtr,
            SpecialUnaryOp::LogNdtr,
            SpecialUnaryOp::Sinc,
            SpecialUnaryOp::I0,
            SpecialUnaryOp::I0e,
            SpecialUnaryOp::I1,
            SpecialUnaryOp::I1e,
            SpecialUnaryOp::BesselJ0,
            SpecialUnaryOp::BesselJ1,
            SpecialUnaryOp::BesselY0,
            SpecialUnaryOp::BesselY1,
        ];

        // 1. All 15 unary ops across F32, F16, BF16
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let x_cpu = make_float_buf(Device::Cpu, &xs, dt);
            let x_gpu = make_float_buf(Device::Igpu, &xs, dt);
            let vx_c = TensorView {
                buf: &x_cpu,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            let vx_g = TensorView {
                buf: &x_gpu,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            let (rtol, atol) = match dt {
                DType::F32 => (2e-5, 2e-5),
                DType::F16 => (2e-2, 2e-2),
                DType::BF16 => (3e-2, 3e-2),
                _ => (1e-5, 1e-5),
            };
            for op in all_unary {
                let c_out = read_float_buf(&run_special_unary(op, vx_c).expect("cpu unary"), dt);
                let g_out = read_float_buf(&run_special_unary(op, vx_g).expect("gpu unary"), dt);
                for (i, (&c, &g)) in c_out.iter().zip(g_out.iter()).enumerate() {
                    if c.is_infinite() && g.is_infinite() {
                        assert_eq!(c.is_sign_positive(), g.is_sign_positive());
                    } else {
                        assert_close(g, c, rtol, atol, &format!("igpu {op:?}({dt})[{i}]"));
                    }
                }
            }
        }

        // 2. Logit, polygamma (n=0..=4), multigammaln (p=1..=3) on F32, F16, BF16
        let ps = [-0.2, 0.0, 0.1, 0.5, 0.9, 1.0, 1.2, 0.25];
        let pg_xs = [-2.5, -1.5, -0.5, 0.5, 1.0, 2.5, 5.0, 12.0];
        let mg_xs = [1.5, 2.0, 2.5, 3.5, 5.0, 8.0, 10.0, 15.0];
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let (rtol, atol) = match dt {
                DType::F32 => (5e-5, 5e-5),
                DType::F16 => (2e-2, 2e-2),
                DType::BF16 => (3e-2, 3e-2),
                _ => (1e-5, 1e-5),
            };
            // logit
            let pc = make_float_buf(Device::Cpu, &ps, dt);
            let pg = make_float_buf(Device::Igpu, &ps, dt);
            let vpc = TensorView {
                buf: &pc,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            let vpg = TensorView {
                buf: &pg,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            for eps in [None, Some(1e-4), Some(0.5)] {
                let c = read_float_buf(&run_special_logit(vpc, eps).expect("cpu logit"), dt);
                let g = read_float_buf(&run_special_logit(vpg, eps).expect("gpu logit"), dt);
                for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                    assert_close(
                        gv,
                        cv,
                        rtol,
                        atol,
                        &format!("igpu logit({dt},{eps:?})[{i}]"),
                    );
                }
            }

            // polygamma
            let x_c = make_float_buf(Device::Cpu, &pg_xs, dt);
            let x_g = make_float_buf(Device::Igpu, &pg_xs, dt);
            let vxc = TensorView {
                buf: &x_c,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            let vxg = TensorView {
                buf: &x_g,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            for n in 0..=4usize {
                let c = read_float_buf(&run_special_polygamma(n, vxc).expect("cpu pg"), dt);
                let g = read_float_buf(&run_special_polygamma(n, vxg).expect("gpu pg"), dt);
                for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                    assert_close(
                        gv,
                        cv,
                        rtol,
                        atol,
                        &format!("igpu polygamma({n},{dt})[{i}]"),
                    );
                }
            }

            // multigammaln
            let m_c = make_float_buf(Device::Cpu, &mg_xs, dt);
            let m_g = make_float_buf(Device::Igpu, &mg_xs, dt);
            let vmc = TensorView {
                buf: &m_c,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            let vmg = TensorView {
                buf: &m_g,
                shape: &s8,
                strides: &st8,
                offset: 0,
                dtype: dt,
            };
            for p in 1..=3usize {
                let c = read_float_buf(&run_special_multigammaln(vmc, p).expect("cpu mg"), dt);
                let g = read_float_buf(&run_special_multigammaln(vmg, p).expect("gpu mg"), dt);
                for (i, (&cv, &gv)) in c.iter().zip(g.iter()).enumerate() {
                    assert_close(gv, cv, rtol, atol, &format!("igpu mg({p},{dt})[{i}]"));
                }
            }
        }

        // 3. All 5 binary ops (dense + broadcast + rank-7 broadcast)
        let sa = Shape::new(&[2, 1]);
        let sb = Shape::new(&[1, 3]);
        let sta = Strides::contiguous(&sa);
        let stb = Strides::contiguous(&sb);
        let a_vals = [2.0, 5.0];
        let b_vals = [0.5, 1.5, 8.0];
        for op in [
            SpecialBinaryOp::Xlogy,
            SpecialBinaryOp::Xlog1py,
            SpecialBinaryOp::Gammainc,
            SpecialBinaryOp::Gammaincc,
            SpecialBinaryOp::Zeta,
        ] {
            for dt in [DType::F32, DType::F16, DType::BF16] {
                let (rtol, atol) = match dt {
                    DType::F32 => (2e-5, 2e-5),
                    DType::F16 => (2e-2, 2e-2),
                    DType::BF16 => (3e-2, 3e-2),
                    _ => (1e-5, 1e-5),
                };
                let ac = make_float_buf(Device::Cpu, &a_vals, dt);
                let bc = make_float_buf(Device::Cpu, &b_vals, dt);
                let ag = make_float_buf(Device::Igpu, &a_vals, dt);
                let bg = make_float_buf(Device::Igpu, &b_vals, dt);
                let vac = TensorView {
                    buf: &ac,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: dt,
                };
                let vbc = TensorView {
                    buf: &bc,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: dt,
                };
                let vag = TensorView {
                    buf: &ag,
                    shape: &sa,
                    strides: &sta,
                    offset: 0,
                    dtype: dt,
                };
                let vbg = TensorView {
                    buf: &bg,
                    shape: &sb,
                    strides: &stb,
                    offset: 0,
                    dtype: dt,
                };
                let (sc, oc) = run_special_binary(op, vac, vbc).expect("cpu bin");
                let (sg, og) = run_special_binary(op, vag, vbg).expect("gpu bin");
                assert_eq!(sc, sg);
                let cv = read_float_buf(&oc, dt);
                let gv = read_float_buf(&og, dt);
                for (i, (&c, &g)) in cv.iter().zip(gv.iter()).enumerate() {
                    assert_close(g, c, rtol, atol, &format!("igpu {op:?}({dt})[{i}]"));
                }
            }
        }

        // Rank-7 broadcast test on iGPU
        let sr7a = Shape::new(&[2, 1, 1, 1, 1, 1, 2]);
        let sr7b = Shape::new(&[1, 1, 1, 1, 1, 2, 1]);
        let str7a = Strides::contiguous(&sr7a);
        let str7b = Strides::contiguous(&sr7b);
        let r7ac = make_float_buf(Device::Cpu, &[1.5, 2.5, 3.0, 4.0], DType::F32);
        let r7bc = make_float_buf(Device::Cpu, &[0.5, 2.0], DType::F32);
        let r7ag = make_float_buf(Device::Igpu, &[1.5, 2.5, 3.0, 4.0], DType::F32);
        let r7bg = make_float_buf(Device::Igpu, &[0.5, 2.0], DType::F32);
        let (r7s_c, r7o_c) = run_special_binary(
            SpecialBinaryOp::Gammainc,
            TensorView {
                buf: &r7ac,
                shape: &sr7a,
                strides: &str7a,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &r7bc,
                shape: &sr7b,
                strides: &str7b,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("cpu r7");
        let (r7s_g, r7o_g) = run_special_binary(
            SpecialBinaryOp::Gammainc,
            TensorView {
                buf: &r7ag,
                shape: &sr7a,
                strides: &str7a,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &r7bg,
                shape: &sr7b,
                strides: &str7b,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("gpu r7");
        assert_eq!(r7s_c, r7s_g);
        for (i, (&c, &g)) in read_float_buf(&r7o_c, DType::F32)
            .iter()
            .zip(read_float_buf(&r7o_g, DType::F32).iter())
            .enumerate()
        {
            assert_close(g, c, 2e-5, 2e-5, &format!("igpu rank7 gammainc[{i}]"));
        }

        // 4. All 6 orthogonal polynomials (forward + derivative) across I32/I64/I8/U8 and F32/F16/BF16
        let ox = [-1.0, -0.5, 0.0, 0.5, 1.0];
        let on = [0i64, 1, 2, 3, 4];
        let sx = Shape::new(&[5, 1]);
        let sn = Shape::new(&[1, 5]);
        let stx = Strides::contiguous(&sx);
        let stn = Strides::contiguous(&sn);
        for kind in [
            OrthoPolyKind::ChebyshevT,
            OrthoPolyKind::ChebyshevU,
            OrthoPolyKind::HermiteH,
            OrthoPolyKind::HermiteHe,
            OrthoPolyKind::LaguerreL,
            OrthoPolyKind::LegendreP,
        ] {
            for deriv in [false, true] {
                for int_dt in [DType::I32, DType::I64, DType::I8, DType::U8] {
                    let xc = make_float_buf(Device::Cpu, &ox, DType::F32);
                    let xg = make_float_buf(Device::Igpu, &ox, DType::F32);
                    let nc = make_int_buf(Device::Cpu, &on, int_dt);
                    let ng = make_int_buf(Device::Igpu, &on, int_dt);
                    let (sc, oc) = run_special_ortho_poly(
                        kind,
                        TensorView {
                            buf: &xc,
                            shape: &sx,
                            strides: &stx,
                            offset: 0,
                            dtype: DType::F32,
                        },
                        TensorView {
                            buf: &nc,
                            shape: &sn,
                            strides: &stn,
                            offset: 0,
                            dtype: int_dt,
                        },
                        deriv,
                    )
                    .expect("cpu ortho");
                    let (sg, og) = run_special_ortho_poly(
                        kind,
                        TensorView {
                            buf: &xg,
                            shape: &sx,
                            strides: &stx,
                            offset: 0,
                            dtype: DType::F32,
                        },
                        TensorView {
                            buf: &ng,
                            shape: &sn,
                            strides: &stn,
                            offset: 0,
                            dtype: int_dt,
                        },
                        deriv,
                    )
                    .expect("gpu ortho");
                    assert_eq!(sc, sg);
                    for (i, (&c, &g)) in read_float_buf(&oc, DType::F32)
                        .iter()
                        .zip(read_float_buf(&og, DType::F32).iter())
                        .enumerate()
                    {
                        assert_close(
                            g,
                            c,
                            1e-4,
                            1e-4,
                            &format!("igpu {kind:?}(deriv={deriv},{int_dt})[{i}]"),
                        );
                    }
                }
            }
        }

        // F16 & BF16 orthogonal polynomial parity on iGPU
        for dt in [DType::F16, DType::BF16] {
            let xc = make_float_buf(Device::Cpu, &ox, dt);
            let xg = make_float_buf(Device::Igpu, &ox, dt);
            let nc = make_int_buf(Device::Cpu, &on, DType::I32);
            let ng = make_int_buf(Device::Igpu, &on, DType::I32);
            for kind in [OrthoPolyKind::ChebyshevT, OrthoPolyKind::LegendreP] {
                for deriv in [false, true] {
                    let (_, oc) = run_special_ortho_poly(
                        kind,
                        TensorView {
                            buf: &xc,
                            shape: &sx,
                            strides: &stx,
                            offset: 0,
                            dtype: dt,
                        },
                        TensorView {
                            buf: &nc,
                            shape: &sn,
                            strides: &stn,
                            offset: 0,
                            dtype: DType::I32,
                        },
                        deriv,
                    )
                    .expect("cpu ortho half");
                    let (_, og) = run_special_ortho_poly(
                        kind,
                        TensorView {
                            buf: &xg,
                            shape: &sx,
                            strides: &stx,
                            offset: 0,
                            dtype: dt,
                        },
                        TensorView {
                            buf: &ng,
                            shape: &sn,
                            strides: &stn,
                            offset: 0,
                            dtype: DType::I32,
                        },
                        deriv,
                    )
                    .expect("gpu ortho half");
                    for (i, (&c, &g)) in read_float_buf(&oc, dt)
                        .iter()
                        .zip(read_float_buf(&og, dt).iter())
                        .enumerate()
                    {
                        assert_close(
                            g,
                            c,
                            3e-2,
                            3e-2,
                            &format!("igpu {kind:?}({dt},{deriv})[{i}]"),
                        );
                    }
                }
            }
        }

        // Negative degree returns 0.0 elementwise on iGPU (all 6 kinds, deriv=false/true) without CPU fallback
        let xg = make_float_buf(Device::Igpu, &[0.5, -0.75, 1.25], DType::F32);
        let ng_neg = make_int_buf(Device::Igpu, &[-1, -3, 0], DType::I32);
        let s3_neg = Shape::new(&[3]);
        let st3_neg = Strides::contiguous(&s3_neg);
        for kind in [
            OrthoPolyKind::ChebyshevT,
            OrthoPolyKind::ChebyshevU,
            OrthoPolyKind::HermiteH,
            OrthoPolyKind::HermiteHe,
            OrthoPolyKind::LaguerreL,
            OrthoPolyKind::LegendreP,
        ] {
            for deriv in [false, true] {
                let (_, out_neg) = run_special_ortho_poly(
                    kind,
                    TensorView {
                        buf: &xg,
                        shape: &s3_neg,
                        strides: &st3_neg,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &ng_neg,
                        shape: &s3_neg,
                        strides: &st3_neg,
                        offset: 0,
                        dtype: DType::I32,
                    },
                    deriv,
                )
                .expect("igpu negative n returns 0.0");
                let vals = read_float_buf(&out_neg, DType::F32);
                assert_eq!(vals[0], 0.0, "igpu {kind:?}(n=-1,deriv={deriv})");
                assert_eq!(vals[1], 0.0, "igpu {kind:?}(n=-3,deriv={deriv})");
                assert_eq!(
                    vals[2],
                    if deriv { 0.0 } else { 1.0 },
                    "igpu {kind:?}(n=0,deriv={deriv})"
                );
            }
        }

        // Large-n Hermite overflow guard + I64 n > i32::MAX on iGPU (zero fallback, instant)
        let ng_big = make_int_buf(Device::Igpu, &[200, 1000, 3_000_000_000_i64], DType::I64);
        for kind in [OrthoPolyKind::HermiteH, OrthoPolyKind::HermiteHe] {
            for deriv in [false, true] {
                let (_, out_big) = run_special_ortho_poly(
                    kind,
                    TensorView {
                        buf: &xg,
                        shape: &s3_neg,
                        strides: &st3_neg,
                        offset: 0,
                        dtype: DType::F32,
                    },
                    TensorView {
                        buf: &ng_big,
                        shape: &s3_neg,
                        strides: &st3_neg,
                        offset: 0,
                        dtype: DType::I64,
                    },
                    deriv,
                )
                .expect("igpu large-n hermite");
                let vals = read_float_buf(&out_big, DType::F32);
                for (idx, &v) in vals.iter().enumerate() {
                    assert!(
                        v.is_nan(),
                        "igpu {kind:?}(deriv={deriv})[{idx}] large n must return NaN, got {v}"
                    );
                }
            }
        }

        // A10-A M1/M2 live iGPU parity: gammainc/gammaincc boundaries + Temme (1e6, 1e6), zeta domain
        let ga_vals = [0.0, 0.0, 0.0, -1.0, 1.0e6];
        let gx_vals = [1.0, f64::INFINITY, 0.0, 1.0, 1.0e6];
        let s5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&s5);
        let ga_g = make_float_buf(Device::Igpu, &ga_vals, DType::F32);
        let gx_g = make_float_buf(Device::Igpu, &gx_vals, DType::F32);
        let vga = TensorView {
            buf: &ga_g,
            shape: &s5,
            strides: &st5,
            offset: 0,
            dtype: DType::F32,
        };
        let vgx = TensorView {
            buf: &gx_g,
            shape: &s5,
            strides: &st5,
            offset: 0,
            dtype: DType::F32,
        };
        let (_, g_inc) = run_special_binary(SpecialBinaryOp::Gammainc, vga, vgx).expect("igpu P");
        let (_, g_incc) = run_special_binary(SpecialBinaryOp::Gammaincc, vga, vgx).expect("igpu Q");
        let p_vals = read_float_buf(&g_inc, DType::F32);
        let q_vals = read_float_buf(&g_incc, DType::F32);
        assert_close(p_vals[0], 1.0, 0.0, 0.0, "igpu P(0,1)");
        assert_close(q_vals[0], 0.0, 0.0, 0.0, "igpu Q(0,1)");
        assert_close(p_vals[1], 1.0, 0.0, 0.0, "igpu P(0,+inf)");
        assert_close(q_vals[1], 0.0, 0.0, 0.0, "igpu Q(0,+inf)");
        assert!(p_vals[2].is_nan(), "igpu P(0,0) must be NaN");
        assert!(q_vals[2].is_nan(), "igpu Q(0,0) must be NaN");
        assert!(p_vals[3].is_nan(), "igpu P(-1,1) must be NaN");
        assert!(q_vals[3].is_nan(), "igpu Q(-1,1) must be NaN");
        assert_close(p_vals[4], 0.500_132_98, 1e-5, 1e-5, "igpu P(1e6,1e6)");
        assert_close(q_vals[4], 0.499_867_02, 1e-5, 1e-5, "igpu Q(1e6,1e6)");

        let zx_vals = [1.0, 2.0, 2.0, 2.0, 2.5, 2.0];
        let zq_vals = [f64::INFINITY, 0.0, -1.0, -0.5, -0.5, -200.5];
        let s6 = Shape::new(&[6]);
        let st6 = Strides::contiguous(&s6);
        let zx_g = make_float_buf(Device::Igpu, &zx_vals, DType::F32);
        let zq_g = make_float_buf(Device::Igpu, &zq_vals, DType::F32);
        let (_, z_out) = run_special_binary(
            SpecialBinaryOp::Zeta,
            TensorView {
                buf: &zx_g,
                shape: &s6,
                strides: &st6,
                offset: 0,
                dtype: DType::F32,
            },
            TensorView {
                buf: &zq_g,
                shape: &s6,
                strides: &st6,
                offset: 0,
                dtype: DType::F32,
            },
        )
        .expect("igpu zeta domain");
        let z_vals = read_float_buf(&z_out, DType::F32);
        assert_close(z_vals[0], f64::INFINITY, 0.0, 0.0, "igpu zeta(1,+inf)");
        assert_close(z_vals[1], f64::INFINITY, 0.0, 0.0, "igpu zeta(2,0)");
        assert_close(z_vals[2], f64::INFINITY, 0.0, 0.0, "igpu zeta(2,-1)");
        assert_close(
            z_vals[3],
            4.0 + 0.5 * std::f64::consts::PI * std::f64::consts::PI,
            1e-5,
            1e-5,
            "igpu zeta(2,-0.5)",
        );
        assert!(z_vals[4].is_nan(), "igpu zeta(2.5,-0.5) must be NaN");
        assert_close(
            z_vals[5],
            zeta_f64(2.0, -200.5),
            1e-5,
            1e-5,
            "igpu zeta(2,-200.5)",
        );

        // Strided non-contiguous view on iGPU
        let raw_g = make_float_buf(Device::Igpu, &[99.0, 0.5, 99.0, 1.5, 99.0, 2.5], DType::F32);
        let raw_c = make_float_buf(Device::Cpu, &[99.0, 0.5, 99.0, 1.5, 99.0, 2.5], DType::F32);
        let s3 = Shape::new(&[3]);
        let st_skip = Strides::new(&[2]);
        let vc_str = TensorView {
            buf: &raw_c,
            shape: &s3,
            strides: &st_skip,
            offset: 1,
            dtype: DType::F32,
        };
        let vg_str = TensorView {
            buf: &raw_g,
            shape: &s3,
            strides: &st_skip,
            offset: 1,
            dtype: DType::F32,
        };
        let sc_out = read_float_buf(
            &run_special_unary(SpecialUnaryOp::BesselJ0, vc_str).expect("cpu str"),
            DType::F32,
        );
        let sg_out = read_float_buf(
            &run_special_unary(SpecialUnaryOp::BesselJ0, vg_str).expect("gpu str"),
            DType::F32,
        );
        for (i, (&c, &g)) in sc_out.iter().zip(sg_out.iter()).enumerate() {
            assert_close(g, c, 2e-5, 2e-5, &format!("igpu strided j0[{i}]"));
        }

        let fb_after = crate::execution_stats().cpu_fallback_ops;
        let igpu_after = crate::execution_stats().igpu_ops;
        assert_eq!(
            fb_after - fb_before,
            0,
            "all iGPU F32/F16/BF16 special ops must have ZERO CPU fallbacks"
        );
        assert!(igpu_after > igpu_before + 100);
    }
}
