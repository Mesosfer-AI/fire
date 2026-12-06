//! Panic-guarded C-ABI bindings for Wave 10 `fire.special` & `fire.signal.windows`.

use std::os::raw::c_int;

use fire_tensor::ops::special_windows::{
    bessel_j0, bessel_j1, bessel_y0, bessel_y1, chebyshev_polynomial_t, chebyshev_polynomial_u,
    digamma, entr, erfcx, exp2, expit, gammainc, gammaincc, hermite_polynomial_h,
    hermite_polynomial_he, i0, i0e, i1, i1e, laguerre_polynomial_l, legendre_polynomial_p, lgamma,
    log_ndtr, logit, multigammaln, ndtr, polygamma, signal_window_cosine,
    signal_window_exponential, signal_window_gaussian, signal_window_kaiser, sinc, xlog1py, xlogy,
    zeta,
};
use fire_types::FireError;

use crate::handles::{catch_handle, decode_device, decode_dtype, get_tensor, insert_tensor};

// ---------------------------------------------------------------------------
// `fire.special` Unary, Parameterized, Binary & Orthogonal Polynomials
// ---------------------------------------------------------------------------

/// Evaluates a unary `fire.special` function selected by `op_code`:
/// `0=entr, 1=expit, 2=exp2, 3=erfcx, 4=ndtr, 5=log_ndtr, 6=sinc, 7=i0, 8=i0e, 9=i1, 10=i1e,
/// 11=bessel_j0, 12=bessel_j1, 13=bessel_y0, 14=bessel_y1, 15=lgamma, 16=digamma`.
#[no_mangle]
pub extern "C" fn fire_special_unary(x: u64, op_code: u32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = match op_code {
            0 => entr(&tx)?,
            1 => expit(&tx)?,
            2 => exp2(&tx)?,
            3 => erfcx(&tx)?,
            4 => ndtr(&tx)?,
            5 => log_ndtr(&tx)?,
            6 => sinc(&tx)?,
            7 => i0(&tx)?,
            8 => i0e(&tx)?,
            9 => i1(&tx)?,
            10 => i1e(&tx)?,
            11 => bessel_j0(&tx)?,
            12 => bessel_j1(&tx)?,
            13 => bessel_y0(&tx)?,
            14 => bessel_y1(&tx)?,
            15 => lgamma(&tx)?,
            16 => digamma(&tx)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_special_unary op_code {op_code} (expected 0..=16)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates `logit(x, eps)` (`has_eps != 0` supplies `Some(eps)`, else `None`).
#[no_mangle]
pub extern "C" fn fire_special_logit(x: u64, has_eps: c_int, eps: f64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let eps_opt = (has_eps != 0).then_some(eps);
        insert_tensor(logit(&tx, eps_opt)?)
    })
}

/// Evaluates `polygamma(n, x)` for integer order `n >= 0`.
#[no_mangle]
pub extern "C" fn fire_special_polygamma(n: usize, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(polygamma(n, &tx)?)
    })
}

/// Evaluates multivariate log-gamma `multigammaln(x, p)` for `p >= 1`.
#[no_mangle]
pub extern "C" fn fire_special_multigammaln(x: u64, p: usize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(multigammaln(&tx, p)?)
    })
}

/// Evaluates a binary `fire.special` function selected by `op_code`:
/// `0=xlogy, 1=xlog1py, 2=gammainc, 3=gammaincc, 4=zeta`.
#[no_mangle]
pub extern "C" fn fire_special_binary(a: u64, b: u64, op_code: u32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = match op_code {
            0 => xlogy(&ta, &tb)?,
            1 => xlog1py(&ta, &tb)?,
            2 => gammainc(&ta, &tb)?,
            3 => gammaincc(&ta, &tb)?,
            4 => zeta(&ta, &tb)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_special_binary op_code {op_code} (expected 0..=4)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates an orthogonal polynomial of degree tensor `n` at `x`, selected by `kind_code`:
/// `0=chebyshev_t, 1=chebyshev_u, 2=hermite_h, 3=hermite_he, 4=laguerre_l, 5=legendre_p`.
#[no_mangle]
pub extern "C" fn fire_special_ortho_poly(x: u64, n: u64, kind_code: u32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tn = get_tensor(n)?;
        let out = match kind_code {
            0 => chebyshev_polynomial_t(&tx, &tn)?,
            1 => chebyshev_polynomial_u(&tx, &tn)?,
            2 => hermite_polynomial_h(&tx, &tn)?,
            3 => hermite_polynomial_he(&tx, &tn)?,
            4 => laguerre_polynomial_l(&tx, &tn)?,
            5 => legendre_polynomial_p(&tx, &tn)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_special_ortho_poly kind_code {kind_code} (expected 0..=5)"
                )));
            }
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// `fire.signal.windows` Extended Window Generators
// ---------------------------------------------------------------------------

/// Generates a 1-D signal window selected by `kind_code`:
/// - `0=kaiser` (`param1 = beta`)
/// - `1=gaussian` (`param1 = std`)
/// - `2=cosine`
/// - `3=exponential` (`param1 = tau`, optional `center` when `has_center != 0`)
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_signal_window(
    kind_code: u32,
    m: usize,
    sym: c_int,
    param1: f64,
    has_center: c_int,
    center: f64,
    dtype: c_int,
    device: c_int,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let is_sym = sym != 0;
        let out = match kind_code {
            0 => signal_window_kaiser(m, param1, is_sym, dt, dev)?,
            1 => signal_window_gaussian(m, param1, is_sym, dt, dev)?,
            2 => signal_window_cosine(m, is_sym, dt, dev)?,
            3 => {
                let center_opt = (has_center != 0).then_some(center);
                signal_window_exponential(m, center_opt, param1, is_sym, dt, dev)?
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_signal_window kind_code {kind_code} (expected 0..=3)"
                )));
            }
        };
        insert_tensor(out)
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handles::{fire_last_error, remove_tensor};
    use fire_tensor::Tensor;
    use fire_types::Device;
    use std::ffi::CStr;

    fn make_f64(data: &[f64], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_f64(data, shape, Device::Cpu).expect("f64")).expect("insert")
    }

    fn make_i64(data: &[i64], shape: &[usize]) -> u64 {
        insert_tensor(Tensor::from_i64(data, shape, Device::Cpu).expect("i64")).expect("insert")
    }

    fn last_err() -> String {
        // SAFETY: `fire_last_error` returns a valid NUL-terminated thread-local C string.
        unsafe { CStr::from_ptr(fire_last_error()) }
            .to_string_lossy()
            .into_owned()
    }

    #[test]
    fn test_special_unary_and_parameterized_ffi() {
        let x = make_f64(&[0.5, 1.5, 2.5], &[3]);
        for op_code in 0..=16u32 {
            let h = fire_special_unary(x, op_code);
            assert_ne!(h, 0, "op_code {op_code} failed: {}", last_err());
            let vals = get_tensor(h).expect("get").to_f64_vec().expect("vec");
            assert_eq!(vals.len(), 3);
            assert!(
                vals.iter().all(|v| v.is_finite()),
                "op_code {op_code} produced non-finite values: {vals:?}"
            );
            let _ = remove_tensor(h);
        }

        // Invalid op_code sets error and returns 0
        assert_eq!(fire_special_unary(x, 99), 0);
        assert!(last_err().contains("Unknown fire_special_unary op_code"));

        // logit without and with eps
        let p = make_f64(&[0.2, 0.5, 0.8], &[3]);
        let l0 = fire_special_logit(p, 0, 0.0);
        let l1 = fire_special_logit(p, 1, 0.05);
        assert_ne!(l0, 0);
        assert_ne!(l1, 0);
        let v0 = get_tensor(l0).expect("l0").to_f64_vec().expect("vec");
        assert!(v0[1].abs() < 1e-12);

        // polygamma & multigammaln
        let pg = fire_special_polygamma(1, x);
        let mg = fire_special_multigammaln(x, 2);
        assert_ne!(pg, 0);
        assert_ne!(mg, 0);

        for h in [x, p, l0, l1, pg, mg] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_special_binary_ortho_poly_and_windows_ffi() {
        let a = make_f64(&[2.5, 3.0], &[2]);
        let b = make_f64(&[1.2, 2.0], &[2]);
        for op_code in 0..=4u32 {
            let h = fire_special_binary(a, b, op_code);
            assert_ne!(h, 0, "binary op_code {op_code} failed: {}", last_err());
            let vals = get_tensor(h).expect("get").to_f64_vec().expect("vec");
            assert!(vals.iter().all(|v| v.is_finite()));
            let _ = remove_tensor(h);
        }
        assert_eq!(fire_special_binary(a, b, 10), 0);

        let x = make_f64(&[-0.5, 0.25, 0.8], &[3]);
        let n = make_i64(&[0, 2, 3], &[3]);
        for kind_code in 0..=5u32 {
            let h = fire_special_ortho_poly(x, n, kind_code);
            assert_ne!(h, 0, "ortho kind_code {kind_code} failed: {}", last_err());
            let vals = get_tensor(h).expect("get").to_f64_vec().expect("vec");
            assert_eq!(vals.len(), 3);
            assert!(vals.iter().all(|v| v.is_finite()));
            let _ = remove_tensor(h);
        }
        assert_eq!(fire_special_ortho_poly(x, n, 9), 0);

        // Signal windows: kaiser=0, gaussian=1, cosine=2, exponential=3 (F64=8, Cpu=0)
        let w_kaiser = fire_signal_window(0, 8, 1, 12.0, 0, 0.0, 8, 0);
        let w_gauss = fire_signal_window(1, 8, 1, 1.5, 0, 0.0, 8, 0);
        let w_cos = fire_signal_window(2, 8, 0, 0.0, 0, 0.0, 8, 0);
        let w_exp = fire_signal_window(3, 8, 0, 2.0, 1, 3.0, 8, 0);
        for w in [w_kaiser, w_gauss, w_cos, w_exp] {
            assert_ne!(w, 0, "window failed: {}", last_err());
            assert_eq!(get_tensor(w).expect("w").dims(), &[8]);
        }
        assert_eq!(fire_signal_window(99, 8, 1, 1.0, 0, 0.0, 8, 0), 0);

        for h in [a, b, x, n, w_kaiser, w_gauss, w_cos, w_exp] {
            let _ = remove_tensor(h);
        }
    }
}
