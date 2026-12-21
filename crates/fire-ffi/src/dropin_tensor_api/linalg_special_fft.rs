//! Linear algebra extensions, special/Chebyshev ops, Hermitian FFTs, windows, and masked tails.

use std::os::raw::c_char;

use fire_tensor::masked::MaskedTensor;
use fire_tensor::ops::complex_fft::FftNorm;
use fire_tensor::ops::linalg_dropin::{
    cholesky_solve, geqrf, linalg_cholesky_ex, linalg_householder_product, linalg_ldl_factor_ex,
    linalg_ldl_solve, linalg_lu_factor_ex, linalg_matrix_exp, linalg_matrix_power,
    linalg_matrix_rank, linalg_multi_dot, linalg_norm, linalg_solve_ex, linalg_tensorinv,
    linalg_tensorsolve, linalg_vecdot, lobpcg, ormqr, pca_lowrank, svd_lowrank,
};
use fire_tensor::ops::special_fft_masked_dropin::{
    airy_ai, chebyshev_polynomial_v, chebyshev_polynomial_w, hfft2, hfftn, ihfft2, ihfftn,
    masked_logaddexp, masked_median, modified_bessel_i0, modified_bessel_i1, modified_bessel_k0,
    modified_bessel_k1, scaled_modified_bessel_k0, scaled_modified_bessel_k1,
    shifted_chebyshev_polynomial_t, shifted_chebyshev_polynomial_u, shifted_chebyshev_polynomial_v,
    shifted_chebyshev_polynomial_w, signal_window_general_cosine, signal_window_general_hamming,
    signal_window_nuttall, spherical_bessel_j0,
};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use super::{get_opt_tensor, store_primary_and_opt_secondary, validate_opt_out_u64};
use crate::handles::{
    catch_handle, decode_device, decode_dtype, get_tensor, insert_tensor, read_cstr, read_slice,
    remove_tensor, write_slice,
};

fn resolve_tensors(handles: &[u64]) -> FireResult<Vec<Tensor>> {
    handles.iter().map(|&h| get_tensor(h)).collect()
}

/// Inserts `primary` and up to two optional secondary tensors atomically, rolling back all
/// inserted handles if any step fails.
///
/// # Safety
/// Each non-null pointer (`out_second`, `out_third`) must be valid, aligned, and distinct for
/// writing a single `u64`.
#[allow(clippy::too_many_arguments)]
unsafe fn store_primary_and_two_opt(
    primary: Tensor,
    second: Tensor,
    out_second: *mut u64,
    name_second: &str,
    third: Tensor,
    out_third: *mut u64,
    name_third: &str,
) -> FireResult<u64> {
    validate_opt_out_u64(out_second, name_second)?;
    validate_opt_out_u64(out_third, name_third)?;
    if !out_second.is_null() && out_second == out_third {
        return Err(FireError::InvalidArgument(format!(
            "Aliasing output pointers for '{name_second}' and '{name_third}'"
        )));
    }

    let h0 = insert_tensor(primary)?;
    let h1 = if out_second.is_null() {
        None
    } else {
        match insert_tensor(second) {
            Ok(h) => Some(h),
            Err(err) => {
                let _ = remove_tensor(h0);
                return Err(err);
            }
        }
    };
    let h2 = if out_third.is_null() {
        None
    } else {
        match insert_tensor(third) {
            Ok(h) => Some(h),
            Err(err) => {
                let _ = remove_tensor(h0);
                if let Some(prev) = h1 {
                    let _ = remove_tensor(prev);
                }
                return Err(err);
            }
        }
    };

    if let Some(v1) = h1 {
        // SAFETY: Caller guarantees non-null `out_second` is writable for one `u64`; validated above.
        let dst = unsafe { write_slice(out_second, 1, name_second)? };
        dst[0] = v1;
    }
    if let Some(v2) = h2 {
        // SAFETY: Caller guarantees non-null `out_third` is writable for one `u64` and distinct from `out_second`.
        let dst = unsafe { write_slice(out_third, 1, name_third)? };
        dst[0] = v2;
    }
    Ok(h0)
}

fn decode_hermitian_fft_norm(code: i32) -> FireResult<FftNorm> {
    match code {
        0 => Ok(FftNorm::Backward),
        1 => Ok(FftNorm::Forward),
        2 => Ok(FftNorm::Ortho),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown fire_fft_hermitian norm_code {code} (expected 0=backward, 1=forward, 2=ortho)"
        ))),
    }
}

/// Computes the matrix exponential `exp(a)` (`torch.linalg.matrix_exp`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_exp(a: u64) -> u64 {
    catch_handle(|| insert_tensor(linalg_matrix_exp(&get_tensor(a)?)?))
}

/// Computes the integer matrix power `a^n` (`torch.linalg.matrix_power`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_power(a: u64, n: i64) -> u64 {
    catch_handle(|| insert_tensor(linalg_matrix_power(&get_tensor(a)?, n)?))
}

/// Computes the numerical rank of matrix/batch `a` (`torch.linalg.matrix_rank`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_rank(
    a: u64,
    has_atol: i32,
    atol: f64,
    has_rtol: i32,
    rtol: f64,
    hermitian: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let atol_opt = (has_atol != 0).then_some(atol);
        let rtol_opt = (has_rtol != 0).then_some(rtol);
        insert_tensor(linalg_matrix_rank(&ta, atol_opt, rtol_opt, hermitian != 0)?)
    })
}

/// Multiplies a chain of `count` tensors with optimal parenthesization (`torch.linalg.multi_dot`).
///
/// # Safety
/// `handles` must be readable for `count` `u64` elements when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_multi_dot(handles: *const u64, count: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `handles` is readable for `count` elements when `count > 0`.
        let hs = unsafe { read_slice(handles, count, "handles")? };
        let tensors = resolve_tensors(hs)?;
        let refs: Vec<&Tensor> = tensors.iter().collect();
        insert_tensor(linalg_multi_dot(&refs)?)
    })
}

/// Computes the batched dot product along `dim` (conjugating `x` for complex inputs; `torch.linalg.vecdot`).
#[no_mangle]
pub extern "C" fn fire_linalg_vecdot(x: u64, y: u64, dim: isize) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        insert_tensor(linalg_vecdot(&tx, &ty, dim)?)
    })
}

/// Computes vector or matrix norm (`torch.linalg.norm`) with optional string `ord` (null/empty = default)
/// and optional `dims[0..ndims]` (`has_dims == 0` => `None`).
///
/// # Safety
/// - `ord` must be null or a valid NUL-terminated UTF-8 C string.
/// - `dims` must be readable for `ndims` `isize` elements when `has_dims != 0 && ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_norm(
    a: u64,
    ord: *const c_char,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ord_opt = if ord.is_null() {
            None
        } else {
            // SAFETY: Caller guarantees non-null `ord` is a valid NUL-terminated UTF-8 C string.
            let s = unsafe { read_cstr(ord, "ord")? };
            if s.is_empty() {
                None
            } else {
                Some(s)
            }
        };
        let dims_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        let ta = get_tensor(a)?;
        insert_tensor(linalg_norm(&ta, ord_opt, dims_opt, keepdim != 0)?)
    })
}

/// Computes compact Householder QR `(a_out, tau)` (`torch.geqrf`), returning `a_out` and writing
/// `tau` into `*out_tau` (when non-null).
///
/// # Safety
/// `out_tau` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_geqrf(a: u64, out_tau: *mut u64) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_tau, "out_tau")?;
        let ta = get_tensor(a)?;
        let (a_out, tau) = geqrf(&ta)?;
        // SAFETY: Caller guarantees `out_tau` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(a_out, tau, out_tau, "out_tau") }
    })
}

/// Expands compact Householder reflectors `(a, tau)` into the leading `n` columns of orthogonal `Q`
/// (`torch.linalg.householder_product`).
#[no_mangle]
pub extern "C" fn fire_linalg_householder_product(a: u64, tau: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let ttau = get_tensor(tau)?;
        insert_tensor(linalg_householder_product(&ta, &ttau)?)
    })
}

/// Multiplies `other` by the orthogonal/unitary Householder matrix `Q` represented by `(a, tau)`
/// (`torch.ormqr`).
#[no_mangle]
pub extern "C" fn fire_ormqr(a: u64, tau: u64, other: u64, left: i32, transpose: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let ttau = get_tensor(tau)?;
        let tother = get_tensor(other)?;
        insert_tensor(ormqr(&ta, &ttau, &tother, left != 0, transpose != 0)?)
    })
}

/// Computes Bunch-Kaufman LDL factorization `(ld, pivots, info)` (`torch.linalg.ldl_factor_ex`),
/// returning `ld` and writing `pivots` and `info` into `*out_pivots` / `*out_info`.
///
/// # Safety
/// `out_pivots` and `out_info` must each be null or distinct, aligned, writable pointers to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_ldl_factor_ex(
    a: u64,
    hermitian: i32,
    out_pivots: *mut u64,
    out_info: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_pivots, "out_pivots")?;
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let (ld, pivots, info) = linalg_ldl_factor_ex(&ta, hermitian != 0)?;
        // SAFETY: Caller guarantees `out_pivots` and `out_info` are null or valid writable `u64` pointers.
        unsafe {
            store_primary_and_two_opt(
                ld,
                pivots,
                out_pivots,
                "out_pivots",
                info,
                out_info,
                "out_info",
            )
        }
    })
}

/// Solves `A X = B` from a Bunch-Kaufman factorization `(ld, pivots)` (`torch.linalg.ldl_solve`).
#[no_mangle]
pub extern "C" fn fire_linalg_ldl_solve(ld: u64, pivots: u64, b: u64, hermitian: i32) -> u64 {
    catch_handle(|| {
        let tld = get_tensor(ld)?;
        let tpiv = get_tensor(pivots)?;
        let tb = get_tensor(b)?;
        insert_tensor(linalg_ldl_solve(&tld, &tpiv, &tb, hermitian != 0)?)
    })
}

/// Computes checked Cholesky factorization `(L/U, info)` without erroring on non-SPD matrices
/// (`torch.linalg.cholesky_ex`).
///
/// # Safety
/// `out_info` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_cholesky_ex(a: u64, upper: i32, out_info: *mut u64) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let (factor, info) = linalg_cholesky_ex(&ta, upper != 0)?;
        // SAFETY: Caller guarantees `out_info` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(factor, info, out_info, "out_info") }
    })
}

/// Solves `A X = B` given a Cholesky factor `u` (`torch.cholesky_solve`).
#[no_mangle]
pub extern "C" fn fire_cholesky_solve(b: u64, u: u64, upper: i32) -> u64 {
    catch_handle(|| {
        let tb = get_tensor(b)?;
        let tu = get_tensor(u)?;
        insert_tensor(cholesky_solve(&tb, &tu, upper != 0)?)
    })
}

/// Computes compact partial-pivoting LU factorization `(LU, pivots, info)` (`torch.linalg.lu_factor_ex`).
///
/// # Safety
/// `out_pivots` and `out_info` must each be null or distinct, aligned, writable pointers to a `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_lu_factor_ex(
    a: u64,
    out_pivots: *mut u64,
    out_info: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_pivots, "out_pivots")?;
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let (lu, pivots, info) = linalg_lu_factor_ex(&ta)?;
        // SAFETY: Caller guarantees `out_pivots` and `out_info` are null or valid writable `u64` pointers.
        unsafe {
            store_primary_and_two_opt(
                lu,
                pivots,
                out_pivots,
                "out_pivots",
                info,
                out_info,
                "out_info",
            )
        }
    })
}

/// Solves `A X = B` (`left != 0`) or `X A = B` (`left == 0`) returning `(solution, info)`
/// without raising on singular slices (`torch.linalg.solve_ex`).
///
/// # Safety
/// `out_info` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_solve_ex(
    a: u64,
    b: u64,
    left: i32,
    out_info: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_info, "out_info")?;
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let (sol, info) = linalg_solve_ex(&ta, &tb, left != 0)?;
        // SAFETY: Caller guarantees `out_info` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(sol, info, out_info, "out_info") }
    })
}

/// Solves the tensor equation `tensordot(a, x) = b` (`torch.linalg.tensorsolve`).
///
/// # Safety
/// `dims` must be readable for `ndims` `isize` elements when `has_dims != 0 && ndims > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_tensorsolve(
    a: u64,
    b: u64,
    dims: *const isize,
    ndims: usize,
    has_dims: i32,
) -> u64 {
    catch_handle(|| {
        let dims_opt = if has_dims != 0 {
            // SAFETY: Caller guarantees `dims` is readable for `ndims` elements when `ndims > 0`.
            Some(unsafe { read_slice(dims, ndims, "dims")? })
        } else {
            None
        };
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(linalg_tensorsolve(&ta, &tb, dims_opt)?)
    })
}

/// Computes the multiplicative inverse tensor of `a` wrt `tensordot(..., ind)` (`torch.linalg.tensorinv`).
#[no_mangle]
pub extern "C" fn fire_linalg_tensorinv(a: u64, ind: usize) -> u64 {
    catch_handle(|| insert_tensor(linalg_tensorinv(&get_tensor(a)?, ind)?))
}

/// Computes randomized low-rank SVD (`is_pca == 0`) or PCA (`is_pca != 0`), returning `U` and
/// writing `S` into `*out_s` and `V` into `*out_v`.
///
/// # Safety
/// `out_s` and `out_v` must each be null or distinct, aligned, writable pointers to a `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_svd_pca_lowrank(
    a: u64,
    has_q: i32,
    q: usize,
    niter: usize,
    is_pca: i32,
    center: i32,
    m_handle: u64,
    out_s: *mut u64,
    out_v: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_s, "out_s")?;
        validate_opt_out_u64(out_v, "out_v")?;
        let ta = get_tensor(a)?;
        let q_opt = (has_q != 0).then_some(q);
        let (u, s, v) = if is_pca != 0 {
            pca_lowrank(&ta, q_opt, center != 0, niter)?
        } else {
            let m_opt = get_opt_tensor(m_handle)?;
            svd_lowrank(&ta, q_opt, niter, m_opt.as_ref())?
        };
        // SAFETY: Caller guarantees `out_s` and `out_v` are null or valid writable `u64` pointers.
        unsafe { store_primary_and_two_opt(u, s, out_s, "out_s", v, out_v, "out_v") }
    })
}

/// Computes `k` largest or smallest eigenpairs of symmetric `A` (optionally generalized `A v = lambda B v`)
/// via LOBPCG (`torch.lobpcg`), returning eigenvalues and writing eigenvectors into `*out_vecs`.
///
/// # Safety
/// `out_vecs` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_lobpcg(
    a: u64,
    k: usize,
    b_handle: u64,
    x_handle: u64,
    largest: i32,
    tol: f64,
    niter: usize,
    out_vecs: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_vecs, "out_vecs")?;
        let ta = get_tensor(a)?;
        let b_opt = get_opt_tensor(b_handle)?;
        let x_opt = get_opt_tensor(x_handle)?;
        let (vals, vecs) = lobpcg(
            &ta,
            k,
            b_opt.as_ref(),
            x_opt.as_ref(),
            None,
            largest != 0,
            tol,
            niter,
        )?;
        // SAFETY: Caller guarantees `out_vecs` is null or writable for one `u64`.
        unsafe { store_primary_and_opt_secondary(vals, vecs, out_vecs, "out_vecs") }
    })
}

/// Evaluates a Wave 11 unary `fire.special` function selected by `op_code`:
/// `0=modified_bessel_i0, 1=modified_bessel_i1, 2=modified_bessel_k0, 3=modified_bessel_k1,
/// 4=scaled_modified_bessel_k0, 5=scaled_modified_bessel_k1, 6=spherical_bessel_j0, 7=airy_ai`.
#[no_mangle]
pub extern "C" fn fire_dropin_special_unary(op_code: i32, x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let out = match op_code {
            0 => modified_bessel_i0(&tx)?,
            1 => modified_bessel_i1(&tx)?,
            2 => modified_bessel_k0(&tx)?,
            3 => modified_bessel_k1(&tx)?,
            4 => scaled_modified_bessel_k0(&tx)?,
            5 => scaled_modified_bessel_k1(&tx)?,
            6 => spherical_bessel_j0(&tx)?,
            7 => airy_ai(&tx)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_special_unary op_code {op_code} (expected 0..=7)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Evaluates a Chebyshev polynomial tail of degree tensor `n` at `x` selected by `kind_code`:
/// `0=v, 1=w, 2=shifted_t, 3=shifted_u, 4=shifted_v, 5=shifted_w`.
#[no_mangle]
pub extern "C" fn fire_dropin_chebyshev(kind_code: i32, x: u64, n: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tn = get_tensor(n)?;
        let out = match kind_code {
            0 => chebyshev_polynomial_v(&tx, &tn)?,
            1 => chebyshev_polynomial_w(&tx, &tn)?,
            2 => shifted_chebyshev_polynomial_t(&tx, &tn)?,
            3 => shifted_chebyshev_polynomial_u(&tx, &tn)?,
            4 => shifted_chebyshev_polynomial_v(&tx, &tn)?,
            5 => shifted_chebyshev_polynomial_w(&tx, &tn)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_dropin_chebyshev kind_code {kind_code} (expected 0..=5)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes Hermitian 2-D or N-D FFT selected by `op_code` (`0=hfft2, 1=ihfft2, 2=hfftn, 3=ihfftn`)
/// with `norm_code` (`0=backward, 1=forward, 2=ortho`).
///
/// # Safety
/// - `s` must be readable for `s_len` `usize` elements when `s_len > 0`.
/// - `dims` must be readable for `d_len` `isize` elements when `d_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_fft_hermitian(
    op_code: i32,
    x: u64,
    s: *const usize,
    s_len: usize,
    dims: *const isize,
    d_len: usize,
    norm_code: i32,
) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `s` is readable for `s_len` elements when `s_len > 0`.
        let s_slice = unsafe { read_slice(s, s_len, "s")? };
        // SAFETY: Caller guarantees `dims` is readable for `d_len` elements when `d_len > 0`.
        let d_slice = unsafe { read_slice(dims, d_len, "dims")? };
        let norm = decode_hermitian_fft_norm(norm_code)?;
        let tx = get_tensor(x)?;

        let out = match op_code {
            0 | 1 => {
                let s2 = match s_slice {
                    [] => None,
                    [a, b] => Some([*a, *b]),
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "fire_fft_hermitian (2D): s must be empty or length 2, got {}",
                            other.len()
                        )));
                    }
                };
                let d2 = match d_slice {
                    [] => None,
                    [a, b] => Some([*a, *b]),
                    other => {
                        return Err(FireError::InvalidArgument(format!(
                            "fire_fft_hermitian (2D): dims must be empty or length 2, got {}",
                            other.len()
                        )));
                    }
                };
                if op_code == 0 {
                    hfft2(&tx, s2, d2, norm)?
                } else {
                    ihfft2(&tx, s2, d2, norm)?
                }
            }
            2 | 3 => {
                let s_opt = (!s_slice.is_empty()).then_some(s_slice);
                let d_opt = (!d_slice.is_empty()).then_some(d_slice);
                if op_code == 2 {
                    hfftn(&tx, s_opt, d_opt, norm)?
                } else {
                    ihfftn(&tx, s_opt, d_opt, norm)?
                }
            }
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_fft_hermitian op_code {op_code} (expected 0=hfft2, 1=ihfft2, 2=hfftn, 3=ihfftn)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Generates a Wave 11 1-D spectral window selected by `kind_code`:
/// `0=general_cosine` (uses `coeffs[0..coeffs_len]`), `1=nuttall`, `2=general_hamming` (uses `alpha`).
///
/// # Safety
/// `coeffs` must be readable for `coeffs_len` `f64` elements when `kind_code == 0 && coeffs_len > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_signal_window_dropin(
    kind_code: i32,
    m: usize,
    coeffs: *const f64,
    coeffs_len: usize,
    alpha: f64,
    sym: i32,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let is_sym = sym != 0;
        let out = match kind_code {
            0 => {
                // SAFETY: Caller guarantees `coeffs` is readable for `coeffs_len` elements when `coeffs_len > 0`.
                let a = unsafe { read_slice(coeffs, coeffs_len, "coeffs")? };
                signal_window_general_cosine(m, a, is_sym, dt, dev)?
            }
            1 => signal_window_nuttall(m, is_sym, dt, dev)?,
            2 => signal_window_general_hamming(m, alpha, is_sym, dt, dev)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fire_signal_window_dropin kind_code {kind_code} (expected 0=general_cosine, 1=nuttall, 2=general_hamming)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes `masked_median(x, mask, dim, keepdim)`, returning the data tensor handle and writing
/// the output `Bool` mask handle into `*out_mask` (when non-null).
///
/// # Safety
/// `out_mask` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_masked_median(
    x: u64,
    mask: u64,
    has_dim: i32,
    dim: isize,
    keepdim: i32,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_mask, "out_mask")?;
        let tx = get_tensor(x)?;
        let tm = get_tensor(mask)?;
        let dim_opt = (has_dim != 0).then_some(dim);
        let mt = masked_median(&tx, &tm, dim_opt, keepdim != 0)?;
        // SAFETY: Caller guarantees `out_mask` is null or writable for one `u64`.
        unsafe {
            store_primary_and_opt_secondary(
                mt.data().clone(),
                mt.mask().clone(),
                out_mask,
                "out_mask",
            )
        }
    })
}

/// Computes elementwise `masked_logaddexp((a, ma), (b, mb))`, returning the data tensor handle
/// and writing the intersected `Bool` mask handle into `*out_mask` (when non-null).
///
/// # Safety
/// `out_mask` must be null or valid and aligned for writing a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_masked_logaddexp(
    a: u64,
    ma: u64,
    b: u64,
    mb: u64,
    out_mask: *mut u64,
) -> u64 {
    catch_handle(|| {
        validate_opt_out_u64(out_mask, "out_mask")?;
        let m_a = MaskedTensor::new(get_tensor(a)?, get_tensor(ma)?)?;
        let m_b = MaskedTensor::new(get_tensor(b)?, get_tensor(mb)?)?;
        let mt = masked_logaddexp(&m_a, &m_b)?;
        // SAFETY: Caller guarantees `out_mask` is null or writable for one `u64`.
        unsafe {
            store_primary_and_opt_secondary(
                mt.data().clone(),
                mt.mask().clone(),
                out_mask,
                "out_mask",
            )
        }
    })
}
