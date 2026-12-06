//! C-ABI FFI bindings for Wave 8 linear algebra (`fire.linalg`), complex tensors,
//! FFT transforms (`fire.fft`), window functions, and STFT/iSTFT.

use fire_backend::cpu::linalg_decomp::is_vector_rhs;
use fire_tensor::ops::complex_fft::{
    angle, bartlett_window, blackman_window, complex, conj, fft, fftfreq, fftn, fftshift,
    hamming_window, hann_window, hfft, ifft, ifftn, ifftshift, ihfft, imag, irfft, irfftn, istft,
    polar, real, rfft, rfftfreq, rfftn, stft, view_as_complex, view_as_real, FftNorm, StftPadMode,
};
use fire_tensor::ops::linalg_full::{
    cholesky, cond, cross, det, eigh, eigvalsh, inv, kron, lstsq, lu, lu_factor, lu_solve,
    matrix_norm, pinv, qr, slogdet, solve, solve_triangular, svd, svdvals, MatrixNormOrd, QrMode,
};
use fire_tensor::Tensor;
use fire_types::{finfo, Device, FireError, FireResult};

use crate::handles::{
    catch_handle, catch_status, decode_device, decode_dtype, get_tensor, insert_tensor, read_slice,
    remove_tensor, write_slice,
};

// ---------------------------------------------------------------------------
// Internal Decoding & Atomic Multi-Output Helpers
// ---------------------------------------------------------------------------

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

fn decode_qr_mode(code: i32) -> FireResult<QrMode> {
    match code {
        0 => Ok(QrMode::Reduced),
        1 => Ok(QrMode::Complete),
        2 => Ok(QrMode::R),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown QR mode code {code} (expected 0=Reduced, 1=Complete, 2=R)"
        ))),
    }
}

fn decode_matrix_norm_ord(code: i32) -> FireResult<MatrixNormOrd> {
    match code {
        0 => Ok(MatrixNormOrd::Fro),
        1 => Ok(MatrixNormOrd::Nuc),
        2 => Ok(MatrixNormOrd::Inf),
        3 => Ok(MatrixNormOrd::NegInf),
        4 => Ok(MatrixNormOrd::One),
        5 => Ok(MatrixNormOrd::NegOne),
        6 => Ok(MatrixNormOrd::Two),
        7 => Ok(MatrixNormOrd::NegTwo),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown matrix_norm ord_code {code} (expected 0..=7)"
        ))),
    }
}

fn decode_cond_ord(code: i32) -> FireResult<MatrixNormOrd> {
    match code {
        0 => Ok(MatrixNormOrd::Two),
        1 => Ok(MatrixNormOrd::NegTwo),
        2 => Ok(MatrixNormOrd::Fro),
        3 => Ok(MatrixNormOrd::Inf),
        4 => Ok(MatrixNormOrd::NegInf),
        5 => Ok(MatrixNormOrd::One),
        6 => Ok(MatrixNormOrd::NegOne),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown cond ord_code {code} (expected 0..=6)"
        ))),
    }
}

fn decode_fft_norm(code: i32) -> FireResult<FftNorm> {
    match code {
        0 => Ok(FftNorm::Backward),
        1 => Ok(FftNorm::Ortho),
        2 => Ok(FftNorm::Forward),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown FFT norm_code {code} (expected 0=Backward, 1=Ortho, 2=Forward)"
        ))),
    }
}

fn decode_stft_pad_mode(code: i32) -> FireResult<StftPadMode> {
    match code {
        0 => Ok(StftPadMode::Reflect),
        1 => Ok(StftPadMode::Constant),
        2 => Ok(StftPadMode::Replicate),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown STFT pad_mode {code} (expected 0=Reflect, 1=Constant, 2=Replicate)"
        ))),
    }
}

#[inline]
fn decode_opt_positive_usize(v: i64) -> Option<usize> {
    if v <= 0 {
        None
    } else {
        Some(v as usize)
    }
}

#[inline]
fn decode_opt_bool(code: i32) -> Option<bool> {
    if code < 0 {
        None
    } else {
        Some(code != 0)
    }
}

fn insert_pair_into(t0: Tensor, s0: &mut [u64], t1: Tensor, s1: &mut [u64]) -> FireResult<()> {
    let h0 = insert_tensor(t0)?;
    match insert_tensor(t1) {
        Ok(h1) => {
            s0[0] = h0;
            s1[0] = h1;
            Ok(())
        }
        Err(err) => {
            let _ = remove_tensor(h0);
            Err(err)
        }
    }
}

fn insert_triple_into(
    t0: Tensor,
    s0: &mut [u64],
    t1: Tensor,
    s1: &mut [u64],
    t2: Tensor,
    s2: &mut [u64],
) -> FireResult<()> {
    let h0 = insert_tensor(t0)?;
    let h1 = match insert_tensor(t1) {
        Ok(h) => h,
        Err(err) => {
            let _ = remove_tensor(h0);
            return Err(err);
        }
    };
    match insert_tensor(t2) {
        Ok(h2) => {
            s0[0] = h0;
            s1[0] = h1;
            s2[0] = h2;
            Ok(())
        }
        Err(err) => {
            let _ = remove_tensor(h0);
            let _ = remove_tensor(h1);
            Err(err)
        }
    }
}

fn pinv_hermitian(a: &Tensor, rcond_opt: Option<f64>) -> FireResult<Tensor> {
    let (w, v) = eigh(a, 'L')?;
    if a.device() == Device::Meta || a.numel() == 0 {
        return Tensor::zeros(a.dims(), a.dtype(), a.device());
    }
    let n = a.dims()[a.rank() - 1];
    let eff_rcond = match rcond_opt {
        Some(r) => r,
        None => (n as f64) * finfo(a.dtype())?.eps,
    };
    let abs_w = w.abs()?;
    let s_max = abs_w.max_dim(-1, true)?;
    let rcond_t = Tensor::full_with_dtype(&[1], eff_rcond, w.dtype(), w.device())?;
    let tol = s_max.mul(&rcond_t)?;
    let keep = abs_w.gt_tensor(&tol)?;
    let safe_w = Tensor::where_cond(&keep, &w, &Tensor::ones_like(&w)?)?;
    let zero = Tensor::zeros_like(&w)?;
    let w_inv = Tensor::where_cond(&keep, &safe_w.reciprocal()?, &zero)?;
    v.mul(&w_inv.unsqueeze(-2)?)?.matmul(&v.transpose(-2, -1)?)
}

// ---------------------------------------------------------------------------
// Linear Algebra Decompositions & Solvers (Group 9)
// ---------------------------------------------------------------------------

/// Computes QR decomposition (`mode_code`: `0=Reduced, 1=Complete, 2=R`).
///
/// # Safety
/// `out_q` and `out_r` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_qr(
    a: u64,
    mode_code: i32,
    out_q: *mut u64,
    out_r: *mut u64,
) -> i32 {
    catch_status(|| {
        let sq = unsafe { write_slice(out_q, 1, "out_q")? };
        let sr = unsafe { write_slice(out_r, 1, "out_r")? };
        let ta = get_tensor(a)?;
        let mode = decode_qr_mode(mode_code)?;
        let (q, r) = qr(&ta, mode)?;
        insert_pair_into(q, sq, r, sr)
    })
}

/// Computes Singular Value Decomposition `A = U @ diag(S) @ Vh`.
///
/// # Safety
/// `out_u`, `out_s`, and `out_vh` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_svd(
    a: u64,
    full_matrices: i32,
    out_u: *mut u64,
    out_s: *mut u64,
    out_vh: *mut u64,
) -> i32 {
    catch_status(|| {
        let su = unsafe { write_slice(out_u, 1, "out_u")? };
        let ss = unsafe { write_slice(out_s, 1, "out_s")? };
        let svh = unsafe { write_slice(out_vh, 1, "out_vh")? };
        let ta = get_tensor(a)?;
        let (u, s, vh) = svd(&ta, full_matrices != 0)?;
        insert_triple_into(u, su, s, ss, vh, svh)
    })
}

/// Computes singular values of `a` in descending order.
#[no_mangle]
pub extern "C" fn fire_linalg_svdvals(a: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        insert_tensor(svdvals(&ta)?)
    })
}

/// Computes Cholesky decomposition (`upper != 0` returns upper triangular `U`).
#[no_mangle]
pub extern "C" fn fire_linalg_cholesky(a: u64, upper: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        insert_tensor(cholesky(&ta, upper != 0)?)
    })
}

/// Computes compact partial-pivoting LU factorization `(LU, pivots)`.
///
/// # Safety
/// `out_lu` and `out_pivots` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_lu_factor(
    a: u64,
    out_lu: *mut u64,
    out_pivots: *mut u64,
) -> i32 {
    catch_status(|| {
        let slu = unsafe { write_slice(out_lu, 1, "out_lu")? };
        let spiv = unsafe { write_slice(out_pivots, 1, "out_pivots")? };
        let ta = get_tensor(a)?;
        let (lu_t, piv_t) = lu_factor(&ta)?;
        insert_pair_into(lu_t, slu, piv_t, spiv)
    })
}

/// Computes unpacked partial-pivoting LU decomposition `(P, L, U)`.
///
/// # Safety
/// `out_p`, `out_l`, and `out_u` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_lu(
    a: u64,
    out_p: *mut u64,
    out_l: *mut u64,
    out_u: *mut u64,
) -> i32 {
    catch_status(|| {
        let sp = unsafe { write_slice(out_p, 1, "out_p")? };
        let sl = unsafe { write_slice(out_l, 1, "out_l")? };
        let su = unsafe { write_slice(out_u, 1, "out_u")? };
        let ta = get_tensor(a)?;
        let (p, l, u) = lu(&ta)?;
        insert_triple_into(p, sp, l, sl, u, su)
    })
}

/// Solves a square linear system using compact LU factorization `(lu, pivots)`.
#[no_mangle]
pub extern "C" fn fire_linalg_lu_solve(
    lu: u64,
    pivots: u64,
    b: u64,
    left: i32,
    adjoint: i32,
) -> u64 {
    catch_handle(|| {
        let tlu = get_tensor(lu)?;
        let tpiv = get_tensor(pivots)?;
        let tb = get_tensor(b)?;
        insert_tensor(lu_solve(&tlu, &tpiv, &tb, left != 0, adjoint != 0)?)
    })
}

/// Solves `A @ X = B` (`left != 0`) or `X @ A = B` (`left == 0`).
#[no_mangle]
pub extern "C" fn fire_linalg_solve(a: u64, b: u64, left: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let out = if left != 0 {
            solve(&ta, &tb)?
        } else {
            if ta.rank() < 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "solve: expected A with at least 2 dimensions, got shape {}",
                    ta.shape()
                )));
            }
            let at = ta.transpose(-2, -1)?;
            if is_vector_rhs(ta.dims(), tb.dims()) {
                solve(&at, &tb)?
            } else {
                if tb.rank() < 2 {
                    return Err(FireError::ShapeMismatch(format!(
                        "solve: expected B with at least 2 dimensions for matrix RHS, got shape {}",
                        tb.shape()
                    )));
                }
                solve(&at, &tb.transpose(-2, -1)?)?.transpose(-2, -1)?
            }
        };
        insert_tensor(out)
    })
}

/// Solves a triangular linear system `A @ X = B` (`left != 0`) or `X @ A = B` (`left == 0`).
#[no_mangle]
pub extern "C" fn fire_linalg_solve_triangular(
    a: u64,
    b: u64,
    upper: i32,
    left: i32,
    unitriangular: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(solve_triangular(
            &ta,
            &tb,
            upper != 0,
            left != 0,
            unitriangular != 0,
        )?)
    })
}

/// Computes matrix inverse `A^{-1}`.
#[no_mangle]
pub extern "C" fn fire_linalg_inv(a: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        insert_tensor(inv(&ta)?)
    })
}

/// Computes Moore-Penrose pseudoinverse `A^+`.
#[no_mangle]
pub extern "C" fn fire_linalg_pinv(a: u64, has_rcond: i32, rcond: f64, hermitian: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let rcond_opt = (has_rcond != 0).then_some(rcond);
        let out = if hermitian != 0 {
            pinv_hermitian(&ta, rcond_opt)?
        } else {
            pinv(&ta, rcond_opt, None, None)?
        };
        insert_tensor(out)
    })
}

/// Computes symmetric eigendecomposition `A = V @ diag(w) @ V^T` (`upper != 0` uses `'U'`, else `'L'`).
///
/// # Safety
/// `out_vals` and `out_vecs` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_eigh(
    a: u64,
    upper: i32,
    out_vals: *mut u64,
    out_vecs: *mut u64,
) -> i32 {
    catch_status(|| {
        let sw = unsafe { write_slice(out_vals, 1, "out_vals")? };
        let sv = unsafe { write_slice(out_vecs, 1, "out_vecs")? };
        let ta = get_tensor(a)?;
        let uplo = if upper != 0 { 'U' } else { 'L' };
        let (vals, vecs) = eigh(&ta, uplo)?;
        insert_pair_into(vals, sw, vecs, sv)
    })
}

/// Computes eigenvalues of a symmetric matrix in ascending order (`upper != 0` uses `'U'`, else `'L'`).
#[no_mangle]
pub extern "C" fn fire_linalg_eigvalsh(a: u64, upper: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let uplo = if upper != 0 { 'U' } else { 'L' };
        insert_tensor(eigvalsh(&ta, uplo)?)
    })
}

/// Computes matrix determinant `det(a)`.
#[no_mangle]
pub extern "C" fn fire_linalg_det(a: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        insert_tensor(det(&ta)?)
    })
}

/// Computes signed log-absolute determinant `(sign, logabsdet)`.
///
/// # Safety
/// `out_sign` and `out_logabsdet` must be valid non-null writable pointers to `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_linalg_slogdet(
    a: u64,
    out_sign: *mut u64,
    out_logabsdet: *mut u64,
) -> i32 {
    catch_status(|| {
        let ssign = unsafe { write_slice(out_sign, 1, "out_sign")? };
        let slog = unsafe { write_slice(out_logabsdet, 1, "out_logabsdet")? };
        let ta = get_tensor(a)?;
        let (sign, logabsdet) = slogdet(&ta)?;
        insert_pair_into(sign, ssign, logabsdet, slog)
    })
}

/// Computes matrix norm (`ord_code`: `0=Fro, 1=Nuc, 2=Inf, 3=NegInf, 4=One, 5=NegOne, 6=Two, 7=NegTwo`).
#[no_mangle]
pub extern "C" fn fire_linalg_matrix_norm(
    a: u64,
    ord_code: i32,
    dim0: isize,
    dim1: isize,
    keepdim: i32,
) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let ord = decode_matrix_norm_ord(ord_code)?;
        insert_tensor(matrix_norm(&ta, ord, (dim0, dim1), keepdim != 0)?)
    })
}

/// Computes matrix condition number (`ord_code`: `0=Two, 1=NegTwo, 2=Fro, 3=Inf, 4=NegInf, 5=One, 6=NegOne`).
#[no_mangle]
pub extern "C" fn fire_linalg_cond(a: u64, ord_code: i32) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let ord = decode_cond_ord(ord_code)?;
        insert_tensor(cond(&ta, Some(ord))?)
    })
}

/// Computes minimum-norm least squares `min_X ||A @ X - B||_F`.
///
/// # Safety
/// `out_sol`, `out_resid`, `out_rank`, and `out_s` must be valid non-null writable pointers to `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_linalg_lstsq(
    a: u64,
    b: u64,
    has_rcond: i32,
    rcond: f64,
    out_sol: *mut u64,
    out_resid: *mut u64,
    out_rank: *mut u64,
    out_s: *mut u64,
) -> i32 {
    catch_status(|| {
        let s_sol = unsafe { write_slice(out_sol, 1, "out_sol")? };
        let s_res = unsafe { write_slice(out_resid, 1, "out_resid")? };
        let s_rnk = unsafe { write_slice(out_rank, 1, "out_rank")? };
        let s_sv = unsafe { write_slice(out_s, 1, "out_s")? };
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        let rcond_opt = (has_rcond != 0).then_some(rcond);
        let res = lstsq(&ta, &tb, rcond_opt)?;
        let mut inserted = Vec::with_capacity(4);
        let write_res: FireResult<()> = (|| {
            let h0 = insert_tensor(res.solution)?;
            inserted.push(h0);
            let h1 = insert_tensor(res.residuals)?;
            inserted.push(h1);
            let h2 = insert_tensor(res.rank)?;
            inserted.push(h2);
            let h3 = insert_tensor(res.singular_values)?;
            inserted.push(h3);
            s_sol[0] = h0;
            s_res[0] = h1;
            s_rnk[0] = h2;
            s_sv[0] = h3;
            Ok(())
        })();
        if let Err(err) = write_res {
            for h in inserted {
                let _ = remove_tensor(h);
            }
            return Err(err);
        }
        Ok(())
    })
}

/// Computes N-D Kronecker product `kron(a, b)`.
#[no_mangle]
pub extern "C" fn fire_kron(a: u64, b: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(kron(&ta, &tb)?)
    })
}

/// Computes 3-element vector cross product along `dim`.
#[no_mangle]
pub extern "C" fn fire_linalg_cross(a: u64, b: u64, dim: isize) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(a)?;
        let tb = get_tensor(b)?;
        insert_tensor(cross(&ta, &tb, dim)?)
    })
}

// ---------------------------------------------------------------------------
// Complex Tensors, FFT, Window Functions & STFT/iSTFT (Group 12)
// ---------------------------------------------------------------------------

/// Packs real and imaginary floating-point tensors into a complex tensor.
#[no_mangle]
pub extern "C" fn fire_complex(real_h: u64, imag_h: u64) -> u64 {
    catch_handle(|| {
        let tr = get_tensor(real_h)?;
        let ti = get_tensor(imag_h)?;
        insert_tensor(complex(&tr, &ti)?)
    })
}

/// Constructs a complex tensor from polar coordinates `(abs, angle)`.
#[no_mangle]
pub extern "C" fn fire_polar(abs_h: u64, angle_h: u64) -> u64 {
    catch_handle(|| {
        let ta = get_tensor(abs_h)?;
        let tang = get_tensor(angle_h)?;
        insert_tensor(polar(&ta, &tang)?)
    })
}

/// Returns a zero-copy real `[..., 2]` view of a complex tensor.
#[no_mangle]
pub extern "C" fn fire_view_as_real(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(view_as_real(&tx)?)
    })
}

/// Views a real `[..., 2]` tensor as a complex `[...]` tensor.
#[no_mangle]
pub extern "C" fn fire_view_as_complex(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(view_as_complex(&tx)?)
    })
}

/// Returns the real part of `x`.
#[no_mangle]
pub extern "C" fn fire_tensor_real(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(real(&tx)?)
    })
}

/// Returns the imaginary part of `x`.
#[no_mangle]
pub extern "C" fn fire_tensor_imag(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(imag(&tx)?)
    })
}

/// Returns the elementwise complex conjugate of `x`.
#[no_mangle]
pub extern "C" fn fire_tensor_conj(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(conj(&tx)?)
    })
}

/// Returns the elementwise phase angle `atan2(im, re)` of `x`.
#[no_mangle]
pub extern "C" fn fire_tensor_angle(x: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        insert_tensor(angle(&tx)?)
    })
}

/// Computes a 1D FFT transform (`kind`: `0=fft, 1=ifft, 2=rfft, 3=irfft, 4=hfft, 5=ihfft`;
/// `n <= 0` => `None`; `norm_code`: `0=Backward, 1=Ortho, 2=Forward`).
#[no_mangle]
pub extern "C" fn fire_fft_1d(kind: i32, x: u64, n: i64, dim: isize, norm_code: i32) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let n_opt = decode_opt_positive_usize(n);
        let norm = decode_fft_norm(norm_code)?;
        let out = match kind {
            0 => fft(&tx, n_opt, dim, norm)?,
            1 => ifft(&tx, n_opt, dim, norm)?,
            2 => rfft(&tx, n_opt, dim, norm)?,
            3 => irfft(&tx, n_opt, dim, norm)?,
            4 => hfft(&tx, n_opt, dim, norm)?,
            5 => ihfft(&tx, n_opt, dim, norm)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fft_1d kind {kind} (expected 0=fft, 1=ifft, 2=rfft, 3=irfft, 4=hfft, 5=ihfft)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes an N-D FFT transform (`kind`: `0=fftn, 1=ifftn, 2=rfftn, 3=irfftn`;
/// `s_len == 0` => `None`; `dims_len == 0` => `None`; `norm_code`: `0=Backward, 1=Ortho, 2=Forward`).
///
/// # Safety
/// `s` must be valid for reads of `s_len` elements when `s_len > 0`; `dims` for `dims_len` elements when `dims_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_fft_nd(
    kind: i32,
    x: u64,
    s: *const usize,
    s_len: usize,
    dims: *const isize,
    dims_len: usize,
    norm_code: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let s_slice = unsafe { read_slice(s, s_len, "s")? };
        let dims_slice = unsafe { read_slice(dims, dims_len, "dims")? };
        let s_opt = if s_slice.is_empty() {
            None
        } else {
            Some(s_slice)
        };
        let dims_opt = if dims_slice.is_empty() {
            None
        } else {
            Some(dims_slice)
        };
        let norm = decode_fft_norm(norm_code)?;
        let out = match kind {
            0 => fftn(&tx, s_opt, dims_opt, norm)?,
            1 => ifftn(&tx, s_opt, dims_opt, norm)?,
            2 => rfftn(&tx, s_opt, dims_opt, norm)?,
            3 => irfftn(&tx, s_opt, dims_opt, norm)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown fft_nd kind {kind} (expected 0=fftn, 1=ifftn, 2=rfftn, 3=irfftn)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Shifts zero-frequency components (`inverse == 0` => `fftshift`, `inverse != 0` => `ifftshift`).
///
/// # Safety
/// `dims` must be valid for reads of `dims_len` elements when `dims_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_fft_shift(
    x: u64,
    dims: *const isize,
    dims_len: usize,
    inverse: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let dims_slice = unsafe { read_slice(dims, dims_len, "dims")? };
        let dims_opt = if dims_slice.is_empty() {
            None
        } else {
            Some(dims_slice)
        };
        let out = if inverse != 0 {
            ifftshift(&tx, dims_opt)?
        } else {
            fftshift(&tx, dims_opt)?
        };
        insert_tensor(out)
    })
}

/// Computes DFT sample frequencies (`is_real != 0` => `rfftfreq`, else `fftfreq`).
#[no_mangle]
pub extern "C" fn fire_fft_freq(n: usize, d: f64, is_real: i32, dtype: i32, device: i32) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let out = if is_real != 0 {
            rfftfreq(n, d, dt, dev)?
        } else {
            fftfreq(n, d, dt, dev)?
        };
        insert_tensor(out)
    })
}

/// Generates a 1D spectral window (`kind`: `0=hann, 1=hamming, 2=blackman, 3=bartlett`).
#[no_mangle]
pub extern "C" fn fire_window_fn(
    kind: i32,
    window_length: usize,
    periodic: i32,
    dtype: i32,
    device: i32,
) -> u64 {
    catch_handle(|| {
        let dt = decode_dtype(dtype)?;
        let dev = decode_device(device)?;
        let per = periodic != 0;
        let out = match kind {
            0 => hann_window(window_length, per, dt, dev)?,
            1 => hamming_window(window_length, per, 0.54, 0.46, dt, dev)?,
            2 => blackman_window(window_length, per, dt, dev)?,
            3 => bartlett_window(window_length, per, dt, dev)?,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "Unknown window kind {kind} (expected 0=hann, 1=hamming, 2=blackman, 3=bartlett)"
                )));
            }
        };
        insert_tensor(out)
    })
}

/// Computes Short-Time Fourier Transform (`pad_mode`: `0=Reflect, 1=Constant, 2=Replicate`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_stft(
    x: u64,
    n_fft: usize,
    hop_length: i64,
    win_length: i64,
    window: u64,
    center: i32,
    pad_mode: i32,
    normalized: i32,
    onesided: i32,
    return_complex: i32,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_opt_tensor(window)?;
        let pm = decode_stft_pad_mode(pad_mode)?;
        insert_tensor(stft(
            &tx,
            n_fft,
            decode_opt_positive_usize(hop_length),
            decode_opt_positive_usize(win_length),
            tw.as_ref(),
            center != 0,
            pm,
            normalized != 0,
            decode_opt_bool(onesided),
            return_complex != 0,
        )?)
    })
}

/// Computes Inverse Short-Time Fourier Transform (`istft`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn fire_istft(
    x: u64,
    n_fft: usize,
    hop_length: i64,
    win_length: i64,
    window: u64,
    center: i32,
    normalized: i32,
    onesided: i32,
    length: i64,
) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tw = get_opt_tensor(window)?;
        insert_tensor(istft(
            &tx,
            n_fft,
            decode_opt_positive_usize(hop_length),
            decode_opt_positive_usize(win_length),
            tw.as_ref(),
            center != 0,
            normalized != 0,
            decode_opt_bool(onesided),
            decode_opt_positive_usize(length),
        )?)
    })
}

#[cfg(test)]
mod tests {
    use std::ptr;

    use super::*;

    fn make_f64(vals: &[f64], shape: &[usize]) -> u64 {
        let t = Tensor::from_f64(vals, shape, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    }

    #[test]
    fn test_linalg_ffi_roundtrip() {
        // SPD matrix A = [[4, 1], [1, 3]]
        let a = make_f64(&[4.0, 1.0, 1.0, 3.0], &[2, 2]);
        let b = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);

        let (mut q, mut r) = (0u64, 0u64);
        assert_eq!(unsafe { fire_linalg_qr(a, 0, &mut q, &mut r) }, 0);
        assert_ne!(q, 0);
        assert_ne!(r, 0);

        let (mut u, mut s, mut vh) = (0u64, 0u64, 0u64);
        assert_eq!(unsafe { fire_linalg_svd(a, 0, &mut u, &mut s, &mut vh) }, 0);
        let sv = fire_linalg_svdvals(a);
        assert_ne!(sv, 0);

        let chol = fire_linalg_cholesky(a, 0);
        assert_ne!(chol, 0);

        let (mut lu_t, mut piv_t) = (0u64, 0u64);
        assert_eq!(
            unsafe { fire_linalg_lu_factor(a, &mut lu_t, &mut piv_t) },
            0
        );
        let lus = fire_linalg_lu_solve(lu_t, piv_t, b, 1, 0);
        assert_ne!(lus, 0);

        let (mut p, mut l, mut u_lu) = (0u64, 0u64, 0u64);
        assert_eq!(unsafe { fire_linalg_lu(a, &mut p, &mut l, &mut u_lu) }, 0);

        let sol_l = fire_linalg_solve(a, b, 1);
        let sol_r = fire_linalg_solve(a, b, 0);
        assert_ne!(sol_l, 0);
        assert_ne!(sol_r, 0);
        // Check X @ A == B for right solve
        let recon_r = get_tensor(sol_r)
            .unwrap()
            .matmul(&get_tensor(a).unwrap())
            .unwrap()
            .to_f64_vec()
            .unwrap();
        let b_vals = [1.0, 2.0, 3.0, 4.0];
        for (x, y) in recon_r.iter().zip(b_vals.iter()) {
            assert!((x - y).abs() < 1e-10);
        }

        let tri = fire_linalg_solve_triangular(chol, b, 0, 1, 0);
        assert_ne!(tri, 0);

        let inv_h = fire_linalg_inv(a);
        let pinv_h = fire_linalg_pinv(a, 0, 0.0, 0);
        let pinv_herm = fire_linalg_pinv(a, 0, 0.0, 1);
        let v_inv = get_tensor(inv_h).unwrap().to_f64_vec().unwrap();
        let v_herm = get_tensor(pinv_herm).unwrap().to_f64_vec().unwrap();
        for (x, y) in v_inv.iter().zip(v_herm.iter()) {
            assert!((x - y).abs() < 1e-10);
        }

        let (mut ew, mut ev) = (0u64, 0u64);
        assert_eq!(unsafe { fire_linalg_eigh(a, 0, &mut ew, &mut ev) }, 0);
        let ews = fire_linalg_eigvalsh(a, 1);
        let det_h = fire_linalg_det(a);
        let (mut sg, mut lad) = (0u64, 0u64);
        assert_eq!(unsafe { fire_linalg_slogdet(a, &mut sg, &mut lad) }, 0);
        let mn = fire_linalg_matrix_norm(a, 0, -2, -1, 0);
        let cn = fire_linalg_cond(a, 0);

        let (mut ls_sol, mut ls_res, mut ls_rk, mut ls_sv) = (0u64, 0u64, 0u64, 0u64);
        assert_eq!(
            unsafe {
                fire_linalg_lstsq(
                    a,
                    b,
                    0,
                    0.0,
                    &mut ls_sol,
                    &mut ls_res,
                    &mut ls_rk,
                    &mut ls_sv,
                )
            },
            0
        );

        let kr = fire_kron(a, b);
        assert_eq!(get_tensor(kr).unwrap().dims(), &[4, 4]);
        let v1 = make_f64(&[1.0, 0.0, 0.0], &[3]);
        let v2 = make_f64(&[0.0, 1.0, 0.0], &[3]);
        let cr = fire_linalg_cross(v1, v2, -1);
        assert_eq!(
            get_tensor(cr).unwrap().to_f64_vec().unwrap(),
            vec![0.0, 0.0, 1.0]
        );

        // Null pointer rejected
        assert_eq!(unsafe { fire_linalg_qr(a, 0, ptr::null_mut(), &mut r) }, -1);

        for h in [
            a, b, q, r, u, s, vh, sv, chol, lu_t, piv_t, lus, p, l, u_lu, sol_l, sol_r, tri, inv_h,
            pinv_h, pinv_herm, ew, ev, ews, det_h, sg, lad, mn, cn, ls_sol, ls_res, ls_rk, ls_sv,
            kr, v1, v2, cr,
        ] {
            let _ = remove_tensor(h);
        }
    }

    #[test]
    fn test_complex_fft_windows_stft_ffi() {
        let re = make_f64(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let im = make_f64(&[0.5, -0.5, 1.0, -1.0], &[4]);
        let c = fire_complex(re, im);
        assert_ne!(c, 0);
        let pol = fire_polar(re, im);
        let vr = fire_view_as_real(c);
        let vc = fire_view_as_complex(vr);
        let r_out = fire_tensor_real(c);
        let i_out = fire_tensor_imag(c);
        let cj = fire_tensor_conj(c);
        let ang = fire_tensor_angle(c);

        let f1 = fire_fft_1d(0, c, -1, -1, 0);
        let if1 = fire_fft_1d(1, f1, -1, -1, 0);
        let rf = fire_fft_1d(2, re, -1, -1, 0);
        let irf = fire_fft_1d(3, rf, 4, -1, 0);
        let sh = unsafe { fire_fft_shift(re, ptr::null(), 0, 0) };
        let ish = unsafe { fire_fft_shift(sh, ptr::null(), 0, 1) };
        assert_eq!(
            get_tensor(ish).unwrap().to_f64_vec().unwrap(),
            vec![1.0, 2.0, 3.0, 4.0]
        );

        let mat = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let fn_h = unsafe { fire_fft_nd(0, mat, ptr::null(), 0, ptr::null(), 0, 1) };
        let ifn_h = unsafe { fire_fft_nd(1, fn_h, ptr::null(), 0, ptr::null(), 0, 1) };

        let freq = fire_fft_freq(8, 1.0, 0, 8, 0);
        let rfreq = fire_fft_freq(8, 1.0, 1, 8, 0);
        let win = fire_window_fn(0, 8, 1, 8, 0);
        let sig = make_f64(
            &[
                0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0, -0.1, -0.2, -0.3, -0.2, -0.1, 0.0,
            ],
            &[16],
        );
        let spec = fire_stft(sig, 8, 4, 8, win, 1, 0, 0, 1, 1);
        let recon = fire_istft(spec, 8, 4, 8, win, 1, 0, 1, 16);
        assert_ne!(spec, 0);
        assert_ne!(recon, 0);
        let orig_v = get_tensor(sig).unwrap().to_f64_vec().unwrap();
        let rec_v = get_tensor(recon).unwrap().to_f64_vec().unwrap();
        for (x, y) in orig_v.iter().zip(rec_v.iter()) {
            assert!((x - y).abs() < 1e-10);
        }

        for h in [
            re, im, c, pol, vr, vc, r_out, i_out, cj, ang, f1, if1, rf, irf, sh, ish, mat, fn_h,
            ifn_h, freq, rfreq, win, sig, spec, recon,
        ] {
            let _ = remove_tensor(h);
        }
    }
}
