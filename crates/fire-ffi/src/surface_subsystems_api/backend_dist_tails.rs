//! Runtime device/backend inspection, kernel catalog counts, and distribution/transform tails.
//!
//! `fire_cuda_is_available` & `fire_cuda_device_count` live in `ops_api.rs`,
//! `fire_rocm_is_available` & `fire_rocm_device_count` live in `high_priority_api`,
//! and `fire_igpu_is_available` lives in `compile_api.rs`.

use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};

use fire_backend::cuda::{cuda_device_name, cuda_full_kernel_catalog};
use fire_backend::rocm::{rocm_device_name, rocm_full_kernel_catalog};
use fire_backend::{
    device_name, empty_cache, igpu_is_available, memory_stats, reset_peak_memory, synchronize,
};
use fire_distributions::{
    ContinuousBernoulli, CorrCholeskyTransform, Distribution, FisherSnedecor, GeneralizedPareto,
    InverseGamma, Kumaraswamy, LowRankMultivariateNormal, OneHotCategoricalStraightThrough,
    Transform,
};
use fire_tensor::Tensor;
use fire_types::{with_default_generator, Device, FireError, FireResult, Generator};

use super::{check_disjoint_u64_ptrs, validate_req_out_ptr};
use crate::handles::{
    catch_handle, catch_status, clear_last_error, get_tensor, insert_tensor, read_slice,
    set_last_error_raw,
};

fn catch_usize<F>(f: F) -> usize
where
    F: FnOnce() -> usize,
{
    match catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        f()
    })) {
        Ok(v) => v,
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            0
        }
    }
}

fn with_dist_rng<F>(has_seed: c_int, seed: u64, f: F) -> FireResult<Tensor>
where
    F: FnOnce(&mut Generator) -> FireResult<Tensor>,
{
    if has_seed != 0 {
        let mut gen = Generator::new(seed);
        f(&mut gen)
    } else {
        with_default_generator(f)
    }
}

fn decode_device_kind(device_kind: u32, ordinal: usize) -> FireResult<Device> {
    match device_kind {
        0 => Ok(Device::Cpu),
        1 => Ok(Device::Igpu),
        2 => Ok(Device::Cuda(ordinal)),
        3 => Ok(Device::Rocm(ordinal)),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown device_kind {device_kind} (expected 0=cpu, 1=igpu, 2=cuda, 3=rocm)"
        ))),
    }
}

fn validate_opt_u64_ptr(ptr: *mut u64, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Ok(());
    }
    validate_req_out_ptr(ptr, name)
}

fn validate_cstr_out_buf(buf: *mut c_char, buf_len: usize, name: &str) -> FireResult<()> {
    if buf.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null output buffer pointer for '{name}'"
        )));
    }
    if buf_len == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Output buffer length for '{name}' must be >= 1"
        )));
    }
    if buf_len > isize::MAX as usize {
        return Err(FireError::InvalidArgument(format!(
            "Output buffer length overflow for '{name}' (buf_len={buf_len})"
        )));
    }
    if (buf as usize).checked_add(buf_len).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output buffer address overflow for '{name}'"
        )));
    }
    Ok(())
}

/// Writes `text` as a NUL-terminated UTF-8 string into `buf[..buf_len]`, truncating cleanly on
/// UTF-8 character boundaries if `text` exceeds `buf_len - 1` bytes.
///
/// # Safety
/// `buf` must be valid for writes of `buf_len` bytes when `buf_len > 0`.
unsafe fn write_cstr_buf(
    text: &str,
    buf: *mut c_char,
    buf_len: usize,
    name: &str,
) -> FireResult<()> {
    validate_cstr_out_buf(buf, buf_len, name)?;
    let clean = text.replace('\0', " ");
    let bytes = clean.as_bytes();
    let max_copy = buf_len - 1;
    let mut copy_len = bytes.len().min(max_copy);
    while copy_len > 0 && !clean.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    let dst = buf.cast::<u8>();
    // SAFETY: `buf` was validated non-null, `buf_len >= 1`, `buf_len <= isize::MAX`, and
    // non-wrapping; `copy_len < buf_len`, `clean` is a freshly allocated `String` that cannot
    // overlap `buf`, and caller guarantees `buf` is writable for `buf_len` bytes.
    unsafe {
        if copy_len > 0 {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, copy_len);
        }
        dst.add(copy_len).write(0u8);
    }
    Ok(())
}

fn eval_dist_basic<D: Distribution>(
    dist: &D,
    name: &str,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: &[usize],
) -> FireResult<Tensor> {
    match op {
        0 => dist.log_prob(&get_tensor(value)?),
        1 => dist.mean(),
        2 => dist.variance(),
        3 => dist.entropy(),
        4 => with_dist_rng(has_seed, seed, |rng| dist.rsample(sample_shape, rng)),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown {name} op code {op} (expected 0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample)"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_dist_with_cdf<D, FCdf, FIcdf>(
    dist: &D,
    name: &str,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: &[usize],
    cdf_fn: FCdf,
    icdf_fn: FIcdf,
) -> FireResult<Tensor>
where
    D: Distribution,
    FCdf: FnOnce(&D, &Tensor) -> FireResult<Tensor>,
    FIcdf: FnOnce(&D, &Tensor) -> FireResult<Tensor>,
{
    match op {
        0..=4 => eval_dist_basic(dist, name, value, op, seed, has_seed, sample_shape),
        5 => cdf_fn(dist, &get_tensor(value)?),
        6 => icdf_fn(dist, &get_tensor(value)?),
        _ => Err(FireError::InvalidArgument(format!(
            "Unknown {name} op code {op} (expected 0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample, 5=cdf, 6=icdf)"
        ))),
    }
}

/// Writes the NUL-terminated UTF-8 name of `cuda:<ordinal>` into `buf[..buf_len]`.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// `buf` must be valid for writes of `buf_len` bytes when `buf_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_cuda_get_device_name(
    ordinal: usize,
    buf: *mut c_char,
    buf_len: usize,
) -> c_int {
    catch_status(|| {
        validate_cstr_out_buf(buf, buf_len, "buf")?;
        let name = cuda_device_name(ordinal);
        // SAFETY: Caller guarantees `buf` is valid for `buf_len` writable bytes; validated above.
        unsafe { write_cstr_buf(&name, buf, buf_len, "buf") }
    })
}

/// Returns the total number of standalone CUDA NVRTC kernels in `full_kernel_catalog()` (80).
#[no_mangle]
pub extern "C" fn fire_cuda_kernel_catalog_count() -> usize {
    catch_usize(|| cuda_full_kernel_catalog().len())
}

/// Writes the NUL-terminated UTF-8 name of `rocm:<ordinal>` into `buf[..buf_len]`.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// `buf` must be valid for writes of `buf_len` bytes when `buf_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_rocm_get_device_name(
    ordinal: usize,
    buf: *mut c_char,
    buf_len: usize,
) -> c_int {
    catch_status(|| {
        validate_cstr_out_buf(buf, buf_len, "buf")?;
        let name = rocm_device_name(ordinal);
        // SAFETY: Caller guarantees `buf` is valid for `buf_len` writable bytes; validated above.
        unsafe { write_cstr_buf(&name, buf, buf_len, "buf") }
    })
}

/// Returns the total number of standalone ROCm HIPRTC kernels in `full_kernel_catalog()` (80).
#[no_mangle]
pub extern "C" fn fire_rocm_kernel_catalog_count() -> usize {
    catch_usize(|| rocm_full_kernel_catalog().len())
}

/// Returns the number of discovered OpenCL iGPU devices (`1` when available, `0` otherwise).
#[no_mangle]
pub extern "C" fn fire_igpu_device_count() -> usize {
    catch_usize(|| usize::from(igpu_is_available()))
}

/// Writes the NUL-terminated UTF-8 name of the OpenCL iGPU device into `buf[..buf_len]`.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// `buf` must be valid for writes of `buf_len` bytes when `buf_len > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_igpu_get_device_name(buf: *mut c_char, buf_len: usize) -> c_int {
    catch_status(|| {
        validate_cstr_out_buf(buf, buf_len, "buf")?;
        let name = device_name(Device::Igpu);
        // SAFETY: Caller guarantees `buf` is valid for `buf_len` writable bytes; validated above.
        unsafe { write_cstr_buf(&name, buf, buf_len, "buf") }
    })
}

/// Queries allocator memory telemetry for `(device_kind, ordinal)` where
/// `device_kind` is `0=cpu, 1=igpu, 2=cuda, 3=rocm`. Any output pointer may be null to skip it.
/// Returns `0` on success or `-1` on error.
///
/// # Safety
/// Every non-null `out_*` pointer must be valid, aligned, pairwise non-overlapping, and writable
/// for a single `u64`.
#[no_mangle]
pub unsafe extern "C" fn fire_device_memory_stats(
    device_kind: u32,
    ordinal: usize,
    out_allocated: *mut u64,
    out_peak_allocated: *mut u64,
    out_reserved: *mut u64,
    out_peak_reserved: *mut u64,
) -> c_int {
    catch_status(|| {
        let dev = decode_device_kind(device_kind, ordinal)?;
        let slots = [
            (out_allocated, "out_allocated"),
            (out_peak_allocated, "out_peak_allocated"),
            (out_reserved, "out_reserved"),
            (out_peak_reserved, "out_peak_reserved"),
        ];
        for &(ptr, name) in &slots {
            validate_opt_u64_ptr(ptr, name)?;
        }
        for (i, &(ptr_a, name_a)) in slots.iter().enumerate() {
            for &(ptr_b, name_b) in &slots[i + 1..] {
                check_disjoint_u64_ptrs(ptr_a, name_a, ptr_b, name_b)?;
            }
        }

        let s = memory_stats(dev);
        let allocated = s.active_bytes as u64;
        let peak_allocated = s.peak_active_bytes as u64;
        let reserved_usize = s.active_bytes.saturating_add(s.reserved_pooled_bytes);
        let reserved = reserved_usize as u64;
        let peak_reserved = s.peak_active_bytes.max(reserved_usize) as u64;

        // SAFETY: Every non-null pointer was verified aligned, non-wrapping, and pairwise 8-byte
        // disjoint for `u64`; caller guarantees writability.
        unsafe {
            if !out_allocated.is_null() {
                out_allocated.write(allocated);
            }
            if !out_peak_allocated.is_null() {
                out_peak_allocated.write(peak_allocated);
            }
            if !out_reserved.is_null() {
                out_reserved.write(reserved);
            }
            if !out_peak_reserved.is_null() {
                out_peak_reserved.write(peak_reserved);
            }
        }
        Ok(())
    })
}

/// Releases all idle cached slab buffers for `(device_kind, ordinal)` (`0=cpu, 1=igpu, 2=cuda, 3=rocm`).
#[no_mangle]
pub extern "C" fn fire_device_empty_cache(device_kind: u32, ordinal: usize) -> c_int {
    catch_status(|| {
        let dev = decode_device_kind(device_kind, ordinal)?;
        fire_tensor::clear_inference_weight_cache_for_device(dev);
        empty_cache(dev);
        Ok(())
    })
}

/// Synchronizes all pending commands on `(device_kind, ordinal)` (`0=cpu, 1=igpu, 2=cuda, 3=rocm`).
#[no_mangle]
pub extern "C" fn fire_device_synchronize(device_kind: u32, ordinal: usize) -> c_int {
    catch_status(|| {
        let dev = decode_device_kind(device_kind, ordinal)?;
        synchronize(dev)
    })
}

/// Resets the peak active memory watermark for `(device_kind, ordinal)` (`0=cpu, 1=igpu, 2=cuda, 3=rocm`).
#[no_mangle]
pub extern "C" fn fire_device_reset_peak_memory_stats(device_kind: u32, ordinal: usize) -> c_int {
    catch_status(|| {
        let dev = decode_device_kind(device_kind, ordinal)?;
        reset_peak_memory(dev);
        Ok(())
    })
}

/// Evaluates `CorrCholeskyTransform` forward (`inverse == 0`) or inverse (`inverse != 0`).
#[no_mangle]
pub extern "C" fn fire_dist_transform_corr_cholesky(x: u64, inverse: c_int) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let tr = CorrCholeskyTransform::new();
        let out = if inverse != 0 {
            tr.inv(&tx)?
        } else {
            tr.call(&tx)?
        };
        insert_tensor(out)
    })
}

/// Evaluates `CorrCholeskyTransform::log_abs_det_jacobian(x, y)`.
#[no_mangle]
pub extern "C" fn fire_dist_transform_corr_cholesky_ladj(x: u64, y: u64) -> u64 {
    catch_handle(|| {
        let tx = get_tensor(x)?;
        let ty = get_tensor(y)?;
        let tr = CorrCholeskyTransform::new();
        insert_tensor(tr.log_abs_det_jacobian(&tx, &ty)?)
    })
}

/// Evaluates `LowRankMultivariateNormal(loc, cov_factor, cov_diag)` for
/// `op`: `0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample`.
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_low_rank_mvn_eval(
    loc: u64,
    cov_factor: u64,
    cov_diag: u64,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let dist = LowRankMultivariateNormal::new(
            get_tensor(loc)?,
            get_tensor(cov_factor)?,
            get_tensor(cov_diag)?,
        )?;
        let out = eval_dist_basic(
            &dist,
            "LowRankMultivariateNormal",
            value,
            op,
            seed,
            has_seed,
            shape,
        )?;
        insert_tensor(out)
    })
}

/// Evaluates `Kumaraswamy(c1, c0)` for
/// `op`: `0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample, 5=cdf, 6=icdf`.
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_kumaraswamy_eval(
    c1: u64,
    c0: u64,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let dist = Kumaraswamy::new(get_tensor(c1)?, get_tensor(c0)?)?;
        let out = eval_dist_with_cdf(
            &dist,
            "Kumaraswamy",
            value,
            op,
            seed,
            has_seed,
            shape,
            Kumaraswamy::cdf,
            Kumaraswamy::icdf,
        )?;
        insert_tensor(out)
    })
}

/// Evaluates `InverseGamma(conc, rate)` for
/// `op`: `0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample`.
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_inverse_gamma_eval(
    conc: u64,
    rate: u64,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let dist = InverseGamma::new(get_tensor(conc)?, get_tensor(rate)?)?;
        let out = eval_dist_basic(&dist, "InverseGamma", value, op, seed, has_seed, shape)?;
        insert_tensor(out)
    })
}

/// Evaluates `FisherSnedecor(df1, df2)` for
/// `op`: `0=log_prob, 1=mean, 2=variance, 4=rsample` (`3=entropy` returns an error as undefined).
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_fisher_snedecor_eval(
    df1: u64,
    df2: u64,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let dist = FisherSnedecor::new(get_tensor(df1)?, get_tensor(df2)?)?;
        let out = eval_dist_basic(&dist, "FisherSnedecor", value, op, seed, has_seed, shape)?;
        insert_tensor(out)
    })
}

/// Evaluates `GeneralizedPareto(loc, scale, conc)` for
/// `op`: `0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample, 5=cdf, 6=icdf`.
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_generalized_pareto_eval(
    loc: u64,
    scale: u64,
    conc: u64,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let dist = GeneralizedPareto::new(get_tensor(loc)?, get_tensor(scale)?, get_tensor(conc)?)?;
        let out = eval_dist_with_cdf(
            &dist,
            "GeneralizedPareto",
            value,
            op,
            seed,
            has_seed,
            shape,
            GeneralizedPareto::cdf,
            GeneralizedPareto::icdf,
        )?;
        insert_tensor(out)
    })
}

/// Evaluates `ContinuousBernoulli` from `probs` (`is_logits == 0`) or `logits` (`is_logits != 0`)
/// with Taylor unstable-region bounds `(lim_lo, lim_hi)` for
/// `op`: `0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample, 5=cdf, 6=icdf`.
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_continuous_bernoulli_eval(
    param: u64,
    is_logits: c_int,
    lim_lo: f64,
    lim_hi: f64,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let p = get_tensor(param)?;
        let lims = (lim_lo, lim_hi);
        let dist = if is_logits != 0 {
            ContinuousBernoulli::from_logits_with_lims(p, lims)?
        } else {
            ContinuousBernoulli::from_probs_with_lims(p, lims)?
        };
        let out = eval_dist_with_cdf(
            &dist,
            "ContinuousBernoulli",
            value,
            op,
            seed,
            has_seed,
            shape,
            ContinuousBernoulli::cdf,
            ContinuousBernoulli::icdf,
        )?;
        insert_tensor(out)
    })
}

/// Evaluates `OneHotCategoricalStraightThrough` from `probs` (`is_logits == 0`) or `logits`
/// (`is_logits != 0`) for `op`: `0=log_prob, 1=mean, 2=variance, 3=entropy, 4=rsample`.
///
/// # Safety
/// When `op == 4`, `sample_shape` must be valid for reads of `sample_ndim` elements when `sample_ndim > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_dist_one_hot_cat_st_eval(
    param: u64,
    is_logits: c_int,
    value: u64,
    op: u32,
    seed: u64,
    has_seed: c_int,
    sample_shape: *const usize,
    sample_ndim: usize,
) -> u64 {
    catch_handle(|| {
        let shape: &[usize] = if op == 4 {
            // SAFETY: Caller guarantees `sample_shape` is readable for `sample_ndim` elements when `sample_ndim > 0`.
            unsafe { read_slice(sample_shape, sample_ndim, "sample_shape")? }
        } else {
            &[]
        };
        let p = get_tensor(param)?;
        let dist = if is_logits != 0 {
            OneHotCategoricalStraightThrough::from_logits(p)?
        } else {
            OneHotCategoricalStraightThrough::from_probs(p)?
        };
        let out = eval_dist_basic(
            &dist,
            "OneHotCategoricalStraightThrough",
            value,
            op,
            seed,
            has_seed,
            shape,
        )?;
        insert_tensor(out)
    })
}
