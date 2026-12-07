//! Wave 12 C-ABI entrypoints for `nn::init` (`init_ext`), `nn::utils` parameter vectorization /
//! Conv-BN / Linear-BN fusion / weight & spectral norm removal, runtime device/backend inspection
//! & kernel catalog counts (`cuda`, `rocm`, `igpu`), and Wave 12 distribution & transform tails.

use std::os::raw::{c_char, c_int};
use std::panic::{catch_unwind, AssertUnwindSafe};

use fire_backend::cuda::{cuda_device_name, full_kernel_catalog as cuda_full_kernel_catalog};
use fire_backend::rocm::{
    kernels::full_kernel_catalog as rocm_full_kernel_catalog, rocm_device_name,
};
use fire_backend::{
    device_name, empty_cache, igpu_is_available, memory_stats, reset_peak_memory, synchronize,
};
use fire_distributions::{
    ContinuousBernoulli, CorrCholeskyTransform, Distribution, FisherSnedecor, GeneralizedPareto,
    InverseGamma, Kumaraswamy, LowRankMultivariateNormal, OneHotCategoricalStraightThrough,
    Transform,
};
use fire_nn::init_ext;
use fire_nn::utils_and_lazy_ext::{
    fuse_conv_bn_weights, fuse_linear_bn_weights, parameters_to_vector,
    remove_spectral_norm_tensor, remove_weight_norm_tensor, vector_to_parameters,
};
use fire_tensor::Tensor;
use fire_types::{with_default_generator, Device, FireError, FireResult, Generator};

use crate::handles::{
    catch_handle, catch_status, clear_last_error, get_tensor, insert_tensor, read_cstr, read_slice,
    remove_tensor, set_last_error_raw,
};

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

fn catch_usize<F>(f: F) -> usize
where
    F: FnOnce() -> usize,
{
    clear_last_error();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(_) => {
            set_last_error_raw("BACKEND_ERROR", "Internal panic caught at FFI boundary");
            0
        }
    }
}

fn get_opt_tensor(id: u64) -> FireResult<Option<Tensor>> {
    if id == 0 {
        Ok(None)
    } else {
        Ok(Some(get_tensor(id)?))
    }
}

fn with_opt_seeded_gen<R, F>(has_seed: c_int, seed: u64, f: F) -> FireResult<R>
where
    F: FnOnce(Option<&mut Generator>) -> FireResult<R>,
{
    if has_seed != 0 {
        let mut gen = Generator::new(seed);
        f(Some(&mut gen))
    } else {
        f(None)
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

fn validate_req_out_ptr<T>(ptr: *mut T, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Err(FireError::InvalidArgument(format!(
            "Null output pointer for '{name}'"
        )));
    }
    let align = std::mem::align_of::<T>();
    if !(ptr as usize).is_multiple_of(align) {
        return Err(FireError::InvalidArgument(format!(
            "Unaligned output pointer {:p} for '{name}' (required alignment {align})",
            ptr
        )));
    }
    if (ptr as usize)
        .checked_add(std::mem::size_of::<T>())
        .is_none()
    {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name}'"
        )));
    }
    Ok(())
}

fn validate_opt_u64_ptr(ptr: *mut u64, name: &str) -> FireResult<()> {
    if ptr.is_null() {
        return Ok(());
    }
    validate_req_out_ptr(ptr, name)
}

fn check_disjoint_u64_ptrs(a: *mut u64, name_a: &str, b: *mut u64, name_b: &str) -> FireResult<()> {
    let size = std::mem::size_of::<u64>();
    if !a.is_null() && (a as usize).checked_add(size).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name_a}'"
        )));
    }
    if !b.is_null() && (b as usize).checked_add(size).is_none() {
        return Err(FireError::InvalidArgument(format!(
            "Output pointer address overflow for '{name_b}'"
        )));
    }
    if !a.is_null() && !b.is_null() && (a as usize).abs_diff(b as usize) < size {
        return Err(FireError::InvalidArgument(format!(
            "Overlapping output pointers for '{name_a}' and '{name_b}'"
        )));
    }
    Ok(())
}

fn validate_fused_out_pair(out_w: *mut u64, out_b: *mut u64) -> FireResult<()> {
    validate_req_out_ptr(out_w, "out_w")?;
    validate_req_out_ptr(out_b, "out_b")?;
    check_disjoint_u64_ptrs(out_w, "out_w", out_b, "out_b")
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

/// Validates two 8-byte disjoint non-null aligned `u64` output slots, inserts `(fused_w, fused_b)`
/// atomically (rolling back `fused_w` if inserting `fused_b` fails), and writes both handles.
///
/// # Safety
/// `out_w` and `out_b` must each be non-overlapping, aligned, non-null pointers writable for one `u64`.
unsafe fn store_fused_pair(
    fused_w: Tensor,
    fused_b: Tensor,
    out_w: *mut u64,
    out_b: *mut u64,
) -> FireResult<()> {
    validate_fused_out_pair(out_w, out_b)?;

    let w_h = insert_tensor(fused_w)?;
    let b_h = match insert_tensor(fused_b) {
        Ok(h) => h,
        Err(err) => {
            let _ = remove_tensor(w_h);
            return Err(err);
        }
    };
    // SAFETY: `out_w` and `out_b` were verified non-null, aligned, non-wrapping, and 8-byte
    // disjoint for `u64`; caller guarantees both point to valid writable `u64` storage.
    unsafe {
        out_w.write(w_h);
        out_b.write(b_h);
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

// ---------------------------------------------------------------------------
// 1. `nn::init` (`fire_nn::init_ext`) C-ABI
// ---------------------------------------------------------------------------

/// Computes `torch.nn.init.calculate_gain(nonlinearity, param)` and writes the result to `out_gain`.
///
/// # Safety
/// - `nonlinearity` must be a valid NUL-terminated UTF-8 C string.
/// - `out_gain` must be a valid, aligned, non-null pointer writable for one `f64`.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_init_calculate_gain(
    nonlinearity: *const c_char,
    has_param: c_int,
    param: f64,
    out_gain: *mut f64,
) -> c_int {
    catch_status(|| {
        validate_req_out_ptr(out_gain, "out_gain")?;
        let p = (has_param != 0).then_some(param);
        let gain = {
            // SAFETY: Caller guarantees `nonlinearity` is a valid NUL-terminated UTF-8 string; `read_cstr` rejects null.
            let nl = unsafe { read_cstr(nonlinearity, "nonlinearity")? };
            init_ext::calculate_gain(nl, p)?
        };
        // SAFETY: `out_gain` was validated non-null, aligned for `f64`, and non-wrapping;
        // the `nl` borrow has ended, and caller guarantees `out_gain` is writable for one `f64`.
        unsafe {
            out_gain.write(gain);
        }
        Ok(())
    })
}

/// Fills tensor handle `t` with zeros in place under `no_grad` (`torch.nn.init.zeros_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_zeros_inplace(t: u64) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        init_ext::zeros_(&tensor)?;
        Ok(())
    })
}

/// Fills tensor handle `t` with ones in place under `no_grad` (`torch.nn.init.ones_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_ones_inplace(t: u64) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        init_ext::ones_(&tensor)?;
        Ok(())
    })
}

/// Fills tensor handle `t` with constant `val` in place under `no_grad` (`torch.nn.init.constant_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_constant_inplace(t: u64, val: f64) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        init_ext::constant_(&tensor, val)?;
        Ok(())
    })
}

/// Fills tensor handle `t` in place with `U(a, b)` samples under `no_grad` (`torch.nn.init.uniform_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_uniform_inplace(
    t: u64,
    a: f64,
    b: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::uniform_(&tensor, a, b, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` in place with `N(mean, std^2)` samples under `no_grad` (`torch.nn.init.normal_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_normal_inplace(
    t: u64,
    mean: f64,
    std: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::normal_(&tensor, mean, std, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` in place with Xavier/Glorot uniform values (`torch.nn.init.xavier_uniform_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_xavier_uniform_inplace(
    t: u64,
    gain: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::xavier_uniform_(&tensor, gain, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` in place with Xavier/Glorot normal values (`torch.nn.init.xavier_normal_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_xavier_normal_inplace(
    t: u64,
    gain: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::xavier_normal_(&tensor, gain, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` in place with Kaiming/He uniform values (`torch.nn.init.kaiming_uniform_`).
///
/// # Safety
/// `mode` and `nonlinearity` must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_init_kaiming_uniform_inplace(
    t: u64,
    a: f64,
    mode: *const c_char,
    nonlinearity: *const c_char,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        // SAFETY: Caller guarantees `mode` is a valid NUL-terminated UTF-8 string; `read_cstr` rejects null.
        let mode_str = unsafe { read_cstr(mode, "mode")? };
        // SAFETY: Caller guarantees `nonlinearity` is a valid NUL-terminated UTF-8 string; `read_cstr` rejects null.
        let nl_str = unsafe { read_cstr(nonlinearity, "nonlinearity")? };
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::kaiming_uniform_(&tensor, a, mode_str, nl_str, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` in place with Kaiming/He normal values (`torch.nn.init.kaiming_normal_`).
///
/// # Safety
/// `mode` and `nonlinearity` must be valid NUL-terminated UTF-8 C strings.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_init_kaiming_normal_inplace(
    t: u64,
    a: f64,
    mode: *const c_char,
    nonlinearity: *const c_char,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        // SAFETY: Caller guarantees `mode` is a valid NUL-terminated UTF-8 string; `read_cstr` rejects null.
        let mode_str = unsafe { read_cstr(mode, "mode")? };
        // SAFETY: Caller guarantees `nonlinearity` is a valid NUL-terminated UTF-8 string; `read_cstr` rejects null.
        let nl_str = unsafe { read_cstr(nonlinearity, "nonlinearity")? };
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::kaiming_normal_(&tensor, a, mode_str, nl_str, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` in place with inverse-CDF truncated normal samples in `[a, b]`
/// (`torch.nn.init.trunc_normal_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_trunc_normal_inplace(
    t: u64,
    mean: f64,
    std: f64,
    a: f64,
    b: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::trunc_normal_(&tensor, mean, std, a, b, gen)?;
            Ok(())
        })
    })
}

/// Fills tensor handle `t` (rank >= 2) in place with a (semi-)orthogonal matrix scaled by `gain`
/// (`torch.nn.init.orthogonal_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_orthogonal_inplace(
    t: u64,
    gain: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::orthogonal_(&tensor, gain, gen)?;
            Ok(())
        })
    })
}

/// Fills 2D tensor handle `t` in place with the identity matrix (`torch.nn.init.eye_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_eye_inplace(t: u64) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        init_ext::eye_(&tensor)?;
        Ok(())
    })
}

/// Fills 3D/4D/5D convolution weight tensor `t` in place with the Dirac delta function
/// (`torch.nn.init.dirac_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_dirac_inplace(t: u64, groups: usize) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        init_ext::dirac_(&tensor, groups)?;
        Ok(())
    })
}

/// Fills 2D tensor handle `t` in place with sparse `N(0, std^2)` entries (`torch.nn.init.sparse_`).
#[no_mangle]
pub extern "C" fn fire_nn_init_sparse_inplace(
    t: u64,
    sparsity: f64,
    std: f64,
    has_seed: c_int,
    seed: u64,
) -> c_int {
    catch_status(|| {
        let tensor = get_tensor(t)?;
        with_opt_seeded_gen(has_seed, seed, |gen| {
            init_ext::sparse_(&tensor, sparsity, std, gen)?;
            Ok(())
        })
    })
}

// ---------------------------------------------------------------------------
// 2. `nn::utils` (`fire_nn::utils_and_lazy_ext`) C-ABI
// ---------------------------------------------------------------------------

/// Flattens and concatenates `params[0..count]` tensor handles into a single 1D vector handle
/// (`torch.nn.utils.parameters_to_vector`).
///
/// # Safety
/// `params` must be valid for reads of `count` `u64` tensor handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_parameters_to_vector(params: *const u64, count: usize) -> u64 {
    catch_handle(|| {
        // SAFETY: Caller guarantees `params` is readable for `count` `u64` handles when `count > 0`.
        let ids = unsafe { read_slice(params, count, "params")? };
        let mut tensors = Vec::with_capacity(ids.len());
        for &id in ids {
            tensors.push(get_tensor(id)?);
        }
        insert_tensor(parameters_to_vector(&tensors)?)
    })
}

/// Copies slices of 1D vector handle `vec` into `params[0..count]` in place under `no_grad`
/// (`torch.nn.utils.vector_to_parameters`).
///
/// # Safety
/// `params` must be valid for reads of `count` `u64` tensor handles when `count > 0`.
#[no_mangle]
pub unsafe extern "C" fn fire_nn_vector_to_parameters(
    vec: u64,
    params: *const u64,
    count: usize,
) -> c_int {
    catch_status(|| {
        let v = get_tensor(vec)?;
        // SAFETY: Caller guarantees `params` is readable for `count` `u64` handles when `count > 0`.
        let ids = unsafe { read_slice(params, count, "params")? };
        let mut tensors = Vec::with_capacity(ids.len());
        for &id in ids {
            tensors.push(get_tensor(id)?);
        }
        vector_to_parameters(&v, &tensors)
    })
}

/// Fuses 1D/2D/3D Conv (or ConvTranspose) weights and optional bias (`0` = `None`) with BatchNorm
/// running stats and optional affine parameters (`0` = `None`), writing new handles to `out_w` and
/// `out_b` (`torch.nn.utils.fusion.fuse_conv_bn_weights`).
///
/// # Safety
/// `out_w` and `out_b` must be distinct, aligned, non-null pointers writable for one `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_nn_fuse_conv_bn_weights(
    conv_w: u64,
    conv_b: u64,
    bn_rm: u64,
    bn_rv: u64,
    bn_eps: f64,
    bn_w: u64,
    bn_b: u64,
    transpose: c_int,
    out_w: *mut u64,
    out_b: *mut u64,
) -> c_int {
    catch_status(|| {
        validate_fused_out_pair(out_w, out_b)?;
        let cw = get_tensor(conv_w)?;
        let cb = get_opt_tensor(conv_b)?;
        let rm = get_tensor(bn_rm)?;
        let rv = get_tensor(bn_rv)?;
        let bw = get_opt_tensor(bn_w)?;
        let bb = get_opt_tensor(bn_b)?;
        let (fused_w, fused_b) = fuse_conv_bn_weights(
            &cw,
            cb.as_ref(),
            &rm,
            &rv,
            bn_eps,
            bw.as_ref(),
            bb.as_ref(),
            transpose != 0,
        )?;
        // SAFETY: Caller guarantees `out_w` and `out_b` are non-overlapping writable `u64` pointers;
        // `validate_fused_out_pair` verified non-null, alignment, non-wrapping, and 8-byte disjointness.
        unsafe { store_fused_pair(fused_w, fused_b, out_w, out_b) }
    })
}

/// Fuses Linear weights `[Out, In]` and optional bias (`0` = `None`) with BatchNorm running stats
/// and optional affine parameters (`0` = `None`), writing new handles to `out_w` and `out_b`
/// (`torch.nn.utils.fusion.fuse_linear_bn_weights`).
///
/// # Safety
/// `out_w` and `out_b` must be distinct, aligned, non-null pointers writable for one `u64`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn fire_nn_fuse_linear_bn_weights(
    lin_w: u64,
    lin_b: u64,
    bn_rm: u64,
    bn_rv: u64,
    bn_eps: f64,
    bn_w: u64,
    bn_b: u64,
    out_w: *mut u64,
    out_b: *mut u64,
) -> c_int {
    catch_status(|| {
        validate_fused_out_pair(out_w, out_b)?;
        let lw = get_tensor(lin_w)?;
        let lb = get_opt_tensor(lin_b)?;
        let rm = get_tensor(bn_rm)?;
        let rv = get_tensor(bn_rv)?;
        let bw = get_opt_tensor(bn_w)?;
        let bb = get_opt_tensor(bn_b)?;
        let (fused_w, fused_b) =
            fuse_linear_bn_weights(&lw, lb.as_ref(), &rm, &rv, bn_eps, bw.as_ref(), bb.as_ref())?;
        // SAFETY: Caller guarantees `out_w` and `out_b` are non-overlapping writable `u64` pointers;
        // `validate_fused_out_pair` verified non-null, alignment, non-wrapping, and 8-byte disjointness.
        unsafe { store_fused_pair(fused_w, fused_b, out_w, out_b) }
    })
}

/// Materializes weight-normalized `(weight_g, weight_v)` along `dim` into a single weight tensor
/// handle (`torch.nn.utils.remove_weight_norm`).
#[no_mangle]
pub extern "C" fn fire_nn_remove_weight_norm_tensor(weight_g: u64, weight_v: u64, dim: i64) -> u64 {
    catch_handle(|| {
        let g = get_tensor(weight_g)?;
        let v = get_tensor(weight_v)?;
        let dim_isize = isize::try_from(dim).map_err(|_| {
            FireError::InvalidArgument(format!("remove_weight_norm_tensor: dim {dim} out of range"))
        })?;
        insert_tensor(remove_weight_norm_tensor(&g, &v, dim_isize)?)
    })
}

/// Materializes spectral-normalized `weight / (u^T W v)` with `eps` denominator guard into a
/// single weight tensor handle (`torch.nn.utils.remove_spectral_norm`).
#[no_mangle]
pub extern "C" fn fire_nn_remove_spectral_norm_tensor(
    weight: u64,
    u: u64,
    v: u64,
    eps: f64,
) -> u64 {
    catch_handle(|| {
        let w = get_tensor(weight)?;
        let tu = get_tensor(u)?;
        let tv = get_tensor(v)?;
        insert_tensor(remove_spectral_norm_tensor(&w, &tu, &tv, eps)?)
    })
}

// ---------------------------------------------------------------------------
// 3. Runtime Device / Backend Inspection & Kernel Catalog C-ABI
//    Note: `fire_cuda_is_available` & `fire_cuda_device_count` already exist in `ops_api.rs`,
//    `fire_rocm_is_available` & `fire_rocm_device_count` already exist in `high_priority_api.rs`,
//    and `fire_igpu_is_available` already exists in `compile_api.rs`.
// ---------------------------------------------------------------------------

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

/// Returns the total number of standalone CUDA NVRTC kernels in `full_kernel_catalog()` (56).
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

/// Returns the total number of standalone ROCm HIPRTC kernels in `full_kernel_catalog()` (56).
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

// ---------------------------------------------------------------------------
// 4. `distributions` Wave 12 Tails C-ABI
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use fire_types::DType;
    use std::ffi::{CStr, CString};
    use std::mem::MaybeUninit;
    use std::ptr;

    fn make_f64(data: &[f64], shape: &[usize]) -> FireResult<u64> {
        insert_tensor(Tensor::from_f64(data, shape, Device::Cpu)?)
    }

    fn make_zeros(shape: &[usize]) -> FireResult<u64> {
        insert_tensor(Tensor::zeros(shape, DType::F32, Device::Cpu)?)
    }

    #[test]
    fn nn_init_c_abi_roundtrip() -> FireResult<()> {
        let nl =
            CString::new("leaky_relu").map_err(|e| FireError::InvalidArgument(e.to_string()))?;
        let mut gain = 0.0_f64;
        // SAFETY: `nl` is a valid CString and `&mut gain` is writable for one `f64`.
        assert_eq!(
            unsafe { fire_nn_init_calculate_gain(nl.as_ptr(), 1, 0.2, &mut gain) },
            0
        );
        assert!((gain - (2.0_f64 / 1.04).sqrt()).abs() < 1e-12);

        let t = make_zeros(&[4, 4])?;
        assert_eq!(fire_nn_init_ones_inplace(t), 0);
        assert!(get_tensor(t)?.to_f32_vec()?.iter().all(|&x| x == 1.0));
        assert_eq!(fire_nn_init_zeros_inplace(t), 0);
        assert!(get_tensor(t)?.to_f32_vec()?.iter().all(|&x| x == 0.0));
        assert_eq!(fire_nn_init_constant_inplace(t, 3.5), 0);
        assert!(get_tensor(t)?.to_f32_vec()?.iter().all(|&x| x == 3.5));
        assert_eq!(fire_nn_init_uniform_inplace(t, -1.0, 1.0, 1, 7), 0);
        assert_eq!(fire_nn_init_normal_inplace(t, 0.0, 0.5, 1, 8), 0);
        assert_eq!(fire_nn_init_xavier_uniform_inplace(t, 1.0, 1, 9), 0);
        assert_eq!(fire_nn_init_xavier_normal_inplace(t, 1.0, 1, 10), 0);

        let mode = CString::new("fan_in").map_err(|e| FireError::InvalidArgument(e.to_string()))?;
        let relu = CString::new("relu").map_err(|e| FireError::InvalidArgument(e.to_string()))?;
        // SAFETY: `mode` and `relu` are valid NUL-terminated CStrings.
        unsafe {
            assert_eq!(
                fire_nn_init_kaiming_uniform_inplace(t, 0.0, mode.as_ptr(), relu.as_ptr(), 1, 11),
                0
            );
            assert_eq!(
                fire_nn_init_kaiming_normal_inplace(t, 0.0, mode.as_ptr(), relu.as_ptr(), 1, 12),
                0
            );
        }
        assert_eq!(
            fire_nn_init_trunc_normal_inplace(t, 0.0, 1.0, -2.0, 2.0, 1, 13),
            0
        );
        assert_eq!(fire_nn_init_orthogonal_inplace(t, 1.0, 1, 14), 0);
        assert_eq!(fire_nn_init_eye_inplace(t), 0);
        assert_eq!(fire_nn_init_sparse_inplace(t, 0.5, 0.1, 1, 15), 0);

        let conv_t = make_zeros(&[2, 2, 3, 3])?;
        assert_eq!(fire_nn_init_dirac_inplace(conv_t, 1), 0);

        remove_tensor(t)?;
        remove_tensor(conv_t)?;
        Ok(())
    }

    #[test]
    fn nn_utils_c_abi_roundtrip() -> FireResult<()> {
        let p0 = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
        let p1 = make_f64(&[5.0, 6.0], &[2])?;
        let params = [p0, p1];
        // SAFETY: `params` is a valid 2-element array of live tensor handles.
        let flat = unsafe { fire_nn_parameters_to_vector(params.as_ptr(), params.len()) };
        assert_ne!(flat, 0);
        assert_eq!(
            get_tensor(flat)?.to_f64_vec()?,
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        let new_vec = make_f64(&[6.0, 5.0, 4.0, 3.0, 2.0, 1.0], &[6])?;
        // SAFETY: `params` is a valid 2-element array of live tensor handles.
        assert_eq!(
            unsafe { fire_nn_vector_to_parameters(new_vec, params.as_ptr(), params.len()) },
            0
        );
        assert_eq!(get_tensor(p1)?.to_f64_vec()?, vec![2.0, 1.0]);

        let lw = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
        let rm = make_f64(&[0.0, 0.0], &[2])?;
        let rv = make_f64(&[1.0, 1.0], &[2])?;
        let mut out_w: u64 = 0;
        let mut out_b: u64 = 0;
        // SAFETY: `out_w` and `out_b` are distinct writable `u64` stack locals.
        assert_eq!(
            unsafe {
                fire_nn_fuse_linear_bn_weights(lw, 0, rm, rv, 0.0, 0, 0, &mut out_w, &mut out_b)
            },
            0
        );
        assert_ne!(out_w, 0);
        assert_ne!(out_b, 0);

        let cw = make_f64(&[1.0; 18], &[2, 1, 3, 3])?;
        let mut cw_out: u64 = 0;
        let mut cb_out: u64 = 0;
        // SAFETY: `cw_out` and `cb_out` are distinct writable `u64` stack locals.
        assert_eq!(
            unsafe {
                fire_nn_fuse_conv_bn_weights(cw, 0, rm, rv, 1e-5, 0, 0, 0, &mut cw_out, &mut cb_out)
            },
            0
        );
        assert_ne!(cw_out, 0);
        assert_ne!(cb_out, 0);

        let wg = make_f64(&[2.0, 3.0], &[2, 1])?;
        let wv = make_f64(&[3.0, 4.0, 0.0, 5.0], &[2, 2])?;
        let eff_wn = fire_nn_remove_weight_norm_tensor(wg, wv, 0);
        assert_ne!(eff_wn, 0);

        let u = make_f64(&[1.0, 0.0], &[2])?;
        let v = make_f64(&[0.0, 1.0], &[2])?;
        let eff_sn = fire_nn_remove_spectral_norm_tensor(lw, u, v, 1e-12);
        assert_ne!(eff_sn, 0);

        for h in [
            p0, p1, flat, new_vec, lw, rm, rv, out_w, out_b, cw, cw_out, cb_out, wg, wv, eff_wn, u,
            v, eff_sn,
        ] {
            remove_tensor(h)?;
        }
        Ok(())
    }

    #[test]
    fn runtime_device_and_catalog_c_abi() -> FireResult<()> {
        assert_eq!(fire_cuda_kernel_catalog_count(), 56);
        assert_eq!(fire_rocm_kernel_catalog_count(), 56);
        assert!(fire_igpu_device_count() <= 1);

        let mut buf = [0 as c_char; 128];
        // SAFETY: `buf` is a valid writable 128-byte buffer.
        unsafe {
            assert_eq!(fire_cuda_get_device_name(0, buf.as_mut_ptr(), buf.len()), 0);
            assert!(!CStr::from_ptr(buf.as_ptr()).to_bytes().is_empty());
            assert_eq!(fire_rocm_get_device_name(0, buf.as_mut_ptr(), buf.len()), 0);
            assert!(!CStr::from_ptr(buf.as_ptr()).to_bytes().is_empty());
            assert_eq!(fire_igpu_get_device_name(buf.as_mut_ptr(), buf.len()), 0);
            assert!(!CStr::from_ptr(buf.as_ptr()).to_bytes().is_empty());
        }

        let mut alloc = 0u64;
        let mut peak_alloc = 0u64;
        let mut resv = 0u64;
        let mut peak_resv = 0u64;
        // SAFETY: All four output pointers refer to distinct stack `u64` variables.
        assert_eq!(
            unsafe {
                fire_device_memory_stats(
                    0,
                    0,
                    &mut alloc,
                    &mut peak_alloc,
                    &mut resv,
                    &mut peak_resv,
                )
            },
            0
        );
        assert!(peak_resv >= resv && peak_resv >= peak_alloc);
        assert_eq!(fire_device_synchronize(0, 0), 0);
        assert_eq!(fire_device_empty_cache(0, 0), 0);
        assert_eq!(fire_device_reset_peak_memory_stats(0, 0), 0);
        assert_eq!(fire_device_synchronize(99, 0), -1);
        Ok(())
    }

    #[test]
    fn wave12_distributions_c_abi() -> FireResult<()> {
        let x_cc = make_f64(&[0.42, -0.28, 0.62], &[3])?;
        let y_cc = fire_dist_transform_corr_cholesky(x_cc, 0);
        assert_ne!(y_cc, 0);
        let x_rec = fire_dist_transform_corr_cholesky(y_cc, 1);
        assert_ne!(x_rec, 0);
        let ladj = fire_dist_transform_corr_cholesky_ladj(x_cc, y_cc);
        assert_ne!(ladj, 0);

        let loc = make_f64(&[0.5, -0.2, 0.1], &[3])?;
        let fac = make_f64(&[0.6, -0.4, 0.3], &[3, 1])?;
        let diag = make_f64(&[0.5, 0.8, 0.6], &[3])?;
        let val3 = make_f64(&[0.2, 0.1, -0.3], &[3])?;
        let s_shape = [2usize];
        // SAFETY: `s_shape` is valid for 1 element; null pointers are never read when `op != 4`.
        let (lrmvn_lp, lrmvn_s) = unsafe {
            (
                fire_dist_low_rank_mvn_eval(loc, fac, diag, val3, 0, 0, 0, ptr::null(), 0),
                fire_dist_low_rank_mvn_eval(loc, fac, diag, 0, 4, 42, 1, s_shape.as_ptr(), 1),
            )
        };
        assert_ne!(lrmvn_lp, 0);
        assert_eq!(get_tensor(lrmvn_s)?.dims(), &[2, 3]);

        let c1 = make_f64(&[2.0], &[1])?;
        let c0 = make_f64(&[3.0], &[1])?;
        let x01 = make_f64(&[0.4], &[1])?;
        // SAFETY: `ptr::null()` is not dereferenced for `op == 5`.
        let kum_cdf = unsafe { fire_dist_kumaraswamy_eval(c1, c0, x01, 5, 0, 0, ptr::null(), 0) };
        assert_ne!(kum_cdf, 0);

        // SAFETY: `ptr::null()` is not dereferenced for `op == 1`.
        let ig_mean = unsafe { fire_dist_inverse_gamma_eval(c0, c1, 0, 1, 0, 0, ptr::null(), 0) };
        assert_ne!(ig_mean, 0);

        // SAFETY: `ptr::null()` is not dereferenced for `op == 0`.
        let fs_lp = unsafe { fire_dist_fisher_snedecor_eval(c1, c0, x01, 0, 0, 0, ptr::null(), 0) };
        assert_ne!(fs_lp, 0);

        let gp_loc = make_f64(&[0.0], &[1])?;
        let gp_scale = make_f64(&[1.5], &[1])?;
        let gp_conc = make_f64(&[0.2], &[1])?;
        // SAFETY: `ptr::null()` is not dereferenced for `op == 5`.
        let gp_cdf = unsafe {
            fire_dist_generalized_pareto_eval(
                gp_loc,
                gp_scale,
                gp_conc,
                x01,
                5,
                0,
                0,
                ptr::null(),
                0,
            )
        };
        assert_ne!(gp_cdf, 0);

        let cb_p = make_f64(&[0.3], &[1])?;
        // SAFETY: `ptr::null()` is not dereferenced for `op == 0`.
        let cb_lp = unsafe {
            fire_dist_continuous_bernoulli_eval(cb_p, 0, 0.499, 0.501, x01, 0, 0, 0, ptr::null(), 0)
        };
        assert_ne!(cb_lp, 0);

        let oh_p = make_f64(&[0.2, 0.5, 0.3], &[3])?;
        // SAFETY: `s_shape` is valid for 1 element.
        let oh_s =
            unsafe { fire_dist_one_hot_cat_st_eval(oh_p, 0, 0, 4, 99, 1, s_shape.as_ptr(), 1) };
        assert_ne!(oh_s, 0);
        assert_eq!(get_tensor(oh_s)?.dims(), &[2, 3]);

        for h in [
            x_cc, y_cc, x_rec, ladj, loc, fac, diag, val3, lrmvn_lp, lrmvn_s, c1, c0, x01, kum_cdf,
            ig_mean, fs_lp, gp_loc, gp_scale, gp_conc, gp_cdf, cb_p, cb_lp, oh_p, oh_s,
        ] {
            remove_tensor(h)?;
        }
        Ok(())
    }

    #[test]
    fn subsystems_uninit_and_disjoint_out_pointer_validation() -> FireResult<()> {
        let nl = CString::new("relu").map_err(|e| FireError::InvalidArgument(e.to_string()))?;
        let mut uninit_gain = MaybeUninit::<f64>::uninit();
        assert_eq!(
            // SAFETY: `nl` is a valid CString and `uninit_gain` is aligned and writable for one `f64`.
            unsafe { fire_nn_init_calculate_gain(nl.as_ptr(), 0, 0.0, uninit_gain.as_mut_ptr()) },
            0
        );
        // SAFETY: `fire_nn_init_calculate_gain` returned 0 after initializing `uninit_gain`.
        let gain = unsafe { uninit_gain.assume_init() };
        assert!((gain - 2.0_f64.sqrt()).abs() < 1e-12);
        assert_eq!(
            // SAFETY: Testing runtime rejection of a null `out_gain` pointer before any write.
            unsafe { fire_nn_init_calculate_gain(nl.as_ptr(), 0, 0.0, ptr::null_mut()) },
            -1
        );

        let mut uninit_name = [MaybeUninit::<c_char>::uninit(); 64];
        assert_eq!(
            // SAFETY: `uninit_name` is writable for 64 bytes (`c_char`).
            unsafe {
                fire_cuda_get_device_name(
                    0,
                    uninit_name.as_mut_ptr().cast::<c_char>(),
                    uninit_name.len(),
                )
            },
            0
        );
        // SAFETY: `fire_cuda_get_device_name` wrote a NUL-terminated string into `uninit_name`.
        let name_bytes =
            unsafe { CStr::from_ptr(uninit_name.as_ptr().cast::<c_char>()).to_bytes() };
        assert!(!name_bytes.is_empty());

        let mut small = [0 as c_char; 4];
        assert_eq!(
            // SAFETY: Testing rejection of `buf_len == 0` before any write.
            unsafe { fire_cuda_get_device_name(0, small.as_mut_ptr(), 0) },
            -1
        );
        assert_eq!(
            // SAFETY: Testing rejection of `buf_len > isize::MAX` before any write.
            unsafe { fire_rocm_get_device_name(0, small.as_mut_ptr(), (isize::MAX as usize) + 1) },
            -1
        );

        // Fusion functions validate `out_w`/`out_b` before tensor lookup/compute
        let mut slot = 0u64;
        let alias_ptr: *mut u64 = &mut slot;
        assert_eq!(
            // SAFETY: Testing upfront rejection of aliased `out_w`/`out_b` pointers before any dereference.
            unsafe {
                fire_nn_fuse_conv_bn_weights(0, 0, 0, 0, 1e-5, 0, 0, 0, alias_ptr, alias_ptr)
            },
            -1
        );
        // SAFETY: `fire_last_error` returns a valid NUL-terminated thread-local C string.
        let conv_err = unsafe { CStr::from_ptr(crate::handles::fire_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            conv_err.contains("Overlapping"),
            "unexpected error: {conv_err}"
        );
        assert_eq!(
            // SAFETY: Testing upfront rejection of null `out_b` before any dereference.
            unsafe {
                fire_nn_fuse_linear_bn_weights(0, 0, 0, 0, 1e-5, 0, 0, alias_ptr, ptr::null_mut())
            },
            -1
        );
        // SAFETY: `fire_last_error` returns a valid NUL-terminated thread-local C string.
        let lin_err = unsafe { CStr::from_ptr(crate::handles::fire_last_error()) }
            .to_string_lossy()
            .into_owned();
        assert!(
            lin_err.contains("Null output pointer"),
            "unexpected error: {lin_err}"
        );

        // `fire_device_memory_stats` rejects aliased non-null output pointers
        assert_eq!(
            // SAFETY: Testing upfront rejection of aliased `out_*` pointers before any write.
            unsafe {
                fire_device_memory_stats(
                    0,
                    0,
                    alias_ptr,
                    ptr::null_mut(),
                    alias_ptr,
                    ptr::null_mut(),
                )
            },
            -1
        );

        // 8-byte range disjointness check rejects partial 4-byte overlap
        let mut raw = [0u64; 2];
        let raw_ptr = raw.as_mut_ptr();
        // SAFETY: `raw` spans 16 bytes, so offsetting by 4 bytes stays within the same stack object.
        let partial_overlap = unsafe { raw_ptr.cast::<u8>().add(4) }.cast::<u64>();
        assert!(check_disjoint_u64_ptrs(raw_ptr, "a", partial_overlap, "b").is_err());
        Ok(())
    }
}
