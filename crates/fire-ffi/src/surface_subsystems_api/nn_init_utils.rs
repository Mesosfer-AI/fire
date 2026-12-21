//! C-ABI entrypoints for `nn::init` (`init_ext`) and `nn::utils` vectorization/fusion helpers.

use std::os::raw::{c_char, c_int};

use fire_nn::init_ext;
use fire_nn::utils_and_lazy_ext::{
    fuse_conv_bn_weights, fuse_linear_bn_weights, parameters_to_vector,
    remove_spectral_norm_tensor, remove_weight_norm_tensor, vector_to_parameters,
};
use fire_tensor::Tensor;
use fire_types::{FireError, FireResult, Generator};

use super::{check_disjoint_u64_ptrs, validate_req_out_ptr};
use crate::handles::{
    catch_handle, catch_status, get_tensor, insert_tensor, read_cstr, read_slice, remove_tensor,
};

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

fn validate_fused_out_pair(out_w: *mut u64, out_b: *mut u64) -> FireResult<()> {
    validate_req_out_ptr(out_w, "out_w")?;
    validate_req_out_ptr(out_b, "out_b")?;
    check_disjoint_u64_ptrs(out_w, "out_w", out_b, "out_b")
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
