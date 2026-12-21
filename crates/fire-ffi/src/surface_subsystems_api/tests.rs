use std::ffi::{CStr, CString};
use std::mem::MaybeUninit;
use std::os::raw::c_char;
use std::ptr;

use fire_tensor::Tensor;
use fire_types::{DType, Device};

use super::*;
use crate::handles::{get_tensor, insert_tensor, remove_tensor};

fn make_f64(data: &[f64], shape: &[usize]) -> FireResult<u64> {
    insert_tensor(Tensor::from_f64(data, shape, Device::Cpu)?)
}

fn make_zeros(shape: &[usize]) -> FireResult<u64> {
    insert_tensor(Tensor::zeros(shape, DType::F32, Device::Cpu)?)
}

#[test]
fn nn_init_c_abi_roundtrip() -> FireResult<()> {
    let nl = CString::new("leaky_relu").map_err(|e| FireError::InvalidArgument(e.to_string()))?;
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
        unsafe { fire_nn_fuse_linear_bn_weights(lw, 0, rm, rv, 0.0, 0, 0, &mut out_w, &mut out_b) },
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
        p0, p1, flat, new_vec, lw, rm, rv, out_w, out_b, cw, cw_out, cb_out, wg, wv, eff_wn, u, v,
        eff_sn,
    ] {
        remove_tensor(h)?;
    }
    Ok(())
}

#[test]
fn runtime_device_and_catalog_c_abi() -> FireResult<()> {
    assert_eq!(fire_cuda_kernel_catalog_count(), 80);
    assert_eq!(fire_rocm_kernel_catalog_count(), 80);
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
            fire_device_memory_stats(0, 0, &mut alloc, &mut peak_alloc, &mut resv, &mut peak_resv)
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
        fire_dist_generalized_pareto_eval(gp_loc, gp_scale, gp_conc, x01, 5, 0, 0, ptr::null(), 0)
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
    let oh_s = unsafe { fire_dist_one_hot_cat_st_eval(oh_p, 0, 0, 4, 99, 1, s_shape.as_ptr(), 1) };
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
    let name_bytes = unsafe { CStr::from_ptr(uninit_name.as_ptr().cast::<c_char>()).to_bytes() };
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
        unsafe { fire_nn_fuse_conv_bn_weights(0, 0, 0, 0, 1e-5, 0, 0, 0, alias_ptr, alias_ptr) },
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
            fire_device_memory_stats(0, 0, alias_ptr, ptr::null_mut(), alias_ptr, ptr::null_mut())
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
