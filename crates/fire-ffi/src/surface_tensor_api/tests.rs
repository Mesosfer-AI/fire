use std::mem::MaybeUninit;
use std::ptr;

use fire_tensor::{inference_mode, no_grad, Tensor};
use fire_types::{DType, Device};

use super::*;
use crate::handles::{get_tensor, insert_tensor, remove_tensor};
use crate::tensor_api::{fire_is_grad_enabled, fire_set_grad_enabled};

fn make_f64(data: &[f64], shape: &[usize]) -> FireResult<u64> {
    insert_tensor(Tensor::from_f64(data, shape, Device::Cpu)?)
}

#[test]
fn surface_inv_hyp_reductions_algebra_and_multi_out() -> FireResult<()> {
    // Inverse hyperbolics
    let x_acosh = make_f64(&[1.0, 2.0], &[2])?;
    let y_acosh = fire_tensor_acosh(x_acosh);
    assert_ne!(y_acosh, 0);
    assert!((get_tensor(y_acosh)?.to_f64_vec()?[0]).abs() < 1e-12);

    let x_asinh = make_f64(&[0.0, 1.0], &[2])?;
    let y_asinh = fire_tensor_asinh(x_asinh);
    assert_ne!(y_asinh, 0);

    let x_atanh = make_f64(&[0.0, 0.5], &[2])?;
    let y_atanh = fire_tensor_atanh(x_atanh);
    assert_ne!(y_atanh, 0);

    // Reductions & array helpers
    let mat = make_f64(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3])?;
    let dims = [1i64];
    // SAFETY: `dims` is a valid 1-element `i64` stack array.
    let lse = unsafe { fire_tensor_logsumexp(mat, dims.as_ptr(), 1, 0) };
    // SAFETY: `dims` is a valid 1-element `i64` stack array.
    let mx = unsafe { fire_tensor_amax(mat, dims.as_ptr(), 1, 0) };
    // SAFETY: `dims` is a valid 1-element `i64` stack array.
    let mn = unsafe { fire_tensor_amin(mat, dims.as_ptr(), 1, 0) };
    assert_ne!(lse, 0);
    assert_eq!(get_tensor(mx)?.to_f64_vec()?, vec![3.0, 6.0]);
    assert_eq!(get_tensor(mn)?.to_f64_vec()?, vec![1.0, 4.0]);

    let mut out_min = 0u64;
    let mut out_max = 0u64;
    assert_eq!(
        // SAFETY: `out_min` and `out_max` are distinct writable `u64` stack locals.
        unsafe { fire_tensor_aminmax(mat, 1, 1, 0, &mut out_min, &mut out_max) },
        0
    );
    assert_eq!(get_tensor(out_min)?.to_f64_vec()?, vec![1.0, 4.0]);
    assert_eq!(get_tensor(out_max)?.to_f64_vec()?, vec![3.0, 6.0]);
    // Aliasing & null rejected without mutating
    let alias_ptr: *mut u64 = &mut out_min;
    assert_eq!(
        // SAFETY: Testing runtime rejection of aliased output pointers before any write occurs.
        unsafe { fire_tensor_aminmax(mat, 0, 0, 0, alias_ptr, alias_ptr) },
        -1
    );
    assert_eq!(
        // SAFETY: Testing runtime rejection of a null output pointer before any write occurs.
        unsafe { fire_tensor_aminmax(mat, 0, 0, 0, ptr::null_mut(), &mut out_max) },
        -1
    );

    let p_all = fire_tensor_prod_all(mat);
    let p_dim = fire_tensor_prod_dim(mat, 1, 0);
    let cnz = fire_tensor_count_nonzero(mat, 0, 0);
    let aw = fire_tensor_argwhere(mat);
    let flr = fire_tensor_fliplr(mat);
    let fud = fire_tensor_flipud(mat);
    assert_eq!(get_tensor(p_all)?.to_f64_vec()?, vec![720.0]);
    assert_eq!(get_tensor(p_dim)?.to_f64_vec()?, vec![6.0, 120.0]);
    assert_eq!(get_tensor(cnz)?.to_i64_vec()?, vec![6]);
    assert_eq!(get_tensor(aw)?.dims(), &[6, 2]);
    assert_eq!(
        get_tensor(flr)?.to_f64_vec()?,
        vec![3.0, 2.0, 1.0, 6.0, 5.0, 4.0]
    );
    assert_eq!(
        get_tensor(fud)?.to_f64_vec()?,
        vec![4.0, 5.0, 6.0, 1.0, 2.0, 3.0]
    );

    let v1 = make_f64(&[1.0, 2.0, 3.0], &[1, 3])?;
    let bshape = [2usize, 3];
    // SAFETY: `bshape` is a valid 2-element `usize` stack array.
    let bcast = unsafe { fire_tensor_broadcast_to(v1, bshape.as_ptr(), 2) };
    assert_eq!(get_tensor(bcast)?.dims(), &[2, 3]);

    // Algebra, cross, combinations, gradient, histogramdd, linalg
    let acm = fire_tensor_addcmul(mat, mat, mat, 0.5);
    let acd = fire_tensor_addcdiv(mat, mat, mat, 2.0);
    assert_ne!(acm, 0);
    assert_ne!(acd, 0);

    let bias_v = make_f64(&[1.0, 2.0], &[2])?;
    let vec3 = make_f64(&[1.0, 0.0, -1.0], &[3])?;
    let amv = fire_tensor_addmv(bias_v, mat, vec3, 1.0, 1.0);
    assert_ne!(amv, 0);

    let b1 = make_f64(&[1.0, 2.0, 3.0, 4.0], &[1, 2, 2])?;
    let b2 = make_f64(&[1.0, 0.0, 0.0, 1.0], &[1, 2, 2])?;
    let bias_m = make_f64(&[0.0; 4], &[2, 2])?;
    let abmm = fire_tensor_addbmm(bias_m, b1, b2, 0.0, 1.0);
    assert_eq!(get_tensor(abmm)?.to_f64_vec()?, vec![1.0, 2.0, 3.0, 4.0]);

    let ca = make_f64(&[1.0, 0.0, 0.0], &[3])?;
    let cb = make_f64(&[0.0, 1.0, 0.0], &[3])?;
    let cr = fire_tensor_linalg_cross(ca, cb, 0, 0);
    assert_eq!(get_tensor(cr)?.to_f64_vec()?, vec![0.0, 0.0, 1.0]);

    let comb = fire_tensor_combinations(ca, 2, 0);
    assert_eq!(get_tensor(comb)?.dims(), &[3, 2]);

    let mut grad_out = [0u64; 2];
    let mut grad_cnt = 0usize;
    assert_eq!(
        // SAFETY: `grad_out` is writable for 2 `u64`s, `grad_cnt` is a distinct writable `usize`,
        // and null `spacing`/`dims` are paired with zero lengths.
        unsafe {
            fire_tensor_gradient(
                mat,
                ptr::null(),
                0,
                ptr::null(),
                0,
                1,
                grad_out.as_mut_ptr(),
                2,
                &mut grad_cnt,
            )
        },
        0
    );
    assert_eq!(grad_cnt, 2);
    assert_ne!(grad_out[0], 0);
    assert_ne!(grad_out[1], 0);
    // Capacity too small rejected
    assert_eq!(
        // SAFETY: `grad_out` is writable for >= 1 `u64`, `grad_cnt` is distinct, and small capacity returns `-1`.
        unsafe {
            fire_tensor_gradient(
                mat,
                ptr::null(),
                0,
                ptr::null(),
                0,
                1,
                grad_out.as_mut_ptr(),
                1,
                &mut grad_cnt,
            )
        },
        -1
    );

    let pts = make_f64(&[0.1, 0.2, 0.8, 0.9], &[2, 2])?;
    let bins = [2usize, 2];
    let lo = [0.0f64, 0.0];
    let hi = [1.0f64, 1.0];
    let mut h_out = 0u64;
    let mut e_out = [0u64; 2];
    assert_eq!(
        // SAFETY: `bins`/`lo`/`hi` are valid 2-element arrays, and `h_out`/`e_out` are disjoint writable outputs.
        unsafe {
            fire_tensor_histogramdd(
                pts,
                bins.as_ptr(),
                2,
                lo.as_ptr(),
                hi.as_ptr(),
                1,
                0,
                &mut h_out,
                e_out.as_mut_ptr(),
                2,
            )
        },
        0
    );
    assert_eq!(get_tensor(h_out)?.dims(), &[2, 2]);
    assert_eq!(get_tensor(e_out[0])?.dims(), &[3]);

    let chol_l = make_f64(&[2.0, 0.0, 0.0, 2.0], &[2, 2])?;
    let cinv = fire_tensor_cholesky_inverse(chol_l, 0);
    assert_eq!(get_tensor(cinv)?.to_f64_vec()?, vec![0.25, 0.0, 0.0, 0.25]);

    let (lu_data_t, lu_piv_t) = get_tensor(chol_l)?.lu_factor()?;
    let lu_data = insert_tensor(lu_data_t)?;
    let lu_piv = insert_tensor(lu_piv_t)?;
    let (mut p_h, mut l_h, mut u_h) = (0u64, 0u64, 0u64);
    assert_eq!(
        // SAFETY: `p_h`, `l_h`, and `u_h` are pairwise distinct writable `u64` stack locals.
        unsafe { fire_tensor_lu_unpack(lu_data, lu_piv, 1, 1, &mut p_h, &mut l_h, &mut u_h) },
        0
    );
    assert_ne!(p_h, 0);
    assert_ne!(l_h, 0);
    assert_ne!(u_h, 0);

    let (mut pol_u, mut pol_p) = (0u64, 0u64);
    assert_eq!(
        // SAFETY: `pol_u` and `pol_p` are distinct writable `u64` stack locals.
        unsafe { fire_tensor_linalg_polar(chol_l, &mut pol_u, &mut pol_p) },
        0
    );
    assert_ne!(pol_u, 0);
    assert_ne!(pol_p, 0);

    for h in [
        x_acosh,
        y_acosh,
        x_asinh,
        y_asinh,
        x_atanh,
        y_atanh,
        mat,
        lse,
        mx,
        mn,
        out_min,
        out_max,
        p_all,
        p_dim,
        cnz,
        aw,
        flr,
        fud,
        v1,
        bcast,
        acm,
        acd,
        bias_v,
        vec3,
        amv,
        b1,
        b2,
        bias_m,
        abmm,
        ca,
        cb,
        cr,
        comb,
        grad_out[0],
        grad_out[1],
        pts,
        h_out,
        e_out[0],
        e_out[1],
        chol_l,
        cinv,
        lu_data,
        lu_piv,
        p_h,
        l_h,
        u_h,
        pol_u,
        pol_p,
    ] {
        let _ = remove_tensor(h);
    }
    Ok(())
}

#[test]
fn surface_inplace_leaf_queries_and_autograd_modes() -> FireResult<()> {
    let x = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;
    let y = make_f64(&[0.5, 0.5, 0.5, 0.5], &[2, 2])?;
    assert_eq!(fire_tensor_add_inplace(x, y, 2.0), 0);
    assert_eq!(fire_tensor_add_scalar_inplace(x, 1.0), 0);
    assert_eq!(fire_tensor_sub_inplace(x, y, 2.0), 0);
    assert_eq!(fire_tensor_sub_scalar_inplace(x, 1.0), 0);
    assert_eq!(fire_tensor_mul_inplace(x, y), 0);
    assert_eq!(fire_tensor_mul_scalar_inplace(x, 2.0), 0);
    assert_eq!(fire_tensor_div_inplace(x, y), 0);
    assert_eq!(fire_tensor_div_scalar_inplace(x, 2.0), 0);
    assert_eq!(fire_tensor_pow_scalar_inplace(x, 2.0), 0);
    let half = make_f64(&[0.5; 4], &[2, 2])?;
    assert_eq!(fire_tensor_pow_inplace(x, half), 0);
    assert_eq!(fire_tensor_clamp_inplace(x, 1, 1.5, 1, 3.5), 0);
    assert_eq!(fire_tensor_addcmul_inplace(x, y, y, 1.0), 0);
    assert_eq!(fire_tensor_addcdiv_inplace(x, y, y, 1.0), 0);
    assert_eq!(fire_tensor_fill_diagonal_inplace(x, 9.0, 0), 0);

    // Unary in-place dispatch spot check + invalid opcode rejection
    let u = make_f64(&[0.25, 0.5], &[2])?;
    assert_eq!(fire_tensor_unary_inplace(u, 0), 0);
    assert_eq!(fire_tensor_unary_inplace(u, 30), 0);
    assert_eq!(fire_tensor_unary_inplace(u, 31), 0);
    assert_eq!(fire_tensor_unary_inplace(u, 32), -1);

    // index_put / index_put_
    let idx = insert_tensor(Tensor::from_i32(&[0, 1], &[2], Device::Cpu)?)?;
    let vals = make_f64(&[10.0, 20.0], &[2])?;
    let idxs = [idx, idx];
    // SAFETY: `idxs` is a valid 2-element array of live tensor handles.
    let ip_out = unsafe { fire_tensor_index_put(x, idxs.as_ptr(), 2, vals, 0) };
    assert_ne!(ip_out, 0);
    assert_eq!(
        // SAFETY: `idxs` is a valid 2-element array of live tensor handles.
        unsafe { fire_tensor_index_put_inplace(x, idxs.as_ptr(), 2, vals, 1) },
        0
    );

    // Stochastic fills (all 6 kinds + invalid kind)
    let sf = insert_tensor(Tensor::zeros(&[4], DType::F64, Device::Cpu)?)?;
    assert_eq!(fire_tensor_stochastic_inplace(sf, 0, 0.5, 0.0, 0, 42, 1), 0);
    assert_eq!(fire_tensor_stochastic_inplace(sf, 1, 2.0, 0.0, 0, 42, 1), 0);
    assert_eq!(fire_tensor_stochastic_inplace(sf, 2, 0.0, 1.0, 1, 42, 1), 0);
    assert_eq!(fire_tensor_stochastic_inplace(sf, 3, 0.0, 0.5, 1, 42, 1), 0);
    assert_eq!(fire_tensor_stochastic_inplace(sf, 4, 0.5, 0.0, 0, 42, 1), 0);
    assert_eq!(
        fire_tensor_stochastic_inplace(sf, 5, 0.0, 10.0, 1, 42, 1),
        0
    );
    assert_eq!(
        fire_tensor_stochastic_inplace(sf, 99, 0.0, 0.0, 0, 0, 0),
        -1
    );

    // Leaf / grad_fn queries (without mutating storage_version)
    let plain = make_f64(&[1.0, 2.0], &[2])?;
    assert_eq!(fire_tensor_has_grad_fn(plain), 0);
    assert_eq!(fire_tensor_is_leaf(plain), 1);

    let leaf_t = Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?.with_requires_grad(true);
    let v0 = leaf_t.storage_version();
    let leaf_h = insert_tensor(leaf_t.clone())?;
    assert_eq!(fire_tensor_has_grad_fn(leaf_h), 0);
    assert_eq!(fire_tensor_is_leaf(leaf_h), 1);
    assert_eq!(leaf_t.storage_version(), v0);

    let leaf_view = insert_tensor(leaf_t.narrow(0, 0, 1)?)?;
    assert_eq!(fire_tensor_has_grad_fn(leaf_view), 1);
    assert_eq!(fire_tensor_is_leaf(leaf_view), 0);

    let two = Tensor::full_with_dtype(&[1], 2.0, DType::F64, Device::Cpu)?;
    let non_leaf_t = leaf_t.mul(&two)?;
    let nv0 = non_leaf_t.storage_version();
    let non_leaf_h = insert_tensor(non_leaf_t.clone())?;
    assert_eq!(fire_tensor_has_grad_fn(non_leaf_h), 1);
    assert_eq!(fire_tensor_is_leaf(non_leaf_h), 0);
    assert_eq!(non_leaf_t.storage_version(), nv0);

    // Queries remain exact under no_grad and inference_mode
    no_grad(|| {
        assert_eq!(fire_tensor_is_leaf(leaf_h), 1);
        assert_eq!(fire_tensor_has_grad_fn(non_leaf_h), 1);
    });
    inference_mode(|| {
        assert_eq!(fire_tensor_is_leaf(leaf_h), 1);
        assert_eq!(fire_tensor_has_grad_fn(non_leaf_h), 1);
    });
    assert_eq!(fire_tensor_has_grad_fn(0), -1);
    assert_eq!(fire_tensor_is_leaf(0), -1);

    // Autograd mode toggles
    assert_eq!(fire_autograd_set_detect_anomaly(1, 0), 0);
    assert_eq!(fire_autograd_is_anomaly_enabled(), 1);
    assert_eq!(fire_autograd_is_anomaly_check_nan_enabled(), 0);
    assert_eq!(fire_autograd_set_detect_anomaly(0, 1), 0);
    assert_eq!(fire_autograd_is_anomaly_enabled(), 0);
    assert_eq!(fire_autograd_is_anomaly_check_nan_enabled(), 1);

    let prev = fire_autograd_set_grad_enabled(0);
    assert_eq!(prev, 1);
    assert_eq!(fire_autograd_set_grad_enabled(1), 0);
    assert_eq!(fire_autograd_set_grad_enabled(prev), 1);

    for h in [
        x, y, half, u, idx, vals, ip_out, sf, plain, leaf_h, leaf_view, non_leaf_h,
    ] {
        let _ = remove_tensor(h);
    }
    Ok(())
}

#[test]
fn interleaved_grad_enabled_ffi_is_consistent() {
    let initial = fire_is_grad_enabled();
    assert_eq!(initial, 1);

    assert_eq!(fire_set_grad_enabled(0), 0);
    assert_eq!(fire_is_grad_enabled(), 0);

    assert_eq!(fire_autograd_set_grad_enabled(1), 0);
    assert_eq!(fire_is_grad_enabled(), 1);

    assert_eq!(fire_set_grad_enabled(0), 0);
    assert_eq!(fire_is_grad_enabled(), 0);

    assert_eq!(fire_set_grad_enabled(1), 0);
    assert_eq!(fire_is_grad_enabled(), 1);

    assert_eq!(fire_autograd_set_grad_enabled(0), 1);
    assert_eq!(fire_is_grad_enabled(), 0);

    assert_eq!(fire_set_grad_enabled(initial), 0);
    assert_eq!(fire_is_grad_enabled(), initial);
}

#[test]
fn uninit_and_overlapping_out_buffers_handled_safely() -> FireResult<()> {
    let mat = make_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2])?;

    // Uninitialized output slots for aminmax
    let mut uninit_min = MaybeUninit::<u64>::uninit();
    let mut uninit_max = MaybeUninit::<u64>::uninit();
    assert_eq!(
        // SAFETY: Both `MaybeUninit<u64>` pointers are distinct, aligned, and writable for one `u64`.
        unsafe {
            fire_tensor_aminmax(
                mat,
                0,
                0,
                0,
                uninit_min.as_mut_ptr(),
                uninit_max.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: `fire_tensor_aminmax` returned 0 after initializing both output slots.
    let (min_h, max_h) = unsafe { (uninit_min.assume_init(), uninit_max.assume_init()) };
    assert_ne!(min_h, 0);
    assert_ne!(max_h, 0);

    // Uninitialized output buffers for gradient + upfront overflow/overlap rejection
    let mut uninit_grads = [MaybeUninit::<u64>::uninit(); 2];
    let mut uninit_cnt = MaybeUninit::<usize>::uninit();
    assert_eq!(
        // SAFETY: `uninit_grads` (2 `u64`s) and `uninit_cnt` (1 `usize`) are disjoint writable stack slots.
        unsafe {
            fire_tensor_gradient(
                mat,
                ptr::null(),
                0,
                ptr::null(),
                0,
                1,
                uninit_grads.as_mut_ptr().cast::<u64>(),
                2,
                uninit_cnt.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: `fire_tensor_gradient` returned 0 after initializing `uninit_cnt` and both handle slots.
    let (g_cnt, g0, g1) = unsafe {
        (
            uninit_cnt.assume_init(),
            uninit_grads[0].assume_init(),
            uninit_grads[1].assume_init(),
        )
    };
    assert_eq!(g_cnt, 2);
    assert_ne!(g0, 0);
    assert_ne!(g1, 0);

    // Reject overflowing max_out and overlapping out_handles/out_count upfront (even with handle 0)
    let mut buf_u64 = [0u64; 2];
    let mut cnt = 0usize;
    assert_eq!(
        // SAFETY: Testing upfront byte-length overflow rejection before any dereference.
        unsafe {
            fire_tensor_gradient(
                0,
                ptr::null(),
                0,
                ptr::null(),
                0,
                1,
                buf_u64.as_mut_ptr(),
                usize::MAX,
                &mut cnt,
            )
        },
        -1
    );
    let buf_ptr = buf_u64.as_mut_ptr();
    let overlap_cnt = buf_ptr.cast::<usize>();
    assert_eq!(
        // SAFETY: Testing upfront overlap rejection between `out_handles` and `out_count`.
        unsafe {
            fire_tensor_gradient(
                mat,
                ptr::null(),
                0,
                ptr::null(),
                0,
                1,
                buf_ptr,
                2,
                overlap_cnt,
            )
        },
        -1
    );

    // Verify 8-byte range disjointness check rejects partial 4-byte overlap
    let mut raw = [0u64; 2];
    let raw_ptr = raw.as_mut_ptr();
    // SAFETY: `raw` spans 16 bytes, so offsetting by 4 bytes stays within the same stack object.
    let partial_overlap = unsafe { raw_ptr.cast::<u8>().add(4) }.cast::<u64>();
    assert!(check_distinct_u64_ptrs(raw_ptr, "a", partial_overlap, "b").is_err());

    for h in [mat, min_h, max_h, g0, g1] {
        let _ = remove_tensor(h);
    }
    Ok(())
}
