use std::mem::MaybeUninit;
use std::ptr;

use fire_sparse::SparseCsrTensor;
use fire_types::{DType, Device};

use super::*;
use crate::handles::{insert_sparse_csr, insert_tensor, remove_sparse_csr, with_sparse_csr};
use crate::tensor_api::fire_tensor_free;

#[test]
fn test_conv_tbc_fmp_activations_samplers_and_sparse_ops() {
    let bsr_before = SPARSE_BSR.len();
    let bsc_before = SPARSE_BSC.len();
    let semi_before = SPARSE_SEMI.len();

    // ConvTBC: input [T=4, B=2, Cin=3], weight [K=3, Cin=3, Cout=2], bias [2], pad=1 -> [4, 2, 2]
    let hin = insert_tensor(Tensor::ones(&[4, 2, 3], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hwt = insert_tensor(Tensor::ones(&[3, 3, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hbi = insert_tensor(Tensor::zeros(&[2], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hconv = fire_w14_conv_tbc(hin, hwt, hbi, 1);
    assert_ne!(hconv, 0);
    assert_eq!(get_tensor(hconv).unwrap().dims(), &[4, 2, 2]);

    // FractionalMaxPool2d & 3d with indices
    let h2d = insert_tensor(
        Tensor::from_f32(
            &(0..16).map(|v| v as f32).collect::<Vec<_>>(),
            &[1, 1, 4, 4],
            Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let mut idx2 = MaybeUninit::<u64>::uninit();
    // SAFETY: `idx2` is aligned and writable for one `u64`.
    let hp2 = unsafe {
        fire_w14_fractional_max_pool2d_with_indices(h2d, 2, 2, 2, 2, 0, idx2.as_mut_ptr())
    };
    assert_ne!(hp2, 0);
    // SAFETY: Written on success.
    let hi2 = unsafe { idx2.assume_init() };
    assert_eq!(get_tensor(hp2).unwrap().dims(), &[1, 1, 2, 2]);
    assert_eq!(get_tensor(hi2).unwrap().dtype(), DType::I64);

    let h3d = insert_tensor(
        Tensor::from_f32(
            &(0..64).map(|v| v as f32).collect::<Vec<_>>(),
            &[1, 1, 4, 4, 4],
            Device::Cpu,
        )
        .unwrap(),
    )
    .unwrap();
    let mut idx3 = MaybeUninit::<u64>::uninit();
    // SAFETY: `idx3` is aligned and writable for one `u64`.
    let hp3 = unsafe {
        fire_w14_fractional_max_pool3d_with_indices(h3d, 2, 2, 2, 2, 2, 2, 0, idx3.as_mut_ptr())
    };
    assert_ne!(hp3, 0);
    // SAFETY: Written on success.
    let hi3 = unsafe { idx3.assume_init() };
    assert_eq!(get_tensor(hp3).unwrap().dims(), &[1, 1, 2, 2, 2]);

    // RReLU, Threshold, Binomial, Poisson
    let hact_in =
        insert_tensor(Tensor::from_f32(&[-2.0, 0.5, 2.0], &[3], Device::Cpu).unwrap()).unwrap();
    let hrr = fire_w14_rrelu(hact_in, 0.125, 0.375, 0, 1, 7);
    assert_ne!(hrr, 0);
    assert_eq!(
        get_tensor(hrr).unwrap().to_f32_vec().unwrap(),
        vec![-0.5, 0.5, 2.0]
    );
    let hth = fire_w14_threshold(hact_in, 1.0, -1.0);
    assert_ne!(hth, 0);
    assert_eq!(
        get_tensor(hth).unwrap().to_f32_vec().unwrap(),
        vec![-1.0, -1.0, 2.0]
    );

    let hcnt = insert_tensor(Tensor::from_f32(&[10.0, 20.0], &[2], Device::Cpu).unwrap()).unwrap();
    let hprb = insert_tensor(Tensor::from_f32(&[0.5, 0.25], &[2], Device::Cpu).unwrap()).unwrap();
    let hbin = fire_w14_binomial(hcnt, hprb, 1, 99);
    assert_ne!(hbin, 0);
    let hpoi = fire_w14_poisson(hcnt, 1, 99);
    assert_ne!(hpoi, 0);

    for h in [
        hin, hwt, hbi, hconv, h2d, hp2, hi2, h3d, hp3, hi3, hact_in, hrr, hth, hcnt, hprb, hbin,
        hpoi,
    ] {
        assert_eq!(fire_tensor_free(h), 0);
    }

    // Sparse BSR & BSC roundtrip, parts, mm, addmm, and overlapping pointer rejection
    let dense_data = [
        1.0f32, 2.0, 0.0, 0.0, //
        3.0, 4.0, 0.0, 0.0, //
        0.0, 0.0, 5.0, 6.0, //
        0.0, 0.0, 7.0, 8.0,
    ];
    let hdense =
        insert_tensor(Tensor::from_f32(&dense_data, &[4, 4], Device::Cpu).unwrap()).unwrap();
    let hrhs = insert_tensor(Tensor::ones(&[4, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hbias = insert_tensor(Tensor::ones(&[4, 2], DType::F32, Device::Cpu).unwrap()).unwrap();

    let bsr = fire_w14_sparse_bsr_from_dense(hdense, 2, 2);
    assert_ne!(bsr, 0);
    let hrt_bsr = fire_w14_sparse_bsr_to_dense(bsr);
    assert_eq!(
        get_tensor(hrt_bsr).unwrap().to_f32_vec().unwrap(),
        dense_data
    );

    let (mut crow, mut col, mut vals) = (
        MaybeUninit::<u64>::uninit(),
        MaybeUninit::<u64>::uninit(),
        MaybeUninit::<u64>::uninit(),
    );
    let (mut rows, mut cols, mut br, mut bc) = (
        MaybeUninit::<usize>::uninit(),
        MaybeUninit::<usize>::uninit(),
        MaybeUninit::<usize>::uninit(),
        MaybeUninit::<usize>::uninit(),
    );
    // SAFETY: Passing duplicate pointer `crow` twice must be rejected cleanly with zero leaks.
    assert_eq!(
        unsafe {
            fire_w14_sparse_bsr_parts(
                bsr,
                crow.as_mut_ptr(),
                crow.as_mut_ptr(),
                vals.as_mut_ptr(),
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
                br.as_mut_ptr(),
                bc.as_mut_ptr(),
            )
        },
        -1
    );
    // SAFETY: All 7 pointers are distinct, aligned, and writable.
    assert_eq!(
        unsafe {
            fire_w14_sparse_bsr_parts(
                bsr,
                crow.as_mut_ptr(),
                col.as_mut_ptr(),
                vals.as_mut_ptr(),
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
                br.as_mut_ptr(),
                bc.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: All 7 slots were initialized by `fire_w14_sparse_bsr_parts`.
    let (hcrow, hcol, hvals) = unsafe {
        assert_eq!((rows.assume_init(), cols.assume_init()), (4, 4));
        assert_eq!((br.assume_init(), bc.assume_init()), (2, 2));
        (crow.assume_init(), col.assume_init(), vals.assume_init())
    };
    let bsr2 = fire_w14_sparse_bsr_new(hcrow, hcol, hvals, 4, 4);
    assert_ne!(bsr2, 0);
    let hmm_bsr = fire_w14_sparse_bsr_mm(bsr2, hrhs);
    let haddmm_bsr = fire_w14_sparse_bsr_addmm(hbias, bsr2, hrhs, 1.0, 2.0);
    assert_eq!(
        get_tensor(hmm_bsr).unwrap().to_f32_vec().unwrap(),
        vec![3.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 15.0]
    );
    assert_eq!(
        get_tensor(haddmm_bsr).unwrap().to_f32_vec().unwrap(),
        vec![7.0, 7.0, 15.0, 15.0, 23.0, 23.0, 31.0, 31.0]
    );

    let bsc = fire_w14_sparse_bsc_from_dense(hdense, 2, 2);
    assert_ne!(bsc, 0);
    let hrt_bsc = fire_w14_sparse_bsc_to_dense(bsc);
    assert_eq!(
        get_tensor(hrt_bsc).unwrap().to_f32_vec().unwrap(),
        dense_data
    );
    // SAFETY: All 7 pointers are distinct, aligned, and writable.
    assert_eq!(
        unsafe {
            fire_w14_sparse_bsc_parts(
                bsc,
                crow.as_mut_ptr(),
                col.as_mut_ptr(),
                vals.as_mut_ptr(),
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
                br.as_mut_ptr(),
                bc.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: All 7 slots were initialized by `fire_w14_sparse_bsc_parts`.
    let (hccol, hrow, hbvals) =
        unsafe { (crow.assume_init(), col.assume_init(), vals.assume_init()) };
    let bsc2 = fire_w14_sparse_bsc_new(hccol, hrow, hbvals, 4, 4);
    assert_ne!(bsc2, 0);
    let hmm_bsc = fire_w14_sparse_bsc_mm(bsc2, hrhs);
    assert_eq!(
        get_tensor(hmm_bsc).unwrap().to_f32_vec().unwrap(),
        vec![3.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 15.0]
    );

    // CSR sampled_addmm
    let csr_in = SparseCsrTensor::from_dense(&get_tensor(hdense).unwrap()).unwrap();
    let hcsr = insert_sparse_csr(csr_in).unwrap();
    let hm1 = insert_tensor(Tensor::ones(&[4, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hm2 = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hcsr_out = fire_w14_sparse_sampled_addmm(hcsr, hm1, hm2, 1.0, 0.5);
    assert_ne!(hcsr_out, 0);
    let csr_dense = with_sparse_csr(hcsr_out, SparseCsrTensor::to_dense).unwrap();
    assert_eq!(csr_dense.dims(), &[4, 4]);
    assert_eq!(remove_sparse_csr(hcsr).unwrap(), ());
    assert_eq!(remove_sparse_csr(hcsr_out).unwrap(), ());

    // 2:4 Semi-Structured sparse
    let semi = fire_w14_sparse_semi_from_dense(hdense, 0);
    assert_ne!(semi, 0);
    let hrt_semi = fire_w14_sparse_semi_to_dense(semi);
    assert_eq!(
        get_tensor(hrt_semi).unwrap().to_f32_vec().unwrap(),
        dense_data
    );
    // SAFETY: All 4 pointers are distinct, aligned, and writable.
    assert_eq!(
        unsafe {
            fire_w14_sparse_semi_parts(
                semi,
                crow.as_mut_ptr(),
                col.as_mut_ptr(),
                rows.as_mut_ptr(),
                cols.as_mut_ptr(),
            )
        },
        0
    );
    // SAFETY: All 4 slots were initialized by `fire_w14_sparse_semi_parts`.
    let (hcomp, hmeta) = unsafe {
        assert_eq!((rows.assume_init(), cols.assume_init()), (4, 4));
        (crow.assume_init(), col.assume_init())
    };
    assert_eq!(get_tensor(hcomp).unwrap().dims(), &[4, 2]);
    assert_eq!(get_tensor(hmeta).unwrap().dims(), &[4, 1]);

    let hmm_semi = fire_w14_sparse_semi_mm(semi, hrhs);
    assert_eq!(
        get_tensor(hmm_semi).unwrap().to_f32_vec().unwrap(),
        vec![3.0, 3.0, 7.0, 7.0, 11.0, 11.0, 15.0, 15.0]
    );
    let hlin_in = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hlin_b = insert_tensor(Tensor::ones(&[4], DType::F32, Device::Cpu).unwrap()).unwrap();
    let hlin_out = fire_w14_sparse_semi_linear(hlin_in, semi, hlin_b);
    assert_ne!(hlin_out, 0);
    assert_eq!(
        get_tensor(hlin_out).unwrap().to_f32_vec().unwrap(),
        vec![4.0, 8.0, 12.0, 16.0, 4.0, 8.0, 12.0, 16.0]
    );

    for h in [
        hdense, hrhs, hbias, hrt_bsr, hcrow, hcol, hvals, hmm_bsr, haddmm_bsr, hrt_bsc, hccol,
        hrow, hbvals, hmm_bsc, hm1, hm2, hrt_semi, hcomp, hmeta, hmm_semi, hlin_in, hlin_b,
        hlin_out,
    ] {
        assert_eq!(fire_tensor_free(h), 0);
    }
    assert_eq!(fire_w14_sparse_bsr_free(bsr), 0);
    assert_eq!(fire_w14_sparse_bsr_free(bsr2), 0);
    assert_eq!(fire_w14_sparse_bsc_free(bsc), 0);
    assert_eq!(fire_w14_sparse_bsc_free(bsc2), 0);
    assert_eq!(fire_w14_sparse_semi_free(semi), 0);
    assert_eq!(SPARSE_BSR.len(), bsr_before);
    assert_eq!(SPARSE_BSC.len(), bsc_before);
    assert_eq!(SPARSE_SEMI.len(), semi_before);
}

#[test]
fn test_fused_v2_and_fp8_quantize_ffi() {
    let logits = [1.0f32, -2.0, 0.5, 3.0, -1.0, 2.0, 0.0, -0.5];
    let h_logits = insert_tensor(Tensor::from_f32(&logits, &[2, 4], Device::Cpu).unwrap()).unwrap();
    let h_targets = insert_tensor(Tensor::from_i64(&[3, 1], &[2], Device::Cpu).unwrap()).unwrap();
    let h_ce_mean = fire_softcap15_cross_entropy(h_logits, h_targets, -100, 1, 0.0);
    assert_ne!(h_ce_mean, 0);
    assert!(get_tensor(h_ce_mean).unwrap().dims().is_empty());
    assert!(get_tensor(h_ce_mean).unwrap().to_f32_vec().unwrap()[0].is_finite());

    let h_ce_none = fire_softcap15_cross_entropy(h_logits, h_targets, -100, 0, 0.1);
    assert_ne!(h_ce_none, 0);
    assert_eq!(get_tensor(h_ce_none).unwrap().dims(), &[2]);

    let h_ce_sum = fire_softcap15_cross_entropy(h_logits, h_targets, -100, 2, 0.0);
    assert_ne!(h_ce_sum, 0);
    assert!(get_tensor(h_ce_sum).unwrap().dims().is_empty());
    assert_eq!(
        fire_softcap15_cross_entropy(h_logits, h_targets, -100, 3, 0.0),
        0
    );
    assert_eq!(
        fire_softcap15_cross_entropy(h_logits, h_targets, -100, -1, 0.0),
        0
    );

    let emb_vals: Vec<f32> = (0..12).map(|i| i as f32 * 0.5).collect();
    let h_ew = insert_tensor(Tensor::from_f32(&emb_vals, &[4, 3], Device::Cpu).unwrap()).unwrap();
    let h_idx = insert_tensor(Tensor::from_i64(&[0, 2], &[2], Device::Cpu).unwrap()).unwrap();
    let h_emb_f16 = fire_embedding_cast(h_ew, h_idx, 1);
    assert_ne!(h_emb_f16, 0);
    assert_eq!(get_tensor(h_emb_f16).unwrap().dims(), &[2, 3]);
    assert_eq!(get_tensor(h_emb_f16).unwrap().dtype(), DType::F16);
    let h_emb_bf16 = fire_embedding_cast(h_ew, h_idx, 2);
    assert_ne!(h_emb_bf16, 0);
    assert_eq!(get_tensor(h_emb_bf16).unwrap().dtype(), DType::BF16);
    assert_eq!(fire_embedding_cast(h_ew, h_idx, 99), 0);
    assert_eq!(fire_embedding_cast(h_ew, h_idx, 3), 0);

    let h_x = insert_tensor(
        Tensor::ones(&[2, 4], DType::F32, Device::Cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
    )
    .unwrap();
    let h_wq = insert_tensor(Tensor::ones(&[4, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
    let h_wk = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
    let h_wv = insert_tensor(Tensor::ones(&[2, 4], DType::F32, Device::Cpu).unwrap()).unwrap();
    let mut out_k = MaybeUninit::<u64>::uninit();
    let mut out_v = MaybeUninit::<u64>::uninit();
    let (pk, pv) = (out_k.as_mut_ptr(), out_v.as_mut_ptr());
    // SAFETY: Null/aliased pointers are rejected before dereferencing; CPU tensors fail cleanly.
    unsafe {
        assert_eq!(
            fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, ptr::null_mut(), pv),
            0
        );
        assert_eq!(
            fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, pk, ptr::null_mut()),
            0
        );
        assert_eq!(fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, pk, pk), 0);
        assert_eq!(fire_qkv_linear_fp32_grad(h_x, h_wq, h_wk, h_wv, pk, pv), 0);
    }

    let q_vals: Vec<f32> = (0..16).map(|i| (i as f32 + 1.0) * 0.25).collect();
    let k_vals: Vec<f32> = (0..8).map(|i| (i as f32 + 1.0) * 0.5).collect();
    let h_q =
        insert_tensor(Tensor::from_f32(&q_vals, &[1, 2, 2, 4], Device::Cpu).unwrap()).unwrap();
    let h_k =
        insert_tensor(Tensor::from_f32(&k_vals, &[1, 2, 1, 4], Device::Cpu).unwrap()).unwrap();
    let h_cos =
        insert_tensor(Tensor::ones(&[1, 2, 1, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
    let h_sin =
        insert_tensor(Tensor::zeros(&[1, 2, 1, 2], DType::F32, Device::Cpu).unwrap()).unwrap();
    // SAFETY: Null `out_k` is validated and rejected cleanly.
    assert_eq!(
        unsafe {
            fire_qk_rope_rms_norm(h_q, h_k, h_cos, h_sin, 1e-6, 1.2, 0.8, 1, ptr::null_mut())
        },
        0
    );
    let mut qk_k = MaybeUninit::<u64>::uninit();
    // SAFETY: `qk_k` is aligned and writable for one `u64`.
    let h_yq = unsafe {
        fire_qk_rope_rms_norm(h_q, h_k, h_cos, h_sin, 1e-6, 1.2, 0.8, 1, qk_k.as_mut_ptr())
    };
    assert_ne!(h_yq, 0);
    // SAFETY: `fire_qk_rope_rms_norm` initialized `qk_k` on success.
    let h_yk = unsafe { qk_k.assume_init() };
    assert_ne!(h_yk, 0);
    assert_eq!(get_tensor(h_yq).unwrap().dims(), &[1, 2, 2, 4]);
    assert_eq!(get_tensor(h_yk).unwrap().dims(), &[1, 2, 1, 4]);

    let fp8_in = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.5, 0.25, -0.75];
    let h_fp8_in = insert_tensor(Tensor::from_f32(&fp8_in, &[2, 4], Device::Cpu).unwrap()).unwrap();
    let mut inv_slot = MaybeUninit::<u64>::uninit();
    let ps = inv_slot.as_mut_ptr();
    // SAFETY: Null pointer and invalid dtype codes are rejected cleanly.
    unsafe {
        assert_eq!(fire_fp8_quantize(h_fp8_in, 9, 0, ptr::null_mut()), 0);
        assert_eq!(fire_fp8_quantize(h_fp8_in, 99, 0, ps), 0);
        assert_eq!(fire_fp8_quantize(h_fp8_in, 0, 0, ps), 0);
    }
    // SAFETY: `ps` is aligned and writable for one `u64`.
    let h_q8 = unsafe { fire_fp8_quantize(h_fp8_in, 9, 0, ps) };
    assert_ne!(h_q8, 0);
    // SAFETY: `fire_fp8_quantize` initialized `inv_slot` on success.
    let h_s8 = unsafe { inv_slot.assume_init() };
    assert_ne!(h_s8, 0);
    assert_eq!(get_tensor(h_q8).unwrap().dims(), &[2, 4]);
    assert_eq!(get_tensor(h_q8).unwrap().dtype(), DType::F8E4M3Fn);
    assert_eq!(get_tensor(h_s8).unwrap().dims(), &[1]);
    assert_eq!(get_tensor(h_s8).unwrap().dtype(), DType::F32);

    // SAFETY: `ps` is aligned and writable for one `u64`.
    let h_q8_t = unsafe { fire_fp8_quantize(h_fp8_in, 10, 1, ps) };
    assert_ne!(h_q8_t, 0);
    // SAFETY: `fire_fp8_quantize` initialized `inv_slot` on success.
    let h_s8_t = unsafe { inv_slot.assume_init() };
    assert_ne!(h_s8_t, 0);
    assert_eq!(get_tensor(h_q8_t).unwrap().dims(), &[4, 2]);
    assert_eq!(get_tensor(h_q8_t).unwrap().dtype(), DType::F8E5M2);

    for h in [
        h_logits, h_targets, h_ce_mean, h_ce_none, h_ce_sum, h_ew, h_idx, h_emb_f16, h_emb_bf16,
        h_x, h_wq, h_wk, h_wv, h_q, h_k, h_cos, h_sin, h_yq, h_yk, h_fp8_in, h_q8, h_s8, h_q8_t,
        h_s8_t,
    ] {
        assert_eq!(fire_tensor_free(h), 0);
    }
}

#[test]
fn test_fp8_linear_and_qkv_ffi() {
    let sin_handle = |dims: &[usize], seed: f64, scale: f64| {
        let t = Tensor::deterministic_sin(dims, seed, scale, Device::Cpu).unwrap();
        insert_tensor(t).unwrap()
    };

    let h_x_f32 = sin_handle(&[2, 4], 11.0, 0.5);
    let x_f16 = Tensor::deterministic_sin(&[2, 3, 4], 12.0, 0.5, Device::Cpu).unwrap();
    let h_x_f16 = insert_tensor(x_f16.to_dtype(DType::F16).unwrap()).unwrap();
    let h_w = sin_handle(&[5, 4], 13.0, 0.4);
    let h_b = sin_handle(&[5], 14.0, 0.2);

    let h_y_nobias = fire_fp8_linear(h_x_f32, h_w, 0, -1);
    assert_ne!(h_y_nobias, 0);
    let y_nobias = get_tensor(h_y_nobias).unwrap();
    assert_eq!(y_nobias.dims(), &[2, 5]);
    assert_eq!(y_nobias.dtype(), DType::F32);
    assert!(y_nobias.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

    let h_y_bias = fire_fp8_linear(h_x_f32, h_w, h_b, -1);
    assert_ne!(h_y_bias, 0);
    let y_bias = get_tensor(h_y_bias).unwrap();
    assert_eq!(y_bias.dims(), &[2, 5]);
    assert_eq!(y_bias.dtype(), DType::F32);
    assert!(y_bias.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));

    let h_y_f16 = fire_fp8_linear(h_x_f16, h_w, h_b, -1);
    assert_ne!(h_y_f16, 0);
    let y_f16 = get_tensor(h_y_f16).unwrap();
    assert_eq!(y_f16.dims(), &[2, 3, 5]);
    assert_eq!(y_f16.dtype(), DType::F16);

    let h_y_f32_out = fire_fp8_linear(h_x_f16, h_w, h_b, 0);
    assert_ne!(h_y_f32_out, 0);
    let y_f32_out = get_tensor(h_y_f32_out).unwrap();
    assert_eq!(y_f32_out.dims(), &[2, 3, 5]);
    assert_eq!(y_f32_out.dtype(), DType::F32);
    assert!(y_f32_out
        .to_f32_vec()
        .unwrap()
        .iter()
        .all(|v| v.is_finite()));

    assert_eq!(fire_fp8_linear(h_x_f32, h_w, 0, 99), 0);
    assert_eq!(fire_fp8_linear(h_x_f32, h_w, 0, 3), 0);
    assert_eq!(fire_fp8_linear(0, h_w, 0, -1), 0);

    let h_xq = sin_handle(&[2, 3, 8], 21.0, 0.5);
    let h_wq = sin_handle(&[8, 8], 22.0, 0.4);
    let h_wk = sin_handle(&[8, 8], 23.0, 0.4);
    let h_wv = sin_handle(&[8, 8], 24.0, 0.4);
    let h_wk_gqa = sin_handle(&[4, 8], 25.0, 0.4);
    let h_wv_gqa = sin_handle(&[4, 8], 26.0, 0.4);

    let mut out_k = MaybeUninit::<u64>::uninit();
    let mut out_v = MaybeUninit::<u64>::uninit();
    let (pk, pv) = (out_k.as_mut_ptr(), out_v.as_mut_ptr());
    let null = ptr::null_mut();

    // SAFETY: Null/aliased output pointers are validated and rejected before dereferencing.
    unsafe {
        assert_eq!(fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, null, pv), 0);
        assert_eq!(fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, pk, null), 0);
        assert_eq!(fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, pk, pk), 0);
        assert_eq!(fire_fp8_qkv_linear(0, h_wq, h_wk, h_wv, pk, pv), 0);
    }

    // SAFETY: `pk` and `pv` are non-null, disjoint, aligned, and writable for one `u64`.
    let h_qm = unsafe { fire_fp8_qkv_linear(h_xq, h_wq, h_wk, h_wv, pk, pv) };
    assert_ne!(h_qm, 0);
    // SAFETY: `fire_fp8_qkv_linear` initialized `out_k` and `out_v` on success.
    let (h_km, h_vm) = unsafe { (out_k.assume_init(), out_v.assume_init()) };
    assert_ne!(h_km, 0);
    assert_ne!(h_vm, 0);
    for h in [h_qm, h_km, h_vm] {
        let t = get_tensor(h).unwrap();
        assert_eq!(t.dims(), &[2, 3, 8]);
        assert_eq!(t.dtype(), DType::F32);
        assert!(t.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
    }

    // SAFETY: `pk` and `pv` are non-null, disjoint, aligned, and writable for one `u64`.
    let h_qg = unsafe { fire_fp8_qkv_linear(h_xq, h_wq, h_wk_gqa, h_wv_gqa, pk, pv) };
    assert_ne!(h_qg, 0);
    // SAFETY: `fire_fp8_qkv_linear` initialized `out_k` and `out_v` on success.
    let (h_kg, h_vg) = unsafe { (out_k.assume_init(), out_v.assume_init()) };
    assert_ne!(h_kg, 0);
    assert_ne!(h_vg, 0);
    assert_eq!(get_tensor(h_qg).unwrap().dims(), &[2, 3, 8]);
    assert_eq!(get_tensor(h_kg).unwrap().dims(), &[2, 3, 4]);
    assert_eq!(get_tensor(h_vg).unwrap().dims(), &[2, 3, 4]);
    for h in [h_qg, h_kg, h_vg] {
        let t = get_tensor(h).unwrap();
        assert_eq!(t.dtype(), DType::F32);
        assert!(t.to_f32_vec().unwrap().iter().all(|v| v.is_finite()));
    }

    let mut handles = Vec::new();
    handles.extend([h_x_f32, h_x_f16, h_w, h_b]);
    handles.extend([h_y_nobias, h_y_bias, h_y_f16, h_y_f32_out]);
    handles.extend([h_xq, h_wq, h_wk, h_wv, h_wk_gqa, h_wv_gqa]);
    handles.extend([h_qm, h_km, h_vm, h_qg, h_kg, h_vg]);
    for h in handles {
        assert_eq!(fire_tensor_free(h), 0);
    }
}
