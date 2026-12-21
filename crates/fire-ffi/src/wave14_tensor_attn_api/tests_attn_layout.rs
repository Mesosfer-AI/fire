use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::os::raw::c_char;
use std::ptr;

use fire_types::{DType, Device};
use serde_json::{json, Value};

use super::*;
use crate::compile_api::fire_string_free;
use crate::handles::insert_tensor;
use crate::tensor_api::fire_tensor_free;

fn take_json(ptr: *mut c_char) -> Value {
    assert!(!ptr.is_null(), "expected non-null JSON C string");
    // SAFETY: `ptr` was returned by `catch_cstring` and remains valid until `fire_string_free`.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .expect("valid utf8")
        .to_owned();
    // SAFETY: `ptr` was allocated by `CString::into_raw` inside `catch_cstring`.
    unsafe { fire_string_free(ptr) };
    serde_json::from_str(&s).expect("valid json")
}

#[test]
fn test_memory_format_storage_info_and_inplace_mutators() {
    let vals: Vec<f32> = (0..24).map(|i| i as f32 * 0.25).collect();
    let hx = insert_tensor(Tensor::from_f32(&vals, &[2, 3, 2, 2], Device::Cpu).unwrap()).unwrap();
    assert_eq!(fire_w14_tensor_is_contiguous_format(hx, 0), 1);
    assert_eq!(fire_w14_tensor_is_contiguous_format(hx, 2), 0);
    assert_eq!(fire_w14_tensor_is_contiguous_format(hx, 99), -1);

    let hcl = fire_w14_tensor_to_memory_format(hx, 2);
    assert_ne!(hcl, 0);
    assert_eq!(fire_w14_tensor_is_contiguous_format(hcl, 2), 1);
    assert_eq!(fire_w14_tensor_is_contiguous_format(hcl, 0), 0);
    assert_eq!(
        get_tensor(hcl).unwrap().strides().as_slice(),
        &[12, 1, 6, 3]
    );

    let info = take_json(fire_w14_tensor_untyped_storage_info_json(hx));
    assert_eq!(info["nbytes"], 24 * 4);
    assert_eq!(info["device"], "cpu");
    assert_ne!(info["data_ptr"].as_u64().unwrap(), 0);
    assert_eq!(info["is_pinned"], false);
    assert_eq!(info["is_shared"], false);
    assert_eq!(info["storage_offset"], 0);
    assert_eq!(info["element_size"], 4);
    assert!(fire_w14_tensor_untyped_storage_info_json(0).is_null());

    // empty_strided, new_empty_strided, empty_permuted
    let sh = [2usize, 3];
    let st = [10usize, 2];
    // SAFETY: `sh` and `st` are valid readable 2-element slices.
    let hes = unsafe { fire_w14_empty_strided(sh.as_ptr(), st.as_ptr(), 2, 0, 0) };
    assert_ne!(hes, 0);
    assert_eq!(get_tensor(hes).unwrap().strides().as_slice(), &[10, 2]);
    // SAFETY: Null pointer with non-zero ndim is rejected cleanly.
    assert_eq!(
        unsafe { fire_w14_empty_strided(ptr::null(), st.as_ptr(), 2, 0, 0) },
        0
    );

    // SAFETY: `sh` and `st` are valid readable slices; negative dtype/device inherits.
    let hnes = unsafe { fire_w14_new_empty_strided(hx, sh.as_ptr(), st.as_ptr(), 2, -1, -1) };
    assert_ne!(hnes, 0);
    assert_eq!(get_tensor(hnes).unwrap().dtype(), DType::F32);
    assert_eq!(get_tensor(hnes).unwrap().device(), Device::Cpu);

    let sh4 = [2usize, 3, 2, 2];
    let perm = [0usize, 2, 3, 1];
    // SAFETY: `sh4` and `perm` are valid readable 4-element slices.
    let hep = unsafe { fire_w14_empty_permuted(sh4.as_ptr(), perm.as_ptr(), 4, 0, 0) };
    assert_ne!(hep, 0);
    assert_eq!(fire_w14_tensor_is_contiguous_format(hep, 2), 1);

    // as_strided_, as_strided_scatter, resize_, resize_as_, set_storage_
    let hvec = insert_tensor(
        Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[6], Device::Cpu).unwrap(),
    )
    .unwrap();
    let s22 = [2usize, 2];
    let st21 = [2usize, 1];
    let hsrc =
        insert_tensor(Tensor::from_f32(&[10.0, 20.0, 30.0, 40.0], &[2, 2], Device::Cpu).unwrap())
            .unwrap();
    // SAFETY: `s22` and `st21` are valid 2-element slices.
    let hscat = unsafe {
        fire_w14_tensor_as_strided_scatter(hvec, hsrc, s22.as_ptr(), st21.as_ptr(), 2, 1)
    };
    assert_ne!(hscat, 0);
    assert_eq!(
        get_tensor(hscat).unwrap().to_f32_vec().unwrap(),
        vec![0.0, 10.0, 20.0, 30.0, 40.0, 5.0]
    );

    // SAFETY: `s22` and `st21` are valid 2-element slices.
    assert_eq!(
        unsafe { fire_w14_tensor_as_strided_inplace(hvec, s22.as_ptr(), st21.as_ptr(), 2, 1) },
        0
    );
    assert_eq!(get_tensor(hvec).unwrap().dims(), &[2, 2]);
    assert_eq!(get_tensor(hvec).unwrap().storage_offset(), 1);

    let hres =
        insert_tensor(Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[4], Device::Cpu).unwrap()).unwrap();
    let sh23 = [2usize, 3];
    // SAFETY: `sh23` is readable for 2 elements.
    assert_eq!(
        unsafe { fire_w14_tensor_resize_inplace(hres, sh23.as_ptr(), 2) },
        0
    );
    assert_eq!(get_tensor(hres).unwrap().dims(), &[2, 3]);
    assert_eq!(fire_w14_tensor_resize_as_inplace(hres, hsrc), 0);
    assert_eq!(get_tensor(hres).unwrap().dims(), &[2, 2]);

    let hdst = insert_tensor(Tensor::empty(&[0], DType::F32, Device::Cpu).unwrap()).unwrap();
    // SAFETY: `s22` is readable for 2 elements; null `stride_ptr` uses default contiguous strides.
    assert_eq!(
        unsafe {
            fire_w14_tensor_set_storage_inplace(hdst, hscat, 1, s22.as_ptr(), ptr::null(), 2)
        },
        0
    );
    assert_eq!(
        get_tensor(hdst).unwrap().to_f32_vec().unwrap(),
        vec![10.0, 20.0, 30.0, 40.0]
    );

    for h in [hx, hcl, hes, hnes, hep, hvec, hsrc, hscat, hres, hdst] {
        assert_eq!(fire_tensor_free(h), 0);
    }
}

#[test]
fn test_flex_block_mask_flex_attention_and_sobol() {
    let bm_before = FLEX_BLOCK_MASKS.len();
    let sb_before = SOBOL_ENGINES.len();

    let bm_c = fire_w14_flex_block_mask_causal(1, 2, 4, 4, 2, 2, 0);
    assert_ne!(bm_c, 0);
    let info = take_json(fire_w14_flex_block_mask_info_json(bm_c));
    assert_eq!(info["shape"], json!([1, 2, 4, 4]));
    assert_eq!(info["block_size_q"], 2);
    assert_eq!(info["block_size_kv"], 2);
    assert_eq!(info["total_blocks"], 8);
    assert_eq!(info["active_blocks"], 6);

    let hd = fire_w14_flex_block_mask_to_tensor(bm_c);
    assert_ne!(hd, 0);
    // Roundtrip dense bool tensor through `from_tensor`.
    let bm_rt = fire_w14_flex_block_mask_from_tensor(hd, 2, 2, 4, 4);
    assert_ne!(bm_rt, 0);

    let bm_sw = fire_w14_flex_block_mask_sliding_window(1, 1, 4, 4, 2, 2, 2, 0);
    assert_ne!(bm_sw, 0);
    assert_eq!(
        fire_w14_flex_block_mask_sliding_window(1, 1, 4, 4, 0, 2, 2, 0),
        0
    );

    let hdoc =
        insert_tensor(Tensor::from_i64(&[0, 0, 1, 1], &[1, 4], Device::Cpu).unwrap()).unwrap();
    let bm_doc = fire_w14_flex_block_mask_document(hdoc, 1, 2, 2);
    assert_ne!(bm_doc, 0);
    let hdoc_i32 =
        insert_tensor(Tensor::from_i32(&[0, 0, 1, 1], &[4], Device::Cpu).unwrap()).unwrap();
    let bm_doc_i32 = fire_w14_flex_block_mask_document(hdoc_i32, 0, 2, 2);
    assert_ne!(bm_doc_i32, 0);
    let hdoc_bad =
        insert_tensor(Tensor::from_f32(&[0.0, 0.0, 1.0, 1.0], &[4], Device::Cpu).unwrap()).unwrap();
    assert_eq!(fire_w14_flex_block_mask_document(hdoc_bad, 0, 2, 2), 0);
    assert_eq!(fire_tensor_free(hdoc_i32), 0);
    assert_eq!(fire_tensor_free(hdoc_bad), 0);
    assert_eq!(fire_w14_flex_block_mask_free(bm_doc_i32), 0);

    // FlexAttention forward with LSE + null LSE pointer rejection.
    let qkv_vals: Vec<f32> = (0..32)
        .map(|i| ((i as f32) * 0.125) - std::f32::consts::FRAC_1_SQRT_2)
        .collect();
    let hq =
        insert_tensor(Tensor::from_f32(&qkv_vals, &[1, 2, 4, 4], Device::Cpu).unwrap()).unwrap();
    let hk =
        insert_tensor(Tensor::from_f32(&qkv_vals, &[1, 2, 4, 4], Device::Cpu).unwrap()).unwrap();
    let hv =
        insert_tensor(Tensor::from_f32(&qkv_vals, &[1, 2, 4, 4], Device::Cpu).unwrap()).unwrap();

    // SAFETY: Null `out_lse_id` when `return_lse == 1` is validated and rejected cleanly.
    assert_eq!(
        unsafe {
            fire_w14_flex_attention(
                hq,
                hk,
                hv,
                1,
                0,
                0.0,
                0.0,
                0,
                0,
                0,
                bm_c,
                0,
                0,
                1,
                ptr::null_mut(),
            )
        },
        0
    );

    let mut lse_slot = MaybeUninit::<u64>::uninit();
    // SAFETY: `lse_slot` is an aligned writable `MaybeUninit<u64>`.
    let hout = unsafe {
        fire_w14_flex_attention(
            hq,
            hk,
            hv,
            1,
            0,
            0.0,
            0.0,
            0,
            0,
            0,
            bm_c,
            0,
            0,
            1,
            lse_slot.as_mut_ptr(),
        )
    };
    assert_ne!(hout, 0);
    // SAFETY: `fire_w14_flex_attention` wrote `lse_slot` on success.
    let hlse = unsafe { lse_slot.assume_init() };
    assert_ne!(hlse, 0);
    assert_eq!(get_tensor(hout).unwrap().dims(), &[1, 2, 4, 4]);
    assert_eq!(get_tensor(hlse).unwrap().dims(), &[1, 2, 4]);

    for h in [hd, hdoc, hq, hk, hv, hout, hlse] {
        assert_eq!(fire_tensor_free(h), 0);
    }
    for bm in [bm_c, bm_rt, bm_sw, bm_doc] {
        assert_eq!(fire_w14_flex_block_mask_free(bm), 0);
    }
    assert_eq!(FLEX_BLOCK_MASKS.len(), bm_before);

    // SobolEngine lifecycle
    let eng = fire_w14_sobol_new(4, 1, 1, 42);
    assert_ne!(eng, 0);
    assert_eq!(fire_w14_sobol_dimension(eng), 4);
    assert_eq!(fire_w14_sobol_num_generated(eng), 0);
    let hs1 = fire_w14_sobol_draw_base2(eng, 2, 0, 0);
    assert_ne!(hs1, 0);
    assert_eq!(get_tensor(hs1).unwrap().dims(), &[4, 4]);
    assert_eq!(fire_w14_sobol_num_generated(eng), 4);
    assert_eq!(fire_w14_sobol_fast_forward(eng, 4), 0);
    assert_eq!(fire_w14_sobol_num_generated(eng), 8);
    let hs2 = fire_w14_sobol_draw(eng, 3, 8, 0);
    assert_ne!(hs2, 0);
    assert_eq!(get_tensor(hs2).unwrap().dtype(), DType::F64);
    assert_eq!(fire_w14_sobol_reset(eng), 0);
    assert_eq!(fire_w14_sobol_num_generated(eng), 0);
    assert_eq!(fire_tensor_free(hs1), 0);
    assert_eq!(fire_tensor_free(hs2), 0);
    assert_eq!(fire_w14_sobol_free(eng), 0);
    assert_eq!(fire_w14_sobol_dimension(eng), -1);

    // Concurrent draws on independent per-engine Arc<Mutex<SobolEngine>> handles.
    let eng_a = fire_w14_sobol_new(3, 1, 1, 101);
    let eng_b = fire_w14_sobol_new(5, 0, 0, 0);
    assert_ne!(eng_a, 0);
    assert_ne!(eng_b, 0);
    let ta = std::thread::spawn(move || {
        let h = fire_w14_sobol_draw_base2(eng_a, 3, 0, 0);
        assert_ne!(h, 0);
        assert_eq!(fire_w14_sobol_num_generated(eng_a), 8);
        assert_eq!(fire_tensor_free(h), 0);
    });
    let tb = std::thread::spawn(move || {
        let h = fire_w14_sobol_draw(eng_b, 6, 8, 0);
        assert_ne!(h, 0);
        assert_eq!(fire_w14_sobol_num_generated(eng_b), 6);
        assert_eq!(fire_tensor_free(h), 0);
    });
    ta.join().unwrap();
    tb.join().unwrap();
    assert_eq!(fire_w14_sobol_free(eng_a), 0);
    assert_eq!(fire_w14_sobol_free(eng_b), 0);
    assert_eq!(SOBOL_ENGINES.len(), sb_before);
}
