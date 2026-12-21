use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::{fs, ptr, thread};

use fire_backend::cuda::{
    install_mock_device_properties, install_mock_mem_info, remove_mock_device_properties,
    remove_mock_mem_info, CudaDeviceProperties,
};
use fire_backend::rocm::{
    install_mock_rocm_device_properties, install_mock_rocm_mem_info,
    remove_mock_rocm_device_properties, remove_mock_rocm_mem_info, RocmDeviceProperties,
};
use fire_distributed::{ScheduleInterleavedZeroBubble, ZeroBubbleEvent, ZeroBubbleScheduleTrace};
use fire_tensor::Tensor;
use fire_types::{DType, Device};
use serde_json::{json, Value};

use super::*;
use crate::compile_api::{
    fire_compiled_free, fire_compiled_run, fire_graph_compile, fire_graph_free, fire_graph_input,
    fire_graph_new, fire_string_free,
};
use crate::dist_api::{
    fire_dist_group_free, fire_dist_group_rank, fire_dist_group_world_size, fire_dist_init_inproc,
};
use crate::handles::{fire_last_error, get_tensor, insert_tensor, remove_tensor};
use crate::subsystems_api::{fire_blob_copy, fire_blob_free, fire_blob_len};

fn cstr(s: &str) -> CString {
    CString::new(s).expect("valid CString")
}

fn take_cstr(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null(), "expected non-null C string: {}", last_err());
    // SAFETY: `ptr` came from `catch_cstring` (`CString::into_raw`) and is freed below.
    let s = unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned();
    // SAFETY: `ptr` was returned by `catch_cstring`.
    unsafe { fire_string_free(ptr) };
    s
}

fn last_err() -> String {
    // SAFETY: `fire_last_error` always returns a valid NUL-terminated thread-local C string.
    unsafe { CStr::from_ptr(fire_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn read_blob(blob: u64) -> Vec<u8> {
    assert_ne!(blob, 0, "expected valid blob handle: {}", last_err());
    let len = fire_blob_len(blob);
    assert!(len >= 0);
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` is writable for `buf.len()` bytes.
    assert_eq!(
        unsafe { fire_blob_copy(blob, buf.as_mut_ptr(), buf.len()) },
        0
    );
    assert_eq!(fire_blob_free(blob), 0);
    buf
}

fn make_f32(vals: &[f32], shape: &[usize]) -> u64 {
    insert_tensor(Tensor::from_f32(vals, shape, Device::Cpu).expect("f32")).expect("insert")
}

fn make_i32(vals: &[i32], shape: &[usize]) -> u64 {
    insert_tensor(Tensor::from_i32(vals, shape, Device::Cpu).expect("i32")).expect("insert")
}

fn make_bool(vals: &[bool], shape: &[usize]) -> u64 {
    insert_tensor(Tensor::from_bool(vals, shape, Device::Cpu).expect("bool")).expect("insert")
}

#[test]
fn base64_roundtrip_and_invalid_inputs() {
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    for case in [
        &[][..],
        &[0u8][..],
        &[1u8, 2][..],
        &[1u8, 2, 3][..],
        &all_bytes[..],
    ] {
        let enc = b64_encode(case);
        let dec = b64_decode(&enc).expect("valid base64");
        assert_eq!(dec, case);
    }
    assert!(b64_decode("abc").is_err());
    assert!(b64_decode("@@@@").is_err());
    assert!(b64_decode("AA=A").is_err());
}

#[test]
fn wave14_stores_in_memory_file_tcp_and_prefix_c_abi() {
    // 1. InMemoryStore + binary & empty value + add + check + wait + delete + PrefixStore
    let mem = fire_w14_store_in_memory_with_timeout_new(2_000);
    assert_ne!(mem, 0);
    assert_eq!(fire_w14_store_num_keys(mem), 0);

    let k_bin = cstr("bin_key");
    let k_empty = cstr("empty_key");
    let k_cnt = cstr("cnt");
    let payload = [0x00u8, 0xFF, 0x42, 0x00, 0x7E];
    // SAFETY: Valid CStrings and byte slices.
    unsafe {
        assert_eq!(
            fire_w14_store_set(mem, k_bin.as_ptr(), payload.as_ptr(), payload.len()),
            0
        );
        assert_eq!(fire_w14_store_set(mem, k_empty.as_ptr(), ptr::null(), 0), 0);
        let b1 = fire_w14_store_get(mem, k_bin.as_ptr());
        assert_eq!(read_blob(b1), payload);
        let b_empty = fire_w14_store_get(mem, k_empty.as_ptr());
        assert!(read_blob(b_empty).is_empty());

        let mut found = -1i32;
        let miss = fire_w14_store_try_get(mem, cstr("absent").as_ptr(), &mut found);
        assert_eq!(miss, 0);
        assert_eq!(found, 0);
        assert!(last_err().is_empty());

        assert_eq!(fire_w14_store_add(mem, k_cnt.as_ptr(), 10), 10);
        assert_eq!(fire_w14_store_add(mem, k_cnt.as_ptr(), -11), -1);
        // Non-integer add returns i64::MIN with fire_last_error set.
        assert_eq!(fire_w14_store_add(mem, k_bin.as_ptr(), 1), i64::MIN);
        assert!(!last_err().is_empty());

        let keys_ok = cstr(r#"["bin_key","empty_key","cnt"]"#);
        let keys_no = cstr(r#"["bin_key","missing"]"#);
        assert_eq!(fire_w14_store_check(mem, keys_ok.as_ptr()), 1);
        assert_eq!(fire_w14_store_check(mem, keys_no.as_ptr()), 0);
        assert_eq!(fire_w14_store_wait(mem, keys_ok.as_ptr(), 500), 0);
        assert_eq!(fire_w14_store_wait(mem, keys_no.as_ptr(), 25), -1);
        assert_eq!(fire_w14_store_num_keys(mem), 3);

        // PrefixStore over InMemoryStore
        let pfx = fire_w14_store_prefix_new(cstr("ns0").as_ptr(), mem);
        assert_ne!(pfx, 0);
        let k_sub = cstr("x");
        assert_eq!(
            fire_w14_store_set(pfx, k_sub.as_ptr(), b"hi".as_ptr(), 2),
            0
        );
        let got = read_blob(fire_w14_store_get(mem, cstr("ns0/x").as_ptr()));
        assert_eq!(got, b"hi");
        assert_eq!(fire_w14_store_delete_key(pfx, k_sub.as_ptr()), 1);
        assert_eq!(fire_w14_store_delete_key(pfx, k_sub.as_ptr()), 0);
        assert_eq!(fire_w14_store_free(pfx), 0);
    }
    assert_eq!(fire_w14_store_free(mem), 0);

    // 2. FileStore
    let tmp_dir = std::env::temp_dir().join(format!(
        "fire_ffi_w14_filestore_{}_{}",
        std::process::id(),
        next_w14_id()
    ));
    let _ = fs::remove_dir_all(&tmp_dir);
    let dir_c = cstr(tmp_dir.to_str().expect("utf8 path"));
    // SAFETY: `dir_c` is a valid CString.
    let fstore = unsafe { fire_w14_store_file_new(dir_c.as_ptr(), -1) };
    assert_ne!(fstore, 0, "file store failed: {}", last_err());
    // SAFETY: Valid CStrings and pointers.
    unsafe {
        assert_eq!(
            fire_w14_store_set(fstore, cstr("k").as_ptr(), b"persisted".as_ptr(), 9),
            0
        );
        assert_eq!(
            read_blob(fire_w14_store_get(fstore, cstr("k").as_ptr())),
            b"persisted"
        );
    }
    assert_eq!(fire_w14_store_free(fstore), 0);
    let _ = fs::remove_dir_all(&tmp_dir);

    // 3. TCPStore (ephemeral master + client)
    let host = cstr("127.0.0.1");
    let mut bound_port: u16 = 0;
    // SAFETY: Valid CString and writable `u16`.
    let master = unsafe { fire_w14_store_tcp_new(host.as_ptr(), 0, 1, 3_000, &mut bound_port) };
    assert_ne!(master, 0, "tcp master failed: {}", last_err());
    assert!(bound_port > 0);
    // SAFETY: Valid CString and null optional `out_port`.
    let client =
        unsafe { fire_w14_store_tcp_new(host.as_ptr(), bound_port, 0, 3_000, ptr::null_mut()) };
    assert_ne!(client, 0, "tcp client failed: {}", last_err());
    // SAFETY: Valid CStrings and byte slice.
    unsafe {
        assert_eq!(
            fire_w14_store_set(client, cstr("tcp_k").as_ptr(), b"ok_tcp".as_ptr(), 6),
            0
        );
        assert_eq!(
            read_blob(fire_w14_store_get(master, cstr("tcp_k").as_ptr())),
            b"ok_tcp"
        );
        assert_eq!(fire_w14_store_add(client, cstr("tcp_c").as_ptr(), 7), 7);
        assert_eq!(fire_w14_store_add(master, cstr("tcp_c").as_ptr(), 5), 12);
    }
    assert_eq!(fire_w14_store_free(client), 0);
    assert_eq!(fire_w14_store_free(master), 0);
}

#[test]
fn wave14_extended_collectives_and_byte_collectives_c_abi() {
    let mut pgs = [0u64; 2];
    // SAFETY: `pgs` is writable for 2 `u64`s.
    assert_eq!(unsafe { fire_dist_init_inproc(2, pgs.as_mut_ptr()) }, 0);

    let handles: Vec<_> = pgs
        .iter()
        .copied()
        .map(|pg| {
            thread::spawn(move || {
                let r = fire_dist_group_rank(pg) as usize;
                assert_eq!(fire_w14_dist_monitored_barrier(pg, 3_000), 0);

                // reduce to dst=0 (Sum)
                let t = make_f32(&[(r + 1) as f32, (r + 1) as f32 * 2.0], &[2]);
                let red = fire_w14_dist_reduce(pg, t, 0, 0);
                assert_ne!(red, 0);
                let red_v = get_tensor(red).expect("red").to_f32_vec().expect("v");
                if r == 0 {
                    assert_eq!(red_v, vec![3.0, 6.0]);
                } else {
                    assert_eq!(red_v, vec![2.0, 4.0]);
                }

                // all_reduce_coalesced (Sum)
                let ta = make_f32(&[r as f32 + 1.0], &[1]);
                let tb = make_f32(&[r as f32 + 10.0], &[1]);
                let ins = [ta, tb];
                let mut ar_out = [0u64; 2];
                // SAFETY: Valid 2-element arrays.
                assert_eq!(
                    unsafe {
                        fire_w14_dist_all_reduce_coalesced(
                            pg,
                            ins.as_ptr(),
                            2,
                            0,
                            ar_out.as_mut_ptr(),
                        )
                    },
                    0
                );
                assert_eq!(
                    get_tensor(ar_out[0]).expect("a0").to_f32_vec().expect("v"),
                    vec![3.0]
                );
                assert_eq!(
                    get_tensor(ar_out[1]).expect("a1").to_f32_vec().expect("v"),
                    vec![21.0]
                );

                // all_gather_coalesced: world_size(2) * count(2) = 4 outputs
                let mut ag_out = [0u64; 4];
                // SAFETY: `ins` has 2 elements, `ag_out` has 4 elements.
                assert_eq!(
                    unsafe {
                        fire_w14_dist_all_gather_coalesced(pg, ins.as_ptr(), 2, ag_out.as_mut_ptr())
                    },
                    0
                );
                assert_eq!(
                    get_tensor(ag_out[0])
                        .expect("r0t0")
                        .to_f32_vec()
                        .expect("v"),
                    vec![1.0]
                );
                assert_eq!(
                    get_tensor(ag_out[3])
                        .expect("r1t1")
                        .to_f32_vec()
                        .expect("v"),
                    vec![11.0]
                );

                // reduce_scatter_list (Sum)
                let rs0 = make_f32(&[(r + 1) as f32, 1.0], &[2]);
                let rs1 = make_f32(&[(r + 1) as f32 * 5.0], &[1]);
                let rs_in = [rs0, rs1];
                // SAFETY: `rs_in` has 2 elements == world_size.
                let rs_h = unsafe { fire_w14_dist_reduce_scatter_list(pg, rs_in.as_ptr(), 2, 0) };
                assert_ne!(rs_h, 0);
                if r == 0 {
                    assert_eq!(
                        get_tensor(rs_h).expect("rs0").to_f32_vec().expect("v"),
                        vec![3.0, 2.0]
                    );
                } else {
                    assert_eq!(
                        get_tensor(rs_h).expect("rs1").to_f32_vec().expect("v"),
                        vec![15.0]
                    );
                }

                // split_group (rank 0 included in color=7, rank 1 excluded)
                let mut in_group = -1i32;
                // SAFETY: `&mut in_group` is a valid writable `i32`.
                let split_pg = unsafe {
                    fire_w14_dist_split_group(pg, i32::from(r == 0), 7, 0, &mut in_group)
                };
                if r == 0 {
                    assert_eq!(in_group, 1);
                    assert_ne!(split_pg, 0);
                    assert_eq!(fire_dist_group_world_size(split_pg), 1);
                    assert_eq!(fire_dist_group_free(split_pg), 0);
                } else {
                    assert_eq!(in_group, 0);
                    assert_eq!(split_pg, 0);
                    assert!(last_err().is_empty());
                }

                // new_subgroups(group_size = 1)
                let sub_pg = fire_w14_dist_new_subgroups(pg, 1);
                assert_ne!(sub_pg, 0);
                assert_eq!(fire_dist_group_world_size(sub_pg), 1);
                assert_eq!(fire_dist_group_free(sub_pg), 0);

                // Byte collectives: broadcast, all_gather, gather, scatter, send/recv
                let msg = format!("rank_{r}_msg");
                // SAFETY: Valid slice pointers.
                let bc_json = take_cstr(unsafe {
                    fire_w14_dist_broadcast_bytes_json(pg, msg.as_ptr(), msg.len(), 1)
                });
                let bc_val: Value = serde_json::from_str(&bc_json).expect("json");
                assert_eq!(
                    b64_decode(bc_val["bytes_b64"].as_str().expect("b64")).expect("dec"),
                    b"rank_1_msg"
                );

                // SAFETY: Valid slice pointers.
                let ag_json = take_cstr(unsafe {
                    fire_w14_dist_all_gather_bytes_json(pg, msg.as_ptr(), msg.len())
                });
                let ag_val: Value = serde_json::from_str(&ag_json).expect("json");
                let ag_arr = ag_val["items_b64"].as_array().expect("arr");
                assert_eq!(ag_arr.len(), 2);
                assert_eq!(
                    b64_decode(ag_arr[0].as_str().expect("s")).expect("dec"),
                    b"rank_0_msg"
                );
                assert_eq!(
                    b64_decode(ag_arr[1].as_str().expect("s")).expect("dec"),
                    b"rank_1_msg"
                );

                // SAFETY: Valid slice pointers.
                let g_json = take_cstr(unsafe {
                    fire_w14_dist_gather_bytes_json(pg, msg.as_ptr(), msg.len(), 0)
                });
                let g_val: Value = serde_json::from_str(&g_json).expect("json");
                if r == 0 {
                    assert_eq!(g_val["items_b64"].as_array().expect("arr").len(), 2);
                } else {
                    assert!(g_val["items_b64"].is_null());
                }

                let sc_items =
                    cstr(&json!([b64_encode(b"to_r0"), b64_encode(b"to_r1")]).to_string());
                // SAFETY: Valid CString on rank 0, null on rank 1.
                let sc_json = take_cstr(unsafe {
                    fire_w14_dist_scatter_bytes_json(
                        pg,
                        if r == 0 {
                            sc_items.as_ptr()
                        } else {
                            ptr::null()
                        },
                        0,
                    )
                });
                let sc_val: Value = serde_json::from_str(&sc_json).expect("json");
                let expected_sc = if r == 0 { b"to_r0" } else { b"to_r1" };
                assert_eq!(
                    b64_decode(sc_val["bytes_b64"].as_str().expect("s")).expect("dec"),
                    expected_sc
                );

                if r == 0 {
                    let p2p = b"p2p_payload";
                    // SAFETY: Valid slice pointer.
                    assert_eq!(
                        unsafe { fire_w14_dist_send_bytes(pg, p2p.as_ptr(), p2p.len(), 1, 0) },
                        0
                    );
                } else {
                    let r_json = take_cstr(fire_w14_dist_recv_bytes_json(pg, 0, 0));
                    let r_val: Value = serde_json::from_str(&r_json).expect("json");
                    assert_eq!(
                        b64_decode(r_val["bytes_b64"].as_str().expect("s")).expect("dec"),
                        b"p2p_payload"
                    );
                }

                for h in [
                    t, red, ta, tb, ar_out[0], ar_out[1], ag_out[0], ag_out[1], ag_out[2],
                    ag_out[3], rs0, rs1, rs_h,
                ] {
                    let _ = remove_tensor(h);
                }
            })
        })
        .collect();

    for h in handles {
        h.join().expect("rank thread panicked");
    }
    for pg in pgs {
        assert_eq!(fire_dist_group_free(pg), 0);
    }
}

#[test]
fn wave14_pp_schedule_fsdp2_and_distribute_tensor_c_abi() {
    // 1. PP schedule plans (Interleaved1F1B & InterleavedZeroBubble)
    let p1f1b = take_cstr(fire_w14_pp_schedule_plan_json(0, 2, 2, 4));
    let v0: Value = serde_json::from_str(&p1f1b).expect("1f1b json");
    assert_eq!(v0["kind"].as_str(), Some("Interleaved1F1B"));
    assert_eq!(v0["total_stages"].as_u64(), Some(4));
    assert_eq!(v0["total_forward"].as_u64(), Some(16));
    assert_eq!(v0["total_backward_weight"].as_u64(), Some(0));

    let pzb = take_cstr(fire_w14_pp_schedule_plan_json(1, 2, 2, 4));
    let v1: Value = serde_json::from_str(&pzb).expect("zb json");
    assert_eq!(v1["kind"].as_str(), Some("InterleavedZeroBubble"));
    assert_eq!(v1["all_b_before_w_valid"].as_bool(), Some(true));
    assert_eq!(v1["any_deferred_weights"].as_bool(), Some(true));
    assert_eq!(v1["total_forward"].as_u64(), Some(16));
    assert_eq!(v1["total_backward_input"].as_u64(), Some(16));
    assert_eq!(v1["total_backward_weight"].as_u64(), Some(16));

    // 2. FSDP2 with pinned CPU offload + distribute_tensor across 2 inproc ranks
    let mut pgs = [0u64; 2];
    // SAFETY: `pgs` is writable for 2 `u64`s.
    assert_eq!(unsafe { fire_dist_init_inproc(2, pgs.as_mut_ptr()) }, 0);

    let workers: Vec<_> = pgs
        .iter()
        .copied()
        .map(|pg| {
            thread::spawn(move || {
                let r = fire_dist_group_rank(pg) as usize;
                let p0 = if r == 0 {
                    make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2])
                } else {
                    make_f32(&[-9.0, -9.0, -9.0, -9.0], &[2, 2])
                };
                let p1 = make_f32(&[5.0, 6.0], &[2]);
                let params = [p0, p1];
                // SAFETY: `params` is readable for 2 handles.
                let fsdp = unsafe { fire_w14_fsdp2_new(pg, params.as_ptr(), 2, 1, 1, -1) };
                assert_ne!(fsdp, 0, "fsdp2_new failed: {}", last_err());

                let mut shards = [0u64; 2];
                // SAFETY: `shards` is writable for 2 handles.
                assert_eq!(
                    unsafe { fire_w14_fsdp2_local_shards(fsdp, shards.as_mut_ptr(), 2) },
                    2
                );
                assert!(get_tensor(shards[0]).expect("s0").is_pinned());
                assert_eq!(get_tensor(shards[0]).expect("s0").dims(), &[2]);
                assert_eq!(get_tensor(shards[1]).expect("s1").dims(), &[1]);

                let mut unsharded = [0u64; 2];
                // SAFETY: `unsharded` is writable for 2 handles.
                assert_eq!(
                    unsafe { fire_w14_fsdp2_unshard_all(fsdp, unsharded.as_mut_ptr(), 2) },
                    2
                );
                assert_eq!(
                    get_tensor(unsharded[0])
                        .expect("u0")
                        .to_f32_vec()
                        .expect("v"),
                    vec![1.0, 2.0, 3.0, 4.0]
                );

                // Reduce-scatter gradients across 2 ranks (Avg)
                let g0 = make_f32(&[(r + 1) as f32; 4], &[2, 2]);
                let g1 = make_f32(&[2.0 * (r + 1) as f32; 2], &[2]);
                let grads = [g0, g1];
                let mut out_g = [0u64; 2];
                // SAFETY: `grads` and `out_g` are valid 2-element arrays.
                assert_eq!(
                    unsafe {
                        fire_w14_fsdp2_reduce_scatter_grads(
                            fsdp,
                            grads.as_ptr(),
                            2,
                            out_g.as_mut_ptr(),
                        )
                    },
                    0
                );
                assert_eq!(
                    get_tensor(out_g[0]).expect("og0").to_f32_vec().expect("v"),
                    vec![1.5, 1.5]
                );
                assert_eq!(
                    get_tensor(out_g[1]).expect("og1").to_f32_vec().expect("v"),
                    vec![3.0]
                );
                assert_eq!(fire_w14_fsdp2_reshard_all(fsdp), 0);
                assert_eq!(fire_w14_fsdp2_free(fsdp), 0);

                // distribute_tensor: Replicate and Shard(1)
                let full = make_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], &[2, 4]);
                let rep = fire_w14_distribute_tensor(pg, full, 0, 0);
                assert_eq!(get_tensor(rep).expect("rep").dims(), &[2, 4]);
                let shd = fire_w14_distribute_tensor(pg, full, 1, 1);
                assert_eq!(get_tensor(shd).expect("shd").dims(), &[2, 2]);
                let expected_shd = if r == 0 {
                    vec![1.0, 2.0, 5.0, 6.0]
                } else {
                    vec![3.0, 4.0, 7.0, 8.0]
                };
                assert_eq!(
                    get_tensor(shd).expect("shd").to_f32_vec().expect("v"),
                    expected_shd
                );

                for h in [
                    p0,
                    p1,
                    shards[0],
                    shards[1],
                    unsharded[0],
                    unsharded[1],
                    g0,
                    g1,
                    out_g[0],
                    out_g[1],
                    full,
                    rep,
                    shd,
                ] {
                    let _ = remove_tensor(h);
                }
            })
        })
        .collect();

    for w in workers {
        w.join().expect("fsdp2 thread panicked");
    }
    for pg in pgs {
        assert_eq!(fire_dist_group_free(pg), 0);
    }
}

#[test]
fn wave14_all_24_graph_ops_c_abi() {
    // Group A: executable chain exercising cumsum, triu, tril, masked_fill, roll, flip,
    // repeat_interleave, topk, scatter_add, addcdiv, unfold, cdist, kron.
    let g = fire_graph_new();
    assert_ne!(g, 0);
    let sh22 = [2usize, 2];
    // SAFETY: Valid stack shape slices.
    let (x, y, mask, idx) = unsafe {
        (
            fire_graph_input(g, sh22.as_ptr(), 2, 0),
            fire_graph_input(g, sh22.as_ptr(), 2, 0),
            fire_graph_input(g, sh22.as_ptr(), 2, 6), // Bool
            fire_graph_input(g, sh22.as_ptr(), 2, 3), // I32
        )
    };
    assert!(x >= 0 && y >= 0 && mask >= 0 && idx >= 0);

    let cs = fire_w14_graph_cumsum(g, x as usize, 1);
    let tu = fire_w14_graph_triu(g, cs as usize, 0);
    let tl = fire_w14_graph_tril(g, tu as usize, 0);
    let mf = fire_w14_graph_masked_fill(g, tl as usize, mask as usize, 0.5);
    let shifts = [1isize];
    let rdims = [1usize];
    // SAFETY: Valid 1-element stack arrays.
    let rl = unsafe { fire_w14_graph_roll(g, mf as usize, shifts.as_ptr(), 1, rdims.as_ptr(), 1) };
    // SAFETY: Valid 1-element stack array.
    let fl = unsafe { fire_w14_graph_flip(g, rl as usize, rdims.as_ptr(), 1) };
    let sa = fire_w14_graph_scatter_add(g, fl as usize, 1, idx as usize, y as usize);
    let acd = fire_w14_graph_addcdiv(g, sa as usize, x as usize, y as usize, 0.5);
    let ri = fire_w14_graph_repeat_interleave(g, acd as usize, 2, 0);
    let tk = fire_w14_graph_topk(g, ri as usize, 1, 1, 1);
    let uf = fire_w14_graph_unfold(g, ri as usize, 0, 2, 1);
    let cd = fire_w14_graph_cdist(g, x as usize, y as usize, 2.0);
    let kr = fire_w14_graph_kron(g, cd as usize, y as usize);
    for v in [cs, tu, tl, mf, rl, fl, sa, acd, ri, tk, uf, cd, kr] {
        assert!(v >= 0, "graph op failed: {}", last_err());
    }

    let compiled = fire_graph_compile(g, kr as usize, 0);
    assert_ne!(compiled, 0, "compile failed: {}", last_err());
    let tx = make_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
    let ty = make_f32(&[2.0, 2.0, 2.0, 2.0], &[2, 2]);
    let tm = make_bool(&[false, true, false, false], &[2, 2]);
    let ti = make_i32(&[0, 1, 1, 0], &[2, 2]);
    let run_in = [tx, ty, tm, ti];
    // SAFETY: `run_in` has 4 valid tensor handles.
    let out = unsafe { fire_compiled_run(compiled, run_in.as_ptr(), run_in.len()) };
    assert_ne!(out, 0, "compiled run failed: {}", last_err());
    assert_eq!(get_tensor(out).expect("out").dims(), &[4, 4]);
    assert_eq!(fire_compiled_free(compiled), 0);
    for h in [tx, ty, tm, ti, out] {
        let _ = remove_tensor(h);
    }

    // Group B: remaining 11 Wave 14 IR ops (grouped_mm, scaled_grouped_mm, rope,
    // linear_cross_entropy, flex_attention, conv_transpose1d/2d/3d, instance_norm,
    // adaptive_max_pool2d, affine_grid).
    let g2 = fire_graph_new();
    let sh_a3 = [2usize, 2, 4];
    let sh_b3 = [2usize, 4, 3];
    let sh_sc = [2usize, 1, 1];
    let sh_rope = [1usize, 2, 2, 4];
    let sh_cs = [2usize, 2];
    let sh_h = [2usize, 4];
    let sh_w = [5usize, 4];
    let sh_t = [2usize];
    let sh_qkv = [1usize, 2, 3, 4];
    let sh_ct1_x = [1usize, 2, 4];
    let sh_ct1_w = [2usize, 2, 3];
    let sh_ct2_x = [1usize, 2, 4, 4];
    let sh_ct2_w = [2usize, 2, 3, 3];
    let sh_ct3_x = [1usize, 2, 3, 3, 3];
    let sh_ct3_w = [2usize, 2, 2, 2, 2];
    let sh_theta = [1usize, 2, 3];
    // SAFETY: Valid stack shape arrays.
    let (
        ia3,
        ib3,
        isa,
        isb,
        irope,
        icos,
        isin,
        ih,
        iw,
        itgt,
        iq,
        ict1x,
        ict1w,
        ict2x,
        ict2w,
        ict3x,
        ict3w,
        itheta,
    ) = unsafe {
        (
            fire_graph_input(g2, sh_a3.as_ptr(), 3, 0),
            fire_graph_input(g2, sh_b3.as_ptr(), 3, 0),
            fire_graph_input(g2, sh_sc.as_ptr(), 3, 0),
            fire_graph_input(g2, sh_sc.as_ptr(), 3, 0),
            fire_graph_input(g2, sh_rope.as_ptr(), 4, 0),
            fire_graph_input(g2, sh_cs.as_ptr(), 2, 0),
            fire_graph_input(g2, sh_cs.as_ptr(), 2, 0),
            fire_graph_input(g2, sh_h.as_ptr(), 2, 0),
            fire_graph_input(g2, sh_w.as_ptr(), 2, 0),
            fire_graph_input(g2, sh_t.as_ptr(), 1, 7), // I64
            fire_graph_input(g2, sh_qkv.as_ptr(), 4, 0),
            fire_graph_input(g2, sh_ct1_x.as_ptr(), 3, 0),
            fire_graph_input(g2, sh_ct1_w.as_ptr(), 3, 0),
            fire_graph_input(g2, sh_ct2_x.as_ptr(), 4, 0),
            fire_graph_input(g2, sh_ct2_w.as_ptr(), 4, 0),
            fire_graph_input(g2, sh_ct3_x.as_ptr(), 5, 0),
            fire_graph_input(g2, sh_ct3_w.as_ptr(), 5, 0),
            fire_graph_input(g2, sh_theta.as_ptr(), 3, 0),
        )
    };
    let ones2 = [1usize, 1];
    let zeros2 = [0usize, 0];
    let ones3 = [1usize, 1, 1];
    let zeros3 = [0usize, 0, 0];
    let ag_size = [1usize, 2, 4, 4];

    let v_gmm = fire_w14_graph_grouped_mm(g2, ia3 as usize, ib3 as usize, -1, -1);
    let v_sgmm = fire_w14_graph_scaled_grouped_mm(
        g2,
        ia3 as usize,
        ib3 as usize,
        isa as usize,
        isb as usize,
        -1,
        -1,
    );
    let v_rope = fire_w14_graph_rope(g2, irope as usize, icos as usize, isin as usize);
    let v_lce = fire_w14_graph_linear_cross_entropy(
        g2,
        ih as usize,
        iw as usize,
        -1,
        itgt as usize,
        1,
        -100,
        0.0,
    );
    let v_flex =
        fire_w14_graph_flex_attention(g2, iq as usize, iq as usize, iq as usize, 1, 0.0, 0, 0);
    let v_ct1 =
        fire_w14_graph_conv_transpose1d(g2, ict1x as usize, ict1w as usize, -1, 1, 0, 0, 1, 1);
    // SAFETY: Valid 2-element stack arrays.
    let v_ct2 = unsafe {
        fire_w14_graph_conv_transpose2d(
            g2,
            ict2x as usize,
            ict2w as usize,
            -1,
            ones2.as_ptr(),
            zeros2.as_ptr(),
            zeros2.as_ptr(),
            ones2.as_ptr(),
            1,
        )
    };
    // SAFETY: Valid 3-element stack arrays.
    let v_ct3 = unsafe {
        fire_w14_graph_conv_transpose3d(
            g2,
            ict3x as usize,
            ict3w as usize,
            -1,
            ones3.as_ptr(),
            zeros3.as_ptr(),
            zeros3.as_ptr(),
            ones3.as_ptr(),
            1,
        )
    };
    let v_inorm = fire_w14_graph_instance_norm(g2, ict2x as usize, -1, -1, 1e-5);
    let v_amp2 = fire_w14_graph_adaptive_max_pool2d(g2, ict2x as usize, 2, 2);
    // SAFETY: `ag_size` has 4 elements.
    let v_ag = unsafe {
        fire_w14_graph_affine_grid(g2, itheta as usize, ag_size.as_ptr(), ag_size.len(), 0)
    };

    for v in [
        v_gmm, v_sgmm, v_rope, v_lce, v_flex, v_ct1, v_ct2, v_ct3, v_inorm, v_amp2, v_ag,
    ] {
        assert!(v >= 0, "graph op failed: {}", last_err());
    }
    assert_eq!(fire_graph_free(g2), 0);
}

#[test]
fn wave14_cuda_and_rocm_introspect_rng_tx_and_comm_probes_c_abi() {
    // High synthetic ordinals avoid clashing with ordinal 0 in parallel tests.
    let cuda_ord = 711usize;
    let rocm_ord = 712usize;

    // CUDA mock device properties & mem_get_info
    install_mock_device_properties(CudaDeviceProperties::new(
        cuda_ord,
        "FFI Mock CUDA GPU",
        9,
        0,
        80u64 << 30,
        132,
        1024,
        32,
    ));
    install_mock_mem_info(cuda_ord, 70u64 << 30, 80u64 << 30);

    let cprops: Value =
        serde_json::from_str(&take_cstr(fire_w14_cuda_device_properties_json(cuda_ord)))
            .expect("cuda props json");
    assert_eq!(cprops["name"].as_str(), Some("FFI Mock CUDA GPU"));
    assert_eq!(cprops["major"].as_i64(), Some(9));
    assert_eq!(cprops["warp_size"].as_i64(), Some(32));

    let mut c_free = 0u64;
    let mut c_total = 0u64;
    // SAFETY: Distinct stack `u64` locals.
    assert_eq!(
        unsafe { fire_w14_cuda_mem_get_info(cuda_ord, &mut c_free, &mut c_total) },
        0
    );
    assert_eq!((c_free, c_total), (70u64 << 30, 80u64 << 30));
    // Aliased output pointers must be rejected.
    // SAFETY: Testing runtime rejection of aliased pointers before any write.
    assert_eq!(
        unsafe { fire_w14_cuda_mem_get_info(cuda_ord, &mut c_free, &mut c_free) },
        -1
    );
    remove_mock_device_properties(cuda_ord);
    remove_mock_mem_info(cuda_ord);

    let cstats: Value = serde_json::from_str(&take_cstr(fire_w14_cuda_memory_stats_json(cuda_ord)))
        .expect("cuda stats");
    assert_eq!(cstats["allocated_bytes_current"].as_u64(), Some(0));
    let csum = take_cstr(fire_w14_cuda_memory_summary(cuda_ord));
    assert!(csum.contains("CUDA Memory Summary"));
    assert_eq!(fire_w14_cuda_reset_peak_memory_stats(cuda_ord), 0);

    // CUDA RNG roundtrip
    assert_eq!(fire_w14_cuda_manual_seed(cuda_ord, 2026), 0);
    assert_eq!(fire_w14_cuda_initial_seed(cuda_ord), 2026);
    let crng: Value = serde_json::from_str(&take_cstr(fire_w14_cuda_get_rng_state_json(cuda_ord)))
        .expect("cuda rng");
    let cbytes = b64_decode(crng["bytes_b64"].as_str().expect("b64")).expect("dec");
    assert_eq!(cbytes.len(), 16);
    assert_eq!(fire_w14_cuda_manual_seed(cuda_ord, 9999), 0);
    assert_eq!(fire_w14_cuda_initial_seed(cuda_ord), 9999);
    // SAFETY: `cbytes` is readable for 16 bytes.
    assert_eq!(
        unsafe { fire_w14_cuda_set_rng_state(cuda_ord, cbytes.as_ptr(), cbytes.len()) },
        0
    );
    assert_eq!(fire_w14_cuda_initial_seed(cuda_ord), 2026);
    let crng_all = take_cstr(fire_w14_cuda_get_rng_state_all_json());
    let crng_all_c = cstr(&crng_all);
    // SAFETY: Valid CString.
    assert_eq!(
        unsafe { fire_w14_cuda_set_rng_state_all_json(crng_all_c.as_ptr()) },
        0
    );
    assert_eq!(fire_w14_cuda_manual_seed_all(42), 0);

    // NVTX & NCCL probe
    let range_msg = cstr("ffi_w14_range");
    // SAFETY: Valid CString.
    let depth = unsafe { fire_w14_cuda_nvtx_range_push(range_msg.as_ptr()) };
    assert!(depth >= 0);
    // SAFETY: Valid CString.
    assert_eq!(unsafe { fire_w14_cuda_nvtx_mark(range_msg.as_ptr()) }, 0);
    assert_eq!(fire_w14_cuda_nvtx_range_pop(), depth);
    let nccl_info: Value =
        serde_json::from_str(&take_cstr(fire_w14_cuda_nccl_info_json())).expect("nccl json");
    assert!(nccl_info["available"].is_boolean());

    // ROCm mock device properties & mem_get_info
    install_mock_rocm_device_properties(RocmDeviceProperties::new(
        rocm_ord,
        "FFI Mock ROCm GPU",
        9,
        4,
        192u64 << 30,
        304,
        1024,
        64,
    ));
    install_mock_rocm_mem_info(rocm_ord, 180u64 << 30, 192u64 << 30);

    let rprops: Value =
        serde_json::from_str(&take_cstr(fire_w14_rocm_device_properties_json(rocm_ord)))
            .expect("rocm props json");
    assert_eq!(rprops["name"].as_str(), Some("FFI Mock ROCm GPU"));
    assert_eq!(rprops["warp_size"].as_i64(), Some(64));

    let mut r_free = 0u64;
    let mut r_total = 0u64;
    // SAFETY: Distinct stack `u64` locals.
    assert_eq!(
        unsafe { fire_w14_rocm_mem_get_info(rocm_ord, &mut r_free, &mut r_total) },
        0
    );
    assert_eq!((r_free, r_total), (180u64 << 30, 192u64 << 30));
    remove_mock_rocm_device_properties(rocm_ord);
    remove_mock_rocm_mem_info(rocm_ord);

    let rstats: Value = serde_json::from_str(&take_cstr(fire_w14_rocm_memory_stats_json(rocm_ord)))
        .expect("rocm stats");
    assert_eq!(rstats["allocated_bytes_current"].as_u64(), Some(0));
    let rsum = take_cstr(fire_w14_rocm_memory_summary(rocm_ord));
    assert!(rsum.contains("ROCm Memory Summary"));
    assert_eq!(fire_w14_rocm_reset_peak_memory_stats(rocm_ord), 0);

    // ROCm RNG roundtrip
    assert_eq!(fire_w14_rocm_manual_seed(rocm_ord, 7777), 0);
    assert_eq!(fire_w14_rocm_initial_seed(rocm_ord), 7777);
    let rrng: Value = serde_json::from_str(&take_cstr(fire_w14_rocm_get_rng_state_json(rocm_ord)))
        .expect("rocm rng");
    let rbytes = b64_decode(rrng["bytes_b64"].as_str().expect("b64")).expect("dec");
    assert_eq!(rbytes.len(), 16);
    assert_eq!(fire_w14_rocm_manual_seed(rocm_ord, 1234), 0);
    // SAFETY: `rbytes` is readable for 16 bytes.
    assert_eq!(
        unsafe { fire_w14_rocm_set_rng_state(rocm_ord, rbytes.as_ptr(), rbytes.len()) },
        0
    );
    assert_eq!(fire_w14_rocm_initial_seed(rocm_ord), 7777);
    let rrng_all = take_cstr(fire_w14_rocm_get_rng_state_all_json());
    let rrng_all_c = cstr(&rrng_all);
    // SAFETY: Valid CString.
    assert_eq!(
        unsafe { fire_w14_rocm_set_rng_state_all_json(rrng_all_c.as_ptr()) },
        0
    );
    assert_eq!(fire_w14_rocm_manual_seed_all(84), 0);

    // ROCTX & RCCL probe
    // SAFETY: Valid CString.
    let rdepth = unsafe { fire_w14_rocm_roctx_range_push(range_msg.as_ptr()) };
    assert!(rdepth >= 0);
    // SAFETY: Valid CString.
    assert_eq!(unsafe { fire_w14_rocm_roctx_mark(range_msg.as_ptr()) }, 0);
    assert_eq!(fire_w14_rocm_roctx_range_pop(), rdepth);
    let rccl_info: Value =
        serde_json::from_str(&take_cstr(fire_w14_rocm_rccl_info_json())).expect("rccl json");
    assert!(rccl_info["available"].is_boolean());
}

#[test]
fn wave14_edge_cases_null_ptrs_mixed_precision_fsdp2_and_live_zb_trace_parity() {
    // Default InMemoryStore constructor + null-pointer / invalid-handle rejections.
    let s = fire_w14_store_in_memory_new();
    assert_ne!(s, 0);
    // SAFETY: Testing runtime rejection of null pointers before any dereference.
    unsafe {
        assert_eq!(fire_w14_store_set(s, ptr::null(), ptr::null(), 0), -1);
        assert_eq!(fire_w14_store_get(s, ptr::null()), 0);
        assert_eq!(fire_w14_store_add(s, ptr::null(), 1), i64::MIN);
        assert_eq!(fire_w14_store_check(s, ptr::null()), -1);
        assert_eq!(fire_w14_store_wait(s, ptr::null(), 10), -1);
        assert_eq!(fire_w14_store_delete_key(s, ptr::null()), -1);
        assert_eq!(fire_w14_store_file_new(ptr::null(), -1), 0);
        assert_eq!(fire_w14_store_file_new(cstr("x").as_ptr(), -2), 0);
        assert_eq!(fire_w14_store_prefix_new(ptr::null(), s), 0);
        assert_eq!(fire_w14_cuda_nvtx_range_push(ptr::null()), -1);
        assert_eq!(fire_w14_cuda_nvtx_mark(ptr::null()), -1);
        assert_eq!(fire_w14_rocm_roctx_range_push(ptr::null()), -1);
        assert_eq!(fire_w14_rocm_roctx_mark(ptr::null()), -1);
        assert_eq!(fire_w14_cuda_set_rng_state(0, ptr::null(), 4), -1);
        assert_eq!(fire_w14_rocm_set_rng_state(0, ptr::null(), 4), -1);
    }
    assert_eq!(fire_w14_store_free(s), 0);
    assert_eq!(fire_w14_store_free(0), 0);
    assert_eq!(fire_w14_fsdp2_free(0), 0);
    assert!(fire_w14_pp_schedule_plan_json(99, 2, 2, 4).is_null());
    assert!(fire_w14_pp_schedule_plan_json(1, 0, 2, 4).is_null());
    assert!(fire_w14_pp_schedule_plan_json(1, 2, 0, 4).is_null());
    assert!(fire_w14_pp_schedule_plan_json(1, 2, 2, 0).is_null());

    // Single-rank FSDP2 with BF16 mixed-precision unshard cast & F32 grad shard reduce-scatter.
    let mut pg1 = [0u64; 1];
    // SAFETY: `pg1` is writable for 1 `u64`.
    assert_eq!(unsafe { fire_dist_init_inproc(1, pg1.as_mut_ptr()) }, 0);
    let p = make_f32(&[1.0, 2.0, 3.0, 4.0], &[4]);
    // SAFETY: `&p` is readable for 1 handle; dtype 2 = BF16.
    let fsdp_bf16 = unsafe { fire_w14_fsdp2_new(pg1[0], &p, 1, 0, 0, 2) };
    assert_ne!(fsdp_bf16, 0, "bf16 fsdp2 failed: {}", last_err());
    let mut unsh = [0u64; 1];
    // SAFETY: `unsh` is writable for 1 handle.
    assert_eq!(
        unsafe { fire_w14_fsdp2_unshard_all(fsdp_bf16, unsh.as_mut_ptr(), 1) },
        1
    );
    assert_eq!(get_tensor(unsh[0]).expect("unsh").dtype(), DType::BF16);
    // Pass BF16 gradient and verify reduced local shard is F32.
    let g_bf16 = insert_tensor(
        Tensor::from_f32(&[0.5, 1.5, 2.5, 3.5], &[4], Device::Cpu)
            .expect("f32")
            .to_dtype(DType::BF16)
            .expect("bf16"),
    )
    .expect("insert");
    let mut out_g = [0u64; 1];
    // SAFETY: Valid 1-element pointers.
    assert_eq!(
        unsafe { fire_w14_fsdp2_reduce_scatter_grads(fsdp_bf16, &g_bf16, 1, out_g.as_mut_ptr()) },
        0
    );
    assert_eq!(get_tensor(out_g[0]).expect("og").dtype(), DType::F32);
    assert_eq!(fire_w14_fsdp2_free(fsdp_bf16), 0);
    assert_eq!(fire_dist_group_free(pg1[0]), 0);
    for h in [p, unsh[0], g_bf16, out_g[0]] {
        let _ = remove_tensor(h);
    }

    // Verify `fire_w14_pp_schedule_plan_json(1, 2, 2, 4)` matches a real live
    // `ScheduleInterleavedZeroBubble::step` event trace on both ranks.
    let plan_val: Value =
        serde_json::from_str(&take_cstr(fire_w14_pp_schedule_plan_json(1, 2, 2, 4)))
            .expect("plan json");
    let groups = fire_distributed::ProcessGroup::init_inproc(2).expect("inproc");
    let live_traces: Vec<ZeroBubbleScheduleTrace> = groups
        .into_iter()
        .map(|pg| {
            thread::spawn(move || {
                let s0 = fire_nn::Linear::new(2, 2, false, 11, Device::Cpu).expect("lin0");
                let s1 = fire_nn::Linear::new(2, 2, false, 12, Device::Cpu).expect("lin1");
                let istage =
                    fire_distributed::InterleavedStage::new(vec![s0, s1], pg).expect("istage");
                let mbs: Vec<Tensor> = (0..4)
                    .map(|_| Tensor::ones(&[1, 2], DType::F32, Device::Cpu).expect("ones"))
                    .collect();
                let inps = istage.has_first_stage().then_some(mbs.as_slice());
                let tgts = istage.has_last_stage().then_some(mbs.as_slice());
                let act_shapes: [&[usize]; 1] = [&[1, 2]];
                let out = ScheduleInterleavedZeroBubble::new(4)
                    .expect("sched")
                    .step(
                        &istage,
                        inps,
                        tgts,
                        &act_shapes,
                        DType::F32,
                        Device::Cpu,
                        |p, t| {
                            let d = p.sub(t)?;
                            d.mul(&d)?.mean_dims(&[], false)
                        },
                    )
                    .expect("zb step");
                out.trace
            })
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|h| h.join().expect("zb thread"))
        .collect();

    for (rank, live_trace) in live_traces.iter().enumerate() {
        let planned_events = plan_val["ranks"][rank]["events"]
            .as_array()
            .expect("events");
        assert_eq!(planned_events.len(), live_trace.events().len());
        for (pe, le) in planned_events.iter().zip(live_trace.events()) {
            let (op, mb, stage) = match *le {
                ZeroBubbleEvent::Forward { mb, stage } => ("F", mb, stage),
                ZeroBubbleEvent::BackwardInput { mb, stage } => ("B", mb, stage),
                ZeroBubbleEvent::BackwardWeight { mb, stage } => ("W", mb, stage),
            };
            assert_eq!(pe["op"].as_str(), Some(op));
            assert_eq!(pe["mb"].as_u64(), Some(mb as u64));
            assert_eq!(pe["stage"].as_u64(), Some(stage as u64));
        }
    }
}
