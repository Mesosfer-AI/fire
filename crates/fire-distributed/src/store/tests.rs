use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};

use fire_types::FireError;

use super::{DistStore, FileStore, InMemoryStore, PrefixStore, TCPStore};

static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(1);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("fire_dist_store_{label}_{pid}_{id}"));
        let _ = fs::remove_dir_all(&dir);
        Self(dir)
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn in_memory_store_basic_blocking_and_prefix() {
    let store = Arc::new(InMemoryStore::with_timeout_ms(2_000));
    assert_eq!(store.num_keys().unwrap(), 0);
    assert_eq!(store.try_get("missing").unwrap(), None);
    assert!(!store.check(&["a"]).unwrap());
    assert!(store.check(&[]).unwrap());

    // Atomic add from absent key + negative decrement + invalid non-integer error.
    assert_eq!(store.add("counter", 10).unwrap(), 10);
    assert_eq!(store.get("counter").unwrap(), b"10");
    assert_eq!(store.add("counter", -3).unwrap(), 7);
    store.set("not_int", b"hello").unwrap();
    assert!(matches!(
        store.add("not_int", 1),
        Err(FireError::InvalidArgument(_))
    ));
    assert_eq!(store.get("not_int").unwrap(), b"hello");

    // Blocking get + wait across threads.
    let s_writer = Arc::clone(&store);
    let writer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        s_writer.set("delayed_a", b"alpha").unwrap();
        thread::sleep(Duration::from_millis(20));
        s_writer.set("delayed_b", b"").unwrap();
    });
    assert_eq!(store.get("delayed_a").unwrap(), b"alpha");
    store.wait(&["delayed_a", "delayed_b"], 2_000).unwrap();
    assert_eq!(store.get("delayed_b").unwrap(), b"");
    writer.join().unwrap();

    // Timeout returns BackendError.
    let short = InMemoryStore::with_timeout_ms(40);
    assert!(matches!(
        short.get("never_arrives"),
        Err(FireError::BackendError(_))
    ));
    assert!(matches!(
        short.wait(&["never_arrives"], 40),
        Err(FireError::BackendError(_))
    ));

    // PrefixStore isolation and key forwarding.
    let pfx = PrefixStore::new("worker0", store.clone());
    pfx.set("rank", b"0").unwrap();
    assert_eq!(store.get("worker0/rank").unwrap(), b"0");
    assert_eq!(pfx.add("rank", 5).unwrap(), 5);
    assert_eq!(pfx.get("rank").unwrap(), b"5");
    assert!(pfx.check(&["rank"]).unwrap());
    assert!(pfx.delete_key("rank").unwrap());
    assert!(!pfx.delete_key("rank").unwrap());
}

#[test]
fn file_store_concurrent_threads_special_keys_and_prefix() {
    let tmp = TempDirGuard::new("filestore");
    let base_path = tmp.0.clone();

    // Simulate multiple processes by creating independent `FileStore` handles to the same dir.
    let fs_main = Arc::new(FileStore::with_timeout_ms(&base_path, 3_000).unwrap());
    assert_eq!(fs_main.num_keys().unwrap(), 0);

    // Special keys: empty key, slash/colon/unicode, and very long key (> 80 bytes).
    let long_key = "long_key_".repeat(20);
    fs_main.set("", b"empty_key_val").unwrap();
    fs_main.set("a/b:c*d?e", b"special").unwrap();
    fs_main.set(&long_key, b"long_val").unwrap();
    assert_eq!(fs_main.get("").unwrap(), b"empty_key_val");
    assert_eq!(fs_main.get("a/b:c*d?e").unwrap(), b"special");
    assert_eq!(fs_main.get(&long_key).unwrap(), b"long_val");
    assert_eq!(fs_main.num_keys().unwrap(), 3);

    // 4 concurrent workers with separate FileStore instances performing atomic `add` & blocking `get`.
    let start = Arc::new(Barrier::new(4));
    let mut handles = Vec::new();
    for tid in 0..4usize {
        let dir = base_path.clone();
        let bar = Arc::clone(&start);
        handles.push(thread::spawn(move || {
            let store = FileStore::with_timeout_ms(&dir, 5_000).unwrap();
            bar.wait();
            for _ in 0..15 {
                let _ = store.add("shared_counter", 1).unwrap();
            }
            store
                .set(&format!("ready_{tid}"), format!("ok_{tid}").as_bytes())
                .unwrap();
            store
                .wait(&["ready_0", "ready_1", "ready_2", "ready_3"], 5_000)
                .unwrap();
            store.get("final_go").unwrap()
        }));
    }

    // Wait until all 4 workers published their ready keys, then release them.
    fs_main
        .wait(&["ready_0", "ready_1", "ready_2", "ready_3"], 5_000)
        .unwrap();
    fs_main.set("final_go", b"released").unwrap();

    for h in handles {
        assert_eq!(h.join().unwrap(), b"released");
    }
    assert_eq!(fs_main.get("shared_counter").unwrap(), b"60");
    assert!(fs_main.delete_key("final_go").unwrap());
    assert!(!fs_main.delete_key("final_go").unwrap());

    // Timeout check on missing key.
    let fast_fs = FileStore::with_timeout_ms(&base_path, 40).unwrap();
    assert!(matches!(
        fast_fs.get("does_not_exist"),
        Err(FireError::BackendError(_))
    ));

    // PrefixStore wrapping FileStore.
    let pfx = PrefixStore::new("exp1", fs_main.clone());
    pfx.set("ckpt", b"step_100").unwrap();
    assert_eq!(fs_main.get("exp1/ckpt").unwrap(), b"step_100");
    assert!(pfx.delete_key("ckpt").unwrap());
}

#[test]
fn tcp_store_master_and_four_concurrent_clients_blocking_add_delete_prefix() {
    let master = Arc::new(TCPStore::new("127.0.0.1", 0, Some(4), true, 5_000).unwrap());
    let port = master.port();
    assert!(port > 0);
    assert!(master.is_master());
    assert_eq!(master.world_size(), Some(4));

    let start = Arc::new(Barrier::new(4));
    let mut workers = Vec::with_capacity(4);
    for rank in 0..4usize {
        let bar = Arc::clone(&start);
        workers.push(thread::spawn(move || {
            let client = Arc::new(TCPStore::new("127.0.0.1", port, Some(4), false, 5_000).unwrap());
            assert!(!client.is_master());
            assert_eq!(client.port(), port);
            bar.wait();

            // Concurrent atomic increments across 4 TCP clients.
            for _ in 0..25 {
                let _ = client.add("global_steps", 1).unwrap();
            }

            // Publish per-rank payload and empty payload.
            client
                .set(
                    &format!("rank_{rank}"),
                    format!("payload_{rank}").as_bytes(),
                )
                .unwrap();
            if rank == 0 {
                client.set("empty_blob", b"").unwrap();
            }

            // Blocking wait for all ranks.
            client
                .wait(
                    &["rank_0", "rank_1", "rank_2", "rank_3", "empty_blob"],
                    5_000,
                )
                .unwrap();
            assert!(client.check(&["rank_0", "rank_3"]).unwrap());
            assert_eq!(client.get("empty_blob").unwrap(), b"");

            // Blocking get waiting for master release key.
            let release = client.get("master_release").unwrap();
            assert_eq!(release, b"go_all");

            // PrefixStore over TCPStore client.
            let pfx = PrefixStore::new(format!("ns_{rank}"), client.clone());
            pfx.set("val", &[rank as u8, 0xAB, 0xCD]).unwrap();
            assert_eq!(pfx.get("val").unwrap(), vec![rank as u8, 0xAB, 0xCD]);
            assert_eq!(pfx.add("cnt", 3).unwrap(), 3);
            assert_eq!(pfx.add("cnt", 4).unwrap(), 7);
            assert!(pfx.delete_key("cnt").unwrap());
            assert!(!pfx.delete_key("cnt").unwrap());

            // Verify timeout returns BackendError cleanly.
            assert!(matches!(
                client.wait(&["never_created_key"], 40),
                Err(FireError::BackendError(_))
            ));

            // Verify non-integer `add` returns InvalidArgument without corrupting value.
            if rank == 1 {
                assert!(matches!(
                    client.add("rank_0", 1),
                    Err(FireError::InvalidArgument(_))
                ));
                assert_eq!(
                    client.try_get("rank_0").unwrap(),
                    Some(b"payload_0".to_vec())
                );
            }
        }));
    }

    // Master waits for all 4 ranks to publish their keys, then releases them.
    master
        .wait(
            &["rank_0", "rank_1", "rank_2", "rank_3", "empty_blob"],
            5_000,
        )
        .unwrap();
    master.set("master_release", b"go_all").unwrap();

    for w in workers {
        w.join().unwrap();
    }

    assert_eq!(master.get("global_steps").unwrap(), b"100");
    // Keys present: global_steps, rank_0..3, empty_blob, master_release, ns_0..3/val => 11.
    assert_eq!(master.num_keys().unwrap(), 11);
    assert!(master.delete_key("master_release").unwrap());
    assert_eq!(master.num_keys().unwrap(), 10);

    // Verify dropping master shuts down listener & worker threads promptly without hanging.
    let t0 = Instant::now();
    drop(master);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "TCPStore master Drop took too long: {:?}",
        t0.elapsed()
    );
}

#[test]
fn tcp_store_same_client_concurrent_blocking_get_and_set_no_deadlock() {
    let master = TCPStore::new("127.0.0.1", 0, Some(1), true, 3_000).unwrap();
    let port = master.port();
    let shared_client = Arc::new(TCPStore::new("127.0.0.1", port, Some(1), false, 3_000).unwrap());

    let reader_client = Arc::clone(&shared_client);
    let reader = thread::spawn(move || reader_client.get("wakeup_key").unwrap());

    thread::sleep(Duration::from_millis(40));
    shared_client.set("wakeup_key", b"awake").unwrap();
    assert_eq!(reader.join().unwrap(), b"awake");
}

#[test]
fn tcp_store_shutdown_wakes_blocked_client_and_large_binary_payload() {
    let master = TCPStore::new("localhost", 0, None, true, 5_000).unwrap();
    let port = master.port();
    let client = Arc::new(TCPStore::new("localhost", port, None, false, 5_000).unwrap());

    // 128 KiB binary payload roundtrip covering multi-segment TCP framing.
    let large: Vec<u8> = (0..(128 * 1024)).map(|i| (i % 251) as u8).collect();
    client.set("large_blob", &large).unwrap();
    assert_eq!(master.get("large_blob").unwrap(), large);
    assert_eq!(client.get("large_blob").unwrap(), large);

    // Validation errors.
    assert!(matches!(
        TCPStore::new("", port, None, false, 100),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        TCPStore::new("127.0.0.1", 0, None, false, 100),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        TCPStore::new("127.0.0.1", 0, Some(0), true, 100),
        Err(FireError::InvalidArgument(_))
    ));

    // Spawn a client blocked in `get` and drop master: both must finish promptly.
    let blocked_client = Arc::clone(&client);
    let waiter = thread::spawn(move || blocked_client.get("never_written_before_shutdown"));
    thread::sleep(Duration::from_millis(40));

    let t0 = Instant::now();
    drop(master);
    let res = waiter.join().unwrap();
    assert!(matches!(res, Err(FireError::BackendError(_))));
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "TCPStore shutdown with blocked client took {:?}",
        t0.elapsed()
    );
}

#[test]
fn u64_max_timeout_does_not_panic_across_all_stores() {
    // 1. InMemoryStore with u64::MAX timeout.
    let mem = Arc::new(InMemoryStore::with_timeout_ms(u64::MAX));
    let mem_w = Arc::clone(&mem);
    let jh = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        mem_w.set("k_mem", b"v_mem").unwrap();
    });
    assert_eq!(mem.get("k_mem").unwrap(), b"v_mem");
    mem.wait(&["k_mem"], u64::MAX).unwrap();
    jh.join().unwrap();

    // 2. FileStore with u64::MAX timeout.
    let tmp = TempDirGuard::new("u64_max");
    let fs_store = Arc::new(FileStore::with_timeout_ms(&tmp.0, u64::MAX).unwrap());
    let fs_w = Arc::clone(&fs_store);
    let jh = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        fs_w.set("k_file", b"v_file").unwrap();
    });
    assert_eq!(fs_store.get("k_file").unwrap(), b"v_file");
    fs_store.wait(&["k_file"], u64::MAX).unwrap();
    jh.join().unwrap();

    // 3. TCPStore master & client with u64::MAX timeout, plus clean shutdown waking blocked client.
    let master = Arc::new(TCPStore::new("127.0.0.1", 0, None, true, u64::MAX).unwrap());
    let port = master.port();
    let client = Arc::new(TCPStore::new("127.0.0.1", port, None, false, u64::MAX).unwrap());
    let master_w = Arc::clone(&master);
    let jh = thread::spawn(move || {
        thread::sleep(Duration::from_millis(20));
        master_w.set("k_tcp", b"v_tcp").unwrap();
    });
    assert_eq!(client.get("k_tcp").unwrap(), b"v_tcp");
    client.wait(&["k_tcp"], u64::MAX).unwrap();
    jh.join().unwrap();

    let blocked = Arc::clone(&client);
    let waiter = thread::spawn(move || blocked.get("never_arrives_u64_max"));
    thread::sleep(Duration::from_millis(30));
    let t0 = Instant::now();
    drop(master);
    assert!(matches!(
        waiter.join().unwrap(),
        Err(FireError::BackendError(_))
    ));
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "TCPStore u64::MAX shutdown took {:?}",
        t0.elapsed()
    );
}

#[test]
fn prefix_store_num_keys_isolation_normalization_and_nesting_all_backends() {
    let tmp = TempDirGuard::new("prefix_isolation");
    let mem: Arc<dyn DistStore> = Arc::new(InMemoryStore::with_timeout_ms(2_000));
    let fstore: Arc<dyn DistStore> = Arc::new(FileStore::with_timeout_ms(&tmp.0, 2_000).unwrap());
    let tcp_master = Arc::new(TCPStore::new("127.0.0.1", 0, None, true, 2_000).unwrap());
    let tcp_client: Arc<dyn DistStore> =
        Arc::new(TCPStore::new("127.0.0.1", tcp_master.port(), None, false, 2_000).unwrap());

    let backends: Vec<(&str, Arc<dyn DistStore>)> = vec![
        ("InMemoryStore", mem),
        ("FileStore", fstore),
        ("TCPStoreClient", tcp_client),
    ];

    for (label, backing) in backends {
        // Root key outside any prefix.
        backing.set("root_key", b"r").unwrap();

        // Trailing slashes trimmed; no double "//".
        let pfx_a = PrefixStore::new("ns_a///", Arc::clone(&backing));
        assert_eq!(pfx_a.prefix(), "ns_a", "{label}");
        let pfx_a_extra = PrefixStore::new("ns_a_extra", Arc::clone(&backing));
        let pfx_b = PrefixStore::new("ns_b/", Arc::clone(&backing));

        // Mix of short keys (<= 32 B) and long hashed keys (> 32 B for FileStore `h_` format).
        let long_key = "very_long_key_exceeding_thirty_two_bytes_cutoff_12345";
        pfx_a.set("short", b"1").unwrap();
        pfx_a.set(long_key, b"2").unwrap();
        pfx_a_extra.set("sibling", b"3").unwrap();
        pfx_b.set("only_b", b"4").unwrap();

        // Verify canonical key paths (no "//").
        assert_eq!(backing.get("ns_a/short").unwrap(), b"1", "{label}");
        assert_eq!(
            backing.get(&format!("ns_a/{long_key}")).unwrap(),
            b"2",
            "{label}"
        );

        // Each PrefixStore counts ONLY keys under its own namespace!
        assert_eq!(pfx_a.num_keys().unwrap(), 2, "{label} ns_a");
        assert_eq!(pfx_a_extra.num_keys().unwrap(), 1, "{label} ns_a_extra");
        assert_eq!(pfx_b.num_keys().unwrap(), 1, "{label} ns_b");
        assert_eq!(backing.num_keys().unwrap(), 5, "{label} total");

        // Nested PrefixStore chaining: outer/inner/*
        let outer = Arc::new(PrefixStore::new("outer/", Arc::clone(&backing)));
        let inner = PrefixStore::new("inner//", outer.clone());
        let inner2 = PrefixStore::new("inner_other", outer.clone());
        outer.set("top", b"t").unwrap();
        inner.set("leaf_short", b"ls").unwrap();
        inner.set(long_key, b"ll").unwrap();
        inner2.set("other", b"o").unwrap();

        assert_eq!(
            backing.get("outer/inner/leaf_short").unwrap(),
            b"ls",
            "{label}"
        );
        assert_eq!(inner.num_keys().unwrap(), 2, "{label} nested inner");
        assert_eq!(inner2.num_keys().unwrap(), 1, "{label} nested inner2");
        assert_eq!(outer.num_keys().unwrap(), 4, "{label} nested outer");

        // Empty prefix (and slash-only prefix) passes key through unchanged (no leading '/').
        let empty_pfx = PrefixStore::new("", Arc::clone(&backing));
        let slash_pfx = PrefixStore::new("///", Arc::clone(&backing));
        assert_eq!(empty_pfx.prefix(), "", "{label}");
        assert_eq!(slash_pfx.prefix(), "", "{label}");
        empty_pfx.set("direct_key", b"dk").unwrap();
        assert_eq!(backing.get("direct_key").unwrap(), b"dk", "{label}");
        assert_eq!(slash_pfx.get("direct_key").unwrap(), b"dk", "{label}");
        assert_eq!(
            empty_pfx.num_keys().unwrap(),
            backing.num_keys().unwrap(),
            "{label} empty prefix num_keys"
        );
    }
    drop(tcp_master);
}

#[test]
fn tcp_store_stalled_half_frame_shutdown_value_cap_trailing_bytes_and_filestore_lock_timeout() {
    use super::tcp_store::{
        read_rpc_frame, write_rpc_frame, MAX_STORE_VALUE_BYTES, OP_NUM_KEYS, STATUS_INVALID_ARG,
    };
    use std::io::Write;
    use std::net::TcpStream;

    // 1. Stalled client sending only 1 byte of a frame must NOT hang `TCPStore::drop()`.
    let master = TCPStore::new("127.0.0.1", 0, None, true, 5_000).unwrap();
    let port = master.port();
    let mut raw_stalled = TcpStream::connect(("127.0.0.1", port)).unwrap();
    raw_stalled.write_all(&[OP_NUM_KEYS]).unwrap();
    raw_stalled.flush().unwrap();

    // 2. Trailing payload bytes on an RPC request must return `STATUS_INVALID_ARG`.
    let mut raw_bad = TcpStream::connect(("127.0.0.1", port)).unwrap();
    write_rpc_frame(&mut raw_bad, OP_NUM_KEYS, &[0xDE, 0xAD]).unwrap();
    let (status, _msg) = read_rpc_frame(&mut raw_bad).unwrap();
    assert_eq!(status, STATUS_INVALID_ARG);
    drop(raw_bad);

    // 3. Oversized value (`MAX_STORE_VALUE_BYTES + 1`) rejected on both master and client.
    let client = TCPStore::new("127.0.0.1", port, None, false, 5_000).unwrap();
    let too_big = vec![0u8; MAX_STORE_VALUE_BYTES + 1];
    assert!(matches!(
        master.set("oversized_m", &too_big),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        client.set("oversized_c", &too_big),
        Err(FireError::InvalidArgument(_))
    ));
    drop(client);

    let t0 = Instant::now();
    drop(master);
    assert!(
        t0.elapsed() < Duration::from_secs(2),
        "TCPStore::drop hung on stalled half-frame client: {:?}",
        t0.elapsed()
    );
    drop(raw_stalled);

    // 4. FileStore short timeout must not be clamped to >= 1000ms when lock is held.
    let tmp = TempDirGuard::new("lock_deadline");
    let fs_store = FileStore::with_timeout_ms(&tmp.0, 50).unwrap();
    fs_store.set("contended", b"val").unwrap();
    let (_, lock_path) = fs_store.key_paths("contended");
    fs::write(&lock_path, b"").unwrap();
    let t_lock = Instant::now();
    let err = fs_store
        .get("contended")
        .expect_err("held lock must time out");
    let lock_elapsed = t_lock.elapsed();
    let _ = fs::remove_file(&lock_path);
    assert!(matches!(err, FireError::BackendError(_)));
    assert!(
        lock_elapsed < Duration::from_millis(500),
        "FileStore::get lock wait ignored short 50ms timeout: {lock_elapsed:?}"
    );
}

#[test]
fn tcp_store_u64_max_blocked_pooled_client_exits_promptly_on_shutdown_and_eof() {
    use super::tcp_store::{read_rpc_frame, write_rpc_frame, OP_GET, OP_NUM_KEYS, STATUS_OK};
    use std::net::TcpListener;

    // 1. Pooled clients with `timeout_ms = u64::MAX` blocked in `get` and `wait` must receive
    //    the server's clean `STATUS_TIMEOUT` shutdown reply promptly when master drops, and
    //    subsequent RPCs on the closed/stale pooled socket must also fail fast (never hang).
    let master = TCPStore::new("127.0.0.1", 0, None, true, u64::MAX).unwrap();
    let port = master.port();
    let client_get = Arc::new(TCPStore::new("127.0.0.1", port, None, false, u64::MAX).unwrap());
    let client_wait = Arc::new(TCPStore::new("127.0.0.1", port, None, false, u64::MAX).unwrap());

    // Warm up both client pools so the blocking calls reuse pooled connections (`reused = true`).
    client_get.set("warmup", b"ready").unwrap();
    assert_eq!(client_get.get("warmup").unwrap(), b"ready");
    assert_eq!(client_wait.get("warmup").unwrap(), b"ready");

    let c_get = Arc::clone(&client_get);
    let h_get = thread::spawn(move || c_get.get("never_written_get"));
    let c_wait = Arc::clone(&client_wait);
    let h_wait = thread::spawn(move || c_wait.wait(&["never_written_wait"], u64::MAX));
    thread::sleep(Duration::from_millis(40));

    let t0 = Instant::now();
    drop(master);
    let res_get = h_get.join().unwrap();
    let res_wait = h_wait.join().unwrap();
    let elapsed = t0.elapsed();

    assert!(
        matches!(res_get, Err(FireError::BackendError(ref m)) if m.contains("shut down")),
        "expected clean server shutdown error on blocked get, got {res_get:?}"
    );
    assert!(
        matches!(res_wait, Err(FireError::BackendError(ref m)) if m.contains("shut down")),
        "expected clean server shutdown error on blocked wait, got {res_wait:?}"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "TCPStore u64::MAX shutdown with blocked pooled clients took {elapsed:?}"
    );

    // Stale-pooled non-blocking op (`try_get`) and subsequent empty-pool op after server drop
    // must both fail within bounded reconnect time even with `timeout_ms = u64::MAX`.
    let t_post = Instant::now();
    assert!(matches!(
        client_get.try_get("warmup"),
        Err(FireError::BackendError(_))
    ));
    assert!(
        t_post.elapsed() < Duration::from_secs(2),
        "stale pooled u64::MAX try_get hung after shutdown: {:?}",
        t_post.elapsed()
    );
    let t_empty = Instant::now();
    assert!(matches!(
        client_get.try_get("warmup"),
        Err(FireError::BackendError(_))
    ));
    assert!(
        t_empty.elapsed() < Duration::from_secs(3),
        "empty-pool u64::MAX try_get hung after shutdown: {:?}",
        t_empty.elapsed()
    );

    // 2. Abrupt EOF after `wrote_request == true` on a pooled `OP_GET` with `timeout_ms = u64::MAX`
    //    and an already-closed listener must NOT auto-reconnect or hang on ConnectionRefused.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mock_port = listener.local_addr().unwrap().port();
    let mock_srv = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let (op, _) = read_rpc_frame(&mut stream).unwrap();
        assert_eq!(op, OP_NUM_KEYS);
        write_rpc_frame(&mut stream, STATUS_OK, &0u64.to_le_bytes()).unwrap();
        // Close listener BEFORE closing the client stream so any reconnect gets ConnectionRefused.
        drop(listener);
        let (op2, _) = read_rpc_frame(&mut stream).unwrap();
        assert_eq!(op2, OP_GET);
        // Drop without sending any response frame -> forces UnexpectedEof on client `OP_GET`.
        drop(stream);
    });

    let eof_client = TCPStore::new("127.0.0.1", mock_port, None, false, u64::MAX).unwrap();
    assert_eq!(eof_client.num_keys().unwrap(), 0); // returns socket to pool
    let t_eof = Instant::now();
    let eof_res = eof_client.get("abrupt_eof_key");
    let eof_elapsed = t_eof.elapsed();
    mock_srv.join().unwrap();
    assert!(matches!(eof_res, Err(FireError::BackendError(_))));
    assert!(
        eof_elapsed < Duration::from_secs(2),
        "u64::MAX pooled OP_GET hung on abrupt server EOF: {eof_elapsed:?}"
    );
}

#[test]
fn tcp_store_backend_err_does_not_repool_closed_socket() {
    use super::tcp_store::{
        read_rpc_frame, write_rpc_frame, TcpStoreRole, OP_NUM_KEYS, STATUS_BACKEND_ERR, STATUS_OK,
    };
    use std::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let srv = thread::spawn(move || {
        // Connection 1: reject with STATUS_BACKEND_ERR and close socket (like excess conn cap).
        let (mut s1, _) = listener.accept().unwrap();
        let (op1, _) = read_rpc_frame(&mut s1).unwrap();
        assert_eq!(op1, OP_NUM_KEYS);
        write_rpc_frame(&mut s1, STATUS_BACKEND_ERR, b"simulated backend rejection").unwrap();
        drop(s1);

        // Connection 2: client must open a fresh socket rather than reusing rejected s1.
        let (mut s2, _) = listener.accept().unwrap();
        let (op2, _) = read_rpc_frame(&mut s2).unwrap();
        assert_eq!(op2, OP_NUM_KEYS);
        write_rpc_frame(&mut s2, STATUS_OK, &7u64.to_le_bytes()).unwrap();
    });

    let client = TCPStore::new("127.0.0.1", port, None, false, 2_000).unwrap();
    let err = client
        .num_keys()
        .expect_err("STATUS_BACKEND_ERR must surface as error");
    assert!(
        matches!(err, FireError::BackendError(ref m) if m.contains("simulated backend rejection")),
        "unexpected error: {err:?}"
    );

    // Verify the rejected/closed socket was NOT pushed back into the client pool.
    let TcpStoreRole::Client { pool, .. } = &client.role else {
        panic!("expected client role");
    };
    assert!(
        pool.lock().unwrap().is_empty(),
        "socket closed after STATUS_BACKEND_ERR must not be re-pooled"
    );

    assert_eq!(client.num_keys().unwrap(), 7);
    srv.join().unwrap();
}
