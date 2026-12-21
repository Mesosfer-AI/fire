use super::super::*;
use super::core_launch_tests::{
    ctx_mock_nvrtc_compile, ctx_mock_nvrtc_create, ctx_mock_nvrtc_destroy, ctx_mock_nvrtc_log,
    ctx_mock_nvrtc_log_size, ctx_mock_nvrtc_ptx, ctx_mock_nvrtc_ptx_size,
};
use crate::cuda::driver::CublasStatus;
use fire_types::DType;
use std::sync::atomic::{AtomicUsize, Ordering};

fn encode_elems(vals: &[f32], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        match dtype {
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
            DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes()),
            other => panic!("unsupported test dtype {other}"),
        }
    }
    out
}

fn decode_elems(bytes: &[u8], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        DType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| DType::f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        DType::BF16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| DType::bf16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        other => panic!("unsupported test dtype {other}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn ref_gemm_row_major(a: &[f32], b: &[f32], c_init: &[f32], p: CublasGemmParams) -> Vec<f32> {
    let mut out = c_init.to_vec();
    let sa = p.stride_a as usize;
    let sb = p.stride_b as usize;
    let sc = p.stride_c as usize;
    for bi in 0..p.batch_count {
        for r in 0..p.m {
            for col in 0..p.n {
                let mut acc = 0.0f32;
                for kk in 0..p.k {
                    let av = if p.trans_a {
                        a[p.a_offset + bi * sa + kk * p.lda + r]
                    } else {
                        a[p.a_offset + bi * sa + r * p.lda + kk]
                    };
                    let bv = if p.trans_b {
                        b[p.b_offset + bi * sb + col * p.ldb + kk]
                    } else {
                        b[p.b_offset + bi * sb + kk * p.ldb + col]
                    };
                    acc += av * bv;
                }
                let c_idx = p.c_offset + bi * sc + r * p.ldc + col;
                let val = if p.beta == 0.0 {
                    p.alpha * acc
                } else {
                    p.alpha * acc + p.beta * out[c_idx]
                };
                out[c_idx] = match p.dtype {
                    DType::F32 => val,
                    DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(val)),
                    DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(val)),
                    other => panic!("unsupported test dtype {other}"),
                };
            }
        }
    }
    out
}

#[test]
fn cublas_gemm_row_major_f32_2d_all_transposes_offsets_and_beta() {
    let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
    let m = 3;
    let n = 4;
    let k = 2;

    for (trans_a, trans_b) in [(false, false), (false, true), (true, false), (true, true)] {
        let lda = if trans_a { m + 1 } else { k + 1 };
        let ldb = if trans_b { k + 2 } else { n + 1 };
        let ldc = n + 2;
        let a_offset = 3;
        let b_offset = 2;
        let c_offset = 4;

        let a_rows = if trans_a { k } else { m };
        let b_rows = if trans_b { n } else { k };
        let a_host: Vec<f32> = (0..(a_offset + a_rows * lda + 2))
            .map(|i| ((i as f32) * 0.5) - 3.25)
            .collect();
        let b_host: Vec<f32> = (0..(b_offset + b_rows * ldb + 3))
            .map(|i| ((i as f32) * 0.25) - 1.5)
            .collect();
        let c_init: Vec<f32> = (0..(c_offset + m * ldc + 2))
            .map(|i| 100.0 + (i as f32) * 0.5)
            .collect();

        let params = CublasGemmParams {
            batch_count: 1,
            m,
            n,
            k,
            a_offset,
            b_offset,
            c_offset,
            trans_a,
            trans_b,
            lda,
            ldb,
            ldc,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            alpha: 1.5,
            beta: -0.5,
            dtype: DType::F32,
        };

        let a_buf = ctx
            .alloc_from_bytes(&encode_elems(&a_host, DType::F32))
            .expect("a");
        let b_buf = ctx
            .alloc_from_bytes(&encode_elems(&b_host, DType::F32))
            .expect("b");
        let mut c_buf = ctx
            .alloc_from_bytes(&encode_elems(&c_init, DType::F32))
            .expect("c");

        ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
            .expect("f32 2d gemm");

        let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), DType::F32);
        let expected = ref_gemm_row_major(&a_host, &b_host, &c_init, params);
        assert_eq!(got.len(), expected.len());
        for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!(
                (g - e).abs() < 1e-4,
                "F32 ({trans_a}, {trans_b}) mismatch at {idx}: got {g}, expected {e}"
            );
        }
    }
}

#[test]
fn cublas_gemm_row_major_f32_3d_strided_batched_and_broadcast_b() {
    let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
    let batch_count = 3;
    let m = 2;
    let n = 3;
    let k = 4;

    // 1) Broadcast B (stride_b = 0) with trans_b = true and non-zero offsets.
    let a_offset = 2;
    let b_offset = 1;
    let c_offset = 3;
    let stride_a = (m * k + 2) as i64;
    let stride_c = (m * n + 1) as i64;
    let a_host: Vec<f32> = (0..(a_offset + batch_count * (stride_a as usize)))
        .map(|i| ((i % 9) as f32) * 0.5 - 2.0)
        .collect();
    let b_host: Vec<f32> = (0..(b_offset + n * k + 2))
        .map(|i| ((i % 7) as f32) * 0.25 - 0.75)
        .collect();
    let c_init: Vec<f32> = (0..(c_offset + batch_count * (stride_c as usize)))
        .map(|i| 10.0 + (i as f32) * 0.25)
        .collect();

    let params = CublasGemmParams {
        batch_count,
        m,
        n,
        k,
        a_offset,
        b_offset,
        c_offset,
        trans_a: false,
        trans_b: true,
        lda: k,
        ldb: k,
        ldc: n,
        stride_a,
        stride_b: 0,
        stride_c,
        alpha: 2.0,
        beta: 0.5,
        dtype: DType::F32,
    };

    let a_buf = ctx
        .alloc_from_bytes(&encode_elems(&a_host, DType::F32))
        .expect("a");
    let b_buf = ctx
        .alloc_from_bytes(&encode_elems(&b_host, DType::F32))
        .expect("b");
    let mut c_buf = ctx
        .alloc_from_bytes(&encode_elems(&c_init, DType::F32))
        .expect("c");

    ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
        .expect("f32 3d broadcast b gemm");
    let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), DType::F32);
    let expected = ref_gemm_row_major(&a_host, &b_host, &c_init, params);
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() < 1e-4,
            "F32 3D broadcast B mismatch at {idx}: got {g}, expected {e}"
        );
    }

    // 2) Non-zero stride_b with trans_a = true, trans_b = true, beta = 0.0.
    let stride_a_t = (k * m) as i64;
    let stride_b_t = (n * k) as i64;
    let stride_c_t = (m * n) as i64;
    let a_t_host: Vec<f32> = (0..(batch_count * k * m))
        .map(|i| ((i % 5) as f32) - 1.5)
        .collect();
    let b_t_host: Vec<f32> = (0..(batch_count * n * k))
        .map(|i| ((i % 6) as f32) * 0.5 - 1.0)
        .collect();
    let c_t_init = vec![99.0f32; batch_count * m * n];
    let params_t = CublasGemmParams {
        batch_count,
        m,
        n,
        k,
        a_offset: 0,
        b_offset: 0,
        c_offset: 0,
        trans_a: true,
        trans_b: true,
        lda: m,
        ldb: k,
        ldc: n,
        stride_a: stride_a_t,
        stride_b: stride_b_t,
        stride_c: stride_c_t,
        alpha: 1.0,
        beta: 0.0,
        dtype: DType::F32,
    };
    let a_t_buf = ctx
        .alloc_from_bytes(&encode_elems(&a_t_host, DType::F32))
        .expect("a_t");
    let b_t_buf = ctx
        .alloc_from_bytes(&encode_elems(&b_t_host, DType::F32))
        .expect("b_t");
    let mut c_t_buf = ctx
        .alloc_from_bytes(&encode_elems(&c_t_init, DType::F32))
        .expect("c_t");
    ctx.cublas_gemm_row_major(&a_t_buf, &b_t_buf, &mut c_t_buf, params_t)
        .expect("f32 3d TT gemm");
    let got_t = decode_elems(&c_t_buf.read_to_host_bytes().expect("d2h"), DType::F32);
    let expected_t = ref_gemm_row_major(&a_t_host, &b_t_host, &c_t_init, params_t);
    for (idx, (&g, &e)) in got_t.iter().zip(expected_t.iter()).enumerate() {
        assert!(
            (g - e).abs() < 1e-4,
            "F32 3D TT mismatch at {idx}: got {g}, expected {e}"
        );
    }
}

#[test]
fn cublas_gemm_row_major_f16_and_bf16_2d_and_3d_nt_and_tn() {
    let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");

    for dtype in [DType::F16, DType::BF16] {
        for &(batch_count, trans_a, trans_b, stride_b_zero) in &[
            (1usize, false, true, false),
            (1usize, true, false, false),
            (3usize, false, true, true),
            (3usize, true, false, false),
        ] {
            let m = 2;
            let n = 3;
            let k = 4;
            let a_offset = 2;
            let b_offset = 1;
            let c_offset = 2;
            let lda = if trans_a { m } else { k };
            let ldb = if trans_b { k } else { n };
            let ldc = n;
            let stride_a = if batch_count > 1 { (m * k) as i64 } else { 0 };
            let stride_b = if batch_count > 1 && !stride_b_zero {
                (k * n) as i64
            } else {
                0
            };
            let stride_c = if batch_count > 1 { (m * n) as i64 } else { 0 };

            let a_raw: Vec<f32> = (0..(a_offset + batch_count * m * k))
                .map(|i| ((i % 7) as f32) * 0.5 - 1.5)
                .collect();
            let b_batches = if stride_b == 0 { 1 } else { batch_count };
            let b_raw: Vec<f32> = (0..(b_offset + b_batches * k * n))
                .map(|i| ((i % 5) as f32) * 0.5 - 1.0)
                .collect();
            let c_raw: Vec<f32> = (0..(c_offset + batch_count * m * n))
                .map(|i| ((i % 4) as f32) * 0.25 + 0.5)
                .collect();

            // Quantize inputs to target dtype so reference matches exact stored operands.
            let a_bytes = encode_elems(&a_raw, dtype);
            let b_bytes = encode_elems(&b_raw, dtype);
            let c_bytes = encode_elems(&c_raw, dtype);
            let a_q = decode_elems(&a_bytes, dtype);
            let b_q = decode_elems(&b_bytes, dtype);
            let c_q = decode_elems(&c_bytes, dtype);

            let params = CublasGemmParams {
                batch_count,
                m,
                n,
                k,
                a_offset,
                b_offset,
                c_offset,
                trans_a,
                trans_b,
                lda,
                ldb,
                ldc,
                stride_a,
                stride_b,
                stride_c,
                alpha: 1.0,
                beta: 0.5,
                dtype,
            };

            let a_buf = ctx.alloc_from_bytes(&a_bytes).expect("a");
            let b_buf = ctx.alloc_from_bytes(&b_bytes).expect("b");
            let mut c_buf = ctx.alloc_from_bytes(&c_bytes).expect("c");

            ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
                .expect("half/bf16 gemm_ex");

            let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), dtype);
            let expected = ref_gemm_row_major(&a_q, &b_q, &c_q, params);
            let tol = if dtype == DType::BF16 { 0.05 } else { 0.01 };
            for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (g - e).abs() <= tol,
                    "{dtype} batch={batch_count} ({trans_a},{trans_b}) mismatch at {idx}: got {g}, expected {e}"
                );
            }
        }
    }
}

#[test]
fn cublas_gemm_row_major_bf16_falls_back_on_device_when_gemm_ex_unsupported() {
    // Clone the real-math mock context's driver & NVRTC, but replace `cublas_gemm_ex` and
    // `cublas_gemm_strided_batched_ex` with stubs returning `CUBLAS_STATUS_NOT_SUPPORTED (15)`
    // to simulate `sm_75` (Tesla T4) lacking BF16 Tensor Cores.
    static EX_FAIL_CALLS: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn fail_gemm_ex(
        _h: CublasHandle,
        _ta: c_int,
        _tb: c_int,
        _m: c_int,
        _n: c_int,
        _k: c_int,
        _alpha: *const c_void,
        _a: *const c_void,
        _at: c_int,
        _lda: c_int,
        _b: *const c_void,
        _bt: c_int,
        _ldb: c_int,
        _beta: *const c_void,
        _c: *mut c_void,
        _ct: c_int,
        _ldc: c_int,
        _compute: c_int,
        _algo: c_int,
    ) -> CublasStatus {
        EX_FAIL_CALLS.fetch_add(1, Ordering::Relaxed);
        15
    }

    let base_ctx = ops_dispatch::new_mock_cuda_context(0).expect("base mock ctx");
    let base_syms = base_ctx
        .cublas
        .as_ref()
        .expect("cublas present")
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .lib
        .symbols;
    let fallback_cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_gemm_ex: Some(fail_gemm_ex),
        cublas_gemm_strided_batched_ex: None,
        ..base_syms
    });
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: ctx_mock_nvrtc_create,
        nvrtc_compile_program: ctx_mock_nvrtc_compile,
        nvrtc_get_ptx_size: ctx_mock_nvrtc_ptx_size,
        nvrtc_get_ptx: ctx_mock_nvrtc_ptx,
        nvrtc_get_program_log_size: ctx_mock_nvrtc_log_size,
        nvrtc_get_program_log: ctx_mock_nvrtc_log,
        nvrtc_destroy_program: ctx_mock_nvrtc_destroy,
    });
    let ctx = CudaContext::from_parts(
        0,
        Arc::clone(&base_ctx.handle.driver),
        Some(nvrtc),
        Some(fallback_cublas),
        None,
    )
    .expect("fallback ctx");

    let m = 2;
    let n = 3;
    let k = 4;
    let a_raw: Vec<f32> = (0..(2 + m * k)).map(|i| (i as f32) * 0.5 - 2.0).collect();
    let b_raw: Vec<f32> = (0..(1 + n * k)).map(|i| (i as f32) * 0.25 - 1.0).collect();
    let c_raw: Vec<f32> = (0..(2 + m * n)).map(|i| 5.0 + (i as f32) * 0.5).collect();

    let a_bytes = encode_elems(&a_raw, DType::BF16);
    let b_bytes = encode_elems(&b_raw, DType::BF16);
    let c_bytes = encode_elems(&c_raw, DType::BF16);
    let a_q = decode_elems(&a_bytes, DType::BF16);
    let b_q = decode_elems(&b_bytes, DType::BF16);
    let c_q = decode_elems(&c_bytes, DType::BF16);

    let params = CublasGemmParams {
        batch_count: 1,
        m,
        n,
        k,
        a_offset: 2,
        b_offset: 1,
        c_offset: 2,
        trans_a: false,
        trans_b: true,
        lda: k,
        ldb: k,
        ldc: n,
        stride_a: 0,
        stride_b: 0,
        stride_c: 0,
        alpha: 1.0,
        beta: 0.5,
        dtype: DType::BF16,
    };

    let a_buf = ctx.alloc_from_bytes(&a_bytes).expect("a");
    let b_buf = ctx.alloc_from_bytes(&b_bytes).expect("b");
    let mut c_buf = ctx.alloc_from_bytes(&c_bytes).expect("c");

    let before = EX_FAIL_CALLS.load(Ordering::Relaxed);
    ctx.cublas_gemm_row_major(&a_buf, &b_buf, &mut c_buf, params)
        .expect("on-device BF16->F32 fallback must succeed");
    assert_eq!(
        EX_FAIL_CALLS.load(Ordering::Relaxed),
        before + 4,
        "must try all 4 GemmEx compute/algo combinations before falling back on-device"
    );

    let got = decode_elems(&c_buf.read_to_host_bytes().expect("d2h"), DType::BF16);
    let expected = ref_gemm_row_major(&a_q, &b_q, &c_q, params);
    for (idx, (&g, &e)) in got.iter().zip(expected.iter()).enumerate() {
        assert!(
            (g - e).abs() <= 0.05,
            "BF16 on-device fallback mismatch at {idx}: got {g}, expected {e}"
        );
    }
}

#[test]
fn cublas_gemm_row_major_validation_and_k_zero_half_edge_cases() {
    let ctx = ops_dispatch::new_mock_cuda_context(0).expect("mock cuda ctx");
    let a = ctx.alloc_zeroed(64).expect("a");
    let b = ctx.alloc_zeroed(64).expect("b");
    let mut c = ctx.alloc_zeroed(64).expect("c");

    let base = CublasGemmParams {
        batch_count: 2,
        m: 2,
        n: 2,
        k: 2,
        a_offset: 0,
        b_offset: 0,
        c_offset: 0,
        trans_a: false,
        trans_b: false,
        lda: 2,
        ldb: 2,
        ldc: 2,
        stride_a: 4,
        stride_b: 4,
        stride_c: 4,
        alpha: 1.0,
        beta: 0.0,
        dtype: DType::F32,
    };

    // Negative strides rejected with InvalidArgument.
    assert!(matches!(
        ctx.cublas_gemm_row_major(
            &a,
            &b,
            &mut c,
            CublasGemmParams {
                stride_a: -1,
                ..base
            }
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.cublas_gemm_row_major(
            &a,
            &b,
            &mut c,
            CublasGemmParams {
                stride_b: -1,
                ..base
            }
        ),
        Err(FireError::InvalidArgument(_))
    ));
    assert!(matches!(
        ctx.cublas_gemm_row_major(
            &a,
            &b,
            &mut c,
            CublasGemmParams {
                stride_c: -1,
                ..base
            }
        ),
        Err(FireError::InvalidArgument(_))
    ));
    // Overlapping output batch stride rejected with InvalidArgument.
    assert!(matches!(
        ctx.cublas_gemm_row_major(
            &a,
            &b,
            &mut c,
            CublasGemmParams {
                stride_c: 3,
                ..base
            }
        ),
        Err(FireError::InvalidArgument(_))
    ));
    // Undersized leading dim rejected with InvalidArgument.
    assert!(matches!(
        ctx.cublas_gemm_row_major(&a, &b, &mut c, CublasGemmParams { lda: 1, ..base }),
        Err(FireError::InvalidArgument(_))
    ));
    // Unsupported dtype rejected with DTypeMismatch.
    assert!(matches!(
        ctx.cublas_gemm_row_major(
            &a,
            &b,
            &mut c,
            CublasGemmParams {
                dtype: DType::I32,
                ..base
            }
        ),
        Err(FireError::DTypeMismatch(_))
    ));
    // batch_count == 0 returns Ok(()) cleanly.
    ctx.cublas_gemm_row_major(
        &a,
        &b,
        &mut c,
        CublasGemmParams {
            batch_count: 0,
            ..base
        },
    )
    .expect("batch_count == 0");

    // k == 0 for F16 with non-zero c_offset preserves prefix elements and scales target slice.
    let c_vals = [9.0f32, 1.0, -2.0, 3.0, 4.0];
    let mut c_f16 = ctx
        .alloc_from_bytes(&encode_elems(&c_vals, DType::F16))
        .expect("c_f16");
    let empty = ctx.alloc_zeroed(0).expect("empty");
    ctx.cublas_gemm_row_major(
        &empty,
        &empty,
        &mut c_f16,
        CublasGemmParams {
            batch_count: 1,
            m: 2,
            n: 2,
            k: 0,
            a_offset: 0,
            b_offset: 0,
            c_offset: 1,
            trans_a: false,
            trans_b: false,
            lda: 0,
            ldb: 2,
            ldc: 2,
            stride_a: 0,
            stride_b: 0,
            stride_c: 0,
            alpha: 1.0,
            beta: 2.0,
            dtype: DType::F16,
        },
    )
    .expect("k == 0 f16 scale");
    let got = decode_elems(&c_f16.read_to_host_bytes().expect("d2h"), DType::F16);
    assert_eq!(got, vec![9.0, 2.0, -4.0, 6.0, 8.0]);
}

#[test]
fn lib_discovery_candidate_ordering_major_detection_and_tiered_dirs() {
    struct TempDirGuard(std::path::PathBuf);
    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    assert_eq!(lib_discovery::detect_cuda_major("libnvrtc.so.12"), Some(12));
    assert_eq!(lib_discovery::detect_cuda_major("libnvrtc.so.13"), Some(13));
    assert_eq!(
        lib_discovery::detect_cuda_major("libnvrtc.so.11.2"),
        Some(11)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("nvrtc64_120_0.dll"),
        Some(12)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("nvrtc64_130_0.dll"),
        Some(13)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("nvrtc64_112_0.dll"),
        Some(11)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("cublas64_12.dll"),
        Some(12)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("cublas64_13.dll"),
        Some(13)
    );
    assert_eq!(
        lib_discovery::detect_cuda_major("/usr/local/cuda-12.4/lib64/libcublas.so.13"),
        Some(13)
    );
    assert_eq!(lib_discovery::detect_cuda_major("libcublas.so"), None);
    assert_eq!(lib_discovery::detect_cuda_major("libcuda.so.1"), None);
    assert_eq!(lib_discovery::detect_cuda_major("nvcuda.dll"), None);

    let linux_cublas = [
        "libcublas.so.12",
        "libcublas.so.13",
        "libcublas.so.11",
        "libcublas.so",
    ];
    assert_eq!(
        lib_discovery::order_candidates_for_major(&linux_cublas, None),
        vec![
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ]
    );
    assert_eq!(
        lib_discovery::order_candidates_for_major(&linux_cublas, Some(13)),
        vec![
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "libcublas.so",
        ]
    );
    assert_eq!(
        lib_discovery::order_candidates_for_major(&linux_cublas, Some(12)),
        vec![
            "libcublas.so.12",
            "libcublas.so.13",
            "libcublas.so.11",
            "libcublas.so",
        ]
    );

    // Without preferred_major, directory precedence wins: earlier dir's CUDA 13 is probed before
    // a later dir's CUDA 12, while within one dir CUDA 12 still precedes CUDA 13.
    let dir_first = std::path::PathBuf::from("dir_cuda13_first");
    let dir_second = std::path::PathBuf::from("dir_cuda12_second");
    let probes_unpinned = lib_discovery::plan_dir_candidate_probes(
        &[dir_first.clone(), dir_second.clone()],
        &["libnvrtc.so.12", "libnvrtc.so.13"],
        None,
    );
    assert_eq!(
        probes_unpinned,
        vec![
            (dir_first.clone(), "libnvrtc.so.12"),
            (dir_first.clone(), "libnvrtc.so.13"),
            (dir_second.clone(), "libnvrtc.so.12"),
            (dir_second.clone(), "libnvrtc.so.13"),
        ]
    );
    // With preferred_major = Some(13), matching major across all dirs precedes other majors.
    let probes_pinned13 = lib_discovery::plan_dir_candidate_probes(
        &[dir_first.clone(), dir_second.clone()],
        &["libcublas.so.12", "libcublas.so.13"],
        Some(13),
    );
    assert_eq!(
        probes_pinned13,
        vec![
            (dir_first.clone(), "libcublas.so.13"),
            (dir_second.clone(), "libcublas.so.13"),
            (dir_first, "libcublas.so.12"),
            (dir_second, "libcublas.so.12"),
        ]
    );

    let root = std::env::temp_dir().join(format!("fire_lib_discovery_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let _guard = TempDirGuard(root.clone());

    let explicit_a = root.join("explicit_a");
    let explicit_b = root.join("explicit_b");
    let missing_dir = root.join("does_not_exist");
    let site_dir = root.join("site_packages");
    let wheel_cublas = site_dir.join("nvidia").join("cublas").join("lib");
    let wheel_nvrtc = site_dir.join("nvidia").join("cuda_nvrtc").join("lib");
    let cuda_home = root.join("cuda_home");
    let cuda_lib64 = cuda_home.join("lib64");
    let cuda_bin = cuda_home.join("bin");

    for dir in [
        &explicit_a,
        &explicit_b,
        &wheel_cublas,
        &wheel_nvrtc,
        &cuda_lib64,
        &cuda_bin,
    ] {
        std::fs::create_dir_all(dir).expect("create temp test dir");
    }

    let fire_env = std::env::join_paths([&explicit_a, &missing_dir, &explicit_a]).expect("join");
    let loader_env = std::env::join_paths([&explicit_b, &explicit_a]).expect("join");
    let tier1 = lib_discovery::collect_tier1_dirs_from(Some(&fire_env), Some(&loader_env));
    assert_eq!(tier1, vec![explicit_a, explicit_b]);

    let site_env = std::env::join_paths([&site_dir]).expect("join");
    let tier3 = lib_discovery::collect_auto_dirs_from(
        Some(&site_env),
        Some(cuda_home.as_os_str()),
        None,
        false,
    );
    assert_eq!(
        tier3,
        vec![site_dir, wheel_cublas, wheel_nvrtc, cuda_lib64, cuda_bin]
    );
}

#[test]
fn cuda_context_compute_capability_and_nvrtc_arch_flag() {
    const TEST_ORDINAL: usize = 777;

    struct MockPropsGuard(usize);
    impl Drop for MockPropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    let _guard = MockPropsGuard(TEST_ORDINAL);

    let cases = [
        (7, 5, "Tesla T4", "--gpu-architecture=compute_75"),
        (8, 0, "NVIDIA A100", "--gpu-architecture=compute_80"),
        (8, 9, "NVIDIA RTX 4090", "--gpu-architecture=compute_89"),
        (9, 0, "NVIDIA H100", "--gpu-architecture=compute_90"),
        (7, 0, "Tesla V100", "--gpu-architecture=compute_75"),
    ];

    for (major, minor, name, expected_flag) in cases {
        install_mock_device_properties(CudaDeviceProperties::new(
            TEST_ORDINAL,
            name,
            major,
            minor,
            16 * 1024 * 1024 * 1024,
            40,
            1024,
            32,
        ));
        let ctx = ops_dispatch::new_mock_cuda_context(TEST_ORDINAL)
            .expect("mock CudaContext must initialize with mock device properties");
        assert_eq!(ctx.compute_capability(), (major, minor));
        assert_eq!(ctx.nvrtc_compute_arch_flag((7, 5)), expected_flag);
        let dbg = format!("{ctx:?}");
        assert!(
            dbg.contains("compute_capability"),
            "Debug formatting must include compute_capability, got: {dbg}"
        );
    }

    let _ = remove_mock_device_properties(TEST_ORDINAL);
    let ctx_unknown = ops_dispatch::new_mock_cuda_context(TEST_ORDINAL)
        .expect("mock CudaContext without properties must still initialize");
    assert_eq!(ctx_unknown.compute_capability(), (0, 0));
    assert_eq!(
        ctx_unknown.nvrtc_compute_arch_flag((7, 5)),
        "--gpu-architecture=compute_75"
    );
}

#[test]
fn nvrtc_compile_to_ptx_retries_descending_compute_arch_on_invalid_option() {
    static RETRY_CREATES: AtomicUsize = AtomicUsize::new(0);
    static RETRY_DESTROYS: AtomicUsize = AtomicUsize::new(0);
    static ATTEMPT_LOG: OnceLock<Mutex<Vec<Vec<String>>>> = OnceLock::new();

    unsafe extern "C" fn retry_create(
        prog: *mut nvrtc::NvrtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> nvrtc::NvrtcResult {
        if prog.is_null() {
            return nvrtc::NVRTC_ERROR_INVALID_OPTION;
        }
        let id = RETRY_CREATES.fetch_add(1, Ordering::Relaxed) + 1;
        // SAFETY: Checked non-null output handle slot.
        unsafe { *prog = id as nvrtc::NvrtcProgram };
        nvrtc::NVRTC_SUCCESS
    }

    unsafe extern "C" fn retry_compile(
        _prog: nvrtc::NvrtcProgram,
        num_options: c_int,
        options: *const *const c_char,
    ) -> nvrtc::NvrtcResult {
        let mut opts = Vec::new();
        if num_options > 0 && !options.is_null() {
            for idx in 0..(num_options as usize) {
                // SAFETY: `options` points to `num_options` valid NUL-terminated C strings.
                let opt_ptr = unsafe { *options.add(idx) };
                if !opt_ptr.is_null() {
                    // SAFETY: `opt_ptr` is a valid NUL-terminated CString from `compile_to_ptx`.
                    let s = unsafe { std::ffi::CStr::from_ptr(opt_ptr) }
                        .to_string_lossy()
                        .into_owned();
                    opts.push(s);
                }
            }
        }
        let log = ATTEMPT_LOG.get_or_init(|| Mutex::new(Vec::new()));
        log.lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(opts.clone());

        if opts
            .iter()
            .any(|o| o == "--gpu-architecture=compute_120" || o == "--gpu-architecture=compute_89")
        {
            nvrtc::NVRTC_ERROR_INVALID_OPTION
        } else if opts
            .iter()
            .any(|o| o == "--gpu-architecture=compute_90" || o == "--gpu-architecture=compute_80")
        {
            nvrtc::NVRTC_SUCCESS
        } else {
            6
        }
    }

    unsafe extern "C" fn retry_destroy(prog: *mut nvrtc::NvrtcProgram) -> nvrtc::NvrtcResult {
        if prog.is_null() {
            return nvrtc::NVRTC_ERROR_INVALID_OPTION;
        }
        RETRY_DESTROYS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Checked non-null handle pointer.
        unsafe { *prog = ptr::null_mut() };
        nvrtc::NVRTC_SUCCESS
    }

    let compiler = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: retry_create,
        nvrtc_compile_program: retry_compile,
        nvrtc_get_ptx_size: ctx_mock_nvrtc_ptx_size,
        nvrtc_get_ptx: ctx_mock_nvrtc_ptx,
        nvrtc_get_program_log_size: ctx_mock_nvrtc_log_size,
        nvrtc_get_program_log: ctx_mock_nvrtc_log,
        nvrtc_destroy_program: retry_destroy,
    });

    let creates_before = RETRY_CREATES.load(Ordering::Relaxed);
    let destroys_before = RETRY_DESTROYS.load(Ordering::Relaxed);
    let ptx_120 = compiler
        .compile_to_ptx(
            "fallback_120_kernel",
            "extern \"C\" __global__ void k() {}",
            &["--gpu-architecture=compute_120", "-DFIRE_DQ_TILES=1"],
        )
        .expect("compute_120 invalid option must fall back to compute_90");
    assert_eq!(ptx_120, b".version 8\n\0");
    assert_eq!(RETRY_CREATES.load(Ordering::Relaxed), creates_before + 2);
    assert_eq!(RETRY_DESTROYS.load(Ordering::Relaxed), destroys_before + 2);

    let ptx_89 = compiler
        .compile_to_ptx(
            "fallback_89_kernel",
            "extern \"C\" __global__ void k() {}",
            &["--gpu-architecture=compute_89"],
        )
        .expect("compute_89 invalid option must skip compute_90 and fall back to compute_80");
    assert_eq!(ptx_89, b".version 8\n\0");
    assert_eq!(RETRY_CREATES.load(Ordering::Relaxed), creates_before + 4);
    assert_eq!(RETRY_DESTROYS.load(Ordering::Relaxed), destroys_before + 4);

    let attempts = ATTEMPT_LOG
        .get_or_init(|| Mutex::new(Vec::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    assert_eq!(
        attempts,
        vec![
            vec![
                String::from("--gpu-architecture=compute_120"),
                String::from("-DFIRE_DQ_TILES=1"),
            ],
            vec![
                String::from("--gpu-architecture=compute_90"),
                String::from("-DFIRE_DQ_TILES=1"),
            ],
            vec![String::from("--gpu-architecture=compute_89")],
            vec![String::from("--gpu-architecture=compute_80")],
        ]
    );
}
