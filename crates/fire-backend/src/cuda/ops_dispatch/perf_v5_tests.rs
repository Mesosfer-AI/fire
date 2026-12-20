//! Unit tests for fused softcap15 CE, typed embedding cast/backward, dual QK RoPE+RMSNorm,
//! single-launch QKV split/pack, FP8 quantization, BTHD flash attention mask forwarding,
//! persistent cuBLAS workspace teardown, and mock CUDA Muon / scaled_mm paths.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::flash_attention::{is_sm75_bthd_layout, resolve_tc_attn_bwd_tile_bytes};
use super::muon::{required_muon_work_f32_elems, CudaMuonStepParams};
use super::{mock_cuda_launch_count, new_mock_cuda_context};
use crate::cuda::driver::{
    CuDevice, CuDevicePtr, CuFunction, CuModule, CuResult, CuStream, CublasHandle, CublasLtHandle,
    CublasLtMatmulAlgo, CublasLtMatmulDesc, CublasLtMatmulHeuristicResult,
    CublasLtMatmulPreference, CublasLtMatrixLayout, CublasLtSymbols, CublasOperation, CublasStatus,
    CublasSymbols, CudaRuntimeSymbols, LoadedCublas, LoadedCudaDriver, TotalMemFn,
    CUBLAS_STATUS_SUCCESS, CUDA_SUCCESS,
};
use crate::cuda::nvrtc::{NvrtcCompiler, NvrtcProgram, NvrtcResult, NvrtcSymbols, NVRTC_SUCCESS};
use crate::cuda::pool::mock_vram::mock_runtime_symbols;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{
    install_mock_device_properties, remove_mock_device_properties, resolve_cublas_workspace_bytes,
    CudaContext, CudaDeviceProperties,
};
use crate::{CrossEntropyOpts, ReductionMode, StorageBuffer, TensorView};

struct TestTensor {
    sb: StorageBuffer,
    sh: Shape,
    st: Strides,
    dt: DType,
}

impl TestTensor {
    fn from_buf(buf: CudaBuffer, dims: &[usize], dt: DType) -> Self {
        let sh = Shape::new(dims);
        let st = Strides::contiguous(&sh);
        Self {
            sb: StorageBuffer::Cuda(buf),
            sh,
            st,
            dt,
        }
    }

    fn from_bytes(ctx: &CudaContext, dims: &[usize], bytes: &[u8], dt: DType) -> FireResult<Self> {
        Ok(Self::from_buf(ctx.alloc_from_bytes(bytes)?, dims, dt))
    }

    fn floats(ctx: &CudaContext, dims: &[usize], vals: &[f32], dt: DType) -> FireResult<Self> {
        Self::from_bytes(ctx, dims, &encode_floats(vals, dt), dt)
    }

    fn zeros(ctx: &CudaContext, dims: &[usize], dt: DType) -> FireResult<Self> {
        let bytes = dims.iter().product::<usize>() * dt.byte_size();
        Ok(Self::from_buf(ctx.alloc_zeroed(bytes)?, dims, dt))
    }

    fn view(&self) -> TensorView<'_> {
        TensorView {
            buf: &self.sb,
            shape: &self.sh,
            strides: &self.st,
            offset: 0,
            dtype: self.dt,
        }
    }
}

fn tv<'a>(
    buf: &'a StorageBuffer,
    shape: &'a Shape,
    strides: &'a Strides,
    dtype: DType,
) -> TensorView<'a> {
    TensorView {
        buf,
        shape,
        strides,
        offset: 0,
        dtype,
    }
}

fn encode_floats(vals: &[f32], dtype: DType) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dtype.byte_size());
    for &v in vals {
        match dtype {
            DType::F32 => out.extend_from_slice(&v.to_le_bytes()),
            DType::F16 => out.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes()),
            DType::BF16 => out.extend_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes()),
            other => panic!("unsupported encode dtype {other}"),
        }
    }
    out
}

fn decode_floats(buf: &CudaBuffer, dtype: DType) -> Vec<f32> {
    let bytes = buf.read_to_host_bytes().expect("d2h");
    let eb = dtype.byte_size();
    assert_eq!(bytes.len() % eb, 0);
    bytes
        .chunks_exact(eb)
        .map(|c| match dtype {
            DType::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
            DType::F16 => DType::f16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])),
            DType::BF16 => DType::bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])),
            other => panic!("unsupported decode dtype {other}"),
        })
        .collect()
}

fn assert_close(label: &str, got: &[f32], exp: &[f32], tol: f32) {
    assert_eq!(got.len(), exp.len(), "{label}: length mismatch");
    for (i, (&g, &e)) in got.iter().zip(exp.iter()).enumerate() {
        if e.is_nan() {
            assert!(g.is_nan(), "{label}[{i}]: expected NaN, got {g}");
        } else {
            assert!(
                (g - e).abs() <= tol,
                "{label}[{i}]: got {g}, expected {e} (tol {tol})"
            );
        }
    }
}

fn det_vals(n: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i.wrapping_mul(17).wrapping_add(seed) % 31) as f32) - 15.0) * scale)
        .collect()
}

fn mock_syms_1024() -> CudaRuntimeSymbols {
    unsafe extern "system" fn count(c: *mut c_int) -> CuResult {
        // SAFETY: Valid output slot.
        unsafe { *c = 1024 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn dev(d: *mut CuDevice, o: c_int) -> CuResult {
        if !(0..1024).contains(&o) {
            return 101;
        }
        // SAFETY: Valid output slot.
        unsafe { *d = o };
        CUDA_SUCCESS
    }
    let mut s = mock_runtime_symbols();
    s.cu_device_get_count = count;
    s.cu_device_get = dev;
    s
}

#[test]
fn softcap15_ce_forward_and_backward_lse_parity_and_edge_cases() -> FireResult<()> {
    let ctx = new_mock_cuda_context(861)?;
    let (rows, vocab) = (4usize, 19usize);
    let raw_f32 = det_vals(rows * vocab, 3, 1.15);
    let tgts_i64: [i64; 4] = [3, -100, 18, 0];
    let tgts_i32: [i32; 4] = [3, -100, 18, 0];

    for (dt, tol) in [(DType::F16, 2e-2f32), (DType::BF16, 6e-2f32)] {
        let logits = TestTensor::floats(&ctx, &[rows, vocab], &raw_f32, dt)?;
        let xq: Vec<f32> = raw_f32
            .iter()
            .map(|&v| match dt {
                DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
                DType::BF16 => DType::bf16_bits_to_f32(DType::f32_to_bf16_bits(v)),
                _ => unreachable!(),
            })
            .collect();

        let tgt_cases = [
            (
                DType::I64,
                tgts_i64
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
            (
                DType::I32,
                tgts_i32
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            ),
        ];
        for (t_dt, t_bytes) in tgt_cases {
            let tgts = TestTensor::from_bytes(&ctx, &[rows], &t_bytes, t_dt)?;
            for &smooth in &[0.0f32, 0.1f32] {
                for &red in &[ReductionMode::Mean, ReductionMode::Sum, ReductionMode::None] {
                    let opts = CrossEntropyOpts {
                        ignore_index: -100,
                        label_smoothing: smooth,
                        reduction: red,
                    };
                    let (loss_sh, loss_b, lse_b, vc_b) =
                        ctx.run_softcap15_ce_forward(logits.view(), tgts.view(), opts)?;
                    let vc =
                        u64::from_le_bytes(vc_b.read_to_host_bytes()?[..8].try_into().unwrap());
                    assert_eq!(vc, 3);

                    let mut ref_loss = vec![0.0f32; rows];
                    let mut ref_lse = vec![0.0f32; rows];
                    let mut ref_grad = vec![0.0f32; rows * vocab];
                    let go_vals: Vec<f32> = match red {
                        ReductionMode::None => vec![0.5, 1.25, -0.75, 2.0],
                        _ => vec![1.5],
                    };
                    let ext_scale = 2.0f32;
                    for r in 0..rows {
                        let tgt = tgts_i64[r];
                        if tgt == -100 {
                            continue;
                        }
                        let row = &xq[r * vocab..(r + 1) * vocab];
                        let z: Vec<f32> = row.iter().map(|&x| (x / 15.0).tanh() * 15.0).collect();
                        let max_z = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let lse = max_z + z.iter().map(|&v| (v - max_z).exp()).sum::<f32>().ln();
                        ref_lse[r] = lse;
                        let mean_z = z.iter().sum::<f32>() / (vocab as f32);
                        ref_loss[r] =
                            (1.0 - smooth) * (lse - z[tgt as usize]) + smooth * (lse - mean_z);
                        let row_scale = match red {
                            ReductionMode::None => go_vals[r] * ext_scale,
                            ReductionMode::Mean => (go_vals[0] / 3.0) * ext_scale,
                            ReductionMode::Sum => go_vals[0] * ext_scale,
                        };
                        for c in 0..vocab {
                            let y = (row[c] / 15.0).tanh();
                            let p = (z[c] - lse).exp();
                            let q = if c == tgt as usize { 1.0 - smooth } else { 0.0 }
                                + smooth / (vocab as f32);
                            ref_grad[r * vocab + c] = row_scale * (p - q) * (1.0 - y * y);
                        }
                    }

                    let got_loss = decode_floats(&loss_b, DType::F32);
                    match red {
                        ReductionMode::None => {
                            assert_eq!(loss_sh, Shape::new(&[rows]));
                            assert_close("sc15 none", &got_loss, &ref_loss, 1e-4);
                        }
                        ReductionMode::Sum => {
                            assert_eq!(loss_sh, Shape::scalar());
                            assert_close("sc15 sum", &got_loss, &[ref_loss.iter().sum()], 1e-3);
                        }
                        ReductionMode::Mean => {
                            assert_eq!(loss_sh, Shape::scalar());
                            let exp_m = ref_loss.iter().sum::<f32>() / 3.0;
                            assert_close("sc15 mean", &got_loss, &[exp_m], 1e-3);
                        }
                    }
                    assert_close(
                        "sc15 lse",
                        &decode_floats(&lse_b, DType::F32),
                        &ref_lse,
                        1e-4,
                    );

                    let go_dims: &[usize] = if red == ReductionMode::None {
                        &[rows]
                    } else {
                        &[]
                    };
                    let go = TestTensor::floats(&ctx, go_dims, &go_vals, DType::F32)?;
                    let lse_t = TestTensor::from_buf(lse_b, &[rows], DType::F32);
                    let vc_t = TestTensor::from_buf(vc_b, &[1], DType::U64);
                    let grad_b = ctx.run_softcap15_ce_backward_lse(
                        go.view(),
                        logits.view(),
                        tgts.view(),
                        lse_t.view(),
                        vc_t.view(),
                        opts,
                        rows,
                        vocab,
                        ext_scale,
                    )?;
                    let got_grad = decode_floats(&grad_b, dt);
                    assert_close(
                        &format!("sc15 bwd {dt} {t_dt} s={smooth} {red:?}"),
                        &got_grad,
                        &ref_grad,
                        tol,
                    );
                    assert!(got_grad[vocab..2 * vocab].iter().all(|&v| v == 0.0));
                }
            }
        }
    }

    // OOB targets propagate canonical qNaN in forward and zero-fill in backward.
    let oob_l = TestTensor::floats(&ctx, &[2, 8], &det_vals(16, 9, 0.5), DType::F16)?;
    let oob_tb: Vec<u8> = [-1i64, 8i64].iter().flat_map(|v| v.to_le_bytes()).collect();
    let oob_t = TestTensor::from_bytes(&ctx, &[2], &oob_tb, DType::I64)?;
    let oob_opts = CrossEntropyOpts {
        ignore_index: -100,
        label_smoothing: 0.0,
        reduction: ReductionMode::None,
    };
    let (_, oob_loss, oob_lse, oob_vc) =
        ctx.run_softcap15_ce_forward(oob_l.view(), oob_t.view(), oob_opts)?;
    for v in decode_floats(&oob_loss, DType::F32)
        .into_iter()
        .chain(decode_floats(&oob_lse, DType::F32))
    {
        assert!(v.is_nan() && v.to_bits() == 0x7FC0_0000);
    }
    let go2 = TestTensor::floats(&ctx, &[2], &[1.0, 1.0], DType::F32)?;
    let lse_t = TestTensor::from_buf(oob_lse, &[2], DType::F32);
    let vc_t = TestTensor::from_buf(oob_vc, &[1], DType::U64);
    let oob_g = ctx.run_softcap15_ce_backward_lse(
        go2.view(),
        oob_l.view(),
        oob_t.view(),
        lse_t.view(),
        vc_t.view(),
        oob_opts,
        2,
        8,
        1.0,
    )?;
    assert!(decode_floats(&oob_g, DType::F16).iter().all(|&v| v == 0.0));

    // rows == 0 edge case across all 3 reduction modes.
    let z_l = TestTensor::zeros(&ctx, &[0, 8], DType::BF16)?;
    let z_t = TestTensor::zeros(&ctx, &[0], DType::I64)?;
    for red in [ReductionMode::None, ReductionMode::Sum, ReductionMode::Mean] {
        let opts = CrossEntropyOpts {
            ignore_index: -100,
            label_smoothing: 0.0,
            reduction: red,
        };
        let (sh, lb, lseb, vcb) = ctx.run_softcap15_ce_forward(z_l.view(), z_t.view(), opts)?;
        assert_eq!(lseb.len(), 0);
        assert_eq!(
            u64::from_le_bytes(vcb.read_to_host_bytes()?[..8].try_into().unwrap()),
            0
        );
        match red {
            ReductionMode::None => {
                assert_eq!(sh, Shape::new(&[0]));
                assert_eq!(lb.len(), 0);
            }
            ReductionMode::Sum => assert_eq!(decode_floats(&lb, DType::F32), vec![0.0]),
            ReductionMode::Mean => assert!(decode_floats(&lb, DType::F32)[0].is_nan()),
        }
        let go = if red == ReductionMode::None {
            TestTensor::zeros(&ctx, &[0], DType::F32)?
        } else {
            TestTensor::floats(&ctx, &[], &[1.0], DType::F32)?
        };
        let lse0 = TestTensor::from_buf(lseb, &[0], DType::F32);
        let vc0 = TestTensor::from_buf(vcb, &[1], DType::U64);
        let gb0 = ctx.run_softcap15_ce_backward_lse(
            go.view(),
            z_l.view(),
            z_t.view(),
            lse0.view(),
            vc0.view(),
            opts,
            0,
            8,
            1.0,
        )?;
        assert_eq!(gb0.len(), 0);
    }
    Ok(())
}

#[test]
fn embedding_cast_and_backward_typed_parity_and_oob_zeroing() -> FireResult<()> {
    let ctx = new_mock_cuda_context(862)?;
    let vocab = 6usize;
    let idx_vals: [i64; 6] = [2, -1, 0, 2, 6, 5];
    let idx_bytes: Vec<u8> = idx_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let idx = TestTensor::from_bytes(&ctx, &[2, 3], &idx_bytes, DType::I64)?;

    for dim in [16usize, 13usize] {
        let w_vals = det_vals(vocab * dim, 11, 0.25);
        let mut exp_fwd = vec![0.0f32; idx_vals.len() * dim];
        for (r, &tok) in idx_vals.iter().enumerate() {
            if tok >= 0 && (tok as usize) < vocab {
                exp_fwd[r * dim..(r + 1) * dim]
                    .copy_from_slice(&w_vals[(tok as usize) * dim..(tok as usize + 1) * dim]);
            }
        }
        for (w_dt, out_dt, tol) in [
            (DType::F32, DType::F16, 2e-3f32),
            (DType::F32, DType::BF16, 2e-2f32),
            (DType::F16, DType::F32, 2e-3f32),
            (DType::BF16, DType::F32, 2e-2f32),
            (DType::F16, DType::BF16, 2e-2f32),
        ] {
            let w = TestTensor::floats(&ctx, &[vocab, dim], &w_vals, w_dt)?;
            let out = ctx.run_embedding_cast(w.view(), idx.view(), out_dt)?;
            assert_close(
                &format!("embed_cast d={dim} {w_dt}->{out_dt}"),
                &decode_floats(&out, out_dt),
                &exp_fwd,
                tol,
            );
        }

        let go_vals = det_vals(idx_vals.len() * dim, 29, 0.3);
        let mut exp_gw = vec![0.0f32; vocab * dim];
        for (r, &tok) in idx_vals.iter().enumerate() {
            if tok >= 0 && (tok as usize) < vocab {
                for c in 0..dim {
                    exp_gw[(tok as usize) * dim + c] += go_vals[r * dim + c];
                }
            }
        }
        for (go_dt, tol) in [(DType::F16, 4e-3f32), (DType::BF16, 3e-2f32)] {
            let go = TestTensor::floats(&ctx, &[2, 3, dim], &go_vals, go_dt)?;
            let b0 = mock_cuda_launch_count();
            let gw_f32 =
                ctx.run_embedding_backward_typed(go.view(), idx.view(), vocab, dim, DType::F32)?;
            assert!(mock_cuda_launch_count() > b0);
            assert_close(
                "embed_bwd_f32",
                &decode_floats(&gw_f32, DType::F32),
                &exp_gw,
                tol,
            );

            let b1 = mock_cuda_launch_count();
            let gw_16 =
                ctx.run_embedding_backward_typed(go.view(), idx.view(), vocab, dim, go_dt)?;
            assert!(mock_cuda_launch_count() > b1);
            assert_close(
                "embed_bwd_16",
                &decode_floats(&gw_16, go_dt),
                &exp_gw,
                tol * 2.0,
            );
        }
    }
    Ok(())
}

#[test]
fn qk_rope_rms_norm_forward_and_backward_mha_gqa_and_conj_parity() -> FireResult<()> {
    let ctx = new_mock_cuda_context(863)?;
    for &(b, t, hq, hk, d) in &[
        (2usize, 3usize, 4usize, 4usize, 128usize),
        (2, 3, 6, 2, 128),
        (2, 3, 4, 2, 64),
    ] {
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let q =
                TestTensor::floats(&ctx, &[b, t, hq, d], &det_vals(b * t * hq * d, 5, 0.2), dt)?;
            let k =
                TestTensor::floats(&ctx, &[b, t, hk, d], &det_vals(b * t * hk * d, 13, 0.2), dt)?;
            let cos =
                TestTensor::floats(&ctx, &[1, t, 1, d / 2], &det_vals(t * (d / 2), 21, 0.1), dt)?;
            let sin =
                TestTensor::floats(&ctx, &[1, t, 1, d / 2], &det_vals(t * (d / 2), 37, 0.1), dt)?;
            let gq = TestTensor::floats(
                &ctx,
                &[b, t, hq, d],
                &det_vals(b * t * hq * d, 41, 0.15),
                dt,
            )?;
            let gk = TestTensor::floats(
                &ctx,
                &[b, t, hk, d],
                &det_vals(b * t * hk * d, 53, 0.15),
                dt,
            )?;

            for conj in [false, true] {
                let c0 = mock_cuda_launch_count();
                let (yq, yk, rq, rk) = ctx.run_qk_rope_rms_norm(
                    q.view(),
                    k.view(),
                    cos.view(),
                    sin.view(),
                    1e-6,
                    1.25,
                    0.85,
                    conj,
                )?;
                assert!(mock_cuda_launch_count() > c0);

                let (yq_ref, rq_ref) =
                    ctx.run_rope_rms_norm(q.view(), cos.view(), sin.view(), 1e-6, 1.25, conj)?;
                let (yk_ref, rk_ref) =
                    ctx.run_rope_rms_norm(k.view(), cos.view(), sin.view(), 1e-6, 0.85, conj)?;
                assert_eq!(yq.read_to_host_bytes()?, yq_ref.read_to_host_bytes()?);
                assert_eq!(yk.read_to_host_bytes()?, yk_ref.read_to_host_bytes()?);
                assert_eq!(rq.read_to_host_bytes()?, rq_ref.read_to_host_bytes()?);
                assert_eq!(rk.read_to_host_bytes()?, rk_ref.read_to_host_bytes()?);

                let yq_t = TestTensor::from_buf(yq, &[b, t, hq, d], dt);
                let yk_t = TestTensor::from_buf(yk, &[b, t, hk, d], dt);
                let rq_t = TestTensor::from_buf(rq, &[b, t, hq], DType::F32);
                let rk_t = TestTensor::from_buf(rk, &[b, t, hk], DType::F32);
                let c1 = mock_cuda_launch_count();
                let (dq, dk) = ctx.run_qk_rope_rms_norm_backward(
                    gq.view(),
                    gk.view(),
                    yq_t.view(),
                    yk_t.view(),
                    rq_t.view(),
                    rk_t.view(),
                    cos.view(),
                    sin.view(),
                    1.25,
                    0.85,
                    conj,
                )?;
                assert!(mock_cuda_launch_count() > c1);

                let dq_ref = ctx.run_rope_rms_norm_backward(
                    gq.view(),
                    yq_t.view(),
                    rq_t.view(),
                    cos.view(),
                    sin.view(),
                    1.25,
                    conj,
                )?;
                let dk_ref = ctx.run_rope_rms_norm_backward(
                    gk.view(),
                    yk_t.view(),
                    rk_t.view(),
                    cos.view(),
                    sin.view(),
                    0.85,
                    conj,
                )?;
                assert_eq!(dq.read_to_host_bytes()?, dq_ref.read_to_host_bytes()?);
                assert_eq!(dk.read_to_host_bytes()?, dk_ref.read_to_host_bytes()?);
            }
        }
    }
    Ok(())
}

#[test]
fn qkv_split_and_pack_last_dim_aligned_unaligned_and_null_zero_fill() -> FireResult<()> {
    let ctx = new_mock_cuda_context(864)?;
    for &(rows, dq, dk, dv) in &[(4usize, 16usize, 8usize, 8usize), (3, 5, 3, 7)] {
        let d_tot = dq + dk + dv;
        for dt in [DType::F32, DType::F16, DType::BF16] {
            let eb = dt.byte_size();
            let raw = encode_floats(&det_vals(rows * d_tot, 19, 0.5), dt);
            let qkv = TestTensor::from_bytes(&ctx, &[rows, d_tot], &raw, dt)?;

            let (q_b, k_b, v_b) = ctx.run_qkv_split_last_dim(qkv.view(), dq, dk, dv)?;
            let q = TestTensor::from_buf(q_b, &[rows, dq], dt);
            let k = TestTensor::from_buf(k_b, &[rows, dk], dt);
            let v = TestTensor::from_buf(v_b, &[rows, dv], dt);

            let full = ctx.run_qkv_pack_last_dim(
                Some(q.view()),
                Some(k.view()),
                Some(v.view()),
                rows,
                dq,
                dk,
                dv,
                dt,
            )?;
            assert_eq!(full.read_to_host_bytes()?, raw);

            let only_k =
                ctx.run_qkv_pack_last_dim(None, Some(k.view()), None, rows, dq, dk, dv, dt)?;
            let got = only_k.read_to_host_bytes()?;
            for r in 0..rows {
                let rb = r * d_tot * eb;
                assert!(got[rb..rb + dq * eb].iter().all(|&b| b == 0));
                assert_eq!(
                    &got[rb + dq * eb..rb + (dq + dk) * eb],
                    &raw[rb + dq * eb..rb + (dq + dk) * eb]
                );
                assert!(got[rb + (dq + dk) * eb..rb + d_tot * eb]
                    .iter()
                    .all(|&b| b == 0));
            }

            let all_none = ctx.run_qkv_pack_last_dim(None, None, None, rows, dq, dk, dv, dt)?;
            assert!(all_none.read_to_host_bytes()?.iter().all(|&b| b == 0));
        }
    }
    Ok(())
}

#[test]
fn fp8_quantize_e4m3_e5m2_transpose_zero_and_nan_handling() -> FireResult<()> {
    let ctx = new_mock_cuda_context(865)?;
    let (rows, cols) = (35usize, 37usize);
    let vals = det_vals(rows * cols, 7, 0.75);

    for in_dt in [DType::F32, DType::F16, DType::BF16] {
        let inp = TestTensor::floats(&ctx, &[rows, cols], &vals, in_dt)?;
        for fp8_dt in [DType::F8E4M3Fn, DType::F8E5M2] {
            let (q, s) = ctx.run_fp8_quantize(inp.view(), fp8_dt, false)?;
            let (qt, st_b) = ctx.run_fp8_quantize(inp.view(), fp8_dt, true)?;
            assert_eq!(s.read_to_host_bytes()?, st_b.read_to_host_bytes()?);
            let q_b = q.read_to_host_bytes()?;
            let qt_b = qt.read_to_host_bytes()?;
            for r in 0..rows {
                for c in 0..cols {
                    assert_eq!(qt_b[c * rows + r], q_b[r * cols + c]);
                }
            }
            let inv_s = decode_floats(&s, DType::F32)[0];
            assert!(inv_s.is_finite() && inv_s > 0.0);
        }
    }

    let z = TestTensor::zeros(&ctx, &[4, 4], DType::F32)?;
    let (zq, zs) = ctx.run_fp8_quantize(z.view(), DType::F8E4M3Fn, false)?;
    assert!(zq.read_to_host_bytes()?.iter().all(|&b| b == 0));
    let exp_zero_inv = (1e-12_f64 / 448.0_f64) as f32;
    assert_eq!(
        decode_floats(&zs, DType::F32)[0].to_bits(),
        exp_zero_inv.to_bits()
    );

    let n_t = TestTensor::floats(&ctx, &[2, 2], &[1.0, -2.0, f32::NAN, 0.5], DType::F32)?;
    for fp8_dt in [DType::F8E4M3Fn, DType::F8E5M2] {
        let (nq, ns) = ctx.run_fp8_quantize(n_t.view(), fp8_dt, true)?;
        assert!(decode_floats(&ns, DType::F32)[0].is_nan());
        for b in nq.read_to_host_bytes()? {
            let v = if fp8_dt == DType::F8E4M3Fn {
                DType::f8e4m3fn_bits_to_f32(b)
            } else {
                DType::f8e5m2_bits_to_f32(b)
            };
            assert!(v.is_nan());
        }
    }
    Ok(())
}

#[test]
fn tc_attn_sm75_zero_copy_bthd_mask_forwarding_and_bf16_tile_bytes() {
    type LaunchLog = Vec<(String, Option<u32>)>;
    static NEXT_VA: AtomicU64 = AtomicU64::new(0x2_4000_0000);
    static NEXT_FN: AtomicUsize = AtomicUsize::new(0x4100);
    static REC_LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    static FN_NAMES: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    static LAUNCHES: OnceLock<Mutex<LaunchLog>> = OnceLock::new();

    fn fn_names() -> &'static Mutex<HashMap<usize, String>> {
        FN_NAMES.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn launches() -> &'static Mutex<LaunchLog> {
        LAUNCHES.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn rec_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let span = (sz as u64)
            .checked_next_multiple_of(256)
            .unwrap_or(256)
            .max(256);
        // SAFETY: Valid output slot.
        unsafe { *p = NEXT_VA.fetch_add(span, Ordering::Relaxed) };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_free(_: CuDevicePtr) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_memset(_: CuDevicePtr, _: u8, _: usize) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_total_mem(b: *mut usize, _: c_int) -> CuResult {
        // SAFETY: Valid output slot.
        unsafe { *b = 24usize * 1024 * 1024 * 1024 };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_get_fn(
        hf: *mut CuFunction,
        _: CuModule,
        name: *const c_char,
    ) -> CuResult {
        // SAFETY: Valid C string.
        let k = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        let id = NEXT_FN.fetch_add(16, Ordering::Relaxed);
        fn_names().lock().unwrap().insert(id, k);
        // SAFETY: Valid output slot.
        unsafe { *hf = id as CuFunction };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn rec_launch(
        f: CuFunction,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: CuStream,
        params: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> CuResult {
        let name = fn_names()
            .lock()
            .unwrap()
            .get(&(f as usize))
            .cloned()
            .unwrap_or_default();
        let idx = match name.as_str() {
            "fire_attention_sm75_fwd" => Some(17),
            "fire_attention_sm75_delta" => Some(5),
            "fire_attention_sm75_bwd" => Some(20),
            "fire_attention_sm75_dq" => Some(8),
            _ => None,
        };
        let mask = idx.and_then(|i| {
            // SAFETY: Valid kernel param slot holding `u32` `bthd_mask`.
            (!params.is_null())
                .then(|| unsafe {
                    let slot = *params.add(i);
                    (!slot.is_null()).then(|| ptr::read_unaligned(slot.cast::<u32>()))
                })
                .flatten()
        });
        launches().lock().unwrap().push((name, mask));
        CUDA_SUCCESS
    }
    unsafe extern "C" fn n_create(
        p: *mut NvrtcProgram,
        _: *const c_char,
        _: *const c_char,
        _: c_int,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = 0x55usize as NvrtcProgram };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ok(_: NvrtcProgram, _: c_int, _: *const *const c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_sz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ptx(_: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes.
        unsafe { ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len()) };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_lsz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_log(_: NvrtcProgram, _: *mut c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_destroy(p: *mut NvrtcProgram) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = ptr::null_mut() };
        NVRTC_SUCCESS
    }

    let _ser = REC_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let vram_24g = 24usize * 1024 * 1024 * 1024;
    assert_eq!(
        resolve_tc_attn_bwd_tile_bytes(32 * 6 * 512, 512, 512, true, vram_24g),
        Some(96 * 1024 * 1024)
    );
    assert_eq!(
        resolve_tc_attn_bwd_tile_bytes(32 * 6 * 512, 512, 512, false, vram_24g),
        None
    );
    assert!(is_sm75_bthd_layout(
        &[32, 6, 512, 128],
        &[6 * 512 * 128, 128, 6 * 128, 1]
    ));

    let ord = 866usize;
    struct PropsGuard(usize);
    impl Drop for PropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    install_mock_device_properties(CudaDeviceProperties::new(
        ord,
        "Mock A100",
        8,
        0,
        vram_24g as u64,
        108,
        1024,
        32,
    ));
    let _pg = PropsGuard(ord);

    let mut syms = mock_syms_1024();
    syms.cu_mem_alloc = rec_alloc;
    syms.cu_mem_free = rec_free;
    syms.cu_memset_d8 = rec_memset;
    syms.cu_device_total_mem = Some(TotalMemFn::V2(rec_total_mem));
    syms.cu_module_get_function = rec_get_fn;
    syms.cu_launch_kernel = rec_launch;
    let driver = Arc::new(LoadedCudaDriver::from_symbols(syms));
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: n_create,
        nvrtc_compile_program: n_ok,
        nvrtc_get_ptx_size: n_sz,
        nvrtc_get_ptx: n_ptx,
        nvrtc_get_program_log_size: n_lsz,
        nvrtc_get_program_log: n_log,
        nvrtc_destroy_program: n_destroy,
    });
    let cache = std::env::temp_dir().join(format!("fire_sm75_perf_v5_{}", std::process::id()));
    let ctx = CudaContext::from_parts(ord, driver, Some(nvrtc), None, Some(cache)).unwrap();

    let (b, h, t, d) = (32usize, 6usize, 512usize, 128usize);
    let q_sh = Shape::new(&[b, h, t, d]);
    let lse_sh = Shape::new(&[b, h, t]);
    let contig_st = Strides::contiguous(&q_sh);
    let bthd_st = Strides::new(&[h * t * d, d, h * d, 1]);
    let lse_st = Strides::contiguous(&lse_sh);
    let sb = StorageBuffer::Cuda(ctx.alloc_uninit(b * h * t * d * 2).unwrap());
    let sb_lse = StorageBuffer::Cuda(ctx.alloc_uninit(b * h * t * 4).unwrap());

    launches().lock().unwrap().clear();
    assert!(ctx
        .try_run_tc_attn_fwd_sm75_for_test(
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &contig_st, DType::BF16),
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            None,
            1,
            0.088_388_35,
            0,
        )
        .unwrap()
        .is_some());
    assert_eq!(
        launches().lock().unwrap().as_slice(),
        &[("fire_attention_sm75_fwd".to_string(), Some(0b101))]
    );

    // BF16 B=32, H=6, T=512 fits 96 MiB <= 128 MiB -> tiled delta + bwd + dq with bthd_mask=0b01011.
    launches().lock().unwrap().clear();
    assert!(ctx
        .try_run_tc_attn_bwd_sm75_for_test(
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &bthd_st, DType::BF16),
            tv(&sb, &q_sh, &contig_st, DType::BF16),
            tv(&sb, &q_sh, &contig_st, DType::BF16),
            tv(&sb_lse, &lse_sh, &lse_st, DType::F32),
            None,
            1,
            0.088_388_35,
            0,
        )
        .unwrap()
        .is_some());
    assert_eq!(
        launches().lock().unwrap().as_slice(),
        &[
            ("fire_attention_sm75_delta".to_string(), Some(0b01011)),
            ("fire_attention_sm75_bwd".to_string(), Some(0b01011)),
            ("fire_attention_sm75_dq".to_string(), Some(0b01011)),
        ]
    );

    // F16 B=32, H=6, T=512 needs 192 MiB > 128 MiB -> atomic bwd + cast (no delta/dq).
    launches().lock().unwrap().clear();
    assert!(ctx
        .try_run_tc_attn_bwd_sm75_for_test(
            tv(&sb, &q_sh, &contig_st, DType::F16),
            tv(&sb, &q_sh, &bthd_st, DType::F16),
            tv(&sb, &q_sh, &contig_st, DType::F16),
            tv(&sb, &q_sh, &contig_st, DType::F16),
            tv(&sb, &q_sh, &bthd_st, DType::F16),
            tv(&sb_lse, &lse_sh, &lse_st, DType::F32),
            None,
            1,
            0.088_388_35,
            0,
        )
        .unwrap()
        .is_some());
    let f16_log = launches().lock().unwrap().clone();
    assert_eq!(f16_log.len(), 2);
    assert_eq!(
        f16_log[0],
        ("fire_attention_sm75_bwd".to_string(), Some(0b10001))
    );
    assert_eq!(f16_log[1].0, "fire_cuda_cast_strided_p2");
}

static WS_ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[test]
fn cublas_state_workspace_sizing_and_clean_drop_without_deadlock() -> FireResult<()> {
    const MIB: usize = 1024 * 1024;
    const GIB: usize = 1024 * 1024 * 1024;
    for (env, vram, cc, live, exp) in [
        (Some("0"), 24 * GIB, (8, 9), true, 0),
        (Some("16"), 8 * GIB, (7, 5), false, 16 * MIB),
        (Some("bogus"), 24 * GIB, (8, 0), true, 32 * MIB),
        (None, 24 * GIB, (8, 0), false, 0),
        (None, 12 * GIB, (8, 0), true, 32 * MIB),
        (None, 16 * GIB, (7, 5), true, 8 * MIB),
        (None, 24 * GIB, (7, 5), true, 32 * MIB),
        (None, 12 * GIB, (7, 5), true, 8 * MIB),
        (None, 12 * GIB, (7, 0), true, 0),
    ] {
        assert_eq!(resolve_cublas_workspace_bytes(env, vram, cc, live), exp);
    }

    static EVENTS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    static WS_BYTES_SEEN: AtomicUsize = AtomicUsize::new(0);
    static NEXT_PTR: AtomicU64 = AtomicU64::new(0x5_0000_0000);
    fn events() -> &'static Mutex<Vec<String>> {
        EVENTS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn tr_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let addr = NEXT_PTR.fetch_add((sz as u64).max(256), Ordering::Relaxed);
        events().lock().unwrap().push(format!("alloc:{sz}"));
        // SAFETY: Valid output slot.
        unsafe { *p = addr };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn tr_free(p: CuDevicePtr) -> CuResult {
        events().lock().unwrap().push(format!("free:{p:#x}"));
        CUDA_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x1110usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
        events().lock().unwrap().push("cublas_destroy".into());
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_ws(
        _: CublasHandle,
        _: *mut c_void,
        bytes: usize,
    ) -> CublasStatus {
        WS_BYTES_SEEN.store(bytes, Ordering::Relaxed);
        events().lock().unwrap().push(format!("set_ws:{bytes}"));
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_sgemm(
        _: CublasHandle,
        _: CublasOperation,
        _: CublasOperation,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const f32,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: *mut f32,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_create(h: *mut CublasLtHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x2220usize as CublasLtHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_destroy(_: CublasLtHandle) -> CublasStatus {
        events().lock().unwrap().push("lt_destroy".into());
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_dc(
        _: *mut CublasLtMatmulDesc,
        _: c_int,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_dd(_: CublasLtMatmulDesc) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_ds(
        _: CublasLtMatmulDesc,
        _: c_int,
        _: *const c_void,
        _: usize,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_lc(
        _: *mut CublasLtMatrixLayout,
        _: c_int,
        _: u64,
        _: u64,
        _: i64,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_pc(_: *mut CublasLtMatmulPreference) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_he(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatrixLayout,
        _: CublasLtMatmulPreference,
        _: c_int,
        _: *mut CublasLtMatmulHeuristicResult,
        _: *mut c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn lt_mm(
        _: CublasLtHandle,
        _: CublasLtMatmulDesc,
        _: *const c_void,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *const c_void,
        _: *const c_void,
        _: CublasLtMatrixLayout,
        _: *mut c_void,
        _: CublasLtMatrixLayout,
        _: *const CublasLtMatmulAlgo,
        _: *mut c_void,
        _: usize,
        _: CuStream,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }

    struct EnvGuard(Option<String>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", v),
                None => std::env::remove_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB"),
            }
        }
    }

    let _lock = WS_ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let _env = EnvGuard(std::env::var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB").ok());
    std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", "4");
    events().lock().unwrap().clear();
    WS_BYTES_SEEN.store(0, Ordering::Relaxed);

    let mut d_syms = mock_syms_1024();
    d_syms.cu_mem_alloc = tr_alloc;
    d_syms.cu_mem_free = tr_free;
    let driver = Arc::new(LoadedCudaDriver::from_symbols(d_syms));
    let cublas = LoadedCublas::from_symbols_with_lt(
        CublasSymbols {
            cublas_create: cb_create,
            cublas_destroy: cb_destroy,
            cublas_set_stream: None,
            cublas_set_workspace: Some(cb_set_ws),
            cublas_sgemm: cb_sgemm,
            cublas_sgemm_strided_batched: None,
            cublas_gemm_ex: None,
            cublas_gemm_strided_batched_ex: None,
        },
        CublasLtSymbols {
            cublas_lt_create: lt_create,
            cublas_lt_destroy: lt_destroy,
            cublas_lt_matmul_desc_create: lt_dc,
            cublas_lt_matmul_desc_destroy: lt_dd,
            cublas_lt_matmul_desc_set_attribute: lt_ds,
            cublas_lt_matrix_layout_create: lt_lc,
            cublas_lt_matrix_layout_destroy: lt_dd,
            cublas_lt_matmul_preference_create: lt_pc,
            cublas_lt_matmul_preference_destroy: lt_dd,
            cublas_lt_matmul_preference_set_attribute: lt_ds,
            cublas_lt_matmul_algo_get_heuristic: lt_he,
            cublas_lt_matmul: lt_mm,
        },
    );

    {
        let ctx = CudaContext::from_parts(867, driver, None, Some(cublas), None)?;
        assert_eq!(WS_BYTES_SEEN.load(Ordering::Relaxed), 4 * MIB);
        drop(ctx);
    }

    let evs = events().lock().unwrap().clone();
    let lt_pos = evs
        .iter()
        .position(|e| e == "lt_destroy")
        .expect("lt_destroy");
    let cb_pos = evs
        .iter()
        .position(|e| e == "cublas_destroy")
        .expect("cublas_destroy");
    let first_free = evs
        .iter()
        .position(|e| e.starts_with("free:"))
        .expect("cuMemFree");
    assert!(
        lt_pos < cb_pos && cb_pos < first_free,
        "bad teardown order: {evs:?}"
    );
    assert_eq!(evs.iter().filter(|e| e.starts_with("free:")).count(), 2);
    Ok(())
}

#[test]
fn mock_cuda_muon_fast_end_to_end_and_scaled_mm_fallback_parity() -> FireResult<()> {
    let ctx = new_mock_cuda_context(868)?;
    let coeffs: [[f32; 3]; 2] = [[3.4445, -4.7750, 2.0315], [3.4445, -4.7750, 2.0315]];

    for &(rows, cols, chunk, tc_level) in &[(32usize, 64usize, 1usize, 0u8), (64, 32, 2, 2)] {
        let mat = rows * cols;
        let w0 = det_vals(mat, 3, 0.1);
        let g0 = det_vals(mat, 11, 0.2);
        let mut weights = ctx.alloc_from_bytes(&encode_floats(&w0, DType::F32))?;
        let mut mom = ctx.alloc_zeroed(mat * 4)?;
        let mut var =
            ctx.alloc_from_bytes(&encode_floats(&vec![1.0f32; rows.max(cols)], DType::F32))?;
        let grad = ctx.alloc_from_bytes(&encode_floats(&g0, DType::F32))?;
        let work_elems = required_muon_work_f32_elems(1, rows, cols, chunk, false, tc_level)?;
        let mut work = ctx.alloc_zeroed(work_elems * 4)?;

        let mut p = CudaMuonStepParams {
            weights: &mut weights,
            mom: &mut mom,
            var: &mut var,
            work: &mut work,
            grads: &[(&grad, 0)],
            start_idx: 0,
            rows,
            cols,
            mu: 0.95,
            beta: 0.95,
            lr: 0.02,
            wd: 0.01,
            coeffs: &coeffs,
            steps: 2,
            chunk,
            compact: false,
            tc_level,
            grad_scale: 1.0,
        };
        assert!(ctx.launch_muon_f32_step(&mut p)? > 0);
        let w_after = decode_floats(&weights, DType::F32);
        let v_after = decode_floats(&var, DType::F32);
        assert!(w_after.iter().all(|v| v.is_finite()));
        assert!(v_after.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(w_after.iter().zip(&w0).any(|(a, b)| (a - b).abs() > 1e-4));
    }

    let a0 = TestTensor::zeros(&ctx, &[2, 0], DType::F8E4M3Fn)?;
    let b0 = TestTensor::zeros(&ctx, &[0, 3], DType::F8E4M3Fn)?;
    let bias = TestTensor::floats(&ctx, &[3], &[1.0, -2.0, 3.5], DType::F32)?;
    let out_k0 = ctx.run_scaled_mm(
        a0.view(),
        b0.view(),
        1.0,
        1.0,
        Some(bias.view()),
        DType::F32,
        false,
    )?;
    assert_close(
        "scaled_mm k=0",
        &decode_floats(&out_k0, DType::F32),
        &[1.0, -2.0, 3.5, 1.0, -2.0, 3.5],
        1e-6,
    );

    let out_inf = ctx.run_scaled_mm(
        a0.view(),
        b0.view(),
        f32::INFINITY,
        1.0,
        None,
        DType::F32,
        false,
    )?;
    assert!(decode_floats(&out_inf, DType::F32)
        .iter()
        .all(|v| v.is_nan()));
    assert!(matches!(
        ctx.run_fp8_quantize(bias.view(), DType::F8E4M3Fn, true),
        Err(FireError::ShapeMismatch(_))
    ));
    Ok(())
}

#[test]
fn muon_bf16_arch_mismatch_recovers_in_place_to_fp16_and_latches() -> FireResult<()> {
    use super::muon_fast::use_bf16_tc;
    use crate::cuda::driver::{CUDA_R_16BF, CUDA_R_16F};

    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    static NEXT_VA: AtomicU64 = AtomicU64::new(0x7_0000_0000);
    static NEXT_FN: AtomicUsize = AtomicUsize::new(0x7100);
    static FN_MAP: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
    static NESTEROV_CALLS: AtomicUsize = AtomicUsize::new(0);
    static PACK16_BF16_ARGS: OnceLock<Mutex<Vec<i32>>> = OnceLock::new();
    static BF16_REJECTS: AtomicUsize = AtomicUsize::new(0);
    static FP16_OK: AtomicUsize = AtomicUsize::new(0);

    fn fn_map() -> &'static Mutex<HashMap<usize, String>> {
        FN_MAP.get_or_init(|| Mutex::new(HashMap::new()))
    }
    fn pack16_args() -> &'static Mutex<Vec<i32>> {
        PACK16_BF16_ARGS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn m_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let span = (sz as u64)
            .checked_next_multiple_of(256)
            .unwrap_or(256)
            .max(256);
        // SAFETY: Valid output slot.
        unsafe { *p = NEXT_VA.fetch_add(span, Ordering::Relaxed) };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn m_free(_: CuDevicePtr) -> CuResult {
        CUDA_SUCCESS
    }
    unsafe extern "system" fn m_get_fn(
        hf: *mut CuFunction,
        _: CuModule,
        name: *const c_char,
    ) -> CuResult {
        // SAFETY: Valid C string.
        let k = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        let id = NEXT_FN.fetch_add(16, Ordering::Relaxed);
        fn_map().lock().unwrap().insert(id, k);
        // SAFETY: Valid output slot.
        unsafe { *hf = id as CuFunction };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn m_launch(
        f: CuFunction,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: CuStream,
        params: *mut *mut c_void,
        _: *mut *mut c_void,
    ) -> CuResult {
        let name = fn_map()
            .lock()
            .unwrap()
            .get(&(f as usize))
            .cloned()
            .unwrap_or_default();
        if name == "fire_cuda_muon_nesterov" {
            NESTEROV_CALLS.fetch_add(1, Ordering::Relaxed);
        } else if name == "fire_cuda_muon_pack_16" && !params.is_null() {
            // SAFETY: `fire_cuda_muon_pack_16` arg[3] is `int is_bf16`.
            let slot = unsafe { *params.add(3) };
            if !slot.is_null() {
                // SAFETY: Non-null param slot points to stack `i32` argument.
                let is_bf16 = unsafe { ptr::read_unaligned(slot.cast::<i32>()) };
                pack16_args().lock().unwrap().push(is_bf16);
            }
        }
        CUDA_SUCCESS
    }
    unsafe extern "C" fn n_create(
        p: *mut NvrtcProgram,
        _: *const c_char,
        _: *const c_char,
        _: c_int,
        _: *const *const c_char,
        _: *const *const c_char,
    ) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = 0x79usize as NvrtcProgram };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ok(_: NvrtcProgram, _: c_int, _: *const *const c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_sz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 12 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_ptx(_: NvrtcProgram, buf: *mut c_char) -> NvrtcResult {
        let ptx = b".version 8\n\0";
        // SAFETY: Caller allocated 12 bytes.
        unsafe { ptr::copy_nonoverlapping(ptx.as_ptr(), buf.cast::<u8>(), ptx.len()) };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_lsz(_: NvrtcProgram, sz: *mut usize) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *sz = 0 };
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_log(_: NvrtcProgram, _: *mut c_char) -> NvrtcResult {
        NVRTC_SUCCESS
    }
    unsafe extern "C" fn n_destroy(p: *mut NvrtcProgram) -> NvrtcResult {
        // SAFETY: Valid output slot.
        unsafe { *p = ptr::null_mut() };
        NVRTC_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x7770usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_stream(_: CublasHandle, _: CuStream) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_sgemm(
        _: CublasHandle,
        _: CublasOperation,
        _: CublasOperation,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const f32,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: *mut f32,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_gemm_sb_ex(
        _: CublasHandle,
        _: c_int,
        _: c_int,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const c_void,
        _: *const c_void,
        a_type: c_int,
        _: c_int,
        _: i64,
        _: *const c_void,
        _: c_int,
        _: c_int,
        _: i64,
        _: *const c_void,
        _: *mut c_void,
        _: c_int,
        _: c_int,
        _: i64,
        _: c_int,
        _: c_int,
        _: c_int,
    ) -> CublasStatus {
        if a_type == CUDA_R_16BF {
            BF16_REJECTS.fetch_add(1, Ordering::Relaxed);
            return 8; // CUBLAS_STATUS_ARCH_MISMATCH
        }
        if a_type == CUDA_R_16F {
            FP16_OK.fetch_add(1, Ordering::Relaxed);
            return CUBLAS_STATUS_SUCCESS;
        }
        15
    }

    let _ser = LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    NESTEROV_CALLS.store(0, Ordering::Relaxed);
    BF16_REJECTS.store(0, Ordering::Relaxed);
    FP16_OK.store(0, Ordering::Relaxed);
    pack16_args().lock().unwrap().clear();

    let ord = 869usize;
    struct PropsGuard(usize);
    impl Drop for PropsGuard {
        fn drop(&mut self) {
            let _ = remove_mock_device_properties(self.0);
        }
    }
    install_mock_device_properties(CudaDeviceProperties::new(
        ord,
        "Mock A100 BF16 Reject",
        8,
        0,
        24 * 1024 * 1024 * 1024,
        108,
        1024,
        32,
    ));
    let _pg = PropsGuard(ord);

    let mut d_syms = mock_syms_1024();
    d_syms.cu_mem_alloc = m_alloc;
    d_syms.cu_mem_free = m_free;
    d_syms.cu_module_get_function = m_get_fn;
    d_syms.cu_launch_kernel = m_launch;
    let driver = Arc::new(LoadedCudaDriver::from_symbols(d_syms));
    let nvrtc = NvrtcCompiler::from_symbols(NvrtcSymbols {
        nvrtc_create_program: n_create,
        nvrtc_compile_program: n_ok,
        nvrtc_get_ptx_size: n_sz,
        nvrtc_get_ptx: n_ptx,
        nvrtc_get_program_log_size: n_lsz,
        nvrtc_get_program_log: n_log,
        nvrtc_destroy_program: n_destroy,
    });
    let cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: cb_create,
        cublas_destroy: cb_destroy,
        cublas_set_stream: Some(cb_set_stream),
        cublas_set_workspace: None,
        cublas_sgemm: cb_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: Some(cb_gemm_sb_ex),
    });
    let cache = std::env::temp_dir().join(format!("fire_muon_bf16_fb_{}", std::process::id()));
    let ctx = CudaContext::from_parts(ord, driver, Some(nvrtc), Some(cublas), Some(cache.clone()))?;
    assert!(use_bf16_tc(&ctx, true));

    let (rows, cols) = (32usize, 64usize);
    let mat = rows * cols;
    let coeffs: [[f32; 3]; 2] = [[3.4445, -4.7750, 2.0315], [3.4445, -4.7750, 2.0315]];
    let mut weights = ctx.alloc_uninit(mat * 4)?;
    let mut mom = ctx.alloc_uninit(mat * 4)?;
    let mut var = ctx.alloc_uninit(cols * 4)?;
    let grad = ctx.alloc_uninit(mat * 4)?;
    let work_elems = required_muon_work_f32_elems(1, rows, cols, 1, false, 2)?;
    let mut work = ctx.alloc_uninit(work_elems * 4)?;

    let mut params = CudaMuonStepParams {
        weights: &mut weights,
        mom: &mut mom,
        var: &mut var,
        work: &mut work,
        grads: &[(&grad, 0)],
        start_idx: 0,
        rows,
        cols,
        mu: 0.95,
        beta: 0.95,
        lr: 0.02,
        wd: 0.01,
        coeffs: &coeffs,
        steps: 2,
        chunk: 1,
        compact: false,
        tc_level: 2,
        grad_scale: 1.0,
    };
    assert!(ctx.launch_muon_f32_step(&mut params)? > 0);
    assert_eq!(NESTEROV_CALLS.load(Ordering::Relaxed), 1);
    assert!(BF16_REJECTS.load(Ordering::Relaxed) >= 1);
    assert!(FP16_OK.load(Ordering::Relaxed) >= 1);
    assert!(!use_bf16_tc(&ctx, true));
    let p_args = pack16_args().lock().unwrap().clone();
    assert!(!p_args.is_empty() && p_args.iter().all(|&v| v == 0));

    // Subsequent step must latch straight onto FP16 with zero BF16 attempts.
    let rejects_after_first = BF16_REJECTS.load(Ordering::Relaxed);
    assert!(ctx.launch_muon_f32_step(&mut params)? > 0);
    assert_eq!(BF16_REJECTS.load(Ordering::Relaxed), rejects_after_first);
    drop(ctx);
    let _ = std::fs::remove_dir_all(&cache);
    Ok(())
}

#[test]
fn cublas_state_stream_switch_reattaches_workspace_and_binds_ctx_on_drop() -> FireResult<()> {
    use crate::cuda::async_rt::{set_current_cuda_stream, CudaStream};
    use crate::cuda::pool::mock_vram::{mock_async_symbols, MOCK_ASYNC_TEST_LOCK};

    static EVENTS: OnceLock<Mutex<Vec<String>>> = OnceLock::new();
    static FAIL_RUNTIME_WS: AtomicUsize = AtomicUsize::new(0);
    static NEXT_PTR: AtomicU64 = AtomicU64::new(0x8_0000_0000);

    fn events() -> &'static Mutex<Vec<String>> {
        EVENTS.get_or_init(|| Mutex::new(Vec::new()))
    }

    unsafe extern "system" fn tr_bind(_: crate::cuda::driver::CuContext) -> CuResult {
        events().lock().unwrap().push("bind_ctx".into());
        CUDA_SUCCESS
    }
    unsafe extern "system" fn tr_alloc(p: *mut CuDevicePtr, sz: usize) -> CuResult {
        let addr = NEXT_PTR.fetch_add((sz as u64).max(256), Ordering::Relaxed);
        // SAFETY: Valid output slot.
        unsafe { *p = addr };
        CUDA_SUCCESS
    }
    unsafe extern "system" fn tr_free(p: CuDevicePtr) -> CuResult {
        events().lock().unwrap().push(format!("free:{p:#x}"));
        CUDA_SUCCESS
    }
    unsafe extern "system" fn cb_create(h: *mut CublasHandle) -> CublasStatus {
        // SAFETY: Valid output slot.
        unsafe { *h = 0x8100usize as CublasHandle };
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_destroy(_: CublasHandle) -> CublasStatus {
        events().lock().unwrap().push("cublas_destroy".into());
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_stream(_: CublasHandle, st: CuStream) -> CublasStatus {
        events()
            .lock()
            .unwrap()
            .push(format!("set_stream:{:#x}", st as usize));
        CUBLAS_STATUS_SUCCESS
    }
    unsafe extern "system" fn cb_set_ws(
        _: CublasHandle,
        _: *mut c_void,
        bytes: usize,
    ) -> CublasStatus {
        events().lock().unwrap().push(format!("set_ws:{bytes}"));
        if FAIL_RUNTIME_WS.load(Ordering::Relaxed) != 0 {
            15
        } else {
            CUBLAS_STATUS_SUCCESS
        }
    }
    unsafe extern "system" fn cb_sgemm(
        _: CublasHandle,
        _: CublasOperation,
        _: CublasOperation,
        _: c_int,
        _: c_int,
        _: c_int,
        _: *const f32,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: c_int,
        _: *const f32,
        _: *mut f32,
        _: c_int,
    ) -> CublasStatus {
        CUBLAS_STATUS_SUCCESS
    }

    struct EnvGuard(Option<String>);
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            match &self.0 {
                Some(v) => std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", v),
                None => std::env::remove_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB"),
            }
        }
    }

    let _tlock = MOCK_ASYNC_TEST_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _elock = WS_ENV_LOCK.get_or_init(|| Mutex::new(())).lock().unwrap();
    let _env = EnvGuard(std::env::var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB").ok());
    std::env::set_var("FIRE_CUDA_CUBLAS_WORKSPACE_MIB", "2");
    FAIL_RUNTIME_WS.store(0, Ordering::Relaxed);
    events().lock().unwrap().clear();

    let mut d_syms = mock_syms_1024();
    d_syms.cu_ctx_set_current = tr_bind;
    d_syms.cu_mem_alloc = tr_alloc;
    d_syms.cu_mem_free = tr_free;
    let drv = Arc::new(LoadedCudaDriver::from_symbols_with_async(
        d_syms,
        mock_async_symbols(),
    ));
    let cublas = LoadedCublas::from_symbols(CublasSymbols {
        cublas_create: cb_create,
        cublas_destroy: cb_destroy,
        cublas_set_stream: Some(cb_set_stream),
        cublas_set_workspace: Some(cb_set_ws),
        cublas_sgemm: cb_sgemm,
        cublas_sgemm_strided_batched: None,
        cublas_gemm_ex: None,
        cublas_gemm_strided_batched_ex: None,
    });

    let ord = 871usize;
    let ctx = CudaContext::from_parts(ord, Arc::clone(&drv), None, Some(cublas), None)?;
    // Init must bind default stream BEFORE initial `cublasSetWorkspace`.
    {
        let evs = events().lock().unwrap();
        let ss = evs
            .iter()
            .position(|e| e.starts_with("set_stream:"))
            .expect("init set_stream");
        let ws = evs
            .iter()
            .position(|e| e.starts_with("set_ws:"))
            .expect("init set_ws");
        assert!(ss < ws, "init set_stream must precede set_ws: {evs:?}");
    }

    let a = ctx.alloc_uninit(16)?;
    let b = ctx.alloc_uninit(16)?;
    let mut c = ctx.alloc_uninit(16)?;

    // Switch to custom stream with failing runtime `set_ws`: must re-attempt `set_ws` and NOT free!
    let custom = CudaStream::new_with_driver(ord, 0, Arc::clone(&drv))?;
    let prev = set_current_cuda_stream(custom);
    FAIL_RUNTIME_WS.store(1, Ordering::Relaxed);
    events().lock().unwrap().clear();
    ctx.cublas_sgemm_row_major(&a, &b, &mut c, 2, 2, 2, 1.0, 0.0)?;
    {
        let evs = events().lock().unwrap();
        assert!(evs.iter().any(|e| e.starts_with("set_stream:")));
        assert!(evs.iter().any(|e| e.starts_with("set_ws:")));
        assert!(
            !evs.iter().any(|e| e.starts_with("free:")),
            "runtime re-attach failure must not cuMemFree workspace: {evs:?}"
        );
    }
    let _ = set_current_cuda_stream(prev);
    drop((a, b, c));

    // Drop must bind_ctx before cublas_destroy AND bind_ctx again before freeing workspace.
    events().lock().unwrap().clear();
    drop(ctx);
    let drop_evs = events().lock().unwrap().clone();
    let cb_pos = drop_evs
        .iter()
        .position(|e| e == "cublas_destroy")
        .expect("cublas_destroy");
    let free_pos = drop_evs
        .iter()
        .position(|e| e.starts_with("free:"))
        .expect("workspace free");
    assert!(drop_evs[..cb_pos].iter().any(|e| e == "bind_ctx"));
    assert!(drop_evs[cb_pos + 1..free_pos]
        .iter()
        .any(|e| e == "bind_ctx"));
    Ok(())
}
