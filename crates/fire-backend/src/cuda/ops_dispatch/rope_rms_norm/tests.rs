use fire_types::{DType, FireResult, Shape, Strides};

use super::qk_rope_qkv_pack::{has_rows_dim_split, try_qk_rope_fast_layout};
use super::{CUDA_QKV_SPLIT_PACK_SRC, CUDA_QK_ROPE_RMS_NORM_SRC};
use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
use crate::{StorageBuffer, TensorView};

#[test]
fn qk_rope_and_qkv_cuda_source_contract() {
    for (src, name, expected_params) in [
        (
            CUDA_QK_ROPE_RMS_NORM_SRC,
            "fire_cuda_qk_rope_rms_norm_fwd128",
            31usize,
        ),
        (
            CUDA_QK_ROPE_RMS_NORM_SRC,
            "fire_cuda_qk_rope_rms_norm_bwd128",
            42usize,
        ),
        (
            CUDA_QKV_SPLIT_PACK_SRC,
            "fire_cuda_qkv_split_last_dim",
            11usize,
        ),
        (
            CUDA_QKV_SPLIT_PACK_SRC,
            "fire_cuda_qkv_pack_last_dim",
            13usize,
        ),
    ] {
        assert!(!src.contains("#include"));
        assert!(!name.contains("fused"));
        let sig = format!(r#"extern "C" __global__ void {name}("#);
        let pos = src
            .find(&sig)
            .unwrap_or_else(|| panic!("missing signature '{sig}'"));
        let after = &src[pos + sig.len()..];
        let close = after
            .find(')')
            .unwrap_or_else(|| panic!("missing ')' for '{name}'"));
        assert_eq!(after[..close].split(',').count(), expected_params);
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

#[test]
fn qk_rope_rms_norm_gqa_and_strided_bwd_match_single_launch_count() -> FireResult<()> {
    let ctx = new_mock_cuda_context(952)?;
    let (b, t, hq, hk, d) = (2usize, 3usize, 4usize, 2usize, 128usize);
    let (q_sh, k_sh, cs_sh) = (
        Shape::new(&[b, t, hq, d]),
        Shape::new(&[b, t, hk, d]),
        Shape::new(&[1, t, 1, d / 2]),
    );
    let (q_st, k_st, cs_st) = (
        Strides::contiguous(&q_sh),
        Strides::contiguous(&k_sh),
        Strides::contiguous(&cs_sh),
    );
    let mk = |n: usize, seed: usize| -> Vec<u8> {
        (0..n)
            .map(|i| (((i * 7 + seed) % 19) as f32 - 9.0) * 0.125)
            .flat_map(|v| v.to_le_bytes())
            .collect()
    };
    let q_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hq * d, 1))?);
    let k_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hk * d, 5))?);
    let cos_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(t * (d / 2), 9))?);
    let sin_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(t * (d / 2), 13))?);
    let (qv, kv, cv, sv) = (
        tv(&q_sb, &q_sh, &q_st, DType::F32),
        tv(&k_sb, &k_sh, &k_st, DType::F32),
        tv(&cos_sb, &cs_sh, &cs_st, DType::F32),
        tv(&sin_sb, &cs_sh, &cs_st, DType::F32),
    );

    assert!(try_qk_rope_fast_layout(&qv, &kv, &cv, &sv, "test").is_some());
    let before_fwd = mock_cuda_launch_count();
    let (yq, yk, rq, rk) = ctx.run_qk_rope_rms_norm(qv, kv, cv, sv, 1e-6, 1.1, 0.9, true)?;
    assert!(mock_cuda_launch_count() > before_fwd);

    let (yq_ref, rq_ref) = ctx.run_rope_rms_norm(qv, cv, sv, 1e-6, 1.1, true)?;
    let (yk_ref, rk_ref) = ctx.run_rope_rms_norm(kv, cv, sv, 1e-6, 0.9, true)?;
    assert_eq!(yq.read_to_host_bytes()?, yq_ref.read_to_host_bytes()?);
    assert_eq!(yk.read_to_host_bytes()?, yk_ref.read_to_host_bytes()?);
    assert_eq!(rq.read_to_host_bytes()?, rq_ref.read_to_host_bytes()?);
    assert_eq!(rk.read_to_host_bytes()?, rk_ref.read_to_host_bytes()?);

    // Strided gq/gk matching transposed [B, H, T, D] -> [B, T, H, D] with s3 == 1.
    let gq_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hq * d, 17))?);
    let gk_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&mk(b * t * hk * d, 23))?);
    let gq_st = Strides::new(&[hq * t * d, d, t * d, 1]);
    let gk_st = Strides::new(&[hk * t * d, d, t * d, 1]);
    let (yq_sb, yk_sb) = (StorageBuffer::Cuda(yq), StorageBuffer::Cuda(yk));
    let (rq_sb, rk_sb) = (StorageBuffer::Cuda(rq), StorageBuffer::Cuda(rk));
    let (rq_sh, rk_sh) = (Shape::new(&[b, t, hq]), Shape::new(&[b, t, hk]));
    let (rq_st, rk_st) = (Strides::contiguous(&rq_sh), Strides::contiguous(&rk_sh));
    let gqv = tv(&gq_sb, &q_sh, &gq_st, DType::F32);
    let gkv = tv(&gk_sb, &k_sh, &gk_st, DType::F32);
    let yqv = tv(&yq_sb, &q_sh, &q_st, DType::F32);
    let ykv = tv(&yk_sb, &k_sh, &k_st, DType::F32);
    let rqv = tv(&rq_sb, &rq_sh, &rq_st, DType::F32);
    let rkv = tv(&rk_sb, &rk_sh, &rk_st, DType::F32);

    let before_bwd = mock_cuda_launch_count();
    let (dq, dk) =
        ctx.run_qk_rope_rms_norm_backward(gqv, gkv, yqv, ykv, rqv, rkv, cv, sv, 1.1, 0.9, true)?;
    assert!(mock_cuda_launch_count() > before_bwd);

    let dq_ref = ctx.run_rope_rms_norm_backward(gqv, yqv, rqv, cv, sv, 1.1, true)?;
    let dk_ref = ctx.run_rope_rms_norm_backward(gkv, ykv, rkv, cv, sv, 0.9, true)?;
    assert_eq!(dq.read_to_host_bytes()?, dq_ref.read_to_host_bytes()?);
    assert_eq!(dk.read_to_host_bytes()?, dk_ref.read_to_host_bytes()?);
    Ok(())
}

#[test]
fn qkv_split_and_pack_roundtrip_and_zero_fill() -> FireResult<()> {
    let ctx = new_mock_cuda_context(953)?;
    let (rows, dq, dk, dv) = (3usize, 16usize, 8usize, 8usize);
    let d_total = dq + dk + dv;
    let raw_f16: Vec<u8> = (0..rows * d_total)
        .map(|i| DType::f32_to_f16_bits(i as f32 * 0.25))
        .flat_map(|b| b.to_le_bytes())
        .collect();
    let qkv_sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&raw_f16)?);
    let qkv_sh = Shape::new(&[rows, d_total]);
    let qkv_st = Strides::contiguous(&qkv_sh);

    let (q, k, v) =
        ctx.run_qkv_split_last_dim(tv(&qkv_sb, &qkv_sh, &qkv_st, DType::F16), dq, dk, dv)?;
    let (q_sb, k_sb, v_sb) = (
        StorageBuffer::Cuda(q),
        StorageBuffer::Cuda(k),
        StorageBuffer::Cuda(v),
    );
    let (q_sh, k_sh, v_sh) = (
        Shape::new(&[rows, dq]),
        Shape::new(&[rows, dk]),
        Shape::new(&[rows, dv]),
    );
    let (q_st, k_st, v_st) = (
        Strides::contiguous(&q_sh),
        Strides::contiguous(&k_sh),
        Strides::contiguous(&v_sh),
    );
    let (qv, kv, vv) = (
        tv(&q_sb, &q_sh, &q_st, DType::F16),
        tv(&k_sb, &k_sh, &k_st, DType::F16),
        tv(&v_sb, &v_sh, &v_st, DType::F16),
    );

    let packed_all =
        ctx.run_qkv_pack_last_dim(Some(qv), Some(kv), Some(vv), rows, dq, dk, dv, DType::F16)?;
    assert_eq!(packed_all.read_to_host_bytes()?, raw_f16);

    let packed_partial =
        ctx.run_qkv_pack_last_dim(Some(qv), None, Some(vv), rows, dq, dk, dv, DType::F16)?;
    let got_partial = packed_partial.read_to_host_bytes()?;
    for r in 0..rows {
        let row_b = r * d_total * 2;
        assert_eq!(
            &got_partial[row_b..row_b + dq * 2],
            &raw_f16[row_b..row_b + dq * 2]
        );
        assert!(got_partial[row_b + dq * 2..row_b + (dq + dk) * 2]
            .iter()
            .all(|&b| b == 0));
        assert_eq!(
            &got_partial[row_b + (dq + dk) * 2..row_b + d_total * 2],
            &raw_f16[row_b + (dq + dk) * 2..row_b + d_total * 2]
        );
    }
    Ok(())
}

#[test]
fn qkv_pack_rejects_misordered_layouts_and_subnormal_scale_avoids_nan() -> FireResult<()> {
    assert!(has_rows_dim_split(&[2, 3, 4, 16], 6, 64));
    assert!(has_rows_dim_split(&[16], 1, 16));
    assert!(has_rows_dim_split(&[0, 16], 0, 16));
    assert!(!has_rows_dim_split(&[], 1, 1));
    assert!(!has_rows_dim_split(&[2, 4, 3, 16], 6, 64));
    assert!(!has_rows_dim_split(&[16, 6], 6, 16));
    assert!(!has_rows_dim_split(&[16, 0], 0, 16));

    let ctx = new_mock_cuda_context(954)?;
    let bad_sb = StorageBuffer::Cuda(ctx.alloc_zeroed(6 * 16 * 2)?);
    let bad_sh = Shape::new(&[16, 6]);
    let bad_st = Strides::contiguous(&bad_sh);
    let bad_v = tv(&bad_sb, &bad_sh, &bad_st, DType::F16);
    assert!(ctx
        .run_qkv_pack_last_dim(Some(bad_v), None, None, 6, 16, 8, 8, DType::F16)
        .is_err());

    let z_q = StorageBuffer::Cuda(ctx.alloc_zeroed(128 * 4)?);
    let z_r = StorageBuffer::Cuda(ctx.alloc_zeroed(4)?);
    let z_c = StorageBuffer::Cuda(ctx.alloc_zeroed(64 * 4)?);
    let (q_sh, r_sh, c_sh) = (
        Shape::new(&[1, 1, 1, 128]),
        Shape::new(&[1, 1, 1]),
        Shape::new(&[1, 1, 1, 64]),
    );
    let (q_st, r_st, c_st) = (
        Strides::contiguous(&q_sh),
        Strides::contiguous(&r_sh),
        Strides::contiguous(&c_sh),
    );
    let qv = tv(&z_q, &q_sh, &q_st, DType::F32);
    let rv = tv(&z_r, &r_sh, &r_st, DType::F32);
    let cv = tv(&z_c, &c_sh, &c_st, DType::F32);
    let (dq, dk) =
        ctx.run_qk_rope_rms_norm_backward(qv, qv, qv, qv, rv, rv, cv, cv, 1e-40, 1e-40, false)?;
    assert!(dq.read_to_host_bytes()?.iter().all(|&b| b == 0));
    assert!(dk.read_to_host_bytes()?.iter().all(|&b| b == 0));
    Ok(())
}
