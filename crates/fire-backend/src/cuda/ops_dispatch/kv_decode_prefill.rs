//! 3-tier CUDA FlashAttention prefill fast path for `run_flash_attn_with_kvcache`.
//!
//! When prefilling from position 0 (`cache_seqlens == 0`) with `k_new`/`v_new` and `T_q >= 2`,
//! `launch_kv_cache_write` has already copied `(k_new, v_new)` into `k_cache[:, 0..T_q]` and
//! `v_cache[:, 0..T_q]`, so attention reads zero-copy `[B, H, T_q, D]` views directly over
//! `(q, k_new, v_new)` across SM75+ SRAM Tensor-Core FA2, cuBLAS P3, and tiled P2.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::kv_decode::read_i32_le;
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_gpu_flex_sparse::is_p3_cublas_attn_eligible;
use crate::{StorageBuffer, TensorView};

#[inline]
fn bhtd_view<'a>(v: &TensorView<'a>, shape: &'a Shape, strides: &'a Strides) -> TensorView<'a> {
    TensorView {
        buf: v.buf,
        shape,
        strides,
        offset: v.offset,
        dtype: v.dtype,
    }
}

impl CudaContext {
    fn transpose_bhtd_to_bthd(
        &self,
        out_bhtd: CudaBuffer,
        dims: [usize; 4],
        dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::try_run_kv_prefill_fast";
        let [b_dim, t_q, h_q, d_dim] = dims;
        if h_q == 1 {
            return Ok(out_bhtd);
        }
        let td = t_q
            .checked_mul(d_dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: t_q * d_dim overflow")))?;
        let htd = h_q
            .checked_mul(td)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: h*t*d overflow")))?;
        let out_sb = StorageBuffer::Cuda(out_bhtd);
        let out_bthd_sh = Shape::try_new(&[b_dim, t_q, h_q, d_dim])?;
        let out_bthd_st = Strides::new(&[htd, d_dim, td, 1]);
        self.run_contiguous_copy(TensorView {
            buf: &out_sb,
            shape: &out_bthd_sh,
            strides: &out_bthd_st,
            offset: 0,
            dtype,
        })
    }

    /// Runs a 3-tier FlashAttention prefill cascade over zero-copy `[B, H, T_q, D]` views of
    /// `(q, k_new, v_new)` when `T_q >= 2` and all cursors are `0`, returning `Ok(None)` for
    /// chunked continuations, graph capture, or unsupported shapes.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_kv_prefill_fast(
        &self,
        q: TensorView<'_>,
        k_new: Option<TensorView<'_>>,
        v_new: Option<TensorView<'_>>,
        cache_seqlens: TensorView<'_>,
        pos_buf: &CudaBuffer,
        pos_s0: usize,
        causal: bool,
        window_tokens: u64,
        scale: f32,
    ) -> FireResult<Option<CudaBuffer>> {
        let (Some(kn), Some(vn)) = (k_new, v_new) else {
            return Ok(None);
        };
        if !matches!(q.dtype, DType::F32 | DType::F16 | DType::BF16)
            || kn.dtype != q.dtype
            || vn.dtype != q.dtype
            || current_cuda_stream(self.ordinal).is_capturing()
        {
            return Ok(None);
        }
        let (qd, kd, vd) = (q.shape.dims(), kn.shape.dims(), vn.shape.dims());
        let (qs, ks, vs) = (
            q.strides.as_slice(),
            kn.strides.as_slice(),
            vn.strides.as_slice(),
        );
        if [qd.len(), kd.len(), vd.len(), qs.len(), ks.len(), vs.len()] != [4; 6] {
            return Ok(None);
        }
        let (b_dim, t_q, h_q, d_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let h_kv = kd[2];
        if t_q < 2
            || b_dim == 0
            || h_q == 0
            || h_kv == 0
            || d_dim == 0
            || !h_q.is_multiple_of(h_kv)
            || kd != [b_dim, t_q, h_kv, d_dim]
            || vd != kd
            || cache_seqlens.shape.dims() != [b_dim]
        {
            return Ok(None);
        }

        let pos_bytes = pos_buf.read_to_host_bytes()?;
        let pos_all_zero = (0..b_dim).all(|b| {
            b.checked_mul(pos_s0)
                .and_then(|off| cache_seqlens.offset.checked_add(off))
                .is_some_and(|idx| {
                    idx.checked_mul(4)
                        .and_then(|s| s.checked_add(4))
                        .is_some_and(|end| end <= pos_bytes.len())
                        && read_i32_le(&pos_bytes, idx) == 0
                })
        });
        if !pos_all_zero {
            return Ok(None);
        }

        let q_bhtd_sh = Shape::try_new(&[b_dim, h_q, t_q, d_dim])?;
        let q_bhtd_st = Strides::new(&[qs[0], qs[2], qs[1], qs[3]]);
        let kv_bhtd_sh = Shape::try_new(&[b_dim, h_kv, t_q, d_dim])?;
        let k_bhtd_st = Strides::new(&[ks[0], ks[2], ks[1], ks[3]]);
        let v_bhtd_st = Strides::new(&[vs[0], vs[2], vs[1], vs[3]]);
        let q_bhtd = bhtd_view(&q, &q_bhtd_sh, &q_bhtd_st);
        let k_bhtd = bhtd_view(&kn, &kv_bhtd_sh, &k_bhtd_st);
        let v_bhtd = bhtd_view(&vn, &kv_bhtd_sh, &v_bhtd_st);

        // When window_tokens == 0 or >= t_q, sliding window never masks any token in 0..t_q.
        let (sm, win): (u32, usize) = if !causal {
            (0, 0)
        } else if window_tokens > 0 && window_tokens < (t_q as u64) {
            (2, usize::try_from(window_tokens).unwrap_or(0))
        } else {
            (1, 0)
        };
        let dims = [b_dim, t_q, h_q, d_dim];

        if let Some((out, _)) =
            self.try_run_tc_attn_fwd_sm75(q_bhtd, k_bhtd, v_bhtd, None, sm, scale, win)?
        {
            return Ok(Some(self.transpose_bhtd_to_bthd(out, dims, q.dtype)?));
        }
        if self.has_cublas()
            && is_p3_cublas_attn_eligible(&q_bhtd, &k_bhtd, &v_bhtd, None, None, None, sm as u8)
        {
            let (out, _) =
                self.run_cublas_flash_attn_fwd_p3(q_bhtd, k_bhtd, v_bhtd, None, sm, scale, win)?;
            return Ok(Some(self.transpose_bhtd_to_bthd(out, dims, q.dtype)?));
        }
        if d_dim <= 128 && b_dim <= 65_535 && h_q <= 65_535 {
            let (out_bhtd, _) =
                self.run_flash_attn_fwd_p2(q_bhtd, k_bhtd, v_bhtd, None, sm, scale, win)?;
            return Ok(Some(self.transpose_bhtd_to_bthd(out_bhtd, dims, q.dtype)?));
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, FireResult, Shape, Strides};

    use crate::cuda::ops_dispatch::kv_decode::tests::{
        alloc_i32, assert_close, cpu_bthd_kv_attn_ref, det_f32, tv,
    };
    use crate::cuda::ops_dispatch::new_mock_cuda_context;
    use crate::cuda::pool::CudaBuffer;
    use crate::cuda::CudaContext;
    use crate::{StorageBuffer, TensorView};

    struct DevBuf {
        sb: StorageBuffer,
        sh: Shape,
        st: Strides,
        dt: DType,
    }

    impl DevBuf {
        fn new(ctx: &CudaContext, dims: &[usize], vals: &[f32], dt: DType) -> FireResult<Self> {
            let mut bytes = Vec::with_capacity(vals.len() * dt.byte_size());
            for &v in vals {
                match dt {
                    DType::F32 => bytes.extend_from_slice(&v.to_le_bytes()),
                    DType::F16 => bytes.extend_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes()),
                    other => panic!("unsupported test dtype {other}"),
                }
            }
            let sh = Shape::new(dims);
            let st = Strides::contiguous(&sh);
            let sb = StorageBuffer::Cuda(ctx.alloc_from_bytes(&bytes)?);
            Ok(Self { sb, sh, st, dt })
        }

        fn zeros(ctx: &CudaContext, dims: &[usize], dt: DType) -> FireResult<Self> {
            let sh = Shape::new(dims);
            let st = Strides::contiguous(&sh);
            let sb = StorageBuffer::Cuda(ctx.alloc_zeroed(sh.numel() * dt.byte_size())?);
            Ok(Self { sb, sh, st, dt })
        }

        fn view(&self) -> TensorView<'_> {
            tv(&self.sb, &self.sh, &self.st, 0, self.dt)
        }
    }

    fn quant_vals(len: usize, seed: u64, dt: DType) -> Vec<f32> {
        det_f32(len, seed, 0.4)
            .into_iter()
            .map(|v| match dt {
                DType::F32 => v,
                DType::F16 => DType::f16_bits_to_f32(DType::f32_to_f16_bits(v)),
                other => panic!("unsupported test dtype {other}"),
            })
            .collect()
    }

    fn decode_float(buf: &CudaBuffer, dt: DType) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("read host bytes");
        match dt {
            DType::F32 => bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
            DType::F16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .map(|b| DType::f16_bits_to_f32(u16::from_le_bytes(b)))
                .collect(),
            other => panic!("unsupported test dtype {other}"),
        }
    }

    fn scatter_cache(dst: &mut [f32], src: &[f32], pos: &[i32], dims: [usize; 4], tmax: usize) {
        let [_, t_q, h_kv, d] = dims;
        for (b, &p) in pos.iter().enumerate() {
            for t in 0..t_q {
                for h in 0..h_kv {
                    let s = ((b * t_q + t) * h_kv + h) * d;
                    let o = ((b * tmax + p as usize + t) * h_kv + h) * d;
                    dst[o..o + d].copy_from_slice(&src[s..s + d]);
                }
            }
        }
    }

    fn kv_run(c: &CudaContext, v: [TensorView<'_>; 6], win: i64, s: f32) -> FireResult<CudaBuffer> {
        c.run_flash_attn_with_kvcache(v[0], v[1], v[2], Some(v[3]), Some(v[4]), v[5], true, win, s)
    }

    fn kv_fast(
        c: &CudaContext,
        v: [TensorView<'_>; 4],
        p: &StorageBuffer,
        w: u64,
        s: f32,
    ) -> FireResult<Option<CudaBuffer>> {
        let StorageBuffer::Cuda(pb) = p else {
            panic!("expected CUDA buffer");
        };
        c.try_run_kv_prefill_fast(v[0], Some(v[1]), Some(v[2]), v[3], pb, 1, true, w, s)
    }

    fn kv_ref(qkv: [&[f32]; 3], dims: [usize; 5], pos: &[i32], win: i64, scale: f32) -> Vec<f32> {
        cpu_bthd_kv_attn_ref(qkv[0], qkv[1], qkv[2], dims, pos, dims[1], true, win, scale)
    }

    #[test]
    fn kv_prefill_fast_partial_cache_causal_window_gqa_f32_f16_and_decode() -> FireResult<()> {
        let ctx = new_mock_cuda_context(964)?;
        let (b, t_q, t_max, d) = (2usize, 48usize, 128usize, 32usize);
        let scale = (d as f32).recip().sqrt();
        let (pos_sh, pos_st) = (Shape::new(&[b]), Strides::new(&[1]));
        let (p0_sb, p1_sb) = (alloc_i32(&ctx, &[0, 0])?, alloc_i32(&ctx, &[48, 48])?);
        let p0_v = tv(&p0_sb, &pos_sh, &pos_st, 0, DType::I32);
        let p1_v = tv(&p1_sb, &pos_sh, &pos_st, 0, DType::I32);

        for (h_q, h_kv) in [(4usize, 4usize), (6, 2)] {
            for win in [-1i64, 8] {
                for dt in [DType::F32, DType::F16] {
                    let atol = if dt == DType::F32 { 1e-5 } else { 2e-3 };
                    let qv = quant_vals(b * t_q * h_q * d, 11, dt);
                    let kv = quant_vals(b * t_q * h_kv * d, 22, dt);
                    let vv = quant_vals(b * t_q * h_kv * d, 33, dt);
                    let kc = DevBuf::zeros(&ctx, &[b, t_max, h_kv, d], dt)?;
                    let vc = DevBuf::zeros(&ctx, &[b, t_max, h_kv, d], dt)?;
                    let q = DevBuf::new(&ctx, &[b, t_q, h_q, d], &qv, dt)?;
                    let kn = DevBuf::new(&ctx, &[b, t_q, h_kv, d], &kv, dt)?;
                    let vn = DevBuf::new(&ctx, &[b, t_q, h_kv, d], &vv, dt)?;
                    let wt = if win >= 0 { (win as u64) + 1 } else { 0 };
                    let fv = [q.view(), kn.view(), vn.view(), p0_v];
                    let fast = kv_fast(&ctx, fv, &p0_sb, wt, scale)?
                        .expect("t_q < t_max at pos=0 must hit fast prefill");
                    let v0 = [q.view(), kc.view(), vc.view(), kn.view(), vn.view(), p0_v];
                    let out = kv_run(&ctx, v0, win, scale)?;
                    let mut kc_ref = vec![0.0; b * t_max * h_kv * d];
                    let mut vc_ref = vec![0.0; b * t_max * h_kv * d];
                    scatter_cache(&mut kc_ref, &kv, &[0, 0], [b, t_q, h_kv, d], t_max);
                    scatter_cache(&mut vc_ref, &vv, &[0, 0], [b, t_q, h_kv, d], t_max);
                    let d_p = [b, t_q, t_max, h_q, h_kv];
                    let exp = kv_ref([&qv, &kc_ref, &vc_ref], d_p, &[0, 0], win, scale);
                    let tag = format!("prefill h={h_q}/{h_kv} win={win} dt={dt}");
                    assert_close(&tag, &decode_float(&fast, dt), &exp, atol);
                    assert_close(&tag, &decode_float(&out, dt), &exp, atol);

                    // Follow-up t_q=1 decode at pos=[48, 48] verifies k_cache/v_cache population.
                    let q1v = quant_vals(b * h_q * d, 44, dt);
                    let k1v = quant_vals(b * h_kv * d, 55, dt);
                    let v1v = quant_vals(b * h_kv * d, 66, dt);
                    scatter_cache(&mut kc_ref, &k1v, &[48, 48], [b, 1, h_kv, d], t_max);
                    scatter_cache(&mut vc_ref, &v1v, &[48, 48], [b, 1, h_kv, d], t_max);
                    let q1 = DevBuf::new(&ctx, &[b, 1, h_q, d], &q1v, dt)?;
                    let k1 = DevBuf::new(&ctx, &[b, 1, h_kv, d], &k1v, dt)?;
                    let v1 = DevBuf::new(&ctx, &[b, 1, h_kv, d], &v1v, dt)?;
                    let vd = [q1.view(), kc.view(), vc.view(), k1.view(), v1.view(), p1_v];
                    let dec = kv_run(&ctx, vd, win, scale)?;
                    let d_d = [b, 1, t_max, h_q, h_kv];
                    let exp_d = kv_ref([&q1v, &kc_ref, &vc_ref], d_d, &[48, 48], win, scale);
                    assert_close(
                        &format!("decode {tag}"),
                        &decode_float(&dec, dt),
                        &exp_d,
                        atol,
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn kv_prefill_fast_strided_qkv_and_nonzero_pos_fallback() -> FireResult<()> {
        let ctx = new_mock_cuda_context(965)?;
        let (b, t_q, t_max, h_q, h_kv, d) = (2usize, 48usize, 128usize, 6usize, 2usize, 32usize);
        let (h_tot, scale) = (h_q + 2 * h_kv, (d as f32).recip().sqrt());
        let (pos_sh, pos_st) = (Shape::new(&[b]), Strides::new(&[1]));
        let (q_sh, kv_sh) = (
            Shape::new(&[b, t_q, h_q, d]),
            Shape::new(&[b, t_q, h_kv, d]),
        );
        let packed_st = Strides::new(&[t_q * h_tot * d, h_tot * d, d, 1]);
        let p0_sb = alloc_i32(&ctx, &[0, 0])?;
        let p0_v = tv(&p0_sb, &pos_sh, &pos_st, 0, DType::I32);

        for dt in [DType::F32, DType::F16] {
            let atol = if dt == DType::F32 { 1e-5 } else { 2e-3 };
            let qkv = quant_vals(b * t_q * h_tot * d, 77, dt);
            let qkv_d = DevBuf::new(&ctx, &[b, t_q, h_tot, d], &qkv, dt)?;
            let (mut qd, mut kd, mut vd) = (Vec::new(), Vec::new(), Vec::new());
            for bi in 0..b {
                for ti in 0..t_q {
                    let r = (bi * t_q + ti) * h_tot * d;
                    qd.extend_from_slice(&qkv[r..r + h_q * d]);
                    kd.extend_from_slice(&qkv[r + h_q * d..r + (h_q + h_kv) * d]);
                    vd.extend_from_slice(&qkv[r + (h_q + h_kv) * d..r + h_tot * d]);
                }
            }
            let mut kc_ref = vec![0.0; b * t_max * h_kv * d];
            let mut vc_ref = vec![0.0; b * t_max * h_kv * d];
            scatter_cache(&mut kc_ref, &kd, &[0, 0], [b, t_q, h_kv, d], t_max);
            scatter_cache(&mut vc_ref, &vd, &[0, 0], [b, t_q, h_kv, d], t_max);
            let kc = DevBuf::zeros(&ctx, &[b, t_max, h_kv, d], dt)?;
            let vc = DevBuf::zeros(&ctx, &[b, t_max, h_kv, d], dt)?;
            let q_v = tv(&qkv_d.sb, &q_sh, &packed_st, 0, dt);
            let k_v = tv(&qkv_d.sb, &kv_sh, &packed_st, h_q * d, dt);
            let v_v = tv(&qkv_d.sb, &kv_sh, &packed_st, (h_q + h_kv) * d, dt);
            assert!(kv_fast(&ctx, [q_v, k_v, v_v, p0_v], &p0_sb, 9, scale)?.is_some());
            let out = kv_run(&ctx, [q_v, kc.view(), vc.view(), k_v, v_v, p0_v], 8, scale)?;
            let dims = [b, t_q, t_max, h_q, h_kv];
            let exp = kv_ref([&qd, &kc_ref, &vc_ref], dims, &[0, 0], 8, scale);
            assert_close(
                &format!("strided {dt}"),
                &decode_float(&out, dt),
                &exp,
                atol,
            );
        }

        // Non-zero pos=[0, 4] skips fast prefill (`Ok(None)`) and matches fire_cuda_kv_prefill_fwd.
        let (t_c, seqlens) = (16usize, [0i32, 4i32]);
        let mut kc_i = det_f32(b * t_max * h_kv * d, 88, 0.3);
        let mut vc_i = det_f32(b * t_max * h_kv * d, 99, 0.3);
        let kc = DevBuf::new(&ctx, &[b, t_max, h_kv, d], &kc_i, DType::F32)?;
        let vc = DevBuf::new(&ctx, &[b, t_max, h_kv, d], &vc_i, DType::F32)?;
        let qv = det_f32(b * t_c * h_q * d, 111, 0.4);
        let kv = det_f32(b * t_c * h_kv * d, 122, 0.4);
        let vv = det_f32(b * t_c * h_kv * d, 133, 0.4);
        let q = DevBuf::new(&ctx, &[b, t_c, h_q, d], &qv, DType::F32)?;
        let kn = DevBuf::new(&ctx, &[b, t_c, h_kv, d], &kv, DType::F32)?;
        let vn = DevBuf::new(&ctx, &[b, t_c, h_kv, d], &vv, DType::F32)?;
        let pn_sb = alloc_i32(&ctx, &seqlens)?;
        let pn_v = tv(&pn_sb, &pos_sh, &pos_st, 0, DType::I32);
        let fv = [q.view(), kn.view(), vn.view(), pn_v];
        assert!(kv_fast(&ctx, fv, &pn_sb, 0, scale)?.is_none());
        let vs = [q.view(), kc.view(), vc.view(), kn.view(), vn.view(), pn_v];
        let out = kv_run(&ctx, vs, 8, scale)?;
        scatter_cache(&mut kc_i, &kv, &seqlens, [b, t_c, h_kv, d], t_max);
        scatter_cache(&mut vc_i, &vv, &seqlens, [b, t_c, h_kv, d], t_max);
        let dims = [b, t_c, t_max, h_q, h_kv];
        let exp = kv_ref([&qv, &kc_i, &vc_i], dims, &seqlens, 8, scale);
        assert_close("nonzero pos", &decode_float(&out, DType::F32), &exp, 1e-5);
        Ok(())
    }
}
