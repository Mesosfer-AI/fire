//! Native CUDA KV-cache attention (`run_flash_attn_with_kvcache`) and zero-copy strided
//! Split-K Flash-Decoding (`try_run_strided_decode_sdpa`).

#[path = "kv_decode_kernels.rs"]
mod kv_decode_kernels;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use self::kv_decode_kernels::{CUDA_KV_CACHE_WRITE_SRC, CUDA_KV_DECODE_ATTN_SRC};
use super::mock_math::{load_float_elem, store_float_elem, write_f32_le};
use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_strided, is_mock_cuda,
    validate_strided_cuda_bounds, BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

const BLOCK_DECODE: u32 = 128;
const BLOCK_COMBINE: u32 = 32;
const DECODE_TARGET_CTAS: usize = 64;
const DECODE_MIN_K_PER_SPLIT: usize = 64;
const DECODE_MAX_SPLITS: usize = 32;

#[inline]
fn read_i32_le(buf: &[u8], idx: usize) -> i32 {
    let s = idx.saturating_mul(4);
    buf.get(s..s + 4)
        .map_or(0, |b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

#[inline]
fn fill_u64_args(dst: &mut [*mut std::ffi::c_void], vals: &mut [u64]) {
    for (slot, val) in dst.iter_mut().zip(vals.iter_mut()) {
        *slot = arg_ptr(val);
    }
}

#[inline]
fn norm_strides4(dims: [usize; 4], st: &[usize], unit_last_if_one: bool) -> [usize; 4] {
    [
        if dims[0] <= 1 { 0 } else { st[0] },
        if dims[1] <= 1 { 0 } else { st[1] },
        if dims[2] <= 1 { 0 } else { st[2] },
        if dims[3] <= 1 {
            usize::from(unit_last_if_one)
        } else {
            st[3]
        },
    ]
}

#[inline]
fn idx4(off: usize, b: usize, t: usize, h: usize, d: usize, st: [usize; 4]) -> usize {
    off + b * st[0] + t * st[1] + h * st[2] + d * st[3]
}

#[inline]
pub(crate) fn choose_decode_splits(batch: usize, num_heads: usize, max_seq_k: usize) -> usize {
    if max_seq_k <= DECODE_MIN_K_PER_SPLIT {
        return 1;
    }
    let bh = batch.saturating_mul(num_heads).max(1);
    let by_sm = DECODE_TARGET_CTAS.div_ceil(bh);
    let by_len = max_seq_k / DECODE_MIN_K_PER_SPLIT;
    by_sm.min(by_len).clamp(1, DECODE_MAX_SPLITS)
}

#[inline]
fn clamp_end_k(pos_b: i32, added_len: usize, t_max: usize) -> usize {
    (i128::from(pos_b) + (added_len as i128)).clamp(0, t_max as i128) as usize
}

struct MockRowSpec<'a> {
    q_bytes: &'a [u8],
    k_bytes: &'a [u8],
    v_bytes: &'a [u8],
    q_base: usize,
    q_sd: usize,
    k_bh_base: usize,
    k_st: usize,
    k_sd: usize,
    v_bh_base: usize,
    v_st: usize,
    v_sd: usize,
    start_k: usize,
    end_k: usize,
    head_dim: usize,
    scale: f32,
    dtype_code: i32,
}

fn mock_attend_row(
    spec: &MockRowSpec<'_>,
    out_host: &mut [u8],
    out_base: usize,
    lse_host: Option<(&mut [u8], usize)>,
) {
    if spec.start_k >= spec.end_k {
        for d in 0..spec.head_dim {
            store_float_elem(out_host, out_base + d, spec.dtype_code, 0.0);
        }
        if let Some((lse_buf, lse_idx)) = lse_host {
            write_f32_le(lse_buf, lse_idx, f32::NEG_INFINITY);
        }
        return;
    }

    let mut scores = Vec::with_capacity(spec.end_k - spec.start_k);
    let mut m = f32::NEG_INFINITY;
    let mut any_valid = false;
    for ki in spec.start_k..spec.end_k {
        let k_row = spec.k_bh_base + ki * spec.k_st;
        let mut dot = 0.0f32;
        for d in 0..spec.head_dim {
            let qv = load_float_elem(spec.q_bytes, spec.q_base + d * spec.q_sd, spec.dtype_code);
            let kv = load_float_elem(spec.k_bytes, k_row + d * spec.k_sd, spec.dtype_code);
            dot += qv * kv;
        }
        let s = dot * spec.scale;
        if s.is_infinite() && s.is_sign_negative() {
            scores.push(f32::NEG_INFINITY);
        } else {
            if !any_valid {
                m = s;
                any_valid = true;
            } else if m.is_nan() || s.is_nan() {
                m += s;
            } else if s > m {
                m = s;
            }
            scores.push(s);
        }
    }

    if !any_valid {
        for d in 0..spec.head_dim {
            store_float_elem(out_host, out_base + d, spec.dtype_code, 0.0);
        }
        if let Some((lse_buf, lse_idx)) = lse_host {
            write_f32_le(lse_buf, lse_idx, f32::NEG_INFINITY);
        }
        return;
    }

    let mut sum_e = 0.0f32;
    let mut acc = vec![0.0f32; spec.head_dim];
    for (idx, &s) in scores.iter().enumerate() {
        if s.is_infinite() && s.is_sign_negative() {
            continue;
        }
        let p = (s - m).exp();
        sum_e += p;
        let v_row = spec.v_bh_base + (spec.start_k + idx) * spec.v_st;
        for (d, slot) in acc.iter_mut().enumerate() {
            *slot += p * load_float_elem(spec.v_bytes, v_row + d * spec.v_sd, spec.dtype_code);
        }
    }

    let valid_out = sum_e > 0.0 || sum_e.is_nan() || m.is_nan();
    let inv = if valid_out { 1.0f32 / sum_e } else { 0.0f32 };
    for (d, &val) in acc.iter().enumerate() {
        let ov = if valid_out { val * inv } else { 0.0f32 };
        store_float_elem(out_host, out_base + d, spec.dtype_code, ov);
    }
    if let Some((lse_buf, lse_idx)) = lse_host {
        let lse_v = if valid_out {
            m + sum_e.ln()
        } else {
            f32::NEG_INFINITY
        };
        write_f32_le(lse_buf, lse_idx, lse_v);
    }
}

struct DecodeSplitKParams<'a> {
    q_buf: &'a CudaBuffer,
    k_buf: &'a CudaBuffer,
    v_buf: &'a CudaBuffer,
    pos_buf: Option<&'a CudaBuffer>,
    q_off: usize,
    k_off: usize,
    v_off: usize,
    pos_off: usize,
    q_st: [usize; 3],
    k_st: [usize; 4],
    v_st: [usize; 4],
    pos_s0: usize,
    out_sb: usize,
    out_sh: usize,
    t_max: usize,
    added_len: usize,
    window_tokens: u64,
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    scale: f32,
    dtype_code: i32,
    elem_bytes: usize,
    want_lse: bool,
}

impl CudaContext {
    #[allow(clippy::too_many_arguments)]
    fn launch_kv_cache_write(
        &self,
        kn_buf: &CudaBuffer,
        vn_buf: &CudaBuffer,
        kc_buf: &CudaBuffer,
        vc_buf: &CudaBuffer,
        pos_buf: &CudaBuffer,
        kn: &TensorView<'_>,
        vn: &TensorView<'_>,
        kc: &TensorView<'_>,
        vc: &TensorView<'_>,
        pos_off: usize,
        pos_s0: usize,
        dims: [usize; 5],
        elem_bytes: usize,
        op: &str,
    ) -> FireResult<()> {
        let [b_dim, t_q, t_max, h_kv, d_dim] = dims;
        let total = b_dim
            .checked_mul(t_q)
            .and_then(|v| v.checked_mul(h_kv))
            .and_then(|v| v.checked_mul(d_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: kv_write numel overflow")))?;
        if total == 0 || t_max == 0 {
            return Ok(());
        }
        let kn_st = norm_strides4([b_dim, t_q, h_kv, d_dim], kn.strides.as_slice(), false);
        let vn_st = norm_strides4([b_dim, t_q, h_kv, d_dim], vn.strides.as_slice(), false);
        let kc_st = norm_strides4([b_dim, t_max, h_kv, d_dim], kc.strides.as_slice(), false);
        let vc_st = norm_strides4([b_dim, t_max, h_kv, d_dim], vc.strides.as_slice(), false);

        let u64v = |v: usize, nm: &str| checked_u64(v, op, nm);
        let mut u: [u64; 32] = [
            kn_buf.device_ptr(),
            vn_buf.device_ptr(),
            kc_buf.device_ptr(),
            vc_buf.device_ptr(),
            pos_buf.device_ptr(),
            u64v(kn.offset, "kn_off")?,
            u64v(vn.offset, "vn_off")?,
            u64v(kc.offset, "kc_off")?,
            u64v(vc.offset, "vc_off")?,
            u64v(pos_off, "pos_off")?,
            u64v(b_dim, "b_dim")?,
            u64v(t_q, "t_q")?,
            u64v(t_max, "t_max")?,
            u64v(h_kv, "h_kv")?,
            u64v(d_dim, "d_dim")?,
            u64v(kn_st[0], "kn_s0")?,
            u64v(kn_st[1], "kn_s1")?,
            u64v(kn_st[2], "kn_s2")?,
            u64v(kn_st[3], "kn_s3")?,
            u64v(vn_st[0], "vn_s0")?,
            u64v(vn_st[1], "vn_s1")?,
            u64v(vn_st[2], "vn_s2")?,
            u64v(vn_st[3], "vn_s3")?,
            u64v(kc_st[0], "kc_s0")?,
            u64v(kc_st[1], "kc_s1")?,
            u64v(kc_st[2], "kc_s2")?,
            u64v(kc_st[3], "kc_s3")?,
            u64v(vc_st[0], "vc_s0")?,
            u64v(vc_st[1], "vc_s1")?,
            u64v(vc_st[2], "vc_s2")?,
            u64v(vc_st[3], "vc_s3")?,
            u64v(pos_s0, "pos_s0")?,
        ];
        let mut eb_u32 = checked_u32(elem_bytes, op, "elem_bytes")?;
        let mut args = [std::ptr::null_mut(); 33];
        fill_u64_args(&mut args[..32], &mut u);
        args[32] = arg_ptr(&mut eb_u32);

        let grid = grid_1d_strided(total, op)?;
        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_kv_cache_write` (33 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_kv_cache_write",
                CUDA_KV_CACHE_WRITE_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let pos_bytes = pos_buf.read_to_host_bytes()?;
            let kn_bytes = kn_buf.read_to_host_bytes()?;
            let vn_bytes = vn_buf.read_to_host_bytes()?;
            let shared_kv = kc_buf.device_ptr() == vc_buf.device_ptr();
            let mut kc_bytes = kc_buf.read_to_host_bytes()?;
            let mut vc_bytes = if shared_kv {
                Vec::new()
            } else {
                vc_buf.read_to_host_bytes()?
            };
            for b in 0..b_dim {
                let pos_b = read_i32_le(&pos_bytes, pos_off + b * pos_s0);
                if pos_b < 0 {
                    continue;
                }
                let pos_u = pos_b as usize;
                for t in 0..t_q {
                    let Some(dst_t) = pos_u.checked_add(t) else {
                        continue;
                    };
                    if dst_t >= t_max {
                        continue;
                    }
                    for h in 0..h_kv {
                        for d in 0..d_dim {
                            let ks = idx4(kn.offset, b, t, h, d, kn_st) * elem_bytes;
                            let vs = idx4(vn.offset, b, t, h, d, vn_st) * elem_bytes;
                            let kd = idx4(kc.offset, b, dst_t, h, d, kc_st) * elem_bytes;
                            let vd = idx4(vc.offset, b, dst_t, h, d, vc_st) * elem_bytes;
                            kc_bytes[kd..kd + elem_bytes]
                                .copy_from_slice(&kn_bytes[ks..ks + elem_bytes]);
                            let v_dst_buf = if shared_kv {
                                &mut kc_bytes
                            } else {
                                &mut vc_bytes
                            };
                            v_dst_buf[vd..vd + elem_bytes]
                                .copy_from_slice(&vn_bytes[vs..vs + elem_bytes]);
                        }
                    }
                }
            }
            self.pool.write_htod(kc_buf.device_ptr(), &kc_bytes)?;
            if !shared_kv {
                self.pool.write_htod(vc_buf.device_ptr(), &vc_bytes)?;
            }
        }
        Ok(())
    }

    fn launch_flash_decode_splitk(
        &self,
        p: &DecodeSplitKParams<'_>,
        op: &str,
    ) -> FireResult<(CudaBuffer, Option<CudaBuffer>)> {
        let bh = p
            .batch
            .checked_mul(p.num_heads)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: B*H overflow")))?;
        let out_numel = bh
            .checked_mul(p.head_dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: out numel overflow")))?;
        let out_bytes = checked_elem_bytes(out_numel, p.elem_bytes, op, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let mut lse = if p.want_lse {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(bh, 4, op, "lse")?)?,
            )
        } else {
            None
        };

        let num_splits = choose_decode_splits(p.batch, p.num_heads, p.t_max);
        let partials = if num_splits > 1 {
            let slot_elems = p
                .head_dim
                .checked_add(2)
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: slot_elems overflow")))?;
            let part_elems = bh
                .checked_mul(num_splits)
                .and_then(|v| v.checked_mul(slot_elems))
                .ok_or_else(|| FireError::InvalidArgument(format!("{op}: partials overflow")))?;
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(part_elems, 4, op, "partials")?)?,
            )
        } else {
            None
        };

        let u64v = |v: usize, nm: &str| checked_u64(v, op, nm);
        let mut u: [u64; 28] = [
            p.q_buf.device_ptr(),
            p.k_buf.device_ptr(),
            p.v_buf.device_ptr(),
            p.pos_buf.map_or(0u64, CudaBuffer::device_ptr),
            out.device_ptr(),
            lse.as_ref().map_or(0u64, CudaBuffer::device_ptr),
            partials.as_ref().map_or(0u64, CudaBuffer::device_ptr),
            u64v(p.q_off, "q_off")?,
            u64v(p.k_off, "k_off")?,
            u64v(p.v_off, "v_off")?,
            u64v(p.pos_off, "pos_off")?,
            u64v(p.q_st[0], "q_sb")?,
            u64v(p.q_st[1], "q_sh")?,
            u64v(p.q_st[2], "q_sd")?,
            u64v(p.k_st[0], "k_sb")?,
            u64v(p.k_st[1], "k_st")?,
            u64v(p.k_st[2], "k_sh")?,
            u64v(p.k_st[3], "k_sd")?,
            u64v(p.v_st[0], "v_sb")?,
            u64v(p.v_st[1], "v_st")?,
            u64v(p.v_st[2], "v_sh")?,
            u64v(p.v_st[3], "v_sd")?,
            u64v(p.pos_s0, "pos_s0")?,
            u64v(p.out_sb, "out_sb")?,
            u64v(p.out_sh, "out_sh")?,
            u64v(p.t_max, "t_max")?,
            u64v(p.added_len, "added_len")?,
            p.window_tokens,
        ];
        let mut batch_u32 = checked_u32(p.batch, op, "batch")?;
        let mut nh_u32 = checked_u32(p.num_heads, op, "num_heads")?;
        let mut nkv_u32 = checked_u32(p.num_kv_heads, op, "num_kv_heads")?;
        let mut hd_u32 = checked_u32(p.head_dim, op, "head_dim")?;
        let mut splits_u32 = checked_u32(num_splits, op, "num_splits")?;
        let mut scale_f32 = p.scale;
        let mut dt_i32 = p.dtype_code;

        let mut args = [std::ptr::null_mut(); 35];
        fill_u64_args(&mut args[..28], &mut u);
        args[28] = arg_ptr(&mut batch_u32);
        args[29] = arg_ptr(&mut nh_u32);
        args[30] = arg_ptr(&mut nkv_u32);
        args[31] = arg_ptr(&mut hd_u32);
        args[32] = arg_ptr(&mut splits_u32);
        args[33] = arg_ptr(&mut scale_f32);
        args[34] = arg_ptr(&mut dt_i32);

        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_flash_decode_splitk` (35 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_flash_decode_splitk",
                CUDA_KV_DECODE_ATTN_SRC,
                &[],
                [splits_u32, nh_u32, batch_u32],
                [BLOCK_DECODE, 1, 1],
                0,
                &mut args,
            )?;
        }

        if let Some(ref part_buf) = partials {
            let mut cu: [u64; 5] = [
                part_buf.device_ptr(),
                out.device_ptr(),
                lse.as_ref().map_or(0u64, CudaBuffer::device_ptr),
                u64v(p.out_sb, "out_sb")?,
                u64v(p.out_sh, "out_sh")?,
            ];
            let mut c_args = [std::ptr::null_mut(); 10];
            fill_u64_args(&mut c_args[..5], &mut cu);
            c_args[5] = arg_ptr(&mut batch_u32);
            c_args[6] = arg_ptr(&mut nh_u32);
            c_args[7] = arg_ptr(&mut hd_u32);
            c_args[8] = arg_ptr(&mut splits_u32);
            c_args[9] = arg_ptr(&mut dt_i32);
            // SAFETY: `part_buf`, `out`, and optional `lse` belong to `self.pool`; `c_args`
            // matches `fire_cuda_flash_decode_combine` (10 parameters).
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_flash_decode_combine",
                    CUDA_KV_DECODE_ATTN_SRC,
                    &[],
                    [nh_u32, batch_u32, 1],
                    [BLOCK_COMBINE, 1, 1],
                    0,
                    &mut c_args,
                )?;
            }
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let q_bytes = p.q_buf.read_to_host_bytes()?;
            let k_bytes = p.k_buf.read_to_host_bytes()?;
            let v_bytes = p.v_buf.read_to_host_bytes()?;
            let pos_bytes = match p.pos_buf {
                Some(pb) => Some(pb.read_to_host_bytes()?),
                None => None,
            };
            let gqa_ratio = p.num_heads / p.num_kv_heads;
            let mut out_host = vec![0u8; out_bytes];
            let mut lse_host = if p.want_lse {
                vec![0u8; bh * 4]
            } else {
                Vec::new()
            };
            for b in 0..p.batch {
                let end_k = match &pos_bytes {
                    Some(pb) => clamp_end_k(
                        read_i32_le(pb, p.pos_off + b * p.pos_s0),
                        p.added_len,
                        p.t_max,
                    ),
                    None => p.t_max,
                };
                let start_k = if p.window_tokens > 0 && (end_k as u64) > p.window_tokens {
                    end_k - (p.window_tokens as usize)
                } else {
                    0
                };
                for h_q in 0..p.num_heads {
                    let h_kv = h_q / gqa_ratio;
                    let spec = MockRowSpec {
                        q_bytes: &q_bytes,
                        k_bytes: &k_bytes,
                        v_bytes: &v_bytes,
                        q_base: p.q_off + b * p.q_st[0] + h_q * p.q_st[1],
                        q_sd: p.q_st[2],
                        k_bh_base: p.k_off + b * p.k_st[0] + h_kv * p.k_st[2],
                        k_st: p.k_st[1],
                        k_sd: p.k_st[3],
                        v_bh_base: p.v_off + b * p.v_st[0] + h_kv * p.v_st[2],
                        v_st: p.v_st[1],
                        v_sd: p.v_st[3],
                        start_k,
                        end_k,
                        head_dim: p.head_dim,
                        scale: p.scale,
                        dtype_code: p.dtype_code,
                    };
                    let lse_slot = if p.want_lse {
                        Some((&mut lse_host[..], b * p.num_heads + h_q))
                    } else {
                        None
                    };
                    mock_attend_row(
                        &spec,
                        &mut out_host,
                        b * p.out_sb + h_q * p.out_sh,
                        lse_slot,
                    );
                }
            }
            out.write_from_host_bytes(&out_host)?;
            if let Some(ref mut lse_buf) = lse {
                lse_buf.write_from_host_bytes(&lse_host)?;
            }
        }
        Ok((out, lse))
    }

    /// Native CUDA `flash_attn_with_kvcache`: optionally writes `k_new`/`v_new` (`[B, T_q, H_kv, D]`)
    /// into `k_cache`/`v_cache` (`[B, T_max, H_kv, D]`) at device `cache_seqlens[b]` and executes
    /// Split-K Flash-Decoding (`T_q == 1`), SM75 Tensor-Core prefill (`T_q == T_max`, `D == 128`),
    /// or general device-cursor KV prefill (`T_q > 1`) with zero host synchronization.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flash_attn_with_kvcache(
        &self,
        q: TensorView<'_>,
        k_cache: TensorView<'_>,
        v_cache: TensorView<'_>,
        k_new: Option<TensorView<'_>>,
        v_new: Option<TensorView<'_>>,
        cache_seqlens: TensorView<'_>,
        causal: bool,
        window_left: i64,
        scale: f32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_flash_attn_with_kvcache";
        let mut dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        if k_cache.dtype != q.dtype || v_cache.dtype != q.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: q/k_cache/v_cache dtypes must match, got {}, {}, {}",
                q.dtype, k_cache.dtype, v_cache.dtype
            )));
        }
        if k_new.is_some() != v_new.is_some() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: k_new and v_new must either both be Some or both be None"
            )));
        }
        if cache_seqlens.dtype != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cache_seqlens must have dtype I32, got {}",
                cache_seqlens.dtype
            )));
        }

        let (qd, kcd, vcd) = (q.shape.dims(), k_cache.shape.dims(), v_cache.shape.dims());
        if qd.len() != 4 || kcd.len() != 4 || vcd.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D [B, T, H, D] tensors, got q={}, k_cache={}, v_cache={}",
                q.shape, k_cache.shape, v_cache.shape
            )));
        }
        let (b_dim, t_q, h_q, d_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (t_max, h_kv) = (kcd[1], kcd[2]);
        if kcd[0] != b_dim || kcd[3] != d_dim || vcd != kcd {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible cache shapes q={}, k_cache={}, v_cache={}",
                q.shape, k_cache.shape, v_cache.shape
            )));
        }
        if d_dim == 0 || d_dim > 256 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: head_dim must be in 1..=256, got {d_dim}"
            )));
        }
        if h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: num_heads ({h_q}) must be divisible by non-zero num_kv_heads ({h_kv})"
            )));
        }
        if b_dim > 65_535 || h_q > 65_535 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: batch ({b_dim}) and num_heads ({h_q}) must be <= 65535"
            )));
        }
        if cache_seqlens.shape.dims() != [b_dim] || cache_seqlens.strides.as_slice().len() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cache_seqlens must be 1D [{b_dim}], got {}",
                cache_seqlens.shape
            )));
        }

        let q_buf = self.require_cuda_buf_p2(&q, OP, "q")?;
        let kc_buf = self.require_cuda_buf_p2(&k_cache, OP, "k_cache")?;
        let vc_buf = self.require_cuda_buf_p2(&v_cache, OP, "v_cache")?;
        let pos_buf = self.require_cuda_buf_p2(&cache_seqlens, OP, "cache_seqlens")?;
        validate_strided_cuda_bounds(q_buf, &q, OP, "q")?;
        validate_strided_cuda_bounds(kc_buf, &k_cache, OP, "k_cache")?;
        validate_strided_cuda_bounds(vc_buf, &v_cache, OP, "v_cache")?;
        validate_strided_cuda_bounds(pos_buf, &cache_seqlens, OP, "cache_seqlens")?;

        let pos_s0 = if b_dim <= 1 {
            0
        } else {
            cache_seqlens.strides.as_slice()[0]
        };
        let eb = q.dtype.byte_size();
        let has_new = k_new.is_some();

        if let (Some(kn), Some(vn)) = (k_new, v_new) {
            if kn.dtype != q.dtype || vn.dtype != q.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: k_new/v_new dtypes must match q ({}), got {}, {}",
                    q.dtype, kn.dtype, vn.dtype
                )));
            }
            if kn.shape.dims() != [b_dim, t_q, h_kv, d_dim]
                || vn.shape.dims() != [b_dim, t_q, h_kv, d_dim]
            {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: k_new ({}) and v_new ({}) must have shape [{b_dim}, {t_q}, {h_kv}, {d_dim}]",
                    kn.shape, vn.shape
                )));
            }
            let kn_buf = self.require_cuda_buf_p2(&kn, OP, "k_new")?;
            let vn_buf = self.require_cuda_buf_p2(&vn, OP, "v_new")?;
            validate_strided_cuda_bounds(kn_buf, &kn, OP, "k_new")?;
            validate_strided_cuda_bounds(vn_buf, &vn, OP, "v_new")?;
            self.launch_kv_cache_write(
                kn_buf,
                vn_buf,
                kc_buf,
                vc_buf,
                pos_buf,
                &kn,
                &vn,
                &k_cache,
                &v_cache,
                cache_seqlens.offset,
                pos_s0,
                [b_dim, t_q, t_max, h_kv, d_dim],
                eb,
                OP,
            )?;
        }

        let out_numel = q.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, eb, OP, "out")?;
        if out_numel == 0 || t_max == 0 {
            return self.pool.alloc_zeroed(out_bytes);
        }

        let wl_ok = causal && window_left >= 0 && (window_left as u64) < (t_max as u64);
        let window_tokens: u64 = if wl_ok { (window_left as u64) + 1 } else { 0 };
        let added_len = if has_new { t_q } else { 0 };
        let [q_sb, q_st, q_sh, q_sd] =
            norm_strides4([b_dim, t_q, h_q, d_dim], q.strides.as_slice(), true);
        let [k_sb, k_st, k_sh, k_sd] = norm_strides4(
            [b_dim, t_max, h_kv, d_dim],
            k_cache.strides.as_slice(),
            true,
        );
        let [v_sb, v_st, v_sh, v_sd] = norm_strides4(
            [b_dim, t_max, h_kv, d_dim],
            v_cache.strides.as_slice(),
            true,
        );

        if t_q == 1 {
            let (out, _) = self.launch_flash_decode_splitk(
                &DecodeSplitKParams {
                    q_buf,
                    k_buf: kc_buf,
                    v_buf: vc_buf,
                    pos_buf: Some(pos_buf),
                    q_off: q.offset,
                    k_off: k_cache.offset,
                    v_off: v_cache.offset,
                    pos_off: cache_seqlens.offset,
                    q_st: [q_sb, q_sh, q_sd],
                    k_st: [k_sb, k_st, k_sh, k_sd],
                    v_st: [v_sb, v_st, v_sh, v_sd],
                    pos_s0,
                    out_sb: h_q * d_dim,
                    out_sh: d_dim,
                    t_max,
                    added_len,
                    window_tokens,
                    batch: b_dim,
                    num_heads: h_q,
                    num_kv_heads: h_kv,
                    head_dim: d_dim,
                    scale,
                    dtype_code,
                    elem_bytes: eb,
                    want_lse: false,
                },
                OP,
            )?;
            return Ok(out);
        }

        if has_new
            && t_q == t_max
            && d_dim == 128
            && t_q >= 32
            && t_q.is_multiple_of(32)
            && matches!(q.dtype, DType::F16 | DType::BF16)
            && q.is_contiguous()
            && k_cache.is_contiguous()
            && v_cache.is_contiguous()
            && !current_cuda_stream(self.ordinal).is_capturing()
        {
            let pos_bytes = pos_buf.read_to_host_bytes()?;
            let pos_all_zero =
                (0..b_dim).all(|b| read_i32_le(&pos_bytes, cache_seqlens.offset + b * pos_s0) == 0);
            if pos_all_zero {
                let q_bhtd_sh = Shape::try_new(&[b_dim, h_q, t_q, 128])?;
                let q_bhtd_st = Strides::new(&[t_q * h_q * 128, 128, h_q * 128, 1]);
                let kv_bhtd_sh = Shape::try_new(&[b_dim, h_kv, t_q, 128])?;
                let kv_bhtd_st = Strides::new(&[t_q * h_kv * 128, 128, h_kv * 128, 1]);
                let q_bhtd = TensorView {
                    buf: q.buf,
                    shape: &q_bhtd_sh,
                    strides: &q_bhtd_st,
                    offset: q.offset,
                    dtype: q.dtype,
                };
                let k_bhtd = TensorView {
                    buf: k_cache.buf,
                    shape: &kv_bhtd_sh,
                    strides: &kv_bhtd_st,
                    offset: k_cache.offset,
                    dtype: k_cache.dtype,
                };
                let v_bhtd = TensorView {
                    buf: v_cache.buf,
                    shape: &kv_bhtd_sh,
                    strides: &kv_bhtd_st,
                    offset: v_cache.offset,
                    dtype: v_cache.dtype,
                };
                let score_mod_code: u32 = if !causal {
                    0
                } else if window_tokens > 0 {
                    2
                } else {
                    1
                };
                if let Some((out_bhtd, _lse)) = self.try_run_tc_attn_fwd_sm75(
                    q_bhtd,
                    k_bhtd,
                    v_bhtd,
                    None,
                    score_mod_code,
                    scale,
                    window_tokens as usize,
                )? {
                    let out_sb = StorageBuffer::Cuda(out_bhtd);
                    let out_bthd_sh = Shape::try_new(&[b_dim, t_q, h_q, 128])?;
                    let out_bthd_st = Strides::new(&[h_q * t_q * 128, 128, t_q * 128, 1]);
                    return self.run_contiguous_copy(TensorView {
                        buf: &out_sb,
                        shape: &out_bthd_sh,
                        strides: &out_bthd_st,
                        offset: 0,
                        dtype: q.dtype,
                    });
                }
            }
        }

        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let u64v = |v: usize, nm: &str| checked_u64(v, OP, nm);
        let mut u: [u64; 25] = [
            q_buf.device_ptr(),
            kc_buf.device_ptr(),
            vc_buf.device_ptr(),
            pos_buf.device_ptr(),
            out.device_ptr(),
            u64v(q.offset, "q_off")?,
            u64v(k_cache.offset, "k_off")?,
            u64v(v_cache.offset, "v_off")?,
            u64v(cache_seqlens.offset, "pos_off")?,
            u64v(q_sb, "q_sb")?,
            u64v(q_st, "q_st")?,
            u64v(q_sh, "q_sh")?,
            u64v(q_sd, "q_sd")?,
            u64v(k_sb, "k_sb")?,
            u64v(k_st, "k_st")?,
            u64v(k_sh, "k_sh")?,
            u64v(k_sd, "k_sd")?,
            u64v(v_sb, "v_sb")?,
            u64v(v_st, "v_st")?,
            u64v(v_sh, "v_sh")?,
            u64v(v_sd, "v_sd")?,
            u64v(pos_s0, "pos_s0")?,
            u64v(t_max, "t_max")?,
            u64v(added_len, "added_len")?,
            window_tokens,
        ];
        let mut batch_u32 = checked_u32(b_dim, OP, "batch")?;
        let mut tq_u32 = checked_u32(t_q, OP, "t_q")?;
        let mut nh_u32 = checked_u32(h_q, OP, "num_heads")?;
        let mut nkv_u32 = checked_u32(h_kv, OP, "num_kv_heads")?;
        let mut hd_u32 = checked_u32(d_dim, OP, "head_dim")?;
        let mut causal_i32 = i32::from(causal);
        let mut scale_f32 = scale;

        let mut args = [std::ptr::null_mut(); 33];
        fill_u64_args(&mut args[..25], &mut u);
        args[25] = arg_ptr(&mut batch_u32);
        args[26] = arg_ptr(&mut tq_u32);
        args[27] = arg_ptr(&mut nh_u32);
        args[28] = arg_ptr(&mut nkv_u32);
        args[29] = arg_ptr(&mut hd_u32);
        args[30] = arg_ptr(&mut causal_i32);
        args[31] = arg_ptr(&mut scale_f32);
        args[32] = arg_ptr(&mut dtype_code);

        // SAFETY: All buffers belong to `self.pool` with validated bounds; `args` matches
        // `fire_cuda_kv_prefill_fwd` (33 parameters).
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_kv_prefill_fwd",
                CUDA_KV_DECODE_ATTN_SRC,
                &[],
                [tq_u32, nh_u32, batch_u32],
                [BLOCK_DECODE, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) && !current_cuda_stream(self.ordinal).is_capturing() {
            let q_bytes = q_buf.read_to_host_bytes()?;
            let k_bytes = kc_buf.read_to_host_bytes()?;
            let v_bytes = vc_buf.read_to_host_bytes()?;
            let pos_bytes = pos_buf.read_to_host_bytes()?;
            let gqa_ratio = h_q / h_kv;
            let mut out_host = vec![0u8; out_bytes];
            for b in 0..b_dim {
                let pos_b = read_i32_le(&pos_bytes, cache_seqlens.offset + b * pos_s0);
                let end_pos = clamp_end_k(pos_b, added_len, t_max);
                for qi in 0..t_q {
                    let key_end = if causal {
                        (i128::from(pos_b) + (qi as i128) + 1).clamp(0, end_pos as i128) as usize
                    } else {
                        end_pos
                    };
                    let start_k = if causal && window_tokens > 0 && (key_end as u64) > window_tokens
                    {
                        key_end - (window_tokens as usize)
                    } else {
                        0
                    };
                    for h in 0..h_q {
                        let h_kv_idx = h / gqa_ratio;
                        let spec = MockRowSpec {
                            q_bytes: &q_bytes,
                            k_bytes: &k_bytes,
                            v_bytes: &v_bytes,
                            q_base: q.offset + b * q_sb + qi * q_st + h * q_sh,
                            q_sd,
                            k_bh_base: k_cache.offset + b * k_sb + h_kv_idx * k_sh,
                            k_st,
                            k_sd,
                            v_bh_base: v_cache.offset + b * v_sb + h_kv_idx * v_sh,
                            v_st,
                            v_sd,
                            start_k,
                            end_k: key_end,
                            head_dim: d_dim,
                            scale,
                            dtype_code,
                        };
                        let out_base = ((b * t_q + qi) * h_q + h) * d_dim;
                        mock_attend_row(&spec, &mut out_host, out_base, None);
                    }
                }
            }
            out.write_from_host_bytes(&out_host)?;
        }
        Ok(out)
    }

    /// Zero-copy strided Split-K Flash-Decoding fast path for `seq_q == 1` SDPA
    /// (`q: [B, H_q, 1, D]`, `k/v: [B, H_kv, T_k, D]`, `score_mod_code in 0..=2`, unit last-dim
    /// strides), returning `Ok(None)` when ineligible so callers fall back cleanly.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_strided_decode_sdpa(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer)>> {
        const OP: &str = "CudaContext::try_run_strided_decode_sdpa";
        if !matches!(q.dtype, DType::F32 | DType::F16 | DType::BF16)
            || k.dtype != q.dtype
            || v.dtype != q.dtype
            || !matches!(score_mod_code, 0..=2)
        {
            return Ok(None);
        }
        let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
        let (qs, ks, vs) = (
            q.strides.as_slice(),
            k.strides.as_slice(),
            v.strides.as_slice(),
        );
        if qd.len() != 4
            || kd.len() != 4
            || vd.len() != 4
            || qs.len() != 4
            || ks.len() != 4
            || vs.len() != 4
        {
            return Ok(None);
        }
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        if seq_q != 1
            || batch == 0
            || batch > 65_535
            || num_heads == 0
            || num_heads > 65_535
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || kd[0] != batch
            || vd != kd
            || kd[3] != head_dim
            || head_dim == 0
            || head_dim > 256
            || seq_k == 0
            || qs[3] != 1
            || ks[3] != 1
            || vs[3] != 1
        {
            return Ok(None);
        }

        let q_buf = self.require_cuda_buf_p2(&q, OP, "q")?;
        let k_buf = self.require_cuda_buf_p2(&k, OP, "k")?;
        let v_buf = self.require_cuda_buf_p2(&v, OP, "v")?;
        validate_strided_cuda_bounds(q_buf, &q, OP, "q")?;
        validate_strided_cuda_bounds(k_buf, &k, OP, "k")?;
        validate_strided_cuda_bounds(v_buf, &v, OP, "v")?;

        let dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        let eb = q.dtype.byte_size();
        // In SDPA with `seq_q == 1`, causal/sliding-window masking unmasks only `kv_idx == 0`.
        let effective_t_k = if score_mod_code == 0 {
            seq_k
        } else {
            seq_k.min(1)
        };
        let window_tokens = if score_mod_code == 2 {
            checked_u64(window_size, OP, "window_size")?
        } else {
            0
        };

        let q_sb = if batch <= 1 { 0 } else { qs[0] };
        let q_sh = if num_heads <= 1 { 0 } else { qs[1] };
        let k_sb = if batch <= 1 { 0 } else { ks[0] };
        let k_sh = if num_kv_heads <= 1 { 0 } else { ks[1] };
        let k_st = if seq_k <= 1 { 0 } else { ks[2] };
        let v_sb = if batch <= 1 { 0 } else { vs[0] };
        let v_sh = if num_kv_heads <= 1 { 0 } else { vs[1] };
        let v_st = if seq_k <= 1 { 0 } else { vs[2] };

        let (out, lse_opt) = self.launch_flash_decode_splitk(
            &DecodeSplitKParams {
                q_buf,
                k_buf,
                v_buf,
                pos_buf: None,
                q_off: q.offset,
                k_off: k.offset,
                v_off: v.offset,
                pos_off: 0,
                q_st: [q_sb, q_sh, 1],
                k_st: [k_sb, k_st, k_sh, 1],
                v_st: [v_sb, v_st, v_sh, 1],
                pos_s0: 0,
                out_sb: num_heads * head_dim,
                out_sh: head_dim,
                t_max: effective_t_k,
                added_len: 0,
                window_tokens,
                batch,
                num_heads,
                num_kv_heads,
                head_dim,
                scale,
                dtype_code,
                elem_bytes: eb,
                want_lse: true,
            },
            OP,
        )?;
        let lse = lse_opt.ok_or_else(|| {
            FireError::BackendError(format!("{OP}: internal error missing LSE buffer"))
        })?;
        Ok(Some((out, lse)))
    }
}

#[cfg(test)]
mod tests {
    use fire_types::{DType, FireError, FireResult, Shape, Strides};

    use super::kv_decode_kernels::{CUDA_KV_CACHE_WRITE_SRC, CUDA_KV_DECODE_ATTN_SRC};
    use super::{choose_decode_splits, CudaBuffer};
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
    use crate::cuda::CudaContext;
    use crate::{StorageBuffer, TensorView};

    fn tv<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        offset: usize,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset,
            dtype,
        }
    }

    fn det_f32(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn alloc_f32(ctx: &CudaContext, vals: &[f32]) -> FireResult<StorageBuffer> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(StorageBuffer::Cuda(ctx.alloc_from_bytes(&bytes)?))
    }

    fn alloc_i32(ctx: &CudaContext, vals: &[i32]) -> FireResult<StorageBuffer> {
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        Ok(StorageBuffer::Cuda(ctx.alloc_from_bytes(&bytes)?))
    }

    fn decode_f32(buf: &CudaBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("read host bytes");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect()
    }

    fn assert_close(label: &str, got: &[f32], exp: &[f32], atol: f32) {
        assert_eq!(got.len(), exp.len(), "{label}: len mismatch");
        for (i, (&a, &e)) in got.iter().zip(exp.iter()).enumerate() {
            let diff = (a - e).abs();
            assert!(
                diff <= atol,
                "{label}: idx {i} got {a} expected {e} (diff {diff} > {atol})"
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_bthd_kv_attn_ref(
        q: &[f32],
        k_cache: &[f32],
        v_cache: &[f32],
        dims: [usize; 5],
        seqlens: &[i32],
        added_len: usize,
        causal: bool,
        window_left: i64,
        scale: f32,
    ) -> Vec<f32> {
        let [b_dim, t_q, t_max, h_q, h_kv] = dims;
        let d_dim = q.len() / (b_dim * t_q * h_q);
        let gqa = h_q / h_kv;
        let win_tokens = if causal && window_left >= 0 {
            (window_left as usize).saturating_add(1)
        } else {
            0
        };
        let mut out = vec![0.0f32; q.len()];
        for (b, &pos_b) in seqlens.iter().enumerate() {
            let end_pos = (i128::from(pos_b) + added_len as i128).clamp(0, t_max as i128) as usize;
            for qi in 0..t_q {
                let key_end = if causal {
                    (i128::from(pos_b) + qi as i128 + 1).clamp(0, end_pos as i128) as usize
                } else {
                    end_pos
                };
                let start_k = if causal && win_tokens > 0 && key_end > win_tokens {
                    key_end - win_tokens
                } else {
                    0
                };
                for h in 0..h_q {
                    if start_k >= key_end {
                        continue;
                    }
                    let hkv = h / gqa;
                    let q_base = ((b * t_q + qi) * h_q + h) * d_dim;
                    let mut scores = Vec::with_capacity(key_end - start_k);
                    let mut m = f32::NEG_INFINITY;
                    for ki in start_k..key_end {
                        let k_base = ((b * t_max + ki) * h_kv + hkv) * d_dim;
                        let mut dot = 0.0f32;
                        for d in 0..d_dim {
                            dot += q[q_base + d] * k_cache[k_base + d];
                        }
                        let s = dot * scale;
                        m = m.max(s);
                        scores.push(s);
                    }
                    let mut sum_e = 0.0f32;
                    let mut acc = vec![0.0f32; d_dim];
                    for (idx, &s) in scores.iter().enumerate() {
                        let w = (s - m).exp();
                        sum_e += w;
                        let v_base = ((b * t_max + start_k + idx) * h_kv + hkv) * d_dim;
                        for (d, slot) in acc.iter_mut().enumerate() {
                            *slot += w * v_cache[v_base + d];
                        }
                    }
                    let inv = 1.0f32 / sum_e;
                    for (d, &val) in acc.iter().enumerate() {
                        out[q_base + d] = val * inv;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn kv_decode_cuda_sources_contract() {
        for (src, name, expected_params) in [
            (CUDA_KV_CACHE_WRITE_SRC, "fire_cuda_kv_cache_write", 33usize),
            (
                CUDA_KV_DECODE_ATTN_SRC,
                "fire_cuda_flash_decode_splitk",
                35usize,
            ),
            (
                CUDA_KV_DECODE_ATTN_SRC,
                "fire_cuda_flash_decode_combine",
                10usize,
            ),
            (CUDA_KV_DECODE_ATTN_SRC, "fire_cuda_kv_prefill_fwd", 33usize),
        ] {
            assert!(!src.contains("#include"), "{name} must have zero #include");
            assert!(!name.contains("fused"), "{name} must omit 'fused'");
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
        assert_eq!(choose_decode_splits(1, 6, 32), 1);
        assert!(choose_decode_splits(1, 6, 128) > 1);
        assert!(choose_decode_splits(1, 6, 2048) >= 8);
        assert_eq!(choose_decode_splits(16, 8, 2048), 1);
    }

    #[test]
    fn qk_rope_rms_norm_pos_parity_d32_d128_gqa_conj_and_oob() -> FireResult<()> {
        let ctx = new_mock_cuda_context(961)?;
        for (d_dim, h_q, h_k, conj, cs_rank) in [
            (32usize, 4usize, 4usize, false, 2usize),
            (32, 6, 2, true, 3),
            (128, 6, 2, true, 4),
            (128, 4, 4, false, 4),
        ] {
            let (b_dim, t_dim, t_rot, half_d) = (2usize, 3usize, 16usize, d_dim / 2);
            let seqlens = [2i32, 7i32];
            let q_sh = Shape::new(&[b_dim, t_dim, h_q, d_dim]);
            let k_sh = Shape::new(&[b_dim, t_dim, h_k, d_dim]);
            let cs_sh = match cs_rank {
                2 => Shape::new(&[t_rot, half_d]),
                3 => Shape::new(&[1, t_rot, half_d]),
                _ => Shape::new(&[1, t_rot, 1, half_d]),
            };
            let pos_sh = Shape::new(&[b_dim]);
            let (q_st, k_st, cs_st, pos_st) = (
                Strides::contiguous(&q_sh),
                Strides::contiguous(&k_sh),
                Strides::contiguous(&cs_sh),
                Strides::contiguous(&pos_sh),
            );
            let q_sb = alloc_f32(
                &ctx,
                &det_f32(b_dim * t_dim * h_q * d_dim, 11 + d_dim as u64, 0.5),
            )?;
            let k_sb = alloc_f32(
                &ctx,
                &det_f32(b_dim * t_dim * h_k * d_dim, 23 + d_dim as u64, 0.5),
            )?;
            let c_sb = alloc_f32(&ctx, &det_f32(t_rot * half_d, 37, 0.9))?;
            let s_sb = alloc_f32(&ctx, &det_f32(t_rot * half_d, 41, 0.9))?;
            let p_sb = alloc_i32(&ctx, &seqlens)?;

            let before = mock_cuda_launch_count();
            let (yq, yk) = ctx.run_qk_rope_rms_norm_pos(
                tv(&q_sb, &q_sh, &q_st, 0, DType::F32),
                tv(&k_sb, &k_sh, &k_st, 0, DType::F32),
                tv(&c_sb, &cs_sh, &cs_st, 0, DType::F32),
                tv(&s_sb, &cs_sh, &cs_st, 0, DType::F32),
                tv(&p_sb, &pos_sh, &pos_st, 0, DType::I32),
                1e-6,
                1.15,
                0.85,
                conj,
            )?;
            assert!(mock_cuda_launch_count() > before);

            let (yq_got, yk_got) = (decode_f32(&yq), decode_f32(&yk));
            let (q1_sh, k1_sh, c1_sh) = (
                Shape::new(&[1, t_dim, h_q, d_dim]),
                Shape::new(&[1, t_dim, h_k, d_dim]),
                Shape::new(&[1, t_dim, 1, half_d]),
            );
            let (q1_st, k1_st, c1_st) = (
                Strides::contiguous(&q1_sh),
                Strides::contiguous(&k1_sh),
                Strides::contiguous(&c1_sh),
            );
            for (b, &pos0) in seqlens.iter().enumerate() {
                let (q_off, k_off) = (b * t_dim * h_q * d_dim, b * t_dim * h_k * d_dim);
                let cs_off = (pos0 as usize) * half_d;
                let (yq_ref, _) = ctx.run_rope_rms_norm(
                    tv(&q_sb, &q1_sh, &q1_st, q_off, DType::F32),
                    tv(&c_sb, &c1_sh, &c1_st, cs_off, DType::F32),
                    tv(&s_sb, &c1_sh, &c1_st, cs_off, DType::F32),
                    1e-6,
                    1.15,
                    conj,
                )?;
                let (yk_ref, _) = ctx.run_rope_rms_norm(
                    tv(&k_sb, &k1_sh, &k1_st, k_off, DType::F32),
                    tv(&c_sb, &c1_sh, &c1_st, cs_off, DType::F32),
                    tv(&s_sb, &c1_sh, &c1_st, cs_off, DType::F32),
                    1e-6,
                    0.85,
                    conj,
                )?;
                assert_close(
                    "qk_rope_pos yq",
                    &yq_got[q_off..q_off + t_dim * h_q * d_dim],
                    &decode_f32(&yq_ref),
                    1e-6,
                );
                assert_close(
                    "qk_rope_pos yk",
                    &yk_got[k_off..k_off + t_dim * h_k * d_dim],
                    &decode_f32(&yk_ref),
                    1e-6,
                );
            }

            let bad_p = alloc_i32(&ctx, &[0, 15])?;
            let err = ctx
                .run_qk_rope_rms_norm_pos(
                    tv(&q_sb, &q_sh, &q_st, 0, DType::F32),
                    tv(&k_sb, &k_sh, &k_st, 0, DType::F32),
                    tv(&c_sb, &cs_sh, &cs_st, 0, DType::F32),
                    tv(&s_sb, &cs_sh, &cs_st, 0, DType::F32),
                    tv(&bad_p, &pos_sh, &pos_st, 0, DType::I32),
                    1e-6,
                    1.0,
                    1.0,
                    conj,
                )
                .unwrap_err();
            assert!(matches!(err, FireError::OutOfBounds(_)));
        }
        Ok(())
    }

    #[test]
    fn flash_attn_with_kvcache_prefill_decode_gqa_window_and_shared_cache() -> FireResult<()> {
        let ctx = new_mock_cuda_context(962)?;
        let (b_dim, t_max, h_q, h_kv, d_dim) = (2usize, 128usize, 6usize, 2usize, 32usize);
        let scale = (d_dim as f32).recip().sqrt();
        let cache_sh = Shape::new(&[b_dim, t_max, h_kv, d_dim]);
        let cache_st = Strides::contiguous(&cache_sh);
        let pos_sh = Shape::new(&[b_dim]);
        let pos_st = Strides::contiguous(&pos_sh);

        // Prefill T=16, non-mult-32 continuation T=19, and multi-step T=1 Split-K decode.
        let kc_sb = StorageBuffer::Cuda(ctx.alloc_zeroed(b_dim * t_max * h_kv * d_dim * 4)?);
        let vc_sb = StorageBuffer::Cuda(ctx.alloc_zeroed(b_dim * t_max * h_kv * d_dim * 4)?);
        let mut kc_ref = vec![0.0f32; b_dim * t_max * h_kv * d_dim];
        let mut vc_ref = vec![0.0f32; b_dim * t_max * h_kv * d_dim];
        let mut cursor = [0i32, 0i32];

        for (step, (t_q, win)) in [(16usize, -1i64), (19, 8), (1, -1), (1, 8)]
            .into_iter()
            .enumerate()
        {
            let q_vals = det_f32(b_dim * t_q * h_q * d_dim, 100 + step as u64, 0.4);
            let kn_vals = det_f32(b_dim * t_q * h_kv * d_dim, 200 + step as u64, 0.4);
            let vn_vals = det_f32(b_dim * t_q * h_kv * d_dim, 300 + step as u64, 0.4);
            for (b, &pos0) in cursor.iter().enumerate() {
                for t in 0..t_q {
                    for h in 0..h_kv {
                        let s = ((b * t_q + t) * h_kv + h) * d_dim;
                        let dst = ((b * t_max + pos0 as usize + t) * h_kv + h) * d_dim;
                        kc_ref[dst..dst + d_dim].copy_from_slice(&kn_vals[s..s + d_dim]);
                        vc_ref[dst..dst + d_dim].copy_from_slice(&vn_vals[s..s + d_dim]);
                    }
                }
            }
            let (q_sh, kv_sh) = (
                Shape::new(&[b_dim, t_q, h_q, d_dim]),
                Shape::new(&[b_dim, t_q, h_kv, d_dim]),
            );
            let (q_st, kv_st) = (Strides::contiguous(&q_sh), Strides::contiguous(&kv_sh));
            let (q_sb, kn_sb, vn_sb, pos_sb) = (
                alloc_f32(&ctx, &q_vals)?,
                alloc_f32(&ctx, &kn_vals)?,
                alloc_f32(&ctx, &vn_vals)?,
                alloc_i32(&ctx, &cursor)?,
            );
            let out = ctx.run_flash_attn_with_kvcache(
                tv(&q_sb, &q_sh, &q_st, 0, DType::F32),
                tv(&kc_sb, &cache_sh, &cache_st, 0, DType::F32),
                tv(&vc_sb, &cache_sh, &cache_st, 0, DType::F32),
                Some(tv(&kn_sb, &kv_sh, &kv_st, 0, DType::F32)),
                Some(tv(&vn_sb, &kv_sh, &kv_st, 0, DType::F32)),
                tv(&pos_sb, &pos_sh, &pos_st, 0, DType::I32),
                true,
                win,
                scale,
            )?;
            let exp = cpu_bthd_kv_attn_ref(
                &q_vals,
                &kc_ref,
                &vc_ref,
                [b_dim, t_q, t_max, h_q, h_kv],
                &cursor,
                t_q,
                true,
                win,
                scale,
            );
            assert_close(
                &format!("kvcache step {step}"),
                &decode_f32(&out),
                &exp,
                1e-5,
            );
            for c in &mut cursor {
                *c += t_q as i32;
            }
        }

        // Non-uniform cache_seqlens = [3, 7] with k_new = None and shared single-slab KV cache.
        let shared_elems = b_dim * t_max * h_kv * d_dim;
        let mut combined = vec![0.0f32; shared_elems * 2];
        combined[..shared_elems].copy_from_slice(&kc_ref);
        combined[shared_elems..].copy_from_slice(&vc_ref);
        let shared_sb = alloc_f32(&ctx, &combined)?;
        let non_unif = [3i32, 7i32];
        let pos_nu_sb = alloc_i32(&ctx, &non_unif)?;
        let q1_vals = det_f32(b_dim * h_q * d_dim, 401, 0.4);
        let q1_sh = Shape::new(&[b_dim, 1, h_q, d_dim]);
        let q1_st = Strides::contiguous(&q1_sh);
        let q1_sb = alloc_f32(&ctx, &q1_vals)?;

        let out_none = ctx.run_flash_attn_with_kvcache(
            tv(&q1_sb, &q1_sh, &q1_st, 0, DType::F32),
            tv(&shared_sb, &cache_sh, &cache_st, 0, DType::F32),
            tv(&shared_sb, &cache_sh, &cache_st, shared_elems, DType::F32),
            None,
            None,
            tv(&pos_nu_sb, &pos_sh, &pos_st, 0, DType::I32),
            true,
            8,
            scale,
        )?;
        let exp_none = cpu_bthd_kv_attn_ref(
            &q1_vals,
            &kc_ref,
            &vc_ref,
            [b_dim, 1, t_max, h_q, h_kv],
            &non_unif,
            0,
            true,
            8,
            scale,
        );
        assert_close(
            "kvcache k_new=None",
            &decode_f32(&out_none),
            &exp_none,
            1e-5,
        );

        // Write into shared single-slab KV cache at [3, 7] to verify K/V non-clobbering.
        let kn1_vals = det_f32(b_dim * h_kv * d_dim, 501, 0.4);
        let vn1_vals = det_f32(b_dim * h_kv * d_dim, 502, 0.4);
        let kv1_sh = Shape::new(&[b_dim, 1, h_kv, d_dim]);
        let kv1_st = Strides::contiguous(&kv1_sh);
        let (kn1_sb, vn1_sb) = (alloc_f32(&ctx, &kn1_vals)?, alloc_f32(&ctx, &vn1_vals)?);
        for (b, &pos0) in non_unif.iter().enumerate() {
            for h in 0..h_kv {
                let s = (b * h_kv + h) * d_dim;
                let dst = ((b * t_max + pos0 as usize) * h_kv + h) * d_dim;
                kc_ref[dst..dst + d_dim].copy_from_slice(&kn1_vals[s..s + d_dim]);
                vc_ref[dst..dst + d_dim].copy_from_slice(&vn1_vals[s..s + d_dim]);
            }
        }
        let out_shared = ctx.run_flash_attn_with_kvcache(
            tv(&q1_sb, &q1_sh, &q1_st, 0, DType::F32),
            tv(&shared_sb, &cache_sh, &cache_st, 0, DType::F32),
            tv(&shared_sb, &cache_sh, &cache_st, shared_elems, DType::F32),
            Some(tv(&kn1_sb, &kv1_sh, &kv1_st, 0, DType::F32)),
            Some(tv(&vn1_sb, &kv1_sh, &kv1_st, 0, DType::F32)),
            tv(&pos_nu_sb, &pos_sh, &pos_st, 0, DType::I32),
            true,
            -1,
            scale,
        )?;
        let exp_shared = cpu_bthd_kv_attn_ref(
            &q1_vals,
            &kc_ref,
            &vc_ref,
            [b_dim, 1, t_max, h_q, h_kv],
            &non_unif,
            1,
            true,
            -1,
            scale,
        );
        assert_close(
            "kvcache shared write",
            &decode_f32(&out_shared),
            &exp_shared,
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn strided_decode_sdpa_bthd_and_narrowed_bhtd_views_match_ref() -> FireResult<()> {
        let ctx = new_mock_cuda_context(963)?;
        let (b_dim, h_q, h_kv) = (2usize, 6usize, 2usize);
        let (t_cap, t_k, d_dim) = (160usize, 130usize, 32usize);
        let scale = (d_dim as f32).recip().sqrt();

        // Non-contiguous BTHD views presented as [B, H, T, D] (zero-copy transpose).
        let q_vals = det_f32(b_dim * h_q * d_dim, 601, 0.4);
        let k_vals = det_f32(b_dim * t_k * h_kv * d_dim, 602, 0.4);
        let v_vals = det_f32(b_dim * t_k * h_kv * d_dim, 603, 0.4);
        let (q_sb, k_sb, v_sb) = (
            alloc_f32(&ctx, &q_vals)?,
            alloc_f32(&ctx, &k_vals)?,
            alloc_f32(&ctx, &v_vals)?,
        );
        let (q_sh, kv_sh) = (
            Shape::new(&[b_dim, h_q, 1, d_dim]),
            Shape::new(&[b_dim, h_kv, t_k, d_dim]),
        );
        let q_st = Strides::new(&[h_q * d_dim, d_dim, h_q * d_dim, 1]);
        let kv_st = Strides::new(&[t_k * h_kv * d_dim, d_dim, h_kv * d_dim, 1]);
        let (qv, kv, vv) = (
            tv(&q_sb, &q_sh, &q_st, 0, DType::F32),
            tv(&k_sb, &kv_sh, &kv_st, 0, DType::F32),
            tv(&v_sb, &kv_sh, &kv_st, 0, DType::F32),
        );

        let (out_dec, lse_dec) = ctx
            .try_run_strided_decode_sdpa(qv, kv, vv, 0, scale, 0)?
            .expect("eligible BTHD decode");
        let (out_p2, lse_p2) = ctx.run_flash_attn_fwd_p2(qv, kv, vv, None, 0, scale, 0)?;
        let (out_p3, lse_p3) = ctx.run_cublas_flash_attn_fwd_p3(qv, kv, vv, None, 0, scale, 0)?;
        assert_eq!(out_dec.read_to_host_bytes()?, out_p2.read_to_host_bytes()?);
        assert_eq!(lse_dec.read_to_host_bytes()?, lse_p2.read_to_host_bytes()?);
        assert_eq!(out_dec.read_to_host_bytes()?, out_p3.read_to_host_bytes()?);
        assert_eq!(lse_dec.read_to_host_bytes()?, lse_p3.read_to_host_bytes()?);

        let exp_bthd = cpu_bthd_kv_attn_ref(
            &q_vals,
            &k_vals,
            &v_vals,
            [b_dim, 1, t_k, h_q, h_kv],
            &[t_k as i32; 2],
            0,
            false,
            -1,
            scale,
        );
        assert_close(
            "strided_decode BTHD",
            &decode_f32(&out_dec),
            &exp_bthd,
            1e-5,
        );

        // Narrowed BHTD views sliced from a larger preallocated `[B, H_kv, T_cap, D]` cache.
        let k_cap = det_f32(b_dim * h_kv * t_cap * d_dim, 701, 0.4);
        let v_cap = det_f32(b_dim * h_kv * t_cap * d_dim, 702, 0.4);
        let (kc_sb, vc_sb) = (alloc_f32(&ctx, &k_cap)?, alloc_f32(&ctx, &v_cap)?);
        let kv_narrow_st = Strides::new(&[h_kv * t_cap * d_dim, t_cap * d_dim, d_dim, 1]);
        let kn_v = tv(&kc_sb, &kv_sh, &kv_narrow_st, 0, DType::F32);
        let vn_v = tv(&vc_sb, &kv_sh, &kv_narrow_st, 0, DType::F32);

        let (out_narrow, lse_narrow) = ctx
            .try_run_strided_decode_sdpa(qv, kn_v, vn_v, 0, scale, 0)?
            .expect("eligible narrowed BHTD decode");
        let (got_out, got_lse) = (decode_f32(&out_narrow), decode_f32(&lse_narrow));
        let gqa = h_q / h_kv;
        for b in 0..b_dim {
            for h in 0..h_q {
                let hkv = h / gqa;
                let q_base = (b * h_q + h) * d_dim;
                let mut scores = Vec::with_capacity(t_k);
                let mut m = f32::NEG_INFINITY;
                for ki in 0..t_k {
                    let k_base = ((b * h_kv + hkv) * t_cap + ki) * d_dim;
                    let mut dot = 0.0f32;
                    for d in 0..d_dim {
                        dot += q_vals[q_base + d] * k_cap[k_base + d];
                    }
                    let s = dot * scale;
                    m = m.max(s);
                    scores.push(s);
                }
                let mut sum_e = 0.0f32;
                let mut acc = vec![0.0f32; d_dim];
                for (ki, &s) in scores.iter().enumerate() {
                    let w = (s - m).exp();
                    sum_e += w;
                    let v_base = ((b * h_kv + hkv) * t_cap + ki) * d_dim;
                    for (d, slot) in acc.iter_mut().enumerate() {
                        *slot += w * v_cap[v_base + d];
                    }
                }
                assert!((got_lse[b * h_q + h] - (m + sum_e.ln())).abs() < 1e-5);
                for (d, &val) in acc.iter().enumerate() {
                    assert!((got_out[q_base + d] - val / sum_e).abs() < 1e-5);
                }
            }
        }

        // Causal (`score_mod_code = 1`) with `seq_q == 1` attends only to key 0.
        let (out_causal, _) = ctx
            .try_run_strided_decode_sdpa(qv, kn_v, vn_v, 1, scale, 0)?
            .expect("eligible causal seq_q=1");
        let got_causal = decode_f32(&out_causal);
        for b in 0..b_dim {
            for h in 0..h_q {
                let q_base = (b * h_q + h) * d_dim;
                let v0_base = (b * h_kv + h / gqa) * t_cap * d_dim;
                assert_close(
                    "causal seq_q=1 equals v[0]",
                    &got_causal[q_base..q_base + d_dim],
                    &v_cap[v0_base..v0_base + d_dim],
                    1e-5,
                );
            }
        }

        assert!(ctx
            .try_run_strided_decode_sdpa(qv, kn_v, vn_v, 7, scale, 0)?
            .is_none());
        Ok(())
    }
}
