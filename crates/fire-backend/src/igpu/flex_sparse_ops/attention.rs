use fire_types::{DType, FireError, FireResult, Shape};

use crate::dispatch_surface::checked_out_bytes;
use crate::igpu::ffi::ClMem;
use crate::igpu::flex_sparse_kernels::{
    w14_float_dtype_code, w14_int_dtype_code, FLEX_ATTN_BWD_FP64_SRC, FLEX_ATTN_BWD_SRC,
    FLEX_ATTN_FWD_FP64_SRC, FLEX_ATTN_FWD_SRC, STRIDED_SCATTER_BYTES_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{require_igpu_buf, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use super::{pack_u32_meta, validate_igpu_view};

fn validate_dst_scatter_bounds(
    dst_offset: usize,
    shape: &[usize],
    dst_strides: &[usize],
    dst_numel: usize,
    op: &str,
) -> FireResult<()> {
    if shape.len() != dst_strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: shape rank {} does not match dst_strides rank {}",
            shape.len(),
            dst_strides.len()
        )));
    }
    let numel = shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: scatter numel overflow")))?;
    if numel == 0 {
        return Ok(());
    }
    let mut max_idx = dst_offset;
    for (&d, &s) in shape.iter().zip(dst_strides.iter()) {
        if d > 1 {
            let span = (d - 1)
                .checked_mul(s)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: dst stride span overflow")))?;
            max_idx = max_idx
                .checked_add(span)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: dst max index overflow")))?;
        }
    }
    if max_idx >= dst_numel {
        return Err(FireError::OutOfBounds(format!(
            "{op}: scatter destination index {max_idx} out of bounds for buffer numel {dst_numel}"
        )));
    }
    Ok(())
}

struct FlexDims {
    b: usize,
    h_q: usize,
    h_kv: usize,
    t_q: usize,
    t_k: usize,
    d: usize,
    d_v: usize,
}

#[allow(clippy::too_many_arguments)]
fn validate_flex_qkv(
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
    score_mod_code: u8,
    scale: f32,
    softcap: f32,
    window: i32,
    has_bias: bool,
    has_doc_ids: bool,
    op: &str,
) -> FireResult<FlexDims> {
    let _ = w14_float_dtype_code(q.dtype)?;
    if k.dtype != q.dtype || v.dtype != q.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: Q/K/V dtypes must match, got Q={}, K={}, V={}",
            q.dtype, k.dtype, v.dtype
        )));
    }
    if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expects 4D Q/K/V tensors, got Q={}, K={}, V={}",
            q.shape, k.shape, v.shape
        )));
    }
    if score_mod_code > 7 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: unsupported score_mod_code {score_mod_code} (expected 0..=7)"
        )));
    }
    if !scale.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: scale must be finite, got {scale}"
        )));
    }
    if (score_mod_code == 4 || score_mod_code == 5) && (!softcap.is_finite() || softcap <= 0.0) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: softcap must be finite and > 0 for score_mod_code {score_mod_code}, got {softcap}"
        )));
    }
    if score_mod_code == 2 && window <= 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: score_mod_code=2 (SlidingWindow) requires window > 0, got {window}"
        )));
    }
    if score_mod_code == 6 && !has_doc_ids {
        return Err(FireError::InvalidArgument(format!(
            "{op}: score_mod_code=6 (DocumentMask) requires doc_ids tensor"
        )));
    }
    if score_mod_code == 7 && !has_bias {
        return Err(FireError::InvalidArgument(format!(
            "{op}: score_mod_code=7 (BiasTensor) requires bias tensor"
        )));
    }

    let qd = q.shape.dims();
    let kd = k.shape.dims();
    let vd = v.shape.dims();
    let (b, h_q, t_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let (kb, h_kv, t_k, kd_dim) = (kd[0], kd[1], kd[2], kd[3]);
    let (vb, vh_kv, vt_k, d_v) = (vd[0], vd[1], vd[2], vd[3]);

    if kb != b || vb != b || vh_kv != h_kv || vt_k != t_k || kd_dim != d {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: incompatible Q={}, K={}, V={} shapes",
            q.shape, k.shape, v.shape
        )));
    }
    if h_q > 0 && (h_kv == 0 || !h_q.is_multiple_of(h_kv)) {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: H_q ({h_q}) must be divisible by H_kv ({h_kv}) with H_kv > 0"
        )));
    }

    Ok(FlexDims {
        b,
        h_q,
        h_kv,
        t_q,
        t_k,
        d,
        d_v,
    })
}

struct FlexOptMeta {
    has_bias: u32,
    bias_off: u32,
    bias_s: [u32; 4],
    bias_code: i32,
    bias_4d: [u32; 4],
    has_bmask: u32,
    bmask_off: u32,
    bmask_s: [u32; 4],
    bmask_qm: u32,
    bmask_kvm: u32,
    bmask_bq: u32,
    bmask_bkv: u32,
    has_docs: u32,
    doc_off: u32,
    doc_sb: u32,
    doc_st: u32,
    doc_code: i32,
    has_slopes: u32,
    slope_off: u32,
    slope_sb: u32,
    slope_sh: u32,
    slope_code: i32,
}

fn resolve_flex_optional_meta(
    dims: &FlexDims,
    bias: Option<&TensorView<'_>>,
    block_mask: Option<&TensorView<'_>>,
    doc_ids: Option<&TensorView<'_>>,
    slopes: Option<&TensorView<'_>>,
    op: &str,
) -> FireResult<FlexOptMeta> {
    let target_4d = Shape::try_new(&[dims.b, dims.h_q, dims.t_q, dims.t_k])?;

    let (has_bias, bias_off, bias_s, bias_code, bias_4d) = if let Some(bv) = bias {
        let code = w14_float_dtype_code(bv.dtype)?;
        let _ = validate_igpu_view(bv, op)?;
        if bv.shape.rank() > 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: bias rank {} exceeds 4",
                bv.shape.rank()
            )));
        }
        let exp = bv.strides.expand(bv.shape, &target_4d).map_err(|_| {
            FireError::ShapeMismatch(format!(
                "{op}: bias shape {} is not broadcastable to {target_4d}",
                bv.shape
            ))
        })?;
        let es = exp.as_slice();
        let mut b4 = [1u32; 4];
        let bdims = bv.shape.dims();
        let pad = 4 - bdims.len();
        for (i, &dim_v) in bdims.iter().enumerate() {
            b4[pad + i] = to_u32(dim_v, "flex bias dim")?;
        }
        (
            1u32,
            to_u32(bv.offset, "flex bias_off")?,
            [
                to_u32(es[0], "flex bias_s0")?,
                to_u32(es[1], "flex bias_s1")?,
                to_u32(es[2], "flex bias_s2")?,
                to_u32(es[3], "flex bias_s3")?,
            ],
            code,
            b4,
        )
    } else {
        (0u32, 0u32, [0u32; 4], 0i32, [1u32; 4])
    };

    let (has_bmask, bmask_off, bmask_s, bmask_qm, bmask_kvm, bmask_bq, bmask_bkv) = if let Some(
        bm,
    ) =
        block_mask
    {
        if bm.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: block_mask must be Bool, got {}",
                bm.dtype
            )));
        }
        let _ = validate_igpu_view(bm, op)?;
        let bmd = bm.shape.dims();
        let bms = bm.strides.as_slice();
        let (bm_d, hm_d, qm, kvm, raw_s) = match bmd.len() {
            2 => (1usize, 1usize, bmd[0], bmd[1], [0, 0, bms[0], bms[1]]),
            3 => (1, bmd[0], bmd[1], bmd[2], [0, bms[0], bms[1], bms[2]]),
            4 => (
                bmd[0],
                bmd[1],
                bmd[2],
                bmd[3],
                [bms[0], bms[1], bms[2], bms[3]],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: block_mask expects 2D..4D Bool tensor, got {}",
                    bm.shape
                )));
            }
        };
        if bm_d != 1 && bm_d != dims.b {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: block_mask batch {bm_d} incompatible with B={}",
                dims.b
            )));
        }
        if hm_d != 1 && hm_d != dims.h_q {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: block_mask heads {hm_d} incompatible with Hq={}",
                dims.h_q
            )));
        }
        if (dims.t_q > 0 && (qm == 0 || qm > dims.t_q)) || (dims.t_q == 0 && qm != 0) {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: block_mask query dim {qm} invalid for Tq={}",
                dims.t_q
            )));
        }
        if (dims.t_k > 0 && (kvm == 0 || kvm > dims.t_k)) || (dims.t_k == 0 && kvm != 0) {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: block_mask key dim {kvm} invalid for Tk={}",
                dims.t_k
            )));
        }
        let s0 = if bm_d == 1 { 0 } else { raw_s[0] };
        let s1 = if hm_d == 1 { 0 } else { raw_s[1] };
        let bq = if qm == 0 || qm == dims.t_q {
            1
        } else {
            dims.t_q.div_ceil(qm)
        };
        let bkv = if kvm == 0 || kvm == dims.t_k {
            1
        } else {
            dims.t_k.div_ceil(kvm)
        };
        if dims.t_q.div_ceil(bq) != qm || dims.t_k.div_ceil(bkv) != kvm {
            return Err(FireError::ShapeMismatch(format!(
                    "{op}: block_mask block dims ({qm}, {kvm}) incompatible with sequence lengths ({}, {}) for inferred block_size=({bq}, {bkv})",
                    dims.t_q, dims.t_k
                )));
        }
        (
            1u32,
            to_u32(bm.offset, "flex bmask_off")?,
            [
                to_u32(s0, "flex bmask_s0")?,
                to_u32(s1, "flex bmask_s1")?,
                to_u32(raw_s[2], "flex bmask_s2")?,
                to_u32(raw_s[3], "flex bmask_s3")?,
            ],
            to_u32(qm, "flex bmask_qm")?,
            to_u32(kvm, "flex bmask_kvm")?,
            to_u32(bq, "flex bmask_bq")?,
            to_u32(bkv, "flex bmask_bkv")?,
        )
    } else {
        (0u32, 0u32, [0u32; 4], 0u32, 0u32, 1u32, 1u32)
    };

    let (has_docs, doc_off, doc_sb, doc_st, doc_code) = if let Some(dv) = doc_ids {
        let code = w14_int_dtype_code(dv.dtype)?;
        let _ = validate_igpu_view(dv, op)?;
        let dd = dv.shape.dims();
        let ds = dv.strides.as_slice();
        let max_t = dims.t_q.max(dims.t_k);
        let (sb, st, t_doc) = match dd.len() {
            1 => (0usize, ds[0], dd[0]),
            2 => {
                if dd[0] != dims.b && dd[0] != 1 {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op}: doc_ids batch {} incompatible with B={}",
                        dd[0], dims.b
                    )));
                }
                (if dd[0] == 1 { 0 } else { ds[0] }, ds[1], dd[1])
            }
            3 if dd[1] == 1 => {
                if dd[0] != dims.b && dd[0] != 1 {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op}: doc_ids batch {} incompatible with B={}",
                        dd[0], dims.b
                    )));
                }
                (if dd[0] == 1 { 0 } else { ds[0] }, ds[2], dd[2])
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: doc_ids expects [T], [B, T], or [B, 1, T], got {}",
                    dv.shape
                )));
            }
        };
        if dims.t_q > 0 && dims.t_k > 0 && t_doc < max_t {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: doc_ids sequence length {t_doc} is smaller than max(T_q={}, T_k={})",
                dims.t_q, dims.t_k
            )));
        }
        (
            1u32,
            to_u32(dv.offset, "flex doc_off")?,
            to_u32(sb, "flex doc_sb")?,
            to_u32(st, "flex doc_st")?,
            code,
        )
    } else {
        (0u32, 0u32, 0u32, 0u32, 0i32)
    };

    let (has_slopes, slope_off, slope_sb, slope_sh, slope_code) = if let Some(sv) = slopes {
        let code = w14_float_dtype_code(sv.dtype)?;
        let _ = validate_igpu_view(sv, op)?;
        let sd = sv.shape.dims();
        let ss = sv.strides.as_slice();
        let (sb, sh) = match sd.len() {
            0 => (0usize, 0usize),
            1 => {
                if sd[0] == 1 {
                    (0, 0)
                } else if sd[0] == dims.h_q {
                    (0, ss[0])
                } else {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op}: slopes shape {} incompatible with H_q={}",
                        sv.shape, dims.h_q
                    )));
                }
            }
            2 => {
                let target = Shape::try_new(&[dims.b, dims.h_q])?;
                let exp = sv.strides.expand(sv.shape, &target).map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{op}: slopes shape {} incompatible with [B={}, H_q={}]",
                        sv.shape, dims.b, dims.h_q
                    ))
                })?;
                (exp.as_slice()[0], exp.as_slice()[1])
            }
            3 if sd[2] == 1 => {
                let target = Shape::try_new(&[dims.b, dims.h_q, 1])?;
                let exp = sv.strides.expand(sv.shape, &target).map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{op}: slopes shape {} incompatible with [B={}, H_q={}, 1]",
                        sv.shape, dims.b, dims.h_q
                    ))
                })?;
                (exp.as_slice()[0], exp.as_slice()[1])
            }
            4 if sd[2] == 1 && sd[3] == 1 => {
                let target = Shape::try_new(&[dims.b, dims.h_q, 1, 1])?;
                let exp = sv.strides.expand(sv.shape, &target).map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{op}: slopes shape {} incompatible with [B={}, H_q={}, 1, 1]",
                        sv.shape, dims.b, dims.h_q
                    ))
                })?;
                (exp.as_slice()[0], exp.as_slice()[1])
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: slopes shape {} incompatible with H_q={}",
                    sv.shape, dims.h_q
                )));
            }
        };
        (
            1u32,
            to_u32(sv.offset, "flex slope_off")?,
            to_u32(sb, "flex slope_sb")?,
            to_u32(sh, "flex slope_sh")?,
            code,
        )
    } else {
        (0u32, 0u32, 0u32, 0u32, 0i32)
    };

    Ok(FlexOptMeta {
        has_bias,
        bias_off,
        bias_s,
        bias_code,
        bias_4d,
        has_bmask,
        bmask_off,
        bmask_s,
        bmask_qm,
        bmask_kvm,
        bmask_bq,
        bmask_bkv,
        has_docs,
        doc_off,
        doc_sb,
        doc_st,
        doc_code,
        has_slopes,
        slope_off,
        slope_sb,
        slope_sh,
        slope_code,
    })
}

#[allow(clippy::too_many_arguments)]
fn build_flex_meta_u32(
    dims: &FlexDims,
    opt: &FlexOptMeta,
    score_mod_code: u8,
    window: i32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    go_off: u32,
    o_off: u32,
    lse_off: u32,
    q_code: i32,
    lse_code: i32,
) -> FireResult<[u32; 44]> {
    Ok([
        to_u32(dims.b, "flex B")?,
        to_u32(dims.h_q, "flex H_q")?,
        to_u32(dims.h_kv, "flex H_kv")?,
        to_u32(dims.t_q, "flex T_q")?,
        to_u32(dims.t_k, "flex T_k")?,
        to_u32(dims.d, "flex D")?,
        to_u32(dims.d_v, "flex D_v")?,
        u32::from(score_mod_code),
        window as u32,
        q_off,
        k_off,
        v_off,
        go_off,
        o_off,
        lse_off,
        opt.has_bias,
        opt.bias_off,
        opt.bias_s[0],
        opt.bias_s[1],
        opt.bias_s[2],
        opt.bias_s[3],
        opt.has_bmask,
        opt.bmask_off,
        opt.bmask_s[0],
        opt.bmask_s[1],
        opt.bmask_s[2],
        opt.bmask_s[3],
        opt.has_docs,
        opt.doc_off,
        opt.doc_sb,
        opt.doc_st,
        opt.has_slopes,
        opt.slope_off,
        opt.slope_sb,
        opt.slope_sh,
        q_code as u32,
        opt.bias_code as u32,
        opt.doc_code as u32,
        opt.slope_code as u32,
        lse_code as u32,
        opt.bmask_qm,
        opt.bmask_kvm,
        opt.bmask_bq,
        opt.bmask_bkv,
    ])
}

#[inline]
fn opt_view_mem(view: Option<&TensorView<'_>>, dummy: ClMem) -> FireResult<ClMem> {
    match view {
        Some(v) => {
            let buf = require_igpu_buf(v)?;
            Ok(buf.raw_mem().unwrap_or(dummy))
        }
        None => Ok(dummy),
    }
}

impl IgpuContext {
    /// Executes native OpenCL FlexAttention forward pass across `F32`, `F16`, `BF16`, `FP8`,
    /// and `F64` (native `cl_khr_fp64` when supported, else IEEE-754 software `ulong` path)
    /// supporting all 8 `score_mod_code` modes (`0..=7`), GQA, `block_mask`, `doc_ids`,
    /// `slopes`, and broadcast `bias`.
    ///
    /// Returns `(out_buf, lse_buf, compile_us, hit)` where `lse_buf` has `DType::F64` for `F64`
    /// inputs and `DType::F32` otherwise. All-masked rows output `0.0` and
    /// `lse = -INFINITY` with zero `NaN`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flex_attention_fwd(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        block_mask: Option<TensorView<'_>>,
        doc_ids: Option<TensorView<'_>>,
        slopes: Option<TensorView<'_>>,
        score_mod_code: u8,
        scale: f32,
        softcap: f32,
        window: i32,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "flex_attention_fwd";
        let dims = validate_flex_qkv(
            &q,
            &k,
            &v,
            score_mod_code,
            scale,
            softcap,
            window,
            bias.is_some(),
            doc_ids.is_some(),
            op,
        )?;
        let opt = resolve_flex_optional_meta(
            &dims,
            bias.as_ref(),
            block_mask.as_ref(),
            doc_ids.as_ref(),
            slopes.as_ref(),
            op,
        )?;
        let q_code = w14_float_dtype_code(q.dtype)?;
        let lse_dtype = if q.dtype == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let lse_code = w14_float_dtype_code(lse_dtype)?;
        let _ = validate_igpu_view(&q, op)?;
        let _ = validate_igpu_view(&k, op)?;
        let _ = validate_igpu_view(&v, op)?;

        let total_rows = dims
            .b
            .checked_mul(dims.h_q)
            .and_then(|x| x.checked_mul(dims.t_q))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total_rows overflow")))?;
        let out_numel = total_rows
            .checked_mul(dims.d_v)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_numel overflow")))?;

        if total_rows == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let _ = to_u32(total_rows, "flex_fwd total_rows")?;
        let lse = self
            .pool
            .alloc_uninit(checked_out_bytes(total_rows, lse_dtype, op)?)?;
        let lse_mem = require_raw_mem(&lse)?;

        let (q_mem, q_off, _qt) = if dims.d > 0 {
            self.ensure_contiguous_igpu(q)?
        } else {
            (lse_mem, 0u32, None)
        };
        let (k_mem, k_off, _kt) = if dims.d > 0 && dims.t_k > 0 {
            self.ensure_contiguous_igpu(k)?
        } else {
            (lse_mem, 0u32, None)
        };
        let (v_mem, v_off, _vt) = if dims.d_v > 0 && dims.t_k > 0 {
            self.ensure_contiguous_igpu(v)?
        } else {
            (lse_mem, 0u32, None)
        };
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, q.dtype, op)?)?;
        let out_mem = out.raw_mem().unwrap_or(lse_mem);

        let bias_mem = opt_view_mem(bias.as_ref(), lse_mem)?;
        let bmask_mem = opt_view_mem(block_mask.as_ref(), lse_mem)?;
        let doc_mem = opt_view_mem(doc_ids.as_ref(), lse_mem)?;
        let slope_mem = opt_view_mem(slopes.as_ref(), lse_mem)?;

        let meta_arr = build_flex_meta_u32(
            &dims,
            &opt,
            score_mod_code,
            window,
            q_off,
            k_off,
            v_off,
            0,
            0,
            0,
            q_code,
            lse_code,
        )?;
        let meta_buf = self.pool.alloc_from_bytes(&pack_u32_meta(&meta_arr))?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let wg = self.reduce_wg_size(dims.d.max(dims.d_v));
        let global_sz = total_rows
            .checked_mul(wg)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: global work size overflow")))?;
        let use_fp64 = q.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_flex_attn_fwd_fp64", FLEX_ATTN_FWD_FP64_SRC)
        } else {
            ("w14_flex_attn_fwd", FLEX_ATTN_FWD_SRC)
        };

        let (cu, hit) =
            self.launch_cached_kernel(kname, ksrc, &[global_sz], Some(&[wg]), |ctx, kh| {
                ctx.set_arg_mem(kh, 0, q_mem)?;
                ctx.set_arg_mem(kh, 1, k_mem)?;
                ctx.set_arg_mem(kh, 2, v_mem)?;
                ctx.set_arg_mem(kh, 3, bias_mem)?;
                ctx.set_arg_mem(kh, 4, bmask_mem)?;
                ctx.set_arg_mem(kh, 5, doc_mem)?;
                ctx.set_arg_mem(kh, 6, slope_mem)?;
                ctx.set_arg_mem(kh, 7, out_mem)?;
                ctx.set_arg_mem(kh, 8, lse_mem)?;
                ctx.set_arg_mem(kh, 9, meta_mem)?;
                ctx.set_arg_f32(kh, 10, scale)?;
                ctx.set_arg_f32(kh, 11, softcap)
            })?;
        drop(meta_buf);
        Ok((out, lse, cu, hit))
    }

    /// Executes native OpenCL zero-atomic analytical FlexAttention backward pass, returning
    /// `(dq, dk, dv, dbias_opt, compile_us, hit)` with exact `sech^2(s/cap)` derivative for
    /// `Softcap`/`SoftcapCausal` and broadcast-reduced `dbias` when `bias.is_some()`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flex_attention_bwd(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        block_mask: Option<TensorView<'_>>,
        doc_ids: Option<TensorView<'_>>,
        slopes: Option<TensorView<'_>>,
        score_mod_code: u8,
        scale: f32,
        softcap: f32,
        window: i32,
    ) -> FireResult<(
        IgpuBuffer,
        IgpuBuffer,
        IgpuBuffer,
        Option<IgpuBuffer>,
        u64,
        bool,
    )> {
        let op = "flex_attention_bwd";
        let dims = validate_flex_qkv(
            &q,
            &k,
            &v,
            score_mod_code,
            scale,
            softcap,
            window,
            bias.is_some(),
            doc_ids.is_some(),
            op,
        )?;
        let expected_out = Shape::try_new(&[dims.b, dims.h_q, dims.t_q, dims.d_v])?;
        if grad_out.shape != &expected_out || out.shape != &expected_out {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out ({}) and out ({}) must match {expected_out}",
                grad_out.shape, out.shape
            )));
        }
        if grad_out.dtype != q.dtype || out.dtype != q.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out ({}) and out ({}) dtypes must match Q ({})",
                grad_out.dtype, out.dtype, q.dtype
            )));
        }
        let lse_dims = lse.shape.dims();
        let valid_lse_shape =
            lse_dims == [dims.b, dims.h_q, dims.t_q] || lse_dims == [dims.b, dims.h_q, dims.t_q, 1];
        if !valid_lse_shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: lse shape {} must be [{}, {}, {}]",
                lse.shape, dims.b, dims.h_q, dims.t_q
            )));
        }
        let lse_code = w14_float_dtype_code(lse.dtype)?;
        let q_code = w14_float_dtype_code(q.dtype)?;
        let opt = resolve_flex_optional_meta(
            &dims,
            bias.as_ref(),
            block_mask.as_ref(),
            doc_ids.as_ref(),
            slopes.as_ref(),
            op,
        )?;

        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&q, op)?;
        let _ = validate_igpu_view(&k, op)?;
        let _ = validate_igpu_view(&v, op)?;
        let _ = validate_igpu_view(&out, op)?;
        let _ = validate_igpu_view(&lse, op)?;

        let dq_bytes = checked_out_bytes(q.shape.checked_numel()?, q.dtype, op)?;
        let dk_bytes = checked_out_bytes(k.shape.checked_numel()?, k.dtype, op)?;
        let dv_bytes = checked_out_bytes(v.shape.checked_numel()?, v.dtype, op)?;
        let dbias_bytes = match bias.as_ref() {
            Some(bv) => Some(checked_out_bytes(bv.shape.checked_numel()?, bv.dtype, op)?),
            None => None,
        };

        let total_q_rows = dims
            .b
            .checked_mul(dims.h_q)
            .and_then(|x| x.checked_mul(dims.t_q))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total_q_rows overflow")))?;
        let total_kv_rows = dims
            .b
            .checked_mul(dims.h_kv)
            .and_then(|x| x.checked_mul(dims.t_k))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total_kv_rows overflow")))?;

        if total_q_rows == 0 || total_kv_rows == 0 || dims.d_v == 0 {
            let db = match dbias_bytes {
                Some(b_sz) => Some(self.pool.alloc_zeroed(b_sz)?),
                None => None,
            };
            return Ok((
                self.pool.alloc_zeroed(dq_bytes)?,
                self.pool.alloc_zeroed(dk_bytes)?,
                self.pool.alloc_zeroed(dv_bytes)?,
                db,
                0,
                true,
            ));
        }

        let _ = to_u32(total_q_rows, "flex_bwd total_q_rows")?;
        let _ = to_u32(total_kv_rows, "flex_bwd total_kv_rows")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (o_mem, o_off, _ot) = self.ensure_contiguous_igpu(out)?;
        let (lse_mem, lse_off, _lt) = self.ensure_contiguous_igpu(lse)?;
        let (v_mem, v_off, _vt) = self.ensure_contiguous_igpu(v)?;
        let (q_mem, q_off, _qt) = if dims.d > 0 {
            self.ensure_contiguous_igpu(q)?
        } else {
            (go_mem, 0u32, None)
        };
        let (k_mem, k_off, _kt) = if dims.d > 0 {
            self.ensure_contiguous_igpu(k)?
        } else {
            (go_mem, 0u32, None)
        };

        let bias_mem = opt_view_mem(bias.as_ref(), go_mem)?;
        let bmask_mem = opt_view_mem(block_mask.as_ref(), go_mem)?;
        let doc_mem = opt_view_mem(doc_ids.as_ref(), go_mem)?;
        let slope_mem = opt_view_mem(slopes.as_ref(), go_mem)?;

        let meta_arr = build_flex_meta_u32(
            &dims,
            &opt,
            score_mod_code,
            window,
            q_off,
            k_off,
            v_off,
            go_off,
            o_off,
            lse_off,
            q_code,
            lse_code,
        )?;
        let meta_buf = self.pool.alloc_from_bytes(&pack_u32_meta(&meta_arr))?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let use_fp64 = q.dtype == DType::F64 && self.supports_fp64();
        let bwd_src = if use_fp64 {
            FLEX_ATTN_BWD_FP64_SRC
        } else {
            FLEX_ATTN_BWD_SRC
        };
        let delta_dtype = if use_fp64 { DType::F64 } else { DType::F32 };
        let delta_buf =
            self.pool
                .alloc_uninit(checked_out_bytes(total_q_rows, delta_dtype, op)?)?;
        let delta_mem = require_raw_mem(&delta_buf)?;

        // 1. Precompute row-wise Delta[b, h_q, q_i] = dot(dO, O).
        let delta_kname = if use_fp64 {
            "w14_flex_attn_bwd_delta_fp64"
        } else {
            "w14_flex_attn_bwd_delta"
        };
        let (mut total_cu, mut all_hit) =
            self.launch_cached_kernel(delta_kname, bwd_src, &[total_q_rows], None, |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, o_mem)?;
                ctx.set_arg_mem(kh, 2, delta_mem)?;
                ctx.set_arg_mem(kh, 3, meta_mem)
            })?;

        let wg = self.reduce_wg_size(dims.d.max(dims.d_v));

        // 2. Compute dQ [B, H_q, T_q, D].
        let grad_q = if dims.d > 0 {
            let buf = self.pool.alloc_uninit(dq_bytes)?;
            let gq_mem = require_raw_mem(&buf)?;
            let dq_kname = if use_fp64 {
                "w14_flex_attn_bwd_dq_fp64"
            } else {
                "w14_flex_attn_bwd_dq"
            };
            let global_q = total_q_rows.checked_mul(wg).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: dQ global work size overflow"))
            })?;
            let (cu, hit) = self.launch_cached_kernel(
                dq_kname,
                bwd_src,
                &[global_q],
                Some(&[wg]),
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, q_mem)?;
                    ctx.set_arg_mem(kh, 2, k_mem)?;
                    ctx.set_arg_mem(kh, 3, v_mem)?;
                    ctx.set_arg_mem(kh, 4, lse_mem)?;
                    ctx.set_arg_mem(kh, 5, delta_mem)?;
                    ctx.set_arg_mem(kh, 6, bias_mem)?;
                    ctx.set_arg_mem(kh, 7, bmask_mem)?;
                    ctx.set_arg_mem(kh, 8, doc_mem)?;
                    ctx.set_arg_mem(kh, 9, slope_mem)?;
                    ctx.set_arg_mem(kh, 10, gq_mem)?;
                    ctx.set_arg_mem(kh, 11, meta_mem)?;
                    ctx.set_arg_f32(kh, 12, scale)?;
                    ctx.set_arg_f32(kh, 13, softcap)
                },
            )?;
            total_cu = total_cu.saturating_add(cu);
            all_hit &= hit;
            buf
        } else {
            self.pool.alloc_zeroed(0)?
        };

        // 3. Compute dK [B, H_kv, T_k, D] and dV [B, H_kv, T_k, D_v].
        let grad_k = self.pool.alloc_uninit(dk_bytes)?;
        let grad_v = self.pool.alloc_uninit(dv_bytes)?;
        let gk_mem = grad_k.raw_mem().unwrap_or(go_mem);
        let gv_mem = require_raw_mem(&grad_v)?;
        let dkv_kname = if use_fp64 {
            "w14_flex_attn_bwd_dkv_fp64"
        } else {
            "w14_flex_attn_bwd_dkv"
        };
        let global_kv = total_kv_rows.checked_mul(wg).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: dKV global work size overflow"))
        })?;
        let (cu_kv, hit_kv) =
            self.launch_cached_kernel(dkv_kname, bwd_src, &[global_kv], Some(&[wg]), |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, q_mem)?;
                ctx.set_arg_mem(kh, 2, k_mem)?;
                ctx.set_arg_mem(kh, 3, v_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_mem(kh, 5, delta_mem)?;
                ctx.set_arg_mem(kh, 6, bias_mem)?;
                ctx.set_arg_mem(kh, 7, bmask_mem)?;
                ctx.set_arg_mem(kh, 8, doc_mem)?;
                ctx.set_arg_mem(kh, 9, slope_mem)?;
                ctx.set_arg_mem(kh, 10, gk_mem)?;
                ctx.set_arg_mem(kh, 11, gv_mem)?;
                ctx.set_arg_mem(kh, 12, meta_mem)?;
                ctx.set_arg_f32(kh, 13, scale)?;
                ctx.set_arg_f32(kh, 14, softcap)
            })?;
        total_cu = total_cu.saturating_add(cu_kv);
        all_hit &= hit_kv;

        // 4. Compute optional broadcast-reduced dBias matching `bias.shape` and `bias.dtype`.
        let grad_bias = if let Some(b_sz) = dbias_bytes {
            let b_numel = bias.as_ref().map_or(0, |bv| bv.shape.numel());
            if b_numel == 0 {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                let db_buf = self.pool.alloc_uninit(b_sz)?;
                let db_mem = require_raw_mem(&db_buf)?;
                let db_kname = if use_fp64 {
                    "w14_flex_attn_bwd_dbias_fp64"
                } else {
                    "w14_flex_attn_bwd_dbias"
                };
                let (cu_b, hit_b) =
                    self.launch_cached_kernel(db_kname, bwd_src, &[b_numel], None, |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, go_mem)?;
                        ctx.set_arg_mem(kh, 1, q_mem)?;
                        ctx.set_arg_mem(kh, 2, k_mem)?;
                        ctx.set_arg_mem(kh, 3, v_mem)?;
                        ctx.set_arg_mem(kh, 4, lse_mem)?;
                        ctx.set_arg_mem(kh, 5, delta_mem)?;
                        ctx.set_arg_mem(kh, 6, bias_mem)?;
                        ctx.set_arg_mem(kh, 7, bmask_mem)?;
                        ctx.set_arg_mem(kh, 8, doc_mem)?;
                        ctx.set_arg_mem(kh, 9, slope_mem)?;
                        ctx.set_arg_mem(kh, 10, db_mem)?;
                        ctx.set_arg_mem(kh, 11, meta_mem)?;
                        ctx.set_arg_u32(kh, 12, opt.bias_4d[0])?;
                        ctx.set_arg_u32(kh, 13, opt.bias_4d[1])?;
                        ctx.set_arg_u32(kh, 14, opt.bias_4d[2])?;
                        ctx.set_arg_u32(kh, 15, opt.bias_4d[3])?;
                        ctx.set_arg_f32(kh, 16, scale)?;
                        ctx.set_arg_f32(kh, 17, softcap)
                    })?;
                total_cu = total_cu.saturating_add(cu_b);
                all_hit &= hit_b;
                Some(db_buf)
            }
        } else {
            None
        };

        drop(delta_buf);
        drop(meta_buf);
        Ok((grad_q, grad_k, grad_v, grad_bias, total_cu, all_hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_strided_scatter_bytes(
        &self,
        src_buf: &IgpuBuffer,
        dst_buf: &IgpuBuffer,
        elem_bytes: usize,
        dims: &[usize],
        src_strides: &[usize],
        dst_strides: &[usize],
        src_off: usize,
        dst_off: usize,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let numel = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: numel overflow")))?;
        if numel == 0 {
            return Ok((0, true));
        }
        let rank = dims.len();
        let src_mem = require_raw_mem(src_buf)?;
        let dst_mem = require_raw_mem(dst_buf)?;

        let mut meta_vals = Vec::with_capacity((rank * 3).max(1));
        for &d in dims {
            meta_vals.push(to_u32(d, "strided_scatter dim")?);
        }
        for &s in src_strides {
            meta_vals.push(to_u32(s, "strided_scatter src_stride")?);
        }
        for &s in dst_strides {
            meta_vals.push(to_u32(s, "strided_scatter dst_stride")?);
        }
        if meta_vals.is_empty() {
            meta_vals.push(0);
        }
        let meta_buf = self.pool.alloc_from_bytes(&pack_u32_meta(&meta_vals))?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let numel_u32 = to_u32(numel, "strided_scatter numel")?;
        let eb_u32 = to_u32(elem_bytes, "strided_scatter elem_bytes")?;
        let rank_u32 = to_u32(rank, "strided_scatter rank")?;
        let soff_u32 = to_u32(src_off, "strided_scatter src_off")?;
        let doff_u32 = to_u32(dst_off, "strided_scatter dst_off")?;

        let (cu, hit) = self.launch_cached_kernel(
            "w14_strided_scatter_bytes",
            STRIDED_SCATTER_BYTES_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, src_mem)?;
                ctx.set_arg_mem(kh, 1, dst_mem)?;
                ctx.set_arg_mem(kh, 2, meta_mem)?;
                ctx.set_arg_u32(kh, 3, numel_u32)?;
                ctx.set_arg_u32(kh, 4, eb_u32)?;
                ctx.set_arg_u32(kh, 5, rank_u32)?;
                ctx.set_arg_u32(kh, 6, soff_u32)?;
                ctx.set_arg_u32(kh, 7, doff_u32)
            },
        )?;
        drop(meta_buf);
        Ok((cu, hit))
    }

    /// Writes every element of `x` (any dtype 1..=16 bytes, any rank) into a fresh destination
    /// buffer of `out_numel` elements at offset `sum_d idx_d * dst_strides[d]` natively on OpenCL.
    pub fn run_channels_last_permute(
        &self,
        x: TensorView<'_>,
        dst_strides: &[usize],
        out_numel: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "channels_last_permute";
        let src_buf = validate_igpu_view(&x, op)?;
        validate_dst_scatter_bounds(0, x.shape.dims(), dst_strides, out_numel, op)?;

        let out_bytes = checked_out_bytes(out_numel, x.dtype, op)?;
        if out_numel == 0 || x.shape.checked_numel()? == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        let dst = self.pool.alloc_zeroed(out_bytes)?;
        let (cu, hit) = self.launch_strided_scatter_bytes(
            src_buf,
            &dst,
            x.dtype.byte_size(),
            x.shape.dims(),
            x.strides.as_slice(),
            dst_strides,
            x.offset,
            0,
            op,
        )?;
        Ok((dst, cu, hit))
    }

    /// Copies `base` into a fresh contiguous output buffer and scatters `src` into the view
    /// `(view_shape, view_strides, view_offset)` natively on OpenCL for any of the 17 dtypes.
    pub fn run_as_strided_scatter(
        &self,
        base: TensorView<'_>,
        src: TensorView<'_>,
        view_shape: &[usize],
        view_strides: &[usize],
        view_offset: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "as_strided_scatter";
        if base.dtype != src.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: base dtype {} != src dtype {}",
                base.dtype, src.dtype
            )));
        }
        if view_shape.len() != view_strides.len() {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: view_shape rank {} != view_strides rank {}",
                view_shape.len(),
                view_strides.len()
            )));
        }
        if src.shape.dims() != view_shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src shape {} does not match view_shape {:?}",
                src.shape, view_shape
            )));
        }
        let _ = validate_igpu_view(&base, op)?;
        let src_buf = validate_igpu_view(&src, op)?;
        let base_numel = base.shape.checked_numel()?;
        validate_dst_scatter_bounds(view_offset, view_shape, view_strides, base_numel, op)?;

        let (out, cu_mat, hit_mat) = self
            .materialize_contiguous(base)?
            .ok_or_else(|| FireError::BackendUnavailable(format!("{op}: base copy failed")))?;

        let src_numel = src.shape.checked_numel()?;
        if src_numel == 0 {
            return Ok((out, cu_mat, hit_mat));
        }

        let (cu_sc, hit_sc) = self.launch_strided_scatter_bytes(
            src_buf,
            &out,
            src.dtype.byte_size(),
            view_shape,
            src.strides.as_slice(),
            view_strides,
            src.offset,
            view_offset,
            op,
        )?;
        Ok((out, cu_mat.saturating_add(cu_sc), hit_mat && hit_sc))
    }
}
