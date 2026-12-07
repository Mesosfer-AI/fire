#![forbid(unsafe_code)]
//! Wave 14 Group 35C portable OpenCL 1.2/3.0 iGPU host wrappers (`cpu_fallback_ops == 0`
//! across `F32`, `F16`, `BF16`, `F8E4M3Fn`, `F8E5M2`, and `F64` on both Intel UHD NEO and
//! Linux `pocl`, plus all 17 dtypes for strided scatter/permute).
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::dispatch_surface::checked_out_bytes;
use crate::igpu::ffi::ClMem;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::wave14_kernels::{
    w14_float_dtype_code, w14_int_dtype_code, BSR_SPMM_FP64_SRC, BSR_SPMM_SRC, CONV_TBC_FP64_SRC,
    CONV_TBC_SRC, FLEX_ATTN_BWD_FP64_SRC, FLEX_ATTN_BWD_SRC, FLEX_ATTN_FWD_FP64_SRC,
    FLEX_ATTN_FWD_SRC, FRAC_POOL_FP64_SRC, FRAC_POOL_SRC, RRELU_FP64_SRC, RRELU_SRC,
    SAMPLED_ADDMM_CSR_FP64_SRC, SAMPLED_ADDMM_CSR_SRC, SEMI_STRUCTURED_2_4_MM_FP64_SRC,
    SEMI_STRUCTURED_2_4_MM_SRC, STRIDED_SCATTER_BYTES_SRC, THRESHOLD_SRC, VALIDATE_CROW_SRC,
};
use crate::igpu::{
    index_is_i64, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds, IgpuContext,
};
use crate::TensorView;

// ============================================================================
// Shared Validation & Layout Helpers
// ============================================================================

#[inline]
fn validate_igpu_view<'a>(view: &TensorView<'a>, op: &str) -> FireResult<&'a IgpuBuffer> {
    if view.strides.as_slice().len() != view.shape.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: stride rank {} does not match shape rank {}",
            view.strides.as_slice().len(),
            view.shape.rank()
        )));
    }
    let buf = require_igpu_buf(view)?;
    validate_view_bounds(
        view.offset,
        view.shape,
        view.strides,
        view.dtype.byte_size(),
        buf.len(),
    )?;
    Ok(buf)
}

#[inline]
fn pack_u32_meta(vals: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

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

struct ConvTbcDims {
    t_in: usize,
    b: usize,
    c_in: usize,
    kw: usize,
    c_out: usize,
    t_out: usize,
}

fn validate_conv_tbc(
    input: &TensorView<'_>,
    weight: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    pad: usize,
    op: &str,
) -> FireResult<ConvTbcDims> {
    let _ = w14_float_dtype_code(input.dtype)?;
    if weight.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: input dtype {} != weight dtype {}",
            input.dtype, weight.dtype
        )));
    }
    if let Some(bv) = bias {
        if bv.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: bias dtype {} != input dtype {}",
                bv.dtype, input.dtype
            )));
        }
    }
    if input.shape.rank() != 3 || weight.shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expects 3D input [T, B, C_in] and 3D weight [KW, C_in, C_out], got {} and {}",
            input.shape, weight.shape
        )));
    }
    let id = input.shape.dims();
    let wd = weight.shape.dims();
    let (t_in, b, c_in) = (id[0], id[1], id[2]);
    let (kw, w_cin, c_out) = (wd[0], wd[1], wd[2]);
    if w_cin != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: weight C_in ({w_cin}) != input C_in ({c_in})"
        )));
    }
    if let Some(bv) = bias {
        if bv.shape.rank() != 1 || bv.shape.dims()[0] != c_out {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: bias shape {} must be [C_out={c_out}]",
                bv.shape
            )));
        }
    }
    if kw == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: kernel width KW must be >= 1"
        )));
    }
    let padded_plus_one = pad
        .checked_mul(2)
        .and_then(|p2| t_in.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: padded time length overflow")))?;
    if padded_plus_one < kw {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: padded time {} is smaller than kernel width {kw}",
            padded_plus_one - 1
        )));
    }
    let t_out = padded_plus_one - kw;
    Ok(ConvTbcDims {
        t_in,
        b,
        c_in,
        kw,
        c_out,
        t_out,
    })
}

// ============================================================================
// Wave 14 `IgpuContext` Native OpenCL Methods (All 16 Required Methods)
// ============================================================================

impl IgpuContext {
    // ------------------------------------------------------------------------
    // 1. `run_flex_attention_fwd`
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 2. `run_flex_attention_bwd`
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // Shared Strided Byte Scatter Helper (Ops 3 & 4)
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 3. `run_channels_last_permute`
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 4. `run_as_strided_scatter`
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 5. `run_conv_tbc_fwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `conv_tbc` forward pass:
    /// `input [T, B, C_in]`, `weight [KW, C_in, C_out]`, `bias [C_out]` -> `[T_out, B, C_out]`.
    pub fn run_conv_tbc_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: TensorView<'_>,
        pad: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "conv_tbc_fwd";
        let dims = validate_conv_tbc(&input, &weight, Some(&bias), pad, op)?;
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&weight, op)?;
        let _ = validate_igpu_view(&bias, op)?;

        let out_numel = dims
            .t_out
            .checked_mul(dims.b)
            .and_then(|x| x.checked_mul(dims.c_out))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_numel overflow")))?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, input.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;

        let (b_mem, b_off, _bt) = self.ensure_contiguous_igpu(bias)?;
        let (in_mem, in_off, _it) = if input.shape.checked_numel()? > 0 {
            self.ensure_contiguous_igpu(input)?
        } else {
            (b_mem, 0u32, None)
        };
        let (w_mem, w_off, _wt) = if weight.shape.checked_numel()? > 0 {
            self.ensure_contiguous_igpu(weight)?
        } else {
            (b_mem, 0u32, None)
        };

        let tin_u32 = to_u32(dims.t_in, "conv_tbc T_in")?;
        let b_u32 = to_u32(dims.b, "conv_tbc B")?;
        let cin_u32 = to_u32(dims.c_in, "conv_tbc C_in")?;
        let kw_u32 = to_u32(dims.kw, "conv_tbc KW")?;
        let cout_u32 = to_u32(dims.c_out, "conv_tbc C_out")?;
        let tout_u32 = to_u32(dims.t_out, "conv_tbc T_out")?;
        let pad_u32 = to_u32(pad, "conv_tbc pad")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_conv_tbc_fwd_fp64", CONV_TBC_FP64_SRC)
        } else {
            ("w14_conv_tbc_fwd", CONV_TBC_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[out_numel], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, in_mem)?;
            ctx.set_arg_mem(kh, 1, w_mem)?;
            ctx.set_arg_mem(kh, 2, b_mem)?;
            ctx.set_arg_mem(kh, 3, out_mem)?;
            ctx.set_arg_u32(kh, 4, in_off)?;
            ctx.set_arg_u32(kh, 5, w_off)?;
            ctx.set_arg_u32(kh, 6, b_off)?;
            ctx.set_arg_u32(kh, 7, tin_u32)?;
            ctx.set_arg_u32(kh, 8, b_u32)?;
            ctx.set_arg_u32(kh, 9, cin_u32)?;
            ctx.set_arg_u32(kh, 10, kw_u32)?;
            ctx.set_arg_u32(kh, 11, cout_u32)?;
            ctx.set_arg_u32(kh, 12, tout_u32)?;
            ctx.set_arg_u32(kh, 13, pad_u32)?;
            ctx.set_arg_i32(kh, 14, dtype_code)
        })?;
        Ok((out, cu, hit))
    }

    // ------------------------------------------------------------------------
    // 6. `run_conv_tbc_bwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL zero-atomic `conv_tbc` backward pass, returning
    /// `(grad_input [T, B, C_in], grad_weight [KW, C_in, C_out], grad_bias [C_out], compile_us, hit)`.
    pub fn run_conv_tbc_bwd(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        pad: usize,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "conv_tbc_bwd";
        let dims = validate_conv_tbc(&input, &weight, None, pad, op)?;
        let expected_go = Shape::try_new(&[dims.t_out, dims.b, dims.c_out])?;
        if grad_out.shape != &expected_go {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} must match {expected_go}",
                grad_out.shape
            )));
        }
        if grad_out.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out dtype {} != input dtype {}",
                grad_out.dtype, input.dtype
            )));
        }
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&weight, op)?;

        let in_numel = input.shape.checked_numel()?;
        let w_numel = weight.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let b_numel = dims.c_out;

        if go_numel == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(checked_out_bytes(in_numel, input.dtype, op)?)?,
                self.pool
                    .alloc_zeroed(checked_out_bytes(w_numel, input.dtype, op)?)?,
                self.pool
                    .alloc_zeroed(checked_out_bytes(b_numel, input.dtype, op)?)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (in_mem, in_off, _it) = if in_numel > 0 {
            self.ensure_contiguous_igpu(input)?
        } else {
            (go_mem, 0u32, None)
        };
        let (w_mem, w_off, _wt) = if w_numel > 0 {
            self.ensure_contiguous_igpu(weight)?
        } else {
            (go_mem, 0u32, None)
        };

        let tin_u32 = to_u32(dims.t_in, "conv_tbc_bwd T_in")?;
        let b_u32 = to_u32(dims.b, "conv_tbc_bwd B")?;
        let cin_u32 = to_u32(dims.c_in, "conv_tbc_bwd C_in")?;
        let kw_u32 = to_u32(dims.kw, "conv_tbc_bwd KW")?;
        let cout_u32 = to_u32(dims.c_out, "conv_tbc_bwd C_out")?;
        let tout_u32 = to_u32(dims.t_out, "conv_tbc_bwd T_out")?;
        let pad_u32 = to_u32(pad, "conv_tbc_bwd pad")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let src = if use_fp64 {
            CONV_TBC_FP64_SRC
        } else {
            CONV_TBC_SRC
        };

        let mut total_cu = 0u64;
        let mut all_hit = true;

        // 1. grad_input [T, B, C_in]
        let grad_in = if in_numel > 0 {
            let buf = self
                .pool
                .alloc_uninit(checked_out_bytes(in_numel, input.dtype, op)?)?;
            let dst_mem = require_raw_mem(&buf)?;
            let kname = if use_fp64 {
                "w14_conv_tbc_bwd_dx_fp64"
            } else {
                "w14_conv_tbc_bwd_dx"
            };
            let (cu, hit) =
                self.launch_cached_kernel(kname, src, &[in_numel], None, |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, w_mem)?;
                    ctx.set_arg_mem(kh, 2, dst_mem)?;
                    ctx.set_arg_u32(kh, 3, go_off)?;
                    ctx.set_arg_u32(kh, 4, w_off)?;
                    ctx.set_arg_u32(kh, 5, tin_u32)?;
                    ctx.set_arg_u32(kh, 6, b_u32)?;
                    ctx.set_arg_u32(kh, 7, cin_u32)?;
                    ctx.set_arg_u32(kh, 8, kw_u32)?;
                    ctx.set_arg_u32(kh, 9, cout_u32)?;
                    ctx.set_arg_u32(kh, 10, tout_u32)?;
                    ctx.set_arg_u32(kh, 11, pad_u32)?;
                    ctx.set_arg_i32(kh, 12, dtype_code)
                })?;
            total_cu = total_cu.saturating_add(cu);
            all_hit &= hit;
            buf
        } else {
            self.pool.alloc_zeroed(0)?
        };

        // 2. grad_weight [KW, C_in, C_out]
        let grad_w = if w_numel > 0 {
            if dims.t_in == 0 {
                self.pool
                    .alloc_zeroed(checked_out_bytes(w_numel, input.dtype, op)?)?
            } else {
                let buf = self
                    .pool
                    .alloc_uninit(checked_out_bytes(w_numel, input.dtype, op)?)?;
                let dst_mem = require_raw_mem(&buf)?;
                let kname = if use_fp64 {
                    "w14_conv_tbc_bwd_dw_fp64"
                } else {
                    "w14_conv_tbc_bwd_dw"
                };
                let (cu, hit) =
                    self.launch_cached_kernel(kname, src, &[w_numel], None, |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, go_mem)?;
                        ctx.set_arg_mem(kh, 1, in_mem)?;
                        ctx.set_arg_mem(kh, 2, dst_mem)?;
                        ctx.set_arg_u32(kh, 3, go_off)?;
                        ctx.set_arg_u32(kh, 4, in_off)?;
                        ctx.set_arg_u32(kh, 5, tin_u32)?;
                        ctx.set_arg_u32(kh, 6, b_u32)?;
                        ctx.set_arg_u32(kh, 7, cin_u32)?;
                        ctx.set_arg_u32(kh, 8, kw_u32)?;
                        ctx.set_arg_u32(kh, 9, cout_u32)?;
                        ctx.set_arg_u32(kh, 10, tout_u32)?;
                        ctx.set_arg_u32(kh, 11, pad_u32)?;
                        ctx.set_arg_i32(kh, 12, dtype_code)
                    })?;
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                buf
            }
        } else {
            self.pool.alloc_zeroed(0)?
        };

        // 3. grad_bias [C_out]
        let grad_b = if b_numel > 0 {
            let buf = self
                .pool
                .alloc_uninit(checked_out_bytes(b_numel, input.dtype, op)?)?;
            let dst_mem = require_raw_mem(&buf)?;
            let kname = if use_fp64 {
                "w14_conv_tbc_bwd_db_fp64"
            } else {
                "w14_conv_tbc_bwd_db"
            };
            let (cu, hit) =
                self.launch_cached_kernel(kname, src, &[b_numel], None, |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, dst_mem)?;
                    ctx.set_arg_u32(kh, 2, go_off)?;
                    ctx.set_arg_u32(kh, 3, tout_u32)?;
                    ctx.set_arg_u32(kh, 4, b_u32)?;
                    ctx.set_arg_u32(kh, 5, cout_u32)?;
                    ctx.set_arg_i32(kh, 6, dtype_code)
                })?;
            total_cu = total_cu.saturating_add(cu);
            all_hit &= hit;
            buf
        } else {
            self.pool.alloc_zeroed(0)?
        };

        Ok((grad_in, grad_w, grad_b, total_cu, all_hit))
    }

    // ------------------------------------------------------------------------
    // 7. `run_fractional_max_pool2d_fwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `fractional_max_pool2d` forward pass, returning
    /// `(out, indices_i64, compile_us, hit)` matching PyTorch 2.14.1 `generate_intervals`
    /// (`samples[0]=W, samples[1]=H`) and last-NaN tie-breaking.
    pub fn run_fractional_max_pool2d_fwd(
        &self,
        input: TensorView<'_>,
        kernel_size: [usize; 2],
        output_size: [usize; 2],
        random_samples: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool2d_fwd";
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let rs_code = w14_float_dtype_code(random_samples.dtype)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&random_samples, op)?;

        let (unbatched, n, c, h_in, w_in) = match input.shape.dims() {
            [c, h, w] => (true, 1usize, *c, *h, *w),
            [n, c, h, w] => (false, *n, *c, *h, *w),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    input.shape
                )));
            }
        };
        if c == 0 || h_in == 0 || w_in == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-batch dims must be non-zero, got {}",
                input.shape
            )));
        }
        let [kh, kw] = kernel_size;
        let [h_out, w_out] = output_size;
        if kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
            )));
        }
        if kh > h_in || h_out - 1 > h_in - kh || kw > w_in || w_out - 1 > w_in - kw {
            return Err(FireError::InvalidArgument(format!(
                "{op}: output_size ({h_out}, {w_out}) + kernel_size ({kh}, {kw}) - 1 exceeds input ({h_in}, {w_in})"
            )));
        }
        let rs_dims = random_samples.shape.dims();
        let valid_rs = if unbatched {
            rs_dims == [c, 2] || rs_dims == [1, c, 2]
        } else {
            rs_dims == [n, c, 2]
        };
        if !valid_rs {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: random_samples shape {} incompatible with (N={n}, C={c}, 2)",
                random_samples.shape
            )));
        }

        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        let out_hw = h_out
            .checked_mul(w_out)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_hw overflow")))?;
        let total = planes
            .checked_mul(out_hw)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total numel overflow")))?;
        if total == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (in_mem, in_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (rs_mem, rs_off, _rst) = self.ensure_contiguous_igpu(random_samples)?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, input.dtype, op)?)?;
        let indices = self
            .pool
            .alloc_uninit(checked_out_bytes(total, DType::I64, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let idx_mem = require_raw_mem(&indices)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let planes_u32 = to_u32(planes, "frac_pool2d planes")?;
        let hi_u32 = to_u32(h_in, "frac_pool2d H_in")?;
        let wi_u32 = to_u32(w_in, "frac_pool2d W_in")?;
        let ho_u32 = to_u32(h_out, "frac_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "frac_pool2d W_out")?;
        let kh_u32 = to_u32(kh, "frac_pool2d KH")?;
        let kw_u32 = to_u32(kw, "frac_pool2d KW")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_frac_max_pool2d_fwd_fp64", FRAC_POOL_FP64_SRC)
        } else {
            ("w14_frac_max_pool2d_fwd", FRAC_POOL_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, in_mem)?;
            ctx.set_arg_mem(kh, 1, rs_mem)?;
            ctx.set_arg_mem(kh, 2, out_mem)?;
            ctx.set_arg_mem(kh, 3, idx_mem)?;
            ctx.set_arg_mem(kh, 4, err_mem)?;
            ctx.set_arg_u32(kh, 5, in_off)?;
            ctx.set_arg_u32(kh, 6, rs_off)?;
            ctx.set_arg_u32(kh, 7, planes_u32)?;
            ctx.set_arg_u32(kh, 8, hi_u32)?;
            ctx.set_arg_u32(kh, 9, wi_u32)?;
            ctx.set_arg_u32(kh, 10, ho_u32)?;
            ctx.set_arg_u32(kh, 11, wo_u32)?;
            ctx.set_arg_u32(kh, 12, kh_u32)?;
            ctx.set_arg_u32(kh, 13, kw_u32)?;
            ctx.set_arg_i32(kh, 14, dtype_code)?;
            ctx.set_arg_i32(kh, 15, rs_code)
        })?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: random_samples values must be finite and in [0.0, 1.0)"
            )));
        }
        Ok((out, indices, cu, hit))
    }

    // ------------------------------------------------------------------------
    // Shared Fractional Max Pool Backward Helper (Ops 8 & 10)
    // ------------------------------------------------------------------------

    fn run_fractional_max_pool_bwd_impl(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        planes: usize,
        in_spatial: usize,
        out_spatial: usize,
        op: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = w14_float_dtype_code(grad_out.dtype)?;
        let idx_is_i64 = index_is_i64(indices.dtype, op)?;
        if grad_out.shape != indices.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} != indices shape {}",
                grad_out.shape, indices.shape
            )));
        }
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&indices, op)?;

        let in_numel = planes
            .checked_mul(in_spatial)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: in_numel overflow")))?;
        let out_numel = planes
            .checked_mul(out_spatial)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_numel overflow")))?;
        let in_bytes = checked_out_bytes(in_numel, grad_out.dtype, op)?;

        if in_numel == 0 || out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let planes_u32 = to_u32(planes, "frac_pool_bwd planes")?;
        let in_sp_u32 = to_u32(in_spatial, "frac_pool_bwd in_spatial")?;
        let out_sp_u32 = to_u32(out_spatial, "frac_pool_bwd out_spatial")?;

        if grad_out.dtype == DType::F64 && self.supports_fp64() {
            let grad_in = self.pool.alloc_zeroed(in_bytes)?;
            let gi_mem = require_raw_mem(&grad_in)?;
            let (cu, hit) = self.launch_cached_kernel(
                "w14_frac_max_pool_bwd_fp64",
                FRAC_POOL_FP64_SRC,
                &[planes],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, idx_mem)?;
                    ctx.set_arg_mem(kh, 2, gi_mem)?;
                    ctx.set_arg_mem(kh, 3, err_mem)?;
                    ctx.set_arg_u32(kh, 4, go_off)?;
                    ctx.set_arg_u32(kh, 5, idx_off)?;
                    ctx.set_arg_u32(kh, 6, planes_u32)?;
                    ctx.set_arg_u32(kh, 7, in_sp_u32)?;
                    ctx.set_arg_u32(kh, 8, out_sp_u32)?;
                    ctx.set_arg_i32(kh, 9, idx_is_i64)
                },
            )?;
            let flag = self.pool.read_u32_scalar(&err_buf)?;
            if flag != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: pooling index out of bounds for in_spatial={in_spatial}"
                )));
            }
            return Ok((grad_in, cu, hit));
        }

        let acc_f32 = self
            .pool
            .alloc_zeroed(checked_out_bytes(in_numel, DType::F32, op)?)?;
        let acc_mem = require_raw_mem(&acc_f32)?;

        let (cu1, hit1) = self.launch_cached_kernel(
            "w14_frac_max_pool_bwd_f32",
            FRAC_POOL_SRC,
            &[out_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, idx_mem)?;
                ctx.set_arg_mem(kh, 2, acc_mem)?;
                ctx.set_arg_mem(kh, 3, err_mem)?;
                ctx.set_arg_u32(kh, 4, go_off)?;
                ctx.set_arg_u32(kh, 5, idx_off)?;
                ctx.set_arg_u32(kh, 6, planes_u32)?;
                ctx.set_arg_u32(kh, 7, in_sp_u32)?;
                ctx.set_arg_u32(kh, 8, out_sp_u32)?;
                ctx.set_arg_i32(kh, 9, idx_is_i64)?;
                ctx.set_arg_i32(kh, 10, dtype_code)
            },
        )?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: pooling index out of bounds for in_spatial={in_spatial}"
            )));
        }

        if grad_out.dtype == DType::F32 {
            return Ok((acc_f32, cu1, hit1));
        }

        let grad_in = self.pool.alloc_uninit(in_bytes)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let in_numel_u32 = to_u32(in_numel, "frac_pool_bwd in_numel")?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "w14_cast_f32_to_w14",
            FRAC_POOL_SRC,
            &[in_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, acc_mem)?;
                ctx.set_arg_mem(kh, 1, gi_mem)?;
                ctx.set_arg_u32(kh, 2, in_numel_u32)?;
                ctx.set_arg_i32(kh, 3, dtype_code)
            },
        )?;
        drop(acc_f32);
        Ok((grad_in, cu1.saturating_add(cu2), hit1 && hit2))
    }

    // ------------------------------------------------------------------------
    // 8. `run_fractional_max_pool2d_bwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `fractional_max_pool2d` scatter-add backward pass for
    /// `in_shape = [N, C, H_in, W_in]`.
    pub fn run_fractional_max_pool2d_bwd(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: [usize; 4],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool2d_bwd";
        let [n, c, h_in, w_in] = in_shape;
        let (go_planes, out_hw) = match grad_out.shape.dims() {
            [gc, ho, wo] if n == 1 && *gc == c => (c, ho.checked_mul(*wo)),
            [gn, gc, ho, wo] if *gn == n && *gc == c => {
                (n.checked_mul(c).unwrap_or(0), ho.checked_mul(*wo))
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: grad_out shape {} incompatible with in_shape {in_shape:?}",
                    grad_out.shape
                )));
            }
        };
        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        if go_planes != planes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: plane count mismatch ({go_planes} vs {planes})"
            )));
        }
        let in_spatial = h_in
            .checked_mul(w_in)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: in_spatial overflow")))?;
        let out_spatial =
            out_hw.ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_spatial overflow")))?;
        self.run_fractional_max_pool_bwd_impl(
            grad_out,
            indices,
            planes,
            in_spatial,
            out_spatial,
            op,
        )
    }

    // ------------------------------------------------------------------------
    // 9. `run_fractional_max_pool3d_fwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `fractional_max_pool3d` forward pass, returning
    /// `(out, indices_i64, compile_us, hit)` matching PyTorch 2.14.1 `generate_intervals`
    /// (`samples[0]=D, samples[1]=H, samples[2]=W`) and last-NaN tie-breaking.
    pub fn run_fractional_max_pool3d_fwd(
        &self,
        input: TensorView<'_>,
        kernel_size: [usize; 3],
        output_size: [usize; 3],
        random_samples: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool3d_fwd";
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let rs_code = w14_float_dtype_code(random_samples.dtype)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&random_samples, op)?;

        let (unbatched, n, c, d_in, h_in, w_in) = match input.shape.dims() {
            [c, d, h, w] => (true, 1usize, *c, *d, *h, *w),
            [n, c, d, h, w] => (false, *n, *c, *d, *h, *w),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    input.shape
                )));
            }
        };
        if c == 0 || d_in == 0 || h_in == 0 || w_in == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-batch dims must be non-zero, got {}",
                input.shape
            )));
        }
        let [kd, kh, kw] = kernel_size;
        let [d_out, h_out, w_out] = output_size;
        if kd == 0 || kh == 0 || kw == 0 || d_out == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
            )));
        }
        if kd > d_in
            || d_out - 1 > d_in - kd
            || kh > h_in
            || h_out - 1 > h_in - kh
            || kw > w_in
            || w_out - 1 > w_in - kw
        {
            return Err(FireError::InvalidArgument(format!(
                "{op}: output_size ({d_out}, {h_out}, {w_out}) + kernel_size ({kd}, {kh}, {kw}) - 1 exceeds input ({d_in}, {h_in}, {w_in})"
            )));
        }
        let rs_dims = random_samples.shape.dims();
        let valid_rs = if unbatched {
            rs_dims == [c, 3] || rs_dims == [1, c, 3]
        } else {
            rs_dims == [n, c, 3]
        };
        if !valid_rs {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: random_samples shape {} incompatible with (N={n}, C={c}, 3)",
                random_samples.shape
            )));
        }

        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        let out_dhw = d_out
            .checked_mul(h_out)
            .and_then(|x| x.checked_mul(w_out))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_dhw overflow")))?;
        let total = planes
            .checked_mul(out_dhw)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total numel overflow")))?;
        if total == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (in_mem, in_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (rs_mem, rs_off, _rst) = self.ensure_contiguous_igpu(random_samples)?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, input.dtype, op)?)?;
        let indices = self
            .pool
            .alloc_uninit(checked_out_bytes(total, DType::I64, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let idx_mem = require_raw_mem(&indices)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let planes_u32 = to_u32(planes, "frac_pool3d planes")?;
        let di_u32 = to_u32(d_in, "frac_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "frac_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "frac_pool3d W_in")?;
        let do_u32 = to_u32(d_out, "frac_pool3d D_out")?;
        let ho_u32 = to_u32(h_out, "frac_pool3d H_out")?;
        let wo_u32 = to_u32(w_out, "frac_pool3d W_out")?;
        let kd_u32 = to_u32(kd, "frac_pool3d KD")?;
        let kh_u32 = to_u32(kh, "frac_pool3d KH")?;
        let kw_u32 = to_u32(kw, "frac_pool3d KW")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_frac_max_pool3d_fwd_fp64", FRAC_POOL_FP64_SRC)
        } else {
            ("w14_frac_max_pool3d_fwd", FRAC_POOL_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, in_mem)?;
            ctx.set_arg_mem(kh, 1, rs_mem)?;
            ctx.set_arg_mem(kh, 2, out_mem)?;
            ctx.set_arg_mem(kh, 3, idx_mem)?;
            ctx.set_arg_mem(kh, 4, err_mem)?;
            ctx.set_arg_u32(kh, 5, in_off)?;
            ctx.set_arg_u32(kh, 6, rs_off)?;
            ctx.set_arg_u32(kh, 7, planes_u32)?;
            ctx.set_arg_u32(kh, 8, di_u32)?;
            ctx.set_arg_u32(kh, 9, hi_u32)?;
            ctx.set_arg_u32(kh, 10, wi_u32)?;
            ctx.set_arg_u32(kh, 11, do_u32)?;
            ctx.set_arg_u32(kh, 12, ho_u32)?;
            ctx.set_arg_u32(kh, 13, wo_u32)?;
            ctx.set_arg_u32(kh, 14, kd_u32)?;
            ctx.set_arg_u32(kh, 15, kh_u32)?;
            ctx.set_arg_u32(kh, 16, kw_u32)?;
            ctx.set_arg_i32(kh, 17, dtype_code)?;
            ctx.set_arg_i32(kh, 18, rs_code)
        })?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: random_samples values must be finite and in [0.0, 1.0)"
            )));
        }
        Ok((out, indices, cu, hit))
    }

    // ------------------------------------------------------------------------
    // 10. `run_fractional_max_pool3d_bwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `fractional_max_pool3d` scatter-add backward pass for
    /// `in_shape = [N, C, D_in, H_in, W_in]`.
    pub fn run_fractional_max_pool3d_bwd(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: [usize; 5],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool3d_bwd";
        let [n, c, d_in, h_in, w_in] = in_shape;
        let (go_planes, out_dhw) = match grad_out.shape.dims() {
            [gc, d_o, h_o, w_o] if n == 1 && *gc == c => {
                (c, d_o.checked_mul(*h_o).and_then(|v| v.checked_mul(*w_o)))
            }
            [gn, gc, d_o, h_o, w_o] if *gn == n && *gc == c => (
                n.checked_mul(c).unwrap_or(0),
                d_o.checked_mul(*h_o).and_then(|v| v.checked_mul(*w_o)),
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: grad_out shape {} incompatible with in_shape {in_shape:?}",
                    grad_out.shape
                )));
            }
        };
        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        if go_planes != planes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: plane count mismatch ({go_planes} vs {planes})"
            )));
        }
        let in_spatial = d_in
            .checked_mul(h_in)
            .and_then(|v| v.checked_mul(w_in))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: in_spatial overflow")))?;
        let out_spatial =
            out_dhw.ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_spatial overflow")))?;
        self.run_fractional_max_pool_bwd_impl(
            grad_out,
            indices,
            planes,
            in_spatial,
            out_spatial,
            op,
        )
    }

    // ------------------------------------------------------------------------
    // 11. `run_threshold_fwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `threshold(x, threshold, value)` forward pass (`x <= threshold ? value : x`)
    /// across `F32`, `F16`, `BF16`, `FP8`, and pure-bit exact IEEE-754 `F64` (zero `cl_khr_fp64` required).
    pub fn run_threshold_fwd(
        &self,
        x: TensorView<'_>,
        threshold: f64,
        value: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "threshold_fwd";
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: threshold ({threshold}) and value ({value}) must be finite"
            )));
        }
        let dtype_code = w14_float_dtype_code(x.dtype)?;
        let _ = validate_igpu_view(&x, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "threshold_fwd numel")?;

        if x.dtype == DType::F64 {
            let thresh_bits = threshold.to_bits();
            let val_bits = value.to_bits();
            let (cu, hit) = self.launch_cached_kernel(
                "w14_threshold_f64_bits_fwd",
                THRESHOLD_SRC,
                &[numel],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, x_mem)?;
                    ctx.set_arg_mem(kh, 1, out_mem)?;
                    ctx.set_arg_u32(kh, 2, x_off)?;
                    ctx.set_arg_u32(kh, 3, n_u32)?;
                    ctx.set_arg_u64(kh, 4, thresh_bits)?;
                    ctx.set_arg_u64(kh, 5, val_bits)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let thresh_f32 = threshold as f32;
        let val_f32 = value as f32;
        let (cu, hit) = self.launch_cached_kernel(
            "w14_threshold_fwd",
            THRESHOLD_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, out_mem)?;
                ctx.set_arg_u32(kh, 2, x_off)?;
                ctx.set_arg_u32(kh, 3, n_u32)?;
                ctx.set_arg_f32(kh, 4, thresh_f32)?;
                ctx.set_arg_f32(kh, 5, val_f32)?;
                ctx.set_arg_i32(kh, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    // ------------------------------------------------------------------------
    // 12. `run_threshold_bwd`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `threshold_backward(grad_out, x, threshold)` (`x <= threshold ? 0 : grad_out`)
    /// across `F32`, `F16`, `BF16`, `FP8`, and pure-bit exact IEEE-754 `F64` (zero `cl_khr_fp64` required).
    pub fn run_threshold_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        threshold: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "threshold_bwd";
        if !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: threshold ({threshold}) must be finite"
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} != x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out dtype {} != x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let dtype_code = w14_float_dtype_code(x.dtype)?;
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&x, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _gt) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "threshold_bwd numel")?;

        if x.dtype == DType::F64 {
            let thresh_bits = threshold.to_bits();
            let (cu, hit) = self.launch_cached_kernel(
                "w14_threshold_f64_bits_bwd",
                THRESHOLD_SRC,
                &[numel],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, g_mem)?;
                    ctx.set_arg_mem(kh, 1, x_mem)?;
                    ctx.set_arg_mem(kh, 2, out_mem)?;
                    ctx.set_arg_u32(kh, 3, g_off)?;
                    ctx.set_arg_u32(kh, 4, x_off)?;
                    ctx.set_arg_u32(kh, 5, n_u32)?;
                    ctx.set_arg_u64(kh, 6, thresh_bits)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let thresh_f32 = threshold as f32;
        let (cu, hit) = self.launch_cached_kernel(
            "w14_threshold_bwd",
            THRESHOLD_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, g_mem)?;
                ctx.set_arg_mem(kh, 1, x_mem)?;
                ctx.set_arg_mem(kh, 2, out_mem)?;
                ctx.set_arg_u32(kh, 3, g_off)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_f32(kh, 6, thresh_f32)?;
                ctx.set_arg_i32(kh, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    // ------------------------------------------------------------------------
    // 13 & 14. `run_rrelu_fwd` & `run_rrelu_bwd`
    // ------------------------------------------------------------------------

    fn materialize_expanded_noise(
        &self,
        noise: TensorView<'_>,
        target_shape: &Shape,
        op: &str,
    ) -> FireResult<(ClMem, u32, Option<IgpuBuffer>, u64, bool)> {
        let n_buf = validate_igpu_view(&noise, op)?;
        if noise.shape == target_shape && noise.is_contiguous() {
            return Ok((
                require_raw_mem(n_buf)?,
                to_u32(noise.offset, "rrelu noise_off")?,
                None,
                0,
                true,
            ));
        }
        let expanded = noise
            .strides
            .expand(noise.shape, target_shape)
            .map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: noise shape {} is not broadcastable to {target_shape}",
                    noise.shape
                ))
            })?;
        let (mat, cu, hit) = self.strided_copy_any(
            n_buf,
            noise.dtype.byte_size(),
            noise.offset,
            target_shape,
            &expanded,
        )?;
        let mem = require_raw_mem(&mat)?;
        Ok((mem, 0u32, Some(mat), cu, hit))
    }

    /// Executes native OpenCL `rrelu(x, noise)` forward pass (`x <= 0 ? x * noise : x`),
    /// supporting same-shape or broadcastable `noise` across `F32`/`F16`/`BF16`/`FP8`/`F64`.
    pub fn run_rrelu_fwd(
        &self,
        x: TensorView<'_>,
        noise: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "rrelu_fwd";
        let x_code = w14_float_dtype_code(x.dtype)?;
        let n_code = w14_float_dtype_code(noise.dtype)?;
        let _ = validate_igpu_view(&x, op)?;
        let _ = validate_igpu_view(&noise, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = noise.strides.expand(noise.shape, x.shape).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: noise shape {} is not broadcastable to {}",
                    noise.shape, x.shape
                ))
            })?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (n_mem, n_off, _nt, cu_n, hit_n) =
            self.materialize_expanded_noise(noise, x.shape, op)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "rrelu_fwd numel")?;

        let use_fp64 = (x.dtype == DType::F64 || noise.dtype == DType::F64) && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_rrelu_fwd_fp64", RRELU_FP64_SRC)
        } else {
            ("w14_rrelu_fwd", RRELU_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[numel], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, x_mem)?;
            ctx.set_arg_mem(kh, 1, n_mem)?;
            ctx.set_arg_mem(kh, 2, out_mem)?;
            ctx.set_arg_u32(kh, 3, x_off)?;
            ctx.set_arg_u32(kh, 4, n_off)?;
            ctx.set_arg_u32(kh, 5, n_u32)?;
            ctx.set_arg_i32(kh, 6, x_code)?;
            ctx.set_arg_i32(kh, 7, n_code)
        })?;
        Ok((out, cu_n.saturating_add(cu), hit_n && hit))
    }

    /// Executes native OpenCL `rrelu_backward(grad_out, x, noise)` (`x > 0 ? grad_out : grad_out * noise`).
    pub fn run_rrelu_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        noise: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "rrelu_bwd";
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} != x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out dtype {} != x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let x_code = w14_float_dtype_code(x.dtype)?;
        let n_code = w14_float_dtype_code(noise.dtype)?;
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&x, op)?;
        let _ = validate_igpu_view(&noise, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = noise.strides.expand(noise.shape, x.shape).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: noise shape {} is not broadcastable to {}",
                    noise.shape, x.shape
                ))
            })?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _gt) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (n_mem, n_off, _nt, cu_n, hit_n) =
            self.materialize_expanded_noise(noise, x.shape, op)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "rrelu_bwd numel")?;

        let use_fp64 = (x.dtype == DType::F64 || noise.dtype == DType::F64) && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_rrelu_bwd_fp64", RRELU_FP64_SRC)
        } else {
            ("w14_rrelu_bwd", RRELU_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[numel], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, g_mem)?;
            ctx.set_arg_mem(kh, 1, x_mem)?;
            ctx.set_arg_mem(kh, 2, n_mem)?;
            ctx.set_arg_mem(kh, 3, out_mem)?;
            ctx.set_arg_u32(kh, 4, g_off)?;
            ctx.set_arg_u32(kh, 5, x_off)?;
            ctx.set_arg_u32(kh, 6, n_off)?;
            ctx.set_arg_u32(kh, 7, n_u32)?;
            ctx.set_arg_i32(kh, 8, x_code)?;
            ctx.set_arg_i32(kh, 9, n_code)
        })?;
        Ok((out, cu_n.saturating_add(cu), hit_n && hit))
    }

    // ------------------------------------------------------------------------
    // Shared CSR/BSR `crow` On-Device Validator (Ops 15 & 16)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn validate_crow_on_device(
        &self,
        crow_mem: ClMem,
        crow_off: u32,
        num_rows: usize,
        nnz: usize,
        crow_is_i64: i32,
        require_ends: bool,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let rows_u32 = to_u32(num_rows, "validate_crow num_rows")?;
        let nnz_u32 = to_u32(nnz, "validate_crow nnz")?;
        let req_u32 = u32::from(require_ends);
        let global_sz = num_rows.max(1);
        let (cu, hit) = self.launch_cached_kernel(
            "w14_validate_crow",
            VALIDATE_CROW_SRC,
            &[global_sz],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, err_mem)?;
                ctx.set_arg_u32(kh, 2, crow_off)?;
                ctx.set_arg_u32(kh, 3, rows_u32)?;
                ctx.set_arg_u32(kh, 4, nnz_u32)?;
                ctx.set_arg_i32(kh, 5, crow_is_i64)?;
                ctx.set_arg_u32(kh, 6, req_u32)
            },
        )?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid crow_indices range (must be monotonic within 0..={nnz})"
            )));
        }
        Ok((cu, hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_active_cols_on_device(
        &self,
        crow_mem: ClMem,
        crow_off: u32,
        col_mem: ClMem,
        col_off: u32,
        num_rows: usize,
        nnz: usize,
        k_limit: usize,
        crow_is_i64: i32,
        col_is_i64: i32,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        if num_rows == 0 || nnz == 0 {
            return Ok((0, true));
        }
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let rows_u32 = to_u32(num_rows, "validate_active_cols num_rows")?;
        let nnz_u32 = to_u32(nnz, "validate_active_cols nnz")?;
        let k_u32 = to_u32(k_limit, "validate_active_cols k_limit")?;
        let (cu, hit) = self.launch_cached_kernel(
            "w14_validate_active_cols",
            VALIDATE_CROW_SRC,
            &[nnz],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, col_mem)?;
                ctx.set_arg_mem(kh, 2, err_mem)?;
                ctx.set_arg_u32(kh, 3, crow_off)?;
                ctx.set_arg_u32(kh, 4, col_off)?;
                ctx.set_arg_u32(kh, 5, rows_u32)?;
                ctx.set_arg_u32(kh, 6, nnz_u32)?;
                ctx.set_arg_u32(kh, 7, k_u32)?;
                ctx.set_arg_i32(kh, 8, crow_is_i64)?;
                ctx.set_arg_i32(kh, 9, col_is_i64)
            },
        )?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: block column index out of bounds for k_blocks={k_limit}"
            )));
        }
        Ok((cu, hit))
    }

    // ------------------------------------------------------------------------
    // 15. `run_bsr_spmm`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL BSR (Block Sparse Row) SpMM:
    /// `A_bsr[m_blocks * block_r, k_blocks * block_c] @ dense[K, n_cols] -> [m_blocks * block_r, n_cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bsr_spmm(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        vals: TensorView<'_>,
        dense: TensorView<'_>,
        m_blocks: usize,
        block_r: usize,
        block_c: usize,
        n_cols: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "bsr_spmm";
        let crow_is_i64 = index_is_i64(crow.dtype, "bsr_spmm crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "bsr_spmm col")?;
        let dtype_code = w14_float_dtype_code(vals.dtype)?;
        if dense.dtype != vals.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: vals dtype {} != dense dtype {}",
                vals.dtype, dense.dtype
            )));
        }
        if crow.shape.rank() != 1 || crow.shape.dims()[0] != m_blocks + 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: crow shape {} must be [m_blocks + 1 = {}]",
                crow.shape,
                m_blocks + 1
            )));
        }
        if col.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: col must be 1D [nnz_blocks], got {}",
                col.shape
            )));
        }
        let nnz_blocks = col.shape.dims()[0];
        if vals.shape.dims() != [nnz_blocks, block_r, block_c] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: vals shape {} must be [{nnz_blocks}, {block_r}, {block_c}]",
                vals.shape
            )));
        }
        if dense.shape.rank() != 2 || dense.shape.dims()[1] != n_cols {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: dense shape {} must be [K, {n_cols}]",
                dense.shape
            )));
        }
        let k_total = dense.shape.dims()[0];
        let k_blocks = if block_c == 0 {
            if k_total != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: block_c == 0 requires K == 0, got K={k_total}"
                )));
            }
            0usize
        } else {
            if !k_total.is_multiple_of(block_c) {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: dense K ({k_total}) must be divisible by block_c ({block_c})"
                )));
            }
            k_total / block_c
        };

        let _ = validate_igpu_view(&crow, op)?;
        let _ = validate_igpu_view(&col, op)?;
        let _ = validate_igpu_view(&vals, op)?;
        let b_buf = validate_igpu_view(&dense, op)?;

        let m_rows = m_blocks
            .checked_mul(block_r)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: M overflow")))?;
        let total = m_rows
            .checked_mul(n_cols)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output numel overflow")))?;

        // `crow` always has length `m_blocks + 1 >= 1`.
        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;

        if total == 0 {
            let (cu_v, hit_v) = self.validate_crow_on_device(
                crow_mem,
                crow_off,
                m_blocks,
                nnz_blocks,
                crow_is_i64,
                false,
                op,
            )?;
            let (cu_c, hit_c) = if m_blocks > 0 && nnz_blocks > 0 {
                let (col_mem, col_off, _colt) = self.ensure_contiguous_igpu(col)?;
                self.validate_active_cols_on_device(
                    crow_mem,
                    crow_off,
                    col_mem,
                    col_off,
                    m_blocks,
                    nnz_blocks,
                    k_blocks,
                    crow_is_i64,
                    col_is_i64,
                    op,
                )?
            } else {
                (0, true)
            };
            return Ok((
                self.pool.alloc_zeroed(0)?,
                cu_v.saturating_add(cu_c),
                hit_v && hit_c,
            ));
        }

        let (col_mem, col_off, _colt) = if nnz_blocks > 0 {
            self.ensure_contiguous_igpu(col)?
        } else {
            (crow_mem, 0u32, None)
        };
        let (val_mem, val_off, _vt) = if vals.shape.checked_numel()? > 0 {
            self.ensure_contiguous_igpu(vals)?
        } else {
            (crow_mem, 0u32, None)
        };
        let (b_mem, b_off, sb_r, sb_c) = if dense.shape.checked_numel()? > 0 {
            (
                require_raw_mem(b_buf)?,
                to_u32(dense.offset, "bsr_spmm b_off")?,
                to_u32(dense.strides.as_slice()[0], "bsr_spmm sb_r")?,
                to_u32(dense.strides.as_slice()[1], "bsr_spmm sb_c")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, vals.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let mb_u32 = to_u32(m_blocks, "bsr_spmm m_blocks")?;
        let kb_u32 = to_u32(k_blocks, "bsr_spmm k_blocks")?;
        let br_u32 = to_u32(block_r, "bsr_spmm block_r")?;
        let bc_u32 = to_u32(block_c, "bsr_spmm block_c")?;
        let n_u32 = to_u32(n_cols, "bsr_spmm n_cols")?;
        let nnzb_u32 = to_u32(nnz_blocks, "bsr_spmm nnz_blocks")?;

        let use_fp64 = vals.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_bsr_spmm_fp64", BSR_SPMM_FP64_SRC)
        } else {
            ("w14_bsr_spmm", BSR_SPMM_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, crow_mem)?;
            ctx.set_arg_mem(kh, 1, col_mem)?;
            ctx.set_arg_mem(kh, 2, val_mem)?;
            ctx.set_arg_mem(kh, 3, b_mem)?;
            ctx.set_arg_mem(kh, 4, out_mem)?;
            ctx.set_arg_mem(kh, 5, err_mem)?;
            ctx.set_arg_u32(kh, 6, crow_off)?;
            ctx.set_arg_u32(kh, 7, col_off)?;
            ctx.set_arg_u32(kh, 8, val_off)?;
            ctx.set_arg_u32(kh, 9, b_off)?;
            ctx.set_arg_u32(kh, 10, sb_r)?;
            ctx.set_arg_u32(kh, 11, sb_c)?;
            ctx.set_arg_u32(kh, 12, mb_u32)?;
            ctx.set_arg_u32(kh, 13, kb_u32)?;
            ctx.set_arg_u32(kh, 14, br_u32)?;
            ctx.set_arg_u32(kh, 15, bc_u32)?;
            ctx.set_arg_u32(kh, 16, n_u32)?;
            ctx.set_arg_u32(kh, 17, nnzb_u32)?;
            ctx.set_arg_i32(kh, 18, crow_is_i64)?;
            ctx.set_arg_i32(kh, 19, col_is_i64)?;
            ctx.set_arg_i32(kh, 20, dtype_code)
        })?;

        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid BSR crow_indices range (must satisfy 0 <= start <= end <= nnz_blocks={nnz_blocks})"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: block column index out of bounds for k_blocks={k_blocks}"
            )));
        }
        Ok((out, cu, hit))
    }

    // ------------------------------------------------------------------------
    // 16. `run_sampled_addmm_csr`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL CSR Sampled AddMM:
    /// `out_vals[p] = beta * vals[p] + alpha * (mat1 @ mat2)[row(p), col[p]]`
    /// returning the updated `[nnz]` CSR values buffer with zero atomics and zero CPU fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sampled_addmm_csr(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        vals: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
        beta: f32,
        alpha: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "sampled_addmm_csr";
        let crow_is_i64 = index_is_i64(crow.dtype, "sampled_addmm_csr crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "sampled_addmm_csr col")?;
        let dtype_code = w14_float_dtype_code(vals.dtype)?;
        if mat1.dtype != vals.dtype || mat2.dtype != vals.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: vals ({}), mat1 ({}), and mat2 ({}) dtypes must match",
                vals.dtype, mat1.dtype, mat2.dtype
            )));
        }
        if crow.shape.rank() != 1 || crow.shape.dims()[0] != m + 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: crow shape {} must be [m + 1 = {}]",
                crow.shape,
                m + 1
            )));
        }
        if col.shape.rank() != 1 || vals.shape.rank() != 1 || col.shape.dims() != vals.shape.dims()
        {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: col ({}) and vals ({}) must be 1D with equal nnz",
                col.shape, vals.shape
            )));
        }
        if mat1.shape.dims() != [m, k] || mat2.shape.dims() != [k, n] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: mat1 ({}) must be [{m}, {k}] and mat2 ({}) must be [{k}, {n}]",
                mat1.shape, mat2.shape
            )));
        }

        let nnz = vals.shape.dims()[0];
        let _ = validate_igpu_view(&crow, op)?;
        let _ = validate_igpu_view(&col, op)?;
        let _ = validate_igpu_view(&vals, op)?;
        let m1_buf = validate_igpu_view(&mat1, op)?;
        let m2_buf = validate_igpu_view(&mat2, op)?;

        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;
        let (cu_v, hit_v) =
            self.validate_crow_on_device(crow_mem, crow_off, m, nnz, crow_is_i64, false, op)?;
        if nnz == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, cu_v, hit_v));
        }

        let (col_mem, col_off, _colt) = self.ensure_contiguous_igpu(col)?;
        let (val_mem, val_off, _vt) = self.ensure_contiguous_igpu(vals)?;

        let (m1_mem, m1_off, m1_sr, m1_sc) = if mat1.shape.checked_numel()? > 0 {
            (
                require_raw_mem(m1_buf)?,
                to_u32(mat1.offset, "sampled_addmm mat1_off")?,
                to_u32(mat1.strides.as_slice()[0], "sampled_addmm m1_sr")?,
                to_u32(mat1.strides.as_slice()[1], "sampled_addmm m1_sc")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };
        let (m2_mem, m2_off, m2_sr, m2_sc) = if mat2.shape.checked_numel()? > 0 {
            (
                require_raw_mem(m2_buf)?,
                to_u32(mat2.offset, "sampled_addmm mat2_off")?,
                to_u32(mat2.strides.as_slice()[0], "sampled_addmm m2_sr")?,
                to_u32(mat2.strides.as_slice()[1], "sampled_addmm m2_sc")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(nnz, vals.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let m_u32 = to_u32(m, "sampled_addmm m")?;
        let k_u32 = to_u32(k, "sampled_addmm k")?;
        let n_u32 = to_u32(n, "sampled_addmm n")?;
        let nnz_u32 = to_u32(nnz, "sampled_addmm nnz")?;

        let use_fp64 = vals.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_sampled_addmm_csr_fp64", SAMPLED_ADDMM_CSR_FP64_SRC)
        } else {
            ("w14_sampled_addmm_csr", SAMPLED_ADDMM_CSR_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[nnz], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, crow_mem)?;
            ctx.set_arg_mem(kh, 1, col_mem)?;
            ctx.set_arg_mem(kh, 2, val_mem)?;
            ctx.set_arg_mem(kh, 3, m1_mem)?;
            ctx.set_arg_mem(kh, 4, m2_mem)?;
            ctx.set_arg_mem(kh, 5, out_mem)?;
            ctx.set_arg_mem(kh, 6, err_mem)?;
            ctx.set_arg_u32(kh, 7, crow_off)?;
            ctx.set_arg_u32(kh, 8, col_off)?;
            ctx.set_arg_u32(kh, 9, val_off)?;
            ctx.set_arg_u32(kh, 10, m1_off)?;
            ctx.set_arg_u32(kh, 11, m1_sr)?;
            ctx.set_arg_u32(kh, 12, m1_sc)?;
            ctx.set_arg_u32(kh, 13, m2_off)?;
            ctx.set_arg_u32(kh, 14, m2_sr)?;
            ctx.set_arg_u32(kh, 15, m2_sc)?;
            ctx.set_arg_u32(kh, 16, m_u32)?;
            ctx.set_arg_u32(kh, 17, k_u32)?;
            ctx.set_arg_u32(kh, 18, n_u32)?;
            ctx.set_arg_u32(kh, 19, nnz_u32)?;
            ctx.set_arg_f32(kh, 20, beta)?;
            ctx.set_arg_f32(kh, 21, alpha)?;
            ctx.set_arg_i32(kh, 22, crow_is_i64)?;
            ctx.set_arg_i32(kh, 23, col_is_i64)?;
            ctx.set_arg_i32(kh, 24, dtype_code)
        })?;

        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid CSR crow_indices for m={m}, nnz={nnz}"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: column index out of bounds for n={n}"
            )));
        }
        Ok((out, cu_v.saturating_add(cu), hit_v && hit))
    }

    // ------------------------------------------------------------------------
    // 17. `run_semi_structured_2_4_mm`
    // ------------------------------------------------------------------------

    /// Executes native OpenCL `2:4` semi-structured sparse-dense matrix multiplication:
    /// `out[i, j] = sum_{g=0..K/4} (comp[i, 2g] * rhs[4g + i0, j] + comp[i, 2g + 1] * rhs[4g + i1, j])`
    /// with zero CPU fallback (`cpu_fallback_ops == 0`) across `F32`/`F16`/`BF16`/`FP8`/`F64`.
    pub fn run_semi_structured_2_4_mm(
        &self,
        compressed_values: TensorView<'_>,
        metadata: TensorView<'_>,
        rhs: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "semi_structured_2_4_mm";
        let dtype_code = w14_float_dtype_code(compressed_values.dtype)?;
        if rhs.dtype != compressed_values.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: rhs dtype {} != compressed_values dtype {}",
                rhs.dtype, compressed_values.dtype
            )));
        }
        if metadata.dtype != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: metadata must have U8 dtype, got {}",
                metadata.dtype
            )));
        }
        if !k.is_multiple_of(4) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: trailing dimension K ({k}) must be divisible by 4"
            )));
        }
        let comp_k = k / 2;
        let groups = k / 4;
        if compressed_values.shape.dims() != [m, comp_k] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected compressed_values shape [{m}, {comp_k}], got {}",
                compressed_values.shape
            )));
        }
        if metadata.shape.dims() != [m, groups] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected metadata shape [{m}, {groups}], got {}",
                metadata.shape
            )));
        }
        if rhs.shape.dims() != [k, n] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected rhs shape [{k}, {n}], got {}",
                rhs.shape
            )));
        }

        let comp_buf = validate_igpu_view(&compressed_values, op)?;
        let meta_buf = validate_igpu_view(&metadata, op)?;
        let rhs_buf = validate_igpu_view(&rhs, op)?;

        let total = m
            .checked_mul(n)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output numel overflow")))?;
        let meta_numel = m
            .checked_mul(groups)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: metadata numel overflow")))?;

        if m == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if groups == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(checked_out_bytes(total, compressed_values.dtype, op)?)?,
                0,
                true,
            ));
        }

        let m_mem = require_raw_mem(meta_buf)?;
        let m_off = to_u32(metadata.offset, "semi_structured_2_4_mm m_off")?;
        let m_sr = to_u32(
            metadata.strides.as_slice()[0],
            "semi_structured_2_4_mm m_sr",
        )?;
        let m_sc = to_u32(
            metadata.strides.as_slice()[1],
            "semi_structured_2_4_mm m_sc",
        )?;
        let m_u32 = to_u32(m, "semi_structured_2_4_mm m")?;
        let groups_u32 = to_u32(groups, "semi_structured_2_4_mm groups")?;

        if n == 0 {
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let (cu, hit) = self.launch_cached_kernel(
                "w14_validate_semi_structured_2_4_meta",
                SEMI_STRUCTURED_2_4_MM_SRC,
                &[meta_numel],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, m_mem)?;
                    ctx.set_arg_mem(kh, 1, err_mem)?;
                    ctx.set_arg_u32(kh, 2, m_off)?;
                    ctx.set_arg_u32(kh, 3, m_sr)?;
                    ctx.set_arg_u32(kh, 4, m_sc)?;
                    ctx.set_arg_u32(kh, 5, m_u32)?;
                    ctx.set_arg_u32(kh, 6, groups_u32)
                },
            )?;
            let flag = self.pool.read_u32_scalar(&err_buf)?;
            if flag != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: invalid 2:4 metadata byte (expected upper 4 bits 0 and i0 < i1)"
                )));
            }
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        }

        let c_mem = require_raw_mem(comp_buf)?;
        let c_off = to_u32(compressed_values.offset, "semi_structured_2_4_mm c_off")?;
        let c_sr = to_u32(
            compressed_values.strides.as_slice()[0],
            "semi_structured_2_4_mm c_sr",
        )?;
        let c_sc = to_u32(
            compressed_values.strides.as_slice()[1],
            "semi_structured_2_4_mm c_sc",
        )?;

        let r_mem = require_raw_mem(rhs_buf)?;
        let r_off = to_u32(rhs.offset, "semi_structured_2_4_mm r_off")?;
        let r_sr = to_u32(rhs.strides.as_slice()[0], "semi_structured_2_4_mm r_sr")?;
        let r_sc = to_u32(rhs.strides.as_slice()[1], "semi_structured_2_4_mm r_sc")?;
        let n_u32 = to_u32(n, "semi_structured_2_4_mm n")?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, compressed_values.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let use_fp64 = compressed_values.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            (
                "w14_semi_structured_2_4_mm_fp64",
                SEMI_STRUCTURED_2_4_MM_FP64_SRC,
            )
        } else {
            ("w14_semi_structured_2_4_mm", SEMI_STRUCTURED_2_4_MM_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, c_mem)?;
            ctx.set_arg_mem(kh, 1, m_mem)?;
            ctx.set_arg_mem(kh, 2, r_mem)?;
            ctx.set_arg_mem(kh, 3, out_mem)?;
            ctx.set_arg_mem(kh, 4, err_mem)?;
            ctx.set_arg_u32(kh, 5, c_off)?;
            ctx.set_arg_u32(kh, 6, c_sr)?;
            ctx.set_arg_u32(kh, 7, c_sc)?;
            ctx.set_arg_u32(kh, 8, m_off)?;
            ctx.set_arg_u32(kh, 9, m_sr)?;
            ctx.set_arg_u32(kh, 10, m_sc)?;
            ctx.set_arg_u32(kh, 11, r_off)?;
            ctx.set_arg_u32(kh, 12, r_sr)?;
            ctx.set_arg_u32(kh, 13, r_sc)?;
            ctx.set_arg_u32(kh, 14, m_u32)?;
            ctx.set_arg_u32(kh, 15, groups_u32)?;
            ctx.set_arg_u32(kh, 16, n_u32)?;
            ctx.set_arg_i32(kh, 17, dtype_code)
        })?;

        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid 2:4 metadata byte (expected upper 4 bits 0 and i0 < i1)"
            )));
        }
        Ok((out, cu, hit))
    }
}

// ============================================================================
// Live OpenCL iGPU Unit & Parity Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{require_igpu, StorageBuffer};
    use fire_types::Strides;

    fn igpu_f32(ctx: &IgpuContext, vals: &[f32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc f32"))
    }

    fn igpu_f64(ctx: &IgpuContext, vals: &[f64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc f64"))
    }

    fn igpu_bf16(ctx: &IgpuContext, vals: &[f32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let bits = (v.to_bits() >> 16) as u16;
            bytes.extend_from_slice(&bits.to_le_bytes());
        }
        StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc bf16"))
    }

    fn igpu_i32(ctx: &IgpuContext, vals: &[i32]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc i32"))
    }

    fn igpu_i64(ctx: &IgpuContext, vals: &[i64]) -> StorageBuffer {
        let mut bytes = Vec::with_capacity(vals.len() * 8);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc i64"))
    }

    fn igpu_bool(ctx: &IgpuContext, vals: &[bool]) -> StorageBuffer {
        let bytes: Vec<u8> = vals.iter().map(|&b| u8::from(b)).collect();
        StorageBuffer::Igpu(ctx.alloc_from_bytes(&bytes).expect("alloc bool"))
    }

    fn read_f32(buf: &IgpuBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("read f32");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn read_f64(buf: &IgpuBuffer) -> Vec<f64> {
        let bytes = buf.read_to_host_bytes().expect("read f64");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect()
    }

    fn read_bf16(buf: &IgpuBuffer) -> Vec<f32> {
        let bytes = buf.read_to_host_bytes().expect("read bf16");
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect()
    }

    fn read_i64(buf: &IgpuBuffer) -> Vec<i64> {
        let bytes = buf.read_to_host_bytes().expect("read i64");
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect()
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

    fn assert_close(a: &[f32], b: &[f32], tol: f32, label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: len mismatch");
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            if x.is_infinite() && y.is_infinite() && x.is_sign_positive() == y.is_sign_positive() {
                continue;
            }
            let diff = (x - y).abs();
            assert!(
                diff <= tol,
                "{label}[{i}]: got {x}, expected {y} (diff {diff} > tol {tol})"
            );
        }
    }

    #[test]
    fn wave14_igpu_flex_attention_all_modes_and_gradcheck() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");
        let (b, hq, hkv, tq, tk, d, dv) = (1usize, 4, 2, 4, 4, 4, 3);
        let sq = Shape::new(&[b, hq, tq, d]);
        let sk = Shape::new(&[b, hkv, tk, d]);
        let sv = Shape::new(&[b, hkv, tk, dv]);
        let so = Shape::new(&[b, hq, tq, dv]);
        let slse = Shape::new(&[b, hq, tq]);
        let stq = Strides::contiguous(&sq);
        let stk = Strides::contiguous(&sk);
        let stv = Strides::contiguous(&sv);
        let sto = Strides::contiguous(&so);
        let stlse = Strides::contiguous(&slse);

        let q_vals: Vec<f32> = (0..sq.numel())
            .map(|i| ((i as f32) * 0.37).sin() * 0.7)
            .collect();
        let k_vals: Vec<f32> = (0..sk.numel())
            .map(|i| ((i as f32) * 0.53).cos() * 0.6)
            .collect();
        let v_vals: Vec<f32> = (0..sv.numel())
            .map(|i| ((i as f32) * 0.29).sin() * 0.8)
            .collect();
        let go_vals: Vec<f32> = (0..so.numel())
            .map(|i| ((i as f32) * 0.41).cos() * 0.5)
            .collect();

        let q_buf = igpu_f32(ctx, &q_vals);
        let k_buf = igpu_f32(ctx, &k_vals);
        let v_buf = igpu_f32(ctx, &v_vals);
        let go_buf = igpu_f32(ctx, &go_vals);

        let sbias = Shape::new(&[1, hq, 1, tk]);
        let stbias = Strides::contiguous(&sbias);
        let bias_vals: Vec<f32> = (0..sbias.numel())
            .map(|i| ((i as f32) * 0.21).sin() * 0.3)
            .collect();
        let bias_buf = igpu_f32(ctx, &bias_vals);

        let sdoc = Shape::new(&[b, tq]);
        let stdoc = Strides::contiguous(&sdoc);
        let doc_buf = igpu_i32(ctx, &[0, 0, 1, 1]);

        let sslope = Shape::new(&[hq]);
        let stslope = Strides::contiguous(&sslope);
        let slope_buf = igpu_f32(ctx, &[0.5, 0.25, 0.125, 0.0625]);

        let sbm = Shape::new(&[1, 1, tq, tk]);
        let stbm = Strides::contiguous(&sbm);
        // Row 0 completely masked to verify zero-NaN all-masked handling!
        let bm_vals = vec![
            false, false, false, false, // row 0 all-masked
            true, true, false, false, // row 1
            true, true, true, false, // row 2
            false, true, true, true, // row 3
        ];
        let bm_buf = igpu_bool(ctx, &bm_vals);

        let scale = 0.5f32;
        let softcap = 2.5f32;
        let window = 2i32;

        // Test all 8 score_mod codes + block_mask + analytical finite-difference gradcheck.
        for code in 0u8..=7u8 {
            let opt_bias = (code == 7).then(|| tv(&bias_buf, &sbias, &stbias, DType::F32));
            let opt_doc = (code == 6).then(|| tv(&doc_buf, &sdoc, &stdoc, DType::I32));
            let opt_slopes = (code == 3).then(|| tv(&slope_buf, &sslope, &stslope, DType::F32));
            let opt_bm = (code == 0).then(|| tv(&bm_buf, &sbm, &stbm, DType::Bool));

            let (out_buf, lse_buf, _, _) = ctx
                .run_flex_attention_fwd(
                    tv(&q_buf, &sq, &stq, DType::F32),
                    tv(&k_buf, &sk, &stk, DType::F32),
                    tv(&v_buf, &sv, &stv, DType::F32),
                    opt_bias,
                    opt_bm,
                    opt_doc,
                    opt_slopes,
                    code,
                    scale,
                    softcap,
                    window,
                )
                .expect("flex fwd");
            let out_host = read_f32(&out_buf);
            let lse_host = read_f32(&lse_buf);
            assert!(
                out_host.iter().all(|x| !x.is_nan()),
                "code={code}: out has NaN"
            );
            if code == 0 {
                // Row 0 of every head is all-masked -> out == 0.0, lse == -inf
                for h in 0..hq {
                    assert_eq!(lse_host[h * tq], f32::NEG_INFINITY);
                    for j in 0..dv {
                        assert_eq!(out_host[(h * tq) * dv + j], 0.0);
                    }
                }
            }

            let out_s = StorageBuffer::Igpu(out_buf);
            let lse_s = StorageBuffer::Igpu(lse_buf);
            let (dq_b, dk_b, dv_b, db_opt, _, _) = ctx
                .run_flex_attention_bwd(
                    tv(&go_buf, &so, &sto, DType::F32),
                    tv(&q_buf, &sq, &stq, DType::F32),
                    tv(&k_buf, &sk, &stk, DType::F32),
                    tv(&v_buf, &sv, &stv, DType::F32),
                    tv(&out_s, &so, &sto, DType::F32),
                    tv(&lse_s, &slse, &stlse, DType::F32),
                    opt_bias,
                    opt_bm,
                    opt_doc,
                    opt_slopes,
                    code,
                    scale,
                    softcap,
                    window,
                )
                .expect("flex bwd");

            let dq = read_f32(&dq_b);
            let dk = read_f32(&dk_b);
            let dv_g = read_f32(&dv_b);
            assert!(dq.iter().all(|x| !x.is_nan()), "code={code}: dq has NaN");
            assert!(dk.iter().all(|x| !x.is_nan()), "code={code}: dk has NaN");
            assert!(dv_g.iter().all(|x| !x.is_nan()), "code={code}: dv has NaN");

            // Finite-difference spot-check on SoftcapCausal (5) and BiasTensor (7)
            if code == 5 || code == 7 {
                let eps = 1e-3f32;
                let loss_of = |qv: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
                    let qb = igpu_f32(ctx, qv);
                    let kb = igpu_f32(ctx, kv);
                    let vb = igpu_f32(ctx, vv);
                    let bb = igpu_f32(ctx, bv);
                    let ob = (code == 7).then(|| tv(&bb, &sbias, &stbias, DType::F32));
                    let (o, _, _, _) = ctx
                        .run_flex_attention_fwd(
                            tv(&qb, &sq, &stq, DType::F32),
                            tv(&kb, &sk, &stk, DType::F32),
                            tv(&vb, &sv, &stv, DType::F32),
                            ob,
                            None,
                            None,
                            None,
                            code,
                            scale,
                            softcap,
                            window,
                        )
                        .expect("fd fwd");
                    read_f32(&o)
                        .iter()
                        .zip(&go_vals)
                        .map(|(&a, &g)| a * g)
                        .sum()
                };
                for idx in [0, 7, 19, sq.numel() - 1] {
                    let mut qp = q_vals.clone();
                    let mut qm = q_vals.clone();
                    qp[idx] += eps;
                    qm[idx] -= eps;
                    let fd = (loss_of(&qp, &k_vals, &v_vals, &bias_vals)
                        - loss_of(&qm, &k_vals, &v_vals, &bias_vals))
                        / (2.0 * eps);
                    assert!(
                        (dq[idx] - fd).abs() < 2e-3,
                        "code={code} dQ[{idx}]: analytical={} vs fd={fd}",
                        dq[idx]
                    );
                }
                for idx in [0, 5, sk.numel() - 1] {
                    let mut kp = k_vals.clone();
                    let mut km = k_vals.clone();
                    kp[idx] += eps;
                    km[idx] -= eps;
                    let fd = (loss_of(&q_vals, &kp, &v_vals, &bias_vals)
                        - loss_of(&q_vals, &km, &v_vals, &bias_vals))
                        / (2.0 * eps);
                    assert!(
                        (dk[idx] - fd).abs() < 2e-3,
                        "code={code} dK[{idx}]: analytical={} vs fd={fd}",
                        dk[idx]
                    );
                }
                for idx in [0, 4, sv.numel() - 1] {
                    let mut vp = v_vals.clone();
                    let mut vm = v_vals.clone();
                    vp[idx] += eps;
                    vm[idx] -= eps;
                    let fd = (loss_of(&q_vals, &k_vals, &vp, &bias_vals)
                        - loss_of(&q_vals, &k_vals, &vm, &bias_vals))
                        / (2.0 * eps);
                    assert!(
                        (dv_g[idx] - fd).abs() < 2e-3,
                        "code={code} dV[{idx}]: analytical={} vs fd={fd}",
                        dv_g[idx]
                    );
                }
                if code == 7 {
                    let db = read_f32(db_opt.as_ref().expect("dbias"));
                    assert_eq!(db.len(), sbias.numel());
                    for idx in 0..sbias.numel() {
                        let mut bp = bias_vals.clone();
                        let mut bm = bias_vals.clone();
                        bp[idx] += eps;
                        bm[idx] -= eps;
                        let fd = (loss_of(&q_vals, &k_vals, &v_vals, &bp)
                            - loss_of(&q_vals, &k_vals, &v_vals, &bm))
                            / (2.0 * eps);
                        assert!(
                            (db[idx] - fd).abs() < 2e-3,
                            "code=7 dBias[{idx}]: analytical={} vs fd={fd}",
                            db[idx]
                        );
                    }
                }
            }
        }

        // Verify BF16 and F64 paths compile & run natively with zero errors.
        let q_bf = igpu_bf16(ctx, &q_vals);
        let k_bf = igpu_bf16(ctx, &k_vals);
        let v_bf = igpu_bf16(ctx, &v_vals);
        let (out_bf, lse_bf, _, _) = ctx
            .run_flex_attention_fwd(
                tv(&q_bf, &sq, &stq, DType::BF16),
                tv(&k_bf, &sk, &stk, DType::BF16),
                tv(&v_bf, &sv, &stv, DType::BF16),
                None,
                None,
                None,
                None,
                1,
                scale,
                softcap,
                window,
            )
            .expect("flex bf16 fwd");
        assert_eq!(read_bf16(&out_bf).len(), so.numel());
        assert_eq!(read_f32(&lse_bf).len(), slse.numel());

        let q64: Vec<f64> = q_vals.iter().map(|&x| f64::from(x)).collect();
        let k64: Vec<f64> = k_vals.iter().map(|&x| f64::from(x)).collect();
        let v64: Vec<f64> = v_vals.iter().map(|&x| f64::from(x)).collect();
        let qb64 = igpu_f64(ctx, &q64);
        let kb64 = igpu_f64(ctx, &k64);
        let vb64 = igpu_f64(ctx, &v64);
        let (out_64, lse_64, _, _) = ctx
            .run_flex_attention_fwd(
                tv(&qb64, &sq, &stq, DType::F64),
                tv(&kb64, &sk, &stk, DType::F64),
                tv(&vb64, &sv, &stv, DType::F64),
                None,
                None,
                None,
                None,
                5,
                scale,
                softcap,
                window,
            )
            .expect("flex f64 fwd");
        assert_eq!(read_f64(&out_64).len(), so.numel());
        assert_eq!(read_f64(&lse_64).len(), slse.numel());

        // Verify coarse block_mask [1, 1, 2, 2] on Tq=4, Tk=4 + default Alibi (slopes=None)
        let scoarse = Shape::new(&[1, 1, 2, 2]);
        let stcoarse = Strides::contiguous(&scoarse);
        let coarse_bm = igpu_bool(ctx, &[false, false, true, true]);
        let (o_c, lse_c, _, _) = ctx
            .run_flex_attention_fwd(
                tv(&q_buf, &sq, &stq, DType::F32),
                tv(&k_buf, &sk, &stk, DType::F32),
                tv(&v_buf, &sv, &stv, DType::F32),
                None,
                Some(tv(&coarse_bm, &scoarse, &stcoarse, DType::Bool)),
                None,
                None,
                3, // Alibi with default slopes (None)
                scale,
                softcap,
                window,
            )
            .expect("flex coarse block_mask + default alibi");
        let lse_cv = read_f32(&lse_c);
        let o_cv = read_f32(&o_c);
        // First block rows (qi=0,1) are completely masked -> out=0.0, lse=-inf
        for h in 0..hq {
            assert_eq!(lse_cv[h * tq], f32::NEG_INFINITY);
            assert_eq!(lse_cv[h * tq + 1], f32::NEG_INFINITY);
            assert!(lse_cv[h * tq + 2].is_finite());
            assert!(lse_cv[h * tq + 3].is_finite());
        }
        assert!(o_cv.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn wave14_igpu_channels_last_and_as_strided_scatter() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");
        // channels_last_permute: [N=2, C=3, H=2, W=2] -> NHWC physical strides [12, 1, 6, 3]
        let sh = Shape::new(&[2, 3, 2, 2]);
        let st = Strides::contiguous(&sh);
        let vals: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let x_buf = igpu_f32(ctx, &vals);
        let dst_strides = [12usize, 1, 6, 3];
        let (out_buf, _, _) = ctx
            .run_channels_last_permute(tv(&x_buf, &sh, &st, DType::F32), &dst_strides, 24)
            .expect("channels_last_permute");
        let got = read_f32(&out_buf);
        for n in 0..2 {
            for c in 0..3 {
                for h in 0..2 {
                    for w in 0..2 {
                        let src_i = ((n * 3 + c) * 2 + h) * 2 + w;
                        let dst_i = n * 12 + c + h * 6 + w * 3;
                        assert_eq!(got[dst_i], vals[src_i]);
                    }
                }
            }
        }

        // as_strided_scatter: scatter 2x2 into 4x4 diagonal/strided slice with offset 1
        let s_base = Shape::new(&[4, 4]);
        let st_base = Strides::contiguous(&s_base);
        let base_vals = vec![1.0f32; 16];
        let base_buf = igpu_f32(ctx, &base_vals);

        let s_src = Shape::new(&[2, 2]);
        let st_src = Strides::contiguous(&s_src);
        let src_buf = igpu_f32(ctx, &[10.0, 20.0, 30.0, 40.0]);

        let (scat_buf, _, _) = ctx
            .run_as_strided_scatter(
                tv(&base_buf, &s_base, &st_base, DType::F32),
                tv(&src_buf, &s_src, &st_src, DType::F32),
                &[2, 2],
                &[5, 2],
                1,
            )
            .expect("as_strided_scatter");
        let scat = read_f32(&scat_buf);
        let mut expected = vec![1.0f32; 16];
        expected[1] = 10.0;
        expected[3] = 20.0;
        expected[6] = 30.0;
        expected[8] = 40.0;
        assert_eq!(scat, expected);
    }

    #[test]
    fn wave14_igpu_conv_tbc_fwd_and_bwd() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");
        let (t, b, cin, kw, cout, pad) = (4usize, 2, 3, 3, 5, 1);
        let si = Shape::new(&[t, b, cin]);
        let sw = Shape::new(&[kw, cin, cout]);
        let sb = Shape::new(&[cout]);
        let so = Shape::new(&[t + 2 * pad - kw + 1, b, cout]);
        let (sti, stw, stb, sto) = (
            Strides::contiguous(&si),
            Strides::contiguous(&sw),
            Strides::contiguous(&sb),
            Strides::contiguous(&so),
        );
        let iv: Vec<f32> = (0..si.numel()).map(|i| (i as f32) * 0.1 - 1.0).collect();
        let wv: Vec<f32> = (0..sw.numel()).map(|i| ((i as f32) * 0.3).sin()).collect();
        let bv: Vec<f32> = (0..sb.numel()).map(|i| (i as f32) * 0.25).collect();
        let gov: Vec<f32> = (0..so.numel()).map(|i| ((i as f32) * 0.7).cos()).collect();

        let ib = igpu_f32(ctx, &iv);
        let wb = igpu_f32(ctx, &wv);
        let bb = igpu_f32(ctx, &bv);
        let gob = igpu_f32(ctx, &gov);

        let (out_buf, _, _) = ctx
            .run_conv_tbc_fwd(
                tv(&ib, &si, &sti, DType::F32),
                tv(&wb, &sw, &stw, DType::F32),
                tv(&bb, &sb, &stb, DType::F32),
                pad,
            )
            .expect("conv_tbc_fwd");
        let out_got = read_f32(&out_buf);

        // Reference CPU calculation
        let tout = t + 2 * pad - kw + 1;
        let mut out_ref = vec![0.0f32; so.numel()];
        for to in 0..tout {
            for bi in 0..b {
                for co in 0..cout {
                    let mut acc = bv[co];
                    for k in 0..kw {
                        let ti = (to + k) as isize - pad as isize;
                        if ti >= 0 && (ti as usize) < t {
                            for ci in 0..cin {
                                acc += iv[((ti as usize) * b + bi) * cin + ci]
                                    * wv[(k * cin + ci) * cout + co];
                            }
                        }
                    }
                    out_ref[(to * b + bi) * cout + co] = acc;
                }
            }
        }
        assert_close(&out_got, &out_ref, 1e-4, "conv_tbc_fwd");

        let (dx_b, dw_b, db_b, _, _) = ctx
            .run_conv_tbc_bwd(
                tv(&gob, &so, &sto, DType::F32),
                tv(&ib, &si, &sti, DType::F32),
                tv(&wb, &sw, &stw, DType::F32),
                pad,
            )
            .expect("conv_tbc_bwd");
        let dx = read_f32(&dx_b);
        let dw = read_f32(&dw_b);
        let db = read_f32(&db_b);

        // Exact reference gradients
        let mut dx_ref = vec![0.0f32; si.numel()];
        let mut dw_ref = vec![0.0f32; sw.numel()];
        let mut db_ref = vec![0.0f32; sb.numel()];
        for to in 0..tout {
            for bi in 0..b {
                for co in 0..cout {
                    let g = gov[(to * b + bi) * cout + co];
                    db_ref[co] += g;
                    for k in 0..kw {
                        let ti = (to + k) as isize - pad as isize;
                        if ti >= 0 && (ti as usize) < t {
                            for ci in 0..cin {
                                dx_ref[((ti as usize) * b + bi) * cin + ci] +=
                                    g * wv[(k * cin + ci) * cout + co];
                                dw_ref[(k * cin + ci) * cout + co] +=
                                    g * iv[((ti as usize) * b + bi) * cin + ci];
                            }
                        }
                    }
                }
            }
        }
        assert_close(&dx, &dx_ref, 1e-4, "conv_tbc_bwd dx");
        assert_close(&dw, &dw_ref, 1e-4, "conv_tbc_bwd dw");
        assert_close(&db, &db_ref, 1e-4, "conv_tbc_bwd db");
    }

    #[test]
    fn wave14_igpu_fractional_max_pool_2d_and_3d() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");
        // 2D parity against verified PyTorch 2.14.1 output:
        // x2 = arange(1..=49).reshape(1, 1, 7, 7), s = [[[0.9, 0.1]]], k=(2,2), out=(4,4)
        let s2 = Shape::new(&[1, 1, 7, 7]);
        let st2 = Strides::contiguous(&s2);
        let x2: Vec<f32> = (1..=49).map(|i| i as f32).collect();
        let x2_buf = igpu_f32(ctx, &x2);
        let srs2 = Shape::new(&[1, 1, 2]);
        let strs2 = Strides::contiguous(&srs2);
        let rs2_buf = igpu_f32(ctx, &[0.9, 0.1]);

        let (o2_buf, idx2_buf, _, _) = ctx
            .run_fractional_max_pool2d_fwd(
                tv(&x2_buf, &s2, &st2, DType::F32),
                [2, 2],
                [4, 4],
                tv(&rs2_buf, &srs2, &strs2, DType::F32),
            )
            .expect("frac_pool2d_fwd");
        let idx2 = read_i64(&idx2_buf);
        // Expected starts: H=[0, 1, 3, 5] (+1 -> [1, 2, 4, 6]), W=[0, 2, 3, 5] (+1 -> [1, 3, 4, 6])
        let exp_rows = [1i64, 2, 4, 6];
        let exp_cols = [1i64, 3, 4, 6];
        for (oh, &r) in exp_rows.iter().enumerate() {
            for (ow, &c) in exp_cols.iter().enumerate() {
                assert_eq!(idx2[oh * 4 + ow], r * 7 + c);
            }
        }
        let o2 = read_f32(&o2_buf);
        for (k, &idx) in idx2.iter().enumerate() {
            assert_eq!(o2[k], x2[idx as usize]);
        }

        // 2D backward scatter-add
        let s_go2 = Shape::new(&[1, 1, 4, 4]);
        let st_go2 = Strides::contiguous(&s_go2);
        let go2_buf = igpu_f32(ctx, &[1.0f32; 16]);
        let idx2_s = StorageBuffer::Igpu(idx2_buf);
        let (gi2_buf, _, _) = ctx
            .run_fractional_max_pool2d_bwd(
                tv(&go2_buf, &s_go2, &st_go2, DType::F32),
                tv(&idx2_s, &s_go2, &st_go2, DType::I64),
                [1, 1, 7, 7],
            )
            .expect("frac_pool2d_bwd");
        let gi2 = read_f32(&gi2_buf);
        assert_eq!(gi2.iter().sum::<f32>(), 16.0);
        for &idx in &idx2 {
            assert_eq!(gi2[idx as usize], 1.0);
        }

        // 3D parity against verified PyTorch 2.14.1 output:
        // x3 = arange(1..=343).reshape(1, 1, 7, 7, 7), s=[[[0.9, 0.5, 0.1]]], k=(2,2,2), out=(4,4,4)
        let s3 = Shape::new(&[1, 1, 7, 7, 7]);
        let st3 = Strides::contiguous(&s3);
        let x3: Vec<f32> = (1..=343).map(|i| i as f32).collect();
        let x3_buf = igpu_f32(ctx, &x3);
        let srs3 = Shape::new(&[1, 1, 3]);
        let strs3 = Strides::contiguous(&srs3);
        let rs3_buf = igpu_f32(ctx, &[0.9, 0.5, 0.1]);

        let (_o3_buf, idx3_buf, _, _) = ctx
            .run_fractional_max_pool3d_fwd(
                tv(&x3_buf, &s3, &st3, DType::F32),
                [2, 2, 2],
                [4, 4, 4],
                tv(&rs3_buf, &srs3, &strs3, DType::F32),
            )
            .expect("frac_pool3d_fwd");
        let idx3 = read_i64(&idx3_buf);
        // Expected starts+1: D=[1, 3, 4, 6], H=[1, 3, 5, 6], W=[1, 2, 4, 6]
        assert_eq!(idx3[0], 49 + 7 + 1);
        assert_eq!(idx3[1], 49 + 7 + 2);
        assert_eq!(idx3[4], 49 + 3 * 7 + 1);
        assert_eq!(idx3[16], 3 * 49 + 7 + 1);

        let s_go3 = Shape::new(&[1, 1, 4, 4, 4]);
        let st_go3 = Strides::contiguous(&s_go3);
        let go3_buf = igpu_f32(ctx, &[2.0f32; 64]);
        let idx3_s = StorageBuffer::Igpu(idx3_buf);
        let (gi3_buf, _, _) = ctx
            .run_fractional_max_pool3d_bwd(
                tv(&go3_buf, &s_go3, &st_go3, DType::F32),
                tv(&idx3_s, &s_go3, &st_go3, DType::I64),
                [1, 1, 7, 7, 7],
            )
            .expect("frac_pool3d_bwd");
        let gi3 = read_f32(&gi3_buf);
        assert_eq!(gi3.iter().sum::<f32>(), 128.0);
    }

    #[test]
    fn wave14_igpu_threshold_rrelu_bsr_and_sampled_addmm() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");

        // 1. threshold F32 & F64 (with NaN propagation & exact f64 threshold precision)
        let s5 = Shape::new(&[5]);
        let st5 = Strides::contiguous(&s5);
        let x_f32 = igpu_f32(ctx, &[-1.0, 0.0, 0.5, 1.0, f32::NAN]);
        let g_f32 = igpu_f32(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let (tf_buf, _, _) = ctx
            .run_threshold_fwd(tv(&x_f32, &s5, &st5, DType::F32), 0.5, -99.0)
            .expect("threshold_fwd f32");
        assert_close(
            &read_f32(&tf_buf),
            &[-99.0, -99.0, -99.0, 1.0, f32::NAN],
            0.0,
            "threshold_fwd",
        );
        let (tb_buf, _, _) = ctx
            .run_threshold_bwd(
                tv(&g_f32, &s5, &st5, DType::F32),
                tv(&x_f32, &s5, &st5, DType::F32),
                0.5,
            )
            .expect("threshold_bwd f32");
        assert_close(
            &read_f32(&tb_buf),
            &[0.0, 0.0, 0.0, 4.0, 5.0],
            0.0,
            "threshold_bwd",
        );

        let x_f64 = igpu_f64(ctx, &[-1.0, -0.0, 0.5, 1.0, f64::NAN]);
        let g_f64 = igpu_f64(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let (tf64_buf, _, _) = ctx
            .run_threshold_fwd(tv(&x_f64, &s5, &st5, DType::F64), 0.5, -99.0)
            .expect("threshold_fwd f64");
        let tf64 = read_f64(&tf64_buf);
        assert_eq!(tf64[0], -99.0);
        assert_eq!(tf64[1], -99.0);
        assert_eq!(tf64[2], -99.0);
        assert_eq!(tf64[3], 1.0);
        assert!(tf64[4].is_nan());

        let (tb64_buf, _, _) = ctx
            .run_threshold_bwd(
                tv(&g_f64, &s5, &st5, DType::F64),
                tv(&x_f64, &s5, &st5, DType::F64),
                0.5,
            )
            .expect("threshold_bwd f64");
        assert_eq!(read_f64(&tb64_buf), vec![0.0, 0.0, 0.0, 4.0, 5.0]);

        // Exact F64 threshold precision beyond f32 ULP (1.0 + 1e-12 vs 1.0 + 2e-12)
        let s3 = Shape::new(&[3]);
        let st3 = Strides::contiguous(&s3);
        let t_exact = 1.0f64 + 1e-12;
        let v_exact = -7.0f64 - 1e-12;
        let x_hi = igpu_f64(ctx, &[1.0, t_exact, 1.0 + 2e-12]);
        let (tf_hi, _, _) = ctx
            .run_threshold_fwd(tv(&x_hi, &s3, &st3, DType::F64), t_exact, v_exact)
            .expect("threshold_fwd f64 exact");
        assert_eq!(read_f64(&tf_hi), vec![v_exact, v_exact, 1.0 + 2e-12]);

        // 2. rrelu fwd & bwd
        let noise_f32 = igpu_f32(ctx, &[0.2, 0.3, 0.4, 0.5, 0.6]);
        let x_rr = igpu_f32(ctx, &[-2.0, 0.0, 3.0, -4.0, 5.0]);
        let (rf_buf, _, _) = ctx
            .run_rrelu_fwd(
                tv(&x_rr, &s5, &st5, DType::F32),
                tv(&noise_f32, &s5, &st5, DType::F32),
            )
            .expect("rrelu_fwd");
        assert_close(
            &read_f32(&rf_buf),
            &[-0.4, 0.0, 3.0, -2.0, 5.0],
            1e-6,
            "rrelu_fwd",
        );
        let (rb_buf, _, _) = ctx
            .run_rrelu_bwd(
                tv(&g_f32, &s5, &st5, DType::F32),
                tv(&x_rr, &s5, &st5, DType::F32),
                tv(&noise_f32, &s5, &st5, DType::F32),
            )
            .expect("rrelu_bwd");
        assert_close(
            &read_f32(&rb_buf),
            &[0.2, 0.6, 3.0, 2.0, 5.0],
            1e-6,
            "rrelu_bwd",
        );

        // 3. bsr_spmm: 2x2 blocks of size 2x2 (4x4 logical A) @ dense[4, 2]
        // Block (0, 0) = [[1, 2], [3, 4]], Block (1, 1) = [[5, 6], [7, 8]]
        let scrow = Shape::new(&[3]);
        let scol = Shape::new(&[2]);
        let svals = Shape::new(&[2, 2, 2]);
        let sdense = Shape::new(&[4, 2]);
        let (stcrow, stcol, stvals, stdense) = (
            Strides::contiguous(&scrow),
            Strides::contiguous(&scol),
            Strides::contiguous(&svals),
            Strides::contiguous(&sdense),
        );
        let crow_b = igpu_i64(ctx, &[0, 1, 2]);
        let col_b = igpu_i64(ctx, &[0, 1]);
        let vals_b = igpu_f32(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let dense_b = igpu_f32(ctx, &[1.0, 0.0, 0.0, 1.0, 2.0, 1.0, 1.0, 2.0]);
        let (bsr_out, _, _) = ctx
            .run_bsr_spmm(
                tv(&crow_b, &scrow, &stcrow, DType::I64),
                tv(&col_b, &scol, &stcol, DType::I64),
                tv(&vals_b, &svals, &stvals, DType::F32),
                tv(&dense_b, &sdense, &stdense, DType::F32),
                2,
                2,
                2,
                2,
            )
            .expect("bsr_spmm");
        // Row 0: [1, 2]@[1,0;0,1] = [1, 2]; Row 1: [3, 4]
        // Row 2: [5, 6]@[2,1;1,2] = [16, 17]; Row 3: [7, 8]@[2,1;1,2] = [22, 23]
        assert_close(
            &read_f32(&bsr_out),
            &[1.0, 2.0, 3.0, 4.0, 16.0, 17.0, 22.0, 23.0],
            1e-5,
            "bsr_spmm",
        );

        // 4. sampled_addmm_csr: M=4 (with empty rows 0 and 2!), K=2, N=3, nnz=3
        let scrow_s = Shape::new(&[5]);
        let scol_s = Shape::new(&[3]);
        let sm1 = Shape::new(&[4, 2]);
        let sm2 = Shape::new(&[2, 3]);
        let (stcrow_s, stcol_s, stm1, stm2) = (
            Strides::contiguous(&scrow_s),
            Strides::contiguous(&scol_s),
            Strides::contiguous(&sm1),
            Strides::contiguous(&sm2),
        );
        // Empty row 0, row 1 has cols (0, 2), empty row 2, row 3 has col (1)
        let crow_s = igpu_i32(ctx, &[0, 0, 2, 2, 3]);
        let col_s = igpu_i32(ctx, &[0, 2, 1]);
        let vals_s = igpu_f32(ctx, &[10.0, 20.0, 30.0]);
        let m1_s = igpu_f32(ctx, &[0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 3.0, 4.0]);
        let m2_s = igpu_f32(ctx, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        // (1,0): 1*1 + 2*4 = 9 -> 0.5*10 + 2*9 = 23
        // (1,2): 1*3 + 2*6 = 15 -> 0.5*20 + 2*15 = 40
        // (3,1): 3*2 + 4*5 = 26 -> 0.5*30 + 2*26 = 67
        let (sam_out, _, _) = ctx
            .run_sampled_addmm_csr(
                tv(&crow_s, &scrow_s, &stcrow_s, DType::I32),
                tv(&col_s, &scol_s, &stcol_s, DType::I32),
                tv(&vals_s, &scol_s, &stcol_s, DType::F32),
                tv(&m1_s, &sm1, &stm1, DType::F32),
                tv(&m2_s, &sm2, &stm2, DType::F32),
                4,
                2,
                3,
                0.5,
                2.0,
            )
            .expect("sampled_addmm_csr");
        assert_close(
            &read_f32(&sam_out),
            &[23.0, 40.0, 67.0],
            1e-5,
            "sampled_addmm_csr",
        );
    }

    #[test]
    fn wave14_igpu_f16_bf16_f64_multi_dtype_smoke() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");
        let fb_before = crate::execution_stats().cpu_fallback_ops;

        // Helper: upload f32 slice as target float dtype (F16/BF16/F64) via native iGPU cast
        let cast_to = |vals: &[f32], shape: &Shape, dt: DType| -> StorageBuffer {
            let src = igpu_f32(ctx, vals);
            if dt == DType::F32 {
                return src;
            }
            let st = Strides::contiguous(shape);
            let (buf, _, _) = ctx
                .run_cast(tv(&src, shape, &st, DType::F32), dt)
                .expect("igpu cast");
            StorageBuffer::Igpu(buf)
        };

        for dt in [DType::F16, DType::BF16, DType::F64] {
            // 1. conv_tbc fwd + bwd
            let si = Shape::new(&[3, 1, 2]);
            let sw = Shape::new(&[2, 2, 2]);
            let sb = Shape::new(&[2]);
            let so = Shape::new(&[2, 1, 2]);
            let (sti, stw, stb, sto) = (
                Strides::contiguous(&si),
                Strides::contiguous(&sw),
                Strides::contiguous(&sb),
                Strides::contiguous(&so),
            );
            let ib = cast_to(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &si, dt);
            let wb = cast_to(&[1.0, 0.0, 0.0, 1.0, 0.5, -0.5, 0.25, 0.75], &sw, dt);
            let bb = cast_to(&[0.5, -0.5], &sb, dt);
            let (out_c, _, _) = ctx
                .run_conv_tbc_fwd(
                    tv(&ib, &si, &sti, dt),
                    tv(&wb, &sw, &stw, dt),
                    tv(&bb, &sb, &stb, dt),
                    0,
                )
                .expect("conv_tbc fwd multi-dtype");
            let out_cs = StorageBuffer::Igpu(out_c);
            let (dx, dw, db, _, _) = ctx
                .run_conv_tbc_bwd(
                    tv(&out_cs, &so, &sto, dt),
                    tv(&ib, &si, &sti, dt),
                    tv(&wb, &sw, &stw, dt),
                    0,
                )
                .expect("conv_tbc bwd multi-dtype");
            assert_eq!(dx.len(), si.numel() * dt.byte_size());
            assert_eq!(dw.len(), sw.numel() * dt.byte_size());
            assert_eq!(db.len(), sb.numel() * dt.byte_size());

            // 2. fractional_max_pool2d fwd + bwd
            let sp = Shape::new(&[1, 1, 4, 4]);
            let stp = Strides::contiguous(&sp);
            let x_p: Vec<f32> = (1..=16).map(|i| i as f32).collect();
            let pb = cast_to(&x_p, &sp, dt);
            let srs = Shape::new(&[1, 1, 2]);
            let strs = Strides::contiguous(&srs);
            let rsb = cast_to(&[0.25, 0.5], &srs, dt);
            let (po, pi, _, _) = ctx
                .run_fractional_max_pool2d_fwd(
                    tv(&pb, &sp, &stp, dt),
                    [2, 2],
                    [2, 2],
                    tv(&rsb, &srs, &strs, dt),
                )
                .expect("fmp2d fwd multi-dtype");
            let spo = Shape::new(&[1, 1, 2, 2]);
            let stpo = Strides::contiguous(&spo);
            let po_s = StorageBuffer::Igpu(po);
            let pi_s = StorageBuffer::Igpu(pi);
            let (pgi, _, _) = ctx
                .run_fractional_max_pool2d_bwd(
                    tv(&po_s, &spo, &stpo, dt),
                    tv(&pi_s, &spo, &stpo, DType::I64),
                    [1, 1, 4, 4],
                )
                .expect("fmp2d bwd multi-dtype");
            assert_eq!(pgi.len(), sp.numel() * dt.byte_size());

            // 3. threshold + rrelu fwd & bwd
            let s4 = Shape::new(&[4]);
            let st4 = Strides::contiguous(&s4);
            let xb = cast_to(&[-2.0, 0.0, 0.5, 2.0], &s4, dt);
            let nb = cast_to(&[0.25, 0.25, 0.25, 0.25], &s4, dt);
            let (tf, _, _) = ctx
                .run_threshold_fwd(tv(&xb, &s4, &st4, dt), 0.5, -1.0)
                .expect("threshold fwd multi-dtype");
            let tfs = StorageBuffer::Igpu(tf);
            let (tb, _, _) = ctx
                .run_threshold_bwd(tv(&tfs, &s4, &st4, dt), tv(&xb, &s4, &st4, dt), 0.5)
                .expect("threshold bwd multi-dtype");
            assert_eq!(tb.len(), s4.numel() * dt.byte_size());

            let (rf, _, _) = ctx
                .run_rrelu_fwd(tv(&xb, &s4, &st4, dt), tv(&nb, &s4, &st4, dt))
                .expect("rrelu fwd multi-dtype");
            let rfs = StorageBuffer::Igpu(rf);
            let (rb, _, _) = ctx
                .run_rrelu_bwd(
                    tv(&rfs, &s4, &st4, dt),
                    tv(&xb, &s4, &st4, dt),
                    tv(&nb, &s4, &st4, dt),
                )
                .expect("rrelu bwd multi-dtype");
            assert_eq!(rb.len(), s4.numel() * dt.byte_size());

            // 4. bsr_spmm + sampled_addmm_csr
            let scrow = Shape::new(&[2]);
            let scol = Shape::new(&[1]);
            let svals = Shape::new(&[1, 2, 2]);
            let sdense = Shape::new(&[2, 2]);
            let (stcrow, stcol, stvals, stdense) = (
                Strides::contiguous(&scrow),
                Strides::contiguous(&scol),
                Strides::contiguous(&svals),
                Strides::contiguous(&sdense),
            );
            let crow_b = igpu_i32(ctx, &[0, 1]);
            let col_b = igpu_i32(ctx, &[0]);
            let vals_b = cast_to(&[1.0, 2.0, 3.0, 4.0], &svals, dt);
            let dense_b = cast_to(&[1.0, 0.0, 0.0, 1.0], &sdense, dt);
            let (bsr_o, _, _) = ctx
                .run_bsr_spmm(
                    tv(&crow_b, &scrow, &stcrow, DType::I32),
                    tv(&col_b, &scol, &stcol, DType::I32),
                    tv(&vals_b, &svals, &stvals, dt),
                    tv(&dense_b, &sdense, &stdense, dt),
                    1,
                    2,
                    2,
                    2,
                )
                .expect("bsr_spmm multi-dtype");
            assert_eq!(bsr_o.len(), 4 * dt.byte_size());

            let scrow2 = Shape::new(&[3]);
            let stcrow2 = Strides::contiguous(&scrow2);
            let crow2_b = igpu_i32(ctx, &[0, 1, 1]);
            let v1 = cast_to(&[5.0], &scol, dt);
            let (sam_o, _, _) = ctx
                .run_sampled_addmm_csr(
                    tv(&crow2_b, &scrow2, &stcrow2, DType::I32),
                    tv(&col_b, &scol, &stcol, DType::I32),
                    tv(&v1, &scol, &stcol, dt),
                    tv(&dense_b, &sdense, &stdense, dt),
                    tv(&dense_b, &sdense, &stdense, dt),
                    2,
                    2,
                    2,
                    1.0,
                    1.0,
                )
                .expect("sampled_addmm_csr multi-dtype");
            assert_eq!(sam_o.len(), dt.byte_size());
        }

        assert_eq!(
            crate::execution_stats().cpu_fallback_ops - fb_before,
            0,
            "Wave 14 multi-dtype OpenCL iGPU tests must incur zero CPU fallbacks"
        );
    }

    #[test]
    fn wave14_igpu_semi_structured_2_4_mm_and_edge_validations() {
        if !crate::igpu_is_available() {
            if std::env::var("FIRE_ALLOW_NO_IGPU").as_deref() == Ok("1") {
                return;
            }
            panic!("OpenCL iGPU unavailable without FIRE_ALLOW_NO_IGPU=1");
        }
        let ctx = require_igpu().expect("OpenCL iGPU context");
        let fb_before = crate::execution_stats().cpu_fallback_ops;

        // 1. semi_structured_2_4_mm: M=2, K=8, N=3
        // Row 0: group 0 picks (0, 2) with values (2.0, -3.0); group 1 picks (1, 3) with values (4.0, 5.0)
        // Row 1: group 0 picks (1, 2) with values (-1.0, 0.5); group 1 picks (0, 3) with values (3.0, -2.0)
        let meta_vals: [u8; 4] = [2 << 2, 1 | (3 << 2), 1 | (2 << 2), 3 << 2];
        let comp_vals: [f32; 8] = [2.0, -3.0, 4.0, 5.0, -1.0, 0.5, 3.0, -2.0];
        let rhs_vals: Vec<f32> = (1..=24).map(|x| x as f32 * 0.25).collect();

        let s_comp = Shape::new(&[2, 4]);
        let s_meta = Shape::new(&[2, 2]);
        let s_rhs = Shape::new(&[8, 3]);
        let (st_comp, st_meta, st_rhs) = (
            Strides::contiguous(&s_comp),
            Strides::contiguous(&s_meta),
            Strides::contiguous(&s_rhs),
        );
        let comp_b = igpu_f32(ctx, &comp_vals);
        let meta_b = StorageBuffer::Igpu(ctx.alloc_from_bytes(&meta_vals).expect("meta"));
        let rhs_b = igpu_f32(ctx, &rhs_vals);

        let (out_f32, _, _) = ctx
            .run_semi_structured_2_4_mm(
                tv(&comp_b, &s_comp, &st_comp, DType::F32),
                tv(&meta_b, &s_meta, &st_meta, DType::U8),
                tv(&rhs_b, &s_rhs, &st_rhs, DType::F32),
                2,
                8,
                3,
            )
            .expect("semi_structured_2_4_mm f32");

        // Reference dense product
        let mut expected = [0.0f32; 6];
        for i in 0..2 {
            for g in 0..2 {
                let b = meta_vals[i * 2 + g];
                let i0 = (b & 3) as usize;
                let i1 = ((b >> 2) & 3) as usize;
                let v0 = comp_vals[i * 4 + 2 * g];
                let v1 = comp_vals[i * 4 + 2 * g + 1];
                for j in 0..3 {
                    expected[i * 3 + j] +=
                        v0 * rhs_vals[(4 * g + i0) * 3 + j] + v1 * rhs_vals[(4 * g + i1) * 3 + j];
                }
            }
        }
        assert_close(
            &read_f32(&out_f32),
            &expected,
            1e-5,
            "semi_structured_2_4_mm f32",
        );

        // F64 parity
        let comp64 = igpu_f64(
            ctx,
            &comp_vals.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        let rhs64 = igpu_f64(
            ctx,
            &rhs_vals.iter().map(|&v| f64::from(v)).collect::<Vec<_>>(),
        );
        let (out_f64, _, _) = ctx
            .run_semi_structured_2_4_mm(
                tv(&comp64, &s_comp, &st_comp, DType::F64),
                tv(&meta_b, &s_meta, &st_meta, DType::U8),
                tv(&rhs64, &s_rhs, &st_rhs, DType::F64),
                2,
                8,
                3,
            )
            .expect("semi_structured_2_4_mm f64");
        let got64 = read_f64(&out_f64);
        for (k, &e) in expected.iter().enumerate() {
            assert!((got64[k] - f64::from(e)).abs() < 1e-10);
        }

        // Invalid metadata (i0 >= i1 or upper bits non-zero) must fail even when n == 0
        let bad_meta = StorageBuffer::Igpu(
            ctx.alloc_from_bytes(&[0x12u8, 0x05u8, 0x05u8, 0x05u8])
                .expect("bad"),
        );
        let err_bad = ctx.run_semi_structured_2_4_mm(
            tv(&comp_b, &s_comp, &st_comp, DType::F32),
            tv(&bad_meta, &s_meta, &st_meta, DType::U8),
            tv(&rhs_b, &s_rhs, &st_rhs, DType::F32),
            2,
            8,
            3,
        );
        assert!(err_bad.is_err(), "invalid upper metadata bits must error");

        let s_rhs0 = Shape::new(&[8, 0]);
        let st_rhs0 = Strides::contiguous(&s_rhs0);
        let rhs0 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty rhs"));
        let err_bad_n0 = ctx.run_semi_structured_2_4_mm(
            tv(&comp_b, &s_comp, &st_comp, DType::F32),
            tv(&bad_meta, &s_meta, &st_meta, DType::U8),
            tv(&rhs0, &s_rhs0, &st_rhs0, DType::F32),
            2,
            8,
            0,
        );
        assert!(
            err_bad_n0.is_err(),
            "invalid metadata must error even when n == 0"
        );

        // 2. conv_tbc t_out == 0 boundary (t_in=2, pad=0, kw=3 => padded_plus_one=3 == kw => t_out=0)
        let si0 = Shape::new(&[2, 1, 2]);
        let sw0 = Shape::new(&[3, 2, 2]);
        let sb0 = Shape::new(&[2]);
        let ib0 = igpu_f32(ctx, &[1.0; 4]);
        let wb0 = igpu_f32(ctx, &[1.0; 12]);
        let bb0 = igpu_f32(ctx, &[0.0; 2]);
        let (c0_out, _, _) = ctx
            .run_conv_tbc_fwd(
                tv(&ib0, &si0, &Strides::contiguous(&si0), DType::F32),
                tv(&wb0, &sw0, &Strides::contiguous(&sw0), DType::F32),
                tv(&bb0, &sb0, &Strides::contiguous(&sb0), DType::F32),
                0,
            )
            .expect("conv_tbc t_out == 0");
        assert_eq!(c0_out.len(), 0);

        // 3. bsr_spmm validates crow[0] when m_blocks == 0 and active col bounds when n_cols == 0
        let sc1 = Shape::new(&[1]);
        let sc0 = Shape::new(&[0]);
        let sv0 = Shape::new(&[0, 2, 2]);
        let sd2 = Shape::new(&[2, 2]);
        let bad_crow0 = igpu_i32(ctx, &[-1]);
        let empty_i32 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty"));
        let empty_f32 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty"));
        let dense2 = igpu_f32(ctx, &[1.0; 4]);
        assert!(
            ctx.run_bsr_spmm(
                tv(&bad_crow0, &sc1, &Strides::contiguous(&sc1), DType::I32),
                tv(&empty_i32, &sc0, &Strides::contiguous(&sc0), DType::I32),
                tv(&empty_f32, &sv0, &Strides::contiguous(&sv0), DType::F32),
                tv(&dense2, &sd2, &Strides::contiguous(&sd2), DType::F32),
                0,
                2,
                2,
                2,
            )
            .is_err(),
            "bsr_spmm m_blocks == 0 with negative crow[0] must error"
        );

        let sc2 = Shape::new(&[2]);
        let scol1 = Shape::new(&[1]);
        let sv1 = Shape::new(&[1, 2, 2]);
        let sd0 = Shape::new(&[2, 0]);
        let crow_ok = igpu_i32(ctx, &[0, 1]);
        let col_oob = igpu_i32(ctx, &[5]);
        let vals1 = igpu_f32(ctx, &[1.0; 4]);
        let dense0 = StorageBuffer::Igpu(ctx.pool.alloc_zeroed(0).expect("empty dense"));
        assert!(
            ctx.run_bsr_spmm(
                tv(&crow_ok, &sc2, &Strides::contiguous(&sc2), DType::I32),
                tv(&col_oob, &scol1, &Strides::contiguous(&scol1), DType::I32),
                tv(&vals1, &sv1, &Strides::contiguous(&sv1), DType::F32),
                tv(&dense0, &sd0, &Strides::contiguous(&sd0), DType::F32),
                1,
                2,
                2,
                0,
            )
            .is_err(),
            "bsr_spmm n_cols == 0 with out-of-bounds active col must error"
        );

        assert_eq!(
            crate::execution_stats().cpu_fallback_ops - fb_before,
            0,
            "semi_structured_2_4_mm and edge validations must incur zero CPU fallbacks"
        );
    }
}
