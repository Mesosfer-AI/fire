//! Wave 14 forward execution dispatch for the 24 new [`IrOp`] variants (52 -> 76 ops).
//!
//! All operators dispatch to native `fire-tensor` / `fire-backend` kernels; `FlexAttention`
//! composes native `run_sdpa_ext` (for `Noop`/`Causal`/`SlidingWindow`) and native
//! `matmul`/`tanh`/`softmax` (for `Softcap`/`SoftcapCausal`) with zero host-CPU fallback on iGPU.

use fire_backend::cpu::spatial_ext::{
    ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
};
use fire_backend::{BinaryOp, CrossEntropyOpts, ReductionMode, SdpaOpts, UnaryOp};
use fire_tensor::{grouped_mm, scaled_grouped_mm, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::executor::{
    cast_if_needed, dim_usize_to_isize, get_env, run_binary_op, run_matmul_any, run_unary_op,
    scalar_const_like, with_tensor_views,
};
use crate::ir::{infer_sdpa_shape, norm_acc_dtype, IrOp};
use crate::ir_wave14::{
    infer_rope_shape, validate_flex_attention_params, FLEX_SCORE_MOD_ALIBI, FLEX_SCORE_MOD_CAUSAL,
    FLEX_SCORE_MOD_NOOP, FLEX_SCORE_MOD_SLIDING_WINDOW, FLEX_SCORE_MOD_SOFTCAP,
    FLEX_SCORE_MOD_SOFTCAP_CAUSAL,
};

/// Executes any of the 24 Wave 14 [`IrOp`] variants against live tensors in `env`.
pub(crate) fn exec_wave14_op(op: &IrOp, env: &[Option<Tensor>]) -> FireResult<Tensor> {
    match op {
        IrOp::GroupedMm { a, b, offs, bias } => {
            let ta = get_env(env, *a)?;
            let tb = get_env(env, *b)?;
            let to = offs.map(|id| get_env(env, id)).transpose()?;
            let tbi = bias.map(|id| get_env(env, id)).transpose()?;
            grouped_mm(ta, tb, to, tbi, None)
        }
        IrOp::ScaledGroupedMm {
            a,
            b,
            scale_a,
            scale_b,
            offs,
            bias,
        } => {
            let ta = get_env(env, *a)?;
            let tb = get_env(env, *b)?;
            let tsa = get_env(env, *scale_a)?;
            let tsb = get_env(env, *scale_b)?;
            let to = offs.map(|id| get_env(env, id)).transpose()?;
            let tbi = bias.map(|id| get_env(env, id)).transpose()?;
            scaled_grouped_mm(ta, tb, tsa, tsb, to, tbi, None)
        }
        IrOp::RoPE { x, cos, sin } => {
            run_rope_fwd(get_env(env, *x)?, get_env(env, *cos)?, get_env(env, *sin)?)
        }
        IrOp::LinearCrossEntropy {
            hidden,
            weight,
            bias,
            targets,
            ignore_index,
            label_smoothing,
        } => {
            let th = get_env(env, *hidden)?;
            let tw = get_env(env, *weight)?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            let tt = get_env(env, *targets)?;
            let opts = CrossEntropyOpts {
                ignore_index: ignore_index.unwrap_or(i64::MIN),
                reduction: ReductionMode::Mean,
                label_smoothing: *label_smoothing as f32,
            };
            let chunk_size = th.dims().first().copied().unwrap_or(1).clamp(1, 256);
            th.fused_linear_cross_entropy(tw, tb, tt, opts, chunk_size)
        }
        IrOp::FlexAttention {
            q,
            k,
            v,
            score_mod_code,
            param,
            window,
            enable_gqa,
        } => run_flex_attention_fwd(
            get_env(env, *q)?,
            get_env(env, *k)?,
            get_env(env, *v)?,
            *score_mod_code,
            *param,
            *window,
            *enable_gqa,
        ),
        IrOp::ConvTranspose1d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            tx.conv_transpose1d(
                tw,
                tb,
                ConvTranspose1dParams {
                    stride: *stride,
                    padding: *padding,
                    output_padding: *output_padding,
                    dilation: *dilation,
                    groups: *groups,
                },
            )
        }
        IrOp::ConvTranspose2d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            tx.conv_transpose2d(
                tw,
                tb,
                ConvTranspose2dParams {
                    stride: *stride,
                    padding: *padding,
                    output_padding: *output_padding,
                    dilation: *dilation,
                    groups: *groups,
                },
            )
        }
        IrOp::ConvTranspose3d {
            input,
            weight,
            bias,
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        } => {
            let tx = get_env(env, *input)?;
            let tw = get_env(env, *weight)?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            tx.conv_transpose3d(
                tw,
                tb,
                ConvTranspose3dParams {
                    stride: *stride,
                    padding: *padding,
                    output_padding: *output_padding,
                    dilation: *dilation,
                    groups: *groups,
                },
            )
        }
        IrOp::InstanceNorm {
            input,
            weight,
            bias,
            eps,
        } => {
            let tx = get_env(env, *input)?;
            let tw = weight.map(|id| get_env(env, id)).transpose()?;
            let tb = bias.map(|id| get_env(env, id)).transpose()?;
            if tx.rank() == 5 {
                tx.instance_norm3d(None, None, tw, tb, true, 0.1, f64::from(*eps))
            } else {
                tx.instance_norm(None, None, tw, tb, true, 0.1, f64::from(*eps))
            }
        }
        IrOp::AdaptiveMaxPool2d { input, output_size } => {
            let (values, _indices) = get_env(env, *input)?.adaptive_max_pool2d(*output_size)?;
            Ok(values)
        }
        IrOp::AffineGrid {
            theta,
            size,
            align_corners,
        } => {
            let tt = get_env(env, *theta)?;
            let mut eff_size = size.clone();
            if let (Some(dst), Some(&batch)) = (eff_size.first_mut(), tt.dims().first()) {
                *dst = batch;
            }
            tt.affine_grid(&eff_size, *align_corners)
        }
        IrOp::Cdist { x1, x2, p } => get_env(env, *x1)?.cdist(get_env(env, *x2)?, *p),
        IrOp::Kron { a, b } => get_env(env, *a)?.kron(get_env(env, *b)?),
        IrOp::Unfold {
            input,
            dim,
            size,
            step,
        } => {
            let d = dim_usize_to_isize(*dim, "Unfold")?;
            get_env(env, *input)?.unfold(d, *size, *step)
        }
        IrOp::Cumsum { input, dim } => {
            let d = dim_usize_to_isize(*dim, "Cumsum")?;
            get_env(env, *input)?.cumsum(d)
        }
        IrOp::Topk {
            input,
            k,
            dim,
            largest,
        } => {
            let d = dim_usize_to_isize(*dim, "Topk")?;
            let (values, _indices) = get_env(env, *input)?.topk(*k, d, *largest, true)?;
            Ok(values)
        }
        IrOp::ScatterAdd {
            input,
            dim,
            index,
            src,
        } => {
            let d = dim_usize_to_isize(*dim, "ScatterAdd")?;
            get_env(env, *input)?.scatter_add(d, get_env(env, *index)?, get_env(env, *src)?)
        }
        IrOp::Triu { input, diagonal } => get_env(env, *input)?.triu(*diagonal),
        IrOp::Tril { input, diagonal } => get_env(env, *input)?.tril(*diagonal),
        IrOp::MaskedFill { input, mask, value } => {
            get_env(env, *input)?.masked_fill(get_env(env, *mask)?, *value)
        }
        IrOp::Roll {
            input,
            shifts,
            dims,
        } => {
            let tx = get_env(env, *input)?;
            if dims.is_empty() {
                tx.roll(shifts, None)
            } else {
                let dims_i: Vec<isize> = dims
                    .iter()
                    .map(|&d| dim_usize_to_isize(d, "Roll"))
                    .collect::<FireResult<_>>()?;
                tx.roll(shifts, Some(&dims_i))
            }
        }
        IrOp::Flip { input, dims } => {
            let dims_i: Vec<isize> = dims
                .iter()
                .map(|&d| dim_usize_to_isize(d, "Flip"))
                .collect::<FireResult<_>>()?;
            get_env(env, *input)?.flip(&dims_i)
        }
        IrOp::RepeatInterleave {
            input,
            repeats,
            dim,
        } => {
            let d = dim_usize_to_isize(*dim, "RepeatInterleave")?;
            get_env(env, *input)?.repeat_interleave(*repeats, d)
        }
        IrOp::Addcdiv {
            input,
            tensor1,
            tensor2,
            value,
        } => {
            let ti = get_env(env, *input)?;
            let t1 = get_env(env, *tensor1)?;
            let t2 = get_env(env, *tensor2)?;
            let dt = DType::promote(ti.dtype(), DType::promote(t1.dtype(), t2.dtype()));
            let ti_c = cast_if_needed(ti, dt)?;
            let t1_c = cast_if_needed(t1, dt)?;
            let t2_c = cast_if_needed(t2, dt)?;
            ti_c.addcdiv(&t1_c, &t2_c, *value)
        }
        other => Err(FireError::BackendError(format!(
            "exec_wave14_op called with non-Wave14 IrOp: {other:?}"
        ))),
    }
}

/// Applies half-split Rotary Positional Embedding (`RoPE`) to `x` using precomputed `cos` and `sin`
/// tables of trailing dimension either `D / 2` (standard Fire `RotaryEmbedding`) or `D`.
pub(crate) fn run_rope_fwd(x: &Tensor, cos: &Tensor, sin: &Tensor) -> FireResult<Tensor> {
    let _ = infer_rope_shape(x.shape(), cos.shape(), sin.shape())?;
    let rank = x.rank();
    let last_axis = (rank - 1) as isize;
    let d = x.dims()[rank - 1];
    let half = d / 2;

    let cos_c = cast_if_needed(cos, x.dtype())?;
    let sin_c = cast_if_needed(sin, x.dtype())?;

    let x1 = x.narrow(last_axis, 0, half)?;
    let x2 = x.narrow(last_axis, half, half)?;

    if *cos.dims().last().unwrap_or(&0) == half {
        let y1 = run_binary_op(
            BinaryOp::Sub,
            &run_binary_op(BinaryOp::Mul, &x1, &cos_c)?,
            &run_binary_op(BinaryOp::Mul, &x2, &sin_c)?,
        )?;
        let y2 = run_binary_op(
            BinaryOp::Add,
            &run_binary_op(BinaryOp::Mul, &x2, &cos_c)?,
            &run_binary_op(BinaryOp::Mul, &x1, &sin_c)?,
        )?;
        Tensor::cat(&[&y1, &y2], last_axis)
    } else {
        let neg_x2 = run_unary_op(UnaryOp::Neg, &x2)?;
        let rotated = Tensor::cat(&[&neg_x2, &x1], last_axis)?;
        run_binary_op(
            BinaryOp::Add,
            &run_binary_op(BinaryOp::Mul, x, &cos_c)?,
            &run_binary_op(BinaryOp::Mul, &rotated, &sin_c)?,
        )
    }
}

/// Executes `FlexAttention` natively across CPU, OpenCL iGPU, and Meta with zero CPU fallback:
/// - `0=Noop`, `1=Causal`, `2=SlidingWindow` dispatch directly to `fire_backend::run_sdpa_ext`.
/// - `3=Alibi`, `4=Softcap`, `5=SoftcapCausal` compose native `matmul`, score-mod, and `softmax`.
pub(crate) fn run_flex_attention_fwd(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    score_mod_code: u8,
    param: f64,
    window: usize,
    enable_gqa: bool,
) -> FireResult<Tensor> {
    validate_flex_attention_params(score_mod_code, param, window)?;
    let out_shape = infer_sdpa_shape(q.shape(), k.shape(), v.shape(), enable_gqa)?;

    match score_mod_code {
        FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_SLIDING_WINDOW => {
            let opts = SdpaOpts {
                is_causal: score_mod_code != FLEX_SCORE_MOD_NOOP,
                enable_gqa,
                window_size: (score_mod_code == FLEX_SCORE_MOD_SLIDING_WINDOW).then_some(window),
                scale: None,
            };
            let (out_buf, _lse) = with_tensor_views(&[q, k, v], |vs| {
                fire_backend::run_sdpa_ext(vs[0], vs[1], vs[2], opts)
            })?;
            Ok(Tensor::from_storage_buffer(out_buf, out_shape, q.dtype()))
        }
        FLEX_SCORE_MOD_ALIBI | FLEX_SCORE_MOD_SOFTCAP | FLEX_SCORE_MOD_SOFTCAP_CAUSAL => {
            let (b, hq, tq, d) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
            let (hkv, tk, dv) = (k.dims()[1], k.dims()[2], v.dims()[3]);

            if out_shape.numel() == 0 || tk == 0 || q.device() == Device::Meta {
                return Tensor::zeros(out_shape.dims(), q.dtype(), q.device());
            }

            let acc_dtype = norm_acc_dtype(q.dtype());
            let q_acc = cast_if_needed(q, acc_dtype)?;
            let k_acc = cast_if_needed(k, acc_dtype)?;
            let v_acc = cast_if_needed(v, acc_dtype)?;

            let grouped = enable_gqa && hq != hkv;
            let (q_work, kt_work, v_work) = if grouped {
                let group = hq / hkv;
                (
                    q_acc.contiguous()?.reshape(&[b, hkv, group, tq, d])?,
                    k_acc.unsqueeze(2)?.transpose(3, 4)?,
                    v_acc.unsqueeze(2)?,
                )
            } else {
                (q_acc, k_acc.transpose(2, 3)?, v_acc)
            };

            let raw_scores = run_matmul_any(&q_work, &kt_work)?;
            let scale_t = scalar_const_like(1.0 / (d as f64).sqrt(), &raw_scores)?;
            let scaled = run_binary_op(BinaryOp::Mul, &raw_scores, &scale_t)?;

            let mut row_valid_mask: Option<Tensor> = None;
            let mut scores = if score_mod_code == FLEX_SCORE_MOD_ALIBI {
                let bias_t = build_alibi_bias(hq, hkv, tq, tk, grouped, acc_dtype, q.device())?;
                run_binary_op(BinaryOp::Add, &scaled, &bias_t)?
            } else {
                let inv_cap_t = scalar_const_like(1.0 / param, &scaled)?;
                let cap_t = scalar_const_like(param, &scaled)?;
                let div_cap = run_binary_op(BinaryOp::Mul, &scaled, &inv_cap_t)?;
                let th = run_unary_op(UnaryOp::Tanh, &div_cap)?;
                run_binary_op(BinaryOp::Mul, &th, &cap_t)?
            };

            if score_mod_code == FLEX_SCORE_MOD_SOFTCAP_CAUSAL {
                let (mask_t, valid_t) =
                    build_causal_additive_mask(tq, tk, window, grouped, acc_dtype, q.device())?;
                scores = run_binary_op(BinaryOp::Add, &scores, &mask_t)?;
                row_valid_mask = valid_t;
            }

            let last_dim = scores.rank() - 1;
            let probs_buf =
                scores.with_view(|vs| fire_backend::run_softmax(vs, last_dim, false))?;
            let probs = Tensor::from_storage_buffer(probs_buf, scores.shape().clone(), acc_dtype);

            let mut out = run_matmul_any(&probs, &v_work)?;
            if let Some(valid) = row_valid_mask {
                out = run_binary_op(BinaryOp::Mul, &out, &valid)?;
            }
            if grouped {
                out = out.reshape(&[b, hq, tq, dv])?;
            }
            cast_if_needed(&out, q.dtype())
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported FlexAttention score_mod_code {other}"
        ))),
    }
}

/// Builds the per-head ALiBi additive bias `slope[h] * (kj - qi)` with canonical slopes
/// `2^(-8 * (h + 1) / Hq)` matching `fire_backend::cpu::flex_sparse::SCORE_MOD_ALIBI`.
fn build_alibi_bias(
    hq: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    grouped: bool,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let mut vals = Vec::with_capacity(hq * tq * tk);
    for q_h in 0..hq {
        let slope = 2.0_f64.powf(-8.0 * ((q_h + 1) as f64) / (hq.max(1) as f64));
        for qi in 0..tq {
            for kj in 0..tk {
                vals.push(slope * ((kj as isize - qi as isize) as f64));
            }
        }
    }
    let shape: Vec<usize> = if grouped {
        vec![1, hkv, hq / hkv, tq, tk]
    } else {
        vec![1, hq, tq, tk]
    };
    upload_f64_slice(&vals, &shape, dtype, device)
}

/// Builds an additive `[1, ..., 1, Tq, Tk]` causal (and optional sliding-window) mask on `device`
/// with `0.0` at allowed positions and `-inf` at masked positions. If any query row has zero
/// allowed keys (only possible when `window > 0 && tq > tk`), returns an optional `[1, ..., Tq, 1]`
/// zero/one row guard so softmax never produces `NaN`.
fn build_causal_additive_mask(
    tq: usize,
    tk: usize,
    window: usize,
    grouped: bool,
    dtype: DType,
    device: Device,
) -> FireResult<(Tensor, Option<Tensor>)> {
    let mut mask_vals = vec![0.0f64; tq * tk];
    let mut row_valid = vec![1.0f64; tq];
    let mut any_empty_row = false;

    for (qi, valid_slot) in row_valid.iter_mut().enumerate().take(tq) {
        let k_min = if window > 0 {
            qi.saturating_sub(window - 1)
        } else {
            0
        };
        let k_max = qi.saturating_add(1).min(tk);
        if k_min >= k_max {
            any_empty_row = true;
            *valid_slot = 0.0;
            // Leave row as 0.0 so softmax stays finite, then zero output via `row_valid`.
            continue;
        }
        let row_base = qi * tk;
        for kj in 0..tk {
            if kj < k_min || kj >= k_max {
                mask_vals[row_base + kj] = f64::NEG_INFINITY;
            }
        }
    }

    let mask_shape: Vec<usize> = if grouped {
        vec![1, 1, 1, tq, tk]
    } else {
        vec![1, 1, tq, tk]
    };
    let mask_t = upload_f64_slice(&mask_vals, &mask_shape, dtype, device)?;

    let valid_t = if any_empty_row {
        let valid_shape: Vec<usize> = if grouped {
            vec![1, 1, 1, tq, 1]
        } else {
            vec![1, 1, tq, 1]
        };
        Some(upload_f64_slice(&row_valid, &valid_shape, dtype, device)?)
    } else {
        None
    };
    Ok((mask_t, valid_t))
}

fn upload_f64_slice(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    if dtype == DType::F64 {
        Tensor::from_f64(vals, shape, device)
    } else {
        let f32_vals: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let t = Tensor::from_f32(&f32_vals, shape, device)?;
        cast_if_needed(&t, dtype)
    }
}
