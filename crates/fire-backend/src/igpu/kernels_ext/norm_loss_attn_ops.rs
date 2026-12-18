use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::fused::{
    validate_cross_entropy, validate_cross_entropy_ext, validate_cross_entropy_ext_backward,
    validate_embedding, validate_embedding_backward, validate_layer_norm_backward,
    validate_rms_norm_backward, validate_sdpa_ext, validate_sdpa_ext_backward,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{float_dtype_code, index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::{CrossEntropyOpts, ReductionMode, SdpaOpts, TensorView};

use super::norm_loss_attn_src::{
    CE_BWD_ROWS_SRC, CE_COUNT_VALID_SRC, CE_FWD_ROWS_SRC, CE_REDUCE_LOSS_SRC,
    EMBEDDING_BWD_F32_SRC, EMBEDDING_FWD_SRC, LAYER_NORM_BWD_WB_SRC, LAYER_NORM_BWD_X_SRC,
    LAYER_NORM_FWD_SRC, RMS_NORM_BWD_W_SRC, RMS_NORM_BWD_X_SRC, SDPA_BWD_DELTA_SRC,
    SDPA_BWD_DKV_SRC, SDPA_BWD_DQ_SRC, SDPA_EXT_FWD_SRC,
};

impl IgpuContext {
    /// Runs fused `RMSNorm` backward natively on iGPU returning `(grad_x, Option<grad_weight>, compile_us, hit)`.
    pub fn run_rms_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: Option<TensorView<'_>>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let d = validate_rms_norm_backward(&grad_out, &x, weight.as_ref())?;

        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            let gx = self.pool.alloc_zeroed(numel * elem_size)?;
            let gw = match weight {
                Some(_) => Some(self.pool.alloc_zeroed(d * elem_size)?),
                None => None,
            };
            return Ok((gx, gw, 0, true));
        }

        let rows = numel / d;
        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, has_weight, _wt) = match weight {
            Some(w) => {
                let (wm, wo, wt) = self.ensure_contiguous_igpu(w)?;
                (wm, wo, 1u32, wt)
            }
            None => (x_mem, 0u32, 0u32, None),
        };

        let grad_x = self.pool.alloc_uninit(numel * elem_size)?;
        let gx_mem = require_raw_mem(&grad_x)?;
        let inv_rms_buf = self.pool.alloc_uninit(rows * 4)?;
        let inv_rms_mem = require_raw_mem(&inv_rms_buf)?;
        let rows_u32 = to_u32(rows, "rms_norm_bwd rows")?;
        let d_u32 = to_u32(d, "rms_norm_bwd d")?;

        let (cu_x, hit_x) = self.launch_cached_kernel(
            "rms_norm_bwd_x_float",
            RMS_NORM_BWD_X_SRC,
            &[rows],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, gx_mem)?;
                ctx.set_arg_mem(k, 4, inv_rms_mem)?;
                ctx.set_arg_u32(k, 5, go_off)?;
                ctx.set_arg_u32(k, 6, x_off)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, has_weight)?;
                ctx.set_arg_u32(k, 9, rows_u32)?;
                ctx.set_arg_u32(k, 10, d_u32)?;
                ctx.set_arg_f32(k, 11, eps)?;
                ctx.set_arg_i32(k, 12, dtype_code)
            },
        )?;

        let mut total_cu = cu_x;
        let mut all_hit = hit_x;
        let grad_w = if weight.is_some() {
            let gw = self.pool.alloc_uninit(d * elem_size)?;
            let gw_mem = require_raw_mem(&gw)?;
            let (cu_w, hit_w) = self.launch_cached_kernel(
                "rms_norm_bwd_w_float",
                RMS_NORM_BWD_W_SRC,
                &[d],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, x_mem)?;
                    ctx.set_arg_mem(k, 2, inv_rms_mem)?;
                    ctx.set_arg_mem(k, 3, gw_mem)?;
                    ctx.set_arg_u32(k, 4, go_off)?;
                    ctx.set_arg_u32(k, 5, x_off)?;
                    ctx.set_arg_u32(k, 6, rows_u32)?;
                    ctx.set_arg_u32(k, 7, d_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            total_cu += cu_w;
            all_hit &= hit_w;
            Some(gw)
        } else {
            None
        };
        drop(inv_rms_buf);
        Ok((grad_x, grad_w, total_cu, all_hit))
    }

    /// Runs `LayerNorm` along the last dimension natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_layer_norm(
        &self,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        bias: TensorView<'_>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        if x.dtype != weight.dtype || x.dtype != bias.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "LayerNorm dtype mismatch: {}, {}, {}",
                x.dtype, weight.dtype, bias.dtype
            )));
        }
        let Some(&d) = x.shape.dims().last() else {
            return Err(FireError::ShapeMismatch(
                "LayerNorm requires input rank >= 1".into(),
            ));
        };
        if weight.shape.dims() != [d] || bias.shape.dims() != [d] {
            return Err(FireError::ShapeMismatch(format!(
                "LayerNorm weight {} and bias {} must match last dim [{d}]",
                weight.shape, bias.shape
            )));
        }
        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            return Ok((self.pool.alloc_zeroed(numel * elem_size)?, 0, true));
        }

        let rows = numel / d;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;
        let (b_mem, b_off, _bt) = self.ensure_contiguous_igpu(bias)?;
        let out = self.pool.alloc_uninit(numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let rows_u32 = to_u32(rows, "layer_norm rows")?;
        let d_u32 = to_u32(d, "layer_norm d")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "layer_norm_fwd_float",
            LAYER_NORM_FWD_SRC,
            &[rows],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, w_mem)?;
                ctx.set_arg_mem(k, 2, b_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, w_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, rows_u32)?;
                ctx.set_arg_u32(k, 8, d_u32)?;
                ctx.set_arg_f32(k, 9, eps)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        Ok((out, compile_us, hit))
    }

    /// Runs fused `LayerNorm` backward natively on iGPU returning `(grad_x, grad_w, grad_b, compile_us, hit)`.
    pub fn run_layer_norm_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        weight: TensorView<'_>,
        eps: f32,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let d = validate_layer_norm_backward(&grad_out, &x, &weight)?;

        let numel = x.shape.numel();
        if numel == 0 || d == 0 {
            return Ok((
                self.pool.alloc_zeroed(numel * elem_size)?,
                self.pool.alloc_zeroed(d * elem_size)?,
                self.pool.alloc_zeroed(d * elem_size)?,
                0,
                true,
            ));
        }

        let rows = numel / d;
        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;

        let grad_x = self.pool.alloc_uninit(numel * elem_size)?;
        let gx_mem = require_raw_mem(&grad_x)?;
        let mean_buf = self.pool.alloc_uninit(rows * 4)?;
        let mean_mem = require_raw_mem(&mean_buf)?;
        let inv_std_buf = self.pool.alloc_uninit(rows * 4)?;
        let inv_std_mem = require_raw_mem(&inv_std_buf)?;
        let rows_u32 = to_u32(rows, "layer_norm_bwd rows")?;
        let d_u32 = to_u32(d, "layer_norm_bwd d")?;

        let (cu_x, hit_x) = self.launch_cached_kernel(
            "layer_norm_bwd_x_float",
            LAYER_NORM_BWD_X_SRC,
            &[rows],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, gx_mem)?;
                ctx.set_arg_mem(k, 4, mean_mem)?;
                ctx.set_arg_mem(k, 5, inv_std_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, w_off)?;
                ctx.set_arg_u32(k, 9, rows_u32)?;
                ctx.set_arg_u32(k, 10, d_u32)?;
                ctx.set_arg_f32(k, 11, eps)?;
                ctx.set_arg_i32(k, 12, dtype_code)
            },
        )?;

        let grad_w = self.pool.alloc_uninit(d * elem_size)?;
        let gw_mem = require_raw_mem(&grad_w)?;
        let grad_b = self.pool.alloc_uninit(d * elem_size)?;
        let gb_mem = require_raw_mem(&grad_b)?;
        let (cu_wb, hit_wb) = self.launch_cached_kernel(
            "layer_norm_bwd_wb_float",
            LAYER_NORM_BWD_WB_SRC,
            &[d],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, mean_mem)?;
                ctx.set_arg_mem(k, 3, inv_std_mem)?;
                ctx.set_arg_mem(k, 4, gw_mem)?;
                ctx.set_arg_mem(k, 5, gb_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, x_off)?;
                ctx.set_arg_u32(k, 8, rows_u32)?;
                ctx.set_arg_u32(k, 9, d_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        drop((mean_buf, inv_std_buf));
        Ok((grad_x, grad_w, grad_b, cu_x + cu_wb, hit_x && hit_wb))
    }

    /// Runs embedding lookup natively on iGPU (`F32`/`F16`/`BF16`, `I32`/`I64` indices) with atomic OOB checking.
    pub fn run_embedding(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(weight.dtype)?;
        let is_i64 = index_is_i64(indices.dtype, "embedding")?;
        let (vocab, dim, out_shape) = validate_embedding(&weight, &indices)?;

        let n_indices = indices.shape.numel();
        if n_indices == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if vocab == 0 {
            return Err(FireError::OutOfBounds(
                "Embedding index out of bounds for empty vocab size 0".into(),
            ));
        }

        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (w_mem, w_off, _wt) = if dim > 0 {
            self.ensure_contiguous_igpu(weight)?
        } else {
            (idx_mem, 0u32, None)
        };
        let out = self
            .pool
            .alloc_uninit(n_indices * dim * weight.dtype.byte_size())?;
        let out_mem = if dim > 0 {
            require_raw_mem(&out)?
        } else {
            idx_mem
        };

        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let n_idx_u32 = to_u32(n_indices, "embedding n_indices")?;
        let vocab_u32 = to_u32(vocab, "embedding vocab")?;
        let dim_u32 = to_u32(dim, "embedding dim")?;
        let global_n = n_indices * dim.max(1);
        let _ = to_u32(global_n, "embedding global_n")?;

        let (compile_us, hit) = self.launch_cached_kernel(
            "embedding_fwd_float",
            EMBEDDING_FWD_SRC,
            &[global_n],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, w_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, w_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, n_idx_u32)?;
                ctx.set_arg_u32(k, 7, vocab_u32)?;
                ctx.set_arg_u32(k, 8, dim_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "Embedding index out of bounds for vocab size {vocab}"
            )));
        }
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs embedding backward natively on iGPU using `atomic_add_f32` accumulation + atomic OOB checking.
    pub fn run_embedding_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        vocab_size: usize,
        embed_dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        let is_i64 = index_is_i64(indices.dtype, "embedding_backward")?;
        let gw_numel = validate_embedding_backward(&grad_out, &indices, vocab_size, embed_dim)?;
        let n_indices = indices.shape.numel();
        if n_indices == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(gw_numel * grad_out.dtype.byte_size())?,
                0,
                true,
            ));
        }
        if vocab_size == 0 {
            return Err(FireError::OutOfBounds(
                "embedding_backward index out of bounds for vocab_size 0".into(),
            ));
        }

        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (go_mem, go_off, _got) = if embed_dim > 0 {
            self.ensure_contiguous_igpu(grad_out)?
        } else {
            (idx_mem, 0u32, None)
        };
        let grad_w_f32 = if embed_dim > 0 {
            Some(self.pool.alloc_zeroed(gw_numel * 4)?)
        } else {
            None
        };
        let gw_mem = match &grad_w_f32 {
            Some(buf) => require_raw_mem(buf)?,
            None => idx_mem,
        };
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_idx_u32 = to_u32(n_indices, "embedding_bwd n_indices")?;
        let vocab_u32 = to_u32(vocab_size, "embedding_bwd vocab")?;
        let dim_u32 = to_u32(embed_dim, "embedding_bwd dim")?;
        let global_n = n_indices * embed_dim.max(1);
        let _ = to_u32(global_n, "embedding_bwd global_n")?;

        let (cu, hit) = self.launch_cached_kernel(
            "embedding_bwd_f32",
            EMBEDDING_BWD_F32_SRC,
            &[global_n],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gw_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, n_idx_u32)?;
                ctx.set_arg_u32(k, 7, vocab_u32)?;
                ctx.set_arg_u32(k, 8, dim_u32)?;
                ctx.set_arg_i32(k, 9, is_i64)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "embedding_backward index out of bounds for vocab size {vocab_size}"
            )));
        }

        let Some(grad_w_f32) = grad_w_f32 else {
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        };
        if grad_out.dtype == DType::F32 {
            return Ok((grad_w_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_w_f32, gw_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs mean cross-entropy loss natively on iGPU (`F32`/`F16`/`BF16`, `I32` targets).
    pub fn run_cross_entropy(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
    ) -> FireResult<(f32, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let (n, v) = validate_cross_entropy(&logits, &targets)?;
        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let row_loss = self.pool.alloc_uninit(n * 4)?;
        let row_valid = self.pool.alloc_uninit(n * 4)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let rl_mem = require_raw_mem(&row_loss)?;
        let rv_mem = require_raw_mem(&row_valid)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(n, "ce N")?;
        let v_u32 = to_u32(v, "ce V")?;
        let wg_v = self.reduce_wg_size(v);

        let (cu1, hit1) = self.launch_cached_kernel(
            "ce_fwd_rows_float",
            CE_FWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, l_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, rl_mem)?;
                ctx.set_arg_mem(k, 3, rv_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, l_off)?;
                ctx.set_arg_u32(k, 6, t_off)?;
                ctx.set_arg_u32(k, 7, n_u32)?;
                ctx.set_arg_u32(k, 8, v_u32)?;
                ctx.set_arg_u32(k, 9, 0)?;
                ctx.set_arg_i64(k, 10, -100)?;
                ctx.set_arg_f32(k, 11, 0.0)?;
                ctx.set_arg_i32(k, 12, 0)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy target out of bounds for vocab size {v}"
            )));
        }

        let out_scalar = self.pool.alloc_uninit(4)?;
        let out_mem = require_raw_mem(&out_scalar)?;
        let wg_n = self.reduce_wg_size(n);
        let (cu2, hit2) = self.launch_cached_kernel(
            "ce_reduce_loss_float",
            CE_REDUCE_LOSS_SRC,
            &[wg_n],
            Some(&[wg_n]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, rl_mem)?;
                ctx.set_arg_mem(k, 1, rv_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, 1)?;
                ctx.set_arg_i32(k, 5, 0)
            },
        )?;

        let loss = self.pool.read_f32_scalar(&out_scalar)?;
        Ok((loss, cu1 + cu2, hit1 && hit2))
    }

    /// Runs mean cross-entropy backward natively on iGPU (`F32`/`F16`/`BF16`, `I32` targets).
    pub fn run_cross_entropy_backward(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        grad_loss: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let (n, v) = validate_cross_entropy(&logits, &targets)?;
        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let grad_logits = self.pool.alloc_uninit(n * v * logits.dtype.byte_size())?;
        let gl_mem = require_raw_mem(&grad_logits)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(n, "ce_bwd N")?;
        let v_u32 = to_u32(v, "ce_bwd V")?;
        let wg_v = self.reduce_wg_size(v);

        let (cu, hit) = self.launch_cached_kernel(
            "ce_bwd_rows_float",
            CE_BWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, l_mem)?;
                ctx.set_arg_mem(k, 1, l_mem)?;
                ctx.set_arg_mem(k, 2, t_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_mem(k, 4, gl_mem)?;
                ctx.set_arg_mem(k, 5, oob_mem)?;
                ctx.set_arg_u32(k, 6, 0)?;
                ctx.set_arg_u32(k, 7, l_off)?;
                ctx.set_arg_u32(k, 8, t_off)?;
                ctx.set_arg_u32(k, 9, n_u32)?;
                ctx.set_arg_u32(k, 10, v_u32)?;
                ctx.set_arg_u32(k, 11, 1)?;
                ctx.set_arg_u32(k, 12, 1)?;
                ctx.set_arg_f32(k, 13, grad_loss)?;
                ctx.set_arg_u32(k, 14, 0)?;
                ctx.set_arg_i64(k, 15, -100)?;
                ctx.set_arg_f32(k, 16, 0.0)?;
                ctx.set_arg_i32(k, 17, 0)?;
                ctx.set_arg_i32(k, 18, dtype_code)?;
                ctx.set_arg_f32(k, 19, 1.0)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_backward target out of bounds for vocab size {v}"
            )));
        }
        Ok((grad_logits, cu, hit))
    }

    /// Runs extended cross-entropy (`ignore_index`, `reduction`, `label_smoothing`) natively on iGPU.
    pub fn run_cross_entropy_ext(
        &self,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let is_i64 = index_is_i64(targets.dtype, "cross_entropy_ext")?;
        let (n, v) = validate_cross_entropy_ext(&logits, &targets, opts)?;

        let out_shape = match opts.reduction {
            ReductionMode::None => Shape::new(&[n]),
            ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
        };
        if n == 0 {
            return match opts.reduction {
                ReductionMode::None => Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true)),
                ReductionMode::Sum => {
                    let (buf, cu, hit) = self.fill_float_buf(1, logits.dtype, 0.0)?;
                    Ok((out_shape, buf, cu, hit))
                }
                ReductionMode::Mean => {
                    let (buf, cu, hit) = self.fill_float_buf(1, logits.dtype, f32::NAN)?;
                    Ok((out_shape, buf, cu, hit))
                }
            };
        }

        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let row_loss = self.pool.alloc_uninit(n * 4)?;
        let row_valid = self.pool.alloc_uninit(n * 4)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let rl_mem = require_raw_mem(&row_loss)?;
        let rv_mem = require_raw_mem(&row_valid)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(n, "ce_ext N")?;
        let v_u32 = to_u32(v, "ce_ext V")?;
        let wg_v = self.reduce_wg_size(v);

        let (cu1, hit1) = self.launch_cached_kernel(
            "ce_fwd_rows_float",
            CE_FWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, l_mem)?;
                ctx.set_arg_mem(k, 1, t_mem)?;
                ctx.set_arg_mem(k, 2, rl_mem)?;
                ctx.set_arg_mem(k, 3, rv_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, l_off)?;
                ctx.set_arg_u32(k, 6, t_off)?;
                ctx.set_arg_u32(k, 7, n_u32)?;
                ctx.set_arg_u32(k, 8, v_u32)?;
                ctx.set_arg_u32(k, 9, 1)?;
                ctx.set_arg_i64(k, 10, opts.ignore_index)?;
                ctx.set_arg_f32(k, 11, opts.label_smoothing)?;
                ctx.set_arg_i32(k, 12, is_i64)?;
                ctx.set_arg_i32(k, 13, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_ext target out of bounds for vocab size {v}"
            )));
        }

        match opts.reduction {
            ReductionMode::None => {
                if logits.dtype == DType::F32 {
                    Ok((out_shape, row_loss, cu1, hit1))
                } else {
                    let (casted, cu2, hit2) = self.cast_f32_to_dtype(&row_loss, n, logits.dtype)?;
                    Ok((out_shape, casted, cu1 + cu2, hit1 && hit2))
                }
            }
            ReductionMode::Mean | ReductionMode::Sum => {
                let is_mean = u32::from(opts.reduction == ReductionMode::Mean);
                let out = self.pool.alloc_uninit(logits.dtype.byte_size())?;
                let out_mem = require_raw_mem(&out)?;
                let wg_n = self.reduce_wg_size(n);
                let (cu2, hit2) = self.launch_cached_kernel(
                    "ce_reduce_loss_float",
                    CE_REDUCE_LOSS_SRC,
                    &[wg_n],
                    Some(&[wg_n]),
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, rl_mem)?;
                        ctx.set_arg_mem(k, 1, rv_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_u32(k, 4, is_mean)?;
                        ctx.set_arg_i32(k, 5, dtype_code)
                    },
                )?;
                Ok((out_shape, out, cu1 + cu2, hit1 && hit2))
            }
        }
    }

    /// Runs extended cross-entropy backward natively on iGPU (`ignore_index`, `reduction`, `label_smoothing`).
    pub fn run_cross_entropy_ext_backward(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_cross_entropy_ext_backward_scaled(grad_out, logits, targets, opts, 1.0)
    }

    /// Runs extended cross-entropy backward natively on iGPU multiplying each valid row's gradient
    /// scale by `scale` in `f32` op-math (avoiding `F16`/`BF16` precision loss in chunked CE).
    pub fn run_cross_entropy_ext_backward_scaled(
        &self,
        grad_out: TensorView<'_>,
        logits: TensorView<'_>,
        targets: TensorView<'_>,
        opts: CrossEntropyOpts,
        scale: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(logits.dtype)?;
        let is_i64 = index_is_i64(targets.dtype, "cross_entropy_ext_backward")?;
        let (n, v) = validate_cross_entropy_ext_backward(&grad_out, &logits, &targets, opts)?;

        if n == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (l_mem, l_off, _lt) = self.ensure_contiguous_igpu(logits)?;
        let (t_mem, t_off, _tt) = self.ensure_contiguous_igpu(targets)?;

        let n_u32 = to_u32(n, "ce_ext_bwd N")?;
        let v_u32 = to_u32(v, "ce_ext_bwd V")?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let valid_count_buf = self.pool.alloc_zeroed(4)?;
        let vc_mem = require_raw_mem(&valid_count_buf)?;

        let mut total_cu = 0u64;
        let mut all_hit = true;
        if opts.reduction == ReductionMode::Mean {
            let wg_n = self.reduce_wg_size(n);
            let (cu_c, hit_c) = self.launch_cached_kernel(
                "ce_count_valid",
                CE_COUNT_VALID_SRC,
                &[wg_n],
                Some(&[wg_n]),
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, t_mem)?;
                    ctx.set_arg_mem(k, 1, vc_mem)?;
                    ctx.set_arg_mem(k, 2, oob_mem)?;
                    ctx.set_arg_u32(k, 3, t_off)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, v_u32)?;
                    ctx.set_arg_u32(k, 6, 1)?;
                    ctx.set_arg_i64(k, 7, opts.ignore_index)?;
                    ctx.set_arg_i32(k, 8, is_i64)
                },
            )?;
            total_cu += cu_c;
            all_hit &= hit_c;
            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "cross_entropy_ext_backward target out of bounds for vocab size {v}"
                )));
            }
        }

        let red_mode: u32 = match opts.reduction {
            ReductionMode::None => 0,
            ReductionMode::Mean => 1,
            ReductionMode::Sum => 2,
        };
        let grad_logits = self.pool.alloc_uninit(n * v * logits.dtype.byte_size())?;
        let gl_mem = require_raw_mem(&grad_logits)?;
        let wg_v = self.reduce_wg_size(v);

        let (cu_b, hit_b) = self.launch_cached_kernel(
            "ce_bwd_rows_float",
            CE_BWD_ROWS_SRC,
            &[n * wg_v],
            Some(&[wg_v]),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, l_mem)?;
                ctx.set_arg_mem(k, 2, t_mem)?;
                ctx.set_arg_mem(k, 3, vc_mem)?;
                ctx.set_arg_mem(k, 4, gl_mem)?;
                ctx.set_arg_mem(k, 5, oob_mem)?;
                ctx.set_arg_u32(k, 6, go_off)?;
                ctx.set_arg_u32(k, 7, l_off)?;
                ctx.set_arg_u32(k, 8, t_off)?;
                ctx.set_arg_u32(k, 9, n_u32)?;
                ctx.set_arg_u32(k, 10, v_u32)?;
                ctx.set_arg_u32(k, 11, red_mode)?;
                ctx.set_arg_u32(k, 12, 0)?;
                ctx.set_arg_f32(k, 13, 0.0)?;
                ctx.set_arg_u32(k, 14, 1)?;
                ctx.set_arg_i64(k, 15, opts.ignore_index)?;
                ctx.set_arg_f32(k, 16, opts.label_smoothing)?;
                ctx.set_arg_i32(k, 17, is_i64)?;
                ctx.set_arg_i32(k, 18, dtype_code)?;
                ctx.set_arg_f32(k, 19, scale)
            },
        )?;
        total_cu += cu_b;
        all_hit &= hit_b;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "cross_entropy_ext_backward target out of bounds for vocab size {v}"
            )));
        }
        Ok((grad_logits, total_cu, all_hit))
    }

    /// Runs `O(T)` Flash-style SDPA forward natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_sdpa(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        is_causal: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let (out, _lse, cu, hit) = self.run_sdpa_ext(
            q,
            k,
            v,
            SdpaOpts {
                is_causal,
                enable_gqa: false,
                window_size: None,
                scale: None,
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs `O(T)` Flash-style SDPA with GQA, sliding window, and custom scale natively on iGPU,
    /// returning `(out [B, H_q, T_q, D_v], lse [B, H_q, T_q] F32, compile_us, hit)`.
    pub fn run_sdpa_ext(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        opts: SdpaOpts,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(q.dtype)?;
        let elem_size = q.dtype.byte_size();
        let (b, h_q, h_kv, t_q, t_k, d, d_v) = validate_sdpa_ext(&q, &k, &v, opts)?;
        let window_size = match opts.window_size {
            None => 0u32,
            Some(w) => to_u32(w, "sdpa window_size")?,
        };
        let scale = opts.scale.unwrap_or(1.0 / (d as f32).sqrt());

        let total_rows = b * h_q * t_q;
        let out_numel = total_rows * d_v;
        if total_rows == 0 || d_v == 0 {
            let out = self.pool.alloc_zeroed(out_numel * elem_size)?;
            let (lse, cu, hit) = if total_rows == 0 {
                (self.pool.alloc_zeroed(0)?, 0, true)
            } else {
                self.fill_float_buf(total_rows, DType::F32, f32::NEG_INFINITY)?
            };
            return Ok((out, lse, cu, hit));
        }
        if t_k == 0 {
            let out = self.pool.alloc_zeroed(out_numel * elem_size)?;
            let (lse, cu, hit) = self.fill_float_buf(total_rows, DType::F32, f32::NEG_INFINITY)?;
            return Ok((out, lse, cu, hit));
        }
        let _ = to_u32(total_rows, "sdpa total_rows")?;

        let (q_mem, q_off, _qt) = self.ensure_contiguous_igpu(q)?;
        let (k_mem, k_off, _kt) = self.ensure_contiguous_igpu(k)?;
        let (v_mem, v_off, _vt) = self.ensure_contiguous_igpu(v)?;

        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let lse = self.pool.alloc_uninit(total_rows * 4)?;
        let lse_mem = require_raw_mem(&lse)?;

        let b_u32 = to_u32(b, "sdpa B")?;
        let hq_u32 = to_u32(h_q, "sdpa H_q")?;
        let hkv_u32 = to_u32(h_kv, "sdpa H_kv")?;
        let tq_u32 = to_u32(t_q, "sdpa T_q")?;
        let tk_u32 = to_u32(t_k, "sdpa T_k")?;
        let d_u32 = to_u32(d, "sdpa D")?;
        let dv_u32 = to_u32(d_v, "sdpa D_v")?;
        let causal_u32 = u32::from(opts.is_causal);
        let wg = self.reduce_wg_size(d.max(d_v));

        let (compile_us, hit) = self.launch_cached_kernel(
            "sdpa_ext_fwd_float",
            SDPA_EXT_FWD_SRC,
            &[total_rows * wg],
            Some(&[wg]),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, q_mem)?;
                ctx.set_arg_mem(kh, 1, k_mem)?;
                ctx.set_arg_mem(kh, 2, v_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_u32(kh, 5, q_off)?;
                ctx.set_arg_u32(kh, 6, k_off)?;
                ctx.set_arg_u32(kh, 7, v_off)?;
                ctx.set_arg_u32(kh, 8, b_u32)?;
                ctx.set_arg_u32(kh, 9, hq_u32)?;
                ctx.set_arg_u32(kh, 10, hkv_u32)?;
                ctx.set_arg_u32(kh, 11, tq_u32)?;
                ctx.set_arg_u32(kh, 12, tk_u32)?;
                ctx.set_arg_u32(kh, 13, d_u32)?;
                ctx.set_arg_u32(kh, 14, dv_u32)?;
                ctx.set_arg_u32(kh, 15, causal_u32)?;
                ctx.set_arg_u32(kh, 16, window_size)?;
                ctx.set_arg_f32(kh, 17, scale)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;
        Ok((out, lse, compile_us, hit))
    }

    /// Runs `O(T)` FlashAttention-2 SDPA backward (GQA + causal + sliding window + custom scale)
    /// natively on iGPU with zero atomics, returning `(grad_q, grad_k, grad_v, compile_us, hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sdpa_ext_backward(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        opts: SdpaOpts,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(q.dtype)?;
        let elem_size = q.dtype.byte_size();
        let (b, h_q, h_kv, t_q, t_k, d, d_v) =
            validate_sdpa_ext_backward(&grad_out, &q, &k, &v, &out, &lse, opts)?;
        let window_size = match opts.window_size {
            None => 0u32,
            Some(w) => to_u32(w, "sdpa_bwd window_size")?,
        };
        let scale = opts.scale.unwrap_or(1.0 / (d as f32).sqrt());

        let total_q_rows = b * h_q * t_q;
        let total_kv_rows = b * h_kv * t_k;
        if total_q_rows == 0 || total_kv_rows == 0 || d_v == 0 {
            return Ok((
                self.pool.alloc_zeroed(q.shape.numel() * elem_size)?,
                self.pool.alloc_zeroed(k.shape.numel() * elem_size)?,
                self.pool.alloc_zeroed(v.shape.numel() * elem_size)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (q_mem, q_off, _qt) = self.ensure_contiguous_igpu(q)?;
        let (k_mem, k_off, _kt) = self.ensure_contiguous_igpu(k)?;
        let (v_mem, v_off, _vt) = self.ensure_contiguous_igpu(v)?;
        let (o_mem, o_off, _ot) = self.ensure_contiguous_igpu(out)?;
        let (lse_mem, lse_off, _lt) = self.ensure_contiguous_igpu(lse)?;

        let delta_buf = self.pool.alloc_uninit(total_q_rows * 4)?;
        let delta_mem = require_raw_mem(&delta_buf)?;
        let total_q_u32 = to_u32(total_q_rows, "sdpa_bwd total_q_rows")?;
        let _ = to_u32(total_kv_rows, "sdpa_bwd total_kv_rows")?;
        let b_u32 = to_u32(b, "sdpa_bwd B")?;
        let hq_u32 = to_u32(h_q, "sdpa_bwd H_q")?;
        let hkv_u32 = to_u32(h_kv, "sdpa_bwd H_kv")?;
        let tq_u32 = to_u32(t_q, "sdpa_bwd T_q")?;
        let tk_u32 = to_u32(t_k, "sdpa_bwd T_k")?;
        let d_u32 = to_u32(d, "sdpa_bwd D")?;
        let dv_u32 = to_u32(d_v, "sdpa_bwd D_v")?;
        let causal_u32 = u32::from(opts.is_causal);
        let wg = self.reduce_wg_size(d.max(d_v));

        // 1. Precompute row-wise D_i = dot(dO_i, O_i).
        let (cu1, hit1) = self.launch_cached_kernel(
            "sdpa_bwd_delta_float",
            SDPA_BWD_DELTA_SRC,
            &[total_q_rows],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, o_mem)?;
                ctx.set_arg_mem(kh, 2, delta_mem)?;
                ctx.set_arg_u32(kh, 3, go_off)?;
                ctx.set_arg_u32(kh, 4, o_off)?;
                ctx.set_arg_u32(kh, 5, total_q_u32)?;
                ctx.set_arg_u32(kh, 6, dv_u32)?;
                ctx.set_arg_i32(kh, 7, dtype_code)
            },
        )?;

        // 2. Compute grad_q [B, H_q, T_q, D].
        let grad_q = self.pool.alloc_uninit(q.shape.numel() * elem_size)?;
        let gq_mem = require_raw_mem(&grad_q)?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "sdpa_bwd_dq_float",
            SDPA_BWD_DQ_SRC,
            &[total_q_rows * wg],
            Some(&[wg]),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, q_mem)?;
                ctx.set_arg_mem(kh, 2, k_mem)?;
                ctx.set_arg_mem(kh, 3, v_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_mem(kh, 5, delta_mem)?;
                ctx.set_arg_mem(kh, 6, gq_mem)?;
                ctx.set_arg_u32(kh, 7, go_off)?;
                ctx.set_arg_u32(kh, 8, q_off)?;
                ctx.set_arg_u32(kh, 9, k_off)?;
                ctx.set_arg_u32(kh, 10, v_off)?;
                ctx.set_arg_u32(kh, 11, lse_off)?;
                ctx.set_arg_u32(kh, 12, b_u32)?;
                ctx.set_arg_u32(kh, 13, hq_u32)?;
                ctx.set_arg_u32(kh, 14, hkv_u32)?;
                ctx.set_arg_u32(kh, 15, tq_u32)?;
                ctx.set_arg_u32(kh, 16, tk_u32)?;
                ctx.set_arg_u32(kh, 17, d_u32)?;
                ctx.set_arg_u32(kh, 18, dv_u32)?;
                ctx.set_arg_u32(kh, 19, causal_u32)?;
                ctx.set_arg_u32(kh, 20, window_size)?;
                ctx.set_arg_f32(kh, 21, scale)?;
                ctx.set_arg_i32(kh, 22, dtype_code)
            },
        )?;

        // 3. Compute grad_k [B, H_kv, T_k, D] and grad_v [B, H_kv, T_k, D_v] (zero-atomic GQA sum).
        let grad_k = self.pool.alloc_uninit(k.shape.numel() * elem_size)?;
        let gk_mem = require_raw_mem(&grad_k)?;
        let grad_v = self.pool.alloc_uninit(v.shape.numel() * elem_size)?;
        let gv_mem = require_raw_mem(&grad_v)?;
        let (cu3, hit3) = self.launch_cached_kernel(
            "sdpa_bwd_dkv_float",
            SDPA_BWD_DKV_SRC,
            &[total_kv_rows * wg],
            Some(&[wg]),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, q_mem)?;
                ctx.set_arg_mem(kh, 2, k_mem)?;
                ctx.set_arg_mem(kh, 3, v_mem)?;
                ctx.set_arg_mem(kh, 4, lse_mem)?;
                ctx.set_arg_mem(kh, 5, delta_mem)?;
                ctx.set_arg_mem(kh, 6, gk_mem)?;
                ctx.set_arg_mem(kh, 7, gv_mem)?;
                ctx.set_arg_u32(kh, 8, go_off)?;
                ctx.set_arg_u32(kh, 9, q_off)?;
                ctx.set_arg_u32(kh, 10, k_off)?;
                ctx.set_arg_u32(kh, 11, v_off)?;
                ctx.set_arg_u32(kh, 12, lse_off)?;
                ctx.set_arg_u32(kh, 13, b_u32)?;
                ctx.set_arg_u32(kh, 14, hq_u32)?;
                ctx.set_arg_u32(kh, 15, hkv_u32)?;
                ctx.set_arg_u32(kh, 16, tq_u32)?;
                ctx.set_arg_u32(kh, 17, tk_u32)?;
                ctx.set_arg_u32(kh, 18, d_u32)?;
                ctx.set_arg_u32(kh, 19, dv_u32)?;
                ctx.set_arg_u32(kh, 20, causal_u32)?;
                ctx.set_arg_u32(kh, 21, window_size)?;
                ctx.set_arg_f32(kh, 22, scale)?;
                ctx.set_arg_i32(kh, 23, dtype_code)
            },
        )?;

        drop(delta_buf);
        Ok((
            grad_q,
            grad_k,
            grad_v,
            cu1 + cu2 + cu3,
            hit1 && hit2 && hit3,
        ))
    }
}
