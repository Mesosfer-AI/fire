//! Forward CUDA FlashAttention-2, cuBLAS attention, and SM75 Tensor-Core forward launchers.

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::{arg_ptr, checked_elem_bytes, checked_u32, checked_u64, BLOCK_1D, MAX_GRID_X};
use super::{
    attention_query_tile, build_tc_attn_fwd_options, checked_bias_chunk_off,
    checked_elem_device_ptr, resolve_p3_fwd_chunk_batch, resolve_tc_attn_bwd_dtype_ok,
    resolve_tc_attn_fwd_enabled, BLOCK_FLASH, MAX_CHUNK_SCORES,
};
use crate::cuda::kernels_flash_attn::{
    CUDA_P2_FLASH_ATTN_FWD_SRC, CUDA_P3_ATTN_SOFTMAX_FWD_SRC, CUDA_SM75_ATTN_BWD_SRC,
};
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CublasGemmParams, CudaContext};
use crate::TensorView;

impl CudaContext {
    /// Runs tiled FlashAttention-2 forward natively in `F32`/`F16`/`BF16` (`head_dim <= 128`,
    /// `Noop`/`Causal`/`SlidingWindow`/`BiasTensor`, zero whole-tensor cast launches).
    #[allow(clippy::too_many_arguments)]
    pub fn run_flash_attn_fwd_p2(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_flash_attn_fwd_p2";
        let mut dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        if k.dtype != q.dtype || v.dtype != q.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: q/k/v dtypes must match, got {}, {}, {}",
                q.dtype, k.dtype, v.dtype
            )));
        }
        let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
        if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D q/k/v, got {}, {}, {}",
                q.shape, k.shape, v.shape
            )));
        }
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        if kd[0] != batch || vd != kd || kd[3] != head_dim {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible q/k/v shapes {}, {}, {}",
                q.shape, k.shape, v.shape
            )));
        }
        if head_dim == 0 || head_dim > 128 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: head_dim must be in 1..=128, got {head_dim}"
            )));
        }
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: num_heads ({num_heads}) must be divisible by non-zero num_kv_heads ({num_kv_heads})"
            )));
        }
        if batch > 65_535 || num_heads > 65_535 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: batch ({batch}) and num_heads ({num_heads}) must be <= 65535"
            )));
        }
        if bias.is_none() {
            if let Some(dec_res) =
                self.try_run_strided_decode_sdpa(q, k, v, score_mod_code, scale, window_size)?
            {
                return Ok(dec_res);
            }
        }
        let (q_ref, q_off_sz) = self.ensure_contig_p2(q, OP, "q")?;
        let (k_ref, k_off_sz) = self.ensure_contig_p2(k, OP, "k")?;
        let (v_ref, v_off_sz) = self.ensure_contig_p2(v, OP, "v")?;
        let target_4d = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
        let (bias_info, mut has_bias) = self.resolve_flash_bias(bias, &target_4d, OP)?;

        let out_numel = q.shape.checked_numel()?;
        let lse_numel = batch
            .checked_mul(num_heads)
            .and_then(|v| v.checked_mul(seq_q))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse numel overflow")))?;
        let out_bytes = checked_elem_bytes(out_numel, q.dtype.byte_size(), OP, "out")?;
        let lse_bytes = checked_elem_bytes(lse_numel, 4, OP, "lse")?;
        if out_numel == 0 || seq_k == 0 {
            let out = self.pool.alloc_zeroed(out_bytes)?;
            let lse = if lse_numel > 0 {
                let mut neg_inf = Vec::with_capacity(lse_bytes);
                for _ in 0..lse_numel {
                    neg_inf.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
                }
                self.pool.alloc_from_bytes(&neg_inf)?
            } else {
                self.pool.alloc_zeroed(0)?
            };
            return Ok((out, lse));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let lse = self.pool.alloc_uninit(lse_bytes)?;

        let mut q_ptr = q_ref.device_ptr();
        let mut k_ptr = k_ref.device_ptr();
        let mut v_ptr = v_ref.device_ptr();
        let (mut bias_ptr, bias_off_sz, mut bias_dt, bias_st) = match &bias_info {
            Some((r, off, dt, st)) => (r.device_ptr(), *off, *dt, *st),
            None => (0u64, 0usize, 0i32, [0u64; 4]),
        };
        let mut out_ptr = out.device_ptr();
        let mut lse_ptr = lse.device_ptr();
        let mut q_off = checked_u64(q_off_sz, OP, "q_off")?;
        let mut k_off = checked_u64(k_off_sz, OP, "k_off")?;
        let mut v_off = checked_u64(v_off_sz, OP, "v_off")?;
        let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut nh_u32 = checked_u32(num_heads, OP, "num_heads")?;
        let mut nkv_u32 = checked_u32(num_kv_heads, OP, "num_kv_heads")?;
        let mut sq_u32 = checked_u32(seq_q, OP, "seq_q")?;
        let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
        let mut hd_u32 = checked_u32(head_dim, OP, "head_dim")?;
        let mut scale_f32 = scale;
        let mut sm_u32 = score_mod_code;
        let mut win_u32 = checked_u32(window_size, OP, "window_size")?;
        let mut bb_st = bias_st[0];
        let mut bh_st = bias_st[1];
        let mut bq_st = bias_st[2];
        let mut bk_st = bias_st[3];

        let grid = [
            checked_u32(seq_q.div_ceil(4), OP, "grid_x")?,
            nh_u32,
            batch_u32,
        ];
        let mut args = [
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut bias_off),
            arg_ptr(&mut batch_u32),
            arg_ptr(&mut nh_u32),
            arg_ptr(&mut nkv_u32),
            arg_ptr(&mut sq_u32),
            arg_ptr(&mut sk_u32),
            arg_ptr(&mut hd_u32),
            arg_ptr(&mut scale_f32),
            arg_ptr(&mut sm_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut dtype_code),
            arg_ptr(&mut bias_dt),
            arg_ptr(&mut bb_st),
            arg_ptr(&mut bh_st),
            arg_ptr(&mut bq_st),
            arg_ptr(&mut bk_st),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_flash_attn_fwd_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_flash_attn_fwd_p2",
                CUDA_P2_FLASH_ATTN_FWD_SRC,
                &[],
                grid,
                [BLOCK_FLASH, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok((out, lse))
    }

    /// Runs `cuBLAS`-backed (`cublasSgemmStridedBatched` / `cublasGemmStridedBatchedEx` Tensor
    /// Cores) attention forward with a single-pass warp-shuffle masked softmax kernel across
    /// `F32`/`F16`/`BF16`, zero-copy GQA batch grouping, outer batch chunking, any `head_dim >= 1`,
    /// and zero extra saved autograd buffers (returns `(out, lse)` only).
    ///
    /// For `DType::F16` and `DType::BF16`, `Q @ K^T` writes `F32` scores via mixed-precision
    /// Tensor-Core `cuBLAS` before softmax casts `P` back to `q.dtype` so scores never overflow
    /// or lose precision. Masked positions in `S` are isolated before softmax; as with PyTorch
    /// `math` SDPA, dense `cuBLAS` GEMMs (`P @ V`) follow IEEE-754 `0.0 * Inf = NaN` if masked
    /// `V` elements themselves are non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cublas_flash_attn_fwd_p3(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        self.run_cublas_flash_attn_fwd_p3_chunked(
            q,
            k,
            v,
            bias,
            score_mod_code,
            scale,
            window_size,
            MAX_CHUNK_SCORES,
        )
    }

    /// Launches the SRAM Tensor-Core flash attention forward kernel (`fire_attention_sm75_fwd`)
    /// without cuBLAS or an `O(T^2)` score matrix when eligible, returning `Ok(None)` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_tc_attn_fwd_sm75(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer)>> {
        self.try_run_tc_attn_fwd_sm75_impl(q, k, v, bias, score_mod_code, scale, window_size, true)
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_tc_attn_fwd_sm75_for_test(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer)>> {
        self.try_run_tc_attn_fwd_sm75_impl(q, k, v, bias, score_mod_code, scale, window_size, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_run_tc_attn_fwd_sm75_impl(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
        require_live: bool,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer)>> {
        const OP: &str = "CudaContext::try_run_tc_attn_fwd_sm75";
        if !matches!(q.dtype, DType::F16 | DType::BF16)
            || k.dtype != q.dtype
            || v.dtype != q.dtype
            || !matches!(score_mod_code, 0 | 1 | 2 | 7)
            || (require_live && !self.handle.driver.is_live_library())
            || !resolve_tc_attn_bwd_dtype_ok(q.dtype, self.compute_capability(), self.device_name())
            || !resolve_tc_attn_fwd_enabled(std::env::var_os("FIRE_CUDA_TC_ATTN_FWD").as_deref())
        {
            return Ok(None);
        }
        let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
        if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
            return Ok(None);
        }
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        let Some(bh_total) = batch.checked_mul(num_heads) else {
            return Ok(None);
        };
        if batch == 0
            || kd[0] != batch
            || kd[3] != head_dim
            || vd != kd
            || head_dim != 128
            || seq_q != seq_k
            || seq_q < 32
            || !seq_q.is_multiple_of(32)
            || seq_q > 32768
            || num_heads == 0
            || num_kv_heads == 0
            || !num_heads.is_multiple_of(num_kv_heads)
            || bh_total > 65535
        {
            return Ok(None);
        }
        if let Some(bv) = bias {
            if !matches!(bv.dtype, DType::F32 | DType::F16 | DType::BF16) || bv.shape.rank() > 4 {
                return Ok(None);
            }
        }
        let (q_ref, q_off_sz, q_bthd) = self.resolve_sm75_input(q, OP, "q")?;
        let (k_ref, k_off_sz, k_bthd) = self.resolve_sm75_input(k, OP, "k")?;
        let (v_ref, v_off_sz, v_bthd) = self.resolve_sm75_input(v, OP, "v")?;
        let target_4d = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
        let (bias_info, _) = self.resolve_flash_bias(bias, &target_4d, OP)?;
        let out_bytes = checked_elem_bytes(q.shape.checked_numel()?, 2, OP, "out")?;
        let lse_numel = bh_total
            .checked_mul(seq_q)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse numel overflow")))?;
        let lse_bytes = checked_elem_bytes(lse_numel, 4, OP, "lse")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let lse = self.pool.alloc_uninit(lse_bytes)?;
        let is_bf16 = q.dtype == DType::BF16;
        let arch_opt = self.nvrtc_compute_arch_flag(if is_bf16 { (8, 0) } else { (7, 5) });
        let options_owned = build_tc_attn_fwd_options(arch_opt.as_str(), is_bf16);
        let options: Vec<&str> = options_owned.iter().map(String::as_str).collect();
        let mut qp = checked_elem_device_ptr(&q_ref, q_off_sz, 2, OP)?;
        let mut kp = checked_elem_device_ptr(&k_ref, k_off_sz, 2, OP)?;
        let mut vp = checked_elem_device_ptr(&v_ref, v_off_sz, 2, OP)?;
        let (mut bp, mut bias_type, [mut sb, mut sh, mut sq, mut sk]) = match &bias_info {
            Some((buf, off, dt, st)) => (
                checked_elem_device_ptr(buf, *off, if *dt == 0 { 4 } else { 2 }, OP)?,
                *dt,
                *st,
            ),
            None => (0u64, 0i32, [0u64; 4]),
        };
        let mut op = out.device_ptr();
        let mut lp = lse.device_ptr();
        let mut heads = num_heads as u32;
        let mut kv_heads = num_kv_heads as u32;
        let mut length = seq_q as i32;
        let mut scale_arg = scale;
        let mut mask = score_mod_code as i32;
        let mut window = checked_u32(window_size, OP, "window")?;
        let mut bthd_mask: u32 =
            u32::from(q_bthd) | (u32::from(k_bthd) << 1) | (u32::from(v_bthd) << 2);
        let mut args = [
            arg_ptr(&mut qp),
            arg_ptr(&mut kp),
            arg_ptr(&mut vp),
            arg_ptr(&mut bp),
            arg_ptr(&mut op),
            arg_ptr(&mut lp),
            arg_ptr(&mut heads),
            arg_ptr(&mut kv_heads),
            arg_ptr(&mut length),
            arg_ptr(&mut scale_arg),
            arg_ptr(&mut mask),
            arg_ptr(&mut window),
            arg_ptr(&mut bias_type),
            arg_ptr(&mut sb),
            arg_ptr(&mut sh),
            arg_ptr(&mut sq),
            arg_ptr(&mut sk),
            arg_ptr(&mut bthd_mask),
        ];
        // SAFETY: Validated contiguous/BTHD 16-bit Q/K/V and optional strided bias buffers; each
        // CTA writes disjoint 64-row slices of `out` and `lse` matching the 18-arg CUDA ABI.
        unsafe {
            self.launch_cached_kernel(
                "fire_attention_sm75_fwd",
                CUDA_SM75_ATTN_BWD_SRC,
                &options,
                [seq_q.div_ceil(64) as u32, bh_total as u32, 1],
                [128, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(Some((out, lse)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_cublas_flash_attn_fwd_p3_chunked(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
        max_chunk_scores: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_cublas_flash_attn_fwd_p3";
        let mut probs_dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        if k.dtype != q.dtype || v.dtype != q.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: q/k/v dtypes must match, got {}, {}, {}",
                q.dtype, k.dtype, v.dtype
            )));
        }
        let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
        if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D q/k/v, got {}, {}, {}",
                q.shape, k.shape, v.shape
            )));
        }
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        if kd[0] != batch || vd != kd || kd[3] != head_dim {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible q/k/v shapes {}, {}, {}",
                q.shape, k.shape, v.shape
            )));
        }
        if head_dim == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: head_dim must be >= 1"
            )));
        }
        if num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: num_heads ({num_heads}) must be divisible by non-zero num_kv_heads ({num_kv_heads})"
            )));
        }

        if let Some(tc_res) =
            self.try_run_tc_attn_fwd_sm75(q, k, v, bias, score_mod_code, scale, window_size)?
        {
            return Ok(tc_res);
        }
        if bias.is_none() {
            if let Some(dec_res) =
                self.try_run_strided_decode_sdpa(q, k, v, score_mod_code, scale, window_size)?
            {
                return Ok(dec_res);
            }
        }

        let (q_ref, q_off_sz) = self.ensure_contig_p2(q, OP, "q")?;
        let (k_ref, k_off_sz) = self.ensure_contig_p2(k, OP, "k")?;
        let (v_ref, v_off_sz) = self.ensure_contig_p2(v, OP, "v")?;
        let target_4d = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
        let (bias_info, mut has_bias) = self.resolve_flash_bias(bias, &target_4d, OP)?;

        let out_numel = q.shape.checked_numel()?;
        let lse_numel = batch
            .checked_mul(num_heads)
            .and_then(|x| x.checked_mul(seq_q))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse numel overflow")))?;
        let eb = q.dtype.byte_size();
        let out_bytes = checked_elem_bytes(out_numel, eb, OP, "out")?;
        let lse_bytes = checked_elem_bytes(lse_numel, 4, OP, "lse")?;
        if out_numel == 0 || seq_k == 0 {
            let out = self.pool.alloc_zeroed(out_bytes)?;
            let lse = if lse_numel > 0 {
                let mut neg_inf = Vec::with_capacity(lse_bytes);
                for _ in 0..lse_numel {
                    neg_inf.extend_from_slice(&f32::NEG_INFINITY.to_le_bytes());
                }
                self.pool.alloc_from_bytes(&neg_inf)?
            } else {
                self.pool.alloc_zeroed(0)?
            };
            return Ok((out, lse));
        }

        let gqa_ratio = num_heads / num_kv_heads;
        let full_m_grp = gqa_ratio
            .checked_mul(seq_q)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m_grp overflow")))?;
        let tile = attention_query_tile(q.dtype, gqa_ratio, seq_q, seq_k, score_mod_code);
        let use_f32_scores = matches!(q.dtype, DType::F16 | DType::BF16);
        let (max_b, per_b_scores) = resolve_p3_fwd_chunk_batch(
            batch,
            num_heads,
            num_kv_heads,
            seq_q,
            seq_k,
            head_dim,
            tile,
            use_f32_scores,
            max_chunk_scores,
            OP,
        )?;
        let scores_numel = max_b
            .checked_mul(per_b_scores)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: scores numel overflow")))?;
        let q_stride = i64::try_from(
            full_m_grp
                .checked_mul(head_dim)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q_stride overflow")))?,
        )
        .map_err(|_| FireError::InvalidArgument(format!("{OP}: q_stride overflows i64")))?;
        let k_stride = i64::try_from(
            seq_k
                .checked_mul(head_dim)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: k_stride overflow")))?,
        )
        .map_err(|_| FireError::InvalidArgument(format!("{OP}: k_stride overflows i64")))?;
        let q_batch_elems = num_heads
            .checked_mul(seq_q)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q batch stride overflow")))?;
        let kv_batch_elems = num_kv_heads
            .checked_mul(seq_k)
            .and_then(|n| n.checked_mul(head_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: kv batch stride overflow")))?;
        let lse_batch_elems = num_heads.checked_mul(seq_q).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: lse batch stride overflow"))
        })?;

        let scores_dtype = if use_f32_scores { DType::F32 } else { q.dtype };
        let mut scores_dtype_code = cuda_nanochat_float_dtype_code(scores_dtype)?;
        let mut s_buf = self.pool.alloc_uninit(checked_elem_bytes(
            scores_numel,
            scores_dtype.byte_size(),
            OP,
            "scores",
        )?)?;
        let p_buf_opt = if use_f32_scores {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(scores_numel, eb, OP, "probs")?)?,
            )
        } else {
            None
        };
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let lse = self.pool.alloc_uninit(lse_bytes)?;
        let (bias_ptr_base, bias_off_sz, bias_dt_val, bias_st) = match &bias_info {
            Some((r, off, dt, st)) => (r.device_ptr(), *off, *dt, *st),
            None => (0u64, 0usize, 0i32, [0u64; 4]),
        };

        for b_start in (0..batch).step_by(max_b) {
            let cur_b = (batch - b_start).min(max_b);
            let cur_bc = cur_b
                .checked_mul(num_kv_heads)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: cur_bc overflow")))?;
            let q_chunk_off = b_start
                .checked_mul(q_batch_elems)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q chunk overflow")))?;
            let kv_chunk_off = b_start
                .checked_mul(kv_batch_elems)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: kv chunk overflow")))?;
            let q_b_off = q_off_sz
                .checked_add(q_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q_b_off overflow")))?;
            let k_b_off = k_off_sz
                .checked_add(kv_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: k_b_off overflow")))?;
            let v_b_off = v_off_sz
                .checked_add(kv_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: v_b_off overflow")))?;
            let o_b_off = q_chunk_off;
            let lse_chunk_off = b_start
                .checked_mul(lse_batch_elems)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse chunk overflow")))?;
            let bias_b_off =
                checked_bias_chunk_off(has_bias, bias_off_sz, b_start, bias_st[0], OP)?;

            // Start at the last query block so the first GEMMs cover every key.
            // Earlier causal blocks need only the prefix ending at their last query.
            for start in (0..seq_q).step_by(tile).rev() {
                let q_rows = tile.min(seq_q - start);
                let m_grp = gqa_ratio * q_rows;
                // A general bias (7) can expose future keys, including on the first tile.
                let tile_seq_k = if tile < seq_q && matches!(score_mod_code, 1 | 2) {
                    start + q_rows
                } else {
                    seq_k
                };
                let s_stride = i64::try_from(m_grp * tile_seq_k).map_err(|_| {
                    FireError::InvalidArgument(format!("{OP}: score stride overflow"))
                })?;
                let q_base = start * head_dim;
                let q_a_off = q_b_off
                    .checked_add(q_base)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q_a_off overflow")))?;
                let o_c_off = o_b_off
                    .checked_add(q_base)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: o_c_off overflow")))?;
                // 1. S = scale * (Q_grp @ K^T) via cuBLAS StridedBatched (F16/BF16 -> F32 scores)
                self.cublas_gemm_row_major_mixed_c(
                    q_ref.as_buf(),
                    k_ref.as_buf(),
                    &mut s_buf,
                    CublasGemmParams {
                        batch_count: cur_bc,
                        m: m_grp,
                        n: tile_seq_k,
                        k: head_dim,
                        a_offset: q_a_off,
                        b_offset: k_b_off,
                        c_offset: 0,
                        trans_a: false,
                        trans_b: true,
                        lda: head_dim,
                        ldb: head_dim,
                        ldc: tile_seq_k,
                        stride_a: q_stride,
                        stride_b: k_stride,
                        stride_c: s_stride,
                        alpha: scale,
                        beta: 0.0,
                        dtype: q.dtype,
                    },
                    scores_dtype,
                )?;

                // 2. Single-pass masked softmax: S (F32 for F16/BF16, else q.dtype) -> P (q.dtype) + F32 LSE
                let mut s_ptr = s_buf.device_ptr();
                let mut p_ptr = p_buf_opt.as_ref().map_or(s_ptr, CudaBuffer::device_ptr);
                let mut bias_ptr = bias_ptr_base;
                let mut bias_dt = bias_dt_val;
                let mut lse_ptr = lse.device_ptr();
                let mut lse_off = checked_u64(lse_chunk_off, OP, "lse_off")?;
                let mut bias_off = bias_b_off;
                let mut batch_u32 = checked_u32(cur_b, OP, "batch")?;
                let mut nh_u32 = checked_u32(num_heads, OP, "num_heads")?;
                let mut sq_u32 = checked_u32(q_rows, OP, "q_rows")?;
                let mut start_u32 = checked_u32(start, OP, "query_start")?;
                let mut full_u32 = checked_u32(seq_q, OP, "seq_q")?;
                let mut sk_u32 = checked_u32(tile_seq_k, OP, "seq_k")?;
                let mut sm_u32 = score_mod_code;
                let mut win_u32 = checked_u32(window_size, OP, "window_size")?;
                let mut bb_st = bias_st[0];
                let mut bh_st = bias_st[1];
                let mut bq_st = bias_st[2];
                let mut bk_st = bias_st[3];

                let chunk_rows = cur_bc
                    .checked_mul(m_grp)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: grid_x overflow")))?;
                let grid = [
                    checked_u32(chunk_rows.clamp(1, MAX_GRID_X), OP, "grid_x")?,
                    1,
                    1,
                ];
                let mut sm_args = [
                    arg_ptr(&mut s_ptr),
                    arg_ptr(&mut p_ptr),
                    arg_ptr(&mut bias_ptr),
                    arg_ptr(&mut lse_ptr),
                    arg_ptr(&mut bias_off),
                    arg_ptr(&mut batch_u32),
                    arg_ptr(&mut nh_u32),
                    arg_ptr(&mut sq_u32),
                    arg_ptr(&mut sk_u32),
                    arg_ptr(&mut sm_u32),
                    arg_ptr(&mut win_u32),
                    arg_ptr(&mut has_bias),
                    arg_ptr(&mut scores_dtype_code),
                    arg_ptr(&mut probs_dtype_code),
                    arg_ptr(&mut bias_dt),
                    arg_ptr(&mut bb_st),
                    arg_ptr(&mut bh_st),
                    arg_ptr(&mut bq_st),
                    arg_ptr(&mut bk_st),
                    arg_ptr(&mut start_u32),
                    arg_ptr(&mut full_u32),
                    arg_ptr(&mut lse_off),
                ];
                // The specialized kernel processes exactly one complete row per CTA.
                let fast512 = use_f32_scores
                    && seq_q == 512
                    && tile_seq_k == 512
                    && q_rows == 512
                    && head_dim == 128
                    && gqa_ratio == 1
                    && chunk_rows <= MAX_GRID_X
                    && std::env::var_os("FIRE_CUDA_SOFTMAX512").as_deref()
                        != Some(std::ffi::OsStr::new("0"));
                // SAFETY: Both entry points use the same 22-arg pointer and scalar ABI.
                unsafe {
                    self.launch_cached_kernel(
                        if fast512 {
                            "fire_cuda_attn_softmax512"
                        } else {
                            "fire_cuda_attn_softmax_fwd_p3"
                        },
                        CUDA_P3_ATTN_SOFTMAX_FWD_SRC,
                        &[],
                        grid,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut sm_args,
                    )?;
                }
                let p_buf = p_buf_opt.as_ref().unwrap_or(&s_buf);
                // 3. O = P_grp @ V via cuBLAS StridedBatched
                self.cublas_gemm_row_major(
                    p_buf,
                    v_ref.as_buf(),
                    &mut out,
                    CublasGemmParams {
                        batch_count: cur_bc,
                        m: m_grp,
                        n: head_dim,
                        k: tile_seq_k,
                        a_offset: 0,
                        b_offset: v_b_off,
                        c_offset: o_c_off,
                        trans_a: false,
                        trans_b: false,
                        lda: tile_seq_k,
                        ldb: head_dim,
                        ldc: head_dim,
                        stride_a: s_stride,
                        stride_b: k_stride,
                        stride_c: q_stride,
                        alpha: 1.0,
                        beta: 0.0,
                        dtype: q.dtype,
                    },
                )?;
            }
        }
        Ok((out, lse))
    }
}
