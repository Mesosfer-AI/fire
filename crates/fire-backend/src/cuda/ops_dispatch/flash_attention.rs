//! FlashAttention-2 tiled CUDA launchers, cuBLAS-backed FlashAttention forward/backward
//! (including SM75 attention backward), and fused extended cross-entropy backward.

use fire_types::{DType, FireError, FireResult, Shape};

use super::strided_compare::validate_strided_bounds_u;
use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, CudaBufRef as CudaBufRefP2, BLOCK_1D,
    MAX_GRID_X,
};
use crate::cuda::kernels_flash_attn::{
    CUDA_P2_FLASH_ATTN_BWD_DKV_SRC, CUDA_P2_FLASH_ATTN_BWD_DQ_SRC, CUDA_P2_FLASH_ATTN_BWD_PREP_SRC,
    CUDA_P2_FLASH_ATTN_FWD_SRC, CUDA_P3_ATTN_SOFTMAX_BWD_SRC, CUDA_P3_ATTN_SOFTMAX_FWD_SRC,
    CUDA_P3_CE_EXT_BWD_SRC, CUDA_SM75_ATTN_BWD_SRC,
};
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::{CublasGemmParams, CudaContext};
use crate::TensorView;

const BLOCK_FLASH: u32 = 128;
const MAX_CHUNK_SCORES: usize = 16_777_216;
const TC_BWD_TILE_BYTES_DEFAULT: usize = 32 * 1024 * 1024;
const TC_BWD_TILE_BYTES_LARGE_VRAM: usize = 128 * 1024 * 1024;
const TC_BWD_LARGE_VRAM_THRESHOLD: u64 = 12 * 1024 * 1024 * 1024;

fn attention_query_tile(dtype: DType, ratio: usize, q: usize, k: usize, mask: u32) -> usize {
    if dtype == DType::F16
        && ratio == 1
        && q == k
        && q > 256
        && matches!(mask, 1 | 2 | 7)
        && std::env::var_os("FIRE_CUDA_TILED_ATTN").as_deref() == Some(std::ffi::OsStr::new("1"))
    {
        256
    } else {
        q
    }
}

#[inline]
pub(crate) fn resolve_tc_attn_fwd_enabled(fwd_env: Option<&std::ffi::OsStr>) -> bool {
    fwd_env != Some(std::ffi::OsStr::new("0"))
}

pub(crate) fn build_tc_attn_fwd_options(arch_opt: &str, is_bf16: bool) -> Vec<String> {
    let mut options = Vec::with_capacity(2);
    options.push(arch_opt.to_owned());
    if is_bf16 {
        options.push("-DFIRE_BF16=1".to_owned());
    }
    options
}

#[inline]
pub(crate) fn resolve_tc_attn_bwd_enabled(
    tc_env: Option<&std::ffi::OsStr>,
    fused_env: Option<&std::ffi::OsStr>,
) -> bool {
    match tc_env {
        Some(v) => v != std::ffi::OsStr::new("0"),
        None => fused_env.is_none(),
    }
}

#[inline]
pub(crate) fn resolve_tc_attn_bwd_dtype_ok(
    dtype: DType,
    cc: (i32, i32),
    device_name: &str,
) -> bool {
    let supports_tc_sm75 = cc.0 > 7
        || (cc.0 == 7 && cc.1 >= 5)
        || (cc == (0, 0) && device_name.split_whitespace().any(|word| word == "T4"));
    (dtype == DType::F16 && supports_tc_sm75) || (dtype == DType::BF16 && cc.0 >= 8)
}

#[inline]
pub(crate) fn resolve_tc_attn_bwd_max_tile_bytes(total_mem_bytes: usize) -> usize {
    if (total_mem_bytes as u64) >= TC_BWD_LARGE_VRAM_THRESHOLD {
        TC_BWD_TILE_BYTES_LARGE_VRAM
    } else {
        TC_BWD_TILE_BYTES_DEFAULT
    }
}

pub(crate) fn build_tc_attn_bwd_options(
    arch_opt: &str,
    is_bf16: bool,
    has_tiles: bool,
    reuse: bool,
) -> Vec<&str> {
    let mut options = Vec::with_capacity(4);
    options.push(arch_opt);
    if is_bf16 {
        options.push("-DFIRE_BF16=1");
    }
    if has_tiles {
        options.push("-DFIRE_DQ_TILES=1");
    }
    if reuse && has_tiles {
        options.push("-DFIRE_ATTN_REUSE=1");
    }
    options
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_p3_fwd_chunk_batch(
    batch: usize,
    num_heads: usize,
    num_kv_heads: usize,
    seq_q: usize,
    seq_k: usize,
    head_dim: usize,
    tile: usize,
    use_f32_scores: bool,
    max_chunk_scores: usize,
    op: &str,
) -> FireResult<(usize, usize)> {
    let gqa_ratio = num_heads / num_kv_heads;
    let per_b_scores = num_heads
        .checked_mul(tile)
        .and_then(|n| n.checked_mul(seq_k))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: per_b_scores overflow")))?;
    let mut max_b = (max_chunk_scores / per_b_scores.max(1)).clamp(1, batch);
    if use_f32_scores
        && seq_q == 512
        && seq_k == 512
        && tile == 512
        && head_dim == 128
        && gqa_ratio == 1
    {
        let rows_per_b = num_kv_heads
            .checked_mul(gqa_ratio)
            .and_then(|n| n.checked_mul(tile))
            .unwrap_or(usize::MAX);
        max_b = max_b.min((MAX_GRID_X / rows_per_b.max(1)).max(1));
    }
    Ok((max_b, per_b_scores))
}

fn checked_elem_device_ptr(
    buf: &CudaBufRefP2<'_>,
    offset: usize,
    size: usize,
    op: &str,
) -> FireResult<u64> {
    let delta = checked_elem_bytes(offset, size, op, "offset")?;
    buf.device_ptr()
        .checked_add(checked_u64(delta, op, "offset")?)
        .ok_or_else(|| FireError::InvalidArgument("attention pointer overflow".into()))
}

fn checked_bias_chunk_off(
    has_bias: i32,
    bias_off_sz: usize,
    b_start: usize,
    bias_b_stride: u64,
    op: &str,
) -> FireResult<u64> {
    if has_bias == 0 {
        return Ok(0);
    }
    let base = checked_u64(bias_off_sz, op, "bias_off")?;
    let b_u64 = checked_u64(b_start, op, "b_start")?;
    let delta = b_u64
        .checked_mul(bias_b_stride)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: bias chunk stride overflow")))?;
    base.checked_add(delta)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: bias_b_off overflow")))
}

#[inline]
pub(super) fn resolve_tc_attn_bwd_tile_bytes(
    total_rows: usize,
    seq_q: usize,
    seq_k: usize,
    is_bf16: bool,
    total_mem_bytes: usize,
) -> Option<usize> {
    let max_tile_bytes = resolve_tc_attn_bwd_max_tile_bytes(total_mem_bytes);
    total_rows
        .checked_mul(seq_k)
        .and_then(|x| x.checked_mul(if is_bf16 { 2 } else { 4 }))
        .filter(|&bytes| seq_q <= 512 && bytes <= max_tile_bytes)
}

#[inline]
pub(super) fn is_sm75_bthd_layout(dims: &[usize], st: &[usize]) -> bool {
    let (&[b, h, t, 128], &[s0, s1, s2, 1]) = (dims, st) else {
        return false;
    };
    let Some(row_stride) = h.checked_mul(128) else {
        return false;
    };
    s2 == row_stride && (h == 1 || s1 == 128) && (b == 1 || t.checked_mul(row_stride) == Some(s0))
}

impl CudaContext {
    fn resolve_sm75_input<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRefP2<'a>, usize, bool)> {
        let dims = view.shape.dims();
        let st = view.strides.as_slice();
        let contig = view.is_contiguous();
        let is_bthd = !contig && is_sm75_bthd_layout(dims, st);
        if contig || is_bthd {
            let buf = self.require_cuda_buf_p2(&view, op, label)?;
            validate_strided_bounds_u(buf, view.offset, dims, st, 2, op, label)?;
            return Ok((CudaBufRefP2::Borrowed(buf), view.offset, is_bthd));
        }
        let (r, off) = self.ensure_contig_p2(view, op, label)?;
        Ok((r, off, false))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn resolve_flash_bias<'a>(
        &self,
        bias: Option<TensorView<'a>>,
        target_4d: &Shape,
        op: &str,
    ) -> FireResult<(Option<(CudaBufRefP2<'a>, usize, i32, [u64; 4])>, i32)> {
        let Some(bv) = bias else {
            return Ok((None, 0));
        };
        let b_dt = cuda_nanochat_float_dtype_code(bv.dtype)?;
        let b_buf = self.require_cuda_buf_p2(&bv, op, "bias")?;
        let exp = bv.strides.expand(bv.shape, target_4d)?;
        validate_strided_bounds_u(
            b_buf,
            bv.offset,
            target_4d.dims(),
            exp.as_slice(),
            bv.dtype.byte_size(),
            op,
            "bias",
        )?;
        let st = exp.as_slice();
        let strides_u64 = [
            checked_u64(st[0], op, "bias_b_stride")?,
            checked_u64(st[1], op, "bias_h_stride")?,
            checked_u64(st[2], op, "bias_q_stride")?,
            checked_u64(st[3], op, "bias_k_stride")?,
        ];
        Ok((
            Some((CudaBufRefP2::Borrowed(b_buf), bv.offset, b_dt, strides_u64)),
            1,
        ))
    }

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

    /// Runs atomic-free tiled FlashAttention-2 backward (`prep` + `dkv` + `dq`) natively in
    /// `F32`/`F16`/`BF16` (`head_dim <= 128`, `Noop`/`Causal`/`SlidingWindow`/`BiasTensor`,
    /// `!need_dbias`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_flash_attn_bwd_p2(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_flash_attn_bwd_p2";
        let mut dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        if k.dtype != q.dtype
            || v.dtype != q.dtype
            || grad_out.dtype != q.dtype
            || out.dtype != q.dtype
        {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out/q/k/v/out dtypes must match {}",
                q.dtype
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
        if kd[0] != batch
            || vd != kd
            || kd[3] != head_dim
            || grad_out.shape != q.shape
            || out.shape != q.shape
            || lse.shape.dims() != [batch, num_heads, seq_q]
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible shapes q={}, k={}, v={}, grad_out={}, out={}, lse={}",
                q.shape, k.shape, v.shape, grad_out.shape, out.shape, lse.shape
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

        let (go_ref, go_off_sz) = self.ensure_contig_p2(grad_out, OP, "grad_out")?;
        let (q_ref, q_off_sz) = self.ensure_contig_p2(q, OP, "q")?;
        let (k_ref, k_off_sz) = self.ensure_contig_p2(k, OP, "k")?;
        let (v_ref, v_off_sz) = self.ensure_contig_p2(v, OP, "v")?;
        let (o_ref, o_off_sz) = self.ensure_contig_p2(out, OP, "out")?;
        let (lse_ref, lse_off_sz) = if lse.dtype == DType::F32 {
            self.ensure_contig_p2(lse, OP, "lse")?
        } else {
            (
                CudaBufRefP2::Owned(self.run_cast_dtype(lse, DType::F32)?),
                0,
            )
        };
        let target_4d = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
        let (bias_info, mut has_bias) = self.resolve_flash_bias(bias, &target_4d, OP)?;

        let eb = q.dtype.byte_size();
        let q_bytes = checked_elem_bytes(q.shape.checked_numel()?, eb, OP, "dq")?;
        let k_bytes = checked_elem_bytes(k.shape.checked_numel()?, eb, OP, "dk")?;
        let v_bytes = checked_elem_bytes(v.shape.checked_numel()?, eb, OP, "dv")?;
        let delta_elems = batch
            .checked_mul(num_heads)
            .and_then(|v| v.checked_mul(seq_q))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: delta numel overflow")))?;
        if delta_elems == 0 || seq_k == 0 {
            return Ok((
                self.pool.alloc_zeroed(q_bytes)?,
                self.pool.alloc_zeroed(k_bytes)?,
                self.pool.alloc_zeroed(v_bytes)?,
            ));
        }
        let dq = self.pool.alloc_uninit(q_bytes)?;
        let dk = self.pool.alloc_uninit(k_bytes)?;
        let dv = self.pool.alloc_uninit(v_bytes)?;
        let delta = self
            .pool
            .alloc_uninit(checked_elem_bytes(delta_elems, 4, OP, "delta")?)?;

        let mut go_ptr = go_ref.device_ptr();
        let mut q_ptr = q_ref.device_ptr();
        let mut k_ptr = k_ref.device_ptr();
        let mut v_ptr = v_ref.device_ptr();
        let mut o_ptr = o_ref.device_ptr();
        let mut lse_ptr = lse_ref.device_ptr();
        let mut delta_ptr = delta.device_ptr();
        let (mut bias_ptr, bias_off_sz, mut bias_dt, bias_st) = match &bias_info {
            Some((r, off, dt, st)) => (r.device_ptr(), *off, *dt, *st),
            None => (0u64, 0usize, 0i32, [0u64; 4]),
        };
        let mut dq_ptr = dq.device_ptr();
        let mut dk_ptr = dk.device_ptr();
        let mut dv_ptr = dv.device_ptr();

        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut q_off = checked_u64(q_off_sz, OP, "q_off")?;
        let mut k_off = checked_u64(k_off_sz, OP, "k_off")?;
        let mut v_off = checked_u64(v_off_sz, OP, "v_off")?;
        let mut o_off = checked_u64(o_off_sz, OP, "o_off")?;
        let mut lse_off = checked_u64(lse_off_sz, OP, "lse_off")?;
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

        // Pass 1: delta = dot(dO, O)
        let q_grid = [
            checked_u32(seq_q.div_ceil(4), OP, "q_grid_x")?,
            nh_u32,
            batch_u32,
        ];
        let mut prep_args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut o_ptr),
            arg_ptr(&mut delta_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut o_off),
            arg_ptr(&mut batch_u32),
            arg_ptr(&mut nh_u32),
            arg_ptr(&mut sq_u32),
            arg_ptr(&mut hd_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: Validated pool buffers; `prep_args` matches `fire_cuda_flash_attn_bwd_prep_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_flash_attn_bwd_prep_p2",
                CUDA_P2_FLASH_ATTN_BWD_PREP_SRC,
                &[],
                q_grid,
                [BLOCK_FLASH, 1, 1],
                0,
                &mut prep_args,
            )?;
        }

        // Pass 2: KV-centric atomic-free dK & dV
        let kv_grid = [
            checked_u32(seq_k.div_ceil(4), OP, "kv_grid_x")?,
            nkv_u32,
            batch_u32,
        ];
        let mut dkv_args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut delta_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut dk_ptr),
            arg_ptr(&mut dv_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut lse_off),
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
        // SAFETY: Validated pool buffers; `dkv_args` matches `fire_cuda_flash_attn_bwd_dkv_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_flash_attn_bwd_dkv_p2",
                CUDA_P2_FLASH_ATTN_BWD_DKV_SRC,
                &[],
                kv_grid,
                [BLOCK_FLASH, 1, 1],
                0,
                &mut dkv_args,
            )?;
        }

        // Pass 3: Q-centric atomic-free dQ
        let mut dq_args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut delta_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut dq_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut lse_off),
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
        // SAFETY: Validated pool buffers; `dq_args` matches `fire_cuda_flash_attn_bwd_dq_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_flash_attn_bwd_dq_p2",
                CUDA_P2_FLASH_ATTN_BWD_DQ_SRC,
                &[],
                q_grid,
                [BLOCK_FLASH, 1, 1],
                0,
                &mut dq_args,
            )?;
        }

        Ok((dq, dk, dv))
    }

    // 5. Wave 3 (`P3`) cuBLAS Tensor-Core Attention, Half2 Embedding Bwd, & Async CE Bwd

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
    pub(super) fn try_run_tc_attn_fwd_sm75_for_test(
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

    /// Runs `cuBLAS`-backed attention backward (`!need_dbias`) recomputing `S = scale * (Q @ K^T)`
    /// from saved `(O, LSE)` via either the Tensor-Core `sm_75+` FP16 / `sm_80+` BF16 backward
    /// kernel or 5 `StridedBatched` cuBLAS GEMMs + 1 fused single-pass softmax-bwd kernel (`dO·O`
    /// delta + `P` and unscaled `dS`, with `scale` folded into `cuBLAS` `alpha`).
    ///
    /// For `DType::F16` and `DType::BF16`, `S`, `dP`, and `dS` stay in `F32` (mixed-precision
    /// Tensor-Core `Q@K^T` and `dO@V^T`, Tensor-Core `P^T@dO`, and `F32` `dS@K`/`dS^T@Q`) so
    /// small gradients never underflow to zero and large scores never overflow. As with PyTorch
    /// `math` SDPA, dense `cuBLAS` GEMMs follow IEEE-754 `0.0 * Inf = NaN` if masked `K`/`V`
    /// inputs are non-finite.
    #[allow(clippy::too_many_arguments)]
    pub fn run_cublas_flash_attn_bwd_p3(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer)> {
        self.run_cublas_flash_attn_bwd_p3_chunked(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            bias,
            score_mod_code,
            scale,
            window_size,
            MAX_CHUNK_SCORES,
        )
    }

    /// Launches the SRAM Tensor-Core flash attention backward kernels (`fire_attention_sm75_bwd`)
    /// without cuBLAS or an `O(T^2)` score matrix when eligible, returning `Ok(None)` otherwise.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_run_tc_attn_bwd_sm75(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer, CudaBuffer)>> {
        self.try_run_tc_attn_bwd_sm75_impl(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            bias,
            score_mod_code,
            scale,
            window_size,
            true,
        )
    }

    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_run_tc_attn_bwd_sm75_for_test(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer, CudaBuffer)>> {
        self.try_run_tc_attn_bwd_sm75_impl(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            bias,
            score_mod_code,
            scale,
            window_size,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_run_tc_attn_bwd_sm75_impl(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
        require_live: bool,
    ) -> FireResult<Option<(CudaBuffer, CudaBuffer, CudaBuffer)>> {
        const OP: &str = "CudaContext::try_run_tc_attn_bwd_sm75";
        if !matches!(q.dtype, DType::F16 | DType::BF16)
            || k.dtype != q.dtype
            || v.dtype != q.dtype
            || grad_out.dtype != q.dtype
            || out.dtype != q.dtype
            || !matches!(score_mod_code, 0 | 1 | 2 | 7)
            || (require_live && !self.handle.driver.is_live_library())
            || !resolve_tc_attn_bwd_dtype_ok(q.dtype, self.compute_capability(), self.device_name())
            || !resolve_tc_attn_bwd_enabled(
                std::env::var_os("FIRE_CUDA_TC_ATTN_BWD").as_deref(),
                std::env::var_os("FIRE_CUDA_FUSED_ATTN_BWD").as_deref(),
            )
        {
            return Ok(None);
        }
        let (qd, kd, vd) = (q.shape.dims(), k.shape.dims(), v.shape.dims());
        if qd.len() != 4 || kd.len() != 4 || vd.len() != 4 {
            return Ok(None);
        }
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        let Some(batch_count) = batch.checked_mul(num_kv_heads) else {
            return Ok(None);
        };
        if batch == 0
            || kd[0] != batch
            || kd[3] != head_dim
            || vd != kd
            || grad_out.shape != q.shape
            || out.shape != q.shape
            || lse.shape.dims() != [batch, num_heads, seq_q]
            || num_heads != num_kv_heads
            || num_kv_heads == 0
            || head_dim != 128
            || seq_q != seq_k
            || seq_q < 32
            || !seq_q.is_multiple_of(32)
            || seq_q > 32768
            || batch_count > 65535
        {
            return Ok(None);
        }
        if let Some(bv) = bias {
            if !matches!(bv.dtype, DType::F32 | DType::F16 | DType::BF16) || bv.shape.rank() > 4 {
                return Ok(None);
            }
        }
        let (go_ref, go_off_sz, go_bthd) = self.resolve_sm75_input(grad_out, OP, "grad_out")?;
        let (q_ref, q_off_sz, q_bthd) = self.resolve_sm75_input(q, OP, "q")?;
        let (k_ref, k_off_sz, k_bthd) = self.resolve_sm75_input(k, OP, "k")?;
        let (v_ref, v_off_sz, v_bthd) = self.resolve_sm75_input(v, OP, "v")?;
        let (o_ref, o_off_sz, o_bthd) = self.resolve_sm75_input(out, OP, "out")?;
        let (lse_ref, lse_off_sz) = if lse.dtype == DType::F32 {
            self.ensure_contig_p2(lse, OP, "lse")?
        } else {
            (
                CudaBufRefP2::Owned(self.run_cast_dtype(lse, DType::F32)?),
                0,
            )
        };
        let target_4d = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
        let (bias_info, _) = self.resolve_flash_bias(bias, &target_4d, OP)?;
        let n = q.shape.checked_numel()?;
        let q_bytes = checked_elem_bytes(n, 2, OP, "dq")?;
        let k_bytes = checked_elem_bytes(k.shape.checked_numel()?, 2, OP, "dk")?;
        let v_bytes = checked_elem_bytes(v.shape.checked_numel()?, 2, OP, "dv")?;
        let total_rows = batch_count
            .checked_mul(seq_q)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: total_rows overflow")))?;
        let is_bf16 = q.dtype == DType::BF16;
        let mut dq = self.pool.alloc_uninit(q_bytes)?;
        let tile_bytes = resolve_tc_attn_bwd_tile_bytes(
            total_rows,
            seq_q,
            seq_k,
            is_bf16,
            self.total_mem_bytes(),
        );
        let workspace = match tile_bytes {
            Some(bytes) => self.pool.alloc_uninit(bytes)?,
            None => self
                .pool
                .alloc_zeroed(checked_elem_bytes(n, 4, OP, "dq_sum")?)?,
        };
        let reuse = tile_bytes.is_some()
            && std::env::var_os("FIRE_CUDA_ATTN_REUSE").as_deref()
                != Some(std::ffi::OsStr::new("0"));
        let arch_opt = self.nvrtc_compute_arch_flag(if is_bf16 { (8, 0) } else { (7, 5) });
        let options =
            build_tc_attn_bwd_options(arch_opt.as_str(), is_bf16, tile_bytes.is_some(), reuse);
        let dk = self.pool.alloc_uninit(k_bytes)?;
        let dv = self.pool.alloc_uninit(v_bytes)?;
        let mut qp = checked_elem_device_ptr(&q_ref, q_off_sz, 2, OP)?;
        let mut kp = checked_elem_device_ptr(&k_ref, k_off_sz, 2, OP)?;
        let mut vp = checked_elem_device_ptr(&v_ref, v_off_sz, 2, OP)?;
        let mut gp = checked_elem_device_ptr(&go_ref, go_off_sz, 2, OP)?;
        let mut op = checked_elem_device_ptr(&o_ref, o_off_sz, 2, OP)?;
        let mut heads = num_heads as u32;
        let mut length = seq_q as i32;
        let mut bthd_mask: u32 = u32::from(q_bthd)
            | (u32::from(k_bthd) << 1)
            | (u32::from(v_bthd) << 2)
            | (u32::from(go_bthd) << 3)
            | (u32::from(o_bthd) << 4);
        if reuse {
            let mut delta = dq.device_ptr();
            let mut delta_args = [
                arg_ptr(&mut gp),
                arg_ptr(&mut op),
                arg_ptr(&mut delta),
                arg_ptr(&mut heads),
                arg_ptr(&mut length),
                arg_ptr(&mut bthd_mask),
            ];
            // SAFETY: T is divisible by 32. Each CTA covers 32 complete rows of the BHTD/BTHD views.
            unsafe {
                self.launch_cached_kernel(
                    "fire_attention_sm75_delta",
                    CUDA_SM75_ATTN_BWD_SRC,
                    &options,
                    [(seq_q / 32) as u32, batch_count as u32, 1],
                    [256, 1, 1],
                    0,
                    &mut delta_args,
                )?;
            }
            op = delta;
        }
        let mut lp = checked_elem_device_ptr(&lse_ref, lse_off_sz, 4, OP)?;
        let (mut bp, mut dt, [mut sb, mut sh, mut sq, mut sk]) = match &bias_info {
            Some((buf, off, dt, st)) => (
                checked_elem_device_ptr(buf, *off, if *dt == 0 { 4 } else { 2 }, OP)?,
                *dt,
                *st,
            ),
            None => (0u64, 0i32, [0u64; 4]),
        };
        let mut dqp = workspace.device_ptr();
        let mut dkp = dk.device_ptr();
        let mut dvp = dv.device_ptr();
        let mut scale_arg = scale;
        let mut mask = score_mod_code;
        let mut window = checked_u32(window_size, OP, "window")?;
        let mut args = [
            arg_ptr(&mut qp),
            arg_ptr(&mut kp),
            arg_ptr(&mut vp),
            arg_ptr(&mut gp),
            arg_ptr(&mut op),
            arg_ptr(&mut lp),
            arg_ptr(&mut bp),
            arg_ptr(&mut dqp),
            arg_ptr(&mut dkp),
            arg_ptr(&mut dvp),
            arg_ptr(&mut heads),
            arg_ptr(&mut length),
            arg_ptr(&mut scale_arg),
            arg_ptr(&mut mask),
            arg_ptr(&mut window),
            arg_ptr(&mut dt),
            arg_ptr(&mut sb),
            arg_ptr(&mut sh),
            arg_ptr(&mut sq),
            arg_ptr(&mut sk),
            arg_ptr(&mut bthd_mask),
        ];
        // SAFETY: one CTA per complete tile and head with disjoint dK/dV writes and either unique dS tiles or atomic dQ updates.
        unsafe {
            self.launch_cached_kernel(
                "fire_attention_sm75_bwd",
                CUDA_SM75_ATTN_BWD_SRC,
                &options,
                [(seq_q / 32) as u32, batch_count as u32, 1],
                [256, 1, 1],
                0,
                &mut args,
            )?;
        }
        if tile_bytes.is_some() {
            let mut output = dq.device_ptr();
            let mut dq_args = [
                arg_ptr(&mut dqp),
                arg_ptr(&mut kp),
                arg_ptr(&mut output),
                arg_ptr(&mut length),
                arg_ptr(&mut scale_arg),
                arg_ptr(&mut mask),
                arg_ptr(&mut window),
                arg_ptr(&mut heads),
                arg_ptr(&mut bthd_mask),
            ];
            // SAFETY: the same stream produced each unmasked tile in workspace; each CTA writes 32 distinct dQ rows.
            unsafe {
                self.launch_cached_kernel(
                    "fire_attention_sm75_dq",
                    CUDA_SM75_ATTN_BWD_SRC,
                    &options,
                    [(seq_q / 32) as u32, batch_count as u32, 1],
                    [256, 1, 1],
                    0,
                    &mut dq_args,
                )?;
            }
        } else {
            self.launch_cast_strided_p2(
                &workspace,
                &mut dq,
                0,
                &[n],
                &[1],
                true,
                DType::F32,
                q.dtype,
            )?;
        }
        Ok(Some((dq, dk, dv)))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_cublas_flash_attn_bwd_p3_chunked(
        &self,
        grad_out: TensorView<'_>,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        out: TensorView<'_>,
        lse: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        score_mod_code: u32,
        scale: f32,
        window_size: usize,
        max_chunk_scores: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_cublas_flash_attn_bwd_p3";
        let mut q_dtype_code = cuda_nanochat_float_dtype_code(q.dtype)?;
        if k.dtype != q.dtype
            || v.dtype != q.dtype
            || grad_out.dtype != q.dtype
            || out.dtype != q.dtype
        {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: grad_out/q/k/v/out dtypes must match {}",
                q.dtype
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
        if kd[0] != batch
            || vd != kd
            || kd[3] != head_dim
            || grad_out.shape != q.shape
            || out.shape != q.shape
            || lse.shape.dims() != [batch, num_heads, seq_q]
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible shapes q={}, k={}, v={}, grad_out={}, out={}, lse={}",
                q.shape, k.shape, v.shape, grad_out.shape, out.shape, lse.shape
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

        if let Some(tc_res) = self.try_run_tc_attn_bwd_sm75(
            grad_out,
            q,
            k,
            v,
            out,
            lse,
            bias,
            score_mod_code,
            scale,
            window_size,
        )? {
            return Ok(tc_res);
        }

        let (go_ref, go_off_sz) = self.ensure_contig_p2(grad_out, OP, "grad_out")?;
        let (q_ref, q_off_sz) = self.ensure_contig_p2(q, OP, "q")?;
        let (k_ref, k_off_sz) = self.ensure_contig_p2(k, OP, "k")?;
        let (v_ref, v_off_sz) = self.ensure_contig_p2(v, OP, "v")?;
        let (o_ref, o_off_sz) = self.ensure_contig_p2(out, OP, "out")?;
        let (lse_ref, lse_off_sz) = if lse.dtype == DType::F32 {
            self.ensure_contig_p2(lse, OP, "lse")?
        } else {
            (
                CudaBufRefP2::Owned(self.run_cast_dtype(lse, DType::F32)?),
                0,
            )
        };
        let target_4d = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
        let (bias_info, mut has_bias) = self.resolve_flash_bias(bias, &target_4d, OP)?;

        let eb = q.dtype.byte_size();
        let q_bytes = checked_elem_bytes(q.shape.checked_numel()?, eb, OP, "dq")?;
        let k_bytes = checked_elem_bytes(k.shape.checked_numel()?, eb, OP, "dk")?;
        let v_bytes = checked_elem_bytes(v.shape.checked_numel()?, eb, OP, "dv")?;
        let total_rows = batch
            .checked_mul(num_heads)
            .and_then(|x| x.checked_mul(seq_q))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: total_rows overflow")))?;
        if total_rows == 0 || seq_k == 0 {
            return Ok((
                self.pool.alloc_zeroed(q_bytes)?,
                self.pool.alloc_zeroed(k_bytes)?,
                self.pool.alloc_zeroed(v_bytes)?,
            ));
        }

        let gqa_ratio = num_heads / num_kv_heads;

        let full_m_grp = gqa_ratio
            .checked_mul(seq_q)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m_grp overflow")))?;
        let tile = attention_query_tile(q.dtype, gqa_ratio, seq_q, seq_k, score_mod_code);
        let per_b_scores = num_heads
            .checked_mul(tile)
            .and_then(|n| n.checked_mul(seq_k))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: per_b_scores overflow")))?;
        let max_b = (max_chunk_scores / per_b_scores.max(1)).clamp(1, batch);
        let scores_numel = max_b
            .checked_mul(per_b_scores)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: scores numel overflow")))?;
        let use_f32_scores = matches!(q.dtype, DType::F16 | DType::BF16);
        let scores_dtype = if use_f32_scores { DType::F32 } else { q.dtype };
        let mut scores_dtype_code = cuda_nanochat_float_dtype_code(scores_dtype)?;
        let scores_bytes =
            checked_elem_bytes(scores_numel, scores_dtype.byte_size(), OP, "scores")?;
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

        let mut s_buf = self.pool.alloc_uninit(scores_bytes)?;
        let mut dp_buf = self.pool.alloc_uninit(scores_bytes)?;
        // Reinterpret each dP row in place after the softmax adjoint reads it.
        // cuBLAS pitches are in P elements, so FP16/BF16 rows have twice the pitch.
        let pitch = scores_dtype.byte_size() / eb;
        let tiled = tile < seq_q;
        let chunked = max_b < batch;
        let q_numel = q.shape.checked_numel()?;
        let k_numel = k.shape.checked_numel()?;
        // Keep dS and reductions in FP32 for FP16/BF16 inputs, including across blocks.
        let fuse_qk = use_f32_scores
            && !tiled
            && !chunked
            && gqa_ratio == 1
            && seq_q == seq_k
            && std::env::var_os("FIRE_CUDA_FUSED_ATTN_BWD").as_deref()
                == Some(std::ffi::OsStr::new("1"));
        let (q_mat, k_mat, q_off, k_off) = if fuse_qk {
            let bytes = checked_elem_bytes(q_numel, 4, OP, "packed Q/K")?;
            (
                CudaBufRefP2::Owned(self.pool.alloc_uninit(bytes)?),
                CudaBufRefP2::Owned(self.pool.alloc_uninit(bytes)?),
                0,
                0,
            )
        } else if use_f32_scores {
            let cast = |buf: &CudaBuffer, off, n| {
                self.cast_buffer_slice_on_device(buf, off, n, q.dtype, DType::F32)
                    .map(CudaBufRefP2::Owned)
            };
            (
                cast(q_ref.as_buf(), q_off_sz, q_numel)?,
                cast(k_ref.as_buf(), k_off_sz, k_numel)?,
                0,
                0,
            )
        } else {
            (
                CudaBufRefP2::Borrowed(q_ref.as_buf()),
                CudaBufRefP2::Borrowed(k_ref.as_buf()),
                q_off_sz,
                k_off_sz,
            )
        };
        let mut dq = self.pool.alloc_uninit(checked_elem_bytes(
            q_numel,
            scores_dtype.byte_size(),
            OP,
            "dq",
        )?)?;
        // For a single unchunked 16-bit block the cast of K can be overwritten after dQ.
        let mut dk = if use_f32_scores && !tiled && !chunked {
            None
        } else {
            Some(self.pool.alloc_uninit(checked_elem_bytes(
                k_numel,
                scores_dtype.byte_size(),
                OP,
                "dk",
            )?)?)
        };
        let mut k_mat = Some(k_mat);
        let dv_dtype = if tiled { DType::F32 } else { q.dtype };
        let mut dv =
            self.pool
                .alloc_uninit(checked_elem_bytes(k_numel, dv_dtype.byte_size(), OP, "dv")?)?;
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
            let lse_chunk_off = b_start
                .checked_mul(lse_batch_elems)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse chunk overflow")))?;
            let go_b_off = go_off_sz
                .checked_add(q_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: go_b_off overflow")))?;
            let q_b_off = q_off_sz
                .checked_add(q_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q_b_off overflow")))?;
            let k_b_off = k_off_sz
                .checked_add(kv_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: k_b_off overflow")))?;
            let v_b_off = v_off_sz
                .checked_add(kv_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: v_b_off overflow")))?;
            let o_b_off = o_off_sz
                .checked_add(q_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: o_b_off overflow")))?;
            let lse_b_off = lse_off_sz
                .checked_add(lse_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse_b_off overflow")))?;
            let q_mat_b_off = q_off
                .checked_add(q_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q_mat_b_off overflow")))?;
            let k_mat_b_off = k_off
                .checked_add(kv_chunk_off)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: k_mat_b_off overflow")))?;
            let dq_b_off = q_chunk_off;
            let dk_b_off = kv_chunk_off;
            let dv_b_off = kv_chunk_off;
            let bias_b_off =
                checked_bias_chunk_off(has_bias, bias_off_sz, b_start, bias_st[0], OP)?;

            // Start at the last query block so the first GEMMs cover every key.
            // Earlier causal blocks need only the prefix ending at their last query.
            for start in (0..seq_q).step_by(tile).rev() {
                let q_rows = tile.min(seq_q - start);
                let m_grp = gqa_ratio * q_rows;
                let tile_seq_k = if tiled && matches!(score_mod_code, 1 | 2) {
                    start + q_rows
                } else {
                    seq_k
                };
                let s_stride = i64::try_from(m_grp * tile_seq_k).map_err(|_| {
                    FireError::InvalidArgument(format!("{OP}: score stride overflow"))
                })?;
                let q_base = start * head_dim;
                let beta = if start + q_rows == seq_q { 0.0 } else { 1.0 };
                let p_lda = tile_seq_k.checked_mul(pitch).ok_or_else(|| {
                    FireError::InvalidArgument(format!("{OP}: P row pitch overflow"))
                })?;
                let p_stride = s_stride.checked_mul(pitch as i64).ok_or_else(|| {
                    FireError::InvalidArgument(format!("{OP}: P batch pitch overflow"))
                })?;
                let q_a_off = q_b_off
                    .checked_add(q_base)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: q_a_off overflow")))?;
                let go_a_off = go_b_off.checked_add(q_base).ok_or_else(|| {
                    FireError::InvalidArgument(format!("{OP}: go_a_off overflow"))
                })?;
                let dq_c_off = dq_b_off.checked_add(q_base).ok_or_else(|| {
                    FireError::InvalidArgument(format!("{OP}: dq_c_off overflow"))
                })?;
                let q_mat_off = q_mat_b_off.checked_add(q_base).ok_or_else(|| {
                    FireError::InvalidArgument(format!("{OP}: q_mat_off overflow"))
                })?;

                // 1. S = scale * (Q_grp @ K^T) (F16/BF16 inputs -> F32 scores)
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

                // 2. dP = dO_grp @ V^T (F16/BF16 inputs -> F32 dP)
                self.cublas_gemm_row_major_mixed_c(
                    go_ref.as_buf(),
                    v_ref.as_buf(),
                    &mut dp_buf,
                    CublasGemmParams {
                        batch_count: cur_bc,
                        m: m_grp,
                        n: tile_seq_k,
                        k: head_dim,
                        a_offset: go_a_off,
                        b_offset: v_b_off,
                        c_offset: 0,
                        trans_a: false,
                        trans_b: true,
                        lda: head_dim,
                        ldb: head_dim,
                        ldc: tile_seq_k,
                        stride_a: q_stride,
                        stride_b: k_stride,
                        stride_c: s_stride,
                        alpha: 1.0,
                        beta: 0.0,
                        dtype: q.dtype,
                    },
                    scores_dtype,
                )?;

                // 3. Fused single-pass softmax backward: delta = dot(dO, O), P (q.dtype), dS (scores_dtype)
                let mut go_ptr = go_ref.device_ptr();
                let mut o_ptr = o_ref.device_ptr();
                let mut lse_ptr = lse_ref.device_ptr();
                let mut bias_ptr = bias_ptr_base;
                let mut bias_dt = bias_dt_val;
                let mut s_ptr = s_buf.device_ptr();
                let mut dp_ptr = dp_buf.device_ptr();
                let mut p_ptr = dp_ptr;
                let mut go_off = checked_u64(go_b_off, OP, "go_off")?;
                let mut o_off = checked_u64(o_b_off, OP, "o_off")?;
                let mut lse_off = checked_u64(lse_b_off, OP, "lse_off")?;
                let mut bias_off = bias_b_off;
                let mut batch_u32 = checked_u32(cur_b, OP, "batch")?;
                let mut nh_u32 = checked_u32(num_heads, OP, "num_heads")?;
                let mut sq_u32 = checked_u32(q_rows, OP, "q_rows")?;
                let mut start_u32 = checked_u32(start, OP, "query_start")?;
                let mut full_u32 = checked_u32(seq_q, OP, "seq_q")?;
                let mut sk_u32 = checked_u32(tile_seq_k, OP, "seq_k")?;
                let mut hd_u32 = checked_u32(head_dim, OP, "head_dim")?;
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
                let mut q_src = q_ref.device_ptr();
                let mut k_src = k_ref.device_ptr();
                let mut q_dst = if fuse_qk { q_mat.device_ptr() } else { 0 };
                let mut k_dst = if fuse_qk {
                    k_mat.as_ref().expect("K live before dQ").device_ptr()
                } else {
                    0
                };
                let mut q_src_off = checked_u64(q_b_off, OP, "q_src_off")?;
                let mut k_src_off = checked_u64(k_b_off, OP, "k_src_off")?;
                let mut bwd_args = [
                    arg_ptr(&mut go_ptr),
                    arg_ptr(&mut o_ptr),
                    arg_ptr(&mut lse_ptr),
                    arg_ptr(&mut bias_ptr),
                    arg_ptr(&mut s_ptr),
                    arg_ptr(&mut dp_ptr),
                    arg_ptr(&mut p_ptr),
                    arg_ptr(&mut go_off),
                    arg_ptr(&mut o_off),
                    arg_ptr(&mut lse_off),
                    arg_ptr(&mut bias_off),
                    arg_ptr(&mut batch_u32),
                    arg_ptr(&mut nh_u32),
                    arg_ptr(&mut sq_u32),
                    arg_ptr(&mut sk_u32),
                    arg_ptr(&mut hd_u32),
                    arg_ptr(&mut sm_u32),
                    arg_ptr(&mut win_u32),
                    arg_ptr(&mut has_bias),
                    arg_ptr(&mut q_dtype_code),
                    arg_ptr(&mut scores_dtype_code),
                    arg_ptr(&mut bias_dt),
                    arg_ptr(&mut bb_st),
                    arg_ptr(&mut bh_st),
                    arg_ptr(&mut bq_st),
                    arg_ptr(&mut bk_st),
                    arg_ptr(&mut start_u32),
                    arg_ptr(&mut full_u32),
                    arg_ptr(&mut q_src),
                    arg_ptr(&mut k_src),
                    arg_ptr(&mut q_dst),
                    arg_ptr(&mut k_dst),
                    arg_ptr(&mut q_src_off),
                    arg_ptr(&mut k_src_off),
                ];
                // SAFETY: Validated pool buffers; `bwd_args` matches `fire_cuda_attn_softmax_bwd_p3`.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_attn_softmax_bwd_p3",
                        CUDA_P3_ATTN_SOFTMAX_BWD_SRC,
                        &[],
                        grid,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut bwd_args,
                    )?;
                }

                // 4. dV = P_grp^T @ dO_grp (automatically sums across GQA query heads!)
                self.cublas_gemm_row_major_mixed_c(
                    &dp_buf,
                    go_ref.as_buf(),
                    &mut dv,
                    CublasGemmParams {
                        batch_count: cur_bc,
                        m: tile_seq_k,
                        n: head_dim,
                        k: m_grp,
                        a_offset: 0,
                        b_offset: go_a_off,
                        c_offset: dv_b_off,
                        trans_a: true,
                        trans_b: false,
                        lda: p_lda,
                        ldb: head_dim,
                        ldc: head_dim,
                        stride_a: p_stride,
                        stride_b: q_stride,
                        stride_c: k_stride,
                        alpha: 1.0,
                        beta,
                        dtype: q.dtype,
                    },
                    dv_dtype,
                )?;

                // 5 & 6. dQ is disjoint per tile. dK and dV accumulate overlapping prefixes.
                self.cublas_gemm_row_major(
                    &s_buf,
                    k_mat
                        .as_ref()
                        .expect("K is live through the last dQ")
                        .as_buf(),
                    &mut dq,
                    CublasGemmParams {
                        batch_count: cur_bc,
                        m: m_grp,
                        n: head_dim,
                        k: tile_seq_k,
                        a_offset: 0,
                        b_offset: k_mat_b_off,
                        c_offset: dq_c_off,
                        trans_a: false,
                        trans_b: false,
                        lda: tile_seq_k,
                        ldb: head_dim,
                        ldc: head_dim,
                        stride_a: s_stride,
                        stride_b: k_stride,
                        stride_c: q_stride,
                        alpha: scale,
                        beta: 0.0,
                        dtype: scores_dtype,
                    },
                )?;
                let dk_buf = dk.get_or_insert_with(|| match k_mat.take() {
                    Some(CudaBufRefP2::Owned(buf)) => buf,
                    _ => unreachable!("only a single unchunked 16-bit block reuses cast K"),
                });
                self.cublas_gemm_row_major(
                    &s_buf,
                    q_mat.as_buf(),
                    dk_buf,
                    CublasGemmParams {
                        batch_count: cur_bc,
                        m: tile_seq_k,
                        n: head_dim,
                        k: m_grp,
                        a_offset: 0,
                        b_offset: q_mat_off,
                        c_offset: dk_b_off,
                        trans_a: true,
                        trans_b: false,
                        lda: tile_seq_k,
                        ldb: head_dim,
                        ldc: head_dim,
                        stride_a: s_stride,
                        stride_b: q_stride,
                        stride_c: k_stride,
                        alpha: scale,
                        beta,
                        dtype: scores_dtype,
                    },
                )?;
            }
        }
        drop((s_buf, dp_buf, q_mat, k_mat));
        let mut dk = dk.expect("non-empty attention has at least one block");
        if use_f32_scores {
            let cast_out = |buf: &CudaBuffer, n| {
                self.cast_buffer_slice_on_device(buf, 0, n, DType::F32, q.dtype)
            };
            dq = cast_out(&dq, q_numel)?;
            dk = cast_out(&dk, k_numel)?;
            if tiled {
                dv = cast_out(&dv, k_numel)?;
            }
        }
        Ok((dq, dk, dv))
    }

    /// Launches asynchronous warp-shuffle extended cross-entropy backward reading `*valid_count_ptr`
    /// directly on device with zero host readback syncs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_ce_ext_bwd_p3(
        &self,
        grad_out: &CudaBuffer,
        go_off_sz: usize,
        logits: &CudaBuffer,
        l_off_sz: usize,
        targets: &CudaBuffer,
        t_off_sz: usize,
        valid_count_buf: Option<&CudaBuffer>,
        grad_logits: &mut CudaBuffer,
        rows: usize,
        vocab: usize,
        ignore_index: i64,
        label_smoothing: f32,
        ext_scale: f32,
        red_mode: u32,
        idx_is_i64: i32,
        dtype_code: i32,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_ce_ext_bwd_p3";
        let grid = [checked_u32(rows.clamp(1, MAX_GRID_X), OP, "grid_x")?, 1, 1];
        let mut go_ptr = grad_out.device_ptr();
        let mut l_ptr = logits.device_ptr();
        let mut t_ptr = targets.device_ptr();
        let mut vc_ptr = valid_count_buf.map_or(0u64, CudaBuffer::device_ptr);
        let mut gl_ptr = grad_logits.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut l_off = checked_u64(l_off_sz, OP, "l_off")?;
        let mut t_off = checked_u64(t_off_sz, OP, "t_off")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut vocab_u64 = checked_u64(vocab, OP, "vocab")?;
        let mut ign = ignore_index;
        let mut smooth = label_smoothing;
        let mut scale = ext_scale;
        let mut rmode = red_mode;
        let mut is_i64 = idx_is_i64;
        let mut dt_code = dtype_code;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut l_ptr),
            arg_ptr(&mut t_ptr),
            arg_ptr(&mut vc_ptr),
            arg_ptr(&mut gl_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut l_off),
            arg_ptr(&mut t_off),
            arg_ptr(&mut rows_u64),
            arg_ptr(&mut vocab_u64),
            arg_ptr(&mut ign),
            arg_ptr(&mut smooth),
            arg_ptr(&mut scale),
            arg_ptr(&mut rmode),
            arg_ptr(&mut is_i64),
            arg_ptr(&mut dt_code),
        ];
        // SAFETY: Validated pool buffers; `args` matches `fire_cuda_ce_ext_bwd_p3`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_ce_ext_bwd_p3",
                CUDA_P3_CE_EXT_BWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;

    use super::{build_tc_attn_bwd_options, is_sm75_bthd_layout, resolve_tc_attn_bwd_enabled};

    #[test]
    fn build_tc_attn_bwd_options_gates_reuse_on_tiles() {
        assert_eq!(
            build_tc_attn_bwd_options("--gpu-architecture=compute_80", true, false, true),
            vec!["--gpu-architecture=compute_80", "-DFIRE_BF16=1"]
        );
    }

    #[test]
    fn resolve_tc_attn_bwd_enabled_defaults_on_unless_overridden() {
        assert!(resolve_tc_attn_bwd_enabled(None, None));
        assert!(resolve_tc_attn_bwd_enabled(
            Some(OsStr::new("1")),
            Some(OsStr::new("0"))
        ));
        assert!(!resolve_tc_attn_bwd_enabled(Some(OsStr::new("0")), None));
        assert!(!resolve_tc_attn_bwd_enabled(None, Some(OsStr::new("0"))));
        assert!(!resolve_tc_attn_bwd_enabled(None, Some(OsStr::new("1"))));
    }

    #[test]
    fn sm75_bthd_layout_matches_transposed_views_only() {
        assert!(is_sm75_bthd_layout(
            &[2, 6, 512, 128],
            &[512 * 6 * 128, 128, 6 * 128, 1]
        ));
        assert!(is_sm75_bthd_layout(
            &[1, 6, 512, 128],
            &[0, 128, 6 * 128, 1]
        ));
        assert!(!is_sm75_bthd_layout(
            &[2, 6, 512, 128],
            &[512 * 6 * 128, 512 * 128, 128, 1]
        ));
        assert!(!is_sm75_bthd_layout(
            &[2, 6, 512, 128],
            &[3 * 512 * 6 * 128, 128, 3 * 6 * 128, 1]
        ));
        assert!(!is_sm75_bthd_layout(
            &[2, 6, 512, 64],
            &[512 * 6 * 64, 64, 6 * 64, 1]
        ));
    }
}
