//! FlashAttention-2 tiled CUDA launchers, cuBLAS-backed FlashAttention forward/backward
//! (including SM75 attention backward), and fused extended cross-entropy backward.

mod bwd_dispatch;
mod fwd_dispatch;

use fire_types::{DType, FireError, FireResult, Shape};

use super::strided_compare::validate_strided_bounds_u;
use super::{checked_elem_bytes, checked_u64, CudaBufRef as CudaBufRefP2, MAX_GRID_X};
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::CudaContext;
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
