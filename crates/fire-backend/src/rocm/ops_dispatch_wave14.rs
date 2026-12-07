//! Wave 14 AMD ROCm runtime dispatch methods on [`crate::rocm::RocmContext`] for all 12 new
//! standalone HIPRTC kernels (`68 -> 80`):
//! - FlexAttention (`run_flex_attention_fwd_rocm`, `run_flex_attention_bwd_rocm`)
//! - Memory-format permutation (`run_channels_last_permute_rocm` for 4D & 5D across all 17 dtypes)
//! - Strided view scatter (`run_as_strided_scatter_rocm` for arbitrary rank <= 8)
//! - Temporal-batch-channel convolution (`run_conv_tbc_fwd_rocm`, `run_conv_tbc_bwd_rocm`)
//! - 2D & 3D fractional max pooling (`run_fractional_max_pool2d_fwd_rocm`,
//!   `run_fractional_max_pool2d_bwd_rocm`, `run_fractional_max_pool3d_fwd_rocm`,
//!   `run_fractional_max_pool3d_bwd_rocm`)
//! - Sparse BSR SpMM & CSR SDDMM (`run_bsr_spmm_rocm`, `run_sampled_addmm_csr_rocm`)
//! - Unified RReLU & Threshold (`run_threshold_fwd_rocm`, `run_threshold_bwd_rocm`,
//!   `run_rrelu_fwd_rocm`, `run_rrelu_bwd_rocm`).
//!
//! All launchers route through [`crate::rocm::RocmContext::launch_cached_kernel`], honoring the
//! thread-local active ROCm stream (`async_rt::current_rocm_stream`) and skipping host/stream
//! synchronization whenever HIP Graph capture is active on that stream.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::rocm::async_rt::{current_rocm_stream, is_rocm_capture_active};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels_wave14::{
    RocmFlexScoreMod, RocmRreluThresholdMode, HIP_WAVE14_AS_STRIDED_SCATTER_SRC,
    HIP_WAVE14_BSR_SPMM_F32_SRC, HIP_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
    HIP_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC, HIP_WAVE14_CONV_TBC_BWD_F32_SRC,
    HIP_WAVE14_CONV_TBC_FWD_F32_SRC, HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
    HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC, HIP_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
    HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC, HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
    HIP_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::{StorageBuffer, TensorView};

const BLOCK_1D: u32 = 256;
const BLOCK_ATTN: u32 = 128;

/// Configuration parameters for [`crate::rocm::RocmContext::run_flex_attention_fwd_rocm`]
/// and [`crate::rocm::RocmContext::run_flex_attention_bwd_rocm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlexAttentionRocmParams {
    /// Score modification mode (`0..=7`).
    pub score_mod: RocmFlexScoreMod,
    /// Optional explicit QK scale (`None` defaults to `1.0 / sqrt(head_dim)`).
    pub scale: Option<f32>,
    /// Sliding-window size for [`RocmFlexScoreMod::SlidingWindow`] (`0` disables window bound).
    pub window_size: usize,
    /// Logit softcapping value for [`RocmFlexScoreMod::Softcap`] / [`RocmFlexScoreMod::CausalSoftcap`].
    pub softcap: f32,
    /// Bidirectional prefix length for [`RocmFlexScoreMod::PrefixLm`].
    pub prefix_len: usize,
    /// Query block size for optional `block_mask` (`0` auto-derives `seq_q.div_ceil(num_q_blocks)`).
    pub block_size_q: usize,
    /// Key/value block size for optional `block_mask` (`0` auto-derives `seq_k.div_ceil(num_k_blocks)`).
    pub block_size_k: usize,
}

impl Default for FlexAttentionRocmParams {
    fn default() -> Self {
        Self {
            score_mod: RocmFlexScoreMod::Identity,
            scale: None,
            window_size: 0,
            softcap: 0.0,
            prefix_len: 0,
            block_size_q: 0,
            block_size_k: 0,
        }
    }
}

// ============================================================================
// Private Buffer, Validation, & Mock Math Helpers
// ============================================================================

enum RocmBufRef<'a> {
    Borrowed(&'a RocmBuffer),
    Owned(RocmBuffer),
}

impl RocmBufRef<'_> {
    #[inline]
    fn as_buf(&self) -> &RocmBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    fn device_ptr(&self) -> HipDevicePtr {
        self.as_buf().device_ptr()
    }
}

#[inline]
fn arg_ptr<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
}

#[inline]
fn is_rocm_capturing(ordinal: usize) -> bool {
    let cur = current_rocm_stream(ordinal);
    is_rocm_capture_active(ordinal, cur.stream_id(), cur.raw_handle())
}

#[inline]
fn checked_u32(val: usize, op: &str, name: &str) -> FireResult<u32> {
    u32::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u32")))
}

#[inline]
fn checked_u64(val: usize, op: &str, name: &str) -> FireResult<u64> {
    u64::try_from(val)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {name} ({val}) overflows u64")))
}

#[inline]
fn checked_elem_bytes(count: usize, elem_bytes: usize, op: &str, label: &str) -> FireResult<usize> {
    count.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: byte size overflow for {label} ({count} * {elem_bytes})"
        ))
    })
}

#[inline]
fn checked_range_bytes(
    offset: usize,
    count: usize,
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<usize> {
    let end = offset.checked_add(count).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "{op}: element offset+count overflow for {label} ({offset} + {count})"
        ))
    })?;
    checked_elem_bytes(end, elem_bytes, op, label)
}

#[inline]
fn grid_1d(total: usize, op: &str) -> FireResult<[u32; 3]> {
    let bx = usize::try_from(BLOCK_1D)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: invalid 1D block size")))?;
    let blocks = total.div_ceil(bx).clamp(1, 65_535);
    let gx = u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!("{op}: 1D grid dimension {blocks} overflows u32"))
    })?;
    Ok([gx, 1, 1])
}

#[inline]
fn ensure_buf_capacity(
    buf: &RocmBuffer,
    required_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if buf.len() < required_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: buffer '{label}' too small: got {} bytes, need at least {required_bytes} bytes",
            buf.len()
        )));
    }
    if required_bytes > 0 && buf.device_ptr().is_null() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{label}' has null device pointer for {required_bytes} required bytes"
        )));
    }
    Ok(())
}

#[inline]
fn require_f32(view: &TensorView<'_>, op: &str, label: &str) -> FireResult<()> {
    if view.dtype != DType::F32 {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype F32, got {}",
            view.dtype
        )));
    }
    Ok(())
}

#[inline]
fn require_index_dtype(view: &TensorView<'_>, op: &str, label: &str) -> FireResult<bool> {
    match view.dtype {
        DType::I32 => Ok(false),
        DType::I64 => Ok(true),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{label}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

#[inline]
fn is_mock_rocm(ctx: &super::RocmContext) -> bool {
    ctx.device_name().starts_with("Mock ROCm")
}

fn read_f32_slice(buf: &RocmBuffer, offset: usize, count: usize) -> FireResult<Vec<f32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = buf.read_to_host_bytes()?;
    let start = offset * 4;
    let end = start + count * 4;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_f32_slice: range {start}..{end} exceeds {} bytes",
            bytes.len()
        ))
    })?;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn read_i64_slice(buf: &RocmBuffer, offset: usize, count: usize) -> FireResult<Vec<i64>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = buf.read_to_host_bytes()?;
    let start = offset * 8;
    let end = start + count * 8;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_i64_slice: range {start}..{end} exceeds {} bytes",
            bytes.len()
        ))
    })?;
    Ok(slice
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect())
}

fn read_idx_as_i64(
    buf: &RocmBuffer,
    offset: usize,
    count: usize,
    is_i64: bool,
) -> FireResult<Vec<i64>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if is_i64 {
        return read_i64_slice(buf, offset, count);
    }
    let bytes = buf.read_to_host_bytes()?;
    let start = offset * 4;
    let end = start + count * 4;
    let slice = bytes.get(start..end).ok_or_else(|| {
        FireError::OutOfBounds(format!(
            "read_idx_as_i64: range {start}..{end} exceeds {} bytes",
            bytes.len()
        ))
    })?;
    Ok(slice
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i64::from(i32::from_le_bytes(*c)))
        .collect())
}

fn f32_to_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i64_to_le_bytes(vals: &[i64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[inline]
fn frac_pool_start_host(
    sample: f32,
    out_idx: usize,
    input_size: usize,
    output_size: usize,
    pool_size: usize,
) -> usize {
    let max_start = input_size - pool_size;
    if output_size <= 1 || out_idx + 1 >= output_size {
        return max_start;
    }
    let alpha = max_start as f32 / (output_size - 1) as f32;
    let offset = (sample * alpha) as isize;
    let v = (((out_idx as f32 + sample) * alpha) as isize) - offset;
    v.clamp(0, max_start as isize) as usize
}

#[inline]
fn splitmix_uniform_host(seed: u64, idx: u64, lower: f32, upper: f32) -> f32 {
    let mut z = seed.wrapping_add(idx.wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
    let mut val = (f64::from(lower) + u * (f64::from(upper) - f64::from(lower))) as f32;
    if lower < upper && val >= upper {
        val = lower + 0.999_999_9f32 * (upper - lower);
    }
    val
}

#[allow(clippy::too_many_arguments)]
fn flex_is_unmasked_host(
    b: usize,
    h: usize,
    q_idx: usize,
    kv_idx: usize,
    params: FlexAttentionRocmParams,
    bm: Option<&[u8]>,
    bm_strides: [usize; 2],
    num_q_blocks: usize,
    num_k_blocks: usize,
    block_size_q: usize,
    block_size_k: usize,
    doc_ids: Option<&[i64]>,
    doc_b_stride: usize,
    doc_seq_len: usize,
) -> bool {
    match params.score_mod {
        RocmFlexScoreMod::Causal | RocmFlexScoreMod::CausalSoftcap => {
            if kv_idx > q_idx {
                return false;
            }
        }
        RocmFlexScoreMod::SlidingWindow => {
            if kv_idx > q_idx || (params.window_size > 0 && (q_idx - kv_idx) >= params.window_size)
            {
                return false;
            }
        }
        RocmFlexScoreMod::PrefixLm => {
            if kv_idx > q_idx && kv_idx >= params.prefix_len {
                return false;
            }
        }
        RocmFlexScoreMod::Identity
        | RocmFlexScoreMod::Alibi
        | RocmFlexScoreMod::Softcap
        | RocmFlexScoreMod::DocumentMask => {}
    }

    if params.score_mod == RocmFlexScoreMod::DocumentMask {
        if let Some(docs) = doc_ids {
            if q_idx >= doc_seq_len || kv_idx >= doc_seq_len {
                return false;
            }
            let base = b * doc_b_stride;
            if docs[base + q_idx] != docs[base + kv_idx] {
                return false;
            }
        }
    }

    if let Some(mask) = bm {
        if block_size_q == 0 || block_size_k == 0 || num_q_blocks == 0 || num_k_blocks == 0 {
            return false;
        }
        let qb = (q_idx / block_size_q).min(num_q_blocks - 1);
        let kb = (kv_idx / block_size_k).min(num_k_blocks - 1);
        let pos = b * bm_strides[0] + h * bm_strides[1] + qb * num_k_blocks + kb;
        if mask[pos] == 0 {
            return false;
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn flex_score_mod_host(
    raw_score: f32,
    bias_val: f32,
    b: usize,
    h: usize,
    num_heads: usize,
    q_idx: usize,
    kv_idx: usize,
    params: FlexAttentionRocmParams,
    slopes: Option<&[f32]>,
    slopes_strides: [usize; 2],
) -> (f32, f32) {
    let base = match params.score_mod {
        RocmFlexScoreMod::Alibi => {
            let slope = match slopes {
                Some(sl) => sl[b * slopes_strides[0] + h * slopes_strides[1]],
                None => 2.0_f32.powf(-8.0 * ((h + 1) as f32) / (num_heads.max(1) as f32)),
            };
            let delta = (kv_idx as isize - q_idx as isize) as f32;
            raw_score + slope * delta
        }
        RocmFlexScoreMod::Softcap | RocmFlexScoreMod::CausalSoftcap if params.softcap > 0.0 => {
            params.softcap * (raw_score / params.softcap).tanh()
        }
        _ => raw_score,
    };
    (raw_score, base + bias_val)
}

// ============================================================================
// Wave 14 `RocmContext` Dispatch Methods (16 Public Entry Points)
// ============================================================================

impl super::RocmContext {
    #[inline]
    fn require_rocm_buf_w14<'a>(
        &self,
        view: &TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<&'a RocmBuffer> {
        let StorageBuffer::Rocm(buf) = view.buf else {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: expected Device::Rocm storage for '{label}', got {}",
                view.buf.device()
            )));
        };
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (rocm:{}) does not belong to rocm:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(buf)
    }

    fn ensure_contiguous_rocm_w14<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(RocmBufRef<'a>, usize)> {
        let buf = self.require_rocm_buf_w14(&view, op, label)?;
        let numel = view.shape.checked_numel()?;
        if view.is_contiguous() {
            if numel > 0 {
                let req =
                    checked_range_bytes(view.offset, numel, view.dtype.byte_size(), op, label)?;
                ensure_buf_capacity(buf, req, op, label)?;
            }
            return Ok((RocmBufRef::Borrowed(buf), view.offset));
        }
        let owned = self.run_contiguous_copy(view)?;
        Ok((RocmBufRef::Owned(owned), 0))
    }

    /// Allocates a zero-initialized FP32 buffer while respecting HIP Graph capture:
    /// uses `pool.alloc_zeroed` normally, or `pool.alloc_uninit` + on-stream zero kernel when
    /// HIP Graph capture is active on `self.ordinal` so `hipStreamSynchronize` is never invoked
    /// during capture.
    fn alloc_zeroed_f32_stream_safe(&self, count: usize, op: &str) -> FireResult<RocmBuffer> {
        let bytes = checked_elem_bytes(count, 4, op, "zeroed_f32")?;
        if bytes == 0 {
            return self.pool.alloc_uninit(0);
        }
        let capturing = is_rocm_capturing(self.ordinal);
        if !capturing {
            return self.pool.alloc_zeroed(bytes);
        }
        let buf = self.pool.alloc_uninit(bytes)?;
        let mut null_ptr: HipDevicePtr = ptr::null_mut();
        let mut out_ptr = buf.device_ptr();
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(count, op, "n")?;
        let mut mode = RocmRreluThresholdMode::ZeroF32.code();
        let mut p0 = 0.0f32;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;
        let mut args = [
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];
        // SAFETY: `buf` belongs to `self.pool` with capacity >= `count * 4`; `args` matches
        // `fire_rocm_rrelu_threshold_f32` in `HIP_WAVE14_RRELU_THRESHOLD_F32_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_rrelu_threshold_f32",
                HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(count, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(buf)
    }

    /// Stream-safe, capture-safe contiguous device-to-device copy of `numel` elements of
    /// `elem_bytes` starting at `src_off` in `src` into `dst` at offset `0`.
    #[allow(clippy::too_many_arguments)]
    fn copy_elements_stream_safe(
        &self,
        src: &RocmBuffer,
        src_off: usize,
        dst: &mut RocmBuffer,
        numel: usize,
        elem_bytes: usize,
        capturing: bool,
        op: &str,
    ) -> FireResult<()> {
        let bytes = checked_elem_bytes(numel, elem_bytes, op, "copy_dst")?;
        if bytes == 0 {
            return Ok(());
        }
        if !capturing && src_off == 0 && src.len() == bytes {
            dst.copy_from_device(src)?;
            return Ok(());
        }
        let mut s_ptr = src.device_ptr();
        let mut d_ptr = dst.device_ptr();
        let mut s_off = checked_u64(src_off, op, "src_off")?;
        let mut d_off = 0u64;
        let mut d_num = checked_u64(numel, op, "dst_numel")?;
        let mut s_num = d_num;
        let mut r1 = 1u32;
        let mut eb = checked_u32(elem_bytes, op, "elem_bytes")?;
        let mut sz = [d_num, 0, 0, 0, 0, 0, 0, 0];
        let mut st = [1u64, 0, 0, 0, 0, 0, 0, 0];
        let mut ss = [1u64, 0, 0, 0, 0, 0, 0, 0];
        let mut args_cp = [
            arg_ptr(&mut s_ptr),
            arg_ptr(&mut d_ptr),
            arg_ptr(&mut s_off),
            arg_ptr(&mut d_off),
            arg_ptr(&mut d_num),
            arg_ptr(&mut s_num),
            arg_ptr(&mut r1),
            arg_ptr(&mut eb),
            arg_ptr(&mut sz[0]),
            arg_ptr(&mut sz[1]),
            arg_ptr(&mut sz[2]),
            arg_ptr(&mut sz[3]),
            arg_ptr(&mut sz[4]),
            arg_ptr(&mut sz[5]),
            arg_ptr(&mut sz[6]),
            arg_ptr(&mut sz[7]),
            arg_ptr(&mut st[0]),
            arg_ptr(&mut st[1]),
            arg_ptr(&mut st[2]),
            arg_ptr(&mut st[3]),
            arg_ptr(&mut st[4]),
            arg_ptr(&mut st[5]),
            arg_ptr(&mut st[6]),
            arg_ptr(&mut st[7]),
            arg_ptr(&mut ss[0]),
            arg_ptr(&mut ss[1]),
            arg_ptr(&mut ss[2]),
            arg_ptr(&mut ss[3]),
            arg_ptr(&mut ss[4]),
            arg_ptr(&mut ss[5]),
            arg_ptr(&mut ss[6]),
            arg_ptr(&mut ss[7]),
        ];
        // SAFETY: Validated device buffers and ABI matching `fire_rocm_as_strided_scatter`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_as_strided_scatter",
                HIP_WAVE14_AS_STRIDED_SCATTER_SRC,
                &[],
                grid_1d(numel, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args_cp,
            )?;
        }
        Ok(())
    }

    // ------------------------------------------------------------------------
    // 1. FlexAttention Forward (`run_flex_attention_fwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes FlexAttention forward on ROCm via `fire_rocm_flex_attention_fwd_f32`.
    ///
    /// Returns `(out [B, Hq, Tq, Dv] F32, lse [B, Hq, Tq] F32)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flex_attention_fwd_rocm(
        &self,
        q: TensorView<'_>,
        k: TensorView<'_>,
        v: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        block_mask: Option<TensorView<'_>>,
        doc_ids: Option<TensorView<'_>>,
        slopes: Option<TensorView<'_>>,
        params: FlexAttentionRocmParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_flex_attention_fwd_rocm";
        require_f32(&q, OP, "q")?;
        require_f32(&k, OP, "k")?;
        require_f32(&v, OP, "v")?;
        if q.shape.rank() != 4 || k.shape.rank() != 4 || v.shape.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q, k, v must be 4D [B, H, T, D], got {}, {}, {}",
                q.shape, k.shape, v.shape
            )));
        }
        let qd = q.shape.dims();
        let kd = k.shape.dims();
        let vd = v.shape.dims();
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (kb, num_kv_heads, seq_k, k_dim) = (kd[0], kd[1], kd[2], kd[3]);
        let head_dim_v = vd[3];
        if batch != kb || batch != vd[0] || num_kv_heads != vd[1] || seq_k != vd[2] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q/k/v batch/head/seq mismatch: q={}, k={}, v={}",
                q.shape, k.shape, v.shape
            )));
        }
        if head_dim == 0 || k_dim != head_dim {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: head_dim must be positive and equal across q/k, got {head_dim} vs {k_dim}"
            )));
        }
        if num_heads > 0 && (num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads)) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
            )));
        }

        let (q_buf, q_off_sz) = self.ensure_contiguous_rocm_w14(q, OP, "q")?;
        let (k_buf, k_off_sz) = self.ensure_contiguous_rocm_w14(k, OP, "k")?;
        let (v_buf, v_off_sz) = self.ensure_contiguous_rocm_w14(v, OP, "v")?;

        let (bias_ref, bias_off_sz, bias_strides) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            let target = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
            let contig_st = Strides::contiguous(bv.shape);
            let expanded = contig_st.expand(bv.shape, &target).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{OP}: bias shape {} is not broadcastable to [{batch}, {num_heads}, {seq_q}, {seq_k}]",
                    bv.shape
                ))
            })?;
            let es = expanded.as_slice();
            let (buf, off) = self.ensure_contiguous_rocm_w14(bv, OP, "bias")?;
            (Some(buf), off, [es[0], es[1], es[2], es[3]])
        } else {
            (None, 0, [0, 0, 0, 0])
        };

        let (bm_ref, bm_off_sz, bm_strides, num_q_blocks, num_k_blocks, bsq, bsk) = if let Some(
            bmv,
        ) =
            block_mask
        {
            if !matches!(bmv.dtype, DType::Bool | DType::U8) {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: block_mask must be Bool or U8, got {}",
                    bmv.dtype
                )));
            }
            if bmv.shape.rank() < 2 || bmv.shape.rank() > 4 {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: block_mask must be 2D..4D, got {}",
                    bmv.shape
                )));
            }
            let bmd = bmv.shape.dims();
            let nqb = bmd[bmd.len() - 2];
            let nkb = bmd[bmd.len() - 1];
            let target = Shape::try_new(&[batch, num_heads, nqb, nkb])?;
            let contig_st = Strides::contiguous(bmv.shape);
            let expanded = contig_st.expand(bmv.shape, &target).map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{OP}: block_mask shape {} not broadcastable to [{batch}, {num_heads}, {nqb}, {nkb}]",
                        bmv.shape
                    ))
                })?;
            let es = expanded.as_slice();
            let eff_bsq = if params.block_size_q > 0 {
                params.block_size_q
            } else if nqb == 0 || nqb == seq_q {
                1
            } else {
                seq_q.div_ceil(nqb)
            };
            let eff_bsk = if params.block_size_k > 0 {
                params.block_size_k
            } else if nkb == 0 || nkb == seq_k {
                1
            } else {
                seq_k.div_ceil(nkb)
            };
            let (buf, off) = self.ensure_contiguous_rocm_w14(bmv, OP, "block_mask")?;
            (Some(buf), off, [es[0], es[1]], nqb, nkb, eff_bsq, eff_bsk)
        } else {
            (None, 0, [0, 0], 0, 0, 1, 1)
        };

        let (doc_ref, doc_off_sz, doc_b_stride, doc_seq_len, doc_numel, doc_is_i64) =
            if let Some(dv) = doc_ids {
                let is_i64 = require_index_dtype(&dv, OP, "doc_ids")?;
                let (b_stride, seq_len) = match dv.shape.dims() {
                    [t] => (0usize, *t),
                    [db, t] if *db == 1 => (0usize, *t),
                    [db, t] if *db == batch => (*t, *t),
                    _ => {
                        return Err(FireError::ShapeMismatch(format!(
                            "{OP}: doc_ids must have shape [T] or [B={batch}, T], got {}",
                            dv.shape
                        )));
                    }
                };
                let dnum = dv.shape.checked_numel()?;
                let (buf, off) = self.ensure_contiguous_rocm_w14(dv, OP, "doc_ids")?;
                (Some(buf), off, b_stride, seq_len, dnum, is_i64)
            } else {
                (None, 0, 0, 0, 0, false)
            };

        let (slopes_ref, slopes_off_sz, slopes_strides, slopes_numel) = if let Some(sv) = slopes {
            require_f32(&sv, OP, "slopes")?;
            let (sb, sh) = match sv.shape.dims() {
                [h] if *h == 1 => (0usize, 0usize),
                [h] if *h == num_heads => (0usize, 1usize),
                [sb_d, sh_d]
                    if (*sb_d == 1 || *sb_d == batch) && (*sh_d == 1 || *sh_d == num_heads) =>
                {
                    (
                        if *sb_d == 1 { 0 } else { *sh_d },
                        if *sh_d == 1 { 0 } else { 1 },
                    )
                }
                _ => {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: slopes must have shape [Hq={num_heads}] or [B={batch}, Hq={num_heads}], got {}",
                        sv.shape
                    )));
                }
            };
            let snum = sv.shape.checked_numel()?;
            let (buf, off) = self.ensure_contiguous_rocm_w14(sv, OP, "slopes")?;
            (Some(buf), off, [sb, sh], snum)
        } else {
            (None, 0, [0, 0], 0)
        };

        let out_numel = batch
            .checked_mul(num_heads)
            .and_then(|x| x.checked_mul(seq_q))
            .and_then(|x| x.checked_mul(head_dim_v))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out numel overflow")))?;
        let lse_numel = batch
            .checked_mul(num_heads)
            .and_then(|x| x.checked_mul(seq_q))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: lse numel overflow")))?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let lse_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(lse_numel, 4, OP, "lse")?)?;

        if lse_numel == 0 {
            return Ok((out_buf, lse_buf));
        }

        let scale = params.scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());

        let mut q_ptr = q_buf.device_ptr();
        let mut k_ptr = k_buf.device_ptr();
        let mut v_ptr = v_buf.device_ptr();
        let mut bias_ptr = bias_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut bm_ptr = bm_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut doc_ptr = doc_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut slopes_ptr = slopes_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut out_ptr = out_buf.device_ptr();
        let mut lse_ptr = lse_buf.device_ptr();

        let mut q_off = checked_u64(q_off_sz, OP, "q_off")?;
        let mut k_off = checked_u64(k_off_sz, OP, "k_off")?;
        let mut v_off = checked_u64(v_off_sz, OP, "v_off")?;
        let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
        let mut bm_off = checked_u64(bm_off_sz, OP, "bm_off")?;
        let mut doc_off = checked_u64(doc_off_sz, OP, "doc_off")?;
        let mut slopes_off = checked_u64(slopes_off_sz, OP, "slopes_off")?;

        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut hq_u32 = checked_u32(num_heads, OP, "num_heads")?;
        let mut hkv_u32 = checked_u32(num_kv_heads, OP, "num_kv_heads")?;
        let mut sq_u32 = checked_u32(seq_q, OP, "seq_q")?;
        let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
        let mut d_u32 = checked_u32(head_dim, OP, "head_dim")?;
        let mut dv_u32 = checked_u32(head_dim_v, OP, "head_dim_v")?;
        let mut scale_f = scale;
        let mut mod_u32 = params.score_mod.code();
        let mut win_u32 = checked_u32(params.window_size, OP, "window_size")?;
        let mut softcap_f = params.softcap;
        let mut prefix_u32 = checked_u32(params.prefix_len, OP, "prefix_len")?;

        let mut bb_st = checked_u64(bias_strides[0], OP, "bias_b_stride")?;
        let mut bh_st = checked_u64(bias_strides[1], OP, "bias_h_stride")?;
        let mut bq_st = checked_u64(bias_strides[2], OP, "bias_q_stride")?;
        let mut bk_st = checked_u64(bias_strides[3], OP, "bias_k_stride")?;
        let mut bmb_st = checked_u64(bm_strides[0], OP, "bm_b_stride")?;
        let mut bmh_st = checked_u64(bm_strides[1], OP, "bm_h_stride")?;
        let mut nqb_u32 = checked_u32(num_q_blocks, OP, "num_q_blocks")?;
        let mut nkb_u32 = checked_u32(num_k_blocks, OP, "num_k_blocks")?;
        let mut bsq_u32 = checked_u32(bsq, OP, "block_size_q")?;
        let mut bsk_u32 = checked_u32(bsk, OP, "block_size_k")?;
        let mut doc_b_st = checked_u64(doc_b_stride, OP, "doc_b_stride")?;
        let mut doc_len_u32 = checked_u32(doc_seq_len, OP, "doc_seq_len")?;
        let mut doc_i64_i32 = i32::from(doc_is_i64);
        let mut sl_b_st = checked_u64(slopes_strides[0], OP, "slopes_b_stride")?;
        let mut sl_h_st = checked_u64(slopes_strides[1], OP, "slopes_h_stride")?;

        let mut args = [
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut bm_ptr),
            arg_ptr(&mut doc_ptr),
            arg_ptr(&mut slopes_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut bias_off),
            arg_ptr(&mut bm_off),
            arg_ptr(&mut doc_off),
            arg_ptr(&mut slopes_off),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut hq_u32),
            arg_ptr(&mut hkv_u32),
            arg_ptr(&mut sq_u32),
            arg_ptr(&mut sk_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut dv_u32),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut mod_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut softcap_f),
            arg_ptr(&mut prefix_u32),
            arg_ptr(&mut bb_st),
            arg_ptr(&mut bh_st),
            arg_ptr(&mut bq_st),
            arg_ptr(&mut bk_st),
            arg_ptr(&mut bmb_st),
            arg_ptr(&mut bmh_st),
            arg_ptr(&mut nqb_u32),
            arg_ptr(&mut nkb_u32),
            arg_ptr(&mut bsq_u32),
            arg_ptr(&mut bsk_u32),
            arg_ptr(&mut doc_b_st),
            arg_ptr(&mut doc_len_u32),
            arg_ptr(&mut doc_i64_i32),
            arg_ptr(&mut sl_b_st),
            arg_ptr(&mut sl_h_st),
        ];

        // SAFETY: All device pointers belong to `self.pool` with validated capacities and `args`
        // matches `fire_rocm_flex_attention_fwd_f32` in `HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_flex_attention_fwd_f32",
                HIP_WAVE14_FLEX_ATTENTION_FWD_F32_SRC,
                &[],
                [sq_u32, hq_u32, b_u32],
                [BLOCK_ATTN, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let mut out_host = vec![0.0f32; out_numel];
            let mut lse_host = vec![f32::NEG_INFINITY; lse_numel];

            if seq_k > 0 && head_dim_v > 0 {
                let qv = read_f32_slice(q_buf.as_buf(), q_off_sz, q.shape.checked_numel()?)?;
                let kv = read_f32_slice(k_buf.as_buf(), k_off_sz, k.shape.checked_numel()?)?;
                let vv = read_f32_slice(v_buf.as_buf(), v_off_sz, v.shape.checked_numel()?)?;
                let bias_v = match (&bias_ref, bias) {
                    (Some(bref), Some(bv)) => Some(read_f32_slice(
                        bref.as_buf(),
                        bias_off_sz,
                        bv.shape.checked_numel()?,
                    )?),
                    _ => None,
                };
                let bm_v = match (&bm_ref, block_mask) {
                    (Some(bref), Some(bmv)) => {
                        let raw = bref.as_buf().read_to_host_bytes()?;
                        let cnt = bmv.shape.checked_numel()?;
                        Some(raw[bm_off_sz..bm_off_sz + cnt].to_vec())
                    }
                    _ => None,
                };
                let doc_v = match &doc_ref {
                    Some(dref) => Some(read_idx_as_i64(
                        dref.as_buf(),
                        doc_off_sz,
                        doc_numel,
                        doc_is_i64,
                    )?),
                    None => None,
                };
                let slopes_v = match &slopes_ref {
                    Some(sref) => Some(read_f32_slice(sref.as_buf(), slopes_off_sz, slopes_numel)?),
                    None => None,
                };

                let group = (num_heads / num_kv_heads).max(1);

                for b in 0..batch {
                    for h in 0..num_heads {
                        let kv_h = h / group;
                        let k_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim;
                        let v_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim_v;
                        for qi in 0..seq_q {
                            let row_id = (b * num_heads + h) * seq_q + qi;
                            let q_base = row_id * head_dim;
                            let o_base = row_id * head_dim_v;
                            let mut scores = vec![f32::NEG_INFINITY; seq_k];
                            let mut max_s = f32::NEG_INFINITY;
                            for (ki, slot) in scores.iter_mut().enumerate() {
                                if !flex_is_unmasked_host(
                                    b,
                                    h,
                                    qi,
                                    ki,
                                    params,
                                    bm_v.as_deref(),
                                    bm_strides,
                                    num_q_blocks,
                                    num_k_blocks,
                                    bsq,
                                    bsk,
                                    doc_v.as_deref(),
                                    doc_b_stride,
                                    doc_seq_len,
                                ) {
                                    continue;
                                }
                                let k_row = k_head_base + ki * head_dim;
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += qv[q_base + d] * kv[k_row + d];
                                }
                                let b_val = bias_v.as_ref().map_or(0.0f32, |bv| {
                                    let bi = b * bias_strides[0]
                                        + h * bias_strides[1]
                                        + qi * bias_strides[2]
                                        + ki * bias_strides[3];
                                    bv[bi]
                                });
                                let (_, s_mod) = flex_score_mod_host(
                                    dot * scale,
                                    b_val,
                                    b,
                                    h,
                                    num_heads,
                                    qi,
                                    ki,
                                    params,
                                    slopes_v.as_deref(),
                                    slopes_strides,
                                );
                                *slot = s_mod;
                                if s_mod.is_nan() || (!max_s.is_nan() && s_mod > max_s) {
                                    max_s = s_mod;
                                }
                            }
                            if max_s == f32::NEG_INFINITY {
                                lse_host[row_id] = f32::NEG_INFINITY;
                                continue;
                            }
                            let mut sum_e = 0.0f32;
                            let mut probs = vec![0.0f32; seq_k];
                            for ki in 0..seq_k {
                                if scores[ki] != f32::NEG_INFINITY {
                                    let p = (scores[ki] - max_s).exp();
                                    probs[ki] = p;
                                    sum_e += p;
                                }
                            }
                            if sum_e > 0.0f32 || sum_e.is_nan() || max_s.is_nan() {
                                lse_host[row_id] = max_s + sum_e.ln();
                                for d in 0..head_dim_v {
                                    let mut acc = 0.0f32;
                                    for (ki, &p) in probs.iter().enumerate() {
                                        if p != 0.0f32 {
                                            acc += p * vv[v_head_base + ki * head_dim_v + d];
                                        }
                                    }
                                    out_host[o_base + d] = acc / sum_e;
                                }
                            }
                        }
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&out_host))?;
            lse_buf.write_from_host_bytes(&f32_to_le_bytes(&lse_host))?;
        }

        Ok((out_buf, lse_buf))
    }

    // ------------------------------------------------------------------------
    // 2. FlexAttention Backward (`run_flex_attention_bwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes FlexAttention analytical backward on ROCm via `fire_rocm_flex_attention_bwd_f32`.
    ///
    /// Returns `(dq, dk, dv, Option<dbias>)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_flex_attention_bwd_rocm(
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
        need_dbias: bool,
        params: FlexAttentionRocmParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_flex_attention_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&q, OP, "q")?;
        require_f32(&k, OP, "k")?;
        require_f32(&v, OP, "v")?;
        require_f32(&out, OP, "out")?;
        require_f32(&lse, OP, "lse")?;
        if q.shape.rank() != 4
            || k.shape.rank() != 4
            || v.shape.rank() != 4
            || grad_out.shape != out.shape
            || out.shape.rank() != 4
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: q/k/v/out/grad_out must be 4D and out must match grad_out"
            )));
        }
        let qd = q.shape.dims();
        let kd = k.shape.dims();
        let vd = v.shape.dims();
        let (batch, num_heads, seq_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (num_kv_heads, seq_k) = (kd[1], kd[2]);
        let head_dim_v = vd[3];
        if kd[0] != batch
            || kd[3] != head_dim
            || vd[0] != batch
            || vd[1] != num_kv_heads
            || vd[2] != seq_k
            || out.shape.dims() != [batch, num_heads, seq_q, head_dim_v]
            || head_dim == 0
            || (num_heads > 0 && (num_kv_heads == 0 || !num_heads.is_multiple_of(num_kv_heads)))
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible q/k/v/out shapes: q={}, k={}, v={}, out={}",
                q.shape, k.shape, v.shape, out.shape
            )));
        }
        if lse.shape.dims() != [batch, num_heads, seq_q] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: lse must have shape [{batch}, {num_heads}, {seq_q}], got {}",
                lse.shape
            )));
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_rocm_w14(grad_out, OP, "grad_out")?;
        let (q_buf, q_off_sz) = self.ensure_contiguous_rocm_w14(q, OP, "q")?;
        let (k_buf, k_off_sz) = self.ensure_contiguous_rocm_w14(k, OP, "k")?;
        let (v_buf, v_off_sz) = self.ensure_contiguous_rocm_w14(v, OP, "v")?;
        let (o_buf, o_off_sz) = self.ensure_contiguous_rocm_w14(out, OP, "out")?;
        let (lse_buf, lse_off_sz) = self.ensure_contiguous_rocm_w14(lse, OP, "lse")?;

        let (bias_ref, bias_off_sz, bias_strides, bias_numel) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            let target = Shape::try_new(&[batch, num_heads, seq_q, seq_k])?;
            let expanded = Strides::contiguous(bv.shape)
                .expand(bv.shape, &target)
                .map_err(|_| {
                    FireError::ShapeMismatch(format!(
                        "{OP}: bias shape {} is not broadcastable to [{batch}, {num_heads}, {seq_q}, {seq_k}]",
                        bv.shape
                    ))
                })?;
            let es = expanded.as_slice();
            let b_num = bv.shape.checked_numel()?;
            let (buf, off) = self.ensure_contiguous_rocm_w14(bv, OP, "bias")?;
            (Some(buf), off, [es[0], es[1], es[2], es[3]], b_num)
        } else {
            (None, 0, [0, 0, 0, 0], 0)
        };

        let (bm_ref, bm_off_sz, bm_strides, num_q_blocks, num_k_blocks, bsq, bsk) = if let Some(
            bmv,
        ) =
            block_mask
        {
            if !matches!(bmv.dtype, DType::Bool | DType::U8) {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: block_mask must be Bool or U8, got {}",
                    bmv.dtype
                )));
            }
            let bmd = bmv.shape.dims();
            if bmd.len() < 2 || bmd.len() > 4 {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: block_mask must be 2D..4D, got {}",
                    bmv.shape
                )));
            }
            let nqb = bmd[bmd.len() - 2];
            let nkb = bmd[bmd.len() - 1];
            let target = Shape::try_new(&[batch, num_heads, nqb, nkb])?;
            let expanded = Strides::contiguous(bmv.shape)
                    .expand(bmv.shape, &target)
                    .map_err(|_| {
                        FireError::ShapeMismatch(format!(
                            "{OP}: block_mask shape {} incompatible with [{batch}, {num_heads}, {nqb}, {nkb}]",
                            bmv.shape
                        ))
                    })?;
            let es = expanded.as_slice();
            let eff_bsq = if params.block_size_q > 0 {
                params.block_size_q
            } else if nqb == 0 || nqb == seq_q {
                1
            } else {
                seq_q.div_ceil(nqb)
            };
            let eff_bsk = if params.block_size_k > 0 {
                params.block_size_k
            } else if nkb == 0 || nkb == seq_k {
                1
            } else {
                seq_k.div_ceil(nkb)
            };
            let (buf, off) = self.ensure_contiguous_rocm_w14(bmv, OP, "block_mask")?;
            (Some(buf), off, [es[0], es[1]], nqb, nkb, eff_bsq, eff_bsk)
        } else {
            (None, 0, [0, 0], 0, 0, 1, 1)
        };

        let (doc_ref, doc_off_sz, doc_b_stride, doc_seq_len, doc_numel, doc_is_i64) =
            if let Some(dv) = doc_ids {
                let is_i64 = require_index_dtype(&dv, OP, "doc_ids")?;
                let (b_stride, sl) = match dv.shape.dims() {
                    [t] => (0usize, *t),
                    [db, t] if *db == 1 => (0usize, *t),
                    [db, t] if *db == batch => (*t, *t),
                    _ => {
                        return Err(FireError::ShapeMismatch(format!(
                            "{OP}: doc_ids must have shape [T] or [B={batch}, T], got {}",
                            dv.shape
                        )));
                    }
                };
                let dnum = dv.shape.checked_numel()?;
                let (buf, off) = self.ensure_contiguous_rocm_w14(dv, OP, "doc_ids")?;
                (Some(buf), off, b_stride, sl, dnum, is_i64)
            } else {
                (None, 0, 0, 0, 0, false)
            };

        let (slopes_ref, slopes_off_sz, slopes_strides, slopes_numel) = if let Some(sv) = slopes {
            require_f32(&sv, OP, "slopes")?;
            let (sb, sh) = match sv.shape.dims() {
                [h] if *h == 1 => (0usize, 0usize),
                [h] if *h == num_heads => (0usize, 1usize),
                [sb_d, sh_d]
                    if (*sb_d == 1 || *sb_d == batch) && (*sh_d == 1 || *sh_d == num_heads) =>
                {
                    (
                        if *sb_d == 1 { 0 } else { *sh_d },
                        if *sh_d == 1 { 0 } else { 1 },
                    )
                }
                _ => {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: slopes must have shape [Hq={num_heads}] or [B={batch}, Hq={num_heads}], got {}",
                        sv.shape
                    )));
                }
            };
            let snum = sv.shape.checked_numel()?;
            let (buf, off) = self.ensure_contiguous_rocm_w14(sv, OP, "slopes")?;
            (Some(buf), off, [sb, sh], snum)
        } else {
            (None, 0, [0, 0], 0)
        };

        let q_numel = q.shape.checked_numel()?;
        let k_numel = k.shape.checked_numel()?;
        let v_numel = v.shape.checked_numel()?;
        let o_numel = out.shape.checked_numel()?;
        let dq_buf = self.alloc_zeroed_f32_stream_safe(q_numel, OP)?;
        let dk_buf = self.alloc_zeroed_f32_stream_safe(k_numel, OP)?;
        let dv_buf = self.alloc_zeroed_f32_stream_safe(v_numel, OP)?;
        let dbias_buf = if need_dbias && bias_ref.is_some() {
            Some(self.alloc_zeroed_f32_stream_safe(bias_numel, OP)?)
        } else {
            None
        };

        if q_numel == 0 || k_numel == 0 || o_numel == 0 {
            return Ok((dq_buf, dk_buf, dv_buf, dbias_buf));
        }

        let scale = params.scale.unwrap_or(1.0f32 / (head_dim as f32).sqrt());

        let mut go_ptr = go_buf.device_ptr();
        let mut q_ptr = q_buf.device_ptr();
        let mut k_ptr = k_buf.device_ptr();
        let mut v_ptr = v_buf.device_ptr();
        let mut o_ptr = o_buf.device_ptr();
        let mut lse_ptr = lse_buf.device_ptr();
        let mut bias_ptr = bias_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut bm_ptr = bm_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut doc_ptr = doc_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut slopes_ptr = slopes_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut dq_ptr = dq_buf.device_ptr();
        let mut dk_ptr = dk_buf.device_ptr();
        let mut dv_ptr = dv_buf.device_ptr();
        let mut dbias_ptr = dbias_buf
            .as_ref()
            .map_or(ptr::null_mut(), RocmBuffer::device_ptr);

        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut q_off = checked_u64(q_off_sz, OP, "q_off")?;
        let mut k_off = checked_u64(k_off_sz, OP, "k_off")?;
        let mut v_off = checked_u64(v_off_sz, OP, "v_off")?;
        let mut o_off = checked_u64(o_off_sz, OP, "out_off")?;
        let mut lse_off = checked_u64(lse_off_sz, OP, "lse_off")?;
        let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
        let mut bm_off = checked_u64(bm_off_sz, OP, "bm_off")?;
        let mut doc_off = checked_u64(doc_off_sz, OP, "doc_off")?;
        let mut slopes_off = checked_u64(slopes_off_sz, OP, "slopes_off")?;

        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut hq_u32 = checked_u32(num_heads, OP, "num_heads")?;
        let mut hkv_u32 = checked_u32(num_kv_heads, OP, "num_kv_heads")?;
        let mut sq_u32 = checked_u32(seq_q, OP, "seq_q")?;
        let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
        let mut d_u32 = checked_u32(head_dim, OP, "head_dim")?;
        let mut dv_u32 = checked_u32(head_dim_v, OP, "head_dim_v")?;
        let mut scale_f = scale;
        let mut mod_u32 = params.score_mod.code();
        let mut win_u32 = checked_u32(params.window_size, OP, "window_size")?;
        let mut softcap_f = params.softcap;
        let mut prefix_u32 = checked_u32(params.prefix_len, OP, "prefix_len")?;

        let mut bb_st = checked_u64(bias_strides[0], OP, "bias_b_stride")?;
        let mut bh_st = checked_u64(bias_strides[1], OP, "bias_h_stride")?;
        let mut bq_st = checked_u64(bias_strides[2], OP, "bias_q_stride")?;
        let mut bk_st = checked_u64(bias_strides[3], OP, "bias_k_stride")?;
        let mut bmb_st = checked_u64(bm_strides[0], OP, "bm_b_stride")?;
        let mut bmh_st = checked_u64(bm_strides[1], OP, "bm_h_stride")?;
        let mut nqb_u32 = checked_u32(num_q_blocks, OP, "num_q_blocks")?;
        let mut nkb_u32 = checked_u32(num_k_blocks, OP, "num_k_blocks")?;
        let mut bsq_u32 = checked_u32(bsq, OP, "block_size_q")?;
        let mut bsk_u32 = checked_u32(bsk, OP, "block_size_k")?;
        let mut doc_b_st = checked_u64(doc_b_stride, OP, "doc_b_stride")?;
        let mut doc_len_u32 = checked_u32(doc_seq_len, OP, "doc_seq_len")?;
        let mut doc_i64_i32 = i32::from(doc_is_i64);
        let mut sl_b_st = checked_u64(slopes_strides[0], OP, "slopes_b_stride")?;
        let mut sl_h_st = checked_u64(slopes_strides[1], OP, "slopes_h_stride")?;

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut q_ptr),
            arg_ptr(&mut k_ptr),
            arg_ptr(&mut v_ptr),
            arg_ptr(&mut o_ptr),
            arg_ptr(&mut lse_ptr),
            arg_ptr(&mut bias_ptr),
            arg_ptr(&mut bm_ptr),
            arg_ptr(&mut doc_ptr),
            arg_ptr(&mut slopes_ptr),
            arg_ptr(&mut dq_ptr),
            arg_ptr(&mut dk_ptr),
            arg_ptr(&mut dv_ptr),
            arg_ptr(&mut dbias_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut q_off),
            arg_ptr(&mut k_off),
            arg_ptr(&mut v_off),
            arg_ptr(&mut o_off),
            arg_ptr(&mut lse_off),
            arg_ptr(&mut bias_off),
            arg_ptr(&mut bm_off),
            arg_ptr(&mut doc_off),
            arg_ptr(&mut slopes_off),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut hq_u32),
            arg_ptr(&mut hkv_u32),
            arg_ptr(&mut sq_u32),
            arg_ptr(&mut sk_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut dv_u32),
            arg_ptr(&mut scale_f),
            arg_ptr(&mut mod_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut softcap_f),
            arg_ptr(&mut prefix_u32),
            arg_ptr(&mut bb_st),
            arg_ptr(&mut bh_st),
            arg_ptr(&mut bq_st),
            arg_ptr(&mut bk_st),
            arg_ptr(&mut bmb_st),
            arg_ptr(&mut bmh_st),
            arg_ptr(&mut nqb_u32),
            arg_ptr(&mut nkb_u32),
            arg_ptr(&mut bsq_u32),
            arg_ptr(&mut bsk_u32),
            arg_ptr(&mut doc_b_st),
            arg_ptr(&mut doc_len_u32),
            arg_ptr(&mut doc_i64_i32),
            arg_ptr(&mut sl_b_st),
            arg_ptr(&mut sl_h_st),
        ];

        // SAFETY: All device pointers belong to `self.pool` with validated capacities and `args`
        // matches `fire_rocm_flex_attention_bwd_f32` in `HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_flex_attention_bwd_f32",
                HIP_WAVE14_FLEX_ATTENTION_BWD_F32_SRC,
                &[],
                [sq_u32, hq_u32, b_u32],
                [BLOCK_ATTN, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, o_numel)?;
            let qv = read_f32_slice(q_buf.as_buf(), q_off_sz, q_numel)?;
            let kv = read_f32_slice(k_buf.as_buf(), k_off_sz, k_numel)?;
            let vv = read_f32_slice(v_buf.as_buf(), v_off_sz, v_numel)?;
            let ov = read_f32_slice(o_buf.as_buf(), o_off_sz, o_numel)?;
            let lsev = read_f32_slice(lse_buf.as_buf(), lse_off_sz, batch * num_heads * seq_q)?;
            let bias_v = match &bias_ref {
                Some(bref) => Some(read_f32_slice(bref.as_buf(), bias_off_sz, bias_numel)?),
                None => None,
            };
            let bm_v = match (&bm_ref, block_mask) {
                (Some(bref), Some(bmv)) => {
                    let raw = bref.as_buf().read_to_host_bytes()?;
                    let cnt = bmv.shape.checked_numel()?;
                    Some(raw[bm_off_sz..bm_off_sz + cnt].to_vec())
                }
                _ => None,
            };
            let doc_v = match &doc_ref {
                Some(dref) => Some(read_idx_as_i64(
                    dref.as_buf(),
                    doc_off_sz,
                    doc_numel,
                    doc_is_i64,
                )?),
                None => None,
            };
            let slopes_v = match &slopes_ref {
                Some(sref) => Some(read_f32_slice(sref.as_buf(), slopes_off_sz, slopes_numel)?),
                None => None,
            };

            let mut dq_h = vec![0.0f32; q_numel];
            let mut dk_h = vec![0.0f32; k_numel];
            let mut dv_h = vec![0.0f32; v_numel];
            let mut dbias_h = dbias_buf.as_ref().map(|_| vec![0.0f32; bias_numel]);
            let group = (num_heads / num_kv_heads).max(1);
            let has_softcap = matches!(
                params.score_mod,
                RocmFlexScoreMod::Softcap | RocmFlexScoreMod::CausalSoftcap
            ) && params.softcap > 0.0;

            for b in 0..batch {
                for h in 0..num_heads {
                    let kv_h = h / group;
                    let k_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim;
                    let v_head_base = (b * num_kv_heads + kv_h) * seq_k * head_dim_v;
                    for qi in 0..seq_q {
                        let row_id = (b * num_heads + h) * seq_q + qi;
                        let lse_val = lsev[row_id];
                        if lse_val == f32::NEG_INFINITY
                            || (lse_val.is_infinite() && lse_val.is_sign_negative())
                        {
                            continue;
                        }
                        let q_base = row_id * head_dim;
                        let o_base = row_id * head_dim_v;
                        let mut delta = 0.0f32;
                        for d in 0..head_dim_v {
                            delta += gov[o_base + d] * ov[o_base + d];
                        }
                        for ki in 0..seq_k {
                            if !flex_is_unmasked_host(
                                b,
                                h,
                                qi,
                                ki,
                                params,
                                bm_v.as_deref(),
                                bm_strides,
                                num_q_blocks,
                                num_k_blocks,
                                bsq,
                                bsk,
                                doc_v.as_deref(),
                                doc_b_stride,
                                doc_seq_len,
                            ) {
                                continue;
                            }
                            let k_row = k_head_base + ki * head_dim;
                            let v_row = v_head_base + ki * head_dim_v;
                            let mut qk_dot = 0.0f32;
                            for d in 0..head_dim {
                                qk_dot += qv[q_base + d] * kv[k_row + d];
                            }
                            let mut dp = 0.0f32;
                            for d in 0..head_dim_v {
                                dp += gov[o_base + d] * vv[v_row + d];
                            }
                            let bi = b * bias_strides[0]
                                + h * bias_strides[1]
                                + qi * bias_strides[2]
                                + ki * bias_strides[3];
                            let b_val = bias_v.as_ref().map_or(0.0f32, |bv| bv[bi]);
                            let (pre_sc, mod_sc) = flex_score_mod_host(
                                qk_dot * scale,
                                b_val,
                                b,
                                h,
                                num_heads,
                                qi,
                                ki,
                                params,
                                slopes_v.as_deref(),
                                slopes_strides,
                            );
                            let p = (mod_sc - lse_val).exp();
                            let ds_mod = p * (dp - delta);
                            let ds_pre = if has_softcap {
                                let t = (pre_sc / params.softcap).tanh();
                                ds_mod * (1.0f32 - t * t)
                            } else {
                                ds_mod
                            };
                            if let Some(ref mut db) = dbias_h {
                                db[bi] += ds_mod;
                            }
                            let ds_s = ds_pre * scale;
                            for d in 0..head_dim {
                                dq_h[q_base + d] += ds_s * kv[k_row + d];
                                dk_h[k_row + d] += ds_s * qv[q_base + d];
                            }
                            for d in 0..head_dim_v {
                                dv_h[v_row + d] += p * gov[o_base + d];
                            }
                        }
                    }
                }
            }

            dq_buf.write_from_host_bytes(&f32_to_le_bytes(&dq_h))?;
            dk_buf.write_from_host_bytes(&f32_to_le_bytes(&dk_h))?;
            dv_buf.write_from_host_bytes(&f32_to_le_bytes(&dv_h))?;
            if let (Some(ref db_b), Some(ref db_h)) = (&dbias_buf, &dbias_h) {
                db_b.write_from_host_bytes(&f32_to_le_bytes(db_h))?;
            }
        }

        Ok((dq_buf, dk_buf, dv_buf, dbias_buf))
    }

    // ------------------------------------------------------------------------
    // 3. Channels-Last 2D & 3D Permutation (`run_channels_last_permute_rocm`)
    // ------------------------------------------------------------------------

    /// Permutes a 4D (`NCHW <-> NHWC`) or 5D (`NCDHW <-> NDHWC`) ROCm tensor of any Fire dtype
    /// using `fire_rocm_channels_last_2d_permute` or `fire_rocm_channels_last_3d_permute`.
    pub fn run_channels_last_permute_rocm(
        &self,
        x: TensorView<'_>,
        to_channels_last: bool,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_channels_last_permute_rocm";
        let rank = x.shape.rank();
        if rank != 4 && rank != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D or 5D tensor, got {}",
                x.shape
            )));
        }
        let dims = x.shape.dims();
        let (out_shape, n, c, d, h, w) = if rank == 4 {
            if to_channels_last {
                let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
                (Shape::try_new(&[n, h, w, c])?, n, c, 1, h, w)
            } else {
                let (n, h, w, c) = (dims[0], dims[1], dims[2], dims[3]);
                (Shape::try_new(&[n, c, h, w])?, n, c, 1, h, w)
            }
        } else if to_channels_last {
            let (n, c, d, h, w) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
            (Shape::try_new(&[n, d, h, w, c])?, n, c, d, h, w)
        } else {
            let (n, d, h, w, c) = (dims[0], dims[1], dims[2], dims[3], dims[4]);
            (Shape::try_new(&[n, c, d, h, w])?, n, c, d, h, w)
        };

        let elem_bytes = x.dtype.byte_size();
        let numel = x.shape.checked_numel()?;
        let (src_buf, src_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let dst_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, elem_bytes, OP, "out")?)?;
        if numel == 0 {
            return Ok((out_shape, dst_buf));
        }

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = dst_buf.device_ptr();
        let mut src_off = checked_u64(src_off_sz, OP, "src_off")?;
        let mut n_u32 = checked_u32(n, OP, "N")?;
        let mut c_u32 = checked_u32(c, OP, "C")?;
        let mut d_u32 = checked_u32(d, OP, "D")?;
        let mut h_u32 = checked_u32(h, OP, "H")?;
        let mut w_u32 = checked_u32(w, OP, "W")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut dir_i32 = i32::from(to_channels_last);

        if rank == 4 {
            let mut args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut c_u32),
                arg_ptr(&mut h_u32),
                arg_ptr(&mut w_u32),
                arg_ptr(&mut eb_u32),
                arg_ptr(&mut dir_i32),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_rocm_channels_last_2d_permute`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_rocm_channels_last_2d_permute",
                    HIP_WAVE14_CHANNELS_LAST_2D_PERMUTE_SRC,
                    &[],
                    grid_1d(numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        } else {
            let mut args = [
                arg_ptr(&mut src_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut src_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut c_u32),
                arg_ptr(&mut d_u32),
                arg_ptr(&mut h_u32),
                arg_ptr(&mut w_u32),
                arg_ptr(&mut eb_u32),
                arg_ptr(&mut dir_i32),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_rocm_channels_last_3d_permute`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_rocm_channels_last_3d_permute",
                    HIP_WAVE14_CHANNELS_LAST_3D_PERMUTE_SRC,
                    &[],
                    grid_1d(numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let src_raw = src_buf.as_buf().read_to_host_bytes()?;
            let mut dst_raw = vec![0u8; numel * elem_bytes];
            for gid in 0..numel {
                let src_elem = if rank == 4 {
                    if to_channels_last {
                        let ci = gid % c;
                        let tmp = gid / c;
                        let wi = tmp % w;
                        let tmp = tmp / w;
                        let hi = tmp % h;
                        let ni = tmp / h;
                        (((ni * c + ci) * h + hi) * w) + wi
                    } else {
                        let wi = gid % w;
                        let tmp = gid / w;
                        let hi = tmp % h;
                        let tmp = tmp / h;
                        let ci = tmp % c;
                        let ni = tmp / c;
                        (((ni * h + hi) * w + wi) * c) + ci
                    }
                } else if to_channels_last {
                    let ci = gid % c;
                    let tmp = gid / c;
                    let wi = tmp % w;
                    let tmp = tmp / w;
                    let hi = tmp % h;
                    let tmp = tmp / h;
                    let di = tmp % d;
                    let ni = tmp / d;
                    ((((ni * c + ci) * d + di) * h + hi) * w) + wi
                } else {
                    let wi = gid % w;
                    let tmp = gid / w;
                    let hi = tmp % h;
                    let tmp = tmp / h;
                    let di = tmp % d;
                    let tmp = tmp / d;
                    let ci = tmp % c;
                    let ni = tmp / c;
                    ((((ni * d + di) * h + hi) * w + wi) * c) + ci
                };
                let sb = (src_off_sz + src_elem) * elem_bytes;
                let db = gid * elem_bytes;
                dst_raw[db..db + elem_bytes].copy_from_slice(&src_raw[sb..sb + elem_bytes]);
            }
            dst_buf.write_from_host_bytes(&dst_raw)?;
        }

        Ok((out_shape, dst_buf))
    }

    // ------------------------------------------------------------------------
    // 4. Arbitrary Rank <= 8 Strided Scatter (`run_as_strided_scatter_rocm`)
    // ------------------------------------------------------------------------

    /// Clones `base` and scatters `src` into the strided view `(size, stride, storage_offset)`
    /// via `fire_rocm_as_strided_scatter` (arbitrary rank `<= 8`, all 17 dtypes).
    pub fn run_as_strided_scatter_rocm(
        &self,
        base: TensorView<'_>,
        src: TensorView<'_>,
        size: &[usize],
        stride: &[usize],
        storage_offset: usize,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_as_strided_scatter_rocm";
        if base.dtype != src.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: base ({}) and src ({}) dtypes must match",
                base.dtype, src.dtype
            )));
        }
        if size.len() != stride.len() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: size len ({}) must equal stride len ({})",
                size.len(),
                stride.len()
            )));
        }
        if size.len() > 8 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: rank {} exceeds ROCm kernel limit of 8",
                size.len()
            )));
        }
        if src.shape.dims() != size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: src shape {} must match size {size:?}",
                src.shape
            )));
        }

        let elem_bytes = base.dtype.byte_size();
        let base_numel = base.shape.checked_numel()?;
        let src_numel = src.shape.checked_numel()?;

        if src_numel > 0 {
            let mut max_pos = storage_offset;
            for (&sz, &st) in size.iter().zip(stride.iter()) {
                if sz > 1 {
                    let span = (sz - 1).checked_mul(st).ok_or_else(|| {
                        FireError::OutOfBounds(format!("{OP}: stride span overflow"))
                    })?;
                    max_pos = max_pos.checked_add(span).ok_or_else(|| {
                        FireError::OutOfBounds(format!("{OP}: target offset overflow"))
                    })?;
                }
            }
            if max_pos >= base_numel {
                return Err(FireError::OutOfBounds(format!(
                    "{OP}: max scattered element index {max_pos} exceeds base numel {base_numel}"
                )));
            }
        }

        let (base_buf, base_off_sz) = self.ensure_contiguous_rocm_w14(base, OP, "base")?;
        let (src_buf, src_off_sz) = self.ensure_contiguous_rocm_w14(src, OP, "src")?;
        let base_bytes = checked_elem_bytes(base_numel, elem_bytes, OP, "dst")?;
        let mut dst_buf = self.pool.alloc_uninit(base_bytes)?;
        if base_numel == 0 {
            return Ok(dst_buf);
        }

        let capturing = is_rocm_capturing(self.ordinal);
        // Step 1: Clone `base` into `dst_buf`. Avoid host-syncing D2D copy during graph capture.
        self.copy_elements_stream_safe(
            base_buf.as_buf(),
            base_off_sz,
            &mut dst_buf,
            base_numel,
            elem_bytes,
            capturing,
            OP,
        )?;

        if src_numel == 0 {
            if is_mock_rocm(self)
                && !capturing
                && (base_off_sz > 0 || base_buf.as_buf().len() != base_bytes)
            {
                let raw = base_buf.as_buf().read_to_host_bytes()?;
                let start = base_off_sz * elem_bytes;
                dst_buf.write_from_host_bytes(&raw[start..start + base_bytes])?;
            }
            return Ok(dst_buf);
        }

        let src_contig_strides = Strides::contiguous(src.shape);
        let mut sz_arr = [0u64; 8];
        let mut ds_arr = [0u64; 8];
        let mut ss_arr = [0u64; 8];
        for i in 0..size.len() {
            sz_arr[i] = checked_u64(size[i], OP, "size")?;
            ds_arr[i] = checked_u64(stride[i], OP, "stride")?;
            ss_arr[i] = checked_u64(src_contig_strides.as_slice()[i], OP, "src_stride")?;
        }

        let mut s_ptr = src_buf.device_ptr();
        let mut d_ptr = dst_buf.device_ptr();
        let mut s_off = checked_u64(src_off_sz, OP, "src_off")?;
        let mut d_off = checked_u64(storage_offset, OP, "dst_off")?;
        let mut d_num = checked_u64(base_numel, OP, "dst_numel")?;
        let mut s_num = checked_u64(src_numel, OP, "src_numel")?;
        let mut rank_u32 = checked_u32(size.len(), OP, "rank")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;

        let mut args = [
            arg_ptr(&mut s_ptr),
            arg_ptr(&mut d_ptr),
            arg_ptr(&mut s_off),
            arg_ptr(&mut d_off),
            arg_ptr(&mut d_num),
            arg_ptr(&mut s_num),
            arg_ptr(&mut rank_u32),
            arg_ptr(&mut eb_u32),
            arg_ptr(&mut sz_arr[0]),
            arg_ptr(&mut sz_arr[1]),
            arg_ptr(&mut sz_arr[2]),
            arg_ptr(&mut sz_arr[3]),
            arg_ptr(&mut sz_arr[4]),
            arg_ptr(&mut sz_arr[5]),
            arg_ptr(&mut sz_arr[6]),
            arg_ptr(&mut sz_arr[7]),
            arg_ptr(&mut ds_arr[0]),
            arg_ptr(&mut ds_arr[1]),
            arg_ptr(&mut ds_arr[2]),
            arg_ptr(&mut ds_arr[3]),
            arg_ptr(&mut ds_arr[4]),
            arg_ptr(&mut ds_arr[5]),
            arg_ptr(&mut ds_arr[6]),
            arg_ptr(&mut ds_arr[7]),
            arg_ptr(&mut ss_arr[0]),
            arg_ptr(&mut ss_arr[1]),
            arg_ptr(&mut ss_arr[2]),
            arg_ptr(&mut ss_arr[3]),
            arg_ptr(&mut ss_arr[4]),
            arg_ptr(&mut ss_arr[5]),
            arg_ptr(&mut ss_arr[6]),
            arg_ptr(&mut ss_arr[7]),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_as_strided_scatter`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_as_strided_scatter",
                HIP_WAVE14_AS_STRIDED_SCATTER_SRC,
                &[],
                grid_1d(src_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) && !capturing {
            let base_raw = base_buf.as_buf().read_to_host_bytes()?;
            let src_raw = src_buf.as_buf().read_to_host_bytes()?;
            let b_start = base_off_sz * elem_bytes;
            let mut dst_raw = base_raw[b_start..b_start + base_bytes].to_vec();
            for gid in 0..src_numel {
                let mut tmp = gid;
                let mut d_pos = storage_offset;
                let mut s_pos = src_off_sz;
                for d in (0..size.len()).rev() {
                    let coord = tmp % size[d];
                    tmp /= size[d];
                    d_pos += coord * stride[d];
                    s_pos += coord * src_contig_strides.as_slice()[d];
                }
                let db = d_pos * elem_bytes;
                let sb = s_pos * elem_bytes;
                dst_raw[db..db + elem_bytes].copy_from_slice(&src_raw[sb..sb + elem_bytes]);
            }
            dst_buf.write_from_host_bytes(&dst_raw)?;
        }

        Ok(dst_buf)
    }

    // ------------------------------------------------------------------------
    // 5. Conv TBC Forward (`run_conv_tbc_fwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes `conv_tbc` forward on ROCm via `fire_rocm_conv_tbc_fwd_f32`.
    ///
    /// Shapes: `input [T_in, B, C_in]`, `weight [K, C_in, C_out]`, optional `bias [C_out]`.
    pub fn run_conv_tbc_fwd_rocm(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        pad: usize,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_conv_tbc_fwd_rocm";
        require_f32(&input, OP, "input")?;
        require_f32(&weight, OP, "weight")?;
        if input.shape.rank() != 3 || weight.shape.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: input [T, B, Cin] and weight [K, Cin, Cout] must be 3D, got {} and {}",
                input.shape, weight.shape
            )));
        }
        let id = input.shape.dims();
        let wd = weight.shape.dims();
        let (t_in, batch, c_in) = (id[0], id[1], id[2]);
        let (k_size, w_cin, c_out) = (wd[0], wd[1], wd[2]);
        if c_in != w_cin || k_size == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: channel mismatch ({c_in} vs {w_cin}) or zero kernel width ({k_size})"
            )));
        }
        let padded_plus_one = pad
            .checked_mul(2)
            .and_then(|p2| t_in.checked_add(p2))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: padded T overflow")))?;
        if padded_plus_one < k_size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: padded input length {} < kernel width {k_size}",
                padded_plus_one - 1
            )));
        }
        let t_out = padded_plus_one - k_size;
        let out_shape = Shape::try_new(&[t_out, batch, c_out])?;

        let (in_buf, in_off_sz) = self.ensure_contiguous_rocm_w14(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_rocm_w14(weight, OP, "weight")?;
        let (b_ref, b_off_sz) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            if bv.shape.rank() != 1 || bv.shape.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: bias must have shape [{c_out}], got {}",
                    bv.shape
                )));
            }
            let (buf, off) = self.ensure_contiguous_rocm_w14(bv, OP, "bias")?;
            (Some(buf), off)
        } else {
            (None, 0)
        };

        let out_numel = out_shape.checked_numel()?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf));
        }

        let mut in_ptr = in_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut out_ptr = out_buf.device_ptr();
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut ti_u32 = checked_u32(t_in, OP, "t_in")?;
        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut cin_u32 = checked_u32(c_in, OP, "c_in")?;
        let mut k_u32 = checked_u32(k_size, OP, "k_size")?;
        let mut cout_u32 = checked_u32(c_out, OP, "c_out")?;
        let mut to_u32 = checked_u32(t_out, OP, "t_out")?;
        let mut pad_u32 = checked_u32(pad, OP, "pad")?;

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut ti_u32),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut cin_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut cout_u32),
            arg_ptr(&mut to_u32),
            arg_ptr(&mut pad_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_conv_tbc_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_conv_tbc_fwd_f32",
                HIP_WAVE14_CONV_TBC_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(in_buf.as_buf(), in_off_sz, input.shape.checked_numel()?)?;
            let wv = read_f32_slice(w_buf.as_buf(), w_off_sz, weight.shape.checked_numel()?)?;
            let bv = match &b_ref {
                Some(br) => Some(read_f32_slice(br.as_buf(), b_off_sz, c_out)?),
                None => None,
            };
            let mut ov = vec![0.0f32; out_numel];
            for to in 0..t_out {
                for b in 0..batch {
                    for oc in 0..c_out {
                        let mut acc = bv.as_ref().map_or(0.0f32, |v| v[oc]);
                        for k in 0..k_size {
                            let ti = (to + k) as isize - pad as isize;
                            if ti < 0 || ti >= t_in as isize {
                                continue;
                            }
                            let x_base = (ti as usize * batch + b) * c_in;
                            let w_base = k * c_in * c_out + oc;
                            for ic in 0..c_in {
                                acc += xv[x_base + ic] * wv[w_base + ic * c_out];
                            }
                        }
                        ov[(to * batch + b) * c_out + oc] = acc;
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok((out_shape, out_buf))
    }

    // ------------------------------------------------------------------------
    // 6. Conv TBC Backward (`run_conv_tbc_bwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes atomic-free `conv_tbc` backward `(grad_input, grad_weight, Option<grad_bias>)`
    /// on ROCm via `fire_rocm_conv_tbc_bwd_f32`.
    pub fn run_conv_tbc_bwd_rocm(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        has_bias: bool,
        pad: usize,
    ) -> FireResult<(RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_conv_tbc_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&input, OP, "input")?;
        require_f32(&weight, OP, "weight")?;
        if grad_out.shape.rank() != 3 || input.shape.rank() != 3 || weight.shape.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out, input, and weight must all be 3D"
            )));
        }
        let id = input.shape.dims();
        let wd = weight.shape.dims();
        let gd = grad_out.shape.dims();
        let (t_in, batch, c_in) = (id[0], id[1], id[2]);
        let (k_size, w_cin, c_out) = (wd[0], wd[1], wd[2]);
        let padded_plus_one = pad
            .checked_mul(2)
            .and_then(|p2| t_in.checked_add(p2))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: padded T overflow")))?;
        if c_in != w_cin || k_size == 0 || padded_plus_one < k_size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible shapes grad_out={}, input={}, weight={}",
                grad_out.shape, input.shape, weight.shape
            )));
        }
        let t_out = padded_plus_one - k_size;
        if gd != [t_out, batch, c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible shapes grad_out={}, input={}, weight={}",
                grad_out.shape, input.shape, weight.shape
            )));
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_rocm_w14(grad_out, OP, "grad_out")?;
        let (in_buf, in_off_sz) = self.ensure_contiguous_rocm_w14(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_rocm_w14(weight, OP, "weight")?;

        let in_numel = input.shape.checked_numel()?;
        let w_numel = weight.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;

        let gx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(in_numel, 4, OP, "grad_input")?)?;
        let gw_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(w_numel, 4, OP, "grad_weight")?)?;
        let gb_buf = if has_bias {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(c_out, 4, OP, "grad_bias")?)?,
            )
        } else {
            None
        };

        let mut go_ptr = go_buf.device_ptr();
        let mut in_ptr = in_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut ti_u32 = checked_u32(t_in, OP, "t_in")?;
        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut cin_u32 = checked_u32(c_in, OP, "c_in")?;
        let mut k_u32 = checked_u32(k_size, OP, "k_size")?;
        let mut cout_u32 = checked_u32(c_out, OP, "c_out")?;
        let mut to_u32 = checked_u32(t_out, OP, "t_out")?;
        let mut pad_u32 = checked_u32(pad, OP, "pad")?;

        for (mode_val, dst_ptr_opt, count) in [
            (0u32, Some(gx_buf.device_ptr()), in_numel),
            (1u32, Some(gw_buf.device_ptr()), w_numel),
            (2u32, gb_buf.as_ref().map(RocmBuffer::device_ptr), c_out),
        ] {
            let Some(mut dst_ptr) = dst_ptr_opt else {
                continue;
            };
            if count == 0 {
                continue;
            }
            let mut mode = mode_val;
            let mut args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut in_ptr),
                arg_ptr(&mut w_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut in_off),
                arg_ptr(&mut w_off),
                arg_ptr(&mut ti_u32),
                arg_ptr(&mut b_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut k_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut to_u32),
                arg_ptr(&mut pad_u32),
                arg_ptr(&mut mode),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_rocm_conv_tbc_bwd_f32`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_rocm_conv_tbc_bwd_f32",
                    HIP_WAVE14_CONV_TBC_BWD_F32_SRC,
                    &[],
                    grid_1d(count, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, go_numel)?;
            let xv = read_f32_slice(in_buf.as_buf(), in_off_sz, in_numel)?;
            let wv = read_f32_slice(w_buf.as_buf(), w_off_sz, w_numel)?;

            let mut gx = vec![0.0f32; in_numel];
            for ti in 0..t_in {
                for b in 0..batch {
                    for ic in 0..c_in {
                        let mut acc = 0.0f32;
                        for k in 0..k_size {
                            let to = (ti + pad) as isize - k as isize;
                            if to < 0 || to >= t_out as isize {
                                continue;
                            }
                            let go_base = (to as usize * batch + b) * c_out;
                            let w_base = (k * c_in + ic) * c_out;
                            for oc in 0..c_out {
                                acc += gov[go_base + oc] * wv[w_base + oc];
                            }
                        }
                        gx[(ti * batch + b) * c_in + ic] = acc;
                    }
                }
            }
            gx_buf.write_from_host_bytes(&f32_to_le_bytes(&gx))?;

            let mut gw = vec![0.0f32; w_numel];
            for k in 0..k_size {
                for ic in 0..c_in {
                    for oc in 0..c_out {
                        let mut acc = 0.0f32;
                        for to in 0..t_out {
                            let ti = (to + k) as isize - pad as isize;
                            if ti < 0 || ti >= t_in as isize {
                                continue;
                            }
                            for b in 0..batch {
                                acc += xv[(ti as usize * batch + b) * c_in + ic]
                                    * gov[(to * batch + b) * c_out + oc];
                            }
                        }
                        gw[(k * c_in + ic) * c_out + oc] = acc;
                    }
                }
            }
            gw_buf.write_from_host_bytes(&f32_to_le_bytes(&gw))?;

            if let Some(ref gb) = gb_buf {
                let mut gbv = vec![0.0f32; c_out];
                for to in 0..t_out {
                    for b in 0..batch {
                        for (oc, slot) in gbv.iter_mut().enumerate() {
                            *slot += gov[(to * batch + b) * c_out + oc];
                        }
                    }
                }
                gb.write_from_host_bytes(&f32_to_le_bytes(&gbv))?;
            }
        }

        Ok((gx_buf, gw_buf, gb_buf))
    }

    // ------------------------------------------------------------------------
    // 7. Fractional Max Pool 2D Forward (`run_fractional_max_pool2d_fwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes 2D fractional max pooling forward via `fire_rocm_fractional_max_pool2d_fwd_f32`.
    ///
    /// Returns `(out_shape, out_buf [F32], indices_buf [I64])`.
    pub fn run_fractional_max_pool2d_fwd_rocm(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        output_size: [usize; 2],
        random_samples: TensorView<'_>,
    ) -> FireResult<(Shape, RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_fractional_max_pool2d_fwd_rocm";
        require_f32(&x, OP, "x")?;
        require_f32(&random_samples, OP, "random_samples")?;
        let (unbatched, n, c, h_in, w_in) = match x.shape.rank() {
            3 => (
                true,
                1,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
            ),
            4 => (
                false,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape
                )));
            }
        };
        let (kh, kw) = (kernel_size[0], kernel_size[1]);
        let (h_out, w_out) = (output_size[0], output_size[1]);
        if kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: kernel_size and output_size must be positive"
            )));
        }
        if h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: output_size + kernel_size - 1 exceeds input ({h_in}, {w_in})"
            )));
        }
        let rs_ok = if unbatched {
            random_samples.shape.dims() == [c, 2] || random_samples.shape.dims() == [1, c, 2]
        } else {
            random_samples.shape.dims() == [n, c, 2]
        };
        if !rs_ok {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: random_samples shape {} incompatible with (N={n}, C={c}, 2)",
                random_samples.shape
            )));
        }

        let out_shape = if unbatched {
            Shape::try_new(&[c, h_out, w_out])?
        } else {
            Shape::try_new(&[n, c, h_out, w_out])?
        };
        let planes = n * c;
        let out_numel = out_shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let (rs_buf, rs_off_sz) =
            self.ensure_contiguous_rocm_w14(random_samples, OP, "random_samples")?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let idx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "indices")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf, idx_buf));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut rs_ptr = rs_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut rs_off = checked_u64(rs_off_sz, OP, "rs_off")?;
        let mut p_u32 = checked_u32(planes, OP, "planes")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut kh_u32 = checked_u32(kh, OP, "kh")?;
        let mut kw_u32 = checked_u32(kw, OP, "kw")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut rs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rs_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_fractional_max_pool2d_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_fractional_max_pool2d_fwd_f32",
                HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, x.shape.checked_numel()?)?;
            let rsv = read_f32_slice(rs_buf.as_buf(), rs_off_sz, planes * 2)?;
            let mut ov = vec![0.0f32; out_numel];
            let mut iv = vec![0i64; out_numel];
            let in_hw = h_in * w_in;
            let out_hw = h_out * w_out;
            for p in 0..planes {
                let u_w = rsv[p * 2];
                let u_h = rsv[p * 2 + 1];
                let in_base = p * in_hw;
                let out_base = p * out_hw;
                for oh in 0..h_out {
                    let h0 = frac_pool_start_host(u_h, oh, h_in, h_out, kh);
                    for ow in 0..w_out {
                        let w0 = frac_pool_start_host(u_w, ow, w_in, w_out, kw);
                        let mut best_val = f32::NEG_INFINITY;
                        let mut best_idx = (h0 * w_in + w0) as i64;
                        let mut first = true;
                        for ih in h0..(h0 + kh) {
                            for iw in w0..(w0 + kw) {
                                let flat = ih * w_in + iw;
                                let v = xv[in_base + flat];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat as i64;
                                    first = false;
                                }
                            }
                        }
                        let o_pos = out_base + oh * w_out + ow;
                        ov[o_pos] = best_val;
                        iv[o_pos] = best_idx;
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            idx_buf.write_from_host_bytes(&i64_to_le_bytes(&iv))?;
        }

        Ok((out_shape, out_buf, idx_buf))
    }

    // ------------------------------------------------------------------------
    // 8. Fractional Max Pool 2D Backward (`run_fractional_max_pool2d_bwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes 2D fractional max pooling backward via `fire_rocm_fractional_max_pool2d_bwd_f32`.
    pub fn run_fractional_max_pool2d_bwd_rocm(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_fractional_max_pool2d_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        if indices.dtype != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: indices must have dtype I64, got {}",
                indices.dtype
            )));
        }
        if grad_out.shape != indices.shape || grad_out.shape.rank() != input_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}), indices ({}), input_shape ({input_shape}) mismatch",
                grad_out.shape, indices.shape
            )));
        }
        let _ = input_shape.checked_numel()?;
        let _ = grad_out.shape.checked_numel()?;
        let in_d = input_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, in_spatial, out_spatial) = match input_shape.rank() {
            3 => {
                if go_d[0] != in_d[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out leading channel dim ({}) must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (in_d[0], in_d[1] * in_d[2], go_d[1] * go_d[2])
            }
            4 => {
                if go_d[0] != in_d[0] || go_d[1] != in_d[1] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out leading [N, C] dims ({}) must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (in_d[0] * in_d[1], in_d[2] * in_d[3], go_d[2] * go_d[3])
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 3D or 4D input_shape, got {input_shape}"
                )));
            }
        };
        self.run_fractional_max_pool_bwd_common(
            grad_out,
            indices,
            input_shape,
            planes,
            in_spatial,
            out_spatial,
            OP,
        )
    }

    // ------------------------------------------------------------------------
    // 9. Fractional Max Pool 3D Forward (`run_fractional_max_pool3d_fwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes 3D fractional max pooling forward via `fire_rocm_fractional_max_pool3d_fwd_f32`.
    ///
    /// Returns `(out_shape, out_buf [F32], indices_buf [I64])`.
    pub fn run_fractional_max_pool3d_fwd_rocm(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 3],
        output_size: [usize; 3],
        random_samples: TensorView<'_>,
    ) -> FireResult<(Shape, RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_fractional_max_pool3d_fwd_rocm";
        require_f32(&x, OP, "x")?;
        require_f32(&random_samples, OP, "random_samples")?;
        let (unbatched, n, c, d_in, h_in, w_in) = match x.shape.rank() {
            4 => (
                true,
                1,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
            ),
            5 => (
                false,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
                x.shape.dims()[4],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    x.shape
                )));
            }
        };
        let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
        let (d_out, h_out, w_out) = (output_size[0], output_size[1], output_size[2]);
        if kd == 0 || kh == 0 || kw == 0 || d_out == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: kernel_size and output_size must be positive"
            )));
        }
        if d_in < kd + d_out - 1 || h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: output_size + kernel_size - 1 exceeds input ({d_in}, {h_in}, {w_in})"
            )));
        }
        let rs_ok = if unbatched {
            random_samples.shape.dims() == [c, 3] || random_samples.shape.dims() == [1, c, 3]
        } else {
            random_samples.shape.dims() == [n, c, 3]
        };
        if !rs_ok {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: random_samples shape {} incompatible with (N={n}, C={c}, 3)",
                random_samples.shape
            )));
        }

        let out_shape = if unbatched {
            Shape::try_new(&[c, d_out, h_out, w_out])?
        } else {
            Shape::try_new(&[n, c, d_out, h_out, w_out])?
        };
        let planes = n * c;
        let out_numel = out_shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let (rs_buf, rs_off_sz) =
            self.ensure_contiguous_rocm_w14(random_samples, OP, "random_samples")?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let idx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "indices")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf, idx_buf));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut rs_ptr = rs_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut rs_off = checked_u64(rs_off_sz, OP, "rs_off")?;
        let mut p_u32 = checked_u32(planes, OP, "planes")?;
        let mut din_u32 = checked_u32(d_in, OP, "d_in")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut dout_u32 = checked_u32(d_out, OP, "d_out")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut kd_u32 = checked_u32(kd, OP, "kd")?;
        let mut kh_u32 = checked_u32(kh, OP, "kh")?;
        let mut kw_u32 = checked_u32(kw, OP, "kw")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut rs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rs_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut din_u32),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut dout_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut kd_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_fractional_max_pool3d_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_fractional_max_pool3d_fwd_f32",
                HIP_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, x.shape.checked_numel()?)?;
            let rsv = read_f32_slice(rs_buf.as_buf(), rs_off_sz, planes * 3)?;
            let mut ov = vec![0.0f32; out_numel];
            let mut iv = vec![0i64; out_numel];
            let in_hw = h_in * w_in;
            let in_dhw = d_in * in_hw;
            let out_dhw = d_out * h_out * w_out;
            for p in 0..planes {
                let u_d = rsv[p * 3];
                let u_h = rsv[p * 3 + 1];
                let u_w = rsv[p * 3 + 2];
                let in_base = p * in_dhw;
                let out_base = p * out_dhw;
                for od in 0..d_out {
                    let d0 = frac_pool_start_host(u_d, od, d_in, d_out, kd);
                    for oh in 0..h_out {
                        let h0 = frac_pool_start_host(u_h, oh, h_in, h_out, kh);
                        for ow in 0..w_out {
                            let w0 = frac_pool_start_host(u_w, ow, w_in, w_out, kw);
                            let mut best_val = f32::NEG_INFINITY;
                            let mut best_idx = (d0 * in_hw + h0 * w_in + w0) as i64;
                            let mut first = true;
                            for id in d0..(d0 + kd) {
                                for ih in h0..(h0 + kh) {
                                    for iw in w0..(w0 + kw) {
                                        let flat = id * in_hw + ih * w_in + iw;
                                        let v = xv[in_base + flat];
                                        if first || v > best_val || v.is_nan() {
                                            best_val = v;
                                            best_idx = flat as i64;
                                            first = false;
                                        }
                                    }
                                }
                            }
                            let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                            ov[o_pos] = best_val;
                            iv[o_pos] = best_idx;
                        }
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            idx_buf.write_from_host_bytes(&i64_to_le_bytes(&iv))?;
        }

        Ok((out_shape, out_buf, idx_buf))
    }

    // ------------------------------------------------------------------------
    // 10. Fractional Max Pool 3D Backward (`run_fractional_max_pool3d_bwd_rocm`)
    // ------------------------------------------------------------------------

    /// Executes 3D fractional max pooling backward via `fire_rocm_fractional_max_pool2d_bwd_f32`.
    pub fn run_fractional_max_pool3d_bwd_rocm(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_fractional_max_pool3d_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        if indices.dtype != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: indices must have dtype I64, got {}",
                indices.dtype
            )));
        }
        if grad_out.shape != indices.shape || grad_out.shape.rank() != input_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}), indices ({}), input_shape ({input_shape}) mismatch",
                grad_out.shape, indices.shape
            )));
        }
        let _ = input_shape.checked_numel()?;
        let _ = grad_out.shape.checked_numel()?;
        let in_d = input_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, in_spatial, out_spatial) = match input_shape.rank() {
            4 => {
                if go_d[0] != in_d[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out leading channel dim ({}) must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    in_d[0],
                    in_d[1] * in_d[2] * in_d[3],
                    go_d[1] * go_d[2] * go_d[3],
                )
            }
            5 => {
                if go_d[0] != in_d[0] || go_d[1] != in_d[1] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out leading [N, C] dims ({}) must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    in_d[0] * in_d[1],
                    in_d[2] * in_d[3] * in_d[4],
                    go_d[2] * go_d[3] * go_d[4],
                )
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 4D or 5D input_shape, got {input_shape}"
                )));
            }
        };
        self.run_fractional_max_pool_bwd_common(
            grad_out,
            indices,
            input_shape,
            planes,
            in_spatial,
            out_spatial,
            OP,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fractional_max_pool_bwd_common(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
        planes: usize,
        in_spatial: usize,
        out_spatial: usize,
        op: &str,
    ) -> FireResult<RocmBuffer> {
        let in_numel = input_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_rocm_w14(grad_out, op, "grad_out")?;
        let (idx_buf, idx_off_sz) = self.ensure_contiguous_rocm_w14(indices, op, "indices")?;
        let gi_buf = self.alloc_zeroed_f32_stream_safe(in_numel, op)?;
        if in_numel == 0 || out_numel == 0 {
            return Ok(gi_buf);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut gi_ptr = gi_buf.device_ptr();
        let mut go_off = checked_u64(go_off_sz, op, "go_off")?;
        let mut idx_off = checked_u64(idx_off_sz, op, "idx_off")?;
        let mut p_u32 = checked_u32(planes, op, "planes")?;
        let mut in_sp = checked_u64(in_spatial, op, "in_spatial")?;
        let mut out_sp = checked_u64(out_spatial, op, "out_spatial")?;

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut in_sp),
            arg_ptr(&mut out_sp),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_fractional_max_pool2d_bwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_fractional_max_pool2d_bwd_f32",
                HIP_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
                &[],
                grid_1d(out_numel, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, out_numel)?;
            let idxv = read_i64_slice(idx_buf.as_buf(), idx_off_sz, out_numel)?;
            let mut gi = vec![0.0f32; in_numel];
            for gid in 0..out_numel {
                let p = gid / out_spatial;
                let idx = idxv[gid];
                if idx >= 0 && (idx as usize) < in_spatial {
                    gi[p * in_spatial + idx as usize] += gov[gid];
                }
            }
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&gi))?;
        }

        Ok(gi_buf)
    }

    // ------------------------------------------------------------------------
    // 11. Block Sparse Row SpMM (`run_bsr_spmm_rocm`)
    // ------------------------------------------------------------------------

    /// Executes Block CSR SpMM `C [M, N] = A_bsr [M, K] @ B [K, N]` via `fire_rocm_bsr_spmm_f32`.
    pub fn run_bsr_spmm_rocm(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        dense_b: TensorView<'_>,
        m: usize,
        k: usize,
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_bsr_spmm_rocm";
        let crow_is_i64 = require_index_dtype(&crow_indices, OP, "crow_indices")?;
        let col_is_i64 = require_index_dtype(&col_indices, OP, "col_indices")?;
        if crow_is_i64 != col_is_i64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: crow_indices ({}) and col_indices ({}) must share dtype",
                crow_indices.dtype, col_indices.dtype
            )));
        }
        require_f32(&values, OP, "values")?;
        require_f32(&dense_b, OP, "dense_b")?;
        if values.shape.rank() != 3 || dense_b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: values must be 3D [nnzb, br, bc] and dense_b 2D [K, N], got {} and {}",
                values.shape, dense_b.shape
            )));
        }
        let vd = values.shape.dims();
        let bd = dense_b.shape.dims();
        let (nnzb, br, bc) = (vd[0], vd[1], vd[2]);
        let (kb_dense, n) = (bd[0], bd[1]);
        if br == 0 || bc == 0 || !m.is_multiple_of(br) || !k.is_multiple_of(bc) || kb_dense != k {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid BSR block/matrix dims m={m}, k={k}, br={br}, bc={bc}, dense_b={}",
                dense_b.shape
            )));
        }
        let mb = m / br;
        let kb = k / bc;
        if crow_indices.shape.dims() != [mb + 1] || col_indices.shape.dims() != [nnzb] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: crow ({}) or col ({}) shape mismatch (expected [{}], [{nnzb}])",
                crow_indices.shape,
                col_indices.shape,
                mb + 1
            )));
        }

        let out_shape = Shape::try_new(&[m, n])?;
        let out_numel = out_shape.checked_numel()?;
        let (crow_buf, crow_off_sz) =
            self.ensure_contiguous_rocm_w14(crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) =
            self.ensure_contiguous_rocm_w14(col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_rocm_w14(values, OP, "values")?;
        let (b_buf, b_off_sz) = self.ensure_contiguous_rocm_w14(dense_b, OP, "dense_b")?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf));
        }

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut br_u32 = checked_u32(br, OP, "br")?;
        let mut bc_u32 = checked_u32(bc, OP, "bc")?;
        let mut nnzb_u64 = checked_u64(nnzb, OP, "nnzb")?;
        let mut idx_i64 = i32::from(crow_is_i64);

        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut br_u32),
            arg_ptr(&mut bc_u32),
            arg_ptr(&mut nnzb_u64),
            arg_ptr(&mut idx_i64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_bsr_spmm_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_bsr_spmm_f32",
                HIP_WAVE14_BSR_SPMM_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let crow = read_idx_as_i64(crow_buf.as_buf(), crow_off_sz, mb + 1, crow_is_i64)?;
            let cols = read_idx_as_i64(col_buf.as_buf(), col_off_sz, nnzb, col_is_i64)?;
            let vals = read_f32_slice(val_buf.as_buf(), val_off_sz, nnzb * br * bc)?;
            let bv = read_f32_slice(b_buf.as_buf(), b_off_sz, k * n)?;
            let mut ov = vec![0.0f32; out_numel];
            let blk_elems = br * bc;
            for row in 0..m {
                let br_idx = row / br;
                let r_in = row % br;
                let rs = crow[br_idx].max(0) as usize;
                let re = (crow[br_idx + 1].max(0) as usize).max(rs).min(nnzb);
                for col in 0..n {
                    let mut acc = 0.0f32;
                    for (b_idx, &cb_raw) in cols.iter().enumerate().take(re).skip(rs) {
                        if cb_raw < 0 || (cb_raw as usize) >= kb {
                            continue;
                        }
                        let k_base = (cb_raw as usize) * bc;
                        let v_base = b_idx * blk_elems + r_in * bc;
                        for c_in in 0..bc {
                            acc += vals[v_base + c_in] * bv[(k_base + c_in) * n + col];
                        }
                    }
                    ov[row * n + col] = acc;
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok((out_shape, out_buf))
    }

    // ------------------------------------------------------------------------
    // 12. Sampled AddMM CSR / SDDMM (`run_sampled_addmm_csr_rocm`)
    // ------------------------------------------------------------------------

    /// Executes CSR SDDMM `out_vals = alpha * (mat1 @ mat2)[csr] + beta * vals` via
    /// `fire_rocm_sampled_addmm_csr_f32`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sampled_addmm_csr_rocm(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        alpha: f32,
        beta: f32,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_sampled_addmm_csr_rocm";
        let crow_is_i64 = require_index_dtype(&crow_indices, OP, "crow_indices")?;
        let col_is_i64 = require_index_dtype(&col_indices, OP, "col_indices")?;
        if crow_is_i64 != col_is_i64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: crow_indices ({}) and col_indices ({}) must share dtype",
                crow_indices.dtype, col_indices.dtype
            )));
        }
        require_f32(&values, OP, "values")?;
        require_f32(&mat1, OP, "mat1")?;
        require_f32(&mat2, OP, "mat2")?;
        if !alpha.is_finite() || !beta.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: alpha ({alpha}) and beta ({beta}) must be finite"
            )));
        }
        if mat1.shape.rank() != 2 || mat2.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: mat1 and mat2 must be 2D, got {} and {}",
                mat1.shape, mat2.shape
            )));
        }
        let m = mat1.shape.dims()[0];
        let k = mat1.shape.dims()[1];
        let k2 = mat2.shape.dims()[0];
        let n = mat2.shape.dims()[1];
        if k != k2 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: inner dim mismatch mat1={} vs mat2={}",
                mat1.shape, mat2.shape
            )));
        }
        if crow_indices.shape.dims() != [m + 1]
            || col_indices.shape.rank() != 1
            || values.shape != col_indices.shape
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid CSR shapes crow={}, col={}, values={}",
                crow_indices.shape, col_indices.shape, values.shape
            )));
        }
        let nnz = values.shape.dims()[0];
        if nnz > 0 && (m == 0 || n == 0) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: non-zero CSR nnz ({nnz}) invalid for empty matrix shape [{m}, {n}]"
            )));
        }

        let (crow_buf, crow_off_sz) =
            self.ensure_contiguous_rocm_w14(crow_indices, OP, "crow_indices")?;
        let (col_buf, col_off_sz) =
            self.ensure_contiguous_rocm_w14(col_indices, OP, "col_indices")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_rocm_w14(values, OP, "values")?;
        let (m1_buf, m1_off_sz) = self.ensure_contiguous_rocm_w14(mat1, OP, "mat1")?;
        let (m2_buf, m2_off_sz) = self.ensure_contiguous_rocm_w14(mat2, OP, "mat2")?;

        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(nnz, 4, OP, "out_values")?)?;
        if nnz == 0 {
            return Ok(out_buf);
        }

        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut m1_ptr = m1_buf.device_ptr();
        let mut m2_ptr = m2_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut m1_off = checked_u64(m1_off_sz, OP, "m1_off")?;
        let mut m2_off = checked_u64(m2_off_sz, OP, "m2_off")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let mut alpha_f = alpha;
        let mut beta_f = beta;
        let mut idx_i64 = i32::from(crow_is_i64);

        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut m1_ptr),
            arg_ptr(&mut m2_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut m1_off),
            arg_ptr(&mut m2_off),
            arg_ptr(&mut m_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut nnz_u64),
            arg_ptr(&mut alpha_f),
            arg_ptr(&mut beta_f),
            arg_ptr(&mut idx_i64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_sampled_addmm_csr_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_sampled_addmm_csr_f32",
                HIP_WAVE14_SAMPLED_ADDMM_CSR_F32_SRC,
                &[],
                grid_1d(nnz, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let crow = read_idx_as_i64(crow_buf.as_buf(), crow_off_sz, m + 1, crow_is_i64)?;
            let cols = read_idx_as_i64(col_buf.as_buf(), col_off_sz, nnz, col_is_i64)?;
            let vals = read_f32_slice(val_buf.as_buf(), val_off_sz, nnz)?;
            let m1v = read_f32_slice(m1_buf.as_buf(), m1_off_sz, m * k)?;
            let m2v = read_f32_slice(m2_buf.as_buf(), m2_off_sz, k * n)?;
            let mut ov = vec![0.0f32; nnz];
            for nz in 0..nnz {
                let mut lo = 0usize;
                let mut hi = m;
                while lo + 1 < hi {
                    let mid = lo + ((hi - lo) >> 1);
                    if crow[mid] <= nz as i64 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let row = lo;
                let col_raw = cols[nz];
                let mut dot = 0.0f32;
                if alpha != 0.0f32 && col_raw >= 0 && (col_raw as usize) < n {
                    let col = col_raw as usize;
                    for kk in 0..k {
                        dot += m1v[row * k + kk] * m2v[kk * n + col];
                    }
                }
                let a_term = if alpha == 0.0f32 { 0.0f32 } else { alpha * dot };
                let b_term = if beta == 0.0f32 {
                    0.0f32
                } else {
                    beta * vals[nz]
                };
                ov[nz] = a_term + b_term;
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok(out_buf)
    }

    // ------------------------------------------------------------------------
    // 13-16. Threshold & RReLU Forward/Backward (`fire_rocm_rrelu_threshold_f32`)
    // ------------------------------------------------------------------------

    /// Executes `threshold` forward (`x > threshold ? x : value`) via `fire_rocm_rrelu_threshold_f32`.
    pub fn run_threshold_fwd_rocm(
        &self,
        x: TensorView<'_>,
        threshold: f32,
        value: f32,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_threshold_fwd_rocm";
        require_f32(&x, OP, "x")?;
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: threshold ({threshold}) and value ({value}) must be finite"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "out")?)?;
        if numel == 0 {
            return Ok(out_buf);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut null_ptr: HipDevicePtr = ptr::null_mut();
        let mut out_ptr = out_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = RocmRreluThresholdMode::ThresholdFwd.code();
        let mut p0 = threshold;
        let mut p1 = value;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_rrelu_threshold_f32",
                HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let ov: Vec<f32> = xv
                .into_iter()
                .map(|v| if v > threshold { v } else { value })
                .collect();
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }
        Ok(out_buf)
    }

    /// Executes `threshold` backward (`x > threshold ? grad_out : 0.0`) via
    /// `fire_rocm_rrelu_threshold_f32`.
    pub fn run_threshold_bwd_rocm(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        threshold: f32,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_threshold_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&x, OP, "x")?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and x ({}) shapes must match",
                grad_out.shape, x.shape
            )));
        }
        if !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: threshold ({threshold}) must be finite"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_rocm_w14(grad_out, OP, "grad_out")?;
        let gi_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "grad_in")?)?;
        if numel == 0 {
            return Ok(gi_buf);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut go_ptr = go_buf.device_ptr();
        let mut null_ptr: HipDevicePtr = ptr::null_mut();
        let mut gi_ptr = gi_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut zero_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = RocmRreluThresholdMode::ThresholdBwd.code();
        let mut p0 = threshold;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut go_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_rrelu_threshold_f32",
                HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, numel)?;
            let giv: Vec<f32> = xv
                .iter()
                .zip(gov.iter())
                .map(|(&v, &g)| if v > threshold { g } else { 0.0f32 })
                .collect();
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&giv))?;
        }
        Ok(gi_buf)
    }

    /// Executes `rrelu` forward via `fire_rocm_rrelu_threshold_f32`.
    ///
    /// Returns `(out_buf, noise_buf)` where `noise_buf` holds the exact per-element negative slope
    /// applied so [`Self::run_rrelu_bwd_rocm`] computes exact gradients.
    pub fn run_rrelu_fwd_rocm(
        &self,
        x: TensorView<'_>,
        lower: f32,
        upper: f32,
        training: bool,
        seed: u64,
        provided_noise: Option<TensorView<'_>>,
    ) -> FireResult<(RocmBuffer, RocmBuffer)> {
        const OP: &str = "RocmContext::run_rrelu_fwd_rocm";
        require_f32(&x, OP, "x")?;
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let (prov_ref, prov_off_sz) = if let Some(nv) = provided_noise {
            require_f32(&nv, OP, "provided_noise")?;
            if nv.shape != x.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: provided_noise shape {} must match x {}",
                    nv.shape, x.shape
                )));
            }
            let (b, off) = self.ensure_contiguous_rocm_w14(nv, OP, "provided_noise")?;
            (Some(b), off)
        } else {
            (None, 0)
        };

        let bytes = checked_elem_bytes(numel, 4, OP, "out")?;
        let out_buf = self.pool.alloc_uninit(bytes)?;
        let mut noise_buf = self.pool.alloc_uninit(bytes)?;
        if numel == 0 {
            return Ok((out_buf, noise_buf));
        }

        let capturing = is_rocm_capturing(self.ordinal);
        let use_prov = training && lower < upper && prov_ref.is_some();
        if use_prov {
            if let Some(ref pref) = prov_ref {
                self.copy_elements_stream_safe(
                    pref.as_buf(),
                    prov_off_sz,
                    &mut noise_buf,
                    numel,
                    4,
                    capturing,
                    OP,
                )?;
            }
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut null_ptr: HipDevicePtr = ptr::null_mut();
        let mut noise_ptr = noise_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut zero_off = 0u64;
        let mut n_off = 0u64;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = RocmRreluThresholdMode::RreluFwd.code();
        let mut p0 = lower;
        let mut p1 = upper;
        let mut train_i32 = i32::from(training);
        let mut use_prov_i32 = i32::from(use_prov);
        let mut seed_u64 = seed;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut null_ptr),
            arg_ptr(&mut noise_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut zero_off),
            arg_ptr(&mut n_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train_i32),
            arg_ptr(&mut use_prov_i32),
            arg_ptr(&mut seed_u64),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_rrelu_threshold_f32",
                HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let prov_v = if use_prov {
                match &prov_ref {
                    Some(pr) => Some(read_f32_slice(pr.as_buf(), prov_off_sz, numel)?),
                    None => None,
                }
            } else {
                None
            };
            let mut ov = vec![0.0f32; numel];
            let mut nv = vec![0.0f32; numel];
            let mid = 0.5f32 * (lower + upper);
            for i in 0..numel {
                let v = xv[i];
                if v > 0.0f32 {
                    ov[i] = v;
                    nv[i] = prov_v.as_ref().map_or(1.0f32, |p| p[i]);
                } else {
                    let slope = if !training || lower == upper {
                        mid
                    } else if let Some(ref p) = prov_v {
                        p[i]
                    } else {
                        splitmix_uniform_host(seed, i as u64, lower, upper)
                    };
                    ov[i] = v * slope;
                    nv[i] = slope;
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            noise_buf.write_from_host_bytes(&f32_to_le_bytes(&nv))?;
        }

        Ok((out_buf, noise_buf))
    }

    /// Executes `rrelu` backward via `fire_rocm_rrelu_threshold_f32` using saved `noise`
    /// (or midpoint slope `0.5 * (lower + upper)` when `noise` is `None`).
    pub fn run_rrelu_bwd_rocm(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        noise: Option<TensorView<'_>>,
        lower: f32,
        upper: f32,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_rrelu_bwd_rocm";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&x, OP, "x")?;
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}) and x ({}) shapes must match",
                grad_out.shape, x.shape
            )));
        }
        if !lower.is_finite() || !upper.is_finite() || lower > upper {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: requires finite lower <= upper, got lower={lower}, upper={upper}"
            )));
        }
        let numel = x.shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_rocm_w14(x, OP, "x")?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_rocm_w14(grad_out, OP, "grad_out")?;
        let (noise_ref, noise_off_sz) = if let Some(nv) = noise {
            require_f32(&nv, OP, "noise")?;
            if nv.shape != x.shape {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: noise shape {} must match x {}",
                    nv.shape, x.shape
                )));
            }
            let (b, off) = self.ensure_contiguous_rocm_w14(nv, OP, "noise")?;
            (Some(b), off)
        } else {
            (None, 0)
        };

        let gi_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(numel, 4, OP, "grad_in")?)?;
        if numel == 0 {
            return Ok(gi_buf);
        }

        let mid = 0.5f32 * (lower + upper);
        let mut x_ptr = x_buf.device_ptr();
        let mut go_ptr = go_buf.device_ptr();
        let mut noise_ptr = noise_ref
            .as_ref()
            .map_or(ptr::null_mut(), RocmBufRef::device_ptr);
        let mut gi_ptr = gi_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut n_off = checked_u64(noise_off_sz, OP, "noise_off")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut mode = RocmRreluThresholdMode::RreluBwd.code();
        let mut p0 = mid;
        let mut p1 = 0.0f32;
        let mut train = 0i32;
        let mut use_noise = 0i32;
        let mut seed = 0u64;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut noise_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut go_off),
            arg_ptr(&mut n_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut mode),
            arg_ptr(&mut p0),
            arg_ptr(&mut p1),
            arg_ptr(&mut train),
            arg_ptr(&mut use_noise),
            arg_ptr(&mut seed),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_rocm_rrelu_threshold_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_rocm_rrelu_threshold_f32",
                HIP_WAVE14_RRELU_THRESHOLD_F32_SRC,
                &[],
                grid_1d(numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = is_rocm_capturing(self.ordinal);
        if is_mock_rocm(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, numel)?;
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, numel)?;
            let nv = match &noise_ref {
                Some(nr) => Some(read_f32_slice(nr.as_buf(), noise_off_sz, numel)?),
                None => None,
            };
            let mut giv = vec![0.0f32; numel];
            for i in 0..numel {
                if xv[i] > 0.0f32 {
                    giv[i] = gov[i];
                } else {
                    let slope = nv.as_ref().map_or(mid, |n| n[i]);
                    giv[i] = gov[i] * slope;
                }
            }
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&giv))?;
        }
        Ok(gi_buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rocm::async_rt::{set_current_rocm_stream, HipGraph, RocmStream};
    use crate::rocm::driver::{HipError, HipFunction, HipStream, LoadedHipDriver, HIP_SUCCESS};
    use crate::rocm::hiprtc::{
        HiprtcCompiler, HiprtcProgram, HiprtcResult, HiprtcSymbols, HIPRTC_SUCCESS,
    };
    use crate::rocm::ops_dispatch::{mock_rocm_launch_count, new_mock_rocm_context};
    use crate::rocm::pool::mock_vram::{mock_async_symbols, mock_runtime_symbols};
    use crate::rocm::RocmContext;
    use std::ffi::{c_char, c_int, c_uint};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn f32_bytes(vals: &[f32]) -> Vec<u8> {
        f32_to_le_bytes(vals)
    }

    fn i32_bytes(vals: &[i32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn read_f32s(buf: &RocmBuffer) -> Vec<f32> {
        read_f32_slice(buf, 0, buf.len() / 4).expect("read_f32s")
    }

    fn read_i64s(buf: &RocmBuffer) -> Vec<i64> {
        read_i64_slice(buf, 0, buf.len() / 8).expect("read_i64s")
    }

    fn view_of<'a>(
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
    fn wave14_rocm_flex_attention_all_8_modes_gqa_all_masked_and_softcap_gradcheck() {
        let ctx = new_mock_rocm_context(0).expect("mock rocm ctx");
        let launches_before = mock_rocm_launch_count();

        // GQA: B=1, Hq=2, Hkv=1, Tq=3, Tk=3, D=2
        let q_sh = Shape::new(&[1, 2, 3, 2]);
        let kv_sh = Shape::new(&[1, 1, 3, 2]);
        let lse_sh = Shape::new(&[1, 2, 3]);
        let b_sh = Shape::new(&[1, 1, 3, 3]);
        let bm_sh = Shape::new(&[1, 1, 3, 3]);
        let doc_sh = Shape::new(&[1, 3]);
        let sl_sh = Shape::new(&[2]);

        let q_st = Strides::contiguous(&q_sh);
        let kv_st = Strides::contiguous(&kv_sh);
        let lse_st = Strides::contiguous(&lse_sh);
        let b_st = Strides::contiguous(&b_sh);
        let bm_st = Strides::contiguous(&bm_sh);
        let doc_st = Strides::contiguous(&doc_sh);
        let sl_st = Strides::contiguous(&sl_sh);

        let q_vals = vec![
            0.3f32, -0.4, 0.5, 0.2, -0.1, 0.7, 0.2, 0.6, -0.3, 0.4, 0.8, -0.2,
        ];
        let k_vals = vec![0.4f32, 0.1, -0.2, 0.5, 0.6, -0.3];
        let v_vals = vec![1.0f32, 0.5, -0.5, 0.8, 0.2, -0.4];
        let bias_vals = vec![0.1f32, -0.2, 0.05, 0.0, 0.15, -0.1, 0.2, 0.0, -0.05];
        let slopes_vals = vec![0.25f32, 0.5];
        let doc_vals = vec![0i32, 0, 1];
        // Block mask with block_size = 1 where row 0 is completely masked out -> out=0, lse=-inf!
        let bm_vals = vec![0u8, 0, 0, 1, 1, 0, 1, 1, 1];

        let qb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&q_vals)).expect("q"));
        let kb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&k_vals)).expect("k"));
        let vb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&v_vals)).expect("v"));
        let bb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&bias_vals)).expect("b"));
        let bmb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&bm_vals).expect("bm"));
        let docb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&doc_vals)).expect("doc"));
        let slb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&slopes_vals)).expect("sl"));

        for mode in [
            RocmFlexScoreMod::Identity,
            RocmFlexScoreMod::Causal,
            RocmFlexScoreMod::SlidingWindow,
            RocmFlexScoreMod::Alibi,
            RocmFlexScoreMod::Softcap,
            RocmFlexScoreMod::CausalSoftcap,
            RocmFlexScoreMod::DocumentMask,
            RocmFlexScoreMod::PrefixLm,
        ] {
            let params = FlexAttentionRocmParams {
                score_mod: mode,
                scale: Some(std::f32::consts::FRAC_1_SQRT_2),
                window_size: 2,
                softcap: 2.0,
                prefix_len: 2,
                block_size_q: 1,
                block_size_k: 1,
            };
            let (out, lse) = ctx
                .run_flex_attention_fwd_rocm(
                    view_of(&qb, &q_sh, &q_st, DType::F32),
                    view_of(&kb, &kv_sh, &kv_st, DType::F32),
                    view_of(&vb, &kv_sh, &kv_st, DType::F32),
                    Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
                    None,
                    if mode == RocmFlexScoreMod::DocumentMask {
                        Some(view_of(&docb, &doc_sh, &doc_st, DType::I32))
                    } else {
                        None
                    },
                    if mode == RocmFlexScoreMod::Alibi {
                        Some(view_of(&slb, &sl_sh, &sl_st, DType::F32))
                    } else {
                        None
                    },
                    params,
                )
                .expect("flex fwd");
            assert_eq!(read_f32s(&out).len(), 12);
            assert!(read_f32s(&lse).iter().all(|v| v.is_finite()));
        }

        // All-masked row produces exact 0.0 output and -INFINITY LSE.
        let bm_params = FlexAttentionRocmParams {
            score_mod: RocmFlexScoreMod::Identity,
            block_size_q: 1,
            block_size_k: 1,
            ..Default::default()
        };
        let (out_m, lse_m) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &kv_sh, &kv_st, DType::F32),
                view_of(&vb, &kv_sh, &kv_st, DType::F32),
                None,
                Some(view_of(&bmb, &bm_sh, &bm_st, DType::Bool)),
                None,
                None,
                bm_params,
            )
            .expect("all-masked fwd");
        let om_v = read_f32s(&out_m);
        let lm_v = read_f32s(&lse_m);
        assert_eq!(om_v[0], 0.0);
        assert_eq!(om_v[1], 0.0);
        assert_eq!(lm_v[0], f32::NEG_INFINITY);
        assert_eq!(lm_v[3], f32::NEG_INFINITY);

        // Numerical finite-difference gradcheck for CausalSoftcap + dbias (`sech^2`).
        let sc_params = FlexAttentionRocmParams {
            score_mod: RocmFlexScoreMod::CausalSoftcap,
            scale: Some(0.7),
            softcap: 1.5,
            ..Default::default()
        };
        let (out_sc, lse_sc) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &kv_sh, &kv_st, DType::F32),
                view_of(&vb, &kv_sh, &kv_st, DType::F32),
                Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
                None,
                None,
                None,
                sc_params,
            )
            .expect("softcap fwd");
        let go_vals = vec![
            0.2f32, -0.3, 0.4, 0.1, -0.5, 0.6, 0.3, -0.1, 0.2, 0.5, -0.4, 0.7,
        ];
        let gob = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&go_vals)).expect("go"));
        let out_sb = StorageBuffer::Rocm(out_sc);
        let lse_sb = StorageBuffer::Rocm(lse_sc);
        let (dq, dk, dv, dbias) = ctx
            .run_flex_attention_bwd_rocm(
                view_of(&gob, &q_sh, &q_st, DType::F32),
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &kv_sh, &kv_st, DType::F32),
                view_of(&vb, &kv_sh, &kv_st, DType::F32),
                view_of(&out_sb, &q_sh, &q_st, DType::F32),
                view_of(&lse_sb, &lse_sh, &lse_st, DType::F32),
                Some(view_of(&bb, &b_sh, &b_st, DType::F32)),
                None,
                None,
                None,
                true,
                sc_params,
            )
            .expect("softcap bwd");

        let dq_v = read_f32s(&dq);
        let dk_v = read_f32s(&dk);
        let dv_v = read_f32s(&dv);
        let db_v = read_f32s(&dbias.expect("dbias"));

        let eps = 1e-3f32;
        let eval_loss = |qv: &[f32], kv: &[f32], vv: &[f32], bv: &[f32]| -> f32 {
            let tq = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(qv)).expect("tq"));
            let tk = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(kv)).expect("tk"));
            let tv = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(vv)).expect("tv"));
            let tb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(bv)).expect("tb"));
            let (o, _) = ctx
                .run_flex_attention_fwd_rocm(
                    view_of(&tq, &q_sh, &q_st, DType::F32),
                    view_of(&tk, &kv_sh, &kv_st, DType::F32),
                    view_of(&tv, &kv_sh, &kv_st, DType::F32),
                    Some(view_of(&tb, &b_sh, &b_st, DType::F32)),
                    None,
                    None,
                    None,
                    sc_params,
                )
                .expect("eval_loss");
            read_f32s(&o)
                .iter()
                .zip(go_vals.iter())
                .map(|(a, b)| a * b)
                .sum()
        };

        for i in 0..q_vals.len() {
            let (mut p, mut m) = (q_vals.clone(), q_vals.clone());
            p[i] += eps;
            m[i] -= eps;
            let num = (eval_loss(&p, &k_vals, &v_vals, &bias_vals)
                - eval_loss(&m, &k_vals, &v_vals, &bias_vals))
                / (2.0 * eps);
            assert!(
                (dq_v[i] - num).abs() < 2e-3,
                "dq[{i}] mismatch: analytical={} numeric={num}",
                dq_v[i]
            );
        }
        for i in 0..k_vals.len() {
            let (mut p, mut m) = (k_vals.clone(), k_vals.clone());
            p[i] += eps;
            m[i] -= eps;
            let num = (eval_loss(&q_vals, &p, &v_vals, &bias_vals)
                - eval_loss(&q_vals, &m, &v_vals, &bias_vals))
                / (2.0 * eps);
            assert!(
                (dk_v[i] - num).abs() < 2e-3,
                "dk[{i}] mismatch: analytical={} numeric={num}",
                dk_v[i]
            );
        }
        for i in 0..v_vals.len() {
            let (mut p, mut m) = (v_vals.clone(), v_vals.clone());
            p[i] += eps;
            m[i] -= eps;
            let num = (eval_loss(&q_vals, &k_vals, &p, &bias_vals)
                - eval_loss(&q_vals, &k_vals, &m, &bias_vals))
                / (2.0 * eps);
            assert!(
                (dv_v[i] - num).abs() < 2e-3,
                "dv[{i}] mismatch: analytical={} numeric={num}",
                dv_v[i]
            );
        }
        for i in 0..bias_vals.len() {
            let (mut p, mut m) = (bias_vals.clone(), bias_vals.clone());
            p[i] += eps;
            m[i] -= eps;
            let num = (eval_loss(&q_vals, &k_vals, &v_vals, &p)
                - eval_loss(&q_vals, &k_vals, &v_vals, &m))
                / (2.0 * eps);
            assert!(
                (db_v[i] - num).abs() < 2e-3,
                "dbias[{i}] mismatch: analytical={} numeric={num}",
                db_v[i]
            );
        }
        assert!(mock_rocm_launch_count() > launches_before);
    }

    #[test]
    fn wave14_rocm_remaining_14_launchers_execute_with_exact_numerics() {
        let ctx = new_mock_rocm_context(0).expect("mock rocm ctx");
        let launches_before = mock_rocm_launch_count();

        // 1. Channels-last 2D & 3D roundtrip.
        let sh4 = Shape::new(&[1, 2, 2, 3]);
        let st4 = Strides::contiguous(&sh4);
        let vals4: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let b4 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vals4)).expect("b4"));
        let (nhwc_sh, nhwc_buf) = ctx
            .run_channels_last_permute_rocm(view_of(&b4, &sh4, &st4, DType::F32), true)
            .expect("2d to cl");
        assert_eq!(nhwc_sh.dims(), &[1, 2, 3, 2]);
        let nhwc_st = Strides::contiguous(&nhwc_sh);
        let nhwc_sb = StorageBuffer::Rocm(nhwc_buf);
        let (rt4_sh, rt4_buf) = ctx
            .run_channels_last_permute_rocm(
                view_of(&nhwc_sb, &nhwc_sh, &nhwc_st, DType::F32),
                false,
            )
            .expect("2d from cl");
        assert_eq!(rt4_sh.dims(), &[1, 2, 2, 3]);
        assert_eq!(read_f32s(&rt4_buf), vals4);

        let sh5 = Shape::new(&[1, 2, 2, 2, 2]);
        let st5 = Strides::contiguous(&sh5);
        let vals5: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let b5 = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vals5)).expect("b5"));
        let (ndhwc_sh, ndhwc_buf) = ctx
            .run_channels_last_permute_rocm(view_of(&b5, &sh5, &st5, DType::F32), true)
            .expect("3d to cl");
        assert_eq!(ndhwc_sh.dims(), &[1, 2, 2, 2, 2]);
        let ndhwc_st = Strides::contiguous(&ndhwc_sh);
        let ndhwc_sb = StorageBuffer::Rocm(ndhwc_buf);
        let (_, rt5_buf) = ctx
            .run_channels_last_permute_rocm(
                view_of(&ndhwc_sb, &ndhwc_sh, &ndhwc_st, DType::F32),
                false,
            )
            .expect("3d from cl");
        assert_eq!(read_f32s(&rt5_buf), vals5);

        // 2. as_strided_scatter
        let base_sh = Shape::new(&[6]);
        let base_st = Strides::contiguous(&base_sh);
        let src_sh = Shape::new(&[2]);
        let src_st = Strides::contiguous(&src_sh);
        let base_b =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.0; 6])).expect("base"));
        let src_b =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[7.0, 9.0])).expect("src"));
        let scattered = ctx
            .run_as_strided_scatter_rocm(
                view_of(&base_b, &base_sh, &base_st, DType::F32),
                view_of(&src_b, &src_sh, &src_st, DType::F32),
                &[2],
                &[2],
                1,
            )
            .expect("as_strided_scatter");
        assert_eq!(read_f32s(&scattered), vec![0.0, 7.0, 0.0, 9.0, 0.0, 0.0]);

        // 3. conv_tbc fwd & bwd
        let tbc_in_sh = Shape::new(&[3, 1, 2]);
        let tbc_w_sh = Shape::new(&[2, 2, 1]);
        let tbc_b_sh = Shape::new(&[1]);
        let tbc_in_st = Strides::contiguous(&tbc_in_sh);
        let tbc_w_st = Strides::contiguous(&tbc_w_sh);
        let tbc_b_st = Strides::contiguous(&tbc_b_sh);
        let tbc_in = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
                .expect("tbc_in"),
        );
        let tbc_w = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
                .expect("w"),
        );
        let tbc_bias = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("bias"));
        let (tbc_out_sh, tbc_out) = ctx
            .run_conv_tbc_fwd_rocm(
                view_of(&tbc_in, &tbc_in_sh, &tbc_in_st, DType::F32),
                view_of(&tbc_w, &tbc_w_sh, &tbc_w_st, DType::F32),
                Some(view_of(&tbc_bias, &tbc_b_sh, &tbc_b_st, DType::F32)),
                0,
            )
            .expect("conv_tbc_fwd");
        assert_eq!(tbc_out_sh.dims(), &[2, 1, 1]);
        assert_eq!(read_f32s(&tbc_out), vec![10.5, 18.5]);

        let tbc_go_st = Strides::contiguous(&tbc_out_sh);
        let tbc_go =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("go"));
        let (gx, gw, gb) = ctx
            .run_conv_tbc_bwd_rocm(
                view_of(&tbc_go, &tbc_out_sh, &tbc_go_st, DType::F32),
                view_of(&tbc_in, &tbc_in_sh, &tbc_in_st, DType::F32),
                view_of(&tbc_w, &tbc_w_sh, &tbc_w_st, DType::F32),
                true,
                0,
            )
            .expect("conv_tbc_bwd");
        assert_eq!(read_f32s(&gx), vec![1.0, 1.0, 3.0, 3.0, 2.0, 2.0]);
        assert_eq!(read_f32s(&gw), vec![7.0, 10.0, 13.0, 16.0]);
        assert_eq!(read_f32s(&gb.expect("gb")), vec![3.0]);

        // 4. fractional_max_pool2d & 3d fwd/bwd
        let f2_sh = Shape::new(&[1, 1, 4, 4]);
        let f2_st = Strides::contiguous(&f2_sh);
        let rs2_sh = Shape::new(&[1, 1, 2]);
        let rs2_st = Strides::contiguous(&rs2_sh);
        let f2_vals: Vec<f32> = (1..=16).map(|i| i as f32).collect();
        let f2_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&f2_vals)).expect("f2"));
        let rs2_b =
            StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.5])).expect("rs2"));
        let (f2_out_sh, f2_out, f2_idx) = ctx
            .run_fractional_max_pool2d_fwd_rocm(
                view_of(&f2_b, &f2_sh, &f2_st, DType::F32),
                [2, 2],
                [2, 2],
                view_of(&rs2_b, &rs2_sh, &rs2_st, DType::F32),
            )
            .expect("fmp2d fwd");
        assert_eq!(f2_out_sh.dims(), &[1, 1, 2, 2]);
        assert_eq!(read_f32s(&f2_out), vec![6.0, 8.0, 14.0, 16.0]);
        assert_eq!(read_i64s(&f2_idx), vec![5, 7, 13, 15]);
        let f2_go_st = Strides::contiguous(&f2_out_sh);
        let f2_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 4])).expect("f2go"));
        let f2_idx_sb = StorageBuffer::Rocm(f2_idx);
        let f2_gi = ctx
            .run_fractional_max_pool2d_bwd_rocm(
                view_of(&f2_go, &f2_out_sh, &f2_go_st, DType::F32),
                view_of(&f2_idx_sb, &f2_out_sh, &f2_go_st, DType::I64),
                &f2_sh,
            )
            .expect("fmp2d bwd");
        let f2_gi_v = read_f32s(&f2_gi);
        assert_eq!(f2_gi_v[5], 1.0);
        assert_eq!(f2_gi_v[15], 1.0);
        assert_eq!(f2_gi_v.iter().sum::<f32>(), 4.0);

        let f3_sh = Shape::new(&[1, 1, 3, 3, 3]);
        let f3_st = Strides::contiguous(&f3_sh);
        let rs3_sh = Shape::new(&[1, 1, 3]);
        let rs3_st = Strides::contiguous(&rs3_sh);
        let f3_vals: Vec<f32> = (1..=27).map(|i| i as f32).collect();
        let f3_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&f3_vals)).expect("f3"));
        let rs3_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[0.5, 0.5, 0.5]))
                .expect("rs3"),
        );
        let (f3_out_sh, f3_out, f3_idx) = ctx
            .run_fractional_max_pool3d_fwd_rocm(
                view_of(&f3_b, &f3_sh, &f3_st, DType::F32),
                [2, 2, 2],
                [2, 2, 2],
                view_of(&rs3_b, &rs3_sh, &rs3_st, DType::F32),
            )
            .expect("fmp3d fwd");
        assert_eq!(f3_out_sh.dims(), &[1, 1, 2, 2, 2]);
        assert_eq!(*read_f32s(&f3_out).last().unwrap(), 27.0);
        let f3_go_st = Strides::contiguous(&f3_out_sh);
        let f3_go = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0; 8])).expect("f3go"));
        let f3_idx_sb = StorageBuffer::Rocm(f3_idx);
        let f3_gi = ctx
            .run_fractional_max_pool3d_bwd_rocm(
                view_of(&f3_go, &f3_out_sh, &f3_go_st, DType::F32),
                view_of(&f3_idx_sb, &f3_out_sh, &f3_go_st, DType::I64),
                &f3_sh,
            )
            .expect("fmp3d bwd");
        assert_eq!(read_f32s(&f3_gi).iter().sum::<f32>(), 8.0);

        // 5. bsr_spmm: 4x4 matrix with 2x2 blocks
        let crow_sh = Shape::new(&[3]);
        let crow_st = Strides::contiguous(&crow_sh);
        let col_sh = Shape::new(&[2]);
        let col_st = Strides::contiguous(&col_sh);
        let val_sh = Shape::new(&[2, 2, 2]);
        let val_st = Strides::contiguous(&val_sh);
        let db_sh = Shape::new(&[4, 2]);
        let db_st = Strides::contiguous(&db_sh);
        let crow_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 2])).expect("cr"));
        let col_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("cl"));
        let val_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0]))
                .expect("val"),
        );
        let db_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]))
                .expect("db"),
        );
        let (bsr_sh, bsr_out) = ctx
            .run_bsr_spmm_rocm(
                view_of(&crow_b, &crow_sh, &crow_st, DType::I32),
                view_of(&col_b, &col_sh, &col_st, DType::I32),
                view_of(&val_b, &val_sh, &val_st, DType::F32),
                view_of(&db_b, &db_sh, &db_st, DType::F32),
                4,
                4,
            )
            .expect("bsr_spmm");
        assert_eq!(bsr_sh.dims(), &[4, 2]);
        assert_eq!(
            read_f32s(&bsr_out),
            vec![1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 14.0, 16.0]
        );

        // 6. sampled_addmm_csr (with an empty middle row to stress binary search)
        let s_crow_sh = Shape::new(&[4]);
        let s_crow_st = Strides::contiguous(&s_crow_sh);
        let s_nnz_sh = Shape::new(&[2]);
        let s_nnz_st = Strides::contiguous(&s_nnz_sh);
        let m1_sh = Shape::new(&[3, 2]);
        let m1_st = Strides::contiguous(&m1_sh);
        let m2_sh = Shape::new(&[2, 2]);
        let m2_st = Strides::contiguous(&m2_sh);
        let s_crow_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1, 2]))
                .expect("scrow"),
        );
        let s_col_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1])).expect("scol"));
        let s_val_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0]))
                .expect("sval"),
        );
        let m1_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 0.0, 0.0, 3.0, 4.0]))
                .expect("m1"),
        );
        let m2_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[2.0, 1.0, 3.0, 5.0]))
                .expect("m2"),
        );
        let sddmm_out = ctx
            .run_sampled_addmm_csr_rocm(
                view_of(&s_crow_b, &s_crow_sh, &s_crow_st, DType::I32),
                view_of(&s_col_b, &s_nnz_sh, &s_nnz_st, DType::I32),
                view_of(&s_val_b, &s_nnz_sh, &s_nnz_st, DType::F32),
                view_of(&m1_b, &m1_sh, &m1_st, DType::F32),
                view_of(&m2_b, &m2_sh, &m2_st, DType::F32),
                2.0,
                0.5,
            )
            .expect("sampled_addmm_csr");
        assert_eq!(read_f32s(&sddmm_out), vec![21.0, 56.0]);

        // 7. threshold & rrelu fwd/bwd
        let act_sh = Shape::new(&[4]);
        let act_st = Strides::contiguous(&act_sh);
        let act_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.0, 1.0, 3.0]))
                .expect("act"),
        );
        let act_go = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("go"),
        );
        let th_out = ctx
            .run_threshold_fwd_rocm(view_of(&act_b, &act_sh, &act_st, DType::F32), 0.5, -1.0)
            .expect("threshold fwd");
        assert_eq!(read_f32s(&th_out), vec![-1.0, -1.0, 1.0, 3.0]);
        let th_gi = ctx
            .run_threshold_bwd_rocm(
                view_of(&act_go, &act_sh, &act_st, DType::F32),
                view_of(&act_b, &act_sh, &act_st, DType::F32),
                0.5,
            )
            .expect("threshold bwd");
        assert_eq!(read_f32s(&th_gi), vec![0.0, 0.0, 3.0, 4.0]);

        let (rr_eval, _) = ctx
            .run_rrelu_fwd_rocm(
                view_of(&act_b, &act_sh, &act_st, DType::F32),
                0.1,
                0.3,
                false,
                42,
                None,
            )
            .expect("rrelu eval");
        assert_eq!(read_f32s(&rr_eval), vec![-0.4, 0.0, 1.0, 3.0]);

        let (rr_tr, rr_noise) = ctx
            .run_rrelu_fwd_rocm(
                view_of(&act_b, &act_sh, &act_st, DType::F32),
                0.1,
                0.3,
                true,
                42,
                None,
            )
            .expect("rrelu train");
        let n_vals = read_f32s(&rr_noise);
        assert!(n_vals[0] >= 0.1 && n_vals[0] < 0.3);
        assert!((read_f32s(&rr_tr)[0] - (-2.0 * n_vals[0])).abs() < 1e-6);

        let noise_sb = StorageBuffer::Rocm(rr_noise);
        let rr_gi = ctx
            .run_rrelu_bwd_rocm(
                view_of(&act_go, &act_sh, &act_st, DType::F32),
                view_of(&act_b, &act_sh, &act_st, DType::F32),
                Some(view_of(&noise_sb, &act_sh, &act_st, DType::F32)),
                0.1,
                0.3,
            )
            .expect("rrelu bwd");
        let rr_gi_v = read_f32s(&rr_gi);
        assert!((rr_gi_v[0] - n_vals[0]).abs() < 1e-6);
        assert_eq!(rr_gi_v[2], 3.0);
        assert_eq!(rr_gi_v[3], 4.0);

        assert!(mock_rocm_launch_count() > launches_before);
    }

    #[test]
    fn wave14_rocm_launchers_honor_tls_stream_and_skip_sync_during_hip_graph_capture() {
        static W14_ROCM_LAST_STREAM: AtomicUsize = AtomicUsize::new(0);
        static W14_ROCM_STREAM_SYNCS: AtomicUsize = AtomicUsize::new(0);
        const MOCK_HSACO: &[u8] = b"\x7fELF\x02\x01\x01\x00MOCK_W14";

        unsafe extern "C" fn record_launch(
            f: HipFunction,
            gx: c_uint,
            gy: c_uint,
            gz: c_uint,
            bx: c_uint,
            by: c_uint,
            bz: c_uint,
            sm: c_uint,
            st: HipStream,
            p: *mut *mut c_void,
            e: *mut *mut c_void,
        ) -> HipError {
            W14_ROCM_LAST_STREAM.store(st as usize, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe {
                (mock_runtime_symbols().hip_module_launch_kernel)(
                    f, gx, gy, gz, bx, by, bz, sm, st, p, e,
                )
            }
        }
        unsafe extern "C" fn record_sync(st: HipStream) -> HipError {
            W14_ROCM_STREAM_SYNCS.fetch_add(1, Ordering::Relaxed);
            // SAFETY: Forwarding to baseline mock symbol.
            unsafe { (mock_runtime_symbols().hip_stream_synchronize)(st) }
        }
        unsafe extern "C" fn mock_hiprtc_create(
            p: *mut HiprtcProgram,
            _: *const c_char,
            _: *const c_char,
            _: c_int,
            _: *const *const c_char,
            _: *const *const c_char,
        ) -> HiprtcResult {
            // SAFETY: Test caller passes valid non-null output pointer.
            unsafe { *p = 0x55usize as HiprtcProgram };
            HIPRTC_SUCCESS
        }
        unsafe extern "C" fn mock_hiprtc_ok(
            _: HiprtcProgram,
            _: c_int,
            _: *const *const c_char,
        ) -> HiprtcResult {
            HIPRTC_SUCCESS
        }
        unsafe extern "C" fn mock_hiprtc_code_sz(_: HiprtcProgram, sz: *mut usize) -> HiprtcResult {
            // SAFETY: Valid non-null pointer.
            unsafe { *sz = MOCK_HSACO.len() };
            HIPRTC_SUCCESS
        }
        unsafe extern "C" fn mock_hiprtc_code(_: HiprtcProgram, buf: *mut c_char) -> HiprtcResult {
            // SAFETY: Caller allocated `MOCK_HSACO.len()` bytes.
            unsafe {
                ptr::copy_nonoverlapping(MOCK_HSACO.as_ptr(), buf.cast::<u8>(), MOCK_HSACO.len())
            };
            HIPRTC_SUCCESS
        }
        unsafe extern "C" fn mock_hiprtc_log_sz(_: HiprtcProgram, sz: *mut usize) -> HiprtcResult {
            // SAFETY: Valid non-null pointer.
            unsafe { *sz = 0 };
            HIPRTC_SUCCESS
        }
        unsafe extern "C" fn mock_hiprtc_log(_: HiprtcProgram, _: *mut c_char) -> HiprtcResult {
            HIPRTC_SUCCESS
        }
        unsafe extern "C" fn mock_hiprtc_destroy(p: *mut HiprtcProgram) -> HiprtcResult {
            // SAFETY: Valid non-null pointer.
            unsafe { *p = ptr::null_mut() };
            HIPRTC_SUCCESS
        }

        let mut syms = mock_runtime_symbols();
        syms.hip_module_launch_kernel = record_launch;
        syms.hip_stream_synchronize = record_sync;
        let drv = Arc::new(LoadedHipDriver::from_symbols_with_async(
            syms,
            mock_async_symbols(),
        ));
        let hiprtc = HiprtcCompiler::from_symbols(HiprtcSymbols {
            hiprtc_create_program: mock_hiprtc_create,
            hiprtc_compile_program: mock_hiprtc_ok,
            hiprtc_get_code_size: mock_hiprtc_code_sz,
            hiprtc_get_code: mock_hiprtc_code,
            hiprtc_get_program_log_size: mock_hiprtc_log_sz,
            hiprtc_get_program_log: mock_hiprtc_log,
            hiprtc_destroy_program: mock_hiprtc_destroy,
        });
        let cache_dir =
            std::env::temp_dir().join(format!("fire_rocm_w14_graph_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&cache_dir);
        let ctx = RocmContext::from_parts(
            0,
            Arc::clone(&drv),
            Some(hiprtc),
            None,
            Some(cache_dir.clone()),
        )
        .expect("ctx");

        let sh = Shape::new(&[4]);
        let st = Strides::contiguous(&sh);
        let xb = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("x"));
        let gob = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("go"));
        let idxb = StorageBuffer::Rocm(ctx.alloc_zeroed(32).expect("idx"));
        let psh = Shape::new(&[1, 1, 2, 2]);
        let pst = Strides::contiguous(&psh);

        let prev = set_current_rocm_stream(RocmStream::default_for(0));
        let graph = HipGraph::new_with_driver(0, Arc::clone(&drv));
        graph.capture_begin(None).expect("capture_begin");
        let cap_stream = current_rocm_stream(0);
        let cap_raw = cap_stream.raw_handle() as usize;
        assert!(is_rocm_capturing(0));
        assert_ne!(cap_raw, 0);

        let syncs_before = W14_ROCM_STREAM_SYNCS.load(Ordering::Relaxed);
        let _ = ctx
            .run_threshold_fwd_rocm(view_of(&xb, &sh, &st, DType::F32), 0.0, 0.0)
            .expect("threshold during capture");
        // Backward op requiring zero-init must ALSO skip host sync during HIP graph capture!
        let _ = ctx
            .run_fractional_max_pool2d_bwd_rocm(
                view_of(&gob, &psh, &pst, DType::F32),
                view_of(&idxb, &psh, &pst, DType::I64),
                &psh,
            )
            .expect("fmp2d bwd during capture");
        // RReLU forward with provided_noise must ALSO skip host sync during HIP graph capture!
        let _ = ctx
            .run_rrelu_fwd_rocm(
                view_of(&xb, &sh, &st, DType::F32),
                0.1,
                0.3,
                true,
                7,
                Some(view_of(&gob, &sh, &st, DType::F32)),
            )
            .expect("rrelu provided_noise during capture");
        assert_eq!(W14_ROCM_LAST_STREAM.load(Ordering::Relaxed), cap_raw);
        assert_eq!(
            W14_ROCM_STREAM_SYNCS.load(Ordering::Relaxed),
            syncs_before,
            "Wave 14 ROCm launchers must NOT synchronize host stream during HipGraph capture"
        );

        graph.capture_end().expect("capture_end");
        let _ = set_current_rocm_stream(prev);
        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = HIP_SUCCESS;
    }

    #[test]
    fn r14_04_remediation_regression_all_edge_cases() {
        let ctx = new_mock_rocm_context(0).expect("mock rocm ctx");

        // 1. [#3] Asymmetric head_dim_v (D=2, Dv=3) fwd+bwd gradcheck & Dv=0 lse=-inf guard.
        let q_sh = Shape::new(&[1, 2, 2, 2]);
        let k_sh = Shape::new(&[1, 1, 3, 2]);
        let v_sh = Shape::new(&[1, 1, 3, 3]);
        let o_sh = Shape::new(&[1, 2, 2, 3]);
        let lse_sh = Shape::new(&[1, 2, 2]);
        let q_st = Strides::contiguous(&q_sh);
        let k_st = Strides::contiguous(&k_sh);
        let v_st = Strides::contiguous(&v_sh);
        let o_st = Strides::contiguous(&o_sh);
        let lse_st = Strides::contiguous(&lse_sh);

        let q_vals = vec![0.3f32, -0.4, 0.5, 0.2, -0.1, 0.7, 0.2, 0.6];
        let k_vals = vec![0.4f32, 0.1, -0.2, 0.5, 0.6, -0.3];
        let v_vals = vec![1.0f32, 0.5, -0.25, -0.5, 0.8, 0.3, 0.2, -0.4, 0.9];
        let go_vals = vec![
            0.2f32, -0.3, 0.4, 0.1, -0.5, 0.6, 0.3, -0.1, 0.2, 0.5, -0.4, 0.7,
        ];
        let qb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&q_vals)).expect("q"));
        let kb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&k_vals)).expect("k"));
        let vb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&v_vals)).expect("v"));
        let gob = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&go_vals)).expect("go"));

        let asym_params = FlexAttentionRocmParams {
            score_mod: RocmFlexScoreMod::Identity,
            scale: Some(std::f32::consts::FRAC_1_SQRT_2),
            ..Default::default()
        };
        let (out_a, lse_a) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vb, &v_sh, &v_st, DType::F32),
                None,
                None,
                None,
                None,
                asym_params,
            )
            .expect("asym fwd");
        assert_eq!(read_f32s(&out_a).len(), 12);
        let out_a_sb = StorageBuffer::Rocm(out_a);
        let lse_a_sb = StorageBuffer::Rocm(lse_a);
        let (dq_a, dk_a, dv_a, _) = ctx
            .run_flex_attention_bwd_rocm(
                view_of(&gob, &o_sh, &o_st, DType::F32),
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vb, &v_sh, &v_st, DType::F32),
                view_of(&out_a_sb, &o_sh, &o_st, DType::F32),
                view_of(&lse_a_sb, &lse_sh, &lse_st, DType::F32),
                None,
                None,
                None,
                None,
                false,
                asym_params,
            )
            .expect("asym bwd");
        assert_eq!(read_f32s(&dq_a).len(), q_vals.len());
        assert_eq!(read_f32s(&dk_a).len(), k_vals.len());
        let dv_v = read_f32s(&dv_a);
        assert_eq!(dv_v.len(), v_vals.len());
        let eps = 1e-3f32;
        for i in 0..v_vals.len() {
            let (mut vp, mut vm) = (v_vals.clone(), v_vals.clone());
            vp[i] += eps;
            vm[i] -= eps;
            let vpb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vp)).expect("vp"));
            let vmb = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&vm)).expect("vm"));
            let (op, _) = ctx
                .run_flex_attention_fwd_rocm(
                    view_of(&qb, &q_sh, &q_st, DType::F32),
                    view_of(&kb, &k_sh, &k_st, DType::F32),
                    view_of(&vpb, &v_sh, &v_st, DType::F32),
                    None,
                    None,
                    None,
                    None,
                    asym_params,
                )
                .expect("op");
            let (om, _) = ctx
                .run_flex_attention_fwd_rocm(
                    view_of(&qb, &q_sh, &q_st, DType::F32),
                    view_of(&kb, &k_sh, &k_st, DType::F32),
                    view_of(&vmb, &v_sh, &v_st, DType::F32),
                    None,
                    None,
                    None,
                    None,
                    asym_params,
                )
                .expect("om");
            let lp: f32 = read_f32s(&op)
                .iter()
                .zip(&go_vals)
                .map(|(a, b)| a * b)
                .sum();
            let lm: f32 = read_f32s(&om)
                .iter()
                .zip(&go_vals)
                .map(|(a, b)| a * b)
                .sum();
            let num = (lp - lm) / (2.0 * eps);
            assert!(
                (dv_v[i] - num).abs() < 2e-3,
                "asym dv[{i}] mismatch: analytical={} numeric={num}",
                dv_v[i]
            );
        }

        // Dv=0 with lse_numel > 0 must still fill lse with -inf.
        let v0_sh = Shape::new(&[1, 1, 3, 0]);
        let v0_st = Strides::contiguous(&v0_sh);
        let v0_b = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("v0"));
        let (out0, lse0) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&v0_b, &v0_sh, &v0_st, DType::F32),
                None,
                None,
                None,
                None,
                asym_params,
            )
            .expect("dv=0 fwd");
        assert_eq!(out0.len(), 0);
        assert_eq!(read_f32s(&lse0), vec![f32::NEG_INFINITY; 4]);

        // 2. [#4] 2D [B, Hq] and [B, 1] slopes support.
        let q2_sh = Shape::new(&[2, 2, 2, 2]);
        let kv2_sh = Shape::new(&[2, 2, 2, 2]);
        let q2_st = Strides::contiguous(&q2_sh);
        let q2_vals = vec![0.5f32; 16];
        let k2_vals = vec![0.25f32; 16];
        let v2_vals: Vec<f32> = (1..=16).map(|i| i as f32 * 0.25).collect();
        let q2b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&q2_vals)).expect("q2"));
        let k2b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&k2_vals)).expect("k2"));
        let v2b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&v2_vals)).expect("v2"));
        let sl_bh_sh = Shape::new(&[2, 2]);
        let sl_bh_st = Strides::contiguous(&sl_bh_sh);
        let sl_bh_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[0.1, 0.2, 1.5, 2.5]))
                .expect("sl_bh"),
        );
        let sl_b1_sh = Shape::new(&[2, 1]);
        let sl_b1_st = Strides::contiguous(&sl_b1_sh);
        let sl_b1_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[0.1, 1.5]))
                .expect("sl_b1"),
        );
        let alibi_p = FlexAttentionRocmParams {
            score_mod: RocmFlexScoreMod::Alibi,
            scale: Some(1.0),
            ..Default::default()
        };
        let (o_bh, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&q2b, &q2_sh, &q2_st, DType::F32),
                view_of(&k2b, &kv2_sh, &q2_st, DType::F32),
                view_of(&v2b, &kv2_sh, &q2_st, DType::F32),
                None,
                None,
                None,
                Some(view_of(&sl_bh_b, &sl_bh_sh, &sl_bh_st, DType::F32)),
                alibi_p,
            )
            .expect("2d [B, H] slopes");
        let (o_b1, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&q2b, &q2_sh, &q2_st, DType::F32),
                view_of(&k2b, &kv2_sh, &q2_st, DType::F32),
                view_of(&v2b, &kv2_sh, &q2_st, DType::F32),
                None,
                None,
                None,
                Some(view_of(&sl_b1_b, &sl_b1_sh, &sl_b1_st, DType::F32)),
                alibi_p,
            )
            .expect("2d [B, 1] slopes");
        // Head 0 of both batches uses the exact same slopes (0.1 and 1.5) in [B,H] and [B,1].
        let obh = read_f32s(&o_bh);
        let ob1 = read_f32s(&o_b1);
        assert_eq!(&obh[0..4], &ob1[0..4]);
        assert_eq!(&obh[8..12], &ob1[8..12]);
        // Head 1 differs between [B,H] and [B,1] because slopes differ (0.2 vs 0.1).
        assert_ne!(&obh[4..8], &ob1[4..8]);

        // 3. [#8] Auto-derived block_size when 0 + clamping, [#11] doc_ids gated on DocumentMask,
        // and NaN propagation in FlexAttention fwd.
        let doc_sh = Shape::new(&[1, 3]);
        let doc_st = Strides::contiguous(&doc_sh);
        let doc_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0, 1, 1])).expect("doc"));
        let (o_id_nodoc, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vb, &v_sh, &v_st, DType::F32),
                None,
                None,
                None,
                None,
                asym_params,
            )
            .expect("id nodoc");
        let (o_id_withdoc, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vb, &v_sh, &v_st, DType::F32),
                None,
                None,
                Some(view_of(&doc_b, &doc_sh, &doc_st, DType::I32)),
                None,
                asym_params,
            )
            .expect("id withdoc");
        assert_eq!(
            read_f32s(&o_id_nodoc),
            read_f32s(&o_id_withdoc),
            "doc_ids must be gated on DocumentMask score_mod"
        );
        let bm_small_sh = Shape::new(&[1, 1, 1, 2]);
        let bm_small_st = Strides::contiguous(&bm_small_sh);
        let bm_small_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&[1u8, 1]).expect("bm_small"));
        let (o_auto_bm, _) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&qb, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vb, &v_sh, &v_st, DType::F32),
                None,
                Some(view_of(
                    &bm_small_b,
                    &bm_small_sh,
                    &bm_small_st,
                    DType::Bool,
                )),
                None,
                None,
                FlexAttentionRocmParams {
                    block_size_q: 0,
                    block_size_k: 0,
                    ..asym_params
                },
            )
            .expect("auto block_size");
        assert_eq!(read_f32s(&o_auto_bm), read_f32s(&o_id_nodoc));

        // NaN propagation in FlexAttention forward.
        let mut q_nan_vals = q_vals.clone();
        q_nan_vals[0] = f32::NAN;
        let q_nan_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&q_nan_vals))
                .expect("q_nan"),
        );
        let (o_nan, l_nan) = ctx
            .run_flex_attention_fwd_rocm(
                view_of(&q_nan_b, &q_sh, &q_st, DType::F32),
                view_of(&kb, &k_sh, &k_st, DType::F32),
                view_of(&vb, &v_sh, &v_st, DType::F32),
                None,
                None,
                None,
                None,
                asym_params,
            )
            .expect("nan fwd");
        let onv = read_f32s(&o_nan);
        let lnv = read_f32s(&l_nan);
        assert!(onv[0].is_nan() && onv[1].is_nan() && onv[2].is_nan());
        assert!(lnv[0].is_nan());
        assert!(onv[3].is_finite() && lnv[1].is_finite());

        // 4. [#5] Fractional max pool 2D & 3D backward leading dim mismatch validation.
        let f2_in_sh = Shape::new(&[1, 2, 4, 4]);
        let f2_bad_sh = Shape::new(&[1, 3, 2, 2]);
        let f2_bad_st = Strides::contiguous(&f2_bad_sh);
        let f2_go_b = StorageBuffer::Rocm(ctx.alloc_zeroed(12 * 4).expect("f2go"));
        let f2_idx_b = StorageBuffer::Rocm(ctx.alloc_zeroed(12 * 8).expect("f2idx"));
        assert!(matches!(
            ctx.run_fractional_max_pool2d_bwd_rocm(
                view_of(&f2_go_b, &f2_bad_sh, &f2_bad_st, DType::F32),
                view_of(&f2_idx_b, &f2_bad_sh, &f2_bad_st, DType::I64),
                &f2_in_sh,
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        let f3_in_sh = Shape::new(&[2, 4, 4, 4]);
        let f3_bad_sh = Shape::new(&[3, 2, 2, 2]);
        let f3_bad_st = Strides::contiguous(&f3_bad_sh);
        let f3_go_b = StorageBuffer::Rocm(ctx.alloc_zeroed(24 * 4).expect("f3go"));
        let f3_idx_b = StorageBuffer::Rocm(ctx.alloc_zeroed(24 * 8).expect("f3idx"));
        assert!(matches!(
            ctx.run_fractional_max_pool3d_bwd_rocm(
                view_of(&f3_go_b, &f3_bad_sh, &f3_bad_st, DType::F32),
                view_of(&f3_idx_b, &f3_bad_sh, &f3_bad_st, DType::I64),
                &f3_in_sh,
            ),
            Err(FireError::ShapeMismatch(_))
        ));

        // 5. [#6] as_strided_scatter with src_numel == 0 and sliced base (offset 0, len > base_bytes).
        let big_base = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]))
                .expect("big_base"),
        );
        let slice_sh = Shape::new(&[3]);
        let slice_st = Strides::contiguous(&slice_sh);
        let empty_sh = Shape::new(&[0]);
        let empty_st = Strides::contiguous(&empty_sh);
        let empty_src = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("empty_src"));
        let sc_empty = ctx
            .run_as_strided_scatter_rocm(
                view_of(&big_base, &slice_sh, &slice_st, DType::F32),
                view_of(&empty_src, &empty_sh, &empty_st, DType::F32),
                &[0],
                &[1],
                0,
            )
            .expect("scatter empty src");
        assert_eq!(read_f32s(&sc_empty), vec![10.0, 20.0, 30.0]);

        // 6. [#7] rrelu_fwd eval/equal-bounds ignores provided_noise & training sliced provided_noise populates noise_buf.
        let r_sh = Shape::new(&[4]);
        let r_st = Strides::contiguous(&r_sh);
        let rx_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[-2.0, 0.0, 1.0, 3.0]))
                .expect("rx"),
        );
        let prov_big = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[0.9, 0.9, 0.15, 0.25, 0.35, 0.45]))
                .expect("prov_big"),
        );
        let prov_sliced = TensorView {
            buf: &prov_big,
            shape: &r_sh,
            strides: &r_st,
            offset: 2,
            dtype: DType::F32,
        };
        let (eval_o, eval_n) = ctx
            .run_rrelu_fwd_rocm(
                view_of(&rx_b, &r_sh, &r_st, DType::F32),
                0.1,
                0.3,
                false,
                0,
                Some(prov_sliced),
            )
            .expect("rrelu eval with prov");
        assert_eq!(read_f32s(&eval_o), vec![-0.4, 0.0, 1.0, 3.0]);
        assert_eq!(read_f32s(&eval_n), vec![0.2, 0.2, 1.0, 1.0]);

        let (tr_o, tr_n) = ctx
            .run_rrelu_fwd_rocm(
                view_of(&rx_b, &r_sh, &r_st, DType::F32),
                0.1,
                0.5,
                true,
                0,
                Some(prov_sliced),
            )
            .expect("rrelu train sliced prov");
        assert_eq!(read_f32s(&tr_o), vec![-0.3, 0.0, 1.0, 3.0]);
        assert_eq!(read_f32s(&tr_n), vec![0.15, 0.25, 0.35, 0.45]);

        // 7. [#9] conv_tbc pad*2 overflow check & t_out == 0 support.
        let t1_sh = Shape::new(&[1, 1, 2]);
        let t1_st = Strides::contiguous(&t1_sh);
        let w2_sh = Shape::new(&[2, 2, 1]);
        let w2_st = Strides::contiguous(&w2_sh);
        let b1_sh = Shape::new(&[1]);
        let b1_st = Strides::contiguous(&b1_sh);
        let t1_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0])).expect("t1"));
        let w2_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 1.0, 1.0, 1.0]))
                .expect("w2"),
        );
        let b1_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[0.5])).expect("b1"));
        assert!(matches!(
            ctx.run_conv_tbc_fwd_rocm(
                view_of(&t1_b, &t1_sh, &t1_st, DType::F32),
                view_of(&w2_b, &w2_sh, &w2_st, DType::F32),
                Some(view_of(&b1_b, &b1_sh, &b1_st, DType::F32)),
                usize::MAX,
            ),
            Err(FireError::InvalidArgument(_))
        ));
        let (t0_sh, t0_buf) = ctx
            .run_conv_tbc_fwd_rocm(
                view_of(&t1_b, &t1_sh, &t1_st, DType::F32),
                view_of(&w2_b, &w2_sh, &w2_st, DType::F32),
                Some(view_of(&b1_b, &b1_sh, &b1_st, DType::F32)),
                0,
            )
            .expect("conv_tbc t_out == 0");
        assert_eq!(t0_sh.dims(), &[0, 1, 1]);
        assert_eq!(t0_buf.len(), 0);
        let t0_st = Strides::contiguous(&t0_sh);
        let t0_sb = StorageBuffer::Rocm(t0_buf);
        let (gx0, gw0, gb0) = ctx
            .run_conv_tbc_bwd_rocm(
                view_of(&t0_sb, &t0_sh, &t0_st, DType::F32),
                view_of(&t1_b, &t1_sh, &t1_st, DType::F32),
                view_of(&w2_b, &w2_sh, &w2_st, DType::F32),
                true,
                0,
            )
            .expect("conv_tbc bwd t_out == 0");
        assert_eq!(read_f32s(&gx0), vec![0.0, 0.0]);
        assert_eq!(read_f32s(&gw0), vec![0.0, 0.0, 0.0, 0.0]);
        assert_eq!(read_f32s(&gb0.expect("gb0")), vec![0.0]);

        // 8. [#10] BSR SpMM negative crow values must not wrap to nnzb.
        let ncrow_sh = Shape::new(&[2]);
        let ncrow_st = Strides::contiguous(&ncrow_sh);
        let ncol_sh = Shape::new(&[1]);
        let ncol_st = Strides::contiguous(&ncol_sh);
        let nval_sh = Shape::new(&[1, 2, 2]);
        let nval_st = Strides::contiguous(&nval_sh);
        let ndb_sh = Shape::new(&[2, 2]);
        let ndb_st = Strides::contiguous(&ndb_sh);
        let ncrow_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[-5, -2])).expect("nc"));
        let ncol_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("ncl"));
        let nval_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 2.0, 3.0, 4.0]))
                .expect("nv"),
        );
        let ndb_b = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(&f32_bytes(&[1.0, 0.0, 0.0, 1.0]))
                .expect("ndb"),
        );
        let (_, nbsr_out) = ctx
            .run_bsr_spmm_rocm(
                view_of(&ncrow_b, &ncrow_sh, &ncrow_st, DType::I32),
                view_of(&ncol_b, &ncol_sh, &ncol_st, DType::I32),
                view_of(&nval_b, &nval_sh, &nval_st, DType::F32),
                view_of(&ndb_b, &ndb_sh, &ndb_st, DType::F32),
                2,
                2,
            )
            .expect("neg crow bsr");
        assert_eq!(read_f32s(&nbsr_out), vec![0.0, 0.0, 0.0, 0.0]);

        // 9. [#11] sampled_addmm_csr rejects nnz > 0 with empty m/n and non-finite alpha/beta.
        let e_crow_sh = Shape::new(&[1]);
        let e_crow_st = Strides::contiguous(&e_crow_sh);
        let e_nnz_sh = Shape::new(&[1]);
        let e_nnz_st = Strides::contiguous(&e_nnz_sh);
        let e_m1_sh = Shape::new(&[0, 2]);
        let e_m1_st = Strides::contiguous(&e_m1_sh);
        let e_m2_sh = Shape::new(&[2, 2]);
        let e_m2_st = Strides::contiguous(&e_m2_sh);
        let e_crow_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("ec"));
        let e_col_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&i32_bytes(&[0])).expect("ecl"));
        let e_val_b = StorageBuffer::Rocm(ctx.alloc_from_bytes(&f32_bytes(&[1.0])).expect("ev"));
        let e_m1_b = StorageBuffer::Rocm(ctx.alloc_zeroed(0).expect("em1"));
        let e_m2_b = StorageBuffer::Rocm(ctx.alloc_zeroed(16).expect("em2"));
        assert!(matches!(
            ctx.run_sampled_addmm_csr_rocm(
                view_of(&e_crow_b, &e_crow_sh, &e_crow_st, DType::I32),
                view_of(&e_col_b, &e_nnz_sh, &e_nnz_st, DType::I32),
                view_of(&e_val_b, &e_nnz_sh, &e_nnz_st, DType::F32),
                view_of(&e_m1_b, &e_m1_sh, &e_m1_st, DType::F32),
                view_of(&e_m2_b, &e_m2_sh, &e_m2_st, DType::F32),
                1.0,
                1.0,
            ),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_sampled_addmm_csr_rocm(
                view_of(&e_crow_b, &e_crow_sh, &e_crow_st, DType::I32),
                view_of(&e_col_b, &e_nnz_sh, &e_nnz_st, DType::I32),
                view_of(&e_val_b, &e_nnz_sh, &e_nnz_st, DType::F32),
                view_of(&e_m1_b, &e_m1_sh, &e_m1_st, DType::F32),
                view_of(&e_m2_b, &e_m2_sh, &e_m2_st, DType::F32),
                f32::NAN,
                1.0,
            ),
            Err(FireError::InvalidArgument(_))
        ));
    }
}
