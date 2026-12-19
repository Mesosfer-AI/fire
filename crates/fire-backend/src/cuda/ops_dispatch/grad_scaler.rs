//! Batched multi-tensor CUDA `GradScaler` unscale + `Inf`/`NaN` overflow detection kernel and
//! dispatcher supporting in-place and deferred read-only modes across `F32`, `F16`, and `BF16`.

use fire_types::{DType, FireError, FireResult};

use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u64, ensure_buf_capacity, BLOCK_1D,
};
use crate::cuda::kernels::cuda_dtype_header_str;
use crate::cuda::kernels_nanochat::cuda_nanochat_float_dtype_code;
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;

/// Maximum number of gradient views dispatched in one `fire_cuda_unscale_check_inf_batch` launch.
pub(crate) const UNSCALE_MULTI_MAX_BATCH: usize = 64;

const UNSCALE_ELEMS_PER_BLOCK: usize = (BLOCK_1D as usize) * 4;
const UNSCALE_MAX_BLOCKS: u64 = 65_535 * 1024;

/// By-value multi-tensor unscale descriptor passed to `fire_cuda_unscale_check_inf_batch`.
///
/// Exact C ABI layout: `2048` bytes, `8`-byte aligned with zero padding.
/// `flags & 3`: `0 = F32, 1 = F16, 2 = BF16`; `(flags & 4) != 0`: read-only deferred unscale.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct FireUnscaleBatch {
    pub ptr: [u64; UNSCALE_MULTI_MAX_BATCH],
    pub offset: [u64; UNSCALE_MULTI_MAX_BATCH],
    pub count: [u64; UNSCALE_MULTI_MAX_BATCH],
    pub first_block: [u32; UNSCALE_MULTI_MAX_BATCH],
    pub flags: [u32; UNSCALE_MULTI_MAX_BATCH],
}

impl Default for FireUnscaleBatch {
    fn default() -> Self {
        Self {
            ptr: [0; UNSCALE_MULTI_MAX_BATCH],
            offset: [0; UNSCALE_MULTI_MAX_BATCH],
            count: [0; UNSCALE_MULTI_MAX_BATCH],
            first_block: [0; UNSCALE_MULTI_MAX_BATCH],
            flags: [0; UNSCALE_MULTI_MAX_BATCH],
        }
    }
}

/// Standalone NVRTC CUDA kernel for batched gradient unscaling and `Inf`/`NaN` detection across
/// up to 64 `F32`/`F16`/`BF16` gradient buffers per launch.
pub const CUDA_GRAD_SCALER_UNSCALE_BATCH_SRC: &str = concat!(
    cuda_dtype_header_str!(),
    r#"
struct FireUnscaleBatch {
    unsigned long long ptr[64];
    unsigned long long offset[64];
    unsigned long long count[64];
    unsigned int first_block[64];
    unsigned int flags[64];
};

extern "C" __global__ void fire_cuda_unscale_check_inf_batch(
    FireUnscaleBatch batch,
    int count,
    float inv_scale,
    unsigned int* overflow
) {
    if (count <= 0) {
        return;
    }
    int lo = 0;
    int hi = count;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (batch.first_block[mid] <= blockIdx.x) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    unsigned long long n = batch.count[lo];
    unsigned long long start =
        (unsigned long long)(blockIdx.x - batch.first_block[lo]) * 1024ULL;
    unsigned char* base = (unsigned char*)batch.ptr[lo];
    unsigned long long off = batch.offset[lo];
    unsigned int fl = batch.flags[lo];
    int dt_code = (int)(fl & 3u);
    int read_only = ((fl & 4u) != 0u) ? 1 : 0;
    int bad = 0;

    #pragma unroll
    for (unsigned long long j = 0ULL; j < 4ULL; ++j) {
        unsigned long long idx = start + (unsigned long long)threadIdx.x + j * 256ULL;
        if (idx < n) {
            float v = fire_load_elem(base, off + idx, dt_code) * inv_scale;
            float checked;
            if (dt_code == 1) {
                unsigned short bits = fire_f32_to_f16(v);
                checked = fire_f16_to_f32(bits);
                if (!read_only) {
                    ((unsigned short*)base)[off + idx] = bits;
                }
            } else if (dt_code == 2) {
                unsigned short bits = fire_f32_to_bf16(v);
                checked = fire_bf16_to_f32(bits);
                if (!read_only) {
                    ((unsigned short*)base)[off + idx] = bits;
                }
            } else {
                checked = v;
                if (!read_only) {
                    ((float*)base)[off + idx] = v;
                }
            }
            if (!isfinite(checked)) {
                bad = 1;
            }
        }
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int any_bad = __any_sync(0xffffffffu, bad);
    if (any_bad && ((threadIdx.x & 31u) == 0u)) {
        atomicOr(overflow, 1u);
    }
#else
    if (bad) {
        atomicOr(overflow, 1u);
    }
#endif
}
"#
);

/// Mutable or read-only borrow of a [`CudaBuffer`] for [`CudaUnscaleItem`].
pub(crate) enum CudaUnscaleBuf<'a> {
    Mut(&'a mut CudaBuffer),
    Ref(&'a CudaBuffer),
}

impl CudaUnscaleBuf<'_> {
    #[inline]
    fn as_buf(&self) -> &CudaBuffer {
        match self {
            Self::Mut(buf) => buf,
            Self::Ref(buf) => buf,
        }
    }
}

/// One contiguous CUDA gradient view passed to [`CudaContext::launch_unscale_check_inf`].
pub(crate) struct CudaUnscaleItem<'a> {
    pub buf: CudaUnscaleBuf<'a>,
    pub offset: usize,
    pub numel: usize,
    pub dtype: DType,
    pub read_only: bool,
}

struct ValidatedUnscaleItem {
    ptr: u64,
    offset: u64,
    numel: u64,
    flags: u32,
    blocks: u64,
    addr_begin: u128,
    addr_end: u128,
    read_only: bool,
}

impl CudaContext {
    fn launch_unscale_batch(
        &self,
        batch: &mut FireUnscaleBatch,
        count: usize,
        inv_scale: f32,
        overflow_ptr: u64,
        total_blocks: u32,
    ) -> FireResult<PtxCacheHit> {
        let mut count_i32 = i32::try_from(count).map_err(|_| {
            FireError::InvalidArgument(format!(
                "CudaContext::launch_unscale_check_inf: batch count {count} overflows i32"
            ))
        })?;
        let mut inv = inv_scale;
        let mut flag_ptr = overflow_ptr;
        let mut args = [
            arg_ptr(batch),
            arg_ptr(&mut count_i32),
            arg_ptr(&mut inv),
            arg_ptr(&mut flag_ptr),
        ];
        // SAFETY: Every item in `batch` was validated for pool ownership, dtype, and byte range;
        // `flag_ptr` points to a 4-byte zeroed device allocation in `self.pool`; arguments match
        // `fire_cuda_unscale_check_inf_batch` in `CUDA_GRAD_SCALER_UNSCALE_BATCH_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_unscale_check_inf_batch",
                CUDA_GRAD_SCALER_UNSCALE_BATCH_SRC,
                &[],
                [total_blocks, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Runs batched in-place or deferred read-only gradient unscaling and `Inf`/`NaN` overflow
    /// detection across `items`, returning `(found_inf, launch_count)`.
    pub(crate) fn launch_unscale_check_inf(
        &self,
        items: &mut [CudaUnscaleItem<'_>],
        inv_scale: f32,
    ) -> FireResult<(bool, usize)> {
        const OP: &str = "CudaContext::launch_unscale_check_inf";
        if !inv_scale.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: inv_scale must be finite, got {inv_scale}"
            )));
        }
        if items.is_empty() {
            return Ok((false, 0));
        }

        let mut validated = Vec::with_capacity(items.len());
        for item in items.iter() {
            let dt_code = cuda_nanochat_float_dtype_code(item.dtype)?;
            if !item.read_only && matches!(item.buf, CudaUnscaleBuf::Ref(_)) {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: mutable unscale item requires CudaUnscaleBuf::Mut"
                )));
            }
            let buf = item.buf.as_buf();
            self.ensure_pool_nc(buf, OP, "grad")?;
            let elem_bytes = item.dtype.byte_size();
            let offset_u64 = checked_u64(item.offset, OP, "offset")?;
            let numel_u64 = checked_u64(item.numel, OP, "numel")?;
            if item.numel == 0 {
                continue;
            }
            let byte_start = checked_elem_bytes(item.offset, elem_bytes, OP, "grad_offset")?;
            let byte_end = checked_range_bytes(item.offset, item.numel, elem_bytes, OP, "grad")?;
            ensure_buf_capacity(buf, byte_end, OP, "grad")?;

            let blocks = checked_u64(item.numel.div_ceil(UNSCALE_ELEMS_PER_BLOCK), OP, "blocks")?;
            if blocks > UNSCALE_MAX_BLOCKS {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: item numel {} requires {blocks} blocks exceeding limit {UNSCALE_MAX_BLOCKS}",
                    item.numel
                )));
            }
            let dev_ptr = buf.device_ptr();
            let flags = (dt_code as u32) | if item.read_only { 4u32 } else { 0u32 };
            validated.push(ValidatedUnscaleItem {
                ptr: dev_ptr,
                offset: offset_u64,
                numel: numel_u64,
                flags,
                blocks,
                addr_begin: u128::from(dev_ptr) + (byte_start as u128),
                addr_end: u128::from(dev_ptr) + (byte_end as u128),
                read_only: item.read_only,
            });
        }

        if validated.is_empty() {
            return Ok((false, 0));
        }

        let flag_buf = self.pool.alloc_zeroed(4)?;
        let flag_ptr = flag_buf.device_ptr();

        let mut batch = FireUnscaleBatch::default();
        let mut count = 0usize;
        let mut total_blocks = 0u64;
        let mut launches = 0usize;
        let mut active_ranges: Vec<(u128, u128, bool)> =
            Vec::with_capacity(UNSCALE_MULTI_MAX_BATCH);

        for item in &validated {
            let conflicts = active_ranges.iter().any(|&(pb, pe, prev_ro)| {
                (!item.read_only || !prev_ro) && item.addr_begin < pe && pb < item.addr_end
            });
            if count == UNSCALE_MULTI_MAX_BATCH
                || (count > 0
                    && (total_blocks.saturating_add(item.blocks) > UNSCALE_MAX_BLOCKS || conflicts))
            {
                self.launch_unscale_batch(
                    &mut batch,
                    count,
                    inv_scale,
                    flag_ptr,
                    total_blocks as u32,
                )?;
                launches += 1;
                batch = FireUnscaleBatch::default();
                count = 0;
                total_blocks = 0;
                active_ranges.clear();
            }
            batch.ptr[count] = item.ptr;
            batch.offset[count] = item.offset;
            batch.count[count] = item.numel;
            batch.first_block[count] = total_blocks as u32;
            batch.flags[count] = item.flags;
            active_ranges.push((item.addr_begin, item.addr_end, item.read_only));
            count += 1;
            total_blocks += item.blocks;
        }
        if count > 0 {
            self.launch_unscale_batch(&mut batch, count, inv_scale, flag_ptr, total_blocks as u32)?;
            launches += 1;
        }

        let raw = flag_buf.read_to_host_bytes()?;
        if raw.len() < 4 {
            return Err(FireError::BackendError(format!(
                "{OP}: overflow flag readback returned {} bytes, expected 4",
                raw.len()
            )));
        }
        let found_inf = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) != 0;
        Ok((found_inf, launches))
    }
}
