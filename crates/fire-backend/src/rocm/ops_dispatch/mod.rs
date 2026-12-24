//! `RocmContext` HIP kernel dispatchers, host/device buffer transfer helpers,
//! test-injectable ROCm context registry, and host-RAM mock HIP simulator.

mod argext;
mod core_quant;
mod flex_attention;
mod fractional_sparse;
mod mock_runtime;
mod mock_runtime_dtype17;
mod moe_longtail;
mod reduce_scatter;
mod reduce_sim;
mod spatial_bwd;
mod spatial_fft;
mod spatial_sim;

#[cfg(test)]
mod core_tests;
#[cfg(test)]
mod flex_sparse_tests;
#[cfg(test)]
mod reduce_spatial_tests;

pub use flex_attention::FlexAttentionRocmParams;

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{DType, FireError, FireResult, Shape};

use crate::rocm::driver::HipDevicePtr;
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{StorageBuffer, TensorView};

pub(super) const BLOCK_1D: u32 = 256;
pub(super) const TILE_2D: u32 = 16;
pub(super) const MOCK_ROCM_DEVICE_NAME: &str = "Mock ROCm GPU";

/// Opcodes switched inside [`HIP_SPECIAL_BITWISE_MASKED_SRC`] (`fire_hip_special_unary`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RocmSpecialUnaryOp {
    Lgamma = 0,
    Digamma = 1,
    Erf = 2,
    Erfc = 3,
    Ndtr = 4,
    I0 = 5,
    Sinc = 6,
    Entr = 7,
    Logit = 8,
    Exp2 = 9,
    Log2 = 10,
    Log10 = 11,
    Tan = 12,
    Asinh = 13,
    Acosh = 14,
    Atanh = 15,
    Cbrt = 16,
}

/// Opcodes switched inside [`HIP_SPECIAL_BITWISE_MASKED_SRC`] (`fire_hip_special_binary`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RocmSpecialBinaryOp {
    Atan2 = 0,
    Hypot = 1,
    Pow = 2,
    Copysign = 3,
    Fmod = 4,
    Remainder = 5,
    Xlogy = 6,
    Xlog1py = 7,
    LogAddExp = 8,
    LogAddExp2 = 9,
}

/// Opcodes switched inside [`HIP_SPECIAL_BITWISE_MASKED_SRC`] (`fire_hip_bitwise_int`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RocmBitwiseOp {
    And = 0,
    Or = 1,
    Xor = 2,
    Not = 3,
    LeftShift = 4,
    RightShift = 5,
    LogicalRightShift = 6,
}

/// Opcodes switched inside [`HIP_SPECIAL_BITWISE_MASKED_SRC`] (`fire_hip_masked_reduce`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum RocmMaskedReduceOp {
    Sum = 0,
    Mean = 1,
    Max = 2,
    Min = 3,
}

static TEST_ROCM_CONTEXTS: OnceLock<Mutex<HashMap<usize, Arc<RocmContext>>>> = OnceLock::new();

#[inline]
fn test_rocm_context_map() -> &'static Mutex<HashMap<usize, Arc<RocmContext>>> {
    TEST_ROCM_CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Returns an already-installed test mock [`RocmContext`] for `ordinal` if present.
pub fn existing_test_rocm_context(ordinal: usize) -> Option<Arc<RocmContext>> {
    TEST_ROCM_CONTEXTS.get().and_then(|map| {
        map.lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&ordinal)
            .cloned()
    })
}

/// Resolves the [`RocmContext`] for `rocm:<ordinal>` used by backend dispatchers.
///
/// Checks test-injected mock contexts first, then any live initialized context in
/// [`crate::rocm::existing_rocm_context`], and finally delegates to
/// [`crate::rocm::rocm_context_for_ordinal`]. Never panics on hosts without AMD ROCm drivers.
pub fn rocm_dispatch_context(ordinal: usize) -> FireResult<Arc<RocmContext>> {
    if let Some(ctx) = existing_test_rocm_context(ordinal) {
        return Ok(ctx);
    }
    if let Some(ctx) = super::existing_rocm_context(ordinal) {
        return Ok(ctx);
    }
    super::rocm_context_for_ordinal(ordinal)
}

/// Installs a [`RocmContext`] (typically from [`new_mock_rocm_context`]) for `rocm:<ordinal>`
/// into both the dispatch test registry and the crate ROCm context map, returning any previously
/// installed test context.
pub fn install_test_rocm_context(
    ordinal: usize,
    ctx: Arc<RocmContext>,
) -> Option<Arc<RocmContext>> {
    {
        let mut live = super::rocm_context_map()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        live.insert(ordinal, Arc::clone(&ctx));
    }
    let mut guard = test_rocm_context_map()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.insert(ordinal, ctx)
}

/// Removes and returns any registered test [`RocmContext`] for `rocm:<ordinal>` from both the
/// dispatch test registry and the crate ROCm context map.
pub fn remove_test_rocm_context(ordinal: usize) -> Option<Arc<RocmContext>> {
    {
        let mut live = super::rocm_context_map()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        live.remove(&ordinal);
    }
    TEST_ROCM_CONTEXTS.get().and_then(|map| {
        map.lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&ordinal)
    })
}

/// RAII guard for test-injected ROCm contexts that removes (or restores) the ordinal on [`Drop`],
/// ensuring assertion panics never leave a mock ordinal installed in the global registries.
#[cfg(test)]
pub(crate) struct MockRocmContextGuard {
    ordinal: usize,
    previous: Option<Arc<RocmContext>>,
    active: bool,
}

#[cfg(test)]
impl MockRocmContextGuard {
    pub(crate) fn install(ordinal: usize, ctx: Arc<RocmContext>) -> Self {
        let previous = install_test_rocm_context(ordinal, ctx);
        Self {
            ordinal,
            previous,
            active: true,
        }
    }

    pub(crate) fn previous(&self) -> Option<&Arc<RocmContext>> {
        self.previous.as_ref()
    }

    pub(crate) fn remove(mut self) -> Option<Arc<RocmContext>> {
        self.active = false;
        let removed = remove_test_rocm_context(self.ordinal);
        if let Some(prev) = self.previous.take() {
            let _ = install_test_rocm_context(self.ordinal, prev);
        }
        removed
    }
}

#[cfg(test)]
impl Drop for MockRocmContextGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            let _ = remove_test_rocm_context(self.ordinal);
            if let Some(prev) = self.previous.take() {
                let _ = install_test_rocm_context(self.ordinal, prev);
            }
        }
    }
}

/// Creates a self-contained host-RAM-backed mock [`RocmContext`] for `rocm:<ordinal>` with
/// simulated VRAM, HIPRTC HSACO cache, hipBLAS SGEMM, and real-math mock kernel execution.
pub fn new_mock_rocm_context(ordinal: usize) -> FireResult<Arc<RocmContext>> {
    mock_runtime::new_mock_rocm_context(ordinal)
}

/// Alias for [`new_mock_rocm_context`] for test suites constructing mock ROCm contexts.
pub fn create_mock_rocm_context_for_test(ordinal: usize) -> FireResult<Arc<RocmContext>> {
    new_mock_rocm_context(ordinal)
}

/// Returns the cumulative number of HIP kernel and hipBLAS launches executed by the built-in
/// mock ROCm runtime (diagnostic counter for tests).
pub fn mock_rocm_launch_count() -> usize {
    mock_runtime::launch_count()
}

#[inline]
pub(super) fn require_pool(
    ctx: &RocmContext,
    buf: &RocmBuffer,
    op: &str,
    name: &str,
) -> FireResult<()> {
    if !buf.belongs_to_pool(&ctx.pool) {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: buffer '{name}' (rocm:{}) does not belong to context rocm:{}",
            buf.ordinal(),
            ctx.ordinal()
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn require_elem_capacity(
    buf: &RocmBuffer,
    offset_elems: usize,
    count_elems: usize,
    elem_bytes: usize,
    op: &str,
    name: &str,
) -> FireResult<()> {
    let total_elems = offset_elems.checked_add(count_elems).ok_or_else(|| {
        FireError::InvalidArgument(format!("{op}: '{name}' element span overflows usize"))
    })?;
    let need_bytes = total_elems.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!("{op}: '{name}' byte span overflows usize"))
    })?;
    if buf.len() < need_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: buffer '{name}' too small: got {} bytes, need at least {need_bytes} bytes",
            buf.len()
        )));
    }
    if count_elems > 0 && elem_bytes > 0 && buf.device_ptr().is_null() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{name}' has null device pointer for {need_bytes}-byte access"
        )));
    }
    Ok(())
}

#[inline]
pub(super) fn validate_rocm_view_bounds<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<&'a RocmBuffer> {
    let buf = match view.buf {
        StorageBuffer::Rocm(b) => b,
        other => {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: expected Device::Rocm for '{name}', got {}",
                other.device()
            )));
        }
    };
    require_pool(ctx, buf, op, name)?;
    if view.shape.dims().len() != view.strides.as_slice().len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{name}' shape rank {} does not match strides len {}",
            view.shape.dims().len(),
            view.strides.as_slice().len()
        )));
    }
    let numel = view.shape.checked_numel()?;
    if numel > 0 {
        let elem_bytes = view.dtype.byte_size();
        let max_elem = if view.is_contiguous() {
            view.offset
                .checked_add(numel - 1)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' offset overflow")))?
        } else {
            let mut max_off = view.offset;
            for (&d, &s) in view.shape.dims().iter().zip(view.strides.as_slice()) {
                let term = (d - 1).checked_mul(s).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{name}' stride span overflow"))
                })?;
                max_off = max_off.checked_add(term).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{name}' max offset overflow"))
                })?;
            }
            max_off
        };
        let need_elems = max_elem
            .checked_add(1)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' end overflow")))?;
        let need_bytes = need_elems
            .checked_mul(elem_bytes)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' byte span overflow")))?;
        if buf.len() < need_bytes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: buffer '{name}' too small: got {} bytes, need at least {need_bytes} bytes",
                buf.len()
            )));
        }
        if elem_bytes > 0 && buf.device_ptr().is_null() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: buffer '{name}' has null device pointer for {need_bytes}-byte access"
            )));
        }
    }
    Ok(buf)
}

#[inline]
pub(super) fn checked_grid_1d(n: usize, op: &str) -> FireResult<u32> {
    let blocks = n.div_ceil(BLOCK_1D as usize);
    u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: 1D grid size ({blocks} blocks for {n} items) overflows u32"
        ))
    })
}

#[inline]
pub(super) fn checked_grid_tile(dim: u32, op: &str) -> FireResult<u32> {
    let blocks = (dim as u64).div_ceil(u64::from(TILE_2D));
    u32::try_from(blocks)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: 2D tile grid overflows u32")))
}

#[inline]
pub(super) fn checked_u64(v: usize, op: &str, label: &str) -> FireResult<u64> {
    u64::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u64")))
}

#[inline]
pub(super) fn checked_u32(v: usize, op: &str, label: &str) -> FireResult<u32> {
    u32::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u32")))
}

#[inline]
pub(super) fn is_mock_rocm(ctx: &RocmContext) -> bool {
    ctx.device_name() == MOCK_ROCM_DEVICE_NAME
}

#[inline]
pub(super) fn checked_bytes(elems: usize, elem_bytes: usize, op: &str) -> FireResult<usize> {
    elems
        .checked_mul(elem_bytes)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op}: byte size overflows usize")))
}

pub(super) enum RocmBufRef<'a> {
    Borrowed(&'a RocmBuffer),
    Owned(RocmBuffer),
}

impl RocmBufRef<'_> {
    #[inline]
    pub(super) fn as_buf(&self) -> &RocmBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    pub(super) fn device_ptr(&self) -> HipDevicePtr {
        self.as_buf().device_ptr()
    }
}

#[inline]
pub(super) fn index_is_i64(dtype: DType, op: &str, name: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "{op}: '{name}' must have dtype I32 or I64, got {other}"
        ))),
    }
}

#[inline]
pub(super) fn require_rocm_view<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
    require_contiguous: bool,
) -> FireResult<&'a RocmBuffer> {
    let buf = match view.buf {
        StorageBuffer::Rocm(b) => b,
        other => {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: '{name}' must reside on Device::Rocm, got {}",
                other.device()
            )));
        }
    };
    if !buf.belongs_to_pool(&ctx.pool) {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' (rocm:{}) does not belong to context rocm:{}",
            buf.ordinal(),
            ctx.ordinal()
        )));
    }
    if view.shape.dims().len() != view.strides.as_slice().len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{name}' shape rank {} does not match strides len {}",
            view.shape.dims().len(),
            view.strides.as_slice().len()
        )));
    }
    if require_contiguous && !view.is_contiguous() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: '{name}' must be contiguous on ROCm"
        )));
    }
    let numel = view.shape.checked_numel()?;
    if numel > 0 {
        let elem_bytes = view.dtype.byte_size();
        let max_elem = if view.is_contiguous() {
            view.offset
                .checked_add(numel - 1)
                .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' offset overflow")))?
        } else {
            let mut max_off = view.offset;
            for (&d, &s) in view.shape.dims().iter().zip(view.strides.as_slice()) {
                let term = (d - 1).checked_mul(s).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{name}' stride span overflow"))
                })?;
                max_off = max_off.checked_add(term).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{op}: '{name}' max offset overflow"))
                })?;
            }
            max_off
        };
        let need_elems = max_elem
            .checked_add(1)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' end overflow")))?;
        let need_bytes = checked_bytes(need_elems, elem_bytes, op)?;
        if buf.len() < need_bytes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: buffer '{name}' too small: got {} bytes, need at least {need_bytes} bytes",
                buf.len()
            )));
        }
        if elem_bytes > 0 && buf.device_ptr().is_null() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: buffer '{name}' has null device pointer for {need_bytes}-byte access"
            )));
        }
    }
    Ok(buf)
}

pub(super) fn ensure_contiguous_rocm<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<(RocmBufRef<'a>, usize)> {
    let buf = require_rocm_view(ctx, view, op, name, false)?;
    let numel = view.shape.checked_numel()?;
    if view.is_contiguous() {
        return Ok((RocmBufRef::Borrowed(buf), view.offset));
    }
    if numel == 0 {
        return Ok((RocmBufRef::Owned(ctx.alloc_zeroed(0)?), 0));
    }
    let elem_bytes = view.dtype.byte_size();
    let src_bytes = buf.read_to_host_bytes()?;
    let out_bytes = checked_bytes(numel, elem_bytes, op)?;
    let mut dense = vec![0u8; out_bytes];
    for flat in 0..numel {
        let elem_off = view.strides.offset_for_flat(view.shape, view.offset, flat);
        let src_start = elem_off.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: '{name}' element offset overflow"))
        })?;
        let src_end = src_start.checked_add(elem_bytes).ok_or_else(|| {
            FireError::OutOfBounds(format!("{op}: '{name}' element end overflow"))
        })?;
        let src_slice = src_bytes.get(src_start..src_end).ok_or_else(|| {
            FireError::OutOfBounds(format!(
                "{op}: '{name}' element {elem_off} out of bounds for {} bytes",
                src_bytes.len()
            ))
        })?;
        let dst_start = flat * elem_bytes;
        dense[dst_start..dst_start + elem_bytes].copy_from_slice(src_slice);
    }
    let owned = ctx.alloc_from_bytes(&dense)?;
    Ok((RocmBufRef::Owned(owned), 0))
}

#[inline]
pub(super) fn validate_dim_and_layout(
    shape: &Shape,
    dim: usize,
    op: &str,
) -> FireResult<(usize, usize, usize)> {
    let rank = shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        return Ok((1, 1, 1));
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {shape}"
        )));
    }
    let dims = shape.dims();
    let outer = dims[..dim].iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: outer dims overflow usize")))
    })?;
    let axis = dims[dim];
    let inner = dims[dim + 1..].iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: inner dims overflow usize")))
    })?;
    Ok((outer, axis, inner))
}

pub(super) fn pack_u64_slice_bytes(vals: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn read_device_err_flag(flag_buf: &RocmBuffer) -> FireResult<u32> {
    let bytes = flag_buf.read_to_host_bytes()?;
    if bytes.len() >= 4 {
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    } else {
        Ok(0)
    }
}

pub(super) fn require_rocm_view_w13<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<&'a RocmBuffer> {
    let StorageBuffer::Rocm(buf) = view.buf else {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' expected Device::Rocm storage, got {}",
            view.buf.device()
        )));
    };
    if !buf.belongs_to_pool(&ctx.pool) {
        return Err(FireError::DeviceMismatch(format!(
            "{op}: '{name}' buffer on rocm:{} does not belong to context rocm:{}",
            buf.ordinal(),
            ctx.ordinal()
        )));
    }
    let numel = view.shape.checked_numel()?;
    if numel == 0 {
        return Ok(buf);
    }
    let dims = view.shape.dims();
    let strides = view.strides.as_slice();
    if dims.len() != strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{name}' strides len {} != rank {}",
            strides.len(),
            dims.len()
        )));
    }
    let mut max_elem = view.offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        if d > 1 {
            let span = (d - 1).checked_mul(s).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{name}' stride span overflow"))
            })?;
            max_elem = max_elem.checked_add(span).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{name}' max element overflow"))
            })?;
        }
    }
    let needed_elems = max_elem
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: '{name}' element bound overflow")))?;
    let needed_bytes = checked_bytes(needed_elems, view.dtype.byte_size(), op)?;
    if needed_bytes > buf.len() {
        return Err(FireError::OutOfBounds(format!(
            "{op}: '{name}' requires {needed_bytes} bytes, buffer has {}",
            buf.len()
        )));
    }
    Ok(buf)
}

/// Returns a contiguous ROCm buffer and element offset for `view`, materializing strided inputs
/// purely on-device via `RocmContext::run_contiguous_copy` with zero host fallback.
pub(super) fn ensure_contiguous_rocm_w13<'a>(
    ctx: &RocmContext,
    view: &TensorView<'a>,
    op: &str,
    name: &str,
) -> FireResult<(RocmBufRef<'a>, usize)> {
    let buf = require_rocm_view_w13(ctx, view, op, name)?;
    if view.is_contiguous() {
        return Ok((RocmBufRef::Borrowed(buf), view.offset));
    }
    if view.shape.checked_numel()? == 0 {
        return Ok((RocmBufRef::Owned(ctx.alloc_zeroed(0)?), 0));
    }
    let dense = ctx.run_contiguous_copy(*view)?;
    Ok((RocmBufRef::Owned(dense), 0))
}
