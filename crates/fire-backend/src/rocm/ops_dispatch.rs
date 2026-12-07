//! Wave 11 Group 25 `RocmContext` core & extended HIP kernel launchers, host/device buffer
//! transfer helpers, test-injectable ROCm context registry, and host-RAM mock HIP simulator.

use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use fire_types::{DType, FireError, FireResult};

use crate::rocm::driver::HipDevicePtr;
use crate::rocm::hiprtc::HsacoCacheHit;
use crate::rocm::kernels::{
    rocm_binary_op_code, rocm_float_dtype_code, rocm_reduce_op_code, rocm_unary_op_code,
    HIP_BINARY_SRC, HIP_MATMUL_SRC, HIP_NORM_EXT_SRC, HIP_QUANT_SRC, HIP_REDUCE_SRC,
    HIP_RMS_NORM_SRC, HIP_SOFTMAX_SRC, HIP_SPECIAL_BITWISE_MASKED_SRC, HIP_TENSOR_OPS_SRC,
    HIP_UNARY_SRC,
};
use crate::rocm::kernels_wave13::{wave13_dtype17_code, HIP_WAVE13_DTYPE17_OPS_SRC};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::{BinaryOp, ReduceOp, StorageBuffer, TensorView, UnaryOp};

const BLOCK_1D: u32 = 256;
const TILE_2D: u32 = 16;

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
    mock_rocm_runtime::new_mock_rocm_context(ordinal)
}

/// Alias for [`new_mock_rocm_context`] for test suites constructing mock ROCm contexts.
pub fn create_mock_rocm_context_for_test(ordinal: usize) -> FireResult<Arc<RocmContext>> {
    new_mock_rocm_context(ordinal)
}

/// Returns the cumulative number of HIP kernel and hipBLAS launches executed by the built-in
/// mock ROCm runtime (diagnostic counter for tests).
pub fn mock_rocm_launch_count() -> usize {
    mock_rocm_runtime::launch_count()
}

// ============================================================================
// Buffer Validation & Grid Sizing Helpers
// ============================================================================

#[inline]
fn require_pool(ctx: &RocmContext, buf: &RocmBuffer, op: &str, name: &str) -> FireResult<()> {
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
fn require_elem_capacity(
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
fn validate_rocm_view_bounds<'a>(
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
fn checked_grid_1d(n: usize, op: &str) -> FireResult<u32> {
    let blocks = n.div_ceil(BLOCK_1D as usize);
    u32::try_from(blocks).map_err(|_| {
        FireError::InvalidArgument(format!(
            "{op}: 1D grid size ({blocks} blocks for {n} items) overflows u32"
        ))
    })
}

#[inline]
fn checked_grid_tile(dim: u32, op: &str) -> FireResult<u32> {
    let blocks = (dim as u64).div_ceil(u64::from(TILE_2D));
    u32::try_from(blocks)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: 2D tile grid overflows u32")))
}

#[inline]
fn checked_u64(v: usize, op: &str, label: &str) -> FireResult<u64> {
    u64::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u64")))
}

#[inline]
fn checked_u32(v: usize, op: &str, label: &str) -> FireResult<u32> {
    u32::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: {label} ({v}) overflows u32")))
}

impl RocmContext {
    /// Copies all logical bytes from `buf` on this ROCm context's pool to host memory.
    pub fn copy_to_host_bytes(&self, buf: &RocmBuffer) -> FireResult<Vec<u8>> {
        require_pool(self, buf, "RocmContext::copy_to_host_bytes", "buf")?;
        buf.read_to_host_bytes()
    }

    /// Overwrites all logical bytes of `buf` on this ROCm context's pool from `data`.
    pub fn write_from_host_bytes(&self, buf: &mut RocmBuffer, data: &[u8]) -> FireResult<()> {
        require_pool(self, buf, "RocmContext::write_from_host_bytes", "buf")?;
        buf.write_from_host_bytes(data)
    }

    /// Launches `fire_hip_unary` (float) or `fire_hip_int_unary17_kernel` (integer including `I16`/`U16`/`U32`/`U64`)
    /// on `x[x_offset..x_offset+n] -> out[0..n]`.
    pub fn launch_unary(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        x_offset: usize,
        n: usize,
        op: UnaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_unary";
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(x, x_offset, n, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if dtype.is_integer() {
            if !matches!(
                op,
                UnaryOp::Neg | UnaryOp::Abs | UnaryOp::Sign | UnaryOp::Relu | UnaryOp::Square
            ) {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: integer dtype {dtype} does not support unary op {op:?}"
                )));
            }
            if n == 0 {
                return Ok(HsacoCacheHit::Memory);
            }
            let mut x_ptr: HipDevicePtr = x.device_ptr();
            let mut out_ptr: HipDevicePtr = out.device_ptr();
            let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = rocm_unary_op_code(op);
            let mut dt_code = wave13_dtype17_code(dtype);
            let grid_x = checked_grid_1d(n, OP)?;
            let mut args: [*mut c_void; 6] = [
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut x_off_u64 as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut op_code as *mut u32).cast(),
                (&mut dt_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `fire_hip_int_unary17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
            // buffers were verified for pool ownership and byte capacity above.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_int_unary17_kernel",
                    HIP_WAVE13_DTYPE17_OPS_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr: HipDevicePtr = x.device_ptr();
        let mut out_ptr: HipDevicePtr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = rocm_unary_op_code(op);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 6] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_unary` signature in `HIP_UNARY_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_unary",
                HIP_UNARY_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_binary_dense` (float) or `fire_hip_int_binary17_kernel` (integer
    /// including `I16`/`U16`/`U32`/`U64`) on `a[a_off..a_off+n] op b[b_off..b_off+n] -> out[0..n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_binary_dense(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        out: &mut RocmBuffer,
        a_offset: usize,
        b_offset: usize,
        n: usize,
        op: BinaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_binary_dense";
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, b, OP, "b")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(a, a_offset, n, elem_bytes, OP, "a")?;
        require_elem_capacity(b, b_offset, n, elem_bytes, OP, "b")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if dtype.is_integer() {
            if n == 0 {
                return Ok(HsacoCacheHit::Memory);
            }
            let mut a_ptr = a.device_ptr();
            let mut b_ptr = b.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut a_off_u64 = checked_u64(a_offset, OP, "a_offset")?;
            let mut b_off_u64 = checked_u64(b_offset, OP, "b_offset")?;
            let mut n_u64 = checked_u64(n, OP, "n")?;
            let mut op_code = rocm_binary_op_code(op);
            let mut dt_code = wave13_dtype17_code(dtype);
            let grid_x = checked_grid_1d(n, OP)?;
            let mut args: [*mut c_void; 8] = [
                (&mut a_ptr as *mut HipDevicePtr).cast(),
                (&mut b_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut a_off_u64 as *mut u64).cast(),
                (&mut b_off_u64 as *mut u64).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut op_code as *mut u32).cast(),
                (&mut dt_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `fire_hip_int_binary17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
            // buffers were verified for pool ownership and byte capacity above.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_int_binary17_kernel",
                    HIP_WAVE13_DTYPE17_OPS_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off_u64 = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off_u64 = checked_u64(b_offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = rocm_binary_op_code(op);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off_u64 as *mut u64).cast(),
            (&mut b_off_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_binary_dense` signature in `HIP_BINARY_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_binary_dense",
                HIP_BINARY_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_matmul_tiled` for batched row-major `[batch, m, k] @ [batch, k, n] -> [batch, m, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_matmul_tiled(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        c: &mut RocmBuffer,
        a_offset: usize,
        b_offset: usize,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_matmul_tiled";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, b, OP, "b")?;
        require_pool(self, c, OP, "c")?;

        let a_elems = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(k))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: A dims overflow usize")))?;
        let b_elems = batch
            .checked_mul(k)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: B dims overflow usize")))?;
        let c_elems = batch
            .checked_mul(m)
            .and_then(|v| v.checked_mul(n))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: C dims overflow usize")))?;

        require_elem_capacity(a, a_offset, a_elems, elem_bytes, OP, "a")?;
        require_elem_capacity(b, b_offset, b_elems, elem_bytes, OP, "b")?;
        require_elem_capacity(c, 0, c_elems, elem_bytes, OP, "c")?;

        if batch == 0 || m == 0 || n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut c_ptr = c.device_ptr();
        let mut a_off_u64 = checked_u64(a_offset, OP, "a_offset")?;
        let mut b_off_u64 = checked_u64(b_offset, OP, "b_offset")?;
        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let grid_x = checked_grid_tile(n_u32, OP)?;
        let grid_y = checked_grid_tile(m_u32, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut c_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off_u64 as *mut u64).cast(),
            (&mut b_off_u64 as *mut u64).cast(),
            (&mut batch_u32 as *mut u32).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_matmul_tiled` signature in `HIP_MATMUL_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_matmul_tiled",
                HIP_MATMUL_SRC,
                &[],
                [grid_x, grid_y, batch_u32],
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_softmax` (`softmax` or `log_softmax` along `[outer, axis, inner]`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_softmax(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        log_mode: bool,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_softmax";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let total_elems = outer
            .checked_mul(axis)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: dims overflow usize")))?;
        require_elem_capacity(x, x_offset, total_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, total_elems, elem_bytes, OP, "out")?;

        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        if slices == 0 || axis == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut log_i32 = i32::from(log_mode);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut log_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_softmax` signature in `HIP_SOFTMAX_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_softmax",
                HIP_SOFTMAX_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_rms_norm` over `[rows, dim]` with optional affine `weight[dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_rms_norm(
        &self,
        x: &RocmBuffer,
        weight: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        x_offset: usize,
        w_offset: usize,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_rms_norm";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let total_elems = rows
            .checked_mul(dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*dim overflows usize")))?;
        require_elem_capacity(x, x_offset, total_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, total_elems, elem_bytes, OP, "out")?;

        let (mut w_ptr, mut has_weight): (HipDevicePtr, i32) = if let Some(w) = weight {
            require_pool(self, w, OP, "weight")?;
            require_elem_capacity(w, w_offset, dim, elem_bytes, OP, "weight")?;
            (w.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };

        if rows == 0 || dim == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut w_off_u64 = checked_u64(w_offset, OP, "w_offset")?;
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_val = eps;
        let grid_x = checked_grid_1d(rows, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut w_off_u64 as *mut u64).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut dim_u64 as *mut u64).cast(),
            (&mut eps_val as *mut f32).cast(),
            (&mut has_weight as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_rms_norm` signature in `HIP_RMS_NORM_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_rms_norm",
                HIP_RMS_NORM_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_layer_norm_fwd` over dense zero-offset `[rows, dim]` with optional
    /// affine `weight`/`bias` and optional `f32` `mean_out`/`rstd_out` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_layer_norm(
        &self,
        x: &RocmBuffer,
        weight: Option<&RocmBuffer>,
        bias: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        mean_out: Option<&mut RocmBuffer>,
        rstd_out: Option<&mut RocmBuffer>,
        rows: usize,
        dim: usize,
        eps: f32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_layer_norm";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let total_elems = rows
            .checked_mul(dim)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: rows*dim overflows usize")))?;
        require_elem_capacity(x, 0, total_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, total_elems, elem_bytes, OP, "out")?;

        let (mut w_ptr, mut has_weight): (HipDevicePtr, i32) = if let Some(w) = weight {
            require_pool(self, w, OP, "weight")?;
            require_elem_capacity(w, 0, dim, elem_bytes, OP, "weight")?;
            (w.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };
        let (mut b_ptr, mut has_bias): (HipDevicePtr, i32) = if let Some(b) = bias {
            require_pool(self, b, OP, "bias")?;
            require_elem_capacity(b, 0, dim, elem_bytes, OP, "bias")?;
            (b.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };
        let mut mean_ptr: HipDevicePtr = if let Some(m) = mean_out {
            require_pool(self, m, OP, "mean_out")?;
            require_elem_capacity(m, 0, rows, 4, OP, "mean_out")?;
            m.device_ptr()
        } else {
            ptr::null_mut()
        };
        let mut rstd_ptr: HipDevicePtr = if let Some(r) = rstd_out {
            require_pool(self, r, OP, "rstd_out")?;
            require_elem_capacity(r, 0, rows, 4, OP, "rstd_out")?;
            r.device_ptr()
        } else {
            ptr::null_mut()
        };

        if rows == 0 || dim == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut rows_u64 = checked_u64(rows, OP, "rows")?;
        let mut dim_u64 = checked_u64(dim, OP, "dim")?;
        let mut eps_val = eps;
        let grid_x = checked_grid_1d(rows, OP)?;

        let mut args: [*mut c_void; 12] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut mean_ptr as *mut HipDevicePtr).cast(),
            (&mut rstd_ptr as *mut HipDevicePtr).cast(),
            (&mut rows_u64 as *mut u64).cast(),
            (&mut dim_u64 as *mut u64).cast(),
            (&mut eps_val as *mut f32).cast(),
            (&mut has_weight as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_layer_norm_fwd` signature in `HIP_NORM_EXT_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_layer_norm_fwd",
                HIP_NORM_EXT_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_reduce_axis` (float) or `fire_hip_int_reduce17_kernel` (integer including
    /// `I16`/`U16`/`U32`/`U64` for `Sum`/`Max`) reducing `[outer, axis, inner] -> [outer, inner]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_reduce_axis(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op: ReduceOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_reduce_axis";
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;

        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let in_elems = slices.checked_mul(axis).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: input dims overflow usize"))
        })?;
        require_elem_capacity(x, x_offset, in_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, slices, elem_bytes, OP, "out")?;

        if dtype.is_integer() {
            let mut int_op: u32 = match op {
                ReduceOp::Sum => 0,
                ReduceOp::Max => 2,
                other => {
                    return Err(FireError::DTypeMismatch(format!(
                        "{OP}: integer dtype {dtype} does not support reduction {other:?}"
                    )));
                }
            };
            if slices == 0 {
                return Ok(HsacoCacheHit::Memory);
            }
            if axis == 0 && op == ReduceOp::Max {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: axis must be > 0 for HIP integer max reduction"
                )));
            }
            let mut x_ptr = x.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
            let mut outer_u64 = checked_u64(outer, OP, "outer")?;
            let mut axis_u64 = checked_u64(axis, OP, "axis")?;
            let mut inner_u64 = checked_u64(inner, OP, "inner")?;
            let mut dt_code = wave13_dtype17_code(dtype);
            let mut out_dt_code = dt_code;
            let grid_x = checked_grid_1d(slices, OP)?;
            let mut args: [*mut c_void; 9] = [
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut x_off_u64 as *mut u64).cast(),
                (&mut outer_u64 as *mut u64).cast(),
                (&mut axis_u64 as *mut u64).cast(),
                (&mut inner_u64 as *mut u64).cast(),
                (&mut int_op as *mut u32).cast(),
                (&mut dt_code as *mut i32).cast(),
                (&mut out_dt_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `fire_hip_int_reduce17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
            // buffers were verified for pool ownership and byte capacity above.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_int_reduce17_kernel",
                    HIP_WAVE13_DTYPE17_OPS_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }

        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        if slices == 0 {
            return Ok(HsacoCacheHit::Memory);
        }
        if axis == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: axis must be > 0 for HIP axis reduction kernel"
            )));
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off_u64 = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_code = rocm_reduce_op_code(op);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off_u64 as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_reduce_axis` signature in `HIP_REDUCE_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_reduce_axis",
                HIP_REDUCE_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_int4_linear` (`[m, k] @ W_int4[n, k]^T + bias -> [m, n]`).
    ///
    /// Note: `zeros` (if provided) holds `f32` per-group zero points matching `HIP_QUANT_SRC`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_int4_linear(
        &self,
        x: &RocmBuffer,
        w_packed: &RocmBuffer,
        scales: &RocmBuffer,
        zeros: Option<&RocmBuffer>,
        bias: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_int4_linear";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if group_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: group_size must be > 0"
            )));
        }
        require_pool(self, x, OP, "x")?;
        require_pool(self, w_packed, OP, "w_packed")?;
        require_pool(self, scales, OP, "scales")?;
        require_pool(self, out, OP, "out")?;

        let packed_k = k.div_ceil(2);
        let groups_per_row = k.div_ceil(group_size);
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*k overflows usize")))?;
        let w_bytes = n.checked_mul(packed_k).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*packed_k overflows usize"))
        })?;
        let g_elems = n.checked_mul(groups_per_row).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*groups_per_row overflows usize"))
        })?;
        let out_elems = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflows usize")))?;

        require_elem_capacity(x, 0, x_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(w_packed, 0, w_bytes, 1, OP, "w_packed")?;
        require_elem_capacity(scales, 0, g_elems, 4, OP, "scales")?;
        require_elem_capacity(out, 0, out_elems, elem_bytes, OP, "out")?;

        let (mut z_ptr, mut has_zeros): (HipDevicePtr, i32) = if let Some(z) = zeros {
            require_pool(self, z, OP, "zeros")?;
            require_elem_capacity(z, 0, g_elems, 4, OP, "zeros")?;
            (z.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };
        let (mut b_ptr, mut has_bias): (HipDevicePtr, i32) = if let Some(b) = bias {
            require_pool(self, b, OP, "bias")?;
            require_elem_capacity(b, 0, n, elem_bytes, OP, "bias")?;
            (b.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };

        if m == 0 || n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w_packed.device_ptr();
        let mut s_ptr = scales.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut g_u32 = checked_u32(group_size, OP, "group_size")?;
        let grid_x = checked_grid_tile(n_u32, OP)?;
        let grid_y = checked_grid_tile(m_u32, OP)?;

        let mut args: [*mut c_void; 13] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut s_ptr as *mut HipDevicePtr).cast(),
            (&mut z_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut g_u32 as *mut u32).cast(),
            (&mut has_zeros as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int4_linear` signature in `HIP_QUANT_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int4_linear",
                HIP_QUANT_SRC,
                &[],
                [grid_x, grid_y, 1],
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_nf4_linear` (`[m, k] @ W_nf4[n, k]^T + bias -> [m, n]`, single-level f32 absmax).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_nf4_linear(
        &self,
        x: &RocmBuffer,
        w_packed: &RocmBuffer,
        absmax: &RocmBuffer,
        bias: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        m: usize,
        k: usize,
        n: usize,
        group_size: usize,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_nf4_linear";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if group_size == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: group_size must be > 0"
            )));
        }
        require_pool(self, x, OP, "x")?;
        require_pool(self, w_packed, OP, "w_packed")?;
        require_pool(self, absmax, OP, "absmax")?;
        require_pool(self, out, OP, "out")?;

        let packed_k = k.div_ceil(2);
        let groups_per_row = k.div_ceil(group_size);
        let x_elems = m
            .checked_mul(k)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*k overflows usize")))?;
        let w_bytes = n.checked_mul(packed_k).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*packed_k overflows usize"))
        })?;
        let g_elems = n.checked_mul(groups_per_row).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: n*groups_per_row overflows usize"))
        })?;
        let out_elems = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m*n overflows usize")))?;

        require_elem_capacity(x, 0, x_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(w_packed, 0, w_bytes, 1, OP, "w_packed")?;
        require_elem_capacity(absmax, 0, g_elems, 4, OP, "absmax")?;
        require_elem_capacity(out, 0, out_elems, elem_bytes, OP, "out")?;

        let (mut b_ptr, mut has_bias): (HipDevicePtr, i32) = if let Some(b) = bias {
            require_pool(self, b, OP, "bias")?;
            require_elem_capacity(b, 0, n, elem_bytes, OP, "bias")?;
            (b.device_ptr(), 1)
        } else {
            (ptr::null_mut(), 0)
        };

        if m == 0 || n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut w_ptr = w_packed.device_ptr();
        let mut abs_ptr = absmax.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut m_u32 = checked_u32(m, OP, "m")?;
        let mut k_u32 = checked_u32(k, OP, "k")?;
        let mut n_u32 = checked_u32(n, OP, "n")?;
        let mut g_u32 = checked_u32(group_size, OP, "group_size")?;
        let grid_x = checked_grid_tile(n_u32, OP)?;
        let grid_y = checked_grid_tile(m_u32, OP)?;

        let mut args: [*mut c_void; 11] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut w_ptr as *mut HipDevicePtr).cast(),
            (&mut abs_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut g_u32 as *mut u32).cast(),
            (&mut has_bias as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_nf4_linear` signature in `HIP_QUANT_SRC`; buffers were
        // verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_nf4_linear",
                HIP_QUANT_SRC,
                &[],
                [grid_x, grid_y, 1],
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_fake_quantize_per_tensor` on dense zero-offset `x[0..n] -> out[0..n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_fake_quantize_per_tensor(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        n: usize,
        scale: f32,
        zero_point: i32,
        quant_min: i32,
        quant_max: i32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_fake_quantize_per_tensor";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if !scale.is_finite() || scale <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale must be finite and > 0 (got {scale})"
            )));
        }
        if quant_min > quant_max {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: quant_min ({quant_min}) must be <= quant_max ({quant_max})"
            )));
        }
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(x, 0, n, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut scale_v = scale;
        let mut zp_v = zero_point;
        let mut qmin_v = quant_min;
        let mut qmax_v = quant_max;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut scale_v as *mut f32).cast(),
            (&mut zp_v as *mut i32).cast(),
            (&mut qmin_v as *mut i32).cast(),
            (&mut qmax_v as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_fake_quantize_per_tensor` signature in `HIP_QUANT_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_fake_quantize_per_tensor",
                HIP_QUANT_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_cdist_fwd` over dense zero-offset `[batch, p_len, feat_dim]` and `[batch, r_len, feat_dim]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_cdist(
        &self,
        x1: &RocmBuffer,
        x2: &RocmBuffer,
        out: &mut RocmBuffer,
        batch: usize,
        p_len: usize,
        r_len: usize,
        feat_dim: usize,
        p_norm: f32,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_cdist";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        if p_norm.is_nan() || p_norm < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: p must be >= 0 or +inf (got {p_norm})"
            )));
        }
        require_pool(self, x1, OP, "x1")?;
        require_pool(self, x2, OP, "x2")?;
        require_pool(self, out, OP, "out")?;

        let x1_elems = batch
            .checked_mul(p_len)
            .and_then(|v| v.checked_mul(feat_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: x1 dims overflow usize")))?;
        let x2_elems = batch
            .checked_mul(r_len)
            .and_then(|v| v.checked_mul(feat_dim))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: x2 dims overflow usize")))?;
        let out_elems = batch
            .checked_mul(p_len)
            .and_then(|v| v.checked_mul(r_len))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out dims overflow usize")))?;

        require_elem_capacity(x1, 0, x1_elems, elem_bytes, OP, "x1")?;
        require_elem_capacity(x2, 0, x2_elems, elem_bytes, OP, "x2")?;
        require_elem_capacity(out, 0, out_elems, elem_bytes, OP, "out")?;

        if out_elems == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x1_ptr = x1.device_ptr();
        let mut x2_ptr = x2.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut batch_u32 = checked_u32(batch, OP, "batch")?;
        let mut p_u32 = checked_u32(p_len, OP, "p_len")?;
        let mut r_u32 = checked_u32(r_len, OP, "r_len")?;
        let mut d_u32 = checked_u32(feat_dim, OP, "feat_dim")?;
        let mut p_val = p_norm;
        let grid_x = checked_grid_1d(out_elems, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut x1_ptr as *mut HipDevicePtr).cast(),
            (&mut x2_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut batch_u32 as *mut u32).cast(),
            (&mut p_u32 as *mut u32).cast(),
            (&mut r_u32 as *mut u32).cast(),
            (&mut d_u32 as *mut u32).cast(),
            (&mut p_val as *mut f32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_cdist_fwd` signature in `HIP_TENSOR_OPS_SRC`; buffers
        // were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_cdist_fwd",
                HIP_TENSOR_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_special_unary` on dense zero-offset `x[0..n] -> out[0..n]`.
    pub fn launch_special_unary(
        &self,
        x: &RocmBuffer,
        out: &mut RocmBuffer,
        n: usize,
        op: RocmSpecialUnaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_special_unary";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(x, 0, n, elem_bytes, OP, "x")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 5] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_special_unary` signature in
        // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_special_unary",
                HIP_SPECIAL_BITWISE_MASKED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_special_binary` on dense zero-offset `a[0..n] op b[0..n] -> out[0..n]`.
    pub fn launch_special_binary(
        &self,
        a: &RocmBuffer,
        b: &RocmBuffer,
        out: &mut RocmBuffer,
        n: usize,
        op: RocmSpecialBinaryOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_special_binary";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, b, OP, "b")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(a, 0, n, elem_bytes, OP, "a")?;
        require_elem_capacity(b, 0, n, elem_bytes, OP, "b")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;
        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut b_ptr = b.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 6] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_special_binary` signature in
        // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_special_binary",
                HIP_SPECIAL_BITWISE_MASKED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_bitwise_int` (`I64`) or `fire_hip_int_bitwise17_kernel`
    /// (`I8`/`U8`/`I16`/`U16`/`I32`/`U32`/`U64`/`Bool`) on dense zero-offset buffers (`b` optional for `Not`).
    pub fn launch_bitwise_int(
        &self,
        a: &RocmBuffer,
        b: Option<&RocmBuffer>,
        out: &mut RocmBuffer,
        n: usize,
        op: RocmBitwiseOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_bitwise_int";
        if !(dtype.is_integer() || dtype == DType::Bool) {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: bitwise ops require integer or Bool dtype (got {dtype})"
            )));
        }
        if dtype == DType::Bool
            && matches!(
                op,
                RocmBitwiseOp::LeftShift
                    | RocmBitwiseOp::RightShift
                    | RocmBitwiseOp::LogicalRightShift
            )
        {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: Bool does not support bitwise shift {op:?}"
            )));
        }
        let elem_bytes = dtype.byte_size();
        require_pool(self, a, OP, "a")?;
        require_pool(self, out, OP, "out")?;
        require_elem_capacity(a, 0, n, elem_bytes, OP, "a")?;
        require_elem_capacity(out, 0, n, elem_bytes, OP, "out")?;

        let mut b_ptr: HipDevicePtr = if op == RocmBitwiseOp::Not {
            if let Some(bb) = b {
                require_pool(self, bb, OP, "b")?;
                bb.device_ptr()
            } else {
                ptr::null_mut()
            }
        } else {
            let bb = b.ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: binary bitwise op {op:?} requires rhs"))
            })?;
            require_pool(self, bb, OP, "b")?;
            require_elem_capacity(bb, 0, n, elem_bytes, OP, "b")?;
            bb.device_ptr()
        };

        if n == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut a_ptr = a.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(n, OP)?;

        if dtype == DType::I64 {
            let mut args: [*mut c_void; 5] = [
                (&mut a_ptr as *mut HipDevicePtr).cast(),
                (&mut b_ptr as *mut HipDevicePtr).cast(),
                (&mut out_ptr as *mut HipDevicePtr).cast(),
                (&mut n_u64 as *mut u64).cast(),
                (&mut op_code as *mut u32).cast(),
            ];

            // SAFETY: `args` matches `fire_hip_bitwise_int` signature in
            // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_hip_bitwise_int",
                    HIP_SPECIAL_BITWISE_MASKED_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }

        let mut a_off_u64: u64 = 0;
        let mut b_off_u64: u64 = 0;
        let mut dt_code = wave13_dtype17_code(dtype);
        let mut args: [*mut c_void; 8] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off_u64 as *mut u64).cast(),
            (&mut b_off_u64 as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dt_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int_bitwise17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int_bitwise17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_searchsorted` writing `I32` insertion indices over `[batch, num_values]`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_searchsorted(
        &self,
        sorted_seq: &RocmBuffer,
        values: &RocmBuffer,
        out: &mut RocmBuffer,
        batch: usize,
        seq_len: usize,
        num_values: usize,
        seq_is_1d: bool,
        right_mode: bool,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_searchsorted";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, sorted_seq, OP, "sorted_seq")?;
        require_pool(self, values, OP, "values")?;
        require_pool(self, out, OP, "out")?;

        let seq_rows = if seq_is_1d { 1 } else { batch };
        let seq_elems = seq_rows
            .checked_mul(seq_len)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: seq dims overflow usize")))?;
        let val_elems = batch.checked_mul(num_values).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: value dims overflow usize"))
        })?;

        require_elem_capacity(sorted_seq, 0, seq_elems, elem_bytes, OP, "sorted_seq")?;
        require_elem_capacity(values, 0, val_elems, elem_bytes, OP, "values")?;
        require_elem_capacity(out, 0, val_elems, 4, OP, "out")?;

        if val_elems == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut seq_ptr = sorted_seq.device_ptr();
        let mut val_ptr = values.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut batch_u64 = checked_u64(batch, OP, "batch")?;
        let mut seq_len_u64 = checked_u64(seq_len, OP, "seq_len")?;
        let mut num_val_u64 = checked_u64(num_values, OP, "num_values")?;
        let mut seq_1d_i32 = i32::from(seq_is_1d);
        let mut right_i32 = i32::from(right_mode);
        let grid_x = checked_grid_1d(val_elems, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut seq_ptr as *mut HipDevicePtr).cast(),
            (&mut val_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut batch_u64 as *mut u64).cast(),
            (&mut seq_len_u64 as *mut u64).cast(),
            (&mut num_val_u64 as *mut u64).cast(),
            (&mut seq_1d_i32 as *mut i32).cast(),
            (&mut right_i32 as *mut i32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_searchsorted` signature in `HIP_TENSOR_OPS_SRC`;
        // buffers were verified for pool ownership and byte capacity above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_searchsorted",
                HIP_TENSOR_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Launches `fire_hip_masked_reduce` reducing `[outer, axis, inner] -> [outer, inner]` with a
    /// `Bool`/`U8` byte mask.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_masked_reduce(
        &self,
        x: &RocmBuffer,
        mask: &RocmBuffer,
        out: &mut RocmBuffer,
        outer: usize,
        axis: usize,
        inner: usize,
        op: RocmMaskedReduceOp,
        dtype: DType,
    ) -> FireResult<HsacoCacheHit> {
        const OP: &str = "RocmContext::launch_masked_reduce";
        let mut dtype_code = rocm_float_dtype_code(dtype)?;
        let elem_bytes = dtype.byte_size();
        require_pool(self, x, OP, "x")?;
        require_pool(self, mask, OP, "mask")?;
        require_pool(self, out, OP, "out")?;

        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow usize")))?;
        let in_elems = slices.checked_mul(axis).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: input dims overflow usize"))
        })?;
        require_elem_capacity(x, 0, in_elems, elem_bytes, OP, "x")?;
        require_elem_capacity(mask, 0, in_elems, 1, OP, "mask")?;
        require_elem_capacity(out, 0, slices, elem_bytes, OP, "out")?;

        if slices == 0 {
            return Ok(HsacoCacheHit::Memory);
        }

        let mut x_ptr = x.device_ptr();
        let mut m_ptr = mask.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_code = op as u32;
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut m_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut op_code as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_masked_reduce` signature in
        // `HIP_SPECIAL_BITWISE_MASKED_SRC`; buffers were verified for pool ownership and capacity.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_masked_reduce",
                HIP_SPECIAL_BITWISE_MASKED_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// Native 17x17 dtype cast (`DType::ALL x DType::ALL`) on ROCm supporting contiguous and
    /// arbitrarily strided views with zero CPU fallback.
    pub fn run_cast_dtype(&self, x: TensorView<'_>, dst_dtype: DType) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_cast_dtype";
        if x.dtype == dst_dtype {
            return self.run_contiguous_copy(x);
        }
        let src_buf = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let out_bytes = numel.checked_mul(dst_dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflows usize"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }

        let is_contig = x.is_contiguous();
        let rank = x.shape.rank();
        let meta_buf = if is_contig {
            self.alloc_zeroed(0)?
        } else {
            let mut meta_bytes = Vec::with_capacity(rank * 16);
            for &d in x.shape.dims() {
                meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
            }
            for &s in x.strides.as_slice() {
                meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
            }
            self.alloc_from_bytes(&meta_bytes)?
        };

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut contig_i32 = i32::from(is_contig);
        let mut src_dt = wave13_dtype17_code(x.dtype);
        let mut dst_dt = wave13_dtype17_code(dst_dtype);
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut src_ptr as *mut HipDevicePtr).cast(),
            (&mut dst_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut contig_i32 as *mut i32).cast(),
            (&mut src_dt as *mut i32).cast(),
            (&mut dst_dt as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_cast_dtype17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_cast_dtype17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype N-D contiguous copy materializing any strided or offset ROCm view on-device
    /// with zero CPU fallback.
    pub fn run_contiguous_copy(&self, x: TensorView<'_>) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_contiguous_copy";
        let src_buf = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = numel.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflows usize"))
        })?;
        let mut out = self.alloc_zeroed(out_bytes)?;
        if numel == 0 {
            return Ok(out);
        }
        if x.is_dense_zero_offset() && src_buf.len() == out_bytes {
            self.copy_device_to_device(&mut out, src_buf)?;
            return Ok(out);
        }

        let rank = x.shape.rank();
        let mut meta_bytes = Vec::with_capacity(rank * 16);
        for &d in x.shape.dims() {
            meta_bytes.extend_from_slice(&checked_u64(d, OP, "dim")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&checked_u64(s, OP, "stride")?.to_le_bytes());
        }
        let meta_buf = self.alloc_from_bytes(&meta_bytes)?;

        let mut src_ptr = src_buf.device_ptr();
        let mut dst_ptr = out.device_ptr();
        let mut meta_ptr = meta_buf.device_ptr();
        let mut src_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut rank_u32 = checked_u32(rank, OP, "rank")?;
        let mut elem_b_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid_x = checked_grid_1d(numel, OP)?;

        let mut args: [*mut c_void; 7] = [
            (&mut src_ptr as *mut HipDevicePtr).cast(),
            (&mut dst_ptr as *mut HipDevicePtr).cast(),
            (&mut meta_ptr as *mut HipDevicePtr).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut elem_b_u32 as *mut u32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_contiguous_copy17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_contiguous_copy17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native elementwise comparison (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`) producing `DType::Bool`
    /// across all real scalar dtypes including `I16`, `U16`, `U32`, `U64`.
    pub fn run_int_compare(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        cmp_code: u32,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_int_compare";
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid cmp_code {cmp_code} (expected 0..=5)"
            )));
        }
        if a.dtype != b.dtype || a.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires matching real scalar dtypes, got {} and {}",
                a.dtype, b.dtype
            )));
        }
        if a.shape != b.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: shape mismatch {} vs {}",
                a.shape, b.shape
            )));
        }
        let a_orig = validate_rocm_view_bounds(self, &a, OP, "a")?;
        let b_orig = validate_rocm_view_bounds(self, &b, OP, "b")?;
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (a_orig, a.offset),
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (b_orig, b.offset),
        };
        let n = a.shape.checked_numel()?;
        let out = self.alloc_zeroed(n)?;
        if n == 0 {
            return Ok(out);
        }

        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut cmp = cmp_code;
        let mut dt_code = wave13_dtype17_code(a.dtype);
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 8] = [
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut cmp as *mut u32).cast(),
            (&mut dt_code as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int_compare17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int_compare17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native integer axis reduction (`0=Sum, 1=Prod, 2=Max, 3=Min`) across all signed/unsigned
    /// integer dtypes (`I8`, `U8`, `I16`, `U16`, `I32`, `U32`, `I64`, `U64`) with configurable
    /// integer output dtype (e.g. `I16 -> I64` sum/prod promotion or `I16 -> I16` max/min).
    pub fn run_int_reduce17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        op_code: u32,
        out_dtype: DType,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_int_reduce17";
        if op_code > 3 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid op_code {op_code} (expected 0=Sum, 1=Prod, 2=Max, 3=Min)"
            )));
        }
        if !x.dtype.is_integer() || !out_dtype.is_integer() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires integer input and output dtypes, got {} -> {out_dtype}",
                x.dtype
            )));
        }
        let rank = x.shape.rank();
        let (outer, axis, inner) = if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for 0-D scalar"
                )));
            }
            (1usize, 1usize, 1usize)
        } else {
            if dim >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: dim {dim} out of range for shape {}",
                    x.shape
                )));
            }
            let dims = x.shape.dims();
            let o = dims[..dim].iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
            })?;
            let inn = dims[dim + 1..].iter().try_fold(1usize, |acc, &d| {
                acc.checked_mul(d)
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
            })?;
            (o, dims[dim], inn)
        };
        if axis == 0 && (op_code == 2 || op_code == 3) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: cannot compute integer max/min over empty dimension {dim}"
            )));
        }
        let x_orig = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (x_orig, x.offset),
        };
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: slices overflow")))?;
        let out_bytes = slices.checked_mul(out_dtype.byte_size()).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflow"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
        if slices == 0 {
            return Ok(out);
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut op_u32 = op_code;
        let mut in_dt = wave13_dtype17_code(x.dtype);
        let mut out_dt = wave13_dtype17_code(out_dtype);
        let grid_x = checked_grid_1d(slices, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut axis_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut op_u32 as *mut u32).cast(),
            (&mut in_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_int_reduce17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_int_reduce17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype `where(cond, a, b)` selection on ROCm with zero CPU fallback.
    pub fn run_where17(
        &self,
        cond: TensorView<'_>,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_where17";
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cond must have dtype Bool, got {}",
                cond.dtype
            )));
        }
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: a ({}) and b ({}) dtype mismatch",
                a.dtype, b.dtype
            )));
        }
        if cond.shape != a.shape || a.shape != b.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: shape mismatch cond={}, a={}, b={}",
                cond.shape, a.shape, b.shape
            )));
        }
        let c_orig = validate_rocm_view_bounds(self, &cond, OP, "cond")?;
        let a_orig = validate_rocm_view_bounds(self, &a, OP, "a")?;
        let b_orig = validate_rocm_view_bounds(self, &b, OP, "b")?;
        let c_owned = (!cond.is_contiguous())
            .then(|| self.run_contiguous_copy(cond))
            .transpose()?;
        let a_owned = (!a.is_contiguous())
            .then(|| self.run_contiguous_copy(a))
            .transpose()?;
        let b_owned = (!b.is_contiguous())
            .then(|| self.run_contiguous_copy(b))
            .transpose()?;
        let (c_buf, c_off_sz) = match c_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (c_orig, cond.offset),
        };
        let (a_buf, a_off_sz) = match a_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (a_orig, a.offset),
        };
        let (b_buf, b_off_sz) = match b_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (b_orig, b.offset),
        };
        let n = a.shape.checked_numel()?;
        let elem_bytes = a.dtype.byte_size();
        let out_bytes = n.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflow"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
        if n == 0 {
            return Ok(out);
        }

        let mut c_ptr = c_buf.device_ptr();
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut c_off = checked_u64(c_off_sz, OP, "c_offset")?;
        let mut a_off = checked_u64(a_off_sz, OP, "a_offset")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_offset")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid_x = checked_grid_1d(n, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut c_ptr as *mut HipDevicePtr).cast(),
            (&mut a_ptr as *mut HipDevicePtr).cast(),
            (&mut b_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut c_off as *mut u64).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut eb_u32 as *mut u32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_where17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_where17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Native 17-dtype bounds-checked `gather(x, dim, index)` on ROCm supporting `I32`/`I64` indices.
    pub fn run_gather17(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_gather17";
        let mut idx_is_i64: i32 = match index.dtype {
            DType::I32 => 0,
            DType::I64 => 1,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "{OP}: index must be I32 or I64, got {other}"
                )));
            }
        };
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank || index.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible x={}, index={}, dim={dim}",
                x.shape, index.shape
            )));
        }
        let xd = x.shape.dims();
        let id = index.shape.dims();
        for d in 0..rank {
            if d != dim && id[d] != xd[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: index shape {} must match x shape {} along dim {d}",
                    index.shape, x.shape
                )));
            }
        }
        let outer = xd[..dim].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer overflow")))
        })?;
        let inner = xd[dim + 1..].iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: inner overflow")))
        })?;
        let src_dim = xd[dim];
        let idx_dim = id[dim];

        let x_orig = validate_rocm_view_bounds(self, &x, OP, "x")?;
        let i_orig = validate_rocm_view_bounds(self, &index, OP, "index")?;
        let x_owned = (!x.is_contiguous())
            .then(|| self.run_contiguous_copy(x))
            .transpose()?;
        let i_owned = (!index.is_contiguous())
            .then(|| self.run_contiguous_copy(index))
            .transpose()?;
        let (x_buf, x_off_sz) = match x_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (x_orig, x.offset),
        };
        let (i_buf, i_off_sz) = match i_owned.as_ref() {
            Some(buf) => (buf, 0usize),
            None => (i_orig, index.offset),
        };

        let total = index.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let out_bytes = total.checked_mul(elem_bytes).ok_or_else(|| {
            FireError::InvalidArgument(format!("{OP}: output byte size overflow"))
        })?;
        let out = self.alloc_zeroed(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }

        let err_flag = self.alloc_zeroed(4)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut i_ptr = i_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut i_off = checked_u64(i_off_sz, OP, "idx_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut src_dim_u64 = checked_u64(src_dim, OP, "src_dim")?;
        let mut idx_dim_u64 = checked_u64(idx_dim, OP, "idx_dim")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let grid_x = checked_grid_1d(total, OP)?;

        let mut args: [*mut c_void; 12] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut i_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut i_off as *mut u64).cast(),
            (&mut outer_u64 as *mut u64).cast(),
            (&mut src_dim_u64 as *mut u64).cast(),
            (&mut idx_dim_u64 as *mut u64).cast(),
            (&mut inner_u64 as *mut u64).cast(),
            (&mut idx_is_i64 as *mut i32).cast(),
            (&mut eb_u32 as *mut u32).cast(),
        ];

        // SAFETY: `args` matches `fire_hip_gather17_kernel` in `HIP_WAVE13_DTYPE17_OPS_SRC`;
        // all device buffers belong to `self.pool` and were bounds-verified above.
        unsafe {
            self.launch_cached_kernel(
                "fire_hip_gather17_kernel",
                HIP_WAVE13_DTYPE17_OPS_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        let flag_bytes = err_flag.read_to_host_bytes()?;
        if flag_bytes.len() >= 4
            && u32::from_le_bytes([flag_bytes[0], flag_bytes[1], flag_bytes[2], flag_bytes[3]]) != 0
        {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: gather index out of bounds for dim {dim} size {src_dim}"
            )));
        }
        Ok(out)
    }
}

// ============================================================================
// Self-Contained Host-RAM ROCm HIP Simulator (Non-Hardware Dispatcher Testing)
// ============================================================================

mod mock_rocm_runtime {
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::ptr;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use fire_types::{DType, FireResult};

    use crate::cuda::ops_dispatch::mock_math;
    use crate::rocm::driver::{
        HipDevicePtr, HipError, HipFunction, HipModule, HipRuntimeSymbols, HipStream,
        HipblasHandle, HipblasOperation, HipblasStatus, HipblasSymbols, LoadedHipDriver,
        LoadedHipblas, HIPBLAS_OP_N, HIPBLAS_STATUS_SUCCESS, HIP_ERROR_INVALID_DEVICE, HIP_SUCCESS,
    };
    use crate::rocm::hiprtc::{
        HiprtcCompiler, HiprtcProgram, HiprtcResult, HiprtcSymbols, HIPRTC_SUCCESS,
    };
    use crate::rocm::RocmContext;

    const MOCK_ROCM_MAX_DEVICES: c_int = 1024;
    const MOCK_POISON: u8 = 0xCD;

    static NEXT_VRAM_ADDR: AtomicUsize = AtomicUsize::new(0x5000_0000);
    static NEXT_HANDLE: AtomicUsize = AtomicUsize::new(0x9000);
    static LAUNCH_COUNT: AtomicUsize = AtomicUsize::new(0);

    fn vram_table() -> &'static Mutex<HashMap<usize, Vec<u8>>> {
        static TABLE: OnceLock<Mutex<HashMap<usize, Vec<u8>>>> = OnceLock::new();
        TABLE.get_or_init(|| Mutex::new(HashMap::new()))
    }

    fn func_table() -> &'static Mutex<HashMap<usize, String>> {
        static FUNCS: OnceLock<Mutex<HashMap<usize, String>>> = OnceLock::new();
        FUNCS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(super) fn launch_count() -> usize {
        LAUNCH_COUNT.load(Ordering::Relaxed)
    }

    /// Reads a typed argument from HIP `kernel_params[index]`.
    ///
    /// # Safety
    /// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
    unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
        if params.is_null() {
            return None;
        }
        // SAFETY: Caller guarantees `params` has at least `index + 1` elements.
        let slot = unsafe { *params.add(index) };
        if slot.is_null() {
            return None;
        }
        // SAFETY: `slot` is non-null and points to a stack value of type `T`.
        Some(unsafe { ptr::read_unaligned(slot.cast::<T>()) })
    }

    fn clone_vram(ptr_val: HipDevicePtr) -> Option<Vec<u8>> {
        let key = ptr_val as usize;
        if key == 0 {
            return None;
        }
        vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
    }

    fn write_vram(ptr_val: HipDevicePtr, data: &[u8]) {
        let key = ptr_val as usize;
        if key == 0 || data.is_empty() {
            return;
        }
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = table.get_mut(&key) {
            let n = data.len().min(buf.len());
            buf[..n].copy_from_slice(&data[..n]);
        }
    }

    unsafe extern "C" fn mock_hip_init(_flags: c_uint) -> HipError {
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_get_device_count(count: *mut c_int) -> HipError {
        if count.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *count = MOCK_ROCM_MAX_DEVICES };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_set_device(device_id: c_int) -> HipError {
        if (0..MOCK_ROCM_MAX_DEVICES).contains(&device_id) {
            HIP_SUCCESS
        } else {
            HIP_ERROR_INVALID_DEVICE
        }
    }

    unsafe extern "C" fn mock_hip_device_get_name(
        name: *mut c_char,
        len: c_int,
        device: c_int,
    ) -> HipError {
        if name.is_null() || len <= 0 || !(0..MOCK_ROCM_MAX_DEVICES).contains(&device) {
            return HIP_ERROR_INVALID_DEVICE;
        }
        let label = b"Mock ROCm GPU\0";
        let n = label.len().min(len as usize);
        // SAFETY: `name` has at least `len` writable bytes and `n <= len`.
        unsafe {
            ptr::copy_nonoverlapping(label.as_ptr(), name.cast::<u8>(), n);
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_driver_get_version(ver: *mut c_int) -> HipError {
        if ver.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *ver = 60200 };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_mem_get_info(free: *mut usize, total: *mut usize) -> HipError {
        let bytes: usize = if usize::BITS >= 64 {
            24 * 1024 * 1024 * 1024
        } else {
            1024 * 1024 * 1024
        };
        if !free.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *free = bytes };
        }
        if !total.is_null() {
            // SAFETY: Checked non-null.
            unsafe { *total = bytes };
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_malloc(out_ptr: *mut HipDevicePtr, size: usize) -> HipError {
        if out_ptr.is_null() || size == 0 {
            return 1;
        }
        let addr = NEXT_VRAM_ADDR.fetch_add(0x10_0000, Ordering::Relaxed);
        vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(addr, vec![MOCK_POISON; size]);
        // SAFETY: Checked non-null.
        unsafe { *out_ptr = addr as HipDevicePtr };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_free(dev_ptr: HipDevicePtr) -> HipError {
        if dev_ptr.is_null() {
            return HIP_SUCCESS;
        }
        if vram_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&(dev_ptr as usize))
            .is_some()
        {
            HIP_SUCCESS
        } else {
            1
        }
    }

    unsafe extern "C" fn mock_hip_memcpy_htod_async(
        dst_device: HipDevicePtr,
        src_host: *const c_void,
        size_bytes: usize,
        _stream: HipStream,
    ) -> HipError {
        if src_host.is_null() && size_bytes > 0 {
            return 1;
        }
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&(dst_device as usize)) else {
            return 1;
        };
        if size_bytes > buf.len() {
            return 1;
        }
        if size_bytes > 0 {
            // SAFETY: `src_host` is non-null with `size_bytes` readable bytes; `buf` fits.
            unsafe {
                ptr::copy_nonoverlapping(src_host.cast::<u8>(), buf.as_mut_ptr(), size_bytes);
            }
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_memcpy_dtoh_async(
        dst_host: *mut c_void,
        src_device: HipDevicePtr,
        size_bytes: usize,
        _stream: HipStream,
    ) -> HipError {
        if dst_host.is_null() && size_bytes > 0 {
            return 1;
        }
        let table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get(&(src_device as usize)) else {
            return 1;
        };
        if size_bytes > buf.len() {
            return 1;
        }
        if size_bytes > 0 {
            // SAFETY: `dst_host` is non-null with `size_bytes` writable bytes; `buf` fits.
            unsafe {
                ptr::copy_nonoverlapping(buf.as_ptr(), dst_host.cast::<u8>(), size_bytes);
            }
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_memcpy_dtod_async(
        dst_device: HipDevicePtr,
        src_device: HipDevicePtr,
        size_bytes: usize,
        _stream: HipStream,
    ) -> HipError {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(src_copy) = table
            .get(&(src_device as usize))
            .and_then(|s| s.get(..size_bytes).map(|sl| sl.to_vec()))
        else {
            return 1;
        };
        let Some(dst_buf) = table.get_mut(&(dst_device as usize)) else {
            return 1;
        };
        if size_bytes > dst_buf.len() {
            return 1;
        }
        dst_buf[..size_bytes].copy_from_slice(&src_copy);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_memset_d8_async(
        dst_device: HipDevicePtr,
        value: u8,
        count: usize,
        _stream: HipStream,
    ) -> HipError {
        let mut table = vram_table().lock().unwrap_or_else(|e| e.into_inner());
        let Some(buf) = table.get_mut(&(dst_device as usize)) else {
            return 1;
        };
        if count > buf.len() {
            return 1;
        }
        buf[..count].fill(value);
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_create(stream: *mut HipStream) -> HipError {
        if stream.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *stream = id as HipStream };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_stream_destroy(stream: HipStream) -> HipError {
        if stream.is_null() {
            1
        } else {
            HIP_SUCCESS
        }
    }

    unsafe extern "C" fn mock_hip_stream_synchronize(stream: HipStream) -> HipError {
        if stream.is_null() {
            1
        } else {
            HIP_SUCCESS
        }
    }

    unsafe extern "C" fn mock_hip_module_load_data(
        module: *mut HipModule,
        image: *const c_void,
    ) -> HipError {
        if module.is_null() || image.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *module = id as HipModule };
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hip_module_unload(module: HipModule) -> HipError {
        if module.is_null() {
            1
        } else {
            HIP_SUCCESS
        }
    }

    unsafe extern "C" fn mock_hip_module_get_function(
        function: *mut HipFunction,
        module: HipModule,
        name: *const c_char,
    ) -> HipError {
        if function.is_null() || module.is_null() || name.is_null() {
            return 1;
        }
        // SAFETY: `name` is a valid NUL-terminated C string passed by `RocmContext::load_module_and_function`.
        let kname = unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned();
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        func_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(id, kname);
        // SAFETY: Checked non-null.
        unsafe { *function = id as HipFunction };
        HIP_SUCCESS
    }

    /// Simulates all 16 HIP kernels against host-RAM VRAM tables using shared `mock_math`.
    ///
    /// # Safety
    /// `params` must conform to the exact HIP kernel parameter layout for `kernel_name`.
    unsafe fn simulate_hip_kernel(kernel_name: &str, params: *mut *mut c_void) {
        match kernel_name {
            "fire_hip_unary" => {
                // SAFETY: `fire_hip_unary` passes 6 typed args.
                let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt)) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<i32>(params, 5),
                    )
                }) else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_unary(&x, &mut out, x_off as usize, n_u, op, dt);
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_binary_dense" => {
                // SAFETY: `fire_hip_binary_dense` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(op),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_binary_dense(
                        &a,
                        &b,
                        &mut out,
                        a_off as usize,
                        b_off as usize,
                        n_u,
                        op,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_matmul_tiled" => {
                // SAFETY: `fire_hip_matmul_tiled` passes 10 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(c_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(batch),
                    Some(m),
                    Some(k),
                    Some(n),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<u32>(params, 7),
                        read_arg::<u32>(params, 8),
                        read_arg::<i32>(params, 9),
                    )
                })
                else {
                    return;
                };
                let a = clone_vram(a_ptr).unwrap_or_default();
                let b = clone_vram(b_ptr).unwrap_or_default();
                let out_elems = (batch as usize)
                    .saturating_mul(m as usize)
                    .saturating_mul(n as usize);
                let mut c =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_matmul_tiled(
                    &a,
                    &b,
                    &mut c,
                    a_off as usize,
                    b_off as usize,
                    batch as usize,
                    m as usize,
                    k as usize,
                    n as usize,
                    dt,
                );
                write_vram(c_ptr, &c);
            }
            "fire_hip_softmax" => {
                // SAFETY: `fire_hip_softmax` passes 8 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(outer),
                    Some(axis),
                    Some(inner),
                    Some(log_mode),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let out_elems = (outer as usize)
                        .saturating_mul(axis as usize)
                        .saturating_mul(inner as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_softmax(
                        &x,
                        &mut out,
                        x_off as usize,
                        outer as usize,
                        axis as usize,
                        inner as usize,
                        log_mode != 0,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_rms_norm" => {
                // SAFETY: `fire_hip_rms_norm` passes 10 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(w_off),
                    Some(rows),
                    Some(dim),
                    Some(eps),
                    Some(has_w),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<f32>(params, 7),
                        read_arg::<i32>(params, 8),
                        read_arg::<i32>(params, 9),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let w = if has_w != 0 { clone_vram(w_ptr) } else { None };
                    let out_elems = (rows as usize).saturating_mul(dim as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_rms_norm(
                        &x,
                        w.as_deref(),
                        &mut out,
                        x_off as usize,
                        w_off as usize,
                        rows as usize,
                        dim as usize,
                        eps,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_layer_norm_fwd" => {
                // SAFETY: `fire_hip_layer_norm_fwd` passes 12 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(mean_ptr),
                    Some(rstd_ptr),
                    Some(rows),
                    Some(dim),
                    Some(eps),
                    Some(has_w),
                    Some(has_b),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<HipDevicePtr>(params, 3),
                        read_arg::<HipDevicePtr>(params, 4),
                        read_arg::<HipDevicePtr>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<f32>(params, 8),
                        read_arg::<i32>(params, 9),
                        read_arg::<i32>(params, 10),
                        read_arg::<i32>(params, 11),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let w = if has_w != 0 { clone_vram(w_ptr) } else { None };
                    let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                    let rows_u = rows as usize;
                    let dim_u = dim as usize;
                    let mut out = vec![
                        0u8;
                        rows_u
                            .saturating_mul(dim_u)
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    let mut mean_buf = (!mean_ptr.is_null()).then(|| vec![0u8; rows_u * 4]);
                    let mut rstd_buf = (!rstd_ptr.is_null()).then(|| vec![0u8; rows_u * 4]);
                    mock_math::eval_layer_norm(
                        &x,
                        w.as_deref(),
                        b.as_deref(),
                        &mut out,
                        mean_buf.as_deref_mut(),
                        rstd_buf.as_deref_mut(),
                        0,
                        0,
                        0,
                        rows_u,
                        dim_u,
                        eps,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                    if let Some(mb) = mean_buf.as_deref() {
                        write_vram(mean_ptr, mb);
                    }
                    if let Some(rb) = rstd_buf.as_deref() {
                        write_vram(rstd_ptr, rb);
                    }
                }
            }
            "fire_hip_reduce_axis" => {
                // SAFETY: `fire_hip_reduce_axis` passes 8 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(outer),
                    Some(axis),
                    Some(inner),
                    Some(op),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                if axis == 0 {
                    return;
                }
                let x = clone_vram(x_ptr).unwrap_or_default();
                let out_elems = (outer as usize).saturating_mul(inner as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_reduce_axis(
                    &x,
                    &mut out,
                    x_off as usize,
                    outer as usize,
                    axis as usize,
                    inner as usize,
                    op,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
            "fire_hip_int4_linear" => {
                // SAFETY: `fire_hip_int4_linear` passes 13 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(s_ptr),
                    Some(z_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(m),
                    Some(k),
                    Some(n),
                    Some(g),
                    Some(has_z),
                    Some(has_b),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<HipDevicePtr>(params, 3),
                        read_arg::<HipDevicePtr>(params, 4),
                        read_arg::<HipDevicePtr>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<u32>(params, 7),
                        read_arg::<u32>(params, 8),
                        read_arg::<u32>(params, 9),
                        read_arg::<i32>(params, 10),
                        read_arg::<i32>(params, 11),
                        read_arg::<i32>(params, 12),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(w), Some(s)) =
                    (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(s_ptr))
                {
                    let z = if has_z != 0 { clone_vram(z_ptr) } else { None };
                    let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                    let k_u = k as usize;
                    let g_u = g as usize;
                    let packed_cols = k_u.div_ceil(2);
                    let num_groups = if g_u > 0 { k_u.div_ceil(g_u) } else { 0 };
                    let out_elems = (m as usize).saturating_mul(n as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_int4_linear(
                        &x,
                        &w,
                        &s,
                        None,
                        z.as_deref(),
                        b.as_deref(),
                        &mut out,
                        0,
                        0,
                        0,
                        0,
                        0,
                        m as usize,
                        n as usize,
                        k_u,
                        packed_cols,
                        g_u,
                        num_groups,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_nf4_linear" => {
                // SAFETY: `fire_hip_nf4_linear` passes 11 typed args.
                let (
                    Some(x_ptr),
                    Some(w_ptr),
                    Some(abs_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(m),
                    Some(k),
                    Some(n),
                    Some(g),
                    Some(has_b),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<HipDevicePtr>(params, 3),
                        read_arg::<HipDevicePtr>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<u32>(params, 7),
                        read_arg::<u32>(params, 8),
                        read_arg::<i32>(params, 9),
                        read_arg::<i32>(params, 10),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(w), Some(abs)) =
                    (clone_vram(x_ptr), clone_vram(w_ptr), clone_vram(abs_ptr))
                {
                    let b = if has_b != 0 { clone_vram(b_ptr) } else { None };
                    let out_elems = (m as usize).saturating_mul(n as usize);
                    let mut out = vec![
                        0u8;
                        out_elems
                            .saturating_mul(mock_math::elem_bytes_for_float_code(dt))
                    ];
                    mock_math::eval_nf4_linear(
                        &x,
                        &w,
                        &abs,
                        None,
                        b.as_deref(),
                        &mut out,
                        0,
                        0,
                        0,
                        0,
                        0,
                        m as usize,
                        n as usize,
                        k as usize,
                        g as usize,
                        0,
                        true,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_fake_quantize_per_tensor" => {
                // SAFETY: `fire_hip_fake_quantize_per_tensor` passes 8 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(n),
                    Some(scale),
                    Some(zp),
                    Some(qmin),
                    Some(qmax),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<f32>(params, 3),
                        read_arg::<i32>(params, 4),
                        read_arg::<i32>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_fake_quantize_per_tensor(
                        &x, &mut out, None, 0, n_u, scale, zp, qmin, qmax, dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_cdist_fwd" => {
                // SAFETY: `fire_hip_cdist_fwd` passes 9 typed args.
                let (
                    Some(x1_ptr),
                    Some(x2_ptr),
                    Some(out_ptr),
                    Some(batch),
                    Some(p_len),
                    Some(r_len),
                    Some(d),
                    Some(p_norm),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u32>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<f32>(params, 7),
                        read_arg::<i32>(params, 8),
                    )
                })
                else {
                    return;
                };
                let x1 = clone_vram(x1_ptr).unwrap_or_default();
                let x2 = clone_vram(x2_ptr).unwrap_or_default();
                let out_elems = (batch as usize)
                    .saturating_mul(p_len as usize)
                    .saturating_mul(r_len as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_cdist(
                    &x1,
                    &x2,
                    &mut out,
                    0,
                    0,
                    batch as usize,
                    p_len as usize,
                    r_len as usize,
                    d as usize,
                    p_norm,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
            "fire_hip_special_unary" => {
                // SAFETY: `fire_hip_special_unary` passes 5 typed args.
                let (Some(x_ptr), Some(out_ptr), Some(n), Some(op), Some(dt)) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u32>(params, 3),
                        read_arg::<i32>(params, 4),
                    )
                }) else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_rocm_special_unary(&x, &mut out, n_u, op, dt);
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_special_binary" => {
                // SAFETY: `fire_hip_special_binary` passes 6 typed args.
                let (Some(a_ptr), Some(b_ptr), Some(out_ptr), Some(n), Some(op), Some(dt)) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<i32>(params, 5),
                    )
                }) else {
                    return;
                };
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out =
                        vec![0u8; n_u.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                    mock_math::eval_rocm_special_binary(&a, &b, &mut out, n_u, op, dt);
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_bitwise_int" => {
                // SAFETY: `fire_hip_bitwise_int` passes 5 typed args.
                let (Some(a_ptr), Some(b_ptr), Some(out_ptr), Some(n), Some(op)) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                    )
                }) else {
                    return;
                };
                if let Some(a) = clone_vram(a_ptr) {
                    let b = clone_vram(b_ptr);
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(8)];
                    mock_math::eval_bitwise_int(&a, b.as_deref(), &mut out, 0, 0, n_u, op, 1);
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_searchsorted" => {
                // SAFETY: `fire_hip_searchsorted` passes 9 typed args.
                let (
                    Some(seq_ptr),
                    Some(val_ptr),
                    Some(out_ptr),
                    Some(batch),
                    Some(seq_len),
                    Some(num_values),
                    Some(seq_is_1d),
                    Some(right),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                        read_arg::<i32>(params, 8),
                    )
                })
                else {
                    return;
                };
                let s = clone_vram(seq_ptr).unwrap_or_default();
                if let Some(v) = clone_vram(val_ptr) {
                    let batch_u = batch as usize;
                    let total = batch_u.saturating_mul(num_values as usize);
                    let mut out = vec![0u8; total.saturating_mul(4)];
                    let sorted_rows = if seq_is_1d != 0 { 1 } else { batch_u };
                    mock_math::eval_searchsorted(
                        &s,
                        &v,
                        &mut out,
                        0,
                        0,
                        batch_u,
                        sorted_rows,
                        seq_len as usize,
                        num_values as usize,
                        right != 0,
                        dt,
                    );
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_masked_reduce" => {
                // SAFETY: `fire_hip_masked_reduce` passes 8 typed args.
                let (
                    Some(x_ptr),
                    Some(m_ptr),
                    Some(out_ptr),
                    Some(outer),
                    Some(axis),
                    Some(inner),
                    Some(op),
                    Some(dt),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                let x = clone_vram(x_ptr).unwrap_or_default();
                let m = clone_vram(m_ptr).unwrap_or_default();
                let out_elems = (outer as usize).saturating_mul(inner as usize);
                let mut out =
                    vec![0u8; out_elems.saturating_mul(mock_math::elem_bytes_for_float_code(dt))];
                mock_math::eval_masked_reduce(
                    &x,
                    &m,
                    &mut out,
                    0,
                    0,
                    outer as usize,
                    axis as usize,
                    inner as usize,
                    op,
                    true,
                    dt,
                );
                write_vram(out_ptr, &out);
            }
            "fire_hip_cast_dtype17_kernel" => {
                // SAFETY: `fire_hip_cast_dtype17_kernel` passes 9 typed args.
                let (
                    Some(src_ptr),
                    Some(dst_ptr),
                    Some(meta_ptr),
                    Some(src_off),
                    Some(n),
                    Some(rank),
                    Some(is_contig),
                    Some(src_dt_i32),
                    Some(dst_dt_i32),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                        read_arg::<i32>(params, 8),
                    )
                })
                else {
                    return;
                };
                let (Some(src_dt), Some(dst_dt)) = (
                    u8::try_from(src_dt_i32).ok().and_then(DType::from_u8),
                    u8::try_from(dst_dt_i32).ok().and_then(DType::from_u8),
                ) else {
                    return;
                };
                if let Some(src) = clone_vram(src_ptr) {
                    let meta = clone_vram(meta_ptr).unwrap_or_default();
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(dst_dt.byte_size())];
                    for i in 0..n_u {
                        let pos = if is_contig != 0 {
                            (src_off as usize).saturating_add(i)
                        } else {
                            dt17_strided_offset(i, src_off as usize, &meta, rank as usize)
                        };
                        if src_dt.is_complex() {
                            let re = dt17_read_real_f64(&src, pos, src_dt);
                            let im = dt17_read_imag_f64(&src, pos, src_dt);
                            dt17_write_from_f64(&mut out, i, dst_dt, re, im);
                        } else if src_dt.is_floating_point() {
                            let v = dt17_read_real_f64(&src, pos, src_dt);
                            dt17_write_from_f64(&mut out, i, dst_dt, v, 0.0);
                        } else if matches!(src_dt, DType::U8 | DType::U16 | DType::U32 | DType::U64)
                        {
                            let u = dt17_read_u64(&src, pos, src_dt);
                            dt17_write_from_u64(&mut out, i, dst_dt, u);
                        } else {
                            let s = dt17_read_i64(&src, pos, src_dt);
                            dt17_write_from_i64(&mut out, i, dst_dt, s);
                        }
                    }
                    write_vram(dst_ptr, &out);
                }
            }
            "fire_hip_contiguous_copy17_kernel" => {
                // SAFETY: `fire_hip_contiguous_copy17_kernel` passes 7 typed args.
                let (
                    Some(src_ptr),
                    Some(dst_ptr),
                    Some(meta_ptr),
                    Some(src_off),
                    Some(n),
                    Some(rank),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u32>(params, 5),
                        read_arg::<u32>(params, 6),
                    )
                })
                else {
                    return;
                };
                if let Some(src) = clone_vram(src_ptr) {
                    let meta = clone_vram(meta_ptr).unwrap_or_default();
                    let n_u = n as usize;
                    let eb = elem_bytes as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(eb)];
                    for i in 0..n_u {
                        let pos = dt17_strided_offset(i, src_off as usize, &meta, rank as usize);
                        let sb = pos.saturating_mul(eb);
                        let db = i.saturating_mul(eb);
                        if let (Some(ss), Some(ds)) =
                            (src.get(sb..sb + eb), out.get_mut(db..db + eb))
                        {
                            ds.copy_from_slice(ss);
                        }
                    }
                    write_vram(dst_ptr, &out);
                }
            }
            "fire_hip_int_unary17_kernel" => {
                // SAFETY: `fire_hip_int_unary17_kernel` passes 6 typed args.
                let (Some(x_ptr), Some(out_ptr), Some(x_off), Some(n), Some(op), Some(dt_i32)) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u32>(params, 4),
                        read_arg::<i32>(params, 5),
                    )
                }) else {
                    return;
                };
                let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(dt.byte_size())];
                    let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                    for i in 0..n_u {
                        let pos = (x_off as usize).saturating_add(i);
                        if is_u {
                            let u = dt17_read_u64(&x, pos, dt);
                            let r = match op {
                                0 => 0u64.wrapping_sub(u),
                                1 => u,
                                13 => u.wrapping_mul(u),
                                28 => u64::from(u > 0),
                                _ => u,
                            };
                            dt17_write_from_u64(&mut out, i, dt, r);
                        } else {
                            let s = dt17_read_i64(&x, pos, dt);
                            let r = match op {
                                0 => s.wrapping_neg(),
                                1 => s.wrapping_abs(),
                                8 => s.max(0),
                                13 => s.wrapping_mul(s),
                                28 => s.signum(),
                                _ => s,
                            };
                            dt17_write_from_i64(&mut out, i, dt, r);
                        }
                    }
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_int_binary17_kernel" => {
                // SAFETY: `fire_hip_int_binary17_kernel` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(op),
                    Some(dt_i32),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                    return;
                };
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(dt.byte_size())];
                    let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                    for i in 0..n_u {
                        let pa = (a_off as usize).saturating_add(i);
                        let pb = (b_off as usize).saturating_add(i);
                        if is_u {
                            let av = dt17_read_u64(&a, pa, dt);
                            let bv = dt17_read_u64(&b, pb, dt);
                            let r = match op {
                                0 => av.wrapping_add(bv),
                                1 => av.wrapping_sub(bv),
                                2 => av.wrapping_mul(bv),
                                3 => {
                                    if bv == 0 {
                                        0
                                    } else {
                                        av.wrapping_div(bv)
                                    }
                                }
                                4 => av.max(bv),
                                5 => av.min(bv),
                                _ => av,
                            };
                            dt17_write_from_u64(&mut out, i, dt, r);
                        } else {
                            let av = dt17_read_i64(&a, pa, dt);
                            let bv = dt17_read_i64(&b, pb, dt);
                            let r = match op {
                                0 => av.wrapping_add(bv),
                                1 => av.wrapping_sub(bv),
                                2 => av.wrapping_mul(bv),
                                3 => {
                                    if bv == 0 {
                                        0
                                    } else {
                                        av.wrapping_div(bv)
                                    }
                                }
                                4 => av.max(bv),
                                5 => av.min(bv),
                                _ => av,
                            };
                            dt17_write_from_i64(&mut out, i, dt, r);
                        }
                    }
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_int_bitwise17_kernel" => {
                // SAFETY: `fire_hip_int_bitwise17_kernel` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(op),
                    Some(dt_i32),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                    return;
                };
                if let Some(a) = clone_vram(a_ptr) {
                    let b = clone_vram(b_ptr);
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(dt.byte_size())];
                    let bits = (dt.byte_size() * 8) as u64;
                    let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                    for i in 0..n_u {
                        let pa = (a_off as usize).saturating_add(i);
                        let pb = (b_off as usize).saturating_add(i);
                        if dt == DType::Bool {
                            let av = a.get(pa).copied().unwrap_or(0) != 0;
                            let bv =
                                b.as_ref().and_then(|bb| bb.get(pb).copied()).unwrap_or(0) != 0;
                            let r = match op {
                                0 => av & bv,
                                1 => av | bv,
                                2 => av ^ bv,
                                3 => !av,
                                _ => false,
                            };
                            if let Some(slot) = out.get_mut(i) {
                                *slot = u8::from(r);
                            }
                        } else if is_u {
                            let av = dt17_read_u64(&a, pa, dt);
                            let bv = b.as_ref().map_or(0, |bb| dt17_read_u64(bb, pb, dt));
                            let r = match op {
                                0 => av & bv,
                                1 => av | bv,
                                2 => av ^ bv,
                                3 => !av,
                                4 => {
                                    if bv < bits {
                                        av.wrapping_shl(bv as u32)
                                    } else {
                                        0
                                    }
                                }
                                5 | 6 if bv < bits => av.wrapping_shr(bv as u32),
                                _ => 0,
                            };
                            dt17_write_from_u64(&mut out, i, dt, r);
                        } else {
                            let av = dt17_read_i64(&a, pa, dt);
                            let bv = b.as_ref().map_or(0, |bb| dt17_read_i64(bb, pb, dt));
                            let r = match op {
                                0 => av & bv,
                                1 => av | bv,
                                2 => av ^ bv,
                                3 => !av,
                                4 => {
                                    if bv >= 0 && (bv as u64) < bits {
                                        (av as u64).wrapping_shl(bv as u32) as i64
                                    } else {
                                        0
                                    }
                                }
                                5 => {
                                    if bv >= 0 && (bv as u64) < bits {
                                        av.wrapping_shr(bv as u32)
                                    } else if av < 0 {
                                        -1
                                    } else {
                                        0
                                    }
                                }
                                6 if bv >= 0 && (bv as u64) < bits => {
                                    let mask = if bits == 64 {
                                        u64::MAX
                                    } else {
                                        (1u64 << bits) - 1
                                    };
                                    (((av as u64) & mask).wrapping_shr(bv as u32)) as i64
                                }
                                _ => 0,
                            };
                            dt17_write_from_i64(&mut out, i, dt, r);
                        }
                    }
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_int_compare17_kernel" => {
                // SAFETY: `fire_hip_int_compare17_kernel` passes 8 typed args.
                let (
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(cmp),
                    Some(dt_i32),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
                else {
                    return;
                };
                let Some(dt) = u8::try_from(dt_i32).ok().and_then(DType::from_u8) else {
                    return;
                };
                if let (Some(a), Some(b)) = (clone_vram(a_ptr), clone_vram(b_ptr)) {
                    let n_u = n as usize;
                    let mut out = vec![0u8; n_u];
                    let is_u = matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                    for (i, slot) in out.iter_mut().enumerate() {
                        let pa = (a_off as usize).saturating_add(i);
                        let pb = (b_off as usize).saturating_add(i);
                        let res = if dt.is_floating_point() {
                            let av = dt17_read_real_f64(&a, pa, dt);
                            let bv = dt17_read_real_f64(&b, pb, dt);
                            match cmp {
                                0 => av == bv,
                                1 => av != bv,
                                2 => av < bv,
                                3 => av <= bv,
                                4 => av > bv,
                                _ => av >= bv,
                            }
                        } else if is_u {
                            let av = dt17_read_u64(&a, pa, dt);
                            let bv = dt17_read_u64(&b, pb, dt);
                            match cmp {
                                0 => av == bv,
                                1 => av != bv,
                                2 => av < bv,
                                3 => av <= bv,
                                4 => av > bv,
                                _ => av >= bv,
                            }
                        } else {
                            let av = dt17_read_i64(&a, pa, dt);
                            let bv = dt17_read_i64(&b, pb, dt);
                            match cmp {
                                0 => av == bv,
                                1 => av != bv,
                                2 => av < bv,
                                3 => av <= bv,
                                4 => av > bv,
                                _ => av >= bv,
                            }
                        };
                        *slot = u8::from(res);
                    }
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_int_reduce17_kernel" => {
                // SAFETY: `fire_hip_int_reduce17_kernel` passes 9 typed args.
                let (
                    Some(x_ptr),
                    Some(out_ptr),
                    Some(x_off),
                    Some(outer),
                    Some(axis),
                    Some(inner),
                    Some(op),
                    Some(in_dt_i32),
                    Some(out_dt_i32),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u32>(params, 6),
                        read_arg::<i32>(params, 7),
                        read_arg::<i32>(params, 8),
                    )
                })
                else {
                    return;
                };
                let (Some(in_dt), Some(out_dt)) = (
                    u8::try_from(in_dt_i32).ok().and_then(DType::from_u8),
                    u8::try_from(out_dt_i32).ok().and_then(DType::from_u8),
                ) else {
                    return;
                };
                if let Some(x) = clone_vram(x_ptr) {
                    let outer_u = outer as usize;
                    let axis_u = axis as usize;
                    let inner_u = inner as usize;
                    let slices = outer_u.saturating_mul(inner_u);
                    let mut out = vec![0u8; slices.saturating_mul(out_dt.byte_size())];
                    let is_u = matches!(in_dt, DType::U8 | DType::U16 | DType::U32 | DType::U64);
                    for s in 0..slices {
                        let o = s / inner_u;
                        let inn = s % inner_u;
                        let base = (x_off as usize)
                            .saturating_add(o.saturating_mul(axis_u).saturating_mul(inner_u))
                            .saturating_add(inn);
                        if is_u {
                            let mut acc = if op == 1 { 1u64 } else { 0u64 };
                            for a in 0..axis_u {
                                let v = dt17_read_u64(&x, base + a * inner_u, in_dt);
                                match op {
                                    0 => acc = acc.wrapping_add(v),
                                    1 => acc = acc.wrapping_mul(v),
                                    2 => {
                                        if a == 0 || v > acc {
                                            acc = v;
                                        }
                                    }
                                    _ => {
                                        if a == 0 || v < acc {
                                            acc = v;
                                        }
                                    }
                                }
                            }
                            dt17_write_from_u64(&mut out, s, out_dt, acc);
                        } else {
                            let mut acc = if op == 1 { 1i64 } else { 0i64 };
                            for a in 0..axis_u {
                                let v = dt17_read_i64(&x, base + a * inner_u, in_dt);
                                match op {
                                    0 => acc = acc.wrapping_add(v),
                                    1 => acc = acc.wrapping_mul(v),
                                    2 => {
                                        if a == 0 || v > acc {
                                            acc = v;
                                        }
                                    }
                                    _ => {
                                        if a == 0 || v < acc {
                                            acc = v;
                                        }
                                    }
                                }
                            }
                            dt17_write_from_i64(&mut out, s, out_dt, acc);
                        }
                    }
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_where17_kernel" => {
                // SAFETY: `fire_hip_where17_kernel` passes 9 typed args.
                let (
                    Some(c_ptr),
                    Some(a_ptr),
                    Some(b_ptr),
                    Some(out_ptr),
                    Some(c_off),
                    Some(a_off),
                    Some(b_off),
                    Some(n),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<HipDevicePtr>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u32>(params, 8),
                    )
                })
                else {
                    return;
                };
                if let (Some(c), Some(a), Some(b)) =
                    (clone_vram(c_ptr), clone_vram(a_ptr), clone_vram(b_ptr))
                {
                    let n_u = n as usize;
                    let eb = elem_bytes as usize;
                    let mut out = vec![0u8; n_u.saturating_mul(eb)];
                    for i in 0..n_u {
                        let take_a = c
                            .get((c_off as usize).saturating_add(i))
                            .copied()
                            .unwrap_or(0)
                            != 0;
                        let (src, soff) = if take_a {
                            (&a, (a_off as usize).saturating_add(i))
                        } else {
                            (&b, (b_off as usize).saturating_add(i))
                        };
                        let sb = soff.saturating_mul(eb);
                        let db = i.saturating_mul(eb);
                        if let (Some(ss), Some(ds)) =
                            (src.get(sb..sb + eb), out.get_mut(db..db + eb))
                        {
                            ds.copy_from_slice(ss);
                        }
                    }
                    write_vram(out_ptr, &out);
                }
            }
            "fire_hip_gather17_kernel" => {
                // SAFETY: `fire_hip_gather17_kernel` passes 12 typed args.
                let (
                    Some(x_ptr),
                    Some(i_ptr),
                    Some(out_ptr),
                    Some(err_ptr),
                    Some(x_off),
                    Some(i_off),
                    Some(outer),
                    Some(src_dim),
                    Some(idx_dim),
                    Some(inner),
                    Some(idx_is_i64),
                    Some(elem_bytes),
                ) = (unsafe {
                    (
                        read_arg::<HipDevicePtr>(params, 0),
                        read_arg::<HipDevicePtr>(params, 1),
                        read_arg::<HipDevicePtr>(params, 2),
                        read_arg::<HipDevicePtr>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                        read_arg::<u64>(params, 7),
                        read_arg::<u64>(params, 8),
                        read_arg::<u64>(params, 9),
                        read_arg::<i32>(params, 10),
                        read_arg::<u32>(params, 11),
                    )
                })
                else {
                    return;
                };
                if let (Some(x), Some(idxs)) = (clone_vram(x_ptr), clone_vram(i_ptr)) {
                    let outer_u = outer as usize;
                    let src_d = src_dim as usize;
                    let idx_d = idx_dim as usize;
                    let inner_u = inner as usize;
                    let eb = elem_bytes as usize;
                    let total = outer_u.saturating_mul(idx_d).saturating_mul(inner_u);
                    let mut out = vec![0u8; total.saturating_mul(eb)];
                    let mut oob = 0u32;
                    let idx_dt = if idx_is_i64 != 0 {
                        DType::I64
                    } else {
                        DType::I32
                    };
                    for gid in 0..total {
                        let inn = gid % inner_u;
                        let o = (gid / inner_u) / idx_d;
                        let raw_idx =
                            dt17_read_i64(&idxs, (i_off as usize).saturating_add(gid), idx_dt);
                        if raw_idx < 0 || (raw_idx as usize) >= src_d {
                            oob = 1;
                            continue;
                        }
                        let src_elem = (x_off as usize)
                            .saturating_add((o * src_d + raw_idx as usize) * inner_u + inn);
                        let sb = src_elem.saturating_mul(eb);
                        let db = gid.saturating_mul(eb);
                        if let (Some(ss), Some(ds)) = (x.get(sb..sb + eb), out.get_mut(db..db + eb))
                        {
                            ds.copy_from_slice(ss);
                        }
                    }
                    write_vram(out_ptr, &out);
                    write_vram(err_ptr, &oob.to_le_bytes());
                }
            }
            _ => {}
        }
    }

    fn dt17_strided_offset(flat: usize, base_offset: usize, meta: &[u8], rank: usize) -> usize {
        let mut pos = base_offset;
        let mut rem = flat;
        for d in (0..rank).rev() {
            let dim_b = d.saturating_mul(8);
            let str_b = (rank.saturating_add(d)).saturating_mul(8);
            let dim = meta.get(dim_b..dim_b + 8).map_or(1usize, |s| {
                u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as usize
            });
            let stride = meta.get(str_b..str_b + 8).map_or(0usize, |s| {
                u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as usize
            });
            if dim > 0 {
                let coord = rem % dim;
                rem /= dim;
                pos = pos.saturating_add(coord.saturating_mul(stride));
            }
        }
        pos
    }

    fn dt17_read_real_f64(bytes: &[u8], idx: usize, dt: DType) -> f64 {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get(s..s + es) else {
            return 0.0;
        };
        match dt {
            DType::F32 => f64::from(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::F16 => f64::from(DType::f16_bits_to_f32(u16::from_le_bytes([sl[0], sl[1]]))),
            DType::BF16 => f64::from(DType::bf16_bits_to_f32(u16::from_le_bytes([sl[0], sl[1]]))),
            DType::I32 => f64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::I8 => f64::from(sl[0] as i8),
            DType::U8 => f64::from(sl[0]),
            DType::Bool => {
                if sl[0] != 0 {
                    1.0
                } else {
                    0.0
                }
            }
            DType::I64 => {
                i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as f64
            }
            DType::F64 => {
                f64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            DType::F8E4M3Fn => f64::from(DType::f8e4m3fn_bits_to_f32(sl[0])),
            DType::F8E5M2 => f64::from(DType::f8e5m2_bits_to_f32(sl[0])),
            DType::Complex64 => f64::from(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::Complex128 => {
                f64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            DType::I16 => f64::from(i16::from_le_bytes([sl[0], sl[1]])),
            DType::U16 => f64::from(u16::from_le_bytes([sl[0], sl[1]])),
            DType::U32 => f64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::U64 => {
                u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as f64
            }
        }
    }

    fn dt17_read_imag_f64(bytes: &[u8], idx: usize, dt: DType) -> f64 {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get(s..s + es) else {
            return 0.0;
        };
        match dt {
            DType::Complex64 => f64::from(f32::from_le_bytes([sl[4], sl[5], sl[6], sl[7]])),
            DType::Complex128 => {
                f64::from_le_bytes([sl[8], sl[9], sl[10], sl[11], sl[12], sl[13], sl[14], sl[15]])
            }
            _ => 0.0,
        }
    }

    fn dt17_read_i64(bytes: &[u8], idx: usize, dt: DType) -> i64 {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get(s..s + es) else {
            return 0;
        };
        match dt {
            DType::I32 => i64::from(i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::I8 => i64::from(sl[0] as i8),
            DType::U8 => i64::from(sl[0]),
            DType::Bool => i64::from(sl[0] != 0),
            DType::I64 => {
                i64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            DType::I16 => i64::from(i16::from_le_bytes([sl[0], sl[1]])),
            DType::U16 => i64::from(u16::from_le_bytes([sl[0], sl[1]])),
            DType::U32 => i64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::U64 => {
                u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]]) as i64
            }
            _ => dt17_read_real_f64(bytes, idx, dt) as i64,
        }
    }

    fn dt17_read_u64(bytes: &[u8], idx: usize, dt: DType) -> u64 {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get(s..s + es) else {
            return 0;
        };
        match dt {
            DType::U8 => u64::from(sl[0]),
            DType::Bool => u64::from(sl[0] != 0),
            DType::U16 => u64::from(u16::from_le_bytes([sl[0], sl[1]])),
            DType::U32 => u64::from(u32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
            DType::U64 => {
                u64::from_le_bytes([sl[0], sl[1], sl[2], sl[3], sl[4], sl[5], sl[6], sl[7]])
            }
            DType::I8 | DType::I16 | DType::I32 | DType::I64 => {
                dt17_read_i64(bytes, idx, dt) as u64
            }
            _ => dt17_read_real_f64(bytes, idx, dt) as u64,
        }
    }

    fn dt17_write_from_f64(bytes: &mut [u8], idx: usize, dt: DType, re: f64, im: f64) {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get_mut(s..s + es) else {
            return;
        };
        match dt {
            DType::F32 => sl.copy_from_slice(&(re as f32).to_le_bytes()),
            DType::F16 => sl.copy_from_slice(&DType::f32_to_f16_bits(re as f32).to_le_bytes()),
            DType::BF16 => sl.copy_from_slice(&DType::f32_to_bf16_bits(re as f32).to_le_bytes()),
            DType::I32 => sl.copy_from_slice(&(re as i32).to_le_bytes()),
            DType::I8 => sl[0] = (re as i8) as u8,
            DType::U8 => sl[0] = re as u8,
            DType::Bool => sl[0] = u8::from(re != 0.0 || im != 0.0),
            DType::I64 => sl.copy_from_slice(&(re as i64).to_le_bytes()),
            DType::F64 => sl.copy_from_slice(&re.to_le_bytes()),
            DType::F8E4M3Fn => sl[0] = DType::f32_to_f8e4m3fn_bits(re as f32),
            DType::F8E5M2 => sl[0] = DType::f32_to_f8e5m2_bits(re as f32),
            DType::Complex64 => {
                sl[0..4].copy_from_slice(&(re as f32).to_le_bytes());
                sl[4..8].copy_from_slice(&(im as f32).to_le_bytes());
            }
            DType::Complex128 => {
                sl[0..8].copy_from_slice(&re.to_le_bytes());
                sl[8..16].copy_from_slice(&im.to_le_bytes());
            }
            DType::I16 => sl.copy_from_slice(&(re as i16).to_le_bytes()),
            DType::U16 => sl.copy_from_slice(&(re as u16).to_le_bytes()),
            DType::U32 => sl.copy_from_slice(&(re as u32).to_le_bytes()),
            DType::U64 => sl.copy_from_slice(&(re as u64).to_le_bytes()),
        }
    }

    fn dt17_write_from_i64(bytes: &mut [u8], idx: usize, dt: DType, v: i64) {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get_mut(s..s + es) else {
            return;
        };
        match dt {
            DType::F32 => sl.copy_from_slice(&(v as f32).to_le_bytes()),
            DType::F16 => sl.copy_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
            DType::BF16 => sl.copy_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
            DType::I32 => sl.copy_from_slice(&(v as i32).to_le_bytes()),
            DType::I8 => sl[0] = (v as i8) as u8,
            DType::U8 => sl[0] = v as u8,
            DType::Bool => sl[0] = u8::from(v != 0),
            DType::I64 => sl.copy_from_slice(&v.to_le_bytes()),
            DType::F64 => sl.copy_from_slice(&(v as f64).to_le_bytes()),
            DType::F8E4M3Fn => sl[0] = DType::f32_to_f8e4m3fn_bits(v as f32),
            DType::F8E5M2 => sl[0] = DType::f32_to_f8e5m2_bits(v as f32),
            DType::Complex64 => {
                sl[0..4].copy_from_slice(&(v as f32).to_le_bytes());
                sl[4..8].copy_from_slice(&0.0f32.to_le_bytes());
            }
            DType::Complex128 => {
                sl[0..8].copy_from_slice(&(v as f64).to_le_bytes());
                sl[8..16].copy_from_slice(&0.0f64.to_le_bytes());
            }
            DType::I16 => sl.copy_from_slice(&(v as i16).to_le_bytes()),
            DType::U16 => sl.copy_from_slice(&(v as u16).to_le_bytes()),
            DType::U32 => sl.copy_from_slice(&(v as u32).to_le_bytes()),
            DType::U64 => sl.copy_from_slice(&(v as u64).to_le_bytes()),
        }
    }

    fn dt17_write_from_u64(bytes: &mut [u8], idx: usize, dt: DType, v: u64) {
        let es = dt.byte_size();
        let s = idx.saturating_mul(es);
        let Some(sl) = bytes.get_mut(s..s + es) else {
            return;
        };
        match dt {
            DType::F32 => sl.copy_from_slice(&(v as f32).to_le_bytes()),
            DType::F16 => sl.copy_from_slice(&DType::f32_to_f16_bits(v as f32).to_le_bytes()),
            DType::BF16 => sl.copy_from_slice(&DType::f32_to_bf16_bits(v as f32).to_le_bytes()),
            DType::I32 => sl.copy_from_slice(&(v as i32).to_le_bytes()),
            DType::I8 => sl[0] = (v as i8) as u8,
            DType::U8 => sl[0] = v as u8,
            DType::Bool => sl[0] = u8::from(v != 0),
            DType::I64 => sl.copy_from_slice(&(v as i64).to_le_bytes()),
            DType::F64 => sl.copy_from_slice(&(v as f64).to_le_bytes()),
            DType::F8E4M3Fn => sl[0] = DType::f32_to_f8e4m3fn_bits(v as f32),
            DType::F8E5M2 => sl[0] = DType::f32_to_f8e5m2_bits(v as f32),
            DType::Complex64 => {
                sl[0..4].copy_from_slice(&(v as f32).to_le_bytes());
                sl[4..8].copy_from_slice(&0.0f32.to_le_bytes());
            }
            DType::Complex128 => {
                sl[0..8].copy_from_slice(&(v as f64).to_le_bytes());
                sl[8..16].copy_from_slice(&0.0f64.to_le_bytes());
            }
            DType::I16 => sl.copy_from_slice(&(v as i16).to_le_bytes()),
            DType::U16 => sl.copy_from_slice(&(v as u16).to_le_bytes()),
            DType::U32 => sl.copy_from_slice(&(v as u32).to_le_bytes()),
            DType::U64 => sl.copy_from_slice(&v.to_le_bytes()),
        }
    }

    unsafe extern "C" fn mock_hip_module_launch_kernel(
        f: HipFunction,
        grid_dim_x: c_uint,
        grid_dim_y: c_uint,
        grid_dim_z: c_uint,
        block_dim_x: c_uint,
        block_dim_y: c_uint,
        block_dim_z: c_uint,
        _shared_mem_bytes: c_uint,
        _stream: HipStream,
        kernel_params: *mut *mut c_void,
        _extra: *mut *mut c_void,
    ) -> HipError {
        if f.is_null()
            || grid_dim_x == 0
            || grid_dim_y == 0
            || grid_dim_z == 0
            || block_dim_x == 0
            || block_dim_y == 0
            || block_dim_z == 0
        {
            return 1;
        }
        LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
        let kname = func_table()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&(f as usize))
            .cloned();
        if let Some(name) = kname {
            // SAFETY: `kernel_params` adheres to `name`'s ABI as marshaled by `RocmContext::launch_*`.
            unsafe { simulate_hip_kernel(&name, kernel_params) };
        }
        HIP_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_create(
        prog: *mut HiprtcProgram,
        _src: *const c_char,
        _name: *const c_char,
        _nh: c_int,
        _h: *const *const c_char,
        _inc: *const *const c_char,
    ) -> HiprtcResult {
        if prog.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *prog = 0x66usize as HiprtcProgram };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_compile(
        _prog: HiprtcProgram,
        _n: c_int,
        _opts: *const *const c_char,
    ) -> HiprtcResult {
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_code_size(
        _prog: HiprtcProgram,
        sz: *mut usize,
    ) -> HiprtcResult {
        if sz.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *sz = 8 };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_code(_prog: HiprtcProgram, buf: *mut c_char) -> HiprtcResult {
        if buf.is_null() {
            return 1;
        }
        let hsaco = b"\x7fELFHSAC";
        // SAFETY: Caller allocated 8 bytes matching `mock_hiprtc_code_size`.
        unsafe {
            ptr::copy_nonoverlapping(hsaco.as_ptr(), buf.cast::<u8>(), hsaco.len());
        }
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_log_size(
        _prog: HiprtcProgram,
        sz: *mut usize,
    ) -> HiprtcResult {
        if sz.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *sz = 0 };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_log(_prog: HiprtcProgram, _buf: *mut c_char) -> HiprtcResult {
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hiprtc_destroy(prog: *mut HiprtcProgram) -> HiprtcResult {
        if prog.is_null() {
            return 1;
        }
        // SAFETY: Checked non-null.
        unsafe { *prog = ptr::null_mut() };
        HIPRTC_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_create(handle: *mut HipblasHandle) -> HipblasStatus {
        if handle.is_null() {
            return 1;
        }
        let id = NEXT_HANDLE.fetch_add(16, Ordering::Relaxed);
        // SAFETY: Checked non-null.
        unsafe { *handle = id as HipblasHandle };
        HIPBLAS_STATUS_SUCCESS
    }

    unsafe extern "C" fn mock_hipblas_destroy(handle: HipblasHandle) -> HipblasStatus {
        if handle.is_null() {
            1
        } else {
            HIPBLAS_STATUS_SUCCESS
        }
    }

    unsafe extern "C" fn mock_hipblas_set_stream(
        handle: HipblasHandle,
        stream: HipStream,
    ) -> HipblasStatus {
        if handle.is_null() || stream.is_null() {
            1
        } else {
            HIPBLAS_STATUS_SUCCESS
        }
    }

    unsafe extern "C" fn mock_hipblas_sgemm(
        handle: HipblasHandle,
        transa: HipblasOperation,
        transb: HipblasOperation,
        m_cm: c_int,
        n_cm: c_int,
        k_cm: c_int,
        alpha: *const f32,
        a_cm: *const f32,
        lda: c_int,
        b_cm: *const f32,
        ldb: c_int,
        beta: *const f32,
        c_cm: *mut f32,
        ldc: c_int,
    ) -> HipblasStatus {
        if handle.is_null()
            || alpha.is_null()
            || beta.is_null()
            || a_cm.is_null()
            || b_cm.is_null()
            || c_cm.is_null()
            || m_cm <= 0
            || n_cm <= 0
            || k_cm <= 0
            || lda <= 0
            || ldb <= 0
            || ldc <= 0
            || transa != HIPBLAS_OP_N
            || transb != HIPBLAS_OP_N
        {
            return 4;
        }
        LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `alpha` and `beta` were checked non-null.
        let (alpha_v, beta_v) = unsafe { (*alpha, *beta) };
        let b_row_ptr = a_cm.cast_mut().cast::<c_void>();
        let a_row_ptr = b_cm.cast_mut().cast::<c_void>();
        let c_row_ptr = c_cm.cast::<c_void>();
        let (Some(a_row), Some(b_row), Some(mut c_row)) = (
            clone_vram(a_row_ptr),
            clone_vram(b_row_ptr),
            clone_vram(c_row_ptr),
        ) else {
            return 1;
        };
        mock_math::eval_sgemm_row_major(
            &a_row,
            &b_row,
            &mut c_row,
            n_cm as usize,
            m_cm as usize,
            k_cm as usize,
            lda as usize,
            ldb as usize,
            ldc as usize,
            alpha_v,
            beta_v,
        );
        write_vram(c_row_ptr, &c_row);
        HIPBLAS_STATUS_SUCCESS
    }

    pub(super) fn new_mock_rocm_context(ordinal: usize) -> FireResult<Arc<RocmContext>> {
        let driver = Arc::new(LoadedHipDriver::from_symbols(HipRuntimeSymbols {
            hip_init: mock_hip_init,
            hip_get_device_count: mock_hip_get_device_count,
            hip_set_device: mock_hip_set_device,
            hip_device_get_name: Some(mock_hip_device_get_name),
            hip_get_device_properties: None,
            hip_driver_get_version: Some(mock_hip_driver_get_version),
            hip_mem_get_info: Some(mock_hip_mem_get_info),
            hip_malloc: mock_hip_malloc,
            hip_free: mock_hip_free,
            hip_memcpy_htod_async: mock_hip_memcpy_htod_async,
            hip_memcpy_dtoh_async: mock_hip_memcpy_dtoh_async,
            hip_memcpy_dtod_async: mock_hip_memcpy_dtod_async,
            hip_memset_d8_async: mock_hip_memset_d8_async,
            hip_stream_create: mock_hip_stream_create,
            hip_stream_destroy: mock_hip_stream_destroy,
            hip_stream_synchronize: mock_hip_stream_synchronize,
            hip_module_load_data: mock_hip_module_load_data,
            hip_module_unload: mock_hip_module_unload,
            hip_module_get_function: mock_hip_module_get_function,
            hip_module_launch_kernel: mock_hip_module_launch_kernel,
        }));
        let hiprtc = HiprtcCompiler::from_symbols(HiprtcSymbols {
            hiprtc_create_program: mock_hiprtc_create,
            hiprtc_compile_program: mock_hiprtc_compile,
            hiprtc_get_code_size: mock_hiprtc_code_size,
            hiprtc_get_code: mock_hiprtc_code,
            hiprtc_get_program_log_size: mock_hiprtc_log_size,
            hiprtc_get_program_log: mock_hiprtc_log,
            hiprtc_destroy_program: mock_hiprtc_destroy,
        });
        let hipblas = LoadedHipblas::from_symbols(HipblasSymbols {
            hipblas_create: mock_hipblas_create,
            hipblas_destroy: mock_hipblas_destroy,
            hipblas_set_stream: Some(mock_hipblas_set_stream),
            hipblas_sgemm: mock_hipblas_sgemm,
        });
        let cache_dir = std::env::temp_dir().join(format!(
            "fire_mock_rocm_cache_{}_{ordinal}",
            std::process::id()
        ));
        RocmContext::from_parts(
            ordinal,
            driver,
            Some(hiprtc),
            Some(hipblas),
            Some(cache_dir),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static ROCM_TEST_SERIAL: Mutex<()> = Mutex::new(());

    fn f32s_to_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn bytes_to_f32s(bytes: &[u8]) -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn mock_rocm_launchers_execute_real_math_and_validate_pools() {
        let _guard = ROCM_TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let ord = 777usize;
        let ctx = new_mock_rocm_context(ord).expect("mock rocm context");
        let mock_guard = MockRocmContextGuard::install(ord, Arc::clone(&ctx));
        assert!(mock_guard.previous().is_none());

        let resolved = rocm_dispatch_context(ord).expect("resolve installed mock rocm context");
        assert!(Arc::ptr_eq(&ctx, &resolved));

        // 1. Unary Relu
        let x = ctx
            .alloc_from_bytes(&f32s_to_bytes(&[-2.0, 0.5, -1.0, 3.5]))
            .expect("x");
        let mut out = ctx.alloc_zeroed(16).expect("out");
        ctx.launch_unary(&x, &mut out, 0, 4, UnaryOp::Relu, DType::F32)
            .expect("launch_unary");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("d2h")),
            vec![0.0, 0.5, 0.0, 3.5]
        );

        // 2. Binary Add
        let y = ctx
            .alloc_from_bytes(&f32s_to_bytes(&[10.0, 20.0, 30.0, 40.0]))
            .expect("y");
        ctx.launch_binary_dense(&x, &y, &mut out, 0, 0, 4, BinaryOp::Add, DType::F32)
            .expect("launch_binary_dense");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("d2h")),
            vec![8.0, 20.5, 29.0, 43.5]
        );

        // 3. Matmul tiled 2x2 @ 2x2
        let a = ctx
            .alloc_from_bytes(&f32s_to_bytes(&[1.0, 2.0, 3.0, 4.0]))
            .expect("a");
        let b = ctx
            .alloc_from_bytes(&f32s_to_bytes(&[5.0, 6.0, 7.0, 8.0]))
            .expect("b");
        ctx.launch_matmul_tiled(&a, &b, &mut out, 0, 0, 1, 2, 2, 2, DType::F32)
            .expect("launch_matmul_tiled");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("d2h")),
            vec![19.0, 22.0, 43.0, 50.0]
        );

        // 4. hipBLAS SGEMM
        let mut c_blas = ctx.alloc_zeroed(16).expect("c_blas");
        ctx.hipblas_sgemm_row_major(&a, &b, &mut c_blas, 2, 2, 2, 1.0, 0.0)
            .expect("hipblas_sgemm_row_major");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&c_blas).expect("d2h")),
            vec![19.0, 22.0, 43.0, 50.0]
        );

        // 5. Softmax, RMSNorm, LayerNorm, Reduce, Special, Bitwise, Searchsorted, MaskedReduce
        ctx.launch_softmax(&a, &mut out, 0, 2, 2, 1, false, DType::F32)
            .expect("softmax");
        ctx.launch_rms_norm(&a, None, &mut out, 0, 0, 2, 2, 1e-5, DType::F32)
            .expect("rms_norm");
        ctx.launch_layer_norm(&a, None, None, &mut out, None, None, 2, 2, 1e-5, DType::F32)
            .expect("layer_norm");
        let mut red = ctx.alloc_zeroed(8).expect("red");
        ctx.launch_reduce_axis(&a, &mut red, 0, 2, 2, 1, ReduceOp::Sum, DType::F32)
            .expect("reduce_axis");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&red).expect("red d2h")),
            vec![3.0, 7.0]
        );

        ctx.launch_special_unary(&a, &mut out, 4, RocmSpecialUnaryOp::Exp2, DType::F32)
            .expect("special_unary");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&out).expect("exp2 d2h")),
            vec![2.0, 4.0, 8.0, 16.0]
        );
        ctx.launch_special_binary(
            &a,
            &b,
            &mut out,
            4,
            RocmSpecialBinaryOp::Copysign,
            DType::F32,
        )
        .expect("special_binary");

        let i64_a = ctx
            .alloc_from_bytes(
                &[0b1100i64, 0b1010]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("i64_a");
        let i64_b = ctx
            .alloc_from_bytes(
                &[0b1010i64, 0b0110]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("i64_b");
        let mut i64_out = ctx.alloc_zeroed(16).expect("i64_out");
        ctx.launch_bitwise_int(
            &i64_a,
            Some(&i64_b),
            &mut i64_out,
            2,
            RocmBitwiseOp::And,
            DType::I64,
        )
        .expect("bitwise_and");
        let got_i64: Vec<i64> = ctx
            .copy_to_host_bytes(&i64_out)
            .expect("i64 d2h")
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_le_bytes(c))
            .collect();
        assert_eq!(got_i64, vec![0b1000, 0b0010]);

        let mut ss_out = ctx.alloc_zeroed(8).expect("ss_out");
        let q = ctx
            .alloc_from_bytes(&f32s_to_bytes(&[0.5, 3.5]))
            .expect("q");
        ctx.launch_searchsorted(&a, &q, &mut ss_out, 1, 4, 2, true, false, DType::F32)
            .expect("searchsorted");
        let got_ss: Vec<i32> = ctx
            .copy_to_host_bytes(&ss_out)
            .expect("ss d2h")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        assert_eq!(got_ss, vec![0, 3]);

        let mask = ctx.alloc_from_bytes(&[1u8, 0, 1, 1]).expect("mask");
        ctx.launch_masked_reduce(
            &a,
            &mask,
            &mut red,
            2,
            2,
            1,
            RocmMaskedReduceOp::Sum,
            DType::F32,
        )
        .expect("masked_reduce");
        assert_eq!(
            bytes_to_f32s(&ctx.copy_to_host_bytes(&red).expect("masked d2h")),
            vec![1.0, 7.0]
        );

        // Foreign pool mismatch check
        let foreign_ctx = new_mock_rocm_context(ord + 1).expect("foreign");
        let mut foreign_buf = foreign_ctx.alloc_zeroed(16).expect("foreign_buf");
        assert!(matches!(
            ctx.launch_unary(&x, &mut foreign_buf, 0, 4, UnaryOp::Neg, DType::F32),
            Err(FireError::DeviceMismatch(_))
        ));

        let removed = mock_guard.remove();
        assert!(removed.is_some());
        assert!(existing_test_rocm_context(ord).is_none());
    }

    #[test]
    fn r13_03_view_bounds_and_signed_logical_shr_regression() {
        use fire_types::{Shape, Strides};

        let ctx = new_mock_rocm_context(928).expect("mock ctx");

        // 1. MAJOR-3: validate_rocm_view_bounds rejects undersized buffers & rank/stride mismatch
        let tiny_buf = StorageBuffer::Rocm(ctx.alloc_zeroed(2).expect("tiny"));
        let ok_bool = StorageBuffer::Rocm(ctx.alloc_from_bytes(&[1u8, 0, 1, 0]).expect("bool"));
        let ok_idx = StorageBuffer::Rocm(
            ctx.alloc_from_bytes(
                &[0i32, 0, 0, 0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>(),
            )
            .expect("idx"),
        );
        let s4 = Shape::new(&[4]);
        let st4 = Strides::contiguous(&s4);
        let bad_st = Strides::new(&[1, 1]);

        let tiny_i32 = TensorView {
            buf: &tiny_buf,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::I32,
        };
        let bad_rank_i32 = TensorView {
            buf: &ok_idx,
            shape: &s4,
            strides: &bad_st,
            offset: 0,
            dtype: DType::I32,
        };
        let ok_i32 = TensorView {
            buf: &ok_idx,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::I32,
        };
        let cond_v = TensorView {
            buf: &ok_bool,
            shape: &s4,
            strides: &st4,
            offset: 0,
            dtype: DType::Bool,
        };

        assert!(matches!(
            ctx.run_cast_dtype(tiny_i32, DType::F32),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_contiguous_copy(tiny_i32),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_contiguous_copy(bad_rank_i32),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_int_compare(tiny_i32, ok_i32, 0),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_int_reduce17(tiny_i32, 0, 0, DType::I64),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_where17(cond_v, tiny_i32, ok_i32),
            Err(FireError::ShapeMismatch(_))
        ));
        assert!(matches!(
            ctx.run_gather17(tiny_i32, 0, ok_i32),
            Err(FireError::ShapeMismatch(_))
        ));

        // 2. MAJOR-5: signed LogicalRightShift masks to narrow width (I8/I16/I32/I64)
        let a_i8 = ctx.alloc_from_bytes(&[(-1i8) as u8]).expect("a_i8");
        let b_i8 = ctx.alloc_from_bytes(&[1u8]).expect("b_i8");
        let mut o_i8 = ctx.alloc_zeroed(1).expect("o_i8");
        ctx.launch_bitwise_int(
            &a_i8,
            Some(&b_i8),
            &mut o_i8,
            1,
            RocmBitwiseOp::LogicalRightShift,
            DType::I8,
        )
        .expect("i8 lshr");
        assert_eq!(ctx.copy_to_host_bytes(&o_i8).expect("d2h i8"), vec![127u8]);

        let a_i16 = ctx.alloc_from_bytes(&(-1i16).to_le_bytes()).expect("a_i16");
        let b_i16 = ctx.alloc_from_bytes(&1i16.to_le_bytes()).expect("b_i16");
        let mut o_i16 = ctx.alloc_zeroed(2).expect("o_i16");
        ctx.launch_bitwise_int(
            &a_i16,
            Some(&b_i16),
            &mut o_i16,
            1,
            RocmBitwiseOp::LogicalRightShift,
            DType::I16,
        )
        .expect("i16 lshr");
        let got_i16 = ctx.copy_to_host_bytes(&o_i16).expect("d2h i16");
        assert_eq!(i16::from_le_bytes([got_i16[0], got_i16[1]]), i16::MAX);

        let a_i32 = ctx.alloc_from_bytes(&(-1i32).to_le_bytes()).expect("a_i32");
        let b_i32 = ctx.alloc_from_bytes(&1i32.to_le_bytes()).expect("b_i32");
        let mut o_i32 = ctx.alloc_zeroed(4).expect("o_i32");
        ctx.launch_bitwise_int(
            &a_i32,
            Some(&b_i32),
            &mut o_i32,
            1,
            RocmBitwiseOp::LogicalRightShift,
            DType::I32,
        )
        .expect("i32 lshr");
        let got_i32 = ctx.copy_to_host_bytes(&o_i32).expect("d2h i32");
        assert_eq!(
            i32::from_le_bytes([got_i32[0], got_i32[1], got_i32[2], got_i32[3]]),
            i32::MAX
        );

        let a_i64 = ctx.alloc_from_bytes(&(-1i64).to_le_bytes()).expect("a_i64");
        let b_i64 = ctx.alloc_from_bytes(&1i64.to_le_bytes()).expect("b_i64");
        let mut o_i64 = ctx.alloc_zeroed(8).expect("o_i64");
        ctx.launch_bitwise_int(
            &a_i64,
            Some(&b_i64),
            &mut o_i64,
            1,
            RocmBitwiseOp::LogicalRightShift,
            DType::I64,
        )
        .expect("i64 lshr");
        let got_i64 = ctx.copy_to_host_bytes(&o_i64).expect("d2h i64");
        assert_eq!(
            i64::from_le_bytes([
                got_i64[0], got_i64[1], got_i64[2], got_i64[3], got_i64[4], got_i64[5], got_i64[6],
                got_i64[7],
            ]),
            i64::MAX
        );
    }
}
