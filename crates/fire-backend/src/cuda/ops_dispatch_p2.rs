//! Wave 2 (`P2`) CUDA dispatch methods on [`super::CudaContext`] and matching mock CUDA
//! runtime evaluators for local host parity testing.

use std::ffi::c_void;
use std::ptr;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::cuda::CublasGemmParams;
use crate::cuda::kernels::cuda_float_dtype_code;
use crate::cuda::kernels_nanochat::{
    Broadcast2Meta, Broadcast3Meta, Strided1Meta, cuda_nanochat_float_dtype_code,
};
use crate::cuda::kernels_p2::{
    CUDA_P2_ARANGE_SRC, CUDA_P2_CAST_STRIDED_SRC, CUDA_P2_COMPARE_BROADCAST_SRC,
    CUDA_P2_COMPARE_SCALAR_SRC, CUDA_P2_FLASH_ATTN_BWD_DKV_SRC, CUDA_P2_FLASH_ATTN_BWD_DQ_SRC,
    CUDA_P2_FLASH_ATTN_BWD_PREP_SRC, CUDA_P2_FLASH_ATTN_FWD_SRC, CUDA_P2_FLOAT_PRED_SRC,
    CUDA_P2_LOGICAL_BINARY_SRC, CUDA_P2_LOGICAL_UNARY_SRC, CUDA_P2_MASKED_FILL_STRIDED_SRC,
    CUDA_P2_REDUCE_BLOCK_SRC, CUDA_P2_REDUCE_STAGE1_SRC, CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC,
    CUDA_P2_STRIDED_TO_DENSE_SRC, CUDA_P2_WHERE_BROADCAST_SRC, CUDA_P3_ATTN_SOFTMAX_BWD_SRC,
    CUDA_P3_ATTN_SOFTMAX_FWD_SRC, CUDA_P3_CE_EXT_BWD_SRC,
};
use crate::cuda::kernels_wave10::CudaReduceOp;
use crate::cuda::kernels_wave13::cuda_wave13_dtype17_code;
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::{StorageBuffer, TensorView};

const BLOCK_1D: u32 = 256;
const BLOCK_FLASH: u32 = 128;
const MAX_GRID_X: usize = 65_535;
const MAX_RANK: usize = 8;

#[inline]
fn arg_ptr<T>(val: &mut T) -> *mut c_void {
    (val as *mut T).cast::<c_void>()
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
fn grid_1d_strided(total: usize, op: &str) -> FireResult<[u32; 3]> {
    let blocks = total.div_ceil(BLOCK_1D as usize).clamp(1, MAX_GRID_X);
    Ok([checked_u32(blocks, op, "grid_x")?, 1, 1])
}

fn ensure_buf_cap(buf: &CudaBuffer, req_bytes: usize, op: &str, label: &str) -> FireResult<()> {
    if buf.len() < req_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: buffer '{label}' too small: got {} bytes, need {req_bytes} bytes",
            buf.len()
        )));
    }
    if req_bytes > 0 && buf.device_ptr() == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: buffer '{label}' has null device pointer for {req_bytes} bytes"
        )));
    }
    Ok(())
}

fn validate_strided_bounds_u(
    buf: &CudaBuffer,
    offset: usize,
    dims: &[usize],
    strides: &[usize],
    elem_bytes: usize,
    op: &str,
    label: &str,
) -> FireResult<()> {
    let numel = dims.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: '{label}' numel overflow")))
    })?;
    if numel == 0 {
        return Ok(());
    }
    if dims.len() != strides.len() {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' rank {} != strides len {}",
            dims.len(),
            strides.len()
        )));
    }
    let mut max_elem = offset;
    for (&d, &s) in dims.iter().zip(strides.iter()) {
        if d > 1 {
            let span = (d - 1).checked_mul(s).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{label}' stride span overflow"))
            })?;
            max_elem = max_elem.checked_add(span).ok_or_else(|| {
                FireError::OutOfBounds(format!("{op}: '{label}' max element offset overflow"))
            })?;
        }
    }
    let req_elems = max_elem.checked_add(1).ok_or_else(|| {
        FireError::OutOfBounds(format!("{op}: '{label}' required element count overflow"))
    })?;
    ensure_buf_cap(
        buf,
        checked_elem_bytes(req_elems, elem_bytes, op, label)?,
        op,
        label,
    )
}

fn pack_strided1_u(dims: &[usize], strides: &[usize], op: &str) -> FireResult<Strided1Meta> {
    if dims.len() > MAX_RANK || dims.len() != strides.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: rank {} unsupported for by-value Strided1Meta (max {MAX_RANK})",
            dims.len()
        )));
    }
    let mut meta = Strided1Meta {
        rank: dims.len() as u32,
        ..Default::default()
    };
    for i in 0..dims.len() {
        meta.dims[i] = checked_u64(dims[i], op, "dim")?;
        meta.strides[i] = i64::try_from(strides[i])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: stride overflows i64")))?;
    }
    Ok(meta)
}

fn pack_broadcast2_u(
    dims: &[usize],
    sa: &[usize],
    sb: &[usize],
    op: &str,
) -> FireResult<Broadcast2Meta> {
    if dims.len() > MAX_RANK || dims.len() != sa.len() || dims.len() != sb.len() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: rank {} unsupported for Broadcast2Meta (max {MAX_RANK})",
            dims.len()
        )));
    }
    let mut meta = Broadcast2Meta {
        rank: dims.len() as u32,
        ..Default::default()
    };
    for i in 0..dims.len() {
        meta.dims[i] = checked_u64(dims[i], op, "dim")?;
        meta.sa[i] = i64::try_from(sa[i])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: sa stride overflows i64")))?;
        meta.sb[i] = i64::try_from(sb[i])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: sb stride overflows i64")))?;
    }
    Ok(meta)
}

fn pack_broadcast3_u(
    dims: &[usize],
    sa: &[usize],
    sb: &[usize],
    sc: &[usize],
    op: &str,
) -> FireResult<Broadcast3Meta> {
    if dims.len() > MAX_RANK
        || dims.len() != sa.len()
        || dims.len() != sb.len()
        || dims.len() != sc.len()
    {
        return Err(FireError::InvalidArgument(format!(
            "{op}: rank {} unsupported for Broadcast3Meta (max {MAX_RANK})",
            dims.len()
        )));
    }
    let mut meta = Broadcast3Meta {
        rank: dims.len() as u32,
        ..Default::default()
    };
    for i in 0..dims.len() {
        meta.dims[i] = checked_u64(dims[i], op, "dim")?;
        meta.sa[i] = i64::try_from(sa[i])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: sa stride overflows i64")))?;
        meta.sb[i] = i64::try_from(sb[i])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: sb stride overflows i64")))?;
        meta.sc[i] = i64::try_from(sc[i])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: sc stride overflows i64")))?;
    }
    Ok(meta)
}

/// Resolves `(dtype, cmp_code, f64)` into `(effective_cmp_code, mode, rhs_f64, rhs_i64, rhs_u64)`
/// matching exact integer-vs-`f64` boundary semantics of `fire-tensor::ops::compare`.
fn resolve_scalar_f64_cmp(dtype: DType, cmp_code: u32, val: f64) -> (u32, u32, f64, i64, u64) {
    if dtype.is_floating_point() {
        return (cmp_code, 0, val, 0, 0);
    }
    // Always-false (3) vs Always-true (4) helper from ordering sign:
    // ord_gt_rhs: every element x > val; ord_lt_rhs: every element x < val.
    let always_from_gt = |c: u32| -> u32 { if matches!(c, 1 | 4 | 5) { 4 } else { 3 } };
    let always_from_lt = |c: u32| -> u32 { if matches!(c, 1..=3) { 4 } else { 3 } };
    if val.is_nan() {
        return (cmp_code, if cmp_code == 1 { 4 } else { 3 }, val, 0, 0);
    }
    if val == f64::INFINITY {
        return (cmp_code, always_from_lt(cmp_code), val, 0, 0);
    }
    if val == f64::NEG_INFINITY {
        return (cmp_code, always_from_gt(cmp_code), val, 0, 0);
    }

    let (min_v, max_v, is_unsigned): (i128, i128, bool) = match dtype {
        DType::I8 => (i128::from(i8::MIN), i128::from(i8::MAX), false),
        DType::I16 => (i128::from(i16::MIN), i128::from(i16::MAX), false),
        DType::I32 => (i128::from(i32::MIN), i128::from(i32::MAX), false),
        DType::I64 => (i128::from(i64::MIN), i128::from(i64::MAX), false),
        DType::U8 => (0, i128::from(u8::MAX), true),
        DType::U16 => (0, i128::from(u16::MAX), true),
        DType::U32 => (0, i128::from(u32::MAX), true),
        DType::U64 => (0, i128::from(u64::MAX), true),
        DType::Bool => (0, 1, true),
        _ => return (cmp_code, 0, val, 0, 0),
    };

    if val < (min_v as f64) {
        return (cmp_code, always_from_gt(cmp_code), val, 0, 0);
    }
    let upper_excl = if is_unsigned {
        if dtype == DType::U64 {
            18_446_744_073_709_551_616.0_f64
        } else {
            (max_v + 1) as f64
        }
    } else if dtype == DType::I64 {
        9_223_372_036_854_775_808.0_f64
    } else {
        (max_v + 1) as f64
    };
    if val >= upper_excl {
        return (cmp_code, always_from_lt(cmp_code), val, 0, 0);
    }

    let fl_f = val.floor();
    let fl_i = fl_f as i128;
    let is_exact_int = val == fl_f;

    if is_exact_int {
        if fl_i < min_v {
            return (cmp_code, always_from_gt(cmp_code), val, 0, 0);
        }
        if fl_i > max_v {
            return (cmp_code, always_from_lt(cmp_code), val, 0, 0);
        }
        if is_unsigned {
            (cmp_code, 2, 0.0, 0, fl_i as u64)
        } else {
            (cmp_code, 1, 0.0, fl_i as i64, 0)
        }
    } else {
        // Strictly between `fl_i` and `fl_i + 1`.
        match cmp_code {
            0 => (0, 3, 0.0, 0, 0), // Eq -> AlwaysFalse
            1 => (1, 4, 0.0, 0, 0), // Ne -> AlwaysTrue
            2 | 3 => {
                // x < val  <=>  x <= fl_i
                if fl_i < min_v {
                    (3, 3, 0.0, 0, 0)
                } else if fl_i >= max_v {
                    (3, 4, 0.0, 0, 0)
                } else if is_unsigned {
                    (3, 2, 0.0, 0, fl_i as u64)
                } else {
                    (3, 1, 0.0, fl_i as i64, 0)
                }
            }
            _ => {
                // x > val  <=>  x > fl_i
                if fl_i < min_v {
                    (4, 4, 0.0, 0, 0)
                } else if fl_i >= max_v {
                    (4, 3, 0.0, 0, 0)
                } else if is_unsigned {
                    (4, 2, 0.0, 0, fl_i as u64)
                } else {
                    (4, 1, 0.0, fl_i as i64, 0)
                }
            }
        }
    }
}

/// Resolves `(dtype, cmp_code, i64)` into `(effective_cmp_code, mode, rhs_f64, rhs_i64, rhs_u64)`
/// with exact lossless semantics across all real scalar dtypes (including `F64` vs `i64::MAX`).
fn resolve_scalar_i64_cmp(dtype: DType, cmp_code: u32, val: i64) -> (u32, u32, f64, i64, u64) {
    if dtype.is_floating_point() {
        if (-9_007_199_254_740_992i64..=9_007_199_254_740_992i64).contains(&val) {
            return (cmp_code, 0, val as f64, 0, 0);
        }
        return (cmp_code, 5, 0.0, val, 0);
    }
    match dtype {
        DType::I8 | DType::I16 | DType::I32 | DType::I64 => (cmp_code, 1, 0.0, val, 0),
        DType::U8 | DType::U16 | DType::U32 | DType::U64 | DType::Bool => {
            if val < 0 {
                // Every unsigned/bool element >= 0 > val.
                let mode = if matches!(cmp_code, 1 | 4 | 5) { 4 } else { 3 };
                (cmp_code, mode, 0.0, 0, 0)
            } else {
                (cmp_code, 2, 0.0, 0, val as u64)
            }
        }
        _ => (cmp_code, 0, val as f64, 0, 0),
    }
}

// Opt in for finite FP16 self-attention. GQA packs multiple heads per GEMM
// and cannot advance a single query block across all of them.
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

enum CudaBufRefP2<'a> {
    Borrowed(&'a CudaBuffer),
    Owned(CudaBuffer),
}

impl CudaBufRefP2<'_> {
    #[inline]
    fn as_buf(&self) -> &CudaBuffer {
        match self {
            Self::Borrowed(b) => b,
            Self::Owned(b) => b,
        }
    }

    #[inline]
    fn device_ptr(&self) -> u64 {
        self.as_buf().device_ptr()
    }
}

impl super::CudaContext {
    #[inline]
    fn ensure_pool_p2(&self, buf: &CudaBuffer, op: &str, label: &str) -> FireResult<()> {
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(())
    }

    #[inline]
    fn require_cuda_buf_p2<'a>(
        &self,
        view: &TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<&'a CudaBuffer> {
        let buf = match view.buf {
            StorageBuffer::Cuda(b) => b,
            other => {
                return Err(FireError::DeviceMismatch(format!(
                    "{op}: expected Device::Cuda for '{label}', got {}",
                    other.device()
                )));
            }
        };
        self.ensure_pool_p2(buf, op, label)?;
        Ok(buf)
    }

    fn ensure_contig_p2<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRefP2<'a>, usize)> {
        let buf = self.require_cuda_buf_p2(&view, op, label)?;
        if view.is_contiguous() {
            validate_strided_bounds_u(
                buf,
                view.offset,
                view.shape.dims(),
                view.strides.as_slice(),
                view.dtype.byte_size(),
                op,
                label,
            )?;
            return Ok((CudaBufRefP2::Borrowed(buf), view.offset));
        }
        let owned = self.run_contiguous_copy(view)?;
        Ok((CudaBufRefP2::Owned(owned), 0))
    }

    // ------------------------------------------------------------------------
    // 1. By-Value `rank <= 8` Strided-to-Dense Copy & Cast
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_strided_to_dense_p2(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        src_offset: usize,
        dims: &[usize],
        strides: &[usize],
        elem_bytes: usize,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_strided_to_dense_p2";
        self.ensure_pool_p2(src, OP, "src")?;
        self.ensure_pool_p2(dst, OP, "dst")?;
        validate_strided_bounds_u(src, src_offset, dims, strides, elem_bytes, OP, "src")?;
        let numel = dims.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel overflow")))
        })?;
        ensure_buf_cap(
            dst,
            checked_elem_bytes(numel, elem_bytes, OP, "dst")?,
            OP,
            "dst",
        )?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }
        let mut meta = pack_strided1_u(dims, strides, OP)?;
        // BTHD -> BHTD copies in attention have unit stride across the head.
        // Address aligned rows in 8-byte words so each index calculation
        // transfers four FP16 or two FP32 values. Bounds were checked in bytes.
        let mut src_offset = src_offset;
        let mut numel = numel;
        let mut elem_bytes = elem_bytes;
        if let ([_, _, _, width], [sb, sh, st, 1], 2 | 4) = (dims, strides, elem_bytes) {
            let lanes = 8 / elem_bytes;
            if [src_offset, *width, *sb, *sh, *st]
                .iter()
                .all(|v| v.is_multiple_of(lanes))
                && src.device_ptr().is_multiple_of(8)
                && dst.device_ptr().is_multiple_of(8)
            {
                meta.dims[3] /= lanes as u64;
                for stride in &mut meta.strides[..3] {
                    *stride /= lanes as i64;
                }
                src_offset /= lanes;
                numel /= lanes;
                elem_bytes = 8;
            }
        }
        let pack_head = matches!(dims, [_, _, _, 128])
            && meta.dims[3] == 32
            && elem_bytes == 8
            && numel / 32 <= u32::MAX as usize
            && src_offset.is_multiple_of(2)
            && meta.strides[..3].iter().all(|s| s % 2 == 0)
            && src.device_ptr().is_multiple_of(16)
            && dst.device_ptr().is_multiple_of(16)
            && std::env::var_os("FIRE_CUDA_HEAD128_PACK").as_deref() != Some(std::ffi::OsStr::new("0"));
        let grid = grid_1d_strided(if pack_head { numel / 2 } else { numel }, OP)?;
        let mut src_ptr = src.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut src_off = checked_u64(src_offset, OP, "src_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked bounds; `args` matches
        // `fire_cuda_strided_to_dense_p2` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                if pack_head { "fire_cuda_pack_head128" } else { "fire_cuda_strided_to_dense_p2" },
                CUDA_P2_STRIDED_TO_DENSE_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_cast_strided_p2(
        &self,
        src: &CudaBuffer,
        dst: &mut CudaBuffer,
        src_offset: usize,
        dims: &[usize],
        strides: &[usize],
        is_contig: bool,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_cast_strided_p2";
        self.ensure_pool_p2(src, OP, "src")?;
        self.ensure_pool_p2(dst, OP, "dst")?;
        validate_strided_bounds_u(
            src,
            src_offset,
            dims,
            strides,
            src_dtype.byte_size(),
            OP,
            "src",
        )?;
        let numel = dims.iter().try_fold(1usize, |acc, &d| {
            acc.checked_mul(d)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: numel overflow")))
        })?;
        ensure_buf_cap(
            dst,
            checked_elem_bytes(numel, dst_dtype.byte_size(), OP, "dst")?,
            OP,
            "dst",
        )?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }
        let mut meta = pack_strided1_u(dims, strides, OP)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut src_ptr = src.device_ptr();
        let mut dst_ptr = dst.device_ptr();
        let mut src_off = checked_u64(src_offset, OP, "src_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut contig_i32 = i32::from(is_contig);
        let mut src_dt = cuda_wave13_dtype17_code(src_dtype);
        let mut dst_dt = cuda_wave13_dtype17_code(dst_dtype);
        let mut args = [
            arg_ptr(&mut src_ptr),
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut src_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut contig_i32),
            arg_ptr(&mut src_dt),
            arg_ptr(&mut dst_dt),
        ];
        // SAFETY: Buffers belong to `self.pool` with checked bounds; `args` matches
        // `fire_cuda_cast_strided_p2` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_cast_strided_p2",
                CUDA_P2_CAST_STRIDED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    // ------------------------------------------------------------------------
    // 2. Zero-Fallback Compare, Logical, Predicates, Where, MaskedFill, Arange
    // ------------------------------------------------------------------------

    /// Broadcast elementwise comparison (`0=Eq, 1=Ne, 2=Lt, 3=Le, 4=Gt, 5=Ge`) across all 15
    /// non-complex dtypes (`rank <= 8`), returning `DType::Bool`.
    pub fn run_compare_broadcast_p2(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
        cmp_code: u32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_compare_broadcast_p2";
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid cmp_code {cmp_code} (expected 0..=5)"
            )));
        }
        if a.dtype != b.dtype || a.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: requires matching non-complex dtypes, got {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let a_buf = self.require_cuda_buf_p2(&a, OP, "a")?;
        let b_buf = self.require_cuda_buf_p2(&b, OP, "b")?;
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let b_exp = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        validate_strided_bounds_u(
            a_buf,
            a.offset,
            out_shape.dims(),
            a_exp.as_slice(),
            a.dtype.byte_size(),
            OP,
            "a",
        )?;
        validate_strided_bounds_u(
            b_buf,
            b.offset,
            out_shape.dims(),
            b_exp.as_slice(),
            b.dtype.byte_size(),
            OP,
            "b",
        )?;
        let mut meta = pack_broadcast2_u(out_shape.dims(), a_exp.as_slice(), b_exp.as_slice(), OP)?;
        let out = self.pool.alloc_uninit(numel)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a.offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b.offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut cmp = cmp_code;
        let mut dt17 = cuda_wave13_dtype17_code(a.dtype);
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut cmp),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_compare_broadcast_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_compare_broadcast_p2",
                CUDA_P2_COMPARE_BROADCAST_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    fn run_compare_scalar_resolved(
        &self,
        a: TensorView<'_>,
        cmp_code: u32,
        mode: u32,
        rhs_f64: f64,
        rhs_i64: i64,
        rhs_u64: u64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_compare_scalar_p2";
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid cmp_code {cmp_code} (expected 0..=5)"
            )));
        }
        if a.dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: complex dtype {} unsupported",
                a.dtype
            )));
        }
        let a_buf = self.require_cuda_buf_p2(&a, OP, "a")?;
        let numel = a.shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        validate_strided_bounds_u(
            a_buf,
            a.offset,
            a.shape.dims(),
            a.strides.as_slice(),
            a.dtype.byte_size(),
            OP,
            "a",
        )?;
        // A dense cautious-decay mask needs one linear read per parameter.
        let mut meta = if a.dtype == DType::F32
            && a.shape.rank() == 3
            && a.is_contiguous()
            && super::ops_dispatch_nanochat::fast_stack_indexing()
        {
            pack_strided1_u(&[numel], &[1], OP)?
        } else {
            pack_strided1_u(a.shape.dims(), a.strides.as_slice(), OP)?
        };
        let out = self.pool.alloc_uninit(numel)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut a_ptr = a_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a.offset, OP, "a_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut cmp = cmp_code;
        let mut mode_u = mode;
        let mut f64_v = rhs_f64;
        let mut i64_v = rhs_i64;
        let mut u64_v = rhs_u64;
        let mut dt17 = cuda_wave13_dtype17_code(a.dtype);
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut cmp),
            arg_ptr(&mut mode_u),
            arg_ptr(&mut f64_v),
            arg_ptr(&mut i64_v),
            arg_ptr(&mut u64_v),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_compare_scalar_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_compare_scalar_p2",
                CUDA_P2_COMPARE_SCALAR_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Strided scalar `f64` comparison (`rank <= 8`, all 15 non-complex dtypes) returning `Bool`.
    pub fn run_compare_scalar_f64_p2(
        &self,
        a: TensorView<'_>,
        val: f64,
        cmp_code: u32,
    ) -> FireResult<CudaBuffer> {
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "CudaContext::run_compare_scalar_f64_p2: unsupported cmp_code {cmp_code}"
            )));
        }
        let (eff_cmp, mode, rf, ri, ru) = resolve_scalar_f64_cmp(a.dtype, cmp_code, val);
        self.run_compare_scalar_resolved(a, eff_cmp, mode, rf, ri, ru)
    }

    /// Strided exact `i64` scalar comparison (`rank <= 8`, all 15 non-complex dtypes) returning `Bool`.
    pub fn run_compare_scalar_i64_p2(
        &self,
        a: TensorView<'_>,
        val: i64,
        cmp_code: u32,
    ) -> FireResult<CudaBuffer> {
        if cmp_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "CudaContext::run_compare_scalar_i64_p2: unsupported cmp_code {cmp_code}"
            )));
        }
        let (eff_cmp, mode, rf, ri, ru) = resolve_scalar_i64_cmp(a.dtype, cmp_code, val);
        self.run_compare_scalar_resolved(a, eff_cmp, mode, rf, ri, ru)
    }

    /// Strided `logical_not` (`rank <= 8`, all 17 dtypes) returning `Bool`.
    pub fn run_logical_not_p2(&self, x: TensorView<'_>) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_logical_not_p2";
        let x_buf = self.require_cuda_buf_p2(&x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        validate_strided_bounds_u(
            x_buf,
            x.offset,
            x.shape.dims(),
            x.strides.as_slice(),
            x.dtype.byte_size(),
            OP,
            "x",
        )?;
        let mut meta = pack_strided1_u(x.shape.dims(), x.strides.as_slice(), OP)?;
        let out = self.pool.alloc_uninit(numel)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut dt17 = cuda_wave13_dtype17_code(x.dtype);
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_logical_unary_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_logical_unary_p2",
                CUDA_P2_LOGICAL_UNARY_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Broadcast `logical_and` (`0`), `logical_or` (`1`), `logical_xor` (`2`) across all 17 dtypes
    /// (supports mixed `a.dtype != b.dtype`, `rank <= 8`), returning `Bool`.
    pub fn run_logical_binary_p2(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        out_shape: &Shape,
        op_code: u32,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_logical_binary_p2";
        if op_code > 2 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid op_code {op_code} (expected 0..=2)"
            )));
        }
        let a_buf = self.require_cuda_buf_p2(&a, OP, "a")?;
        let b_buf = self.require_cuda_buf_p2(&b, OP, "b")?;
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let b_exp = b.strides.expand(b.shape, out_shape)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        validate_strided_bounds_u(
            a_buf,
            a.offset,
            out_shape.dims(),
            a_exp.as_slice(),
            a.dtype.byte_size(),
            OP,
            "a",
        )?;
        validate_strided_bounds_u(
            b_buf,
            b.offset,
            out_shape.dims(),
            b_exp.as_slice(),
            b.dtype.byte_size(),
            OP,
            "b",
        )?;
        let mut meta = pack_broadcast2_u(out_shape.dims(), a_exp.as_slice(), b_exp.as_slice(), OP)?;
        let out = self.pool.alloc_uninit(numel)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut a_ptr = a_buf.device_ptr();
        let mut b_ptr = b_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut a_off = checked_u64(a.offset, OP, "a_offset")?;
        let mut b_off = checked_u64(b.offset, OP, "b_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut op_u = op_code;
        let mut a_dt = cuda_wave13_dtype17_code(a.dtype);
        let mut b_dt = cuda_wave13_dtype17_code(b.dtype);
        let mut args = [
            arg_ptr(&mut a_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut a_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut op_u),
            arg_ptr(&mut a_dt),
            arg_ptr(&mut b_dt),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_logical_binary_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_logical_binary_p2",
                CUDA_P2_LOGICAL_BINARY_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// Strided `isnan` (`0`) / `isinf` (`1`) across all 17 dtypes (`rank <= 8`), returning `Bool`.
    pub fn run_float_pred_p2(&self, x: TensorView<'_>, pred_code: u32) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_float_pred_p2";
        if pred_code > 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid pred_code {pred_code} (expected 0=isnan, 1=isinf)"
            )));
        }
        let x_buf = self.require_cuda_buf_p2(&x, OP, "x")?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        validate_strided_bounds_u(
            x_buf,
            x.offset,
            x.shape.dims(),
            x.strides.as_slice(),
            x.dtype.byte_size(),
            OP,
            "x",
        )?;
        let mut meta = pack_strided1_u(x.shape.dims(), x.strides.as_slice(), OP)?;
        let out = self.pool.alloc_uninit(numel)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut pred_u = pred_code;
        let mut dt17 = cuda_wave13_dtype17_code(x.dtype);
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut pred_u),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_float_pred_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_float_pred_p2",
                CUDA_P2_FLOAT_PRED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// 3-way broadcast `where(cond, x, y)` (`rank <= 8`, all 17 dtypes).
    pub fn run_where_broadcast_p2(
        &self,
        cond: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_where_broadcast_p2";
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cond must be Bool, got {}",
                cond.dtype
            )));
        }
        if x.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: x ({}) and y ({}) dtype mismatch",
                x.dtype, y.dtype
            )));
        }
        let c_buf = self.require_cuda_buf_p2(&cond, OP, "cond")?;
        let x_buf = self.require_cuda_buf_p2(&x, OP, "x")?;
        let y_buf = self.require_cuda_buf_p2(&y, OP, "y")?;
        let c_exp = cond.strides.expand(cond.shape, out_shape)?;
        let x_exp = x.strides.expand(x.shape, out_shape)?;
        let y_exp = y.strides.expand(y.shape, out_shape)?;
        let elem_bytes = x.dtype.byte_size();
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return self.pool.alloc_zeroed(0);
        }
        validate_strided_bounds_u(
            c_buf,
            cond.offset,
            out_shape.dims(),
            c_exp.as_slice(),
            1,
            OP,
            "cond",
        )?;
        validate_strided_bounds_u(
            x_buf,
            x.offset,
            out_shape.dims(),
            x_exp.as_slice(),
            elem_bytes,
            OP,
            "x",
        )?;
        validate_strided_bounds_u(
            y_buf,
            y.offset,
            out_shape.dims(),
            y_exp.as_slice(),
            elem_bytes,
            OP,
            "y",
        )?;
        let mut meta = pack_broadcast3_u(
            out_shape.dims(),
            c_exp.as_slice(),
            x_exp.as_slice(),
            y_exp.as_slice(),
            OP,
        )?;
        let out_bytes = checked_elem_bytes(numel, elem_bytes, OP, "out")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut c_ptr = c_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut y_ptr = y_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut c_off = checked_u64(cond.offset, OP, "c_offset")?;
        let mut x_off = checked_u64(x.offset, OP, "x_offset")?;
        let mut y_off = checked_u64(y.offset, OP, "y_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut args = [
            arg_ptr(&mut c_ptr),
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut y_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut c_off),
            arg_ptr(&mut x_off),
            arg_ptr(&mut y_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut eb_u32),
        ];
        // SAFETY: Validated pool buffers and bounds; `args` matches `fire_cuda_where_broadcast_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_where_broadcast_p2",
                CUDA_P2_WHERE_BROADCAST_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    /// In-place strided `masked_fill_(mask, pattern)` (`rank <= 8`, all 17 dtypes, alias-safe).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_masked_fill_strided_p2(
        &self,
        dst: &mut CudaBuffer,
        dst_shape: &Shape,
        dst_strides: &Strides,
        dst_offset: usize,
        elem_bytes: usize,
        mask: TensorView<'_>,
        pattern: [u8; 16],
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_masked_fill_strided_p2";
        self.ensure_pool_p2(dst, OP, "dst")?;
        if mask.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: mask must be Bool, got {}",
                mask.dtype
            )));
        }
        if !matches!(elem_bytes, 1 | 2 | 4 | 8 | 16) {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: invalid elem_bytes {elem_bytes}"
            )));
        }
        let m_buf = self.require_cuda_buf_p2(&mask, OP, "mask")?;
        let m_exp = mask.strides.expand(mask.shape, dst_shape)?;
        let numel = dst_shape.checked_numel()?;
        validate_strided_bounds_u(
            dst,
            dst_offset,
            dst_shape.dims(),
            dst_strides.as_slice(),
            elem_bytes,
            OP,
            "dst",
        )?;
        validate_strided_bounds_u(
            m_buf,
            mask.offset,
            dst_shape.dims(),
            m_exp.as_slice(),
            1,
            OP,
            "mask",
        )?;
        if numel == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        // Guard against aliasing if `dst` and `mask` share the same backing VRAM slab.
        let (m_ref, m_off_sz, m_st_vec) = if dst.device_ptr() == m_buf.device_ptr() {
            let expanded = TensorView {
                buf: mask.buf,
                shape: dst_shape,
                strides: &m_exp,
                offset: mask.offset,
                dtype: DType::Bool,
            };
            let owned = self.run_contiguous_copy(expanded)?;
            let contig = Strides::contiguous(dst_shape);
            (
                CudaBufRefP2::Owned(owned),
                0usize,
                contig.as_slice().to_vec(),
            )
        } else {
            (
                CudaBufRefP2::Borrowed(m_buf),
                mask.offset,
                m_exp.as_slice().to_vec(),
            )
        };

        let mut meta = pack_broadcast2_u(dst_shape.dims(), dst_strides.as_slice(), &m_st_vec, OP)?;
        let grid = grid_1d_strided(numel, OP)?;
        let mut dst_ptr = dst.device_ptr();
        let mut mask_ptr = m_ref.device_ptr();
        let mut dst_off = checked_u64(dst_offset, OP, "dst_offset")?;
        let mut mask_off = checked_u64(m_off_sz, OP, "mask_offset")?;
        let mut n_u64 = checked_u64(numel, OP, "n")?;
        let mut eb_u32 = checked_u32(elem_bytes, OP, "elem_bytes")?;
        let mut pat_lo = u64::from_le_bytes([
            pattern[0], pattern[1], pattern[2], pattern[3], pattern[4], pattern[5], pattern[6],
            pattern[7],
        ]);
        let mut pat_hi = u64::from_le_bytes([
            pattern[8],
            pattern[9],
            pattern[10],
            pattern[11],
            pattern[12],
            pattern[13],
            pattern[14],
            pattern[15],
        ]);
        let mut args = [
            arg_ptr(&mut dst_ptr),
            arg_ptr(&mut mask_ptr),
            arg_ptr(&mut dst_off),
            arg_ptr(&mut mask_off),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut meta),
            arg_ptr(&mut eb_u32),
            arg_ptr(&mut pat_lo),
            arg_ptr(&mut pat_hi),
        ];
        // SAFETY: Validated non-aliasing pool buffers; `args` matches `fire_cuda_masked_fill_strided_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_masked_fill_strided_p2",
                CUDA_P2_MASKED_FILL_STRIDED_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    /// On-device `arange` across float and integer dtypes (zero host upload).
    #[allow(clippy::too_many_arguments)]
    pub fn run_arange_p2(
        &self,
        n: usize,
        start_f64: f64,
        step_f64: f64,
        start_i64: i64,
        step_i64: i64,
        is_int_mode: bool,
        dtype: DType,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_arange_p2";
        if dtype.is_complex() {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: complex dtype {dtype} unsupported"
            )));
        }
        let out_bytes = checked_elem_bytes(n, dtype.byte_size(), OP, "out")?;
        if n == 0 {
            return self.pool.alloc_zeroed(0);
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let grid = grid_1d_strided(n, OP)?;
        let mut out_ptr = out.device_ptr();
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut sf64 = start_f64;
        let mut stf64 = step_f64;
        let mut si64 = start_i64;
        let mut sti64 = step_i64;
        let mut int_mode = i32::from(is_int_mode);
        let mut dt17 = cuda_wave13_dtype17_code(dtype);
        let mut args = [
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut sf64),
            arg_ptr(&mut stf64),
            arg_ptr(&mut si64),
            arg_ptr(&mut sti64),
            arg_ptr(&mut int_mode),
            arg_ptr(&mut dt17),
        ];
        // SAFETY: Validated pool buffer; `args` matches `fire_cuda_arange_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_arange_p2",
                CUDA_P2_ARANGE_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(out)
    }

    // ------------------------------------------------------------------------
    // 3. Parallel Warp-Shuffle Block & Two-Stage Multi-Block Axis Reductions
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn launch_reduce_axis_parallel_p2(
        &self,
        x: &CudaBuffer,
        out: &mut CudaBuffer,
        x_offset: usize,
        outer: usize,
        axis: usize,
        inner: usize,
        op: CudaReduceOp,
        dtype: DType,
    ) -> FireResult<PtxCacheHit> {
        const OP: &str = "CudaContext::launch_reduce_axis_parallel_p2";
        let mut dtype_code = cuda_float_dtype_code(dtype)?;
        let total_slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: outer*inner overflow")))?;
        if total_slices == 0 || axis == 0 {
            return Ok(PtxCacheHit::Memory);
        }

        // Matches fire_cuda_reduce_sum_squares_strided_p2.
        const TILE_COLS: usize = 8;
        // Keep one block per slice for small output grids where tiling would limit parallelism.
        if op == CudaReduceOp::SumSquares
            && dtype == DType::F32
            && inner >= TILE_COLS
            && total_slices >= BLOCK_1D as usize
        {
            let tiles_per_outer = inner.div_ceil(TILE_COLS);
            // At most as many tiles as the already-checked number of output slices.
            let total_tiles = outer * tiles_per_outer;
            let grid = [
                checked_u32(total_tiles.min(MAX_GRID_X), OP, "grid_x")?,
                1,
                1,
            ];
            let mut x_ptr = x.device_ptr();
            let mut out_ptr = out.device_ptr();
            let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
            let mut axis = checked_u64(axis, OP, "axis")?;
            let mut inner = checked_u64(inner, OP, "inner")?;
            let mut tiles_per_outer = checked_u64(tiles_per_outer, OP, "tiles_per_outer")?;
            let mut total_tiles = checked_u64(total_tiles, OP, "total_tiles")?;
            let mut args = [
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut x_off),
                arg_ptr(&mut axis),
                arg_ptr(&mut inner),
                arg_ptr(&mut tiles_per_outer),
                arg_ptr(&mut total_tiles),
            ];
            // SAFETY: The caller validated the input range, output capacity and buffer ownership.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_reduce_sum_squares_strided_p2",
                    CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC,
                    &[],
                    grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )
            };
        }

        // Two-stage multi-block reduction for large contiguous reductions (`inner == 1`).
        if inner == 1 && axis >= 4096 && total_slices <= 128 {
            let chunks = (axis / 256).clamp(2, 256);
            let partial_elems = total_slices.checked_mul(chunks).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: partial_elems overflow"))
            })?;
            let partials =
                self.pool
                    .alloc_uninit(checked_elem_bytes(partial_elems, 4, OP, "partials")?)?;
            let mut x_ptr = x.device_ptr();
            let mut p_ptr = partials.device_ptr();
            let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
            let mut slices_u64 = checked_u64(total_slices, OP, "slices")?;
            let mut axis_u64 = checked_u64(axis, OP, "axis")?;
            let mut chunks_u32 = checked_u32(chunks, OP, "chunks")?;
            let mut s1_op = if op == CudaReduceOp::Mean {
                CudaReduceOp::Sum.code()
            } else {
                op.code()
            };
            let mut s1_args = [
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut p_ptr),
                arg_ptr(&mut x_off),
                arg_ptr(&mut slices_u64),
                arg_ptr(&mut axis_u64),
                arg_ptr(&mut chunks_u32),
                arg_ptr(&mut s1_op),
                arg_ptr(&mut dtype_code),
            ];
            let s1_grid = [chunks_u32, checked_u32(total_slices, OP, "grid_y")?, 1];
            // SAFETY: Buffers validated by caller `launch_reduce_axis`; `partials` has `slices*chunks` f32s.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_reduce_stage1_p2",
                    CUDA_P2_REDUCE_STAGE1_SRC,
                    &[],
                    s1_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut s1_args,
                )?;
            }

            let mut out_ptr = out.device_ptr();
            let mut zero_off = 0u64;
            let mut s2_outer = slices_u64;
            let mut s2_axis = checked_u64(chunks, OP, "chunks")?;
            let mut s2_inner = 1u64;
            let mut div_count = axis_u64;
            let mut s2_op = if op == CudaReduceOp::SumSquares {
                CudaReduceOp::Sum.code()
            } else {
                op.code()
            };
            let mut in_f32_dt = 0i32;
            let mut out_dt = dtype_code;
            let mut s2_args = [
                arg_ptr(&mut p_ptr),
                arg_ptr(&mut out_ptr),
                arg_ptr(&mut zero_off),
                arg_ptr(&mut s2_outer),
                arg_ptr(&mut s2_axis),
                arg_ptr(&mut s2_inner),
                arg_ptr(&mut div_count),
                arg_ptr(&mut s2_op),
                arg_ptr(&mut in_f32_dt),
                arg_ptr(&mut out_dt),
            ];
            let s2_grid = [checked_u32(total_slices, OP, "grid_x")?, 1, 1];
            // SAFETY: Stage-2 reduces `partials [slices, chunks]` F32 -> `out [slices]` in `dtype`.
            return unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_reduce_axis_block_p2",
                    CUDA_P2_REDUCE_BLOCK_SRC,
                    &[],
                    s2_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut s2_args,
                )
            };
        }

        // Single-stage 256-thread block-per-slice warp-shuffle reduction.
        let grid = [
            checked_u32(total_slices.min(MAX_GRID_X), OP, "grid_x")?,
            1,
            1,
        ];
        let mut x_ptr = x.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_offset, OP, "x_offset")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis, OP, "axis")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut div_count = axis_u64;
        let mut op_code = op.code();
        let mut in_dt = dtype_code;
        let mut out_dt = dtype_code;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut div_count),
            arg_ptr(&mut op_code),
            arg_ptr(&mut in_dt),
            arg_ptr(&mut out_dt),
        ];
        // SAFETY: Buffers validated by caller `launch_reduce_axis`; `args` matches `fire_cuda_reduce_axis_block_p2`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_reduce_axis_block_p2",
                CUDA_P2_REDUCE_BLOCK_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )
        }
    }

    // ------------------------------------------------------------------------
    // 4. Shared-Memory Tiled FlashAttention-2 Forward & Atomic-Free Backward
    // ------------------------------------------------------------------------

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

    // ------------------------------------------------------------------------
    // 5. Wave 3 (`P3`) cuBLAS Tensor-Core Attention, Half2 Embedding Bwd, & Async CE Bwd
    // ------------------------------------------------------------------------

    /// Runs `cuBLAS`-backed (`cublasSgemmStridedBatched` / `cublasGemmStridedBatchedEx` Tensor
    /// Cores) attention forward with a single-pass warp-shuffle masked softmax kernel across
    /// `F32`/`F16`/`BF16`, zero-copy GQA batch grouping, any `head_dim >= 1`, and zero extra
    /// saved autograd buffers (returns `(out, lse)` only).
    ///
    /// For `DType::F16`, `Q @ K^T` writes `F32` scores via mixed-precision Tensor-Core `cuBLAS`
    /// (`CUDA_R_16F -> CUDA_R_32F`) before softmax casts `P` back to `F16` so scores `> 65504`
    /// never overflow or get silently masked. Masked positions in `S` are isolated before softmax;
    /// as with PyTorch `math` SDPA, dense `cuBLAS` GEMMs (`P @ V`) follow IEEE-754 `0.0 * Inf = NaN`
    /// if masked `V` elements themselves are non-finite.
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
        let batch_count = batch
            .checked_mul(num_kv_heads)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: batch_count overflow")))?;
        let m_grp = gqa_ratio
            .checked_mul(seq_q)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m_grp overflow")))?;
        let tile = attention_query_tile(q.dtype, gqa_ratio, seq_q, seq_k, score_mod_code);
        let scores_numel = batch_count
            .checked_mul(gqa_ratio * tile)
            .and_then(|n| n.checked_mul(seq_k))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: scores numel overflow")))?;
        let q_stride = i64::try_from(
            m_grp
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

        let use_f32_scores = q.dtype == DType::F16;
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

        // Start at the last query block so the first GEMMs cover every key.
        // Earlier causal blocks need only the prefix ending at their last query.
        for start in (0..seq_q).step_by(tile).rev() {
            let q_rows = tile.min(seq_q - start);
            let m_grp = gqa_ratio * q_rows;
            // A general bias (7) can expose future keys, including on the first tile.
            let seq_k = if tile < seq_q && matches!(score_mod_code, 1 | 2) {
                start + q_rows
            } else {
                seq_k
            };
            let s_stride = i64::try_from(m_grp * seq_k)
                .map_err(|_| FireError::InvalidArgument(format!("{OP}: score stride overflow")))?;
            let q_base = start * head_dim;
            // 1. S = scale * (Q_grp @ K^T) via cuBLAS StridedBatched (F16 inputs -> F32 scores)
            self.cublas_gemm_row_major_mixed_c(
                q_ref.as_buf(),
                k_ref.as_buf(),
                &mut s_buf,
                CublasGemmParams {
                    batch_count,
                    m: m_grp,
                    n: seq_k,
                    k: head_dim,
                    a_offset: q_off_sz + q_base,
                    b_offset: k_off_sz,
                    c_offset: 0,
                    trans_a: false,
                    trans_b: true,
                    lda: head_dim,
                    ldb: head_dim,
                    ldc: seq_k,
                    stride_a: q_stride,
                    stride_b: k_stride,
                    stride_c: s_stride,
                    alpha: scale,
                    beta: 0.0,
                    dtype: q.dtype,
                },
                scores_dtype,
            )?;

            // 2. Single-pass masked softmax: S (F32 for F16, else q.dtype) -> P (q.dtype) + F32 LSE
            let mut s_ptr = s_buf.device_ptr();
            let mut p_ptr = p_buf_opt.as_ref().map_or(s_ptr, CudaBuffer::device_ptr);
            let (mut bias_ptr, bias_off_sz, mut bias_dt, bias_st) = match &bias_info {
                Some((r, off, dt, st)) => (r.device_ptr(), *off, *dt, *st),
                None => (0u64, 0usize, 0i32, [0u64; 4]),
            };
            let mut lse_ptr = lse.device_ptr();
            let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
            let mut batch_u32 = checked_u32(batch, OP, "batch")?;
            let mut nh_u32 = checked_u32(num_heads, OP, "num_heads")?;
            let mut sq_u32 = checked_u32(q_rows, OP, "q_rows")?;
            let mut start_u32 = checked_u32(start, OP, "query_start")?;
            let mut full_u32 = checked_u32(seq_q, OP, "seq_q")?;
            let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
            let mut sm_u32 = score_mod_code;
            let mut win_u32 = checked_u32(window_size, OP, "window_size")?;
            let mut bb_st = bias_st[0];
            let mut bh_st = bias_st[1];
            let mut bq_st = bias_st[2];
            let mut bk_st = bias_st[3];

            let grid = [
                checked_u32((batch_count * m_grp).clamp(1, MAX_GRID_X), OP, "grid_x")?,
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
            ];
            // The specialized kernel processes exactly one complete row per CTA.
            let fast512 = use_f32_scores && seq_q == 512 && seq_k == 512
                && q_rows == 512 && head_dim == 128 && gqa_ratio == 1
                && batch_count * m_grp <= MAX_GRID_X
                && std::env::var_os("FIRE_CUDA_SOFTMAX512").as_deref() != Some(std::ffi::OsStr::new("0"));
            // SAFETY: Both entry points use the same pointer and scalar ABI.
            unsafe {
                self.launch_cached_kernel(
                    if fast512 { "fire_cuda_attn_softmax512" } else { "fire_cuda_attn_softmax_fwd_p3" },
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
                    batch_count,
                    m: m_grp,
                    n: head_dim,
                    k: seq_k,
                    a_offset: 0,
                    b_offset: v_off_sz,
                    c_offset: q_base,
                    trans_a: false,
                    trans_b: false,
                    lda: seq_k,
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
        Ok((out, lse))
    }

    /// Runs `cuBLAS`-backed attention backward (`!need_dbias`) recomputing `S = scale * (Q @ K^T)`
    /// from saved `(O, LSE)` via 5 `StridedBatched` cuBLAS GEMMs + 1 fused single-pass softmax-bwd
    /// kernel (`dO·O` delta + `P` and unscaled `dS`, with `scale` folded into `cuBLAS` `alpha`).
    ///
    /// For `DType::F16`, `S`, `dP`, and `dS` stay in `F32` (mixed-precision Tensor-Core `Q@K^T`
    /// and `dO@V^T`, Tensor-Core `P^T@dO`, and `F32` `dS@K`/`dS^T@Q`) so small gradients never
    /// underflow to zero in `F16` and large scores never overflow. As with PyTorch `math` SDPA,
    /// dense `cuBLAS` GEMMs follow IEEE-754 `0.0 * Inf = NaN` if masked `K`/`V` inputs are non-finite.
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
        let batch_count = batch
            .checked_mul(num_kv_heads)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: batch_count overflow")))?;
        // Keep the packed dS workspace bounded. Longer sequences and large
        // batches retain the linear-memory atomic dQ reduction.
        if q.dtype == DType::F16
            && gqa_ratio == 1
            && head_dim == 128
            && seq_q == seq_k
            && seq_q.is_multiple_of(32)
            && seq_q <= 32768
            && batch_count <= 65535
            && matches!(score_mod_code, 0 | 1 | 2 | 7)
            && self.handle.driver.is_live_library()
            && self
                .device_name()
                .split_whitespace()
                .any(|word| word == "T4")
            && std::env::var_os("FIRE_CUDA_TC_ATTN_BWD").as_deref()
                == Some(std::ffi::OsStr::new("1"))
        {
            let mut dq = self.pool.alloc_uninit(q_bytes)?;
            let n = q.shape.checked_numel()?;
            let tile_bytes = total_rows
                .checked_mul(seq_k)
                .and_then(|n| n.checked_mul(4))
                .filter(|&bytes| seq_q <= 512 && bytes <= 32 * 1024 * 1024);
            let workspace = match tile_bytes {
                Some(bytes) => self.pool.alloc_uninit(bytes)?,
                None => self
                    .pool
                    .alloc_zeroed(checked_elem_bytes(n, 4, OP, "dq_sum")?)?,
            };
            let reuse = tile_bytes.is_some()
                && std::env::var_os("FIRE_CUDA_ATTN_REUSE").as_deref()
                    != Some(std::ffi::OsStr::new("0"));
            let options: &[&str] = if reuse {
                &[
                    "--gpu-architecture=compute_75",
                    "-DFIRE_DQ_TILES=1",
                    "-DFIRE_ATTN_REUSE=1",
                ]
            } else if tile_bytes.is_some() {
                &["--gpu-architecture=compute_75", "-DFIRE_DQ_TILES=1"]
            } else {
                &["--gpu-architecture=compute_75"]
            };
            let dk = self.pool.alloc_uninit(k_bytes)?;
            let dv = self.pool.alloc_uninit(v_bytes)?;
            // Offsets are in elements. The six views and bias have already
            // passed the same bounds checks as the GEMM path.
            let address = |buf: &CudaBufRefP2<'_>, offset: usize, size: usize| -> FireResult<u64> {
                let delta = checked_elem_bytes(offset, size, OP, "offset")?;
                buf.device_ptr()
                    .checked_add(checked_u64(delta, OP, "offset")?)
                    .ok_or_else(|| FireError::InvalidArgument("attention pointer overflow".into()))
            };
            let mut qp = address(&q_ref, q_off_sz, 2)?;
            let mut kp = address(&k_ref, k_off_sz, 2)?;
            let mut vp = address(&v_ref, v_off_sz, 2)?;
            let mut gp = address(&go_ref, go_off_sz, 2)?;
            let mut op = address(&o_ref, o_off_sz, 2)?;
            if reuse {
                // dQ is written by a separate kernel after all dK/dV blocks
                // finish. Its aligned 128 halfs per row temporarily hold one
                // f32 delta per row without increasing the workspace.
                let mut delta = dq.device_ptr();
                let mut delta_args = [arg_ptr(&mut gp), arg_ptr(&mut op), arg_ptr(&mut delta)];
                // SAFETY: T is divisible by 32. Each CTA covers 32 complete
                // rows of the two contiguous BHTD views on the same stream.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_attention_sm75_delta",
                        super::kernels_p2::CUDA_SM75_ATTN_BWD_SRC,
                        options,
                        [checked_u32(total_rows / 32, OP, "delta tiles")?, 1, 1],
                        [256, 1, 1],
                        0,
                        &mut delta_args,
                    )?;
                }
                op = delta;
            }
            let mut lp = address(&lse_ref, lse_off_sz, 4)?;
            let (mut bp, mut dt, [mut sb, mut sh, mut sq, mut sk]) = match &bias_info {
                Some((buf, off, dt, st)) => {
                    (address(buf, *off, if *dt == 0 { 4 } else { 2 })?, *dt, *st)
                }
                None => (0u64, 0i32, [0u64; 4]),
            };
            let mut dqp = workspace.device_ptr();
            let mut dkp = dk.device_ptr();
            let mut dvp = dv.device_ptr();
            let mut heads = num_heads as u32;
            let mut length = seq_q as i32;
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
            ];
            // SAFETY: one CTA per complete tile and head with disjoint
            // dK/dV writes and either unique dS tiles or atomic dQ updates. The 20 arguments match the SM75 CUDA ABI.
            unsafe {
                self.launch_cached_kernel(
                    "fire_attention_sm75_bwd",
                    super::kernels_p2::CUDA_SM75_ATTN_BWD_SRC,
                    options,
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
                ];
                // SAFETY: the same stream produced each unmasked tile in workspace.
                // Each CTA writes 32 distinct dQ rows. The seven arguments match the CUDA ABI.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_attention_sm75_dq",
                        super::kernels_p2::CUDA_SM75_ATTN_BWD_SRC,
                        options,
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
                    DType::F16,
                )?;
            }
            return Ok((dq, dk, dv));
        }
        let m_grp = gqa_ratio
            .checked_mul(seq_q)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m_grp overflow")))?;
        let tile = attention_query_tile(q.dtype, gqa_ratio, seq_q, seq_k, score_mod_code);
        let scores_numel = batch_count
            .checked_mul(gqa_ratio * tile)
            .and_then(|n| n.checked_mul(seq_k))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: scores numel overflow")))?;
        let use_f32_scores = q.dtype == DType::F16;
        let scores_dtype = if use_f32_scores { DType::F32 } else { q.dtype };
        let mut scores_dtype_code = cuda_nanochat_float_dtype_code(scores_dtype)?;
        let scores_bytes =
            checked_elem_bytes(scores_numel, scores_dtype.byte_size(), OP, "scores")?;
        let q_stride = i64::try_from(
            m_grp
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

        let mut s_buf = self.pool.alloc_uninit(scores_bytes)?;
        let mut dp_buf = self.pool.alloc_uninit(scores_bytes)?;
        // Reinterpret each dP row in place after the softmax adjoint reads it.
        // cuBLAS pitches are in P elements, so FP16 rows have twice the pitch.
        let pitch = scores_dtype.byte_size() / eb;
        let tiled = tile < seq_q;
        let q_numel = q.shape.checked_numel()?;
        let k_numel = k.shape.checked_numel()?;
        // Keep dS and reductions in FP32 for FP16 inputs, including across blocks.
        let fuse_qk = use_f32_scores
            && !tiled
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
                self.cast_buffer_slice_on_device(buf, off, n, DType::F16, DType::F32)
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
        // For a single FP16 block the cast of K can be overwritten after dQ.
        let mut dk = if use_f32_scores && !tiled {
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

        // Start at the last query block so the first GEMMs cover every key.
        // Earlier causal blocks need only the prefix ending at their last query.
        for start in (0..seq_q).step_by(tile).rev() {
            let q_rows = tile.min(seq_q - start);
            let m_grp = gqa_ratio * q_rows;
            let seq_k = if tiled && matches!(score_mod_code, 1 | 2) {
                start + q_rows
            } else {
                seq_k
            };
            let s_stride = i64::try_from(m_grp * seq_k)
                .map_err(|_| FireError::InvalidArgument(format!("{OP}: score stride overflow")))?;
            let q_base = start * head_dim;
            let beta = if start + q_rows == seq_q { 0.0 } else { 1.0 };
            let p_lda = seq_k
                .checked_mul(pitch)
                .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: P row pitch overflow")))?;
            let p_stride = s_stride.checked_mul(pitch as i64).ok_or_else(|| {
                FireError::InvalidArgument(format!("{OP}: P batch pitch overflow"))
            })?;

            // 1. S = scale * (Q_grp @ K^T) (F16 inputs -> F32 scores)
            self.cublas_gemm_row_major_mixed_c(
                q_ref.as_buf(),
                k_ref.as_buf(),
                &mut s_buf,
                CublasGemmParams {
                    batch_count,
                    m: m_grp,
                    n: seq_k,
                    k: head_dim,
                    a_offset: q_off_sz + q_base,
                    b_offset: k_off_sz,
                    c_offset: 0,
                    trans_a: false,
                    trans_b: true,
                    lda: head_dim,
                    ldb: head_dim,
                    ldc: seq_k,
                    stride_a: q_stride,
                    stride_b: k_stride,
                    stride_c: s_stride,
                    alpha: scale,
                    beta: 0.0,
                    dtype: q.dtype,
                },
                scores_dtype,
            )?;

            // 2. dP = dO_grp @ V^T (F16 inputs -> F32 dP)
            self.cublas_gemm_row_major_mixed_c(
                go_ref.as_buf(),
                v_ref.as_buf(),
                &mut dp_buf,
                CublasGemmParams {
                    batch_count,
                    m: m_grp,
                    n: seq_k,
                    k: head_dim,
                    a_offset: go_off_sz + q_base,
                    b_offset: v_off_sz,
                    c_offset: 0,
                    trans_a: false,
                    trans_b: true,
                    lda: head_dim,
                    ldb: head_dim,
                    ldc: seq_k,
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
            let (mut bias_ptr, bias_off_sz, mut bias_dt, bias_st) = match &bias_info {
                Some((r, off, dt, st)) => (r.device_ptr(), *off, *dt, *st),
                None => (0u64, 0usize, 0i32, [0u64; 4]),
            };
            let mut s_ptr = s_buf.device_ptr();
            let mut dp_ptr = dp_buf.device_ptr();
            let mut p_ptr = dp_ptr;
            let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
            let mut o_off = checked_u64(o_off_sz, OP, "o_off")?;
            let mut lse_off = checked_u64(lse_off_sz, OP, "lse_off")?;
            let mut bias_off = checked_u64(bias_off_sz, OP, "bias_off")?;
            let mut batch_u32 = checked_u32(batch, OP, "batch")?;
            let mut nh_u32 = checked_u32(num_heads, OP, "num_heads")?;
            let mut sq_u32 = checked_u32(q_rows, OP, "q_rows")?;
            let mut start_u32 = checked_u32(start, OP, "query_start")?;
            let mut full_u32 = checked_u32(seq_q, OP, "seq_q")?;
            let mut sk_u32 = checked_u32(seq_k, OP, "seq_k")?;
            let mut hd_u32 = checked_u32(head_dim, OP, "head_dim")?;
            let mut sm_u32 = score_mod_code;
            let mut win_u32 = checked_u32(window_size, OP, "window_size")?;
            let mut bb_st = bias_st[0];
            let mut bh_st = bias_st[1];
            let mut bq_st = bias_st[2];
            let mut bk_st = bias_st[3];

            let grid = [
                checked_u32((batch_count * m_grp).clamp(1, MAX_GRID_X), OP, "grid_x")?,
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
            let mut q_src_off = checked_u64(q_off_sz, OP, "q_src_off")?;
            let mut k_src_off = checked_u64(k_off_sz, OP, "k_src_off")?;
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
                    batch_count,
                    m: seq_k,
                    n: head_dim,
                    k: m_grp,
                    a_offset: 0,
                    b_offset: go_off_sz + q_base,
                    c_offset: 0,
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
                    batch_count,
                    m: m_grp,
                    n: head_dim,
                    k: seq_k,
                    a_offset: 0,
                    b_offset: k_off,
                    c_offset: q_base,
                    trans_a: false,
                    trans_b: false,
                    lda: seq_k,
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
                _ => unreachable!("only a single FP16 block reuses cast K"),
            });
            self.cublas_gemm_row_major(
                &s_buf,
                q_mat.as_buf(),
                dk_buf,
                CublasGemmParams {
                    batch_count,
                    m: seq_k,
                    n: head_dim,
                    k: m_grp,
                    a_offset: 0,
                    b_offset: q_off + q_base,
                    c_offset: 0,
                    trans_a: true,
                    trans_b: false,
                    lda: seq_k,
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
        drop((s_buf, dp_buf, q_mat, k_mat));
        let mut dk = dk.expect("non-empty attention has at least one block");
        if use_f32_scores {
            let half = |buf: &CudaBuffer, n| {
                self.cast_buffer_slice_on_device(buf, 0, n, DType::F32, DType::F16)
            };
            dq = half(&dq, q_numel)?;
            dk = half(&dk, k_numel)?;
            if tiled {
                dv = half(&dv, k_numel)?;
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

// ============================================================================
// Mock CUDA Runtime Evaluator (`try_eval_mock_p2_kernel`)
// ============================================================================

/// # Safety
/// `params` must point to an array of at least `index + 1` valid argument pointers matching `T`.
unsafe fn read_arg<T: Copy>(params: *mut *mut c_void, index: usize) -> Option<T> {
    if params.is_null() {
        return None;
    }
    // SAFETY: Caller guarantees `params` has at least `index + 1` slots.
    let slot = unsafe { *params.add(index) };
    if slot.is_null() {
        return None;
    }
    // SAFETY: `slot` is non-null and points to an initialized value of type `T`.
    Some(unsafe { ptr::read_unaligned(slot.cast::<T>()) })
}

#[inline]
fn p2_load_f32(buf: &[u8], idx: usize, dt: i32) -> f32 {
    match dt {
        0 => {
            let s = idx * 4;
            buf.get(s..s + 4)
                .map_or(0.0, |b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        1 => {
            let s = idx * 2;
            buf.get(s..s + 2).map_or(0.0, |b| {
                DType::f16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            })
        }
        2 => {
            let s = idx * 2;
            buf.get(s..s + 2).map_or(0.0, |b| {
                DType::bf16_bits_to_f32(u16::from_le_bytes([b[0], b[1]]))
            })
        }
        3 => buf
            .get(idx)
            .map_or(0.0, |&b| DType::f8e4m3fn_bits_to_f32(b)),
        4 => buf.get(idx).map_or(0.0, |&b| DType::f8e5m2_bits_to_f32(b)),
        _ => 0.0,
    }
}

#[inline]
fn p2_store_f32(buf: &mut [u8], idx: usize, dt: i32, v: f32) {
    match dt {
        0 => {
            let s = idx * 4;
            if let Some(d) = buf.get_mut(s..s + 4) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        1 => {
            let s = idx * 2;
            if let Some(d) = buf.get_mut(s..s + 2) {
                d.copy_from_slice(&DType::f32_to_f16_bits(v).to_le_bytes());
            }
        }
        2 => {
            let s = idx * 2;
            if let Some(d) = buf.get_mut(s..s + 2) {
                d.copy_from_slice(&DType::f32_to_bf16_bits(v).to_le_bytes());
            }
        }
        3 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = DType::f32_to_f8e4m3fn_bits(v);
            }
        }
        4 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = DType::f32_to_f8e5m2_bits(v);
            }
        }
        _ => {}
    }
}

#[inline]
fn dt17_elem_bytes(dt: i32) -> usize {
    match dt {
        0 | 3 | 15 => 4,
        1 | 2 | 13 | 14 => 2,
        4 | 5 | 6 | 9 | 10 => 1,
        7 | 8 | 11 | 16 => 8,
        12 => 16,
        _ => 4,
    }
}

#[inline]
fn dt17_is_float(dt: i32) -> bool {
    matches!(dt, 0 | 1 | 2 | 8 | 9 | 10)
}

#[inline]
fn dt17_is_complex(dt: i32) -> bool {
    matches!(dt, 11 | 12)
}

#[inline]
fn dt17_is_unsigned(dt: i32) -> bool {
    matches!(dt, 5 | 14 | 15 | 16)
}

fn dt17_load_real_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
    match dt {
        0 => f64::from(p2_load_f32(buf, idx, 0)),
        1 => f64::from(p2_load_f32(buf, idx, 1)),
        2 => f64::from(p2_load_f32(buf, idx, 2)),
        3 => buf.get(idx * 4..idx * 4 + 4).map_or(0.0, |b| {
            f64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        4 => buf.get(idx).map_or(0.0, |&b| f64::from(b as i8)),
        5 => buf.get(idx).map_or(0.0, |&b| f64::from(b)),
        6 => {
            if buf.get(idx).copied().unwrap_or(0) != 0 {
                1.0
            } else {
                0.0
            }
        }
        7 => buf.get(idx * 8..idx * 8 + 8).map_or(0.0, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
        }),
        8 => buf.get(idx * 8..idx * 8 + 8).map_or(0.0, |b| {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        9 => buf
            .get(idx)
            .map_or(0.0, |&b| f64::from(DType::f8e4m3fn_bits_to_f32(b))),
        10 => buf
            .get(idx)
            .map_or(0.0, |&b| f64::from(DType::f8e5m2_bits_to_f32(b))),
        11 => f64::from(p2_load_f32(buf, idx * 2, 0)),
        12 => buf.get(idx * 16..idx * 16 + 8).map_or(0.0, |b| {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        13 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0.0, |b| f64::from(i16::from_le_bytes([b[0], b[1]]))),
        14 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0.0, |b| f64::from(u16::from_le_bytes([b[0], b[1]]))),
        15 => buf.get(idx * 4..idx * 4 + 4).map_or(0.0, |b| {
            f64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        16 => buf.get(idx * 8..idx * 8 + 8).map_or(0.0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f64
        }),
        _ => 0.0,
    }
}

fn dt17_load_imag_f64(buf: &[u8], idx: usize, dt: i32) -> f64 {
    match dt {
        11 => f64::from(p2_load_f32(buf, idx * 2 + 1, 0)),
        12 => buf.get(idx * 16 + 8..idx * 16 + 16).map_or(0.0, |b| {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        _ => 0.0,
    }
}

fn dt17_load_i64(buf: &[u8], idx: usize, dt: i32) -> i64 {
    match dt {
        3 => buf.get(idx * 4..idx * 4 + 4).map_or(0, |b| {
            i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        4 => buf.get(idx).map_or(0, |&b| i64::from(b as i8)),
        5 => buf.get(idx).map_or(0, |&b| i64::from(b)),
        6 => i64::from(buf.get(idx).copied().unwrap_or(0) != 0),
        7 => buf.get(idx * 8..idx * 8 + 8).map_or(0, |b| {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        13 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0, |b| i64::from(i16::from_le_bytes([b[0], b[1]]))),
        14 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0, |b| i64::from(u16::from_le_bytes([b[0], b[1]]))),
        15 => buf.get(idx * 4..idx * 4 + 4).map_or(0, |b| {
            i64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        16 => buf.get(idx * 8..idx * 8 + 8).map_or(0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as i64
        }),
        _ => dt17_load_real_f64(buf, idx, dt) as i64,
    }
}

fn dt17_load_u64(buf: &[u8], idx: usize, dt: i32) -> u64 {
    match dt {
        5 => buf.get(idx).map_or(0, |&b| u64::from(b)),
        6 => u64::from(buf.get(idx).copied().unwrap_or(0) != 0),
        14 => buf
            .get(idx * 2..idx * 2 + 2)
            .map_or(0, |b| u64::from(u16::from_le_bytes([b[0], b[1]]))),
        15 => buf.get(idx * 4..idx * 4 + 4).map_or(0, |b| {
            u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }),
        16 => buf.get(idx * 8..idx * 8 + 8).map_or(0, |b| {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }),
        _ => dt17_load_i64(buf, idx, dt) as u64,
    }
}

fn dt17_store_f64(buf: &mut [u8], idx: usize, dt: i32, v: f64) {
    match dt {
        0 => p2_store_f32(buf, idx, 0, v as f32),
        1 => p2_store_f32(buf, idx, 1, v as f32),
        2 => p2_store_f32(buf, idx, 2, v as f32),
        3 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        4 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = v as u8;
            }
        }
        6 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = u8::from(v != 0.0);
            }
        }
        7 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                let s = if v.is_nan() {
                    0i64
                } else if v <= i64::MIN as f64 {
                    i64::MIN
                } else if v >= 9_223_372_036_854_775_808.0 {
                    i64::MAX
                } else {
                    v as i64
                };
                d.copy_from_slice(&s.to_le_bytes());
            }
        }
        8 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        9 => p2_store_f32(buf, idx, 3, v as f32),
        10 => p2_store_f32(buf, idx, 4, v as f32),
        11 => {
            p2_store_f32(buf, idx * 2, 0, v as f32);
            p2_store_f32(buf, idx * 2 + 1, 0, 0.0);
        }
        12 => {
            if let Some(d) = buf.get_mut(idx * 16..idx * 16 + 16) {
                d[..8].copy_from_slice(&v.to_le_bytes());
                d[8..].copy_from_slice(&0.0f64.to_le_bytes());
            }
        }
        13 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                let s = if v.is_nan() || v <= 0.0 {
                    0u64
                } else if v >= 18_446_744_073_709_551_616.0 {
                    u64::MAX
                } else {
                    v as u64
                };
                d.copy_from_slice(&s.to_le_bytes());
            }
        }
        _ => {}
    }
}

fn dt17_store_i64(buf: &mut [u8], idx: usize, dt: i32, v: i64) {
    match dt {
        3 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as i32).to_le_bytes());
            }
        }
        4 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = (v as i8) as u8;
            }
        }
        5 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = v as u8;
            }
        }
        6 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = u8::from(v != 0);
            }
        }
        7 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        13 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as i16).to_le_bytes());
            }
        }
        14 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&(v as u64).to_le_bytes());
            }
        }
        _ => dt17_store_f64(buf, idx, dt, v as f64),
    }
}

fn dt17_store_u64(buf: &mut [u8], idx: usize, dt: i32, v: u64) {
    match dt {
        5 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = v as u8;
            }
        }
        6 => {
            if let Some(d) = buf.get_mut(idx) {
                *d = u8::from(v != 0);
            }
        }
        14 => {
            if let Some(d) = buf.get_mut(idx * 2..idx * 2 + 2) {
                d.copy_from_slice(&(v as u16).to_le_bytes());
            }
        }
        15 => {
            if let Some(d) = buf.get_mut(idx * 4..idx * 4 + 4) {
                d.copy_from_slice(&(v as u32).to_le_bytes());
            }
        }
        16 => {
            if let Some(d) = buf.get_mut(idx * 8..idx * 8 + 8) {
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
        _ if dt17_is_float(dt) || dt17_is_complex(dt) => dt17_store_f64(buf, idx, dt, v as f64),
        _ => dt17_store_i64(buf, idx, dt, v as i64),
    }
}

#[inline]
fn eval_strided1(meta: &Strided1Meta, base: u64, gid: usize) -> usize {
    let mut acc = base as i64;
    let mut rem = gid as u64;
    for d in (0..meta.rank as usize).rev() {
        let dim_d = meta.dims[d];
        let coord = rem % dim_d;
        rem /= dim_d;
        acc += (coord as i64) * meta.strides[d];
    }
    acc as usize
}

#[inline]
fn eval_broadcast2(meta: &Broadcast2Meta, a_off: u64, b_off: u64, gid: usize) -> (usize, usize) {
    let mut ia = a_off as i64;
    let mut ib = b_off as i64;
    let mut rem = gid as u64;
    for d in (0..meta.rank as usize).rev() {
        let dim_d = meta.dims[d];
        let coord = rem % dim_d;
        rem /= dim_d;
        ia += (coord as i64) * meta.sa[d];
        ib += (coord as i64) * meta.sb[d];
    }
    (ia as usize, ib as usize)
}

#[inline]
fn eval_broadcast3(
    meta: &Broadcast3Meta,
    a_off: u64,
    b_off: u64,
    c_off: u64,
    gid: usize,
) -> (usize, usize, usize) {
    let mut ia = a_off as i64;
    let mut ib = b_off as i64;
    let mut ic = c_off as i64;
    let mut rem = gid as u64;
    for d in (0..meta.rank as usize).rev() {
        let dim_d = meta.dims[d];
        let coord = rem % dim_d;
        rem /= dim_d;
        ia += (coord as i64) * meta.sa[d];
        ib += (coord as i64) * meta.sb[d];
        ic += (coord as i64) * meta.sc[d];
    }
    (ia as usize, ib as usize, ic as usize)
}

#[inline]
fn dt17_is_truthy(buf: &[u8], idx: usize, dt: i32) -> bool {
    if dt == 6 {
        buf.get(idx).copied().unwrap_or(0) != 0
    } else if dt17_is_complex(dt) {
        let re = dt17_load_real_f64(buf, idx, dt);
        let im = dt17_load_imag_f64(buf, idx, dt);
        re.is_nan() || im.is_nan() || re != 0.0 || im != 0.0
    } else if dt17_is_float(dt) {
        let v = dt17_load_real_f64(buf, idx, dt);
        v.is_nan() || v != 0.0
    } else if dt17_is_unsigned(dt) {
        dt17_load_u64(buf, idx, dt) != 0
    } else {
        dt17_load_i64(buf, idx, dt) != 0
    }
}

#[inline]
fn eval_cmp_f64(av: f64, bv: f64, cmp: u32) -> bool {
    if av.is_nan() || bv.is_nan() {
        return cmp == 1;
    }
    match cmp {
        0 => av == bv,
        1 => av != bv,
        2 => av < bv,
        3 => av <= bv,
        4 => av > bv,
        _ => av >= bv,
    }
}

#[inline]
fn eval_cmp_ord(ord: std::cmp::Ordering, cmp: u32) -> bool {
    use std::cmp::Ordering;
    match cmp {
        0 => ord == Ordering::Equal,
        1 => ord != Ordering::Equal,
        2 => ord == Ordering::Less,
        3 => ord != Ordering::Greater,
        4 => ord == Ordering::Greater,
        _ => ord != Ordering::Less,
    }
}

#[inline]
fn red_combine(a: f32, b: f32, op_code: u32) -> f32 {
    match op_code {
        3 => {
            if a.is_nan() {
                a
            } else if b.is_nan() || b > a {
                b
            } else {
                a
            }
        }
        4 => {
            if a.is_nan() {
                a
            } else if b.is_nan() || b < a {
                b
            } else {
                a
            }
        }
        _ => a + b,
    }
}

#[inline]
fn flash_unmasked(q_idx: usize, kv_idx: usize, sm: u32, win: usize) -> bool {
    match sm {
        1 => kv_idx <= q_idx,
        2 => kv_idx <= q_idx && (win == 0 || (q_idx - kv_idx) < win),
        _ => true,
    }
}

/// Evaluates all Wave 2 (`P2`) CUDA kernels inside `mock_cuda_runtime`.
///
/// # Safety
/// `params` must match the parameter layout launched for `kernel_name`.
pub(crate) unsafe fn try_eval_mock_p2_kernel(
    kernel_name: &str,
    params: *mut *mut c_void,
    clone_vram: fn(u64) -> Option<Vec<u8>>,
    write_vram: fn(u64, &[u8]),
) -> bool {
    match kernel_name {
        "fire_cuda_strided_to_dense_p2" | "fire_cuda_pack_head128" => {
            // SAFETY: Matches `fire_cuda_strided_to_dense_p2` 6-arg ABI.
            let (Some(sp), Some(dp), Some(soff), Some(n), Some(meta), Some(eb)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<u32>(params, 5),
                )
            }) else {
                return true;
            };
            if let Some(src) = clone_vram(sp) {
                let eb_u = eb as usize;
                let mut dst = vec![0u8; (n as usize) * eb_u];
                for gid in 0..n as usize {
                    let si = eval_strided1(&meta, soff, gid);
                    let sb = si * eb_u;
                    let db = gid * eb_u;
                    if sb + eb_u <= src.len() && db + eb_u <= dst.len() {
                        dst[db..db + eb_u].copy_from_slice(&src[sb..sb + eb_u]);
                    }
                }
                write_vram(dp, &dst);
            }
            true
        }
        "fire_cuda_cast_strided_p2" => {
            // SAFETY: Matches `fire_cuda_cast_strided_p2` 8-arg ABI.
            let (
                Some(sp),
                Some(dp),
                Some(soff),
                Some(n),
                Some(meta),
                Some(contig),
                Some(sdt),
                Some(ddt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<i32>(params, 5),
                    read_arg::<i32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let Some(src) = clone_vram(sp) {
                let mut dst = vec![0u8; (n as usize) * dt17_elem_bytes(ddt)];
                for gid in 0..n as usize {
                    let si = if contig != 0 || meta.rank == 0 {
                        soff as usize + gid
                    } else {
                        eval_strided1(&meta, soff, gid)
                    };
                    if dt17_is_complex(ddt) {
                        let re = dt17_load_real_f64(&src, si, sdt);
                        let im = if dt17_is_complex(sdt) {
                            dt17_load_imag_f64(&src, si, sdt)
                        } else {
                            0.0
                        };
                        if ddt == 11 {
                            p2_store_f32(&mut dst, gid * 2, 0, re as f32);
                            p2_store_f32(&mut dst, gid * 2 + 1, 0, im as f32);
                        } else if let Some(sl) = dst.get_mut(gid * 16..gid * 16 + 16) {
                            sl[..8].copy_from_slice(&re.to_le_bytes());
                            sl[8..].copy_from_slice(&im.to_le_bytes());
                        }
                    } else if dt17_is_complex(sdt) && ddt == 6 {
                        let re = dt17_load_real_f64(&src, si, sdt);
                        let im = dt17_load_imag_f64(&src, si, sdt);
                        let truthy =
                            u64::from(re.is_nan() || im.is_nan() || re != 0.0 || im != 0.0);
                        dt17_store_u64(&mut dst, gid, ddt, truthy);
                    } else if dt17_is_complex(sdt) || dt17_is_float(sdt) {
                        dt17_store_f64(&mut dst, gid, ddt, dt17_load_real_f64(&src, si, sdt));
                    } else if dt17_is_unsigned(sdt) {
                        dt17_store_u64(&mut dst, gid, ddt, dt17_load_u64(&src, si, sdt));
                    } else {
                        dt17_store_i64(&mut dst, gid, ddt, dt17_load_i64(&src, si, sdt));
                    }
                }
                write_vram(dp, &dst);
            }
            true
        }
        "fire_cuda_compare_broadcast_p2" => {
            // SAFETY: Matches `fire_cuda_compare_broadcast_p2` 9-arg ABI.
            let (
                Some(ap),
                Some(bp),
                Some(op),
                Some(aoff),
                Some(boff),
                Some(n),
                Some(meta),
                Some(cmp),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<Broadcast2Meta>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(ab), Some(bb)) = (clone_vram(ap), clone_vram(bp)) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let (ia, ib) = eval_broadcast2(&meta, aoff, boff, gid);
                    let r = if dt17_is_float(dt) {
                        eval_cmp_f64(
                            dt17_load_real_f64(&ab, ia, dt),
                            dt17_load_real_f64(&bb, ib, dt),
                            cmp,
                        )
                    } else if dt17_is_unsigned(dt) || dt == 6 {
                        eval_cmp_ord(
                            dt17_load_u64(&ab, ia, dt).cmp(&dt17_load_u64(&bb, ib, dt)),
                            cmp,
                        )
                    } else {
                        eval_cmp_ord(
                            dt17_load_i64(&ab, ia, dt).cmp(&dt17_load_i64(&bb, ib, dt)),
                            cmp,
                        )
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_compare_scalar_p2" => {
            // SAFETY: Matches `fire_cuda_compare_scalar_p2` 11-arg ABI.
            let (
                Some(ap),
                Some(op),
                Some(aoff),
                Some(n),
                Some(meta),
                Some(cmp),
                Some(mode),
                Some(rf),
                Some(ri),
                Some(ru),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<f64>(params, 7),
                    read_arg::<i64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<i32>(params, 10),
                )
            })
            else {
                return true;
            };
            if let Some(ab) = clone_vram(ap) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let r = match mode {
                        3 => false,
                        4 => true,
                        0 => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            eval_cmp_f64(dt17_load_real_f64(&ab, ia, dt), rf, cmp)
                        }
                        1 => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            eval_cmp_ord(dt17_load_i64(&ab, ia, dt).cmp(&ri), cmp)
                        }
                        2 => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            eval_cmp_ord(dt17_load_u64(&ab, ia, dt).cmp(&ru), cmp)
                        }
                        _ => {
                            let ia = eval_strided1(&meta, aoff, gid);
                            let av = dt17_load_real_f64(&ab, ia, dt);
                            if av.is_nan() {
                                cmp == 1
                            } else {
                                use std::cmp::Ordering;
                                let ord = if av < -9_223_372_036_854_775_808.0 {
                                    Ordering::Less
                                } else if av >= 9_223_372_036_854_775_808.0 {
                                    Ordering::Greater
                                } else {
                                    let fl = av.floor();
                                    let fi = fl as i64;
                                    match fi.cmp(&ri) {
                                        Ordering::Equal if av > fl => Ordering::Greater,
                                        o => o,
                                    }
                                };
                                eval_cmp_ord(ord, cmp)
                            }
                        }
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_logical_unary_p2" => {
            // SAFETY: Matches `fire_cuda_logical_unary_p2` 6-arg ABI.
            let (Some(xp), Some(op), Some(xoff), Some(n), Some(meta), Some(dt)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<i32>(params, 5),
                )
            }) else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let ix = eval_strided1(&meta, xoff, gid);
                    *slot = u8::from(!dt17_is_truthy(&xb, ix, dt));
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_logical_binary_p2" => {
            // SAFETY: Matches `fire_cuda_logical_binary_p2` 10-arg ABI.
            let (
                Some(ap),
                Some(bp),
                Some(op),
                Some(aoff),
                Some(boff),
                Some(n),
                Some(meta),
                Some(opc),
                Some(adt),
                Some(bdt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<Broadcast2Meta>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(ab), Some(bb)) = (clone_vram(ap), clone_vram(bp)) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    let (ia, ib) = eval_broadcast2(&meta, aoff, boff, gid);
                    let ta = dt17_is_truthy(&ab, ia, adt);
                    let tb = dt17_is_truthy(&bb, ib, bdt);
                    let r = match opc {
                        0 => ta && tb,
                        1 => ta || tb,
                        _ => ta ^ tb,
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_float_pred_p2" => {
            // SAFETY: Matches `fire_cuda_float_pred_p2` 7-arg ABI.
            let (Some(xp), Some(op), Some(xoff), Some(n), Some(meta), Some(pred), Some(dt)) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<Strided1Meta>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<i32>(params, 6),
                )
            }) else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let mut out = vec![0u8; n as usize];
                for (gid, slot) in out.iter_mut().enumerate() {
                    if !dt17_is_float(dt) && !dt17_is_complex(dt) {
                        *slot = 0;
                        continue;
                    }
                    let ix = eval_strided1(&meta, xoff, gid);
                    let r = if dt17_is_complex(dt) {
                        let re = dt17_load_real_f64(&xb, ix, dt);
                        let im = dt17_load_imag_f64(&xb, ix, dt);
                        if pred == 0 {
                            re.is_nan() || im.is_nan()
                        } else {
                            re.is_infinite() || im.is_infinite()
                        }
                    } else {
                        let v = dt17_load_real_f64(&xb, ix, dt);
                        if pred == 0 {
                            v.is_nan()
                        } else {
                            v.is_infinite()
                        }
                    };
                    *slot = u8::from(r);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_where_broadcast_p2" => {
            // SAFETY: Matches `fire_cuda_where_broadcast_p2` 10-arg ABI.
            let (
                Some(cp),
                Some(xp),
                Some(yp),
                Some(op),
                Some(coff),
                Some(xoff),
                Some(yoff),
                Some(n),
                Some(meta),
                Some(eb),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<Broadcast3Meta>(params, 8),
                    read_arg::<u32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let (Some(cb), Some(xb), Some(yb)) = (clone_vram(cp), clone_vram(xp), clone_vram(yp))
            {
                let eb_u = eb as usize;
                let mut out = vec![0u8; (n as usize) * eb_u];
                for gid in 0..n as usize {
                    let (ic, ix, iy) = eval_broadcast3(&meta, coff, xoff, yoff, gid);
                    let take_x = cb.get(ic).copied().unwrap_or(0) != 0;
                    let (src, si) = if take_x { (&xb, ix) } else { (&yb, iy) };
                    let sb = si * eb_u;
                    let db = gid * eb_u;
                    if sb + eb_u <= src.len() && db + eb_u <= out.len() {
                        out[db..db + eb_u].copy_from_slice(&src[sb..sb + eb_u]);
                    }
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_masked_fill_strided_p2" => {
            // SAFETY: Matches `fire_cuda_masked_fill_strided_p2` 9-arg ABI.
            let (
                Some(dp),
                Some(mp),
                Some(doff),
                Some(moff),
                Some(n),
                Some(meta),
                Some(eb),
                Some(pat_lo),
                Some(pat_hi),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<Broadcast2Meta>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                )
            })
            else {
                return true;
            };
            if let (Some(mut dst), Some(mb)) = (clone_vram(dp), clone_vram(mp)) {
                let mut pat = [0u8; 16];
                pat[..8].copy_from_slice(&pat_lo.to_le_bytes());
                pat[8..].copy_from_slice(&pat_hi.to_le_bytes());
                let eb_u = eb as usize;
                for gid in 0..n as usize {
                    let (id, im) = eval_broadcast2(&meta, doff, moff, gid);
                    if mb.get(im).copied().unwrap_or(0) != 0 {
                        let db = id * eb_u;
                        if db + eb_u <= dst.len() {
                            dst[db..db + eb_u].copy_from_slice(&pat[..eb_u]);
                        }
                    }
                }
                write_vram(dp, &dst);
            }
            true
        }
        "fire_cuda_arange_p2" => {
            // SAFETY: Matches `fire_cuda_arange_p2` 8-arg ABI.
            let (Some(op), Some(n), Some(sf), Some(stf), Some(si), Some(sti), Some(im), Some(dt)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<f64>(params, 2),
                        read_arg::<f64>(params, 3),
                        read_arg::<i64>(params, 4),
                        read_arg::<i64>(params, 5),
                        read_arg::<i32>(params, 6),
                        read_arg::<i32>(params, 7),
                    )
                })
            else {
                return true;
            };
            let mut out = vec![0u8; (n as usize) * dt17_elem_bytes(dt)];
            for gid in 0..n as usize {
                if im != 0 {
                    let v = (si as u64).wrapping_add((gid as u64).wrapping_mul(sti as u64)) as i64;
                    if dt17_is_unsigned(dt) {
                        dt17_store_u64(&mut out, gid, dt, v as u64);
                    } else {
                        dt17_store_i64(&mut out, gid, dt, v);
                    }
                } else {
                    dt17_store_f64(&mut out, gid, dt, sf + (gid as f64) * stf);
                }
            }
            write_vram(op, &out);
            true
        }
        "fire_cuda_reduce_axis_block_p2" => {
            // SAFETY: Matches `fire_cuda_reduce_axis_block_p2` 10-arg ABI.
            let (
                Some(xp),
                Some(op),
                Some(xoff),
                Some(outer),
                Some(axis),
                Some(inner),
                Some(div_cnt),
                Some(opc),
                Some(in_dt),
                Some(out_dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u32>(params, 7),
                    read_arg::<i32>(params, 8),
                    read_arg::<i32>(params, 9),
                )
            })
            else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let total_slices = (outer * inner) as usize;
                let out_eb = match out_dt {
                    0 => 4,
                    1 | 2 => 2,
                    _ => 1,
                };
                let mut out = vec![0u8; total_slices * out_eb];
                for slice in 0..total_slices {
                    let o = slice / (inner as usize);
                    let i = slice % (inner as usize);
                    let base = (xoff as usize) + o * (axis as usize) * (inner as usize) + i;
                    let mut acc = 0.0f32;
                    for a in 0..axis as usize {
                        let v = p2_load_f32(&xb, base + a * (inner as usize), in_dt);
                        let v = if opc == CudaReduceOp::SumSquares.code() {
                            v * v
                        } else {
                            v
                        };
                        acc = if a == 0 { v } else { red_combine(acc, v, opc) };
                    }
                    let res = if opc == 1 && div_cnt > 0 {
                        acc / (div_cnt as f32)
                    } else {
                        acc
                    };
                    p2_store_f32(&mut out, slice, out_dt, res);
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_reduce_sum_squares_strided_p2" => {
            // SAFETY: Matches `fire_cuda_reduce_sum_squares_strided_p2` 7-arg ABI.
            let (Some(xp), Some(op), Some(xoff), Some(axis), Some(inner), Some(tiles), Some(total)) =
                (unsafe {
                    (
                        read_arg::<u64>(params, 0),
                        read_arg::<u64>(params, 1),
                        read_arg::<u64>(params, 2),
                        read_arg::<u64>(params, 3),
                        read_arg::<u64>(params, 4),
                        read_arg::<u64>(params, 5),
                        read_arg::<u64>(params, 6),
                    )
                })
            else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let mut out = vec![0u8; (total / tiles * inner * 4) as usize];
                for tile in 0..total {
                    let outer_idx = tile / tiles;
                    let start = tile % tiles * 8;
                    for col in start..(start + 8).min(inner) {
                        let base = xoff + outer_idx * axis * inner + col;
                        // The mock uses a serial sum, like the block-per-slice mock.
                        let val = (0..axis)
                            .map(|a| {
                                let v = p2_load_f32(&xb, (base + a * inner) as usize, 0);
                                v * v
                            })
                            .sum();
                        p2_store_f32(&mut out, (outer_idx * inner + col) as usize, 0, val);
                    }
                }
                write_vram(op, &out);
            }
            true
        }
        "fire_cuda_reduce_stage1_p2" => {
            // SAFETY: Matches `fire_cuda_reduce_stage1_p2` 8-arg ABI.
            let (
                Some(xp),
                Some(pp),
                Some(xoff),
                Some(slices),
                Some(axis),
                Some(chunks),
                Some(opc),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u32>(params, 5),
                    read_arg::<u32>(params, 6),
                    read_arg::<i32>(params, 7),
                )
            })
            else {
                return true;
            };
            if let Some(xb) = clone_vram(xp) {
                let ch = chunks as usize;
                let mut partials = vec![0u8; (slices as usize) * ch * 4];
                let stride = ch * 256;
                for slice in 0..slices as usize {
                    let base = (xoff as usize) + slice * (axis as usize);
                    for chunk in 0..ch {
                        let mut acc = 0.0f32;
                        let mut has = false;
                        for tid in 0..256usize {
                            let mut a = chunk * 256 + tid;
                            while a < axis as usize {
                                let v = p2_load_f32(&xb, base + a, dt);
                                let v = if opc == CudaReduceOp::SumSquares.code() {
                                    v * v
                                } else {
                                    v
                                };
                                acc = if !has {
                                    has = true;
                                    v
                                } else {
                                    red_combine(acc, v, opc)
                                };
                                a += stride;
                            }
                        }
                        p2_store_f32(&mut partials, slice * ch + chunk, 0, acc);
                    }
                }
                write_vram(pp, &partials);
            }
            true
        }
        "fire_cuda_flash_attn_fwd_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_fwd_p2` 26-arg ABI.
            let (
                Some(qp),
                Some(kp),
                Some(vp),
                Some(bp),
                Some(op),
                Some(lp),
                Some(qoff),
                Some(koff),
                Some(voff),
                Some(boff),
                Some(batch),
                Some(nh),
                Some(nkv),
                Some(sq),
                Some(sk),
                Some(hd),
                Some(scale),
                Some(sm),
                Some(win),
                Some(has_bias),
                Some(dt),
                Some(bdt),
                Some(bb_st),
                Some(bh_st),
                Some(bq_st),
                Some(bk_st),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u32>(params, 10),
                    read_arg::<u32>(params, 11),
                    read_arg::<u32>(params, 12),
                    read_arg::<u32>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<f32>(params, 16),
                    read_arg::<u32>(params, 17),
                    read_arg::<u32>(params, 18),
                    read_arg::<i32>(params, 19),
                    read_arg::<i32>(params, 20),
                    read_arg::<i32>(params, 21),
                    read_arg::<u64>(params, 22),
                    read_arg::<u64>(params, 23),
                    read_arg::<u64>(params, 24),
                    read_arg::<u64>(params, 25),
                )
            })
            else {
                return true;
            };
            if let (Some(qb), Some(kb), Some(vb)) = (clone_vram(qp), clone_vram(kp), clone_vram(vp))
            {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, nkv_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    nkv as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                let gqa = nh_u / nkv_u;
                let eb = if dt == 0 { 4 } else { 2 };
                let mut out = vec![0u8; b_u * nh_u * sq_u * hd_u * eb];
                let mut lse = vec![0u8; b_u * nh_u * sq_u * 4];
                for b in 0..b_u {
                    for h in 0..nh_u {
                        let h_kv = h / gqa;
                        for qi in 0..sq_u {
                            let q_base = (qoff as usize) + (((b * nh_u + h) * sq_u) + qi) * hd_u;
                            let mut scores = Vec::with_capacity(sk_u);
                            let mut m = f32::NEG_INFINITY;
                            for ki in 0..sk_u {
                                if !flash_unmasked(qi, ki, sm, win as usize) {
                                    scores.push(f32::NEG_INFINITY);
                                    continue;
                                }
                                let k_base =
                                    (koff as usize) + (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                                let mut dot = 0.0f32;
                                for d in 0..hd_u {
                                    dot += p2_load_f32(&qb, q_base + d, dt)
                                        * p2_load_f32(&kb, k_base + d, dt);
                                }
                                let mut s = dot * scale;
                                if let Some(ref bb) = bias_buf {
                                    let bi = (boff as usize)
                                        + b * (bb_st as usize)
                                        + h * (bh_st as usize)
                                        + qi * (bq_st as usize)
                                        + ki * (bk_st as usize);
                                    s += p2_load_f32(bb, bi, bdt);
                                }
                                if s.is_infinite() && s.is_sign_negative() {
                                    scores.push(f32::NEG_INFINITY);
                                } else {
                                    if s.is_nan() || m.is_nan() {
                                        m = f32::NAN;
                                    } else if s > m || (m.is_infinite() && m.is_sign_negative()) {
                                        m = s;
                                    }
                                    scores.push(s);
                                }
                            }
                            let o_base = (((b * nh_u + h) * sq_u) + qi) * hd_u;
                            let lse_idx = (b * nh_u + h) * sq_u + qi;
                            if m.is_infinite() && m.is_sign_negative() {
                                for d in 0..hd_u {
                                    p2_store_f32(&mut out, o_base + d, dt, 0.0);
                                }
                                p2_store_f32(&mut lse, lse_idx, 0, f32::NEG_INFINITY);
                            } else {
                                let mut sum_e = 0.0f32;
                                let mut acc = vec![0.0f32; hd_u];
                                for (ki, &s) in scores.iter().enumerate() {
                                    if s.is_infinite() && s.is_sign_negative() {
                                        continue;
                                    }
                                    let p = (s - m).exp();
                                    sum_e += p;
                                    let v_base =
                                        (voff as usize) + (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                                    for (d, slot) in acc.iter_mut().enumerate() {
                                        *slot += p * p2_load_f32(&vb, v_base + d, dt);
                                    }
                                }
                                let valid_out = sum_e > 0.0 || sum_e.is_nan() || m.is_nan();
                                let inv = if valid_out { 1.0 / sum_e } else { 0.0 };
                                for (d, &val) in acc.iter().enumerate() {
                                    let ov = if valid_out { val * inv } else { 0.0 };
                                    p2_store_f32(&mut out, o_base + d, dt, ov);
                                }
                                let lse_v = if valid_out {
                                    m + sum_e.ln()
                                } else {
                                    f32::NEG_INFINITY
                                };
                                p2_store_f32(&mut lse, lse_idx, 0, lse_v);
                            }
                        }
                    }
                }
                write_vram(op, &out);
                write_vram(lp, &lse);
            }
            true
        }
        "fire_cuda_flash_attn_bwd_prep_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_bwd_prep_p2` 10-arg ABI.
            let (
                Some(gop),
                Some(op),
                Some(dp),
                Some(go_off),
                Some(o_off),
                Some(batch),
                Some(nh),
                Some(sq),
                Some(hd),
                Some(dt),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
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
                return true;
            };
            if let (Some(gob), Some(ob)) = (clone_vram(gop), clone_vram(op)) {
                let rows = (batch as usize) * (nh as usize) * (sq as usize);
                let hd_u = hd as usize;
                let mut delta = vec![0u8; rows * 4];
                for r in 0..rows {
                    let mut acc = 0.0f32;
                    for d in 0..hd_u {
                        acc += p2_load_f32(&gob, (go_off as usize) + r * hd_u + d, dt)
                            * p2_load_f32(&ob, (o_off as usize) + r * hd_u + d, dt);
                    }
                    p2_store_f32(&mut delta, r, 0, acc);
                }
                write_vram(dp, &delta);
            }
            true
        }
        "fire_cuda_flash_attn_bwd_dkv_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_bwd_dkv_p2` 31-arg ABI.
            let (
                Some(gop),
                Some(qp),
                Some(kp),
                Some(vp),
                Some(lp),
                Some(deltap),
                Some(bp),
                Some(dkp),
                Some(dvp),
                Some(go_off),
                Some(qoff),
                Some(koff),
                Some(voff),
                Some(loff),
                Some(boff),
                Some(batch),
                Some(nh),
                Some(nkv),
                Some(sq),
                Some(sk),
                Some(hd),
                Some(scale),
                Some(sm),
                Some(win),
                Some(has_bias),
                Some(dt),
                Some(bdt),
                Some(bb_st),
                Some(bh_st),
                Some(bq_st),
                Some(bk_st),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<u64>(params, 11),
                    read_arg::<u64>(params, 12),
                    read_arg::<u64>(params, 13),
                    read_arg::<u64>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<u32>(params, 16),
                    read_arg::<u32>(params, 17),
                    read_arg::<u32>(params, 18),
                    read_arg::<u32>(params, 19),
                    read_arg::<u32>(params, 20),
                    read_arg::<f32>(params, 21),
                    read_arg::<u32>(params, 22),
                    read_arg::<u32>(params, 23),
                    read_arg::<i32>(params, 24),
                    read_arg::<i32>(params, 25),
                    read_arg::<i32>(params, 26),
                    read_arg::<u64>(params, 27),
                    read_arg::<u64>(params, 28),
                    read_arg::<u64>(params, 29),
                    read_arg::<u64>(params, 30),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(qb), Some(kb), Some(vb), Some(lb), Some(db)) = (
                clone_vram(gop),
                clone_vram(qp),
                clone_vram(kp),
                clone_vram(vp),
                clone_vram(lp),
                clone_vram(deltap),
            ) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, nkv_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    nkv as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                let gqa = nh_u / nkv_u;
                let eb = if dt == 0 { 4 } else { 2 };
                let mut dk = vec![0u8; b_u * nkv_u * sk_u * hd_u * eb];
                let mut dv = vec![0u8; b_u * nkv_u * sk_u * hd_u * eb];
                for b in 0..b_u {
                    for h_kv in 0..nkv_u {
                        for ki in 0..sk_u {
                            let kv_rel = (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                            let mut dk_acc = vec![0.0f32; hd_u];
                            let mut dv_acc = vec![0.0f32; hd_u];
                            for g in 0..gqa {
                                let h = h_kv * gqa + g;
                                for qi in 0..sq_u {
                                    if !flash_unmasked(qi, ki, sm, win as usize) {
                                        continue;
                                    }
                                    let bh_q = (b * nh_u + h) * sq_u + qi;
                                    let lse_q = p2_load_f32(&lb, (loff as usize) + bh_q, 0);
                                    if lse_q.is_infinite() && lse_q.is_sign_negative() {
                                        continue;
                                    }
                                    let delta_q = p2_load_f32(&db, bh_q, 0);
                                    let q_rel = bh_q * hd_u;
                                    let mut dot_qk = 0.0f32;
                                    let mut dot_dov = 0.0f32;
                                    for d in 0..hd_u {
                                        dot_qk += p2_load_f32(&qb, (qoff as usize) + q_rel + d, dt)
                                            * p2_load_f32(&kb, (koff as usize) + kv_rel + d, dt);
                                        dot_dov +=
                                            p2_load_f32(&gob, (go_off as usize) + q_rel + d, dt)
                                                * p2_load_f32(
                                                    &vb,
                                                    (voff as usize) + kv_rel + d,
                                                    dt,
                                                );
                                    }
                                    let mut score = dot_qk * scale;
                                    if let Some(ref bb) = bias_buf {
                                        let bi = (boff as usize)
                                            + b * (bb_st as usize)
                                            + h * (bh_st as usize)
                                            + qi * (bq_st as usize)
                                            + ki * (bk_st as usize);
                                        score += p2_load_f32(bb, bi, bdt);
                                    }
                                    if score.is_infinite() && score.is_sign_negative() {
                                        continue;
                                    }
                                    let p = (score - lse_q).exp();
                                    let ds = p * (dot_dov - delta_q) * scale;
                                    for d in 0..hd_u {
                                        dv_acc[d] += p * p2_load_f32(
                                            &gob,
                                            (go_off as usize) + q_rel + d,
                                            dt,
                                        );
                                        dk_acc[d] +=
                                            ds * p2_load_f32(&qb, (qoff as usize) + q_rel + d, dt);
                                    }
                                }
                            }
                            for d in 0..hd_u {
                                p2_store_f32(&mut dk, kv_rel + d, dt, dk_acc[d]);
                                p2_store_f32(&mut dv, kv_rel + d, dt, dv_acc[d]);
                            }
                        }
                    }
                }
                write_vram(dkp, &dk);
                write_vram(dvp, &dv);
            }
            true
        }
        "fire_cuda_flash_attn_bwd_dq_p2" => {
            // SAFETY: Matches `fire_cuda_flash_attn_bwd_dq_p2` 30-arg ABI.
            let (
                Some(gop),
                Some(qp),
                Some(kp),
                Some(vp),
                Some(lp),
                Some(deltap),
                Some(bp),
                Some(dqp),
                Some(go_off),
                Some(qoff),
                Some(koff),
                Some(voff),
                Some(loff),
                Some(boff),
                Some(batch),
                Some(nh),
                Some(nkv),
                Some(sq),
                Some(sk),
                Some(hd),
                Some(scale),
                Some(sm),
                Some(win),
                Some(has_bias),
                Some(dt),
                Some(bdt),
                Some(bb_st),
                Some(bh_st),
                Some(bq_st),
                Some(bk_st),
            ) = (unsafe {
                (
                    read_arg::<u64>(params, 0),
                    read_arg::<u64>(params, 1),
                    read_arg::<u64>(params, 2),
                    read_arg::<u64>(params, 3),
                    read_arg::<u64>(params, 4),
                    read_arg::<u64>(params, 5),
                    read_arg::<u64>(params, 6),
                    read_arg::<u64>(params, 7),
                    read_arg::<u64>(params, 8),
                    read_arg::<u64>(params, 9),
                    read_arg::<u64>(params, 10),
                    read_arg::<u64>(params, 11),
                    read_arg::<u64>(params, 12),
                    read_arg::<u64>(params, 13),
                    read_arg::<u32>(params, 14),
                    read_arg::<u32>(params, 15),
                    read_arg::<u32>(params, 16),
                    read_arg::<u32>(params, 17),
                    read_arg::<u32>(params, 18),
                    read_arg::<u32>(params, 19),
                    read_arg::<f32>(params, 20),
                    read_arg::<u32>(params, 21),
                    read_arg::<u32>(params, 22),
                    read_arg::<i32>(params, 23),
                    read_arg::<i32>(params, 24),
                    read_arg::<i32>(params, 25),
                    read_arg::<u64>(params, 26),
                    read_arg::<u64>(params, 27),
                    read_arg::<u64>(params, 28),
                    read_arg::<u64>(params, 29),
                )
            })
            else {
                return true;
            };
            if let (Some(gob), Some(qb), Some(kb), Some(vb), Some(lb), Some(db)) = (
                clone_vram(gop),
                clone_vram(qp),
                clone_vram(kp),
                clone_vram(vp),
                clone_vram(lp),
                clone_vram(deltap),
            ) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, nkv_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    nkv as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                let gqa = nh_u / nkv_u;
                let eb = if dt == 0 { 4 } else { 2 };
                let mut dq = vec![0u8; b_u * nh_u * sq_u * hd_u * eb];
                for b in 0..b_u {
                    for h in 0..nh_u {
                        let h_kv = h / gqa;
                        for qi in 0..sq_u {
                            let bh_q = (b * nh_u + h) * sq_u + qi;
                            let q_rel = bh_q * hd_u;
                            let lse_q = p2_load_f32(&lb, (loff as usize) + bh_q, 0);
                            if lse_q.is_infinite() && lse_q.is_sign_negative() {
                                continue;
                            }
                            let delta_q = p2_load_f32(&db, bh_q, 0);
                            let mut dq_acc = vec![0.0f32; hd_u];
                            for ki in 0..sk_u {
                                if !flash_unmasked(qi, ki, sm, win as usize) {
                                    continue;
                                }
                                let kv_rel = (((b * nkv_u + h_kv) * sk_u) + ki) * hd_u;
                                let mut dot_qk = 0.0f32;
                                let mut dot_dov = 0.0f32;
                                for d in 0..hd_u {
                                    dot_qk += p2_load_f32(&qb, (qoff as usize) + q_rel + d, dt)
                                        * p2_load_f32(&kb, (koff as usize) + kv_rel + d, dt);
                                    dot_dov += p2_load_f32(&gob, (go_off as usize) + q_rel + d, dt)
                                        * p2_load_f32(&vb, (voff as usize) + kv_rel + d, dt);
                                }
                                let mut score = dot_qk * scale;
                                if let Some(ref bb) = bias_buf {
                                    let bi = (boff as usize)
                                        + b * (bb_st as usize)
                                        + h * (bh_st as usize)
                                        + qi * (bq_st as usize)
                                        + ki * (bk_st as usize);
                                    score += p2_load_f32(bb, bi, bdt);
                                }
                                if score.is_infinite() && score.is_sign_negative() {
                                    continue;
                                }
                                let p = (score - lse_q).exp();
                                let ds = p * (dot_dov - delta_q) * scale;
                                for (d, acc) in dq_acc.iter_mut().enumerate().take(hd_u) {
                                    *acc += ds * p2_load_f32(&kb, (koff as usize) + kv_rel + d, dt);
                                }
                            }
                            for (d, &acc) in dq_acc.iter().enumerate().take(hd_u) {
                                p2_store_f32(&mut dq, q_rel + d, dt, acc);
                            }
                        }
                    }
                }
                write_vram(dqp, &dq);
            }
            true
        }
        "fire_cuda_attn_softmax_fwd_p3" | "fire_cuda_attn_softmax512" => {
            // SAFETY: Matches `fire_cuda_attn_softmax_fwd_p3` 21-arg ABI.
            let Some((
                sp,
                pp,
                bp,
                lp,
                boff,
                batch,
                nh,
                sq,
                sk,
                sm,
                win,
                has_bias,
                sdt,
                pdt,
                bdt,
                bb_st,
                bh_st,
                bq_st,
                bk_st,
                start,
                full_sq,
            )) = (|| unsafe {
                Some((
                    read_arg::<u64>(params, 0)?,
                    read_arg::<u64>(params, 1)?,
                    read_arg::<u64>(params, 2)?,
                    read_arg::<u64>(params, 3)?,
                    read_arg::<u64>(params, 4)?,
                    read_arg::<u32>(params, 5)?,
                    read_arg::<u32>(params, 6)?,
                    read_arg::<u32>(params, 7)?,
                    read_arg::<u32>(params, 8)?,
                    read_arg::<u32>(params, 9)?,
                    read_arg::<u32>(params, 10)?,
                    read_arg::<i32>(params, 11)?,
                    read_arg::<i32>(params, 12)?,
                    read_arg::<i32>(params, 13)?,
                    read_arg::<i32>(params, 14)?,
                    read_arg::<u64>(params, 15)?,
                    read_arg::<u64>(params, 16)?,
                    read_arg::<u64>(params, 17)?,
                    read_arg::<u64>(params, 18)?,
                    read_arg::<u32>(params, 19)?,
                    read_arg::<u32>(params, 20)?,
                ))
            })()
            else {
                return true;
            };
            if let (Some(sbuf), Some(mut pbuf)) = (clone_vram(sp), clone_vram(pp)) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, sq_u, sk_u) =
                    (batch as usize, nh as usize, sq as usize, sk as usize);
                let Some(mut lse) = clone_vram(lp) else {
                    return true;
                };
                for b in 0..b_u {
                    for h in 0..nh_u {
                        for qi in 0..sq_u {
                            let tile_row = (b * nh_u + h) * sq_u + qi;
                            let qi = qi + start as usize;
                            let row = (b * nh_u + h) * full_sq as usize + qi;
                            let row_base = tile_row * sk_u;
                            let mut scores = Vec::with_capacity(sk_u);
                            let mut ok_flags = Vec::with_capacity(sk_u);
                            let mut row_max = f32::NEG_INFINITY;
                            let mut any_valid = false;
                            for ki in 0..sk_u {
                                let mut ok = flash_unmasked(qi, ki, sm, win as usize);
                                let mut sc = f32::NEG_INFINITY;
                                if ok {
                                    if let Some(ref bb) = bias_buf {
                                        let bi = (boff as usize)
                                            + b * (bb_st as usize)
                                            + h * (bh_st as usize)
                                            + qi * (bq_st as usize)
                                            + ki * (bk_st as usize);
                                        let bv = p2_load_f32(bb, bi, bdt);
                                        if bv.is_infinite() && bv.is_sign_negative() {
                                            ok = false;
                                        } else {
                                            sc = p2_load_f32(&sbuf, row_base + ki, sdt) + bv;
                                            if sc.is_infinite() && sc.is_sign_negative() {
                                                ok = false;
                                            }
                                        }
                                    } else {
                                        sc = p2_load_f32(&sbuf, row_base + ki, sdt);
                                        if sc.is_infinite() && sc.is_sign_negative() {
                                            ok = false;
                                        }
                                    }
                                }
                                if ok {
                                    if !any_valid {
                                        row_max = sc;
                                        any_valid = true;
                                    } else if sc.is_nan() || row_max.is_nan() {
                                        row_max = f32::NAN;
                                    } else if sc > row_max {
                                        row_max = sc;
                                    }
                                }
                                scores.push(sc);
                                ok_flags.push(ok);
                            }
                            if !any_valid {
                                for ki in 0..sk_u {
                                    p2_store_f32(&mut pbuf, row_base + ki, pdt, 0.0);
                                }
                                p2_store_f32(&mut lse, row, 0, f32::NEG_INFINITY);
                            } else {
                                let mut sum_e = 0.0f32;
                                let mut exps = Vec::with_capacity(sk_u);
                                for ki in 0..sk_u {
                                    let w = if ok_flags[ki] {
                                        (scores[ki] - row_max).exp()
                                    } else {
                                        0.0
                                    };
                                    sum_e += w;
                                    exps.push(w);
                                }
                                let valid_out = sum_e > 0.0 || sum_e.is_nan() || row_max.is_nan();
                                let inv = if valid_out { 1.0 / sum_e } else { 0.0 };
                                for (ki, &w) in exps.iter().enumerate() {
                                    let pv = if ok_flags[ki] && valid_out {
                                        w * inv
                                    } else {
                                        0.0
                                    };
                                    p2_store_f32(&mut pbuf, row_base + ki, pdt, pv);
                                }
                                let lse_v = if valid_out {
                                    row_max + sum_e.ln()
                                } else {
                                    f32::NEG_INFINITY
                                };
                                p2_store_f32(&mut lse, row, 0, lse_v);
                            }
                        }
                    }
                }
                write_vram(pp, &pbuf);
                write_vram(lp, &lse);
            }
            true
        }
        "fire_cuda_attn_softmax_bwd_p3" => {
            // SAFETY: Matches `fire_cuda_attn_softmax_bwd_p3` 34-arg ABI.
            let Some((
                gop,
                op,
                lp,
                bp,
                sp,
                dpp,
                pp,
                go_off,
                o_off,
                l_off,
                b_off,
                batch,
                nh,
                sq,
                sk,
                hd,
                sm,
                win,
                has_bias,
                qdt,
                sdt,
                bdt,
                bb_st,
                bh_st,
                bq_st,
                bk_st,
                start,
                full_sq,
                q_src,
                k_src,
                q_dst,
                k_dst,
                q_src_off,
                k_src_off,
            )) = (|| unsafe {
                Some((
                    read_arg::<u64>(params, 0)?,
                    read_arg::<u64>(params, 1)?,
                    read_arg::<u64>(params, 2)?,
                    read_arg::<u64>(params, 3)?,
                    read_arg::<u64>(params, 4)?,
                    read_arg::<u64>(params, 5)?,
                    read_arg::<u64>(params, 6)?,
                    read_arg::<u64>(params, 7)?,
                    read_arg::<u64>(params, 8)?,
                    read_arg::<u64>(params, 9)?,
                    read_arg::<u64>(params, 10)?,
                    read_arg::<u32>(params, 11)?,
                    read_arg::<u32>(params, 12)?,
                    read_arg::<u32>(params, 13)?,
                    read_arg::<u32>(params, 14)?,
                    read_arg::<u32>(params, 15)?,
                    read_arg::<u32>(params, 16)?,
                    read_arg::<u32>(params, 17)?,
                    read_arg::<i32>(params, 18)?,
                    read_arg::<i32>(params, 19)?,
                    read_arg::<i32>(params, 20)?,
                    read_arg::<i32>(params, 21)?,
                    read_arg::<u64>(params, 22)?,
                    read_arg::<u64>(params, 23)?,
                    read_arg::<u64>(params, 24)?,
                    read_arg::<u64>(params, 25)?,
                    read_arg::<u32>(params, 26)?,
                    read_arg::<u32>(params, 27)?,
                    read_arg::<u64>(params, 28)?,
                    read_arg::<u64>(params, 29)?,
                    read_arg::<u64>(params, 30)?,
                    read_arg::<u64>(params, 31)?,
                    read_arg::<u64>(params, 32)?,
                    read_arg::<u64>(params, 33)?,
                ))
            })()
            else {
                return true;
            };
            if let (Some(gob), Some(ob), Some(lb), Some(mut sbuf), Some(dpbuf), Some(mut pbuf)) = (
                clone_vram(gop),
                clone_vram(op),
                clone_vram(lp),
                clone_vram(sp),
                clone_vram(dpp),
                clone_vram(pp),
            ) {
                let bias_buf = if has_bias != 0 { clone_vram(bp) } else { None };
                let (b_u, nh_u, sq_u, sk_u, hd_u) = (
                    batch as usize,
                    nh as usize,
                    sq as usize,
                    sk as usize,
                    hd as usize,
                );
                if q_dst != 0 {
                    for (src, dst, off) in [(q_src, q_dst, q_src_off), (k_src, k_dst, k_src_off)] {
                        let input = clone_vram(src).expect("fused input");
                        let mut output = clone_vram(dst).expect("fused output");
                        for i in 0..b_u * nh_u * sq_u * hd_u {
                            p2_store_f32(
                                &mut output,
                                i,
                                0,
                                p2_load_f32(&input, off as usize + i, qdt),
                            );
                        }
                        write_vram(dst, &output);
                    }
                }
                for b in 0..b_u {
                    for h in 0..nh_u {
                        for qi in 0..sq_u {
                            let tile_row = (b * nh_u + h) * sq_u + qi;
                            let qi = qi + start as usize;
                            let row = (b * nh_u + h) * full_sq as usize + qi;
                            let o_base = row * hd_u;
                            let mut delta = 0.0f32;
                            for d in 0..hd_u {
                                delta += p2_load_f32(&gob, (go_off as usize) + o_base + d, qdt)
                                    * p2_load_f32(&ob, (o_off as usize) + o_base + d, qdt);
                            }
                            let lse_q = p2_load_f32(&lb, (l_off as usize) + row, 0);
                            let row_base = tile_row * sk_u;
                            let p_base = if qdt != sdt { 2 * row_base } else { row_base };
                            if lse_q.is_infinite() && lse_q.is_sign_negative() {
                                for ki in 0..sk_u {
                                    p2_store_f32(&mut pbuf, p_base + ki, qdt, 0.0);
                                    p2_store_f32(&mut sbuf, row_base + ki, sdt, 0.0);
                                }
                                continue;
                            }
                            for ki in 0..sk_u {
                                let mut p = 0.0f32;
                                let mut ds = 0.0f32;
                                if flash_unmasked(qi, ki, sm, win as usize) {
                                    let mut ok = true;
                                    let mut bv = 0.0f32;
                                    if let Some(ref bb) = bias_buf {
                                        let bi = (b_off as usize)
                                            + b * (bb_st as usize)
                                            + h * (bh_st as usize)
                                            + qi * (bq_st as usize)
                                            + ki * (bk_st as usize);
                                        bv = p2_load_f32(bb, bi, bdt);
                                        if bv.is_infinite() && bv.is_sign_negative() {
                                            ok = false;
                                        }
                                    }
                                    if ok {
                                        let sc = p2_load_f32(&sbuf, row_base + ki, sdt) + bv;
                                        if !(sc.is_infinite() && sc.is_sign_negative()) {
                                            let dp = p2_load_f32(&dpbuf, row_base + ki, sdt);
                                            p = (sc - lse_q).exp();
                                            ds = p * (dp - delta);
                                        }
                                    }
                                }
                                p2_store_f32(&mut pbuf, p_base + ki, qdt, p);
                                p2_store_f32(&mut sbuf, row_base + ki, sdt, ds);
                            }
                        }
                    }
                }
                write_vram(pp, &pbuf);
                write_vram(sp, &sbuf);
            }
            true
        }
        "fire_cuda_ce_ext_bwd_p3" => {
            // SAFETY: Matches `fire_cuda_ce_ext_bwd_p3` 16-arg ABI.
            let Some((
                gop,
                lp,
                tp,
                vcp,
                glp,
                go_off,
                l_off,
                t_off,
                rows,
                vocab,
                ign,
                smooth,
                ext_scale,
                rmode,
                is_i64,
                dt,
            )) = (|| unsafe {
                Some((
                    read_arg::<u64>(params, 0)?,
                    read_arg::<u64>(params, 1)?,
                    read_arg::<u64>(params, 2)?,
                    read_arg::<u64>(params, 3)?,
                    read_arg::<u64>(params, 4)?,
                    read_arg::<u64>(params, 5)?,
                    read_arg::<u64>(params, 6)?,
                    read_arg::<u64>(params, 7)?,
                    read_arg::<u64>(params, 8)?,
                    read_arg::<u64>(params, 9)?,
                    read_arg::<i64>(params, 10)?,
                    read_arg::<f32>(params, 11)?,
                    read_arg::<f32>(params, 12)?,
                    read_arg::<u32>(params, 13)?,
                    read_arg::<i32>(params, 14)?,
                    read_arg::<i32>(params, 15)?,
                ))
            })()
            else {
                return true;
            };
            if let (Some(gob), Some(lb), Some(tb)) =
                (clone_vram(gop), clone_vram(lp), clone_vram(tp))
            {
                let valid_count = if rmode == 1 && vcp != 0 {
                    clone_vram(vcp)
                        .and_then(|vb| {
                            vb.get(0..8).map(|s| {
                                u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                            })
                        })
                        .unwrap_or(0)
                } else {
                    1
                };
                let (r_u, v_u) = (rows as usize, vocab as usize);
                let eb = if dt == 0 { 4 } else { 2 };
                let mut gl = vec![0u8; r_u * v_u * eb];
                for r in 0..r_u {
                    let t_pos = (t_off as usize) + r;
                    let target = if is_i64 != 0 {
                        tb.get(t_pos * 8..t_pos * 8 + 8).map_or(ign, |s| {
                            i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
                        })
                    } else {
                        tb.get(t_pos * 4..t_pos * 4 + 4).map_or(ign, |s| {
                            i64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                        })
                    };
                    if target == ign
                        || target < 0
                        || (target as usize) >= v_u
                        || (rmode == 1 && valid_count == 0)
                    {
                        continue;
                    }
                    let in_base = (l_off as usize) + r * v_u;
                    let mut row_max = f32::NEG_INFINITY;
                    for c in 0..v_u {
                        let v = p2_load_f32(&lb, in_base + c, dt);
                        if v.is_nan() || row_max.is_nan() {
                            row_max = f32::NAN;
                        } else if v > row_max {
                            row_max = v;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for c in 0..v_u {
                        sum_exp += (p2_load_f32(&lb, in_base + c, dt) - row_max).exp();
                    }
                    let row_scale = match rmode {
                        0 => p2_load_f32(&gob, (go_off as usize) + r, dt) * ext_scale,
                        1 => {
                            (p2_load_f32(&gob, go_off as usize, dt) / (valid_count as f32))
                                * ext_scale
                        }
                        _ => p2_load_f32(&gob, go_off as usize, dt) * ext_scale,
                    };
                    let inv_sum = 1.0 / sum_exp;
                    let smooth_w = smooth / (v_u as f32);
                    let target_w = 1.0 - smooth;
                    let target_u = target as usize;
                    for c in 0..v_u {
                        let z = p2_load_f32(&lb, in_base + c, dt);
                        let p = (z - row_max).exp() * inv_sum;
                        let q = if c == target_u {
                            smooth_w + target_w
                        } else {
                            smooth_w
                        };
                        p2_store_f32(&mut gl, r * v_u + c, dt, row_scale * (p - q));
                    }
                }
                write_vram(glp, &gl);
            }
            true
        }
        _ => false,
    }
}
