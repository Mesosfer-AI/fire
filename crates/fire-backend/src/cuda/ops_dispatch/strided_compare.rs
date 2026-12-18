//! Strided copy, 17-dtype strided cast, broadcast/scalar comparisons, logical ops, float
//! predicates, broadcast `where`, strided `masked_fill`, `arange`, and parallel axis reductions.

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, ensure_buf_capacity as ensure_buf_cap,
    grid_1d_strided, CudaBufRef as CudaBufRefP2, BLOCK_1D, MAX_GRID_X, MAX_RANK,
};
use crate::cuda::kernels::cuda_float_dtype_code;
use crate::cuda::kernels_core_ext::CudaReduceOp;
use crate::cuda::kernels_moe_dtype17::cuda_wave13_dtype17_code;
use crate::cuda::kernels_nanochat::{Broadcast2Meta, Broadcast3Meta, Strided1Meta};
use crate::cuda::kernels_strided_compare::{
    CUDA_P2_ARANGE_SRC, CUDA_P2_CAST_STRIDED_SRC, CUDA_P2_COMPARE_BROADCAST_SRC,
    CUDA_P2_COMPARE_SCALAR_SRC, CUDA_P2_FLOAT_PRED_SRC, CUDA_P2_LOGICAL_BINARY_SRC,
    CUDA_P2_LOGICAL_UNARY_SRC, CUDA_P2_MASKED_FILL_STRIDED_SRC, CUDA_P2_REDUCE_BLOCK_SRC,
    CUDA_P2_REDUCE_STAGE1_SRC, CUDA_P2_REDUCE_SUM_SQUARES_STRIDED_SRC,
    CUDA_P2_STRIDED_TO_DENSE_SRC, CUDA_P2_WHERE_BROADCAST_SRC,
};
use crate::cuda::nvrtc::PtxCacheHit;
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

pub(super) fn validate_strided_bounds_u(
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
    let always_from_gt = |c: u32| -> u32 {
        if matches!(c, 1 | 4 | 5) {
            4
        } else {
            3
        }
    };
    let always_from_lt = |c: u32| -> u32 {
        if matches!(c, 1..=3) {
            4
        } else {
            3
        }
    };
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

impl CudaContext {
    #[inline]
    pub(super) fn ensure_pool_p2(&self, buf: &CudaBuffer, op: &str, label: &str) -> FireResult<()> {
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
    pub(super) fn require_cuda_buf_p2<'a>(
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

    pub(super) fn ensure_contig_p2<'a>(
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

    // 1. By-Value `rank <= 8` Strided-to-Dense Copy & Cast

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
            && std::env::var_os("FIRE_CUDA_HEAD128_PACK").as_deref()
                != Some(std::ffi::OsStr::new("0"));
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
                if pack_head {
                    "fire_cuda_pack_head128"
                } else {
                    "fire_cuda_strided_to_dense_p2"
                },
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

    // 2. Zero-Fallback Compare, Logical, Predicates, Where, MaskedFill, Arange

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
            && super::training_pointwise::fast_stack_indexing()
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

    // 3. Parallel Warp-Shuffle Block & Two-Stage Multi-Block Axis Reductions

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
}
