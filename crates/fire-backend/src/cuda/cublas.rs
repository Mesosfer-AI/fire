//! Row-major cuBLAS GEMM parameter validation, FP16/BF16 fallback casting, and batched
//! `cublasGemmEx` / `cublasGemmStridedBatchedEx` / `cublasSgemmStridedBatched` launchers.

use std::ffi::{c_int, c_void};

use fire_types::{DType, FireError, FireResult};

use super::async_rt;
use super::driver::{
    cu_check, cublas_check, CublasStatus, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT,
    CUBLAS_GEMM_DEFAULT_TENSOR_OP, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_STATUS_SUCCESS, CUDA_R_16BF,
    CUDA_R_16F, CUDA_R_32F,
};
use super::kernels_moe_dtype17::{cuda_wave13_dtype17_code, CUDA_WAVE13_RENORM_LP_SRC};
use super::{CudaBuffer, CudaContext};

/// Row-major (optionally batched and/or transposed) GEMM descriptor for
/// [`CudaContext::cublas_gemm_row_major`]:
/// `C[b] = alpha * opA(A[b]) @ opB(B[b]) + beta * C[b]` for `b in 0..batch_count`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CublasGemmParams {
    pub batch_count: usize,
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a_offset: usize,
    pub b_offset: usize,
    pub c_offset: usize,
    pub trans_a: bool,
    pub trans_b: bool,
    /// Row-major leading dimension of `A`: `>= k` if `!trans_a`, `>= m` if `trans_a`.
    pub lda: usize,
    /// Row-major leading dimension of `B`: `>= n` if `!trans_b`, `>= k` if `trans_b`.
    pub ldb: usize,
    /// Row-major leading dimension of `C`: `>= n`.
    pub ldc: usize,
    /// Batch stride of `A` in elements (`0` broadcasts a single matrix across all batches).
    pub stride_a: i64,
    /// Batch stride of `B` in elements (`0` broadcasts a single matrix across all batches).
    pub stride_b: i64,
    /// Batch stride of `C` in elements (must be `>= m * ldc` when `batch_count > 1`).
    pub stride_c: i64,
    pub alpha: f32,
    pub beta: f32,
    /// Matrix element dtype (`DType::F32`, `DType::F16`, or `DType::BF16`).
    pub dtype: DType,
}

#[allow(clippy::too_many_arguments)]
fn checked_batched_matrix_span(
    batch_count: usize,
    rows: usize,
    cols: usize,
    ld: usize,
    offset: usize,
    stride: i64,
    elem_bytes: usize,
    buf_len: usize,
    label: &str,
) -> FireResult<usize> {
    let stride_u = usize::try_from(stride).map_err(|_| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major invalid negative or out-of-range stride_{label}={stride}"
        ))
    })?;
    if batch_count == 0 || rows == 0 || cols == 0 {
        return Ok(0);
    }
    if ld < cols {
        return Err(FireError::InvalidArgument(format!(
            "cublas_gemm_row_major leading dimension for {label} too small: ld={ld} < cols={cols}"
        )));
    }
    let single_span = (rows - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(cols))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "cublas_gemm_row_major {label} matrix span overflows usize ({rows}x{cols}, ld={ld})"
            ))
        })?;
    let batch_span = (batch_count - 1)
        .checked_mul(stride_u)
        .and_then(|v| v.checked_add(single_span))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "cublas_gemm_row_major {label} batched span overflows usize (batch={batch_count}, stride={stride})"
            ))
        })?;
    let end_elem = offset.checked_add(batch_span).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major {label} end element overflows usize (offset={offset}, span={batch_span})"
        ))
    })?;
    let req_bytes = end_elem.checked_mul(elem_bytes).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major {label} byte size overflows usize ({end_elem} * {elem_bytes})"
        ))
    })?;
    if buf_len < req_bytes {
        return Err(FireError::ShapeMismatch(format!(
            "cublas_gemm_row_major buffer {label} too small: got {buf_len} bytes, need {req_bytes} bytes"
        )));
    }
    Ok(batch_span)
}

fn checked_device_ptr_at(
    base: u64,
    elem_offset: usize,
    elem_bytes: usize,
    label: &str,
) -> FireResult<u64> {
    if base == 0 {
        return Err(FireError::InvalidArgument(format!(
            "cublas_gemm_row_major received null device pointer for {label}"
        )));
    }
    let byte_off = elem_offset
        .checked_mul(elem_bytes)
        .and_then(|b| u64::try_from(b).ok())
        .ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "cublas_gemm_row_major byte offset overflows u64 for {label}"
            ))
        })?;
    base.checked_add(byte_off).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "cublas_gemm_row_major device pointer overflows u64 for {label}"
        ))
    })
}

impl CudaContext {
    fn cast_buffer_slice_into_ptr(
        &self,
        src: &CudaBuffer,
        mut dst_ptr: u64,
        src_offset_elems: usize,
        count_elems: usize,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> FireResult<()> {
        if count_elems == 0 {
            return Ok(());
        }
        let mut src_ptr = src.device_ptr();
        let mut meta_ptr = 0u64;
        let mut src_off = u64::try_from(src_offset_elems).map_err(|_| {
            FireError::InvalidArgument("cast_buffer_slice_into_ptr offset overflows u64".into())
        })?;
        let mut n_u64 = u64::try_from(count_elems).map_err(|_| {
            FireError::InvalidArgument("cast_buffer_slice_into_ptr count overflows u64".into())
        })?;
        let mut rank_u32 = 1u32;
        let mut contig_i32 = 1i32;
        let mut src_dt = cuda_wave13_dtype17_code(src_dtype);
        let mut dst_dt = cuda_wave13_dtype17_code(dst_dtype);
        let grid_x = count_elems.div_ceil(256).clamp(1, 65_535) as u32;
        let mut args: [*mut c_void; 9] = [
            (&mut src_ptr as *mut u64).cast(),
            (&mut dst_ptr as *mut u64).cast(),
            (&mut meta_ptr as *mut u64).cast(),
            (&mut src_off as *mut u64).cast(),
            (&mut n_u64 as *mut u64).cast(),
            (&mut rank_u32 as *mut u32).cast(),
            (&mut contig_i32 as *mut i32).cast(),
            (&mut src_dt as *mut i32).cast(),
            (&mut dst_dt as *mut i32).cast(),
        ];
        // SAFETY: `src_ptr` and `dst_ptr` are validated live device addresses in `self.pool`,
        // `is_contig == 1` never dereferences `meta_ptr`, and `args` matches `cast_17dtype_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "cast_17dtype_kernel",
                CUDA_WAVE13_RENORM_LP_SRC,
                &[],
                [grid_x, 1, 1],
                [256, 1, 1],
                0,
                &mut args,
            )?;
        }
        Ok(())
    }

    pub(crate) fn cast_buffer_slice_on_device(
        &self,
        src: &CudaBuffer,
        src_offset_elems: usize,
        count_elems: usize,
        src_dtype: DType,
        dst_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        let out_bytes = count_elems
            .checked_mul(dst_dtype.byte_size())
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "cublas_gemm_row_major cast buffer size overflows usize".into(),
                )
            })?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        self.cast_buffer_slice_into_ptr(
            src,
            out.device_ptr(),
            src_offset_elems,
            count_elems,
            src_dtype,
            dst_dtype,
        )?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn cublas_gemm_f16_bf16_device_fallback(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        p: CublasGemmParams,
        c_dtype: DType,
        a_span: usize,
        b_span: usize,
        c_span: usize,
    ) -> FireResult<()> {
        let a_f32 = self.cast_buffer_slice_on_device(a, p.a_offset, a_span, p.dtype, DType::F32)?;
        let same_ab =
            a.device_ptr() == b.device_ptr() && p.a_offset == p.b_offset && a_span == b_span;
        let b_f32_owned = if same_ab {
            None
        } else {
            Some(self.cast_buffer_slice_on_device(b, p.b_offset, b_span, p.dtype, DType::F32)?)
        };
        let b_f32_ref = b_f32_owned.as_ref().unwrap_or(&a_f32);

        if c_dtype == DType::F32 {
            return self.cublas_gemm_row_major(
                &a_f32,
                b_f32_ref,
                c,
                CublasGemmParams {
                    a_offset: 0,
                    b_offset: 0,
                    dtype: DType::F32,
                    ..p
                },
            );
        }

        if p.c_offset == 0 || self.handle.driver.is_live_library() {
            let c_dense_span = p.ldc == p.n
                && (p.batch_count == 1
                    || usize::try_from(p.stride_c).ok() == p.m.checked_mul(p.ldc));
            let mut c_f32 = if p.beta == 0.0 && c_dense_span {
                let bytes = c_span.checked_mul(4).ok_or_else(|| {
                    FireError::InvalidArgument(
                        "cublas_gemm_row_major fallback C size overflows usize".into(),
                    )
                })?;
                self.pool.alloc_uninit(bytes)?
            } else {
                self.cast_buffer_slice_on_device(c, p.c_offset, c_span, p.dtype, DType::F32)?
            };
            self.cublas_gemm_row_major(
                &a_f32,
                b_f32_ref,
                &mut c_f32,
                CublasGemmParams {
                    a_offset: 0,
                    b_offset: 0,
                    c_offset: 0,
                    dtype: DType::F32,
                    ..p
                },
            )?;
            let dst_c_ptr =
                checked_device_ptr_at(c.device_ptr(), p.c_offset, p.dtype.byte_size(), "C")?;
            self.cast_buffer_slice_into_ptr(&c_f32, dst_c_ptr, 0, c_span, DType::F32, p.dtype)
        } else {
            // Mock drivers address VRAM allocations by base pointer in `cast_17dtype_kernel`;
            // cast `0..c_offset+c_span` to preserve prefix elements without touching host memory.
            let c_end = p.c_offset.checked_add(c_span).ok_or_else(|| {
                FireError::InvalidArgument(
                    "cublas_gemm_row_major fallback C end overflows usize".into(),
                )
            })?;
            let mut c_f32 = self.cast_buffer_slice_on_device(c, 0, c_end, p.dtype, DType::F32)?;
            self.cublas_gemm_row_major(
                &a_f32,
                b_f32_ref,
                &mut c_f32,
                CublasGemmParams {
                    a_offset: 0,
                    b_offset: 0,
                    c_offset: p.c_offset,
                    dtype: DType::F32,
                    ..p
                },
            )?;
            self.cast_buffer_slice_into_ptr(&c_f32, c.device_ptr(), 0, c_end, DType::F32, p.dtype)
        }
    }

    /// Computes row-major (optionally batched and/or transposed) GEMM via cuBLAS:
    /// `C[b] = alpha * opA(A[b]) @ opB(B[b]) + beta * C[b]` for `b in 0..p.batch_count`.
    ///
    /// Supports `DType::F32`, `DType::F16`, and `DType::BF16`. When `GemmEx` /
    /// `GemmStridedBatchedEx` is unavailable or rejects a half/bfloat16 compute mode (e.g., `BF16`
    /// on `sm_75`), transparently falls back on-device via `cast_17dtype_kernel` + `F32` cuBLAS.
    pub fn cublas_gemm_row_major(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        p: CublasGemmParams,
    ) -> FireResult<()> {
        self.cublas_gemm_row_major_mixed_c(a, b, c, p, p.dtype)
    }

    /// Computes row-major GEMM with an explicit output buffer dtype `c_dtype` (either `p.dtype` or
    /// `DType::F32` when `p.dtype` is `F16`/`BF16`, enabling native Tensor-Core `F16 -> F32`
    /// outputs without intermediate overflow/underflow).
    pub fn cublas_gemm_row_major_mixed_c(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        p: CublasGemmParams,
        c_dtype: DType,
    ) -> FireResult<()> {
        let Some(cublas_mutex) = &self.cublas else {
            return Err(FireError::BackendUnavailable(
                "cuBLAS library is not loaded on this host".into(),
            ));
        };

        if !a.belongs_to_pool(&self.pool)
            || !b.belongs_to_pool(&self.pool)
            || !c.belongs_to_pool(&self.pool)
        {
            return Err(FireError::DeviceMismatch(format!(
                "cublas_gemm_row_major requires all buffers to belong to cuda:{}'s pool/context",
                self.ordinal
            )));
        }

        let cuda_dtype = match p.dtype {
            DType::F32 => CUDA_R_32F,
            DType::F16 => CUDA_R_16F,
            DType::BF16 => CUDA_R_16BF,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "cublas_gemm_row_major supports F32, F16, and BF16; got {other}"
                )));
            }
        };
        if c_dtype != p.dtype
            && !(matches!(p.dtype, DType::F16 | DType::BF16) && c_dtype == DType::F32)
        {
            return Err(FireError::DTypeMismatch(format!(
                "cublas_gemm_row_major_mixed_c does not support A/B={} with C={}",
                p.dtype, c_dtype
            )));
        }
        let c_cuda_dtype = match c_dtype {
            DType::F32 => CUDA_R_32F,
            DType::F16 => CUDA_R_16F,
            DType::BF16 => CUDA_R_16BF,
            other => {
                return Err(FireError::DTypeMismatch(format!(
                    "cublas_gemm_row_major supports F32, F16, and BF16; got {other}"
                )));
            }
        };
        let elem_bytes = p.dtype.byte_size();
        let c_elem_bytes = c_dtype.byte_size();

        if p.stride_a < 0 || p.stride_b < 0 || p.stride_c < 0 {
            return Err(FireError::InvalidArgument(format!(
                "cublas_gemm_row_major requires non-negative batch strides, got stride_a={}, stride_b={}, stride_c={}",
                p.stride_a, p.stride_b, p.stride_c
            )));
        }

        if p.batch_count == 0 || p.m == 0 || p.n == 0 {
            return Ok(());
        }

        if p.batch_count > 1 {
            let min_stride_c = p.m.checked_mul(p.ldc).ok_or_else(|| {
                FireError::InvalidArgument(format!(
                    "cublas_gemm_row_major m * ldc overflows usize ({} * {})",
                    p.m, p.ldc
                ))
            })?;
            let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                FireError::InvalidArgument(format!(
                    "cublas_gemm_row_major stride_c={} overflows usize",
                    p.stride_c
                ))
            })?;
            if stride_c_u < min_stride_c {
                return Err(FireError::InvalidArgument(format!(
                    "cublas_gemm_row_major stride_c ({stride_c_u}) must be >= m * ldc ({min_stride_c}) when batch_count > 1"
                )));
            }
        }

        let (a_rows, a_cols) = if p.trans_a { (p.k, p.m) } else { (p.m, p.k) };
        let (b_rows, b_cols) = if p.trans_b { (p.n, p.k) } else { (p.k, p.n) };

        let a_span = checked_batched_matrix_span(
            p.batch_count,
            a_rows,
            a_cols,
            p.lda,
            p.a_offset,
            p.stride_a,
            elem_bytes,
            a.len(),
            "A",
        )?;
        let b_span = checked_batched_matrix_span(
            p.batch_count,
            b_rows,
            b_cols,
            p.ldb,
            p.b_offset,
            p.stride_b,
            elem_bytes,
            b.len(),
            "B",
        )?;
        let c_span = checked_batched_matrix_span(
            p.batch_count,
            p.m,
            p.n,
            p.ldc,
            p.c_offset,
            p.stride_c,
            c_elem_bytes,
            c.len(),
            "C",
        )?;

        if p.k == 0 {
            if c.device_ptr() == 0 {
                return Err(FireError::InvalidArgument(
                    "cublas_gemm_row_major received null device pointer for C".into(),
                ));
            }
            if p.beta == 1.0 {
                return self.synchronize();
            }
            let c_dense_from_zero = p.c_offset == 0
                && p.ldc == p.n
                && (p.batch_count == 1 || usize::try_from(p.stride_c).ok() == p.m.checked_mul(p.n));
            if p.beta == 0.0 && c_dense_from_zero {
                let c_bytes = c_span.checked_mul(c_elem_bytes).ok_or_else(|| {
                    FireError::InvalidArgument("cublas_gemm_row_major C bytes overflow".into())
                })?;
                return self.pool.memset_zero(c.device_ptr(), c_bytes);
            }
            let c_end_bytes = p
                .c_offset
                .checked_add(c_span)
                .and_then(|elems| elems.checked_mul(c_elem_bytes))
                .ok_or_else(|| {
                    FireError::InvalidArgument("cublas_gemm_row_major C end bytes overflow".into())
                })?;
            let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                FireError::InvalidArgument("cublas_gemm_row_major stride_c overflows usize".into())
            })?;
            let mut bytes = self.pool.read_dtoh(c.device_ptr(), c_end_bytes)?;
            for bi in 0..p.batch_count {
                let batch_base = p.c_offset + bi * stride_c_u;
                for r in 0..p.m {
                    let row_base = batch_base + r * p.ldc;
                    for col in 0..p.n {
                        let byte_off = (row_base + col) * c_elem_bytes;
                        match c_dtype {
                            DType::F32 => {
                                let dst = &mut bytes[byte_off..byte_off + 4];
                                let out_v = if p.beta == 0.0 {
                                    0.0f32
                                } else {
                                    let arr: [u8; 4] = [dst[0], dst[1], dst[2], dst[3]];
                                    f32::from_le_bytes(arr) * p.beta
                                };
                                dst.copy_from_slice(&out_v.to_le_bytes());
                            }
                            DType::F16 => {
                                let dst = &mut bytes[byte_off..byte_off + 2];
                                let bits = if p.beta == 0.0 {
                                    0u16
                                } else {
                                    let v = DType::f16_bits_to_f32(u16::from_le_bytes([
                                        dst[0], dst[1],
                                    ]));
                                    DType::f32_to_f16_bits(v * p.beta)
                                };
                                dst.copy_from_slice(&bits.to_le_bytes());
                            }
                            DType::BF16 => {
                                let dst = &mut bytes[byte_off..byte_off + 2];
                                let bits = if p.beta == 0.0 {
                                    0u16
                                } else {
                                    let v = DType::bf16_bits_to_f32(u16::from_le_bytes([
                                        dst[0], dst[1],
                                    ]));
                                    DType::f32_to_bf16_bits(v * p.beta)
                                };
                                dst.copy_from_slice(&bits.to_le_bytes());
                            }
                            _ => unreachable!("dtype validated above"),
                        }
                    }
                }
            }
            return self.pool.write_htod(c.device_ptr(), &bytes);
        }

        if p.dtype == DType::BF16
            && self.nvrtc.is_some()
            && self
                .bf16_gemm_ex_unsupported
                .load(std::sync::atomic::Ordering::Relaxed)
        {
            return self
                .cublas_gemm_f16_bf16_device_fallback(a, b, c, p, c_dtype, a_span, b_span, c_span);
        }

        let a_ptr = checked_device_ptr_at(a.device_ptr(), p.a_offset, elem_bytes, "A")?;
        let b_ptr = checked_device_ptr_at(b.device_ptr(), p.b_offset, elem_bytes, "B")?;
        let c_ptr = checked_device_ptr_at(c.device_ptr(), p.c_offset, c_elem_bytes, "C")?;

        let m_i = c_int::try_from(p.m)
            .map_err(|_| FireError::InvalidArgument("cuBLAS m overflows c_int".into()))?;
        let n_i = c_int::try_from(p.n)
            .map_err(|_| FireError::InvalidArgument("cuBLAS n overflows c_int".into()))?;
        let k_i = c_int::try_from(p.k)
            .map_err(|_| FireError::InvalidArgument("cuBLAS k overflows c_int".into()))?;
        let lda_i = c_int::try_from(p.lda.max(1))
            .map_err(|_| FireError::InvalidArgument("cuBLAS lda overflows c_int".into()))?;
        let ldb_i = c_int::try_from(p.ldb.max(1))
            .map_err(|_| FireError::InvalidArgument("cuBLAS ldb overflows c_int".into()))?;
        let ldc_i = c_int::try_from(p.ldc.max(1))
            .map_err(|_| FireError::InvalidArgument("cuBLAS ldc overflows c_int".into()))?;
        let batch_i = c_int::try_from(p.batch_count)
            .map_err(|_| FireError::InvalidArgument("cuBLAS batch_count overflows c_int".into()))?;

        // Row-major `C[M, N] = alpha * opA(A)[M, K] @ opB(B)[K, N] + beta * C[M, N]` equals
        // column-major `C_col[N, M] = alpha * op_first(B_col) @ op_second(A_col) + beta * C_col`.
        let op_first = if p.trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let op_second = if p.trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
        let m_col = n_i;
        let n_col = m_i;
        let k_col = k_i;
        let ld_first = ldb_i;
        let stride_first = p.stride_b;
        let ld_second = lda_i;
        let stride_second = p.stride_a;
        let ldc_col = ldc_i;
        let stride_c = p.stride_c;

        const EX_ATTEMPTS: [(c_int, c_int); 4] = [
            (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
            (CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP),
            (CUDA_R_32F, CUBLAS_GEMM_DEFAULT),
        ];

        // Lock order: `stream` -> `cublas`, synchronizing stream/context so cuBLAS is strictly
        // ordered against driver transfers and custom kernels.
        let stream_guard = self.handle.stream.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = cublas_mutex.lock().unwrap_or_else(|e| e.into_inner());
        self.handle.bind_context()?;

        let cur = async_rt::current_cuda_stream(self.ordinal);
        let cur_raw = cur.raw_handle();
        let is_default = cur.is_default() || cur_raw.is_null();
        let launch_stream = if is_default { *stream_guard } else { cur_raw };
        let stream_id = if is_default { 0 } else { cur.stream_id() };
        let is_capturing = cur.is_capturing();

        state.ensure_stream(*stream_guard, stream_id, launch_stream, is_capturing)?;

        let syms = state.lib.symbols;
        let drain_on_batch_err = || {
            if !is_capturing {
                if syms.cublas_set_stream.is_some() {
                    if !is_default && !launch_stream.is_null() {
                        // SAFETY: Context is bound and `launch_stream` is live; drain prior batches.
                        unsafe {
                            let _ =
                                (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream);
                        }
                    }
                } else {
                    // SAFETY: Context is bound; drain stream-0 prior batches before releasing locks.
                    unsafe {
                        let _ = (self.handle.driver.symbols.cu_ctx_synchronize)();
                    }
                }
            }
        };
        let mut need_f32_fallback: Option<Option<CublasStatus>> = None;

        if p.dtype == DType::F32 {
            if p.batch_count == 1 {
                // SAFETY: Valid cuBLAS handle on bound context; device pointers and bounds checked.
                let status = unsafe {
                    (syms.cublas_sgemm)(
                        state.handle,
                        op_first,
                        op_second,
                        m_col,
                        n_col,
                        k_col,
                        &p.alpha,
                        b_ptr as *const f32,
                        ld_first,
                        a_ptr as *const f32,
                        ld_second,
                        &p.beta,
                        c_ptr as *mut f32,
                        ldc_col,
                    )
                };
                cublas_check(status, "cublasSgemm_v2")?;
            } else if let Some(sgemm_sb) = syms.cublas_sgemm_strided_batched {
                // SAFETY: Valid cuBLAS handle on bound context; all batched bounds validated above.
                let status = unsafe {
                    sgemm_sb(
                        state.handle,
                        op_first,
                        op_second,
                        m_col,
                        n_col,
                        k_col,
                        &p.alpha,
                        b_ptr as *const f32,
                        ld_first,
                        stride_first,
                        a_ptr as *const f32,
                        ld_second,
                        stride_second,
                        &p.beta,
                        c_ptr as *mut f32,
                        ldc_col,
                        stride_c,
                        batch_i,
                    )
                };
                cublas_check(status, "cublasSgemmStridedBatched")?;
            } else {
                let mut ex_done = false;
                if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
                    for (compute_type, algo) in [
                        (CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                        (CUDA_R_32F, CUBLAS_GEMM_DEFAULT),
                    ] {
                        // SAFETY: Valid cuBLAS handle; FP32 scale pointers match FP32 compute type.
                        let status = unsafe {
                            gemm_sb_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                (&p.alpha as *const f32).cast::<c_void>(),
                                b_ptr as *const c_void,
                                CUDA_R_32F,
                                ld_first,
                                stride_first,
                                a_ptr as *const c_void,
                                CUDA_R_32F,
                                ld_second,
                                stride_second,
                                (&p.beta as *const f32).cast::<c_void>(),
                                c_ptr as *mut c_void,
                                CUDA_R_32F,
                                ldc_col,
                                stride_c,
                                batch_i,
                                compute_type,
                                algo,
                            )
                        };
                        if status == CUBLAS_STATUS_SUCCESS {
                            ex_done = true;
                            break;
                        }
                    }
                }
                if !ex_done {
                    let stride_a_u = usize::try_from(p.stride_a).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_a overflows usize".into())
                    })?;
                    let stride_b_u = usize::try_from(p.stride_b).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_b overflows usize".into())
                    })?;
                    let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                        FireError::InvalidArgument("cuBLAS stride_c overflows usize".into())
                    })?;
                    for bi in 0..p.batch_count {
                        let res = (|| -> FireResult<()> {
                            let a_bi = checked_device_ptr_at(
                                a.device_ptr(),
                                p.a_offset + bi * stride_a_u,
                                elem_bytes,
                                "A",
                            )?;
                            let b_bi = checked_device_ptr_at(
                                b.device_ptr(),
                                p.b_offset + bi * stride_b_u,
                                elem_bytes,
                                "B",
                            )?;
                            let c_bi = checked_device_ptr_at(
                                c.device_ptr(),
                                p.c_offset + bi * stride_c_u,
                                elem_bytes,
                                "C",
                            )?;
                            // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                            let status = unsafe {
                                (syms.cublas_sgemm)(
                                    state.handle,
                                    op_first,
                                    op_second,
                                    m_col,
                                    n_col,
                                    k_col,
                                    &p.alpha,
                                    b_bi as *const f32,
                                    ld_first,
                                    a_bi as *const f32,
                                    ld_second,
                                    &p.beta,
                                    c_bi as *mut f32,
                                    ldc_col,
                                )
                            };
                            cublas_check(status, "cublasSgemm_v2")
                        })();
                        if let Err(err) = res {
                            drain_on_batch_err();
                            return Err(err);
                        }
                    }
                }
            }
        } else {
            let mut succeeded = false;
            let mut last_status: Option<CublasStatus> = None;
            let alpha_ptr = (&p.alpha as *const f32).cast::<c_void>();
            let beta_ptr = (&p.beta as *const f32).cast::<c_void>();

            if p.batch_count == 1 {
                if let Some(gemm_ex) = syms.cublas_gemm_ex {
                    for (compute_type, algo) in EX_ATTEMPTS {
                        // SAFETY: Valid cuBLAS handle; FP32 scale pointers match FP32 compute type.
                        let status = unsafe {
                            gemm_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                alpha_ptr,
                                b_ptr as *const c_void,
                                cuda_dtype,
                                ld_first,
                                a_ptr as *const c_void,
                                cuda_dtype,
                                ld_second,
                                beta_ptr,
                                c_ptr as *mut c_void,
                                c_cuda_dtype,
                                ldc_col,
                                compute_type,
                                algo,
                            )
                        };
                        if status == CUBLAS_STATUS_SUCCESS {
                            succeeded = true;
                            break;
                        }
                        last_status = Some(status);
                    }
                } else if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
                    for (compute_type, algo) in EX_ATTEMPTS {
                        // SAFETY: Valid cuBLAS handle; FP32 scale pointers match FP32 compute type.
                        let status = unsafe {
                            gemm_sb_ex(
                                state.handle,
                                op_first,
                                op_second,
                                m_col,
                                n_col,
                                k_col,
                                alpha_ptr,
                                b_ptr as *const c_void,
                                cuda_dtype,
                                ld_first,
                                0,
                                a_ptr as *const c_void,
                                cuda_dtype,
                                ld_second,
                                0,
                                beta_ptr,
                                c_ptr as *mut c_void,
                                c_cuda_dtype,
                                ldc_col,
                                0,
                                1,
                                compute_type,
                                algo,
                            )
                        };
                        if status == CUBLAS_STATUS_SUCCESS {
                            succeeded = true;
                            break;
                        }
                        last_status = Some(status);
                    }
                }
            } else if let Some(gemm_sb_ex) = syms.cublas_gemm_strided_batched_ex {
                for (compute_type, algo) in EX_ATTEMPTS {
                    // SAFETY: Valid cuBLAS handle; all batched bounds and FP32 scales validated.
                    let status = unsafe {
                        gemm_sb_ex(
                            state.handle,
                            op_first,
                            op_second,
                            m_col,
                            n_col,
                            k_col,
                            alpha_ptr,
                            b_ptr as *const c_void,
                            cuda_dtype,
                            ld_first,
                            stride_first,
                            a_ptr as *const c_void,
                            cuda_dtype,
                            ld_second,
                            stride_second,
                            beta_ptr,
                            c_ptr as *mut c_void,
                            c_cuda_dtype,
                            ldc_col,
                            stride_c,
                            batch_i,
                            compute_type,
                            algo,
                        )
                    };
                    if status == CUBLAS_STATUS_SUCCESS {
                        succeeded = true;
                        break;
                    }
                    last_status = Some(status);
                }
            } else if let Some(gemm_ex) = syms.cublas_gemm_ex {
                let mut winning_mode: Option<(c_int, c_int)> = None;
                for (compute_type, algo) in EX_ATTEMPTS {
                    // SAFETY: Valid cuBLAS handle and validated batch-0 pointers.
                    let status = unsafe {
                        gemm_ex(
                            state.handle,
                            op_first,
                            op_second,
                            m_col,
                            n_col,
                            k_col,
                            alpha_ptr,
                            b_ptr as *const c_void,
                            cuda_dtype,
                            ld_first,
                            a_ptr as *const c_void,
                            cuda_dtype,
                            ld_second,
                            beta_ptr,
                            c_ptr as *mut c_void,
                            c_cuda_dtype,
                            ldc_col,
                            compute_type,
                            algo,
                        )
                    };
                    if status == CUBLAS_STATUS_SUCCESS {
                        winning_mode = Some((compute_type, algo));
                        break;
                    }
                    last_status = Some(status);
                }
                if let Some((compute_type, algo)) = winning_mode {
                    let tail_res = (|| -> FireResult<()> {
                        let stride_a_u = usize::try_from(p.stride_a).map_err(|_| {
                            FireError::InvalidArgument("cuBLAS stride_a overflows usize".into())
                        })?;
                        let stride_b_u = usize::try_from(p.stride_b).map_err(|_| {
                            FireError::InvalidArgument("cuBLAS stride_b overflows usize".into())
                        })?;
                        let stride_c_u = usize::try_from(p.stride_c).map_err(|_| {
                            FireError::InvalidArgument("cuBLAS stride_c overflows usize".into())
                        })?;
                        for bi in 1..p.batch_count {
                            let a_bi = checked_device_ptr_at(
                                a.device_ptr(),
                                p.a_offset + bi * stride_a_u,
                                elem_bytes,
                                "A",
                            )?;
                            let b_bi = checked_device_ptr_at(
                                b.device_ptr(),
                                p.b_offset + bi * stride_b_u,
                                elem_bytes,
                                "B",
                            )?;
                            let c_bi = checked_device_ptr_at(
                                c.device_ptr(),
                                p.c_offset + bi * stride_c_u,
                                c_elem_bytes,
                                "C",
                            )?;
                            // SAFETY: Valid cuBLAS handle and validated per-batch device addresses.
                            let status = unsafe {
                                gemm_ex(
                                    state.handle,
                                    op_first,
                                    op_second,
                                    m_col,
                                    n_col,
                                    k_col,
                                    alpha_ptr,
                                    b_bi as *const c_void,
                                    cuda_dtype,
                                    ld_first,
                                    a_bi as *const c_void,
                                    cuda_dtype,
                                    ld_second,
                                    beta_ptr,
                                    c_bi as *mut c_void,
                                    c_cuda_dtype,
                                    ldc_col,
                                    compute_type,
                                    algo,
                                )
                            };
                            cublas_check(status, "cublasGemmEx")?;
                        }
                        Ok(())
                    })();
                    if let Err(err) = tail_res {
                        drain_on_batch_err();
                        return Err(err);
                    }
                    succeeded = true;
                }
            }

            if !succeeded {
                need_f32_fallback = Some(last_status);
            }
        }

        if let Some(last_status) = need_f32_fallback {
            // Release cuBLAS and stream locks BEFORE launching on-device cast + F32 GEMM fallback.
            drop(state);
            drop(stream_guard);
            if self.nvrtc.is_some() {
                // Only latch on missing GemmEx or arch/dtype rejection (`ARCH_MISMATCH=8`,
                // `NOT_SUPPORTED=15`) so transient errors on `sm_80+` never disable native BF16.
                if p.dtype == DType::BF16
                    && c_dtype == DType::BF16
                    && matches!(last_status, None | Some(8) | Some(15))
                {
                    self.bf16_gemm_ex_unsupported
                        .store(true, std::sync::atomic::Ordering::Relaxed);
                }
                return self.cublas_gemm_f16_bf16_device_fallback(
                    a, b, c, p, c_dtype, a_span, b_span, c_span,
                );
            }
            if let Some(st) = last_status {
                return cublas_check(st, "cublasGemmEx");
            }
            return Err(FireError::BackendUnavailable(
                "cuBLAS GemmEx symbol is not available and NVRTC is unavailable for on-device F32 fallback"
                    .into(),
            ));
        }

        if is_capturing {
            Ok(())
        } else if syms.cublas_set_stream.is_some() {
            if is_default {
                // Default-stream cuBLAS shares `*stream_guard` in strict FIFO order with kernels.
                Ok(())
            } else {
                // SAFETY: Non-default user stream synchronizes before releasing locks.
                let post_sync =
                    unsafe { (self.handle.driver.symbols.cu_stream_synchronize)(launch_stream) };
                cu_check(post_sync, "cuStreamSynchronize")
            }
        } else {
            // SAFETY: cuBLAS executed on stream 0; synchronize context before releasing locks.
            let post_sync = unsafe { (self.handle.driver.symbols.cu_ctx_synchronize)() };
            cu_check(post_sync, "cuCtxSynchronize")
        }
    }

    /// Computes row-major `C [m, n] = alpha * (A [m, k] @ B [k, n]) + beta * C` via `cublasSgemm_v2`.
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_sgemm_row_major(
        &self,
        a: &CudaBuffer,
        b: &CudaBuffer,
        c: &mut CudaBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> FireResult<()> {
        self.cublas_gemm_row_major(
            a,
            b,
            c,
            CublasGemmParams {
                batch_count: 1,
                m,
                n,
                k,
                a_offset: 0,
                b_offset: 0,
                c_offset: 0,
                trans_a: false,
                trans_b: false,
                lda: k,
                ldb: n,
                ldc: n,
                stride_a: 0,
                stride_b: 0,
                stride_c: 0,
                alpha,
                beta,
                dtype: DType::F32,
            },
        )
    }
}
