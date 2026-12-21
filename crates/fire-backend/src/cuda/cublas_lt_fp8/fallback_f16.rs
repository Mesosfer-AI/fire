//! On-device FP16 cuBLAS and standalone NVRTC fallback paths for CUDA FP8 `scaled_mm`.

use std::ffi::c_void;

use fire_types::{DType, FireError, FireResult, Shape, Strides};

use super::plan_cache_exec::ScaleSource;
use crate::cuda::cublas::CublasGemmParams;
use crate::cuda::kernels::{cuda_float_dtype_code, CUDA_SCALED_MM_SRC};
use crate::cuda::{CudaBuffer, CudaContext};
use crate::{BinaryOp, StorageBuffer, TensorView};

/// 2D thread-block tile size matching `fire_cuda_scaled_mm`.
const TILE_2D: u32 = 16;

impl CudaContext {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_scaled_mm_f16_cublas_fallback(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scales: &ScaleSource<'_>,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        m: usize,
        k: usize,
        n: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let a_f16 = self.run_cast_dtype(a, DType::F16)?;

        let b_s = b.strides.as_slice();
        let (b_f16, trans_b, ldb) = if b_s[0] == 1 && b_s[1] == k && k > 1 {
            // Column-major contiguous `b` is a row-major `[N, K]` buffer; cast contiguously.
            let bt_shape = Shape::new(&[n, k]);
            let bt_strides = Strides::new(&[k, 1]);
            let bt_view = TensorView {
                buf: b.buf,
                shape: &bt_shape,
                strides: &bt_strides,
                offset: b.offset,
                dtype: b.dtype,
            };
            (self.run_cast_dtype(bt_view, DType::F16)?, true, k)
        } else {
            (self.run_cast_dtype(b, DType::F16)?, false, n)
        };

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: output numel overflow")))?;

        match *scales {
            ScaleSource::Host(sa, sb) => {
                let alpha = sa * sb;
                let direct_out = bias.is_none() && matches!(out_dtype, DType::F32 | DType::F16);
                let c_dtype = if direct_out { out_dtype } else { DType::F32 };
                let c_bytes = out_numel
                    .checked_mul(c_dtype.byte_size())
                    .ok_or_else(|| FireError::OutOfBounds(format!("{op}: C byte size overflow")))?;
                let mut c_buf = self.pool.alloc_uninit(c_bytes)?;
                self.cublas_gemm_row_major_mixed_c(
                    &a_f16,
                    &b_f16,
                    &mut c_buf,
                    CublasGemmParams {
                        batch_count: 1,
                        m,
                        n,
                        k,
                        a_offset: 0,
                        b_offset: 0,
                        c_offset: 0,
                        trans_a: false,
                        trans_b,
                        lda: k,
                        ldb,
                        ldc: n,
                        stride_a: 0,
                        stride_b: 0,
                        stride_c: 0,
                        alpha,
                        beta: 0.0,
                        dtype: DType::F16,
                    },
                    c_dtype,
                )?;
                if direct_out {
                    return Ok(c_buf);
                }
                let c_f32 = match bias {
                    Some(bv) => self.add_bias_f32(c_buf, bv, m, n)?,
                    None => c_buf,
                };
                self.cast_f32_to_out_dtype(c_f32, m, n, out_dtype)
            }
            ScaleSource::Device { a_view, b_view, .. } => {
                let c_bytes = out_numel
                    .checked_mul(4)
                    .ok_or_else(|| FireError::OutOfBounds(format!("{op}: C byte size overflow")))?;
                let mut c_f32 = self.pool.alloc_uninit(c_bytes)?;
                self.cublas_gemm_row_major_mixed_c(
                    &a_f16,
                    &b_f16,
                    &mut c_f32,
                    CublasGemmParams {
                        batch_count: 1,
                        m,
                        n,
                        k,
                        a_offset: 0,
                        b_offset: 0,
                        c_offset: 0,
                        trans_a: false,
                        trans_b,
                        lda: k,
                        ldb,
                        ldc: n,
                        stride_a: 0,
                        stride_b: 0,
                        stride_c: 0,
                        alpha: 1.0,
                        beta: 0.0,
                        dtype: DType::F16,
                    },
                    DType::F32,
                )?;
                let mut scaled_f32 =
                    self.scale_f32_by_device_scales(c_f32, a_view, b_view, m, n)?;
                if let Some(bv) = bias {
                    scaled_f32 = self.add_bias_f32(scaled_f32, bv, m, n)?;
                }
                self.cast_f32_to_out_dtype(scaled_f32, m, n, out_dtype)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_fire_cuda_scaled_mm(
        &self,
        a: TensorView<'_>,
        a_buf: &CudaBuffer,
        b: TensorView<'_>,
        b_buf: &CudaBuffer,
        scale_a: f32,
        scale_b: f32,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        m: usize,
        k: usize,
        n: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: output numel overflow")))?;
        let out_bytes = out_numel
            .checked_mul(out_dtype.byte_size())
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output byte size overflow")))?;
        let out = self.pool.alloc_uninit(out_bytes)?;

        let mut a_dt = cuda_float_dtype_code(a.dtype)?;
        let mut b_dt = cuda_float_dtype_code(b.dtype)?;
        let mut out_dt = cuda_float_dtype_code(out_dtype)?;

        let (bias_owned, mut bias_ptr, mut bias_off, mut bias_dt, mut has_bias) = match bias {
            Some(bv) => {
                if bv.is_contiguous() {
                    if let Ok(code) = cuda_float_dtype_code(bv.dtype) {
                        let bbuf = self.require_scaled_mm_cuda_buf(&bv, op, "bias")?;
                        (
                            None,
                            bbuf.device_ptr(),
                            u64::try_from(bv.offset).map_err(|_| {
                                FireError::InvalidArgument(format!("{op}: bias_off overflows u64"))
                            })?,
                            code,
                            1i32,
                        )
                    } else {
                        let cast_b = self.run_cast_dtype(bv, DType::F32)?;
                        let ptr = cast_b.device_ptr();
                        (Some(cast_b), ptr, 0u64, 0i32, 1i32)
                    }
                } else {
                    let cast_b = self.run_cast_dtype(bv, DType::F32)?;
                    let ptr = cast_b.device_ptr();
                    (Some(cast_b), ptr, 0u64, 0i32, 1i32)
                }
            }
            None => (None, 0u64, 0u64, 0i32, 0i32),
        };

        let a_s = a.strides.as_slice();
        let b_s = b.strides.as_slice();
        let mut a_ptr = if k > 0 { a_buf.device_ptr() } else { 0u64 };
        let mut b_ptr = if k > 0 { b_buf.device_ptr() } else { 0u64 };
        let mut out_ptr = out.device_ptr();
        let mut a_off = u64::try_from(a.offset)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: a_off overflows u64")))?;
        let mut a_s0 = u64::try_from(a_s[0])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: a_s0 overflows u64")))?;
        let mut a_s1 = u64::try_from(a_s[1])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: a_s1 overflows u64")))?;
        let mut b_off = u64::try_from(b.offset)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: b_off overflows u64")))?;
        let mut b_s0 = u64::try_from(b_s[0])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: b_s0 overflows u64")))?;
        let mut b_s1 = u64::try_from(b_s[1])
            .map_err(|_| FireError::InvalidArgument(format!("{op}: b_s1 overflows u64")))?;
        let mut m_u32 = u32::try_from(m)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: m ({m}) overflows u32")))?;
        let mut k_u32 = u32::try_from(k)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: k ({k}) overflows u32")))?;
        let mut n_u32 = u32::try_from(n)
            .map_err(|_| FireError::InvalidArgument(format!("{op}: n ({n}) overflows u32")))?;
        let mut sa = scale_a;
        let mut sb = scale_b;

        let grid = [n_u32.div_ceil(TILE_2D), m_u32.div_ceil(TILE_2D), 1];
        let mut args: [*mut c_void; 21] = [
            (&mut a_ptr as *mut u64).cast(),
            (&mut b_ptr as *mut u64).cast(),
            (&mut bias_ptr as *mut u64).cast(),
            (&mut out_ptr as *mut u64).cast(),
            (&mut a_off as *mut u64).cast(),
            (&mut a_s0 as *mut u64).cast(),
            (&mut a_s1 as *mut u64).cast(),
            (&mut b_off as *mut u64).cast(),
            (&mut b_s0 as *mut u64).cast(),
            (&mut b_s1 as *mut u64).cast(),
            (&mut bias_off as *mut u64).cast(),
            (&mut m_u32 as *mut u32).cast(),
            (&mut k_u32 as *mut u32).cast(),
            (&mut n_u32 as *mut u32).cast(),
            (&mut sa as *mut f32).cast(),
            (&mut sb as *mut f32).cast(),
            (&mut a_dt as *mut i32).cast(),
            (&mut b_dt as *mut i32).cast(),
            (&mut bias_dt as *mut i32).cast(),
            (&mut out_dt as *mut i32).cast(),
            (&mut has_bias as *mut i32).cast(),
        ];
        // SAFETY: All non-null buffers belong to `self.pool` with validated bounds (`bias_owned`
        // stays alive across the launch); `a_ptr`/`b_ptr` are never dereferenced when `k == 0`;
        // `bias_ptr` is only dereferenced when `has_bias != 0`; `args` matches `fire_cuda_scaled_mm`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_scaled_mm",
                CUDA_SCALED_MM_SRC,
                &[],
                grid,
                [TILE_2D, TILE_2D, 1],
                0,
                &mut args,
            )?;
        }
        drop(bias_owned);
        Ok(out)
    }

    pub(super) fn cast_f32_to_out_dtype(
        &self,
        buf: CudaBuffer,
        m: usize,
        n: usize,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        if out_dtype == DType::F32 {
            return Ok(buf);
        }
        let sh = Shape::new(&[m, n]);
        let st = Strides::contiguous(&sh);
        let sb = StorageBuffer::Cuda(buf);
        let view = TensorView {
            buf: &sb,
            shape: &sh,
            strides: &st,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_cast_dtype(view, out_dtype)
    }

    pub(super) fn add_bias_f32(
        &self,
        c_f32: CudaBuffer,
        bias: TensorView<'_>,
        m: usize,
        n: usize,
    ) -> FireResult<CudaBuffer> {
        let out_shape = Shape::new(&[m, n]);
        let out_strides = Strides::contiguous(&out_shape);
        let c_sb = StorageBuffer::Cuda(c_f32);
        let c_view = TensorView {
            buf: &c_sb,
            shape: &out_shape,
            strides: &out_strides,
            offset: 0,
            dtype: DType::F32,
        };
        if bias.dtype == DType::F32 {
            return self.run_binary_broadcast(BinaryOp::Add, c_view, bias, &out_shape);
        }
        let bias_f32 = self.run_cast_dtype(bias, DType::F32)?;
        let b_shape = Shape::new(&[n]);
        let b_strides = Strides::contiguous(&b_shape);
        let b_sb = StorageBuffer::Cuda(bias_f32);
        let b_view = TensorView {
            buf: &b_sb,
            shape: &b_shape,
            strides: &b_strides,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_binary_broadcast(BinaryOp::Add, c_view, b_view, &out_shape)
    }

    pub(super) fn add_bias_post_gemm(
        &self,
        out: CudaBuffer,
        bias: TensorView<'_>,
        m: usize,
        n: usize,
        out_dtype: DType,
    ) -> FireResult<CudaBuffer> {
        if out_dtype == DType::F32 {
            return self.add_bias_f32(out, bias, m, n);
        }
        let out_shape = Shape::new(&[m, n]);
        let out_strides = Strides::contiguous(&out_shape);
        let out_sb = StorageBuffer::Cuda(out);
        let out_view = TensorView {
            buf: &out_sb,
            shape: &out_shape,
            strides: &out_strides,
            offset: 0,
            dtype: out_dtype,
        };
        if bias.dtype == out_dtype {
            return self.run_binary_broadcast(BinaryOp::Add, out_view, bias, &out_shape);
        }
        let out_f32 = self.run_cast_dtype(out_view, DType::F32)?;
        let added_f32 = self.add_bias_f32(out_f32, bias, m, n)?;
        self.cast_f32_to_out_dtype(added_f32, m, n, out_dtype)
    }

    pub(super) fn scale_f32_by_device_scales(
        &self,
        c_f32: CudaBuffer,
        scale_a: TensorView<'_>,
        scale_b: TensorView<'_>,
        m: usize,
        n: usize,
    ) -> FireResult<CudaBuffer> {
        let s1 = Shape::new(&[1]);
        let st1 = Strides::contiguous(&s1);
        let sa_1d = TensorView {
            buf: scale_a.buf,
            shape: &s1,
            strides: &st1,
            offset: scale_a.offset,
            dtype: DType::F32,
        };
        let sb_1d = TensorView {
            buf: scale_b.buf,
            shape: &s1,
            strides: &st1,
            offset: scale_b.offset,
            dtype: DType::F32,
        };
        let scale_ab = self.run_binary_broadcast(BinaryOp::Mul, sa_1d, sb_1d, &s1)?;
        let scale_ab_sb = StorageBuffer::Cuda(scale_ab);
        let scale_ab_view = TensorView {
            buf: &scale_ab_sb,
            shape: &s1,
            strides: &st1,
            offset: 0,
            dtype: DType::F32,
        };
        let out_shape = Shape::new(&[m, n]);
        let out_strides = Strides::contiguous(&out_shape);
        let c_sb = StorageBuffer::Cuda(c_f32);
        let c_view = TensorView {
            buf: &c_sb,
            shape: &out_shape,
            strides: &out_strides,
            offset: 0,
            dtype: DType::F32,
        };
        self.run_binary_broadcast(BinaryOp::Mul, c_view, scale_ab_view, &out_shape)
    }
}
