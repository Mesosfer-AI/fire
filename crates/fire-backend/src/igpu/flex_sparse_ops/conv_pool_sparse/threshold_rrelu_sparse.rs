use fire_types::{DType, FireError, FireResult, Shape};

use crate::dispatch_surface::checked_out_bytes;
use crate::igpu::ffi::ClMem;
use crate::igpu::flex_sparse_kernels::{
    w14_float_dtype_code, BSR_SPMM_FP64_SRC, BSR_SPMM_SRC, RRELU_FP64_SRC, RRELU_SRC,
    SAMPLED_ADDMM_CSR_FP64_SRC, SAMPLED_ADDMM_CSR_SRC, SEMI_STRUCTURED_2_4_MM_FP64_SRC,
    SEMI_STRUCTURED_2_4_MM_SRC, THRESHOLD_SRC, VALIDATE_CROW_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use super::super::validate_igpu_view;

impl IgpuContext {
    /// Executes native OpenCL `threshold(x, threshold, value)` forward pass (`x <= threshold ? value : x`)
    /// across `F32`, `F16`, `BF16`, `FP8`, and pure-bit exact IEEE-754 `F64` (zero `cl_khr_fp64` required).
    pub fn run_threshold_fwd(
        &self,
        x: TensorView<'_>,
        threshold: f64,
        value: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "threshold_fwd";
        if !threshold.is_finite() || !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: threshold ({threshold}) and value ({value}) must be finite"
            )));
        }
        let dtype_code = w14_float_dtype_code(x.dtype)?;
        let _ = validate_igpu_view(&x, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "threshold_fwd numel")?;

        if x.dtype == DType::F64 {
            let thresh_bits = threshold.to_bits();
            let val_bits = value.to_bits();
            let (cu, hit) = self.launch_cached_kernel(
                "w14_threshold_f64_bits_fwd",
                THRESHOLD_SRC,
                &[numel],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, x_mem)?;
                    ctx.set_arg_mem(kh, 1, out_mem)?;
                    ctx.set_arg_u32(kh, 2, x_off)?;
                    ctx.set_arg_u32(kh, 3, n_u32)?;
                    ctx.set_arg_u64(kh, 4, thresh_bits)?;
                    ctx.set_arg_u64(kh, 5, val_bits)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let thresh_f32 = threshold as f32;
        let val_f32 = value as f32;
        let (cu, hit) = self.launch_cached_kernel(
            "w14_threshold_fwd",
            THRESHOLD_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, out_mem)?;
                ctx.set_arg_u32(kh, 2, x_off)?;
                ctx.set_arg_u32(kh, 3, n_u32)?;
                ctx.set_arg_f32(kh, 4, thresh_f32)?;
                ctx.set_arg_f32(kh, 5, val_f32)?;
                ctx.set_arg_i32(kh, 6, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Executes native OpenCL `threshold_backward(grad_out, x, threshold)` (`x <= threshold ? 0 : grad_out`)
    /// across `F32`, `F16`, `BF16`, `FP8`, and pure-bit exact IEEE-754 `F64` (zero `cl_khr_fp64` required).
    pub fn run_threshold_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        threshold: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "threshold_bwd";
        if !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{op}: threshold ({threshold}) must be finite"
            )));
        }
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} != x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out dtype {} != x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let dtype_code = w14_float_dtype_code(x.dtype)?;
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&x, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _gt) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "threshold_bwd numel")?;

        if x.dtype == DType::F64 {
            let thresh_bits = threshold.to_bits();
            let (cu, hit) = self.launch_cached_kernel(
                "w14_threshold_f64_bits_bwd",
                THRESHOLD_SRC,
                &[numel],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, g_mem)?;
                    ctx.set_arg_mem(kh, 1, x_mem)?;
                    ctx.set_arg_mem(kh, 2, out_mem)?;
                    ctx.set_arg_u32(kh, 3, g_off)?;
                    ctx.set_arg_u32(kh, 4, x_off)?;
                    ctx.set_arg_u32(kh, 5, n_u32)?;
                    ctx.set_arg_u64(kh, 6, thresh_bits)
                },
            )?;
            return Ok((out, cu, hit));
        }

        let thresh_f32 = threshold as f32;
        let (cu, hit) = self.launch_cached_kernel(
            "w14_threshold_bwd",
            THRESHOLD_SRC,
            &[numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, g_mem)?;
                ctx.set_arg_mem(kh, 1, x_mem)?;
                ctx.set_arg_mem(kh, 2, out_mem)?;
                ctx.set_arg_u32(kh, 3, g_off)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_f32(kh, 6, thresh_f32)?;
                ctx.set_arg_i32(kh, 7, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn materialize_expanded_noise(
        &self,
        noise: TensorView<'_>,
        target_shape: &Shape,
        op: &str,
    ) -> FireResult<(ClMem, u32, Option<IgpuBuffer>, u64, bool)> {
        let n_buf = validate_igpu_view(&noise, op)?;
        if noise.shape == target_shape && noise.is_contiguous() {
            return Ok((
                require_raw_mem(n_buf)?,
                to_u32(noise.offset, "rrelu noise_off")?,
                None,
                0,
                true,
            ));
        }
        let expanded = noise
            .strides
            .expand(noise.shape, target_shape)
            .map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: noise shape {} is not broadcastable to {target_shape}",
                    noise.shape
                ))
            })?;
        let (mat, cu, hit) = self.strided_copy_any(
            n_buf,
            noise.dtype.byte_size(),
            noise.offset,
            target_shape,
            &expanded,
        )?;
        let mem = require_raw_mem(&mat)?;
        Ok((mem, 0u32, Some(mat), cu, hit))
    }

    /// Executes native OpenCL `rrelu(x, noise)` forward pass (`x <= 0 ? x * noise : x`),
    /// supporting same-shape or broadcastable `noise` across `F32`/`F16`/`BF16`/`FP8`/`F64`.
    pub fn run_rrelu_fwd(
        &self,
        x: TensorView<'_>,
        noise: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "rrelu_fwd";
        let x_code = w14_float_dtype_code(x.dtype)?;
        let n_code = w14_float_dtype_code(noise.dtype)?;
        let _ = validate_igpu_view(&x, op)?;
        let _ = validate_igpu_view(&noise, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = noise.strides.expand(noise.shape, x.shape).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: noise shape {} is not broadcastable to {}",
                    noise.shape, x.shape
                ))
            })?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (n_mem, n_off, _nt, cu_n, hit_n) =
            self.materialize_expanded_noise(noise, x.shape, op)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "rrelu_fwd numel")?;

        let use_fp64 = (x.dtype == DType::F64 || noise.dtype == DType::F64) && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_rrelu_fwd_fp64", RRELU_FP64_SRC)
        } else {
            ("w14_rrelu_fwd", RRELU_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[numel], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, x_mem)?;
            ctx.set_arg_mem(kh, 1, n_mem)?;
            ctx.set_arg_mem(kh, 2, out_mem)?;
            ctx.set_arg_u32(kh, 3, x_off)?;
            ctx.set_arg_u32(kh, 4, n_off)?;
            ctx.set_arg_u32(kh, 5, n_u32)?;
            ctx.set_arg_i32(kh, 6, x_code)?;
            ctx.set_arg_i32(kh, 7, n_code)
        })?;
        Ok((out, cu_n.saturating_add(cu), hit_n && hit))
    }

    /// Executes native OpenCL `rrelu_backward(grad_out, x, noise)` (`x > 0 ? grad_out : grad_out * noise`).
    pub fn run_rrelu_bwd(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        noise: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "rrelu_bwd";
        if grad_out.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} != x shape {}",
                grad_out.shape, x.shape
            )));
        }
        if grad_out.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out dtype {} != x dtype {}",
                grad_out.dtype, x.dtype
            )));
        }
        let x_code = w14_float_dtype_code(x.dtype)?;
        let n_code = w14_float_dtype_code(noise.dtype)?;
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&x, op)?;
        let _ = validate_igpu_view(&noise, op)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            let _ = noise.strides.expand(noise.shape, x.shape).map_err(|_| {
                FireError::ShapeMismatch(format!(
                    "{op}: noise shape {} is not broadcastable to {}",
                    noise.shape, x.shape
                ))
            })?;
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (g_mem, g_off, _gt) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let (n_mem, n_off, _nt, cu_n, hit_n) =
            self.materialize_expanded_noise(noise, x.shape, op)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "rrelu_bwd numel")?;

        let use_fp64 = (x.dtype == DType::F64 || noise.dtype == DType::F64) && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_rrelu_bwd_fp64", RRELU_FP64_SRC)
        } else {
            ("w14_rrelu_bwd", RRELU_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[numel], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, g_mem)?;
            ctx.set_arg_mem(kh, 1, x_mem)?;
            ctx.set_arg_mem(kh, 2, n_mem)?;
            ctx.set_arg_mem(kh, 3, out_mem)?;
            ctx.set_arg_u32(kh, 4, g_off)?;
            ctx.set_arg_u32(kh, 5, x_off)?;
            ctx.set_arg_u32(kh, 6, n_off)?;
            ctx.set_arg_u32(kh, 7, n_u32)?;
            ctx.set_arg_i32(kh, 8, x_code)?;
            ctx.set_arg_i32(kh, 9, n_code)
        })?;
        Ok((out, cu_n.saturating_add(cu), hit_n && hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_crow_on_device(
        &self,
        crow_mem: ClMem,
        crow_off: u32,
        num_rows: usize,
        nnz: usize,
        crow_is_i64: i32,
        require_ends: bool,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let rows_u32 = to_u32(num_rows, "validate_crow num_rows")?;
        let nnz_u32 = to_u32(nnz, "validate_crow nnz")?;
        let req_u32 = u32::from(require_ends);
        let global_sz = num_rows.max(1);
        let (cu, hit) = self.launch_cached_kernel(
            "w14_validate_crow",
            VALIDATE_CROW_SRC,
            &[global_sz],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, err_mem)?;
                ctx.set_arg_u32(kh, 2, crow_off)?;
                ctx.set_arg_u32(kh, 3, rows_u32)?;
                ctx.set_arg_u32(kh, 4, nnz_u32)?;
                ctx.set_arg_i32(kh, 5, crow_is_i64)?;
                ctx.set_arg_u32(kh, 6, req_u32)
            },
        )?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid crow_indices range (must be monotonic within 0..={nnz})"
            )));
        }
        Ok((cu, hit))
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_active_cols_on_device(
        &self,
        crow_mem: ClMem,
        crow_off: u32,
        col_mem: ClMem,
        col_off: u32,
        num_rows: usize,
        nnz: usize,
        k_limit: usize,
        crow_is_i64: i32,
        col_is_i64: i32,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        if num_rows == 0 || nnz == 0 {
            return Ok((0, true));
        }
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let rows_u32 = to_u32(num_rows, "validate_active_cols num_rows")?;
        let nnz_u32 = to_u32(nnz, "validate_active_cols nnz")?;
        let k_u32 = to_u32(k_limit, "validate_active_cols k_limit")?;
        let (cu, hit) = self.launch_cached_kernel(
            "w14_validate_active_cols",
            VALIDATE_CROW_SRC,
            &[nnz],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, col_mem)?;
                ctx.set_arg_mem(kh, 2, err_mem)?;
                ctx.set_arg_u32(kh, 3, crow_off)?;
                ctx.set_arg_u32(kh, 4, col_off)?;
                ctx.set_arg_u32(kh, 5, rows_u32)?;
                ctx.set_arg_u32(kh, 6, nnz_u32)?;
                ctx.set_arg_u32(kh, 7, k_u32)?;
                ctx.set_arg_i32(kh, 8, crow_is_i64)?;
                ctx.set_arg_i32(kh, 9, col_is_i64)
            },
        )?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: block column index out of bounds for k_blocks={k_limit}"
            )));
        }
        Ok((cu, hit))
    }

    /// Executes native OpenCL BSR (Block Sparse Row) SpMM:
    /// `A_bsr[m_blocks * block_r, k_blocks * block_c] @ dense[K, n_cols] -> [m_blocks * block_r, n_cols]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bsr_spmm(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        vals: TensorView<'_>,
        dense: TensorView<'_>,
        m_blocks: usize,
        block_r: usize,
        block_c: usize,
        n_cols: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "bsr_spmm";
        let crow_is_i64 = index_is_i64(crow.dtype, "bsr_spmm crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "bsr_spmm col")?;
        let dtype_code = w14_float_dtype_code(vals.dtype)?;
        if dense.dtype != vals.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: vals dtype {} != dense dtype {}",
                vals.dtype, dense.dtype
            )));
        }
        if crow.shape.rank() != 1 || crow.shape.dims()[0] != m_blocks + 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: crow shape {} must be [m_blocks + 1 = {}]",
                crow.shape,
                m_blocks + 1
            )));
        }
        if col.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: col must be 1D [nnz_blocks], got {}",
                col.shape
            )));
        }
        let nnz_blocks = col.shape.dims()[0];
        if vals.shape.dims() != [nnz_blocks, block_r, block_c] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: vals shape {} must be [{nnz_blocks}, {block_r}, {block_c}]",
                vals.shape
            )));
        }
        if dense.shape.rank() != 2 || dense.shape.dims()[1] != n_cols {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: dense shape {} must be [K, {n_cols}]",
                dense.shape
            )));
        }
        let k_total = dense.shape.dims()[0];
        let k_blocks = if block_c == 0 {
            if k_total != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: block_c == 0 requires K == 0, got K={k_total}"
                )));
            }
            0usize
        } else {
            if !k_total.is_multiple_of(block_c) {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: dense K ({k_total}) must be divisible by block_c ({block_c})"
                )));
            }
            k_total / block_c
        };

        let _ = validate_igpu_view(&crow, op)?;
        let _ = validate_igpu_view(&col, op)?;
        let _ = validate_igpu_view(&vals, op)?;
        let b_buf = validate_igpu_view(&dense, op)?;

        let m_rows = m_blocks
            .checked_mul(block_r)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: M overflow")))?;
        let total = m_rows
            .checked_mul(n_cols)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output numel overflow")))?;

        // `crow` always has length `m_blocks + 1 >= 1`.
        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;

        if total == 0 {
            let (cu_v, hit_v) = self.validate_crow_on_device(
                crow_mem,
                crow_off,
                m_blocks,
                nnz_blocks,
                crow_is_i64,
                false,
                op,
            )?;
            let (cu_c, hit_c) = if m_blocks > 0 && nnz_blocks > 0 {
                let (col_mem, col_off, _colt) = self.ensure_contiguous_igpu(col)?;
                self.validate_active_cols_on_device(
                    crow_mem,
                    crow_off,
                    col_mem,
                    col_off,
                    m_blocks,
                    nnz_blocks,
                    k_blocks,
                    crow_is_i64,
                    col_is_i64,
                    op,
                )?
            } else {
                (0, true)
            };
            return Ok((
                self.pool.alloc_zeroed(0)?,
                cu_v.saturating_add(cu_c),
                hit_v && hit_c,
            ));
        }

        let (col_mem, col_off, _colt) = if nnz_blocks > 0 {
            self.ensure_contiguous_igpu(col)?
        } else {
            (crow_mem, 0u32, None)
        };
        let (val_mem, val_off, _vt) = if vals.shape.checked_numel()? > 0 {
            self.ensure_contiguous_igpu(vals)?
        } else {
            (crow_mem, 0u32, None)
        };
        let (b_mem, b_off, sb_r, sb_c) = if dense.shape.checked_numel()? > 0 {
            (
                require_raw_mem(b_buf)?,
                to_u32(dense.offset, "bsr_spmm b_off")?,
                to_u32(dense.strides.as_slice()[0], "bsr_spmm sb_r")?,
                to_u32(dense.strides.as_slice()[1], "bsr_spmm sb_c")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, vals.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let mb_u32 = to_u32(m_blocks, "bsr_spmm m_blocks")?;
        let kb_u32 = to_u32(k_blocks, "bsr_spmm k_blocks")?;
        let br_u32 = to_u32(block_r, "bsr_spmm block_r")?;
        let bc_u32 = to_u32(block_c, "bsr_spmm block_c")?;
        let n_u32 = to_u32(n_cols, "bsr_spmm n_cols")?;
        let nnzb_u32 = to_u32(nnz_blocks, "bsr_spmm nnz_blocks")?;

        let use_fp64 = vals.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_bsr_spmm_fp64", BSR_SPMM_FP64_SRC)
        } else {
            ("w14_bsr_spmm", BSR_SPMM_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, crow_mem)?;
            ctx.set_arg_mem(kh, 1, col_mem)?;
            ctx.set_arg_mem(kh, 2, val_mem)?;
            ctx.set_arg_mem(kh, 3, b_mem)?;
            ctx.set_arg_mem(kh, 4, out_mem)?;
            ctx.set_arg_mem(kh, 5, err_mem)?;
            ctx.set_arg_u32(kh, 6, crow_off)?;
            ctx.set_arg_u32(kh, 7, col_off)?;
            ctx.set_arg_u32(kh, 8, val_off)?;
            ctx.set_arg_u32(kh, 9, b_off)?;
            ctx.set_arg_u32(kh, 10, sb_r)?;
            ctx.set_arg_u32(kh, 11, sb_c)?;
            ctx.set_arg_u32(kh, 12, mb_u32)?;
            ctx.set_arg_u32(kh, 13, kb_u32)?;
            ctx.set_arg_u32(kh, 14, br_u32)?;
            ctx.set_arg_u32(kh, 15, bc_u32)?;
            ctx.set_arg_u32(kh, 16, n_u32)?;
            ctx.set_arg_u32(kh, 17, nnzb_u32)?;
            ctx.set_arg_i32(kh, 18, crow_is_i64)?;
            ctx.set_arg_i32(kh, 19, col_is_i64)?;
            ctx.set_arg_i32(kh, 20, dtype_code)
        })?;

        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid BSR crow_indices range (must satisfy 0 <= start <= end <= nnz_blocks={nnz_blocks})"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: block column index out of bounds for k_blocks={k_blocks}"
            )));
        }
        Ok((out, cu, hit))
    }

    /// Executes native OpenCL CSR Sampled AddMM:
    /// `out_vals[p] = beta * vals[p] + alpha * (mat1 @ mat2)[row(p), col[p]]`
    /// returning the updated `[nnz]` CSR values buffer with zero atomics and zero CPU fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn run_sampled_addmm_csr(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        vals: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
        beta: f32,
        alpha: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "sampled_addmm_csr";
        let crow_is_i64 = index_is_i64(crow.dtype, "sampled_addmm_csr crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "sampled_addmm_csr col")?;
        let dtype_code = w14_float_dtype_code(vals.dtype)?;
        if mat1.dtype != vals.dtype || mat2.dtype != vals.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: vals ({}), mat1 ({}), and mat2 ({}) dtypes must match",
                vals.dtype, mat1.dtype, mat2.dtype
            )));
        }
        if crow.shape.rank() != 1 || crow.shape.dims()[0] != m + 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: crow shape {} must be [m + 1 = {}]",
                crow.shape,
                m + 1
            )));
        }
        if col.shape.rank() != 1 || vals.shape.rank() != 1 || col.shape.dims() != vals.shape.dims()
        {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: col ({}) and vals ({}) must be 1D with equal nnz",
                col.shape, vals.shape
            )));
        }
        if mat1.shape.dims() != [m, k] || mat2.shape.dims() != [k, n] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: mat1 ({}) must be [{m}, {k}] and mat2 ({}) must be [{k}, {n}]",
                mat1.shape, mat2.shape
            )));
        }

        let nnz = vals.shape.dims()[0];
        let _ = validate_igpu_view(&crow, op)?;
        let _ = validate_igpu_view(&col, op)?;
        let _ = validate_igpu_view(&vals, op)?;
        let m1_buf = validate_igpu_view(&mat1, op)?;
        let m2_buf = validate_igpu_view(&mat2, op)?;

        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;
        let (cu_v, hit_v) =
            self.validate_crow_on_device(crow_mem, crow_off, m, nnz, crow_is_i64, false, op)?;
        if nnz == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, cu_v, hit_v));
        }

        let (col_mem, col_off, _colt) = self.ensure_contiguous_igpu(col)?;
        let (val_mem, val_off, _vt) = self.ensure_contiguous_igpu(vals)?;

        let (m1_mem, m1_off, m1_sr, m1_sc) = if mat1.shape.checked_numel()? > 0 {
            (
                require_raw_mem(m1_buf)?,
                to_u32(mat1.offset, "sampled_addmm mat1_off")?,
                to_u32(mat1.strides.as_slice()[0], "sampled_addmm m1_sr")?,
                to_u32(mat1.strides.as_slice()[1], "sampled_addmm m1_sc")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };
        let (m2_mem, m2_off, m2_sr, m2_sc) = if mat2.shape.checked_numel()? > 0 {
            (
                require_raw_mem(m2_buf)?,
                to_u32(mat2.offset, "sampled_addmm mat2_off")?,
                to_u32(mat2.strides.as_slice()[0], "sampled_addmm m2_sr")?,
                to_u32(mat2.strides.as_slice()[1], "sampled_addmm m2_sc")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(nnz, vals.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let m_u32 = to_u32(m, "sampled_addmm m")?;
        let k_u32 = to_u32(k, "sampled_addmm k")?;
        let n_u32 = to_u32(n, "sampled_addmm n")?;
        let nnz_u32 = to_u32(nnz, "sampled_addmm nnz")?;

        let use_fp64 = vals.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_sampled_addmm_csr_fp64", SAMPLED_ADDMM_CSR_FP64_SRC)
        } else {
            ("w14_sampled_addmm_csr", SAMPLED_ADDMM_CSR_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[nnz], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, crow_mem)?;
            ctx.set_arg_mem(kh, 1, col_mem)?;
            ctx.set_arg_mem(kh, 2, val_mem)?;
            ctx.set_arg_mem(kh, 3, m1_mem)?;
            ctx.set_arg_mem(kh, 4, m2_mem)?;
            ctx.set_arg_mem(kh, 5, out_mem)?;
            ctx.set_arg_mem(kh, 6, err_mem)?;
            ctx.set_arg_u32(kh, 7, crow_off)?;
            ctx.set_arg_u32(kh, 8, col_off)?;
            ctx.set_arg_u32(kh, 9, val_off)?;
            ctx.set_arg_u32(kh, 10, m1_off)?;
            ctx.set_arg_u32(kh, 11, m1_sr)?;
            ctx.set_arg_u32(kh, 12, m1_sc)?;
            ctx.set_arg_u32(kh, 13, m2_off)?;
            ctx.set_arg_u32(kh, 14, m2_sr)?;
            ctx.set_arg_u32(kh, 15, m2_sc)?;
            ctx.set_arg_u32(kh, 16, m_u32)?;
            ctx.set_arg_u32(kh, 17, k_u32)?;
            ctx.set_arg_u32(kh, 18, n_u32)?;
            ctx.set_arg_u32(kh, 19, nnz_u32)?;
            ctx.set_arg_f32(kh, 20, beta)?;
            ctx.set_arg_f32(kh, 21, alpha)?;
            ctx.set_arg_i32(kh, 22, crow_is_i64)?;
            ctx.set_arg_i32(kh, 23, col_is_i64)?;
            ctx.set_arg_i32(kh, 24, dtype_code)
        })?;

        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid CSR crow_indices for m={m}, nnz={nnz}"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: column index out of bounds for n={n}"
            )));
        }
        Ok((out, cu_v.saturating_add(cu), hit_v && hit))
    }

    /// Executes native OpenCL `2:4` semi-structured sparse-dense matrix multiplication:
    /// `out[i, j] = sum_{g=0..K/4} (comp[i, 2g] * rhs[4g + i0, j] + comp[i, 2g + 1] * rhs[4g + i1, j])`
    /// with zero CPU fallback (`cpu_fallback_ops == 0`) across `F32`/`F16`/`BF16`/`FP8`/`F64`.
    pub fn run_semi_structured_2_4_mm(
        &self,
        compressed_values: TensorView<'_>,
        metadata: TensorView<'_>,
        rhs: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "semi_structured_2_4_mm";
        let dtype_code = w14_float_dtype_code(compressed_values.dtype)?;
        if rhs.dtype != compressed_values.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: rhs dtype {} != compressed_values dtype {}",
                rhs.dtype, compressed_values.dtype
            )));
        }
        if metadata.dtype != DType::U8 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: metadata must have U8 dtype, got {}",
                metadata.dtype
            )));
        }
        if !k.is_multiple_of(4) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: trailing dimension K ({k}) must be divisible by 4"
            )));
        }
        let comp_k = k / 2;
        let groups = k / 4;
        if compressed_values.shape.dims() != [m, comp_k] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected compressed_values shape [{m}, {comp_k}], got {}",
                compressed_values.shape
            )));
        }
        if metadata.shape.dims() != [m, groups] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected metadata shape [{m}, {groups}], got {}",
                metadata.shape
            )));
        }
        if rhs.shape.dims() != [k, n] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: expected rhs shape [{k}, {n}], got {}",
                rhs.shape
            )));
        }

        let comp_buf = validate_igpu_view(&compressed_values, op)?;
        let meta_buf = validate_igpu_view(&metadata, op)?;
        let rhs_buf = validate_igpu_view(&rhs, op)?;

        let total = m
            .checked_mul(n)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: output numel overflow")))?;
        let meta_numel = m
            .checked_mul(groups)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: metadata numel overflow")))?;

        if m == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if groups == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(checked_out_bytes(total, compressed_values.dtype, op)?)?,
                0,
                true,
            ));
        }

        let m_mem = require_raw_mem(meta_buf)?;
        let m_off = to_u32(metadata.offset, "semi_structured_2_4_mm m_off")?;
        let m_sr = to_u32(
            metadata.strides.as_slice()[0],
            "semi_structured_2_4_mm m_sr",
        )?;
        let m_sc = to_u32(
            metadata.strides.as_slice()[1],
            "semi_structured_2_4_mm m_sc",
        )?;
        let m_u32 = to_u32(m, "semi_structured_2_4_mm m")?;
        let groups_u32 = to_u32(groups, "semi_structured_2_4_mm groups")?;

        if n == 0 {
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let (cu, hit) = self.launch_cached_kernel(
                "w14_validate_semi_structured_2_4_meta",
                SEMI_STRUCTURED_2_4_MM_SRC,
                &[meta_numel],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, m_mem)?;
                    ctx.set_arg_mem(kh, 1, err_mem)?;
                    ctx.set_arg_u32(kh, 2, m_off)?;
                    ctx.set_arg_u32(kh, 3, m_sr)?;
                    ctx.set_arg_u32(kh, 4, m_sc)?;
                    ctx.set_arg_u32(kh, 5, m_u32)?;
                    ctx.set_arg_u32(kh, 6, groups_u32)
                },
            )?;
            let flag = self.pool.read_u32_scalar(&err_buf)?;
            if flag != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: invalid 2:4 metadata byte (expected upper 4 bits 0 and i0 < i1)"
                )));
            }
            return Ok((self.pool.alloc_zeroed(0)?, cu, hit));
        }

        let c_mem = require_raw_mem(comp_buf)?;
        let c_off = to_u32(compressed_values.offset, "semi_structured_2_4_mm c_off")?;
        let c_sr = to_u32(
            compressed_values.strides.as_slice()[0],
            "semi_structured_2_4_mm c_sr",
        )?;
        let c_sc = to_u32(
            compressed_values.strides.as_slice()[1],
            "semi_structured_2_4_mm c_sc",
        )?;

        let r_mem = require_raw_mem(rhs_buf)?;
        let r_off = to_u32(rhs.offset, "semi_structured_2_4_mm r_off")?;
        let r_sr = to_u32(rhs.strides.as_slice()[0], "semi_structured_2_4_mm r_sr")?;
        let r_sc = to_u32(rhs.strides.as_slice()[1], "semi_structured_2_4_mm r_sc")?;
        let n_u32 = to_u32(n, "semi_structured_2_4_mm n")?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, compressed_values.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let use_fp64 = compressed_values.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            (
                "w14_semi_structured_2_4_mm_fp64",
                SEMI_STRUCTURED_2_4_MM_FP64_SRC,
            )
        } else {
            ("w14_semi_structured_2_4_mm", SEMI_STRUCTURED_2_4_MM_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, c_mem)?;
            ctx.set_arg_mem(kh, 1, m_mem)?;
            ctx.set_arg_mem(kh, 2, r_mem)?;
            ctx.set_arg_mem(kh, 3, out_mem)?;
            ctx.set_arg_mem(kh, 4, err_mem)?;
            ctx.set_arg_u32(kh, 5, c_off)?;
            ctx.set_arg_u32(kh, 6, c_sr)?;
            ctx.set_arg_u32(kh, 7, c_sc)?;
            ctx.set_arg_u32(kh, 8, m_off)?;
            ctx.set_arg_u32(kh, 9, m_sr)?;
            ctx.set_arg_u32(kh, 10, m_sc)?;
            ctx.set_arg_u32(kh, 11, r_off)?;
            ctx.set_arg_u32(kh, 12, r_sr)?;
            ctx.set_arg_u32(kh, 13, r_sc)?;
            ctx.set_arg_u32(kh, 14, m_u32)?;
            ctx.set_arg_u32(kh, 15, groups_u32)?;
            ctx.set_arg_u32(kh, 16, n_u32)?;
            ctx.set_arg_i32(kh, 17, dtype_code)
        })?;

        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: invalid 2:4 metadata byte (expected upper 4 bits 0 and i0 < i1)"
            )));
        }
        Ok((out, cu, hit))
    }
}
