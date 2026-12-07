#![forbid(unsafe_code)]
//! Wave 12 OpenCL 3.0 iGPU host wrappers (`cpu_fallback_ops == 0` for all native iGPU dtypes)
//! for complex inverse hyperbolic math, reductions (`logsumexp`/`amax`/`amin`/`prod`/`count_nonzero`),
//! analytical reduction backwards, fused ternary arithmetic (`addcmul`/`addcdiv`), 3D `cross`,
//! and `fill_diagonal`.
//!
//! Zero `unsafe` code and zero panics in production paths.

use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::reduce::reduce_output_shape;
use crate::dispatch_surface::{
    axis_layout, checked_out_bytes, validate_addcmul_addcdiv, validate_amax_amin_backward,
    validate_complex_inv_hyperbolic, validate_cross, validate_fill_diagonal_layout,
    validate_prod_backward,
};
use crate::igpu::ffi::ClMem;
use crate::igpu::kernels::float_or_fp8_dtype_code;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::surface_kernels::{
    is_igpu_surface_float, surface_scalar_dtype_code, SURFACE_ADDCMUL_ADDCDIV_SRC,
    SURFACE_AMAX_AMIN_SRC, SURFACE_COMPLEX_INV_HYPERBOLIC_SRC, SURFACE_COUNT_NONZERO_SRC,
    SURFACE_CROSS_SRC, SURFACE_FILL_DIAGONAL_SRC, SURFACE_LOGSUMEXP_SRC, SURFACE_PROD_SRC,
};
use crate::igpu::{require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds, IgpuContext};
use crate::TensorView;

/// Maps native iGPU integer or `Bool` dtypes to their OpenCL surface kernel code
/// (`3=I32, 4=I8, 5=U8, 6=Bool, 7=I64, 11=I16, 12=U16, 13=U32, 14=U64`), rejecting
/// floating-point and complex dtypes.
#[inline]
fn surface_int_or_bool_dtype_code(dtype: DType) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(3),
        DType::I8 => Ok(4),
        DType::U8 => Ok(5),
        DType::Bool => Ok(6),
        DType::I64 => Ok(7),
        DType::I16 => Ok(11),
        DType::U16 => Ok(12),
        DType::U32 => Ok(13),
        DType::U64 => Ok(14),
        other => Err(FireError::DTypeMismatch(format!(
            "OpenCL iGPU integer/bool surface kernel requires I64, U64, I32, U32, I16, U16, I8, U8, or Bool, got {other}"
        ))),
    }
}

impl IgpuContext {
    /// Materializes a non-empty view expanded to `out_shape` on iGPU without host fallback.
    fn ensure_expanded_contiguous_igpu(
        &self,
        view: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(ClMem, u32, Option<IgpuBuffer>, u64, bool)> {
        let src_buf = require_igpu_buf(&view)?;
        let elem_size = view.dtype.byte_size();
        let expanded = view.strides.expand(view.shape, out_shape)?;
        validate_view_bounds(view.offset, out_shape, &expanded, elem_size, src_buf.len())?;
        if view.shape == out_shape && view.is_contiguous() {
            Ok((
                require_raw_mem(src_buf)?,
                to_u32(view.offset, "surface expanded offset")?,
                None,
                0,
                true,
            ))
        } else {
            let (mat, cu, hit) =
                self.strided_copy_any(src_buf, elem_size, view.offset, out_shape, &expanded)?;
            let mem = require_raw_mem(&mat)?;
            Ok((mem, 0u32, Some(mat), cu, hit))
        }
    }

    fn surface_fill_float(
        &self,
        numel: usize,
        dtype: DType,
        val: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = checked_out_bytes(numel, dtype, "surface_fill_float")?;
        if val.to_bits() == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "surface_fill_float numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "surface_fill_f32",
            SURFACE_LOGSUMEXP_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_f32(k, 2, val)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn surface_fill_int(
        &self,
        numel: usize,
        dtype: DType,
        val: i64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = surface_int_or_bool_dtype_code(dtype)?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let out_bytes = checked_out_bytes(numel, dtype, "surface_fill_int")?;
        if val == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "surface_fill_int numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "surface_fill_i64",
            SURFACE_LOGSUMEXP_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_i64(k, 2, val)?;
                ctx.set_arg_i32(k, 3, dtype_code)
            },
        )?;
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 1. Complex Inverse Hyperbolic (`acosh`, `asinh`, `atanh` on Complex64)
    // ========================================================================

    pub(crate) fn run_complex_inv_hyperbolic(
        &self,
        op: u32,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_complex_inv_hyperbolic(op, &x)?;
        if x.dtype != DType::Complex64 {
            return Err(FireError::DTypeMismatch(format!(
                "OpenCL iGPU complex_inv_hyperbolic natively supports Complex64, got {}",
                x.dtype
            )));
        }
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_out_bytes(
            numel,
            DType::Complex64,
            "complex_inv_hyperbolic",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "complex_inv_hyperbolic numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "surface_complex_inv_hyperbolic_c64",
            SURFACE_COMPLEX_INV_HYPERBOLIC_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, op)
            },
        )?;
        drop(_x_tmp);
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 2. LogSumExp
    // ========================================================================

    pub(crate) fn run_logsumexp(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        if axis_len == 0 {
            return self.surface_fill_float(out_numel, x.dtype, f32::NEG_INFINITY);
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, "logsumexp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "logsumexp outer")?;
        let axis_u32 = to_u32(axis_len, "logsumexp axis_len")?;
        let inner_u32 = to_u32(inner, "logsumexp inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "surface_logsumexp_f32",
            SURFACE_LOGSUMEXP_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, axis_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_i32(k, 6, dtype_code)
            },
        )?;
        drop(_x_tmp);
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 3 & 4. Amax / Amin
    // ========================================================================

    pub(crate) fn run_amax_amin(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
        is_max: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = if is_max { "amax" } else { "amin" };
        let is_float = is_igpu_surface_float(x.dtype);
        let dtype_code = if is_float {
            float_or_fp8_dtype_code(x.dtype)?
        } else {
            surface_int_or_bool_dtype_code(x.dtype)?
        };
        let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
        if x.shape.dims()[dim] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: expected reduction dim {dim} to have non-zero size for shape {}",
                x.shape
            )));
        }
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, op)?;
        let axis_u32 = to_u32(axis_len, op)?;
        let inner_u32 = to_u32(inner, op)?;
        let is_max_u32 = u32::from(is_max);

        let (cu, hit) = if is_float {
            self.launch_cached_kernel(
                "surface_amax_amin_f32",
                SURFACE_AMAX_AMIN_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, outer_u32)?;
                    ctx.set_arg_u32(k, 4, axis_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_u32(k, 6, is_max_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        } else {
            self.launch_cached_kernel(
                "surface_amax_amin_i64",
                SURFACE_AMAX_AMIN_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, outer_u32)?;
                    ctx.set_arg_u32(k, 4, axis_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_u32(k, 6, is_max_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        };
        drop(_x_tmp);
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 5. Amax / Amin Backward (Even Tie-Splitting)
    // ========================================================================

    pub(crate) fn run_amax_amin_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_amax_amin_backward(&grad_out, &x, &y, dim)?;
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        let x_numel = x.shape.checked_numel()?;
        if x_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let slices = outer.checked_mul(inner).ok_or_else(|| {
            FireError::InvalidArgument("amax_amin_backward: slice count overflow".into())
        })?;
        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (y_mem, y_off, _y_tmp) = self.ensure_contiguous_igpu(y)?;
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(x_numel, x.dtype, "amax_amin_backward")?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "amax_amin_backward outer")?;
        let axis_u32 = to_u32(axis_len, "amax_amin_backward axis_len")?;
        let inner_u32 = to_u32(inner, "amax_amin_backward inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "surface_amax_amin_bwd_f32",
            SURFACE_AMAX_AMIN_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, y_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, g_off)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, y_off)?;
                ctx.set_arg_u32(k, 7, outer_u32)?;
                ctx.set_arg_u32(k, 8, axis_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        drop(_y_tmp);
        drop(_x_tmp);
        drop(_g_tmp);
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 6. Prod Forward
    // ========================================================================

    pub(crate) fn run_prod(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_float = is_igpu_surface_float(x.dtype);
        let dtype_code = if is_float {
            float_or_fp8_dtype_code(x.dtype)?
        } else {
            surface_int_or_bool_dtype_code(x.dtype)?
        };
        let out_shape = reduce_output_shape(x.shape, dim, keepdim)?;
        let out_numel = out_shape.checked_numel()?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        if axis_len == 0 {
            if is_float {
                return self.surface_fill_float(out_numel, x.dtype, 1.0f32);
            }
            return self.surface_fill_int(out_numel, x.dtype, 1i64);
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, x.dtype, "prod")?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "prod outer")?;
        let axis_u32 = to_u32(axis_len, "prod axis_len")?;
        let inner_u32 = to_u32(inner, "prod inner")?;

        let (cu, hit) = if is_float {
            self.launch_cached_kernel(
                "surface_prod_f32",
                SURFACE_PROD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, outer_u32)?;
                    ctx.set_arg_u32(k, 4, axis_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?
        } else {
            self.launch_cached_kernel(
                "surface_prod_i64",
                SURFACE_PROD_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, outer_u32)?;
                    ctx.set_arg_u32(k, 4, axis_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_i32(k, 6, dtype_code)
                },
            )?
        };
        drop(_x_tmp);
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 7. Prod Backward (Zero-Safe O(K) Prefix-Suffix Product)
    // ========================================================================

    pub(crate) fn run_prod_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_prod_backward(&grad_out, &x, dim)?;
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        let x_numel = x.shape.checked_numel()?;
        if x_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (outer, axis_len, inner) = axis_layout(x.shape, dim)?;
        let slices = outer.checked_mul(inner).ok_or_else(|| {
            FireError::InvalidArgument("prod_backward: slice count overflow".into())
        })?;
        let (g_mem, g_off, _g_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(x_numel, x.dtype, "prod_backward")?)?;
        let out_mem = require_raw_mem(&out)?;
        let prefix_bytes = checked_out_bytes(x_numel, DType::F32, "prod_backward prefix")?;
        let prefix_buf = self.pool.alloc_uninit(prefix_bytes)?;
        let prefix_mem = require_raw_mem(&prefix_buf)?;
        let outer_u32 = to_u32(outer, "prod_backward outer")?;
        let axis_u32 = to_u32(axis_len, "prod_backward axis_len")?;
        let inner_u32 = to_u32(inner, "prod_backward inner")?;

        let (cu, hit) = self.launch_cached_kernel(
            "surface_prod_bwd_f32",
            SURFACE_PROD_SRC,
            &[slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, g_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, prefix_mem)?;
                ctx.set_arg_u32(k, 4, g_off)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, axis_u32)?;
                ctx.set_arg_u32(k, 8, inner_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;
        drop(prefix_buf);
        drop(_x_tmp);
        drop(_g_tmp);
        Ok((out, cu, hit))
    }

    // ========================================================================
    // 8. Count Nonzero (Axis or Global, Outputting I64)
    // ========================================================================

    pub(crate) fn run_count_nonzero(
        &self,
        x: TensorView<'_>,
        dim: Option<usize>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = surface_scalar_dtype_code(x.dtype)?;
        match dim {
            None => {
                let numel = x.shape.checked_numel()?;
                if numel == 0 {
                    return Ok((self.pool.alloc_zeroed(DType::I64.byte_size())?, 0, true));
                }
                let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
                let out = self.pool.alloc_uninit(DType::I64.byte_size())?;
                let out_mem = require_raw_mem(&out)?;
                let n_u32 = to_u32(numel, "count_nonzero numel")?;
                let wg = self.reduce_wg_size(numel);
                let (cu, hit) = self.launch_cached_kernel(
                    "surface_count_nonzero_all",
                    SURFACE_COUNT_NONZERO_SRC,
                    &[wg],
                    Some(&[wg]),
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, n_u32)?;
                        ctx.set_arg_i32(k, 4, dtype_code)
                    },
                )?;
                drop(_x_tmp);
                Ok((out, cu, hit))
            }
            Some(d) => {
                let out_shape = reduce_output_shape(x.shape, d, false)?;
                let out_numel = out_shape.checked_numel()?;
                if out_numel == 0 {
                    return Ok((self.pool.alloc_zeroed(0)?, 0, true));
                }
                let out_bytes = checked_out_bytes(out_numel, DType::I64, "count_nonzero")?;
                let (outer, axis_len, inner) = axis_layout(x.shape, d)?;
                if axis_len == 0 {
                    return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
                }

                let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
                let out = self.pool.alloc_uninit(out_bytes)?;
                let out_mem = require_raw_mem(&out)?;
                let outer_u32 = to_u32(outer, "count_nonzero outer")?;
                let axis_u32 = to_u32(axis_len, "count_nonzero axis_len")?;
                let inner_u32 = to_u32(inner, "count_nonzero inner")?;

                let (cu, hit) = self.launch_cached_kernel(
                    "surface_count_nonzero_axis",
                    SURFACE_COUNT_NONZERO_SRC,
                    &[out_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, outer_u32)?;
                        ctx.set_arg_u32(k, 4, axis_u32)?;
                        ctx.set_arg_u32(k, 5, inner_u32)?;
                        ctx.set_arg_i32(k, 6, dtype_code)
                    },
                )?;
                drop(_x_tmp);
                Ok((out, cu, hit))
            }
        }
    }

    // ========================================================================
    // 9 & 10. Addcmul / Addcdiv
    // ========================================================================

    pub(crate) fn run_addcmul_addcdiv(
        &self,
        input: TensorView<'_>,
        tensor1: TensorView<'_>,
        tensor2: TensorView<'_>,
        value: f64,
        is_div: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = if is_div { "addcdiv" } else { "addcmul" };
        let out_shape = validate_addcmul_addcdiv(&input, &tensor1, &tensor2, is_div)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (in_mem, in_off, _in_tmp, cu0, hit0) =
            self.ensure_expanded_contiguous_igpu(input, &out_shape)?;
        let (t1_mem, t1_off, _t1_tmp, cu1, hit1) =
            self.ensure_expanded_contiguous_igpu(tensor1, &out_shape)?;
        let (t2_mem, t2_off, _t2_tmp, cu2, hit2) =
            self.ensure_expanded_contiguous_igpu(tensor2, &out_shape)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, input.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, op)?;
        let is_div_u32 = u32::from(is_div);

        let (cu3, hit3) = if input.dtype == DType::Complex64 {
            let val_f32 = value as f32;
            self.launch_cached_kernel(
                "surface_addcmul_addcdiv_c64",
                SURFACE_ADDCMUL_ADDCDIV_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, in_mem)?;
                    ctx.set_arg_mem(k, 1, t1_mem)?;
                    ctx.set_arg_mem(k, 2, t2_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, in_off)?;
                    ctx.set_arg_u32(k, 5, t1_off)?;
                    ctx.set_arg_u32(k, 6, t2_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_f32(k, 8, val_f32)?;
                    ctx.set_arg_u32(k, 9, is_div_u32)
                },
            )?
        } else if is_igpu_surface_float(input.dtype) {
            let dtype_code = float_or_fp8_dtype_code(input.dtype)?;
            let val_f32 = value as f32;
            self.launch_cached_kernel(
                "surface_addcmul_addcdiv_f32",
                SURFACE_ADDCMUL_ADDCDIV_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, in_mem)?;
                    ctx.set_arg_mem(k, 1, t1_mem)?;
                    ctx.set_arg_mem(k, 2, t2_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, in_off)?;
                    ctx.set_arg_u32(k, 5, t1_off)?;
                    ctx.set_arg_u32(k, 6, t2_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_f32(k, 8, val_f32)?;
                    ctx.set_arg_u32(k, 9, is_div_u32)?;
                    ctx.set_arg_i32(k, 10, dtype_code)
                },
            )?
        } else {
            let dtype_code = surface_int_or_bool_dtype_code(input.dtype)?;
            let val_i64 = if input.dtype == DType::U64 && value >= 0.0 {
                (value as u64) as i64
            } else {
                (value as i128) as i64
            };
            self.launch_cached_kernel(
                "surface_addcmul_i64",
                SURFACE_ADDCMUL_ADDCDIV_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, in_mem)?;
                    ctx.set_arg_mem(k, 1, t1_mem)?;
                    ctx.set_arg_mem(k, 2, t2_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, in_off)?;
                    ctx.set_arg_u32(k, 5, t1_off)?;
                    ctx.set_arg_u32(k, 6, t2_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_i64(k, 8, val_i64)?;
                    ctx.set_arg_i32(k, 9, dtype_code)
                },
            )?
        };
        drop(_t2_tmp);
        drop(_t1_tmp);
        drop(_in_tmp);
        Ok((out, cu0 + cu1 + cu2 + cu3, hit0 && hit1 && hit2 && hit3))
    }

    // ========================================================================
    // 11. Cross Product
    // ========================================================================

    pub(crate) fn run_cross(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let out_shape = validate_cross(&a, &b, dim)?;
        let numel = out_shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (outer, _axis_len, inner) = axis_layout(&out_shape, dim)?;
        let slices = outer
            .checked_mul(inner)
            .ok_or_else(|| FireError::InvalidArgument("cross: slice count overflow".into()))?;
        let (a_mem, a_off, _a_tmp, cu0, hit0) =
            self.ensure_expanded_contiguous_igpu(a, &out_shape)?;
        let (b_mem, b_off, _b_tmp, cu1, hit1) =
            self.ensure_expanded_contiguous_igpu(b, &out_shape)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, a.dtype, "cross")?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "cross outer")?;
        let inner_u32 = to_u32(inner, "cross inner")?;

        let (cu2, hit2) = if a.dtype == DType::Complex64 {
            self.launch_cached_kernel(
                "surface_cross_c64",
                SURFACE_CROSS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, outer_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)
                },
            )?
        } else if is_igpu_surface_float(a.dtype) {
            let dtype_code = float_or_fp8_dtype_code(a.dtype)?;
            self.launch_cached_kernel(
                "surface_cross_f32",
                SURFACE_CROSS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, outer_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        } else {
            let dtype_code = surface_int_or_bool_dtype_code(a.dtype)?;
            self.launch_cached_kernel(
                "surface_cross_i64",
                SURFACE_CROSS_SRC,
                &[slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, outer_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        };
        drop(_b_tmp);
        drop(_a_tmp);
        Ok((out, cu0 + cu1 + cu2, hit0 && hit1 && hit2))
    }

    // ========================================================================
    // 12. Fill Diagonal
    // ========================================================================

    pub(crate) fn run_fill_diagonal(
        &self,
        x: TensorView<'_>,
        fill_value: f64,
        wrap: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let (n_diag, diag_stride) = validate_fill_diagonal_layout(x.shape, wrap)?;
        let dtype_code = surface_scalar_dtype_code(x.dtype)?;
        let numel = x.shape.checked_numel()?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (out, cu0, hit0) = self.materialize_contiguous(x)?.ok_or_else(|| {
            FireError::BackendUnavailable(
                "fill_diagonal: iGPU contiguous materialization unavailable".into(),
            )
        })?;
        if n_diag == 0 {
            return Ok((out, cu0, hit0));
        }

        let out_mem = require_raw_mem(&out)?;
        let n_diag_u32 = to_u32(n_diag, "fill_diagonal n_diag")?;
        let diag_stride_i64 = i64::try_from(diag_stride).map_err(|_| {
            FireError::InvalidArgument(format!(
                "fill_diagonal: diag_stride {diag_stride} exceeds i64::MAX"
            ))
        })?;
        let val_f32 = fill_value as f32;
        let val_i64 = if x.dtype == DType::Bool {
            i64::from(fill_value != 0.0)
        } else if x.dtype == DType::U64 {
            (fill_value as u64) as i64
        } else {
            fill_value as i64
        };

        let (cu1, hit1) = self.launch_cached_kernel(
            "surface_fill_diagonal_any",
            SURFACE_FILL_DIAGONAL_SRC,
            &[n_diag],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_diag_u32)?;
                ctx.set_arg_i64(k, 2, diag_stride_i64)?;
                ctx.set_arg_f32(k, 3, val_f32)?;
                ctx.set_arg_i64(k, 4, val_i64)?;
                ctx.set_arg_i32(k, 5, dtype_code)
            },
        )?;
        Ok((out, cu0 + cu1, hit0 && hit1))
    }
}
