use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::igpu::kernels::float_or_fp8_dtype_code;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32, validate_view_bounds,
    IgpuContext,
};
use crate::{ReduceOp, StorageBuffer, TensorView, UnaryOp};

use super::pointwise_scan_src::{
    ATAN2_BWD_SRC, BINARY_HP_BCAST_SRC, BINARY_HP_DENSE_SRC, BINARY_HP_INT_BCAST_SRC,
    CUMPROD_BWD_SRC, FLIP_BYTES_ND_SRC, FLIP_BYTES_SRC, LERP_TENSOR_BCAST_SRC,
    LERP_TENSOR_DENSE_SRC, NAN_TO_NUM_SRC, ONE_HOT_I64_SRC, REPEAT_BYTES_ND_SRC, REPEAT_BYTES_SRC,
    ROLL_AXES_BYTES_ND_SRC, ROLL_AXES_BYTES_SRC, ROLL_FLAT_BYTES_SRC, SCAN_FLOAT_SRC, SCAN_INT_SRC,
    UNARY_BWD_HP_SRC,
};
use super::{checked_dim_product, checked_out_bytes, merge_telemetry, pack_u32_meta};

#[inline]
fn int_hp_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        DType::I16 => Ok(4),
        DType::U16 => Ok(5),
        DType::U32 => Ok(6),
        DType::U64 => Ok(7),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} integer OpenCL kernel requires an integer dtype, got {other}"
        ))),
    }
}

#[inline]
fn scan_int_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 => Ok(0),
        DType::I64 => Ok(1),
        DType::I8 => Ok(2),
        DType::U8 => Ok(3),
        DType::Bool => Ok(4),
        DType::I16 => Ok(5),
        DType::U16 => Ok(6),
        DType::U32 => Ok(7),
        DType::U64 => Ok(8),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} integer OpenCL kernel does not support {other}"
        ))),
    }
}

impl IgpuContext {
    /// Reduces a contiguous `full_buf` of shape `full_shape` (in `DType::F32`) down to `target_shape`
    /// and casts to `out_dtype` natively on iGPU using `run_reduce_dims(ReduceOp::Sum)`.
    fn unbroadcast_f32_to_target(
        &self,
        full_buf: IgpuBuffer,
        full_shape: &Shape,
        target_shape: &Shape,
        out_dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let full_dims = full_shape.dims();
        let tgt_dims = target_shape.dims();
        let pad = full_dims.len().saturating_sub(tgt_dims.len());
        let mut reduce_axes = Vec::new();
        for (i, &fd) in full_dims.iter().enumerate() {
            if i < pad {
                if fd != 1 {
                    reduce_axes.push(i);
                }
            } else if tgt_dims[i - pad] == 1 && fd != 1 {
                reduce_axes.push(i);
            }
        }

        let (reduced_f32, mut cu_acc, mut hit_acc) = if reduce_axes.is_empty() {
            (full_buf, 0u64, true)
        } else {
            let full_strides = Strides::contiguous(full_shape);
            let sb = StorageBuffer::Igpu(full_buf);
            let view = TensorView {
                buf: &sb,
                shape: full_shape,
                strides: &full_strides,
                offset: 0,
                dtype: DType::F32,
            };
            let (_sh, reduced, cu, hit) =
                self.run_reduce_dims(ReduceOp::Sum, view, &reduce_axes, false)?;
            drop(sb);
            (reduced, cu, hit)
        };

        if out_dtype == DType::F32 {
            Ok((reduced_f32, cu_acc, hit_acc))
        } else {
            let (out, cu2, hit2) =
                self.cast_f32_to_float_or_fp8(&reduced_f32, target_shape.numel(), out_dtype)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu2, hit2);
            Ok((out, cu_acc, hit_acc))
        }
    }

    /// Shared launcher for float binary Wave 7 ops (`0=atan2`, `1=fmod`, `2=remainder`, `3=lerp_scalar`).
    fn run_binary_hp_float_impl(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scalar_w: f32,
        op_code: u32,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name} dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_or_fp8_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, op_name)?;

        let dense_same_shape = a.shape == &out_shape
            && b.shape == &out_shape
            && a.is_contiguous()
            && b.is_contiguous();

        if dense_same_shape {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "binary_hp a_off")?;
            let b_off = to_u32(b.offset, "binary_hp b_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "binary_hp_dense_float",
                BINARY_HP_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, a_off)?;
                    ctx.set_arg_u32(k, 4, b_off)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_f32(k, 6, scalar_w)?;
                    ctx.set_arg_u32(k, 7, op_code)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let a_off = to_u32(a.offset, "binary_hp a_off")?;
            let b_off = to_u32(b.offset, "binary_hp b_off")?;
            let rank = to_u32(out_shape.rank(), "binary_hp rank")?;
            let d8 = pack_u32_8(out_shape.dims(), "binary_hp dims")?;
            let as8 = pack_u32_8(a_strides.as_slice(), "binary_hp a_strides")?;
            let bs8 = pack_u32_8(b_strides.as_slice(), "binary_hp b_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "binary_hp_bcast_float",
                BINARY_HP_BCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, a_mem)?;
                    ctx.set_arg_mem(k, 1, b_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, rank)?;
                    ctx.set_arg_u32(k, 5, a_off)?;
                    ctx.set_arg_u32(k, 6, b_off)?;
                    ctx.set_arg_f32(k, 7, scalar_w)?;
                    ctx.set_arg_u32(k, 8, op_code)?;
                    ctx.set_arg_i32(k, 9, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                        ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 8: materialize both expanded views on device, then run dense kernel.
        let (a_mat, cu_a, hit_a) =
            self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
        let (b_mat, cu_b, hit_b) =
            self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
        let (cu_acc, hit_acc) = merge_telemetry(cu_a, hit_a, cu_b, hit_b);
        let a_mem = require_raw_mem(&a_mat)?;
        let b_mem = require_raw_mem(&b_mat)?;
        let (cu_k, hit_k) = self.launch_cached_kernel(
            "binary_hp_dense_float",
            BINARY_HP_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, 0)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_f32(k, 6, scalar_w)?;
                ctx.set_arg_u32(k, 7, op_code)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        drop((a_mat, b_mat));
        let (cu, hit) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Shared launcher for integer `fmod` (`op_code=0`) and `remainder` (`op_code=1`) on iGPU.
    fn run_binary_hp_int_impl(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        op_code: u32,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let int_code = int_hp_code(a.dtype, op_name)?;
        let elem_size = a.dtype.byte_size();
        let out_shape = Shape::broadcast(a.shape, b.shape)?;
        let a_strides = a.strides.expand(a.shape, &out_shape)?;
        let b_strides = b.strides.expand(b.shape, &out_shape)?;

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, &out_shape, &a_strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, &out_shape, &b_strides, elem_size, b_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let div0_buf = self.pool.alloc_zeroed(4)?;
        let div0_mem = require_raw_mem(&div0_buf)?;
        let n_u32 = to_u32(numel, op_name)?;

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_pre, hit_pre) =
            if out_shape.rank() <= 8 {
                (
                    None,
                    None,
                    require_raw_mem(a_buf)?,
                    require_raw_mem(b_buf)?,
                    to_u32(a.offset, "binary_hp_int a_off")?,
                    to_u32(b.offset, "binary_hp_int b_off")?,
                    to_u32(out_shape.rank(), "binary_hp_int rank")?,
                    pack_u32_8(out_shape.dims(), "binary_hp_int dims")?,
                    pack_u32_8(a_strides.as_slice(), "binary_hp_int a_strides")?,
                    pack_u32_8(b_strides.as_slice(), "binary_hp_int b_strides")?,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, elem_size, a.offset, &out_shape, &a_strides)?;
                let (bt, cu_b, hit_b) =
                    self.strided_copy_any(b_buf, elem_size, b.offset, &out_shape, &b_strides)?;
                let (cu_p, hit_p) = merge_telemetry(cu_a, hit_a, cu_b, hit_b);
                let am = require_raw_mem(&at)?;
                let bm = require_raw_mem(&bt)?;
                let mut d8 = [1u32; 8];
                let mut s8 = [1u32; 8];
                d8[0] = n_u32;
                s8[0] = 1;
                (
                    Some(at),
                    Some(bt),
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_p,
                    hit_p,
                )
            };

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "binary_hp_int_bcast",
            BINARY_HP_INT_BCAST_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, div0_mem)?;
                ctx.set_arg_u32(k, 4, n_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, a_off)?;
                ctx.set_arg_u32(k, 7, b_off)?;
                ctx.set_arg_u32(k, 8, op_code)?;
                ctx.set_arg_i32(k, 9, int_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        if self.pool.read_u32_scalar(&div0_buf)? != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: integer division or modulo by zero"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_pre, hit_pre, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs analytical unary backward for all 14 Wave 7 `UnaryOp` variants plus `Relu`/`Abs`/`Gelu`
    /// and `Acosh`/`Asinh`/`Atanh` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`). `saved` is the
    /// forward input tensor `x`.
    pub fn run_unary_backward_hp(
        &self,
        op: UnaryOp,
        grad_out: TensorView<'_>,
        saved: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op_code: u32 = match op {
            UnaryOp::Asin => 0,
            UnaryOp::Acos => 1,
            UnaryOp::Atan => 2,
            UnaryOp::Sinh => 3,
            UnaryOp::Cosh => 4,
            UnaryOp::Erf => 5,
            UnaryOp::Erfc => 6,
            UnaryOp::Expm1 => 7,
            UnaryOp::Log1p => 8,
            UnaryOp::Floor | UnaryOp::Ceil | UnaryOp::Round | UnaryOp::Trunc | UnaryOp::Sign => 9,
            UnaryOp::Relu => 10,
            UnaryOp::Abs => 11,
            UnaryOp::Gelu => 12,
            UnaryOp::Acosh => 13,
            UnaryOp::Asinh => 14,
            UnaryOp::Atanh => 15,
            _ => {
                return Err(FireError::InvalidArgument(format!(
                    "unary_backward_hp does not support {op:?}"
                )));
            }
        };
        let dtype_code = float_or_fp8_dtype_code(saved.dtype)?;
        if grad_out.dtype != saved.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "unary_backward_hp dtype mismatch: grad_out={} vs saved={}",
                grad_out.dtype, saved.dtype
            )));
        }
        if grad_out.shape != saved.shape {
            return Err(FireError::ShapeMismatch(format!(
                "unary_backward_hp shape mismatch: grad_out={} vs saved={}",
                grad_out.shape, saved.shape
            )));
        }

        let elem_size = saved.dtype.byte_size();
        let numel = saved.shape.numel();
        let go_buf = require_igpu_buf(&grad_out)?;
        let s_buf = require_igpu_buf(&saved)?;
        validate_view_bounds(
            grad_out.offset,
            grad_out.shape,
            grad_out.strides,
            elem_size,
            go_buf.len(),
        )?;
        validate_view_bounds(
            saved.offset,
            saved.shape,
            saved.strides,
            elem_size,
            s_buf.len(),
        )?;

        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if op_code == 9 {
            return Ok((
                self.pool.alloc_zeroed(checked_out_bytes(
                    numel,
                    elem_size,
                    "unary_backward_hp",
                )?)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (s_mem, s_off, s_tmp) = self.ensure_contiguous_igpu(saved)?;
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, elem_size, "unary_backward_hp")?)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "unary_bwd_hp numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "unary_bwd_hp_float",
            UNARY_BWD_HP_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, s_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, go_off)?;
                ctx.set_arg_u32(k, 4, s_off)?;
                ctx.set_arg_u32(k, 5, numel_u32)?;
                ctx.set_arg_u32(k, 6, op_code)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        drop((go_tmp, s_tmp));
        Ok((out, cu, hit))
    }

    /// Runs broadcasted `atan2(y, x)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_atan2(
        &self,
        y: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_binary_hp_float_impl(y, x, 0.0, 0, "atan2")
    }

    /// Runs `atan2(y, x)` backward natively on iGPU (`F32`/`F16`/`BF16`/`FP8`), reducing broadcasted
    /// gradients back to `y.shape` and `x.shape` via native OpenCL sum-reduction.
    pub fn run_atan2_backward(
        &self,
        grad_out: TensorView<'_>,
        y: TensorView<'_>,
        x: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        if y.dtype != x.dtype || grad_out.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "atan2_backward dtype mismatch: grad_out={}, y={}, x={}",
                grad_out.dtype, y.dtype, x.dtype
            )));
        }
        let dtype_code = float_or_fp8_dtype_code(y.dtype)?;
        let elem_size = y.dtype.byte_size();
        let out_shape = Shape::broadcast(y.shape, x.shape)?;
        if grad_out.shape != &out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "atan2_backward grad_out shape {} does not match broadcast shape {out_shape}",
                grad_out.shape
            )));
        }

        let go_buf = require_igpu_buf(&grad_out)?;
        let y_buf = require_igpu_buf(&y)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_strides = y.strides.expand(y.shape, &out_shape)?;
        let x_strides = x.strides.expand(x.shape, &out_shape)?;
        validate_view_bounds(
            grad_out.offset,
            grad_out.shape,
            grad_out.strides,
            elem_size,
            go_buf.len(),
        )?;
        validate_view_bounds(y.offset, &out_shape, &y_strides, elem_size, y_buf.len())?;
        validate_view_bounds(x.offset, &out_shape, &x_strides, elem_size, x_buf.len())?;

        let out_numel = out_shape.numel();
        if out_numel == 0 {
            let gy = self.pool.alloc_zeroed(checked_out_bytes(
                y.shape.numel(),
                elem_size,
                "atan2_bwd gy",
            )?)?;
            let gx = self.pool.alloc_zeroed(checked_out_bytes(
                x.shape.numel(),
                elem_size,
                "atan2_bwd gx",
            )?)?;
            return Ok((gy, gx, 0, true));
        }

        let (go_mem, go_off, go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let need_red_y = y.shape != &out_shape;
        let need_red_x = x.shape != &out_shape;
        // Accumulate broadcast intermediates in F32 before sum-reduction to avoid F16/BF16 double-rounding.
        let gy_code = if need_red_y { 0 } else { dtype_code };
        let gx_code = if need_red_x { 0 } else { dtype_code };
        let gy_elem = if need_red_y { 4 } else { elem_size };
        let gx_elem = if need_red_x { 4 } else { elem_size };

        let gy_full =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, gy_elem, "atan2_bwd gy_full")?)?;
        let gx_full =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, gx_elem, "atan2_bwd gx_full")?)?;
        let gy_mem = require_raw_mem(&gy_full)?;
        let gx_mem = require_raw_mem(&gx_full)?;
        let n_u32 = to_u32(out_numel, "atan2_bwd numel")?;

        let (
            y_tmp,
            x_tmp,
            y_mem,
            x_mem,
            y_off,
            x_off,
            rank_u32,
            d8,
            ys8,
            xs8,
            mut cu_acc,
            mut hit_acc,
        ) = if out_shape.rank() <= 8 {
            (
                None,
                None,
                require_raw_mem(y_buf)?,
                require_raw_mem(x_buf)?,
                to_u32(y.offset, "atan2_bwd y_off")?,
                to_u32(x.offset, "atan2_bwd x_off")?,
                to_u32(out_shape.rank(), "atan2_bwd rank")?,
                pack_u32_8(out_shape.dims(), "atan2_bwd dims")?,
                pack_u32_8(y_strides.as_slice(), "atan2_bwd y_strides")?,
                pack_u32_8(x_strides.as_slice(), "atan2_bwd x_strides")?,
                0u64,
                true,
            )
        } else {
            let (yt, cu_y, hit_y) =
                self.strided_copy_any(y_buf, elem_size, y.offset, &out_shape, &y_strides)?;
            let (xt, cu_x, hit_x) =
                self.strided_copy_any(x_buf, elem_size, x.offset, &out_shape, &x_strides)?;
            let (cu_p, hit_p) = merge_telemetry(cu_y, hit_y, cu_x, hit_x);
            let ym = require_raw_mem(&yt)?;
            let xm = require_raw_mem(&xt)?;
            let mut d8 = [1u32; 8];
            let mut s8 = [1u32; 8];
            d8[0] = n_u32;
            s8[0] = 1;
            (
                Some(yt),
                Some(xt),
                ym,
                xm,
                0u32,
                0u32,
                1u32,
                d8,
                s8,
                s8,
                cu_p,
                hit_p,
            )
        };

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "atan2_bwd_float",
            ATAN2_BWD_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, y_mem)?;
                ctx.set_arg_mem(k, 2, x_mem)?;
                ctx.set_arg_mem(k, 3, gy_mem)?;
                ctx.set_arg_mem(k, 4, gx_mem)?;
                ctx.set_arg_u32(k, 5, n_u32)?;
                ctx.set_arg_u32(k, 6, rank_u32)?;
                ctx.set_arg_u32(k, 7, go_off)?;
                ctx.set_arg_u32(k, 8, y_off)?;
                ctx.set_arg_u32(k, 9, x_off)?;
                ctx.set_arg_i32(k, 10, dtype_code)?;
                ctx.set_arg_i32(k, 11, gy_code)?;
                ctx.set_arg_i32(k, 12, gx_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (13 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (21 + i) as u32, ys8[i])?;
                    ctx.set_arg_u32(k, (29 + i) as u32, xs8[i])?;
                }
                Ok(())
            },
        )?;
        (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        drop((go_tmp, y_tmp, x_tmp));

        let gy_out = if need_red_y {
            let (out, cu_r, hit_r) =
                self.unbroadcast_f32_to_target(gy_full, &out_shape, y.shape, y.dtype)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_r, hit_r);
            out
        } else {
            gy_full
        };
        let gx_out = if need_red_x {
            let (out, cu_r, hit_r) =
                self.unbroadcast_f32_to_target(gx_full, &out_shape, x.shape, x.dtype)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_r, hit_r);
            out
        } else {
            gx_full
        };
        Ok((gy_out, gx_out, cu_acc, hit_acc))
    }

    /// Runs broadcasted truncated remainder `fmod(a, b)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints).
    pub fn run_fmod(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "fmod dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        if a.dtype.is_integer() {
            return self.run_binary_hp_int_impl(a, b, 0, "fmod");
        }
        self.run_binary_hp_float_impl(a, b, 0.0, 1, "fmod")
    }

    /// Runs broadcasted PyTorch floored remainder `remainder(a, b)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints).
    pub fn run_remainder(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "remainder dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        if a.dtype.is_integer() {
            return self.run_binary_hp_int_impl(a, b, 1, "remainder");
        }
        self.run_binary_hp_float_impl(a, b, 0.0, 2, "remainder")
    }

    /// Runs broadcasted linear interpolation `lerp(start, end, weight)` with scalar `weight` natively on iGPU.
    pub fn run_lerp_scalar(
        &self,
        start: TensorView<'_>,
        end: TensorView<'_>,
        weight: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_binary_hp_float_impl(start, end, weight, 3, "lerp_scalar")
    }

    /// Runs 3-way broadcasted `lerp(start, end, weight)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_lerp_tensor(
        &self,
        start: TensorView<'_>,
        end: TensorView<'_>,
        weight: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if start.dtype != end.dtype || start.dtype != weight.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "lerp_tensor dtype mismatch: start={}, end={}, weight={}",
                start.dtype, end.dtype, weight.dtype
            )));
        }
        let dtype_code = float_or_fp8_dtype_code(start.dtype)?;
        let elem_size = start.dtype.byte_size();
        let se_shape = Shape::broadcast(start.shape, end.shape)?;
        let out_shape = Shape::broadcast(&se_shape, weight.shape)?;
        let s_strides = start.strides.expand(start.shape, &out_shape)?;
        let e_strides = end.strides.expand(end.shape, &out_shape)?;
        let w_strides = weight.strides.expand(weight.shape, &out_shape)?;

        let s_buf = require_igpu_buf(&start)?;
        let e_buf = require_igpu_buf(&end)?;
        let w_buf = require_igpu_buf(&weight)?;
        validate_view_bounds(start.offset, &out_shape, &s_strides, elem_size, s_buf.len())?;
        validate_view_bounds(end.offset, &out_shape, &e_strides, elem_size, e_buf.len())?;
        validate_view_bounds(
            weight.offset,
            &out_shape,
            &w_strides,
            elem_size,
            w_buf.len(),
        )?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "lerp_tensor")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "lerp_tensor numel")?;

        let all_dense = start.shape == &out_shape
            && end.shape == &out_shape
            && weight.shape == &out_shape
            && start.is_contiguous()
            && end.is_contiguous()
            && weight.is_contiguous();

        if all_dense {
            let s_mem = require_raw_mem(s_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let w_mem = require_raw_mem(w_buf)?;
            let s_off = to_u32(start.offset, "lerp_tensor s_off")?;
            let e_off = to_u32(end.offset, "lerp_tensor e_off")?;
            let w_off = to_u32(weight.offset, "lerp_tensor w_off")?;
            let (cu, hit) = self.launch_cached_kernel(
                "lerp_tensor_dense_float",
                LERP_TENSOR_DENSE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, s_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, s_off)?;
                    ctx.set_arg_u32(k, 5, e_off)?;
                    ctx.set_arg_u32(k, 6, w_off)?;
                    ctx.set_arg_u32(k, 7, n_u32)?;
                    ctx.set_arg_i32(k, 8, dtype_code)
                },
            )?;
            return Ok((out, cu, hit));
        }

        if out_shape.rank() <= 8 {
            let s_mem = require_raw_mem(s_buf)?;
            let e_mem = require_raw_mem(e_buf)?;
            let w_mem = require_raw_mem(w_buf)?;
            let s_off = to_u32(start.offset, "lerp_tensor s_off")?;
            let e_off = to_u32(end.offset, "lerp_tensor e_off")?;
            let w_off = to_u32(weight.offset, "lerp_tensor w_off")?;
            let rank = to_u32(out_shape.rank(), "lerp_tensor rank")?;
            let d8 = pack_u32_8(out_shape.dims(), "lerp_tensor dims")?;
            let ss8 = pack_u32_8(s_strides.as_slice(), "lerp_tensor s_strides")?;
            let es8 = pack_u32_8(e_strides.as_slice(), "lerp_tensor e_strides")?;
            let ws8 = pack_u32_8(w_strides.as_slice(), "lerp_tensor w_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "lerp_tensor_bcast_float",
                LERP_TENSOR_BCAST_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, s_mem)?;
                    ctx.set_arg_mem(k, 1, e_mem)?;
                    ctx.set_arg_mem(k, 2, w_mem)?;
                    ctx.set_arg_mem(k, 3, out_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, rank)?;
                    ctx.set_arg_u32(k, 6, s_off)?;
                    ctx.set_arg_u32(k, 7, e_off)?;
                    ctx.set_arg_u32(k, 8, w_off)?;
                    ctx.set_arg_i32(k, 9, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (18 + i) as u32, ss8[i])?;
                        ctx.set_arg_u32(k, (26 + i) as u32, es8[i])?;
                        ctx.set_arg_u32(k, (34 + i) as u32, ws8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        // Rank > 8: materialize all 3 expanded views on device, then run dense kernel.
        let (s_mat, cu_s, hit_s) =
            self.strided_copy_any(s_buf, elem_size, start.offset, &out_shape, &s_strides)?;
        let (e_mat, cu_e, hit_e) =
            self.strided_copy_any(e_buf, elem_size, end.offset, &out_shape, &e_strides)?;
        let (w_mat, cu_w, hit_w) =
            self.strided_copy_any(w_buf, elem_size, weight.offset, &out_shape, &w_strides)?;
        let (cu_acc, hit_acc) = merge_telemetry(cu_s, hit_s, cu_e, hit_e);
        let (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_w, hit_w);
        let s_mem = require_raw_mem(&s_mat)?;
        let e_mem = require_raw_mem(&e_mat)?;
        let w_mem = require_raw_mem(&w_mat)?;
        let (cu_k, hit_k) = self.launch_cached_kernel(
            "lerp_tensor_dense_float",
            LERP_TENSOR_DENSE_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, s_mem)?;
                ctx.set_arg_mem(k, 1, e_mem)?;
                ctx.set_arg_mem(k, 2, w_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, 0)?;
                ctx.set_arg_u32(k, 5, 0)?;
                ctx.set_arg_u32(k, 6, 0)?;
                ctx.set_arg_u32(k, 7, n_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        drop((s_mat, e_mat, w_mat));
        let (cu, hit) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs `nan_to_num(x, nan, posinf, neginf)` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_nan_to_num(
        &self,
        x: TensorView<'_>,
        nan: f32,
        posinf: f32,
        neginf: f32,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let numel = x.shape.numel();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "nan_to_num")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "nan_to_num numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "nan_to_num_float",
            NAN_TO_NUM_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_f32(k, 4, nan)?;
                ctx.set_arg_f32(k, 5, posinf)?;
                ctx.set_arg_f32(k, 6, neginf)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        drop(x_tmp);
        Ok((out, cu, hit))
    }

    /// Shared scan launcher for `cumsum` (`mode=0`), `cumsum_backward` (`mode=1`), `cumprod` (`mode=2`).
    fn run_scan_impl(
        &self,
        x: TensorView<'_>,
        dim: usize,
        mode: u32,
        op_name: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: dimension {dim} out of range for 0-D scalar"
                )));
            }
            return self.materialize_contiguous_required(x);
        }
        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "{op_name}: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;

        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
        let dims = x.shape.dims();
        let outer = checked_dim_product(&dims[..dim], op_name)?;
        let axis_len = dims[dim];
        let inner = checked_dim_product(&dims[dim + 1..], op_name)?;
        let total_slices = outer.checked_mul(inner).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name}: slice count overflows usize"))
        })?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, op_name)?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "scan outer")?;
        let len_u32 = to_u32(axis_len, "scan axis_len")?;
        let inner_u32 = to_u32(inner, "scan inner")?;
        let _ = to_u32(total_slices, "scan total_slices")?;

        let (cu, hit) = if x.dtype.is_floating_point() {
            let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
            self.launch_cached_kernel(
                "scan_float",
                SCAN_FLOAT_SRC,
                &[total_slices],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, outer_u32)?;
                    ctx.set_arg_u32(k, 4, len_u32)?;
                    ctx.set_arg_u32(k, 5, inner_u32)?;
                    ctx.set_arg_u32(k, 6, mode)?;
                    ctx.set_arg_i32(k, 7, dtype_code)
                },
            )?
        } else {
            let int_code = scan_int_code(x.dtype, op_name)?;
            self.launch_cached_kernel("scan_int", SCAN_INT_SRC, &[total_slices], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, mode)?;
                ctx.set_arg_i32(k, 7, int_code)
            })?
        };
        drop(x_tmp);
        Ok((out, cu, hit))
    }

    /// Runs cumulative sum along `dim` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints/Bool).
    pub fn run_cumsum(&self, x: TensorView<'_>, dim: usize) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_scan_impl(x, dim, 0, "cumsum")
    }

    /// Runs `cumsum` backward (reverse cumulative sum along `dim`) natively on iGPU.
    pub fn run_cumsum_backward(
        &self,
        grad_out: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_scan_impl(grad_out, dim, 1, "cumsum_backward")
    }

    /// Runs cumulative product along `dim` natively on iGPU (`F32`/`F16`/`BF16`/`FP8` and ints/Bool).
    pub fn run_cumprod(
        &self,
        x: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        self.run_scan_impl(x, dim, 2, "cumprod")
    }

    /// Runs zero-safe multi-zero `cumprod` backward along `dim` natively on iGPU (`F32`/`F16`/`BF16`/`FP8`).
    pub fn run_cumprod_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
        if grad_out.dtype != x.dtype || y.dtype != x.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "cumprod_backward dtype mismatch: grad_out={}, x={}, y={}",
                grad_out.dtype, x.dtype, y.dtype
            )));
        }
        if grad_out.shape != x.shape || y.shape != x.shape {
            return Err(FireError::ShapeMismatch(format!(
                "cumprod_backward shape mismatch: grad_out={}, x={}, y={}",
                grad_out.shape, x.shape, y.shape
            )));
        }
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "cumprod_backward: dimension {dim} out of range for 0-D scalar"
                )));
            }
            return self.materialize_contiguous_required(grad_out);
        }
        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "cumprod_backward: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let elem_size = x.dtype.byte_size();
        let go_buf = require_igpu_buf(&grad_out)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_buf = require_igpu_buf(&y)?;
        validate_view_bounds(
            grad_out.offset,
            grad_out.shape,
            grad_out.strides,
            elem_size,
            go_buf.len(),
        )?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        validate_view_bounds(y.offset, y.shape, y.strides, elem_size, y_buf.len())?;

        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (go_mem, go_off, go_tmp) = self.ensure_contiguous_igpu(grad_out)?;
        let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (y_mem, y_off, y_tmp) = self.ensure_contiguous_igpu(y)?;

        let dims = x.shape.dims();
        let outer = checked_dim_product(&dims[..dim], "cumprod_backward")?;
        let axis_len = dims[dim];
        let inner = checked_dim_product(&dims[dim + 1..], "cumprod_backward")?;
        let total_slices = outer.checked_mul(inner).ok_or_else(|| {
            FireError::InvalidArgument("cumprod_backward: slice count overflows usize".into())
        })?;

        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(numel, elem_size, "cumprod_backward")?)?;
        let out_mem = require_raw_mem(&out)?;
        let outer_u32 = to_u32(outer, "cumprod_bwd outer")?;
        let len_u32 = to_u32(axis_len, "cumprod_bwd axis_len")?;
        let inner_u32 = to_u32(inner, "cumprod_bwd inner")?;
        let _ = to_u32(total_slices, "cumprod_bwd total_slices")?;

        let (cu, hit) = self.launch_cached_kernel(
            "cumprod_bwd_float",
            CUMPROD_BWD_SRC,
            &[total_slices],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, y_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, x_off)?;
                ctx.set_arg_u32(k, 6, y_off)?;
                ctx.set_arg_u32(k, 7, outer_u32)?;
                ctx.set_arg_u32(k, 8, len_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_i32(k, 10, dtype_code)
            },
        )?;
        drop((go_tmp, x_tmp, y_tmp));
        Ok((out, cu, hit))
    }

    /// Runs circular `roll(x, shifts, dims)` natively on iGPU for any dtype and rank.
    pub fn run_roll(
        &self,
        x: TensorView<'_>,
        shifts: &[isize],
        dims: Option<&[usize]>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if shifts.is_empty() {
            return Err(FireError::InvalidArgument(
                "roll: shifts cannot be empty".into(),
            ));
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        let numel = x.shape.numel();

        let Some(dim_list) = dims else {
            if shifts.len() != 1 {
                return Err(FireError::InvalidArgument(format!(
                    "roll: dims must be specified when {} shifts are given",
                    shifts.len()
                )));
            }
            if numel == 0 {
                return Ok((self.pool.alloc_zeroed(0)?, 0, true));
            }
            let pos_shift = (shifts[0] as i128).rem_euclid(numel as i128) as usize;
            if pos_shift == 0 {
                return self.materialize_contiguous_required(x);
            }
            let (x_mem, x_off, x_tmp) = self.ensure_contiguous_igpu(x)?;
            let out = self
                .pool
                .alloc_uninit(checked_out_bytes(numel, elem_size, "roll")?)?;
            let out_mem = require_raw_mem(&out)?;
            let n_u32 = to_u32(numel, "roll numel")?;
            let eb_u32 = to_u32(elem_size, "roll elem_bytes")?;
            let sh_u32 = to_u32(pos_shift, "roll shift")?;
            let (cu, hit) = self.launch_cached_kernel(
                "roll_flat_bytes",
                ROLL_FLAT_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, eb_u32)?;
                    ctx.set_arg_u32(k, 5, sh_u32)
                },
            )?;
            drop(x_tmp);
            return Ok((out, cu, hit));
        };

        if shifts.len() != dim_list.len() {
            return Err(FireError::InvalidArgument(format!(
                "roll: shifts length ({}) must match dims length ({})",
                shifts.len(),
                dim_list.len()
            )));
        }

        let rank = x.shape.rank();
        if rank == 0 {
            for &d in dim_list {
                if d != 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "roll: dimension {d} out of range for 0-D scalar"
                    )));
                }
            }
            return self.materialize_contiguous_required(x);
        }

        let shape_dims = x.shape.dims();
        let mut net_shifts = vec![0i128; rank];
        for (&sh, &d) in shifts.iter().zip(dim_list) {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "roll: dimension {d} out of range for shape {}",
                    x.shape
                )));
            }
            net_shifts[d] += sh as i128;
        }
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let pos_shifts: Vec<usize> = shape_dims
            .iter()
            .zip(&net_shifts)
            .map(|(&sz, &sh)| {
                if sz == 0 {
                    0
                } else {
                    sh.rem_euclid(sz as i128) as usize
                }
            })
            .collect();
        if pos_shifts.iter().all(|&s| s == 0) {
            return self.materialize_contiguous_required(x);
        }

        let src_mem = require_raw_mem(x_buf)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "roll")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "roll numel")?;
        let eb_u32 = to_u32(elem_size, "roll elem_bytes")?;
        let rank_u32 = to_u32(rank, "roll rank")?;
        let off_u32 = to_u32(x.offset, "roll src_off")?;

        if rank <= 8 {
            let d8 = pack_u32_8(shape_dims, "roll dims")?;
            let s8 = pack_u32_8(x.strides.as_slice(), "roll strides")?;
            let sh8 = pack_u32_8(&pos_shifts, "roll shifts")?;
            let (cu, hit) = self.launch_cached_kernel(
                "roll_axes_bytes",
                ROLL_AXES_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, s8[i])?;
                        ctx.set_arg_u32(k, (22 + i) as u32, sh8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let meta_bytes =
            pack_u32_meta(&[shape_dims, x.strides.as_slice(), &pos_shifts], "roll_nd")?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (cu, hit) = self.launch_cached_kernel(
            "roll_axes_bytes_nd",
            ROLL_AXES_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((out, cu, hit))
    }

    /// Runs multi-axis `flip(x, dims)` natively on iGPU for any dtype and rank (rejects duplicate dims).
    pub fn run_flip(
        &self,
        x: TensorView<'_>,
        dims: &[usize],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let rank = x.shape.rank();
        let mut flipped = vec![0usize; rank];
        for &d in dims {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "flip: dimension {d} out of range for shape {}",
                    x.shape
                )));
            }
            if flipped[d] != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "flip: duplicate dimension {d}"
                )));
            }
            flipped[d] = 1;
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;

        let numel = x.shape.numel();
        if dims.is_empty() || numel == 0 {
            return self.materialize_contiguous_required(x);
        }

        let src_mem = require_raw_mem(x_buf)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(numel, elem_size, "flip")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "flip numel")?;
        let eb_u32 = to_u32(elem_size, "flip elem_bytes")?;
        let rank_u32 = to_u32(rank, "flip rank")?;
        let off_u32 = to_u32(x.offset, "flip src_off")?;

        if rank <= 8 {
            let mut flip_mask = 0u32;
            for (i, &f) in flipped.iter().enumerate() {
                if f != 0 {
                    flip_mask |= 1u32 << (i as u32);
                }
            }
            let d8 = pack_u32_8(x.shape.dims(), "flip dims")?;
            let s8 = pack_u32_8(x.strides.as_slice(), "flip strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "flip_bytes",
                FLIP_BYTES_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    ctx.set_arg_u32(k, 6, flip_mask)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (7 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (15 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let meta_bytes =
            pack_u32_meta(&[x.shape.dims(), x.strides.as_slice(), &flipped], "flip_nd")?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (cu, hit) = self.launch_cached_kernel(
            "flip_bytes_nd",
            FLIP_BYTES_ND_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((out, cu, hit))
    }

    /// Runs `repeat(x, repeats)` natively on iGPU for any dtype and rank.
    pub fn run_repeat(
        &self,
        x: TensorView<'_>,
        repeats: &[usize],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let in_rank = x.shape.rank();
        let out_rank = repeats.len();
        if out_rank < in_rank {
            return Err(FireError::ShapeMismatch(format!(
                "repeat: number of repeat dimensions ({out_rank}) cannot be smaller than tensor rank ({in_rank})"
            )));
        }

        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;

        let pad = out_rank - in_rank;
        let in_dims_raw = x.shape.dims();
        let in_strides_raw = x.strides.as_slice();
        let mut out_dims = Vec::with_capacity(out_rank);
        let mut in_dims_pad = Vec::with_capacity(out_rank);
        let mut in_strides_pad = Vec::with_capacity(out_rank);
        let mut out_numel = 1usize;

        for d in 0..out_rank {
            if d < pad {
                let sz = repeats[d];
                out_dims.push(sz);
                in_dims_pad.push(1);
                in_strides_pad.push(0);
                out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
                    FireError::InvalidArgument("repeat: output numel overflows usize".into())
                })?;
            } else {
                let id = in_dims_raw[d - pad];
                let sz = repeats[d].checked_mul(id).ok_or_else(|| {
                    FireError::InvalidArgument(format!(
                        "repeat: output dimension {d} overflows usize"
                    ))
                })?;
                out_dims.push(sz);
                in_dims_pad.push(id);
                in_strides_pad.push(in_strides_raw[d - pad]);
                out_numel = out_numel.checked_mul(sz).ok_or_else(|| {
                    FireError::InvalidArgument("repeat: output numel overflows usize".into())
                })?;
            }
        }

        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if out_rank == 0 {
            return self.materialize_contiguous_required(x);
        }

        let src_mem = require_raw_mem(x_buf)?;
        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, elem_size, "repeat")?)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(out_numel, "repeat numel")?;
        let eb_u32 = to_u32(elem_size, "repeat elem_bytes")?;
        let rank_u32 = to_u32(out_rank, "repeat out_rank")?;
        let off_u32 = to_u32(x.offset, "repeat src_off")?;

        if out_rank <= 8 {
            let od8 = pack_u32_8(&out_dims, "repeat out_dims")?;
            let id8 = pack_u32_8(&in_dims_pad, "repeat in_dims")?;
            let is8 = pack_u32_8(&in_strides_pad, "repeat in_strides")?;
            let (cu, hit) = self.launch_cached_kernel(
                "repeat_bytes",
                REPEAT_BYTES_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, src_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, n_u32)?;
                    ctx.set_arg_u32(k, 3, eb_u32)?;
                    ctx.set_arg_u32(k, 4, rank_u32)?;
                    ctx.set_arg_u32(k, 5, off_u32)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (6 + i) as u32, od8[i])?;
                        ctx.set_arg_u32(k, (14 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (22 + i) as u32, is8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out, cu, hit));
        }

        let meta_bytes = pack_u32_meta(&[&out_dims, &in_dims_pad, &in_strides_pad], "repeat_nd")?;
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (cu, hit) = self.launch_cached_kernel(
            "repeat_bytes_nd",
            REPEAT_BYTES_ND_SRC,
            &[out_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, eb_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, off_u32)
            },
        )?;
        drop(meta_buf);
        Ok((out, cu, hit))
    }

    /// Encodes `I32`/`I64` `indices` into an `I64` one-hot buffer on iGPU with atomic OOB checking.
    pub fn run_one_hot(
        &self,
        indices: TensorView<'_>,
        num_classes: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_i64 = index_is_i64(indices.dtype, "one_hot")?;
        let idx_buf = require_igpu_buf(&indices)?;
        validate_view_bounds(
            indices.offset,
            indices.shape,
            indices.strides,
            indices.dtype.byte_size(),
            idx_buf.len(),
        )?;

        let in_numel = indices.shape.numel();
        let out_numel = in_numel.checked_mul(num_classes).ok_or_else(|| {
            FireError::InvalidArgument("one_hot: output numel overflows usize".into())
        })?;
        let out_bytes = checked_out_bytes(out_numel, DType::I64.byte_size(), "one_hot")?;

        if in_numel == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        if num_classes == 0 {
            return Err(FireError::OutOfBounds(
                "one_hot: index out of bounds for num_classes=0".into(),
            ));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(indices)?;
        let out = self.pool.alloc_zeroed(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;
        let n_u32 = to_u32(in_numel, "one_hot numel")?;
        let nc_u32 = to_u32(num_classes, "one_hot num_classes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "one_hot_i64",
            ONE_HOT_I64_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, oob_mem)?;
                ctx.set_arg_u32(k, 3, idx_off)?;
                ctx.set_arg_u32(k, 4, n_u32)?;
                ctx.set_arg_u32(k, 5, nc_u32)?;
                ctx.set_arg_i32(k, 6, is_i64)
            },
        )?;
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "one_hot: index out of bounds for num_classes={num_classes}"
            )));
        }
        Ok((out, cu, hit))
    }
}
