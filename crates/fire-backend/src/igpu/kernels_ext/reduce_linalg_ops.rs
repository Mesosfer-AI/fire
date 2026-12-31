use fire_types::{FireError, FireResult, Shape, Strides};

use crate::igpu::kernels::{int_dtype_code, REDUCE_INT_SRC};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, pack_u32_6, pack_u32_8, reduce_output_shape_local, require_igpu_buf,
    require_raw_mem, to_u32, validate_view_bounds, IgpuContext,
};
use crate::{ReduceOp, TensorView};

use super::plan_reduce_dims;
use super::reduce_linalg_src::{
    addmm_tiled_source, matmul_nd_tiled_source, CLAMP_SRC, MAX_DIM_SRC, MIN_DIM_SRC, OUTER_SRC,
    REDUCE_EXT_ND_SRC, REDUCE_EXT_SRC,
};

impl IgpuContext {
    /// Runs elementwise `clamp(x, min, max)` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_clamp(
        &self,
        x: TensorView<'_>,
        min: Option<f32>,
        max: Option<f32>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "clamp requires at least one of min or max".into(),
            ));
        }
        let numel = x.shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(numel * x.dtype.byte_size())?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "clamp numel")?;
        let has_min = u32::from(min.is_some());
        let min_v = min.unwrap_or(0.0);
        let has_max = u32::from(max.is_some());
        let max_v = max.unwrap_or(0.0);

        let (compile_us, hit) =
            self.launch_cached_kernel("clamp_float", CLAMP_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, has_min)?;
                ctx.set_arg_f32(k, 5, min_v)?;
                ctx.set_arg_u32(k, 6, has_max)?;
                ctx.set_arg_f32(k, 7, max_v)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out, compile_us, hit))
    }

    /// Runs multi-axis or full-tensor reduction (`dims: &[]` reduces all axes) natively on iGPU.
    pub fn run_reduce_dims(
        &self,
        op: ReduceOp,
        x: TensorView<'_>,
        dims: &[usize],
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if x.dtype.is_integer() {
            let int_op = match op {
                ReduceOp::Sum => 0u32,
                ReduceOp::Max => 2u32,
                ReduceOp::Mean | ReduceOp::Var => {
                    return Err(FireError::DTypeMismatch(format!(
                        "OpenCL iGPU integer reduce_dims does not support {op:?} for {}",
                        x.dtype
                    )));
                }
            };
            let plan = plan_reduce_dims(x.shape, x.strides, dims, keepdim)?;
            if plan.red_numel == 0 && int_op == 2 {
                return Err(FireError::InvalidArgument(
                    "Cannot compute max over an empty dimension".into(),
                ));
            }
            if plan.out_shape.numel() == 0 {
                return Ok((plan.out_shape, self.pool.alloc_zeroed(0)?, 0, true));
            }
            if plan.red_numel == 0 {
                return Ok((
                    plan.out_shape.clone(),
                    self.pool
                        .alloc_zeroed(plan.out_shape.numel() * x.dtype.byte_size())?,
                    0,
                    true,
                ));
            }
            if dims.is_empty() {
                if x.shape.rank() == 0 {
                    return match self.materialize_contiguous(x)? {
                        Some((buf, cu, hit)) => Ok((plan.out_shape, buf, cu, hit)),
                        None => Err(FireError::BackendError(
                            "Failed to materialize 0-D integer tensor on iGPU".into(),
                        )),
                    };
                }
                let (flat_buf, cu0, hit0) = match self.materialize_contiguous(x)? {
                    Some(v) => v,
                    None => {
                        return Err(FireError::BackendError(
                            "Failed to materialize integer tensor on iGPU".into(),
                        ))
                    }
                };
                let flat_shape = Shape::new(&[x.shape.numel()]);
                let flat_strides = Strides::contiguous(&flat_shape);
                let flat_storage = crate::StorageBuffer::Igpu(flat_buf);
                let flat_view = TensorView {
                    buf: &flat_storage,
                    shape: &flat_shape,
                    strides: &flat_strides,
                    offset: 0,
                    dtype: x.dtype,
                };
                let (_, out, cu1, hit1) =
                    self.run_int_reduce(flat_view, 0, false, int_op, x.dtype)?;
                return Ok((plan.out_shape, out, cu0 + cu1, hit0 && hit1));
            }
            let mut axes: Vec<usize> = dims.to_vec();
            axes.sort_unstable_by(|a, b| b.cmp(a));
            let mut cur_shape = x.shape.clone();
            let mut cur_buf: Option<IgpuBuffer> = None;
            let mut total_cu = 0u64;
            let mut all_hit = true;
            for &ax in &axes {
                let (next_shape, next_buf, cu, hit) = match cur_buf.take() {
                    None => self.run_int_reduce(x, ax, keepdim, int_op, x.dtype)?,
                    Some(buf) => {
                        let st = Strides::contiguous(&cur_shape);
                        let storage = crate::StorageBuffer::Igpu(buf);
                        let view = TensorView {
                            buf: &storage,
                            shape: &cur_shape,
                            strides: &st,
                            offset: 0,
                            dtype: x.dtype,
                        };
                        self.run_int_reduce(view, ax, keepdim, int_op, x.dtype)?
                    }
                };
                cur_shape = next_shape;
                cur_buf = Some(next_buf);
                total_cu += cu;
                all_hit &= hit;
            }
            let out = cur_buf.ok_or_else(|| {
                FireError::BackendError("Empty integer reduction axis loop".into())
            })?;
            return Ok((cur_shape, out, total_cu, all_hit));
        }

        let op_mode: u32 = match op {
            ReduceOp::Sum => 0,
            ReduceOp::Mean => 1,
            ReduceOp::Var => 2,
            ReduceOp::Max => 3,
        };
        self.run_reduce_ext_impl(x, dims, keepdim, op_mode, 0, 0.0)
    }

    /// Runs multi-axis / global variance with Bessel `correction` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_var_ext(
        &self,
        x: TensorView<'_>,
        dims: &[usize],
        correction: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        self.run_reduce_ext_impl(x, dims, keepdim, 2, correction, 0.0)
    }

    /// Runs Lp / L0 / L+inf / L-inf vector norm along `dims` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_lp_norm(
        &self,
        x: TensorView<'_>,
        ord: f32,
        dims: &[usize],
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let _ = float_dtype_code(x.dtype)?;
        let plan = plan_reduce_dims(x.shape, x.strides, dims, keepdim)?;
        if plan.red_numel == 0 && (ord < 0.0 || ord == f32::INFINITY) {
            return Err(FireError::InvalidArgument(format!(
                "Cannot compute vector norm with ord={ord} over an empty dimension"
            )));
        }
        let out_numel = plan.out_shape.numel();
        if out_numel == 0 {
            return Ok((plan.out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if plan.red_numel == 0 {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, 0.0)?;
            return Ok((plan.out_shape, out, cu, hit));
        }
        if ord.is_nan() {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, f32::NAN)?;
            return Ok((plan.out_shape, out, cu, hit));
        }
        let op_mode: u32 = if ord == 0.0 {
            4
        } else if ord == 1.0 {
            5
        } else if ord == 2.0 {
            6
        } else if ord.is_infinite() && ord > 0.0 {
            7
        } else if ord.is_infinite() && ord < 0.0 {
            8
        } else {
            9
        };
        self.run_reduce_ext_impl(x, dims, keepdim, op_mode, 0, ord)
    }

    fn run_reduce_ext_impl(
        &self,
        x: TensorView<'_>,
        dims: &[usize],
        keepdim: bool,
        op_mode: u32,
        correction: usize,
        ord: f32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let elem_size = x.dtype.byte_size();
        let plan = plan_reduce_dims(x.shape, x.strides, dims, keepdim)?;
        let out_numel = plan.out_shape.numel();

        if plan.red_numel == 0 && op_mode == 3 {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        if out_numel == 0 {
            return Ok((plan.out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if plan.red_numel == 0 {
            let fill_val = match op_mode {
                0 | 4 | 5 | 6 | 7 => 0.0f32,
                1 | 2 => f32::NAN,
                8 => f32::INFINITY,
                9 if ord < 0.0 => f32::INFINITY,
                _ => 0.0f32,
            };
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, fill_val)?;
            return Ok((plan.out_shape, out, cu, hit));
        }
        if op_mode == 2 && plan.red_numel <= correction {
            let (out, cu, hit) = self.fill_float_buf(out_numel, x.dtype, f32::NAN)?;
            return Ok((plan.out_shape, out, cu, hit));
        }

        let src_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, src_buf.len())?;
        let x_mem = require_raw_mem(src_buf)?;
        let x_off = to_u32(x.offset, "reduce_ext x_off")?;
        let out = self.pool.alloc_uninit(out_numel * elem_size)?;
        let out_mem = require_raw_mem(&out)?;

        let out_n_u32 = to_u32(out_numel, "reduce_ext out_numel")?;
        let red_n_u32 = to_u32(plan.red_numel, "reduce_ext red_numel")?;
        let kept_rank = plan.kept_dims.len();
        let red_rank = plan.red_dims.len();
        let kept_rank_u32 = to_u32(kept_rank, "reduce_ext kept_rank")?;
        let red_rank_u32 = to_u32(red_rank, "reduce_ext red_rank")?;
        let corr_u32 = to_u32(correction, "reduce_ext correction")?;

        let wg = self.reduce_wg_size(plan.red_numel);
        let global = [out_numel * wg];
        let local = [wg];

        let mut all_dims = Vec::with_capacity(kept_rank + red_rank);
        all_dims.extend_from_slice(&plan.kept_dims);
        all_dims.extend_from_slice(&plan.red_dims);
        let mut all_strides = Vec::with_capacity(kept_rank + red_rank);
        all_strides.extend_from_slice(&plan.kept_strides);
        all_strides.extend_from_slice(&plan.red_strides);

        if all_dims.len() <= 8 {
            let d8 = pack_u32_8(&all_dims, "reduce_ext dims")?;
            let s8 = pack_u32_8(&all_strides, "reduce_ext strides")?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "reduce_ext_float",
                REDUCE_EXT_SRC,
                &global,
                Some(&local),
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_u32(k, 2, x_off)?;
                    ctx.set_arg_u32(k, 3, out_n_u32)?;
                    ctx.set_arg_u32(k, 4, red_n_u32)?;
                    ctx.set_arg_u32(k, 5, kept_rank_u32)?;
                    ctx.set_arg_u32(k, 6, red_rank_u32)?;
                    ctx.set_arg_u32(k, 7, op_mode)?;
                    ctx.set_arg_u32(k, 8, corr_u32)?;
                    ctx.set_arg_f32(k, 9, ord)?;
                    ctx.set_arg_i32(k, 10, dtype_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (11 + i) as u32, d8[i])?;
                        ctx.set_arg_u32(k, (19 + i) as u32, s8[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((plan.out_shape, out, compile_us, hit));
        }

        let mut meta_bytes = Vec::with_capacity(all_dims.len() * 8);
        for &d in &all_dims {
            meta_bytes.extend_from_slice(&to_u32(d, "reduce_ext_nd dim")?.to_le_bytes());
        }
        for &s in &all_strides {
            meta_bytes.extend_from_slice(&to_u32(s, "reduce_ext_nd stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;
        let (compile_us, hit) = self.launch_cached_kernel(
            "reduce_ext_nd_float",
            REDUCE_EXT_ND_SRC,
            &global,
            Some(&local),
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, meta_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, out_n_u32)?;
                ctx.set_arg_u32(k, 5, red_n_u32)?;
                ctx.set_arg_u32(k, 6, kept_rank_u32)?;
                ctx.set_arg_u32(k, 7, red_rank_u32)?;
                ctx.set_arg_u32(k, 8, op_mode)?;
                ctx.set_arg_u32(k, 9, corr_u32)?;
                ctx.set_arg_f32(k, 10, ord)?;
                ctx.set_arg_i32(k, 11, dtype_code)
            },
        )?;
        drop(meta_buf);
        Ok((plan.out_shape, out, compile_us, hit))
    }

    /// Runs `min(dim)` natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_min_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute min over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let _ = to_u32(total, "min_dim total")?;

        let vals = self.pool.alloc_uninit(out_numel * x.dtype.byte_size())?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let outer_u32 = to_u32(outer, "min_dim outer")?;
        let len_u32 = to_u32(reduce_len, "min_dim len")?;
        let inner_u32 = to_u32(inner, "min_dim inner")?;

        if x.dtype.is_integer() || x.dtype == fire_types::DType::Bool {
            let int_code = if x.dtype == fire_types::DType::Bool {
                1
            } else {
                int_dtype_code(x.dtype)?
            };
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, vals_mem)?;
                    ctx.set_arg_mem(k, 2, idxs_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 1u32)?;
                    ctx.set_arg_u32(k, 8, 1u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, vals, idxs, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("min_dim_float", MIN_DIM_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, len_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_u32(k, 7, 1)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out_shape, vals, idxs, compile_us, hit))
    }

    /// Runs `max(dim)` natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_max_dim(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let _ = to_u32(total, "max_dim total")?;

        let vals = self.pool.alloc_uninit(out_numel * x.dtype.byte_size())?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let outer_u32 = to_u32(outer, "max_dim outer")?;
        let len_u32 = to_u32(reduce_len, "max_dim len")?;
        let inner_u32 = to_u32(inner, "max_dim inner")?;

        if x.dtype.is_integer() || x.dtype == fire_types::DType::Bool {
            let int_code = if x.dtype == fire_types::DType::Bool {
                1
            } else {
                int_dtype_code(x.dtype)?
            };
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, vals_mem)?;
                    ctx.set_arg_mem(k, 2, idxs_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 0u32)?;
                    ctx.set_arg_u32(k, 8, 1u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, vals, idxs, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("max_dim_float", MAX_DIM_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, len_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_i32(k, 7, dtype_code)
            })?;
        Ok((out_shape, vals, idxs, compile_us, hit))
    }

    /// Runs `argmin(dim)` natively on iGPU returning compact `I32` indices.
    pub fn run_argmin(
        &self,
        x: TensorView<'_>,
        dim: usize,
        keepdim: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let out_shape = reduce_output_shape_local(x.shape, dim, keepdim)?;
        let dims = x.shape.dims();
        let reduce_len = dims[dim];
        if reduce_len == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute argmin over an empty dimension".into(),
            ));
        }
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let total = outer * inner;
        let _ = to_u32(total, "argmin total")?;

        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let outer_u32 = to_u32(outer, "argmin outer")?;
        let len_u32 = to_u32(reduce_len, "argmin len")?;
        let inner_u32 = to_u32(inner, "argmin inner")?;

        if x.dtype.is_integer() {
            let int_code = int_dtype_code(x.dtype)?;
            let (compile_us, hit) = self.launch_cached_kernel(
                "argextremum_int",
                REDUCE_INT_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, idxs_mem)?;
                    ctx.set_arg_mem(k, 2, idxs_mem)?;
                    ctx.set_arg_u32(k, 3, x_off)?;
                    ctx.set_arg_u32(k, 4, outer_u32)?;
                    ctx.set_arg_u32(k, 5, len_u32)?;
                    ctx.set_arg_u32(k, 6, inner_u32)?;
                    ctx.set_arg_u32(k, 7, 1u32)?;
                    ctx.set_arg_u32(k, 8, 0u32)?;
                    ctx.set_arg_i32(k, 9, int_code)
                },
            )?;
            return Ok((out_shape, idxs, compile_us, hit));
        }

        let dtype_code = float_dtype_code(x.dtype)?;
        let (compile_us, hit) =
            self.launch_cached_kernel("min_dim_float", MIN_DIM_SRC, &[total], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idxs_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, len_u32)?;
                ctx.set_arg_u32(k, 6, inner_u32)?;
                ctx.set_arg_u32(k, 7, 0)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            })?;
        Ok((out_shape, idxs, compile_us, hit))
    }

    /// Runs general 1D..N-D broadcasting PyTorch `matmul` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_matmul_nd(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "matmul_nd dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        let ra = a.shape.rank();
        let rb = b.shape.rank();
        if ra == 0 || rb == 0 {
            return Err(FireError::ShapeMismatch(
                "matmul_nd requires inputs with rank >= 1".into(),
            ));
        }
        if (ra == 2 && rb == 2) || (ra == 3 && rb == 3 && a.shape.dims()[0] == b.shape.dims()[0]) {
            return self.run_matmul(a, b);
        }

        let prepended_a = ra == 1;
        let appended_b = rb == 1;

        let (a_dims, a_strides): (Vec<usize>, Vec<usize>) = if prepended_a {
            (vec![1, a.shape.dims()[0]], vec![0, a.strides.as_slice()[0]])
        } else {
            (a.shape.dims().to_vec(), a.strides.as_slice().to_vec())
        };
        let (b_dims, b_strides): (Vec<usize>, Vec<usize>) = if appended_b {
            (vec![b.shape.dims()[0], 1], vec![b.strides.as_slice()[0], 0])
        } else {
            (b.shape.dims().to_vec(), b.strides.as_slice().to_vec())
        };

        let na = a_dims.len();
        let nb = b_dims.len();
        let m = a_dims[na - 2];
        let k_a = a_dims[na - 1];
        let k_b = b_dims[nb - 2];
        let n = b_dims[nb - 1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "matmul_nd inner dim mismatch: {} vs {}",
                a.shape, b.shape
            )));
        }

        let a_batch_shape = Shape::new(&a_dims[..na - 2]);
        let b_batch_shape = Shape::new(&b_dims[..nb - 2]);
        let batch_shape = Shape::broadcast(&a_batch_shape, &b_batch_shape)?;

        let mut out_dims = batch_shape.dims().to_vec();
        if !prepended_a {
            out_dims.push(m);
        }
        if !appended_b {
            out_dims.push(n);
        }
        let out_shape = Shape::from(out_dims);
        let batch_numel = batch_shape.numel();
        let out_bytes = out_shape.numel() * elem_size;
        if batch_numel == 0 || m == 0 || n == 0 || k_a == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, elem_size, b_buf.len())?;

        let a_b_strides =
            Strides::new(&a_strides[..na - 2]).expand(&a_batch_shape, &batch_shape)?;
        let b_b_strides =
            Strides::new(&b_strides[..nb - 2]).expand(&b_batch_shape, &batch_shape)?;

        if batch_shape.rank() <= 6 {
            let out = self.pool.alloc_uninit(out_bytes)?;
            let out_mem = require_raw_mem(&out)?;
            let tile = self.tile_size_2d();
            let global = [
                n.div_ceil(tile) * tile,
                m.div_ceil(tile) * tile,
                batch_numel,
            ];
            let local = [tile, tile, 1];
            let a_mem = require_raw_mem(a_buf)?;
            let b_mem = require_raw_mem(b_buf)?;
            let bd6 = pack_u32_6(batch_shape.dims(), "matmul_nd batch_dims")?;
            let as6 = pack_u32_6(a_b_strides.as_slice(), "matmul_nd a_b_strides")?;
            let bs6 = pack_u32_6(b_b_strides.as_slice(), "matmul_nd b_b_strides")?;

            let src = matmul_nd_tiled_source(tile);
            let batch_u32 = to_u32(batch_numel, "matmul_nd batch")?;
            let br_u32 = to_u32(batch_shape.rank(), "matmul_nd batch_rank")?;
            let m_u32 = to_u32(m, "matmul_nd M")?;
            let n_u32 = to_u32(n, "matmul_nd N")?;
            let k_u32 = to_u32(k_a, "matmul_nd K")?;
            let a_off_u32 = to_u32(a.offset, "matmul_nd a_off")?;
            let sa_r = to_u32(a_strides[na - 2], "matmul_nd sa_r")?;
            let sa_c = to_u32(a_strides[na - 1], "matmul_nd sa_c")?;
            let b_off_u32 = to_u32(b.offset, "matmul_nd b_off")?;
            let sb_r = to_u32(b_strides[nb - 2], "matmul_nd sb_r")?;
            let sb_c = to_u32(b_strides[nb - 1], "matmul_nd sb_c")?;

            let (compile_us, hit) = self.launch_cached_kernel(
                "matmul_nd_tiled_float",
                &src,
                &global,
                Some(&local),
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, a_mem)?;
                    ctx.set_arg_mem(kh, 1, b_mem)?;
                    ctx.set_arg_mem(kh, 2, out_mem)?;
                    ctx.set_arg_u32(kh, 3, batch_u32)?;
                    ctx.set_arg_u32(kh, 4, br_u32)?;
                    ctx.set_arg_u32(kh, 5, m_u32)?;
                    ctx.set_arg_u32(kh, 6, n_u32)?;
                    ctx.set_arg_u32(kh, 7, k_u32)?;
                    ctx.set_arg_u32(kh, 8, a_off_u32)?;
                    ctx.set_arg_u32(kh, 9, sa_r)?;
                    ctx.set_arg_u32(kh, 10, sa_c)?;
                    ctx.set_arg_u32(kh, 11, b_off_u32)?;
                    ctx.set_arg_u32(kh, 12, sb_r)?;
                    ctx.set_arg_u32(kh, 13, sb_c)?;
                    ctx.set_arg_i32(kh, 14, dtype_code)?;
                    for i in 0..6 {
                        ctx.set_arg_u32(kh, (15 + i) as u32, bd6[i])?;
                        ctx.set_arg_u32(kh, (21 + i) as u32, as6[i])?;
                        ctx.set_arg_u32(kh, (27 + i) as u32, bs6[i])?;
                    }
                    Ok(())
                },
            )?;
            return Ok((out_shape, out, compile_us, hit));
        }

        // Batch rank > 6: materialize expanded batch views on device, then invoke tiled 3D matmul.
        let mut a_exp_dims = batch_shape.dims().to_vec();
        a_exp_dims.extend_from_slice(&[m, k_a]);
        let mut a_exp_s = a_b_strides.as_slice().to_vec();
        a_exp_s.extend_from_slice(&[a_strides[na - 2], a_strides[na - 1]]);
        let (a_mat, _, _) = self.strided_copy_any(
            a_buf,
            elem_size,
            a.offset,
            &Shape::from(a_exp_dims),
            &Strides::new(&a_exp_s),
        )?;

        let mut b_exp_dims = batch_shape.dims().to_vec();
        b_exp_dims.extend_from_slice(&[k_b, n]);
        let mut b_exp_s = b_b_strides.as_slice().to_vec();
        b_exp_s.extend_from_slice(&[b_strides[nb - 2], b_strides[nb - 1]]);
        let (b_mat, _, _) = self.strided_copy_any(
            b_buf,
            elem_size,
            b.offset,
            &Shape::from(b_exp_dims),
            &Strides::new(&b_exp_s),
        )?;

        let a_3d = Shape::new(&[batch_numel, m, k_a]);
        let b_3d = Shape::new(&[batch_numel, k_b, n]);
        let a_3d_s = Strides::contiguous(&a_3d);
        let b_3d_s = Strides::contiguous(&b_3d);
        let a_sb = crate::StorageBuffer::Igpu(a_mat);
        let b_sb = crate::StorageBuffer::Igpu(b_mat);
        let a_view = TensorView {
            buf: &a_sb,
            shape: &a_3d,
            strides: &a_3d_s,
            offset: 0,
            dtype: a.dtype,
        };
        let b_view = TensorView {
            buf: &b_sb,
            shape: &b_3d,
            strides: &b_3d_s,
            offset: 0,
            dtype: b.dtype,
        };
        let (_, res_buf, cu, hit) = self.run_matmul(a_view, b_view)?;
        Ok((out_shape, res_buf, cu, hit))
    }

    /// Runs fused tiled `addmm(bias, mat1, mat2, beta, alpha) = beta * bias + alpha * (mat1 @ mat2)`.
    pub fn run_addmm(
        &self,
        bias: TensorView<'_>,
        mat1: TensorView<'_>,
        mat2: TensorView<'_>,
        beta: f32,
        alpha: f32,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if bias.dtype != mat1.dtype || mat1.dtype != mat2.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "addmm dtype mismatch: {}, {}, {}",
                bias.dtype, mat1.dtype, mat2.dtype
            )));
        }
        let dtype_code = float_dtype_code(mat1.dtype)?;
        let elem_size = mat1.dtype.byte_size();
        if mat1.shape.rank() != 2 || mat2.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "addmm requires 2D mat1 and mat2, got {} and {}",
                mat1.shape, mat2.shape
            )));
        }
        let m = mat1.shape.dims()[0];
        let k1 = mat1.shape.dims()[1];
        let k2 = mat2.shape.dims()[0];
        let n = mat2.shape.dims()[1];
        if k1 != k2 {
            return Err(FireError::ShapeMismatch(format!(
                "addmm inner dim mismatch: {} vs {}",
                mat1.shape, mat2.shape
            )));
        }
        let out_shape = Shape::new(&[m, n]);
        let bias_strides = bias.strides.expand(bias.shape, &out_shape)?;

        if m == 0 || n == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let skip_gemm = k1 == 0 || alpha == 0.0;
        if skip_gemm && beta == 0.0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(m * n * elem_size)?,
                0,
                true,
            ));
        }

        let out = self.pool.alloc_uninit(m * n * elem_size)?;
        let out_mem = require_raw_mem(&out)?;

        let (bias_mem, bias_off, sb_r, sb_c) = if beta != 0.0 {
            let bias_buf = require_igpu_buf(&bias)?;
            validate_view_bounds(
                bias.offset,
                &out_shape,
                &bias_strides,
                elem_size,
                bias_buf.len(),
            )?;
            (
                require_raw_mem(bias_buf)?,
                to_u32(bias.offset, "addmm bias_off")?,
                to_u32(bias_strides.as_slice()[0], "addmm sb_r")?,
                to_u32(bias_strides.as_slice()[1], "addmm sb_c")?,
            )
        } else {
            (out_mem, 0u32, 0u32, 0u32)
        };

        let (a_mem, b_mem, k_u32, a_off, sa_r, sa_c, b_off, sm_r, sm_c) = if skip_gemm {
            (out_mem, out_mem, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32, 0u32)
        } else {
            let a_buf = require_igpu_buf(&mat1)?;
            let b_buf = require_igpu_buf(&mat2)?;
            validate_view_bounds(
                mat1.offset,
                mat1.shape,
                mat1.strides,
                elem_size,
                a_buf.len(),
            )?;
            validate_view_bounds(
                mat2.offset,
                mat2.shape,
                mat2.strides,
                elem_size,
                b_buf.len(),
            )?;
            (
                require_raw_mem(a_buf)?,
                require_raw_mem(b_buf)?,
                to_u32(k1, "addmm K")?,
                to_u32(mat1.offset, "addmm a_off")?,
                to_u32(mat1.strides.as_slice()[0], "addmm sa_r")?,
                to_u32(mat1.strides.as_slice()[1], "addmm sa_c")?,
                to_u32(mat2.offset, "addmm b_off")?,
                to_u32(mat2.strides.as_slice()[0], "addmm sm_r")?,
                to_u32(mat2.strides.as_slice()[1], "addmm sm_c")?,
            )
        };

        let tile = self.tile_size_2d();
        let src = addmm_tiled_source(tile);
        let global = [n.div_ceil(tile) * tile, m.div_ceil(tile) * tile];
        let local = [tile, tile];
        let m_u32 = to_u32(m, "addmm M")?;
        let n_u32 = to_u32(n, "addmm N")?;
        let eff_alpha = if skip_gemm { 0.0 } else { alpha };

        let (compile_us, hit) = self.launch_cached_kernel(
            "addmm_tiled_float",
            &src,
            &global,
            Some(&local),
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, bias_mem)?;
                ctx.set_arg_mem(kh, 1, a_mem)?;
                ctx.set_arg_mem(kh, 2, b_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_u32(kh, 4, m_u32)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, k_u32)?;
                ctx.set_arg_u32(kh, 7, bias_off)?;
                ctx.set_arg_u32(kh, 8, sb_r)?;
                ctx.set_arg_u32(kh, 9, sb_c)?;
                ctx.set_arg_u32(kh, 10, a_off)?;
                ctx.set_arg_u32(kh, 11, sa_r)?;
                ctx.set_arg_u32(kh, 12, sa_c)?;
                ctx.set_arg_u32(kh, 13, b_off)?;
                ctx.set_arg_u32(kh, 14, sm_r)?;
                ctx.set_arg_u32(kh, 15, sm_c)?;
                ctx.set_arg_f32(kh, 16, beta)?;
                ctx.set_arg_f32(kh, 17, eff_alpha)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;
        Ok((out_shape, out, compile_us, hit))
    }

    /// Runs 1D outer product `outer(a [M], b [N]) -> [M, N]` natively on iGPU (`F32`/`F16`/`BF16`).
    pub fn run_outer(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        if a.dtype != b.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "outer dtype mismatch: {} vs {}",
                a.dtype, b.dtype
            )));
        }
        let dtype_code = float_dtype_code(a.dtype)?;
        let elem_size = a.dtype.byte_size();
        if a.shape.rank() != 1 || b.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "outer requires two 1D tensors, got {} and {}",
                a.shape, b.shape
            )));
        }
        let m = a.shape.dims()[0];
        let n = b.shape.dims()[0];
        let out_shape = Shape::new(&[m, n]);
        if m == 0 || n == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, elem_size, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, elem_size, b_buf.len())?;
        let a_mem = require_raw_mem(a_buf)?;
        let b_mem = require_raw_mem(b_buf)?;

        let out = self.pool.alloc_uninit(m * n * elem_size)?;
        let out_mem = require_raw_mem(&out)?;
        let a_off = to_u32(a.offset, "outer a_off")?;
        let sa = to_u32(a.strides.as_slice()[0], "outer sa")?;
        let b_off = to_u32(b.offset, "outer b_off")?;
        let sb = to_u32(b.strides.as_slice()[0], "outer sb")?;
        let m_u32 = to_u32(m, "outer M")?;
        let n_u32 = to_u32(n, "outer N")?;

        let (compile_us, hit) =
            self.launch_cached_kernel("outer_float", OUTER_SRC, &[n, m], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, a_off)?;
                ctx.set_arg_u32(k, 4, sa)?;
                ctx.set_arg_u32(k, 5, b_off)?;
                ctx.set_arg_u32(k, 6, sb)?;
                ctx.set_arg_u32(k, 7, m_u32)?;
                ctx.set_arg_u32(k, 8, n_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            })?;
        Ok((out_shape, out, compile_us, hit))
    }
}
