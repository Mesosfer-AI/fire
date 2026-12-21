use fire_types::{DType, FireError, FireResult, Shape, Strides};

use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    index_is_i64, pack_u32_8, reduce_output_shape_local, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

use super::super::indexing_sort_src::{
    COMPARE_IGPU_SRC, GATHER_SELECT_TRI_SRC, LOGICAL_IGPU_SRC, SORT_TOPK_UNIQUE_SRC, WHERE_IGPU_SRC,
};
use super::super::{all17_dtype_code, any_igpu_dtype_code, encode_scalar_raw_bits};

impl IgpuContext {
    /// Runs broadcasted tensor or scalar comparison natively on iGPU (`0=Eq,1=Ne,2=Lt,3=Le,4=Gt,5=Ge`),
    /// returning a compact `DType::Bool` buffer.
    pub fn run_compare(
        &self,
        a: TensorView<'_>,
        b: Option<TensorView<'_>>,
        scalar: f64,
        op_code: u32,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if op_code > 5 {
            return Err(FireError::InvalidArgument(format!(
                "compare_igpu invalid op_code {op_code} (expected 0..=5)"
            )));
        }
        let dtype_code = any_igpu_dtype_code(a.dtype, "compare_igpu")?;
        let elem_size = a.dtype.byte_size();
        if let Some(bv) = b {
            if bv.dtype != a.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "compare_igpu dtype mismatch: {} vs {}",
                    a.dtype, bv.dtype
                )));
            }
        }
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let a_buf = require_igpu_buf(&a)?;
        validate_view_bounds(a.offset, out_shape, &a_exp, elem_size, a_buf.len())?;

        let b_exp = match b {
            Some(bv) => {
                let s = bv.strides.expand(bv.shape, out_shape)?;
                let b_buf = require_igpu_buf(&bv)?;
                validate_view_bounds(bv.offset, out_shape, &s, elem_size, b_buf.len())?;
                Some((bv, b_buf, s))
            }
            None => None,
        };

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "compare_igpu numel")?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;

        if matches!(a.dtype, DType::Complex64 | DType::Complex128) && op_code > 1 {
            return Err(FireError::DTypeMismatch(format!(
                "compare_igpu ordering op {op_code} is unsupported for complex dtype {}",
                a.dtype
            )));
        }
        let (scalar_i64_floor, scalar_mode): (i64, u32) =
            if matches!(a.dtype, DType::F64 | DType::Complex128) {
                (scalar.to_bits() as i64, 0)
            } else if a.dtype == DType::U64 {
                if scalar.is_nan() {
                    (0, 3)
                } else if scalar < 0.0 {
                    (0, 4)
                } else if scalar >= 18_446_744_073_709_551_616.0 {
                    (0, 5)
                } else {
                    let fl = scalar.floor();
                    ((fl as u64) as i64, u32::from(scalar != fl))
                }
            } else if scalar.is_nan() {
                (0, 3)
            } else if scalar < -9_223_372_036_854_775_808.0 {
                (0, 4)
            } else if scalar >= 9_223_372_036_854_775_808.0 {
                (0, 5)
            } else {
                let fl = scalar.floor();
                (fl as i64, u32::from(scalar != fl))
            };
        let scalar_f32 = scalar as f32;
        let has_b = u32::from(b_exp.is_some());

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_m, hit_m) =
            if out_shape.rank() <= 8 {
                let am = require_raw_mem(a_buf)?;
                let (bm, bo, bs) = match &b_exp {
                    Some((bv, bb, bs)) => (
                        require_raw_mem(bb)?,
                        to_u32(bv.offset, "compare b_off")?,
                        pack_u32_8(bs.as_slice(), "compare b_strides")?,
                    ),
                    None => (am, 0u32, [0u32; 8]),
                };
                (
                    None,
                    None,
                    am,
                    bm,
                    to_u32(a.offset, "compare a_off")?,
                    bo,
                    to_u32(out_shape.rank(), "compare rank")?,
                    pack_u32_8(out_shape.dims(), "compare dims")?,
                    pack_u32_8(a_exp.as_slice(), "compare a_strides")?,
                    bs,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, elem_size, a.offset, out_shape, &a_exp)?;
                let am = require_raw_mem(&at)?;
                let (bt, bm, cu_b, hit_b) = match &b_exp {
                    Some((bv, bb, bs)) => {
                        let (t, cu, hit) =
                            self.strided_copy_any(bb, elem_size, bv.offset, out_shape, bs)?;
                        let m = require_raw_mem(&t)?;
                        (Some(t), m, cu, hit)
                    }
                    None => (None, am, 0u64, true),
                };
                let mut d8 = [0u32; 8];
                let mut s8 = [0u32; 8];
                d8[0] = numel_u32;
                s8[0] = 1;
                (
                    Some(at),
                    bt,
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_a + cu_b,
                    hit_a && hit_b,
                )
            };

        let (cu, hit) = self.launch_cached_kernel(
            "compare_any",
            COMPARE_IGPU_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, rank_u32)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, has_b)?;
                ctx.set_arg_f32(k, 8, scalar_f32)?;
                ctx.set_arg_i64(k, 9, scalar_i64_floor)?;
                ctx.set_arg_u32(k, 10, scalar_mode)?;
                ctx.set_arg_u32(k, 11, op_code)?;
                ctx.set_arg_i32(k, 12, dtype_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (13 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (21 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (29 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs broadcasted `where(cond, x, y)` natively on iGPU (`cond: Bool`, matching `x`/`y` dtype).
    pub fn run_where(
        &self,
        cond: TensorView<'_>,
        x: TensorView<'_>,
        y: TensorView<'_>,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if cond.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "where_igpu condition must be Bool, got {}",
                cond.dtype
            )));
        }
        if x.dtype != y.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "where_igpu dtype mismatch: x={} vs y={}",
                x.dtype, y.dtype
            )));
        }
        let elem_bytes = x.dtype.byte_size();
        let c_exp = cond.strides.expand(cond.shape, out_shape)?;
        let x_exp = x.strides.expand(x.shape, out_shape)?;
        let y_exp = y.strides.expand(y.shape, out_shape)?;

        let c_buf = require_igpu_buf(&cond)?;
        let x_buf = require_igpu_buf(&x)?;
        let y_buf = require_igpu_buf(&y)?;
        validate_view_bounds(cond.offset, out_shape, &c_exp, 1, c_buf.len())?;
        validate_view_bounds(x.offset, out_shape, &x_exp, elem_bytes, x_buf.len())?;
        validate_view_bounds(y.offset, out_shape, &y_exp, elem_bytes, y_buf.len())?;

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "where_igpu numel")?;
        let eb_u32 = to_u32(elem_bytes, "where_igpu elem_bytes")?;
        let out_bytes = numel
            .checked_mul(elem_bytes)
            .ok_or_else(|| FireError::InvalidArgument("where_igpu byte size overflow".into()))?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        let (
            c_tmp,
            x_tmp,
            y_tmp,
            c_mem,
            x_mem,
            y_mem,
            c_off,
            x_off,
            y_off,
            rank_u32,
            d8,
            cs8,
            xs8,
            ys8,
            cu_m,
            hit_m,
        ) = if out_shape.rank() <= 8 {
            (
                None,
                None,
                None,
                require_raw_mem(c_buf)?,
                require_raw_mem(x_buf)?,
                require_raw_mem(y_buf)?,
                to_u32(cond.offset, "where c_off")?,
                to_u32(x.offset, "where x_off")?,
                to_u32(y.offset, "where y_off")?,
                to_u32(out_shape.rank(), "where rank")?,
                pack_u32_8(out_shape.dims(), "where dims")?,
                pack_u32_8(c_exp.as_slice(), "where c_strides")?,
                pack_u32_8(x_exp.as_slice(), "where x_strides")?,
                pack_u32_8(y_exp.as_slice(), "where y_strides")?,
                0u64,
                true,
            )
        } else {
            let (ct, cu_c, hit_c) =
                self.strided_copy_any(c_buf, 1, cond.offset, out_shape, &c_exp)?;
            let (xt, cu_x, hit_x) =
                self.strided_copy_any(x_buf, elem_bytes, x.offset, out_shape, &x_exp)?;
            let (yt, cu_y, hit_y) =
                self.strided_copy_any(y_buf, elem_bytes, y.offset, out_shape, &y_exp)?;
            let cm = require_raw_mem(&ct)?;
            let xm = require_raw_mem(&xt)?;
            let ym = require_raw_mem(&yt)?;
            let mut d8 = [0u32; 8];
            let mut s8 = [0u32; 8];
            d8[0] = numel_u32;
            s8[0] = 1;
            (
                Some(ct),
                Some(xt),
                Some(yt),
                cm,
                xm,
                ym,
                0u32,
                0u32,
                0u32,
                1u32,
                d8,
                s8,
                s8,
                s8,
                cu_c + cu_x + cu_y,
                hit_c && hit_x && hit_y,
            )
        };

        let (cu, hit) =
            self.launch_cached_kernel("where_bytes", WHERE_IGPU_SRC, &[numel], None, |ctx, k| {
                ctx.set_arg_mem(k, 0, c_mem)?;
                ctx.set_arg_mem(k, 1, x_mem)?;
                ctx.set_arg_mem(k, 2, y_mem)?;
                ctx.set_arg_mem(k, 3, out_mem)?;
                ctx.set_arg_u32(k, 4, numel_u32)?;
                ctx.set_arg_u32(k, 5, rank_u32)?;
                ctx.set_arg_u32(k, 6, eb_u32)?;
                ctx.set_arg_u32(k, 7, c_off)?;
                ctx.set_arg_u32(k, 8, x_off)?;
                ctx.set_arg_u32(k, 9, y_off)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, cs8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, xs8[i])?;
                    ctx.set_arg_u32(k, (34 + i) as u32, ys8[i])?;
                }
                Ok(())
            })?;
        drop((c_tmp, x_tmp, y_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs broadcasted logical ops natively on iGPU (`0=And, 1=Or, 2=Not`), returning `DType::Bool`.
    pub fn run_logical(
        &self,
        a: TensorView<'_>,
        b: Option<TensorView<'_>>,
        op_code: u32,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if op_code > 2 {
            return Err(FireError::InvalidArgument(format!(
                "logical_igpu invalid op_code {op_code} (expected 0=And, 1=Or, 2=Not)"
            )));
        }
        if op_code < 2 && b.is_none() {
            return Err(FireError::InvalidArgument(
                "logical_igpu And/Or requires second operand b".into(),
            ));
        }
        let a_code = any_igpu_dtype_code(a.dtype, "logical_igpu")?;
        let a_exp = a.strides.expand(a.shape, out_shape)?;
        let a_buf = require_igpu_buf(&a)?;
        validate_view_bounds(
            a.offset,
            out_shape,
            &a_exp,
            a.dtype.byte_size(),
            a_buf.len(),
        )?;

        let (b_code, b_exp) = match b {
            Some(bv) if op_code < 2 => {
                let bc = any_igpu_dtype_code(bv.dtype, "logical_igpu")?;
                let s = bv.strides.expand(bv.shape, out_shape)?;
                let bb = require_igpu_buf(&bv)?;
                validate_view_bounds(bv.offset, out_shape, &s, bv.dtype.byte_size(), bb.len())?;
                (bc, Some((bv, bb, s)))
            }
            _ => (a_code, None),
        };

        let numel = out_shape.numel();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let numel_u32 = to_u32(numel, "logical_igpu numel")?;
        let out = self.pool.alloc_uninit(numel)?;
        let out_mem = require_raw_mem(&out)?;

        let (a_tmp, b_tmp, a_mem, b_mem, a_off, b_off, rank_u32, d8, as8, bs8, cu_m, hit_m) =
            if out_shape.rank() <= 8 {
                let am = require_raw_mem(a_buf)?;
                let (bm, bo, bs) = match &b_exp {
                    Some((bv, bb, bs)) => (
                        require_raw_mem(bb)?,
                        to_u32(bv.offset, "logical b_off")?,
                        pack_u32_8(bs.as_slice(), "logical b_strides")?,
                    ),
                    None => (am, 0u32, [0u32; 8]),
                };
                (
                    None,
                    None,
                    am,
                    bm,
                    to_u32(a.offset, "logical a_off")?,
                    bo,
                    to_u32(out_shape.rank(), "logical rank")?,
                    pack_u32_8(out_shape.dims(), "logical dims")?,
                    pack_u32_8(a_exp.as_slice(), "logical a_strides")?,
                    bs,
                    0u64,
                    true,
                )
            } else {
                let (at, cu_a, hit_a) =
                    self.strided_copy_any(a_buf, a.dtype.byte_size(), a.offset, out_shape, &a_exp)?;
                let am = require_raw_mem(&at)?;
                let (bt, bm, cu_b, hit_b) = match &b_exp {
                    Some((bv, bb, bs)) => {
                        let (t, cu, hit) = self.strided_copy_any(
                            bb,
                            bv.dtype.byte_size(),
                            bv.offset,
                            out_shape,
                            bs,
                        )?;
                        let m = require_raw_mem(&t)?;
                        (Some(t), m, cu, hit)
                    }
                    None => (None, am, 0u64, true),
                };
                let mut d8 = [0u32; 8];
                let mut s8 = [0u32; 8];
                d8[0] = numel_u32;
                s8[0] = 1;
                (
                    Some(at),
                    bt,
                    am,
                    bm,
                    0u32,
                    0u32,
                    1u32,
                    d8,
                    s8,
                    s8,
                    cu_a + cu_b,
                    hit_a && hit_b,
                )
            };

        let (cu, hit) = self.launch_cached_kernel(
            "logical_any",
            LOGICAL_IGPU_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, a_mem)?;
                ctx.set_arg_mem(k, 1, b_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_u32(k, 4, rank_u32)?;
                ctx.set_arg_u32(k, 5, a_off)?;
                ctx.set_arg_u32(k, 6, b_off)?;
                ctx.set_arg_u32(k, 7, op_code)?;
                ctx.set_arg_i32(k, 8, a_code)?;
                ctx.set_arg_i32(k, 9, b_code)?;
                for i in 0..8 {
                    ctx.set_arg_u32(k, (10 + i) as u32, d8[i])?;
                    ctx.set_arg_u32(k, (18 + i) as u32, as8[i])?;
                    ctx.set_arg_u32(k, (26 + i) as u32, bs8[i])?;
                }
                Ok(())
            },
        )?;
        drop((a_tmp, b_tmp));
        Ok((out, cu + cu_m, hit && hit_m))
    }

    /// Runs `any` (`is_all = false`) or `all` (`is_all = true`) over all elements (`dim = None`) or
    /// along `dim = Some(d)` natively on iGPU for all 17 dtypes, returning a `DType::Bool` buffer.
    pub fn run_any_all(
        &self,
        x: TensorView<'_>,
        dim: Option<usize>,
        keepdim: bool,
        is_all: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = all17_dtype_code(x.dtype);
        let (out_shape, outer, reduce_len, inner) = match dim {
            None => (
                if keepdim {
                    Shape::from(vec![1usize; x.shape.rank()])
                } else {
                    Shape::scalar()
                },
                1usize,
                x.shape.numel(),
                1usize,
            ),
            Some(d) => {
                let sh = reduce_output_shape_local(x.shape, d, keepdim)?;
                let dims = x.shape.dims();
                (
                    sh,
                    dims[..d].iter().product(),
                    dims[d],
                    dims[d + 1..].iter().product(),
                )
            }
        };
        let out_numel = out_shape.numel();
        if out_numel == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        if reduce_len == 0 {
            let fill_byte = u8::from(is_all);
            let buf = self.pool.alloc_from_bytes(&vec![fill_byte; out_numel])?;
            return Ok((out_shape, buf, 0, true));
        }

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(out_numel)?;
        let out_mem = require_raw_mem(&out)?;
        let total = outer * inner;
        let outer_u32 = to_u32(outer, "any_all outer")?;
        let len_u32 = to_u32(reduce_len, "any_all reduce_len")?;
        let inner_u32 = to_u32(inner, "any_all inner")?;
        let _ = to_u32(total, "any_all total")?;

        let (cu, hit) = self.launch_cached_kernel(
            "any_all_dim_any",
            LOGICAL_IGPU_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, outer_u32)?;
                ctx.set_arg_u32(k, 4, len_u32)?;
                ctx.set_arg_u32(k, 5, inner_u32)?;
                ctx.set_arg_u32(k, 6, u32::from(is_all))?;
                ctx.set_arg_i32(k, 7, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs N-D `gather(x, dim, index)` natively on iGPU across all 17 dtypes with bounds validation.
    pub fn run_gather(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let idx_is_i64 = index_is_i64(index.dtype, "gather")?;
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "gather dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        if index.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "gather index rank {} must match input rank {rank}",
                index.shape.rank()
            )));
        }
        for (ax, (&xd, &id)) in x
            .shape
            .dims()
            .iter()
            .zip(index.shape.dims().iter())
            .enumerate()
        {
            if ax != dim && id > xd {
                return Err(FireError::ShapeMismatch(format!(
                    "gather index dim {ax} ({id}) exceeds input dim ({xd})"
                )));
            }
        }
        let numel = index.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let x_buf = require_igpu_buf(&x)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_bytes, x_buf.len())?;
        let x_mem = require_raw_mem(x_buf)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;

        let out = self.pool.alloc_uninit(numel * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let mut meta_bytes = Vec::with_capacity(rank * 8);
        for &d in index.shape.dims() {
            meta_bytes.extend_from_slice(&to_u32(d, "gather idx dim")?.to_le_bytes());
        }
        for &s in x.strides.as_slice() {
            meta_bytes.extend_from_slice(&to_u32(s, "gather src stride")?.to_le_bytes());
        }
        let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
        let meta_mem = require_raw_mem(&meta_buf)?;

        let src_off = to_u32(x.offset, "gather src_off")?;
        let numel_u32 = to_u32(numel, "gather numel")?;
        let rank_u32 = to_u32(rank, "gather rank")?;
        let dim_u32 = to_u32(dim, "gather dim")?;
        let axis_u32 = to_u32(x.shape.dims()[dim], "gather axis_len")?;
        let eb_u32 = to_u32(elem_bytes, "gather elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "gather_bytes_nd",
            GATHER_SELECT_TRI_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, meta_mem)?;
                ctx.set_arg_mem(k, 4, oob_mem)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, idx_off)?;
                ctx.set_arg_u32(k, 7, numel_u32)?;
                ctx.set_arg_u32(k, 8, rank_u32)?;
                ctx.set_arg_u32(k, 9, dim_u32)?;
                ctx.set_arg_u32(k, 10, axis_u32)?;
                ctx.set_arg_u32(k, 11, eb_u32)?;
                ctx.set_arg_i32(k, 12, idx_is_i64)
            },
        )?;
        drop(meta_buf);
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "gather index out of bounds for dim {dim} of size {}",
                x.shape.dims()[dim]
            )));
        }
        Ok((out, cu, hit))
    }

    /// Runs `index_select(x, dim, index)` natively on iGPU across all 17 dtypes with bounds validation.
    pub fn run_index_select(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let idx_is_i64 = index_is_i64(index.dtype, "index_select")?;
        let rank = x.shape.rank();
        if rank == 0 || dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "index_select dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        if index.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_select index must be 1-D, got {}",
                index.shape
            )));
        }
        let dims = x.shape.dims();
        let src_dim = dims[dim];
        let out_dim = index.shape.dims()[0];
        let mut out_dims = dims.to_vec();
        out_dims[dim] = out_dim;
        let out_shape = Shape::try_new(&out_dims)?;
        let total = out_shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let (idx_mem, idx_off, _idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out = self.pool.alloc_uninit(total * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer: usize = dims[..dim].iter().product();
        let inner: usize = dims[dim + 1..].iter().product();
        let outer_u32 = to_u32(outer, "index_select outer")?;
        let src_dim_u32 = to_u32(src_dim, "index_select src_dim")?;
        let out_dim_u32 = to_u32(out_dim, "index_select out_dim")?;
        let inner_u32 = to_u32(inner, "index_select inner")?;
        let eb_u32 = to_u32(elem_bytes, "index_select elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "index_select_bytes",
            GATHER_SELECT_TRI_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, x_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, src_dim_u32)?;
                ctx.set_arg_u32(k, 8, out_dim_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_u32(k, 10, eb_u32)?;
                ctx.set_arg_i32(k, 11, idx_is_i64)
            },
        )?;
        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_select index out of bounds for dim {dim} of size {src_dim}"
            )));
        }
        Ok((out_shape, out, cu, hit))
    }

    /// Runs broadcasted `masked_fill(x, mask, value)` natively on iGPU across all 17 dtypes.
    pub fn run_masked_fill(
        &self,
        x: TensorView<'_>,
        mask: TensorView<'_>,
        value: f64,
        out_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let elem_bytes = x.dtype.byte_size();
        let bits = encode_scalar_raw_bits(x.dtype, value);
        let mut scalar_bytes = vec![0u8; elem_bytes];
        if elem_bytes <= 8 {
            scalar_bytes.copy_from_slice(&bits.to_le_bytes()[..elem_bytes]);
        } else {
            scalar_bytes[..8].copy_from_slice(&bits.to_le_bytes());
        }
        let fill_buf = self.pool.alloc_from_bytes(&scalar_bytes)?;
        let fill_storage = crate::StorageBuffer::Igpu(fill_buf);
        let scalar_shape = Shape::scalar();
        let scalar_strides = Strides::contiguous(&scalar_shape);
        let fill_view = TensorView {
            buf: &fill_storage,
            shape: &scalar_shape,
            strides: &scalar_strides,
            offset: 0,
            dtype: x.dtype,
        };
        self.run_where(mask, fill_view, x, out_shape)
    }

    /// Runs `tril` (`upper = false`) or `triu` (`upper = true`) natively on iGPU across all 17 dtypes.
    pub fn run_tril_triu(
        &self,
        x: TensorView<'_>,
        diagonal: isize,
        upper: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dims = x.shape.dims();
        if dims.len() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "tril/triu requires input rank >= 2, got {}",
                x.shape
            )));
        }
        let total = x.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if total == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let rows = dims[dims.len() - 2];
        let cols = dims[dims.len() - 1];
        let batch: usize = dims[..dims.len() - 2].iter().product();

        let (x_mem, x_off, _x_tmp) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(total * elem_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let batch_u32 = to_u32(batch, "tril_triu batch")?;
        let rows_u32 = to_u32(rows, "tril_triu rows")?;
        let cols_u32 = to_u32(cols, "tril_triu cols")?;
        let eb_u32 = to_u32(elem_bytes, "tril_triu elem_bytes")?;

        let (cu, hit) = self.launch_cached_kernel(
            "tril_triu_bytes",
            GATHER_SELECT_TRI_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, batch_u32)?;
                ctx.set_arg_u32(k, 4, rows_u32)?;
                ctx.set_arg_u32(k, 5, cols_u32)?;
                ctx.set_arg_i64(k, 6, diagonal as i64)?;
                ctx.set_arg_u32(k, 7, u32::from(upper))?;
                ctx.set_arg_u32(k, 8, eb_u32)
            },
        )?;
        Ok((out, cu, hit))
    }

    /// Runs stable `topk` along `dim` natively on iGPU across all 15 non-complex dtypes
    /// (including `I16`, `U16`, `U32`, `U64`, `F64`), returning `(out_shape, values, i32_indices, cu, hit)`.
    pub fn run_topk(
        &self,
        x: TensorView<'_>,
        k: usize,
        dim: usize,
        largest: bool,
        _sorted: bool,
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        if matches!(x.dtype, DType::Complex64 | DType::Complex128) {
            return Err(FireError::DTypeMismatch(format!(
                "sort/topk does not support complex dtype {}",
                x.dtype
            )));
        }
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "topk dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let axis = dims[dim];
        if k > axis {
            return Err(FireError::OutOfBounds(format!(
                "selected index k ({k}) out of range for dim {dim} (size {axis})"
            )));
        }
        if axis > i32::MAX as usize {
            return Err(FireError::OutOfBounds(format!(
                "topk dim {dim} size {axis} exceeds I32"
            )));
        }
        let mut out_dims = dims.to_vec();
        out_dims[dim] = k;
        let out_shape = Shape::try_new(&out_dims)?;
        let out_numel = out_shape.numel();
        let elem_bytes = x.dtype.byte_size();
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
        let slices = outer * inner;

        let vals = self.pool.alloc_uninit(out_numel * elem_bytes)?;
        let idxs = self.pool.alloc_uninit(out_numel * 4)?;
        let scratch = self.pool.alloc_uninit(slices * axis * 4)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;
        let scratch_mem = require_raw_mem(&scratch)?;

        let outer_u32 = to_u32(outer, "topk outer")?;
        let axis_u32 = to_u32(axis, "topk axis")?;
        let inner_u32 = to_u32(inner, "topk inner")?;
        let k_u32 = to_u32(k, "topk k")?;
        let eb_u32 = to_u32(elem_bytes, "topk elem_bytes")?;
        let dtype_code = all17_dtype_code(x.dtype);

        let (cu, hit) = self.launch_cached_kernel(
            "sort_heapsort_any",
            SORT_TOPK_UNIQUE_SRC,
            &[slices],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, x_mem)?;
                ctx.set_arg_mem(kh, 1, vals_mem)?;
                ctx.set_arg_mem(kh, 2, idxs_mem)?;
                ctx.set_arg_mem(kh, 3, scratch_mem)?;
                ctx.set_arg_u32(kh, 4, x_off)?;
                ctx.set_arg_u32(kh, 5, outer_u32)?;
                ctx.set_arg_u32(kh, 6, axis_u32)?;
                ctx.set_arg_u32(kh, 7, inner_u32)?;
                ctx.set_arg_u32(kh, 8, k_u32)?;
                ctx.set_arg_u32(kh, 9, u32::from(largest))?;
                ctx.set_arg_u32(kh, 10, eb_u32)?;
                ctx.set_arg_i32(kh, 11, dtype_code)
            },
        )?;
        drop(scratch);
        Ok((out_shape, vals, idxs, cu, hit))
    }

    /// Runs stable `sort` along `dim` natively on iGPU across all 15 non-complex dtypes,
    /// returning `(sorted_values, i32_indices, compile_us, hit)`.
    pub fn run_sort(
        &self,
        x: TensorView<'_>,
        dim: usize,
        descending: bool,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dims = x.shape.dims();
        if dim >= dims.len() {
            return Err(FireError::InvalidArgument(format!(
                "sort dim {dim} out of range for shape {}",
                x.shape
            )));
        }
        let (_, vals, idxs, cu, hit) = self.run_topk(x, dims[dim], dim, descending, true)?;
        Ok((vals, idxs, cu, hit))
    }

    /// Runs `unique` natively on iGPU across all 15 non-complex dtypes, returning
    /// `(unique_vals, unique_len, optional_i64_inverse, optional_i64_counts, compile_us, hit)`.
    #[allow(clippy::type_complexity)]
    pub fn run_unique(
        &self,
        x: TensorView<'_>,
        sorted: bool,
        return_inverse: bool,
        return_counts: bool,
    ) -> FireResult<(
        IgpuBuffer,
        usize,
        Option<IgpuBuffer>,
        Option<IgpuBuffer>,
        u64,
        bool,
    )> {
        if matches!(x.dtype, DType::Complex64 | DType::Complex128) {
            return Err(FireError::DTypeMismatch(format!(
                "unique does not support complex dtype {}",
                x.dtype
            )));
        }
        let numel = x.shape.numel();
        let elem_bytes = x.dtype.byte_size();
        if numel == 0 {
            let inv = if return_inverse {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            let cnt = if return_counts {
                Some(self.pool.alloc_zeroed(0)?)
            } else {
                None
            };
            return Ok((self.pool.alloc_zeroed(0)?, 0, inv, cnt, 0, true));
        }

        let (flat_buf, cu0, hit0) = match self.materialize_contiguous(x)? {
            Some(v) => v,
            None => {
                return Err(FireError::BackendError(
                    "Failed to materialize tensor for unique on iGPU".into(),
                ))
            }
        };
        let flat_shape = Shape::new(&[numel]);
        let flat_strides = Strides::contiguous(&flat_shape);
        let flat_storage = crate::StorageBuffer::Igpu(flat_buf);
        let flat_view = TensorView {
            buf: &flat_storage,
            shape: &flat_shape,
            strides: &flat_strides,
            offset: 0,
            dtype: x.dtype,
        };
        let (sorted_vals, sorted_idxs, cu1, hit1) = self.run_sort(flat_view, 0, false)?;

        let uniq_vals_full = self.pool.alloc_uninit(numel * elem_bytes)?;
        let inv_buf = self
            .pool
            .alloc_uninit(if return_inverse { numel * 8 } else { 8 })?;
        let counts_full = self
            .pool
            .alloc_uninit(if return_counts { numel * 8 } else { 8 })?;
        let first_pos_buf = self.pool.alloc_uninit(numel * 4)?;
        let uniq_len_buf = self.pool.alloc_zeroed(4)?;

        let sv_mem = require_raw_mem(&sorted_vals)?;
        let si_mem = require_raw_mem(&sorted_idxs)?;
        let uv_mem = require_raw_mem(&uniq_vals_full)?;
        let inv_mem = require_raw_mem(&inv_buf)?;
        let cnt_mem = require_raw_mem(&counts_full)?;
        let fp_mem = require_raw_mem(&first_pos_buf)?;
        let ul_mem = require_raw_mem(&uniq_len_buf)?;

        let numel_u32 = to_u32(numel, "unique numel")?;
        let eb_u32 = to_u32(elem_bytes, "unique elem_bytes")?;
        let dtype_code = all17_dtype_code(x.dtype);

        let (cu2, hit2) = self.launch_cached_kernel(
            "unique_compact_sorted",
            SORT_TOPK_UNIQUE_SRC,
            &[1],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, sv_mem)?;
                ctx.set_arg_mem(k, 1, si_mem)?;
                ctx.set_arg_mem(k, 2, uv_mem)?;
                ctx.set_arg_mem(k, 3, inv_mem)?;
                ctx.set_arg_mem(k, 4, cnt_mem)?;
                ctx.set_arg_mem(k, 5, fp_mem)?;
                ctx.set_arg_mem(k, 6, ul_mem)?;
                ctx.set_arg_u32(k, 7, numel_u32)?;
                ctx.set_arg_u32(k, 8, eb_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)?;
                ctx.set_arg_u32(k, 10, u32::from(return_inverse))?;
                ctx.set_arg_u32(k, 11, u32::from(return_counts))
            },
        )?;
        let uniq_len = self.pool.read_u32_scalar(&uniq_len_buf)? as usize;

        if sorted || uniq_len <= 1 {
            let out_vals = self.pool.alloc_uninit(uniq_len * elem_bytes)?;
            self.pool
                .copy_buffer_range(&uniq_vals_full, 0, &out_vals, 0, uniq_len * elem_bytes)?;
            let out_counts = if return_counts {
                let c = self.pool.alloc_uninit(uniq_len * 8)?;
                self.pool
                    .copy_buffer_range(&counts_full, 0, &c, 0, uniq_len * 8)?;
                Some(c)
            } else {
                None
            };
            let out_inv = if return_inverse { Some(inv_buf) } else { None };
            return Ok((
                out_vals,
                uniq_len,
                out_inv,
                out_counts,
                cu0 + cu1 + cu2,
                hit0 && hit1 && hit2,
            ));
        }

        // Preserve first-occurrence order when `sorted == false` by sorting `first_pos[0..uniq_len]`.
        let fp_shape = Shape::new(&[uniq_len]);
        let fp_strides = Strides::contiguous(&fp_shape);
        let fp_storage = crate::StorageBuffer::Igpu(first_pos_buf);
        let fp_view = TensorView {
            buf: &fp_storage,
            shape: &fp_shape,
            strides: &fp_strides,
            offset: 0,
            dtype: DType::I32,
        };
        let (_, order_buf, cu3, hit3) = self.run_sort(fp_view, 0, false)?;

        let out_vals = self.pool.alloc_uninit(uniq_len * elem_bytes)?;
        let out_counts_buf =
            self.pool
                .alloc_uninit(if return_counts { uniq_len * 8 } else { 8 })?;
        let old_to_new = self.pool.alloc_uninit(uniq_len * 4)?;
        let ord_mem = require_raw_mem(&order_buf)?;
        let ov_mem = require_raw_mem(&out_vals)?;
        let oc_mem = require_raw_mem(&out_counts_buf)?;
        let otn_mem = require_raw_mem(&old_to_new)?;
        let ul_u32 = to_u32(uniq_len, "unique uniq_len")?;

        let (cu4, hit4) = self.launch_cached_kernel(
            "unique_reorder_unsorted",
            SORT_TOPK_UNIQUE_SRC,
            &[uniq_len],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, uv_mem)?;
                ctx.set_arg_mem(k, 1, cnt_mem)?;
                ctx.set_arg_mem(k, 2, ord_mem)?;
                ctx.set_arg_mem(k, 3, ov_mem)?;
                ctx.set_arg_mem(k, 4, oc_mem)?;
                ctx.set_arg_mem(k, 5, otn_mem)?;
                ctx.set_arg_u32(k, 6, ul_u32)?;
                ctx.set_arg_u32(k, 7, eb_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(return_counts))
            },
        )?;

        let mut total_cu = cu0 + cu1 + cu2 + cu3 + cu4;
        let mut all_hit = hit0 && hit1 && hit2 && hit3 && hit4;
        let out_inv = if return_inverse {
            let (cu5, hit5) = self.launch_cached_kernel(
                "unique_remap_inverse",
                SORT_TOPK_UNIQUE_SRC,
                &[numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, inv_mem)?;
                    ctx.set_arg_mem(k, 1, otn_mem)?;
                    ctx.set_arg_u32(k, 2, numel_u32)
                },
            )?;
            total_cu += cu5;
            all_hit &= hit5;
            Some(inv_buf)
        } else {
            None
        };
        let out_counts = if return_counts {
            Some(out_counts_buf)
        } else {
            None
        };
        Ok((out_vals, uniq_len, out_inv, out_counts, total_cu, all_hit))
    }
}
