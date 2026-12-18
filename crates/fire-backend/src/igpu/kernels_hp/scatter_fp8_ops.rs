use fire_types::{DType, FireError, FireResult, Strides};

use crate::igpu::kernels::float_or_fp8_dtype_code;
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, pack_u32_8, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

use super::scatter_fp8_src::{
    scaled_mm_fp8_source, CAST_ANY_FP8_SRC, INDEX_ADD_F32_SRC, INDEX_ADD_I64_SRC,
    INDEX_ADD_U32_SRC, INDEX_COPY_BYTES_SRC, INDEX_FILL_BYTES_SRC, SCATTER_ADD_F32_ND_SRC,
    SCATTER_ADD_F32_SRC, SCATTER_ADD_I64_ND_SRC, SCATTER_ADD_I64_SRC, SCATTER_ADD_U32_ND_SRC,
    SCATTER_ADD_U32_SRC, SCATTER_BYTES_ND_SRC, SCATTER_BYTES_SRC, SCATTER_SCALAR_BYTES_ND_SRC,
    SCATTER_SCALAR_BYTES_SRC, TAKE_ALONG_DIM_BYTES_ND_SRC, TAKE_ALONG_DIM_BYTES_SRC,
};
use super::{checked_dim_product, checked_out_bytes, merge_telemetry, pack_u32_meta};

#[inline]
fn fp8_kind_code(dtype: DType, label: &str) -> FireResult<i32> {
    match dtype {
        DType::F8E4M3Fn => Ok(0),
        DType::F8E5M2 => Ok(1),
        other => Err(FireError::DTypeMismatch(format!(
            "scaled_mm {label} must be F8E4M3Fn or F8E5M2, got {other}"
        ))),
    }
}

#[inline]
fn any_igpu_fp8_dtype_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::F32 => Ok(0),
        DType::F16 => Ok(1),
        DType::BF16 => Ok(2),
        DType::I32 => Ok(3),
        DType::I64 => Ok(4),
        DType::I8 => Ok(5),
        DType::U8 => Ok(6),
        DType::Bool => Ok(7),
        DType::F8E4M3Fn => Ok(8),
        DType::F8E5M2 => Ok(9),
        DType::I16
        | DType::U16
        | DType::U32
        | DType::U64
        | DType::F64
        | DType::Complex64
        | DType::Complex128 => Err(FireError::DTypeMismatch(format!(
            "{op} does not support {dtype} natively in legacy FP8 iGPU kernel"
        ))),
    }
}

#[inline]
fn small_int_add_code(dtype: DType, op: &str) -> FireResult<i32> {
    match dtype {
        DType::I32 | DType::U32 => Ok(0),
        DType::I8 => Ok(1),
        DType::U8 => Ok(2),
        DType::Bool => Ok(3),
        DType::I16 => Ok(4),
        DType::U16 => Ok(5),
        other => Err(FireError::DTypeMismatch(format!(
            "{op} small integer OpenCL kernel does not support {other}"
        ))),
    }
}

#[inline]
fn encode_scalar_bits_hp(dtype: DType, val: f64) -> u64 {
    match dtype {
        DType::F32 | DType::Complex64 => u64::from((val as f32).to_bits()),
        DType::F16 => u64::from(DType::f32_to_f16_bits(val as f32)),
        DType::BF16 => u64::from(DType::f32_to_bf16_bits(val as f32)),
        DType::F8E4M3Fn => u64::from(DType::f32_to_f8e4m3fn_bits(val as f32)),
        DType::F8E5M2 => u64::from(DType::f32_to_f8e5m2_bits(val as f32)),
        DType::F64 | DType::Complex128 => val.to_bits(),
        DType::I32 => u64::from((val as i32) as u32),
        DType::I64 => (val as i64) as u64,
        DType::I16 => u64::from((val as i16) as u16),
        DType::U16 => u64::from(val as u16),
        DType::U32 => u64::from(val as u32),
        DType::U64 => val as u64,
        DType::I8 => u64::from((val as i8) as u8),
        DType::U8 => u64::from(val as u8),
        DType::Bool => u64::from(val != 0.0),
    }
}

fn validate_scatter_hp(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    src: Option<&TensorView<'_>>,
    op: &str,
) -> FireResult<()> {
    let _ = index_is_i64(index.dtype, op)?;
    if let Some(sv) = src {
        if x.dtype != sv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: dtype mismatch between self ({}) and src ({})",
                x.dtype, sv.dtype
            )));
        }
    }

    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if index.shape.rank() != 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index rank {} must match self rank 0",
                index.shape.rank()
            )));
        }
        if let Some(sv) = src {
            if sv.shape.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: src rank {} must match self rank 0",
                    sv.shape.rank()
                )));
            }
        }
        return Ok(());
    }

    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if index.shape.numel() == 0 {
        return Ok(());
    }
    if index.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index rank {} must match self rank {rank}",
            index.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let idx_dims = index.shape.dims();
    for d in 0..rank {
        if d != dim && idx_dims[d] > x_dims[d] {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: index shape {} exceeds self shape {} at dim {d}",
                index.shape, x.shape
            )));
        }
    }
    if let Some(sv) = src {
        if sv.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: src rank {} must match self rank {rank}",
                sv.shape.rank()
            )));
        }
        let s_dims = sv.shape.dims();
        for d in 0..rank {
            if idx_dims[d] > s_dims[d] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: index shape {} exceeds src shape {} at dim {d}",
                    index.shape, sv.shape
                )));
            }
        }
    }
    Ok(())
}

fn validate_index_source_hp(
    x: &TensorView<'_>,
    dim: usize,
    index: &TensorView<'_>,
    source: &TensorView<'_>,
    op: &str,
) -> FireResult<()> {
    let _ = index_is_i64(index.dtype, op)?;
    if index.shape.rank() > 1 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: index must be 0-D or 1-D, got {}",
            index.shape
        )));
    }
    if x.dtype != source.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: dtype mismatch between self ({}) and source ({})",
            x.dtype, source.dtype
        )));
    }
    let idx_len = index.shape.numel();
    let rank = x.shape.rank();
    if rank == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: dimension {dim} out of range for 0-D scalar"
            )));
        }
        if source.shape.rank() > 1 || source.shape.numel() != idx_len {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} incompatible with 0-D self and index length {idx_len}",
                source.shape
            )));
        }
        return Ok(());
    }
    if dim >= rank {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dimension {dim} out of range for shape {}",
            x.shape
        )));
    }
    if source.shape.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: source rank {} must match self rank {rank}",
            source.shape.rank()
        )));
    }
    let x_dims = x.shape.dims();
    let s_dims = source.shape.dims();
    for d in 0..rank {
        let expected = if d == dim { idx_len } else { x_dims[d] };
        if s_dims[d] != expected {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: source shape {} must match expected size {expected} at dim {d} (self {})",
                source.shape, x.shape
            )));
        }
    }
    Ok(())
}

impl IgpuContext {
    /// Runs out-of-place `scatter(x, dim, index, src)` natively on iGPU for any dtype with atomic OOB checking.
    pub fn run_scatter(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_hp(&x, dim, &index, Some(&src), "scatter")?;
        let is_i64 = index_is_i64(index.dtype, "scatter")?;
        let elem_size = x.dtype.byte_size();
        let src_buf = require_igpu_buf(&src)?;
        validate_view_bounds(src.offset, src.shape, src.strides, elem_size, src_buf.len())?;

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return Ok((out, cu_mat, hit_mat));
        }

        // Map 0-D scalar scatter to a 1-element 1-D layout `[1]`.
        let (rank, x_dim_size, idx_dims, src_strides, out_strides_vec) = if x.shape.rank() == 0 {
            (1usize, 1usize, vec![1usize], vec![1usize], vec![1usize])
        } else {
            let out_st = Strides::contiguous(x.shape);
            (
                x.shape.rank(),
                x.shape.dims()[dim],
                index.shape.dims().to_vec(),
                src.strides.as_slice().to_vec(),
                out_st.as_slice().to_vec(),
            )
        };
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let src_mem = require_raw_mem(src_buf)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(idx_numel, "scatter idx_numel")?;
        let eb_u32 = to_u32(elem_size, "scatter elem_bytes")?;
        let rank_u32 = to_u32(rank, "scatter rank")?;
        let dim_u32 = to_u32(dim, "scatter dim")?;
        let xdim_u32 = to_u32(x_dim_size, "scatter x_dim_size")?;
        let src_off_u32 = to_u32(src.offset, "scatter src_off")?;

        let (cu_k, hit_k) = if rank <= 8 {
            let id8 = pack_u32_8(&idx_dims, "scatter idx_dims")?;
            let ss8 = pack_u32_8(&src_strides, "scatter src_strides")?;
            let os8 = pack_u32_8(&out_strides_vec, "scatter out_strides")?;
            self.launch_cached_kernel(
                "scatter_bytes",
                SCATTER_BYTES_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, eb_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, idx_off)?;
                    ctx.set_arg_u32(k, 10, src_off_u32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, ss8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, os8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes =
                pack_u32_meta(&[&idx_dims, &src_strides, &out_strides_vec], "scatter_nd")?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "scatter_bytes_nd",
                SCATTER_BYTES_ND_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, meta_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, eb_u32)?;
                    ctx.set_arg_u32(k, 7, rank_u32)?;
                    ctx.set_arg_u32(k, 8, dim_u32)?;
                    ctx.set_arg_u32(k, 9, xdim_u32)?;
                    ctx.set_arg_u32(k, 10, idx_off)?;
                    ctx.set_arg_u32(k, 11, src_off_u32)?;
                    ctx.set_arg_i32(k, 12, is_i64)
                },
            )?;
            drop(meta_buf);
            res
        };
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs out-of-place `scatter(x, dim, index, value)` natively on iGPU for all 11 dtypes
    /// (including `F64`, `I64`, `I32`, FP8) preserving full `f64` scalar precision.
    pub fn run_scatter_scalar(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        value: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_hp(&x, dim, &index, None, "scatter_scalar")?;
        let is_i64 = index_is_i64(index.dtype, "scatter_scalar")?;
        let elem_size = x.dtype.byte_size();

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return Ok((out, cu_mat, hit_mat));
        }

        let (rank, x_dim_size, idx_dims, out_strides_vec) = if x.shape.rank() == 0 {
            (1usize, 1usize, vec![1usize], vec![1usize])
        } else {
            let out_st = Strides::contiguous(x.shape);
            (
                x.shape.rank(),
                x.shape.dims()[dim],
                index.shape.dims().to_vec(),
                out_st.as_slice().to_vec(),
            )
        };
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_scalar: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(idx_numel, "scatter_scalar idx_numel")?;
        let eb_u32 = to_u32(elem_size, "scatter_scalar elem_bytes")?;
        let rank_u32 = to_u32(rank, "scatter_scalar rank")?;
        let dim_u32 = to_u32(dim, "scatter_scalar dim")?;
        let xdim_u32 = to_u32(x_dim_size, "scatter_scalar x_dim_size")?;
        let raw_bits = encode_scalar_bits_hp(x.dtype, value) as i64;

        let (cu_k, hit_k) = if rank <= 8 {
            let id8 = pack_u32_8(&idx_dims, "scatter_scalar idx_dims")?;
            let os8 = pack_u32_8(&out_strides_vec, "scatter_scalar out_strides")?;
            self.launch_cached_kernel(
                "scatter_scalar_bytes",
                SCATTER_SCALAR_BYTES_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, oob_mem)?;
                    ctx.set_arg_u32(k, 3, n_u32)?;
                    ctx.set_arg_u32(k, 4, eb_u32)?;
                    ctx.set_arg_u32(k, 5, rank_u32)?;
                    ctx.set_arg_u32(k, 6, dim_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_i64(k, 9, raw_bits)?;
                    ctx.set_arg_i32(k, 10, is_i64)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (11 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (19 + i) as u32, os8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes = pack_u32_meta(&[&idx_dims, &out_strides_vec], "scatter_scalar_nd")?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "scatter_scalar_bytes_nd",
                SCATTER_SCALAR_BYTES_ND_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, out_mem)?;
                    ctx.set_arg_mem(k, 2, meta_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, eb_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, idx_off)?;
                    ctx.set_arg_i64(k, 10, raw_bits)?;
                    ctx.set_arg_i32(k, 11, is_i64)
                },
            )?;
            drop(meta_buf);
            res
        };
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_scalar: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs race-free atomic `scatter_add(x, dim, index, src)` natively on iGPU across
    /// `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2` (atomic float-CAS) and `I32`/`I64`/`I8`/`U8`/`Bool`
    /// (atomic integer / wait-free dual-32-bit `I64` add) with atomic OOB checking.
    pub fn run_scatter_add_hp(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        src: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_scatter_hp(&x, dim, &index, Some(&src), "scatter_add")?;
        let is_i64 = index_is_i64(index.dtype, "scatter_add")?;
        let elem_size = x.dtype.byte_size();
        let src_buf = require_igpu_buf(&src)?;
        validate_view_bounds(src.offset, src.shape, src.strides, elem_size, src_buf.len())?;

        if x.dtype == DType::F64 {
            return Err(FireError::DTypeMismatch(
                "scatter_add does not support F64 natively on iGPU".into(),
            ));
        }

        let idx_numel = index.shape.numel();
        if idx_numel == 0 {
            return self.materialize_contiguous_required(x);
        }

        let (rank, x_dim_size, idx_dims, src_strides, out_strides_vec) = if x.shape.rank() == 0 {
            (1usize, 1usize, vec![1usize], vec![1usize], vec![1usize])
        } else {
            let out_st = Strides::contiguous(x.shape);
            (
                x.shape.rank(),
                x.shape.dims()[dim],
                index.shape.dims().to_vec(),
                src.strides.as_slice().to_vec(),
                out_st.as_slice().to_vec(),
            )
        };
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_add: index out of bounds for empty dimension {dim}"
            )));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let src_mem = require_raw_mem(src_buf)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(idx_numel, "scatter_add idx_numel")?;
        let rank_u32 = to_u32(rank, "scatter_add rank")?;
        let dim_u32 = to_u32(dim, "scatter_add dim")?;
        let xdim_u32 = to_u32(x_dim_size, "scatter_add x_dim_size")?;
        let src_off_u32 = to_u32(src.offset, "scatter_add src_off")?;

        if x.dtype.is_floating_point() {
            let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
            let (acc_f32, mut cu_acc, mut hit_acc) = self.cast_view_to_f32_buf(x)?;
            let acc_mem = require_raw_mem(&acc_f32)?;

            let (cu_k, hit_k) = if rank <= 8 {
                let id8 = pack_u32_8(&idx_dims, "scatter_add idx_dims")?;
                let ss8 = pack_u32_8(&src_strides, "scatter_add src_strides")?;
                let os8 = pack_u32_8(&out_strides_vec, "scatter_add out_strides")?;
                self.launch_cached_kernel(
                    "scatter_add_f32",
                    SCATTER_ADD_F32_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, acc_mem)?;
                        ctx.set_arg_mem(k, 3, oob_mem)?;
                        ctx.set_arg_u32(k, 4, n_u32)?;
                        ctx.set_arg_u32(k, 5, rank_u32)?;
                        ctx.set_arg_u32(k, 6, dim_u32)?;
                        ctx.set_arg_u32(k, 7, xdim_u32)?;
                        ctx.set_arg_u32(k, 8, idx_off)?;
                        ctx.set_arg_u32(k, 9, src_off_u32)?;
                        ctx.set_arg_i32(k, 10, is_i64)?;
                        ctx.set_arg_i32(k, 11, dtype_code)?;
                        for i in 0..8 {
                            ctx.set_arg_u32(k, (12 + i) as u32, id8[i])?;
                            ctx.set_arg_u32(k, (20 + i) as u32, ss8[i])?;
                            ctx.set_arg_u32(k, (28 + i) as u32, os8[i])?;
                        }
                        Ok(())
                    },
                )?
            } else {
                let meta_bytes = pack_u32_meta(
                    &[&idx_dims, &src_strides, &out_strides_vec],
                    "scatter_add_nd",
                )?;
                let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let res = self.launch_cached_kernel(
                    "scatter_add_f32_nd",
                    SCATTER_ADD_F32_ND_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, acc_mem)?;
                        ctx.set_arg_mem(k, 3, meta_mem)?;
                        ctx.set_arg_mem(k, 4, oob_mem)?;
                        ctx.set_arg_u32(k, 5, n_u32)?;
                        ctx.set_arg_u32(k, 6, rank_u32)?;
                        ctx.set_arg_u32(k, 7, dim_u32)?;
                        ctx.set_arg_u32(k, 8, xdim_u32)?;
                        ctx.set_arg_u32(k, 9, idx_off)?;
                        ctx.set_arg_u32(k, 10, src_off_u32)?;
                        ctx.set_arg_i32(k, 11, is_i64)?;
                        ctx.set_arg_i32(k, 12, dtype_code)
                    },
                )?;
                drop(meta_buf);
                res
            };
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
            drop(idx_tmp);

            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_add: index out of bounds for dimension {dim} with size {x_dim_size}"
                )));
            }
            return if x.dtype == DType::F32 {
                Ok((acc_f32, cu_acc, hit_acc))
            } else {
                let (out, cu_c, hit_c) =
                    self.cast_f32_to_float_or_fp8(&acc_f32, x.shape.numel(), x.dtype)?;
                (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_c, hit_c);
                Ok((out, cu_acc, hit_acc))
            };
        }

        if matches!(x.dtype, DType::I64 | DType::U64) {
            let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
            let out_mem = require_raw_mem(&out)?;
            let (cu_k, hit_k) = if rank <= 8 {
                let id8 = pack_u32_8(&idx_dims, "scatter_add idx_dims")?;
                let ss8 = pack_u32_8(&src_strides, "scatter_add src_strides")?;
                let os8 = pack_u32_8(&out_strides_vec, "scatter_add out_strides")?;
                self.launch_cached_kernel(
                    "scatter_add_i64",
                    SCATTER_ADD_I64_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_mem(k, 3, oob_mem)?;
                        ctx.set_arg_u32(k, 4, n_u32)?;
                        ctx.set_arg_u32(k, 5, rank_u32)?;
                        ctx.set_arg_u32(k, 6, dim_u32)?;
                        ctx.set_arg_u32(k, 7, xdim_u32)?;
                        ctx.set_arg_u32(k, 8, idx_off)?;
                        ctx.set_arg_u32(k, 9, src_off_u32)?;
                        ctx.set_arg_i32(k, 10, is_i64)?;
                        for i in 0..8 {
                            ctx.set_arg_u32(k, (11 + i) as u32, id8[i])?;
                            ctx.set_arg_u32(k, (19 + i) as u32, ss8[i])?;
                            ctx.set_arg_u32(k, (27 + i) as u32, os8[i])?;
                        }
                        Ok(())
                    },
                )?
            } else {
                let meta_bytes = pack_u32_meta(
                    &[&idx_dims, &src_strides, &out_strides_vec],
                    "scatter_add_nd",
                )?;
                let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
                let meta_mem = require_raw_mem(&meta_buf)?;
                let res = self.launch_cached_kernel(
                    "scatter_add_i64_nd",
                    SCATTER_ADD_I64_ND_SRC,
                    &[idx_numel],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, idx_mem)?;
                        ctx.set_arg_mem(k, 1, src_mem)?;
                        ctx.set_arg_mem(k, 2, out_mem)?;
                        ctx.set_arg_mem(k, 3, meta_mem)?;
                        ctx.set_arg_mem(k, 4, oob_mem)?;
                        ctx.set_arg_u32(k, 5, n_u32)?;
                        ctx.set_arg_u32(k, 6, rank_u32)?;
                        ctx.set_arg_u32(k, 7, dim_u32)?;
                        ctx.set_arg_u32(k, 8, xdim_u32)?;
                        ctx.set_arg_u32(k, 9, idx_off)?;
                        ctx.set_arg_u32(k, 10, src_off_u32)?;
                        ctx.set_arg_i32(k, 11, is_i64)
                    },
                )?;
                drop(meta_buf);
                res
            };
            drop(idx_tmp);
            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "scatter_add: index out of bounds for dimension {dim} with size {x_dim_size}"
                )));
            }
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
            return Ok((out, cu, hit));
        }

        let small_code = small_int_add_code(x.dtype, "scatter_add")?;
        let (acc_u32, mut cu_acc, mut hit_acc) = self.widen_small_int_to_u32_buf(x, small_code)?;
        let acc_mem = require_raw_mem(&acc_u32)?;
        let (cu_k, hit_k) = if rank <= 8 {
            let id8 = pack_u32_8(&idx_dims, "scatter_add idx_dims")?;
            let ss8 = pack_u32_8(&src_strides, "scatter_add src_strides")?;
            let os8 = pack_u32_8(&out_strides_vec, "scatter_add out_strides")?;
            self.launch_cached_kernel(
                "scatter_add_u32",
                SCATTER_ADD_U32_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, rank_u32)?;
                    ctx.set_arg_u32(k, 6, dim_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_u32(k, 9, src_off_u32)?;
                    ctx.set_arg_i32(k, 10, is_i64)?;
                    ctx.set_arg_i32(k, 11, small_code)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, id8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, ss8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, os8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes = pack_u32_meta(
                &[&idx_dims, &src_strides, &out_strides_vec],
                "scatter_add_nd",
            )?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "scatter_add_u32_nd",
                SCATTER_ADD_U32_ND_SRC,
                &[idx_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, meta_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, idx_off)?;
                    ctx.set_arg_u32(k, 10, src_off_u32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    ctx.set_arg_i32(k, 12, small_code)
                },
            )?;
            drop(meta_buf);
            res
        };
        (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "scatter_add: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        if small_code == 0 {
            Ok((acc_u32, cu_acc, hit_acc))
        } else {
            let (out, cu_n, hit_n) =
                self.narrow_u32_to_small_int_buf(&acc_u32, x.shape.numel(), small_code)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_n, hit_n);
            Ok((out, cu_acc, hit_acc))
        }
    }

    /// Runs `take_along_dim(x, indices, dim)` natively on iGPU with non-`dim` broadcasting,
    /// negative index normalization, and atomic OOB detection for any dtype.
    pub fn run_take_along_dim(
        &self,
        x: TensorView<'_>,
        indices: TensorView<'_>,
        dim: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_i64 = index_is_i64(indices.dtype, "take_along_dim")?;
        let elem_size = x.dtype.byte_size();
        let x_buf = require_igpu_buf(&x)?;
        let idx_buf = require_igpu_buf(&indices)?;
        validate_view_bounds(x.offset, x.shape, x.strides, elem_size, x_buf.len())?;
        validate_view_bounds(
            indices.offset,
            indices.shape,
            indices.strides,
            indices.dtype.byte_size(),
            idx_buf.len(),
        )?;

        let rank = x.shape.rank();
        if indices.shape.rank() != rank {
            return Err(FireError::ShapeMismatch(format!(
                "take_along_dim: input rank {rank} must match indices rank {}",
                indices.shape.rank()
            )));
        }

        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "take_along_dim: dimension {dim} out of range for 0-D scalar"
                )));
            }
            let (cu_c, hit_c) = self.check_indices_oob_igpu(indices, 1, true, "take_along_dim")?;
            let (out, cu_m, hit_m) = self.materialize_contiguous_required(x)?;
            let (cu, hit) = merge_telemetry(cu_c, hit_c, cu_m, hit_m);
            return Ok((out, cu, hit));
        }

        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "take_along_dim: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let x_dims = x.shape.dims();
        let idx_dims = indices.shape.dims();
        let x_s = x.strides.as_slice();
        let idx_s = indices.strides.as_slice();

        let mut out_dims = Vec::with_capacity(rank);
        let mut x_bcast_strides = Vec::with_capacity(rank);
        let mut idx_bcast_strides = Vec::with_capacity(rank);
        let mut out_numel = 1usize;

        for d in 0..rank {
            if d == dim {
                out_dims.push(idx_dims[d]);
                x_bcast_strides.push(x_s[d]);
                idx_bcast_strides.push(idx_s[d]);
                out_numel = out_numel.checked_mul(idx_dims[d]).ok_or_else(|| {
                    FireError::InvalidArgument("take_along_dim: output numel overflow".into())
                })?;
            } else {
                let xd = x_dims[d];
                let id = idx_dims[d];
                let od = if xd == id {
                    xd
                } else if xd == 1 {
                    id
                } else if id == 1 {
                    xd
                } else {
                    return Err(FireError::ShapeMismatch(format!(
                        "take_along_dim: cannot broadcast non-dim axis {d} ({xd} vs {id}) for shapes {} and {}",
                        x.shape, indices.shape
                    )));
                };
                out_dims.push(od);
                x_bcast_strides.push(if xd == 1 && od != 1 { 0 } else { x_s[d] });
                idx_bcast_strides.push(if id == 1 && od != 1 { 0 } else { idx_s[d] });
                out_numel = out_numel.checked_mul(od).ok_or_else(|| {
                    FireError::InvalidArgument("take_along_dim: output numel overflow".into())
                })?;
            }
        }

        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let x_dim_size = x_dims[dim];
        if x_dim_size == 0 {
            return Err(FireError::OutOfBounds(format!(
                "take_along_dim: index out of bounds for empty dimension {dim}"
            )));
        }

        let x_mem = require_raw_mem(x_buf)?;
        let idx_mem = require_raw_mem(idx_buf)?;
        let out =
            self.pool
                .alloc_uninit(checked_out_bytes(out_numel, elem_size, "take_along_dim")?)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let n_u32 = to_u32(out_numel, "take_along_dim numel")?;
        let eb_u32 = to_u32(elem_size, "take_along_dim elem_bytes")?;
        let rank_u32 = to_u32(rank, "take_along_dim rank")?;
        let dim_u32 = to_u32(dim, "take_along_dim dim")?;
        let xdim_u32 = to_u32(x_dim_size, "take_along_dim x_dim_size")?;
        let x_off_u32 = to_u32(x.offset, "take_along_dim x_off")?;
        let idx_off_u32 = to_u32(indices.offset, "take_along_dim idx_off")?;

        let (cu, hit) = if rank <= 8 {
            let od8 = pack_u32_8(&out_dims, "take_along_dim out_dims")?;
            let xs8 = pack_u32_8(&x_bcast_strides, "take_along_dim x_strides")?;
            let is8 = pack_u32_8(&idx_bcast_strides, "take_along_dim idx_strides")?;
            self.launch_cached_kernel(
                "take_along_dim_bytes",
                TAKE_ALONG_DIM_BYTES_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, idx_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, n_u32)?;
                    ctx.set_arg_u32(k, 5, eb_u32)?;
                    ctx.set_arg_u32(k, 6, rank_u32)?;
                    ctx.set_arg_u32(k, 7, dim_u32)?;
                    ctx.set_arg_u32(k, 8, xdim_u32)?;
                    ctx.set_arg_u32(k, 9, x_off_u32)?;
                    ctx.set_arg_u32(k, 10, idx_off_u32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    for i in 0..8 {
                        ctx.set_arg_u32(k, (12 + i) as u32, od8[i])?;
                        ctx.set_arg_u32(k, (20 + i) as u32, xs8[i])?;
                        ctx.set_arg_u32(k, (28 + i) as u32, is8[i])?;
                    }
                    Ok(())
                },
            )?
        } else {
            let meta_bytes = pack_u32_meta(
                &[&out_dims, &x_bcast_strides, &idx_bcast_strides],
                "take_along_dim_nd",
            )?;
            let meta_buf = self.pool.alloc_from_bytes(&meta_bytes)?;
            let meta_mem = require_raw_mem(&meta_buf)?;
            let res = self.launch_cached_kernel(
                "take_along_dim_bytes_nd",
                TAKE_ALONG_DIM_BYTES_ND_SRC,
                &[out_numel],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, x_mem)?;
                    ctx.set_arg_mem(k, 1, idx_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, meta_mem)?;
                    ctx.set_arg_mem(k, 4, oob_mem)?;
                    ctx.set_arg_u32(k, 5, n_u32)?;
                    ctx.set_arg_u32(k, 6, eb_u32)?;
                    ctx.set_arg_u32(k, 7, rank_u32)?;
                    ctx.set_arg_u32(k, 8, dim_u32)?;
                    ctx.set_arg_u32(k, 9, xdim_u32)?;
                    ctx.set_arg_u32(k, 10, x_off_u32)?;
                    ctx.set_arg_u32(k, 11, idx_off_u32)?;
                    ctx.set_arg_i32(k, 12, is_i64)
                },
            )?;
            drop(meta_buf);
            res
        };

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "take_along_dim: index out of bounds for dimension {dim} with size {x_dim_size}"
            )));
        }
        Ok((out, cu, hit))
    }

    /// Runs race-free atomic `index_add(x, dim, index, source, alpha)` natively on iGPU across
    /// `F32`/`F16`/`BF16`/`F8E4M3Fn`/`F8E5M2` (atomic float-CAS) and `I32`/`I64`/`I8`/`U8`/`Bool`
    /// (atomic integer / wait-free dual-32-bit `I64` add), preserving full `f64` `alpha` precision.
    pub fn run_index_add(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        source: TensorView<'_>,
        alpha: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_index_source_hp(&x, dim, &index, &source, "index_add")?;
        let is_i64 = index_is_i64(index.dtype, "index_add")?;
        if x.dtype == DType::F64 {
            return Err(FireError::DTypeMismatch(
                "index_add does not support F64 natively on iGPU".into(),
            ));
        }

        let idx_len = index.shape.numel();
        let (outer, x_dim, inner) = if x.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            (
                checked_dim_product(&d[..dim], "index_add")?,
                d[dim],
                checked_dim_product(&d[dim + 1..], "index_add")?,
            )
        };

        if idx_len == 0 {
            return self.materialize_contiguous_required(x);
        }
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_add: index out of bounds for empty dimension {dim}"
            )));
        }
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| {
                FireError::InvalidArgument("index_add: total work overflows usize".into())
            })?;
        if total_work == 0 {
            let (cu_c, hit_c) = self.check_indices_oob_igpu(index, x_dim, false, "index_add")?;
            let (out, cu_m, hit_m) = self.materialize_contiguous_required(x)?;
            let (cu, hit) = merge_telemetry(cu_c, hit_c, cu_m, hit_m);
            return Ok((out, cu, hit));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(source)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer_u32 = to_u32(outer, "index_add outer")?;
        let xdim_u32 = to_u32(x_dim, "index_add x_dim")?;
        let idxlen_u32 = to_u32(idx_len, "index_add idx_len")?;
        let inner_u32 = to_u32(inner, "index_add inner")?;
        let _ = to_u32(total_work, "index_add total_work")?;

        if x.dtype.is_floating_point() {
            let dtype_code = float_or_fp8_dtype_code(x.dtype)?;
            let (acc_f32, mut cu_acc, mut hit_acc) = self.cast_view_to_f32_buf(x)?;
            let acc_mem = require_raw_mem(&acc_f32)?;

            let (cu_k, hit_k) = self.launch_cached_kernel(
                "index_add_f32",
                INDEX_ADD_F32_SRC,
                &[total_work],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, acc_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, idx_off)?;
                    ctx.set_arg_u32(k, 5, src_off)?;
                    ctx.set_arg_u32(k, 6, outer_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idxlen_u32)?;
                    ctx.set_arg_u32(k, 9, inner_u32)?;
                    ctx.set_arg_f32(k, 10, alpha as f32)?;
                    ctx.set_arg_i32(k, 11, is_i64)?;
                    ctx.set_arg_i32(k, 12, dtype_code)
                },
            )?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
            drop((idx_tmp, src_tmp));

            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "index_add: index out of bounds for dimension {dim} with size {x_dim}"
                )));
            }
            return if x.dtype == DType::F32 {
                Ok((acc_f32, cu_acc, hit_acc))
            } else {
                let (out, cu_c, hit_c) =
                    self.cast_f32_to_float_or_fp8(&acc_f32, x.shape.numel(), x.dtype)?;
                (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_c, hit_c);
                Ok((out, cu_acc, hit_acc))
            };
        }

        if matches!(x.dtype, DType::I64 | DType::U64) {
            let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
            let out_mem = require_raw_mem(&out)?;
            let alpha_i = if x.dtype == DType::U64 {
                (alpha as u64) as i64
            } else {
                alpha as i64
            };
            let (cu_k, hit_k) = self.launch_cached_kernel(
                "index_add_i64",
                INDEX_ADD_I64_SRC,
                &[total_work],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, idx_mem)?;
                    ctx.set_arg_mem(k, 1, src_mem)?;
                    ctx.set_arg_mem(k, 2, out_mem)?;
                    ctx.set_arg_mem(k, 3, oob_mem)?;
                    ctx.set_arg_u32(k, 4, idx_off)?;
                    ctx.set_arg_u32(k, 5, src_off)?;
                    ctx.set_arg_u32(k, 6, outer_u32)?;
                    ctx.set_arg_u32(k, 7, xdim_u32)?;
                    ctx.set_arg_u32(k, 8, idxlen_u32)?;
                    ctx.set_arg_u32(k, 9, inner_u32)?;
                    ctx.set_arg_i64(k, 10, alpha_i)?;
                    ctx.set_arg_i32(k, 11, is_i64)
                },
            )?;
            drop((idx_tmp, src_tmp));

            if self.pool.read_u32_scalar(&oob_buf)? != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "index_add: index out of bounds for dimension {dim} with size {x_dim}"
                )));
            }
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
            return Ok((out, cu, hit));
        }

        let small_code = small_int_add_code(x.dtype, "index_add")?;
        let (acc_u32, mut cu_acc, mut hit_acc) = self.widen_small_int_to_u32_buf(x, small_code)?;
        let acc_mem = require_raw_mem(&acc_u32)?;
        let alpha_i32 = (alpha as i64) as i32;
        let alpha_nz = u32::from(alpha != 0.0);

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "index_add_u32",
            INDEX_ADD_U32_SRC,
            &[total_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, src_mem)?;
                ctx.set_arg_mem(k, 2, acc_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, idx_off)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, xdim_u32)?;
                ctx.set_arg_u32(k, 8, idxlen_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_i32(k, 10, alpha_i32)?;
                ctx.set_arg_u32(k, 11, alpha_nz)?;
                ctx.set_arg_i32(k, 12, is_i64)?;
                ctx.set_arg_i32(k, 13, small_code)
            },
        )?;
        (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_k, hit_k);
        drop((idx_tmp, src_tmp));

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_add: index out of bounds for dimension {dim} with size {x_dim}"
            )));
        }
        if small_code == 0 {
            Ok((acc_u32, cu_acc, hit_acc))
        } else {
            let (out, cu_n, hit_n) =
                self.narrow_u32_to_small_int_buf(&acc_u32, x.shape.numel(), small_code)?;
            (cu_acc, hit_acc) = merge_telemetry(cu_acc, hit_acc, cu_n, hit_n);
            Ok((out, cu_acc, hit_acc))
        }
    }

    /// Runs `index_copy(x, dim, index, source)` natively on iGPU for any dtype with atomic OOB checking.
    pub fn run_index_copy(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        source: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        validate_index_source_hp(&x, dim, &index, &source, "index_copy")?;
        let is_i64 = index_is_i64(index.dtype, "index_copy")?;
        let elem_size = x.dtype.byte_size();

        let idx_len = index.shape.numel();
        let (outer, x_dim, inner) = if x.shape.rank() == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            (
                checked_dim_product(&d[..dim], "index_copy")?,
                d[dim],
                checked_dim_product(&d[dim + 1..], "index_copy")?,
            )
        };

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        if idx_len == 0 {
            return Ok((out, cu_mat, hit_mat));
        }
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_copy: index out of bounds for empty dimension {dim}"
            )));
        }
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| {
                FireError::InvalidArgument("index_copy: total work overflows usize".into())
            })?;
        if total_work == 0 {
            let (cu_c, hit_c) = self.check_indices_oob_igpu(index, x_dim, false, "index_copy")?;
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_c, hit_c);
            return Ok((out, cu, hit));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(source)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer_u32 = to_u32(outer, "index_copy outer")?;
        let xdim_u32 = to_u32(x_dim, "index_copy x_dim")?;
        let idxlen_u32 = to_u32(idx_len, "index_copy idx_len")?;
        let inner_u32 = to_u32(inner, "index_copy inner")?;
        let eb_u32 = to_u32(elem_size, "index_copy elem_bytes")?;
        let _ = to_u32(total_work, "index_copy total_work")?;

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "index_copy_bytes",
            INDEX_COPY_BYTES_SRC,
            &[total_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, src_mem)?;
                ctx.set_arg_mem(k, 2, out_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, idx_off)?;
                ctx.set_arg_u32(k, 5, src_off)?;
                ctx.set_arg_u32(k, 6, outer_u32)?;
                ctx.set_arg_u32(k, 7, xdim_u32)?;
                ctx.set_arg_u32(k, 8, idxlen_u32)?;
                ctx.set_arg_u32(k, 9, inner_u32)?;
                ctx.set_arg_u32(k, 10, eb_u32)?;
                ctx.set_arg_i32(k, 11, is_i64)
            },
        )?;
        drop((idx_tmp, src_tmp));

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_copy: index out of bounds for dimension {dim} with size {x_dim}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs `index_fill(x, dim, index, value)` natively on iGPU for all 11 dtypes (including `F64`,
    /// `I64`, `I32`, FP8) preserving full `f64` scalar precision with negative index normalization
    /// and atomic OOB checking.
    pub fn run_index_fill(
        &self,
        x: TensorView<'_>,
        dim: usize,
        index: TensorView<'_>,
        value: f64,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let is_i64 = index_is_i64(index.dtype, "index_fill")?;
        if index.shape.rank() > 1 {
            return Err(FireError::ShapeMismatch(format!(
                "index_fill: index must be 0-D or 1-D, got {}",
                index.shape
            )));
        }
        let rank = x.shape.rank();
        if rank == 0 {
            if dim != 0 {
                return Err(FireError::InvalidArgument(format!(
                    "index_fill: dimension {dim} out of range for 0-D scalar"
                )));
            }
        } else if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "index_fill: dimension {dim} out of range for shape {}",
                x.shape
            )));
        }

        let elem_size = x.dtype.byte_size();
        let idx_len = index.shape.numel();
        let (outer, x_dim, inner) = if rank == 0 {
            (1usize, 1usize, 1usize)
        } else {
            let d = x.shape.dims();
            (
                checked_dim_product(&d[..dim], "index_fill")?,
                d[dim],
                checked_dim_product(&d[dim + 1..], "index_fill")?,
            )
        };

        let (out, cu_mat, hit_mat) = self.materialize_contiguous_required(x)?;
        if idx_len == 0 {
            return Ok((out, cu_mat, hit_mat));
        }
        if x_dim == 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_fill: index out of bounds for empty dimension {dim}"
            )));
        }
        let total_work = outer
            .checked_mul(idx_len)
            .and_then(|v| v.checked_mul(inner))
            .ok_or_else(|| {
                FireError::InvalidArgument("index_fill: total work overflows usize".into())
            })?;
        if total_work == 0 {
            let (cu_c, hit_c) = self.check_indices_oob_igpu(index, x_dim, true, "index_fill")?;
            let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_c, hit_c);
            return Ok((out, cu, hit));
        }

        let (idx_mem, idx_off, idx_tmp) = self.ensure_contiguous_igpu(index)?;
        let out_mem = require_raw_mem(&out)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let outer_u32 = to_u32(outer, "index_fill outer")?;
        let xdim_u32 = to_u32(x_dim, "index_fill x_dim")?;
        let idxlen_u32 = to_u32(idx_len, "index_fill idx_len")?;
        let inner_u32 = to_u32(inner, "index_fill inner")?;
        let eb_u32 = to_u32(elem_size, "index_fill elem_bytes")?;
        let raw_bits = encode_scalar_bits_hp(x.dtype, value) as i64;
        let _ = to_u32(total_work, "index_fill total_work")?;

        let (cu_k, hit_k) = self.launch_cached_kernel(
            "index_fill_bytes",
            INDEX_FILL_BYTES_SRC,
            &[total_work],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_mem(k, 2, oob_mem)?;
                ctx.set_arg_u32(k, 3, idx_off)?;
                ctx.set_arg_u32(k, 4, outer_u32)?;
                ctx.set_arg_u32(k, 5, xdim_u32)?;
                ctx.set_arg_u32(k, 6, idxlen_u32)?;
                ctx.set_arg_u32(k, 7, inner_u32)?;
                ctx.set_arg_u32(k, 8, eb_u32)?;
                ctx.set_arg_i64(k, 9, raw_bits)?;
                ctx.set_arg_i32(k, 10, is_i64)
            },
        )?;
        drop(idx_tmp);

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "index_fill: index out of bounds for dimension {dim} with size {x_dim}"
            )));
        }
        let (cu, hit) = merge_telemetry(cu_mat, hit_mat, cu_k, hit_k);
        Ok((out, cu, hit))
    }

    /// Runs native tiled OpenCL FP8 `scaled_mm` (`F8E4M3Fn`/`F8E5M2` with inline decoding,
    /// arbitrary strided `a`/`b` support including column-major `b`, `f32` accumulation,
    /// scalar scales, optional 1D bias, and `F32`/`BF16`/`F16` output).
    #[allow(clippy::too_many_arguments)]
    pub fn run_scaled_mm(
        &self,
        a: TensorView<'_>,
        b: TensorView<'_>,
        scale_a: f32,
        scale_b: f32,
        bias: Option<TensorView<'_>>,
        out_dtype: DType,
        use_fast_accum: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        // OpenCL iGPU always accumulates dot products in full FP32 precision.
        let _ = use_fast_accum;

        if a.shape.rank() != 2 || b.shape.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm requires 2D inputs, got {} and {}",
                a.shape, b.shape
            )));
        }
        let m = a.shape.dims()[0];
        let k_a = a.shape.dims()[1];
        let k_b = b.shape.dims()[0];
        let n = b.shape.dims()[1];
        if k_a != k_b {
            return Err(FireError::ShapeMismatch(format!(
                "scaled_mm inner dimension mismatch: {} vs {}",
                a.shape, b.shape
            )));
        }
        let k = k_a;

        let a_fp8_kind = fp8_kind_code(a.dtype, "a")?;
        let b_fp8_kind = fp8_kind_code(b.dtype, "b")?;
        let out_dtype_code = float_dtype_code(out_dtype)?;

        let a_buf = require_igpu_buf(&a)?;
        let b_buf = require_igpu_buf(&b)?;
        validate_view_bounds(a.offset, a.shape, a.strides, 1, a_buf.len())?;
        validate_view_bounds(b.offset, b.shape, b.strides, 1, b_buf.len())?;

        if let Some(bv) = bias {
            if bv.shape.rank() != 1 || bv.shape.dims()[0] != n {
                return Err(FireError::ShapeMismatch(format!(
                    "scaled_mm bias must have shape [{n}], got {}",
                    bv.shape
                )));
            }
            let _ = float_or_fp8_dtype_code(bv.dtype)?;
            let b_bias_buf = require_igpu_buf(&bv)?;
            validate_view_bounds(
                bv.offset,
                bv.shape,
                bv.strides,
                bv.dtype.byte_size(),
                b_bias_buf.len(),
            )?;
        }

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument("scaled_mm output numel overflow".into()))?;
        let out_bytes = checked_out_bytes(out_numel, out_dtype.byte_size(), "scaled_mm")?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        // Note: even when `k == 0` and `bias.is_none()`, execute the kernel so
        // `0.0f32 * (scale_a * scale_b)` matches CPU IEEE-754 behavior for NaN/Inf/negative scales.
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;

        // When K == 0, the tile loop executes 0 times so A/B are never dereferenced.
        let a_mem = if k > 0 {
            require_raw_mem(a_buf)?
        } else {
            out_mem
        };
        let b_mem = if k > 0 {
            require_raw_mem(b_buf)?
        } else {
            out_mem
        };
        let (bias_mem, bias_off, has_bias, bias_dtype_code, bias_tmp) = match bias {
            Some(bv) => {
                let code = float_or_fp8_dtype_code(bv.dtype)?;
                let (bm, bo, bt) = self.ensure_contiguous_igpu(bv)?;
                (bm, bo, 1u32, code, bt)
            }
            None => (out_mem, 0u32, 0u32, 0i32, None),
        };

        let a_s = a.strides.as_slice();
        let b_s = b.strides.as_slice();
        let tile = self.tile_size_2d();
        let src = scaled_mm_fp8_source(tile);
        let global_n = n
            .div_ceil(tile)
            .checked_mul(tile)
            .ok_or_else(|| FireError::InvalidArgument("scaled_mm global_n overflow".into()))?;
        let global_m = m
            .div_ceil(tile)
            .checked_mul(tile)
            .ok_or_else(|| FireError::InvalidArgument("scaled_mm global_m overflow".into()))?;
        let global = [global_n, global_m];
        let local = [tile, tile];

        let m_u32 = to_u32(m, "scaled_mm M")?;
        let n_u32 = to_u32(n, "scaled_mm N")?;
        let k_u32 = to_u32(k, "scaled_mm K")?;
        let a_off_u32 = to_u32(a.offset, "scaled_mm a_off")?;
        let sa_r_u32 = to_u32(a_s[0], "scaled_mm sa_r")?;
        let sa_c_u32 = to_u32(a_s[1], "scaled_mm sa_c")?;
        let b_off_u32 = to_u32(b.offset, "scaled_mm b_off")?;
        let sb_r_u32 = to_u32(b_s[0], "scaled_mm sb_r")?;
        let sb_c_u32 = to_u32(b_s[1], "scaled_mm sb_c")?;

        let (cu, hit) =
            self.launch_cached_kernel("scaled_mm_fp8", &src, &global, Some(&local), |ctx, kh| {
                ctx.set_arg_mem(kh, 0, a_mem)?;
                ctx.set_arg_mem(kh, 1, b_mem)?;
                ctx.set_arg_mem(kh, 2, bias_mem)?;
                ctx.set_arg_mem(kh, 3, out_mem)?;
                ctx.set_arg_u32(kh, 4, m_u32)?;
                ctx.set_arg_u32(kh, 5, n_u32)?;
                ctx.set_arg_u32(kh, 6, k_u32)?;
                ctx.set_arg_u32(kh, 7, a_off_u32)?;
                ctx.set_arg_u32(kh, 8, sa_r_u32)?;
                ctx.set_arg_u32(kh, 9, sa_c_u32)?;
                ctx.set_arg_u32(kh, 10, b_off_u32)?;
                ctx.set_arg_u32(kh, 11, sb_r_u32)?;
                ctx.set_arg_u32(kh, 12, sb_c_u32)?;
                ctx.set_arg_u32(kh, 13, bias_off)?;
                ctx.set_arg_u32(kh, 14, has_bias)?;
                ctx.set_arg_f32(kh, 15, scale_a)?;
                ctx.set_arg_f32(kh, 16, scale_b)?;
                ctx.set_arg_i32(kh, 17, a_fp8_kind)?;
                ctx.set_arg_i32(kh, 18, b_fp8_kind)?;
                ctx.set_arg_i32(kh, 19, bias_dtype_code)?;
                ctx.set_arg_i32(kh, 20, out_dtype_code)
            })?;
        drop(bias_tmp);
        Ok((out, cu, hit))
    }

    /// Casts any non-`F64` iGPU tensor view across `{F32, F16, BF16, I32, I64, I8, U8, Bool,
    /// F8E4M3Fn, F8E5M2}` natively on device with bit-exact FP8 conversions.
    pub fn run_cast_fp8(
        &self,
        x: TensorView<'_>,
        dst_dtype: DType,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        if matches!(
            x.dtype,
            DType::I16
                | DType::U16
                | DType::U32
                | DType::U64
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) || matches!(
            dst_dtype,
            DType::I16
                | DType::U16
                | DType::U32
                | DType::U64
                | DType::F64
                | DType::Complex64
                | DType::Complex128
        ) {
            return self.run_cast(x, dst_dtype);
        }
        let src_code = any_igpu_fp8_dtype_code(x.dtype, "cast_fp8")?;
        let dst_code = any_igpu_fp8_dtype_code(dst_dtype, "cast_fp8")?;
        let numel = x.shape.numel();
        let src_buf = require_igpu_buf(&x)?;
        validate_view_bounds(
            x.offset,
            x.shape,
            x.strides,
            x.dtype.byte_size(),
            src_buf.len(),
        )?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if x.dtype == dst_dtype {
            return self.materialize_contiguous_required(x);
        }

        let (src_mem, src_off, src_tmp) = self.ensure_contiguous_igpu(x)?;
        let out_bytes = checked_out_bytes(numel, dst_dtype.byte_size(), "cast_fp8")?;
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let numel_u32 = to_u32(numel, "cast_fp8 numel")?;

        let (cu, hit) = self.launch_cached_kernel(
            "cast_any_fp8",
            CAST_ANY_FP8_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, src_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, src_off)?;
                ctx.set_arg_u32(k, 3, numel_u32)?;
                ctx.set_arg_i32(k, 4, src_code)?;
                ctx.set_arg_i32(k, 5, dst_code)
            },
        )?;
        drop(src_tmp);
        Ok((out, cu, hit))
    }
}
