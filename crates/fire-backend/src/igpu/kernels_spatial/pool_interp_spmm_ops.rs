use fire_types::{DType, FireError, FireResult, Shape};

use crate::cpu::spatial_ext::{
    checked_bytes, validate_adaptive_max_pool2d_backward, validate_adaptive_pool2d,
    validate_adaptive_pool2d_backward, validate_csr_spmm, validate_embedding_bag_args,
    validate_fold_col2im, validate_interpolate, validate_interpolate_backward,
    validate_unfold_im2col, EmbeddingBagMode, InterpolateMode,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{
    float_dtype_code, index_is_i64, require_igpu_buf, require_raw_mem, to_u32,
    validate_view_bounds, IgpuContext,
};
use crate::TensorView;

use super::pool_interp_spmm_src::{
    ADAPTIVE_AVG_POOL2D_BWD_SRC, ADAPTIVE_AVG_POOL2D_FWD_SRC, ADAPTIVE_MAX_POOL2D_BWD_F32_SRC,
    ADAPTIVE_MAX_POOL2D_FWD_SRC, CSR_SPMM_SRC, CSR_SPMM_VALIDATE_SRC, EMBEDDING_BAG_BWD_PSW_SRC,
    EMBEDDING_BAG_BWD_WEIGHT_F32_SRC, EMBEDDING_BAG_FWD_SRC, EMBEDDING_BAG_VALIDATE_SRC,
    FILL_I32_SPATIAL_SRC, FOLD_COL2IM_SRC, INTERP_BICUBIC2D_BWD_F32_SRC, INTERP_BICUBIC2D_FWD_SRC,
    INTERP_BILINEAR2D_BWD_F32_SRC, INTERP_BILINEAR2D_FWD_SRC, INTERP_LINEAR1D_BWD_F32_SRC,
    INTERP_LINEAR1D_FWD_SRC, INTERP_NEAREST_ND_BWD_F32_SRC, INTERP_NEAREST_ND_FWD_SRC,
    INTERP_TRILINEAR3D_BWD_F32_SRC, INTERP_TRILINEAR3D_FWD_SRC, UNFOLD_IM2COL_SRC,
};

impl IgpuContext {
    fn fill_i32_buf_spatial(&self, numel: usize, val: i32) -> FireResult<(IgpuBuffer, u64, bool)> {
        let out_bytes = checked_bytes(numel, 4, "fill_i32_spatial")?;
        if numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        if val == 0 {
            return Ok((self.pool.alloc_zeroed(out_bytes)?, 0, true));
        }
        let out = self.pool.alloc_uninit(out_bytes)?;
        let out_mem = require_raw_mem(&out)?;
        let n_u32 = to_u32(numel, "fill_i32_spatial numel")?;
        let (cu, hit) = self.launch_cached_kernel(
            "fill_i32_spatial",
            FILL_I32_SPATIAL_SRC,
            &[numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, out_mem)?;
                ctx.set_arg_u32(k, 1, n_u32)?;
                ctx.set_arg_i32(k, 2, val)
            },
        )?;
        Ok((out, cu, hit))
    }

    fn check_embedding_bag_err_flag(
        &self,
        err_buf: &IgpuBuffer,
        v: usize,
        op: &str,
    ) -> FireResult<()> {
        let flags = self.pool.read_u32_scalar(err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: offsets must start at 0, be non-decreasing, and <= indices.len()"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for vocab size {v}"
            )));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_embedding_bag_igpu_indices(
        &self,
        indices: TensorView<'_>,
        offsets: Option<TensorView<'_>>,
        v: usize,
        num_bags: usize,
        num_indices: usize,
        is_2d: bool,
        op: &str,
    ) -> FireResult<(u64, bool)> {
        let work_len = if is_2d {
            num_indices
        } else {
            num_bags.max(num_indices)
        };
        if work_len == 0 {
            return Ok((0, true));
        }
        let idx_is_i64 = index_is_i64(indices.dtype, op)?;
        let off_is_i64 = match offsets {
            Some(ov) => index_is_i64(ov.dtype, op)?,
            None => 0i32,
        };
        let (idx_opt, off_opt) = (
            (num_indices > 0)
                .then(|| self.ensure_contiguous_igpu(indices))
                .transpose()?,
            offsets
                .filter(|ov| !is_2d && ov.shape.numel() > 0)
                .map(|ov| self.ensure_contiguous_igpu(ov))
                .transpose()?,
        );
        let (idx_mem, idx_off, off_mem, off_off) = match (&idx_opt, &off_opt) {
            (Some((im, io, _)), Some((om, oo, _))) => (*im, *io, *om, *oo),
            (Some((im, io, _)), None) => (*im, *io, *im, 0u32),
            (None, Some((om, oo, _))) => (*om, 0u32, *om, *oo),
            (None, None) => return Ok((0, true)),
        };

        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let v_u32 = to_u32(v, "embedding_bag V")?;
        let nb_u32 = to_u32(num_bags, "embedding_bag num_bags")?;
        let ni_u32 = to_u32(num_indices, "embedding_bag num_indices")?;

        let (cu, hit) = self.launch_cached_kernel(
            "embedding_bag_validate_idx_off",
            EMBEDDING_BAG_VALIDATE_SRC,
            &[work_len],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, idx_mem)?;
                ctx.set_arg_mem(k, 1, off_mem)?;
                ctx.set_arg_mem(k, 2, err_mem)?;
                ctx.set_arg_u32(k, 3, idx_off)?;
                ctx.set_arg_u32(k, 4, off_off)?;
                ctx.set_arg_u32(k, 5, v_u32)?;
                ctx.set_arg_u32(k, 6, nb_u32)?;
                ctx.set_arg_u32(k, 7, ni_u32)?;
                ctx.set_arg_u32(k, 8, u32::from(is_2d))?;
                ctx.set_arg_i32(k, 9, idx_is_i64)?;
                ctx.set_arg_i32(k, 10, off_is_i64)
            },
        )?;
        self.check_embedding_bag_err_flag(&err_buf, v, op)?;
        Ok((cu, hit))
    }

    fn validate_csr_spmm_igpu_indices(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        m: usize,
        k: usize,
        nnz: usize,
    ) -> FireResult<(u64, bool)> {
        if m == 0 {
            return Ok((0, true));
        }
        let crow_is_i64 = index_is_i64(crow.dtype, "csr_spmm crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "csr_spmm col")?;
        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;
        let (col_mem, col_off, _colt) = if nnz > 0 {
            self.ensure_contiguous_igpu(col)?
        } else {
            (crow_mem, 0u32, None)
        };
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;
        let m_u32 = to_u32(m, "csr_spmm M")?;
        let k_u32 = to_u32(k, "csr_spmm K")?;
        let nnz_u32 = to_u32(nnz, "csr_spmm nnz")?;
        let (cu, hit) = self.launch_cached_kernel(
            "csr_spmm_validate_indices",
            CSR_SPMM_VALIDATE_SRC,
            &[m],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, crow_mem)?;
                ctx.set_arg_mem(kh, 1, col_mem)?;
                ctx.set_arg_mem(kh, 2, err_mem)?;
                ctx.set_arg_u32(kh, 3, crow_off)?;
                ctx.set_arg_u32(kh, 4, col_off)?;
                ctx.set_arg_u32(kh, 5, m_u32)?;
                ctx.set_arg_u32(kh, 6, k_u32)?;
                ctx.set_arg_u32(kh, 7, nnz_u32)?;
                ctx.set_arg_i32(kh, 8, crow_is_i64)?;
                ctx.set_arg_i32(kh, 9, col_is_i64)
            },
        )?;
        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid CSR crow_indices range (must satisfy 0 <= start <= end <= nnz={nnz})"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "csr_spmm: column index out of bounds for K={k}"
            )));
        }
        Ok((cu, hit))
    }

    /// Runs `adaptive_avg_pool2d` forward natively on iGPU (`F32`/`F16`/`BF16`, 3D or 4D).
    pub fn run_adaptive_avg_pool2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_avg_pool2d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "adaptive_avg_pool2d total")?;

        let rank = x.shape.rank();
        let dims = x.shape.dims();
        let (planes, h, w) = if rank == 3 {
            (dims[0], dims[1], dims[2])
        } else {
            (dims[0] * dims[1], dims[2], dims[3])
        };
        let [h_out, w_out] = output_size;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_avg_pool2d",
        )?)?;
        let out_mem = require_raw_mem(&out)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool2d planes")?;
        let h_u32 = to_u32(h, "adaptive_avg_pool2d H")?;
        let w_u32 = to_u32(w, "adaptive_avg_pool2d W")?;
        let ho_u32 = to_u32(h_out, "adaptive_avg_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_avg_pool2d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool2d_fwd_float",
            ADAPTIVE_AVG_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `adaptive_avg_pool2d` backward natively on iGPU (zero atomics).
    pub fn run_adaptive_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
        let in_numel = in_shape.checked_numel()?;
        if in_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }
        let in_bytes = checked_bytes(
            in_numel,
            grad_out.dtype.byte_size(),
            "adaptive_avg_pool2d_backward",
        )?;
        if grad_out.shape.checked_numel()? == 0 {
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }
        let _ = to_u32(in_numel, "adaptive_avg_pool2d_bwd in_numel")?;

        let rank = in_shape.rank();
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, h, w, h_out, w_out) = if rank == 3 {
            (in_d[0], in_d[1], in_d[2], go_d[1], go_d[2])
        } else {
            (in_d[0] * in_d[1], in_d[2], in_d[3], go_d[2], go_d[3])
        };

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in = self.pool.alloc_uninit(in_bytes)?;
        let gi_mem = require_raw_mem(&grad_in)?;

        let planes_u32 = to_u32(planes, "adaptive_avg_pool2d_bwd planes")?;
        let h_u32 = to_u32(h, "adaptive_avg_pool2d_bwd H")?;
        let w_u32 = to_u32(w, "adaptive_avg_pool2d_bwd W")?;
        let ho_u32 = to_u32(h_out, "adaptive_avg_pool2d_bwd H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_avg_pool2d_bwd W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_avg_pool2d_bwd_float",
            ADAPTIVE_AVG_POOL2D_BWD_SRC,
            &[in_numel],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, gi_mem)?;
                ctx.set_arg_u32(k, 2, go_off)?;
                ctx.set_arg_u32(k, 3, planes_u32)?;
                ctx.set_arg_u32(k, 4, h_u32)?;
                ctx.set_arg_u32(k, 5, w_u32)?;
                ctx.set_arg_u32(k, 6, ho_u32)?;
                ctx.set_arg_u32(k, 7, wo_u32)?;
                ctx.set_arg_i32(k, 8, dtype_code)
            },
        )?;
        Ok((grad_in, cu, hit))
    }

    /// Runs `adaptive_max_pool2d` forward natively on iGPU returning `(shape, values, i32_indices, compile_us, hit)`.
    pub fn run_adaptive_max_pool2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_adaptive_pool2d(&x, output_size, "adaptive_max_pool2d")?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((
                out_shape,
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }
        let _ = to_u32(total, "adaptive_max_pool2d total")?;

        let rank = x.shape.rank();
        let dims = x.shape.dims();
        let (planes, h, w) = if rank == 3 {
            (dims[0], dims[1], dims[2])
        } else {
            (dims[0] * dims[1], dims[2], dims[3])
        };
        let hw = h
            .checked_mul(w)
            .ok_or_else(|| FireError::InvalidArgument("adaptive_max_pool2d H*W overflow".into()))?;
        if hw > i32::MAX as usize {
            return Err(FireError::InvalidArgument(format!(
                "adaptive_max_pool2d spatial area {hw} exceeds i32::MAX"
            )));
        }
        let [h_out, w_out] = output_size;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let vals = self.pool.alloc_uninit(checked_bytes(
            total,
            x.dtype.byte_size(),
            "adaptive_max_pool2d vals",
        )?)?;
        let idxs = self
            .pool
            .alloc_uninit(checked_bytes(total, 4, "adaptive_max_pool2d idxs")?)?;
        let vals_mem = require_raw_mem(&vals)?;
        let idxs_mem = require_raw_mem(&idxs)?;

        let planes_u32 = to_u32(planes, "adaptive_max_pool2d planes")?;
        let h_u32 = to_u32(h, "adaptive_max_pool2d H")?;
        let w_u32 = to_u32(w, "adaptive_max_pool2d W")?;
        let ho_u32 = to_u32(h_out, "adaptive_max_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "adaptive_max_pool2d W_out")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool2d_fwd_float",
            ADAPTIVE_MAX_POOL2D_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, vals_mem)?;
                ctx.set_arg_mem(k, 2, idxs_mem)?;
                ctx.set_arg_u32(k, 3, x_off)?;
                ctx.set_arg_u32(k, 4, planes_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, ho_u32)?;
                ctx.set_arg_u32(k, 8, wo_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;
        Ok((out_shape, vals, idxs, cu, hit))
    }

    /// Runs `adaptive_max_pool2d` backward natively on iGPU via portable `atomic_add_f32` scatter.
    pub fn run_adaptive_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;

        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        if total_out == 0 {
            let in_bytes = checked_bytes(
                in_numel,
                grad_out.dtype.byte_size(),
                "adaptive_max_pool2d_backward",
            )?;
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }

        let rank = in_shape.rank();
        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (h_in, w_in, h_out, w_out) = if rank == 3 {
            (in_d[1], in_d[2], go_d[1], go_d[2])
        } else {
            (in_d[2], in_d[3], go_d[2], go_d[3])
        };
        let in_plane_size = h_in * w_in;
        if in_plane_size == 0 {
            return Err(FireError::OutOfBounds(
                "adaptive_max_pool2d_backward index out of bounds for empty spatial plane".into(),
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let grad_in_f32 = self.pool.alloc_zeroed(checked_bytes(
            in_numel,
            4,
            "adaptive_max_pool2d_backward f32",
        )?)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;
        let oob_buf = self.pool.alloc_zeroed(4)?;
        let oob_mem = require_raw_mem(&oob_buf)?;

        let total_u32 = to_u32(total_out, "adaptive_max_pool2d_bwd total_out")?;
        let out_ps_u32 = to_u32(h_out * w_out, "adaptive_max_pool2d_bwd out_plane")?;
        let in_ps_u32 = to_u32(in_plane_size, "adaptive_max_pool2d_bwd in_plane")?;

        let (cu, hit) = self.launch_cached_kernel(
            "adaptive_max_pool2d_bwd_f32",
            ADAPTIVE_MAX_POOL2D_BWD_F32_SRC,
            &[total_out],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, go_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, gi_mem)?;
                ctx.set_arg_mem(k, 3, oob_mem)?;
                ctx.set_arg_u32(k, 4, go_off)?;
                ctx.set_arg_u32(k, 5, idx_off)?;
                ctx.set_arg_u32(k, 6, total_u32)?;
                ctx.set_arg_u32(k, 7, out_ps_u32)?;
                ctx.set_arg_u32(k, 8, in_ps_u32)?;
                ctx.set_arg_i32(k, 9, dtype_code)
            },
        )?;

        if self.pool.read_u32_scalar(&oob_buf)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "adaptive_max_pool2d_backward index out of bounds for plane size {in_plane_size}"
            )));
        }
        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs `interpolate` forward natively on iGPU across all 5 modes (`Nearest`, `Linear`,
    /// `Bilinear`, `Bicubic`, `Trilinear`) for `F32`/`F16`/`BF16`.
    pub fn run_interpolate(
        &self,
        x: TensorView<'_>,
        out_spatial: &[usize],
        mode: InterpolateMode,
        align_corners: bool,
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let out_shape = validate_interpolate(&x, out_spatial, mode)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "interpolate total")?;

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "interpolate")?)?;
        let out_mem = require_raw_mem(&out)?;

        let dims = x.shape.dims();
        let planes = dims[0] * dims[1];
        let planes_u32 = to_u32(planes, "interpolate planes")?;
        let ac_u32 = u32::from(align_corners);

        let (cu, hit) = match mode {
            InterpolateMode::Nearest => {
                let (d_in, h_in, w_in, d_out, h_out, w_out) = match x.shape.rank() {
                    3 => (1, 1, dims[2], 1, 1, out_spatial[0]),
                    4 => (1, dims[2], dims[3], 1, out_spatial[0], out_spatial[1]),
                    5 => (
                        dims[2],
                        dims[3],
                        dims[4],
                        out_spatial[0],
                        out_spatial[1],
                        out_spatial[2],
                    ),
                    _ => unreachable!(),
                };
                let di_u32 = to_u32(d_in, "interp D_in")?;
                let hi_u32 = to_u32(h_in, "interp H_in")?;
                let wi_u32 = to_u32(w_in, "interp W_in")?;
                let do_u32 = to_u32(d_out, "interp D_out")?;
                let ho_u32 = to_u32(h_out, "interp H_out")?;
                let wo_u32 = to_u32(w_out, "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_nearest_nd_fwd_float",
                    INTERP_NEAREST_ND_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_i32(k, 10, dtype_code)
                    },
                )?
            }
            InterpolateMode::Linear => {
                let li_u32 = to_u32(dims[2], "interp L_in")?;
                let lo_u32 = to_u32(out_spatial[0], "interp L_out")?;
                self.launch_cached_kernel(
                    "interp_linear1d_fwd_float",
                    INTERP_LINEAR1D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, li_u32)?;
                        ctx.set_arg_u32(k, 5, lo_u32)?;
                        ctx.set_arg_u32(k, 6, ac_u32)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bilinear => {
                let hi_u32 = to_u32(dims[2], "interp H_in")?;
                let wi_u32 = to_u32(dims[3], "interp W_in")?;
                let ho_u32 = to_u32(out_spatial[0], "interp H_out")?;
                let wo_u32 = to_u32(out_spatial[1], "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_bilinear2d_fwd_float",
                    INTERP_BILINEAR2D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bicubic => {
                let hi_u32 = to_u32(dims[2], "interp H_in")?;
                let wi_u32 = to_u32(dims[3], "interp W_in")?;
                let ho_u32 = to_u32(out_spatial[0], "interp H_out")?;
                let wo_u32 = to_u32(out_spatial[1], "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_bicubic2d_fwd_float",
                    INTERP_BICUBIC2D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Trilinear => {
                let di_u32 = to_u32(dims[2], "interp D_in")?;
                let hi_u32 = to_u32(dims[3], "interp H_in")?;
                let wi_u32 = to_u32(dims[4], "interp W_in")?;
                let do_u32 = to_u32(out_spatial[0], "interp D_out")?;
                let ho_u32 = to_u32(out_spatial[1], "interp H_out")?;
                let wo_u32 = to_u32(out_spatial[2], "interp W_out")?;
                self.launch_cached_kernel(
                    "interp_trilinear3d_fwd_float",
                    INTERP_TRILINEAR3D_FWD_SRC,
                    &[total],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, x_mem)?;
                        ctx.set_arg_mem(k, 1, out_mem)?;
                        ctx.set_arg_u32(k, 2, x_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_u32(k, 10, ac_u32)?;
                        ctx.set_arg_i32(k, 11, dtype_code)
                    },
                )?
            }
        };
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `interpolate` backward natively on iGPU across all 5 modes (`F32`/`F16`/`BF16`).
    pub fn run_interpolate_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
        mode: InterpolateMode,
        align_corners: bool,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(grad_out.dtype)?;
        validate_interpolate_backward(&grad_out, in_shape, mode)?;

        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        if in_numel == 0 || total_out == 0 {
            let in_bytes =
                checked_bytes(in_numel, grad_out.dtype.byte_size(), "interpolate_backward")?;
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }
        let _ = to_u32(total_out, "interpolate_bwd total_out")?;

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let grad_in_f32 =
            self.pool
                .alloc_zeroed(checked_bytes(in_numel, 4, "interpolate_backward f32")?)?;
        let gi_mem = require_raw_mem(&grad_in_f32)?;

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let planes = in_d[0] * in_d[1];
        let planes_u32 = to_u32(planes, "interpolate_bwd planes")?;
        let ac_u32 = u32::from(align_corners);

        let (cu, hit) = match mode {
            InterpolateMode::Nearest => {
                let (d_in, h_in, w_in, d_out, h_out, w_out) = match in_shape.rank() {
                    3 => (1, 1, in_d[2], 1, 1, go_d[2]),
                    4 => (1, in_d[2], in_d[3], 1, go_d[2], go_d[3]),
                    5 => (in_d[2], in_d[3], in_d[4], go_d[2], go_d[3], go_d[4]),
                    _ => unreachable!(),
                };
                let di_u32 = to_u32(d_in, "interp_bwd D_in")?;
                let hi_u32 = to_u32(h_in, "interp_bwd H_in")?;
                let wi_u32 = to_u32(w_in, "interp_bwd W_in")?;
                let do_u32 = to_u32(d_out, "interp_bwd D_out")?;
                let ho_u32 = to_u32(h_out, "interp_bwd H_out")?;
                let wo_u32 = to_u32(w_out, "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_nearest_nd_bwd_f32",
                    INTERP_NEAREST_ND_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_i32(k, 10, dtype_code)
                    },
                )?
            }
            InterpolateMode::Linear => {
                let li_u32 = to_u32(in_d[2], "interp_bwd L_in")?;
                let lo_u32 = to_u32(go_d[2], "interp_bwd L_out")?;
                self.launch_cached_kernel(
                    "interp_linear1d_bwd_f32",
                    INTERP_LINEAR1D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, li_u32)?;
                        ctx.set_arg_u32(k, 5, lo_u32)?;
                        ctx.set_arg_u32(k, 6, ac_u32)?;
                        ctx.set_arg_i32(k, 7, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bilinear => {
                let hi_u32 = to_u32(in_d[2], "interp_bwd H_in")?;
                let wi_u32 = to_u32(in_d[3], "interp_bwd W_in")?;
                let ho_u32 = to_u32(go_d[2], "interp_bwd H_out")?;
                let wo_u32 = to_u32(go_d[3], "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_bilinear2d_bwd_f32",
                    INTERP_BILINEAR2D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Bicubic => {
                let hi_u32 = to_u32(in_d[2], "interp_bwd H_in")?;
                let wi_u32 = to_u32(in_d[3], "interp_bwd W_in")?;
                let ho_u32 = to_u32(go_d[2], "interp_bwd H_out")?;
                let wo_u32 = to_u32(go_d[3], "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_bicubic2d_bwd_f32",
                    INTERP_BICUBIC2D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, hi_u32)?;
                        ctx.set_arg_u32(k, 5, wi_u32)?;
                        ctx.set_arg_u32(k, 6, ho_u32)?;
                        ctx.set_arg_u32(k, 7, wo_u32)?;
                        ctx.set_arg_u32(k, 8, ac_u32)?;
                        ctx.set_arg_i32(k, 9, dtype_code)
                    },
                )?
            }
            InterpolateMode::Trilinear => {
                let di_u32 = to_u32(in_d[2], "interp_bwd D_in")?;
                let hi_u32 = to_u32(in_d[3], "interp_bwd H_in")?;
                let wi_u32 = to_u32(in_d[4], "interp_bwd W_in")?;
                let do_u32 = to_u32(go_d[2], "interp_bwd D_out")?;
                let ho_u32 = to_u32(go_d[3], "interp_bwd H_out")?;
                let wo_u32 = to_u32(go_d[4], "interp_bwd W_out")?;
                self.launch_cached_kernel(
                    "interp_trilinear3d_bwd_f32",
                    INTERP_TRILINEAR3D_BWD_F32_SRC,
                    &[total_out],
                    None,
                    |ctx, k| {
                        ctx.set_arg_mem(k, 0, go_mem)?;
                        ctx.set_arg_mem(k, 1, gi_mem)?;
                        ctx.set_arg_u32(k, 2, go_off)?;
                        ctx.set_arg_u32(k, 3, planes_u32)?;
                        ctx.set_arg_u32(k, 4, di_u32)?;
                        ctx.set_arg_u32(k, 5, hi_u32)?;
                        ctx.set_arg_u32(k, 6, wi_u32)?;
                        ctx.set_arg_u32(k, 7, do_u32)?;
                        ctx.set_arg_u32(k, 8, ho_u32)?;
                        ctx.set_arg_u32(k, 9, wo_u32)?;
                        ctx.set_arg_u32(k, 10, ac_u32)?;
                        ctx.set_arg_i32(k, 11, dtype_code)
                    },
                )?
            }
        };

        if grad_out.dtype == DType::F32 {
            return Ok((grad_in_f32, cu, hit));
        }
        let (casted, cu2, hit2) = self.cast_f32_to_dtype(&grad_in_f32, in_numel, grad_out.dtype)?;
        Ok((casted, cu + cu2, hit && hit2))
    }

    /// Runs `unfold_im2col` natively on iGPU (`F32`/`F16`/`BF16`, zero atomics).
    pub fn run_unfold_im2col(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let (out_shape, h_out, w_out) =
            validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "unfold_im2col total")?;

        let dims = x.shape.dims();
        let (n, c, h, w) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (1, dims[0], dims[1], dims[2])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "unfold_im2col")?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(n, "im2col N")?;
        let c_u32 = to_u32(c, "im2col C")?;
        let h_u32 = to_u32(h, "im2col H")?;
        let w_u32 = to_u32(w, "im2col W")?;
        let kh_u32 = to_u32(kernel_size[0], "im2col kh")?;
        let kw_u32 = to_u32(kernel_size[1], "im2col kw")?;
        let ho_u32 = to_u32(h_out, "im2col H_out")?;
        let wo_u32 = to_u32(w_out, "im2col W_out")?;
        let dh_u32 = to_u32(dilation[0], "im2col dh")?;
        let dw_u32 = to_u32(dilation[1], "im2col dw")?;
        let ph_u32 = to_u32(padding[0], "im2col ph")?;
        let pw_u32 = to_u32(padding[1], "im2col pw")?;
        let sh_u32 = to_u32(stride[0], "im2col sh")?;
        let sw_u32 = to_u32(stride[1], "im2col sw")?;

        let (cu, hit) = self.launch_cached_kernel(
            "unfold_im2col_float",
            UNFOLD_IM2COL_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, c_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, kh_u32)?;
                ctx.set_arg_u32(k, 8, kw_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_u32(k, 11, dh_u32)?;
                ctx.set_arg_u32(k, 12, dw_u32)?;
                ctx.set_arg_u32(k, 13, ph_u32)?;
                ctx.set_arg_u32(k, 14, pw_u32)?;
                ctx.set_arg_u32(k, 15, sh_u32)?;
                ctx.set_arg_u32(k, 16, sw_u32)?;
                ctx.set_arg_i32(k, 17, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `fold_col2im` natively on iGPU (`F32`/`F16`/`BF16`, gather-based with zero atomics).
    pub fn run_fold_col2im(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(x.dtype)?;
        let (out_shape, h_out, w_out) =
            validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
        let total = out_shape.checked_numel()?;
        if total == 0 {
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, 0, true));
        }
        let _ = to_u32(total, "fold_col2im total")?;

        let (n, c) = if out_shape.rank() == 4 {
            (out_shape.dims()[0], out_shape.dims()[1])
        } else {
            (1, out_shape.dims()[0])
        };

        let (x_mem, x_off, _xt) = self.ensure_contiguous_igpu(x)?;
        let out =
            self.pool
                .alloc_uninit(checked_bytes(total, x.dtype.byte_size(), "fold_col2im")?)?;
        let out_mem = require_raw_mem(&out)?;

        let n_u32 = to_u32(n, "col2im N")?;
        let c_u32 = to_u32(c, "col2im C")?;
        let h_u32 = to_u32(output_size[0], "col2im H")?;
        let w_u32 = to_u32(output_size[1], "col2im W")?;
        let kh_u32 = to_u32(kernel_size[0], "col2im kh")?;
        let kw_u32 = to_u32(kernel_size[1], "col2im kw")?;
        let ho_u32 = to_u32(h_out, "col2im H_out")?;
        let wo_u32 = to_u32(w_out, "col2im W_out")?;
        let dh_u32 = to_u32(dilation[0], "col2im dh")?;
        let dw_u32 = to_u32(dilation[1], "col2im dw")?;
        let ph_u32 = to_u32(padding[0], "col2im ph")?;
        let pw_u32 = to_u32(padding[1], "col2im pw")?;
        let sh_u32 = to_u32(stride[0], "col2im sh")?;
        let sw_u32 = to_u32(stride[1], "col2im sw")?;

        let (cu, hit) = self.launch_cached_kernel(
            "fold_col2im_float",
            FOLD_COL2IM_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, x_mem)?;
                ctx.set_arg_mem(k, 1, out_mem)?;
                ctx.set_arg_u32(k, 2, x_off)?;
                ctx.set_arg_u32(k, 3, n_u32)?;
                ctx.set_arg_u32(k, 4, c_u32)?;
                ctx.set_arg_u32(k, 5, h_u32)?;
                ctx.set_arg_u32(k, 6, w_u32)?;
                ctx.set_arg_u32(k, 7, kh_u32)?;
                ctx.set_arg_u32(k, 8, kw_u32)?;
                ctx.set_arg_u32(k, 9, ho_u32)?;
                ctx.set_arg_u32(k, 10, wo_u32)?;
                ctx.set_arg_u32(k, 11, dh_u32)?;
                ctx.set_arg_u32(k, 12, dw_u32)?;
                ctx.set_arg_u32(k, 13, ph_u32)?;
                ctx.set_arg_u32(k, 14, pw_u32)?;
                ctx.set_arg_u32(k, 15, sh_u32)?;
                ctx.set_arg_u32(k, 16, sw_u32)?;
                ctx.set_arg_i32(k, 17, dtype_code)
            },
        )?;
        Ok((out_shape, out, cu, hit))
    }

    /// Runs `embedding_bag` forward natively on iGPU (`F32`/`F16`/`BF16`), returning
    /// `(out_shape, output_buf, Option<max_indices_i32_buf>, compile_us, hit)`.
    pub fn run_embedding_bag(
        &self,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
        offsets: Option<TensorView<'_>>,
        mode: EmbeddingBagMode,
        per_sample_weights: Option<TensorView<'_>>,
        padding_idx: Option<i64>,
    ) -> FireResult<(Shape, IgpuBuffer, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(weight.dtype)?;
        let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) =
            validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
        let v = weight.shape.dims()[0];
        let d = weight.shape.dims()[1];
        let num_indices = indices.shape.checked_numel()?;
        let total = out_shape.checked_numel()?;
        let is_max = mode == EmbeddingBagMode::Max;

        if total == 0 {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag",
            )?;
            let max_buf = is_max.then(|| self.pool.alloc_zeroed(0)).transpose()?;
            return Ok((out_shape, self.pool.alloc_zeroed(0)?, max_buf, cu_v, hit_v));
        }

        if num_indices == 0 || v == 0 {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag",
            )?;
            if v == 0 && num_indices > 0 {
                return Err(FireError::OutOfBounds(
                    "embedding_bag: index out of bounds for vocab size 0".into(),
                ));
            }
            let out_bytes = checked_bytes(total, weight.dtype.byte_size(), "embedding_bag out")?;
            let out = self.pool.alloc_zeroed(out_bytes)?;
            let (max_buf, cu_m, hit_m) = if is_max {
                let (mb, cm, hm) = self.fill_i32_buf_spatial(total, -1)?;
                (Some(mb), cm, hm)
            } else {
                (None, 0, true)
            };
            return Ok((out_shape, out, max_buf, cu_v + cu_m, hit_v && hit_m));
        }

        let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (off_mem, off_off, off_is_i64, _ot) = match offsets {
            Some(ov) if ov.shape.numel() > 0 => {
                let (om, oo, ot) = self.ensure_contiguous_igpu(ov)?;
                (om, oo, index_is_i64(ov.dtype, "embedding_bag offsets")?, ot)
            }
            Some(ov) => (
                w_mem,
                0u32,
                index_is_i64(ov.dtype, "embedding_bag offsets")?,
                None,
            ),
            None => (w_mem, 0u32, 0i32, None),
        };
        let (psw_mem, psw_off, has_psw, _pt) = match per_sample_weights {
            Some(pv) if pv.shape.numel() > 0 => {
                let (pm, po, pt) = self.ensure_contiguous_igpu(pv)?;
                (pm, po, 1u32, pt)
            }
            Some(_) => (w_mem, 0u32, 1u32, None),
            None => (w_mem, 0u32, 0u32, None),
        };
        let idx_is_i64 = index_is_i64(indices.dtype, "embedding_bag indices")?;

        let out = self.pool.alloc_uninit(checked_bytes(
            total,
            weight.dtype.byte_size(),
            "embedding_bag out",
        )?)?;
        let out_mem = require_raw_mem(&out)?;
        let max_buf = if is_max {
            Some(
                self.pool
                    .alloc_uninit(checked_bytes(total, 4, "embedding_bag max_indices")?)?,
            )
        } else {
            None
        };
        let max_mem = match max_buf.as_ref() {
            Some(b) => require_raw_mem(b)?,
            None => out_mem,
        };
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let mode_code: u32 = match mode {
            EmbeddingBagMode::Sum => 0,
            EmbeddingBagMode::Mean => 1,
            EmbeddingBagMode::Max => 2,
        };
        let v_u32 = to_u32(v, "embedding_bag V")?;
        let d_u32 = to_u32(d, "embedding_bag D")?;
        let nb_u32 = to_u32(num_bags, "embedding_bag num_bags")?;
        let ni_u32 = to_u32(num_indices, "embedding_bag num_indices")?;
        let fl_u32 = to_u32(fixed_bag_len, "embedding_bag fixed_bag_len")?;
        let pad_i64 = resolved_pad.map_or(-1i64, |p| p as i64);

        let (cu, hit) = self.launch_cached_kernel(
            "embedding_bag_fwd_float",
            EMBEDDING_BAG_FWD_SRC,
            &[total],
            None,
            |ctx, k| {
                ctx.set_arg_mem(k, 0, w_mem)?;
                ctx.set_arg_mem(k, 1, idx_mem)?;
                ctx.set_arg_mem(k, 2, off_mem)?;
                ctx.set_arg_mem(k, 3, psw_mem)?;
                ctx.set_arg_mem(k, 4, out_mem)?;
                ctx.set_arg_mem(k, 5, max_mem)?;
                ctx.set_arg_mem(k, 6, err_mem)?;
                ctx.set_arg_u32(k, 7, w_off)?;
                ctx.set_arg_u32(k, 8, idx_off)?;
                ctx.set_arg_u32(k, 9, off_off)?;
                ctx.set_arg_u32(k, 10, psw_off)?;
                ctx.set_arg_u32(k, 11, v_u32)?;
                ctx.set_arg_u32(k, 12, d_u32)?;
                ctx.set_arg_u32(k, 13, nb_u32)?;
                ctx.set_arg_u32(k, 14, ni_u32)?;
                ctx.set_arg_u32(k, 15, fl_u32)?;
                ctx.set_arg_u32(k, 16, u32::from(is_2d))?;
                ctx.set_arg_u32(k, 17, mode_code)?;
                ctx.set_arg_u32(k, 18, has_psw)?;
                ctx.set_arg_i64(k, 19, pad_i64)?;
                ctx.set_arg_i32(k, 20, idx_is_i64)?;
                ctx.set_arg_i32(k, 21, off_is_i64)?;
                ctx.set_arg_i32(k, 22, dtype_code)
            },
        )?;

        self.check_embedding_bag_err_flag(&err_buf, v, "embedding_bag")?;
        Ok((out_shape, out, max_buf, cu, hit))
    }

    /// Runs `embedding_bag` backward natively on iGPU returning
    /// `(Option<grad_weight>, Option<grad_psw>, compile_us, hit)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_embedding_bag_backward(
        &self,
        grad_out: TensorView<'_>,
        weight: TensorView<'_>,
        indices: TensorView<'_>,
        offsets: Option<TensorView<'_>>,
        mode: EmbeddingBagMode,
        per_sample_weights: Option<TensorView<'_>>,
        max_indices: Option<TensorView<'_>>,
        padding_idx: Option<i64>,
        need_weight_grad: bool,
        need_psw_grad: bool,
    ) -> FireResult<(Option<IgpuBuffer>, Option<IgpuBuffer>, u64, bool)> {
        let dtype_code = float_dtype_code(weight.dtype)?;
        let elem_size = weight.dtype.byte_size();
        let (out_shape, resolved_pad, num_bags, fixed_bag_len, is_2d) =
            validate_embedding_bag_args(
                &weight,
                &indices,
                offsets.as_ref(),
                mode,
                per_sample_weights.as_ref(),
                padding_idx,
            )?;
        if grad_out.dtype != weight.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_bag_backward: grad_out dtype {} does not match weight dtype {}",
                grad_out.dtype, weight.dtype
            )));
        }
        if grad_out.shape != &out_shape {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_bag_backward: grad_out shape {} does not match expected {}",
                grad_out.shape, out_shape
            )));
        }
        if mode == EmbeddingBagMode::Max {
            let mv = max_indices.ok_or_else(|| {
                FireError::InvalidArgument(
                    "embedding_bag_backward: Max mode requires saved max_indices".into(),
                )
            })?;
            if mv.dtype != DType::I32 {
                return Err(FireError::DTypeMismatch(format!(
                    "embedding_bag_backward: max_indices must be I32, got {}",
                    mv.dtype
                )));
            }
            if mv.shape != &out_shape {
                return Err(FireError::ShapeMismatch(format!(
                    "embedding_bag_backward: max_indices shape {} does not match expected {}",
                    mv.shape, out_shape
                )));
            }
        }

        let v = weight.shape.dims()[0];
        let d = weight.shape.dims()[1];
        let w_numel = weight.shape.checked_numel()?;
        let num_indices = indices.shape.checked_numel()?;
        let total = out_shape.checked_numel()?;

        let mut total_cu = 0u64;
        let mut all_hit = true;

        if total == 0 || num_indices == 0 || v == 0 {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag_backward",
            )?;
            if v == 0 && num_indices > 0 {
                return Err(FireError::OutOfBounds(
                    "embedding_bag_backward: index out of bounds for vocab size 0".into(),
                ));
            }
            let gw_bytes = checked_bytes(w_numel, elem_size, "embedding_bag_backward gw")?;
            let gpsw_bytes = checked_bytes(num_indices, elem_size, "embedding_bag_backward gpsw")?;
            let gw = need_weight_grad
                .then(|| self.pool.alloc_zeroed(gw_bytes))
                .transpose()?;
            let gpsw = (need_psw_grad && per_sample_weights.is_some())
                .then(|| self.pool.alloc_zeroed(gpsw_bytes))
                .transpose()?;
            return Ok((gw, gpsw, cu_v, hit_v));
        }

        let run_psw = need_psw_grad && per_sample_weights.is_some();
        if !need_weight_grad && !run_psw {
            let (cu_v, hit_v) = self.validate_embedding_bag_igpu_indices(
                indices,
                offsets,
                v,
                num_bags,
                num_indices,
                is_2d,
                "embedding_bag_backward",
            )?;
            return Ok((None, None, cu_v, hit_v));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let (off_mem, off_off, off_is_i64, _ot) = match offsets {
            Some(ov) if ov.shape.numel() > 0 => {
                let (om, oo, ot) = self.ensure_contiguous_igpu(ov)?;
                (
                    om,
                    oo,
                    index_is_i64(ov.dtype, "embedding_bag_bwd offsets")?,
                    ot,
                )
            }
            Some(ov) => (
                go_mem,
                0u32,
                index_is_i64(ov.dtype, "embedding_bag_bwd offsets")?,
                None,
            ),
            None => (go_mem, 0u32, 0i32, None),
        };
        let (psw_mem, psw_off, has_psw, _pt) = match per_sample_weights {
            Some(pv) => {
                let (pm, po, pt) = self.ensure_contiguous_igpu(pv)?;
                (pm, po, 1u32, pt)
            }
            None => (go_mem, 0u32, 0u32, None),
        };
        let dummy_max_buf = if mode == EmbeddingBagMode::Max {
            None
        } else {
            Some(self.pool.alloc_zeroed(4)?)
        };
        let (max_mem, max_off, _mt) = if mode == EmbeddingBagMode::Max {
            let mv = max_indices.ok_or_else(|| {
                FireError::InvalidArgument(
                    "embedding_bag_backward: Max mode requires saved max_indices".into(),
                )
            })?;
            self.ensure_contiguous_igpu(mv)?
        } else {
            let dm = dummy_max_buf.as_ref().ok_or_else(|| {
                FireError::BackendError("embedding_bag_backward: missing dummy max buffer".into())
            })?;
            (require_raw_mem(dm)?, 0u32, None)
        };

        let idx_is_i64 = index_is_i64(indices.dtype, "embedding_bag_bwd indices")?;
        let v_u32 = to_u32(v, "embedding_bag_bwd V")?;
        let d_u32 = to_u32(d, "embedding_bag_bwd D")?;
        let nb_u32 = to_u32(num_bags, "embedding_bag_bwd num_bags")?;
        let ni_u32 = to_u32(num_indices, "embedding_bag_bwd num_indices")?;
        let fl_u32 = to_u32(fixed_bag_len, "embedding_bag_bwd fixed_bag_len")?;
        let pad_i64 = resolved_pad.map_or(-1i64, |p| p as i64);
        let mode_code: u32 = match mode {
            EmbeddingBagMode::Sum => 0,
            EmbeddingBagMode::Mean => 1,
            EmbeddingBagMode::Max => 2,
        };

        let grad_weight = if need_weight_grad {
            let gw_f32 = self.pool.alloc_zeroed(checked_bytes(
                w_numel,
                4,
                "embedding_bag_backward gw_f32",
            )?)?;
            let gw_mem = require_raw_mem(&gw_f32)?;
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let (cu, hit) = self.launch_cached_kernel(
                "embedding_bag_bwd_weight_f32",
                EMBEDDING_BAG_BWD_WEIGHT_F32_SRC,
                &[total],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, idx_mem)?;
                    ctx.set_arg_mem(k, 2, off_mem)?;
                    ctx.set_arg_mem(k, 3, psw_mem)?;
                    ctx.set_arg_mem(k, 4, max_mem)?;
                    ctx.set_arg_mem(k, 5, gw_mem)?;
                    ctx.set_arg_mem(k, 6, err_mem)?;
                    ctx.set_arg_u32(k, 7, go_off)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_u32(k, 9, off_off)?;
                    ctx.set_arg_u32(k, 10, psw_off)?;
                    ctx.set_arg_u32(k, 11, max_off)?;
                    ctx.set_arg_u32(k, 12, v_u32)?;
                    ctx.set_arg_u32(k, 13, d_u32)?;
                    ctx.set_arg_u32(k, 14, nb_u32)?;
                    ctx.set_arg_u32(k, 15, ni_u32)?;
                    ctx.set_arg_u32(k, 16, fl_u32)?;
                    ctx.set_arg_u32(k, 17, u32::from(is_2d))?;
                    ctx.set_arg_u32(k, 18, mode_code)?;
                    ctx.set_arg_u32(k, 19, has_psw)?;
                    ctx.set_arg_i64(k, 20, pad_i64)?;
                    ctx.set_arg_i32(k, 21, idx_is_i64)?;
                    ctx.set_arg_i32(k, 22, off_is_i64)?;
                    ctx.set_arg_i32(k, 23, dtype_code)
                },
            )?;
            self.check_embedding_bag_err_flag(&err_buf, v, "embedding_bag_backward")?;
            total_cu += cu;
            all_hit &= hit;
            if weight.dtype == DType::F32 {
                Some(gw_f32)
            } else {
                let (casted, cu2, hit2) = self.cast_f32_to_dtype(&gw_f32, w_numel, weight.dtype)?;
                total_cu += cu2;
                all_hit &= hit2;
                Some(casted)
            }
        } else {
            None
        };

        let grad_psw = if run_psw {
            let (w_mem, w_off, _wt) = self.ensure_contiguous_igpu(weight)?;
            let gpsw = self.pool.alloc_uninit(checked_bytes(
                num_indices,
                elem_size,
                "embedding_bag_backward gpsw",
            )?)?;
            let gpsw_mem = require_raw_mem(&gpsw)?;
            let err_buf = self.pool.alloc_zeroed(4)?;
            let err_mem = require_raw_mem(&err_buf)?;
            let psw_work = if is_2d {
                num_indices
            } else {
                num_indices.max(num_bags)
            };
            let (cu, hit) = self.launch_cached_kernel(
                "embedding_bag_bwd_psw_float",
                EMBEDDING_BAG_BWD_PSW_SRC,
                &[psw_work],
                None,
                |ctx, k| {
                    ctx.set_arg_mem(k, 0, go_mem)?;
                    ctx.set_arg_mem(k, 1, w_mem)?;
                    ctx.set_arg_mem(k, 2, idx_mem)?;
                    ctx.set_arg_mem(k, 3, off_mem)?;
                    ctx.set_arg_mem(k, 4, gpsw_mem)?;
                    ctx.set_arg_mem(k, 5, err_mem)?;
                    ctx.set_arg_u32(k, 6, go_off)?;
                    ctx.set_arg_u32(k, 7, w_off)?;
                    ctx.set_arg_u32(k, 8, idx_off)?;
                    ctx.set_arg_u32(k, 9, off_off)?;
                    ctx.set_arg_u32(k, 10, v_u32)?;
                    ctx.set_arg_u32(k, 11, d_u32)?;
                    ctx.set_arg_u32(k, 12, nb_u32)?;
                    ctx.set_arg_u32(k, 13, ni_u32)?;
                    ctx.set_arg_u32(k, 14, fl_u32)?;
                    ctx.set_arg_u32(k, 15, u32::from(is_2d))?;
                    ctx.set_arg_i64(k, 16, pad_i64)?;
                    ctx.set_arg_i32(k, 17, idx_is_i64)?;
                    ctx.set_arg_i32(k, 18, off_is_i64)?;
                    ctx.set_arg_i32(k, 19, dtype_code)
                },
            )?;
            self.check_embedding_bag_err_flag(&err_buf, v, "embedding_bag_backward")?;
            total_cu += cu;
            all_hit &= hit;
            Some(gpsw)
        } else {
            None
        };

        Ok((grad_weight, grad_psw, total_cu, all_hit))
    }

    /// Runs native OpenCL `F32`/`F16`/`BF16` CSR SpMM `C[m, n] = A_csr[m, k] @ B[k, n]`
    /// with zero CPU fallback (`cpu_fallback_ops == 0`) on `Device::Igpu`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_csr_spmm(
        &self,
        crow: TensorView<'_>,
        col: TensorView<'_>,
        values: TensorView<'_>,
        dense_b: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = float_dtype_code(values.dtype)?;
        let out_shape = validate_csr_spmm(&crow, &col, &values, &dense_b, m, k, n)?;
        let total = out_shape.checked_numel()?;
        let nnz = values.shape.checked_numel()?;
        if total == 0 {
            let (cu_v, hit_v) = if m > 0 {
                self.validate_csr_spmm_igpu_indices(crow, col, m, k, nnz)?
            } else {
                (0, true)
            };
            return Ok((self.pool.alloc_zeroed(0)?, cu_v, hit_v));
        }
        let _ = to_u32(total, "csr_spmm total")?;

        let crow_is_i64 = index_is_i64(crow.dtype, "csr_spmm crow")?;
        let col_is_i64 = index_is_i64(col.dtype, "csr_spmm col")?;

        // `crow` always has length `m + 1 >= 1`, so `crow_mem` is guaranteed non-empty.
        let (crow_mem, crow_off, _ct) = self.ensure_contiguous_igpu(crow)?;
        let (col_mem, col_off, _colt) = if nnz > 0 {
            self.ensure_contiguous_igpu(col)?
        } else {
            (crow_mem, 0u32, None)
        };
        let (val_mem, val_off, _vt) = if nnz > 0 {
            self.ensure_contiguous_igpu(values)?
        } else {
            (crow_mem, 0u32, None)
        };

        let b_buf = require_igpu_buf(&dense_b)?;
        let elem_size = dense_b.dtype.byte_size();
        validate_view_bounds(
            dense_b.offset,
            dense_b.shape,
            dense_b.strides,
            elem_size,
            b_buf.len(),
        )?;
        let (b_mem, b_off, sb_r, sb_c) = if dense_b.shape.numel() > 0 {
            (
                require_raw_mem(b_buf)?,
                to_u32(dense_b.offset, "csr_spmm b_off")?,
                to_u32(dense_b.strides.as_slice()[0], "csr_spmm sb_r")?,
                to_u32(dense_b.strides.as_slice()[1], "csr_spmm sb_c")?,
            )
        } else {
            (crow_mem, 0u32, 0u32, 0u32)
        };

        let out = self
            .pool
            .alloc_uninit(checked_bytes(total, elem_size, "csr_spmm")?)?;
        let out_mem = require_raw_mem(&out)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let m_u32 = to_u32(m, "csr_spmm M")?;
        let k_u32 = to_u32(k, "csr_spmm K")?;
        let n_u32 = to_u32(n, "csr_spmm N")?;
        let nnz_u32 = to_u32(nnz, "csr_spmm nnz")?;

        let (cu, hit) = self.launch_cached_kernel(
            "csr_spmm_float",
            CSR_SPMM_SRC,
            &[total],
            None,
            |ctx, kh| {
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
                ctx.set_arg_u32(kh, 12, m_u32)?;
                ctx.set_arg_u32(kh, 13, k_u32)?;
                ctx.set_arg_u32(kh, 14, n_u32)?;
                ctx.set_arg_u32(kh, 15, nnz_u32)?;
                ctx.set_arg_i32(kh, 16, crow_is_i64)?;
                ctx.set_arg_i32(kh, 17, col_is_i64)?;
                ctx.set_arg_i32(kh, 18, dtype_code)
            },
        )?;

        let flags = self.pool.read_u32_scalar(&err_buf)?;
        if (flags & 1u32) != 0 {
            return Err(FireError::InvalidArgument(format!(
                "csr_spmm: invalid CSR crow_indices range (must satisfy 0 <= start <= end <= nnz={nnz})"
            )));
        }
        if (flags & 2u32) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "csr_spmm: column index out of bounds for K={k}"
            )));
        }
        Ok((out, cu, hit))
    }
}
