use fire_types::{DType, FireError, FireResult, Shape};

use crate::dispatch_surface::checked_out_bytes;
use crate::igpu::flex_sparse_kernels::{
    w14_float_dtype_code, CONV_TBC_FP64_SRC, CONV_TBC_SRC, FRAC_POOL_FP64_SRC, FRAC_POOL_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use super::super::validate_igpu_view;

struct ConvTbcDims {
    t_in: usize,
    b: usize,
    c_in: usize,
    kw: usize,
    c_out: usize,
    t_out: usize,
}

fn validate_conv_tbc(
    input: &TensorView<'_>,
    weight: &TensorView<'_>,
    bias: Option<&TensorView<'_>>,
    pad: usize,
    op: &str,
) -> FireResult<ConvTbcDims> {
    let _ = w14_float_dtype_code(input.dtype)?;
    if weight.dtype != input.dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: input dtype {} != weight dtype {}",
            input.dtype, weight.dtype
        )));
    }
    if let Some(bv) = bias {
        if bv.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: bias dtype {} != input dtype {}",
                bv.dtype, input.dtype
            )));
        }
    }
    if input.shape.rank() != 3 || weight.shape.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expects 3D input [T, B, C_in] and 3D weight [KW, C_in, C_out], got {} and {}",
            input.shape, weight.shape
        )));
    }
    let id = input.shape.dims();
    let wd = weight.shape.dims();
    let (t_in, b, c_in) = (id[0], id[1], id[2]);
    let (kw, w_cin, c_out) = (wd[0], wd[1], wd[2]);
    if w_cin != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: weight C_in ({w_cin}) != input C_in ({c_in})"
        )));
    }
    if let Some(bv) = bias {
        if bv.shape.rank() != 1 || bv.shape.dims()[0] != c_out {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: bias shape {} must be [C_out={c_out}]",
                bv.shape
            )));
        }
    }
    if kw == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: kernel width KW must be >= 1"
        )));
    }
    let padded_plus_one = pad
        .checked_mul(2)
        .and_then(|p2| t_in.checked_add(p2))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::OutOfBounds(format!("{op}: padded time length overflow")))?;
    if padded_plus_one < kw {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: padded time {} is smaller than kernel width {kw}",
            padded_plus_one - 1
        )));
    }
    let t_out = padded_plus_one - kw;
    Ok(ConvTbcDims {
        t_in,
        b,
        c_in,
        kw,
        c_out,
        t_out,
    })
}

impl IgpuContext {
    /// Executes native OpenCL `conv_tbc` forward pass:
    /// `input [T, B, C_in]`, `weight [KW, C_in, C_out]`, `bias [C_out]` -> `[T_out, B, C_out]`.
    pub fn run_conv_tbc_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: TensorView<'_>,
        pad: usize,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "conv_tbc_fwd";
        let dims = validate_conv_tbc(&input, &weight, Some(&bias), pad, op)?;
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&weight, op)?;
        let _ = validate_igpu_view(&bias, op)?;

        let out_numel = dims
            .t_out
            .checked_mul(dims.b)
            .and_then(|x| x.checked_mul(dims.c_out))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_numel overflow")))?;
        if out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(0)?, 0, true));
        }

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(out_numel, input.dtype, op)?)?;
        let out_mem = require_raw_mem(&out)?;

        let (b_mem, b_off, _bt) = self.ensure_contiguous_igpu(bias)?;
        let (in_mem, in_off, _it) = if input.shape.checked_numel()? > 0 {
            self.ensure_contiguous_igpu(input)?
        } else {
            (b_mem, 0u32, None)
        };
        let (w_mem, w_off, _wt) = if weight.shape.checked_numel()? > 0 {
            self.ensure_contiguous_igpu(weight)?
        } else {
            (b_mem, 0u32, None)
        };

        let tin_u32 = to_u32(dims.t_in, "conv_tbc T_in")?;
        let b_u32 = to_u32(dims.b, "conv_tbc B")?;
        let cin_u32 = to_u32(dims.c_in, "conv_tbc C_in")?;
        let kw_u32 = to_u32(dims.kw, "conv_tbc KW")?;
        let cout_u32 = to_u32(dims.c_out, "conv_tbc C_out")?;
        let tout_u32 = to_u32(dims.t_out, "conv_tbc T_out")?;
        let pad_u32 = to_u32(pad, "conv_tbc pad")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_conv_tbc_fwd_fp64", CONV_TBC_FP64_SRC)
        } else {
            ("w14_conv_tbc_fwd", CONV_TBC_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[out_numel], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, in_mem)?;
            ctx.set_arg_mem(kh, 1, w_mem)?;
            ctx.set_arg_mem(kh, 2, b_mem)?;
            ctx.set_arg_mem(kh, 3, out_mem)?;
            ctx.set_arg_u32(kh, 4, in_off)?;
            ctx.set_arg_u32(kh, 5, w_off)?;
            ctx.set_arg_u32(kh, 6, b_off)?;
            ctx.set_arg_u32(kh, 7, tin_u32)?;
            ctx.set_arg_u32(kh, 8, b_u32)?;
            ctx.set_arg_u32(kh, 9, cin_u32)?;
            ctx.set_arg_u32(kh, 10, kw_u32)?;
            ctx.set_arg_u32(kh, 11, cout_u32)?;
            ctx.set_arg_u32(kh, 12, tout_u32)?;
            ctx.set_arg_u32(kh, 13, pad_u32)?;
            ctx.set_arg_i32(kh, 14, dtype_code)
        })?;
        Ok((out, cu, hit))
    }

    /// Executes native OpenCL zero-atomic `conv_tbc` backward pass, returning
    /// `(grad_input [T, B, C_in], grad_weight [KW, C_in, C_out], grad_bias [C_out], compile_us, hit)`.
    pub fn run_conv_tbc_bwd(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        pad: usize,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "conv_tbc_bwd";
        let dims = validate_conv_tbc(&input, &weight, None, pad, op)?;
        let expected_go = Shape::try_new(&[dims.t_out, dims.b, dims.c_out])?;
        if grad_out.shape != &expected_go {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} must match {expected_go}",
                grad_out.shape
            )));
        }
        if grad_out.dtype != input.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: grad_out dtype {} != input dtype {}",
                grad_out.dtype, input.dtype
            )));
        }
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&weight, op)?;

        let in_numel = input.shape.checked_numel()?;
        let w_numel = weight.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let b_numel = dims.c_out;

        if go_numel == 0 {
            return Ok((
                self.pool
                    .alloc_zeroed(checked_out_bytes(in_numel, input.dtype, op)?)?,
                self.pool
                    .alloc_zeroed(checked_out_bytes(w_numel, input.dtype, op)?)?,
                self.pool
                    .alloc_zeroed(checked_out_bytes(b_numel, input.dtype, op)?)?,
                0,
                true,
            ));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (in_mem, in_off, _it) = if in_numel > 0 {
            self.ensure_contiguous_igpu(input)?
        } else {
            (go_mem, 0u32, None)
        };
        let (w_mem, w_off, _wt) = if w_numel > 0 {
            self.ensure_contiguous_igpu(weight)?
        } else {
            (go_mem, 0u32, None)
        };

        let tin_u32 = to_u32(dims.t_in, "conv_tbc_bwd T_in")?;
        let b_u32 = to_u32(dims.b, "conv_tbc_bwd B")?;
        let cin_u32 = to_u32(dims.c_in, "conv_tbc_bwd C_in")?;
        let kw_u32 = to_u32(dims.kw, "conv_tbc_bwd KW")?;
        let cout_u32 = to_u32(dims.c_out, "conv_tbc_bwd C_out")?;
        let tout_u32 = to_u32(dims.t_out, "conv_tbc_bwd T_out")?;
        let pad_u32 = to_u32(pad, "conv_tbc_bwd pad")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let src = if use_fp64 {
            CONV_TBC_FP64_SRC
        } else {
            CONV_TBC_SRC
        };

        let mut total_cu = 0u64;
        let mut all_hit = true;

        // 1. grad_input [T, B, C_in]
        let grad_in = if in_numel > 0 {
            let buf = self
                .pool
                .alloc_uninit(checked_out_bytes(in_numel, input.dtype, op)?)?;
            let dst_mem = require_raw_mem(&buf)?;
            let kname = if use_fp64 {
                "w14_conv_tbc_bwd_dx_fp64"
            } else {
                "w14_conv_tbc_bwd_dx"
            };
            let (cu, hit) =
                self.launch_cached_kernel(kname, src, &[in_numel], None, |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, w_mem)?;
                    ctx.set_arg_mem(kh, 2, dst_mem)?;
                    ctx.set_arg_u32(kh, 3, go_off)?;
                    ctx.set_arg_u32(kh, 4, w_off)?;
                    ctx.set_arg_u32(kh, 5, tin_u32)?;
                    ctx.set_arg_u32(kh, 6, b_u32)?;
                    ctx.set_arg_u32(kh, 7, cin_u32)?;
                    ctx.set_arg_u32(kh, 8, kw_u32)?;
                    ctx.set_arg_u32(kh, 9, cout_u32)?;
                    ctx.set_arg_u32(kh, 10, tout_u32)?;
                    ctx.set_arg_u32(kh, 11, pad_u32)?;
                    ctx.set_arg_i32(kh, 12, dtype_code)
                })?;
            total_cu = total_cu.saturating_add(cu);
            all_hit &= hit;
            buf
        } else {
            self.pool.alloc_zeroed(0)?
        };

        // 2. grad_weight [KW, C_in, C_out]
        let grad_w = if w_numel > 0 {
            if dims.t_in == 0 {
                self.pool
                    .alloc_zeroed(checked_out_bytes(w_numel, input.dtype, op)?)?
            } else {
                let buf = self
                    .pool
                    .alloc_uninit(checked_out_bytes(w_numel, input.dtype, op)?)?;
                let dst_mem = require_raw_mem(&buf)?;
                let kname = if use_fp64 {
                    "w14_conv_tbc_bwd_dw_fp64"
                } else {
                    "w14_conv_tbc_bwd_dw"
                };
                let (cu, hit) =
                    self.launch_cached_kernel(kname, src, &[w_numel], None, |ctx, kh| {
                        ctx.set_arg_mem(kh, 0, go_mem)?;
                        ctx.set_arg_mem(kh, 1, in_mem)?;
                        ctx.set_arg_mem(kh, 2, dst_mem)?;
                        ctx.set_arg_u32(kh, 3, go_off)?;
                        ctx.set_arg_u32(kh, 4, in_off)?;
                        ctx.set_arg_u32(kh, 5, tin_u32)?;
                        ctx.set_arg_u32(kh, 6, b_u32)?;
                        ctx.set_arg_u32(kh, 7, cin_u32)?;
                        ctx.set_arg_u32(kh, 8, kw_u32)?;
                        ctx.set_arg_u32(kh, 9, cout_u32)?;
                        ctx.set_arg_u32(kh, 10, tout_u32)?;
                        ctx.set_arg_u32(kh, 11, pad_u32)?;
                        ctx.set_arg_i32(kh, 12, dtype_code)
                    })?;
                total_cu = total_cu.saturating_add(cu);
                all_hit &= hit;
                buf
            }
        } else {
            self.pool.alloc_zeroed(0)?
        };

        // 3. grad_bias [C_out]
        let grad_b = if b_numel > 0 {
            let buf = self
                .pool
                .alloc_uninit(checked_out_bytes(b_numel, input.dtype, op)?)?;
            let dst_mem = require_raw_mem(&buf)?;
            let kname = if use_fp64 {
                "w14_conv_tbc_bwd_db_fp64"
            } else {
                "w14_conv_tbc_bwd_db"
            };
            let (cu, hit) =
                self.launch_cached_kernel(kname, src, &[b_numel], None, |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, dst_mem)?;
                    ctx.set_arg_u32(kh, 2, go_off)?;
                    ctx.set_arg_u32(kh, 3, tout_u32)?;
                    ctx.set_arg_u32(kh, 4, b_u32)?;
                    ctx.set_arg_u32(kh, 5, cout_u32)?;
                    ctx.set_arg_i32(kh, 6, dtype_code)
                })?;
            total_cu = total_cu.saturating_add(cu);
            all_hit &= hit;
            buf
        } else {
            self.pool.alloc_zeroed(0)?
        };

        Ok((grad_in, grad_w, grad_b, total_cu, all_hit))
    }

    /// Executes native OpenCL `fractional_max_pool2d` forward pass, returning
    /// `(out, indices_i64, compile_us, hit)` matching PyTorch 2.14.1 `generate_intervals`
    /// (`samples[0]=W, samples[1]=H`) and last-NaN tie-breaking.
    pub fn run_fractional_max_pool2d_fwd(
        &self,
        input: TensorView<'_>,
        kernel_size: [usize; 2],
        output_size: [usize; 2],
        random_samples: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool2d_fwd";
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let rs_code = w14_float_dtype_code(random_samples.dtype)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&random_samples, op)?;

        let (unbatched, n, c, h_in, w_in) = match input.shape.dims() {
            [c, h, w] => (true, 1usize, *c, *h, *w),
            [n, c, h, w] => (false, *n, *c, *h, *w),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    input.shape
                )));
            }
        };
        if c == 0 || h_in == 0 || w_in == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-batch dims must be non-zero, got {}",
                input.shape
            )));
        }
        let [kh, kw] = kernel_size;
        let [h_out, w_out] = output_size;
        if kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
            )));
        }
        if kh > h_in || h_out - 1 > h_in - kh || kw > w_in || w_out - 1 > w_in - kw {
            return Err(FireError::InvalidArgument(format!(
                "{op}: output_size ({h_out}, {w_out}) + kernel_size ({kh}, {kw}) - 1 exceeds input ({h_in}, {w_in})"
            )));
        }
        let rs_dims = random_samples.shape.dims();
        let valid_rs = if unbatched {
            rs_dims == [c, 2] || rs_dims == [1, c, 2]
        } else {
            rs_dims == [n, c, 2]
        };
        if !valid_rs {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: random_samples shape {} incompatible with (N={n}, C={c}, 2)",
                random_samples.shape
            )));
        }

        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        let out_hw = h_out
            .checked_mul(w_out)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_hw overflow")))?;
        let total = planes
            .checked_mul(out_hw)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total numel overflow")))?;
        if total == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (in_mem, in_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (rs_mem, rs_off, _rst) = self.ensure_contiguous_igpu(random_samples)?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, input.dtype, op)?)?;
        let indices = self
            .pool
            .alloc_uninit(checked_out_bytes(total, DType::I64, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let idx_mem = require_raw_mem(&indices)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let planes_u32 = to_u32(planes, "frac_pool2d planes")?;
        let hi_u32 = to_u32(h_in, "frac_pool2d H_in")?;
        let wi_u32 = to_u32(w_in, "frac_pool2d W_in")?;
        let ho_u32 = to_u32(h_out, "frac_pool2d H_out")?;
        let wo_u32 = to_u32(w_out, "frac_pool2d W_out")?;
        let kh_u32 = to_u32(kh, "frac_pool2d KH")?;
        let kw_u32 = to_u32(kw, "frac_pool2d KW")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_frac_max_pool2d_fwd_fp64", FRAC_POOL_FP64_SRC)
        } else {
            ("w14_frac_max_pool2d_fwd", FRAC_POOL_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, in_mem)?;
            ctx.set_arg_mem(kh, 1, rs_mem)?;
            ctx.set_arg_mem(kh, 2, out_mem)?;
            ctx.set_arg_mem(kh, 3, idx_mem)?;
            ctx.set_arg_mem(kh, 4, err_mem)?;
            ctx.set_arg_u32(kh, 5, in_off)?;
            ctx.set_arg_u32(kh, 6, rs_off)?;
            ctx.set_arg_u32(kh, 7, planes_u32)?;
            ctx.set_arg_u32(kh, 8, hi_u32)?;
            ctx.set_arg_u32(kh, 9, wi_u32)?;
            ctx.set_arg_u32(kh, 10, ho_u32)?;
            ctx.set_arg_u32(kh, 11, wo_u32)?;
            ctx.set_arg_u32(kh, 12, kh_u32)?;
            ctx.set_arg_u32(kh, 13, kw_u32)?;
            ctx.set_arg_i32(kh, 14, dtype_code)?;
            ctx.set_arg_i32(kh, 15, rs_code)
        })?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: random_samples values must be finite and in [0.0, 1.0)"
            )));
        }
        Ok((out, indices, cu, hit))
    }

    fn run_fractional_max_pool_bwd_impl(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        planes: usize,
        in_spatial: usize,
        out_spatial: usize,
        op: &str,
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let dtype_code = w14_float_dtype_code(grad_out.dtype)?;
        let idx_is_i64 = index_is_i64(indices.dtype, op)?;
        if grad_out.shape != indices.shape {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: grad_out shape {} != indices shape {}",
                grad_out.shape, indices.shape
            )));
        }
        let _ = validate_igpu_view(&grad_out, op)?;
        let _ = validate_igpu_view(&indices, op)?;

        let in_numel = planes
            .checked_mul(in_spatial)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: in_numel overflow")))?;
        let out_numel = planes
            .checked_mul(out_spatial)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_numel overflow")))?;
        let in_bytes = checked_out_bytes(in_numel, grad_out.dtype, op)?;

        if in_numel == 0 || out_numel == 0 {
            return Ok((self.pool.alloc_zeroed(in_bytes)?, 0, true));
        }

        let (go_mem, go_off, _got) = self.ensure_contiguous_igpu(grad_out)?;
        let (idx_mem, idx_off, _it) = self.ensure_contiguous_igpu(indices)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let planes_u32 = to_u32(planes, "frac_pool_bwd planes")?;
        let in_sp_u32 = to_u32(in_spatial, "frac_pool_bwd in_spatial")?;
        let out_sp_u32 = to_u32(out_spatial, "frac_pool_bwd out_spatial")?;

        if grad_out.dtype == DType::F64 && self.supports_fp64() {
            let grad_in = self.pool.alloc_zeroed(in_bytes)?;
            let gi_mem = require_raw_mem(&grad_in)?;
            let (cu, hit) = self.launch_cached_kernel(
                "w14_frac_max_pool_bwd_fp64",
                FRAC_POOL_FP64_SRC,
                &[planes],
                None,
                |ctx, kh| {
                    ctx.set_arg_mem(kh, 0, go_mem)?;
                    ctx.set_arg_mem(kh, 1, idx_mem)?;
                    ctx.set_arg_mem(kh, 2, gi_mem)?;
                    ctx.set_arg_mem(kh, 3, err_mem)?;
                    ctx.set_arg_u32(kh, 4, go_off)?;
                    ctx.set_arg_u32(kh, 5, idx_off)?;
                    ctx.set_arg_u32(kh, 6, planes_u32)?;
                    ctx.set_arg_u32(kh, 7, in_sp_u32)?;
                    ctx.set_arg_u32(kh, 8, out_sp_u32)?;
                    ctx.set_arg_i32(kh, 9, idx_is_i64)
                },
            )?;
            let flag = self.pool.read_u32_scalar(&err_buf)?;
            if flag != 0 {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: pooling index out of bounds for in_spatial={in_spatial}"
                )));
            }
            return Ok((grad_in, cu, hit));
        }

        let acc_f32 = self
            .pool
            .alloc_zeroed(checked_out_bytes(in_numel, DType::F32, op)?)?;
        let acc_mem = require_raw_mem(&acc_f32)?;

        let (cu1, hit1) = self.launch_cached_kernel(
            "w14_frac_max_pool_bwd_f32",
            FRAC_POOL_SRC,
            &[out_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, go_mem)?;
                ctx.set_arg_mem(kh, 1, idx_mem)?;
                ctx.set_arg_mem(kh, 2, acc_mem)?;
                ctx.set_arg_mem(kh, 3, err_mem)?;
                ctx.set_arg_u32(kh, 4, go_off)?;
                ctx.set_arg_u32(kh, 5, idx_off)?;
                ctx.set_arg_u32(kh, 6, planes_u32)?;
                ctx.set_arg_u32(kh, 7, in_sp_u32)?;
                ctx.set_arg_u32(kh, 8, out_sp_u32)?;
                ctx.set_arg_i32(kh, 9, idx_is_i64)?;
                ctx.set_arg_i32(kh, 10, dtype_code)
            },
        )?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: pooling index out of bounds for in_spatial={in_spatial}"
            )));
        }

        if grad_out.dtype == DType::F32 {
            return Ok((acc_f32, cu1, hit1));
        }

        let grad_in = self.pool.alloc_uninit(in_bytes)?;
        let gi_mem = require_raw_mem(&grad_in)?;
        let in_numel_u32 = to_u32(in_numel, "frac_pool_bwd in_numel")?;
        let (cu2, hit2) = self.launch_cached_kernel(
            "w14_cast_f32_to_w14",
            FRAC_POOL_SRC,
            &[in_numel],
            None,
            |ctx, kh| {
                ctx.set_arg_mem(kh, 0, acc_mem)?;
                ctx.set_arg_mem(kh, 1, gi_mem)?;
                ctx.set_arg_u32(kh, 2, in_numel_u32)?;
                ctx.set_arg_i32(kh, 3, dtype_code)
            },
        )?;
        drop(acc_f32);
        Ok((grad_in, cu1.saturating_add(cu2), hit1 && hit2))
    }

    /// Executes native OpenCL `fractional_max_pool2d` scatter-add backward pass for
    /// `in_shape = [N, C, H_in, W_in]`.
    pub fn run_fractional_max_pool2d_bwd(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: [usize; 4],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool2d_bwd";
        let [n, c, h_in, w_in] = in_shape;
        let (go_planes, out_hw) = match grad_out.shape.dims() {
            [gc, ho, wo] if n == 1 && *gc == c => (c, ho.checked_mul(*wo)),
            [gn, gc, ho, wo] if *gn == n && *gc == c => {
                (n.checked_mul(c).unwrap_or(0), ho.checked_mul(*wo))
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: grad_out shape {} incompatible with in_shape {in_shape:?}",
                    grad_out.shape
                )));
            }
        };
        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        if go_planes != planes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: plane count mismatch ({go_planes} vs {planes})"
            )));
        }
        let in_spatial = h_in
            .checked_mul(w_in)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: in_spatial overflow")))?;
        let out_spatial =
            out_hw.ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_spatial overflow")))?;
        self.run_fractional_max_pool_bwd_impl(
            grad_out,
            indices,
            planes,
            in_spatial,
            out_spatial,
            op,
        )
    }

    /// Executes native OpenCL `fractional_max_pool3d` forward pass, returning
    /// `(out, indices_i64, compile_us, hit)` matching PyTorch 2.14.1 `generate_intervals`
    /// (`samples[0]=D, samples[1]=H, samples[2]=W`) and last-NaN tie-breaking.
    pub fn run_fractional_max_pool3d_fwd(
        &self,
        input: TensorView<'_>,
        kernel_size: [usize; 3],
        output_size: [usize; 3],
        random_samples: TensorView<'_>,
    ) -> FireResult<(IgpuBuffer, IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool3d_fwd";
        let dtype_code = w14_float_dtype_code(input.dtype)?;
        let rs_code = w14_float_dtype_code(random_samples.dtype)?;
        let _ = validate_igpu_view(&input, op)?;
        let _ = validate_igpu_view(&random_samples, op)?;

        let (unbatched, n, c, d_in, h_in, w_in) = match input.shape.dims() {
            [c, d, h, w] => (true, 1usize, *c, *d, *h, *w),
            [n, c, d, h, w] => (false, *n, *c, *d, *h, *w),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: expects 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    input.shape
                )));
            }
        };
        if c == 0 || d_in == 0 || h_in == 0 || w_in == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-batch dims must be non-zero, got {}",
                input.shape
            )));
        }
        let [kd, kh, kw] = kernel_size;
        let [d_out, h_out, w_out] = output_size;
        if kd == 0 || kh == 0 || kw == 0 || d_out == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: kernel_size ({kernel_size:?}) and output_size ({output_size:?}) must be > 0"
            )));
        }
        if kd > d_in
            || d_out - 1 > d_in - kd
            || kh > h_in
            || h_out - 1 > h_in - kh
            || kw > w_in
            || w_out - 1 > w_in - kw
        {
            return Err(FireError::InvalidArgument(format!(
                "{op}: output_size ({d_out}, {h_out}, {w_out}) + kernel_size ({kd}, {kh}, {kw}) - 1 exceeds input ({d_in}, {h_in}, {w_in})"
            )));
        }
        let rs_dims = random_samples.shape.dims();
        let valid_rs = if unbatched {
            rs_dims == [c, 3] || rs_dims == [1, c, 3]
        } else {
            rs_dims == [n, c, 3]
        };
        if !valid_rs {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: random_samples shape {} incompatible with (N={n}, C={c}, 3)",
                random_samples.shape
            )));
        }

        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        let out_dhw = d_out
            .checked_mul(h_out)
            .and_then(|x| x.checked_mul(w_out))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_dhw overflow")))?;
        let total = planes
            .checked_mul(out_dhw)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: total numel overflow")))?;
        if total == 0 {
            return Ok((
                self.pool.alloc_zeroed(0)?,
                self.pool.alloc_zeroed(0)?,
                0,
                true,
            ));
        }

        let (in_mem, in_off, _it) = self.ensure_contiguous_igpu(input)?;
        let (rs_mem, rs_off, _rst) = self.ensure_contiguous_igpu(random_samples)?;

        let out = self
            .pool
            .alloc_uninit(checked_out_bytes(total, input.dtype, op)?)?;
        let indices = self
            .pool
            .alloc_uninit(checked_out_bytes(total, DType::I64, op)?)?;
        let out_mem = require_raw_mem(&out)?;
        let idx_mem = require_raw_mem(&indices)?;
        let err_buf = self.pool.alloc_zeroed(4)?;
        let err_mem = require_raw_mem(&err_buf)?;

        let planes_u32 = to_u32(planes, "frac_pool3d planes")?;
        let di_u32 = to_u32(d_in, "frac_pool3d D_in")?;
        let hi_u32 = to_u32(h_in, "frac_pool3d H_in")?;
        let wi_u32 = to_u32(w_in, "frac_pool3d W_in")?;
        let do_u32 = to_u32(d_out, "frac_pool3d D_out")?;
        let ho_u32 = to_u32(h_out, "frac_pool3d H_out")?;
        let wo_u32 = to_u32(w_out, "frac_pool3d W_out")?;
        let kd_u32 = to_u32(kd, "frac_pool3d KD")?;
        let kh_u32 = to_u32(kh, "frac_pool3d KH")?;
        let kw_u32 = to_u32(kw, "frac_pool3d KW")?;

        let use_fp64 = input.dtype == DType::F64 && self.supports_fp64();
        let (kname, ksrc) = if use_fp64 {
            ("w14_frac_max_pool3d_fwd_fp64", FRAC_POOL_FP64_SRC)
        } else {
            ("w14_frac_max_pool3d_fwd", FRAC_POOL_SRC)
        };

        let (cu, hit) = self.launch_cached_kernel(kname, ksrc, &[total], None, |ctx, kh| {
            ctx.set_arg_mem(kh, 0, in_mem)?;
            ctx.set_arg_mem(kh, 1, rs_mem)?;
            ctx.set_arg_mem(kh, 2, out_mem)?;
            ctx.set_arg_mem(kh, 3, idx_mem)?;
            ctx.set_arg_mem(kh, 4, err_mem)?;
            ctx.set_arg_u32(kh, 5, in_off)?;
            ctx.set_arg_u32(kh, 6, rs_off)?;
            ctx.set_arg_u32(kh, 7, planes_u32)?;
            ctx.set_arg_u32(kh, 8, di_u32)?;
            ctx.set_arg_u32(kh, 9, hi_u32)?;
            ctx.set_arg_u32(kh, 10, wi_u32)?;
            ctx.set_arg_u32(kh, 11, do_u32)?;
            ctx.set_arg_u32(kh, 12, ho_u32)?;
            ctx.set_arg_u32(kh, 13, wo_u32)?;
            ctx.set_arg_u32(kh, 14, kd_u32)?;
            ctx.set_arg_u32(kh, 15, kh_u32)?;
            ctx.set_arg_u32(kh, 16, kw_u32)?;
            ctx.set_arg_i32(kh, 17, dtype_code)?;
            ctx.set_arg_i32(kh, 18, rs_code)
        })?;
        let flag = self.pool.read_u32_scalar(&err_buf)?;
        if flag != 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: random_samples values must be finite and in [0.0, 1.0)"
            )));
        }
        Ok((out, indices, cu, hit))
    }

    /// Executes native OpenCL `fractional_max_pool3d` scatter-add backward pass for
    /// `in_shape = [N, C, D_in, H_in, W_in]`.
    pub fn run_fractional_max_pool3d_bwd(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: [usize; 5],
    ) -> FireResult<(IgpuBuffer, u64, bool)> {
        let op = "fractional_max_pool3d_bwd";
        let [n, c, d_in, h_in, w_in] = in_shape;
        let (go_planes, out_dhw) = match grad_out.shape.dims() {
            [gc, d_o, h_o, w_o] if n == 1 && *gc == c => {
                (c, d_o.checked_mul(*h_o).and_then(|v| v.checked_mul(*w_o)))
            }
            [gn, gc, d_o, h_o, w_o] if *gn == n && *gc == c => (
                n.checked_mul(c).unwrap_or(0),
                d_o.checked_mul(*h_o).and_then(|v| v.checked_mul(*w_o)),
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: grad_out shape {} incompatible with in_shape {in_shape:?}",
                    grad_out.shape
                )));
            }
        };
        let planes = n
            .checked_mul(c)
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: planes overflow")))?;
        if go_planes != planes {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: plane count mismatch ({go_planes} vs {planes})"
            )));
        }
        let in_spatial = d_in
            .checked_mul(h_in)
            .and_then(|v| v.checked_mul(w_in))
            .ok_or_else(|| FireError::OutOfBounds(format!("{op}: in_spatial overflow")))?;
        let out_spatial =
            out_dhw.ok_or_else(|| FireError::OutOfBounds(format!("{op}: out_spatial overflow")))?;
        self.run_fractional_max_pool_bwd_impl(
            grad_out,
            indices,
            planes,
            in_spatial,
            out_spatial,
            op,
        )
    }
}
