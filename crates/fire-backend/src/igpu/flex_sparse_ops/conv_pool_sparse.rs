use fire_types::{DType, FireError, FireResult, Shape};

use crate::dispatch_surface::checked_out_bytes;
use crate::igpu::ffi::ClMem;
use crate::igpu::flex_sparse_kernels::{
    w14_float_dtype_code, BSR_SPMM_FP64_SRC, BSR_SPMM_SRC, CONV_TBC_FP64_SRC, CONV_TBC_SRC,
    FRAC_POOL_FP64_SRC, FRAC_POOL_SRC, RRELU_FP64_SRC, RRELU_SRC, SAMPLED_ADDMM_CSR_FP64_SRC,
    SAMPLED_ADDMM_CSR_SRC, SEMI_STRUCTURED_2_4_MM_FP64_SRC, SEMI_STRUCTURED_2_4_MM_SRC,
    THRESHOLD_SRC, VALIDATE_CROW_SRC,
};
use crate::igpu::pool::IgpuBuffer;
use crate::igpu::{index_is_i64, require_raw_mem, to_u32, IgpuContext};
use crate::TensorView;

use super::validate_igpu_view;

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
