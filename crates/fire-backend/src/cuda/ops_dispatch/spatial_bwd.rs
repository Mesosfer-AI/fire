//! Spatial backward (`conv3d`, `conv_transpose2d`, `adaptive_avg_pool2d`, `adaptive_max_pool2d`)
//! and 2D `im2col` / `col2im` CUDA dispatchers.

use fire_types::{DType, FireError, FireResult, Shape};

use super::{
    arg_ptr, checked_elem_bytes, checked_range_bytes, checked_u32, checked_u64,
    ensure_buf_capacity, grid_1d_strided as grid_1d, is_mock_cuda, CudaBufRef, BLOCK_1D,
};
use crate::cpu::spatial_ext::{
    validate_adaptive_max_pool2d_backward, validate_adaptive_pool2d_backward,
    validate_conv3d_backward, validate_conv_transpose2d_backward, validate_fold_col2im,
    validate_unfold_im2col, Conv3dParams, ConvTranspose2dParams,
};
use crate::cpu::{read_f64_at, read_i32_at, write_f64_at};
use crate::cuda::kernels_moe_dtype17::cuda_wave13_float_dtype_code;
use crate::cuda::kernels_spatial_bwd::{
    CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC, CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
    CUDA_WAVE13_COL2IM_FOLD2D_SRC, CUDA_WAVE13_CONV3D_BWD_BIAS_SRC,
    CUDA_WAVE13_CONV3D_BWD_INPUT_SRC, CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC,
    CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC, CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
    CUDA_WAVE13_IM2COL_UNFOLD2D_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::{StorageBuffer, TensorView};

#[inline]
fn adaptive_start(idx: usize, in_sz: usize, out_sz: usize) -> usize {
    ((idx as u128 * in_sz as u128) / out_sz as u128) as usize
}

#[inline]
fn adaptive_end(idx: usize, in_sz: usize, out_sz: usize) -> usize {
    ((idx as u128 + 1) * in_sz as u128).div_ceil(out_sz as u128) as usize
}

pub(super) fn read_contiguous_f64_from_cuda(
    buf: &CudaBuffer,
    offset: usize,
    numel: usize,
    dtype: DType,
) -> FireResult<Vec<f64>> {
    let bytes = buf.read_to_host_bytes()?;
    let mut out = Vec::with_capacity(numel);
    for i in 0..numel {
        let idx = offset
            .checked_add(i)
            .ok_or_else(|| FireError::OutOfBounds("Element index overflow".into()))?;
        out.push(read_f64_at(&bytes, dtype, idx)?);
    }
    Ok(out)
}

pub(super) fn f64_vec_to_dtype_bytes(vals: &[f64], dtype: DType, op: &str) -> FireResult<Vec<u8>> {
    let byte_len = checked_elem_bytes(vals.len(), dtype.byte_size(), op, "output")?;
    let mut bytes = vec![0u8; byte_len];
    for (i, &v) in vals.iter().enumerate() {
        write_f64_at(&mut bytes, dtype, i, v)?;
    }
    Ok(bytes)
}

impl CudaContext {
    #[inline]
    pub(super) fn require_cuda_buf_w13<'a>(
        &self,
        view: &TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<&'a CudaBuffer> {
        let StorageBuffer::Cuda(buf) = view.buf else {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: expected Device::Cuda storage for '{label}', got {}",
                view.buf.device()
            )));
        };
        if !buf.belongs_to_pool(&self.pool) {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: buffer '{label}' (cuda:{}) does not belong to cuda:{}'s pool/context",
                buf.ordinal(),
                self.ordinal
            )));
        }
        Ok(buf)
    }

    pub(super) fn ensure_contiguous_cuda_w13<'a>(
        &self,
        view: TensorView<'a>,
        op: &str,
        label: &str,
    ) -> FireResult<(CudaBufRef<'a>, usize)> {
        let buf = self.require_cuda_buf_w13(&view, op, label)?;
        let numel = view.shape.checked_numel()?;
        if view.is_contiguous() {
            if numel > 0 {
                let req =
                    checked_range_bytes(view.offset, numel, view.dtype.byte_size(), op, label)?;
                ensure_buf_capacity(buf, req, op, label)?;
            }
            return Ok((CudaBufRef::Borrowed(buf), view.offset));
        }
        let owned = self.run_contiguous_copy(view)?;
        Ok((CudaBufRef::Owned(owned), 0))
    }

    pub(super) fn check_oob_flag_w13(
        &self,
        oob_flag: &CudaBuffer,
        op: &str,
        dim_size: usize,
    ) -> FireResult<()> {
        let raw = oob_flag.read_to_host_bytes()?;
        if raw.len() >= 4 && u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) != 0 {
            return Err(FireError::OutOfBounds(format!(
                "{op}: index out of bounds for spatial plane {dim_size}"
            )));
        }
        Ok(())
    }

    // 1. 3D Convolution Backward (`dx`, `dw`, optional `db`)

    /// Computes 3D convolution backward `(grad_x, grad_w, Option<grad_bias>)` natively on CUDA
    /// via `conv3d_bwd_input_kernel`, `conv3d_bwd_weight_kernel`, and `conv3d_bwd_bias_kernel`.
    pub fn run_conv3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv3dParams,
    ) -> FireResult<(CudaBuffer, CudaBuffer, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_conv3d_backward";
        let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda_w13(w, OP, "w")?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let xd = x.shape.dims();
        let wd = w.shape.dims();
        let od = out_shape.dims();
        let (n_batch, c_in, d_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
        let (c_out, c_in_g, kd, kh, kw) = (wd[0], wd[1], wd[2], wd[3], wd[4]);
        let (d_out, h_out, w_out) = (od[2], od[3], od[4]);

        let mut grad_x = self
            .pool
            .alloc_zeroed(checked_elem_bytes(x_numel, elem_bytes, OP, "grad_x")?)?;
        let mut grad_w = self
            .pool
            .alloc_zeroed(checked_elem_bytes(w_numel, elem_bytes, OP, "grad_w")?)?;
        let mut grad_b = if has_bias {
            Some(
                self.pool
                    .alloc_zeroed(checked_elem_bytes(c_out, elem_bytes, OP, "grad_b")?)?,
            )
        } else {
            None
        };

        if go_numel > 0 && x_numel > 0 && w_numel > 0 {
            let mut go_ptr = go_buf.device_ptr();
            let mut x_ptr = x_buf.device_ptr();
            let mut w_ptr = w_buf.device_ptr();
            let mut gx_ptr = grad_x.device_ptr();
            let mut gw_ptr = grad_w.device_ptr();
            let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
            let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
            let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
            let mut n_u32 = checked_u32(n_batch, OP, "N")?;
            let mut cin_u32 = checked_u32(c_in, OP, "C_in")?;
            let mut din_u32 = checked_u32(d_in, OP, "D_in")?;
            let mut hin_u32 = checked_u32(h_in, OP, "H_in")?;
            let mut win_u32 = checked_u32(w_in, OP, "W_in")?;
            let mut cout_u32 = checked_u32(c_out, OP, "C_out")?;
            let mut kd_u32 = checked_u32(kd, OP, "Kd")?;
            let mut kh_u32 = checked_u32(kh, OP, "Kh")?;
            let mut kw_u32 = checked_u32(kw, OP, "Kw")?;
            let mut dout_u32 = checked_u32(d_out, OP, "D_out")?;
            let mut hout_u32 = checked_u32(h_out, OP, "H_out")?;
            let mut wout_u32 = checked_u32(w_out, OP, "W_out")?;
            let mut sd_u32 = checked_u32(params.stride[0], OP, "sd")?;
            let mut sh_u32 = checked_u32(params.stride[1], OP, "sh")?;
            let mut sw_u32 = checked_u32(params.stride[2], OP, "sw")?;
            let mut pd_u32 = checked_u32(params.padding[0], OP, "pd")?;
            let mut ph_u32 = checked_u32(params.padding[1], OP, "ph")?;
            let mut pw_u32 = checked_u32(params.padding[2], OP, "pw")?;
            let mut dd_u32 = checked_u32(params.dilation[0], OP, "dd")?;
            let mut dh_u32 = checked_u32(params.dilation[1], OP, "dh")?;
            let mut dw_u32 = checked_u32(params.dilation[2], OP, "dw")?;
            let mut groups_u32 = checked_u32(params.groups, OP, "groups")?;

            let mut args_dx = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut w_ptr),
                arg_ptr(&mut gx_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut w_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut din_u32),
                arg_ptr(&mut hin_u32),
                arg_ptr(&mut win_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut kd_u32),
                arg_ptr(&mut kh_u32),
                arg_ptr(&mut kw_u32),
                arg_ptr(&mut dout_u32),
                arg_ptr(&mut hout_u32),
                arg_ptr(&mut wout_u32),
                arg_ptr(&mut sd_u32),
                arg_ptr(&mut sh_u32),
                arg_ptr(&mut sw_u32),
                arg_ptr(&mut pd_u32),
                arg_ptr(&mut ph_u32),
                arg_ptr(&mut pw_u32),
                arg_ptr(&mut dd_u32),
                arg_ptr(&mut dh_u32),
                arg_ptr(&mut dw_u32),
                arg_ptr(&mut groups_u32),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated capacities; `args_dx`
            // matches `conv3d_bwd_input_kernel` in `CUDA_WAVE13_CONV3D_BWD_INPUT_SRC`.
            unsafe {
                self.launch_cached_kernel(
                    "conv3d_bwd_input_kernel",
                    CUDA_WAVE13_CONV3D_BWD_INPUT_SRC,
                    &[],
                    grid_1d(x_numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args_dx,
                )?;
            }

            let mut args_dw = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut gw_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut x_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut din_u32),
                arg_ptr(&mut hin_u32),
                arg_ptr(&mut win_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut kd_u32),
                arg_ptr(&mut kh_u32),
                arg_ptr(&mut kw_u32),
                arg_ptr(&mut dout_u32),
                arg_ptr(&mut hout_u32),
                arg_ptr(&mut wout_u32),
                arg_ptr(&mut sd_u32),
                arg_ptr(&mut sh_u32),
                arg_ptr(&mut sw_u32),
                arg_ptr(&mut pd_u32),
                arg_ptr(&mut ph_u32),
                arg_ptr(&mut pw_u32),
                arg_ptr(&mut dd_u32),
                arg_ptr(&mut dh_u32),
                arg_ptr(&mut dw_u32),
                arg_ptr(&mut groups_u32),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated capacities; `args_dw`
            // matches `conv3d_bwd_weight_kernel` in `CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC`.
            unsafe {
                self.launch_cached_kernel(
                    "conv3d_bwd_weight_kernel",
                    CUDA_WAVE13_CONV3D_BWD_WEIGHT_SRC,
                    &[],
                    grid_1d(w_numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args_dw,
                )?;
            }
        }

        if let Some(ref mut gb_buf) = grad_b {
            if go_numel > 0 && c_out > 0 {
                let mut go_ptr = go_buf.device_ptr();
                let mut gb_ptr = gb_buf.device_ptr();
                let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
                let mut n_u32 = checked_u32(n_batch, OP, "N")?;
                let mut cout_u32 = checked_u32(c_out, OP, "C_out")?;
                let mut spatial_u64 = checked_u64(d_out * h_out * w_out, OP, "spatial_out")?;
                let mut args_db = [
                    arg_ptr(&mut go_ptr),
                    arg_ptr(&mut gb_ptr),
                    arg_ptr(&mut go_off),
                    arg_ptr(&mut n_u32),
                    arg_ptr(&mut cout_u32),
                    arg_ptr(&mut spatial_u64),
                    arg_ptr(&mut dtype_code),
                ];
                // SAFETY: All buffers belong to `self.pool` with validated capacities; `args_db`
                // matches `conv3d_bwd_bias_kernel` in `CUDA_WAVE13_CONV3D_BWD_BIAS_SRC`.
                unsafe {
                    self.launch_cached_kernel(
                        "conv3d_bwd_bias_kernel",
                        CUDA_WAVE13_CONV3D_BWD_BIAS_SRC,
                        &[],
                        grid_1d(c_out, OP)?,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args_db,
                    )?;
                }
            }
        }

        if is_mock_cuda(self) && go_numel > 0 {
            let go = read_contiguous_f64_from_cuda(go_buf.as_buf(), go_off_sz, go_numel, x.dtype)?;
            if x_numel > 0 && w_numel > 0 {
                let xd_v =
                    read_contiguous_f64_from_cuda(x_buf.as_buf(), x_off_sz, x_numel, x.dtype)?;
                let wd_v =
                    read_contiguous_f64_from_cuda(w_buf.as_buf(), w_off_sz, w_numel, w.dtype)?;
                let c_out_g = c_out / params.groups;
                let hw_in = h_in * w_in;
                let dhw_in = d_in * hw_in;
                let hw_out = h_out * w_out;
                let dhw_out = d_out * hw_out;
                let k_hw = kh * kw;
                let k_dhw = kd * k_hw;
                let mut gx = vec![0.0f64; x_numel];
                let mut gw = vec![0.0f64; w_numel];
                let mut gb = if has_bias {
                    vec![0.0f64; c_out]
                } else {
                    Vec::new()
                };
                for batch in 0..n_batch {
                    let x_n = batch * c_in * dhw_in;
                    let o_n = batch * c_out * dhw_out;
                    for g in 0..params.groups {
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let o_c = o_n + oc * dhw_out;
                            let w_oc = oc * c_in_g * k_dhw;
                            for od_i in 0..d_out {
                                let o_d = o_c + od_i * hw_out;
                                for oh_i in 0..h_out {
                                    let o_h = o_d + oh_i * w_out;
                                    for ow_i in 0..w_out {
                                        let gv = go[o_h + ow_i];
                                        if has_bias {
                                            gb[oc] += gv;
                                        }
                                        for icl in 0..c_in_g {
                                            let ic = g * c_in_g + icl;
                                            let x_c = x_n + ic * dhw_in;
                                            let w_c = w_oc + icl * k_dhw;
                                            for tkd in 0..kd {
                                                let id = (od_i * params.stride[0]
                                                    + tkd * params.dilation[0])
                                                    as isize
                                                    - params.padding[0] as isize;
                                                if id < 0 || id >= d_in as isize {
                                                    continue;
                                                }
                                                let x_d = x_c + (id as usize) * hw_in;
                                                let w_d = w_c + tkd * k_hw;
                                                for tkh in 0..kh {
                                                    let ih = (oh_i * params.stride[1]
                                                        + tkh * params.dilation[1])
                                                        as isize
                                                        - params.padding[1] as isize;
                                                    if ih < 0 || ih >= h_in as isize {
                                                        continue;
                                                    }
                                                    let x_h = x_d + (ih as usize) * w_in;
                                                    let w_h = w_d + tkh * kw;
                                                    for tkw in 0..kw {
                                                        let iw = (ow_i * params.stride[2]
                                                            + tkw * params.dilation[2])
                                                            as isize
                                                            - params.padding[2] as isize;
                                                        if iw < 0 || iw >= w_in as isize {
                                                            continue;
                                                        }
                                                        let xi = x_h + iw as usize;
                                                        let wi = w_h + tkw;
                                                        gx[xi] += gv * wd_v[wi];
                                                        gw[wi] += gv * xd_v[xi];
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                grad_x.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gx, x.dtype, OP)?)?;
                grad_w.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gw, w.dtype, OP)?)?;
                if let Some(ref mut gb_buf) = grad_b {
                    gb_buf.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gb, x.dtype, OP)?)?;
                }
            } else if let Some(ref mut gb_buf) = grad_b {
                let spatial = d_out * h_out * w_out;
                let mut gb = vec![0.0f64; c_out];
                for batch in 0..n_batch {
                    for (oc, slot) in gb.iter_mut().enumerate() {
                        let base = (batch * c_out + oc) * spatial;
                        *slot += go[base..base + spatial].iter().sum::<f64>();
                    }
                }
                gb_buf.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gb, x.dtype, OP)?)?;
            }
        }

        Ok((grad_x, grad_w, grad_b))
    }

    // 2. 2D Transposed Convolution Backward (`dx`, `dw`, optional `db`)

    /// Computes 2D transposed convolution backward `(grad_x, grad_w, Option<grad_bias>)` natively
    /// on CUDA via `conv_transpose2d_bwd_input_kernel`, `conv_transpose2d_bwd_weight_kernel`, and
    /// `conv3d_bwd_bias_kernel`.
    pub fn run_conv_transpose2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose2dParams,
    ) -> FireResult<(CudaBuffer, CudaBuffer, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_conv_transpose2d_backward";
        let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda_w13(w, OP, "w")?;

        let x_numel = x.shape.checked_numel()?;
        let w_numel = w.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let elem_bytes = x.dtype.byte_size();
        let xd = x.shape.dims();
        let wd = w.shape.dims();
        let od = out_shape.dims();
        let (n_batch, c_in, h_in, w_in) = (xd[0], xd[1], xd[2], xd[3]);
        let (c_out_g, kh, kw) = (wd[1], wd[2], wd[3]);
        let (c_out, h_out, w_out) = (od[1], od[2], od[3]);

        let mut grad_x = self
            .pool
            .alloc_zeroed(checked_elem_bytes(x_numel, elem_bytes, OP, "grad_x")?)?;
        let mut grad_w = self
            .pool
            .alloc_zeroed(checked_elem_bytes(w_numel, elem_bytes, OP, "grad_w")?)?;
        let mut grad_b = if has_bias {
            Some(
                self.pool
                    .alloc_zeroed(checked_elem_bytes(c_out, elem_bytes, OP, "grad_b")?)?,
            )
        } else {
            None
        };

        if go_numel > 0 && x_numel > 0 && w_numel > 0 {
            let mut go_ptr = go_buf.device_ptr();
            let mut x_ptr = x_buf.device_ptr();
            let mut w_ptr = w_buf.device_ptr();
            let mut gx_ptr = grad_x.device_ptr();
            let mut gw_ptr = grad_w.device_ptr();
            let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
            let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
            let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
            let mut n_u32 = checked_u32(n_batch, OP, "N")?;
            let mut cin_u32 = checked_u32(c_in, OP, "C_in")?;
            let mut hin_u32 = checked_u32(h_in, OP, "H_in")?;
            let mut win_u32 = checked_u32(w_in, OP, "W_in")?;
            let mut cout_u32 = checked_u32(c_out, OP, "C_out")?;
            let mut kh_u32 = checked_u32(kh, OP, "Kh")?;
            let mut kw_u32 = checked_u32(kw, OP, "Kw")?;
            let mut hout_u32 = checked_u32(h_out, OP, "H_out")?;
            let mut wout_u32 = checked_u32(w_out, OP, "W_out")?;
            let mut sh_u32 = checked_u32(params.stride[0], OP, "sh")?;
            let mut sw_u32 = checked_u32(params.stride[1], OP, "sw")?;
            let mut ph_u32 = checked_u32(params.padding[0], OP, "ph")?;
            let mut pw_u32 = checked_u32(params.padding[1], OP, "pw")?;
            let mut dh_u32 = checked_u32(params.dilation[0], OP, "dh")?;
            let mut dw_u32 = checked_u32(params.dilation[1], OP, "dw")?;
            let mut groups_u32 = checked_u32(params.groups, OP, "groups")?;

            let mut args_dx = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut w_ptr),
                arg_ptr(&mut gx_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut w_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut hin_u32),
                arg_ptr(&mut win_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut kh_u32),
                arg_ptr(&mut kw_u32),
                arg_ptr(&mut hout_u32),
                arg_ptr(&mut wout_u32),
                arg_ptr(&mut sh_u32),
                arg_ptr(&mut sw_u32),
                arg_ptr(&mut ph_u32),
                arg_ptr(&mut pw_u32),
                arg_ptr(&mut dh_u32),
                arg_ptr(&mut dw_u32),
                arg_ptr(&mut groups_u32),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated capacities; `args_dx`
            // matches `conv_transpose2d_bwd_input_kernel`.
            unsafe {
                self.launch_cached_kernel(
                    "conv_transpose2d_bwd_input_kernel",
                    CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
                    &[],
                    grid_1d(x_numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args_dx,
                )?;
            }

            let mut args_dw = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut x_ptr),
                arg_ptr(&mut gw_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut x_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut hin_u32),
                arg_ptr(&mut win_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut kh_u32),
                arg_ptr(&mut kw_u32),
                arg_ptr(&mut hout_u32),
                arg_ptr(&mut wout_u32),
                arg_ptr(&mut sh_u32),
                arg_ptr(&mut sw_u32),
                arg_ptr(&mut ph_u32),
                arg_ptr(&mut pw_u32),
                arg_ptr(&mut dh_u32),
                arg_ptr(&mut dw_u32),
                arg_ptr(&mut groups_u32),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated capacities; `args_dw`
            // matches `conv_transpose2d_bwd_weight_kernel`.
            unsafe {
                self.launch_cached_kernel(
                    "conv_transpose2d_bwd_weight_kernel",
                    CUDA_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
                    &[],
                    grid_1d(w_numel, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args_dw,
                )?;
            }
        }

        if let Some(ref mut gb_buf) = grad_b {
            if go_numel > 0 && c_out > 0 {
                let mut go_ptr = go_buf.device_ptr();
                let mut gb_ptr = gb_buf.device_ptr();
                let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
                let mut n_u32 = checked_u32(n_batch, OP, "N")?;
                let mut cout_u32 = checked_u32(c_out, OP, "C_out")?;
                let mut spatial_u64 = checked_u64(h_out * w_out, OP, "spatial_out")?;
                let mut args_db = [
                    arg_ptr(&mut go_ptr),
                    arg_ptr(&mut gb_ptr),
                    arg_ptr(&mut go_off),
                    arg_ptr(&mut n_u32),
                    arg_ptr(&mut cout_u32),
                    arg_ptr(&mut spatial_u64),
                    arg_ptr(&mut dtype_code),
                ];
                // SAFETY: All buffers belong to `self.pool` with validated capacities; `args_db`
                // matches `conv3d_bwd_bias_kernel`.
                unsafe {
                    self.launch_cached_kernel(
                        "conv3d_bwd_bias_kernel",
                        CUDA_WAVE13_CONV3D_BWD_BIAS_SRC,
                        &[],
                        grid_1d(c_out, OP)?,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args_db,
                    )?;
                }
            }
        }

        if is_mock_cuda(self) && go_numel > 0 {
            let go = read_contiguous_f64_from_cuda(go_buf.as_buf(), go_off_sz, go_numel, x.dtype)?;
            let hw_out = h_out * w_out;
            if let Some(ref mut gb_buf) = grad_b {
                let mut gb = vec![0.0f64; c_out];
                for batch in 0..n_batch {
                    for (oc, slot) in gb.iter_mut().enumerate() {
                        let base = (batch * c_out + oc) * hw_out;
                        *slot += go[base..base + hw_out].iter().sum::<f64>();
                    }
                }
                gb_buf.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gb, x.dtype, OP)?)?;
            }
            if x_numel > 0 && w_numel > 0 {
                let xd_v =
                    read_contiguous_f64_from_cuda(x_buf.as_buf(), x_off_sz, x_numel, x.dtype)?;
                let wd_v =
                    read_contiguous_f64_from_cuda(w_buf.as_buf(), w_off_sz, w_numel, w.dtype)?;
                let c_in_g = c_in / params.groups;
                let hw_in = h_in * w_in;
                let k_hw = kh * kw;
                let mut gx = vec![0.0f64; x_numel];
                let mut gw = vec![0.0f64; w_numel];
                for batch in 0..n_batch {
                    let x_n = batch * c_in * hw_in;
                    let o_n = batch * c_out * hw_out;
                    for g in 0..params.groups {
                        for icl in 0..c_in_g {
                            let ic = g * c_in_g + icl;
                            let x_c = x_n + ic * hw_in;
                            let w_ic = ic * c_out_g * k_hw;
                            for ih in 0..h_in {
                                for iw in 0..w_in {
                                    let xi = x_c + ih * w_in + iw;
                                    let xv = xd_v[xi];
                                    let mut gxv = 0.0f64;
                                    for ocl in 0..c_out_g {
                                        let oc = g * c_out_g + ocl;
                                        let o_c = o_n + oc * hw_out;
                                        let w_c = w_ic + ocl * k_hw;
                                        for tkh in 0..kh {
                                            let oh = (ih * params.stride[0]
                                                + tkh * params.dilation[0])
                                                as isize
                                                - params.padding[0] as isize;
                                            if oh < 0 || oh >= h_out as isize {
                                                continue;
                                            }
                                            let o_h = o_c + (oh as usize) * w_out;
                                            let w_h = w_c + tkh * kw;
                                            for tkw in 0..kw {
                                                let ow = (iw * params.stride[1]
                                                    + tkw * params.dilation[1])
                                                    as isize
                                                    - params.padding[1] as isize;
                                                if ow >= 0 && ow < w_out as isize {
                                                    let gv = go[o_h + ow as usize];
                                                    let wi = w_h + tkw;
                                                    gxv += gv * wd_v[wi];
                                                    gw[wi] += gv * xv;
                                                }
                                            }
                                        }
                                    }
                                    gx[xi] = gxv;
                                }
                            }
                        }
                    }
                }
                grad_x.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gx, x.dtype, OP)?)?;
                grad_w.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gw, w.dtype, OP)?)?;
            }
        }

        Ok((grad_x, grad_w, grad_b))
    }

    // 3. 2D Unfold (`im2col`) & Fold (`col2im`)

    /// Executes 2D `F.unfold` / `im2col` natively on CUDA via `im2col_unfold2d_kernel`.
    pub fn run_im2col_unfold2d(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_im2col_unfold2d";
        let (out_shape, h_out, w_out) =
            validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let dims = x.shape.dims();
        let (n_batch, ch, h_in, w_in) = if x.shape.rank() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (1, dims[0], dims[1], dims[2])
        };

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u32 = checked_u32(n_batch, OP, "N")?;
        let mut c_u32 = checked_u32(ch, OP, "C")?;
        let mut h_u32 = checked_u32(h_in, OP, "H")?;
        let mut w_u32 = checked_u32(w_in, OP, "W")?;
        let mut kh_u32 = checked_u32(kernel_size[0], OP, "kH")?;
        let mut kw_u32 = checked_u32(kernel_size[1], OP, "kW")?;
        let mut ho_u32 = checked_u32(h_out, OP, "H_out")?;
        let mut wo_u32 = checked_u32(w_out, OP, "W_out")?;
        let mut sh_u32 = checked_u32(stride[0], OP, "sH")?;
        let mut sw_u32 = checked_u32(stride[1], OP, "sW")?;
        let mut ph_u32 = checked_u32(padding[0], OP, "pH")?;
        let mut pw_u32 = checked_u32(padding[1], OP, "pW")?;
        let mut dh_u32 = checked_u32(dilation[0], OP, "dH")?;
        let mut dw_u32 = checked_u32(dilation[1], OP, "dW")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_u32),
            arg_ptr(&mut h_u32),
            arg_ptr(&mut w_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
            arg_ptr(&mut ho_u32),
            arg_ptr(&mut wo_u32),
            arg_ptr(&mut sh_u32),
            arg_ptr(&mut sw_u32),
            arg_ptr(&mut ph_u32),
            arg_ptr(&mut pw_u32),
            arg_ptr(&mut dh_u32),
            arg_ptr(&mut dw_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `im2col_unfold2d_kernel` in `CUDA_WAVE13_IM2COL_UNFOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "im2col_unfold2d_kernel",
                CUDA_WAVE13_IM2COL_UNFOLD2D_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let x_numel = x.shape.checked_numel()?;
            let xd_v = read_contiguous_f64_from_cuda(x_buf.as_buf(), x_off_sz, x_numel, x.dtype)?;
            let [kh, kw] = kernel_size;
            let l = h_out * w_out;
            let col_ch = ch * kh * kw;
            let hw = h_in * w_in;
            let mut vals = vec![0.0f64; out_numel];
            for batch in 0..n_batch {
                let x_n = batch * ch * hw;
                let o_n = batch * col_ch * l;
                for c in 0..ch {
                    let x_c = x_n + c * hw;
                    for tkh in 0..kh {
                        for tkw in 0..kw {
                            let row = o_n + ((c * kh + tkh) * kw + tkw) * l;
                            for oh in 0..h_out {
                                let ih = (oh * stride[0] + tkh * dilation[0]) as isize
                                    - padding[0] as isize;
                                if ih < 0 || ih >= h_in as isize {
                                    continue;
                                }
                                let x_row = x_c + (ih as usize) * w_in;
                                let o_row = row + oh * w_out;
                                for ow in 0..w_out {
                                    let iw = (ow * stride[1] + tkw * dilation[1]) as isize
                                        - padding[1] as isize;
                                    if iw >= 0 && iw < w_in as isize {
                                        vals[o_row + ow] = xd_v[x_row + iw as usize];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out.write_from_host_bytes(&f64_vec_to_dtype_bytes(&vals, x.dtype, OP)?)?;
        }

        Ok((out_shape, out))
    }

    /// Executes 2D `F.fold` / `col2im` natively on CUDA via race-free `col2im_fold2d_kernel`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_col2im_fold2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_col2im_fold2d";
        let (out_shape, h_col, w_col) =
            validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w13(x, OP, "x")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, x.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_zeroed(out_bytes)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let (n_batch, ch) = if out_shape.rank() == 4 {
            (out_shape.dims()[0], out_shape.dims()[1])
        } else {
            (1, out_shape.dims()[0])
        };

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut n_u32 = checked_u32(n_batch, OP, "N")?;
        let mut c_u32 = checked_u32(ch, OP, "C")?;
        let mut h_u32 = checked_u32(output_size[0], OP, "H")?;
        let mut w_u32 = checked_u32(output_size[1], OP, "W")?;
        let mut kh_u32 = checked_u32(kernel_size[0], OP, "kH")?;
        let mut kw_u32 = checked_u32(kernel_size[1], OP, "kW")?;
        let mut hc_u32 = checked_u32(h_col, OP, "H_col")?;
        let mut wc_u32 = checked_u32(w_col, OP, "W_col")?;
        let mut sh_u32 = checked_u32(stride[0], OP, "sH")?;
        let mut sw_u32 = checked_u32(stride[1], OP, "sW")?;
        let mut ph_u32 = checked_u32(padding[0], OP, "pH")?;
        let mut pw_u32 = checked_u32(padding[1], OP, "pW")?;
        let mut dh_u32 = checked_u32(dilation[0], OP, "dH")?;
        let mut dw_u32 = checked_u32(dilation[1], OP, "dW")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_u32),
            arg_ptr(&mut h_u32),
            arg_ptr(&mut w_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
            arg_ptr(&mut hc_u32),
            arg_ptr(&mut wc_u32),
            arg_ptr(&mut sh_u32),
            arg_ptr(&mut sw_u32),
            arg_ptr(&mut ph_u32),
            arg_ptr(&mut pw_u32),
            arg_ptr(&mut dh_u32),
            arg_ptr(&mut dw_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `col2im_fold2d_kernel` in `CUDA_WAVE13_COL2IM_FOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "col2im_fold2d_kernel",
                CUDA_WAVE13_COL2IM_FOLD2D_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let x_numel = x.shape.checked_numel()?;
            let xd_v = read_contiguous_f64_from_cuda(x_buf.as_buf(), x_off_sz, x_numel, x.dtype)?;
            let [h, w] = output_size;
            let [kh, kw] = kernel_size;
            let l = h_col * w_col;
            let col_ch = ch * kh * kw;
            let hw = h * w;
            let mut vals = vec![0.0f64; out_numel];
            for batch in 0..n_batch {
                let x_n = batch * col_ch * l;
                let o_n = batch * ch * hw;
                for c in 0..ch {
                    let o_c = o_n + c * hw;
                    for tkh in 0..kh {
                        for tkw in 0..kw {
                            let row = x_n + ((c * kh + tkh) * kw + tkw) * l;
                            for oh in 0..h_col {
                                let ih = (oh * stride[0] + tkh * dilation[0]) as isize
                                    - padding[0] as isize;
                                if ih < 0 || ih >= h as isize {
                                    continue;
                                }
                                let o_row = o_c + (ih as usize) * w;
                                let x_row = row + oh * w_col;
                                for ow in 0..w_col {
                                    let iw = (ow * stride[1] + tkw * dilation[1]) as isize
                                        - padding[1] as isize;
                                    if iw >= 0 && iw < w as isize {
                                        vals[o_row + iw as usize] += xd_v[x_row + ow];
                                    }
                                }
                            }
                        }
                    }
                }
            }
            out.write_from_host_bytes(&f64_vec_to_dtype_bytes(&vals, x.dtype, OP)?)?;
        }

        Ok((out_shape, out))
    }

    // 4. Adaptive Avg Pool 2D Backward & Adaptive Max Pool 2D Backward

    /// Executes `adaptive_avg_pool2d_backward` natively on CUDA via
    /// `adaptive_avg_pool2d_bwd_kernel` (atomic-free gather-by-input-pixel).
    pub fn run_adaptive_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_adaptive_avg_pool2d_backward";
        validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
        let mut dtype_code = cuda_wave13_float_dtype_code(grad_out.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;

        let in_numel = in_shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(in_numel, grad_out.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if in_numel == 0 || go_numel == 0 {
            return Ok(grad_in);
        }

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, h_in, w_in, h_out, w_out) = if in_shape.rank() == 3 {
            (in_d[0], in_d[1], in_d[2], go_d[1], go_d[2])
        } else {
            (in_d[0] * in_d[1], in_d[2], in_d[3], go_d[2], go_d[3])
        };

        let mut go_ptr = go_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut planes_u64 = checked_u64(planes, OP, "planes")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut planes_u64),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `adaptive_avg_pool2d_bwd_kernel` in `CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "adaptive_avg_pool2d_bwd_kernel",
                CUDA_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
                &[],
                grid_1d(in_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_cuda(self) {
            let go = read_contiguous_f64_from_cuda(
                go_buf.as_buf(),
                go_off_sz,
                go_numel,
                grad_out.dtype,
            )?;
            let hw_in = h_in * w_in;
            let hw_out = h_out * w_out;
            let mut gi = vec![0.0f64; in_numel];
            for p in 0..planes {
                let g_p = p * hw_in;
                let o_p = p * hw_out;
                for oh in 0..h_out {
                    let ih0 = adaptive_start(oh, h_in, h_out);
                    let ih1 = adaptive_end(oh, h_in, h_out);
                    for ow in 0..w_out {
                        let iw0 = adaptive_start(ow, w_in, w_out);
                        let iw1 = adaptive_end(ow, w_in, w_out);
                        let denom = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                        let delta = go[o_p + oh * w_out + ow] / denom;
                        for ih in ih0..ih1 {
                            let row = g_p + ih * w_in;
                            for iw in iw0..iw1 {
                                gi[row + iw] += delta;
                            }
                        }
                    }
                }
            }
            grad_in.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gi, grad_out.dtype, OP)?)?;
        }

        Ok(grad_in)
    }

    /// Executes `adaptive_max_pool2d_backward` natively on CUDA via atomic-free
    /// `adaptive_max_pool2d_bwd_kernel` with bounds-checked `I32` index validation.
    pub fn run_adaptive_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_adaptive_max_pool2d_backward";
        validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
        let mut dtype_code = cuda_wave13_float_dtype_code(grad_out.dtype)?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w13(grad_out, OP, "grad_out")?;
        let (idx_buf, idx_off_sz) = self.ensure_contiguous_cuda_w13(indices, OP, "indices")?;

        let in_numel = in_shape.checked_numel()?;
        let total_out = grad_out.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(in_numel, grad_out.dtype.byte_size(), OP, "grad_in")?;
        let mut grad_in = self.pool.alloc_zeroed(out_bytes)?;
        if in_numel == 0 || total_out == 0 {
            return Ok(grad_in);
        }

        let in_d = in_shape.dims();
        let go_d = grad_out.shape.dims();
        let (planes, h_in, w_in, h_out, w_out) = if in_shape.rank() == 3 {
            (in_d[0], in_d[1], in_d[2], go_d[1], go_d[2])
        } else {
            (in_d[0] * in_d[1], in_d[2], in_d[3], go_d[2], go_d[3])
        };
        let in_plane = h_in * w_in;
        let out_plane = h_out * w_out;
        let oob_flag = self.pool.alloc_zeroed(4)?;

        let mut go_ptr = go_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut gi_ptr = grad_in.device_ptr();
        let mut oob_ptr = oob_flag.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_off")?;
        let mut planes_u64 = checked_u64(planes, OP, "planes")?;
        let mut in_plane_u64 = checked_u64(in_plane, OP, "in_plane")?;
        let mut out_plane_u64 = checked_u64(out_plane, OP, "out_plane")?;
        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut oob_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut planes_u64),
            arg_ptr(&mut in_plane_u64),
            arg_ptr(&mut out_plane_u64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated capacities; `args` matches
        // `adaptive_max_pool2d_bwd_kernel` in `CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "adaptive_max_pool2d_bwd_kernel",
                CUDA_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
                &[],
                grid_1d(in_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        self.check_oob_flag_w13(&oob_flag, OP, in_plane)?;

        if is_mock_cuda(self) {
            let go = read_contiguous_f64_from_cuda(
                go_buf.as_buf(),
                go_off_sz,
                total_out,
                grad_out.dtype,
            )?;
            let idx_bytes = idx_buf.as_buf().read_to_host_bytes()?;
            let mut gi = vec![0.0f64; in_numel];
            for (pos, &gv) in go.iter().enumerate().take(total_out) {
                let plane = pos / out_plane;
                let idx = read_i32_at(&idx_bytes, idx_off_sz + pos)?;
                if idx < 0 || (idx as usize) >= in_plane {
                    return Err(FireError::OutOfBounds(format!(
                        "{OP}: index {idx} out of bounds for spatial plane {in_plane}"
                    )));
                }
                gi[plane * in_plane + idx as usize] += gv;
            }
            grad_in.write_from_host_bytes(&f64_vec_to_dtype_bytes(&gi, grad_out.dtype, OP)?)?;
        }

        Ok(grad_in)
    }
}
