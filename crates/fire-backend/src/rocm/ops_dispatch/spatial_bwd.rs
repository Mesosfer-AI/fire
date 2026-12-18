//! ROCm runtime dispatch and mock simulator for spatial backward and sliding-window ops:
//! Conv3d backward, ConvTranspose2d backward, im2col/unfold2d, col2im/fold2d, and
//! adaptive 2D avg/max pooling backwards.

use std::ffi::c_void;

use fire_types::{DType, FireError, FireResult, Shape};

use super::{
    checked_bytes, checked_grid_1d, checked_u32, checked_u64, ensure_contiguous_rocm_w13,
    is_mock_rocm, read_device_err_flag as read_err_flag_u32, BLOCK_1D,
};
use crate::cpu::spatial_ext::{
    validate_adaptive_max_pool2d_backward, validate_adaptive_pool2d_backward,
    validate_conv3d_backward, validate_conv_transpose2d_backward, validate_fold_col2im,
    validate_unfold_im2col, Conv3dParams, ConvTranspose2dParams,
};
use crate::cpu::{read_f64_at, write_f64_at};
use crate::rocm::driver::HipDevicePtr;
use crate::rocm::kernels_spatial_bwd::{
    wave13_float_dtype_code, HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
    HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC, HIP_WAVE13_COL2IM_FOLD2D_SRC,
    HIP_WAVE13_CONV3D_BWD_BIAS_SRC, HIP_WAVE13_CONV3D_BWD_INPUT_SRC,
    HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC, HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC, HIP_WAVE13_IM2COL_UNFOLD2D_SRC,
};
use crate::rocm::pool::RocmBuffer;
use crate::rocm::RocmContext;
use crate::TensorView;

mod mock_spatial {
    use super::*;

    #[inline]
    fn adapt_start(idx: usize, in_sz: usize, out_sz: usize) -> usize {
        (idx * in_sz) / out_sz
    }

    #[inline]
    fn adapt_end(idx: usize, in_sz: usize, out_sz: usize) -> usize {
        ((idx + 1) * in_sz).div_ceil(out_sz)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_conv3d_backward(
        go_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        w_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        gw_buf: &RocmBuffer,
        gb_buf: Option<&RocmBuffer>,
        go_off: usize,
        x_off: usize,
        w_off: usize,
        x_dims: &[usize],
        w_dims: &[usize],
        o_dims: &[usize],
        params: Conv3dParams,
        dtype: DType,
    ) -> FireResult<()> {
        let (batch, c_in, d_in, h_in, w_in) =
            (x_dims[0], x_dims[1], x_dims[2], x_dims[3], x_dims[4]);
        let (c_out, c_in_g, k_d, k_h, k_w) =
            (w_dims[0], w_dims[1], w_dims[2], w_dims[3], w_dims[4]);
        let (d_out, h_out, w_out) = (o_dims[2], o_dims[3], o_dims[4]);
        let c_out_g = c_out / params.groups;

        let go_b = go_buf.read_to_host_bytes()?;
        let x_b = x_buf.read_to_host_bytes()?;
        let w_b = w_buf.read_to_host_bytes()?;

        let mut gx_b = vec![0u8; gx_buf.len()];
        let mut gw_b = vec![0u8; gw_buf.len()];

        let hw_in = h_in * w_in;
        let dhw_in = d_in * hw_in;
        let hw_out = h_out * w_out;
        let dhw_out = d_out * hw_out;
        let k_hw = k_h * k_w;
        let k_dhw = k_d * k_hw;

        // grad_x
        for n in 0..batch {
            for ic in 0..c_in {
                let g = ic / c_in_g;
                let icl = ic - g * c_in_g;
                for id in 0..d_in {
                    for ih in 0..h_in {
                        for iw in 0..w_in {
                            let mut acc = 0.0f64;
                            for ocl in 0..c_out_g {
                                let oc = g * c_out_g + ocl;
                                let go_base = go_off + (n * c_out + oc) * dhw_out;
                                let w_base = w_off + (oc * c_in_g + icl) * k_dhw;
                                for tkd in 0..k_d {
                                    let num_d = id as isize + params.padding[0] as isize
                                        - (tkd * params.dilation[0]) as isize;
                                    if num_d < 0
                                        || !(num_d as usize).is_multiple_of(params.stride[0])
                                    {
                                        continue;
                                    }
                                    let od = (num_d as usize) / params.stride[0];
                                    if od >= d_out {
                                        continue;
                                    }
                                    for tkh in 0..k_h {
                                        let num_h = ih as isize + params.padding[1] as isize
                                            - (tkh * params.dilation[1]) as isize;
                                        if num_h < 0
                                            || !(num_h as usize).is_multiple_of(params.stride[1])
                                        {
                                            continue;
                                        }
                                        let oh = (num_h as usize) / params.stride[1];
                                        if oh >= h_out {
                                            continue;
                                        }
                                        for tkw in 0..k_w {
                                            let num_w = iw as isize + params.padding[2] as isize
                                                - (tkw * params.dilation[2]) as isize;
                                            if num_w < 0
                                                || !(num_w as usize)
                                                    .is_multiple_of(params.stride[2])
                                            {
                                                continue;
                                            }
                                            let ow = (num_w as usize) / params.stride[2];
                                            if ow >= w_out {
                                                continue;
                                            }
                                            let gv = read_f64_at(
                                                &go_b,
                                                dtype,
                                                go_base + od * hw_out + oh * w_out + ow,
                                            )?;
                                            let wv = read_f64_at(
                                                &w_b,
                                                dtype,
                                                w_base + tkd * k_hw + tkh * k_w + tkw,
                                            )?;
                                            acc += gv * wv;
                                        }
                                    }
                                }
                            }
                            let dst = (n * c_in + ic) * dhw_in + id * hw_in + ih * w_in + iw;
                            write_f64_at(&mut gx_b, dtype, dst, acc)?;
                        }
                    }
                }
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)?;

        // grad_w
        for oc in 0..c_out {
            let g = oc / c_out_g;
            for icl in 0..c_in_g {
                let ic = g * c_in_g + icl;
                for tkd in 0..k_d {
                    for tkh in 0..k_h {
                        for tkw in 0..k_w {
                            let mut acc = 0.0f64;
                            for n in 0..batch {
                                let go_base = go_off + (n * c_out + oc) * dhw_out;
                                let x_base = x_off + (n * c_in + ic) * dhw_in;
                                for od in 0..d_out {
                                    let id = (od * params.stride[0] + tkd * params.dilation[0])
                                        as isize
                                        - params.padding[0] as isize;
                                    if id < 0 || (id as usize) >= d_in {
                                        continue;
                                    }
                                    for oh in 0..h_out {
                                        let ih = (oh * params.stride[1] + tkh * params.dilation[1])
                                            as isize
                                            - params.padding[1] as isize;
                                        if ih < 0 || (ih as usize) >= h_in {
                                            continue;
                                        }
                                        for ow in 0..w_out {
                                            let iw = (ow * params.stride[2]
                                                + tkw * params.dilation[2])
                                                as isize
                                                - params.padding[2] as isize;
                                            if iw < 0 || (iw as usize) >= w_in {
                                                continue;
                                            }
                                            let gv = read_f64_at(
                                                &go_b,
                                                dtype,
                                                go_base + od * hw_out + oh * w_out + ow,
                                            )?;
                                            let xv = read_f64_at(
                                                &x_b,
                                                dtype,
                                                x_base
                                                    + (id as usize) * hw_in
                                                    + (ih as usize) * w_in
                                                    + (iw as usize),
                                            )?;
                                            acc += gv * xv;
                                        }
                                    }
                                }
                            }
                            let dst = (oc * c_in_g + icl) * k_dhw + tkd * k_hw + tkh * k_w + tkw;
                            write_f64_at(&mut gw_b, dtype, dst, acc)?;
                        }
                    }
                }
            }
        }
        gw_buf.write_from_host_bytes(&gw_b)?;

        if let Some(gb) = gb_buf {
            let mut gb_b = vec![0u8; gb.len()];
            for oc in 0..c_out {
                let mut acc = 0.0f64;
                for n in 0..batch {
                    let base = go_off + (n * c_out + oc) * dhw_out;
                    for s in 0..dhw_out {
                        acc += read_f64_at(&go_b, dtype, base + s)?;
                    }
                }
                write_f64_at(&mut gb_b, dtype, oc, acc)?;
            }
            gb.write_from_host_bytes(&gb_b)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_conv_transpose2d_backward(
        go_buf: &RocmBuffer,
        x_buf: &RocmBuffer,
        w_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        gw_buf: &RocmBuffer,
        gb_buf: Option<&RocmBuffer>,
        go_off: usize,
        x_off: usize,
        w_off: usize,
        x_dims: &[usize],
        w_dims: &[usize],
        o_dims: &[usize],
        params: ConvTranspose2dParams,
        dtype: DType,
    ) -> FireResult<()> {
        let (batch, c_in, h_in, w_in) = (x_dims[0], x_dims[1], x_dims[2], x_dims[3]);
        let (c_out_g, k_h, k_w) = (w_dims[1], w_dims[2], w_dims[3]);
        let (c_out, h_out, w_out) = (o_dims[1], o_dims[2], o_dims[3]);
        let c_in_g = c_in / params.groups;

        let go_b = go_buf.read_to_host_bytes()?;
        let x_b = x_buf.read_to_host_bytes()?;
        let w_b = w_buf.read_to_host_bytes()?;

        let mut gx_b = vec![0u8; gx_buf.len()];
        let mut gw_b = vec![0u8; gw_buf.len()];
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;
        let k_hw = k_h * k_w;

        // grad_x
        for n in 0..batch {
            for ic in 0..c_in {
                let g = ic / c_in_g;
                for ih in 0..h_in {
                    for iw in 0..w_in {
                        let mut acc = 0.0f64;
                        for ocl in 0..c_out_g {
                            let oc = g * c_out_g + ocl;
                            let go_base = go_off + (n * c_out + oc) * hw_out;
                            let w_base = w_off + (ic * c_out_g + ocl) * k_hw;
                            for tkh in 0..k_h {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || (oh as usize) >= h_out {
                                    continue;
                                }
                                for tkw in 0..k_w {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow < 0 || (ow as usize) >= w_out {
                                        continue;
                                    }
                                    let gv = read_f64_at(
                                        &go_b,
                                        dtype,
                                        go_base + (oh as usize) * w_out + (ow as usize),
                                    )?;
                                    let wv = read_f64_at(&w_b, dtype, w_base + tkh * k_w + tkw)?;
                                    acc += gv * wv;
                                }
                            }
                        }
                        let dst = (n * c_in + ic) * hw_in + ih * w_in + iw;
                        write_f64_at(&mut gx_b, dtype, dst, acc)?;
                    }
                }
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)?;

        // grad_w
        for ic in 0..c_in {
            let g = ic / c_in_g;
            for ocl in 0..c_out_g {
                let oc = g * c_out_g + ocl;
                for tkh in 0..k_h {
                    for tkw in 0..k_w {
                        let mut acc = 0.0f64;
                        for n in 0..batch {
                            let x_base = x_off + (n * c_in + ic) * hw_in;
                            let go_base = go_off + (n * c_out + oc) * hw_out;
                            for ih in 0..h_in {
                                let oh = (ih * params.stride[0] + tkh * params.dilation[0])
                                    as isize
                                    - params.padding[0] as isize;
                                if oh < 0 || (oh as usize) >= h_out {
                                    continue;
                                }
                                for iw in 0..w_in {
                                    let ow = (iw * params.stride[1] + tkw * params.dilation[1])
                                        as isize
                                        - params.padding[1] as isize;
                                    if ow < 0 || (ow as usize) >= w_out {
                                        continue;
                                    }
                                    let xv = read_f64_at(&x_b, dtype, x_base + ih * w_in + iw)?;
                                    let gv = read_f64_at(
                                        &go_b,
                                        dtype,
                                        go_base + (oh as usize) * w_out + (ow as usize),
                                    )?;
                                    acc += xv * gv;
                                }
                            }
                        }
                        let dst = (ic * c_out_g + ocl) * k_hw + tkh * k_w + tkw;
                        write_f64_at(&mut gw_b, dtype, dst, acc)?;
                    }
                }
            }
        }
        gw_buf.write_from_host_bytes(&gw_b)?;

        if let Some(gb) = gb_buf {
            let mut gb_b = vec![0u8; gb.len()];
            for oc in 0..c_out {
                let mut acc = 0.0f64;
                for n in 0..batch {
                    let base = go_off + (n * c_out + oc) * hw_out;
                    for s in 0..hw_out {
                        acc += read_f64_at(&go_b, dtype, base + s)?;
                    }
                }
                write_f64_at(&mut gb_b, dtype, oc, acc)?;
            }
            gb.write_from_host_bytes(&gb_b)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_im2col_unfold2d(
        x_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        x_off: usize,
        batch: usize,
        channels: usize,
        h_in: usize,
        w_in: usize,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
        h_out: usize,
        w_out: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let x_b = x_buf.read_to_host_bytes()?;
        let mut out_b = vec![0u8; out_buf.len()];
        let [k_h, k_w] = kernel_size;
        let col_ch = channels * k_h * k_w;
        let l_len = h_out * w_out;
        let hw_in = h_in * w_in;

        for n in 0..batch {
            for ch in 0..channels {
                for tkh in 0..k_h {
                    for tkw in 0..k_w {
                        let row = (ch * k_h + tkh) * k_w + tkw;
                        for oh in 0..h_out {
                            let ih =
                                (oh * stride[0] + tkh * dilation[0]) as isize - padding[0] as isize;
                            for ow in 0..w_out {
                                let iw = (ow * stride[1] + tkw * dilation[1]) as isize
                                    - padding[1] as isize;
                                let val = if ih >= 0
                                    && (ih as usize) < h_in
                                    && iw >= 0
                                    && (iw as usize) < w_in
                                {
                                    let src = x_off
                                        + (n * channels + ch) * hw_in
                                        + (ih as usize) * w_in
                                        + (iw as usize);
                                    read_f64_at(&x_b, dtype, src)?
                                } else {
                                    0.0
                                };
                                let dst = (n * col_ch + row) * l_len + oh * w_out + ow;
                                write_f64_at(&mut out_b, dtype, dst, val)?;
                            }
                        }
                    }
                }
            }
        }
        out_buf.write_from_host_bytes(&out_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_col2im_fold2d(
        col_buf: &RocmBuffer,
        out_buf: &RocmBuffer,
        col_off: usize,
        batch: usize,
        channels: usize,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
        h_blocks: usize,
        w_blocks: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let col_b = col_buf.read_to_host_bytes()?;
        let mut out_b = vec![0u8; out_buf.len()];
        let [h_img, w_img] = output_size;
        let [k_h, k_w] = kernel_size;
        let col_ch = channels * k_h * k_w;
        let l_len = h_blocks * w_blocks;
        let hw_img = h_img * w_img;

        for n in 0..batch {
            let col_n = col_off + n * col_ch * l_len;
            for ch in 0..channels {
                for ih in 0..h_img {
                    for iw in 0..w_img {
                        let mut acc = 0.0f64;
                        for tkh in 0..k_h {
                            let num_h =
                                ih as isize + padding[0] as isize - (tkh * dilation[0]) as isize;
                            if num_h < 0 || !(num_h as usize).is_multiple_of(stride[0]) {
                                continue;
                            }
                            let oh = (num_h as usize) / stride[0];
                            if oh >= h_blocks {
                                continue;
                            }
                            for tkw in 0..k_w {
                                let num_w = iw as isize + padding[1] as isize
                                    - (tkw * dilation[1]) as isize;
                                if num_w < 0 || !(num_w as usize).is_multiple_of(stride[1]) {
                                    continue;
                                }
                                let ow = (num_w as usize) / stride[1];
                                if ow >= w_blocks {
                                    continue;
                                }
                                let row = ((ch * k_h + tkh) * k_w + tkw) * l_len;
                                let pos = oh * w_blocks + ow;
                                acc += read_f64_at(&col_b, dtype, col_n + row + pos)?;
                            }
                        }
                        let dst = (n * channels + ch) * hw_img + ih * w_img + iw;
                        write_f64_at(&mut out_b, dtype, dst, acc)?;
                    }
                }
            }
        }
        out_buf.write_from_host_bytes(&out_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_adaptive_avg_pool2d_backward(
        go_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        go_off: usize,
        planes: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let go_b = go_buf.read_to_host_bytes()?;
        let mut gx_b = vec![0u8; gx_buf.len()];
        let hw_in = h_in * w_in;
        let hw_out = h_out * w_out;

        for p in 0..planes {
            let go_p = go_off + p * hw_out;
            let mut acc_plane = vec![0.0f64; hw_in];
            for oh in 0..h_out {
                let ih0 = adapt_start(oh, h_in, h_out);
                let ih1 = adapt_end(oh, h_in, h_out);
                for ow in 0..w_out {
                    let iw0 = adapt_start(ow, w_in, w_out);
                    let iw1 = adapt_end(ow, w_in, w_out);
                    let area = ((ih1 - ih0) * (iw1 - iw0)) as f64;
                    let gv = read_f64_at(&go_b, dtype, go_p + oh * w_out + ow)? / area;
                    for ih in ih0..ih1 {
                        for iw in iw0..iw1 {
                            acc_plane[ih * w_in + iw] += gv;
                        }
                    }
                }
            }
            for (k, &v) in acc_plane.iter().enumerate() {
                write_f64_at(&mut gx_b, dtype, p * hw_in + k, v)?;
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn sim_adaptive_max_pool2d_backward(
        go_buf: &RocmBuffer,
        idx_buf: &RocmBuffer,
        gx_buf: &RocmBuffer,
        go_off: usize,
        idx_off: usize,
        planes: usize,
        out_plane: usize,
        in_plane: usize,
        dtype: DType,
    ) -> FireResult<()> {
        let go_b = go_buf.read_to_host_bytes()?;
        let idx_b = idx_buf.read_to_host_bytes()?;
        let mut gx_b = vec![0u8; gx_buf.len()];

        for p in 0..planes {
            let mut acc_plane = vec![0.0f64; in_plane];
            for o in 0..out_plane {
                let pos = p * out_plane + o;
                let byte_pos = (idx_off + pos).checked_mul(4).ok_or_else(|| {
                    FireError::OutOfBounds(
                        "adaptive_max_pool2d_backward: index byte offset overflow".into(),
                    )
                })?;
                let sl = idx_b.get(byte_pos..byte_pos + 4).ok_or_else(|| {
                    FireError::OutOfBounds(
                        "adaptive_max_pool2d_backward: index buffer out of bounds".into(),
                    )
                })?;
                let raw_idx = i32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]]);
                if raw_idx < 0 || (raw_idx as usize) >= in_plane {
                    return Err(FireError::OutOfBounds(format!(
                        "adaptive_max_pool2d_backward: index {raw_idx} out of bounds for spatial plane {in_plane}"
                    )));
                }
                let gv = read_f64_at(&go_b, dtype, go_off + pos)?;
                acc_plane[raw_idx as usize] += gv;
            }
            for (k, &v) in acc_plane.iter().enumerate() {
                write_f64_at(&mut gx_b, dtype, p * in_plane + k, v)?;
            }
        }
        gx_buf.write_from_host_bytes(&gx_b)
    }
}

impl RocmContext {
    // 1. Conv3d Backward (`conv3d_bwd_{input,weight,bias}_kernel`)

    /// Launches native HIPRTC 3D convolution backward (`grad_x`, `grad_w`, `Option<grad_bias>`).
    pub fn run_conv3d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: Conv3dParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_conv3d_backward";
        let out_shape = validate_conv3d_backward(&grad_out, &x, &w, params)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm_w13(self, &w, OP, "w")?;

        let x_dims = x.shape.dims();
        let w_dims = w.shape.dims();
        let o_dims = out_shape.dims();
        let c_out = o_dims[1];

        let gx_numel = x.shape.checked_numel()?;
        let gw_numel = w.shape.checked_numel()?;
        let es = x.dtype.byte_size();
        let gx = self.alloc_zeroed(checked_bytes(gx_numel, es, OP)?)?;
        let gw = self.alloc_zeroed(checked_bytes(gw_numel, es, OP)?)?;
        let gb = if has_bias {
            Some(self.alloc_zeroed(checked_bytes(c_out, es, OP)?)?)
        } else {
            None
        };

        let mut batch_u = checked_u32(x_dims[0], OP, "batch")?;
        let mut c_in_u = checked_u32(x_dims[1], OP, "c_in")?;
        let mut d_in_u = checked_u32(x_dims[2], OP, "d_in")?;
        let mut h_in_u = checked_u32(x_dims[3], OP, "h_in")?;
        let mut w_in_u = checked_u32(x_dims[4], OP, "w_in")?;
        let mut c_out_u = checked_u32(c_out, OP, "c_out")?;
        let mut k_d_u = checked_u32(w_dims[2], OP, "k_d")?;
        let mut k_h_u = checked_u32(w_dims[3], OP, "k_h")?;
        let mut k_w_u = checked_u32(w_dims[4], OP, "k_w")?;
        let mut d_out_u = checked_u32(o_dims[2], OP, "d_out")?;
        let mut h_out_u = checked_u32(o_dims[3], OP, "h_out")?;
        let mut w_out_u = checked_u32(o_dims[4], OP, "w_out")?;
        let mut st_d_u = checked_u32(params.stride[0], OP, "stride_d")?;
        let mut st_h_u = checked_u32(params.stride[1], OP, "stride_h")?;
        let mut st_w_u = checked_u32(params.stride[2], OP, "stride_w")?;
        let mut pad_d_u = checked_u32(params.padding[0], OP, "pad_d")?;
        let mut pad_h_u = checked_u32(params.padding[1], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(params.padding[2], OP, "pad_w")?;
        let mut dil_d_u = checked_u32(params.dilation[0], OP, "dil_d")?;
        let mut dil_h_u = checked_u32(params.dilation[1], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(params.dilation[2], OP, "dil_w")?;
        let mut grp_u = checked_u32(params.groups, OP, "groups")?;

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut gw_ptr = gw.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;

        if gx_numel > 0 {
            let grid_x = checked_grid_1d(gx_numel, OP)?;
            let mut args: [*mut c_void; 28] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut w_ptr as *mut HipDevicePtr).cast(),
                (&mut gx_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut w_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut d_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_d_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut d_out_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_d_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_d_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_d_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv3d_bwd_input_kernel` in `HIP_WAVE13_CONV3D_BWD_INPUT_SRC`;
            // all buffers belong to `self.pool` and were bounds-verified above.
            unsafe {
                self.launch_cached_kernel(
                    "conv3d_bwd_input_kernel",
                    HIP_WAVE13_CONV3D_BWD_INPUT_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if gw_numel > 0 {
            let grid_w = checked_grid_1d(gw_numel, OP)?;
            let mut args: [*mut c_void; 28] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut gw_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut x_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut d_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_d_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut d_out_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_d_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_d_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_d_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv3d_bwd_weight_kernel` in `HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC`;
            // all buffers belong to `self.pool` and were bounds-verified above.
            unsafe {
                self.launch_cached_kernel(
                    "conv3d_bwd_weight_kernel",
                    HIP_WAVE13_CONV3D_BWD_WEIGHT_SRC,
                    &[],
                    [grid_w, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if let Some(ref gb_buf) = gb {
            if c_out > 0 {
                let mut gb_ptr = gb_buf.device_ptr();
                let mut spatial = checked_u64(
                    o_dims[2]
                        .checked_mul(o_dims[3])
                        .and_then(|v| v.checked_mul(o_dims[4]))
                        .ok_or_else(|| {
                            FireError::InvalidArgument(format!("{OP}: output spatial overflow"))
                        })?,
                    OP,
                    "spatial",
                )?;
                let grid_b = checked_grid_1d(c_out, OP)?;
                let mut args: [*mut c_void; 7] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut gb_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut batch_u as *mut u32).cast(),
                    (&mut c_out_u as *mut u32).cast(),
                    (&mut spatial as *mut u64).cast(),
                    (&mut dtype_code as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `conv3d_bwd_bias_kernel` in `HIP_WAVE13_CONV3D_BWD_BIAS_SRC`.
                unsafe {
                    self.launch_cached_kernel(
                        "conv3d_bwd_bias_kernel",
                        HIP_WAVE13_CONV3D_BWD_BIAS_SRC,
                        &[],
                        [grid_b, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_conv3d_backward(
                go_buf.as_buf(),
                x_buf.as_buf(),
                w_buf.as_buf(),
                &gx,
                &gw,
                gb.as_ref(),
                go_off_sz,
                x_off_sz,
                w_off_sz,
                x_dims,
                w_dims,
                o_dims,
                params,
                x.dtype,
            )?;
        }

        Ok((gx, gw, gb))
    }

    // 2. ConvTranspose2d Backward (`conv_transpose2d_bwd_{input,weight}_kernel`)

    /// Launches native HIPRTC 2D transposed convolution backward (`grad_x`, `grad_w`, `Option<grad_bias>`).
    pub fn run_conv_transpose2d_backward(
        &self,
        grad_out: TensorView<'_>,
        x: TensorView<'_>,
        w: TensorView<'_>,
        has_bias: bool,
        params: ConvTranspose2dParams,
    ) -> FireResult<(RocmBuffer, RocmBuffer, Option<RocmBuffer>)> {
        const OP: &str = "RocmContext::run_conv_transpose2d_backward";
        let out_shape = validate_conv_transpose2d_backward(&grad_out, &x, &w, params)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;
        let (w_buf, w_off_sz) = ensure_contiguous_rocm_w13(self, &w, OP, "w")?;

        let x_dims = x.shape.dims();
        let w_dims = w.shape.dims();
        let o_dims = out_shape.dims();
        let c_out = o_dims[1];

        let gx_numel = x.shape.checked_numel()?;
        let gw_numel = w.shape.checked_numel()?;
        let es = x.dtype.byte_size();
        let gx = self.alloc_zeroed(checked_bytes(gx_numel, es, OP)?)?;
        let gw = self.alloc_zeroed(checked_bytes(gw_numel, es, OP)?)?;
        let gb = if has_bias {
            Some(self.alloc_zeroed(checked_bytes(c_out, es, OP)?)?)
        } else {
            None
        };

        let mut batch_u = checked_u32(x_dims[0], OP, "batch")?;
        let mut c_in_u = checked_u32(x_dims[1], OP, "c_in")?;
        let mut h_in_u = checked_u32(x_dims[2], OP, "h_in")?;
        let mut w_in_u = checked_u32(x_dims[3], OP, "w_in")?;
        let mut c_out_u = checked_u32(c_out, OP, "c_out")?;
        let mut k_h_u = checked_u32(w_dims[2], OP, "k_h")?;
        let mut k_w_u = checked_u32(w_dims[3], OP, "k_w")?;
        let mut h_out_u = checked_u32(o_dims[2], OP, "h_out")?;
        let mut w_out_u = checked_u32(o_dims[3], OP, "w_out")?;
        let mut st_h_u = checked_u32(params.stride[0], OP, "stride_h")?;
        let mut st_w_u = checked_u32(params.stride[1], OP, "stride_w")?;
        let mut pad_h_u = checked_u32(params.padding[0], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(params.padding[1], OP, "pad_w")?;
        let mut dil_h_u = checked_u32(params.dilation[0], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(params.dilation[1], OP, "dil_w")?;
        let mut grp_u = checked_u32(params.groups, OP, "groups")?;

        let mut go_ptr = go_buf.device_ptr();
        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut gw_ptr = gw.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_offset")?;

        if gx_numel > 0 {
            let grid_x = checked_grid_1d(gx_numel, OP)?;
            let mut args: [*mut c_void; 22] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut w_ptr as *mut HipDevicePtr).cast(),
                (&mut gx_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut w_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv_transpose2d_bwd_input_kernel`.
            unsafe {
                self.launch_cached_kernel(
                    "conv_transpose2d_bwd_input_kernel",
                    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_INPUT_SRC,
                    &[],
                    [grid_x, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if gw_numel > 0 {
            let grid_w = checked_grid_1d(gw_numel, OP)?;
            let mut args: [*mut c_void; 22] = [
                (&mut go_ptr as *mut HipDevicePtr).cast(),
                (&mut x_ptr as *mut HipDevicePtr).cast(),
                (&mut gw_ptr as *mut HipDevicePtr).cast(),
                (&mut go_off as *mut u64).cast(),
                (&mut x_off as *mut u64).cast(),
                (&mut batch_u as *mut u32).cast(),
                (&mut c_in_u as *mut u32).cast(),
                (&mut h_in_u as *mut u32).cast(),
                (&mut w_in_u as *mut u32).cast(),
                (&mut c_out_u as *mut u32).cast(),
                (&mut k_h_u as *mut u32).cast(),
                (&mut k_w_u as *mut u32).cast(),
                (&mut h_out_u as *mut u32).cast(),
                (&mut w_out_u as *mut u32).cast(),
                (&mut st_h_u as *mut u32).cast(),
                (&mut st_w_u as *mut u32).cast(),
                (&mut pad_h_u as *mut u32).cast(),
                (&mut pad_w_u as *mut u32).cast(),
                (&mut dil_h_u as *mut u32).cast(),
                (&mut dil_w_u as *mut u32).cast(),
                (&mut grp_u as *mut u32).cast(),
                (&mut dtype_code as *mut i32).cast(),
            ];
            // SAFETY: `args` matches `conv_transpose2d_bwd_weight_kernel`.
            unsafe {
                self.launch_cached_kernel(
                    "conv_transpose2d_bwd_weight_kernel",
                    HIP_WAVE13_CONV_TRANSPOSE2D_BWD_WEIGHT_SRC,
                    &[],
                    [grid_w, 1, 1],
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        if let Some(ref gb_buf) = gb {
            if c_out > 0 {
                let mut gb_ptr = gb_buf.device_ptr();
                let mut spatial = checked_u64(
                    o_dims[2].checked_mul(o_dims[3]).ok_or_else(|| {
                        FireError::InvalidArgument(format!("{OP}: output spatial overflow"))
                    })?,
                    OP,
                    "spatial",
                )?;
                let grid_b = checked_grid_1d(c_out, OP)?;
                let mut args: [*mut c_void; 7] = [
                    (&mut go_ptr as *mut HipDevicePtr).cast(),
                    (&mut gb_ptr as *mut HipDevicePtr).cast(),
                    (&mut go_off as *mut u64).cast(),
                    (&mut batch_u as *mut u32).cast(),
                    (&mut c_out_u as *mut u32).cast(),
                    (&mut spatial as *mut u64).cast(),
                    (&mut dtype_code as *mut i32).cast(),
                ];
                // SAFETY: `args` matches `conv3d_bwd_bias_kernel`.
                unsafe {
                    self.launch_cached_kernel(
                        "conv3d_bwd_bias_kernel",
                        HIP_WAVE13_CONV3D_BWD_BIAS_SRC,
                        &[],
                        [grid_b, 1, 1],
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut args,
                    )?;
                }
            }
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_conv_transpose2d_backward(
                go_buf.as_buf(),
                x_buf.as_buf(),
                w_buf.as_buf(),
                &gx,
                &gw,
                gb.as_ref(),
                go_off_sz,
                x_off_sz,
                w_off_sz,
                x_dims,
                w_dims,
                o_dims,
                params,
                x.dtype,
            )?;
        }

        Ok((gx, gw, gb))
    }

    // 3. Im2Col Unfold 2D (`im2col_unfold2d_kernel`)

    /// Launches native HIPRTC 2D sliding-window extraction (`F.unfold` / `im2col`).
    pub fn run_im2col_unfold2d(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_im2col_unfold2d";
        let (out_shape, h_out, w_out) =
            validate_unfold_im2col(&x, kernel_size, dilation, padding, stride)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (x_buf, x_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let dims = x.shape.dims();
        let (batch, channels, h_in, w_in) = if dims.len() == 4 {
            (dims[0], dims[1], dims[2], dims[3])
        } else {
            (1, dims[0], dims[1], dims[2])
        };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, x.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_offset")?;
        let mut batch_u = checked_u32(batch, OP, "batch")?;
        let mut ch_u = checked_u32(channels, OP, "channels")?;
        let mut h_in_u = checked_u32(h_in, OP, "h_in")?;
        let mut w_in_u = checked_u32(w_in, OP, "w_in")?;
        let mut k_h_u = checked_u32(kernel_size[0], OP, "k_h")?;
        let mut k_w_u = checked_u32(kernel_size[1], OP, "k_w")?;
        let mut h_out_u = checked_u32(h_out, OP, "h_out")?;
        let mut w_out_u = checked_u32(w_out, OP, "w_out")?;
        let mut st_h_u = checked_u32(stride[0], OP, "stride_h")?;
        let mut st_w_u = checked_u32(stride[1], OP, "stride_w")?;
        let mut pad_h_u = checked_u32(padding[0], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(padding[1], OP, "pad_w")?;
        let mut dil_h_u = checked_u32(dilation[0], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(dilation[1], OP, "dil_w")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 18] = [
            (&mut x_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut x_off as *mut u64).cast(),
            (&mut batch_u as *mut u32).cast(),
            (&mut ch_u as *mut u32).cast(),
            (&mut h_in_u as *mut u32).cast(),
            (&mut w_in_u as *mut u32).cast(),
            (&mut k_h_u as *mut u32).cast(),
            (&mut k_w_u as *mut u32).cast(),
            (&mut h_out_u as *mut u32).cast(),
            (&mut w_out_u as *mut u32).cast(),
            (&mut st_h_u as *mut u32).cast(),
            (&mut st_w_u as *mut u32).cast(),
            (&mut pad_h_u as *mut u32).cast(),
            (&mut pad_w_u as *mut u32).cast(),
            (&mut dil_h_u as *mut u32).cast(),
            (&mut dil_w_u as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `im2col_unfold2d_kernel` in `HIP_WAVE13_IM2COL_UNFOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "im2col_unfold2d_kernel",
                HIP_WAVE13_IM2COL_UNFOLD2D_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_im2col_unfold2d(
                x_buf.as_buf(),
                &out,
                x_off_sz,
                batch,
                channels,
                h_in,
                w_in,
                kernel_size,
                dilation,
                padding,
                stride,
                h_out,
                w_out,
                x.dtype,
            )?;
        }

        Ok((out_shape, out))
    }

    // 4. Col2Im Fold 2D (`col2im_fold2d_kernel`)

    /// Launches native HIPRTC 2D sliding-window accumulation (`F.fold` / `col2im`).
    pub fn run_col2im_fold2d(
        &self,
        x: TensorView<'_>,
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<(Shape, RocmBuffer)> {
        const OP: &str = "RocmContext::run_col2im_fold2d";
        let (out_shape, h_blocks, w_blocks) =
            validate_fold_col2im(&x, output_size, kernel_size, dilation, padding, stride)?;
        let mut dtype_code = wave13_float_dtype_code(x.dtype)?;
        let (col_buf, col_off_sz) = ensure_contiguous_rocm_w13(self, &x, OP, "x")?;

        let o_dims = out_shape.dims();
        let (batch, channels) = if o_dims.len() == 4 {
            (o_dims[0], o_dims[1])
        } else {
            (1, o_dims[0])
        };

        let out_numel = out_shape.checked_numel()?;
        let out = self.alloc_zeroed(checked_bytes(out_numel, x.dtype.byte_size(), OP)?)?;
        if out_numel == 0 {
            return Ok((out_shape, out));
        }

        let mut col_ptr = col_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut col_off = checked_u64(col_off_sz, OP, "col_offset")?;
        let mut batch_u = checked_u32(batch, OP, "batch")?;
        let mut ch_u = checked_u32(channels, OP, "channels")?;
        let mut h_img_u = checked_u32(output_size[0], OP, "h_out_img")?;
        let mut w_img_u = checked_u32(output_size[1], OP, "w_out_img")?;
        let mut k_h_u = checked_u32(kernel_size[0], OP, "k_h")?;
        let mut k_w_u = checked_u32(kernel_size[1], OP, "k_w")?;
        let mut h_blk_u = checked_u32(h_blocks, OP, "h_blocks")?;
        let mut w_blk_u = checked_u32(w_blocks, OP, "w_blocks")?;
        let mut st_h_u = checked_u32(stride[0], OP, "stride_h")?;
        let mut st_w_u = checked_u32(stride[1], OP, "stride_w")?;
        let mut pad_h_u = checked_u32(padding[0], OP, "pad_h")?;
        let mut pad_w_u = checked_u32(padding[1], OP, "pad_w")?;
        let mut dil_h_u = checked_u32(dilation[0], OP, "dil_h")?;
        let mut dil_w_u = checked_u32(dilation[1], OP, "dil_w")?;
        let grid_x = checked_grid_1d(out_numel, OP)?;

        let mut args: [*mut c_void; 18] = [
            (&mut col_ptr as *mut HipDevicePtr).cast(),
            (&mut out_ptr as *mut HipDevicePtr).cast(),
            (&mut col_off as *mut u64).cast(),
            (&mut batch_u as *mut u32).cast(),
            (&mut ch_u as *mut u32).cast(),
            (&mut h_img_u as *mut u32).cast(),
            (&mut w_img_u as *mut u32).cast(),
            (&mut k_h_u as *mut u32).cast(),
            (&mut k_w_u as *mut u32).cast(),
            (&mut h_blk_u as *mut u32).cast(),
            (&mut w_blk_u as *mut u32).cast(),
            (&mut st_h_u as *mut u32).cast(),
            (&mut st_w_u as *mut u32).cast(),
            (&mut pad_h_u as *mut u32).cast(),
            (&mut pad_w_u as *mut u32).cast(),
            (&mut dil_h_u as *mut u32).cast(),
            (&mut dil_w_u as *mut u32).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `col2im_fold2d_kernel` in `HIP_WAVE13_COL2IM_FOLD2D_SRC`.
        unsafe {
            self.launch_cached_kernel(
                "col2im_fold2d_kernel",
                HIP_WAVE13_COL2IM_FOLD2D_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_col2im_fold2d(
                col_buf.as_buf(),
                &out,
                col_off_sz,
                batch,
                channels,
                output_size,
                kernel_size,
                dilation,
                padding,
                stride,
                h_blocks,
                w_blocks,
                x.dtype,
            )?;
        }

        Ok((out_shape, out))
    }

    // 5. Adaptive Avg Pool 2D Backward (`adaptive_avg_pool2d_bwd_kernel`)

    /// Launches native HIPRTC 2D adaptive average pooling backward.
    pub fn run_adaptive_avg_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_adaptive_avg_pool2d_backward";
        validate_adaptive_pool2d_backward(&grad_out, in_shape, "adaptive_avg_pool2d_backward")?;
        let mut dtype_code = wave13_float_dtype_code(grad_out.dtype)?;
        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;

        let in_dims = in_shape.dims();
        let go_dims = grad_out.shape.dims();
        let (planes, h_in, w_in, h_out, w_out) = if in_dims.len() == 4 {
            (
                in_dims[0]
                    .checked_mul(in_dims[1])
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: planes overflow")))?,
                in_dims[2],
                in_dims[3],
                go_dims[2],
                go_dims[3],
            )
        } else {
            (in_dims[0], in_dims[1], in_dims[2], go_dims[1], go_dims[2])
        };

        let in_numel = in_shape.checked_numel()?;
        let gx = self.alloc_zeroed(checked_bytes(in_numel, grad_out.dtype.byte_size(), OP)?)?;
        if in_numel == 0 {
            return Ok(gx);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut gx_ptr = gx.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut planes_u = checked_u64(planes, OP, "planes")?;
        let mut h_in_u = checked_u64(h_in, OP, "h_in")?;
        let mut w_in_u = checked_u64(w_in, OP, "w_in")?;
        let mut h_out_u = checked_u64(h_out, OP, "h_out")?;
        let mut w_out_u = checked_u64(w_out, OP, "w_out")?;
        let grid_x = checked_grid_1d(in_numel, OP)?;

        let mut args: [*mut c_void; 9] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut planes_u as *mut u64).cast(),
            (&mut h_in_u as *mut u64).cast(),
            (&mut w_in_u as *mut u64).cast(),
            (&mut h_out_u as *mut u64).cast(),
            (&mut w_out_u as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches `adaptive_avg_pool2d_bwd_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "adaptive_avg_pool2d_bwd_kernel",
                HIP_WAVE13_ADAPTIVE_AVG_POOL2D_BWD_SRC,
                &[],
                [grid_x, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_adaptive_avg_pool2d_backward(
                go_buf.as_buf(),
                &gx,
                go_off_sz,
                planes,
                h_in,
                w_in,
                h_out,
                w_out,
                grad_out.dtype,
            )?;
        }

        Ok(gx)
    }

    // 6. Adaptive Max Pool 2D Backward (`adaptive_max_pool2d_bwd_kernel`)

    /// Launches native HIPRTC bounds-checked 2D adaptive max pooling backward.
    pub fn run_adaptive_max_pool2d_backward(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        in_shape: &Shape,
    ) -> FireResult<RocmBuffer> {
        const OP: &str = "RocmContext::run_adaptive_max_pool2d_backward";
        validate_adaptive_max_pool2d_backward(&grad_out, &indices, in_shape)?;
        let mut dtype_code = wave13_float_dtype_code(grad_out.dtype)?;

        let (go_buf, go_off_sz) = ensure_contiguous_rocm_w13(self, &grad_out, OP, "grad_out")?;
        let (idx_buf, idx_off_sz) = ensure_contiguous_rocm_w13(self, &indices, OP, "indices")?;

        let in_dims = in_shape.dims();
        let go_dims = grad_out.shape.dims();
        let (planes, h_in, w_in, h_out, w_out) = if in_dims.len() == 4 {
            (
                in_dims[0]
                    .checked_mul(in_dims[1])
                    .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: planes overflow")))?,
                in_dims[2],
                in_dims[3],
                go_dims[2],
                go_dims[3],
            )
        } else {
            (in_dims[0], in_dims[1], in_dims[2], go_dims[1], go_dims[2])
        };

        let in_numel = in_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        let in_plane = h_in
            .checked_mul(w_in)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: in_plane overflow")))?;
        let out_plane = h_out
            .checked_mul(w_out)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: out_plane overflow")))?;

        let out = self.alloc_zeroed(checked_bytes(in_numel, grad_out.dtype.byte_size(), OP)?)?;
        if in_numel == 0 || out_numel == 0 {
            return Ok(out);
        }

        let err_flag = self.alloc_zeroed(4)?;

        let mut go_ptr = go_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut gx_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_offset")?;
        let mut idx_off = checked_u64(idx_off_sz, OP, "idx_offset")?;
        let mut planes_u = checked_u64(planes, OP, "planes")?;
        let mut in_plane_u = checked_u64(in_plane, OP, "in_plane")?;
        let mut out_plane_u = checked_u64(out_plane, OP, "out_plane")?;
        let grid_in = checked_grid_1d(in_numel, OP)?;

        let mut args: [*mut c_void; 10] = [
            (&mut go_ptr as *mut HipDevicePtr).cast(),
            (&mut idx_ptr as *mut HipDevicePtr).cast(),
            (&mut gx_ptr as *mut HipDevicePtr).cast(),
            (&mut err_ptr as *mut HipDevicePtr).cast(),
            (&mut go_off as *mut u64).cast(),
            (&mut idx_off as *mut u64).cast(),
            (&mut planes_u as *mut u64).cast(),
            (&mut in_plane_u as *mut u64).cast(),
            (&mut out_plane_u as *mut u64).cast(),
            (&mut dtype_code as *mut i32).cast(),
        ];
        // SAFETY: `args` matches atomic-free gather `adaptive_max_pool2d_bwd_kernel`.
        unsafe {
            self.launch_cached_kernel(
                "adaptive_max_pool2d_bwd_kernel",
                HIP_WAVE13_ADAPTIVE_MAX_POOL2D_BWD_SRC,
                &[],
                [grid_in, 1, 1],
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        if read_err_flag_u32(&err_flag)? != 0 {
            return Err(FireError::OutOfBounds(format!(
                "adaptive_max_pool2d_backward: index out of bounds for spatial plane {in_plane}"
            )));
        }

        if is_mock_rocm(self) {
            mock_spatial::sim_adaptive_max_pool2d_backward(
                go_buf.as_buf(),
                idx_buf.as_buf(),
                &out,
                go_off_sz,
                idx_off_sz,
                planes,
                out_plane,
                in_plane,
                grad_out.dtype,
            )?;
        }

        Ok(out)
    }
}
