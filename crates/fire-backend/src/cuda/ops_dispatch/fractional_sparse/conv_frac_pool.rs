//! `conv_tbc` and 2D/3D fractional max pooling CUDA forward and backward dispatchers.

use fire_types::{DType, FireError, FireResult, Shape};

use super::super::flex_attention::{
    f32_to_le_bytes, i64_to_le_bytes, read_f32_slice, read_i64_slice, require_f32,
};
use super::super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, grid_1d_strided as grid_1d,
    is_mock_cuda, CudaBufRef, BLOCK_1D,
};
use crate::cuda::async_rt::current_cuda_stream;
use crate::cuda::kernels_flex_sparse::{
    CUDA_WAVE14_CONV_TBC_BWD_F32_SRC, CUDA_WAVE14_CONV_TBC_FWD_F32_SRC,
    CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC, CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::TensorView;

#[inline]
pub(in crate::cuda::ops_dispatch) fn frac_pool_start_host(
    sample: f32,
    out_idx: usize,
    input_size: usize,
    output_size: usize,
    pool_size: usize,
) -> usize {
    let max_start = input_size - pool_size;
    if output_size <= 1 || out_idx + 1 >= output_size {
        return max_start;
    }
    let alpha = max_start as f32 / (output_size - 1) as f32;
    let offset = (sample * alpha) as isize;
    let v = (((out_idx as f32 + sample) * alpha) as isize) - offset;
    v.clamp(0, max_start as isize) as usize
}

impl CudaContext {
    /// Executes `conv_tbc` forward on CUDA via `fire_cuda_conv_tbc_fwd_f32`.
    ///
    /// Shapes: `input [T_in, B, C_in]`, `weight [K, C_in, C_out]`, optional `bias [C_out]`.
    pub fn run_conv_tbc_fwd_cuda(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        pad: usize,
    ) -> FireResult<(Shape, CudaBuffer)> {
        const OP: &str = "CudaContext::run_conv_tbc_fwd_cuda";
        require_f32(&input, OP, "input")?;
        require_f32(&weight, OP, "weight")?;
        if input.shape.rank() != 3 || weight.shape.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: input [T, B, Cin] and weight [K, Cin, Cout] must be 3D, got {} and {}",
                input.shape, weight.shape
            )));
        }
        let id = input.shape.dims();
        let wd = weight.shape.dims();
        let (t_in, batch, c_in) = (id[0], id[1], id[2]);
        let (k_size, w_cin, c_out) = (wd[0], wd[1], wd[2]);
        if c_in != w_cin || k_size == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: channel mismatch ({c_in} vs {w_cin}) or zero kernel width ({k_size})"
            )));
        }
        let padded_plus_one = pad
            .checked_mul(2)
            .and_then(|p2| t_in.checked_add(p2))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: padded T overflow")))?;
        if padded_plus_one < k_size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: padded input length {} < kernel width {k_size}",
                padded_plus_one - 1
            )));
        }
        let t_out = padded_plus_one - k_size;
        let out_shape = Shape::try_new(&[t_out, batch, c_out])?;

        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda_w14(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda_w14(weight, OP, "weight")?;
        let (b_ref, b_off_sz) = if let Some(bv) = bias {
            require_f32(&bv, OP, "bias")?;
            if bv.shape.rank() != 1 || bv.shape.dims()[0] != c_out {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: bias must have shape [{c_out}], got {}",
                    bv.shape
                )));
            }
            let (buf, off) = self.ensure_contiguous_cuda_w14(bv, OP, "bias")?;
            (Some(buf), off)
        } else {
            (None, 0)
        };

        let out_numel = out_shape.checked_numel()?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf));
        }

        let mut in_ptr = in_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_ref.as_ref().map_or(0u64, CudaBufRef::device_ptr);
        let mut out_ptr = out_buf.device_ptr();
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_off_sz, OP, "b_off")?;
        let mut ti_u32 = checked_u32(t_in, OP, "t_in")?;
        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut cin_u32 = checked_u32(c_in, OP, "c_in")?;
        let mut k_u32 = checked_u32(k_size, OP, "k_size")?;
        let mut cout_u32 = checked_u32(c_out, OP, "c_out")?;
        let mut to_u32 = checked_u32(t_out, OP, "t_out")?;
        let mut pad_u32 = checked_u32(pad, OP, "pad")?;

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut ti_u32),
            arg_ptr(&mut b_u32),
            arg_ptr(&mut cin_u32),
            arg_ptr(&mut k_u32),
            arg_ptr(&mut cout_u32),
            arg_ptr(&mut to_u32),
            arg_ptr(&mut pad_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_conv_tbc_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_conv_tbc_fwd_f32",
                CUDA_WAVE14_CONV_TBC_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(in_buf.as_buf(), in_off_sz, input.shape.checked_numel()?)?;
            let wv = read_f32_slice(w_buf.as_buf(), w_off_sz, weight.shape.checked_numel()?)?;
            let bv = match &b_ref {
                Some(br) => Some(read_f32_slice(br.as_buf(), b_off_sz, c_out)?),
                None => None,
            };
            let mut ov = vec![0.0f32; out_numel];
            for to in 0..t_out {
                for b in 0..batch {
                    for oc in 0..c_out {
                        let mut acc = bv.as_ref().map_or(0.0f32, |v| v[oc]);
                        for k in 0..k_size {
                            let ti = (to + k) as isize - pad as isize;
                            if ti < 0 || ti >= t_in as isize {
                                continue;
                            }
                            let x_base = (ti as usize * batch + b) * c_in;
                            let w_base = k * c_in * c_out + oc;
                            for ic in 0..c_in {
                                acc += xv[x_base + ic] * wv[w_base + ic * c_out];
                            }
                        }
                        ov[(to * batch + b) * c_out + oc] = acc;
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
        }

        Ok((out_shape, out_buf))
    }

    /// Executes atomic-free `conv_tbc` backward `(grad_input, grad_weight, Option<grad_bias>)`
    /// on CUDA via `fire_cuda_conv_tbc_bwd_f32`.
    pub fn run_conv_tbc_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        has_bias: bool,
        pad: usize,
    ) -> FireResult<(CudaBuffer, CudaBuffer, Option<CudaBuffer>)> {
        const OP: &str = "CudaContext::run_conv_tbc_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        require_f32(&input, OP, "input")?;
        require_f32(&weight, OP, "weight")?;
        if grad_out.shape.rank() != 3 || input.shape.rank() != 3 || weight.shape.rank() != 3 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out, input, and weight must all be 3D"
            )));
        }
        let id = input.shape.dims();
        let wd = weight.shape.dims();
        let gd = grad_out.shape.dims();
        let (t_in, batch, c_in) = (id[0], id[1], id[2]);
        let (k_size, w_cin, c_out) = (wd[0], wd[1], wd[2]);
        if c_in != w_cin || k_size == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: channel mismatch ({c_in} vs {w_cin}) or zero kernel width ({k_size})"
            )));
        }
        let padded_plus_one = pad
            .checked_mul(2)
            .and_then(|p2| t_in.checked_add(p2))
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: padded T overflow")))?;
        if padded_plus_one < k_size {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: padded input length {} < kernel width {k_size}",
                padded_plus_one - 1
            )));
        }
        let t_out = padded_plus_one - k_size;
        if gd != [t_out, batch, c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible shapes grad_out={}, input={}, weight={}",
                grad_out.shape, input.shape, weight.shape
            )));
        }

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, OP, "grad_out")?;
        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda_w14(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda_w14(weight, OP, "weight")?;

        let in_numel = input.shape.checked_numel()?;
        let w_numel = weight.shape.checked_numel()?;
        let go_numel = grad_out.shape.checked_numel()?;

        let mut gx_buf =
            self.pool
                .alloc_uninit(checked_elem_bytes(in_numel, 4, OP, "grad_input")?)?;
        let mut gw_buf =
            self.pool
                .alloc_uninit(checked_elem_bytes(w_numel, 4, OP, "grad_weight")?)?;
        let mut gb_buf = if has_bias {
            Some(
                self.pool
                    .alloc_uninit(checked_elem_bytes(c_out, 4, OP, "grad_bias")?)?,
            )
        } else {
            None
        };

        let mut go_ptr = go_buf.device_ptr();
        let mut in_ptr = in_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
        let mut in_off = checked_u64(in_off_sz, OP, "in_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut ti_u32 = checked_u32(t_in, OP, "t_in")?;
        let mut b_u32 = checked_u32(batch, OP, "batch")?;
        let mut cin_u32 = checked_u32(c_in, OP, "c_in")?;
        let mut k_u32 = checked_u32(k_size, OP, "k_size")?;
        let mut cout_u32 = checked_u32(c_out, OP, "c_out")?;
        let mut to_u32 = checked_u32(t_out, OP, "t_out")?;
        let mut pad_u32 = checked_u32(pad, OP, "pad")?;

        for (mode_val, dst_ptr_opt, count) in [
            (0u32, Some(gx_buf.device_ptr()), in_numel),
            (1u32, Some(gw_buf.device_ptr()), w_numel),
            (2u32, gb_buf.as_ref().map(CudaBuffer::device_ptr), c_out),
        ] {
            let Some(mut dst_ptr) = dst_ptr_opt else {
                continue;
            };
            if count == 0 {
                continue;
            }
            let mut mode = mode_val;
            let mut args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut in_ptr),
                arg_ptr(&mut w_ptr),
                arg_ptr(&mut dst_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut in_off),
                arg_ptr(&mut w_off),
                arg_ptr(&mut ti_u32),
                arg_ptr(&mut b_u32),
                arg_ptr(&mut cin_u32),
                arg_ptr(&mut k_u32),
                arg_ptr(&mut cout_u32),
                arg_ptr(&mut to_u32),
                arg_ptr(&mut pad_u32),
                arg_ptr(&mut mode),
            ];
            // SAFETY: Validated device buffers and ABI matching `fire_cuda_conv_tbc_bwd_f32`.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_conv_tbc_bwd_f32",
                    CUDA_WAVE14_CONV_TBC_BWD_F32_SRC,
                    &[],
                    grid_1d(count, OP)?,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, go_numel)?;
            let xv = read_f32_slice(in_buf.as_buf(), in_off_sz, in_numel)?;
            let wv = read_f32_slice(w_buf.as_buf(), w_off_sz, w_numel)?;

            let mut gx = vec![0.0f32; in_numel];
            for ti in 0..t_in {
                for b in 0..batch {
                    for ic in 0..c_in {
                        let mut acc = 0.0f32;
                        for k in 0..k_size {
                            let to = (ti + pad) as isize - k as isize;
                            if to < 0 || to >= t_out as isize {
                                continue;
                            }
                            let go_base = (to as usize * batch + b) * c_out;
                            let w_base = (k * c_in + ic) * c_out;
                            for oc in 0..c_out {
                                acc += gov[go_base + oc] * wv[w_base + oc];
                            }
                        }
                        gx[(ti * batch + b) * c_in + ic] = acc;
                    }
                }
            }
            gx_buf.write_from_host_bytes(&f32_to_le_bytes(&gx))?;

            let mut gw = vec![0.0f32; w_numel];
            for k in 0..k_size {
                for ic in 0..c_in {
                    for oc in 0..c_out {
                        let mut acc = 0.0f32;
                        for to in 0..t_out {
                            let ti = (to + k) as isize - pad as isize;
                            if ti < 0 || ti >= t_in as isize {
                                continue;
                            }
                            for b in 0..batch {
                                acc += xv[(ti as usize * batch + b) * c_in + ic]
                                    * gov[(to * batch + b) * c_out + oc];
                            }
                        }
                        gw[(k * c_in + ic) * c_out + oc] = acc;
                    }
                }
            }
            gw_buf.write_from_host_bytes(&f32_to_le_bytes(&gw))?;

            if let Some(ref mut gb) = gb_buf {
                let mut gbv = vec![0.0f32; c_out];
                for to in 0..t_out {
                    for b in 0..batch {
                        for (oc, slot) in gbv.iter_mut().enumerate() {
                            *slot += gov[(to * batch + b) * c_out + oc];
                        }
                    }
                }
                gb.write_from_host_bytes(&f32_to_le_bytes(&gbv))?;
            }
        }

        Ok((gx_buf, gw_buf, gb_buf))
    }

    /// Executes 2D fractional max pooling forward via `fire_cuda_fractional_max_pool2d_fwd_f32`.
    ///
    /// Returns `(out_shape, out_buf [F32], indices_buf [I64])`.
    pub fn run_fractional_max_pool2d_fwd_cuda(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 2],
        output_size: [usize; 2],
        random_samples: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fractional_max_pool2d_fwd_cuda";
        require_f32(&x, OP, "x")?;
        require_f32(&random_samples, OP, "random_samples")?;
        let (unbatched, n, c, h_in, w_in) = match x.shape.rank() {
            3 => (
                true,
                1,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
            ),
            4 => (
                false,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape
                )));
            }
        };
        let (kh, kw) = (kernel_size[0], kernel_size[1]);
        let (h_out, w_out) = (output_size[0], output_size[1]);
        if kh == 0 || kw == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: kernel_size and output_size must be positive"
            )));
        }
        if h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: output_size + kernel_size - 1 exceeds input ({h_in}, {w_in})"
            )));
        }
        let rs_ok = if unbatched {
            random_samples.shape.dims() == [c, 2] || random_samples.shape.dims() == [1, c, 2]
        } else {
            random_samples.shape.dims() == [n, c, 2]
        };
        if !rs_ok {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: random_samples shape {} incompatible with (N={n}, C={c}, 2)",
                random_samples.shape
            )));
        }

        let out_shape = if unbatched {
            Shape::try_new(&[c, h_out, w_out])?
        } else {
            Shape::try_new(&[n, c, h_out, w_out])?
        };
        let planes = n * c;
        let out_numel = out_shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (rs_buf, rs_off_sz) =
            self.ensure_contiguous_cuda_w14(random_samples, OP, "random_samples")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let mut idx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "indices")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf, idx_buf));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut rs_ptr = rs_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut rs_off = checked_u64(rs_off_sz, OP, "rs_off")?;
        let mut p_u32 = checked_u32(planes, OP, "planes")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut kh_u32 = checked_u32(kh, OP, "kh")?;
        let mut kw_u32 = checked_u32(kw, OP, "kw")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut rs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rs_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_fractional_max_pool2d_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fractional_max_pool2d_fwd_f32",
                CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, x.shape.checked_numel()?)?;
            let rsv = read_f32_slice(rs_buf.as_buf(), rs_off_sz, planes * 2)?;
            let mut ov = vec![0.0f32; out_numel];
            let mut iv = vec![0i64; out_numel];
            let in_hw = h_in * w_in;
            let out_hw = h_out * w_out;
            for p in 0..planes {
                let u_w = rsv[p * 2];
                let u_h = rsv[p * 2 + 1];
                let in_base = p * in_hw;
                let out_base = p * out_hw;
                for oh in 0..h_out {
                    let h0 = frac_pool_start_host(u_h, oh, h_in, h_out, kh);
                    for ow in 0..w_out {
                        let w0 = frac_pool_start_host(u_w, ow, w_in, w_out, kw);
                        let mut best_val = f32::NEG_INFINITY;
                        let mut best_idx = (h0 * w_in + w0) as i64;
                        let mut first = true;
                        for ih in h0..(h0 + kh) {
                            for iw in w0..(w0 + kw) {
                                let flat = ih * w_in + iw;
                                let v = xv[in_base + flat];
                                if first || v > best_val || v.is_nan() {
                                    best_val = v;
                                    best_idx = flat as i64;
                                    first = false;
                                }
                            }
                        }
                        let o_pos = out_base + oh * w_out + ow;
                        ov[o_pos] = best_val;
                        iv[o_pos] = best_idx;
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            idx_buf.write_from_host_bytes(&i64_to_le_bytes(&iv))?;
        }

        Ok((out_shape, out_buf, idx_buf))
    }

    /// Executes 2D fractional max pooling backward via `fire_cuda_fractional_max_pool2d_bwd_f32`.
    pub fn run_fractional_max_pool2d_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_fractional_max_pool2d_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        if indices.dtype != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: indices must have dtype I64, got {}",
                indices.dtype
            )));
        }
        if grad_out.shape != indices.shape || grad_out.shape.rank() != input_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}), indices ({}), input_shape ({input_shape}) mismatch",
                grad_out.shape, indices.shape
            )));
        }
        let (planes, in_spatial, out_spatial) = match input_shape.rank() {
            3 => {
                if grad_out.shape.dims()[0] != input_shape.dims()[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading channel dim must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0],
                    input_shape.dims()[1] * input_shape.dims()[2],
                    grad_out.shape.dims()[1] * grad_out.shape.dims()[2],
                )
            }
            4 => {
                if grad_out.shape.dims()[..2] != input_shape.dims()[..2] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading [N, C] dims must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0] * input_shape.dims()[1],
                    input_shape.dims()[2] * input_shape.dims()[3],
                    grad_out.shape.dims()[2] * grad_out.shape.dims()[3],
                )
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 3D or 4D input_shape, got {input_shape}"
                )));
            }
        };
        self.run_fractional_max_pool_bwd_common(
            grad_out,
            indices,
            input_shape,
            planes,
            in_spatial,
            out_spatial,
            OP,
        )
    }

    /// Executes 3D fractional max pooling forward via `fire_cuda_fractional_max_pool3d_fwd_f32`.
    ///
    /// Returns `(out_shape, out_buf [F32], indices_buf [I64])`.
    pub fn run_fractional_max_pool3d_fwd_cuda(
        &self,
        x: TensorView<'_>,
        kernel_size: [usize; 3],
        output_size: [usize; 3],
        random_samples: TensorView<'_>,
    ) -> FireResult<(Shape, CudaBuffer, CudaBuffer)> {
        const OP: &str = "CudaContext::run_fractional_max_pool3d_fwd_cuda";
        require_f32(&x, OP, "x")?;
        require_f32(&random_samples, OP, "random_samples")?;
        let (unbatched, n, c, d_in, h_in, w_in) = match x.shape.rank() {
            4 => (
                true,
                1,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
            ),
            5 => (
                false,
                x.shape.dims()[0],
                x.shape.dims()[1],
                x.shape.dims()[2],
                x.shape.dims()[3],
                x.shape.dims()[4],
            ),
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 4D [C, D, H, W] or 5D [N, C, D, H, W], got {}",
                    x.shape
                )));
            }
        };
        let (kd, kh, kw) = (kernel_size[0], kernel_size[1], kernel_size[2]);
        let (d_out, h_out, w_out) = (output_size[0], output_size[1], output_size[2]);
        if kd == 0 || kh == 0 || kw == 0 || d_out == 0 || h_out == 0 || w_out == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: kernel_size and output_size must be positive"
            )));
        }
        if d_in < kd + d_out - 1 || h_in < kh + h_out - 1 || w_in < kw + w_out - 1 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: output_size + kernel_size - 1 exceeds input ({d_in}, {h_in}, {w_in})"
            )));
        }
        let rs_ok = if unbatched {
            random_samples.shape.dims() == [c, 3] || random_samples.shape.dims() == [1, c, 3]
        } else {
            random_samples.shape.dims() == [n, c, 3]
        };
        if !rs_ok {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: random_samples shape {} incompatible with (N={n}, C={c}, 3)",
                random_samples.shape
            )));
        }

        let out_shape = if unbatched {
            Shape::try_new(&[c, d_out, h_out, w_out])?
        } else {
            Shape::try_new(&[n, c, d_out, h_out, w_out])?
        };
        let planes = n * c;
        let out_numel = out_shape.checked_numel()?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda_w14(x, OP, "x")?;
        let (rs_buf, rs_off_sz) =
            self.ensure_contiguous_cuda_w14(random_samples, OP, "random_samples")?;
        let mut out_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 4, OP, "out")?)?;
        let mut idx_buf = self
            .pool
            .alloc_uninit(checked_elem_bytes(out_numel, 8, OP, "indices")?)?;
        if out_numel == 0 {
            return Ok((out_shape, out_buf, idx_buf));
        }

        let mut x_ptr = x_buf.device_ptr();
        let mut rs_ptr = rs_buf.device_ptr();
        let mut out_ptr = out_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut rs_off = checked_u64(rs_off_sz, OP, "rs_off")?;
        let mut p_u32 = checked_u32(planes, OP, "planes")?;
        let mut din_u32 = checked_u32(d_in, OP, "d_in")?;
        let mut hin_u32 = checked_u32(h_in, OP, "h_in")?;
        let mut win_u32 = checked_u32(w_in, OP, "w_in")?;
        let mut dout_u32 = checked_u32(d_out, OP, "d_out")?;
        let mut hout_u32 = checked_u32(h_out, OP, "h_out")?;
        let mut wout_u32 = checked_u32(w_out, OP, "w_out")?;
        let mut kd_u32 = checked_u32(kd, OP, "kd")?;
        let mut kh_u32 = checked_u32(kh, OP, "kh")?;
        let mut kw_u32 = checked_u32(kw, OP, "kw")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut rs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut rs_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut din_u32),
            arg_ptr(&mut hin_u32),
            arg_ptr(&mut win_u32),
            arg_ptr(&mut dout_u32),
            arg_ptr(&mut hout_u32),
            arg_ptr(&mut wout_u32),
            arg_ptr(&mut kd_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_fractional_max_pool3d_fwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fractional_max_pool3d_fwd_f32",
                CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_FWD_F32_SRC,
                &[],
                grid_1d(out_numel, OP)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let xv = read_f32_slice(x_buf.as_buf(), x_off_sz, x.shape.checked_numel()?)?;
            let rsv = read_f32_slice(rs_buf.as_buf(), rs_off_sz, planes * 3)?;
            let mut ov = vec![0.0f32; out_numel];
            let mut iv = vec![0i64; out_numel];
            let in_hw = h_in * w_in;
            let in_dhw = d_in * in_hw;
            let out_dhw = d_out * h_out * w_out;
            for p in 0..planes {
                let u_d = rsv[p * 3];
                let u_h = rsv[p * 3 + 1];
                let u_w = rsv[p * 3 + 2];
                let in_base = p * in_dhw;
                let out_base = p * out_dhw;
                for od in 0..d_out {
                    let d0 = frac_pool_start_host(u_d, od, d_in, d_out, kd);
                    for oh in 0..h_out {
                        let h0 = frac_pool_start_host(u_h, oh, h_in, h_out, kh);
                        for ow in 0..w_out {
                            let w0 = frac_pool_start_host(u_w, ow, w_in, w_out, kw);
                            let mut best_val = f32::NEG_INFINITY;
                            let mut best_idx = (d0 * in_hw + h0 * w_in + w0) as i64;
                            let mut first = true;
                            for id in d0..(d0 + kd) {
                                for ih in h0..(h0 + kh) {
                                    for iw in w0..(w0 + kw) {
                                        let flat = id * in_hw + ih * w_in + iw;
                                        let v = xv[in_base + flat];
                                        if first || v > best_val || v.is_nan() {
                                            best_val = v;
                                            best_idx = flat as i64;
                                            first = false;
                                        }
                                    }
                                }
                            }
                            let o_pos = out_base + (od * h_out + oh) * w_out + ow;
                            ov[o_pos] = best_val;
                            iv[o_pos] = best_idx;
                        }
                    }
                }
            }
            out_buf.write_from_host_bytes(&f32_to_le_bytes(&ov))?;
            idx_buf.write_from_host_bytes(&i64_to_le_bytes(&iv))?;
        }

        Ok((out_shape, out_buf, idx_buf))
    }

    /// Executes 3D fractional max pooling backward via `fire_cuda_fractional_max_pool2d_bwd_f32`.
    pub fn run_fractional_max_pool3d_bwd_cuda(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "CudaContext::run_fractional_max_pool3d_bwd_cuda";
        require_f32(&grad_out, OP, "grad_out")?;
        if indices.dtype != DType::I64 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: indices must have dtype I64, got {}",
                indices.dtype
            )));
        }
        if grad_out.shape != indices.shape || grad_out.shape.rank() != input_shape.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: grad_out ({}), indices ({}), input_shape ({input_shape}) mismatch",
                grad_out.shape, indices.shape
            )));
        }
        let (planes, in_spatial, out_spatial) = match input_shape.rank() {
            4 => {
                if grad_out.shape.dims()[0] != input_shape.dims()[0] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading channel dim must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0],
                    input_shape.dims()[1] * input_shape.dims()[2] * input_shape.dims()[3],
                    grad_out.shape.dims()[1] * grad_out.shape.dims()[2] * grad_out.shape.dims()[3],
                )
            }
            5 => {
                if grad_out.shape.dims()[..2] != input_shape.dims()[..2] {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: grad_out ({}) leading [N, C] dims must match input_shape ({input_shape})",
                        grad_out.shape
                    )));
                }
                (
                    input_shape.dims()[0] * input_shape.dims()[1],
                    input_shape.dims()[2] * input_shape.dims()[3] * input_shape.dims()[4],
                    grad_out.shape.dims()[2] * grad_out.shape.dims()[3] * grad_out.shape.dims()[4],
                )
            }
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: expected 4D or 5D input_shape, got {input_shape}"
                )));
            }
        };
        self.run_fractional_max_pool_bwd_common(
            grad_out,
            indices,
            input_shape,
            planes,
            in_spatial,
            out_spatial,
            OP,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fractional_max_pool_bwd_common(
        &self,
        grad_out: TensorView<'_>,
        indices: TensorView<'_>,
        input_shape: &Shape,
        planes: usize,
        in_spatial: usize,
        out_spatial: usize,
        op: &str,
    ) -> FireResult<CudaBuffer> {
        let in_numel = input_shape.checked_numel()?;
        let out_numel = grad_out.shape.checked_numel()?;
        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda_w14(grad_out, op, "grad_out")?;
        let (idx_buf, idx_off_sz) = self.ensure_contiguous_cuda_w14(indices, op, "indices")?;
        let mut gi_buf = self.alloc_zeroed_f32_stream_safe(in_numel, op)?;
        if in_numel == 0 || out_numel == 0 {
            return Ok(gi_buf);
        }

        let mut go_ptr = go_buf.device_ptr();
        let mut idx_ptr = idx_buf.device_ptr();
        let mut gi_ptr = gi_buf.device_ptr();
        let mut go_off = checked_u64(go_off_sz, op, "go_off")?;
        let mut idx_off = checked_u64(idx_off_sz, op, "idx_off")?;
        let mut p_u32 = checked_u32(planes, op, "planes")?;
        let mut in_sp = checked_u64(in_spatial, op, "in_spatial")?;
        let mut out_sp = checked_u64(out_spatial, op, "out_spatial")?;

        let mut args = [
            arg_ptr(&mut go_ptr),
            arg_ptr(&mut idx_ptr),
            arg_ptr(&mut gi_ptr),
            arg_ptr(&mut go_off),
            arg_ptr(&mut idx_off),
            arg_ptr(&mut p_u32),
            arg_ptr(&mut in_sp),
            arg_ptr(&mut out_sp),
        ];

        // SAFETY: Validated device buffers and ABI matching `fire_cuda_fractional_max_pool2d_bwd_f32`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_fractional_max_pool2d_bwd_f32",
                CUDA_WAVE14_FRACTIONAL_MAX_POOL2D_BWD_F32_SRC,
                &[],
                grid_1d(out_numel, op)?,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }

        let capturing = current_cuda_stream(self.ordinal).is_capturing();
        if is_mock_cuda(self) && !capturing {
            let gov = read_f32_slice(go_buf.as_buf(), go_off_sz, out_numel)?;
            let idxv = read_i64_slice(idx_buf.as_buf(), idx_off_sz, out_numel)?;
            let mut gi = vec![0.0f32; in_numel];
            for gid in 0..out_numel {
                let p = gid / out_spatial;
                let idx = idxv[gid];
                if idx >= 0 && (idx as usize) < in_spatial {
                    gi[p * in_spatial + idx as usize] += gov[gid];
                }
            }
            gi_buf.write_from_host_bytes(&f32_to_le_bytes(&gi))?;
        }

        Ok(gi_buf)
    }
}
