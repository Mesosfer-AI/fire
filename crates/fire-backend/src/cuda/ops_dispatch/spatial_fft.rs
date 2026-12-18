//! Spatial (`conv3d`, `conv_transpose2d`, `grid_sample`, `affine_grid`), 1D FFT, and CSR SpMM
//! CUDA dispatchers plus combined Wave 12 mock-context unit tests.

use fire_types::{DType, FireError, FireResult};

use super::reduce_scatter::{axis_layout, index_is_i64, read_host_i64_indices};
use super::{
    arg_ptr, checked_elem_bytes, checked_u32, checked_u64, cuda_view_to_cpu,
    grid_1d_unclamped as grid_1d, is_mock_cuda, BLOCK_1D,
};
use crate::cpu::grid_pool_adv::{
    run_affine_grid, run_grid_sample, run_grid_sample_backward, validate_affine_grid,
    validate_grid_sample, validate_grid_sample_backward,
};
use crate::cpu::read_float_at;
use crate::cpu::spatial_ext::{
    cpu_conv3d, cpu_conv_transpose2d, cpu_csr_spmm, validate_conv3d, validate_conv_transpose2d,
    Conv3dParams, ConvTranspose2dParams,
};
use crate::cuda::kernels::cuda_float_dtype_code;
use crate::cuda::kernels_spatial_fft::{
    CUDA_WAVE12_CONV3D_FWD_SRC, CUDA_WAVE12_CONV_TRANSPOSE2D_FWD_SRC, CUDA_WAVE12_FFT_SPMM_SRC,
    CUDA_WAVE12_GRID_SAMPLE_SRC,
};
use crate::cuda::pool::CudaBuffer;
use crate::cuda::CudaContext;
use crate::dispatch_adv_vision::{GridSampleMode, GridSamplePaddingMode};
use crate::{cpu_pool, rebind_view, TensorView};

#[inline]
fn decode_grid_sample_mode(mode: u32, op: &str) -> FireResult<GridSampleMode> {
    match mode {
        0 => Ok(GridSampleMode::Bilinear),
        1 => Ok(GridSampleMode::Nearest),
        2 => Ok(GridSampleMode::Bicubic),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: invalid grid_sample mode code {other} (expected 0=bilinear, 1=nearest, 2=bicubic)"
        ))),
    }
}

#[inline]
fn decode_grid_sample_padding(padding_mode: u32, op: &str) -> FireResult<GridSamplePaddingMode> {
    match padding_mode {
        0 => Ok(GridSamplePaddingMode::Zeros),
        1 => Ok(GridSamplePaddingMode::Border),
        2 => Ok(GridSamplePaddingMode::Reflection),
        other => Err(FireError::InvalidArgument(format!(
            "{op}: invalid grid_sample padding_mode code {other} (expected 0=zeros, 1=border, 2=reflection)"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_host_csr_indices(
    crow_buf: &CudaBuffer,
    crow_off: usize,
    crow_dtype: DType,
    col_buf: &CudaBuffer,
    col_off: usize,
    col_dtype: DType,
    m: usize,
    k: usize,
    nnz: usize,
    op: &str,
) -> FireResult<()> {
    let crow = read_host_i64_indices(crow_buf, crow_off, m + 1, crow_dtype, op, "crow_indices")?;
    let nnz_u64 = checked_u64(nnz, op, "nnz")?;
    if crow[0] != 0 || crow[m] < 0 || (crow[m] as u64) != nnz_u64 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: crow_indices must start at 0 and end at nnz={nnz}, got crow[0]={}, crow[{m}]={}",
            crow[0], crow[m]
        )));
    }
    for r in 0..m {
        let s = crow[r];
        let e = crow[r + 1];
        if s < 0 || e < s || (e as u64) > nnz_u64 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: non-monotonic or out-of-range crow_indices [{s}, {e}) at row {r} for nnz={nnz}"
            )));
        }
    }
    if nnz > 0 {
        let k_u64 = checked_u64(k, op, "k")?;
        let cols = read_host_i64_indices(col_buf, col_off, nnz, col_dtype, op, "col_indices")?;
        for (p, &c) in cols.iter().enumerate() {
            if c < 0 || (c as u64) >= k_u64 {
                return Err(FireError::OutOfBounds(format!(
                    "{op}: col_indices[{p}]={c} out of bounds for K={k}"
                )));
            }
        }
    }
    Ok(())
}

fn mock_fft1d(
    x_buf: &CudaBuffer,
    x_off: usize,
    layout: (usize, usize, usize),
    x_dtype: DType,
    inverse: bool,
    norm_scale: f64,
    out: &mut CudaBuffer,
) -> FireResult<()> {
    let (outer, axis_len, inner) = layout;
    let total = outer * axis_len * inner;
    let x_bytes = x_buf.read_to_host_bytes()?;
    let mut dst = vec![0u8; out.len()];
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let inv_n = 1.0f64 / (axis_len as f64);
    let is_complex = x_dtype == DType::Complex64;

    for gid in 0..total {
        let i = gid % inner;
        let tmp = gid / inner;
        let k = tmp % axis_len;
        let o = tmp / axis_len;
        let slice_base = x_off + o * axis_len * inner + i;

        let mut acc_re = 0.0f64;
        let mut acc_im = 0.0f64;
        for n_idx in 0..axis_len {
            let src_elem = slice_base + n_idx * inner;
            let (xr, xi) = if is_complex {
                let b = src_elem * 8;
                let sl = x_bytes.get(b..b + 8).ok_or_else(|| {
                    FireError::OutOfBounds(format!(
                        "mock_fft1d: complex element {src_elem} out of bounds for {} bytes",
                        x_bytes.len()
                    ))
                })?;
                (
                    f64::from(f32::from_le_bytes([sl[0], sl[1], sl[2], sl[3]])),
                    f64::from(f32::from_le_bytes([sl[4], sl[5], sl[6], sl[7]])),
                )
            } else {
                (f64::from(read_float_at(&x_bytes, x_dtype, src_elem)?), 0.0)
            };
            let kn_mod = (k * n_idx) % axis_len;
            let angle = sign * std::f64::consts::TAU * ((kn_mod as f64) * inv_n);
            let (ws, wc) = angle.sin_cos();
            acc_re += xr * wc - xi * ws;
            acc_im += xr * ws + xi * wc;
        }
        let d = gid * 8;
        dst[d..d + 4].copy_from_slice(&((acc_re * norm_scale) as f32).to_le_bytes());
        dst[d + 4..d + 8].copy_from_slice(&((acc_im * norm_scale) as f32).to_le_bytes());
    }
    out.write_from_host_bytes(&dst)
}

impl CudaContext {
    /// 15. Direct NCDHW 3D convolution forward with stride, padding, dilation, groups, and bias.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_conv3d_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_conv3d_fwd";
        let params = Conv3dParams {
            stride,
            padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv3d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda(weight, OP, "weight")?;
        let b_pair = match bias {
            Some(bv) => Some(self.ensure_contiguous_cuda(bv, OP, "bias")?),
            None => None,
        };

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, input.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let xd = input.shape.dims();
        let wd = weight.shape.dims();
        let od = out_shape.dims();
        let grid = grid_1d(out_numel, OP)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_pair.as_ref().map_or(0u64, |(b, _)| b.device_ptr());
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_pair.as_ref().map_or(0, |(_, o)| *o), OP, "b_off")?;
        let mut has_bias = i32::from(b_pair.is_some());
        let mut n_u32 = checked_u32(xd[0], OP, "N")?;
        let mut c_in_u32 = checked_u32(xd[1], OP, "C_in")?;
        let mut d_in_u32 = checked_u32(xd[2], OP, "D_in")?;
        let mut h_in_u32 = checked_u32(xd[3], OP, "H_in")?;
        let mut w_in_u32 = checked_u32(xd[4], OP, "W_in")?;
        let mut c_out_u32 = checked_u32(wd[0], OP, "C_out")?;
        let mut kd_u32 = checked_u32(wd[2], OP, "K_d")?;
        let mut kh_u32 = checked_u32(wd[3], OP, "K_h")?;
        let mut kw_u32 = checked_u32(wd[4], OP, "K_w")?;
        let mut d_out_u32 = checked_u32(od[2], OP, "D_out")?;
        let mut h_out_u32 = checked_u32(od[3], OP, "H_out")?;
        let mut w_out_u32 = checked_u32(od[4], OP, "W_out")?;
        let mut sd_u32 = checked_u32(stride[0], OP, "sd")?;
        let mut sh_u32 = checked_u32(stride[1], OP, "sh")?;
        let mut sw_u32 = checked_u32(stride[2], OP, "sw")?;
        let mut pd_u32 = checked_u32(padding[0], OP, "pd")?;
        let mut ph_u32 = checked_u32(padding[1], OP, "ph")?;
        let mut pw_u32 = checked_u32(padding[2], OP, "pw")?;
        let mut dd_u32 = checked_u32(dilation[0], OP, "dd")?;
        let mut dh_u32 = checked_u32(dilation[1], OP, "dh")?;
        let mut dw_u32 = checked_u32(dilation[2], OP, "dw")?;
        let mut groups_u32 = checked_u32(groups, OP, "groups")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_in_u32),
            arg_ptr(&mut d_in_u32),
            arg_ptr(&mut h_in_u32),
            arg_ptr(&mut w_in_u32),
            arg_ptr(&mut c_out_u32),
            arg_ptr(&mut kd_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
            arg_ptr(&mut d_out_u32),
            arg_ptr(&mut h_out_u32),
            arg_ptr(&mut w_out_u32),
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
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `b_ptr`
        // is never read when `has_bias == 0`; `args` matches `fire_cuda_wave12_conv3d_fwd` ABI.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_conv3d_fwd",
                CUDA_WAVE12_CONV3D_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(input)?;
            let hw = cuda_view_to_cpu(weight)?;
            let hb = match bias {
                Some(bv) => Some(cuda_view_to_cpu(bv)?),
                None => None,
            };
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (_, cpu_out) = cpu_conv3d(
                cpu_pool(),
                rebind_view(input, &hx),
                rebind_view(weight, &hw),
                bv,
                params,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 16. Transposed NCHW 2D convolution forward with stride, padding, output_padding, dilation,
    ///     groups, and optional bias.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_conv_transpose2d_fwd(
        &self,
        input: TensorView<'_>,
        weight: TensorView<'_>,
        bias: Option<TensorView<'_>>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_conv_transpose2d_fwd";
        let params = ConvTranspose2dParams {
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        };
        let out_shape = validate_conv_transpose2d(&input, &weight, bias.as_ref(), params)?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (w_buf, w_off_sz) = self.ensure_contiguous_cuda(weight, OP, "weight")?;
        let b_pair = match bias {
            Some(bv) => Some(self.ensure_contiguous_cuda(bv, OP, "bias")?),
            None => None,
        };

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, input.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let xd = input.shape.dims();
        let wd = weight.shape.dims();
        let od = out_shape.dims();
        let grid = grid_1d(out_numel, OP)?;

        let mut x_ptr = x_buf.device_ptr();
        let mut w_ptr = w_buf.device_ptr();
        let mut b_ptr = b_pair.as_ref().map_or(0u64, |(b, _)| b.device_ptr());
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut w_off = checked_u64(w_off_sz, OP, "w_off")?;
        let mut b_off = checked_u64(b_pair.as_ref().map_or(0, |(_, o)| *o), OP, "b_off")?;
        let mut has_bias = i32::from(b_pair.is_some());
        let mut n_u32 = checked_u32(xd[0], OP, "N")?;
        let mut c_in_u32 = checked_u32(xd[1], OP, "C_in")?;
        let mut h_in_u32 = checked_u32(xd[2], OP, "H_in")?;
        let mut w_in_u32 = checked_u32(xd[3], OP, "W_in")?;
        let mut c_out_u32 = checked_u32(od[1], OP, "C_out")?;
        let mut kh_u32 = checked_u32(wd[2], OP, "K_h")?;
        let mut kw_u32 = checked_u32(wd[3], OP, "K_w")?;
        let mut h_out_u32 = checked_u32(od[2], OP, "H_out")?;
        let mut w_out_u32 = checked_u32(od[3], OP, "W_out")?;
        let mut sh_u32 = checked_u32(stride[0], OP, "sh")?;
        let mut sw_u32 = checked_u32(stride[1], OP, "sw")?;
        let mut ph_u32 = checked_u32(padding[0], OP, "ph")?;
        let mut pw_u32 = checked_u32(padding[1], OP, "pw")?;
        let mut dh_u32 = checked_u32(dilation[0], OP, "dh")?;
        let mut dw_u32 = checked_u32(dilation[1], OP, "dw")?;
        let mut groups_u32 = checked_u32(groups, OP, "groups")?;

        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut w_ptr),
            arg_ptr(&mut b_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut w_off),
            arg_ptr(&mut b_off),
            arg_ptr(&mut has_bias),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_in_u32),
            arg_ptr(&mut h_in_u32),
            arg_ptr(&mut w_in_u32),
            arg_ptr(&mut c_out_u32),
            arg_ptr(&mut kh_u32),
            arg_ptr(&mut kw_u32),
            arg_ptr(&mut h_out_u32),
            arg_ptr(&mut w_out_u32),
            arg_ptr(&mut sh_u32),
            arg_ptr(&mut sw_u32),
            arg_ptr(&mut ph_u32),
            arg_ptr(&mut pw_u32),
            arg_ptr(&mut dh_u32),
            arg_ptr(&mut dw_u32),
            arg_ptr(&mut groups_u32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `b_ptr`
        // is never read when `has_bias == 0`; `args` matches `fire_cuda_wave12_conv_transpose2d_fwd`.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_conv_transpose2d_fwd",
                CUDA_WAVE12_CONV_TRANSPOSE2D_FWD_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let hx = cuda_view_to_cpu(input)?;
            let hw = cuda_view_to_cpu(weight)?;
            let hb = match bias {
                Some(bv) => Some(cuda_view_to_cpu(bv)?),
                None => None,
            };
            let bv = bias.zip(hb.as_ref()).map(|(b, buf)| rebind_view(b, buf));
            let (_, cpu_out) = cpu_conv_transpose2d(
                cpu_pool(),
                rebind_view(input, &hx),
                rebind_view(weight, &hw),
                bv,
                params,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 17. 4D/5D `grid_sample` forward (`mode`: `0=bilinear, 1=nearest, 2=bicubic`,
    ///     `padding_mode`: `0=zeros, 1=border, 2=reflection`).
    pub fn run_wave12_grid_sample_fwd(
        &self,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_grid_sample_fwd";
        let gs_mode = decode_grid_sample_mode(mode, OP)?;
        let gs_pad = decode_grid_sample_padding(padding_mode, OP)?;
        let out_shape = validate_grid_sample(&input, &grid, gs_mode, gs_pad, align_corners)?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (gr_buf, gr_off_sz) = self.ensure_contiguous_cuda(grid, OP, "grid")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, input.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if out_numel == 0 {
            return Ok(out);
        }

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let gr_d = grid.shape.dims();
        let (n, c, d_in, h_in, w_in, d_out, h_out, w_out) = if is_5d_bool {
            (
                in_d[0], in_d[1], in_d[2], in_d[3], in_d[4], gr_d[1], gr_d[2], gr_d[3],
            )
        } else {
            (in_d[0], in_d[1], 1, in_d[2], in_d[3], 1, gr_d[1], gr_d[2])
        };

        let launch_grid = grid_1d(out_numel, OP)?;
        let mut in_ptr = in_buf.device_ptr();
        let mut gr_ptr = gr_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut in_off = checked_u64(in_off_sz, OP, "inp_off")?;
        let mut gr_off = checked_u64(gr_off_sz, OP, "grid_off")?;
        let mut n_u32 = checked_u32(n, OP, "N")?;
        let mut c_u32 = checked_u32(c, OP, "C")?;
        let mut di_u32 = checked_u32(d_in, OP, "D_in")?;
        let mut hi_u32 = checked_u32(h_in, OP, "H_in")?;
        let mut wi_u32 = checked_u32(w_in, OP, "W_in")?;
        let mut do_u32 = checked_u32(d_out, OP, "D_out")?;
        let mut ho_u32 = checked_u32(h_out, OP, "H_out")?;
        let mut wo_u32 = checked_u32(w_out, OP, "W_out")?;
        let mut mode_u32 = mode;
        let mut pad_u32 = padding_mode;
        let mut ac_i32 = i32::from(align_corners);
        let mut is_5d_i32 = i32::from(is_5d_bool);

        let mut args = [
            arg_ptr(&mut in_ptr),
            arg_ptr(&mut gr_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut in_off),
            arg_ptr(&mut gr_off),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut c_u32),
            arg_ptr(&mut di_u32),
            arg_ptr(&mut hi_u32),
            arg_ptr(&mut wi_u32),
            arg_ptr(&mut do_u32),
            arg_ptr(&mut ho_u32),
            arg_ptr(&mut wo_u32),
            arg_ptr(&mut mode_u32),
            arg_ptr(&mut pad_u32),
            arg_ptr(&mut ac_i32),
            arg_ptr(&mut is_5d_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `args`
        // matches `fire_cuda_wave12_grid_sample_fwd` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_grid_sample_fwd",
                CUDA_WAVE12_GRID_SAMPLE_SRC,
                &[],
                launch_grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_in = cuda_view_to_cpu(input)?;
            let h_gr = cuda_view_to_cpu(grid)?;
            let (_, cpu_out) = run_grid_sample(
                cpu_pool(),
                rebind_view(input, &h_in),
                rebind_view(grid, &h_gr),
                gs_mode,
                gs_pad,
                align_corners,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 18. 4D/5D `grid_sample` backward returning `(grad_input, grad_grid)`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_grid_sample_bwd(
        &self,
        grad_out: TensorView<'_>,
        input: TensorView<'_>,
        grid: TensorView<'_>,
        mode: u32,
        padding_mode: u32,
        align_corners: bool,
    ) -> FireResult<(CudaBuffer, CudaBuffer)> {
        const OP: &str = "run_wave12_grid_sample_bwd";
        let gs_mode = decode_grid_sample_mode(mode, OP)?;
        let gs_pad = decode_grid_sample_padding(padding_mode, OP)?;
        let _out_shape = validate_grid_sample_backward(
            &grad_out,
            &input,
            &grid,
            gs_mode,
            gs_pad,
            align_corners,
        )?;
        let mut dtype_code = cuda_float_dtype_code(input.dtype)?;

        let (go_buf, go_off_sz) = self.ensure_contiguous_cuda(grad_out, OP, "grad_out")?;
        let (in_buf, in_off_sz) = self.ensure_contiguous_cuda(input, OP, "input")?;
        let (gr_buf, gr_off_sz) = self.ensure_contiguous_cuda(grid, OP, "grid")?;

        let in_numel = input.shape.checked_numel()?;
        let gr_numel = grid.shape.checked_numel()?;
        let elem_bytes = input.dtype.byte_size();
        let grad_in_f32 =
            self.pool
                .alloc_zeroed(checked_elem_bytes(in_numel, 4, OP, "grad_in_f32")?)?;
        let mut grad_grid =
            self.pool
                .alloc_zeroed(checked_elem_bytes(gr_numel, elem_bytes, OP, "grad_grid")?)?;

        let is_5d_bool = input.shape.rank() == 5;
        let in_d = input.shape.dims();
        let gr_d = grid.shape.dims();
        let (n, c, d_in, h_in, w_in, d_out, h_out, w_out) = if is_5d_bool {
            (
                in_d[0], in_d[1], in_d[2], in_d[3], in_d[4], gr_d[1], gr_d[2], gr_d[3],
            )
        } else {
            (in_d[0], in_d[1], 1, in_d[2], in_d[3], 1, gr_d[1], gr_d[2])
        };

        let spatial_work = n
            .checked_mul(d_out)
            .and_then(|v| v.checked_mul(h_out))
            .and_then(|v| v.checked_mul(w_out))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: spatial work overflow")))?;

        if spatial_work > 0 && grad_out.shape.checked_numel()? > 0 {
            let launch_grid = grid_1d(spatial_work, OP)?;
            let mut go_ptr = go_buf.device_ptr();
            let mut in_ptr = in_buf.device_ptr();
            let mut gr_ptr = gr_buf.device_ptr();
            let mut gi_ptr = grad_in_f32.device_ptr();
            let mut gg_ptr = grad_grid.device_ptr();
            let mut go_off = checked_u64(go_off_sz, OP, "go_off")?;
            let mut in_off = checked_u64(in_off_sz, OP, "inp_off")?;
            let mut gr_off = checked_u64(gr_off_sz, OP, "grid_off")?;
            let mut n_u32 = checked_u32(n, OP, "N")?;
            let mut c_u32 = checked_u32(c, OP, "C")?;
            let mut di_u32 = checked_u32(d_in, OP, "D_in")?;
            let mut hi_u32 = checked_u32(h_in, OP, "H_in")?;
            let mut wi_u32 = checked_u32(w_in, OP, "W_in")?;
            let mut do_u32 = checked_u32(d_out, OP, "D_out")?;
            let mut ho_u32 = checked_u32(h_out, OP, "H_out")?;
            let mut wo_u32 = checked_u32(w_out, OP, "W_out")?;
            let mut mode_u32 = mode;
            let mut pad_u32 = padding_mode;
            let mut ac_i32 = i32::from(align_corners);
            let mut is_5d_i32 = i32::from(is_5d_bool);

            let mut args = [
                arg_ptr(&mut go_ptr),
                arg_ptr(&mut in_ptr),
                arg_ptr(&mut gr_ptr),
                arg_ptr(&mut gi_ptr),
                arg_ptr(&mut gg_ptr),
                arg_ptr(&mut go_off),
                arg_ptr(&mut in_off),
                arg_ptr(&mut gr_off),
                arg_ptr(&mut n_u32),
                arg_ptr(&mut c_u32),
                arg_ptr(&mut di_u32),
                arg_ptr(&mut hi_u32),
                arg_ptr(&mut wi_u32),
                arg_ptr(&mut do_u32),
                arg_ptr(&mut ho_u32),
                arg_ptr(&mut wo_u32),
                arg_ptr(&mut mode_u32),
                arg_ptr(&mut pad_u32),
                arg_ptr(&mut ac_i32),
                arg_ptr(&mut is_5d_i32),
                arg_ptr(&mut dtype_code),
            ];
            // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities;
            // `args` matches `fire_cuda_wave12_grid_sample_bwd` ABI exactly.
            unsafe {
                self.launch_cached_kernel(
                    "fire_cuda_wave12_grid_sample_bwd",
                    CUDA_WAVE12_GRID_SAMPLE_SRC,
                    &[],
                    launch_grid,
                    [BLOCK_1D, 1, 1],
                    0,
                    &mut args,
                )?;
            }
        }

        let mut grad_in = if input.dtype == DType::F32 {
            grad_in_f32
        } else {
            let grad_in_typed = self.pool.alloc_zeroed(checked_elem_bytes(
                in_numel,
                elem_bytes,
                OP,
                "grad_input",
            )?)?;
            if in_numel > 0 {
                let cast_grid = grid_1d(in_numel, OP)?;
                let mut src_ptr = grad_in_f32.device_ptr();
                let mut dst_ptr = grad_in_typed.device_ptr();
                let mut n_u64 = checked_u64(in_numel, OP, "in_numel")?;
                let mut cast_args = [
                    arg_ptr(&mut src_ptr),
                    arg_ptr(&mut dst_ptr),
                    arg_ptr(&mut n_u64),
                    arg_ptr(&mut dtype_code),
                ];
                // SAFETY: `grad_in_f32` and `grad_in_typed` belong to `self.pool` with `in_numel`
                // elements; `cast_args` matches `fire_cuda_wave12_cast_f32_to_dtype` ABI exactly.
                unsafe {
                    self.launch_cached_kernel(
                        "fire_cuda_wave12_cast_f32_to_dtype",
                        CUDA_WAVE12_GRID_SAMPLE_SRC,
                        &[],
                        cast_grid,
                        [BLOCK_1D, 1, 1],
                        0,
                        &mut cast_args,
                    )?;
                }
            }
            grad_in_typed
        };

        if is_mock_cuda(self) && spatial_work > 0 && grad_out.shape.checked_numel()? > 0 {
            let h_go = cuda_view_to_cpu(grad_out)?;
            let h_in = cuda_view_to_cpu(input)?;
            let h_gr = cuda_view_to_cpu(grid)?;
            let (gi_opt, gg_opt) = run_grid_sample_backward(
                cpu_pool(),
                rebind_view(grad_out, &h_go),
                rebind_view(input, &h_in),
                rebind_view(grid, &h_gr),
                gs_mode,
                gs_pad,
                align_corners,
                true,
                true,
            )?;
            if let Some(gi) = gi_opt {
                grad_in.write_from_host_bytes(gi.as_slice())?;
            }
            if let Some(gg) = gg_opt {
                grad_grid.write_from_host_bytes(gg.as_slice())?;
            }
        }
        Ok((grad_in, grad_grid))
    }

    /// 19. 4D/5D `affine_grid` forward generator.
    pub fn run_wave12_affine_grid(
        &self,
        theta: TensorView<'_>,
        size: &[usize],
        align_corners: bool,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_affine_grid";
        let out_shape = validate_affine_grid(&theta, size)?;
        let mut dtype_code = cuda_float_dtype_code(theta.dtype)?;
        let (th_buf, th_off_sz) = self.ensure_contiguous_cuda(theta, OP, "theta")?;

        let out_numel = out_shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(out_numel, theta.dtype.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;

        let is_5d_bool = size.len() == 5;
        let (n, d, h, w) = if is_5d_bool {
            (size[0], size[2], size[3], size[4])
        } else {
            (size[0], 1, size[2], size[3])
        };
        let total_pts = n
            .checked_mul(d)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(w))
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: total_pts overflow")))?;
        if total_pts == 0 {
            return Ok(out);
        }

        let launch_grid = grid_1d(total_pts, OP)?;
        let mut th_ptr = th_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut th_off = checked_u64(th_off_sz, OP, "th_off")?;
        let mut n_u32 = checked_u32(n, OP, "N")?;
        let mut d_u32 = checked_u32(d, OP, "D")?;
        let mut h_u32 = checked_u32(h, OP, "H")?;
        let mut w_u32 = checked_u32(w, OP, "W")?;
        let mut ac_i32 = i32::from(align_corners);
        let mut is_5d_i32 = i32::from(is_5d_bool);

        let mut args = [
            arg_ptr(&mut th_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut th_off),
            arg_ptr(&mut n_u32),
            arg_ptr(&mut d_u32),
            arg_ptr(&mut h_u32),
            arg_ptr(&mut w_u32),
            arg_ptr(&mut ac_i32),
            arg_ptr(&mut is_5d_i32),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `args`
        // matches `fire_cuda_wave12_affine_grid` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_affine_grid",
                CUDA_WAVE12_GRID_SAMPLE_SRC,
                &[],
                launch_grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            let h_th = cuda_view_to_cpu(theta)?;
            let (_, cpu_out) =
                run_affine_grid(cpu_pool(), rebind_view(theta, &h_th), size, align_corners)?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }

    /// 20. 1D forward/inverse DFT along `dim` producing interleaved `Complex64` `(re, im)` pairs.
    pub fn run_wave12_fft1d(
        &self,
        x: TensorView<'_>,
        dim: usize,
        inverse: bool,
        norm_scale: f64,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_fft1d";
        let (mut input_is_real, mut dtype_code) = match x.dtype {
            DType::Complex64 => (0i32, 0i32),
            other => (1i32, cuda_float_dtype_code(other)?),
        };
        let (outer, axis_len, inner) = axis_layout(x.shape, dim, OP)?;
        let (x_buf, x_off_sz) = self.ensure_contiguous_cuda(x, OP, "x")?;
        let total = x.shape.checked_numel()?;
        let out_bytes = checked_elem_bytes(total, DType::Complex64.byte_size(), OP, "out")?;
        let mut out = self.pool.alloc_uninit(out_bytes)?;
        if total == 0 {
            return Ok(out);
        }

        let grid = grid_1d(total, OP)?;
        let mut x_ptr = x_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut x_off = checked_u64(x_off_sz, OP, "x_off")?;
        let mut outer_u64 = checked_u64(outer, OP, "outer")?;
        let mut axis_u64 = checked_u64(axis_len, OP, "axis_len")?;
        let mut inner_u64 = checked_u64(inner, OP, "inner")?;
        let mut inv_i32 = i32::from(inverse);
        let mut scale_f32 = norm_scale as f32;
        let mut args = [
            arg_ptr(&mut x_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut x_off),
            arg_ptr(&mut outer_u64),
            arg_ptr(&mut axis_u64),
            arg_ptr(&mut inner_u64),
            arg_ptr(&mut inv_i32),
            arg_ptr(&mut scale_f32),
            arg_ptr(&mut input_is_real),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with checked capacities and `args` matches
        // `fire_cuda_wave12_fft1d` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_fft1d",
                CUDA_WAVE12_FFT_SPMM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if is_mock_cuda(self) {
            mock_fft1d(
                x_buf.as_buf(),
                x_off_sz,
                (outer, axis_len, inner),
                x.dtype,
                inverse,
                norm_scale,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// 21. CSR Sparse Matrix-Matrix Multiplication `Y [m, n] = A_csr [m, k] @ rhs [k, n]`.
    #[allow(clippy::too_many_arguments)]
    pub fn run_wave12_csr_spmm(
        &self,
        crow_indices: TensorView<'_>,
        col_indices: TensorView<'_>,
        values: TensorView<'_>,
        rhs: TensorView<'_>,
        m: usize,
        k: usize,
        n: usize,
    ) -> FireResult<CudaBuffer> {
        const OP: &str = "run_wave12_csr_spmm";
        if values.dtype != rhs.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: values dtype {} does not match rhs dtype {}",
                values.dtype, rhs.dtype
            )));
        }
        let mut dtype_code = cuda_float_dtype_code(values.dtype)?;
        let mut crow_is_i64 = index_is_i64(crow_indices.dtype, OP, "crow_indices")?;
        let mut col_is_i64 = index_is_i64(col_indices.dtype, OP, "col_indices")?;

        let expected_crow = m
            .checked_add(1)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m + 1 overflow")))?;
        if crow_indices.shape.rank() != 1 || crow_indices.shape.dims()[0] != expected_crow {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 1-D crow_indices of len {expected_crow}, got {}",
                crow_indices.shape
            )));
        }
        if col_indices.shape.rank() != 1 || values.shape.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: col_indices ({}) and values ({}) must be 1-D",
                col_indices.shape, values.shape
            )));
        }
        let nnz = values.shape.dims()[0];
        if col_indices.shape.dims()[0] != nnz {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: col_indices len ({}) does not match values len ({nnz})",
                col_indices.shape.dims()[0]
            )));
        }
        if rhs.shape.dims() != [k, n] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected rhs shape [{k}, {n}], got {}",
                rhs.shape
            )));
        }

        let (crow_buf, crow_off_sz) = self.ensure_contiguous_cuda(crow_indices, OP, "crow")?;
        let (col_buf, col_off_sz) = self.ensure_contiguous_cuda(col_indices, OP, "col")?;
        let (val_buf, val_off_sz) = self.ensure_contiguous_cuda(values, OP, "values")?;
        let (rhs_buf, rhs_off_sz) = self.ensure_contiguous_cuda(rhs, OP, "rhs")?;

        let out_numel = m
            .checked_mul(n)
            .ok_or_else(|| FireError::InvalidArgument(format!("{OP}: m * n overflow")))?;
        let out_bytes = checked_elem_bytes(out_numel, values.dtype.byte_size(), OP, "out")?;
        if out_numel == 0 || k == 0 || nnz == 0 {
            validate_host_csr_indices(
                crow_buf.as_buf(),
                crow_off_sz,
                crow_indices.dtype,
                col_buf.as_buf(),
                col_off_sz,
                col_indices.dtype,
                m,
                k,
                nnz,
                OP,
            )?;
            return self.pool.alloc_zeroed(out_bytes);
        }

        let mut out = self.pool.alloc_uninit(out_bytes)?;
        let err_flag = self.pool.alloc_zeroed(4)?;
        let grid = grid_1d(out_numel, OP)?;
        let mut crow_ptr = crow_buf.device_ptr();
        let mut col_ptr = col_buf.device_ptr();
        let mut val_ptr = val_buf.device_ptr();
        let mut rhs_ptr = rhs_buf.device_ptr();
        let mut out_ptr = out.device_ptr();
        let mut err_ptr = err_flag.device_ptr();
        let mut crow_off = checked_u64(crow_off_sz, OP, "crow_off")?;
        let mut col_off = checked_u64(col_off_sz, OP, "col_off")?;
        let mut val_off = checked_u64(val_off_sz, OP, "val_off")?;
        let mut rhs_off = checked_u64(rhs_off_sz, OP, "rhs_off")?;
        let mut m_u64 = checked_u64(m, OP, "m")?;
        let mut k_u64 = checked_u64(k, OP, "k")?;
        let mut n_u64 = checked_u64(n, OP, "n")?;
        let mut nnz_u64 = checked_u64(nnz, OP, "nnz")?;
        let mut args = [
            arg_ptr(&mut crow_ptr),
            arg_ptr(&mut col_ptr),
            arg_ptr(&mut val_ptr),
            arg_ptr(&mut rhs_ptr),
            arg_ptr(&mut out_ptr),
            arg_ptr(&mut err_ptr),
            arg_ptr(&mut crow_off),
            arg_ptr(&mut col_off),
            arg_ptr(&mut val_off),
            arg_ptr(&mut rhs_off),
            arg_ptr(&mut m_u64),
            arg_ptr(&mut k_u64),
            arg_ptr(&mut n_u64),
            arg_ptr(&mut nnz_u64),
            arg_ptr(&mut crow_is_i64),
            arg_ptr(&mut col_is_i64),
            arg_ptr(&mut dtype_code),
        ];
        // SAFETY: All buffers belong to `self.pool` with validated shapes and capacities; `err_flag`
        // is a 4-byte zeroed device word; `args` matches `fire_cuda_wave12_csr_spmm` ABI exactly.
        unsafe {
            self.launch_cached_kernel(
                "fire_cuda_wave12_csr_spmm",
                CUDA_WAVE12_FFT_SPMM_SRC,
                &[],
                grid,
                [BLOCK_1D, 1, 1],
                0,
                &mut args,
            )?;
        }
        if !is_mock_cuda(self) {
            let raw = err_flag.read_to_host_bytes()?;
            if raw.len() >= 4 {
                let flags = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
                if (flags & 1u32) != 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "{OP}: invalid CSR crow_indices (must satisfy crow[0] == 0, non-decreasing, and crow[{m}] == {nnz})"
                    )));
                }
                if (flags & 2u32) != 0 {
                    return Err(FireError::OutOfBounds(format!(
                        "{OP}: CSR col_indices contains index out of bounds for K={k}"
                    )));
                }
            }
        } else {
            validate_host_csr_indices(
                crow_buf.as_buf(),
                crow_off_sz,
                crow_indices.dtype,
                col_buf.as_buf(),
                col_off_sz,
                col_indices.dtype,
                m,
                k,
                nnz,
                OP,
            )?;
            let h_crow = cuda_view_to_cpu(crow_indices)?;
            let h_col = cuda_view_to_cpu(col_indices)?;
            let h_val = cuda_view_to_cpu(values)?;
            let h_rhs = cuda_view_to_cpu(rhs)?;
            let cpu_out = cpu_csr_spmm(
                cpu_pool(),
                rebind_view(crow_indices, &h_crow),
                rebind_view(col_indices, &h_col),
                rebind_view(values, &h_val),
                rebind_view(rhs, &h_rhs),
                m,
                k,
                n,
            )?;
            out.write_from_host_bytes(cpu_out.as_slice())?;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::ops_dispatch::{mock_cuda_launch_count, new_mock_cuda_context};
    use crate::StorageBuffer;
    use fire_types::{Shape, Strides};

    fn make_cuda_storage(
        ctx: &crate::cuda::CudaContext,
        shape: &Shape,
        dtype: DType,
    ) -> StorageBuffer {
        let bytes = shape.numel() * dtype.byte_size();
        StorageBuffer::Cuda(ctx.alloc_zeroed(bytes).expect("alloc cuda storage"))
    }

    fn view<'a>(
        buf: &'a StorageBuffer,
        shape: &'a Shape,
        strides: &'a Strides,
        dtype: DType,
    ) -> TensorView<'a> {
        TensorView {
            buf,
            shape,
            strides,
            offset: 0,
            dtype,
        }
    }

    #[test]
    fn all_21_wave12_cuda_dispatch_methods_compile_and_launch_on_mock_context() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let before_launches = mock_cuda_launch_count();

        let s_2x4 = Shape::new(&[2, 4]);
        let st_2x4 = Strides::contiguous(&s_2x4);
        let s_2 = Shape::new(&[2]);
        let st_2 = Strides::contiguous(&s_2);

        let x_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::F32);
        let y_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::F32);
        let z_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::F32);
        let red_2 = make_cuda_storage(&ctx, &s_2, DType::F32);
        let idx_2x4 = make_cuda_storage(&ctx, &s_2x4, DType::I32);

        // 1 & 2. logsumexp fwd & bwd
        let lse = ctx
            .run_wave12_logsumexp_fwd(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, false)
            .expect("logsumexp_fwd");
        assert_eq!(lse.len(), 2 * 4);
        let lse_gx = ctx
            .run_wave12_logsumexp_bwd(
                view(&red_2, &s_2, &st_2, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&red_2, &s_2, &st_2, DType::F32),
                1,
            )
            .expect("logsumexp_bwd");
        assert_eq!(lse_gx.len(), 8 * 4);

        // 3 & 4. amax/amin fwd & bwd
        let amax = ctx
            .run_wave12_amax_amin_fwd(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, false, true)
            .expect("amax_fwd");
        assert_eq!(amax.len(), 2 * 4);
        let amax_gx = ctx
            .run_wave12_amax_amin_bwd(
                view(&red_2, &s_2, &st_2, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&red_2, &s_2, &st_2, DType::F32),
                1,
            )
            .expect("amax_bwd");
        assert_eq!(amax_gx.len(), 8 * 4);

        // 5. nan_reduce
        let nanmean = ctx
            .run_wave12_nan_reduce(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, true)
            .expect("nan_reduce");
        assert_eq!(nanmean.len(), 2 * 4);

        // 6 & 7. prod fwd & bwd
        let prod = ctx
            .run_wave12_prod_fwd(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, false)
            .expect("prod_fwd");
        assert_eq!(prod.len(), 2 * 4);
        let prod_gx = ctx
            .run_wave12_prod_bwd(
                view(&red_2, &s_2, &st_2, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                1,
            )
            .expect("prod_bwd");
        assert_eq!(prod_gx.len(), 8 * 4);

        // 8. addcmul / addcdiv
        let acm = ctx
            .run_wave12_addcmul_addcdiv(
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&z_2x4, &s_2x4, &st_2x4, DType::F32),
                0.5,
                false,
            )
            .expect("addcmul");
        assert_eq!(acm.len(), 8 * 4);

        // 9. predicates (isnan -> Bool, nan_to_num -> F32)
        let pred_bool = ctx
            .run_wave12_predicates(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 0, 0.0, 1.0, -1.0)
            .expect("pred_isnan");
        assert_eq!(pred_bool.len(), 8);
        let pred_ntn = ctx
            .run_wave12_predicates(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 5, 0.0, 1e9, -1e9)
            .expect("pred_nan_to_num");
        assert_eq!(pred_ntn.len(), 8 * 4);

        // 10 & 11. scatter_reduce fwd & bwd
        let sr = ctx
            .run_wave12_scatter_reduce_fwd(
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                1,
                view(&idx_2x4, &s_2x4, &st_2x4, DType::I32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                0,
                true,
            )
            .expect("scatter_reduce_fwd");
        assert_eq!(sr.len(), 8 * 4);
        let (sr_gd, sr_gs) = ctx
            .run_wave12_scatter_reduce_bwd(
                view(&z_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                1,
                view(&idx_2x4, &s_2x4, &st_2x4, DType::I32),
                view(&y_2x4, &s_2x4, &st_2x4, DType::F32),
                2,
                true,
            )
            .expect("scatter_reduce_bwd");
        assert_eq!(sr_gd.len(), 8 * 4);
        assert_eq!(sr_gs.len(), 8 * 4);

        // 12 & 13. segment_reduce fwd & bwd
        let s_seg_len = Shape::new(&[1]);
        let st_seg_len = Strides::contiguous(&s_seg_len);
        let seg_lens = StorageBuffer::Cuda(
            ctx.alloc_from_bytes(&2i32.to_le_bytes())
                .expect("alloc seg_lens"),
        );
        let s_1x4 = Shape::new(&[1, 4]);
        let st_1x4 = Strides::contiguous(&s_1x4);
        let seg_out_s = make_cuda_storage(&ctx, &s_1x4, DType::F32);
        let seg_f = ctx
            .run_wave12_segment_reduce_fwd(
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&seg_lens, &s_seg_len, &st_seg_len, DType::I32),
                0,
                None,
            )
            .expect("segment_reduce_fwd");
        assert_eq!(seg_f.len(), 4 * 4);
        let seg_b = ctx
            .run_wave12_segment_reduce_bwd(
                view(&seg_out_s, &s_1x4, &st_1x4, DType::F32),
                view(&seg_out_s, &s_1x4, &st_1x4, DType::F32),
                view(&x_2x4, &s_2x4, &st_2x4, DType::F32),
                view(&seg_lens, &s_seg_len, &st_seg_len, DType::I32),
                1,
            )
            .expect("segment_reduce_bwd");
        assert_eq!(seg_b.len(), 8 * 4);

        // 14. order_stats
        let (os_v, os_i) = ctx
            .run_wave12_order_stats(view(&x_2x4, &s_2x4, &st_2x4, DType::F32), 1, 0, 0.0)
            .expect("order_stats");
        assert_eq!(os_v.len(), 2 * 4);
        assert_eq!(os_i.len(), 2 * 8);

        // 15. conv3d_fwd
        let s_c3_in = Shape::new(&[1, 2, 3, 3, 3]);
        let st_c3_in = Strides::contiguous(&s_c3_in);
        let s_c3_w = Shape::new(&[2, 2, 2, 2, 2]);
        let st_c3_w = Strides::contiguous(&s_c3_w);
        let c3_in = make_cuda_storage(&ctx, &s_c3_in, DType::F32);
        let c3_w = make_cuda_storage(&ctx, &s_c3_w, DType::F32);
        let c3_out = ctx
            .run_wave12_conv3d_fwd(
                view(&c3_in, &s_c3_in, &st_c3_in, DType::F32),
                view(&c3_w, &s_c3_w, &st_c3_w, DType::F32),
                Some(view(&red_2, &s_2, &st_2, DType::F32)),
                [1, 1, 1],
                [0, 0, 0],
                [1, 1, 1],
                1,
            )
            .expect("conv3d_fwd");
        assert_eq!(c3_out.len(), 2 * 2 * 2 * 2 * 4);

        // 16. conv_transpose2d_fwd
        let s_ct_in = Shape::new(&[1, 2, 3, 3]);
        let st_ct_in = Strides::contiguous(&s_ct_in);
        let s_ct_w = Shape::new(&[2, 2, 2, 2]);
        let st_ct_w = Strides::contiguous(&s_ct_w);
        let ct_in = make_cuda_storage(&ctx, &s_ct_in, DType::F32);
        let ct_w = make_cuda_storage(&ctx, &s_ct_w, DType::F32);
        let ct_out = ctx
            .run_wave12_conv_transpose2d_fwd(
                view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
                view(&ct_w, &s_ct_w, &st_ct_w, DType::F32),
                None,
                [1, 1],
                [0, 0],
                [0, 0],
                [1, 1],
                1,
            )
            .expect("conv_transpose2d_fwd");
        assert_eq!(ct_out.len(), 2 * 4 * 4 * 4);

        // 17, 18, 19. grid_sample fwd & bwd + affine_grid
        let s_gs_grid = Shape::new(&[1, 2, 2, 2]);
        let st_gs_grid = Strides::contiguous(&s_gs_grid);
        let gs_grid = make_cuda_storage(&ctx, &s_gs_grid, DType::F32);
        let gs_fwd = ctx
            .run_wave12_grid_sample_fwd(
                view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
                view(&gs_grid, &s_gs_grid, &st_gs_grid, DType::F32),
                0,
                0,
                false,
            )
            .expect("grid_sample_fwd");
        assert_eq!(gs_fwd.len(), 2 * 2 * 2 * 4);

        let s_gs_go = Shape::new(&[1, 2, 2, 2]);
        let st_gs_go = Strides::contiguous(&s_gs_go);
        let gs_go = make_cuda_storage(&ctx, &s_gs_go, DType::F32);
        let (gs_gi, gs_gg) = ctx
            .run_wave12_grid_sample_bwd(
                view(&gs_go, &s_gs_go, &st_gs_go, DType::F32),
                view(&ct_in, &s_ct_in, &st_ct_in, DType::F32),
                view(&gs_grid, &s_gs_grid, &st_gs_grid, DType::F32),
                0,
                1,
                true,
            )
            .expect("grid_sample_bwd");
        assert_eq!(gs_gi.len(), 2 * 3 * 3 * 4);
        assert_eq!(gs_gg.len(), 2 * 2 * 2 * 4);

        let s_theta = Shape::new(&[1, 2, 3]);
        let st_theta = Strides::contiguous(&s_theta);
        let theta = make_cuda_storage(&ctx, &s_theta, DType::F32);
        let ag_out = ctx
            .run_wave12_affine_grid(
                view(&theta, &s_theta, &st_theta, DType::F32),
                &[1, 2, 3, 4],
                false,
            )
            .expect("affine_grid");
        assert_eq!(ag_out.len(), 3 * 4 * 2 * 4);

        // 20. fft1d
        let c64_in = make_cuda_storage(&ctx, &s_2x4, DType::Complex64);
        let fft_out = ctx
            .run_wave12_fft1d(
                view(&c64_in, &s_2x4, &st_2x4, DType::Complex64),
                1,
                false,
                1.0,
            )
            .expect("fft1d");
        assert_eq!(fft_out.len(), 8 * 8);

        // 21. csr_spmm
        let s_crow = Shape::new(&[3]);
        let st_crow = Strides::contiguous(&s_crow);
        let s_nnz = Shape::new(&[2]);
        let st_nnz = Strides::contiguous(&s_nnz);
        let s_rhs = Shape::new(&[4, 3]);
        let st_rhs = Strides::contiguous(&s_rhs);
        let crow_bytes: Vec<u8> = [0i32, 1, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let crow = StorageBuffer::Cuda(ctx.alloc_from_bytes(&crow_bytes).expect("alloc crow"));
        let col = make_cuda_storage(&ctx, &s_nnz, DType::I32);
        let vals = make_cuda_storage(&ctx, &s_nnz, DType::F32);
        let rhs = make_cuda_storage(&ctx, &s_rhs, DType::F32);
        let spmm_out = ctx
            .run_wave12_csr_spmm(
                view(&crow, &s_crow, &st_crow, DType::I32),
                view(&col, &s_nnz, &st_nnz, DType::I32),
                view(&vals, &s_nnz, &st_nnz, DType::F32),
                view(&rhs, &s_rhs, &st_rhs, DType::F32),
                2,
                4,
                3,
            )
            .expect("csr_spmm");
        assert_eq!(spmm_out.len(), 2 * 3 * 4);

        let after_launches = mock_cuda_launch_count();
        assert!(
            after_launches >= before_launches + 22,
            "expected at least 22 kernel launches across all 21 Wave 12 methods, got {}",
            after_launches - before_launches
        );
    }

    #[test]
    fn wave13_cuda_wave12_extended_int_dtypes_execute_natively() {
        let ctx = new_mock_cuda_context(0).expect("mock cuda ctx");
        let s = Shape::new(&[2, 3]);
        let st = Strides::contiguous(&s);

        let i16_bytes: Vec<u8> = [-4i16, 2, 7, -1, 5, 3]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u16_bytes: Vec<u8> = [2u16, 4, 6, 1, 3, 5]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u32_bytes: Vec<u8> = [2u32, 3, 5, 10, 20, 30]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let u64_bytes: Vec<u8> = [3u64, 5, 7, 2, 4, 6]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        for (dt, raw) in [
            (DType::I16, i16_bytes),
            (DType::U16, u16_bytes),
            (DType::U32, u32_bytes),
            (DType::U64, u64_bytes),
        ] {
            let buf = StorageBuffer::Cuda(ctx.alloc_from_bytes(&raw).expect("alloc"));
            let v = view(&buf, &s, &st, dt);

            let isfinite = ctx
                .run_wave12_predicates(v, 2, 0.0, 0.0, 0.0)
                .expect("isfinite");
            assert_eq!(isfinite.read_to_host_bytes().expect("d2h"), vec![1u8; 6]);

            let isnan = ctx
                .run_wave12_predicates(v, 0, 0.0, 0.0, 0.0)
                .expect("isnan");
            assert_eq!(isnan.read_to_host_bytes().expect("d2h"), vec![0u8; 6]);

            let ntn = ctx
                .run_wave12_predicates(v, 5, 0.0, 1.0, -1.0)
                .expect("nan_to_num");
            assert_eq!(ntn.read_to_host_bytes().expect("d2h"), raw);

            let amax = ctx
                .run_wave12_amax_amin_fwd(v, 1, false, true)
                .expect("amax");
            assert_eq!(amax.len(), 2 * dt.byte_size());

            let amin = ctx
                .run_wave12_amax_amin_fwd(v, 1, false, false)
                .expect("amin");
            assert_eq!(amin.len(), 2 * dt.byte_size());

            let nansum = ctx.run_wave12_nan_reduce(v, 1, false).expect("nansum");
            assert_eq!(nansum.len(), 2 * dt.byte_size());

            let prod = ctx.run_wave12_prod_fwd(v, 1, false).expect("prod");
            assert_eq!(prod.len(), 2 * dt.byte_size());
        }
    }
}
