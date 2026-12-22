//! Fused half-split RoPE + unweighted RMSNorm + scale forward/backward (single and dual QK)
//! and 1-launch QKV last-dim split/pack CUDA kernels.

mod qk_rope_pos;
mod qk_rope_qkv_pack;
mod single_rope_rms;
#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) use qk_rope_qkv_pack::{CUDA_QKV_SPLIT_PACK_SRC, CUDA_QK_ROPE_RMS_NORM_SRC};

use fire_types::{FireError, FireResult};

use super::mock_math::{load_float_elem, read_f32_le, store_float_elem, write_f32_le};
use crate::cuda::pool::CudaBuffer;
use crate::TensorView;

pub(crate) fn resolve_rope_cos_sin_4d_strides(
    x_dims: &[usize; 4],
    cs: &TensorView<'_>,
    op: &str,
    label: &str,
) -> FireResult<[usize; 4]> {
    let half = x_dims[3] / 2;
    let rank = cs.shape.rank();
    if rank == 0 || rank > 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' must have rank 1..=4, got {}",
            cs.shape
        )));
    }
    let cs_dims = cs.shape.dims();
    let cs_strides = cs.strides.as_slice();
    if cs_dims[rank - 1] != half {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: '{label}' last dim ({}) must equal head_dim/2 ({half})",
            cs_dims[rank - 1]
        )));
    }
    let mut out = [0usize; 4];
    out[3] = if half <= 1 { 0 } else { cs_strides[rank - 1] };
    let pad = 4 - rank;
    for ax in 0..3 {
        if ax < pad {
            out[ax] = 0;
        } else {
            let cs_ax = ax - pad;
            let cd = cs_dims[cs_ax];
            if cd == 1 {
                out[ax] = 0;
            } else if cd == x_dims[ax] {
                out[ax] = cs_strides[cs_ax];
            } else {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: '{label}' shape {} cannot broadcast to [{}, {}, {}, {half}]",
                    cs.shape, x_dims[0], x_dims[1], x_dims[2]
                )));
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn mock_rope_rms_norm_fwd_one(
    x_buf: &CudaBuffer,
    x: &TensorView<'_>,
    cos_bytes: &[u8],
    cos_off: usize,
    c_st: [usize; 4],
    sin_bytes: &[u8],
    sin_off: usize,
    s_st: [usize; 4],
    dims: [usize; 4],
    eps: f32,
    scale: f32,
    sin_sign: f32,
    dtype_code: i32,
    out: &mut CudaBuffer,
    rstd: &mut CudaBuffer,
) -> FireResult<()> {
    let rows = dims[0] * dims[1] * dims[2];
    let dim = dims[3];
    let half = dim / 2;
    let x_bytes = x_buf.read_to_host_bytes()?;
    let x_st = x.strides.as_slice();
    let eb = x.dtype.byte_size();
    let mut out_host = vec![0u8; rows * dim * eb];
    let mut rstd_host = vec![0u8; rows * 4];
    let mut rot = vec![0.0f32; dim];

    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let row = (i0 * dims[1] + i1) * dims[2] + i2;
                let x_base = x.offset + i0 * x_st[0] + i1 * x_st[1] + i2 * x_st[2];
                let c_base = cos_off + i0 * c_st[0] + i1 * c_st[1] + i2 * c_st[2];
                let s_base = sin_off + i0 * s_st[0] + i1 * s_st[1] + i2 * s_st[2];
                let mut sq = 0.0f32;
                for k in 0..half {
                    let x1 = load_float_elem(&x_bytes, x_base + k * x_st[3], dtype_code);
                    let x2 = load_float_elem(&x_bytes, x_base + (k + half) * x_st[3], dtype_code);
                    let c = load_float_elem(cos_bytes, c_base + k * c_st[3], dtype_code);
                    let s = load_float_elem(sin_bytes, s_base + k * s_st[3], dtype_code) * sin_sign;
                    let r1 = x1 * c + x2 * s;
                    let r2 = -x1 * s + x2 * c;
                    rot[k] = r1;
                    rot[k + half] = r2;
                    sq += r1 * r1 + r2 * r2;
                }
                let r = 1.0f32 / (sq / (dim as f32) + eps).sqrt();
                write_f32_le(&mut rstd_host, row, r);
                let eff = r * scale;
                let out_base = row * dim;
                for (j, &rj) in rot.iter().enumerate() {
                    store_float_elem(&mut out_host, out_base + j, dtype_code, rj * eff);
                }
            }
        }
    }
    out.write_from_host_bytes(&out_host)?;
    rstd.write_from_host_bytes(&rstd_host)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mock_rope_rms_norm_bwd_one(
    go_buf: &CudaBuffer,
    grad_out: &TensorView<'_>,
    y_buf: &CudaBuffer,
    y: &TensorView<'_>,
    rstd_buf: &CudaBuffer,
    rstd_off: usize,
    cos_bytes: &[u8],
    cos_off: usize,
    c_st: [usize; 4],
    sin_bytes: &[u8],
    sin_off: usize,
    s_st: [usize; 4],
    dims: [usize; 4],
    scale: f32,
    sin_sign: f32,
    dtype_code: i32,
    grad_x: &mut CudaBuffer,
) -> FireResult<()> {
    let rows = dims[0] * dims[1] * dims[2];
    let dim = dims[3];
    let half = dim / 2;
    let eb = y.dtype.byte_size();
    let mut gx_host = vec![0u8; rows * dim * eb];
    let inv_scale = 1.0f32 / scale;
    if scale == 0.0 || !inv_scale.is_finite() || rows == 0 {
        grad_x.write_from_host_bytes(&gx_host)?;
        return Ok(());
    }
    let go_bytes = go_buf.read_to_host_bytes()?;
    let y_bytes = y_buf.read_to_host_bytes()?;
    let rstd_bytes = rstd_buf.read_to_host_bytes()?;
    let go_st = grad_out.strides.as_slice();
    let y_st = y.strides.as_slice();

    for i0 in 0..dims[0] {
        for i1 in 0..dims[1] {
            for i2 in 0..dims[2] {
                let row = (i0 * dims[1] + i1) * dims[2] + i2;
                let go_base = grad_out.offset + i0 * go_st[0] + i1 * go_st[1] + i2 * go_st[2];
                let y_base = y.offset + i0 * y_st[0] + i1 * y_st[1] + i2 * y_st[2];
                let c_base = cos_off + i0 * c_st[0] + i1 * c_st[1] + i2 * c_st[2];
                let s_base = sin_off + i0 * s_st[0] + i1 * s_st[1] + i2 * s_st[2];
                let mut dot = 0.0f32;
                for j in 0..dim {
                    let uj =
                        load_float_elem(&y_bytes, y_base + j * y_st[3], dtype_code) * inv_scale;
                    let gyj = load_float_elem(&go_bytes, go_base + j * go_st[3], dtype_code);
                    dot += gyj * uj;
                }
                let delta = dot / (dim as f32);
                let sr = scale * read_f32_le(&rstd_bytes, rstd_off + row);
                let gx_base = row * dim;
                for k in 0..half {
                    let u1 =
                        load_float_elem(&y_bytes, y_base + k * y_st[3], dtype_code) * inv_scale;
                    let u2 = load_float_elem(&y_bytes, y_base + (k + half) * y_st[3], dtype_code)
                        * inv_scale;
                    let gy1 = load_float_elem(&go_bytes, go_base + k * go_st[3], dtype_code);
                    let gy2 =
                        load_float_elem(&go_bytes, go_base + (k + half) * go_st[3], dtype_code);
                    let gr1 = sr * (gy1 - u1 * delta);
                    let gr2 = sr * (gy2 - u2 * delta);
                    let c = load_float_elem(cos_bytes, c_base + k * c_st[3], dtype_code);
                    let s = load_float_elem(sin_bytes, s_base + k * s_st[3], dtype_code) * sin_sign;
                    store_float_elem(&mut gx_host, gx_base + k, dtype_code, gr1 * c - gr2 * s);
                    store_float_elem(
                        &mut gx_host,
                        gx_base + k + half,
                        dtype_code,
                        gr1 * s + gr2 * c,
                    );
                }
            }
        }
    }
    grad_x.write_from_host_bytes(&gx_host)?;
    Ok(())
}
