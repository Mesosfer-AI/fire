//! Native differentiable FP8 linear (`fp8_linear`) and joint QKV projection (`fp8_qkv_linear`).
//!
//! Uses dynamic tensorwise FP8 quantization (`F8E4M3Fn` in forward, `F8E5M2` for upstream
//! gradients in backward) with cuBLASLt / device-scale `scaled_mm`. Autograd nodes strip input
//! storage on graph edges and retain only 1-byte transposed FP8 tensors plus scalar inverse
//! scales needed by the active backward branches.

mod linear_op;
mod qkv_linear_op;

#[cfg(test)]
mod tests;

use fire_backend::StorageBuffer;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::SavedTensor;
use crate::tensor::Tensor;

#[inline]
pub(super) fn is_fp8_linear_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::BF16 | DType::F16)
}

pub(super) fn checked_leading_rows(op: &str, leading: &[usize]) -> FireResult<usize> {
    leading.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim).ok_or_else(|| {
            FireError::InvalidArgument(format!("{op} leading dimension product overflow"))
        })
    })
}

pub(super) fn make_out_shape(leading: &[usize], last_dim: usize) -> Shape {
    let mut dims = Vec::with_capacity(leading.len() + 1);
    dims.extend_from_slice(leading);
    dims.push(last_dim);
    Shape::from(dims)
}

pub(super) fn check_version(
    saved: Option<usize>,
    edge: &Tensor,
    op: &str,
    label: &str,
) -> FireResult<()> {
    if let (Some(sv), Some(cur)) = (saved, edge.try_storage_version()) {
        if cur != sv {
            return Err(FireError::VersionMismatch(format!(
                "{op} {label} tensor was modified in place (saved version {sv}, current version {cur})"
            )));
        }
    }
    Ok(())
}

pub(super) fn require_saved<'a>(
    saved: &'a Option<SavedTensor>,
    node: &str,
    label: &str,
) -> FireResult<&'a Tensor> {
    saved
        .as_ref()
        .ok_or_else(|| FireError::BackendError(format!("Missing saved {label} in {node}")))?
        .check_and_get()
}

pub(super) fn scaled_mm_buf(
    a: &Tensor,
    b: &Tensor,
    scale_a: &Tensor,
    scale_b: &Tensor,
    bias: Option<&Tensor>,
    out_dtype: DType,
    use_fast_accum: bool,
) -> FireResult<StorageBuffer> {
    match bias {
        Some(bi) => Tensor::with_views(&[a, b, scale_a, scale_b, bi], |v| {
            fire_backend::run_scaled_mm_device_scales(
                v[0],
                v[1],
                v[2],
                v[3],
                Some(v[4]),
                out_dtype,
                use_fast_accum,
            )
        }),
        None => Tensor::with_views(&[a, b, scale_a, scale_b], |v| {
            fire_backend::run_scaled_mm_device_scales(
                v[0],
                v[1],
                v[2],
                v[3],
                None,
                out_dtype,
                use_fast_accum,
            )
        }),
    }
}

pub(super) struct QuantizedForwardPair {
    pub(super) in_q: Tensor,
    pub(super) in_t: Option<Tensor>,
    pub(super) in_inv: Tensor,
    pub(super) w_q: Tensor,
    pub(super) w_t: Option<Tensor>,
    pub(super) w_inv: Tensor,
}

pub(super) fn quantize_pair_e4m3(
    x_2d: &Tensor,
    w_2d: &Tensor,
    rows: usize,
    k: usize,
    n: usize,
    need_in_t: bool,
    need_w_t: bool,
) -> FireResult<QuantizedForwardPair> {
    if matches!(x_2d.device(), Device::Cuda(_)) {
        let (in_q_buf, in_t_opt, in_inv_buf, w_q_buf, w_t_opt, w_inv_buf) =
            Tensor::with_two_views(x_2d, w_2d, |vx, vw| {
                fire_backend::run_fp8_quantize_pair_cuda(
                    vx,
                    vw,
                    DType::F8E4M3Fn,
                    need_in_t,
                    need_w_t,
                )
            })?;
        let in_q = Tensor::from_storage_buffer(in_q_buf, Shape::new(&[rows, k]), DType::F8E4M3Fn);
        let in_t = if need_in_t {
            let buf = in_t_opt.ok_or_else(|| {
                FireError::BackendError(
                    "run_fp8_quantize_pair_cuda omitted requested input transpose".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                Shape::new(&[k, rows]),
                DType::F8E4M3Fn,
            ))
        } else {
            None
        };
        let in_inv = Tensor::from_storage_buffer(in_inv_buf, Shape::new(&[1]), DType::F32);
        let w_q = Tensor::from_storage_buffer(w_q_buf, Shape::new(&[n, k]), DType::F8E4M3Fn);
        let w_t = if need_w_t {
            let buf = w_t_opt.ok_or_else(|| {
                FireError::BackendError(
                    "run_fp8_quantize_pair_cuda omitted requested weight transpose".into(),
                )
            })?;
            Some(Tensor::from_storage_buffer(
                buf,
                Shape::new(&[k, n]),
                DType::F8E4M3Fn,
            ))
        } else {
            None
        };
        let w_inv = Tensor::from_storage_buffer(w_inv_buf, Shape::new(&[1]), DType::F32);
        Ok(QuantizedForwardPair {
            in_q,
            in_t,
            in_inv,
            w_q,
            w_t,
            w_inv,
        })
    } else {
        let (in_q, in_inv) = x_2d.fp8_quantize(DType::F8E4M3Fn, false)?;
        let (w_q, w_inv) = w_2d.fp8_quantize(DType::F8E4M3Fn, false)?;
        let in_t = if need_in_t {
            Some(in_q.transpose(0, 1)?.contiguous()?)
        } else {
            None
        };
        let w_t = if need_w_t {
            Some(w_q.transpose(0, 1)?.contiguous()?)
        } else {
            None
        };
        Ok(QuantizedForwardPair {
            in_q,
            in_t,
            in_inv,
            w_q,
            w_t,
            w_inv,
        })
    }
}

pub(super) fn quantize_grad_e5m2(
    go_2d: &Tensor,
    rows: usize,
    cols: usize,
    need_row: bool,
    need_t: bool,
) -> FireResult<(Option<Tensor>, Option<Tensor>, Tensor)> {
    if matches!(go_2d.device(), Device::Cuda(_)) {
        if need_row && need_t {
            let (q_buf, t_buf, inv_buf) =
                go_2d.with_view(|v| fire_backend::run_fp8_quantize_dual_cuda(v, DType::F8E5M2))?;
            let q = Tensor::from_storage_buffer(q_buf, Shape::new(&[rows, cols]), DType::F8E5M2);
            let t = Tensor::from_storage_buffer(t_buf, Shape::new(&[cols, rows]), DType::F8E5M2);
            let inv = Tensor::from_storage_buffer(inv_buf, Shape::new(&[1]), DType::F32);
            Ok((Some(q), Some(t), inv))
        } else if need_row {
            let (q, inv) = go_2d.fp8_quantize(DType::F8E5M2, false)?;
            Ok((Some(q), None, inv))
        } else {
            let (t, inv) = go_2d.fp8_quantize(DType::F8E5M2, true)?;
            Ok((None, Some(t), inv))
        }
    } else if need_row && need_t {
        let (q, inv) = go_2d.fp8_quantize(DType::F8E5M2, false)?;
        let t = q.transpose(0, 1)?.contiguous()?;
        Ok((Some(q), Some(t), inv))
    } else if need_row {
        let (q, inv) = go_2d.fp8_quantize(DType::F8E5M2, false)?;
        Ok((Some(q), None, inv))
    } else {
        let (t, inv) = go_2d.fp8_quantize(DType::F8E5M2, true)?;
        Ok((None, Some(t), inv))
    }
}
