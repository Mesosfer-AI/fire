//! Differentiable scaled dot-product attention (`sdpa`, `sdpa_ext`) with tiled `O(T)` Flash-style backward.

use std::sync::Arc;

use fire_backend::SdpaOpts;
use fire_types::{DType, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::autocast_low_precision;
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

type SdpaSavedState = (
    Tensor,
    Tensor,
    Tensor,
    SavedTensor,
    SavedTensor,
    SavedTensor,
    SavedTensor,
    SavedTensor,
);

struct SdpaExtBackward {
    state: SavedSlot<SdpaSavedState>,
    opts: SdpaOpts,
}

impl GradNode for SdpaExtBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(q, k, v, _, _, _, _, _)| vec![q.clone(), k.clone(), v.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (q_orig, k_orig, v_orig, saved_q, saved_k, saved_v, saved_out, saved_lse) =
            self.state.get()?;
        let q = saved_q.check_and_get()?;
        let k = saved_k.check_and_get()?;
        let v = saved_v.check_and_get()?;
        let out = saved_out.check_and_get()?;
        let lse = saved_lse.check_and_get()?;

        let (dq_buf, dk_buf, dv_buf) =
            Tensor::with_views(&[grad_output, q, k, v, out, lse], |views| {
                fire_backend::run_sdpa_ext_backward(
                    views[0], views[1], views[2], views[3], views[4], views[5], self.opts,
                )
            })?;

        let dq = q_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dq_buf, q.shape().clone(), q.dtype()));
        let dk = k_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dk_buf, k.shape().clone(), k.dtype()));
        let dv = v_orig
            .requires_grad()
            .then(|| Tensor::from_storage_buffer(dv_buf, v.shape().clone(), v.dtype()));
        Ok(vec![dq, dk, dv])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Scaled dot-product attention for 4D `[B, H, T, D]` query (`self`), key `k`, and value `v`.
    pub fn sdpa(&self, k: &Tensor, v: &Tensor, is_causal: bool) -> FireResult<Self> {
        self.sdpa_ext(
            k,
            v,
            SdpaOpts {
                is_causal,
                ..SdpaOpts::default()
            },
        )
    }

    /// Extended tiled `O(T)` scaled dot-product attention supporting causal masking, GQA,
    /// sliding-window attention, and custom scale with Flash-style `O(T)` backward.
    pub fn sdpa_ext(&self, k: &Tensor, v: &Tensor, opts: SdpaOpts) -> FireResult<Self> {
        validate_same_device("sdpa", self, k)?;
        validate_same_device("sdpa", self, v)?;
        let q = autocast_low_precision(self)?;
        let k = autocast_low_precision(k)?;
        let v = autocast_low_precision(v)?;
        validate_same_dtype("sdpa", &q, &k)?;
        validate_same_dtype("sdpa", &q, &v)?;
        validate_float_dtype("sdpa", &q)?;

        if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "sdpa expects 4D [B, H, T, D] tensors, got {}, {}, {}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }

        let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
        if qd[0] != kd[0] || qd[0] != vd[0] || kd[1] != vd[1] || kd[2] != vd[2] || qd[3] != kd[3] {
            return Err(FireError::ShapeMismatch(format!(
                "sdpa q/k/v shapes incompatible: {}, {}, {}",
                q.shape(),
                k.shape(),
                v.shape()
            )));
        }
        if opts.enable_gqa {
            if kd[1] == 0 || !qd[1].is_multiple_of(kd[1]) {
                return Err(FireError::ShapeMismatch(format!(
                    "sdpa GQA requires Hkv > 0 and Hq ({}) divisible by Hkv ({})",
                    qd[1], kd[1]
                )));
            }
        } else if qd[1] != kd[1] {
            return Err(FireError::ShapeMismatch(format!(
                "sdpa head count mismatch without enable_gqa: Hq={} vs Hkv={}",
                qd[1], kd[1]
            )));
        }
        if qd[3] == 0 {
            return Err(FireError::InvalidArgument(
                "sdpa head dimension D cannot be 0".into(),
            ));
        }

        let out_shape = Shape::new(&[qd[0], qd[1], qd[2], vd[3]]);
        let lse_shape = Shape::new(&[qd[0], qd[1], qd[2]]);
        let (out_buf, lse_buf) = Tensor::with_views(&[&q, &k, &v], |views| {
            fire_backend::run_sdpa_ext(views[0], views[1], views[2], opts)
        })?;
        let raw_out = Self::from_storage_buffer(out_buf, out_shape, q.dtype());

        if !is_grad_enabled() || !(q.requires_grad() || k.requires_grad() || v.requires_grad()) {
            return Ok(raw_out);
        }

        let lse_dtype = if q.dtype() == DType::F64 {
            DType::F64
        } else {
            DType::F32
        };
        let lse = Self::from_storage_buffer(lse_buf, lse_shape, lse_dtype);
        let saved_q = SavedTensor::save(&q)?;
        let saved_k = SavedTensor::save(&k)?;
        let saved_v = SavedTensor::save(&v)?;
        let saved_out = SavedTensor::save(&raw_out)?;
        let saved_lse = SavedTensor::save(&lse)?;
        let node = SdpaExtBackward {
            state: SavedSlot::new((q, k, v, saved_q, saved_k, saved_v, saved_out, saved_lse)),
            opts,
        };
        Ok(raw_out.attach_grad_fn(Arc::new(node)))
    }
}
