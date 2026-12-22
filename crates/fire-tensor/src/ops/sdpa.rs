//! Differentiable scaled dot-product attention (`sdpa`, `sdpa_ext`) with tiled `O(T)` Flash-style backward.

use std::sync::Arc;

use fire_backend::SdpaOpts;
use fire_types::{DType, Device, FireError, FireResult, Shape};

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

    /// Inference-only fused half-split RoPE + unweighted RMSNorm + scale for `(Q, K)` using a
    /// device-resident `cache_seqlens` (`[B]`, `DType::I32`) position cursor (`cache_seqlens[b] + t`).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_rope_rms_norm_pos(
        &self,
        k: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        cache_seqlens: &Tensor,
        eps: f32,
        scale_q: f32,
        scale_k: f32,
        conj: bool,
    ) -> FireResult<(Self, Self)> {
        const OP: &str = "qk_rope_rms_norm_pos";
        validate_same_device(OP, self, k)?;
        validate_same_device(OP, self, cos)?;
        validate_same_device(OP, self, sin)?;
        validate_same_device(OP, self, cache_seqlens)?;
        validate_float_dtype(OP, self)?;
        validate_same_dtype(OP, self, k)?;
        validate_same_dtype(OP, self, cos)?;
        validate_same_dtype(OP, self, sin)?;
        if cache_seqlens.dtype() != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cache_seqlens must have dtype I32, got {}",
                cache_seqlens.dtype()
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: eps must be finite and >= 0, got {eps}"
            )));
        }
        if !scale_q.is_finite() || !scale_k.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: scale_q and scale_k must be finite, got {scale_q} and {scale_k}"
            )));
        }
        if is_grad_enabled()
            && (self.requires_grad()
                || k.requires_grad()
                || cos.requires_grad()
                || sin.requires_grad())
        {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: device-cursor RoPE+RMSNorm is inference-only and does not support autograd"
            )));
        }
        if self.rank() != 4 || k.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D [B, T, H, D] q and k, got {} and {}",
                self.shape(),
                k.shape()
            )));
        }
        let (qd, kd) = (self.dims(), k.dims());
        let (b_dim, t_dim, h_q, d_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let h_k = kd[2];
        if kd[0] != b_dim
            || kd[1] != t_dim
            || kd[3] != d_dim
            || d_dim < 2
            || !d_dim.is_multiple_of(2)
        {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected matching [B, T, H_q/H_k, D] with positive even D, got {} and {}",
                self.shape(),
                k.shape()
            )));
        }
        if cache_seqlens.dims() != [b_dim] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cache_seqlens must be 1D [{b_dim}], got {}",
                cache_seqlens.shape()
            )));
        }
        if cos.shape() != sin.shape() {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cos {} and sin {} shapes must match",
                cos.shape(),
                sin.shape()
            )));
        }
        let half_d = d_dim / 2;
        let t_rot = match cos.dims() {
            [t_r, last] if *last == half_d => *t_r,
            [cb, t_r, last] if (*cb == 1 || *cb == b_dim) && *last == half_d => *t_r,
            [cb, t_r, 1, last] if (*cb == 1 || *cb == b_dim) && *last == half_d => *t_r,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: incompatible cos/sin shape {} for [B={b_dim}, T={t_dim}, H, D={d_dim}]",
                    cos.shape()
                )));
            }
        };
        if self.device() == Device::Meta || b_dim == 0 || t_dim == 0 || (h_q == 0 && h_k == 0) {
            return Ok((
                Tensor::zeros(qd, self.dtype(), self.device())?,
                Tensor::zeros(kd, k.dtype(), k.device())?,
            ));
        }
        if t_rot == 0 {
            return Err(FireError::OutOfBounds(format!(
                "{OP}: cos/sin rotary length T_rot must be > 0"
            )));
        }

        if matches!(self.device(), Device::Cuda(_))
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && d_dim <= 256
        {
            let q_in = if self.strides().as_slice()[3] == 1 {
                self.clone()
            } else {
                self.contiguous()?
            };
            let k_in = if k.strides().as_slice()[3] == 1 {
                k.clone()
            } else {
                k.contiguous()?
            };
            let cos_in = if *cos.strides().as_slice().last().unwrap_or(&1) == 1 {
                cos.clone()
            } else {
                cos.contiguous()?
            };
            let sin_in = if *sin.strides().as_slice().last().unwrap_or(&1) == 1 {
                sin.clone()
            } else {
                sin.contiguous()?
            };
            let (q_buf, k_buf) =
                Tensor::with_views(&[&q_in, &k_in, &cos_in, &sin_in, cache_seqlens], |v| {
                    fire_backend::run_qk_rope_rms_norm_pos_cuda(
                        v[0], v[1], v[2], v[3], v[4], eps, scale_q, scale_k, conj,
                    )
                })?;
            return Ok((
                Self::from_storage_buffer(q_buf, self.shape().clone(), self.dtype()),
                Self::from_storage_buffer(k_buf, k.shape().clone(), k.dtype()),
            ));
        }

        let seqlens = cache_seqlens.to_i32_vec()?;
        let mut q_rows = Vec::with_capacity(b_dim);
        let mut k_rows = Vec::with_capacity(b_dim);
        for (b, &pos_raw) in seqlens.iter().enumerate() {
            let pos_b = usize::try_from(pos_raw).map_err(|_| {
                FireError::OutOfBounds(format!("{OP}: negative cache_seqlens[{b}] = {pos_raw}"))
            })?;
            let end_pos = pos_b.checked_add(t_dim).ok_or_else(|| {
                FireError::OutOfBounds(format!("{OP}: position overflow for batch {b}"))
            })?;
            if end_pos > t_rot {
                return Err(FireError::OutOfBounds(format!(
                    "{OP}: cache_seqlens[{b}] + T ({end_pos}) exceeds rotary table length {t_rot}"
                )));
            }
            let (cos_b, sin_b) = match cos.dims() {
                [_, _] => (
                    cos.narrow(0, pos_b, t_dim)?.unsqueeze(0)?.unsqueeze(2)?,
                    sin.narrow(0, pos_b, t_dim)?.unsqueeze(0)?.unsqueeze(2)?,
                ),
                [cb, _, _] => {
                    let row_b = if *cb == 1 { 0 } else { b };
                    (
                        cos.narrow(0, row_b, 1)?
                            .narrow(1, pos_b, t_dim)?
                            .unsqueeze(2)?,
                        sin.narrow(0, row_b, 1)?
                            .narrow(1, pos_b, t_dim)?
                            .unsqueeze(2)?,
                    )
                }
                [cb, _, _, _] => {
                    let row_b = if *cb == 1 { 0 } else { b };
                    (
                        cos.narrow(0, row_b, 1)?.narrow(1, pos_b, t_dim)?,
                        sin.narrow(0, row_b, 1)?.narrow(1, pos_b, t_dim)?,
                    )
                }
                _ => {
                    return Err(FireError::ShapeMismatch(format!(
                        "{OP}: incompatible cos/sin shape {}",
                        cos.shape()
                    )));
                }
            };
            let q_b = self.narrow(0, b, 1)?;
            let k_b = k.narrow(0, b, 1)?;
            q_rows.push(q_b.rope_rms_norm(&cos_b, &sin_b, eps, scale_q, conj)?);
            k_rows.push(k_b.rope_rms_norm(&cos_b, &sin_b, eps, scale_k, conj)?);
        }
        let q_refs: Vec<&Tensor> = q_rows.iter().collect();
        let k_refs: Vec<&Tensor> = k_rows.iter().collect();
        Ok((Tensor::cat(&q_refs, 0)?, Tensor::cat(&k_refs, 0)?))
    }

    /// Inference-only FA3-compatible KV-cache attention in `[B, T, H, D]` layout with optional
    /// in-place `k_new`/`v_new` append at device-resident `cache_seqlens` (`[B]`, `DType::I32`).
    #[allow(clippy::too_many_arguments)]
    pub fn flash_attn_with_kvcache(
        &self,
        k_cache: &Tensor,
        v_cache: &Tensor,
        k_new: Option<&Tensor>,
        v_new: Option<&Tensor>,
        cache_seqlens: &Tensor,
        causal: bool,
        window_left: i64,
        scale: Option<f32>,
    ) -> FireResult<Self> {
        const OP: &str = "flash_attn_with_kvcache";
        if k_new.is_some() != v_new.is_some() {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: k_new and v_new must either both be Some or both be None"
            )));
        }
        validate_same_device(OP, self, k_cache)?;
        validate_same_device(OP, self, v_cache)?;
        validate_same_device(OP, self, cache_seqlens)?;
        validate_float_dtype(OP, self)?;
        validate_same_dtype(OP, self, k_cache)?;
        validate_same_dtype(OP, self, v_cache)?;
        if cache_seqlens.dtype() != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "{OP}: cache_seqlens must have dtype I32, got {}",
                cache_seqlens.dtype()
            )));
        }
        if let Some(s) = scale {
            if !s.is_finite() {
                return Err(FireError::InvalidArgument(format!(
                    "{OP}: scale must be finite, got {s}"
                )));
            }
        }
        if is_grad_enabled()
            && (self.requires_grad()
                || k_cache.requires_grad()
                || v_cache.requires_grad()
                || k_new.is_some_and(Tensor::requires_grad)
                || v_new.is_some_and(Tensor::requires_grad))
        {
            return Err(FireError::InvalidArgument(format!(
                "{OP}: KV-cache attention is inference-only and does not support autograd"
            )));
        }
        if self.rank() != 4 || k_cache.rank() != 4 || v_cache.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: expected 4D [B, T, H, D] tensors, got q={}, k_cache={}, v_cache={}",
                self.shape(),
                k_cache.shape(),
                v_cache.shape()
            )));
        }
        let (qd, kcd, vcd) = (self.dims(), k_cache.dims(), v_cache.dims());
        let (b_dim, t_q, h_q, d_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (t_max, h_kv) = (kcd[1], kcd[2]);
        if kcd[0] != b_dim || kcd[3] != d_dim || vcd != kcd {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: incompatible cache shapes q={}, k_cache={}, v_cache={}",
                self.shape(),
                k_cache.shape(),
                v_cache.shape()
            )));
        }
        if d_dim == 0 || h_kv == 0 || !h_q.is_multiple_of(h_kv) {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: invalid head layout H_q={h_q}, H_kv={h_kv}, D={d_dim}"
            )));
        }
        if cache_seqlens.dims() != [b_dim] {
            return Err(FireError::ShapeMismatch(format!(
                "{OP}: cache_seqlens must be 1D [{b_dim}], got {}",
                cache_seqlens.shape()
            )));
        }
        if let (Some(kn), Some(vn)) = (k_new, v_new) {
            validate_same_device(OP, self, kn)?;
            validate_same_device(OP, self, vn)?;
            validate_same_dtype(OP, self, kn)?;
            validate_same_dtype(OP, self, vn)?;
            if kn.dims() != [b_dim, t_q, h_kv, d_dim] || vn.dims() != [b_dim, t_q, h_kv, d_dim] {
                return Err(FireError::ShapeMismatch(format!(
                    "{OP}: k_new ({}) and v_new ({}) must have shape [{b_dim}, {t_q}, {h_kv}, {d_dim}]",
                    kn.shape(),
                    vn.shape()
                )));
            }
            k_cache.storage().ensure_writable()?;
            v_cache.storage().ensure_writable()?;
        }
        if self.device() == Device::Meta || self.numel() == 0 || t_max == 0 {
            return Tensor::zeros(qd, self.dtype(), self.device());
        }

        let eff_scale = scale.unwrap_or_else(|| 1.0f32 / (d_dim as f32).sqrt());
        if matches!(self.device(), Device::Cuda(_))
            && matches!(self.dtype(), DType::F16 | DType::BF16 | DType::F32)
            && d_dim <= 256
            && b_dim <= 65_535
            && h_q <= 65_535
        {
            let out_buf = if let (Some(kn), Some(vn)) = (k_new, v_new) {
                let buf =
                    Tensor::with_views(&[self, k_cache, v_cache, kn, vn, cache_seqlens], |v| {
                        fire_backend::run_flash_attn_with_kvcache_cuda(
                            v[0],
                            v[1],
                            v[2],
                            Some(v[3]),
                            Some(v[4]),
                            v[5],
                            causal,
                            window_left,
                            eff_scale,
                        )
                    })?;
                k_cache.storage().bump_version();
                v_cache.storage().bump_version();
                buf
            } else {
                Tensor::with_views(&[self, k_cache, v_cache, cache_seqlens], |v| {
                    fire_backend::run_flash_attn_with_kvcache_cuda(
                        v[0],
                        v[1],
                        v[2],
                        None,
                        None,
                        v[3],
                        causal,
                        window_left,
                        eff_scale,
                    )
                })?
            };
            return Ok(Self::from_storage_buffer(
                out_buf,
                self.shape().clone(),
                self.dtype(),
            ));
        }

        let seqlens = cache_seqlens.to_i32_vec()?;
        let gqa = h_q != h_kv;
        let win_tokens: Option<usize> =
            if causal && window_left >= 0 && (window_left as u64) < (t_max as u64) {
                Some((window_left as usize) + 1)
            } else {
                None
            };
        let mut batch_outs = Vec::with_capacity(b_dim);
        for (b, &pos_raw) in seqlens.iter().enumerate() {
            let pos_b = usize::try_from(pos_raw).map_err(|_| {
                FireError::OutOfBounds(format!("{OP}: negative cache_seqlens[{b}] = {pos_raw}"))
            })?;
            let end_pos = if k_new.is_some() {
                pos_b.checked_add(t_q).ok_or_else(|| {
                    FireError::OutOfBounds(format!("{OP}: cache position overflow for batch {b}"))
                })?
            } else {
                pos_b
            };
            if end_pos > t_max {
                return Err(FireError::OutOfBounds(format!(
                    "{OP}: cache end position ({end_pos}) exceeds cache capacity {t_max} for batch {b}"
                )));
            }
            if let (Some(kn), Some(vn)) = (k_new, v_new) {
                k_cache
                    .narrow(0, b, 1)?
                    .narrow(1, pos_b, t_q)?
                    .copy_(&kn.narrow(0, b, 1)?)?;
                v_cache
                    .narrow(0, b, 1)?
                    .narrow(1, pos_b, t_q)?
                    .copy_(&vn.narrow(0, b, 1)?)?;
            }
            if end_pos == 0 {
                batch_outs.push(Tensor::zeros(
                    &[1, t_q, h_q, d_dim],
                    self.dtype(),
                    self.device(),
                )?);
                continue;
            }
            let q_b = self.narrow(0, b, 1)?.transpose(1, 2)?;
            let k_b = k_cache
                .narrow(0, b, 1)?
                .narrow(1, 0, end_pos)?
                .transpose(1, 2)?;
            let v_b = v_cache
                .narrow(0, b, 1)?
                .narrow(1, 0, end_pos)?
                .transpose(1, 2)?;
            let out_bhtd = if !causal {
                q_b.sdpa_ext(
                    &k_b,
                    &v_b,
                    SdpaOpts {
                        is_causal: false,
                        enable_gqa: gqa,
                        window_size: None,
                        scale: Some(eff_scale),
                    },
                )?
            } else if t_q == 1 {
                let start_k = win_tokens.map_or(0, |w| end_pos.saturating_sub(w));
                let k_win = k_b.narrow(2, start_k, end_pos - start_k)?;
                let v_win = v_b.narrow(2, start_k, end_pos - start_k)?;
                q_b.sdpa_ext(
                    &k_win,
                    &v_win,
                    SdpaOpts {
                        is_causal: false,
                        enable_gqa: gqa,
                        window_size: None,
                        scale: Some(eff_scale),
                    },
                )?
            } else if pos_b == 0 && k_new.is_some() {
                q_b.sdpa_ext(
                    &k_b,
                    &v_b,
                    SdpaOpts {
                        is_causal: true,
                        enable_gqa: gqa,
                        window_size: win_tokens,
                        scale: Some(eff_scale),
                    },
                )?
            } else {
                let mut q_steps = Vec::with_capacity(t_q);
                for qi in 0..t_q {
                    let key_end = (pos_b + qi + 1).min(end_pos);
                    if key_end == 0 {
                        q_steps.push(Tensor::zeros(
                            &[1, h_q, 1, d_dim],
                            self.dtype(),
                            self.device(),
                        )?);
                        continue;
                    }
                    let start_k = win_tokens.map_or(0, |w| key_end.saturating_sub(w));
                    let q_i = q_b.narrow(2, qi, 1)?;
                    let k_i = k_b.narrow(2, start_k, key_end - start_k)?;
                    let v_i = v_b.narrow(2, start_k, key_end - start_k)?;
                    q_steps.push(q_i.sdpa_ext(
                        &k_i,
                        &v_i,
                        SdpaOpts {
                            is_causal: false,
                            enable_gqa: gqa,
                            window_size: None,
                            scale: Some(eff_scale),
                        },
                    )?);
                }
                let q_step_refs: Vec<&Tensor> = q_steps.iter().collect();
                Tensor::cat(&q_step_refs, 2)?
            };
            batch_outs.push(out_bhtd.transpose(1, 2)?);
        }
        let batch_refs: Vec<&Tensor> = batch_outs.iter().collect();
        Tensor::cat(&batch_refs, 0)
    }
}
