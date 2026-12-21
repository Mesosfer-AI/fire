//! Differentiable `cross_entropy`, `cross_entropy_ext`, memory-saving chunked
//! `fused_linear_cross_entropy`, and native device `embedding` table lookup.

use std::sync::Arc;

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::autograd::{is_grad_enabled, no_grad, GradNode, SavedSlot, SavedTensor};
use crate::ops::amp::{autocast_fp32, AutocastGuard};
use crate::ops::{validate_float_dtype, validate_same_device, validate_same_dtype};
use crate::tensor::Tensor;

/// Bounds-checked `I64` -> `I32` coercion used only on CPU/Meta if a legacy backend rejects `I64`.
fn coerce_i64_to_i32_cpu_or_meta(indices: &Tensor, op: &str) -> FireResult<Tensor> {
    if indices.device() == Device::Meta {
        return Tensor::zeros(indices.dims(), DType::I32, Device::Meta);
    }
    if indices.numel() == 0 {
        return Tensor::from_i32(&[], indices.dims(), indices.device());
    }
    let raw = indices.to_i64_vec()?;
    let mut vals = Vec::with_capacity(raw.len());
    for v in raw {
        let idx = i32::try_from(v)
            .map_err(|_| FireError::OutOfBounds(format!("{op}: index {v} out of I32 bounds")))?;
        vals.push(idx);
    }
    Tensor::from_i32(&vals, indices.dims(), indices.device())
}

struct CrossEntropyExtBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    opts: CrossEntropyOpts,
}

impl GradNode for CrossEntropyExtBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(logits, _, _)| vec![logits.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (logits_orig, saved_logits, saved_targets) = self.state.get()?;
        if !logits_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let logits = saved_logits.check_and_get()?;
        let targets = saved_targets.check_and_get()?;
        let grad_buf = Tensor::with_views(&[grad_output, logits, targets], |views| {
            fire_backend::run_cross_entropy_ext_backward(views[0], views[1], views[2], self.opts)
        })?;
        let grad_logits =
            Tensor::from_storage_buffer(grad_buf, logits.shape().clone(), logits.dtype());
        Ok(vec![Some(grad_logits)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

fn softcap15_ce_backward_differentiable(
    grad_output: &Tensor,
    raw_x: &Tensor,
    targets: &Tensor,
    rows: usize,
    vocab: usize,
    opts: CrossEntropyOpts,
) -> FireResult<Tensor> {
    let orig_dims = raw_x.dims();
    let orig_dtype = raw_x.dtype();
    if rows == 0 || vocab == 0 {
        return Tensor::zeros(orig_dims, orig_dtype, raw_x.device());
    }

    let logits = raw_x.to_dtype(DType::F32)?.reshape(&[rows, vocab])?;
    let cap = crate::ops::scalar_const_like(15.0, &logits)?;
    let y = logits.div(&cap)?.tanh()?;
    let z = y.mul(&cap)?;
    let probs = z.softmax(-1)?;

    let (q, mask, valid_count) = no_grad(|| -> FireResult<(Tensor, Tensor, usize)> {
        let dev = logits.device();
        let tgt_vals = targets.to_i64_vec()?;
        if tgt_vals.len() != rows {
            return Err(FireError::ShapeMismatch(format!(
                "softcap15_ce backward: targets len {} != rows {rows}",
                tgt_vals.len()
            )));
        }
        let eps = opts.label_smoothing;
        let smooth_w = eps / (vocab as f32);
        let target_w = 1.0f32 - eps;
        let mut q_vals = vec![0.0f32; rows * vocab];
        let mut mask_vals = vec![0.0f32; rows];
        let mut valid_count = 0usize;
        for (r, &t) in tgt_vals.iter().enumerate() {
            if t == opts.ignore_index || t < 0 || (t as usize) >= vocab {
                continue;
            }
            valid_count += 1;
            mask_vals[r] = 1.0f32;
            let base = r * vocab;
            if smooth_w != 0.0 {
                q_vals[base..base + vocab].fill(smooth_w);
            }
            q_vals[base + (t as usize)] += target_w;
        }
        let q_t = Tensor::from_f32(&q_vals, &[rows, vocab], dev)?;
        let m_t = Tensor::from_f32(&mask_vals, &[rows, 1], dev)?;
        Ok((q_t, m_t, valid_count))
    })?;

    let go_f32 = if grad_output.dtype() == DType::F32 {
        grad_output.clone()
    } else {
        grad_output.to_dtype(DType::F32)?
    };
    let row_scale = match opts.reduction {
        ReductionMode::None => go_f32.reshape(&[rows, 1])?.mul(&mask)?,
        ReductionMode::Sum => go_f32.reshape(&[1, 1])?.mul(&mask)?,
        ReductionMode::Mean => {
            let inv_valid = Tensor::full(
                &[1, 1],
                1.0f32 / (valid_count.max(1) as f32),
                logits.device(),
            )?;
            go_f32.reshape(&[1, 1])?.mul(&inv_valid)?.mul(&mask)?
        }
    };

    let grad_sc = probs.sub(&q)?.mul(&row_scale)?;
    let one = crate::ops::scalar_const_like(1.0, &y)?;
    let dx = grad_sc.mul(&one.sub(&y.square()?)?)?.reshape(orig_dims)?;
    if orig_dtype == DType::F32 {
        Ok(dx)
    } else {
        dx.to_dtype(orig_dtype)
    }
}

struct Softcap15CrossEntropyBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    rows: usize,
    vocab: usize,
    opts: CrossEntropyOpts,
}

impl GradNode for Softcap15CrossEntropyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(raw_x, _, _)| vec![raw_x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (raw_x_orig, saved_raw_x, saved_targets) = self.state.get()?;
        if !raw_x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let raw_x = saved_raw_x.check_and_get()?;
        let targets = saved_targets.check_and_get()?;
        if is_grad_enabled() {
            let dx = softcap15_ce_backward_differentiable(
                grad_output,
                raw_x,
                targets,
                self.rows,
                self.vocab,
                self.opts,
            )?;
            return Ok(vec![Some(dx)]);
        }
        let grad_buf = Tensor::with_views(&[grad_output, raw_x, targets], |views| {
            fire_backend::run_softcap15_ce_ext_backward_cuda(
                views[0], views[1], views[2], self.opts, self.rows, self.vocab, 1.0,
            )
        })?;
        let grad_raw = Tensor::from_storage_buffer(grad_buf, raw_x.shape().clone(), raw_x.dtype());
        Ok(vec![Some(grad_raw)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

type Softcap15CeLseSavedState = (Tensor, SavedTensor, SavedTensor, SavedTensor, SavedTensor);

struct Softcap15CrossEntropyLseBackward {
    state: SavedSlot<Softcap15CeLseSavedState>,
    rows: usize,
    vocab: usize,
    opts: CrossEntropyOpts,
}

impl GradNode for Softcap15CrossEntropyLseBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(raw_x, _, _, _, _)| vec![raw_x.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (raw_x_orig, saved_raw_x, saved_targets, saved_lse, saved_vc) = self.state.get()?;
        if !raw_x_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let raw_x = saved_raw_x.check_and_get()?;
        let targets = saved_targets.check_and_get()?;
        if is_grad_enabled() {
            let dx = softcap15_ce_backward_differentiable(
                grad_output,
                raw_x,
                targets,
                self.rows,
                self.vocab,
                self.opts,
            )?;
            return Ok(vec![Some(dx)]);
        }
        let lse = saved_lse.check_and_get()?;
        let valid_count = saved_vc.check_and_get()?;
        let grad_buf = Tensor::with_views(&[grad_output, raw_x, targets, lse, valid_count], |v| {
            fire_backend::run_softcap15_ce_backward_lse_cuda(
                v[0], v[1], v[2], v[3], v[4], self.opts, self.rows, self.vocab, 1.0,
            )
        })?;
        let grad_raw = Tensor::from_storage_buffer(grad_buf, raw_x.shape().clone(), raw_x.dtype());
        Ok(vec![Some(grad_raw)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct EmbeddingBackward {
    state: SavedSlot<(Tensor, SavedTensor, SavedTensor)>,
    vocab_size: usize,
    embed_dim: usize,
    weight_dtype: DType,
}

impl GradNode for EmbeddingBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(weight, _, _)| vec![weight.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (weight_orig, saved_orig_indices, saved_indices) = self.state.get()?;
        if !weight_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let _ = saved_orig_indices.check_and_get()?;
        let indices = saved_indices.check_and_get()?;

        let grad_buf = match Tensor::with_views(&[grad_output, indices], |views| {
            fire_backend::run_embedding_backward(
                views[0],
                views[1],
                self.vocab_size,
                self.embed_dim,
            )
        }) {
            Ok(buf) => buf,
            Err(FireError::DTypeMismatch(_))
                if indices.dtype() == DType::I64 && grad_output.device() != Device::Igpu =>
            {
                let idx_i32 = coerce_i64_to_i32_cpu_or_meta(indices, "embedding_backward")?;
                Tensor::with_views(&[grad_output, &idx_i32], |views| {
                    fire_backend::run_embedding_backward(
                        views[0],
                        views[1],
                        self.vocab_size,
                        self.embed_dim,
                    )
                })?
            }
            Err(e) => return Err(e),
        };
        let grad_weight = Tensor::from_storage_buffer(
            grad_buf,
            Shape::new(&[self.vocab_size, self.embed_dim]),
            self.weight_dtype,
        );
        Ok(vec![Some(grad_weight)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

struct EmbeddingCastBackward {
    state: SavedSlot<(Tensor, SavedTensor)>,
    vocab_size: usize,
    embed_dim: usize,
    weight_dtype: DType,
}

impl GradNode for EmbeddingCastBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(weight, _)| vec![weight.clone()])
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (weight_orig, saved_indices) = self.state.get()?;
        if !weight_orig.requires_grad() {
            return Ok(vec![None]);
        }
        let indices = saved_indices.check_and_get()?;
        let grad_buf = Tensor::with_views(&[grad_output, indices], |v| {
            fire_backend::run_embedding_backward_typed(
                v[0],
                v[1],
                self.vocab_size,
                self.embed_dim,
                self.weight_dtype,
            )
        })?;
        let grad_weight = Tensor::from_storage_buffer(
            grad_buf,
            Shape::new(&[self.vocab_size, self.embed_dim]),
            self.weight_dtype,
        );
        Ok(vec![Some(grad_weight)])
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

type FusedCeSavedState = (
    Tensor,
    Tensor,
    Option<Tensor>,
    SavedTensor,
    SavedTensor,
    Option<SavedTensor>,
    SavedTensor,
);

struct FusedLinearCrossEntropyBackward {
    state: SavedSlot<FusedCeSavedState>,
    opts: CrossEntropyOpts,
    chunk_size: usize,
    total_valid: usize,
}

impl GradNode for FusedLinearCrossEntropyBackward {
    fn inputs(&self) -> Vec<Tensor> {
        self.state
            .with_ref(|(x, w, bias, _, _, _, _)| match bias {
                Some(b) => vec![x.clone(), w.clone(), b.clone()],
                None => vec![x.clone(), w.clone()],
            })
            .unwrap_or_default()
    }

    fn backward(&self, grad_output: &Tensor) -> FireResult<Vec<Option<Tensor>>> {
        let (x_orig, w_orig, bias_orig, saved_x, saved_w, saved_b, saved_targets) =
            self.state.get()?;
        let x = saved_x.check_and_get()?;
        let w = saved_w.check_and_get()?;
        let b = match &saved_b {
            Some(sb) => Some(sb.check_and_get()?),
            None => None,
        };
        let targets = saved_targets.check_and_get()?;

        let need_x = x_orig.requires_grad();
        let need_w = w_orig.requires_grad();
        let need_b = bias_orig.as_ref().is_some_and(Tensor::requires_grad);

        let pack = |gx: Option<Tensor>, gw: Option<Tensor>, gb: Option<Tensor>| {
            if bias_orig.is_some() {
                vec![gx, gw, gb]
            } else {
                vec![gx, gw]
            }
        };

        if !need_x && !need_w && !need_b {
            return Ok(pack(None, None, None));
        }

        let (n, d) = (x.dims()[0], x.dims()[1]);
        let v = w.dims()[0];
        let dtype = x.dtype();
        let device = x.device();

        if device == Device::Meta
            || n == 0
            || (self.opts.reduction == ReductionMode::Mean && self.total_valid == 0)
        {
            let gx = need_x
                .then(|| Tensor::zeros(x.dims(), dtype, device))
                .transpose()?;
            let gw = need_w
                .then(|| Tensor::zeros(w.dims(), dtype, device))
                .transpose()?;
            let gb = match (need_b, b) {
                (true, Some(bv)) => Some(Tensor::zeros(bv.dims(), dtype, device)?),
                _ => None,
            };
            return Ok(pack(gx, gw, gb));
        }

        let chunk_opts = CrossEntropyOpts {
            reduction: match self.opts.reduction {
                ReductionMode::Mean | ReductionMode::Sum => ReductionMode::Sum,
                ReductionMode::None => ReductionMode::None,
            },
            ..self.opts
        };
        let scale = if self.opts.reduction == ReductionMode::Mean {
            1.0 / (self.total_valid as f64)
        } else {
            1.0
        };

        let w_t = w.t()?;
        let prealloc_grad_x = if need_x && d > 0 && self.chunk_size < n {
            Some(Tensor::zeros(&[n, d], dtype, device)?)
        } else {
            None
        };

        let mut grad_x: Option<Tensor> = None;
        let mut grad_w: Option<Tensor> = None;
        let mut grad_b: Option<Tensor> = None;

        for start in (0..n).step_by(self.chunk_size) {
            let c = (n - start).min(self.chunk_size);
            let x_c = x.narrow(0, start, c)?;
            let targets_c = targets.narrow(0, start, c)?;

            let mut logits_c = x_c.matmul(&w_t)?;
            if let Some(bv) = b {
                logits_c = logits_c.add(bv)?;
            }

            let d_logits_buf = match self.opts.reduction {
                ReductionMode::None => {
                    let go_c = grad_output.narrow(0, start, c)?;
                    Tensor::with_views(&[&go_c, &logits_c, &targets_c], |views| {
                        fire_backend::run_cross_entropy_ext_backward_scaled(
                            views[0], views[1], views[2], chunk_opts, scale,
                        )
                    })?
                }
                ReductionMode::Mean | ReductionMode::Sum => {
                    Tensor::with_views(&[grad_output, &logits_c, &targets_c], |views| {
                        fire_backend::run_cross_entropy_ext_backward_scaled(
                            views[0], views[1], views[2], chunk_opts, scale,
                        )
                    })?
                }
            };
            drop(logits_c);
            let d_logits_c = Tensor::from_storage_buffer(d_logits_buf, Shape::new(&[c, v]), dtype);

            if need_x && d > 0 {
                let d_x_c = d_logits_c.matmul(w)?;
                if let Some(ref dst) = prealloc_grad_x {
                    dst.narrow(0, start, c)?.copy_(&d_x_c)?;
                } else {
                    grad_x = Some(d_x_c);
                }
            }

            if need_w && d > 0 {
                let d_w_c = d_logits_c.t()?.matmul(&x_c)?;
                grad_w = Some(match grad_w {
                    None => d_w_c,
                    Some(acc) => acc.add(&d_w_c)?,
                });
            }

            if need_b {
                let d_b_c = d_logits_c.sum_dim(0, false)?;
                grad_b = Some(match grad_b {
                    None => d_b_c,
                    Some(acc) => acc.add(&d_b_c)?,
                });
            }
            drop(d_logits_c);
        }

        if need_x && d == 0 {
            grad_x = Some(Tensor::zeros(&[n, 0], dtype, device)?);
        } else if let Some(dst) = prealloc_grad_x {
            grad_x = Some(dst);
        }
        if need_w && d == 0 {
            grad_w = Some(Tensor::zeros(&[v, 0], dtype, device)?);
        }

        Ok(pack(grad_x, grad_w, grad_b))
    }

    fn release_variables(&self) {
        self.state.release();
    }
}

impl Tensor {
    /// Mean cross-entropy loss over logits `[N, V]` and `I32`/`I64` class targets `[N]`.
    pub fn cross_entropy(&self, targets: &Tensor) -> FireResult<Self> {
        self.cross_entropy_ext(targets, CrossEntropyOpts::default())
    }

    /// Extended cross-entropy loss over logits `[N, V]` and `I32`/`I64` targets `[N]`
    /// supporting `ignore_index`, `reduction` (`none`/`mean`/`sum`), and `label_smoothing`.
    pub fn cross_entropy_ext(&self, targets: &Tensor, opts: CrossEntropyOpts) -> FireResult<Self> {
        validate_same_device("cross_entropy", self, targets)?;
        let logits = autocast_fp32(self)?;
        validate_float_dtype("cross_entropy", &logits)?;
        if !matches!(targets.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "cross_entropy targets must be I32 or I64, got {}",
                targets.dtype()
            )));
        }
        if logits.rank() != 2 || targets.rank() != 1 || logits.dims()[0] != targets.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "cross_entropy expects logits [N, V] and targets [N], got {} and {}",
                logits.shape(),
                targets.shape()
            )));
        }
        if !opts.label_smoothing.is_finite() || !(0.0..=1.0).contains(&opts.label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "cross_entropy label_smoothing must be in [0.0, 1.0], got {}",
                opts.label_smoothing
            )));
        }

        let (out_shape, out_buf) = Tensor::with_views(&[&logits, targets], |views| {
            fire_backend::run_cross_entropy_ext(views[0], views[1], opts)
        })?;
        let out_dtype = logits.dtype();
        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && logits.requires_grad() {
            let fused_softcap = if matches!(logits.device(), Device::Cuda(_))
                && logits.dtype() == DType::F32
                && !logits.retains_grad()
                && !logits.has_hooks()
                && logits.is_contiguous()
                && logits.storage_offset() == 0
            {
                logits
                    .grad_fn()
                    .and_then(|gf| gf.softcap15_source())
                    .filter(|(raw_x, _)| {
                        matches!(raw_x.dtype(), DType::F16 | DType::BF16)
                            && raw_x.device() == logits.device()
                            && raw_x.numel() == logits.numel()
                    })
            } else {
                None
            };
            if let Some((raw_x, saved_raw_x)) = fused_softcap {
                let saved_targets = SavedTensor::save(targets)?;
                Some(Arc::new(Softcap15CrossEntropyBackward {
                    state: SavedSlot::new((raw_x, saved_raw_x, saved_targets)),
                    rows: logits.dims()[0],
                    vocab: logits.dims()[1],
                    opts,
                }))
            } else {
                let saved_logits = SavedTensor::save(&logits)?;
                let saved_targets = SavedTensor::save(targets)?;
                Some(Arc::new(CrossEntropyExtBackward {
                    state: SavedSlot::new((logits, saved_logits, saved_targets)),
                    opts,
                }))
            }
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf, out_shape, out_dtype, grad_fn,
        ))
    }

    /// Fused `cross_entropy(15 * tanh(self / 15), targets)` over `[N, V]` logits and `[N]` targets.
    ///
    /// On CUDA with FP16/BF16 logits, runs a fused forward kernel without materializing FP32 logits
    /// and saves per-row LSE and valid-target count for single-pass backward.
    pub fn softcap15_cross_entropy(
        &self,
        targets: &Tensor,
        opts: CrossEntropyOpts,
    ) -> FireResult<Self> {
        validate_same_device("softcap15_cross_entropy", self, targets)?;
        validate_float_dtype("softcap15_cross_entropy", self)?;
        if !matches!(targets.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "softcap15_cross_entropy targets must be I32 or I64, got {}",
                targets.dtype()
            )));
        }
        if self.rank() != 2 || targets.rank() != 1 || self.dims()[0] != targets.dims()[0] {
            return Err(FireError::ShapeMismatch(format!(
                "softcap15_cross_entropy expects logits [N, V] and targets [N], got {} and {}",
                self.shape(),
                targets.shape()
            )));
        }
        if !opts.label_smoothing.is_finite() || !(0.0..=1.0).contains(&opts.label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "softcap15_cross_entropy label_smoothing must be in [0.0, 1.0], got {}",
                opts.label_smoothing
            )));
        }

        if matches!(self.device(), Device::Cuda(_))
            && matches!(self.dtype(), DType::F16 | DType::BF16)
        {
            let rows = self.dims()[0];
            let vocab = self.dims()[1];
            let (loss_shape, loss_buf, lse_buf, vc_buf) =
                Tensor::with_views(&[self, targets], |v| {
                    fire_backend::run_softcap15_ce_forward_cuda(v[0], v[1], opts)
                })?;
            let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
                let lse_t = Tensor::from_storage_buffer(lse_buf, Shape::new(&[rows]), DType::F32);
                let vc_t = Tensor::from_storage_buffer(vc_buf, Shape::new(&[1]), DType::U64);
                Some(Arc::new(Softcap15CrossEntropyLseBackward {
                    state: SavedSlot::new((
                        self.clone(),
                        SavedTensor::save(self)?,
                        SavedTensor::save(targets)?,
                        SavedTensor::save(&lse_t)?,
                        SavedTensor::save(&vc_t)?,
                    )),
                    rows,
                    vocab,
                    opts,
                }))
            } else {
                drop((lse_buf, vc_buf));
                None
            };
            return Ok(Self::from_buffer_with_grad(
                loss_buf,
                loss_shape,
                DType::F32,
                grad_fn,
            ));
        }

        let x32 = self.to_dtype(DType::F32)?;
        let cap = crate::ops::scalar_const_like(15.0, &x32)?;
        x32.div(&cap)?
            .tanh()?
            .mul(&cap)?
            .cross_entropy_ext(targets, opts)
    }

    /// Memory-saving chunked `Linear + CrossEntropy` over hidden states `self [N, D]`,
    /// projection `weight [V, D]`, optional `bias [V]`, and `I32`/`I64` `targets [N]`.
    ///
    /// Computes logits and gradients in row chunks of at most `chunk_size` rows without
    /// ever materializing the full `[N, V]` logits matrix.
    pub fn fused_linear_cross_entropy(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        targets: &Tensor,
        opts: CrossEntropyOpts,
        chunk_size: usize,
    ) -> FireResult<Self> {
        if chunk_size == 0 {
            return Err(FireError::InvalidArgument(
                "fused_linear_cross_entropy: chunk_size must be >= 1".into(),
            ));
        }
        validate_same_device("fused_linear_cross_entropy", self, weight)?;
        validate_same_device("fused_linear_cross_entropy", self, targets)?;
        if let Some(b) = bias {
            validate_same_device("fused_linear_cross_entropy", self, b)?;
        }
        let x = autocast_fp32(self)?;
        let weight = autocast_fp32(weight)?;
        let bias_owned = bias.map(autocast_fp32).transpose()?;
        let bias_ref = bias_owned.as_ref();

        validate_float_dtype("fused_linear_cross_entropy", &x)?;
        validate_same_dtype("fused_linear_cross_entropy", &x, &weight)?;
        if let Some(b) = bias_ref {
            validate_same_dtype("fused_linear_cross_entropy", &x, b)?;
        }
        if !matches!(targets.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "fused_linear_cross_entropy targets must be I32 or I64, got {}",
                targets.dtype()
            )));
        }
        if x.rank() != 2 || weight.rank() != 2 || targets.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "fused_linear_cross_entropy expects x [N, D], weight [V, D], targets [N], got {}, {}, {}",
                x.shape(),
                weight.shape(),
                targets.shape()
            )));
        }

        let (n, d) = (x.dims()[0], x.dims()[1]);
        let (v, w_d) = (weight.dims()[0], weight.dims()[1]);
        if w_d != d || targets.dims()[0] != n {
            return Err(FireError::ShapeMismatch(format!(
                "fused_linear_cross_entropy shape mismatch: x={}, weight={}, targets={}",
                x.shape(),
                weight.shape(),
                targets.shape()
            )));
        }
        if let Some(b) = bias_ref {
            if b.rank() != 1 || b.dims()[0] != v {
                return Err(FireError::ShapeMismatch(format!(
                    "fused_linear_cross_entropy bias shape {} must match [{v}]",
                    b.shape()
                )));
            }
        }
        if v == 0 {
            return Err(FireError::InvalidArgument(
                "fused_linear_cross_entropy requires vocab size V > 0".into(),
            ));
        }
        if !opts.label_smoothing.is_finite() || !(0.0..=1.0).contains(&opts.label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "fused_linear_cross_entropy label_smoothing must be in [0.0, 1.0], got {}",
                opts.label_smoothing
            )));
        }

        let dtype = x.dtype();
        let device = x.device();
        let needs_grad = is_grad_enabled()
            && (x.requires_grad()
                || weight.requires_grad()
                || bias_ref.is_some_and(Tensor::requires_grad));

        let total_valid = if opts.reduction == ReductionMode::Mean {
            targets.with_view(|vt| fire_backend::run_count_valid_targets(vt, opts.ignore_index))?
        } else {
            0
        };

        let raw_loss = no_grad(|| -> FireResult<Tensor> {
            let _amp_guard = AutocastGuard::disabled();
            if n == 0 {
                let empty_logits = Tensor::zeros(&[0, v], dtype, device)?;
                let (out_shape, out_buf) =
                    Tensor::with_views(&[&empty_logits, targets], |views| {
                        fire_backend::run_cross_entropy_ext(views[0], views[1], opts)
                    })?;
                return Ok(Tensor::from_storage_buffer(out_buf, out_shape, dtype));
            }

            if device == Device::Meta {
                let out_shape = match opts.reduction {
                    ReductionMode::None => Shape::new(&[n]),
                    ReductionMode::Mean | ReductionMode::Sum => Shape::scalar(),
                };
                return Tensor::zeros(out_shape.dims(), dtype, Device::Meta);
            }

            let w_t = weight.t()?;
            if chunk_size >= n {
                let mut logits = x.matmul(&w_t)?;
                if let Some(b) = bias_ref {
                    logits = logits.add(b)?;
                }
                let (out_shape, out_buf) = Tensor::with_views(&[&logits, targets], |views| {
                    fire_backend::run_cross_entropy_ext(views[0], views[1], opts)
                })?;
                return Ok(Tensor::from_storage_buffer(out_buf, out_shape, dtype));
            }

            if opts.reduction == ReductionMode::None {
                let dst = Tensor::zeros(&[n], dtype, device)?;
                for start in (0..n).step_by(chunk_size) {
                    let c = (n - start).min(chunk_size);
                    let x_c = x.narrow(0, start, c)?;
                    let t_c = targets.narrow(0, start, c)?;
                    let mut logits_c = x_c.matmul(&w_t)?;
                    if let Some(b) = bias_ref {
                        logits_c = logits_c.add(b)?;
                    }
                    let (loss_shape, loss_buf) = Tensor::with_views(&[&logits_c, &t_c], |views| {
                        fire_backend::run_cross_entropy_ext(views[0], views[1], opts)
                    })?;
                    drop(logits_c);
                    let loss_c = Tensor::from_storage_buffer(loss_buf, loss_shape, dtype);
                    dst.narrow(0, start, c)?.copy_(&loss_c)?;
                }
                return Ok(dst);
            }

            // Accumulate chunk losses in F32/F64 op-math so F16/BF16 per-chunk sums and Mean
            // denominators (`total_valid > 65504`) never overflow or lose precision.
            let op_dtype = if dtype == DType::F64 {
                DType::F64
            } else {
                DType::F32
            };
            let chunk_opts = CrossEntropyOpts {
                reduction: if dtype == op_dtype {
                    ReductionMode::Sum
                } else {
                    ReductionMode::None
                },
                ..opts
            };

            let mut total_loss: Option<Tensor> = None;
            for start in (0..n).step_by(chunk_size) {
                let c = (n - start).min(chunk_size);
                let x_c = x.narrow(0, start, c)?;
                let t_c = targets.narrow(0, start, c)?;
                let mut logits_c = x_c.matmul(&w_t)?;
                if let Some(b) = bias_ref {
                    logits_c = logits_c.add(b)?;
                }
                let (loss_shape, loss_buf) = Tensor::with_views(&[&logits_c, &t_c], |views| {
                    fire_backend::run_cross_entropy_ext(views[0], views[1], chunk_opts)
                })?;
                drop(logits_c);
                let loss_c = Tensor::from_storage_buffer(loss_buf, loss_shape, dtype);
                let loss_op = if dtype == op_dtype {
                    loss_c
                } else {
                    loss_c.to_dtype(op_dtype)?.sum_dims(&[], false)?
                };
                total_loss = Some(match total_loss {
                    None => loss_op,
                    Some(acc) => acc.add(&loss_op)?,
                });
            }

            let total = total_loss.ok_or_else(|| {
                FireError::BackendError("fused_linear_cross_entropy produced no chunks".into())
            })?;
            let result_op = if opts.reduction == ReductionMode::Mean {
                let denom = Tensor::full_with_dtype(&[], total_valid as f64, op_dtype, device)?;
                total.div(&denom)?
            } else {
                total
            };
            if op_dtype == dtype {
                Ok(result_op)
            } else {
                result_op.to_dtype(dtype)
            }
        })?;

        if !needs_grad {
            return Ok(raw_loss);
        }

        let saved_x = SavedTensor::save(&x)?;
        let saved_w = SavedTensor::save(&weight)?;
        let saved_b = bias_ref.map(SavedTensor::save).transpose()?;
        let saved_targets = SavedTensor::save(targets)?;
        let node = FusedLinearCrossEntropyBackward {
            state: SavedSlot::new((
                x,
                weight,
                bias_owned,
                saved_x,
                saved_w,
                saved_b,
                saved_targets,
            )),
            opts,
            chunk_size,
            total_valid,
        };
        Ok(raw_loss.attach_grad_fn(Arc::new(node)))
    }

    /// Embedding table lookup where `self` is weight `[V, D]` and `indices` is `I32`/`I64 [...]`.
    pub fn embedding(&self, indices: &Tensor) -> FireResult<Self> {
        validate_same_device("embedding", self, indices)?;
        validate_float_dtype("embedding", self)?;
        if self.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "embedding weight must be 2D [V, D], got {}",
                self.shape()
            )));
        }
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "embedding: indices must be I32 or I64, got {}",
                indices.dtype()
            )));
        }

        let (out_shape, out_buf, saved_idx_tensor) =
            match Tensor::with_views(&[self, indices], |views| {
                fire_backend::run_embedding(views[0], views[1])
            }) {
                Ok((s, b)) => (s, b, indices.clone()),
                Err(FireError::DTypeMismatch(_))
                    if indices.dtype() == DType::I64 && self.device() != Device::Igpu =>
                {
                    let idx_i32 = coerce_i64_to_i32_cpu_or_meta(indices, "embedding")?;
                    let (s, b) = Tensor::with_views(&[self, &idx_i32], |views| {
                        fire_backend::run_embedding(views[0], views[1])
                    })?;
                    (s, b, idx_i32)
                }
                Err(e) => return Err(e),
            };

        let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
            Some(Arc::new(EmbeddingBackward {
                state: SavedSlot::new((
                    self.clone(),
                    SavedTensor::save(indices)?,
                    SavedTensor::save(&saved_idx_tensor)?,
                )),
                vocab_size: self.dims()[0],
                embed_dim: self.dims()[1],
                weight_dtype: self.dtype(),
            }))
        } else {
            None
        };
        Ok(Self::from_buffer_with_grad(
            out_buf,
            out_shape,
            self.dtype(),
            grad_fn,
        ))
    }

    /// Embedding table lookup with fused output dtype cast (`F32`/`F16`/`BF16`).
    ///
    /// On CUDA, writes lookup outputs directly in `out_dtype` and accumulates gradients directly
    /// into `self.dtype()` without an extra cast pass.
    pub fn embedding_cast(&self, indices: &Tensor, out_dtype: DType) -> FireResult<Self> {
        validate_same_device("embedding_cast", self, indices)?;
        validate_float_dtype("embedding_cast", self)?;
        if !matches!(
            out_dtype,
            DType::F16 | DType::BF16 | DType::F32 | DType::F64
        ) {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_cast: out_dtype must be F16, BF16, F32, or F64, got {out_dtype}"
            )));
        }
        if self.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "embedding_cast weight must be 2D [V, D], got {}",
                self.shape()
            )));
        }
        if !matches!(indices.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "embedding_cast: indices must be I32 or I64, got {}",
                indices.dtype()
            )));
        }
        if out_dtype == self.dtype() {
            return self.embedding(indices);
        }

        if matches!(self.device(), Device::Cuda(_))
            && matches!(self.dtype(), DType::F32 | DType::F16 | DType::BF16)
            && matches!(out_dtype, DType::F32 | DType::F16 | DType::BF16)
        {
            let (out_shape, out_buf) = Tensor::with_views(&[self, indices], |v| {
                fire_backend::run_embedding_cast(v[0], v[1], out_dtype)
            })?;
            let grad_fn: Option<Arc<dyn GradNode>> = if is_grad_enabled() && self.requires_grad() {
                Some(Arc::new(EmbeddingCastBackward {
                    state: SavedSlot::new((self.clone(), SavedTensor::save(indices)?)),
                    vocab_size: self.dims()[0],
                    embed_dim: self.dims()[1],
                    weight_dtype: self.dtype(),
                }))
            } else {
                None
            };
            return Ok(Self::from_buffer_with_grad(
                out_buf, out_shape, out_dtype, grad_fn,
            ));
        }

        self.embedding(indices)?.to_dtype(out_dtype)
    }
}

#[cfg(test)]
mod tests {
    use fire_backend::{CrossEntropyOpts, ReductionMode};
    use fire_types::{DType, Device, FireResult};

    use crate::tensor::Tensor;

    #[test]
    fn loss_cross_entropy_bf16_and_f16_with_ignore_index() -> FireResult<()> {
        for dt in [DType::F16, DType::BF16] {
            let raw = Tensor::from_f32(
                &[
                    1.0, -2.0, 3.0, 0.5, // row 0
                    -1.0, 4.0, 0.0, 2.0, // row 1 (ignored)
                    0.25, 0.5, -0.5, 1.5, // row 2
                ],
                &[3, 4],
                Device::Cpu,
            )?
            .to_dtype(dt)?
            .with_requires_grad(true);
            let targets = Tensor::from_i64(&[2, -100, 3], &[3], Device::Cpu)?;
            let opts = CrossEntropyOpts {
                ignore_index: -100,
                reduction: ReductionMode::Mean,
                label_smoothing: 0.0,
            };
            let loss = raw
                .to_dtype(DType::F32)?
                .cross_entropy_ext(&targets, opts)?;
            assert_eq!(loss.dtype(), DType::F32);
            loss.backward()?;
            let g = raw.grad().expect("raw grad");
            assert_eq!(g.dtype(), dt);
            assert_eq!(g.dims(), &[3, 4]);
            let gv = g.to_f32_vec()?;
            assert_eq!(&gv[4..8], &[0.0, 0.0, 0.0, 0.0]);
            assert!(gv.iter().all(|v| v.is_finite()));
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUDA"]
    fn softcap15_cross_entropy_cuda_bf16_and_f16_fused_parity() -> FireResult<()> {
        let dev = Device::Cuda(0);
        let data = [
            -25.0, 2.0, 14.0, -1.5, // row 0
            3.0, -18.0, 0.5, 7.5, // row 1 (ignored)
            0.25, 12.0, -6.0, 4.0, // row 2
        ];
        let targets = Tensor::from_i64(&[2, -100, 1], &[3], dev)?;
        let opts = CrossEntropyOpts {
            ignore_index: -100,
            reduction: ReductionMode::Mean,
            label_smoothing: 0.1,
        };
        for dt in [DType::F16, DType::BF16] {
            let x_fused = Tensor::from_f32(&data, &[3, 4], dev)?
                .to_dtype(dt)?
                .with_requires_grad(true);
            let x_eager = Tensor::from_f32(&data, &[3, 4], dev)?
                .to_dtype(dt)?
                .with_requires_grad(true);

            let loss_fused = x_fused.softcap15()?.cross_entropy_ext(&targets, opts)?;
            loss_fused.backward()?;

            let cap = Tensor::full_with_dtype(&[], 15.0, DType::F32, dev)?;
            let sc_eager = x_eager.to_dtype(DType::F32)?.div(&cap)?.tanh()?.mul(&cap)?;
            let loss_eager = sc_eager.cross_entropy_ext(&targets, opts)?;
            loss_eager.backward()?;

            let g_fused = x_fused.grad().expect("fused grad");
            let g_eager = x_eager.grad().expect("eager grad");
            assert_eq!(g_fused.dtype(), dt);
            assert_eq!(g_eager.dtype(), dt);
            let fv = g_fused.to_f32_vec()?;
            let ev = g_eager.to_f32_vec()?;
            assert_eq!(&fv[4..8], &[0.0, 0.0, 0.0, 0.0]);
            for (i, (&a, &b)) in fv.iter().zip(&ev).enumerate() {
                assert!(
                    (a - b).abs() <= 2e-2,
                    "{dt:?} grad[{i}]: fused={a}, eager={b}"
                );
            }
        }
        Ok(())
    }

    struct MockCudaGuard {
        ordinal: usize,
    }

    impl MockCudaGuard {
        fn install(ordinal: usize) -> FireResult<Self> {
            let ctx = fire_backend::cuda::ops_dispatch::new_mock_cuda_context(ordinal)?;
            let _ = fire_backend::cuda::ops_dispatch::install_test_cuda_context(ordinal, ctx);
            Ok(Self { ordinal })
        }
    }

    impl Drop for MockCudaGuard {
        fn drop(&mut self) {
            let _ = fire_backend::cuda::ops_dispatch::remove_test_cuda_context(self.ordinal);
        }
    }

    #[test]
    fn softcap15_ce_create_graph_second_order_and_embedding_cast_validation() -> FireResult<()> {
        use fire_types::FireError;

        use crate::autograd::grad_ext;

        let _guard = MockCudaGuard::install(883)?;
        let dev = Device::Cuda(883);
        let data = [
            1.5f32, -2.0, 3.0, 0.5, // row 0
            -1.0, 4.0, 0.0, 2.0, // row 1 (ignored)
            0.25, 1.0, -0.5, 2.5, // row 2
        ];
        let targets = Tensor::from_i64(&[2, -100, 3], &[3], dev)?;
        let w_none = Tensor::from_f32(&[0.5, 1.5, -0.75], &[3], dev)?;
        let g_weight = Tensor::from_f32(
            &[
                0.2, -0.4, 0.7, 0.1, // row 0
                0.5, 0.5, 0.5, 0.5, // row 1
                -0.3, 0.8, -0.2, 0.6, // row 2
            ],
            &[3, 4],
            dev,
        )?;

        for red in [ReductionMode::Mean, ReductionMode::Sum, ReductionMode::None] {
            let opts = CrossEntropyOpts {
                ignore_index: -100,
                reduction: red,
                label_smoothing: 0.1,
            };
            // Reference 2nd-order derivative via fully differentiable eager ops.
            let x_ref = Tensor::from_f32(&data, &[3, 4], dev)?
                .to_dtype(DType::F16)?
                .detach()
                .with_requires_grad(true);
            let logits_ref = x_ref.to_dtype(DType::F32)?;
            let cap = Tensor::full(&[1], 15.0, dev)?;
            let z_ref = logits_ref.div(&cap)?.tanh()?.mul(&cap)?;
            let log_probs = z_ref.log_softmax(-1)?;
            let q_ref = Tensor::from_f32(
                &[
                    0.025, 0.025, 0.925, 0.025, // row 0 target=2
                    0.0, 0.0, 0.0, 0.0, // row 1 ignored
                    0.025, 0.025, 0.025, 0.925, // row 2 target=3
                ],
                &[3, 4],
                dev,
            )?;
            let row_loss = q_ref.mul(&log_probs)?.neg()?.sum_dim(1, false)?;
            let loss_ref = match red {
                ReductionMode::None => row_loss.mul(&w_none)?.sum_dims(&[], false)?,
                ReductionMode::Sum => row_loss.sum_dims(&[], false)?,
                ReductionMode::Mean => {
                    let two = Tensor::full(&[], 2.0, dev)?;
                    row_loss.sum_dims(&[], false)?.div(&two)?
                }
            };
            let g1_ref = grad_ext(
                &[loss_ref],
                std::slice::from_ref(&x_ref),
                None,
                false,
                true,
                false,
            )?[0]
                .clone()
                .expect("ref g1");
            let g1_ref_loss = g1_ref
                .to_dtype(DType::F32)?
                .mul(&g_weight)?
                .sum_dims(&[], false)?;
            let g2_ref = grad_ext(
                &[g1_ref_loss],
                std::slice::from_ref(&x_ref),
                None,
                false,
                false,
                false,
            )?[0]
                .clone()
                .expect("ref g2");
            let g2_ref_v = g2_ref.to_f32_vec()?;

            for use_lse in [false, true] {
                let x = Tensor::from_f32(&data, &[3, 4], dev)?
                    .to_dtype(DType::F16)?
                    .detach()
                    .with_requires_grad(true);
                let raw_loss = if use_lse {
                    x.softcap15_cross_entropy(&targets, opts)?
                } else {
                    x.softcap15()?.cross_entropy_ext(&targets, opts)?
                };
                let loss = if red == ReductionMode::None {
                    raw_loss.mul(&w_none)?.sum_dims(&[], false)?
                } else {
                    raw_loss
                };
                let g1 = grad_ext(&[loss], std::slice::from_ref(&x), None, false, true, false)?[0]
                    .clone()
                    .expect("fused g1");
                assert!(g1.requires_grad());
                let g1_loss = g1
                    .to_dtype(DType::F32)?
                    .mul(&g_weight)?
                    .sum_dims(&[], false)?;
                let g2 = grad_ext(
                    &[g1_loss],
                    std::slice::from_ref(&x),
                    None,
                    false,
                    false,
                    false,
                )?[0]
                    .clone()
                    .expect("fused g2");
                let g2_v = g2.to_f32_vec()?;
                assert_eq!(&g2_v[4..8], &[0.0, 0.0, 0.0, 0.0]);
                for (i, (&a, &b)) in g2_v.iter().zip(&g2_ref_v).enumerate() {
                    assert!(
                        (a - b).abs() <= 3e-2,
                        "red={red:?} lse={use_lse} idx={i}: got {a}, expected {b}"
                    );
                }
            }
        }

        // Uniform embedding_cast out_dtype validation (including when out_dtype == self.dtype()).
        let idx = Tensor::from_i64(&[0, 1], &[2], Device::Cpu)?;
        let w_i32 = Tensor::from_i32(&[1, 2, 3, 4], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            w_i32.embedding_cast(&idx, DType::I32),
            Err(FireError::DTypeMismatch(_))
        ));
        let w_fp8 = Tensor::ones(&[2, 2], DType::F32, Device::Cpu)?.to_dtype(DType::F8E4M3Fn)?;
        assert!(matches!(
            w_fp8.embedding_cast(&idx, DType::F8E4M3Fn),
            Err(FireError::DTypeMismatch(_))
        ));
        let w_f32 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        assert!(matches!(
            w_f32.embedding_cast(&idx, DType::I64),
            Err(FireError::DTypeMismatch(_))
        ));
        let y_f64 = w_f32.embedding_cast(&idx, DType::F64)?;
        assert_eq!(y_f64.dtype(), DType::F64);
        let w_f64 = Tensor::from_f64(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?;
        let y_f64_same = w_f64.embedding_cast(&idx, DType::F64)?;
        assert_eq!(y_f64_same.dtype(), DType::F64);
        Ok(())
    }
}
