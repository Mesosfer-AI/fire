use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use super::validate_float_tensor;
use crate::linear::Linear;
use crate::module::Module;

/// Hard shrinkage activation module matching `torch.nn.Hardshrink`.
///
/// Returns `x` where `|x| > lambd` and `0` where `|x| <= lambd`.
#[derive(Debug, Clone)]
pub struct Hardshrink {
    pub lambd: f64,
    training: bool,
}

impl Hardshrink {
    /// Creates a `Hardshrink` module with non-negative threshold `lambd` (PyTorch default `0.5`).
    pub fn new(lambd: f64) -> FireResult<Self> {
        if lambd.is_nan() || lambd < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Hardshrink lambd must be >= 0 and non-NaN, got {lambd}"
            )));
        }
        Ok(Self {
            lambd,
            training: true,
        })
    }

    /// Returns the configured shrinkage threshold `lambd`.
    #[inline]
    pub fn lambd(&self) -> f64 {
        self.lambd
    }

    /// Applies elementwise hard shrinkage to `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.hardshrink(self.lambd)
    }
}

impl Default for Hardshrink {
    fn default() -> Self {
        Self {
            lambd: 0.5,
            training: true,
        }
    }
}

impl Module for Hardshrink {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Hardshrink::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Memory-saving chunked `Linear + CrossEntropy` loss module wrapping
/// [`Tensor::fused_linear_cross_entropy`], matching `torch.nn.functional.linear_cross_entropy`.
#[derive(Debug, Clone)]
pub struct LinearCrossEntropyLoss {
    pub ignore_index: Option<i64>,
    pub reduction: ReductionMode,
    pub label_smoothing: f64,
    pub chunk_size: usize,
    training: bool,
}

impl LinearCrossEntropyLoss {
    /// Default row chunk size (`1024`) used by [`Self::default`].
    pub const DEFAULT_CHUNK_SIZE: usize = 1024;

    /// Creates a `LinearCrossEntropyLoss` module with optional `ignore_index`,
    /// `label_smoothing` in `[0.0, 1.0]`, `reduction`, and row `chunk_size >= 1`.
    pub fn new(
        ignore_index: Option<i64>,
        label_smoothing: f64,
        reduction: ReductionMode,
        chunk_size: usize,
    ) -> FireResult<Self> {
        if chunk_size == 0 {
            return Err(FireError::InvalidArgument(
                "LinearCrossEntropyLoss: chunk_size must be >= 1".into(),
            ));
        }
        if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "LinearCrossEntropyLoss: label_smoothing must be in [0.0, 1.0], got {label_smoothing}"
            )));
        }
        Ok(Self {
            ignore_index,
            reduction,
            label_smoothing,
            chunk_size,
            training: true,
        })
    }

    /// Creates a `LinearCrossEntropyLoss` from [`CrossEntropyOpts`] and `chunk_size`.
    pub fn from_opts(opts: CrossEntropyOpts, chunk_size: usize) -> FireResult<Self> {
        Self::new(
            Some(opts.ignore_index),
            f64::from(opts.label_smoothing),
            opts.reduction,
            chunk_size,
        )
    }

    /// Returns the [`CrossEntropyOpts`] passed to [`Tensor::fused_linear_cross_entropy`].
    #[inline]
    pub fn cross_entropy_opts(&self) -> CrossEntropyOpts {
        CrossEntropyOpts {
            ignore_index: self.ignore_index.unwrap_or(i64::MIN),
            reduction: self.reduction,
            label_smoothing: self.label_smoothing as f32,
        }
    }

    /// Computes chunked fused cross-entropy loss on hidden states `input [N, D]`, projection
    /// `weight [V, D]`, optional `bias [V]`, and class indices `target [N]`.
    pub fn forward(
        &self,
        input: &Tensor,
        weight: &Tensor,
        bias: Option<&Tensor>,
        target: &Tensor,
    ) -> FireResult<Tensor> {
        input.fused_linear_cross_entropy(
            weight,
            bias,
            target,
            self.cross_entropy_opts(),
            self.chunk_size,
        )
    }
}

impl Default for LinearCrossEntropyLoss {
    fn default() -> Self {
        Self {
            ignore_index: Some(-100),
            reduction: ReductionMode::Mean,
            label_smoothing: 0.0,
            chunk_size: Self::DEFAULT_CHUNK_SIZE,
            training: true,
        }
    }
}

impl Module for LinearCrossEntropyLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "LinearCrossEntropyLoss requires (input, weight, bias, target); call LinearCrossEntropyLoss::forward(&input, &weight, bias, &target)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Output returned by [`AdaptiveLogSoftmaxWithLoss::forward`], matching PyTorch's
/// `ASMoutput(output, loss)` named tuple.
#[derive(Debug, Clone)]
pub struct AsmOutput {
    /// Per-sample target log-probabilities (`[N]` for 2D inputs, `[]` for 1D inputs).
    pub output: Tensor,
    /// Scalar mean negative log-likelihood `-output.mean()`.
    pub loss: Tensor,
}

/// Tail cluster projection inside [`AdaptiveLogSoftmaxWithLoss`].
#[derive(Debug, Clone)]
pub enum TailCluster {
    /// Single linear projection `Linear(in_features, cluster_size, bias=false)`.
    Direct(Linear),
    /// Two-stage bottleneck projection `Linear(in_features, dim, bias=false)` followed by
    /// `Linear(dim, cluster_size, bias=false)` (used for all `div_value > 0`, matching PyTorch).
    Bottleneck { proj: Linear, out: Linear },
}

impl TailCluster {
    /// Projects `x [..., in_features]` to cluster logits `[..., cluster_size]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        match self {
            Self::Direct(lin) => lin.forward(x),
            Self::Bottleneck { proj, out } => {
                let hidden = proj.forward(x)?;
                out.forward(&hidden)
            }
        }
    }

    /// Returns the bottleneck projection layer when this cluster uses [`TailCluster::Bottleneck`].
    #[inline]
    pub fn proj(&self) -> Option<&Linear> {
        match self {
            Self::Direct(_) => None,
            Self::Bottleneck { proj, .. } => Some(proj),
        }
    }

    /// Returns the output projection layer producing cluster logits.
    #[inline]
    pub fn out(&self) -> &Linear {
        match self {
            Self::Direct(lin) => lin,
            Self::Bottleneck { out, .. } => out,
        }
    }

    /// Returns references to the underlying [`Linear`] layers in forward execution order.
    pub fn layers(&self) -> Vec<&Linear> {
        match self {
            Self::Direct(lin) => vec![lin],
            Self::Bottleneck { proj, out } => vec![proj, out],
        }
    }

    /// Returns all trainable parameters in this tail cluster.
    pub fn parameters(&self) -> Vec<Tensor> {
        match self {
            Self::Direct(lin) => lin.parameters(),
            Self::Bottleneck { proj, out } => {
                let mut params = proj.parameters();
                params.extend(out.parameters());
                params
            }
        }
    }

    /// Returns named parameters prefixed with `prefix` (matching PyTorch `tail.{i}.{0,1}.weight`).
    pub fn named_parameters(&self, prefix: &str) -> Vec<(String, Tensor)> {
        match self {
            Self::Direct(lin) => lin
                .named_parameters()
                .into_iter()
                .map(|(name, t)| (format!("{prefix}.0.{name}"), t))
                .collect(),
            Self::Bottleneck { proj, out } => {
                let mut out_params = Vec::with_capacity(2);
                for (name, t) in proj.named_parameters() {
                    out_params.push((format!("{prefix}.0.{name}"), t));
                }
                for (name, t) in out.named_parameters() {
                    out_params.push((format!("{prefix}.1.{name}"), t));
                }
                out_params
            }
        }
    }

    /// Moves all parameters in this tail cluster to `dev`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        match self {
            Self::Direct(lin) => Ok(Self::Direct(lin.to_device(dev)?)),
            Self::Bottleneck { proj, out } => Ok(Self::Bottleneck {
                proj: proj.to_device(dev)?,
                out: out.to_device(dev)?,
            }),
        }
    }

    /// Moves and/or casts all parameters in this tail cluster in place.
    pub fn to_device_dtype(
        &mut self,
        device: Option<Device>,
        dtype: Option<DType>,
    ) -> FireResult<()> {
        match self {
            Self::Direct(lin) => lin.to_device_dtype(device, dtype),
            Self::Bottleneck { proj, out } => {
                proj.to_device_dtype(device, dtype)?;
                out.to_device_dtype(device, dtype)
            }
        }
    }
}

/// Efficient softmax approximation for large output spaces matching
/// `torch.nn.AdaptiveLogSoftmaxWithLoss`.
#[derive(Debug, Clone)]
pub struct AdaptiveLogSoftmaxWithLoss {
    in_features: usize,
    n_classes: usize,
    cutoffs: Vec<usize>,
    shortlist_size: usize,
    n_clusters: usize,
    head_size: usize,
    div_value: f64,
    head: Linear,
    tail: Vec<TailCluster>,
    training: bool,
}

impl AdaptiveLogSoftmaxWithLoss {
    /// Creates an `AdaptiveLogSoftmaxWithLoss` module matching
    /// `torch.nn.AdaptiveLogSoftmaxWithLoss(in_features, n_classes, cutoffs, div_value, head_bias)`.
    ///
    /// Validates `in_features > 0`, `n_classes > 0`, non-empty strictly increasing `cutoffs`
    /// in `1..n_classes`, and finite `div_value > 0.0`.
    pub fn new(
        in_features: usize,
        n_classes: usize,
        cutoffs: impl AsRef<[usize]>,
        div_value: f64,
        head_bias: bool,
        seed: u64,
        device: Device,
    ) -> FireResult<Self> {
        if in_features == 0 || n_classes == 0 {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveLogSoftmaxWithLoss: in_features ({in_features}) and n_classes ({n_classes}) must be > 0"
            )));
        }
        if !div_value.is_finite() || div_value <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveLogSoftmaxWithLoss: div_value must be finite and > 0, got {div_value}"
            )));
        }
        let cutoffs_vec = cutoffs.as_ref().to_vec();
        if cutoffs_vec.is_empty() {
            return Err(FireError::InvalidArgument(
                "AdaptiveLogSoftmaxWithLoss: cutoffs must be non-empty".into(),
            ));
        }
        let mut prev = 0usize;
        for &c in &cutoffs_vec {
            if c <= prev || c >= n_classes {
                return Err(FireError::InvalidArgument(format!(
                    "AdaptiveLogSoftmaxWithLoss: cutoffs must be strictly increasing integers in 1..{n_classes}, got {cutoffs_vec:?}"
                )));
            }
            prev = c;
        }

        let shortlist_size = cutoffs_vec[0];
        let n_clusters = cutoffs_vec.len();
        let head_size = shortlist_size.checked_add(n_clusters).ok_or_else(|| {
            FireError::InvalidArgument("AdaptiveLogSoftmaxWithLoss: head_size overflow".into())
        })?;

        let head = Linear::new(in_features, head_size, head_bias, seed, device)?;
        let mut tail = Vec::with_capacity(n_clusters);
        let mut next_seed = seed.wrapping_add(1);

        for (i, &low) in cutoffs_vec.iter().enumerate() {
            let high = if i + 1 < n_clusters {
                cutoffs_vec[i + 1]
            } else {
                n_classes
            };
            let cluster_size = high - low;
            let exp_i = i32::try_from(i + 1).map_err(|_| {
                FireError::InvalidArgument(format!(
                    "AdaptiveLogSoftmaxWithLoss: cluster index {i} exceeds i32::MAX"
                ))
            })?;
            let denom = div_value.powi(exp_i);
            let raw_dim = (in_features as f64) / denom;
            if !raw_dim.is_finite() || raw_dim >= usize::MAX as f64 {
                return Err(FireError::InvalidArgument(format!(
                    "AdaptiveLogSoftmaxWithLoss: tail hidden dim overflows usize for cluster {i} (in_features={in_features}, div_value={div_value})"
                )));
            }
            let dim = if raw_dim < 1.0 { 1 } else { raw_dim as usize };
            let proj = Linear::new(in_features, dim, false, next_seed, device)?;
            next_seed = next_seed.wrapping_add(1);
            let out = Linear::new(dim, cluster_size, false, next_seed, device)?;
            next_seed = next_seed.wrapping_add(1);
            tail.push(TailCluster::Bottleneck { proj, out });
        }

        Ok(Self {
            in_features,
            n_classes,
            cutoffs: cutoffs_vec,
            shortlist_size,
            n_clusters,
            head_size,
            div_value,
            head,
            tail,
            training: true,
        })
    }

    #[inline]
    pub fn in_features(&self) -> usize {
        self.in_features
    }

    #[inline]
    pub fn n_classes(&self) -> usize {
        self.n_classes
    }

    #[inline]
    pub fn cutoffs(&self) -> &[usize] {
        &self.cutoffs
    }

    #[inline]
    pub fn shortlist_size(&self) -> usize {
        self.shortlist_size
    }

    #[inline]
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    #[inline]
    pub fn head_size(&self) -> usize {
        self.head_size
    }

    #[inline]
    pub fn div_value(&self) -> f64 {
        self.div_value
    }

    #[inline]
    pub fn head(&self) -> &Linear {
        &self.head
    }

    #[inline]
    pub fn tail(&self) -> &[TailCluster] {
        &self.tail
    }

    /// Moves all head and tail parameters to `dev`, preserving `requires_grad`.
    pub fn to_device(&self, dev: Device) -> FireResult<Self> {
        let head = self.head.to_device(dev)?;
        let mut tail = Vec::with_capacity(self.tail.len());
        for cluster in &self.tail {
            tail.push(cluster.to_device(dev)?);
        }
        Ok(Self {
            in_features: self.in_features,
            n_classes: self.n_classes,
            cutoffs: self.cutoffs.clone(),
            shortlist_size: self.shortlist_size,
            n_clusters: self.n_clusters,
            head_size: self.head_size,
            div_value: self.div_value,
            head,
            tail,
            training: self.training,
        })
    }

    fn validate_input(&self, op: &str, input: &Tensor) -> FireResult<(Tensor, bool)> {
        validate_float_tensor(op, input)?;
        if input.device() != self.head.weight().device() {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: input on {} does not match module device {}",
                input.device(),
                self.head.weight().device()
            )));
        }
        match input.rank() {
            1 => {
                if input.dims()[0] != self.in_features {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op}: expected 1D input [{}], got {}",
                        self.in_features,
                        input.shape()
                    )));
                }
                Ok((input.unsqueeze(0)?, true))
            }
            2 => {
                if input.dims()[1] != self.in_features {
                    return Err(FireError::ShapeMismatch(format!(
                        "{op}: expected 2D input [N, {}], got {}",
                        self.in_features,
                        input.shape()
                    )));
                }
                Ok((input.clone(), false))
            }
            _ => Err(FireError::ShapeMismatch(format!(
                "{op}: expected 1D or 2D input, got {}",
                input.shape()
            ))),
        }
    }

    fn full_log_prob_from_head(
        &self,
        input_2d: &Tensor,
        head_logits: &Tensor,
    ) -> FireResult<Tensor> {
        let head_lsm = head_logits.log_softmax(1)?;
        let shortlist_lp = head_lsm.narrow(1, 0, self.shortlist_size)?;
        let mut parts = Vec::with_capacity(1 + self.n_clusters);
        parts.push(shortlist_lp);
        for (cluster_idx, cluster) in self.tail.iter().enumerate() {
            let cluster_head_lp = head_lsm.narrow(1, self.shortlist_size + cluster_idx, 1)?;
            let tail_logits = cluster.forward(input_2d)?;
            let tail_lsm = tail_logits.log_softmax(1)?;
            parts.push(tail_lsm.add(&cluster_head_lp)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 1)
    }

    /// Computes target log-probabilities `output` (`[N]` or `[]`) and scalar NLL `loss = -output.mean()`,
    /// differentiable with respect to `input`, `head`, and active `tail` parameters.
    pub fn forward(&self, input: &Tensor, target: &Tensor) -> FireResult<AsmOutput> {
        let (input_2d, unbatched) =
            self.validate_input("AdaptiveLogSoftmaxWithLoss::forward", input)?;
        if !matches!(target.dtype(), DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "AdaptiveLogSoftmaxWithLoss::forward: target must be I32 or I64, got {}",
                target.dtype()
            )));
        }
        if target.device() != input.device() {
            return Err(FireError::DeviceMismatch(format!(
                "AdaptiveLogSoftmaxWithLoss::forward: target on {} differs from input on {}",
                target.device(),
                input.device()
            )));
        }
        let n = input_2d.dims()[0];
        if unbatched {
            if target.rank() != 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "AdaptiveLogSoftmaxWithLoss::forward: 1D input requires 0D scalar target, got {}",
                    target.shape()
                )));
            }
        } else if target.rank() != 1 || target.dims()[0] != n {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveLogSoftmaxWithLoss::forward: expected target shape [{n}], got {}",
                target.shape()
            )));
        }

        let dev = input.device();
        if n == 0 {
            let head_logits = self.head.forward(&input_2d)?;
            let output = head_logits.narrow(1, 0, 1)?.squeeze_dim(1)?;
            let loss = output.mean_dims(&[], false)?.neg()?;
            return Ok(AsmOutput { output, loss });
        }
        if dev == Device::Meta {
            let head_out = self.head.forward(&input_2d)?;
            let out_1d = Tensor::zeros(&[n], head_out.dtype(), Device::Meta)?;
            let output = if unbatched {
                out_1d.squeeze_dim(0)?
            } else {
                out_1d
            };
            let loss = Tensor::zeros(&[], head_out.dtype(), Device::Meta)?;
            return Ok(AsmOutput { output, loss });
        }

        let target_vals: Vec<i64> = if target.dtype() == DType::I32 {
            target.to_i32_vec()?.into_iter().map(i64::from).collect()
        } else {
            target.to_i64_vec()?
        };
        let mut head_target = Vec::with_capacity(n);
        let mut cluster_rows: Vec<Vec<i64>> = vec![Vec::new(); self.n_clusters];
        let mut cluster_rel_targets: Vec<Vec<i64>> = vec![Vec::new(); self.n_clusters];

        for (row_idx, &t_raw) in target_vals.iter().enumerate() {
            if t_raw < 0 || (t_raw as usize) >= self.n_classes {
                return Err(FireError::OutOfBounds(format!(
                    "AdaptiveLogSoftmaxWithLoss: target {t_raw} out of bounds for n_classes {}",
                    self.n_classes
                )));
            }
            let t = t_raw as usize;
            if t < self.shortlist_size {
                head_target.push(t as i64);
            } else {
                let cluster_idx = self.cutoffs.partition_point(|&c| c <= t).saturating_sub(1);
                head_target.push((self.shortlist_size + cluster_idx) as i64);
                cluster_rows[cluster_idx].push(row_idx as i64);
                cluster_rel_targets[cluster_idx].push((t - self.cutoffs[cluster_idx]) as i64);
            }
        }

        let head_logits = self.head.forward(&input_2d)?;
        let head_lsm = head_logits.log_softmax(1)?;
        let head_idx = Tensor::from_i64(&head_target, &[n, 1], dev)?;
        let mut output_1d = head_lsm.gather(1, &head_idx)?.squeeze_dim(1)?;

        for (cluster_idx, cluster) in self.tail.iter().enumerate() {
            let rows = &cluster_rows[cluster_idx];
            if rows.is_empty() {
                continue;
            }
            let k = rows.len();
            let rows_idx = Tensor::from_i64(rows, &[k], dev)?;
            let cluster_in = input_2d.index_select(0, &rows_idx)?;
            let cluster_logits = cluster.forward(&cluster_in)?;
            let cluster_lsm = cluster_logits.log_softmax(1)?;
            let rel_idx = Tensor::from_i64(&cluster_rel_targets[cluster_idx], &[k, 1], dev)?;
            let cluster_lp = cluster_lsm.gather(1, &rel_idx)?.squeeze_dim(1)?;
            output_1d = output_1d.scatter_add(0, &rows_idx, &cluster_lp)?;
        }

        let loss = output_1d.mean_dims(&[], false)?.neg()?;
        let output = if unbatched {
            output_1d.squeeze_dim(0)?
        } else {
            output_1d
        };
        Ok(AsmOutput { output, loss })
    }

    /// Computes full normalized log-probabilities over all `n_classes` classes (`[N, n_classes]`
    /// or `[n_classes]` for 1D input) such that `exp(log_prob).sum(dim=-1) == 1`.
    pub fn log_prob(&self, input: &Tensor) -> FireResult<Tensor> {
        let (input_2d, unbatched) =
            self.validate_input("AdaptiveLogSoftmaxWithLoss::log_prob", input)?;
        let head_logits = self.head.forward(&input_2d)?;
        let lp_2d = self.full_log_prob_from_head(&input_2d, &head_logits)?;
        if unbatched {
            lp_2d.squeeze_dim(0)
        } else {
            Ok(lp_2d)
        }
    }

    /// Returns predicted class indices (`DType::I64`, shape `[N]` or `[]` for 1D input)
    /// matching PyTorch's `AdaptiveLogSoftmaxWithLoss.predict`.
    pub fn predict(&self, input: &Tensor) -> FireResult<Tensor> {
        let (input_2d, unbatched) =
            self.validate_input("AdaptiveLogSoftmaxWithLoss::predict", input)?;
        let n = input_2d.dims()[0];
        let dev = input.device();
        let out_dims: &[usize] = if unbatched { &[] } else { &[n] };
        if n == 0 || dev == Device::Meta {
            return Tensor::zeros(out_dims, DType::I64, dev);
        }

        no_grad(|| -> FireResult<Tensor> {
            let head_logits = self.head.forward(&input_2d)?;
            let head_arg = head_logits.argmax_dim(1, false)?;
            let mut preds: Vec<i64> = head_arg.to_i32_vec()?.into_iter().map(i64::from).collect();
            let tail_rows: Vec<i64> = preds
                .iter()
                .enumerate()
                .filter_map(|(i, &p)| (p as usize >= self.shortlist_size).then_some(i as i64))
                .collect();
            if tail_rows.is_empty() {
                return Tensor::from_i64(&preds, out_dims, dev);
            }
            if tail_rows.len() == n {
                let full_lp = self.full_log_prob_from_head(&input_2d, &head_logits)?;
                let full_arg = full_lp.argmax_dim(1, false)?.to_dtype(DType::I64)?;
                return if unbatched {
                    full_arg.squeeze_dim(0)
                } else {
                    Ok(full_arg)
                };
            }
            let rows_idx = Tensor::from_i64(&tail_rows, &[tail_rows.len()], dev)?;
            let sub_in = input_2d.index_select(0, &rows_idx)?;
            let sub_head = head_logits.index_select(0, &rows_idx)?;
            let sub_lp = self.full_log_prob_from_head(&sub_in, &sub_head)?;
            let sub_preds: Vec<i64> = sub_lp
                .argmax_dim(1, false)?
                .to_i32_vec()?
                .into_iter()
                .map(i64::from)
                .collect();
            for (&row_i, pred) in tail_rows.iter().zip(sub_preds) {
                preds[row_i as usize] = pred;
            }
            Tensor::from_i64(&preds, out_dims, dev)
        })
    }

    /// Returns all trainable parameters (`head` followed by each `tail` cluster).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = self.head.parameters();
        for cluster in &self.tail {
            params.extend(cluster.parameters());
        }
        params
    }

    /// Returns named parameters matching PyTorch keys (`head.{weight,bias}`, `tail.{i}.{0,1}.weight`).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::new();
        for (name, t) in self.head.named_parameters() {
            params.push((format!("head.{name}"), t));
        }
        for (i, cluster) in self.tail.iter().enumerate() {
            params.extend(cluster.named_parameters(&format!("tail.{i}")));
        }
        params
    }
}

impl Module for AdaptiveLogSoftmaxWithLoss {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "AdaptiveLogSoftmaxWithLoss requires (input, target); call AdaptiveLogSoftmaxWithLoss::forward(&input, &target) or log_prob(&input)".into(),
        ))
    }

    fn parameters(&self) -> Vec<Tensor> {
        AdaptiveLogSoftmaxWithLoss::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        AdaptiveLogSoftmaxWithLoss::named_parameters(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.head.to_device_dtype(device, dtype)?;
        for cluster in &mut self.tail {
            cluster.to_device_dtype(device, dtype)?;
        }
        Ok(())
    }
}
