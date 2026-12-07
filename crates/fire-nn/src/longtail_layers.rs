//! Wave 13 long-tail neural network layers matching PyTorch 2.14.1 semantics:
//! [`Hardshrink`], [`LinearCrossEntropyLoss`], [`AdaptiveLogSoftmaxWithLoss`] (with [`AsmOutput`]
//! and [`TailCluster`]), [`FeatureAlphaDropout`] / [`feature_alpha_dropout`], and lightweight
//! weight parametrizations ([`Parametrization`], [`AffineParametrization`], [`ParametrizedLinear`]).

use fire_backend::{CrossEntropyOpts, ReductionMode};
use fire_tensor::{no_grad, Tensor};
use fire_types::{with_default_generator, DType, Device, FireError, FireResult, Generator};

use crate::linear::Linear;
use crate::module::Module;

/// Exact PyTorch SELU negative saturation fixed point (`-SELU_ALPHA * SELU_SCALE`).
const ALPHA_DROPOUT_PRIME: f64 = -1.758_099_340_847_376_6;

// ============================================================================
// Internal Shared Helpers
// ============================================================================

fn validate_float_tensor(op: &str, x: &Tensor) -> FireResult<()> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: expected floating-point dtype, got {}",
            x.dtype()
        )));
    }
    Ok(())
}

fn validate_dropout_p(op: &str, p: f64) -> FireResult<()> {
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: dropout probability p must be in [0.0, 1.0], got {p}"
        )));
    }
    Ok(())
}

fn with_rng<R, F>(gen: Option<&mut Generator>, f: F) -> FireResult<R>
where
    F: FnOnce(&mut Generator) -> FireResult<R>,
{
    match gen {
        Some(g) => f(g),
        None => with_default_generator(f),
    }
}

#[inline]
fn next_uniform_01_f64(rng: &mut Generator) -> f64 {
    ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

fn f64_vec_to_tensor(
    vals: &[f64],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    match dtype {
        DType::F64 => Tensor::from_f64(vals, shape, device),
        DType::F32 => {
            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32s, shape, device)
        }
        other => {
            let t = Tensor::from_f64(vals, shape, Device::Cpu)?.to_dtype(other)?;
            if device == Device::Cpu {
                Ok(t)
            } else {
                t.to_device(device)
            }
        }
    }
}

// ============================================================================
// Hardshrink
// ============================================================================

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

// ============================================================================
// LinearCrossEntropyLoss
// ============================================================================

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

// ============================================================================
// AdaptiveLogSoftmaxWithLoss
// ============================================================================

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

// ============================================================================
// FeatureAlphaDropout & feature_alpha_dropout
// ============================================================================

/// Applies channel-wise self-normalizing SELU alpha dropout matching
/// `torch.nn.functional.feature_alpha_dropout`.
///
/// Drops entire feature channels of shape `[N, C, 1, ...]` with probability `p`, replacing
/// dropped channels with `alpha = -1.7580993408473766` and applying the affine rescaling
/// `a = (q + alpha^2 * q * p)^(-0.5)`, `b = -a * (1 - q) * alpha` where `q = 1 - p` so that
/// zero mean and unit variance are preserved.
pub fn feature_alpha_dropout(x: &Tensor, p: f64, training: bool) -> FireResult<Tensor> {
    feature_alpha_dropout_with_gen(x, p, training, None)
}

/// Applies [`feature_alpha_dropout`] using an explicit optional [`Generator`] (or the global
/// default generator when `gen` is `None`).
pub fn feature_alpha_dropout_with_gen(
    x: &Tensor,
    p: f64,
    training: bool,
    gen: Option<&mut Generator>,
) -> FireResult<Tensor> {
    validate_float_tensor("feature_alpha_dropout", x)?;
    validate_dropout_p("feature_alpha_dropout", p)?;
    if !training || p == 0.0 || x.numel() == 0 {
        return Ok(x.clone());
    }
    if p == 1.0 {
        let zeros = Tensor::zeros_like(x)?;
        return x.mul(&zeros);
    }
    let rank = x.rank();
    if rank < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "feature_alpha_dropout requires input with rank >= 2 ([N, C, ...]), got {}",
            x.shape()
        )));
    }

    let mut mask_shape = Vec::with_capacity(rank);
    mask_shape.push(x.dims()[0]);
    mask_shape.push(x.dims()[1]);
    mask_shape.resize(rank, 1);

    if x.device() == Device::Meta {
        let mask = Tensor::zeros(&mask_shape, x.dtype(), Device::Meta)?;
        return x.mul(&mask);
    }

    let q = 1.0 - p;
    let alpha = ALPHA_DROPOUT_PRIME;
    let a = (q + alpha * alpha * q * p).powf(-0.5);
    let b = -a * (1.0 - q) * alpha;
    let drop_shift = a * alpha + b;

    let num_channels = x.dims()[0].checked_mul(x.dims()[1]).ok_or_else(|| {
        FireError::InvalidArgument(format!(
            "feature_alpha_dropout: channel count overflow for shape {}",
            x.shape()
        ))
    })?;

    let (scale_vals, shift_vals) = with_rng(gen, |rng| {
        let mut sv = Vec::with_capacity(num_channels);
        let mut bv = Vec::with_capacity(num_channels);
        for _ in 0..num_channels {
            if next_uniform_01_f64(rng) >= p {
                sv.push(a);
                bv.push(b);
            } else {
                sv.push(0.0);
                bv.push(drop_shift);
            }
        }
        Ok((sv, bv))
    })?;

    let (scale_t, shift_t) = no_grad(|| -> FireResult<(Tensor, Tensor)> {
        Ok((
            f64_vec_to_tensor(&scale_vals, &mask_shape, x.dtype(), x.device())?,
            f64_vec_to_tensor(&shift_vals, &mask_shape, x.dtype(), x.device())?,
        ))
    })?;
    x.mul(&scale_t)?.add(&shift_t)
}

/// Channel-wise self-normalizing SELU alpha dropout layer matching `torch.nn.FeatureAlphaDropout`.
#[derive(Debug, Clone)]
pub struct FeatureAlphaDropout {
    pub p: f64,
    pub training: bool,
}

impl FeatureAlphaDropout {
    /// Exact PyTorch SELU negative saturation fixed point (`-SELU_ALPHA * SELU_SCALE`).
    pub const ALPHA: f64 = ALPHA_DROPOUT_PRIME;

    /// Creates a `FeatureAlphaDropout` layer with drop probability `p` in `[0.0, 1.0]`
    /// (PyTorch default `0.5`).
    pub fn new(p: f64) -> FireResult<Self> {
        validate_dropout_p("FeatureAlphaDropout", p)?;
        Ok(Self { p, training: true })
    }

    /// Returns the configured drop probability `p`.
    #[inline]
    pub fn p(&self) -> f64 {
        self.p
    }

    /// Sets training (`true`) or evaluation (`false`) mode.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    /// Sets evaluation mode (`training = false`).
    pub fn eval(&mut self) {
        self.training = false;
    }

    /// Returns `true` when in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Applies channel-wise self-normalizing alpha dropout to `x`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        feature_alpha_dropout(x, self.p, self.training)
    }
}

impl Default for FeatureAlphaDropout {
    fn default() -> Self {
        Self {
            p: 0.5,
            training: true,
        }
    }
}

impl Module for FeatureAlphaDropout {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FeatureAlphaDropout::forward(self, x)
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

// ============================================================================
// Lightweight Weight Parametrizations (`torch.nn.utils.parametrize`)
// ============================================================================

/// Differentiable parameter transform applied dynamically before module forward passes,
/// mirroring `torch.nn.utils.parametrize`.
pub trait Parametrization: Send + Sync {
    /// Transforms `original` into the effective parameter tensor used during `forward`.
    fn forward(&self, original: &Tensor) -> FireResult<Tensor>;
}

/// Elementwise affine parametrization computing `original * scale + bias`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineParametrization {
    pub scale: f64,
    pub bias: f64,
}

impl AffineParametrization {
    /// Creates an affine parametrization `w' = w * scale + bias`.
    #[inline]
    pub fn new(scale: f64, bias: f64) -> Self {
        Self { scale, bias }
    }
}

impl Parametrization for AffineParametrization {
    fn forward(&self, original: &Tensor) -> FireResult<Tensor> {
        let scaled = if self.scale == 1.0 {
            original.clone()
        } else {
            let scale_t =
                Tensor::full_with_dtype(&[], self.scale, original.dtype(), original.device())?;
            original.mul(&scale_t)?
        };
        if self.bias == 0.0 {
            Ok(scaled)
        } else {
            let bias_t = Tensor::full_with_dtype(&[], self.bias, scaled.dtype(), scaled.device())?;
            scaled.add(&bias_t)
        }
    }
}

/// Lightweight wrapper around [`Linear`] supporting dynamically composed weight parametrizations
/// (`torch.nn.utils.parametrize.register_parametrization` / `remove_parametrizations` semantics).
pub struct ParametrizedLinear {
    base: Linear,
    weight_parametrizations: Vec<Box<dyn Parametrization>>,
}

impl std::fmt::Debug for ParametrizedLinear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParametrizedLinear")
            .field("base", &self.base)
            .field(
                "weight_parametrizations",
                &self.weight_parametrizations.len(),
            )
            .finish()
    }
}

impl ParametrizedLinear {
    /// Wraps `base` with an initially empty weight parametrization chain.
    #[inline]
    pub fn new(base: Linear) -> Self {
        Self {
            base,
            weight_parametrizations: Vec::new(),
        }
    }

    /// Appends a parametrization to the weight transform chain (applied in registration order).
    pub fn register_weight_parametrization(&mut self, p: impl Parametrization + 'static) {
        self.weight_parametrizations.push(Box::new(p));
    }

    /// Returns `true` when at least one weight parametrization is currently registered.
    #[inline]
    pub fn is_parametrized(&self) -> bool {
        !self.weight_parametrizations.is_empty()
    }

    /// Evaluates all registered weight parametrizations in order on `self.base.weight()`.
    pub fn effective_weight(&self) -> FireResult<Tensor> {
        let mut weight = self.base.weight().clone();
        for p in &self.weight_parametrizations {
            weight = p.forward(&weight)?;
        }
        Ok(weight)
    }

    /// Projects `x [..., in_features]` using [`Self::effective_weight`] and the optional bias.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let eff_w = self.effective_weight()?;
        if eff_w.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ParametrizedLinear effective weight must be 2D [out_f, in_f], got {}",
                eff_w.shape()
            )));
        }
        let out_features = eff_w.dims()[0];
        let in_features = eff_w.dims()[1];
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "ParametrizedLinear expects rank >= 2 input [..., {in_features}], got {}",
                x.shape()
            )));
        }
        let last_dim = x.dims()[x.rank() - 1];
        if last_dim != in_features {
            return Err(FireError::ShapeMismatch(format!(
                "ParametrizedLinear input trailing dim {last_dim} does not match in_features {in_features}"
            )));
        }
        if x.device() != eff_w.device() {
            return Err(FireError::DeviceMismatch(format!(
                "ParametrizedLinear input on {} does not match weight on {}",
                x.device(),
                eff_w.device()
            )));
        }

        let add_bias = |y: Tensor, b: &Tensor| -> FireResult<Tensor> {
            if fire_tensor::is_autocast_enabled()
                && b.dtype() == DType::F32
                && matches!(y.dtype(), DType::BF16 | DType::F16)
            {
                let b_cast = b.to_dtype(y.dtype())?;
                y.add(&b_cast)
            } else {
                y.add(b)
            }
        };

        let wt = eff_w.t()?;
        if x.rank() == 2 {
            let y = x.matmul(&wt)?;
            return match self.base.bias() {
                Some(b) => add_bias(y, b),
                None => Ok(y),
            };
        }

        let leading = &x.dims()[..x.rank() - 1];
        let rows: usize = leading.iter().copied().product();
        let x2d = x.reshape(&[rows, in_features])?;
        let mut y2d = x2d.matmul(&wt)?;
        if let Some(b) = self.base.bias() {
            y2d = add_bias(y2d, b)?;
        }
        let mut out_dims = Vec::with_capacity(x.rank());
        out_dims.extend_from_slice(leading);
        out_dims.push(out_features);
        y2d.reshape(&out_dims)
    }

    /// Removes all weight parametrizations.
    ///
    /// If `leave_parametrized` is `true`, replaces `self.base`'s weight with
    /// `self.effective_weight()?.detach()` (preserving `requires_grad`) before clearing the chain.
    /// Otherwise restores the original unparametrized weight and clears the chain.
    pub fn remove_weight_parametrizations(&mut self, leave_parametrized: bool) -> FireResult<()> {
        if self.weight_parametrizations.is_empty() {
            return Ok(());
        }
        if leave_parametrized {
            let req_grad = self.base.weight().requires_grad();
            let eff = no_grad(|| self.effective_weight())?.detach();
            let materialized = if req_grad {
                eff.with_requires_grad(true)
            } else {
                eff
            };
            self.base = Linear::from_weights(materialized, self.base.bias().cloned())?;
        }
        self.weight_parametrizations.clear();
        Ok(())
    }

    /// Consumes the wrapper and returns the underlying [`Linear`] layer.
    #[inline]
    pub fn into_inner(self) -> Linear {
        self.base
    }

    /// Returns a shared reference to the underlying [`Linear`] layer.
    #[inline]
    pub fn linear(&self) -> &Linear {
        &self.base
    }
}

impl Module for ParametrizedLinear {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ParametrizedLinear::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        self.base.parameters()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        self.base.named_parameters()
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        self.base.to_device_dtype(device, dtype)
    }
}

#[cfg(test)]
mod tests {
    use fire_tensor::Tensor;
    use fire_types::{DType, Device, FireError, FireResult, Generator};

    use super::*;

    #[test]
    fn hardshrink_validation_and_forward_backward() -> FireResult<()> {
        assert!(matches!(
            Hardshrink::new(-0.1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            Hardshrink::new(f64::NAN),
            Err(FireError::InvalidArgument(_))
        ));
        let hs = Hardshrink::new(0.5)?;
        let x = Tensor::from_f32(&[-1.0, -0.5, 0.0, 0.5, 1.2], &[5], Device::Cpu)?
            .with_requires_grad(true);
        let y = hs.forward(&x)?;
        let yv = y.to_f32_vec()?;
        assert!((yv[0] - (-1.0)).abs() < 1e-6);
        assert_eq!(yv[1], 0.0);
        assert_eq!(yv[2], 0.0);
        assert_eq!(yv[3], 0.0);
        assert!((yv[4] - 1.2).abs() < 1e-6);
        y.sum_dims(&[], false)?.backward()?;
        let gx = x.grad().expect("grad_x").to_f32_vec()?;
        assert_eq!(gx, vec![1.0, 0.0, 0.0, 0.0, 1.0]);
        Ok(())
    }

    #[test]
    fn linear_cross_entropy_loss_matches_unfused_and_gradients() -> FireResult<()> {
        assert!(matches!(
            LinearCrossEntropyLoss::new(None, 0.0, ReductionMode::Mean, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            LinearCrossEntropyLoss::new(None, -0.1, ReductionMode::Mean, 4),
            Err(FireError::InvalidArgument(_))
        ));
        let loss_mod = LinearCrossEntropyLoss::new(Some(-100), 0.1, ReductionMode::Mean, 2)?;
        let x =
            Tensor::deterministic_sin(&[5, 4], 11.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let w =
            Tensor::deterministic_sin(&[6, 4], 12.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let b = Tensor::deterministic_sin(&[6], 13.0, 0.2, Device::Cpu)?.with_requires_grad(true);
        let tgt = Tensor::from_i32(&[0, 3, -100, 5, 2], &[5], Device::Cpu)?;

        let loss = loss_mod.forward(&x, &w, Some(&b), &tgt)?;
        loss.backward()?;

        let x_ref = x.detach().with_requires_grad(true);
        let w_ref = w.detach().with_requires_grad(true);
        let b_ref = b.detach().with_requires_grad(true);
        let logits = x_ref.matmul(&w_ref.t()?)?.add(&b_ref)?;
        let ref_loss = logits.cross_entropy_ext(&tgt, loss_mod.cross_entropy_opts())?;
        ref_loss.backward()?;

        assert!((loss.to_f32_vec()?[0] - ref_loss.to_f32_vec()?[0]).abs() < 1e-5);
        for (&a, &e) in x
            .grad()
            .expect("grad_x")
            .to_f32_vec()?
            .iter()
            .zip(x_ref.grad().expect("ref_gx").to_f32_vec()?.iter())
        {
            assert!((a - e).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn adaptive_log_softmax_forward_log_prob_predict_and_grad() -> FireResult<()> {
        assert!(matches!(
            AdaptiveLogSoftmaxWithLoss::new(8, 10, &[] as &[usize], 2.0, false, 1, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            AdaptiveLogSoftmaxWithLoss::new(8, 10, [5, 5], 2.0, false, 1, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            AdaptiveLogSoftmaxWithLoss::new(8, 10, [0, 5], 2.0, false, 1, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 10], 2.0, false, 1, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 5], 0.0, false, 1, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));

        let asm = AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 5], 2.0, true, 42, Device::Cpu)?;
        assert_eq!(asm.shortlist_size(), 2);
        assert_eq!(asm.n_clusters(), 2);
        assert_eq!(asm.head_size(), 4);

        let x =
            Tensor::deterministic_sin(&[4, 8], 101.0, 0.9, Device::Cpu)?.with_requires_grad(true);
        let tgt = Tensor::from_i32(&[0, 3, 7, 1], &[4], Device::Cpu)?;

        let out = asm.forward(&x, &tgt)?;
        let lp = asm.log_prob(&x)?;
        let pred = asm.predict(&x)?;

        assert_eq!(out.output.dims(), &[4]);
        assert!(out.loss.dims().is_empty());
        assert_eq!(lp.dims(), &[4, 10]);
        assert_eq!(pred.dims(), &[4]);
        assert_eq!(pred.dtype(), DType::I64);

        // exp(log_prob) sums to 1 per sample, and forward output matches log_prob[i, target[i]].
        let lp_vals = lp.to_f32_vec()?;
        let out_vals = out.output.to_f32_vec()?;
        let tgts = [0usize, 3, 7, 1];
        for (i, &t) in tgts.iter().enumerate() {
            let row = &lp_vals[i * 10..(i + 1) * 10];
            let prob_sum: f32 = row.iter().map(|v| v.exp()).sum();
            assert!((prob_sum - 1.0).abs() < 1e-5, "row {i} sum={prob_sum}");
            assert!((out_vals[i] - row[t]).abs() < 1e-5);
        }

        // Predictions match argmax of log_prob.
        let pred_vals = pred.to_i64_vec()?;
        let expected_pred: Vec<i64> = lp
            .argmax_dim(1, false)?
            .to_i32_vec()?
            .into_iter()
            .map(i64::from)
            .collect();
        assert_eq!(pred_vals, expected_pred);

        // Loss equals -mean(output) and differentiates wrt input, head, and both tail clusters.
        let mean_nll = -out_vals.iter().sum::<f32>() / 4.0;
        assert!((out.loss.to_f32_vec()?[0] - mean_nll).abs() < 1e-5);
        out.loss.backward()?;
        assert!(x.grad().is_some());
        for p in asm.parameters() {
            assert!(p.grad().is_some());
        }

        // div_value == 1.0 uses the same 2-layer Bottleneck(in_features -> in_features -> cluster_size)
        // as PyTorch 2.14.1 (`tail.{i}.0.weight` [in_features, in_features], `tail.{i}.1.weight` [cluster_size, in_features]).
        let asm_unit = AdaptiveLogSoftmaxWithLoss::new(6, 9, [3, 6], 1.0, false, 7, Device::Cpu)?;
        for (i, cluster) in asm_unit.tail().iter().enumerate() {
            match cluster {
                TailCluster::Bottleneck { proj, out } => {
                    assert_eq!(proj.weight().dims(), &[6, 6], "cluster {i} proj shape");
                    assert_eq!(out.weight().dims(), &[3, 6], "cluster {i} out shape");
                }
                TailCluster::Direct(_) => {
                    panic!("div_value == 1.0 must build 2-layer TailCluster::Bottleneck");
                }
            }
        }
        let unit_names: Vec<String> = asm_unit
            .named_parameters()
            .into_iter()
            .map(|(k, _)| k)
            .collect();
        assert_eq!(
            unit_names,
            vec![
                "head.weight",
                "tail.0.0.weight",
                "tail.0.1.weight",
                "tail.1.0.weight",
                "tail.1.1.weight",
            ]
        );

        // div_value < 1.0 overflowing hidden dim returns InvalidArgument (does not silently clamp to 1).
        assert!(matches!(
            AdaptiveLogSoftmaxWithLoss::new(8, 10, [2, 5], 1e-200, false, 1, Device::Cpu),
            Err(FireError::InvalidArgument(_))
        ));
        // div_value > 1.0 causing raw_dim < 1.0 clamps hidden dim to 1.
        let asm_small =
            AdaptiveLogSoftmaxWithLoss::new(4, 10, [2, 5], 100.0, false, 1, Device::Cpu)?;
        assert_eq!(asm_small.tail()[0].proj().expect("proj").out_features(), 1);
        assert_eq!(asm_small.tail()[1].proj().expect("proj").out_features(), 1);

        // Empty batch (n == 0) preserves autograd grad_fn and dtype validation.
        let empty_x = Tensor::zeros(&[0, 8], DType::F32, Device::Cpu)?.with_requires_grad(true);
        let empty_t = Tensor::zeros(&[0], DType::I64, Device::Cpu)?;
        let empty_out = asm.forward(&empty_x, &empty_t)?;
        assert_eq!(empty_out.output.dims(), &[0]);
        assert!(empty_out.output.requires_grad());
        assert!(empty_out.loss.requires_grad());
        empty_out.loss.backward()?;
        assert!(empty_x.grad().is_some());

        let empty_lp = asm.log_prob(&empty_x)?;
        assert_eq!(empty_lp.dims(), &[0, 10]);
        assert!(empty_lp.requires_grad());

        let empty_f64 = Tensor::zeros(&[0, 8], DType::F64, Device::Cpu)?;
        assert!(asm.forward(&empty_f64, &empty_t).is_err());
        assert!(asm.log_prob(&empty_f64).is_err());
        Ok(())
    }

    #[test]
    fn feature_alpha_dropout_eval_channel_drop_and_grad() -> FireResult<()> {
        assert!(matches!(
            FeatureAlphaDropout::new(-0.1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            FeatureAlphaDropout::new(1.1),
            Err(FireError::InvalidArgument(_))
        ));

        let x = Tensor::deterministic_sin(&[2, 6, 3, 3], 77.0, 1.0, Device::Cpu)?
            .with_requires_grad(true);
        let mut fad = FeatureAlphaDropout::new(0.5)?;
        fad.eval();
        let eval_out = fad.forward(&x)?;
        assert_eq!(eval_out.to_f32_vec()?, x.to_f32_vec()?);

        // Training mode: each [H, W] channel slice is either all dropped to the exact constant
        // `a * alpha + b` or affine-rescaled `a * x + b`.
        let mut gen = Generator::new(99);
        let y = feature_alpha_dropout_with_gen(&x, 0.5, true, Some(&mut gen))?;
        let yv = y.to_f32_vec()?;
        let xv = x.to_f32_vec()?;
        let q = 0.5_f64;
        let alpha = FeatureAlphaDropout::ALPHA;
        let a = (q + alpha * alpha * q * 0.5).powf(-0.5) as f32;
        let b = (-f64::from(a) * 0.5 * alpha) as f32;
        let dropped_val = a * (alpha as f32) + b;

        for ch in 0..12 {
            let slice_y = &yv[ch * 9..(ch + 1) * 9];
            let slice_x = &xv[ch * 9..(ch + 1) * 9];
            let is_dropped = slice_y.iter().all(|&v| (v - dropped_val).abs() < 1e-5);
            let is_kept = slice_y
                .iter()
                .zip(slice_x.iter())
                .all(|(&vy, &vx)| (vy - (a * vx + b)).abs() < 1e-5);
            assert!(is_dropped || is_kept, "channel {ch} mixed kept/dropped");
        }

        // Backward produces `a` on kept channels and `0` on dropped channels.
        y.sum_dims(&[], false)?.backward()?;
        let gx = x.grad().expect("grad_x").to_f32_vec()?;
        assert!(gx.iter().all(|&g| g == 0.0 || (g - a).abs() < 1e-5));

        // p == 1.0 runs before rank < 2 check (matching live PyTorch 2.14.1).
        let x1d = Tensor::from_f32(&[1.0, -2.0, 3.0], &[3], Device::Cpu)?.with_requires_grad(true);
        let y1d_drop = feature_alpha_dropout(&x1d, 1.0, true)?;
        assert_eq!(y1d_drop.to_f32_vec()?, vec![0.0, 0.0, 0.0]);
        assert!(y1d_drop.requires_grad());
        y1d_drop.sum_dims(&[], false)?.backward()?;
        assert_eq!(
            x1d.grad().expect("grad_1d").to_f32_vec()?,
            vec![0.0, 0.0, 0.0]
        );

        let x0d = Tensor::from_f32(&[2.5], &[], Device::Cpu)?.with_requires_grad(true);
        let y0d_drop = feature_alpha_dropout(&x0d, 1.0, true)?;
        assert_eq!(y0d_drop.to_f32_vec()?, vec![0.0]);
        assert!(y0d_drop.requires_grad());

        // Non-empty rank < 2 with 0 < p < 1 still fails with ShapeMismatch.
        assert!(matches!(
            feature_alpha_dropout(&x1d, 0.5, true),
            Err(FireError::ShapeMismatch(_))
        ));
        // Empty 1D tensor returns clone (matching live PyTorch 2.14.1).
        let x1d_empty = Tensor::zeros(&[0], DType::F32, Device::Cpu)?;
        assert_eq!(feature_alpha_dropout(&x1d_empty, 0.5, true)?.dims(), &[0]);
        Ok(())
    }

    #[test]
    fn parametrized_linear_forward_backward_and_removal() -> FireResult<()> {
        let orig_w = Tensor::from_f32(&[1.0, 2.0, 3.0, -1.0, 0.5, 4.0], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let orig_b = Tensor::from_f32(&[0.25, -0.5], &[2], Device::Cpu)?.with_requires_grad(true);
        let base = Linear::from_weights(orig_w.clone(), Some(orig_b))?;
        let mut pl = ParametrizedLinear::new(base);
        assert!(!pl.is_parametrized());

        let x = Tensor::from_f32(&[1.0, -1.0, 2.0, 0.5, 1.5, -0.5], &[2, 3], Device::Cpu)?
            .with_requires_grad(true);
        let y_unparam = pl.forward(&x)?;
        let y_base = pl.linear().forward(&x)?;
        assert_eq!(y_unparam.to_f32_vec()?, y_base.to_f32_vec()?);

        // Chain two affine parametrizations: w1 = 2*w + 1, w2 = 1.5*w1 - 0.5 = 3*w + 1.
        pl.register_weight_parametrization(AffineParametrization::new(2.0, 1.0));
        pl.register_weight_parametrization(AffineParametrization::new(1.5, -0.5));
        assert!(pl.is_parametrized());

        let eff = pl.effective_weight()?.to_f32_vec()?;
        let orig_vals = orig_w.to_f32_vec()?;
        for (&e, &o) in eff.iter().zip(orig_vals.iter()) {
            assert!((e - (3.0 * o + 1.0)).abs() < 1e-6);
        }

        // Forward + backward through chained parametrizations back to base weight.
        let y = pl.forward(&x)?;
        let expected_y = x
            .matmul(&pl.effective_weight()?.t()?)?
            .add(pl.linear().bias().expect("bias"))?;
        for (&a, &b) in y.to_f32_vec()?.iter().zip(expected_y.to_f32_vec()?.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
        y.sum_dims(&[], false)?.backward()?;
        assert!(x.grad().is_some());
        // Analytic grad wrt orig_w: chain scale (2.0 * 1.5 = 3.0) * sum_n x[n, j] = [4.5, 1.5, 4.5] per row.
        let gw = pl
            .linear()
            .weight()
            .grad()
            .expect("weight grad")
            .to_f32_vec()?;
        let expected_gw = [4.5_f32, 1.5, 4.5, 4.5, 1.5, 4.5];
        for (&a, &e) in gw.iter().zip(expected_gw.iter()) {
            assert!((a - e).abs() < 1e-5, "gw {a} != {e}");
        }
        assert_eq!(
            pl.linear()
                .bias()
                .expect("bias")
                .grad()
                .expect("bias grad")
                .to_f32_vec()?,
            vec![2.0, 2.0]
        );

        // 3D batched input matches flattened 2D projection.
        let x3d = x.detach().reshape(&[1, 2, 3])?;
        let y3d = pl.forward(&x3d)?;
        assert_eq!(y3d.dims(), &[1, 2, 2]);
        for (&a, &b) in y3d.to_f32_vec()?.iter().zip(y.to_f32_vec()?.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        // remove_weight_parametrizations(false) restores original weights.
        pl.remove_weight_parametrizations(false)?;
        assert!(!pl.is_parametrized());
        assert_eq!(pl.linear().weight().to_f32_vec()?, orig_vals);

        // remove_weight_parametrizations(true) materializes effective weight as detached leaf.
        pl.register_weight_parametrization(AffineParametrization {
            scale: 3.0,
            bias: -1.0,
        });
        let materialized_expected: Vec<f32> = orig_vals.iter().map(|&v| 3.0 * v - 1.0).collect();
        pl.remove_weight_parametrizations(true)?;
        assert!(!pl.is_parametrized());
        let inner = pl.into_inner();
        assert!(inner.weight().requires_grad());
        for (&a, &e) in inner
            .weight()
            .to_f32_vec()?
            .iter()
            .zip(materialized_expected.iter())
        {
            assert!((a - e).abs() < 1e-6);
        }
        Ok(())
    }
}
