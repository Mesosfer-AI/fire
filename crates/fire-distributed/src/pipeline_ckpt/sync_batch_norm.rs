//! Cross-rank synchronized batch normalization (`SyncBatchNorm`) and module tensor conversion.

use std::sync::Arc;

use fire_nn::Module;
use fire_tensor::custom_fn::apply_custom_function;
use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::collectives::all_reduce;
use crate::group::{DistReduceOp, ProcessGroup};

#[inline]
fn norm_acc_dtype(x_dtype: DType) -> DType {
    match x_dtype {
        DType::F16 | DType::BF16 => DType::F32,
        other => other,
    }
}

#[inline]
fn cast_for_norm(t: &Tensor, target_dtype: DType) -> FireResult<Tensor> {
    if t.dtype() == target_dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(target_dtype)
    }
}

fn tensor_from_f64_slice(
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
            let f32s: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
            Tensor::from_f32(&f32s, shape, device)?.to_dtype(other)
        }
    }
}

pub(crate) fn convert_module_tensor(
    t: &Tensor,
    device: Option<Device>,
    dtype: Option<DType>,
    preserve_grad: bool,
) -> FireResult<Tensor> {
    let need_dev = device.is_some_and(|d| d != t.device());
    let need_dt = dtype.is_some_and(|dt| dt != t.dtype());
    if !need_dev && !need_dt {
        return Ok(t.clone());
    }
    let req = preserve_grad && t.requires_grad();
    no_grad(|| {
        let mut out = t.detach();
        if matches!(device, Some(Device::Meta | Device::Cpu)) {
            if let Some(dev) = device {
                out = out.to_device(dev)?;
            }
            if let Some(dt) = dtype {
                out = out.to_dtype(dt)?;
            }
        } else {
            if let Some(dt) = dtype {
                out = out.to_dtype(dt)?;
            }
            if let Some(dev) = device {
                out = out.to_device(dev)?;
            }
        }
        if req && out.dtype().is_floating_point() {
            out.with_requires_grad_checked(true)
        } else {
            Ok(out)
        }
    })
}

fn validate_sync_bn_channel_tensor(
    name: &str,
    tensor: &Tensor,
    channels: usize,
    reference: &Tensor,
    acc_dtype: DType,
) -> FireResult<()> {
    if tensor.rank() != 1 || tensor.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "SyncBatchNorm: {name} expected shape [{channels}], got {}",
            tensor.shape()
        )));
    }
    if tensor.device() != reference.device() {
        return Err(FireError::DeviceMismatch(format!(
            "SyncBatchNorm: {name} device {} differs from reference device {}",
            tensor.device(),
            reference.device()
        )));
    }
    if tensor.dtype() != reference.dtype() && tensor.dtype() != acc_dtype {
        return Err(FireError::DTypeMismatch(format!(
            "SyncBatchNorm: {name} dtype {} incompatible with input dtype {} (expected {} or {acc_dtype})",
            tensor.dtype(),
            reference.dtype(),
            reference.dtype()
        )));
    }
    Ok(())
}

/// Cross-rank Synchronized Batch Normalization supporting 2D `[N, C]`, 3D `[N, C, L]`,
/// 4D `[N, C, H, W]`, and 5D `[N, C, D, H, W]` inputs (and arbitrary rank `>= 2`), matching
/// PyTorch `torch.nn.SyncBatchNorm`.
///
/// - **Forward (training or `!track_running_stats`):** aggregates per-channel counts, sums, and
///   squared sums across all ranks in `pg` using a single `F64` `all_reduce(Sum)`, computes exact
///   global mean and inverse standard deviation, updates `running_mean`/`running_var` under
///   `no_grad` with Bessel-corrected unbiased variance, and attaches a differentiable custom
///   autograd node.
/// - **Backward:** synchronizes `(sum_dy, sum_dy_xhat)` across ranks via one `F64`
///   `all_reduce(Sum)` to produce exact global-batch `grad_x` on every rank, while returning
///   local per-rank `grad_weight` and `grad_bias` contributions matching PyTorch
///   `torch.nn.modules._functions.SyncBatchNorm.backward` (so `DistributedDataParallel`
///   gradient averaging yields exact global parameter gradients without double-counting, and
///   summing `grad_weight`/`grad_bias` across standalone ranks matches full-batch `BatchNorm`).
/// - **Eval mode (`!training && track_running_stats`):** normalizes locally using `running_mean`
///   and `running_var` without collective communication.
#[derive(Debug)]
pub struct SyncBatchNorm {
    num_features: usize,
    eps: f32,
    momentum: f32,
    affine: bool,
    track_running_stats: bool,
    training: bool,
    weight: Option<Tensor>,
    bias: Option<Tensor>,
    running_mean: Option<Tensor>,
    running_var: Option<Tensor>,
    num_batches_tracked: Option<Tensor>,
    pg: Arc<ProcessGroup>,
}

impl SyncBatchNorm {
    /// Creates a new `SyncBatchNorm` layer initialized to `weight = 1`, `bias = 0` (when `affine`),
    /// and `running_mean = 0`, `running_var = 1` (when `track_running_stats`) in training mode.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        num_features: usize,
        eps: f32,
        momentum: f32,
        affine: bool,
        track_running_stats: bool,
        pg: Arc<ProcessGroup>,
        device: Device,
    ) -> FireResult<Self> {
        if num_features == 0 {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm requires num_features > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }

        let (weight, bias) = if affine {
            (
                Some(Tensor::ones(&[num_features], DType::F32, device)?.with_requires_grad(true)),
                Some(Tensor::zeros(&[num_features], DType::F32, device)?.with_requires_grad(true)),
            )
        } else {
            (None, None)
        };

        let (running_mean, running_var, num_batches_tracked) = if track_running_stats {
            (
                Some(Tensor::zeros(&[num_features], DType::F32, device)?),
                Some(Tensor::ones(&[num_features], DType::F32, device)?),
                Some(Tensor::zeros(&[], DType::I64, device)?),
            )
        } else {
            (None, None, None)
        };

        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            training: true,
            weight,
            bias,
            running_mean,
            running_var,
            num_batches_tracked,
            pg,
        })
    }

    /// Constructs a `SyncBatchNorm` layer from pre-existing optional parameter and running-stats
    /// tensors (in training mode).
    pub fn from_tensors(
        weight: Option<Tensor>,
        bias: Option<Tensor>,
        running_mean: Option<Tensor>,
        running_var: Option<Tensor>,
        eps: f32,
        momentum: f32,
        pg: Arc<ProcessGroup>,
    ) -> FireResult<Self> {
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "SyncBatchNorm momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if running_mean.is_some() != running_var.is_some() {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm::from_tensors requires running_mean and running_var to be either both Some or both None".into(),
            ));
        }

        let reference = weight
            .as_ref()
            .or(bias.as_ref())
            .or(running_mean.as_ref())
            .or(running_var.as_ref())
            .ok_or_else(|| {
                FireError::InvalidArgument(
                    "SyncBatchNorm::from_tensors requires at least one tensor to infer num_features; use SyncBatchNorm::new instead".into(),
                )
            })?;

        if reference.rank() != 1 || reference.dims()[0] == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "SyncBatchNorm tensors must be non-empty 1D [C], got {}",
                reference.shape()
            )));
        }
        if !reference.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SyncBatchNorm requires floating-point tensors, got {}",
                reference.dtype()
            )));
        }
        let num_features = reference.dims()[0];
        let acc_dtype = norm_acc_dtype(reference.dtype());

        for (name, opt_t) in [
            ("weight", weight.as_ref()),
            ("bias", bias.as_ref()),
            ("running_mean", running_mean.as_ref()),
            ("running_var", running_var.as_ref()),
        ] {
            if let Some(t) = opt_t {
                validate_sync_bn_channel_tensor(name, t, num_features, reference, acc_dtype)?;
            }
        }

        let affine = weight.is_some() || bias.is_some();
        let track_running_stats = running_mean.is_some();
        let num_batches_tracked = if track_running_stats {
            Some(Tensor::zeros(&[], DType::I64, reference.device())?)
        } else {
            None
        };
        Ok(Self {
            num_features,
            eps,
            momentum,
            affine,
            track_running_stats,
            training: true,
            weight,
            bias,
            running_mean: running_mean.map(|t| t.detach()),
            running_var: running_var.map(|t| t.detach()),
            num_batches_tracked,
            pg,
        })
    }

    /// Sets training (`true`) or evaluation (`false`) mode.
    pub fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    /// Switches this layer to evaluation mode (`self.train(false)`).
    pub fn eval(&mut self) {
        self.training = false;
    }

    /// Returns `true` if this layer is in training mode.
    #[inline]
    pub fn is_training(&self) -> bool {
        self.training
    }

    /// Number of feature channels `C`.
    #[inline]
    pub fn num_features(&self) -> usize {
        self.num_features
    }

    /// Numerical stability epsilon added to variance.
    #[inline]
    pub fn eps(&self) -> f32 {
        self.eps
    }

    /// Running statistics exponential moving average momentum.
    #[inline]
    pub fn momentum(&self) -> f32 {
        self.momentum
    }

    /// Whether affine parameters (`weight` / `bias`) are enabled.
    #[inline]
    pub fn affine(&self) -> bool {
        self.affine
    }

    /// Whether running statistics (`running_mean` / `running_var`) are tracked.
    #[inline]
    pub fn track_running_stats(&self) -> bool {
        self.track_running_stats
    }

    /// Number of training batches tracked so far (`0` when `track_running_stats` is `false` or on
    /// `Device::Meta`).
    #[inline]
    pub fn num_batches_tracked(&self) -> usize {
        let Some(ref nbt) = self.num_batches_tracked else {
            return 0;
        };
        if nbt.device() == Device::Meta {
            return 0;
        }
        nbt.to_i64_vec()
            .ok()
            .and_then(|vals| vals.first().copied())
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    /// Optional affine scale parameter `weight [C]`.
    #[inline]
    pub fn weight(&self) -> Option<&Tensor> {
        self.weight.as_ref()
    }

    /// Optional affine shift parameter `bias [C]`.
    #[inline]
    pub fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    /// Optional running mean buffer `running_mean [C]`.
    #[inline]
    pub fn running_mean(&self) -> Option<&Tensor> {
        self.running_mean.as_ref()
    }

    /// Optional running variance buffer `running_var [C]`.
    #[inline]
    pub fn running_var(&self) -> Option<&Tensor> {
        self.running_var.as_ref()
    }

    /// Reference to the backing [`ProcessGroup`].
    #[inline]
    pub fn pg(&self) -> &Arc<ProcessGroup> {
        &self.pg
    }

    /// Returns trainable parameters (`weight`, `bias` when present).
    pub fn parameters(&self) -> Vec<Tensor> {
        let mut params = Vec::with_capacity(2);
        if let Some(ref w) = self.weight {
            params.push(w.clone());
        }
        if let Some(ref b) = self.bias {
            params.push(b.clone());
        }
        params
    }

    /// Returns named trainable parameters (`"weight"`, `"bias"` when present).
    pub fn named_parameters(&self) -> Vec<(String, Tensor)> {
        let mut params = Vec::with_capacity(2);
        if let Some(ref w) = self.weight {
            params.push(("weight".to_string(), w.clone()));
        }
        if let Some(ref b) = self.bias {
            params.push(("bias".to_string(), b.clone()));
        }
        params
    }

    /// Returns named running-stat buffers (`"running_mean"`, `"running_var"`, and
    /// `"num_batches_tracked"` when `track_running_stats` is enabled).
    pub fn named_buffers(&self) -> Vec<(String, Tensor)> {
        let mut bufs = Vec::with_capacity(3);
        if let Some(ref rm) = self.running_mean {
            bufs.push(("running_mean".to_string(), rm.clone()));
        }
        if let Some(ref rv) = self.running_var {
            bufs.push(("running_var".to_string(), rv.clone()));
        }
        if let Some(ref nbt) = self.num_batches_tracked {
            bufs.push(("num_batches_tracked".to_string(), nbt.clone()));
        }
        bufs
    }

    /// Applies cross-rank synchronized batch normalization to `x [N, C, ...]` (`rank >= 2`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        if x.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "SyncBatchNorm expects input with rank >= 2 ([N, C, ...]), got {}",
                x.shape()
            )));
        }
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SyncBatchNorm requires floating-point input, got {}",
                x.dtype()
            )));
        }
        let dims = x.dims();
        let n = dims[0];
        let c = dims[1];
        if c != self.num_features {
            return Err(FireError::ShapeMismatch(format!(
                "SyncBatchNorm expected {} channels on dim 1, got {}",
                self.num_features, c
            )));
        }

        let x_dtype = x.dtype();
        let acc_dtype = norm_acc_dtype(x_dtype);
        let device = x.device();

        if let Some(ref w) = self.weight {
            validate_sync_bn_channel_tensor("weight", w, c, x, acc_dtype)?;
        }
        if let Some(ref b) = self.bias {
            validate_sync_bn_channel_tensor("bias", b, c, x, acc_dtype)?;
        }
        if let Some(ref rm) = self.running_mean {
            validate_sync_bn_channel_tensor("running_mean", rm, c, x, acc_dtype)?;
        }
        if let Some(ref rv) = self.running_var {
            validate_sync_bn_channel_tensor("running_var", rv, c, x, acc_dtype)?;
        }

        if device == Device::Meta {
            return Tensor::zeros(dims, x_dtype, Device::Meta);
        }

        let mut ch_shape = vec![1usize; dims.len()];
        ch_shape[1] = c;

        // Eval mode with running stats: normalize locally without collectives.
        if !self.training && self.track_running_stats {
            let rm = self.running_mean.as_ref().ok_or_else(|| {
                FireError::InvalidArgument(
                    "SyncBatchNorm eval mode requires running_mean when track_running_stats=true"
                        .into(),
                )
            })?;
            let rv = self.running_var.as_ref().ok_or_else(|| {
                FireError::InvalidArgument(
                    "SyncBatchNorm eval mode requires running_var when track_running_stats=true"
                        .into(),
                )
            })?;
            if x.numel() == 0 {
                return Ok(x.clone());
            }
            let x_acc = cast_for_norm(x, acc_dtype)?;
            let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?.reshape(&ch_shape)?;
            let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
            let eps_t = Tensor::full_with_dtype(&[1], f64::from(self.eps), acc_dtype, device)?;
            let inv_std = rv_acc.add(&eps_t)?.rsqrt()?.reshape(&ch_shape)?;
            let mut out = x_acc.sub(&rm_acc)?.mul(&inv_std)?;
            if let Some(ref w) = self.weight {
                let w_acc = cast_for_norm(w, acc_dtype)?.reshape(&ch_shape)?;
                out = out.mul(&w_acc)?;
            }
            if let Some(ref b) = self.bias {
                let b_acc = cast_for_norm(b, acc_dtype)?.reshape(&ch_shape)?;
                out = out.add(&b_acc)?;
            }
            return cast_for_norm(&out, x_dtype);
        }

        // Training mode (or !track_running_stats): synchronize batch statistics across ranks.
        let spatial: usize = dims[2..].iter().copied().product();
        let local_count = n.saturating_mul(spatial);
        let local_count_f64 = local_count as f64;

        let (local_sum_f64, local_sq_sum_f64) = no_grad(|| -> FireResult<(Vec<f64>, Vec<f64>)> {
            if local_count == 0 {
                return Ok((vec![0.0; c], vec![0.0; c]));
            }
            let x_acc = cast_for_norm(&x.detach(), acc_dtype)?;
            let x_3d = x_acc.reshape(&[n, c, spatial])?;
            let local_sum_t = x_3d.sum_dims(&[0, 2], false)?;
            let inv_local_count =
                Tensor::full_with_dtype(&[1], 1.0 / local_count_f64, acc_dtype, device)?;
            let local_mean_t = local_sum_t.mul(&inv_local_count)?;
            let centered = x_3d.sub(&local_mean_t.reshape(&[1, c, 1])?)?;
            let local_ss_t = centered.mul(&centered)?.sum_dims(&[0, 2], false)?;

            // Convert centered sum-of-squares + sum to f64, then lift to sum(x^2) in f64
            // (`sum((x - m_r)^2) + n_r * m_r^2`) to avoid f32 catastrophic cancellation while
            // keeping a single O(C) `all_reduce(Sum)`.
            let sums = local_sum_t.to_f64_vec()?;
            let centered_ss = local_ss_t.to_f64_vec()?;
            let mut sq_sums = Vec::with_capacity(c);
            for ch in 0..c {
                let s = sums[ch];
                sq_sums.push(centered_ss[ch] + (s * s) / local_count_f64);
            }
            Ok((sums, sq_sums))
        })?;

        let mut packed = Vec::with_capacity(1 + 2 * c);
        packed.push(local_count_f64);
        packed.extend_from_slice(&local_sum_f64);
        packed.extend_from_slice(&local_sq_sum_f64);

        let stats_tensor = Tensor::from_f64(&packed, &[1 + 2 * c], Device::Cpu)?;
        all_reduce(&self.pg, &stats_tensor, DistReduceOp::Sum, false)?;
        let global_stats = stats_tensor.to_f64_vec()?;

        let global_count = global_stats[0];
        if global_count <= 0.0 {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm requires total element count per channel > 0 across ranks".into(),
            ));
        }
        if self.training && global_count <= 1.0 {
            return Err(FireError::InvalidArgument(
                "SyncBatchNorm requires total N * spatial > 1 across ranks during training".into(),
            ));
        }

        let mut mean_f64 = Vec::with_capacity(c);
        let mut var_pop_f64 = Vec::with_capacity(c);
        let mut inv_std_f64 = Vec::with_capacity(c);
        let eps_f64 = f64::from(self.eps);
        for ch in 0..c {
            let g_sum = global_stats[1 + ch];
            let g_sq_sum = global_stats[1 + c + ch];
            let m = g_sum / global_count;
            let v = (g_sq_sum / global_count - m * m).max(0.0);
            mean_f64.push(m);
            var_pop_f64.push(v);
            inv_std_f64.push(1.0 / (v + eps_f64).sqrt());
        }

        // Update running statistics under no_grad using Bessel-corrected unbiased variance.
        if self.training && self.track_running_stats {
            let bessel = if global_count > 1.0 {
                global_count / (global_count - 1.0)
            } else {
                1.0
            };
            let unbiased_var_f64: Vec<f64> = var_pop_f64.iter().map(|&v| v * bessel).collect();
            let mom = f64::from(self.momentum);
            let keep = 1.0 - mom;

            no_grad(|| -> FireResult<()> {
                if let Some(ref nbt) = self.num_batches_tracked {
                    if nbt.device() != Device::Meta {
                        let cur = nbt.to_i64_vec()?.first().copied().unwrap_or(0);
                        let next = Tensor::from_i64(&[cur.saturating_add(1)], &[], nbt.device())?;
                        nbt.copy_(&next)?;
                    }
                }
                if let Some(ref rm) = self.running_mean {
                    let mean_dev = tensor_from_f64_slice(&mean_f64, &[c], acc_dtype, device)?;
                    let rm_acc = cast_for_norm(&rm.detach(), acc_dtype)?;
                    let mom_t = Tensor::full_with_dtype(&[1], mom, acc_dtype, device)?;
                    let keep_t = Tensor::full_with_dtype(&[1], keep, acc_dtype, device)?;
                    let next_rm = rm_acc.mul(&keep_t)?.add(&mean_dev.mul(&mom_t)?)?;
                    let next_rm_dst = cast_for_norm(&next_rm, rm.dtype())?;
                    rm.copy_(&next_rm_dst)?;
                }
                if let Some(ref rv) = self.running_var {
                    let var_dev =
                        tensor_from_f64_slice(&unbiased_var_f64, &[c], acc_dtype, device)?;
                    let rv_acc = cast_for_norm(&rv.detach(), acc_dtype)?;
                    let mom_t = Tensor::full_with_dtype(&[1], mom, acc_dtype, device)?;
                    let keep_t = Tensor::full_with_dtype(&[1], keep, acc_dtype, device)?;
                    let next_rv = rv_acc.mul(&keep_t)?.add(&var_dev.mul(&mom_t)?)?;
                    let next_rv_dst = cast_for_norm(&next_rv, rv.dtype())?;
                    rv.copy_(&next_rv_dst)?;
                }
                Ok(())
            })?;
        }

        let mean_1d = tensor_from_f64_slice(&mean_f64, &[c], acc_dtype, device)?;
        let inv_std_1d = tensor_from_f64_slice(&inv_std_f64, &[c], acc_dtype, device)?;

        let out_raw = no_grad(|| -> FireResult<Tensor> {
            if local_count == 0 {
                return Tensor::zeros(dims, x_dtype, device);
            }
            let x_acc = cast_for_norm(&x.detach(), acc_dtype)?;
            let mut out = x_acc
                .sub(&mean_1d.reshape(&ch_shape)?)?
                .mul(&inv_std_1d.reshape(&ch_shape)?)?;
            if let Some(ref w) = self.weight {
                let w_acc = cast_for_norm(&w.detach(), acc_dtype)?.reshape(&ch_shape)?;
                out = out.mul(&w_acc)?;
            }
            if let Some(ref b) = self.bias {
                let b_acc = cast_for_norm(&b.detach(), acc_dtype)?.reshape(&ch_shape)?;
                out = out.add(&b_acc)?;
            }
            cast_for_norm(&out, x_dtype)
        })?;

        let mut inputs = Vec::with_capacity(3);
        inputs.push(x.clone());
        let weight_idx = if let Some(ref w) = self.weight {
            let idx = inputs.len();
            inputs.push(w.clone());
            Some(idx)
        } else {
            None
        };
        let bias_idx = if let Some(ref b) = self.bias {
            let idx = inputs.len();
            inputs.push(b.clone());
            Some(idx)
        } else {
            None
        };

        let mut saved = Vec::with_capacity(4);
        saved.push(x.clone());
        saved.push(mean_1d);
        saved.push(inv_std_1d);
        if let Some(ref w) = self.weight {
            saved.push(w.clone());
        }

        let pg = Arc::clone(&self.pg);
        let need_x_grad = x.requires_grad();
        let need_w_grad = self.weight.as_ref().is_some_and(Tensor::requires_grad);
        let need_b_grad = self.bias.as_ref().is_some_and(Tensor::requires_grad);
        let w_dtype = self.weight.as_ref().map(Tensor::dtype);
        let b_dtype = self.bias.as_ref().map(Tensor::dtype);
        let num_inputs = inputs.len();

        apply_custom_function(&inputs, out_raw, &saved, move |saved_t, grad_out| {
            let x_saved = &saved_t[0];
            let mean_t = &saved_t[1];
            let inv_std_t = &saved_t[2];
            let weight_saved = saved_t.get(3);

            let x_dims = x_saved.dims();
            let n_b = x_dims[0];
            let c_b = x_dims[1];
            let spatial_b: usize = x_dims[2..].iter().copied().product();
            let local_n = n_b.saturating_mul(spatial_b);
            let dev = grad_out.device();

            let mut ch_b = vec![1usize; x_dims.len()];
            ch_b[1] = c_b;

            let (x_hat_opt, local_sum_dy_t, local_sum_dy_xhat_t) = if local_n == 0 {
                (
                    None,
                    Tensor::zeros(&[c_b], acc_dtype, dev)?,
                    Tensor::zeros(&[c_b], acc_dtype, dev)?,
                )
            } else {
                let go_acc = cast_for_norm(grad_out, acc_dtype)?;
                let x_acc = cast_for_norm(x_saved, acc_dtype)?;
                let x_hat = x_acc
                    .sub(&mean_t.reshape(&ch_b)?)?
                    .mul(&inv_std_t.reshape(&ch_b)?)?;
                let go_3d = go_acc.reshape(&[n_b, c_b, spatial_b])?;
                let x_hat_3d = x_hat.reshape(&[n_b, c_b, spatial_b])?;
                let sum_dy = go_3d.sum_dims(&[0, 2], false)?;
                let sum_dy_xhat = go_3d.mul(&x_hat_3d)?.sum_dims(&[0, 2], false)?;
                (Some((go_acc, x_hat)), sum_dy, sum_dy_xhat)
            };

            let mut grads: Vec<Option<Tensor>> = vec![None; num_inputs];

            // Local parameter gradients matching PyTorch SyncBatchNormFunction.backward.
            if let Some(wi) = weight_idx {
                if need_w_grad {
                    let dst_dt = w_dtype.unwrap_or(acc_dtype);
                    grads[wi] = Some(cast_for_norm(&local_sum_dy_xhat_t, dst_dt)?);
                }
            }
            if let Some(bi) = bias_idx {
                if need_b_grad {
                    let dst_dt = b_dtype.unwrap_or(acc_dtype);
                    grads[bi] = Some(cast_for_norm(&local_sum_dy_t, dst_dt)?);
                }
            }

            // Synchronize (sum_dy, sum_dy_xhat) across ranks for exact global-batch grad_x.
            if need_x_grad {
                let sum_dy_f64 = local_sum_dy_t.to_f64_vec()?;
                let sum_dy_xhat_f64 = local_sum_dy_xhat_t.to_f64_vec()?;
                let mut gpacked = Vec::with_capacity(2 * c_b);
                gpacked.extend_from_slice(&sum_dy_f64);
                gpacked.extend_from_slice(&sum_dy_xhat_f64);

                let gstats = Tensor::from_f64(&gpacked, &[2 * c_b], Device::Cpu)?;
                all_reduce(&pg, &gstats, DistReduceOp::Sum, false)?;
                let global_gstats = gstats.to_f64_vec()?;

                let grad_x = if let Some((go_acc, x_hat)) = x_hat_opt {
                    let mean_dy_f64: Vec<f64> = global_gstats[..c_b]
                        .iter()
                        .map(|&v| v / global_count)
                        .collect();
                    let mean_dy_xhat_f64: Vec<f64> = global_gstats[c_b..]
                        .iter()
                        .map(|&v| v / global_count)
                        .collect();

                    let mean_dy_t = tensor_from_f64_slice(&mean_dy_f64, &ch_b, acc_dtype, dev)?;
                    let mean_dy_xhat_t =
                        tensor_from_f64_slice(&mean_dy_xhat_f64, &ch_b, acc_dtype, dev)?;

                    let dx_hat = go_acc.sub(&mean_dy_t)?.sub(&x_hat.mul(&mean_dy_xhat_t)?)?;
                    let scale_1d = match weight_saved {
                        Some(w) => inv_std_t.mul(&cast_for_norm(w, acc_dtype)?)?,
                        None => inv_std_t.clone(),
                    };
                    let grad_x_acc = dx_hat.mul(&scale_1d.reshape(&ch_b)?)?;
                    cast_for_norm(&grad_x_acc, x_dtype)?
                } else {
                    Tensor::zeros(x_dims, x_dtype, dev)?
                };
                grads[0] = Some(grad_x);
            }

            Ok(grads)
        })
    }
}

impl Module for SyncBatchNorm {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        SyncBatchNorm::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        SyncBatchNorm::parameters(self)
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        SyncBatchNorm::named_parameters(self)
    }

    fn named_buffers(&self) -> Vec<(String, Tensor)> {
        SyncBatchNorm::named_buffers(self)
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }

    fn to_device_dtype(&mut self, device: Option<Device>, dtype: Option<DType>) -> FireResult<()> {
        let weight = match &self.weight {
            Some(w) => Some(convert_module_tensor(w, device, dtype, true)?),
            None => None,
        };
        let bias = match &self.bias {
            Some(b) => Some(convert_module_tensor(b, device, dtype, true)?),
            None => None,
        };
        let running_mean = match &self.running_mean {
            Some(rm) => Some(convert_module_tensor(rm, device, dtype, false)?),
            None => None,
        };
        let running_var = match &self.running_var {
            Some(rv) => Some(convert_module_tensor(rv, device, dtype, false)?),
            None => None,
        };
        // Keep `num_batches_tracked` as integer I64 across device/dtype conversions.
        let num_batches_tracked = match &self.num_batches_tracked {
            Some(nbt) => Some(convert_module_tensor(nbt, device, None, false)?),
            None => None,
        };
        self.weight = weight;
        self.bias = bias;
        self.running_mean = running_mean;
        self.running_var = running_var;
        self.num_batches_tracked = num_batches_tracked;
        Ok(())
    }
}
