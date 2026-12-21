//! PTQ/QAT quantization schemes (`QScheme`) and calibration observers (`MinMaxObserver`,
//! `MovingAverageMinMaxObserver`, `PerChannelMinMaxObserver`, `HistogramObserver`).

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

/// Quantization granularity and symmetry scheme matching PyTorch `torch.qscheme`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QScheme {
    PerTensorAffine,
    PerTensorSymmetric,
    PerChannelAffine,
    PerChannelSymmetric,
}

impl QScheme {
    #[inline]
    pub const fn is_symmetric(self) -> bool {
        matches!(self, Self::PerTensorSymmetric | Self::PerChannelSymmetric)
    }

    #[inline]
    pub const fn is_per_channel(self) -> bool {
        matches!(self, Self::PerChannelAffine | Self::PerChannelSymmetric)
    }
}

pub(super) fn validate_observer_config(
    op: &str,
    quant_min: i32,
    quant_max: i32,
    eps: f64,
) -> FireResult<()> {
    if quant_min >= quant_max {
        return Err(FireError::InvalidArgument(format!(
            "{op}: quant_min ({quant_min}) must be < quant_max ({quant_max})"
        )));
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "{op}: eps ({eps}) must be finite and > 0"
        )));
    }
    Ok(())
}

/// Computes `(scale, zero_point)` from observed `[min_val, max_val]` matching PyTorch
/// `MinMaxObserver` and the Wave 9 golden oracle (`minmax_observer_ptq`).
fn compute_qparams(
    min_val: f64,
    max_val: f64,
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
) -> FireResult<(f64, i32)> {
    validate_observer_config("calculate_qparams", quant_min, quant_max, eps)?;
    if !min_val.is_finite() || !max_val.is_finite() || min_val > max_val {
        return Ok((1.0, 0_i32.clamp(quant_min, quant_max)));
    }

    let min_v = min_val.min(0.0);
    let max_v = max_val.max(0.0);

    if symmetric {
        let max_abs = (-min_v).max(max_v);
        if quant_min < 0 && quant_max > 0 {
            let denom = f64::from(quant_min.unsigned_abs().min(quant_max.unsigned_abs()));
            let scale = if max_abs > 0.0 {
                (max_abs / denom).max(eps)
            } else {
                1.0
            };
            Ok((scale, 0))
        } else {
            let denom = (i64::from(quant_max) - i64::from(quant_min)) as f64 / 2.0;
            let scale = if max_abs > 0.0 {
                (max_abs / denom).max(eps)
            } else {
                1.0
            };
            let zp = ((i64::from(quant_min) + i64::from(quant_max) + 1) / 2) as i32;
            Ok((scale, zp.clamp(quant_min, quant_max)))
        }
    } else {
        let span = max_v - min_v;
        let q_range = (i64::from(quant_max) - i64::from(quant_min)) as f64;
        let scale = if span > 0.0 {
            (span / q_range).max(eps)
        } else {
            1.0
        };
        let zp = (f64::from(quant_min) - min_v / scale)
            .round_ties_even()
            .clamp(f64::from(quant_min), f64::from(quant_max)) as i32;
        Ok((scale, zp))
    }
}

pub(super) fn tensor_min_max_f64(op: &str, x: &Tensor) -> FireResult<Option<(f64, f64)>> {
    if !x.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op} requires floating-point tensor, got {}",
            x.dtype()
        )));
    }
    if x.numel() == 0 || x.device() == Device::Meta {
        return Ok(None);
    }
    let vals = x.to_f64_vec()?;
    let mut bmin = f64::INFINITY;
    let mut bmax = f64::NEG_INFINITY;
    for &v in &vals {
        if v.is_nan() {
            return Ok(Some((f64::NAN, f64::NAN)));
        }
        bmin = bmin.min(v);
        bmax = bmax.max(v);
    }
    if bmin > bmax {
        Ok(None)
    } else {
        Ok(Some((bmin, bmax)))
    }
}

/// Running global min/max calibration observer matching PyTorch `MinMaxObserver`.
#[derive(Debug, Clone)]
pub struct MinMaxObserver {
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    min_val: f64,
    max_val: f64,
}

impl MinMaxObserver {
    /// Creates a new `MinMaxObserver` for integer range `[quant_min, quant_max]`.
    pub fn new(quant_min: i32, quant_max: i32, symmetric: bool, eps: f64) -> FireResult<Self> {
        validate_observer_config("MinMaxObserver", quant_min, quant_max, eps)?;
        Ok(Self {
            quant_min,
            quant_max,
            symmetric,
            eps,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        })
    }

    /// Updates running min/max statistics from `x`.
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if let Some((bmin, bmax)) = tensor_min_max_f64("MinMaxObserver::observe", x)? {
            if bmin.is_nan() || bmax.is_nan() || self.min_val.is_nan() || self.max_val.is_nan() {
                self.min_val = f64::NAN;
                self.max_val = f64::NAN;
            } else {
                self.min_val = self.min_val.min(bmin);
                self.max_val = self.max_val.max(bmax);
            }
        }
        Ok(())
    }

    /// Computes `(scale, zero_point)` from observed min/max range.
    pub fn calculate_qparams(&self) -> FireResult<(f64, i32)> {
        compute_qparams(
            self.min_val,
            self.max_val,
            self.quant_min,
            self.quant_max,
            self.symmetric,
            self.eps,
        )
    }

    /// Resets observed min/max statistics to the initial unobserved state.
    pub fn reset(&mut self) {
        self.min_val = f64::INFINITY;
        self.max_val = f64::NEG_INFINITY;
    }

    #[inline]
    pub fn has_observed(&self) -> bool {
        self.min_val <= self.max_val
    }

    #[inline]
    pub fn min_val(&self) -> f64 {
        self.min_val
    }

    #[inline]
    pub fn max_val(&self) -> f64 {
        self.max_val
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerTensorSymmetric
        } else {
            QScheme::PerTensorAffine
        }
    }
}

/// Exponential moving average min/max observer matching PyTorch `MovingAverageMinMaxObserver`.
#[derive(Debug, Clone)]
pub struct MovingAverageMinMaxObserver {
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    averaging_constant: f64,
    min_val: f64,
    max_val: f64,
}

impl MovingAverageMinMaxObserver {
    /// Creates a new `MovingAverageMinMaxObserver` with EMA weight `averaging_constant` in `(0, 1]`.
    pub fn new(
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
        averaging_constant: f64,
    ) -> FireResult<Self> {
        validate_observer_config("MovingAverageMinMaxObserver", quant_min, quant_max, eps)?;
        if !averaging_constant.is_finite() || averaging_constant <= 0.0 || averaging_constant > 1.0
        {
            return Err(FireError::InvalidArgument(format!(
                "MovingAverageMinMaxObserver averaging_constant ({averaging_constant}) must be in (0.0, 1.0]"
            )));
        }
        Ok(Self {
            quant_min,
            quant_max,
            symmetric,
            eps,
            averaging_constant,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
        })
    }

    /// Creates a `MovingAverageMinMaxObserver` with PyTorch's default `averaging_constant = 0.01`.
    pub fn with_default_averaging(
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        Self::new(quant_min, quant_max, symmetric, eps, 0.01)
    }

    /// Updates EMA min/max statistics from `x` (`val = val + c * (cur - val)` after first batch).
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if let Some((bmin, bmax)) = tensor_min_max_f64("MovingAverageMinMaxObserver::observe", x)? {
            if bmin.is_nan() || bmax.is_nan() || self.min_val.is_nan() || self.max_val.is_nan() {
                self.min_val = f64::NAN;
                self.max_val = f64::NAN;
            } else if !self.has_observed() {
                self.min_val = bmin;
                self.max_val = bmax;
            } else {
                let c = self.averaging_constant;
                self.min_val += c * (bmin - self.min_val);
                self.max_val += c * (bmax - self.max_val);
            }
        }
        Ok(())
    }

    /// Computes `(scale, zero_point)` from EMA min/max statistics.
    pub fn calculate_qparams(&self) -> FireResult<(f64, i32)> {
        compute_qparams(
            self.min_val,
            self.max_val,
            self.quant_min,
            self.quant_max,
            self.symmetric,
            self.eps,
        )
    }

    /// Resets observed statistics to the initial unobserved state.
    pub fn reset(&mut self) {
        self.min_val = f64::INFINITY;
        self.max_val = f64::NEG_INFINITY;
    }

    #[inline]
    pub fn has_observed(&self) -> bool {
        self.min_val <= self.max_val
    }

    #[inline]
    pub fn averaging_constant(&self) -> f64 {
        self.averaging_constant
    }

    #[inline]
    pub fn min_val(&self) -> f64 {
        self.min_val
    }

    #[inline]
    pub fn max_val(&self) -> f64 {
        self.max_val
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerTensorSymmetric
        } else {
            QScheme::PerTensorAffine
        }
    }
}

/// Per-channel running min/max observer along `ch_axis`, matching PyTorch `PerChannelMinMaxObserver`.
#[derive(Debug, Clone)]
pub struct PerChannelMinMaxObserver {
    ch_axis: usize,
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    min_vals: Vec<f64>,
    max_vals: Vec<f64>,
    pub(super) device: Device,
}

impl PerChannelMinMaxObserver {
    /// Creates a new `PerChannelMinMaxObserver` tracking min/max along `ch_axis`.
    pub fn new(
        ch_axis: usize,
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("PerChannelMinMaxObserver", quant_min, quant_max, eps)?;
        Ok(Self {
            ch_axis,
            quant_min,
            quant_max,
            symmetric,
            eps,
            min_vals: Vec::new(),
            max_vals: Vec::new(),
            device: Device::Cpu,
        })
    }

    /// Updates per-channel running min/max statistics along `ch_axis`.
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "PerChannelMinMaxObserver::observe requires floating-point tensor, got {}",
                x.dtype()
            )));
        }
        if self.ch_axis >= x.rank() {
            return Err(FireError::InvalidArgument(format!(
                "PerChannelMinMaxObserver ch_axis ({}) out of bounds for rank {}",
                self.ch_axis,
                x.rank()
            )));
        }
        let num_ch = x.dims()[self.ch_axis];
        if !self.min_vals.is_empty() && self.min_vals.len() != num_ch {
            return Err(FireError::ShapeMismatch(format!(
                "PerChannelMinMaxObserver expected {num_ch} channels along axis {}, already tracking {}",
                self.ch_axis,
                self.min_vals.len()
            )));
        }
        self.device = x.device();
        if self.min_vals.is_empty() {
            self.min_vals = vec![f64::INFINITY; num_ch];
            self.max_vals = vec![f64::NEG_INFINITY; num_ch];
        }
        if num_ch == 0 || x.numel() == 0 || x.device() == Device::Meta {
            return Ok(());
        }

        let outer: usize = x.dims()[..self.ch_axis].iter().copied().product();
        let inner: usize = x.dims()[self.ch_axis + 1..].iter().copied().product();
        let vals = x.to_f64_vec()?;
        for o in 0..outer {
            let o_base = o * num_ch * inner;
            for c in 0..num_ch {
                let c_base = o_base + c * inner;
                let mut cmin = self.min_vals[c];
                let mut cmax = self.max_vals[c];
                for &v in &vals[c_base..c_base + inner] {
                    if v.is_nan() || cmin.is_nan() || cmax.is_nan() {
                        cmin = f64::NAN;
                        cmax = f64::NAN;
                        break;
                    }
                    cmin = cmin.min(v);
                    cmax = cmax.max(v);
                }
                self.min_vals[c] = cmin;
                self.max_vals[c] = cmax;
            }
        }
        Ok(())
    }

    /// Computes per-channel `(scales [C] F32, zero_points [C] I32)` tensors on the observed device.
    pub fn calculate_qparams(&self) -> FireResult<(Tensor, Tensor)> {
        if self.min_vals.is_empty() {
            return Err(FireError::InvalidArgument(
                "PerChannelMinMaxObserver has not observed any tensor yet".into(),
            ));
        }
        let num_ch = self.min_vals.len();
        if self.device == Device::Meta {
            let scales = Tensor::ones(&[num_ch], DType::F32, Device::Meta)?;
            let zp_val = i64::from(0_i32.clamp(self.quant_min, self.quant_max));
            let zps = Tensor::full_i64(&[num_ch], zp_val, DType::I32, Device::Meta)?;
            return Ok((scales, zps));
        }
        let mut scales_f32 = Vec::with_capacity(num_ch);
        let mut zps_i32 = Vec::with_capacity(num_ch);
        for (&mn, &mx) in self.min_vals.iter().zip(&self.max_vals) {
            let (s, z) = compute_qparams(
                mn,
                mx,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            )?;
            scales_f32.push(s as f32);
            zps_i32.push(z);
        }
        let scales = Tensor::from_f32(&scales_f32, &[num_ch], self.device)?;
        let zps = Tensor::from_i32(&zps_i32, &[num_ch], self.device)?;
        Ok((scales, zps))
    }

    /// Resets per-channel observed min/max statistics.
    pub fn reset(&mut self) {
        self.min_vals.clear();
        self.max_vals.clear();
    }

    #[inline]
    pub fn ch_axis(&self) -> usize {
        self.ch_axis
    }

    #[inline]
    pub fn min_vals(&self) -> &[f64] {
        &self.min_vals
    }

    #[inline]
    pub fn max_vals(&self) -> &[f64] {
        &self.max_vals
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerChannelSymmetric
        } else {
            QScheme::PerChannelAffine
        }
    }
}

/// Histogram-based calibration observer minimizing L2 quantization error (MSE) over candidate
/// clipping intervals, matching PyTorch `HistogramObserver`.
#[derive(Debug, Clone)]
pub struct HistogramObserver {
    bins: usize,
    quant_min: i32,
    quant_max: i32,
    symmetric: bool,
    eps: f64,
    min_val: f64,
    max_val: f64,
    histogram: Vec<f64>,
    observed: bool,
}

impl HistogramObserver {
    /// Creates a new `HistogramObserver` with `bins` histogram buckets (`bins >= 2`).
    pub fn new(
        bins: usize,
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        validate_observer_config("HistogramObserver", quant_min, quant_max, eps)?;
        if bins < 2 {
            return Err(FireError::InvalidArgument(format!(
                "HistogramObserver bins ({bins}) must be >= 2"
            )));
        }
        Ok(Self {
            bins,
            quant_min,
            quant_max,
            symmetric,
            eps,
            min_val: f64::INFINITY,
            max_val: f64::NEG_INFINITY,
            histogram: vec![0.0; bins],
            observed: false,
        })
    }

    /// Creates a `HistogramObserver` with PyTorch's default `bins = 2048`.
    pub fn with_default_bins(
        quant_min: i32,
        quant_max: i32,
        symmetric: bool,
        eps: f64,
    ) -> FireResult<Self> {
        Self::new(2048, quant_min, quant_max, symmetric, eps)
    }

    /// Accumulates `x` into the running histogram, re-binning via linear overlap interpolation
    /// whenever the observed `[min, max]` range expands.
    pub fn observe(&mut self, x: &Tensor) -> FireResult<()> {
        if !x.dtype().is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "HistogramObserver::observe requires floating-point tensor, got {}",
                x.dtype()
            )));
        }
        if x.numel() == 0 || x.device() == Device::Meta {
            return Ok(());
        }
        let vals = x.to_f64_vec()?;
        let mut bmin = f64::INFINITY;
        let mut bmax = f64::NEG_INFINITY;
        for &v in &vals {
            if v.is_finite() {
                bmin = bmin.min(v);
                bmax = bmax.max(v);
            }
        }
        if bmin > bmax {
            return Ok(());
        }

        if !self.observed {
            self.min_val = bmin;
            self.max_val = bmax;
            self.observed = true;
            accumulate_into_histogram(&mut self.histogram, self.min_val, self.max_val, &vals);
            return Ok(());
        }

        if bmin >= self.min_val && bmax <= self.max_val {
            accumulate_into_histogram(&mut self.histogram, self.min_val, self.max_val, &vals);
            return Ok(());
        }

        let new_min = self.min_val.min(bmin);
        let new_max = self.max_val.max(bmax);
        let mut combined = rebin_histogram(
            &self.histogram,
            self.min_val,
            self.max_val,
            new_min,
            new_max,
            self.bins,
        );
        accumulate_into_histogram(&mut combined, new_min, new_max, &vals);
        self.histogram = combined;
        self.min_val = new_min;
        self.max_val = new_max;
        Ok(())
    }

    /// Selects `(scale, zero_point)` minimizing L2 quantization error across candidate clipping
    /// intervals `[cand_min, cand_max]` derived from the observed histogram.
    pub fn calculate_qparams(&self) -> FireResult<(f64, i32)> {
        if !self.observed {
            return compute_qparams(
                f64::INFINITY,
                f64::NEG_INFINITY,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            );
        }
        if self.min_val == self.max_val {
            return compute_qparams(
                self.min_val,
                self.max_val,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            );
        }

        let bin_width = (self.max_val - self.min_val) / (self.bins as f64);
        let mut active = Vec::new();
        let mut total = 0.0f64;
        for (b, &h) in self.histogram.iter().enumerate() {
            if h > 0.0 {
                let center = self.min_val + (b as f64 + 0.5) * bin_width;
                active.push((center, h));
                total += h;
            }
        }
        if active.is_empty() || total <= 0.0 {
            return compute_qparams(
                self.min_val,
                self.max_val,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            );
        }

        let eval = |lo: f64, hi: f64| -> FireResult<(f64, f64, i32)> {
            let (scale, zp) = compute_qparams(
                lo,
                hi,
                self.quant_min,
                self.quant_max,
                self.symmetric,
                self.eps,
            )?;
            let qmin_f = f64::from(self.quant_min);
            let qmax_f = f64::from(self.quant_max);
            let zp_f = f64::from(zp);
            let mut err = 0.0f64;
            for &(x, count) in &active {
                let q = ((x / scale).round_ties_even() + zp_f).clamp(qmin_f, qmax_f);
                let x_hat = (q - zp_f) * scale;
                let diff = x - x_hat;
                err += count * diff * diff;
            }
            Ok((err, scale, zp))
        };

        // Always baseline against the full observed range so HistogramObserver is never worse than MinMax.
        let (mut best_err, mut best_scale, mut best_zp) = eval(self.min_val, self.max_val)?;

        if self.symmetric {
            let max_r = self.min_val.abs().max(self.max_val.abs());
            if max_r <= 0.0 {
                return Ok((best_scale, best_zp));
            }
            let mut radii = Vec::with_capacity(160);
            for k in 1..=128usize {
                radii.push(max_r * (k as f64) / 128.0);
            }
            // Add absolute-value quantile radii to catch sharp outliers.
            let mut by_abs: Vec<(f64, f64)> = active.iter().map(|&(x, c)| (x.abs(), c)).collect();
            by_abs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let quantiles = [0.5, 0.75, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0];
            let mut cdf = 0.0f64;
            let mut q_idx = 0usize;
            for &(ax, c) in &by_abs {
                cdf += c / total;
                while q_idx < quantiles.len() && cdf >= quantiles[q_idx] {
                    if ax > 0.0 {
                        radii.push(ax);
                    }
                    q_idx += 1;
                }
            }
            // Also test dropping the largest 1..=5 extreme active magnitudes.
            for drop_k in 1..=5usize {
                if by_abs.len() > drop_k {
                    let r = by_abs[by_abs.len() - 1 - drop_k].0;
                    if r > 0.0 {
                        radii.push(r);
                    }
                }
            }

            let mut best_r = max_r;
            for r in radii {
                let (err, s, z) = eval(-r, r)?;
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                    best_zp = z;
                    best_r = r;
                }
            }

            // Local refinement around best_r.
            let mut step = max_r / 128.0;
            for _ in 0..10 {
                let mut improved = false;
                for cand_r in [(best_r - step).max(self.eps), (best_r + step).min(max_r)] {
                    let (err, s, z) = eval(-cand_r, cand_r)?;
                    if err < best_err {
                        best_err = err;
                        best_scale = s;
                        best_zp = z;
                        best_r = cand_r;
                        improved = true;
                    }
                }
                if !improved {
                    step *= 0.5;
                }
            }
            return Ok((best_scale, best_zp));
        }

        // Asymmetric search: combine uniform grid, tail quantiles, and extreme-bin dropoffs.
        let mut lo_cands = vec![self.min_val];
        let mut hi_cands = vec![self.max_val];

        let grid_n = 16usize;
        for k in 1..grid_n {
            let frac = (k as f64) / (grid_n as f64);
            let v = self.min_val + frac * (self.max_val - self.min_val);
            lo_cands.push(v);
            hi_cands.push(v);
        }

        let lo_qs = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2];
        let hi_qs = [0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999, 0.9995];
        let mut cdf = 0.0f64;
        let mut li = 0usize;
        let mut hi = 0usize;
        for (b, &h) in self.histogram.iter().enumerate() {
            if h <= 0.0 {
                continue;
            }
            let left_edge = self.min_val + (b as f64) * bin_width;
            let right_edge = left_edge + bin_width;
            cdf += h / total;
            while li < lo_qs.len() && cdf >= lo_qs[li] {
                lo_cands.push(left_edge);
                li += 1;
            }
            while hi < hi_qs.len() && cdf >= hi_qs[hi] {
                hi_cands.push(right_edge);
                hi += 1;
            }
        }

        for drop_k in 1..=4usize {
            if active.len() > drop_k {
                lo_cands.push(active[drop_k].0 - 0.5 * bin_width);
                hi_cands.push(active[active.len() - 1 - drop_k].0 + 0.5 * bin_width);
            }
        }

        lo_cands.sort_by(f64::total_cmp);
        lo_cands.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);
        hi_cands.sort_by(f64::total_cmp);
        hi_cands.dedup_by(|a, b| (*a - *b).abs() <= 1e-12);

        let mut best_lo = self.min_val;
        let mut best_hi = self.max_val;
        for &lo in &lo_cands {
            for &hi_v in &hi_cands {
                if hi_v <= lo {
                    continue;
                }
                let (err, s, z) = eval(lo, hi_v)?;
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                    best_zp = z;
                    best_lo = lo;
                    best_hi = hi_v;
                }
            }
        }

        // Coordinate-descent refinement down to 1 histogram bin width.
        let mut step = (self.max_val - self.min_val) / 32.0;
        let min_step = bin_width.max(self.eps);
        let mut iters = 0usize;
        while step >= min_step && iters < 64 {
            iters += 1;
            let mut improved = false;
            for cand_lo in [
                (best_lo - step).max(self.min_val),
                (best_lo + step).min(best_hi - min_step),
            ] {
                if cand_lo < best_hi {
                    let (err, s, z) = eval(cand_lo, best_hi)?;
                    if err < best_err {
                        best_err = err;
                        best_scale = s;
                        best_zp = z;
                        best_lo = cand_lo;
                        improved = true;
                    }
                }
            }
            for cand_hi in [
                (best_hi - step).max(best_lo + min_step),
                (best_hi + step).min(self.max_val),
            ] {
                if cand_hi > best_lo {
                    let (err, s, z) = eval(best_lo, cand_hi)?;
                    if err < best_err {
                        best_err = err;
                        best_scale = s;
                        best_zp = z;
                        best_hi = cand_hi;
                        improved = true;
                    }
                }
            }
            if !improved {
                step *= 0.5;
            }
        }

        Ok((best_scale, best_zp))
    }

    /// Resets histogram counts and observed range.
    pub fn reset(&mut self) {
        self.histogram.fill(0.0);
        self.min_val = f64::INFINITY;
        self.max_val = f64::NEG_INFINITY;
        self.observed = false;
    }

    #[inline]
    pub fn bins(&self) -> usize {
        self.bins
    }

    #[inline]
    pub fn histogram(&self) -> &[f64] {
        &self.histogram
    }

    #[inline]
    pub fn has_observed(&self) -> bool {
        self.observed
    }

    #[inline]
    pub fn min_val(&self) -> f64 {
        self.min_val
    }

    #[inline]
    pub fn max_val(&self) -> f64 {
        self.max_val
    }

    #[inline]
    pub fn quant_min(&self) -> i32 {
        self.quant_min
    }

    #[inline]
    pub fn quant_max(&self) -> i32 {
        self.quant_max
    }

    #[inline]
    pub fn is_symmetric(&self) -> bool {
        self.symmetric
    }

    #[inline]
    pub fn eps(&self) -> f64 {
        self.eps
    }

    #[inline]
    pub fn qscheme(&self) -> QScheme {
        if self.symmetric {
            QScheme::PerTensorSymmetric
        } else {
            QScheme::PerTensorAffine
        }
    }
}

fn accumulate_into_histogram(hist: &mut [f64], min_val: f64, max_val: f64, vals: &[f64]) {
    let bins = hist.len();
    if bins == 0 {
        return;
    }
    if max_val <= min_val {
        let count = vals.iter().filter(|v| v.is_finite()).count() as f64;
        hist[0] += count;
        return;
    }
    let scale = (bins as f64) / (max_val - min_val);
    let max_idx = bins - 1;
    for &v in vals {
        if !v.is_finite() {
            continue;
        }
        let pos = ((v - min_val) * scale).floor();
        let idx = if pos <= 0.0 {
            0
        } else if pos >= max_idx as f64 {
            max_idx
        } else {
            pos as usize
        };
        hist[idx] += 1.0;
    }
}

fn rebin_histogram(
    old_hist: &[f64],
    old_min: f64,
    old_max: f64,
    new_min: f64,
    new_max: f64,
    bins: usize,
) -> Vec<f64> {
    let mut next = vec![0.0f64; bins];
    if bins == 0 || new_max <= new_min {
        return next;
    }
    let new_w = (new_max - new_min) / (bins as f64);
    if old_max <= old_min {
        let total: f64 = old_hist.iter().sum();
        let pos = ((old_min - new_min) / new_w).floor();
        let idx = if pos <= 0.0 {
            0
        } else if pos >= (bins - 1) as f64 {
            bins - 1
        } else {
            pos as usize
        };
        next[idx] += total;
        return next;
    }

    let old_w = (old_max - old_min) / (old_hist.len() as f64);
    for (i, &count) in old_hist.iter().enumerate() {
        if count <= 0.0 {
            continue;
        }
        let a = old_min + (i as f64) * old_w;
        let b = a + old_w;
        let j_lo = (((a - new_min) / new_w).floor().max(0.0) as usize).min(bins - 1);
        let j_hi = (((b - new_min) / new_w).floor().max(0.0) as usize).min(bins - 1);
        for (j, slot) in next.iter_mut().enumerate().take(j_hi + 1).skip(j_lo) {
            let nb_a = new_min + (j as f64) * new_w;
            let nb_b = nb_a + new_w;
            let overlap = (b.min(nb_b) - a.max(nb_a)).max(0.0);
            *slot += count * (overlap / old_w);
        }
    }
    next
}
