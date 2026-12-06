//! Quasi-Newton `LBFGS` optimizer (two-loop Hessian recursion + cubic-interpolated Strong Wolfe
//! line search) matching `torch.optim.LBFGS` and `AveragedModel` / `EmaAverager` (SWA & EMA)
//! matching `torch.optim.swa_utils.AveragedModel`.

use std::collections::{BTreeMap, VecDeque};

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult};

use crate::param_group::{scale_tensor, OptimizerStateDict};

// ============================================================================
// LBFGS Configuration & Loss Trait
// ============================================================================

/// Line-search algorithm used by [`LBFGS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineSearchFn {
    /// Cubic-interpolated Strong Wolfe line search (`c1 = 1e-4`, `c2 = 0.9`).
    StrongWolfe,
}

impl LineSearchFn {
    #[inline]
    fn to_code(self) -> f64 {
        match self {
            Self::StrongWolfe => 1.0,
        }
    }

    fn from_code(code: f64) -> FireResult<Option<Self>> {
        if code == 0.0 {
            Ok(None)
        } else if code == 1.0 {
            Ok(Some(Self::StrongWolfe))
        } else {
            Err(FireError::InvalidArgument(format!(
                "LBFGS load_state_dict invalid line_search_fn code {code}"
            )))
        }
    }
}

/// Hyperparameters for [`LBFGS`] matching `torch.optim.LBFGS`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LbfgsConfig {
    pub lr: f64,
    pub max_iter: usize,
    pub max_eval: Option<usize>,
    pub tolerance_grad: f64,
    pub tolerance_change: f64,
    pub history_size: usize,
    pub line_search_fn: Option<LineSearchFn>,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            lr: 1.0,
            max_iter: 20,
            max_eval: None,
            tolerance_grad: 1e-7,
            tolerance_change: 1e-9,
            history_size: 100,
            line_search_fn: None,
        }
    }
}

/// Scalar loss value returned by an [`LBFGS::step`] closure (`Tensor`, `f64`, or `f32`).
pub trait LbfgsLoss {
    /// Extracts the scalar objective value as `f64`.
    fn loss_f64(&self) -> FireResult<f64>;
}

impl LbfgsLoss for f64 {
    #[inline]
    fn loss_f64(&self) -> FireResult<f64> {
        Ok(*self)
    }
}

impl LbfgsLoss for f32 {
    #[inline]
    fn loss_f64(&self) -> FireResult<f64> {
        Ok(f64::from(*self))
    }
}

impl LbfgsLoss for Tensor {
    fn loss_f64(&self) -> FireResult<f64> {
        if self.numel() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "LBFGS closure loss tensor must have 1 element, got shape {}",
                self.shape()
            )));
        }
        self.to_f64_vec()?
            .first()
            .copied()
            .ok_or_else(|| FireError::InvalidArgument("Empty LBFGS loss tensor".into()))
    }
}

fn validate_lbfgs_config(cfg: &LbfgsConfig) -> FireResult<()> {
    if !cfg.lr.is_finite() || cfg.lr < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "LBFGS invalid learning rate: {}",
            cfg.lr
        )));
    }
    if !cfg.tolerance_grad.is_finite() || cfg.tolerance_grad < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "LBFGS invalid tolerance_grad: {}",
            cfg.tolerance_grad
        )));
    }
    if !cfg.tolerance_change.is_finite() || cfg.tolerance_change < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "LBFGS invalid tolerance_change: {}",
            cfg.tolerance_change
        )));
    }
    Ok(())
}

fn scalar_f64(t: &Tensor) -> FireResult<f64> {
    t.to_f64_vec()?
        .first()
        .copied()
        .ok_or_else(|| FireError::BackendError("Empty scalar reduction in LBFGS".into()))
}

fn flat_dot(a: &Tensor, b: &Tensor) -> FireResult<f64> {
    no_grad(|| scalar_f64(&a.mul(b)?.sum_dims(&[], false)?))
}

fn flat_abs_max(v: &Tensor) -> FireResult<f64> {
    no_grad(|| scalar_f64(&v.vector_norm(f64::INFINITY, &[], false)?))
}

fn flat_abs_sum(v: &Tensor) -> FireResult<f64> {
    no_grad(|| scalar_f64(&v.vector_norm(1.0, &[], false)?))
}

/// Cubic interpolation matching `torch/optim/lbfgs.py::_cubic_interpolate`.
fn cubic_interpolate(
    x1: f64,
    f1: f64,
    g1: f64,
    x2: f64,
    f2: f64,
    g2: f64,
    bounds: Option<(f64, f64)>,
) -> f64 {
    let (xmin_bound, xmax_bound) = match bounds {
        Some(b) => b,
        None => {
            if x1 <= x2 {
                (x1, x2)
            } else {
                (x2, x1)
            }
        }
    };

    if x1 == x2 {
        return 0.5 * (xmin_bound + xmax_bound);
    }

    let d1 = g1 + g2 - 3.0 * (f1 - f2) / (x1 - x2);
    let d2_square = d1 * d1 - g1 * g2;
    if d2_square >= 0.0 {
        let d2 = d2_square.sqrt();
        let min_pos = if x1 <= x2 {
            x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2.0 * d2))
        } else {
            x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2.0 * d2))
        };
        if min_pos.is_nan() {
            0.5 * (xmin_bound + xmax_bound)
        } else {
            let (lo, hi) = if xmin_bound <= xmax_bound {
                (xmin_bound, xmax_bound)
            } else {
                (xmax_bound, xmin_bound)
            };
            min_pos.clamp(lo, hi)
        }
    } else {
        0.5 * (xmin_bound + xmax_bound)
    }
}

struct StrongWolfeArgs<'a> {
    x_init: &'a [Tensor],
    t_init: f64,
    d: &'a Tensor,
    f: f64,
    g: &'a Tensor,
    gtd: f64,
    max_ls: usize,
}

/// Cubic-interpolated Strong Wolfe line search matching `torch/optim/lbfgs.py::_strong_wolfe`.
fn strong_wolfe<F>(
    mut obj_func: F,
    args: StrongWolfeArgs<'_>,
) -> FireResult<(f64, Tensor, f64, usize)>
where
    F: FnMut(&[Tensor], f64, &Tensor) -> FireResult<(f64, Tensor)>,
{
    const C1: f64 = 1e-4;
    const C2: f64 = 0.9;
    const TOLERANCE_CHANGE: f64 = 1e-9;

    let d_norm = flat_abs_max(args.d)?;
    let g = no_grad(|| args.g.clone_tensor())?;

    let mut t = args.t_init;
    let (mut f_new, mut g_new) = obj_func(args.x_init, t, args.d)?;
    let mut ls_func_evals = 1usize;
    let mut gtd_new = flat_dot(&g_new, args.d)?;

    let mut t_prev = 0.0f64;
    let mut f_prev = args.f;
    let mut g_prev = g.clone();
    let mut gtd_prev = args.gtd;

    let mut bracket: [f64; 2] = [0.0, t];
    let mut bracket_f: [f64; 2] = [args.f, f_new];
    let mut bracket_g: [Tensor; 2] = [g.clone(), no_grad(|| g_new.clone_tensor())?];
    let mut bracket_gtd: [f64; 2] = [args.gtd, gtd_new];

    let mut done = false;
    let mut ls_iter = 0usize;

    while ls_iter < args.max_ls {
        if f_new > (args.f + C1 * t * args.gtd) || (ls_iter > 1 && f_new >= f_prev) {
            bracket = [t_prev, t];
            bracket_f = [f_prev, f_new];
            bracket_g = [g_prev, no_grad(|| g_new.clone_tensor())?];
            bracket_gtd = [gtd_prev, gtd_new];
            break;
        }

        if gtd_new.abs() <= -C2 * args.gtd {
            return Ok((f_new, g_new, t, ls_func_evals));
        }

        if gtd_new >= 0.0 {
            bracket = [t_prev, t];
            bracket_f = [f_prev, f_new];
            bracket_g = [g_prev, no_grad(|| g_new.clone_tensor())?];
            bracket_gtd = [gtd_prev, gtd_new];
            break;
        }

        let min_step = t + 0.01 * (t - t_prev);
        let max_step = t * 10.0;
        let tmp = t;
        t = cubic_interpolate(
            t_prev,
            f_prev,
            gtd_prev,
            t,
            f_new,
            gtd_new,
            Some((min_step, max_step)),
        );

        t_prev = tmp;
        f_prev = f_new;
        g_prev = no_grad(|| g_new.clone_tensor())?;
        gtd_prev = gtd_new;

        let (fn_next, gn_next) = obj_func(args.x_init, t, args.d)?;
        f_new = fn_next;
        g_new = gn_next;
        ls_func_evals += 1;
        gtd_new = flat_dot(&g_new, args.d)?;
        ls_iter += 1;
    }

    if ls_iter == args.max_ls {
        bracket = [0.0, t];
        bracket_f = [args.f, f_new];
        bracket_g = [g, g_new];
        bracket_gtd = [args.gtd, gtd_new];
    }

    // Zoom phase
    let mut insuf_progress = false;
    let (mut low_pos, mut high_pos) = if bracket_f[0] <= bracket_f[1] {
        (0usize, 1usize)
    } else {
        (1usize, 0usize)
    };

    while !done && ls_iter < args.max_ls {
        if (bracket[1] - bracket[0]).abs() * d_norm < TOLERANCE_CHANGE {
            break;
        }

        t = cubic_interpolate(
            bracket[0],
            bracket_f[0],
            bracket_gtd[0],
            bracket[1],
            bracket_f[1],
            bracket_gtd[1],
            None,
        );

        let b_min = bracket[0].min(bracket[1]);
        let b_max = bracket[0].max(bracket[1]);
        let eps = 0.1 * (b_max - b_min);
        if (b_max - t).min(t - b_min) < eps {
            if insuf_progress || t >= b_max || t <= b_min {
                if (t - b_max).abs() < (t - b_min).abs() {
                    t = b_max - eps;
                } else {
                    t = b_min + eps;
                }
                insuf_progress = false;
            } else {
                insuf_progress = true;
            }
        } else {
            insuf_progress = false;
        }

        let (f_eval, g_eval) = obj_func(args.x_init, t, args.d)?;
        ls_func_evals += 1;
        let gtd_eval = flat_dot(&g_eval, args.d)?;
        ls_iter += 1;

        if f_eval > (args.f + C1 * t * args.gtd) || f_eval >= bracket_f[low_pos] {
            bracket[high_pos] = t;
            bracket_f[high_pos] = f_eval;
            bracket_g[high_pos] = no_grad(|| g_eval.clone_tensor())?;
            bracket_gtd[high_pos] = gtd_eval;
            if bracket_f[0] <= bracket_f[1] {
                low_pos = 0;
                high_pos = 1;
            } else {
                low_pos = 1;
                high_pos = 0;
            }
        } else {
            if gtd_eval.abs() <= -C2 * args.gtd {
                done = true;
            } else if gtd_eval * (bracket[high_pos] - bracket[low_pos]) >= 0.0 {
                bracket[high_pos] = bracket[low_pos];
                bracket_f[high_pos] = bracket_f[low_pos];
                bracket_g[high_pos] = bracket_g[low_pos].clone();
                bracket_gtd[high_pos] = bracket_gtd[low_pos];
            }
            bracket[low_pos] = t;
            bracket_f[low_pos] = f_eval;
            bracket_g[low_pos] = no_grad(|| g_eval.clone_tensor())?;
            bracket_gtd[low_pos] = gtd_eval;
        }
    }

    Ok((
        bracket_f[low_pos],
        bracket_g[low_pos].clone(),
        bracket[low_pos],
        ls_func_evals,
    ))
}

/// Limited-memory BFGS quasi-Newton optimizer matching `torch.optim.LBFGS`.
///
/// Supports both fixed-step updates and cubic-interpolated Strong Wolfe line search
/// (`LineSearchFn::StrongWolfe`), preserving curvature history across [`LBFGS::step`] calls
/// and serializing full state via [`LBFGS::state_dict`].
pub struct LBFGS {
    params: Vec<Tensor>,
    config: LbfgsConfig,
    func_evals: usize,
    n_iter: usize,
    d: Option<Tensor>,
    t: f64,
    old_dirs: VecDeque<Tensor>,
    old_stps: VecDeque<Tensor>,
    ro: VecDeque<f64>,
    h_diag: f64,
    prev_flat_grad: Option<Tensor>,
    prev_loss: Option<f64>,
}

impl LBFGS {
    /// Initializes an `LBFGS` optimizer over `params` with `config`.
    pub fn new(params: Vec<Tensor>, config: LbfgsConfig) -> FireResult<Self> {
        validate_lbfgs_config(&config)?;
        if let Some(first) = params.first() {
            let dev = first.device();
            let dt = first.dtype();
            for p in &params {
                if !p.dtype().is_floating_point() {
                    return Err(FireError::DTypeMismatch(format!(
                        "LBFGS expects floating-point parameters, got {}",
                        p.dtype()
                    )));
                }
                if p.device() != dev {
                    return Err(FireError::DeviceMismatch(format!(
                        "LBFGS requires all parameters on the same device ({dev} vs {})",
                        p.device()
                    )));
                }
                if p.dtype() != dt {
                    return Err(FireError::DTypeMismatch(format!(
                        "LBFGS requires all parameters to share dtype ({dt} vs {})",
                        p.dtype()
                    )));
                }
            }
        }
        Ok(Self {
            params,
            config,
            func_evals: 0,
            n_iter: 0,
            d: None,
            t: 0.0,
            old_dirs: VecDeque::new(),
            old_stps: VecDeque::new(),
            ro: VecDeque::new(),
            h_diag: 1.0,
            prev_flat_grad: None,
            prev_loss: None,
        })
    }

    #[inline]
    pub fn params(&self) -> &[Tensor] {
        &self.params
    }

    #[inline]
    pub fn lr(&self) -> f64 {
        self.config.lr
    }

    #[inline]
    pub fn set_lr(&mut self, lr: f64) {
        self.config.lr = lr;
    }

    #[inline]
    pub fn func_evals(&self) -> usize {
        self.func_evals
    }

    #[inline]
    pub fn n_iter(&self) -> usize {
        self.n_iter
    }

    /// Clears gradients on all tracked parameters.
    pub fn zero_grad(&self) {
        for p in &self.params {
            p.zero_grad();
        }
    }

    fn total_numel(&self) -> usize {
        self.params.iter().map(Tensor::numel).sum()
    }

    fn gather_flat_grad(params: &[Tensor], dtype: DType, device: Device) -> FireResult<Tensor> {
        no_grad(|| -> FireResult<Tensor> {
            let mut views = Vec::with_capacity(params.len());
            for p in params {
                let n = p.numel();
                if n == 0 {
                    continue;
                }
                let flat = match p.grad() {
                    Some(g) => {
                        if g.device() != device {
                            return Err(FireError::DeviceMismatch(format!(
                                "LBFGS grad device {} differs from param device {device}",
                                g.device()
                            )));
                        }
                        if g.shape() != p.shape() {
                            return Err(FireError::ShapeMismatch(format!(
                                "LBFGS grad shape {} differs from param shape {}",
                                g.shape(),
                                p.shape()
                            )));
                        }
                        let g_cast = if g.dtype() == dtype {
                            g.detach()
                        } else {
                            g.to_dtype(dtype)?.detach()
                        };
                        g_cast.reshape(&[n])?
                    }
                    None => Tensor::zeros(&[n], dtype, device)?,
                };
                views.push(flat);
            }
            if views.len() == 1 {
                views[0].clone_tensor()
            } else {
                let refs: Vec<&Tensor> = views.iter().collect();
                Tensor::cat(&refs, 0)
            }
        })
    }

    fn add_grad(params: &[Tensor], step_size: f64, update: &Tensor) -> FireResult<()> {
        no_grad(|| -> FireResult<()> {
            let mut offset = 0usize;
            for p in params {
                let n = p.numel();
                if n == 0 {
                    continue;
                }
                let chunk = update.narrow(0, offset, n)?.reshape(p.dims())?;
                let next_p = p.add(&scale_tensor(&chunk, step_size)?)?;
                p.copy_(&next_p)?;
                offset += n;
            }
            Ok(())
        })
    }

    fn clone_params(params: &[Tensor]) -> FireResult<Vec<Tensor>> {
        no_grad(|| params.iter().map(Tensor::clone_tensor).collect())
    }

    fn set_params(params: &[Tensor], data: &[Tensor]) -> FireResult<()> {
        no_grad(|| -> FireResult<()> {
            for (p, src) in params.iter().zip(data.iter()) {
                p.copy_(src)?;
            }
            Ok(())
        })
    }

    /// Executes one `LBFGS` optimization step (up to `max_iter` quasi-Newton iterations),
    /// returning the initial objective value produced by `closure`.
    pub fn step<L, F>(&mut self, mut closure: F) -> FireResult<L>
    where
        L: LbfgsLoss,
        F: FnMut() -> FireResult<L>,
    {
        validate_lbfgs_config(&self.config)?;

        let orig_loss = closure()?;
        let total_numel = self.total_numel();
        if self.params.is_empty() || total_numel == 0 || self.params[0].device() == Device::Meta {
            return Ok(orig_loss);
        }

        let dtype = self.params[0].dtype();
        let device = self.params[0].device();
        let lr = self.config.lr;
        let max_iter = self.config.max_iter;
        let max_eval = self.config.max_eval.unwrap_or((max_iter * 5) / 4);
        let tolerance_grad = self.config.tolerance_grad;
        let tolerance_change = self.config.tolerance_change;
        let history_size = self.config.history_size;
        let line_search_fn = self.config.line_search_fn;

        let mut loss = orig_loss.loss_f64()?;
        let mut current_evals = 1usize;
        self.func_evals += 1;

        let mut flat_grad = Self::gather_flat_grad(&self.params, dtype, device)?;
        let mut opt_cond = flat_abs_max(&flat_grad)? <= tolerance_grad;
        if opt_cond {
            return Ok(orig_loss);
        }

        let mut d = self.d.take();
        let mut t = self.t;
        let mut prev_flat_grad = self.prev_flat_grad.take();
        let mut prev_loss = self.prev_loss.unwrap_or(loss);

        let mut iter_count = 0usize;
        while iter_count < max_iter {
            iter_count += 1;
            self.n_iter += 1;

            // 1. Compute descent direction via L-BFGS two-loop recursion
            let dir = if self.n_iter == 1 {
                self.old_dirs.clear();
                self.old_stps.clear();
                self.ro.clear();
                self.h_diag = 1.0;
                no_grad(|| flat_grad.neg())?
            } else {
                no_grad(|| -> FireResult<Tensor> {
                    if let (Some(prev_g), Some(prev_d)) = (&prev_flat_grad, &d) {
                        let y = flat_grad.sub(prev_g)?;
                        let s = scale_tensor(prev_d, t)?;
                        let ys = flat_dot(&y, &s)?;
                        if ys > 1e-10 {
                            if history_size > 0 {
                                if self.old_dirs.len() == history_size {
                                    self.old_dirs.pop_front();
                                    self.old_stps.pop_front();
                                    self.ro.pop_front();
                                }
                                let yy = flat_dot(&y, &y)?;
                                self.old_dirs.push_back(y);
                                self.old_stps.push_back(s);
                                self.ro.push_back(1.0 / ys);
                                self.h_diag = ys / yy;
                            } else {
                                let yy = flat_dot(&y, &y)?;
                                self.h_diag = ys / yy;
                            }
                        }
                    }

                    let num_old = self.old_dirs.len();
                    let mut al = vec![0.0f64; num_old];
                    let mut q = flat_grad.neg()?;
                    for i in (0..num_old).rev() {
                        let alpha_i = flat_dot(&self.old_stps[i], &q)? * self.ro[i];
                        al[i] = alpha_i;
                        q = q.add(&scale_tensor(&self.old_dirs[i], -alpha_i)?)?;
                    }

                    let mut r = scale_tensor(&q, self.h_diag)?;
                    for (i, &al_i) in al.iter().enumerate() {
                        let be_i = flat_dot(&self.old_dirs[i], &r)? * self.ro[i];
                        r = r.add(&scale_tensor(&self.old_stps[i], al_i - be_i)?)?;
                    }
                    Ok(r)
                })?
            };

            prev_flat_grad = Some(no_grad(|| flat_grad.clone_tensor())?);
            prev_loss = loss;

            // 2. Initial step length
            if self.n_iter == 1 {
                let g_abs_sum = flat_abs_sum(&flat_grad)?;
                t = 1.0_f64.min(1.0 / g_abs_sum) * lr;
            } else {
                t = lr;
            }

            // 3. Directional derivative check
            let gtd = flat_dot(&flat_grad, &dir)?;
            d = Some(dir);
            if gtd > -tolerance_change {
                break;
            }

            let d_ref = d
                .as_ref()
                .ok_or_else(|| FireError::BackendError("Missing LBFGS direction".into()))?;

            // 4. Optional Strong Wolfe line search or fixed step
            let mut ls_func_evals = 0usize;
            if let Some(LineSearchFn::StrongWolfe) = line_search_fn {
                let x_init = Self::clone_params(&self.params)?;
                let params_ref = &self.params;
                let max_ls = max_eval.saturating_sub(current_evals);
                let (f_ls, g_ls, t_ls, evals_ls) = strong_wolfe(
                    |x, step_len, direction| -> FireResult<(f64, Tensor)> {
                        Self::add_grad(params_ref, step_len, direction)?;
                        let eval_loss = closure()?.loss_f64()?;
                        let eval_grad = Self::gather_flat_grad(params_ref, dtype, device)?;
                        Self::set_params(params_ref, x)?;
                        Ok((eval_loss, eval_grad))
                    },
                    StrongWolfeArgs {
                        x_init: &x_init,
                        t_init: t,
                        d: d_ref,
                        f: loss,
                        g: &flat_grad,
                        gtd,
                        max_ls,
                    },
                )?;
                loss = f_ls;
                flat_grad = g_ls;
                t = t_ls;
                ls_func_evals = evals_ls;
                Self::add_grad(&self.params, t, d_ref)?;
                opt_cond = flat_abs_max(&flat_grad)? <= tolerance_grad;
            } else {
                Self::add_grad(&self.params, t, d_ref)?;
                if iter_count != max_iter {
                    loss = closure()?.loss_f64()?;
                    flat_grad = Self::gather_flat_grad(&self.params, dtype, device)?;
                    opt_cond = flat_abs_max(&flat_grad)? <= tolerance_grad;
                    ls_func_evals = 1;
                }
            }

            current_evals += ls_func_evals;
            self.func_evals += ls_func_evals;

            // 5. Convergence & budget termination checks (exact lbfgs.py order)
            if iter_count == max_iter {
                break;
            }
            if current_evals >= max_eval {
                break;
            }
            if opt_cond {
                break;
            }
            if flat_abs_max(d_ref)? * t.abs() <= tolerance_change {
                break;
            }
            if (loss - prev_loss).abs() < tolerance_change {
                break;
            }
        }

        self.d = d;
        self.t = t;
        self.prev_flat_grad = prev_flat_grad;
        self.prev_loss = Some(prev_loss);
        Ok(orig_loss)
    }

    /// Total physical bytes held by L-BFGS curvature history and flat state vectors.
    pub fn state_bytes(&self) -> usize {
        let mut total = 0usize;
        let add_t = |t: &Tensor| {
            if t.device() != Device::Meta {
                t.numel() * t.dtype().byte_size()
            } else {
                0
            }
        };
        if let Some(ref d) = self.d {
            total += add_t(d);
        }
        if let Some(ref g) = self.prev_flat_grad {
            total += add_t(g);
        }
        for v in &self.old_dirs {
            total += add_t(v);
        }
        for v in &self.old_stps {
            total += add_t(v);
        }
        total
    }

    /// Exports L-BFGS curvature history, flat buffers, and scalar state as an [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();

        scalars.insert("lr".into(), self.config.lr);
        scalars.insert("max_iter".into(), self.config.max_iter as f64);
        if let Some(me) = self.config.max_eval {
            scalars.insert("max_eval".into(), me as f64);
        }
        scalars.insert("tolerance_grad".into(), self.config.tolerance_grad);
        scalars.insert("tolerance_change".into(), self.config.tolerance_change);
        scalars.insert("history_size".into(), self.config.history_size as f64);
        scalars.insert(
            "line_search_fn".into(),
            self.config
                .line_search_fn
                .map_or(0.0, LineSearchFn::to_code),
        );
        scalars.insert("func_evals".into(), self.func_evals as f64);
        scalars.insert("n_iter".into(), self.n_iter as f64);
        scalars.insert("t".into(), self.t);
        scalars.insert("h_diag".into(), self.h_diag);
        scalars.insert("history_len".into(), self.old_dirs.len() as f64);
        if let Some(pl) = self.prev_loss {
            scalars.insert("prev_loss".into(), pl);
        }

        if let Some(ref d) = self.d {
            tensors.insert("d".into(), d.detach());
        }
        if let Some(ref g) = self.prev_flat_grad {
            tensors.insert("prev_flat_grad".into(), g.detach());
        }
        for (idx, ((dir, stp), &r)) in self
            .old_dirs
            .iter()
            .zip(self.old_stps.iter())
            .zip(self.ro.iter())
            .enumerate()
        {
            tensors.insert(format!("old_dir.{idx}"), dir.detach());
            tensors.insert(format!("old_stp.{idx}"), stp.detach());
            scalars.insert(format!("ro.{idx}"), r);
        }

        OptimizerStateDict {
            step: self.n_iter,
            tensors,
            scalars,
        }
    }

    /// Restores L-BFGS curvature history, flat buffers, and scalar state from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        let mut next_cfg = self.config;
        if let Some(&v) = state.scalars.get("lr") {
            next_cfg.lr = v;
        }
        if let Some(&v) = state.scalars.get("max_iter") {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "LBFGS load_state_dict invalid max_iter {v}"
                )));
            }
            next_cfg.max_iter = v.round() as usize;
        }
        if let Some(&v) = state.scalars.get("max_eval") {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "LBFGS load_state_dict invalid max_eval {v}"
                )));
            }
            next_cfg.max_eval = Some(v.round() as usize);
        }
        if let Some(&v) = state.scalars.get("tolerance_grad") {
            next_cfg.tolerance_grad = v;
        }
        if let Some(&v) = state.scalars.get("tolerance_change") {
            next_cfg.tolerance_change = v;
        }
        if let Some(&v) = state.scalars.get("history_size") {
            if !v.is_finite() || v < 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "LBFGS load_state_dict invalid history_size {v}"
                )));
            }
            next_cfg.history_size = v.round() as usize;
        }
        if let Some(&v) = state.scalars.get("line_search_fn") {
            next_cfg.line_search_fn = LineSearchFn::from_code(v)?;
        }
        validate_lbfgs_config(&next_cfg)?;

        let total_n = self.total_numel();
        let target_dev = self.params.first().map_or(Device::Cpu, Tensor::device);
        let target_dt = self.params.first().map_or(DType::F32, Tensor::dtype);

        let place_flat = |key: &str| -> FireResult<Option<Tensor>> {
            match state.tensors.get(key) {
                Some(t) => {
                    if t.dims() != [total_n] {
                        return Err(FireError::ShapeMismatch(format!(
                            "LBFGS load_state_dict {key} expected shape [{total_n}], got {}",
                            t.shape()
                        )));
                    }
                    if target_dev == Device::Meta {
                        Ok(Some(Tensor::empty(&[total_n], target_dt, Device::Meta)?))
                    } else {
                        let placed = no_grad(|| -> FireResult<Tensor> {
                            t.detach()
                                .to_device(target_dev)?
                                .to_dtype(target_dt)?
                                .clone_tensor()
                        })?;
                        Ok(Some(placed))
                    }
                }
                None => Ok(None),
            }
        };

        let next_d = place_flat("d")?;
        let next_prev_g = place_flat("prev_flat_grad")?;

        let hist_len = state
            .scalars
            .get("history_len")
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
            .round() as usize;
        let mut next_dirs = VecDeque::with_capacity(hist_len);
        let mut next_stps = VecDeque::with_capacity(hist_len);
        let mut next_ro = VecDeque::with_capacity(hist_len);
        for idx in 0..hist_len {
            let dir_key = format!("old_dir.{idx}");
            let stp_key = format!("old_stp.{idx}");
            let ro_key = format!("ro.{idx}");
            let dir = place_flat(&dir_key)?.ok_or_else(|| {
                FireError::InvalidArgument(format!("LBFGS load_state_dict missing {dir_key}"))
            })?;
            let stp = place_flat(&stp_key)?.ok_or_else(|| {
                FireError::InvalidArgument(format!("LBFGS load_state_dict missing {stp_key}"))
            })?;
            let r = state.scalars.get(&ro_key).copied().ok_or_else(|| {
                FireError::InvalidArgument(format!("LBFGS load_state_dict missing {ro_key}"))
            })?;
            next_dirs.push_back(dir);
            next_stps.push_back(stp);
            next_ro.push_back(r);
        }

        self.config = next_cfg;
        self.func_evals = state
            .scalars
            .get("func_evals")
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
            .round() as usize;
        self.n_iter = state
            .scalars
            .get("n_iter")
            .copied()
            .unwrap_or(state.step as f64)
            .max(0.0)
            .round() as usize;
        self.t = state.scalars.get("t").copied().unwrap_or(0.0);
        self.h_diag = state.scalars.get("h_diag").copied().unwrap_or(1.0);
        self.prev_loss = state.scalars.get("prev_loss").copied();
        self.d = next_d;
        self.prev_flat_grad = next_prev_g;
        self.old_dirs = next_dirs;
        self.old_stps = next_stps;
        self.ro = next_ro;
        Ok(())
    }
}

// ============================================================================
// AveragedModel / EmaAverager (SWA & EMA)
// ============================================================================

/// Parameter averaging mode for [`AveragedModel`] / [`EmaAverager`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AvgMode {
    /// Equal-weight Stochastic Weight Averaging (`avg + (current - avg) / (n_averaged + 1)`).
    Swa,
    /// Exponential Moving Average (`decay * avg + (1 - decay) * current`).
    Ema { decay: f64 },
}

fn validate_avg_mode(mode: AvgMode) -> FireResult<()> {
    if let AvgMode::Ema { decay } = mode {
        if !decay.is_finite() || !(0.0..=1.0).contains(&decay) {
            return Err(FireError::InvalidArgument(format!(
                "AveragedModel invalid EMA decay {decay} (expected in [0.0, 1.0])"
            )));
        }
    }
    Ok(())
}

/// Device-resident Stochastic Weight Averaging (SWA) and Exponential Moving Average (EMA)
/// model parameter tracker matching `torch.optim.swa_utils.AveragedModel`.
///
/// On the first call to [`AveragedModel::update_parameters`] (`n_averaged == 0`), the current
/// parameter values are copied verbatim. Every subsequent call blends according to [`AvgMode`].
pub struct AveragedModel {
    averaged: Vec<Tensor>,
    mode: AvgMode,
    n_averaged: usize,
}

/// Alias for [`AveragedModel`] when used for Exponential Moving Average weight tracking.
pub type EmaAverager = AveragedModel;

impl AveragedModel {
    /// Creates an `AveragedModel` cloning the initial `params` onto independent storage.
    pub fn new(params: &[Tensor], mode: AvgMode) -> FireResult<Self> {
        validate_avg_mode(mode)?;
        let averaged = no_grad(|| -> FireResult<Vec<Tensor>> {
            params.iter().map(|p| p.detach().clone_tensor()).collect()
        })?;
        Ok(Self {
            averaged,
            mode,
            n_averaged: 0,
        })
    }

    /// Convenience constructor for equal-weight Stochastic Weight Averaging ([`AvgMode::Swa`]).
    pub fn swa(params: &[Tensor]) -> FireResult<Self> {
        Self::new(params, AvgMode::Swa)
    }

    /// Convenience constructor for Exponential Moving Average ([`AvgMode::Ema`]).
    pub fn ema(params: &[Tensor], decay: f64) -> FireResult<Self> {
        Self::new(params, AvgMode::Ema { decay })
    }

    /// Updates averaged parameters from `current` on-device without autograd tracking.
    ///
    /// Matches `torch.optim.swa_utils.AveragedModel.update_parameters`:
    /// - When `n_averaged == 0`, copies `current` directly into averaged parameters.
    /// - When `n_averaged > 0`, applies `Swa` (`avg + (current - avg) / (n_averaged + 1)`)
    ///   or `Ema` (`decay * avg + (1 - decay) * current`).
    pub fn update_parameters(&mut self, current: &[Tensor]) -> FireResult<()> {
        if current.len() != self.averaged.len() {
            return Err(FireError::ShapeMismatch(format!(
                "AveragedModel::update_parameters expected {} tensors, got {}",
                self.averaged.len(),
                current.len()
            )));
        }

        let n_avg = self.n_averaged;
        let mode = self.mode;

        no_grad(|| -> FireResult<()> {
            for (avg, cur_raw) in self.averaged.iter().zip(current.iter()) {
                if avg.shape() != cur_raw.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "AveragedModel parameter shape {} differs from current shape {}",
                        avg.shape(),
                        cur_raw.shape()
                    )));
                }
                if avg.device() == Device::Meta {
                    continue;
                }
                if cur_raw.device() == Device::Meta {
                    return Err(FireError::DeviceMismatch(
                        "Cannot update materialized AveragedModel from Meta tensor".into(),
                    ));
                }
                if avg.numel() == 0 {
                    continue;
                }

                let cur_dev = if cur_raw.device() == avg.device() {
                    cur_raw.detach()
                } else {
                    cur_raw.detach().to_device(avg.device())?
                };
                let cur = if cur_dev.dtype() == avg.dtype() {
                    cur_dev
                } else {
                    cur_dev.to_dtype(avg.dtype())?
                };

                if n_avg == 0 {
                    avg.copy_(&cur)?;
                } else {
                    let updated = match mode {
                        AvgMode::Swa => {
                            let weight = 1.0 / ((n_avg + 1) as f64);
                            avg.lerp_scalar(&cur, weight)?
                        }
                        AvgMode::Ema { decay } => {
                            scale_tensor(avg, decay)?.add(&scale_tensor(&cur, 1.0 - decay)?)?
                        }
                    };
                    avg.copy_(&updated)?;
                }
            }
            Ok(())
        })?;

        self.n_averaged += 1;
        Ok(())
    }

    /// Copies the averaged parameter tensors into `target` in place (e.g. for evaluation).
    pub fn copy_to(&self, target: &[Tensor]) -> FireResult<()> {
        if target.len() != self.averaged.len() {
            return Err(FireError::ShapeMismatch(format!(
                "AveragedModel::copy_to expected {} target tensors, got {}",
                self.averaged.len(),
                target.len()
            )));
        }
        no_grad(|| -> FireResult<()> {
            for (dst, src) in target.iter().zip(self.averaged.iter()) {
                if dst.shape() != src.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "AveragedModel::copy_to shape {} differs from averaged shape {}",
                        dst.shape(),
                        src.shape()
                    )));
                }
                if dst.device() == Device::Meta || dst.numel() == 0 {
                    continue;
                }
                let src_aligned = if src.device() == dst.device() {
                    src.detach()
                } else {
                    src.detach().to_device(dst.device())?
                };
                let src_typed = if src_aligned.dtype() == dst.dtype() {
                    src_aligned
                } else {
                    src_aligned.to_dtype(dst.dtype())?
                };
                dst.copy_(&src_typed)?;
            }
            Ok(())
        })
    }

    /// Returns an immutable slice of the averaged parameter tensors.
    #[inline]
    pub fn averaged_parameters(&self) -> &[Tensor] {
        &self.averaged
    }

    /// Number of parameter snapshots incorporated into the running average.
    #[inline]
    pub fn n_averaged(&self) -> usize {
        self.n_averaged
    }

    /// Averaging mode (`AvgMode::Swa` or `AvgMode::Ema`).
    #[inline]
    pub fn mode(&self) -> AvgMode {
        self.mode
    }

    /// Total physical bytes held by averaged parameter tensors.
    pub fn state_bytes(&self) -> usize {
        self.averaged
            .iter()
            .filter(|t| t.device() != Device::Meta)
            .map(|t| t.numel() * t.dtype().byte_size())
            .sum()
    }

    /// Exports averaged tensors and metadata as an [`OptimizerStateDict`].
    pub fn state_dict(&self) -> OptimizerStateDict {
        let mut tensors = BTreeMap::new();
        let mut scalars = BTreeMap::new();

        scalars.insert("n_averaged".into(), self.n_averaged as f64);
        match self.mode {
            AvgMode::Swa => {
                scalars.insert("mode".into(), 0.0);
            }
            AvgMode::Ema { decay } => {
                scalars.insert("mode".into(), 1.0);
                scalars.insert("decay".into(), decay);
            }
        }
        for (i, t) in self.averaged.iter().enumerate() {
            tensors.insert(format!("p{i}.averaged"), t.detach());
        }

        OptimizerStateDict {
            step: self.n_averaged,
            tensors,
            scalars,
        }
    }

    /// Restores averaged tensors and counter from `state`.
    pub fn load_state_dict(&mut self, state: &OptimizerStateDict) -> FireResult<()> {
        let next_mode = match state.scalars.get("mode").copied() {
            Some(0.0) => AvgMode::Swa,
            Some(1.0) => {
                let decay = state.scalars.get("decay").copied().ok_or_else(|| {
                    FireError::InvalidArgument(
                        "AveragedModel load_state_dict missing decay for EMA mode".into(),
                    )
                })?;
                AvgMode::Ema { decay }
            }
            Some(other) => {
                return Err(FireError::InvalidArgument(format!(
                    "AveragedModel load_state_dict invalid mode code {other}"
                )));
            }
            None => self.mode,
        };
        validate_avg_mode(next_mode)?;

        let next_n = state
            .scalars
            .get("n_averaged")
            .copied()
            .unwrap_or(state.step as f64);
        if !next_n.is_finite() || next_n < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "AveragedModel load_state_dict invalid n_averaged {next_n}"
            )));
        }

        let mut next_avg = Vec::with_capacity(self.averaged.len());
        for (i, cur) in self.averaged.iter().enumerate() {
            let key = format!("p{i}.averaged");
            if let Some(src) = state.tensors.get(&key) {
                if src.shape() != cur.shape() {
                    return Err(FireError::ShapeMismatch(format!(
                        "AveragedModel load_state_dict {key} shape {} differs from expected {}",
                        src.shape(),
                        cur.shape()
                    )));
                }
                if cur.device() == Device::Meta {
                    next_avg.push(cur.clone());
                } else {
                    let placed = no_grad(|| -> FireResult<Tensor> {
                        src.detach()
                            .to_device(cur.device())?
                            .to_dtype(cur.dtype())?
                            .clone_tensor()
                    })?;
                    next_avg.push(placed);
                }
            } else {
                next_avg.push(cur.clone());
            }
        }

        self.mode = next_mode;
        self.n_averaged = next_n.round() as usize;
        self.averaged = next_avg;
        Ok(())
    }
}

// ============================================================================
// Unit Tests (Rosenbrock Strong Wolfe, Fixed-Step, SWA/EMA, Live iGPU)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(label: &str, got: &[f64], expected: &[f64], tol: f64) {
        assert_eq!(got.len(), expected.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn lbfgs_strong_wolfe_minimizes_rosenbrock() -> FireResult<()> {
        // f(x, y) = (1 - x)^2 + 100 * (y - x^2)^2, global minimum at (1, 1) with f = 0.
        let xy = Tensor::from_f64(&[-1.2, 1.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let mut opt = LBFGS::new(
            vec![xy.clone()],
            LbfgsConfig {
                lr: 1.0,
                max_iter: 40,
                max_eval: Some(80),
                tolerance_grad: 1e-8,
                tolerance_change: 1e-12,
                history_size: 20,
                line_search_fn: Some(LineSearchFn::StrongWolfe),
            },
        )?;

        let one = Tensor::from_f64(&[1.0], &[1], Device::Cpu)?;
        let hundred = Tensor::from_f64(&[100.0], &[1], Device::Cpu)?;

        let _ = opt.step(|| -> FireResult<Tensor> {
            xy.zero_grad();
            let x = xy.narrow(0, 0, 1)?;
            let y = xy.narrow(0, 1, 1)?;
            let t1 = one.sub(&x)?.square()?;
            let t2 = y.sub(&x.square()?)?.square()?.mul(&hundred)?;
            let loss = t1.add(&t2)?.sum_dims(&[], false)?;
            loss.backward()?;
            Ok(loss)
        })?;

        let sol = xy.to_f64_vec()?;
        assert_close("rosenbrock strong_wolfe", &sol, &[1.0, 1.0], 1e-5);
        assert!(opt.func_evals() > 1);
        assert!(opt.state_bytes() > 0);
        Ok(())
    }

    #[test]
    fn lbfgs_fixed_step_quadratic_and_state_dict() -> FireResult<()> {
        // f(x) = 0.5 * (2*x0^2 + 6*x1^2) - (4*x0 - 6*x1), optimum at (2, -1).
        let x = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let mut opt = LBFGS::new(
            vec![x.clone()],
            LbfgsConfig {
                lr: 0.5,
                max_iter: 5,
                max_eval: Some(10),
                tolerance_grad: 1e-9,
                tolerance_change: 1e-12,
                history_size: 10,
                line_search_fn: None,
            },
        )?;

        let eval_quad = |param: &Tensor| -> FireResult<f64> {
            let v = param.to_f64_vec()?;
            let loss = 0.5 * (2.0 * v[0] * v[0] + 6.0 * v[1] * v[1]) - (4.0 * v[0] - 6.0 * v[1]);
            let g0 = 2.0 * v[0] - 4.0;
            let g1 = 6.0 * v[1] + 6.0;
            param.set_grad(Some(Tensor::from_f64(&[g0, g1], &[2], Device::Cpu)?));
            Ok(loss)
        };

        // Run first step and verify exact PyTorch 2.14.1 parity & state_dict round-trip
        let _ = opt.step(|| eval_quad(&x))?;
        assert_close(
            "lbfgs fixed step1 pytorch 2.14.1 golden",
            &x.to_f64_vec()?,
            &[1.8190656428414118, -0.9802917454401521],
            1e-12,
        );
        let sd = opt.state_dict();

        let x2 = Tensor::from_f64(&x.to_f64_vec()?, &[2], Device::Cpu)?;
        let mut opt2 = LBFGS::new(vec![x2.clone()], LbfgsConfig::default())?;
        opt2.load_state_dict(&sd)?;

        for _ in 0..4 {
            let _ = opt.step(|| eval_quad(&x))?;
            let _ = opt2.step(|| eval_quad(&x2))?;
        }
        assert_close("lbfgs quad opt", &x.to_f64_vec()?, &[2.0, -1.0], 1e-5);
        assert_close("lbfgs resume", &x2.to_f64_vec()?, &x.to_f64_vec()?, 1e-12);
        Ok(())
    }

    #[test]
    fn averaged_model_swa_and_ema_exact_pytorch_parity() -> FireResult<()> {
        let p = Tensor::from_f64(&[10.0, 20.0], &[2], Device::Cpu)?;

        // SWA: first call copies current params, then computes exact running mean
        let mut swa = AveragedModel::swa(std::slice::from_ref(&p))?;
        assert_eq!(swa.n_averaged(), 0);

        let snapshots = [[1.0, 2.0], [3.0, 4.0], [5.0, 12.0]];
        for (i, snap) in snapshots.iter().enumerate() {
            p.copy_(&Tensor::from_f64(snap, &[2], Device::Cpu)?)?;
            swa.update_parameters(std::slice::from_ref(&p))?;
            assert_eq!(swa.n_averaged(), i + 1);
        }
        // Mean of [1, 3, 5] = 3.0; mean of [2, 4, 12] = 6.0
        assert_close(
            "swa mean",
            &swa.averaged_parameters()[0].to_f64_vec()?,
            &[3.0, 6.0],
            1e-12,
        );

        // EMA: first call copies [1, 2], second computes 0.9 * [1, 2] + 0.1 * [3, 4] = [1.2, 2.2]
        let p_ema = Tensor::from_f64(&[99.0, 99.0], &[2], Device::Cpu)?;
        let mut ema = EmaAverager::new(std::slice::from_ref(&p_ema), AvgMode::Ema { decay: 0.9 })?;
        p_ema.copy_(&Tensor::from_f64(&[1.0, 2.0], &[2], Device::Cpu)?)?;
        ema.update_parameters(std::slice::from_ref(&p_ema))?;
        assert_close(
            "ema first copy",
            &ema.averaged_parameters()[0].to_f64_vec()?,
            &[1.0, 2.0],
            1e-12,
        );

        p_ema.copy_(&Tensor::from_f64(&[3.0, 4.0], &[2], Device::Cpu)?)?;
        ema.update_parameters(std::slice::from_ref(&p_ema))?;
        assert_close(
            "ema second blend",
            &ema.averaged_parameters()[0].to_f64_vec()?,
            &[1.2, 2.2],
            1e-12,
        );

        // State dict round-trip & copy_to
        let sd = ema.state_dict();
        let target = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?;
        let mut ema2 = EmaAverager::ema(std::slice::from_ref(&target), 0.5)?;
        ema2.load_state_dict(&sd)?;
        assert_eq!(ema2.n_averaged(), 2);
        assert_eq!(ema2.mode(), AvgMode::Ema { decay: 0.9 });
        ema2.copy_to(std::slice::from_ref(&target))?;
        assert_close("ema copy_to", &target.to_f64_vec()?, &[1.2, 2.2], 1e-12);
        Ok(())
    }

    #[test]
    fn averaged_model_live_igpu_device_resident() -> FireResult<()> {
        if Tensor::zeros(&[1], DType::F32, Device::Igpu).is_err() {
            return Ok(());
        }
        let p = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Igpu)?;
        let mut ema = EmaAverager::ema(std::slice::from_ref(&p), 0.8)?;
        ema.update_parameters(std::slice::from_ref(&p))?;
        p.copy_(&Tensor::from_f32(
            &[6.0, 7.0, 8.0, 9.0],
            &[2, 2],
            Device::Igpu,
        )?)?;
        ema.update_parameters(std::slice::from_ref(&p))?;

        let avg = &ema.averaged_parameters()[0];
        assert_eq!(avg.device(), Device::Igpu);
        // 0.8 * [1, 2, 3, 4] + 0.2 * [6, 7, 8, 9] = [2, 3, 4, 5]
        assert_close("ema igpu", &avg.to_f64_vec()?, &[2.0, 3.0, 4.0, 5.0], 1e-5);

        // Live iGPU LBFGS quadratic minimization: f(x) = 0.5 * ||x - [2, -1]||^2
        let x_gpu = Tensor::from_f32(&[0.0, 0.0], &[2], Device::Igpu)?.with_requires_grad(true);
        let target_gpu = Tensor::from_f32(&[2.0, -1.0], &[2], Device::Igpu)?;
        let half = Tensor::from_f32(&[0.5], &[1], Device::Igpu)?;
        let mut lbfgs_gpu = LBFGS::new(
            vec![x_gpu.clone()],
            LbfgsConfig {
                lr: 1.0,
                max_iter: 15,
                line_search_fn: Some(LineSearchFn::StrongWolfe),
                ..Default::default()
            },
        )?;
        let _ = lbfgs_gpu.step(|| -> FireResult<Tensor> {
            x_gpu.zero_grad();
            let diff = x_gpu.sub(&target_gpu)?;
            let loss = diff.square()?.mul(&half)?.sum_dims(&[], false)?;
            loss.backward()?;
            Ok(loss)
        })?;
        assert_eq!(x_gpu.device(), Device::Igpu);
        assert_close("lbfgs igpu", &x_gpu.to_f64_vec()?, &[2.0, -1.0], 1e-4);
        Ok(())
    }

    #[test]
    fn lbfgs_state_dict_roundtrip_onto_meta_device() -> FireResult<()> {
        let x = Tensor::from_f64(&[0.0, 0.0], &[2], Device::Cpu)?.with_requires_grad(true);
        let mut opt = LBFGS::new(
            vec![x.clone()],
            LbfgsConfig {
                lr: 0.5,
                max_iter: 5,
                max_eval: Some(10),
                tolerance_grad: 1e-9,
                tolerance_change: 1e-12,
                history_size: 10,
                line_search_fn: None,
            },
        )?;
        let _ = opt.step(|| -> FireResult<f64> {
            let v = x.to_f64_vec()?;
            let loss = 0.5 * (2.0 * v[0] * v[0] + 6.0 * v[1] * v[1]) - (4.0 * v[0] - 6.0 * v[1]);
            x.set_grad(Some(Tensor::from_f64(
                &[2.0 * v[0] - 4.0, 6.0 * v[1] + 6.0],
                &[2],
                Device::Cpu,
            )?));
            Ok(loss)
        })?;
        let sd = opt.state_dict();
        let expected_hist = sd
            .scalars
            .get("history_len")
            .copied()
            .expect("history_len")
            .round() as usize;
        assert!(
            expected_hist > 0,
            "expected non-empty L-BFGS curvature history"
        );

        // Load full checkpoint onto a zero-byte Device::Meta parameter optimizer.
        let meta_x = Tensor::empty(&[2], DType::F64, Device::Meta)?;
        let mut meta_opt = LBFGS::new(vec![meta_x], LbfgsConfig::default())?;
        meta_opt.load_state_dict(&sd)?;
        assert_eq!(meta_opt.state_bytes(), 0);
        assert_eq!(meta_opt.func_evals(), opt.func_evals());
        assert_eq!(meta_opt.n_iter(), opt.n_iter());

        let meta_sd = meta_opt.state_dict();
        assert_eq!(
            meta_sd.scalars.get("history_len").copied(),
            sd.scalars.get("history_len").copied()
        );
        for (k, t) in &meta_sd.tensors {
            assert_eq!(t.device(), Device::Meta, "buffer {k} must stay on Meta");
            assert_eq!(t.dims(), &[2], "buffer {k} shape mismatch");
            assert_eq!(t.dtype(), DType::F64, "buffer {k} dtype mismatch");
        }

        // Validation must still catch shape mismatch and missing history keys on Meta.
        let wrong_meta = Tensor::empty(&[3], DType::F64, Device::Meta)?;
        let mut wrong_opt = LBFGS::new(vec![wrong_meta], LbfgsConfig::default())?;
        assert!(wrong_opt.load_state_dict(&sd).is_err());

        let mut incomplete_sd = sd.clone();
        incomplete_sd.tensors.remove("old_dir.0");
        assert!(meta_opt.load_state_dict(&incomplete_sd).is_err());
        Ok(())
    }
}
