//! Quasi-Newton `LBFGS` optimizer (two-loop Hessian recursion + cubic-interpolated Strong Wolfe
//! line search) matching `torch.optim.LBFGS` and `AveragedModel` / `EmaAverager` (SWA & EMA)
//! matching `torch.optim.swa_utils.AveragedModel`.

pub mod lbfgs;
pub mod swa_ema;

pub use lbfgs::*;
pub use swa_ema::*;

#[cfg(test)]
mod tests;
