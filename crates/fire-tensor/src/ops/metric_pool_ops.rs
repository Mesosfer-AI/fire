//! Differentiable tensor ops for metric/ranking/NLL losses, 1D/3D pooling, `max_unpool2d`,
//! `batch_norm3d`, `instance_norm3d`, `local_response_norm`, `channel_shuffle`, and `bilinear`.

pub mod metric_nll_losses;
pub mod norm3d_shuffle_bilinear;
pub mod pool_1d_3d_unpool;

pub use metric_nll_losses::*;
pub use pool_1d_3d_unpool::*;

#[cfg(test)]
mod tests_losses_pool;
#[cfg(test)]
mod tests_norm_bilinear;
