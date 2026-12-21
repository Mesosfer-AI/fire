//! Vision, metric/NLL loss, 1D/3D pooling/unpooling, 3D normalization,
//! channel/self-normalizing dropout, and structural `Module` layers matching PyTorch 2.14.1.
//!
//! Includes 28 `nn` modules:
//! - Metric & NLL losses: [`CosineSimilarity`], [`PairwiseDistance`], [`TripletMarginLoss`],
//!   [`MarginRankingLoss`], [`HingeEmbeddingLoss`], [`PoissonNLLLoss`], [`GaussianNLLLoss`].
//! - 1D/3D pooling & unpooling: [`MaxPool1d`], [`AvgPool1d`], [`AdaptiveAvgPool1d`],
//!   [`AdaptiveMaxPool1d`], [`MaxPool3d`], [`AvgPool3d`], [`AdaptiveAvgPool3d`],
//!   [`AdaptiveMaxPool3d`], [`MaxUnpool2d`].
//! - 3D norms & vision structural: [`BatchNorm3d`], [`InstanceNorm3d`], [`LocalResponseNorm`],
//!   [`ChannelShuffle`].
//! - Channel & self-normalizing dropouts: [`Dropout1d`], [`Dropout2d`], [`Dropout3d`],
//!   [`AlphaDropout`].
//! - Structural modules: [`Bilinear`], [`Flatten`], [`Unflatten`], [`Identity`].

pub mod channel_dropouts;
pub mod metric_nll_losses;
pub mod norm3d_structural;
pub mod pool_1d_3d;

#[cfg(test)]
mod tests;

pub use fire_backend::LossReduction;

pub use channel_dropouts::*;
pub use metric_nll_losses::*;
pub use norm3d_structural::*;
pub use pool_1d_3d::*;
