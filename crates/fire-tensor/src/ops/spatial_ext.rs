//! Differentiable extended spatial vision and embedding operations:
//! - 3D convolution (`conv3d`) and 1D/2D/3D transposed convolutions (`conv_transpose1d/2d/3d`)
//! - Adaptive 2D pooling (`adaptive_avg_pool2d`, `adaptive_max_pool2d`)
//! - Multi-mode spatial interpolation (`interpolate`: `Nearest`, `Linear`, `Bilinear`, `Bicubic`, `Trilinear`)
//! - Sliding-block extraction/accumulation (`unfold_im2col`, `fold_col2im`)
//! - Sub-pixel rearrangement (`pixel_shuffle`, `pixel_unshuffle`)
//! - Normalization (`batch_norm1d`, `instance_norm`)
//! - Bagged embeddings (`embedding_bag`: `Sum`, `Mean`, `Max` with `per_sample_weights` & `padding_idx`)

pub mod conv3d_transpose;
pub mod norm_embedding_bag;
pub mod pool_interp_fold_shuffle;

pub use conv3d_transpose::*;
pub use norm_embedding_bag::*;
pub use pool_interp_fold_shuffle::*;

#[cfg(test)]
mod tests_conv_pool;
#[cfg(test)]
mod tests_norm_embed;
