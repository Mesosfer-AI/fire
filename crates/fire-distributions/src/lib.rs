#![forbid(unsafe_code)]
//! PyTorch-compatible probability distributions, reparameterized sampling, and analytical KL divergences.

pub mod continuous;
pub mod discrete_mv;
pub mod extended;
pub mod extended_tails;
pub mod kl;
pub mod special;
pub mod transforms;
pub mod transforms_tails;

pub use continuous::{Beta, Distribution, Exponential, Gamma, Gumbel, Laplace, Normal, Uniform};
pub use discrete_mv::{
    gumbel_softmax, gumbel_softmax_with_noise, Bernoulli, Categorical, Dirichlet,
    MultivariateNormal,
};
pub use extended::*;
pub use extended_tails::*;
pub use kl::{
    kl_bernoulli_bernoulli, kl_beta_beta, kl_categorical_categorical, kl_dirichlet_dirichlet,
    kl_divergence, kl_exponential_exponential, kl_gamma_gamma, kl_gumbel_gumbel,
    kl_laplace_laplace, kl_multivariate_normal_multivariate_normal, kl_normal_normal,
    kl_uniform_uniform, AnyDistribution,
};
pub use special::{
    betaln_f64, betaln_tensor, digamma_f64, digamma_tensor, erfinv_f64, erfinv_tensor, lgamma_f64,
    lgamma_tensor, ndtri_f64, ndtri_tensor, softplus_tensor, trigamma_f64, trigamma_tensor,
    EULER_GAMMA,
};
pub use transforms::{
    biject_to, transform_to, AbsTransform, AffineTransform, AnyTransform, ComposeTransform,
    Constraint, ExpTransform, IdentityTransform, LowerCholeskyTransform, PowerTransform,
    ReshapeTransform, SigmoidTransform, SoftplusTransform, StickBreakingTransform, TanhTransform,
    Transform, TransformedDistribution,
};
pub use transforms_tails::*;
