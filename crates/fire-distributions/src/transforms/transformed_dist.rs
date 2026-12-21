//! Blanket [`Distribution`] impls for `Box<D>` / `Arc<D>` and [`TransformedDistribution`].

use std::sync::Arc;

use fire_tensor::{no_grad, Tensor};
use fire_types::{FireError, FireResult, Generator};

use super::constraints_basic::{sum_rightmost, Transform};
use super::stick_cholesky_compose::AnyTransform;
use crate::continuous::Distribution;
use crate::kl::AnyDistribution;

impl<D: Distribution + ?Sized> Distribution for Box<D> {
    fn batch_shape(&self) -> &[usize] {
        (**self).batch_shape()
    }
    fn event_shape(&self) -> &[usize] {
        (**self).event_shape()
    }
    fn mean(&self) -> FireResult<Tensor> {
        (**self).mean()
    }
    fn variance(&self) -> FireResult<Tensor> {
        (**self).variance()
    }
    fn stddev(&self) -> FireResult<Tensor> {
        (**self).stddev()
    }
    fn entropy(&self) -> FireResult<Tensor> {
        (**self).entropy()
    }
    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        (**self).log_prob(value)
    }
    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).sample(sample_shape, rng)
    }
    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).rsample(sample_shape, rng)
    }
    fn has_rsample(&self) -> bool {
        (**self).has_rsample()
    }
}

impl<D: Distribution + ?Sized> Distribution for Arc<D> {
    fn batch_shape(&self) -> &[usize] {
        (**self).batch_shape()
    }
    fn event_shape(&self) -> &[usize] {
        (**self).event_shape()
    }
    fn mean(&self) -> FireResult<Tensor> {
        (**self).mean()
    }
    fn variance(&self) -> FireResult<Tensor> {
        (**self).variance()
    }
    fn stddev(&self) -> FireResult<Tensor> {
        (**self).stddev()
    }
    fn entropy(&self) -> FireResult<Tensor> {
        (**self).entropy()
    }
    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        (**self).log_prob(value)
    }
    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).sample(sample_shape, rng)
    }
    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        (**self).rsample(sample_shape, rng)
    }
    fn has_rsample(&self) -> bool {
        (**self).has_rsample()
    }
}

/// Distribution formed by pushing a base distribution through an ordered chain of [`AnyTransform`]s,
/// matching `torch.distributions.TransformedDistribution`.
///
/// Defaults to `B = AnyDistribution`, while also accepting any concrete `B: Distribution`
/// (including `Normal`, `Box<dyn Distribution>`, or nested `TransformedDistribution`).
#[derive(Debug, Clone)]
pub struct TransformedDistribution<B = AnyDistribution> {
    base_dist: B,
    transforms: Vec<AnyTransform>,
    batch_shape: Vec<usize>,
    event_shape: Vec<usize>,
    expanded_base_batch: Vec<usize>,
}

impl<B: Distribution> TransformedDistribution<B> {
    /// Constructs a `TransformedDistribution` over `base_dist` and `transforms`, inferring
    /// `batch_shape`, `event_shape`, and any expanded base batch dimensions introduced by
    /// transform parameters or reinterpreted event dimensions.
    pub fn new(base_dist: B, transforms: Vec<AnyTransform>) -> FireResult<Self> {
        let base_batch = base_dist.batch_shape();
        let base_event = base_dist.event_shape();
        let base_event_dim = base_event.len();

        let mut transform_domain_dim = 0usize;
        for part in transforms.iter().rev() {
            transform_domain_dim = part.domain_event_dim()
                + transform_domain_dim.saturating_sub(part.codomain_event_dim());
        }
        let mut transform_codomain_dim = 0usize;
        for part in &transforms {
            transform_codomain_dim = part.codomain_event_dim()
                + transform_codomain_dim.saturating_sub(part.domain_event_dim());
        }

        let mut base_shape = Vec::with_capacity(base_batch.len() + base_event_dim);
        base_shape.extend_from_slice(base_batch);
        base_shape.extend_from_slice(base_event);

        if base_shape.len() < transform_domain_dim {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: base_dist shape {base_shape:?} has fewer dims than required transform domain_event_dim {transform_domain_dim}"
            )));
        }

        let mut forward_shape = base_shape;
        for t in &transforms {
            forward_shape = t.forward_shape(&forward_shape)?;
        }
        let mut expanded_base_shape = forward_shape.clone();
        for t in transforms.iter().rev() {
            expanded_base_shape = t.inverse_shape(&expanded_base_shape)?;
        }

        if expanded_base_shape.len() < base_event_dim
            || &expanded_base_shape[expanded_base_shape.len() - base_event_dim..] != base_event
        {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: transforms cannot broadcast base_dist event_shape {base_event:?} (got expanded base shape {expanded_base_shape:?})"
            )));
        }
        let expanded_base_batch =
            expanded_base_shape[..expanded_base_shape.len() - base_event_dim].to_vec();
        if expanded_base_batch.len() < base_batch.len() {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: expanded base batch shape {expanded_base_batch:?} has fewer dims than base_dist batch_shape {base_batch:?}"
            )));
        }
        let extra_prefix = expanded_base_batch.len() - base_batch.len();
        for (i, &b_dim) in base_batch.iter().enumerate() {
            let t_dim = expanded_base_batch[extra_prefix + i];
            if b_dim != t_dim && b_dim != 1 {
                return Err(FireError::ShapeMismatch(format!(
                    "TransformedDistribution::new: cannot expand base_dist batch_shape {base_batch:?} to {expanded_base_batch:?}"
                )));
            }
        }

        let coupled_base_ev =
            (base_event_dim + transform_codomain_dim).saturating_sub(transform_domain_dim);
        let event_dim = transform_codomain_dim.max(coupled_base_ev);
        if forward_shape.len() < event_dim {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::new: forward_shape {forward_shape:?} has fewer dims than event_dim {event_dim}"
            )));
        }
        let cut = forward_shape.len() - event_dim;
        let batch_shape = forward_shape[..cut].to_vec();
        let event_shape = forward_shape[cut..].to_vec();

        Ok(Self {
            base_dist,
            transforms,
            batch_shape,
            event_shape,
            expanded_base_batch,
        })
    }

    /// Reference to the underlying base distribution.
    #[inline]
    pub fn base_dist(&self) -> &B {
        &self.base_dist
    }

    /// Slice of transforms applied sequentially to samples from [`Self::base_dist`].
    #[inline]
    pub fn transforms(&self) -> &[AnyTransform] {
        &self.transforms
    }

    /// Draws from `base_dist` with independent samples across every batch axis expanded by
    /// transform parameters (both leading prefix dims and size-1 broadcast axes), producing a
    /// tensor of shape `[...sample_shape, ...expanded_base_batch, ...base_event_shape]`.
    fn sample_base(
        &self,
        sample_shape: &[usize],
        rng: &mut Generator,
        reparameterized: bool,
    ) -> FireResult<Tensor> {
        let base_batch = self.base_dist.batch_shape();
        let base_event = self.base_dist.event_shape();
        let s_rank = sample_shape.len();
        let b_rank = base_batch.len();
        let target_b_rank = self.expanded_base_batch.len();
        let extra_prefix = target_b_rank.saturating_sub(b_rank);

        let mut is_expanded = Vec::with_capacity(b_rank);
        let mut expanded_indices = Vec::new();
        let mut expanded_sizes = Vec::new();
        for (i, &b_dim) in base_batch.iter().enumerate() {
            let t_dim = self.expanded_base_batch[extra_prefix + i];
            if b_dim == 1 && t_dim != 1 {
                is_expanded.push(true);
                expanded_indices.push(i);
                expanded_sizes.push(t_dim);
            } else {
                is_expanded.push(false);
            }
        }

        let m = expanded_indices.len();
        let mut draw_shape = Vec::with_capacity(s_rank + extra_prefix + m);
        draw_shape.extend_from_slice(sample_shape);
        if extra_prefix > 0 {
            draw_shape.extend_from_slice(&self.expanded_base_batch[..extra_prefix]);
        }
        draw_shape.extend_from_slice(&expanded_sizes);

        let mut x = if reparameterized {
            self.base_dist.rsample(&draw_shape, rng)?
        } else {
            self.base_dist.sample(&draw_shape, rng)?
        };

        if m == 0 {
            return Ok(x);
        }

        // Drop the `m` singleton axes from `base_batch` (highest index first so earlier indices
        // remain valid), then permute the `m` independent draw axes into their target slots.
        for &i in expanded_indices.iter().rev() {
            let axis = (s_rank + extra_prefix + m + i) as isize;
            x = x.squeeze_dim(axis)?;
        }

        let e_rank = base_event.len();
        let final_rank = s_rank + target_b_rank + e_rank;
        let mut perm = Vec::with_capacity(final_rank);
        perm.extend(0..(s_rank + extra_prefix));
        let mut exp_pos = s_rank + extra_prefix;
        let mut kept_pos = s_rank + extra_prefix + m;
        for &expanded in &is_expanded {
            if expanded {
                perm.push(exp_pos);
                exp_pos += 1;
            } else {
                perm.push(kept_pos);
                kept_pos += 1;
            }
        }
        perm.extend((s_rank + target_b_rank)..final_rank);

        if perm.iter().enumerate().any(|(dst, &src)| dst != src) {
            x = x.permute(&perm)?;
        }
        Ok(x)
    }
}

impl<B: Distribution> Distribution for TransformedDistribution<B> {
    #[inline]
    fn batch_shape(&self) -> &[usize] {
        &self.batch_shape
    }

    #[inline]
    fn event_shape(&self) -> &[usize] {
        &self.event_shape
    }

    fn mean(&self) -> FireResult<Tensor> {
        if self.transforms.is_empty() {
            self.base_dist.mean()
        } else {
            Err(FireError::InvalidArgument(
                "TransformedDistribution::mean is not analytically defined in general".into(),
            ))
        }
    }

    fn variance(&self) -> FireResult<Tensor> {
        if self.transforms.is_empty() {
            self.base_dist.variance()
        } else {
            Err(FireError::InvalidArgument(
                "TransformedDistribution::variance is not analytically defined in general".into(),
            ))
        }
    }

    fn entropy(&self) -> FireResult<Tensor> {
        if self.transforms.is_empty() {
            self.base_dist.entropy()
        } else {
            Err(FireError::InvalidArgument(
                "TransformedDistribution::entropy is not analytically defined in general".into(),
            ))
        }
    }

    fn log_prob(&self, value: &Tensor) -> FireResult<Tensor> {
        let ev_rank = self.event_shape.len();
        if value.rank() < ev_rank
            || &value.dims()[value.rank() - ev_rank..] != self.event_shape.as_slice()
        {
            return Err(FireError::ShapeMismatch(format!(
                "TransformedDistribution::log_prob: expected trailing event_shape {:?}, got {}",
                self.event_shape,
                value.shape()
            )));
        }

        let mut x = value.clone();
        let mut event_dim = ev_rank;
        let mut ladj_total: Option<Tensor> = None;

        for t in self.transforms.iter().rev() {
            let y_k = x;
            let x_k = t.inv(&y_k)?;
            let ladj = t.log_abs_det_jacobian(&x_k, &y_k)?;
            let extra = event_dim.saturating_sub(t.codomain_event_dim());
            let ladj_summed = sum_rightmost(&ladj, extra)?;
            ladj_total = match ladj_total {
                Some(acc) => Some(acc.add(&ladj_summed)?),
                None => Some(ladj_summed),
            };
            event_dim = (event_dim + t.domain_event_dim()).saturating_sub(t.codomain_event_dim());
            x = x_k;
        }

        let base_lp = self.base_dist.log_prob(&x)?;
        let extra_base = event_dim.saturating_sub(self.base_dist.event_shape().len());
        let base_lp_summed = sum_rightmost(&base_lp, extra_base)?;

        match ladj_total {
            Some(ld) => base_lp_summed.sub(&ld),
            None => Ok(base_lp_summed),
        }
    }

    fn sample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        no_grad(|| {
            let mut x = self.sample_base(sample_shape, rng, false)?;
            for t in &self.transforms {
                x = t.call(&x)?;
            }
            Ok(x)
        })
    }

    fn rsample(&self, sample_shape: &[usize], rng: &mut Generator) -> FireResult<Tensor> {
        let mut x = self.sample_base(sample_shape, rng, true)?;
        for t in &self.transforms {
            x = t.call(&x)?;
        }
        Ok(x)
    }

    #[inline]
    fn has_rsample(&self) -> bool {
        self.base_dist.has_rsample()
    }
}
