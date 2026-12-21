//! Version-bumping in-place storage mutations (`add_scaled_`, `copy_from_f32_`,
//! `fill_`, `zero_`, `copy_`, `uniform_`, `normal_`, `scatter_*_`, `index_*_`,
//! `adv_index_put_`, `lerp_*_`, and fused CUDA optimizer steps).

mod fill_copy_rng_scatter;
mod optim_cuda_step;

#[cfg(test)]
mod tests;
