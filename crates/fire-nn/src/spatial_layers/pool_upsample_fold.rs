//! 2D adaptive pooling (`AdaptiveAvgPool2d`, `AdaptiveMaxPool2d`), spatial interpolation
//! (`Upsample`, `UpsampleMode`), pixel rearrangement (`PixelShuffle`, `PixelUnshuffle`),
//! and im2col/col2im (`Unfold`, `Fold`) modules.

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};

use super::{cast_dtype, conv_out_size, validate_float_tensor};
use crate::module::Module;

#[inline]
fn adaptive_window(idx: usize, out_size: usize, in_size: usize) -> (usize, usize) {
    let start = (idx * in_size) / out_size;
    let end = ((idx + 1) * in_size).div_ceil(out_size);
    (start, end)
}

/// 2D adaptive average pooling matching `torch.nn.AdaptiveAvgPool2d(output_size)`.
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool2d {
    pub output_size: [Option<usize>; 2],
    training: bool,
}

impl AdaptiveAvgPool2d {
    /// Creates an `AdaptiveAvgPool2d` module targeting `[out_h, out_w]`.
    pub fn new(output_size: [usize; 2]) -> FireResult<Self> {
        if output_size[0] == 0 || output_size[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveAvgPool2d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size: [Some(output_size[0]), Some(output_size[1])],
            training: true,
        })
    }

    /// Creates an `AdaptiveAvgPool2d` allowing `None` to preserve the input dimension.
    pub fn new_opt(output_size: [Option<usize>; 2]) -> FireResult<Self> {
        if matches!(output_size[0], Some(0)) || matches!(output_size[1], Some(0)) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveAvgPool2d output_size entries must be > 0 when Some, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Pools 3D `[C, H, W]` or 4D `[N, C, H, W]` input to `[..., out_h, out_w]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AdaptiveAvgPool2d", x)?;
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveAvgPool2d expects 3D or 4D input, got {}",
                x.shape()
            )));
        }
        let h_dim = x.rank() - 2;
        let w_dim = x.rank() - 1;
        let in_h = x.dims()[h_dim];
        let in_w = x.dims()[w_dim];
        if in_h == 0 || in_w == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveAvgPool2d spatial dims must be > 0, got {}",
                x.shape()
            )));
        }
        let out_h = self.output_size[0].unwrap_or(in_h);
        let out_w = self.output_size[1].unwrap_or(in_w);

        if out_h == in_h && out_w == in_w {
            return Ok(x.clone());
        }
        if out_h == 1 && out_w == 1 {
            return x.mean_dims(&[-2, -1], true);
        }

        let h_pooled = if out_h == in_h {
            x.clone()
        } else {
            let mut slices = Vec::with_capacity(out_h);
            for oh in 0..out_h {
                let (s, e) = adaptive_window(oh, out_h, in_h);
                slices.push(
                    x.narrow(h_dim as isize, s, e - s)?
                        .mean_dim(h_dim as isize, true)?,
                );
            }
            let refs: Vec<&Tensor> = slices.iter().collect();
            Tensor::cat(&refs, h_dim as isize)?
        };

        if out_w == in_w {
            return Ok(h_pooled);
        }
        let mut w_slices = Vec::with_capacity(out_w);
        for ow in 0..out_w {
            let (s, e) = adaptive_window(ow, out_w, in_w);
            w_slices.push(
                h_pooled
                    .narrow(w_dim as isize, s, e - s)?
                    .mean_dim(w_dim as isize, true)?,
            );
        }
        let refs: Vec<&Tensor> = w_slices.iter().collect();
        Tensor::cat(&refs, w_dim as isize)
    }
}

impl Module for AdaptiveAvgPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveAvgPool2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// 2D adaptive max pooling matching `torch.nn.AdaptiveMaxPool2d(output_size)`.
#[derive(Debug, Clone)]
pub struct AdaptiveMaxPool2d {
    pub output_size: [Option<usize>; 2],
    training: bool,
}

impl AdaptiveMaxPool2d {
    /// Creates an `AdaptiveMaxPool2d` module targeting `[out_h, out_w]`.
    pub fn new(output_size: [usize; 2]) -> FireResult<Self> {
        if output_size[0] == 0 || output_size[1] == 0 {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveMaxPool2d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size: [Some(output_size[0]), Some(output_size[1])],
            training: true,
        })
    }

    /// Creates an `AdaptiveMaxPool2d` allowing `None` to preserve the input dimension.
    pub fn new_opt(output_size: [Option<usize>; 2]) -> FireResult<Self> {
        if matches!(output_size[0], Some(0)) || matches!(output_size[1], Some(0)) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveMaxPool2d output_size entries must be > 0 when Some, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Pools 3D `[C, H, W]` or 4D `[N, C, H, W]` input using W-then-H reduction for exact
    /// PyTorch row-major tie-breaking in backward.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("AdaptiveMaxPool2d", x)?;
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveMaxPool2d expects 3D or 4D input, got {}",
                x.shape()
            )));
        }
        let h_dim = x.rank() - 2;
        let w_dim = x.rank() - 1;
        let in_h = x.dims()[h_dim];
        let in_w = x.dims()[w_dim];
        if in_h == 0 || in_w == 0 {
            return Err(FireError::ShapeMismatch(format!(
                "AdaptiveMaxPool2d spatial dims must be > 0, got {}",
                x.shape()
            )));
        }
        let out_h = self.output_size[0].unwrap_or(in_h);
        let out_w = self.output_size[1].unwrap_or(in_w);

        if out_h == in_h && out_w == in_w {
            return Ok(x.clone());
        }

        // Pool W first, then H so row-major first maximum wins ties identically to PyTorch.
        let w_pooled = if out_w == in_w {
            x.clone()
        } else {
            let mut slices = Vec::with_capacity(out_w);
            for ow in 0..out_w {
                let (s, e) = adaptive_window(ow, out_w, in_w);
                slices.push(
                    x.narrow(w_dim as isize, s, e - s)?
                        .max_dim(w_dim as isize, true)?,
                );
            }
            let refs: Vec<&Tensor> = slices.iter().collect();
            Tensor::cat(&refs, w_dim as isize)?
        };

        if out_h == in_h {
            return Ok(w_pooled);
        }
        let mut h_slices = Vec::with_capacity(out_h);
        for oh in 0..out_h {
            let (s, e) = adaptive_window(oh, out_h, in_h);
            h_slices.push(
                w_pooled
                    .narrow(h_dim as isize, s, e - s)?
                    .max_dim(h_dim as isize, true)?,
            );
        }
        let refs: Vec<&Tensor> = h_slices.iter().collect();
        Tensor::cat(&refs, h_dim as isize)
    }
}

impl Module for AdaptiveMaxPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveMaxPool2d::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Interpolation mode supported by [`Upsample`], matching `torch.nn.Upsample`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpsampleMode {
    Nearest,
    Linear,
    Bilinear,
    Bicubic,
    Trilinear,
}

fn interp_1d_nearest(
    x: &Tensor,
    dim: usize,
    out_len: usize,
    scale_factor: Option<f32>,
) -> FireResult<Tensor> {
    let in_len = x.dims()[dim];
    let scale = match scale_factor {
        Some(sf) => 1.0 / f64::from(sf),
        None => (in_len as f64) / (out_len as f64),
    };
    let mut idxs = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let src = ((o as f64) * scale).floor().clamp(0.0, (in_len - 1) as f64) as i32;
        idxs.push(src);
    }
    let idx_t = Tensor::from_i32(&idxs, &[out_len], x.device())?;
    x.index_select(dim as isize, &idx_t)
}

fn interp_1d_linear(
    x: &Tensor,
    dim: usize,
    out_len: usize,
    scale_factor: Option<f32>,
    align_corners: bool,
) -> FireResult<Tensor> {
    let in_len = x.dims()[dim];
    let scale = if align_corners {
        if out_len > 1 {
            ((in_len - 1) as f64) / ((out_len - 1) as f64)
        } else {
            0.0
        }
    } else if let Some(sf) = scale_factor {
        1.0 / f64::from(sf)
    } else {
        (in_len as f64) / (out_len as f64)
    };

    let mut i0s = Vec::with_capacity(out_len);
    let mut i1s = Vec::with_capacity(out_len);
    let mut w0s = Vec::with_capacity(out_len);
    let mut w1s = Vec::with_capacity(out_len);
    for o in 0..out_len {
        let real = if align_corners {
            (o as f64) * scale
        } else {
            (((o as f64) + 0.5) * scale - 0.5).max(0.0)
        };
        let i0 = (real.floor() as usize).min(in_len - 1);
        let i1 = (i0 + 1).min(in_len - 1);
        let t = (real - i0 as f64).clamp(0.0, 1.0);
        i0s.push(i0 as i32);
        i1s.push(i1 as i32);
        w0s.push(1.0 - t);
        w1s.push(t);
    }

    let mut w_shape = vec![1usize; x.rank()];
    w_shape[dim] = out_len;
    let i0_t = Tensor::from_i32(&i0s, &[out_len], x.device())?;
    let i1_t = Tensor::from_i32(&i1s, &[out_len], x.device())?;
    let w0_t = cast_dtype(&Tensor::from_f64(&w0s, &w_shape, x.device())?, x.dtype())?;
    let w1_t = cast_dtype(&Tensor::from_f64(&w1s, &w_shape, x.device())?, x.dtype())?;

    let x0 = x.index_select(dim as isize, &i0_t)?;
    let x1 = x.index_select(dim as isize, &i1_t)?;
    x0.mul(&w0_t)?.add(&x1.mul(&w1_t)?)
}

fn interp_1d_bicubic(
    x: &Tensor,
    dim: usize,
    out_len: usize,
    scale_factor: Option<f32>,
    align_corners: bool,
) -> FireResult<Tensor> {
    const A: f64 = -0.75;
    let in_len = x.dims()[dim];
    let scale = if align_corners {
        if out_len > 1 {
            ((in_len - 1) as f64) / ((out_len - 1) as f64)
        } else {
            0.0
        }
    } else if let Some(sf) = scale_factor {
        1.0 / f64::from(sf)
    } else {
        (in_len as f64) / (out_len as f64)
    };

    let mut idxs: [Vec<i32>; 4] = [
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
    ];
    let mut ws: [Vec<f64>; 4] = [
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
        Vec::with_capacity(out_len),
    ];

    let max_idx = (in_len - 1) as isize;
    for o in 0..out_len {
        let real = if align_corners {
            (o as f64) * scale
        } else {
            ((o as f64) + 0.5) * scale - 0.5
        };
        let in_x = real.floor() as isize;
        let t = real - (in_x as f64);

        let s0 = t + 1.0;
        let c0 = ((A * s0 - 5.0 * A) * s0 + 8.0 * A) * s0 - 4.0 * A;
        let c1 = ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0;
        let t1 = 1.0 - t;
        let c2 = ((A + 2.0) * t1 - (A + 3.0)) * t1 * t1 + 1.0;
        let c3 = 1.0 - c0 - c1 - c2;

        let coeffs = [c0, c1, c2, c3];
        let offsets = [-1isize, 0, 1, 2];
        for k in 0..4 {
            idxs[k].push((in_x + offsets[k]).clamp(0, max_idx) as i32);
            ws[k].push(coeffs[k]);
        }
    }

    let mut w_shape = vec![1usize; x.rank()];
    w_shape[dim] = out_len;
    let mut acc: Option<Tensor> = None;
    for k in 0..4 {
        let idx_t = Tensor::from_i32(&idxs[k], &[out_len], x.device())?;
        let w_t = cast_dtype(&Tensor::from_f64(&ws[k], &w_shape, x.device())?, x.dtype())?;
        let term = x.index_select(dim as isize, &idx_t)?.mul(&w_t)?;
        acc = Some(match acc {
            None => term,
            Some(prev) => prev.add(&term)?,
        });
    }
    acc.ok_or_else(|| FireError::BackendError("bicubic produced no terms".into()))
}

/// Spatial upsampling / interpolation module matching `torch.nn.Upsample`.
#[derive(Debug, Clone)]
pub struct Upsample {
    pub size: Option<Vec<usize>>,
    pub scale_factor: Option<Vec<f32>>,
    pub mode: UpsampleMode,
    pub align_corners: Option<bool>,
    training: bool,
}

impl Upsample {
    /// Creates an `Upsample` module specifying either `size` or `scale_factor` (mutually exclusive).
    pub fn new(
        size: Option<Vec<usize>>,
        scale_factor: Option<Vec<f32>>,
        mode: UpsampleMode,
        align_corners: Option<bool>,
    ) -> FireResult<Self> {
        if size.is_some() == scale_factor.is_some() {
            return Err(FireError::InvalidArgument(
                "Upsample requires exactly one of size or scale_factor to be Some".into(),
            ));
        }
        if mode == UpsampleMode::Nearest && align_corners.is_some() {
            return Err(FireError::InvalidArgument(
                "Upsample align_corners option can only be set with linear/bilinear/bicubic/trilinear modes".into(),
            ));
        }
        if let Some(ref sz) = size {
            if sz.is_empty() || sz.contains(&0) {
                return Err(FireError::InvalidArgument(format!(
                    "Upsample size must be non-empty with values > 0, got {sz:?}"
                )));
            }
        }
        if let Some(ref sf) = scale_factor {
            if sf.is_empty() || sf.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(FireError::InvalidArgument(format!(
                    "Upsample scale_factor must be non-empty with finite values > 0, got {sf:?}"
                )));
            }
        }
        Ok(Self {
            size,
            scale_factor,
            mode,
            align_corners,
            training: true,
        })
    }

    /// Interpolates input `x` (`3D` for `Linear`, `4D` for `Bilinear`/`Bicubic`, `5D` for
    /// `Trilinear`, `3D`/`4D`/`5D` for `Nearest`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("Upsample", x)?;
        let expected_spatial = match self.mode {
            UpsampleMode::Linear => Some(1usize),
            UpsampleMode::Bilinear | UpsampleMode::Bicubic => Some(2usize),
            UpsampleMode::Trilinear => Some(3usize),
            UpsampleMode::Nearest => None,
        };
        if x.rank() < 3 || x.rank() > 5 {
            return Err(FireError::ShapeMismatch(format!(
                "Upsample expects 3D, 4D, or 5D input [N, C, ...], got {}",
                x.shape()
            )));
        }
        let n_spatial = x.rank() - 2;
        if let Some(exp) = expected_spatial {
            if n_spatial != exp {
                return Err(FireError::ShapeMismatch(format!(
                    "Upsample mode {:?} expects {}D input, got {}",
                    self.mode,
                    exp + 2,
                    x.shape()
                )));
            }
        }

        let mut out_spatial = Vec::with_capacity(n_spatial);
        let mut sfs = vec![None; n_spatial];
        if let Some(ref sz) = self.size {
            if sz.len() == 1 {
                out_spatial.resize(n_spatial, sz[0]);
            } else if sz.len() == n_spatial {
                out_spatial.extend_from_slice(sz);
            } else {
                return Err(FireError::InvalidArgument(format!(
                    "Upsample size length {} incompatible with {n_spatial} spatial dims",
                    sz.len()
                )));
            }
        } else if let Some(ref sf) = self.scale_factor {
            for i in 0..n_spatial {
                let f = if sf.len() == 1 {
                    sf[0]
                } else if sf.len() == n_spatial {
                    sf[i]
                } else {
                    return Err(FireError::InvalidArgument(format!(
                        "Upsample scale_factor length {} incompatible with {n_spatial} spatial dims",
                        sf.len()
                    )));
                };
                let in_len = x.dims()[2 + i];
                let out_len = ((in_len as f64) * f64::from(f)).floor() as usize;
                if out_len == 0 {
                    return Err(FireError::ShapeMismatch(format!(
                        "Upsample computed output spatial size 0 at axis {i}"
                    )));
                }
                out_spatial.push(out_len);
                sfs[i] = Some(f);
            }
        }

        for i in 0..n_spatial {
            if x.dims()[2 + i] == 0 {
                return Err(FireError::ShapeMismatch(format!(
                    "Upsample input spatial dim {} cannot be 0",
                    2 + i
                )));
            }
        }

        if x.device() == Device::Meta {
            let mut out_dims = vec![x.dims()[0], x.dims()[1]];
            out_dims.extend_from_slice(&out_spatial);
            return Tensor::zeros(&out_dims, x.dtype(), Device::Meta);
        }

        let align = self.align_corners.unwrap_or(false);
        let mut cur = x.clone();
        for i in 0..n_spatial {
            let dim = 2 + i;
            let out_len = out_spatial[i];
            cur = match self.mode {
                UpsampleMode::Nearest => interp_1d_nearest(&cur, dim, out_len, sfs[i])?,
                UpsampleMode::Linear | UpsampleMode::Bilinear | UpsampleMode::Trilinear => {
                    interp_1d_linear(&cur, dim, out_len, sfs[i], align)?
                }
                UpsampleMode::Bicubic => interp_1d_bicubic(&cur, dim, out_len, sfs[i], align)?,
            };
        }
        Ok(cur)
    }
}

impl Module for Upsample {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Upsample::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Rearranges `[..., C * r^2, H, W]` into `[..., C, H * r, W * r]` matching `torch.nn.PixelShuffle`.
#[derive(Debug, Clone)]
pub struct PixelShuffle {
    pub upscale_factor: usize,
    training: bool,
}

impl PixelShuffle {
    /// Creates a `PixelShuffle` layer (`upscale_factor > 0`).
    pub fn new(upscale_factor: usize) -> FireResult<Self> {
        if upscale_factor == 0 {
            return Err(FireError::InvalidArgument(
                "PixelShuffle upscale_factor must be > 0".into(),
            ));
        }
        Ok(Self {
            upscale_factor,
            training: true,
        })
    }

    /// Rearranges depth channels into spatial blocks.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let rank = x.rank();
        if rank < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "PixelShuffle expects rank >= 3 [..., C, H, W], got {}",
                x.shape()
            )));
        }
        let r = self.upscale_factor;
        let r2 = r * r;
        let lead = rank - 3;
        let c = x.dims()[lead];
        let h = x.dims()[lead + 1];
        let w = x.dims()[lead + 2];
        if !c.is_multiple_of(r2) {
            return Err(FireError::ShapeMismatch(format!(
                "PixelShuffle channels ({c}) must be divisible by upscale_factor^2 ({r2})"
            )));
        }
        let c_out = c / r2;
        let mut split_dims = x.dims()[..lead].to_vec();
        split_dims.extend_from_slice(&[c_out, r, r, h, w]);
        let mut perm: Vec<usize> = (0..lead).collect();
        perm.extend_from_slice(&[lead, lead + 3, lead + 1, lead + 4, lead + 2]);
        let mut out_dims = x.dims()[..lead].to_vec();
        out_dims.extend_from_slice(&[c_out, h * r, w * r]);
        x.reshape(&split_dims)?
            .permute(&perm)?
            .contiguous()?
            .reshape(&out_dims)
    }
}

impl Module for PixelShuffle {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        PixelShuffle::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Rearranges `[..., C, H * r, W * r]` into `[..., C * r^2, H, W]` matching `torch.nn.PixelUnshuffle`.
#[derive(Debug, Clone)]
pub struct PixelUnshuffle {
    pub downscale_factor: usize,
    training: bool,
}

impl PixelUnshuffle {
    /// Creates a `PixelUnshuffle` layer (`downscale_factor > 0`).
    pub fn new(downscale_factor: usize) -> FireResult<Self> {
        if downscale_factor == 0 {
            return Err(FireError::InvalidArgument(
                "PixelUnshuffle downscale_factor must be > 0".into(),
            ));
        }
        Ok(Self {
            downscale_factor,
            training: true,
        })
    }

    /// Rearranges spatial blocks into depth channels (exact inverse of [`PixelShuffle`]).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let rank = x.rank();
        if rank < 3 {
            return Err(FireError::ShapeMismatch(format!(
                "PixelUnshuffle expects rank >= 3 [..., C, H, W], got {}",
                x.shape()
            )));
        }
        let r = self.downscale_factor;
        let lead = rank - 3;
        let c = x.dims()[lead];
        let h = x.dims()[lead + 1];
        let w = x.dims()[lead + 2];
        if !h.is_multiple_of(r) || !w.is_multiple_of(r) {
            return Err(FireError::ShapeMismatch(format!(
                "PixelUnshuffle spatial dims ({h}, {w}) must be divisible by downscale_factor ({r})"
            )));
        }
        let h_out = h / r;
        let w_out = w / r;
        let mut split_dims = x.dims()[..lead].to_vec();
        split_dims.extend_from_slice(&[c, h_out, r, w_out, r]);
        let mut perm: Vec<usize> = (0..lead).collect();
        perm.extend_from_slice(&[lead, lead + 2, lead + 4, lead + 1, lead + 3]);
        let mut out_dims = x.dims()[..lead].to_vec();
        out_dims.extend_from_slice(&[c * r * r, h_out, w_out]);
        x.reshape(&split_dims)?
            .permute(&perm)?
            .contiguous()?
            .reshape(&out_dims)
    }
}

impl Module for PixelUnshuffle {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        PixelUnshuffle::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Extracts sliding local blocks (`im2col`) matching `torch.nn.Unfold`.
#[derive(Debug, Clone)]
pub struct Unfold {
    pub kernel_size: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 2],
    pub stride: [usize; 2],
    training: bool,
}

impl Unfold {
    /// Creates an `Unfold` module.
    pub fn new(
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || dilation.contains(&0) || stride.contains(&0) {
            return Err(FireError::InvalidArgument(
                "Unfold kernel_size, dilation, and stride must all be > 0".into(),
            ));
        }
        Ok(Self {
            kernel_size,
            dilation,
            padding,
            stride,
            training: true,
        })
    }

    /// Unfolds `[N, C, H, W]` -> `[N, C * kH * kW, L]` (or 3D `[C, H, W]` -> `[C * kH * kW, L]`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("Unfold", x)?;
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "Unfold expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let (n, c, h, w) = (x4.dims()[0], x4.dims()[1], x4.dims()[2], x4.dims()[3]);
        let (kh, kw) = (self.kernel_size[0], self.kernel_size[1]);
        let h_out = conv_out_size(
            "Unfold",
            h,
            kh,
            self.stride[0],
            self.padding[0],
            self.dilation[0],
        )?;
        let w_out = conv_out_size(
            "Unfold",
            w,
            kw,
            self.stride[1],
            self.padding[1],
            self.dilation[1],
        )?;
        let l = h_out * w_out;

        if x.device() == Device::Meta || n == 0 {
            let out4 = Tensor::zeros(&[n, c * kh * kw, l], x.dtype(), x.device())?;
            return if unbatched {
                out4.squeeze_dim(0)
            } else {
                Ok(out4)
            };
        }

        let x_pad = if self.padding[0] > 0 || self.padding[1] > 0 {
            let ph = self.padding[0] as isize;
            let pw = self.padding[1] as isize;
            x4.pad(&[pw, pw, ph, ph], 0.0)?
        } else {
            x4
        };

        let mut patches = Vec::with_capacity(kh * kw);
        for khi in 0..kh {
            let h_start = khi * self.dilation[0];
            let h_end = h_start + (h_out - 1) * self.stride[0] + 1;
            let x_h = x_pad.slice(
                2,
                Some(h_start as isize),
                Some(h_end as isize),
                self.stride[0],
            )?;
            for kwi in 0..kw {
                let w_start = kwi * self.dilation[1];
                let w_end = w_start + (w_out - 1) * self.stride[1] + 1;
                let patch = x_h
                    .slice(
                        3,
                        Some(w_start as isize),
                        Some(w_end as isize),
                        self.stride[1],
                    )?
                    .contiguous()?
                    .reshape(&[n, c, 1, l])?;
                patches.push(patch);
            }
        }
        let refs: Vec<&Tensor> = patches.iter().collect();
        let out = Tensor::cat(&refs, 2)?.reshape(&[n, c * kh * kw, l])?;
        if unbatched {
            out.squeeze_dim(0)
        } else {
            Ok(out)
        }
    }
}

impl Module for Unfold {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Unfold::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}

/// Combines sliding local blocks (`col2im`, exact adjoint of [`Unfold`]) matching `torch.nn.Fold`.
#[derive(Debug, Clone)]
pub struct Fold {
    pub output_size: [usize; 2],
    pub kernel_size: [usize; 2],
    pub dilation: [usize; 2],
    pub padding: [usize; 2],
    pub stride: [usize; 2],
    training: bool,
}

impl Fold {
    /// Creates a `Fold` module targeting `output_size = [H, W]`.
    pub fn new(
        output_size: [usize; 2],
        kernel_size: [usize; 2],
        dilation: [usize; 2],
        padding: [usize; 2],
        stride: [usize; 2],
    ) -> FireResult<Self> {
        if output_size.contains(&0)
            || kernel_size.contains(&0)
            || dilation.contains(&0)
            || stride.contains(&0)
        {
            return Err(FireError::InvalidArgument(
                "Fold output_size, kernel_size, dilation, and stride must all be > 0".into(),
            ));
        }
        Ok(Self {
            output_size,
            kernel_size,
            dilation,
            padding,
            stride,
            training: true,
        })
    }

    /// Folds `[N, C * kH * kW, L]` -> `[N, C, H, W]` (or 2D `[C * kH * kW, L]` -> `[C, H, W]`).
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        validate_float_tensor("Fold", x)?;
        let unbatched = match x.rank() {
            2 => true,
            3 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "Fold expects 2D [C*kH*kW, L] or 3D [N, C*kH*kW, L], got {}",
                    x.shape()
                )));
            }
        };
        let x3 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let (n, ck, l) = (x3.dims()[0], x3.dims()[1], x3.dims()[2]);
        let (kh, kw) = (self.kernel_size[0], self.kernel_size[1]);
        let k_area = kh * kw;
        if !ck.is_multiple_of(k_area) {
            return Err(FireError::ShapeMismatch(format!(
                "Fold channel*kernel dim ({ck}) must be divisible by kH*kW ({k_area})"
            )));
        }
        let c = ck / k_area;
        let (h, w) = (self.output_size[0], self.output_size[1]);
        let h_out = conv_out_size(
            "Fold",
            h,
            kh,
            self.stride[0],
            self.padding[0],
            self.dilation[0],
        )?;
        let w_out = conv_out_size(
            "Fold",
            w,
            kw,
            self.stride[1],
            self.padding[1],
            self.dilation[1],
        )?;
        if l != h_out * w_out {
            return Err(FireError::ShapeMismatch(format!(
                "Fold input L={l} does not match expected L={}",
                h_out * w_out
            )));
        }

        if x.device() == Device::Meta || n == 0 {
            let out4 = Tensor::zeros(&[n, c, h, w], x.dtype(), x.device())?;
            return if unbatched {
                out4.squeeze_dim(0)
            } else {
                Ok(out4)
            };
        }

        let h_pad = h + 2 * self.padding[0];
        let w_pad = w + 2 * self.padding[1];
        let mut flat_idx = Vec::with_capacity(k_area * l);
        for khi in 0..kh {
            for kwi in 0..kw {
                for oh in 0..h_out {
                    let ih = oh * self.stride[0] + khi * self.dilation[0];
                    for ow in 0..w_out {
                        let iw = ow * self.stride[1] + kwi * self.dilation[1];
                        flat_idx.push((ih * w_pad + iw) as i32);
                    }
                }
            }
        }
        let idx_t = Tensor::from_i32(&flat_idx, &[1, 1, k_area * l], x.device())?.expand(&[
            n,
            c,
            k_area * l,
        ])?;
        let src = x3.contiguous()?.reshape(&[n, c, k_area * l])?;
        let padded = Tensor::zeros(&[n, c, h_pad * w_pad], x.dtype(), x.device())?
            .scatter_add(2, &idx_t, &src)?
            .reshape(&[n, c, h_pad, w_pad])?;
        let out = if self.padding[0] > 0 || self.padding[1] > 0 {
            padded
                .narrow(2, self.padding[0], h)?
                .narrow(3, self.padding[1], w)?
                .contiguous()?
        } else {
            padded
        };
        if unbatched {
            out.squeeze_dim(0)
        } else {
            Ok(out)
        }
    }
}

impl Module for Fold {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Fold::forward(self, x)
    }

    fn parameters(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn named_parameters(&self) -> Vec<(String, Tensor)> {
        Vec::new()
    }

    fn train(&mut self, mode: bool) {
        self.training = mode;
    }

    fn is_training(&self) -> bool {
        self.training
    }
}
