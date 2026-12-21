use std::fmt;
use std::sync::Mutex;

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult, Generator};

use super::functional_ops::{
    fractional_max_pool2d, fractional_max_pool2d_with_gen, fractional_max_pool3d,
    fractional_max_pool3d_with_gen, lp_pool1d, lp_pool2d, lp_pool3d, max_unpool1d, max_unpool3d,
};
use crate::module::Module;

/// 2D average pooling module matching `torch.nn.AvgPool2d`.
#[derive(Debug, Clone)]
pub struct AvgPool2d {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    training: bool,
}

impl AvgPool2d {
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "AvgPool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            ceil_mode,
            count_include_pad,
            training: true,
        })
    }

    /// Runs 2D average pooling on 3D `[C, H, W]` or 4D `[N, C, H, W]` input.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "AvgPool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let s = self.stride.unwrap_or(self.kernel_size);
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let out4 = if !self.ceil_mode {
            x4.avg_pool2d(self.kernel_size, s, self.padding, self.count_include_pad)?
        } else {
            x4.unsqueeze(2)?
                .avg_pool3d(
                    [1, self.kernel_size[0], self.kernel_size[1]],
                    Some([1, s[0], s[1]]),
                    [0, self.padding[0], self.padding[1]],
                    true,
                    self.count_include_pad,
                )?
                .squeeze_dim(2)?
        };
        if unbatched {
            out4.squeeze_dim(0)
        } else {
            Ok(out4)
        }
    }
}

impl Module for AvgPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AvgPool2d::forward(self, x)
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

/// 2D max pooling module matching `torch.nn.MaxPool2d`.
#[derive(Debug, Clone)]
pub struct MaxPool2d {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    pub dilation: [usize; 2],
    pub ceil_mode: bool,
    training: bool,
}

impl MaxPool2d {
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
        dilation: [usize; 2],
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0)
            || stride.is_some_and(|s| s.contains(&0))
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(format!(
                "MaxPool2d requires positive kernel_size ({kernel_size:?}), stride ({stride:?}), dilation ({dilation:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            dilation,
            ceil_mode,
            training: true,
        })
    }

    /// Runs 2D max pooling returning `(values, argmax_indices)` on `[C, H, W]` or `[N, C, H, W]`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        let unbatched = match x.rank() {
            3 => true,
            4 => false,
            _ => {
                return Err(FireError::ShapeMismatch(format!(
                    "MaxPool2d expects 3D [C, H, W] or 4D [N, C, H, W], got {}",
                    x.shape()
                )));
            }
        };
        let s = self.stride.unwrap_or(self.kernel_size);
        let x4 = if unbatched {
            x.unsqueeze(0)?
        } else {
            x.clone()
        };
        let (v4, i4) = if !self.ceil_mode && self.dilation == [1, 1] {
            x4.max_pool2d(self.kernel_size, s, self.padding)?
        } else {
            let (v5, i5) = x4.unsqueeze(2)?.max_pool3d_with_indices(
                [1, self.kernel_size[0], self.kernel_size[1]],
                Some([1, s[0], s[1]]),
                [0, self.padding[0], self.padding[1]],
                [1, self.dilation[0], self.dilation[1]],
                self.ceil_mode,
            )?;
            (v5.squeeze_dim(2)?, i5.squeeze_dim(2)?)
        };
        if unbatched {
            Ok((v4.squeeze_dim(0)?, i4.squeeze_dim(0)?))
        } else {
            Ok((v4, i4))
        }
    }

    /// Runs 2D max pooling returning pooled values.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_with_indices(x)?.0)
    }
}

impl Module for MaxPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MaxPool2d::forward(self, x)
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

/// 1D `L_p` pooling module matching `torch.nn.LPPool1d`.
#[derive(Debug, Clone)]
pub struct LPPool1d {
    pub norm_type: f64,
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub ceil_mode: bool,
    training: bool,
}

impl LPPool1d {
    pub fn new(
        norm_type: f64,
        kernel_size: usize,
        stride: Option<usize>,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LPPool1d requires norm_type > 0, got {norm_type}"
            )));
        }
        if kernel_size == 0 || stride == Some(0) {
            return Err(FireError::InvalidArgument(format!(
                "LPPool1d requires positive kernel_size ({kernel_size}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            norm_type,
            kernel_size,
            stride,
            ceil_mode,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        lp_pool1d(
            x,
            self.norm_type,
            self.kernel_size,
            self.stride,
            self.ceil_mode,
        )
    }
}

impl Module for LPPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LPPool1d::forward(self, x)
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

/// 2D `L_p` pooling module matching `torch.nn.LPPool2d`.
#[derive(Debug, Clone)]
pub struct LPPool2d {
    pub norm_type: f64,
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub ceil_mode: bool,
    training: bool,
}

impl LPPool2d {
    pub fn new(
        norm_type: f64,
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LPPool2d requires norm_type > 0, got {norm_type}"
            )));
        }
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "LPPool2d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            norm_type,
            kernel_size,
            stride,
            ceil_mode,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        lp_pool2d(
            x,
            self.norm_type,
            self.kernel_size,
            self.stride,
            self.ceil_mode,
        )
    }
}

impl Module for LPPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LPPool2d::forward(self, x)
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

/// 3D `L_p` pooling module matching `torch.nn.LPPool3d`.
#[derive(Debug, Clone)]
pub struct LPPool3d {
    pub norm_type: f64,
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub ceil_mode: bool,
    training: bool,
}

impl LPPool3d {
    pub fn new(
        norm_type: f64,
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if norm_type.is_nan() || norm_type <= 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "LPPool3d requires norm_type > 0, got {norm_type}"
            )));
        }
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "LPPool3d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            norm_type,
            kernel_size,
            stride,
            ceil_mode,
            training: true,
        })
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        lp_pool3d(
            x,
            self.norm_type,
            self.kernel_size,
            self.stride,
            self.ceil_mode,
        )
    }
}

impl Module for LPPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        LPPool3d::forward(self, x)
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

/// 2D fractional max pooling module matching `torch.nn.FractionalMaxPool2d`.
pub struct FractionalMaxPool2d {
    pub kernel_size: [usize; 2],
    pub output_size: Option<[usize; 2]>,
    pub output_ratio: Option<[f64; 2]>,
    rng: Mutex<Generator>,
    training: bool,
}

impl FractionalMaxPool2d {
    /// Creates a `FractionalMaxPool2d` module targeting an explicit `output_size [H_out, W_out]`.
    pub fn new(kernel_size: [usize; 2], output_size: [usize; 2], seed: u64) -> FireResult<Self> {
        if kernel_size.contains(&0) || output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool2d requires positive kernel_size ({kernel_size:?}) and output_size ({output_size:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            output_size: Some(output_size),
            output_ratio: None,
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    /// Creates a `FractionalMaxPool2d` module targeting fractional `output_ratio` in `(0.0, 1.0)`.
    pub fn with_output_ratio(
        kernel_size: [usize; 2],
        output_ratio: [f64; 2],
        seed: u64,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool2d requires positive kernel_size, got {kernel_size:?}"
            )));
        }
        for &r in &output_ratio {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(FireError::InvalidArgument(format!(
                    "FractionalMaxPool2d output_ratio entries must be in (0.0, 1.0), got {output_ratio:?}"
                )));
            }
        }
        Ok(Self {
            kernel_size,
            output_size: None,
            output_ratio: Some(output_ratio),
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    fn resolve_output_size(&self, x: &Tensor) -> FireResult<[usize; 2]> {
        if let Some(sz) = self.output_size {
            return Ok(sz);
        }
        if x.rank() != 3 && x.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "FractionalMaxPool2d expects 3D or 4D input, got {}",
                x.shape()
            )));
        }
        let r = self.output_ratio.ok_or_else(|| {
            FireError::InvalidArgument(
                "FractionalMaxPool2d requires output_size or output_ratio".into(),
            )
        })?;
        let h = x.dims()[x.rank() - 2];
        let w = x.dims()[x.rank() - 1];
        Ok([
            ((h as f64) * r[0]).floor() as usize,
            ((w as f64) * r[1]).floor() as usize,
        ])
    }

    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        let mut guard = self.rng.lock().unwrap_or_else(|e| e.into_inner());
        fractional_max_pool2d_with_gen(x, self.kernel_size, out_sz, None, Some(&mut *guard))
    }

    pub fn forward_with_samples(
        &self,
        x: &Tensor,
        random_samples: &Tensor,
    ) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        fractional_max_pool2d(x, self.kernel_size, out_sz, Some(random_samples))
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_with_indices(x)?.0)
    }
}

impl Clone for FractionalMaxPool2d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            kernel_size: self.kernel_size,
            output_size: self.output_size,
            output_ratio: self.output_ratio,
            rng: Mutex::new(gen),
            training: self.training,
        }
    }
}

impl fmt::Debug for FractionalMaxPool2d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FractionalMaxPool2d")
            .field("kernel_size", &self.kernel_size)
            .field("output_size", &self.output_size)
            .field("output_ratio", &self.output_ratio)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for FractionalMaxPool2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FractionalMaxPool2d::forward(self, x)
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

/// 3D fractional max pooling module matching `torch.nn.FractionalMaxPool3d`.
pub struct FractionalMaxPool3d {
    pub kernel_size: [usize; 3],
    pub output_size: Option<[usize; 3]>,
    pub output_ratio: Option<[f64; 3]>,
    rng: Mutex<Generator>,
    training: bool,
}

impl FractionalMaxPool3d {
    /// Creates a `FractionalMaxPool3d` module targeting an explicit `output_size [D_out, H_out, W_out]`.
    pub fn new(kernel_size: [usize; 3], output_size: [usize; 3], seed: u64) -> FireResult<Self> {
        if kernel_size.contains(&0) || output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool3d requires positive kernel_size ({kernel_size:?}) and output_size ({output_size:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            output_size: Some(output_size),
            output_ratio: None,
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    /// Creates a `FractionalMaxPool3d` module targeting fractional `output_ratio` in `(0.0, 1.0)`.
    pub fn with_output_ratio(
        kernel_size: [usize; 3],
        output_ratio: [f64; 3],
        seed: u64,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "FractionalMaxPool3d requires positive kernel_size, got {kernel_size:?}"
            )));
        }
        for &r in &output_ratio {
            if !r.is_finite() || r <= 0.0 || r >= 1.0 {
                return Err(FireError::InvalidArgument(format!(
                    "FractionalMaxPool3d output_ratio entries must be in (0.0, 1.0), got {output_ratio:?}"
                )));
            }
        }
        Ok(Self {
            kernel_size,
            output_size: None,
            output_ratio: Some(output_ratio),
            rng: Mutex::new(Generator::new(seed)),
            training: true,
        })
    }

    fn resolve_output_size(&self, x: &Tensor) -> FireResult<[usize; 3]> {
        if let Some(sz) = self.output_size {
            return Ok(sz);
        }
        if x.rank() != 4 && x.rank() != 5 {
            return Err(FireError::ShapeMismatch(format!(
                "FractionalMaxPool3d expects 4D or 5D input, got {}",
                x.shape()
            )));
        }
        let r = self.output_ratio.ok_or_else(|| {
            FireError::InvalidArgument(
                "FractionalMaxPool3d requires output_size or output_ratio".into(),
            )
        })?;
        let d = x.dims()[x.rank() - 3];
        let h = x.dims()[x.rank() - 2];
        let w = x.dims()[x.rank() - 1];
        Ok([
            ((d as f64) * r[0]).floor() as usize,
            ((h as f64) * r[1]).floor() as usize,
            ((w as f64) * r[2]).floor() as usize,
        ])
    }

    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        let mut guard = self.rng.lock().unwrap_or_else(|e| e.into_inner());
        fractional_max_pool3d_with_gen(x, self.kernel_size, out_sz, None, Some(&mut *guard))
    }

    pub fn forward_with_samples(
        &self,
        x: &Tensor,
        random_samples: &Tensor,
    ) -> FireResult<(Tensor, Tensor)> {
        let out_sz = self.resolve_output_size(x)?;
        fractional_max_pool3d(x, self.kernel_size, out_sz, Some(random_samples))
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(self.forward_with_indices(x)?.0)
    }
}

impl Clone for FractionalMaxPool3d {
    fn clone(&self) -> Self {
        let gen = self.rng.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Self {
            kernel_size: self.kernel_size,
            output_size: self.output_size,
            output_ratio: self.output_ratio,
            rng: Mutex::new(gen),
            training: self.training,
        }
    }
}

impl fmt::Debug for FractionalMaxPool3d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FractionalMaxPool3d")
            .field("kernel_size", &self.kernel_size)
            .field("output_size", &self.output_size)
            .field("output_ratio", &self.output_ratio)
            .field("training", &self.training)
            .finish()
    }
}

impl Module for FractionalMaxPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        FractionalMaxPool3d::forward(self, x)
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

/// 1D partial inverse of `MaxPool1d` matching `torch.nn.MaxUnpool1d`.
#[derive(Debug, Clone)]
pub struct MaxUnpool1d {
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub padding: usize,
    training: bool,
}

impl MaxUnpool1d {
    pub fn new(kernel_size: usize, stride: Option<usize>, padding: usize) -> FireResult<Self> {
        if kernel_size == 0 || stride == Some(0) {
            return Err(FireError::InvalidArgument(format!(
                "MaxUnpool1d requires positive kernel_size ({kernel_size}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            training: true,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        indices: &Tensor,
        output_size: Option<usize>,
    ) -> FireResult<Tensor> {
        max_unpool1d(
            x,
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            output_size,
        )
    }
}

impl Module for MaxUnpool1d {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MaxUnpool1d requires (input, indices, output_size); call MaxUnpool1d::forward(&input, &indices, output_size)".into(),
        ))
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

/// 3D partial inverse of `MaxPool3d` matching `torch.nn.MaxUnpool3d`.
#[derive(Debug, Clone)]
pub struct MaxUnpool3d {
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub padding: [usize; 3],
    training: bool,
}

impl MaxUnpool3d {
    pub fn new(
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "MaxUnpool3d requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            training: true,
        })
    }

    pub fn forward(
        &self,
        x: &Tensor,
        indices: &Tensor,
        output_size: Option<[usize; 3]>,
    ) -> FireResult<Tensor> {
        max_unpool3d(
            x,
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            output_size,
        )
    }
}

impl Module for MaxUnpool3d {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MaxUnpool3d requires (input, indices, output_size); call MaxUnpool3d::forward(&input, &indices, output_size)".into(),
        ))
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
