//! 1D/3D pooling and 2D max-unpooling modules matching PyTorch 2.14.1.

use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use crate::module::Module;

/// 1D max pooling matching `torch.nn.MaxPool1d`.
#[derive(Debug, Clone)]
pub struct MaxPool1d {
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub padding: usize,
    pub dilation: usize,
    pub ceil_mode: bool,
    training: bool,
}

impl MaxPool1d {
    /// Creates a `MaxPool1d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        dilation: usize,
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if kernel_size == 0 || stride == Some(0) || dilation == 0 {
            return Err(FireError::InvalidArgument(format!(
                "MaxPool1d requires kernel_size, stride, dilation > 0, got k={kernel_size}, s={stride:?}, d={dilation}"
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

    /// Runs 1D max pooling on `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.max_pool1d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }

    /// Runs 1D max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.max_pool1d_with_indices(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MaxPool1d::forward(self, x)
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

/// 1D average pooling matching `torch.nn.AvgPool1d`.
#[derive(Debug, Clone)]
pub struct AvgPool1d {
    pub kernel_size: usize,
    pub stride: Option<usize>,
    pub padding: usize,
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    training: bool,
}

impl AvgPool1d {
    /// Creates an `AvgPool1d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: usize,
        stride: Option<usize>,
        padding: usize,
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        if kernel_size == 0 || stride == Some(0) {
            return Err(FireError::InvalidArgument(format!(
                "AvgPool1d requires kernel_size, stride > 0, got k={kernel_size}, s={stride:?}"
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

    /// Runs 1D average pooling on `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.avg_pool1d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
        )
    }
}

impl Module for AvgPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AvgPool1d::forward(self, x)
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

/// 1D adaptive average pooling matching `torch.nn.AdaptiveAvgPool1d`.
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool1d {
    pub output_size: usize,
    training: bool,
}

impl AdaptiveAvgPool1d {
    /// Creates an `AdaptiveAvgPool1d` module targeting `output_size`.
    pub fn new(output_size: usize) -> FireResult<Self> {
        if output_size == 0 {
            return Err(FireError::InvalidArgument(
                "AdaptiveAvgPool1d output_size must be > 0".into(),
            ));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 1D adaptive average pooling on `[N, C, L]` or `[C, L]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.adaptive_avg_pool1d(self.output_size)
    }
}

impl Module for AdaptiveAvgPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveAvgPool1d::forward(self, x)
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

/// 1D adaptive max pooling matching `torch.nn.AdaptiveMaxPool1d`.
#[derive(Debug, Clone)]
pub struct AdaptiveMaxPool1d {
    pub output_size: usize,
    training: bool,
}

impl AdaptiveMaxPool1d {
    /// Creates an `AdaptiveMaxPool1d` module targeting `output_size`.
    pub fn new(output_size: usize) -> FireResult<Self> {
        if output_size == 0 {
            return Err(FireError::InvalidArgument(
                "AdaptiveMaxPool1d output_size must be > 0".into(),
            ));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 1D adaptive max pooling returning pooled values.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.adaptive_max_pool1d(self.output_size)?.0)
    }

    /// Runs 1D adaptive max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.adaptive_max_pool1d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveMaxPool1d::forward(self, x)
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

/// 3D max pooling matching `torch.nn.MaxPool3d`.
#[derive(Debug, Clone)]
pub struct MaxPool3d {
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub padding: [usize; 3],
    pub dilation: [usize; 3],
    pub ceil_mode: bool,
    training: bool,
}

impl MaxPool3d {
    /// Creates a `MaxPool3d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        dilation: [usize; 3],
        ceil_mode: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0)
            || stride.is_some_and(|s| s.contains(&0))
            || dilation.contains(&0)
        {
            return Err(FireError::InvalidArgument(format!(
                "MaxPool3d requires kernel_size, stride, dilation > 0, got k={kernel_size:?}, s={stride:?}, d={dilation:?}"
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

    /// Runs 3D max pooling on `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.max_pool3d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }

    /// Runs 3D max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.max_pool3d_with_indices(
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.ceil_mode,
        )
    }
}

impl Module for MaxPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        MaxPool3d::forward(self, x)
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

/// 3D average pooling matching `torch.nn.AvgPool3d`.
#[derive(Debug, Clone)]
pub struct AvgPool3d {
    pub kernel_size: [usize; 3],
    pub stride: Option<[usize; 3]>,
    pub padding: [usize; 3],
    pub ceil_mode: bool,
    pub count_include_pad: bool,
    training: bool,
}

impl AvgPool3d {
    /// Creates an `AvgPool3d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: [usize; 3],
        stride: Option<[usize; 3]>,
        padding: [usize; 3],
        ceil_mode: bool,
        count_include_pad: bool,
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "AvgPool3d requires kernel_size, stride > 0, got k={kernel_size:?}, s={stride:?}"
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

    /// Runs 3D average pooling on `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.avg_pool3d(
            self.kernel_size,
            self.stride,
            self.padding,
            self.ceil_mode,
            self.count_include_pad,
        )
    }
}

impl Module for AvgPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AvgPool3d::forward(self, x)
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

/// 3D adaptive average pooling matching `torch.nn.AdaptiveAvgPool3d`.
#[derive(Debug, Clone)]
pub struct AdaptiveAvgPool3d {
    pub output_size: [usize; 3],
    training: bool,
}

impl AdaptiveAvgPool3d {
    /// Creates an `AdaptiveAvgPool3d` module targeting `[out_d, out_h, out_w]`.
    pub fn new(output_size: [usize; 3]) -> FireResult<Self> {
        if output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveAvgPool3d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 3D adaptive average pooling on `[N, C, D, H, W]` or `[C, D, H, W]`.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        x.adaptive_avg_pool3d(self.output_size)
    }
}

impl Module for AdaptiveAvgPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveAvgPool3d::forward(self, x)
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

/// 3D adaptive max pooling matching `torch.nn.AdaptiveMaxPool3d`.
#[derive(Debug, Clone)]
pub struct AdaptiveMaxPool3d {
    pub output_size: [usize; 3],
    training: bool,
}

impl AdaptiveMaxPool3d {
    /// Creates an `AdaptiveMaxPool3d` module targeting `[out_d, out_h, out_w]`.
    pub fn new(output_size: [usize; 3]) -> FireResult<Self> {
        if output_size.contains(&0) {
            return Err(FireError::InvalidArgument(format!(
                "AdaptiveMaxPool3d output_size must be > 0, got {output_size:?}"
            )));
        }
        Ok(Self {
            output_size,
            training: true,
        })
    }

    /// Runs 3D adaptive max pooling returning pooled values.
    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        Ok(x.adaptive_max_pool3d(self.output_size)?.0)
    }

    /// Runs 3D adaptive max pooling returning `(values, argmax_indices)`.
    pub fn forward_with_indices(&self, x: &Tensor) -> FireResult<(Tensor, Tensor)> {
        x.adaptive_max_pool3d(self.output_size)
    }
}

impl Module for AdaptiveMaxPool3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        AdaptiveMaxPool3d::forward(self, x)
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

/// 2D partial inverse of `MaxPool2d` matching `torch.nn.MaxUnpool2d`.
#[derive(Debug, Clone)]
pub struct MaxUnpool2d {
    pub kernel_size: [usize; 2],
    pub stride: Option<[usize; 2]>,
    pub padding: [usize; 2],
    training: bool,
}

impl MaxUnpool2d {
    /// Creates a `MaxUnpool2d` layer (`stride == None` defaults to `kernel_size`).
    pub fn new(
        kernel_size: [usize; 2],
        stride: Option<[usize; 2]>,
        padding: [usize; 2],
    ) -> FireResult<Self> {
        if kernel_size.contains(&0) || stride.is_some_and(|s| s.contains(&0)) {
            return Err(FireError::InvalidArgument(format!(
                "MaxUnpool2d requires kernel_size, stride > 0, got k={kernel_size:?}, s={stride:?}"
            )));
        }
        Ok(Self {
            kernel_size,
            stride,
            padding,
            training: true,
        })
    }

    /// Unpools `x` using argmax `indices` from `max_pool2d` and optional spatial `output_size [H, W]`.
    pub fn forward(
        &self,
        x: &Tensor,
        indices: &Tensor,
        output_size: Option<[usize; 2]>,
    ) -> FireResult<Tensor> {
        x.max_unpool2d(
            indices,
            self.kernel_size,
            self.stride,
            self.padding,
            output_size,
        )
    }
}

impl Module for MaxUnpool2d {
    fn forward(&self, _x: &Tensor) -> FireResult<Tensor> {
        Err(FireError::InvalidArgument(
            "MaxUnpool2d requires (input, indices, output_size); call MaxUnpool2d::forward(&input, &indices, output_size)".into(),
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
