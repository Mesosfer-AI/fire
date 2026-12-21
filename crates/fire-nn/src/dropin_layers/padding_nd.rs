use fire_tensor::Tensor;
use fire_types::{FireError, FireResult};

use super::functional_ops::pad3d_mode;
use crate::module::Module;

fn to_isize_checked(op: &str, v: usize) -> FireResult<isize> {
    isize::try_from(v)
        .map_err(|_| FireError::InvalidArgument(format!("{op}: padding {v} exceeds isize::MAX")))
}

fn pad_1d_constant(op: &str, x: &Tensor, padding: [usize; 2], value: f64) -> FireResult<Tensor> {
    if x.rank() != 2 && x.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 2D [C, L] or 3D [N, C, L] input, got {}",
            x.shape()
        )));
    }
    let pad = [
        to_isize_checked(op, padding[0])?,
        to_isize_checked(op, padding[1])?,
    ];
    x.pad(&pad, value)
}

fn pad_2d_constant(op: &str, x: &Tensor, padding: [usize; 4], value: f64) -> FireResult<Tensor> {
    if x.rank() != 3 && x.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op} expects 3D [C, H, W] or 4D [N, C, H, W] input, got {}",
            x.shape()
        )));
    }
    let pad = [
        to_isize_checked(op, padding[0])?,
        to_isize_checked(op, padding[1])?,
        to_isize_checked(op, padding[2])?,
        to_isize_checked(op, padding[3])?,
    ];
    x.pad(&pad, value)
}

fn pad_3d_checked(
    op: &str,
    x: &Tensor,
    padding: [usize; 6],
    mode: &str,
    value: f64,
) -> FireResult<Tensor> {
    let pad = [
        to_isize_checked(op, padding[0])?,
        to_isize_checked(op, padding[1])?,
        to_isize_checked(op, padding[2])?,
        to_isize_checked(op, padding[3])?,
        to_isize_checked(op, padding[4])?,
        to_isize_checked(op, padding[5])?,
    ];
    pad3d_mode(x, pad, mode, value)
}

/// 1D zero padding (`[left, right]`) matching `torch.nn.ZeroPad1d`.
#[derive(Debug, Clone)]
pub struct ZeroPad1d {
    pub padding: [usize; 2],
    training: bool,
}

impl ZeroPad1d {
    pub fn new(padding: [usize; 2]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_constant("ZeroPad1d", x, self.padding, 0.0)
    }
}

impl Module for ZeroPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ZeroPad1d::forward(self, x)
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

/// 2D zero padding (`[left, right, top, bottom]`) matching `torch.nn.ZeroPad2d`.
#[derive(Debug, Clone)]
pub struct ZeroPad2d {
    pub padding: [usize; 4],
    training: bool,
}

impl ZeroPad2d {
    pub fn new(padding: [usize; 4]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad, pad, pad, pad])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_constant("ZeroPad2d", x, self.padding, 0.0)
    }
}

impl Module for ZeroPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ZeroPad2d::forward(self, x)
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

/// 3D zero padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ZeroPad3d`.
#[derive(Debug, Clone)]
pub struct ZeroPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl ZeroPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ZeroPad3d", x, self.padding, "constant", 0.0)
    }
}

impl Module for ZeroPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ZeroPad3d::forward(self, x)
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

/// 1D constant-value padding (`[left, right]`) matching `torch.nn.ConstantPad1d`.
#[derive(Debug, Clone)]
pub struct ConstantPad1d {
    pub padding: [usize; 2],
    pub value: f64,
    training: bool,
}

impl ConstantPad1d {
    pub fn new(padding: [usize; 2], value: f64) -> Self {
        Self {
            padding,
            value,
            training: true,
        }
    }

    pub fn uniform(pad: usize, value: f64) -> Self {
        Self::new([pad, pad], value)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_1d_constant("ConstantPad1d", x, self.padding, self.value)
    }
}

impl Module for ConstantPad1d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConstantPad1d::forward(self, x)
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

/// 2D constant-value padding (`[left, right, top, bottom]`) matching `torch.nn.ConstantPad2d`.
#[derive(Debug, Clone)]
pub struct ConstantPad2d {
    pub padding: [usize; 4],
    pub value: f64,
    training: bool,
}

impl ConstantPad2d {
    pub fn new(padding: [usize; 4], value: f64) -> Self {
        Self {
            padding,
            value,
            training: true,
        }
    }

    pub fn uniform(pad: usize, value: f64) -> Self {
        Self::new([pad, pad, pad, pad], value)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_2d_constant("ConstantPad2d", x, self.padding, self.value)
    }
}

impl Module for ConstantPad2d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConstantPad2d::forward(self, x)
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

/// 3D constant-value padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ConstantPad3d`.
#[derive(Debug, Clone)]
pub struct ConstantPad3d {
    pub padding: [usize; 6],
    pub value: f64,
    training: bool,
}

impl ConstantPad3d {
    pub fn new(padding: [usize; 6], value: f64) -> Self {
        Self {
            padding,
            value,
            training: true,
        }
    }

    pub fn uniform(pad: usize, value: f64) -> Self {
        Self::new([pad; 6], value)
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ConstantPad3d", x, self.padding, "constant", self.value)
    }
}

impl Module for ConstantPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ConstantPad3d::forward(self, x)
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

/// 3D reflection padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ReflectionPad3d`.
#[derive(Debug, Clone)]
pub struct ReflectionPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl ReflectionPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ReflectionPad3d", x, self.padding, "reflect", 0.0)
    }
}

impl Module for ReflectionPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReflectionPad3d::forward(self, x)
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

/// 3D replication padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.ReplicationPad3d`.
#[derive(Debug, Clone)]
pub struct ReplicationPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl ReplicationPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("ReplicationPad3d", x, self.padding, "replicate", 0.0)
    }
}

impl Module for ReplicationPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        ReplicationPad3d::forward(self, x)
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

/// 3D circular padding (`[left, right, top, bottom, front, back]`) matching `torch.nn.CircularPad3d`.
#[derive(Debug, Clone)]
pub struct CircularPad3d {
    pub padding: [usize; 6],
    training: bool,
}

impl CircularPad3d {
    pub fn new(padding: [usize; 6]) -> Self {
        Self {
            padding,
            training: true,
        }
    }

    pub fn uniform(pad: usize) -> Self {
        Self::new([pad; 6])
    }

    pub fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        pad_3d_checked("CircularPad3d", x, self.padding, "circular", 0.0)
    }
}

impl Module for CircularPad3d {
    fn forward(&self, x: &Tensor) -> FireResult<Tensor> {
        CircularPad3d::forward(self, x)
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
