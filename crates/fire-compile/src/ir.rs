//! Lightweight topological SSA intermediate representation, symbolic dimensions,
//! and fluent graph builder.

use std::collections::HashMap;

use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_types::{DType, Device, FireError, FireResult, Shape};

/// Unique SSA value identifier, equal to the node's topological index inside [`IrGraph`].
pub type ValueId = usize;

/// Static or named symbolic dimension for dynamic-shape graph inputs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum SymDim {
    /// Fixed compile-time dimension size.
    Static(usize),
    /// Named runtime-bound symbolic dimension (e.g., `"B"` or `"T"`).
    Symbolic(String),
}

/// Padding boundary mode for [`IrOp::Pad`] matching `torch.nn.functional.pad`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IrPadMode {
    /// Fill padded regions with a constant scalar value.
    Constant,
    /// Mirror elements across the boundary excluding the edge element itself.
    Reflect,
    /// Repeat the boundary edge element.
    Replicate,
    /// Wrap around cyclically from the opposite end of each padded axis.
    Circular,
}

/// Operation performed by an SSA IR node.
#[derive(Debug, Clone)]
pub enum IrOp {
    /// External graph input at positional slot `index`.
    Input(usize),
    /// Pointwise unary operation.
    Unary { op: UnaryOp, x: ValueId },
    /// Pointwise binary operation (supports NumPy/PyTorch broadcasting).
    Binary {
        op: BinaryOp,
        a: ValueId,
        b: ValueId,
    },
    /// Fused chain of same-shape pointwise operations executed in a single kernel pass.
    FusedChain {
        steps: Vec<FusedStep>,
        inputs: Vec<ValueId>,
    },
    /// Matrix multiplication supporting 2D, 3D batched, and general N-D broadcasting.
    Matmul { a: ValueId, b: ValueId },
    /// Fused matrix multiplication with optional bias addition and optional activation epilogue.
    MatmulEpilogue {
        lhs: ValueId,
        rhs: ValueId,
        bias: Option<ValueId>,
        activation: Option<UnaryOp>,
    },
    /// Root Mean Square normalization over the trailing dimension.
    RmsNorm {
        x: ValueId,
        weight: ValueId,
        eps: f32,
    },
    /// Standard Layer Normalization over the trailing dimension.
    LayerNorm {
        input: ValueId,
        weight: ValueId,
        bias: ValueId,
        eps: f32,
    },
    /// Numerically stable softmax along `dim`.
    Softmax { x: ValueId, dim: isize },
    /// Shape view/reshape supporting at most one `-1` inferred dimension.
    Reshape {
        input: ValueId,
        target_shape: Vec<isize>,
    },
    /// Zero-copy axis swap between `dim0` and `dim1`.
    Transpose {
        input: ValueId,
        dim0: isize,
        dim1: isize,
    },
    /// Single-axis, multi-axis, or global (`dims.is_empty()`) reduction.
    Reduce {
        op: ReduceOp,
        input: ValueId,
        dims: Vec<isize>,
        keepdim: bool,
    },
    /// Embedding table lookup (`weight [V, D]`, `indices [...]`).
    Embedding { weight: ValueId, indices: ValueId },
    /// Scaled dot-product attention (`[B, Hq, Tq, D]`, `[B, Hkv, Tk, D]`, `[B, Hkv, Tk, Dv]`).
    Sdpa {
        q: ValueId,
        k: ValueId,
        v: ValueId,
        is_causal: bool,
        enable_gqa: bool,
    },
    /// Mean cross-entropy loss (`logits [N, V]`, `targets [N]`).
    CrossEntropy { logits: ValueId, targets: ValueId },
    /// 1D convolution over `[N, C_in, L]` with weight `[C_out, C_in / groups, K]` and optional bias `[C_out]`.
    Conv1d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    },
    /// 2D convolution over `[N, C_in, H, W]` with weight `[C_out, C_in / groups, KH, KW]` and optional bias `[C_out]`.
    Conv2d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    },
    /// 2D max pooling over `[N, C, H, W]`.
    MaxPool2d {
        input: ValueId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
    /// 2D average pooling over `[N, C, H, W]`.
    AvgPool2d {
        input: ValueId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    },
    /// 2D adaptive average pooling to fixed spatial `output_size = [H_out, W_out]`.
    AdaptiveAvgPool2d {
        input: ValueId,
        output_size: [usize; 2],
    },
    /// 2D batch normalization over `[N, C, H, W]` with optional affine parameters and running stats.
    BatchNorm2d {
        input: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        running_mean: Option<ValueId>,
        running_var: Option<ValueId>,
        training: bool,
        momentum: f32,
        eps: f32,
    },
    /// Group normalization over `[N, C, ...]` splitting `C` into `num_groups` groups.
    GroupNorm {
        input: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        num_groups: usize,
        eps: f32,
    },
    /// N-D padding with PyTorch last-dim-first `(left, right, ...)` pairs and configurable boundary mode.
    Pad {
        input: ValueId,
        pad: Vec<isize>,
        mode: IrPadMode,
        value: f64,
    },
    /// Elementwise value clamping to `[min, max]`.
    Clamp {
        input: ValueId,
        min: Option<f64>,
        max: Option<f64>,
    },
    /// Broadcasted ternary selection `condition ? x : y`.
    Where {
        condition: ValueId,
        x: ValueId,
        y: ValueId,
    },
    /// Gathers values along `dim` using same-rank integer `index`.
    Gather {
        input: ValueId,
        dim: isize,
        index: ValueId,
    },
    /// Selects slices along `dim` using 1-D integer `index`.
    IndexSelect {
        input: ValueId,
        dim: isize,
        index: ValueId,
    },
    /// LeakyReLU activation `x > 0 ? x : negative_slope * x`.
    LeakyRelu { x: ValueId, negative_slope: f64 },
    /// ELU activation `x > 0 ? x : alpha * (exp(x) - 1)`.
    Elu { x: ValueId, alpha: f64 },
    /// SELU activation `scale * (x > 0 ? x : alpha * (exp(x) - 1))`.
    Selu { x: ValueId },
    /// Mish activation `x * tanh(softplus(x))`.
    Mish { x: ValueId },
    /// Hardswish activation `x * clamp(x + 3, 0, 6) / 6`.
    Hardswish { x: ValueId },
    /// Hardsigmoid activation `clamp(x + 3, 0, 6) / 6`.
    Hardsigmoid { x: ValueId },
    /// Numerically stable Softplus `(1 / beta) * ln(1 + exp(beta * x))` with linear `threshold`.
    Softplus {
        x: ValueId,
        beta: f64,
        threshold: f64,
    },
    /// Mean squared error loss `mean((input - target)^2)`.
    MseLoss { input: ValueId, target: ValueId },
    /// Numerically stable binary cross-entropy loss with logits (mean reduction).
    BceWithLogitsLoss { input: ValueId, target: ValueId },
    /// Kullback-Leibler divergence loss (`batchmean` or elementwise `mean`, optional `log_target`).
    KlDivLoss {
        input: ValueId,
        target: ValueId,
        batchmean: bool,
        log_target: bool,
    },
    /// Dimension permutation (`Tensor::permute`).
    Permute { input: ValueId, dims: Vec<usize> },
    /// Strided slice along one dimension (`Tensor::slice`).
    Slice {
        input: ValueId,
        dim: usize,
        start: usize,
        end: usize,
        step: usize,
    },
    /// Dimension-removing index select (`Tensor::select`).
    Select {
        input: ValueId,
        dim: usize,
        index: usize,
    },
    /// Inserts a size-1 axis at `dim` (`Tensor::unsqueeze`).
    Unsqueeze { input: ValueId, dim: usize },
    /// Removes size-1 axes (specific `dim` or all size-1 axes when `None`).
    Squeeze { input: ValueId, dim: Option<usize> },
    /// Concatenates tensors along `dim` (`Tensor::cat`).
    Cat { inputs: Vec<ValueId>, dim: usize },
    /// Stacks equal-shaped tensors along new axis `dim` (`Tensor::stack`).
    Stack { inputs: Vec<ValueId>, dim: usize },
    /// Numerically stable `log_softmax` along `dim`.
    LogSoftmax { input: ValueId, dim: usize },
    /// Numerically stable `logsumexp` over `dims` with optional `keepdim`.
    LogSumExp {
        input: ValueId,
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Elementwise maximum reduction over `dims` with optional `keepdim`.
    Amax {
        input: ValueId,
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// Elementwise minimum reduction over `dims` with optional `keepdim`.
    Amin {
        input: ValueId,
        dims: Vec<usize>,
        keepdim: bool,
    },
    /// 3-D convolution (`NCDHW`) with optional bias.
    Conv3d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    },
    /// 2-D spatial interpolation (`mode`: 0=nearest, 1=bilinear, 2=bicubic, `align_corners`).
    Interpolate {
        input: ValueId,
        out_h: usize,
        out_w: usize,
        mode: u8,
        align_corners: bool,
    },
    /// 2-D/3-D differentiable grid sampling (`mode`: 0=bilinear, 1=nearest, 2=bicubic(4D); `padding_mode`: 0=zeros, 1=border, 2=reflection).
    GridSample {
        input: ValueId,
        grid: ValueId,
        mode: u8,
        padding_mode: u8,
        align_corners: bool,
    },
    /// Fused multiply-add `input + value * tensor1 * tensor2` (`Tensor::addcmul`).
    Addcmul {
        input: ValueId,
        tensor1: ValueId,
        tensor2: ValueId,
        value: f64,
    },
    /// Grouped matrix multiplication (`torch.nn.functional.grouped_mm`) for batched 3D×3D and ragged layouts.
    GroupedMm {
        a: ValueId,
        b: ValueId,
        offs: Option<ValueId>,
        bias: Option<ValueId>,
    },
    /// Scaled grouped matrix multiplication (`torch._scaled_grouped_mm`) supporting FP8 and standard float inputs.
    ScaledGroupedMm {
        a: ValueId,
        b: ValueId,
        scale_a: ValueId,
        scale_b: ValueId,
        offs: Option<ValueId>,
        bias: Option<ValueId>,
    },
    /// Rotary Positional Embedding (`RoPE`) rotating `x` with precomputed `cos` and `sin` tables.
    RoPE {
        x: ValueId,
        cos: ValueId,
        sin: ValueId,
    },
    /// Memory-saving chunked `Linear + CrossEntropy` over `hidden [N, D]`, `weight [V, D]`, optional `bias [V]`, and `targets [N]`.
    LinearCrossEntropy {
        hidden: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        targets: ValueId,
        ignore_index: Option<i64>,
        label_smoothing: f64,
    },
    /// Flexible attention (`score_mod_code`: 0=Noop, 1=Causal, 2=SlidingWindow, 3=Alibi, 4=Softcap, 5=SoftcapCausal).
    FlexAttention {
        q: ValueId,
        k: ValueId,
        v: ValueId,
        score_mod_code: u8,
        param: f64,
        window: usize,
        enable_gqa: bool,
    },
    /// 1-D transposed convolution over `[N, C_in, L]` with weight `[C_in, C_out / groups, K]` and optional bias `[C_out]`.
    ConvTranspose1d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
    },
    /// 2-D transposed convolution over `[N, C_in, H, W]` with weight `[C_in, C_out / groups, KH, KW]` and optional bias `[C_out]`.
    ConvTranspose2d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    },
    /// 3-D transposed convolution over `[N, C_in, D, H, W]` with weight `[C_in, C_out / groups, KD, KH, KW]` and optional bias `[C_out]`.
    ConvTranspose3d {
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    },
    /// Instance normalization over 3-D `[N, C, L]`, 4-D `[N, C, H, W]`, or 5-D `[N, C, D, H, W]` inputs.
    InstanceNorm {
        input: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        eps: f32,
    },
    /// 2-D adaptive max pooling to fixed spatial `output_size = [H_out, W_out]`.
    AdaptiveMaxPool2d {
        input: ValueId,
        output_size: [usize; 2],
    },
    /// Generates a 2-D or 3-D sampling grid from affine transform matrices `theta` and target `size`.
    AffineGrid {
        theta: ValueId,
        size: Vec<usize>,
        align_corners: bool,
    },
    /// Batched pairwise p-norm distances between `x1 [..., P, M]` and `x2 [..., R, M]`.
    Cdist { x1: ValueId, x2: ValueId, p: f64 },
    /// N-D Kronecker product `kron(a, b)`.
    Kron { a: ValueId, b: ValueId },
    /// Sliding-window view along `dim` with window `size` and stride `step` (`Tensor::unfold`).
    Unfold {
        input: ValueId,
        dim: usize,
        size: usize,
        step: usize,
    },
    /// Cumulative sum along `dim` (`Tensor::cumsum`).
    Cumsum { input: ValueId, dim: usize },
    /// Top-`k` values along `dim` (`largest = true` for largest, `false` for smallest).
    Topk {
        input: ValueId,
        k: usize,
        dim: usize,
        largest: bool,
    },
    /// Out-of-place scatter-add accumulating `src` into `input` along `dim` using `index`.
    ScatterAdd {
        input: ValueId,
        dim: usize,
        index: ValueId,
        src: ValueId,
    },
    /// Upper triangular part of the last two dimensions above `diagonal`.
    Triu { input: ValueId, diagonal: isize },
    /// Lower triangular part of the last two dimensions below `diagonal`.
    Tril { input: ValueId, diagonal: isize },
    /// Replaces elements of `input` where boolean `mask` is `true` with `value`.
    MaskedFill {
        input: ValueId,
        mask: ValueId,
        value: f64,
    },
    /// Circularly shifts elements along `dims` (or flattened tensor when `dims` is empty).
    Roll {
        input: ValueId,
        shifts: Vec<isize>,
        dims: Vec<usize>,
    },
    /// Reverses element order along each axis in `dims`.
    Flip { input: ValueId, dims: Vec<usize> },
    /// Repeats each slice along `dim` `repeats` times.
    RepeatInterleave {
        input: ValueId,
        repeats: usize,
        dim: usize,
    },
    /// Fused multiply-divide-add `input + value * tensor1 / tensor2` (`Tensor::addcdiv`).
    Addcdiv {
        input: ValueId,
        tensor1: ValueId,
        tensor2: ValueId,
        value: f64,
    },
}

impl IrOp {
    /// Invokes `f` with every [`ValueId`] consumed by this operation.
    pub fn for_each_operand<F: FnMut(ValueId)>(&self, mut f: F) {
        match self {
            IrOp::Input(_) => {}
            IrOp::Unary { x, .. }
            | IrOp::Softmax { x, .. }
            | IrOp::LeakyRelu { x, .. }
            | IrOp::Elu { x, .. }
            | IrOp::Selu { x }
            | IrOp::Mish { x }
            | IrOp::Hardswish { x }
            | IrOp::Hardsigmoid { x }
            | IrOp::Softplus { x, .. } => f(*x),
            IrOp::Reshape { input, .. }
            | IrOp::Transpose { input, .. }
            | IrOp::Reduce { input, .. }
            | IrOp::MaxPool2d { input, .. }
            | IrOp::AvgPool2d { input, .. }
            | IrOp::AdaptiveAvgPool2d { input, .. }
            | IrOp::AdaptiveMaxPool2d { input, .. }
            | IrOp::Pad { input, .. }
            | IrOp::Clamp { input, .. }
            | IrOp::Permute { input, .. }
            | IrOp::Slice { input, .. }
            | IrOp::Select { input, .. }
            | IrOp::Unsqueeze { input, .. }
            | IrOp::Squeeze { input, .. }
            | IrOp::LogSoftmax { input, .. }
            | IrOp::LogSumExp { input, .. }
            | IrOp::Amax { input, .. }
            | IrOp::Amin { input, .. }
            | IrOp::Interpolate { input, .. }
            | IrOp::Unfold { input, .. }
            | IrOp::Cumsum { input, .. }
            | IrOp::Topk { input, .. }
            | IrOp::Triu { input, .. }
            | IrOp::Tril { input, .. }
            | IrOp::Roll { input, .. }
            | IrOp::Flip { input, .. }
            | IrOp::RepeatInterleave { input, .. } => f(*input),
            IrOp::AffineGrid { theta, .. } => f(*theta),
            IrOp::Binary { a, b, .. } | IrOp::Matmul { a, b } | IrOp::Kron { a, b } => {
                f(*a);
                f(*b);
            }
            IrOp::Cdist { x1, x2, .. } => {
                f(*x1);
                f(*x2);
            }
            IrOp::MaskedFill { input, mask, .. } => {
                f(*input);
                f(*mask);
            }
            IrOp::GroupedMm { a, b, offs, bias } => {
                f(*a);
                f(*b);
                if let Some(o) = offs {
                    f(*o);
                }
                if let Some(bi) = bias {
                    f(*bi);
                }
            }
            IrOp::ScaledGroupedMm {
                a,
                b,
                scale_a,
                scale_b,
                offs,
                bias,
            } => {
                f(*a);
                f(*b);
                f(*scale_a);
                f(*scale_b);
                if let Some(o) = offs {
                    f(*o);
                }
                if let Some(bi) = bias {
                    f(*bi);
                }
            }
            IrOp::RoPE { x, cos, sin } => {
                f(*x);
                f(*cos);
                f(*sin);
            }
            IrOp::LinearCrossEntropy {
                hidden,
                weight,
                bias,
                targets,
                ..
            } => {
                f(*hidden);
                f(*weight);
                if let Some(bi) = bias {
                    f(*bi);
                }
                f(*targets);
            }
            IrOp::MatmulEpilogue { lhs, rhs, bias, .. } => {
                f(*lhs);
                f(*rhs);
                if let Some(b) = bias {
                    f(*b);
                }
            }
            IrOp::RmsNorm { x, weight, .. } => {
                f(*x);
                f(*weight);
            }
            IrOp::LayerNorm {
                input,
                weight,
                bias,
                ..
            } => {
                f(*input);
                f(*weight);
                f(*bias);
            }
            IrOp::Embedding { weight, indices } => {
                f(*weight);
                f(*indices);
            }
            IrOp::Sdpa { q, k, v, .. } | IrOp::FlexAttention { q, k, v, .. } => {
                f(*q);
                f(*k);
                f(*v);
            }
            IrOp::CrossEntropy { logits, targets } => {
                f(*logits);
                f(*targets);
            }
            IrOp::Conv1d {
                input,
                weight,
                bias,
                ..
            }
            | IrOp::Conv2d {
                input,
                weight,
                bias,
                ..
            }
            | IrOp::Conv3d {
                input,
                weight,
                bias,
                ..
            }
            | IrOp::ConvTranspose1d {
                input,
                weight,
                bias,
                ..
            }
            | IrOp::ConvTranspose2d {
                input,
                weight,
                bias,
                ..
            }
            | IrOp::ConvTranspose3d {
                input,
                weight,
                bias,
                ..
            } => {
                f(*input);
                f(*weight);
                if let Some(b) = bias {
                    f(*b);
                }
            }
            IrOp::BatchNorm2d {
                input,
                weight,
                bias,
                running_mean,
                running_var,
                ..
            } => {
                f(*input);
                if let Some(w) = weight {
                    f(*w);
                }
                if let Some(b) = bias {
                    f(*b);
                }
                if let Some(rm) = running_mean {
                    f(*rm);
                }
                if let Some(rv) = running_var {
                    f(*rv);
                }
            }
            IrOp::GroupNorm {
                input,
                weight,
                bias,
                ..
            }
            | IrOp::InstanceNorm {
                input,
                weight,
                bias,
                ..
            } => {
                f(*input);
                if let Some(w) = weight {
                    f(*w);
                }
                if let Some(b) = bias {
                    f(*b);
                }
            }
            IrOp::Where { condition, x, y } => {
                f(*condition);
                f(*x);
                f(*y);
            }
            IrOp::Gather { input, index, .. } | IrOp::IndexSelect { input, index, .. } => {
                f(*input);
                f(*index);
            }
            IrOp::ScatterAdd {
                input, index, src, ..
            } => {
                f(*input);
                f(*index);
                f(*src);
            }
            IrOp::MseLoss { input, target }
            | IrOp::BceWithLogitsLoss { input, target }
            | IrOp::KlDivLoss { input, target, .. } => {
                f(*input);
                f(*target);
            }
            IrOp::GridSample { input, grid, .. } => {
                f(*input);
                f(*grid);
            }
            IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                ..
            }
            | IrOp::Addcdiv {
                input,
                tensor1,
                tensor2,
                ..
            } => {
                f(*input);
                f(*tensor1);
                f(*tensor2);
            }
            IrOp::FusedChain { inputs, .. }
            | IrOp::Cat { inputs, .. }
            | IrOp::Stack { inputs, .. } => {
                for &inp in inputs {
                    f(inp);
                }
            }
        }
    }

    /// Returns a cloned [`IrOp`] with every operand [`ValueId`] rewritten by `map`.
    pub fn remap_operands<F: FnMut(ValueId) -> ValueId>(&self, mut map: F) -> IrOp {
        match self {
            IrOp::Input(slot) => IrOp::Input(*slot),
            IrOp::Unary { op, x } => IrOp::Unary {
                op: *op,
                x: map(*x),
            },
            IrOp::Binary { op, a, b } => IrOp::Binary {
                op: *op,
                a: map(*a),
                b: map(*b),
            },
            IrOp::FusedChain { steps, inputs } => IrOp::FusedChain {
                steps: steps.clone(),
                inputs: inputs.iter().map(|&id| map(id)).collect(),
            },
            IrOp::Matmul { a, b } => IrOp::Matmul {
                a: map(*a),
                b: map(*b),
            },
            IrOp::MatmulEpilogue {
                lhs,
                rhs,
                bias,
                activation,
            } => IrOp::MatmulEpilogue {
                lhs: map(*lhs),
                rhs: map(*rhs),
                bias: bias.map(&mut map),
                activation: *activation,
            },
            IrOp::RmsNorm { x, weight, eps } => IrOp::RmsNorm {
                x: map(*x),
                weight: map(*weight),
                eps: *eps,
            },
            IrOp::LayerNorm {
                input,
                weight,
                bias,
                eps,
            } => IrOp::LayerNorm {
                input: map(*input),
                weight: map(*weight),
                bias: map(*bias),
                eps: *eps,
            },
            IrOp::Softmax { x, dim } => IrOp::Softmax {
                x: map(*x),
                dim: *dim,
            },
            IrOp::Reshape {
                input,
                target_shape,
            } => IrOp::Reshape {
                input: map(*input),
                target_shape: target_shape.clone(),
            },
            IrOp::Transpose { input, dim0, dim1 } => IrOp::Transpose {
                input: map(*input),
                dim0: *dim0,
                dim1: *dim1,
            },
            IrOp::Reduce {
                op,
                input,
                dims,
                keepdim,
            } => IrOp::Reduce {
                op: *op,
                input: map(*input),
                dims: dims.clone(),
                keepdim: *keepdim,
            },
            IrOp::Embedding { weight, indices } => IrOp::Embedding {
                weight: map(*weight),
                indices: map(*indices),
            },
            IrOp::Sdpa {
                q,
                k,
                v,
                is_causal,
                enable_gqa,
            } => IrOp::Sdpa {
                q: map(*q),
                k: map(*k),
                v: map(*v),
                is_causal: *is_causal,
                enable_gqa: *enable_gqa,
            },
            IrOp::CrossEntropy { logits, targets } => IrOp::CrossEntropy {
                logits: map(*logits),
                targets: map(*targets),
            },
            IrOp::Conv1d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => IrOp::Conv1d {
                input: map(*input),
                weight: map(*weight),
                bias: bias.map(&mut map),
                stride: *stride,
                padding: *padding,
                dilation: *dilation,
                groups: *groups,
            },
            IrOp::Conv2d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => IrOp::Conv2d {
                input: map(*input),
                weight: map(*weight),
                bias: bias.map(&mut map),
                stride: *stride,
                padding: *padding,
                dilation: *dilation,
                groups: *groups,
            },
            IrOp::MaxPool2d {
                input,
                kernel_size,
                stride,
                padding,
            } => IrOp::MaxPool2d {
                input: map(*input),
                kernel_size: *kernel_size,
                stride: *stride,
                padding: *padding,
            },
            IrOp::AvgPool2d {
                input,
                kernel_size,
                stride,
                padding,
            } => IrOp::AvgPool2d {
                input: map(*input),
                kernel_size: *kernel_size,
                stride: *stride,
                padding: *padding,
            },
            IrOp::AdaptiveAvgPool2d { input, output_size } => IrOp::AdaptiveAvgPool2d {
                input: map(*input),
                output_size: *output_size,
            },
            IrOp::BatchNorm2d {
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
            } => IrOp::BatchNorm2d {
                input: map(*input),
                weight: weight.map(&mut map),
                bias: bias.map(&mut map),
                running_mean: running_mean.map(&mut map),
                running_var: running_var.map(&mut map),
                training: *training,
                momentum: *momentum,
                eps: *eps,
            },
            IrOp::GroupNorm {
                input,
                weight,
                bias,
                num_groups,
                eps,
            } => IrOp::GroupNorm {
                input: map(*input),
                weight: weight.map(&mut map),
                bias: bias.map(&mut map),
                num_groups: *num_groups,
                eps: *eps,
            },
            IrOp::Pad {
                input,
                pad,
                mode,
                value,
            } => IrOp::Pad {
                input: map(*input),
                pad: pad.clone(),
                mode: *mode,
                value: *value,
            },
            IrOp::Clamp { input, min, max } => IrOp::Clamp {
                input: map(*input),
                min: *min,
                max: *max,
            },
            IrOp::Where { condition, x, y } => IrOp::Where {
                condition: map(*condition),
                x: map(*x),
                y: map(*y),
            },
            IrOp::Gather { input, dim, index } => IrOp::Gather {
                input: map(*input),
                dim: *dim,
                index: map(*index),
            },
            IrOp::IndexSelect { input, dim, index } => IrOp::IndexSelect {
                input: map(*input),
                dim: *dim,
                index: map(*index),
            },
            IrOp::LeakyRelu { x, negative_slope } => IrOp::LeakyRelu {
                x: map(*x),
                negative_slope: *negative_slope,
            },
            IrOp::Elu { x, alpha } => IrOp::Elu {
                x: map(*x),
                alpha: *alpha,
            },
            IrOp::Selu { x } => IrOp::Selu { x: map(*x) },
            IrOp::Mish { x } => IrOp::Mish { x: map(*x) },
            IrOp::Hardswish { x } => IrOp::Hardswish { x: map(*x) },
            IrOp::Hardsigmoid { x } => IrOp::Hardsigmoid { x: map(*x) },
            IrOp::Softplus { x, beta, threshold } => IrOp::Softplus {
                x: map(*x),
                beta: *beta,
                threshold: *threshold,
            },
            IrOp::MseLoss { input, target } => IrOp::MseLoss {
                input: map(*input),
                target: map(*target),
            },
            IrOp::BceWithLogitsLoss { input, target } => IrOp::BceWithLogitsLoss {
                input: map(*input),
                target: map(*target),
            },
            IrOp::KlDivLoss {
                input,
                target,
                batchmean,
                log_target,
            } => IrOp::KlDivLoss {
                input: map(*input),
                target: map(*target),
                batchmean: *batchmean,
                log_target: *log_target,
            },
            IrOp::Permute { input, dims } => IrOp::Permute {
                input: map(*input),
                dims: dims.clone(),
            },
            IrOp::Slice {
                input,
                dim,
                start,
                end,
                step,
            } => IrOp::Slice {
                input: map(*input),
                dim: *dim,
                start: *start,
                end: *end,
                step: *step,
            },
            IrOp::Select { input, dim, index } => IrOp::Select {
                input: map(*input),
                dim: *dim,
                index: *index,
            },
            IrOp::Unsqueeze { input, dim } => IrOp::Unsqueeze {
                input: map(*input),
                dim: *dim,
            },
            IrOp::Squeeze { input, dim } => IrOp::Squeeze {
                input: map(*input),
                dim: *dim,
            },
            IrOp::Cat { inputs, dim } => IrOp::Cat {
                inputs: inputs.iter().map(|&id| map(id)).collect(),
                dim: *dim,
            },
            IrOp::Stack { inputs, dim } => IrOp::Stack {
                inputs: inputs.iter().map(|&id| map(id)).collect(),
                dim: *dim,
            },
            IrOp::LogSoftmax { input, dim } => IrOp::LogSoftmax {
                input: map(*input),
                dim: *dim,
            },
            IrOp::LogSumExp {
                input,
                dims,
                keepdim,
            } => IrOp::LogSumExp {
                input: map(*input),
                dims: dims.clone(),
                keepdim: *keepdim,
            },
            IrOp::Amax {
                input,
                dims,
                keepdim,
            } => IrOp::Amax {
                input: map(*input),
                dims: dims.clone(),
                keepdim: *keepdim,
            },
            IrOp::Amin {
                input,
                dims,
                keepdim,
            } => IrOp::Amin {
                input: map(*input),
                dims: dims.clone(),
                keepdim: *keepdim,
            },
            IrOp::Conv3d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            } => IrOp::Conv3d {
                input: map(*input),
                weight: map(*weight),
                bias: bias.map(&mut map),
                stride: *stride,
                padding: *padding,
                dilation: *dilation,
                groups: *groups,
            },
            IrOp::Interpolate {
                input,
                out_h,
                out_w,
                mode,
                align_corners,
            } => IrOp::Interpolate {
                input: map(*input),
                out_h: *out_h,
                out_w: *out_w,
                mode: *mode,
                align_corners: *align_corners,
            },
            IrOp::GridSample {
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            } => IrOp::GridSample {
                input: map(*input),
                grid: map(*grid),
                mode: *mode,
                padding_mode: *padding_mode,
                align_corners: *align_corners,
            },
            IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                value,
            } => IrOp::Addcmul {
                input: map(*input),
                tensor1: map(*tensor1),
                tensor2: map(*tensor2),
                value: *value,
            },
            IrOp::GroupedMm { a, b, offs, bias } => IrOp::GroupedMm {
                a: map(*a),
                b: map(*b),
                offs: offs.map(&mut map),
                bias: bias.map(&mut map),
            },
            IrOp::ScaledGroupedMm {
                a,
                b,
                scale_a,
                scale_b,
                offs,
                bias,
            } => IrOp::ScaledGroupedMm {
                a: map(*a),
                b: map(*b),
                scale_a: map(*scale_a),
                scale_b: map(*scale_b),
                offs: offs.map(&mut map),
                bias: bias.map(&mut map),
            },
            IrOp::RoPE { x, cos, sin } => IrOp::RoPE {
                x: map(*x),
                cos: map(*cos),
                sin: map(*sin),
            },
            IrOp::LinearCrossEntropy {
                hidden,
                weight,
                bias,
                targets,
                ignore_index,
                label_smoothing,
            } => IrOp::LinearCrossEntropy {
                hidden: map(*hidden),
                weight: map(*weight),
                bias: bias.map(&mut map),
                targets: map(*targets),
                ignore_index: *ignore_index,
                label_smoothing: *label_smoothing,
            },
            IrOp::FlexAttention {
                q,
                k,
                v,
                score_mod_code,
                param,
                window,
                enable_gqa,
            } => IrOp::FlexAttention {
                q: map(*q),
                k: map(*k),
                v: map(*v),
                score_mod_code: *score_mod_code,
                param: *param,
                window: *window,
                enable_gqa: *enable_gqa,
            },
            IrOp::ConvTranspose1d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            } => IrOp::ConvTranspose1d {
                input: map(*input),
                weight: map(*weight),
                bias: bias.map(&mut map),
                stride: *stride,
                padding: *padding,
                output_padding: *output_padding,
                dilation: *dilation,
                groups: *groups,
            },
            IrOp::ConvTranspose2d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            } => IrOp::ConvTranspose2d {
                input: map(*input),
                weight: map(*weight),
                bias: bias.map(&mut map),
                stride: *stride,
                padding: *padding,
                output_padding: *output_padding,
                dilation: *dilation,
                groups: *groups,
            },
            IrOp::ConvTranspose3d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            } => IrOp::ConvTranspose3d {
                input: map(*input),
                weight: map(*weight),
                bias: bias.map(&mut map),
                stride: *stride,
                padding: *padding,
                output_padding: *output_padding,
                dilation: *dilation,
                groups: *groups,
            },
            IrOp::InstanceNorm {
                input,
                weight,
                bias,
                eps,
            } => IrOp::InstanceNorm {
                input: map(*input),
                weight: weight.map(&mut map),
                bias: bias.map(&mut map),
                eps: *eps,
            },
            IrOp::AdaptiveMaxPool2d { input, output_size } => IrOp::AdaptiveMaxPool2d {
                input: map(*input),
                output_size: *output_size,
            },
            IrOp::AffineGrid {
                theta,
                size,
                align_corners,
            } => IrOp::AffineGrid {
                theta: map(*theta),
                size: size.clone(),
                align_corners: *align_corners,
            },
            IrOp::Cdist { x1, x2, p } => IrOp::Cdist {
                x1: map(*x1),
                x2: map(*x2),
                p: *p,
            },
            IrOp::Kron { a, b } => IrOp::Kron {
                a: map(*a),
                b: map(*b),
            },
            IrOp::Unfold {
                input,
                dim,
                size,
                step,
            } => IrOp::Unfold {
                input: map(*input),
                dim: *dim,
                size: *size,
                step: *step,
            },
            IrOp::Cumsum { input, dim } => IrOp::Cumsum {
                input: map(*input),
                dim: *dim,
            },
            IrOp::Topk {
                input,
                k,
                dim,
                largest,
            } => IrOp::Topk {
                input: map(*input),
                k: *k,
                dim: *dim,
                largest: *largest,
            },
            IrOp::ScatterAdd {
                input,
                dim,
                index,
                src,
            } => IrOp::ScatterAdd {
                input: map(*input),
                dim: *dim,
                index: map(*index),
                src: map(*src),
            },
            IrOp::Triu { input, diagonal } => IrOp::Triu {
                input: map(*input),
                diagonal: *diagonal,
            },
            IrOp::Tril { input, diagonal } => IrOp::Tril {
                input: map(*input),
                diagonal: *diagonal,
            },
            IrOp::MaskedFill { input, mask, value } => IrOp::MaskedFill {
                input: map(*input),
                mask: map(*mask),
                value: *value,
            },
            IrOp::Roll {
                input,
                shifts,
                dims,
            } => IrOp::Roll {
                input: map(*input),
                shifts: shifts.clone(),
                dims: dims.clone(),
            },
            IrOp::Flip { input, dims } => IrOp::Flip {
                input: map(*input),
                dims: dims.clone(),
            },
            IrOp::RepeatInterleave {
                input,
                repeats,
                dim,
            } => IrOp::RepeatInterleave {
                input: map(*input),
                repeats: *repeats,
                dim: *dim,
            },
            IrOp::Addcdiv {
                input,
                tensor1,
                tensor2,
                value,
            } => IrOp::Addcdiv {
                input: map(*input),
                tensor1: map(*tensor1),
                tensor2: map(*tensor2),
                value: *value,
            },
        }
    }

    /// Returns all input [`ValueId`]s consumed by this operation in operand order.
    pub fn inputs(&self) -> Vec<ValueId> {
        let mut out = Vec::new();
        self.for_each_operand(|id| out.push(id));
        out
    }
}

/// Single SSA node carrying its value id, operation, static/example output shape, and scalar dtype.
#[derive(Debug, Clone)]
pub struct IrNode {
    pub id: ValueId,
    pub op: IrOp,
    pub shape: Shape,
    pub dtype: DType,
}

impl IrNode {
    /// Byte size required to materialize this node's output tensor.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.shape.numel().saturating_mul(self.dtype.byte_size())
    }

    /// Returns true if this node represents an external graph input.
    #[inline]
    pub fn is_input(&self) -> bool {
        matches!(self.op, IrOp::Input(_))
    }

    /// Invokes `f` with every [`ValueId`] consumed by this node.
    #[inline]
    pub fn for_each_operand<F: FnMut(ValueId)>(&self, f: F) {
        self.op.for_each_operand(f);
    }
}

/// Immutable, validated topological SSA computation graph supporting single or multiple outputs
/// and optional symbolic input dimension metadata.
#[derive(Debug, Clone)]
pub struct IrGraph {
    pub nodes: Vec<IrNode>,
    pub input_ids: Vec<ValueId>,
    /// Optional symbolic dimension annotations per input slot (`len == input_ids.len()`).
    pub input_sym_shapes: Vec<Option<Vec<SymDim>>>,
    /// Optional device metadata recorded per input slot (`len == input_ids.len()`).
    pub input_devices: Vec<Option<Device>>,
    /// Primary graph output value id (always equal to `outputs[0]` when `outputs` is non-empty).
    pub output: ValueId,
    /// All graph output value ids (contains `[output]` for single-output graphs).
    pub outputs: Vec<ValueId>,
}

impl IrGraph {
    /// Returns all nodes in topological execution order.
    #[inline]
    pub fn nodes(&self) -> &[IrNode] {
        &self.nodes
    }

    /// Looks up a node by its SSA [`ValueId`].
    #[inline]
    pub fn node(&self, id: ValueId) -> Option<&IrNode> {
        self.nodes.get(id)
    }

    /// Number of positional graph inputs.
    #[inline]
    pub fn num_inputs(&self) -> usize {
        self.input_ids.len()
    }

    /// Primary output value id of the graph.
    #[inline]
    pub fn output(&self) -> ValueId {
        self.output
    }

    /// All output value ids of the graph.
    #[inline]
    pub fn outputs(&self) -> &[ValueId] {
        if self.outputs.is_empty() {
            std::slice::from_ref(&self.output)
        } else {
            &self.outputs
        }
    }

    /// Optional symbolic shape specification for input slot `slot`.
    #[inline]
    pub fn input_sym_shape(&self, slot: usize) -> Option<&[SymDim]> {
        self.input_sym_shapes.get(slot).and_then(|s| s.as_deref())
    }

    /// Optional recorded device for input slot `slot`.
    #[inline]
    pub fn input_device(&self, slot: usize) -> Option<Device> {
        self.input_devices.get(slot).copied().flatten()
    }

    /// Returns `true` if any input carries symbolic dimension annotations.
    pub fn has_symbolic_inputs(&self) -> bool {
        self.input_sym_shapes.iter().any(|spec| {
            spec.as_ref()
                .is_some_and(|dims| dims.iter().any(|d| matches!(d, SymDim::Symbolic(_))))
        })
    }
}

/// Fluent builder for constructing validated SSA [`IrGraph`] instances.
#[derive(Debug, Default)]
pub struct GraphBuilder {
    nodes: Vec<IrNode>,
    input_ids: Vec<ValueId>,
    input_sym_shapes: Vec<Option<Vec<SymDim>>>,
    input_devices: Vec<Option<Device>>,
    deferred_error: Option<FireError>,
}

impl GraphBuilder {
    /// Creates an empty graph builder.
    pub fn new() -> Self {
        Self::default()
    }

    /// Looks up an already-recorded node by [`ValueId`].
    #[inline]
    pub fn node(&self, id: ValueId) -> Option<&IrNode> {
        self.nodes.get(id)
    }

    /// Declares a new positional graph input with static `shape` and `dtype`.
    pub fn input(&mut self, shape: Shape, dtype: DType) -> ValueId {
        let id = self.nodes.len();
        let input_slot = self.input_ids.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Input(input_slot),
            shape,
            dtype,
        });
        self.input_ids.push(id);
        self.input_sym_shapes.push(None);
        self.input_devices.push(None);
        id
    }

    /// Declares a positional graph input with symbolic dimension metadata (`shape`),
    /// validated against `concrete_example`, along with its `dtype` and `device`.
    pub fn input_sym(
        &mut self,
        shape: &[SymDim],
        concrete_example: Shape,
        dtype: DType,
        device: Device,
    ) -> FireResult<ValueId> {
        if shape.len() != concrete_example.rank() {
            return Err(FireError::ShapeMismatch(format!(
                "Symbolic shape rank {} does not match concrete example shape {}",
                shape.len(),
                concrete_example
            )));
        }
        let mut local_bindings: HashMap<&str, usize> = HashMap::new();
        for (axis, (sym, &actual)) in shape.iter().zip(concrete_example.dims()).enumerate() {
            match sym {
                SymDim::Static(expected) => {
                    if *expected != actual {
                        return Err(FireError::ShapeMismatch(format!(
                            "Symbolic input static dim at axis {axis} expects {expected}, got {actual}"
                        )));
                    }
                }
                SymDim::Symbolic(name) => {
                    if let Some(&prev) = local_bindings.get(name.as_str()) {
                        if prev != actual {
                            return Err(FireError::ShapeMismatch(format!(
                                "Symbolic dim '{name}' bound inconsistently: {prev} vs {actual}"
                            )));
                        }
                    } else {
                        local_bindings.insert(name.as_str(), actual);
                    }
                }
            }
        }
        let id = self.nodes.len();
        let input_slot = self.input_ids.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Input(input_slot),
            shape: concrete_example,
            dtype,
        });
        self.input_ids.push(id);
        self.input_sym_shapes.push(Some(shape.to_vec()));
        self.input_devices.push(Some(device));
        Ok(id)
    }

    /// Declares a positional graph input with concrete `shape`, `dtype`, and `device` metadata.
    pub(crate) fn input_with_device(
        &mut self,
        shape: Shape,
        dtype: DType,
        device: Device,
    ) -> ValueId {
        let id = self.nodes.len();
        let input_slot = self.input_ids.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Input(input_slot),
            shape,
            dtype,
        });
        self.input_ids.push(id);
        self.input_sym_shapes.push(None);
        self.input_devices.push(Some(device));
        id
    }

    /// Appends a pointwise unary operation node.
    pub fn unary(&mut self, op: UnaryOp, x: ValueId) -> ValueId {
        let id = self.nodes.len();
        let (shape, dtype) = match self.nodes.get(x) {
            Some(node) => (node.shape.clone(), node.dtype),
            None => {
                if self.deferred_error.is_none() {
                    self.deferred_error = Some(FireError::InvalidArgument(format!(
                        "Unary op references invalid ValueId {x}"
                    )));
                }
                (Shape::scalar(), DType::F32)
            }
        };
        self.nodes.push(IrNode {
            id,
            op: IrOp::Unary { op, x },
            shape,
            dtype,
        });
        id
    }

    /// Appends a pointwise binary operation node with broadcasting validation.
    pub fn binary(&mut self, op: BinaryOp, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = Shape::broadcast(&na.shape, &nb.shape)?;
        let dtype = DType::promote(na.dtype, nb.dtype);
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Binary { op, a, b },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D, 3D batched, or N-D broadcast matrix multiplication node.
    pub fn matmul(&mut self, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = infer_matmul_shape(&na.shape, &nb.shape)?;
        let dtype = DType::promote(na.dtype, nb.dtype);
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Matmul { a, b },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a fused matrix multiplication with optional bias and optional activation epilogue.
    pub fn matmul_epilogue(
        &mut self,
        lhs: ValueId,
        rhs: ValueId,
        bias: Option<ValueId>,
        activation: Option<UnaryOp>,
    ) -> FireResult<ValueId> {
        let nl = self.require_node(lhs)?;
        let nr = self.require_node(rhs)?;
        let mm_shape = infer_matmul_shape(&nl.shape, &nr.shape)?;
        let mut dtype = DType::promote(nl.dtype, nr.dtype);
        let out_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            dtype = DType::promote(dtype, nb.dtype);
            Shape::broadcast(&mm_shape, &nb.shape)?
        } else {
            mm_shape
        };
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::MatmulEpilogue {
                lhs,
                rhs,
                bias,
                activation,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an RMSNorm node over the last dimension of `x`.
    pub fn rms_norm(&mut self, x: ValueId, weight: ValueId, eps: f32) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        let nw = self.require_node(weight)?;
        let shape = infer_rms_norm_shape(&nx.shape, &nw.shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::RmsNorm { x, weight, eps },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a LayerNorm node over the last dimension of `input`.
    pub fn layer_norm(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: ValueId,
        eps: f32,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        let nb = self.require_node(bias)?;
        if nx.dtype != nw.dtype || nx.dtype != nb.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "LayerNorm dtype mismatch: {}, {}, {}",
                nx.dtype, nw.dtype, nb.dtype
            )));
        }
        let shape = infer_layer_norm_shape(&nx.shape, &nw.shape, &nb.shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::LayerNorm {
                input,
                weight,
                bias,
                eps,
            },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a softmax node along dimension `dim` (supports negative indexing).
    pub fn softmax(&mut self, x: ValueId, dim: isize) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        nx.shape.resolve_dim(dim)?;
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Softmax { x, dim },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a reshape node supporting at most one `-1` inferred dimension.
    pub fn reshape(&mut self, input: ValueId, target_shape: Vec<isize>) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = Shape::infer_dims(&target_shape, nx.shape.numel())?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Reshape {
                input,
                target_shape,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a zero-copy transpose node swapping `dim0` and `dim1`.
    pub fn transpose(&mut self, input: ValueId, dim0: isize, dim1: isize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_transpose_shape(&nx.shape, dim0, dim1)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Transpose { input, dim0, dim1 },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a single-axis, multi-axis, or global (`dims.is_empty()`) reduction node.
    pub fn reduce(
        &mut self,
        op: ReduceOp,
        input: ValueId,
        dims: Vec<isize>,
        keepdim: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Reduce requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let (out_shape, _) = infer_reduce_shape(&nx.shape, &dims, keepdim, op)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Reduce {
                op,
                input,
                dims,
                keepdim,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an embedding lookup node (`weight [V, D]`, `indices [...]`).
    pub fn embedding(&mut self, weight: ValueId, indices: ValueId) -> FireResult<ValueId> {
        let nw = self.require_node(weight)?;
        let ni = self.require_node(indices)?;
        if !nw.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Embedding weight must be floating-point, got {}",
                nw.dtype
            )));
        }
        if !matches!(ni.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "Embedding indices must be I32 or I64, got {}",
                ni.dtype
            )));
        }
        let out_shape = infer_embedding_shape(&nw.shape, &ni.shape)?;
        let dtype = nw.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Embedding { weight, indices },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a scaled dot-product attention node supporting causal masking and GQA.
    pub fn sdpa(
        &mut self,
        q: ValueId,
        k: ValueId,
        v: ValueId,
        is_causal: bool,
        enable_gqa: bool,
    ) -> FireResult<ValueId> {
        let nq = self.require_node(q)?;
        let nk = self.require_node(k)?;
        let nv = self.require_node(v)?;
        if nq.dtype != nk.dtype || nq.dtype != nv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "SDPA dtype mismatch: {}, {}, {}",
                nq.dtype, nk.dtype, nv.dtype
            )));
        }
        if !nq.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "SDPA requires floating-point dtype, got {}",
                nq.dtype
            )));
        }
        let out_shape = infer_sdpa_shape(&nq.shape, &nk.shape, &nv.shape, enable_gqa)?;
        let dtype = nq.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Sdpa {
                q,
                k,
                v,
                is_causal,
                enable_gqa,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a mean cross-entropy loss node (`logits [N, V]`, `targets [N]`).
    pub fn cross_entropy(&mut self, logits: ValueId, targets: ValueId) -> FireResult<ValueId> {
        let nl = self.require_node(logits)?;
        let nt = self.require_node(targets)?;
        if !nl.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropy logits must be floating-point, got {}",
                nl.dtype
            )));
        }
        if !matches!(nt.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "CrossEntropy targets must be I32 or I64, got {}",
                nt.dtype
            )));
        }
        let out_shape = infer_cross_entropy_shape(&nl.shape, &nt.shape)?;
        let dtype = nl.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::CrossEntropy { logits, targets },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 1D convolution node (`input [N, C_in, L]`, `weight [C_out, C_in/groups, K]`, optional `bias [C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv1d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Conv1d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Conv1d dtype mismatch: input {} vs weight {}",
                nx.dtype, nw.dtype
            )));
        }
        let bias_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            if nb.dtype != nx.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Conv1d bias dtype mismatch: expected {}, got {}",
                    nx.dtype, nb.dtype
                )));
            }
            Some(&nb.shape)
        } else {
            None
        };
        let out_shape = infer_conv1d_shape(
            &nx.shape, &nw.shape, bias_shape, stride, padding, dilation, groups,
        )?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Conv1d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D convolution node (`input [N, C_in, H, W]`, `weight [C_out, C_in/groups, KH, KW]`, optional `bias [C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Conv2d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Conv2d dtype mismatch: input {} vs weight {}",
                nx.dtype, nw.dtype
            )));
        }
        let bias_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            if nb.dtype != nx.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Conv2d bias dtype mismatch: expected {}, got {}",
                    nx.dtype, nb.dtype
                )));
            }
            Some(&nb.shape)
        } else {
            None
        };
        let out_shape = infer_conv2d_shape(
            &nx.shape, &nw.shape, bias_shape, stride, padding, dilation, groups,
        )?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Conv2d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D max pooling node over `[N, C, H, W]`.
    pub fn max_pool2d(
        &mut self,
        input: ValueId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "MaxPool2d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let out_shape = infer_pool2d_shape(&nx.shape, kernel_size, stride, padding, "MaxPool2d")?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::MaxPool2d {
                input,
                kernel_size,
                stride,
                padding,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D average pooling node over `[N, C, H, W]`.
    pub fn avg_pool2d(
        &mut self,
        input: ValueId,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "AvgPool2d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let out_shape = infer_pool2d_shape(&nx.shape, kernel_size, stride, padding, "AvgPool2d")?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::AvgPool2d {
                input,
                kernel_size,
                stride,
                padding,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D adaptive average pooling node targeting `[H_out, W_out]`.
    pub fn adaptive_avg_pool2d(
        &mut self,
        input: ValueId,
        output_size: [usize; 2],
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "AdaptiveAvgPool2d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let out_shape = infer_adaptive_avg_pool2d_shape(&nx.shape, output_size)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::AdaptiveAvgPool2d { input, output_size },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D batch normalization node over `[N, C, H, W]`.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm2d(
        &mut self,
        input: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        running_mean: Option<ValueId>,
        running_var: Option<ValueId>,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "BatchNorm2d requires floating-point input, got {}",
                nx.dtype
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d eps must be finite and >= 0, got {eps}"
            )));
        }
        if !momentum.is_finite() || !(0.0..=1.0).contains(&momentum) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d momentum must be in [0.0, 1.0], got {momentum}"
            )));
        }
        if !training && (running_mean.is_none() || running_var.is_none()) {
            return Err(FireError::InvalidArgument(
                "BatchNorm2d in eval mode (training=false) requires running_mean and running_var"
                    .into(),
            ));
        }
        let x_shape = nx.shape.clone();
        let x_dtype = nx.dtype;
        let acc_dtype = norm_acc_dtype(x_dtype);
        if x_shape.rank() != 4 {
            return Err(FireError::ShapeMismatch(format!(
                "BatchNorm2d expects 4D [N, C, H, W] input, got {x_shape}"
            )));
        }
        let c = x_shape.dims()[1];
        for (label, opt_id) in [
            ("weight", weight),
            ("bias", bias),
            ("running_mean", running_mean),
            ("running_var", running_var),
        ] {
            if let Some(pid) = opt_id {
                let np = self.require_node(pid)?;
                validate_norm_param_node("BatchNorm2d", label, np, c, x_dtype, acc_dtype)?;
            }
        }
        let m = x_shape.dims()[0]
            .saturating_mul(x_shape.dims()[2])
            .saturating_mul(x_shape.dims()[3]);
        if training && (c == 0 || m == 0 || (m <= 1 && running_var.is_some())) {
            return Err(FireError::InvalidArgument(format!(
                "BatchNorm2d requires C > 0 and sufficient batch elements during training, got {x_shape}"
            )));
        }
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::BatchNorm2d {
                input,
                weight,
                bias,
                running_mean,
                running_var,
                training,
                momentum,
                eps,
            },
            shape: x_shape,
            dtype: x_dtype,
        });
        Ok(id)
    }

    /// Appends a Group Normalization node over `[N, C, ...]`.
    pub fn group_norm(
        &mut self,
        input: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        num_groups: usize,
        eps: f32,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "GroupNorm requires floating-point input, got {}",
                nx.dtype
            )));
        }
        if num_groups == 0 {
            return Err(FireError::InvalidArgument(
                "GroupNorm num_groups must be > 0".into(),
            ));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "GroupNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let x_shape = nx.shape.clone();
        let x_dtype = nx.dtype;
        let acc_dtype = norm_acc_dtype(x_dtype);
        if x_shape.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "GroupNorm expects rank >= 2 input [N, C, ...], got {x_shape}"
            )));
        }
        let c = x_shape.dims()[1];
        if c == 0 || !c.is_multiple_of(num_groups) {
            return Err(FireError::InvalidArgument(format!(
                "GroupNorm num_channels ({c}) must be > 0 and divisible by num_groups ({num_groups})"
            )));
        }
        for (label, opt_id) in [("weight", weight), ("bias", bias)] {
            if let Some(pid) = opt_id {
                let np = self.require_node(pid)?;
                validate_norm_param_node("GroupNorm", label, np, c, x_dtype, acc_dtype)?;
            }
        }
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::GroupNorm {
                input,
                weight,
                bias,
                num_groups,
                eps,
            },
            shape: x_shape,
            dtype: x_dtype,
        });
        Ok(id)
    }

    /// Appends an N-D padding node with last-dim-first `(left, right, ...)` pairs and `mode`.
    pub fn pad(
        &mut self,
        input: ValueId,
        pad: Vec<isize>,
        mode: IrPadMode,
        value: f64,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Pad({mode:?}) requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let out_shape = infer_pad_shape(&nx.shape, &pad, mode)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Pad {
                input,
                pad,
                mode,
                value,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an elementwise clamp node restricting values to `[min, max]`.
    pub fn clamp(
        &mut self,
        input: ValueId,
        min: Option<f64>,
        max: Option<f64>,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Clamp requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if min.is_none() && max.is_none() {
            return Err(FireError::InvalidArgument(
                "Clamp requires at least one of min or max".into(),
            ));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Clamp { input, min, max },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a broadcasted ternary selection node `condition ? x : y`.
    pub fn where_cond(
        &mut self,
        condition: ValueId,
        x: ValueId,
        y: ValueId,
    ) -> FireResult<ValueId> {
        let nc = self.require_node(condition)?;
        let nx = self.require_node(x)?;
        let ny = self.require_node(y)?;
        if nc.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "Where condition must be Bool, got {}",
                nc.dtype
            )));
        }
        if nx.dtype != ny.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Where branch dtype mismatch: {} vs {}",
                nx.dtype, ny.dtype
            )));
        }
        let xy_shape = Shape::broadcast(&nx.shape, &ny.shape)?;
        let out_shape = Shape::broadcast(&nc.shape, &xy_shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Where { condition, x, y },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a gather node along `dim` using same-rank integer `index`.
    pub fn gather(&mut self, input: ValueId, dim: isize, index: ValueId) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let ni = self.require_node(index)?;
        if !matches!(ni.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "Gather index must be I32 or I64, got {}",
                ni.dtype
            )));
        }
        let out_shape = infer_gather_shape(&nx.shape, dim, &ni.shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Gather { input, dim, index },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an `index_select` node along `dim` using 1-D integer `index`.
    pub fn index_select(
        &mut self,
        input: ValueId,
        dim: isize,
        index: ValueId,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let ni = self.require_node(index)?;
        if !matches!(ni.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "IndexSelect index must be I32 or I64, got {}",
                ni.dtype
            )));
        }
        let out_shape = infer_index_select_shape(&nx.shape, dim, &ni.shape)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::IndexSelect { input, dim, index },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    fn push_float_same_shape_op(
        &mut self,
        x: ValueId,
        op_name: &str,
        op: IrOp,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name} requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op,
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a LeakyReLU activation node (`x > 0 ? x : negative_slope * x`).
    pub fn leaky_relu(&mut self, x: ValueId, negative_slope: f64) -> FireResult<ValueId> {
        self.push_float_same_shape_op(x, "LeakyRelu", IrOp::LeakyRelu { x, negative_slope })
    }

    /// Appends an ELU activation node (`x > 0 ? x : alpha * (exp(x) - 1)`).
    pub fn elu(&mut self, x: ValueId, alpha: f64) -> FireResult<ValueId> {
        self.push_float_same_shape_op(x, "Elu", IrOp::Elu { x, alpha })
    }

    /// Appends a SELU activation node.
    pub fn selu(&mut self, x: ValueId) -> FireResult<ValueId> {
        self.push_float_same_shape_op(x, "Selu", IrOp::Selu { x })
    }

    /// Appends a Mish activation node (`x * tanh(softplus(x))`).
    pub fn mish(&mut self, x: ValueId) -> FireResult<ValueId> {
        self.push_float_same_shape_op(x, "Mish", IrOp::Mish { x })
    }

    /// Appends a Hardswish activation node.
    pub fn hardswish(&mut self, x: ValueId) -> FireResult<ValueId> {
        self.push_float_same_shape_op(x, "Hardswish", IrOp::Hardswish { x })
    }

    /// Appends a Hardsigmoid activation node.
    pub fn hardsigmoid(&mut self, x: ValueId) -> FireResult<ValueId> {
        self.push_float_same_shape_op(x, "Hardsigmoid", IrOp::Hardsigmoid { x })
    }

    /// Appends a numerically stable Softplus activation node.
    pub fn softplus(&mut self, x: ValueId, beta: f64, threshold: f64) -> FireResult<ValueId> {
        if !beta.is_finite() || beta == 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "Softplus beta must be finite and non-zero, got {beta}"
            )));
        }
        if !threshold.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Softplus threshold must be finite, got {threshold}"
            )));
        }
        self.push_float_same_shape_op(x, "Softplus", IrOp::Softplus { x, beta, threshold })
    }

    fn push_float_scalar_loss_op(
        &mut self,
        input: ValueId,
        target: ValueId,
        op_name: &str,
        op: IrOp,
    ) -> FireResult<ValueId> {
        let ni = self.require_node(input)?;
        let nt = self.require_node(target)?;
        if !ni.dtype.is_floating_point() || !nt.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op_name} requires floating-point input and target, got {} and {}",
                ni.dtype, nt.dtype
            )));
        }
        let _ = Shape::broadcast(&ni.shape, &nt.shape)?;
        let dtype = DType::promote(ni.dtype, nt.dtype);
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op,
            shape: Shape::scalar(),
            dtype,
        });
        Ok(id)
    }

    /// Appends a mean squared error loss node `mean((input - target)^2)`.
    pub fn mse_loss(&mut self, input: ValueId, target: ValueId) -> FireResult<ValueId> {
        self.push_float_scalar_loss_op(input, target, "MseLoss", IrOp::MseLoss { input, target })
    }

    /// Appends a numerically stable binary cross-entropy with logits loss node (mean reduction).
    pub fn bce_with_logits_loss(&mut self, input: ValueId, target: ValueId) -> FireResult<ValueId> {
        self.push_float_scalar_loss_op(
            input,
            target,
            "BceWithLogitsLoss",
            IrOp::BceWithLogitsLoss { input, target },
        )
    }

    /// Appends a Kullback-Leibler divergence loss node (`batchmean` or elementwise `mean`).
    pub fn kl_div_loss(
        &mut self,
        input: ValueId,
        target: ValueId,
        batchmean: bool,
        log_target: bool,
    ) -> FireResult<ValueId> {
        if batchmean {
            let ni = self.require_node(input)?;
            if ni.shape.rank() == 0 {
                return Err(FireError::InvalidArgument(
                    "KlDivLoss with batchmean=true requires input rank >= 1".into(),
                ));
            }
        }
        self.push_float_scalar_loss_op(
            input,
            target,
            "KlDivLoss",
            IrOp::KlDivLoss {
                input,
                target,
                batchmean,
                log_target,
            },
        )
    }

    /// Appends a dimension permutation node (`Tensor::permute`).
    pub fn permute(&mut self, input: ValueId, dims: Vec<usize>) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_permute_shape(&nx.shape, &dims)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Permute { input, dims },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a strided slice node along `dim` over `[start, end)` with positive `step`.
    pub fn slice(
        &mut self,
        input: ValueId,
        dim: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_slice_shape(&nx.shape, dim, start, end, step)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Slice {
                input,
                dim,
                start,
                end,
                step,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a dimension-removing index select node (`Tensor::select`).
    pub fn select(&mut self, input: ValueId, dim: usize, index: usize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_select_shape(&nx.shape, dim, index)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Select { input, dim, index },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an axis-inserting unsqueeze node at `dim` (`Tensor::unsqueeze`).
    pub fn unsqueeze(&mut self, input: ValueId, dim: usize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_unsqueeze_shape(&nx.shape, dim)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Unsqueeze { input, dim },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a squeeze node removing axis `dim` (if size 1) or all size-1 axes when `None`.
    pub fn squeeze(&mut self, input: ValueId, dim: Option<usize>) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_squeeze_shape(&nx.shape, dim)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Squeeze { input, dim },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a concatenation node joining `inputs` along existing axis `dim`.
    pub fn cat(&mut self, inputs: Vec<ValueId>, dim: usize) -> FireResult<ValueId> {
        let Some(&first_id) = inputs.first() else {
            return Err(FireError::InvalidArgument(
                "Cat requires at least one input".into(),
            ));
        };
        let n0 = self.require_node(first_id)?;
        let rank = n0.shape.rank();
        if rank == 0 {
            return Err(FireError::InvalidArgument(
                "Cat cannot concatenate 0-D scalar tensors".into(),
            ));
        }
        if dim >= rank {
            return Err(FireError::InvalidArgument(format!(
                "Cat dim {dim} out of range for shape {}",
                n0.shape
            )));
        }
        let dtype = n0.dtype;
        let ref_dims = n0.shape.dims().to_vec();

        let mut axis_total = 0usize;
        for &inp_id in &inputs {
            let ni = self.require_node(inp_id)?;
            if ni.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Cat dtype mismatch: expected {dtype}, got {}",
                    ni.dtype
                )));
            }
            if ni.shape.rank() != rank {
                return Err(FireError::ShapeMismatch(format!(
                    "Cat rank mismatch: expected {rank}, got {}",
                    ni.shape.rank()
                )));
            }
            for (axis, (&expected, &actual)) in ref_dims.iter().zip(ni.shape.dims()).enumerate() {
                if axis != dim && expected != actual {
                    return Err(FireError::ShapeMismatch(format!(
                        "Cat size mismatch at dim {axis}: expected {expected}, got {actual}"
                    )));
                }
            }
            axis_total = axis_total
                .checked_add(ni.shape.dims()[dim])
                .ok_or_else(|| FireError::InvalidArgument("Cat output dim overflow".into()))?;
        }
        let mut out_dims = ref_dims;
        out_dims[dim] = axis_total;
        let out_shape = Shape::try_new(&out_dims)?;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Cat { inputs, dim },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a stack node joining equal-shaped `inputs` along new axis `dim`.
    pub fn stack(&mut self, inputs: Vec<ValueId>, dim: usize) -> FireResult<ValueId> {
        let Some(&first_id) = inputs.first() else {
            return Err(FireError::InvalidArgument(
                "Stack requires at least one input".into(),
            ));
        };
        let n0 = self.require_node(first_id)?;
        let rank = n0.shape.rank();
        if dim > rank {
            return Err(FireError::InvalidArgument(format!(
                "Stack dim {dim} out of range for shape {} (expected 0..={rank})",
                n0.shape
            )));
        }
        let dtype = n0.dtype;
        let ref_shape = n0.shape.clone();
        for &inp_id in &inputs[1..] {
            let ni = self.require_node(inp_id)?;
            if ni.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Stack dtype mismatch: expected {dtype}, got {}",
                    ni.dtype
                )));
            }
            if ni.shape != ref_shape {
                return Err(FireError::ShapeMismatch(format!(
                    "Stack shape mismatch: expected {ref_shape}, got {}",
                    ni.shape
                )));
            }
        }
        let mut out_dims = Vec::with_capacity(rank + 1);
        out_dims.extend_from_slice(&ref_shape.dims()[..dim]);
        out_dims.push(inputs.len());
        out_dims.extend_from_slice(&ref_shape.dims()[dim..]);
        let out_shape = Shape::try_new(&out_dims)?;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Stack { inputs, dim },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a numerically stable `log_softmax` node along `dim`.
    pub fn log_softmax(&mut self, input: ValueId, dim: usize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "LogSoftmax requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.shape.rank() == 0 || dim >= nx.shape.rank() {
            return Err(FireError::InvalidArgument(format!(
                "LogSoftmax dim {dim} out of range for shape {}",
                nx.shape
            )));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::LogSoftmax { input, dim },
            shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a numerically stable `logsumexp` reduction node over `dims` (empty = all axes).
    pub fn logsumexp(
        &mut self,
        input: ValueId,
        dims: Vec<usize>,
        keepdim: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "LogSumExp requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let (out_shape, _) = infer_usize_reduce_shape(&nx.shape, &dims, keepdim, "LogSumExp")?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::LogSumExp {
                input,
                dims,
                keepdim,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an elementwise maximum reduction node over `dims` (empty = all axes).
    pub fn amax(&mut self, input: ValueId, dims: Vec<usize>, keepdim: bool) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Amax requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let (out_shape, _) = infer_usize_reduce_shape(&nx.shape, &dims, keepdim, "Amax")?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Amax {
                input,
                dims,
                keepdim,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends an elementwise minimum reduction node over `dims` (empty = all axes).
    pub fn amin(&mut self, input: ValueId, dims: Vec<usize>, keepdim: bool) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Amin requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let (out_shape, _) = infer_usize_reduce_shape(&nx.shape, &dims, keepdim, "Amin")?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Amin {
                input,
                dims,
                keepdim,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 3D convolution node (`input [N, C_in, D, H, W]`, `weight [C_out, C_in/groups, KD, KH, KW]`, optional `bias [C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Conv3d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Conv3d dtype mismatch: input {} vs weight {}",
                nx.dtype, nw.dtype
            )));
        }
        let bias_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            if nb.dtype != nx.dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "Conv3d bias dtype mismatch: expected {}, got {}",
                    nx.dtype, nb.dtype
                )));
            }
            Some(&nb.shape)
        } else {
            None
        };
        let out_shape = infer_conv3d_shape(
            &nx.shape, &nw.shape, bias_shape, stride, padding, dilation, groups,
        )?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Conv3d {
                input,
                weight,
                bias,
                stride,
                padding,
                dilation,
                groups,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D spatial interpolation node (`mode`: 0=nearest, 1=bilinear, 2=bicubic).
    pub fn interpolate(
        &mut self,
        input: ValueId,
        out_h: usize,
        out_w: usize,
        mode: u8,
        align_corners: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Interpolate requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if mode > 2 {
            return Err(FireError::InvalidArgument(format!(
                "Interpolate mode must be 0 (nearest), 1 (bilinear), or 2 (bicubic), got {mode}"
            )));
        }
        if mode == 0 && align_corners {
            return Err(FireError::InvalidArgument(
                "Interpolate align_corners cannot be true for nearest mode (0)".into(),
            ));
        }
        let out_shape = infer_interpolate_shape(&nx.shape, out_h, out_w)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Interpolate {
                input,
                out_h,
                out_w,
                mode,
                align_corners,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a 2D/3D differentiable grid sampling node (`mode`: 0=bilinear, 1=nearest, 2=bicubic(4D); `padding_mode`: 0=zeros, 1=border, 2=reflection).
    pub fn grid_sample(
        &mut self,
        input: ValueId,
        grid: ValueId,
        mode: u8,
        padding_mode: u8,
        align_corners: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let ng = self.require_node(grid)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "GridSample requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != ng.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "GridSample dtype mismatch: input {} vs grid {}",
                nx.dtype, ng.dtype
            )));
        }
        if mode > 2 {
            return Err(FireError::InvalidArgument(format!(
                "GridSample mode must be 0 (bilinear), 1 (nearest), or 2 (bicubic), got {mode}"
            )));
        }
        if padding_mode > 2 {
            return Err(FireError::InvalidArgument(format!(
                "GridSample padding_mode must be 0 (zeros), 1 (border), or 2 (reflection), got {padding_mode}"
            )));
        }
        let out_shape = infer_grid_sample_shape(&nx.shape, &ng.shape, mode)?;
        let dtype = nx.dtype;
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::GridSample {
                input,
                grid,
                mode,
                padding_mode,
                align_corners,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Appends a fused multiply-add node `input + value * tensor1 * tensor2` (`Tensor::addcmul`).
    pub fn addcmul(
        &mut self,
        input: ValueId,
        tensor1: ValueId,
        tensor2: ValueId,
        value: f64,
    ) -> FireResult<ValueId> {
        let ni = self.require_node(input)?;
        let nt1 = self.require_node(tensor1)?;
        let nt2 = self.require_node(tensor2)?;
        if !ni.dtype.is_floating_point()
            || !nt1.dtype.is_floating_point()
            || !nt2.dtype.is_floating_point()
        {
            return Err(FireError::DTypeMismatch(format!(
                "Addcmul requires floating-point dtypes, got {}, {}, {}",
                ni.dtype, nt1.dtype, nt2.dtype
            )));
        }
        if !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Addcmul value must be finite, got {value}"
            )));
        }
        let t12_shape = Shape::broadcast(&nt1.shape, &nt2.shape)?;
        let out_shape = Shape::broadcast(&ni.shape, &t12_shape)?;
        let dtype = DType::promote(ni.dtype, DType::promote(nt1.dtype, nt2.dtype));
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op: IrOp::Addcmul {
                input,
                tensor1,
                tensor2,
                value,
            },
            shape: out_shape,
            dtype,
        });
        Ok(id)
    }

    /// Validates all SSA references and finalizes a single-output graph.
    pub fn finish(self, output: ValueId) -> FireResult<IrGraph> {
        self.build_multi(vec![output])
    }

    /// Alias for [`Self::finish`], finalizing a single-output graph.
    pub fn build(self, output: ValueId) -> FireResult<IrGraph> {
        self.build_multi(vec![output])
    }

    /// Alias for [`Self::build_multi`], finalizing a multi-output graph.
    pub fn finish_multi(self, outputs: Vec<ValueId>) -> FireResult<IrGraph> {
        self.build_multi(outputs)
    }

    /// Validates all SSA references and finalizes a graph with one or more `outputs`.
    pub fn build_multi(self, outputs: Vec<ValueId>) -> FireResult<IrGraph> {
        if let Some(err) = self.deferred_error {
            return Err(err);
        }
        if outputs.is_empty() {
            return Err(FireError::InvalidArgument(
                "Graph must declare at least one output".into(),
            ));
        }
        for &out in &outputs {
            if out >= self.nodes.len() {
                return Err(FireError::InvalidArgument(format!(
                    "Graph output ValueId {out} out of bounds (nodes={})",
                    self.nodes.len()
                )));
            }
        }
        for node in &self.nodes {
            let mut invalid = None;
            node.for_each_operand(|dep| {
                if dep >= node.id {
                    invalid = Some(dep);
                }
            });
            if let Some(dep) = invalid {
                return Err(FireError::InvalidArgument(format!(
                    "SSA topological violation: node {} references ValueId {dep}",
                    node.id
                )));
            }
        }
        let primary = outputs[0];
        Ok(IrGraph {
            nodes: self.nodes,
            input_ids: self.input_ids,
            input_sym_shapes: self.input_sym_shapes,
            input_devices: self.input_devices,
            output: primary,
            outputs,
        })
    }

    pub(crate) fn require_node(&self, id: ValueId) -> FireResult<&IrNode> {
        self.nodes.get(id).ok_or_else(|| {
            FireError::InvalidArgument(format!(
                "Referenced ValueId {id} out of bounds (nodes={})",
                self.nodes.len()
            ))
        })
    }

    pub(crate) fn push_node(&mut self, op: IrOp, shape: Shape, dtype: DType) -> ValueId {
        let id = self.nodes.len();
        self.nodes.push(IrNode {
            id,
            op,
            shape,
            dtype,
        });
        id
    }
}

/// Computes output shape for general PyTorch `matmul` (1D..N-D broadcasting).
pub(crate) fn infer_matmul_shape(a: &Shape, b: &Shape) -> FireResult<Shape> {
    let ra = a.rank();
    let rb = b.rank();
    if ra == 0 || rb == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "Matmul does not support 0-D scalar inputs, got {a} and {b}"
        )));
    }
    let da = a.dims();
    let db = b.dims();
    match (ra, rb) {
        (1, 1) => {
            if da[0] != db[0] {
                return Err(FireError::ShapeMismatch(format!(
                    "1D dot product mismatch: {a} vs {b}"
                )));
            }
            Ok(Shape::scalar())
        }
        (1, _) => {
            let k_a = da[0];
            let k_b = db[rb - 2];
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "Matmul inner dim mismatch: {a} vs {b}"
                )));
            }
            let mut out = db[..rb - 2].to_vec();
            out.push(db[rb - 1]);
            Shape::try_new(&out)
        }
        (_, 1) => {
            let k_a = da[ra - 1];
            let k_b = db[0];
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "Matmul inner dim mismatch: {a} vs {b}"
                )));
            }
            Shape::try_new(&da[..ra - 1])
        }
        (2, 2) => Shape::matmul_output(a, b),
        _ => {
            let m = da[ra - 2];
            let k_a = da[ra - 1];
            let k_b = db[rb - 2];
            let n = db[rb - 1];
            if k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "Matmul inner dim mismatch: {a} vs {b}"
                )));
            }
            let batch_a = Shape::new(&da[..ra - 2]);
            let batch_b = Shape::new(&db[..rb - 2]);
            let batch_out = Shape::broadcast(&batch_a, &batch_b)?;
            let mut out = batch_out.dims().to_vec();
            out.push(m);
            out.push(n);
            Shape::try_new(&out)
        }
    }
}

/// Validates and computes output shape for `RMSNorm`.
pub(crate) fn infer_rms_norm_shape(x: &Shape, w: &Shape) -> FireResult<Shape> {
    if x.rank() == 0 || w.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "RmsNorm expects rank>=1 input and 1D weight, got {x} and {w}"
        )));
    }
    let last_dim = x.dims()[x.rank() - 1];
    if w.dims()[0] != last_dim {
        return Err(FireError::ShapeMismatch(format!(
            "RmsNorm weight shape {w} does not match input trailing dim {last_dim}"
        )));
    }
    Ok(x.clone())
}

/// Validates and computes output shape for `LayerNorm`.
pub(crate) fn infer_layer_norm_shape(x: &Shape, w: &Shape, b: &Shape) -> FireResult<Shape> {
    if x.rank() == 0 || w.rank() != 1 || b.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm expects rank>=1 input and 1D weight/bias, got {x}, {w}, {b}"
        )));
    }
    let last_dim = x.dims()[x.rank() - 1];
    if w.dims()[0] != last_dim || b.dims()[0] != last_dim {
        return Err(FireError::ShapeMismatch(format!(
            "LayerNorm weight {w} / bias {b} do not match input trailing dim {last_dim}"
        )));
    }
    Ok(x.clone())
}

/// Validates and computes output shape for `Transpose`.
pub(crate) fn infer_transpose_shape(shape: &Shape, dim0: isize, dim1: isize) -> FireResult<Shape> {
    if shape.rank() == 0 {
        let _ = shape.resolve_dim_or_scalar(dim0)?;
        let _ = shape.resolve_dim_or_scalar(dim1)?;
        return Ok(Shape::scalar());
    }
    let d0 = shape.resolve_dim(dim0)?;
    let d1 = shape.resolve_dim(dim1)?;
    let mut dims = shape.dims().to_vec();
    dims.swap(d0, d1);
    Ok(Shape::from(dims))
}

/// Validates and computes `(output_shape, sorted_resolved_dims)` for single-, multi-, or global reduction.
pub(crate) fn infer_reduce_shape(
    shape: &Shape,
    dims: &[isize],
    keepdim: bool,
    op: ReduceOp,
) -> FireResult<(Shape, Vec<usize>)> {
    let rank = shape.rank();
    let resolved: Vec<usize> = if dims.is_empty() {
        (0..rank).collect()
    } else {
        let mut out = Vec::with_capacity(dims.len());
        for &d in dims {
            let rd = shape.resolve_dim(d)?;
            if out.contains(&rd) {
                return Err(FireError::InvalidArgument(format!(
                    "Duplicate reduction dimension {d} (resolved to {rd}) for shape {shape}"
                )));
            }
            out.push(rd);
        }
        out.sort_unstable();
        out
    };

    if matches!(op, ReduceOp::Max) {
        let reduced_numel: usize = resolved
            .iter()
            .map(|&d| shape.dims()[d])
            .fold(1usize, usize::saturating_mul);
        if reduced_numel == 0 {
            return Err(FireError::InvalidArgument(
                "Cannot compute max over an empty dimension".into(),
            ));
        }
    }

    let mut out_dims = Vec::with_capacity(rank);
    for (axis, &sz) in shape.dims().iter().enumerate() {
        if resolved.binary_search(&axis).is_ok() {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(sz);
        }
    }
    Ok((Shape::from(out_dims), resolved))
}

/// Validates and computes output shape for `Embedding`.
pub(crate) fn infer_embedding_shape(weight: &Shape, indices: &Shape) -> FireResult<Shape> {
    if weight.rank() != 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Embedding weight must be 2D [V, D], got {weight}"
        )));
    }
    let mut out_dims = indices.dims().to_vec();
    out_dims.push(weight.dims()[1]);
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for 4D SDPA (with optional GQA).
pub(crate) fn infer_sdpa_shape(
    q: &Shape,
    k: &Shape,
    v: &Shape,
    enable_gqa: bool,
) -> FireResult<Shape> {
    if q.rank() != 4 || k.rank() != 4 || v.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA expects 4D [B, H, T, D] tensors, got {q}, {k}, {v}"
        )));
    }
    let (qd, kd, vd) = (q.dims(), k.dims(), v.dims());
    let (b, hq, tq, dq) = (qd[0], qd[1], qd[2], qd[3]);
    let (bk, hkv, tk, dk) = (kd[0], kd[1], kd[2], kd[3]);
    let (bv, hv, tv, dv) = (vd[0], vd[1], vd[2], vd[3]);
    if b != bk || b != bv || hkv != hv || tk != tv || dq != dk {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA incompatible q/k/v shapes: {q}, {k}, {v}"
        )));
    }
    if dq == 0 {
        return Err(FireError::InvalidArgument(
            "SDPA head dimension D cannot be 0".into(),
        ));
    }
    if !enable_gqa && hq != hkv {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA head count mismatch with enable_gqa=false: Hq={hq} vs Hkv={hkv}"
        )));
    }
    if enable_gqa && (hkv == 0 || !hq.is_multiple_of(hkv)) {
        return Err(FireError::ShapeMismatch(format!(
            "SDPA GQA requires Hkv > 0 and Hq divisible by Hkv, got Hq={hq}, Hkv={hkv}"
        )));
    }
    Ok(Shape::new(&[b, hq, tq, dv]))
}

/// Validates and computes output shape for 2D `CrossEntropy`.
pub(crate) fn infer_cross_entropy_shape(logits: &Shape, targets: &Shape) -> FireResult<Shape> {
    if logits.rank() != 2 || targets.rank() != 1 || logits.dims()[0] != targets.dims()[0] {
        return Err(FireError::ShapeMismatch(format!(
            "CrossEntropy expects logits [N, V] and targets [N], got {logits} and {targets}"
        )));
    }
    if logits.dims()[0] == 0 || logits.dims()[1] == 0 {
        return Err(FireError::InvalidArgument(
            "CrossEntropy requires non-empty logits [N, V]".into(),
        ));
    }
    Ok(Shape::scalar())
}

#[inline]
pub(crate) fn norm_acc_dtype(x_dtype: DType) -> DType {
    match x_dtype {
        DType::F16 | DType::BF16 | DType::F8E4M3Fn | DType::F8E5M2 => DType::F32,
        other => other,
    }
}

pub(crate) fn validate_norm_param_node(
    op: &str,
    label: &str,
    node: &IrNode,
    channels: usize,
    input_dtype: DType,
    acc_dtype: DType,
) -> FireResult<()> {
    if node.shape.rank() != 1 || node.shape.dims()[0] != channels {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: {label} expected shape [{channels}], got {}",
            node.shape
        )));
    }
    if node.dtype != input_dtype && node.dtype != acc_dtype {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: {label} dtype {} incompatible with input dtype {input_dtype} (expected {input_dtype} or {acc_dtype})",
            node.dtype
        )));
    }
    Ok(())
}

fn conv_output_dim(
    in_size: usize,
    kernel_size: usize,
    padding: usize,
    stride: usize,
    dilation: usize,
    op_name: &str,
) -> FireResult<usize> {
    if kernel_size == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} kernel size must be > 0"
        )));
    }
    let eff_k = dilation
        .checked_mul(kernel_size - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| {
            FireError::InvalidArgument(format!("{op_name} effective kernel size overflows"))
        })?;
    let padded = padding
        .checked_mul(2)
        .and_then(|p2| in_size.checked_add(p2))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name} padded size overflows")))?;
    if padded < eff_k {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} padded input size {padded} is smaller than effective kernel size {eff_k}"
        )));
    }
    Ok((padded - eff_k) / stride + 1)
}

/// Validates and computes output shape `[N, C_out, L_out]` for 1D convolution.
pub(crate) fn infer_conv1d_shape(
    input: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    stride: usize,
    padding: usize,
    dilation: usize,
    groups: usize,
) -> FireResult<Shape> {
    if stride == 0 || dilation == 0 || groups == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Conv1d requires stride ({stride}), dilation ({dilation}), and groups ({groups}) >= 1"
        )));
    }
    if input.rank() != 3 || weight.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "Conv1d expects 3D input [N, C_in, L] and 3D weight [C_out, C_in/groups, K], got {input} and {weight}"
        )));
    }
    let (n, c_in, l_in) = (input.dims()[0], input.dims()[1], input.dims()[2]);
    let (c_out, w_cin, k) = (weight.dims()[0], weight.dims()[1], weight.dims()[2]);
    let expected_cin = w_cin.checked_mul(groups).ok_or_else(|| {
        FireError::InvalidArgument("Conv1d weight channels * groups overflow".into())
    })?;
    if c_in != expected_cin || c_out < groups || !c_out.is_multiple_of(groups) {
        return Err(FireError::ShapeMismatch(format!(
            "Conv1d channel/groups mismatch: input={input}, weight={weight}, groups={groups}"
        )));
    }
    if let Some(b) = bias {
        if b.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "Conv1d bias shape {b} must match [{c_out}]"
            )));
        }
    }
    let l_out = conv_output_dim(l_in, k, padding, stride, dilation, "Conv1d")?;
    Shape::try_new(&[n, c_out, l_out])
}

/// Validates and computes output shape `[N, C_out, H_out, W_out]` for 2D convolution.
pub(crate) fn infer_conv2d_shape(
    input: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    stride: [usize; 2],
    padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> FireResult<Shape> {
    if stride[0] == 0 || stride[1] == 0 || dilation[0] == 0 || dilation[1] == 0 || groups == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Conv2d requires positive stride ({stride:?}), dilation ({dilation:?}), and groups ({groups})"
        )));
    }
    if input.rank() != 4 || weight.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "Conv2d expects 4D input [N, C_in, H, W] and 4D weight [C_out, C_in/groups, KH, KW], got {input} and {weight}"
        )));
    }
    let (n, c_in, h_in, w_in) = (
        input.dims()[0],
        input.dims()[1],
        input.dims()[2],
        input.dims()[3],
    );
    let (c_out, w_cin, kh, kw) = (
        weight.dims()[0],
        weight.dims()[1],
        weight.dims()[2],
        weight.dims()[3],
    );
    let expected_cin = w_cin.checked_mul(groups).ok_or_else(|| {
        FireError::InvalidArgument("Conv2d weight channels * groups overflow".into())
    })?;
    if c_in != expected_cin || c_out < groups || !c_out.is_multiple_of(groups) {
        return Err(FireError::ShapeMismatch(format!(
            "Conv2d channel/groups mismatch: input={input}, weight={weight}, groups={groups}"
        )));
    }
    if let Some(b) = bias {
        if b.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "Conv2d bias shape {b} must match [{c_out}]"
            )));
        }
    }
    let h_out = conv_output_dim(h_in, kh, padding[0], stride[0], dilation[0], "Conv2d")?;
    let w_out = conv_output_dim(w_in, kw, padding[1], stride[1], dilation[1], "Conv2d")?;
    Shape::try_new(&[n, c_out, h_out, w_out])
}

/// Validates and computes output shape `[N, C, H_out, W_out]` for 2D max/avg pooling.
pub(crate) fn infer_pool2d_shape(
    input: &Shape,
    kernel_size: [usize; 2],
    stride: [usize; 2],
    padding: [usize; 2],
    op_name: &str,
) -> FireResult<Shape> {
    if input.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name} expects 4D [N, C, H, W] input, got {input}"
        )));
    }
    let [kh, kw] = kernel_size;
    let [sh, sw] = stride;
    let [ph, pw] = padding;
    if kh == 0 || kw == 0 || sh == 0 || sw == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} requires positive kernel_size ({kernel_size:?}) and stride ({stride:?})"
        )));
    }
    if ph > kh / 2 || pw > kw / 2 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} pad ({padding:?}) must be at most half of kernel_size ({kernel_size:?})"
        )));
    }
    let (n, c, h_in, w_in) = (
        input.dims()[0],
        input.dims()[1],
        input.dims()[2],
        input.dims()[3],
    );
    if c == 0 || h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} requires non-zero channel and spatial dimensions, got {input}"
        )));
    }
    let padded_h = ph
        .checked_mul(2)
        .and_then(|p2| h_in.checked_add(p2))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name} padded height overflows")))?;
    let padded_w = pw
        .checked_mul(2)
        .and_then(|p2| w_in.checked_add(p2))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name} padded width overflows")))?;
    if padded_h < kh || padded_w < kw {
        return Err(FireError::InvalidArgument(format!(
            "{op_name} padded input ({padded_h}, {padded_w}) is smaller than kernel ({kh}, {kw})"
        )));
    }
    let h_out = (padded_h - kh) / sh + 1;
    let w_out = (padded_w - kw) / sw + 1;
    Shape::try_new(&[n, c, h_out, w_out])
}

/// Validates and computes output shape for 3D `[C, H, W]` or 4D `[N, C, H, W]` `AdaptiveAvgPool2d`.
pub(crate) fn infer_adaptive_avg_pool2d_shape(
    input: &Shape,
    output_size: [usize; 2],
) -> FireResult<Shape> {
    let rank = input.rank();
    if rank != 3 && rank != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "AdaptiveAvgPool2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {input}"
        )));
    }
    let [oh, ow] = output_size;
    if oh == 0 || ow == 0 {
        return Err(FireError::InvalidArgument(format!(
            "AdaptiveAvgPool2d requires positive output_size, got {output_size:?}"
        )));
    }
    let dims = input.dims();
    let (h_in, w_in) = (dims[rank - 2], dims[rank - 1]);
    if h_in == 0 || w_in == 0 {
        return Err(FireError::InvalidArgument(format!(
            "AdaptiveAvgPool2d requires non-zero spatial input dims, got {input}"
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims[rank - 2] = oh;
    out_dims[rank - 1] = ow;
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for N-D `Pad` across all [`IrPadMode`] variants.
pub(crate) fn infer_pad_shape(input: &Shape, pad: &[isize], mode: IrPadMode) -> FireResult<Shape> {
    if !pad.len().is_multiple_of(2) {
        return Err(FireError::InvalidArgument(format!(
            "Pad length must be even, got {}",
            pad.len()
        )));
    }
    let l_pad = pad.len() / 2;
    let rank = input.rank();
    if mode != IrPadMode::Constant && !matches!(l_pad, 1..=3) {
        return Err(FireError::InvalidArgument(format!(
            "Pad({mode:?}) requires pad length 2 (1D), 4 (2D), or 6 (3D), got {}",
            pad.len()
        )));
    }
    if l_pad > rank {
        return Err(FireError::InvalidArgument(format!(
            "Pad length {} exceeds twice input rank {rank}",
            pad.len()
        )));
    }
    let l_diff = rank - l_pad;
    let in_dims = input.dims();
    let mut out_dims = Vec::with_capacity(rank);
    out_dims.extend_from_slice(&in_dims[..l_diff]);

    for (d, &in_dim) in in_dims.iter().enumerate().skip(l_diff) {
        let pad_idx = 2 * (rank - 1 - d);
        let left = pad[pad_idx] as i128;
        let right = pad[pad_idx + 1] as i128;
        let in_sz = in_dim as i128;
        match mode {
            IrPadMode::Constant => {
                let crop_l = (-left).max(0);
                let crop_r = (-right).max(0);
                if in_sz - crop_l - crop_r < 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "Negative padding ({left}, {right}) exceeds input size {in_sz} on dim {d}"
                    )));
                }
            }
            IrPadMode::Reflect => {
                if in_sz == 0 || left >= in_sz || right >= in_sz {
                    return Err(FireError::InvalidArgument(format!(
                        "Reflect padding ({left}, {right}) must be strictly less than input size {in_sz} on dim {d}"
                    )));
                }
            }
            IrPadMode::Replicate => {
                if in_sz == 0 {
                    return Err(FireError::InvalidArgument(format!(
                        "Replicate padding ({left}, {right}) requires non-empty dim {d}"
                    )));
                }
            }
            IrPadMode::Circular => {
                if in_sz == 0 || left > in_sz || right > in_sz {
                    return Err(FireError::InvalidArgument(format!(
                        "Circular padding ({left}, {right}) requires non-empty dim {d} and left/right <= {in_sz}"
                    )));
                }
            }
        }
        let new_dim = in_sz + left + right;
        let min_out = match mode {
            IrPadMode::Reflect | IrPadMode::Replicate => 1i128,
            IrPadMode::Constant | IrPadMode::Circular => 0i128,
        };
        if new_dim < min_out || new_dim > usize::MAX as i128 {
            return Err(FireError::InvalidArgument(format!(
                "Padded dimension {new_dim} on dim {d} is out of valid range (must be >= {min_out})"
            )));
        }
        out_dims.push(new_dim as usize);
    }

    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for `Gather`.
pub(crate) fn infer_gather_shape(input: &Shape, dim: isize, index: &Shape) -> FireResult<Shape> {
    let d_opt = input.resolve_dim_or_scalar(dim)?;
    if index.rank() != input.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "Gather: index rank {} != input rank {}",
            index.rank(),
            input.rank()
        )));
    }
    if let Some(d) = d_opt {
        for (k, (&id, &sd)) in index.dims().iter().zip(input.dims()).enumerate() {
            if k != d && id > sd {
                return Err(FireError::ShapeMismatch(format!(
                    "Gather: index shape {index} exceeds input shape {input} at dim {k}"
                )));
            }
        }
    }
    Ok(index.clone())
}

/// Validates and computes output shape for `IndexSelect`.
pub(crate) fn infer_index_select_shape(
    input: &Shape,
    dim: isize,
    index: &Shape,
) -> FireResult<Shape> {
    let d_opt = input.resolve_dim_or_scalar(dim)?;
    if index.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "IndexSelect: index must be 1-D, got {index}"
        )));
    }
    let idx_len = index.dims()[0];
    match d_opt {
        None => Shape::try_new(&[idx_len]),
        Some(d) => {
            let mut out_dims = input.dims().to_vec();
            out_dims[d] = idx_len;
            Shape::try_new(&out_dims)
        }
    }
}

/// Validates and computes output shape for `Permute`.
pub(crate) fn infer_permute_shape(shape: &Shape, dims: &[usize]) -> FireResult<Shape> {
    let rank = shape.rank();
    if dims.len() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "Permute expected {rank} dims for rank {rank} shape {shape}, got {}",
            dims.len()
        )));
    }
    let mut seen = vec![false; rank];
    let mut out_dims = Vec::with_capacity(rank);
    let in_dims = shape.dims();
    for &d in dims {
        if d >= rank || seen[d] {
            return Err(FireError::InvalidArgument(format!(
                "Invalid permutation {dims:?} for rank {rank}"
            )));
        }
        seen[d] = true;
        out_dims.push(in_dims[d]);
    }
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for strided `Slice`.
pub(crate) fn infer_slice_shape(
    shape: &Shape,
    dim: usize,
    start: usize,
    end: usize,
    step: usize,
) -> FireResult<Shape> {
    if shape.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "Slice cannot be applied to a 0-D scalar tensor".into(),
        ));
    }
    if dim >= shape.rank() {
        return Err(FireError::OutOfBounds(format!(
            "Slice dim {dim} out of range for shape {shape}"
        )));
    }
    if step == 0 {
        return Err(FireError::InvalidArgument("Slice step must be > 0".into()));
    }
    let dim_size = shape.dims()[dim];
    let s = start.min(dim_size);
    let e = end.min(dim_size);
    let mut out_dims = shape.dims().to_vec();
    out_dims[dim] = if e <= s { 0 } else { (e - s).div_ceil(step) };
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for dimension-removing `Select`.
pub(crate) fn infer_select_shape(shape: &Shape, dim: usize, index: usize) -> FireResult<Shape> {
    if shape.rank() == 0 {
        return Err(FireError::InvalidArgument(
            "Select cannot be applied to a 0-D scalar tensor".into(),
        ));
    }
    if dim >= shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "Select dim {dim} out of range for shape {shape}"
        )));
    }
    let dim_size = shape.dims()[dim];
    if index >= dim_size {
        return Err(FireError::OutOfBounds(format!(
            "Select index {index} out of bounds for dim {dim} of size {dim_size}"
        )));
    }
    let mut out_dims = shape.dims().to_vec();
    out_dims.remove(dim);
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for `Unsqueeze`.
pub(crate) fn infer_unsqueeze_shape(shape: &Shape, dim: usize) -> FireResult<Shape> {
    let rank = shape.rank();
    if dim > rank {
        return Err(FireError::InvalidArgument(format!(
            "Unsqueeze dim {dim} out of range for shape {shape} (expected 0..={rank})"
        )));
    }
    let mut out_dims = Vec::with_capacity(rank + 1);
    out_dims.extend_from_slice(&shape.dims()[..dim]);
    out_dims.push(1);
    out_dims.extend_from_slice(&shape.dims()[dim..]);
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for `Squeeze` (`None` removes all size-1 axes).
pub(crate) fn infer_squeeze_shape(shape: &Shape, dim: Option<usize>) -> FireResult<Shape> {
    match dim {
        None => {
            let out_dims: Vec<usize> = shape.dims().iter().copied().filter(|&s| s != 1).collect();
            Ok(Shape::from(out_dims))
        }
        Some(d) => {
            let rank = shape.rank();
            if rank == 0 {
                if d == 0 {
                    return Ok(Shape::scalar());
                }
                return Err(FireError::InvalidArgument(format!(
                    "Squeeze dim {d} out of range for 0-D scalar shape"
                )));
            }
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "Squeeze dim {d} out of range for shape {shape}"
                )));
            }
            let mut out_dims = shape.dims().to_vec();
            if out_dims[d] == 1 {
                out_dims.remove(d);
            }
            Ok(Shape::from(out_dims))
        }
    }
}

/// Validates and computes `(output_shape, sorted_dims)` for unsigned-axis reductions
/// (`LogSumExp`, `Amax`, `Amin`; `dims.is_empty()` reduces all axes).
pub(crate) fn infer_usize_reduce_shape(
    shape: &Shape,
    dims: &[usize],
    keepdim: bool,
    op_name: &str,
) -> FireResult<(Shape, Vec<usize>)> {
    let rank = shape.rank();
    let resolved: Vec<usize> = if dims.is_empty() {
        (0..rank).collect()
    } else {
        let mut out = Vec::with_capacity(dims.len());
        for &d in dims {
            if d >= rank {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name} dim {d} out of range for shape {shape}"
                )));
            }
            if out.contains(&d) {
                return Err(FireError::InvalidArgument(format!(
                    "{op_name}: duplicate reduction dimension {d} for shape {shape}"
                )));
            }
            out.push(d);
        }
        out.sort_unstable();
        out
    };

    let reduced_numel: usize = resolved
        .iter()
        .map(|&d| shape.dims()[d])
        .fold(1usize, usize::saturating_mul);
    if reduced_numel == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Cannot compute {op_name} over an empty dimension"
        )));
    }

    let mut out_dims = Vec::with_capacity(rank);
    for (axis, &sz) in shape.dims().iter().enumerate() {
        if resolved.binary_search(&axis).is_ok() {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(sz);
        }
    }
    Ok((Shape::from(out_dims), resolved))
}

/// Validates and computes output shape `[N, C_out, D_out, H_out, W_out]` for 3D convolution.
pub(crate) fn infer_conv3d_shape(
    input: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    stride: [usize; 3],
    padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
) -> FireResult<Shape> {
    if stride.contains(&0) || dilation.contains(&0) || groups == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Conv3d requires positive stride ({stride:?}), dilation ({dilation:?}), and groups ({groups})"
        )));
    }
    if input.rank() != 5 || weight.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "Conv3d expects 5D input [N, C_in, D, H, W] and 5D weight [C_out, C_in/groups, KD, KH, KW], got {input} and {weight}"
        )));
    }
    let id = input.dims();
    let wd = weight.dims();
    let (n, c_in, d_in, h_in, w_in) = (id[0], id[1], id[2], id[3], id[4]);
    let (c_out, w_cin, kd, kh, kw) = (wd[0], wd[1], wd[2], wd[3], wd[4]);
    let expected_cin = w_cin.checked_mul(groups).ok_or_else(|| {
        FireError::InvalidArgument("Conv3d weight channels * groups overflow".into())
    })?;
    if c_in != expected_cin || c_out < groups || !c_out.is_multiple_of(groups) {
        return Err(FireError::ShapeMismatch(format!(
            "Conv3d channel/groups mismatch: input={input}, weight={weight}, groups={groups}"
        )));
    }
    if let Some(b) = bias {
        if b.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "Conv3d bias shape {b} must match [{c_out}]"
            )));
        }
    }
    let d_out = conv_output_dim(d_in, kd, padding[0], stride[0], dilation[0], "Conv3d")?;
    let h_out = conv_output_dim(h_in, kh, padding[1], stride[1], dilation[1], "Conv3d")?;
    let w_out = conv_output_dim(w_in, kw, padding[2], stride[2], dilation[2], "Conv3d")?;
    Shape::try_new(&[n, c_out, d_out, h_out, w_out])
}

/// Validates and computes output shape `[N, C, out_h, out_w]` for 2D `Interpolate`.
pub(crate) fn infer_interpolate_shape(
    input: &Shape,
    out_h: usize,
    out_w: usize,
) -> FireResult<Shape> {
    if input.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "Interpolate expects 4D [N, C, H, W] input, got {input}"
        )));
    }
    if out_h == 0 || out_w == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Interpolate requires positive output size, got ({out_h}, {out_w})"
        )));
    }
    let dims = input.dims();
    if dims[2] == 0 || dims[3] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "Interpolate requires non-zero input spatial dimensions, got {input}"
        )));
    }
    Shape::try_new(&[dims[0], dims[1], out_h, out_w])
}

/// Validates and computes output shape for 4D/5D `GridSample`.
pub(crate) fn infer_grid_sample_shape(input: &Shape, grid: &Shape, mode: u8) -> FireResult<Shape> {
    let id = input.dims();
    let gd = grid.dims();
    match input.rank() {
        4 => {
            if grid.rank() != 4 || gd[0] != id[0] || gd[3] != 2 {
                return Err(FireError::ShapeMismatch(format!(
                    "GridSample expects 4D grid [{}, H_out, W_out, 2] for 4D input {input}, got {grid}",
                    id[0]
                )));
            }
            if id[2] == 0 || id[3] == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "GridSample requires non-zero input spatial dimensions, got {input}"
                )));
            }
            Shape::try_new(&[id[0], id[1], gd[1], gd[2]])
        }
        5 => {
            if mode == 2 {
                return Err(FireError::InvalidArgument(
                    "GridSample bicubic mode (2) only supports 4D inputs, not 5D".into(),
                ));
            }
            if grid.rank() != 5 || gd[0] != id[0] || gd[4] != 3 {
                return Err(FireError::ShapeMismatch(format!(
                    "GridSample expects 5D grid [{}, D_out, H_out, W_out, 3] for 5D input {input}, got {grid}",
                    id[0]
                )));
            }
            if id[2] == 0 || id[3] == 0 || id[4] == 0 {
                return Err(FireError::InvalidArgument(format!(
                    "GridSample requires non-zero input spatial dimensions, got {input}"
                )));
            }
            Shape::try_new(&[id[0], id[1], gd[1], gd[2], gd[3]])
        }
        other => Err(FireError::ShapeMismatch(format!(
            "GridSample expects 4D or 5D input, got {other}D shape {input}"
        ))),
    }
}

/// Validates runtime input shapes against optional symbolic dimension specs and returns the
/// resolved `symbol -> concrete_size` map.
pub(crate) fn validate_sym_binding(
    graph: &IrGraph,
    input_shapes: &[&Shape],
) -> FireResult<HashMap<String, usize>> {
    let mut bindings: HashMap<String, usize> = HashMap::new();
    for (slot, &val_id) in graph.input_ids.iter().enumerate() {
        let actual = input_shapes[slot];
        if let Some(sym_dims) = graph.input_sym_shape(slot) {
            if actual.rank() != sym_dims.len() {
                return Err(FireError::ShapeMismatch(format!(
                    "Dynamic graph input {slot} expected rank {}, got {}",
                    sym_dims.len(),
                    actual
                )));
            }
            for (axis, (sym, &dim_val)) in sym_dims.iter().zip(actual.dims()).enumerate() {
                match sym {
                    SymDim::Static(expected) => {
                        if dim_val != *expected {
                            return Err(FireError::ShapeMismatch(format!(
                                "Dynamic graph input {slot} axis {axis} expects static dim {expected}, got {dim_val}"
                            )));
                        }
                    }
                    SymDim::Symbolic(name) => {
                        if let Some(&prev) = bindings.get(name) {
                            if prev != dim_val {
                                return Err(FireError::ShapeMismatch(format!(
                                    "Symbolic dimension '{name}' mismatch on input {slot} axis {axis}: bound to {prev}, got {dim_val}"
                                )));
                            }
                        } else {
                            bindings.insert(name.clone(), dim_val);
                        }
                    }
                }
            }
        } else {
            let expected_rank = graph.nodes[val_id].shape.rank();
            if actual.rank() != expected_rank {
                return Err(FireError::ShapeMismatch(format!(
                    "Dynamic graph input {slot} expected rank {expected_rank}, got {actual}"
                )));
            }
        }
    }
    Ok(bindings)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_slice_shape_clamps_bounds_and_handles_empty_slices() {
        let s = Shape::new(&[2, 6, 3]);
        // Overshooting end clamps to dim_size (matches eager Tensor::slice).
        assert_eq!(
            infer_slice_shape(&s, 1, 1, 100, 2).expect("clamped end"),
            Shape::new(&[2, 3, 3])
        );
        assert_eq!(
            infer_slice_shape(&s, 1, 0, usize::MAX, 1).expect("usize max end"),
            Shape::new(&[2, 6, 3])
        );
        // start >= end or start >= dim_size yields an empty 0-length axis.
        assert_eq!(
            infer_slice_shape(&s, 1, 4, 2, 1).expect("start > end"),
            Shape::new(&[2, 0, 3])
        );
        assert_eq!(
            infer_slice_shape(&s, 1, 10, 20, 1).expect("start > dim_size"),
            Shape::new(&[2, 0, 3])
        );
        assert_eq!(
            infer_slice_shape(&s, 1, 3, 3, 2).expect("start == end"),
            Shape::new(&[2, 0, 3])
        );
        // step == 0 returns InvalidArgument; dim >= rank returns OutOfBounds.
        assert!(matches!(
            infer_slice_shape(&s, 1, 0, 4, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            infer_slice_shape(&s, 3, 0, 1, 1),
            Err(FireError::OutOfBounds(_))
        ));
    }
}
