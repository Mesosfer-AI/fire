//! Core SSA IR operator enum, operand traversal/remapping, and topological graph structures.

use fire_backend::{BinaryOp, FusedStep, ReduceOp, UnaryOp};
use fire_types::{DType, Device, Shape};

use super::sym_dim::{IrPadMode, SymDim, ValueId};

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
