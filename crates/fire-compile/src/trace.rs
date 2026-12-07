//! Functional proxy tracer (`Tracer` + `TracedTensor`) for capturing Rust tensor closures
//! directly into an SSA [`IrGraph`] ready for fusion, liveness planning, and AOT Autograd.

use std::fmt;
use std::sync::{Arc, Mutex};

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::ir::{GraphBuilder, IrGraph, IrPadMode, SymDim, ValueId};

/// Shared functional proxy tracer wrapping a [`GraphBuilder`] inside a `Mutex`.
#[derive(Debug, Default)]
pub struct Tracer {
    builder: Mutex<GraphBuilder>,
}

impl Tracer {
    /// Creates a new empty [`Tracer`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new `Arc`-wrapped [`Tracer`] ready to mint [`TracedTensor`] inputs.
    pub fn shared() -> Arc<Self> {
        Arc::new(Self::new())
    }

    /// Registers a concrete positional graph input and returns its [`TracedTensor`] proxy.
    pub fn input(
        self: &Arc<Self>,
        shape: Shape,
        dtype: DType,
        device: Device,
    ) -> FireResult<TracedTensor> {
        let id = self.with_builder(|gb| Ok(gb.input_with_device(shape.clone(), dtype, device)))?;
        Ok(TracedTensor {
            tracer: Arc::clone(self),
            id,
            shape,
            dtype,
            device,
        })
    }

    /// Registers a symbolic-shape positional graph input validated against `concrete_example`.
    pub fn input_sym(
        self: &Arc<Self>,
        sym_shape: &[SymDim],
        concrete_example: Shape,
        dtype: DType,
        device: Device,
    ) -> FireResult<TracedTensor> {
        let id = self
            .with_builder(|gb| gb.input_sym(sym_shape, concrete_example.clone(), dtype, device))?;
        Ok(TracedTensor {
            tracer: Arc::clone(self),
            id,
            shape: concrete_example,
            dtype,
            device,
        })
    }

    /// Finalizes the traced graph with the specified output [`TracedTensor`]s.
    pub fn finish(self: &Arc<Self>, outputs: &[TracedTensor]) -> FireResult<IrGraph> {
        if outputs.is_empty() {
            return Err(FireError::InvalidArgument(
                "trace_fn closure must return at least one output TracedTensor".into(),
            ));
        }
        let mut out_ids = Vec::with_capacity(outputs.len());
        for out in outputs {
            if !Arc::ptr_eq(self, &out.tracer) {
                return Err(FireError::InvalidArgument(
                    "Returned TracedTensor belongs to a different Tracer instance".into(),
                ));
            }
            out_ids.push(out.id);
        }
        let mut guard = self
            .builder
            .lock()
            .map_err(|_| FireError::BackendError("Tracer mutex poisoned".into()))?;
        let builder = std::mem::take(&mut *guard);
        builder.build_multi(out_ids)
    }

    fn with_builder<R, F>(&self, f: F) -> FireResult<R>
    where
        F: FnOnce(&mut GraphBuilder) -> FireResult<R>,
    {
        let mut guard = self
            .builder
            .lock()
            .map_err(|_| FireError::BackendError("Tracer mutex poisoned".into()))?;
        f(&mut guard)
    }
}

/// Cheaply cloneable proxy tensor that records every operation into its owning [`Tracer`].
#[derive(Clone)]
pub struct TracedTensor {
    tracer: Arc<Tracer>,
    id: ValueId,
    shape: Shape,
    dtype: DType,
    device: Device,
}

impl fmt::Debug for TracedTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TracedTensor")
            .field("id", &self.id)
            .field("shape", &self.shape)
            .field("dtype", &self.dtype)
            .field("device", &self.device)
            .finish()
    }
}

impl TracedTensor {
    /// SSA [`ValueId`] assigned to this traced tensor inside the graph being recorded.
    #[inline]
    pub fn id(&self) -> ValueId {
        self.id
    }

    /// Example/static logical shape of this traced tensor.
    #[inline]
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Example/static dimension sizes as a slice.
    #[inline]
    pub fn dims(&self) -> &[usize] {
        self.shape.dims()
    }

    /// Number of dimensions (rank).
    #[inline]
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Total logical element count for the example shape.
    #[inline]
    pub fn numel(&self) -> usize {
        self.shape.numel()
    }

    /// Scalar element data type.
    #[inline]
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Target execution device recorded from the example input.
    #[inline]
    pub fn device(&self) -> Device {
        self.device
    }

    fn check_compat(&self, other: &TracedTensor, op: &str) -> FireResult<()> {
        if !Arc::ptr_eq(&self.tracer, &other.tracer) {
            return Err(FireError::InvalidArgument(format!(
                "{op}: cannot combine TracedTensors from different Tracer instances"
            )));
        }
        if self.device != other.device {
            return Err(FireError::DeviceMismatch(format!(
                "{op}: device mismatch ({} vs {})",
                self.device, other.device
            )));
        }
        Ok(())
    }

    fn record_op<F>(&self, f: F) -> FireResult<TracedTensor>
    where
        F: FnOnce(&mut GraphBuilder) -> FireResult<ValueId>,
    {
        let (id, shape, dtype) = self.tracer.with_builder(|gb| {
            let id = f(gb)?;
            let node = gb.node(id).ok_or_else(|| {
                FireError::BackendError(format!("Recorded node {id} missing from GraphBuilder"))
            })?;
            Ok((id, node.shape.clone(), node.dtype))
        })?;
        Ok(TracedTensor {
            tracer: Arc::clone(&self.tracer),
            id,
            shape,
            dtype,
            device: self.device,
        })
    }

    fn record_unary(&self, op: UnaryOp) -> FireResult<TracedTensor> {
        if !self.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Unary op {op:?} requires floating-point dtype, got {}",
                self.dtype
            )));
        }
        self.record_op(|gb| Ok(gb.unary(op, self.id)))
    }

    fn record_binary(
        &self,
        op: BinaryOp,
        other: &TracedTensor,
        name: &str,
    ) -> FireResult<TracedTensor> {
        self.check_compat(other, name)?;
        self.record_op(|gb| gb.binary(op, self.id, other.id))
    }

    /// Elementwise broadcasted addition `self + other`.
    pub fn add(&self, other: &TracedTensor) -> FireResult<TracedTensor> {
        self.record_binary(BinaryOp::Add, other, "add")
    }

    /// Elementwise broadcasted subtraction `self - other`.
    pub fn sub(&self, other: &TracedTensor) -> FireResult<TracedTensor> {
        self.record_binary(BinaryOp::Sub, other, "sub")
    }

    /// Elementwise broadcasted multiplication `self * other`.
    pub fn mul(&self, other: &TracedTensor) -> FireResult<TracedTensor> {
        self.record_binary(BinaryOp::Mul, other, "mul")
    }

    /// Elementwise broadcasted division `self / other`.
    pub fn div(&self, other: &TracedTensor) -> FireResult<TracedTensor> {
        self.record_binary(BinaryOp::Div, other, "div")
    }

    /// Elementwise negation `-self`.
    pub fn neg(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Neg)
    }

    /// Elementwise absolute value `|self|`.
    pub fn abs(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Abs)
    }

    /// Elementwise ReLU `max(self, 0)`.
    pub fn relu(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Relu)
    }

    /// Elementwise SiLU `self * sigmoid(self)`.
    pub fn silu(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Silu)
    }

    /// Elementwise exact GELU `0.5 * x * (1 + erf(x / sqrt(2)))`.
    pub fn gelu(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Gelu)
    }

    /// Elementwise sine `sin(self)`.
    pub fn sin(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Sin)
    }

    /// Elementwise cosine `cos(self)`.
    pub fn cos(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Cos)
    }

    /// Elementwise square `self * self`.
    pub fn square(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Square)
    }

    /// Elementwise natural exponential `exp(self)`.
    pub fn exp(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Exp)
    }

    /// Elementwise natural logarithm `ln(self)`.
    pub fn log(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Log)
    }

    /// Elementwise square root `sqrt(self)`.
    pub fn sqrt(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Sqrt)
    }

    /// Elementwise reciprocal square root `1 / sqrt(self)`.
    pub fn rsqrt(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Rsqrt)
    }

    /// Elementwise reciprocal `1 / self`.
    pub fn reciprocal(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Reciprocal)
    }

    /// Elementwise hyperbolic tangent `tanh(self)`.
    pub fn tanh(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Tanh)
    }

    /// Elementwise logistic sigmoid `1 / (1 + exp(-self))`.
    pub fn sigmoid(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Sigmoid)
    }

    /// Elementwise inverse hyperbolic cosine `acosh(self)`.
    pub fn acosh(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Acosh)
    }

    /// Elementwise inverse hyperbolic sine `asinh(self)`.
    pub fn asinh(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Asinh)
    }

    /// Elementwise inverse hyperbolic tangent `atanh(self)`.
    pub fn atanh(&self) -> FireResult<TracedTensor> {
        self.record_unary(UnaryOp::Atanh)
    }

    /// Matrix multiplication `self @ other` (supports 1D..N-D PyTorch broadcasting).
    pub fn matmul(&self, other: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(other, "matmul")?;
        self.record_op(|gb| gb.matmul(self.id, other.id))
    }

    /// Affine linear layer `self @ weight^T (+ bias)` matching `torch.nn.functional.linear`.
    ///
    /// Emits `Transpose -> Matmul -> optional Add`, enabling automatic `MatmulEpilogue` fusion
    /// with any trailing bias and activation during graph optimization.
    pub fn linear(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "linear")?;
        if weight.rank() != 2 {
            return Err(FireError::ShapeMismatch(format!(
                "linear expects 2D weight [Out, In], got {}",
                weight.shape()
            )));
        }
        let wt = weight.transpose(0, 1)?;
        let out = self.matmul(&wt)?;
        match bias {
            Some(b) => {
                self.check_compat(b, "linear")?;
                out.add(b)
            }
            None => Ok(out),
        }
    }

    /// Root Mean Square normalization over the trailing dimension.
    pub fn rms_norm(&self, weight: &TracedTensor, eps: f32) -> FireResult<TracedTensor> {
        self.check_compat(weight, "rms_norm")?;
        self.record_op(|gb| gb.rms_norm(self.id, weight.id, eps))
    }

    /// Standard Layer Normalization over the trailing dimension with affine `weight` and `bias`.
    pub fn layer_norm(
        &self,
        weight: &TracedTensor,
        bias: &TracedTensor,
        eps: f32,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "layer_norm")?;
        self.check_compat(bias, "layer_norm")?;
        self.record_op(|gb| gb.layer_norm(self.id, weight.id, bias.id, eps))
    }

    /// Numerically stable softmax along `dim`.
    pub fn softmax(&self, dim: isize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.softmax(self.id, dim))
    }

    /// Reshapes into `dims` (supporting at most one `-1` inferred dimension).
    pub fn reshape(&self, dims: &[isize]) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.reshape(self.id, dims.to_vec()))
    }

    /// Swaps dimensions `dim0` and `dim1` via zero-copy stride transpose.
    pub fn transpose(&self, dim0: isize, dim1: isize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.transpose(self.id, dim0, dim1))
    }

    /// 2D matrix transpose shorthand (identity for rank <= 1, error for rank > 2).
    pub fn t(&self) -> FireResult<TracedTensor> {
        match self.rank() {
            0 | 1 => Ok(self.clone()),
            2 => self.transpose(0, 1),
            r => Err(FireError::ShapeMismatch(format!(
                "t() expects rank <= 2, got rank {r}"
            ))),
        }
    }

    /// Sums elements over `dims` (pass `&[]` for global reduction across all axes).
    pub fn sum_dims(&self, dims: &[isize], keepdim: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.reduce(ReduceOp::Sum, self.id, dims.to_vec(), keepdim))
    }

    /// Computes arithmetic mean over `dims` (pass `&[]` for global reduction across all axes).
    pub fn mean_dims(&self, dims: &[isize], keepdim: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.reduce(ReduceOp::Mean, self.id, dims.to_vec(), keepdim))
    }

    /// Embedding table lookup where `self` is weight `[V, D]` and `indices` is `I32`/`I64 [...]`.
    pub fn embedding(&self, indices: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(indices, "embedding")?;
        self.record_op(|gb| gb.embedding(self.id, indices.id))
    }

    /// Scaled dot-product attention with optional causal mask and Grouped-Query Attention (GQA).
    pub fn sdpa(
        &self,
        k: &TracedTensor,
        v: &TracedTensor,
        is_causal: bool,
        enable_gqa: bool,
    ) -> FireResult<TracedTensor> {
        self.check_compat(k, "sdpa")?;
        self.check_compat(v, "sdpa")?;
        self.record_op(|gb| gb.sdpa(self.id, k.id, v.id, is_causal, enable_gqa))
    }

    /// Mean cross-entropy loss over `self` (`logits [N, V]`) and `targets` (`[N]`).
    pub fn cross_entropy(&self, targets: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(targets, "cross_entropy")?;
        self.record_op(|gb| gb.cross_entropy(self.id, targets.id))
    }

    /// 1D convolution over `[N, C_in, L]` with `weight [C_out, C_in/groups, K]` and optional `bias [C_out]`.
    pub fn conv1d(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "conv1d")?;
        let bias_id = match bias {
            Some(b) => {
                self.check_compat(b, "conv1d")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.conv1d(
                self.id, weight.id, bias_id, stride, padding, dilation, groups,
            )
        })
    }

    /// 2D convolution over `[N, C_in, H, W]` with `weight [C_out, C_in/groups, KH, KW]` and optional `bias [C_out]`.
    pub fn conv2d(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "conv2d")?;
        let bias_id = match bias {
            Some(b) => {
                self.check_compat(b, "conv2d")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.conv2d(
                self.id, weight.id, bias_id, stride, padding, dilation, groups,
            )
        })
    }

    /// 2D max pooling over `[N, C, H, W]`.
    pub fn max_pool2d(
        &self,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.max_pool2d(self.id, kernel_size, stride, padding))
    }

    /// 2D average pooling over `[N, C, H, W]`.
    pub fn avg_pool2d(
        &self,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
    ) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.avg_pool2d(self.id, kernel_size, stride, padding))
    }

    /// 2D adaptive average pooling to fixed spatial `output_size = [H_out, W_out]`.
    pub fn adaptive_avg_pool2d(&self, output_size: [usize; 2]) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.adaptive_avg_pool2d(self.id, output_size))
    }

    /// 2D batch normalization over `[N, C, H, W]` with optional affine parameters and running stats.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_norm2d(
        &self,
        weight: Option<&TracedTensor>,
        bias: Option<&TracedTensor>,
        running_mean: Option<&TracedTensor>,
        running_var: Option<&TracedTensor>,
        training: bool,
        momentum: f32,
        eps: f32,
    ) -> FireResult<TracedTensor> {
        let w_id = match weight {
            Some(w) => {
                self.check_compat(w, "batch_norm2d")?;
                Some(w.id)
            }
            None => None,
        };
        let b_id = match bias {
            Some(b) => {
                self.check_compat(b, "batch_norm2d")?;
                Some(b.id)
            }
            None => None,
        };
        let rm_id = match running_mean {
            Some(rm) => {
                self.check_compat(rm, "batch_norm2d")?;
                Some(rm.id)
            }
            None => None,
        };
        let rv_id = match running_var {
            Some(rv) => {
                self.check_compat(rv, "batch_norm2d")?;
                Some(rv.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.batch_norm2d(self.id, w_id, b_id, rm_id, rv_id, training, momentum, eps)
        })
    }

    /// Group normalization over `[N, C, ...]` splitting `C` into `num_groups` groups.
    pub fn group_norm(
        &self,
        num_groups: usize,
        weight: Option<&TracedTensor>,
        bias: Option<&TracedTensor>,
        eps: f32,
    ) -> FireResult<TracedTensor> {
        let w_id = match weight {
            Some(w) => {
                self.check_compat(w, "group_norm")?;
                Some(w.id)
            }
            None => None,
        };
        let b_id = match bias {
            Some(b) => {
                self.check_compat(b, "group_norm")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| gb.group_norm(self.id, w_id, b_id, num_groups, eps))
    }

    /// Constant N-D padding with PyTorch last-dim-first `(left, right, ...)` pairs.
    pub fn pad(&self, pad: &[isize], value: f64) -> FireResult<TracedTensor> {
        self.pad_with_mode(pad, IrPadMode::Constant, value)
    }

    /// General N-D padding with configurable boundary `mode` (`Constant`, `Reflect`, `Replicate`, `Circular`).
    pub fn pad_with_mode(
        &self,
        pad: &[isize],
        mode: IrPadMode,
        value: f64,
    ) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.pad(self.id, pad.to_vec(), mode, value))
    }

    /// Elementwise value clamping to `[min, max]`.
    pub fn clamp(&self, min: Option<f64>, max: Option<f64>) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.clamp(self.id, min, max))
    }

    /// Broadcasted ternary selection `self ? x : y` (callable as `cond.where_cond(&x, &y)` or `TracedTensor::where_cond(&cond, &x, &y)`).
    pub fn where_cond(&self, x: &TracedTensor, y: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(x, "where_cond")?;
        self.check_compat(y, "where_cond")?;
        self.record_op(|gb| gb.where_cond(self.id, x.id, y.id))
    }

    /// Gathers values along `dim` using same-rank integer `index`.
    pub fn gather(&self, dim: isize, index: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(index, "gather")?;
        self.record_op(|gb| gb.gather(self.id, dim, index.id))
    }

    /// Selects slices along `dim` using 1-D integer `index`.
    pub fn index_select(&self, dim: isize, index: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(index, "index_select")?;
        self.record_op(|gb| gb.index_select(self.id, dim, index.id))
    }

    /// Elementwise LeakyReLU activation `x > 0 ? x : negative_slope * x`.
    pub fn leaky_relu(&self, negative_slope: f64) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.leaky_relu(self.id, negative_slope))
    }

    /// Elementwise ELU activation `x > 0 ? x : alpha * (exp(x) - 1)`.
    pub fn elu(&self, alpha: f64) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.elu(self.id, alpha))
    }

    /// Elementwise SELU activation.
    pub fn selu(&self) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.selu(self.id))
    }

    /// Elementwise Mish activation `x * tanh(softplus(x))`.
    pub fn mish(&self) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.mish(self.id))
    }

    /// Elementwise Hardswish activation.
    pub fn hardswish(&self) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.hardswish(self.id))
    }

    /// Elementwise Hardsigmoid activation.
    pub fn hardsigmoid(&self) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.hardsigmoid(self.id))
    }

    /// Elementwise numerically stable Softplus activation `(1 / beta) * ln(1 + exp(beta * x))`.
    pub fn softplus(&self, beta: f64, threshold: f64) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.softplus(self.id, beta, threshold))
    }

    /// Mean squared error loss `mean((self - target)^2)`.
    pub fn mse_loss(&self, target: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(target, "mse_loss")?;
        self.record_op(|gb| gb.mse_loss(self.id, target.id))
    }

    /// Numerically stable binary cross-entropy loss with logits (mean reduction).
    pub fn bce_with_logits_loss(&self, target: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(target, "bce_with_logits_loss")?;
        self.record_op(|gb| gb.bce_with_logits_loss(self.id, target.id))
    }

    /// Kullback-Leibler divergence loss (`batchmean` or elementwise `mean`, optional `log_target`).
    pub fn kl_div_loss(
        &self,
        target: &TracedTensor,
        batchmean: bool,
        log_target: bool,
    ) -> FireResult<TracedTensor> {
        self.check_compat(target, "kl_div_loss")?;
        self.record_op(|gb| gb.kl_div_loss(self.id, target.id, batchmean, log_target))
    }

    /// Reorders dimensions according to permutation `dims` (`Tensor::permute`).
    pub fn permute(&self, dims: &[usize]) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.permute(self.id, dims.to_vec()))
    }

    /// Strided slice along `dim` over `[start, end)` with positive `step` (`Tensor::slice`).
    pub fn slice(
        &self,
        dim: usize,
        start: usize,
        end: usize,
        step: usize,
    ) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.slice(self.id, dim, start, end, step))
    }

    /// Slices a single `index` along `dim`, removing that axis (`Tensor::select`).
    pub fn select(&self, dim: usize, index: usize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.select(self.id, dim, index))
    }

    /// Inserts a size-1 dimension at `dim` (`Tensor::unsqueeze`).
    pub fn unsqueeze(&self, dim: usize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.unsqueeze(self.id, dim))
    }

    /// Removes axis `dim` (if size 1) or all size-1 dimensions when `None` (`Tensor::squeeze`).
    pub fn squeeze(&self, dim: Option<usize>) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.squeeze(self.id, dim))
    }

    /// Concatenates `tensors` along existing dimension `dim` (`Tensor::cat`).
    pub fn cat(tensors: &[&TracedTensor], dim: usize) -> FireResult<TracedTensor> {
        let Some(&first) = tensors.first() else {
            return Err(FireError::InvalidArgument(
                "cat() expects at least one TracedTensor".into(),
            ));
        };
        for &t in &tensors[1..] {
            first.check_compat(t, "cat")?;
        }
        let ids: Vec<ValueId> = tensors.iter().map(|t| t.id).collect();
        first.record_op(|gb| gb.cat(ids, dim))
    }

    /// Stacks equal-shaped `tensors` along a newly inserted dimension `dim` (`Tensor::stack`).
    pub fn stack(tensors: &[&TracedTensor], dim: usize) -> FireResult<TracedTensor> {
        let Some(&first) = tensors.first() else {
            return Err(FireError::InvalidArgument(
                "stack() expects at least one TracedTensor".into(),
            ));
        };
        for &t in &tensors[1..] {
            first.check_compat(t, "stack")?;
        }
        let ids: Vec<ValueId> = tensors.iter().map(|t| t.id).collect();
        first.record_op(|gb| gb.stack(ids, dim))
    }

    /// Numerically stable `log_softmax` along `dim`.
    pub fn log_softmax(&self, dim: usize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.log_softmax(self.id, dim))
    }

    /// Numerically stable `logsumexp` over `dims` (empty = all axes) with optional `keepdim`.
    pub fn logsumexp(&self, dims: &[usize], keepdim: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.logsumexp(self.id, dims.to_vec(), keepdim))
    }

    /// Elementwise maximum reduction over `dims` (empty = all axes) with optional `keepdim`.
    pub fn amax(&self, dims: &[usize], keepdim: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.amax(self.id, dims.to_vec(), keepdim))
    }

    /// Elementwise minimum reduction over `dims` (empty = all axes) with optional `keepdim`.
    pub fn amin(&self, dims: &[usize], keepdim: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.amin(self.id, dims.to_vec(), keepdim))
    }

    /// 3D convolution over `[N, C_in, D, H, W]` with `weight [C_out, C_in/groups, KD, KH, KW]` and optional `bias [C_out]`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv3d(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        stride: [usize; 3],
        padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "conv3d")?;
        let bias_id = match bias {
            Some(b) => {
                self.check_compat(b, "conv3d")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.conv3d(
                self.id, weight.id, bias_id, stride, padding, dilation, groups,
            )
        })
    }

    /// 2D spatial interpolation (`mode`: 0=nearest, 1=bilinear, 2=bicubic, `align_corners`).
    pub fn interpolate(
        &self,
        out_h: usize,
        out_w: usize,
        mode: u8,
        align_corners: bool,
    ) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.interpolate(self.id, out_h, out_w, mode, align_corners))
    }

    /// 2D/3D differentiable grid sampling (`mode`: 0=bilinear, 1=nearest, 2=bicubic(4D); `padding_mode`: 0=zeros, 1=border, 2=reflection).
    pub fn grid_sample(
        &self,
        grid: &TracedTensor,
        mode: u8,
        padding_mode: u8,
        align_corners: bool,
    ) -> FireResult<TracedTensor> {
        self.check_compat(grid, "grid_sample")?;
        self.record_op(|gb| gb.grid_sample(self.id, grid.id, mode, padding_mode, align_corners))
    }

    /// Fused multiply-add `self + value * tensor1 * tensor2` (`Tensor::addcmul`).
    pub fn addcmul(
        &self,
        tensor1: &TracedTensor,
        tensor2: &TracedTensor,
        value: f64,
    ) -> FireResult<TracedTensor> {
        self.check_compat(tensor1, "addcmul")?;
        self.check_compat(tensor2, "addcmul")?;
        self.record_op(|gb| gb.addcmul(self.id, tensor1.id, tensor2.id, value))
    }

    /// Grouped matrix multiplication (`torch.nn.functional.grouped_mm`).
    pub fn grouped_mm(
        &self,
        b: &TracedTensor,
        offs: Option<&TracedTensor>,
        bias: Option<&TracedTensor>,
    ) -> FireResult<TracedTensor> {
        self.check_compat(b, "grouped_mm")?;
        let offs_id = match offs {
            Some(o) => {
                self.check_compat(o, "grouped_mm")?;
                Some(o.id)
            }
            None => None,
        };
        let bias_id = match bias {
            Some(bi) => {
                self.check_compat(bi, "grouped_mm")?;
                Some(bi.id)
            }
            None => None,
        };
        self.record_op(|gb| gb.grouped_mm(self.id, b.id, offs_id, bias_id))
    }

    /// Scaled grouped matrix multiplication (`torch._scaled_grouped_mm`).
    pub fn scaled_grouped_mm(
        &self,
        b: &TracedTensor,
        scale_a: &TracedTensor,
        scale_b: &TracedTensor,
        offs: Option<&TracedTensor>,
        bias: Option<&TracedTensor>,
    ) -> FireResult<TracedTensor> {
        self.check_compat(b, "scaled_grouped_mm")?;
        self.check_compat(scale_a, "scaled_grouped_mm")?;
        self.check_compat(scale_b, "scaled_grouped_mm")?;
        let offs_id = match offs {
            Some(o) => {
                self.check_compat(o, "scaled_grouped_mm")?;
                Some(o.id)
            }
            None => None,
        };
        let bias_id = match bias {
            Some(bi) => {
                self.check_compat(bi, "scaled_grouped_mm")?;
                Some(bi.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.scaled_grouped_mm(self.id, b.id, scale_a.id, scale_b.id, offs_id, bias_id)
        })
    }

    /// Rotary Positional Embedding (`RoPE`) rotating `self` with precomputed `cos` and `sin` tables.
    pub fn rope(&self, cos: &TracedTensor, sin: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(cos, "rope")?;
        self.check_compat(sin, "rope")?;
        self.record_op(|gb| gb.rope(self.id, cos.id, sin.id))
    }

    /// Chunked fused `Linear + CrossEntropy` over hidden states `self [N, D]`, projection
    /// `weight [V, D]`, optional `bias [V]`, and class indices `targets [N]`.
    pub fn linear_cross_entropy(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        targets: &TracedTensor,
        ignore_index: Option<i64>,
        label_smoothing: f64,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "linear_cross_entropy")?;
        self.check_compat(targets, "linear_cross_entropy")?;
        let bias_id = match bias {
            Some(bi) => {
                self.check_compat(bi, "linear_cross_entropy")?;
                Some(bi.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.linear_cross_entropy(
                self.id,
                weight.id,
                bias_id,
                targets.id,
                ignore_index,
                label_smoothing,
            )
        })
    }

    /// Flexible attention (`score_mod_code`: `0=Noop`, `1=Causal`, `2=SlidingWindow`,
    /// `3=Alibi`, `4=Softcap`, `5=SoftcapCausal`).
    pub fn flex_attention(
        &self,
        k: &TracedTensor,
        v: &TracedTensor,
        score_mod_code: u8,
        param: f64,
        window: usize,
        enable_gqa: bool,
    ) -> FireResult<TracedTensor> {
        self.check_compat(k, "flex_attention")?;
        self.check_compat(v, "flex_attention")?;
        self.record_op(|gb| {
            gb.flex_attention(
                self.id,
                k.id,
                v.id,
                score_mod_code,
                param,
                window,
                enable_gqa,
            )
        })
    }

    /// 1D transposed convolution over `[N, C_in, L]` matching `torch.nn.functional.conv_transpose1d`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "conv_transpose1d")?;
        let bias_id = match bias {
            Some(b) => {
                self.check_compat(b, "conv_transpose1d")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.conv_transpose1d(
                self.id,
                weight.id,
                bias_id,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )
        })
    }

    /// 2D transposed convolution over `[N, C_in, H, W]` matching `torch.nn.functional.conv_transpose2d`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose2d(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "conv_transpose2d")?;
        let bias_id = match bias {
            Some(b) => {
                self.check_compat(b, "conv_transpose2d")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.conv_transpose2d(
                self.id,
                weight.id,
                bias_id,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )
        })
    }

    /// 3D transposed convolution over `[N, C_in, D, H, W]` matching `torch.nn.functional.conv_transpose3d`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose3d(
        &self,
        weight: &TracedTensor,
        bias: Option<&TracedTensor>,
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<TracedTensor> {
        self.check_compat(weight, "conv_transpose3d")?;
        let bias_id = match bias {
            Some(b) => {
                self.check_compat(b, "conv_transpose3d")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| {
            gb.conv_transpose3d(
                self.id,
                weight.id,
                bias_id,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            )
        })
    }

    /// Instance normalization over 3D `[N, C, L]`, 4D `[N, C, H, W]`, or 5D `[N, C, D, H, W]`.
    pub fn instance_norm(
        &self,
        weight: Option<&TracedTensor>,
        bias: Option<&TracedTensor>,
        eps: f32,
    ) -> FireResult<TracedTensor> {
        let w_id = match weight {
            Some(w) => {
                self.check_compat(w, "instance_norm")?;
                Some(w.id)
            }
            None => None,
        };
        let b_id = match bias {
            Some(b) => {
                self.check_compat(b, "instance_norm")?;
                Some(b.id)
            }
            None => None,
        };
        self.record_op(|gb| gb.instance_norm(self.id, w_id, b_id, eps))
    }

    /// 2D adaptive max pooling to fixed spatial `output_size = [H_out, W_out]`.
    pub fn adaptive_max_pool2d(&self, output_size: [usize; 2]) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.adaptive_max_pool2d(self.id, output_size))
    }

    /// Generates a 2D or 3D sampling grid from affine matrices `self` and target `size`.
    pub fn affine_grid(&self, size: &[usize], align_corners: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.affine_grid(self.id, size.to_vec(), align_corners))
    }

    /// Batched pairwise p-norm distances between `self [..., P, M]` and `other [..., R, M]`.
    pub fn cdist(&self, other: &TracedTensor, p: f64) -> FireResult<TracedTensor> {
        self.check_compat(other, "cdist")?;
        self.record_op(|gb| gb.cdist(self.id, other.id, p))
    }

    /// N-D Kronecker product `kron(self, other)`.
    pub fn kron(&self, other: &TracedTensor) -> FireResult<TracedTensor> {
        self.check_compat(other, "kron")?;
        self.record_op(|gb| gb.kron(self.id, other.id))
    }

    /// Sliding-window view along `dim` with window `size` and stride `step` (`Tensor::unfold`).
    pub fn unfold(&self, dim: usize, size: usize, step: usize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.unfold(self.id, dim, size, step))
    }

    /// Cumulative sum along `dim` (`Tensor::cumsum`).
    pub fn cumsum(&self, dim: usize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.cumsum(self.id, dim))
    }

    /// Top-`k` values along `dim` (`largest = true` for largest, `false` for smallest).
    pub fn topk(&self, k: usize, dim: usize, largest: bool) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.topk(self.id, k, dim, largest))
    }

    /// Out-of-place scatter-add accumulating `src` into `self` along `dim` via `index`.
    pub fn scatter_add(
        &self,
        dim: usize,
        index: &TracedTensor,
        src: &TracedTensor,
    ) -> FireResult<TracedTensor> {
        self.check_compat(index, "scatter_add")?;
        self.check_compat(src, "scatter_add")?;
        self.record_op(|gb| gb.scatter_add(self.id, dim, index.id, src.id))
    }

    /// Upper triangular part of the last two dimensions above `diagonal`.
    pub fn triu(&self, diagonal: isize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.triu(self.id, diagonal))
    }

    /// Lower triangular part of the last two dimensions below `diagonal`.
    pub fn tril(&self, diagonal: isize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.tril(self.id, diagonal))
    }

    /// Replaces elements where boolean `mask` is `true` with `value`.
    pub fn masked_fill(&self, mask: &TracedTensor, value: f64) -> FireResult<TracedTensor> {
        self.check_compat(mask, "masked_fill")?;
        self.record_op(|gb| gb.masked_fill(self.id, mask.id, value))
    }

    /// Circularly shifts elements along `dims` (pass empty `dims` with 1 shift for flat roll).
    pub fn roll(&self, shifts: &[isize], dims: &[usize]) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.roll(self.id, shifts.to_vec(), dims.to_vec()))
    }

    /// Reverses element order along each unique dimension in `dims`.
    pub fn flip(&self, dims: &[usize]) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.flip(self.id, dims.to_vec()))
    }

    /// Repeats each slice along `dim` `repeats` times.
    pub fn repeat_interleave(&self, repeats: usize, dim: usize) -> FireResult<TracedTensor> {
        self.record_op(|gb| gb.repeat_interleave(self.id, repeats, dim))
    }

    /// Fused divide-add `self + value * tensor1 / tensor2` (`Tensor::addcdiv`).
    pub fn addcdiv(
        &self,
        tensor1: &TracedTensor,
        tensor2: &TracedTensor,
        value: f64,
    ) -> FireResult<TracedTensor> {
        self.check_compat(tensor1, "addcdiv")?;
        self.check_compat(tensor2, "addcdiv")?;
        self.record_op(|gb| gb.addcdiv(self.id, tensor1.id, tensor2.id, value))
    }
}

/// Traces a Rust closure `f` using `example_inputs` (shapes, dtypes, and devices) into a
/// ready-to-compile SSA [`IrGraph`].
pub fn trace_fn<F>(example_inputs: &[&Tensor], f: F) -> FireResult<IrGraph>
where
    F: FnOnce(&[TracedTensor]) -> FireResult<Vec<TracedTensor>>,
{
    let tracer = Tracer::shared();
    let mut traced_inputs = Vec::with_capacity(example_inputs.len());
    for inp in example_inputs {
        traced_inputs.push(tracer.input(inp.shape().clone(), inp.dtype(), inp.device())?);
    }
    let outputs = f(&traced_inputs)?;
    tracer.finish(&outputs)
}

/// Traces a Rust closure `f` with optional per-input symbolic dimension annotations (`SymDim`),
/// producing an [`IrGraph`] supporting runtime dynamic shape rebinding via `CompiledGraph::run_dynamic`.
pub fn trace_fn_sym<F>(example_inputs: &[(&Tensor, Option<&[SymDim]>)], f: F) -> FireResult<IrGraph>
where
    F: FnOnce(&[TracedTensor]) -> FireResult<Vec<TracedTensor>>,
{
    let tracer = Tracer::shared();
    let mut traced_inputs = Vec::with_capacity(example_inputs.len());
    for &(inp, sym_opt) in example_inputs {
        let proxy = match sym_opt {
            Some(sym) => tracer.input_sym(sym, inp.shape().clone(), inp.dtype(), inp.device())?,
            None => tracer.input(inp.shape().clone(), inp.dtype(), inp.device())?,
        };
        traced_inputs.push(proxy);
    }
    let outputs = f(&traced_inputs)?;
    tracer.finish(&outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::IrOp;

    #[test]
    fn traced_tensor_records_inverse_hyperbolic_unary_ops() {
        let x = Tensor::from_f32(&[1.5, 2.0], &[2], Device::Cpu).expect("x");
        let graph = trace_fn(&[&x], |ins| {
            let a = ins[0].acosh()?;
            let b = a.asinh()?;
            let c = b.atanh()?;
            Ok(vec![c])
        })
        .expect("trace inverse hyperbolic ops");

        let unary_ops: Vec<UnaryOp> = graph
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                IrOp::Unary { op, .. } => Some(op),
                _ => None,
            })
            .collect();
        assert_eq!(
            unary_ops,
            vec![UnaryOp::Acosh, UnaryOp::Asinh, UnaryOp::Atanh]
        );
    }
}
