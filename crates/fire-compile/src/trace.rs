//! Functional proxy tracer (`Tracer` + `TracedTensor`) for capturing Rust tensor closures
//! directly into an SSA [`IrGraph`] ready for fusion, liveness planning, and AOT Autograd.

use std::fmt;
use std::sync::{Arc, Mutex};

use fire_backend::{BinaryOp, ReduceOp, UnaryOp};
use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult, Shape};

use crate::ir::{GraphBuilder, IrGraph, SymDim, ValueId};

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
