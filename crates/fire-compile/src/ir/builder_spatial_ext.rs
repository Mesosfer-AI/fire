//! Extended [`GraphBuilder`] methods for spatial, normalization, pooling, padding,
//! activations, losses, view/shape transforms, reductions, and fused multiply-add ops.

use fire_types::{DType, FireError, FireResult, Shape};

use super::builder_core::GraphBuilder;
use super::ops_graph::{IrNode, IrOp};
use super::shape_inference::{
    infer_adaptive_avg_pool2d_shape, infer_conv1d_shape, infer_conv2d_shape, infer_conv3d_shape,
    infer_gather_shape, infer_grid_sample_shape, infer_index_select_shape, infer_interpolate_shape,
    infer_pad_shape, infer_permute_shape, infer_pool2d_shape, infer_select_shape,
    infer_slice_shape, infer_squeeze_shape, infer_unsqueeze_shape, infer_usize_reduce_shape,
    norm_acc_dtype, validate_norm_param_node,
};
use super::sym_dim::{IrPadMode, ValueId};

impl GraphBuilder {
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
}
