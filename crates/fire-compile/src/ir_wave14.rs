//! Wave 14 SSA graph builder methods, shape/dtype inference validators, and
//! forward + liveness test coverage for the 24 new [`IrOp`] variants (52 -> 76 ops).

use fire_types::{DType, FireError, FireResult, Shape};

use crate::ir::{
    infer_sdpa_shape, norm_acc_dtype, validate_norm_param_node, GraphBuilder, IrOp, ValueId,
};

/// `FlexAttention` score modification code: standard bidirectional scaled dot-product attention.
pub const FLEX_SCORE_MOD_NOOP: u8 = 0;
/// `FlexAttention` score modification code: autoregressive lower-triangular causal mask.
pub const FLEX_SCORE_MOD_CAUSAL: u8 = 1;
/// `FlexAttention` score modification code: causal sliding-window mask (`window >= 1`).
pub const FLEX_SCORE_MOD_SLIDING_WINDOW: u8 = 2;
/// `FlexAttention` score modification code: ALiBi per-head linear distance bias `slope[h] * (k - q)`.
pub const FLEX_SCORE_MOD_ALIBI: u8 = 3;
/// `FlexAttention` score modification code: tanh logit soft-capping `param * tanh(s / param)`.
pub const FLEX_SCORE_MOD_SOFTCAP: u8 = 4;
/// `FlexAttention` score modification code: tanh logit soft-capping combined with causal masking.
pub const FLEX_SCORE_MOD_SOFTCAP_CAUSAL: u8 = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroupedMmLayout {
    Batched3d3d { g: usize, m: usize, n: usize },
    Ragged2d3d { total_m: usize, g: usize, n: usize },
    Ragged3d2d { g: usize, m: usize, total_n: usize },
    Ragged2d2d { m: usize, g: usize, n: usize },
}

#[inline]
fn is_grouped_mm_float(dtype: DType) -> bool {
    matches!(dtype, DType::F32 | DType::F64 | DType::F16 | DType::BF16)
}

#[inline]
fn is_fp8_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F8E4M3Fn | DType::F8E5M2)
}

impl GraphBuilder {
    /// Appends a grouped matrix multiplication node (`torch.nn.functional.grouped_mm`).
    pub fn grouped_mm(
        &mut self,
        a: ValueId,
        b: ValueId,
        offs: Option<ValueId>,
        bias: Option<ValueId>,
    ) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let a_shape = na.shape.clone();
        let b_shape = nb.shape.clone();
        let a_dtype = na.dtype;
        let b_dtype = nb.dtype;

        let offs_meta = match offs {
            Some(oid) => {
                let no = self.require_node(oid)?;
                Some((no.shape.clone(), no.dtype))
            }
            None => None,
        };
        let bias_meta = match bias {
            Some(bid) => {
                let nbi = self.require_node(bid)?;
                Some((nbi.shape.clone(), nbi.dtype))
            }
            None => None,
        };

        let (_, out_shape, out_dtype) = infer_grouped_mm_shape_dtype(
            &a_shape,
            a_dtype,
            &b_shape,
            b_dtype,
            offs_meta.as_ref().map(|(s, dt)| (s, *dt)),
            bias_meta.as_ref().map(|(s, dt)| (s, *dt)),
            false,
            "GroupedMm",
        )?;
        Ok(self.push_node(IrOp::GroupedMm { a, b, offs, bias }, out_shape, out_dtype))
    }

    /// Appends a scaled grouped matrix multiplication node (`torch._scaled_grouped_mm`).
    pub fn scaled_grouped_mm(
        &mut self,
        a: ValueId,
        b: ValueId,
        scale_a: ValueId,
        scale_b: ValueId,
        offs: Option<ValueId>,
        bias: Option<ValueId>,
    ) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let nsa = self.require_node(scale_a)?;
        let nsb = self.require_node(scale_b)?;
        let a_shape = na.shape.clone();
        let b_shape = nb.shape.clone();
        let a_dtype = na.dtype;
        let b_dtype = nb.dtype;
        let sa_shape = nsa.shape.clone();
        let sb_shape = nsb.shape.clone();
        let sa_dtype = nsa.dtype;
        let sb_dtype = nsb.dtype;

        if !sa_dtype.is_floating_point() || !sb_dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "ScaledGroupedMm: scale_a ({sa_dtype}) and scale_b ({sb_dtype}) must have floating-point dtypes"
            )));
        }

        let offs_meta = match offs {
            Some(oid) => {
                let no = self.require_node(oid)?;
                Some((no.shape.clone(), no.dtype))
            }
            None => None,
        };
        let bias_meta = match bias {
            Some(bid) => {
                let nbi = self.require_node(bid)?;
                Some((nbi.shape.clone(), nbi.dtype))
            }
            None => None,
        };

        let (layout, out_shape, out_dtype) = infer_grouped_mm_shape_dtype(
            &a_shape,
            a_dtype,
            &b_shape,
            b_dtype,
            offs_meta.as_ref().map(|(s, dt)| (s, *dt)),
            bias_meta.as_ref().map(|(s, dt)| (s, *dt)),
            true,
            "ScaledGroupedMm",
        )?;
        validate_scaled_grouped_mm_scale_a(&sa_shape, layout)?;
        validate_scaled_grouped_mm_scale_b(&sb_shape, layout)?;

        Ok(self.push_node(
            IrOp::ScaledGroupedMm {
                a,
                b,
                scale_a,
                scale_b,
                offs,
                bias,
            },
            out_shape,
            out_dtype,
        ))
    }

    /// Appends a Rotary Positional Embedding (`RoPE`) node using precomputed `cos` and `sin` tables.
    pub fn rope(&mut self, x: ValueId, cos: ValueId, sin: ValueId) -> FireResult<ValueId> {
        let nx = self.require_node(x)?;
        let nc = self.require_node(cos)?;
        let ns = self.require_node(sin)?;
        if !nx.dtype.is_floating_point()
            || !nc.dtype.is_floating_point()
            || !ns.dtype.is_floating_point()
        {
            return Err(FireError::DTypeMismatch(format!(
                "RoPE requires floating-point x, cos, and sin, got {}, {}, {}",
                nx.dtype, nc.dtype, ns.dtype
            )));
        }
        if nc.dtype != ns.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "RoPE cos ({}) and sin ({}) dtypes must match",
                nc.dtype, ns.dtype
            )));
        }
        let out_shape = infer_rope_shape(&nx.shape, &nc.shape, &ns.shape)?;
        let out_dtype = nx.dtype;
        Ok(self.push_node(IrOp::RoPE { x, cos, sin }, out_shape, out_dtype))
    }

    /// Appends a chunked fused `Linear + CrossEntropy` loss node (`hidden [N, D]`, `weight [V, D]`,
    /// optional `bias [V]`, `targets [N]`).
    pub fn linear_cross_entropy(
        &mut self,
        hidden: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        targets: ValueId,
        ignore_index: Option<i64>,
        label_smoothing: f64,
    ) -> FireResult<ValueId> {
        let nh = self.require_node(hidden)?;
        let nw = self.require_node(weight)?;
        let nt = self.require_node(targets)?;
        if !nh.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "LinearCrossEntropy hidden must be floating-point, got {}",
                nh.dtype
            )));
        }
        if nh.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "LinearCrossEntropy hidden ({}) and weight ({}) dtypes must match",
                nh.dtype, nw.dtype
            )));
        }
        if !matches!(nt.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "LinearCrossEntropy targets must be I32 or I64, got {}",
                nt.dtype
            )));
        }
        if !label_smoothing.is_finite() || !(0.0..=1.0).contains(&label_smoothing) {
            return Err(FireError::InvalidArgument(format!(
                "LinearCrossEntropy label_smoothing must be finite and in [0.0, 1.0], got {label_smoothing}"
            )));
        }
        let h_shape = nh.shape.clone();
        let w_shape = nw.shape.clone();
        let t_shape = nt.shape.clone();
        let dtype = nh.dtype;
        let bias_shape = if let Some(bid) = bias {
            let nb = self.require_node(bid)?;
            if nb.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "LinearCrossEntropy bias dtype {} does not match hidden dtype {dtype}",
                    nb.dtype
                )));
            }
            Some(nb.shape.clone())
        } else {
            None
        };
        let out_shape =
            infer_linear_cross_entropy_shape(&h_shape, &w_shape, bias_shape.as_ref(), &t_shape)?;
        Ok(self.push_node(
            IrOp::LinearCrossEntropy {
                hidden,
                weight,
                bias,
                targets,
                ignore_index,
                label_smoothing,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a flexible attention node (`score_mod_code`: `0=Noop`, `1=Causal`,
    /// `2=SlidingWindow`, `3=Alibi`, `4=Softcap`, `5=SoftcapCausal`).
    #[allow(clippy::too_many_arguments)]
    pub fn flex_attention(
        &mut self,
        q: ValueId,
        k: ValueId,
        v: ValueId,
        score_mod_code: u8,
        param: f64,
        window: usize,
        enable_gqa: bool,
    ) -> FireResult<ValueId> {
        let nq = self.require_node(q)?;
        let nk = self.require_node(k)?;
        let nv = self.require_node(v)?;
        if nq.dtype != nk.dtype || nq.dtype != nv.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "FlexAttention dtype mismatch: {}, {}, {}",
                nq.dtype, nk.dtype, nv.dtype
            )));
        }
        if !nq.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "FlexAttention requires floating-point dtype, got {}",
                nq.dtype
            )));
        }
        validate_flex_attention_params(score_mod_code, param, window)?;
        let out_shape = infer_sdpa_shape(&nq.shape, &nk.shape, &nv.shape, enable_gqa)?;
        let dtype = nq.dtype;
        Ok(self.push_node(
            IrOp::FlexAttention {
                q,
                k,
                v,
                score_mod_code,
                param,
                window,
                enable_gqa,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a 1D transposed convolution node (`input [N, C_in, L]`,
    /// `weight [C_in, C_out / groups, K]`, optional `bias [C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: usize,
        padding: usize,
        output_padding: usize,
        dilation: usize,
        groups: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "ConvTranspose1d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "ConvTranspose1d dtype mismatch: input {} vs weight {}",
                nx.dtype, nw.dtype
            )));
        }
        let x_shape = nx.shape.clone();
        let w_shape = nw.shape.clone();
        let dtype = nx.dtype;
        let bias_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            if nb.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "ConvTranspose1d bias dtype mismatch: expected {dtype}, got {}",
                    nb.dtype
                )));
            }
            Some(nb.shape.clone())
        } else {
            None
        };
        let out_shape = infer_conv_transpose1d_shape(
            &x_shape,
            &w_shape,
            bias_shape.as_ref(),
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        )?;
        Ok(self.push_node(
            IrOp::ConvTranspose1d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a 2D transposed convolution node (`input [N, C_in, H, W]`,
    /// `weight [C_in, C_out / groups, KH, KW]`, optional `bias [C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose2d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 2],
        padding: [usize; 2],
        output_padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "ConvTranspose2d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "ConvTranspose2d dtype mismatch: input {} vs weight {}",
                nx.dtype, nw.dtype
            )));
        }
        let x_shape = nx.shape.clone();
        let w_shape = nw.shape.clone();
        let dtype = nx.dtype;
        let bias_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            if nb.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "ConvTranspose2d bias dtype mismatch: expected {dtype}, got {}",
                    nb.dtype
                )));
            }
            Some(nb.shape.clone())
        } else {
            None
        };
        let out_shape = infer_conv_transpose2d_shape(
            &x_shape,
            &w_shape,
            bias_shape.as_ref(),
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        )?;
        Ok(self.push_node(
            IrOp::ConvTranspose2d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a 3D transposed convolution node (`input [N, C_in, D, H, W]`,
    /// `weight [C_in, C_out / groups, KD, KH, KW]`, optional `bias [C_out]`).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose3d(
        &mut self,
        input: ValueId,
        weight: ValueId,
        bias: Option<ValueId>,
        stride: [usize; 3],
        padding: [usize; 3],
        output_padding: [usize; 3],
        dilation: [usize; 3],
        groups: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nw = self.require_node(weight)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "ConvTranspose3d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        if nx.dtype != nw.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "ConvTranspose3d dtype mismatch: input {} vs weight {}",
                nx.dtype, nw.dtype
            )));
        }
        let x_shape = nx.shape.clone();
        let w_shape = nw.shape.clone();
        let dtype = nx.dtype;
        let bias_shape = if let Some(b_id) = bias {
            let nb = self.require_node(b_id)?;
            if nb.dtype != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "ConvTranspose3d bias dtype mismatch: expected {dtype}, got {}",
                    nb.dtype
                )));
            }
            Some(nb.shape.clone())
        } else {
            None
        };
        let out_shape = infer_conv_transpose3d_shape(
            &x_shape,
            &w_shape,
            bias_shape.as_ref(),
            stride,
            padding,
            output_padding,
            dilation,
            groups,
        )?;
        Ok(self.push_node(
            IrOp::ConvTranspose3d {
                input,
                weight,
                bias,
                stride,
                padding,
                output_padding,
                dilation,
                groups,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends an Instance Normalization node over 3D `[N, C, L]`, 4D `[N, C, H, W]`, or
    /// 5D `[N, C, D, H, W]` inputs with optional per-channel affine `weight` and `bias`.
    pub fn instance_norm(
        &mut self,
        input: ValueId,
        weight: Option<ValueId>,
        bias: Option<ValueId>,
        eps: f32,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "InstanceNorm requires floating-point input, got {}",
                nx.dtype
            )));
        }
        if !eps.is_finite() || eps < 0.0 {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm eps must be finite and >= 0, got {eps}"
            )));
        }
        let x_shape = nx.shape.clone();
        let x_dtype = nx.dtype;
        let rank = x_shape.rank();
        if !matches!(rank, 3..=5) {
            return Err(FireError::ShapeMismatch(format!(
                "InstanceNorm expects 3D [N, C, L], 4D [N, C, H, W], or 5D [N, C, D, H, W] input, got {x_shape}"
            )));
        }
        let c = x_shape.dims()[1];
        let mut spatial = 1usize;
        for &d in &x_shape.dims()[2..] {
            spatial = spatial.checked_mul(d).ok_or_else(|| {
                FireError::InvalidArgument("InstanceNorm spatial overflow".into())
            })?;
        }
        if spatial <= 1 {
            return Err(FireError::InvalidArgument(format!(
                "InstanceNorm requires more than 1 spatial element, got {x_shape}"
            )));
        }
        let acc_dtype = norm_acc_dtype(x_dtype);
        for (label, opt_id) in [("weight", weight), ("bias", bias)] {
            if let Some(pid) = opt_id {
                let np = self.require_node(pid)?;
                validate_norm_param_node("InstanceNorm", label, np, c, x_dtype, acc_dtype)?;
            }
        }
        Ok(self.push_node(
            IrOp::InstanceNorm {
                input,
                weight,
                bias,
                eps,
            },
            x_shape,
            x_dtype,
        ))
    }

    /// Appends a 2D adaptive max pooling node targeting `[H_out, W_out]`.
    pub fn adaptive_max_pool2d(
        &mut self,
        input: ValueId,
        output_size: [usize; 2],
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if !nx.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "AdaptiveMaxPool2d requires floating-point dtype, got {}",
                nx.dtype
            )));
        }
        let out_shape = infer_adaptive_max_pool2d_shape(&nx.shape, output_size)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::AdaptiveMaxPool2d { input, output_size },
            out_shape,
            dtype,
        ))
    }

    /// Appends an affine sampling grid generator node (`torch.nn.functional.affine_grid`).
    pub fn affine_grid(
        &mut self,
        theta: ValueId,
        size: Vec<usize>,
        align_corners: bool,
    ) -> FireResult<ValueId> {
        let nt = self.require_node(theta)?;
        if !nt.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "AffineGrid requires floating-point theta, got {}",
                nt.dtype
            )));
        }
        let out_shape = infer_affine_grid_shape(&nt.shape, &size)?;
        let dtype = nt.dtype;
        Ok(self.push_node(
            IrOp::AffineGrid {
                theta,
                size,
                align_corners,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a batched pairwise p-norm distance node (`torch.cdist`).
    pub fn cdist(&mut self, x1: ValueId, x2: ValueId, p: f64) -> FireResult<ValueId> {
        let n1 = self.require_node(x1)?;
        let n2 = self.require_node(x2)?;
        if !n1.dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "Cdist requires floating-point dtype, got {}",
                n1.dtype
            )));
        }
        if n1.dtype != n2.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "Cdist dtype mismatch: x1 {} vs x2 {}",
                n1.dtype, n2.dtype
            )));
        }
        let out_shape = infer_cdist_shape(&n1.shape, &n2.shape, p)?;
        let dtype = n1.dtype;
        Ok(self.push_node(IrOp::Cdist { x1, x2, p }, out_shape, dtype))
    }

    /// Appends an N-D Kronecker product node (`torch.kron`).
    pub fn kron(&mut self, a: ValueId, b: ValueId) -> FireResult<ValueId> {
        let na = self.require_node(a)?;
        let nb = self.require_node(b)?;
        let out_shape = infer_kron_shape(&na.shape, &nb.shape)?;
        let dtype = DType::promote(na.dtype, nb.dtype);
        Ok(self.push_node(IrOp::Kron { a, b }, out_shape, dtype))
    }

    /// Appends a sliding-window unfold node along `dim` (`Tensor::unfold`).
    pub fn unfold(
        &mut self,
        input: ValueId,
        dim: usize,
        size: usize,
        step: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_unfold_shape(&nx.shape, dim, size, step)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::Unfold {
                input,
                dim,
                size,
                step,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a cumulative sum node along `dim` (`Tensor::cumsum`).
    pub fn cumsum(&mut self, input: ValueId, dim: usize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let rank = nx.shape.rank();
        if (rank == 0 && dim != 0) || (rank > 0 && dim >= rank) {
            return Err(FireError::InvalidArgument(format!(
                "Cumsum dim {dim} out of range for shape {}",
                nx.shape
            )));
        }
        let out_shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Cumsum { input, dim }, out_shape, dtype))
    }

    /// Appends a top-`k` values node along `dim` (`Tensor::topk`, emitting values).
    pub fn topk(
        &mut self,
        input: ValueId,
        k: usize,
        dim: usize,
        largest: bool,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_topk_shape(&nx.shape, k, dim)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::Topk {
                input,
                k,
                dim,
                largest,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends an out-of-place scatter-add node (`Tensor::scatter_add`).
    pub fn scatter_add(
        &mut self,
        input: ValueId,
        dim: usize,
        index: ValueId,
        src: ValueId,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let ni = self.require_node(index)?;
        let ns = self.require_node(src)?;
        if !matches!(ni.dtype, DType::I32 | DType::I64) {
            return Err(FireError::DTypeMismatch(format!(
                "ScatterAdd index must be I32 or I64, got {}",
                ni.dtype
            )));
        }
        if nx.dtype != ns.dtype {
            return Err(FireError::DTypeMismatch(format!(
                "ScatterAdd src dtype {} does not match input dtype {}",
                ns.dtype, nx.dtype
            )));
        }
        let out_shape = infer_scatter_add_shape(&nx.shape, dim, &ni.shape, &ns.shape)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::ScatterAdd {
                input,
                dim,
                index,
                src,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends an upper-triangular masking node over the last two dimensions (`Tensor::triu`).
    pub fn triu(&mut self, input: ValueId, diagonal: isize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if nx.shape.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Triu requires rank >= 2, got {}",
                nx.shape
            )));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Triu { input, diagonal }, shape, dtype))
    }

    /// Appends a lower-triangular masking node over the last two dimensions (`Tensor::tril`).
    pub fn tril(&mut self, input: ValueId, diagonal: isize) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        if nx.shape.rank() < 2 {
            return Err(FireError::ShapeMismatch(format!(
                "Tril requires rank >= 2, got {}",
                nx.shape
            )));
        }
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Tril { input, diagonal }, shape, dtype))
    }

    /// Appends a masked fill node replacing `input` elements where `mask` is `true` with `value`.
    pub fn masked_fill(
        &mut self,
        input: ValueId,
        mask: ValueId,
        value: f64,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let nm = self.require_node(mask)?;
        if nm.dtype != DType::Bool {
            return Err(FireError::DTypeMismatch(format!(
                "MaskedFill mask must be Bool, got {}",
                nm.dtype
            )));
        }
        let out_shape = Shape::broadcast(&nx.shape, &nm.shape)?;
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::MaskedFill { input, mask, value }, out_shape, dtype))
    }

    /// Appends a circular shift node along `dims` (pass empty `dims` with 1 shift for flat roll).
    pub fn roll(
        &mut self,
        input: ValueId,
        shifts: Vec<isize>,
        dims: Vec<usize>,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        validate_roll_args(&nx.shape, &shifts, &dims)?;
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::Roll {
                input,
                shifts,
                dims,
            },
            shape,
            dtype,
        ))
    }

    /// Appends an axis-reversal flip node along each unique dimension in `dims`.
    pub fn flip(&mut self, input: ValueId, dims: Vec<usize>) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        validate_flip_dims(&nx.shape, &dims)?;
        let shape = nx.shape.clone();
        let dtype = nx.dtype;
        Ok(self.push_node(IrOp::Flip { input, dims }, shape, dtype))
    }

    /// Appends a slice-repeating `repeat_interleave` node along `dim`.
    pub fn repeat_interleave(
        &mut self,
        input: ValueId,
        repeats: usize,
        dim: usize,
    ) -> FireResult<ValueId> {
        let nx = self.require_node(input)?;
        let out_shape = infer_repeat_interleave_shape(&nx.shape, repeats, dim)?;
        let dtype = nx.dtype;
        Ok(self.push_node(
            IrOp::RepeatInterleave {
                input,
                repeats,
                dim,
            },
            out_shape,
            dtype,
        ))
    }

    /// Appends a fused divide-add node `input + value * tensor1 / tensor2` (`Tensor::addcdiv`).
    pub fn addcdiv(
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
                "Addcdiv requires floating-point dtypes, got {}, {}, {}",
                ni.dtype, nt1.dtype, nt2.dtype
            )));
        }
        if !value.is_finite() {
            return Err(FireError::InvalidArgument(format!(
                "Addcdiv value must be finite, got {value}"
            )));
        }
        let t12_shape = Shape::broadcast(&nt1.shape, &nt2.shape)?;
        let out_shape = Shape::broadcast(&ni.shape, &t12_shape)?;
        let dtype = DType::promote(ni.dtype, DType::promote(nt1.dtype, nt2.dtype));
        Ok(self.push_node(
            IrOp::Addcdiv {
                input,
                tensor1,
                tensor2,
                value,
            },
            out_shape,
            dtype,
        ))
    }
}

// ============================================================================
// Shape & Parameter Validation Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn infer_grouped_mm_shape_dtype(
    a_shape: &Shape,
    a_dtype: DType,
    b_shape: &Shape,
    b_dtype: DType,
    offs: Option<(&Shape, DType)>,
    bias: Option<(&Shape, DType)>,
    allow_fp8: bool,
    op: &str,
) -> FireResult<(GroupedMmLayout, Shape, DType)> {
    if let Some((os, odt)) = offs {
        if odt != DType::I32 {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: offs must have dtype I32, got {odt}"
            )));
        }
        if os.rank() != 1 {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: offs must be 1D, got {os}"
            )));
        }
    }
    if let Some((_, bdt)) = bias {
        if !is_grouped_mm_float(bdt) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: bias requires F32, F64, F16, or BF16 dtype, got {bdt}"
            )));
        }
    }

    if allow_fp8 {
        if !a_dtype.is_floating_point() || !b_dtype.is_floating_point() {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: expected floating-point inputs, got {a_dtype} and {b_dtype}"
            )));
        }
        if !is_fp8_dtype(a_dtype) && !is_fp8_dtype(b_dtype) && a_dtype != b_dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: mat_a ({a_dtype}) and mat_b ({b_dtype}) dtypes must match"
            )));
        }
    } else {
        if !is_grouped_mm_float(a_dtype) || !is_grouped_mm_float(b_dtype) {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: requires F32, F64, F16, or BF16 inputs, got {a_dtype} and {b_dtype}"
            )));
        }
        if a_dtype != b_dtype {
            return Err(FireError::DTypeMismatch(format!(
                "{op}: mat_a ({a_dtype}) and mat_b ({b_dtype}) dtypes must match"
            )));
        }
    }

    let out_dtype = if is_fp8_dtype(a_dtype) || is_fp8_dtype(b_dtype) {
        DType::F32
    } else {
        a_dtype
    };

    let ad = a_shape.dims();
    let bd = b_shape.dims();
    let (layout, out_shape) = match (ad.len(), bd.len()) {
        (3, 3) => {
            if offs.is_some() {
                return Err(FireError::InvalidArgument(format!(
                    "{op}: offs must be None when both mat_a and mat_b are 3D"
                )));
            }
            let (g_a, m, k_a) = (ad[0], ad[1], ad[2]);
            let (g_b, k_b, n) = (bd[0], bd[1], bd[2]);
            if g_a != g_b || k_a != k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 3D shapes {a_shape} and {b_shape}"
                )));
            }
            (
                GroupedMmLayout::Batched3d3d { g: g_a, m, n },
                Shape::try_new(&[g_a, m, n])?,
            )
        }
        (2, 3) => {
            let (os, _) = offs.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: offs is required for 2D x 3D grouped_mm"))
            })?;
            let (total_m, k_a) = (ad[0], ad[1]);
            let (g, k_b, n) = (bd[0], bd[1], bd[2]);
            if k_a != k_b || os.dims()[0] != g {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 2D x 3D shapes {a_shape}, {b_shape}, offs {os}"
                )));
            }
            (
                GroupedMmLayout::Ragged2d3d { total_m, g, n },
                Shape::try_new(&[total_m, n])?,
            )
        }
        (3, 2) => {
            let (os, _) = offs.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: offs is required for 3D x 2D grouped_mm"))
            })?;
            let (g, m, k_a) = (ad[0], ad[1], ad[2]);
            let (k_b, total_n) = (bd[0], bd[1]);
            if k_a != k_b || os.dims()[0] != g {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 3D x 2D shapes {a_shape}, {b_shape}, offs {os}"
                )));
            }
            (
                GroupedMmLayout::Ragged3d2d { g, m, total_n },
                Shape::try_new(&[m, total_n])?,
            )
        }
        (2, 2) => {
            let (os, _) = offs.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: offs is required for 2D x 2D grouped_mm"))
            })?;
            let (m, total_k_a) = (ad[0], ad[1]);
            let (total_k_b, n) = (bd[0], bd[1]);
            if total_k_a != total_k_b {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: incompatible 2D x 2D shapes {a_shape} and {b_shape}"
                )));
            }
            let g = os.dims()[0];
            (
                GroupedMmLayout::Ragged2d2d { m, g, n },
                Shape::try_new(&[g, m, n])?,
            )
        }
        (ra, rb) => {
            return Err(FireError::ShapeMismatch(format!(
                "{op}: mat_a and mat_b must be 2D or 3D, got ranks ({ra}, {rb})"
            )));
        }
    };

    if let Some((bs, _)) = bias {
        validate_grouped_mm_bias_shape(bs, layout, op)?;
    }

    Ok((layout, out_shape, out_dtype))
}

fn validate_grouped_mm_bias_shape(
    bias: &Shape,
    layout: GroupedMmLayout,
    op: &str,
) -> FireResult<()> {
    let dims = bias.dims();
    match layout {
        GroupedMmLayout::Batched3d3d { g, n, .. }
        | GroupedMmLayout::Ragged2d3d { g, n, .. }
        | GroupedMmLayout::Ragged2d2d { g, n, .. } => {
            let target = Shape::try_new(&[g, n])?;
            let ok = bias.rank() <= 2 && Shape::broadcast(bias, &target).is_ok_and(|s| s == target);
            if !ok {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: bias shape {bias} is not broadcastable to [{g}, {n}]"
                )));
            }
            Ok(())
        }
        GroupedMmLayout::Ragged3d2d { g, total_n, .. } => {
            if dims == [g, 1]
                || (dims.len() == 2 && dims[0] == 1 && (dims[1] == total_n || dims[1] == 1))
            {
                return Ok(());
            }
            let target = Shape::try_new(&[total_n])?;
            let ok = bias.rank() <= 1 && Shape::broadcast(bias, &target).is_ok_and(|s| s == target);
            if !ok {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: bias shape {bias} is not broadcastable to [{total_n}] or [{g}, 1]"
                )));
            }
            Ok(())
        }
    }
}

fn validate_scaled_grouped_mm_scale_a(scale: &Shape, layout: GroupedMmLayout) -> FireResult<()> {
    let dims = scale.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok(());
    }
    match layout {
        GroupedMmLayout::Batched3d3d { g, m, .. } | GroupedMmLayout::Ragged3d2d { g, m, .. } => {
            let valid = (dims.len() == 1 && (dims[0] == g || dims[0] == m))
                || (dims.len() == 2
                    && (dims[0] == g || dims[0] == 1)
                    && (dims[1] == m || dims[1] == 1))
                || (dims.len() == 3
                    && dims[2] == 1
                    && (dims[0] == g || dims[0] == 1)
                    && (dims[1] == m || dims[1] == 1));
            if !valid {
                return Err(FireError::ShapeMismatch(format!(
                    "ScaledGroupedMm: scale_a shape {scale} incompatible with groups={g}, rows={m}"
                )));
            }
            Ok(())
        }
        GroupedMmLayout::Ragged2d3d { total_m, g, .. } => {
            let valid = (dims.len() == 1 || (dims.len() == 2 && dims[1] == 1))
                && (dims[0] == total_m || dims[0] == g);
            if !valid {
                return Err(FireError::ShapeMismatch(format!(
                    "ScaledGroupedMm: scale_a shape {scale} incompatible with total_m={total_m}, groups={g}"
                )));
            }
            Ok(())
        }
        GroupedMmLayout::Ragged2d2d { m, g, .. } => {
            let valid = (dims.len() == 1 && (dims[0] == m || dims[0] == g))
                || (dims.len() == 2
                    && ((dims[0] == m && dims[1] == 1)
                        || ((dims[0] == g || dims[0] == 1) && (dims[1] == m || dims[1] == 1))))
                || (dims.len() == 3
                    && dims[2] == 1
                    && (dims[0] == g || dims[0] == 1)
                    && (dims[1] == m || dims[1] == 1));
            if !valid {
                return Err(FireError::ShapeMismatch(format!(
                    "ScaledGroupedMm: scale_a shape {scale} incompatible with rows={m}, groups={g}"
                )));
            }
            Ok(())
        }
    }
}

fn validate_scaled_grouped_mm_scale_b(scale: &Shape, layout: GroupedMmLayout) -> FireResult<()> {
    let dims = scale.dims();
    if dims.is_empty() || dims == [1] || dims == [1, 1] || dims == [1, 1, 1] {
        return Ok(());
    }
    match layout {
        GroupedMmLayout::Batched3d3d { g, n, .. }
        | GroupedMmLayout::Ragged2d3d { g, n, .. }
        | GroupedMmLayout::Ragged2d2d { g, n, .. } => {
            let valid = (dims.len() == 1 && (dims[0] == g || dims[0] == n))
                || (dims.len() == 2
                    && (dims[0] == g || dims[0] == 1)
                    && (dims[1] == n || dims[1] == 1))
                || (dims.len() == 3
                    && dims[1] == 1
                    && (dims[0] == g || dims[0] == 1)
                    && (dims[2] == n || dims[2] == 1));
            if !valid {
                return Err(FireError::ShapeMismatch(format!(
                    "ScaledGroupedMm: scale_b shape {scale} incompatible with groups={g}, cols={n}"
                )));
            }
            Ok(())
        }
        GroupedMmLayout::Ragged3d2d { g, total_n, .. } => {
            let valid = (dims.len() == 1 && (dims[0] == total_n || dims[0] == g))
                || (dims.len() == 2
                    && ((dims[0] == 1 && dims[1] == total_n) || (dims[0] == g && dims[1] == 1)));
            if !valid {
                return Err(FireError::ShapeMismatch(format!(
                    "ScaledGroupedMm: scale_b shape {scale} incompatible with groups={g}, total_n={total_n}"
                )));
            }
            Ok(())
        }
    }
}

/// Validates shapes for `RoPE { x, cos, sin }` supporting both half-dim `[..., D/2]`
/// (including `[T, D/2]`) and full-dim `[..., D]` (including `[T, D]`) rotary tables.
pub(crate) fn infer_rope_shape(x: &Shape, cos: &Shape, sin: &Shape) -> FireResult<Shape> {
    if x.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "RoPE expects x with rank >= 2 ([..., T, D]), got {x}"
        )));
    }
    let d = *x.dims().last().unwrap_or(&0);
    if d == 0 || !d.is_multiple_of(2) {
        return Err(FireError::ShapeMismatch(format!(
            "RoPE requires positive even trailing head_dim D, got {x}"
        )));
    }
    if cos != sin {
        return Err(FireError::ShapeMismatch(format!(
            "RoPE cos ({cos}) and sin ({sin}) shapes must match"
        )));
    }
    if cos.rank() == 0 || cos.rank() > x.rank() {
        return Err(FireError::ShapeMismatch(format!(
            "RoPE cos/sin shape {cos} must have rank in 1..={} for x {x}",
            x.rank()
        )));
    }
    let half = d / 2;
    let mut half_dims = x.dims().to_vec();
    if let Some(last) = half_dims.last_mut() {
        *last = half;
    }
    let half_shape = Shape::from(half_dims);

    let cos_last = *cos.dims().last().unwrap_or(&0);
    let matches_half =
        cos_last == half && Shape::broadcast(&half_shape, cos).is_ok_and(|s| s == half_shape);
    let matches_full = cos_last == d && Shape::broadcast(x, cos).is_ok_and(|s| s == *x);

    if !matches_half && !matches_full {
        return Err(FireError::ShapeMismatch(format!(
            "RoPE cos/sin shape {cos} is incompatible with x {x} (expected broadcastable to {half_shape} or {x})"
        )));
    }
    Ok(x.clone())
}

/// Validates and computes output shape (scalar `[]`) for `LinearCrossEntropy`.
pub(crate) fn infer_linear_cross_entropy_shape(
    hidden: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    targets: &Shape,
) -> FireResult<Shape> {
    if hidden.rank() != 2 || weight.rank() != 2 || targets.rank() != 1 {
        return Err(FireError::ShapeMismatch(format!(
            "LinearCrossEntropy expects hidden [N, D], weight [V, D], targets [N], got {hidden}, {weight}, {targets}"
        )));
    }
    let (n, d) = (hidden.dims()[0], hidden.dims()[1]);
    let (v, w_d) = (weight.dims()[0], weight.dims()[1]);
    if w_d != d || targets.dims()[0] != n {
        return Err(FireError::ShapeMismatch(format!(
            "LinearCrossEntropy shape mismatch: hidden={hidden}, weight={weight}, targets={targets}"
        )));
    }
    if v == 0 {
        return Err(FireError::InvalidArgument(
            "LinearCrossEntropy requires vocab size V > 0".into(),
        ));
    }
    if let Some(b) = bias {
        if b.rank() != 1 || b.dims()[0] != v {
            return Err(FireError::ShapeMismatch(format!(
                "LinearCrossEntropy bias shape {b} must match [{v}]"
            )));
        }
    }
    Ok(Shape::scalar())
}

/// Validates `FlexAttention` `score_mod_code`, `param`, and `window`.
pub(crate) fn validate_flex_attention_params(
    score_mod_code: u8,
    param: f64,
    window: usize,
) -> FireResult<()> {
    if !param.is_finite() {
        return Err(FireError::InvalidArgument(format!(
            "FlexAttention param must be finite, got {param}"
        )));
    }
    match score_mod_code {
        FLEX_SCORE_MOD_NOOP | FLEX_SCORE_MOD_CAUSAL | FLEX_SCORE_MOD_ALIBI => Ok(()),
        FLEX_SCORE_MOD_SLIDING_WINDOW => {
            if window == 0 {
                return Err(FireError::InvalidArgument(
                    "FlexAttention SlidingWindow (code 2) requires window >= 1".into(),
                ));
            }
            Ok(())
        }
        FLEX_SCORE_MOD_SOFTCAP | FLEX_SCORE_MOD_SOFTCAP_CAUSAL => {
            if param <= 0.0 {
                return Err(FireError::InvalidArgument(format!(
                    "FlexAttention Softcap (code {score_mod_code}) requires param > 0.0, got {param}"
                )));
            }
            Ok(())
        }
        other => Err(FireError::InvalidArgument(format!(
            "Unsupported FlexAttention score_mod_code {other} (expected 0=Noop, 1=Causal, 2=SlidingWindow, 3=Alibi, 4=Softcap, 5=SoftcapCausal)"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn conv_transpose_out_dim(
    in_dim: usize,
    k: usize,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
    op_name: &str,
    axis_name: &str,
) -> FireResult<usize> {
    if stride == 0 || dilation == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: stride ({stride}) and dilation ({dilation}) must be >= 1"
        )));
    }
    if output_padding >= stride && output_padding >= dilation {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: output_padding ({output_padding}) must be smaller than either stride ({stride}) or dilation ({dilation}) on {axis_name}"
        )));
    }
    if in_dim == 0 || k == 0 {
        return Err(FireError::InvalidArgument(format!(
            "{op_name}: input dim ({in_dim}) and kernel size ({k}) must be > 0 on {axis_name}"
        )));
    }
    let t1 = (in_dim as i128 - 1)
        .checked_mul(stride as i128)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: stride overflow")))?;
    let t2 = 2i128
        .checked_mul(padding as i128)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: padding overflow")))?;
    let t3 = (dilation as i128)
        .checked_mul(k as i128 - 1)
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: dilation overflow")))?;
    let out_i128 = t1
        .checked_sub(t2)
        .and_then(|v| v.checked_add(t3))
        .and_then(|v| v.checked_add(output_padding as i128))
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| FireError::InvalidArgument(format!("{op_name}: output size overflow")))?;
    if out_i128 <= 0 || out_i128 > usize::MAX as i128 {
        return Err(FireError::ShapeMismatch(format!(
            "{op_name}: calculated output size ({out_i128}) is invalid on {axis_name}"
        )));
    }
    Ok(out_i128 as usize)
}

/// Validates and computes output shape `[N, C_out, L_out]` for 1D transposed convolution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_conv_transpose1d_shape(
    input: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    stride: usize,
    padding: usize,
    output_padding: usize,
    dilation: usize,
    groups: usize,
) -> FireResult<Shape> {
    if groups == 0 {
        return Err(FireError::InvalidArgument(
            "ConvTranspose1d requires groups >= 1".into(),
        ));
    }
    if input.rank() != 3 || weight.rank() != 3 {
        return Err(FireError::ShapeMismatch(format!(
            "ConvTranspose1d expects 3D input [N, C_in, L] and 3D weight [C_in, C_out/groups, K], got {input} and {weight}"
        )));
    }
    let (n, c_in, l_in) = (input.dims()[0], input.dims()[1], input.dims()[2]);
    let (w_cin, c_out_g, k) = (weight.dims()[0], weight.dims()[1], weight.dims()[2]);
    if !c_in.is_multiple_of(groups) || w_cin != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "ConvTranspose1d channel/groups mismatch: input={input}, weight={weight}, groups={groups}"
        )));
    }
    let c_out = c_out_g
        .checked_mul(groups)
        .ok_or_else(|| FireError::InvalidArgument("ConvTranspose1d C_out overflow".into()))?;
    if let Some(b) = bias {
        if b.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose1d bias shape {b} must match [{c_out}]"
            )));
        }
    }
    let l_out = conv_transpose_out_dim(
        l_in,
        k,
        stride,
        padding,
        output_padding,
        dilation,
        "ConvTranspose1d",
        "L",
    )?;
    Shape::try_new(&[n, c_out, l_out])
}

/// Validates and computes output shape `[N, C_out, H_out, W_out]` for 2D transposed convolution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_conv_transpose2d_shape(
    input: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    stride: [usize; 2],
    padding: [usize; 2],
    output_padding: [usize; 2],
    dilation: [usize; 2],
    groups: usize,
) -> FireResult<Shape> {
    if groups == 0 {
        return Err(FireError::InvalidArgument(
            "ConvTranspose2d requires groups >= 1".into(),
        ));
    }
    if input.rank() != 4 || weight.rank() != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "ConvTranspose2d expects 4D input [N, C_in, H, W] and 4D weight [C_in, C_out/groups, KH, KW], got {input} and {weight}"
        )));
    }
    let id = input.dims();
    let wd = weight.dims();
    let (n, c_in, h_in, w_in) = (id[0], id[1], id[2], id[3]);
    let (w_cin, c_out_g, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
    if !c_in.is_multiple_of(groups) || w_cin != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "ConvTranspose2d channel/groups mismatch: input={input}, weight={weight}, groups={groups}"
        )));
    }
    let c_out = c_out_g
        .checked_mul(groups)
        .ok_or_else(|| FireError::InvalidArgument("ConvTranspose2d C_out overflow".into()))?;
    if let Some(b) = bias {
        if b.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose2d bias shape {b} must match [{c_out}]"
            )));
        }
    }
    let h_out = conv_transpose_out_dim(
        h_in,
        kh,
        stride[0],
        padding[0],
        output_padding[0],
        dilation[0],
        "ConvTranspose2d",
        "H",
    )?;
    let w_out = conv_transpose_out_dim(
        w_in,
        kw,
        stride[1],
        padding[1],
        output_padding[1],
        dilation[1],
        "ConvTranspose2d",
        "W",
    )?;
    Shape::try_new(&[n, c_out, h_out, w_out])
}

/// Validates and computes output shape `[N, C_out, D_out, H_out, W_out]` for 3D transposed convolution.
#[allow(clippy::too_many_arguments)]
pub(crate) fn infer_conv_transpose3d_shape(
    input: &Shape,
    weight: &Shape,
    bias: Option<&Shape>,
    stride: [usize; 3],
    padding: [usize; 3],
    output_padding: [usize; 3],
    dilation: [usize; 3],
    groups: usize,
) -> FireResult<Shape> {
    if groups == 0 {
        return Err(FireError::InvalidArgument(
            "ConvTranspose3d requires groups >= 1".into(),
        ));
    }
    if input.rank() != 5 || weight.rank() != 5 {
        return Err(FireError::ShapeMismatch(format!(
            "ConvTranspose3d expects 5D input [N, C_in, D, H, W] and 5D weight [C_in, C_out/groups, KD, KH, KW], got {input} and {weight}"
        )));
    }
    let id = input.dims();
    let wd = weight.dims();
    let (n, c_in, d_in, h_in, w_in) = (id[0], id[1], id[2], id[3], id[4]);
    let (w_cin, c_out_g, kd, kh, kw) = (wd[0], wd[1], wd[2], wd[3], wd[4]);
    if !c_in.is_multiple_of(groups) || w_cin != c_in {
        return Err(FireError::ShapeMismatch(format!(
            "ConvTranspose3d channel/groups mismatch: input={input}, weight={weight}, groups={groups}"
        )));
    }
    let c_out = c_out_g
        .checked_mul(groups)
        .ok_or_else(|| FireError::InvalidArgument("ConvTranspose3d C_out overflow".into()))?;
    if let Some(b) = bias {
        if b.dims() != [c_out] {
            return Err(FireError::ShapeMismatch(format!(
                "ConvTranspose3d bias shape {b} must match [{c_out}]"
            )));
        }
    }
    let d_out = conv_transpose_out_dim(
        d_in,
        kd,
        stride[0],
        padding[0],
        output_padding[0],
        dilation[0],
        "ConvTranspose3d",
        "D",
    )?;
    let h_out = conv_transpose_out_dim(
        h_in,
        kh,
        stride[1],
        padding[1],
        output_padding[1],
        dilation[1],
        "ConvTranspose3d",
        "H",
    )?;
    let w_out = conv_transpose_out_dim(
        w_in,
        kw,
        stride[2],
        padding[2],
        output_padding[2],
        dilation[2],
        "ConvTranspose3d",
        "W",
    )?;
    Shape::try_new(&[n, c_out, d_out, h_out, w_out])
}

/// Validates and computes output shape for 3D `[C, H, W]` or 4D `[N, C, H, W]` `AdaptiveMaxPool2d`.
pub(crate) fn infer_adaptive_max_pool2d_shape(
    input: &Shape,
    output_size: [usize; 2],
) -> FireResult<Shape> {
    let rank = input.rank();
    if rank != 3 && rank != 4 {
        return Err(FireError::ShapeMismatch(format!(
            "AdaptiveMaxPool2d expects 3D [C, H, W] or 4D [N, C, H, W] input, got {input}"
        )));
    }
    let [oh, ow] = output_size;
    if oh == 0 || ow == 0 {
        return Err(FireError::InvalidArgument(format!(
            "AdaptiveMaxPool2d requires positive output_size, got {output_size:?}"
        )));
    }
    let dims = input.dims();
    if dims[rank - 2] == 0 || dims[rank - 1] == 0 {
        return Err(FireError::InvalidArgument(format!(
            "AdaptiveMaxPool2d requires non-zero spatial input dims, got {input}"
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims[rank - 2] = oh;
    out_dims[rank - 1] = ow;
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape (`[N, H, W, 2]` or `[N, D, H, W, 3]`) for `AffineGrid`.
pub(crate) fn infer_affine_grid_shape(theta: &Shape, size: &[usize]) -> FireResult<Shape> {
    let (rows, cols) = match size.len() {
        4 => (2usize, 3usize),
        5 => (3usize, 4usize),
        other => {
            return Err(FireError::InvalidArgument(format!(
                "AffineGrid size must be 4D or 5D, got {other}D ({size:?})"
            )));
        }
    };
    if size.contains(&0) {
        return Err(FireError::InvalidArgument(format!(
            "AffineGrid requires non-zero positive output size, got {size:?}"
        )));
    }
    let expected_theta = [size[0], rows, cols];
    if theta.dims() != expected_theta {
        return Err(FireError::ShapeMismatch(format!(
            "AffineGrid expected theta shape {expected_theta:?} for size {size:?}, got {theta}"
        )));
    }
    if size.len() == 4 {
        Shape::try_new(&[size[0], size[2], size[3], 2])
    } else {
        Shape::try_new(&[size[0], size[2], size[3], size[4], 3])
    }
}

/// Validates and computes output shape `[..., P, R]` for `Cdist`.
pub(crate) fn infer_cdist_shape(x1: &Shape, x2: &Shape, p: f64) -> FireResult<Shape> {
    if p.is_nan() || p < 0.0 {
        return Err(FireError::InvalidArgument(format!(
            "Cdist p must be non-negative, got {p}"
        )));
    }
    let r1 = x1.rank();
    let r2 = x2.rank();
    if r1 < 2 || r2 < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "Cdist requires inputs of rank >= 2, got {x1} and {x2}"
        )));
    }
    let d1 = x1.dims();
    let d2 = x2.dims();
    if d1[r1 - 1] != d2[r2 - 1] {
        return Err(FireError::ShapeMismatch(format!(
            "Cdist trailing feature dims must match, got {} and {} ({x1} vs {x2})",
            d1[r1 - 1],
            d2[r2 - 1]
        )));
    }
    let b1 = Shape::new(&d1[..r1 - 2]);
    let b2 = Shape::new(&d2[..r2 - 2]);
    let out_batch = Shape::broadcast(&b1, &b2)?;
    let mut out_dims = Vec::with_capacity(out_batch.rank() + 2);
    out_dims.extend_from_slice(out_batch.dims());
    out_dims.push(d1[r1 - 2]);
    out_dims.push(d2[r2 - 2]);
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for N-D Kronecker product `Kron`.
pub(crate) fn infer_kron_shape(a: &Shape, b: &Shape) -> FireResult<Shape> {
    let max_dim = a.rank().max(b.rank());
    if max_dim == 0 {
        return Ok(Shape::scalar());
    }
    let pad_a = max_dim - a.rank();
    let pad_b = max_dim - b.rank();
    let mut out_dims = Vec::with_capacity(max_dim);
    for i in 0..max_dim {
        let da = if i >= pad_a { a.dims()[i - pad_a] } else { 1 };
        let db = if i >= pad_b { b.dims()[i - pad_b] } else { 1 };
        let prod = da.checked_mul(db).ok_or_else(|| {
            FireError::InvalidArgument(format!("Kron output dim {i} overflow ({da} * {db})"))
        })?;
        out_dims.push(prod);
    }
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for sliding-window `Unfold`.
pub(crate) fn infer_unfold_shape(
    shape: &Shape,
    dim: usize,
    size: usize,
    step: usize,
) -> FireResult<Shape> {
    if step == 0 {
        return Err(FireError::InvalidArgument("Unfold step must be > 0".into()));
    }
    if shape.rank() == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "Unfold dim {dim} out of range for 0-D scalar"
            )));
        }
        if size > 1 {
            return Err(FireError::InvalidArgument(format!(
                "Unfold size {size} exceeds scalar dimension size 1"
            )));
        }
        return Shape::try_new(&[size]);
    }
    if dim >= shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "Unfold dim {dim} out of range for shape {shape}"
        )));
    }
    let dim_size = shape.dims()[dim];
    if size > dim_size {
        return Err(FireError::InvalidArgument(format!(
            "Unfold size {size} exceeds dim {dim} size {dim_size}"
        )));
    }
    let new_len = ((dim_size - size) / step)
        .checked_add(1)
        .ok_or_else(|| FireError::OutOfBounds("Unfold output length overflow".into()))?;
    let mut out_dims = Vec::with_capacity(shape.rank() + 1);
    out_dims.extend_from_slice(shape.dims());
    out_dims[dim] = new_len;
    out_dims.push(size);
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for `Topk`.
pub(crate) fn infer_topk_shape(shape: &Shape, k: usize, dim: usize) -> FireResult<Shape> {
    if shape.rank() == 0 {
        if dim != 0 {
            return Err(FireError::InvalidArgument(format!(
                "Topk dim {dim} out of range for 0-D scalar"
            )));
        }
        if k > 1 {
            return Err(FireError::OutOfBounds(format!(
                "Topk k ({k}) out of range for 0-D scalar"
            )));
        }
        return if k == 0 {
            Shape::try_new(&[0])
        } else {
            Ok(Shape::scalar())
        };
    }
    if dim >= shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "Topk dim {dim} out of range for shape {shape}"
        )));
    }
    let axis = shape.dims()[dim];
    if k > axis {
        return Err(FireError::OutOfBounds(format!(
            "Topk k ({k}) out of range for dim {dim} (size {axis})"
        )));
    }
    if axis > i32::MAX as usize {
        return Err(FireError::OutOfBounds(format!(
            "Topk dim {dim} size {axis} exceeds I32 range"
        )));
    }
    let mut out_dims = shape.dims().to_vec();
    out_dims[dim] = k;
    Shape::try_new(&out_dims)
}

/// Validates and computes output shape for `ScatterAdd`.
pub(crate) fn infer_scatter_add_shape(
    input: &Shape,
    dim: usize,
    index: &Shape,
    src: &Shape,
) -> FireResult<Shape> {
    let rank = input.rank();
    if (rank == 0 && dim != 0) || (rank > 0 && dim >= rank) {
        return Err(FireError::InvalidArgument(format!(
            "ScatterAdd dim {dim} out of range for shape {input}"
        )));
    }
    if index.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "ScatterAdd index rank {} != input rank {rank}",
            index.rank()
        )));
    }
    if src.rank() != rank {
        return Err(FireError::ShapeMismatch(format!(
            "ScatterAdd src rank {} != input rank {rank}",
            src.rank()
        )));
    }
    if rank > 0 {
        for (k, (&id, &sd)) in index.dims().iter().zip(input.dims()).enumerate() {
            if k != dim && id > sd {
                return Err(FireError::ShapeMismatch(format!(
                    "ScatterAdd index shape {index} exceeds input shape {input} at dim {k}"
                )));
            }
        }
    }
    if index.dims().iter().zip(src.dims()).any(|(&i, &s)| i > s) {
        return Err(FireError::ShapeMismatch(format!(
            "ScatterAdd index shape {index} incompatible with src shape {src}"
        )));
    }
    Ok(input.clone())
}

fn validate_roll_args(shape: &Shape, shifts: &[isize], dims: &[usize]) -> FireResult<()> {
    if shifts.is_empty() {
        return Err(FireError::InvalidArgument(
            "Roll shifts cannot be empty".into(),
        ));
    }
    if dims.is_empty() {
        if shifts.len() != 1 {
            return Err(FireError::InvalidArgument(format!(
                "Roll requires dims to be specified when {} shifts are given",
                shifts.len()
            )));
        }
        return Ok(());
    }
    if shifts.len() != dims.len() {
        return Err(FireError::InvalidArgument(format!(
            "Roll shifts length ({}) must match dims length ({})",
            shifts.len(),
            dims.len()
        )));
    }
    let rank = shape.rank();
    for &d in dims {
        if (rank == 0 && d != 0) || (rank > 0 && d >= rank) {
            return Err(FireError::InvalidArgument(format!(
                "Roll dim {d} out of range for shape {shape}"
            )));
        }
    }
    Ok(())
}

fn validate_flip_dims(shape: &Shape, dims: &[usize]) -> FireResult<()> {
    let rank = shape.rank();
    let mut seen = vec![false; rank];
    for &d in dims {
        if d >= rank {
            return Err(FireError::InvalidArgument(format!(
                "Flip dim {d} out of range for shape {shape}"
            )));
        }
        if seen[d] {
            return Err(FireError::InvalidArgument(format!(
                "Flip duplicate dimension {d}"
            )));
        }
        seen[d] = true;
    }
    Ok(())
}

/// Validates and computes output shape for `RepeatInterleave`.
pub(crate) fn infer_repeat_interleave_shape(
    shape: &Shape,
    repeats: usize,
    dim: usize,
) -> FireResult<Shape> {
    if shape.rank() == 0 || dim >= shape.rank() {
        return Err(FireError::InvalidArgument(format!(
            "RepeatInterleave dim {dim} out of range for shape {shape}"
        )));
    }
    let mut out_dims = shape.dims().to_vec();
    out_dims[dim] = out_dims[dim]
        .checked_mul(repeats)
        .ok_or_else(|| FireError::InvalidArgument("RepeatInterleave output dim overflow".into()))?;
    Shape::try_new(&out_dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::CompiledGraph;
    use crate::liveness::plan_memory;
    use crate::trace::trace_fn;
    use fire_backend::cpu::spatial_ext::{
        ConvTranspose1dParams, ConvTranspose2dParams, ConvTranspose3dParams,
    };
    use fire_backend::{CrossEntropyOpts, ReductionMode};
    use fire_tensor::{grouped_mm, scaled_grouped_mm, Tensor};
    use fire_types::Device;

    fn assert_close_f32(got: &Tensor, expected: &Tensor, tol: f32, label: &str) {
        assert_eq!(got.dims(), expected.dims(), "{label}: shape mismatch");
        assert_eq!(got.dtype(), expected.dtype(), "{label}: dtype mismatch");
        let gv = got.to_f32_vec().expect("got vec");
        let ev = expected.to_f32_vec().expect("exp vec");
        assert_eq!(gv.len(), ev.len(), "{label}: len mismatch");
        for (i, (&a, &b)) in gv.iter().zip(&ev).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}: elem {i} mismatch: got {a}, expected {b} (tol {tol})"
            );
        }
    }

    #[test]
    fn wave14_grouped_mm_and_scaled_grouped_mm_forward_parity() {
        let a = Tensor::from_f32(
            &(0..24).map(|i| (i as f32 - 10.0) * 0.1).collect::<Vec<_>>(),
            &[2, 3, 4],
            Device::Cpu,
        )
        .unwrap();
        let b = Tensor::from_f32(
            &(0..40)
                .map(|i| (i as f32 - 20.0) * 0.05)
                .collect::<Vec<_>>(),
            &[2, 4, 5],
            Device::Cpu,
        )
        .unwrap();
        let bias = Tensor::from_f32(&[0.1; 10], &[2, 5], Device::Cpu).unwrap();

        let g = trace_fn(&[&a, &b, &bias], |ins| {
            Ok(vec![ins[0].grouped_mm(&ins[1], None, Some(&ins[2]))?])
        })
        .unwrap();
        let cg = CompiledGraph::compile(g, Device::Cpu).unwrap();
        let out = cg.run(&[&a, &b, &bias]).unwrap();
        let eager = grouped_mm(&a, &b, None, Some(&bias), None).unwrap();
        assert_close_f32(&out, &eager, 1e-5, "grouped_mm");

        // Ragged 2D x 3D ScaledGroupedMm with offs and per-group scales.
        let a2 = Tensor::from_f32(
            &(0..20).map(|i| (i as f32 - 5.0) * 0.1).collect::<Vec<_>>(),
            &[5, 4],
            Device::Cpu,
        )
        .unwrap();
        let offs = Tensor::from_i32(&[2, 5], &[2], Device::Cpu).unwrap();
        let sa = Tensor::from_f32(&[0.5, 1.5], &[2], Device::Cpu).unwrap();
        let sb = Tensor::from_f32(&[2.0, 0.25], &[2], Device::Cpu).unwrap();
        let gs = trace_fn(&[&a2, &b, &sa, &sb, &offs, &bias], |ins| {
            Ok(vec![ins[0].scaled_grouped_mm(
                &ins[1],
                &ins[2],
                &ins[3],
                Some(&ins[4]),
                Some(&ins[5]),
            )?])
        })
        .unwrap();
        let cgs = CompiledGraph::compile(gs, Device::Cpu).unwrap();
        let out_s = cgs.run(&[&a2, &b, &sa, &sb, &offs, &bias]).unwrap();
        let eager_s = scaled_grouped_mm(&a2, &b, &sa, &sb, Some(&offs), Some(&bias), None).unwrap();
        assert_close_f32(&out_s, &eager_s, 1e-5, "scaled_grouped_mm");
    }

    #[test]
    fn wave14_rope_linear_ce_and_flex_attention_forward_parity() {
        // 3. RoPE (both [T, D/2] half-split and [1, 1, T, D] full-dim tables)
        let x = Tensor::from_f32(
            &(0..32).map(|i| (i as f32 - 16.0) * 0.1).collect::<Vec<_>>(),
            &[1, 2, 4, 4],
            Device::Cpu,
        )
        .unwrap();
        let mut cos_vals = Vec::new();
        let mut sin_vals = Vec::new();
        for pos in 0..4 {
            for k in 0..2 {
                let angle = (pos as f32) / 10000.0f32.powf((2 * k) as f32 / 4.0);
                cos_vals.push(angle.cos());
                sin_vals.push(angle.sin());
            }
        }
        let cos = Tensor::from_f32(&cos_vals, &[4, 2], Device::Cpu).unwrap();
        let sin = Tensor::from_f32(&sin_vals, &[4, 2], Device::Cpu).unwrap();
        let g_rope = trace_fn(&[&x, &cos, &sin], |ins| {
            Ok(vec![ins[0].rope(&ins[1], &ins[2])?])
        })
        .unwrap();
        let out_rope = CompiledGraph::compile(g_rope, Device::Cpu)
            .unwrap()
            .run(&[&x, &cos, &sin])
            .unwrap();
        let x1 = x.narrow(3, 0, 2).unwrap();
        let x2 = x.narrow(3, 2, 2).unwrap();
        let c4 = cos.reshape(&[1, 1, 4, 2]).unwrap();
        let s4 = sin.reshape(&[1, 1, 4, 2]).unwrap();
        let y1 = x1.mul(&c4).unwrap().sub(&x2.mul(&s4).unwrap()).unwrap();
        let y2 = x2.mul(&c4).unwrap().add(&x1.mul(&s4).unwrap()).unwrap();
        let eager_rope = Tensor::cat(&[&y1, &y2], 3).unwrap();
        assert_close_f32(&out_rope, &eager_rope, 1e-5, "rope_half");

        // Full-dim [T, D] RoPE table produces identical output.
        let cos_full = Tensor::cat(&[&cos, &cos], 1).unwrap();
        let sin_full = Tensor::cat(&[&sin, &sin], 1).unwrap();
        let g_rope_full = trace_fn(&[&x, &cos_full, &sin_full], |ins| {
            Ok(vec![ins[0].rope(&ins[1], &ins[2])?])
        })
        .unwrap();
        let out_rope_full = CompiledGraph::compile(g_rope_full, Device::Cpu)
            .unwrap()
            .run(&[&x, &cos_full, &sin_full])
            .unwrap();
        assert_close_f32(&out_rope_full, &eager_rope, 1e-5, "rope_full");

        // 4. LinearCrossEntropy
        let hidden = Tensor::from_f32(
            &[
                0.3, -0.2, 0.5, 0.1, -0.4, 0.8, 0.2, -0.7, 0.6, 0.0, 0.1, -0.3,
            ],
            &[3, 4],
            Device::Cpu,
        )
        .unwrap();
        let weight = Tensor::from_f32(
            &(0..20)
                .map(|i| (i as f32 - 10.0) * 0.05)
                .collect::<Vec<_>>(),
            &[5, 4],
            Device::Cpu,
        )
        .unwrap();
        let bias = Tensor::from_f32(&[0.1, -0.1, 0.2, 0.0, -0.2], &[5], Device::Cpu).unwrap();
        let targets = Tensor::from_i32(&[1, -100, 3], &[3], Device::Cpu).unwrap();
        let g_lce = trace_fn(&[&hidden, &weight, &bias, &targets], |ins| {
            Ok(vec![ins[0].linear_cross_entropy(
                &ins[1],
                Some(&ins[2]),
                &ins[3],
                Some(-100),
                0.1,
            )?])
        })
        .unwrap();
        let out_lce = CompiledGraph::compile(g_lce, Device::Cpu)
            .unwrap()
            .run(&[&hidden, &weight, &bias, &targets])
            .unwrap();
        let eager_lce = hidden
            .fused_linear_cross_entropy(
                &weight,
                Some(&bias),
                &targets,
                CrossEntropyOpts {
                    ignore_index: -100,
                    reduction: ReductionMode::Mean,
                    label_smoothing: 0.1,
                },
                3,
            )
            .unwrap();
        assert_close_f32(&out_lce, &eager_lce, 1e-5, "linear_cross_entropy");

        // 5. FlexAttention across all 6 IR score_mod codes (including GQA)
        let q = Tensor::from_f32(
            &(0..64)
                .map(|i| ((i as f32) * 0.13).sin())
                .collect::<Vec<_>>(),
            &[1, 4, 4, 4],
            Device::Cpu,
        )
        .unwrap();
        let k = Tensor::from_f32(
            &(0..32)
                .map(|i| ((i as f32) * 0.17).cos())
                .collect::<Vec<_>>(),
            &[1, 2, 4, 4],
            Device::Cpu,
        )
        .unwrap();
        let v = Tensor::from_f32(
            &(0..32)
                .map(|i| ((i as f32) * 0.11).sin())
                .collect::<Vec<_>>(),
            &[1, 2, 4, 4],
            Device::Cpu,
        )
        .unwrap();
        for &(code, param, window) in &[
            (FLEX_SCORE_MOD_NOOP, 0.0, 0),
            (FLEX_SCORE_MOD_CAUSAL, 0.0, 0),
            (FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, 2),
            (FLEX_SCORE_MOD_ALIBI, 0.0, 0),
            (FLEX_SCORE_MOD_SOFTCAP, 30.0, 0),
            (FLEX_SCORE_MOD_SOFTCAP_CAUSAL, 30.0, 0),
        ] {
            let gf = trace_fn(&[&q, &k, &v], |ins| {
                Ok(vec![ins[0].flex_attention(
                    &ins[1], &ins[2], code, param, window, true,
                )?])
            })
            .unwrap();
            let out_f = CompiledGraph::compile(gf, Device::Cpu)
                .unwrap()
                .run(&[&q, &k, &v])
                .unwrap();
            assert_eq!(out_f.dims(), &[1, 4, 4, 4]);
            assert!(
                out_f.to_f32_vec().unwrap().iter().all(|v| v.is_finite()),
                "FlexAttention code {code} produced non-finite value"
            );
            if code == FLEX_SCORE_MOD_NOOP || code == FLEX_SCORE_MOD_CAUSAL {
                let g_sdpa = trace_fn(&[&q, &k, &v], |ins| {
                    Ok(vec![ins[0].sdpa(
                        &ins[1],
                        &ins[2],
                        code == FLEX_SCORE_MOD_CAUSAL,
                        true,
                    )?])
                })
                .unwrap();
                let exp_sdpa = CompiledGraph::compile(g_sdpa, Device::Cpu)
                    .unwrap()
                    .run(&[&q, &k, &v])
                    .unwrap();
                assert_close_f32(&out_f, &exp_sdpa, 1e-5, "flex_attention_vs_sdpa");
            }
        }
    }

    #[test]
    fn wave14_spatial_and_pooling_ops_forward_parity() {
        // 6. ConvTranspose1d
        let x1 = Tensor::from_f32(
            &(0..12).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
            &[1, 2, 6],
            Device::Cpu,
        )
        .unwrap();
        let w1 = Tensor::from_f32(
            &(0..18).map(|i| (i as f32 - 9.0) * 0.1).collect::<Vec<_>>(),
            &[2, 3, 3],
            Device::Cpu,
        )
        .unwrap();
        let b1 = Tensor::from_f32(&[0.1, -0.2, 0.3], &[3], Device::Cpu).unwrap();
        let g1 = trace_fn(&[&x1, &w1, &b1], |ins| {
            Ok(vec![ins[0].conv_transpose1d(
                &ins[1],
                Some(&ins[2]),
                2,
                1,
                1,
                1,
                1,
            )?])
        })
        .unwrap();
        let out1 = CompiledGraph::compile(g1, Device::Cpu)
            .unwrap()
            .run(&[&x1, &w1, &b1])
            .unwrap();
        let exp1 = x1
            .conv_transpose1d(
                &w1,
                Some(&b1),
                ConvTranspose1dParams {
                    stride: 2,
                    padding: 1,
                    output_padding: 1,
                    dilation: 1,
                    groups: 1,
                },
            )
            .unwrap();
        assert_close_f32(&out1, &exp1, 1e-5, "conv_transpose1d");

        // 7. ConvTranspose2d
        let x2 = Tensor::from_f32(
            &(0..18).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
            &[1, 2, 3, 3],
            Device::Cpu,
        )
        .unwrap();
        let w2 = Tensor::from_f32(
            &(0..36)
                .map(|i| (i as f32 - 18.0) * 0.05)
                .collect::<Vec<_>>(),
            &[2, 2, 3, 3],
            Device::Cpu,
        )
        .unwrap();
        let b2 = Tensor::from_f32(&[0.2, -0.1], &[2], Device::Cpu).unwrap();
        let g2 = trace_fn(&[&x2, &w2, &b2], |ins| {
            Ok(vec![ins[0].conv_transpose2d(
                &ins[1],
                Some(&ins[2]),
                [2, 2],
                [1, 1],
                [1, 1],
                [1, 1],
                1,
            )?])
        })
        .unwrap();
        let out2 = CompiledGraph::compile(g2, Device::Cpu)
            .unwrap()
            .run(&[&x2, &w2, &b2])
            .unwrap();
        let exp2 = x2
            .conv_transpose2d(
                &w2,
                Some(&b2),
                ConvTranspose2dParams {
                    stride: [2, 2],
                    padding: [1, 1],
                    output_padding: [1, 1],
                    dilation: [1, 1],
                    groups: 1,
                },
            )
            .unwrap();
        assert_close_f32(&out2, &exp2, 1e-5, "conv_transpose2d");

        // 8. ConvTranspose3d
        let x3 = Tensor::from_f32(
            &(0..16).map(|i| i as f32 * 0.1).collect::<Vec<_>>(),
            &[1, 2, 2, 2, 2],
            Device::Cpu,
        )
        .unwrap();
        let w3 = Tensor::from_f32(
            &(0..32)
                .map(|i| (i as f32 - 16.0) * 0.05)
                .collect::<Vec<_>>(),
            &[2, 2, 2, 2, 2],
            Device::Cpu,
        )
        .unwrap();
        let g3 = trace_fn(&[&x3, &w3], |ins| {
            Ok(vec![ins[0].conv_transpose3d(
                &ins[1],
                None,
                [1, 1, 1],
                [0, 0, 0],
                [0, 0, 0],
                [1, 1, 1],
                1,
            )?])
        })
        .unwrap();
        let out3 = CompiledGraph::compile(g3, Device::Cpu)
            .unwrap()
            .run(&[&x3, &w3])
            .unwrap();
        let exp3 = x3
            .conv_transpose3d(&w3, None, ConvTranspose3dParams::default())
            .unwrap();
        assert_close_f32(&out3, &exp3, 1e-5, "conv_transpose3d");

        // 9. InstanceNorm (4D)
        let in_w = Tensor::from_f32(&[1.2, 0.8], &[2], Device::Cpu).unwrap();
        let in_b = Tensor::from_f32(&[0.1, -0.3], &[2], Device::Cpu).unwrap();
        let gin = trace_fn(&[&x2, &in_w, &in_b], |ins| {
            Ok(vec![ins[0].instance_norm(
                Some(&ins[1]),
                Some(&ins[2]),
                1e-5,
            )?])
        })
        .unwrap();
        let out_in = CompiledGraph::compile(gin, Device::Cpu)
            .unwrap()
            .run(&[&x2, &in_w, &in_b])
            .unwrap();
        let exp_in = x2
            .instance_norm(None, None, Some(&in_w), Some(&in_b), true, 0.1, 1e-5)
            .unwrap();
        assert_close_f32(&out_in, &exp_in, 1e-5, "instance_norm");

        // InstanceNorm (5D volumetric)
        let gin5 = trace_fn(&[&x3], |ins| {
            Ok(vec![ins[0].instance_norm(None, None, 1e-5)?])
        })
        .unwrap();
        let out_in5 = CompiledGraph::compile(gin5, Device::Cpu)
            .unwrap()
            .run(&[&x3])
            .unwrap();
        let exp_in5 = x3
            .instance_norm3d(None, None, None, None, true, 0.1, 1e-5)
            .unwrap();
        assert_close_f32(&out_in5, &exp_in5, 1e-5, "instance_norm3d");

        // 10. AdaptiveMaxPool2d
        let x4 = Tensor::from_f32(
            &(0..32).map(|i| ((i * 7) % 19) as f32).collect::<Vec<_>>(),
            &[1, 2, 4, 4],
            Device::Cpu,
        )
        .unwrap();
        let gmp = trace_fn(&[&x4], |ins| Ok(vec![ins[0].adaptive_max_pool2d([2, 2])?])).unwrap();
        let out_mp = CompiledGraph::compile(gmp, Device::Cpu)
            .unwrap()
            .run(&[&x4])
            .unwrap();
        let (exp_mp, _) = x4.adaptive_max_pool2d([2, 2]).unwrap();
        assert_close_f32(&out_mp, &exp_mp, 1e-5, "adaptive_max_pool2d");

        // 11. AffineGrid
        let theta =
            Tensor::from_f32(&[1.0, 0.0, 0.1, 0.0, 1.0, -0.2], &[1, 2, 3], Device::Cpu).unwrap();
        let gag = trace_fn(&[&theta], |ins| {
            Ok(vec![ins[0].affine_grid(&[1, 2, 3, 4], false)?])
        })
        .unwrap();
        let out_ag = CompiledGraph::compile(gag, Device::Cpu)
            .unwrap()
            .run(&[&theta])
            .unwrap();
        let exp_ag = theta.affine_grid(&[1, 2, 3, 4], false).unwrap();
        assert_close_f32(&out_ag, &exp_ag, 1e-5, "affine_grid");
    }

    #[test]
    fn wave14_remaining_13_ops_forward_parity() {
        // 12. Cdist
        let c1 = Tensor::from_f32(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0], &[2, 3], Device::Cpu).unwrap();
        let c2 = Tensor::from_f32(
            &[1.0, 1.0, 1.0, 2.0, 0.0, -1.0, 3.0, 4.0, 5.0],
            &[3, 3],
            Device::Cpu,
        )
        .unwrap();
        let g = trace_fn(&[&c1, &c2], |ins| Ok(vec![ins[0].cdist(&ins[1], 2.0)?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&c1, &c2])
            .unwrap();
        assert_close_f32(&out, &c1.cdist(&c2, 2.0).unwrap(), 1e-5, "cdist");

        // 13. Kron
        let ka = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu).unwrap();
        let kb = Tensor::from_f32(&[0.5, -1.0, 2.0, 0.25], &[2, 2], Device::Cpu).unwrap();
        let g = trace_fn(&[&ka, &kb], |ins| Ok(vec![ins[0].kron(&ins[1])?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&ka, &kb])
            .unwrap();
        assert_close_f32(&out, &ka.kron(&kb).unwrap(), 1e-5, "kron");

        // 14. Unfold
        let u = Tensor::from_f32(
            &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
            &[2, 6],
            Device::Cpu,
        )
        .unwrap();
        let g = trace_fn(&[&u], |ins| Ok(vec![ins[0].unfold(1, 3, 2)?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&u])
            .unwrap();
        assert_close_f32(&out, &u.unfold(1, 3, 2).unwrap(), 1e-5, "unfold");

        // 15. Cumsum
        let g = trace_fn(&[&u], |ins| Ok(vec![ins[0].cumsum(1)?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&u])
            .unwrap();
        assert_close_f32(&out, &u.cumsum(1).unwrap(), 1e-5, "cumsum");

        // 16. Topk
        let tk = Tensor::from_f32(
            &[3.0, 1.0, 4.0, 1.5, 5.0, 2.0, 9.0, -1.0],
            &[2, 4],
            Device::Cpu,
        )
        .unwrap();
        let g = trace_fn(&[&tk], |ins| Ok(vec![ins[0].topk(2, 1, true)?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&tk])
            .unwrap();
        assert_close_f32(&out, &tk.topk(2, 1, true, true).unwrap().0, 1e-5, "topk");

        // 17. ScatterAdd
        let base = Tensor::from_f32(&[1.0; 6], &[2, 3], Device::Cpu).unwrap();
        let idx = Tensor::from_i32(&[0, 2, 0, 1, 1, 2], &[2, 3], Device::Cpu).unwrap();
        let src =
            Tensor::from_f32(&[0.5, 1.5, 2.0, -1.0, 3.0, 0.25], &[2, 3], Device::Cpu).unwrap();
        let g = trace_fn(&[&base, &idx, &src], |ins| {
            Ok(vec![ins[0].scatter_add(1, &ins[1], &ins[2])?])
        })
        .unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&base, &idx, &src])
            .unwrap();
        assert_close_f32(
            &out,
            &base.scatter_add(1, &idx, &src).unwrap(),
            1e-5,
            "scatter_add",
        );

        // 18 & 19. Triu & Tril
        let m = Tensor::from_f32(
            &(1..=9).map(|i| i as f32).collect::<Vec<_>>(),
            &[3, 3],
            Device::Cpu,
        )
        .unwrap();
        let g = trace_fn(&[&m], |ins| Ok(vec![ins[0].triu(1)?, ins[0].tril(-1)?])).unwrap();
        let outs = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run_multi(&[&m])
            .unwrap();
        assert_close_f32(&outs[0], &m.triu(1).unwrap(), 1e-5, "triu");
        assert_close_f32(&outs[1], &m.tril(-1).unwrap(), 1e-5, "tril");

        // 20. MaskedFill
        let mask = Tensor::from_bool(
            &[true, false, true, false, true, false, false, false, true],
            &[3, 3],
            Device::Cpu,
        )
        .unwrap();
        let g = trace_fn(&[&m, &mask], |ins| {
            Ok(vec![ins[0].masked_fill(&ins[1], -9.0)?])
        })
        .unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&m, &mask])
            .unwrap();
        assert_close_f32(
            &out,
            &m.masked_fill(&mask, -9.0).unwrap(),
            1e-5,
            "masked_fill",
        );

        // 21. Roll (axis roll & flat roll)
        let g = trace_fn(&[&m], |ins| {
            let r1 = ins[0].roll(&[1, -1], &[0, 1])?;
            let r2 = ins[0].roll(&[2], &[])?;
            Ok(vec![r1, r2])
        })
        .unwrap();
        let outs = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run_multi(&[&m])
            .unwrap();
        assert_close_f32(
            &outs[0],
            &m.roll(&[1, -1], Some(&[0, 1])).unwrap(),
            1e-5,
            "roll_dims",
        );
        assert_close_f32(&outs[1], &m.roll(&[2], None).unwrap(), 1e-5, "roll_flat");

        // 22. Flip
        let g = trace_fn(&[&m], |ins| Ok(vec![ins[0].flip(&[0, 1])?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&m])
            .unwrap();
        assert_close_f32(&out, &m.flip(&[0, 1]).unwrap(), 1e-5, "flip");

        // 23. RepeatInterleave
        let g = trace_fn(&[&m], |ins| Ok(vec![ins[0].repeat_interleave(2, 1)?])).unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&m])
            .unwrap();
        assert_close_f32(
            &out,
            &m.repeat_interleave(2, 1).unwrap(),
            1e-5,
            "repeat_interleave",
        );

        // 24. Addcdiv
        let t1 = Tensor::from_f32(&[2.0, 4.0, 6.0], &[3, 1], Device::Cpu).unwrap();
        let t2 = Tensor::from_f32(&[1.0, 2.0, 3.0], &[1, 3], Device::Cpu).unwrap();
        let g = trace_fn(&[&m, &t1, &t2], |ins| {
            Ok(vec![ins[0].addcdiv(&ins[1], &ins[2], 0.5)?])
        })
        .unwrap();
        let out = CompiledGraph::compile(g, Device::Cpu)
            .unwrap()
            .run(&[&m, &t1, &t2])
            .unwrap();
        assert_close_f32(&out, &m.addcdiv(&t1, &t2, 0.5).unwrap(), 1e-5, "addcdiv");
    }

    #[test]
    fn wave14_liveness_and_operand_remapping_cover_all_new_ops() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
        let cos = gb.input(Shape::new(&[4, 2]), DType::F32);
        let sin = gb.input(Shape::new(&[4, 2]), DType::F32);
        let mask = gb.input(Shape::new(&[1, 2, 4, 4]), DType::Bool);

        let r = gb.rope(x, cos, sin).unwrap();
        let attn = gb
            .flex_attention(r, r, r, FLEX_SCORE_MOD_CAUSAL, 0.0, 0, false)
            .unwrap();
        let norm = gb.instance_norm(attn, None, None, 1e-5).unwrap();
        let masked = gb.masked_fill(norm, mask, 0.0).unwrap();
        let upper = gb.triu(masked, 0).unwrap();
        let rolled = gb.roll(upper, vec![1], vec![3]).unwrap();
        let flipped = gb.flip(rolled, vec![2]).unwrap();
        let csum = gb.cumsum(flipped, 3).unwrap();
        let graph = gb.finish(csum).unwrap();

        let plan = plan_memory(&graph);
        assert_eq!(plan.stats.num_ssa_intermediates, 8);
        assert!(
            plan.stats.num_allocated_slots < plan.stats.num_ssa_intermediates,
            "expected slot reuse across sequential Wave 14 ops: {:?}",
            plan.stats
        );
        assert!(plan.release_after_step[attn].contains(&r));
        assert!(plan.release_after_step[norm].contains(&attn));
        assert!(plan.release_after_step[masked].contains(&norm));
        assert!(plan.release_after_step[upper].contains(&masked));
        assert!(plan.release_after_step[rolled].contains(&upper));
        assert!(plan.release_after_step[flipped].contains(&rolled));
        assert!(plan.release_after_step[csum].contains(&flipped));

        // Verify remap_operands shifts every operand id by +100 consistently with for_each_operand.
        for node in &graph.nodes {
            if node.is_input() {
                continue;
            }
            let orig_inputs = node.op.inputs();
            let remapped = node.op.remap_operands(|id| id + 100);
            let shifted: Vec<ValueId> = orig_inputs.iter().map(|&id| id + 100).collect();
            assert_eq!(remapped.inputs(), shifted);
        }
    }

    #[test]
    fn wave14_graph_builder_rejects_invalid_shapes_dtypes_and_params() {
        let mut gb = GraphBuilder::new();
        let q = gb.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
        let odd = gb.input(Shape::new(&[1, 2, 4, 3]), DType::F32);
        let cos = gb.input(Shape::new(&[4, 2]), DType::F32);
        let sin = gb.input(Shape::new(&[4, 2]), DType::F32);
        let non_bool = gb.input(Shape::new(&[1, 2, 4, 4]), DType::I32);

        assert!(gb.rope(odd, cos, sin).is_err());
        assert!(gb
            .flex_attention(q, q, q, FLEX_SCORE_MOD_SLIDING_WINDOW, 0.0, 0, false)
            .is_err());
        assert!(gb
            .flex_attention(q, q, q, FLEX_SCORE_MOD_SOFTCAP, 0.0, 0, false)
            .is_err());
        assert!(gb.flex_attention(q, q, q, 99, 0.0, 0, false).is_err());
        assert!(gb.masked_fill(q, non_bool, 0.0).is_err());
    }
}
