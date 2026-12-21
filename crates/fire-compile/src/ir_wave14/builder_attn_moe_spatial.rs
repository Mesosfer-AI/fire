//! SSA graph builder methods for grouped matmul, RoPE, linear cross-entropy,
//! flexible attention, transposed convolutions, instance norm, adaptive max pool, and affine grid.

use fire_types::{DType, FireError, FireResult};

use super::shape_validators::{
    infer_adaptive_max_pool2d_shape, infer_affine_grid_shape, infer_conv_transpose1d_shape,
    infer_conv_transpose2d_shape, infer_conv_transpose3d_shape, infer_grouped_mm_shape_dtype,
    infer_linear_cross_entropy_shape, infer_rope_shape, validate_flex_attention_params,
    validate_scaled_grouped_mm_scale_a, validate_scaled_grouped_mm_scale_b,
};
use crate::ir::{
    infer_sdpa_shape, norm_acc_dtype, validate_norm_param_node, GraphBuilder, IrOp, ValueId,
};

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
}
