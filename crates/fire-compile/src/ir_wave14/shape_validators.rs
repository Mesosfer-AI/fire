//! Shape, dtype, and parameter validation helpers for extended SSA graph operators.

use fire_types::{DType, FireError, FireResult, Shape};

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
pub(super) enum GroupedMmLayout {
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

#[allow(clippy::too_many_arguments)]
pub(super) fn infer_grouped_mm_shape_dtype(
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

pub(super) fn validate_scaled_grouped_mm_scale_a(
    scale: &Shape,
    layout: GroupedMmLayout,
) -> FireResult<()> {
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

pub(super) fn validate_scaled_grouped_mm_scale_b(
    scale: &Shape,
    layout: GroupedMmLayout,
) -> FireResult<()> {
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

pub(super) fn validate_roll_args(
    shape: &Shape,
    shifts: &[isize],
    dims: &[usize],
) -> FireResult<()> {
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

pub(super) fn validate_flip_dims(shape: &Shape, dims: &[usize]) -> FireResult<()> {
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
