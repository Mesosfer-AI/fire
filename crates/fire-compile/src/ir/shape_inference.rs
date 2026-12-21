//! Shape inference and parameter validation helpers for SSA graph operators.

use fire_backend::ReduceOp;
use fire_types::{DType, FireError, FireResult, Shape};

use super::ops_graph::IrNode;
use super::sym_dim::IrPadMode;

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
