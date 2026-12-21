use std::collections::HashSet;

use fire_compile::{IrGraph, IrOp, SymDim};
use fire_types::{DType, FireError, FireResult};

use super::{ExportedProgram, TensorSpec};

/// Propagates symbolic dimensions through every node in `graph` from `input_sym`.
pub(crate) fn derive_node_sym_shapes(
    graph: &IrGraph,
    input_sym: &[Vec<SymDim>],
) -> FireResult<Vec<Vec<SymDim>>> {
    let mut node_syms: Vec<Vec<SymDim>> = Vec::with_capacity(graph.nodes.len());

    for node in &graph.nodes {
        let fallback_static = || -> Vec<SymDim> {
            node.shape
                .dims()
                .iter()
                .map(|&d| SymDim::Static(d))
                .collect()
        };

        let sym_shape = match &node.op {
            IrOp::Input(slot) => input_sym
                .get(*slot)
                .cloned()
                .unwrap_or_else(fallback_static),
            IrOp::Unary { x, .. }
            | IrOp::Softmax { x, .. }
            | IrOp::LogSoftmax { input: x, .. }
            | IrOp::RmsNorm { x, .. }
            | IrOp::LayerNorm { input: x, .. }
            | IrOp::BatchNorm2d { input: x, .. }
            | IrOp::GroupNorm { input: x, .. }
            | IrOp::InstanceNorm { input: x, .. }
            | IrOp::RoPE { x, .. }
            | IrOp::Cumsum { input: x, .. }
            | IrOp::ScatterAdd { input: x, .. }
            | IrOp::Triu { input: x, .. }
            | IrOp::Tril { input: x, .. }
            | IrOp::Roll { input: x, .. }
            | IrOp::Flip { input: x, .. }
            | IrOp::Clamp { input: x, .. }
            | IrOp::LeakyRelu { x, .. }
            | IrOp::Elu { x, .. }
            | IrOp::Selu { x }
            | IrOp::Mish { x }
            | IrOp::Hardswish { x }
            | IrOp::Hardsigmoid { x }
            | IrOp::Softplus { x, .. } => {
                node_syms.get(*x).cloned().unwrap_or_else(fallback_static)
            }
            IrOp::Conv1d { input, .. }
            | IrOp::Conv2d { input, .. }
            | IrOp::Conv3d { input, .. }
            | IrOp::ConvTranspose1d { input, .. }
            | IrOp::ConvTranspose2d { input, .. }
            | IrOp::ConvTranspose3d { input, .. }
            | IrOp::MaxPool2d { input, .. }
            | IrOp::AvgPool2d { input, .. }
            | IrOp::AdaptiveAvgPool2d { input, .. } => {
                let mut out = fallback_static();
                if let (Some(src), Some(first)) = (node_syms.get(*input), out.first_mut()) {
                    if let Some(batch_sym) = src.first() {
                        *first = batch_sym.clone();
                    }
                }
                out
            }
            IrOp::Pad { input, pad, .. } => {
                if let Some(src) = node_syms.get(*input) {
                    let rank = src.len();
                    let padded_axes = pad.len() / 2;
                    let mut out = fallback_static();
                    let untouched = rank.saturating_sub(padded_axes);
                    let copy_len = untouched.min(out.len());
                    out[..copy_len].clone_from_slice(&src[..copy_len]);
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Where { condition, x, y } => {
                match (
                    node_syms.get(*condition),
                    node_syms.get(*x),
                    node_syms.get(*y),
                ) {
                    (Some(sc), Some(sx), Some(sy)) => {
                        let xy = broadcast_sym_shapes(sx, sy, node.shape.dims());
                        broadcast_sym_shapes(sc, &xy, node.shape.dims())
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::Gather { index, .. } => node_syms
                .get(*index)
                .cloned()
                .unwrap_or_else(fallback_static),
            IrOp::IndexSelect { input, dim, index } => {
                if let (Some(src), Some(in_node), Some(idx_sym)) = (
                    node_syms.get(*input),
                    graph.node(*input),
                    node_syms.get(*index),
                ) {
                    let mut out = src.clone();
                    if let Ok(axis) = in_node.shape.resolve_dim(*dim) {
                        if axis < out.len() {
                            if let Some(idx_len) = idx_sym.first() {
                                out[axis] = idx_len.clone();
                            }
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Binary { a, b, .. } => match (node_syms.get(*a), node_syms.get(*b)) {
                (Some(sa), Some(sb)) => broadcast_sym_shapes(sa, sb, node.shape.dims()),
                _ => fallback_static(),
            },
            IrOp::FusedChain { inputs, .. } => {
                if let Some(&first) = inputs.first() {
                    let mut acc = node_syms
                        .get(first)
                        .cloned()
                        .unwrap_or_else(fallback_static);
                    for &inp in &inputs[1..] {
                        if let Some(other) = node_syms.get(inp) {
                            acc = broadcast_sym_shapes(&acc, other, node.shape.dims());
                        }
                    }
                    acc
                } else {
                    fallback_static()
                }
            }
            IrOp::Matmul { a, b } => match (node_syms.get(*a), node_syms.get(*b)) {
                (Some(sa), Some(sb)) => matmul_sym_shapes(sa, sb, node.shape.dims()),
                _ => fallback_static(),
            },
            IrOp::MatmulEpilogue { lhs, rhs, bias, .. } => {
                match (node_syms.get(*lhs), node_syms.get(*rhs)) {
                    (Some(sl), Some(sr)) => {
                        let mm = matmul_sym_shapes(sl, sr, node.shape.dims());
                        if let Some(b_id) = bias {
                            if let Some(sb) = node_syms.get(*b_id) {
                                broadcast_sym_shapes(&mm, sb, node.shape.dims())
                            } else {
                                mm
                            }
                        } else {
                            mm
                        }
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::Transpose { input, dim0, dim1 } => {
                if let (Some(src), Some(in_node)) = (node_syms.get(*input), graph.node(*input)) {
                    let mut out = src.clone();
                    if let (Ok(d0), Ok(d1)) = (
                        in_node.shape.resolve_dim(*dim0),
                        in_node.shape.resolve_dim(*dim1),
                    ) {
                        if d0 < out.len() && d1 < out.len() {
                            out.swap(d0, d1);
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Reduce {
                input,
                dims,
                keepdim,
                ..
            } => {
                if let (Some(src), Some(in_node)) = (node_syms.get(*input), graph.node(*input)) {
                    let rank = src.len();
                    let reduced: HashSet<usize> = if dims.is_empty() {
                        (0..rank).collect()
                    } else {
                        dims.iter()
                            .filter_map(|&d| in_node.shape.resolve_dim(d).ok())
                            .collect()
                    };
                    let mut out = Vec::with_capacity(rank);
                    for (axis, dim) in src.iter().enumerate() {
                        if reduced.contains(&axis) {
                            if *keepdim {
                                out.push(SymDim::Static(1));
                            }
                        } else {
                            out.push(dim.clone());
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Embedding { weight, indices } => {
                match (node_syms.get(*weight), node_syms.get(*indices)) {
                    (Some(sw), Some(si)) if sw.len() == 2 => {
                        let mut out = si.clone();
                        out.push(sw[1].clone());
                        out
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::Sdpa { q, v, .. } => match (node_syms.get(*q), node_syms.get(*v)) {
                (Some(sq), Some(sv)) if sq.len() == 4 && sv.len() == 4 => {
                    vec![sq[0].clone(), sq[1].clone(), sq[2].clone(), sv[3].clone()]
                }
                _ => fallback_static(),
            },
            IrOp::CrossEntropy { .. }
            | IrOp::MseLoss { .. }
            | IrOp::BceWithLogitsLoss { .. }
            | IrOp::KlDivLoss { .. } => Vec::new(),
            IrOp::Reshape {
                input,
                target_shape,
            } => infer_reshape_sym_shape(node_syms.get(*input), target_shape, node.shape.dims()),
            IrOp::Permute { input, dims } => {
                if let Some(src) = node_syms.get(*input) {
                    if dims.len() == src.len() && dims.iter().all(|&d| d < src.len()) {
                        dims.iter().map(|&d| src[d].clone()).collect()
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Slice {
                input,
                dim,
                start,
                end,
                step,
            } => {
                if *step == 0 {
                    return Err(FireError::InvalidArgument("Slice step must be > 0".into()));
                }
                if let Some(src) = node_syms.get(*input) {
                    let mut out = src.clone();
                    if *dim < out.len() {
                        match &out[*dim] {
                            SymDim::Static(n) => {
                                let s = (*start).min(*n);
                                let e = (*end).min(*n);
                                out[*dim] = SymDim::Static(if e <= s {
                                    0
                                } else {
                                    (e - s).div_ceil(*step)
                                });
                            }
                            SymDim::Symbolic(_) => {
                                if *end <= *start {
                                    out[*dim] = SymDim::Static(0);
                                } else if let Some(&fb) = node.shape.dims().get(*dim) {
                                    out[*dim] = SymDim::Static(fb);
                                }
                            }
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Select { input, dim, .. } => {
                if let Some(src) = node_syms.get(*input) {
                    let mut out = src.clone();
                    if *dim < out.len() {
                        out.remove(*dim);
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Unsqueeze { input, dim } => {
                if let Some(src) = node_syms.get(*input) {
                    let mut out = src.clone();
                    if *dim <= out.len() {
                        out.insert(*dim, SymDim::Static(1));
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Squeeze { input, dim } => {
                if let Some(src) = node_syms.get(*input) {
                    match dim {
                        Some(d) => {
                            let mut out = src.clone();
                            if matches!(out.get(*d), Some(SymDim::Static(1))) {
                                out.remove(*d);
                            }
                            out
                        }
                        None => src
                            .iter()
                            .filter(|sym| !matches!(sym, SymDim::Static(1)))
                            .cloned()
                            .collect(),
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Cat { inputs, dim } => {
                if let Some(src) = inputs.first().and_then(|&id| node_syms.get(id)) {
                    let mut out = src.clone();
                    for &inp in &inputs[1..] {
                        if let Some(other) = node_syms.get(inp) {
                            if other.len() == out.len() {
                                for (axis, od) in other.iter().enumerate() {
                                    if axis != *dim
                                        && matches!(
                                            (&out[axis], od),
                                            (SymDim::Static(_), SymDim::Symbolic(_))
                                        )
                                    {
                                        out[axis] = od.clone();
                                    }
                                }
                            }
                        }
                    }
                    if *dim < out.len() {
                        let mut static_sum: Option<usize> = Some(0);
                        for &inp in inputs {
                            match node_syms.get(inp).and_then(|s| s.get(*dim)) {
                                Some(SymDim::Static(n)) => {
                                    static_sum = static_sum.and_then(|acc| acc.checked_add(*n));
                                }
                                _ => {
                                    static_sum = None;
                                    break;
                                }
                            }
                        }
                        if let Some(total) = static_sum {
                            out[*dim] = SymDim::Static(total);
                        } else if inputs.len() > 1 {
                            if let Some(&fb) = node.shape.dims().get(*dim) {
                                out[*dim] = SymDim::Static(fb);
                            }
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Stack { inputs, dim } => {
                if let Some(src) = inputs.first().and_then(|&id| node_syms.get(id)) {
                    let mut out = src.clone();
                    for &inp in &inputs[1..] {
                        if let Some(other) = node_syms.get(inp) {
                            if other.len() == out.len() {
                                for (axis, od) in other.iter().enumerate() {
                                    if matches!(
                                        (&out[axis], od),
                                        (SymDim::Static(_), SymDim::Symbolic(_))
                                    ) {
                                        out[axis] = od.clone();
                                    }
                                }
                            }
                        }
                    }
                    if *dim <= out.len() {
                        out.insert(*dim, SymDim::Static(inputs.len()));
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::LogSumExp {
                input,
                dims,
                keepdim,
            }
            | IrOp::Amax {
                input,
                dims,
                keepdim,
            }
            | IrOp::Amin {
                input,
                dims,
                keepdim,
            } => {
                if let Some(src) = node_syms.get(*input) {
                    let rank = src.len();
                    let reduced: HashSet<usize> = if dims.is_empty() {
                        (0..rank).collect()
                    } else {
                        dims.iter().copied().collect()
                    };
                    let mut out = Vec::with_capacity(rank);
                    for (axis, dim) in src.iter().enumerate() {
                        if reduced.contains(&axis) {
                            if *keepdim {
                                out.push(SymDim::Static(1));
                            }
                        } else {
                            out.push(dim.clone());
                        }
                    }
                    out
                } else {
                    fallback_static()
                }
            }
            IrOp::Interpolate {
                input,
                out_h,
                out_w,
                ..
            } => {
                if let Some(src) = node_syms.get(*input) {
                    if src.len() == 4 {
                        vec![
                            src[0].clone(),
                            src[1].clone(),
                            SymDim::Static(*out_h),
                            SymDim::Static(*out_w),
                        ]
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::GridSample { input, grid, .. } => {
                match (node_syms.get(*input), node_syms.get(*grid)) {
                    (Some(si), Some(sg)) if si.len() == 4 && sg.len() == 4 => {
                        vec![si[0].clone(), si[1].clone(), sg[1].clone(), sg[2].clone()]
                    }
                    (Some(si), Some(sg)) if si.len() == 5 && sg.len() == 5 => vec![
                        si[0].clone(),
                        si[1].clone(),
                        sg[1].clone(),
                        sg[2].clone(),
                        sg[3].clone(),
                    ],
                    _ => fallback_static(),
                }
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
            } => match (
                node_syms.get(*input),
                node_syms.get(*tensor1),
                node_syms.get(*tensor2),
            ) {
                (Some(si), Some(s1), Some(s2)) => {
                    let s12 = broadcast_sym_shapes(s1, s2, node.shape.dims());
                    broadcast_sym_shapes(si, &s12, node.shape.dims())
                }
                _ => fallback_static(),
            },
            IrOp::GroupedMm { a, b, offs, .. } | IrOp::ScaledGroupedMm { a, b, offs, .. } => {
                match (node_syms.get(*a), node_syms.get(*b)) {
                    (Some(sa), Some(sb)) if sa.len() == 3 && sb.len() == 3 => {
                        vec![sa[0].clone(), sa[1].clone(), sb[2].clone()]
                    }
                    (Some(sa), Some(sb)) if sa.len() == 2 && sb.len() == 3 => {
                        vec![sa[0].clone(), sb[2].clone()]
                    }
                    (Some(sa), Some(sb)) if sa.len() == 3 && sb.len() == 2 => {
                        vec![sa[1].clone(), sb[1].clone()]
                    }
                    (Some(sa), Some(sb)) if sa.len() == 2 && sb.len() == 2 => {
                        let g_dim = offs
                            .and_then(|o| node_syms.get(o))
                            .and_then(|so| so.first().cloned())
                            .unwrap_or_else(|| {
                                SymDim::Static(node.shape.dims().first().copied().unwrap_or(1))
                            });
                        vec![g_dim, sa[0].clone(), sb[1].clone()]
                    }
                    _ => fallback_static(),
                }
            }
            IrOp::LinearCrossEntropy { .. } => Vec::new(),
            IrOp::FlexAttention { q, v, .. } => match (node_syms.get(*q), node_syms.get(*v)) {
                (Some(sq), Some(sv)) if sq.len() == 4 && sv.len() == 4 => {
                    vec![sq[0].clone(), sq[1].clone(), sq[2].clone(), sv[3].clone()]
                }
                _ => fallback_static(),
            },
            IrOp::AdaptiveMaxPool2d { input, output_size } => {
                if let Some(src) = node_syms.get(*input) {
                    if src.len() == 4 {
                        vec![
                            src[0].clone(),
                            src[1].clone(),
                            SymDim::Static(output_size[0]),
                            SymDim::Static(output_size[1]),
                        ]
                    } else if src.len() == 3 {
                        vec![
                            src[0].clone(),
                            SymDim::Static(output_size[0]),
                            SymDim::Static(output_size[1]),
                        ]
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::AffineGrid { theta, size, .. } => {
                if let Some(st) = node_syms.get(*theta) {
                    if let Some(batch) = st.first() {
                        match size.len() {
                            4 => vec![
                                batch.clone(),
                                SymDim::Static(size[2]),
                                SymDim::Static(size[3]),
                                SymDim::Static(2),
                            ],
                            5 => vec![
                                batch.clone(),
                                SymDim::Static(size[2]),
                                SymDim::Static(size[3]),
                                SymDim::Static(size[4]),
                                SymDim::Static(3),
                            ],
                            _ => fallback_static(),
                        }
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Cdist { x1, x2, .. } => match (node_syms.get(*x1), node_syms.get(*x2)) {
                (Some(s1), Some(s2)) if s1.len() >= 2 && s2.len() >= 2 => {
                    let r1 = s1.len();
                    let r2 = s2.len();
                    let fb = node.shape.dims();
                    let batch_fb = if fb.len() >= 2 {
                        &fb[..fb.len() - 2]
                    } else {
                        &[]
                    };
                    let mut out = broadcast_sym_shapes(&s1[..r1 - 2], &s2[..r2 - 2], batch_fb);
                    out.push(s1[r1 - 2].clone());
                    out.push(s2[r2 - 2].clone());
                    out
                }
                _ => fallback_static(),
            },
            IrOp::Kron { a, b } => match (node_syms.get(*a), node_syms.get(*b)) {
                (Some(sa), Some(sb)) => {
                    let max_r = sa.len().max(sb.len());
                    let pad_a = max_r - sa.len();
                    let pad_b = max_r - sb.len();
                    let fb = node.shape.dims();
                    let mut out = Vec::with_capacity(max_r);
                    for i in 0..max_r {
                        let da = if i >= pad_a {
                            &sa[i - pad_a]
                        } else {
                            &SymDim::Static(1)
                        };
                        let db = if i >= pad_b {
                            &sb[i - pad_b]
                        } else {
                            &SymDim::Static(1)
                        };
                        let dim = match (da, db) {
                            (SymDim::Static(x), SymDim::Static(y)) => {
                                SymDim::Static(x.saturating_mul(*y))
                            }
                            (SymDim::Symbolic(s), SymDim::Static(1))
                            | (SymDim::Static(1), SymDim::Symbolic(s)) => {
                                SymDim::Symbolic(s.clone())
                            }
                            _ => SymDim::Static(fb.get(i).copied().unwrap_or(1)),
                        };
                        out.push(dim);
                    }
                    out
                }
                _ => fallback_static(),
            },
            IrOp::Unfold {
                input,
                dim,
                size,
                step,
            } => {
                if let Some(src) = node_syms.get(*input) {
                    if src.is_empty() {
                        vec![SymDim::Static(*size)]
                    } else if *dim < src.len() && *step > 0 {
                        let mut out = src.clone();
                        out[*dim] = match src[*dim] {
                            SymDim::Static(n) if n >= *size => {
                                SymDim::Static((n - *size) / *step + 1)
                            }
                            _ => SymDim::Static(node.shape.dims().get(*dim).copied().unwrap_or(1)),
                        };
                        out.push(SymDim::Static(*size));
                        out
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::Topk { input, k, dim, .. } => {
                if let Some(src) = node_syms.get(*input) {
                    if *dim < src.len() {
                        let mut out = src.clone();
                        out[*dim] = SymDim::Static(*k);
                        out
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
            IrOp::MaskedFill { input, mask, .. } => {
                match (node_syms.get(*input), node_syms.get(*mask)) {
                    (Some(si), Some(sm)) => broadcast_sym_shapes(si, sm, node.shape.dims()),
                    _ => fallback_static(),
                }
            }
            IrOp::RepeatInterleave {
                input,
                repeats,
                dim,
            } => {
                if let Some(src) = node_syms.get(*input) {
                    if *dim < src.len() {
                        let mut out = src.clone();
                        out[*dim] = match &src[*dim] {
                            SymDim::Static(n) => SymDim::Static(n.saturating_mul(*repeats)),
                            SymDim::Symbolic(s) if *repeats == 1 => SymDim::Symbolic(s.clone()),
                            _ => SymDim::Static(node.shape.dims().get(*dim).copied().unwrap_or(1)),
                        };
                        out
                    } else {
                        fallback_static()
                    }
                } else {
                    fallback_static()
                }
            }
        };

        node_syms.push(sym_shape);
    }

    Ok(node_syms)
}

/// Computes propagated symbolic shapes for every node in `program.graph`.
pub(crate) fn propagate_program_sym_shapes(
    program: &ExportedProgram,
) -> FireResult<Vec<Vec<SymDim>>> {
    let mut input_sym = Vec::with_capacity(program.user_input_specs.len() + program.params.len());
    for spec in &program.user_input_specs {
        input_sym.push(spec.shape.clone());
    }
    for param in &program.params {
        input_sym.push(param.dims().iter().map(|&d| SymDim::Static(d)).collect());
    }
    derive_node_sym_shapes(&program.graph, &input_sym)
}

pub(super) fn derive_output_specs(
    graph: &IrGraph,
    input_sym: &[Vec<SymDim>],
) -> FireResult<Vec<TensorSpec>> {
    let node_syms = derive_node_sym_shapes(graph, input_sym)?;
    Ok(graph
        .outputs()
        .iter()
        .enumerate()
        .map(|(out_idx, &val_id)| {
            let dtype = graph.node(val_id).map_or(DType::F32, |n| n.dtype);
            let shape = node_syms.get(val_id).cloned().unwrap_or_default();
            TensorSpec {
                name: format!("output_{out_idx}"),
                shape,
                dtype,
            }
        })
        .collect())
}

fn broadcast_sym_shapes(a: &[SymDim], b: &[SymDim], fallback: &[usize]) -> Vec<SymDim> {
    let out_rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(out_rank);
    for i in 0..out_rank {
        let da = i.checked_sub(out_rank - a.len()).and_then(|idx| a.get(idx));
        let db = i.checked_sub(out_rank - b.len()).and_then(|idx| b.get(idx));
        let dim = match (da, db) {
            (Some(x), None) | (None, Some(x)) => x.clone(),
            (Some(SymDim::Static(1)), Some(y)) => y.clone(),
            (Some(x), Some(SymDim::Static(1))) => x.clone(),
            (Some(x), Some(y)) if x == y => x.clone(),
            (Some(SymDim::Symbolic(s)), Some(SymDim::Static(_)))
            | (Some(SymDim::Static(_)), Some(SymDim::Symbolic(s))) => SymDim::Symbolic(s.clone()),
            _ => SymDim::Static(fallback.get(i).copied().unwrap_or(1)),
        };
        out.push(dim);
    }
    out
}

fn matmul_sym_shapes(a: &[SymDim], b: &[SymDim], fallback: &[usize]) -> Vec<SymDim> {
    let (ra, rb) = (a.len(), b.len());
    match (ra, rb) {
        (0, _) | (_, 0) => fallback.iter().map(|&d| SymDim::Static(d)).collect(),
        (1, 1) => Vec::new(),
        (1, _) => {
            let mut out = b[..rb - 2].to_vec();
            out.push(b[rb - 1].clone());
            out
        }
        (_, 1) => a[..ra - 1].to_vec(),
        (2, 2) => vec![a[0].clone(), b[1].clone()],
        _ => {
            let batch_fb = if fallback.len() >= 2 {
                &fallback[..fallback.len() - 2]
            } else {
                &[]
            };
            let mut out = broadcast_sym_shapes(&a[..ra - 2], &b[..rb - 2], batch_fb);
            out.push(a[ra - 2].clone());
            out.push(b[rb - 1].clone());
            out
        }
    }
}

fn infer_reshape_sym_shape(
    input_sym: Option<&Vec<SymDim>>,
    target_shape: &[isize],
    fallback: &[usize],
) -> Vec<SymDim> {
    let single_sym: Option<String> = input_sym.and_then(|dims| {
        let mut syms = dims.iter().filter_map(|d| match d {
            SymDim::Symbolic(name) => Some(name.clone()),
            SymDim::Static(_) => None,
        });
        let first = syms.next()?;
        if syms.next().is_none() {
            Some(first)
        } else {
            None
        }
    });

    target_shape
        .iter()
        .enumerate()
        .map(|(axis, &d)| {
            if d >= 0 {
                SymDim::Static(d as usize)
            } else if let Some(ref sym_name) = single_sym {
                SymDim::Symbolic(sym_name.clone())
            } else {
                SymDim::Static(fallback.get(axis).copied().unwrap_or(1))
            }
        })
        .collect()
}
