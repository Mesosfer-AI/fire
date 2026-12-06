//! Variable-length packed sequence utilities (`PackedSequence`, `pad_sequence`,
//! `pack_padded_sequence`, `pad_packed_sequence`, packed `RNN`/`LSTM`/`GRU` execution)
//! and structured/unstructured weight pruning (`l1_unstructured`, `ln_structured`,
//! `random_unstructured`, `remove_prune`) matching PyTorch 2.14.1 semantics.

use std::cmp::Ordering;

use fire_tensor::{no_grad, Tensor};
use fire_types::{DType, Device, FireError, FireResult, Generator};

use crate::mlp_drop::Dropout;
use crate::rnn_transformer::{GRU, LSTM, RNN};

// ============================================================================
// Internal helpers
// ============================================================================

/// Gathers slices along `dim` using `indices` via native `take_along_dim` so autograd
/// flows seamlessly and `Device::Igpu` executes with `cpu_fallback_ops == 0`.
fn gather_dim(t: &Tensor, dim: usize, indices: &[usize]) -> FireResult<Tensor> {
    let mut idx_shape = vec![1usize; t.rank()];
    idx_shape[dim] = indices.len();
    let idx_i32: Vec<i32> = indices
        .iter()
        .map(|&i| {
            i32::try_from(i)
                .map_err(|_| FireError::OutOfBounds("gather_dim: index exceeds i32::MAX".into()))
        })
        .collect::<FireResult<_>>()?;
    let idx_t = Tensor::from_i32(&idx_i32, &idx_shape, t.device())?;
    t.take_along_dim(&idx_t, dim as isize)
}

fn validate_permutation(op: &str, name: &str, perm: &[usize], batch_size: usize) -> FireResult<()> {
    if perm.len() != batch_size {
        return Err(FireError::InvalidArgument(format!(
            "{op}: {name} length {} does not match batch_size {batch_size}",
            perm.len()
        )));
    }
    let mut seen = vec![false; batch_size];
    for &idx in perm {
        if idx >= batch_size {
            return Err(FireError::OutOfBounds(format!(
                "{op}: {name} index {idx} out of bounds for batch_size {batch_size}"
            )));
        }
        if seen[idx] {
            return Err(FireError::InvalidArgument(format!(
                "{op}: {name} contains duplicate index {idx}"
            )));
        }
        seen[idx] = true;
    }
    Ok(())
}

fn validate_packed_sequence(op: &str, seq: &PackedSequence) -> FireResult<(usize, usize)> {
    if seq.batch_sizes.is_empty() {
        return Err(FireError::InvalidArgument(format!(
            "{op}: PackedSequence batch_sizes must be non-empty"
        )));
    }
    if seq.data.rank() == 0 {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: PackedSequence data must have rank >= 1, got {}",
            seq.data.shape()
        )));
    }
    let mut total = 0usize;
    let mut prev = usize::MAX;
    for (t, &b) in seq.batch_sizes.iter().enumerate() {
        if b == 0 {
            return Err(FireError::InvalidArgument(format!(
                "{op}: PackedSequence batch_sizes[{t}] must be > 0"
            )));
        }
        if b > prev {
            return Err(FireError::InvalidArgument(format!(
                "{op}: PackedSequence batch_sizes must be non-increasing, got {b} after {prev} at step {t}"
            )));
        }
        total = total
            .checked_add(b)
            .ok_or_else(|| FireError::InvalidArgument(format!("{op}: batch_sizes sum overflow")))?;
        prev = b;
    }
    if seq.data.dims()[0] != total {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: PackedSequence data dim 0 ({}) does not match sum(batch_sizes) ({total})",
            seq.data.dims()[0]
        )));
    }
    let batch_size = seq.batch_sizes[0];
    if let Some(ref s_idx) = seq.sorted_indices {
        validate_permutation(op, "sorted_indices", s_idx, batch_size)?;
    }
    if let Some(ref u_idx) = seq.unsorted_indices {
        validate_permutation(op, "unsorted_indices", u_idx, batch_size)?;
    }
    Ok((seq.batch_sizes.len(), batch_size))
}

fn compute_step_offsets(batch_sizes: &[usize]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(batch_sizes.len());
    let mut off = 0usize;
    for &b in batch_sizes {
        offsets.push(off);
        off += b;
    }
    offsets
}

#[allow(clippy::too_many_arguments)]
fn resolve_packed_hidden(
    op: &str,
    hx: Option<&Tensor>,
    num_states: usize,
    batch_size: usize,
    hidden_size: usize,
    sorted_indices: Option<&[usize]>,
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    let h0 = match hx {
        None => Tensor::zeros(&[num_states, batch_size, hidden_size], dtype, device)?,
        Some(h) => {
            if h.device() != device {
                return Err(FireError::DeviceMismatch(format!(
                    "{op}: hx device {} differs from input device {device}",
                    h.device()
                )));
            }
            if h.dtype() != dtype {
                return Err(FireError::DTypeMismatch(format!(
                    "{op}: hx dtype {} differs from input dtype {dtype}",
                    h.dtype()
                )));
            }
            if h.rank() != 3 || h.dims() != [num_states, batch_size, hidden_size] {
                return Err(FireError::ShapeMismatch(format!(
                    "{op}: expected hx shape [{num_states}, {batch_size}, {hidden_size}], got {}",
                    h.shape()
                )));
            }
            h.clone()
        }
    };
    match sorted_indices {
        Some(s_idx) => gather_dim(&h0, 1, s_idx),
        None => Ok(h0),
    }
}

fn concat_chunks(chunks: Vec<Tensor>, dim: isize) -> FireResult<Tensor> {
    if chunks.len() == 1 {
        chunks
            .into_iter()
            .next()
            .ok_or_else(|| FireError::BackendError("concat_chunks: empty chunk list".into()))
    } else {
        let refs: Vec<&Tensor> = chunks.iter().collect();
        Tensor::cat(&refs, dim)
    }
}

// ============================================================================
// 1. PackedSequence & nn.utils.rnn
// ============================================================================

/// Contiguously packed batch of variable-length sequences matching
/// `torch.nn.utils.rnn.PackedSequence`.
#[derive(Debug, Clone)]
pub struct PackedSequence {
    /// Packed step data of shape `[sum(lengths), *]`.
    pub data: Tensor,
    /// Number of active sequences at each timestep `t` (strictly positive, non-increasing).
    pub batch_sizes: Vec<usize>,
    /// Permutation mapping sorted batch positions to original batch indices when `enforce_sorted == false`.
    pub sorted_indices: Option<Vec<usize>>,
    /// Inverse permutation mapping original batch indices back to sorted batch positions.
    pub unsorted_indices: Option<Vec<usize>>,
}

impl PackedSequence {
    /// Returns the batch size (`batch_sizes[0]`, or `0` if empty).
    #[inline]
    pub fn batch_size(&self) -> usize {
        self.batch_sizes.first().copied().unwrap_or(0)
    }

    /// Returns the maximum sequence length (`batch_sizes.len()`).
    #[inline]
    pub fn max_seq_len(&self) -> usize {
        self.batch_sizes.len()
    }
}

/// Pads a list of variable-length tensors `[L_i, *]` to equal length with `padding_value`,
/// matching `torch.nn.utils.rnn.pad_sequence`.
///
/// Output shape is `[B, T_max, *]` when `batch_first == true`, or `[T_max, B, *]` otherwise.
pub fn pad_sequence(
    sequences: &[Tensor],
    batch_first: bool,
    padding_value: f64,
) -> FireResult<Tensor> {
    let Some(first) = sequences.first() else {
        return Err(FireError::InvalidArgument(
            "pad_sequence expects a non-empty list of sequences".into(),
        ));
    };
    if first.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "pad_sequence requires sequences with rank >= 1, got 0-D scalar".into(),
        ));
    }
    let device = first.device();
    let dtype = first.dtype();
    let trailing = &first.dims()[1..];
    let mut max_len = first.dims()[0];

    for (idx, seq) in sequences.iter().enumerate().skip(1) {
        if seq.device() != device {
            return Err(FireError::DeviceMismatch(format!(
                "pad_sequence: sequence {idx} on {} differs from sequence 0 on {device}",
                seq.device()
            )));
        }
        if seq.dtype() != dtype {
            return Err(FireError::DTypeMismatch(format!(
                "pad_sequence: sequence {idx} dtype {} differs from sequence 0 dtype {dtype}",
                seq.dtype()
            )));
        }
        if seq.rank() == 0 || &seq.dims()[1..] != trailing {
            return Err(FireError::ShapeMismatch(format!(
                "pad_sequence: sequence {idx} trailing shape {:?} does not match {:?}",
                if seq.rank() > 0 {
                    &seq.dims()[1..]
                } else {
                    &[]
                },
                trailing
            )));
        }
        max_len = max_len.max(seq.dims()[0]);
    }

    let mut padded = Vec::with_capacity(sequences.len());
    for seq in sequences {
        let len = seq.dims()[0];
        if len == max_len {
            padded.push(seq.clone());
        } else {
            let mut pad_dims = Vec::with_capacity(1 + trailing.len());
            pad_dims.push(max_len - len);
            pad_dims.extend_from_slice(trailing);
            let pad = Tensor::full_with_dtype(&pad_dims, padding_value, dtype, device)?;
            if len == 0 {
                padded.push(pad);
            } else {
                padded.push(Tensor::cat(&[seq, &pad], 0)?);
            }
        }
    }

    let refs: Vec<&Tensor> = padded.iter().collect();
    Tensor::stack(&refs, if batch_first { 0 } else { 1 })
}

/// Packs a padded batch of variable-length sequences into a differentiable [`PackedSequence`],
/// matching `torch.nn.utils.rnn.pack_padded_sequence`.
pub fn pack_padded_sequence(
    input: &Tensor,
    lengths: &[usize],
    batch_first: bool,
    enforce_sorted: bool,
) -> FireResult<PackedSequence> {
    if input.rank() < 2 {
        return Err(FireError::ShapeMismatch(format!(
            "pack_padded_sequence expects rank >= 2 input, got {}",
            input.shape()
        )));
    }
    let tbi = if batch_first {
        input.transpose(0, 1)?
    } else {
        input.clone()
    };
    let t_max = tbi.dims()[0];
    let batch_size = tbi.dims()[1];

    if batch_size == 0 || lengths.is_empty() {
        return Err(FireError::InvalidArgument(
            "pack_padded_sequence requires non-empty batch and lengths".into(),
        ));
    }
    if lengths.len() != batch_size {
        return Err(FireError::InvalidArgument(format!(
            "pack_padded_sequence: lengths size ({}) must match batch_size ({batch_size})",
            lengths.len()
        )));
    }
    for (i, &len) in lengths.iter().enumerate() {
        if len == 0 || len > t_max {
            return Err(FireError::InvalidArgument(format!(
                "pack_padded_sequence: length[{i}]={len} must satisfy 1 <= len <= T_max ({t_max})"
            )));
        }
    }

    let (sorted_tbi, sorted_lengths, sorted_indices, unsorted_indices) = if enforce_sorted {
        for w in lengths.windows(2) {
            if w[0] < w[1] {
                return Err(FireError::InvalidArgument(
                    "pack_padded_sequence: lengths must be sorted in descending order when enforce_sorted=true".into(),
                ));
            }
        }
        (tbi, lengths.to_vec(), None, None)
    } else {
        let mut order: Vec<usize> = (0..batch_size).collect();
        order.sort_by(|&a, &b| lengths[b].cmp(&lengths[a]));
        let mut unsorted = vec![0usize; batch_size];
        for (sorted_pos, &orig_idx) in order.iter().enumerate() {
            unsorted[orig_idx] = sorted_pos;
        }
        let sorted_lens: Vec<usize> = order.iter().map(|&i| lengths[i]).collect();
        let reordered = gather_dim(&tbi, 1, &order)?;
        (reordered, sorted_lens, Some(order), Some(unsorted))
    };

    let max_active_len = sorted_lengths[0];
    let mut batch_sizes = Vec::with_capacity(max_active_len);
    let mut steps = Vec::with_capacity(max_active_len);
    for t in 0..max_active_len {
        let b_t = sorted_lengths.iter().filter(|&&l| l > t).count();
        batch_sizes.push(b_t);
        steps.push(sorted_tbi.select(0, t as isize)?.narrow(0, 0, b_t)?);
    }
    let data = concat_chunks(steps, 0)?;

    Ok(PackedSequence {
        data,
        batch_sizes,
        sorted_indices,
        unsorted_indices,
    })
}

/// Unpacks a [`PackedSequence`] back into a padded tensor and per-sequence lengths,
/// matching `torch.nn.utils.rnn.pad_packed_sequence`.
pub fn pad_packed_sequence(
    sequence: &PackedSequence,
    batch_first: bool,
    padding_value: f64,
    total_length: Option<usize>,
) -> FireResult<(Tensor, Vec<usize>)> {
    let (max_seq_len, batch_size) = validate_packed_sequence("pad_packed_sequence", sequence)?;
    let out_seq_len = match total_length {
        Some(tl) if tl < max_seq_len => {
            return Err(FireError::InvalidArgument(format!(
                "pad_packed_sequence: total_length ({tl}) must be >= max sequence length ({max_seq_len})"
            )));
        }
        Some(tl) => tl,
        None => max_seq_len,
    };

    let dtype = sequence.data.dtype();
    let device = sequence.data.device();
    let trailing = &sequence.data.dims()[1..];

    let mut time_steps = Vec::with_capacity(max_seq_len);
    let mut offset = 0usize;
    for &b_t in &sequence.batch_sizes {
        let active = sequence.data.narrow(0, offset, b_t)?;
        offset += b_t;
        if b_t < batch_size {
            let mut pad_dims = Vec::with_capacity(1 + trailing.len());
            pad_dims.push(batch_size - b_t);
            pad_dims.extend_from_slice(trailing);
            let pad = Tensor::full_with_dtype(&pad_dims, padding_value, dtype, device)?;
            time_steps.push(Tensor::cat(&[&active, &pad], 0)?);
        } else {
            time_steps.push(active);
        }
    }

    let step_refs: Vec<&Tensor> = time_steps.iter().collect();
    let mut padded_tbi = Tensor::stack(&step_refs, 0)?;
    if out_seq_len > max_seq_len {
        let mut extra_dims = Vec::with_capacity(2 + trailing.len());
        extra_dims.push(out_seq_len - max_seq_len);
        extra_dims.push(batch_size);
        extra_dims.extend_from_slice(trailing);
        let extra = Tensor::full_with_dtype(&extra_dims, padding_value, dtype, device)?;
        padded_tbi = Tensor::cat(&[&padded_tbi, &extra], 0)?;
    }

    let sorted_lengths: Vec<usize> = (0..batch_size)
        .map(|i| sequence.batch_sizes.iter().filter(|&&b| b > i).count())
        .collect();

    let (padded_tbi, lengths) = if let Some(ref u_idx) = sequence.unsorted_indices {
        let unsorted_tbi = gather_dim(&padded_tbi, 1, u_idx)?;
        let orig_lens = u_idx.iter().map(|&sp| sorted_lengths[sp]).collect();
        (unsorted_tbi, orig_lens)
    } else {
        (padded_tbi, sorted_lengths)
    };

    let padded = if batch_first {
        padded_tbi.transpose(0, 1)?.contiguous()?
    } else {
        padded_tbi
    };
    Ok((padded, lengths))
}

// ============================================================================
// 2. Packed RNN / LSTM / GRU Execution
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn forward_packed_single_state<F, R>(
    op: &str,
    input_size: usize,
    hidden_size: usize,
    num_layers: usize,
    dropout: f32,
    bidirectional: bool,
    layer_dropout: &Dropout,
    packed: &PackedSequence,
    hx: Option<&Tensor>,
    mut fwd_step: F,
    mut rev_step: R,
) -> FireResult<(PackedSequence, Tensor)>
where
    F: FnMut(usize, &Tensor, &Tensor) -> FireResult<Tensor>,
    R: FnMut(usize, &Tensor, &Tensor) -> FireResult<Tensor>,
{
    let (t_max, batch_size) = validate_packed_sequence(op, packed)?;
    if packed.data.rank() != 2 || packed.data.dims()[1] != input_size {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected packed data [total_tokens, {input_size}], got {}",
            packed.data.shape()
        )));
    }
    if !packed.data.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires floating-point input, got {}",
            packed.data.dtype()
        )));
    }

    let num_dirs = if bidirectional { 2 } else { 1 };
    let num_states = num_layers * num_dirs;
    let h0 = resolve_packed_hidden(
        op,
        hx,
        num_states,
        batch_size,
        hidden_size,
        packed.sorted_indices.as_deref(),
        packed.data.dtype(),
        packed.data.device(),
    )?;

    let offsets = compute_step_offsets(&packed.batch_sizes);
    let mut layer_data = packed.data.clone();
    let mut final_hs = Vec::with_capacity(num_states);

    for layer in 0..num_layers {
        // Forward direction: sequences finish as batch_sizes decreases.
        let mut h_f = h0.select(0, (layer * num_dirs) as isize)?;
        let mut prev_b = batch_size;
        let mut finished_h = Vec::new();
        let mut fwd_steps = Vec::with_capacity(t_max);
        for (t, &b_t) in packed.batch_sizes.iter().enumerate() {
            if b_t < prev_b {
                finished_h.push(h_f.narrow(0, b_t, prev_b - b_t)?);
                h_f = h_f.narrow(0, 0, b_t)?;
                prev_b = b_t;
            }
            let x_t = layer_data.narrow(0, offsets[t], b_t)?;
            h_f = fwd_step(layer, &x_t, &h_f)?;
            fwd_steps.push(h_f.clone());
        }
        finished_h.push(h_f);
        finished_h.reverse();
        final_hs.push(concat_chunks(finished_h, 0)?);
        let fwd_out = concat_chunks(fwd_steps, 0)?;

        // Reverse direction (if bidirectional): sequences enter at their last valid step.
        let layer_out = if bidirectional {
            let h0_r = h0.select(0, (layer * num_dirs + 1) as isize)?;
            let mut h_r: Option<Tensor> = None;
            let mut prev_rb = 0usize;
            let mut rev_steps = Vec::with_capacity(t_max);
            for t in (0..t_max).rev() {
                let b_t = packed.batch_sizes[t];
                let cur_h = match h_r {
                    None => h0_r.narrow(0, 0, b_t)?,
                    Some(prev) if b_t > prev_rb => {
                        let entering = h0_r.narrow(0, prev_rb, b_t - prev_rb)?;
                        Tensor::cat(&[&prev, &entering], 0)?
                    }
                    Some(prev) => prev,
                };
                prev_rb = b_t;
                let x_t = layer_data.narrow(0, offsets[t], b_t)?;
                let next_h = rev_step(layer, &x_t, &cur_h)?;
                rev_steps.push(next_h.clone());
                h_r = Some(next_h);
            }
            rev_steps.reverse();
            let rev_out = concat_chunks(rev_steps, 0)?;
            let final_h_r = h_r.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: empty packed sequence"))
            })?;
            final_hs.push(final_h_r);
            Tensor::cat(&[&fwd_out, &rev_out], 1)?
        } else {
            fwd_out
        };

        layer_data = if layer + 1 < num_layers && dropout > 0.0 {
            layer_dropout.forward(&layer_out)?
        } else {
            layer_out
        };
    }

    let h_refs: Vec<&Tensor> = final_hs.iter().collect();
    let h_n_sorted = Tensor::stack(&h_refs, 0)?;
    let h_n = match packed.unsorted_indices.as_deref() {
        Some(u_idx) => gather_dim(&h_n_sorted, 1, u_idx)?,
        None => h_n_sorted,
    };
    let out_packed = PackedSequence {
        data: layer_data,
        batch_sizes: packed.batch_sizes.clone(),
        sorted_indices: packed.sorted_indices.clone(),
        unsorted_indices: packed.unsorted_indices.clone(),
    };
    Ok((out_packed, h_n))
}

/// Runs a multi-layer (optionally bidirectional) [`RNN`] over a [`PackedSequence`],
/// advancing only active batch elements at each timestep and returning `(packed_out, h_n)`
/// with `h_n` unsorted back to original batch order, matching PyTorch `nn.RNN(packed, hx)`.
pub fn rnn_forward_packed(
    rnn: &RNN,
    packed: &PackedSequence,
    hx: Option<&Tensor>,
) -> FireResult<(PackedSequence, Tensor)> {
    forward_packed_single_state(
        "rnn_forward_packed",
        rnn.input_size,
        rnn.hidden_size,
        rnn.num_layers,
        rnn.dropout,
        rnn.bidirectional,
        &rnn.layer_dropout,
        packed,
        hx,
        |layer, x_t, h| rnn.fwd_cells[layer].forward_step(x_t, Some(h)),
        |layer, x_t, h| rnn.rev_cells[layer].forward_step(x_t, Some(h)),
    )
}

/// Runs a multi-layer (optionally bidirectional) [`GRU`] over a [`PackedSequence`],
/// advancing only active batch elements at each timestep and returning `(packed_out, h_n)`
/// with `h_n` unsorted back to original batch order, matching PyTorch `nn.GRU(packed, hx)`.
pub fn gru_forward_packed(
    gru: &GRU,
    packed: &PackedSequence,
    hx: Option<&Tensor>,
) -> FireResult<(PackedSequence, Tensor)> {
    forward_packed_single_state(
        "gru_forward_packed",
        gru.input_size,
        gru.hidden_size,
        gru.num_layers,
        gru.dropout,
        gru.bidirectional,
        &gru.layer_dropout,
        packed,
        hx,
        |layer, x_t, h| gru.fwd_cells[layer].forward_step(x_t, Some(h)),
        |layer, x_t, h| gru.rev_cells[layer].forward_step(x_t, Some(h)),
    )
}

/// Runs a multi-layer (optionally bidirectional) [`LSTM`] over a [`PackedSequence`],
/// advancing only active batch elements at each timestep and returning `(packed_out, (h_n, c_n))`
/// with `(h_n, c_n)` unsorted back to original batch order, matching PyTorch `nn.LSTM(packed, hx)`.
pub fn lstm_forward_packed(
    lstm: &LSTM,
    packed: &PackedSequence,
    hx: Option<(&Tensor, &Tensor)>,
) -> FireResult<(PackedSequence, (Tensor, Tensor))> {
    let op = "lstm_forward_packed";
    let (t_max, batch_size) = validate_packed_sequence(op, packed)?;
    if packed.data.rank() != 2 || packed.data.dims()[1] != lstm.input_size {
        return Err(FireError::ShapeMismatch(format!(
            "{op}: expected packed data [total_tokens, {}], got {}",
            lstm.input_size,
            packed.data.shape()
        )));
    }
    if !packed.data.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires floating-point input, got {}",
            packed.data.dtype()
        )));
    }

    let num_dirs = if lstm.bidirectional { 2 } else { 1 };
    let num_states = lstm.num_layers * num_dirs;
    let h0 = resolve_packed_hidden(
        op,
        hx.map(|(h, _)| h),
        num_states,
        batch_size,
        lstm.hidden_size,
        packed.sorted_indices.as_deref(),
        packed.data.dtype(),
        packed.data.device(),
    )?;
    let c0 = resolve_packed_hidden(
        op,
        hx.map(|(_, c)| c),
        num_states,
        batch_size,
        lstm.hidden_size,
        packed.sorted_indices.as_deref(),
        packed.data.dtype(),
        packed.data.device(),
    )?;

    let offsets = compute_step_offsets(&packed.batch_sizes);
    let mut layer_data = packed.data.clone();
    let mut final_hs = Vec::with_capacity(num_states);
    let mut final_cs = Vec::with_capacity(num_states);

    for layer in 0..lstm.num_layers {
        let idx_f = (layer * num_dirs) as isize;
        let mut h_f = h0.select(0, idx_f)?;
        let mut c_f = c0.select(0, idx_f)?;
        let mut prev_b = batch_size;
        let mut finished_h = Vec::new();
        let mut finished_c = Vec::new();
        let mut fwd_steps = Vec::with_capacity(t_max);

        for (t, &b_t) in packed.batch_sizes.iter().enumerate() {
            if b_t < prev_b {
                finished_h.push(h_f.narrow(0, b_t, prev_b - b_t)?);
                finished_c.push(c_f.narrow(0, b_t, prev_b - b_t)?);
                h_f = h_f.narrow(0, 0, b_t)?;
                c_f = c_f.narrow(0, 0, b_t)?;
                prev_b = b_t;
            }
            let x_t = layer_data.narrow(0, offsets[t], b_t)?;
            (h_f, c_f) = lstm.fwd_cells[layer].forward_step(&x_t, Some((&h_f, &c_f)))?;
            fwd_steps.push(h_f.clone());
        }
        finished_h.push(h_f);
        finished_c.push(c_f);
        finished_h.reverse();
        finished_c.reverse();
        final_hs.push(concat_chunks(finished_h, 0)?);
        final_cs.push(concat_chunks(finished_c, 0)?);
        let fwd_out = concat_chunks(fwd_steps, 0)?;

        let layer_out = if lstm.bidirectional {
            let idx_r = (layer * num_dirs + 1) as isize;
            let h0_r = h0.select(0, idx_r)?;
            let c0_r = c0.select(0, idx_r)?;
            let mut h_r: Option<Tensor> = None;
            let mut c_r: Option<Tensor> = None;
            let mut prev_rb = 0usize;
            let mut rev_steps = Vec::with_capacity(t_max);

            for t in (0..t_max).rev() {
                let b_t = packed.batch_sizes[t];
                let (cur_h, cur_c) = match (h_r, c_r) {
                    (None, None) => (h0_r.narrow(0, 0, b_t)?, c0_r.narrow(0, 0, b_t)?),
                    (Some(ph), Some(pc)) if b_t > prev_rb => {
                        let eh = h0_r.narrow(0, prev_rb, b_t - prev_rb)?;
                        let ec = c0_r.narrow(0, prev_rb, b_t - prev_rb)?;
                        (Tensor::cat(&[&ph, &eh], 0)?, Tensor::cat(&[&pc, &ec], 0)?)
                    }
                    (Some(ph), Some(pc)) => (ph, pc),
                    _ => {
                        return Err(FireError::BackendError(
                            "lstm_forward_packed: inconsistent reverse state".into(),
                        ));
                    }
                };
                prev_rb = b_t;
                let x_t = layer_data.narrow(0, offsets[t], b_t)?;
                let (next_h, next_c) =
                    lstm.rev_cells[layer].forward_step(&x_t, Some((&cur_h, &cur_c)))?;
                rev_steps.push(next_h.clone());
                h_r = Some(next_h);
                c_r = Some(next_c);
            }
            rev_steps.reverse();
            let rev_out = concat_chunks(rev_steps, 0)?;
            let final_h_r = h_r.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: empty packed sequence"))
            })?;
            let final_c_r = c_r.ok_or_else(|| {
                FireError::InvalidArgument(format!("{op}: empty packed sequence"))
            })?;
            final_hs.push(final_h_r);
            final_cs.push(final_c_r);
            Tensor::cat(&[&fwd_out, &rev_out], 1)?
        } else {
            fwd_out
        };

        layer_data = if layer + 1 < lstm.num_layers && lstm.dropout > 0.0 {
            lstm.layer_dropout.forward(&layer_out)?
        } else {
            layer_out
        };
    }

    let h_refs: Vec<&Tensor> = final_hs.iter().collect();
    let c_refs: Vec<&Tensor> = final_cs.iter().collect();
    let h_n_sorted = Tensor::stack(&h_refs, 0)?;
    let c_n_sorted = Tensor::stack(&c_refs, 0)?;
    let (h_n, c_n) = match packed.unsorted_indices.as_deref() {
        Some(u_idx) => (
            gather_dim(&h_n_sorted, 1, u_idx)?,
            gather_dim(&c_n_sorted, 1, u_idx)?,
        ),
        None => (h_n_sorted, c_n_sorted),
    };
    let out_packed = PackedSequence {
        data: layer_data,
        batch_sizes: packed.batch_sizes.clone(),
        sorted_indices: packed.sorted_indices.clone(),
        unsorted_indices: packed.unsorted_indices.clone(),
    };
    Ok((out_packed, (h_n, c_n)))
}

// ============================================================================
// 3. nn.utils.prune
// ============================================================================

/// Parameter pruning state holding the unpruned `orig` tensor and binary `mask` tensor
/// (`0.0` / `1.0`), matching PyTorch `torch.nn.utils.prune` (`weight_orig` / `weight_mask`).
#[derive(Debug, Clone)]
pub struct PruningState {
    pub orig: Tensor,
    pub mask: Tensor,
}

fn validate_prune_common(op: &str, weight: &Tensor, amount: f64) -> FireResult<()> {
    if !amount.is_finite() || !(0.0..=1.0).contains(&amount) {
        return Err(FireError::InvalidArgument(format!(
            "{op}: amount must be finite and in [0.0, 1.0], got {amount}"
        )));
    }
    if !weight.dtype().is_floating_point() {
        return Err(FireError::DTypeMismatch(format!(
            "{op}: requires floating-point weight tensor, got {}",
            weight.dtype()
        )));
    }
    Ok(())
}

/// Matches Python `round(amount * total)` (IEEE round-half-to-even) used by `torch.nn.utils.prune`.
#[inline]
fn compute_nparams_to_prune(amount: f64, total: usize) -> usize {
    let raw = (amount * (total as f64)).round_ties_even();
    if raw <= 0.0 {
        0
    } else {
        (raw as usize).min(total)
    }
}

/// Ascending magnitude comparison with NaNs ordered last and ties broken by lower index,
/// matching `torch.topk(..., largest=False)`.
#[inline]
fn cmp_score_asc(a_idx: usize, a_val: f64, b_idx: usize, b_val: f64) -> Ordering {
    match (a_val.is_nan(), b_val.is_nan()) {
        (true, true) => a_idx.cmp(&b_idx),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a_val
            .partial_cmp(&b_val)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a_idx.cmp(&b_idx)),
    }
}

fn build_mask_tensor(
    keep: &[bool],
    shape: &[usize],
    dtype: DType,
    device: Device,
) -> FireResult<Tensor> {
    no_grad(|| {
        if dtype == DType::F64 {
            let vals: Vec<f64> = keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
            Tensor::from_f64(&vals, shape, device)
        } else {
            let vals: Vec<f32> = keep.iter().map(|&k| if k { 1.0 } else { 0.0 }).collect();
            let m = Tensor::from_f32(&vals, shape, device)?;
            if dtype == DType::F32 {
                Ok(m)
            } else {
                m.to_dtype(dtype)
            }
        }
    })
}

fn finalize_prune(weight: &Tensor, mask: Tensor) -> FireResult<(Tensor, PruningState)> {
    let pruned = weight.mul(&mask)?;
    Ok((
        pruned,
        PruningState {
            orig: weight.clone(),
            mask,
        },
    ))
}

/// Prunes the `round_ties_even(amount * weight.numel())` smallest `|w|` entries to zero,
/// matching `torch.nn.utils.prune.l1_unstructured`.
pub fn l1_unstructured(weight: &Tensor, amount: f64) -> FireResult<(Tensor, PruningState)> {
    validate_prune_common("l1_unstructured", weight, amount)?;
    let numel = weight.numel();
    let n_prune = compute_nparams_to_prune(amount, numel);
    let (dtype, device) = (weight.dtype(), weight.device());

    if n_prune == 0 || numel == 0 || device == Device::Meta {
        let mask = no_grad(|| Tensor::ones(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }
    if n_prune == numel {
        let mask = no_grad(|| Tensor::zeros(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }

    let vals = weight.to_f64_vec()?;
    let mut order: Vec<usize> = (0..numel).collect();
    order.sort_by(|&a, &b| cmp_score_asc(a, vals[a].abs(), b, vals[b].abs()));

    let mut keep = vec![true; numel];
    for &idx in &order[..n_prune] {
        keep[idx] = false;
    }
    let mask = build_mask_tensor(&keep, weight.dims(), dtype, device)?;
    finalize_prune(weight, mask)
}

/// Prunes entire slices along `dim` with the smallest `L_n` norm,
/// matching `torch.nn.utils.prune.ln_structured`.
pub fn ln_structured(
    weight: &Tensor,
    amount: f64,
    n: f64,
    dim: isize,
) -> FireResult<(Tensor, PruningState)> {
    validate_prune_common("ln_structured", weight, amount)?;
    if n.is_nan() {
        return Err(FireError::InvalidArgument(
            "ln_structured: norm order n must not be NaN".into(),
        ));
    }
    if weight.rank() == 0 {
        return Err(FireError::ShapeMismatch(
            "ln_structured requires weight tensor with rank >= 1, got 0-D scalar".into(),
        ));
    }
    let d = weight.shape().resolve_dim(dim)?;
    let dim_size = weight.dims()[d];
    let n_prune = compute_nparams_to_prune(amount, dim_size);
    let (dtype, device) = (weight.dtype(), weight.device());

    if n_prune == 0 || weight.numel() == 0 || device == Device::Meta {
        let mask = no_grad(|| Tensor::ones(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }
    if n_prune == dim_size {
        let mask = no_grad(|| Tensor::zeros(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }

    let vals = weight.to_f64_vec()?;
    let outer: usize = weight.dims()[..d].iter().copied().product();
    let inner: usize = weight.dims()[d + 1..].iter().copied().product();
    let slice_elems = outer * inner;

    let mut norms = vec![0.0f64; dim_size];
    for (k, norm_slot) in norms.iter_mut().enumerate() {
        if slice_elems == 0 {
            *norm_slot = 0.0;
            continue;
        }
        if n == f64::INFINITY {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let v = vals[base + i].abs();
                    if v.is_nan() || v > acc {
                        acc = v;
                    }
                }
            }
            *norm_slot = acc;
        } else if n == f64::NEG_INFINITY {
            let mut acc = f64::INFINITY;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let v = vals[base + i].abs();
                    if v.is_nan() || v < acc {
                        acc = v;
                    }
                }
            }
            *norm_slot = acc;
        } else if n == 0.0 {
            let mut count = 0usize;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    if vals[base + i] != 0.0 {
                        count += 1;
                    }
                }
            }
            *norm_slot = count as f64;
        } else if (n - 1.0).abs() == 0.0 {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    acc += vals[base + i].abs();
                }
            }
            *norm_slot = acc;
        } else if (n - 2.0).abs() == 0.0 {
            let mut acc = 0.0f64;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let v = vals[base + i];
                    acc += v * v;
                }
            }
            *norm_slot = acc.sqrt();
        } else {
            let mut acc = 0.0f64;
            let mut has_zero = false;
            for o in 0..outer {
                let base = (o * dim_size + k) * inner;
                for i in 0..inner {
                    let a = vals[base + i].abs();
                    if a == 0.0 && n < 0.0 {
                        has_zero = true;
                    } else {
                        acc += a.powf(n);
                    }
                }
            }
            *norm_slot = if has_zero && !acc.is_nan() {
                0.0
            } else {
                acc.powf(1.0 / n)
            };
        }
    }

    let mut order: Vec<usize> = (0..dim_size).collect();
    order.sort_by(|&a, &b| cmp_score_asc(a, norms[a], b, norms[b]));

    let mut keep_slice = vec![true; dim_size];
    for &idx in &order[..n_prune] {
        keep_slice[idx] = false;
    }

    // Broadcast slice mask to full weight shape so `state.mask.shape() == weight.shape()`.
    let mut mask_shape = vec![1usize; weight.rank()];
    mask_shape[d] = dim_size;
    let mask_1d = build_mask_tensor(&keep_slice, &mask_shape, dtype, device)?;
    let mask = no_grad(|| mask_1d.expand(weight.dims())?.contiguous())?;
    finalize_prune(weight, mask)
}

/// Randomly prunes `round_ties_even(amount * weight.numel())` elements without replacement using `rng`,
/// matching `torch.nn.utils.prune.random_unstructured`.
pub fn random_unstructured(
    weight: &Tensor,
    amount: f64,
    rng: &mut Generator,
) -> FireResult<(Tensor, PruningState)> {
    validate_prune_common("random_unstructured", weight, amount)?;
    let numel = weight.numel();
    let n_prune = compute_nparams_to_prune(amount, numel);
    let (dtype, device) = (weight.dtype(), weight.device());

    if n_prune == 0 || numel == 0 || device == Device::Meta {
        let mask = no_grad(|| Tensor::ones(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }
    if n_prune == numel {
        let mask = no_grad(|| Tensor::zeros(weight.dims(), dtype, device))?;
        return finalize_prune(weight, mask);
    }

    let mut indices: Vec<usize> = (0..numel).collect();
    for i in 0..n_prune {
        let j = rng.next_i64_range(i as i64, numel as i64) as usize;
        indices.swap(i, j);
    }
    let mut keep = vec![true; numel];
    for &idx in &indices[..n_prune] {
        keep[idx] = false;
    }
    let mask = build_mask_tensor(&keep, weight.dims(), dtype, device)?;
    finalize_prune(weight, mask)
}

/// Permanently materializes `orig * mask` into a detached leaf tensor (preserving `orig`'s
/// `requires_grad` flag), matching `torch.nn.utils.prune.remove`.
pub fn remove_prune(state: &PruningState) -> FireResult<Tensor> {
    let materialized = no_grad(|| state.orig.mul(&state.mask))?;
    if state.orig.requires_grad() && materialized.dtype().is_floating_point() {
        materialized.with_requires_grad_checked(true)
    } else {
        Ok(materialized)
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use fire_tensor::{no_grad, Tensor};
    use fire_types::{Device, FireError, FireResult, Generator};

    use super::*;
    use crate::module::Module;
    use crate::rnn_transformer::{RNNNonlinearity, GRU, LSTM, RNN};

    fn assert_close(label: &str, got: &[f32], expected: &[f32], tol: f32) {
        assert_eq!(got.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in got.iter().zip(expected).enumerate() {
            assert!(
                (a - b).abs() <= tol,
                "{label}[{i}]: got {a}, expected {b} (diff={}, tol={tol})",
                (a - b).abs()
            );
        }
    }

    #[test]
    fn pad_pack_unpack_roundtrip_and_autograd() -> FireResult<()> {
        let s0 =
            Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2], Device::Cpu)?.with_requires_grad(true);
        let s1 = Tensor::from_f32(&[5.0, 6.0, 7.0, 8.0, 9.0, 10.0], &[3, 2], Device::Cpu)?
            .with_requires_grad(true);
        let s2 = Tensor::from_f32(&[11.0, 12.0], &[1, 2], Device::Cpu)?.with_requires_grad(true);

        let padded = pad_sequence(&[s0.clone(), s1.clone(), s2.clone()], true, -1.0)?;
        assert_eq!(padded.dims(), &[3, 3, 2]);
        assert_close(
            "pad_sequence",
            &padded.to_f32_vec()?,
            &[
                1.0, 2.0, 3.0, 4.0, -1.0, -1.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, -1.0,
                -1.0, -1.0, -1.0,
            ],
            1e-6,
        );

        let packed = pack_padded_sequence(&padded, &[2, 3, 1], true, false)?;
        assert_eq!(packed.batch_sizes, vec![3, 2, 1]);
        assert_eq!(packed.sorted_indices, Some(vec![1, 0, 2]));
        assert_eq!(packed.unsorted_indices, Some(vec![1, 0, 2]));
        assert_eq!(packed.data.dims(), &[6, 2]);

        let (unpacked, lens) = pad_packed_sequence(&packed, true, 0.0, Some(4))?;
        assert_eq!(lens, vec![2, 3, 1]);
        assert_eq!(unpacked.dims(), &[3, 4, 2]);

        // Weighted loss to verify autograd flows cleanly back to all 3 original sequences.
        let w_vals: Vec<f32> = (1..=24).map(|i| i as f32 * 0.1).collect();
        let w = Tensor::from_f32(&w_vals, &[3, 4, 2], Device::Cpu)?;
        unpacked.mul(&w)?.sum_dims(&[], false)?.backward()?;

        // s0 occupies batch 0, steps 0..2 -> w indices 0..4
        assert_close(
            "grad s0",
            &s0.grad().expect("s0 grad").to_f32_vec()?,
            &[0.1, 0.2, 0.3, 0.4],
            1e-5,
        );
        // s1 occupies batch 1, steps 0..3 -> w indices 8..14
        assert_close(
            "grad s1",
            &s1.grad().expect("s1 grad").to_f32_vec()?,
            &[0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
            1e-5,
        );
        // s2 occupies batch 2, step 0 -> w indices 16..18
        assert_close(
            "grad s2",
            &s2.grad().expect("s2 grad").to_f32_vec()?,
            &[1.7, 1.8],
            1e-5,
        );
        Ok(())
    }

    #[test]
    fn pack_pad_rnn_matches_pytorch_golden_baseline() -> FireResult<()> {
        // Exact case `adv_pack_pad_rnn_unsorted` from `.migration/advanced_research/baseline.jsonl`!
        let s0 = Tensor::deterministic_sin(&[2, 3], 188.0, 0.7, Device::Cpu)?;
        let s1 = Tensor::deterministic_sin(&[4, 3], 189.0, 0.7, Device::Cpu)?;
        let s2 = Tensor::deterministic_sin(&[1, 3], 190.0, 0.7, Device::Cpu)?;
        let padded = pad_sequence(&[s0, s1, s2], true, 0.0)?;
        let packed = pack_padded_sequence(&padded, &[2, 4, 1], true, false)?;
        assert_eq!(packed.batch_sizes, vec![3, 2, 1, 1]);

        let w_ih = Tensor::deterministic_sin(&[2, 3], 191.0, 0.4, Device::Cpu)?;
        let w_hh = Tensor::deterministic_sin(&[2, 2], 192.0, 0.4, Device::Cpu)?;
        let b_ih = Tensor::deterministic_sin(&[2], 193.0, 0.1, Device::Cpu)?;
        let b_hh = Tensor::deterministic_sin(&[2], 194.0, 0.1, Device::Cpu)?;

        let rnn = RNN::new(
            3,
            2,
            1,
            RNNNonlinearity::Tanh,
            true,
            true,
            0.0,
            false,
            7,
            Device::Cpu,
        )?;
        no_grad(|| -> FireResult<()> {
            rnn.fwd_cells[0].weight_ih.copy_(&w_ih)?;
            rnn.fwd_cells[0].weight_hh.copy_(&w_hh)?;
            if let Some(ref b) = rnn.fwd_cells[0].bias_ih {
                b.copy_(&b_ih)?;
            }
            if let Some(ref b) = rnn.fwd_cells[0].bias_hh {
                b.copy_(&b_hh)?;
            }
            Ok(())
        })?;

        let (packed_out, _h_n) = rnn_forward_packed(&rnn, &packed, None)?;
        let (unpacked, out_lens) = pad_packed_sequence(&packed_out, true, 0.0, None)?;
        assert_eq!(out_lens, vec![2, 4, 1]);

        // Exact PyTorch 2.14.1 golden baseline values rounded to 3 decimals:
        let expected = [
            -0.256, 0.138, -0.084, -0.419, 0.0, 0.0, 0.0, 0.0, -0.09, -0.462, 0.198, -0.418, 0.067,
            -0.093, -0.183, 0.397, 0.034, -0.579, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert_close(
            "adv_pack_pad_rnn_unsorted",
            &unpacked.to_f32_vec()?,
            &expected,
            2e-3,
        );
        Ok(())
    }

    #[test]
    fn packed_bidirectional_multilayer_lstm_and_gru_match_per_sequence() -> FireResult<()> {
        let s0 =
            Tensor::deterministic_sin(&[2, 3], 10.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let s1 =
            Tensor::deterministic_sin(&[4, 3], 11.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let s2 =
            Tensor::deterministic_sin(&[1, 3], 12.0, 0.8, Device::Cpu)?.with_requires_grad(true);
        let seqs = [s0.clone(), s1.clone(), s2.clone()];
        let lens = [2usize, 4, 1];

        let padded = pad_sequence(&seqs, true, 0.0)?;
        let packed = pack_padded_sequence(&padded, &lens, true, false)?;

        // 2-layer bidirectional LSTM with non-zero initial (h0, c0)
        let lstm = LSTM::new(3, 4, 2, true, true, 0.0, true, 42, Device::Cpu)?;
        let h0 =
            Tensor::deterministic_sin(&[4, 3, 4], 20.0, 0.5, Device::Cpu)?.with_requires_grad(true);
        let c0 =
            Tensor::deterministic_sin(&[4, 3, 4], 21.0, 0.5, Device::Cpu)?.with_requires_grad(true);

        let (p_out, (hn, cn)) = lstm_forward_packed(&lstm, &packed, Some((&h0, &c0)))?;
        let (u_out, out_lens) = pad_packed_sequence(&p_out, true, 0.0, None)?;
        assert_eq!(out_lens, vec![2, 4, 1]);
        assert_eq!(hn.dims(), &[4, 3, 4]);
        assert_eq!(cn.dims(), &[4, 3, 4]);

        for (i, seq) in seqs.iter().enumerate() {
            let h0_i = h0.narrow(1, i, 1)?;
            let c0_i = c0.narrow(1, i, 1)?;
            let (ref_o, (ref_h, ref_c)) =
                lstm.forward_seq(&seq.unsqueeze(0)?, Some((&h0_i, &c0_i)))?;
            let got_o = u_out.select(0, i as isize)?.narrow(0, 0, lens[i])?;
            let got_h = hn.narrow(1, i, 1)?;
            let got_c = cn.narrow(1, i, 1)?;
            assert_close(
                "bi-lstm out",
                &got_o.to_f32_vec()?,
                &ref_o.squeeze_dim(0)?.to_f32_vec()?,
                1e-5,
            );
            assert_close(
                "bi-lstm h_n",
                &got_h.to_f32_vec()?,
                &ref_h.to_f32_vec()?,
                1e-5,
            );
            assert_close(
                "bi-lstm c_n",
                &got_c.to_f32_vec()?,
                &ref_c.to_f32_vec()?,
                1e-5,
            );
        }

        // Verify backward flows through packed LSTM to inputs, h0, c0, and weights.
        u_out
            .sum_dims(&[], false)?
            .add(&hn.sum_dims(&[], false)?)?
            .add(&cn.sum_dims(&[], false)?)?
            .backward()?;
        assert!(s0.grad().is_some());
        assert!(s1.grad().is_some());
        assert!(s2.grad().is_some());
        assert!(h0.grad().is_some());
        assert!(c0.grad().is_some());

        // 2-layer bidirectional GRU parity against single-sequence forward_seq
        let gru = GRU::new(3, 4, 2, true, true, 0.0, true, 99, Device::Cpu)?;
        let gh0 = Tensor::deterministic_sin(&[4, 3, 4], 30.0, 0.5, Device::Cpu)?;
        let padded_g = pad_sequence(&[s0.detach(), s1.detach(), s2.detach()], true, 0.0)?;
        let packed_g = pack_padded_sequence(&padded_g, &lens, true, false)?;
        let (gp_out, ghn) = gru_forward_packed(&gru, &packed_g, Some(&gh0))?;
        let (gu_out, _) = pad_packed_sequence(&gp_out, true, 0.0, None)?;
        for (i, seq) in seqs.iter().enumerate() {
            let h0_i = gh0.narrow(1, i, 1)?;
            let (ref_o, ref_h) = gru.forward_seq(&seq.detach().unsqueeze(0)?, Some(&h0_i))?;
            let got_o = gu_out.select(0, i as isize)?.narrow(0, 0, lens[i])?;
            let got_h = ghn.narrow(1, i, 1)?;
            assert_close(
                "bi-gru out",
                &got_o.to_f32_vec()?,
                &ref_o.squeeze_dim(0)?.to_f32_vec()?,
                1e-5,
            );
            assert_close(
                "bi-gru h_n",
                &got_h.to_f32_vec()?,
                &ref_h.to_f32_vec()?,
                1e-5,
            );
        }
        Ok(())
    }

    #[test]
    fn pack_pad_validation_errors() -> FireResult<()> {
        let empty: &[Tensor] = &[];
        assert!(matches!(
            pad_sequence(empty, true, 0.0),
            Err(FireError::InvalidArgument(_))
        ));

        let x = Tensor::zeros(&[2, 4, 3], DType::F32, Device::Cpu)?;
        // Unsorted with enforce_sorted=true -> InvalidArgument
        assert!(matches!(
            pack_padded_sequence(&x, &[2, 4], true, true),
            Err(FireError::InvalidArgument(_))
        ));
        // Length 0 -> InvalidArgument
        assert!(matches!(
            pack_padded_sequence(&x, &[2, 0], true, true),
            Err(FireError::InvalidArgument(_))
        ));
        // Length > T_max -> InvalidArgument
        assert!(matches!(
            pack_padded_sequence(&x, &[5, 2], true, true),
            Err(FireError::InvalidArgument(_))
        ));
        // Mismatched lengths count -> InvalidArgument
        assert!(matches!(
            pack_padded_sequence(&x, &[2], true, true),
            Err(FireError::InvalidArgument(_))
        ));

        let packed = pack_padded_sequence(&x, &[4, 2], true, true)?;
        // total_length < max_seq_len -> InvalidArgument
        assert!(matches!(
            pad_packed_sequence(&packed, true, 0.0, Some(3)),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn prune_l1_ln_random_and_remove_match_pytorch_baselines() -> FireResult<()> {
        // 1. Exact golden baseline `adv_prune_l1_unstructured`
        let w1 = Tensor::from_f32(
            &[0.1, -0.9, 0.3, -0.05, 0.8, -0.2, 0.7, -0.4],
            &[2, 4],
            Device::Cpu,
        )?
        .with_requires_grad(true);
        let (p1, st1) = l1_unstructured(&w1, 0.5)?;
        assert_close(
            "l1_unstructured",
            &p1.to_f32_vec()?,
            &[0.0, -0.9, 0.0, 0.0, 0.8, 0.0, 0.7, -0.4],
            1e-6,
        );
        assert_eq!(st1.mask.sum_dims(&[], false)?.item_f32()? as usize, 4);
        // Autograd through pruned weight masks gradients to zero for pruned positions.
        p1.sum_dims(&[], false)?.backward()?;
        assert_close(
            "l1_unstructured grad",
            &w1.grad().expect("w1 grad").to_f32_vec()?,
            &[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            1e-6,
        );

        // 2. Exact golden baseline `adv_prune_ln_structured`
        let w2 = Tensor::from_f32(
            &[0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.3, 0.3, 0.3, 2.0, 2.0, 2.0],
            &[4, 3],
            Device::Cpu,
        )?;
        let (p2, st2) = ln_structured(&w2, 0.5, 2.0, 0)?;
        assert_close(
            "ln_structured",
            &p2.to_f32_vec()?,
            &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0],
            1e-6,
        );
        assert_eq!(st2.mask.dims(), &[4, 3]);
        assert_eq!(st2.mask.sum_dims(&[], false)?.item_f32()? as usize, 6);

        // 3. Round-half-to-even check matching PyTorch (5 * 0.5 = 2.5 -> 2 pruned, 3 kept)
        let w5 = Tensor::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0], &[5], Device::Cpu)?;
        let (_, st5) = l1_unstructured(&w5, 0.5)?;
        assert_eq!(st5.mask.sum_dims(&[], false)?.item_f32()? as usize, 3);

        // 4. random_unstructured determinism and exact count
        let mut rng_a = Generator::new(12345);
        let mut rng_b = Generator::new(12345);
        let (pr_a, st_a) = random_unstructured(&w2, 0.25, &mut rng_a)?;
        let (pr_b, st_b) = random_unstructured(&w2, 0.25, &mut rng_b)?;
        assert_eq!(st_a.mask.sum_dims(&[], false)?.item_f32()? as usize, 9);
        assert_close(
            "random deterministic",
            &pr_a.to_f32_vec()?,
            &pr_b.to_f32_vec()?,
            0.0,
        );
        assert_close(
            "random mask deterministic",
            &st_a.mask.to_f32_vec()?,
            &st_b.mask.to_f32_vec()?,
            0.0,
        );

        // 5. remove_prune permanently materializes orig * mask and preserves requires_grad
        let perm = remove_prune(&st1)?;
        assert!(perm.requires_grad());
        assert_close("remove_prune", &perm.to_f32_vec()?, &p1.to_f32_vec()?, 1e-6);

        // 6. Invalid amount errors
        assert!(matches!(
            l1_unstructured(&w2, 1.5),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            l1_unstructured(&w2, -0.1),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ln_structured(&w2, f64::NAN, 2.0, 0),
            Err(FireError::InvalidArgument(_))
        ));
        assert!(matches!(
            ln_structured(&w2, 0.5, f64::NAN, 0),
            Err(FireError::InvalidArgument(_))
        ));
        Ok(())
    }

    #[test]
    fn live_igpu_zero_fallback_pack_pad_rnn_and_prune() -> FireResult<()> {
        if !fire_backend::igpu_is_available() {
            return Ok(());
        }

        // Build CPU reference RNN, LSTM, GRU and move clones onto iGPU.
        let rnn_cpu = RNN::new(
            3,
            4,
            2,
            RNNNonlinearity::Tanh,
            true,
            true,
            0.0,
            true,
            7,
            Device::Cpu,
        )?;
        let mut rnn_gpu = rnn_cpu.clone();
        rnn_gpu.to_device_dtype(Some(Device::Igpu), None)?;

        let lstm_cpu = LSTM::new(3, 4, 1, true, true, 0.0, true, 8, Device::Cpu)?;
        let mut lstm_gpu = lstm_cpu.clone();
        lstm_gpu.to_device_dtype(Some(Device::Igpu), None)?;

        let gru_cpu = GRU::new(3, 4, 1, true, true, 0.0, false, 9, Device::Cpu)?;
        let mut gru_gpu = gru_cpu.clone();
        gru_gpu.to_device_dtype(Some(Device::Igpu), None)?;

        let c0 =
            Tensor::deterministic_sin(&[2, 3], 70.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let c1 =
            Tensor::deterministic_sin(&[4, 3], 71.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let c2 =
            Tensor::deterministic_sin(&[1, 3], 72.0, 0.7, Device::Cpu)?.with_requires_grad(true);
        let cp = pack_padded_sequence(
            &pad_sequence(&[c0, c1, c2], true, 0.0)?,
            &[2, 4, 1],
            true,
            false,
        )?;
        let (cr_out, cr_hn) = rnn_forward_packed(&rnn_cpu, &cp, None)?;
        let (cr_unp, _) = pad_packed_sequence(&cr_out, true, 0.0, None)?;

        let g0 =
            Tensor::deterministic_sin(&[2, 3], 70.0, 0.7, Device::Igpu)?.with_requires_grad(true);
        let g1 =
            Tensor::deterministic_sin(&[4, 3], 71.0, 0.7, Device::Igpu)?.with_requires_grad(true);
        let g2 =
            Tensor::deterministic_sin(&[1, 3], 72.0, 0.7, Device::Igpu)?.with_requires_grad(true);
        let wg =
            Tensor::deterministic_sin(&[4, 3], 73.0, 1.0, Device::Igpu)?.with_requires_grad(true);

        let before = fire_backend::execution_stats();
        let gp = pack_padded_sequence(
            &pad_sequence(&[g0.clone(), g1.clone(), g2.clone()], true, 0.0)?,
            &[2, 4, 1],
            true,
            false,
        )?;
        let (gr_out, gr_hn) = rnn_forward_packed(&rnn_gpu, &gp, None)?;
        let (gr_unp, g_lens) = pad_packed_sequence(&gr_out, true, 0.0, None)?;
        assert_eq!(g_lens, vec![2, 4, 1]);
        gr_unp
            .sum_dims(&[], false)?
            .add(&gr_hn.sum_dims(&[], false)?)?
            .backward()?;

        let (gl_out, (gl_hn, gl_cn)) = lstm_forward_packed(&lstm_gpu, &gp, None)?;
        let _ = pad_packed_sequence(&gl_out, true, 0.0, None)?;
        let _ = (gl_hn, gl_cn);
        let (gg_out, _gg_hn) = gru_forward_packed(&gru_gpu, &gp, None)?;
        let _ = pad_packed_sequence(&gg_out, true, 0.0, None)?;

        let (p_l1, st_l1) = l1_unstructured(&wg, 0.5)?;
        let (p_ln, _st_ln) = ln_structured(&wg, 0.5, 2.0, 0)?;
        let mut rng = Generator::new(55);
        let (p_rnd, _st_rnd) = random_unstructured(&wg, 0.25, &mut rng)?;
        let _perm = remove_prune(&st_l1)?;
        p_l1.add(&p_ln)?
            .add(&p_rnd)?
            .sum_dims(&[], false)?
            .backward()?;

        let after = fire_backend::execution_stats();
        assert_eq!(
            after.cpu_fallback_ops - before.cpu_fallback_ops,
            0,
            "rnn_pack_prune triggered CPU fallback on iGPU"
        );
        assert_close(
            "iGPU vs CPU packed RNN out",
            &gr_unp.to_f32_vec()?,
            &cr_unp.to_f32_vec()?,
            1e-3,
        );
        assert_close(
            "iGPU vs CPU packed RNN h_n",
            &gr_hn.to_f32_vec()?,
            &cr_hn.to_f32_vec()?,
            1e-3,
        );
        Ok(())
    }

    #[test]
    fn packed_multilayer_rnn_gru_lstm_dropout_train_vs_eval() -> FireResult<()> {
        let s0 = Tensor::deterministic_sin(&[4, 6], 110.0, 0.8, Device::Cpu)?;
        let s1 = Tensor::deterministic_sin(&[3, 6], 111.0, 0.8, Device::Cpu)?;
        let s2 = Tensor::deterministic_sin(&[2, 6], 112.0, 0.8, Device::Cpu)?;
        let padded = pad_sequence(&[s0, s1, s2], true, 0.0)?;
        let packed = pack_padded_sequence(&padded, &[4, 3, 2], true, false)?;

        // 1. 2-layer RNN with dropout=0.5
        let mut rnn = RNN::new(
            6,
            8,
            2,
            RNNNonlinearity::Tanh,
            true,
            true,
            0.5,
            false,
            17,
            Device::Cpu,
        )?;
        let (r_train1, _) = rnn_forward_packed(&rnn, &packed, None)?;
        let (r_train2, _) = rnn_forward_packed(&rnn, &packed, None)?;
        let r1 = r_train1.data.to_f32_vec()?;
        let r2 = r_train2.data.to_f32_vec()?;
        assert!(
            r1.iter().zip(&r2).any(|(a, b)| (a - b).abs() > 1e-5),
            "packed RNN train mode must sample distinct dropout masks across calls"
        );
        rnn.eval();
        let (r_eval1, _) = rnn_forward_packed(&rnn, &packed, None)?;
        let (r_eval2, _) = rnn_forward_packed(&rnn, &packed, None)?;
        assert_close(
            "packed RNN eval deterministic",
            &r_eval1.data.to_f32_vec()?,
            &r_eval2.data.to_f32_vec()?,
            0.0,
        );
        let rnn_nodrop = RNN::new(
            6,
            8,
            2,
            RNNNonlinearity::Tanh,
            true,
            true,
            0.0,
            false,
            17,
            Device::Cpu,
        )?;
        let (r_nodrop, _) = rnn_forward_packed(&rnn_nodrop, &packed, None)?;
        assert_close(
            "packed RNN eval matches zero dropout",
            &r_eval1.data.to_f32_vec()?,
            &r_nodrop.data.to_f32_vec()?,
            1e-6,
        );

        // 2. 2-layer GRU with dropout=0.5
        let mut gru = GRU::new(6, 8, 2, true, true, 0.5, false, 23, Device::Cpu)?;
        let (g_train1, _) = gru_forward_packed(&gru, &packed, None)?;
        let (g_train2, _) = gru_forward_packed(&gru, &packed, None)?;
        let g1 = g_train1.data.to_f32_vec()?;
        let g2 = g_train2.data.to_f32_vec()?;
        assert!(
            g1.iter().zip(&g2).any(|(a, b)| (a - b).abs() > 1e-5),
            "packed GRU train mode must sample distinct dropout masks across calls"
        );
        gru.eval();
        let (g_eval1, _) = gru_forward_packed(&gru, &packed, None)?;
        let (g_eval2, _) = gru_forward_packed(&gru, &packed, None)?;
        assert_close(
            "packed GRU eval deterministic",
            &g_eval1.data.to_f32_vec()?,
            &g_eval2.data.to_f32_vec()?,
            0.0,
        );
        let gru_nodrop = GRU::new(6, 8, 2, true, true, 0.0, false, 23, Device::Cpu)?;
        let (g_nodrop, _) = gru_forward_packed(&gru_nodrop, &packed, None)?;
        assert_close(
            "packed GRU eval matches zero dropout",
            &g_eval1.data.to_f32_vec()?,
            &g_nodrop.data.to_f32_vec()?,
            1e-6,
        );

        // 3. 2-layer LSTM with dropout=0.5
        let mut lstm = LSTM::new(6, 8, 2, true, true, 0.5, false, 31, Device::Cpu)?;
        let (l_train1, _) = lstm_forward_packed(&lstm, &packed, None)?;
        let (l_train2, _) = lstm_forward_packed(&lstm, &packed, None)?;
        let l1 = l_train1.data.to_f32_vec()?;
        let l2 = l_train2.data.to_f32_vec()?;
        assert!(
            l1.iter().zip(&l2).any(|(a, b)| (a - b).abs() > 1e-5),
            "packed LSTM train mode must sample distinct dropout masks across calls"
        );
        lstm.eval();
        let (l_eval1, _) = lstm_forward_packed(&lstm, &packed, None)?;
        let (l_eval2, _) = lstm_forward_packed(&lstm, &packed, None)?;
        assert_close(
            "packed LSTM eval deterministic",
            &l_eval1.data.to_f32_vec()?,
            &l_eval2.data.to_f32_vec()?,
            0.0,
        );
        let lstm_nodrop = LSTM::new(6, 8, 2, true, true, 0.0, false, 31, Device::Cpu)?;
        let (l_nodrop, _) = lstm_forward_packed(&lstm_nodrop, &packed, None)?;
        assert_close(
            "packed LSTM eval matches zero dropout",
            &l_eval1.data.to_f32_vec()?,
            &l_nodrop.data.to_f32_vec()?,
            1e-6,
        );
        Ok(())
    }

    #[test]
    fn ln_structured_negative_n_preserves_nan_with_zero() -> FireResult<()> {
        // Row 0: [0.0, NaN] -> norm must remain NaN (sorted last by cmp_score_asc), NOT 0.0
        // Row 1: [0.0, 2.0] -> norm is 0.0 (smallest finite norm -> pruned first)
        // Row 2: [1.0, 1.0] -> norm is positive finite (~0.707)
        let w = Tensor::from_f32(&[0.0, f32::NAN, 0.0, 2.0, 1.0, 1.0], &[3, 2], Device::Cpu)?;
        let (_pruned, st) = ln_structured(&w, 1.0 / 3.0, -2.0, 0)?;
        // Exactly 1 row pruned: row 1 ([0.0, 2.0]) must be pruned, while row 0 ([0.0, NaN]) and row 2 are kept.
        assert_close(
            "ln_structured negative n NaN+zero mask",
            &st.mask.to_f32_vec()?,
            &[1.0, 1.0, 0.0, 0.0, 1.0, 1.0],
            0.0,
        );
        Ok(())
    }
}
