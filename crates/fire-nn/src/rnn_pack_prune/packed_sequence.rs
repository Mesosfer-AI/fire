//! Variable-length packed sequence utilities (`PackedSequence`, `pad_sequence`,
//! `pack_padded_sequence`, `pad_packed_sequence`) and packed `RNN`/`LSTM`/`GRU` execution.

use fire_tensor::Tensor;
use fire_types::{DType, Device, FireError, FireResult};

use crate::mlp_drop::Dropout;
use crate::rnn_transformer::{GRU, LSTM, RNN};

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
