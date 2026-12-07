//! Linear-scan static liveness analysis and buffer slot memory planner
//! for single-output, multi-output, and joint forward+backward graphs.

use fire_types::{DType, Shape};

use crate::ir::{IrGraph, ValueId};

/// Identifier of a statically planned reusable buffer slot.
pub type BufferSlotId = usize;

/// Summary metrics for static liveness buffer reuse planning.
#[derive(Debug, Clone, Default)]
pub struct MemoryPlanStats {
    pub num_ssa_intermediates: usize,
    pub num_allocated_slots: usize,
    pub unplanned_bytes: usize,
    pub planned_peak_bytes: usize,
    pub bytes_saved_pct: f64,
}

/// Liveness interval `[birth_idx, last_use_idx]` and assigned buffer slot for an SSA value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueLiveness {
    pub value_id: ValueId,
    pub birth_idx: usize,
    pub last_use_idx: usize,
    pub byte_size: usize,
    pub slot: BufferSlotId,
}

/// Complete static memory plan and per-step intermediate release schedule.
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    pub stats: MemoryPlanStats,
    pub intervals: Vec<ValueLiveness>,
    /// For each execution step `step_idx`, intermediate values whose liveness ends right
    /// after `step_idx` finishes and can be dropped immediately for slab-pool reuse.
    pub release_after_step: Vec<Vec<ValueId>>,
    /// Maps each [`ValueId`] to its assigned [`BufferSlotId`] (`None` for external inputs).
    pub value_to_slot: Vec<Option<BufferSlotId>>,
    /// Byte capacity of each statically allocated buffer slot.
    pub slot_sizes: Vec<usize>,
}

/// Descriptor of one live tensor buffer interval across a joint forward+backward schedule.
#[derive(Debug, Clone)]
pub(crate) struct JointInterval {
    pub birth_idx: usize,
    pub last_use_idx: usize,
    pub shape: Shape,
    pub dtype: DType,
}

impl JointInterval {
    #[inline]
    fn byte_size(&self) -> usize {
        self.shape.numel().saturating_mul(self.dtype.byte_size())
    }
}

/// Metadata tracked per statically allocated slot during linear-scan reuse assignment.
struct SlotMeta {
    shape: Shape,
    dtype: DType,
    byte_size: usize,
    free_after: usize,
}

/// Picks the best reusable slot for `(shape, dtype, byte_size)` born at `birth`.
///
/// Prioritizes an exact `(shape, dtype)` match first (zero internal fragmentation),
/// then falls back to the tightest free slot whose byte capacity fits within `[byte_size, 2 * byte_size]`.
fn assign_slot(
    slots: &mut Vec<SlotMeta>,
    birth: usize,
    end: usize,
    shape: &Shape,
    dtype: DType,
    byte_size: usize,
) -> BufferSlotId {
    let mut exact_match: Option<BufferSlotId> = None;
    let mut best_fit: Option<BufferSlotId> = None;
    let mut best_fit_size = usize::MAX;
    let max_acceptable = byte_size.saturating_mul(2);

    for (slot_id, meta) in slots.iter().enumerate() {
        // Strictly `free_after < birth` because step `birth` reads inputs while writing its output.
        if meta.free_after >= birth {
            continue;
        }
        if meta.dtype == dtype && meta.shape == *shape {
            exact_match = Some(slot_id);
            break;
        }
        if meta.byte_size >= byte_size
            && meta.byte_size <= max_acceptable
            && meta.byte_size < best_fit_size
        {
            best_fit = Some(slot_id);
            best_fit_size = meta.byte_size;
        }
    }

    if let Some(slot_id) = exact_match.or(best_fit) {
        slots[slot_id].free_after = end;
        slot_id
    } else {
        let slot_id = slots.len();
        slots.push(SlotMeta {
            shape: shape.clone(),
            dtype,
            byte_size,
            free_after: end,
        });
        slot_id
    }
}

/// Runs linear-scan liveness analysis on `graph` (supporting single or multiple outputs) and
/// assigns non-overlapping intermediates to reusable buffer slots matching `(shape, dtype)` or
/// tight byte size class.
pub fn plan_memory(graph: &IrGraph) -> MemoryPlan {
    let n = graph.nodes.len();
    let mut last_use = vec![0usize; n];
    for node in &graph.nodes {
        last_use[node.id] = node.id;
    }

    for node in &graph.nodes {
        let step = node.id;
        node.for_each_operand(|dep| {
            if dep < n && step > last_use[dep] {
                last_use[dep] = step;
            }
        });
    }

    let mut is_output = vec![false; n];
    for &out_id in graph.outputs() {
        if out_id < n {
            is_output[out_id] = true;
            // Keep all graph outputs alive past the final step so the caller receives them.
            last_use[out_id] = n;
        }
    }

    let mut release_after_step = vec![Vec::new(); n];
    let mut value_to_slot = vec![None; n];
    let mut slots: Vec<SlotMeta> = Vec::new();
    let mut intervals = Vec::new();
    let mut unplanned_bytes = 0usize;

    for node in &graph.nodes {
        if node.is_input() {
            continue;
        }
        let birth = node.id;
        let end = last_use[birth];
        let byte_size = node.byte_size();
        unplanned_bytes = unplanned_bytes.saturating_add(byte_size);

        let slot = assign_slot(&mut slots, birth, end, &node.shape, node.dtype, byte_size);

        value_to_slot[birth] = Some(slot);
        intervals.push(ValueLiveness {
            value_id: birth,
            birth_idx: birth,
            last_use_idx: end,
            byte_size,
            slot,
        });

        if !is_output[birth] && end < n {
            release_after_step[end].push(birth);
        }
    }

    let slot_sizes: Vec<usize> = slots.iter().map(|s| s.byte_size).collect();
    let planned_peak_bytes: usize = slot_sizes.iter().copied().sum();
    let bytes_saved_pct = if unplanned_bytes > 0 {
        let saved = unplanned_bytes.saturating_sub(planned_peak_bytes);
        (saved as f64 / unplanned_bytes as f64) * 100.0
    } else {
        0.0
    };

    let stats = MemoryPlanStats {
        num_ssa_intermediates: intervals.len(),
        num_allocated_slots: slot_sizes.len(),
        unplanned_bytes,
        planned_peak_bytes,
        bytes_saved_pct,
    };

    MemoryPlan {
        stats,
        intervals,
        release_after_step,
        value_to_slot,
        slot_sizes,
    }
}

/// Computes joint forward+backward memory plan statistics for `fwd_graph` given the forward
/// values retained across the backward boundary (`saved_ids`) and the count of lowered backward
/// steps (`bwd_nodes`).
///
/// Unsaved forward intermediates expire at their forward `last_use` step so their buffer slots
/// are reused by later forward ops and backward gradient buffers.
pub fn plan_joint_memory(
    fwd_graph: &IrGraph,
    saved_ids: &[ValueId],
    bwd_nodes: usize,
) -> MemoryPlanStats {
    let fwd_n = fwd_graph.nodes.len();
    let total_steps = fwd_n.saturating_add(bwd_nodes);

    let mut last_use = vec![0usize; fwd_n];
    for node in &fwd_graph.nodes {
        last_use[node.id] = node.id;
    }
    for node in &fwd_graph.nodes {
        let step = node.id;
        node.for_each_operand(|dep| {
            if dep < fwd_n && step > last_use[dep] {
                last_use[dep] = step;
            }
        });
    }

    let bwd_end = if bwd_nodes > 0 {
        total_steps - 1
    } else {
        fwd_n
    };
    for &saved_id in saved_ids {
        if saved_id < fwd_n && bwd_end > last_use[saved_id] {
            last_use[saved_id] = bwd_end;
        }
    }
    for &out_id in fwd_graph.outputs() {
        if out_id < fwd_n {
            last_use[out_id] = total_steps;
        }
    }

    let mut joint_intervals = Vec::with_capacity(fwd_n + bwd_nodes);
    let mut non_input_nodes = Vec::new();
    for node in &fwd_graph.nodes {
        if node.is_input() {
            continue;
        }
        non_input_nodes.push(node);
        joint_intervals.push(JointInterval {
            birth_idx: node.id,
            last_use_idx: last_use[node.id],
            shape: node.shape.clone(),
            dtype: node.dtype,
        });
    }

    // Model backward gradient allocations in reverse topological order reusing freed forward slots.
    if bwd_nodes > 0 && !non_input_nodes.is_empty() {
        for j in 0..bwd_nodes {
            let src_idx = non_input_nodes
                .len()
                .saturating_sub(1 + (j % non_input_nodes.len()));
            let src = non_input_nodes[src_idx];
            let birth = fwd_n + j;
            let end = if j + 1 < bwd_nodes {
                birth + 1
            } else {
                total_steps
            };
            joint_intervals.push(JointInterval {
                birth_idx: birth,
                last_use_idx: end,
                shape: src.shape.clone(),
                dtype: src.dtype,
            });
        }
    }

    plan_joint_intervals(&joint_intervals)
}

/// Linear-scan slot allocator over an arbitrary list of joint forward+backward tensor intervals.
pub(crate) fn plan_joint_intervals(intervals: &[JointInterval]) -> MemoryPlanStats {
    let mut sorted: Vec<&JointInterval> = intervals.iter().collect();
    sorted.sort_by_key(|iv| (iv.birth_idx, iv.last_use_idx));

    let mut slots: Vec<SlotMeta> = Vec::new();
    let mut unplanned_bytes = 0usize;

    for iv in &sorted {
        let byte_size = iv.byte_size();
        unplanned_bytes = unplanned_bytes.saturating_add(byte_size);
        let _ = assign_slot(
            &mut slots,
            iv.birth_idx,
            iv.last_use_idx,
            &iv.shape,
            iv.dtype,
            byte_size,
        );
    }

    let planned_peak_bytes: usize = slots.iter().map(|s| s.byte_size).sum();
    let bytes_saved_pct = if unplanned_bytes > 0 {
        let saved = unplanned_bytes.saturating_sub(planned_peak_bytes);
        (saved as f64 / unplanned_bytes as f64) * 100.0
    } else {
        0.0
    };

    MemoryPlanStats {
        num_ssa_intermediates: sorted.len(),
        num_allocated_slots: slots.len(),
        unplanned_bytes,
        planned_peak_bytes,
        bytes_saved_pct,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{GraphBuilder, IrPadMode};

    #[test]
    fn liveness_tracks_exact_lifetimes_and_reuses_slots_for_cnn_pipeline() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 3, 8, 8]), DType::F32);
        let w = gb.input(Shape::new(&[4, 3, 3, 3]), DType::F32);
        let b = gb.input(Shape::new(&[4]), DType::F32);
        let bn_w = gb.input(Shape::new(&[4]), DType::F32);
        let bn_b = gb.input(Shape::new(&[4]), DType::F32);
        let target = gb.input(Shape::new(&[2, 4, 4, 4]), DType::F32);

        let conv = gb.conv2d(x, w, Some(b), [1, 1], [1, 1], [1, 1], 1).unwrap();
        let bn = gb
            .batch_norm2d(conv, Some(bn_w), Some(bn_b), None, None, true, 0.1, 1e-5)
            .unwrap();
        let act = gb.leaky_relu(bn, 0.1).unwrap();
        let pool = gb.max_pool2d(act, [2, 2], [2, 2], [0, 0]).unwrap();
        let clamped = gb.clamp(pool, Some(-1.0), Some(1.0)).unwrap();
        let loss = gb.mse_loss(clamped, target).unwrap();
        let graph = gb.finish(loss).unwrap();

        let plan = plan_memory(&graph);
        assert_eq!(plan.stats.num_ssa_intermediates, 6);
        assert!(
            plan.stats.num_allocated_slots < plan.stats.num_ssa_intermediates,
            "expected slot reuse across sequential CNN intermediates: {:?}",
            plan.stats
        );
        assert!(
            plan.stats.planned_peak_bytes < plan.stats.unplanned_bytes,
            "expected peak memory reduction: {:?}",
            plan.stats
        );

        // `conv` is consumed only by `bn`, so it is released immediately after `bn`
        // and `act` (same [2, 4, 8, 8] F32 shape) reuses `conv`'s exact slot.
        assert!(plan.release_after_step[bn].contains(&conv));
        assert!(plan.release_after_step[act].contains(&bn));
        assert!(plan.release_after_step[pool].contains(&act));
        assert!(plan.release_after_step[clamped].contains(&pool));
        assert!(plan.release_after_step[loss].contains(&clamped));
        assert_eq!(plan.value_to_slot[conv], plan.value_to_slot[act]);

        let joint = plan_joint_memory(&graph, &[conv, bn, act], 6);
        assert!(joint.planned_peak_bytes <= joint.unplanned_bytes);
    }

    #[test]
    fn liveness_tracks_pad_where_index_select_softplus_lifetimes() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[2, 4, 4]), DType::F32);
        let alt = gb.input(Shape::new(&[2, 4, 6]), DType::F32);
        let cond = gb.input(Shape::new(&[2, 4, 6]), DType::Bool);
        let idx = gb.input(Shape::new(&[3]), DType::I32);

        let padded = gb.pad(x, vec![1, 1], IrPadMode::Reflect, 0.0).unwrap();
        let selected = gb.where_cond(cond, padded, alt).unwrap();
        let indexed = gb.index_select(selected, 1, idx).unwrap();
        let sp = gb.softplus(indexed, 1.0, 20.0).unwrap();
        let graph = gb.finish(sp).unwrap();

        let plan = plan_memory(&graph);
        assert_eq!(plan.stats.num_ssa_intermediates, 4);
        assert!(plan.release_after_step[selected].contains(&padded));
        assert!(plan.release_after_step[indexed].contains(&selected));
        assert!(plan.release_after_step[sp].contains(&indexed));
        assert!(plan.stats.planned_peak_bytes < plan.stats.unplanned_bytes);
    }

    #[test]
    fn liveness_tracks_wave14_transformer_and_spatial_lifetimes() {
        let mut gb = GraphBuilder::new();
        let x = gb.input(Shape::new(&[1, 2, 4, 4]), DType::F32);
        let cos = gb.input(Shape::new(&[4, 2]), DType::F32);
        let sin = gb.input(Shape::new(&[4, 2]), DType::F32);
        let w_ct = gb.input(Shape::new(&[2, 2, 3, 3]), DType::F32);
        let lm_w = gb.input(Shape::new(&[8, 16]), DType::F32);
        let targets = gb.input(Shape::new(&[2]), DType::I32);

        let r = gb.rope(x, cos, sin).unwrap();
        let attn = gb.flex_attention(r, r, r, 1, 0.0, 0, false).unwrap();
        let up = gb
            .conv_transpose2d(attn, w_ct, None, [1, 1], [1, 1], [0, 0], [1, 1], 1)
            .unwrap();
        let norm = gb.instance_norm(up, None, None, 1e-5).unwrap();
        let flat = gb.reshape(norm, vec![2, 16]).unwrap();
        let loss = gb
            .linear_cross_entropy(flat, lm_w, None, targets, None, 0.0)
            .unwrap();
        let graph = gb.finish(loss).unwrap();

        let plan = plan_memory(&graph);
        assert_eq!(plan.stats.num_ssa_intermediates, 6);
        assert!(plan.release_after_step[attn].contains(&r));
        assert!(plan.release_after_step[up].contains(&attn));
        assert!(plan.release_after_step[norm].contains(&up));
        assert!(plan.release_after_step[flat].contains(&norm));
        assert!(plan.release_after_step[loss].contains(&flat));
        assert!(plan.stats.num_allocated_slots < plan.stats.num_ssa_intermediates);
        assert!(plan.stats.planned_peak_bytes < plan.stats.unplanned_bytes);
    }
}
