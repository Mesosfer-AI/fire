//! Linear-scan static liveness analysis and buffer slot memory planner.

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

/// Runs linear-scan liveness analysis on `graph` and assigns non-overlapping intermediates
/// to reusable buffer slots matching their byte size class.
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

    if graph.output < n {
        // Keep the graph output alive past the final step so the caller receives it.
        last_use[graph.output] = n;
    }

    let mut release_after_step = vec![Vec::new(); n];
    let mut value_to_slot = vec![None; n];
    let mut slot_sizes: Vec<usize> = Vec::new();
    // Tracks the `last_use_idx` of the most recent value occupying each buffer slot.
    let mut slot_free_after: Vec<usize> = Vec::new();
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

        // Select the tightest non-overlapping free slot whose size class fits `byte_size`
        // without exceeding 2x waste. A slot used through `free_after` is free at `birth`
        // strictly when `free_after < birth` (step `birth` reads inputs while writing output).
        let mut chosen_slot: Option<BufferSlotId> = None;
        let mut chosen_size = usize::MAX;
        let max_acceptable = byte_size.saturating_mul(2);

        for (slot_id, (&slot_bytes, &free_after)) in
            slot_sizes.iter().zip(slot_free_after.iter()).enumerate()
        {
            if free_after < birth
                && slot_bytes >= byte_size
                && slot_bytes <= max_acceptable
                && slot_bytes < chosen_size
            {
                chosen_slot = Some(slot_id);
                chosen_size = slot_bytes;
            }
        }

        let slot = match chosen_slot {
            Some(slot_id) => {
                slot_free_after[slot_id] = end;
                slot_id
            }
            None => {
                let slot_id = slot_sizes.len();
                slot_sizes.push(byte_size);
                slot_free_after.push(end);
                slot_id
            }
        };

        value_to_slot[birth] = Some(slot);
        intervals.push(ValueLiveness {
            value_id: birth,
            birth_idx: birth,
            last_use_idx: end,
            byte_size,
            slot,
        });

        if birth != graph.output && end < n {
            release_after_step[end].push(birth);
        }
    }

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
