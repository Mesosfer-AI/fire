//! Persistent CPU GEMM jobs own bounded panels so borrowed tensor storage stays on the caller.

use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;

use super::{compute_tiled_block, gemm_config, GemmOperand, BM};

const MAX_PANEL_ELEMENTS: usize = 128 * 1024;

#[derive(Default)]
struct Scratch {
    lhs: Vec<f32>,
    output: Vec<f32>,
}

struct Job {
    scratch: Scratch,
    rhs: Arc<Vec<f32>>,
    rows: usize,
    columns: usize,
    inner: usize,
    rhs_transposed: bool,
}

impl Job {
    fn run(self) -> Scratch {
        let Self {
            mut scratch,
            rhs,
            rows,
            columns,
            inner,
            rhs_transposed,
        } = self;
        scratch.output.clear();
        scratch.output.reserve_exact(rows * columns);
        scratch.output.resize(rows * columns, 0.0);
        let (rhs_row, rhs_col) = if rhs_transposed {
            (1, inner)
        } else {
            (columns, 1)
        };
        compute_tiled_block(
            &scratch.lhs,
            0,
            inner,
            1,
            &rhs,
            0,
            rhs_row,
            rhs_col,
            &mut scratch.output,
            0,
            rows,
            columns,
            inner,
        );
        scratch
    }
}

struct Slot {
    submit: Sender<Job>,
    completed: Receiver<Scratch>,
    scratch: Scratch,
}

struct Workers {
    slots: Vec<Slot>,
}

impl Workers {
    fn new(count: usize) -> Option<Self> {
        let mut slots = Vec::with_capacity(count);
        for index in 0..count {
            let (submit, jobs) = mpsc::channel::<Job>();
            let (done, completed) = mpsc::channel();
            thread::Builder::new()
                .name(format!("fire-gemm-{index}"))
                .spawn(move || {
                    while let Ok(job) = jobs.recv() {
                        if done.send(job.run()).is_err() {
                            break;
                        }
                    }
                })
                .ok()?;
            slots.push(Slot {
                submit,
                completed,
                scratch: Scratch::default(),
            });
        }
        Some(Self { slots })
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        a: GemmOperand<'_>,
        b: GemmOperand<'_>,
        output: &mut [f32],
        batches: usize,
        m: usize,
        n: usize,
        k: usize,
        active: usize,
    ) {
        let rows_per_tile = m.div_ceil(active).min(BM).min(MAX_PANEL_ELEMENTS / k);
        let columns_per_tile = n.min(MAX_PANEL_ELEMENTS / k.max(rows_per_tile));
        let tiles_per_batch = m.div_ceil(rows_per_tile);
        let tile_count = batches * tiles_per_batch;
        let rhs_transposed =
            a.layout.col_stride == 1 && b.layout.col_stride != 1 && b.layout.row_stride == 1;
        let mut rhs = Arc::new(Vec::new());
        let mut output_offsets = Vec::with_capacity(active);

        for column in (0..n).step_by(columns_per_tile) {
            let columns = columns_per_tile.min(n - column);
            let mut packed_rhs_base = None;
            for first in (0..tile_count).step_by(active) {
                let count = active.min(tile_count - first);
                for (index, slot) in self.slots[..count].iter_mut().enumerate() {
                    let tile = first + index;
                    let batch = tile / tiles_per_batch;
                    let row = (tile % tiles_per_batch) * rows_per_tile;
                    let rows = rows_per_tile.min(m - row);
                    let a_base = a.batch_base(batch) + row * a.layout.row_stride;
                    pack_panel(
                        &mut slot.scratch.lhs,
                        a.values,
                        a_base,
                        rows,
                        k,
                        a.layout.row_stride,
                        a.layout.col_stride,
                    );
                    let b_base = b.batch_base(batch) + column * b.layout.col_stride;
                    if packed_rhs_base != Some(b_base) {
                        if Arc::get_mut(&mut rhs).is_none() {
                            rhs = Arc::new(Vec::new());
                        }
                        let panel = Arc::get_mut(&mut rhs).expect("unique packed RHS");
                        let (panel_rows, panel_columns, row_stride, col_stride) = if rhs_transposed
                        {
                            (columns, k, b.layout.col_stride, b.layout.row_stride)
                        } else {
                            (k, columns, b.layout.row_stride, b.layout.col_stride)
                        };
                        pack_panel(
                            panel,
                            b.values,
                            b_base,
                            panel_rows,
                            panel_columns,
                            row_stride,
                            col_stride,
                        );
                        packed_rhs_base = Some(b_base);
                    }
                    slot.submit
                        .send(Job {
                            scratch: std::mem::take(&mut slot.scratch),
                            rhs: Arc::clone(&rhs),
                            rows,
                            columns,
                            inner: k,
                            rhs_transposed,
                        })
                        .expect("CPU GEMM worker stopped");
                    output_offsets.push((batch * m + row) * n + column);
                }
                for (slot, offset) in self.slots.iter_mut().zip(output_offsets.drain(..)) {
                    slot.scratch = slot
                        .completed
                        .recv()
                        .expect("CPU GEMM worker stopped before completing its tile");
                    for (row, values) in slot.scratch.output.chunks_exact(columns).enumerate() {
                        let start = offset + row * n;
                        output[start..start + columns].copy_from_slice(values);
                    }
                }
            }
        }
    }
}

fn pack_panel(
    packed: &mut Vec<f32>,
    values: &[f32],
    base: usize,
    rows: usize,
    columns: usize,
    row_stride: usize,
    col_stride: usize,
) {
    packed.clear();
    packed.reserve_exact(rows * columns);
    for row in 0..rows {
        let start = base + row * row_stride;
        if col_stride == 1 {
            packed.extend_from_slice(&values[start..start + columns]);
        } else {
            packed.extend((0..columns).map(|column| values[start + column * col_stride]));
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn try_gemm(
    a: GemmOperand<'_>,
    b: GemmOperand<'_>,
    output: &mut [f32],
    batches: usize,
    m: usize,
    n: usize,
    k: usize,
    active: usize,
) -> bool {
    if k > MAX_PANEL_ELEMENTS {
        return false;
    }
    static WORKERS: OnceLock<Option<(u32, Mutex<Workers>)>> = OnceLock::new();
    let Some((process_id, pool)) = WORKERS.get_or_init(|| {
        Workers::new(gemm_config().threads).map(|workers| (std::process::id(), Mutex::new(workers)))
    }) else {
        return false;
    };
    if *process_id != std::process::id() {
        // A forked child cannot send jobs to the original process's worker threads.
        return false;
    }
    // Bound aggregate packing space across callers and keep each slot's buffers on reuse.
    pool.lock()
        .expect("CPU GEMM pool lock poisoned")
        .run(a, b, output, batches, m, n, k, active);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::matmul::{gemm_row_range, MatrixLayout};
    use fire_types::{Shape, Strides};

    #[test]
    fn reuses_workers_for_strided_rank2_and_broadcast_nd_panels() {
        let mut pool = Workers::new(3).expect("create test GEMM pool");
        let (m, n, k) = (11, 263, 513);
        let lhs: Vec<f32> = (0..2 * m * k + 1)
            .map(|index| (index % 31) as f32 * 0.01 - 0.14)
            .collect();
        let rhs: Vec<f32> = (0..3 * k * n + 2)
            .map(|index| (index % 19) as f32 * 0.05 - 0.48)
            .collect();
        let lhs_layout = MatrixLayout {
            offset: 1,
            batch_stride: 0,
            row_stride: k,
            col_stride: 1,
        };
        let rhs_layout = MatrixLayout {
            offset: 2,
            batch_stride: 0,
            row_stride: 1,
            col_stride: k,
        };
        let shape = Shape::new(&[2, 3]);
        let lhs_batch = Strides::new(&[m * k, 0]);
        let rhs_batch = Strides::new(&[0, n * k]);
        let lhs_strided_layout = MatrixLayout {
            row_stride: 1,
            col_stride: m,
            ..lhs_layout
        };
        let rhs_dense_layout = MatrixLayout {
            row_stride: n,
            col_stride: 1,
            ..rhs_layout
        };
        for (batches, a, b) in [
            (
                1,
                GemmOperand::regular(&lhs, lhs_layout),
                GemmOperand::regular(&rhs, rhs_layout),
            ),
            (
                6,
                GemmOperand {
                    values: &lhs,
                    layout: lhs_strided_layout,
                    batch: Some((&shape, &lhs_batch)),
                },
                GemmOperand {
                    values: &rhs,
                    layout: rhs_dense_layout,
                    batch: Some((&shape, &rhs_batch)),
                },
            ),
        ] {
            let mut expected = vec![0.0; batches * m * n];
            let mut actual = vec![0.0; expected.len()];
            gemm_row_range(a, b, &mut expected, 0, batches * m, m, n, k);
            pool.run(a, b, &mut actual, batches, m, n, k, 3);
            assert_eq!(actual, expected);
        }
    }
}
