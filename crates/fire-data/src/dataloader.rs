//! Synchronous and multi-threaded bounded-prefetch `DataLoader` preserving exact batch ordering.

use std::collections::{BTreeMap, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use fire_tensor::Tensor;
use fire_types::{Device, FireError, FireResult};

use crate::dataset::Dataset;
use crate::sampler::{BatchSampler, RandomSampler, SequentialSampler};

type BatchMessage = (usize, FireResult<Vec<Tensor>>);
type SharedTaskQueue = Arc<(Mutex<TaskQueue>, Condvar)>;

/// Configuration for [`DataLoader`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DataLoaderConfig {
    /// Number of samples stacked into each mini-batch (must be >= 1).
    pub batch_size: usize,
    /// If `true`, reshuffles sample indices deterministically at each epoch.
    pub shuffle: bool,
    /// If `true`, drops the trailing batch when fewer than `batch_size` samples remain.
    pub drop_last: bool,
    /// Number of background prefetch worker threads (`0` runs synchronously on the caller thread).
    pub num_workers: usize,
    /// Maximum prefetched batches per worker (`sync_channel` bound is `prefetch_factor * num_workers`).
    pub prefetch_factor: usize,
    /// Base deterministic PRNG seed used when `shuffle == true`.
    pub seed: u64,
    /// Target [`Device`] onto which collated batch tensors are placed.
    pub device: Device,
}

impl Default for DataLoaderConfig {
    fn default() -> Self {
        Self {
            batch_size: 1,
            shuffle: false,
            drop_last: false,
            num_workers: 0,
            prefetch_factor: 2,
            seed: 0,
            device: Device::Cpu,
        }
    }
}

/// Mini-batch loader with optional bounded multi-threaded prefetching and deterministic ordering.
pub struct DataLoader<D: Dataset<Item = Vec<Tensor>> + 'static> {
    dataset: Arc<D>,
    config: DataLoaderConfig,
    epoch: u64,
}

impl<D: Dataset<Item = Vec<Tensor>> + 'static> DataLoader<D> {
    /// Constructs a new `DataLoader`, validating that `batch_size >= 1` and `prefetch_factor >= 1`.
    pub fn new(dataset: Arc<D>, config: DataLoaderConfig) -> FireResult<Self> {
        if config.batch_size == 0 {
            return Err(FireError::InvalidArgument(
                "DataLoader: batch_size must be >= 1".into(),
            ));
        }
        if config.prefetch_factor == 0 {
            return Err(FireError::InvalidArgument(
                "DataLoader: prefetch_factor must be >= 1".into(),
            ));
        }
        Ok(Self {
            dataset,
            config,
            epoch: 0,
        })
    }

    /// Returns the number of mini-batches yielded per epoch.
    #[inline]
    pub fn len(&self) -> usize {
        let n = self.dataset.len();
        if self.config.drop_last {
            n / self.config.batch_size
        } else {
            n.div_ceil(self.config.batch_size)
        }
    }

    /// Returns `true` if this loader yields zero mini-batches per epoch.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the loader configuration.
    #[inline]
    pub fn config(&self) -> &DataLoaderConfig {
        &self.config
    }

    /// Returns a reference to the wrapped shared dataset.
    #[inline]
    pub fn dataset(&self) -> &Arc<D> {
        &self.dataset
    }

    /// Starts a new epoch iterator over collated mini-batches.
    ///
    /// When `num_workers == 0`, batches are loaded and stacked synchronously on the caller thread.
    /// When `num_workers >= 1`, bounded worker threads prefetch up to `prefetch_factor * num_workers`
    /// batches in parallel while reassembling them in exact batch-index order.
    pub fn iter_epoch(&mut self) -> DataLoaderIter {
        let batches = self.build_epoch_batches();
        let total_batches = batches.len();

        if self.config.num_workers == 0 || total_batches == 0 {
            return DataLoaderIter {
                state: DataLoaderIterState::Sync {
                    dataset: Arc::clone(&self.dataset) as Arc<dyn Dataset<Item = Vec<Tensor>>>,
                    batches,
                    cursor: 0,
                    device: self.config.device,
                },
            };
        }

        let capacity = self
            .config
            .prefetch_factor
            .saturating_mul(self.config.num_workers)
            .max(1);
        let active_workers = self.config.num_workers.min(total_batches);
        let initial_count = capacity.min(total_batches);

        let mut indexed = batches.into_iter().enumerate();
        let mut initial_pending = VecDeque::with_capacity(initial_count);
        for task in indexed.by_ref().take(initial_count) {
            initial_pending.push_back(task);
        }
        let mut remaining_batches: VecDeque<(usize, Vec<usize>)> = indexed.collect();
        let closed = remaining_batches.is_empty();

        let queue: SharedTaskQueue = Arc::new((
            Mutex::new(TaskQueue {
                pending: initial_pending,
                closed,
            }),
            Condvar::new(),
        ));
        let cancelled = Arc::new(AtomicBool::new(false));
        let (tx, rx) = mpsc::sync_channel::<BatchMessage>(capacity);

        let mut workers = Vec::with_capacity(active_workers);
        for worker_id in 0..active_workers {
            let worker_dataset = Arc::clone(&self.dataset);
            let worker_queue = Arc::clone(&queue);
            let worker_cancelled = Arc::clone(&cancelled);
            let worker_tx = tx.clone();
            let device = self.config.device;

            let spawned = thread::Builder::new()
                .name(format!("fire-data-worker-{worker_id}"))
                .spawn(move || {
                    worker_loop(
                        worker_dataset,
                        worker_queue,
                        worker_cancelled,
                        worker_tx,
                        device,
                    );
                });
            if let Ok(handle) = spawned {
                workers.push(handle);
            }
        }
        drop(tx);

        // Fall back gracefully to synchronous iteration if the OS refuses to spawn any thread.
        if workers.is_empty() {
            let mut recovered = {
                let (lock, _) = queue.as_ref();
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                std::mem::take(&mut guard.pending)
            };
            recovered.append(&mut remaining_batches);
            let sync_batches: Vec<Vec<usize>> = recovered.into_iter().map(|(_, b)| b).collect();
            return DataLoaderIter {
                state: DataLoaderIterState::Sync {
                    dataset: Arc::clone(&self.dataset) as Arc<dyn Dataset<Item = Vec<Tensor>>>,
                    batches: sync_batches,
                    cursor: 0,
                    device: self.config.device,
                },
            };
        }

        DataLoaderIter {
            state: DataLoaderIterState::Parallel {
                remaining_batches,
                total_batches,
                expected_idx: 0,
                reorder_buf: BTreeMap::new(),
                receiver: Some(rx),
                queue,
                cancelled,
                workers,
            },
        }
    }

    fn build_epoch_batches(&mut self) -> Vec<Vec<usize>> {
        let len = self.dataset.len();
        if self.config.shuffle {
            let epoch_seed = self.config.seed.wrapping_add(self.epoch);
            self.epoch = self.epoch.wrapping_add(1);
            BatchSampler::new(
                RandomSampler::new(len, epoch_seed),
                self.config.batch_size,
                self.config.drop_last,
            )
            .map(|mut bs| bs.batches())
            .unwrap_or_default()
        } else {
            BatchSampler::new(
                SequentialSampler::new(len),
                self.config.batch_size,
                self.config.drop_last,
            )
            .map(|mut bs| bs.batches())
            .unwrap_or_default()
        }
    }
}

struct TaskQueue {
    pending: VecDeque<(usize, Vec<usize>)>,
    closed: bool,
}

fn worker_loop<D: Dataset<Item = Vec<Tensor>>>(
    dataset: Arc<D>,
    queue: SharedTaskQueue,
    cancelled: Arc<AtomicBool>,
    tx: mpsc::SyncSender<BatchMessage>,
    device: Device,
) {
    loop {
        let task = {
            let (lock, cvar) = queue.as_ref();
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if cancelled.load(Ordering::Acquire) {
                    return;
                }
                if let Some(task) = guard.pending.pop_front() {
                    break Some(task);
                }
                if guard.closed {
                    break None;
                }
                guard = cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        };

        let Some((batch_idx, indices)) = task else {
            break;
        };

        let result = match catch_unwind(AssertUnwindSafe(|| {
            collate_batch(dataset.as_ref(), &indices, device)
        })) {
            Ok(res) => res,
            Err(_) => Err(FireError::BackendError(format!(
                "DataLoader worker panicked while loading batch {batch_idx}"
            ))),
        };

        if cancelled.load(Ordering::Acquire) {
            break;
        }
        if tx.send((batch_idx, result)).is_err() {
            break;
        }
    }
}

fn collate_batch<D: Dataset<Item = Vec<Tensor>> + ?Sized>(
    dataset: &D,
    indices: &[usize],
    device: Device,
) -> FireResult<Vec<Tensor>> {
    if indices.is_empty() {
        return Err(FireError::InvalidArgument(
            "DataLoader collate: cannot collate an empty batch".into(),
        ));
    }

    let mut samples = Vec::with_capacity(indices.len());
    for &idx in indices {
        samples.push(dataset.get(idx)?);
    }

    let num_fields = samples[0].len();
    for (sample_pos, sample) in samples.iter().enumerate().skip(1) {
        if sample.len() != num_fields {
            return Err(FireError::ShapeMismatch(format!(
                "DataLoader collate: sample {sample_pos} has {} tensors, expected {num_fields}",
                sample.len()
            )));
        }
    }

    let mut collated = Vec::with_capacity(num_fields);
    for field_idx in 0..num_fields {
        let field_samples: Vec<&Tensor> = samples.iter().map(|s| &s[field_idx]).collect();
        let stacked = Tensor::stack(&field_samples, 0)?;
        let on_device = if stacked.device() != device {
            stacked.to_device(device)?
        } else {
            stacked
        };
        collated.push(on_device);
    }
    Ok(collated)
}

enum DataLoaderIterState {
    Sync {
        dataset: Arc<dyn Dataset<Item = Vec<Tensor>>>,
        batches: Vec<Vec<usize>>,
        cursor: usize,
        device: Device,
    },
    Parallel {
        remaining_batches: VecDeque<(usize, Vec<usize>)>,
        total_batches: usize,
        expected_idx: usize,
        reorder_buf: BTreeMap<usize, FireResult<Vec<Tensor>>>,
        receiver: Option<mpsc::Receiver<BatchMessage>>,
        queue: SharedTaskQueue,
        cancelled: Arc<AtomicBool>,
        workers: Vec<JoinHandle<()>>,
    },
}

/// Epoch iterator produced by [`DataLoader::iter_epoch`].
///
/// Automatically signals cancellation and joins all background prefetch threads on drop.
pub struct DataLoaderIter {
    state: DataLoaderIterState,
}

impl DataLoaderIter {
    /// Returns the number of batches remaining in this epoch.
    #[inline]
    pub fn remaining(&self) -> usize {
        match &self.state {
            DataLoaderIterState::Sync {
                batches, cursor, ..
            } => batches.len().saturating_sub(*cursor),
            DataLoaderIterState::Parallel {
                total_batches,
                expected_idx,
                ..
            } => total_batches.saturating_sub(*expected_idx),
        }
    }
}

impl Iterator for DataLoaderIter {
    type Item = FireResult<Vec<Tensor>>;

    fn next(&mut self) -> Option<Self::Item> {
        match &mut self.state {
            DataLoaderIterState::Sync {
                dataset,
                batches,
                cursor,
                device,
            } => {
                let indices = batches.get(*cursor)?;
                *cursor += 1;
                Some(collate_batch(dataset.as_ref(), indices, *device))
            }
            DataLoaderIterState::Parallel {
                remaining_batches,
                total_batches,
                expected_idx,
                reorder_buf,
                receiver,
                queue,
                ..
            } => {
                if *expected_idx >= *total_batches {
                    return None;
                }

                let batch_result = if let Some(ready) = reorder_buf.remove(expected_idx) {
                    ready
                } else {
                    let Some(rx) = receiver.as_ref() else {
                        *expected_idx = *total_batches;
                        return None;
                    };
                    loop {
                        match rx.recv() {
                            Ok((batch_idx, res)) => {
                                if batch_idx == *expected_idx {
                                    break res;
                                }
                                reorder_buf.insert(batch_idx, res);
                            }
                            Err(_) => {
                                *expected_idx = *total_batches;
                                return Some(Err(FireError::BackendError(
                                    "DataLoader worker channel closed unexpectedly".into(),
                                )));
                            }
                        }
                    }
                };

                *expected_idx += 1;

                // Maintain the bounded in-flight prefetch window (`<= prefetch_factor * num_workers`).
                if let Some(next_task) = remaining_batches.pop_front() {
                    let (lock, cvar) = queue.as_ref();
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    guard.pending.push_back(next_task);
                    if remaining_batches.is_empty() {
                        guard.closed = true;
                        cvar.notify_all();
                    } else {
                        cvar.notify_one();
                    }
                }

                Some(batch_result)
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.remaining();
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for DataLoaderIter {}

impl Drop for DataLoaderIter {
    fn drop(&mut self) {
        if let DataLoaderIterState::Parallel {
            receiver,
            queue,
            cancelled,
            workers,
            ..
        } = &mut self.state
        {
            cancelled.store(true, Ordering::Release);
            {
                let (lock, cvar) = queue.as_ref();
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                guard.closed = true;
                guard.pending.clear();
                cvar.notify_all();
            }
            // Drop the receiver before joining so any worker attempting to send exits immediately.
            drop(receiver.take());
            for handle in workers.drain(..) {
                let _ = handle.join();
            }
        }
    }
}
