//! Single-thread default-stream plan for repeated training steps.
//! An outstanding view keeps its slot (and the whole arena) alive.
use super::*;
use std::cell::RefCell;

pub(super) struct Slot {
    pub(super) arena: Option<Arc<CudaBuffer>>,
    offset: usize,
    capacity: usize,
}

#[derive(Default)]
struct Plan {
    slots: Vec<Arc<Slot>>,
    requests: Vec<(usize, usize)>,
    bytes: usize,
    cursor: usize,
    replay: bool,
    running: bool,
    hits: usize,
    misses: usize,
    steps: usize,
}

thread_local! {
    static PLAN: RefCell<Option<(Arc<CudaSlabPool>, Plan)>> = const { RefCell::new(None) };
}

impl Plan {
    fn record(&mut self, bytes: usize) -> FireResult<Arc<Slot>> {
        let capacity = bytes
            .checked_next_multiple_of(256)
            .ok_or_else(|| FireError::InvalidArgument("plan alignment overflow".into()))?;
        let existing = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.capacity >= capacity && Arc::strong_count(s) == 1)
            .min_by_key(|(_, s)| s.capacity)
            .map(|(i, _)| i);
        let index = if let Some(i) = existing {
            i
        } else {
            let offset = self.bytes;
            self.bytes = offset
                .checked_add(capacity)
                .ok_or_else(|| FireError::InvalidArgument("plan size overflow".into()))?;
            self.slots.push(Arc::new(Slot {
                arena: None,
                offset,
                capacity,
            }));
            self.slots.len() - 1
        };
        self.requests.push((bytes, index));
        Ok(self.slots[index].clone())
    }

    fn next(&mut self, bytes: usize) -> Option<Arc<Slot>> {
        let request = self.requests.get(self.cursor).copied();
        self.cursor += 1;
        if let Some((expected, i)) = request {
            let slot = &self.slots[i];
            if expected == bytes && Arc::strong_count(slot) == 1 {
                self.hits += 1;
                return Some(slot.clone());
            }
        }
        self.misses += 1;
        None
    }
}

pub(super) fn poll(pool: &Arc<CudaSlabPool>, bytes: usize) -> FireResult<Option<Arc<Slot>>> {
    PLAN.with(|state| {
        let mut state = state.borrow_mut();
        let Some((owner, plan)) = state.as_mut() else {
            return Ok(None);
        };
        if !plan.running || !Arc::ptr_eq(owner, pool) {
            return Ok(None);
        }
        let stream = crate::cuda::async_rt::current_cuda_stream(pool.ordinal());
        if !stream.is_default() || stream.is_capturing() {
            return Err(FireError::InvalidArgument(
                "static plan requires the CUDA default stream".into(),
            ));
        }
        if plan.replay {
            Ok(plan.next(bytes))
        } else {
            plan.record(bytes).map(Some)
        }
    })
}

impl Slot {
    pub(super) fn view(self: &Arc<Self>, bytes: usize) -> Option<CudaBuffer> {
        let arena = self.arena.as_ref()?;
        Some(CudaBuffer {
            ordinal: arena.ordinal,
            byte_len: bytes,
            ptr: arena.ptr + self.offset as u64,
            capacity: self.capacity,
            pool: arena.pool.clone(),
            slot: Some(self.clone()),
            capture_pool: None,
        })
    }
}

#[cfg(test)]
pub(crate) fn begin_capture_for_pool(pool: Arc<CudaSlabPool>) {
    PLAN.with(|state| {
        state.replace(Some((
            pool,
            Plan {
                running: true,
                ..Plan::default()
            },
        )))
    });
}

/// Commands: 0 release, 1 capture, 2 freeze, 3 begin replay, 4 pause, 5 stats.
/// The owning thread must finish its backward pass before freezing the plan.
pub fn training_plan(command: i32) -> FireResult<[usize; 6]> {
    if command == 0 {
        PLAN.with(|state| state.take());
        return Ok([0; 6]);
    }
    if command == 1 {
        let ctx = super::super::cuda_context_for_ordinal(0)?;
        PLAN.with(|state| {
            state.replace(Some((
                ctx.pool.clone(),
                Plan {
                    running: true,
                    ..Plan::default()
                },
            )))
        });
        return Ok([0; 6]);
    }
    PLAN.with(|state| {
        let mut state = state.borrow_mut();
        let Some((pool, p)) = state.as_mut() else {
            return Err(FireError::InvalidArgument("no CUDA training plan".into()));
        };
        match command {
            2 if !p.replay && p.bytes > 0 => {
                p.running = false;
                pool.empty_cache();
                // Allocate outside the capture hook. Physical storage is tracked
                // once, even while many disjoint logical views are checked out.
                let (ptr, capacity, hit, capture_pool) = pool.checkout_ptr(p.bytes)?;
                pool.tracker.record_alloc(p.bytes, hit);
                let arena = Arc::new(CudaBuffer {
                    ordinal: pool.ordinal(),
                    byte_len: p.bytes,
                    ptr,
                    capacity,
                    pool: pool.clone(),
                    slot: None,
                    capture_pool,
                });
                for slot in &mut p.slots {
                    *slot = Arc::new(Slot {
                        arena: Some(arena.clone()),
                        offset: slot.offset,
                        capacity: slot.capacity,
                    });
                }
                p.replay = true;
            }
            3 if p.replay && !p.running => {
                p.cursor = 0;
                p.running = true;
            }
            4 if p.replay && p.running => {
                p.running = false;
                p.steps += 1;
            }
            5 => {}
            _ => {
                return Err(FireError::InvalidArgument(
                    "invalid CUDA plan transition".into(),
                ))
            }
        }
        Ok([
            p.bytes,
            p.slots.len(),
            p.requests.len(),
            p.hits,
            p.misses,
            p.steps,
        ])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn held_view_retains_arena_and_never_recycles_an_interior_pointer() {
        let handle = CudaRuntimeHandle::new(
            0,
            super::super::mock_vram::mock_driver(),
            0xCAFEusize as CuContext,
            0xF00Dusize as CuStream,
        );
        let pool = CudaSlabPool::configured(handle, 0, true);
        let arena = Arc::new(pool.alloc_uninit(1024).unwrap());
        let base = arena.device_ptr();
        let slot = Arc::new(Slot {
            arena: Some(arena),
            offset: 256,
            capacity: 512,
        });
        let view = slot.view(400).unwrap();
        assert_eq!(view.device_ptr(), base + 256);
        drop(slot);
        assert!(super::super::mock_vram::is_live_ptr(base));
        assert_eq!(pool.stats().active_bytes, 1024);
        drop(view);
        assert!(!super::super::mock_vram::is_live_ptr(base));
        assert_eq!(pool.stats().active_bytes, 0);
    }

    #[test]
    fn reuses_only_dead_slots_and_checks_replay_sizes() {
        let mut p = Plan::default();
        let a = p.record(257).unwrap();
        let b = p.record(32).unwrap();
        assert_eq!(b.offset, 512);
        drop(a);
        let c = p.record(128).unwrap();
        assert_eq!(c.offset, 0);
        drop((b, c));
        assert_eq!(p.bytes, 768);
        let live = p.next(257).unwrap();
        assert!(p.next(33).is_none());
        assert!(p.next(128).is_none());
        drop(live);
        p.cursor = 2;
        assert_eq!(p.next(128).unwrap().offset, 0);
        assert!(p.next(256).is_none());
        assert!(p.record(usize::MAX).is_err());
    }
}
