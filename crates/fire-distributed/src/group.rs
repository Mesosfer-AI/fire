//! Process group abstractions, backend selection, reduction ops, and async collective handles.

use std::collections::HashMap;
use std::env;
use std::fmt;
use std::net::TcpListener;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread;

use fire_types::{FireError, FireResult};

use crate::inproc::InProcTransport;
use crate::tcp_ring::TcpTransport;

/// Distributed communication backend transport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistBackend {
    /// Zero-copy-like in-process multi-thread rendezvous fabric (`std::sync`).
    InProc,
    /// Real OS TCP socket rendezvous and ring/gather-broadcast collectives (`tcp` / `gloo`).
    Tcp,
}

impl DistBackend {
    /// Parses a backend name (`"inproc"`, `"tcp"`, `"gloo"` -> `Tcp`).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "inproc" => Ok(Self::InProc),
            "tcp" | "gloo" => Ok(Self::Tcp),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown distributed backend '{name}' (expected 'inproc', 'tcp', or 'gloo')"
            ))),
        }
    }

    /// Canonical lowercase backend identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InProc => "inproc",
            Self::Tcp => "tcp",
        }
    }
}

impl fmt::Display for DistBackend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DistBackend {
    type Err = FireError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

/// Elementwise reduction operator for distributed collectives (`all_reduce`, `reduce_scatter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DistReduceOp {
    Sum,
    Avg,
    Min,
    Max,
    Product,
}

impl DistReduceOp {
    /// Parses a reduction operator name (`"sum"`, `"avg"`, `"min"`, `"max"`, `"product"`).
    pub fn parse(name: &str) -> FireResult<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "sum" => Ok(Self::Sum),
            "avg" | "mean" => Ok(Self::Avg),
            "min" => Ok(Self::Min),
            "max" => Ok(Self::Max),
            "product" | "prod" => Ok(Self::Product),
            _ => Err(FireError::InvalidArgument(format!(
                "Unknown reduce op '{name}' (expected 'sum', 'avg', 'min', 'max', or 'product')"
            ))),
        }
    }

    /// Canonical lowercase operator identifier.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Avg => "avg",
            Self::Min => "min",
            Self::Max => "max",
            Self::Product => "product",
        }
    }

    #[inline]
    pub(crate) const fn to_wire_u8(self) -> u8 {
        match self {
            Self::Sum => 0,
            Self::Avg => 1,
            Self::Min => 2,
            Self::Max => 3,
            Self::Product => 4,
        }
    }

    pub(crate) fn from_wire_u8(code: u8) -> FireResult<Self> {
        match code {
            0 => Ok(Self::Sum),
            1 => Ok(Self::Avg),
            2 => Ok(Self::Min),
            3 => Ok(Self::Max),
            4 => Ok(Self::Product),
            _ => Err(FireError::InvalidArgument(format!(
                "Invalid wire DistReduceOp code {code}"
            ))),
        }
    }
}

impl fmt::Display for DistReduceOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for DistReduceOp {
    type Err = FireError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

enum WorkState {
    Pending(Option<thread::JoinHandle<FireResult<()>>>),
    Running,
    Done(FireResult<()>),
}

struct CompletionFlagGuard(Arc<AtomicBool>);

impl Drop for CompletionFlagGuard {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Asynchronous handle for a launched distributed collective operation.
///
/// Mirrors PyTorch `torch.distributed.Work`: call [`WorkHandle::wait`] to block until the
/// collective finishes and propagate any transport or validation error.
pub struct WorkHandle {
    state: Mutex<WorkState>,
    cv: Condvar,
    completed: Arc<AtomicBool>,
}

impl WorkHandle {
    /// Returns an already-completed handle for synchronous collectives.
    pub fn completed() -> Self {
        Self {
            state: Mutex::new(WorkState::Done(Ok(()))),
            cv: Condvar::new(),
            completed: Arc::new(AtomicBool::new(true)),
        }
    }

    /// Spawns a background worker executing `work` and returns its [`WorkHandle`].
    pub(crate) fn spawn<F>(work: F) -> Self
    where
        F: FnOnce() -> FireResult<()> + Send + 'static,
    {
        let completed = Arc::new(AtomicBool::new(false));
        let done_flag = Arc::clone(&completed);
        let jh = thread::spawn(move || {
            let _guard = CompletionFlagGuard(done_flag);
            work()
        });
        Self {
            state: Mutex::new(WorkState::Pending(Some(jh))),
            cv: Condvar::new(),
            completed,
        }
    }

    /// Blocks until the collective completes and returns its outcome.
    ///
    /// Calling `wait()` concurrently from multiple threads or repeatedly after completion is safe:
    /// no caller returns early while the worker is still running, and every caller observes the
    /// exact cached outcome (including errors and worker panics).
    pub fn wait(&self) -> FireResult<()> {
        let mut guard = self
            .state
            .lock()
            .map_err(|_| FireError::BackendError("WorkHandle mutex poisoned".into()))?;

        loop {
            match &mut *guard {
                WorkState::Done(res) => return res.clone(),
                WorkState::Pending(jh_opt) => {
                    let maybe_jh = jh_opt.take();
                    *guard = WorkState::Running;
                    drop(guard);

                    let outcome = match maybe_jh {
                        Some(jh) => match jh.join() {
                            Ok(res) => res,
                            Err(_) => Err(FireError::BackendError(
                                "Distributed async collective worker panicked".into(),
                            )),
                        },
                        None => Ok(()),
                    };

                    let mut guard = self
                        .state
                        .lock()
                        .map_err(|_| FireError::BackendError("WorkHandle mutex poisoned".into()))?;
                    *guard = WorkState::Done(outcome.clone());
                    self.completed.store(true, Ordering::Release);
                    self.cv.notify_all();
                    return outcome;
                }
                WorkState::Running => {
                    while matches!(*guard, WorkState::Running) {
                        guard = self.cv.wait(guard).map_err(|_| {
                            FireError::BackendError("WorkHandle condvar poisoned".into())
                        })?;
                    }
                }
            }
        }
    }

    /// Returns `true` if the underlying collective has finished running.
    #[inline]
    pub fn is_completed(&self) -> bool {
        self.completed.load(Ordering::Acquire)
    }
}

impl fmt::Debug for WorkHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WorkHandle")
            .field("completed", &self.is_completed())
            .finish()
    }
}

pub(crate) enum Transport {
    InProc(Arc<InProcTransport>),
    Tcp(Arc<TcpTransport>),
}

/// Distributed process group handle identifying a rank within a `world_size` collective fabric.
pub struct ProcessGroup {
    rank: usize,
    world_size: usize,
    backend: DistBackend,
    transport: Transport,
    next_seq: AtomicU64,
}

type InProcRendezvousEntry = (Arc<InProcTransport>, usize);
type InProcRendezvousMap = HashMap<(String, u16, usize), InProcRendezvousEntry>;

fn inproc_env_rendezvous() -> &'static Mutex<InProcRendezvousMap> {
    static MAP: OnceLock<Mutex<InProcRendezvousMap>> = OnceLock::new();
    MAP.get_or_init(|| Mutex::new(HashMap::new()))
}

impl ProcessGroup {
    /// Initializes an in-process rendezvous fabric and returns one `ProcessGroup` handle per rank
    /// `0..world_size`.
    pub fn init_inproc(world_size: usize) -> FireResult<Vec<Arc<Self>>> {
        if world_size == 0 {
            return Err(FireError::InvalidArgument(
                "ProcessGroup::init_inproc requires world_size >= 1".into(),
            ));
        }
        let transport = Arc::new(InProcTransport::new(world_size));
        let mut groups = Vec::with_capacity(world_size);
        for rank in 0..world_size {
            groups.push(Arc::new(Self {
                rank,
                world_size,
                backend: DistBackend::InProc,
                transport: Transport::InProc(Arc::clone(&transport)),
                next_seq: AtomicU64::new(0),
            }));
        }
        Ok(groups)
    }

    /// Initializes a single rank over real TCP sockets using `master_addr:master_port` for
    /// rank-0 rendezvous.
    pub fn init_tcp(
        rank: usize,
        world_size: usize,
        master_addr: &str,
        master_port: u16,
    ) -> FireResult<Arc<Self>> {
        if world_size == 0 {
            return Err(FireError::InvalidArgument(
                "ProcessGroup::init_tcp requires world_size >= 1".into(),
            ));
        }
        if rank >= world_size {
            return Err(FireError::OutOfBounds(format!(
                "ProcessGroup::init_tcp rank {rank} out of bounds for world_size {world_size}"
            )));
        }
        if master_addr.trim().is_empty() {
            return Err(FireError::InvalidArgument(
                "ProcessGroup::init_tcp requires a non-empty master_addr".into(),
            ));
        }
        if world_size > 1 && master_port == 0 {
            return Err(FireError::InvalidArgument(
                "ProcessGroup::init_tcp requires master_port > 0 when world_size > 1".into(),
            ));
        }
        let transport = TcpTransport::connect(rank, world_size, master_addr, master_port)?;
        Ok(Arc::new(Self {
            rank,
            world_size,
            backend: DistBackend::Tcp,
            transport: Transport::Tcp(Arc::new(transport)),
            next_seq: AtomicU64::new(0),
        }))
    }

    /// Binds an ephemeral local TCP port (`127.0.0.1:0`) and spawns/connects all `world_size`
    /// ranks over real OS TCP sockets, returning handles ordered by rank `0..world_size`.
    pub fn init_tcp_ephemeral(world_size: usize) -> FireResult<Vec<Arc<Self>>> {
        if world_size == 0 {
            return Err(FireError::InvalidArgument(
                "ProcessGroup::init_tcp_ephemeral requires world_size >= 1".into(),
            ));
        }
        if world_size == 1 {
            let transport = TcpTransport::single_rank();
            return Ok(vec![Arc::new(Self {
                rank: 0,
                world_size: 1,
                backend: DistBackend::Tcp,
                transport: Transport::Tcp(Arc::new(transport)),
                next_seq: AtomicU64::new(0),
            })]);
        }

        let listener = TcpListener::bind("127.0.0.1:0").map_err(|e| {
            FireError::IoError(format!(
                "ProcessGroup::init_tcp_ephemeral failed to bind 127.0.0.1:0: {e}"
            ))
        })?;
        let port = listener
            .local_addr()
            .map_err(|e| FireError::IoError(format!("Failed to query ephemeral port: {e}")))?
            .port();

        let mut handles = Vec::with_capacity(world_size);
        handles.push(thread::spawn(move || -> FireResult<Arc<Self>> {
            let transport = TcpTransport::from_bound_listener(listener, world_size)?;
            Ok(Arc::new(Self {
                rank: 0,
                world_size,
                backend: DistBackend::Tcp,
                transport: Transport::Tcp(Arc::new(transport)),
                next_seq: AtomicU64::new(0),
            }))
        }));

        for rank in 1..world_size {
            handles.push(thread::spawn(move || {
                Self::init_tcp(rank, world_size, "127.0.0.1", port)
            }));
        }

        let mut groups = Vec::with_capacity(world_size);
        let mut first_err: Option<FireError> = None;
        for (rank, h) in handles.into_iter().enumerate() {
            match h.join() {
                Ok(Ok(pg)) => groups.push(pg),
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(FireError::BackendError(format!(
                            "TCP ephemeral bootstrap thread panicked for rank {rank}"
                        )));
                    }
                }
            }
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(groups)
    }

    /// Initializes a `ProcessGroup` from PyTorch-compatible `env://` environment variables:
    /// `RANK`, `WORLD_SIZE`, `MASTER_ADDR`, and `MASTER_PORT`.
    pub fn init_from_env(backend: DistBackend) -> FireResult<Arc<Self>> {
        let rank = parse_env_usize("RANK")?;
        let world_size = parse_env_usize("WORLD_SIZE")?;
        if world_size == 0 {
            return Err(FireError::InvalidArgument("WORLD_SIZE must be >= 1".into()));
        }
        if rank >= world_size {
            return Err(FireError::OutOfBounds(format!(
                "RANK ({rank}) out of bounds for WORLD_SIZE ({world_size})"
            )));
        }

        match backend {
            DistBackend::Tcp => {
                let master_addr = env::var("MASTER_ADDR").map_err(|_| {
                    FireError::InvalidArgument(
                        "MASTER_ADDR environment variable is required for TCP backend".into(),
                    )
                })?;
                let master_port = parse_env_u16("MASTER_PORT")?;
                Self::init_tcp(rank, world_size, &master_addr, master_port)
            }
            DistBackend::InProc => {
                let master_addr = env::var("MASTER_ADDR").unwrap_or_else(|_| "127.0.0.1".into());
                let master_port = match env::var("MASTER_PORT") {
                    Ok(raw) => raw.trim().parse::<u16>().map_err(|_| {
                        FireError::InvalidArgument(format!(
                            "Invalid MASTER_PORT value '{raw}' (expected u16)"
                        ))
                    })?,
                    Err(_) => 0,
                };
                if world_size == 1 {
                    let transport = Arc::new(InProcTransport::new(1));
                    return Ok(Arc::new(Self {
                        rank: 0,
                        world_size: 1,
                        backend: DistBackend::InProc,
                        transport: Transport::InProc(transport),
                        next_seq: AtomicU64::new(0),
                    }));
                }
                let key = (master_addr, master_port, world_size);
                let transport = {
                    let mut map = inproc_env_rendezvous().lock().map_err(|_| {
                        FireError::BackendError("InProc env rendezvous mutex poisoned".into())
                    })?;
                    let entry = map
                        .entry(key.clone())
                        .or_insert_with(|| (Arc::new(InProcTransport::new(world_size)), 0));
                    let t = Arc::clone(&entry.0);
                    entry.1 += 1;
                    if entry.1 >= world_size {
                        map.remove(&key);
                    }
                    t
                };
                Ok(Arc::new(Self {
                    rank,
                    world_size,
                    backend: DistBackend::InProc,
                    transport: Transport::InProc(transport),
                    next_seq: AtomicU64::new(0),
                }))
            }
        }
    }

    /// Zero-based rank of this process/thread within the group.
    #[inline]
    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Total number of ranks participating in this process group.
    #[inline]
    pub fn world_size(&self) -> usize {
        self.world_size
    }

    /// Communication backend powering this process group.
    #[inline]
    pub fn backend(&self) -> DistBackend {
        self.backend
    }

    #[inline]
    pub(crate) fn transport(&self) -> &Transport {
        &self.transport
    }

    #[inline]
    pub(crate) fn next_collective_seq(&self) -> u64 {
        self.next_seq.fetch_add(1, Ordering::AcqRel)
    }
}

impl fmt::Debug for ProcessGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProcessGroup")
            .field("rank", &self.rank)
            .field("world_size", &self.world_size)
            .field("backend", &self.backend)
            .finish()
    }
}

fn parse_env_usize(var: &str) -> FireResult<usize> {
    let raw = env::var(var).map_err(|_| {
        FireError::InvalidArgument(format!("Missing required environment variable {var}"))
    })?;
    raw.trim().parse::<usize>().map_err(|_| {
        FireError::InvalidArgument(format!("Invalid {var} value '{raw}' (expected usize)"))
    })
}

fn parse_env_u16(var: &str) -> FireResult<u16> {
    let raw = env::var(var).map_err(|_| {
        FireError::InvalidArgument(format!("Missing required environment variable {var}"))
    })?;
    raw.trim().parse::<u16>().map_err(|_| {
        FireError::InvalidArgument(format!("Invalid {var} value '{raw}' (expected u16)"))
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;
    use std::time::Duration;

    use fire_types::{FireError, FireResult};

    use super::WorkHandle;

    #[test]
    fn work_handle_concurrent_wait_success_error_and_panic() {
        // 1. Success case: 4 threads concurrently call wait() while worker is still running.
        let finished = Arc::new(AtomicBool::new(false));
        let f_clone = Arc::clone(&finished);
        let work = Arc::new(WorkHandle::spawn(move || -> FireResult<()> {
            thread::sleep(Duration::from_millis(40));
            f_clone.store(true, Ordering::Release);
            Ok(())
        }));

        let start = Arc::new(Barrier::new(4));
        let mut waiters = Vec::with_capacity(4);
        for _ in 0..4 {
            let w = Arc::clone(&work);
            let b = Arc::clone(&start);
            let f = Arc::clone(&finished);
            waiters.push(thread::spawn(move || {
                b.wait();
                let res = w.wait();
                assert!(
                    f.load(Ordering::Acquire),
                    "wait() returned before worker finished"
                );
                assert!(w.is_completed());
                res
            }));
        }
        for h in waiters {
            assert!(h.join().expect("waiter thread panicked").is_ok());
        }
        assert!(work.wait().is_ok());

        // 2. Error case: all 4 concurrent waiters and subsequent calls see the exact error.
        let err_finished = Arc::new(AtomicBool::new(false));
        let ef_clone = Arc::clone(&err_finished);
        let err_work = Arc::new(WorkHandle::spawn(move || -> FireResult<()> {
            thread::sleep(Duration::from_millis(40));
            ef_clone.store(true, Ordering::Release);
            Err(FireError::InvalidArgument("collective failed".into()))
        }));

        let err_start = Arc::new(Barrier::new(4));
        let mut err_waiters = Vec::with_capacity(4);
        for _ in 0..4 {
            let w = Arc::clone(&err_work);
            let b = Arc::clone(&err_start);
            let f = Arc::clone(&err_finished);
            err_waiters.push(thread::spawn(move || {
                b.wait();
                let res = w.wait();
                assert!(f.load(Ordering::Acquire), "wait() returned early on error");
                assert!(w.is_completed());
                res
            }));
        }
        for h in err_waiters {
            let res = h.join().expect("waiter thread panicked");
            assert!(matches!(
                res,
                Err(FireError::InvalidArgument(ref msg)) if msg == "collective failed"
            ));
        }
        assert!(matches!(
            err_work.wait(),
            Err(FireError::InvalidArgument(ref msg)) if msg == "collective failed"
        ));

        // 3. Panic case: all 4 concurrent waiters and subsequent calls observe BackendError
        //    (worker panic is never lost or converted to Ok(())).
        let panic_finished = Arc::new(AtomicBool::new(false));
        let pf_clone = Arc::clone(&panic_finished);
        let panic_work = Arc::new(WorkHandle::spawn(move || -> FireResult<()> {
            thread::sleep(Duration::from_millis(40));
            pf_clone.store(true, Ordering::Release);
            panic!("simulated async collective worker panic");
        }));

        let panic_start = Arc::new(Barrier::new(4));
        let mut panic_waiters = Vec::with_capacity(4);
        for _ in 0..4 {
            let w = Arc::clone(&panic_work);
            let b = Arc::clone(&panic_start);
            let f = Arc::clone(&panic_finished);
            panic_waiters.push(thread::spawn(move || {
                b.wait();
                let res = w.wait();
                assert!(f.load(Ordering::Acquire), "wait() returned early on panic");
                assert!(w.is_completed());
                res
            }));
        }
        for h in panic_waiters {
            let res = h.join().expect("waiter thread panicked");
            assert!(matches!(
                res,
                Err(FireError::BackendError(ref msg)) if msg.contains("panicked")
            ));
        }
        assert!(matches!(
            panic_work.wait(),
            Err(FireError::BackendError(ref msg)) if msg.contains("panicked")
        ));
    }
}
