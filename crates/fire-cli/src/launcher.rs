//! Multi-process elastic worker launcher for `fire-cli run` (torchrun-compatible).

use std::fmt;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const DEFAULT_MASTER_ADDR: &str = "127.0.0.1";
const DEFAULT_MULTINODE_MASTER_PORT: u16 = 29500;
const POLL_INTERVAL: Duration = Duration::from_millis(10);
const TEARDOWN_JOIN_TIMEOUT: Duration = Duration::from_secs(2);

/// Configuration for launching local distributed worker processes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchConfig {
    pub nproc_per_node: usize,
    pub nnodes: usize,
    pub node_rank: usize,
    pub master_addr: String,
    pub master_port: u16,
    pub max_restarts: usize,
    pub label_ranks: bool,
    pub command: Vec<String>,
}

impl Default for LaunchConfig {
    fn default() -> Self {
        Self {
            nproc_per_node: 1,
            nnodes: 1,
            node_rank: 0,
            master_addr: String::from(DEFAULT_MASTER_ADDR),
            master_port: 0,
            max_restarts: 0,
            label_ranks: false,
            command: Vec::new(),
        }
    }
}

/// Summary returned when all local workers complete successfully.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchReport {
    pub world_size: usize,
    pub master_addr: String,
    pub master_port: u16,
    pub exit_codes: Vec<i32>,
    pub restarts: usize,
}

/// Structured error returned by [`launch_workers`], carrying the failing worker's exit code
/// when available so `fire-cli run` can propagate it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchError {
    pub message: String,
    pub exit_code: Option<i32>,
}

impl LaunchError {
    fn new(message: impl Into<String>, exit_code: Option<i32>) -> Self {
        Self {
            message: message.into(),
            exit_code,
        }
    }
}

impl fmt::Display for LaunchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for LaunchError {}

fn strip_host_brackets(addr: &str) -> &str {
    let trimmed = addr.trim();
    trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed)
}

fn parse_rdzv_endpoint(raw: &str, flag: &str) -> Result<(String, u16), String> {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix('[') {
        let Some((host, after_bracket)) = rest.split_once(']') else {
            return Err(format!(
                "Invalid endpoint for {flag}: {raw} (missing closing `]`)"
            ));
        };
        let Some(port_str) = after_bracket.strip_prefix(':') else {
            return Err(format!(
                "Invalid endpoint for {flag}: {raw} (expected `[ipv6]:port`)"
            ));
        };
        let host = host.trim();
        if host.is_empty() {
            return Err(format!("Invalid endpoint for {flag}: {raw} (empty host)"));
        }
        let port = port_str
            .parse::<u16>()
            .map_err(|_| format!("Invalid port in {flag}: {raw}"))?;
        return Ok((host.to_string(), port));
    }

    let Some((host, port_str)) = trimmed.rsplit_once(':') else {
        return Err(format!(
            "Invalid endpoint for {flag}: {raw} (expected `host:port` or `[ipv6]:port`)"
        ));
    };
    let host = host.trim();
    if host.is_empty() {
        return Err(format!("Invalid endpoint for {flag}: {raw} (empty host)"));
    }
    if host.contains(':') {
        return Err(format!(
            "Invalid endpoint for {flag}: {raw} (IPv6 hosts must use `[ipv6]:port`)"
        ));
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| format!("Invalid port in {flag}: {raw}"))?;
    Ok((host.to_string(), port))
}

/// Returns `true` if `-h` or `--help` appears among launcher flags before `--` or the worker
/// command begins.
pub fn wants_help(args: &[String]) -> bool {
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        if arg == "--" || !arg.starts_with('-') {
            return false;
        }
        if arg == "-h" || arg == "--help" {
            return true;
        }
        if !arg.contains('=')
            && matches!(
                arg,
                "--nproc-per-node"
                    | "--nproc_per_node"
                    | "--nnodes"
                    | "--node-rank"
                    | "--node_rank"
                    | "--master-addr"
                    | "--master_addr"
                    | "--master-port"
                    | "--master_port"
                    | "--max-restarts"
                    | "--max_restarts"
                    | "--rdzv-endpoint"
                    | "--rdzv_endpoint"
            )
        {
            i += 2;
        } else {
            i += 1;
        }
    }
    false
}

fn validate_config(cfg: &LaunchConfig) -> Result<usize, String> {
    if cfg.nproc_per_node == 0 {
        return Err("`--nproc-per-node` must be >= 1".into());
    }
    if cfg.nnodes == 0 {
        return Err("`--nnodes` must be >= 1".into());
    }
    if cfg.node_rank >= cfg.nnodes {
        return Err(format!(
            "`--node-rank` ({}) must be < `--nnodes` ({})",
            cfg.node_rank, cfg.nnodes
        ));
    }
    let world_size = cfg
        .nnodes
        .checked_mul(cfg.nproc_per_node)
        .ok_or_else(|| "World size overflow (nnodes * nproc_per_node)".to_string())?;
    if strip_host_brackets(&cfg.master_addr).trim().is_empty() {
        return Err("`--master-addr` must not be empty".into());
    }
    if cfg.command.is_empty() || cfg.command[0].is_empty() {
        return Err("Missing worker command to execute".into());
    }
    Ok(world_size)
}

fn take_flag_value<'a>(
    args: &'a [String],
    index: &mut usize,
    flag: &str,
    inline_value: Option<&'a str>,
) -> Result<&'a str, String> {
    if let Some(val) = inline_value {
        *index += 1;
        Ok(val)
    } else if let Some(val) = args.get(*index + 1) {
        *index += 2;
        Ok(val.as_str())
    } else {
        Err(format!("Missing value after {flag}"))
    }
}

/// Parses CLI arguments after `fire-cli run` into a validated [`LaunchConfig`].
pub fn parse_run_args(args: &[String]) -> Result<LaunchConfig, String> {
    let mut cfg = LaunchConfig::default();
    let mut standalone = false;
    let mut master_port_explicit = false;
    let mut i = 0;

    while i < args.len() {
        let arg = &args[i];
        if arg == "--" {
            cfg.command = args[i + 1..].to_vec();
            break;
        }
        if !arg.starts_with('-') {
            cfg.command = args[i..].to_vec();
            break;
        }

        let (flag, inline_val) = match arg.split_once('=') {
            Some((f, v)) => (f, Some(v)),
            None => (arg.as_str(), None),
        };

        match flag {
            "--nproc-per-node" | "--nproc_per_node" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                cfg.nproc_per_node = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid integer for {flag}: {raw}"))?;
            }
            "--nnodes" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                cfg.nnodes = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid integer for {flag}: {raw}"))?;
            }
            "--node-rank" | "--node_rank" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                cfg.node_rank = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid integer for {flag}: {raw}"))?;
            }
            "--master-addr" | "--master_addr" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                cfg.master_addr = strip_host_brackets(raw).to_string();
            }
            "--master-port" | "--master_port" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                cfg.master_port = raw
                    .parse::<u16>()
                    .map_err(|_| format!("Invalid port for {flag}: {raw}"))?;
                master_port_explicit = true;
            }
            "--rdzv-endpoint" | "--rdzv_endpoint" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                let (addr, port) = parse_rdzv_endpoint(raw, flag)?;
                cfg.master_addr = addr;
                cfg.master_port = port;
                master_port_explicit = true;
            }
            "--max-restarts" | "--max_restarts" => {
                let raw = take_flag_value(args, &mut i, flag, inline_val)?;
                cfg.max_restarts = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid integer for {flag}: {raw}"))?;
            }
            "--label-ranks" | "--label_ranks" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not accept a value"));
                }
                cfg.label_ranks = true;
                i += 1;
            }
            "--standalone" => {
                if inline_val.is_some() {
                    return Err(format!("Flag {flag} does not accept a value"));
                }
                standalone = true;
                i += 1;
            }
            _ => {
                return Err(format!("Unknown run flag: {arg}"));
            }
        }
    }

    if standalone && (cfg.nnodes != 1 || cfg.node_rank != 0) {
        return Err("`--standalone` requires `--nnodes 1` and `--node-rank 0`".into());
    }
    if !master_port_explicit && cfg.nnodes > 1 {
        cfg.master_port = DEFAULT_MULTINODE_MASTER_PORT;
    }

    validate_config(&cfg)?;
    Ok(cfg)
}

fn resolve_master_port(master_addr: &str, configured_port: u16) -> Result<u16, String> {
    if configured_port != 0 {
        return Ok(configured_port);
    }
    let bind_host = strip_host_brackets(master_addr);
    let listener = TcpListener::bind((bind_host, 0))
        .map_err(|err| format!("Failed to allocate ephemeral port on {master_addr}: {err}"))?;
    let port = listener
        .local_addr()
        .map_err(|err| format!("Failed to inspect ephemeral port on {master_addr}: {err}"))?
        .port();
    // Drop the probe listener immediately so rank 0 can bind MASTER_PORT cleanly.
    drop(listener);
    Ok(port)
}

fn exit_status_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = status.signal() {
            return 128 + signal;
        }
    }
    -1
}

fn write_labeled_line<W: Write>(writer: &mut W, prefix: &[u8], line: &[u8], has_newline: bool) {
    let extra = usize::from(!has_newline);
    let mut framed = Vec::with_capacity(prefix.len() + line.len() + extra);
    framed.extend_from_slice(prefix);
    framed.extend_from_slice(line);
    if !has_newline {
        framed.push(b'\n');
    }
    let _ = writer.write_all(&framed);
    let _ = writer.flush();
}

fn forward_labeled_stream<R: Read, F: FnMut(&[u8], &[u8], bool)>(
    reader: R,
    rank: usize,
    mut on_line: F,
) {
    let mut buf_reader = BufReader::new(reader);
    let prefix = format!("[rank {rank}] ");
    let mut line = Vec::new();
    loop {
        line.clear();
        match buf_reader.read_until(b'\n', &mut line) {
            Ok(0) => break,
            Ok(_) => {
                let has_newline = line.ends_with(b"\n");
                on_line(prefix.as_bytes(), &line, has_newline);
            }
            Err(_) => break,
        }
    }
}

fn spawn_label_forwarder<R: Read + Send + 'static>(
    reader: R,
    rank: usize,
    to_stderr: bool,
) -> JoinHandle<()> {
    thread::spawn(move || {
        forward_labeled_stream(reader, rank, |prefix, line, has_newline| {
            if to_stderr {
                let stderr = io::stderr();
                write_labeled_line(&mut stderr.lock(), prefix, line, has_newline);
            } else {
                let stdout = io::stdout();
                write_labeled_line(&mut stdout.lock(), prefix, line, has_newline);
            }
        });
    })
}

fn join_label_threads(threads: Vec<JoinHandle<()>>) {
    for handle in threads {
        let _ = handle.join();
    }
}

fn join_label_threads_bounded(mut threads: Vec<JoinHandle<()>>, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while !threads.is_empty() {
        let mut idx = 0;
        while idx < threads.len() {
            if threads[idx].is_finished() {
                let handle = threads.swap_remove(idx);
                let _ = handle.join();
            } else {
                idx += 1;
            }
        }
        if threads.is_empty() || Instant::now() >= deadline {
            break;
        }
        thread::sleep(POLL_INTERVAL);
    }
}

fn kill_process_tree(pid: u32) {
    let pid_str = pid.to_string();
    #[cfg(windows)]
    {
        let _ = Command::new("taskkill")
            .args(["/F", "/T", "/PID", &pid_str])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(unix)]
    {
        let _ = Command::new("pkill")
            .args(["-KILL", "-P", &pid_str])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
    #[cfg(not(any(windows, unix)))]
    {
        let _ = pid_str;
    }
}

struct WorkerSlot {
    rank: usize,
    child: Option<Child>,
    exit_code: Option<i32>,
}

/// Owns all spawned worker child processes and guarantees zero orphans on error or drop.
struct ActiveWorkers {
    slots: Vec<WorkerSlot>,
}

impl ActiveWorkers {
    fn with_capacity(cap: usize) -> Self {
        Self {
            slots: Vec::with_capacity(cap),
        }
    }

    fn terminate_all(&mut self) {
        // Kill descendant process trees first, then send kill signals to every still-running
        // worker so they tear down concurrently without leaving grandchild orphans.
        for slot in &mut self.slots {
            if let Some(child) = slot.child.as_mut() {
                kill_process_tree(child.id());
                let _ = child.kill();
            }
        }
        // Reap every killed worker so no zombie or orphan processes remain.
        for slot in &mut self.slots {
            if let Some(mut child) = slot.child.take() {
                let _ = child.wait();
            }
        }
    }
}

impl Drop for ActiveWorkers {
    fn drop(&mut self) {
        self.terminate_all();
    }
}

enum AttemptOutcome {
    Success(Vec<i32>),
    WorkerFailed(LaunchError),
    Fatal(LaunchError),
}

fn run_attempt(
    cfg: &LaunchConfig,
    world_size: usize,
    master_port: u16,
    attempt: usize,
) -> AttemptOutcome {
    let local_world_size = cfg.nproc_per_node;
    let program = &cfg.command[0];
    let cmd_args = &cfg.command[1..];
    let world_size_str = world_size.to_string();
    let local_world_size_str = local_world_size.to_string();
    let group_rank_str = cfg.node_rank.to_string();
    let master_port_str = master_port.to_string();
    let restart_count_str = attempt.to_string();
    let max_restarts_str = cfg.max_restarts.to_string();

    let mut workers = ActiveWorkers::with_capacity(local_world_size);
    let mut label_threads = Vec::new();

    for local_rank in 0..local_world_size {
        let rank = cfg.node_rank * local_world_size + local_rank;
        let mut cmd = Command::new(program);
        cmd.args(cmd_args)
            .env("RANK", rank.to_string())
            .env("LOCAL_RANK", local_rank.to_string())
            .env("WORLD_SIZE", &world_size_str)
            .env("LOCAL_WORLD_SIZE", &local_world_size_str)
            .env("GROUP_RANK", &group_rank_str)
            .env("MASTER_ADDR", &cfg.master_addr)
            .env("MASTER_PORT", &master_port_str)
            .env("RESTART_COUNT", &restart_count_str)
            .env("MAX_RESTARTS", &max_restarts_str);

        if cfg.label_ranks {
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        }

        let mut child = match cmd.spawn() {
            Ok(child) => child,
            Err(err) => {
                workers.terminate_all();
                join_label_threads_bounded(label_threads, TEARDOWN_JOIN_TIMEOUT);
                return AttemptOutcome::Fatal(LaunchError::new(
                    format!("Failed to spawn worker rank {rank} (`{program}`): {err}"),
                    None,
                ));
            }
        };

        if cfg.label_ranks {
            if let Some(stdout) = child.stdout.take() {
                label_threads.push(spawn_label_forwarder(stdout, rank, false));
            }
            if let Some(stderr) = child.stderr.take() {
                label_threads.push(spawn_label_forwarder(stderr, rank, true));
            }
        }

        workers.slots.push(WorkerSlot {
            rank,
            child: Some(child),
            exit_code: None,
        });
    }

    let mut remaining = local_world_size;
    while remaining > 0 {
        let mut progressed = false;

        for slot in &mut workers.slots {
            let Some(child) = slot.child.as_mut() else {
                continue;
            };

            match child.try_wait() {
                Ok(Some(status)) => {
                    slot.child = None;
                    remaining -= 1;
                    progressed = true;

                    let code = exit_status_code(status);
                    slot.exit_code = Some(code);

                    if !status.success() {
                        let failed_rank = slot.rank;
                        workers.terminate_all();
                        join_label_threads_bounded(label_threads, TEARDOWN_JOIN_TIMEOUT);
                        return AttemptOutcome::WorkerFailed(LaunchError::new(
                            format!(
                                "Worker rank {failed_rank} exited with code {code}; terminated remaining workers"
                            ),
                            Some(code),
                        ));
                    }
                }
                Ok(None) => {}
                Err(err) => {
                    let failed_rank = slot.rank;
                    workers.terminate_all();
                    join_label_threads_bounded(label_threads, TEARDOWN_JOIN_TIMEOUT);
                    return AttemptOutcome::WorkerFailed(LaunchError::new(
                        format!("Failed while waiting on worker rank {failed_rank}: {err}"),
                        None,
                    ));
                }
            }
        }

        if remaining > 0 && !progressed {
            thread::sleep(POLL_INTERVAL);
        }
    }

    join_label_threads(label_threads);
    let exit_codes = workers
        .slots
        .iter()
        .map(|slot| slot.exit_code.unwrap_or(0))
        .collect();
    AttemptOutcome::Success(exit_codes)
}

/// Spawns `cfg.nproc_per_node` worker processes with standard distributed environment variables,
/// monitors all workers, tears down siblings if any worker fails, and restarts up to
/// `cfg.max_restarts` times.
pub fn launch_workers(cfg: &LaunchConfig) -> Result<LaunchReport, LaunchError> {
    let world_size = validate_config(cfg).map_err(|msg| LaunchError::new(msg, None))?;

    let mut attempt = 0usize;
    loop {
        let master_port = resolve_master_port(&cfg.master_addr, cfg.master_port)
            .map_err(|msg| LaunchError::new(msg, None))?;
        match run_attempt(cfg, world_size, master_port, attempt) {
            AttemptOutcome::Success(exit_codes) => {
                return Ok(LaunchReport {
                    world_size,
                    master_addr: cfg.master_addr.clone(),
                    master_port,
                    exit_codes,
                    restarts: attempt,
                });
            }
            AttemptOutcome::WorkerFailed(_) if attempt < cfg.max_restarts => {
                attempt += 1;
            }
            AttemptOutcome::WorkerFailed(err) | AttemptOutcome::Fatal(err) => {
                return Err(err);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = TEST_DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "fire_cli_launcher_{label}_{}_{id}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn s(items: &[&str]) -> Vec<String> {
        items.iter().map(|v| (*v).to_string()).collect()
    }

    fn python_bin() -> String {
        for candidate in ["python", "python3"] {
            if let Ok(status) = Command::new(candidate)
                .args([
                    "-c",
                    "import sys; sys.exit(0 if sys.version_info[0] >= 3 else 1)",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
            {
                if status.success() {
                    return candidate.to_string();
                }
            }
        }
        panic!("Python 3 interpreter (`python` or `python3`) is required for launcher live tests");
    }

    #[test]
    fn parse_run_args_defaults_and_positional_command() {
        let cfg = parse_run_args(&s(&["python", "train.py", "--lr", "1e-3"])).unwrap();
        assert_eq!(cfg.nproc_per_node, 1);
        assert_eq!(cfg.nnodes, 1);
        assert_eq!(cfg.node_rank, 0);
        assert_eq!(cfg.master_addr, "127.0.0.1");
        assert_eq!(cfg.master_port, 0);
        assert_eq!(cfg.max_restarts, 0);
        assert!(!cfg.label_ranks);
        assert_eq!(cfg.command, s(&["python", "train.py", "--lr", "1e-3"]));
    }

    #[test]
    fn parse_run_args_valid_flags_and_double_dash_separator() {
        let cfg = parse_run_args(&s(&[
            "--nproc-per-node",
            "4",
            "--nnodes",
            "2",
            "--node-rank",
            "1",
            "--master-addr",
            "10.0.0.5",
            "--master-port",
            "29500",
            "--label-ranks",
            "--",
            "python",
            "train.py",
            "--nproc-per-node",
            "99",
        ]))
        .unwrap();

        assert_eq!(cfg.nproc_per_node, 4);
        assert_eq!(cfg.nnodes, 2);
        assert_eq!(cfg.node_rank, 1);
        assert_eq!(cfg.master_addr, "10.0.0.5");
        assert_eq!(cfg.master_port, 29500);
        assert!(cfg.label_ranks);
        assert_eq!(
            cfg.command,
            s(&["python", "train.py", "--nproc-per-node", "99"])
        );
    }

    #[test]
    fn parse_run_args_underscore_and_equals_syntax() {
        let cfg = parse_run_args(&s(&[
            "--nproc_per_node=2",
            "--nnodes=3",
            "--node_rank=2",
            "--master_addr=localhost",
            "--master_port=29501",
            "--label_ranks",
            "python",
            "worker.py",
        ]))
        .unwrap();

        assert_eq!(cfg.nproc_per_node, 2);
        assert_eq!(cfg.nnodes, 3);
        assert_eq!(cfg.node_rank, 2);
        assert_eq!(cfg.master_addr, "localhost");
        assert_eq!(cfg.master_port, 29501);
        assert!(cfg.label_ranks);
        assert_eq!(cfg.command, s(&["python", "worker.py"]));
    }

    #[test]
    fn parse_run_args_standalone_flag() {
        let cfg = parse_run_args(&s(&[
            "--standalone",
            "--nproc_per_node=2",
            "python",
            "train.py",
        ]))
        .unwrap();
        assert_eq!(cfg.nproc_per_node, 2);
        assert_eq!(cfg.nnodes, 1);
        assert_eq!(cfg.node_rank, 0);

        let err = parse_run_args(&s(&["--standalone", "--nnodes", "2", "python", "train.py"]))
            .unwrap_err();
        assert!(err.contains("--standalone"));
    }

    #[test]
    fn parse_run_args_rejects_invalid_inputs() {
        // Missing command
        assert!(parse_run_args(&s(&[])).is_err());
        assert!(parse_run_args(&s(&["--nproc-per-node", "2"])).is_err());
        assert!(parse_run_args(&s(&["--nproc-per-node", "2", "--"])).is_err());

        // nproc == 0
        let err = parse_run_args(&s(&["--nproc-per-node", "0", "echo", "hi"])).unwrap_err();
        assert!(err.contains("--nproc-per-node"));

        // nnodes == 0
        let err = parse_run_args(&s(&["--nnodes", "0", "echo", "hi"])).unwrap_err();
        assert!(err.contains("--nnodes"));

        // node_rank >= nnodes
        let err =
            parse_run_args(&s(&["--nnodes", "2", "--node-rank", "2", "echo", "hi"])).unwrap_err();
        assert!(err.contains("--node-rank"));

        // Unknown flag, missing value, bad port, empty addr
        assert!(parse_run_args(&s(&["--unknown", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--master-port"])).is_err());
        assert!(parse_run_args(&s(&["--master-port", "70000", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--master-addr=", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--label-ranks=true", "echo", "hi"])).is_err());
    }

    #[test]
    fn launch_workers_two_ranks_verifies_env_vars_and_ephemeral_port_binding() {
        let dir = TempDir::new("env_and_port");
        let py = python_bin();

        // Each worker writes all 7 injected env vars to its own file AND exercises a real
        // TCP bind/connect on MASTER_ADDR:MASTER_PORT to prove the ephemeral probe socket
        // was cleanly released without EADDRINUSE.
        let script = r#"
import os, socket, sys, time

out_dir = sys.argv[1]
keys = [
    "RANK",
    "LOCAL_RANK",
    "WORLD_SIZE",
    "LOCAL_WORLD_SIZE",
    "GROUP_RANK",
    "MASTER_ADDR",
    "MASTER_PORT",
]
env = {k: os.environ[k] for k in keys}
local_rank = int(env["LOCAL_RANK"])
addr = env["MASTER_ADDR"]
port = int(env["MASTER_PORT"])

if local_rank == 0:
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind((addr, port))
    srv.listen(1)
    srv.settimeout(5.0)
    with open(os.path.join(out_dir, "ready"), "w") as f:
        f.write("ok")
    conn, _ = srv.accept()
    data = conn.recv(16)
    conn.sendall(data)
    conn.close()
    srv.close()
else:
    ready = os.path.join(out_dir, "ready")
    deadline = time.time() + 5.0
    while not os.path.exists(ready) and time.time() < deadline:
        time.sleep(0.01)
    cli = socket.create_connection((addr, port), timeout=5.0)
    cli.sendall(b"ping")
    assert cli.recv(16) == b"ping"
    cli.close()

print(f"stdout from rank {env['RANK']}", flush=True)
print(f"stderr from rank {env['RANK']}", file=sys.stderr, flush=True)

with open(os.path.join(out_dir, f"rank_{local_rank}.txt"), "w", newline="\n") as f:
    for k in keys:
        f.write(f"{k}={env[k]}\n")
"#;

        let cfg = LaunchConfig {
            nproc_per_node: 2,
            nnodes: 2,
            node_rank: 1,
            master_addr: "127.0.0.1".into(),
            master_port: 0,
            max_restarts: 0,
            label_ranks: true,
            command: vec![
                py,
                "-c".into(),
                script.into(),
                dir.path.to_string_lossy().into_owned(),
            ],
        };

        let report = launch_workers(&cfg).expect("both workers should succeed");
        assert_eq!(report.world_size, 4);
        assert_eq!(report.master_addr, "127.0.0.1");
        assert!(report.master_port > 0, "ephemeral port must be non-zero");
        assert_eq!(report.exit_codes, vec![0, 0]);
        assert_eq!(report.restarts, 0);

        for local_rank in 0..2usize {
            let expected_rank = cfg.node_rank * cfg.nproc_per_node + local_rank;
            let contents = fs::read_to_string(dir.path.join(format!("rank_{local_rank}.txt")))
                .expect("worker output file should exist");
            let expected = format!(
                "RANK={expected_rank}\nLOCAL_RANK={local_rank}\nWORLD_SIZE=4\nLOCAL_WORLD_SIZE=2\nGROUP_RANK=1\nMASTER_ADDR=127.0.0.1\nMASTER_PORT={}\n",
                report.master_port
            );
            assert_eq!(contents, expected);
        }
    }

    #[test]
    fn launch_workers_kills_surviving_sibling_on_nonzero_exit() {
        let dir = TempDir::new("fail_teardown");
        let py = python_bin();

        // Rank 0 signals it is running and sleeps for 30s; if it ever survives the sleep,
        // it writes `rank0_survived`. Rank 1 waits for rank 0 to start, then exits with code 17.
        let script = r#"
import os, sys, time

out_dir = sys.argv[1]
local_rank = int(os.environ["LOCAL_RANK"])
started = os.path.join(out_dir, "rank0_started")

if local_rank == 0:
    with open(started, "w") as f:
        f.write(str(os.getpid()))
    time.sleep(30.0)
    with open(os.path.join(out_dir, "rank0_survived"), "w") as f:
        f.write("still alive")
else:
    deadline = time.time() + 5.0
    while not os.path.exists(started) and time.time() < deadline:
        time.sleep(0.01)
    sys.exit(17)
"#;

        let cfg = LaunchConfig {
            nproc_per_node: 2,
            nnodes: 1,
            node_rank: 0,
            master_addr: "127.0.0.1".into(),
            master_port: 0,
            max_restarts: 0,
            label_ranks: true,
            command: vec![
                py,
                "-c".into(),
                script.into(),
                dir.path.to_string_lossy().into_owned(),
            ],
        };

        let start = Instant::now();
        let err = launch_workers(&cfg).expect_err("failing worker must return Err");
        let elapsed = start.elapsed();

        assert!(
            err.message.contains("rank 1") && err.message.contains("17"),
            "unexpected error message: {err}"
        );
        assert_eq!(err.exit_code, Some(17));
        assert!(
            elapsed < Duration::from_secs(10),
            "launcher took {elapsed:?}, sibling was not promptly terminated"
        );
        assert!(
            dir.path.join("rank0_started").exists(),
            "rank 0 should have started before rank 1 exited"
        );
        assert!(
            !dir.path.join("rank0_survived").exists(),
            "rank 0 must be killed before completing its sleep"
        );
    }

    #[test]
    fn label_forwarder_prefixes_each_line_with_rank() {
        let input = b"first line\nsecond line without newline";
        let mut out = Vec::new();
        forward_labeled_stream(&input[..], 3, |prefix, line, has_newline| {
            write_labeled_line(&mut out, prefix, line, has_newline);
        });
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "[rank 3] first line\n[rank 3] second line without newline\n"
        );
    }

    #[test]
    fn launch_workers_spawn_failure_returns_err() {
        let cfg = LaunchConfig {
            nproc_per_node: 2,
            command: vec!["__fire_cli_nonexistent_executable_36d__".into()],
            ..LaunchConfig::default()
        };
        let err = launch_workers(&cfg).expect_err("missing binary must fail");
        assert!(err.message.contains("rank 0"), "unexpected error: {err}");
        assert_eq!(err.exit_code, None);
    }

    #[test]
    fn parse_run_args_max_restarts_rdzv_endpoint_and_multinode_default_port() {
        // Multi-node without explicit --master-port defaults to 29500.
        let multi = parse_run_args(&s(&[
            "--nnodes",
            "2",
            "--node-rank",
            "0",
            "--nproc-per-node",
            "4",
            "python",
            "train.py",
        ]))
        .unwrap();
        assert_eq!(multi.master_port, 29500);
        assert_eq!(multi.max_restarts, 0);

        // Single-node / --standalone keeps ephemeral port 0.
        let single = parse_run_args(&s(&["--standalone", "python", "train.py"])).unwrap();
        assert_eq!(single.master_port, 0);

        // --rdzv-endpoint IPv4 + --max-restarts.
        let rdzv4 = parse_run_args(&s(&[
            "--nnodes",
            "2",
            "--rdzv-endpoint",
            "10.0.0.5:29601",
            "--max-restarts",
            "3",
            "python",
            "train.py",
        ]))
        .unwrap();
        assert_eq!(rdzv4.master_addr, "10.0.0.5");
        assert_eq!(rdzv4.master_port, 29601);
        assert_eq!(rdzv4.max_restarts, 3);

        // --rdzv_endpoint IPv6 bracketed + --max_restarts=2.
        let rdzv6 = parse_run_args(&s(&[
            "--rdzv_endpoint=[::1]:29602",
            "--max_restarts=2",
            "python",
            "train.py",
        ]))
        .unwrap();
        assert_eq!(rdzv6.master_addr, "::1");
        assert_eq!(rdzv6.master_port, 29602);
        assert_eq!(rdzv6.max_restarts, 2);

        // Invalid rdzv endpoints and max_restarts rejected.
        assert!(parse_run_args(&s(&["--rdzv-endpoint", "10.0.0.5", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--rdzv-endpoint", "::1:29500", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--rdzv-endpoint", "[::1", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--rdzv-endpoint", "[]:29500", "echo", "hi"])).is_err());
        assert!(parse_run_args(&s(&["--max-restarts", "-1", "echo", "hi"])).is_err());

        // Bracketed host strips cleanly in resolve_master_port.
        let port = resolve_master_port("[127.0.0.1]", 0).unwrap();
        assert!(port > 0);
    }

    #[test]
    fn wants_help_detects_help_only_before_command_or_double_dash() {
        assert!(wants_help(&s(&["-h"])));
        assert!(wants_help(&s(&["--help"])));
        assert!(wants_help(&s(&["--nproc-per-node", "2", "--help"])));
        assert!(wants_help(&s(&["--standalone", "-h"])));
        assert!(!wants_help(&s(&["python", "train.py", "--help"])));
        assert!(!wants_help(&s(&[
            "--nproc-per-node",
            "2",
            "--",
            "python",
            "--help",
        ])));
    }

    #[test]
    fn launch_workers_restarts_on_failure_and_propagates_exit_code_when_exhausted() {
        let dir = TempDir::new("restarts");
        let py = python_bin();

        // Fail on attempt 0 (rank 1 exits 42 while rank 0 sleeps), succeed on attempt 1.
        let script = r#"
import os, sys, time

out_dir = sys.argv[1]
fail_until = int(sys.argv[2])
local_rank = int(os.environ["LOCAL_RANK"])
restart_count = int(os.environ["RESTART_COUNT"])
max_restarts = int(os.environ["MAX_RESTARTS"])

if restart_count < fail_until:
    if local_rank == 0:
        time.sleep(30.0)
    else:
        sys.exit(42)

with open(os.path.join(out_dir, f"ok_{local_rank}.txt"), "w", newline="\n") as f:
    f.write(f"RESTART_COUNT={restart_count}\nMAX_RESTARTS={max_restarts}\n")
"#;

        // Succeeds on attempt 1 when max_restarts == 2.
        let cfg_ok = LaunchConfig {
            nproc_per_node: 2,
            max_restarts: 2,
            label_ranks: true,
            command: vec![
                py.clone(),
                "-c".into(),
                script.into(),
                dir.path.to_string_lossy().into_owned(),
                "1".into(),
            ],
            ..LaunchConfig::default()
        };
        let report = launch_workers(&cfg_ok).expect("should succeed after 1 restart");
        assert_eq!(report.restarts, 1);
        assert_eq!(report.exit_codes, vec![0, 0]);
        for local_rank in 0..2 {
            let txt = fs::read_to_string(dir.path.join(format!("ok_{local_rank}.txt"))).unwrap();
            assert_eq!(txt, "RESTART_COUNT=1\nMAX_RESTARTS=2\n");
        }

        // Exhausts max_restarts == 1 when worker fails on attempts 0 and 1, propagating exit code 42.
        let cfg_fail = LaunchConfig {
            nproc_per_node: 2,
            max_restarts: 1,
            label_ranks: true,
            command: vec![
                py,
                "-c".into(),
                script.into(),
                dir.path.to_string_lossy().into_owned(),
                "5".into(),
            ],
            ..LaunchConfig::default()
        };
        let err = launch_workers(&cfg_fail).expect_err("must fail after exhausting max_restarts");
        assert_eq!(err.exit_code, Some(42));
        assert!(err.message.contains("42"));
    }
}
