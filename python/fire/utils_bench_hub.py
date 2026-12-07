"""Wave 14 `fire.utils.benchmark` timing/comparison suite and strict Safetensors-only `fire.hub`."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import struct
import sys
import tempfile
import time
import timeit
from types import ModuleType
from typing import Any, Callable, Sequence
import urllib.parse
import urllib.request

from . import _ffi, safetensors
from .tensor import Tensor


# ============================================================================
# 1. `fire.utils.benchmark` (`TaskSpec`, `Measurement`, `Timer`, `Compare`)
# ============================================================================

def _select_time_unit(seconds: float) -> tuple[str, float]:
    val = abs(seconds)
    if val < 1e-6: return ("ns", 1e-9)
    if val < 1e-3: return ("us", 1e-6)
    if val < 1.0: return ("ms", 1e-3)
    return ("s", 1.0)


@dataclass(frozen=True)
class TaskSpec:
    """Metadata describing a benchmarked Python statement (`torch.utils.benchmark.TaskSpec`)."""

    stmt: str
    setup: str = "pass"
    global_setup: str = ""
    label: str | None = None
    sub_label: str | None = None
    description: str | None = None
    env: str | None = None
    num_threads: int = 1

    @property
    def title(self) -> str: return self.label if self.label else self.stmt


class Measurement:
    """Timing summary produced by `Timer.timeit()` or `Timer.blocked_autorange()`."""

    def __init__(self, number_per_run: int, raw_times: Sequence[float], task_spec: TaskSpec) -> None:
        n = int(number_per_run)
        if n < 1:
            raise _ffi.FireError(f"Measurement number_per_run must be >= 1, got {n}", code="INVALID_ARGUMENT")
        times_list = [float(t) for t in raw_times]
        if not times_list:
            raise _ffi.FireError("Measurement raw_times must be non-empty", code="INVALID_ARGUMENT")
        self.number_per_run, self.raw_times, self.task_spec = n, times_list, task_spec

    @property
    def times(self) -> list[float]: return [t / self.number_per_run for t in self.raw_times]
    @property
    def median(self) -> float: return float(statistics.median(self.times))
    @property
    def mean(self) -> float: return float(statistics.fmean(self.times))

    @property
    def iqr(self) -> float:
        s = sorted(self.times)
        n = len(s)
        if n < 2: return 0.0
        mid = n // 2
        lo, hi = s[:mid], s[mid + (n % 2) :]
        return float(statistics.median(hi) - statistics.median(lo)) if lo and hi else 0.0

    @property
    def label(self) -> str | None: return self.task_spec.label
    @property
    def sub_label(self) -> str | None: return self.task_spec.sub_label
    @property
    def description(self) -> str | None: return self.task_spec.description
    @property
    def env(self) -> str | None: return self.task_spec.env
    @property
    def num_threads(self) -> int: return self.task_spec.num_threads
    @property
    def title(self) -> str: return self.task_spec.title

    def __repr__(self) -> str:
        unit, scale = _select_time_unit(self.median)
        hdr = f"{self.title}" + (f" [{self.sub_label}]" if self.sub_label else "") + (f" ({self.description})" if self.description else "")
        return (
            f"<fire.utils.benchmark.Measurement>\n{hdr}\n"
            f"  Median: {self.median / scale:.2f} {unit}\n"
            f"  {len(self.raw_times)} measurement(s), {self.number_per_run} runs per measurement, {self.num_threads} thread(s)"
        )

    __str__ = __repr__


class Timer:
    """High-resolution benchmark timer matching `torch.utils.benchmark.Timer`."""

    def __init__(
        self, stmt: str = "pass", setup: str = "pass", global_setup: str = "", globals: dict[str, Any] | None = None,
        label: str | None = None, sub_label: str | None = None, description: str | None = None,
        env: str | None = None, num_threads: int = 1,
    ) -> None:
        if not isinstance(stmt, str) or not isinstance(setup, str) or not isinstance(global_setup, str):
            raise _ffi.FireError("Timer stmt, setup, and global_setup must be strings", code="INVALID_ARGUMENT")
        nt = int(num_threads)
        if nt < 1:
            raise _ffi.FireError(f"Timer num_threads must be >= 1, got {nt}", code="INVALID_ARGUMENT")
        self._task_spec = TaskSpec(stmt, setup, global_setup, label, sub_label, description, env, nt)
        self._globals: dict[str, Any] = dict(globals) if globals is not None else {}
        if global_setup.strip():
            exec(compile(global_setup, "<fire_benchmark_global_setup>", "exec"), self._globals)
        self._timer = timeit.Timer(stmt=stmt, setup=setup, timer=time.perf_counter, globals=self._globals)

    def _run_with_threads(self, fn: Callable[[], Any]) -> Any:
        prev: int | None = None
        try:
            from . import serialization_state
            prev = serialization_state.get_num_threads()
            if prev != self._task_spec.num_threads:
                serialization_state.set_num_threads(self._task_spec.num_threads)
        except Exception:
            prev = None
        try:
            return fn()
        finally:
            if prev is not None and prev != self._task_spec.num_threads:
                try:
                    from . import serialization_state
                    serialization_state.set_num_threads(prev)
                except Exception:
                    pass

    def timeit(self, number: int = 1000) -> Measurement:
        n = int(number)
        if n < 1:
            raise _ffi.FireError(f"Timer.timeit number must be >= 1, got {n}", code="INVALID_ARGUMENT")
        return Measurement(n, [self._run_with_threads(lambda: float(self._timer.timeit(number=n)))], self._task_spec)

    def blocked_autorange(self, callback: Callable[[int, float], None] | None = None, min_run_time: float = 0.2) -> Measurement:
        min_rt = float(min_run_time)
        if min_rt < 0:
            raise _ffi.FireError(f"min_run_time must be >= 0, got {min_rt}", code="INVALID_ARGUMENT")

        def _measure() -> Measurement:
            number, target_block = 1, (max(min_rt / 100.0, 1e-4) if min_rt > 0 else 0.0)
            while True:
                t = float(self._timer.timeit(number=number))
                if target_block <= 0.0 or t >= target_block or number >= 10_000_000:
                    break
                number *= max(2, min(10, int(target_block / t) if t > 0 else 10))
            raw_times, total = [], 0.0
            for _ in range(10_000):
                dt = float(self._timer.timeit(number=number))
                raw_times.append(dt)
                total += dt
                if callback is not None: callback(number, dt)
                if total >= min_rt: break
            return Measurement(number, raw_times, self._task_spec)

        return self._run_with_threads(_measure)


class Compare:
    """Formats a group of `Measurement`s into an aligned ASCII comparison table."""

    def __init__(self, results: Sequence[Measurement]) -> None:
        self._results: list[Measurement] = []
        for r in results:
            if not isinstance(r, Measurement):
                raise _ffi.FireError(f"Compare expects Measurement items, got {type(r).__name__}", code="INVALID_ARGUMENT")
            self._results.append(r)

    def trim_significant_figures(self) -> Compare: return self
    def colorize(self, rowwise: bool = False) -> Compare: _ = rowwise; return self
    def highlight_warnings(self) -> Compare: return self

    def __str__(self) -> str:
        if not self._results:
            return "(no benchmark measurements)"
        groups: dict[str, list[Measurement]] = {}
        for m in self._results:
            groups.setdefault(m.title, []).append(m)
        sections: list[str] = []
        for title, items in groups.items():
            cols: list[str] = list(dict.fromkeys(m.description or m.task_spec.stmt for m in items))
            rows: dict[tuple[str, int], dict[str, Measurement]] = {}
            for m in items:
                rows.setdefault((m.sub_label or "", m.num_threads), {})[m.description or m.task_spec.stmt] = m
            unit, scale = _select_time_unit(min(m.median for m in items))
            col_w = [max(len(c), 8) for c in cols]
            row_w = max([len(f"{sub} ({nt}t)" if sub else f"({nt}t)") for sub, nt in rows] + [len(title), 12])
            header = f"[ {title} ]"
            sep = "-" * max(len(header), row_w + 3 + sum(w + 3 for w in col_w))
            lines = [header, sep, f"{'':<{row_w}} | " + " | ".join(f"{c:>{w}}" for c, w in zip(cols, col_w)), sep]
            for (sub, nt), cmap in rows.items():
                lbl = f"{sub} ({nt}t)" if sub else f"({nt}t)"
                vals = [f"{cmap[c].median / scale:>{w}.2f}" if c in cmap else f"{'-':>{w}}" for c, w in zip(cols, col_w)]
                lines.append(f"{lbl:<{row_w}} | " + " | ".join(vals))
            lines.append(f"Times are in {unit}.")
            sections.append("\n".join(lines))
        return "\n\n".join(sections)

    def print(self) -> None: print(str(self))


# ============================================================================
# 2. Strict Safetensors-Only `fire.hub`
# ============================================================================

_HUB_DIR: str | None = None
_HASH_RE = re.compile(r"-([a-fA-F0-9]{8,})\.safetensors$")
_ALLOWED_SCHEMES: frozenset[str] = frozenset({"https", "http", "file"})
_FORBIDDEN_PICKLE_EXTS: frozenset[str] = frozenset({
    ".pt", ".pth", ".bin", ".pkl", ".pickle", ".tar", ".tgz", ".gz", ".zip", ".ckpt", ".npy", ".npz",
})
_MANIFEST_NAME = "fire_hub_manifest.json"


def get_dir() -> str:
    """Returns the Fire Hub cache directory (`torch.hub.get_dir`)."""
    if _HUB_DIR is not None: return _HUB_DIR
    env_dir = os.environ.get("FIRE_HUB_DIR") or os.environ.get("FIRE_HOME")
    return os.path.expanduser(env_dir) if env_dir else os.path.join(os.path.expanduser("~"), ".cache", "fire", "hub")


def set_dir(d: str | Path) -> None:
    """Overrides the Fire Hub cache directory (`torch.hub.set_dir`)."""
    global _HUB_DIR
    s = str(d).strip()
    if not s:
        raise _ffi.FireError("fire.hub.set_dir requires a non-empty directory path", code="INVALID_ARGUMENT")
    _HUB_DIR = os.path.expanduser(s)


def _validate_url(url: str) -> urllib.parse.ParseResult:
    parsed = urllib.parse.urlparse(str(url))
    if parsed.scheme.lower() not in _ALLOWED_SCHEMES:
        raise _ffi.FireError(f"fire.hub only supports http(s):// and file:// URLs, got '{parsed.scheme}'", code="INVALID_ARGUMENT")
    return parsed


def _require_safetensors_name(name: str, ctx: str) -> str:
    low = name.lower()
    if any(s in _FORBIDDEN_PICKLE_EXTS for s in Path(low).suffixes) or not low.endswith(".safetensors"):
        raise _ffi.FireError(
            f"{ctx}: only '.safetensors' files are supported (rejected '{name}' to prevent arbitrary pickle RCE)",
            code="UNSUPPORTED_FORMAT",
        )
    return name


def _verify_safetensors_header(path: Path) -> None:
    size = path.stat().st_size
    if size < 10:
        raise _ffi.FireError(f"Invalid safetensors file '{path.name}' (too small)", code="UNSUPPORTED_FORMAT")
    with open(path, "rb") as fh:
        prefix = fh.read(9)
    if prefix.startswith((b"PK\x03\x04", b"\x80\x02", b"\x80\x03", b"\x80\x04", b"\x80\x05")):
        raise _ffi.FireError(f"Rejected '{path.name}': detected pickle/zip archive instead of Safetensors", code="UNSUPPORTED_FORMAT")
    header_len = struct.unpack("<Q", prefix[:8])[0]
    if header_len < 2 or header_len > size - 8 or prefix[8:9] != b"{":
        raise _ffi.FireError(f"Rejected '{path.name}': missing valid Safetensors JSON header", code="UNSUPPORTED_FORMAT")


def download_url_to_file(url: str, dst: str | Path, hash_prefix: str | None = None, progress: bool = True) -> None:
    """Downloads `url` atomically to `dst` with optional SHA-256 `hash_prefix` verification."""
    _ = progress
    _validate_url(url)
    dst_path = Path(dst)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=str(dst_path.parent), prefix=".fire_hub_", suffix=".tmp", delete=False) as tf:
            tmp_path, sha = Path(tf.name), hashlib.sha256()
            with urllib.request.urlopen(url) as resp:
                while (chunk := resp.read(65536)):
                    tf.write(chunk)
                    sha.update(chunk)
        digest = sha.hexdigest()
        if hash_prefix is not None and not digest.startswith(hash_prefix.lower()):
            raise _ffi.FireError(f'invalid hash value (expected "{hash_prefix}", got "{digest}")', code="IO_ERROR")
        os.replace(tmp_path, dst_path)
        tmp_path = None
    except _ffi.FireError:
        raise
    except Exception as exc:
        raise _ffi.FireError(f"download_url_to_file failed for '{url}': {exc}", code="IO_ERROR") from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            try: tmp_path.unlink()
            except OSError: pass


def load_state_dict_from_url(
    url: str, model_dir: str | Path | None = None, map_location: str | Callable[[Tensor, str], Tensor] | None = None,
    progress: bool = True, check_hash: bool = False, file_name: str | None = None, weights_only: bool = True,
) -> dict[str, Tensor]:
    """Downloads/caches and loads a `.safetensors` state dict (strictly rejects pickle/non-safetensors)."""
    _ = weights_only
    parsed = _validate_url(url)
    url_basename = Path(urllib.parse.unquote(parsed.path)).name
    if url_basename and Path(url_basename).suffix:
        _require_safetensors_name(url_basename, "fire.hub.load_state_dict_from_url")
    fname = file_name if file_name is not None else url_basename
    if not fname or Path(fname).name != fname or ".." in fname:
        raise _ffi.FireError(f"Invalid hub checkpoint filename '{fname}'", code="INVALID_ARGUMENT")
    _require_safetensors_name(fname, "fire.hub.load_state_dict_from_url")

    cache_dir = Path(model_dir) if model_dir is not None else (Path(get_dir()) / "checkpoints")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached_file = cache_dir / fname
    fresh = not cached_file.is_file()
    if fresh:
        m = _HASH_RE.search(fname) if check_hash else None
        download_url_to_file(url, cached_file, hash_prefix=(m.group(1) if m else None), progress=progress)
    try:
        _verify_safetensors_header(cached_file)
    except BaseException:
        if fresh:
            cached_file.unlink(missing_ok=True)
        raise
    sd = safetensors.load_file(cached_file, device=(map_location if isinstance(map_location, str) else "cpu"))
    return {k: map_location(v, "cpu") for k, v in sd.items()} if callable(map_location) else sd


def _read_safe_local_manifest(repo_or_dir: str | Path, op: str) -> tuple[Path, dict[str, Any]]:
    p = Path(repo_or_dir)
    manifest_file = p / _MANIFEST_NAME
    if p.is_dir() and manifest_file.is_file():
        try: data = json.loads(manifest_file.read_text(encoding="utf-8"))
        except Exception as exc: raise _ffi.FireError(f"{op}: invalid '{_MANIFEST_NAME}': {exc}", code="IO_ERROR") from exc
        if not isinstance(data, dict) or not isinstance(data.get("models"), dict):
            raise _ffi.FireError(f"{op}: '{_MANIFEST_NAME}' must contain a 'models' object", code="INVALID_ARGUMENT")
        return (p.resolve(), data["models"])
    raise _ffi.FireError(
        f"{op}: refusing untrusted remote/Python hubconf execution for '{repo_or_dir}' to prevent RCE; "
        f"provide a local directory containing '{_MANIFEST_NAME}' or use load_state_dict_from_url() with '.safetensors' weights",
        code="SECURITY_ERROR",
    )


def hub_list(github: str | Path, force_reload: bool = False, skip_validation: bool = False, trust_repo: Any = None, verbose: bool = True) -> list[str]:
    _ = (force_reload, skip_validation, trust_repo, verbose)
    _, models = _read_safe_local_manifest(github, "fire.hub.list")
    return sorted(str(k) for k in models)


def hub_help(github: str | Path, model: str, force_reload: bool = False, skip_validation: bool = False, trust_repo: Any = None) -> str:
    _ = (force_reload, skip_validation, trust_repo)
    _, models = _read_safe_local_manifest(github, "fire.hub.help")
    if model not in models:
        raise _ffi.FireError(f"fire.hub.help: unknown model '{model}'", code="INVALID_ARGUMENT")
    return str(models[model].get("help", "")) if isinstance(models[model], dict) else ""


def hub_load(
    repo_or_dir: str | Path, model: str, *args: Any, source: str = "github", trust_repo: Any = None,
    force_reload: bool = False, verbose: bool = True, skip_validation: bool = False, **kwargs: Any,
) -> dict[str, Tensor]:
    _ = (args, trust_repo, force_reload, verbose, skip_validation)
    if source not in ("local", "github"):
        raise _ffi.FireError(f"fire.hub.load: unsupported source '{source}'", code="INVALID_ARGUMENT")
    if source == "github" and not (Path(repo_or_dir).is_dir() and (Path(repo_or_dir) / _MANIFEST_NAME).is_file()):
        raise _ffi.FireError(
            f"fire.hub.load: refusing untrusted remote Python execution for '{repo_or_dir}' (source='github') to prevent RCE; "
            f"use source='local' with '{_MANIFEST_NAME}' or load_state_dict_from_url() with '.safetensors' weights",
            code="SECURITY_ERROR",
        )
    root, models = _read_safe_local_manifest(repo_or_dir, "fire.hub.load")
    if model not in models or not isinstance(models[model], dict):
        raise _ffi.FireError(f"fire.hub.load: unknown model '{model}'", code="INVALID_ARGUMENT")
    entry, map_loc = models[model], kwargs.get("map_location")
    if "weights" in entry:
        rel = str(entry["weights"])
        _require_safetensors_name(rel, "fire.hub.load")
        wpath = (root / rel).resolve()
        if not wpath.is_relative_to(root):
            raise _ffi.FireError(f"fire.hub.load: weight path escapes manifest directory: '{rel}'", code="SECURITY_ERROR")
        if not wpath.is_file():
            raise _ffi.FireError(f"fire.hub.load: weight file not found: '{rel}'", code="IO_ERROR")
        _verify_safetensors_header(wpath)
        sd = safetensors.load_file(wpath, device=(map_loc if isinstance(map_loc, str) else "cpu"))
        return {k: map_loc(v, "cpu") for k, v in sd.items()} if callable(map_loc) else sd
    if "url" in entry:
        return load_state_dict_from_url(str(entry["url"]), map_location=map_loc)
    raise _ffi.FireError(f"fire.hub.load: manifest entry '{model}' missing 'weights' or 'url'", code="INVALID_ARGUMENT")


def attach_bench_hub_wave14(fire_mod: Any) -> None:
    """Attaches `fire.utils.benchmark` and `fire.hub` and registers both in `sys.modules`."""
    utils_mod = getattr(fire_mod, "utils", None) or sys.modules.get("fire.utils") or ModuleType("fire.utils")
    if not hasattr(utils_mod, "__path__"): utils_mod.__path__ = []
    bench_mod = ModuleType("fire.utils.benchmark")
    for k in ("TaskSpec", "Measurement", "Timer", "Compare"):
        setattr(bench_mod, k, globals()[k])
    bench_mod.__all__ = ["TaskSpec", "Measurement", "Timer", "Compare"]  # type: ignore[attr-defined]
    utils_mod.benchmark = bench_mod  # type: ignore[attr-defined]
    fire_mod.utils = utils_mod
    sys.modules["fire.utils"], sys.modules["fire.utils.benchmark"] = utils_mod, bench_mod

    hub_mod = ModuleType("fire.hub")
    hub_exports: dict[str, Any] = {
        "get_dir": get_dir, "set_dir": set_dir, "download_url_to_file": download_url_to_file,
        "load_state_dict_from_url": load_state_dict_from_url, "list": hub_list, "help": hub_help, "load": hub_load,
    }
    for k, v in hub_exports.items():
        setattr(hub_mod, k, v)
    hub_mod.__all__ = list(hub_exports.keys())  # type: ignore[attr-defined]
    fire_mod.hub = hub_mod
    sys.modules["fire.hub"] = hub_mod
    if hasattr(fire_mod, "__all__") and "hub" not in fire_mod.__all__:
        fire_mod.__all__.append("hub")


__all__ = [
    "TaskSpec", "Measurement", "Timer", "Compare",
    "get_dir", "set_dir", "download_url_to_file", "load_state_dict_from_url",
    "hub_list", "hub_help", "hub_load", "attach_bench_hub_wave14",
]
