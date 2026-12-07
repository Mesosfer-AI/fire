"""Hierarchical profiler, dynamic-shape `ExportedProgram`, and binary ONNX wire exporter."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
from ctypes import c_char_p, c_uint8, c_uint64, c_void_p
from dataclasses import dataclass
from enum import Enum
import json
import os
from pathlib import Path
import threading
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import _ffi, memory
from .compile import Graph
from .tensor import Tensor


# ============================================================================
# Hierarchical Profiler (`fire.profiler`)
# ============================================================================

_TLS = threading.local()


def _session_stack() -> list[ProfileSession]:
    stack = getattr(_TLS, "sessions", None)
    if stack is None:
        stack = []
        _TLS.sessions = stack
    return stack


class ProfilerAction(Enum):
    """Profiler step state transitions matching `torch.profiler.ProfilerAction`."""

    NONE = 0
    WARMUP = 1
    RECORD = 2
    RECORD_AND_SAVE = 3


def _check_schedule_int(val: Any, name: str, *, min_val: int = 0) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
        cmp_str = f">= {min_val}" if min_val == 0 else f"> {min_val - 1}"
        raise ValueError(f"Profiler schedule '{name}' must be an int {cmp_str}, got {val!r}")
    return int(val)


def schedule(
    *,
    wait: int,
    warmup: int,
    active: int,
    repeat: int = 0,
    skip_first: int = 0,
    skip_first_wait: int = 0,
) -> Callable[[int], ProfilerAction]:
    """Returns a step-to-`ProfilerAction` schedule matching `torch.profiler.schedule`."""
    w = _check_schedule_int(wait, "wait", min_val=0)
    wu = _check_schedule_int(warmup, "warmup", min_val=0)
    act = _check_schedule_int(active, "active", min_val=1)
    rep = _check_schedule_int(repeat, "repeat", min_val=0)
    sf = _check_schedule_int(skip_first, "skip_first", min_val=0)
    sfw = _check_schedule_int(skip_first_wait, "skip_first_wait", min_val=0)
    cycle_len = w + wu + act

    def _schedule_fn(step: int) -> ProfilerAction:
        s = _check_schedule_int(step, "step", min_val=0)
        if s < sf:
            return ProfilerAction.NONE
        adj = s - sf + (w if sfw != 0 else 0)
        if rep > 0 and adj >= rep * cycle_len:
            return ProfilerAction.NONE
        mod_step = adj % cycle_len
        if mod_step < w:
            return ProfilerAction.NONE
        if mod_step < w + wu:
            return ProfilerAction.WARMUP
        if mod_step < cycle_len - 1:
            return ProfilerAction.RECORD
        return ProfilerAction.RECORD_AND_SAVE

    return _schedule_fn


class ProfileSession:
    """Context manager capturing backend timing, memory deltas, user scopes, and optional schedules."""

    __slots__ = ("_handle", "_stopped", "_trace_json", "_schedule", "_on_trace_ready", "_step_num", "_current_action")

    def __init__(
        self,
        *,
        schedule: Callable[[int], ProfilerAction] | None = None,
        on_trace_ready: Callable[[ProfileSession], Any] | None = None,
    ) -> None:
        self._schedule, self._on_trace_ready, self._step_num = schedule, on_trace_ready, 0
        self._current_action: ProfilerAction = schedule(0) if schedule is not None else ProfilerAction.RECORD
        self._handle, self._stopped, self._trace_json = 0, True, None
        if self._is_recording():
            self._start_native()

    def _is_recording(self) -> bool:
        return self._current_action in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE)

    def _start_native(self) -> None:
        self._free_native()
        self._handle = _ffi.check_handle(_ffi.get_lib().fire_profiler_start())
        self._stopped, self._trace_json = False, None

    def _free_native(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_profiler_free(h)
            except Exception:
                pass

    def __del__(self) -> None: self._free_native()
    @property
    def step_num(self) -> int: return self._step_num
    @property
    def current_action(self) -> ProfilerAction: return self._current_action

    def __enter__(self) -> ProfileSession:
        _session_stack().append(self)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        stack = _session_stack()
        if stack and stack[-1] is self:
            stack.pop()
        elif self in stack:
            stack.remove(self)
        if self._handle != 0 and not self._stopped:
            self.stop()
            if self._schedule is None and self._on_trace_ready is not None:
                self._on_trace_ready(self)

    def step(self) -> ProfilerAction:
        """Signals completion of the current profiled step, advancing any configured schedule."""
        prev = self._current_action
        if prev == ProfilerAction.RECORD_AND_SAVE:
            if self._handle != 0 and not self._stopped:
                self.stop()
            if self._on_trace_ready is not None:
                self._on_trace_ready(self)
        self._step_num += 1
        if self._schedule is None:
            return self._current_action
        nxt = self._schedule(self._step_num)
        self._current_action = nxt
        if nxt in (ProfilerAction.RECORD, ProfilerAction.RECORD_AND_SAVE):
            if prev != ProfilerAction.RECORD or self._handle == 0 or self._stopped:
                self._start_native()
        elif self._handle != 0 and not self._stopped:
            self.stop()
        return nxt

    def record_scope(self, name: str, duration_us: int, memory_bytes: int = 0) -> None:
        if self._handle == 0 or self._stopped or not self._is_recording():
            return
        _ffi.check_status(
            _ffi.get_lib().fire_profiler_record_scope(
                self._handle, name.encode("utf-8"), max(0, int(duration_us)), max(0, int(memory_bytes))
            )
        )

    def stop(self) -> str:
        if self._handle == 0:
            self._stopped = True
            self._trace_json = self._trace_json or '{"traceEvents": []}'
            return self._trace_json
        if not self._stopped:
            self._trace_json = _ffi.take_owned_string(_ffi.get_lib().fire_profiler_stop_and_json(self._handle))
            self._stopped = True
        assert self._trace_json is not None
        return self._trace_json

    def chrome_trace_json(self) -> str:
        return self.stop() if not self._stopped else (self._trace_json or '{"traceEvents": []}')

    def export_chrome_trace(self, path: str | Path) -> None:
        Path(path).write_text(self.chrome_trace_json(), encoding="utf-8")

    def summary(self) -> dict[str, Any]:
        return {"rows": [], "table": ""} if self._handle == 0 else _ffi.take_json_string(_ffi.get_lib().fire_profiler_summary_json(self._handle))

    def key_averages(self) -> list[dict[str, Any]]: return list(self.summary().get("rows", []))
    def table(self) -> str: return str(self.summary().get("table", ""))


def profile(
    *,
    schedule: Callable[[int], ProfilerAction] | None = None,
    on_trace_ready: Callable[[ProfileSession], Any] | None = None,
) -> ProfileSession:
    """Creates and starts a `ProfileSession` context manager (`with fire.profiler.profile() as p:`)."""
    return ProfileSession(schedule=schedule, on_trace_ready=on_trace_ready)


@contextmanager
def record_function(name: str) -> Iterator[None]:
    """Records a named user timing/memory scope into the active `ProfileSession`, if any."""
    stack = _session_stack()
    active = stack[-1] if stack else None
    if active is None or not active._is_recording():
        yield
        return
    t0 = time.perf_counter_ns()
    try:
        mem0 = int(memory.memory_stats("cpu").get("active_bytes", 0))
    except Exception:
        mem0 = 0
    try:
        yield
    finally:
        dur_us = max(0, (time.perf_counter_ns() - t0) // 1000)
        try:
            mem1 = int(memory.memory_stats("cpu").get("active_bytes", 0))
        except Exception:
            mem1 = mem0
        active.record_scope(name, dur_us, max(0, mem1 - mem0))


# ============================================================================
# Dynamic-Shape ExportedProgram & Binary ONNX Wire Exporter (`fire.export` / `fire.onnx`)
# ============================================================================

@dataclass(frozen=True)
class Dim:
    """Named dynamic dimension descriptor matching `torch.export.Dim`."""

    name: str
    min: int = 0
    max: int = (1 << 31) - 1


@dataclass(frozen=True)
class DimConstraint:
    """Inclusive runtime bounds constraint `[min, max]` on an input axis."""

    input_index: int
    dim: int
    name: str
    min: int
    max: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_index": int(self.input_index),
            "dim": int(self.dim),
            "name": str(self.name),
            "min": int(self.min),
            "max": int(self.max),
        }


@dataclass(frozen=True)
class TensorSpec:
    """Named input/output tensor signature carrying static or symbolic dimensions."""

    name: str
    shape: Sequence[int | str | Dim]
    dtype: str = "f32"

    def to_dict(self) -> dict[str, Any]:
        dims: list[int | str] = []
        for d in self.shape:
            if isinstance(d, Dim):
                dims.append(d.name)
            elif isinstance(d, str):
                dims.append(d)
            else:
                dims.append(int(d))
        return {"name": str(self.name), "shape": dims, "dtype": str(self.dtype)}


class ExportedProgram:
    """Self-contained exported graph + lifted parameters + dynamic shape constraints."""

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None:
        self._handle = _ffi.check_handle(handle)

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_exported_program_free(h)
            except Exception:
                pass

    @property
    def handle(self) -> int:
        return self._handle

    def run(self, *inputs: Tensor, max_outputs: int = 16) -> list[Tensor]:
        in_arr, in_count = _ffi.handle_array([t.handle for t in inputs])
        cap = max(1, int(max_outputs))
        out_buf = (c_uint64 * cap)()
        n_out = _ffi.check_nonneg(
            _ffi.get_lib().fire_exported_program_run(self._handle, in_arr, in_count, out_buf, cap)
        )
        return [Tensor(int(out_buf[i])) for i in range(n_out)]

    def __call__(self, *inputs: Tensor) -> Tensor | list[Tensor]:
        outs = self.run(*inputs)
        return outs[0] if len(outs) == 1 else outs

    def save(self, dir_path: str | Path) -> None:
        _ffi.check_status(_ffi.get_lib().fire_exported_program_save(self._handle, os.fsencode(str(dir_path))))

    save_bundle = save

    @classmethod
    def load(cls, dir_path: str | Path, *, device: str = "cpu") -> ExportedProgram:
        h = _ffi.get_lib().fire_exported_program_load(os.fsencode(str(dir_path)), _ffi.parse_device(device))
        return cls(h)

    def export_onnx(self, opset: int = 18) -> bytes:
        return export_onnx(self, opset=opset)

    def export_onnx_file(self, file_path: str | Path, opset: int = 18) -> None:
        export_onnx_file(self, file_path, opset=opset)


def export_program(
    graph: Graph,
    output_id: int | None = None,
    params: Mapping[str, Tensor] | Sequence[tuple[str, Tensor]] = (),
    user_input_specs: Sequence[TensorSpec | Mapping[str, Any]] = (),
    constraints: Sequence[DimConstraint | Mapping[str, Any]] = (),
) -> ExportedProgram:
    """Consumes `graph` and builds a validated dynamic-shape `ExportedProgram`."""
    if graph._handle == 0:
        raise _ffi.FireError("Graph has already been compiled, exported, or freed", code="INVALID_ARGUMENT")
    out_node = graph._last_node if output_id is None else int(output_id)
    if out_node is None:
        raise _ffi.FireError("Cannot export an empty graph", code="INVALID_ARGUMENT")

    param_items = list(params.items()) if isinstance(params, Mapping) else list(params)
    num_params = len(param_items)
    encoded_names = [str(name).encode("utf-8") for name, _ in param_items]
    name_arr = (c_char_p * num_params)(*encoded_names) if num_params > 0 else None
    handle_arr, _ = _ffi.handle_array([t.handle for _, t in param_items])

    spec_dicts: list[dict[str, Any]] = []
    inferred_constraints: list[dict[str, Any]] = []
    explicit_keys: set[tuple[int, int]] = set()
    constraint_dicts: list[dict[str, Any]] = []
    for c in constraints:
        cd = c.to_dict() if isinstance(c, DimConstraint) else dict(c)
        constraint_dicts.append(cd)
        explicit_keys.add((int(cd["input_index"]), int(cd["dim"])))

    for idx, sp in enumerate(user_input_specs):
        if isinstance(sp, TensorSpec):
            spec_dicts.append(sp.to_dict())
            for axis, d in enumerate(sp.shape):
                if isinstance(d, Dim) and (idx, axis) not in explicit_keys:
                    inferred_constraints.append(
                        DimConstraint(idx, axis, d.name, d.min, d.max).to_dict()
                    )
        else:
            spec_dicts.append(dict(sp))

    specs_bytes = json.dumps(spec_dicts).encode("utf-8")
    all_constraints = constraint_dicts + inferred_constraints
    constraints_bytes = json.dumps(all_constraints).encode("utf-8") if all_constraints else None

    h = _ffi.get_lib().fire_export_program(
        graph._handle, out_node, name_arr, handle_arr, num_params, specs_bytes, constraints_bytes
    )
    if h != 0:
        graph._handle = 0
    return ExportedProgram(h)


def export_onnx(program: ExportedProgram, opset: int = 18) -> bytes:
    """Exports `program` to raw ONNX `ModelProto` binary protobuf bytes."""
    lib = _ffi.get_lib()
    blob_h = _ffi.check_handle(lib.fire_export_onnx_to_blob(program.handle, int(opset)))
    try:
        nbytes = _ffi.check_nonneg(lib.fire_blob_len(blob_h))
        if nbytes == 0:
            return b""
        buf = bytearray(nbytes)
        raw_arr = (c_uint8 * nbytes).from_buffer(buf)
        _ffi.check_status(lib.fire_blob_copy(blob_h, c_void_p(ctypes.addressof(raw_arr)), nbytes))
        return bytes(buf)
    finally:
        lib.fire_blob_free(blob_h)


def export_onnx_file(program: ExportedProgram, file_path: str | Path, opset: int = 18) -> None:
    """Exports `program` directly to an `.onnx` binary protobuf file on disk."""
    _ffi.check_status(
        _ffi.get_lib().fire_export_onnx_file(program.handle, os.fsencode(str(file_path)), int(opset))
    )


def inspect_onnx(data_or_path: bytes | bytearray | memoryview | str | Path) -> dict[str, Any]:
    """Parses and structurally inspects ONNX `ModelProto` bytes (or an `.onnx` file path)."""
    if isinstance(data_or_path, (str, Path)):
        raw = Path(data_or_path).read_bytes()
    else:
        raw = data_or_path if isinstance(data_or_path, bytes) else bytes(data_or_path)
    ptr = ctypes.cast(c_char_p(raw), c_void_p) if raw else None
    return _ffi.take_json_string(_ffi.get_lib().fire_inspect_onnx_bytes(ptr, len(raw)))


__all__ = [
    "ProfilerAction", "schedule", "ProfileSession", "profile", "record_function",
    "Dim", "DimConstraint", "TensorSpec", "ExportedProgram",
    "export_program", "export_onnx", "export_onnx_file", "inspect_onnx",
]
