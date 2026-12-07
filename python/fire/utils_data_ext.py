"""Wave 13 `fire.utils.data` extensions: native Rust samplers, `ChainDataset`, `StackDataset`, `WorkerInfo`, `default_convert`."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from ctypes import c_double, c_size_t
import threading
from typing import Any

from . import _ffi, _ffi_longtail_sys as _sys_ffi
from .tensor import Generator, Tensor, tensor
from .utils_data import Dataset, IterableDataset, Sampler

_GAMMA: int = 0x9E3779B97F4A7C15
_MASK64: int = 0xFFFFFFFFFFFFFFFF
_WORKER_TLS = threading.local()


def _lib() -> Any:
    return _sys_ffi.get_lib()


def _next_gen_seed(gen: Generator) -> int:
    state = (int(gen.get_state()) + _GAMMA) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    eff_seed = (z ^ (z >> 31)) & _MASK64
    gen.set_state(state)
    return eff_seed


# ============================================================================
# Native Rust-Backed Samplers
# ============================================================================

class DistributedSampler(Sampler):
    """Partitions dataset indices across distributed replicas (`torch.utils.data.distributed.DistributedSampler`)."""

    def __init__(
        self,
        dataset: Any,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        super().__init__(dataset)
        if num_replicas is None or rank is None:
            from . import distributed as dist
            if not dist.is_initialized():
                raise _ffi.FireError(
                    "DistributedSampler requires an initialized distributed process group when num_replicas or rank is None",
                    code="INVALID_ARGUMENT",
                )
            if num_replicas is None:
                num_replicas = dist.get_world_size()
            if rank is None:
                rank = dist.get_rank()

        ds_len = _ffi.check_size_t(len(dataset), "dataset_len")
        n_rep = _ffi.check_size_t(num_replicas, "num_replicas")
        r = _ffi.check_size_t(rank, "rank")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise _ffi.FireError(f"DistributedSampler seed must be an int, got {type(seed).__name__}", code="INVALID_ARGUMENT")

        lib = _lib()
        self._handle: int = _ffi.check_handle(
            lib.fire_dist_sampler_new(ds_len, n_rep, r, int(bool(shuffle)), int(seed) & _MASK64, int(bool(drop_last)))
        )
        self.dataset = dataset
        self.num_replicas = n_rep
        self.rank = r
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        self.epoch = 0
        self.num_samples = _ffi.check_nonneg(lib.fire_dist_sampler_num_samples(self._handle))
        self.total_size = _ffi.check_nonneg(lib.fire_dist_sampler_total_size(self._handle))

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _lib().fire_dist_sampler_free(h)
            except Exception:
                pass

    def set_epoch(self, epoch: int) -> None:
        """Sets the epoch counter controlling deterministic cross-rank shuffling."""
        ep = _ffi.check_size_t(epoch, "epoch")
        _ffi.check_status(_lib().fire_dist_sampler_set_epoch(self._handle, ep))
        self.epoch = ep

    def __len__(self) -> int:
        return _ffi.check_nonneg(_lib().fire_dist_sampler_num_samples(self._handle))

    def __iter__(self) -> Iterator[int]:
        n = len(self)
        if n == 0:
            return iter(())
        buf = (c_size_t * n)()
        got = _ffi.check_nonneg(_lib().fire_dist_sampler_sample(self._handle, buf, n))
        return iter([int(buf[i]) for i in range(got)])


class WeightedRandomSampler(Sampler):
    """Samples indices with probability proportional to non-negative `weights` (`torch.utils.data.WeightedRandomSampler`)."""

    def __init__(
        self,
        weights: Tensor | Sequence[float] | Iterable[float],
        num_samples: int,
        replacement: bool = True,
        generator: Generator | int | None = None,
    ) -> None:
        super().__init__(None)
        raw = (weights.reshape(-1).tolist() if weights.ndim > 0 else [weights.item()]) if isinstance(weights, Tensor) else list(weights)
        w_list = [float(w) for w in raw]
        ns = _ffi.check_size_t(num_samples, "num_samples")
        if isinstance(generator, int) and not isinstance(generator, bool):
            gen: Generator | None = Generator(generator)
        elif generator is None or isinstance(generator, Generator):
            gen = generator
        else:
            raise _ffi.FireError(
                f"WeightedRandomSampler generator must be Generator, int, or None, got {type(generator).__name__}",
                code="INVALID_ARGUMENT",
            )
        w_arr = (c_double * len(w_list))(*w_list) if w_list else None
        base_seed = int(gen.initial_seed()) & _MASK64 if gen is not None else 0
        self._handle: int = _ffi.check_handle(
            _lib().fire_weighted_sampler_new(w_arr, len(w_list), ns, int(bool(replacement)), base_seed)
        )
        self.weights = tensor(w_list, dtype="f64")
        self.num_samples = ns
        self.replacement = bool(replacement)
        self.generator = gen

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _lib().fire_weighted_sampler_free(h)
            except Exception:
                pass

    def __len__(self) -> int:
        return self.num_samples

    def __iter__(self) -> Iterator[int]:
        n = self.num_samples
        if n == 0:
            return iter(())
        has_seed, draw_seed = (1, _next_gen_seed(self.generator)) if self.generator is not None else (0, 0)
        buf = (c_size_t * n)()
        got = _ffi.check_nonneg(_lib().fire_weighted_sampler_sample(self._handle, has_seed, draw_seed, buf, n))
        return iter([int(buf[i]) for i in range(got)])


# ============================================================================
# Composable Dataset Wrappers, WorkerInfo & default_convert
# ============================================================================

class ChainDataset(IterableDataset):
    """Chains multiple `IterableDataset`s sequentially (`torch.utils.data.ChainDataset`)."""

    def __init__(self, datasets: Iterable[IterableDataset]) -> None:
        self.datasets = list(datasets)

    def __iter__(self) -> Iterator[Any]:
        for d in self.datasets:
            if not isinstance(d, IterableDataset):
                raise ValueError(f"ChainDataset only supports IterableDataset, got {type(d).__name__}")
            yield from d

    def __len__(self) -> int:
        total = 0
        for d in self.datasets:
            if not isinstance(d, IterableDataset):
                raise ValueError(f"ChainDataset only supports IterableDataset, got {type(d).__name__}")
            total += len(d)  # type: ignore[arg-type]
        return total


class StackDataset(Dataset):
    """Stacks aligned datasets into tuples or dicts (`torch.utils.data.StackDataset`)."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args and kwargs:
            raise ValueError("StackDataset accepts either positional or keyword dataset arguments, not both")
        if not args and not kwargs:
            raise ValueError("StackDataset requires at least one dataset")
        if args:
            first_len = len(args[0])
            if any(len(d) != first_len for d in args[1:]):
                raise ValueError("Size mismatch between datasets")
            self.datasets: tuple[Any, ...] | dict[str, Any] = tuple(args)
            self._len = first_len
        else:
            vals = list(kwargs.values())
            first_len = len(vals[0])
            if any(len(d) != first_len for d in vals[1:]):
                raise ValueError("Size mismatch between datasets")
            self.datasets = dict(kwargs)
            self._len = first_len

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: Any) -> Any:
        if isinstance(self.datasets, dict):
            return {k: d[index] for k, d in self.datasets.items()}
        return tuple(d[index] for d in self.datasets)


class WorkerInfo:
    """Metadata describing the current `DataLoader` worker (`torch.utils.data.WorkerInfo`)."""

    def __init__(self, id: int, num_workers: int, seed: int, dataset: Any, **kwargs: Any) -> None:
        self.id = int(id)
        self.num_workers = int(num_workers)
        self.seed = int(seed)
        self.dataset = dataset
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __repr__(self) -> str:
        return f"WorkerInfo(id={self.id}, num_workers={self.num_workers}, seed={self.seed})"


def get_worker_info() -> WorkerInfo | None:
    """Returns the active thread's `WorkerInfo`, or `None` on the main process/thread."""
    return getattr(_WORKER_TLS, "info", None)


def _set_worker_info(info: WorkerInfo | None) -> None:
    _WORKER_TLS.info = info


def default_convert(data: Any) -> Any:
    """Converts array-like leaves into Fire `Tensor`s recursively while preserving container structure."""
    if isinstance(data, Tensor) or data is None or isinstance(data, (int, float, bool, str, bytes)):
        return data
    if hasattr(data, "__array__"):
        from .dlpack import from_numpy
        try:
            return from_numpy(data)
        except Exception:
            return tensor(data.tolist())
    elem_type = type(data)
    if isinstance(data, Mapping):
        converted = {k: default_convert(v) for k, v in data.items()}
        try:
            return elem_type(converted)
        except TypeError:
            return converted
    if isinstance(data, tuple):
        items = [default_convert(v) for v in data]
        if hasattr(data, "_fields"):
            return elem_type(*items)
        # Intentional parity with PyTorch 2.14.1: non-namedtuple Sequence (incl. tuple) converts to list.
        return items
    if isinstance(data, list):
        return [default_convert(v) for v in data]
    return data


__all__ = [
    "DistributedSampler", "WeightedRandomSampler",
    "IterableDataset", "ChainDataset", "StackDataset",
    "WorkerInfo", "get_worker_info", "default_convert",
]
