"""PyTorch-compatible `fire.utils.data` dataset utilities, samplers, and collation."""

from __future__ import annotations

import bisect
from collections.abc import Mapping
from itertools import accumulate
import math
import sys
from types import ModuleType
from typing import Any, Callable, Iterable, Iterator, Sequence

from . import _ffi, data as _data, ops, serialization_state
from .data import TensorDataset, TokenBatchLoader
from .tensor import Generator, Tensor, tensor


class Dataset:
    """Base map-style dataset matching `torch.utils.data.Dataset`."""

    def __getitem__(self, index: Any) -> Any:
        raise NotImplementedError

    def __add__(self, other: Dataset) -> ConcatDataset:
        return ConcatDataset([self, other])


class IterableDataset(Dataset):
    """Base iterable-style dataset matching `torch.utils.data.IterableDataset`."""

    def __iter__(self) -> Iterator[Any]:
        raise NotImplementedError

    def __add__(self, other: IterableDataset) -> ChainDataset:  # type: ignore[override]
        return ChainDataset([self, other])


class Sampler:
    """Base index sampler matching `torch.utils.data.Sampler`."""

    def __init__(self, data_source: Any = None) -> None:
        self.data_source = data_source

    def __iter__(self) -> Iterator[int]:
        raise NotImplementedError


class SequentialSampler(Sampler):
    """Samples elements sequentially in order `0 .. len(data_source) - 1`."""

    def __init__(self, data_source: Any) -> None: super().__init__(data_source)
    def __iter__(self) -> Iterator[int]: return iter(range(len(self.data_source)))
    def __len__(self) -> int: return len(self.data_source)


class RandomSampler(Sampler):
    """Samples elements randomly with or without replacement."""

    def __init__(
        self,
        data_source: Any,
        replacement: bool = False,
        num_samples: int | None = None,
        generator: Generator | int | None = None,
    ) -> None:
        super().__init__(data_source)
        self.replacement = bool(replacement)
        self._num_samples = num_samples
        self.generator = Generator(generator) if isinstance(generator, int) and not isinstance(generator, bool) else generator
        if not self.replacement and self._num_samples is not None:
            raise ValueError("With replacement=False, num_samples should not be specified")
        if self.num_samples < 0:
            raise ValueError(f"num_samples should be a non-negative integer, got {self.num_samples}")

    @property
    def num_samples(self) -> int:
        return len(self.data_source) if self._num_samples is None else int(self._num_samples)

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        if n == 0 or self.num_samples == 0:
            return iter(())
        if self.replacement:
            from .tensor import randint
            draws = randint(0, n, (self.num_samples,), dtype="i64", generator=self.generator, device="cpu")
            return iter(int(v) for v in draws.tolist())
        perm = serialization_state.randperm(n, generator=self.generator, device="cpu")
        return iter(int(v) for v in perm.tolist())

    def __len__(self) -> int:
        return self.num_samples


class SubsetRandomSampler(Sampler):
    """Samples elements randomly from a fixed list of `indices` without replacement."""

    def __init__(self, indices: Sequence[int], generator: Generator | int | None = None) -> None:
        super().__init__(None)
        self.indices = [int(i) for i in indices]
        self.generator = Generator(generator) if isinstance(generator, int) and not isinstance(generator, bool) else generator

    def __iter__(self) -> Iterator[int]:
        n = len(self.indices)
        if n == 0: return iter(())
        perm = serialization_state.randperm(n, generator=self.generator, device="cpu").tolist()
        return (self.indices[int(i)] for i in perm)

    def __len__(self) -> int: return len(self.indices)


class BatchSampler(Sampler):
    """Wraps another sampler to yield mini-batches of indices."""

    def __init__(self, sampler: Iterable[int], batch_size: int, drop_last: bool = False) -> None:
        super().__init__(None)
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size should be a positive integer, got {batch_size!r}")
        self.sampler = sampler
        self.batch_size = batch_size
        self.drop_last = bool(drop_last)

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []
        for idx in self.sampler:
            batch.append(int(idx))
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        n = len(self.sampler)  # type: ignore[arg-type]
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


class TokenStreamDataset(Dataset):
    """Map-style causal LM dataset slicing `(inputs, targets)` windows of length `seq_len`."""

    def __init__(self, tokens: Sequence[int], seq_len: int, *, stride: int | None = None, dtype: str = "i64") -> None:
        if seq_len < 1:
            raise ValueError("TokenStreamDataset seq_len must be >= 1")
        self.tokens = [int(t) for t in tokens]
        self.seq_len = int(seq_len)
        self.stride = self.seq_len if stride is None else int(stride)
        if self.stride < 1:
            raise ValueError("TokenStreamDataset stride must be >= 1")
        self.dtype = dtype
        usable = len(self.tokens) - self.seq_len - 1
        self._len = 0 if usable < 0 else (usable // self.stride) + 1

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        idx = index + self._len if index < 0 else index
        if idx < 0 or idx >= self._len:
            raise IndexError(f"TokenStreamDataset index {index} out of range for length {self._len}")
        start = idx * self.stride
        x = tensor(self.tokens[start : start + self.seq_len], dtype=self.dtype)
        y = tensor(self.tokens[start + 1 : start + 1 + self.seq_len], dtype=self.dtype)
        return (x, y)


class Subset(Dataset):
    """Subset of a dataset at specified indices matching `torch.utils.data.Subset`."""

    def __init__(self, dataset: Any, indices: Sequence[int]) -> None:
        self.dataset, self.indices = dataset, list(indices)

    def __getitem__(self, idx: Any) -> Any:
        if isinstance(idx, list): return [self.dataset[self.indices[i]] for i in idx]
        if isinstance(idx, slice): return [self.dataset[i] for i in self.indices[idx]]
        return self.dataset[self.indices[idx]]

    def __len__(self) -> int: return len(self.indices)


class ConcatDataset(Dataset):
    """Dataset concatenating multiple map-style datasets (`torch.utils.data.ConcatDataset`)."""

    @staticmethod
    def cumsum(sequence: Sequence[Any]) -> list[int]:
        r: list[int] = []
        s = 0
        for e in sequence:
            s += len(e)
            r.append(s)
        return r

    def __init__(self, datasets: Iterable[Any]) -> None:
        self.datasets = list(datasets)
        if not self.datasets:
            raise ValueError("datasets should not be an empty iterable")
        for d in self.datasets:
            if isinstance(d, IterableDataset):
                raise ValueError("ConcatDataset does not support IterableDataset")
        self.cumulative_sizes = self.cumsum(self.datasets)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx: int) -> Any:
        total = len(self)
        if idx < 0:
            if -idx > total:
                raise ValueError("absolute value of index should not exceed dataset length")
            idx = total + idx
        if idx >= total:
            raise IndexError(f"ConcatDataset index {idx} out of range for length {total}")
        ds_idx = bisect.bisect_right(self.cumulative_sizes, idx)
        sample_idx = idx if ds_idx == 0 else idx - self.cumulative_sizes[ds_idx - 1]
        return self.datasets[ds_idx][sample_idx]


def random_split(
    dataset: Any,
    lengths: Sequence[int | float],
    generator: Generator | int | None = None,
) -> list[Subset]:
    """Randomly splits a dataset into non-overlapping `Subset`s of integer counts or fractional ratios."""
    total = len(dataset)
    raw = list(lengths)
    if any(x < 0 for x in raw):
        raise ValueError("Split lengths must be non-negative")
    has_float = any(isinstance(x, float) for x in raw)
    if has_float:
        total_frac = sum(float(x) for x in raw)
        if not (
            len(raw) > 0
            and math.isfinite(total_frac)
            and total_frac <= 1.0 + 1e-9
            and math.isclose(total_frac, 1.0, rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise ValueError("Fractional split lengths must sum to 1.0")
        exact = [float(frac) * total for frac in raw]
        subset_lengths = [math.floor(v) for v in exact]
        rem = total - sum(subset_lengths)
        if rem > 0:
            order = sorted(range(len(raw)), key=lambda i: (exact[i] - subset_lengths[i], -i), reverse=True)
            for i in order[:rem]:
                subset_lengths[i] += 1
        elif rem < 0:
            order = sorted(range(len(raw)), key=lambda i: (exact[i] - subset_lengths[i], i))
            for i in order[:-rem]:
                subset_lengths[i] -= 1
    else:
        subset_lengths = [int(x) for x in raw]
        if sum(subset_lengths) != total:
            raise ValueError(
                f"Sum of input lengths ({sum(subset_lengths)}) does not equal dataset length ({total})"
            )
    gen = Generator(generator) if isinstance(generator, int) and not isinstance(generator, bool) else generator
    indices = (
        [int(i) for i in serialization_state.randperm(total, generator=gen, device="cpu").tolist()]
        if total > 0
        else []
    )
    return [Subset(dataset, indices[offset - ln : offset]) for offset, ln in zip(accumulate(subset_lengths), subset_lengths)]


def default_collate(batch: Sequence[Any]) -> Any:
    """Collates a sequence of samples (Tensors, dicts, tuples, lists, scalars) into a batched object."""
    items = list(batch)
    if not items:
        return []
    elem = items[0]
    elem_type = type(elem)
    if isinstance(elem, Tensor):
        return ops.stack(items, dim=0)
    if hasattr(elem, "__array__"):
        return ops.stack([default_convert(x) for x in items], dim=0)
    if isinstance(elem, (bool, int, float)):
        if any(isinstance(x, float) for x in items):
            return tensor(items, dtype="f64")
        if all(isinstance(x, bool) for x in items):
            return tensor(items, dtype="bool")
        return tensor(items, dtype="i64")
    if isinstance(elem, (str, bytes)):
        return items
    if isinstance(elem, Mapping):
        try:
            return elem_type({key: default_collate([d[key] for d in items]) for key in elem})
        except TypeError:
            return {key: default_collate([d[key] for d in items]) for key in elem}
    if isinstance(elem, (tuple, list)):
        if not all(isinstance(x, (tuple, list)) and len(x) == len(elem) for x in items):
            raise RuntimeError("each element in list of batch should be of equal size")
        transposed = [default_collate(samples) for samples in zip(*items)]
        if isinstance(elem, tuple) and hasattr(elem, "_fields"):
            return elem_type(*transposed)
        if isinstance(elem, tuple):
            return tuple(transposed)
        return transposed
    return items


def _pin_memory(obj: Any) -> Any:
    if isinstance(obj, Tensor): return obj.pin_memory() if str(obj.device) == "cpu" else obj
    if isinstance(obj, (str, bytes, bytearray)): return obj
    if isinstance(obj, Mapping):
        pinned = {k: _pin_memory(v) for k, v in obj.items()}
        try: return type(obj)(pinned)
        except TypeError: return pinned
    if isinstance(obj, tuple):
        items = (_pin_memory(v) for v in obj)
        return type(obj)(*items) if hasattr(obj, "_fields") else tuple(items)
    if isinstance(obj, list): return [_pin_memory(v) for v in obj]
    return obj


class DataLoader(_data.DataLoader):
    """Drop-in PyTorch `DataLoader` supporting `sampler`, `batch_sampler`, `collate_fn`, and `generator`."""

    def __init__(
        self,
        dataset: Any,
        batch_size: int | None = 1,
        shuffle: bool = False,
        *,
        sampler: Iterable[int] | None = None,
        batch_sampler: Iterable[Sequence[int]] | None = None,
        num_workers: int = 0,
        collate_fn: Callable[[Sequence[Any]], Any] | None = None,
        pin_memory: bool = False,
        drop_last: bool = False,
        generator: Generator | int | None = None,
        seed: int = 0,
    ) -> None:
        if batch_sampler is not None and (batch_size != 1 or shuffle or sampler is not None or drop_last):
            raise ValueError("batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last")
        if sampler is not None and shuffle:
            raise ValueError("sampler option is mutually exclusive with shuffle")
        if isinstance(dataset, IterableDataset):
            if shuffle:
                raise ValueError("DataLoader with IterableDataset: expected unspecified shuffle option, but got shuffle=True")
            if sampler is not None:
                raise ValueError("DataLoader with IterableDataset: expected unspecified sampler option")
            if batch_sampler is not None:
                raise ValueError("DataLoader with IterableDataset: expected unspecified batch_sampler option")
        eff_bs = 1 if batch_size is None else int(batch_size)
        super().__init__(dataset, batch_size=eff_bs, shuffle=shuffle, drop_last=drop_last, seed=seed)
        self._auto_batch = batch_size is not None
        self.sampler = sampler
        self.batch_sampler = batch_sampler
        self.collate_fn = default_collate if collate_fn is None else collate_fn
        self._custom_collate = collate_fn is not None
        self.num_workers = int(num_workers)
        self.pin_memory = bool(pin_memory)
        self.generator = Generator(generator) if isinstance(generator, int) and not isinstance(generator, bool) else generator

    def __len__(self) -> int:
        if self.batch_sampler is not None:
            return len(self.batch_sampler)  # type: ignore[arg-type]
        if self.sampler is not None:
            n = len(self.sampler)  # type: ignore[arg-type]
            if not self._auto_batch:
                return n
            return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size
        return len(self.dataset) if not self._auto_batch else super().__len__()

    def _finalize(self, data: Any) -> Any:
        return _pin_memory(data) if self.pin_memory else data

    def __iter__(self) -> Iterator[Any]:
        conv = self.collate_fn if self._custom_collate else default_convert
        if isinstance(self.dataset, IterableDataset):
            if not self._auto_batch:
                for item in self.dataset:
                    yield self._finalize(conv(item))
                return
            items_batch: list[Any] = []
            for item in self.dataset:
                items_batch.append(item)
                if len(items_batch) == self.batch_size:
                    yield self._finalize(self.collate_fn(items_batch))
                    items_batch = []
            if items_batch and not self.drop_last:
                yield self._finalize(self.collate_fn(items_batch))
            return
        if self.batch_sampler is not None:
            for batch_idx in self.batch_sampler:
                yield self._finalize(self.collate_fn([self.dataset[int(i)] for i in batch_idx]))
            return
        if self.sampler is not None:
            indices: Iterable[int] = self.sampler
        elif self.shuffle and self.generator is not None:
            indices = RandomSampler(self.dataset, generator=self.generator)
        else:
            indices = self._epoch_indices()
        if not self._auto_batch:
            for i in indices:
                yield self._finalize(conv(self.dataset[int(i)]))
            return
        batch: list[int] = []
        for i in indices:
            batch.append(int(i))
            if len(batch) == self.batch_size:
                yield self._finalize(self.collate_fn([self.dataset[j] for j in batch]))
                batch = []
        if batch and not self.drop_last:
            yield self._finalize(self.collate_fn([self.dataset[j] for j in batch]))


from .utils_data_ext import (  # noqa: E402
    ChainDataset, DistributedSampler, StackDataset, WeightedRandomSampler,
    WorkerInfo, default_convert, get_worker_info,
)

__all__ = [
    "Dataset", "IterableDataset", "ChainDataset", "StackDataset", "TensorDataset", "TokenStreamDataset", "TokenBatchLoader",
    "Sampler", "SequentialSampler", "RandomSampler", "SubsetRandomSampler", "BatchSampler",
    "DistributedSampler", "WeightedRandomSampler", "WorkerInfo", "get_worker_info",
    "Subset", "ConcatDataset", "random_split", "default_collate", "default_convert", "DataLoader",
]


def register_utils_submodules(dlpack_mod: Any | None = None) -> tuple[ModuleType, ModuleType]:
    """Builds and registers `fire.utils`, `fire.utils.data`, and `fire.utils.data.distributed` in `sys.modules`."""
    data_mod = sys.modules.get("fire.utils.data") or ModuleType("fire.utils.data")
    sys.modules["fire.utils.data"] = data_mod
    data_mod.__path__ = []  # type: ignore[attr-defined]
    for name in __all__:
        setattr(data_mod, name, globals()[name])
    data_mod.__all__ = list(__all__)  # type: ignore[attr-defined]
    dist_mod = sys.modules.get("fire.utils.data.distributed") or ModuleType("fire.utils.data.distributed")
    dist_mod.DistributedSampler = DistributedSampler  # type: ignore[attr-defined]
    dist_mod.__all__ = ["DistributedSampler"]  # type: ignore[attr-defined]
    sys.modules["fire.utils.data.distributed"] = dist_mod
    data_mod.distributed = dist_mod  # type: ignore[attr-defined]

    utils_mod = sys.modules.get("fire.utils") or ModuleType("fire.utils")
    sys.modules["fire.utils"] = utils_mod
    utils_mod.__path__ = []  # type: ignore[attr-defined]
    utils_mod.data = data_mod  # type: ignore[attr-defined]
    if dlpack_mod is not None:
        utils_mod.dlpack = dlpack_mod  # type: ignore[attr-defined]
        sys.modules["fire.utils.dlpack"] = dlpack_mod
    return (utils_mod, data_mod)


register_utils_submodules()
