"""Native Rust causal LLM `TokenBatchLoader`, `TensorDataset`, and `DataLoader`."""

from __future__ import annotations

from ctypes import byref, c_int32, c_uint64
from typing import Any, Iterator, Sequence

from . import _ffi, ops
from .tensor import Tensor


class TensorDataset:
    """Dataset wrapping aligned tensors sliced zero-copy along dimension 0."""

    def __init__(self, *tensors: Tensor) -> None:
        if not tensors:
            raise _ffi.FireError("TensorDataset requires at least one tensor", code="INVALID_ARGUMENT")
        first_len = tensors[0].shape[0] if tensors[0].ndim >= 1 else -1
        if first_len < 0:
            raise _ffi.FireError("TensorDataset tensors must have rank >= 1", code="SHAPE_MISMATCH")
        for t in tensors[1:]:
            if t.ndim < 1 or t.shape[0] != first_len:
                raise _ffi.FireError("All tensors in TensorDataset must share dim 0 size", code="SHAPE_MISMATCH")
        self.tensors = tuple(tensors)

    def __len__(self) -> int:
        return self.tensors[0].shape[0]

    def __getitem__(self, index: int) -> tuple[Tensor, ...]:
        return tuple(t.select(0, index) for t in self.tensors)


class DataLoader:
    """Deterministic mini-batch loader over indexable datasets with optional shuffling."""

    def __init__(
        self,
        dataset: Any,
        batch_size: int = 1,
        *,
        shuffle: bool = False,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        if batch_size < 1:
            raise _ffi.FireError("DataLoader batch_size must be >= 1", code="INVALID_ARGUMENT")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self._seed = int(seed)
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def _epoch_indices(self) -> list[int]:
        n = len(self.dataset)
        indices = list(range(n))
        if self.shuffle and n > 1:
            # Deterministic SplitMix64 Fisher-Yates matching Rust RandomSampler ordering.
            state = (self._seed + self._epoch) & 0xFFFFFFFFFFFFFFFF
            for i in range(n - 1, 0, -1):
                state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
                z = state
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
                z = z ^ (z >> 31)
                j = z % (i + 1)
                indices[i], indices[j] = indices[j], indices[i]
        self._epoch += 1
        return indices

    def __iter__(self) -> Iterator[Any]:
        indices = self._epoch_indices()
        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start : start + self.batch_size]
            if self.drop_last and len(batch_idx) < self.batch_size:
                break
            samples = [self.dataset[i] for i in batch_idx]
            first = samples[0]
            if isinstance(first, tuple):
                yield tuple(ops.stack([s[col] for s in samples], dim=0) for col in range(len(first)))
            elif isinstance(first, Tensor):
                yield ops.stack(samples, dim=0)
            else:
                yield samples


class TokenBatchLoader:
    """Native Rust causal LLM token stream batcher yielding `(inputs [B, T], targets [B, T])`."""

    __slots__ = ("_handle", "_consumed")

    def __init__(
        self,
        tokens: Sequence[int],
        batch_size: int,
        seq_len: int,
        *,
        drop_last: bool = True,
        shuffle: bool = False,
        seed: int = 0,
        device: str = "cpu",
    ) -> None:
        if batch_size < 1 or seq_len < 1:
            raise _ffi.FireError("batch_size and seq_len must be >= 1", code="INVALID_ARGUMENT")
        tok_list = [int(t) for t in tokens]
        arr = (c_int32 * len(tok_list))(*tok_list) if tok_list else None
        self._handle = _ffi.check_handle(
            _ffi.get_lib().fire_token_loader_new(
                arr, len(tok_list), int(batch_size), int(seq_len),
                int(bool(drop_last)), int(bool(shuffle)), int(seed) & 0xFFFFFFFFFFFFFFFF,
                _ffi.parse_device(device),
            )
        )
        self._consumed: bool = False

    def __del__(self) -> None:
        h = getattr(self, "_handle", 0)
        if h:
            self._handle = 0
            try:
                _ffi.get_lib().fire_token_loader_free(h)
            except Exception:
                pass

    @property
    def num_batches(self) -> int:
        return _ffi.check_nonneg(_ffi.get_lib().fire_token_loader_num_batches(self._handle))

    def __len__(self) -> int:
        return self.num_batches

    def reset(self) -> None:
        _ffi.check_status(_ffi.get_lib().fire_token_loader_reset(self._handle))
        self._consumed = False

    def next_batch(self) -> tuple[Tensor, Tensor] | None:
        self._consumed = True
        in_h = c_uint64(0)
        tgt_h = c_uint64(0)
        rc = _ffi.check_nonneg(_ffi.get_lib().fire_token_loader_next_batch(self._handle, byref(in_h), byref(tgt_h)))
        if rc == 0:
            return None
        return (Tensor(int(in_h.value)), Tensor(int(tgt_h.value)))

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        if self._consumed:
            self.reset()
        self._consumed = True
        while True:
            batch = self.next_batch()
            if batch is None:
                break
            yield batch


__all__ = ["TensorDataset", "DataLoader", "TokenBatchLoader"]
