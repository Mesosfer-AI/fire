"""Native Rust Safetensors serialization and deserialization bindings."""

from __future__ import annotations

from ctypes import c_char_p, c_uint64
from pathlib import Path
from typing import Mapping

from . import _ffi
from .tensor import Tensor


def save_file(tensors: Mapping[str, Tensor], path: str | Path) -> None:
    """Writes a mapping of named Fire tensors to a `.safetensors` file."""
    items = list(tensors.items())
    count = len(items)
    encoded_path = os_path_bytes(path)
    if count == 0:
        _ffi.check_status(_ffi.get_lib().fire_safetensors_save(encoded_path, None, None, 0))
        return

    name_bytes = [k.encode("utf-8") for k, _ in items]
    names_arr = (c_char_p * count)(*name_bytes)
    handles_arr = (c_uint64 * count)(*[t.handle for _, t in items])
    _ffi.check_status(_ffi.get_lib().fire_safetensors_save(encoded_path, names_arr, handles_arr, count))


def load_file(path: str | Path, device: str = "cpu") -> dict[str, Tensor]:
    """Loads named tensors from a `.safetensors` file onto `device`."""
    raw_map = _ffi.take_json_string(
        _ffi.get_lib().fire_safetensors_load_json(os_path_bytes(path), _ffi.parse_device(device))
    )
    return {name: Tensor(int(handle)) for name, handle in raw_map.items()}


def os_path_bytes(path: str | Path) -> bytes:
    return str(Path(path)).encode("utf-8")
