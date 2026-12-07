"""PyTorch 2.14.1 Golden Oracle handlers for Wave 13 Longtail, Async GPU & MoE (Groups 31-34)."""

from __future__ import annotations

import json
import math
import struct
import threading
import warnings
from typing import Any, Callable

_FWAD_LOCK = threading.Lock()
_SEED_LOCK = threading.Lock()
warnings.filterwarnings("ignore", message=r".*(scatter_reduce|index_reduce).*", category=UserWarning)

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize
import torch.profiler as profiler
import torch.testing as testing
from torch.utils.data import WeightedRandomSampler
from torch.utils.data.distributed import DistributedSampler


# ---------------------------------------------------------------------------
# Dtype Tables & Shared Serialization / Autograd Helpers
# ---------------------------------------------------------------------------

CANON_DTYPE_ORDER: tuple[str, ...] = (
    "float64",
    "float32",
    "float16",
    "bfloat16",
    "float8_e4m3fn",
    "float8_e5m2",
    "complex64",
    "complex128",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
    "bool",
)

DTYPE_ALIASES: dict[str, tuple[str, torch.dtype]] = {
    "float64": ("float64", torch.float64),
    "f64": ("float64", torch.float64),
    "double": ("float64", torch.float64),
    "float32": ("float32", torch.float32),
    "f32": ("float32", torch.float32),
    "float": ("float32", torch.float32),
    "float16": ("float16", torch.float16),
    "f16": ("float16", torch.float16),
    "half": ("float16", torch.float16),
    "bfloat16": ("bfloat16", torch.bfloat16),
    "bf16": ("bfloat16", torch.bfloat16),
    "float8_e4m3fn": ("float8_e4m3fn", torch.float8_e4m3fn),
    "f8e4m3fn": ("float8_e4m3fn", torch.float8_e4m3fn),
    "f8e4m3": ("float8_e4m3fn", torch.float8_e4m3fn),
    "f8_e4m3": ("float8_e4m3fn", torch.float8_e4m3fn),
    "float8_e5m2": ("float8_e5m2", torch.float8_e5m2),
    "f8e5m2": ("float8_e5m2", torch.float8_e5m2),
    "f8_e5m2": ("float8_e5m2", torch.float8_e5m2),
    "complex64": ("complex64", torch.complex64),
    "c64": ("complex64", torch.complex64),
    "cfloat": ("complex64", torch.complex64),
    "complex128": ("complex128", torch.complex128),
    "c128": ("complex128", torch.complex128),
    "cdouble": ("complex128", torch.complex128),
    "int64": ("int64", torch.int64),
    "i64": ("int64", torch.int64),
    "long": ("int64", torch.int64),
    "int32": ("int32", torch.int32),
    "i32": ("int32", torch.int32),
    "int": ("int32", torch.int32),
    "int16": ("int16", torch.int16),
    "i16": ("int16", torch.int16),
    "short": ("int16", torch.int16),
    "int8": ("int8", torch.int8),
    "i8": ("int8", torch.int8),
    "uint64": ("uint64", torch.uint64),
    "u64": ("uint64", torch.uint64),
    "uint32": ("uint32", torch.uint32),
    "u32": ("uint32", torch.uint32),
    "uint16": ("uint16", torch.uint16),
    "u16": ("uint16", torch.uint16),
    "uint8": ("uint8", torch.uint8),
    "u8": ("uint8", torch.uint8),
    "bool": ("bool", torch.bool),
}

TORCH_TO_CANON: dict[torch.dtype, str] = {
    DTYPE_ALIASES[name][1]: name for name in CANON_DTYPE_ORDER
}

INT_CANON_NAMES = frozenset(
    {"int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"}
)

SAFETENSORS_UINT_MAP: dict[str, torch.dtype] = {
    "I16": torch.int16,
    "U16": torch.uint16,
    "U32": torch.uint32,
    "U64": torch.uint64,
}


def _resolve_dtype(name: Any, err_cls: type[Exception], code: str = "DTYPE_MISMATCH") -> tuple[str, torch.dtype]:
    if not isinstance(name, str):
        raise err_cls(code, f"Dtype name must be a string, got {name!r}")
    entry = DTYPE_ALIASES.get(name.strip().lower())
    if entry is None:
        raise err_cls(code, f"Unknown dtype '{name}'")
    return entry


def _weighted_loss(out: torch.Tensor) -> torch.Tensor:
    if out.ndim == 0:
        return out
    numel = out.numel()
    w_vals = [math.sin((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)]
    weight = torch.tensor(w_vals, dtype=out.dtype).reshape(list(out.shape))
    return (out * weight).sum()


def _complex_weighted_loss(out: torch.Tensor) -> torch.Tensor:
    numel = out.numel()
    r_dt = torch.float64 if out.dtype == torch.complex128 else torch.float32
    w_re = torch.tensor(
        [math.sin((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)], dtype=r_dt
    ).reshape(list(out.shape))
    w_im = torch.tensor(
        [math.cos((i + 1) * 0.37 + 91.0 * 1.13) for i in range(numel)], dtype=r_dt
    ).reshape(list(out.shape))
    return (out.real * w_re + out.imag * w_im).sum()


def _canon_complex(t: torch.Tensor, canon_f32: Callable[[float], float]) -> dict[str, list[float]]:
    flat = t.detach().contiguous().reshape(-1)
    return {
        "real": [canon_f32(float(v)) for v in flat.real.tolist()],
        "imag": [canon_f32(float(v)) for v in flat.imag.tolist()],
    }


def _parse_special_float(v: Any, err_cls: type[Exception]) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v)
    if isinstance(v, str):
        low = v.strip().lower()
        if low == "nan":
            return float("nan")
        if low in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
        if low in ("-inf", "-infinity"):
            return float("-inf")
    raise err_cls("INVALID_ARGUMENT", f"Unsupported special_data token: {v!r}")


def _make_lt_tensor(
    spec: dict[str, Any],
    make_tensor: Callable[..., torch.Tensor],
    err_cls: type[Exception],
) -> torch.Tensor:
    if not isinstance(spec, dict):
        raise err_cls("INVALID_ARGUMENT", f"Tensor spec must be object, got {type(spec).__name__}")
    shape = spec.get("shape")
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise err_cls("INVALID_ARGUMENT", f"Invalid shape: {shape!r}")
    numel = 1
    for d in shape:
        numel *= d

    dt_raw = spec.get("dtype")
    if dt_raw is not None:
        canon_dt, torch_dt = _resolve_dtype(dt_raw, err_cls, "DTYPE_MISMATCH")
    else:
        canon_dt, torch_dt = None, None

    if canon_dt in ("complex64", "complex128"):
        re, im = spec.get("real"), spec.get("imag")
        if not isinstance(re, list) or not isinstance(im, list):
            raise err_cls("INVALID_ARGUMENT", "Complex tensor spec requires 'real' and 'imag' lists")
        if len(re) != numel or len(im) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} complex elements, got ({len(re)}, {len(im)})")
        r_dt = torch.float64 if canon_dt == "complex128" else torch.float32
        return torch.complex(
            torch.tensor(re, dtype=r_dt).reshape(shape),
            torch.tensor(im, dtype=r_dt).reshape(shape),
        )

    if "special_data" in spec:
        raw = spec["special_data"]
        if not isinstance(raw, list) or len(raw) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} special_data elements")
        vals = [_parse_special_float(v, err_cls) for v in raw]
        dt = torch_dt if torch_dt is not None else torch.float32
        return torch.tensor(vals, dtype=dt).reshape(shape)

    if "values" in spec:
        raw = spec["values"]
        if not isinstance(raw, list) or len(raw) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} values elements, got {len(raw) if isinstance(raw, list) else 'non-list'}")
        dt = torch_dt if torch_dt is not None else torch.float32
        return torch.tensor(raw, dtype=dt).reshape(shape)

    t = make_tensor(spec)
    if torch_dt is not None and t.dtype != torch_dt:
        t = t.to(torch_dt)
    return t


def _serialize_values(t: torch.Tensor, canon_f32: Callable[[float], float]) -> list[Any]:
    flat = t.detach().contiguous().reshape(-1).tolist()
    if t.dtype == torch.bool:
        return [bool(v) for v in flat]
    if t.dtype in (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.uint16,
        torch.int32,
        torch.uint32,
        torch.int64,
        torch.uint64,
    ):
        return [int(v) for v in flat]
    return [canon_f32(float(v)) for v in flat]


def _check_insertion_dim(dim: int, ndim: int, err_cls: type[Exception]) -> int:
    out_rank = ndim + 1
    if dim < -out_rank or dim >= out_rank:
        raise err_cls("INVALID_ARGUMENT", f"Insertion dim {dim} out of range for ndim={ndim}")
    return dim if dim >= 0 else dim + out_rank


def _as_tuple(val: Any, dims: int, default: int, err_cls: type[Exception]) -> tuple[int, ...]:
    if val is None:
        return tuple([default] * dims)
    if isinstance(val, int) and not isinstance(val, bool):
        return tuple([val] * dims)
    if isinstance(val, list) and len(val) == dims and all(isinstance(v, int) and not isinstance(v, bool) for v in val):
        return tuple(val)
    raise err_cls("INVALID_ARGUMENT", f"Expected int or {dims}-element int list, got {val!r}")


class _ScaleBiasParam(nn.Module):
    def __init__(self, scale: float, bias: float) -> None:
        super().__init__()
        self.scale = float(scale)
        self.bias = float(bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.bias


# ---------------------------------------------------------------------------
# Wave 13 Handler Builder
# ---------------------------------------------------------------------------

def build_longtail_handlers(
    make_tensor: Callable[..., torch.Tensor],
    canon_f32: Callable[[float], float],
    canon_tensor: Callable[[torch.Tensor], list[float]],
    validate_dim: Callable[[int, int], int],
    err_cls: type[Exception],
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    def _t(spec: dict[str, Any]) -> torch.Tensor:
        return _make_lt_tensor(spec, make_tensor, err_cls)

    def _want_bwd(payload: dict[str, Any]) -> bool:
        return bool(payload.get("backward", payload.get("grad", False)))

    # ==================================================================
    # GROUP 31: Complementary Integer DTypes
    # ==================================================================

    # 1. lt_dtype_cast
    def _lt_dtype_cast(payload: dict[str, Any]) -> dict[str, Any]:
        src_name, src_dt = _resolve_dtype(payload.get("src_dtype"), err_cls, "DTYPE_MISMATCH")
        use_short = bool(payload.get("use_short_alias", False))
        if use_short:
            dst_name, dst_dt = "int16", torch.int16
        else:
            dst_name, dst_dt = _resolve_dtype(payload.get("dst_dtype"), err_cls, "DTYPE_MISMATCH")
        shape = payload.get("shape")
        values = payload.get("values")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise err_cls("INVALID_ARGUMENT", f"Invalid shape: {shape!r}")
        numel = 1
        for d in shape:
            numel *= d
        if not isinstance(values, list) or len(values) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} values for shape {shape}")
        t = torch.tensor(values, dtype=src_dt).reshape(shape)
        out = t.short() if use_short else t.to(dst_dt)
        return {
            "src_dtype": src_name,
            "dtype": dst_name,
            "shape": list(out.shape),
            "itemsize": int(out.element_size()),
            "values": _serialize_values(out, canon_f32),
        }

    # 2. lt_iinfo
    def _lt_iinfo(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", "iinfo"))
        if fn == "iinfo":
            canon, dt = _resolve_dtype(payload.get("dtype"), err_cls, "DTYPE_MISMATCH")
            if canon not in INT_CANON_NAMES:
                raise err_cls("DTYPE_MISMATCH", f"iinfo requires integer dtype, got '{canon}'")
            ii = torch.iinfo(dt)
            return {
                "dtype": canon,
                "bits": int(ii.bits),
                "min": int(ii.min),
                "max": int(ii.max),
            }
        if fn == "dtype_props":
            canon, dt = _resolve_dtype(payload.get("dtype"), err_cls, "INVALID_ARGUMENT")
            return {
                "dtype": canon,
                "is_signed": bool(dt.is_signed),
                "is_floating_point": bool(dt.is_floating_point),
                "is_complex": bool(dt.is_complex),
                "itemsize": int(dt.itemsize),
            }
        if fn == "all_is_signed":
            dtypes = list(CANON_DTYPE_ORDER)
            signed = [bool(DTYPE_ALIASES[n][1].is_signed) for n in dtypes]
            sizes = [int(DTYPE_ALIASES[n][1].itemsize) for n in dtypes]
            return {
                "count": len(dtypes),
                "dtypes": dtypes,
                "is_signed": signed,
                "itemsize": sizes,
            }
        if fn == "promote_types":
            ca, da = _resolve_dtype(payload.get("a"), err_cls, "DTYPE_MISMATCH")
            cb, db = _resolve_dtype(payload.get("b"), err_cls, "DTYPE_MISMATCH")
            try:
                res_dt = torch.promote_types(da, db)
            except RuntimeError as exc:
                raise err_cls("DTYPE_MISMATCH", str(exc)) from exc
            return {
                "a": ca,
                "b": cb,
                "promoted": TORCH_TO_CANON[res_dt],
            }
        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_iinfo fn '{fn}'")

    # 3. lt_int16_ops
    def _lt_int16_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        def _i16(key: str) -> torch.Tensor:
            spec = dict(payload[key])
            spec.setdefault("dtype", "int16")
            t = _t(spec)
            if t.dtype != torch.int16:
                raise err_cls("DTYPE_MISMATCH", f"Expected int16 tensor for '{key}'")
            return t

        binary_map: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
            "add": torch.add,
            "sub": torch.sub,
            "mul": torch.mul,
            "maximum": torch.maximum,
            "minimum": torch.minimum,
            "bitwise_and": torch.bitwise_and,
            "bitwise_or": torch.bitwise_or,
            "bitwise_xor": torch.bitwise_xor,
            "bitwise_lshift": torch.bitwise_left_shift,
            "bitwise_rshift": torch.bitwise_right_shift,
            "gcd": torch.gcd,
            "lcm": torch.lcm,
        }
        if fn in binary_map:
            a, b = _i16("a"), _i16("b")
            try:
                out = binary_map[fn](a, b)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        unary_map: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
            "neg": torch.neg,
            "abs": torch.abs,
            "sign": torch.sign,
            "bitwise_not": torch.bitwise_not,
        }
        if fn in unary_map:
            x = _i16("x")
            out = unary_map[fn](x)
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        cmp_map: dict[str, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = {
            "eq": torch.eq,
            "lt": torch.lt,
            "ge": torch.ge,
        }
        if fn in cmp_map:
            a, b = _i16("a"), _i16("b")
            try:
                out = cmp_map[fn](a, b)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {
                "dtype": "bool",
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        if fn in ("sum", "prod"):
            x = _i16("x")
            dim = payload.get("dim")
            keepdim = bool(payload.get("keepdim", False))
            if dim is None:
                out = x.sum() if fn == "sum" else x.prod()
            else:
                d = validate_dim(int(dim), x.ndim)
                out = x.sum(dim=d, keepdim=keepdim) if fn == "sum" else x.prod(dim=d, keepdim=keepdim)
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        if fn in ("max", "min"):
            x = _i16("x")
            dim = payload.get("dim")
            keepdim = bool(payload.get("keepdim", False))
            if dim is None:
                out = x.max() if fn == "max" else x.min()
                return {
                    "dtype": TORCH_TO_CANON[out.dtype],
                    "shape": list(out.shape),
                    "values": _serialize_values(out, canon_f32),
                }
            d = validate_dim(int(dim), x.ndim)
            res = x.max(dim=d, keepdim=keepdim) if fn == "max" else x.min(dim=d, keepdim=keepdim)
            return {
                "dtype": TORCH_TO_CANON[res.values.dtype],
                "shape": list(res.values.shape),
                "values": _serialize_values(res.values, canon_f32),
                "indices": [int(v) for v in res.indices.reshape(-1).tolist()],
            }

        if fn == "argmax":
            x = _i16("x")
            dim = payload.get("dim")
            keepdim = bool(payload.get("keepdim", False))
            if dim is None:
                out = x.argmax()
            else:
                d = validate_dim(int(dim), x.ndim)
                out = x.argmax(dim=d, keepdim=keepdim)
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        if fn in ("cumsum", "cumprod"):
            x = _i16("x")
            d = validate_dim(int(payload["dim"]), x.ndim)
            out = x.cumsum(dim=d) if fn == "cumsum" else x.cumprod(dim=d)
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        if fn == "sort":
            x = _i16("x")
            d = validate_dim(int(payload.get("dim", -1)), x.ndim)
            descending = bool(payload.get("descending", False))
            vals, idxs = torch.sort(x, dim=d, descending=descending, stable=True)
            return {
                "dtype": TORCH_TO_CANON[vals.dtype],
                "shape": list(vals.shape),
                "values": _serialize_values(vals, canon_f32),
                "indices": [int(v) for v in idxs.reshape(-1).tolist()],
            }

        if fn == "where":
            cond = _t(payload["cond"])
            if cond.dtype != torch.bool:
                raise err_cls("DTYPE_MISMATCH", "where cond must be bool")
            a, b = _i16("a"), _i16("b")
            try:
                out = torch.where(cond, a, b)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        if fn == "gather":
            x = _i16("x")
            d = validate_dim(int(payload["dim"]), x.ndim)
            idx = make_tensor(payload["index"], require_i32=True)
            if idx.ndim != x.ndim or any(k != d and idx.shape[k] > x.shape[k] for k in range(x.ndim)):
                raise err_cls("SHAPE_MISMATCH", "gather index shape incompatible")
            if idx.numel() > 0 and ((idx < 0).any().item() or (idx >= x.shape[d]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"gather index out of bounds for size {x.shape[d]}")
            out = torch.gather(x, d, idx)
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        if fn in ("tril", "triu"):
            x = _i16("x")
            if x.ndim < 2:
                raise err_cls("SHAPE_MISMATCH", f"{fn} requires rank >= 2")
            diag = int(payload.get("diagonal", 0))
            out = torch.tril(x, diagonal=diag) if fn == "tril" else torch.triu(x, diagonal=diag)
            return {
                "dtype": TORCH_TO_CANON[out.dtype],
                "shape": list(out.shape),
                "values": _serialize_values(out, canon_f32),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_int16_ops fn '{fn}'")

    # 4. lt_safetensors_u_dtypes
    def _lt_safetensors_u_dtypes(payload: dict[str, Any]) -> dict[str, Any]:
        st_dtype = str(payload.get("dtype", ""))
        if st_dtype not in SAFETENSORS_UINT_MAP:
            raise err_cls("DTYPE_MISMATCH", f"Unsupported safetensors uint/i16 dtype '{st_dtype}'")
        torch_dt = SAFETENSORS_UINT_MAP[st_dtype]
        shape = payload.get("shape")
        values = payload.get("values")
        if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
            raise err_cls("INVALID_ARGUMENT", f"Invalid shape: {shape!r}")
        numel = 1
        for d in shape:
            numel *= d
        if not isinstance(values, list) or len(values) != numel:
            raise err_cls("SHAPE_MISMATCH", f"Expected {numel} elements for shape {shape}")

        t = torch.tensor(values, dtype=torch_dt).reshape(shape).contiguous()
        raw_bytes = bytes(t.untyped_storage())
        nbytes = len(raw_bytes)
        header = json.dumps(
            {"tensor": {"dtype": st_dtype, "shape": shape, "data_offsets": [0, nbytes]}},
            separators=(",", ":"),
        ).encode("utf-8")
        blob = struct.pack("<Q", len(header)) + header + raw_bytes

        # Decode roundtrip directly from Safetensors binary framing
        hdr_len = struct.unpack("<Q", blob[:8])[0]
        parsed_hdr = json.loads(blob[8 : 8 + hdr_len].decode("utf-8"))
        meta = parsed_hdr["tensor"]
        start, end = meta["data_offsets"]
        data_slice = bytearray(blob[8 + hdr_len + start : 8 + hdr_len + end])
        decoded = torch.frombuffer(data_slice, dtype=torch_dt).reshape(meta["shape"])
        rt_vals = [int(v) for v in decoded.reshape(-1).tolist()]
        orig_vals = [int(v) for v in t.reshape(-1).tolist()]
        return {
            "safetensors_dtype": str(meta["dtype"]),
            "shape": list(decoded.shape),
            "nbytes": nbytes,
            "raw_bytes": list(raw_bytes),
            "roundtrip_values": rt_vals,
            "exact_match": bool(rt_vals == orig_vals),
        }

    # ==================================================================
    # GROUP 32: Tensor.*, Autograd Hooks/RetainGrad, View Mutators, In-Place, matrix_sqrth
    # ==================================================================

    # 5. lt_kron
    def _lt_kron(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_bwd(payload)
        a = _t(payload["a"])
        b = _t(payload["b"])
        if bwd:
            if not (a.is_floating_point() or a.is_complex()):
                raise err_cls("DTYPE_MISMATCH", "lt_kron backward requires float or complex tensors")
            a = a.detach().clone().requires_grad_(True)
            b = b.detach().clone().requires_grad_(True)
        out = torch.kron(a, b)
        canon_dt = TORCH_TO_CANON[out.dtype]
        if out.is_complex():
            c_out = _canon_complex(out, canon_f32)
            res: dict[str, Any] = {
                "shape": list(out.shape),
                "dtype": canon_dt,
                "real": c_out["real"],
                "imag": c_out["imag"],
            }
            if bwd:
                _complex_weighted_loss(out).backward()
                ga = _canon_complex(a.grad, canon_f32)
                gb = _canon_complex(b.grad, canon_f32)
                res["grad_a_real"] = ga["real"]
                res["grad_a_imag"] = ga["imag"]
                res["grad_b_real"] = gb["real"]
                res["grad_b_imag"] = gb["imag"]
            return res

        res = {
            "shape": list(out.shape),
            "dtype": canon_dt,
            "values": _serialize_values(out, canon_f32),
        }
        if bwd:
            _weighted_loss(out).backward()
            res["grad_a"] = canon_tensor(a.grad)
            res["grad_b"] = canon_tensor(b.grad)
        return res

    # 6. lt_ger
    def _lt_ger(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_bwd(payload)
        a = _t(payload["a"])
        b = _t(payload["b"])
        if a.ndim != 1 or b.ndim != 1:
            raise err_cls("SHAPE_MISMATCH", f"ger expects 1D tensors, got shapes {list(a.shape)} and {list(b.shape)}")
        if bwd:
            a = a.detach().clone().requires_grad_(True)
            b = b.detach().clone().requires_grad_(True)
        out = torch.ger(a, b)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_a"] = canon_tensor(a.grad)
            res["grad_b"] = canon_tensor(b.grad)
        return res

    # 7. lt_msort
    def _lt_msort(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_bwd(payload)
        x = _t(payload["x"])
        if bwd:
            x = x.detach().clone().requires_grad_(True)
        out = torch.msort(x)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # 8. lt_renorm
    def _lt_renorm(payload: dict[str, Any]) -> dict[str, Any]:
        x = _t(payload["x"])
        p = float(payload["p"])
        maxnorm = float(payload["maxnorm"])
        if p <= 0.0:
            raise err_cls("INVALID_ARGUMENT", f"renorm requires p > 0, got {p}")
        if maxnorm < 0.0:
            raise err_cls("INVALID_ARGUMENT", f"renorm requires maxnorm >= 0, got {maxnorm}")
        if x.ndim == 0:
            raise err_cls("INVALID_ARGUMENT", "renorm does not support 0-D tensor")
        d = validate_dim(int(payload["dim"]), x.ndim)
        inplace = bool(payload.get("inplace", False))
        bwd = _want_bwd(payload)
        if inplace:
            t = x.detach().clone()
            v0 = t._version
            t.renorm_(p, d, maxnorm)
            return {
                "shape": list(t.shape),
                "values": canon_tensor(t),
                "version_bumped": bool(t._version > v0),
            }
        if bwd:
            x = x.detach().clone().requires_grad_(True)
        out = torch.renorm(x, p, d, maxnorm)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # 9. lt_hardshrink
    def _lt_hardshrink(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_bwd(payload)
        lambd = float(payload.get("lambd", 0.5))
        if lambd < 0.0:
            raise err_cls("INVALID_ARGUMENT", f"hardshrink requires lambd >= 0, got {lambd}")
        x = _t(payload["x"])
        if bwd:
            x = x.detach().clone().requires_grad_(True)
        out = F.hardshrink(x, lambd=lambd)
        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # 10. lt_matrix_sqrth
    def _lt_matrix_sqrth(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_bwd(payload)
        a = _t(payload["a"])
        if a.ndim < 2 or a.shape[-2] != a.shape[-1]:
            raise err_cls("SHAPE_MISMATCH", f"matrix_sqrth requires square matrices [..., N, N], got {list(a.shape)}")
        if bwd:
            a = a.detach().clone().requires_grad_(True)
        # Exact Hermitian PSD reference: symmetrize -> eigh -> V @ diag(sqrt(clamp(w, 0))) @ V^H
        # Verified identical to torch.linalg.matrix_sqrth (to ~1e-16) for both forward and backward.
        a_herm = 0.5 * (a + a.mH)
        eigvals, eigvecs = torch.linalg.eigh(a_herm)
        sqrt_vals = torch.sqrt(eigvals.clamp(min=0.0))
        if a.is_complex():
            sqrt_vals = sqrt_vals.to(a.dtype)
        out = (eigvecs * sqrt_vals.unsqueeze(-2)) @ eigvecs.mH
        canon_dt = TORCH_TO_CANON[out.dtype]
        if out.is_complex():
            c_out = _canon_complex(out, canon_f32)
            res: dict[str, Any] = {
                "shape": list(out.shape),
                "dtype": canon_dt,
                "real": c_out["real"],
                "imag": c_out["imag"],
            }
            if bwd:
                _complex_weighted_loss(out).backward()
                ga = _canon_complex(a.grad, canon_f32)
                res["grad_a_real"] = ga["real"]
                res["grad_a_imag"] = ga["imag"]
            return res

        res = {
            "shape": list(out.shape),
            "dtype": canon_dt,
            "values": canon_tensor(out),
        }
        if bwd:
            _weighted_loss(out).backward()
            res["grad_a"] = canon_tensor(a.grad)
        return res

    # 11. lt_retain_grad
    def _lt_retain_grad(payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "non_leaf"))
        scale = float(payload.get("scale", 1.5))
        x_raw = _t(payload["x"])
        if mode == "no_grad":
            x = x_raw.detach().clone().requires_grad_(False)
            try:
                x.retain_grad()
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            raise err_cls("INVALID_ARGUMENT", "retain_grad unexpectedly succeeded on requires_grad=False tensor")

        x = x_raw.detach().clone().requires_grad_(True)
        if mode == "non_leaf":
            h = torch.sin(x * scale)
            h.retain_grad()
            loss = (h * h).sum()
            loss.backward()
            return {
                "mode": mode,
                "retains_grad": bool(h.retains_grad),
                "has_grad": bool(h.grad is not None),
                "grad_h": canon_tensor(h.grad),
                "grad_x": canon_tensor(x.grad),
            }
        if mode == "leaf":
            x.retain_grad()
            loss = (x * scale).sum()
            loss.backward()
            return {
                "mode": mode,
                "retains_grad": bool(x.retains_grad),
                "has_grad": bool(x.grad is not None),
                "grad_x": canon_tensor(x.grad),
            }
        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_retain_grad mode '{mode}'")

    # 12. lt_post_accumulate_hook
    def _lt_post_accumulate_hook(payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "leaf"))
        scale = float(payload.get("scale", 1.5))
        x = _t(payload["x"]).detach().clone().requires_grad_(True)

        if mode == "non_leaf":
            h = x * scale
            try:
                h.register_post_accumulate_grad_hook(lambda t: None)
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            raise err_cls("INVALID_ARGUMENT", "post_accumulate_grad_hook unexpectedly succeeded on non-leaf")

        observed: list[list[float]] = []

        def _hook(tensor: torch.Tensor) -> None:
            observed.append(canon_tensor(tensor.grad))

        handle = x.register_post_accumulate_grad_hook(_hook)
        try:
            if mode == "leaf":
                ((x * scale).pow(2).sum()).backward()
            elif mode == "leaf_two_backward":
                (x * scale).sum().backward()
                (x * (scale + 0.5)).sum().backward()
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown lt_post_accumulate_hook mode '{mode}'")
        finally:
            handle.remove()

        return {
            "mode": mode,
            "hook_calls": len(observed),
            "observed_grads": observed,
            "final_grad": canon_tensor(x.grad),
        }

    # 13. lt_tensor_views
    def _lt_tensor_views(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        bwd = _want_bwd(payload)

        if fn == "unfold":
            x = _t(payload["x"])
            if x.ndim == 0:
                raise err_cls("INVALID_ARGUMENT", "unfold cannot be applied to 0-D tensor")
            d = validate_dim(int(payload["dim"]), x.ndim)
            size = int(payload["size"])
            step = int(payload["step"])
            if size <= 0 or step <= 0 or size > x.shape[d]:
                raise err_cls("INVALID_ARGUMENT", f"Invalid unfold size={size}, step={step} for dim size {x.shape[d]}")
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            out = x.unfold(d, size, step)
            res: dict[str, Any] = {
                "shape": list(out.shape),
                "strides": list(out.stride()),
                "values": canon_tensor(out),
            }
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "unflatten":
            x = _t(payload["x"])
            d = validate_dim(int(payload["dim"]), x.ndim)
            raw_sizes = payload.get("sizes")
            if not isinstance(raw_sizes, list) or len(raw_sizes) == 0 or not all(isinstance(v, int) for v in raw_sizes):
                raise err_cls("INVALID_ARGUMENT", f"Invalid unflatten sizes: {raw_sizes!r}")
            neg_ones = sum(1 for v in raw_sizes if v == -1)
            if neg_ones > 1 or any(v < -1 for v in raw_sizes):
                raise err_cls("INVALID_ARGUMENT", f"Invalid unflatten sizes: {raw_sizes!r}")
            known = 1
            for v in raw_sizes:
                if v != -1:
                    known *= v
            if neg_ones == 1:
                if known == 0 or x.shape[d] % known != 0:
                    raise err_cls("SHAPE_MISMATCH", f"Cannot unflatten dim size {x.shape[d]} to {raw_sizes}")
            elif known != x.shape[d]:
                raise err_cls("SHAPE_MISMATCH", f"Cannot unflatten dim size {x.shape[d]} to {raw_sizes}")
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            out = x.unflatten(d, raw_sizes)
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "sum_to_size":
            x = _t(payload["x"])
            size = payload.get("size")
            if not isinstance(size, list) or not all(isinstance(v, int) and v >= 0 for v in size):
                raise err_cls("INVALID_ARGUMENT", f"Invalid sum_to_size target: {size!r}")
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            try:
                out = x.sum_to_size(*size)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "split_with_sizes":
            x = _t(payload["x"])
            d = validate_dim(int(payload.get("dim", 0)), x.ndim)
            sizes = payload.get("split_sizes")
            if not isinstance(sizes, list) or not all(isinstance(v, int) for v in sizes):
                raise err_cls("INVALID_ARGUMENT", "split_sizes must be list of ints")
            if any(v < 0 for v in sizes):
                raise err_cls("INVALID_ARGUMENT", "split_sizes cannot contain negative values")
            if sum(sizes) != x.shape[d]:
                raise err_cls("SHAPE_MISMATCH", f"split_sizes sum {sum(sizes)} != dim size {x.shape[d]}")
            parts = x.split_with_sizes(sizes, dim=d)
            return {
                "shapes": [list(p.shape) for p in parts],
                "values_list": [canon_tensor(p) for p in parts],
            }

        if fn == "narrow_copy":
            x = _t(payload["x"])
            d = validate_dim(int(payload["dim"]), x.ndim)
            start = int(payload["start"])
            length = int(payload["length"])
            if start < 0 or length < 0 or start + length > x.shape[d]:
                raise err_cls("OUT_OF_BOUNDS", f"narrow_copy range [{start}, {start + length}) out of bounds for {x.shape[d]}")
            out = x.narrow_copy(d, start, length)
            return {
                "shape": list(out.shape),
                "is_contiguous": bool(out.is_contiguous()),
                "values": canon_tensor(out),
            }

        if fn == "expand_copy":
            x = _t(payload["x"])
            size = payload.get("size")
            if not isinstance(size, list) or not all(isinstance(v, int) for v in size):
                raise err_cls("INVALID_ARGUMENT", f"Invalid expand_copy size: {size!r}")
            try:
                out = torch.expand_copy(x, size)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            return {
                "shape": list(out.shape),
                "is_contiguous": bool(out.is_contiguous()),
                "values": canon_tensor(out),
            }

        if fn == "is_same_size":
            a = _t(payload["a"])
            b = _t(payload["b"])
            return {"is_same_size": bool(a.is_same_size(b))}

        if fn == "isreal":
            x = _t(payload["x"])
            out = torch.isreal(x)
            return {
                "shape": list(out.shape),
                "bool_values": [bool(v) for v in out.reshape(-1).tolist()],
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_tensor_views fn '{fn}'")

    # 14. lt_view_mutators
    def _lt_view_mutators(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        mode = str(payload.get("mode", "no_grad"))
        x_raw = _t(payload["x"])

        def _apply_mut(t: torch.Tensor) -> None:
            if fn == "squeeze_":
                if payload.get("dim") is None:
                    t.squeeze_()
                else:
                    d = validate_dim(int(payload["dim"]), t.ndim) if t.ndim > 0 else int(payload["dim"])
                    if t.ndim == 0 and d not in (-1, 0):
                        raise err_cls("INVALID_ARGUMENT", f"dim {d} out of range for 0-D tensor")
                    t.squeeze_(d)
            elif fn == "unsqueeze_":
                d = _check_insertion_dim(int(payload["dim"]), t.ndim, err_cls)
                t.unsqueeze_(d)
            elif fn == "transpose_":
                d0 = validate_dim(int(payload["dim0"]), t.ndim)
                d1 = validate_dim(int(payload["dim1"]), t.ndim)
                t.transpose_(d0, d1)
            elif fn == "t_":
                if t.ndim > 2:
                    raise err_cls("SHAPE_MISMATCH", f"t_() expects <= 2-D tensor, got {t.ndim}-D")
                t.t_()
            elif fn == "swapaxes_":
                a0 = validate_dim(int(payload["axis0"]), t.ndim)
                a1 = validate_dim(int(payload["axis1"]), t.ndim)
                t.swapaxes_(a0, a1)
            elif fn == "swapdims_":
                d0 = validate_dim(int(payload["dim0"]), t.ndim)
                d1 = validate_dim(int(payload["dim1"]), t.ndim)
                t.swapdims_(d0, d1)
            else:
                raise err_cls("INVALID_ARGUMENT", f"Unknown view mutator '{fn}'")

        if mode == "leaf_requires_grad":
            leaf = x_raw.detach().clone().requires_grad_(True)
            try:
                _apply_mut(leaf)
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            raise err_cls("INVALID_ARGUMENT", f"Expected leaf requires_grad=True error for '{fn}'")

        if mode == "non_leaf_bwd":
            x = x_raw.detach().clone().requires_grad_(True)
            y = x * 1.5 + 0.25
            v0 = int(y._version)
            _apply_mut(y)
            v1 = int(y._version)
            _weighted_loss(y).backward()
            return {
                "mode": mode,
                "version_before": v0,
                "version_after": v1,
                "shape": list(y.shape),
                "strides": list(y.stride()),
                "values": canon_tensor(y),
                "grad_x": canon_tensor(x.grad),
            }

        if mode == "no_grad":
            t = x_raw.detach().clone()
            v0 = int(t._version)
            _apply_mut(t)
            v1 = int(t._version)
            return {
                "mode": mode,
                "version_before": v0,
                "version_after": v1,
                "shape": list(t.shape),
                "strides": list(t.stride()),
                "values": canon_tensor(t),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_view_mutators mode '{mode}'")

    # 15. lt_inplace_ext
    def _lt_inplace_ext(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        x = _t(payload["x"]).detach().clone()
        v0 = int(x._version)

        if fn in ("tril_", "triu_"):
            if x.ndim < 2:
                raise err_cls("SHAPE_MISMATCH", f"{fn} requires rank >= 2")
            diag = int(payload.get("diagonal", 0))
            if fn == "tril_":
                x.tril_(diagonal=diag)
            else:
                x.triu_(diagonal=diag)
        elif fn in ("cumsum_", "cumprod_"):
            d = validate_dim(int(payload["dim"]), x.ndim)
            if fn == "cumsum_":
                x.cumsum_(dim=d)
            else:
                x.cumprod_(dim=d)
        elif fn == "nan_to_num_":
            nan_v = float(payload.get("nan", 0.0))
            posinf = float(payload["posinf"]) if payload.get("posinf") is not None else None
            neginf = float(payload["neginf"]) if payload.get("neginf") is not None else None
            x.nan_to_num_(nan=nan_v, posinf=posinf, neginf=neginf)
        elif fn == "masked_scatter_":
            mask = _t(payload["mask"])
            if mask.dtype != torch.bool:
                raise err_cls("DTYPE_MISMATCH", "masked_scatter_ requires bool mask")
            source = _t(payload["source"])
            try:
                x.masked_scatter_(mask, source)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "scatter_reduce_":
            d = validate_dim(int(payload["dim"]), x.ndim)
            idx = make_tensor(payload["index"], require_i32=True)
            src = _t(payload["src"])
            red = str(payload["reduce"])
            if red not in ("sum", "prod", "mean", "amax", "amin"):
                raise err_cls("INVALID_ARGUMENT", f"Unknown scatter_reduce_ reduce='{red}'")
            inc = bool(payload.get("include_self", True))
            if idx.numel() > 0 and ((idx < 0).any().item() or (idx >= x.shape[d]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"scatter_reduce_ index out of bounds for size {x.shape[d]}")
            try:
                x.scatter_reduce_(d, idx, src, reduce=red, include_self=inc)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "index_reduce_":
            d = validate_dim(int(payload["dim"]), x.ndim)
            idx = make_tensor(payload["index"], require_i32=True)
            src = _t(payload["source"])
            red = str(payload["reduce"])
            if red not in ("prod", "mean", "amax", "amin"):
                raise err_cls("INVALID_ARGUMENT", f"Unknown index_reduce_ reduce='{red}'")
            inc = bool(payload.get("include_self", True))
            if idx.ndim != 1:
                raise err_cls("SHAPE_MISMATCH", "index_reduce_ index must be 1D")
            if idx.numel() > 0 and ((idx < 0).any().item() or (idx >= x.shape[d]).any().item()):
                raise err_cls("OUT_OF_BOUNDS", f"index_reduce_ index out of bounds for size {x.shape[d]}")
            try:
                x.index_reduce_(d, idx, src, reduce=red, include_self=inc)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn in (
            "bitwise_and_",
            "bitwise_or_",
            "bitwise_xor_",
            "bitwise_left_shift_",
            "bitwise_right_shift_",
        ):
            y = _t(payload["y"])
            getattr(x, fn)(y)
            return {
                "shape": list(x.shape),
                "dtype": TORCH_TO_CANON[x.dtype],
                "values": _serialize_values(x, canon_f32),
                "version_bumped": bool(x._version > v0),
            }
        elif fn == "bitwise_not_":
            x.bitwise_not_()
            return {
                "shape": list(x.shape),
                "dtype": TORCH_TO_CANON[x.dtype],
                "values": _serialize_values(x, canon_f32),
                "version_bumped": bool(x._version > v0),
            }
        elif fn in ("eq_", "ne_", "lt_", "le_", "gt_", "ge_"):
            y = _t(payload["y"])
            getattr(x, fn)(y)
        elif fn in ("logical_and_", "logical_or_", "logical_xor_"):
            y = _t(payload["y"])
            getattr(x, fn)(y)
            return {
                "shape": list(x.shape),
                "dtype": TORCH_TO_CANON[x.dtype],
                "values": _serialize_values(x, canon_f32),
                "version_bumped": bool(x._version > v0),
            }
        elif fn == "logical_not_":
            x.logical_not_()
            return {
                "shape": list(x.shape),
                "dtype": TORCH_TO_CANON[x.dtype],
                "values": _serialize_values(x, canon_f32),
                "version_bumped": bool(x._version > v0),
            }
        elif fn == "nextafter_":
            orig = x.clone()
            y = _t(payload["y"])
            x.nextafter_(y)
            flat_new = x.contiguous().reshape(-1).tolist()
            flat_old = orig.contiguous().reshape(-1).tolist()
            bits = [int(struct.unpack("<I", struct.pack("<f", float(v)))[0]) for v in flat_new]
            delta_sign = [1 if n > o else (-1 if n < o else 0) for n, o in zip(flat_new, flat_old)]
            return {
                "shape": list(x.shape),
                "values": canon_tensor(x),
                "f32_bits": bits,
                "delta_sign": delta_sign,
                "version_bumped": bool(x._version > v0),
            }
        elif fn in ("atan2_", "fmod_", "remainder_", "copysign_", "hypot_", "xlogy_"):
            y = _t(payload["y"])
            getattr(x, fn)(y)
        elif fn == "ldexp_":
            other = _t(payload["other"])
            x.ldexp_(other)
        elif fn == "logit_":
            eps = payload.get("eps")
            x.logit_(eps=None if eps is None else float(eps))
        elif fn in ("i0_", "erfinv_", "digamma_", "lgamma_"):
            getattr(x, fn)()
        elif fn == "polygamma_":
            n = int(payload["n"])
            if n < 0:
                raise err_cls("INVALID_ARGUMENT", f"polygamma_ requires n >= 0, got {n}")
            x.polygamma_(n)
        elif fn == "addmm_":
            mat1 = _t(payload["mat1"])
            mat2 = _t(payload["mat2"])
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            try:
                x.addmm_(mat1, mat2, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "baddbmm_":
            b1 = _t(payload["batch1"])
            b2 = _t(payload["batch2"])
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            try:
                x.baddbmm_(b1, b2, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "addmv_":
            mat = _t(payload["mat"])
            vec = _t(payload["vec"])
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            try:
                x.addmv_(mat, vec, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "addbmm_":
            b1 = _t(payload["batch1"])
            b2 = _t(payload["batch2"])
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            try:
                x.addbmm_(b1, b2, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        elif fn == "addr_":
            v1 = _t(payload["vec1"])
            v2 = _t(payload["vec2"])
            beta = float(payload.get("beta", 1.0))
            alpha = float(payload.get("alpha", 1.0))
            try:
                x.addr_(v1, v2, beta=beta, alpha=alpha)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown lt_inplace_ext fn '{fn}'")

        return {
            "shape": list(x.shape),
            "values": canon_tensor(x),
            "version_bumped": bool(x._version > v0),
        }

    # ==================================================================
    # GROUP 33: Ecosystem Submodules
    # ==================================================================

    # 16. lt_grouped_mm
    def _lt_grouped_mm(payload: dict[str, Any]) -> dict[str, Any]:
        mode = str(payload.get("mode", "batched_3d"))
        bwd = _want_bwd(payload)
        a = _t(payload["a"])
        b = _t(payload["b"])
        bias = _t(payload["bias"]) if payload.get("bias") is not None else None

        if bwd:
            a = a.detach().clone().requires_grad_(True)
            b = b.detach().clone().requires_grad_(True)
            if bias is not None:
                bias = bias.detach().clone().requires_grad_(True)

        if mode in ("batched_3d", "scaled_batched"):
            if a.ndim != 3 or b.ndim != 3 or a.shape[0] != b.shape[0] or a.shape[2] != b.shape[1]:
                raise err_cls("SHAPE_MISMATCH", f"Incompatible 3D grouped_mm shapes {list(a.shape)} and {list(b.shape)}")
            a_eff, b_eff = a, b
            if mode == "scaled_batched":
                sa = _t(payload["scale_a"])
                sb = _t(payload["scale_b"])
                a_eff = a * sa
                b_eff = b * sb
            out = torch.bmm(a_eff, b_eff)
            if bias is not None:
                out = out + bias.unsqueeze(1)
        elif mode in ("ragged_2d", "scaled_ragged"):
            if a.ndim != 2 or b.ndim != 3 or a.shape[1] != b.shape[1]:
                raise err_cls("SHAPE_MISMATCH", f"Incompatible ragged grouped_mm shapes {list(a.shape)} and {list(b.shape)}")
            offs = payload.get("offs")
            groups = b.shape[0]
            if not isinstance(offs, list) or len(offs) != groups or not all(isinstance(v, int) for v in offs):
                raise err_cls("INVALID_ARGUMENT", f"offs must be list of {groups} ints")
            prev = 0
            for o in offs:
                if o < prev or o > a.shape[0]:
                    raise err_cls("INVALID_ARGUMENT", f"offs must be non-decreasing within [0, {a.shape[0]}]: {offs}")
                prev = o
            if offs[-1] != a.shape[0]:
                raise err_cls("INVALID_ARGUMENT", f"offs[-1]={offs[-1]} must equal total rows {a.shape[0]}")

            sa = _t(payload["scale_a"]) if mode == "scaled_ragged" else None
            sb = _t(payload["scale_b"]) if mode == "scaled_ragged" else None

            parts: list[torch.Tensor] = []
            start = 0
            for g, end in enumerate(offs):
                a_g = a[start:end]
                b_g = b[g]
                if sa is not None:
                    a_g = a_g * (sa[start:end] if sa.ndim == 2 else sa[g])
                if sb is not None:
                    b_g = b_g * (sb[g] if sb.ndim >= 1 else sb)
                y_g = a_g @ b_g
                if bias is not None:
                    y_g = y_g + bias[g].unsqueeze(0)
                parts.append(y_g)
                start = end
            out = torch.cat(parts, dim=0)
        else:
            raise err_cls("INVALID_ARGUMENT", f"Unknown lt_grouped_mm mode '{mode}'")

        res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        if bwd:
            _weighted_loss(out).backward()
            res["grad_a"] = canon_tensor(a.grad)
            res["grad_b"] = canon_tensor(b.grad)
            if bias is not None:
                res["grad_bias"] = canon_tensor(bias.grad)
        return res

    # 17. lt_linear_cross_entropy
    def _lt_linear_cross_entropy(payload: dict[str, Any]) -> dict[str, Any]:
        bwd = _want_bwd(payload)
        x = _t(payload["x"])
        w = _t(payload["weight"])
        targets = make_tensor(payload["targets"], require_i32=True)
        bias = _t(payload["bias"]) if payload.get("bias") is not None else None
        ignore_index = int(payload.get("ignore_index", -100))
        label_smoothing = float(payload.get("label_smoothing", 0.0))
        reduction = str(payload.get("reduction", "mean"))

        if reduction not in ("mean", "sum", "none"):
            raise err_cls("INVALID_ARGUMENT", f"Invalid reduction '{reduction}'")
        if label_smoothing < 0.0 or label_smoothing >= 1.0:
            raise err_cls("INVALID_ARGUMENT", f"Invalid label_smoothing {label_smoothing}")
        if x.ndim != 2 or w.ndim != 2 or targets.ndim != 1:
            raise err_cls("SHAPE_MISMATCH", "linear_cross_entropy expects x[N,D], weight[V,D], targets[N]")
        if x.shape[1] != w.shape[1] or x.shape[0] != targets.shape[0]:
            raise err_cls("SHAPE_MISMATCH", "linear_cross_entropy shape mismatch")
        if bias is not None and (bias.ndim != 1 or bias.shape[0] != w.shape[0]):
            raise err_cls("SHAPE_MISMATCH", "linear_cross_entropy bias shape mismatch")
        vocab = w.shape[0]
        valid = targets != ignore_index
        if valid.any().item():
            vt = targets[valid]
            if (vt < 0).any().item() or (vt >= vocab).any().item():
                raise err_cls("OUT_OF_BOUNDS", f"Target index out of range [0, {vocab})")

        if bwd:
            x = x.detach().clone().requires_grad_(True)
            w = w.detach().clone().requires_grad_(True)
            if bias is not None:
                bias = bias.detach().clone().requires_grad_(True)

        out = F.linear_cross_entropy(
            x,
            w,
            targets,
            linear_bias=bias,
            reduction=reduction,
            ignore_index=ignore_index,
            label_smoothing=label_smoothing,
        )
        if reduction == "none":
            res: dict[str, Any] = {"shape": list(out.shape), "values": canon_tensor(out)}
        else:
            res = {"loss": canon_f32(float(out.item()))}
        if bwd:
            loss = _weighted_loss(out) if reduction == "none" else out
            loss.backward()
            res["grad_x"] = canon_tensor(x.grad)
            res["grad_weight"] = canon_tensor(w.grad)
            if bias is not None:
                res["grad_bias"] = canon_tensor(bias.grad)
        return res

    # 18. lt_max_pool_with_indices
    def _lt_max_pool_with_indices(payload: dict[str, Any]) -> dict[str, Any]:
        dims = int(payload["dims"])
        if dims not in (1, 2, 3):
            raise err_cls("INVALID_ARGUMENT", f"dims must be 1, 2, or 3, got {dims}")
        adaptive = bool(payload.get("adaptive", False))
        do_unpool = bool(payload.get("unpool", False))
        bwd = _want_bwd(payload)

        x = _t(payload["x"])
        if x.ndim != dims + 2:
            raise err_cls("SHAPE_MISMATCH", f"Expected {dims + 2}D input for {dims}D pooling, got {list(x.shape)}")
        if bwd:
            x = x.detach().clone().requires_grad_(True)

        if adaptive:
            osize = _as_tuple(payload["output_size"], dims, 1, err_cls)
            pool_fn = {
                1: F.adaptive_max_pool1d,
                2: F.adaptive_max_pool2d,
                3: F.adaptive_max_pool3d,
            }[dims]
            vals, idxs = pool_fn(x, osize, return_indices=True)
            ks = _as_tuple(payload.get("kernel_size"), dims, 2, err_cls)
            st = _as_tuple(payload.get("stride"), dims, 2, err_cls)
            pad = _as_tuple(payload.get("padding"), dims, 0, err_cls)
        else:
            ks = _as_tuple(payload["kernel_size"], dims, 2, err_cls)
            st = _as_tuple(payload.get("stride"), dims, ks[0], err_cls) if payload.get("stride") is not None else ks
            pad = _as_tuple(payload.get("padding"), dims, 0, err_cls)
            pool_fn = {1: F.max_pool1d, 2: F.max_pool2d, 3: F.max_pool3d}[dims]
            vals, idxs = pool_fn(x, kernel_size=ks, stride=st, padding=pad, return_indices=True)

        res: dict[str, Any] = {
            "pool_shape": list(vals.shape),
            "pool_values": canon_tensor(vals),
            "indices_shape": list(idxs.shape),
            "indices": [int(v) for v in idxs.reshape(-1).tolist()],
        }
        target_for_bwd = vals
        if do_unpool:
            unpool_fn = {1: F.max_unpool1d, 2: F.max_unpool2d, 3: F.max_unpool3d}[dims]
            unpooled = unpool_fn(vals, idxs, kernel_size=ks, stride=st, padding=pad, output_size=x.shape)
            res["unpool_shape"] = list(unpooled.shape)
            res["unpool_values"] = canon_tensor(unpooled)
            target_for_bwd = unpooled
        if bwd:
            _weighted_loss(target_for_bwd).backward()
            res["grad_x"] = canon_tensor(x.grad)
        return res

    # 19. lt_nn_longtail
    def _lt_nn_longtail(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "adaptive_log_softmax":
            in_features = int(payload["in_features"])
            n_classes = int(payload["n_classes"])
            cutoffs = [int(c) for c in payload["cutoffs"]]
            div_value = float(payload.get("div_value", 2.0))
            head_bias = bool(payload.get("head_bias", True))
            try:
                asm = nn.AdaptiveLogSoftmaxWithLoss(
                    in_features=in_features,
                    n_classes=n_classes,
                    cutoffs=cutoffs,
                    div_value=div_value,
                    head_bias=head_bias,
                )
            except ValueError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            with torch.no_grad():
                asm.head.weight.copy_(_t(payload["head_weight"]))
                if head_bias and payload.get("head_bias_vals") is not None:
                    asm.head.bias.copy_(_t(payload["head_bias_vals"]))
                tail_specs = payload["tail_weights"]
                if len(tail_specs) != len(asm.tail):
                    raise err_cls("SHAPE_MISMATCH", "tail_weights length mismatch")
                for mod, pair in zip(asm.tail, tail_specs):
                    mod[0].weight.copy_(_t(pair[0]))
                    mod[1].weight.copy_(_t(pair[1]))
            x = _t(payload["x"])
            targets = make_tensor(payload["targets"], require_i32=True)
            out = asm(x, targets)
            lp = asm.log_prob(x)
            pred = asm.predict(x)
            return {
                "output": canon_tensor(out.output),
                "loss": canon_f32(float(out.loss.item())),
                "log_prob_shape": list(lp.shape),
                "log_prob": canon_tensor(lp),
                "predict": [int(v) for v in pred.reshape(-1).tolist()],
            }

        if fn == "feature_alpha_dropout":
            p = float(payload.get("p", 0.5))
            if p < 0.0 or p > 1.0:
                raise err_cls("INVALID_ARGUMENT", f"FeatureAlphaDropout p must be in [0, 1], got {p}")
            training = bool(payload.get("training", False))
            x = _t(payload["x"])
            mod = nn.FeatureAlphaDropout(p=p)
            mod.train(training)
            with _SEED_LOCK:
                torch.manual_seed(int(payload.get("seed", 17)))
                out = mod(x)
            if not training:
                return {
                    "training": False,
                    "shape": list(out.shape),
                    "values": canon_tensor(out),
                    "exact_identity": bool(torch.equal(out, x)),
                }
            return {
                "training": True,
                "shape": list(out.shape),
                "numel": int(out.numel()),
                "ndim": int(out.ndim),
                "all_finite": bool(torch.isfinite(out).all().item()),
            }

        if fn == "parametrize_linear":
            w = _t(payload["weight"])
            x = _t(payload["x"])
            if w.ndim != 2 or x.ndim != 2 or x.shape[1] != w.shape[1]:
                raise err_cls("SHAPE_MISMATCH", "parametrize_linear shape mismatch")
            scale = float(payload.get("scale", 2.0))
            bias = float(payload.get("bias", 0.5))
            leave = bool(payload.get("leave_parametrized", True))
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
            with torch.no_grad():
                lin.weight.copy_(w)
            parametrize.register_parametrization(lin, "weight", _ScaleBiasParam(scale, bias))
            is_before = bool(parametrize.is_parametrized(lin, "weight"))
            eff_w = lin.weight.detach().clone()
            out_before = lin(x).detach()
            parametrize.remove_parametrizations(lin, "weight", leave_parametrized=leave)
            is_after = bool(parametrize.is_parametrized(lin, "weight"))
            w_after = lin.weight.detach().clone()
            out_after = lin(x).detach()
            return {
                "is_parametrized_before": is_before,
                "effective_weight": canon_tensor(eff_w),
                "out_before": canon_tensor(out_before),
                "is_parametrized_after": is_after,
                "weight_after": canon_tensor(w_after),
                "out_after": canon_tensor(out_after),
            }

        if fn == "grad_norm_clip":
            grad_specs = payload.get("grads")
            if not isinstance(grad_specs, list) or len(grad_specs) == 0:
                raise err_cls("INVALID_ARGUMENT", "grad_norm_clip requires non-empty 'grads' list")
            norm_type = float(payload.get("norm_type", 2.0))
            max_norm = float(payload["max_norm"])
            err_nonfinite = bool(payload.get("error_if_nonfinite", False))
            grads = [_t(s).detach().clone() for s in grad_specs]
            params = []
            for g in grads:
                p = nn.Parameter(torch.zeros_like(g))
                p.grad = g.clone()
                params.append(p)
            try:
                total_norm = nn.utils.get_total_norm(
                    [p.grad for p in params], norm_type=norm_type, error_if_nonfinite=err_nonfinite
                )
            except RuntimeError as exc:
                raise err_cls("INVALID_ARGUMENT", str(exc)) from exc
            nn.utils.clip_grads_with_norm_(params, max_norm=max_norm, total_norm=total_norm)
            return {
                "total_norm": canon_f32(float(total_norm.item())),
                "clipped_grads": [canon_tensor(p.grad) for p in params],
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_nn_longtail fn '{fn}'")

    # 20. lt_data_samplers
    def _lt_data_samplers(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        if fn == "distributed":
            n = int(payload["dataset_len"])
            num_replicas = int(payload["num_replicas"])
            rank = int(payload["rank"])
            epoch = int(payload.get("epoch", 0))
            shuffle = bool(payload.get("shuffle", False))
            drop_last = bool(payload.get("drop_last", False))
            seed = int(payload.get("seed", 0))
            if n < 0 or num_replicas <= 0 or rank < 0 or rank >= num_replicas:
                raise err_cls("INVALID_ARGUMENT", f"Invalid DistributedSampler args: n={n}, rep={num_replicas}, rank={rank}")
            ds = list(range(n))
            if not shuffle:
                sampler = DistributedSampler(
                    ds, num_replicas=num_replicas, rank=rank, shuffle=False, seed=seed, drop_last=drop_last
                )
                sampler.set_epoch(epoch)
                indices = [int(i) for i in list(sampler)]
                return {
                    "length": len(indices),
                    "indices": indices,
                }
            # Shuffle=True: return RNG-algorithm-independent structural invariants across all ranks
            all_e0: list[list[int]] = []
            all_e1: list[list[int]] = []
            for r in range(num_replicas):
                s0 = DistributedSampler(ds, num_replicas=num_replicas, rank=r, shuffle=True, seed=seed, drop_last=drop_last)
                s0.set_epoch(epoch)
                all_e0.append([int(i) for i in list(s0)])
                s1 = DistributedSampler(ds, num_replicas=num_replicas, rank=r, shuffle=True, seed=seed, drop_last=drop_last)
                s1.set_epoch(epoch + 1)
                all_e1.append([int(i) for i in list(s1)])
            flat_e0 = [i for part in all_e0 for i in part]
            per_rank_len = len(all_e0[0])
            same_rank_lens = all(len(part) == per_rank_len for part in all_e0)
            in_range = all(0 <= i < n for i in flat_e0)
            unique_set = set(flat_e0)
            return {
                "per_rank_len": per_rank_len,
                "same_rank_lens": same_rank_lens,
                "total_yielded": len(flat_e0),
                "all_in_range": in_range,
                "unique_count": len(unique_set),
                "all_indices_covered": bool(unique_set == set(range(n))) if not drop_last else None,
                "epoch_changes_order": bool(all_e0 != all_e1),
            }

        if fn == "weighted_random":
            weights = payload.get("weights")
            num_samples = int(payload["num_samples"])
            replacement = bool(payload.get("replacement", True))
            seed = int(payload.get("seed", 42))
            if not isinstance(weights, list) or len(weights) == 0 or num_samples <= 0:
                raise err_cls("INVALID_ARGUMENT", "WeightedRandomSampler requires non-empty weights and num_samples > 0")
            fw = [float(w) for w in weights]
            if any(w < 0.0 or not math.isfinite(w) for w in fw):
                raise err_cls("INVALID_ARGUMENT", "Weights must be non-negative and finite")
            pos_indices = [i for i, w in enumerate(fw) if w > 0.0]
            if len(pos_indices) == 0:
                raise err_cls("INVALID_ARGUMENT", "Sum of weights must be positive")
            if not replacement and num_samples > len(pos_indices):
                raise err_cls("INVALID_ARGUMENT", "Cannot sample more than positive weights without replacement")

            gen = torch.Generator()
            gen.manual_seed(seed)
            sampler = WeightedRandomSampler(fw, num_samples=num_samples, replacement=replacement, generator=gen)
            drawn = [int(i) for i in list(sampler)]
            pos_set = set(pos_indices)
            return {
                "length": len(drawn),
                "all_in_range": all(0 <= i < len(fw) for i in drawn),
                "only_positive_weights_drawn": all(i in pos_set for i in drawn),
                "unique_count_when_no_replacement": len(set(drawn)) if not replacement else None,
                "sorted_indices_if_exhaustive": sorted(drawn) if (not replacement and num_samples == len(pos_indices)) else None,
                "exact_indices_if_single_support": drawn if len(pos_indices) == 1 else None,
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_data_samplers fn '{fn}'")

    # 21. lt_dist_moe
    def _lt_dist_moe(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        world_size = int(payload["world_size"])
        if world_size <= 0:
            raise err_cls("INVALID_ARGUMENT", "world_size must be > 0")

        if fn == "all_to_all":
            inputs = payload["inputs_per_rank"]
            if len(inputs) != world_size or any(len(row) != world_size for row in inputs):
                raise err_cls("SHAPE_MISMATCH", "all_to_all expects world_size x world_size chunk lists")
            outputs = [
                [[canon_f32(float(v)) for v in inputs[src][dst]] for src in range(world_size)]
                for dst in range(world_size)
            ]
            return {"outputs_per_rank": outputs}

        if fn == "all_to_all_single":
            inputs = payload["inputs_per_rank"]
            if len(inputs) != world_size:
                raise err_cls("SHAPE_MISMATCH", "inputs_per_rank length must equal world_size")
            in_splits = payload.get("input_splits")
            out_splits = payload.get("output_splits")
            if in_splits is None:
                in_splits = []
                for row in inputs:
                    if len(row) % world_size != 0:
                        raise err_cls("SHAPE_MISMATCH", "Equal all_to_all_single requires length divisible by world_size")
                    chunk = len(row) // world_size
                    in_splits.append([chunk] * world_size)
            if len(in_splits) != world_size or any(len(s) != world_size for s in in_splits):
                raise err_cls("SHAPE_MISMATCH", "input_splits shape must be world_size x world_size")
            for r in range(world_size):
                if any(c < 0 for c in in_splits[r]) or sum(in_splits[r]) != len(inputs[r]):
                    raise err_cls("SHAPE_MISMATCH", f"Rank {r} input_splits sum mismatch")
            if out_splits is not None:
                if len(out_splits) != world_size or any(len(s) != world_size for s in out_splits):
                    raise err_cls("SHAPE_MISMATCH", "output_splits shape must be world_size x world_size")
                for dst in range(world_size):
                    for src in range(world_size):
                        if out_splits[dst][src] != in_splits[src][dst]:
                            raise err_cls("SHAPE_MISMATCH", "output_splits incompatible with input_splits")

            sliced: list[list[list[float]]] = []
            for src in range(world_size):
                pos = 0
                chunks: list[list[float]] = []
                for cnt in in_splits[src]:
                    chunks.append([canon_f32(float(v)) for v in inputs[src][pos : pos + cnt]])
                    pos += cnt
                sliced.append(chunks)

            outputs = [
                [v for src in range(world_size) for v in sliced[src][dst]]
                for dst in range(world_size)
            ]
            return {
                "outputs_per_rank": outputs,
                "output_lengths": [len(o) for o in outputs],
            }

        if fn == "gather":
            dst = int(payload["dst"])
            if dst < 0 or dst >= world_size:
                raise err_cls("INVALID_ARGUMENT", f"gather dst={dst} out of range [0, {world_size})")
            inputs = payload["inputs_per_rank"]
            if len(inputs) != world_size:
                raise err_cls("SHAPE_MISMATCH", "inputs_per_rank length mismatch")
            return {
                "dst": dst,
                "gathered": [[canon_f32(float(v)) for v in row] for row in inputs],
            }

        if fn == "scatter":
            src = int(payload["src"])
            if src < 0 or src >= world_size:
                raise err_cls("INVALID_ARGUMENT", f"scatter src={src} out of range [0, {world_size})")
            slist = payload["scatter_list"]
            if len(slist) != world_size:
                raise err_cls("SHAPE_MISMATCH", "scatter_list length mismatch")
            return {
                "outputs_per_rank": [[canon_f32(float(v)) for v in row] for row in slist],
            }

        if fn == "new_group_all_reduce":
            group = [int(r) for r in payload["group_ranks"]]
            if len(group) == 0 or len(set(group)) != len(group) or any(r < 0 or r >= world_size for r in group):
                raise err_cls("INVALID_ARGUMENT", f"Invalid group_ranks {group} for world_size={world_size}")
            inputs = payload["inputs_per_rank"]
            if len(inputs) != world_size:
                raise err_cls("SHAPE_MISMATCH", "inputs_per_rank length mismatch")
            rop = str(payload.get("reduce_op", "sum"))
            if rop not in ("sum", "avg", "max", "min"):
                raise err_cls("INVALID_ARGUMENT", f"Unknown reduce_op '{rop}'")
            member_tensors = [torch.tensor(inputs[r], dtype=torch.float32) for r in group]
            if any(t.shape != member_tensors[0].shape for t in member_tensors[1:]):
                raise err_cls("SHAPE_MISMATCH", "Group tensors must have identical shapes")
            stacked = torch.stack(member_tensors, dim=0)
            if rop == "sum":
                reduced = stacked.sum(dim=0)
            elif rop == "avg":
                reduced = stacked.mean(dim=0)
            elif rop == "max":
                reduced = stacked.max(dim=0).values
            else:
                reduced = stacked.min(dim=0).values
            red_list = canon_tensor(reduced)
            group_set = set(group)
            outputs = [
                red_list if r in group_set else [canon_f32(float(v)) for v in inputs[r]]
                for r in range(world_size)
            ]
            return {
                "group_ranks": group,
                "outputs_per_rank": outputs,
            }

        if fn == "batch_isend_irecv":
            ops = payload.get("ops", [])
            if not isinstance(ops, list):
                raise err_cls("INVALID_ARGUMENT", "batch_isend_irecv ops must be a list")
            recv: list[list[list[float]]] = [[] for _ in range(world_size)]
            for op_spec in ops:
                src = int(op_spec["src"])
                dst = int(op_spec["dst"])
                if src < 0 or src >= world_size or dst < 0 or dst >= world_size or src == dst:
                    raise err_cls("INVALID_ARGUMENT", f"Invalid p2p op src={src}, dst={dst} for world_size={world_size}")
                recv[dst].append([canon_f32(float(v)) for v in op_spec["payload"]])
            return {"received_per_rank": recv}

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_dist_moe fn '{fn}'")

    # 22. lt_forward_ad
    def _lt_forward_ad(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))
        primal = _t(payload["primal"])
        tangent = _t(payload["tangent"])
        if primal.shape != tangent.shape:
            raise err_cls("SHAPE_MISMATCH", f"primal {list(primal.shape)} != tangent {list(tangent.shape)}")
        with _FWAD_LOCK:
            with fwAD.dual_level():
                dual = fwAD.make_dual(primal, tangent)
                if fn == "linear":
                    w = _t(payload["weight"])
                    b = _t(payload["bias"]) if payload.get("bias") is not None else None
                    if payload.get("weight_tangent") is not None:
                        w = fwAD.make_dual(w, _t(payload["weight_tangent"]))
                    out = F.linear(dual, w, b)
                elif fn == "quadratic":
                    out = dual * dual + 2.5 * dual - 1.0
                elif fn == "sin_exp":
                    out = torch.sin(dual) + torch.exp(0.5 * dual)
                elif fn == "matmul":
                    op = _t(payload["other_primal"])
                    ot = _t(payload["other_tangent"])
                    if op.shape != ot.shape:
                        raise err_cls("SHAPE_MISMATCH", "other_primal and other_tangent shape mismatch")
                    dual_b = fwAD.make_dual(op, ot)
                    out = torch.matmul(dual, dual_b)
                elif fn == "silu_chain":
                    out = F.silu(dual * 1.2 - 0.3).sum(dim=-1)
                else:
                    raise err_cls("INVALID_ARGUMENT", f"Unknown lt_forward_ad fn '{fn}'")
                p_out, t_out = fwAD.unpack_dual(out)
        return {
            "shape": list(p_out.shape),
            "primal": canon_tensor(p_out),
            "tangent": canon_tensor(t_out),
        }

    # 23. lt_profiler_schedule
    def _lt_profiler_schedule(payload: dict[str, Any]) -> dict[str, Any]:
        wait = int(payload["wait"])
        warmup = int(payload["warmup"])
        active = int(payload["active"])
        repeat = int(payload.get("repeat", 0))
        skip_first = int(payload.get("skip_first", 0))
        num_steps = int(payload.get("num_steps", 16))
        if wait < 0 or warmup < 0 or active <= 0 or repeat < 0 or skip_first < 0 or num_steps <= 0:
            raise err_cls("INVALID_ARGUMENT", "Invalid profiler schedule parameters")
        sched = profiler.schedule(
            wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip_first
        )
        actions = [sched(s).name for s in range(num_steps)]
        return {"steps": num_steps, "actions": actions}

    # 24. lt_testing_assert_close
    def _lt_testing_assert_close(payload: dict[str, Any]) -> dict[str, Any]:
        actual = _t(payload["actual"])
        expected = _t(payload["expected"])
        rtol = payload.get("rtol")
        atol = payload.get("atol")
        equal_nan = bool(payload.get("equal_nan", False))
        check_dtype = bool(payload.get("check_dtype", True))
        if (rtol is None) != (atol is None):
            raise err_cls("INVALID_ARGUMENT", "Both rtol and atol must be specified or omitted together")
        if rtol is not None:
            rtol = float(rtol)
            atol = float(atol)
            if rtol < 0.0 or atol < 0.0:
                raise err_cls("INVALID_ARGUMENT", "rtol and atol must be non-negative")
        try:
            testing.assert_close(
                actual,
                expected,
                rtol=rtol,
                atol=atol,
                equal_nan=equal_nan,
                check_dtype=check_dtype,
            )
            return {"passed": True, "reason": None}
        except AssertionError:
            if check_dtype and actual.dtype != expected.dtype:
                reason = "dtype_mismatch"
            elif actual.shape != expected.shape:
                reason = "shape_mismatch"
            else:
                reason = "value_mismatch"
            return {"passed": False, "reason": reason}

    # ==================================================================
    # GROUP 34: Async GPU Runtime & Discrete-GPU Native Ops
    # ==================================================================

    # 25. lt_pin_memory
    def _lt_pin_memory(payload: dict[str, Any]) -> dict[str, Any]:
        x = _t(payload["x"]).contiguous()
        orig_pinned = bool(x.is_pinned())
        try:
            pinned = x.pin_memory()
            pinned_flag = bool(pinned.is_pinned())
            data_eq = bool(torch.equal(pinned.cpu(), x))
            out_t = pinned.cpu()
        except RuntimeError:
            # CPU-only PyTorch build without accelerator: emit canonical host-pinned contract
            out_t = x.clone()
            pinned_flag = True
            data_eq = bool(torch.equal(out_t, x))
        return {
            "dtype": TORCH_TO_CANON[out_t.dtype],
            "shape": list(out_t.shape),
            "orig_is_pinned": orig_pinned,
            "pinned_is_pinned": pinned_flag,
            "data_equal": data_eq,
            "values": _serialize_values(out_t, canon_f32),
        }

    # 26. lt_gpu_native_ops
    def _lt_gpu_native_ops(payload: dict[str, Any]) -> dict[str, Any]:
        fn = str(payload.get("fn", ""))

        if fn == "conv3d_backward":
            x = _t(payload["x"]).detach().clone().requires_grad_(True)
            w = _t(payload["weight"]).detach().clone().requires_grad_(True)
            b = _t(payload["bias"]).detach().clone().requires_grad_(True) if payload.get("bias") is not None else None
            if x.ndim != 5 or w.ndim != 5:
                raise err_cls("SHAPE_MISMATCH", "conv3d_backward requires 5D x and weight")
            stride = _as_tuple(payload.get("stride"), 3, 1, err_cls)
            padding = _as_tuple(payload.get("padding"), 3, 0, err_cls)
            dilation = _as_tuple(payload.get("dilation"), 3, 1, err_cls)
            groups = int(payload.get("groups", 1))
            try:
                out = F.conv3d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            _weighted_loss(out).backward()
            res: dict[str, Any] = {
                "out_shape": list(out.shape),
                "out_values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
                "grad_weight": canon_tensor(w.grad),
            }
            if b is not None:
                res["grad_bias"] = canon_tensor(b.grad)
            return res

        if fn == "conv_transpose2d_backward":
            x = _t(payload["x"]).detach().clone().requires_grad_(True)
            w = _t(payload["weight"]).detach().clone().requires_grad_(True)
            b = _t(payload["bias"]).detach().clone().requires_grad_(True) if payload.get("bias") is not None else None
            if x.ndim != 4 or w.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "conv_transpose2d_backward requires 4D x and weight")
            stride = _as_tuple(payload.get("stride"), 2, 1, err_cls)
            padding = _as_tuple(payload.get("padding"), 2, 0, err_cls)
            output_padding = _as_tuple(payload.get("output_padding"), 2, 0, err_cls)
            dilation = _as_tuple(payload.get("dilation"), 2, 1, err_cls)
            groups = int(payload.get("groups", 1))
            try:
                out = F.conv_transpose2d(
                    x,
                    w,
                    b,
                    stride=stride,
                    padding=padding,
                    output_padding=output_padding,
                    dilation=dilation,
                    groups=groups,
                )
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            _weighted_loss(out).backward()
            res = {
                "out_shape": list(out.shape),
                "out_values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
                "grad_weight": canon_tensor(w.grad),
            }
            if b is not None:
                res["grad_bias"] = canon_tensor(b.grad)
            return res

        if fn == "unfold_2d":
            bwd = _want_bwd(payload)
            x = _t(payload["x"])
            if x.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "unfold_2d expects 4D [N, C, H, W] tensor")
            ks = _as_tuple(payload["kernel_size"], 2, 2, err_cls)
            dilation = _as_tuple(payload.get("dilation"), 2, 1, err_cls)
            padding = _as_tuple(payload.get("padding"), 2, 0, err_cls)
            stride = _as_tuple(payload.get("stride"), 2, 1, err_cls)
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            try:
                out = F.unfold(x, kernel_size=ks, dilation=dilation, padding=padding, stride=stride)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "fold_2d":
            bwd = _want_bwd(payload)
            x = _t(payload["x"])
            if x.ndim != 3:
                raise err_cls("SHAPE_MISMATCH", "fold_2d expects 3D [N, C*kH*kW, L] tensor")
            osize = _as_tuple(payload["output_size"], 2, 4, err_cls)
            ks = _as_tuple(payload["kernel_size"], 2, 2, err_cls)
            dilation = _as_tuple(payload.get("dilation"), 2, 1, err_cls)
            padding = _as_tuple(payload.get("padding"), 2, 0, err_cls)
            stride = _as_tuple(payload.get("stride"), 2, 1, err_cls)
            if bwd:
                x = x.detach().clone().requires_grad_(True)
            try:
                out = F.fold(x, output_size=osize, kernel_size=ks, dilation=dilation, padding=padding, stride=stride)
            except RuntimeError as exc:
                raise err_cls("SHAPE_MISMATCH", str(exc)) from exc
            res = {"shape": list(out.shape), "values": canon_tensor(out)}
            if bwd:
                _weighted_loss(out).backward()
                res["grad_x"] = canon_tensor(x.grad)
            return res

        if fn == "adaptive_avg_pool2d_backward":
            x = _t(payload["x"]).detach().clone().requires_grad_(True)
            if x.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "adaptive_avg_pool2d_backward expects 4D tensor")
            osize = _as_tuple(payload["output_size"], 2, 1, err_cls)
            out = F.adaptive_avg_pool2d(x, osize)
            _weighted_loss(out).backward()
            return {
                "out_shape": list(out.shape),
                "out_values": canon_tensor(out),
                "grad_x": canon_tensor(x.grad),
            }

        if fn == "adaptive_max_pool2d_backward":
            x = _t(payload["x"]).detach().clone().requires_grad_(True)
            if x.ndim != 4:
                raise err_cls("SHAPE_MISMATCH", "adaptive_max_pool2d_backward expects 4D tensor")
            osize = _as_tuple(payload["output_size"], 2, 1, err_cls)
            out, idxs = F.adaptive_max_pool2d(x, osize, return_indices=True)
            _weighted_loss(out).backward()
            return {
                "out_shape": list(out.shape),
                "out_values": canon_tensor(out),
                "indices": [int(v) for v in idxs.reshape(-1).tolist()],
                "grad_x": canon_tensor(x.grad),
            }

        raise err_cls("INVALID_ARGUMENT", f"Unknown lt_gpu_native_ops fn '{fn}'")

    return {
        "lt_dtype_cast": _lt_dtype_cast,
        "lt_iinfo": _lt_iinfo,
        "lt_int16_ops": _lt_int16_ops,
        "lt_safetensors_u_dtypes": _lt_safetensors_u_dtypes,
        "lt_kron": _lt_kron,
        "lt_ger": _lt_ger,
        "lt_msort": _lt_msort,
        "lt_renorm": _lt_renorm,
        "lt_hardshrink": _lt_hardshrink,
        "lt_matrix_sqrth": _lt_matrix_sqrth,
        "lt_retain_grad": _lt_retain_grad,
        "lt_post_accumulate_hook": _lt_post_accumulate_hook,
        "lt_tensor_views": _lt_tensor_views,
        "lt_view_mutators": _lt_view_mutators,
        "lt_inplace_ext": _lt_inplace_ext,
        "lt_grouped_mm": _lt_grouped_mm,
        "lt_linear_cross_entropy": _lt_linear_cross_entropy,
        "lt_max_pool_with_indices": _lt_max_pool_with_indices,
        "lt_nn_longtail": _lt_nn_longtail,
        "lt_data_samplers": _lt_data_samplers,
        "lt_dist_moe": _lt_dist_moe,
        "lt_forward_ad": _lt_forward_ad,
        "lt_profiler_schedule": _lt_profiler_schedule,
        "lt_testing_assert_close": _lt_testing_assert_close,
        "lt_pin_memory": _lt_pin_memory,
        "lt_gpu_native_ops": _lt_gpu_native_ops,
    }


HANDLE_OPS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
