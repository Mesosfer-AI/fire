#!/usr/bin/env python3
"""PyTorch Golden Oracle driver (CLI and HTTP server) for the Fire Rust Migration Pipeline."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import http.server
import json
import math
import sys
import urllib.parse
from typing import Any

import torch
import torch.nn.functional as F


class ContractError(Exception):
    """Structured error mapped to canonical error codes."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def canon_f32(val: float) -> float:
    rounded = round(float(val), 3)
    return 0.0 if abs(rounded) < 1e-6 else rounded


def canon_tensor(t: torch.Tensor) -> list[float]:
    return [canon_f32(v) for v in t.detach().contiguous().reshape(-1).tolist()]


def make_tensor(spec: dict[str, Any], require_i32: bool = False) -> torch.Tensor:
    shape = spec.get("shape")
    if not isinstance(shape, list) or not all(isinstance(d, int) and d >= 0 for d in shape):
        raise ContractError("INVALID_ARGUMENT", f"Invalid shape: {shape!r}")
    numel = 1
    for d in shape:
        numel *= d

    if "i32_data" in spec:
        vals = spec["i32_data"]
        if len(vals) != numel:
            raise ContractError("SHAPE_MISMATCH", f"Expected {numel} i32 elements, got {len(vals)}")
        return torch.tensor(vals, dtype=torch.int64).reshape(shape)

    if "data" in spec:
        vals = spec["data"]
        if len(vals) != numel:
            raise ContractError("SHAPE_MISMATCH", f"Expected {numel} f32 elements, got {len(vals)}")
        dtype = torch.int64 if require_i32 else torch.float32
        return torch.tensor(vals, dtype=dtype).reshape(shape)

    gen = spec.get("gen")
    if gen == "sin":
        seed = float(spec.get("seed", 0))
        scale = float(spec.get("scale", 1.0))
        vals = [math.sin((i + 1) * 0.37 + seed * 1.13) * scale for i in range(numel)]
        return torch.tensor(vals, dtype=torch.float32).reshape(shape)

    if gen == "mod":
        seed = int(spec.get("seed", 0))
        mod = int(spec.get("mod", 1))
        if mod <= 0:
            raise ContractError("INVALID_ARGUMENT", "mod must be > 0")
        vals = [((i * 7 + seed * 13) % mod) for i in range(numel)]
        return torch.tensor(vals, dtype=torch.int64).reshape(shape)

    raise ContractError("INVALID_ARGUMENT", f"Unsupported tensor spec: {spec!r}")


def _validate_dim(dim: int, ndim: int) -> int:
    if dim < -ndim or dim >= ndim:
        raise ContractError("INVALID_ARGUMENT", f"dim {dim} out of range for ndim={ndim}")
    return dim if dim >= 0 else dim + ndim


def _eval_view_meta(payload: dict[str, Any]) -> dict[str, Any]:
    t = make_tensor(payload["x"])
    for step in payload.get("views", []):
        kind = step.get("kind")
        if kind == "transpose":
            d0 = _validate_dim(int(step["dim0"]), t.ndim)
            d1 = _validate_dim(int(step["dim1"]), t.ndim)
            t = t.transpose(d0, d1)
        elif kind == "narrow":
            dim = _validate_dim(int(step["dim"]), t.ndim)
            start = int(step["start"])
            length = int(step["length"])
            if start < 0 or length < 0 or start + length > t.shape[dim]:
                raise ContractError("OUT_OF_BOUNDS", "narrow range out of bounds")
            t = t.narrow(dim, start, length)
        elif kind == "expand":
            target = list(step["shape"])
            try:
                t = t.expand(target)
            except RuntimeError as exc:
                raise ContractError("SHAPE_MISMATCH", str(exc)) from exc
        elif kind == "reshape":
            target = list(step["shape"])
            try:
                t = t.reshape(target)
            except RuntimeError as exc:
                raise ContractError("SHAPE_MISMATCH", str(exc)) from exc
        else:
            raise ContractError("INVALID_ARGUMENT", f"Unknown view kind: {kind}")

    return {
        "shape": list(t.shape),
        "strides": list(t.stride()),
        "storage_offset": int(t.storage_offset()),
        "is_contiguous": bool(t.is_contiguous()),
        "numel": int(t.numel()),
        "storage_numel": int(t.untyped_storage().nbytes() // t.element_size()),
        "values": canon_tensor(t),
    }


def _eval_elementwise(payload: dict[str, Any]) -> dict[str, Any]:
    fn = str(payload.get("fn", ""))
    a = make_tensor(payload["a"])
    unary_map = {
        "silu": F.silu,
        "gelu": lambda x: F.gelu(x, approximate="none"),
        "relu": F.relu,
        "exp": torch.exp,
        "tanh": torch.tanh,
        "sigmoid": torch.sigmoid,
        "neg": torch.neg,
        "abs": torch.abs,
        "sqrt": torch.sqrt,
        "rsqrt": torch.rsqrt,
    }
    if fn in unary_map:
        out = unary_map[fn](a)
        return {"shape": list(out.shape), "values": canon_tensor(out)}

    if "b" not in payload:
        raise ContractError("INVALID_ARGUMENT", f"Binary op '{fn}' requires tensor 'b'")
    b = make_tensor(payload["b"])
    binary_map = {
        "add": torch.add,
        "sub": torch.sub,
        "mul": torch.mul,
        "div": torch.div,
    }
    if fn not in binary_map:
        raise ContractError("INVALID_ARGUMENT", f"Unknown elementwise fn '{fn}'")
    try:
        out = binary_map[fn](a, b)
    except RuntimeError as exc:
        raise ContractError("SHAPE_MISMATCH", str(exc)) from exc
    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _eval_reduce(payload: dict[str, Any]) -> dict[str, Any]:
    fn = str(payload.get("fn", ""))
    x = make_tensor(payload["x"])
    dim = _validate_dim(int(payload["dim"]), x.ndim)
    keepdim = bool(payload.get("keepdim", False))

    if fn == "sum":
        out = x.sum(dim=dim, keepdim=keepdim)
    elif fn == "mean":
        out = x.mean(dim=dim, keepdim=keepdim)
    elif fn == "var":
        out = x.var(dim=dim, unbiased=False, keepdim=keepdim)
    elif fn == "max":
        out = x.max(dim=dim, keepdim=keepdim).values
    elif fn == "argmax":
        idx = x.argmax(dim=dim, keepdim=keepdim)
        return {
            "shape": list(idx.shape),
            "indices": [int(v) for v in idx.reshape(-1).tolist()],
        }
    elif fn == "softmax":
        out = F.softmax(x, dim=dim)
    elif fn == "log_softmax":
        out = F.log_softmax(x, dim=dim)
    else:
        raise ContractError("INVALID_ARGUMENT", f"Unknown reduce fn '{fn}'")

    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _eval_matmul(payload: dict[str, Any]) -> dict[str, Any]:
    a = make_tensor(payload["a"])
    b = make_tensor(payload["b"])
    if a.ndim not in (2, 3) or b.ndim != a.ndim:
        raise ContractError("SHAPE_MISMATCH", f"Unsupported matmul ranks {a.ndim} and {b.ndim}")
    if a.shape[-1] != b.shape[-2]:
        raise ContractError("SHAPE_MISMATCH", f"Inner dim mismatch: {list(a.shape)} vs {list(b.shape)}")
    if a.ndim == 3 and a.shape[0] != b.shape[0]:
        raise ContractError("SHAPE_MISMATCH", f"Batch dim mismatch: {a.shape[0]} vs {b.shape[0]}")
    out = torch.matmul(a, b)
    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * inv_rms * weight


def _eval_rms_norm(payload: dict[str, Any]) -> dict[str, Any]:
    x = make_tensor(payload["x"])
    w = make_tensor(payload["weight"])
    eps = float(payload.get("eps", 1e-5))
    if w.ndim != 1 or x.shape[-1] != w.shape[0]:
        raise ContractError("SHAPE_MISMATCH", f"rms_norm weight {list(w.shape)} incompatible with {list(x.shape)}")
    out = _rms_norm(x, w, eps)
    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _eval_layer_norm(payload: dict[str, Any]) -> dict[str, Any]:
    x = make_tensor(payload["x"])
    w = make_tensor(payload["weight"])
    b = make_tensor(payload["bias"])
    eps = float(payload.get("eps", 1e-5))
    d = x.shape[-1]
    if w.shape != (d,) or b.shape != (d,):
        raise ContractError("SHAPE_MISMATCH", "layer_norm weight/bias shape mismatch")
    out = F.layer_norm(x, (d,), w, b, eps)
    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _eval_cross_entropy(payload: dict[str, Any]) -> dict[str, Any]:
    logits = make_tensor(payload["logits"])
    targets = make_tensor(payload["targets"], require_i32=True)
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise ContractError("SHAPE_MISMATCH", "cross_entropy expects logits [N, V] and targets [N]")
    vocab = logits.shape[1]
    if (targets < 0).any().item() or (targets >= vocab).any().item():
        raise ContractError("OUT_OF_BOUNDS", f"Target index outside [0, {vocab})")
    loss = F.cross_entropy(logits, targets)
    return {"loss": canon_f32(loss.item())}


def _eval_sdpa(payload: dict[str, Any]) -> dict[str, Any]:
    q = make_tensor(payload["q"])
    k = make_tensor(payload["k"])
    v = make_tensor(payload["v"])
    is_causal = bool(payload.get("is_causal", False))
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ContractError("SHAPE_MISMATCH", "sdpa expects 4D [B, H, T, D] tensors")
    if q.shape[:2] != k.shape[:2] or k.shape[:3] != v.shape[:3] or q.shape[3] != k.shape[3]:
        raise ContractError("SHAPE_MISMATCH", "sdpa q/k/v shapes incompatible")
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _eval_embedding(payload: dict[str, Any]) -> dict[str, Any]:
    weight = make_tensor(payload["weight"])
    indices = make_tensor(payload["indices"], require_i32=True)
    if weight.ndim != 2:
        raise ContractError("SHAPE_MISMATCH", "embedding weight must be 2D [V, D]")
    vocab = weight.shape[0]
    if indices.numel() > 0 and ((indices < 0).any().item() or (indices >= vocab).any().item()):
        raise ContractError("OUT_OF_BOUNDS", f"Embedding index outside [0, {vocab})")
    out = F.embedding(indices, weight)
    return {"shape": list(out.shape), "values": canon_tensor(out)}


def _eval_autograd_mlp(payload: dict[str, Any]) -> dict[str, Any]:
    x = make_tensor(payload["x"]).requires_grad_(True)
    w1 = make_tensor(payload["w1"]).requires_grad_(True)
    b1 = make_tensor(payload["b1"]).requires_grad_(True)
    norm_w = make_tensor(payload["norm_w"]).requires_grad_(True)
    w2 = make_tensor(payload["w2"]).requires_grad_(True)
    targets = make_tensor(payload["targets"], require_i32=True)
    eps = float(payload.get("eps", 1e-5))

    h1 = x @ w1.transpose(0, 1) + b1
    h2 = F.silu(h1)
    h3 = _rms_norm(h2, norm_w, eps)
    logits = h3 @ w2.transpose(0, 1)
    loss = F.cross_entropy(logits, targets)
    loss.backward()

    return {
        "loss": canon_f32(loss.item()),
        "grad_x": canon_tensor(x.grad),
        "grad_w1": canon_tensor(w1.grad),
        "grad_b1": canon_tensor(b1.grad),
        "grad_norm_w": canon_tensor(norm_w.grad),
        "grad_w2": canon_tensor(w2.grad),
    }


def _eval_adamw_step(payload: dict[str, Any]) -> dict[str, Any]:
    p = torch.nn.Parameter(make_tensor(payload["param"]))
    g = make_tensor(payload["grad"])
    lr = float(payload.get("lr", 1e-2))
    beta1 = float(payload.get("beta1", 0.9))
    beta2 = float(payload.get("beta2", 0.999))
    eps = float(payload.get("eps", 1e-8))
    wd = float(payload.get("weight_decay", 0.01))
    steps = int(payload.get("steps", 1))
    if steps < 1:
        raise ContractError("INVALID_ARGUMENT", "steps must be >= 1")

    opt = torch.optim.AdamW([p], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        p.grad = g.clone()
        opt.step()

    return {"shape": list(p.shape), "param": canon_tensor(p)}


def _eval_compiled_fused_chain(payload: dict[str, Any]) -> dict[str, Any]:
    x = make_tensor(payload["x"])
    scale = make_tensor(payload["scale"])
    bias = make_tensor(payload["bias"])
    residual = make_tensor(payload["residual"])
    norm_w = make_tensor(payload["norm_w"])
    eps = float(payload.get("eps", 1e-5))
    h = F.silu(x * scale + bias) + residual
    out = _rms_norm(h, norm_w, eps)
    return {"shape": list(out.shape), "values": canon_tensor(out)}


HANDLERS = {
    "view_meta": _eval_view_meta,
    "elementwise": _eval_elementwise,
    "reduce": _eval_reduce,
    "matmul": _eval_matmul,
    "rms_norm": _eval_rms_norm,
    "layer_norm": _eval_layer_norm,
    "cross_entropy": _eval_cross_entropy,
    "sdpa": _eval_sdpa,
    "embedding": _eval_embedding,
    "autograd_mlp": _eval_autograd_mlp,
    "adamw_step": _eval_adamw_step,
    "compiled_fused_chain": _eval_compiled_fused_chain,
}


def dispatch_payload(payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    op = str(payload.get("op", ""))
    handler = HANDLERS.get(op)
    if handler is None:
        return (
            400,
            {
                "ok": False,
                "error": {"code": "UNKNOWN_OP"},
                "backend_meta": {"engine": "pytorch", "message": f"Unknown op: {op}"},
                "timestamp": utc_now(),
            },
        )
    try:
        res = handler(payload)
        return (
            200,
            {
                "ok": True,
                "op": op,
                "result": res,
                "backend_meta": {"engine": "pytorch", "device": "cpu", "torch": torch.__version__},
                "timestamp": utc_now(),
            },
        )
    except ContractError as err:
        return (
            400,
            {
                "ok": False,
                "error": {"code": err.code},
                "backend_meta": {"engine": "pytorch", "message": err.message},
                "timestamp": utc_now(),
            },
        )
    except Exception as exc:  # noqa: BLE001
        return (
            400,
            {
                "ok": False,
                "error": {"code": "INVALID_ARGUMENT"},
                "backend_meta": {"engine": "pytorch", "message": str(exc)},
                "timestamp": utc_now(),
            },
        )


class OracleHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(
                200,
                {
                    "ok": True,
                    "status": "healthy",
                    "backend_meta": {"engine": "pytorch", "torch": torch.__version__},
                    "timestamp": utc_now(),
                },
            )
            return
        if parsed.path == "/eval":
            qs = urllib.parse.parse_qs(parsed.query)
            raw_case = qs.get("case", [""])[0]
            try:
                payload = json.loads(raw_case)
            except json.JSONDecodeError as exc:
                self._send_json(
                    400,
                    {
                        "ok": False,
                        "error": {"code": "INVALID_ARGUMENT"},
                        "backend_meta": {"engine": "pytorch", "message": f"Invalid JSON: {exc}"},
                        "timestamp": utc_now(),
                    },
                )
                return
            status, body = dispatch_payload(payload)
            self._send_json(status, body)
            return
        self._send_json(
            404,
            {
                "ok": False,
                "error": {"code": "UNKNOWN_OP"},
                "backend_meta": {"engine": "pytorch", "message": f"Unknown path: {parsed.path}"},
                "timestamp": utc_now(),
            },
        )

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != "/eval":
            self._send_json(
                404,
                {
                    "ok": False,
                    "error": {"code": "UNKNOWN_OP"},
                    "backend_meta": {"engine": "pytorch", "message": f"Unknown path: {parsed.path}"},
                    "timestamp": utc_now(),
                },
            )
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            self._send_json(
                400,
                {
                    "ok": False,
                    "error": {"code": "INVALID_ARGUMENT"},
                    "backend_meta": {"engine": "pytorch", "message": f"Invalid JSON: {exc}"},
                    "timestamp": utc_now(),
                },
            )
            return
        status, body = dispatch_payload(payload)
        self._send_json(status, body)


def main() -> int:
    parser = argparse.ArgumentParser(description="PyTorch Golden Oracle Driver")
    sub = parser.add_subparsers(dest="cmd", required=True)

    ev = sub.add_parser("eval", help="Evaluate a single JSON payload from stdin or --json")
    ev.add_argument("--json", dest="json_str")

    srv = sub.add_parser("serve", help="Run HTTP oracle server")
    srv.add_argument("--host", default="127.0.0.1")
    srv.add_argument("--port", type=int, default=18000)

    args = parser.parse_args()
    if args.cmd == "eval":
        raw = args.json_str if args.json_str is not None else sys.stdin.read()
        payload = json.loads(raw)
        status, body = dispatch_payload(payload)
        print(json.dumps(body, separators=(",", ":")))
        return 0 if status == 200 else 1

    server = http.server.ThreadingHTTPServer((args.host, args.port), OracleHandler)
    print(f"PyTorch oracle listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
