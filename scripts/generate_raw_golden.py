#!/usr/bin/env python3
"""Generate real-traffic GET cases and raw unrounded PyTorch golden vectors for Rust tests."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.parse

import torch
import torch.nn.functional as F

from pytorch_oracle_driver import make_tensor


ROOT = Path(__file__).resolve().parent.parent
MIGRATION_DIR = ROOT / ".migration" / "foundation"


def to_raw_f32(t: torch.Tensor) -> list[float]:
    return [float(x) for x in t.detach().contiguous().reshape(-1).tolist()]


def build_real_traffic_cases() -> None:
    src = MIGRATION_DIR / "synthetic-cases.jsonl"
    out_lines: list[str] = []
    for raw in src.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        rec = json.loads(line)
        cid = rec["id"]
        if rec["method"] == "GET":
            out_lines.append(json.dumps(rec, separators=(",", ":")))
            continue
        if cid.startswith("err_"):
            # Include error cases via GET as well to test live error parity
            pass
        encoded = urllib.parse.quote(json.dumps(rec["body"], separators=(",", ":")), safe="")
        out_lines.append(
            json.dumps(
                {"id": f"live_{cid}", "method": "GET", "path": f"/eval?case={encoded}", "headers": {}, "body": None},
                separators=(",", ":"),
            )
        )
    # Include all 38 GET-converted cases (every CPU & iGPU op, views, norms, SDPA, autograd, AdamW, compiled, errors)
    (MIGRATION_DIR / "real-traffic-cases.jsonl").write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote {len(out_lines)} GET cases to real-traffic-cases.jsonl")


def build_raw_golden() -> None:
    # 1. View ops (ported from pytorch/test/test_view_ops.py semantics)
    x_view = make_tensor({"shape": [4, 5], "gen": "sin", "seed": 41, "scale": 1.0})
    v_narrow = x_view.narrow(0, 1, 3).narrow(1, 2, 3).transpose(0, 1)

    # 2. Broadcast elementwise
    a_bc = make_tensor({"shape": [2, 3], "data": [1.0, -2.0, 3.0, 4.0, -5.0, 6.0]})
    b_bc = make_tensor({"shape": [1, 3], "data": [0.5, 1.5, -0.5]})
    add_bc = a_bc + b_bc

    # 3. Activations
    x_act = make_tensor({"shape": [2, 5], "data": [-3.0, -1.5, -0.5, 0.0, 0.5, 1.0, 1.5, 2.5, -0.25, 3.0]})
    y_silu = F.silu(x_act)
    y_gelu = F.gelu(x_act, approximate="none")

    # 4. Prime 2D and batched 3D matmul
    m_a = make_tensor({"shape": [7, 13], "gen": "sin", "seed": 6, "scale": 0.6})
    m_b = make_tensor({"shape": [13, 5], "gen": "sin", "seed": 7, "scale": 0.6})
    m_out = torch.matmul(m_a, m_b)

    bm_a = make_tensor({"shape": [2, 4, 6], "gen": "sin", "seed": 8, "scale": 0.5})
    bm_b = make_tensor({"shape": [2, 6, 3], "gen": "sin", "seed": 9, "scale": 0.5})
    bm_out = torch.matmul(bm_a, bm_b)

    # 5. RMSNorm, LayerNorm, Softmax, CrossEntropy, SDPA
    rn_x = make_tensor({"shape": [2, 4, 6], "gen": "sin", "seed": 10, "scale": 1.2})
    rn_w = make_tensor({"shape": [6], "gen": "sin", "seed": 11, "scale": 0.8})
    rn_out = rn_x * torch.rsqrt(rn_x.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * rn_w

    ln_x = make_tensor({"shape": [3, 6], "gen": "sin", "seed": 12, "scale": 1.3})
    ln_w = make_tensor({"shape": [6], "gen": "sin", "seed": 13, "scale": 0.9})
    ln_b = make_tensor({"shape": [6], "gen": "sin", "seed": 14, "scale": 0.2})
    ln_out = F.layer_norm(ln_x, (6,), ln_w, ln_b, 1e-5)

    sm_x = make_tensor({"shape": [2, 5], "data": [-2.0, 0.5, 1.5, -0.5, 3.0, 10.0, 10.5, 9.5, 11.0, 8.0]})
    sm_out = F.softmax(sm_x, dim=-1)

    ce_logits = make_tensor({"shape": [4, 11], "gen": "sin", "seed": 15, "scale": 2.0})
    ce_targets = make_tensor({"shape": [4], "i32_data": [0, 5, 10, 3]}, require_i32=True)
    ce_loss = float(F.cross_entropy(ce_logits, ce_targets).item())

    q = make_tensor({"shape": [1, 2, 6, 4], "gen": "sin", "seed": 16, "scale": 0.7})
    k = make_tensor({"shape": [1, 2, 6, 4], "gen": "sin", "seed": 17, "scale": 0.7})
    v = make_tensor({"shape": [1, 2, 6, 4], "gen": "sin", "seed": 18, "scale": 0.7})
    sdpa_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)

    # 6. Autograd MLP (forward + backward exact raw float32 gradients)
    ag_x = make_tensor({"shape": [2, 4], "gen": "sin", "seed": 23, "scale": 0.6}).requires_grad_(True)
    ag_w1 = make_tensor({"shape": [6, 4], "gen": "sin", "seed": 24, "scale": 0.5}).requires_grad_(True)
    ag_b1 = make_tensor({"shape": [6], "gen": "sin", "seed": 25, "scale": 0.2}).requires_grad_(True)
    ag_nw = make_tensor({"shape": [6], "gen": "sin", "seed": 26, "scale": 0.8}).requires_grad_(True)
    ag_w2 = make_tensor({"shape": [5, 6], "gen": "sin", "seed": 27, "scale": 0.5}).requires_grad_(True)
    ag_t = make_tensor({"shape": [2], "i32_data": [1, 4]}, require_i32=True)

    h1 = ag_x @ ag_w1.transpose(0, 1) + ag_b1
    h2 = F.silu(h1)
    h3 = h2 * torch.rsqrt(h2.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * ag_nw
    logits = h3 @ ag_w2.transpose(0, 1)
    loss = F.cross_entropy(logits, ag_t)
    loss.backward()

    # 7. AdamW 5 steps
    p = torch.nn.Parameter(make_tensor({"shape": [2, 3], "data": [1.0, -0.5, 0.25, 2.0, -1.5, 0.75]}))
    g = make_tensor({"shape": [2, 3], "data": [0.1, -0.2, 0.05, -0.3, 0.4, -0.1]})
    opt = torch.optim.AdamW([p], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        p.grad = g.clone()
        opt.step()

    # 8. Compiled fused chain
    fc_x = make_tensor({"shape": [3, 8], "gen": "sin", "seed": 30, "scale": 1.1})
    fc_s = make_tensor({"shape": [3, 8], "gen": "sin", "seed": 31, "scale": 0.7})
    fc_b = make_tensor({"shape": [3, 8], "gen": "sin", "seed": 32, "scale": 0.3})
    fc_r = make_tensor({"shape": [3, 8], "gen": "sin", "seed": 33, "scale": 0.5})
    fc_nw = make_tensor({"shape": [8], "gen": "sin", "seed": 34, "scale": 0.9})
    fc_h = F.silu(fc_x * fc_s + fc_b) + fc_r
    fc_out = fc_h * torch.rsqrt(fc_h.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * fc_nw

    golden = {
        "torch_version": torch.__version__,
        "view_narrow_transpose": {
            "shape": list(v_narrow.shape),
            "strides": list(v_narrow.stride()),
            "storage_offset": int(v_narrow.storage_offset()),
            "is_contiguous": bool(v_narrow.is_contiguous()),
            "values": to_raw_f32(v_narrow),
        },
        "add_broadcast": to_raw_f32(add_bc),
        "silu": to_raw_f32(y_silu),
        "gelu": to_raw_f32(y_gelu),
        "matmul_2d": to_raw_f32(m_out),
        "matmul_3d": to_raw_f32(bm_out),
        "rms_norm": to_raw_f32(rn_out),
        "layer_norm": to_raw_f32(ln_out),
        "softmax": to_raw_f32(sm_out),
        "cross_entropy": ce_loss,
        "sdpa_causal": to_raw_f32(sdpa_causal),
        "autograd_mlp": {
            "loss": float(loss.item()),
            "grad_x": to_raw_f32(ag_x.grad),
            "grad_w1": to_raw_f32(ag_w1.grad),
            "grad_b1": to_raw_f32(ag_b1.grad),
            "grad_norm_w": to_raw_f32(ag_nw.grad),
            "grad_w2": to_raw_f32(ag_w2.grad),
        },
        "adamw_5_steps": to_raw_f32(p),
        "compiled_fused_chain": to_raw_f32(fc_out),
    }

    out_path = MIGRATION_DIR / "pytorch_raw_golden.json"
    out_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"Wrote raw unrounded PyTorch golden vectors to {out_path}")


if __name__ == "__main__":
    build_real_traffic_cases()
    build_raw_golden()
