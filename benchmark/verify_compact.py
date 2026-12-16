"""Verify compact vs symmetric, or --polar / --tc vs compact, on a built T4 checkout."""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import native_muon
import worker
from run import worker_env


def verify(polar=False, tc=False):
    if polar and tc:
        raise ValueError("Choose either --polar or --tc")
    from benchmark_nanochat_colab_t4 import install_fire_torch_compat
    for name in ("rustbpe", "tiktoken"):
        sys.modules[name] = types.ModuleType(name)
    sys.path.insert(0, str(worker.suite.NANOCHAT_DIR))
    f = install_fire_torch_compat(str(worker.ROOT / "python"), compile_mode="eager")
    from nanochat.optim import polar_express_coeffs
    rng = np.random.default_rng(42)
    report = {}
    with f.no_grad():
        # Full tiles followed by one matrix exercise the partial batch too.
        for b, r, c in ((13, 768, 768), (5, 768, 3072), (5, 3072, 768)):
            shape = (b, r, c)
            w = f.from_numpy(rng.standard_normal(shape, dtype=np.float32)*0.01).to(device="cuda")
            engines = []
            for enabled in ("0", "1"):
                os.environ["FIRE_MUON_COMPACT"] = "1" if polar or tc else enabled
                os.environ["FIRE_MUON_POLAR"] = "5" if polar and enabled == "1" else "0"
                os.environ["FIRE_MUON_TC"] = enabled if tc else "0"
                group = dict(params=[f.nn.Parameter(p.clone()) for p in w.unbind(0)],
                             momentum=.95, beta2=.9, lr=.02, weight_decay=.01)
                engines.append((group, native_muon.Engine(f, [group], polar_express_coeffs, True)))
            key = f"{b}x{r}x{c}"
            errors = report[key] = {}
            scales = (0., 1e-6, .01, 1., .01, 0., 1e-4, .1, .01, .01)
            if polar:
                scales = scales * 2
            for step, scale in enumerate(scales):
                grad = f.from_numpy(rng.standard_normal(shape, dtype=np.float32)*scale).to(device="cuda")
                for group, engine in engines:
                    group["ns_steps"] = min(5, step+1)
                    engine.compute(group, grad.unbind(0), [], 0)
                f.synchronize("cuda")
                states = [engine.groups[id(group)][:3] for group, engine in engines]
                for name, a, b1 in zip(("weight", "momentum", "variance"), *states):
                    x, y = a.cpu().numpy(), b1.cpu().numpy()
                    delta = float(np.max(np.abs(x-y)))
                    relative = (polar or tc) and name != "momentum"
                    if relative:
                        delta = float(np.linalg.norm(x-y)/max(np.linalg.norm(x), 1e-15))
                    if not np.isfinite(delta) or delta > (1e-3 if relative else 0):
                        raise RuntimeError(f"{key} update {step+1} {name} error {delta}")
                    errors[name] = max(errors.get(name, 0), delta)
            if polar and r != c:
                calls = engines[1][1].stats["polar_calls"]
                if not calls:
                    raise RuntimeError("Polar path was not exercised")
                errors["polar_calls"] = calls
    print(json.dumps(report, allow_nan=False), flush=True)


if __name__ == "__main__":
    if "verify" in sys.argv:
        verify("--polar" in sys.argv, "--tc" in sys.argv)
    else:
        env = worker_env(8, "scoped")
        env.update(FIRE_FFI_LIB=str(worker.ROOT/"target/release/libfire_ffi.so"),
                   LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_MUON_SYMMETRIC="1",
                   NANOCHAT_DTYPE="float16")
        subprocess.run([sys.executable, str(Path(__file__)), "verify", *sys.argv[1:]], env=env, check=True)
