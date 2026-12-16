"""Test an installed Fire wheel on single-GPU NanoChat D12, fixed ClimbMix stream."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


class Recovery:
    def __init__(self, path, split, resume, lr_scale):
        self.path, self.split, self.resume = path, split, resume
        self.lr_scale = lr_scale

    def initialize(self, fire, model, opt, engine, seed, train, val):
        self.fire, self.opt = fire, opt
        self.params = dict(model.named_parameters())
        self.engine = engine
        for group in opt.param_groups:
            group["lr"] *= self.lr_scale
        self.ids = [id(g) for g in opt.param_groups if id(g) in engine.groups]
        h = hashlib.sha256()
        for batch in (train, val):
            h.update(batch.tobytes())
        self.meta = dict(seed=seed, step=self.split, batches=h.hexdigest(), lr_scale=self.lr_scale,
                         names=list(self.params), layouts=engine.stats["layouts"])
        if not self.resume:
            return 0
        state = fire.load(self.path, map_location="cpu")
        if state["meta"] != self.meta or len(state["packed"]) != len(self.ids):
            raise ValueError("Wrong training cursor, batches or model layout")
        with fire.no_grad():
            for name, p in self.params.items():
                # Preserve the views of the engine's packed parameter storage.
                p.copy_(state["weights"][name].to(device=p.device))
            opt.load_state_dict(state["optimizer"])
            for key, (mom, var, count) in zip(self.ids, state["packed"]):
                _, dst_m, dst_v, *_ = engine.groups[key]
                dst_m.copy_(mom.to(device="cuda"))
                dst_v.copy_(var.to(device="cuda"))
                engine.updates[key] = count
        if self.digest() != state["sha256"]:
            raise RuntimeError("State differs immediately after restore")
        print("Checkpoint verified", self.split, state["sha256"], flush=True)
        return self.split

    def packed(self):
        return [(self.engine.groups[k][1], self.engine.groups[k][2], self.engine.updates[k])
                for k in self.ids]

    def save(self):
        tmp = self.path.with_suffix(".tmp.safetensors")
        self.fire.save(dict(meta=self.meta, sha256=self.digest(), weights=self.params,
                            optimizer=self.opt.state_dict(), packed=self.packed()), tmp)
        os.replace(tmp, self.path)

    def digest(self):
        h = hashlib.sha256()

        def update(v):
            if isinstance(v, self.fire.Tensor):
                import numpy as np
                a = v.detach().cpu().numpy()
                if not np.isfinite(a).all():
                    raise FloatingPointError("Nonfinite checkpoint tensor")
                h.update(str((a.shape, a.dtype)).encode())
                h.update(a.tobytes())
            else:
                h.update(json.dumps(v, allow_nan=False).encode())

        for name, p in self.params.items():
            update(name)
            update(p)
            for key, value in sorted(self.opt.state.get(p, {}).items()):
                update(key)
                update(value)
        for group in self.packed():
            for value in group:
                update(value)
        return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--split", type=int, default=500)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=["reference", "resume"])
    parser.add_argument("--tmp", type=Path)
    args = parser.parse_args()
    if not 0 < args.lr_scale <= 1:
        parser.error("--lr-scale must be in (0, 1]")
    if not 0 < args.split < args.steps or args.split % 50:
        parser.error("Choose a validation boundary every 50 steps before the end")
    if args.worker:
        # Import the wheel before worker adds development paths.
        import fire
        from fire import _ffi
        if Path(_ffi.get_lib()._name).resolve() != Path(fire.__file__).resolve().parent / "libfire_ffi.so":
            raise RuntimeError("Requires the installed Linux wheel")
        import real_train
        recovery = Recovery(args.tmp/"d12.safetensors", args.split, args.worker == "resume",
                            args.lr_scale)
        result = real_train.train("fire", args.seed, args.steps, args.tmp/"init.npz",
                                  recovery=recovery)
        result.update(lr_scale=args.lr_scale, split=args.split, library=str(_ffi.get_lib()._name))
        (args.out/f"{args.worker}.json").write_text(json.dumps(result, allow_nan=False))
        return

    from profile_backward import environment
    from real_data import ROOT
    if (not (ROOT/"manifest.json").exists() or
            json.loads((ROOT/"manifest.json").read_text())["unique_batches"] < args.steps):
        parser.error(f"Run python benchmark/real_data.py --steps {args.steps} first")
    env = environment(True)
    env.pop("FIRE_FFI_LIB", None)
    env.pop("PYTHONPATH", None)
    args.out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(Path(__file__).with_name("real_train.py")),
                        "--worker", "pytorch", "--seeds", str(args.seed), "--steps", "1",
                        "--snapshot", str(Path(tmp)/"init.npz")], env=env, check=True)
        for mode in ("reference", "resume"):
            subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", mode,
                            "--tmp", tmp], check=True, env=env)
        a, b = [json.loads((args.out/f"{mode}.json").read_text())
                for mode in ("reference", "resume")]
        if (len(a["train"]) != args.steps or a["train"][args.split:] != b["train"]
                or {k:v for k,v in a["val"].items() if int(k) >= args.split} != b["val"]
                or a["final_sha256"] != b["final_sha256"]):
            raise RuntimeError("D12 recovery diverged")
        print("Exact D12 replay", args.steps-args.split, a["final_sha256"])


if __name__ == "__main__":
    main()
