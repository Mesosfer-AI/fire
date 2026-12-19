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
    def __init__(self, path, split, resume, lr_scale, *, schedule_steps=None, overflow_step=None):
        self.path, self.split, self.resume = path, split, resume
        self.lr_scale = lr_scale
        self.schedule_steps = schedule_steps
        self.overflow_step = overflow_step
        self.fp32_dw = schedule_steps is not None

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
        if self.schedule_steps is not None:
            from dynamic_scaler import DynamicScaler
            from lr_schedule import Schedule
            group, = [g for g in opt.param_groups if any(p is model.x0_lambdas for p in g["params"])]
            if group["kind"] != "adamw" or len(group["params"]) != 1:
                raise ValueError("Expected a dedicated x0_lambdas AdamW group")
            group["lr"] = min(group["lr"], 0.05)
            # Capture base rates before load_state_dict restores the decayed rates in place.
            self.schedule = Schedule(opt, engine, self.schedule_steps, "decay")
            self.meta.update(mode="decay", schedule_steps=self.schedule_steps,
                             base_lr=list(self.schedule.base), fp32_dw=True, x0_cap=0.05)
            self.scaler = DynamicScaler(model)
            if self.overflow_step is not None:
                self.meta["overflow_step"] = self.overflow_step
                self.x0 = model.x0_lambdas
            self.growth, self.retries = [], []
            self.step = self.split if self.resume else 0
        if not self.resume:
            return 0
        state = fire.load(self.path, map_location="cpu")
        if state["meta"] != self.meta or len(state["packed"]) != len(self.ids):
            raise ValueError("Wrong training cursor, batches or model layout")
        if self.schedule_steps is not None:
            self.scaler.load_state_dict(state["scaler"])
            self.checkpoint_scaler = self.scaler.state_dict()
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
        state = dict(meta=self.meta, sha256=self.digest(), weights=self.params,
                     optimizer=self.opt.state_dict(), packed=self.packed())
        if self.schedule_steps is not None:
            state["scaler"] = self.scaler.state_dict()
            self.checkpoint_scaler = state["scaler"]
        self.fire.save(state, tmp)
        os.replace(tmp, self.path)

    def begin(self, step):
        self.step = step
        self.schedule.begin(step)
        if step == self.overflow_step:
            unscale = self.scaler.unscale
            self.before_overflow = self.scaler.scale

            def inject_once():
                self.scaler.unscale = unscale
                with self.fire.no_grad():
                    self.x0.grad.fill_(float("inf"))
                if unscale():
                    raise RuntimeError("Injected overflow reached the optimizer")
                return False

            self.scaler.unscale = inject_once

    def retry(self):
        self.retries.append([self.step, self.loss_scale])

    def updated(self):
        if self.step == self.overflow_step:
            retries = [e for e in self.retries if e[0] == self.step]
            if (retries != [[self.step, self.before_overflow]]
                    or self.loss_scale != self.before_overflow / 2
                    or self.scaler.state_dict() != dict(scale=self.loss_scale, good_steps=1)):
                raise RuntimeError("Expected one overflow retry at half scale")
        if self.scaler.good_steps == 0:
            self.growth.append([self.step, self.scaler.scale])

    def loss(self, value):
        pass

    def gradients(self):
        pass

    def schedule_state(self):
        return dict(step=self.step, steps=self.schedule.steps, mode=self.schedule.mode,
                    base=list(self.schedule.base), lr=[g["lr"] for g in self.opt.param_groups])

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
        if self.schedule_steps is not None:
            update(self.schedule_state())
            update(self.scaler.state_dict())
        return h.hexdigest()


def compare(a, b, steps, split, stable):
    val_steps = set(range(50, steps + 1, 50)) | {steps}
    if (len(a["train"]) != steps or a["train"][split:] != b["train"]
            or set(map(int, a["val"])) != val_steps | {0}
            or set(map(int, b["val"])) != {k for k in val_steps if k >= split} | {split}
            or any(a["val"][str(k)] != b["val"][str(k)] for k in val_steps if k >= split)
            or a["final_sha256"] != b["final_sha256"]):
        raise RuntimeError("D12 recovery diverged")
    if stable:
        keys = ["scaler", "schedule"]
        if "overflow_step" in a or "overflow_step" in b:
            keys.extend(("checkpoint_scaler", "overflow_step"))
        for key in keys:
            if key not in a or key not in b or a[key] != b[key]:
                raise RuntimeError(f"D12 {key} diverged")
        for key in ("growth", "retries"):
            if [event for event in a[key] if event[0] > split] != b[key]:
                raise RuntimeError(f"D12 {key} diverged")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--split", type=int, default=500)
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--lr-scale", type=float, default=1.0)
    parser.add_argument("--stable", action="store_true",
                        help="Use x0 cap 0.05, decay, FP32 weight gradients and dynamic scaling")
    parser.add_argument("--schedule-steps", type=int, help="Decay horizon (defaults to --steps)")
    parser.add_argument("--overflow-step", type=int,
                        help="Inject Inf once at the stable checkpoint update (must equal --split)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", choices=["reference", "resume"])
    parser.add_argument("--tmp", type=Path)
    args = parser.parse_args()
    if args.overflow_step is not None and (not args.stable or args.overflow_step != args.split):
        parser.error("--overflow-step requires --stable and must equal --split")
    if not 0 < args.lr_scale <= 1:
        parser.error("--lr-scale must be in (0, 1]")
    if not 0 < args.split < args.steps or (not args.stable and args.split % 50):
        parser.error("Choose a split before the end, divisible by 50 unless using --stable")
    if args.stable:
        if args.schedule_steps is None:
            args.schedule_steps = args.steps
        if args.schedule_steps < args.steps:
            parser.error("--schedule-steps must cover --steps")
    elif args.schedule_steps is not None:
        parser.error("--schedule-steps requires --stable")
    if args.worker:
        # Import the wheel before worker adds development paths.
        import fire
        from fire import _ffi
        if Path(_ffi.get_lib()._name).resolve() != Path(fire.__file__).resolve().parent / "libfire_ffi.so":
            raise RuntimeError("Requires the installed Linux wheel")
        import real_train
        recovery = Recovery(args.tmp/"d12.safetensors", args.split, args.worker == "resume",
                            args.lr_scale, schedule_steps=args.schedule_steps,
                            overflow_step=args.overflow_step)
        result = real_train.train("fire", args.seed, args.steps, args.tmp/"init.npz",
                                  recovery=recovery, probe=recovery if args.stable else None)
        if args.stable:
            if args.overflow_step is not None:
                result.update(overflow_step=args.overflow_step, checkpoint_scaler=recovery.checkpoint_scaler)
            result.update(scaler=recovery.scaler.state_dict(), schedule=recovery.schedule_state(),
                          scaler_kernel=recovery.scaler._unscale.__name__,
                          growth=recovery.growth, retries=recovery.retries,
                          fp32_dw=True, x0_cap=0.05, batches=recovery.meta["batches"])
        result.update(lr_scale=args.lr_scale, split=args.split, library=str(_ffi.get_lib()._name))
        (args.out/f"{args.worker}.json").write_text(json.dumps(result, allow_nan=False))
        return

    from profile_backward import environment
    from real_data import ROOT
    if (not (ROOT/"manifest.json").exists() or
            json.loads((ROOT/"manifest.json").read_text())["unique_batches"] < args.steps):
        parser.error(f"Run python benchmark/real_data.py --steps {args.steps} first")
    env = environment(True)
    if args.stable:
        env["FIRE_NANOCHAT_FP32_PROJ"] = "1"
        env["FIRE_SCALER_LEGACY"] = "0"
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
        compare(a, b, args.steps, args.split, args.stable)
        print("Exact D12 replay", args.steps-args.split, a["final_sha256"])


if __name__ == "__main__":
    main()
