"""Run paired D12 ablations in fresh processes, without sampling tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from optimizer_study import Probe

VARIANTS = ("full", "baseline", "no_scale", "no_dw", "no_decay")


WORKERS = VARIANTS + ("legacy", "pytorch")


def worker_environment(name):
    from profile_backward import environment
    env = environment(name != "pytorch")
    env.pop("PYTHONPATH", None)
    env.pop("FIRE_FFI_LIB", None)
    env["FIRE_NANOCHAT_FP32_PROJ"] = "1"
    env["FIRE_SCALER_LEGACY"] = "1" if name == "legacy" else "0"
    return env


class TimedProbe(Probe):
    def __init__(self, variant, horizon):
        super().__init__(SimpleNamespace(
            steps=horizon, x0_cap=0.05, diagnose=False,
            mode="constant" if variant in ("baseline", "no_decay") else "decay",
            dynamic_scale=variant not in ("baseline", "no_scale"),
            fp32_dw=variant not in ("baseline", "no_dw")))
        self.step_ms = []
        self.growth = []

    def begin(self, step):
        self.step = step
        self.schedule.begin(step)

    # Avoid GPU-to-host probe copies within timed steps.
    def gradients(self):
        pass

    def updated(self):
        if hasattr(self, "scaler") and self.scaler.good_steps == 0:
            self.growth.append([self.step, self.scaler.scale])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--schedule-steps", type=int, default=3000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[73, 42, 123])
    parser.add_argument("--variants", choices=WORKERS, nargs="+", default=VARIANTS)
    parser.add_argument("--worker", choices=WORKERS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 10 < args.steps <= args.schedule_steps:
        parser.error("Require 10 < steps <= schedule-steps")
    if not args.worker:
        args.out.mkdir(parents=True, exist_ok=True)
        for i, seed in enumerate(args.seeds):
            order = list(args.variants)
            # Rotate the order to vary which configuration gets the cold GPU.
            shift = ((1 if len(order) % 2 == 0 else 2) * i) % len(order)
            for name in order[shift:] + order[:shift]:
                print("START", name, seed, flush=True)
                subprocess.run([sys.executable, "-u", __file__, "--worker", name,
                                "--seeds", str(seed), "--steps", str(args.steps),
                                "--schedule-steps", str(args.schedule_steps),
                                "--out", str(args.out)], env=worker_environment(name), check=True)
        return

    seed = args.seeds[0]
    dest = args.out / f"{args.worker}_{seed}.json"
    if dest.exists():
        parser.error(f"Existing output {dest}")
    init = Path(f"target/p{seed}/init.npz")
    sha = hashlib.sha256()
    with init.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            sha.update(chunk)
    if args.worker == "pytorch":
        import torch_d12
        result = torch_d12.run(seed, args.steps, init, args.schedule_steps)
    else:
        import fire
        import real_train
        probe = TimedProbe(args.worker, args.schedule_steps)
        result = real_train.train("fire", seed, args.steps, init, recovery=probe, probe=probe)
        result.update(batches=probe.meta["batches"], step_ms=probe.step_ms, retries=probe.retries,
                      growth=probe.growth, library=fire.__file__, base_lr=probe.schedule.base,
                      mode=probe.args.mode, fp32_dw=probe.fp32_dw,
                      dynamic_scale=probe.args.dynamic_scale)
        if hasattr(probe, "scaler"):
            result.update(scaler=probe.scaler.state_dict(),
                          scaler_kernel=probe.scaler._unscale.__name__)
    assert len(result["step_ms"]) == args.steps
    result.update(variant=args.worker, init_sha256=sha.hexdigest(), schedule_steps=args.schedule_steps)
    with dest.open("x") as stream:
        stream.write(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
