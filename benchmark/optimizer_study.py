"""Diagnose Fire D12 at fixed batch order using a trace_default_lr init.npz."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from release_d12 import Recovery
from lambda_probe import LambdaProbe
from lr_schedule import Schedule


class Probe(Recovery):
    def __init__(self, args):
        super().__init__(None, 0, False, 1.0)
        self.args = args
        self.samples = []
        self.fp32_dw = getattr(args, "fp32_dw", False)
        self.retries = []

    def initialize(self, fire, model, opt, engine, seed, train, val):
        from muon_ratio import MuonProbe
        super().initialize(fire, model, opt, engine, seed, train, val)
        if self.args.x0_cap is not None:
            group, = [g for g in opt.param_groups
                      if any(p is model.x0_lambdas for p in g["params"])]
            if group["kind"] != "adamw" or len(group["params"]) != 1:
                raise ValueError("Expected a dedicated x0_lambdas AdamW group")
            group["lr"] = min(group["lr"], self.args.x0_cap)
        self.schedule = Schedule(opt, engine, self.args.steps, self.args.mode)
        self.lambdas = LambdaProbe(model)
        self.muon = MuonProbe(model, opt, engine)
        if getattr(self.args, "dynamic_scale", False):
            from dynamic_scaler import DynamicScaler
            from cast_probe import CastProbe
            self.scaler = DynamicScaler(model)
            self.cast = CastProbe(model)
        if self.args.diagnose:
            from cast_probe import CastProbe
            from moment_probe import MomentProbe
            from round_probe import RoundProbe
            self.cast = CastProbe(model)
            self.moments = MomentProbe(model, opt, engine)
            self.rounding = RoundProbe(model, opt, engine)
        self.samples.append(dict(step=0, **self.lambdas.sample()))
        return 0

    def begin(self, step):
        self.step = step
        self.scale = self.schedule.begin(step)
        self.active = step in (1, 2, 10, self.args.steps) or step % 50 == 0
        self.trace = self.args.diagnose and (step in (1, self.args.steps) or step % 100 == 50)
        if self.trace:
            self.cast.begin()
        elif hasattr(self, "scaler") and step % 250 == 0:
            self.cast.begin()

    def retry(self):
        self.retries.append([self.step, self.loss_scale])
        self.cast.outputs.clear()

    def loss(self, value):
        self.value = value

    def gradients(self):
        if hasattr(self, "scaler") and not self.trace and self.cast.handles:
            self.cast_stats = self.cast.after()
        if self.trace:
            self.cast_stats = self.cast.after()
            self.rounding.begin()
        if self.active:
            self.muon.before()

    def updated(self):
        if self.active:
            sample = dict(step=self.step, scale=self.scale, loss=self.value,
                          muon=self.muon.after(), **self.lambdas.sample())
            if hasattr(self, "scaler"):
                sample.update(loss_scale=self.loss_scale, retries=len(self.retries))
                if self.step % 250 == 0:
                    sample.update(cast=self.cast_stats)
            if self.trace:
                sample.update(cast=self.cast_stats, rounding=self.rounding.after(),
                              moments=self.moments.sample())
            self.samples.append(sample)
            with self.args.out.with_suffix(".jsonl").open("a") as f:
                print(json.dumps(sample, allow_nan=False), file=f)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--init", type=Path, required=True)
    parser.add_argument("--mode", choices=["constant", "warmup_decay", "decay"], required=True)
    parser.add_argument("--dynamic-scale", action="store_true")
    parser.add_argument("--fp32-dw", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--x0-cap", type=float, help="Maximum x0 base LR before scheduling")
    parser.add_argument("--diagnose", action="store_true", help="Use target/muon_probe.so")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.x0_cap is not None and not 0 < args.x0_cap < float("inf"):
        parser.error("Expected a positive finite x0 cap")
    if not args.worker:
        from profile_backward import environment
        env = environment(True)
        env.pop("PYTHONPATH", None)
        env.pop("FIRE_FFI_LIB", None)
        env["FIRE_NANOCHAT_FP32_PROJ"] = "1"
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.suffix != ".json" or args.out.exists():
            parser.error("Choose a fresh .json output")
        args.out.with_suffix(".jsonl").touch(exist_ok=False)
        subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:], "--worker"],
                       env=env, check=True)
        return

    import fire  # Load installed wheel before worker adds development paths.
    import real_train
    if args.diagnose:
        import native_muon
        native_muon.LIB = native_muon.LIB.with_name("muon_probe.so")
    initial = hashlib.sha256()
    with args.init.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            initial.update(chunk)
    probe = Probe(args)
    result = real_train.train("fire", args.seed, args.steps, args.init,
                              recovery=probe, probe=probe)
    result.update(samples=probe.samples, mode=args.mode, base_lr=probe.schedule.base,
                  batches=probe.meta["batches"], library=fire.__file__,
                  init_sha256=initial.hexdigest(), x0_cap=args.x0_cap,
                  fp32_dw=args.fp32_dw, dynamic_scale=args.dynamic_scale,
                  retries=probe.retries)
    args.out.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
