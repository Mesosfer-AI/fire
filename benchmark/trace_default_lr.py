"""Replay a D12 checkpoint at unmodified NanoChat learning rates, without timing."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from release_d12 import Recovery


class Trace(Recovery):
    def __init__(self, args):
        super().__init__(args.work / "d12.safetensors", args.split, args.split != 0, 1.0)
        self.first = args.first
        self.output = args.out
        self.active = False
        self.step = args.split
        self.failure = None

    def emit(self, **event):
        with self.output.open("a", encoding="utf8") as stream:
            print(json.dumps(dict(step=self.step, **event), allow_nan=False), file=stream)

    def inspect(self, phase, name, tensor):
        import numpy as np
        x = tensor.detach().cpu().float().numpy()
        finite = np.isfinite(x)
        bad = x.size - int(finite.sum())
        vals = x[finite] if bad else x
        peak = float(max(abs(vals.min()), abs(vals.max()))) if vals.size else None
        event = dict(phase=phase, name=name, dtype=str(tensor.dtype),
                     shape=list(x.shape), peak=peak, nonfinite=bad)
        if bad:
            event.update(nan=int(np.isnan(x).sum()), first=np.argwhere(~finite)[0].tolist())
        self.emit(**event)
        if bad:
            raise FloatingPointError(f"Step {self.step}: {event}")

    def watch(self, module, name):
        original = module.forward

        def forward(x, *args, **kwargs):
            if self.active:
                self.inspect("forward", name + ".in", x)
            y = original(x, *args, **kwargs)
            if self.active:
                try:
                    self.inspect("forward", name + ".out", y)
                except FloatingPointError:
                    if name.endswith(".mlp.c_proj"):
                        self.failure = (name, module, x.detach(), y.detach())
                    raise
            return y

        module.forward = forward

    def initialize(self, fire, model, opt, engine, seed, train, val):
        start = super().initialize(fire, model, opt, engine, seed, train, val)
        self.model, self.train = model, train
        self.emit(phase="restored" if self.resume else "initialized", seed=seed, batches=self.meta["batches"],
                  groups=[(g["kind"], float(g["lr"])) for g in opt.param_groups])
        for i, block in enumerate(model.transformer.h):
            prefix = f"h.{i}."
            for name in ("c_q", "c_k", "c_v", "c_proj"):
                self.watch(getattr(block.attn, name), prefix + "attn." + name)
            self.watch(block.attn, prefix + "attn")
            self.watch(block.mlp.c_fc, prefix + "mlp.c_fc")
            self.watch(block.mlp.c_proj, prefix + "mlp.c_proj")
            self.watch(block, prefix + "residual")
        self.watch(model.lm_head, "lm_head")
        return start

    def confirm_projection(self):
        """Re-evaluate the failed batch only. No backward or parameter changes."""
        import numpy as np
        name, proj, x, y = self.failure
        fire = self.fire
        self.active = False
        mlp = self.model.transformer.h[int(name.split(".")[1])].mlp
        original = mlp.forward
        with fire.no_grad():
            a = x.cpu().float().numpy()
            w = proj.weight.to(dtype=x.dtype).cpu().float().numpy()
            observed = y.cpu().float().numpy()
            ref = a @ w.T
            with np.errstate(over="ignore"):
                overflow = np.isinf(ref.astype(np.float16))
            bad = ~np.isfinite(observed)
            self.emit(phase="fp32_reference", name=name, peak=float(np.abs(ref).max()),
                      rounded_overflow=int(overflow.sum()), observed=int(bad.sum()),
                      same_locations=bool(np.array_equal(bad, overflow)),
                      affected_values=ref[bad].tolist())

            def replay(inputs, *, residual):
                squared = mlp.c_fc(inputs).scaled_relu2()
                np.testing.assert_array_equal(a, squared.cpu().float().numpy())
                projected = fire.from_numpy(np.ascontiguousarray(ref)).to(device=x.device)
                return residual + projected * 4.0

            mlp.forward = replay
            try:
                tokens, targets = [fire.from_numpy(v[self.step-1]).to(device="cuda", dtype=fire.int64)
                                   for v in self.train]
                loss = self.model(tokens, targets=targets).item()
                self.emit(phase="fp32_replay", loss=float(loss) if math.isfinite(loss) else str(loss))
            finally:
                mlp.forward = original

    def state(self, phase):
        for name, p in self.params.items():
            self.inspect(phase, name, p)
            for key, value in self.opt.state.get(p, {}).items():
                if isinstance(value, self.fire.Tensor):
                    self.inspect(phase, name + "." + key, value)
        for i, (mom, var, _) in enumerate(self.packed()):
            self.inspect(phase, f"muon.{i}.momentum", mom)
            self.inspect(phase, f"muon.{i}.variance", var)

    def begin(self, step):
        self.step = step
        self.active = step >= self.first
        if step == self.first:
            self.state("before")

    def loss(self, value):
        self.emit(phase="loss", value=value if math.isfinite(value) else str(value))

    def gradients(self):
        if self.active:
            for name, p in self.params.items():
                if p.grad is not None:
                    self.inspect("gradient", name, p.grad)

    def updated(self):
        if self.active:
            self.state("updated")
        self.active = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="New trace file, default WORK/trace.jsonl")
    parser.add_argument("--seed", type=int, default=73)
    parser.add_argument("--control", action="store_true",
                        help="Create init.npz, save the split checkpoint and train without probes")
    parser.add_argument("--confirm", action="store_true",
                        help="On MLP projection failure also replay that batch with an FP32 projection")
    parser.add_argument("--split", type=int, default=550,
                        help="Checkpoint step, or 0 to trace a fresh run without checkpoint I/O")
    parser.add_argument("--first", type=int, default=586)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.out is None:
        args.out = args.work / "trace.jsonl"
    if args.control and not args.split:
        parser.error("Control requires a positive checkpoint step")
    if not 0 <= args.split < args.steps or args.split % 50:
        parser.error("split must be a validation boundary before the last update")
    if not args.control and not args.split < args.first <= args.steps:
        parser.error("Expected split < first <= steps")
    if not args.worker:
        from profile_backward import environment
        env = environment(True)
        env.pop("PYTHONPATH", None)
        env.pop("FIRE_FFI_LIB", None)
        if args.control or not args.split:
            dest = args.work
            dest.mkdir(exist_ok=True, parents=True)
            if (dest/"d12.safetensors").exists() or (dest/"init.npz").exists():
                parser.error("Use a fresh work directory for each control")
            here = Path(__file__).parent
            subprocess.run([sys.executable, "-u", str(here/"real_train.py"), "--worker",
                            "pytorch", "--steps", "1", "--seeds", str(args.seed),
                            "--snapshot", str(dest/"init.npz")], check=True, env=env)
        if args.control:
            proc = subprocess.run([sys.executable, "-u", str(here/"release_d12.py"),
                                   "--worker", "reference", "--tmp", str(dest), "--out", str(dest),
                                   "--seed", str(args.seed), "--split", str(args.split),
                                   "--steps", str(args.steps)], env=env)
            sys.exit(proc.returncode)
        proc = subprocess.run([sys.executable, "-u", __file__, *sys.argv[1:], "--worker"], env=env)
        sys.exit(proc.returncode)
    import fire
    import real_train
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.touch(exist_ok=False)
    trace = Trace(args)
    print("Wheel", fire.__file__)
    try:
        real_train.train("fire", args.seed, args.steps, args.work/"init.npz",
                         recovery=trace, probe=trace)
    except FloatingPointError:
        if args.confirm and trace.failure is not None:
            trace.confirm_projection()
        raise


if __name__ == "__main__":
    main()
