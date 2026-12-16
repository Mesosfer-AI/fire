"""Check a Fire checkpoint against uninterrupted training in distinct interpreters."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile


def digest(tensor):
    values = tensor.detach().cpu().reshape(-1).tolist()
    if not all(map(math.isfinite, values)):
        raise FloatingPointError("non-finite training state")
    return hashlib.sha256(struct.pack(f"<{len(values)}f", *values)).hexdigest()


def train(args):
    import fire

    model = fire.nn.Linear(16, 16, bias=False, seed=73, device=args.device)
    weight = model.weight
    opt = fire.optim.Optimizer([weight], {"lr": 0.025, "momentum": 0.9})
    sampler = random.Random(42)
    batches = [fire.randn((32, 16), seed=i, device="cpu").to(device=args.device)
               for i in range(16)]
    split = args.steps // 2
    checkpoint = args.directory / "state.safetensors"
    start = 0
    if args.worker == "resume":
        state = fire.load(checkpoint, map_location=args.device)
        start = state["step"]
        if start != split:
            raise ValueError("invalid training cursor")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sampler.setstate(state["sampler"])
    else:
        opt.state[weight]["velocity"] = fire.zeros_like(weight)

    group = opt.param_groups[0]
    velocity = opt.state[weight]["velocity"]
    losses = []
    fire.reset_execution_stats()
    for i in range(start, args.steps):
        x = sampler.choice(batches)
        residual = model(x) - x
        loss = (residual * residual).mean()
        value = float(loss.item())
        if not math.isfinite(value):
            raise FloatingPointError(f"invalid loss at update {i + 1}")
        losses.append(value)
        loss.backward()
        with fire.no_grad():
            velocity.copy_(velocity * group["momentum"] + weight.grad)
            weight.copy_(weight - velocity * group["lr"])
        opt.zero_grad(set_to_none=True)
        if i + 1 == split:
            temporary = checkpoint.with_suffix(".tmp.safetensors")
            fire.save(dict(step=i + 1, model=model.state_dict(), optimizer=opt.state_dict(),
                           sampler=sampler.getstate()), temporary)
            os.replace(temporary, checkpoint)

    stats = fire.execution_stats()
    if args.device == "cuda" and (not stats["cuda_ops"] or stats["cpu_fallback_ops"]):
        raise RuntimeError(f"unexpected execution backend {stats}")
    result = dict(losses=losses, weight=digest(weight), momentum=digest(velocity),
                  sampler=sampler.getstate(), stats=stats)
    (args.directory / args.worker).write_text(json.dumps(result, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--worker", choices=("reference", "resume"), help=argparse.SUPPRESS)
    parser.add_argument("--directory", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error("at least two updates required")
    if args.worker:
        train(args)
        return
    with tempfile.TemporaryDirectory() as folder:
        def run(mode):
            subprocess.run([sys.executable, *(["-I"] if sys.flags.isolated else []),
                            __file__, "--steps", str(args.steps),
                            "--device", args.device, "--worker", mode,
                            "--directory", folder], check=True)
            return json.loads((Path(folder) / mode).read_text())

        reference = run("reference")
        resumed = run("resume")
        split = args.steps // 2
        if reference["losses"][split:] != resumed["losses"]:
            raise RuntimeError("loss replay diverged")
        for key in ("weight", "momentum", "sampler"):
            if reference[key] != resumed[key]:
                raise RuntimeError(f"{key} replay diverged")
        first, last = reference["losses"][0], resumed["losses"][-1]
        if args.steps >= 100 and last >= first:
            raise RuntimeError("training failed to improve")
        print(json.dumps(dict(device=args.device, steps=args.steps, checkpoint=split,
                              matched_losses=len(resumed["losses"]), first_loss=first,
                              final_loss=last, weight=reference["weight"],
                              momentum=reference["momentum"], stats=reference["stats"],
                              resume_stats=resumed["stats"])))


if __name__ == "__main__":
    main()
