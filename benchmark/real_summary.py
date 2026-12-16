"""Check paired ClimbMix runs and report validation gaps (Fire minus PyTorch)."""
import json
import math
from pathlib import Path
from statistics import mean
import sys


def summarize(lines, seeds=(73, 42, 123), steps=300):
    runs = {}
    checkpoints = {str(i) for i in range(0, steps, 50)} | {str(steps)}
    for line in lines:
        if not line.startswith("{"):
            continue
        record = json.loads(line)
        if "train" not in record:
            continue
        train, val = record["train"], record["val"]
        key = record["seed"], record["framework"]
        if key in runs or len(train) != steps or set(val) != checkpoints:
            raise ValueError(f"Duplicate or incomplete run {key}")
        if not all(map(math.isfinite, [*train, *val.values()])):
            raise ValueError(f"Non-finite loss {key}")
        runs[key] = dict(train_first=train[0], train_last20=mean(train[-20:]), val=val)
    frameworks = ("pytorch", "fire")
    expected = {(s, f) for s in seeds for f in frameworks}
    if runs.keys() != expected:
        raise ValueError(f"Missing or unexpected runs {expected.symmetric_difference(runs)}")
    pairs = []
    for seed in seeds:
        pt, fire = (runs[seed, f] for f in frameworks)
        if max(abs(pt["train_first"] - fire["train_first"]),
               abs(pt["val"]["0"] - fire["val"]["0"])) > 1e-4:
            raise ValueError(f"Initial loss mismatch for seed {seed}")
        gap = fire["val"][str(steps)] - pt["val"][str(steps)]
        pairs.append(dict(seed=seed, pytorch=pt, fire=fire, final_val_gap=gap))
    final = {f: mean(p[f]["val"][str(steps)] for p in pairs) for f in frameworks}
    return dict(updates_per_run=steps, pairs=pairs, mean_final_val=final,
                mean_gap=final["fire"] - final["pytorch"])


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    with (folder / "real-tc.log").open(encoding="utf8") as log:
        summary = summarize(log)
    (folder / "real-summary.json").write_text(json.dumps(summary, indent=2))
    print(summary["mean_final_val"], "Fire - PyTorch", summary["mean_gap"])
