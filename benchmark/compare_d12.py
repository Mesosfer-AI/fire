"""Compare paired Fire and PyTorch D12 runs with the same-seed long3k validation trace."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import fmean, median

VARIANTS = ("full", "baseline", "no_scale", "no_dw", "no_decay")
ALL_VARIANTS = VARIANTS + ("legacy", "pytorch")
HISTORY = Path(__file__).resolve().parents[1] / "report/long3k/summary.json"


def _first_diff_step(a, b):
    for i, (x, y) in enumerate(zip(a, b), start=1):
        if x != y:
            return i
    return None


def _active_variants(directory):
    present = tuple(v for v in ALL_VARIANTS if any(directory.glob(f"{v}_[0-9]*.json")))
    if not present:
        raise ValueError("No D12 runs found")
    if any(v in present for v in ("baseline", "no_dw", "no_decay")) and not any(
            v in present for v in ("legacy", "pytorch")):
        return VARIANTS
    if "full" not in present or len(present) < 2:
        raise ValueError(f"Need paired runs including full, found {present}")
    return present


def compare(directory):
    previous = json.loads(HISTORY.read_text())
    history = {r["seed"]: r for r in previous["runs"]}
    active = _active_variants(directory)
    seeds = sorted({int(p.stem.rsplit("_", 1)[1]) for variant in active
                    for p in directory.glob(f"{variant}_[0-9]*.json")})
    if not seeds:
        raise ValueError("No D12 runs found")
    results = {}
    for seed in seeds:
        runs = {}
        for variant in active:
            path = directory / f"{variant}_{seed}.json"
            if not path.is_file():
                raise ValueError(f"Missing paired run {path}")
            run = runs[variant] = json.loads(path.read_text())
            full = runs["full"]
            n = len(full["train"])
            exec_stats = run.get("execution_stats")
            fallback = (variant != "pytorch" and isinstance(exec_stats, dict)
                        and exec_stats.get("cpu_fallback_ops", 0) != 0)
            if (run["seed"] != seed or run["variant"] != variant
                    or run["mode"] != ("constant" if variant in ("baseline", "no_decay") else "decay")
                    or run["fp32_dw"] != (variant not in ("baseline", "no_dw"))
                    or run["dynamic_scale"] != (variant not in ("baseline", "no_scale"))
                    or run["base_lr"] != previous["base_lr"]
                    or run["batches"] != previous["dataset"]["batch_sha256"]
                    or seed in history and run["init_sha256"] != history[seed]["init_sha256"]
                    or any(not run[k] or run[k] != full[k]
                           for k in ("init_sha256", "batches", "schedule_steps"))
                    or not 10 < n <= run["schedule_steps"]
                    or len(run["train"]) != n or len(run["step_ms"]) != n
                    or run["val"].keys() != full["val"].keys() or str(n) not in run["val"]
                    or not all(isfinite(x) for x in run["train"] + list(run["val"].values()))
                    or not all(isfinite(t) and t > 0 for t in run["step_ms"])
                    or fallback):
                raise ValueError(f"Invalid or unpaired data in {path}")

        trace = history.get(seed, {}).get("validation", {})
        historical = trace.get(str(n))
        prefix = {k: v for k, v in trace.items() if int(k) <= n}
        exact = full["val"] == prefix if historical is not None else None
        rows = {}
        results[str(seed)] = dict(updates=n, schedule_steps=full["schedule_steps"],
                                  historical_val=historical, full_val_exact=exact, variants=rows)
        baseline_ms = fmean(runs["baseline"]["step_ms"][10:]) if "baseline" in runs else None
        pytorch_ms = median(runs["pytorch"]["step_ms"][10:]) if "pytorch" in runs else None
        full_ms = median(full["step_ms"][10:])
        for variant, run in runs.items():
            samples = run["step_ms"][10:]
            ms = median(samples)
            mean_ms = fmean(samples)
            last500_ms = fmean(run["step_ms"][-500:]) if n >= 500 else mean_ms
            val = run["val"][str(n)]
            first_diff = _first_diff_step(run["train"], full["train"])
            row = dict(median_ms=ms, mean_ms=mean_ms, last500_ms=last500_ms,
                       tokens_per_s=2048 * 1000 / mean_ms,
                       ms_delta_vs_full=ms - full_ms,
                       ms_pct_vs_full=100 * (ms / full_ms - 1),
                       retries=len(run["retries"]), val=val,
                       val_delta_vs_full=val - full["val"][str(n)],
                       val_delta_vs_history=None if historical is None else val - historical,
                       train_exact_vs_full=first_diff is None,
                       first_different_train_loss_vs_full=first_diff,
                       final_sha256_exact_vs_full=run.get("final_sha256") == full.get("final_sha256"))
            if baseline_ms is not None:
                row["mean_pct_vs_baseline"] = 100 * (mean_ms / baseline_ms - 1)
            if pytorch_ms is not None:
                row["speedup_vs_pytorch"] = pytorch_ms / ms
            for extra in ("peak_cpu_hwm_mib", "vram", "execution_stats", "scaler", "scaler_kernel"):
                if extra in run:
                    row[extra] = run[extra]
            rows[variant] = row
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(compare(parser.parse_args().directory), indent=2, allow_nan=False))
