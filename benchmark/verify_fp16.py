"""Reproduce the D12 squared-ReLU overflows or verify the scaled MLP on a built T4."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import worker
from run import worker_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mlp = parser.add_mutually_exclusive_group()
    mlp.add_argument("--original", action="store_true", help="Run the original unscaled MLP")
    mlp.add_argument("--fused", action="store_true", help="Use fused CUDA FP32 arithmetic")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--fp32-backout", action="store_true", help="Use FP32 for final residual and norm")
    precision.add_argument("--fp32-residual", action="store_true", help="Use FP32 for the whole residual stream")
    parser.add_argument("--fused-rms", action="store_true", help="Fuse D12 residual sums, RMSNorm and FP16 cast")
    optimizer = parser.add_mutually_exclusive_group()
    optimizer.add_argument("--polar", action="store_true", help="Also use the experimental Polar Express path")
    optimizer.add_argument("--tc-muon", action="store_true", help="Use Tensor Core products in Muon")
    parser.add_argument("--seeds", nargs="+", type=int, default=[73, 42, 123])
    parser.add_argument("--legacy-restore", action="store_true", help="Restore MLP scale in FP16 for replay")
    parser.add_argument("--updates", type=int, default=48)
    args = parser.parse_args()
    if args.fused_rms and not args.fp32_residual:
        parser.error("--fused-rms requires --fp32-residual")
    if args.original and (args.fp32_backout or args.fp32_residual):
        parser.error("FP32 residual options require a scaled MLP")
    if args.updates < 31:
        parser.error("Run beyond the original seed 73 failure at update 30")
    env = worker_env(8, "scoped")
    env.update(FIRE_FFI_LIB=str(worker.ROOT / "target/release/libfire_ffi.so"),
               LD_LIBRARY_PATH=worker.suite.build_ld_path(), FIRE_CUDA_TILED_ATTN="0",
               FIRE_CUDA_NATIVE_FP16="1", FIRE_CUDA_TC_ATTN_BWD="1",
               FIRE_CUDA_TRAIN_CACHE_MIB="4608", FIRE_CUDA_STACK_INDEXING="1",
               FIRE_MUON_SYMMETRIC="1", FIRE_MUON_COMPACT="1",
               FIRE_MUON_POLAR="5" if args.polar else "0",
               FIRE_MUON_TC="1" if args.tc_muon else "0",
               FIRE_NANOCHAT_FP32_BACKOUT="1" if args.fp32_backout else "0",
               FIRE_NANOCHAT_FP32_RESIDUAL="1" if args.fp32_residual else "0",
               FIRE_NANOCHAT_FUSED_RMS="1" if args.fused_rms else "0",
               FIRE_NANOCHAT_FP32_RESTORE="0" if args.legacy_restore else "1",
               FIRE_NANOCHAT_SCALE_MLP="0" if args.original else "fused" if args.fused else "1")
    failed = False
    for seed in args.seeds:
        cmd = [sys.executable, str(Path(__file__).with_name("muon_trace.py")),
               "gram", str(seed), str(args.updates)]
        result = subprocess.run(cmd, env=env, text=True, capture_output=True)
        row = dict(seed=seed, scaled=not args.original, fused=args.fused, polar=args.polar,
                   fp32_backout=args.fp32_backout or args.fp32_residual, fp32_residual=args.fp32_residual,
                   fused_rms=args.fused_rms, tc_muon=args.tc_muon,
                   fp32_restore=args.fp32_residual and not args.legacy_restore)
        if result.returncode:
            failed = True
            row["error"] = (result.stderr or result.stdout)[-900:]
            if "FloatingPointError: seed=" in result.stderr and result.stdout:
                row["finite_prefix"] = json.loads(result.stdout.splitlines()[-1])
        else:
            row["loss"] = json.loads(result.stdout.splitlines()[-1])
        print(json.dumps(row, allow_nan=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
