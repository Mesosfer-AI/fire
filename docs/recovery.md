# Checkpoint recovery regression

Install the wheel in a clean virtual environment. Leave `FIRE_FFI_LIB` and
`PYTHONPATH` unset. Run the following from the repository root with that
environment's Python.

```sh
python scripts/release_recovery.py --device cpu --steps 5000
python scripts/release_recovery.py --device cuda --steps 5000
```

Use `--steps 100` for a short CI check. The CUDA run requires an available
GPU and fails on CPU fallback or missing CUDA activity. Each command compares
two interpreters on the same device. It does not compare across devices.

The first process learns an identity mapping using a bias-free FP32 linear
layer with weights of shape `[16, 16]` and 16 synthetic batches of shape
`[32, 16]`. The loss is mean squared error. The test implements momentum
SGD with a velocity tensor stored in `fire.optim.Optimizer.state`. There is
no dropout or stochastic layer. The only random state consumed during
updates belongs to the batch sampler.

After half the updates, immediately after clearing gradients, the process
writes a temporary file with `fire.save` and replaces the checkpoint with
`os.replace` on the same filesystem. It then finishes the run without
reloading. A second process rebuilds the model and optimizer, then restores
the state in this order.

```python
state = fire.load(checkpoint, map_location=device)
model.load_state_dict(state["model"])
optimizer.load_state_dict(state["optimizer"])
sampler.setstate(state["sampler"])
next_step = state["step"]
```

The script requires exact equality of every remaining loss, final FP32
weight and velocity hashes, and final sampler state. It rejects nonfinite
losses and final tensors. For runs of at least 100 updates, the final loss
must be below the initial loss. The JSON output includes execution counters
for both processes. Temporary checkpoints are discarded on exit.

This regression covers a single-device FP32 model and a custom optimizer.

## NanoChat D12 regression on Colab

Use a separate Linux environment that has the Fire wheel installed alongside
the Colab training dependencies (PyTorch with CUDA, NumPy, PyArrow,
tokenizers, nvcc, cuBLAS and NVRTC). Launch from the repository root.
Keep the Colab driver directory on the loader path when adding CUDA libraries.
Prepare the pinned NanoChat source and the CUDA Muon benchmark helper once.

```bash
mkdir -p target
PYTHONPATH=benchmark python - <<'PY'
import worker
s = worker.suite
if not (s.NANOCHAT_DIR / "nanochat/gpt.py").exists():
    s.download_and_extract(s.NANOCHAT_TARBALL, s.NANOCHAT_DIR)
PY
SM=$(python -c "import fire; print('sm_%d%d' % fire.cuda.get_device_capability(0))")
nvcc -O3 -arch="$SM" -shared -Xcompiler -fPIC benchmark/muon.cu -lcublas -o target/muon.so
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 python benchmark/real_data.py --steps 1000
python benchmark/release_d12.py --steps 150 --split 100 --seed 73 --out target/d12-short
python benchmark/release_d12.py --steps 1000 --split 500 --seed 73 --out target/d12-results
python benchmark/release_d12.py --steps 1000 --split 500 --seed 73 --lr-scale 0.5 --out target/d12-half
python benchmark/release_d12.py --steps 1000 --split 500 --seed 73 --lr-scale 0.1 --out target/d12-low
```

Run the commands independently. The 150-step check tests recovery with
default learning rates. On the test T4 the longer default run stopped
after 587 updates with nonfinite loss. The 0.5× run stopped after 706.
Each command scales all optimizer groups for that run only.
The dataset command regenerates the local ClimbMix token stream. PyTorch
creates the initial parameter snapshot. Both measured trajectories use Fire.
The model has 12 blocks, 6 heads of width 128 and a residual stream in FP32.
Each update consumes a distinct [4, 512] batch. The fixed input stream uses
a step cursor and a hash of the training and validation arrays.

The temporary checkpoint includes parameters, NanoChat optimizer state,
native Muon momentum, variance and counters. Restoring into existing views
keeps the packed Muon storage intact. The script checks the tensor digest
at restore time and at the end, all replayed training losses and validation
every 50 steps. Raw trajectories remain in reference.json and resume.json.
This test covers a deterministic single-device setup with identical code
and optimizer settings. `release_d12.py` specifically exercises NanoChat's
custom `MuonAdamW`; native `fire.optim.AdamW` also supports full
`state_dict()` / `load_state_dict()` checkpointing via `fire.save` / `fire.load`.
Distributed sharding, arbitrary LR schedule changes, and power loss need
separate validation.

## Test FP32 MLP projection at default learning rates

The fused FP16 D12 path with full FP32 residuals and scale restoration
uses FP32 output by default. Rebuild the wheel and run in a fresh directory
with the 1,000-batch dataset prepared above.

```bash
python benchmark/check_mlp_projection.py
export FIRE_NANOCHAT_FP32_PROJ=1
for seed in 42 73 123; do
    python benchmark/trace_default_lr.py --control --work target/p$seed --seed $seed --split 450 --steps 1000
done
```

`x.matmul_fp32_out(w.T)` requires two rank-2 FP16 tensors on the same
CUDA device with cuBLAS. Each block reshapes the scaled ReLU² tensor to
[2048, 3072] and multiplies it by the transposed FP16 weight. The [2048, 768]
FP32 result stays in FP32 through the fused residual addition. Backward
multiplies the incoming FP32 gradient by four before casting to FP16 for
the two gradient products. The residual gradient stays in FP32.
Every 50 updates the control logs mean loss over the last 20 batches and
validation loss. A successful run also checks final parameters and optimizer
state for nonfinite values. Use the same projection setting for replay.

## Compare optimizer schedules

Use the same wheel and the initial snapshot for each seed from the FP32
controls above. The snapshot supplies all initial weights. Changing only
`--seed` does not replace those weights. Each command starts with fresh
optimizer state. Use a new output directory when repeating the experiment.

```bash
for seed in 42 73 123; do
    for mode in constant warmup_decay; do
        python benchmark/optimizer_study.py --seed "$seed" --init "target/p$seed/init.npz" \
            --mode "$mode" --steps 1000 --out "target/study/${mode}_$seed.json"
    done
done
```

The schedule scales all ten groups together. The first 50 updates ramp
linearly from 0.02 to 1, followed by 450 updates at 1 and a linear decay
to 0.1 over the last 500. The output stores pre-update loss, post-update
coefficients in block order, and validation after each 50 updates.
Each sampled Muon matrix has [weight RMS before the update, RMS of the
actual change, ratio]. A zero denominator produces null. Measurements
include weight decay and FP32 rounding. Copies to host make these runs
unsuitable for timing.

## Diagnose a default-rate failure

For the historical FP16 projection baseline, run the following commands independently in
the wheel environment. Use a fresh work directory. The control keeps its
initial weights and checkpoint after a failure, which requires several GB
of disk space. It uses the default rate for each parameter group.

```bash
export FIRE_NANOCHAT_FP32_PROJ=0
python benchmark/trace_default_lr.py --control --work target/lr73 --seed 73 --split 550 --steps 1000
python benchmark/trace_default_lr.py --work target/lr73 --seed 73 --split 550 --first 586 --steps 588 --confirm
python benchmark/trace_default_lr.py --control --work target/lr42 --seed 42 --split 550 --steps 1000
python benchmark/trace_default_lr.py --work target/lr42 --seed 42 --split 550 --first 785 --steps 785 --confirm
python benchmark/trace_default_lr.py --work target/lr123 --seed 123 --split 0 --first 505 --steps 507 --confirm
unset FIRE_NANOCHAT_FP32_PROJ
```

The control should reproduce the seed 73 failure after 587 completed
updates on the tested build. The replay checks the checkpoint digest and
records one-based step numbers in `target/lr73/trace.jsonl`. Probes copy
tensors to the CPU, so exclude this run from timing measurements.
`peak` only includes finite elements. The trace stops at the first bad
monitored tensor. With `--confirm`, a failed MLP output projection is
recomputed using its FP16 inputs and weights promoted to FP32 in NumPy.
The same batch runs once under no-grad, with the output kept in FP32
through the residual addition. The script verifies the projection input
is unchanged and reports the replay loss before raising the original
error. The replay does not advance the optimizer. Use a new `--out` path
for each trace.

Seed 123 failed before the first checkpoint at 550. Use `--split 0`
to generate an initial snapshot and trace from update one in a fresh
directory. This mode does not read or write a training checkpoint.

## D12 stability over 3,000 updates

Use the installed wheel built from this checkout, the pinned NanoChat source
and `target/muon.so` from the T4 setup above. Run from the repository root
with a fresh output directory. Preparing the data replaces the cached batches.

```bash
set -e
python benchmark/check_mlp_projection.py
python benchmark/check_scaler.py
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 python benchmark/real_data.py --steps 3000
for seed in 73 42 123; do
    mkdir -p "target/p$seed"
    OMP_NUM_THREADS=8 python benchmark/real_train.py --worker pytorch --steps 1 \
        --seeds "$seed" --snapshot "target/p$seed/init.npz"
    python -u benchmark/optimizer_study.py --seed "$seed" --steps 3000 \
        --init "target/p$seed/init.npz" --out "target/long3/seed$seed.json" \
        --mode decay --x0-cap 0.05 --dynamic-scale --fp32-dw
done
```

PyTorch saves the initial parameters before its first update. Fire starts
from those weights. The linear layers use FP16 operands and write dW directly
to FP32. The scaler starts at 256, doubles after 100 successful updates and
halves on nonfinite gradients. Each retry repeats the same batch before either
optimizer can advance. All learning rates decay linearly to 10% of their
starting values. The x0 group starts at 0.05 and ends at 0.005.

The JSONL files contain periodic measurements. The final JSON includes
all training losses, validation every 50 updates and the failed attempts
as pairs of update number and loss scale. This study runs uninterrupted.
It does not test recovery of the scaler or the schedule.

## Paired D12 benchmark and scaler recovery

Use the installed wheel, T4 helper, 3,000 batches and three initial snapshots
from the preceding section. Once the snapshots exist, skip the optimizer
study when repeating these tests. Run from the checkout root.

```bash
python benchmark/release_d12.py --stable --seed 73 --split 150 --steps 220 \
    --schedule-steps 3000 --out target/d12-stable
python benchmark/paired_d12.py --out target/paired --steps 1000 --schedule-steps 3000
python benchmark/compare_d12.py target/paired
```

The first command checks a temporary checkpoint in a new interpreter.
It verifies the full suffix of training losses, matching validations,
optimizer and weight digest, LR schedule, loss scale and growth counter.
The paired runner times each variant in a fresh process. Use a new output
directory. To repeat a single seed, add `--seeds 73`. The comparison expects
all five variants for each included seed and the same batches and initial
weights as the historical D12 runs. See [T4 results](../report/paired-d12/report.md).
