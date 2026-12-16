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
Prepare the pinned NanoChat source and the T4-specific benchmark helper once.

```bash
mkdir -p target
PYTHONPATH=benchmark python - <<'PY'
import worker
s = worker.suite
if not (s.NANOCHAT_DIR / "nanochat/gpt.py").exists():
    s.download_and_extract(s.NANOCHAT_TARBALL, s.NANOCHAT_DIR)
PY
nvcc -O3 -arch=sm_75 -shared -Xcompiler -fPIC benchmark/muon.cu -lcublas -o target/muon.so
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
and optimizer settings. Distributed sharding, LR schedules, power loss and
the standalone native AdamW wrapper need separate validation.

## Diagnose a default-rate failure

After the preparation above, run the following commands independently in
the wheel environment. Use a fresh work directory. The control keeps its
initial weights and checkpoint after a failure, which requires several GB
of disk space. It uses the default rate for each parameter group.

```bash
python benchmark/trace_default_lr.py --control --work target/lr73 --seed 73 --split 550 --steps 1000
python benchmark/trace_default_lr.py --work target/lr73 --seed 73 --split 550 --first 586 --steps 588 --confirm
python benchmark/trace_default_lr.py --control --work target/lr42 --seed 42 --split 550 --steps 1000
python benchmark/trace_default_lr.py --work target/lr42 --seed 42 --split 550 --first 785 --steps 785 --confirm
python benchmark/trace_default_lr.py --work target/lr123 --seed 123 --split 0 --first 505 --steps 507 --confirm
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
