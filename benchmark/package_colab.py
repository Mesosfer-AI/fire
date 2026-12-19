"""Package the local Fire source and runners in a single uploadable notebook."""
import base64
import hashlib
import io
import json
import lzma
from pathlib import Path
import subprocess
import textwrap
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def bundle():
    tracked = git("ls-files", "crates", "python/fire", "Cargo.lock", "Cargo.toml",
                  ".cargo/config.toml", "LICENSE", "LICENSE-APACHE", "pyproject.toml",
                  "setup.py", "MANIFEST.in", "README.md", "report/long3k/summary.json").splitlines()
    files = [name for name in tracked if (ROOT / name).is_file()]
    files += ["crates/fire-backend/src/cuda/attention_sm75.cu", "benchmark/run.py", "benchmark/worker.py",
              "benchmark/baselines/t4-9e9523e7.json", "benchmark/baselines/t4-791c7901.json",
              "benchmark/muon.cu", "benchmark/native_muon.py", "benchmark/scaler.cu",
              "benchmark/dynamic_scaler.py", "benchmark/check_scaler.py", "benchmark/check_mlp_projection.py",
              "benchmark/bench_scaler.py", "benchmark/lr_schedule.py", "benchmark/lambda_probe.py",
              "benchmark/muon_ratio.py", "benchmark/cast_probe.py", "benchmark/moment_probe.py",
              "benchmark/round_probe.py", "benchmark/optimizer_study.py", "benchmark/release_d12.py",
              "benchmark/paired_d12.py", "benchmark/compare_d12.py", "benchmark/torch_d12.py",
              "benchmark/verify_compact.py", "benchmark/profile_muon.py", "benchmark/muon_trace.py",
              "benchmark/profile_fp16.py", "benchmark/verify_fp16.py", "benchmark/cache_sweep.py",
              "benchmark/verify_static.py", "benchmark/verify_tensorcore.py",
              "benchmark/check_scaled_relu2.py", "benchmark/benchmark_residual.py", "benchmark/real_train.py",
              "benchmark/compare_forward.py", "benchmark/profile_forward.py",
              "benchmark/real_data.py", "benchmark/real_summary.py", "benchmark/profile_backward.py",
              "benchmark/profile_backward_host.py", "benchmark/check_softcap.py",
              "scripts/run_colab_t4_suite.py", "scripts/benchmark_nanochat_colab_t4.py",
              "scripts/release_smoke.py", "scripts/release_recovery.py", "scripts/release_gpu.py"]
    buf = io.BytesIO()
    digest = hashlib.sha256()
    with zipfile.ZipFile(buf, "w") as z:
        # Include newly created source modules and both tracked and untracked benchmark tests.
        files.extend(git("ls-files", "--others", "--exclude-standard",
                         ":(glob)crates/**/*.rs", ":(glob)crates/**/*.cu").splitlines())
        files.extend(name for name in git("ls-files", "benchmark/test_*.py").splitlines()
                     if (ROOT / name).is_file())
        files.extend(git("ls-files", "--others", "--exclude-standard", "benchmark/test_*.py").splitlines())
        for name in sorted(set(files)):
            data = (ROOT / name).read_bytes()
            digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
            z.writestr(zipfile.ZipInfo(name), data)
        z.writestr(zipfile.ZipInfo("source.json"), json.dumps(
            {"base_commit": git("rev-parse", "HEAD"), "snapshot_sha256": digest.hexdigest()}))
    return lzma.compress(buf.getvalue(), preset=4)


def main():
    payload = bundle()
    encoded = base64.b64encode(payload).decode()
    sha = hashlib.sha256(payload).hexdigest()
    cells = []

    def cell(code, kind="code"):
        item = dict(cell_type=kind, metadata={}, source=textwrap.dedent(code).strip().splitlines(True))
        if kind == "code":
            item.update(outputs=[], execution_count=None)
        cells.append(item)

    cell(f"""
    # Fire vs PyTorch · NanoChat
    Snapshot lokal {git("rev-parse", "--short", "HEAD")}. Pilih **Runtime → Change runtime type → T4 GPU**, lalu **Run all**.
    Profil full dengan `latest` memakai Muon Tensor Core dan residual FP32 pada Fire D12 FP16.
    Aktifkan `REAL_DATA` untuk menjalankan 300 update per seed pada Fire dan PyTorch setelah benchmark.
    Uji ini mengunduh dua shard ClimbMix dan membutuhkan pyarrow serta tokenizers.
    Source Fire sudah disertakan. Setup membutuhkan internet untuk Rust, dependensi Cargo dan NanoChat.
    Setelah benchmark GPU, jalankan `subprocess.run([sys.executable, "benchmark/benchmark_residual.py"], cwd=root, check=True)` di sel baru untuk menguji gradien dan mengukur training step dengan dan tanpa fusi RMSNorm.
    Untuk menguji stabilitas, jalankan `subprocess.run([sys.executable, "benchmark/verify_fp16.py", "--fused", "--fp32-residual", "--fused-rms", "--updates", "200"], cwd=root, check=True)`.
    Hapus `"--fused-rms"` untuk mengulang pembanding dengan residual FP32 dan RMSNorm terpisah.
    Untuk membandingkan Muon compact dan Tensor Core setelah build GPU, jalankan `subprocess.run([sys.executable, "benchmark/benchmark_residual.py", "--tc-muon"], cwd=root, check=True)`.
    Uji stabilitas 300 update dengan `subprocess.run([sys.executable, "benchmark/verify_fp16.py", "--fused", "--fp32-residual", "--fused-rms", "--tc-muon", "--updates", "300"], cwd=root, check=True)`.
    Pengukuran kecepatan memakai input sintetis. Speedup di atas 1 berarti Fire lebih cepat.
    """, "markdown")
    cell("""
    #@title Konfigurasi
    PROFILE = "full" #@param ["quick", "full", "cpu"]
    AB = "latest" #@param ["latest", "polar", "compact", "symmetric", "tensorcore", "static", "fp16", "gram", "engine", "muon", "attention"]
    REAL_DATA = True #@param {type:"boolean"}
    THREADS = 8 #@param {type:"integer"}
    WORKERS = "scoped" #@param ["scoped", "persistent"]
    """)
    cell('''
    #@title Ekstrak snapshot Fire dan siapkan Rust
    import base64, hashlib, io, lzma, os, shutil, subprocess, sys, tempfile, uuid, zipfile
    from pathlib import Path
    import torch
    if PROFILE != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("Aktifkan GPU di menu Runtime.")
        print(torch.cuda.get_device_name(0), torch.__version__)
    root = Path(tempfile.mkdtemp(prefix="fire-", dir="/content"))
    payload = base64.b64decode("""PAYLOAD""")
    assert hashlib.sha256(payload).hexdigest() == "HASH"
    with zipfile.ZipFile(io.BytesIO(lzma.decompress(payload))) as archive:
        archive.extractall(root)
    os.environ["PATH"] = str(Path.home() / ".cargo/bin") + ":" + os.environ["PATH"]
    if not shutil.which("cargo"):
        subprocess.run(["curl", "-fsSL", "https://sh.rustup.rs", "-o", str(root / "rustup.sh")], check=True)
        subprocess.run(["sh", str(root / "rustup.sh"), "-y", "--profile", "minimal"], check=True)
    print(root)
    '''.replace("HASH", sha).replace("PAYLOAD", "\n".join(
        "    " + encoded[i:i+120] for i in range(0, len(encoded), 120))))
    cell("""
    #@title Jalankan benchmark
    output = root / ("results-" + uuid.uuid4().hex[:8])
    result = subprocess.run([sys.executable, "-u", "benchmark/run.py", "--profile", PROFILE,
                             "--ab", AB, "--threads", str(THREADS), "--workers", WORKERS, "--out", str(output)], cwd=root)
    print("Exit code", result.returncode)
    if REAL_DATA and PROFILE == "full" and AB == "latest":
        subprocess.run([sys.executable, "benchmark/real_data.py"], cwd=root, check=True)
        shutil.copyfile(root / "target/climbmix/manifest.json", output / "manifest.json")
        with (output / "real-tc.log").open("w") as log:
            proc = subprocess.Popen([sys.executable, "-u", "benchmark/real_train.py"], cwd=root,
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if len(line) < 400:
                    print(line, end="")
            if proc.wait():
                raise RuntimeError("ClimbMix failed, inspect real-tc.log")
        subprocess.run([sys.executable, "benchmark/real_summary.py", str(output)], cwd=root, check=True)
    """)
    cell("""
    #@title Periksa hasil dan unduh ZIP
    import json, pandas as pd
    from google.colab import files
    raw = json.loads((output / "raw.json").read_text())
    print("Selesai", raw["environment"].get("complete", False))
    print("Masalah", raw["issues"])
    trace = raw["runs"].get("trace/d12/float16/pytorch", {})
    print("Revisi PyTorch", trace.get("git_version"), "SDPA", trace.get("attention_ops"))
    for label in ("previous", "baseline"):
        if (output / (label + ".csv")).exists():
            print(raw["environment"][label]["file"], raw["environment"][label]["warnings"])
            display(pd.read_csv(output / (label + ".csv")))
    for case, check in raw["checks"].items():
        print(case, check)
    df = pd.read_csv(output / "comparison.csv")
    display(df[df.metric.isin(["step_ms", "tok_per_s", "vram_active_peak_mib", "B1/tpot_ms", "median_ms"])])
    files.download(shutil.make_archive(str(output), "zip", output))
    """)
    notebook = dict(nbformat=4, nbformat_minor=4, cells=cells,
                    metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3")))
    dest = HERE / "Fire_vs_PyTorch.ipynb"
    dest.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf8")
    print(dest, dest.stat().st_size)


if __name__ == "__main__":
    main()
