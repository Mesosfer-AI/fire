"""Optional CPU timers for the native backward prelude, using a disposable build."""
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile


def instrument(text):
    anchor = "let topo = build_topo_order_multi(&[self]);"
    if text.count(anchor) != 1:
        raise ValueError("Unexpected backward implementation")
    before, body = text.split(anchor)
    edits = [
        ("let check_targets:", "let topo_us = clock.elapsed().as_micros();\n        let check_targets:"),
        ("let topo_ancestors =", "let checked = clock.elapsed().as_micros();\n        let topo_ancestors ="),
        ("let mut multi_acc =", """let computed = clock.elapsed().as_micros();
        let mut multi_acc ="""),
        ("let run_res =", """let prepared = clock.elapsed().as_micros();
        let nodes = topo.len();
        let run_res ="""),
        ("if !effective_retain {\n            mark_nodes_consumed", """let mark = std::time::Instant::now();
        if !effective_retain {
            mark_nodes_consumed"""),
        ("run_res?;", """let mark_us = mark.elapsed().as_micros();
        eprintln!("FIRE_HOST {} {} {} {} {} {}", nodes, topo_us, checked-topo_us,
                  computed-checked, prepared-computed, mark_us);
        run_res?;"""),
    ]
    for old, new in edits:
        if old not in body:
            raise ValueError(f"Missing anchor {old}")
        body = body.replace(old, new, 1)
    return before + "let clock = std::time::Instant::now();\n        " + anchor + body


def profile(dest):
    import worker
    from profile_backward import environment
    root = worker.ROOT
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp)
        for file in ("Cargo.toml", "Cargo.lock", ".cargo/config.toml"):
            if (root/file).exists():
                (copy/file).parent.mkdir(exist_ok=True)
                shutil.copyfile(root/file, copy/file)
        shutil.copytree(root/"crates", copy/"crates", ignore=shutil.ignore_patterns("target"))
        source = copy/"crates/fire-tensor/src/autograd.rs"
        source.write_text(instrument(source.read_text(encoding="utf8")), encoding="utf8")
        subprocess.run(["cargo", "build", "--locked", "--release", "-p", "fire-ffi", "-j", "2"],
                       cwd=copy, check=True, env=dict(environment(True), CARGO_TARGET_DIR=str(copy/"target")))
        env = environment(True)
        env["FIRE_FFI_LIB"] = str(copy/"target/release/libfire_ffi.so")
        spec = dict(task="train", framework="fire", dtype="float16", scale="d12",
                    warmup=4, steps=10, fused=True, muon_mode="gram")
        p = subprocess.run([sys.executable, str(root/"benchmark/worker.py"), json.dumps(spec)],
                           cwd=root, env=env, text=True, capture_output=True)
        if p.returncode:
            raise RuntimeError(p.stderr[-2000:])
        control = json.loads(p.stdout.rsplit("@@RESULT@@", 1)[1])
        keys = ("nodes", "topo_us", "check_us", "ancestors_us", "prepare_us", "mark_us")
        rows = [dict(zip(keys, map(int, line.split()[1:]), strict=True))
                for line in p.stderr.splitlines() if line.startswith("FIRE_HOST ")]
        if len(rows) != 24:
            raise ValueError(f"Expected 24 backward samples, found {len(rows)}")
        medians = {k: statistics.median(r[k] for r in rows[14:]) for k in keys}
        dest.write_text(json.dumps(dict(control=control, samples=rows,
                                        phase_medians=medians), indent=2))
        print(medians, flush=True)


if __name__ == "__main__":
    profile(Path(sys.argv[1] if len(sys.argv) > 1 else "backward-host.json"))
