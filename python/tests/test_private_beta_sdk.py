"""Comprehensive tests for private-beta Python SDK: CUDA lib hints, AdamW state/scaling, GradScaler, DynamicScaler."""

from __future__ import annotations

import ast
import ctypes
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

import fire
from fire import _ffi, _optim_cuda

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]


def _make_tensor(vals: list[float], shape: list[int] | None = None, *, requires_grad: bool = False) -> fire.Tensor:
    t = fire.tensor(vals, dtype="f32", device="cpu")
    if shape is not None:
        t = t.reshape(shape)
    return t.detach().requires_grad_(requires_grad)


def _cargo_semver_to_pep440(version: str) -> str:
    match = re.fullmatch(r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)\.(\d+))?", version)
    if match is None:
        raise ValueError(f"Unsupported Cargo SemVer version: {version!r}")
    base, pre_kind, pre_num = match.groups()
    if pre_kind is None:
        return base
    suffix = {"alpha": "a", "beta": "b", "rc": "rc"}[pre_kind]
    return f"{base}{suffix}{pre_num}"


class VersionConsistencyTests(unittest.TestCase):
    def test_wheel_version_matches_cargo_workspace(self) -> None:
        cargo = (REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8")
        pkg_sec = re.search(r"^\[workspace\.package\]\r?\n(.*?)(?=^\[|\Z)", cargo, re.M | re.S)
        self.assertIsNotNone(pkg_sec, "[workspace.package] section missing from Cargo.toml")
        match = re.search(r'^version = "([^"]+)"', pkg_sec.group(1), re.M)
        self.assertIsNotNone(match, "workspace.package.version missing from Cargo.toml")
        workspace_version = match.group(1)
        self.assertEqual(_cargo_semver_to_pep440(workspace_version), fire.__version__)
        pinned_list = re.findall(r'^fire-[a-z-]+ = \{ path = "[^"]+", version = "([^"]+)" \}', cargo, re.M)
        self.assertEqual(len(pinned_list), 13, "expected 13 pinned fire-* workspace dependencies")
        self.assertEqual(set(pinned_list), {workspace_version}, "workspace.dependencies fire-* pins drifted")

        lock_text = (REPO_ROOT / "Cargo.lock").read_text(encoding="utf-8")
        lock_entries = re.findall(
            r'\[\[package\]\]\s*\r?\nname = "([^"]+)"\s*\r?\nversion = "([^"]+)"',
            lock_text,
        )
        self.assertEqual(len(lock_entries), lock_text.count("[[package]]"))
        lock_names = [name for name, _ in lock_entries]
        self.assertEqual(lock_names, sorted(lock_names), "Cargo.lock [[package]] entries must be sorted alphabetically")
        self.assertNotIn("fire", lock_names, "Legacy package 'fire' must be renamed to 'fire-ai' in Cargo.lock")
        self.assertNotIn("fire-ml", lock_names, "Package 'fire-ml' must be renamed to 'fire-ai' in Cargo.lock")
        fire_entries = [(name, ver) for name, ver in lock_entries if name.startswith("fire-")]
        expected_workspace_crates = {
            "fire-ai",
            "fire-alloc",
            "fire-backend",
            "fire-cli",
            "fire-compile",
            "fire-data",
            "fire-distributed",
            "fire-distributions",
            "fire-export",
            "fire-ffi",
            "fire-func",
            "fire-nn",
            "fire-optim",
            "fire-sparse",
            "fire-tensor",
            "fire-types",
        }
        self.assertEqual(len(fire_entries), len(expected_workspace_crates))
        self.assertEqual({name for name, _ in fire_entries}, expected_workspace_crates)
        self.assertEqual({ver for _, ver in fire_entries}, {workspace_version})

    def test_publish_workflow_guards_against_transitive_skipped_ancestors(self) -> None:
        workflow_text = (REPO_ROOT / ".github" / "workflows" / "publish.yml").read_text(encoding="utf-8")
        jobs_match = re.search(r"^jobs:\s*\r?\n(.*)\Z", workflow_text, re.M | re.S)
        self.assertIsNotNone(jobs_match, "jobs: section missing from .github/workflows/publish.yml")
        jobs: dict[str, tuple[list[str], str]] = {}
        current_job: str | None = None
        in_needs_list = False
        for line in jobs_match.group(1).splitlines():
            if re.match(r"^[^\s#]", line):
                break
            job_hdr = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
            if job_hdr:
                current_job = job_hdr.group(1)
                jobs[current_job] = ([], "")
                in_needs_list = False
                continue
            if current_job is None:
                continue
            if re.match(r"^    [A-Za-z0-9_-]+:", line):
                in_needs_list = False
            needs_inline = re.match(r"^    needs:\s*\[([^\]]*)\]\s*$", line)
            if needs_inline:
                jobs[current_job] = ([n.strip() for n in needs_inline.group(1).split(",") if n.strip()], jobs[current_job][1])
                continue
            needs_scalar = re.match(r"^    needs:\s*([A-Za-z0-9_-]+)\s*$", line)
            if needs_scalar:
                jobs[current_job] = ([needs_scalar.group(1)], jobs[current_job][1])
                continue
            if re.match(r"^    needs:\s*$", line):
                in_needs_list = True
                continue
            if in_needs_list:
                item = re.match(r"^      -\s*([A-Za-z0-9_-]+)\s*$", line)
                if item:
                    jobs[current_job][0].append(item.group(1))
                continue
            if_match = re.match(r"^    if:\s*(.+?)\s*$", line)
            if if_match:
                jobs[current_job] = (jobs[current_job][0], if_match.group(1).strip().strip('"'))

        self.assertIn("wheel-macos", jobs)
        self.assertIn("inputs.build_macos", jobs["wheel-macos"][1])

        downstream: set[str] = set()
        frontier = {"wheel-macos"}
        while frontier:
            nxt: set[str] = set()
            for name, (deps, _) in jobs.items():
                if name not in downstream and any(dep in frontier for dep in deps):
                    downstream.add(name)
                    nxt.add(name)
            frontier = nxt

        self.assertTrue({"bundle-dist", "publish-testpypi", "publish-pypi"}.issubset(downstream))
        for job_name in sorted(downstream):
            cond = jobs[job_name][1]
            self.assertIn("always()", cond, f"{job_name} must include always() for optional wheel-macos ancestor")
            self.assertIn("!cancelled()", cond, f"{job_name} must include !cancelled()")
        for pub_job, input_key in (
            ("publish-testpypi", "inputs.publish_testpypi"),
            ("publish-pypi", "inputs.publish_pypi"),
        ):
            cond = jobs[pub_job][1]
            self.assertIn("needs.bundle-dist.result == 'success'", cond)
            self.assertIn("github.event_name == 'workflow_dispatch'", cond)
            self.assertIn(input_key, cond)


class CudaLibHintsTests(unittest.TestCase):
    def test_configure_cuda_lib_hints_discovers_site_dirs_and_windows_dlls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cublas_lib = root / "nvidia" / "cublas" / "lib"
            cublas_bin = root / "nvidia" / "cublas" / "bin"
            nvrtc_lib = root / "nvidia" / "cuda_nvrtc" / "lib"
            nvrtc_bin = root / "nvidia" / "cuda_nvrtc" / "bin"
            cuda_bin = root / "cuda_toolkit" / "bin"
            for d in (cublas_lib, cublas_bin, nvrtc_lib, nvrtc_bin, cuda_bin):
                d.mkdir(parents=True)

            added_dirs: list[str] = []

            def fake_add_dll_directory(path: str) -> SimpleNamespace:
                added_dirs.append(path)
                return SimpleNamespace(path=path)

            fake_handles: list[object] = []
            env_patch = {"CUDA_PATH": str(root / "cuda_toolkit")}
            with (
                patch.object(sys, "path", [str(root), str(root), ""]),
                patch.object(sys, "platform", "win32"),
                patch.dict(os.environ, env_patch, clear=False),
                patch.object(os, "add_dll_directory", side_effect=fake_add_dll_directory, create=True),
                patch.object(_ffi, "_CUDA_HINTS_CONFIGURED", False),
                patch.object(_ffi, "_WIN_DLL_DIRS", fake_handles),
            ):
                os.environ.pop("FIRE_PYTHON_SITE_DIRS", None)
                _ffi._configure_cuda_lib_hints()
                site_dirs = os.environ.get("FIRE_PYTHON_SITE_DIRS", "").split(os.pathsep)
                self.assertIn(str(root), site_dirs)
                self.assertEqual(site_dirs.count(str(root)), 1)
                norm_added = {os.path.normcase(str(Path(d).resolve())) for d in added_dirs}
                for expected in (cublas_lib, cublas_bin, nvrtc_lib, nvrtc_bin, cuda_bin):
                    self.assertIn(os.path.normcase(str(expected.resolve())), norm_added)
                self.assertEqual(len(fake_handles), len(added_dirs))

    def test_configure_cuda_lib_hints_preserves_existing_env_var(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            preset = str(root / "custom_site")
            with (
                patch.object(sys, "path", [str(root)]),
                patch.object(sys, "platform", "linux"),
                patch.dict(os.environ, {"FIRE_PYTHON_SITE_DIRS": preset}, clear=False),
                patch.object(_ffi, "_CUDA_HINTS_CONFIGURED", False),
            ):
                _ffi._configure_cuda_lib_hints()
                self.assertEqual(os.environ["FIRE_PYTHON_SITE_DIRS"], preset)


class AdamWStateAndScalingTests(unittest.TestCase):
    def test_adamw_step_grad_scale_and_closure(self) -> None:
        p_ref = _make_tensor([1.0, -2.0, 0.5, 3.0], [2, 2], requires_grad=True)
        p_scaled = _make_tensor([1.0, -2.0, 0.5, 3.0], [2, 2], requires_grad=True)
        g_base = _make_tensor([0.25, -0.5, 0.125, 0.75], [2, 2])
        opt_ref = fire.optim.AdamW([p_ref], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        opt_scaled = fire.optim.AdamW([p_scaled], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        scale = 64.0
        for step_idx in range(3):
            opt_ref.zero_grad()
            opt_scaled.zero_grad()
            p_ref.grad = g_base.clone()
            p_scaled.grad = (g_base * scale).detach()
            if step_idx == 0:
                ret = opt_ref.step(lambda: float((p_ref * g_base).sum().item()))
                self.assertIsInstance(ret, float)
            else:
                self.assertIsNone(opt_ref.step())
            opt_scaled.step(grad_scale=1.0 / scale)

        self.assertTrue(fire.allclose(p_ref, p_scaled, rtol=1e-6, atol=1e-6))

    def test_adamw_state_dict_validation_and_string_keys(self) -> None:
        p0 = _make_tensor([1.0, 2.0, 3.0], requires_grad=True)
        p1 = _make_tensor([-1.0, 0.5], requires_grad=True)
        opt = fire.optim.AdamW([
            {"params": [p0], "lr": 0.05, "betas": (0.85, 0.99), "eps": 1e-7, "weight_decay": 0.02},
            {"params": [p1], "lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0},
        ])
        self.assertEqual(opt.state_dict()["state"], {})

        p0.grad = _make_tensor([0.1, -0.2, 0.3])
        p1.grad = _make_tensor([0.4, -0.5])
        opt.step()
        sd = opt.state_dict()
        self.assertEqual(set(sd["state"].keys()), {0, 1})
        self.assertEqual(sd["state"][0]["step"], 1)
        self.assertIn("exp_avg", sd["state"][0])
        self.assertIn("exp_avg_sq", sd["state"][0])
        self.assertEqual(sd["param_groups"][0]["params"], [0])
        self.assertEqual(sd["param_groups"][1]["params"], [1])

        str_key_sd = {
            "state": {str(k): v for k, v in sd["state"].items()},
            "param_groups": sd["param_groups"],
        }
        p0_b = p0.detach().clone().requires_grad_(True)
        p1_b = p1.detach().clone().requires_grad_(True)
        opt_b = fire.optim.AdamW([{"params": [p0_b], "lr": 0.99}, {"params": [p1_b], "lr": 0.88}])
        opt_b.load_state_dict(str_key_sd)
        self.assertAlmostEqual(opt_b.param_groups[0]["lr"], 0.05, places=6)
        self.assertAlmostEqual(opt_b.param_groups[1]["lr"], 0.01, places=6)
        self.assertTrue(fire.equal(opt_b.state_dict()["state"][0]["exp_avg"], sd["state"][0]["exp_avg"]))

        with self.assertRaises(fire.FireError):
            opt_b.load_state_dict({"state": {}, "param_groups": [sd["param_groups"][0]]})
        with self.assertRaises(fire.FireError):
            opt_b.load_state_dict({
                "state": {0: {"step": 1, "exp_avg": [1.0, 2.0, 3.0], "exp_avg_sq": sd["state"][0]["exp_avg_sq"]}},
                "param_groups": sd["param_groups"],
            })

    def test_adamw_checkpoint_replay_bit_exact_via_fire_save_load(self) -> None:
        w0_a = _make_tensor([0.5, -0.3, 0.8, 0.2, -0.6, 0.4], [2, 3], requires_grad=True)
        b0_a = _make_tensor([0.1, -0.2], [2], requires_grad=True)
        opt_a = fire.optim.AdamW([
            {"params": [w0_a], "lr": 0.03, "betas": (0.9, 0.98), "eps": 1e-8, "weight_decay": 0.02},
            {"params": [b0_a], "lr": 0.01, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0},
        ])
        xs = [_make_tensor([0.1 * (i + 1), -0.2 * (i + 1), 0.3 * (i + 1), -0.1, 0.2, -0.3], [2, 3]) for i in range(6)]
        ys = [_make_tensor([0.5, -0.4, 0.2, 0.1 * (i + 1)], [2, 2]) for i in range(6)]

        def run_step(w: fire.Tensor, b: fire.Tensor, opt: fire.optim.AdamW, idx: int) -> None:
            opt.zero_grad()
            pred = (xs[idx] @ w.transpose(0, 1)) + b
            diff = pred - ys[idx]
            loss = (diff * diff).mean()
            loss.backward()
            opt.step()

        for i in range(3):
            run_step(w0_a, b0_a, opt_a, i)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "adamw_ckpt.fire"
            fire.save({"w": w0_a.detach(), "b": b0_a.detach(), "opt": opt_a.state_dict()}, ckpt)
            for i in range(3, 6):
                run_step(w0_a, b0_a, opt_a, i)

            loaded = fire.load(ckpt, map_location="cpu")
            w0_b = loaded["w"].detach().clone().requires_grad_(True)
            b0_b = loaded["b"].detach().clone().requires_grad_(True)
            opt_b = fire.optim.AdamW([{"params": [w0_b], "lr": 1.0}, {"params": [b0_b], "lr": 1.0}])
            opt_b.load_state_dict(loaded["opt"])
            for i in range(3, 6):
                run_step(w0_b, b0_b, opt_b, i)

        self.assertTrue(fire.equal(w0_a.detach(), w0_b.detach()))
        self.assertTrue(fire.equal(b0_a.detach(), b0_b.detach()))
        sd_a, sd_b = opt_a.state_dict(), opt_b.state_dict()
        for k in (0, 1):
            self.assertEqual(sd_a["state"][k]["step"], sd_b["state"][k]["step"])
            self.assertTrue(fire.equal(sd_a["state"][k]["exp_avg"], sd_b["state"][k]["exp_avg"]))
            self.assertTrue(fire.equal(sd_a["state"][k]["exp_avg_sq"], sd_b["state"][k]["exp_avg_sq"]))

    @unittest.skipIf(torch is None, "PyTorch is not installed")
    def test_adamw_numerical_parity_with_torch(self) -> None:
        torch.manual_seed(17)
        p0_t = torch.nn.Parameter(torch.randn(4, 3, dtype=torch.float32))
        p1_t = torch.nn.Parameter(torch.randn(3, dtype=torch.float32))
        p0_f = fire.from_torch(p0_t.detach().clone(), requires_grad=True)
        p1_f = fire.from_torch(p1_t.detach().clone(), requires_grad=True)
        opt_t = torch.optim.AdamW([
            {"params": [p0_t], "lr": 0.04, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.05},
            {"params": [p1_t], "lr": 0.02, "betas": (0.85, 0.999), "eps": 1e-7, "weight_decay": 0.0},
        ])
        opt_f = fire.optim.AdamW([
            {"params": [p0_f], "lr": 0.04, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.05},
            {"params": [p1_f], "lr": 0.02, "betas": (0.85, 0.999), "eps": 1e-7, "weight_decay": 0.0},
        ])
        for step_idx in range(5):
            g0 = torch.randn_like(p0_t)
            g1 = torch.randn_like(p1_t)
            opt_t.zero_grad(); opt_f.zero_grad()
            p0_t.grad = g0.clone(); p1_t.grad = g1.clone()
            p0_f.grad = fire.from_torch(g0.clone()); p1_f.grad = fire.from_torch(g1.clone())
            opt_t.step(); opt_f.step()
            if step_idx == 2:
                sd_f = opt_f.state_dict()
                opt_f2 = fire.optim.AdamW([{"params": [p0_f], "lr": 0.5}, {"params": [p1_f], "lr": 0.5}])
                opt_f2.load_state_dict(sd_f)
                opt_f = opt_f2
        self.assertTrue(torch.allclose(p0_f.detach().to_torch(), p0_t.detach(), rtol=1e-5, atol=1e-5))
        self.assertTrue(torch.allclose(p1_f.detach().to_torch(), p1_t.detach(), rtol=1e-5, atol=1e-5))


class GradScalerAndDynamicScalerTests(unittest.TestCase):
    def test_grad_scaler_state_dict_save_load_and_custom_optimizer(self) -> None:
        class CustomSGD(fire.optim.Optimizer):
            def __init__(self, params, lr: float = 0.1) -> None:
                super().__init__(params, {"lr": float(lr)})
                self.step_calls = 0

            def step(self, closure=None):
                loss = closure() if closure is not None else None
                self.step_calls += 1
                with fire.no_grad():
                    for g in self.param_groups:
                        lr = g["lr"]
                        for p in g["params"]:
                            if p.grad is not None:
                                p.sub_(p.grad * lr)
                return loss

        p = _make_tensor([2.0, -1.0, 0.5, 4.0], requires_grad=True)
        g = _make_tensor([0.5, -0.25, 0.125, 0.75])
        opt = CustomSGD([p], lr=0.1)
        scaler = fire.amp.GradScaler("cpu", init_scale=256.0, growth_factor=2.0, backoff_factor=0.5, growth_interval=2)

        opt.zero_grad()
        scaler.scale((p * g).sum()).backward()
        scaler.unscale_(opt)
        self.assertEqual(scaler.grad_scale, 1.0)
        self.assertTrue(scaler.step(opt))
        scaler.update()
        self.assertEqual(opt.step_calls, 1)
        sd = scaler.state_dict()
        self.assertEqual(sd, {
            "scale": 256.0, "growth_factor": 2.0, "backoff_factor": 0.5, "growth_interval": 2, "_growth_tracker": 1,
        })

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "scaler.fire"
            fire.save(sd, ckpt)
            loaded = fire.load(ckpt)
        scaler2 = fire.amp.GradScaler("cpu", init_scale=16.0, growth_interval=10)
        scaler2.load_state_dict(loaded)
        self.assertEqual(scaler2.state_dict(), sd)

        # Second finite step triggers growth_interval=2 -> scale doubles to 512.0.
        opt.zero_grad()
        scaler2.scale((p * g).sum()).backward()
        self.assertTrue(scaler2.step(opt))
        scaler2.update()
        self.assertEqual(scaler2.get_scale(), 512.0)
        self.assertEqual(scaler2.state_dict()["_growth_tracker"], 0)

        # Overflow skips CustomSGD step and halves scale to 256.0.
        snap = p.detach().clone()
        opt.zero_grad()
        scaler2.scale((p * g).sum()).backward()
        p.grad = fire.full([4], float("inf"))
        self.assertFalse(scaler2.step(opt))
        scaler2.update()
        self.assertTrue(fire.equal(p.detach(), snap))
        self.assertEqual(scaler2.get_scale(), 256.0)
        self.assertEqual(scaler2.grad_scale, 1.0)

    def test_grad_scaler_enable_deferred_wires_flags_and_adamw_grad_scale(self) -> None:
        fake_grad = SimpleNamespace(dtype="f32", device="cuda:0")
        p = SimpleNamespace(handle=101, grad=fake_grad)
        seen_flags: list[list[int]] = []
        step_scales: list[float] = []

        class FakeAdamW(fire.optim.AdamW):
            def __init__(self) -> None:
                self._param_groups = [{"params": [p], "lr": 0.01}]
                self._handles = [77]
                self._handle = 77
                self._params = [p]

            def __del__(self) -> None:
                pass

            def step(self, closure=None, *, grad_scale: float = 1.0):
                step_scales.append(grad_scale)
                return None

        def fake_unscale_ext(h, arr, flags_arr, count, req_scale, out_gs_ptr):
            self.assertEqual(req_scale, 1)
            seen_flags.append([int(flags_arr[i]) for i in range(count)] if flags_arr is not None else [])
            ctypes.cast(out_gs_ptr, ctypes.POINTER(ctypes.c_double))[0] = 1.0 / 256.0
            return 0

        fake_lib = SimpleNamespace(
            fire_grad_scaler_new=lambda *a: 99,
            fire_grad_scaler_free=lambda h: 0,
            fire_grad_scaler_unscale_grads_ext=fake_unscale_ext,
            fire_grad_scaler_found_inf=lambda h: 0,
            fire_grad_scaler_update=lambda h: 0,
        )
        with patch.object(_ffi, "get_lib", return_value=fake_lib):
            scaler = fire.amp.GradScaler("cpu", init_scale=256.0)
            scaler.enable_deferred([id(p)])
            opt = FakeAdamW()
            scaler.unscale_(opt)
            self.assertEqual(seen_flags[-1], [1])
            self.assertAlmostEqual(scaler.grad_scale, 1.0 / 256.0, places=9)
            self.assertTrue(scaler.step(opt))
            self.assertEqual(step_scales, [1.0 / 256.0])
            scaler.update()
            self.assertEqual(scaler.grad_scale, 1.0)

    def test_grad_scaler_deferred_safe_on_mixed_adamw_and_non_adamw(self) -> None:
        p_def = SimpleNamespace(handle=201, grad=SimpleNamespace(dtype="f32", device="cuda:0"))
        p_f16 = SimpleNamespace(handle=202, grad=SimpleNamespace(dtype="f16", device="cuda:0"))
        p_sgd = SimpleNamespace(handle=203, grad=SimpleNamespace(dtype="f32", device="cuda:0"))
        seen_flags: list[list[int] | None] = []
        step_calls: list[tuple[str, int, float]] = []

        class FakeMixedAdamW(fire.optim.AdamW):
            def __init__(self, groups: list[dict[str, Any]], handles: list[int]) -> None:
                self._param_groups, self._handles, self._handle = groups, handles, handles[0]
                self._params = [p for g in groups for p in g["params"]]

            def __del__(self) -> None:
                pass

        def fake_unscale_ext(h, arr, flags_arr, count, req_scale, out_gs_ptr):
            seen_flags.append([int(flags_arr[i]) for i in range(count)] if flags_arr is not None else None)
            has_ro = flags_arr is not None and any(int(flags_arr[i]) for i in range(count))
            ctypes.cast(out_gs_ptr, ctypes.POINTER(ctypes.c_double))[0] = (1.0 / 256.0) if has_ro else 1.0
            return 0

        fake_lib = SimpleNamespace(
            fire_grad_scaler_new=lambda *a: 88,
            fire_grad_scaler_free=lambda h: 0,
            fire_grad_scaler_unscale_grads_ext=fake_unscale_ext,
            fire_grad_scaler_found_inf=lambda h: 0,
            fire_grad_scaler_update=lambda h: 0,
            fire_adamw_step=lambda h: step_calls.append(("step", int(h), 1.0)) or 0,
            fire_adamw_step_scaled=lambda h, gs: step_calls.append(("scaled", int(h), float(gs))) or 0,
        )
        with patch.object(_ffi, "get_lib", return_value=fake_lib):
            scaler = fire.amp.GradScaler("cpu", init_scale=256.0)
            scaler.enable_deferred([id(p_def), id(p_sgd)])

            # Mixed single-group AdamW (CUDA f32 + CUDA f16): must unscale all in place (no double-unscale).
            opt_mixed = FakeMixedAdamW([{"params": [p_def, p_f16]}], [11])
            self.assertTrue(scaler.step(opt_mixed))
            self.assertIsNone(seen_flags[-1])
            self.assertEqual(step_calls[-1], ("step", 11, 1.0))
            scaler.update()

            # Two-group AdamW (group 0 all deferred CUDA f32, group 1 f16): only group 0 is deferred & scaled.
            opt_split = FakeMixedAdamW([{"params": [p_def]}, {"params": [p_f16]}], [21, 22])
            self.assertTrue(scaler.step(opt_split))
            self.assertEqual(seen_flags[-1], [1, 0])
            self.assertEqual(step_calls[-2:], [("scaled", 21, 1.0 / 256.0), ("step", 22, 1.0)])
            scaler.update()

            # Non-AdamW optimizer must never pass read_only=1 even if its param is in deferred_ids.
            non_adamw_steps: list[int] = []
            opt_other = SimpleNamespace(param_groups=[{"params": [p_sgd]}], step=lambda: non_adamw_steps.append(1))
            self.assertTrue(scaler.step(opt_other))
            self.assertIsNone(seen_flags[-1])
            self.assertEqual(non_adamw_steps, [1])
            scaler.update()

    def test_adamw_load_state_dict_atomic_on_invalid_second_group(self) -> None:
        p0, p1 = _make_tensor([1.0, 2.0], requires_grad=True), _make_tensor([3.0, 4.0], requires_grad=True)
        opt = fire.optim.AdamW([{"params": [p0], "lr": 0.1}, {"params": [p1], "lr": 0.2}])
        p0.grad, p1.grad = _make_tensor([0.5, 0.5]), _make_tensor([0.5, 0.5])
        opt.step()
        before = opt.state_dict()
        bad = {
            "state": before["state"],
            "param_groups": [
                {**before["param_groups"][0], "lr": 0.9},
                {**before["param_groups"][1], "lr": -1.0},
            ],
        }
        with self.assertRaises(_ffi.FireError):
            opt.load_state_dict(bad)
        self.assertAlmostEqual(opt.state_dict()["param_groups"][0]["lr"], 0.1, places=6)

    def test_dynamic_scaler_lifecycle_growth_overflow_and_state_dict(self) -> None:
        p = _make_tensor([1.0, -2.0, 3.0, -0.5], requires_grad=True)
        model = SimpleNamespace(parameters=lambda: [p])
        scaler = fire.amp.DynamicScaler(model)
        self.assertEqual(scaler.scale, 256.0)
        self.assertEqual(scaler.good_steps, 0)
        self.assertEqual(scaler.grad_scale, 1.0)

        # Finite step unscales in place on CPU and increments good_steps.
        p.grad = _make_tensor([256.0, -512.0, 128.0, 64.0])
        self.assertTrue(scaler.unscale())
        self.assertEqual(scaler.good_steps, 1)
        self.assertEqual(scaler.scale, 256.0)
        self.assertTrue(fire.allclose(p.grad, _make_tensor([1.0, -2.0, 0.5, 0.25]), rtol=1e-6, atol=1e-6))

        # Overflow halves scale and resets good_steps & grad_scale.
        p.grad = _make_tensor([float("inf"), 1.0, 2.0, 3.0])
        self.assertFalse(scaler.unscale())
        self.assertEqual(scaler.scale, 128.0)
        self.assertEqual(scaler.good_steps, 0)
        self.assertEqual(scaler.grad_scale, 1.0)

        # Growth boundary at 100 consecutive finite steps doubles scale.
        scaler.scale = 256.0
        scaler.good_steps = 99
        p.grad = _make_tensor([256.0, 0.0, -256.0, 512.0])
        self.assertTrue(scaler.unscale())
        self.assertEqual(scaler.scale, 512.0)
        self.assertEqual(scaler.good_steps, 0)

        # State dict round-trip via fire.save / fire.load (also accepts list of params).
        scaler.good_steps = 37
        sd = scaler.state_dict()
        self.assertEqual(sd["scale"], 512.0)
        self.assertEqual(sd["good_steps"], 37)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "dyn_scaler.fire"
            fire.save(sd, ckpt)
            loaded = fire.load(ckpt)
        scaler2 = fire.amp.DynamicScaler([p])
        scaler2.load_state_dict(loaded)
        self.assertEqual(scaler2.scale, 512.0)
        self.assertEqual(scaler2.good_steps, 37)
        with self.assertRaises(fire.FireError):
            scaler2.load_state_dict({"scale": 512.0, "good_steps": 100})


class MultiAdamWAndHygieneTests(unittest.TestCase):
    def test_optim_exports_and_fp32_coeffs_accuracy(self) -> None:
        self.assertIn("install_multi_adamw", fire.optim.__all__)
        self.assertIn("install_fused_adamw", fire.optim.__all__)
        self.assertIs(fire.optim.install_multi_adamw, _optim_cuda.install_multi_adamw)
        self.assertIs(fire.optim.install_fused_adamw, _optim_cuda.install_fused_adamw)

        raw = (13.0, 0.013, 0.79, 0.997, 1e-10, 0.003)
        got = _optim_cuda.adamw_fp32_coeffs(*raw)
        self.assertEqual(len(got), 6)
        if torch is not None:
            step, lr, b1, b2, eps, wd = (torch.tensor(v, dtype=torch.float32) for v in raw)
            expected = (
                (1 - lr * wd).item(),
                (1 - b1).item(),
                (1 - b2).item(),
                (1 - b2 ** step).item(),
                eps.item(),
                (-(lr / (1 - b1 ** step))).item(),
            )
            for a, b in zip(got, expected):
                self.assertAlmostEqual(a, b, places=6)

    def test_install_multi_adamw_both_call_styles(self) -> None:
        class FakeParam:
            def __init__(self, handle: int) -> None:
                self._handle = handle
                self.dtype = "f32"
                self.device = "cuda:0"
                self.shape = (8, 8)
                self.storage_id = handle

            def is_contiguous(self) -> bool:
                return True

        class FakeScalar:
            def __init__(self, v: float) -> None:
                self._v = v
                self.dtype = "f32"
                self.device = "cpu"
                self.ndim = 0

            def item(self) -> float:
                return self._v

        scalars = tuple(FakeScalar(v) for v in (5.0, 0.01, 0.9, 0.99, 1e-8, 0.02))
        for use_two_arg in (False, True):
            quad = tuple(FakeParam(10 + i) for i in range(4))
            g0 = {"kind": "adamw", "params": [quad[0]]}
            target_mod = SimpleNamespace(adamw_step_fused=Mock())

            def compute(group, _m=target_mod, _q=quad):
                _m.adamw_step_fused(*_q, *scalars)

            opt = SimpleNamespace(param_groups=[g0], _compute_adamw=compute, step=lambda: opt._compute_adamw(g0))
            recorded = []

            def fake_multi(handles, coeffs, count):
                recorded.append((list(handles), list(coeffs), count))
                return 1

            fake_ffi = SimpleNamespace(
                get_lib=lambda: SimpleNamespace(fire_adamw_f32_cuda_multi_step=fake_multi),
                check_nonneg=lambda s: s,
            )
            fake_fire = SimpleNamespace(_ffi=fake_ffi, float32="f32")
            if use_two_arg:
                stats = fire.optim.install_multi_adamw(
                    fake_fire, opt, grad_scale_getter=lambda: 0.25, target_module=target_mod
                )
            else:
                with patch.object(_ffi, "get_lib", return_value=SimpleNamespace(fire_adamw_f32_cuda_multi_step=fake_multi)):
                    stats = fire.optim.install_multi_adamw(
                        opt, grad_scale_getter=lambda: 0.25, target_module=target_mod
                    )
            opt.step()
            self.assertTrue(stats["enabled"])
            self.assertEqual(stats["batches"], 1)
            self.assertEqual(stats["applied"], 1)
            self.assertEqual(recorded[0][0], [10, 11, 12, 13])
            self.assertAlmostEqual(recorded[0][1][6], 0.25, places=6)

    def test_owned_sdk_files_under_line_budget_and_ffi_symbols_bound(self) -> None:
        fire_dir = PYTHON_ROOT / "fire"
        for py_file in sorted(fire_dir.rglob("*.py")):
            lines = len(py_file.read_text(encoding="utf-8").splitlines())
            self.assertLess(lines, 450, f"{py_file.name} has {lines} lines (must be < 450)")
        optim_cuda_lines = len((fire_dir / "_optim_cuda.py").read_text(encoding="utf-8").splitlines())
        self.assertLess(optim_cuda_lines, 240, f"_optim_cuda.py has {optim_cuda_lines} lines (must be < 240)")
        for method_name in (
            "residual_rms768", "mix_rms768", "mlp_residual4", "softcap15",
            "scaled_relu2", "matmul_fp32_out", "linear_fp32_grad",
        ):
            self.assertTrue(callable(getattr(fire.Tensor, method_name, None)), f"Tensor.{method_name} missing")

        sym_re = re.compile(r"^fire_[a-z][a-z0-9_]*$")
        hp_syms: set[str] = set()
        tree = ast.parse((fire_dir / "_ffi_hp.py").read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and sym_re.match(node.value):
                hp_syms.add(node.value)
        for expected in (
            "fire_adamw_step_scaled",
            "fire_adamw_get_param_state",
            "fire_adamw_set_param_state",
            "fire_grad_scaler_unscale_grads_ext",
            "fire_grad_scaler_get_state",
            "fire_grad_scaler_set_state",
        ):
            self.assertIn(expected, hp_syms)


if __name__ == "__main__":
    unittest.main()
