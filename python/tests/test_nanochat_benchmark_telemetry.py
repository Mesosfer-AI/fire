"""Regression tests for execution counts collected around timed NanoChat steps."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "benchmark_nanochat_colab_t4.py"
SPEC = importlib.util.spec_from_file_location("nanochat_telemetry_benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(benchmark)


class NanoChatBenchmarkTelemetryTests(unittest.TestCase):
    def test_projection_flattens_tokens_and_preserves_legacy_switch(self):
        for enabled in ("0", "1"):
            weight = Mock(shape=(768, 3072))
            original = Mock()
            proj = SimpleNamespace(weight=weight, forward=original)
            mlp = SimpleNamespace(c_fc=None, c_proj=proj)
            model = SimpleNamespace(transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp)]))
            with patch.dict(benchmark.os.environ, FIRE_NANOCHAT_FP32_PROJ=enabled):
                benchmark.install_scaled_mlp(model, None, fused=True, restore_fp32=True)
            if enabled == "0":
                self.assertIs(proj.forward, original)
                continue
            x = Mock(shape=(4, 512, 3072), dtype="float16")
            proj.forward(x)
            x.reshape.assert_called_once_with(-1, 3072)
            weight.to.assert_called_once_with("float16")
            weight.to.return_value.transpose.assert_called_once_with(0, 1)
            mm = x.reshape.return_value.matmul_fp32_out
            mm.assert_called_once_with(weight.to.return_value.transpose.return_value)
            mm.return_value.reshape.assert_called_once_with(4, 512, 768)

    def test_fused_residual_routes_both_branches(self):
        stream, skip, after_attn, attn_result, mlp_result = [Mock() for _ in range(5)]
        stream.residual_rms768.return_value = (after_attn, "attn_input")
        after_attn.residual_rms768.return_value = (10, "mlp_input")
        mlp_result.float.return_value = 2
        block = SimpleNamespace(attn=Mock(return_value=attn_result), mlp=Mock(return_value=mlp_result))
        out = benchmark.fused_residual_block(block, stream, None, (), 512, None, skip=skip)
        stream.residual_rms768.assert_called_once_with(skip)
        block.attn.assert_called_once_with("attn_input", None, (), 512, None)
        after_attn.residual_rms768.assert_called_once_with(attn_result)
        block.mlp.assert_called_once_with("mlp_input")
        self.assertEqual(out, 12)

    def test_fp32_stream_preserves_large_residual_and_half_branches(self):
        import torch

        calls = []

        def norm(x):
            self.assertEqual(x.dtype, torch.float32)
            return torch.nn.functional.rms_norm(x, (2,))

        def branch(x, *args):
            self.assertEqual(x.dtype, torch.float16)
            calls.append(x.dtype)
            return x * 1024

        block = SimpleNamespace(attn=branch, mlp=branch)
        initial = torch.tensor([[65248., 1500.]], requires_grad=True)
        x = initial
        for _ in range(12):
            x = benchmark.fp32_residual_block(block, norm, x, None, None, None, None)
        self.assertEqual(len(calls), 24)
        self.assertEqual(x.dtype, torch.float32)
        self.assertGreater(x.max().item(), torch.finfo(torch.float16).max)
        self.assertTrue(torch.isfinite(x).all())
        x.sum().backward()
        self.assertTrue(torch.isfinite(initial.grad).all())

    def test_fp32_backout_is_instance_local_and_restores_dtype(self):
        import torch

        class GPT:
            def forward(self, x, x_backout):
                x0 = x
                norm = self.norm
                if x_backout is not None:
                    x = x - self.backout_lambda.to(x.dtype) * x_backout
                x = norm(x)
                return x

        original, model = GPT(), GPT()
        original.norm = model.norm = torch.nn.functional.normalize
        original.backout_lambda = model.backout_lambda = torch.tensor(-1.0)
        x = torch.tensor([[48640., 12.]], dtype=torch.float16, requires_grad=True)
        mid = torch.tensor([[25456., 30.]], dtype=torch.float16, requires_grad=True)
        benchmark.install_fp32_backout(model)
        self.assertFalse(torch.isfinite(original.forward(x, mid)).all())
        out = model.forward(x, mid)
        self.assertEqual(out.dtype, x.dtype)
        self.assertTrue(torch.isfinite(out).all())
        out.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all() and torch.isfinite(mid.grad).all())
        class OtherGPT:
            def forward(self, x):
                return x

        with self.assertRaises(RuntimeError):
            benchmark.install_fp32_backout(OtherGPT())

    def test_scaled_mlp_only_applies_to_fire_d12_fp16(self):
        model, mod = object(), object()
        with patch.object(benchmark, "install_scaled_mlp") as install, patch.dict(
            benchmark.os.environ, FIRE_NANOCHAT_SCALE_MLP="1", FIRE_NANOCHAT_FP32_BACKOUT="0",
            FIRE_NANOCHAT_FP32_RESIDUAL="0"
        ):
            for framework, dtype, scale in (("pytorch", "float16", "d12"),
                                            ("fire", "float32", "d12"),
                                            ("fire", "float16", "d6")):
                self.assertFalse(benchmark.configure_fp16_mlp(model, mod, framework, dtype, scale))
            self.assertTrue(benchmark.configure_fp16_mlp(model, mod, "fire", "float16", "d12"))
            benchmark.os.environ["FIRE_NANOCHAT_SCALE_MLP"] = "0"
            self.assertFalse(benchmark.configure_fp16_mlp(model, mod, "fire", "float16", "d12"))
            del benchmark.os.environ["FIRE_NANOCHAT_SCALE_MLP"]
            self.assertFalse(benchmark.configure_fp16_mlp(model, mod, "fire", "float16", "d12"))
            install.assert_called_once_with(model, mod, fused=False, restore_fp32=False)
            benchmark.os.environ["FIRE_NANOCHAT_SCALE_MLP"] = "fused"
            self.assertTrue(benchmark.configure_fp16_mlp(model, mod, "fire", "float16", "d12"))
            install.assert_called_with(model, mod, fused=True, restore_fp32=False)

    def test_restore_after_projection_uses_fp32_range(self):
        import torch
        mlp = SimpleNamespace(c_fc=lambda t: t, c_proj=lambda t: t)
        model = SimpleNamespace(transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp)]))
        x = torch.tensor([300.], dtype=torch.float16, requires_grad=True)
        benchmark.install_scaled_mlp(model, torch, restore_fp32=True)
        y = mlp.forward(x)
        self.assertEqual(y.dtype, torch.float32)
        # The projection input is still rounded to half, before restoring the scale.
        torch.testing.assert_close(y, x.float().square(), rtol=5e-4, atol=0)
        self.assertGreater(y.item(), torch.finfo(torch.float16).max)
        y.sum().backward()
        self.assertEqual(x.grad.item(), 600.)

    def test_fused_mlp_calls_tensor_kernel_and_restores_scale(self):
        hidden = Mock()
        hidden.scaled_relu2.return_value = 9.0
        mlp = SimpleNamespace(c_fc=lambda x: hidden, c_proj=lambda x: 2 * x, forward=None)
        model = SimpleNamespace(transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp)]))
        benchmark.install_scaled_mlp(model, None, fused=True)
        self.assertEqual(mlp.forward(6), 72)
        hidden.scaled_relu2.assert_called_once_with()

    def test_fp16_mlp_large_relu_square_and_backward(self):
        import torch
        # Peaks captured on the original D12 T4 run, plus a negative input.
        x = torch.tensor([261., 263.25, -1.], dtype=torch.float16, requires_grad=True)
        weight = torch.tensor([[.125, .0625, .25]], dtype=x.dtype, requires_grad=True)
        self.assertTrue(torch.isinf(x.relu().square()[:2]).all())
        mlp = SimpleNamespace(c_fc=lambda t: t, c_proj=torch.nn.Linear(3, 1, bias=False))
        mlp.c_proj.weight = torch.nn.Parameter(weight)
        model = SimpleNamespace(transformer=SimpleNamespace(h=[SimpleNamespace(mlp=mlp)]))
        benchmark.install_scaled_mlp(model, torch)
        out = mlp.forward(x)
        ref = torch.nn.functional.linear(x.float().relu().square(), mlp.c_proj.weight.float())
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out.float(), ref, rtol=.001, atol=0)
        inputs = (x, mlp.c_proj.weight)
        actual = torch.autograd.grad(out.sum() * .125, inputs)
        expected = torch.autograd.grad(ref.sum() * .125, inputs)
        for a, b in zip(actual, expected):
            self.assertTrue(torch.isfinite(a).all())
            torch.testing.assert_close(a, b, rtol=.001, atol=0)

    def test_unseeded_eager_counts_every_timed_step_and_excludes_diagnostics(self):
        step_fallbacks = iter([11, 4, 0, 0, 15, 15, 15])
        counts = dict.fromkeys(benchmark.EXECUTION_COUNT_KEYS, 0)

        def reset():
            counts.update(dict.fromkeys(counts, 0))

        def run_model(*args, **kwargs):
            counts["cpu_fallback_ops"] += next(step_fallbacks)
            counts["cuda_ops"] += 1
            return SimpleNamespace(backward=lambda: None)

        model = Mock(side_effect=run_model)
        optimizer = model.setup_optimizer.return_value
        fire = SimpleNamespace(
            int64="int64",
            randint=Mock(),
            reset_execution_stats=Mock(side_effect=reset),
            execution_stats=counts.copy,
            reset_peak_memory=Mock(),
            synchronize=Mock(),
            memory_stats=Mock(return_value=dict.fromkeys(
                ("peak_active_bytes", "reserved_pooled_bytes", "alloc_calls", "pool_hits"), 0,
            )),
        )
        phase_elapsed = {"optimizer_adamw": 0.1, "optimizer_muon": 0.2}
        nanochat = {"nanochat.gpt": SimpleNamespace(GPT=Mock(return_value=model))}

        with (
            patch.dict(sys.modules, nanochat),
            patch.dict(benchmark.os.environ),
            patch.object(sys, "path", sys.path.copy()),
            patch.object(benchmark, "install_fire_torch_compat", return_value=fire),
            patch.object(benchmark, "make_nanochat_config", return_value=(SimpleNamespace(vocab_size=8), 1, 2)),
            patch.object(benchmark, "measure_optimizer_phases", return_value=(phase_elapsed, {})),
        ):
            result = benchmark.run_train_step_benchmark(
                "fire", "d6", "float32", False, 1, 3, str(SCRIPT.parent), "",
            )

        self.assertEqual(len(result["step_samples_ms"]), 3)
        self.assertEqual(
            [sample["cpu_fallback_ops"] for sample in result["timed_step_execution_stats"]],
            [4, 0, 0],
        )
        self.assertEqual(result["timed_execution_stats"], {
            "cuda_ops": 3, "cpu_ops": 0, "cpu_fallback_ops": 4,
        })
        self.assertEqual(result["step_execution_stats"]["cpu_fallback_ops"], 0)
        self.assertEqual(result["phase_execution_stats"]["total_step"]["cpu_fallback_ops"], 15)
        self.assertEqual(optimizer.step.call_count, 4)


if __name__ == "__main__":
    unittest.main()
