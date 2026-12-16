"""Opt-in T4 regression check for fused FP16 logits. Run after building Fire."""
import numpy as np

import worker
import fire


def check():
    rng = np.random.default_rng(73)
    x_np = rng.uniform(-100, 100, (257, 33)).astype(np.float16)
    x_np[0, :8] = [-65504, -1, -0., 0., 1e-5, 0.125, 15., 65504]
    g_np = rng.standard_normal(x_np.shape).astype(np.float32)
    for transpose in (False, True):
        results = []
        for fused in (False, True):
            x = fire.tensor(x_np, device="cuda", requires_grad=True)
            g = fire.tensor(g_np, device="cuda")
            z = x.t() if transpose else x
            y = z.softcap15() if fused else 15 * fire.tanh(z.float() / 15)
            y.backward(g.t() if transpose else g)
            results.append((y.detach().cpu().numpy(), x.grad.cpu().numpy()))
        for ref, got in zip(*results):
            np.testing.assert_array_equal(got, ref)
    print("PASS softcap15 eager parity, contiguous and transposed", flush=True)


if __name__ == "__main__":
    check()
