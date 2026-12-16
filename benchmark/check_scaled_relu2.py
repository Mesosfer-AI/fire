"""Check the actual Fire CUDA kernel against FP32, rounding only at the FP16 boundary."""
import numpy as np

import worker  # Select the local Python package before importing Fire.
import fire


def check():
    rng = np.random.default_rng(73)
    values = rng.uniform(-511, 511, size=(257, 17)).astype(np.float16)
    values[0, :9] = [-1, 0, 0.001, 1, 255, 256, 261, 263.25, 511.75]
    grads = rng.uniform(-2, 2, size=values.shape).astype(np.float16)
    for transpose in (False, True):
        x = fire.tensor(values, device="cuda", requires_grad=True)
        g = fire.tensor(grads, device="cuda")
        y = (x.t() if transpose else x).scaled_relu2()
        y.backward(g.t() if transpose else g)
        half = np.maximum(values.astype(np.float32), 0) * 0.5
        expected = (half * half).astype(np.float16)
        dx = (half * grads.astype(np.float32)).astype(np.float16)
        np.testing.assert_array_equal(y.detach().cpu().tolist(), expected.T if transpose else expected)
        np.testing.assert_array_equal(x.grad.cpu().tolist(), dx)
    print("PASS: forward and backward, contiguous and transposed, 4369 elements each")


if __name__ == "__main__":
    check()
