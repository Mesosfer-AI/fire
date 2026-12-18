"""Run with Fire, nvcc and a T4. Check overflow, retries and gradient views."""
from dynamic_scaler import DynamicScaler
from types import SimpleNamespace


def main():
    import fire

    def tensor(values):
        return fire.tensor(values, dtype=fire.float32, device="cuda")

    model = fire.nn.Linear(2, 2).to("cuda")
    scaler = DynamicScaler(model)
    assert scaler.scale == 256
    matrix = tensor([[256, 512], [768, 1024]])
    model.weight.grad = matrix.t()
    line = tensor([17, 256, -256, 29])
    model.bias.grad = line[1:3]
    assert scaler.unscale()
    assert model.weight.grad.tolist() == [[1, 3], [2, 4]]
    assert model.bias.grad.tolist() == [1, -1]
    assert line.tolist()[::3] == [17, 29]
    model.weight.grad = None
    for bad in (float("inf"), float("nan")):
        model.bias.grad = tensor([0, bad])
        assert not scaler.unscale()
    assert scaler.scale == 64
    for _ in range(100):
        assert scaler.scale == 64
        model.bias.grad = tensor([64, -128])
        assert scaler.unscale()
        assert model.bias.grad.tolist() == [1, -2]
    assert scaler.scale == 128
    scaler.scale = 0.5
    line = tensor([13, 32768, 1, 31]).half()
    model.bias.grad = line[1:3]
    assert not scaler.unscale()  # 65536 fits FP32, but overflows on FP16 writeback.
    assert line.tolist()[::3] == [13, 31]
    assert scaler.scale == 0.25 and scaler.good_steps == 0

    # Cross tile and batch boundaries with unaligned, mixed-precision views.
    lines = []
    params = []
    for i in range(131):
        n = (1, 1023, 1024, 1025, 4097)[i % 5]
        line = tensor([17] + [256] * n + [29])
        if i % 2:
            line = line.half()
        lines.append((line, n))
        params.append(SimpleNamespace(grad=line[1:n + 1]))
    scaler = DynamicScaler(SimpleNamespace(parameters=lambda: params))
    assert scaler.unscale()
    for line, n in lines:
        assert line.tolist() == [17] + [1] * n + [29]
    params[0].grad = tensor([float("inf")])
    assert not scaler.unscale()
    assert scaler.state_dict() == dict(scale=128, good_steps=0)

    line = tensor([128, 16384, 128])
    scaler.params = [SimpleNamespace(grad=line[:2]), SimpleNamespace(grad=line[1:])]
    assert scaler.unscale()
    assert line.tolist() == [1, 1, 1]


if __name__ == "__main__":
    main()
