"""Replay the FP16 matmul backward cast on sampled NanoChat projection gradients."""
import numpy as np


def _stats(block, grad):
    import fire

    if grad is None or grad.dtype != fire.float32:
        raise RuntimeError(f"Block {block} needs a retained FP32 c_proj gradient")
    # Cast on the original device, matching Fire's matmul_fp32_out backward.
    grad = grad.detach()
    before = grad.cpu().numpy().astype(np.float64)
    after = grad.half().float().cpu().numpy().astype(np.float64)
    bad_before = int(before.size - np.isfinite(before).sum())
    bad_after = int(after.size - np.isfinite(after).sum())
    rms_before = None if bad_before else float(np.sqrt(np.mean(before**2)))
    rms_after = None if bad_after else float(np.sqrt(np.mean(after**2)))
    relative = None
    if rms_before and not bad_after:
        relative = float(np.sqrt(np.mean((after - before)**2)) / rms_before)
    return dict(block=block, numel=int(before.size),
                zero_before=int(np.count_nonzero(before == 0)),
                zero_after=int(np.count_nonzero(after == 0)),
                underflow=int(np.count_nonzero((before != 0) & (after == 0))),
                nonfinite_before=bad_before, nonfinite_after=bad_after,
                rms_before=rms_before, rms_after=rms_after, relative_l2_error=relative)


class CastProbe:
    """Call begin before one sampled forward and after immediately after backward."""

    def __init__(self, model):
        self.layers = [block.mlp.c_proj for block in model.transformer.h]
        self.outputs = {}
        self.handles = []

    def _retain(self, layer, inputs, output):
        output.retain_grad()
        self.outputs[layer] = output

    def begin(self):
        if self.handles:
            raise RuntimeError("Cast probe already active")
        self.handles = [layer.register_forward_hook(self._retain) for layer in self.layers]

    def after(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        try:
            return [_stats(i, self.outputs.pop(layer).grad) for i, layer in enumerate(self.layers)]
        finally:
            self.outputs.clear()
