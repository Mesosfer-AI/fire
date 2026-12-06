"""Loss and extended activation `Module` layers matching PyTorch 2.14.1 `torch.nn`."""

from __future__ import annotations

from typing import Sequence

from . import functional as F
from .nn import Module
from .tensor import Tensor, full


# ============================================================================
# Loss Modules (10)
# ============================================================================

class MSELoss(Module):
    """Mean Squared Error loss matching `torch.nn.MSELoss`."""

    def __init__(self, reduction: str = "mean") -> None:
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.mse_loss(input, target, reduction=self.reduction)


class L1Loss(Module):
    """Mean Absolute Error loss matching `torch.nn.L1Loss`."""

    def __init__(self, reduction: str = "mean") -> None:
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.l1_loss(input, target, reduction=self.reduction)


class SmoothL1Loss(Module):
    """Smooth L1 loss matching `torch.nn.SmoothL1Loss`."""

    def __init__(self, reduction: str = "mean", beta: float = 1.0) -> None:
        self.reduction = reduction
        self.beta = float(beta)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.smooth_l1_loss(input, target, reduction=self.reduction, beta=self.beta)


class HuberLoss(Module):
    """Huber loss matching `torch.nn.HuberLoss`."""

    def __init__(self, reduction: str = "mean", delta: float = 1.0) -> None:
        self.reduction = reduction
        self.delta = float(delta)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.huber_loss(input, target, reduction=self.reduction, delta=self.delta)


class BCEWithLogitsLoss(Module):
    """Numerically stable binary cross-entropy with logits matching `torch.nn.BCEWithLogitsLoss`."""

    def __init__(
        self,
        weight: Tensor | None = None,
        reduction: str = "mean",
        pos_weight: Tensor | None = None,
    ) -> None:
        self.register_buffer("weight", weight)
        self.register_buffer("pos_weight", pos_weight)
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy_with_logits(
            input, target, weight=self.weight, reduction=self.reduction, pos_weight=self.pos_weight
        )


class BCELoss(Module):
    """Binary cross-entropy loss matching `torch.nn.BCELoss`."""

    def __init__(self, weight: Tensor | None = None, reduction: str = "mean") -> None:
        self.register_buffer("weight", weight)
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.binary_cross_entropy(input, target, weight=self.weight, reduction=self.reduction)


class NLLLoss(Module):
    """Negative log-likelihood loss matching `torch.nn.NLLLoss`."""

    def __init__(
        self,
        weight: Tensor | None = None,
        ignore_index: int = -100,
        reduction: str = "mean",
    ) -> None:
        self.register_buffer("weight", weight)
        self.ignore_index = int(ignore_index)
        self.reduction = reduction

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.nll_loss(
            input, target, weight=self.weight, ignore_index=self.ignore_index, reduction=self.reduction
        )


class KLDivLoss(Module):
    """Kullback-Leibler divergence loss matching `torch.nn.KLDivLoss`."""

    def __init__(self, reduction: str = "mean", log_target: bool = False) -> None:
        self.reduction = reduction
        self.log_target = bool(log_target)

    def forward(self, input: Tensor, target: Tensor) -> Tensor:
        return F.kl_div(input, target, reduction=self.reduction, log_target=self.log_target)


class CosineEmbeddingLoss(Module):
    """Cosine embedding loss matching `torch.nn.CosineEmbeddingLoss`."""

    def __init__(self, margin: float = 0.0, reduction: str = "mean") -> None:
        self.margin = float(margin)
        self.reduction = reduction

    def forward(self, input1: Tensor, input2: Tensor, target: Tensor) -> Tensor:
        return F.cosine_embedding_loss(
            input1, input2, target, margin=self.margin, reduction=self.reduction
        )


class CTCLoss(Module):
    """Connectionist Temporal Classification loss matching `torch.nn.CTCLoss`."""

    def __init__(self, blank: int = 0, reduction: str = "mean", zero_infinity: bool = False) -> None:
        self.blank = int(blank)
        self.reduction = reduction
        self.zero_infinity = bool(zero_infinity)

    def forward(
        self,
        log_probs: Tensor,
        targets: Tensor,
        input_lengths: Sequence[int] | Tensor,
        target_lengths: Sequence[int] | Tensor,
    ) -> Tensor:
        return F.ctc_loss(
            log_probs, targets, input_lengths, target_lengths,
            blank=self.blank, reduction=self.reduction, zero_infinity=self.zero_infinity,
        )


# ============================================================================
# Extended Activation Modules (13)
# ============================================================================

class LeakyReLU(Module):
    """LeakyReLU activation matching `torch.nn.LeakyReLU`."""

    def __init__(self, negative_slope: float = 1e-2) -> None:
        self.negative_slope = float(negative_slope)

    def forward(self, input: Tensor) -> Tensor:
        return F.leaky_relu(input, negative_slope=self.negative_slope)


class ELU(Module):
    """Exponential Linear Unit activation matching `torch.nn.ELU`."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)

    def forward(self, input: Tensor) -> Tensor:
        return F.elu(input, alpha=self.alpha)


class SELU(Module):
    """Scaled Exponential Linear Unit activation matching `torch.nn.SELU`."""

    def forward(self, input: Tensor) -> Tensor:
        return F.selu(input)


class CELU(Module):
    """Continuously Differentiable ELU activation matching `torch.nn.CELU`."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = float(alpha)

    def forward(self, input: Tensor) -> Tensor:
        return F.celu(input, alpha=self.alpha)


class Mish(Module):
    """Mish activation `x * tanh(softplus(x))` matching `torch.nn.Mish`."""

    def forward(self, input: Tensor) -> Tensor:
        return F.mish(input)


class Hardswish(Module):
    """Hardswish activation matching `torch.nn.Hardswish`."""

    def forward(self, input: Tensor) -> Tensor:
        return F.hardswish(input)


class Hardsigmoid(Module):
    """Hardsigmoid activation matching `torch.nn.Hardsigmoid`."""

    def forward(self, input: Tensor) -> Tensor:
        return F.hardsigmoid(input)


class Hardtanh(Module):
    """Hardtanh activation clamping to `[min_val, max_val]` matching `torch.nn.Hardtanh`."""

    def __init__(self, min_val: float = -1.0, max_val: float = 1.0) -> None:
        self.min_val = float(min_val)
        self.max_val = float(max_val)

    def forward(self, input: Tensor) -> Tensor:
        return F.hardtanh(input, min_val=self.min_val, max_val=self.max_val)


class Softplus(Module):
    """Numerically stable Softplus activation matching `torch.nn.Softplus`."""

    def __init__(self, beta: float = 1.0, threshold: float = 20.0) -> None:
        self.beta = float(beta)
        self.threshold = float(threshold)

    def forward(self, input: Tensor) -> Tensor:
        return F.softplus(input, beta=self.beta, threshold=self.threshold)


class Softsign(Module):
    """Softsign activation `x / (1 + |x|)` matching `torch.nn.Softsign`."""

    def forward(self, input: Tensor) -> Tensor:
        return F.softsign(input)


class LogSigmoid(Module):
    """LogSigmoid activation `log(sigmoid(x))` matching `torch.nn.LogSigmoid`."""

    def forward(self, input: Tensor) -> Tensor:
        return F.logsigmoid(input)


class PReLU(Module):
    """Parametric ReLU activation matching `torch.nn.PReLU`."""

    def __init__(
        self,
        num_parameters: int = 1,
        init: float = 0.25,
        *,
        device: str = "cpu",
        dtype: str = "f32",
    ) -> None:
        self.num_parameters = int(num_parameters)
        self.weight = full([self.num_parameters], float(init), dtype=dtype, device=device, requires_grad=True)

    def forward(self, input: Tensor) -> Tensor:
        return F.prelu(input, self.weight)


class GLU(Module):
    """Gated Linear Unit activation matching `torch.nn.GLU`."""

    def __init__(self, dim: int = -1) -> None:
        self.dim = int(dim)

    def forward(self, input: Tensor) -> Tensor:
        return F.glu(input, dim=self.dim)


__all__ = [
    "MSELoss", "L1Loss", "SmoothL1Loss", "HuberLoss", "BCEWithLogitsLoss", "BCELoss",
    "NLLLoss", "KLDivLoss", "CosineEmbeddingLoss", "CTCLoss",
    "LeakyReLU", "ELU", "SELU", "CELU", "Mish", "Hardswish", "Hardsigmoid",
    "Hardtanh", "Softplus", "Softsign", "LogSigmoid", "PReLU", "GLU",
]
