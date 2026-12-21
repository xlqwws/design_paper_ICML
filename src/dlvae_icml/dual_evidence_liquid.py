"""Dual-evidence liquid adapter with causal, leave-one-out cross-channel support."""
from typing import Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .innovation_liquid import LiquidState, _predict


@torch.jit.script
def peer_support(direction: Tensor, threshold: Tensor) -> Tensor:
    """Mean product over pairs of *other* channels, with no self-confirmation."""
    width = direction.size(-1)
    if width < 3:
        return torch.zeros_like(direction)
    activity = torch.relu((direction.abs() - threshold) / (1. - threshold))
    others = activity.sum(-1, keepdim=True) - activity
    others_square = activity.square().sum(-1, keepdim=True) - activity.square()
    return ((others.square() - others_square) / float((width - 1) * (width - 2))).clamp(0., 1.)


@torch.jit.script
def _update(prior: LiquidState, residual: Tensor, visible: Tensor,
            params: Tensor, mode: int) -> Tuple[LiquidState, Tensor, Tensor]:
    scale, floor, ceiling, sensitivity, rate, width_gain, threshold = params.unbind(0)
    error = torch.where(visible, residual - prior.correction, torch.zeros_like(residual))
    direction = torch.tanh(error / scale)
    history = torch.relu(prior.evidence * direction)
    simultaneous = peer_support(direction, threshold)
    if mode == 1:  # equally parameterized temporal-only ablation
        simultaneous = torch.zeros_like(simultaneous)
    if mode == 2:  # equally parameterized peer-only ablation
        history = torch.zeros_like(history)
    if mode == 3:  # controls for the expanded write radius
        history = direction.abs()
        simultaneous = torch.zeros_like(simultaneous)
    confidence = history + simultaneous - history * simultaneous
    plasticity = -torch.expm1(-sensitivity * confidence)
    gain = floor + (ceiling - floor) * plasticity
    radius = scale * (1. + width_gain * confidence)
    correction = prior.correction + gain * radius * torch.tanh(error / radius)
    evidence = torch.where(visible, torch.lerp(prior.evidence, direction, rate), prior.evidence)
    return (LiquidState(correction, evidence), torch.where(visible, gain, torch.zeros_like(gain)),
            torch.where(visible, confidence, torch.zeros_like(confidence)))


@torch.jit.script
def _stream(residual: Tensor, gap: Tensor, visible: Tensor, state: LiquidState, leak: Tensor,
            tau: Tensor, params: Tensor, mode: int) -> Tuple[Tensor, LiquidState]:
    corrections = torch.jit.annotate(list[Tensor], [])
    for t in range(residual.size(1)):
        prior = _predict(state, gap[:, t:t + 1], leak, tau)
        corrections.append(prior.correction)
        state, _, _ = _update(prior, residual[:, t], visible[:, t], params, mode)
    return torch.stack(corrections, dim=1), state


class DualEvidenceLiquid(nn.Module):
    """A plug-in for streams with temporal or cross-channel innovation evidence.

    For live use, call `predict_state` before the observation arrives and `assimilate`
    afterwards. `forward` is the prequential batch equivalent. In the default mode,
    groups with 1 or 2 channels use temporal evidence. Masks denote available observations
    and gaps measure elapsed time. Callers reset or carry explicit per-stream states.
    """

    def __init__(self, channels: int, mode: str = 'dual'):
        super().__init__()
        if channels < 1:
            raise ValueError('channels must be positive')
        self.mode = {'dual': 0, 'temporal': 1, 'peer': 2, 'instant': 3}[mode]
        self.raw = nn.Parameter(torch.tensor([-0.65, -0.60, 0.75, 5.5, -0.45, -5.7, 6.0, 2.1])
                                .unsqueeze(1).repeat(1, channels))
        # A group-wide threshold makes the peer statistic comparable across channels.
        self.threshold = nn.Parameter(torch.tensor(0.))

    def coefficients(self) -> Tuple[Tensor, Tensor, Tensor]:
        scale, floor, ceiling, sensitivity, rate, leak, tau, width = self.raw.unbind(0)
        floor = .20 * floor.sigmoid()
        ceiling = floor + (1. - floor) * ceiling.sigmoid()
        threshold = .35 + .50 * self.threshold.sigmoid()
        params = torch.stack((.03 + F.softplus(scale), floor, ceiling, F.softplus(sensitivity),
                              .05 + .9 * rate.sigmoid(), 3. * width.sigmoid(), threshold.expand_as(scale)))
        return F.softplus(leak), .05 + F.softplus(tau), params

    @staticmethod
    def initial_state(reference: Tensor) -> LiquidState:
        """Create a zero state from a [batch, channels] prediction tensor."""
        zero = torch.zeros_like(reference)
        return LiquidState(zero, zero)

    def predict_state(self, gap: Tensor, state: LiquidState) -> LiquidState:
        """Advance the physical clock without assimilating a measurement."""
        leak, tau, _ = self.coefficients()
        return _predict(state, gap.clamp_min(0).unsqueeze(-1), leak, tau)

    def assimilate(self, prior: LiquidState, residual: Tensor, visible: Tensor
                   ) -> Tuple[LiquidState, Tensor, Tensor]:
        """Update state from measurement minus the uncorrected base prediction."""
        _, _, params = self.coefficients()
        return _update(prior, residual, visible, params, self.mode)

    def step(self, residual: Tensor, gap: Tensor, visible: Tensor, state: Optional[LiquidState] = None
             ) -> Tuple[Tensor, LiquidState, Tensor, Tensor]:
        if state is None:
            state = self.initial_state(residual)
        leak, tau, params = self.coefficients()
        prior = _predict(state, gap.clamp_min(0).unsqueeze(-1), leak, tau)
        state, rate, confidence = _update(prior, residual, visible, params, self.mode)
        return prior.correction, state, rate, confidence

    def forward(self, residual: Tensor, gap: Tensor, visible: Tensor, state: Optional[LiquidState] = None
                ) -> Tuple[Tensor, LiquidState]:
        if state is None:
            zero = residual.new_zeros((residual.size(0), residual.size(2)))
            state = LiquidState(zero, zero)
        if residual.size(1) == 0:
            return residual, state
        return _stream(residual, gap.clamp_min(0), visible, state, *self.coefficients(), self.mode)
