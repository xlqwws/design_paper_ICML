"""Causal liquid residual adapter for prediction with delayed observations."""
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class LiquidState(NamedTuple):
    correction: Tensor
    evidence: Tensor


@torch.jit.script
def _predict(state: LiquidState, gap: Tensor, leak: Tensor, tau: Tensor) -> LiquidState:
    return LiquidState(state.correction * torch.exp(-gap * leak),
                       state.evidence * torch.exp(-gap / tau))


@torch.jit.script
def _observe(prior: LiquidState, residual: Tensor, available: Tensor, constants: Tensor,
             mode: int) -> Tuple[LiquidState, Tensor]:
    scale, floor, ceiling, sensitivity, evidence_rate = constants.unbind(0)
    error = torch.where(available, residual - prior.correction, torch.zeros_like(residual))
    direction = torch.tanh(error / scale)
    agreement = torch.relu(prior.evidence * direction)
    if mode == 1:  # instantaneous, unsigned liquid controller
        agreement = direction.abs()
    if mode == 2:  # constant gain, same clipping and state decay
        agreement = torch.zeros_like(agreement)
        floor = ceiling
    gain = floor + (ceiling - floor) * (-torch.expm1(-sensitivity * agreement))
    correction = prior.correction + gain * scale * direction
    evidence = torch.where(available, torch.lerp(prior.evidence, direction, evidence_rate), prior.evidence)
    return LiquidState(correction, evidence), torch.where(available, gain, torch.zeros_like(gain))


@torch.jit.script
def _scan(residual: Tensor, gap: Tensor, available: Tensor, state: LiquidState,
          leak: Tensor, tau: Tensor, constants: Tensor, mode: int) -> Tuple[Tensor, LiquidState]:
    corrections = torch.jit.annotate(list[Tensor], [])
    for j in range(residual.size(1)):
        prior = _predict(state, gap[:, j:j + 1], leak, tau)
        corrections.append(prior.correction)
        state, _ = _observe(prior, residual[:, j], available[:, j], constants, mode)
    return torch.stack(corrections, dim=1), state


class InnovationLiquid(nn.Module):
    """Evidence-conditioned plasticity of a liquid state, independent of its host.

    All gaps are in units of the nominal sampling period. `forward` accepts residuals
    [batch,time,channel], non-negative gaps [batch,time], and an observation mask with
    the residual shape. Corrections returned at time t precede the observation at t.
    An explicit state can be carried across arbitrarily cut chunks or separate calls.
    """

    def __init__(self, channels: int, controller: str = 'coherent', use_clock: bool = True):
        super().__init__()
        self.mode = {'coherent': 0, 'magnitude': 1, 'constant': 2}[controller]
        self.use_clock = use_clock
        self.raw = nn.Parameter(torch.tensor([-0.65, -0.45, 0.55, 6.0, -0.35, -5.7, 6.0])
                                .unsqueeze(-1).repeat(1, channels))

    def coefficients(self) -> Tuple[Tensor, Tensor, Tensor]:
        scale, floor, ceiling, sensitivity, rate, leak, tau = self.raw.unbind(0)
        floor = .20 * floor.sigmoid()
        ceiling = floor + (1. - floor) * ceiling.sigmoid()
        constants = torch.stack((.03 + F.softplus(scale), floor, ceiling,
                                 F.softplus(sensitivity), .05 + .9 * rate.sigmoid()))
        return F.softplus(leak), .05 + F.softplus(tau), constants

    def step(self, residual: Tensor, gap: Tensor, available: Tensor,
             state: Optional[LiquidState] = None) -> Tuple[Tensor, LiquidState, Tensor]:
        if state is None:
            state = LiquidState(torch.zeros_like(residual), torch.zeros_like(residual))
        leak, tau, constants = self.coefficients()
        elapsed = gap.clamp_min(0) if self.use_clock else torch.ones_like(gap)
        prior = _predict(state, elapsed.unsqueeze(-1), leak, tau)
        updated, gain = _observe(prior, residual, available, constants, self.mode)
        return prior.correction, updated, gain

    def forward(self, residual: Tensor, gap: Tensor, available: Tensor,
                state: Optional[LiquidState] = None) -> Tuple[Tensor, LiquidState]:
        if state is None:
            empty = residual.new_zeros((residual.size(0), residual.size(2)))
            state = LiquidState(empty, empty)
        if residual.size(1) == 0:
            return residual, state
        elapsed = gap.clamp_min(0) if self.use_clock else torch.ones_like(gap)
        return _scan(residual, elapsed, available, state, *self.coefficients(), self.mode)
