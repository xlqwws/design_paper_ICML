"""Prequential liquid correction with a reversible candidate and protected memory."""
from typing import NamedTuple, Optional, Tuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TrialState(NamedTuple):
    committed: Tensor
    proposal: Tensor
    mass: Tensor


class TrialUpdate(NamedTuple):
    proposal_mass: Tensor
    verified_mass: Tensor
    log_evidence: Tensor


@torch.jit.script
def _advance(state: TrialState, gap: Tensor, leak: Tensor, tau: Tensor) -> TrialState:
    return TrialState(state.committed * torch.exp(-gap * leak), state.proposal,
                      state.mass * torch.exp(-gap / tau))


@torch.jit.script
def _read(state: TrialState, mode: int) -> Tensor:
    if mode == 1:
        return state.committed
    return state.committed + state.mass * state.proposal


@torch.jit.script
def _peer(activity: Tensor) -> Tensor:
    channels = activity.size(-1)
    if channels < 3:
        return torch.zeros_like(activity)
    rest = activity.sum(-1, keepdim=True) - activity
    squared = activity.square().sum(-1, keepdim=True) - activity.square()
    return ((rest.square() - squared) / float((channels-1)*(channels-2))).clamp(0., 1.)


@torch.jit.script
def _update(prior: TrialState, residual: Tensor, observed: Tensor, params: Tensor,
            mode: int) -> Tuple[TrialState, TrialUpdate]:
    scale, slow, depth, single, joint, threshold, tail, confirm_rate, evidence_gain = params.unbind(0)
    error = torch.where(observed, residual - prior.committed, torch.zeros_like(residual))
    contender_error = error - prior.proposal
    # Student-t(3) log density ratio with a common scale. The admissible likelihood
    # evidence is bounded even when both explanations are very poor.
    stable = (error / scale).clamp(-1.e6, 1.e6)
    tentative = (contender_error / scale).clamp(-1.e6, 1.e6)
    log_ratio = 2. * (torch.log1p(stable.square() / 3.) - torch.log1p(tentative.square() / 3.))
    evidence = evidence_gain * log_ratio.clamp(-8., 8.)
    likelihood = torch.exp(-evidence)
    posterior = prior.mass / (prior.mass + (1. - prior.mass) * likelihood).clamp_min(1.e-7)
    verification = posterior * (-torch.expm1(-torch.relu(evidence)))
    if mode == 2:
        verification = prior.mass  # no held-out-evidence check, same staged readout
    if mode == 3:
        verification = torch.zeros_like(verification)
    verification = torch.where(observed, verification, torch.zeros_like(verification))

    # A confirm writes toward the *new* observation. The candidate is evidence for
    # the direction of change, not a second noisy measurement to average in.
    bounded_error = depth * torch.tanh(error / depth)
    write = prior.proposal if mode == 2 else bounded_error
    settled = prior.committed + confirm_rate * verification * write
    unexplained = torch.where(observed, residual - settled, torch.zeros_like(residual))
    energy = unexplained.abs()
    response = -torch.expm1(-torch.relu((energy - threshold) / scale))
    admissible = torch.exp(-.5 * (torch.relu(energy - tail) / (scale + .25)).square())
    activity = response * admissible
    corroboration = _peer(activity)
    mass = activity * (single + (joint-single)*corroboration)

    # Cautious background learning remains possible, independent of the rejected
    # proposal. Leave the proposed change out of the protected state until verified.
    new_committed = settled + slow * (1. - mass) * scale * torch.tanh(unexplained / scale)
    remaining = torch.where(observed, residual - new_committed, torch.zeros_like(residual))
    proposal = depth * torch.tanh(remaining / depth)
    if mode == 3:  # same proposal spent directly on protected state
        new_committed = new_committed + mass * proposal
        mass = torch.zeros_like(mass)
    next_state = TrialState(new_committed, torch.where(observed, proposal, prior.proposal),
                            torch.where(observed, mass, prior.mass))
    return next_state, TrialUpdate(mass, verification, torch.where(observed, log_ratio, torch.zeros_like(log_ratio)))


@torch.jit.script
def _scan(residuals: Tensor, gaps: Tensor, observed: Tensor, state: TrialState, leak: Tensor,
          tau: Tensor, params: Tensor, mode: int) -> Tuple[Tensor, TrialState]:
    outputs = torch.jit.annotate(list[Tensor], [])
    for t in range(residuals.size(1)):
        prior = _advance(state, gaps[:, t:t+1], leak, tau)
        outputs.append(_read(prior, mode))
        state, _ = _update(prior, residuals[:, t], observed[:, t], params, mode)
    return torch.stack(outputs, dim=1), state


class ReversibleLiquid(nn.Module):
    """An adapter exposing read-before-observation and write-after-observation APIs.

    `residual` is the available observation minus the unadapted host prediction.
    The explicit state is instance-local to each stream. Multiple observations can
    support a trial but only a later observation can verify its formation. On a
    missing observation the proposal expires by elapsed time without verification.
    """

    def __init__(self, channels: int, mode: str = 'reversible'):
        super().__init__()
        if channels < 1:
            raise ValueError('channels must be positive')
        self.mode = {'reversible': 0, 'no_trial_read': 1, 'no_verify': 2, 'direct_commit': 3}[mode]
        self.raw = nn.Parameter(torch.tensor([-.65, -.15, 2.7, .1, 1.1, -.55, 1.05, 1.25, -.10, -5.5, 9.])
                                .unsqueeze(-1).repeat(1, channels))

    def coefficients(self) -> Tuple[Tensor, Tensor, Tensor]:
        scale, slow, depth, single, joint, threshold, tail, rate, evidence, leak, tau = self.raw.unbind(0)
        single = .84 * single.sigmoid()
        joint = single + (.97 - single) * joint.sigmoid()
        threshold = .04 + .60 * threshold.sigmoid()
        params = torch.stack((.10 + F.softplus(scale), .30 * slow.sigmoid(), 1. + F.softplus(depth),
                              single, joint, threshold, threshold + .8 + F.softplus(tail),
                              .25 + .73 * rate.sigmoid(), .20 + 1.8 * evidence.sigmoid()))
        return F.softplus(leak), .10 + F.softplus(tau), params

    @staticmethod
    def initial_state(reference: Tensor) -> TrialState:
        zero = torch.zeros_like(reference)
        return TrialState(zero, zero, zero)

    def predict(self, gap: Tensor, state: TrialState) -> Tuple[Tensor, TrialState]:
        leak, tau, _ = self.coefficients()
        prior = _advance(state, gap.clamp_min(0).unsqueeze(-1), leak, tau)
        return _read(prior, self.mode), prior

    def assimilate(self, prior: TrialState, residual: Tensor, observed: Tensor
                   ) -> Tuple[TrialState, TrialUpdate]:
        _, _, params = self.coefficients()
        return _update(prior, residual, observed, params, self.mode)

    def forward(self, residuals: Tensor, gaps: Tensor, observed: Tensor,
                state: Optional[TrialState] = None) -> Tuple[Tensor, TrialState]:
        if state is None:
            state = self.initial_state(residuals.new_zeros((residuals.size(0), residuals.size(2))))
        if residuals.size(1) == 0:
            return residuals, state
        return _scan(residuals, gaps.clamp_min(0), observed, state, *self.coefficients(), self.mode)


class FeedbackState(NamedTuple):
    trial: TrialState
    initialized: Tensor


@torch.jit.script
def _release(state: FeedbackState, value: Tensor, available: Tensor, gap: Tensor, leak: Tensor,
             tau: Tensor, params: Tensor, strength: float) -> Tuple[Tensor, FeedbackState]:
    before = _advance(state.trial, gap, leak, tau)
    first = available & ~state.initialized
    committed = torch.where(first, value, before.committed)
    prior = TrialState(committed, before.proposal, before.mass)
    after, info = _update(prior, value, available, params, 0)
    scale, _, _, _, _, threshold, _, _, _ = params.unbind(0)
    novelty = -torch.expm1(-torch.relu(((value - committed).abs() - threshold) / scale))
    hold = strength * novelty * (1. - info.verified_mass)
    released = torch.where(available, torch.lerp(value, committed, hold), torch.zeros_like(value))
    return released, FeedbackState(after, state.initialized | available)


@torch.jit.script
def _feedback_scan(value: Tensor, gap: Tensor, available: Tensor, state: FeedbackState,
                   leak: Tensor, tau: Tensor, params: Tensor, strength: float) -> Tuple[Tensor, FeedbackState]:
    outputs = torch.jit.annotate(list[Tensor], [])
    for t in range(value.size(1)):
        sent, state = _release(state, value[:,t], available[:,t], gap[:,t:t+1], leak, tau, params, strength)
        outputs.append(sent)
    return torch.stack(outputs,dim=1),state


class FeedbackQuarantine(nn.Module):
    """Secondary trial state that limits unverified feedback entering the host.

    The host may read `released` after assimilation. The forecast adapter still
    receives the original measurement so the held observation can be verified.
    """

    def __init__(self, channels: int, strength: float = .70):
        super().__init__()
        if not 0. <= strength <= 1.:
            raise ValueError('strength must be between zero and one')
        self.core = ReversibleLiquid(channels)
        self.core.requires_grad_(False)
        self.strength = strength

    def initial_state(self, reference: Tensor) -> FeedbackState:
        return FeedbackState(self.core.initial_state(reference), torch.zeros_like(reference,dtype=torch.bool))

    def assimilate(self, value: Tensor, gap: Tensor, available: Tensor,
                   state: Optional[FeedbackState] = None) -> Tuple[Tensor, FeedbackState]:
        if state is None:
            state = self.initial_state(value)
        return _release(state, value, available, gap.clamp_min(0).unsqueeze(-1),
                        *self.core.coefficients(), self.strength)

    def forward(self, value: Tensor, gaps: Tensor, available: Tensor, state: Optional[FeedbackState] = None
                ) -> Tuple[Tensor, FeedbackState]:
        if state is None:
            state = self.initial_state(value.new_zeros((value.size(0),value.size(2))))
        if value.size(1) == 0:
            return value,state
        return _feedback_scan(value,gaps.clamp_min(0),available,state,*self.core.coefficients(),self.strength)
