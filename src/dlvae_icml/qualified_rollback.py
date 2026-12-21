"""Observation-space change tracking and prequential selection of rollback states."""
from typing import NamedTuple

import torch
from torch import Tensor

from dlvae_icml.joint_rollback import RollbackPlan


class RecoveryEvidence(NamedTuple):
    plan: RollbackPlan
    local: Tensor
    uncertain: Tensor


@torch.jit.script
def track_recovery(values: Tensor, available: Tensor, gaps: Tensor, scale: Tensor,
                   expanded: bool = True, horizon: int = 48) -> RecoveryEvidence:
    """Look for a return to either the trusted level or a new quiet regime."""
    z = torch.zeros_like(values[:, 0])
    scale = scale.clamp_min(.08)
    threshold = (2.8 * scale).clamp_min(.53)
    slow = z.clone()
    fast = z.clone()
    previous = z.clone()
    trend = z.clone()
    activity = scale + z
    noise = scale + z
    opening = torch.full_like(z, -1, dtype=torch.long)
    support = z.clone()
    quiet = z.clone()
    volatility = z.clone()
    votes = z.clone()
    return_progress = z.clone()
    initialized = torch.zeros_like(available[:, 0])
    starts = torch.jit.annotate(list[Tensor], [])
    anchors = torch.jit.annotate(list[Tensor], [])
    endpoints = torch.jit.annotate(list[Tensor], [])
    local = torch.jit.annotate(list[Tensor], [])
    ambiguous = torch.jit.annotate(list[Tensor], [])
    for t in range(values.size(1)):
        active = opening >= 0
        local.append(fast + .22 * trend)
        ambiguous.append(active & (support >= 6.) & ((volatility > 2.25) | (t - opening >= 28)))
        present = available[:, t]
        sample = values[:, t]
        fresh = present & ~initialized
        slow = torch.where(fresh, sample, slow)
        fast = torch.where(fresh, sample, fast)
        previous = torch.where(fresh, sample, previous)
        initialized = initialized | present
        step = torch.where(present, sample - previous, z)
        speed = step.abs()
        residual = sample - slow
        old_fast = fast
        elapsed = gaps[:, t:t+1]
        observed = present & (elapsed > 0)
        new_activity = .79 * activity + .21 * speed.clamp_max(12. * scale)
        activity = torch.where(observed, new_activity, activity)
        adapt = torch.where(active, .56 * torch.ones_like(z), .27 * torch.ones_like(z))
        fast = torch.where(present, fast + adapt * (sample - fast), fast)
        volatile = activity > 2.2 * noise
        departure = residual.abs()
        level_start = (departure > threshold) & ((speed > 1.4 * scale) | (departure > 1.8 * threshold))
        votes = torch.where(observed, torch.where(departure > threshold, (.86 * votes + .5).clamp_max(4.),
                                                  .72 * votes), votes)
        drift_start = (votes >= 1.45) & (departure > .8 * threshold)
        if expanded:
            opening_test = level_start | drift_start | volatile
        else:
            opening_test = level_start
        new = observed & ~active & ~fresh & opening_test
        if t < 4:
            new = torch.zeros_like(new)

        quiet = torch.where(observed & active,
                            torch.where(speed <= 1.8 * noise, quiet + 1., torch.zeros_like(quiet)), quiet)
        volatility = torch.where(observed & active, torch.maximum(.993 * volatility, activity / noise), volatility)
        before = (old_fast - slow).abs()
        nearer = departure + .45 * scale < before
        scaled_reversal = ((sample - old_fast) * (old_fast - slow) < 0.) & (speed > 1.30 * scale)
        toward_anchor = nearer & scaled_reversal & (departure < .66 * before + .36 * scale)
        closure = ((before - departure) / scale).clamp(-.45, .65)
        return_progress = torch.where(observed & active,
                                      (.88 * return_progress + closure).clamp(-2., 4.), return_progress)
        gradual_return = (return_progress >= 1.35) & (departure < .88 * before + .5 * scale)
        abrupt_reset = volatility > 2.5
        abrupt_reset = abrupt_reset & (quiet >= 1.) & (speed < 1.5 * noise)
        settled_reset = (volatility > 2.25) & (quiet >= 3.) & (activity < .66 * volatility * noise)
        reclaim = toward_anchor | abrupt_reset | settled_reset | gradual_return if expanded else toward_anchor
        eligible = observed & active & (support >= 2.) & (t - opening >= 3)
        raw_return = eligible & reclaim
        peers = raw_return.sum(-1, keepdim=True) >= 2
        strong = toward_anchor & ((before - departure) >= 1.8 * scale)
        independent = (support >= 3.) & (strong | settled_reset | gradual_return if expanded else strong)
        revise = raw_return & (peers | independent)
        starts.append(torch.where(revise, opening.clamp_min(max(0, t - horizon)), torch.full_like(opening, -1)))
        left = torch.where(toward_anchor | gradual_return, slow, .22 * slow + .78 * sample)
        anchors.append(left)
        endpoints.append(sample)

        # Keep the pre-fault reference during long excursions. Only the actual
        # reconstruction work is bounded, independently of the event length.
        idle = ~active & ~new
        slow = torch.where(present & idle, slow + .16 * scale * torch.tanh(residual / scale), slow)
        slow = torch.where(revise, sample, slow)
        noise = torch.where(observed & idle, (.982 * noise + .018 * speed.clamp_max(3. * scale)).clamp_min(.48 * scale), noise)
        trend = torch.where(present, .73 * trend + .27 * step.clamp(-4. * scale, 4. * scale), trend)
        previous = torch.where(present, sample, previous)
        support = torch.where(new, torch.ones_like(support), support + (active & observed).to(z.dtype))
        support = torch.where(revise, z, support)
        quiet = torch.where(new | revise, z, quiet)
        volatility = torch.where(new | revise, z, volatility)
        votes = torch.where(revise, z, votes)
        return_progress = torch.where(new | revise, z, return_progress)
        opening = torch.where(new, torch.full_like(opening, t), opening)
        opening = torch.where(revise, torch.full_like(opening, -1), opening)
    plan = RollbackPlan(torch.stack(starts, 1), torch.stack(anchors, 1), torch.stack(endpoints, 1))
    return RecoveryEvidence(plan, torch.stack(local, 1), torch.stack(ambiguous, 1))


@torch.jit.script
def select_forecast(raw: Tensor, visible: Tensor, stable: Tensor, replay: Tensor,
                    evidence: RecoveryEvidence, scale: Tensor, verify: bool = True,
                    use_local: bool = True) -> Tensor:
    """Score two already-issued branch predictions before changing their next weights."""
    scale = scale.clamp_min(.10)
    credit = torch.zeros_like(stable[:, 0])
    pending = torch.zeros_like(visible[:, 0])
    local_advantage = credit.clone()
    outputs = torch.jit.annotate(list[Tensor], [])
    for t in range(raw.size(1)):
        local = evidence.local[:, t]
        no_edit = stable[:, t]
        proposed = replay[:, t]
        base_error = ((raw[:, t] - no_edit) / scale).abs()
        local_error = ((raw[:, t] - local) / scale).abs()
        proposed_error = ((raw[:, t] - proposed) / scale).abs()
        rollback_weight = torch.where(pending, torch.sigmoid(credit), torch.zeros_like(credit))
        if not verify:
            rollback_weight = pending.to(credit.dtype)
        mix = torch.lerp(no_edit, proposed, rollback_weight)
        local_weight = .65 * torch.sigmoid(local_advantage-1.25) * evidence.uncertain[:, t].to(credit.dtype)
        if use_local:
            mix = torch.lerp(mix, local, local_weight)
        outputs.append(mix)
        delta = (torch.log1p(base_error.square()) - torch.log1p(proposed_error.square())).clamp(-2., 2.)
        gain = (torch.log1p(base_error.square()) - torch.log1p(local_error.square())).clamp(-2., 2.)
        credit = torch.where(visible[:, t] & pending, (.92 * credit + delta).clamp(-5., 5.), credit)
        local_advantage = torch.where(visible[:, t], (.87 * local_advantage + gain).clamp(-5., 5.), local_advantage)
        released = evidence.plan.start[:, t] >= 0
        # Joint recurrent states can affect all channels. Keep a lower prior
        # weight for channels that were not themselves reconstructed.
        cohort = released.any(-1, keepdim=True)
        if verify:
            pending = pending & (credit > -2.35)
        pending = pending | cohort
        credit = torch.where(cohort, torch.where(released, torch.full_like(credit, 1.1),
                                                  torch.full_like(credit, -.85)), credit)
    return torch.stack(outputs, 1)
