"""Causal provisional/committed residual states for host-agnostic adaptation."""
from typing import NamedTuple

import torch
from torch import Tensor


class ForkTrace(NamedTuple):
    forecast: Tensor
    provisional: Tensor
    committed: Tensor


class MixtureTrace(NamedTuple):
    forecast: Tensor
    weight: Tensor


class JointForkTrace(NamedTuple):
    forecast: Tensor
    provisional: Tensor
    committed: Tensor
    weight: Tensor
    revoked: Tensor


@torch.jit.script
def liquid_regime_fork_v1(base: Tensor, values: Tensor, visible: Tensor, gaps: Tensor,
                          scale: Tensor, common_confirm: int = 9,
                          private_confirm: int = 4) -> ForkTrace:
    """Add a reversible liquid fork without rewriting host inputs or history.

    A fast common-mode branch can explain synchronized transients immediately,
    but it cannot become durable until nine consistent observations. A
    channel-private branch has its own evidence and a shorter confirmation
    horizon. Forecast losses are prequential: the observation at t only changes
    the adapter state used at t+1. A bad forecast retracts only its own branch.
    """
    b, length, channels = base.shape
    zero = torch.zeros_like(base[:, 0])
    anchor_state = zero.clone()
    common_state = torch.zeros((b, 1), device=base.device, dtype=base.dtype)
    private_state = zero.clone()
    common_evidence = torch.zeros_like(common_state)
    private_evidence = zero.clone()
    common_age = torch.zeros((b, 1), device=base.device, dtype=torch.long)
    private_age = torch.zeros_like(private_state, dtype=torch.long)
    common_sign = torch.zeros_like(common_state)
    private_sign = zero.clone()
    common_committed = torch.zeros_like(common_age, dtype=torch.bool)
    private_committed = torch.zeros_like(private_age, dtype=torch.bool)
    common_bad = torch.zeros_like(common_age)
    private_bad = torch.zeros_like(private_age)
    outputs = torch.jit.annotate(list[Tensor], [])
    provisional = torch.jit.annotate(list[Tensor], [])
    committed = torch.jit.annotate(list[Tensor], [])
    s = scale.clamp_min(.10).unsqueeze(0)

    for t in range(length):
        common_pending = common_age > 0
        private_pending = private_age > 0
        common_weight = torch.where(common_committed, torch.ones_like(common_state),
                                    torch.where(common_pending, torch.full_like(common_state, .82),
                                                torch.zeros_like(common_state)))
        private_weight = torch.where(private_committed, torch.ones_like(private_state),
                                     torch.where(private_pending, torch.full_like(private_state, .82),
                                                 torch.zeros_like(private_state)))
        common_applied = common_state * common_weight
        private_applied = private_state * private_weight
        outputs.append(base[:, t] + s * (anchor_state + common_applied + private_applied))
        provisional.append((common_pending & ~common_committed).expand(-1, channels) |
                           (private_pending & ~private_committed))
        committed.append(common_committed.expand(-1, channels) | private_committed)

        present = visible[:, t]
        z = ((values[:, t] - base[:, t]) / s).clamp(-8., 8.)
        innovation = z - anchor_state
        pos = present & (innovation > 1.25)
        neg = present & (innovation < -1.25)
        pos_count = pos.sum(-1, keepdim=True)
        neg_count = neg.sum(-1, keepdim=True)
        present_count = present.sum(-1, keepdim=True).clamp_min(1)
        direction = torch.where(pos_count >= neg_count, torch.ones_like(common_state),
                                -torch.ones_like(common_state))
        same = present & (innovation * direction > 1.25)
        same_count = same.sum(-1, keepdim=True)
        coherence = same_count.to(base.dtype) / present_count.to(base.dtype)
        common_level = (innovation * same.to(base.dtype)).sum(-1, keepdim=True) / same_count.clamp_min(1).to(base.dtype)
        shared = (coherence >= .75) & (same_count >= 2) & (common_level.abs() > 1.25)
        private_innovation = torch.where(shared, innovation - common_level, innovation)
        private_active = present & (private_innovation.abs() > 1.25)

        common_gain_each = innovation.square() - (innovation - common_applied).square()
        private_gain = private_innovation.square() - (private_innovation - private_applied).square()
        common_gain = (common_gain_each * present.to(base.dtype)).sum(-1, keepdim=True) / present_count.to(base.dtype)
        has_read = present.any(-1, keepdim=True)
        common_evidence = torch.where(has_read, (.82 * common_evidence + common_gain - .08).clamp(-12., 24.),
                                      common_evidence)
        private_evidence = torch.where(present, (.82 * private_evidence + private_gain - .08).clamp(-12., 24.),
                                       private_evidence)

        common_same_sign = (common_age > 0) & (common_sign * direction > 0.)
        common_age = torch.where(shared, torch.where(common_same_sign, common_age + 1,
                                                     torch.ones_like(common_age)),
                                 torch.zeros_like(common_age))
        common_sign = torch.where(shared, direction, common_sign)
        private_same_sign = (private_age > 0) & (private_sign * torch.sign(private_innovation) > 0.)
        private_age = torch.where(private_active,
                                  torch.where(private_same_sign, private_age + 1,
                                              torch.ones_like(private_age)),
                                  torch.zeros_like(private_age))
        private_sign = torch.where(private_active, torch.sign(private_innovation), private_sign)

        dt = gaps[:, t:t+1].clamp(0., 4.)
        alpha_common = 1. - torch.pow(torch.full_like(dt, .28), dt)
        alpha_private = 1. - torch.pow(torch.full_like(private_state, .42), dt.expand(-1, channels))
        common_update = common_state + alpha_common * (common_level - common_state)
        private_update = private_state + alpha_private * (private_innovation - private_state)
        common_state = torch.where(shared, common_update, common_state * .50)
        private_state = torch.where(private_active, private_update, private_state * .48)
        common_state = common_state.clamp(-4., 4.)
        private_state = private_state.clamp(-4., 4.)

        common_committed = common_committed | ((common_age >= common_confirm) & (common_evidence > 1.0))
        private_committed = private_committed | ((private_age >= private_confirm) & (private_evidence > 1.0))
        common_bad = torch.where(has_read & (common_gain < -1.25), common_bad + 1,
                                 torch.zeros_like(common_bad))
        private_bad = torch.where(present & (private_gain < -1.25), private_bad + 1,
                                  torch.zeros_like(private_bad))
        revoke_common = common_committed & ((common_bad >= 1) | (common_evidence < -2.0))
        revoke_private = private_committed & ((private_bad >= 1) | (private_evidence < -2.0))
        common_state = torch.where(revoke_common, torch.zeros_like(common_state), common_state)
        private_state = torch.where(revoke_private, torch.zeros_like(private_state), private_state)
        common_evidence = torch.where(revoke_common, torch.zeros_like(common_evidence), common_evidence)
        private_evidence = torch.where(revoke_private, torch.zeros_like(private_evidence), private_evidence)
        common_committed = common_committed & ~revoke_common
        private_committed = private_committed & ~revoke_private
        common_age = torch.where(revoke_common, torch.zeros_like(common_age), common_age)
        private_age = torch.where(revoke_private, torch.zeros_like(private_age), private_age)
        common_bad = torch.where(revoke_common, torch.zeros_like(common_bad), common_bad)
        private_bad = torch.where(revoke_private, torch.zeros_like(private_bad), private_bad)

        # Keep the slow background adapting during provisional trials. If it
        # froze at trial onset, ordinary cross-channel forecast bias could
        # preload the persistence clock and let a brief pulse commit early.
        # Once a branch is committed, freeze only that channel's background.
        committed_after_update = common_committed.expand(-1, channels) | private_committed
        learn_anchor = present & ~committed_after_update
        alpha_anchor = 1. - torch.pow(torch.full_like(private_state, .96), dt.expand(-1, channels))
        anchor_update = anchor_state + alpha_anchor * (z - anchor_state)
        anchor_state = torch.where(learn_anchor, anchor_update, anchor_state).clamp(-3., 3.)

    return ForkTrace(torch.stack(outputs, 1), torch.stack(provisional, 1), torch.stack(committed, 1))


@torch.jit.script
def liquid_regime_fork(local: Tensor, base: Tensor, values: Tensor, visible: Tensor,
                       gaps: Tensor, scale: Tensor, common_confirm: int = 9,
                       private_confirm: int = 4,
                       joint_rollback: bool = True) -> JointForkTrace:
    """Reversible channel forks whose output gate and state share evidence.

    Common-mode agreement opens per-channel proposals; it never shares the
    committed correction itself. A same-channel shadow loss can close the
    output gate immediately, and two consecutive losses erase that channel's
    fork state. The local forecast is therefore also the rollback target.
    """
    b, length, channels = base.shape
    zero = torch.zeros_like(base[:, 0])
    anchor_state = zero.clone()
    common_state = zero.clone()
    private_state = zero.clone()
    common_evidence = zero.clone()
    private_evidence = zero.clone()
    common_age = torch.zeros_like(zero, dtype=torch.long)
    private_age = torch.zeros_like(common_age)
    common_sign = zero.clone()
    private_sign = zero.clone()
    common_committed = torch.zeros_like(common_age, dtype=torch.bool)
    private_committed = torch.zeros_like(private_age, dtype=torch.bool)
    common_bad = torch.zeros_like(common_age)
    private_bad = torch.zeros_like(private_age)
    credit = zero.clone()
    wins = torch.zeros((4, b, channels), device=base.device, dtype=base.dtype)
    negative_streak = torch.zeros_like(common_age)
    positive_streak = torch.zeros_like(common_age)
    blocked = torch.zeros_like(common_committed)
    quarantined = torch.zeros_like(common_committed)
    recovery_count = torch.zeros_like(common_age)
    last_observation = zero.clone()
    last_observed = torch.zeros_like(common_committed)
    forecasts = torch.jit.annotate(list[Tensor], [])
    provisionals = torch.jit.annotate(list[Tensor], [])
    committed_rows = torch.jit.annotate(list[Tensor], [])
    weight_rows = torch.jit.annotate(list[Tensor], [])
    revoked_rows = torch.jit.annotate(list[Tensor], [])
    s = scale.clamp_min(.10).unsqueeze(0)

    for t in range(length):
        common_pending = common_age > 0
        private_pending = private_age > 0
        common_weight = torch.where(common_committed, torch.ones_like(common_state),
                                    torch.where(common_pending, torch.full_like(common_state, .82),
                                                torch.zeros_like(common_state)))
        private_weight = torch.where(private_committed, torch.ones_like(private_state),
                                     torch.where(private_pending, torch.full_like(private_state, .82),
                                                 torch.zeros_like(private_state)))
        fork = base[:, t] + s * (anchor_state + common_state * common_weight +
                                 private_state * private_weight)
        active = common_committed | common_pending | private_committed | private_pending
        branch_sign = torch.where(common_committed | common_pending, common_sign, private_sign)
        count = (wins > 0).sum(0)
        strength = torch.sigmoid(credit)
        warm = .28 + .20 * strength
        verified = .50 + .40 * strength
        ceiling = torch.where(common_committed | private_committed,
                              torch.ones_like(credit), torch.full_like(credit, .60))
        proposed_weight = torch.minimum(ceiling, torch.where(count >= 2, verified, warm))
        applied_weight = proposed_weight * active.to(base.dtype) * (~blocked).to(base.dtype)
        forecasts.append(torch.lerp(local[:, t], fork, applied_weight))
        provisionals.append(((common_pending & ~common_committed) |
                             (private_pending & ~private_committed)))
        committed_rows.append(common_committed | private_committed)
        weight_rows.append(applied_weight)

        present = visible[:, t]
        dt = gaps[:, t:t+1].clamp_min(1.).clamp_max(4.)
        observed_delta = ((values[:, t] - last_observation) / s) / dt
        has_delta = present & last_observed
        z = ((values[:, t] - base[:, t]) / s).clamp(-8., 8.)
        innovation = z - anchor_state
        pos = present & (innovation > 1.25)
        neg = present & (innovation < -1.25)
        pos_count = pos.sum(-1, keepdim=True)
        neg_count = neg.sum(-1, keepdim=True)
        present_count = present.sum(-1, keepdim=True).clamp_min(1)
        direction = torch.where(pos_count >= neg_count, torch.ones_like(pos_count, dtype=base.dtype),
                                -torch.ones_like(pos_count, dtype=base.dtype))
        same = present & (innovation * direction > 1.25)
        same_count = same.sum(-1, keepdim=True)
        coherence = same_count.to(base.dtype) / present_count.to(base.dtype)
        common_level = ((innovation * same.to(base.dtype)).sum(-1, keepdim=True) /
                        same_count.clamp_min(1).to(base.dtype))
        shared = (coherence >= .75) & (same_count >= 2) & (common_level.abs() > 1.25)
        common_observe = present & shared.expand(-1, channels) & same & ~quarantined
        private_innovation = torch.where(shared.expand(-1, channels),
                                         torch.zeros_like(innovation), innovation)
        private_observe = (present & ~shared.expand(-1, channels) &
                           (private_innovation.abs() > 1.25) & ~quarantined)

        common_gain = innovation.square() - (innovation - common_state * common_weight).square()
        private_gain = private_innovation.square() - (private_innovation - private_state * private_weight).square()
        common_score = common_observe | common_committed
        private_score = private_observe | private_committed
        common_evidence = torch.where(common_score,
                                      (.82 * common_evidence + common_gain - .08).clamp(-12., 24.),
                                      torch.zeros_like(common_evidence))
        private_evidence = torch.where(private_score,
                                       (.82 * private_evidence + private_gain - .08).clamp(-12., 24.),
                                       torch.zeros_like(private_evidence))

        common_same_sign = (common_age > 0) & (common_sign * torch.sign(innovation) > 0.)
        common_age = torch.where(common_observe,
                                 torch.where(common_same_sign, common_age + 1,
                                             torch.ones_like(common_age)),
                                 torch.zeros_like(common_age))
        common_sign = torch.where(common_observe, torch.sign(innovation), common_sign)
        private_same_sign = (private_age > 0) & (private_sign * torch.sign(private_innovation) > 0.)
        private_age = torch.where(private_observe,
                                  torch.where(private_same_sign, private_age + 1,
                                              torch.ones_like(private_age)),
                                  torch.zeros_like(private_age))
        private_sign = torch.where(private_observe, torch.sign(private_innovation), private_sign)

        dt = gaps[:, t:t+1].clamp(0., 4.)
        alpha_common = 1. - torch.pow(torch.full_like(dt, .28), dt).expand(-1, channels)
        alpha_private = 1. - torch.pow(torch.full_like(private_state, .42), dt.expand(-1, channels))
        common_update = common_state + alpha_common * (innovation - common_state)
        private_update = private_state + alpha_private * (private_innovation - private_state)
        common_state = torch.where(common_observe, common_update, common_state * .50)
        private_state = torch.where(private_observe, private_update, private_state * .48)
        common_state = common_state.clamp(-4., 4.)
        private_state = private_state.clamp(-4., 4.)
        common_committed = common_committed | ((common_age >= common_confirm) & (common_evidence > 1.0))
        private_committed = private_committed | ((private_age >= private_confirm) & (private_evidence > 1.0))

        local_error = ((values[:, t] - local[:, t]) / s).square()
        fork_error = ((values[:, t] - fork) / s).square()
        gain = (torch.log1p(local_error) - torch.log1p(fork_error)).clamp(-3., 3.)
        usable = present & active
        positive = usable & (gain > .08)
        negative = usable & (gain < -.08)
        credit = torch.where(usable, (.86 * credit + gain - .04).clamp(-8., 8.), credit)
        credit = torch.where(negative, torch.full_like(credit, -4.), credit)
        wins[t % 4] = torch.where(positive, torch.ones_like(gain), torch.zeros_like(gain))
        wins = torch.where(negative.unsqueeze(0), torch.zeros_like(wins), wins)
        credit = torch.where(active, credit, torch.zeros_like(credit))
        wins = torch.where(active.unsqueeze(0), wins, torch.zeros_like(wins))
        negative_streak = torch.where(negative, negative_streak + 1, torch.zeros_like(negative_streak))
        positive_streak = torch.where(positive, positive_streak + 1, torch.zeros_like(positive_streak))
        negative_streak = torch.where(active, negative_streak, torch.zeros_like(negative_streak))
        positive_streak = torch.where(active, positive_streak, torch.zeros_like(positive_streak))
        if joint_rollback:
            observed_return = (active & has_delta & (branch_sign * observed_delta < -.8) &
                               (gain < 0.))
            blocked = torch.where(active & negative, torch.ones_like(blocked), blocked)
            blocked = torch.where(active & (positive_streak >= 2), torch.zeros_like(blocked), blocked)
            blocked = torch.where(~active, torch.zeros_like(blocked), blocked)
            common_counter = (common_committed & present & (common_state.abs() > .35) &
                              (innovation.abs() < .25 * common_state.abs()) &
                              (common_state * common_sign > 0.))
            private_counter = (private_committed & present & (private_state.abs() > .35) &
                               (private_innovation.abs() < .25 * private_state.abs()) &
                               (private_state * private_sign > 0.))
            rollback = active & ((negative_streak >= 2) | observed_return)
        else:
            common_counter = torch.zeros_like(common_committed)
            private_counter = torch.zeros_like(private_committed)
            rollback = torch.zeros_like(active)
        common_bad = torch.where(common_committed & present & (common_gain < -1.25),
                                 common_bad + 1, torch.zeros_like(common_bad))
        private_bad = torch.where(private_committed & present & (private_gain < -1.25),
                                  private_bad + 1, torch.zeros_like(private_bad))
        revoke_common = common_committed & ((common_bad >= 1) | (common_evidence < -2.0) | common_counter)
        revoke_private = private_committed & ((private_bad >= 1) | (private_evidence < -2.0) | private_counter)
        revoked = revoke_common | revoke_private | rollback
        common_reset = revoke_common | rollback
        private_reset = revoke_private | rollback
        common_state = torch.where(common_reset, torch.zeros_like(common_state), common_state)
        private_state = torch.where(private_reset, torch.zeros_like(private_state), private_state)
        common_evidence = torch.where(common_reset, torch.zeros_like(common_evidence), common_evidence)
        private_evidence = torch.where(private_reset, torch.zeros_like(private_evidence), private_evidence)
        common_committed = common_committed & ~common_reset
        private_committed = private_committed & ~private_reset
        common_age = torch.where(common_reset, torch.zeros_like(common_age), common_age)
        private_age = torch.where(private_reset, torch.zeros_like(private_age), private_age)
        common_bad = torch.where(common_reset, torch.zeros_like(common_bad), common_bad)
        private_bad = torch.where(private_reset, torch.zeros_like(private_bad), private_bad)
        common_sign = torch.where(common_reset, torch.zeros_like(common_sign), common_sign)
        private_sign = torch.where(private_reset, torch.zeros_like(private_sign), private_sign)
        credit = torch.where(rollback, torch.zeros_like(credit), credit)
        wins = torch.where(rollback.unsqueeze(0), torch.zeros_like(wins), wins)
        blocked = torch.where(rollback, torch.zeros_like(blocked), blocked)
        if joint_rollback:
            quarantined = torch.where(revoked, torch.ones_like(quarantined), quarantined)
            stable_return = present & (innovation.abs() < .75)
            recovery_count = torch.where(quarantined & stable_return,
                                         recovery_count + 1,
                                         torch.where(quarantined, torch.zeros_like(recovery_count),
                                                     recovery_count))
            released = quarantined & (recovery_count >= 2)
            quarantined = quarantined & ~released
            recovery_count = torch.where(quarantined, recovery_count,
                                         torch.zeros_like(recovery_count))
        revoked_rows.append(revoked)

        committed_now = common_committed | private_committed
        alpha_anchor = 1. - torch.pow(torch.full_like(private_state, .96), dt.expand(-1, channels))
        anchor_update = anchor_state + alpha_anchor * (z - anchor_state)
        anchor_state = torch.where(present & ~committed_now, anchor_update, anchor_state).clamp(-3., 3.)
        last_observation = torch.where(present, values[:, t], last_observation)
        last_observed = last_observed | present

    return JointForkTrace(torch.stack(forecasts, 1), torch.stack(provisionals, 1),
                          torch.stack(committed_rows, 1), torch.stack(weight_rows, 1),
                          torch.stack(revoked_rows, 1))


@torch.jit.script
def select_counterfactual(local: Tensor, fork: Tensor, values: Tensor,
                          visible: Tensor, provisional: Tensor, committed: Tensor,
                          scale: Tensor, window: int = 4) -> MixtureTrace:
    """Select the fork only while its own causal trial/commit state is active.

    Before commitment the trial can receive a small forecast weight so it can
    demonstrate one-step value. Larger weights require two recent per-channel
    wins. Commit status raises the ceiling but never bypasses the same-channel
    predictive check. Evidence is cleared as soon as that channel's fork is
    inactive, preventing the stable/base model from earning stale credit.
    """
    credit = torch.zeros_like(local[:, 0])
    wins = torch.zeros((window, local.size(0), local.size(2)),
                       device=local.device, dtype=local.dtype)
    forecasts = torch.jit.annotate(list[Tensor], [])
    weights = torch.jit.annotate(list[Tensor], [])
    s = scale.clamp_min(.10).unsqueeze(0)
    for t in range(local.size(1)):
        active = provisional[:, t] | committed[:, t]
        count = (wins > 0).sum(0)
        strength = torch.sigmoid(credit)
        warm = .28 + .20 * strength
        verified = .50 + .40 * strength
        ceiling = torch.where(committed[:, t], torch.ones_like(credit),
                              torch.full_like(credit, .60))
        supported = torch.where(count >= 2, verified, warm)
        weight = torch.minimum(ceiling, supported) * active.to(local.dtype)
        weights.append(weight)
        forecasts.append(torch.lerp(local[:, t], fork[:, t], weight))

        local_error = ((values[:, t] - local[:, t]) / s).square()
        fork_error = ((values[:, t] - fork[:, t]) / s).square()
        gain = (torch.log1p(local_error) - torch.log1p(fork_error)).clamp(-3., 3.)
        visible_now = visible[:, t] & active
        revoke = visible_now & (gain < -1.0)
        credit = torch.where(visible_now, (.86 * credit + gain - .04).clamp(-8., 8.), credit)
        credit = torch.where(revoke, torch.full_like(credit, -4.), credit)
        wins[t % window] = torch.where(visible_now & (gain > .08), torch.ones_like(gain),
                                       torch.zeros_like(gain))
        wins = torch.where(revoke.unsqueeze(0), torch.zeros_like(wins), wins)
        inactive = ~active
        credit = torch.where(inactive, torch.zeros_like(credit), credit)
        wins = torch.where(inactive.unsqueeze(0), torch.zeros_like(wins), wins)
    return MixtureTrace(torch.stack(forecasts, 1), torch.stack(weights, 1))
