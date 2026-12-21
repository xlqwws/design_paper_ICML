import unittest

import torch

from dlvae_icml.liquid_regime_fork import liquid_regime_fork, select_counterfactual


class LiquidRegimeForkTests(unittest.TestCase):
    def test_legacy_selector_is_local_without_an_active_branch(self):
        local = torch.zeros(1, 6, 2)
        fork = torch.full_like(local, 5.0)
        values = torch.zeros_like(local)
        visible = torch.ones_like(local, dtype=torch.bool)
        inactive = torch.zeros_like(visible)
        result = select_counterfactual(local, fork, values, visible, inactive,
                                       inactive, torch.ones(2))
        self.assertTrue(torch.equal(result.forecast, local))
        self.assertEqual(float(result.weight.abs().sum()), 0.0)

    def test_legacy_selector_requires_shadow_wins_and_revokes(self):
        local = torch.zeros(1, 6, 1)
        fork = torch.ones_like(local)
        fork[:, 4:] = 3.0
        values = torch.ones_like(local)
        values[:, 4:] = 0.0
        visible = torch.ones_like(local, dtype=torch.bool)
        provisional = torch.ones_like(visible)
        committed = torch.zeros_like(visible)
        result = select_counterfactual(local, fork, values, visible, provisional,
                                       committed, torch.ones(1))
        weights = result.weight[0, :, 0]
        self.assertGreater(float(weights[2]), float(weights[0]))
        self.assertGreater(float(weights[2]), 0.0)
        self.assertGreater(float(weights[4]), 0.0)
        inactive = provisional.clone()
        inactive[:, 5:] = False
        result = select_counterfactual(local, fork, values, visible, inactive,
                                       committed, torch.ones(1))
        self.assertEqual(float(result.weight[0, 5, 0]), 0.0)

    def test_short_shared_pulses_do_not_commit(self):
        for duration in (3, 5, 8):
            length = duration + 8
            base = torch.zeros(2, length, 4)
            values = base.clone()
            values[:, 2:2 + duration] = 2.0
            visible = torch.ones_like(values, dtype=torch.bool)
            local = base.clone()
            trace = liquid_regime_fork(local, base, values, visible,
                                       torch.ones(2, length), torch.ones(4))
            self.assertFalse(bool(trace.committed[:, 2:2 + duration].any()),
                             msg=f"duration={duration}")
            return_time = 2 + duration
            self.assertTrue(bool(trace.revoked[:, return_time].all()),
                            msg=f"return evidence duration={duration}")
            self.assertEqual(float(trace.weight[:, return_time+1:].abs().max()), 0.0)

    def test_short_pulse_does_not_inherit_background_bias_age(self):
        duration = 3
        base = torch.full((1, 20, 4), .5)
        values = torch.zeros_like(base)
        values[:, 8:8 + duration] = 2.5
        visible = torch.ones_like(values, dtype=torch.bool)
        trace = liquid_regime_fork(base, base, values, visible, torch.ones(1, 20),
                                   torch.ones(4))
        self.assertFalse(bool(trace.committed[:, 8:8 + duration].any()))

    def test_persistent_shared_shift_commits_after_confirmation(self):
        base = torch.zeros(1, 20, 4)
        values = base.clone()
        values[:, 2:] = 2.0
        visible = torch.ones_like(values, dtype=torch.bool)
        trace = liquid_regime_fork(base, base, values, visible, torch.ones(1, 20),
                                   torch.ones(4))
        committed_times = torch.where(trace.committed[0, :, 0])[0]
        self.assertGreaterEqual(int(committed_times[0]), 10)

    def test_private_shift_commits_only_its_channel(self):
        base = torch.zeros(1, 16, 4)
        values = base.clone()
        values[:, 2:, 0] = 2.0
        visible = torch.ones_like(values, dtype=torch.bool)
        trace = liquid_regime_fork(base, base, values, visible, torch.ones(1, 16),
                                   torch.ones(4))
        self.assertTrue(bool(trace.committed[0, :, 0].any()))
        self.assertFalse(bool(trace.committed[0, :, 1:].any()))

    def test_counterevidence_rolls_back_channel_state_and_forecast_gate(self):
        base = torch.zeros(1, 24, 4)
        values = base.clone()
        values[:, 2:14] = 2.0
        visible = torch.ones_like(values, dtype=torch.bool)
        trace = liquid_regime_fork(base, base, values, visible, torch.ones(1, 24),
                                   torch.ones(4))
        self.assertTrue(bool(trace.committed[0, :, 0].any()))
        self.assertTrue(bool(trace.revoked[0, 14:, 0].any()))
        self.assertTrue(bool(trace.revoked[0, 14, :].all()))
        self.assertFalse(bool(trace.committed[0, 16:, 0].any()))
        self.assertEqual(float(trace.weight[0, 16:, 0].abs().max()), 0.0)


if __name__ == '__main__':
    unittest.main()
