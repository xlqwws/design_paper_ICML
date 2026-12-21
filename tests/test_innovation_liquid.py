"""Mechanism, masking and causal API checks, runnable with unittest."""
import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest('PyTorch is required for the liquid adapter tests') from exc

from dlvae_icml.innovation_liquid import InnovationLiquid, LiquidState


class InnovationLiquidTests(unittest.TestCase):
    def test_streaming_and_chunking_are_equivalent(self):
        torch.manual_seed(24)
        core = InnovationLiquid(3)
        r = torch.randn(3, 7, 3)
        g = torch.rand(3, 7) * 5
        mask = torch.rand_like(r) > .3
        all_correction, full = core(r, g, mask)
        first, carry = core(r[:, :3], g[:, :3], mask[:, :3])
        second, final = core(r[:, 3:], g[:, 3:], mask[:, 3:], carry)
        torch.testing.assert_close(all_correction, torch.cat((first, second), dim=1))
        for expected, actual in zip(full, final):
            torch.testing.assert_close(expected, actual)
        steps = []
        state = None
        for j in range(r.size(1)):
            prediction, state, _ = core.step(r[:, j], g[:, j], mask[:, j], state)
            steps.append(prediction)
        torch.testing.assert_close(all_correction, torch.stack(steps, dim=1))

    def test_isolated_spike_has_analytic_bound(self):
        core = InnovationLiquid(1)
        huge = torch.tensor([[1e6]])
        gap = torch.ones(1)
        observed = torch.ones_like(huge, dtype=torch.bool)
        _, _, constants = core.coefficients()
        scale, floor, _, _, _ = constants[:, 0]
        before, first, gain = core.step(huge, gap, observed)
        torch.testing.assert_close(before, torch.zeros_like(before))
        torch.testing.assert_close(gain.reshape(()), floor)
        self.assertLessEqual(float(first.correction.abs().max()), float(floor * scale + 1e-7))
        _, _, confirm = core.step(huge, gap, observed, first)
        _, _, conflict = core.step(-huge, gap, observed, first)
        self.assertGreater(float(confirm), float(gain))
        torch.testing.assert_close(conflict, gain)

    def test_missing_intervals_compose_and_mask_nan(self):
        core = InnovationLiquid(2)
        residual = torch.tensor([[float('nan'), float('nan')]])
        mask = torch.zeros_like(residual, dtype=torch.bool)
        state = LiquidState(torch.tensor([[.4, -.8]]), torch.tensor([[.5, -.65]]))
        _, direct, gain = core.step(residual, torch.tensor([5.]), mask, state)
        _, intermediate, _ = core.step(residual, torch.tensor([2.]), mask, state)
        _, separate, _ = core.step(residual, torch.tensor([3.]), mask, intermediate)
        self.assertTrue((gain == 0).all())
        for a, b in zip(direct, separate):
            torch.testing.assert_close(a, b)

    def test_no_current_or_future_observation_is_read(self):
        torch.manual_seed(25)
        core = InnovationLiquid(2)
        x = torch.randn(3, 8, 2)
        gap = torch.ones(3, 8)
        seen = torch.ones_like(x, dtype=torch.bool)
        x_changed = x.clone()
        x_changed[:, 4:] = 100
        a, _ = core(x, gap, seen)
        b, _ = core(x_changed, gap, seen)
        torch.testing.assert_close(a[:, :5], b[:, :5])
        self.assertGreater(float((a[:, 5:] - b[:, 5:]).abs().sum()), 0.)

    def test_only_online_state_changes(self):
        core = InnovationLiquid(2)
        before = core.raw.detach().clone()
        x = torch.full((3, 6, 2), 3.)
        with torch.no_grad():
            readout, state = core(x, torch.ones(3, 6), x > 0)
        self.assertGreater(float(state.correction.sum()), 0.)
        torch.testing.assert_close(core.raw, before)
        fresh, _ = core(x, torch.ones(3, 6), x > 0)
        torch.testing.assert_close(fresh, readout)


if __name__ == '__main__':
    unittest.main()
