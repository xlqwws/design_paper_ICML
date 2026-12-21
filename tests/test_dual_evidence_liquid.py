"""Regression tests for the dual-evidence adapter's explicit causal contract."""
import unittest

try:
    import torch
except ImportError as exc:
    raise unittest.SkipTest('PyTorch is required for the dual-evidence adapter tests') from exc

from dlvae_icml.dual_evidence_liquid import DualEvidenceLiquid, peer_support


class DualEvidenceTests(unittest.TestCase):
    def test_one_peer_cannot_confirm_and_target_is_excluded(self):
        boundary = torch.tensor(.6)
        isolated = torch.tensor([[.99, 0., 0., 0.]])
        torch.testing.assert_close(peer_support(isolated, boundary), torch.zeros_like(isolated))
        event = torch.tensor([[.98, -.99, .96, 0.]])
        changed_target = event.clone()
        changed_target[:, 0] = 0.
        torch.testing.assert_close(peer_support(event, boundary)[:, 0],
                                   peer_support(changed_target, boundary)[:, 0])
        self.assertGreater(float(peer_support(event, boundary)[:, 0]), 0.)

    def test_missing_peers_cannot_vote_even_if_their_residual_is_large(self):
        model = DualEvidenceLiquid(4)
        residual = torch.tensor([[20., 20., 20., 20.]])
        valid = torch.tensor([[True, False, False, False]])
        _, state, _, confidence = model.step(residual, torch.ones(1), valid)
        self.assertEqual(float(confidence.abs().max()), 0.)
        self.assertEqual(float(state.correction[0, 1:].abs().max()), 0.)

    def test_same_step_corroboration_changes_only_next_prediction(self):
        model = DualEvidenceLiquid(4)
        residual = torch.full((1, 4), 2.)
        initial, state, gain, confidence = model.step(residual, torch.ones(1), residual > 0)
        zero = torch.zeros_like(residual)
        torch.testing.assert_close(initial, zero)
        specific = DualEvidenceLiquid(4, mode='temporal')
        _, alternative, other_gain, _ = specific.step(residual, torch.ones(1), residual > 0)
        self.assertTrue((confidence > 0).all())
        self.assertTrue((gain > other_gain).all())
        self.assertTrue((state.correction > alternative.correction).all())
        prior = model.predict_state(torch.ones(1), model.initial_state(residual))
        streamed_state, streamed_gain, streamed_confidence = model.assimilate(prior, residual, residual > 0)
        torch.testing.assert_close(initial, prior.correction)
        torch.testing.assert_close(state.correction, streamed_state.correction)
        torch.testing.assert_close(gain, streamed_gain)
        torch.testing.assert_close(confidence, streamed_confidence)

    def test_full_scan_equals_streaming_and_has_finite_gradients(self):
        torch.manual_seed(21)
        model = DualEvidenceLiquid(4)
        x = torch.randn(4, 9, 4)
        gap = 1. + 3. * torch.rand(4, 9)
        mask = torch.rand_like(x) > .2
        predicted, state = model(x, gap, mask)
        predicted.square().mean().backward()
        self.assertTrue(torch.isfinite(model.raw.grad).all())
        self.assertTrue(torch.isfinite(model.threshold.grad))
        pred, prior = model(x[:, :4], gap[:, :4], mask[:, :4])
        continuation, end = model(x[:, 4:], gap[:, 4:], mask[:, 4:], prior)
        torch.testing.assert_close(predicted, torch.cat((pred, continuation), dim=1))
        for a, b in zip(state, end):
            torch.testing.assert_close(a, b)

    def test_one_channel_mode_uses_temporal_evidence(self):
        full = DualEvidenceLiquid(1)
        temporal = DualEvidenceLiquid(1, mode='temporal')
        x = torch.full((1, 4, 1), 2.)
        gap = torch.ones_like(x[:, :, 0])
        torch.testing.assert_close(full(x, gap, x > 0)[0], temporal(x, gap, x > 0)[0])


if __name__ == '__main__':
    unittest.main()
