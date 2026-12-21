"""Causality, rollback and chunk equivalence for the explicit trial state."""
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest('PyTorch is required') from error

from dlvae_icml.reversible_liquid import FeedbackQuarantine, ReversibleLiquid


class TrialTests(unittest.TestCase):
    def test_same_first_observation_then_confirm_or_revoke(self):
        layer = ReversibleLiquid(4)
        shared = torch.full((1,4),1.6)
        gap = torch.ones(1)
        available = shared > 0
        first, prior = layer.predict(gap,layer.initial_state(shared))
        torch.testing.assert_close(first, torch.zeros_like(first))
        trial, info = layer.assimilate(prior,shared,available)
        self.assertEqual(float(info.verified_mass.max()),0.)
        self.assertGreater(float(trial.mass.min()),.2)
        tentative, prior = layer.predict(gap,trial)
        self.assertGreater(float((tentative-prior.committed).min()),.25)
        repeated, confirmed = layer.assimilate(prior,shared,available)
        reverted, rejected = layer.assimilate(prior,torch.zeros_like(shared),available)
        self.assertGreater(float(confirmed.verified_mass.min()),.5)
        self.assertEqual(float(rejected.verified_mass.max()),0.)
        self.assertLess(float(reverted.committed.max()),.18)
        self.assertGreater(float(repeated.committed.min()),.7)
        self.assertEqual(float(reverted.mass.max()),0.)

    def test_no_verify_merges_a_rejected_trial(self):
        x = torch.full((1,4),1.6)
        gap = torch.ones(1)
        expansions = []
        for variant in ('reversible','no_verify'):
            layer = ReversibleLiquid(4,variant)
            _, prior = layer.predict(gap,layer.initial_state(x))
            state, _ = layer.assimilate(prior,x,x>0)
            _, prior = layer.predict(gap,state)
            state, _ = layer.assimilate(prior,torch.zeros_like(x),x>0)
            expansions.append(float(state.committed.max()))
        self.assertGreater(expansions[1]-expansions[0], .25)

    def test_scan_matches_chunks_and_predictions_do_not_read_current_value(self):
        torch.manual_seed(13)
        layer = ReversibleLiquid(4)
        x = torch.randn(4,12,4)
        gap = torch.rand(4,12)*7
        available = torch.rand_like(x) > .2
        pred, end = layer(x,gap,available)
        a, state = layer(x[:,:6],gap[:,:6],available[:,:6])
        b, last = layer(x[:,6:],gap[:,6:],available[:,6:],state)
        torch.testing.assert_close(pred,torch.cat((a,b),dim=1))
        for one,two in zip(end,last):
            torch.testing.assert_close(one,two)
        changed = x.clone(); changed[:,6:] = 70.
        other, _ = layer(changed,gap,available)
        torch.testing.assert_close(pred[:,:7],other[:,:7])
        pred.square().mean().backward()
        self.assertTrue(torch.isfinite(layer.raw.grad).all())

    def test_gap_expires_pending_mass_and_missing_does_not_verify(self):
        layer = ReversibleLiquid(4)
        x = torch.full((1,4),1.6)
        gap = torch.ones(1)
        _, prior = layer.predict(gap,layer.initial_state(x))
        state,_ = layer.assimilate(prior,x,x>0)
        _, short = layer.predict(gap,state)
        _, long = layer.predict(gap*30,state)
        self.assertTrue((short.mass > long.mass).all())
        kept, info = layer.assimilate(long,torch.full_like(x,float('nan')),x<0)
        self.assertEqual(float(info.verified_mass.max()),0.)
        for one,two in zip(kept,long):
            torch.testing.assert_close(one,two)

    def test_host_feedback_quarantine_is_causal_and_releases_a_confirmed_shift(self):
        layer = FeedbackQuarantine(4)
        pulses = torch.zeros(1,5,4)
        pulses[:,2] = 1.7
        shift = pulses.clone()
        shift[:,3:] = 1.7
        gap = torch.ones(1,5)
        visible = torch.ones_like(pulses,dtype=torch.bool)
        raw_pulse,_ = layer(pulses,gap,visible)
        raw_shift,_ = layer(shift,gap,visible)
        torch.testing.assert_close(raw_pulse[:,:3],raw_shift[:,:3])
        self.assertLess(float(raw_pulse[:,2].max()),1.0)
        self.assertLess(float(raw_pulse[:,3].abs().max()),.15)
        self.assertGreater(float(raw_shift[:,3].min()),1.25)
        head,state = layer(shift[:,:3],gap[:,:3],visible[:,:3])
        tail,_ = layer(shift[:,3:],gap[:,3:],visible[:,3:],state)
        torch.testing.assert_close(raw_shift,torch.cat((head,tail),dim=1))


if __name__ == '__main__':
    unittest.main()
