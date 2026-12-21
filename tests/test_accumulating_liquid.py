"""Causal readout, delayed commitment, and reversal of an already active lease."""
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest('PyTorch is required') from error

from dlvae_icml.accumulating_liquid import AccumulatingLiquid
from dlvae_icml.retreat_liquid import RetreatLiquid


class AccumulationTests(unittest.TestCase):
    def sample(self,layer,state,value,gap=1.,available=True):
        x=torch.full((1,4),value)
        dt=torch.tensor([gap])
        support=torch.full_like(x,available,dtype=torch.bool)
        forecast,prior=layer.advance(dt,state)
        result,transition=layer.assimilate(prior,x,support,dt)
        return forecast,result,transition

    def test_delays_lease_and_undoes_a_later_lease(self):
        layer=AccumulatingLiquid(4)
        state=layer.initial_state(torch.zeros(1,4))
        for index in range(1,13):
            forecast,state,flags=self.sample(layer,state,1.8)
            if index==2:
                self.assertGreater(float(forecast.min()),.30)
            if index<9:
                self.assertTrue((state.lease==0).all())
            self.assertFalse(flags.archived.any())
        self.assertTrue((state.lease>.5).all())
        self.assertTrue((state.anchor==0).all())
        _,state,flags=self.sample(layer,state,0.)
        self.assertTrue(flags.revoked.all())
        self.assertTrue((state.lease==0).all())
        estimate,_=layer.advance(torch.ones(1),state)
        torch.testing.assert_close(estimate,torch.zeros_like(estimate))

    def test_archive_requires_longer_evidence(self):
        layer=AccumulatingLiquid(4)
        state=layer.initial_state(torch.zeros(1,4))
        for index in range(1,25):
            _,state,flags=self.sample(layer,state,1.8)
            self.assertEqual(bool(flags.archived.all()),index==24)
        self.assertGreater(float(state.anchor.min()),1.5)

    def test_missing_and_duplicate_timestamp_do_not_certify(self):
        layer=AccumulatingLiquid(4)
        state=layer.initial_state(torch.zeros(1,4))
        _,state,_=self.sample(layer,state,1.8)
        for _ in range(12):
            _,state,_=self.sample(layer,state,1.8,gap=0.)
            _,state,_=self.sample(layer,state,float('nan'),gap=1.,available=False)
        self.assertTrue((state.support==1.).all())
        self.assertTrue((state.lease==0.).all())

    def test_read_before_update_and_chunk_equivalence(self):
        torch.manual_seed(4)
        layer=AccumulatingLiquid(4)
        x=torch.randn(4,16,4); gap=torch.rand(4,16)*6
        visible=torch.rand_like(x)>.3
        y,state=layer(x,gap,visible)
        a,stored=layer(x[:,:7],gap[:,:7],visible[:,:7])
        b,end=layer(x[:,7:],gap[:,7:],visible[:,7:],stored)
        torch.testing.assert_close(y,torch.cat((a,b),1))
        for one,two in zip(state,end):
            torch.testing.assert_close(one,two)
        changed=x.clone(); changed[:,6:]=2.8
        z,_=layer(changed,gap,visible)
        torch.testing.assert_close(y[:,:7],z[:,:7])
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(layer.raw.grad).all())

    def test_ablations_change_the_expected_path(self):
        trials={m:AccumulatingLiquid(4,m) for m in ('accumulating','early_lease','no_revoke','no_fast')}
        states={m:a.initial_state(torch.zeros(1,4)) for m,a in trials.items()}
        for iteration in range(11):
            for m,a in trials.items():
                pred,states[m],_=self.sample(a,states[m],1.8)
                if iteration==1 and m=='no_fast':
                    self.assertTrue((pred==0).all())
                if iteration==2:
                    self.assertEqual(bool((states[m].lease>0).all()),m=='early_lease')
        _,normal,flags=self.sample(trials['accumulating'],states['accumulating'],0.)
        _,retained,other=self.sample(trials['no_revoke'],states['no_revoke'],0.)
        self.assertTrue(flags.revoked.all())
        self.assertFalse(other.revoked.any())
        self.assertTrue((retained.lease>normal.lease).all())

    def test_retreat_blocks_two_available_observations_before_reentry(self):
        layer=RetreatLiquid(4,2)
        state=layer.initial_state(torch.zeros(1,4))
        for _ in range(12):
            _,state,_=self.sample(layer,state,1.8)
        _,state,flags=self.sample(layer,state,0.)
        self.assertTrue(flags.revoked.all())
        self.assertTrue((state.evidence==-2.).all())
        _,state,_=self.sample(layer,state,0.,gap=40.,available=False)
        self.assertTrue((state.evidence==-2.).all())
        for _ in range(2):
            _,state,_=self.sample(layer,state,1.8)
            self.assertTrue((state.support==0.).all())
        _,state,_=self.sample(layer,state,1.8)
        self.assertTrue((state.support==1.).all())


if __name__=='__main__':
    unittest.main()
