"""Causal history replacement and preserved pre-event predictions."""
import unittest

try:
    import torch
except ImportError as error:
    raise unittest.SkipTest('PyTorch is required') from error

from dlvae_icml.joint_rollback import observe_reversals, revise_prefix


class RollbackTests(unittest.TestCase):
    def traces(self,size,onset,clear):
        pulse=torch.zeros(2,size,4)
        pulse[:,onset:clear]=2.
        step=pulse.clone();step[:,clear:]=2.
        mask=torch.ones_like(pulse,dtype=torch.bool)
        gaps=torch.ones_like(pulse[:,:,0]); gaps[:,0]=0.
        return pulse,step,mask,gaps

    def test_pulse_and_persistent_change_share_decisions_until_the_return(self):
        pulse,step,mask,gap=self.traces(32,6,17)
        y=observe_reversals(pulse,mask,gap,torch.full((4,),.20))
        z=observe_reversals(step,mask,gap,torch.full((4,),.20))
        self.assertTrue(torch.equal(y.start[:,:17],z.start[:,:17]))
        self.assertTrue((y.start[:,:17]<0).all())
        self.assertTrue((y.start[:,17]==6).all())
        self.assertTrue((z.start<0).all())

    def test_long_label_window_can_retain_a_rollback_reference(self):
        pulse,_,mask,gap=self.traces(72,8,57)
        v=observe_reversals(pulse,mask,gap,torch.full((4,),.20),.65,768)
        self.assertTrue((v.start[:,57]==8).all())

    def test_cannot_revise_future_current_or_missing_values(self):
        y=torch.arange(12.).reshape(1,6,2)
        mask=torch.ones_like(y,dtype=torch.bool); mask[0,3,0]=False
        start=torch.tensor([[1,-1]])
        revised,dropped=revise_prefix(y,mask,start,torch.tensor([[0.,0.]]),torch.tensor([[1.,1.]]),4)
        self.assertTrue(torch.equal(y[:,4:],revised[:,4:]))
        self.assertTrue(torch.equal(y[:,:,1],revised[:,:,1]))
        self.assertEqual(float(y[0,3,0]),float(revised[0,3,0]))
        self.assertEqual(int(dropped.sum()),2)
        self.assertAlmostEqual(float(revised[0,1,0]),.25)

    def test_missing_recovery_sample_cannot_trigger(self):
        pulse,_,mask,gap=self.traces(32,6,17)
        mask[:,17]=False
        y=observe_reversals(pulse,mask,gap,torch.full((4,),.20))
        self.assertTrue((y.start[:,17]<0).all())
        self.assertTrue((y.start[:,18]==6).all())


if __name__=='__main__':
    unittest.main()
