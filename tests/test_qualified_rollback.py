import unittest

import torch

from dlvae_icml.channel_rollback_gate import accept_expansion, independent_recovery
from dlvae_icml.joint_rollback import RollbackPlan
from dlvae_icml.qualified_rollback import RecoveryEvidence, select_forecast, track_recovery


class QualifiedRollbackTests(unittest.TestCase):
    def track(self,x,shown=None):
        visible=torch.ones_like(x,dtype=torch.bool) if shown is None else shown
        gap=torch.ones_like(x[:,:,0]); gap[:,0]=0
        return track_recovery(x,visible,gap,x.new_full((x.shape[-1],),.2))

    def test_constant_three_step_fault_is_only_visible_after_its_return(self):
        permanent=torch.zeros((1,22,3)); permanent[:,8:]=2.
        pulse=permanent.clone(); pulse[:,11:]=0.
        a,b=self.track(permanent),self.track(pulse)
        self.assertTrue(torch.equal(a.plan.start[:,:11],b.plan.start[:,:11]))
        self.assertTrue(torch.equal(a.local[:,:12],b.local[:,:12]))
        self.assertTrue(torch.equal(a.uncertain[:,:12],b.uncertain[:,:12]))
        self.assertTrue((b.plan.start[0,11]==8).all())

    def test_very_long_displacement_preserves_pre_shift_reference(self):
        x=torch.zeros((1,108,2)); x[:,8:103]=2.
        evidence=self.track(x)
        self.assertTrue((evidence.plan.start[0,:103]<0).all())
        self.assertTrue((evidence.plan.start[0,103]==55).all())
        self.assertTrue((evidence.plan.anchor[0,103]==0).all())

    def test_missing_return_has_no_proposal(self):
        x=torch.zeros((1,19,2)); x[:,5:10]=2.
        seen=torch.ones_like(x,dtype=torch.bool); seen[:,10:]=False
        evidence=self.track(x,seen)
        self.assertTrue((evidence.plan.start<0).all())

    def test_verifier_scores_prior_forecasts_and_can_retract(self):
        shape=(1,12,2)
        seen=torch.ones(shape,dtype=torch.bool); raw=torch.zeros(shape)
        stable=torch.zeros_like(raw); replay=torch.full_like(raw,3.)
        start=torch.full(shape,-1,dtype=torch.long); start[:,4]=0
        evidence=RecoveryEvidence(RollbackPlan(start,stable,stable),stable,~seen)
        chosen=select_forecast(raw,seen,stable,replay,evidence,raw.new_full((2,),.2))
        immediate=select_forecast(raw,seen,stable,replay,evidence,raw.new_full((2,),.2),False)
        self.assertTrue((chosen[:,:5]==0).all())
        self.assertTrue((chosen[:,5]>0).all())
        self.assertTrue((chosen[:,9:]==0).all())
        self.assertTrue((immediate[:,9:]==3).all())

    def test_channel_evidence_cannot_borrow_a_peer(self):
        a=torch.zeros((1,24,2)); a[:,7:15,0]=2.
        b=a.clone(); b[:,8:12,1]=3.
        visible=torch.ones_like(a,dtype=torch.bool)
        gap=torch.ones_like(a[:,:,0]); gap[:,0]=0
        scale=a.new_full((2,),.2)
        left=independent_recovery(a,visible,gap,scale)
        right=independent_recovery(b,visible,gap,scale)
        torch.testing.assert_close(left.start[:,:,0],right.start[:,:,0],rtol=0,atol=0)

    def test_late_losses_revoke_only_the_affected_channel(self):
        raw=torch.zeros((1,15,2)); raw[:,5:8,0]=2.
        local=torch.zeros_like(raw); shadow=torch.full_like(raw,2.)
        visible=torch.ones_like(raw,dtype=torch.bool)
        starts=torch.full_like(raw,-1,dtype=torch.long); starts[:,4]=0
        output=accept_expansion(raw,visible,local,shadow,starts,raw.new_full((2,),.2))
        self.assertFalse(output.accepted[:,:7].any())
        self.assertTrue(output.accepted[0,7,0])
        self.assertFalse(output.accepted[0,:,1].any())
        self.assertFalse(output.accepted[0,10:,0].any())

    def test_accumulated_closure_detects_slow_return(self):
        x=torch.zeros((1,64,1))
        x[:,8:40]=2.
        for step in range(8):
            x[:,40+step]=2.*(1.-(step+1)/8.)
        evidence=self.track(x)
        returned=torch.where(evidence.plan.start[0,40:52,0]>=0)[0]
        self.assertGreater(len(returned),0)
        self.assertTrue((evidence.plan.start[0,returned[0]+40,0]<40).all())


if __name__=='__main__':
    unittest.main()
