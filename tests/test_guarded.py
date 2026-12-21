"""Standalone checks usable without pytest in the existing GPU environment."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dlvae_icml.calibration import ConformalCalibrator
from dlvae_icml.guarded import GuardedDLVAE,Liquid,nll
from dlvae_icml.statistics import paired_sign_flip_test

def test_small_n_and_ties():
    for n in [2,50,98,99,100,199,301]:
        for a in [.01,.05,.1,.25]:
            cal=ConformalCalibrator(a).fit(np.arange(n)//3)
            x=np.arange(-1,n+1)*.5
            assert np.array_equal(cal.predict(x),cal.p_values(x)<=a)
            if 1/(n+1)>a:assert np.isinf(cal.threshold_)
    assert paired_sign_flip_test([1,1,1],[0,0,0])['p_value_two_sided']==.25

def test_state_and_likelihood():
    torch.manual_seed(11)
    cell=Liquid(8)
    x=torch.randn(32,5,8)
    dt=torch.ones(32,5,1)
    dt[:,2]=0.
    s=cell(x,dt)
    assert (s[:,2]==s[:,1]).all() and s.abs().max()<=1
    y,loc,raw=torch.randn(3,10,4)
    t=torch.distributions.StudentT(4.,loc,.03+torch.nn.functional.softplus(raw))
    assert torch.allclose(-t.log_prob(y),nll(y,loc,raw),atol=1e-5)

def test_bounded_history_and_posterior_isolation():
    torch.manual_seed(7)
    x=torch.randn(80,8,10)
    x[:,:,5:]=1
    net=GuardedDLVAE(5,16,4,'liquid',.25).eval()
    a=net(x)
    x2=x.clone();x2[:,:-1,:5]*=100
    b=net(x2)
    assert (a['null']==b['null']).all()
    assert (a['liquid']-b['liquid']).abs().max()<=.50001
    assert (a['liquid']-a['null']).abs().max()<=.25001
    x2=x.clone();x2[:,-1,:5]+=100
    assert torch.equal(net.context(x),net.context(x2))
    net(x,True).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with torch.no_grad():
        for p in net.posterior.parameters():p.fill_(float('nan'))
    assert torch.equal(net(x)['liquid'],a['liquid'])

if __name__=='__main__':
    test_small_n_and_ties()
    test_state_and_likelihood()
    test_bounded_history_and_posterior_isolation()
    print('GUARDED_TESTS_OK')

