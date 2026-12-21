"""Audit the external ledgers and the bound of the learned contextual correction."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from external_flow_validation import assess,save,sha
from freeze_flow_screen import classifier
from run_budget_vae import summaries,ROOT
from dlvae_icml.budget_vae import BudgetFlowHead,low_fpr_objective
from dlvae_icml.calibration import ConformalCalibrator

def selfcheck():
    torch.manual_seed(13)
    net=BudgetFlowHead(32,10,'bounded',.75)
    x=torch.randn(35,32)
    c=torch.randn(35,10)*100
    g=net(x,c)
    h=net.anchor(net.encoder(x)).squeeze(-1)
    assert ((g-h).abs()<=.75001).all()
    assert ((net(x,-c)-g).abs()<=1.50001).all()
    y=torch.arange(len(x)).remainder(2).float()
    loss=low_fpr_objective(g,y,.05,.35)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    a=dict(capture=np.array([0,0,0,1,1]),time=np.array([0,60,120,60,120])*1000000,
           x=np.ones((5,16)),benign=np.ones(5,bool))
    v,idx,_=summaries(a,60,8)
    a['x'][[2,4]]*=100
    w,j,_=summaries(a,60,8)
    np.testing.assert_array_equal(v[idx[[0,1,3]]],w[j[[0,1,3]]])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--external',type=Path,required=True);ap.add_argument('--lock',type=Path,required=True)
    ap.add_argument('--optimized',type=Path,required=True)
    a=ap.parse_args()
    selfcheck()
    freeze=json.loads((a.lock/'freeze.json').read_text())
    assert all(sha(a.lock/k)==v for k,v in freeze['archive'].items())
    rows=json.loads((a.external/'frozen_results.json').read_text())
    extra=[]
    for r in rows:
        sz=np.load(a.external/('prepared/'+r['dataset']+'.npz'))
        le=np.load(a.external/(r['dataset']+'_frozen_ledger.npz'))
        valid=(~sz['earlier'])&(sz['ddos']|sz['benign'])
        assert np.array_equal(valid,le['test'])
        assert np.max(sz['time'][sz['earlier']])<np.min(sz['time'][~sz['earlier']])
        pred=le[r['policy']][valid]
        assert int(pred[sz['benign'][valid]].sum())==r['fp']
        assert int(pred[sz['ddos'][valid]].sum())==r['tp']
        if r['dataset']=='udplag':
            for family in ('UDP','Syn'):
                mask=(~sz['earlier'])&(sz['benign']|(sz['label']==family))
                met=assess(le['score'][mask],sz['label'][mask]==family,le[r['policy']][mask],
                    np.column_stack((sz['capture'][mask],sz['bin'][mask]//30)))
                extra.append(dict(family=family,policy=r['policy'],**met))
    save(a.external/'additional_family_checks.json',extra)
    result=json.loads((a.optimized/'budget_results.json').read_text())
    classical=json.loads((a.optimized/'classical.json').read_text())
    proto=json.loads((a.optimized/'protocol.json').read_text())
    assert proto['script']==sha(ROOT/'scripts/run_budget_vae.py')
    assert proto['architecture']==sha(ROOT/'src/dlvae_icml/budget_vae.py')
    for r in result:
        with np.load(a.optimized/f"{r['dataset']}_{r['method']}_{r['seed']}.npz") as z:
            pred=z[r['policy']]
            threshold=r['threshold'] if r['threshold'] is not None else np.inf
            assert np.array_equal(pred,z['score']>threshold)
            assert pred.sum()==r['fp']+r['tp']
    save(a.optimized/'budget_audit.json',dict(frozen_results=len(rows),trained_results=len(result),baselines=len(classical),
        contextual_bound_checked=True,causality_at_completed_bin_checked=True,
        frozen_manifest=sha(a.lock/'freeze.json'),trained_manifest=sha(a.optimized/'protocol.json'),
        weights={f.name:sha(f) for f in a.optimized.glob('*.pt')},
        external_files={f.name:sha(f) for f in (a.external/'prepared').glob('*.npz')}))
    print('Audit complete',len(result),len(classical),flush=True)
if __name__=='__main__':main()

