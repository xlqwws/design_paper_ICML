"""Replay local residual decisions and verify fallback and bounded corrections."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dlvae_icml.local_residual import LocalResidual
from external_flow_validation import save,sha
from run_distribution import load,nullable,prepare_fit
from run_anchor_residual import ROOT,exact


def mechanism(c):
    m=LocalResidual(c['scales_seconds'],'liquid',c['cap'],c['width'])
    m.head[-1].bias.data.fill_(3.)
    x=torch.zeros(4,14)
    h=torch.zeros(4,4,4,29)
    mask=torch.ones(4,4,4,dtype=torch.bool)
    q=torch.ones(4)
    a=torch.tensor([-1.,0.,.2,1.])
    delta,_=m(x,h,mask,q,a,0.)
    assert delta[0].item()==delta[-1].item()==0.
    assert (delta.abs()<=c['cap']).all()
    zero,_=m(x,h,torch.zeros_like(mask),q,a,0.)
    assert torch.count_nonzero(zero)==0
    m.head[-1].bias.data.fill_(-3.)
    negative,_=m(x,h,mask,q,a,0.)
    torch.testing.assert_close(negative,-delta)
    return dict(outside_band_zero=True,no_history_zero=True,symmetric_bounded=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    c=json.loads((ROOT/'configs/local_residual.json').read_text())
    sealed=json.loads((a.out/'seal.json').read_text())
    fit=json.loads((a.out/'fit.json').read_text())
    assert all(sha(ROOT/k)==v for k,v in fit['code'].items())
    assert all(sha(a.out/k)==v for k,v in fit['artifacts'].items())
    assert sha(a.out/'fit.json')==sealed['model']
    assert sha(a.out/'calibration.npz')==sealed['calibration']
    n=0
    with np.load(a.out/'calibration.npz') as cal:
        for scope,r in sealed['scopes'].items():
            assert all(sha(Path(k))==v for k,v in r['paths'].items())
            groups=sorted(set(k.split('__')[1] for k in cal.files if k.startswith(scope+'__')))
            batches=[{k.split('__')[2]:cal[k] for k in cal.files if k.startswith(scope+'__'+i+'__')} for i in groups]
            limits,_=prepare_fit(None,batches,c['alpha'])
            for scheme,m in limits.items():
                for key,t in m.items():
                    assert nullable(t)==r['limits'][scheme][key]
                    n+=1
    tests=json.loads((a.out/'test_lock.json').read_text())
    assert sha(a.out/'seal.json')==tests['seal']
    rows=json.loads((a.out/'results.json').read_text())
    decisions=0
    for site,path in tests['inputs'].items():
        # inputs map hashes. File paths are resolved from the training manifest and known role paths.
        spec=fit['spec']
        mapping=dict(spec['tests'],iiot_udp='work/anchor_strict_data/iiot_udp_mixed.npz',
                     iiot_fragment='work/anchor_fragment_ready/iiot_fragment_mixed.npz')
        assert sha(Path(mapping[site]))==path
        d=load(Path(mapping[site]))
        scopes=['source','industrial'] if site.startswith('iiot') else ['source']
        for scope in scopes:
            ledger=load(a.out/f'{site}_{scope}.npz')
            ix=ledger['rows']
            base=ledger['knn']
            center=sealed['scopes'][scope]['center']
            for model in ('liquid','gru','bce','no_bilateral','no_band'):
                enabled=sealed['enabled'][model]
                accepts=ledger['diagnostic__'+model+'_accept']
                expected=base+np.where(accepts,ledger['diagnostic__'+model].mean(0),0) if enabled else base
                np.testing.assert_array_equal(expected,ledger[model])
                assert np.max(np.abs(ledger[model]-base))<=c['cap']+1e-5
                if model!='no_band':
                    outside=np.abs(base-center)>=c['width']
                    np.testing.assert_array_equal(ledger[model][outside],base[outside])
            y=d['attack'][ix]
            cap=d['capture'][ix]
            mix=d.get('mixed',np.ones(len(d['attack']),bool))[ix]
            for r in rows:
                if r['site']!=site or r['scope']!=scope:
                    continue
                take=mix if r['capture']==-1 else mix&(cap==r['capture'])
                alarms=ledger[r['method']][take]>(r['threshold'] if r['threshold'] is not None else np.inf)
                truth=y[take]
                assert (int((alarms&truth).sum()),int((alarms&~truth).sum()))==(r['tp'],r['fp'])
                assert exact(r['fp'],r['negative'])==r['far_exact']
                assert exact(r['tp'],r['positive'])==r['recall_exact']
                decisions+=1
    assert decisions==len(rows)
    save(a.out/'audit.json',dict(thresholds=n,decisions=decisions,mechanism=mechanism(c),
         artifacts={p.name:sha(p) for p in a.out.iterdir() if p.is_file() and p.name!='audit.json'}))
    print(n,'thresholds',decisions,'result rows verified',flush=True)


if __name__=='__main__':
    main()
