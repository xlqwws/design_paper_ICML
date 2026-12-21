"""Reconstruct frozen decisions and check the capture-balanced tail mechanics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dlvae_icml.tail_rank import risk
from external_flow_validation import save, sha
from run_distribution import load


def risk_check():
    negative=torch.tensor([[-3.,-1.,2.],[-4.,-2.,1.]],requires_grad=True)
    positive=torch.tensor([[.2,1.],[.5,1.2]],requires_grad=True)
    base=torch.autograd.grad(risk(negative,positive,.01,'bce'),negative,retain_graph=True)[0]
    tail=torch.autograd.grad(risk(negative,positive,.01,'group'),negative)[0]
    assert torch.allclose(tail[:,:2],base[:,:2])
    assert torch.all(tail[:,2]>base[:,2])
    return True


def main():
    p=argparse.ArgumentParser()
    for name in ('out','data','external','aci'):
        p.add_argument('--'+name,type=Path,required=name!='aci')
    a=p.parse_args()
    lock=json.loads((a.out/'lock.json').read_text())
    paths={'iomt_prism':a.external,'udp_lag':a.data/'udp_lag.npz'}
    if a.aci:
        paths['aci_seen']=a.aci
    assert all(sha(paths[k])==v for k,v in lock['inputs'].items())
    assert sha(a.external.parent/'capture_audit.json')==lock['external_audit']
    results=json.loads((a.out/'results.json').read_text())
    for site,path in paths.items():
        d=load(path)
        ledger=load(a.out/f'{site}_scores.npz')
        ix=ledger['row']
        for row in results:
            if row['site']!=site:
                continue
            take=ix[d['mixed'][ix]] if row['fold']=='mixed' else ix
            scores=ledger[row['method']].mean(0)
            if row['fold']=='mixed':
                scores=scores[d['mixed'][ix]]
            threshold=row['threshold'] if row['threshold'] is not None else np.inf
            alarm=scores>threshold
            y=d['attack'][take]
            assert int((alarm&y).sum())==row['tp'] and int((alarm&~y).sum())==row['fp']
            assert int(y.sum())==row['attacks'] and int((~y).sum())==row['benign']
    save(a.out/'audit.json',dict(decisions=len(results),tail_gradient_check=risk_check(),thresholds=lock['threshold_checks'],
        artifacts={f.name:sha(f) for f in a.out.iterdir() if f.is_file() and f.name!='audit.json'}))
    print('Verified',len(results),'result rows',flush=True)


if __name__=='__main__':
    main()
