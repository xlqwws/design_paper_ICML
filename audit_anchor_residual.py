"""Replay every recorded flow decision and audit residual limits."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from dlvae_icml.anchor_residual import AnchoredResidualVAE,normal_tail_promotion
from external_flow_validation import save,sha
from run_distribution import load,nullable,prepare_fit
from run_anchor_residual import ROOT,exact


def fixtures(cfg):
    torch.manual_seed(5)
    m=AnchoredResidualVAE(cfg['scales_seconds'],'liquid',cfg['cap'])
    x=torch.randn(8,14)
    history=torch.randn(8,4,4,29)
    mask=torch.zeros(8,4,4,dtype=torch.bool)
    q=torch.ones(8)
    z=torch.randn(8)
    torch.testing.assert_close(m.score(x,history,mask,q,z),z)
    a=torch.tensor([[0.,1.,2.],[0.,1.,2.]])
    b=a.clone()
    b[1,2]+=.4
    assert torch.allclose(normal_tail_promotion(b,a,.01),torch.tensor(.16))
    assert normal_tail_promotion(a-.4,a,.01).item()==0.
    return dict(no_history= True,worst_capture_tail=True)


def check_cuts(folder,seal,cfg):
    archive=load(folder/'calibration_ledgers.npz')
    n=0
    for scope,items in seal['batches'].items():
        data=[{k.split('__')[2]:v for k,v in archive.items() if k.startswith(f'{scope}__{g}__')}
              for g in items]
        cut,_=prepare_fit(None,data,cfg['alpha'])
        for scheme,values in cut.items():
            for model,t in values.items():
                assert nullable(t)==seal['limits'][scope][scheme][model]
                n+=1
    return n


def one(folder,data_files,industrial=False):
    results=json.loads((folder/'results.json').read_text())
    capped={}
    n=0
    for site,path in data_files.items():
        pack=load(Path(path))
        scores=load(folder/('site_scores.npz' if industrial else f'{site}_scores.npz'))
        ix=scores['rows']
        y=pack['attack'][ix]
        cap=pack['capture'][ix]
        mixed=pack.get('mixed',np.ones(len(pack['time']),bool))[ix]
        for method in ('liquid','gru','bce','unconstrained','no_vae'):
            residual=(scores[method].mean(0)-scores['knn'].mean(0))[mixed]
            capped[f'{site}__{method}']=dict(q=np.quantile(residual,[0,.1,.5,.9,1]).tolist(),
                                           saturated=float((np.abs(residual)>=1.24).mean()))
        for r in results:
            if r['site']!=site:
                continue
            take=mixed if r['capture']==-1 else mixed&(cap==r['capture'])
            c=r['cutoff'] if r['cutoff'] is not None else np.inf
            pred=scores[r['method']].mean(0)[take]>c
            label=y[take]
            assert int((pred&label).sum())==r['tp']
            assert int((pred&~label).sum())==r['fp']
            assert int(label.sum())==r['positive'] and int((~label).sum())==r['negative']
            assert exact(r['fp'],r['negative'])==r['far_exact']
            assert exact(r['tp'],r['positive'])==r['recall_exact']
            n+=1
    assert n==len(results)
    return n,capped


def main():
    p=argparse.ArgumentParser()
    for k in ('legacy','strict','industry','legacy_manifest','strict_manifest','target','out'):
        p.add_argument('--'+k.replace('_','-'),type=Path,required=True)
    p.add_argument('--legacy-iomt',type=Path,required=True)
    p.add_argument('--fragment',type=Path)
    p.add_argument('--fragment-input',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/anchor_residual.json').read_text())
    tests=fixtures(cfg)
    n=0
    verdicts={}
    for name,path,m in [('legacy',a.legacy,a.legacy_manifest),('strict',a.strict,a.strict_manifest)]:
        manifest=json.loads(m.read_text())
        seal=json.loads((path/'sealed.json').read_text())
        assert sha(path/'fit.json')==seal['model']
        assert sha(path/'calibration_ledgers.npz')==seal['scores']
        assert all(sha(Path(k))==v for k,v in seal['calibration_hashes'].items())
        n+=check_cuts(path,seal,cfg)
        data=dict(manifest['tests'])
        if name=='legacy':
            data['iomt_all']=a.legacy_iomt
        rows,saturation=one(path,data)
        verdicts[name]=dict(decisions=rows,residuals=saturation)
    site=json.loads((a.industry/'frozen_site.json').read_text())
    assert sha(a.strict/'sealed.json')==site['source']
    assert sha(a.target)==site['target']
    assert all(sha(Path(p))==v for p,v in site['calibration'].items())
    if site['calibration']:
        led=load(a.industry/'target_calibration_scores.npz')
        pieces=[{k.split('__')[1]:v for k,v in led.items() if k.startswith(Path(q).stem+'__')} for q in site['calibration']]
        limits,_=prepare_fit(None,pieces,cfg['alpha'])
        for policy,scope in limits.items():
            for k,v in scope.items():
                assert nullable(v)==site['policies']['target_normal'][policy][k]
                n+=1
    rows,saturation=one(a.industry,{'iiot_industrial':a.target},True)
    verdicts['industrial']=dict(decisions=rows,residuals=saturation)
    if a.fragment:
        extra=json.loads((a.fragment/'frozen_site.json').read_text())
        assert extra['target']==sha(a.fragment_input)
        assert extra['policies']==site['policies'] and extra['source']==site['source']
        rows,saturation=one(a.fragment,{'iiot_fragment':a.fragment_input},True)
        verdicts['fragment']=dict(decisions=rows,residuals=saturation)
    save(a.out/'audit.json',dict(checks=tests,thresholds=n,results=verdicts,
        ledgers={str(f):sha(f) for root in (a.legacy,a.strict,a.industry,a.fragment) if root for f in root.glob('*.npz')}))
    print(n,'thresholds and',sum(d['decisions'] for d in verdicts.values()),'decision rows checked',flush=True)


if __name__=='__main__':
    main()
