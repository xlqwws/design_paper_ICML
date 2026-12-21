"""Evaluate preregistered native-clock models using untouched labels only after scoring."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_curve
from external_flow_validation import assess, save, sha
from compare_multiscale import paired
from fit_tail_stability import StabilityScorer
from run_distribution import load, nullable, prepare_fit
from run_multiscale import prepared
from run_tail_rank import ROOT, Scorer, verify


def confirm_calibration(folder, mapping, cfg, is_stable):
    name='calibration_scores.npz'
    assert sha(folder/name)==mapping['scores']
    raw=load(folder/name)
    threshold_count=0
    for sub in ([mapping] if is_stable else [mapping['source'],mapping['udp_early']]):
        values=[{k.split('__',1)[1]:v.mean(0) for k,v in raw.items() if k.startswith(group+'__')}
                for group in sub['groups']]
        cut,_=prepare_fit(None,values,cfg['cal_alpha'])
        for policy,limits in cut.items():
            for method,x in limits.items():
                assert nullable(x)==sub['limits'][policy][method]
                threshold_count+=1
    return threshold_count


def assess_external(score,y,weight,blocks,threshold):
    pred=score>threshold
    metrics=assess(score,y,pred,blocks)
    f,t,_=roc_curve(y,score,sample_weight=weight,drop_intermediate=False)
    metrics.update(weighted_far=float(weight[pred&~y].sum()/weight[~y].sum()),
                   weighted_recall=float(weight[pred&y].sum()/weight[y].sum()),
                   weighted_roc_at_fpr1=float(t[f<=.01].max()))
    return metrics


def main():
    p=argparse.ArgumentParser()
    for name in ('data','source','base','stable','external','out'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--aci',type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/tail_rank.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    base=argparse.Namespace(out=a.base,data=a.data,source=a.source)
    verify(base,cfg)
    original=Scorer(base,cfg)
    stable=StabilityScorer(a.base,a.stable,cfg)
    lock=json.loads((a.base/'thresholds.json').read_text())
    aug=json.loads((a.stable/'thresholds.json').read_text())
    assert sha(a.base/'weights.json')==lock['weights']
    assert sha(a.stable/'freeze.json')==aug['model'] and sha(a.base/'thresholds.json')==aug['source']
    audit_n=confirm_calibration(a.base,lock,cfg,False)+confirm_calibration(a.stable,aug,cfg,True)
    paths=[('iomt_prism',a.external),('udp_lag',a.data/'udp_lag.npz')]
    if a.aci:
        paths.append(('aci_seen',a.aci))
    audit_path=a.external.parent/'capture_audit.json'
    save(a.out/'lock.json',dict(base=sha(a.base/'thresholds.json'),stability=sha(a.stable/'thresholds.json'),
         script=sha(Path(__file__)),threshold_checks=audit_n,inputs={key:sha(file) for key,file in paths},
         external_audit=sha(audit_path)))
    results=[]
    comparisons=[]
    per_piece=[]
    for key,path in paths:
        d=load(path)
        mask=d['benign']|d['attack']
        if key=='udp_lag':
            mask &= ~d['earlier']
        ix=np.flatnonzero(mask)
        q=float(d.get('precision',np.array(1.)))
        parts=[]
        for start in range(0,len(ix),50000):
            pack=prepared(d,ix[start:start+50000],q,cfg)
            parts.append(dict(original(pack),**stable(pack)))
        scores={m:np.concatenate([s[m] for s in parts],axis=1) for m in parts[0]}
        np.savez_compressed(a.out/f'{key}_scores.npz',row=ix,**scores)
        y=d['attack'][ix]
        w=d.get('weight',np.ones(len(d['attack'])))[ix]
        b=np.column_stack((d['capture'][ix],d['time'][ix]//300000000))
        folds={'all':np.ones(len(ix),bool)}
        if 'mixed' in d:
            folds['mixed']=d['mixed'][ix]
        for policy,cut in lock['source']['limits'].items():
            limits=dict(cut,**aug['limits'][policy])
            for fold,sel in folds.items():
                pred={}
                for method,threshold in limits.items():
                    t=threshold if threshold is not None else np.inf
                    v=scores[method].mean(0)
                    r=assess_external(v[sel],y[sel],w[sel],b[sel],t)
                    results.append(dict(site=key,policy=policy,fold=fold,method=method,threshold=threshold,**r))
                    pred[method]=v[sel]>t
                    if key=='iomt_prism' and fold=='mixed' and policy=='worst_batch':
                        for group in np.unique(b[sel,0]):
                            use=sel&(b[:,0]==group)
                            yy=y[use]
                            alarms=v[use]>t
                            if yy.any() and (~yy).any():
                                per_piece.append(dict(piece=int(group),method=method,n=len(yy),
                                    benign=int((~yy).sum()),attack=int(yy.sum()),
                                    fp=int((alarms&~yy).sum()),tp=int((alarms&yy).sum())))
                if policy=='worst_batch':
                    for reference in ('tail_liquid','stable_tail_gru','stable_point_tail','tail_gru','bce','knn','count'):
                        diff=paired(y[sel],pred['stable_tail_liquid'],pred[reference],b[sel])
                        comparisons.append(dict(site=key,fold=fold,baseline=reference,**diff))
        print(key,len(ix),int(y.sum()),flush=True)
    save(a.out/'results.json',results)
    save(a.out/'paired.json',comparisons)
    save(a.out/'pieces.json',per_piece)


if __name__=='__main__':
    main()
