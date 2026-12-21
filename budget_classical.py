"""Equal-access boosted trees, logistic regression, and activity-only controls."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from external_flow_validation import assess,save
from run_budget_vae import ROOT,summaries,sampled,context_static,context_input,gpu
from run_shift import Rank
from dlvae_icml.calibration import ConformalCalibrator

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--external',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    cfg=json.loads((ROOT/'configs/external_budget.json').read_text())
    assert json.loads((args.out/'protocol.json').read_text())['config']==cfg
    torch.set_num_threads(2)
    dates=cfg['train_days']+[cfg['cal_day'],cfg['development_hoic']]+cfg['development_checks']
    panels={k:dict(np.load(args.out/'source'/(k+'.npz'))) for k in dates}
    panels.update({k:dict(np.load(args.external/(k+'.npz'))) for k in cfg['targets'] if (args.external/(k+'.npz')).exists()})
    z=dict(np.load(args.out/'normalization_budget.npz'))
    rank=Rank(False,gpu(z['flow_rank_anchor'])[None])
    c={}
    for k,d in panels.items():
        w,ix,_=summaries(d,cfg['period_seconds'],cfg['window'])
        static=context_static(context_input(w,z['context_center'],z['context_scale'])[0][:,:,:4].cpu().numpy())
        c[k]=(ix,static)
    def encode(k,ix,context=True):
        p=panels[k]
        m,ctx=c[k]
        values=np.concatenate([rank(gpu(p['x'][part,None]))[:,0].cpu().numpy() for part in np.array_split(ix,max(1,len(ix)//8192))])
        return np.column_stack((values,ctx[m[ix]])) if context else values
    rng=np.random.default_rng(917)
    q={k:sampled(panels[k],rng,cfg['per_day_class_cap']) for k in cfg['train_days']}
    x=np.concatenate([encode(k,q[k]) for k in q])
    y=np.concatenate([~panels[k]['benign'][q[k]] for k in q])
    models={
        'boosted_flow_context':HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=31,learning_rate=.1,
            l2_regularization=1.,random_state=11,early_stopping=False),
        'logistic_flow_context':LogisticRegression(max_iter=500,random_state=11)
    }
    for model in models.values():model.fit(x,y)
    days=[cfg['development_hoic']]+cfg['development_checks']+[t for t in cfg['targets'] if t in panels]
    out=[]
    cal_day=cfg['cal_day']
    i,w=c[cal_day]
    cc=np.flatnonzero((i>=len(w)//2)&panels[cal_day]['benign'])
    c_features=encode(cal_day,cc)
    for k in days:
        d=panels[k]
        future=~d.get('earlier',np.zeros(len(d['x']),bool))
        positive=(np.char.find(d['label'],'HOIC')>=0) if k==cfg['development_hoic'] else d['ddos'] if k in cfg['targets'] else ~d['benign']
        held=np.flatnonzero(future&(d['benign']|positive))
        if k in cfg['targets']:
            unit=cfg['period_seconds']*1000000
            closed=(d['time']//unit+1)*unit<=d['cut']
        else:
            closed=np.ones(len(future),bool)
        prior=np.flatnonzero(~future&d['benign']&closed)
        h=encode(k,held)
        l=encode(k,prior) if len(prior) else None
        for name in [*models,'current_rate']:
            model=models.get(name)
            fun=(lambda t: t[:,32]) if model is None else model.decision_function
            score=fun(h)
            c_source=fun(c_features)
            policies={'source_only':c_source}
            if l is not None:policies['target_past']=fun(l)
            for policy,t in policies.items():
                cc0=ConformalCalibrator(cfg['alpha']).fit(t)
                pred=cc0.predict(score)==1
                g=np.column_stack((d['capture'][held],d['bin'][held]//30))
                out.append(dict(dataset=k,method=name,policy=policy,**assess(score,positive[held],pred,g)))
            np.savez_compressed(args.out/f'{k}_{name}.npz',row=held,score=score)
        print(k,'controls completed',flush=True)
    save(args.out/'classical.json',out)
if __name__=='__main__':
    with threadpool_limits(limits=2):
        main()

