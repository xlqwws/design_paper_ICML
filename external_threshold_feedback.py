"""Exploratory delayed review, with score weights frozen and labels delayed by construction."""
from pathlib import Path
import argparse
import json
import numpy as np
from external_flow_validation import assess,save
from dlvae_icml.calibration import ConformalCalibrator

def replay(times,benign,scores,target_scores,ref,alpha,delay,lookback):
    updates=np.unique(target_scores//60000000)
    threshold=np.full(len(target_scores),np.inf)
    # Future evaluation flows may be present as features, but their labels are
    # eligible only when their end plus the review delay precedes this update.
    for u in updates:
        to=u*60000000-delay*60000000
        available=(times<to)&(times>=to-lookback*60000000)&benign
        v=scores[available]
        if len(v)<199:v=ref
        if len(v):threshold[target_scores//60000000==u]=ConformalCalibrator(alpha).fit(v).threshold_
    return threshold

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--external',type=Path,required=True);p.add_argument('--lock',type=Path,required=True)
    a=p.parse_args();f=json.loads((a.lock/'freeze.json').read_text())
    out=[]
    for name in ('portmap','insdn','udplag'):
        with np.load(a.external/('prepared/'+name+'.npz')) as z:d=dict(z)
        with np.load(a.external/(name+'_frozen_ledger.npz')) as z:
            test=z['test'];s=z['score']
        ref=s[d['earlier']&d['benign']]
        for delay in (5,15):
            t=replay(d['time'],d['benign'],s,d['time'][test],ref,f['alpha'],delay,15)
            pred=s[test]>t
            m=assess(s[test],d['ddos'][test],pred,np.column_stack((d['capture'][test],d['bin'][test]//30)))
            out.append(dict(dataset=name,delay_minutes=delay,lookback_minutes=15,finite_threshold=int(np.isfinite(t).sum()),**m))
    save(a.external/'feedback.json',out)
if __name__=='__main__':main()

