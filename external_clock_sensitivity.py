"""Clock-resolution and activity-only negative controls for the frozen screening rule."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from external_flow_validation import assess,save
from dlvae_icml.calibration import ConformalCalibrator

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evaluation',type=Path,required=True);p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--prior',type=Path,required=True)
    a=p.parse_args()
    m=json.loads((a.lock/'freeze.json').read_text())
    with np.load(a.lock/'normalization.npz') as n:
        med=n['median'];scale=n['scale']
    with np.load(a.prior) as old:
        flow=ConformalCalibrator(m['alpha']).fit(old['cal_flow_only']).threshold_
        activity=ConformalCalibrator(m['alpha']).fit(old['cal_burst_only']).threshold_
    rows=[]
    for k in ['portmap','insdn','udplag']:
        with np.load(a.evaluation/('prepared/'+k+'.npz')) as z:d=dict(z)
        with np.load(a.evaluation/(k+'_frozen_ledger.npz')) as z:
            s=z['score'];test=z['test']
        norm=(d['current']-med[1])/scale[1]
        flow_logit=s-norm
        u,idx,n=np.unique(np.column_stack((d['capture'],d['time']//60000000)),axis=0,
                         return_counts=True,return_inverse=True)
        rate=(np.log1p(n[idx]/6)-med[1])/scale[1]
        candidates={'one_minute_rate':(flow_logit+rate,m['threshold']),
                    'flow_only':(flow_logit,flow),'activity_only':(norm,activity)}
        for name,(values,t) in candidates.items():
            met=assess(values[test],d['ddos'][test],values[test]>t,np.column_stack((d['capture'][test],d['bin'][test]//30)))
            rows.append(dict(dataset=k,method=name,threshold=float(t),**met))
    save(a.evaluation/'clock_sensitivity.json',rows)
if __name__=='__main__':main()

