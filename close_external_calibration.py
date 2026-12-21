"""Apply a causal availability check to optimized 60-second calibration contexts."""
import argparse
from pathlib import Path
import json
import numpy as np
from external_flow_validation import assess,save
from dlvae_icml.calibration import ConformalCalibrator

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    finished=a.out/'closed_cutoff.json'
    if finished.exists():return
    protocol=json.loads((a.out/'protocol.json').read_text())['config']
    unit=protocol['period_seconds']*1000000
    rows=json.loads((a.out/'budget_results.json').read_text())
    history={}
    exclusions={}
    for tag in protocol['targets']:
        with np.load(a.external/(tag+'.npz')) as z:
            when=z['time'];benign=z['earlier']&z['benign'];label=z['ddos'];block=np.column_stack((z['capture'],z['bin']//30))
            safe=(when[benign]//unit+1)*unit<=z['cut']
        history[tag]=(safe,label,block)
        exclusions[tag]=int((~safe).sum())
    for i,r in enumerate(rows):
        tag=r['dataset']
        if r['policy']!='target_past' or not exclusions.get(tag,0):continue
        safe,label,blocks=history[tag]
        path=a.out/f"{tag}_{r['method']}_{r['seed']}.npz"
        with np.load(path) as z: d=dict(z)
        assert len(d['cal'])==len(safe)
        c=ConformalCalibrator(protocol['alpha']).fit(d['cal'][safe])
        ix=d['row']
        pred=c.predict(d['score'])==1
        rows[i]=dict(dataset=tag,method=r['method'],seed=r['seed'],policy=r['policy'],
            threshold=float(c.threshold_) if np.isfinite(c.threshold_) else None,n_cal=int(safe.sum()),
            **assess(d['score'],label[ix],pred,blocks[ix]))
        d['target_past']=pred
        np.savez_compressed(path,**d)
    save(a.out/'budget_results.json',rows)
    save(finished,dict(excluded_calibration_flows=exclusions,rule='a calibration context must be finalized no later than cutoff',
                      rest='source-trained weights, individual scores, target test rows, and source thresholds unchanged'))
if __name__=='__main__':main()

