"""Measure policy sensitivity when neighborhood evidence is removed from the same flow."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from external_flow_validation import save,sha
from run_distribution import load
from run_fragment_experts import Scorer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('work/fragment_expert_data'))
    p.add_argument('--anchor',type=Path,default=Path('work/anchor_strict_run'))
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    name='new_normal_test'
    d=load(a.data/(name+'.npz'))
    ix=np.flatnonzero(d['benign']&(d['protocol'][:,0]>0))
    test=json.loads((a.out/'test_lock.json').read_text())
    assert sha(a.data/(name+'.npz'))==test['inputs'][name]
    scorer=Scorer(a)
    original=scorer(d,ix)
    change=dict(d,protocol=d['protocol'].copy())
    # Keep the flow's own observation and sizes. Remove published neighborhood
    # fragment rates and neighborhood source counts for the entire capture.
    change['protocol'][:,3:6]=0
    counter=scorer(change,ix)
    z=load(a.out/(name+'.npz'))
    positions=np.searchsorted(z['rows'],ix)
    cutoff=json.loads((a.out/'seal.json').read_text())['policies']['industrial']['thresholds']['liquid_fragment']
    rows=[]
    for i,j in enumerate(ix):
        assert abs(float(original['liquid_fragment'][i]-z['liquid_fragment'][positions[i]]))<1e-4
        rows.append(dict(capture=int(d['capture'][j]),frag_share=float(d['protocol'][j,0]),
            local_context=float(d['protocol'][j,3]),global_context=float(d['protocol'][j,4]),
            original=float(original['liquid_fragment'][i]),context_zeroed=float(counter['liquid_fragment'][i]),
            original_alert=bool(original['liquid_fragment'][i]>cutoff),
            counterfactual_alert=bool(counter['liquid_fragment'][i]>cutoff)))
    save(a.out/'context_probe.json',dict(seal=test['seal'],method='zeroed context probe after evaluation',rows=rows))
    print(rows,flush=True)


if __name__=='__main__':
    main()
