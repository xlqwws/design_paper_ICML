"""Audit prior frozen decisions with labels used only as evaluation metadata."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dlvae_icml.joint_rollback import observe_reversals
from prepare_real_rollback import make_target
from run_reversible_liquid import file_hash


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    reports={}
    stats=json.loads((args.prior/'summary/statistics.json').read_text())
    for site in ('sandy','H1160116','H1160119'):
        herbert=site.startswith('H')
        root=args.prior/'frozen'/('herbert/'+site if herbert else site)
        fit=args.prior/'weights'/('herbert' if herbert else site)
        model=json.loads((root/'seal.json').read_text())
        ledger=json.loads((root/'test_ledger.json').read_text())
        assert file_hash(root/'seal.json')==ledger['seal']
        cases,meta=make_target(args.prior/'data',fit,site)
        assert meta['events']==ledger['source']['events']
        rows={}
        for case,event in meta['events'].items():
            seq,age,d=cases[case]
            x=seq.to('cuda')
            plan=observe_reversals(x.obs,x.visible,x.gap,x.obs.new_tensor(model['scale']),
                                   model['min_jump'],model['max_history'])
            age=age[0].numpy(); starts=plan.start[0].cpu().numpy()
            affected=np.flatnonzero(x.shift[0].any(0).cpu().numpy()).tolist()
            edits=[]
            first_scored=min(np.where(x.shift[0].any(-1).cpu().numpy())[0])
            for t,c in zip(*np.where(starts>=0)):
                start=starts[t,c]
                label_overlap=max(0,min(int(d[0]),int(age[t]))-max(0,int(age[start]))) if c in affected else 0
                edits.append(dict(channel=int(c),start_age=int(age[start]),release_age=int(age[t]),
                                  on_affected_channel=bool(c in affected),label_overlap=int(label_overlap),
                                  before_score=bool(t<first_scored)))
            vals=seq.obs[0].numpy(); valid=seq.visible[0].numpy()
            observations={}
            for c in affected:
                pre=vals[(age<0)&valid[:,c],c]
                late=vals[(age>=max(0,int(d[0])-8))&(age<int(d[0]))&valid[:,c],c]
                after=vals[(age>=int(d[0]))&valid[:,c],c][:5]
                observations[c]={k:float(np.median(a)) if len(a) else None
                                 for k,a in [('pre',pre),('late_fault',late),('post',after)]}
            scores={r['method']:r['rmse'] for r in stats['rows'] if
                    r['domain']==site and r['host']=='transformer' and r['case']==case and r['endpoint']=='recovery5'}
            rows[case]={'event':event,'edits':edits,'observations':observations,'rmse':scores,
                        'early_affected_revision':any(z['before_score'] and z['label_overlap']>=3 for z in edits)}
        reports[site]=rows
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(reports,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
