"""Audit paired decisions, natural normal fragments and prior false alarms."""
import argparse
import json
from pathlib import Path

import numpy as np

from audit_protocol_evidence import paired_interval
from external_flow_validation import save,sha
from run_anchor_residual import exact
from run_distribution import load,nullable,prepare_fit
from run_fragment_experts import CONFIG,ROOT,decisions,score_rows


def read(p):
    return json.loads(p.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path('work/fragment_expert_data'))
    a=parser.parse_args()
    fit=read(a.out/'fit.json')
    seal=read(a.out/'seal.json')
    test=read(a.out/'test_lock.json')
    assert sha(a.out/'seal.json')==test['seal']
    assert sha(a.out/'fit.json')==seal['fit']
    assert all(sha(ROOT/k)==v for k,v in fit['code'].items())
    assert all(sha(a.out/k)==v for k,v in fit['artifacts'].items())
    cal=load(a.out/'calibration.npz')
    for scope,policy in seal['policies'].items():
        assert all(sha(Path(k))==v for k,v in policy['inputs'].items())
        groups=[{k.split('__')[2]:v for k,v in cal.items() if k.startswith(f'{scope}__{i}__')}
                for i in range(len(policy['inputs']))]
        cut,_=prepare_fit(None,groups,CONFIG['alpha'])
        for k,v in cut['worst_batch'].items():
            if scope=='industrial' and k=='anchor':
                continue
            v=max(0.,v) if k.endswith('_fragment') or k=='fragment_knn' else v
            assert nullable(v)==policy['thresholds'][k]
    reported=read(a.out/'results.json')
    count=0
    paired=[]
    supplement=[]
    natural=[]
    fpr_sources=[]
    rule_results=[]
    for site,h in test['inputs'].items():
        src=a.data/(site+'.npz')
        assert sha(src)==h
        d=load(src)
        z=load(a.out/(site+'.npz'))
        ix=z['rows']
        scope='consumer' if site=='new_consumer' else 'industrial'
        cuts=seal['policies'][scope]['thresholds']
        base=z['anchor']>(cuts['anchor'] if cuts['anchor'] is not None else np.inf)
        pred=decisions(z,cuts,base)
        if 'alarm__previous_dlv' in z:
            pred['previous_dlv']=z['alarm__previous_dlv']
        for k,v in pred.items():
            np.testing.assert_array_equal(v,z['alarm__'+k])
        y=d['attack'][ix]
        n=~y
        cap=d['capture'][ix]
        mix=d['mixed'][ix]
        fragment=z['observed']>0
        coord=np.column_stack((cap,d['time'][ix]//60000000))
        for r in reported:
            if r['site']!=site:
                continue
            mask={'all':np.ones(len(ix),bool),'mixed':mix,'fragment':fragment}[r['view']]
            if r['capture']>=0:
                mask=mask&(cap==r['capture'])
            p=pred[r['method']]
            assert r['tp']==int((p&y&mask).sum()) and r['fp']==int((p&n&mask).sum())
            assert r['positive']==int((mask&y).sum()) and r['negative']==int((mask&n).sum())
            count+=1
        if site=='new_normal_test':
            for k,p in pred.items():
                fp=int((p&n&fragment).sum())
                normal_frag=int((n&fragment).sum())
                natural.append(dict(method=k,normal_frag=normal_frag,fp=fp,interval=exact(fp,normal_frag)))
        if site=='industrial_replay':
            for group in np.unique(cap):
                take=mix&n&(cap==group)
                old=pred['previous_dlv']&take
                if old.sum()/take.sum()>.01:
                    fpr_sources.append(dict(capture=int(group),normal=int(take.sum()),old_fp=int(old.sum()),
                       old_fp_with_frag=int((old&fragment).sum()),
                       old_fp_in_fragment_context=int((old&(z['regional']>=CONFIG['regional_fragment_share'])).sum()),
                       new_fp=int((pred['liquid']&take).sum())))
        supplement+=score_rows(d,ix,{'direct_fragment_only':fragment},site,scope)
        for method in ('direct','rule_gate','gru','fragment_knn'):
            paired.append(dict(site=site,reference=method,
                 **paired_interval(pred['liquid'][mix],pred[method][mix],y[mix],coord[mix])))
        for rule in np.unique(d['label_rule'][ix][y]):
            use=y&(d['label_rule'][ix]==rule)
            rule_results.append(dict(site=site,rule=int(rule),n=int(use.sum()),
                  tp={k:int((p&use).sum()) for k,p in pred.items()}))
    assert count==len(reported)
    save(a.out/'paired.json',paired)
    save(a.out/'direct_only.json',supplement)
    save(a.out/'normal_fragments.json',natural)
    save(a.out/'false_alarm_sources.json',fpr_sources)
    save(a.out/'label_rule_sensitivity.json',rule_results)
    save(a.out/'audit.json',dict(rows=count,artifacts={f.name:sha(f) for f in a.out.iterdir()
         if f.is_file() and f.name!='audit.json'}))
    print('Verified',count,'frozen outcome rows',flush=True)


if __name__=='__main__':
    main()
