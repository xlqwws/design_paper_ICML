"""Reapply the sealed protocol evidence to the unchanged DL-VAE decisions."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_protocol_evidence import paired_interval
from external_flow_validation import save, sha
from prepare_anchor_prism import COLUMNS, compact
from prepare_protocol_evidence import FIELDS
from run_anchor_residual import exact, metrics
from run_distribution import load
from run_protocol_evidence import Scorer, above


def replay(a, seal, test):
    rows = []
    pairs = []
    for site, dataset in test['inputs'].items():
        path = a.data/(site+'.npz')
        assert sha(path) == dataset
        d = load(path)
        for scope in ('source','industrial') if site.startswith('iiot') else ('source',):
            z = load(a.out/f'{site}_{scope}.npz')
            ix = z['rows']
            base = z['alarm__previous_liquid']
            threshold = seal['scopes'][scope]['branch']
            alarms = {k:base|above(z[k],threshold[k]) for k in ('liquid','raw','point','gru')}
            assert all(np.all(p[base]) for p in alarms.values())
            np.savez_compressed(a.out/f'{site}_{scope}_incumbent.npz',rows=ix,
                                previous_liquid=base,**alarms)
            mix = d['mixed'][ix]
            y = d['attack'][ix]
            w = d['weight'][ix]
            c = d['capture'][ix]
            block = np.column_stack((c,d['time'][ix]//60000000))
            pairs.append(dict(site=site,scope=scope,
                **paired_interval(alarms['liquid'][mix],base[mix],y[mix],block[mix])))
            for group in [-1,*np.unique(c)]:
                use = mix if group==-1 else mix&(c==group)
                if not use.any() or np.unique(y[use]).size!=2:
                    continue
                for method,pred in alarms.items():
                    rows.append(dict(site=site,scope=scope,capture=int(group),method=method,
                        added_tp=int((pred&~base&y&use).sum()),added_fp=int((pred&~base&~y&use).sum()),
                        **metrics(y[use],pred[use],w[use],block[use])))
    save(a.out/'incumbent.json',rows)
    save(a.out/'incumbent_paired.json',pairs)
    print('Incumbent replay rows',len(rows),flush=True)


def benign_stress(a, seal):
    paths=sorted(a.benign_members.glob('Benign__Benign_train.pcap.flows.part*.csv.gz'))
    assert len(paths)==2
    cols=[*COLUMNS,*FIELDS]
    frames=[pd.read_csv(p,usecols=cols) for p in paths]
    full=pd.concat(frames,ignore_index=True).drop_duplicates('record_id')
    # Chain resets delimit windows even when the recording filename is the same.
    full['piece']=full['piece'].astype(str)+' chain '+full['chain_id'].astype(str)
    d,groups=compact(full,r'^(?:ddos|dos).*udp',True)
    assert d['benign'].all()
    fields=full[FIELDS].to_numpy('f')
    fields[:,2]/=np.maximum(full.pkts_fwd.to_numpy()+full.pkts_bwd.to_numpy(),1)
    assert ((fields>=0)&(fields<=1)).all()
    d['protocol']=fields
    ix=np.flatnonzero(fields.max(1)>0)
    save(a.out/'benign_stress_lock.json',dict(seal=sha(a.out/'seal.json'),files={p.name:sha(p) for p in paths},
        calendar_order_available=False,recordings=groups))
    p=Scorer(a)
    scores=p(d,ix) if len(ix) else {m:np.array([]) for m in ('liquid','gru','point','raw')}
    np.savez_compressed(a.out/'benign_stress.npz',rows=ix,**scores)
    rows=[]
    for scope,rule in seal['scopes'].items():
        for method,v in scores.items():
            alarms=above(v,rule['branch'][method])
            for group in [-1,*np.unique(d['capture'])]:
                n=len(fields) if group==-1 else int((d['capture']==group).sum())
                selected=np.ones(len(ix),dtype=bool) if group==-1 else d['capture'][ix]==group
                fp=int((alarms&selected).sum())
                rows.append(dict(scope=scope,group=int(group),method=method,n=n,fp=fp,far=fp/n,
                    exact_interval=exact(fp,n),nonzero=int(selected.sum())))
    save(a.out/'benign_stress.json',rows)
    print('Additional benign slices',len(fields),'protocol observed',len(ix),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--data',type=Path,default=Path('work/protocol_data'))
    parser.add_argument('--benign-members',type=Path,default=Path('work/anchor_iomt_members'))
    a=parser.parse_args()
    torch.set_num_threads(2)
    seal=json.loads((a.out/'seal.json').read_text())
    test=json.loads((a.out/'test_lock.json').read_text())
    assert sha(a.out/'seal.json')==test['seal']
    audit=json.loads((a.out/'audit.json').read_text())
    assert all(sha(a.out/k)==v for k,v in audit['artifacts'].items())
    replay(a,seal,test)
    benign_stress(a,seal)
    save(a.out/'supplement_audit.json',dict(protocol_audit=sha(a.out/'audit.json'),code=sha(Path(__file__)),
      artifacts={f.name:sha(f) for f in a.out.iterdir() if f.is_file() and f.name!='supplement_audit.json'}))


if __name__=='__main__':
    main()
