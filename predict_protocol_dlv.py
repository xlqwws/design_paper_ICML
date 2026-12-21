"""Score a prepared defensive flow table with both verified DL-VAE branches."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from external_flow_validation import sha
from run_distribution import load
from run_local_residual import Scorer as Incumbent
from run_multiscale import prepared
from run_protocol_evidence import ROOT, Scorer, above


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--table', type=Path, required=True)
    parser.add_argument('--protocol-run', type=Path, required=True)
    parser.add_argument('--local-run', type=Path, required=True)
    parser.add_argument('--scope', choices=('source','industrial'), required=True)
    parser.add_argument('--scores', type=Path, required=True)
    parser.add_argument('--verify-against', type=Path)
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    freeze=json.loads((a.protocol_run/'seal.json').read_text())
    old_path=a.local_run/'seal.json'
    assert sha(old_path)==freeze['parent']
    assert sha(a.protocol_run/'fit.json')==freeze['weights']
    old=json.loads(old_path.read_text())
    assert sha(a.local_run/'fit.json')==old['model']
    config=json.loads((ROOT/'configs/local_residual.json').read_text())
    training=json.loads((a.local_run/'fit.json').read_text())['spec']
    original=Incumbent(SimpleNamespace(out=a.local_run),training,config)
    extra=Scorer(SimpleNamespace(out=a.protocol_run))
    d=load(a.table)
    assert len(d['x']) and d['protocol'].shape==(len(d['x']),3)
    assert np.isfinite(d['protocol']).all() and ((d['protocol']>=0)&(d['protocol']<=1)).all()
    limit=freeze['scopes'][a.scope]
    center=old['scopes'][a.scope]['center']
    main_scores=[]
    evidence=[]
    for ix in np.array_split(np.arange(len(d['x'])),max(1,(len(d['x'])+34999)//35000)):
        v,_=original(prepared(d,ix,1.,config),center)
        main_scores.append(v['liquid'] if old['enabled']['liquid'] else v['knn'])
        evidence.append(extra(d,ix)['liquid'])
    baseline=np.concatenate(main_scores)
    protocol=np.concatenate(evidence)
    prior_alarm=above(baseline,limit['anchors']['liquid'])
    alarm=prior_alarm|above(protocol,limit['branch']['liquid'])
    if a.verify_against:
        ledger=load(a.verify_against)
        np.testing.assert_array_equal(alarm[ledger['rows']],ledger['liquid'])
        np.testing.assert_array_equal(prior_alarm[ledger['rows']],ledger['previous_liquid'])
    np.savez_compressed(a.scores,baseline=baseline,protocol=protocol,prior_alarm=prior_alarm,alarm=alarm)
    print(len(alarm),'scored rows',int((alarm&~prior_alarm).sum()),'additional alarms',flush=True)


if __name__=='__main__':
    main()
