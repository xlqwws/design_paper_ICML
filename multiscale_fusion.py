"""Fixed supplemental fusion of context VAE and morphology-only neighbors."""
import argparse
from pathlib import Path
import json
import numpy as np
from run_multiscale import ROOT,from_previous,verify,report_scope
from dlvae_icml.calibration import ConformalCalibrator
from external_flow_validation import save,sha

def combine(cal,v):
    cut=int(.25*len(cal))
    r=cal[:cut]
    # Continuous excess scores do not tie at finite empirical-rank support.
    q=np.quantile(r,[.5,.9],axis=0)
    width=np.maximum(q[1]-q[0],.02)
    transform=lambda a:np.log1p(np.maximum(0,(a-q[0])/width)).mean(1)
    return transform(cal[cut:]),transform(v)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--udp',type=Path,required=True);p.add_argument('--gicap',type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads((ROOT/'configs/multiscale.json').read_text())
    stamp=a.out/'fusion_lock.json'
    if not stamp.exists():
        save(stamp,dict(script=sha(Path(__file__)),stage='supplementary frozen before test metrics',
                       split='first quarter of calibration rows by chronology for normalization, rest for threshold',
                       score='equal average of robust positive log excess for liquid VAE and rank kNN'))
        return
    assert json.loads(stamp.read_text())['script']==sha(Path(__file__))
    verify(a.out,cfg)
    rows=[]
    datasets={'udp_lag':from_previous(a.udp),'gicap':dict(np.load(a.gicap/'gicap_holdout.npz'))}
    for site,d in datasets.items():
        for clock in (('.001','1','10','60') if site=='gicap' else ('1','10','60')):
            print_clock='0.001' if clock=='.001' else clock
            with np.load(a.out/f'{site}_{print_clock}_ledger.npz') as z:
                ix=z['row']
                y=d['attack'][ix]
                n=d.get('mixed',np.ones(len(d['attack']),bool))[ix]
                for scope in ('source','commissioned'):
                    first=f'{scope}__liquid'
                    second=f'{scope}__knn_rank'
                    to=lambda suffix:np.column_stack((z[first+suffix].mean(0),z[second+suffix].mean(0)))
                    cal,score=combine(to('_cal'),to('_test'))
                    for alpha in (.005,.0025):
                        cc=ConformalCalibrator(alpha).fit(cal)
                        for name,sel in [('all',np.ones(len(ix),bool)),('mixed',n)]:
                            row=report_scope(d,ix[sel],score[sel],y[sel],cc.threshold_,
                                dict(site=site,clock=print_clock,scope=scope,method='liquid_and_rank_knn',
                                     fold=name,alpha=alpha,n_cal=len(cal)))
                            if row:rows.append(row)
    save(a.out/'fusion_results.json',rows)
if __name__=='__main__':main()

