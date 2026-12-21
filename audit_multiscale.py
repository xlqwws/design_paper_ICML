"""Audit clock causality, duplication invariance, and held-out alert ledgers."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from dlvae_icml.multiscale_vae import MultiScaleVAE
from dlvae_icml.calibration import ConformalCalibrator
from external_flow_validation import save,sha
from run_multiscale import ROOT,grouped_context,verify

def check(cfg):
    rng=np.random.default_rng(86)
    x=rng.normal(size=(80,6)).astype('f')
    time=np.sort(rng.integers(0,200000000,size=80))
    rec=np.zeros(len(x),dtype=int)
    original=dict(time=time,capture=rec,x=x)
    ix=np.arange(0,len(x),3)
    width=cfg['scales_seconds']
    w,valid=grouped_context(original,ix,4,width,10)
    rep={k:np.repeat(v,3,axis=0) for k,v in original.items()}
    repeated,ded=grouped_context(rep,3*ix,4,width,10)
    np.testing.assert_array_equal(valid,ded)
    np.testing.assert_allclose(w[...,:-1],repeated[...,:-1],atol=2e-6)
    assert np.any(w[...,-1]!=repeated[...,-1])
    future=dict(original,x=original['x'].copy())
    future['x'][ix[-1]+1:]+=100
    late,late_m=grouped_context(future,ix,4,width,10)
    np.testing.assert_array_equal(w,late)
    np.testing.assert_array_equal(valid,late_m)
    m=MultiScaleVAE(6,13,width,'liquid')
    p=torch.tensor(x[ix])
    context=torch.tensor(w)
    mask=torch.tensor(valid)
    resolution=torch.full((len(ix),),10.)
    added=context.clone()
    ineligible=torch.tensor(width)<40
    added[:,ineligible]+=1000.
    assert torch.equal(m(p,context,mask,resolution),m(p,added,mask,resolution))
    return {'duplicate_volume_invariance':True,'no_future_complete_bins':True,'fine_scale_masking':True,
            'test_duplicate_ratio':3,'time_scales':width}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True);p.add_argument('--gicap',type=Path,required=True);p.add_argument('--udp',type=Path,required=True)
    a=p.parse_args();cfg=json.loads((ROOT/'configs/multiscale.json').read_text())
    verify(a.out,cfg)
    specific=check(cfg)
    audit=json.loads((a.gicap/'capture_audit.json').read_text())
    pre={d['capture_identity'] for d in audit['commission']}
    post={d['capture_identity'] for d in audit['holdout']}
    assert pre.isdisjoint(post)
    with np.load(a.gicap/'gicap_commission.npz') as c,np.load(a.gicap/'gicap_holdout.npz') as h:
        assert c['time'].max()<h['time'].min() and c['benign'].all()
    rows=json.loads((a.out/'results.json').read_text())
    checks=0
    for r in rows:
        f=a.out/(r['site']+'_'+r['clock']+'_ledger.npz')
        key=r['scope']+'__'+r['method']
        with np.load(f) as z:
            s=z[key+'_test'].mean(0)
            c=z[key+'_cal'].mean(0)
            cutoff=ConformalCalibrator(cfg['alpha']).fit(c)
            assert cutoff.threshold_==r['threshold'] or (np.isinf(cutoff.threshold_) and r['threshold'] is None)
            assert (cutoff.predict(s)==(cutoff.p_values(s)<=cfg['alpha'])).all()
            checks+=1
    save(a.out/'audit.json',dict(**specific,score_checks=checks,
         mixed_minutes=sum(d['simultaneous_minute_bins'] for d in audit['holdout']),
         captures=len(post),freeze_sha256=sha(a.out/'freeze.json'),
         file_sha256={p.name:sha(p) for p in a.out.glob('*') if p.is_file() and p.name!='audit.json'},
         gicap_sha256={p.name:sha(p) for p in a.gicap.glob('*.npz')},udp_sha256=sha(a.udp)))
    print('Verified',checks,'threshold and score ledgers',flush=True)
if __name__=='__main__':main()

