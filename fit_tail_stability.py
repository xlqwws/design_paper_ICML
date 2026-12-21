"""Fit counterfactual consistency for packet-length conventions and IAT scale shift."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dlvae_icml.tail_rank import risk
from external_flow_validation import save, sha
from run_distribution import load, nullable, prepare_fit, sample
from run_multiscale import prepared, to_device
from run_tail_rank import ROOT, build_training, net, verify


FAMILIES=('tail_liquid','tail_gru','point_tail')


def shift(pack, scale, row):
    x,h,valid,q=pack
    dim=x.shape[-1]
    raw=x.new_zeros(dim)
    # An affine shift in log coordinates changes the window mean by the same shift.
    raw[2:4]=row[0]
    raw[10]=row[0]
    raw[6:10]=row[1]
    delta=raw/torch.as_tensor(scale[1],device=x.device,dtype=x.dtype)
    anchored=(x+delta).clamp(-10,10)
    history=h.clone()
    history[...,:dim]=(history[...,:dim]+delta).clamp(-10,10)*valid[...,None]
    return anchored,history,valid,q


def train(a,cfg):
    negatives,positives,_=build_training(a,cfg)
    norm=load(a.base/'references.npz')
    scale=norm['center'],norm['spread']
    groups=[to_device(p,scale,'point') for p in negatives+positives]
    widths=[cfg['negative_draw']]*len(negatives)+[cfg['positive_draw']]*len(positives)
    total=sum(widths[:len(negatives)])
    shifts=[(.25,.45),(-.25,-.45),(.25,-.45),(-.25,.45)]
    history={}
    for kind in FAMILIES:
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            m=net(kind,cfg)
            m.load_state_dict(torch.load(a.base/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True))
            optim=torch.optim.AdamW(m.parameters(),lr=.0008)
            log=[]
            for epoch in range(5):
                values=[]
                for step in range(26):
                    ix=[torch.randint(len(g[0]),(w,),device='cuda') for g,w in zip(groups,widths)]
                    pack=tuple(torch.cat([g[i][idx] for g,idx in zip(groups,ix)]) for i in range(4))
                    counter=shift(pack,scale,shifts[(step+epoch)%len(shifts)])
                    original,ll=m(*pack,auxiliary=True)
                    alt=m(*counter)
                    def obj(s):
                        return risk(s[:total].reshape(len(negatives),-1),s[total:].reshape(len(positives),-1),
                                    cfg['budget'],'group')
                    loss=.5*(obj(original)+obj(alt))+.10*ll[:total].mean()
                    loss=loss+.25*F.smooth_l1_loss(original.clamp(-6,6),alt.clamp(-6,6))
                    optim.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),4.)
                    optim.step()
                    values.append(loss.detach())
                log.append(float(torch.stack(values).mean()))
            assert np.isfinite(log).all()
            key=f'{kind}_{seed}'
            torch.save(m.state_dict(),a.out/(key+'.pt'))
            history[key]=log
            print('stable',key,log[-1],flush=True)
    save(a.out/'freeze.json',dict(source_weights=sha(a.base/'weights.json'),code=sha(Path(__file__)),
        files={p.name:sha(p) for p in a.out.glob('*.pt')},counterfactuals=shifts,
        epochs=5,steps=26,history=history))
    return scale


class StabilityScorer:
    def __init__(self,base,out,cfg):
        lock=json.loads((out/'freeze.json').read_text())
        assert lock['source_weights']==sha(base/'weights.json') and lock['code']==sha(Path(__file__))
        assert all(sha(out/k)==v for k,v in lock['files'].items())
        scale=load(base/'references.npz')
        self.scale=scale['center'],scale['spread']
        self.models={}
        for kind in FAMILIES:
            group=[]
            for seed in cfg['seeds']:
                m=net(kind,cfg)
                m.load_state_dict(torch.load(out/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True))
                group.append(m.eval())
            self.models['stable_'+kind]=group

    @torch.no_grad()
    def __call__(self,pack):
        p=to_device(pack,self.scale,'point')
        def run(m):
            return torch.cat([m(*(v[i:i+4096] for v in p)).cpu() for i in range(0,len(p[0]),4096)]).numpy()
        return {k:np.stack([run(m) for m in group]) for k,group in self.models.items()}


def calibrate(a,cfg):
    scorer=StabilityScorer(a.base,a.out,cfg)
    base_cal=json.loads((a.base/'thresholds.json').read_text())
    cal={}
    for group,details in base_cal['batches'].items():
        f=(a.data if group in cfg['source_cal_days'] else a.source)/(group+'.npz')
        assert sha(f)==details['input']
        d=load(f)
        ix=sample(np.flatnonzero(d['benign']),15000)
        cal[group]=scorer(prepared(d,ix,1,cfg))
    c,_=prepare_fit(None,[{k:v.mean(0) for k,v in item.items()} for item in cal.values()],cfg['cal_alpha'])
    np.savez_compressed(a.out/'calibration_scores.npz',**{f'{g}__{k}':v for g,d in cal.items() for k,v in d.items()})
    save(a.out/'thresholds.json',dict(model=sha(a.out/'freeze.json'),source=sha(a.base/'thresholds.json'),
        groups=list(cal),scores=sha(a.out/'calibration_scores.npz'),
        limits={p:{k:nullable(v) for k,v in values.items()} for p,values in c.items()}))


def main():
    p=argparse.ArgumentParser()
    for name in ('data','source','base','out'):
        p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    assert not (a.out/'freeze.json').exists()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((ROOT/'configs/tail_rank.json').read_text())
    verify(argparse.Namespace(out=a.base,data=a.data,source=a.source),cfg)
    train(a,cfg)
    calibrate(a,cfg)


if __name__=='__main__':
    main()
