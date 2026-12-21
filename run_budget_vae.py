"""Train on pre-HOIC CIC captures; validate a bounded VAE context correction."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from torch.nn import functional as F
from external_flow_validation import read_frame,assess,save,sha
from run_shift import Rank,train,predict,ShiftVAE
from dlvae_icml.budget_vae import BudgetFlowHead,low_fpr_objective
from dlvae_icml.calibration import ConformalCalibrator

ROOT=Path(__file__).resolve().parents[1]
METHODS={
    'flow_bce':('flow','none',0.),
    'flow_tail':('flow','none',.35),
    'flow_tail_static':('bounded','static',.35),
    'flow_tail_gru':('bounded','gru',.35),
    'flow_tail_context':('bounded','liquid',.35),
    'flow_bce_context':('bounded','liquid',0.),
    'flow_tail_uncapped':('uncapped','liquid',.35),
}

def get_source(root,cache,day):
    dest=cache/(day+'.npz')
    if not dest.is_file():
        p=next(root.glob('*'+day+'*TrafficForML*.csv'))
        a,info=read_frame(lambda:p.open('rb'),'insdn',0)
        a['benign']=np.char.lower(a['label'])=='benign'
        a['ddos']=~a['benign']
        info['sha256']=sha(p)
        np.savez_compressed(dest,**a)
        save(cache/(day+'.json'),info)
    return dict(np.load(dest,allow_pickle=False))

def summaries(d,period,steps):
    # Capture/file is retained as a grouping key. No context crosses capture boundaries.
    xid=np.empty(len(d['x']),dtype=int)
    chunks=[];normal=[];offset=0
    for capture in np.unique(d['capture']):
        f=np.flatnonzero(d['capture']==capture)
        b=d['time'][f]//(period*1000000)
        u,i,count=np.unique(b,return_inverse=True,return_counts=True)
        # UInt timestamps are sorted and range lookup is sparse across idle days.
        features=np.nan_to_num(d['x'][f,:4],nan=0).clip(0,1e12)
        table=np.column_stack([np.log1p(count),
            np.log1p(np.bincount(i,weights=features[:,:2].sum(1))),
            np.log1p(np.bincount(i,weights=features[:,2:4].sum(1))),
            np.bincount(i,weights=features[:,1]==0)/count])
        ix=u[:,None]+np.arange(1-steps,1)
        refs=np.searchsorted(u,ix)
        safe=np.minimum(refs,len(u)-1)
        real=(refs<len(u))&(u[safe]==ix)
        raw=table[safe]*real[...,None]
        chunks.append(raw)
        in_bin=np.bincount(i,weights=~d['benign'][f])>0
        normal.append(~(in_bin[safe]&real).any(1))
        xid[f]=i+offset
        offset+=len(u)
    return np.concatenate(chunks).astype('f'),xid,np.concatenate(normal)

def gpu(x):return torch.tensor(x,device='cuda',dtype=torch.float32)

def transform(raw,center,scale):
    a=(raw-center)/scale
    return np.clip(a,-10,10).astype('f')

def context_input(raw,ctr,scl):
    a=transform(raw,ctr,scl)
    return gpu(np.concatenate((a,np.ones_like(a)),axis=-1)),torch.ones(a.shape[:2],device='cuda')

def context_static(w):
    return np.column_stack((w[:,-1,:],w[:,-4:-1,:].mean(1))).astype('f')

def sampled(d,rng,cap):
    groups=[np.flatnonzero(d['benign']),np.flatnonzero(~d['benign'])]
    return np.concatenate([rng.choice(g,min(len(g),cap),replace=False) for g in groups])

def fit_head(kind,context_kind,weight,seq,d,seed,cfg):
    torch.manual_seed(seed)
    net=BudgetFlowHead(32,seq.shape[-1],kind,cfg['context_bound']).cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.002)
    x,z,y,ids=d
    ctx=gpu(z)
    for epoch in range(cfg['head_epochs']):
        net.train()
        # Equal-size date samples and class caps are prepared before optimization.
        for ix in torch.randperm(len(x),device='cuda').split(cfg['head_batch']):
            pred=net(x[ix],ctx[ids[ix]])
            loss=low_fpr_objective(pred,y[ix],cfg['tail_fraction'],weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),5.)
            optimizer.step()
    return net.eval()

@torch.no_grad()
def score_head(net,x,ctx,idx):
    z=gpu(ctx)
    idx=torch.as_tensor(idx,dtype=torch.long,device='cuda')
    y=[]
    for start in range(0,len(idx),8192):
        s=slice(start,start+8192)
        y.append(net(x[s],z[idx[s]]).cpu().numpy())
    return np.concatenate(y)

def merge_parts(parts,transformer,cap):
    xx=[];labels=[];steps=[];offset=0
    rng=np.random.default_rng(917)
    for d,w,i in parts:
        q=sampled(d,rng,cap)
        xx.append(transformer(gpu(d['x'][q,None]))[:,0])
        labels.append(gpu(~d['benign'][q]))
        steps.append(i[q]+offset); offset+=len(w)
    return torch.cat(xx),torch.cat(labels),np.concatenate(steps)

def experiment(a,cfg):
    out=a.out
    defs=json.loads((out/'protocol.json').read_text())
    assert defs['config']==cfg and defs['script']==sha(Path(__file__))
    assert defs['architecture']==sha(ROOT/'src/dlvae_icml/budget_vae.py')
    dest=out/'source';dest.mkdir(exist_ok=True)
    source={}
    for day in cfg['train_days']+[cfg['cal_day'],cfg['development_hoic']]+cfg['development_checks']:
        source[day]=get_source(a.root,dest,day)
    context={k:summaries(d,cfg['period_seconds'],cfg['window']) for k,d in source.items()}
    for t in cfg['targets']:
        path=a.external/(t+'.npz')
        if not path.exists():continue
        source[t]=dict(np.load(path,allow_pickle=False))
        context[t]=summaries(source[t],cfg['period_seconds'],cfg['window'])
    # Training transforms are frozen exclusively from known benign training dates.
    clean=np.concatenate([context[k][0][context[k][2]] for k in cfg['train_days']])
    assert len(clean)>=50
    offset=np.median(clean,axis=(0,1))
    sc=np.maximum(np.percentile(clean,75,axis=(0,1))-np.percentile(clean,25,axis=(0,1)),.25)
    rank_sample=np.concatenate([source[k]['x'][np.flatnonzero(source[k]['benign'])[::8]] for k in cfg['train_days']])
    transformer=Rank(False,gpu(rank_sample)[None])
    np.savez_compressed(out/'normalization_budget.npz',context_center=offset,context_scale=sc,flow_rank_anchor=rank_sample)
    fit,fit_dt=context_input(clean,offset,sc)
    check=context[cfg['cal_day']]
    mid=len(check[0])//2
    vc=check[0][:mid][check[2][:mid]]
    assert len(vc)>=4
    val,val_dt=context_input(vc,offset,sc)
    known=[(source[k],context[k][0],context[k][1]) for k in cfg['train_days']]
    train_x,train_y,lookup=merge_parts(known,transformer,cfg['per_day_class_cap'])
    ids=torch.as_tensor(lookup,dtype=torch.long,device='cuda')
    combined=np.concatenate([w for _,w,_ in known])
    merged={k:context_input(w,offset,sc) for k,(w,_,_) in context.items()}
    merged['fit']=context_input(combined,offset,sc)
    def rep(kind,seed):
        if kind=='none':return {k:np.zeros((len(v[0]),8),dtype='f') for k,v in merged.items()}
        base={k:context_static(transform(v[0][:,:,:4].cpu().numpy(),np.zeros(4),np.ones(4))) for k,v in merged.items()}
        if kind=='static':
            return {k:np.column_stack((s,np.zeros((len(s),2)))) for k,s in base.items()}
        model,_,epoch=train(fit,fit_dt,val,val_dt,kind,seed,cfg)
        torch.save(model.state_dict(),out/f'context_{kind}_{seed}.pt')
        a0=predict(model,fit,fit_dt)
        center=np.median(a0,axis=0)
        scale=np.maximum(np.quantile(a0,.75,axis=0)-np.quantile(a0,.25,axis=0),.1)
        def view(pair):
            a,b=pair
            return np.clip((predict(model,a,b)-center)/scale,-10,10)
        representations={k:np.column_stack((s,view(merged[k]))) for k,s in base.items()}
        np.savez_compressed(out/f'context_{kind}_{seed}_norm.npz',center=center,scale=scale,epoch=epoch)
        return representations
    rows=[]
    all_targets=[cfg['development_hoic']]+cfg['development_checks']+[t for t in cfg['targets'] if t in source]
    test_inputs={}
    for tag in all_targets:
        d=source[tag]
        pre=d.get('earlier',np.zeros(len(d['x']),bool))
        if tag==cfg['development_hoic']:
            pos=np.char.find(d['label'],'HOIC')>=0
        elif tag in cfg['targets']:
            pos=d['ddos']
        else:
            pos=~d['benign']
        include=(pos|d['benign'])&~pre
        selected=np.flatnonzero(include|(pre&d['benign']))
        test_inputs[tag]=(pos,selected,include[selected],transformer(gpu(d['x'][selected,None]))[:,0])
    c=source[cfg['cal_day']]
    c_index=context[cfg['cal_day']][1]
    c_take=(c_index>=mid)&c['benign']
    c_input=transformer(gpu(c['x'][c_take,None]))[:,0]
    for seed in cfg['seeds']:
        models={kind:rep(kind,seed) for kind in ['liquid','gru','static','none']}
        for name,(kind,context_kind,weight) in METHODS.items():
            context_z=models[context_kind]
            net=fit_head(kind,context_kind,weight,context_z['fit'],(train_x,context_z['fit'],train_y,ids),seed,cfg)
            torch.save(net.state_dict(),out/f'head_{name}_{seed}.pt')
            c_score=score_head(net,c_input,context_z[cfg['cal_day']],c_index[c_take])
            source_cut=ConformalCalibrator(cfg['alpha']).fit(c_score)
            for tag in all_targets:
                d=source[tag]
                idx=context[tag][1]
                pos,selected,chosen,xx=test_inputs[tag]
                s=score_head(net,xx,context_z[tag],idx[selected])
                if kind=='bounded':
                    # Same weights with the context increment omitted analytically.
                    with torch.no_grad():
                        anchor=torch.cat([net.anchor(net.encoder(q)).squeeze(-1) for q in xx.split(8192)]).cpu().numpy()
                    assert np.max(np.abs(s-anchor))<=cfg['context_bound']+1e-5
                policies={'source_only':source_cut}
                if tag in cfg['targets'] and (~chosen).any():
                    policies['target_past']=ConformalCalibrator(cfg['alpha']).fit(s[~chosen])
                scores={}
                for policy,cal in policies.items():
                    yy=pos[selected[chosen]]
                    if len(np.unique(yy))<2:continue
                    p=cal.predict(s[chosen])==1
                    g=np.column_stack((d['capture'][selected[chosen]],d['bin'][selected[chosen]]//30))
                    rows.append(dict(dataset=tag,method=name,seed=seed,policy=policy,
                        threshold=cal.threshold_ if np.isfinite(cal.threshold_) else None,n_cal=len(cal.calibration_scores_),
                        **assess(s[chosen],yy,p,g)))
                    scores[policy]=p
                np.savez_compressed(out/f'{tag}_{name}_{seed}.npz',score=s[chosen],row=selected[chosen],cal=s[~chosen],**scores)
            print(seed,name,flush=True)
    save(out/'budget_results.json',rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('D:/dataset/CSECICIDS2018'))
    p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['lock','run'],required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/external_budget.json').read_text())
    if a.stage=='lock':
        assert not (a.out/'protocol.json').exists()
        save(a.out/'protocol.json',dict(config=cfg,script=sha(Path(__file__)),architecture=sha(ROOT/'src/dlvae_icml/budget_vae.py'),
             batch_sampling='separately capped label counts per source date',
             exploratory=True,reason='registered after the original frozen detector outputs; no learned alternative test results inspected'))
    else:
        torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
        experiment(a,cfg)
if __name__=='__main__':main()

