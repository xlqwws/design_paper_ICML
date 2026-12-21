"""Five-seed source and transfer evaluation with disjoint normal target support."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score,roc_auc_score,roc_curve
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dlvae_icml.data import CANONICAL_FEATURES
from dlvae_icml.panel import fingerprint
from dlvae_icml.calibration import ConformalCalibrator
from dlvae_icml.shift_vae import ShiftVAE

FLOW=['fwd_packets','bwd_packets','fwd_bytes','bwd_bytes','packet_min','packet_max','packet_mean','packet_std',
      'fwd_len_min','fwd_len_max','fwd_len_mean','fwd_len_std','bwd_len_min','bwd_len_max','bwd_len_mean','bwd_len_std']
KEY=['packet_min','packet_max','packet_mean','packet_std']
def write(path,a):
    path.write_text(json.dumps(a,allow_nan=False,indent=2),encoding='utf8')

def read(path,names):
    with np.load(path,allow_pickle=False) as z:
        data=dict(z)
    data['x']=data['x'][:,:,[CANONICAL_FEATURES.index(name) for name in names]].copy()
    data['x'][data['x']==0]=0
    return data

def get(data,part):
    return np.flatnonzero(data['part']==part)

def check_overlap(source,target,ix,jx):
    seen=set(map(bytes,fingerprint(source['x'][ix])))
    return np.array([bytes(h) not in seen for h in fingerprint(target['x'][jx])])

class Rank:
    def __init__(self,raw,normal):
        self.base=[]
        for ref in normal.flatten(0,1).T:
            self.base.append(ref[torch.isfinite(ref)].sort().values.contiguous())
        self.raw=raw
    def __call__(self,x):
        out=[]
        m=torch.isfinite(x)
        for r,v in zip(self.base,x.unbind(-1)):
            q=torch.nan_to_num(v,nan=0).contiguous()
            if len(r):
                if self.raw:
                    ref=r.sign()*r.abs().log1p()
                    q=(q.sign()*q.abs().log1p()-ref[len(ref)//2])/(ref[3*len(ref)//4]-ref[len(ref)//4]).clamp_min(.25)
                else:
                    lo=torch.searchsorted(r,q,right=False)
                    hi=torch.searchsorted(r,q,right=True)
                    p=(.5+(.5*(lo+hi)))/(1+len(r))
                    q=p.log()-(-p).log1p()
            else:
                q=torch.zeros_like(q)
            out.append(q.clamp(-8,8))
        a=torch.stack(out,dim=-1)
        return torch.cat((a*m,m),-1)

@torch.no_grad()
def predict(model,x,dt):
    return torch.cat([model(a,b) for a,b in zip(x.split(4096),dt.split(4096))]).cpu().numpy()

def train(x,dt,v,dv,kind,seed,cfg):
    torch.manual_seed(seed)
    model=ShiftVAE(x.size(-1)//2,kind,cfg['width'],cfg['latent']).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=1e-5)
    history=[];best=float('inf');best_i=-1
    for epoch in range(cfg['epochs']):
        model.train()
        for i in torch.randperm(len(x),device='cuda').split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            loss=model(x[i],dt[i],True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
        model.eval()
        quality=float(predict(model,v,dv).mean())
        assert np.isfinite(quality)
        history.append(quality)
        if quality < best:
            best=quality;best_i=epoch
            state={k:p.detach().clone() for k,p in model.state_dict().items()}
        if epoch-best_i>=5: break
    model.load_state_dict(state)
    return model,history,best_i+1

def gap(data,idx):
    # Use the same unit fallback for corpora without timestamps.
    d=data['dt'][idx]
    return torch.as_tensor(np.minimum(8,np.log1p(d)/np.log(2)).astype('f'),device='cuda')

def raw(data,idx):
    return torch.as_tensor(data['x'][idx],device='cuda')

def signature(x):
    v,m=x.chunk(2,-1)
    changes=(v[:,1:]-v[:,:-1]).abs()
    valid=m[:,1:]*m[:,:-1]
    adjacent=(changes*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
    repeat=((changes<1e-6)*valid).sum((1,2))/valid.sum((1,2)).clamp_min(1)
    profile=torch.cat((x[:,-1],(v*m).mean(1), (changes*valid).mean(1)),1)
    return profile,torch.stack((adjacent,repeat),1).cpu().numpy()

def static_evidence(x,normal,k):
    profile,changes=signature(x)
    anchor,_=signature(normal)
    # Compare both endpoint and symmetric window morphology, keeping each as a separate channel.
    d=x.size(-1)
    distances=[]
    for a in profile.split(512):
        point=torch.cdist(a[:,:d],anchor[:,:d]).topk(k,largest=False).values[:,-1]
        window=torch.cdist(a,anchor).topk(k,largest=False).values[:,-1]
        distances.append(torch.stack((point,window),1))
    return np.column_stack((torch.cat(distances).cpu().numpy(),changes))

def evidence(ref,scores,two=True):
    result=[]
    for r,q in zip(ref.T,scores.T):
        a=np.sort(r)
        lower=(1+np.searchsorted(a,q,'right'))/(1+len(a))
        upper=(1+len(a)-np.searchsorted(a,q,'left'))/(1+len(a))
        p=np.minimum(1,2*np.minimum(lower,upper)) if two else upper
        result.append(-np.log(p))
    return np.array(result).T

def combine(ref,cal,test,mode):
    out=[]
    for q in (cal,test):
        s=evidence(ref,q,two=mode!='upper')
        if mode=='upper':score=(s[:,0]+s[:,1]+s[:,4]+s[:,5])/4
        elif mode=='novelty':score=evidence(ref,q,False)[:,:2].mean(1)
        elif mode=='concentration':score=s[:,2:4].mean(1)
        elif mode=='no_model':score=(s[:,0]+s[:,1]+s[:,2:4].mean(1))/3
        elif mode=='model_only':score=s[:,4:].mean(1)
        else:score=(s[:,0]+s[:,1]+s[:,2:4].mean(1)+s[:,4:].mean(1))/4
        out.append(score)
    return out

def metric(y,score,cc):
    p=cc.predict(score)
    pos=y==1
    neg=~pos
    result=dict(n=len(y),n_pos=int(pos.sum()),far=float(p[neg].mean()) if neg.any() else None,
                recall=float(p[pos].mean()) if pos.any() else None)
    if pos.any() and neg.any():
        f,t,_=roc_curve(y,score)
        result.update(ap=float(average_precision_score(y,score)),auc=float(roc_auc_score(y,score)),
                      empirical_recall_fpr01=float(t[f<=.01].max()))
    return result

def report(data,test,s,p,base):
    y=data['y'][test];groups=data['capture'][test];family=data['family'][test]
    row=dict(base,**metric(y,s,p))
    by={}
    for k in sorted(np.unique(family[y==1])):
        pos=(family==k)&(y==1)
        same=np.isin(groups,np.unique(groups[pos]))
        keep=pos|((y==0)&same)
        by[str(k)]=metric(y[keep],s[keep],p)
    row['family']=by
    known=data['timed'][test]
    row['timed']=metric(y[known],s[known],p) if known.any() else {}
    mixed=data['history_attack'][test]==0
    row['clean_context']=metric(y[mixed],s[mixed],p) if mixed.any() else {}
    return row

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    sources=cfg['domains']+['c17packet','iot']
    for src in sources:
        folder=out/src;folder.mkdir(exist_ok=True)
        names=KEY if src in ('c17packet','iot') else FLOW
        src_name='c17' if src=='c17packet' else src
        a=read(args.input/(src_name+'.npz'),names)
        fit=get(a,0); val=get(a,1)
        targets=['iot'] if src in ('c17packet','iot') else cfg['domains']
        assert len(fit)>=100 and len(val)>=99,(src,len(fit),len(val))
        dg,vg=gap(a,fit),gap(a,val)
        for raw_mode in (False,True):
            name='scale' if raw_mode else 'rank'
            transformer=Rank(raw_mode,raw(a,fit))
            xx,vx=transformer(raw(a,fit)),transformer(raw(a,val))
            dat={}
            for target in targets:
                b=read(args.input/(target+'.npz'),names) if target!=src_name else a
                ca=get(b,2)
                # Contiguous quantiles of the earlier benign-only calibration records.
                i,j=(int(len(ca)*z) for z in cfg['target_support_fractions'])
                fit_t,ref_t,threshold=ca[:i],ca[i:j],ca[j:]
                te=get(b,3)
                seen=set()
                def purge(d,idx):
                    keys=list(map(bytes,fingerprint(d['x'][idx])))
                    keep=np.array([k not in seen for k in keys],bool)
                    seen.update(keys)
                    return idx[keep]
                purge(a,fit);sv=purge(a,val)
                if b is not a:
                    source_cal=purge(a,get(a,2))
                else:
                    source_cal=get(a,2)
                fit_t=purge(b,fit_t);ref_t=purge(b,ref_t);threshold=purge(b,threshold);te=purge(b,te)
                assert all(not d['y'][q].any() and not d['history_attack'][q].any() for d,q in [(a,fit),(a,sv),(b,fit_t),(b,ref_t),(b,threshold)])
                assert len(threshold)>0,(src,target,len(threshold))
                if name=='rank':
                    np.savez_compressed(folder/(target+'_split.npz'),source_fit=fit,source_val=sv,
                        target_support=fit_t,target_reference=ref_t,target_threshold=threshold,target_test=te,
                        y=b['y'][te],family=b['family'][te],capture=b['capture'][te],row=b['row'][te],timed=b['timed'][te])
                regimes={}
                for regime in ['source_only','threshold_only','target_rank']:
                    if raw_mode and regime=='target_rank':continue
                    transform=Rank(False,raw(b,fit_t)) if regime=='target_rank' else transformer
                    normal=transform(raw(b,fit_t)) if regime=='target_rank' else xx
                    cut=len(source_cal)//2
                    rd,ri=(b,ref_t) if regime=='target_rank' else (a,source_cal[:cut])
                    cd,ci=(a,source_cal[cut:]) if regime=='source_only' else (b,threshold)
                    arrays=[(transform(raw(d,i)),gap(d,i)) for d,i in [(rd,ri),(cd,ci),(b,te)]]
                    reference=normal[torch.linspace(0,len(normal)-1,min(2048,len(normal)),device='cuda').long()]
                    stat=[static_evidence(x,reference,cfg['neighbors']) for x,_ in arrays]
                    regimes[regime]=(arrays,stat)
                dat[target]=(b,te,regimes)
            for kind in (cfg['models'] if not raw_mode else ['liquid']):
                for seed in cfg['seeds']:
                    stamp=folder/f'{name}_{kind}_{seed}'
                    if stamp.with_suffix('.json').is_file():continue
                    start=time.perf_counter()
                    model,hist,epoch=train(xx,dg,vx,vg,kind,seed,cfg)
                    torch.save(model.state_dict(),stamp.with_suffix('.pt'))
                    rows=[]
                    for target,(b,te,regimes) in dat.items():
                        saved={}
                        for regime,(arrays,stat) in regimes.items():
                            v=[np.column_stack((s,predict(model,x,dt))) for (x,dt),s in zip(arrays,stat)]
                            modes=['both','model_only'] if kind!='liquid' or raw_mode else ['both','no_model','model_only','upper','novelty','concentration']
                            for mode in modes:
                                cal,test=combine(*v,mode)
                                cc=ConformalCalibrator(cfg['alpha']).fit(cal)
                                row=report(b,te,test,cc,dict(src=src,target=target,kind=kind,transform=name,regime=regime,mode=mode,seed=seed,n_cal=len(cal)))
                                saved[regime+'__'+mode]=test
                                saved[regime+'__'+mode+'__cal']=cal
                                rows.append(row)
                            if not raw_mode and kind=='liquid' and target=='c18' and regime=='target_rank':
                                x,dt=arrays[-1]
                                for control in ('shuffle','unit'):
                                    rd=dt.flip(1) if control=='shuffle' else torch.ones_like(dt)
                                    alt=np.column_stack((stat[-1],predict(model,x,rd)))
                                    cal,test=combine(v[0],v[1],alt,'model_only')
                                    cc=ConformalCalibrator(cfg['alpha']).fit(cal)
                                    rows.append(report(b,te,test,cc,dict(src=src,target=target,kind=kind,transform=name,regime=regime,mode=control,seed=seed,n_cal=len(cal))))
                            if not raw_mode and kind=='liquid':
                                saved[regime+'__endpoint_components']=v[2]
                        np.savez_compressed(folder/(stamp.name+'_'+target+'.npz'),**saved)
                    write(stamp.with_suffix('.json'),dict(rows=rows,history=hist,epoch=epoch,n=sum(p.numel() for p in model.parameters()),seconds=time.perf_counter()-start))
                    print(src,name,kind,seed,round(time.perf_counter()-start,1),flush=True)
print_device=lambda:print(torch.__version__,torch.version.cuda,torch.cuda.get_device_name(),flush=True)
if __name__=='__main__':
    print_device()
    main()

