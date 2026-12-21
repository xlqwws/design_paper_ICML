"""Freeze a count-free temporal detector and compare fixed operating points."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from external_flow_validation import assess,save,sha
from dlvae_icml.calibration import ConformalCalibrator
from dlvae_icml.multiscale_vae import MultiScaleVAE

ROOT=Path(__file__).resolve().parents[1]
KINDS=['liquid','gru','single','ungated','point','volume']

def gpu(a):return torch.tensor(a,device='cuda',dtype=torch.float32)

def morph(four):
    p,q,a,b=np.nan_to_num(four[:,:4],nan=0,posinf=0,neginf=0).clip(0,1e10).T
    return np.column_stack((np.log1p(p),np.log1p(q),np.log1p(a/np.maximum(p,1)),
         np.log1p(b/np.maximum(q,1)),p/np.maximum(p+q,1),a/np.maximum(a+b,1))).astype('f')

def from_previous(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(x=morph(z['x']),time=z['time'],capture=z['capture'],benign=z['benign'],
                    attack=z['ddos'],earlier=z['earlier'] if 'earlier' in z else np.zeros(len(z['time']),bool))

def grouped_context(d,queries,steps,scales,quantum):
    """Use only completed bins. The main context contains moments, no volume."""
    x=d['x'].astype(np.float64)
    finish=d['time']
    rec=d['capture']
    w=np.zeros((len(queries),len(scales),steps,2*x.shape[1]+1),'f')
    support=np.zeros(w.shape[:-1],bool)
    for group in np.unique(rec[queries]):
        qi=np.flatnonzero(rec[queries]==group)
        source=np.flatnonzero(rec==group)
        # Round UP to a resolution bucket boundary, so history never sees a future completion.
        quantum_us=max(1,int(quantum*1000000))
        t=((finish[source]+quantum_us-1)//quantum_us)*quantum_us
        qt=(finish[queries[qi]]//quantum_us)*quantum_us
        v=x[source]
        for scale_idx,seconds in enumerate(scales):
            span=seconds*1000000
            bins=t//span
            u,idx,count=np.unique(bins,return_inverse=True,return_counts=True)
            means=np.column_stack([np.bincount(idx,weights=a,minlength=len(u))/count for a in v.T])
            squares=np.column_stack([np.bincount(idx,weights=a*a,minlength=len(u))/count for a in v.T])
            std=np.sqrt(np.maximum(squares-means**2,0))
            values=np.column_stack((means,std,np.log1p(count/seconds)))
            wanted=(qt//span)[:,None]+np.arange(-steps,0)
            at=np.searchsorted(u,wanted)
            safe=at.clip(max=len(u)-1)
            valid=(at<len(u))&(u[safe]==wanted)
            w[qi,scale_idx]=values[safe]*valid[...,None]
            support[qi,scale_idx]=valid
    return w,support

def fit_scale(x):
    q=np.quantile(x,[.25,.5,.75],axis=0)
    return q[1],np.maximum(q[2]-q[0],.25)

def prepared(d,ix,precision,cfg):
    w,valid=grouped_context(d,ix,cfg['history_bins'],cfg['scales_seconds'],precision)
    return d['x'][ix],w,valid,np.full(len(ix),precision,'f')

def to_device(p,scale,kind):
    x,w,m,q=p
    center,range_=scale
    vx=np.clip((x-center)/range_,-10,10)
    k=x.shape[-1]
    wc=np.concatenate((np.clip((w[...,:k]-center)/range_,-10,10),
                       np.clip(w[...,k:2*k]/range_,0,10),w[...,-1:]),-1)
    if kind!='volume':wc[...,-1]=0
    wc*=m[...,None]
    return gpu(vx),gpu(wc),torch.as_tensor(m,device='cuda'),gpu(q)

def make_model(cfg,kind):
    return MultiScaleVAE(6,13,cfg['scales_seconds'],'liquid' if kind=='volume' else kind,
                         resolution_multiple=cfg['min_resolution_multiple']).cuda()

def fit_model(cfg,kind,seed,p):
    torch.manual_seed(seed)
    model=make_model(cfg,kind)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    fit=p
    hist=[]
    for _ in range(cfg['epochs']):
        model.train()
        steps=[]
        for idx in torch.randperm(len(fit[0]),device='cuda').split(cfg['batch']):
            opt.zero_grad(set_to_none=True)
            loss=model(*(a[idx] for a in fit),loss=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            steps.append(loss.detach())
        hist.append(float(torch.stack(steps).mean()))
    assert np.isfinite(hist).all()
    return model.eval(),hist

def fit_stage(a,cfg):
    assert not (a.out/'freeze.json').exists()
    rng=np.random.default_rng(71)
    chosen=[]
    for path in cfg['source_dates']:
        d=from_previous(a.source/(path+'.npz'))
        normals=np.flatnonzero(d['benign'])
        for quantum in (1,10,60):
            ix=rng.choice(normals,min(len(normals),cfg['source_normal_cap_per_day']//3),replace=False)
            chosen.append(prepared(d,ix,quantum,cfg))
    p=tuple(np.concatenate([q[i] for q in chosen]) for i in range(4))
    scale=fit_scale(p[0])
    anchor=p[0][::13][:2048]
    np.savez_compressed(a.out/'fit_norm.npz',center=scale[0],scale=scale[1],support=anchor)
    input_set={k:to_device(p,scale,k) for k in ('point','volume')}
    history=[]
    for kind in KINDS:
        for seed in cfg['seeds']:
            model,record=fit_model(cfg,kind,seed,input_set['volume' if kind=='volume' else 'point'])
            torch.save(model.state_dict(),a.out/f'{kind}_{seed}.pt')
            history.append(dict(kind=kind,seed=seed,loss=record,parameters=sum(t.numel() for t in model.parameters())))
            print(kind,seed,record[-1],flush=True)
    save(a.out/'freeze.json',dict(protocol=cfg,n_source=len(p[0]),history=history,
         files={x.name:sha(x) for x in a.out.iterdir() if x.suffix in ['.pt','.npz']},
         code={str(x.relative_to(ROOT)):sha(x) for x in (Path(__file__).resolve(),ROOT/'src/dlvae_icml/multiscale_vae.py',
                ROOT/'configs/multiscale.json',ROOT/'scripts/prepare_gicap.py')},
         source={path:sha(a.source/(path+'.npz')) for path in [*cfg['source_dates'],cfg['source_cal_date']]},
         gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))

def verify(out,cfg):
    lock=json.loads((out/'freeze.json').read_text())
    assert lock['protocol']==cfg
    assert all(sha(out/p)==h for p,h in lock['files'].items())
    assert all(sha(ROOT/p)==h for p,h in lock['code'].items())

@torch.no_grad()
def score_model(a,cfg,kind,pack,scale):
    q=to_device(pack,scale,kind)
    trials=[]
    for seed in cfg['seeds']:
        model=make_model(cfg,kind)
        model.load_state_dict(torch.load(a.out/f'{kind}_{seed}.pt',weights_only=True,map_location='cuda'))
        model.eval()
        raw=[]
        for start in range(0,len(q[0]),4096):
            raw.append(model(*(x[start:start+4096] for x in q)).cpu().numpy())
        v=np.concatenate(raw)
        trials.append(v[:,0]+.15*v[:,1])
    return np.array(trials)

def distance(x,support):
    u=gpu(x);v=gpu(support)
    return torch.cat([torch.cdist(q,v).topk(min(12,len(v)),largest=False).values[:,-1] for q in u.split(1024)]).cpu().numpy()

def activity(p,scales):
    levels=p[2]&((np.asarray(scales)[None,:,None])>=4*p[3][:,None,None])
    s=np.where(levels,p[1][...,-1],0)
    mean=s.sum(2)/np.maximum(1,levels.sum(2))
    return mean.max(1)

def normalize_fit(p,scale):
    return np.clip((p[0]-scale[0])/scale[1],-10,10).astype('f')

def verdict(s,y,threshold,blocks):
    pred=s>threshold
    return dict(threshold=threshold if np.isfinite(threshold) else None,**assess(s,y,pred,blocks))

def score_all(a,cfg,support_pack,cal,test,normal_scale):
    s={}
    cal_scores={}
    for kind in KINDS:
        cal_scores[kind]=score_model(a,cfg,kind,cal,normal_scale)
        s[kind]=score_model(a,cfg,kind,test,normal_scale)
    rank_support=normalize_fit(support_pack,normal_scale)[::max(1,len(support_pack[0])//2048)][:2048]
    from run_shift import Rank
    rank=Rank(False,gpu(support_pack[0])[None])
    period=lambda q:rank(gpu(q[0])[:,None])[:,0].cpu().numpy()
    rank_anchor=period(support_pack)[::max(1,len(support_pack[0])//2048)][:2048]
    for kind,transform,anchor in [('knn',lambda q:normalize_fit(q,normal_scale),rank_support),('knn_rank',period,rank_anchor)]:
        cal_scores[kind]=distance(transform(cal),anchor)[None]
        s[kind]=distance(transform(test),anchor)[None]
    cal_scores['count']=activity(cal,cfg['scales_seconds'])[None]
    s['count']=activity(test,cfg['scales_seconds'])[None]
    return cal_scores,s

def report_scope(d,ix,score,y,threshold,base):
    if len(np.unique(y))!=2:return None
    blocks=np.column_stack((d['capture'][ix],d['time'][ix]//300000000))
    return dict(base,**verdict(score,y,threshold,blocks))

def local_eval(a,cfg,site,support,cal,test_data,ix,precision,out_label,base_norm):
    test=prepared(test_data,ix,precision,cfg)
    rows=[]
    score_archive={}
    for scope,sp,cp,sc in [('source',support[0],cal[0],base_norm),('commissioned',support[1],cal[1],fit_scale(support[1][0]))]:
        cal_s,score=score_all(a,cfg,sp,cp,test,sc)
        for method,values in score.items():
            name=f'{scope}__{method}'
            score_archive[name+'_cal']=cal_s[method]
            score_archive[name+'_test']=values
    # Commit the scores and calibration input before use of attack labels in metric calculation.
    np.savez_compressed(a.out/(site+'_'+out_label+'_ledger.npz'),row=ix,**score_archive)
    y=test_data['attack'][ix]
    mixed=test_data.get('mixed',np.ones(len(test_data['time']),bool))[ix]
    for key,value in score_archive.items():
        if not key.endswith('_test'):continue
        scope,method=key[:-5].split('__')
        z=score_archive[key[:-5]+'_cal']
        sc=value.mean(0);c=z.mean(0)
        cc=ConformalCalibrator(cfg['alpha']).fit(c)
        for fold,select in [('all',np.ones(len(ix),bool)),('mixed',mixed)]:
            base=dict(site=site,clock=out_label,scope=scope,method=method,fold=fold,n_cal=len(c))
            row=report_scope(test_data,ix[select],sc[select],y[select],cc.threshold_,base)
            if row:rows.append(row)
    return rows

def eval_stage(a,cfg):
    verify(a.out,cfg)
    lock=json.loads((a.out/'freeze.json').read_text())
    assert all(sha(a.source/(p+'.npz'))==h for p,h in lock['source'].items())
    d0=from_previous(a.source/(cfg['source_cal_date']+'.npz'))
    z=dict(np.load(a.out/'fit_norm.npz'))
    norm=z['center'],z['scale']
    udp=from_previous(a.udp)
    eligible=np.flatnonzero(udp['benign']&udp['earlier'])
    eligible=eligible[np.argsort(udp['time'][eligible],kind='stable')]
    edge=len(eligible)//2
    target_files=np.load(a.gicap/'gicap_commission.npz',allow_pickle=False)
    comm=dict(target_files)
    target_files.close()
    test=dict(np.load(a.gicap/'gicap_holdout.npz',allow_pickle=False))
    edge_g=len(comm['time'])//2
    assert len(eligible)-edge>=199 and len(comm['time'])-edge_g>=199
    assert np.max(comm['time']) < np.min(test['time'])
    ip=np.flatnonzero((udp['benign']|udp['attack'])&~udp['earlier'])
    ig=np.arange(len(test['time']))
    if len(ig)>cfg['gicap_query_cap']:
        ig=np.sort(np.random.default_rng(991).choice(ig,cfg['gicap_query_cap'],replace=False))
    source_normal=np.flatnonzero(d0['benign'])
    source_normal=source_normal[np.argsort(d0['time'][source_normal],kind='stable')][::17]
    mid=len(source_normal)//2
    rows=[]
    for site,q,d,i,cut,h,precisions in [
        ('udp_lag',udp,udp,eligible,edge,ip,[1,10,60]),
        ('gicap',comm,test,np.arange(len(comm['time'])),edge_g,ig,[.001,1,10,60])]:
        for p in precisions:
            p0=max(1,p)
            s=(prepared(d0,source_normal[:mid],p0,cfg),prepared(q,i[:cut],p,cfg))
            c=(prepared(d0,source_normal[mid:],p0,cfg),prepared(q,i[cut:],p,cfg))
            rows.extend(local_eval(a,cfg,site,s,c,d,h,p,str(p),norm))
            print(site,p,'tested',flush=True)
    save(a.out/'results.json',rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--source',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--udp',type=Path);ap.add_argument('--gicap',type=Path)
    ap.add_argument('--stage',choices=['fit','eval'],required=True)
    a=ap.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    cfg=json.loads((ROOT/'configs/multiscale.json').read_text())
    (fit_stage if a.stage=='fit' else eval_stage)(a,cfg)
if __name__=='__main__':main()

