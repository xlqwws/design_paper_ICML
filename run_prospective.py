"""Freeze source models, commission the independent target, then unseal outcomes."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from run_shift import ROOT, Rank, train, predict, torch, np, ShiftVAE
from dlvae_icml.calibration import ConformalCalibrator
from sklearn.metrics import roc_curve,average_precision_score

KINDS=('liquid','gru','point')
METHODS=('liquid_activity','liquid','gru','point','activity')

def dump(path,data):
    path.write_text(json.dumps(data,allow_nan=False,indent=2),encoding='utf8')

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def table(root,name):
    x=np.load(root/(name+'_features.npy'))
    y=dict(np.load(root/(name+'_labels.npz')))
    return x,y

def to_gpu(x):
    return torch.tensor(x,device='cuda',dtype=torch.float32)

def windows(x,start,stop,w):
    idx=np.arange(start+w-1,stop)
    ix=idx[:,None]+np.arange(1-w,1)
    return x[ix],idx,ix

def clean_windows(x,y,start,stop,w):
    q,end,ix=windows(x,start,stop,w)
    keep=(y['n'][end]>0)&(y['positives'][ix].sum(1)==0)
    return q[keep],end[keep]

def sequence(windows,normal):
    # Fixed-step physical-time decay. Empty intervals are retained in context.
    rank=Rank(False,to_gpu(normal))
    x=rank(to_gpu(windows))
    dt=torch.ones(x.shape[:2],device=x.device)
    return x,dt

def rank_evidence(ref,score,two):
    r=np.sort(ref)
    upper=(1+len(r)-np.searchsorted(r,score,side='left'))/(len(r)+1)
    lower=(1+np.searchsorted(r,score,side='right'))/(len(r)+1)
    return -np.log(np.minimum(1,2*np.minimum(upper,lower)) if two else upper)

def activity(w,cfg):
    batch=to_gpu(w)
    # Three causal time horizons. Average log flow/packet rates to reduce dependence on units.
    return torch.stack([batch[:,-h:,:2].mean((1,2)) for h in cfg['horizons']],1).cpu().numpy()

def init_models(a,cfg):
    out=a.out
    assert not (out/'frozen.json').exists()
    fit=[]
    for day in cfg['train_dates']:
        x,y=table(a.input,day)
        q,_=clean_windows(x,y,0,len(x),cfg['window']);fit.append(q)
    fit=np.concatenate(fit)
    x,y=table(a.input,cfg['source_validation_date'])
    cut=len(x)//3
    val,_=clean_windows(x,y,0,cut,cfg['window'])
    ref,_=clean_windows(x,y,cut,2*cut,cfg['window'])
    cal,_=clean_windows(x,y,2*cut,len(x),cfg['window'])
    assert min(len(fit),len(val),len(ref),len(cal))>=100,(len(fit),len(val),len(ref),len(cal))
    np.savez_compressed(out/'source_folds.npz',fit=fit,val=val,reference=ref,cal=cal)
    gpu,dt=sequence(fit,fit)
    gv,dv=sequence(val,fit)
    info={}
    for kind in KINDS:
        for seed in cfg['seeds']:
            start=time.perf_counter()
            net,history,epoch=train(gpu,dt,gv,dv,kind,seed,cfg)
            fn=f'{kind}_{seed}.pt'
            torch.save(net.state_dict(),out/fn)
            info[fn]=dict(sha256=digest(out/fn),epoch=epoch,n_parameters=sum(p.numel() for p in net.parameters()),
                          seconds=time.perf_counter()-start,history=history)
            print(kind,seed,epoch,flush=True)
    manifest=dict(config=cfg,source_audit=json.loads((a.input/'source_audit.json').read_text()),
                  fit=len(fit),validation=len(val),reference=len(ref),calibration=len(cal),weights=info,
                  folds_sha256=digest(out/'source_folds.npz'),gpu=torch.cuda.get_device_name(),
                  torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
                  code={str(p.relative_to(ROOT)):digest(p) for p in [Path(__file__).resolve(),ROOT/'scripts/prepare_prospective.py',
                      ROOT/'scripts/run_shift.py',ROOT/'src/dlvae_icml/shift_vae.py',ROOT/'src/dlvae_icml/calibration.py',
                      ROOT/'configs/prospective.json']})
    dump(out/'frozen.json',manifest)

def verify(a,cfg):
    m=json.loads((a.out/'frozen.json').read_text())
    assert m['config']==cfg and m['folds_sha256']==digest(a.out/'source_folds.npz')
    for name,info in m['weights'].items():assert digest(a.out/name)==info['sha256']
    for name,expected in m['code'].items():assert digest(ROOT/name)==expected
    return m

def raw_scores(a,cfg,fit,query):
    x,dt=sequence(query,fit)
    result={'activity':activity(query,cfg)}
    for kind in KINDS:
        scores=[]
        for seed in cfg['seeds']:
            m=ShiftVAE(query.shape[-1],kind,cfg['width'],cfg['latent']).cuda()
            m.load_state_dict(torch.load(a.out/f'{kind}_{seed}.pt',weights_only=True))
            m.eval()
            q=predict(m,x,dt)
            scores.append(q[:,-1])
        result[kind]=np.stack(scores,axis=1)
    return result

def evidence(reference,query):
    norm={}
    for k,q in query.items():
        r=reference[k]
        e=np.column_stack([rank_evidence(r[:,i],q[:,i],k!='activity') for i in range(q.shape[1])])
        norm[k]=e.max(1) if k=='activity' else e.mean(1)
    norm['liquid_activity']=.5*(norm['activity']+norm['liquid'])
    return norm

def commissioning(a,cfg):
    assert not (a.out/'commissioned.json').exists()
    with np.load(a.out/'source_folds.npz') as s:
        sf,sr,sc=[s[k] for k in ('fit','reference','cal')]
    # Scores computed on elapsed intervals only. External outcomes above 04:00
    # are stored independently and never passed to this function.
    x=np.load(a.input/'iscx_features.npy')
    n=3600//cfg['bin_seconds']
    with np.load(a.input/'iscx_labels.npz') as z:
        pre={k:z[k][:4*n] for k in z.files}
    ef,_=clean_windows(x[:2*n],{k:v[:2*n] for k,v in pre.items()},0,2*n,cfg['window'])
    ec,_=clean_windows(x[:4*n],pre,2*n,4*n,cfg['window'])
    assert len(ef)>20 and len(ec)>0
    # Sample earlier normal support splits the representation/rank reference.
    cut=len(ef)//2
    stages={'source':(sf,sr,sc),'target':(ef[:cut],ef[cut:],ec)}
    counts={}
    for tag,(fit,ref,cal) in stages.items():
        refs=raw_scores(a,cfg,fit,ref)
        score=evidence(refs,raw_scores(a,cfg,fit,cal))
        np.savez_compressed(a.out/f'commission_{tag}.npz',fit=fit,**{'ref_'+k:v for k,v in refs.items()},
                            **{'cal_'+k:v for k,v in score.items()})
        counts[tag]=dict(fit=len(fit),reference=len(ref),calibration=len(cal),sha256=digest(a.out/f'commission_{tag}.npz'))
    dump(a.out/'commissioned.json',counts)
    print('Frozen commissioning counts',counts,flush=True)

def stats(y,alert,s,bins,seed=2027):
    alive=y['n']>0
    pos=y['positives']>0
    normal=alive&~pos
    hoic=y['hoic']
    total=(y['n']-y['positives']).sum()
    denom=normal.sum()
    row=dict(active=int(alive.sum()),normal=int(denom),positive=int(pos.sum()),flows=int(y['n'].sum()),
             attack_flows=int(y['positives'].sum()),hoic_flows=int(hoic.sum()),alarms=int(alert[alive].sum()),
             far=float(alert[normal].mean()) if denom else None,recall=float(alert[pos].mean()) if pos.any() else None,
             flow_far=float((alert*(y['n']-y['positives'])).sum()/total) if total else None,
             flow_recall=float((alert*y['positives']).sum()/y['positives'].sum()) if pos.any() else None,
             hoic_recall=float((alert*hoic).sum()/hoic.sum()) if hoic.sum() else None)
    if pos.any() and denom:
        row['ap']=float(average_precision_score(pos[alive],s[alive]))
        f,t,_=roc_curve(pos[alive],s[alive],drop_intermediate=False)
        row['oracle_recall']=float(t[f<=.01].max())
    block=(bins-bins.min())//60
    dense=np.unique(block,return_inverse=True)[1]
    n=int(dense.max())+1
    rng=np.random.default_rng(seed)
    weights=rng.multinomial(n,np.full(n,1/n),size=1000)
    for key,mask in [('far',normal),('recall',pos),('hoic_recall',hoic)]:
        d=np.bincount(dense,weights=mask,minlength=n)
        u=np.bincount(dense,weights=alert*mask,minlength=n)
        ds=weights@d
        if (ds>0).any():
            interval=np.quantile((weights[ds>0]@u)/ds[ds>0],[.025,.975])
            row[key+'_ci']=[float(v) for v in interval]
    return row

def evaluate(a,cfg):
    assert not (a.out/'results.json').exists()
    commissioned=json.loads((a.out/'commissioned.json').read_text())
    rows=[]
    for day in [cfg['hoic_day']]+cfg['late_days']+['iscx']:
        x=np.load(a.input/(day+'_features.npy'))
        start=4*3600//cfg['bin_seconds'] if day=='iscx' else 0
        q,end,_=windows(x,start,len(x),cfg['window'])
        active=q[:,-1,0]>0
        saved={}
        for tag in ('source','target') if day=='iscx' else ('source',):
            p=a.out/f'commission_{tag}.npz'
            assert commissioned[tag]['sha256']==digest(p)
            with np.load(p) as z:
                ref={k[4:]:z[k] for k in z.files if k.startswith('ref_')}
                cal={k[4:]:z[k] for k in z.files if k.startswith('cal_')}
                score=evidence(ref,raw_scores(a,cfg,z['fit'],q))
            for method in METHODS:
                for label,alpha in [('nominal',cfg['alpha']),('conservative',cfg['conservative_alpha'])]:
                    cc=ConformalCalibrator(alpha).fit(cal[method])
                    s=score[method]
                    alarm=(cc.predict(s)==1)&active
                    stem=f'{tag}__{method}__{label}'
                    saved[stem+'_score']=s
                    saved[stem+'_alert']=alarm
        # Persist the alarm ledger before loading any evaluation label.
        np.savez_compressed(a.out/(day+'_ledger.npz'),bin=end,active=active,**saved)
        with np.load(a.input/(day+'_labels.npz')) as z:
            actual={k:z[k][end] for k in z.files}
        assert np.array_equal(actual['n']>0,active)
        for key,s in saved.items():
            if not key.endswith('_score'):continue
            stem=key[:-6]
            tag,method,label=stem.split('__')
            alarm=saved[stem+'_alert']
            row=dict(day=day,commission=tag,method=method,policy=label,**stats(actual,alarm,s,end))
            if day=='iscx' and actual['positives'].any():
                detected=np.flatnonzero((actual['positives']>0)&alarm)
                onset=np.flatnonzero(actual['positives']>0)[0]
                row['delay_s']=int((detected[0]-onset)*cfg['bin_seconds']) if len(detected) else None
            rows.append(row)
        print(day,len(end),int((actual['positives']>0).sum()),flush=True)
    dump(a.out/'results.json',rows)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['freeze','commission','evaluate'],required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    if a.stage=='freeze':init_models(a,cfg)
    else:
        verify(a,cfg)
        (commissioning if a.stage=='commission' else evaluate)(a,cfg)
if __name__=='__main__':main()

