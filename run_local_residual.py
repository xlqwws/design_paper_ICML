"""Train, seal, replay and audit local bidirectionally constrained anchor corrections."""
import argparse
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from torch.nn import functional as F
from dlvae_icml.local_residual import LocalResidual
from external_flow_validation import save,sha
from run_anchor_residual import ROOT,device,make_pack,metrics
from run_distribution import load,nullable,prepare_fit
from run_multiscale import prepared,gpu


MODES={'liquid':('liquid',True,True),'gru':('gru',True,True),'bce':('liquid',True,True),
       'no_bilateral':('liquid',True,False),'no_band':('liquid',False,True)}


def net(kind,c):
    return LocalResidual(c['scales_seconds'],MODES[kind][0],c['cap'],c['width']).cuda()


def packs(ref,paths,role,part,cap,c):
    return [device(ref,make_pack(p,role,part,cap,c)) for p in paths]


def fit(a,spec,c):
    assert not (a.out/'fit.json').exists()
    ref=load(a.base/'prototypes.npz')
    shutil.copyfile(a.base/'prototypes.npz',a.out/'prototypes.npz')
    n=packs(ref,spec['training_normal'],'normal','train',6500,c)
    p=packs(ref,spec['training_attack'].values(),'attack','train',6500,c)
    g=packs(ref,spec['guard_train'].values(),'normal','all',7000,c)
    center=max(float(torch.quantile(b[-1],.99)) for b in g)
    # Bounds come exclusively from source model-training records.
    features=torch.cat([b[0] for b in n+p])
    low=torch.quantile(features,.001,dim=0)-.5
    high=torch.quantile(features,.999,dim=0)+.5
    np.savez_compressed(a.out/'support.npz',low=low.cpu().numpy(),high=high.cpu().numpy(),center=np.array(center))
    log={}
    for kind,(_,local,bilateral) in MODES.items():
        for seed in c['seeds']:
            torch.manual_seed(seed)
            m=net(kind,c)
            opt=torch.optim.AdamW(m.parameters(),lr=.001)
            losses=[]
            for epoch in range(c['epochs']):
                ep=[]
                for step in range(c['steps']):
                    # Stratified selection concentrates gradient-bearing queries near the boundary.
                    groups=n+p+g
                    sampled=[]
                    for b in groups:
                        eligible=torch.nonzero((b[-1]-center).abs()<c['width'],as_tuple=True)[0] if local else torch.arange(len(b[0]),device='cuda')
                        pool=eligible if len(eligible) else torch.arange(len(b[0]),device='cuda')
                        selected=pool[torch.randint(len(pool),(160,),device='cuda')]
                        sampled.append(tuple(v[selected] for v in b))
                    batch=tuple(torch.cat([b[i] for b in sampled]) for i in range(5))
                    delta,raw=m(*batch,center,local)
                    score=batch[-1]+delta
                    nn=160*len(n)
                    pp=nn+160*len(p)
                    active=(batch[-1]-center).abs()<c['width'] if local else torch.ones_like(score,dtype=torch.bool)
                    pos=score[nn:pp][active[nn:pp]]
                    neg=score[:nn][active[:nn]]
                    loss=delta.sum()*0
                    if len(pos) and len(neg):
                        if kind=='bce':
                            loss=.5*(F.softplus((neg-center)*3).mean()+F.softplus(-(pos-center)*3).mean())
                        else:
                            loss=F.softplus(3*(neg[:,None]-pos[None,:])).mean()
                    if bilateral:
                        loss=loss+12*delta.square().mean()+.4*raw.square().mean()
                    # Predictive auxiliary task uses only source normal training queries.
                    loss=loss+.03*super(LocalResidual,m).forward(*(v[:nn] for v in batch[:4]),loss=True)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
                    opt.step()
                    ep.append(loss.detach())
                losses.append(float(torch.stack(ep).mean()))
            assert np.isfinite(losses).all()
            key=f'{kind}_{seed}'
            torch.save(m.state_dict(),a.out/(key+'.pt'))
            log[key]=dict(loss=losses,parameters=sum(x.numel() for x in m.parameters()))
            print(key,losses[-1],flush=True)
    inputs=spec['training_normal']+list(spec['training_attack'].values())+list(spec['guard_train'].values())
    code=[Path(__file__),ROOT/'src/dlvae_icml/local_residual.py',ROOT/'configs/local_residual.json',
          ROOT/'scripts/run_anchor_residual.py',ROOT/'src/dlvae_icml/multiscale_vae.py']
    save(a.out/'fit.json',dict(config=c,spec=spec,parent=sha(a.base/'fit.json'),history=log,
        inputs={p:sha(Path(p)) for p in inputs},code={str(p.resolve().relative_to(ROOT)):sha(p) for p in code},
        artifacts={p.name:sha(p) for p in a.out.iterdir() if p.suffix in ('.npz','.pt')},
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))


class Scorer:
    def __init__(self,a,spec,c):
        f=json.loads((a.out/'fit.json').read_text())
        assert f['config']==c and f['spec']==spec
        assert all(sha(ROOT/k)==v for k,v in f['code'].items())
        assert all(sha(a.out/k)==v for k,v in f['artifacts'].items())
        assert all(sha(Path(k))==v for k,v in f['inputs'].items())
        self.c=c
        self.ref=load(a.out/'prototypes.npz')
        self.support=load(a.out/'support.npz')
        self.models={}
        for kind in MODES:
            group=[]
            for seed in c['seeds']:
                m=net(kind,c)
                m.load_state_dict(torch.load(a.out/f'{kind}_{seed}.pt',weights_only=True,map_location='cuda'))
                group.append(m.eval())
            self.models[kind]=group

    @torch.no_grad()
    def __call__(self,pack,center):
        p=device(self.ref,pack)
        x=p[0].cpu().numpy()
        bounds=self.support
        domain=((x>=bounds['low'])&(x<=bounds['high'])).all(1)
        available=p[2].flatten(1).any(1).cpu().numpy()
        base=p[-1].cpu().numpy()
        result={'knn':base}
        archive={}
        for kind,group in self.models.items():
            values=[]
            for m in group:
                vals=[m(*(v[i:i+4096] for v in p),center,MODES[kind][1])[0].cpu().numpy()
                      for i in range(0,len(x),4096)]
                values.append(np.concatenate(vals))
            delta=np.array(values)
            mean=delta.mean(0)
            confidence=(np.abs(mean)>self.c['confidence_std_multiple']*delta.std(0)+1e-4)
            confidence &= domain & available & ((np.abs(base-center)<self.c['width']) if MODES[kind][1] else True)
            result[kind]=base+np.where(confidence,mean,0)
            archive[kind]=delta
            archive[kind+'_accept']=confidence
            if kind=='liquid':
                result['no_fallback']=base+mean
        return result,archive


def seal_scope(model,paths,c):
    batches=[make_pack(p,'normal','all',15000,c) for p in paths.values()]
    # Anchor operating point establishes the neighborhood before correction calibration.
    preliminary=[model(p,float(model.support['center']))[0]['knn'] for p in batches]
    center=max(float(np.sort(v)[min(len(v)-1,int(np.ceil((len(v)+1)*(1-c['alpha'])))-1)]) for v in preliminary)
    values=[model(p,center)[0] for p in batches]
    cuts,_=prepare_fit(None,values,c['alpha'])
    return dict(center=center,paths={p:sha(Path(p)) for p in paths.values()},
                limits={scheme:{k:nullable(v) for k,v in lim.items()} for scheme,lim in cuts.items()}),values


def seal(a,spec,c):
    assert not (a.out/'seal.json').exists()
    model=Scorer(a,spec,c)
    source,cal=seal_scope(model,spec['calibration'],c)
    guard=[model(make_pack(p,'normal','all',15000,c),source['center'])[0] for p in spec['guard_validation'].values()]
    checks={k:max(abs(float(np.quantile(g[k],.99)-np.quantile(g['knn'],.99))) for g in guard)
            for k in MODES}
    enabled={k:v<=c['validation_max_absolute_tail_shift'] for k,v in checks.items()}
    scopes={'source':source}
    industry={p.stem:str(p) for p in sorted(Path('work/anchor_strict_data').glob('iiot_cal_*.npz'))}
    assert len(industry)==4
    scopes['industrial'],ic=seal_scope(model,industry,c)
    # Failed validation applies the identical fallback in calibration and deployment.
    all_cal={'source':cal,'industrial':ic}
    for scope,vals in all_cal.items():
        for g in vals:
            for k,active in enabled.items():
                if not active:
                    g[k]=g['knn']
        cuts,_=prepare_fit(None,vals,c['alpha'])
        scopes[scope]['limits']={s:{k:nullable(v) for k,v in lim.items()} for s,lim in cuts.items()}
    np.savez_compressed(a.out/'calibration.npz',**{f'{s}__{i}__{k}':v for s,groups in all_cal.items() for i,g in enumerate(groups) for k,v in g.items()})
    save(a.out/'seal.json',dict(model=sha(a.out/'fit.json'),checks=checks,enabled=enabled,scopes=scopes,
         calibration=sha(a.out/'calibration.npz'),guard_inputs={p:sha(Path(p)) for p in spec['guard_validation'].values()}))
    print('frozen',enabled,checks,flush=True)


def evaluate(a,spec,c):
    model=Scorer(a,spec,c)
    seal=json.loads((a.out/'seal.json').read_text())
    assert sha(a.out/'fit.json')==seal['model']
    jobs=dict(spec['tests'],iiot_udp='work/anchor_strict_data/iiot_udp_mixed.npz',
              iiot_fragment='work/anchor_fragment_ready/iiot_fragment_mixed.npz')
    save(a.out/'test_lock.json',dict(seal=sha(a.out/'seal.json'),inputs={k:sha(Path(v)) for k,v in jobs.items()}))
    results=[]
    diagnostics=[]
    for name,path in jobs.items():
        d=load(Path(path))
        ix=np.flatnonzero(d['benign']|d['attack'])
        scopes=['source','industrial'] if name.startswith('iiot') else ['source']
        for scope in scopes:
            rule=seal['scopes'][scope]
            chunks=[]
            diagnostics_chunks=[]
            for j in range(0,len(ix),35000):
                s,diag=model(prepared(d,ix[j:j+35000],1,c),rule['center'])
                chunks.append(s)
                diagnostics_chunks.append(diag)
            scores={k:np.concatenate([s[k] for s in chunks]) for k in chunks[0]}
            delta={k:np.concatenate([s[k] for s in diagnostics_chunks],axis=1 if diagnostics_chunks[0][k].ndim==2 else 0) for k in diagnostics_chunks[0]}
            for k,active in seal['enabled'].items():
                if not active:
                    scores[k]=scores['knn']
            np.savez_compressed(a.out/f'{name}_{scope}.npz',rows=ix,**scores,**{'diagnostic__'+k:v for k,v in delta.items()})
            mix=d.get('mixed',np.ones(len(d['attack']),bool))[ix]
            for k in MODES:
                eff=scores[k]-scores['knn']
                diagnostics.append(dict(site=name,scope=scope,method=k,n=int(mix.sum()),
                    accepted=float(delta[k+'_accept'][mix].mean()),enabled=seal['enabled'][k],
                    effective_changed=float((np.abs(eff[mix])>1e-6).mean()),
                    max_absolute=float(np.abs(eff[mix]).max()),saturated=float((np.abs(eff[mix])>=.99*c['cap']).mean()),
                    raw_saturated=float((np.abs(delta[k][:,mix])>=.99*c['cap']).mean())))
            y=d['attack'][ix]
            cap=d['capture'][ix]
            w=d.get('weight',np.ones(len(d['attack'])))[ix]
            coords=np.column_stack((cap,d['time'][ix]//60000000))
            for scheme,limits in rule['limits'].items():
                for group in [-1,*np.unique(cap)]:
                    take=mix if group==-1 else mix&(cap==group)
                    if not take.any() or np.unique(y[take]).size!=2:
                        continue
                    for method,threshold in limits.items():
                        pred=scores[method][take]>(threshold if threshold is not None else np.inf)
                        results.append(dict(site=name,scope=scope,policy=scheme,capture=int(group),method=method,threshold=threshold,
                             **metrics(y[take],pred,w[take],coords[take])))
            print(name,scope,len(ix),flush=True)
    save(a.out/'results.json',results)
    save(a.out/'diagnostics.json',diagnostics)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,default=Path('work/anchor_strict_manifest.json'))
    p.add_argument('--base',type=Path,default=Path('work/anchor_strict_run'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['fit','seal','evaluate'],required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    c=json.loads((ROOT/'configs/local_residual.json').read_text())
    spec=json.loads(a.manifest.read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    {'fit':fit,'seal':seal,'evaluate':evaluate}[a.stage](a,spec,c)


if __name__=='__main__':
    main()
