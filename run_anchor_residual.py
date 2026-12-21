"""Fit a supervised kNN anchor and freeze guarded residuals without test labels."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import beta

from dlvae_icml.anchor_residual import AnchoredResidualVAE, anchored_objective
from external_flow_validation import save,sha
from run_distribution import descriptor, load, nullable, prepare_fit, sample, chrono
from run_multiscale import distance, fit_scale, prepared, to_device, gpu


ROOT=Path(__file__).resolve().parents[1]
MODES={'liquid':('liquid','guarded',True), 'gru':('gru','guarded',True),
       'bce':('liquid','bce',True), 'unconstrained':('liquid','unconstrained',True),
       'no_vae':('liquid','guarded',False)}


def selection(d,role,part):
    flag=d['benign'] if role=='normal' else d['attack']
    if part=='all':
        return np.flatnonzero(flag)
    groups=np.unique(d['capture'])
    if len(groups)>1:
        return np.flatnonzero(flag & ((d['capture']==groups[0]) if part=='prototype' else (d['capture']!=groups[0])))
    # Single-capture sources reserve a chronological prefix, with a one-bin embargo.
    order=chrono(d,np.flatnonzero(flag))
    border=d['time'][order[len(order)//3]]
    return order[d['time'][order]<border] if part=='prototype' else order[d['time'][order]>=border+300000000]


def make_pack(path,role,part,cap,cfg):
    d=load(Path(path))
    ix=sample(selection(d,role,part),cap)
    assert len(ix)>0,(path,role,part)
    return prepared(d,ix,float(d.get('precision',cfg['clock_seconds'])),cfg)


def raw_anchor(ref,pack):
    vector=descriptor(pack,(ref['center'],ref['spread']))
    dn=distance(vector,ref['normal'])
    da=distance(vector,ref['attack'])
    return np.log1p(dn)-np.log1p(da)


def anchor(ref,pack):
    return ((raw_anchor(ref,pack)-ref['anchor_center'])/ref['anchor_scale']).astype('f')


def net(kind,cfg):
    return AnchoredResidualVAE(cfg['scales_seconds'],MODES[kind][0],cfg['cap']).cuda()


def device(ref,pack):
    return (*to_device(pack,(ref['center'],ref['spread']),'point'),gpu(anchor(ref,pack)))


def prototype(spec,cfg):
    ns=[make_pack(path,'normal','prototype',900,cfg) for path in spec['training_normal']]
    ps=[make_pack(path,'attack','prototype',1200,cfg) for path in spec['training_attack'].values()]
    scale=fit_scale(np.concatenate([p[0] for p in ns]))
    ref=dict(center=scale[0],spread=scale[1],
        normal=np.concatenate([descriptor(p,scale) for p in ns]),
        attack=np.concatenate([descriptor(p,scale) for p in ps]))
    median,hi=np.quantile(np.concatenate([raw_anchor(ref,p) for p in ns]),[.5,.90])
    ref['anchor_center']=np.array(median)
    ref['anchor_scale']=np.array(max(hi-median,.06))
    return ref


def build_fit(a,spec,cfg):
    inputs=spec['training_normal']+list(spec['training_attack'].values())+list(spec['guard_train'].values())
    assert not set(spec['tests'].values()) & set(inputs)
    assert not set(spec['calibration'].values()) & set(inputs)
    assert spec['held_family'] not in spec['training_attack']
    ref=prototype(spec,cfg)
    np.savez_compressed(a.out/'prototypes.npz',**ref)
    negative=[device(ref,make_pack(p,'normal','train',4800,cfg)) for p in spec['training_normal']]
    positive=[device(ref,make_pack(p,'attack','train',4800,cfg)) for p in spec['training_attack'].values()]
    guards=[device(ref,make_pack(p,'normal','all',6000,cfg)) for p in spec['guard_train'].values()]
    shape_n=(len(negative),cfg['negative_draw'])
    shape_p=(len(positive),cfg['positive_draw'])
    half=shape_n[0]*shape_n[1]
    on=half+shape_p[0]*shape_p[1]
    losses={}
    for kind,(_,objective,aux) in MODES.items():
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            model=net(kind,cfg)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            history=[]
            for _ in range(cfg['epochs']):
                ep=[]
                for _ in range(cfg['steps']):
                    groups=negative+positive+guards
                    widths=[shape_n[1]]*len(negative)+[shape_p[1]]*len(positive)+[shape_n[1]]*len(guards)
                    indices=[torch.randint(len(g[0]),(w,),device='cuda') for g,w in zip(groups,widths)]
                    p=tuple(torch.cat([g[i][j] for g,j in zip(groups,indices)]) for i in range(5))
                    opt.zero_grad(set_to_none=True)
                    s=model.score(*p)
                    obj=anchored_objective(s[:half].reshape(shape_n),s[half:on].reshape(shape_p),
                          s[on:].reshape(len(guards),-1),p[-1][on:].reshape(len(guards),-1),cfg['budget'],objective)
                    if aux:
                        obj=obj+.06*model(*(v[:half] for v in p[:4]),loss=True)
                    obj.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
                    opt.step()
                    ep.append(obj.detach())
                history.append(float(torch.stack(ep).mean()))
            assert np.isfinite(history).all()
            key=f'{kind}_{seed}'
            torch.save(model.state_dict(),a.out/(key+'.pt'))
            print(key,history[-1],flush=True)
            losses[key]=dict(losses=history,parameters=sum(p.numel() for p in model.parameters()))
    code=[Path(__file__),ROOT/'src/dlvae_icml/anchor_residual.py',ROOT/'src/dlvae_icml/multiscale_vae.py',
          ROOT/'src/dlvae_icml/tail_rank.py',ROOT/'configs/anchor_residual.json',
          ROOT/'scripts/run_distribution.py',ROOT/'scripts/run_multiscale.py']
    save(a.out/'fit.json',dict(design=spec,config=cfg,code={str(p.resolve().relative_to(ROOT)):sha(p) for p in code},
          artifacts={p.name:sha(p) for p in a.out.iterdir() if p.suffix in ['.pt','.npz']},
          training_inputs={p:sha(Path(p)) for p in inputs},losses=losses,gpu=torch.cuda.get_device_name(),
          torch=torch.__version__,cuda=torch.version.cuda))


class Scorer:
    def __init__(self,a,spec,cfg):
        self.ref=load(a.out/'prototypes.npz')
        fit=json.loads((a.out/'fit.json').read_text())
        assert fit['config']==cfg
        assert fit['design']==spec
        assert all(sha(ROOT/k)==v for k,v in fit['code'].items())
        assert all(sha(a.out/k)==v for k,v in fit['artifacts'].items())
        self.models={}
        for kind in MODES:
            self.models[kind]=[]
            for seed in cfg['seeds']:
                m=net(kind,cfg)
                m.load_state_dict(torch.load(a.out/f'{kind}_{seed}.pt',map_location='cuda',weights_only=True))
                self.models[kind].append(m.eval())

    @torch.no_grad()
    def __call__(self,pack):
        p=device(self.ref,pack)
        def run(m):
            return torch.cat([m.score(*(v[i:i+4096] for v in p)).cpu() for i in range(0,len(p[0]),4096)]).numpy()
        return dict({kind:np.stack([run(m) for m in group]) for kind,group in self.models.items()},
                    knn=p[-1].cpu().numpy()[None])


def means(scores):
    return {k:v.mean(0) for k,v in scores.items()}


def score_batches(scorer,inputs,cfg):
    return {name:means(scorer(make_pack(path,'normal','all',15000,cfg))) for name,path in inputs.items()}


def seal(a,spec,cfg):
    assert not (a.out/'sealed.json').exists()
    scorer=Scorer(a,spec,cfg)
    guard=score_batches(scorer,spec['guard_validation'],cfg)
    limits={}
    gates={}
    for method in ('liquid','gru'):
        moves={k:float(np.quantile(v[method],1-cfg['budget'])-np.quantile(v['knn'],1-cfg['budget']))
               for k,v in guard.items()}
        gates[method]=dict(enabled=max(moves.values())<=cfg['guard_quantile_increase'],tail_delta=moves)
    sets={'source':spec['calibration'],**spec.get('site_calibration',{})}
    scores={}
    for scope,items in sets.items():
        batches=score_batches(scorer,items,cfg)
        for k,v in batches.items():
            for method in gates:
                v['sealed_'+method]=v[method] if gates[method]['enabled'] else v['knn']
            scores.update({f'{scope}__{k}__{model}':values for model,values in v.items()})
        cuts,_=prepare_fit(None,list(batches.values()),cfg['alpha'])
        limits[scope]={p:{k:nullable(v) for k,v in c.items()} for p,c in cuts.items()}
    np.savez_compressed(a.out/'calibration_ledgers.npz',**scores)
    save(a.out/'sealed.json',dict(model=sha(a.out/'fit.json'),gates=gates,limits=limits,
        batches=sets,calibration_hashes={path:sha(Path(path)) for batch in sets.values() for path in batch.values()},
        guard_hashes={p:sha(Path(p)) for p in spec['guard_validation'].values()},
        scores=sha(a.out/'calibration_ledgers.npz'),selection='score changes measured before any held-family or target scoring'))
    print('gates',gates,flush=True)


def exact(k,n):
    if not n:
        return [None,None]
    return [float(beta.ppf(.025,k,n-k+1)) if k else 0.,
            float(beta.ppf(.975,k+1,n-k)) if k<n else 1.]


def block_interval(pred,keep,blocks):
    n=int(blocks.max())+1
    valid=np.bincount(blocks,weights=keep,minlength=n)
    if np.count_nonzero(valid)<5:
        return None
    hits=np.bincount(blocks,weights=pred&keep,minlength=n)
    reps=np.random.default_rng(77).multinomial(n,np.full(n,1/n),size=1200)
    den=reps@valid
    return np.quantile((reps@hits)[den>0]/den[den>0],[.025,.975]).tolist()


def metrics(y,p,w,coordinates):
    _,block=np.unique(coordinates,axis=0,return_inverse=True)
    fp,tp=int((p&~y).sum()),int((p&y).sum())
    neg,pos=int((~y).sum()),int(y.sum())
    far,rec=fp/neg,tp/pos
    return dict(fp=fp,tp=tp,negative=neg,positive=pos,far=far,recall=rec,
                budget_recall=rec if far<=.01 else None,far_exact=exact(fp,neg),recall_exact=exact(tp,pos),
                far_block=block_interval(p,~y,block),recall_block=block_interval(p,y,block),
                weighted_recall=float(w[p&y].sum()/w[y].sum()),minute_blocks=int(block.max())+1)


def evaluate(a,spec,cfg):
    scorer=Scorer(a,spec,cfg)
    sealed=json.loads((a.out/'sealed.json').read_text())
    assert sha(a.out/'fit.json')==sealed['model']
    assert sha(a.out/'calibration_ledgers.npz')==sealed['scores']
    tests=dict(spec['tests'])
    tests.update({name:str(path) for name,path in a.extra})
    save(a.out/'evaluation_manifest.json',dict(seal=sha(a.out/'sealed.json'),tests={k:sha(Path(v)) for k,v in tests.items()}))
    rows=[]
    for name,path in tests.items():
        d=load(Path(path))
        flag=d['attack']|d['benign']
        if 'earlier' in d:
            flag &= ~d['earlier']
        ix=np.flatnonzero(flag)
        chunks=[]
        for start in range(0,len(ix),40000):
            chunks.append(scorer(prepared(d,ix[start:start+40000],float(d.get('precision',1.)),cfg)))
        scores={m:np.concatenate([q[m] for q in chunks],axis=1) for m in chunks[0]}
        for m,g in sealed['gates'].items():
            scores['sealed_'+m]=scores[m] if g['enabled'] else scores['knn']
        np.savez_compressed(a.out/f'{name}_scores.npz',rows=ix,**scores)
        label=d['attack'][ix]
        w=d.get('weight',np.ones(len(d['attack'])))[ix]
        cap=d['capture'][ix]
        coord=np.column_stack((cap,d['time'][ix]//60000000))
        belongs=d['mixed'][ix] if 'mixed' in d else np.ones(len(ix),bool)
        variants=['source',name] if name in sealed['limits'] else ['source']
        for scope in variants:
            for policy,cuts in sealed['limits'][scope].items():
                for group in [-1,*np.unique(cap)]:
                    chosen=belongs if group==-1 else (belongs&(cap==group))
                    if not chosen.any() or np.unique(label[chosen]).size!=2:
                        continue
                    for model,t in cuts.items():
                        pred=scores[model].mean(0)[chosen]>(t if t is not None else np.inf)
                        rows.append(dict(site=name,capture=int(group),scope=scope,policy=policy,method=model,cutoff=t,
                            **metrics(label[chosen],pred,w[chosen],coord[chosen])))
        print(name,len(ix),flush=True)
    save(a.out/'results.json',rows)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--stage',choices=['fit','seal','evaluate'],required=True)
    p.add_argument('--extra',nargs=2,action='append',default=[])
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((ROOT/'configs/anchor_residual.json').read_text())
    spec=json.loads(a.manifest.read_text())
    assert torch.cuda.is_available()
    {'fit':build_fit,'seal':seal,'evaluate':evaluate}[a.stage](a,spec,cfg)


if __name__=='__main__':
    main()
