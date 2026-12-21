"""Train capture-balanced 1%-tail ranking and seal deployment cutoffs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from dlvae_icml.tail_rank import TailRankVAE, risk
from external_flow_validation import assess, save, sha
from run_distribution import descriptor, load, nullable, prepare_fit, sample, chrono
from run_multiscale import activity, distance, fit_scale, prepared, to_device


ROOT=Path(__file__).resolve().parents[1]
MODES={
 'tail_liquid': ('liquid','group',True,True),
 'tail_gru': ('gru','group',True,True),
 'pooled_tail': ('liquid','pooled',True,True),
 'bce': ('liquid','bce',True,True),
 'point_tail': ('liquid','group',False,True),
 'no_vae': ('liquid','group',True,False),
}


def net(kind,cfg):
    cell,_,context,_=MODES[kind]
    return TailRankVAE(14,cfg['scales_seconds'],cell,context).cuda()


def subset(d,select,q,cfg,cap):
    ix=sample(np.flatnonzero(select),cap)
    assert len(ix)>0
    return prepared(d,ix,q,cfg)


def build_training(a,cfg):
    negatives=[]
    positives=[]
    counts={}
    for name in cfg['source_train_days']+cfg['families']:
        d=load((a.data if name in cfg['source_train_days'] else a.source)/(name+'.npz'))
        normals=subset(d,d['benign'],1,cfg,7000)
        negatives.append(normals)
        counts[name]={'benign':len(normals[0])}
        if name in cfg['families']:
            attacks=subset(d,d['attack'],1,cfg,6500)
            positives.append(attacks)
            counts[name]['attack']=len(attacks[0])
    return negatives,positives,counts


def score_features(pack,cfg):
    _,hist,mask,qs=pack
    usable=mask & (np.array(cfg['scales_seconds'])[None,:,None] >= 4*qs[:,None,None])
    count=hist[...,-1]*usable
    return np.column_stack((count.reshape(len(count),-1), count.max(axis=2),
                            count.sum(axis=2)/np.maximum(1,usable.sum(axis=2))))


def fit(a,cfg):
    assert not (a.out/'weights.json').exists()
    negative,positive,counts=build_training(a,cfg)
    scale=fit_scale(np.concatenate([x[0] for x in negative]))
    ns=[to_device(x,scale,'point') for x in negative]
    ps=[to_device(x,scale,'point') for x in positive]
    nclip=(len(ns),cfg['negative_draw'])
    pclip=(len(ps),cfg['positive_draw'])
    nn=nclip[0]*nclip[1]
    history={}
    for name,(_,objective,_,aux) in MODES.items():
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            model=net(name,cfg)
            opt=torch.optim.AdamW(model.parameters(),lr=.002)
            losses=[]
            for _ in range(cfg['epochs']):
                epoch=[]
                for _ in range(cfg['steps']):
                    indices=[torch.randint(len(g[0]),(width,),device='cuda')
                             for groups,width in [(ns,nclip[1]),(ps,pclip[1])] for g in groups]
                    p=tuple(torch.cat([x[axis][ix] for x,ix in zip(ns+ps,indices)]) for axis in range(4))
                    opt.zero_grad(set_to_none=True)
                    result=model(*p,auxiliary=aux)
                    logits,ll=result if aux else (result,None)
                    loss=risk(logits[:nn].reshape(nclip),logits[nn:].reshape(pclip),cfg['budget'],objective)
                    if aux:
                        loss=loss+.10*ll[:nn].mean()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
                    opt.step()
                    epoch.append(loss.detach())
                losses.append(float(torch.stack(epoch).mean()))
            assert np.isfinite(losses).all()
            key=f'{name}_{seed}'
            torch.save(model.state_dict(),a.out/(key+'.pt'))
            history[key]=dict(loss=losses,n=sum(p.numel() for p in model.parameters()))
            print(key,losses[-1],flush=True)
    pre={}
    for label,groups in [('negative',negative),('positive',positive)]:
        pre[label]=np.concatenate([descriptor(p,scale)[::max(1,len(p[0])//400)][:400] for p in groups])
        pre[label+'_count']=np.concatenate([score_features(p,cfg) for p in groups])
    np.savez_compressed(a.out/'references.npz',center=scale[0],spread=scale[1],**pre)
    code=[Path(__file__),ROOT/'configs/tail_rank.json',ROOT/'src/dlvae_icml/tail_rank.py',
          ROOT/'src/dlvae_icml/multiscale_vae.py',ROOT/'src/dlvae_icml/calibration.py',
          ROOT/'scripts/run_distribution.py',ROOT/'scripts/run_multiscale.py',ROOT/'scripts/prepare_tail_sources.py']
    save(a.out/'weights.json',dict(protocol=cfg,n_source=counts,history=history,gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,cuda=torch.version.cuda,prior_inputs={name:sha((a.data if name in cfg['source_train_days']
          else a.source)/(name+'.npz')) for name in cfg['families']+cfg['source_train_days']},
        code={str(p.resolve().relative_to(ROOT)):sha(p) for p in code},
        files={p.name:sha(p) for p in a.out.iterdir() if p.suffix in ('.pt','.npz')}))


def verify(a,cfg):
    data=json.loads((a.out/'weights.json').read_text())
    assert cfg==data['protocol']
    assert all(sha(ROOT/k)==v for k,v in data['code'].items())
    assert all(sha(a.out/k)==v for k,v in data['files'].items())
    assert all(sha((a.data if k in cfg['source_train_days'] else a.source)/(k+'.npz'))==v
               for k,v in data['prior_inputs'].items())


class Scorer:
    def __init__(self,a,cfg):
        self.cfg=cfg
        self.references=load(a.out/'references.npz')
        self.scale=self.references['center'],self.references['spread']
        self.models={}
        for k in MODES:
            ens=[]
            for seed in cfg['seeds']:
                m=net(k,cfg)
                m.load_state_dict(torch.load(a.out/f'{k}_{seed}.pt',map_location='cuda',weights_only=True))
                ens.append(m.eval())
            self.models[k]=ens
        n,p=[self.references[k+'_count'] for k in ('negative','positive')]
        self.count=HistGradientBoostingClassifier(max_iter=55,max_leaf_nodes=12,l2_regularization=1.,random_state=71)
        self.count.fit(np.concatenate((n,p)),np.repeat([0,1],[len(n),len(p)]),
                       sample_weight=np.repeat([len(p)/len(n),1.],[len(n),len(p)]))

    @torch.no_grad()
    def __call__(self,pack):
        p=to_device(pack,self.scale,'point')
        def eval_model(m):
            return torch.cat([m(*(v[i:i+4096] for v in p)).cpu() for i in range(0,len(p[0]),4096)]).numpy()
        scores={key:np.stack([eval_model(m) for m in models]) for key,models in self.models.items()}
        ref=descriptor(pack,self.scale)
        n=distance(ref,self.references['negative'])
        attacks=distance(ref,self.references['positive'])
        scores['knn']=(n-attacks)[None]
        scores['knn_normal']=n[None]
        scores['count']=self.count.predict_proba(score_features(pack,self.cfg))[:,1][None]
        scores['raw_count']=activity(pack,self.cfg['scales_seconds'])[None]
        return scores


def lock(a,cfg):
    verify(a,cfg)
    scorer=Scorer(a,cfg)
    lock_path=a.out/'thresholds.json'
    assert not lock_path.exists()
    batches={}
    variants={}
    for name in cfg['source_cal_days']+cfg['cal_families']:
        f=(a.data if name in cfg['source_cal_days'] else a.source)/(name+'.npz')
        d=load(f)
        ix=sample(np.flatnonzero(d['benign']),15000)
        if len(ix)<199:
            continue
        val=scorer(prepared(d,ix,1,cfg))
        batches[name]=dict(n=len(ix),input=sha(f))
        variants[name]=val
    # The reused UDP-Lag development site gets a second policy from the previously declared prefix.
    udp=load(a.data/'udp_lag.npz')
    parts=np.array_split(chrono(udp,np.flatnonzero(udp['benign'] & udp['earlier'])),2)
    variants.update({f'udp_early_{i}':scorer(prepared(udp,ix,1,cfg)) for i,ix in enumerate(parts,1)})
    np.savez_compressed(a.out/'calibration_scores.npz',
        **{f'{group}__{k}':v for group,score in variants.items() for k,v in score.items()})
    def cut(groups):
        cals=[{k:v.mean(0) for k,v in variants[g].items()} for g in groups]
        c, raw=prepare_fit(None,cals,cfg['cal_alpha'])
        return dict(groups=list(groups),limits={p:{k:nullable(v) for k,v in t.items()} for p,t in c.items()},
                    by_group={k:[nullable(x) for x in v] for k,v in raw.items()})
    save(lock_path,dict(weights=sha(a.out/'weights.json'),scores=sha(a.out/'calibration_scores.npz'),
         batches=batches,source=cut(batches),udp_early=cut(['udp_early_1','udp_early_2']),stage='before external testing'))
    print('Locked source batches',batches,flush=True)


def test(a,cfg):
    verify(a,cfg)
    lock=json.loads((a.out/'thresholds.json').read_text())
    assert sha(a.out/'weights.json')==lock['weights'] and sha(a.out/'calibration_scores.npz')==lock['scores']
    scorer=Scorer(a,cfg)
    paths=[('udp_lag',a.data/'udp_lag.npz'),('normal_22',a.data/'22-02-2018.npz'),
           ('normal_28',a.data/'28-02-2018.npz')]
    if a.external:
        paths.append(('external',a.external))
    save(a.out/'test_manifest.json',dict(thresholds=sha(a.out/'thresholds.json'),
        inputs={name:sha(p) for name,p in paths}))
    summary=[]
    for name,path in paths:
        d=load(path)
        q=float(d.get('precision',np.array(1.)))
        keep=(d['benign']|d['attack'])
        if name=='udp_lag':
            keep &= ~d['earlier']
        if name.startswith('normal'):
            keep &= d['benign']
        ix=sample(np.flatnonzero(keep),30000 if name.startswith('normal') else 100000)
        scores=scorer(prepared(d,ix,q,cfg))
        np.savez_compressed(a.out/f'{name}_scores.npz',row=ix,**scores)
        y=d['attack'][ix]
        blocks=np.column_stack((d['capture'][ix],d['time'][ix]//300000000))
        folds={'all':np.ones(len(ix),bool)}
        if 'mixed' in d:
            folds['mixed']=d['mixed'][ix]
        scopes=['source','udp_early'] if name=='udp_lag' else ['source']
        for scope in scopes:
            for fold,keep in folds.items():
                if not keep.any():
                    continue
                for policy,cut in lock[scope]['limits'].items():
                    for method,threshold in cut.items():
                        s=scores[method].mean(0)[keep]
                        pred=s>(threshold if threshold is not None else np.inf)
                        label=y[keep]
                        base=dict(site=name,scope=scope,fold=fold,policy=policy,method=method,threshold=threshold)
                        if label.any() and (~label).any():
                            summary.append(dict(base,**assess(s,label,pred,blocks[keep])))
                        elif (~label).all():
                            summary.append(dict(base,benign=len(label),fp=int(pred.sum()),far=float(pred.mean())))
        print(name,len(ix),int(y.sum()),flush=True)
    save(a.out/'results.json',summary)


def main():
    p=argparse.ArgumentParser()
    for key in ('data','source','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--external',type=Path)
    p.add_argument('--stage',choices=['fit','lock','test'],required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads((ROOT/'configs/tail_rank.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    {'fit':fit,'lock':lock,'test':test}[a.stage](a,cfg)


if __name__=='__main__':
    main()
