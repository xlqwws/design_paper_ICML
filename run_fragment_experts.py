"""Fit capture-disjoint fragment specialists and replay only frozen decision policies."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from dlvae_icml.fragment_experts import FragmentExperts
from external_flow_validation import save,sha
from run_anchor_residual import ROOT,anchor,exact,metrics
from run_distribution import load,nullable,prepare_fit,sample
from run_multiscale import fit_scale,gpu,prepared,to_device


CONFIG=dict(scales_seconds=[2,10,60,300],history_bins=4,seeds=[11,22,33],
            epochs=7,steps=34,regional_fragment_share=.05,alpha=.005)
KINDS=('liquid','gru','point')
TRAIN=('source_udp','normal_reference','icmp_fragment_source')
TEST=('industrial_replay','new_normal_test','new_consumer')


def net(kind):
    return FragmentExperts(CONFIG['scales_seconds'],kind).cuda()


def load_data(base,name):
    return load(base/(name+'.npz'))


def pack(d,ix,scale):
    merged=dict(d,x=np.column_stack((d['x'],d['protocol'])))
    return to_device(prepared(merged,ix,1.,CONFIG),scale,'point')


def descriptors(p):
    x,h,m,_=p
    valid=m.flatten(1).unsqueeze(-1)
    h=h.flatten(1,2)
    m=valid.sum(1).clamp_min(1)
    avg=(h*valid).sum(1)/m
    return torch.cat((x, .5*avg),1)


def fitting(a):
    inp={name:load_data(a.data,name) for name in TRAIN}
    src,normal,icmp=[inp[k] for k in TRAIN]
    scale=fit_scale(np.concatenate([np.column_stack((d['x'],d['protocol']))[sample(np.flatnonzero(d['benign']),4000)]
                                    for d in inp.values()]))
    # Normal rare-event examples are oversampled uniformly, so every observed
    # record receives the same weight without creating synthetic conversations.
    filters=[(src,src['benign'],5500),(src,src['attack'],5500),
             (normal,normal['benign']&(normal['protocol'][:,0]>0),500),
             (icmp,icmp['attack']&(icmp['protocol'][:,0]>0),2500)]
    groups=[pack(d,sample(np.flatnonzero(f),n),scale) for d,f,n in filters]
    assert len(groups[2][0])==4 and len(groups[3][0])>=100
    np.savez_compressed(a.out/'support.npz',center=scale[0],spread=scale[1],
        negative=descriptors(groups[2]).cpu().numpy(),positive=descriptors(groups[3]).cpu().numpy())
    history={}
    for kind in KINDS:
        for seed in CONFIG['seeds']:
            torch.manual_seed(seed)
            model=net(kind)
            opt=torch.optim.AdamW(model.parameters(),lr=.0015)
            losses=[]
            for _ in range(CONFIG['epochs']):
                ep=[]
                for _ in range(CONFIG['steps']):
                    indices=[torch.randint(len(g[0]),(96,),device='cuda') for g in groups]
                    batch=tuple(torch.cat([g[k][ix] for g,ix in zip(groups,indices)]) for k in range(4))
                    ordinary,frag=model(*batch)
                    loss=(F.softplus(ordinary[:96]).mean()+F.softplus(-ordinary[96:192]).mean()
                         +F.softplus(frag[192:288]).mean()+F.softplus(-frag[288:]).mean())*.25
                    loss=loss+.035*super(FragmentExperts,model).forward(*(v[:96] for v in batch),loss=True)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(),4.)
                    opt.step()
                    ep.append(loss.detach())
                losses.append(float(torch.stack(ep).mean()))
            assert np.isfinite(losses).all()
            name=f'{kind}_{seed}'
            torch.save(model.state_dict(),a.out/(name+'.pt'))
            history[name]=dict(loss=losses,parameters=sum(p.numel() for p in model.parameters()))
            print(name,losses[-1],flush=True)
    save(a.out/'fit.json',dict(config=CONFIG,history=history,counts=[len(g[0]) for g in groups],
        inputs={n:sha(a.data/(n+'.npz')) for n in TRAIN},
        code={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__).resolve(),
             ROOT/'src/dlvae_icml/fragment_experts.py',ROOT/'scripts/prepare_fragment_experts.py']},
        artifacts={p.name:sha(p) for p in a.out.iterdir() if p.suffix in ('.npz','.pt')},
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))


class Scorer:
    def __init__(self,a):
        fit=json.loads((a.out/'fit.json').read_text())
        assert fit['config']==CONFIG
        assert all(sha(ROOT/k)==v for k,v in fit['code'].items())
        assert all(sha(a.out/k)==v for k,v in fit['artifacts'].items())
        assert all(sha(a.data/(k+'.npz'))==v for k,v in fit['inputs'].items())
        ref=load(a.out/'support.npz')
        self.scale=ref['center'],ref['spread']
        self.neg,self.pos=gpu(ref['negative']),gpu(ref['positive'])
        self.anchor=load(a.anchor/'prototypes.npz')
        self.models={}
        for k in KINDS:
            self.models[k]=[]
            for seed in CONFIG['seeds']:
                m=net(k)
                m.load_state_dict(torch.load(a.out/f'{k}_{seed}.pt',weights_only=True,map_location='cuda'))
                self.models[k].append(m.eval())

    @torch.no_grad()
    def __call__(self,d,ix):
        model_input=pack(d,ix,self.scale)
        scoring=prepared(d,ix,1.,CONFIG)
        scores={'anchor':anchor(self.anchor,scoring)}
        for k,models in self.models.items():
            pair=[]
            for m in models:
                batches=[torch.column_stack(m(*(v[j:j+4096] for v in model_input))).cpu().numpy()
                         for j in range(0,len(ix),4096)]
                pair.append(np.concatenate(batches))
            s=np.mean(pair,axis=0)
            scores[k+'_ordinary']=s[:,0]
            scores[k+'_fragment']=s[:,1]
        v=descriptors(model_input)
        scores['fragment_knn']=torch.cat([
             torch.cdist(q,self.neg).min(1).values-torch.cdist(q,self.pos).min(1).values
             for q in v.split(2048)]).cpu().numpy()
        scores['observed']=d['protocol'][ix,0]
        scores['regional']=np.max(d['protocol'][ix,3:5],axis=1)
        return scores


def seal(a):
    model=Scorer(a)
    groups={'industrial':sorted(a.data.glob('iiot_cal_*.npz')),
            'consumer':[a.data/'consumer_cal.npz']}
    previous=json.loads((a.previous/'seal.json').read_text())
    stages={}
    ledger={}
    train_ids={n for key in TRAIN for n in json.loads((a.data/(key+'.json')).read_text())['capture_ids']}
    for scope,paths in groups.items():
        batches=[]
        for i,p in enumerate(paths):
            source=json.loads(p.with_suffix('.json').read_text())
            assert not train_ids.intersection(source['capture_ids'])
            d=load(p)
            v=model(d,sample(np.flatnonzero(d['benign']),16000))
            masked={k:np.where(v['observed']>0,v[k],-1e6) if k.endswith('_fragment') or k=='fragment_knn' else v[k]
                    for k in ['anchor','fragment_knn',*[k+'_'+j for k in KINDS for j in ('ordinary','fragment')]]}
            batches.append(masked)
            ledger.update({f'{scope}__{i}__{k}':x for k,x in masked.items()})
        cuts,_=prepare_fit(None,batches,CONFIG['alpha'])
        # Positive log odds are required even when every calibration record is unfragmented.
        t={k:nullable(max(0.,v) if k.endswith('_fragment') or k=='fragment_knn' else v)
           for k,v in cuts['worst_batch'].items()}
        if scope=='industrial':
            t['anchor']=previous['scopes']['industrial']['limits']['worst_batch']['knn']
        stages[scope]=dict(thresholds=t,inputs={str(p):sha(p) for p in paths})
    np.savez_compressed(a.out/'calibration.npz',**ledger)
    save(a.out/'seal.json',dict(fit=sha(a.out/'fit.json'),prior=sha(a.previous/'seal.json'),policies=stages,
         train_captures=sorted(train_ids),calibration=sha(a.out/'calibration.npz')))
    print('Policies sealed before scoring held captures',flush=True)


def decisions(s,cuts,base):
    observed=s['observed']>0
    active=s['regional']>=CONFIG['regional_fragment_share']
    pred={'anchor':base,'direct':base|observed,'fragment_knn':np.where(observed,s['fragment_knn']>cuts['fragment_knn'],base)}
    for k in KINDS:
        strong=s[k+'_ordinary']>(cuts[k+'_ordinary'] if cuts[k+'_ordinary'] is not None else np.inf)
        cut=cuts[k+'_fragment']
        specialist=observed&(s[k+'_fragment']>(cut if cut is not None else np.inf))
        pred[k]=np.where(observed,specialist,base&(~active|strong))
        if k=='liquid':
            pred['liquid_no_gate']=np.where(observed,specialist,base)
            pred['liquid_or']=base|specialist
            pred['rule_gate']=observed|(base&~active)
    return pred


def score_rows(d,ix,pred,name,scope):
    y=d['attack'][ix]
    capture=d['capture'][ix]
    fragment=d['protocol'][ix,0]>0
    keys=np.column_stack((capture,d['time'][ix]//60000000))
    rows=[]
    # Natural normal fragment records can fall outside exact attack minutes.
    for view,selected in [('all',np.ones(len(ix),bool)),('mixed',d['mixed'][ix]),('fragment',fragment)]:
        for group in [-1,*np.unique(capture)]:
            use=selected if group==-1 else selected&(capture==group)
            if not use.any():
                continue
            for k,p in pred.items():
                yes=y[use]
                alarm=p[use]
                if np.unique(yes).size==2:
                    result=metrics(yes,alarm,d['weight'][ix][use],keys[use])
                else:
                    positives=int(yes.sum())
                    negatives=int((~yes).sum())
                    tp=int((alarm&yes).sum())
                    fp=int((alarm&~yes).sum())
                    result=dict(tp=tp,fp=fp,positive=positives,negative=negatives,
                         far=fp/negatives if negatives else None,recall=tp/positives if positives else None,
                         far_exact=exact(fp,negatives),recall_exact=exact(tp,positives),
                         far_block=None,recall_block=None,budget_recall=None)
                rows.append(dict(site=name,scope=scope,view=view,capture=int(group),method=k,**result))
    return rows


def evaluate(a):
    model=Scorer(a)
    seal=json.loads((a.out/'seal.json').read_text())
    assert seal['fit']==sha(a.out/'fit.json') and seal['calibration']==sha(a.out/'calibration.npz')
    assert seal['prior']==sha(a.previous/'seal.json')
    save(a.out/'test_lock.json',dict(seal=sha(a.out/'seal.json'),inputs={k:sha(a.data/(k+'.npz')) for k in TEST}))
    output=[]
    for name in TEST:
        d=load_data(a.data,name)
        meta=json.loads((a.data/(name+'.json')).read_text())
        assert not set(meta['capture_ids']).intersection(seal['train_captures'])
        scope='consumer' if name=='new_consumer' else 'industrial'
        policy=seal['policies'][scope]
        calibration={key for p in policy['inputs'] for key in json.loads(Path(p).with_suffix('.json').read_text())['capture_ids']}
        assert not set(meta['capture_ids']).intersection(calibration)
        ix=np.flatnonzero(d['benign']|d['attack'])
        chunks=[model(d,ix[j:j+40000]) for j in range(0,len(ix),40000)]
        scores={k:np.concatenate([p[k] for p in chunks]) for k in chunks[0]}
        cut=policy['thresholds']
        base=scores['anchor']>(cut['anchor'] if cut['anchor'] is not None else np.inf)
        pred=decisions(scores,cut,base)
        if name=='industrial_replay':
            old=load(a.protocol/'iiot_fragment_mixed_industrial_incumbent.npz')
            np.testing.assert_array_equal(old['rows'],ix)
            pred['previous_dlv']=old['liquid']
        np.savez_compressed(a.out/(name+'.npz'),rows=ix,**scores,**{'alarm__'+k:v for k,v in pred.items()})
        output+=score_rows(d,ix,pred,name,scope)
        print(name,len(ix),int((d['benign'][ix]&(scores['observed']>0)).sum()),flush=True)
    save(a.out/'results.json',output)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=['fit','seal','evaluate'],required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--data',type=Path,default=Path('work/fragment_expert_data'))
    p.add_argument('--anchor',type=Path,default=Path('work/anchor_strict_run'))
    p.add_argument('--previous',type=Path,default=Path('work/local_run'))
    p.add_argument('--protocol',type=Path,default=Path('work/protocol_run'))
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    {'fit':fitting,'seal':seal,'evaluate':evaluate}[a.stage](a)


if __name__=='__main__':
    main()
