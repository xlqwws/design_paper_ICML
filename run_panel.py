"""Reproducible panel runner. Each completed job is marked by its own manifest."""
import argparse,sys,time,json,hashlib,platform,copy,traceback
from pathlib import Path
import numpy as np
import torch
import sklearn
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from dlvae_icml.panel import build,save_split
from dlvae_icml.guarded import make_model

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf8')

@torch.no_grad()
def predict(model,x):
    outs={}
    for batch in x.split(4096):
        for key,v in model(batch).items(): outs.setdefault(key,[]).append(v)
    return {k:torch.cat(v).cpu().numpy().astype('d') for k,v in outs.items()}

def train(kind,data,seed,cfg):
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    x,v=data['fit'],data['val']
    model=make_model(kind,x.shape[-1]//2,cfg).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=1e-5)
    best=float('inf'); hist=[]
    start=time.perf_counter()
    for epoch in range(cfg['epochs']):
        model.train()
        losses=[]
        for idx in torch.randperm(len(x),device=x.device).split(cfg['batch']):
            loss=model(x[idx],True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step()
            losses.append(loss.detach()*len(idx))
        model.eval()
        val=float(predict(model,v)[kind].mean())
        hist.append([float(sum(losses)/len(x)),val])
        if not np.isfinite(hist[-1]).all(): raise FloatingPointError(kind)
        if val<best-1e-5:
            best=val; best_epoch=epoch; state=copy.deepcopy(model.state_dict())
        if epoch-best_epoch>=cfg['patience']: break
    model.load_state_dict(state)
    torch.cuda.synchronize()
    return model,dict(train_seconds=time.perf_counter()-start,best_epoch=best_epoch+1,loss_val=hist,
                  parameters=sum(p.numel() for p in model.parameters()),peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20)

def stress(x,name):
    q=x.clone()
    g=torch.Generator(device=x.device).manual_seed(2027)
    if name=='repeat': q[:,:-1]=x[:,[-1]]
    elif name=='swap': q[:,:-1]=x[torch.randperm(len(x),device=x.device,generator=g),:-1]
    elif name=='reverse': q[:,:-1]=x[:,:-1].flip(1)
    elif name.startswith('missing'):
        y,m=q.chunk(2,-1)
        keep=torch.rand(y.shape,device=x.device,generator=g)>=int(name[7:])/100
        # Preserve one observed coordinate per record even at high missingness.
        none=(keep*m).sum(-1)==0
        keep.scatter_(-1,m.argmax(-1,keepdim=True),none.unsqueeze(-1)|keep.gather(-1,m.argmax(-1,keepdim=True)))
        q=torch.cat([y*keep,m*keep],-1)
    elif name=='noise':
        y,m=q.chunk(2,-1)
        q=torch.cat([(y+.15*torch.randn(y.shape,device=x.device,generator=g))*m,m],-1)
    else: raise KeyError(name)
    return q

@torch.no_grad()
def profile(model,x):
    out={}
    for w in [1,4,8,16,32]:
        a=x[:256].repeat(1,4,1)[:,-w:].contiguous()
        model(a);torch.cuda.synchronize()
        times=[]
        for _ in range(30):
            start=time.perf_counter()
            model(a);torch.cuda.synchronize()
            times.append(1000*(time.perf_counter()-start))
        out[w]=dict(p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),windows_sec=len(a)*1000/np.mean(times))
    return out

def classical(kind,parts,seed):
    x=parts['fit'][:,-1]
    if kind=='pca':
        pca=PCA(n_components=min(16,max(1,x.shape[1]//4)),svd_solver='full').fit(x)
        fn=lambda a: np.mean((a-pca.inverse_transform(pca.transform(a)))**2,axis=1)
    elif kind=='iforest':
        clf=IsolationForest(n_estimators=150,random_state=seed,n_jobs=2).fit(x)
        fn=lambda a: -clf.score_samples(a)
    elif kind=='ocsvm':
        clf=OneClassSVM(nu=.01,gamma='scale').fit(x)
        fn=lambda a: -clf.decision_function(a)
    elif kind in ('knn','lof'):
        # Exact pairwise distances on GPU in bounded batches.
        ref=torch.tensor(x,device='cuda')
        def dist(a,k):
            vals=[];ids=[]
            for b in torch.as_tensor(a,device='cuda').split(1024):
                d,j=torch.cdist(b,ref).topk(k,largest=False)
                vals.append(d);ids.append(j)
            return torch.cat(vals),torch.cat(ids)
        if kind=='lof':
            tr,nn=dist(x,21)
            kth=tr[:,-1]
            lrd=1/(torch.maximum(tr[:,1:],kth[nn[:,1:]]).mean(1)+1e-6)
        def fn(a):
            d,i=dist(a,20)
            if kind=='knn': return d[:,-1].cpu().numpy()
            return (lrd[i].mean(1)*(torch.maximum(d,kth[i]).mean(1)+1e-6)).cpu().numpy()
    elif kind=='ecdf':
        ref=np.sort(x[:,:x.shape[1]//2],axis=0)
        def fn(a):
            vals=[]
            for j,r in enumerate(ref.T):
                left=r.searchsorted(a[:,j],side='right')
                right=len(r)-r.searchsorted(a[:,j],side='left')
                vals.append(-np.log(np.minimum(1,2*(1+np.minimum(left,right))/(1+len(r)))))
            return np.mean(vals,axis=0)
    else: raise KeyError(kind)
    return {part+'__'+kind:fn(a[:,-1]) for part,a in parts.items() if part in ['cal','test','src_cal']}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel',required=True,type=Path);ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--config',type=Path,default=ROOT/'configs'/'panel.json')
    ap.add_argument('--mode',choices=['deep','classical'],default='deep')
    args=ap.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    cfg=json.loads(args.config.read_text())
    assert torch.cuda.is_available()
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    files=[Path(__file__),ROOT/'src/dlvae_icml/guarded.py',ROOT/'src/dlvae_icml/panel.py',args.config,ROOT/'scripts/prepare_panel.py']+sorted(args.panel.glob('*.json'))
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest=out/('run_'+args.mode+'.json')
    if manifest.exists(): assert json.loads(manifest.read_text())['hashes']==hashes,'Use a new output for a changed experiment'
    dump(manifest,dict(config=cfg,hashes=hashes,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                       cudnn=torch.backends.cudnn.version(),gpu=torch.cuda.get_device_name(),platform=platform.platform(),
                       numpy=np.__version__,sklearn=sklearn.__version__))
    for source,targets in cfg['sources'].items():
        jobs={}
        for target in targets:
            parts,meta=build(args.panel,source.replace('packet',''),target,'packet' in source)
            directory=out/(source+'-'+target)
            if args.mode=='deep' or not (directory/'split.npz').exists(): save_split(parts,meta,directory)
            jobs[target]={k:v['x'] for k,v in parts.items()}
            print(source,target,meta['audit']['test'],flush=True)
        base=jobs[targets[0]]
        if args.mode=='deep':
            gpu={k:torch.as_tensor(a,device='cuda') for k,a in base.items() if k in ('fit','val')}
        kinds=cfg['models'] if args.mode=='deep' else cfg['classical']
        for kind in kinds:
            for seed in cfg['seeds'] if kind in cfg['models']+['iforest'] else [cfg['seeds'][0]]:
                name=kind+'_'+str(seed)
                saved=out/source; saved.mkdir(exist_ok=True)
                done=saved/(name+'.json')
                if done.exists() and all((out/(source+'-'+t)/(name+'.npz')).exists() for t in targets):continue
                tic=time.perf_counter(); meta={}
                if args.mode=='deep':
                    model,meta=train(kind,gpu,seed,cfg)
                    torch.save(model.state_dict(),saved/(name+'.pt'))
                for target,arrays in jobs.items():
                    if args.mode=='deep':
                        scores={}
                        for part in ('src_cal','cal','test'):
                            xx=torch.as_tensor(arrays[part],device='cuda')
                            scores.update({part+'__'+k:v for k,v in predict(model,xx).items()})
                        if target==source and kind in ['liquid','gru','aced','legacy']:
                            for s in cfg['stress']:
                                scores.update({s+'__'+k:v for k,v in predict(model,stress(xx,s)).items() if k in (kind,'uncapped','null','average')})
                        if target==source and kind=='liquid' and seed==cfg['seeds'][0]:
                            meta['profile']=profile(model,xx)
                    else: scores=classical(kind,arrays,seed)
                    assert all(np.isfinite(a).all() for a in scores.values())
                    np.savez_compressed(out/(source+'-'+target)/(name+'.npz'),**scores)
                meta['elapsed']=time.perf_counter()-tic
                dump(done,meta)
                print(source,name,round(meta['elapsed'],2),meta.get('best_epoch',''),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=2): main()

