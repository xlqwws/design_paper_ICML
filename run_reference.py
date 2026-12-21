"""Pinned TranAD and USAD controls on the same windows and folds. See third_party."""
from run_panel import ROOT, build, dump, argparse, torch, np, json, sys, time, Path, copy, hashlib
from dlvae_icml.third_party.tranad import TranAD, USAD

def error(model,x):
    u,m=x.chunk(2,-1)
    if isinstance(model,TranAD):
        u=u.transpose(0,1)
        a,b=model(u,u[-1:])
        return [((r[0]-u[-1]).square()*m[:,-1]).sum(1)/m[:,-1].sum(1) for r in (a,b)]
    a,b,c=model(u)
    return [((r-u.flatten(1)).square()*m.flatten(1)).sum(1)/m.flatten(1).sum(1) for r in (a,b,c)]

@torch.no_grad()
def evaluate(model,x):
    model.eval()
    scores=[]
    for q in x.split(1024):
        e=error(model,q)
        scores.append(e[1] if len(e)==2 else .5*(e[0]+e[2]))
    return torch.cat(scores).cpu().numpy().astype('d')

def fit(kind,seed,x,v,cfg):
    torch.manual_seed(seed)
    model=(TranAD if kind=='tranad' else USAD)(x.size(2)//2).cuda()
    def optimizer(params): return torch.optim.AdamW(params,lr=.001,weight_decay=1e-5)
    if kind=='usad':
        opts=[optimizer(list(model.encoder.parameters())+list(d.parameters())) for d in (model.decoder1,model.decoder2)]
    else: opts=[optimizer(model.parameters())]
    best=float('inf'); hist=[]; start=time.perf_counter()
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        for ix in torch.randperm(len(x),device='cuda').split(cfg['batch']):
            for j,opt in enumerate(opts):
                model.zero_grad(set_to_none=True)
                e=error(model,x[ix])
                focus=e[1] if kind=='tranad' else e[2]*(1-2*j)
                loss=(e[j]/epoch+(1-1/epoch)*focus).mean()
                loss.backward()
                opt.step()
        val=float(evaluate(model,v).mean())
        assert np.isfinite(val)
        hist.append(val)
        if val<best:
            best=val; state=copy.deepcopy(model.state_dict()); best_epoch=epoch
        if epoch-best_epoch>=cfg['patience']: break
    model.load_state_dict(state)
    return model,dict(val=hist,best_epoch=best_epoch,train_seconds=time.perf_counter()-start,parameters=sum(p.numel() for p in model.parameters()))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args(); out=args.out
    cfg=json.loads((ROOT/'configs/panel.json').read_text())
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    dump(out/'references.json',dict(commit='7ffb98d0c18189cc3d9ab732b4cb0278200a0af0',
         models=['tranad','usad'],seed=cfg['seeds'],lr=.001,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
         for p in [Path(__file__),ROOT/'src/dlvae_icml/third_party/tranad.py']}))
    for src,targets in cfg['sources'].items():
        data={}
        for t in targets:
            parts,meta=build(args.panel,src.replace('packet',''),t,'packet' in src)
            folder=out/(src+'-'+t)
            folder.mkdir(exist_ok=True,parents=True)
            if (folder/'audit.json').exists(): assert meta==json.loads((folder/'audit.json').read_text())
            data[t]={}
            for p,a in parts.items():
                if t!=targets[0] and p in ('fit','val'):continue
                x=torch.tensor(a['x'],device='cuda')
                y,m=x.chunk(2,-1)
                # Monotone fixed mapping of robust-scaled observations for sigmoid output.
                data[t][p]=torch.cat([.5+torch.atan(y)/np.pi,m],-1)
        base=data[targets[0]]
        dest=out/src;dest.mkdir(exist_ok=True)
        for kind in ('tranad','usad'):
            for seed in cfg['seeds']:
                name=kind+'_'+str(seed)
                if (dest/(name+'.json')).exists():continue
                model,log=fit(kind,seed,base['fit'],base['val'],cfg)
                torch.save(model.state_dict(),dest/(name+'.pt'))
                for t in targets:
                    scores={p+'__'+kind:evaluate(model,data[t][p]) for p in ('cal','test','src_cal')}
                    assert all(np.isfinite(a).all() for a in scores.values())
                    np.savez_compressed(out/(src+'-'+t)/(name+'.npz'),**scores)
                dump(dest/(name+'.json'),log)
                print(src,name,log['best_epoch'],round(log['train_seconds'],2),flush=True)
        del data,base

if __name__=='__main__':main()

