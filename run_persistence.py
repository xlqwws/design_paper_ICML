"""Follow-up after C17 failure. Shared checkpoint controls and no-learned-backbone ablation."""
from run_panel import ROOT,build,dump,argparse,torch,np,json,Path,hashlib,make_model,predict,stress
from dlvae_icml.guarded import masked
import torch.nn.functional as F
import math

def evidence(scores,ref,cfg):
    scale=np.maximum(np.median(ref[:,-1]),1e-6)
    z=np.log1p(scores/scale)
    q=np.quantile(np.log1p(ref[:,-1]/scale),cfg['q'])
    excess=np.maximum(0,z-q)
    pooled=np.minimum(excess[:,-1],excess[:,:-1].mean(1))
    return z[:,-1],np.minimum(cfg['cap'],pooled)

@torch.no_grad()
def point(net,x):
    a=[]
    for b in x.split(2048):
        y,m=b.chunk(2,-1)
        mu=net.enc(y).chunk(2,-1)[0]
        r=(net.dec(mu)-y).abs()
        a.append(masked(r+F.softplus(-2*r)-math.log(2),m).clamp_min(0))
    return torch.cat(a).cpu().numpy().astype('d')

def neighbors(x,ref):
    a=[]
    for b in x.flatten(0,1).split(1024):
        a.append(torch.cdist(b,ref).topk(20,largest=False).values[:,-1])
    return torch.cat(a).reshape(len(x),-1).cpu().numpy().astype('d')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out
    cfg=json.loads((ROOT/'configs/panel.json').read_text())
    me=ROOT/'configs/persistence.json'
    hyper=json.loads(me.read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    stamp=dict(config=hyper,hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [me,Path(__file__)]})
    if (out/'followup.json').exists():assert stamp==json.loads((out/'followup.json').read_text())
    dump(out/'followup.json',stamp)
    for source,targets in cfg['sources'].items():
        for target in targets:
            folder=out/(source+'-'+target)
            if all((folder/('persistent_'+str(seed)+'.npz')).exists() for seed in cfg['seeds']):continue
            parts,meta=build(args.panel,source.replace('packet',''),target,'packet' in source)
            assert meta==json.loads((folder/'audit.json').read_text())
            data={k:torch.tensor(a['x'],device='cuda') for k,a in parts.items()}
            d=data['fit'].shape[-1]//2
            scopes=['cal','src_cal','test']
            kn={p:neighbors(data[p],data['fit'][:,-1]) for p in ['val']+scopes}
            for seed in cfg['seeds']:
                model=make_model('legacy',d,cfg).cuda()
                model.load_state_dict(torch.load(out/source/('legacy_%d.pt'%seed),map_location='cuda',weights_only=True))
                model.eval()
                val=point(model,data['val'])
                result={}
                with np.load(folder/('liquid_%d.npz'%seed)) as z: liq=dict(z)
                for p in scopes+(['repeat','swap','reverse','missing30','missing70','noise'] if source==target else []):
                    x=data[p] if p in scopes else stress(data['test'],p)
                    r=point(model,x)
                    a,b=evidence(r,val,hyper)
                    c=np.clip(liq[p+'__liquid']-liq[p+'__null'],0,hyper['increment'])
                    result[p+'__persistent']=a+b+c
                    result[p+'__persistent_no_liquid']=a+b
                    result[p+'__persistent_no_history_pool']=a+c
                    if p in scopes:
                        k,h=evidence(kn[p],kn['val'],hyper)
                        result[p+'__persistent_knn']=k+h+c
                        result[p+'__knn_pool_only']=k+h
                        result[p+'__anchor_check']=a
                    assert np.all((a+b+c>=a)&(a+b+c<=a+1.00001))
                assert all(np.isfinite(v).all() for v in result.values())
                np.savez_compressed(folder/('persistent_%d.npz'%seed),**result)
            print(source,target,'DONE',flush=True)
            del data,parts
if __name__=='__main__':main()

