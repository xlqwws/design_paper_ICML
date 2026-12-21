"""Replay all source checkpoints and distinguish within-file from global context shuffles."""
from run_panel import ROOT,build,dump,argparse,torch,np,json,Path,hashlib,make_model,predict
from run_reference import TranAD,USAD,evaluate
from run_persistence import evidence,point
from dlvae_icml.calibration import ConformalCalibrator
from analyze_panel import metrics
from sklearn.metrics import roc_curve

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args();out=args.out
    cfg=json.loads((ROOT/'configs/panel.json').read_text())
    hp=json.loads((ROOT/'configs/persistence.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.deterministic=True;torch.set_num_threads(2)
    results=[];logs=[];diagnostic=[]
    for src,targets in cfg['sources'].items():
        t=targets[0]
        folder=out/(src+'-'+t)
        parts,meta=build(args.panel,src.replace('packet',''),t,'packet' in src)
        assert meta==json.loads((folder/'audit.json').read_text())
        d=len(meta['features'])
        x=torch.tensor(parts['test']['x'],device='cuda')
        v=torch.tensor(parts['val']['x'],device='cuda')
        cap=parts['test']['capture'];y=parts['test']['y']
        for seed in cfg['seeds']:
            for kind in cfg['models']+['tranad','usad']:
                name=kind+'_'+str(seed)
                check=out/src/(name+'.pt')
                if kind in ('tranad','usad'):model=(TranAD if kind=='tranad' else USAD)(d).cuda()
                else:model=make_model(kind,d,cfg).cuda()
                model.load_state_dict(torch.load(check,map_location='cuda',weights_only=True))
                model.eval()
                if kind in ('tranad','usad'):
                    a,b=x.chunk(2,-1)
                    new=evaluate(model,torch.cat([.5+torch.atan(a)/np.pi,b],-1))
                else:new=predict(model,x)[kind]
                with np.load(folder/(name+'.npz')) as a:
                    saved=a['test__'+kind]
                err=float(abs(new-saved).max())
                np.testing.assert_allclose(new,saved,rtol=1e-5,atol=1e-5)
                logs.append(dict(source=src,kind=kind,seed=seed,max_error=err,sha256=hashlib.sha256(check.read_bytes()).hexdigest()))
                if kind=='liquid':liq=model
                if kind=='legacy':vae=model
            if src!=t:continue
            val=point(vae,v)
            with np.load(folder/('persistent_%d.npz'%seed)) as ar:
                cal=ar['cal__persistent'];standard=ar['test__persistent']
            cc=ConformalCalibrator(.01).fit(cal)
            rng=np.random.default_rng(1789+seed)
            for scenario in ['observed','same_file','global','benign_history']:
                ix=np.arange(len(x))
                if scenario=='same_file':
                    for group in np.unique(cap):
                        idx=np.where(cap==group)[0]
                        ix[idx]=rng.permutation(idx)
                if scenario=='global':ix=rng.permutation(ix)
                mixed=x.clone()
                if scenario=='benign_history':
                    mixed[:,:-1]=v[rng.integers(0,len(v),size=len(x)),:-1]
                else:mixed[:,:-1]=x[ix,:-1]
                q=predict(liq,mixed)
                a,b=evidence(point(vae,mixed),val,hp)
                s=a+b+np.clip(q['liquid']-q['null'],0,hp['increment'])
                if scenario=='observed':np.testing.assert_allclose(s,standard,atol=1e-5)
                results.append(dict(source=src,scenario=scenario,seed=seed,**metrics(y,s,cc.predict(s))))
            for kind in ['legacy','persistent','liquid','tranad','knn','iforest','aced']:
                if kind=='knn' and seed!=cfg['seeds'][0]:continue
                with np.load(folder/(kind+'_'+str(seed)+'.npz')) as ar:
                    f,r,_=roc_curve(y,ar['test__'+kind],drop_intermediate=False)
                diagnostic.append(dict(source=src,kind=kind,seed=seed,oracle_recall=float(r[f<=.01].max())))
        print(src,len(logs),flush=True)
    dump(out/'tables'/'verification.json',dict(replayed=logs,permutation=results,oracle=diagnostic))
if __name__=='__main__':main()

