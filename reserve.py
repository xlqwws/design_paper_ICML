"""Post-hoc coverage check on every remaining complete W=8 block of held-out files.
These captures are shared with development. This is not independent replication.
"""
from prepare_panel import sources,FEATURE_ALIASES,normalize_name,clean_family_name,BENIGN_NAMES,W
from run_panel import ROOT,build,dump,argparse,torch,np,json,Path,hashlib,make_model,predict
from run_persistence import point,evidence
from dlvae_icml.panel import fingerprint
from dlvae_icml.calibration import ConformalCalibrator
from analyze_panel import metrics
import pandas as pd

def compute(ds,files,args):
    folder=args.out/(ds+'-'+ds)
    cfg=json.loads((ROOT/'configs/panel.json').read_text())
    hp=json.loads((ROOT/'configs/persistence.json').read_text())
    parts,meta=build(args.panel,ds,ds)
    assert meta==json.loads((folder/'audit.json').read_text())
    dest=args.out/'reserve'/ds;dest.mkdir(exist_ok=True,parents=True)
    names=meta['features'];d=len(names);cols=[list(FEATURE_ALIASES).index(k) for k in names]
    center=np.array(meta['center'],dtype='f');scale=np.array(meta['scale'],dtype='f')
    raw=np.load(args.panel/(ds+'.npz'))
    known=raw['x'][raw['part']!=3][:,:,cols]
    known[known==0]=0
    seen=set(map(bytes,fingerprint(known)))
    val=torch.tensor(parts['val']['x'],device='cuda')
    models=[]
    for seed in cfg['seeds']:
        pair=[]
        for kind in ['legacy','liquid']:
            net=make_model(kind,d,cfg).cuda()
            net.load_state_dict(torch.load(args.out/ds/(kind+'_'+str(seed)+'.pt'),map_location='cuda',weights_only=True))
            pair.append(net.eval())
        models.append((pair[0],pair[1],point(pair[0],val)))
    pred={};ids=[];fam=[];captures=[];audit=[]
    for i,path in enumerate(files):
        if i<(2 if ds=='c18' else 1):continue
        excluded=raw['row'][raw['capture']==i]
        offset=0;invalid=0;duplicates=0;held=0
        header=pd.read_csv(path,nrows=0,encoding='latin1')
        aliases={normalize_name(k):k for k in header}
        keys=[next(aliases[s] for s in FEATURE_ALIASES[k] if s in aliases) for k in names]
        label=aliases['label']
        for df in pd.read_csv(path,chunksize=65536,usecols=keys+[label],encoding='latin1',low_memory=False,skip_blank_lines=False):
            n=len(df)//W
            idx=offset+np.arange(n)*W
            offset+=len(df)
            choose=~np.isin(idx,excluded)
            a=df[label].iloc[:n*W].fillna('').to_numpy().reshape(n,W)
            ok=~np.isin(a,['','Label','LABEL']).any(1)
            x=df[keys].iloc[:n*W].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f').reshape(n,W,d)
            x[~np.isfinite(x)]=np.nan;x[x==0]=0
            ok &= np.isfinite(x).any(2).all(1)
            invalid+=int((choose&~ok).sum())
            choose &=ok
            if not choose.any():continue
            overlap=np.array([bytes(h) in seen for h in fingerprint(x[choose])])
            duplicates+=int(overlap.sum())
            choose[choose]=~overlap
            if not choose.any():continue
            held+=int(choose.sum())
            x=x[choose]; idx=idx[choose]
            assert not np.intersect1d(idx,excluded).size
            ids.append(idx);captures.append(np.full(len(x),i))
            fam.extend(clean_family_name(str(v).replace('\x96','-')) for v in a[choose,-1])
            mask=np.isfinite(x)
            x=np.sign(x)*np.log1p(np.abs(x))
            x=np.where(mask,np.clip((x-center)/scale,-12,12),0)
            x=torch.as_tensor(np.concatenate([x,mask],-1),device='cuda')
            for seed,(legacy,liquid,ref) in zip(cfg['seeds'],models):
                r=point(legacy,x);a,b=evidence(r,ref,hp)
                both=predict(liquid,x)
                c=np.clip(both['liquid']-both['null'],0,hp['increment'])
                for k,s in [('legacy',r[:,-1]),('persistent',a+b+c),('persistent_no_liquid',a+b)]:
                    pred.setdefault(k+'_'+str(seed),[]).append(s)
        audit.append(dict(file=path.name,rows=offset,original_sample=len(excluded),invalid=invalid,duplicates=duplicates,n=held))
        print(ds,path.name,held,flush=True)
    family=np.array(fam);capture=np.concatenate(captures)
    y=np.array([int(normalize_name(v) not in BENIGN_NAMES) for v in fam])
    results=[];saved={}
    for key,segments in pred.items():
        s=np.concatenate(segments)
        saved[key]=s
        k,seed=key.rsplit('_',1)
        with np.load(folder/(('legacy' if k=='legacy' else 'persistent')+'_'+seed+'.npz')) as z:
            c=z['cal__'+k]
        p=ConformalCalibrator(.01).fit(c).predict(s)
        f={}
        for v in np.unique(family[y==1]):
            mask=family==v
            f[str(v)]=dict(n=int(mask.sum()),recall=float(p[mask].mean()))
        byfile={}
        for j in np.unique(capture):
            mask=capture==j
            if len(np.unique(y[mask]))==2:byfile[files[j].name]=metrics(y[mask],s[mask],p[mask])
        results.append(dict(model=k,seed=int(seed),byfile=byfile,families=f,**metrics(y,s,p)))
    names,codes=np.unique(family,return_inverse=True)
    np.savez_compressed(dest/'scores.npz',row=np.concatenate(ids),capture=capture,family_codes=codes,family_names=names,y=y,**saved)
    dump(dest/'results.json',dict(audit=audit,results=results))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('D:/dataset'))
    ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    for ds,files in sources(args.root):
        if ds in ('c17','c18'):compute(ds,files,args)

