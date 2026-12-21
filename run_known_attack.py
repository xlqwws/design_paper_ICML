"""Separate known-attack supervision protocol. Target families never used in fitting."""
from run_shift import FLOW,KEY,Rank,ROOT,raw,get,read,write,metric,argparse,hashlib,json,Path,np,torch,ConformalCalibrator,fingerprint
from prepare_panel import sample,sources,FEATURE_ALIASES,normalize_name
from torch import nn
import pandas as pd

def known(path):
    f,ids,_,digest=sample(path,16000)
    aliases={normalize_name(c):c for c in f}
    y=f[aliases['label']].fillna('').astype(str).to_numpy()[7::8]
    cols=[]
    for k in FLOW:
        c=next(aliases[n] for n in FEATURE_ALIASES[k] if n in aliases)
        cols.append(pd.to_numeric(f[c],errors='coerce').to_numpy(dtype='f')[7::8])
    x=np.column_stack(cols)
    x[~np.isfinite(x)]=np.nan
    keep=np.isfinite(x).any(1)&~np.isin(y,['','Label','LABEL'])
    return x[keep],y[keep],digest

@torch.no_grad()
def score(model,x):
    return model(x[:,-1]).flatten().cpu().numpy()

def learn(a,y,seed):
    torch.manual_seed(seed)
    d=a.size(-1)
    model=nn.Sequential(nn.Linear(d,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1),
                        nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1)).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.0015)
    y=torch.tensor(y,device='cuda').float()
    weights=torch.where(y>0,.5/y.mean(),.5/(1-y.mean()))
    loss=nn.BCEWithLogitsLoss(reduction='none')
    for _ in range(20):
        for i in torch.randperm(len(a),device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            z=(loss(model(a[i]).flatten(),y[i])*weights[i]).mean()
            z.backward()
            opt.step()
    return model.eval()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    hashes={}
    rows=[]
    for source,paths in sources(Path('D:/dataset')):
        if source not in ('c17','c18'):continue
        paths=paths[1:4] if source=='c17' else paths[:1]
        data=read(args.input/(source+'.npz'),FLOW)
        ref=Rank(False,raw(data,get(data,0)))
        samples=[known(p) for p in paths]
        hashes[source]={p.name:r[2] for p,r in zip(paths,samples)}
        x=np.concatenate([z[0] for z in samples]);f=np.concatenate([z[1] for z in samples])
        y=np.array([normalize_name(k)!='benign' for k in f])
        tx=ref(torch.tensor(x[:,None],device='cuda'))[:,-1]
        for seed in cfg['seeds']:
            model=learn(tx,y,seed)
            torch.save(model.state_dict(),args.out/f'known_{source}_{seed}.pt')
            for target in ('c18','hikari','unsw') if source=='c17' else ('c18','hikari','unsw','c17'):
                ds=read(args.input/(target+'.npz'),FLOW)
                ca=get(ds,2)
                seen=set(map(bytes,fingerprint(x)))
                ca=ca[np.array([bytes(k) not in seen for k in fingerprint(ds['x'][ca,-1])])]
                support,cal=np.split(ca,[len(ca)//2])
                ix=get(ds,3)
                forbidden={normalize_name(k) for k in f[y]}
                targets=np.array([normalize_name(k) for k in ds['family'][ix]])
                keep=~np.isin(targets,list(forbidden))
                keep &= np.array([bytes(k) not in seen for k in fingerprint(ds['x'][ix,-1])])
                ix=ix[keep]
                for adaptation in ('source','target'):
                    transform=Rank(False,raw(ds,support)) if adaptation=='target' else ref
                    sc=score(model,transform(raw(ds,cal)))
                    st=score(model,transform(raw(ds,ix)))
                    cc=ConformalCalibrator(.01).fit(sc)
                    all_y=ds['y'][ix]
                    hoic=np.char.find(ds['family'][ix],'HOIC')>=0
                    controls=hoic|((all_y==0)&np.isin(ds['capture'][ix],np.unique(ds['capture'][ix][hoic])))
                    rows.append(dict(source=source,target=target,seed=seed,adaptation=adaptation,
                        train_families=sorted(set(f[y].tolist())),n_cal=len(sc),
                        hoic=metric(all_y[controls],st[controls],cc) if hoic.any() else {},
                        **metric(all_y,st,cc)))
                    np.savez_compressed(args.out/f'known_{source}_{target}_{seed}_{adaptation}.npz',test_idx=ix,y=all_y,
                                        hoic=hoic,same_capture=controls,score=st,cal=sc)
        print(source,'done',flush=True)
    write(args.out/'known_attack.json',dict(rows=rows,hashes=hashes))
if __name__=='__main__':main()

