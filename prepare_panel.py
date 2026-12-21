"""Label-blind sampling of intact nonoverlapping records. Never joins gaps."""
from pathlib import Path
import argparse, datetime, sys, io, hashlib, json, re
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from dlvae_icml.data import FEATURE_ALIASES, UNSW_LABELS, normalize_name, clean_family_name, BENIGN_NAMES
from dlvae_icml.utils import stable_int

W=8
def sources(root):
    files=sorted((root/'CICIDS2017').glob('*ISCX.csv'),key=lambda p:'Monday Tuesday Wednesday Thursday Friday'.index(p.name.split('-')[0]))
    assert len(files)==8
    yield 'c17',files
    files=sorted((root/'CSECICIDS2018').glob('*TrafficForML*.csv'),key=lambda p:datetime.datetime.strptime(p.name.split('_')[0].split('-',1)[1],'%d-%m-%Y'))
    assert len(files)==9
    yield 'c18',files
    yield 'unsw',[root/'CIC-UNSW-NB15'/'Data.csv']
    yield 'iot',sorted((root/'CIC-IoT-Dataset-2023').glob('*.pcap.csv'),key=lambda p:(not p.name.startswith('Benign'),p.name))
    yield 'improved',[root/'CICIDS2017_improved'/(s+'day.csv') for s in ['mon','tues','wednes','thurs','fri']]

def sample(path,cap):
    # Priority reservoir over full blocks, including blocks later rejected for invalid labels.
    rng=np.random.default_rng(stable_int(path.name))
    digest=hashlib.sha256()
    pool=[]; count=0
    with path.open('rb') as f:
        header=f.readline()
        digest.update(header)
        while True:
            lines=f.readlines(8*1024**2)
            if not lines: break
            for i in range((-len(lines))%W):
                line=f.readline()
                if line: lines.append(line)
            digest.update(b''.join(lines))
            n=len(lines)//W
            priority=rng.random(n)
            choice=np.argpartition(priority,min(cap,n)-1)[:cap] if n else []
            pool.extend((priority[i],count+i*W,b''.join(lines[i*W:(i+1)*W])) for i in choice)
            pool=sorted(pool)[:cap]
            count+=len(lines)
    pool.sort(key=lambda item:item[1])
    raw=header+b''.join(item[2] for item in pool)
    frame=pd.read_csv(io.BytesIO(raw),encoding='latin1',low_memory=False,skip_blank_lines=False)
    assert len(frame)==len(pool)*W,(path,len(frame),len(pool))
    return frame,np.array([item[1] for item in pool]),count,digest.hexdigest()

def read(path,ds,i,info):
    cap=24576 if i==0 or (ds=='c18' and i==1) else 4096
    df,idx,n,sha=sample(path,cap)
    cols={normalize_name(c):c for c in df}
    if ds=='unsw':
        lab=path.with_name('Label.csv')
        labels=pd.read_csv(lab).iloc[:,0].to_numpy()
        assert len(labels)==n and set(np.unique(labels))<=set(UNSW_LABELS)
        info[str(lab.name)]={'sha256':hashlib.sha256(lab.read_bytes()).hexdigest(),'rows':n}
        y=pd.Series(labels[(idx[:,None]+np.arange(W)).ravel()]).map(UNSW_LABELS)
    elif ds=='iot':
        fam=re.sub(r'\d*\.pcap$','',path.stem).rstrip('-_')
        y=pd.Series([fam]*len(df))
    else:
        y=df[cols['label']]
    lut={v:clean_family_name(str(v).replace('\x96','-')) for v in y.dropna().unique()}
    family=y.map(lut).fillna('').to_numpy().reshape(-1,W)
    ok=~np.isin(family,['','Label','LABEL','nan','None']).any(1)
    x=np.full((len(df),len(FEATURE_ALIASES)),np.nan,'f')
    for j,aliases in enumerate(FEATURE_ALIASES.values()):
        c=next((cols[a] for a in aliases if a in cols),None)
        if c is not None:
            x[:,j]=pd.to_numeric(df[c],errors='coerce').to_numpy(dtype='f')
    x[~np.isfinite(x)]=np.nan
    x=x.reshape(-1,W,x.shape[1])
    ok &= np.isfinite(x).any(2).all(1)
    clean=np.isin(family,[v for v in lut.values() if normalize_name(v) in BENIGN_NAMES])
    part=np.full(len(idx),3)
    if ds=='improved':
        if i<2: part[:]=2
    elif ds=='c18':
        if i==0: part[:]=np.where(idx<n*.8,0,1)
        if i==1: part[:]=2
    elif i==0:
        part=np.searchsorted([int(n*p)//W*W for p in [.5,.6,.8]],idx,side='right')
    keep=ok & ((part==3)|clean.all(1))
    info[path.name]=dict(sha256=sha,rows=n,sampled_blocks=len(idx),invalid=int((~ok).sum()),
                         excluded_nonbenign_fit=int((ok&~keep).sum()),retained=np.bincount(part[keep],minlength=4).tolist())
    print(ds,path.name,n,info[path.name]['retained'],flush=True)
    return dict(x=x[keep],row=idx[keep],capture=np.full(keep.sum(),i),part=part[keep],
                family=family[keep,-1].astype(str),y=(~clean[keep,-1]).astype('i'),history_attack=(~clean[keep,:-1]).sum(1))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('D:/dataset'))
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for ds,files in sources(args.root):
        info={}
        a=[read(p,ds,i,info) for i,p in enumerate(files)]
        panel={k:np.concatenate([b[k] for b in a]) for k in a[0]}
        np.savez_compressed(args.out/(ds+'.npz'),**panel)
        manifest=dict(files=info,order=[p.name for p in files],features=list(FEATURE_ALIASES),
                      test_families=pd.Series(panel['family'][panel['part']==3]).value_counts().to_dict())
        (args.out/(ds+'.json')).write_text(json.dumps(manifest,indent=2),encoding='utf8')
if __name__=='__main__': main()
