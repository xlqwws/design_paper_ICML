"""Replay the fixed detector on complete unsampled blocks from the HOIC file."""
from run_shift import FLOW,ROOT,raw,get,read,Rank,ShiftVAE,predict,static_evidence,evidence,combine,metric,ConformalCalibrator
from run_shift import argparse,Path,np,torch,json,write,fingerprint
from prepare_shift import gaps
from prepare_panel import sources,normalize_name,clean_family_name,FEATURE_ALIASES
from run_known_attack import nn,score
import pandas as pd

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    data=read(a.input/'c18.npz',FLOW)
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    path=dict(sources(Path('D:/dataset')))['c18'][3]
    assert path.name.startswith('Wednesday-21-02-2018')
    split=dict(np.load(a.out/'c18'/'c18_split.npz'))
    transform=Rank(False,raw(data,split['target_support']))
    reference=transform(raw(data,split['target_support']))
    reference=reference[torch.linspace(0,len(reference)-1,min(len(reference),2048),device='cuda').long()]
    ref=transform(raw(data,split['target_reference']))
    dt=gap_tensor(data['dt'][split['target_reference']])
    stat=static_evidence(ref,reference,cfg['neighbors'])
    known=set(map(bytes,fingerprint(data['x'][data['part']!=3])))
    omit=data['row'][data['capture']==3]
    d=len(FLOW);models=[]
    for seed in cfg['seeds']:
        m=ShiftVAE(d,'liquid',cfg['width'],cfg['latent']).cuda()
        m.load_state_dict(torch.load(a.out/'c18'/f'rank_liquid_{seed}.pt',weights_only=True))
        models.append(m.eval())
    ref_features=[np.column_stack((stat,predict(m,ref,dt))) for m in models]
    positions=[];labels=[];scores={k:[] for k in cfg['seeds']};offset=0
    for df in pd.read_csv(path,encoding='latin1',chunksize=32768,low_memory=False):
        n=len(df)//8
        rows=offset+np.arange(n)*8
        offset+=len(df)
        df=df.iloc[:n*8]
        cols={normalize_name(k):k for k in df}
        column=[next(cols[k] for k in FEATURE_ALIASES[name] if k in cols) for name in FLOW]
        x=df[column].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f').reshape(n,8,d)
        x[~np.isfinite(x)]=np.nan
        x[x==0]=0
        tag=df[cols['label']].fillna('').to_numpy().reshape(n,8)
        keep=~np.isin(rows,omit)&~np.isin(tag,['','Label','LABEL']).any(1)&np.isfinite(x).any(2).all(1)
        unique=np.array([bytes(k) not in known for k in fingerprint(x[keep])])
        keep[keep]=unique
        tag=tag[keep,-1]
        dt,_=gaps(df)
        positions.extend(rows[keep])
        labels.extend(clean_family_name(t) for t in tag)
        val=transform(torch.as_tensor(x[keep],device='cuda'))
        s=static_evidence(val,reference,cfg['neighbors'])
        for seed,model in zip(cfg['seeds'],models):
            scores[seed].append(np.column_stack((s,predict(model,val,gap_tensor(dt[keep])))))
    labels=np.array(labels)
    y=np.array([normalize_name(k)!='benign' for k in labels])
    hoic=np.char.find(labels,'HOIC')>=0
    mask=(y==0)|hoic
    results=[]
    store=dict(row=positions,family=labels,y=y,hoic=hoic)
    for seed,ref_score in zip(cfg['seeds'],ref_features):
        z=np.concatenate(scores[seed])
        with np.load(a.out/'c18'/f'rank_liquid_{seed}_c18.npz') as old:
            for mode in ('both','no_model','model_only','concentration','upper'):
                _,s=combine(ref_score,ref_score,z,mode)
                c=old['target_rank__'+mode+'__cal']
                p=ConformalCalibrator(.01).fit(c)
                results.append(dict(seed=seed,mode=mode,**metric(y[mask],s[mask],p)))
                store[str(seed)+'__'+mode]=s
    np.savez_compressed(a.out/'reserve_hoic_scores.npz',**store)
    write(a.out/'reserve_hoic.json',dict(rows=results,raw_file=path.name,no_overlap=not np.isin(positions,omit).any()))
    print(len(y),int(hoic.sum()),flush=True)

def gap_tensor(x):
    return torch.as_tensor(np.minimum(8,np.log1p(x)/np.log(2)).astype('f'),device='cuda')

if __name__=='__main__':main()

