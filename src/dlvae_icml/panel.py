"""Shared, auditable inputs for within- and cross-corpus GPU runs."""
import hashlib, json
from pathlib import Path
import numpy as np
from .data import CANONICAL_FEATURES

def fingerprint(x):
    return np.array([hashlib.blake2b(a.tobytes(),digest_size=16).digest() for a in np.ascontiguousarray(x)],dtype='V16')

def build(root,source,target,packet_only=False):
    def read(name):
        with np.load(Path(root)/(name+'.npz'),allow_pickle=False) as f:
            return {k:f[k] for k in f.files}
    s=read(source)
    t=read(target) if target!=source else s
    # C17, C18, UNSW share this fixed schema. No coverage fitting on target.
    exclude={'protocol','flow_rate','byte_rate','ttl','tcp','udp','icmp','http','https','dns','ssh'}
    cols=[i for i,k in enumerate(CANONICAL_FEATURES) if k not in exclude]
    if source=='iot':
        cols=np.where(np.isfinite(s['x'][s['part']==0]).any((0,1)))[0].tolist()
    if packet_only:
        cols=[i for i,k in enumerate(CANONICAL_FEATURES) if k in ('packet_min','packet_max','packet_mean','packet_std','packet_variance')]
    parts={}; audit={}; seen=set(); rows=set()
    for key,db,part in [('fit',s,0),('val',s,1),('src_cal',s,2),('cal',t,2),('test',t,3)]:
        if key=='cal' and s is t:
            parts[key]=parts['src_cal']
            continue
        idx=np.flatnonzero(db['part']==part)
        x=np.ascontiguousarray(db['x'][idx][:,:,cols])
        x[x==0]=0
        hashes=fingerprint(x)
        keep=np.array([bytes(h) not in seen for h in hashes])
        seen.update(map(bytes,hashes))
        out={k:a[idx[keep]] for k,a in db.items() if k!='x'}
        x=x[keep]
        row_hash=fingerprint(x.reshape(-1,len(cols))).reshape(len(x),-1)
        overlap=np.array([bytes(h) in rows for h in row_hash.ravel()]).reshape(len(x),-1)
        out['fresh']=~overlap[:,-1]
        out['all_fresh']=~overlap.any(1)
        audit[key]={'n':len(x),'removed_windows':int((~keep).sum()),'prior_endpoint_overlap':int(overlap[:,-1].sum()),
                    'windows_any_overlap':int(overlap.any(1).sum()),'sha256':hashlib.sha256(hashes[keep].tobytes()).hexdigest()}
        if key!='test':
            assert not (out['y'].any() or out['history_attack'].any())
            rows.update(map(bytes,row_hash.ravel()))
        else:
            assert len(np.unique(out['y']))==2
        x=np.sign(x)*np.log1p(np.abs(x))
        if key=='fit':
            q=np.nanpercentile(x,[25,50,75],axis=(0,1)).astype('f')
            center=q[1]; scale=np.maximum(q[2]-q[0],.25)
            assert np.isfinite(q).all()
        mask=np.isfinite(x)
        assert mask.any(-1).all()
        out['x']=np.concatenate([np.where(mask, np.clip((x-center)/scale,-12,12),0),mask],-1).astype('f')
        parts[key]=out
    return parts,dict(audit=audit,features=[CANONICAL_FEATURES[i] for i in cols],center=center.tolist(),scale=scale.tolist())

def save_split(parts,meta,folder):
    folder=Path(folder)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'audit.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    np.savez_compressed(folder/'split.npz',**{p+'_'+k:v for p,a in parts.items() for k,v in a.items() if k!='x'})

