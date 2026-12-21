"""Rebuild audited panels, including relative timestamp gaps and an external capture."""
from prepare_panel import *
from dlvae_icml.data import CANONICAL_FEATURES

def gaps(frame):
    if 'Timestamp' not in frame:
        return np.zeros((len(frame)//W,W),dtype='f'),np.zeros(len(frame)//W,dtype=bool)
    stamp=pd.to_datetime(frame.Timestamp,format='%d/%m/%Y %H:%M:%S',errors='coerce')
    seconds=stamp.dt.hour*3600+stamp.dt.minute*60+stamp.dt.second
    step=np.diff(seconds.to_numpy(dtype=float).reshape(-1,W),axis=1,prepend=seconds.to_numpy(dtype=float).reshape(-1,W)[:,:1])
    valid=np.isfinite(step).all(1)&(step>=0).all(1)&(step<=60).all(1)
    return np.where(valid[:,None],step,1).astype('f'), valid

def updated(ds,files,prior,output):
    a=dict(np.load(prior/(ds+'.npz'),allow_pickle=False))
    dt=np.ones(a['x'].shape[:2],dtype='f')
    valid=np.zeros(len(dt),dtype=bool)
    if ds=='c18':
        old=json.loads((prior/(ds+'.json')).read_text())
        for i,path in enumerate(files):
            loc=np.where(a['capture']==i)[0]
            frame,idx,n,digest=sample(path,24576 if i<2 else 4096)
            assert digest==old['files'][path.name]['sha256']
            ix=np.searchsorted(idx,a['row'][loc])
            assert np.array_equal(idx[ix],a['row'][loc])
            d,q=gaps(frame)
            dt[loc]=d[ix]
            valid[loc]=q[ix]
    np.savez_compressed(output/(ds+'.npz'),**a,dt=dt,timed=valid)

def hikari(path,output):
    df,idx,n,digest=sample(path,50000)
    cols=dict(
        fwd_packets='fwd_pkts_tot',bwd_packets='bwd_pkts_tot',fwd_bytes='fwd_pkts_payload.tot',
        bwd_bytes='bwd_pkts_payload.tot',packet_min='flow_pkts_payload.min',packet_max='flow_pkts_payload.max',
        packet_mean='flow_pkts_payload.avg',packet_std='flow_pkts_payload.std',
        fwd_len_min='fwd_pkts_payload.min',fwd_len_max='fwd_pkts_payload.max',
        fwd_len_mean='fwd_pkts_payload.avg',fwd_len_std='fwd_pkts_payload.std',
        bwd_len_min='bwd_pkts_payload.min',bwd_len_max='bwd_pkts_payload.max',
        bwd_len_mean='bwd_pkts_payload.avg',bwd_len_std='bwd_pkts_payload.std',
        fin='flow_FIN_flag_count',syn='flow_SYN_flag_count',rst='flow_RST_flag_count',ack='flow_ACK_flag_count')
    x=np.full((len(df),len(CANONICAL_FEATURES)),np.nan,dtype='f')
    for k,v in cols.items():
        x[:,CANONICAL_FEATURES.index(k)]=pd.to_numeric(df[v],errors='coerce')
    x[~np.isfinite(x)]=np.nan
    x=x.reshape(-1,W,x.shape[1])
    y=pd.to_numeric(df.Label,errors='coerce').to_numpy().reshape(-1,W)
    # Early commissioning prefix. Broad mixed-traffic remainder retained at its natural prevalence.
    part=np.searchsorted(np.array([.05,.07,.085])*n,idx)
    keep=np.isin(y,[0,1]).all(1)&((part==3)|(y==0).all(1))&np.isfinite(x).any(-1).all(1)
    f=df.attack_category.fillna('Unspecified').astype(str).to_numpy().reshape(-1,W)[:,-1]
    np.savez_compressed(output/'hikari.npz',x=x[keep],row=idx[keep],capture=(idx[keep]//(W*2048)),part=part[keep],
                        family=f[keep].astype(str),y=y[keep,-1].astype(int),history_attack=y[keep,:-1].sum(1),
                        dt=np.ones((keep.sum(),W),dtype='f'),timed=np.zeros(keep.sum(),bool))
    (output/'hikari.json').write_text(json.dumps(dict(file=path.name,sha256=digest,raw_rows=n,features=cols,
        folds=np.bincount(part[keep],minlength=4).tolist(),families=pd.Series(f[keep&(part==3)]).value_counts().to_dict()),indent=2))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,default=Path('D:/dataset'))
    ap.add_argument('--prior',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    for name,files in sources(args.root):
        if name in ('c17','c18','unsw','iot'):
            updated(name,files,args.prior,args.out)
    candidates=list((args.root/'Encrypted Malicious Traffic'/'HIKARI-2021').glob('ALLFLOWMETER*.csv'))
    assert len(candidates)==1
    hikari(candidates[0],args.out)
if __name__=='__main__':main()

