"""Exploratory two-stage flow screening on the previously examined 2018 day."""
from run_prospective import ROOT,Path,argparse,json,np,torch,dump,ConformalCalibrator
from run_shift import FLOW,Rank,raw,read,get
from dlvae_icml.data import FEATURE_ALIASES,normalize_name
from run_known_attack import nn
from prepare_prospective import file_hash
from sklearn.metrics import average_precision_score,roc_curve
import pandas as pd

def frame(path):
    header=pd.read_csv(path,nrows=0)
    by={normalize_name(k):k for k in header}
    names=[next(by[a] for a in FEATURE_ALIASES[k] if a in by) for k in FLOW]
    cols=sorted(set(names+['Timestamp','Label','Flow Duration']))
    d=pd.read_csv(path,usecols=cols,encoding='latin1',low_memory=False)
    t=pd.to_datetime(d.Timestamp,format='%d/%m/%Y %H:%M:%S',errors='coerce')
    dur=pd.to_numeric(d['Flow Duration'],errors='coerce')
    valid=t.notna()&dur.notna()&(dur>=0)&d.Label.notna()&(d.Label!='Label')
    idx=np.flatnonzero(valid)
    t=t[valid]
    clock=(t.dt.hour.to_numpy()%12)*3600+t.dt.minute.to_numpy()*60+t.dt.second.to_numpy()+np.ceil(dur[valid]/1e6).to_numpy()
    # No use of flows extending beyond the folded clock.
    keep=(clock>=70)&(clock<43200)
    idx=idx[keep]
    val=d.loc[idx,names].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='f')
    val[~np.isfinite(val)]=np.nan
    return val,(clock[keep]//10).astype(int),d.Label.to_numpy()[idx].astype(str),idx

@torch.no_grad()
def score(models,rank,x):
    all_scores=[]
    for batch in np.array_split(x,max(1,int(np.ceil(len(x)/8192)))):
        q=rank(torch.tensor(batch[:,None],device='cuda'))[:,0]
        all_scores.append(torch.stack([net(q)[:,0] for net in models],1).mean(1).cpu().numpy())
    return np.concatenate(all_scores)

def metrics(y,hoic,s,cal):
    result=[]
    for alpha in (.005,.01):
        cc=ConformalCalibrator(alpha).fit(cal)
        pred=cc.predict(s)==1
        f,t,_=roc_curve(y,s,drop_intermediate=False)
        h=hoic|~y
        fh,th,_=roc_curve(hoic[h],s[h],drop_intermediate=False)
        result.append(dict(alpha=alpha,far=float(pred[~y].mean()),recall=float(pred[y].mean()),
            hoic_recall=float(pred[hoic].mean()),ap=float(average_precision_score(y,s)),ap_hoic=float(average_precision_score(hoic[h],s[h])),
            oracle_recall=float(t[f<=.01].max()),hoic_oracle_recall=float(th[fh<=.01].max()),n=len(y),hoic=int(hoic.sum()),n_cal=len(cal)))
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('D:/dataset/CSECICIDS2018'))
    p.add_argument('--prior-panel',type=Path,required=True);p.add_argument('--prior-run',type=Path,required=True)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    prior=read(a.prior_panel/'c18.npz',FLOW)
    rank=Rank(False,raw(prior,get(prior,0)))
    models=[]
    for seed in (11,22,33,44,55):
        net=nn.Sequential(nn.Linear(32,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1)).cuda()
        net.load_state_dict(torch.load(a.prior_run/f'known_c18_{seed}.pt',weights_only=True))
        models.append(net.eval())
    dates=('15-02-2018','21-02-2018')
    paths=[next(a.root.glob('*'+d+'*TrafficForML*.csv')) for d in dates]
    known,cbin,labels,_=frame(paths[0])
    keep=np.char.lower(labels)=='benign'
    prep=np.load(a.input/(dates[0]+'_features.npy'))[:,0]
    raw_cal=score(models,rank,known[keep])
    cal_rate=prep[cbin[keep]]
    f,idx,tag,rows=frame(paths[1])
    raw_test=score(models,rank,f)
    rate=np.load(a.input/(dates[1]+'_features.npy'))[idx,0]
    scale=max(float(np.subtract(*np.quantile(raw_cal,[.75,.25]))),1e-3)
    flow_med=np.median(raw_cal)
    rate_med=np.median(cal_rate)
    rate_scale=max(float(np.subtract(*np.quantile(cal_rate,[.75,.25]))),.1)
    cs=(raw_cal-flow_med)/scale
    ts=(raw_test-flow_med)/scale
    exp_rate=(rate-rate_med)/rate_scale
    base_rate=(cal_rate-rate_med)/rate_scale
    combos={'flow_only':(cs,ts),'burst_only':(base_rate,exp_rate),
            'weak_burst_context':(cs+.25*base_rate,ts+.25*exp_rate),
            'equal_burst_context':(cs+base_rate,ts+exp_rate)}
    np.savez_compressed(a.out/'hoic_flow_screen_scores.npz',src_row=rows,**{'score_'+k:v[1] for k,v in combos.items()},
        **{'cal_'+k:v[0] for k,v in combos.items()})
    y=np.char.lower(tag)!='benign'
    hoic=np.char.find(tag,'HOIC')>=0
    result=[dict(method=k,**r) for k,(cal,s) in combos.items() for r in metrics(y,hoic,s,cal)]
    dump(a.out/'hoic_flow_screen.json',dict(results=result,files={p.name:file_hash(p) for p in paths},
        exploratory=True,architecture='prior 2018 known-attack MLP with a burst covariate, no HOIC data used to fit the MLP'))
if __name__=='__main__':main()

