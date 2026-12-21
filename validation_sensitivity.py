"""Retrain the central 2018 comparison after purging fit-fold feature duplicates from early stopping."""
from run_shift import ROOT,FLOW,Rank,raw,gap,read,predict,train,combine,write,metric,ConformalCalibrator,static_evidence
from run_shift import argparse,Path,np,torch,json

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    folder=a.out/'c18'
    d=read(a.input/'c18.npz',FLOW)
    s=dict(np.load(folder/'c18_split.npz'))
    fit,val=s['source_fit'],s['source_val']
    pre=Rank(False,raw(d,fit))
    x,v=pre(raw(d,fit)),pre(raw(d,val))
    dg,vg=gap(d,fit),gap(d,val)
    target=Rank(False,raw(d,s['target_support']))
    parts=[s['target_'+k] for k in ('reference','threshold','test')]
    ids=parts[-1]
    arrays=[(target(raw(d,i)),gap(d,i)) for i in parts]
    y=d['y'][ids]
    timed=d['timed'][ids]&(d['dt'][ids,1:]>0).any(1)
    rows=[]
    for kind in ('liquid','gru'):
        for seed in cfg['seeds']:
            net,history,epoch=train(x,dg,v,vg,kind,seed,cfg)
            torch.save(net.state_dict(),a.out/f'purged_{kind}_{seed}.pt')
            prediction=[predict(net,xx,dt) for xx,dt in arrays]
            evidence=[np.column_stack((np.zeros((len(q),4)),q)) for q in prediction]
            ca,te=combine(*evidence,'model_only')
            c=ConformalCalibrator(.01).fit(ca)
            rows.append(dict(kind=kind,seed=seed,history=history,epoch=epoch,n_val=len(val),
                             all=metric(y,te,c),timed=metric(y[timed],te[timed],c)))
            print(kind,seed,flush=True)
    write(a.out/'validation_sensitivity.json',rows)
if __name__=='__main__':main()

