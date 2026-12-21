"""Benchmark batched runtime and test the positive-gap subset under frozen thresholds."""
from run_shift import ROOT,FLOW,read,Rank,raw,gap,ShiftVAE,torch,np,ConformalCalibrator,metric,argparse,Path,write,json,time
from analyze_shift import aggregation

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    c=json.loads((ROOT/'configs/shift.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    out=a.out/'c18'
    data=read(a.input/'c18.npz',FLOW)
    d=dict(np.load(out/'c18_split.npz'))
    te=d['target_test']
    dt=data['dt'][te]
    timed=data['timed'][te]&(dt[:,1:]>0).any(1)
    sets=dict(all=np.ones(len(te),bool),usable_positive_gap=timed,
              usable_all_ties=data['timed'][te]&~timed)
    x=Rank(False,raw(data,d['target_support']))(raw(data,te[:256]))
    gaps=gap(data,te[:256])
    rows=[];speed=[]
    with torch.no_grad():
        for kind in c['models']:
            for seed in c['seeds']:
                z=np.load(out/f'rank_{kind}_{seed}_c18.npz')
                for evalset,m in sets.items():
                    for mode in ('both','model_only'):
                        key='target_rank__'+mode
                        cc=ConformalCalibrator(.01).fit(z[key+'__cal'])
                        rows.append(dict(kind=kind,mode=mode,subset=evalset,seed=seed,**metric(d['y'][m],z[key][m],cc)))
                if seed==c['seeds'][0]:
                    m=ShiftVAE(len(FLOW),kind,c['width'],c['latent']).cuda()
                    m.load_state_dict(torch.load(out/f'rank_{kind}_{seed}.pt',weights_only=True))
                    m.eval()
                    for _ in range(10):m(x,gaps)
                    torch.cuda.synchronize()
                    elapsed=[]
                    for _ in range(100):
                        start=time.perf_counter()
                        m(x,gaps)
                        torch.cuda.synchronize()
                        elapsed.append((time.perf_counter()-start)*1000)
                    speed.append(dict(kind=kind,batch=256,params=sum(v.numel() for v in m.parameters()),
                                      p50_ms=float(np.median(elapsed)),p95_ms=float(np.percentile(elapsed,95))))
    write(a.out/'timing.json',dict(speed=speed,rows=rows,summary=aggregation(rows,['kind','mode','subset'],
        ['ap','auc','far','recall','empirical_recall_fpr01','n','n_pos'])))
if __name__=='__main__':main()

