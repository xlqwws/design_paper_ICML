"""Controlled irregular sampling with disjoint simulated systems and gap-range shift."""
from run_shift import train,predict,write,torch,np,argparse,Path,ROOT,json
from sklearn.metrics import average_precision_score

def generate(seed,n,extreme,positive=False):
    rng=np.random.default_rng(seed)
    gap=np.exp(rng.uniform(-2,2 if extreme else 1,size=(n,8))).astype('f')
    mark=rng.choice([-1.,1.],(n,8)).astype('f')
    state=rng.normal(0,.6,n).astype('f')
    values=[]
    y=(rng.uniform(size=n)<.2)&positive
    for t in range(8):
        if t:
            rate=np.exp(.85*mark[:,t-1])
            if t==7:
                # Swap persistence regimes at the final transition for contextual anomalies.
                rate=np.where(y,1/rate,rate)
            state=state*np.exp(-rate*gap[:,t])+.65*mark[:,t-1]
        values.append(state+.10*rng.normal(size=n))
    values=np.array(values,dtype='f').T
    x=np.stack([values,mark,np.ones_like(values),np.ones_like(values)],-1)
    return torch.tensor(x,device='cuda'),torch.tensor(gap,device='cuda'),y

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    cfg.update(epochs=30,batch=512)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=[]
    for seed in cfg['seeds']:
        x,d,_=generate(seed,18000,False)
        v,dv,_=generate(seed+100,4000,False)
        for kind in cfg['models']:
            model,history,epoch=train(x,d,v,dv,kind,seed,cfg)
            torch.save(model.state_dict(),args.out/f'irregular_{kind}_{seed}.pt')
            for extreme in (False,True):
                xq,dq,y=generate(seed+200,5000,extreme,True)
                p=predict(model,xq,dq)[:,0]
                assert len(np.unique(y))==2
                rows.append(dict(seed=seed,kind=kind,test='wide' if extreme else 'matched',epoch=epoch,
                                 mean_benign_nll=float(p[~y].mean()),ap=float(average_precision_score(y,p)),history=history))
            print(seed,kind,flush=True)
    write(args.out/'irregular.json',rows)
if __name__=='__main__': main()

