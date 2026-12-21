"""Exploratory cold-start comparison using benign-only source and target support."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from external_flow_validation import assess,save,sha
from run_shift import Rank
from dlvae_icml.calibration import ConformalCalibrator

class FlowVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(32,64),nn.SiLU(),nn.Linear(64,24))
        self.decode=nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,16))
    def forward(self,x,training=False):
        v,mask=x.chunk(2,dim=-1)
        mu,logvar=self.encode(x).chunk(2,dim=-1)
        var=logvar.clamp(-6,4)
        z=mu+torch.randn_like(mu)*(.5*var).exp() if training else mu
        e=F.smooth_l1_loss(self.decode(z),v,reduction='none')
        rec=(e*mask).sum(-1)/mask.sum(-1).clamp_min(1)
        prior=.5*(mu.square()+var.exp()-var-1).mean(-1)
        if training:return (rec+.05*prior).mean()
        return torch.stack((rec,prior),1)

def gpu(x):return torch.tensor(x,device='cuda',dtype=torch.float32)

def fit(x,seed):
    torch.manual_seed(seed)
    model=FlowVAE().cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for epoch in range(16):
        for q in torch.randperm(len(x),device='cuda').split(512):
            opt.zero_grad(set_to_none=True)
            loss=model(x[q],True)
            loss.backward()
            opt.step()
    return model.eval()

@torch.no_grad()
def scores(net,x,anchor):
    r=[]
    for a in x.split(2048):
        distance=torch.cdist(a,anchor).topk(12,largest=False).values[:,-1]
        r.append(torch.column_stack((net(a),distance)))
    return torch.cat(r).cpu().numpy()

def upper_score(cal,x):
    return np.column_stack([-np.log((1+len(k)-np.searchsorted(np.sort(k),s,'left'))/(1+len(k)))
                            for k,s in zip(cal.T,x.T)])

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--external',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    out=a.out/'oneclass'
    assert not out.exists()
    out.mkdir()
    save(out/'protocol.json',dict(method='masked ordinary point VAE and distance to normal support',
        exploratory=True,train='normal from 2018-02-14 and 2018-02-15',comparison='source ranks and earlier target ranks',
        target_split='chronological thirds by fractions 0.35 and 0.64 for support, reference, and calibration',
        alpha=.005,seeds=[11,22,33,44,55],script=sha(Path(__file__))))
    source=[]
    for day in ['14-02-2018','15-02-2018']:
        with np.load(a.out/'source'/(day+'.npz')) as f:
            source.append(f['x'][np.flatnonzero(f['benign'])[::32]])
    source=np.concatenate(source)
    source_reference=source[::8]
    anchors=source[::13][:2048]
    cal_file=a.out/'source/16-02-2018.npz'
    rows=[]
    for seed in [11,22,33,44,55]:
        normal=Rank(False,gpu(source)[None])
        def apply(transform, x):return transform(gpu(x)[:,None])[:,0]
        net=fit(apply(normal,source),seed)
        torch.save(net.state_dict(),out/f'oneclass_{seed}.pt')
        with np.load(cal_file) as z:
            source_cal=z['x'][np.flatnonzero(z['benign'])[::8]]
        for tag in ['portmap','insdn','udplag']:
            with np.load(a.external/(tag+'.npz')) as z:d=dict(z)
            earlier=np.flatnonzero(d['benign']&d['earlier'])
            earlier=earlier[np.argsort(d['time'][earlier],kind='stable')]
            te=np.flatnonzero((d['benign']|d['ddos'])&~d['earlier'])
            y=d['ddos'][te]
            blocks=np.column_stack((d['capture'][te],d['bin'][te]//30))
            # Fixed chronology split. Equal source and target policy information is retained.
            i,j=int(len(earlier)*.35),int(len(earlier)*.64)
            for mode in ('source_only','target_past'):
                if mode=='source_only':
                    normalizer,ar,r,c=normal,anchors,source_reference,source_cal
                else:
                    ar=d['x'][earlier[:i]]
                    normalizer=Rank(False,gpu(ar)[None])
                    r=d['x'][earlier[i:j]]
                    c=d['x'][earlier[j:]]
                ar=apply(normalizer,ar)
                reference=scores(net,apply(normalizer,r),ar)
                cs=upper_score(reference,scores(net,apply(normalizer,c),ar))
                ts=upper_score(reference,scores(net,apply(normalizer,d['x'][te]),ar))
                out_scores={}
                for method,index in [('vae',[0,1]),('knn',[2]),('combined',[0,1,2])]:
                    cal,score=cs[:,index].mean(1),ts[:,index].mean(1)
                    cc=ConformalCalibrator(.005).fit(cal)
                    out_scores[method]=score
                    rows.append(dict(seed=seed,method=method,dataset=tag,policy=mode,n_cal=len(cal),
                        **assess(score,y,cc.predict(score)==1,blocks)))
                np.savez_compressed(out/f'{tag}_{mode}_{seed}.npz',row=te,**out_scores)
        print(seed,'benign-only models tested',flush=True)
    save(out/'results.json',rows)
if __name__=='__main__':main()

