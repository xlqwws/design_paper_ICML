"""Recompute the fixed model and intervene on context, keeping flow features fixed."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from external_flow_validation import assess,save
from run_budget_vae import ROOT,gpu,summaries,context_input,context_static,score_head
from run_shift import Rank,ShiftVAE,predict
from dlvae_icml.budget_vae import BudgetFlowHead

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--external',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    cfg=json.loads((ROOT/'configs/external_budget.json').read_text())
    with np.load(a.out/'normalization_budget.npz') as z:
        rank=Rank(False,gpu(z['flow_rank_anchor'])[None])
        offset=z['context_center'];scl=z['context_scale']
    previous=json.loads((a.out/'budget_results.json').read_text())
    rows=[]
    errors=[]
    for site in cfg['targets']:
        with np.load(a.external/(site+'.npz')) as z:d=dict(z)
        w,ix,_=summaries(d,cfg['period_seconds'],cfg['window'])
        x,dt=context_input(w,offset,scl)
        static=context_static(x[:,:,:4].cpu().numpy())
        for seed in cfg['seeds']:
            v=ShiftVAE(4,'liquid',cfg['width'],cfg['latent']).cuda()
            v.load_state_dict(torch.load(a.out/f'context_liquid_{seed}.pt',weights_only=True,map_location='cuda'))
            v.eval()
            with np.load(a.out/f'context_liquid_{seed}_norm.npz') as n:
                deep=np.clip((predict(v,x,dt)-n['center'])/n['scale'],-10,10)
            ctx=np.column_stack((static,deep))
            m=BudgetFlowHead(32,ctx.shape[-1],'bounded',cfg['context_bound']).cuda()
            m.load_state_dict(torch.load(a.out/f'head_flow_tail_context_{seed}.pt',weights_only=True,map_location='cuda'))
            m.eval()
            with np.load(a.out/f'{site}_flow_tail_context_{seed}.npz') as z:
                select=z['row'];stored=z['score']
            future=(~d['earlier'])&(d['benign']|d['ddos'])
            eligible=np.flatnonzero(future|(d['earlier']&d['benign']))
            assert np.array_equal(eligible[future[eligible]],select)
            active=future[eligible]
            u=rank(gpu(d['x'][eligible,None]))[:,0]
            score=score_head(m,u,ctx,ix[eligible])[active]
            np.testing.assert_allclose(score,stored,atol=1e-5,rtol=1e-5)
            errors.append(float(abs(score-stored).max()))
            # Construct the anchor directly so that replacing context by zero
            # does not inadvertently keep a learned context-branch bias.
            anchor=torch.cat([m.anchor(m.encoder(q)).squeeze(-1) for q in u.split(8192)]).cpu().numpy()[active]
            rng=np.random.default_rng(108)
            assignment=ix[eligible].copy()
            for k in np.unique(d['capture'][eligible]):
                subset=np.flatnonzero(d['capture'][eligible]==k)
                assignment[subset]=rng.permutation(assignment[subset])
            swapped=score_head(m,u,ctx,assignment)[active]
            t=next(r['threshold'] for r in previous if r['dataset']==site and r['seed']==seed and
                   r['method']=='flow_tail_context' and r['policy']=='source_only')
            t=np.inf if t is None else t
            assert np.all(((anchor-t).__abs__()<=cfg['context_bound']+1e-5)|((swapped>t)==(score>t)))
            for key,v in [('observed',score),('anchor',anchor),('shuffled_context',swapped)]:
                rows.append(dict(dataset=site,seed=seed,condition=key,
                   guaranteed_margin_fraction=float((abs(anchor-t)>cfg['context_bound']).mean()),
                   **assess(v,d['ddos'][select],v>t,np.column_stack((d['capture'][select],d['bin'][select]//30)))))
        print(site,'context replayed',flush=True)
    save(a.out/'context_replay.json',dict(results=rows,max_replay_error=max(errors)))
if __name__=='__main__':main()

