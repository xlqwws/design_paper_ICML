"""Quantify calibration shift with the same fixed scores under three label budgets."""
from run_shift import argparse,Path,np,write,metric,ConformalCalibrator
from collections import defaultdict

def evaluate(data,ix,s,external):
    y=data['y'][ix]
    family=data['family'][ix]
    caps=data['capture'][ix]
    notes=[]
    for cap in np.unique(caps[np.char.find(family,'HOIC')>=0]):
        all_idx=np.flatnonzero(caps==cap)
        all_idx=all_idx[np.argsort(data['row'][ix[all_idx]])]
        prefix=all_idx[:len(all_idx)//5]
        suffix=all_idx[len(all_idx)//5:]
        benign_prefix=prefix[y[prefix]==0]
        benign_all=all_idx[y[all_idx]==0]
        # Spread the diagnostic reference over the day. Keep all reference windows
        # separate from the evaluated suffix and label the design retrospective.
        retrospective=benign_all[::4]
        common=suffix[~np.isin(suffix,retrospective)]
        subset=common[(y[common]==0)|(np.char.find(family[common],'HOIC')>=0)]
        for name,c in [('external_day',external),('verified_prefix',s[benign_prefix]),('same_day_retrospective',s[retrospective])]:
            if not len(c):continue
            cc=ConformalCalibrator(.01).fit(c)
            notes.append(dict(capture=int(cap),calibration=name,n_cal=len(c),prefix_n=len(prefix),prefix_benign=len(benign_prefix),
                all_day_benign=len(benign_all),finite=bool(np.isfinite(cc.threshold_)),**metric(y[subset],s[subset],cc)))
    return notes

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    data=dict(np.load(a.input/'c18.npz'))
    rows=[]
    for src in ('c17','c18'):
        for seed in (11,22,33,44,55):
            with np.load(a.out/f'known_{src}_c18_{seed}_source.npz') as d:
                rows.extend(dict(r,source=src,seed=seed,method='known') for r in evaluate(data,d['test_idx'],d['score'],d['cal']))
            with np.load(a.out/src/'c18_split.npz') as d: ix=d['target_test']
            with np.load(a.out/src/f'rank_liquid_{seed}_c18.npz') as d:
                for mode in ('both','concentration','model_only'):
                    key='target_rank__'+mode
                    rows.extend(dict(r,source=src,seed=seed,method=mode) for r in evaluate(data,ix,d[key],d[key+'__cal']))
    write(a.out/'hoic_diagnostics.json',rows)
if __name__=='__main__':main()

