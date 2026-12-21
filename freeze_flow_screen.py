"""Export the exact HOIC screening rule from the earlier development run."""
import hashlib
import shutil
from run_prospective import ROOT,argparse,Path,np,json,torch,dump,ConformalCalibrator
from prospective_flow_screen import frame,score
from run_shift import FLOW,Rank,read,get,raw
from run_known_attack import nn

SEEDS=(11,22,33,44,55)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def classifier(device):
    return nn.Sequential(nn.Linear(32,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1),
                         nn.Linear(96,48),nn.SiLU(),nn.Linear(48,1)).to(device)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--project',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    root=args.project
    prior=root/'runs/shift_20261210'
    run=root/'runs/prospective_20261210'
    out=args.out
    assert not out.exists()
    out.mkdir(parents=True)
    source=read(prior/'panel/c18.npz',FLOW)
    anchor=source['x'][get(source,0)]
    rank=Rank(False,raw(source,get(source,0)))
    models=[]
    for seed in SEEDS:
        key=f'known_c18_{seed}.pt'
        shutil.copy2(prior/key,out/key)
        model=classifier('cuda')
        model.load_state_dict(torch.load(out/key,map_location='cuda',weights_only=True))
        models.append(model.eval())
    path=Path('D:/dataset/CSECICIDS2018/Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv')
    x,bins,labels,_=frame(path)
    keep=np.char.lower(labels)=='benign'
    raw_cal=score(models,rank,x[keep])
    rate=np.load(run/'panel/15-02-2018_features.npy')[:,0][bins[keep]]
    spread=lambda q,floor:max(float(np.quantile(q,.75)-np.quantile(q,.25)),floor)
    medians=np.array([np.median(raw_cal),np.median(rate)],dtype='f')
    scales=[spread(raw_cal,.001),spread(rate,.1)]
    res=(raw_cal-medians[0])/scales[0]+(rate-medians[1])/scales[1]
    with np.load(run/'hoic_flow_screen_scores.npz') as previous:
        expected=previous['cal_equal_burst_context']
    np.testing.assert_array_equal(expected,res)
    cc=ConformalCalibrator(.005).fit(expected)
    np.savez_compressed(out/'normalization.npz',rank_anchor=anchor,median=medians,scale=scales,calibration=expected)
    dump(out/'freeze.json',dict(alpha=.005,decision='strictly greater than threshold',threshold=cc.threshold_,
         fields=FLOW,seed_weights=list(SEEDS),fusion_weights=[1,1],period_s=10,n_cal=len(expected),
         source_capture_sha256=sha(path),score='(mean MLP logits-m0)/s0 + (log1p(completed-flow count)-m1)/s1',
         target_calibration='first chronological 20% time, eligible observed benign flows only, minimum 199 at .005; any remaining flows tested',
         scope='source constants fully frozen; target recalibration is a parallel pre-specified operation',
         reported_budget=.01,expected_replay_exact=True,code={k:sha(ROOT/'scripts'/k) for k in [
             'freeze_flow_screen.py','prospective_flow_screen.py','run_shift.py']},
         archive={p.name:sha(p) for p in out.iterdir()}))
    print('Frozen threshold',cc.threshold_,'using',len(expected),'benign flows',flush=True)
if __name__=='__main__':main()

