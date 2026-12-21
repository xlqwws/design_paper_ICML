"""Export calibration constants and verify full end-to-end scoring on stored windows."""
from run_panel import ROOT,build,dump,argparse,torch,np,json,Path,make_model,time
from run_persistence import point
from dlvae_icml.persistence import PersistentDLVAE
from dlvae_icml.calibration import ConformalCalibrator

@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--panel',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    cfg=json.loads((ROOT/'configs/panel.json').read_text())
    hp=json.loads((ROOT/'configs/persistence.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(2)
    for src in ('c17','c18','unsw','iot'):
        parts,meta=build(args.panel,src,src)
        d=len(meta['features'])
        folder=args.out/(src+'-'+src)
        v=torch.tensor(parts['val']['x'],device='cuda')
        x=torch.tensor(parts['test']['x'],device='cuda')
        export=[]
        for seed in cfg['seeds']:
            nets=[]
            for kind in ('legacy','liquid'):
                m=make_model(kind,d,cfg).cuda()
                m.load_state_dict(torch.load(args.out/src/(kind+'_'+str(seed)+'.pt'),map_location='cuda',weights_only=True))
                nets.append(m.eval())
            ref=point(nets[0],v)[:,-1]
            scale=max(float(np.median(ref)),1e-6)
            q=float(np.quantile(np.log1p(ref/scale),hp['q']))
            with np.load(folder/('persistent_%d.npz'%seed)) as ar:
                c=ConformalCalibrator(.01).fit(ar['cal__persistent'])
                expected=ar['test__persistent']
            net=PersistentDLVAE(*nets,scale,q,c.threshold_,hp['cap'],hp['increment']).cuda()
            score=torch.cat([net(b)['score'] for b in x.split(4096)]).cpu().numpy()
            np.testing.assert_allclose(score,expected,atol=1e-5,rtol=1e-5)
            flips=int((c.predict(score)!=c.predict(expected)).sum())
            assert not flips
            result=dict(seed=seed,scale=scale,q=q,threshold=c.threshold_,decision_mismatches=flips,max_error=float(np.max(abs(score-expected))),
                        parameters=sum(p.numel() for p in net.parameters()))
            if seed==11:
                times=[]
                for _ in range(10):net(x[:256])
                torch.cuda.synchronize()
                for _ in range(100):
                    t=time.perf_counter();net(x[:256]);torch.cuda.synchronize();times.append(1000*(time.perf_counter()-t))
                result.update(p50_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),windows_s=256000/np.mean(times))
            export.append(result)
        dump(folder/'detector.json',dict(constants=export,features=meta['features'],center=meta['center'],scale=meta['scale']))
        print(src,export[0],flush=True)
if __name__=='__main__':main()

