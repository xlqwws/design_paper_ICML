"""Check fold integrity, reproduce saved decisions and record the exact research inputs."""
from run_shift import ROOT,FLOW,KEY,Rank,raw,read,gap,predict,static_evidence,combine,metric,ShiftVAE,torch,np
from run_shift import argparse,Path,write,json,hashlib,ConformalCalibrator

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();root=args.out
    cfg=json.loads((ROOT/'configs/shift.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    verification=[]
    for src in cfg['domains']+['iot','c17packet']:
        names=KEY if src in ('iot','c17packet') else FLOW
        subjects=cfg['domains'] if src in cfg['domains'] else ['iot']
        for target in subjects:
            data=read(args.input/(target+'.npz'),names)
            directory=root/src
            sp=dict(np.load(directory/(target+'_split.npz')))
            keys=['target_support','target_reference','target_threshold','target_test']
            for i,a in enumerate(keys):
                for b in keys[i+1:]:
                    assert not np.intersect1d(sp[a],sp[b]).size
            for a in keys[:-1]:
                idx=sp[a]
                assert (data['part'][idx]==2).all() and (data['y'][idx]==0).all()
            ix=sp['target_test']
            assert (data['part'][ix]==3).all() and np.array_equal(sp['y'],data['y'][ix])
            rank=Rank(False,raw(data,sp['target_support']))
            normal=rank(raw(data,sp['target_support']))
            reference=normal[torch.linspace(0,len(normal)-1,min(2048,len(normal)),device='cuda').long()]
            test=rank(raw(data,ix));delta=gap(data,ix)
            static=static_evidence(test,reference,cfg['neighbors'])
            for seed in cfg['seeds']:
                model=ShiftVAE(len(names),'liquid',cfg['width'],cfg['latent']).cuda()
                check=directory/f'rank_liquid_{seed}.pt'
                model.load_state_dict(torch.load(check,weights_only=True))
                model.eval()
                saved=dict(np.load(directory/f'rank_liquid_{seed}_{target}.npz'))
                arr=saved['target_rank__endpoint_components']
                regenerated=np.column_stack((static,predict(model,test,delta)))
                np.testing.assert_allclose(arr,regenerated,rtol=1e-5,atol=1e-5)
                for mode in ('both','model_only','concentration'):
                    test_key='target_rank__'+mode
                    y=sp['y']
                    score=saved[test_key]
                    cal=ConformalCalibrator(cfg['alpha']).fit(saved[test_key+'__cal'])
                    assert np.array_equal(cal.predict(score),cal.p_values(score)<=cfg['alpha'])
                timed=data['timed'][ix]
                positive_gap=timed&(data['dt'][ix,1:]>0).any(1)
                verification.append(dict(source=src,target=target,seed=seed,
                    parameters=sum(p.numel() for p in model.parameters()),max_component_error=float(abs(arr-regenerated).max()),
                    windows=len(ix),timed=int(timed.sum()),positive_gap=int(positive_gap.sum()),support=len(sp['target_support']),
                    reference=len(sp['target_reference']),calibration=len(sp['target_threshold'])))
        print(src,'verified',flush=True)
    scripts=[ROOT/'configs/shift.json',ROOT/'src/dlvae_icml/shift_vae.py']+list((ROOT/'scripts').glob('*shift*.py'))+[
        ROOT/'scripts'/p for p in ['run_known_attack.py','diagnose_hoic.py','reserve_hoic.py','irregular_benchmark.py','validation_sensitivity.py']]
    write(root/'audit_manifest.json',dict(checks=verification,weights=len(list(root.rglob('*.pt'))),gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),
        input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.input.glob('*.npz'))},
        code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in scripts}))
if __name__=='__main__':main()

