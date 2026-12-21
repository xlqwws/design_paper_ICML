"""Replay score ledgers, verify timestamps and produce a research release manifest."""
from run_prospective import ROOT,argparse,Path,json,np,torch,verify,digest,windows,raw_scores,evidence,ConformalCalibrator,dump

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    cfg=json.loads((ROOT/'configs/prospective.json').read_text())
    torch.backends.cuda.matmul.allow_tf32=False;torch.set_num_threads(2)
    frozen=verify(a,cfg)
    assert len(frozen['weights'])==15
    commissioning=json.loads((a.out/'commissioned.json').read_text())
    source=json.loads((a.input/'source_audit.json').read_text())
    external=json.loads((a.input/'evaluation_audit.json').read_text())
    assert set(source).isdisjoint(external)
    ready=[];max_error=0.
    for day in [cfg['hoic_day']]+cfg['late_days']+['iscx']:
        x=np.load(a.input/(day+'_features.npy'))
        start=4*3600//cfg['bin_seconds'] if day=='iscx' else 0
        q,end,_=windows(x,start,len(x),cfg['window'])
        with np.load(a.out/(day+'_ledger.npz')) as ledger:
            assert np.array_equal(ledger['bin'],end)
            if day=='iscx':assert end.min()*cfg['bin_seconds']>=4*3600
            for tag in ('source','target') if day=='iscx' else ('source',):
                archive=a.out/f'commission_{tag}.npz'
                assert digest(archive)==commissioning[tag]['sha256']
                with np.load(archive) as s:
                    ref={k[4:]:s[k] for k in s.files if k.startswith('ref_')}
                    result=evidence(ref,raw_scores(a,cfg,s['fit'],q))
                    for kind,score in result.items():
                        for policy,alpha in [('nominal',cfg['alpha']),('conservative',cfg['conservative_alpha'])]:
                            k=f'{tag}__{kind}__{policy}'
                            error=abs(score-ledger[k+'_score']).max()
                            assert error<=1e-6,(day,k,error)
                            max_error=max(float(error),max_error)
                            cc=ConformalCalibrator(alpha).fit(s['cal_'+kind])
                            assert np.array_equal(ledger[k+'_alert'],(cc.predict(score)==1)&ledger['active'])
                            ready.append((day,k))
    dump(a.out/'audit.json',dict(n_models=15,replayed_score_ledgers=len(ready),max_abs_error=max_error,
         model_manifest=digest(a.out/'frozen.json'),commission_manifest=digest(a.out/'commissioned.json'),
         file_sha256={f.name:digest(f) for f in sorted(a.out.iterdir()) if f.is_file() and f.name!='audit.json'},
         data_sha256={f.name:digest(f) for f in sorted(a.input.iterdir()) if f.is_file()}))
    print('Verified',len(ready),'decisions across frozen score ledgers',flush=True)
if __name__=='__main__':main()

