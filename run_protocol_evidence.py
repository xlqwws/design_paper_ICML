"""Freeze supervised anchor alarms and add normal-trained protocol evidence."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dlvae_icml.calibration import ConformalCalibrator
from dlvae_icml.protocol_evidence import ProtocolEvidence
from external_flow_validation import save, sha
from run_anchor_residual import ROOT, anchor, metrics
from run_distribution import load, nullable, prepare_fit, sample
from run_multiscale import fit_scale, prepared, to_device


CFG = dict(scales_seconds=[2, 10, 60, 300], history_bins=4, seeds=[11, 22, 33],
           epoch=10, batch=512, extra_alpha=.0025, clock_seconds=1.)
CELLS = ('liquid', 'gru', 'point')
BRANCHES = ('liquid', 'gru', 'point', 'raw', 'no_protocol')
TESTS = ('iomt_held_dos', 'iomt_new_ddos', 'iiot_udp_mixed', 'iiot_fragment_mixed')


def network(kind):
    return ProtocolEvidence(CFG['scales_seconds'], kind).cuda()


def context(data, indices, scales):
    data = dict(data, x=np.column_stack((data['x'], data['protocol'])))
    p = prepared(data, indices, CFG['clock_seconds'], CFG)
    x, w, m, q = to_device(p, scales, 'point')
    # Keep protocol observations in units of fractions. Morphology uses robust source scaling.
    return x, w, m, q


def sensors(args):
    return {
        'source': [args.data / f'iomt_background_{i}.npz' for i in range(5, 9)],
        'industrial': sorted(args.data.glob('iiot_cal_*.npz')),
    }


def fit(args):
    paths = [args.data / (name + '.npz') for name in ('iomt_train_ddos', 'iomt_background_1', 'iomt_background_2')]
    raw = [load(p) for p in paths]
    indices = [sample(np.flatnonzero(d['benign']), 6500) for d in raw]
    med, spread = fit_scale(np.concatenate([d['x'][ix] for d, ix in zip(raw, indices)]))
    scales = np.r_[med, [0.] * 3], np.r_[spread, [1.] * 3]
    packs = [context(d, ix, scales) for d, ix in zip(raw, indices)]
    fit_input = [torch.cat([p[i] for p in packs]) for i in range(4)]
    np.savez_compressed(args.out / 'scale.npz', center=scales[0], spread=scales[1])
    trial = {}
    for kind in CELLS:
        for seed in CFG['seeds']:
            torch.manual_seed(seed)
            m = network(kind)
            optimizer = torch.optim.AdamW(m.parameters(), lr=.002)
            history = []
            for _ in range(CFG['epoch']):
                losses = []
                for step in torch.randperm(len(fit_input[0]), device='cuda').split(CFG['batch']):
                    loss = m(*(p[step] for p in fit_input), training=True)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 4.)
                    optimizer.step()
                    losses.append(loss.detach())
                history.append(float(torch.stack(losses).mean()))
            assert np.isfinite(history).all()
            tag = f'{kind}_{seed}'
            torch.save(m.state_dict(), args.out / (tag + '.pt'))
            trial[tag] = dict(parameters=sum(p.numel() for p in m.parameters()), loss=history)
            print(tag, history[-1], flush=True)
    save(args.out / 'fit.json', dict(config=CFG, training=trial, training_rows=[len(i) for i in indices],
        inputs={str(p): sha(p) for p in paths},
        artifacts={p.name: sha(p) for p in args.out.iterdir() if p.suffix in ('.pt', '.npz')},
        code={str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__).resolve(),
              ROOT/'src/dlvae_icml/protocol_evidence.py',ROOT/'scripts/prepare_protocol_evidence.py')},
        gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda))


class Scorer:
    def __init__(self, args):
        m = json.loads((args.out/'fit.json').read_text())
        assert m['config'] == CFG
        assert all(sha(args.out/name) == v for name,v in m['artifacts'].items())
        assert all(sha(ROOT/name) == v for name,v in m['code'].items())
        n = load(args.out/'scale.npz')
        self.scales = n['center'], n['spread']
        self.models = {}
        for kind in CELLS:
            group = []
            for seed in CFG['seeds']:
                model = network(kind)
                model.load_state_dict(torch.load(args.out/f'{kind}_{seed}.pt',weights_only=True,map_location='cuda'))
                group.append(model.eval())
            self.models[kind] = group

    @torch.no_grad()
    def __call__(self, data, indices):
        p = context(data, indices, self.scales)
        s = {}
        for kind, models in self.models.items():
            s[kind] = np.mean([torch.cat([m(*(v[j:j+4096] for v in p)).cpu()
                          for j in range(0,len(indices),4096)]).numpy() for m in models], axis=0)
        s['raw'] = data['protocol'][indices].max(axis=1)
        s['no_protocol'] = np.zeros(len(indices), dtype='f')
        return s


def seal(args):
    model = Scorer(args)
    prev = json.loads((args.previous/'seal.json').read_text())
    scopes = {}
    ledger = {}
    for scope, paths in sensors(args).items():
        assert len(paths) == 4
        batches = []
        for i,path in enumerate(paths):
            d = load(path)
            ix = sample(np.flatnonzero(d['benign']), 15000)
            scores = model(d,ix)
            batches.append(scores)
            ledger.update({f'{scope}__{i}__{k}':v for k,v in scores.items()})
        cuts,_ = prepare_fit(None,batches,CFG['extra_alpha'])
        scopes[scope] = dict(anchors=prev['scopes'][scope]['limits']['worst_batch'],
            branch={k:nullable(v) for k,v in cuts['worst_batch'].items()},
            inputs={str(p):sha(p) for p in paths})
    np.savez_compressed(args.out/'calibration.npz',**ledger)
    save(args.out/'seal.json',dict(parent=sha(args.previous/'seal.json'),weights=sha(args.out/'fit.json'),
         scopes=scopes,scores=sha(args.out/'calibration.npz')))
    print('Sealed protocol branch alongside original numeric kNN thresholds',flush=True)


def above(score, cutoff):
    return score > (cutoff if cutoff is not None else np.inf)


def matched_locations(data, test, base_alarm):
    normal = data['benign'][test]
    labels = data['attack'][test]
    _, atom = np.unique(data['x'][test],axis=0,return_inverse=True)
    overlap = (np.bincount(atom,weights=normal)>0)[atom]
    raw = data['protocol'][test].max(1)>0
    missed = labels & ~base_alarm
    return dict(attack=int(labels.sum()),anchor_misses=int(missed.sum()),
        attack_shape_shared_with_normal=int((labels&overlap).sum()),
        missed_with_protocol_observation=int((missed&raw).sum()),
        benign_with_protocol_observation=int((normal&raw).sum()))


def evaluate(args):
    model = Scorer(args)
    seal = json.loads((args.out/'seal.json').read_text())
    assert seal['parent']==sha(args.previous/'seal.json') and seal['weights']==sha(args.out/'fit.json')
    save(args.out/'test_lock.json',dict(seal=sha(args.out/'seal.json'),
        inputs={tag:sha(args.data/(tag+'.npz')) for tag in TESTS}))
    results=[]
    diagnostics={}
    for tag in TESTS:
        d=load(args.data/(tag+'.npz'))
        ix=np.flatnonzero(d['attack']|d['benign'])
        blocks=[model(d,ix[j:j+35000]) for j in range(0,len(ix),35000)]
        scores={k:np.concatenate([p[k] for p in blocks]) for k in BRANCHES}
        scope_names=('source','industrial') if tag.startswith('iiot') else ('source',)
        previous_tag={'iiot_udp_mixed':'iiot_udp','iiot_fragment_mixed':'iiot_fragment'}.get(tag,tag)
        mixed=d['mixed'][ix]
        for scope in scope_names:
            past=load(args.previous/f'{previous_tag}_{scope}.npz')
            np.testing.assert_array_equal(ix,past['rows'])
            thresholds=seal['scopes'][scope]
            base=above(past['knn'],thresholds['anchors']['knn'])
            old=above(past['liquid'],thresholds['anchors']['liquid'])
            pred={'knn':base,'previous_liquid':old}
            for k in BRANCHES:
                branch=above(scores[k],thresholds['branch'][k])
                pred[k]=base|branch
            pred['only_protocol']=above(scores['liquid'],thresholds['branch']['liquid'])
            diagnostics[tag+'__'+scope]=matched_locations(d,ix[mixed],base[mixed])
            shots=d['capture'][ix]
            minute=d['time'][ix]//60000000
            coords=np.column_stack((shots,minute))
            y=d['attack'][ix]
            w=d['weight'][ix]
            np.savez_compressed(args.out/f'{tag}_{scope}.npz',rows=ix,**scores,**{'alarm__'+k:v for k,v in pred.items()})
            for group in [-1,*np.unique(shots)]:
                use=mixed if group==-1 else mixed&(shots==group)
                if not use.any() or np.unique(y[use]).size!=2:
                    continue
                for method,a in pred.items():
                    results.append(dict(site=tag,scope=scope,capture=int(group),method=method,
                      added_tp=int((a&~base&y&use).sum()),added_fp=int((a&~base&~y&use).sum()),
                      **metrics(y[use],a[use],w[use],coords[use])))
        print(tag,len(ix),flush=True)
    save(args.out/'results.json',results)
    save(args.out/'diagnostics.json',diagnostics)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('work/protocol_data'))
    parser.add_argument('--previous',type=Path,default=Path('work/local_run'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=['fit','seal','evaluate'],required=True)
    a=parser.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    assert torch.cuda.is_available()
    {'fit':fit,'seal':seal,'evaluate':evaluate}[a.stage](a)


if __name__=='__main__':
    main()
