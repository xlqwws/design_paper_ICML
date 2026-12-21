"""Train distribution-aware DL-VAE and evaluate frozen capture-batch thresholds."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from dlvae_icml.calibration import ConformalCalibrator
from dlvae_icml.multiscale_vae import MultiScaleVAE
from external_flow_validation import assess, save, sha
from run_multiscale import activity, distance, fit_scale, gpu, prepared, to_device


ROOT = Path(__file__).resolve().parents[1]
CHANNELS = {'liquid': np.arange(14), 'gru': np.arange(14), 'point': np.arange(14),
            'volume': np.arange(14), 'morphology': np.arange(6),
            'no_iat': np.r_[0:6, 10:14], 'no_length': np.arange(10)}


def load(path):
    with np.load(path) as data:
        return dict(data)


def view(pack, kind):
    x, history, valid, q = pack
    k = CHANNELS[kind]
    dim = x.shape[1]
    return x[:, k], history[..., np.r_[k, dim + k, 2 * dim]], valid, q


def net(cfg, kind):
    width = len(CHANNELS[kind])
    cell = kind if kind in ('gru', 'point') else 'liquid'
    return MultiScaleVAE(width, 2 * width + 1, cfg['scales_seconds'], cell,
                         resolution_multiple=cfg['min_resolution_multiple']).cuda()


def device(pack, scale, kind):
    k = CHANNELS[kind]
    return to_device(view(pack, kind), (scale[0][k], scale[1][k]), kind)


def fit(a, cfg):
    rng = np.random.default_rng(56)
    packs = []
    for day in cfg['source_train']:
        d = load(a.data / (day + '.npz'))
        normal = np.flatnonzero(d['benign'])
        for q in (1, 10, 60):
            ix = rng.choice(normal, cfg['train_per_day_per_precision'], replace=False)
            packs.append(prepared(d, ix, q, cfg))
    pack = tuple(np.concatenate(values) for values in zip(*packs))
    scale = fit_scale(pack[0])
    np.savez_compressed(a.out / 'source_scale.npz', center=scale[0], spread=scale[1])
    history = {}
    for kind in CHANNELS:
        packed = device(pack, scale, kind)
        for seed in cfg['seeds']:
            torch.manual_seed(seed)
            model = net(cfg, kind)
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            losses = []
            for _ in range(cfg['epochs']):
                sums = []
                for i in torch.randperm(len(pack[0]), device='cuda').split(cfg['batch']):
                    opt.zero_grad(set_to_none=True)
                    loss = model(*(v[i] for v in packed), loss=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    opt.step()
                    sums.append(loss.detach())
                losses.append(float(torch.stack(sums).mean()))
            assert np.isfinite(losses).all()
            key = f'{kind}_{seed}'
            torch.save(model.state_dict(), a.out / (key + '.pt'))
            history[key] = dict(loss=losses, parameters=sum(p.numel() for p in model.parameters()))
            print(key, losses[-1], flush=True)
    code = [Path(__file__), ROOT / 'configs/distribution.json', ROOT / 'scripts/run_multiscale.py',
            ROOT / 'src/dlvae_icml/multiscale_vae.py', ROOT / 'src/dlvae_icml/calibration.py',
            ROOT / 'scripts/prepare_distribution.py']
    save(a.out / 'freeze.json', dict(config=cfg, training=history, n=len(pack[0]),
        device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        code={str(p.resolve().relative_to(ROOT)): sha(p) for p in code},
        weights={p.name: sha(p) for p in a.out.glob('*.pt')},
        scale=sha(a.out / 'source_scale.npz'),
        train_inputs={day: sha(a.data / (day + '.npz')) for day in cfg['source_train']},
        threshold_policy='worst capture quantile primary; pooled quantile comparator; strict cutoff',
        primary='liquid with distribution moments and causal multi-scale context'))


def verify(a, cfg):
    lock = json.loads((a.out / 'freeze.json').read_text())
    assert lock['config'] == cfg
    for key, base in [('code', ROOT), ('weights', a.out)]:
        assert all(sha(base / p) == h for p, h in lock[key].items())
    assert sha(a.out / 'source_scale.npz') == lock['scale']
    assert all(sha(a.data / (d + '.npz')) == h for d, h in lock['train_inputs'].items())


def descriptor(pack, scale, context=True):
    x, w, valid, q = pack
    center, spread = scale
    point = np.clip((x - center) / spread, -15, 15)
    if not context:
        return point.astype('f')
    sizes = np.array([2, 10, 60, 300])
    selected = valid & (sizes[None, :, None] >= 4 * q[:, None, None])
    mean = np.clip((w[..., :14] - center) / spread, -15, 15)
    sd = np.clip(w[..., 14:28] / spread, 0, 15)
    hist = np.concatenate((mean, sd), axis=-1)
    history = (hist * selected[..., None]).sum(2) / np.maximum(selected.sum(2)[..., None], 1)
    return np.column_stack((point, .35 * history.reshape(len(x), -1))).astype('f')


class Scorer:
    def __init__(self, a, cfg, support, scale):
        self.cfg, self.scale = cfg, scale
        self.models = {}
        for kind in CHANNELS:
            self.models[kind] = []
            for seed in cfg['seeds']:
                m = net(cfg, kind)
                m.load_state_dict(torch.load(a.out / f'{kind}_{seed}.pt', weights_only=True, map_location='cuda'))
                self.models[kind].append(m.eval())
        self.ref = {}
        for key in ('knn', 'knn_point'):
            x = descriptor(support, scale, context=key == 'knn')
            self.ref[key] = x[::max(1, len(x) // 1536)][:1536]
        scores = self.raw(support)
        self.fusion = tuple(np.quantile(scores[k], [.50,.90]) for k in ('liquid','knn'))

    @torch.no_grad()
    def raw(self, pack):
        result = {}
        for kind, models in self.models.items():
            p = device(pack, self.scale, kind)
            trials = []
            for model in models:
                pred = torch.cat([model(*(v[i:i + 4096] for v in p)).cpu()
                                  for i in range(0, len(p[0]), 4096)]).numpy()
                trials.append(pred[:, 0] + .15 * pred[:, 1])
            result[kind] = np.mean(trials, axis=0)
        for key, ref in self.ref.items():
            result[key] = distance(descriptor(pack, self.scale, context=key == 'knn'), ref)
        result['count'] = activity(pack, self.cfg['scales_seconds'])
        return result

    def __call__(self, pack):
        s = self.raw(pack)
        parts = [np.log1p(np.maximum(0., (s[k] - q[0]) / max(.02,q[1] - q[0])))
                 for k,q in zip(('liquid','knn'), self.fusion)]
        s['liquid_knn'] = np.mean(parts, axis=0)
        return s


def chrono(d, ix):
    return ix[np.argsort(d['time'][ix], kind='stable')]


def sample(ix, cap, seed=922):
    if len(ix) <= cap:
        return ix
    return np.sort(np.random.default_rng(seed).choice(ix, cap, replace=False))


def capture_pack(d, ix, precision, cfg):
    return prepared(d, ix, precision, cfg)


def prepare_fit(score, batches, alpha):
    by_batch = {key: [ConformalCalibrator(alpha).fit(s[key]).threshold_ for s in batches]
                for key in batches[0]}
    cutoffs = {'worst_batch': {key: max(t) for key, t in by_batch.items()},
               'pooled': {key: ConformalCalibrator(alpha).fit(np.concatenate([s[key] for s in batches])).threshold_
                          for key in by_batch}}
    return cutoffs, by_batch


def nullable(value):
    return float(value) if np.isfinite(value) else None


def evaluate(a, cfg, title, reference, scale, batches, tests, prefix):
    scorer = Scorer(a, cfg, reference, scale)
    cal_scores = [scorer(v) for _, v in batches]
    cutoffs, raw = prepare_fit(scorer, cal_scores, cfg['alpha'])
    frozen = dict(batches={name: len(v[0]) for name,v in batches},
                  by_batch={k: [nullable(v) for v in x] for k,x in raw.items()},
                  cutoffs={p: {k:nullable(v) for k,v in s.items()} for p,s in cutoffs.items()})
    save(a.out / (prefix + '_thresholds.json'), frozen)
    np.savez_compressed(a.out / (prefix + '_cal_scores.npz'),
        **{f'{j}__{kind}': value for j,b in enumerate(cal_scores) for kind,value in b.items()})
    rows = []
    for name, d, ix, precision, folds in tests:
        scores = scorer(capture_pack(d, ix, precision, cfg))
        np.savez_compressed(a.out / f'{prefix}_{name}_scores.npz', row=ix, **scores)
        y = d['attack'][ix]
        block = np.column_stack((d['capture'][ix], d['time'][ix] // 300000000))
        for fold, good in folds.items():
            for policy, limits in cutoffs.items():
                for kind, v in scores.items():
                    pred = v[good] > limits[kind]
                    base = dict(site=title, test=name, precision=precision, fold=fold, policy=policy, method=kind,
                                cutoff=nullable(limits[kind]))
                    if y[good].any() and (~y[good]).any():
                        rows.append(dict(base, **assess(v[good], y[good], pred, block[good])))
                    elif (~y[good]).all():
                        n = int(good.sum())
                        fp = int(pred.sum())
                        rows.append(dict(base, benign=n, fp=fp, far=fp/n, recall=None))
        print(prefix, name, len(ix), flush=True)
    return rows


def eval_development(a, cfg):
    scale_pack = load(a.out / 'source_scale.npz')
    scale = scale_pack['center'], scale_pack['spread']
    d1, d2 = [load(a.data / (day + '.npz')) for day in cfg['source_calibration']]
    normal1 = chrono(d1, np.flatnonzero(d1['benign']))
    ref = capture_pack(d1, sample(normal1[:len(normal1)//2], 5000), 1, cfg)
    batches = [
        ('source_16', capture_pack(d1, sample(normal1[len(normal1)//2:], 14000),1,cfg)),
        ('source_21', capture_pack(d2, sample(np.flatnonzero(d2['benign']), 14000),1,cfg))]
    tests = []
    data = load(a.data / 'udp_lag.npz')
    ix = np.flatnonzero((data['benign'] | data['attack']) & ~data['earlier'])
    tests.append(('udp_lag', data, ix, 1, {'all': np.ones(len(ix), bool)}))
    for day in cfg['source_normal_transfer']:
        d = load(a.data / (day + '.npz'))
        ix = sample(np.flatnonzero(d['benign']), 30000)
        tests.append((day,d,ix,1,{'normal':np.ones(len(ix),bool)}))
    result = evaluate(a,cfg,'source_frozen',ref,scale,batches,tests,'source')
    support, *cal = np.array_split(chrono(data,np.flatnonzero(data['benign'] & data['earlier'])),3)
    for q in (1, 10, 60):
        ref = capture_pack(data,support,q,cfg)
        scale = fit_scale(ref[0])
        tests = [('udp_lag',data,ix,q,{'all':np.ones(len(ix),bool)}) for ix in
                 [np.flatnonzero((data['benign'] | data['attack']) & ~data['earlier'])]]
        batches = [(f'udp_early_{k}',capture_pack(data,x,q,cfg)) for k,x in enumerate(cal,1)]
        result += evaluate(a,cfg,'udp_development',ref,scale,batches,tests,f'udp_{q}')
    save(a.out/'development.json',result)


def eval_external(a, cfg):
    commission = load(a.external / 'commission.npz')
    test = load(a.external / 'test.npz')
    assert commission['benign'].all() and commission['time'].max() < test['time'].min()
    assert len(np.unique(commission['capture'])) >= 2
    groups = [(int(c),chrono(commission,np.flatnonzero(commission['capture']==c)))
              for c in np.unique(commission['capture'])]
    first = groups[0][1]
    split = len(first)//2
    q = float(test['precision'])
    ref = capture_pack(commission,sample(first[:split],6000),q,cfg)
    scale = fit_scale(ref[0])
    batches = [(str(tag),capture_pack(commission,sample(ix,18000),q,cfg)) for tag,ix in
               [(groups[0][0],first[split:]),*groups[1:]]]
    ix = sample(np.flatnonzero(test['benign'] | test['attack']), 100000)
    folds = {'all':np.ones(len(ix),bool), 'mixed':test['mixed'][ix]}
    save(a.out/'external_input_lock.json',dict(input={f:sha(a.external/f) for f in
        ('commission.npz','test.npz','capture_audit.json')},model=sha(a.out/'freeze.json')))
    result = evaluate(a,cfg,'external',ref,scale,batches,[('holdout',test,ix,q,folds)],'external')
    save(a.out/'external.json',result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--external',type=Path)
    p.add_argument('--stage',choices=['fit','dev','external'],required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    cfg = json.loads((ROOT/'configs/distribution.json').read_text())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.is_available()
    if a.stage == 'fit':
        assert not (a.out/'freeze.json').exists()
        fit(a,cfg)
    else:
        verify(a,cfg)
        (eval_external if a.stage == 'external' else eval_development)(a,cfg)


if __name__ == '__main__':
    main()
