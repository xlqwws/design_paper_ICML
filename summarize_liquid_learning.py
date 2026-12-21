"""Check frozen ledgers and compute paired seed/time-block bootstrap intervals."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = {'rmse': (0, 1, True), 'shift': (2, 3, True), 'after_spike': (4, 5, True),
           'unobserved': (6, 7, True), 'nll': (8, 1, False), 'mae': (9, 1, False)}


def value(totals, metric):
    numerator, denominator, root = METRICS[metric]
    n, d = totals[..., numerator], totals[..., denominator]
    x = np.divide(n, d, out=np.full_like(n, np.nan), where=d != 0)
    return np.sqrt(x) if root else x


def collect(directory, expected):
    groups, fixtures = defaultdict(dict), {}
    manifest = {}
    for p in sorted(directory.glob('*.json')):
        dataset, host, tag = p.stem.split('_', 2)
        method, seed = tag.rsplit('_', 1)
        data = json.loads(p.read_text(encoding='utf-8'))
        weights = p.with_suffix('.pt')
        scores = p.with_suffix('.npz')
        assert hashlib.sha256(weights.read_bytes()).hexdigest() == data['weight_sha256']
        with np.load(scores) as array:
            assert set(data['n']) == set(array.files)
            ledger = {name: array[name] for name in array.files}
        assert all(n == len(ledger[case]) and np.isfinite(ledger[case]).all() for case, n in data['n'].items())
        for name, v in ledger.items():
            for j in (1, 3, 5, 7):
                assert np.all((v[:, j] >= 0) & (v[:, j] <= v[:, 1]))
            key = (dataset, name)
            counts = v[:, [1, 3, 5, 7]]
            if key in fixtures:
                np.testing.assert_array_equal(counts, fixtures[key])
            fixtures[key] = counts
        groups[dataset, host, method][int(seed)] = (data, ledger)
        manifest[p.stem] = {'weights': data['weight_sha256'], 'steps': data['steps'],
                            'metrics': hashlib.sha256(scores.read_bytes()).hexdigest()}
    if len(manifest) != expected:
        raise ValueError(f'Expected {expected} complete runs in {directory}, observed {len(manifest)}')
    return groups, manifest


def blocks(x, width):
    return np.add.reduceat(x, np.arange(0, x.shape[-2], width), axis=-2)


def random_weights(counts, nseeds, seed, repeats=2000):
    rng = np.random.default_rng(seed)
    seed_weights = rng.multinomial(nseeds, np.full(nseeds, 1./nseeds), size=repeats).astype(np.float64)
    cluster_weights = np.concatenate([rng.multinomial(n, np.full(n, 1./n), size=repeats)
                                      for n in counts], axis=1).astype(np.float64)
    return seed_weights, cluster_weights


def bootstrap(blocks_by_site, weights):
    seed_weights, cluster_weights = weights
    a = np.concatenate(blocks_by_site, axis=1)
    nseeds, nblocks, nfields = a.shape
    resampled = cluster_weights @ a.transpose(1, 0, 2).reshape(nblocks, -1)
    resampled = resampled.reshape(-1, nseeds, nfields)
    return (seed_weights[:, :, None] * resampled).sum(1)


def scores(runs, cases):
    values = [np.stack([ledger[c] for _, ledger in runs]) for c in cases]
    return [v.astype(np.float64) for v in values]


def scalar(x):
    return float(x) if np.isfinite(x) else None


def interval(x):
    return [scalar(a) for a in np.quantile(x, [.025, .975])] if np.isfinite(x).all() else None


def study(groups, kind, directory):
    all_groups = sorted({(d, h) for d, h, _ in groups})
    rows, contrasts = [], []
    for dataset, host in all_groups:
        methods = {m: [seeds[i] for i in sorted(seeds)] for (d, h, m), seeds in groups.items()
                   if (d, h) == (dataset, host)}
        method = 'dual' if kind == 'dual' else 'coherent'
        proto = next(iter(methods.values()))
        cases = {c: [c] for c in proto[0][1]}
        if dataset == 'beijing':
            for condition in ('natural', 'interference'):
                cases[condition] = [c for c in cases if c.endswith('_' + condition)]
        if kind == 'dual':
            with np.load(directory / f'{dataset}_persistence.npz') as p:
                fixed = {c: p[c] for c in p.files}
            methods['persistence'] = [({'params': 0, 'trace': []}, fixed) for _ in proto]
        for i, (case, sites) in enumerate(cases.items()):
            width = 1 if dataset == 'synthetic' else 7
            resamples, estimates = {}, {}
            numbers = [len(proto[0][1][s]) for s in sites]
            weights = random_weights([(n + width - 1)//width for n in numbers], len(proto), 689015+i)
            for name, runs in methods.items():
                raw = scores(runs, sites)
                totals = sum(x.sum(1) for x in raw)
                bt = bootstrap([blocks(x, width) for x in raw], weights)
                resamples[name] = bt
                point = totals.sum(0)
                estimates[name] = point
                row = {k: scalar(value(point, k)) for k in METRICS}
                row['rmse_95'] = interval(value(bt, 'rmse'))
                row['shift_95'] = interval(value(bt, 'shift'))
                row['per_seed_rmse'] = value(totals, 'rmse').tolist()
                row['params'] = runs[0][0]['params']
                row['episodes'] = sum(numbers)
                row['model_seeds'] = len(runs) if name != 'persistence' else 0
                row['test_points'] = round(point[1] / len(proto))
                rows.append(dict(dataset=dataset, host=host, case=case, method=name, **row))
            for name in methods:
                if name == method:
                    continue
                for metric in ('rmse', 'shift', 'after_spike', 'nll'):
                    best = value(estimates[method], metric)
                    ref = value(estimates[name], metric)
                    first = value(resamples[method], metric)
                    second = value(resamples[name], metric)
                    if not (np.isfinite(best) and np.isfinite(ref)):
                        continue
                    if metric == 'nll':
                        delta, ci = best - ref, interval(first - second)
                    else:
                        delta, ci = 100*(best/ref-1), interval(100*(first/second-1))
                    contrasts.append(dict(dataset=dataset, host=host, case=case, method=method,
                                          reference=name, metric=metric, delta=float(delta), interval=ci))
    return dict(rows=rows, contrasts=contrasts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--dual', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    first, manifest1 = collect(args.run, 140)
    second, manifest2 = collect(args.dual, 144)
    paired = {t for t in manifest1.keys() & manifest2.keys() if t.startswith('synthetic_')
              and manifest1[t]['weights'] == manifest2[t]['weights']}
    assert len(paired) == 36
    args.out.mkdir(parents=True, exist_ok=True)
    results = dict(first=study(first, 'first', args.run), dual=study(second, 'dual', args.dual))
    (args.out/'statistics.json').write_text(json.dumps(results, indent=2, allow_nan=False), encoding='utf-8')
    (args.out/'manifest.json').write_text(json.dumps(dict(first=manifest1, dual=manifest2), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
