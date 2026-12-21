"""Summarize fixed deployment decisions and compare paired captures and seeds."""
import argparse
import json
from pathlib import Path

import numpy as np

from dlvae_icml.calibration import ConformalCalibrator
from external_flow_validation import save
from run_multiscale import from_previous, report_scope


def decisions(ledger, key, alpha, seed=None):
    cal, test = (ledger[key + suffix] for suffix in ('_cal', '_test'))
    if seed is None:
        cal, test = cal.mean(0), test.mean(0)
    else:
        cal, test = cal[seed], test[seed]
    cutoff = ConformalCalibrator(alpha).fit(cal)
    return test, cutoff.threshold_, cutoff.predict(test)


def paired(y, a, b, blocks):
    _, group = np.unique(blocks, return_inverse=True, axis=0)
    size = int(group.max()) + 1
    weights = np.random.default_rng(365).multinomial(size, np.full(size, 1 / size), 1000)
    diff = a.astype(int) - b.astype(int)
    result = {}
    for name, selected in [('recall', y), ('far', ~y)]:
        n = weights @ np.bincount(group, weights=selected, minlength=size)
        total = weights @ np.bincount(group, weights=diff * selected, minlength=size)
        result[name] = dict(delta=float(diff[selected].mean()),
                            ci=np.quantile(total[n > 0] / n[n > 0], [.025, .975]).tolist())
    return result


def main():
    cli = argparse.ArgumentParser()
    for name in ('out', 'udp', 'gicap'):
        cli.add_argument('--' + name, type=Path, required=True)
    args = cli.parse_args()
    lock = json.loads((args.out / 'freeze.json').read_text())['protocol']
    alpha = lock['alpha']
    site_audit = json.loads((args.gicap / 'capture_audit.json').read_text())['holdout']
    families = np.array([d['file'].split('_op')[0] for d in site_audit])
    with np.load(args.gicap / 'gicap_holdout.npz') as z:
        sites = {'udp_lag': from_previous(args.udp), 'gicap': dict(z)}
    results = {'paired': [], 'seeds': [], 'families': []}
    for site, data in sites.items():
        clock = '1' if site == 'udp_lag' else '0.001'
        with np.load(args.out / f'{site}_{clock}_ledger.npz') as ledger:
            ix = ledger['row']
            lab = data['attack'][ix]
            blocks = np.column_stack((data['capture'][ix], data['time'][ix] // 300000000))
            groups = [('all', np.ones(len(ix), bool))]
            if site == 'gicap':
                groups.append(('mixed', data['mixed'][ix]))
            for scope in ('commissioned', 'source'):
                main_key = scope + '__liquid'
                main = decisions(ledger, main_key, alpha)[2]
                for name in ('gru', 'knn', 'knn_rank', 'count', 'single', 'ungated', 'point', 'volume'):
                    key = scope + '__' + name
                    scores, cutoff, predicted = decisions(ledger, key, alpha)
                    for fold, use in groups:
                        delta = paired(lab[use], main[use], predicted[use], blocks[use])
                        results['paired'].append(dict(site=site, scope=scope, fold=fold, comparator=name, **delta))
                    if site == 'gicap':
                        mixed = data['mixed'][ix]
                        for family in sorted(set(families)):
                            use = np.flatnonzero(mixed & (families[data['capture'][ix]] == family))
                            metric = report_scope(data, ix[use], scores[use], lab[use], cutoff,
                                                  dict(family=family, scope=scope, method=name))
                            if metric:
                                results['families'].append(metric)
                for seed, seed_name in enumerate(lock['seeds']):
                    for name in ('liquid', 'gru', 'single', 'ungated', 'point', 'volume'):
                        scores, cutoff, _ = decisions(ledger, scope + '__' + name, alpha, seed)
                        for fold, use in groups:
                            metric = report_scope(data, ix[use], scores[use], lab[use], cutoff,
                                                 dict(site=site, scope=scope, fold=fold, method=name, seed=seed_name))
                            if metric:
                                results['seeds'].append(metric)
                if site == 'gicap':
                    scores, cutoff, _ = decisions(ledger, main_key, alpha)
                    for family in sorted(set(families)):
                        use = np.flatnonzero(data['mixed'][ix] & (families[data['capture'][ix]] == family))
                        metric = report_scope(data, ix[use], scores[use], lab[use], cutoff,
                                             dict(family=family, scope=scope, method='liquid'))
                        if metric:
                            results['families'].append(metric)
    save(args.out / 'comparison.json', results)


if __name__ == '__main__':
    main()
