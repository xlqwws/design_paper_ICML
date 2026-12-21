"""Label-using diagnostics for morphology collision and calibration disagreement."""
import argparse
from pathlib import Path
import numpy as np

from external_flow_validation import save
from run_multiscale import from_previous


def morphology_ceiling(x, y):
    _, groups = np.unique(x, axis=0, return_inverse=True)
    benign = np.bincount(groups[~y], minlength=int(groups.max()) + 1)
    attack = np.bincount(groups[y], minlength=len(benign))
    zero_cost = benign == 0
    best = float(attack[zero_cost].sum())
    budget = len(y[~y]) // 100
    mixed = np.flatnonzero((attack > 0) & (benign > 0))
    for i in mixed[np.argsort(-attack[mixed] / benign[mixed])]:
        fraction = min(1., budget / benign[i])
        best += fraction * attack[i]
        budget -= fraction * benign[i]
        if budget <= 0:
            break
    return dict(best_fractional_recall_upper_bound=best / int(y.sum()),
                attacks_sharing_morphology_with_benign=int(attack[benign > 0].sum()),
                largest_attack_morphology=int(attack.max()),
                distinct_attack_morphologies=int((attack > 0).sum()))


def main():
    cli = argparse.ArgumentParser()
    for name in ('out', 'udp', 'gicap'):
        cli.add_argument('--' + name, type=Path, required=True)
    a = cli.parse_args()
    run = a.out
    udp = from_previous(a.udp)
    with np.load(a.gicap / 'gicap_holdout.npz') as z:
        gicap = dict(z)
    output = {}
    for site, q, d in [('udp_lag', '1', udp), ('gicap', '0.001', gicap)]:
        with np.load(run / f'{site}_{q}_ledger.npz') as ledger:
            ix = ledger['row']
            if 'mixed' in d:
                ix = ix[d['mixed'][ix]]
        output[site] = morphology_ceiling(d['x'][ix], d['attack'][ix])
    save(run / 'morphology_diagnostic.json', output)


if __name__ == '__main__':
    main()
