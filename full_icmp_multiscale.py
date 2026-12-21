"""Measure frozen native-clock scores on every ICMP mixed-minute flow."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dlvae_icml.calibration import ConformalCalibrator
from external_flow_validation import save
from run_multiscale import ROOT, fit_scale, prepared, report_scope, score_all, verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--gicap', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = json.loads((ROOT / 'configs/multiscale.json').read_text())
    verify(a.out, cfg)
    captures = json.loads((a.gicap / 'capture_audit.json').read_text())['holdout']
    family = np.array([c['file'].startswith('ICMP_FLOOD_') for c in captures])
    with np.load(a.gicap / 'gicap_commission.npz') as z:
        commissioning = dict(z)
    with np.load(a.gicap / 'gicap_holdout.npz') as z:
        holdout = dict(z)
    rows = np.flatnonzero(family[holdout['capture']] & holdout['mixed'])
    cut = len(commissioning['time']) // 2
    q = cfg['gicap_precision_seconds']
    support = prepared(commissioning, np.arange(cut), q, cfg)
    cal = prepared(commissioning, np.arange(cut, len(commissioning['time'])), q, cfg)
    test = prepared(holdout, rows, q, cfg)
    cs, ts = score_all(a, cfg, support, cal, test, fit_scale(support[0]))
    saved_scores = {}
    results = []
    with np.load(a.out / 'gicap_0.001_ledger.npz') as z:
        for method, scores in ts.items():
            old_cal = z[f'commissioned__{method}_cal']
            np.testing.assert_array_equal(old_cal, cs[method])
            threshold = ConformalCalibrator(cfg['alpha']).fit(old_cal.mean(0)).threshold_
            saved_scores[method] = scores
            results.append(report_scope(holdout, rows, scores.mean(0), holdout['attack'][rows],
                        threshold, dict(method=method, site='gicap_icmp_complete', fold='mixed', clock='0.001')))
    np.savez_compressed(a.out / 'gicap_icmp_complete_scores.npz', row=rows, **saved_scores)
    save(a.out / 'gicap_icmp_complete.json', results)


if __name__ == '__main__':
    main()
