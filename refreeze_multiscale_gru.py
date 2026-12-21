"""Reuse byte-verified DL-VAE weights and fit the corrected GRU control."""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import torch

from external_flow_validation import save, sha
from run_multiscale import ROOT, fit_model, from_previous, prepared, to_device


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--prior', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(exist_ok=True, parents=True)
    assert not (a.out / 'freeze.json').exists()
    prior = json.loads((a.prior / 'freeze.json').read_text())
    cfg = json.loads((ROOT / 'configs/multiscale.json').read_text())
    assert cfg == prior['protocol']
    assert all(sha(a.source / (name + '.npz')) == h for name, h in prior['source'].items())
    for name, digest in prior['files'].items():
        assert sha(a.prior / name) == digest
        if not name.startswith('gru_'):
            shutil.copyfile(a.prior / name, a.out / name)
    rng = np.random.default_rng(71)
    chosen = []
    for entry in cfg['source_dates']:
        d = from_previous(a.source / (entry + '.npz'))
        normals = np.flatnonzero(d['benign'])
        for quantum in (1, 10, 60):
            ix = rng.choice(normals, min(len(normals), cfg['source_normal_cap_per_day'] // 3), replace=False)
            chosen.append(prepared(d, ix, quantum, cfg))
    joined = tuple(np.concatenate([q[i] for q in chosen]) for i in range(4))
    with np.load(a.out / 'fit_norm.npz') as z:
        packed = to_device(joined, (z['center'], z['scale']), 'point')
    history = [h for h in prior['history'] if h['kind'] != 'gru']
    for seed in cfg['seeds']:
        model, loss = fit_model(cfg, 'gru', seed, packed)
        torch.save(model.state_dict(), a.out / f'gru_{seed}.pt')
        history.append(dict(kind='gru', seed=seed, loss=loss, parameters=sum(t.numel() for t in model.parameters())))
        print('gru', seed, loss[-1], flush=True)
    code = {name: sha(ROOT / name) for name in prior['code']}
    code[str(Path(__file__).resolve().relative_to(ROOT))] = sha(Path(__file__))
    prior.update(history=history, code=code, parent_freeze_sha256=sha(a.prior / 'freeze.json'),
                 files={f.name: sha(f) for f in a.out.iterdir() if f.suffix in ['.pt', '.npz']})
    save(a.out / 'freeze.json', prior)


if __name__ == '__main__':
    main()
