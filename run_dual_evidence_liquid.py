"""Frozen evaluation for the dual-evidence liquid adapter and its counterexamples."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import numpy as np
import pandas as pd
import torch
from torch import nn

from dlvae_icml.dual_evidence_liquid import DualEvidenceLiquid
from run_innovation_liquid import CHANNELS, HOSTS, LENGTH, Host, Sequence, challenge, evaluate, fit, gaussian, noisy, sequence


BASELINES = ('static', 'gru', 'delta', 'constant', 'liquid', 'coherent')
VARIANTS = ('dual', 'temporal', 'peer', 'instant')
JOINT = ('joint_gru', 'legacy_liquid')
HOLDOUT = ('Dongsi', 'Huairou', 'Shunyi')
POLLUTANTS = ('PM2.5', 'PM10', 'NO2', 'CO')


class StreamAdapter(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.core = DualEvidenceLiquid(CHANNELS, mode=method)

    def forward(self, residual, visible, gap):
        return self.core(residual, gap, visible)[0]


@torch.jit.script
def liquid_trace(tokens, gaps, weight, bias):
    """The recurrence already used by guarded.Liquid, with the read before the write."""
    state = torch.zeros_like(tokens[:, 0])
    out = torch.jit.annotate(list[torch.Tensor], [])
    for j in range(tokens.size(1)):
        out.append(state)
        joined = torch.cat((tokens[:, j], state), dim=-1)
        target, gate, tau = torch.nn.functional.linear(joined, weight, bias).chunk(3, dim=-1)
        fraction = -torch.expm1(-gaps[:, j:j+1] / (.01 + torch.nn.functional.softplus(tau)))
        state = state + fraction * gate.sigmoid() * (target.tanh() - state)
    return torch.stack(out, dim=1)


class JointRecurrent(nn.Module):
    """Learned recurrent controls with access to every channel's residual."""

    def __init__(self, method):
        super().__init__()
        self.method = method
        if method == 'joint_gru':
            self.gru = nn.GRU(2*CHANNELS+1, CHANNELS, batch_first=True)
        else:
            self.embed = nn.Linear(2*CHANNELS+1, CHANNELS)
            self.affine = nn.Linear(2*CHANNELS, 3*CHANNELS)
        self.read = nn.Linear(CHANNELS, CHANNELS, bias=False)

    def forward(self, residual, visible, gap):
        tokens = torch.cat((residual.clamp(-7., 7.), visible.float(), torch.log1p(gap).unsqueeze(-1)), -1)
        if self.method == 'joint_gru':
            state, _ = self.gru(tokens)
            before = torch.cat((torch.zeros_like(state[:, :1]), state[:, :-1]), dim=1)
        else:
            before = liquid_trace(self.embed(tokens), gap, self.affine.weight, self.affine.bias)
        return self.read(before)


def factory(backbone, method):
    model = Host(backbone, 'static' if method in (*VARIANTS, *JOINT) else method)
    if method in VARIANTS:
        model.adapter = StreamAdapter(method)
    elif method in JOINT:
        model.adapter = JointRecurrent(method)
    return model


class CarryForward(nn.Module):
    """Latest available measurement, with predictive dispersion fit on source validation."""

    def __init__(self, val):
        super().__init__()
        pred = self.carry(val)
        squared = ((pred - val.target).square() * val.valid).sum((0, 1))
        self.register_buffer('scale', (squared / val.valid.sum((0, 1))).sqrt().clamp_min(.03))

    @staticmethod
    def carry(s):
        t = torch.arange(1, s.obs.size(1) + 1, device=s.obs.device)[None, :, None]
        seen = torch.cummax(s.visible * t, dim=1).values
        lookup = torch.cat((torch.zeros_like(seen[:, :1]), seen[:, :-1]), dim=1)
        values = torch.cat((torch.zeros_like(s.obs[:, :1]), s.obs), dim=1)
        return values.gather(1, lookup)

    def forward(self, s):
        pred = self.carry(s)
        nll = gaussian(s.target - pred, self.scale)
        return pred, nll, nll, torch.zeros_like(nll)


def archive_tables(path):
    with zipfile.ZipFile(path) as archive:
        nested = [x for x in archive.namelist() if x.endswith('.zip')]
        if nested:
            with zipfile.ZipFile(io.BytesIO(archive.read(nested[0]))) as inner:
                return tables(inner)
        return tables(archive)


def tables(archive):
    all_sites = {}
    for filename in sorted(archive.namelist()):
        if not filename.endswith('.csv'):
            continue
        with archive.open(filename) as f:
            frame = pd.read_csv(f, usecols=['year', 'month', 'day', 'hour', 'station', *POLLUTANTS])
        all_sites[frame['station'].iat[0]] = frame
    return all_sites


class Beijing:
    def __init__(self, path):
        self.tables = archive_tables(path)
        if not set(HOLDOUT) < self.tables.keys():
            raise ValueError(f'Unexpected station names {list(self.tables)}')
        raw = pd.concat([f.loc[f.year <= 2015, list(POLLUTANTS)] for name, f in self.tables.items()
                         if name not in HOLDOUT]).to_numpy()
        logged = np.where(raw >= 0, np.log1p(raw.clip(0)), np.nan)
        self.center = np.nanmean(logged, axis=0)
        self.scale = np.nanstd(logged, axis=0)

    def series(self, rng, site, split, count, stress):
        f = self.tables[site]
        if split == 'train':
            f = f[f.year <= 2015]
        elif split == 'val':
            f = f[f.year == 2016]
        else:
            f = f[f.year >= 2016]
        dates = pd.to_datetime(f[['year', 'month', 'day', 'hour']])
        x = f[list(POLLUTANTS)].to_numpy()
        valid = np.isfinite(x) & (x >= 0)
        y = np.where(valid, (np.log1p(x.clip(0))-self.center)/self.scale, 0.)
        clock = dates.astype('int64').to_numpy() // 3600000000000
        step = np.arange(LENGTH)
        if split == 'test':
            anchors = np.arange(0, len(f)-LENGTH+1, LENGTH)
        else:
            anchors = rng.integers(0, len(f)-LENGTH+1, count)
        indices = anchors[:, None] + step[None]
        dates = dates.reset_index(drop=True)
        hour = dates.dt.hour.to_numpy()
        day = dates.dt.dayofyear.to_numpy()
        drive = np.stack((np.sin(hour * np.pi/12), np.cos(hour * np.pi/12),
                          np.sin(day * 2*np.pi/365.25), np.cos(day * 2*np.pi/365.25)), axis=-1)
        gap = np.diff(clock[indices], prepend=clock[indices[:, :1]], axis=1)
        y, valid = y[indices], valid[indices]
        jump = np.zeros_like(valid)
        jump[:, 1:] = valid[:, 1:] & valid[:, :-1] & (np.abs(np.diff(y, axis=1)) >= 1.)
        shock = np.zeros_like(jump)
        for lag in range(1, 6):
            shock[:, lag:] |= jump[:, :-lag]
        if stress:
            return noisy(rng, drive[indices], gap, y, valid, shock, .10, .75, .06)
        return sequence(drive[indices], gap, y, valid, y, valid, shock, np.zeros_like(valid))


def concat(parts):
    return Sequence(*(torch.cat(chunks, dim=0) for chunks in zip(*parts)))


def inputs(args, dataset):
    source = np.random.default_rng(627001)
    if dataset == 'synthetic':
        training, val = [challenge(source, n, c) for n, c in ((8192, 'train'), (512, 'validation'))]
        cases = ('jump', 'stationary', 'ramp', 'sparse', 'bursts', 'asynchronous', 'shared_spike')
        test = {k: challenge(np.random.default_rng(886270+i), 1024, k) for i, k in enumerate(cases)}
        meta = {'test_seeds': dict(zip(cases, range(886270, 886270+len(cases))))}
    else:
        air = Beijing(args.beijing)
        stations = [s for s in air.tables if s not in HOLDOUT]
        training = concat([air.series(source, s, 'train', 1024, stress) for s in stations
                           for stress in (False, True)])
        val = concat([air.series(source, s, 'val', 64, False) for s in stations])
        test = {}
        for i, station in enumerate(HOLDOUT):
            for stress in (False, True):
                protocol = 'interference' if stress else 'natural'
                test[station + '_' + protocol] = air.series(np.random.default_rng(886290+2*i+stress),
                                                          station, 'test', 0, stress)
        meta = {'archive_sha256': hashlib.sha256(args.beijing.read_bytes()).hexdigest(),
                'source_sites': stations, 'test_sites': HOLDOUT, 'channels': POLLUTANTS,
                'center': air.center.tolist(), 'scale': air.scale.tolist()}
    return training.to('cuda'), val.to('cuda'), {k: v.to('cuda') for k, v in test.items()}, meta


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the frozen experiment protocol')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        train, val, test, meta = inputs(args, dataset)
        persist = args.out / f'{dataset}_persistence.npz'
        if not persist.exists():
            np.savez_compressed(persist, **evaluate(CarryForward(val), test))
        for host in args.hosts:
            for seed in args.seeds:
                for method in args.methods:
                    tag = f'{dataset}_{host}_{method}_{seed}'
                    summary = args.out / f'{tag}.json'
                    if summary.exists():
                        if args.resume:
                            previous = json.loads(summary.read_text(encoding='utf-8'))
                            weights = args.out / f'{tag}.pt'
                            ledger = args.out / f'{tag}.npz'
                            if (previous['steps'] == args.steps and previous['meta'] == json.loads(json.dumps(meta))
                                    and hashlib.sha256(weights.read_bytes()).hexdigest() == previous['weight_sha256']
                                    and ledger.is_file()):
                                continue
                        raise FileExistsError(summary)
                    start = time.perf_counter()
                    weights = args.out / f'{tag}.pt'
                    if args.previous and dataset == 'synthetic' and method in BASELINES:
                        original = args.previous / weights.name
                        info = json.loads(original.with_suffix('.json').read_text(encoding='utf-8'))
                        digest = hashlib.sha256(original.read_bytes()).hexdigest()
                        if digest != info['weight_sha256'] or info['steps'] != args.steps:
                            raise ValueError(f'Invalid prior source-trained checkpoint {original}')
                        state = torch.load(original, map_location='cpu')
                        net = factory(host, method).cuda()
                        net.load_state_dict(state)
                        trace = info['trace']
                        weights.write_bytes(original.read_bytes())
                    else:
                        net, state, trace = fit(host, method, seed, train, val, args.steps, factory=factory)
                        torch.save(state, weights)
                    scores = evaluate(net, test)
                    np.savez_compressed(args.out / f'{tag}.npz', **scores)
                    info = dict(trace=trace, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                params=sum(p.numel() for p in net.parameters()), steps=args.steps,
                                weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(), meta=meta,
                                n={k:len(v) for k,v in scores.items()})
                    summary.write_text(json.dumps(info, indent=2), encoding='utf-8')
                    metric = ', '.join(f'{k}={np.sqrt(v[:,0].sum()/v[:,1].sum()):.4f}' for k,v in scores.items())
                    print(f'{tag} {time.perf_counter()-start:.1f}s {metric}', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--previous', type=Path)
    p.add_argument('--beijing', type=Path)
    p.add_argument('--datasets', nargs='+', choices=('synthetic', 'beijing'), default=('synthetic', 'beijing'))
    p.add_argument('--hosts', nargs='+', choices=HOSTS, default=HOSTS)
    methods = (*BASELINES, *VARIANTS, *JOINT)
    p.add_argument('--methods', nargs='+', choices=methods, default=methods)
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33])
    p.add_argument('--steps', type=int, default=144)
    p.add_argument('--resume', action='store_true')
    run(p.parse_args())


if __name__ == '__main__':
    main()
