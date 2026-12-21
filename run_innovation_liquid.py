"""Paired episodic forecasts with frozen Transformer and temporal CVAE hosts."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from dlvae_icml.innovation_liquid import InnovationLiquid


CHANNELS = 4
LENGTH = 32
METHODS = ('static', 'gru', 'delta', 'constant', 'liquid', 'clockless', 'coherent')
HOSTS = ('transformer', 'cvae')


class Sequence(NamedTuple):
    drive: torch.Tensor
    gap: torch.Tensor
    obs: torch.Tensor
    visible: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor
    shift: torch.Tensor
    after_spike: torch.Tensor

    def take(self, indices):
        return Sequence(*(v[indices] for v in self))

    def to(self, device):
        return Sequence(*(v.to(device) for v in self))


def sequence(drive, gap, obs, visible, target, valid, shift, spikes):
    after = np.zeros_like(spikes)
    after[:, 1:] = spikes[:, :-1]
    values = (drive, gap, obs, visible, target, valid, shift, after)
    return Sequence(*(torch.from_numpy(x.astype(bool if x.dtype == bool else np.float32)) for x in values))


def challenge(rng, n, case):
    gaps = [1, 1, 1, 2, 4] if case in ('train', 'validation') else [1, 1, 3, 5, 8]
    if case == 'sparse':
        gaps = [1, 3, 5, 8, 14]
    gap = rng.choice(gaps, size=(n, LENGTH))
    gap[:, 0] = 0
    clock = gap.cumsum(1)
    phase = rng.uniform(-np.pi, np.pi, (n, 1))
    drive = np.stack((np.sin(clock / 4 + phase), np.cos(clock / 11 + phase),
                      np.sin(clock / 18 - phase), rng.normal(size=clock.shape)), axis=-1)
    matrix = np.array([[.75, -.35, .6, .15], [.25, .65, -.4, .45],
                       [-.3, .35, .25, -.5], [.15, -.2, .4, .35]])
    motion = drive @ matrix + .18 * drive[:, :, :1] * drive[:, :, 1:2]
    step = np.arange(LENGTH)[None, :]
    start = rng.integers(8, 14, (n, 1))
    end = rng.integers(20, 25, (n, 1))
    s1 = rng.choice([-1, 1], size=(n, CHANNELS)) * rng.uniform(.9, 2.3, (n, CHANNELS))
    s2 = -.85 * s1 + rng.normal(0, .4, s1.shape)
    if case == 'stationary':
        s1.fill(0)
        s2.fill(0)
    first, second = step >= start, step >= end
    shift = ((step >= start + 1) & (step <= start + 5)) | ((step >= end + 1) & (step <= end + 5))
    if case == 'ramp':
        first = np.clip((step - start + 1) / 7, 0, 1)
        second = np.clip((step - end + 1) / 7, 0, 1)
    if case == 'stationary':
        shift = np.zeros_like(shift)
    first, second = first[..., None], second[..., None]
    if case == 'asynchronous':
        delays = rng.integers(0, 9, (n, 1, CHANNELS))
        first_age = (step - start)[..., None] - delays
        second_age = (step - end)[..., None] - delays
        first, second = first_age >= 0, second_age >= 0
        shift = ((first_age > 0) & (first_age <= 5)) | ((second_age > 0) & (second_age <= 5))
    target = motion + first * s1[:, None] + second * (s2 - s1)[:, None]
    return noisy(rng, drive, gap, target, np.ones_like(target, dtype=bool), shift,
                 rho=.11 if case in ('train', 'validation') else .17,
                 keep=.60 if case == 'sparse' else .84, noise=.22, burst=case == 'bursts',
                 shared=case == 'shared_spike')


def noisy(rng, drive, gap, target, valid, shift, rho, keep, noise, burst=False, shared=False):
    visible = (rng.random(target.shape) < keep) & valid
    obs = target + rng.normal(0, noise, target.shape)
    trigger_shape = (*target.shape[:2], 1) if shared else target.shape
    corruption = (rng.random(trigger_shape) < (rho/3 if burst else rho))
    corruption = corruption * rng.choice([-1, 1], size=target.shape) * rng.uniform(3.5, 7, target.shape)
    if burst:
        original = corruption.copy()
        corruption[:, 1:] += original[:, :-1]
        corruption[:, 2:] += original[:, :-2]
    spikes = visible & (corruption != 0)
    obs += corruption
    return sequence(drive, gap, np.where(visible, obs, 0), visible, target, valid, shift, spikes)


class Weather:
    def __init__(self, path):
        data = pd.read_csv(path, compression='zip', usecols=['Date Time', 'T (degC)', 'p (mbar)',
                                                           'rh (%)', 'wv (m/s)'])
        dates = pd.to_datetime(data.pop('Date Time'), format='%d.%m.%Y %H:%M:%S')
        hourly = (dates.dt.minute == 0) & (~dates.duplicated())
        data = data.loc[hourly, ['T (degC)', 'p (mbar)', 'rh (%)', 'wv (m/s)']].to_numpy()
        dates = dates.loc[hourly]
        order = np.argsort(dates.to_numpy())
        self.values = data[order]
        self.valid = np.isfinite(self.values) & (self.values > -100)
        self.valid[:, 0] = np.isfinite(self.values[:, 0]) & (self.values[:, 0] > -70)
        self.valid[:, 3] &= self.values[:, 3] >= 0
        dates = dates.iloc[order]
        self.years = dates.dt.year.to_numpy()
        hours = dates.dt.hour.to_numpy()
        days = dates.dt.dayofyear.to_numpy()
        self.clock = dates.astype('int64').to_numpy() // 3600000000000
        self.drive = np.stack((np.sin(hours * np.pi / 12), np.cos(hours * np.pi / 12),
                               np.sin(days * 2 * np.pi / 365.25),
                               np.cos(days * 2 * np.pi / 365.25)), axis=-1)
        source = np.where(self.valid & (self.years[:, None] <= 2013), self.values, np.nan)
        self.center, self.scale = np.nanmean(source, axis=0), np.nanstd(source, axis=0)
        self.values = np.where(self.valid, (self.values - self.center) / self.scale, 0)

    def sequence(self, rng, split, n, stressed=False):
        ranges = {'train': (2009, 2013), 'val': (2014, 2014), 'test': (2015, 2016)}
        year_lo, year_hi = ranges[split]
        lo, hi = np.flatnonzero((self.years >= year_lo) & (self.years <= year_hi))[[0, -1]]
        if split == 'test':
            # Exactly one non-overlapping 32-hour episode per window, also paired across methods.
            anchors = np.arange(lo, hi - LENGTH + 2, LENGTH)
        else:
            anchors = rng.integers(lo, hi - LENGTH + 2, n)
        indices = anchors[:, None] + np.arange(LENGTH)
        y = self.values[indices]
        valid = self.valid[indices]
        gaps = np.diff(self.clock[indices], prepend=self.clock[indices[:, :1]], axis=1)
        shift = np.zeros(gaps.shape, dtype=bool)
        if stressed:
            return noisy(rng, self.drive[indices], gaps, y, valid, shift, .12, .68, .08)
        return sequence(self.drive[indices], gaps, np.where(valid, y, 0), valid, y,
                        valid, shift, np.zeros_like(valid))


@torch.jit.script
def delta_trace(residual, visible, gap, alpha, leak):
    state = torch.zeros_like(residual[:, 0])
    saved = torch.jit.annotate(list[torch.Tensor], [])
    for t in range(residual.size(1)):
        state = state * torch.exp(-gap[:, t:t + 1] * leak)
        saved.append(state)
        state = state + alpha * torch.where(visible[:, t], residual[:, t] - state,
                                            torch.zeros_like(state))
    return torch.stack(saved, dim=1)


class Adapter(nn.Module):
    def __init__(self, method):
        super().__init__()
        self.method = method
        if method in ('coherent', 'clockless', 'liquid', 'constant'):
            kind = {'liquid': 'magnitude', 'constant': 'constant'}.get(method, 'coherent')
            self.core = InnovationLiquid(CHANNELS, kind, use_clock=method != 'clockless')
        elif method == 'gru':
            self.core = nn.GRU(3, 1, batch_first=True)
            self.gain = nn.Parameter(torch.ones(CHANNELS))
        elif method == 'delta':
            self.rate = nn.Parameter(torch.tensor([[-1., -5.5]]).repeat(CHANNELS, 1))

    def forward(self, residual, visible, gap):
        if self.method == 'static':
            return torch.zeros_like(residual)
        if self.method == 'gru':
            b, t, c = residual.shape
            clock = torch.log1p(gap).unsqueeze(-1).expand_as(residual)
            inp = torch.stack((residual, visible, clock), -1).transpose(1, 2).reshape(b*c, t, 3)
            state = self.core(inp)[0].reshape(b, c, t).transpose(1, 2)
            return F.pad(state[:, :-1], (0, 0, 1, 0)) * self.gain
        if self.method == 'delta':
            rate, leak = self.rate.unbind(-1)
            return delta_trace(residual, visible, gap, rate.sigmoid(), F.softplus(leak))
        return self.core(residual, gap, visible)[0]


class Host(nn.Module):
    def __init__(self, backbone, method, width=24):
        super().__init__()
        self.backbone = backbone
        self.embed = nn.Linear(4 + 2 * CHANNELS + 1, width)
        if backbone == 'transformer':
            self.block = nn.TransformerEncoderLayer(width, 4, 2*width, dropout=0,
                                                     activation='gelu', batch_first=True, norm_first=True)
            self.register_buffer('mask', torch.ones(LENGTH, LENGTH, dtype=torch.bool).triu(1))
            self.position = nn.Parameter(torch.randn(LENGTH, width) * .02)
        else:
            self.temporal = nn.Conv1d(width, width, 3)
            self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2*width),
                                         nn.SiLU(), nn.Linear(2*width, width))
            self.prior = nn.Linear(width, 2*CHANNELS)
            self.posterior = nn.Sequential(nn.Linear(width + CHANNELS, width), nn.SiLU(),
                                           nn.Linear(width, 2*CHANNELS))
            self.loading = nn.Linear(width, CHANNELS)
        self.base = nn.Linear(width, CHANNELS)
        self.condition = nn.Linear(CHANNELS, width, bias=False)
        self.scale = nn.Linear(width, CHANNELS)
        self.adapter = Adapter(method)

    def forward(self, s, posterior=False):
        lagged = F.pad(s.obs[:, :-1].clamp(-7, 7), (0, 0, 1, 0))
        mask = F.pad(s.visible[:, :-1].float(), (0, 0, 1, 0))
        h = self.embed(torch.cat((s.drive, lagged, mask, torch.log1p(s.gap.unsqueeze(-1))), -1))
        if self.backbone == 'transformer':
            t = h.size(1)
            h = self.block(h + self.position[:t], src_mask=self.mask[:t, :t])
        else:
            local = self.temporal(F.pad(h.transpose(1, 2), (2, 0))).transpose(1, 2)
            h = h + self.context(h + F.silu(local))
        base = self.base(h)
        residual = torch.where(s.visible, s.obs - base, torch.zeros_like(s.obs))
        correction = self.adapter(residual, s.visible, s.gap)
        h = h + self.condition(correction)
        location = base + correction
        sigma = .06 + F.softplus(self.scale(h))
        if self.backbone == 'transformer':
            nll = gaussian(s.target - location, sigma)
            return location, nll, nll, torch.zeros_like(nll)

        prior_mu, prior_log = self.prior(h).chunk(2, dim=-1)
        prior_sigma = prior_log.clamp(-3, 1.5).exp()
        loading = .2 + .65 * self.loading(h).sigmoid()
        prediction = location + loading * prior_mu
        pred_sigma = torch.sqrt(sigma.square() + (loading * prior_sigma).square())
        nll = gaussian(s.target - prediction, pred_sigma)
        if not posterior:
            return prediction, nll, nll, torch.zeros_like(nll)

        offset, posterior_log = self.posterior(torch.cat((h, s.target - prediction), -1)).chunk(2, -1)
        q_sigma = (prior_log + posterior_log).clamp(-3, 1.5).exp()
        q_mean = prior_mu + offset
        rec = gaussian(s.target - location - loading * q_mean, sigma)
        rec = rec + .5 * (loading * q_sigma / sigma).square()
        kl = (prior_sigma / q_sigma).log() + .5 * ((q_sigma / prior_sigma).square()
              + (offset / prior_sigma).square() - 1)
        return prediction, nll, rec + kl, kl


def gaussian(error, scale):
    return .5 * (error / scale).square() + scale.log() + .5 * math.log(2 * math.pi)


def masked_mean(x, mask):
    return x.masked_select(mask).mean()


def training_mask(batch):
    return batch.valid & (torch.arange(LENGTH, device=batch.gap.device)[None, :, None] >= 2)


@torch.no_grad()
def evaluate(net, batches):
    net.eval()
    results = {}
    for name, data in batches.items():
        rows = []
        for i in range(0, len(data.gap), 128):
            s = data.take(slice(i, i + 128))
            loc, nll, _, _ = net(s)
            error = loc - s.target
            valid = training_mask(s)
            shift = s.shift if s.shift.ndim == 3 else s.shift.unsqueeze(-1)
            masks = {'all': valid, 'shift': valid & shift,
                     'after_spike': valid & s.after_spike, 'unseen': valid & ~s.visible}
            values = [((error.square() * m).sum((1, 2)), m.sum((1, 2))) for m in masks.values()]
            packed = [item for value in values for item in value]
            packed.extend(((nll * valid).sum((1, 2)), (error.abs() * valid).sum((1, 2))))
            rows.append(torch.stack(packed, -1).cpu().numpy())
        results[name] = np.concatenate(rows)
    return results


def fit(host, method, seed, batch, val, steps, factory=Host):
    torch.manual_seed(seed)
    model = factory(host, method).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.0002)
    rng = np.random.default_rng(seed + 112)
    best = float('inf')
    best_state = None
    trace = []
    for step in range(1, steps + 1):
        model.train()
        s = batch.take(rng.integers(len(batch.gap), size=48))
        loc, _, objective, kl = model(s, posterior=True)
        mask = training_mask(s)
        auxiliary = 1.8 * F.smooth_l1_loss(loc[mask], s.target[mask], beta=.4)
        loss = auxiliary + .45 * masked_mean(objective, mask)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % max(1, steps//4) == 0 or step == steps:
            r = evaluate(model, {'val': val})['val']
            value = float(np.sqrt(r[:, 0].sum()/r[:, 1].sum()))
            trace.append({'step': step, 'val_rmse': value, 'train_kl': float(kl.detach()[mask].mean())})
            if value < best:
                best = value
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, best_state, trace


def prepare(args, dataset):
    rng = np.random.default_rng(627001)
    if dataset == 'synthetic':
        train, val = [challenge(rng, n, s) for n, s in ((8192, 'train'), (512, 'validation'))]
        test = {k: challenge(np.random.default_rng(794210+i), 768, k)
                for i, k in enumerate(('jump', 'stationary', 'ramp', 'sparse', 'bursts'))}
        meta = {}
    else:
        weather = Weather(args.jena)
        train = weather.sequence(rng, 'train', 8192)
        stress = weather.sequence(rng, 'train', 8192, stressed=True)
        train = Sequence(*(torch.cat((a, b), 0) for a, b in zip(train, stress)))
        val = weather.sequence(rng, 'val', 512)
        test = {'natural': weather.sequence(np.random.default_rng(794220), 'test', 0),
                'interference': weather.sequence(np.random.default_rng(794221), 'test', 0, stressed=True)}
        meta = {'scale': weather.scale.tolist(), 'center': weather.center.tolist(),
                'channels': ['T (degC)', 'p (mbar)', 'rh (%)', 'wv (m/s)'],
                'data_sha256': hashlib.sha256(args.jena.read_bytes()).hexdigest()}
    return train.to('cuda'), val.to('cuda'), {k: v.to('cuda') for k, v in test.items()}, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--jena', type=Path)
    p.add_argument('--datasets', nargs='+', choices=['synthetic', 'weather'], default=['synthetic', 'weather'])
    p.add_argument('--hosts', nargs='+', choices=HOSTS, default=HOSTS)
    p.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    p.add_argument('--seeds', nargs='+', type=int, default=[11, 22, 33, 44, 55])
    p.add_argument('--steps', type=int, default=144)
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for the frozen experiment protocol')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.out.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    for dataset in args.datasets:
        train, val, test, meta = prepare(args, dataset)
        for host in args.hosts:
            for seed in args.seeds:
                for method in args.methods:
                    tag = f'{dataset}_{host}_{method}_{seed}'
                    summary = args.out / f'{tag}.json'
                    if summary.exists():
                        raise FileExistsError(summary)
                    start = time.perf_counter()
                    model, state, trace = fit(host, method, seed, train, val, args.steps)
                    weights = args.out / f'{tag}.pt'
                    torch.save(state, weights)  # validation-selected and fixed before test evaluation
                    records = evaluate(model, test)
                    np.savez_compressed(args.out / f'{tag}.npz', **records)
                    info = dict(trace=trace, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                                params=sum(p.numel() for p in model.parameters()), meta=meta,
                                weight_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                                n={k:len(v) for k,v in records.items()}, steps=args.steps)
                    summary.write_text(json.dumps(info, indent=2), encoding='utf-8')
                    metrics = ', '.join(f'{k}={np.sqrt(v[:,0].sum()/v[:,1].sum()):.4f}' for k,v in records.items())
                    print(f'{tag} {time.perf_counter()-start:.1f}s {metrics}', flush=True)


if __name__ == '__main__':
    main()
