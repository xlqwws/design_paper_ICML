"""Development-only matched streams with shared transients and persistent shifts."""
import numpy as np
import torch

from accumulating_liquid_data import paired, synthetic
from run_innovation_liquid import sequence


def _pack_pair(base, seed):
    samples = paired(base, seed)
    out = {}
    for key, (seq, age) in samples.items():
        if key not in ('jump', 'fault3', 'fault5', 'fault8', 'fault12', 'fault16'):
            continue
        duration = -1 if key == 'jump' else int(key[5:])
        out[key] = seq, age, torch.full((len(age),), duration, dtype=torch.int32)
    return out


def shared_pulse(base, seed, duration):
    rng = np.random.default_rng(seed)
    clean = base.target.numpy()
    raw = base.obs.numpy().copy()
    visible = base.visible.numpy()
    valid = base.valid.numpy()
    n, length, channels = clean.shape
    onset = rng.integers(6, 11, size=(n, 1))
    age = np.arange(length)[None] - onset
    amplitude = rng.uniform(1.1, 3.0, size=(n, 1, 1))
    direction = rng.choice((-1., 1.), size=(n, 1, 1))
    actual = clean.copy()
    if duration < 0:
        pulse = age >= 0
        actual += pulse[..., None] * amplitude * direction
        raw += pulse[..., None] * amplitude * direction
        scored = (age >= 1) & (age <= 5)
    else:
        pulse = (age >= 0) & (age < duration)
        raw += pulse[..., None] * amplitude * direction
        scored = age > duration
    target = np.broadcast_to(scored[:, :, None], clean.shape) & valid
    fault = np.broadcast_to(pulse[..., None], clean.shape) & visible
    seq = sequence(base.drive.numpy(), base.gap.numpy(), np.where(visible, raw, 0.),
                   visible, actual, valid, target, fault)
    duration_tensor = torch.full((n,), duration, dtype=torch.int32)
    return seq, torch.from_numpy(np.broadcast_to(age, (n, length)).copy().astype(np.int32)), duration_tensor


def regime_fork_development(seed, count=512):
    """Use only as development data; do not use this generator for frozen claims."""
    base = synthetic(count, seed, 'stationary')
    data = _pack_pair(base, seed + 1)
    for duration in (3, 5, 8, 12):
        data[f'sync_pulse{duration}'] = shared_pulse(base, seed + 20 + duration, duration)
    data['sync_jump'] = shared_pulse(base, seed + 31, -1)

    rng = np.random.default_rng(seed + 2)
    clean = base.target.numpy()
    t = np.arange(clean.shape[1])[None, :, None]
    direction = rng.choice((-1., 1.), size=(len(clean), 1, clean.shape[2]))
    onset, end = 8, 24
    ramp = np.clip((t-onset+1)/14., 0., 1.)
    for kind in ('ramp', 'volatility', 'partial_return'):
        error = (1.8*ramp + .18*rng.standard_normal(clean.shape))*direction
        actual = clean.copy()
        if kind == 'volatility':
            error = 1.60*rng.standard_normal(clean.shape)
        elif kind == 'partial_return':
            error = 2.2*direction + .24*rng.standard_normal(clean.shape)
            actual += .95*direction*(t >= end)
        active = (t >= onset) & (t < end)
        visible = base.visible.numpy()
        y = actual + active*error + .07*rng.standard_normal(clean.shape)
        age = np.broadcast_to(t[:, :, 0]-onset, y.shape[:2]).copy().astype(np.int32)
        duration = torch.full((len(clean),), end-onset, dtype=torch.int32)
        score = (t > end) & (t <= end+5) & base.valid.numpy()
        seq = sequence(base.drive.numpy(), base.gap.numpy(), np.where(visible, y, 0.), visible,
                       actual, base.valid.numpy(), score, active & visible)
        data[kind] = seq, torch.from_numpy(age), duration
    return data, dict(seed=seed, paired=True, series_per_condition=count,
                      cases=list(data), purpose='development-only')
