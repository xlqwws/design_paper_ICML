"""Measure held-out adaptation curves and illustrate the state-update mechanism."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from dlvae_icml.dual_evidence_liquid import DualEvidenceLiquid
from run_dual_evidence_liquid import factory
from run_innovation_liquid import HOSTS, challenge


@torch.no_grad()
def adaptation(directory):
    dtype = torch.float32
    device = 'cuda'
    episode = challenge(np.random.default_rng(886270), 1024, 'jump').to(device)
    previous = torch.cat((torch.zeros_like(episode.shift[:, :1]), episode.shift[:, :-1]), dim=1)
    starts = episode.shift & ~previous
    groups = [starts]
    for lag in range(1, 5):
        groups.append(torch.cat((torch.zeros_like(starts[:, :lag]), starts[:, :-lag]), dim=1))
    age_mask = torch.stack(groups, dim=0).unsqueeze(-1) & episode.valid.unsqueeze(0)
    data = {}
    for host in HOSTS:
        data[host] = {}
        for method in ('static', 'gru', 'liquid', 'temporal', 'instant', 'dual'):
            totals = torch.zeros(5, device=device, dtype=dtype)
            for seed in (11, 22, 33):
                model = factory(host, method).to(device).eval()
                weights = torch.load(directory / f'synthetic_{host}_{method}_{seed}.pt', map_location='cpu')
                model.load_state_dict(weights)
                for row in range(0, len(episode.gap), 128):
                    selected = slice(row, row+128)
                    batch = episode.take(selected)
                    estimate = model(batch)[0]
                    totals += ((estimate - batch.target).square().unsqueeze(0) * age_mask[:, selected]).sum((1, 2, 3))
            data[host][method] = (totals / (3 * age_mask.sum((1, 2, 3)))).sqrt().cpu().tolist()
    return data


@torch.no_grad()
def impulse():
    core = DualEvidenceLiquid(4)
    scenarios = {'Single spike': [torch.tensor([[8., 0., 0., 0.]])],
                 'Shared change': [torch.tensor([[2., -2., 2., -2.]])] * 7,
                 'One-channel change': [torch.tensor([[2., 0., 0., 0.]])] * 7}
    values = {}
    for label, events in scenarios.items():
        state = None
        rows = []
        for r in [torch.zeros(1, 4)]*2 + events + [torch.zeros(1, 4)]*(9-len(events)):
            forecast, state, rate, confidence = core.step(r, torch.ones(1), torch.ones_like(r, dtype=torch.bool), state)
            rows.append(dict(residual=float(r[0, 0]), gain=float(rate[0, 0]),
                             correction=float(state.correction[0, 0]),
                             confidence=float(confidence[0, 0]), issued=float(forecast[0, 0])))
        values[label] = rows
    return values


def render(curves, traces, path):
    fig = plt.figure(figsize=(11.4, 6.8), layout='constrained')
    grid = fig.add_gridspec(2, 2)
    palette = dict(dual='#005c9d', temporal='#a56332', gru='#395f4a', static='#727a89',
                   liquid='#946d92', instant='#8b3434')
    labels = dict(dual='Dual evidence', temporal='Temporal only', gru='GRU adapter',
                  static='No adapter', liquid='Magnitude liquid', instant='Instant trust')
    for i, (host, values) in enumerate(curves.items()):
        ax = fig.add_subplot(grid[0, i])
        for method in ('static', 'gru', 'liquid', 'instant', 'temporal', 'dual'):
            ax.plot(range(1, 6), values[method], marker='o', ms=4, color=palette[method],
                    label=labels[method], lw=2.5 if method == 'dual' else 1.3)
        ax.set_title('Transformer' if host == 'transformer' else 'Conditional VAE', fontweight='bold')
        ax.set(xlabel='Forecast index after regime change', ylabel='Forecast RMSE', xticks=range(1, 6))
        ax.grid(alpha=.22)
        if i == 0:
            ax.legend(ncol=2, fontsize=8, frameon=False)
    palette2 = ['#925445', '#005c9d', '#387166']
    for col, key, label in ((0, 'gain', 'Event write gain'), (1, 'correction', 'New correction state')):
        ax = fig.add_subplot(grid[1, col])
        for color, (event, rows) in zip(palette2, traces.items()):
            ax.plot(range(-2, len(rows)-2), [r[key] for r in rows], label=event, color=color,
                    marker='.', linewidth=2.)
        ax.axvline(0, color='#9098a2', lw=.9, linestyle=':')
        ax.set(xlabel='Event index (first change at 0)', ylabel=label)
        ax.set_title('Mechanism probe · default parameters', fontweight='bold')
        ax.grid(alpha=.22)
        if col == 0:
            ax.legend(fontsize=8, frameon=False)
    for ax in fig.axes:
        ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=165, facecolor='white')
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    curves, trace = adaptation(a.run), impulse()
    (a.out/'adaptation.json').write_text(json.dumps(dict(curves=curves, probe=trace), indent=2), encoding='utf-8')
    render(curves, trace, a.out/'adaptation.png')


if __name__ == '__main__':
    main()
