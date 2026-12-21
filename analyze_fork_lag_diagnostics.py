"""Development-only per-step recovery and first-commit attribution."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/'src'))
import run_regime_fork_study as study

from dlvae_icml.liquid_regime_fork import liquid_regime_fork
from dlvae_icml.qualified_rollback import track_recovery, select_forecast
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from regime_fork_cases import regime_fork_development
from rollback_forecast import gated_host
from run_qualified_rollback import branch_proposals


CASES = ('jump', 'sync_jump', 'sync_pulse3', 'sync_pulse5', 'sync_pulse8', 'sync_pulse12')
HOSTS = ('transformer', 'ridge')


@torch.no_grad()
def run(out):
    source_seal, model = study.load_prior(ROOT/'channel_final_v2/seal.json')
    data, source = regime_fork_development(7791203, 512)
    scale = torch.tensor(model['scale'], device='cuda')
    gate = FeedbackQuarantine(4, model['feedback']).cuda().eval()
    result = dict(source=source, hosts={}, method='liquid_fork_vs_no_extended',
                  diagnostic_only=True)
    for host_name in HOSTS:
        result['hosts'][host_name] = {}
        for train_seed in model['seeds']:
            host, nets = study.load_models(model, host_name, train_seed)
            core = nets['accumulating'].core
            by_case = {}
            for case in CASES:
                series, ages, durations = data[case]
                lag_parts = defaultdict(lambda: defaultdict(list))
                weight_parts = defaultdict(list)
                activity_parts = defaultdict(list)
                committed_parts = []
                for start in range(0, len(ages), 192):
                    sl = slice(start, start+192)
                    seq = series.take(sl).to('cuda')
                    age = ages[sl].to('cuda')
                    duration = durations[sl].to('cuda')
                    base = gated_host(host, gate, seq)
                    stable = base + nets['accumulating'](seq.obs-base, seq.visible, seq.gap)
                    evidence = track_recovery(seq.obs, seq.visible, seq.gap, scale, False, 48)
                    shadow = branch_proposals(host, core, gate, seq, evidence.plan, stable)
                    local = select_forecast(seq.obs, seq.visible, stable, shadow,
                                            evidence, scale)
                    trace = liquid_regime_fork(local, stable, seq.obs, seq.visible,
                                               seq.gap, scale)
                    no_joint = liquid_regime_fork(local, stable, seq.obs, seq.visible,
                                                  seq.gap, scale, joint_rollback=False)
                    committed = trace.committed.any(-1)
                    committed_parts.append(committed.cpu().numpy())
                    for lag in range(1, 6):
                        if int(duration[0]) < 0:
                            time_mask = (age >= lag) & (age < lag+1)
                        else:
                            time_mask = age == duration[:, None] + lag
                        mask = seq.valid & time_mask.unsqueeze(-1)
                        count = mask.sum((1, 2)).clamp_min(1)
                        for method, prediction in (('liquid_fork', trace.forecast),
                                                   ('liquid_fork_no_joint', no_joint.forecast),
                                                   ('no_extended', local)):
                            sq = ((prediction-seq.target).square()*mask).sum((1, 2))
                            lag_parts[lag][method].append(torch.stack((sq, count), 1).cpu().numpy())
                        weight_parts[lag].append(((trace.weight*mask).sum((1, 2))/count).cpu().numpy())
                        active = (trace.provisional | trace.committed).any(-1) & time_mask
                        activity_parts[lag].append(active.any(1).cpu().numpy())

                duration_value = int(durations[0])
                commits = np.concatenate(committed_parts, axis=0)
                first_age = np.full(len(ages), 10**6, dtype=np.int32)
                for i in range(len(ages)):
                    times = np.flatnonzero(commits[i])
                    if len(times):
                        first_age[i] = int(ages[i, times[0]])
                timing = dict(pre_event_rate=float((first_age < 0).mean()),
                              new_commit_during_rate=float(((first_age >= 0) &
                                                            (first_age < duration_value)).mean())
                              if duration_value >= 0 else None,
                              commit_after_event_rate=float(((first_age > duration_value) &
                                                             (first_age < 10**6)).mean())
                              if duration_value >= 0 else float((first_age < 10**6).mean()))
                step_metrics = {}
                for lag in range(1, 6):
                    step_metrics[str(lag)] = {}
                    for method in ('liquid_fork', 'liquid_fork_no_joint', 'no_extended'):
                        arr = np.concatenate(lag_parts[lag][method], axis=0)
                        rmse = np.sqrt(arr[:, 0].sum()/arr[:, 1].sum())
                        seq_rmse = np.sqrt(arr[:, 0]/arr[:, 1])
                        step_metrics[str(lag)][method] = dict(rmse=float(rmse),
                                                              n=int((arr[:, 1] > 0).sum()),
                                                              seq_rmse_mean=float(seq_rmse[arr[:,1]>0].mean()))
                    step_metrics[str(lag)]['mean_weight'] = float(np.concatenate(weight_parts[lag]).mean())
                    step_metrics[str(lag)]['active_series_rate'] = float(np.concatenate(activity_parts[lag]).mean())
                by_case[case] = dict(first_commit_age=timing, per_step=step_metrics)
            result['hosts'][host_name][str(train_seed)] = by_case
            print(host_name, train_seed, 'done', flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args.out)


if __name__ == '__main__':
    main()
