"""Development experiment for a reversible two-hypothesis liquid adapter."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
for folder in (ROOT/'src', ROOT/'scripts'):
    if folder.is_dir():
        sys.path.insert(0, str(folder))
for folder in (WORK/'accumulating_liquid/scripts', WORK/'reversible_liquid/scripts',
               WORK/'liquid_universal/scripts', Path(r'D:\model code\design_paper_ICML\scripts')):
    if folder.is_dir() and str(folder) not in sys.path:
        sys.path.append(str(folder))

import dlvae_icml
for shared_package in (WORK/'joint_rollback/src/dlvae_icml',
                       WORK/'accumulating_liquid/src/dlvae_icml',
                       WORK/'reversible_liquid/src/dlvae_icml',
                       WORK/'liquid_universal/src/dlvae_icml'):
    if shared_package.is_dir() and str(shared_package) not in [str(p) for p in dlvae_icml.__path__]:
        dlvae_icml.__path__.append(str(shared_package))

from dlvae_icml.liquid_regime_fork import liquid_regime_fork
from accumulating_liquid_data import paired, synthetic
from qualified_cases import synthetic_holdout
from regime_fork_cases import regime_fork_development
from run_accumulating_liquid import factory
from run_channel_rollback import run_methods
from run_qualified_rollback import METRICS, masks, pack, score
from dlvae_icml.reversible_liquid import FeedbackQuarantine
from run_reversible_liquid import file_hash, host_factory, json_write
from rollback_forecast import gated_host
from summarize_qualified import aggregate


METHODS = ('liquid_fork', 'liquid_fork_no_joint', 'channel_gate', 'no_extended', 'qualified', 'legacy',
           'accumulating', 'joint_gru', 'bocpd_joint', 'imm')
HOSTS = ('transformer', 'ridge')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_prior(path):
    seal = json.loads(path.read_text(encoding='utf-8'))
    return seal, seal['groups']['synthetic']['model']


def load_models(model, host_name, train_seed):
    host = host_factory(host_name).cuda().eval()
    nets = {name: factory(name).cuda().eval()
            for name in ('accumulating', 'joint_gru', 'bocpd_joint', 'imm')}
    for name, obj in [(f'host_{host_name}_{train_seed}.pt', host),
                      *[(f'{host_name}_{key}_{train_seed}.pt', net) for key, net in nets.items()]]:
        spec = model['weights'][name]
        path = Path(spec['path'])
        assert file_hash(path) == spec['sha']
        obj.load_state_dict(torch.load(str(path), map_location='cpu'))
    return host, nets


def fork_diagnostics(committed, provisional, weights, ages, durations):
    rows = {}
    c = committed.astype(bool)
    p = provisional.astype(bool)
    for name, sl in zip(ages['names'], ages['slices']):
        age = ages['age'][sl]
        dur = ages['duration'][sl]
        committed_case = c[sl]
        provisional_case = p[sl]
        weight_case = weights[sl]
        if name == 'sync_jump' or name == 'jump':
            active = age >= 1
            first = np.full(len(age), -1, dtype=np.int32)
            any_commit = committed_case.any(-1)
            for i in range(len(age)):
                times = np.where(any_commit[i] & active[i])[0]
                if len(times):
                    first[i] = age[i, times[0]]
            rows[name] = dict(commit_rate=float((first >= 0).mean()),
                              median_commit_age=float(np.median(first[first >= 0])) if (first >= 0).any() else None,
                              mean_adapter_weight=float(weight_case.mean()))
            continue
        if name.startswith('sync_pulse') or name.startswith('fault'):
            before = age < 0
            during = (age >= 0) & (age < dur[:, None])
            post = (age > dur[:, None]) & (age <= dur[:, None] + 5)
            rows[name] = dict(committed_pre_event_rate=float((committed_case & before[..., None]).any((1, 2)).mean()),
                              commit_during_rate=float((committed_case & during[..., None]).any((1, 2)).mean()),
                              committed_post5_rate=float((committed_case & post[..., None]).any((1, 2)).mean()),
                              provisional_during_rate=float((provisional_case & during[..., None]).any((1, 2)).mean()),
                              mean_adapter_weight=float(weight_case.mean()))
    return rows


@torch.no_grad()
def run(args):
    source_seal, model = load_prior(args.source_seal)
    if args.seed == 7791203:
        cases, source = regime_fork_development(args.seed, args.count)
        phase = 'development'
    elif args.seed == 7109431:
        # This seed has already been seen in prior development and is never a
        # confirmatory holdout. Keep it available only for exploratory sweeps.
        data, source = synthetic_holdout()
        cases = {k: data[k] for k in ('fault8', 'fault16', 'ramp', 'volatility', 'partial_return')}
        phase = 'development_exploratory_seen_seed'
    elif args.seed == 1468117:
        # One fresh seed is reserved for the frozen synthetic confirmation.
        cases, source = regime_fork_development(args.seed, args.count)
        source = dict(source, purpose='frozen_synthetic_confirmation_only')
        phase = 'synthetic_confirmation'
    elif args.seed == 1750027:
        # Fresh confirmation of the joint rollback update; never use for tuning.
        cases, source = regime_fork_development(args.seed, args.count)
        source = dict(source, purpose='frozen_joint_rollback_confirmation_only')
        phase = 'joint_rollback_confirmation'
    else:
        raise ValueError('Unregistered seed; refuse to mix development and confirmation protocols')
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    code_paths = (Path(__file__), ROOT/'src/dlvae_icml/liquid_regime_fork.py',
                  ROOT/'scripts/regime_fork_cases.py', ROOT/'scripts/run_channel_rollback.py',
                  ROOT/'scripts/analyze_fork_lag_diagnostics.py')
    seal = dict(run_id=f'liquid-regime-fork-{phase}-{args.seed}', phase=phase,
                source=source, source_seal_sha256=digest(args.source_seal),
                model=dict(hosts=HOSTS, seeds=model['seeds'], weights=model['weights'],
                           scale=model['scale'], feedback=model['feedback']),
                methods=METHODS, metrics=METRICS, device=torch.cuda.get_device_name(),
                torch=torch.__version__, code={p.name:digest(p) for p in code_paths})
    seal_path = out/'seal.json'
    json_write(seal_path, seal)
    root = out/f'seed_{args.seed}'
    root.mkdir()
    prepared = list(pack(cases))
    all_results = defaultdict(lambda: defaultdict(dict))
    ledger_outputs = {}
    diagnostics = defaultdict(dict)
    runtime = []
    args0 = type('Args', (), {'development':False})()

    for host_name in HOSTS:
        diagnostics[host_name] = {}
        for train_seed in model['seeds']:
            started = time.perf_counter()
            host, nets = load_models(model, host_name, train_seed)
            gate = FeedbackQuarantine(4, model['feedback']).cuda().eval()
            results = defaultdict(dict)
            commit_parts, provisional_parts, weight_parts, age_parts, duration_parts = [], [], [], [], []
            for names, cuts, series, ages, durations in prepared:
                records = defaultdict(list)
                for start in range(0, len(series.gap), 192):
                    sl = slice(start, start+192)
                    seq = series.take(sl).to('cuda')
                    age = ages[sl].cuda()
                    dur = durations[sl].cuda()
                    defined = masks(seq, age, dur, False)
                    outputs = run_methods(args0, 'synthetic', host, gate, nets,
                                          torch.tensor(model['scale'], device='cuda'), model,
                                          seq, age, dur)
                    base = gated_host(host, gate, seq)
                    stable = base + nets['accumulating'](seq.obs-base, seq.visible, seq.gap)
                    local = outputs['no_extended'][0]
                    scale = torch.tensor(model['scale'], device='cuda')
                    trace = liquid_regime_fork(local, stable, seq.obs, seq.visible,
                                               seq.gap, scale)
                    no_joint = liquid_regime_fork(local, stable, seq.obs, seq.visible,
                                                  seq.gap, scale, joint_rollback=False)
                    empty_choice = torch.full_like(dur[:, None, None].expand_as(trace.committed),
                                                   -1, dtype=torch.long)
                    outputs['liquid_fork'] = (trace.forecast, empty_choice)
                    outputs['liquid_fork_no_joint'] = (no_joint.forecast, empty_choice)
                    for method, (prediction, choice) in outputs.items():
                        if method not in METHODS:
                            continue
                        records[method].append(score(prediction, seq, defined, choice, age, dur))
                    commit_parts.append(trace.committed.detach().cpu().numpy())
                    provisional_parts.append(trace.provisional.detach().cpu().numpy())
                    weight_parts.append(trace.weight.detach().cpu().numpy())
                    age_parts.append(age.detach().cpu().numpy())
                    duration_parts.append(dur.detach().cpu().numpy())
                for method, arrays in records.items():
                    results[method].update(zip(names, np.split(np.concatenate(arrays), cuts)))

            for method, rows in results.items():
                target = root/f'{host_name}_{method}_{train_seed}.npz'
                np.savez_compressed(target, **rows)
                ledger_outputs[target.name] = digest(target)
                all_results[host_name][method][train_seed] = rows

            commits = np.concatenate(commit_parts, axis=0)
            provisionals = np.concatenate(provisional_parts, axis=0)
            weights = np.concatenate(weight_parts, axis=0)
            age_all = np.concatenate(age_parts, axis=0)
            duration_all = np.concatenate(duration_parts, axis=0)
            cursor = 0
            diag_by_case = {}
            for names, cuts, series, ages, durations in prepared:
                ends = [*cuts, len(ages)]
                begin = 0
                for name, end in zip(names, ends):
                    sl = slice(cursor+begin, cursor+end)
                    case_age = age_all[sl]
                    case_duration = duration_all[sl]
                    diag_by_case[name] = fork_diagnostics(
                        commits, provisionals, weights,
                        dict(names=[name], slices=[slice(sl.start, sl.stop)], age=age_all,
                             duration=duration_all), None).get(name, {})
                    begin = end
                cursor += len(ages)
            diagnostics[host_name][train_seed] = diag_by_case
            runtime.append(dict(host=host_name, seed=train_seed,
                                seconds=round(time.perf_counter()-started, 2)))
            print(seal['run_id'], host_name, train_seed, runtime[-1]['seconds'], flush=True)

    ledger = dict(seal=digest(seal_path), source=source, outputs=ledger_outputs)
    json_write(root/'test_ledger.json', ledger)
    summary_rows = []
    for host_name in HOSTS:
        summary_rows.extend(dict(host=host_name, **row) for row in
                            aggregate('synthetic', all_results[host_name], source,
                                      model['seeds'], METRICS, 'liquid_fork'))
    summary = dict(run_id=seal['run_id'], source=source, rows=summary_rows,
                   diagnostics=diagnostics, runtime=runtime)
    (out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    with (out/'summary.csv').open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader(); writer.writerows(summary_rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-seal', type=Path, default=ROOT/'channel_final_v2/seal.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, choices=(7791203, 7109431, 1468117, 1750027), default=7791203)
    p.add_argument('--count', type=int, default=512)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args)


if __name__ == '__main__':
    main()
