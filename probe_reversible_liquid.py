"""Inspect the learned trial lifecycle under a strictly identical paired prefix."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from reversible_liquid_data import TEST_SPLIT, paired_synthetic
from run_reversible_liquid import host_factory, adapter_factory, host_cache


@torch.no_grad()
def run(sealed):
    frozen = json.loads((sealed/'seal.json').read_text(encoding='utf-8'))
    records = paired_synthetic(1024,TEST_SPLIT,('jump','pulse'))
    a = records['jump']
    first = a.shift & ~torch.nn.functional.pad(a.shift[:,:-1],(0,0,1,0))
    lower_bound = ((a.target[first] - records['pulse'].target[first]).square().mean()/4).sqrt().item()
    result = dict(first_step_pair_rmse_lower_bound=lower_bound, paired_target_points=int(first.sum()), hosts={})
    first = first.cuda()
    for host in frozen['hosts']:
        result['hosts'][host] = {}
        for method in ('reversible','no_verify','no_trial_read','direct_commit'):
            by_case = {k:np.zeros(6,dtype=float) for k in records}
            prefix_errors = []
            for seed in frozen['seeds']:
                base = host_factory(host).cuda().eval()
                base.load_state_dict(torch.load(sealed/f'host_{host}_{seed}.pt',map_location='cpu'))
                adapter = adapter_factory(method).cuda().eval()
                adapter.load_state_dict(torch.load(sealed/f'{host}_{method}_{seed}.pt',map_location='cpu'))
                core = adapter.core
                predictions = {}
                for case,value in records.items():
                    data = host_cache(base,value)
                    state = core.initial_state(data.residual[:,0])
                    outputs = []
                    for t in range(data.gap.size(1)):
                        estimate,prior = core.predict(data.gap[:,t],state)
                        state,info = core.assimilate(prior,data.residual[:,t],data.visible[:,t])
                        outputs.append(estimate)
                        next_event = first[:,t] & data.visible[:,t]
                        change = state.committed - prior.committed
                        take = next_event.sum()
                        by_case[case] += np.array([float(take),float(info.verified_mass[next_event].sum()),
                                                   float((info.verified_mass[next_event]>.5).sum()),
                                                   float(change[next_event].abs().sum()),
                                                   float(prior.mass[next_event].sum()),
                                                   float(state.mass[next_event].sum())])
                    predictions[case] = torch.stack(outputs,dim=1) + value.target.cuda() - data.truth
                identical = first.to(torch.int32).cumsum(dim=1) <= first.to(torch.int32)
                mismatch = (predictions['jump']-predictions['pulse']).abs()[identical].max().item()
                if mismatch > 1e-5:
                    raise AssertionError(f'Identical prefix led to different forecasts: {host} {method} {mismatch}')
                prefix_errors.append(mismatch)
            result['hosts'][host][method] = dict(prefix_max=max(prefix_errors),cases={})
            for case,v in by_case.items():
                result['hosts'][host][method]['cases'][case] = dict(next_observations=int(v[0]),
                    verified_mass=float(v[1]/v[0]), fraction_above_half=float(v[2]/v[0]),
                    committed_revision=float(v[3]/v[0]), incoming_trial=float(v[4]/v[0]),
                    remaining_trial=float(v[5]/v[0]))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--frozen',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = run(args.frozen)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'mechanism.json').write_text(json.dumps(result,indent=2,allow_nan=False),encoding='utf-8')


if __name__ == '__main__':
    main()
