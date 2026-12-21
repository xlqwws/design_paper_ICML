"""Train frozen hosts and reversible adapters, then score isolated test streams."""
import argparse
import json
from pathlib import Path
import time
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dlvae_icml.reversible_liquid import ReversibleLiquid
from reversible_liquid_data import SEEDS, file_hash, source_data, test_data
from run_dual_evidence_liquid import JointRecurrent, StreamAdapter, concat
from run_innovation_liquid import CHANNELS, LENGTH, Host, fit, gaussian


HOSTS = ('transformer', 'cvae', 'tcn', 'ridge')
VARIANTS = ('reversible', 'no_trial_read', 'no_verify', 'direct_commit')
METHODS = ('static', 'joint_gru', 'instant', 'dual', 'kalman', *VARIANTS)
FIELDS = ('overall','event5','event2to5','early1','early2','early3','early4','early5','spike1','missing')


def host_features(s):
    past = F.pad(s.obs[:, :-1].clamp(-7., 7.), (0,0,1,0))
    present = F.pad(s.visible[:, :-1].float(), (0,0,1,0))
    return torch.cat((s.drive, past, present, torch.log1p(s.gap.unsqueeze(-1))), dim=-1)


class TemporalConvHost(nn.Module):
    """Causal dilated TCN with the same visible input contract as the other hosts."""

    def __init__(self, width=24):
        super().__init__()
        self.embed = nn.Linear(4 + 2*CHANNELS + 1, width)
        self.stages = nn.ModuleList(nn.Conv1d(width,width,3,dilation=d) for d in (1,2,4))
        self.readout = nn.Linear(width,2*CHANNELS)

    def forward(self, s, posterior=False):
        x = self.embed(host_features(s)).transpose(1,2)
        for conv in self.stages:
            x = x + F.silu(conv(F.pad(x,(2*conv.dilation[0],0))))
        mean, log_scale = self.readout(x.transpose(1,2)).chunk(2,-1)
        nll = gaussian(s.target - mean, .07 + F.softplus(log_scale))
        return mean, nll, nll, torch.zeros_like(nll)


def ridge_features(batch):
    x = host_features(batch)
    lagged = F.pad(x[:, :-1,4:12], (0,0,1,0))
    older = F.pad(x[:, :-3,4:12], (0,0,3,0))
    return torch.cat((x, lagged, older, torch.ones_like(x[:,:,0:1])), dim=-1)


class RidgeHost(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('coefficients',torch.zeros(4 + 2*CHANNELS + 1 + 16 + 1, CHANNELS))

    def forward(self, batch):
        return (ridge_features(batch) @ self.coefficients,)

    @torch.no_grad()
    def fit(self, batch, seed):
        index = np.random.default_rng(seed).integers(len(batch.gap), size=len(batch.gap))
        samples = batch.take(index)
        features = ridge_features(samples)
        for c in range(CHANNELS):
            mask = samples.valid[:,:,c]
            x = features[mask].double()
            y = samples.target[:,:,c][mask].double()
            regularizer = torch.eye(x.size(-1), device=x.device, dtype=x.dtype)
            penalty = .001 * len(x)
            weight = torch.linalg.solve(x.T @ x + penalty*regularizer, x.T @ y)
            self.coefficients[:,c] = weight.float()


def host_factory(kind):
    if kind == 'tcn':
        return TemporalConvHost()
    if kind == 'ridge':
        return RidgeHost()
    return Host(kind, 'static')


@torch.jit.script
def kalman_scan(r: Tensor, gaps: Tensor, visible: Tensor, p: Tensor) -> Tensor:
    process, sensor, robust, decay = p.unbind(0)
    state = torch.zeros_like(r[:,0])
    uncertainty = torch.ones_like(state)
    steps = torch.jit.annotate(list[Tensor], [])
    for t in range(r.size(1)):
        dt = gaps[:,t:t+1]
        state = state * torch.exp(-dt * decay)
        uncertainty = (uncertainty + (1. + dt) * process).clamp_max(20.)
        steps.append(state)
        error = torch.where(visible[:,t], r[:,t] - state, torch.zeros_like(state))
        gain = uncertainty / (uncertainty + sensor * (1. + (error/robust).square()))
        state = state + gain * error
        uncertainty = torch.where(visible[:,t], (1.-gain)*uncertainty, uncertainty)
    return torch.stack(steps, dim=1)


class RobustKalman(nn.Module):
    """Adaptive innovation-weighted gain with a carried diagonal uncertainty."""

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.tensor([-3.,-.15,.55,-5.5]).unsqueeze(1).repeat(1,CHANNELS))

    def forward(self, residual, visible, gap):
        p = .001 + F.softplus(self.raw)
        return kalman_scan(residual, gap, visible, p)


class TrialAdapter(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.core = ReversibleLiquid(CHANNELS, name)

    def forward(self, residual, visible, gap):
        return self.core(residual, gap, visible)[0]


class NoCorrection(nn.Module):
    def forward(self, residual, visible, gap):
        return torch.zeros_like(residual)


def adapter_factory(method):
    if method in VARIANTS:
        return TrialAdapter(method)
    if method == 'joint_gru':
        return JointRecurrent(method)
    if method == 'static':
        return NoCorrection()
    if method == 'kalman':
        return RobustKalman()
    return StreamAdapter(method)


class Cache(NamedTuple):
    residual: Tensor
    gap: Tensor
    visible: Tensor
    truth: Tensor
    valid: Tensor
    event: Tensor
    spike: Tensor

    def take(self, indices):
        return Cache(*(v[indices] for v in self))


@torch.no_grad()
def host_cache(net, data, device='cuda'):
    net.eval()
    outputs = []
    for j in range(0,len(data.gap),192):
        s = data.take(slice(j,j+192)).to('cuda')
        base = net(s)[0]
        event = s.shift if s.shift.ndim == 3 else s.shift.unsqueeze(-1)
        valid = s.valid & (torch.arange(LENGTH,device=base.device)[None,:,None] >= 2)
        row = Cache(torch.where(s.visible,s.obs-base,0.),s.gap,s.visible,s.target-base,valid,
                    event.expand_as(valid),s.after_spike)
        outputs.append(Cache(*(x.to(device) for x in row)))
    return Cache(*(torch.cat(k,dim=0) for k in zip(*outputs)))


def residual_error(net, s):
    return net(s.residual,s.visible,s.gap) - s.truth


@torch.no_grad()
def score(net, data, batch_size=192):
    results = []
    for i in range(0,len(data.gap),batch_size):
        s = data.take(slice(i,i+batch_size))
        s = Cache(*(x.cuda() for x in s))
        error = residual_error(net,s).square()
        first = s.event & ~F.pad(s.event[:,:-1],(0,0,1,0))
        ages = [first] + [F.pad(first[:,:-lag],(0,0,lag,0)) & s.event for lag in range(1,5)]
        masks = [s.valid,s.valid&s.event,s.valid&s.event&~first]
        masks.extend(s.valid&a for a in ages)
        masks.extend([s.valid&s.spike,s.valid&~s.visible])
        pairs = [((error*mask).sum((1,2)),mask.sum((1,2))) for mask in masks]
        results.append(torch.stack([item for pair in pairs for item in pair],dim=-1).cpu().numpy())
    return np.concatenate(results)


def adapter_fit(method, seed, train, val, steps):
    torch.manual_seed(seed)
    rng = np.random.default_rng(2211 + seed)
    net = adapter_factory(method).cuda()
    if method == 'static':
        return net, []
    optimizer = torch.optim.AdamW(net.parameters(),lr=.008,weight_decay=.00015)
    best, state, trace = float('inf'), None, []
    for step in range(1,steps+1):
        s = train.take(rng.integers(len(train.gap),size=56))
        error = residual_error(net,s)
        importance = s.valid * (1. + 1.5*s.event + .35*s.spike)
        objective = (error.square() * importance).sum()/importance.sum()
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        nn.utils.clip_grad_norm_(net.parameters(),1.)
        optimizer.step()
        if step % max(1,steps//4) == 0 or step == steps:
            total = score(net,val).sum(0)
            overall, after = np.sqrt(total[0]/total[1]), np.sqrt(total[2]/total[3])
            selection = .50*overall + .50*after
            trace.append(dict(step=step,overall=float(overall),event5=float(after),objective=float(selection)))
            if selection < best:
                best = selection
                state = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
    net.load_state_dict(state)
    return net, trace


def save_weights(net, path):
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},path)
    return file_hash(path)


def json_write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def do_fit(args, dataset, root):
    train, val, meta = source_data(dataset,args.beijing)
    seal = root/'seal.json'
    if seal.exists():
        raise FileExistsError(f'Frozen parameters already recorded in {seal}')
    book = {}
    for host in args.hosts:
        for seed in args.seeds:
            start = time.perf_counter()
            name = f'{host}_{seed}'
            if host == 'ridge':
                base = RidgeHost().cuda()
                base.fit(train,seed)
                fit_trace = []
            else:
                base, _, fit_trace = fit(host,'static',seed,train,val,args.host_steps,
                                         factory=lambda h,m: host_factory(h))
            weights = root/f'host_{name}.pt'
            book[weights.name] = dict(sha=save_weights(base,weights), trace=fit_trace,
                                      parameters=sum(k.numel() for k in base.parameters()))
            print(dataset,name,'host',round(time.perf_counter()-start,1),flush=True)
            train_cache, val_cache = host_cache(base,train), host_cache(base,val)
            for method in args.methods:
                start = time.perf_counter()
                adapted, trace = adapter_fit(method,seed,train_cache,val_cache,args.steps)
                weights = root/f'{host}_{method}_{seed}.pt'
                book[weights.name] = dict(sha=save_weights(adapted,weights),trace=trace,
                                          parameters=sum(k.numel() for k in adapted.parameters()))
                latest = trace[-1] if trace else {}
                print(dataset,host,method,seed,round(time.perf_counter()-start,1),latest,flush=True)
    json_write(seal,dict(source=meta,weights=book,hosts=args.hosts,seeds=args.seeds,methods=args.methods,
                         host_steps=args.host_steps,steps=args.steps,torch=torch.__version__,
                         device=torch.cuda.get_device_name(),script=file_hash(__file__)))


def do_test(args, dataset, root):
    seal = json.loads((root/'seal.json').read_text(encoding='utf-8'))
    for n, info in seal['weights'].items():
        if file_hash(root/n) != info['sha']:
            raise ValueError(f'Checkpoint differs from frozen manifest {n}')
    test, meta = test_data(dataset,args.beijing,args.seoul)
    positions = np.cumsum([len(v.gap) for v in test.values()])[:-1]
    combined = concat(list(test.values()))
    ledger = {'fields':FIELDS,'data':meta,'seal':file_hash(root/'seal.json'),'results':{}}
    for host in seal['hosts']:
        for seed in seal['seeds']:
            start = time.perf_counter()
            base = host_factory(host).cuda()
            base.load_state_dict(torch.load(root/f'host_{host}_{seed}.pt',map_location='cpu'))
            cache = host_cache(base,combined,device='cpu')
            for method in seal['methods']:
                name = f'{host}_{method}_{seed}'
                net = adapter_factory(method).cuda().eval()
                net.load_state_dict(torch.load(root/f'{name}.pt',map_location='cpu'))
                output = root/f'{name}.npz'
                arrays = dict(zip(test,np.split(score(net,cache,batch_size=512),positions)))
                np.savez_compressed(output,**arrays)
                ledger['results'][output.name] = file_hash(output)
            print(dataset,host,seed,'tested in',round(time.perf_counter()-start,1),flush=True)
    json_write(root/'test_ledger.json',ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=('synthetic','transfer'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--beijing', type=Path)
    parser.add_argument('--seoul', type=Path)
    parser.add_argument('--phase', choices=('fit','test','both'), default='both')
    parser.add_argument('--hosts', nargs='+', choices=HOSTS, default=HOSTS)
    parser.add_argument('--seeds', nargs='+', type=int, default=SEEDS)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--steps', type=int, default=64)
    parser.add_argument('--host-steps', type=int, default=144)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.out/args.dataset
    root.mkdir(parents=True,exist_ok=True)
    if args.phase in ('fit','both'):
        do_fit(args,args.dataset,root)
    if args.phase in ('test','both'):
        do_test(args,args.dataset,root)


if __name__ == '__main__':
    main()
