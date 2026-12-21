"""Fragment and ordinary-flow experts with shared causal encoding."""
import torch
from torch import nn

from .multiscale_vae import MultiScaleVAE


class FragmentExperts(MultiScaleVAE):
    def __init__(self, scales, cell):
        super().__init__(25,51,scales,cell)
        self.morphology=nn.Sequential(nn.Linear(14,24),nn.SiLU(),nn.Linear(24,16))
        self.packet_structure=nn.Sequential(nn.Linear(11,24),nn.SiLU(),nn.Linear(24,16))
        self.ordinary=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,1))
        self.fragment=nn.Sequential(nn.Linear(64,24),nn.SiLU(),nn.Linear(24,1))

    def forward(self,x,history,valid,clock):
        state=self.context(history,valid,clock)
        flow=self.morphology(x[:,:14])
        proto=self.packet_structure(x[:,14:])
        ordinary=self.ordinary(torch.cat((flow,state),1)).squeeze(-1)
        frag=self.fragment(torch.cat((flow,proto,state),1)).squeeze(-1)
        return ordinary,frag
