"""Flow classifier with a bounded residual from a predictive temporal VAE."""
import torch
from torch import nn
from torch.nn import functional as F


class BudgetFlowHead(nn.Module):
    def __init__(self, fields, context_width, mode, max_delta):
        super().__init__()
        self.mode = mode
        self.cap = max_delta
        self.encoder = nn.Sequential(nn.Linear(fields,64),nn.LayerNorm(64),nn.SiLU(),nn.Linear(64,32),nn.SiLU())
        self.anchor = nn.Linear(32,1)
        self.context = nn.Sequential(nn.Linear(context_width,24),nn.SiLU(),nn.Linear(24,1))
        self.reliability = nn.Linear(32,1)

    def forward(self,value,context):
        h=self.encoder(value)
        base=self.anchor(h).squeeze(-1)
        if self.mode=='flow':
            return base
        delta=self.context(context).squeeze(-1)
        if self.mode=='uncapped':
            return base+delta
        return base+self.cap*self.reliability(h).squeeze(-1).sigmoid()*delta.tanh()


def low_fpr_objective(z,y,fraction,weight):
    """Pair anomalies against the minibatch benign upper tail."""
    bce=F.binary_cross_entropy_with_logits(z,y)
    positive=z[y>0]
    negative=z[y==0]
    if not len(positive) or not len(negative) or weight==0:
        return bce
    size=max(1,int(fraction*len(negative)+.999))
    worst=negative.topk(size).values
    pair=F.softplus(worst[:,None]-positive[None,:]).mean()
    return bce+weight*pair

