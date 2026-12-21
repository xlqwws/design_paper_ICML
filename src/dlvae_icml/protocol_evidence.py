"""Predict the occurrence and magnitude of sparse protocol observations."""
import torch
from torch import nn
from torch.nn import functional as F

from .multiscale_vae import MultiScaleVAE


class ProtocolEvidence(MultiScaleVAE):
    """Condition a hurdle distribution on flow morphology and completed history."""

    def __init__(self, scales, cell):
        super().__init__(17, 35, scales, cell)
        self.observed = nn.Sequential(nn.Linear(14, 24), nn.SiLU(), nn.Linear(24, 16))
        self.predict = nn.Sequential(nn.Linear(48, 24), nn.SiLU(), nn.Linear(24, 6))

    def forward(self, x, history, valid, clock, training=False):
        state = self.context(history, valid, clock)
        presence, level = self.predict(torch.cat((state, self.observed(x[:, :14])), 1)).chunk(2, 1)
        magnitude = level.sigmoid()
        observed = x[:, 14:]
        if training:
            present = (observed > 0).to(x.dtype)
            occurrence_loss = F.binary_cross_entropy_with_logits(presence, present)
            magnitude_loss = (F.smooth_l1_loss(magnitude, observed, reduction='none') * present).mean()
            prior = magnitude.square().mean()
            # The predictive VAE learns source-normal history representations.
            vae = super().forward(x, history, valid, clock, loss=True)
            return occurrence_loss + magnitude_loss + .02 * prior + .03 * vae
        surprise = observed * F.softplus(-presence) + (observed - magnitude).clamp_min(0)
        return surprise.sum(1)
