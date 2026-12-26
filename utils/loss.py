"""Validity-constrained weighted interval score (VC-WIS)."""

import torch
from torch import nn

from models.sarq import project_valid_quantiles


def sample_scores(quantiles, target):
    """Score already projected lower, median and upper predictions in mg/L."""
    lower, median, upper = quantiles.unbind(dim=1)
    y = target.reshape(-1)
    if y.shape != median.shape or not y.numel():
        raise ValueError("Expected one reference concentration per prediction.")
    outside = torch.relu(lower - y) + torch.relu(y - upper)
    return ((y - median).abs() + 0.05 * (upper - lower) + 2 * outside) / 3


class VCWISLoss(nn.Module):
    def forward(self, raw, target):
        return sample_scores(project_valid_quantiles(raw), target).mean()
