"""Statistical anchor-refined quantile regression."""

import torch
from torch import nn
from torch.nn import functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.square().mean(dim=-1, keepdim=True).add(1e-8).sqrt()
        return (x / rms) * self.scale


def regression_layers(dim, outputs):
    return nn.Sequential(
        RMSNorm(dim),
        nn.Linear(dim, 256), nn.GELU(), nn.Dropout(0.10),
        nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.10),
        nn.Linear(128, outputs),
    )


class SARQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(768)
        self.anchor = nn.Sequential(
            nn.Linear(768, 512), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(512, 256), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(256, 1),
        )
        self.refine = regression_layers(1024, 1)
        self.refine_scale = nn.Parameter(torch.tensor(0.10))
        self.interval = regression_layers(1025, 2)

    def forward(self, mean, aux, gain):
        anchor = self.anchor(self.norm(mean) * (1 + gain))
        features = torch.cat((mean, aux), dim=1)
        center = anchor + self.refine_scale * torch.tanh(self.refine(features))
        conditioned = torch.cat((features, center.detach()), dim=1)
        lower, upper = F.softplus(self.interval(conditioned)).chunk(2, dim=1)
        return torch.cat((center - lower, center, center + upper), dim=1)


def project_valid_quantiles(raw):
    """Map raw outputs once to ordered, nonnegative lower, median and upper values."""
    left, middle, right = F.softplus(raw.float()).unbind(dim=1)
    lower = torch.minimum(left, right)
    upper = torch.maximum(left, right)
    return torch.stack((lower, middle.clamp(min=lower, max=upper), upper), dim=1)
