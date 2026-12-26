"""Two-level Haar analysis and local subband statistics."""

import torch
from torch import nn
from torch.nn import functional as F


def haar(x):
    a, b = x[..., ::2, ::2], x[..., ::2, 1::2]
    c, d = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    # Keep the LL, H, V, D order at each resolution.
    return torch.stack((
        (a + b + c + d) / 2, (a - b + c - d) / 2,
        (a + b - c - d) / 2, (a - b - c + d) / 2,
    ), dim=2)


class LevelModulator(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = nn.Sequential(
            nn.Conv2d(128, 32, 1, bias=False), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, groups=32, bias=False), nn.GELU(),
            nn.Conv2d(32, 128, 1, bias=False),
        )
        self.global_net = nn.Sequential(
            nn.Linear(256, 32, bias=False), nn.GELU(), nn.Linear(32, 128, bias=False)
        )
        nn.init.zeros_(self.local[-1].weight)
        nn.init.zeros_(self.global_net[-1].weight)

    def forward(self, bands):
        x = bands.flatten(1, 2)
        mean = x.mean((-2, -1))
        std = (x.var((-2, -1), unbiased=False) + 1e-8).sqrt() - 1e-4
        context = self.global_net(torch.cat((mean, std), 1))[:, :, None, None]
        delta = 0.5 * torch.tanh(context + self.local(x))
        return bands * (1 + delta.reshape_as(bands))


def spatial_tokens(bands):
    n, channels, _, h, w = bands.shape
    x = bands.transpose(1, 2).reshape(n * 4, channels, h, w)
    mean = F.adaptive_avg_pool2d(x, 8)
    second = F.adaptive_avg_pool2d(x.square(), 8)
    # Round-off can produce a slightly negative variance in constant regions.
    std = ((second - mean.square()).clamp_min(0) + 1e-8).sqrt() - 1e-4
    stats = torch.cat((mean, std), dim=1)
    # Each subband has 64 spatial positions with 32 means and 32 deviations.
    return stats.reshape(n, 4, 2 * channels, 64).transpose(2, 3)


class WaveletBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 5, stride=2, padding=2, bias=False), nn.GELU(),
            nn.Conv2d(32, 32, 3, stride=2, padding=1, bias=False), nn.GELU(),
        )
        self.filters = nn.ModuleList(
            nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False) for _ in range(2)
        )
        self.scale = nn.Parameter(torch.full((2, 1, 32, 4, 1, 1), 0.1))
        self.register_buffer("band_rms", torch.ones_like(self.scale))
        self.register_buffer("initialized", torch.tensor(False))

    def raw(self, image):
        first = haar(self.stem(image))
        return first, haar(first[:, :, 0])

    @torch.no_grad()
    def fit_scales(self, images):
        """Accumulate channel energies once using the initial stem."""
        if self.initialized.item():
            raise RuntimeError("Subband scales have already been fitted.")
        total = self.band_rms.new_zeros((2, 32, 4), dtype=torch.float64)
        counts = [0, 0]
        for batch in images:
            for i, bands in enumerate(self.raw(batch)):
                total[i] += bands.double().square().sum((0, 3, 4))
                counts[i] += len(bands) * bands.size(-2) * bands.size(-1)
        if not all(counts):
            raise ValueError("Empty training split.")
        rms = torch.stack([energy / count for energy, count in zip(total, counts)])
        rms = rms.sqrt().clamp_min(0.01).float()
        if not torch.isfinite(rms).all():
            raise ValueError("Non-finite subband scales.")
        self.band_rms.copy_(rms.reshape_as(self.band_rms))
        self.initialized.fill_(True)

    def forward(self, image, modulators):
        tokens = []
        for i, bands in enumerate(self.raw(image)):
            normalized = bands / self.band_rms[i]
            residual = self.filters[i](normalized.flatten(1, 2)).reshape_as(bands)
            modulated = modulators[i](normalized + self.scale[i] * residual)
            tokens.append(spatial_tokens(modulated))
        return torch.cat(tokens, dim=1)
