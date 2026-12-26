"""Spatial attention within each band and conditional semantic fusion."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class BandQueryFusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 16, 64) * 0.1)
        self.key = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64, bias=False))
        self.value = nn.Linear(64, 64, bias=False)
        nn.init.eye_(self.value.weight)
        self.position = nn.Linear(2, 64, bias=False)
        self.band_embedding = nn.Parameter(torch.randn(8, 64) * 0.05)
        axis = torch.linspace(-1, 1, 8)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        self.register_buffer("xy", torch.stack((x, y), -1).reshape(64, 2))

    def forward(self, tokens):
        n = tokens.size(0)
        pos = self.band_embedding[:, None, :] + self.position(self.xy)[None]
        key = self.key(tokens) + pos
        value = self.value(tokens)
        q = self.query.expand(n, -1, -1).reshape(n, 16, 4, 16).transpose(1, 2)
        k = key.reshape(n, 512, 4, 16).transpose(1, 2)
        v = value.reshape(n, 512, 4, 16).transpose(1, 2)
        logits = (q @ k.transpose(-2, -1)) / 4
        weights = logits.reshape(n, 4, 16, 8, 64).softmax(-1)
        pooled = torch.einsum("nhqbs,nhbsd->nhqbd", weights, v.reshape(n, 4, 8, 64, 16))
        return pooled.permute(0, 2, 3, 1, 4).reshape(n, 16, 8, 64).mean(1)


class BandReadout(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Linear(512, 128, bias=False)
        self.second = nn.Linear(128, 64, bias=False)
        # GELU(x) - GELU(-x) = x, so mixing starts at the ordered band mean.
        with torch.no_grad():
            eye = torch.eye(64)
            avg = eye.repeat(1, 8) / 8
            self.first.weight.copy_(torch.cat((avg, -avg), 0))
            self.second.weight.copy_(torch.cat((eye, -eye), 1))

    def forward(self, bands):
        return self.second(F.gelu(self.first(bands.flatten(1))))


class ConditionalFusion(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.mean = nn.Linear(64, 768, bias=False)
            self.aux = nn.Linear(64, 256, bias=False)
            for layer in (self.mean, self.aux):
                nn.init.normal_(layer.weight, std=0.05 / math.sqrt(64))
        with torch.random.fork_rng(devices=[]):
            self.gain = nn.Sequential(
                nn.Linear(64, 8, bias=False), nn.Linear(8, 768, bias=False)
            )
            nn.init.zeros_(self.gain[-1].weight)

    def forward(self, mean, aux, centered, scale):
        gain = 0.1 * torch.tanh(self.gain(centered / scale))
        return mean + self.mean(centered), aux + self.aux(centered), gain
