"""OilSpill-MWMF Net for RGB colorimetric images."""

from pathlib import Path

import timm
import torch
from torch import nn
from torch.utils.data import SequentialSampler
from torch.utils.checkpoint import checkpoint

from .fusion import BandQueryFusion, BandReadout, ConditionalFusion
from .sarq import SARQ, project_valid_quantiles
from .wavelet import LevelModulator, WaveletBranch


def _load_backbone(backbone, path):
    from safetensors.torch import load_file

    state = load_file(str(Path(path).expanduser()), device="cpu")
    target = backbone.state_dict()
    extra = state.keys() - target.keys()
    extra -= {"head.fc.weight", "head.fc.bias", "head.weight", "head.bias"}
    # Some exports persist masks that timm rebuilds from the window geometry.
    for name in ("layers.0.blocks.1.attn_mask", "layers.1.blocks.1.attn_mask"):
        if name in extra:
            block = backbone.get_submodule(name.rsplit(".", 1)[0])
            if "attn_mask" in block._non_persistent_buffers_set and "attn_mask" in block._buffers:
                extra.remove(name)
    if extra:
        raise ValueError(f"Unexpected backbone keys: {sorted(extra)[:5]}")
    backbone.load_state_dict({k: v for k, v in state.items() if k in target}, strict=True)


class SEGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(256, 32), nn.GELU(), nn.Linear(32, 256), nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.net(x)


class OilSpillMWMFNet(nn.Module):
    """Forward returns raw quantiles. Use predict() for measurements in eval mode."""

    def __init__(self, *, pretrained=False, pretrained_path=None):
        super().__init__()
        self.backbone = timm.create_model(
            "swinv2_tiny_window16_256.ms_in1k",
            pretrained=pretrained and pretrained_path is None,
            num_classes=0, global_pool="",
        )
        if pretrained_path is not None:
            _load_backbone(self.backbone, pretrained_path)
        self.aux_proj = nn.Sequential(
            nn.LayerNorm(3072), nn.Linear(3072, 256), nn.GELU(), nn.Dropout(0.12),
            SEGate(), nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.12),
        )
        self.sarq = SARQ()
        for head in (self.aux_proj, self.sarq):
            for layer in head.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_normal_(layer.weight)
                    nn.init.zeros_(layer.bias)

        with torch.random.fork_rng(devices=[]):
            self.branch = WaveletBranch()
        with torch.random.fork_rng(devices=[]):
            self.attention = BandQueryFusion()
        with torch.random.fork_rng(devices=[]):
            self.modulators = nn.ModuleList([LevelModulator(), LevelModulator()])
        with torch.random.fork_rng(devices=[]):
            self.readout = BandReadout()
        self.fusion = ConditionalFusion()
        self.register_buffer("train_center", torch.zeros(1, 64))
        self.register_buffer("train_rms", torch.ones(()))
        self.register_buffer("train_count", torch.zeros((), dtype=torch.long))

    def _semantic(self, image):
        features = self.backbone.forward_features(image)
        if features.ndim == 4 and features.size(1) == 768:
            features = features.permute(0, 2, 3, 1)
        if features.size(-1) != 768:
            raise ValueError("Unexpected SwinV2 feature layout.")
        tokens = features.reshape(len(image), 64, 768).float()
        with torch.autocast(device_type=image.device.type, enabled=False):
            mean = tokens.mean(1)
            maximum = tokens.amax(1)
            std = tokens.std(1, unbiased=False) + 1e-6
            stats = torch.cat((mean, maximum, std, (maximum - mean).abs()), 1)
            return mean, self.aux_proj(stats)

    def _wave(self, image):
        with torch.autocast(device_type=image.device.type, enabled=False):
            tokens = self.branch(image.float(), self.modulators)
            return self.readout(self.attention(tokens))

    @torch.no_grad()
    def update_train_statistics(self, loader, *, initialize=False):
        """Use a complete, unaugmented training loader before training and validation."""
        dataset = loader.dataset
        if (dataset.split != "train" or dataset.augment or loader.drop_last
                or not isinstance(loader.sampler, SequentialSampler)):
            raise ValueError("Expected the full training split without augmentation.")
        device = self.train_center.device

        def images():
            seen = 0
            for batch in loader:
                indices = batch["idx"]
                expected = torch.arange(seen, seen + len(indices), device=indices.device)
                if not torch.equal(indices, expected):
                    raise ValueError("Expected each training image exactly once in order.")
                seen += len(batch["image"])
                yield batch["image"].to(device, dtype=torch.float32)
            if seen != len(dataset):
                raise ValueError("Incomplete training pass.")

        previous = self.training
        self.eval()
        try:
            with torch.autocast(device_type=device.type, enabled=False):
                if initialize:
                    self.branch.fit_scales(images())
                    return
                if not self.branch.initialized.item():
                    raise RuntimeError("Initialize subband scales before training.")
                descriptors = torch.cat([self._wave(x) for x in images()])
                center = descriptors.mean(0, keepdim=True)
                scale = (descriptors - center).square().mean().sqrt().clamp_min(1e-4)
                if not torch.isfinite(scale):
                    raise ValueError("Invalid training descriptors.")
                self.train_center.copy_(center)
                self.train_rms.copy_(scale)
                self.train_count.fill_(len(descriptors))
        finally:
            self.train(previous)

    def _decode(self, image, centered, scale):
        mean, aux = self._semantic(image)
        with torch.autocast(device_type=image.device.type, enabled=False):
            return self.sarq(*self.fusion(mean, aux, centered, scale))

    def forward(self, image):
        if image.ndim != 4 or image.shape[1:] != (3, 256, 256) or not len(image):
            raise ValueError("Expected a nonempty batch of RGB images shaped N x 3 x 256 x 256.")
        if not self.branch.initialized.item():
            raise RuntimeError("Initialize training statistics or load a fitted checkpoint.")
        if not self.training:
            if not self.train_count.item():
                raise RuntimeError("Refresh training statistics before evaluation.")
            centered = self._wave(image) - self.train_center
            return self._decode(image, centered, self.train_rms)

        # Checkpoint blocks share the full physical batch statistics, including short batches.
        blocks = image.split(8)
        with torch.autocast(device_type=image.device.type, enabled=False):
            wave = torch.cat([checkpoint(self._wave, x, use_reentrant=False) for x in blocks])
            centered = wave - wave.mean(0, keepdim=True)
            scale = centered.detach().square().mean().sqrt().clamp_min(1e-4)
        return torch.cat([
            checkpoint(self._decode, x, z, scale, use_reentrant=False)
            for x, z in zip(blocks, centered.split(8))
        ])

    @torch.no_grad()
    def predict(self, image):
        if self.training:
            raise RuntimeError("Call eval() before predict().")
        return project_valid_quantiles(self(image))
