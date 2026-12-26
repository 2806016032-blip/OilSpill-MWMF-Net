"""Read user-supplied split manifests and preprocess colorimetric images."""

import csv
import math
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T


def image_transform(*, augment=False, horizontal_flip=0.5, rotation=10):
    steps = [T.Resize((256, 256), interpolation=T.InterpolationMode.BILINEAR)]
    if augment:
        if not 0 <= horizontal_flip <= 1 or not 0 <= rotation <= 180:
            raise ValueError("Invalid flip probability or rotation range.")
        steps.extend([
            T.RandomHorizontalFlip(p=horizontal_flip),
            T.RandomRotation(rotation, interpolation=T.InterpolationMode.NEAREST, fill=0),
        ])
    steps.extend([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return T.Compose(steps)


def read_image(path, transform):
    with Image.open(path) as image:
        return transform(image.convert("RGB"))


def _read_rows(root, split):
    manifest = root / f"{split}.csv"
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        fields = {"image_path", "concentration_mg_L"}
        if not fields.issubset(reader.fieldnames or ()):
            raise ValueError(f"{manifest.name} must contain {sorted(fields)}.")
        if len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"{manifest.name} contains duplicate column names.")
        for row in reader:
            location = f"{manifest.name} line {reader.line_num}"
            if None in row:
                raise ValueError(f"{location}: too many columns. Quote paths containing commas.")
            relative = Path((row["image_path"] or "").strip().replace("\\", "/"))
            path = (root / relative).resolve()
            if relative.is_absolute() or root not in path.parents or not path.is_file():
                raise ValueError(f"{location}: expected an image under the data root.")
            if path in seen:
                raise ValueError(f"{location}: duplicate image.")
            seen.add(path)
            try:
                value = float(row["concentration_mg_L"])
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{location}: invalid concentration.") from exc
            if not math.isfinite(value) or not 0 <= value <= torch.finfo(torch.float32).max:
                raise ValueError(f"{location}: expected a finite nonnegative concentration.")
            yield path, value
    if not seen:
        raise ValueError(f"{manifest.name} has no samples.")


class ColorimetricDataset(Dataset):
    def __init__(self, root, split, *, augment=False, horizontal_flip=0.5, rotation=10):
        if split not in {"train", "val", "test"} or (augment and split != "train"):
            raise ValueError("Use train, val or test. Only training images may be augmented.")
        self.split = split
        self.augment = augment
        self.rows = tuple(_read_rows(Path(root).expanduser().resolve(), split))
        self.transform = image_transform(
            augment=augment, horizontal_flip=horizontal_flip, rotation=rotation
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, value = self.rows[index]
        return {
            "image": read_image(path, self.transform),
            "y": torch.tensor(value, dtype=torch.float32),
            "idx": index,
        }


def check_disjoint(*datasets):
    """Check only the supplied splits, so training can run without a test manifest."""
    seen = {}
    for dataset in datasets:
        for path, _ in dataset.rows:
            if path in seen:
                raise ValueError(f"Shared image across {seen[path]} and {dataset.split}.")
            seen[path] = dataset.split
