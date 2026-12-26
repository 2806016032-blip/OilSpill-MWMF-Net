"""Estimate concentration and a 95% prediction interval without reference labels."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import Dataset

from utils.dataset import image_transform, read_image
from utils.utils import (
    common_arguments, load_measurement_model, make_loader, read_config,
    resolve_device, validate_config, write_csv,
)

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
FIELDS = ("image_path", "measured_mg_L", "lower_mg_L", "upper_mg_L")


class ImageFolder(Dataset):
    def __init__(self, root):
        self.root = root.expanduser().resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(self.root)
        self.files = sorted(
            p.relative_to(self.root) for p in self.root.rglob("*")
            if p.is_file() and p.suffix.lower() in EXTENSIONS and self.root in p.resolve().parents
        )
        if not self.files:
            raise ValueError("No supported images in the input directory.")
        self.transform = image_transform()

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.files[index]
        return read_image(self.root / path, self.transform), path.as_posix()


def predict_batch(model, images, device):
    q = model.predict(images.to(device, non_blocking=True))
    if not torch.isfinite(q).all():
        raise FloatingPointError("Non-finite measurement. Check inputs and checkpoint.")
    return q.cpu().tolist()


def prediction_rows(model, loader, device):
    for images, paths in loader:
        for path, (lower, measured, upper) in zip(paths, predict_batch(model, images, device)):
            yield dict(zip(FIELDS, (path, measured, lower, upper)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser, labeled=False)
    parser.add_argument("--weights", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--input", "--input-dir", type=Path, dest="folder")
    parser.add_argument("--output", type=Path, help="Batch prediction CSV path")
    args = parser.parse_args()
    if args.image and args.output:
        parser.error("--output applies to batch predictions only.")
    cfg = read_config(args, "test")
    validate_config(cfg)
    device = resolve_device(cfg["device"])
    model = load_measurement_model(args.weights, device)
    if args.image:
        image = read_image(args.image.expanduser(), image_transform())
        lower, measured, upper = predict_batch(model, image.unsqueeze(0), device)[0]
        print(f"Oil concentration: {measured:.4f} mg/L")
        print(f"95% prediction interval: [{lower:.4f}, {upper:.4f}] mg/L")
    else:
        dataset = ImageFolder(args.folder)
        loader = make_loader(dataset, cfg, device)
        output = (args.output or Path(cfg["output_dir"]) / "predictions.csv").expanduser()
        if output.suffix.lower() != ".csv":
            parser.error("--output must be a CSV file.")
        if output.exists():
            raise FileExistsError("Choose a new --output CSV to preserve the existing file.")
        write_csv(output, FIELDS, prediction_rows(model, loader, device))
        print(f"Saved {len(dataset)} measurements to {output}")


if __name__ == "__main__":
    main()
