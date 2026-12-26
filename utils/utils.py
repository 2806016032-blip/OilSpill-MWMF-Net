"""Shared configuration, checkpoint and data-loading utilities."""

import csv
import math
import os
import random
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from models import OilSpillMWMFNet

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def common_arguments(parser, *, labeled=True):
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--device", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--output-dir")
    if labeled:
        parser.add_argument("--data-root")


def read_config(args, section):
    with args.config.expanduser().open(encoding="utf-8-sig") as stream:
        cfg = yaml.safe_load(stream)
    if not isinstance(cfg, dict):
        raise ValueError("Expected a YAML configuration mapping.")
    for name in ("data", "train", "test", "pretrained", "augmentation"):
        if not isinstance(cfg.get(name), dict):
            raise ValueError(f"Missing configuration section: {name}")
    for key in ("device", "output_dir"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    if args.batch_size is not None:
        cfg[section]["batch_size"] = args.batch_size
    if getattr(args, "data_root", None) is not None:
        cfg["data"]["root"] = args.data_root
    return cfg


def validate_config(cfg):
    train, test = cfg["train"], cfg["test"]
    for path in (cfg["data"]["root"], cfg["output_dir"]):
        if not isinstance(path, str) or not path.strip():
            raise ValueError("Data and output directories must be nonempty paths.")
    for value, high in ((train["weight_decay"], math.inf),
                        (cfg["augmentation"]["horizontal_flip"], 1),
                        (cfg["augmentation"]["rotation"], 180)):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= high:
            raise ValueError("Invalid weight decay or data augmentation value.")
    for value in (train["epochs"], train["batch_size"], test["batch_size"]):
        if type(value) is not int or value < 1:
            raise ValueError("Epochs and batch sizes must be positive integers.")
    workers = cfg["data"]["num_workers"]
    if type(workers) is not int or workers < 0:
        raise ValueError("num_workers must be a nonnegative integer.")
    seed = train["seed"]
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**32):
        raise ValueError("Use null or an unsigned 32-bit integer for seed.")
    for flag in (cfg["pretrained"]["enabled"], test["save_predictions"],
                 test["save_figures"], test["interactive_report"]):
        if type(flag) is not bool:
            raise ValueError("Use true or false for configuration switches.")
    if test["figure_dpi"] not in (300, 600, 900):
        raise ValueError("figure_dpi must be 300, 600 or 900.")


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in ("cuda", "cpu"):
        raise ValueError("Choose one CUDA device or CPU.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or check the installation.")
    if device.type == "cuda" and device.index is not None and device.index >= torch.cuda.device_count():
        raise ValueError(f"{device} is outside the visible CUDA device range.")
    return device


def seed_process(seed):
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)


def _seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loader(dataset, cfg, device, *, training=False):
    section = "train" if training else "test"
    return DataLoader(
        dataset, batch_size=cfg[section]["batch_size"], shuffle=training,
        num_workers=cfg["data"]["num_workers"], pin_memory=device.type == "cuda",
        worker_init_fn=_seed_worker, drop_last=False,
    )


def rng_state(device):
    # Plain containers and tensors keep the checkpoint compatible with weights_only.
    kind, keys, pos, cached, value = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (str(kind), keys.tolist(), int(pos), int(cached), float(value)),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    kind, keys, pos, cached, value = state["numpy"]
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), pos, cached, value))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


@contextmanager
def atomic_output(path, binary=False):
    """Replace a completed artifact only after the new file has closed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {"mode": "wb"} if binary else {"mode": "w", "encoding": "utf-8", "newline": ""}
    tmp = NamedTemporaryFile(dir=path.parent, delete=False, **options)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def write_csv(path, fields, rows):
    with atomic_output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(path, state):
    with atomic_output(path, binary=True) as stream:
        torch.save(state, stream)


def read_checkpoint(path, kind):
    state = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or state.get("kind") != kind or "model" not in state:
        raise ValueError(f"Expected an OilSpill-MWMF Net {kind}.pt checkpoint.")
    return state


def load_measurement_model(path, device):
    state = read_checkpoint(path, "best")
    model = OilSpillMWMFNet(pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval()


@torch.no_grad()
def collect_predictions(model, loader, device):
    """Preserve manifest order and evaluate the entire split, including its last batch."""
    model.eval()
    predictions, targets = [], []
    for batch in loader:
        predictions.append(model.predict(batch["image"].to(device, non_blocking=True)).cpu())
        targets.append(batch["y"])
    if not targets or sum(map(len, targets)) != len(loader.dataset) or any(
        q.shape != (len(y), 3) for q, y in zip(predictions, targets)
    ):
        raise ValueError("Expected one prediction per sample.")
    return torch.cat(predictions), torch.cat(targets)


def display(value):
    return "N/A" if value is None else f"{value:.4f}"
