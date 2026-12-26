"""Train OilSpill-MWMF Net on a user-provided training and validation split."""

import argparse
import hashlib
import math
from pathlib import Path

import torch
import yaml
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm.auto import tqdm

from models import OilSpillMWMFNet
from utils.dataset import ColorimetricDataset, check_disjoint
from utils.loss import VCWISLoss
from utils.metrics import measurement_metrics
from utils.utils import (
    atomic_output, collect_predictions, common_arguments, display, make_loader,
    read_checkpoint, read_config, resolve_device, restore_rng, rng_state,
    save_checkpoint, seed_process, validate_config, write_csv,
)

FIELDS = ("epoch", "train_vc_wis", "val_vc_wis", "val_r2", "val_rmse", "val_mae", "val_mape")


def build_optimizer(model, weight_decay):
    groups = [
        (1e-4, (model.backbone,)),
        (2e-4, (model.aux_proj, model.sarq)),
        (1e-4, (model.branch, model.attention, model.modulators, model.readout, model.fusion)),
    ]
    params = [
        {"params": [p for module in modules for p in module.parameters() if p.requires_grad],
         "lr": rate}
        for rate, modules in groups
    ]
    selected = [id(p) for group in params for p in group["params"]]
    if len(set(selected)) != len(selected) or set(selected) != {
        id(p) for p in model.parameters() if p.requires_grad
    }:
        raise RuntimeError("Each trainable parameter must belong to exactly one group.")
    return AdamW(params, weight_decay=weight_decay)


def train_epoch(model, loader, loss_fn, optimizer, device, epoch):
    model.train()
    total = 0.0
    for batch in tqdm(loader, desc=f"Epoch {epoch}", leave=False, disable=None):
        images = batch["image"].to(device, non_blocking=True)
        target = batch["y"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
        loss.backward()
        clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(images)
    return total / len(loader.dataset)


def training_loaders(cfg, device):
    root = Path(cfg["data"]["root"]).expanduser()
    train = ColorimetricDataset(root, "train", augment=True, **cfg["augmentation"])
    clean = ColorimetricDataset(root, "train")
    val = ColorimetricDataset(root, "val")
    check_disjoint(train, val)
    manifests = {
        split: hashlib.sha256((root / f"{split}.csv").read_bytes()).hexdigest()
        for split in ("train", "val")
    }
    return (
        make_loader(train, cfg, device, training=True),
        make_loader(clean, cfg, device),
        make_loader(val, cfg, device),
        manifests,
    )


def configure(args):
    cfg = read_config(args, "train")
    resume = args.resume or cfg["train"]["resume"]
    state = None
    if resume:
        path = Path(resume).expanduser().resolve()
        state = read_checkpoint(path, "last")
        cfg = state["config"]
        # Restore the original schedule and batch semantics at an epoch boundary.
        for name in ("epochs", "batch_size", "seed"):
            override = getattr(args, name)
            if override is not None and override != cfg["train"][name]:
                raise ValueError(f"Cannot change {name} while resuming a run.")
        if args.device:
            cfg["device"] = args.device
        if args.data_root:
            cfg["data"]["root"] = args.data_root
        if args.output_dir and Path(args.output_dir).expanduser().resolve() != path.parent:
            raise ValueError("Resume in the directory containing last.pt and best.pt.")
        cfg["output_dir"] = str(path.parent)
    else:
        for name in ("epochs", "seed"):
            if getattr(args, name) is not None:
                cfg["train"][name] = getattr(args, name)
    validate_config(cfg)
    output = Path(cfg["output_dir"]).expanduser()
    if state is None and any((output / name).exists() for name in
                             ("last.pt", "best.pt", "training_log.csv", "config.yaml")):
        raise FileExistsError("Choose a new --output-dir or resume with --resume.")
    return cfg, output, state


def write_best(output, model, epoch, score):
    save_checkpoint(output / "best.pt", {
        "kind": "best", "model": model.state_dict(), "epoch": epoch, "val_vc_wis": score,
    })


def save_history(output, history, best_epoch):
    write_csv(output / "training_log.csv", FIELDS, history)
    # Keep plotting independent of the next epoch's random streams.
    cpu = torch.device("cpu")
    before = rng_state(cpu)
    try:
        from utils.visualization import plot_training_curves
        plot_training_curves(history, output / "training_curves.png", best_epoch)
    finally:
        restore_rng(before, cpu)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after", type=int, metavar="N",
                        help="Pause after N complete epochs of this invocation, keeping the schedule.")
    args = parser.parse_args()
    if args.stop_after is not None and args.stop_after < 1:
        parser.error("--stop-after must be a positive integer.")
    cfg, output, state = configure(args)
    device = resolve_device(cfg["device"])
    train = cfg["train"]
    seed_process(train["seed"])
    batches, clean, validation, manifests = training_loaders(cfg, device)
    if state is not None and manifests != state["manifests"]:
        raise ValueError("Training or validation manifest changed since the last checkpoint.")

    init = cfg["pretrained"]
    model = OilSpillMWMFNet(
        pretrained=state is None and init["enabled"],
        pretrained_path=init["path"] if state is None else None,
    ).to(device)
    optimizer = build_optimizer(model, train["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=train["epochs"], eta_min=0.0)
    loss_fn = VCWISLoss()
    history, best, best_epoch, start = [], math.inf, None, 1
    if state is None:
        model.update_train_statistics(clean, initialize=True)
    else:
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        start = state["epoch"] + 1
        if best_epoch == state["epoch"]:
            # Recover an interrupted best-file write after committing last.pt.
            write_best(output, model, best_epoch, best)
        elif best_epoch is not None:
            previous = read_checkpoint(output / "best.pt", "best")
            if previous["epoch"] != best_epoch or previous["val_vc_wis"] != best:
                raise ValueError("best.pt does not match the resumed training history.")
            del previous
        save_history(output, history, best_epoch)
        restore_rng(state["rng"], device)
        del state

    print(f"Device {device} | Train {len(batches.dataset)} | Validation {len(validation.dataset)}")
    print("Epoch      Train VC-WIS   Val VC-WIS         R²        RMSE         MAE     MAPE (%)")
    end = train["epochs"]
    if args.stop_after is not None:
        end = min(end, start + args.stop_after - 1)
    for epoch in range(start, end + 1):
        train_loss = train_epoch(model, batches, loss_fn, optimizer, device, epoch)
        model.update_train_statistics(clean)
        q, y = collect_predictions(model, validation, device)
        metrics = measurement_metrics(q, y) if torch.isfinite(q).all() else {}
        score = metrics.get("VC-WIS", math.nan)
        improved = math.isfinite(score) and score < best
        if improved:
            best, best_epoch = score, epoch
        row = dict(zip(FIELDS, (
            epoch, train_loss, score, metrics.get("R2"), metrics.get("RMSE"),
            metrics.get("MAE"), metrics.get("MAPE"),
        )))
        history.append(row)
        scheduler.step()
        save_checkpoint(output / "last.pt", {
            "kind": "last", "epoch": epoch, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "best": best, "best_epoch": best_epoch, "history": history,
            "config": cfg, "manifests": manifests, "rng": rng_state(device),
        })
        if improved:
            write_best(output, model, epoch, score)
        if epoch == start:
            with atomic_output(output / "config.yaml") as stream:
                yaml.safe_dump(cfg, stream, sort_keys=False)
        save_history(output, history, best_epoch)
        values = " ".join(f"{display(row[key]):>11}" for key in FIELDS[1:])
        marker = " ★ (best)" if improved else ""
        print(f"{epoch:03d}/{train['epochs']:03d}    {values}{marker}", flush=True)

    if end < train["epochs"]:
        print(f"Paused after epoch {end}. Resume with --resume {output / 'last.pt'}")
        return
    if best_epoch is None:
        raise RuntimeError("No finite validation VC-WIS was recorded.")
    print(f"Best epoch {best_epoch} | VC-WIS {best:.4f} | {output / 'best.pt'}")


if __name__ == "__main__":
    main()
