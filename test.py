"""Evaluate a trained checkpoint on a labeled test manifest."""

import argparse
from pathlib import Path

from utils.dataset import ColorimetricDataset, check_disjoint
from utils.metrics import measurement_metrics
from utils.utils import (
    collect_predictions, common_arguments, display, load_measurement_model,
    make_loader, read_config, resolve_device, validate_config, write_csv,
)

FIELDS = ("sample_id", "reference_mg_L", "measured_mg_L", "lower_mg_L", "upper_mg_L")


def sample_rows(q, y):
    for index, (reference, (lower, measured, upper)) in enumerate(zip(y.tolist(), q.tolist()), 1):
        yield dict(zip(FIELDS, (f"sample_{index:06d}", reference, measured, lower, upper)))


def render_reports(rows, output, options):
    if options["save_figures"]:
        from utils.visualization import plot_test_figures
        plot_test_figures(rows, output / "figures", dpi=options["figure_dpi"])
    if options["interactive_report"]:
        from utils.interactive import write_interactive_report
        write_interactive_report(rows, output / "interactive_report.html")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common_arguments(parser)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--figure-dpi", type=int, choices=(300, 600, 900))
    args = parser.parse_args()
    cfg = read_config(args, "test")
    options = cfg["test"]
    if args.interactive:
        options["interactive_report"] = True
    if args.no_figures:
        options["save_figures"] = False
    if args.figure_dpi is not None:
        options["figure_dpi"] = args.figure_dpi
    validate_config(cfg)

    root = Path(cfg["data"]["root"]).expanduser()
    dataset = ColorimetricDataset(root, "test")
    for split in ("train", "val"):
        if (root / f"{split}.csv").is_file():
            check_disjoint(dataset, ColorimetricDataset(root, split))

    device = resolve_device(cfg["device"])
    model = load_measurement_model(args.weights, device)
    loader = make_loader(dataset, cfg, device)
    q, y = collect_predictions(model, loader, device)
    metrics = measurement_metrics(q, y)
    output = Path(cfg["output_dir"]).expanduser() / "test"
    write_csv(output / "metrics.csv", tuple(metrics), [metrics])
    print(f"Test samples: {len(dataset)}")
    for name, value in metrics.items():
        print(f"{name:>10}  {display(value)}")
    rows = list(sample_rows(q, y))
    if options["save_predictions"]:
        write_csv(output / "predictions.csv", FIELDS, rows)
    render_reports(rows, output, options)


if __name__ == "__main__":
    main()
