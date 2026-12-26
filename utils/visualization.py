"""Headless training and test figures from in-memory rows or CSV records."""

import gc
import math
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .utils import atomic_output


FONT = {"font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
        "axes.unicode_minus": False}
STYLE = {
    **FONT, "font.size": 15, "axes.labelsize": 18, "axes.labelweight": "bold",
    "legend.fontsize": 17, "lines.linewidth": 2.5, "axes.grid": False,
    "axes.facecolor": "white", "figure.facecolor": "white",
}
REFERENCE = "Reference Concentration (mg/L)"
MEASURED = "Measured Concentration (mg/L)"


def _save(fig, path, dpi):
    with atomic_output(path, binary=True) as stream:
        fig.savefig(stream, format="png", dpi=dpi, facecolor="white")


def plot_training_curves(history, output_path, best_epoch=None):
    """Redraw all completed epochs, including the history restored on resume."""
    rows = list(history)
    if not rows:
        raise ValueError("Expected at least one completed epoch.")
    epochs = np.array([int(row["epoch"]) for row in rows])

    def series(key):
        values = np.array([float(r[key]) if r[key] not in ("", None) else np.nan for r in rows])
        values[~np.isfinite(values)] = np.nan
        return values

    with mpl.rc_context(FONT):
        fig = Figure(figsize=(14, 10))
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2).ravel()
        fig.suptitle("OilSpill-MWMF Net Training", fontsize=18, fontweight="bold")
        style = {"linewidth": 2, "marker": "o" if len(rows) == 1 else None}
        val = series("val_vc_wis")
        axes[0].plot(epochs, series("train_vc_wis"), label="Training", color="#1f77b4", **style)
        axes[0].plot(epochs, val, "--", label="Validation", color="#ff7f0e", **style)
        if best_epoch is None and np.isfinite(val).any():
            best_epoch = epochs[np.nanargmin(val)]
        best = np.isfinite(val) & (epochs == best_epoch) if best_epoch is not None else None
        if best is not None and best.any():
            axes[0].scatter(epochs[best], val[best], marker="*", s=180, zorder=4,
                            color="#d62728", label=f"Best epoch {best_epoch}")
        axes[0].legend()
        axes[0].set_title("(a) VC-WIS Loss Convergence", fontweight="bold")
        axes[0].set_ylabel("VC-WIS (mg/L)")
        for ax, key, title, label in (
            (axes[1], "val_r2", "(b) Validation $R^2$", "$R^2$"),
            (axes[2], "val_rmse", "(c) Validation RMSE", "RMSE (mg/L)"),
            (axes[3], "val_mae", "(d) Validation MAE", "MAE (mg/L)"),
        ):
            values = series(key)
            ax.plot(epochs, values, color="#1f77b4", **style)
            if not np.isfinite(values).any():
                ax.text(0.5, 0.5, "N/A", transform=ax.transAxes, ha="center")
            ax.set_title(title, fontweight="bold")
            ax.set_ylabel(label)
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(True, linestyle="--", alpha=0.6)
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        _save(fig, output_path, 300)
        fig.clear()


def measurement_arrays(rows):
    """Accept test.py dictionaries or csv.DictReader output without loading images."""
    keys = ("reference_mg_L", "measured_mg_L", "lower_mg_L", "upper_mg_L")
    data = np.array([[float(row[k]) for k in keys] for row in rows], dtype=float)
    if not data.size or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError("Expected finite nonnegative measurements.")
    ref, mid, low, high = data.T
    if (low > mid).any() or (mid > high).any():
        raise ValueError("Invalid interval bounds.")
    return ref, mid, low, high


def _limits(values):
    lo, hi = values.min(), values.max()
    pad = 0.05 * (hi - lo if hi > lo else max(1, hi))
    return lo - pad, hi + pad


def _groups(ref):
    """Use (a, b] with zero included in the first bin, and omit empty bins."""
    maximum = ref.max()
    step = 10.0
    if maximum > 150 or 0 < maximum < 10:
        target = maximum / 15
        base = 10.0 ** math.floor(math.log10(target))
        step = next(s * base for s in (1, 2, 5, 10, 20) if s * base >= target)
    ends = step * np.arange(1, math.ceil(maximum / step) + 2)
    indices = np.searchsorted(ends, ref, side="left")
    return [(i * step, (i + 1) * step, np.flatnonzero(indices == i))
            for i in np.unique(indices)]


def _regression(ax, ref, mid):
    bounds = _limits(np.concatenate((ref, mid)))
    ax.scatter(ref, mid, s=120, alpha=0.75, edgecolors="k", linewidths=1.2,
               color="#4C72B0", label="Measurements")
    ax.plot(bounds, bounds, "r--", linewidth=3.5, label="Ideal: $y = x$")
    ax.set(xlim=bounds, ylim=bounds, xlabel=REFERENCE, ylabel=MEASURED)
    ax.legend(loc="upper left", frameon=True, fancybox=True, shadow=True)


def _band(ax, ref, mid, low, high):
    order = np.argsort(ref, kind="stable")
    x = ref[order]
    ax.fill_between(x, low[order], high[order], color="#e0e0e0", alpha=0.5,
                    label="95% Prediction Interval")
    marker = "o" if x[0] == x[-1] else None
    for values, color, label in ((low, "#1f77b4", "Lower Bound (2.5%)"),
                                 (high, "#ff7f0e", "Upper Bound (97.5%)")):
        ax.plot(x, values[order], "--", color=color, alpha=0.8, marker=marker, label=label)
    ax.plot(x, mid[order], color="#2ca02c", linewidth=3.5, marker=marker,
            label="Measured Median ($q_{0.5}$)")
    ax.plot(x, x, ":", color="#d62728", linewidth=4, marker=marker, label="Reference")
    ax.set(xlabel=REFERENCE, ylabel=MEASURED)
    ax.legend(loc="upper left", framealpha=0.9, fancybox=True)


def _intervals(ax, ref, mid, low, high):
    ax.errorbar(ref, mid, yerr=np.vstack((mid - low, high - mid)), fmt="o",
                color="#2ca02c", ecolor="gray", elinewidth=2.5, capsize=5, alpha=0.8,
                label="95% Prediction Interval", markersize=10)
    bounds = _limits(ref)
    ax.plot(bounds, bounds, "r--", linewidth=3.5, label="Ideal Fit")
    ax.set(xlabel=REFERENCE, ylabel=MEASURED)
    ax.legend(loc="upper left", frameon=True)


def _residuals(ax, residuals):
    import seaborn as sns

    mu, std = residuals.mean(), residuals.std()
    fit = len(residuals) > 1 and np.ptp(residuals) > 0 and std > 0
    sns.histplot(x=residuals, kde=fit, stat="density", bins=30, color="#9467bd",
                 edgecolor="black", alpha=0.6, ax=ax)
    if fit:
        x = np.linspace(*ax.get_xlim(), 200)
        density = np.exp(-0.5 * ((x - mu) / std) ** 2) / (std * np.sqrt(2 * np.pi))
        ax.plot(x, density, "k--", linewidth=3.5,
                label=rf"Normal Fit ($\mu$={mu:.2f}, $\sigma$={std:.2f})")
    ax.axvline(0, color="r", linewidth=3, label="Zero Error")
    ax.set(xlabel="Residual (Measured − Reference, mg/L)", ylabel="Density")
    ax.legend(frameon=True)


def _rmse(ax, groups, errors):
    import seaborn as sns

    values = [np.sqrt(np.mean(errors[idx] ** 2)) for _, _, idx in groups]
    bars = ax.bar(np.arange(len(groups)), values, color=sns.color_palette("rocket_r", len(groups)),
                  edgecolor="black", alpha=0.85, width=0.6)
    ax.set_xticks(np.arange(len(groups)), [f"{a:g}" for a, _, _ in groups])
    ax.set_ylim(0, max(values) * 1.26 or 1)
    for bar, value in zip(bars, values):
        ax.annotate(f"{value:.2f}", (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    rotation=90 if len(groups) > 10 and value >= 100 else 0,
                    fontsize=17 if len(groups) <= 10 else 13, fontweight="bold")
    ax.set(xlabel="Concentration Level (Start of Interval, mg/L)", ylabel="RMSE (mg/L)")


def _boxplot(ax, groups, ref, mid):
    import seaborn as sns

    positions = np.arange(len(groups))
    boxes = ax.boxplot([mid[idx] for _, _, idx in groups], positions=positions,
                       widths=0.6, patch_artist=True, showfliers=False,
                       boxprops={"linewidth": 2}, medianprops={"color": "#333333", "linewidth": 2},
                       whiskerprops={"linewidth": 2}, capprops={"linewidth": 2})
    for box, color in zip(boxes["boxes"], sns.color_palette("Set3", len(groups), desat=0.75)):
        box.set_facecolor(color)
    for i, (_, _, idx) in enumerate(groups):
        # Repeatable jitter without changing any training RNG state.
        jitter = ((np.arange(len(idx)) * 0.61803398875 + 0.5) % 1 - 0.5) * 0.2
        ax.scatter(i + jitter, ref[idx], color="#d62728", alpha=0.7, s=64, zorder=3,
                   edgecolor="gray", linewidth=1, label="Reference Samples" if i == 0 else None)
    ax.set_xticks(positions, [f"{a:g}–{b:g}" for a, b, _ in groups],
                  rotation=40 if len(groups) > 8 else 0, ha="right" if len(groups) > 8 else "center")
    ax.set(xlabel="Reference Concentration Range (mg/L)", ylabel=MEASURED)
    ax.legend(loc="upper left", frameon=True)


def plot_test_figures(rows, figures_dir, dpi=900):
    """Render one independent 11 x 8 inch PNG at a time."""
    if dpi not in (300, 600, 900):
        raise ValueError("Choose 300, 600 or 900 DPI.")
    ref, mid, low, high = measurement_arrays(rows)
    groups = _groups(ref)
    plots = (
        ("01_regression", f"(a) Regression Performance (N={len(ref)})",
         _regression, (ref, mid)),
        ("02_prediction_band", "(b) Concentration Estimates with 95% Prediction Bands",
         _band, (ref, mid, low, high)),
        ("03_prediction_intervals", "(c) Sample-Specific 95% Prediction Intervals",
         _intervals, (ref, mid, low, high)),
        ("04_residual_distribution", "(a) Residual Error Distribution",
         _residuals, (mid - ref,)),
        ("05_rmse_per_range", "(b) RMSE Across Concentration Levels",
         _rmse, (groups, mid - ref)),
        ("06_concentration_boxplot", "(c) Measurement Distribution by Concentration Group",
         _boxplot, (groups, ref, mid)),
    )
    with mpl.rc_context(STYLE):
        for name, title, draw, args in plots:
            fig = Figure(figsize=(11, 8))
            FigureCanvasAgg(fig)
            try:
                draw(fig.subplots(), *args)
                fig.tight_layout(rect=(0, 0.12, 1, 1))
                fig.text(0.5, 0.07, title, ha="center", va="bottom", fontsize=20, fontweight="bold")
                _save(fig, Path(figures_dir) / f"{name}.png", dpi)
            finally:
                fig.clear()
                del fig
                gc.collect()
