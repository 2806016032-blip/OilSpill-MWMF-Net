"""Evaluate a full split using projected quantiles in mg/L."""

import torch

from .loss import sample_scores


@torch.no_grad()
def measurement_metrics(quantiles, target):
    """Return percentages on a 0–100 scale. MAPE omits zero references."""
    q = torch.as_tensor(quantiles, dtype=torch.float64)
    y = torch.as_tensor(target, dtype=torch.float64, device=q.device).reshape(-1)
    if q.shape != (y.numel(), 3) or not y.numel():
        raise ValueError("Expected a nonempty N x 3 prediction array and N targets.")
    if not torch.isfinite(q).all() or not torch.isfinite(y).all():
        raise ValueError("Non-finite predictions or references.")
    if (y < 0).any() or (q[:, 0] < 0).any() or (q[:, 1:] < q[:, :-1]).any():
        raise ValueError("Expected nonnegative references and valid ordered quantiles.")

    error = (q[:, 1] - y).abs()
    squared = error.square()
    variation = (y - y.mean()).square().sum()
    positive = y > 0

    def accuracy(delta):
        tolerance = (delta * y).clamp_min(0.01)
        return 100 * (error <= tolerance).double().mean().item()

    return {
        "VC-WIS": sample_scores(q, y).mean().item(),
        "R2": 1 - (squared.sum() / variation).item() if variation > 0 else None,
        "RMSE": squared.mean().sqrt().item(),
        "MAE": error.mean().item(),
        "MAPE": 100 * (error[positive] / y[positive]).mean().item() if positive.any() else None,
        "ACC@5%": accuracy(0.05),
        "ACC@10%": accuracy(0.10),
    }
