"""Metrics and plots for all arms.

OWNER: pipeline (Kripan).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    ok = ~np.isnan(p)
    y, p = y[ok], p[ok]
    ss_res = np.sum((y - p) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"n": int(ok.sum()),
            "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
            "mae": float(np.mean(np.abs(y - p))),
            "bias": float(np.mean(p - y)),
            "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")}


def summarize(preds: pd.DataFrame, target: str, arms: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = pd.DataFrame([{"arm": a, **metrics(preds[target].values, preds[a].values)} for a in arms])
    per_site = pd.DataFrame([
        {"arm": a, "site_id": s, **metrics(g[target].values, g[a].values)}
        for a in arms for s, g in preds.groupby("site_id")
    ])
    return overall, per_site


def scatter_plot(preds: pd.DataFrame, target: str, arms: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(arms), figsize=(4 * len(arms), 4), squeeze=False)
    lim = [0, float(np.nanmax(preds[[target] + arms].values)) * 1.05]
    for ax, a in zip(axes[0], arms):
        m = metrics(preds[target].values, preds[a].values)
        ax.scatter(preds[target], preds[a], s=10, alpha=0.6)
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlim=lim, ylim=lim, xlabel=f"Observed {target}", ylabel="Predicted",
               title=f"{a}\nRMSE {m['rmse']:.2f} | R² {m['r2']:.2f}")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
