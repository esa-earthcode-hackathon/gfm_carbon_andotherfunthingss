#!/usr/bin/env python
"""Final leave-one-site-out comparison of TerraMind input modalities for daily GPP (XGB, 640 m window).

Arms (all XGBoost, same weather predictors: SW_IN, SW_IN_POT, TA, VPD, day of year):
  No embedding   weather only                         (model xgb_met)
  S2 / S1 / S2+S1  weather + TerraMind embedding, 640 m  (model xgb_met_raw_c4)

Metric: NRMSE = RMSE / mean observed GPP of the held-out site (pooled: of all test days), in %.
Each modality can take several run folders (one per seed); values are the mean over runs and the
plot shows the min-max range as an error bar.

Output (--out):
  tables.md                  tables ready for the slides
  table_per_site.csv         per held-out site and pooled: RMSE and NRMSE per arm (mean, min, max)
  fig_nrmse_per_site.png     NRMSE per held-out site and pooled

Usage:
  python scripts/modality_report.py \
      --s2   outputs/experiments_20261203_153727 outputs/seeds_s2only/experiments_* \
      --s1   outputs/experiments_20261203_154345 outputs/seeds_s1only/experiments_* \
      --s2s1 outputs/experiments_20261203_143041 outputs/seeds_pairs/experiments_*
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SITES = ["SE-Htm", "SE-Nor", "SE-Ros", "SE-Svb"]
POOLED = "All sites"
MODEL, BASE = "xgb_met_raw_c4", "xgb_met"
ARMS = ["No embedding", "S2", "S1", "S2+S1"]
COLORS = {"No embedding": "#9a9a9a",                                 # baseline: neutral grey
          "S2": "#257de0", "S1": "#f47230", "S2+S1": "#00b894"}     # categorical slots 1-3


def table(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:                                  # tabulate not installed
        return df.to_string(index=index)


def scores(run, setting, model):
    """RMSE and NRMSE per held-out site + pooled, from the predictions of one run."""
    p = pd.read_csv(Path(run) / f"predictions_{setting}.csv").dropna(subset=[model])
    rows = []
    for site, g in list(p.groupby("site")) + [(POOLED, p)]:
        rmse = float(np.sqrt(np.mean((g.GPP - g[model]) ** 2)))
        rows.append({"site": site, "n": len(g), "rmse": rmse, "nrmse": 100 * rmse / g.GPP.mean()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2", nargs="+", required=True, help="run folder(s) with S2-only embeddings")
    ap.add_argument("--s1", nargs="+", required=True, help="run folder(s) with S1-only embeddings")
    ap.add_argument("--s2s1", nargs="+", required=True, help="run folder(s) with S2+S1 embeddings")
    ap.add_argument("--setting", default="loso_daily_gap5")
    ap.add_argument("--out", default="outputs/modality_report")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = {"S2": args.s2, "S1": args.s1, "S2+S1": args.s2s1}
    parts = []
    for arm, dirs in runs.items():
        for d in dirs:
            parts.append(scores(d, args.setting, MODEL).assign(arm=arm, run=d))
    for d in sum(runs.values(), []):                      # baseline is in every run (no embedding used)
        parts.append(scores(d, args.setting, BASE).assign(arm="No embedding", run=d))
    D = pd.concat(parts)

    A = D.groupby(["site", "arm"]).agg(n=("n", "first"), runs=("run", "nunique"),
                                       rmse=("rmse", "mean"), rmse_min=("rmse", "min"), rmse_max=("rmse", "max"),
                                       nrmse=("nrmse", "mean"), nrmse_min=("nrmse", "min"),
                                       nrmse_max=("nrmse", "max")).reset_index()
    A.round(3).to_csv(out / "table_per_site.csv", index=False)
    order = SITES + [POOLED]

    # --- table for the slides: RMSE / NRMSE (%)
    cell = A.assign(val=[f"{r:.2f} / {n:.0f}%" for r, n in zip(A.rmse, A.nrmse)])
    T = cell.pivot(index="site", columns="arm", values="val")[ARMS].reindex(order)
    T.insert(0, "Test days", A[A.arm == "S1"].set_index("site").n.reindex(order).astype(int))
    T.index.name = "Held-out site"
    nruns = A[A.arm != "No embedding"].groupby("arm").runs.max().to_dict()
    md = ["## Daily GPP, leave-one-site-out, XGB 640 m: RMSE / NRMSE", "",
          "Trained on three sites, tested on the held-out site. NRMSE = RMSE / mean observed GPP "
          "of the held-out site. Lower is better.", "",
          table(T), "",
          "No embedding: XGB on daily weather (SW_IN, SW_IN_POT, TA, VPD) and day of year. "
          "S2, S1, S2+S1: the same predictors plus the frozen TerraMind embedding (640 m window).",
          f"Runs averaged per modality: {nruns}.", ""]

    # spread over seeds, if there is more than one run
    if max(nruns.values()) > 1:
        S = A.assign(val=[f"{a:.0f}–{b:.0f}%" for a, b in zip(A.nrmse_min, A.nrmse_max)]) \
             .pivot(index="site", columns="arm", values="val")[ARMS].reindex(order)
        S.index.name = "Held-out site"
        md += ["## NRMSE range over seeds (min–max)", "", table(S), ""]
    (out / "tables.md").write_text("\n".join(md))

    # --- figure: NRMSE per held-out site
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x, w = np.arange(len(order)), 0.2
    for i, arm in enumerate(ARMS):
        v = A[A.arm == arm].set_index("site").reindex(order)
        xs = x + (i - (len(ARMS) - 1) / 2) * w
        err = np.vstack([v.nrmse - v.nrmse_min, v.nrmse_max - v.nrmse])
        ax.bar(xs, v.nrmse, w * 0.88, color=COLORS[arm], label=arm, zorder=2)
        if (err > 0).any():
            ax.errorbar(xs, v.nrmse, yerr=err, fmt="none", ecolor="#191919", elinewidth=0.8, capsize=2, zorder=3)
    ax.axvline(len(SITES) - 0.5, color="#cccccc", lw=0.8, ls="--")
    ax.set_xticks(x, order, fontsize=9)
    ax.set_ylabel("NRMSE (%)")
    ax.set_title("Daily GPP, leave-one-site-out (XGB, 640 m): NRMSE per held-out site, lower is better",
                 fontsize=10, loc="left")
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.09))
    note = "NRMSE = RMSE / mean observed GPP of the held-out site."
    if max(nruns.values()) > 1:
        note += " Bars: mean over seeds; whiskers: min–max."
    fig.text(0.01, 0.0, note, fontsize=7, color="#666666")
    fig.tight_layout()
    fig.savefig(out / "fig_nrmse_per_site.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("\n".join(md))
    print(f"-> {out}/ (tables.md, table_per_site.csv, fig_nrmse_per_site.png)")


if __name__ == "__main__":
    main()
