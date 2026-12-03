#!/usr/bin/env python
"""Final leave-one-site-out results for daily GPP (XGB, 640 m window): modality and fine-tuning comparison.

All arms are XGBoost with the same weather predictors (SW_IN, SW_IN_POT, TA, VPD, day of year):
  No embedding                        weather only (model xgb_met)
  Sentinel-2 / Sentinel-1 / both      weather + frozen TerraMind embedding, 640 m (model xgb_met_raw_c4)
  Fine-tuned (optional)               weather + embedding from TerraMind fine-tuned on biomass

Metric: NRMSE = RMSE / mean observed GPP of the held-out site (pooled: of all test days), in %.
Arms can take several run folders (one per seed); values are the mean over runs.
Whiskers (--whisker days, default): 25th-75th percentile of the daily absolute error / mean observed GPP
of the held-out site, i.e. the error on a typical day. --whisker seeds: min-max NRMSE over runs.
Figures carry a title and legend; the caption text is in tables.md.

Output (--out):
  tables.md                               all tables and figure captions
  modality_per_site.csv, finetune_per_site.csv
  modality_daily_errors.csv, finetune_daily_errors.csv
  fig_modality_nrmse.png / .pdf           no embedding vs S2 vs S1 vs S2+S1
  fig_finetune_nrmse.png / .pdf           no embedding vs frozen vs fine-tuned (if --ft is given)

Usage:
  python scripts/modality_report.py \
      --s2   outputs/experiments_20261203_153727 outputs/seeds_s2only/experiments_* \
      --s1   outputs/experiments_20261203_154345 outputs/seeds_s1only/experiments_* \
      --s2s1 outputs/experiments_20261203_143041 outputs/seeds_pairs/experiments_* \
      --ft-frozen outputs/experiments_20261203_143041 outputs/seeds_pairs/experiments_* \
      --ft       outputs/experiments_20261203_151006 outputs/seeds_pairs_ft/experiments_* \
      --ft-light outputs/experiments_20261203_153135 outputs/seeds_pairs_ft_light_exNor/experiments_*
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root -> gpp package
from gpp import config as C  # noqa: E402
from gpp.config import SITE_NAMES as SITES  # noqa: E402

POOLED = "All sites"
ORDER = SITES + [POOLED]
MODEL, BASE = f"xgb_met_raw_c{2 * C.get('report.window')}", "xgb_met"   # window from config.yaml

INK, INK2, GRID = "#191919", "#5c5c5c", "#e6e6e6"
GREY = "#a3a3a3"                                                    # no-embedding baseline
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"                # categorical slots 1-3
VIOLET, VIOLET_LIGHT = "#6a4ce2", "#b3a5f0"                         # fine-tuned arms

plt.rcParams.update({
    "font.size": 12, "axes.labelsize": 13, "xtick.labelsize": 13, "ytick.labelsize": 11,
    "legend.fontsize": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK2, "savefig.facecolor": "white",
})


def table(df, index=True):
    try:
        return df.to_markdown(index=index)
    except ImportError:                                  # tabulate not installed
        return df.to_string(index=index)


def scores(run, setting, model):
    """RMSE and NRMSE per held-out site + pooled, and the normalised daily absolute errors, for one run."""
    p = pd.read_csv(Path(run) / f"predictions_{setting}.csv").dropna(subset=[model])
    rows, daily = [], []
    for site, g in list(p.groupby("site")) + [(POOLED, p)]:
        rmse = float(np.sqrt(np.mean((g.GPP - g[model]) ** 2)))
        rows.append({"site": site, "n": len(g), "rmse": rmse, "nrmse": 100 * rmse / g.GPP.mean()})
        daily.append(pd.DataFrame({"site": site,
                                   "day_id": g.site + "_" + g.year.astype(str) + "_" + g.day.astype(str),
                                   "abs_err_pct": 100 * (g.GPP - g[model]).abs() / g.GPP.mean()}))
    return pd.DataFrame(rows), pd.concat(daily)


def compare(arms, setting):
    """arms: {label: [(run, model), ...]} -> per-site/pooled table and daily errors."""
    parts, daily = [], []
    for arm, jobs in arms.items():
        for run, model in jobs:
            sc, de = scores(run, setting, model)
            parts.append(sc.assign(arm=arm, run=run))
            daily.append(de.assign(arm=arm, run=run))
    D = pd.concat(parts)
    E = pd.concat(daily).groupby(["site", "arm", "day_id"]).abs_err_pct.mean().reset_index()
    Q = E.groupby(["site", "arm"]).abs_err_pct.quantile([0.25, 0.5, 0.75]).unstack()
    Q.columns = ["p25", "p50", "p75"]
    A = D.groupby(["site", "arm"]).agg(n=("n", "first"), runs=("run", "nunique"),
                                       rmse=("rmse", "mean"), nrmse=("nrmse", "mean"),
                                       nrmse_min=("nrmse", "min"), nrmse_max=("nrmse", "max")).reset_index()
    return A.merge(Q.reset_index(), on=["site", "arm"]), E


def tables_md(A, labels, title, notes):
    nruns = A.groupby("arm").runs.max()
    cell = A.assign(val=[f"{r:.2f} / {n:.0f}%" for r, n in zip(A.rmse, A.nrmse)])
    T = cell.pivot(index="site", columns="arm", values="val")[labels].reindex(ORDER)
    T.insert(0, "Test days", A[A.arm == labels[-1]].set_index("site").n.reindex(ORDER).astype(int))
    T.index.name = "Held-out site"
    Dq = A.assign(val=[f"{a:.0f}% ({b:.0f}–{c:.0f}%)" for a, b, c in zip(A.p50, A.p25, A.p75)]) \
          .pivot(index="site", columns="arm", values="val")[labels].reindex(ORDER)
    Dq.index.name = "Held-out site"
    md = [f"## {title}: RMSE / NRMSE", "", table(T), "",
          "### Daily absolute error / mean GPP of the held-out site: median (25th–75th percentile)", "",
          table(Dq), ""]
    if nruns.max() > 1:
        S = A.assign(val=[f"{a:.0f}–{b:.0f}%" for a, b in zip(A.nrmse_min, A.nrmse_max)]) \
             .pivot(index="site", columns="arm", values="val")[labels].reindex(ORDER)
        S.index.name = "Held-out site"
        md += ["### NRMSE range over seeds (min–max)", "", table(S), ""]
    md += notes + [f"Runs averaged per arm: {nruns.to_dict()}.", ""]
    return md


def caption(A, whisker):
    multi = A.runs.max() > 1
    txt = "Bars: NRMSE = RMSE / mean observed GPP of the held-out site" + (", mean over seeds." if multi else ".")
    txt += (" Whiskers: 25th–75th percentile of the daily absolute error, same normalisation."
            if whisker == "days" else " Whiskers: min–max over seeds.")
    return txt


def figure(A, labels, colors, title, path, whisker):
    """Grouped bars per held-out site + pooled, with the title on top and the legend below."""
    fig, ax = plt.subplots(figsize=(12, 5.6))
    n = len(labels)
    x = np.arange(len(ORDER)) * (n + 1.4) * 0.22           # group spacing scales with bar count
    w = 0.22

    # pooled group on a light band, separated from the per-site groups
    ax.axvspan(x[-1] - (n / 2 + 0.35) * w, x[-1] + (n / 2 + 0.35) * w, color="#f3f3f3", zorder=0)

    top = 0
    for i, arm in enumerate(labels):
        v = A[A.arm == arm].set_index("site").reindex(ORDER)
        xs = x + (i - (n - 1) / 2) * w
        ax.bar(xs, v.nrmse, w * 0.86, color=colors[arm], label=arm, zorder=2)
        lo, hi = (v.p25, v.p75) if whisker == "days" else (v.nrmse_min, v.nrmse_max)
        ax.vlines(xs, lo, hi, color=INK, lw=1.0, alpha=0.55, zorder=3)
        for y in (lo, hi):
            ax.hlines(y, xs - w * 0.14, xs + w * 0.14, color=INK, lw=1.0, alpha=0.55, zorder=3)
        top = max(top, np.nanmax(np.maximum(v.nrmse.values, hi.values)))

    ax.set_xticks(x, ORDER)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_xlim(x[0] - (n / 2 + 0.6) * w, x[-1] + (n / 2 + 0.6) * w)
    ax.set_ylim(0, np.ceil((top + 2) / 10) * 10)
    ax.set_ylabel("NRMSE (%)")
    ax.yaxis.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(ncol=n if n <= 3 else 2, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.09),
              handlelength=1.2, handleheight=1.0, columnspacing=2.0)
    ax.set_title(title, fontsize=15, fontweight="bold", color=INK, loc="left", pad=14)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2", nargs="+", required=True, help="run folder(s) with Sentinel-2-only embeddings")
    ap.add_argument("--s1", nargs="+", required=True, help="run folder(s) with Sentinel-1-only embeddings")
    ap.add_argument("--s2s1", nargs="+", required=True, help="run folder(s) with S2+S1 embeddings")
    ap.add_argument("--ft-frozen", nargs="+", help="frozen S2+S1 run(s) with the same seed(s) as the fine-tuned runs")
    ap.add_argument("--ft", nargs="+", help="run folder(s) with embeddings from the fine-tuned encoder")
    ap.add_argument("--ft-label", default="Fine-tuned TerraMind embeddings (S2+S1)")
    ap.add_argument("--ft2", nargs="+", help="run folder(s) of a second fine-tuned encoder")
    ap.add_argument("--ft2-label", default="Fine-tuned TerraMind embeddings, second target")
    ap.add_argument("--ft-light", nargs="+", help="run folder(s) from the light fine-tune (SE-Nor excluded)")
    ap.add_argument("--setting", default=C.report_setting())
    ap.add_argument("--whisker", choices=["days", "seeds"], default="days")
    ap.add_argument("--out", default=C.path("report"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv, scale = args.setting.split("_")[:2]
    cv_name = {"loso": "leave-one-site-out", "loyo": "leave-one-year-out"}.get(cv, cv)
    held = "site" if cv == "loso" else "year"
    win = f"{2 * C.get('report.window') * 160} m"
    base_note = (f"No embedding: XGB on {scale} weather (SW_IN, SW_IN_POT, TA, VPD) and day of year. "
                 f"Embedding arms: the same predictors plus a TerraMind embedding ({win} window). "
                 f"Cross-validation: {cv_name}. NRMSE = RMSE / mean observed GPP "
                 f"of the held-out {held}.")
    md = []

    # --- 1. modality comparison
    L = ["No embedding", "Sentinel-2 derived embeddings", "Sentinel-1 derived embeddings",
         "Sentinel-2 + Sentinel-1 derived embeddings"]
    runs = dict(zip(L[1:], [args.s2, args.s1, args.s2s1]))
    arms = {L[0]: [(d, BASE) for d in args.s2s1]}   # baseline is identical in every run of the same seed
    arms.update({k: [(d, MODEL) for d in v] for k, v in runs.items()})
    A, E = compare(arms, args.setting)
    global ORDER                                           # only the sites present in the runs
    ORDER = [x for x in SITES if x in set(A.site)] + [POOLED]
    A.round(3).to_csv(out / "modality_per_site.csv", index=False)
    E.round(2).to_csv(out / "modality_daily_errors.csv", index=False)
    md += tables_md(A, L, f"Modality, {scale} GPP, {cv_name}, XGB {win}", [base_note])
    md += [f"**Figure caption (fig_modality_nrmse):** {caption(A, args.whisker)}", ""]
    figure(A, L, dict(zip(L, [GREY, BLUE, ORANGE, AQUA])),
           f"{cv_name.capitalize()} {scale} GPP error by input modality (XGBoost, {win})",
           out / "fig_modality_nrmse", args.whisker)

    # --- 2. frozen vs fine-tuned (S2+S1 encoder)
    if args.ft:
        frozen = args.ft_frozen or args.s2s1
        F = ["No embedding", "TerraMind embeddings (S2+S1)", args.ft_label]
        arms = {F[0]: [(d, BASE) for d in frozen], F[1]: [(d, MODEL) for d in frozen],
                F[2]: [(d, MODEL) for d in args.ft]}
        if args.ft2:
            F.append(args.ft2_label)
            arms[F[-1]] = [(d, MODEL) for d in args.ft2]
        if args.ft_light:
            F.append("Fine-tuned TerraMind (1 block, light)")
            arms[F[-1]] = [(d, MODEL) for d in args.ft_light]
        A, E = compare(arms, args.setting)
        A.round(3).to_csv(out / "finetune_per_site.csv", index=False)
        E.round(2).to_csv(out / "finetune_daily_errors.csv", index=False)
        note = ("Embeddings from Sentinel-2 + Sentinel-1. Fine-tuned on above-ground biomass (Mg/ha, mean per 160 m cell): "
                "last 2 of 12 encoder blocks + final norm, 15 epochs; the fine-tuning saw the biomass maps "
                "of all four sites.")
        if args.ft_light:
            note += " Light fine-tune: last block only, 5 epochs, SE-Nor excluded."
        md += tables_md(A, F, f"Frozen vs fine-tuned TerraMind, {scale} GPP, {cv_name}, XGB {win}",
                        [base_note, note])
        md += [f"**Figure caption (fig_finetune_nrmse):** {caption(A, args.whisker)} {note}", ""]
        # frozen keeps the S2+S1 colour of the modality figure; fine-tuned arms get their own hue
        figure(A, F, dict(zip(F, [GREY, AQUA, VIOLET, VIOLET_LIGHT])),
               f"{cv_name.capitalize()} {scale} GPP error: frozen vs. fine-tuned TerraMind (XGBoost, {win})",
               out / "fig_finetune_nrmse", args.whisker)

    (out / "tables.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"-> {out}/")


if __name__ == "__main__":
    main()
