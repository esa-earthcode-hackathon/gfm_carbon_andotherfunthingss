#!/usr/bin/env python
"""Does fine-tuning on biomass change what the embeddings encode? Three checks, frozen vs fine-tuned.

1. Site identity : how much of the embedding variation is between sites vs over time within a site
                   (ratio > 1 = embeddings mostly say "which site", not "what changed")
2. Bias per site : per held-out site, RMSE and bias of the best embedding model, frozen vs fine-tuned
3. Alignment     : biomass target (14 x 14 cells) next to the S2 RGB chip, to confirm both line up

Usage:
  python scripts/diagnose_finetune.py --frozen-run outputs/experiments_20261203_143041 \
                                      --ft-run outputs/experiments_20261203_151006
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root -> gpp package
from gpp import config as C  # noqa: E402
from gpp.chips import chip_grid, open_on_grid  # noqa: E402
from gpp.config import S2_BANDS, SCL_CLEAR, SITES  # noqa: E402
from gpp.structure import target_grid  # noqa: E402
from gpp.utils import crop  # noqa: E402


def load(archive, half):
    """Window mean (192) per embedding, with its site."""
    X, site = [], []
    for s in SITES:
        for f in sorted((Path(os.path.expanduser(archive)) / s).glob("[0-9]" * 4 + ".npz")):
            e = np.load(f)["emb"].astype("float32")
            if len(e) == 0:
                continue
            X.append(crop(e, half).mean(axis=(2, 3)))
            site += [s] * len(e)
    return np.concatenate(X), np.array(site)


def site_ratio(X, site):
    """Between-site variance / within-site variance, after standardising each feature."""
    Z = (X - X.mean(0)) / (X.std(0) + 1e-6)
    mu = np.stack([Z[site == s].mean(0) for s in np.unique(site)])
    between = mu.var(0).mean()
    within = np.mean([Z[site == s].var(0).mean() for s in np.unique(site)])
    return between / (within + 1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frozen", default=C.path("embeddings") / "emb_archive_pairs")
    ap.add_argument("--ft", default=C.path("embeddings") / "emb_archive_pairs_ft")
    ap.add_argument("--frozen-run", required=True, help="outputs/experiments_... of the frozen run")
    ap.add_argument("--ft-run", required=True, help="outputs/experiments_... of the fine-tuned run")
    ap.add_argument("--chm", default=C.path("structure"))
    args = ap.parse_args()
    pd.set_option("display.width", 160)

    # 1. site identity
    print("=== 1. Site identity: between-site / within-site variance of the embedding ===")
    rows = []
    for name, arch in [("frozen", args.frozen), ("fine-tuned", args.ft)]:
        for half, label in [(2, "640 m"), (3, "960 m"), (5, "1.6 km")]:
            X, site = load(arch, half)
            rows.append({"embedding": name, "window": label, "between/within": round(site_ratio(X, site), 2)})
    print(pd.DataFrame(rows).pivot(index="window", columns="embedding", values="between/within").to_string())
    print("-> higher after fine-tuning = embeddings became more site-specific\n")

    # 2. per-site bias of the embedding models
    print("=== 2. New-site test (loso), per held-out site: RMSE / bias ===")
    keep = ["xgb_met_raw_c6", "xgb_met_raw_c4", "rf_met_raw_c4", "cnn_met_raw_c10", "rf_met"]
    out = []
    for name, run in [("frozen", args.frozen_run), ("fine-tuned", args.ft_run)]:
        P = pd.read_csv(Path(run) / "per_site.csv")
        P = P[P.setting.str.startswith("loso_daily") & P.model.isin(keep)]
        P["value"] = P.rmse.round(2).astype(str) + " / " + P.bias.round(2).map("{:+.2f}".format)
        out.append(P.assign(run=name)[["run", "model", "site", "value"]])
    T = pd.concat(out).pivot_table(index=["model", "site"], columns="run", values="value", aggfunc="first")
    print(T.to_string())
    print("-> a site whose bias flips sign or grows after fine-tuning is where site identity misleads the model\n")

    # 3. alignment figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sites = [s for s in SITES if sorted((Path(os.path.expanduser(args.frozen)) / s / "raw").glob("s2_*.nc"))]
    fig, axes = plt.subplots(2, len(sites), figsize=(3.5 * len(sites), 7), squeeze=False)
    for j, s in enumerate(sites):
        g = chip_grid(*SITES[s])
        raw = Path(os.path.expanduser(args.frozen)) / s / "raw"
        nc = sorted(raw.glob("s2_*.nc"))[0]
        days, arr = open_on_grid(nc, g, S2_BANDS + ["SCL"])
        clear = np.isin(arr[:, -1], SCL_CLEAR).mean(axis=(1, 2))
        k = int(clear.argmax())
        rgb = np.clip(np.nan_to_num(arr[k, [3, 2, 1]]).transpose(1, 2, 0) / 1500, 0, 1)
        y = target_grid(Path(os.path.expanduser(args.chm)) / C.get("finetune.target.pattern").format(site=s), g)
        axes[0, j].imshow(rgb); axes[0, j].set_title(f"{s} S2 RGB {days[k].date()}", fontsize=9)
        im = axes[1, j].imshow(y, cmap="viridis"); axes[1, j].set_title("BA×height, 160 m cells", fontsize=9)
        fig.colorbar(im, ax=axes[1, j], fraction=0.046)
        for a in axes[:, j]:
            a.set_xticks([]); a.set_yticks([])
    fig.suptitle("Target alignment check: forest patterns in RGB should match high BA×height cells")
    fig.tight_layout()
    path = Path(args.ft_run) / "alignment_check.png"
    fig.savefig(path, dpi=120)
    print(f"=== 3. Alignment figure -> {path}")


if __name__ == "__main__":
    main()
