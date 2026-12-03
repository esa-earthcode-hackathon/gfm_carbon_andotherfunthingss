#!/usr/bin/env python
"""GPP from frozen TerraMind (S2+S1) embeddings: RF, XGBoost and CNN, several combinations.

Spatial window : 10 x 10 embedding cells (5 cells = 800 m on each side of the tower) = 1.6 x 1.6 km.
                 CNN gets the 10 x 10 x 192 window; RF / XGBoost get its mean (192 values) -> PCA.
Target         : hourly GPP, or daily mean GPP (daytime hours).
Pairing        : flux day <-> nearest embedding date within +-max_gap days.
Inputs         : met  = SW_IN, SW_IN_POT, TA, VPD, (hour), day of year
                 emb  = TerraMind embedding of the 10 x 10 window
                 modis= EVI, NIRv, NDWI_SWIR2, LST_Day (from the flux file)
Validation     : leave-one-site-out, same rows and folds for every model of a setting.

Output: outputs/experiments_<time>/summary.csv, per_site.csv, predictions_<setting>.csv, scatter_<setting>.png

Usage:
  python scripts/run_experiments.py
  python scripts/run_experiments.py --scales daily --gaps 2 5 --pca 8 16
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MET_HOURLY = ["SW_IN", "SW_IN_POT", "TA", "VPD", "hour_sin", "hour_cos", "doy_sin", "doy_cos"]
MET_DAILY = ["SW_IN", "SW_IN_POT", "TA", "VPD", "doy_sin", "doy_cos"]
MODIS = ["EVI", "NIRv", "NDWI_SWIR2", "LST_Day"]
SITES = ["SE-Htm", "SE-Nor", "SE-Ros", "SE-Svb"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ============================================================================ data

def load_flux(path):
    df = pd.read_csv(os.path.expanduser(path), parse_dates=["time"])
    df["day"] = df["time"].dt.normalize()
    return df


def load_archive(path, half):
    """All embeddings, cropped to the window around the tower: (N, 192, 2*half, 2*half)."""
    embs, rows = [], []
    for site in SITES:
        for f in sorted((Path(os.path.expanduser(path)) / site).glob("[0-9]" * 4 + ".npz")):
            z = np.load(f)
            if len(z["dates"]) == 0:
                continue
            e = z["emb"].astype("float32")
            c = e.shape[-1] // 2                        # tower between cells c-1 and c
            embs.append(e[:, :, c - half:c + half, c - half:c + half])
            rows += [{"site": site, "emb_date": pd.Timestamp(str(d))} for d in z["dates"]]
    if not embs:
        raise SystemExit(f"No embeddings in {path}")
    table = pd.DataFrame(rows)
    table["emb_idx"] = np.arange(len(table))
    log("embeddings per site: " + ", ".join(f"{s} {n}" for s, n in table.site.value_counts().sort_index().items()))
    return np.concatenate(embs), table


def pair_days(flux, table, max_gap):
    """Every flux day -> nearest embedding (before or after) within max_gap days."""
    out = []
    for site, g in flux.groupby("site"):
        t = table[table.site == site].sort_values("emb_date")
        if t.empty:
            continue
        days, ed = np.sort(g.day.unique()), t.emb_date.values
        pos = np.searchsorted(ed, days)
        b, a = np.clip(pos - 1, 0, len(ed) - 1), np.clip(pos, 0, len(ed) - 1)
        gb = (days - ed[b]) / np.timedelta64(1, "D")
        ga = (ed[a] - days) / np.timedelta64(1, "D")
        gb, ga = np.where(gb < 0, np.inf, gb), np.where(ga < 0, np.inf, ga)
        use_a = ga < gb
        m = pd.DataFrame({"day": days, "emb_idx": t.emb_idx.values[np.where(use_a, a, b)],
                          "gap": np.where(use_a, ga, gb)})
        out.append(g.merge(m[m.gap <= max_gap], on="day"))
    return pd.concat(out, ignore_index=True)


def make_table(paired, scale, min_hours=6):
    """Hourly rows, or daily means of the daytime hours (days with >= min_hours hours)."""
    df = paired.copy()
    if scale == "daily":
        agg = {c: "mean" for c in ["GPP", "SW_IN", "SW_IN_POT", "TA", "VPD"] + MODIS}
        agg.update({"doy": "first", "emb_idx": "first", "gap": "first", "hour": "size"})
        df = df.groupby(["site", "day"]).agg(agg).rename(columns={"hour": "n_hours"}).reset_index()
        df = df[df.n_hours >= min_hours].reset_index(drop=True)
        feats = MET_DAILY
    else:
        df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * df.hour / 24), np.cos(2 * np.pi * df.hour / 24)
        feats = MET_HOURLY
    df["doy_sin"], df["doy_cos"] = np.sin(2 * np.pi * df.doy / 365.25), np.cos(2 * np.pi * df.doy / 365.25)
    return df, feats


# ============================================================================ tree models

def emb_pca_features(emb_win, df, tr_idx, k, seed):
    """Window mean (192) -> standardise -> PCA(k), fitted on training embeddings only."""
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    pooled = emb_win.mean(axis=(2, 3))                                   # (N, 192)
    train_emb = np.unique(df.emb_idx.values[tr_idx])
    sc = StandardScaler().fit(pooled[train_emb])
    pca = PCA(n_components=min(k, len(train_emb) - 1), random_state=seed).fit(sc.transform(pooled[train_emb]))
    z = pca.transform(sc.transform(pooled[df.emb_idx.values]))
    return pd.DataFrame(z, columns=[f"emb_pc{i+1}" for i in range(z.shape[1])], index=df.index)


def make_tree(kind, seed):
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=400, min_samples_leaf=5, max_features=0.5,
                                     n_jobs=-1, random_state=seed)
    try:
        from xgboost import XGBRegressor
        return XGBRegressor(n_estimators=500, max_depth=4, learning_rate=0.03, subsample=0.8,
                            colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0,
                            n_jobs=-1, random_state=seed)
    except ImportError:                                                  # same idea, scikit-learn
        from sklearn.ensemble import HistGradientBoostingRegressor
        warnings.warn("xgboost not installed, using HistGradientBoostingRegressor")
        return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.03, max_iter=500, random_state=seed)


# ============================================================================ CNN

def cnn_predict(emb_win, df, feats, tr_idx, te_idx, args, tag, run_dir):
    import torch
    import torch.nn as nn

    set_seed(args.seed)
    tr = df.iloc[tr_idx]
    rng = np.random.default_rng(args.seed)                    # early stopping: 15 % of training days
    days = tr.day.unique()
    val_mask = tr.day.isin(set(rng.choice(days, max(1, int(len(days) * 0.15)), replace=False))).values
    fit, val, te = tr[~val_mask], tr[val_mask], df.iloc[te_idx]

    mu, sd = fit[feats].mean(), fit[feats].std().replace(0, 1)
    y_mu, y_sd = fit.GPP.mean(), fit.GPP.std()
    used = np.unique(fit.emb_idx)
    e_mu = emb_win[used].mean(axis=(0, 2, 3), keepdims=True)
    e_sd = emb_win[used].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    E = torch.from_numpy(((emb_win - e_mu) / e_sd).astype("float32"))

    def T(p):
        return (torch.from_numpy(p.emb_idx.values.astype("int64")),
                torch.from_numpy(((p[feats] - mu) / sd).values.astype("float32")),
                torch.from_numpy(((p.GPP - y_mu) / y_sd).values.astype("float32")))

    class Net(nn.Module):
        def __init__(self, ch, n_met, w, p):
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Conv2d(ch, w, 1), nn.BatchNorm2d(w), nn.GELU(), nn.Dropout2d(p),
                nn.Conv2d(w, w, 3, padding=1), nn.BatchNorm2d(w), nn.GELU(),
                nn.Conv2d(w, w // 2, 3, padding=1), nn.BatchNorm2d(w // 2), nn.GELU())
            self.met = nn.Sequential(nn.Linear(n_met, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
            self.head = nn.Sequential(nn.Linear(w + 32, 32), nn.GELU(), nn.Dropout(p), nn.Linear(32, 1))

        def forward(self, e, m):
            f = self.cnn(e)
            c = f.shape[-1] // 2
            win = f.mean(dim=(2, 3))                                   # whole 1.6 km window
            ctr = f[:, :, c - 1:c + 1, c - 1:c + 1].mean(dim=(2, 3))  # 2 x 2 cells at the tower
            return self.head(torch.cat([win, ctr, self.met(m)], 1)).squeeze(1)

    fit_t, val_t, te_t = T(fit), T(val), T(te)
    model = Net(E.shape[1], len(feats), args.cnn_width, args.cnn_dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=args.cnn_lr, weight_decay=1e-3)
    loss_fn = nn.HuberLoss()
    batch = 64 if len(fit) < 2000 else 256

    def pred(t):
        model.eval()
        with torch.no_grad():
            return model(E[t[0]], t[1]).numpy()

    best, state, wait, gen = np.inf, None, 0, torch.Generator().manual_seed(args.seed)
    for ep in range(args.cnn_epochs):
        model.train()
        perm = torch.randperm(len(fit_t[0]), generator=gen)
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            opt.zero_grad()
            loss_fn(model(E[fit_t[0][b]], fit_t[1][b]), fit_t[2][b]).backward()
            opt.step()
        v = float(loss_fn(torch.from_numpy(pred(val_t)), val_t[2]))
        if v < best - 1e-4:
            best, wait, state = v, 0, {k: x.clone() for k, x in model.state_dict().items()}
        else:
            wait += 1
            if wait >= args.cnn_patience:
                break
    model.load_state_dict(state)
    torch.save({"state_dict": state, "feats": feats, "mu": mu.to_dict(), "sd": sd.to_dict(),
                "y_mu": y_mu, "y_sd": y_sd}, run_dir / f"cnn_{tag}.pt")
    return pred(te_t) * y_sd + y_mu


# ============================================================================ evaluation

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss = np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "rmse": np.sqrt(np.mean((y - p) ** 2)), "mae": np.mean(np.abs(y - p)),
            "bias": np.mean(p - y), "r2": 1 - np.sum((y - p) ** 2) / ss if ss > 0 else np.nan}


def scatter(pred, arms, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(arms)
    cols = min(n, 4)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 3.5 * rows), squeeze=False)
    lim = [min(0, pred[["GPP"] + arms].min().min()), pred[["GPP"] + arms].max().max() * 1.05]
    for ax, a in zip(axes.ravel(), arms):
        m = metrics(pred.GPP, pred[a])
        for s, g in pred.groupby("site"):
            ax.scatter(g.GPP, g[a], s=5, alpha=0.5, label=s)
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlim=lim, ylim=lim, title=f"{a}\nRMSE {m['rmse']:.2f} | R² {m['r2']:.2f}",
               xlabel="observed GPP", ylabel="predicted")
        ax.title.set_fontsize(9)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=7, markerscale=2)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ============================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flux", default="data/Flux/se_forest_hourly.csv")
    ap.add_argument("--archive", default="~/data/emb_archive_pairs")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--half", type=int, default=5, help="cells on each side of the tower (5 -> 10x10 = 1.6 km)")
    ap.add_argument("--scales", nargs="+", default=["daily", "hourly"])
    ap.add_argument("--gaps", nargs="+", type=int, default=[2, 5])
    ap.add_argument("--pca", nargs="+", type=int, default=[8], help="PCA components of the embedding for RF/XGB")
    ap.add_argument("--no-cnn", action="store_true")
    ap.add_argument("--cnn-epochs", type=int, default=80)
    ap.add_argument("--cnn-patience", type=int, default=12)
    ap.add_argument("--cnn-width", type=int, default=32)
    ap.add_argument("--cnn-dropout", type=float, default=0.3)
    ap.add_argument("--cnn-lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    torch.set_num_threads(os.cpu_count())
    run_dir = Path(args.out) / f"experiments_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    flux = load_flux(args.flux)
    emb_win, table = load_archive(args.archive, args.half)
    log(f"embedding window {emb_win.shape[2]}x{emb_win.shape[3]} cells "
        f"= {emb_win.shape[2] * 0.16:.2f} km, {emb_win.shape[1]} values per cell")

    summary, per_site = [], []
    for gap in args.gaps:
        paired = pair_days(flux, table, gap)
        for scale in args.scales:
            df, met = make_table(paired, scale)
            setting = f"{scale}_gap{gap}"
            log(f"== {setting}: {len(df)} rows | " +
                ", ".join(f"{s} {n}" for s, n in df.site.value_counts().sort_index().items()))
            pred = df[["site", "day", "GPP"]].copy()
            arms = {}
            for site in sorted(df.site.unique()):
                te = np.where(df.site == site)[0]
                tr = np.where(df.site != site)[0]
                for kind in ["rf", "xgb"]:
                    for name, cols in [(f"{kind}_met", met), (f"{kind}_met_modis", met + MODIS)]:
                        m = make_tree(kind, args.seed).fit(df.iloc[tr][cols], df.iloc[tr].GPP)
                        arms.setdefault(name, np.full(len(df), np.nan))[te] = m.predict(df.iloc[te][cols])
                    for k in args.pca:
                        pcs = emb_pca_features(emb_win, df, tr, k, args.seed)
                        X = pd.concat([df[met], pcs], axis=1)
                        name = f"{kind}_met_emb{k}"
                        m = make_tree(kind, args.seed).fit(X.iloc[tr], df.iloc[tr].GPP)
                        arms.setdefault(name, np.full(len(df), np.nan))[te] = m.predict(X.iloc[te])
                if not args.no_cnn:
                    arms.setdefault("cnn_met_emb", np.full(len(df), np.nan))[te] = cnn_predict(
                        emb_win, df, met, tr, te, args, f"{setting}_{site}", run_dir)
                log(f"   fold {site} done")

            for a, p in arms.items():
                pred[a] = p
                summary.append({"setting": setting, "model": a, **metrics(df.GPP, p)})
                for s, g in pred.groupby("site"):
                    per_site.append({"setting": setting, "model": a, "site": s, **metrics(g.GPP, g[a])})
            pred.to_csv(run_dir / f"predictions_{setting}.csv", index=False)
            scatter(pred, list(arms), run_dir / f"scatter_{setting}.png",
                    f"{setting}: leave-one-site-out, {emb_win.shape[2] * 0.16:.1f} km window")

    S = pd.DataFrame(summary)
    P = pd.DataFrame(per_site)
    S.to_csv(run_dir / "summary.csv", index=False)
    P.to_csv(run_dir / "per_site.csv", index=False)

    pd.set_option("display.width", 160)
    for setting, g in S.groupby("setting", sort=False):
        mean_site_r2 = P[P.setting == setting].groupby("model").r2.mean()
        g = g.assign(mean_site_r2=g.model.map(mean_site_r2)).sort_values("rmse")
        print(f"\n=== {setting} (n={int(g.n.iloc[0])}), sorted by RMSE ===")
        print(g[["model", "rmse", "mae", "bias", "r2", "mean_site_r2"]].round(3).to_string(index=False))
    log(f"outputs in {run_dir}")


if __name__ == "__main__":
    main()