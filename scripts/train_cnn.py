"""Hourly flux-tower GPP from frozen TerraMind (S2+S1) embeddings + hourly meteorology.
Leave-one-site-out CNN, with two Random Forest baselines on the same rows and folds."""
import os, json, time, random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor

# ============================== SETTINGS ==============================
CFG = dict(
    flux="data/Flux/se_forest_hourly.csv",   # hourly flux table (all 4 sites)
    archive="~/data/emb_archive_pairs",            # <site>/<year>.npz from build_embedding_archive.py
    out="outputs",
    sites=["SE-Htm", "SE-Nor", "SE-Ros", "SE-Svb"],
    pairing="nearest",   # nearest embedding before or after the flux day ("latest" = only before)
    max_gap=2,          # max days between flux day and embedding date; further rows are dropped
    epochs=30, patience=6, batch=512, lr=1e-3, weight_decay=1e-4,
    width=64,            # CNN channels
    dropout=0.2,
    seed=42,
    threads=os.cpu_count(),
)
MET = ["SW_IN", "SW_IN_POT", "TA", "VPD"]        # hourly drivers: light, clear-sky light, temperature, VPD
TIME = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]   # daily and seasonal cycle
MODIS = ["EVI", "NIRv", "NDWI_SWIR2", "LST_Day"]  # MODIS products in the flux file, baseline only
# =======================================================================


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# ------------------------------ data ------------------------------

def load_flux(path):
    df = pd.read_csv(os.path.expanduser(path), parse_dates=["time"])
    df["day"] = df["time"].dt.normalize()
    # time features: hour and day of year as sin/cos so 23h~0h and Dec~Jan are close
    df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*df.hour/24), np.cos(2*np.pi*df.hour/24)
    df["doy_sin"], df["doy_cos"] = np.sin(2*np.pi*df.doy/365.25), np.cos(2*np.pi*df.doy/365.25)
    return df


def load_archive(archive, sites):
    """All embeddings in one array (N, 192, 14, 14) + table: site, emb_date, emb_idx."""
    embs, rows = [], []
    for site in sites:
        for f in sorted((Path(os.path.expanduser(archive)) / site).glob("[0-9]" * 4 + ".npz")):
            z = np.load(f)
            for d in z["dates"]:
                rows.append({"site": site, "emb_date": pd.Timestamp(str(d)), "emb_idx": len(rows)})
            if len(z["dates"]):
                embs.append(z["emb"].astype("float32"))
        log(f"archive {site}: {sum(r['site'] == site for r in rows)} embeddings")
    if not embs:
        raise SystemExit("No embeddings found. Run build_embedding_archive.py first.")
    return np.concatenate(embs), pd.DataFrame(rows)


def pair_rows(flux, table, max_gap, pairing):
    """Give every hourly row the embedding nearest in time (within max_gap days)."""
    out = []
    for site, g in flux.groupby("site"):
        t = table[table.site == site].sort_values("emb_date")
        if t.empty:
            continue
        days, ed = np.sort(g.day.unique()), t.emb_date.values
        pos = np.searchsorted(ed, days)                         # first embedding on/after the day
        before, after = np.clip(pos - 1, 0, len(ed) - 1), np.clip(pos, 0, len(ed) - 1)
        gap_b = (days - ed[before]) / np.timedelta64(1, "D")    # days since previous embedding
        gap_a = (ed[after] - days) / np.timedelta64(1, "D")     # days until next embedding
        gap_b, gap_a = np.where(gap_b < 0, np.inf, gap_b), np.where(gap_a < 0, np.inf, gap_a)
        if pairing == "latest":
            choose, gap = before, gap_b
        else:
            use_a = gap_a < gap_b
            choose, gap = np.where(use_a, after, before), np.where(use_a, gap_a, gap_b)
        m = pd.DataFrame({"day": days, "emb_idx": t.emb_idx.values[choose],
                          "emb_date": ed[choose], "emb_gap_days": gap})
        out.append(g.merge(m[m.emb_gap_days <= max_gap], on="day"))
    return pd.concat(out, ignore_index=True)


# ------------------------------ model ------------------------------

class GPPNet(nn.Module):
    """CNN on the 14x14 embedding grid (each cell = 160 m patch, 192 values)
    + MLP on the hourly met/time features -> one GPP value."""

    def __init__(self, emb_ch, n_met, width, dropout):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(emb_ch, width, 1), nn.BatchNorm2d(width), nn.GELU(),          # 192 -> width per patch
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.GELU(),  # neighbourhood 3x3 patches
            nn.Dropout2d(dropout),
            nn.Conv2d(width, width // 2, 3, padding=1), nn.BatchNorm2d(width // 2), nn.GELU())
        self.met = nn.Sequential(nn.Linear(n_met, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())
        self.head = nn.Sequential(nn.Linear(width + 32, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, emb, met):
        f = self.cnn(emb)                                           # (b, width/2, 14, 14)
        whole = f.mean(dim=(2, 3))                                  # whole 2.24 km chip
        c = f.shape[-1] // 2
        centre = f[:, :, c-1:c+1, c-1:c+1].mean(dim=(2, 3))         # 2x2 patches = ~320 m around the tower
        return self.head(torch.cat([whole, centre, self.met(met)], 1)).squeeze(1)


def train_cnn_fold(emb_all, df, feats, tr_idx, te_idx, cfg, site, run_dir):
    set_seed(cfg["seed"])
    tr, te = df.iloc[tr_idx], df.iloc[te_idx]

    # early stopping on 10 % of training days (whole days); the held-out site is never used
    rng = np.random.default_rng(cfg["seed"])
    days = tr.day.unique()
    val_days = set(rng.choice(days, max(1, len(days) // 10), replace=False))
    is_val = tr.day.isin(val_days).values
    fit, val = tr[~is_val], tr[is_val]

    # standardise met, GPP and embedding channels with statistics from the fitting rows only
    mu, sd = fit[feats].mean(), fit[feats].std().replace(0, 1)
    y_mu, y_sd = fit.GPP.mean(), fit.GPP.std()
    used = np.unique(fit.emb_idx)
    e_mu = emb_all[used].mean(axis=(0, 2, 3), keepdims=True)
    e_sd = emb_all[used].std(axis=(0, 2, 3), keepdims=True) + 1e-6
    emb_t = torch.from_numpy(((emb_all - e_mu) / e_sd).astype("float32"))

    def tensors(p):   # (embedding index, scaled met, scaled GPP)
        return (torch.from_numpy(p.emb_idx.values.astype("int64")),
                torch.from_numpy(((p[feats] - mu) / sd).values.astype("float32")),
                torch.from_numpy(((p.GPP - y_mu) / y_sd).values.astype("float32")))

    fit_t, val_t, te_t = tensors(fit), tensors(val), tensors(te)
    model = GPPNet(emb_all.shape[1], len(feats), cfg["width"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = nn.HuberLoss(delta=1.0)   # robust to GPP outliers / negative partitioning artefacts

    def predict(t):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(emb_t[t[0][i:i+4096]], t[1][i:i+4096])
                              for i in range(0, len(t[0]), 4096)]).numpy()

    best, best_state, wait, hist = np.inf, None, 0, []
    gen = torch.Generator().manual_seed(cfg["seed"])
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        perm, tot = torch.randperm(len(fit_t[0]), generator=gen), 0.0
        for i in range(0, len(perm), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = loss_fn(model(emb_t[fit_t[0][b]], fit_t[1][b]), fit_t[2][b])
            loss.backward(); opt.step()
            tot += loss.item() * len(b)
        tr_loss = tot / len(perm)
        va_loss = float(loss_fn(torch.from_numpy(predict(val_t)), val_t[2]))
        hist.append((epoch, tr_loss, va_loss))
        if va_loss < best - 1e-4:
            best, wait = va_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        log(f"  {site} epoch {epoch:2d}  train {tr_loss:.4f}  val {va_loss:.4f}{'  *' if wait == 0 else ''}")
        if wait >= cfg["patience"]:
            break

    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "feats": feats, "mu": mu.to_dict(), "sd": sd.to_dict(),
                "y_mu": y_mu, "y_sd": y_sd, "cfg": cfg}, run_dir / f"cnn_{site}.pt")
    h = np.array(hist)
    plt.figure(figsize=(5, 3)); plt.plot(h[:, 0], h[:, 1], label="train"); plt.plot(h[:, 0], h[:, 2], label="val")
    plt.title(f"held-out {site}"); plt.xlabel("epoch"); plt.ylabel("Huber loss"); plt.legend(); plt.tight_layout()
    plt.savefig(run_dir / f"loss_{site}.png", dpi=120); plt.close()
    return predict(te_t) * y_sd + y_mu


def rf_predict(df, cols, tr_idx, te_idx, seed):
    rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed)
    rf.fit(df.iloc[tr_idx][cols], df.iloc[tr_idx].GPP)
    return rf.predict(df.iloc[te_idx][cols])


# ------------------------------ evaluation ------------------------------

def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {"n": len(y), "rmse": np.sqrt(np.mean((y - p) ** 2)), "mae": np.mean(np.abs(y - p)),
            "bias": np.mean(p - y), "r2": 1 - np.sum((y - p) ** 2) / ss_tot if ss_tot > 0 else np.nan}


def evaluate(pred, arms, run_dir):
    daily = pred.groupby(["site", "day"])[["GPP"] + arms].mean().reset_index()   # daily mean of hourly values
    overall = pd.DataFrame([{"arm": a, "scale": s, **metrics(d.GPP, d[a])}
                            for a in arms for s, d in [("hourly", pred), ("daily", daily)]])
    per_site = pd.DataFrame([{"arm": a, "site": site, "scale": s, **metrics(g.GPP, g[a])}
                             for a in arms for s, d in [("hourly", pred), ("daily", daily)]
                             for site, g in d.groupby("site")])
    overall.to_csv(run_dir / "metrics.csv", index=False)
    per_site.to_csv(run_dir / "metrics_per_site.csv", index=False)

    # scatter: predicted vs observed daily GPP, one panel per model
    fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 4))
    lim = [min(0, daily[["GPP"] + arms].min().min()), daily[["GPP"] + arms].max().max() * 1.05]
    for ax, a in zip(np.atleast_1d(axes), arms):
        m = metrics(daily.GPP, daily[a])
        for site, g in daily.groupby("site"):
            ax.scatter(g.GPP, g[a], s=6, alpha=0.5, label=site)
        ax.plot(lim, lim, "k--", lw=1)
        ax.set(xlim=lim, ylim=lim, xlabel="observed daily GPP", ylabel="predicted",
               title=f"{a}\nRMSE {m['rmse']:.2f} | R² {m['r2']:.2f}")
    np.atleast_1d(axes)[0].legend(fontsize=8, markerscale=2)
    fig.tight_layout(); fig.savefig(run_dir / "scatter.png", dpi=150); plt.close(fig)

    # time series: observed vs predicted daily GPP per held-out site
    sites = sorted(daily.site.unique())
    fig, axes = plt.subplots(len(sites), 1, figsize=(14, 2.6 * len(sites)), squeeze=False)
    for ax, site in zip(axes[:, 0], sites):
        g = daily[daily.site == site].sort_values("day")
        ax.plot(g.day, g.GPP, ".", ms=3, color="k", label="observed")
        for a in arms:
            ax.plot(g.day, g[a], ".", ms=2, alpha=0.7, label=a)
        ax.set_title(f"{site} (held out)", loc="left", fontsize=10); ax.set_ylabel("daily GPP")
    axes[0, 0].legend(ncol=len(arms) + 1, fontsize=8, markerscale=3)
    fig.tight_layout(); fig.savefig(run_dir / "timeseries.png", dpi=130); plt.close(fig)

    print("\n=== Leave-one-site-out, all sites ===")
    print(overall.round(3).to_string(index=False))
    print("\n=== R² per held-out site (daily) ===")
    print(per_site[per_site.scale == "daily"].pivot(index="site", columns="arm", values="r2").round(3).to_string())


# ------------------------------ run ------------------------------

def main(cfg=CFG):
    torch.set_num_threads(cfg["threads"])
    set_seed(cfg["seed"])
    run_dir = Path(cfg["out"]) / f"cnn_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    flux = load_flux(cfg["flux"])
    emb_all, table = load_archive(cfg["archive"], cfg["sites"])
    df = pair_rows(flux, table, cfg["max_gap"], cfg["pairing"])
    feats = MET + TIME                                   # CNN and rf_met use the same met/time inputs
    log(f"paired {len(df)} of {len(flux)} hourly rows | median gap {df.emb_gap_days.median():.0f} d")
    log("rows per site: " + ", ".join(f"{s} {n}" for s, n in df.site.value_counts().sort_index().items()))

    arms = ["cnn_embedding_met",   # CNN: TerraMind embedding grid + met/time
            "rf_met",              # RF: met/time only
            "rf_met_modis"]        # RF: met/time + MODIS EVI, NIRv, NDWI, LST
    pred = df[["site", "time", "day", "GPP", "emb_date", "emb_gap_days"]].copy()

    for site in sorted(df.site.unique()):                # leave one site out
        te_idx, tr_idx = np.where(df.site == site)[0], np.where(df.site != site)[0]
        log(f"fold: test {site} ({len(te_idx)} rows), train {len(tr_idx)} rows")
        pred.loc[pred.index[te_idx], "cnn_embedding_met"] = train_cnn_fold(
            emb_all, df, feats, tr_idx, te_idx, cfg, site, run_dir)
        pred.loc[pred.index[te_idx], "rf_met"] = rf_predict(df, feats, tr_idx, te_idx, cfg["seed"])
        pred.loc[pred.index[te_idx], "rf_met_modis"] = rf_predict(df, feats + MODIS, tr_idx, te_idx, cfg["seed"])

    pred.to_csv(run_dir / "predictions.csv", index=False)
    evaluate(pred, arms, run_dir)
    log(f"outputs in {run_dir}")


if __name__ == "__main__":
    main()