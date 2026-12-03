#!/usr/bin/env python
"""Fine-tune TerraMind (S2 + S1) on forest structure (BA x height) and re-embed the archive.

Inputs  : the S2/S1 chips already downloaded by embed_pairs.py (<archive>/<site>/raw/*.nc),
          one sample per embedded date (the dates in <archive>/<site>/<year>.npz)
Target  : BA x height raster per site (EPSG:4326) -> reprojected to the chip grid (UTM, 10 m)
          -> mean per 160 m embedding cell (14 x 14) -> log1p -> standardised
Model   : TerraMind encoder (S2L2A + S1GRD) + 1x1-conv head on the 14 x 14 token grid.
          Only the last --unfreeze transformer blocks (+ final norm) and the head are trained.
Output  : <out>/encoder_finetuned.pt          fine-tuned encoder weights
          <out>/<site>/<year>.npz             re-embedded archive (same format as embed_pairs.py)
          <out>/finetune_report.json, loss.png, structure_scatter.png

Usage:
  python scripts/finetune_terramind.py
  python scripts/finetune_terramind.py --exclude-site SE-Svb --out ~/data/emb_archive_pairs_ft_noSvb
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_pairs import (S2_BANDS, SITES, build_inputs, chip_grid,  # noqa: E402
                         grid_coords, open_on_grid)

STATS = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================================ data

def target_grid(tif, g, ncell=14, cell_px=16):
    """BA x height on the chip grid: (14, 14) mean per 160 m cell, NaN outside the raster."""
    import rioxarray  # noqa: F401
    import xarray as xr
    from rasterio.enums import Resampling

    src = rioxarray.open_rasterio(tif, masked=True).squeeze(drop=True)
    xs, ys = grid_coords(g)
    tmpl = xr.DataArray(np.zeros((len(ys), len(xs)), "float32"), dims=("y", "x"),
                        coords={"y": ys, "x": xs}).rio.write_crs(f"EPSG:{g['epsg']}")
    t = src.rio.reproject_match(tmpl, resampling=Resampling.average).values.astype("float32")
    return t.reshape(ncell, cell_px, ncell, cell_px).mean(axis=(1, 3))     # NaN if any pixel missing


def load_samples(archive, chm_dir, sites, min_clear, s1_days):
    """S2 (12,224,224), S1 dB (2,224,224) and target (14,14) for every embedded date."""
    S2, S1, Y, meta = [], [], [], []
    for site in sites:
        g = chip_grid(*SITES[site])
        tif = Path(chm_dir) / f"{site}_BAxHeight.tif"
        y = target_grid(tif, g)
        log(f"{site}: target cells valid {np.isfinite(y).mean():.0%}, "
            f"mean {np.nanmean(y):.0f}, max {np.nanmax(y):.0f}")
        for npz in sorted((Path(archive) / site).glob("[0-9]" * 4 + ".npz")):
            year = npz.stem
            dates = pd.DatetimeIndex(np.load(npz)["dates"].astype(str))
            if len(dates) == 0:
                continue
            raw = Path(archive) / site / "raw"
            s2_days, s2_arr = open_on_grid(raw / f"s2_{year}.nc", g, S2_BANDS + ["SCL"])
            s1d, s1_arr = open_on_grid(raw / f"s1_{year}.nc", g, ["VV", "VH"])
            rows, s2_ok, s1_ok = build_inputs(dates, s2_days, s2_arr, s1d, s1_arr, min_clear, s1_days)
            ok = [d for d, s in rows if s.startswith("ok")]
            S2 += s2_ok; S1 += s1_ok; Y += [y] * len(ok)
            meta += [{"site": site, "year": int(year), "date": d.strftime("%Y-%m-%d")} for d in ok]
        log(f"{site}: {sum(m['site'] == site for m in meta)} samples")
    return np.stack(S2), np.stack(S1), np.stack(Y).astype("float32"), pd.DataFrame(meta)


# ============================================================================ model

def build_encoder(model_name):
    from terratorch import BACKBONE_REGISTRY
    return BACKBONE_REGISTRY.build(model_name, pretrained=True, modalities=list(STATS))


def set_trainable(encoder, n_last):
    """Freeze everything, then unfreeze the last n_last transformer blocks and final norms."""
    block_re = re.compile(r"(?:blocks|layers?|encoder)\.(\d+)\.")         # e.g. encoder.11.attn.qkv.weight
    names = [n for n, _ in encoder.named_parameters()]
    idx = [int(m.group(1)) for n in names if (m := block_re.search(n))]
    if not idx:
        log("WARNING: no transformer blocks found by name; only the head will be trained. "
            "First parameter names: " + ", ".join(names[:8]))
    last = max(idx) if idx else -1
    keep = set(range(last - n_last + 1, last + 1)) if n_last > 0 else set()
    n_train = 0
    for n, p in encoder.named_parameters():
        m = block_re.search(n)
        p.requires_grad = bool((m and int(m.group(1)) in keep) or (n_last > 0 and not m and "norm" in n))
        n_train += p.numel() if p.requires_grad else 0
    n_all = sum(p.numel() for p in encoder.parameters())
    log(f"encoder: {len(set(idx))} blocks, training blocks {sorted(keep)} + final norm "
        f"-> {n_train / 1e6:.2f}M of {n_all / 1e6:.2f}M parameters")


class Finetuner:
    def __init__(self, encoder, dim):
        import torch.nn as nn
        self.encoder = encoder
        self.head = nn.Sequential(nn.Conv2d(dim, 64, 1), nn.GELU(), nn.Conv2d(64, 1, 1))

    def tokens(self, s2, s1):
        tok = self.encoder({"S2L2A": s2, "S1GRD": s1})[-1]                 # (b, 196, dim)
        b, n, d = tok.shape
        g = int(np.sqrt(n))
        return tok.reshape(b, g, g, d).permute(0, 3, 1, 2)                  # (b, dim, 14, 14)

    def __call__(self, s2, s1):
        return self.head(self.tokens(s2, s1)).squeeze(1)                    # (b, 14, 14)


def standardise(x, key):
    from terratorch.models.backbones.terramind.model.terramind_register import (
        v1_pretraining_mean as M, v1_pretraining_std as S)
    m = np.asarray(M[key], "float32")[None, :, None, None]
    s = np.asarray(S[key], "float32")[None, :, None, None]
    return ((x - m) / s).astype("float32")


def augment(s2, s1, y, rng):
    """Same random flip / 90° rotation for inputs (224 px) and target (14 cells)."""
    k, flip = rng.integers(4), rng.random() < 0.5
    out = []
    for a in (s2, s1, y):
        a = np.rot90(a, k, axes=(-2, -1))
        out.append(np.ascontiguousarray(a[..., ::-1] if flip else a))
    return out


# ============================================================================ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default="~/data/emb_archive_pairs")
    ap.add_argument("--chm", default="~/bucket/gfm_carbon/CHM")
    ap.add_argument("--out", default="~/data/emb_archive_pairs_ft")
    ap.add_argument("--model", default="terramind_v1_tiny")
    ap.add_argument("--exclude-site", default=None, help="leave this site out of fine-tuning (strict LOSO)")
    ap.add_argument("--unfreeze", type=int, default=2, help="last transformer blocks to train")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr-encoder", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--min-clear", type=float, default=0.85)
    ap.add_argument("--s1-days", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)
    torch.set_num_threads(os.cpu_count())
    rng = np.random.default_rng(args.seed)
    archive, out = Path(os.path.expanduser(args.archive)), Path(os.path.expanduser(args.out))
    out.mkdir(parents=True, exist_ok=True)

    # ---- data
    sites = [s for s in SITES if (archive / s).exists()]
    s2, s1, y, meta = load_samples(archive, os.path.expanduser(args.chm), sites, args.min_clear, args.s1_days)
    s2n, s1n = standardise(s2, STATS["S2L2A"]), standardise(s1, STATS["S1GRD"])
    train_mask = (meta.site != args.exclude_site).values
    yt = np.log1p(np.clip(y, 0, None))                                      # skewed -> log
    y_mu, y_sd = np.nanmean(yt[train_mask]), np.nanstd(yt[train_mask])
    yt = (yt - y_mu) / y_sd

    idx_train = np.where(train_mask)[0]
    val = rng.choice(idx_train, max(1, int(len(idx_train) * args.val_frac)), replace=False)
    fit = np.setdiff1d(idx_train, val)
    log(f"samples: {len(meta)} total | fit {len(fit)} | val {len(val)} | excluded site: {args.exclude_site}")

    # ---- model
    encoder = build_encoder(args.model)
    set_trainable(encoder, args.unfreeze)
    with torch.no_grad():
        dim = encoder({"S2L2A": torch.from_numpy(s2n[:1]), "S1GRD": torch.from_numpy(s1n[:1])})[-1].shape[-1]
    ft = Finetuner(encoder, dim)
    opt = torch.optim.AdamW([
        {"params": [p for p in encoder.parameters() if p.requires_grad], "lr": args.lr_encoder},
        {"params": ft.head.parameters(), "lr": args.lr_head}], weight_decay=1e-2)

    def masked_mse(pred, target):
        m = torch.isfinite(target)
        return ((pred[m] - target[m]) ** 2).mean()

    def evaluate(ids):
        encoder.eval(); ft.head.eval()
        P, T = [], []
        with torch.no_grad():
            for i in range(0, len(ids), 8):
                b = ids[i:i + 8]
                P.append(ft(torch.from_numpy(s2n[b]), torch.from_numpy(s1n[b])).numpy())
                T.append(yt[b])
        P, T = np.concatenate(P), np.concatenate(T)
        m = np.isfinite(T)
        mse = float(np.mean((P[m] - T[m]) ** 2))
        r2 = float(1 - np.sum((P[m] - T[m]) ** 2) / np.sum((T[m] - T[m].mean()) ** 2))
        return mse, r2, P[m], T[m]

    mse0, r20, _, _ = evaluate(val)
    log(f"before fine-tuning (head untrained): val MSE {mse0:.3f}")
    hist, best, best_state = [], np.inf, None
    for ep in range(1, args.epochs + 1):
        encoder.train(); ft.head.train()
        perm, tot = rng.permutation(fit), 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            batch = [augment(s2n[j], s1n[j], yt[j], rng) for j in b]
            x2 = torch.from_numpy(np.stack([a[0] for a in batch]))
            x1 = torch.from_numpy(np.stack([a[1] for a in batch]))
            t = torch.from_numpy(np.stack([a[2] for a in batch]))
            opt.zero_grad()
            loss = masked_mse(ft(x2, x1), t)
            loss.backward()
            opt.step()
            tot += loss.item() * len(b)
        v_mse, v_r2, _, _ = evaluate(val)
        hist.append((ep, tot / len(fit), v_mse))
        star = ""
        if v_mse < best:
            best, star = v_mse, "  *"
            best_state = ({k: v.clone() for k, v in encoder.state_dict().items()},
                          {k: v.clone() for k, v in ft.head.state_dict().items()})
        log(f"epoch {ep:2d}  train {tot / len(fit):.3f}  val {v_mse:.3f}  val R² {v_r2:.2f}{star}")

    encoder.load_state_dict(best_state[0]); ft.head.load_state_dict(best_state[1])
    v_mse, v_r2, P, T = evaluate(val)
    torch.save({"encoder": best_state[0], "head": best_state[1], "model": args.model,
                "modalities": list(STATS), "y_log_mu": float(y_mu), "y_log_sd": float(y_sd),
                "args": vars(args)}, out / "encoder_finetuned.pt")
    log(f"best: val MSE {v_mse:.3f}, val R² {v_r2:.2f} (structure per 160 m cell) -> {out / 'encoder_finetuned.pt'}")

    # ---- plots
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = np.array(hist)
    plt.figure(figsize=(5, 3.2)); plt.plot(h[:, 0], h[:, 1], label="train"); plt.plot(h[:, 0], h[:, 2], label="val")
    plt.xlabel("epoch"); plt.ylabel("MSE (standardised log BA×H)"); plt.legend(); plt.tight_layout()
    plt.savefig(out / "loss.png", dpi=120); plt.close()
    plt.figure(figsize=(4, 4)); plt.scatter(T, P, s=4, alpha=0.4)
    lim = [min(T.min(), P.min()), max(T.max(), P.max())]; plt.plot(lim, lim, "k--", lw=1)
    plt.xlabel("observed (std. log BA×H)"); plt.ylabel("predicted"); plt.title(f"val cells, R² {v_r2:.2f}")
    plt.tight_layout(); plt.savefig(out / "structure_scatter.png", dpi=120); plt.close()

    # ---- re-embed every sample with the fine-tuned encoder, same archive format
    encoder.eval()
    embs = []
    with torch.no_grad():
        for i in range(0, len(meta), 8):
            tok = ft.tokens(torch.from_numpy(s2n[i:i + 8]), torch.from_numpy(s1n[i:i + 8]))
            embs.append(tok.numpy().astype("float16"))
    embs = np.concatenate(embs)
    for (site, year), g in meta.groupby(["site", "year"]):
        (out / site).mkdir(exist_ok=True)
        np.savez_compressed(out / site / f"{year}.npz", dates=np.array(g.date.tolist(), dtype="U10"),
                            emb=embs[g.index.values], clear=np.ones(len(g), "float32"),
                            s1_n=np.zeros(len(g), "int16"))
    (out / "finetune_report.json").write_text(json.dumps(
        {"samples": len(meta), "fit": len(fit), "val": len(val), "excluded_site": args.exclude_site,
         "val_mse_before": mse0, "val_mse": v_mse, "val_r2": v_r2, "epochs": args.epochs,
         "unfreeze": args.unfreeze}, indent=2))
    log(f"re-embedded {len(meta)} dates -> {out}/<site>/<year>.npz")


if __name__ == "__main__":
    main()
