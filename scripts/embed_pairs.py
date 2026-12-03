#!/usr/bin/env python
"""TerraMind (frozen) S2 + S1 embeddings for the S2/S1 pair dates in s2_s1_pairs.csv.

Data   : S2 L2A (12 bands + SCL) and S1 GRD (VV, VH) from CDSE via openEO batch jobs,
         one job per sensor, site and year, on a 224 x 224 px (10 m) chip centred on the tower.
Dates  : the S2 dates listed for each site (s2_source == "cdse" by default).
Checks : S2 chip >= MIN_CLEAR cloud-free (SCL); S1 = median of acquisitions within +-S1_DAYS.
Model  : TerraMind tiny, modalities S2L2A + S1GRD, inputs standardised with v1 pre-training stats.
Output : OUT/<site>/<year>.npz  dates (T,), emb (T,192,14,14) float16, clear (T,), s1_n (T,)
         OUT/<site>/meta.json, OUT/<site>/raw/*.nc (downloads, re-used on restart)

Usage:
  python scripts/embed_pairs.py --pairs s2_s1_pairs.csv
  python scripts/embed_pairs.py --pairs s2_s1_pairs.csv --site SE-Htm      # one site only
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

SITES = {"SE-Htm": (56.09763, 13.41897), "SE-Nor": (60.08650, 17.47950),
         "SE-Ros": (64.17250, 19.73800), "SE-Svb": (64.25611, 19.77450)}
S2_BANDS = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]  # TerraMind order
SCL_CLEAR = [4, 5, 6, 7]       # vegetation, bare soil, water, unclassified
CHIP = 224                     # px at 10 m = 2.24 km
PAD = 50                       # m margin around the chip for the download


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- grid

def chip_grid(lat, lon):
    from pyproj import Transformer
    epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    return {"epsg": epsg, "x0": float(round((x - CHIP * 5) / 10) * 10),
            "y0": float(round((y - CHIP * 5) / 10) * 10)}


def grid_coords(g):
    xs = g["x0"] + 5 + 10 * np.arange(CHIP)                 # pixel centres, west -> east
    ys = g["y0"] + 10 * CHIP - 5 - 10 * np.arange(CHIP)     # north -> south
    return xs, ys


def extent(g):
    return {"west": g["x0"] - PAD, "south": g["y0"] - PAD,
            "east": g["x0"] + 10 * CHIP + PAD, "north": g["y0"] + 10 * CHIP + PAD, "crs": g["epsg"]}


# ----------------------------------------------------------------------------- downloads (openEO, CDSE)

def download_s2(con, g, t0, t1, path):
    if path.exists():
        return
    cube = (con.load_collection("SENTINEL2_L2A", spatial_extent=extent(g), temporal_extent=[t0, t1],
                                bands=S2_BANDS + ["SCL"], max_cloud_cover=60)
            .resample_spatial(resolution=10, projection=g["epsg"]))
    log(f"  submit S2 {path.name}")
    cube.execute_batch(outputfile=str(path), out_format="netCDF", title=f"S2 {path.stem}")
    log(f"  done   S2 {path.name}")


def download_s1(con, g, t0, t1, path):
    if path.exists():
        return
    cube = (con.load_collection("SENTINEL1_GRD", spatial_extent=extent(g), temporal_extent=[t0, t1],
                                bands=["VV", "VH"])
            .sar_backscatter(coefficient="sigma0-ellipsoid",    # TerraMind S1GRD
                             elevation_model="COPERNICUS_30")   # SRTM has no data above 60°N
            .resample_spatial(resolution=10, projection=g["epsg"]))
    log(f"  submit S1 {path.name}")
    cube.execute_batch(outputfile=str(path), out_format="netCDF", title=f"S1 {path.stem}")
    log(f"  done   S1 {path.name}")


def open_on_grid(path, g, bands):
    """Open an openEO netCDF and snap it onto the exact 224 x 224 chip grid -> (days, (T,B,224,224))."""
    ds = xr.open_dataset(path)
    tdim = "t" if "t" in ds.dims else "time"
    xs, ys = grid_coords(g)
    ds = ds[bands].interp(x=xs, y=ys, method="nearest")
    arr = ds.to_array("band").transpose(tdim, "band", "y", "x").values.astype("float32")
    return pd.DatetimeIndex(ds[tdim].values).normalize(), arr


# ----------------------------------------------------------------------------- TerraMind

class Embedder:
    STATS = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224"}

    def __init__(self, model_name):
        import torch
        from terratorch import BACKBONE_REGISTRY
        from terratorch.models.backbones.terramind.model.terramind_register import (
            v1_pretraining_mean as M, v1_pretraining_std as S)
        self.torch = torch
        self.mean = {m: np.asarray(M[k], "float32")[None, :, None, None] for m, k in self.STATS.items()}
        self.std = {m: np.asarray(S[k], "float32")[None, :, None, None] for m, k in self.STATS.items()}
        self.model = BACKBONE_REGISTRY.build(model_name, pretrained=True, modalities=list(self.STATS)).eval()

    def __call__(self, s2, s1, batch=8):
        """s2 (T,12,224,224) reflectance x 1e4, s1 (T,2,224,224) dB -> (T, dim, 14, 14) float16."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(s2), batch):
                x = {"S2L2A": self.torch.from_numpy((s2[i:i+batch] - self.mean["S2L2A"]) / self.std["S2L2A"]),
                     "S1GRD": self.torch.from_numpy((s1[i:i+batch] - self.mean["S1GRD"]) / self.std["S1GRD"])}
                tok = self.model(x)[-1].numpy()             # (b, 196, dim), last layer
                b, n, d = tok.shape
                out.append(tok.reshape(b, 14, 14, d).transpose(0, 3, 1, 2))
        return np.concatenate(out).astype("float16")


# ----------------------------------------------------------------------------- per site-year

def build_inputs(dates, s2_days, s2_arr, s1_days, s1_arr, min_clear, s1_days_win):
    """Select the listed dates: clear S2 chip + median S1 (dB) within +-s1_days_win."""
    rows, s2_out, s1_out = [], [], []
    for d in dates:
        k = np.where(s2_days == d)[0]
        if k.size == 0:
            rows.append((d, "no S2 on that day in download")); continue
        a = s2_arr[k[0]]
        clear = float(np.isin(a[-1], SCL_CLEAR).mean())
        if clear < min_clear:
            rows.append((d, f"S2 chip only {clear:.0%} clear")); continue
        sel = np.abs((s1_days - d) / np.timedelta64(1, "D")) <= s1_days_win
        if not sel.any():
            rows.append((d, "no S1 within window")); continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            db = 10 * np.log10(np.clip(np.nanmedian(s1_arr[sel], axis=0), 1e-6, None))
        if np.isfinite(db).mean() < 0.9:
            rows.append((d, "S1 mostly no-data")); continue
        db = np.where(np.isfinite(db), db, np.nanmedian(db, axis=(1, 2), keepdims=True))
        s2 = np.nan_to_num(a[:-1], nan=0.0)                  # 12 bands, reflectance x 1e4
        s2_out.append(s2); s1_out.append(db)
        rows.append((d, f"ok (clear {clear:.0%}, S1 n={int(sel.sum())})"))
    return rows, s2_out, s1_out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="s2_s1_pairs.csv")
    ap.add_argument("--source", default="cdse", help="which s2_source rows to use from the pairs file")
    ap.add_argument("--site", default=None, help="only this site (default: all in the file)")
    ap.add_argument("--out", default="~/data/emb_archive_pairs")
    ap.add_argument("--model", default="terramind_v1_tiny")
    ap.add_argument("--min-clear", type=float, default=0.90, help="cloud-free fraction of the S2 chip")
    ap.add_argument("--s1-days", type=int, default=3, help="S1 median within +- this many days")
    ap.add_argument("--parallel-jobs", type=int, default=2, help="openEO batch jobs at the same time")
    args = ap.parse_args()

    pairs = pd.read_csv(args.pairs, parse_dates=["date"])
    pairs = pairs[pairs.s2_source == args.source]
    if args.site:
        pairs = pairs[pairs.site == args.site]
    out_root = Path(os.path.expanduser(args.out))

    import openeo
    con = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()

    # 1. all downloads first (in parallel), one S2 and one S1 job per site-year
    jobs = []
    for (site, year), grp in pairs.groupby(["site", pairs.date.dt.year]):
        g = chip_grid(*SITES[site])
        raw = out_root / site / "raw"; raw.mkdir(parents=True, exist_ok=True)
        t0 = (grp.date.min() - pd.Timedelta(days=args.s1_days)).strftime("%Y-%m-%d")
        t1 = (grp.date.max() + pd.Timedelta(days=args.s1_days + 1)).strftime("%Y-%m-%d")
        jobs.append((download_s2, con, g, t0, t1, raw / f"s2_{year}.nc"))
        jobs.append((download_s1, con, g, t0, t1, raw / f"s1_{year}.nc"))
    log(f"{len(jobs)} downloads ({len(jobs) - sum(j[-1].exists() for j in jobs)} still to do), "
        f"{args.parallel_jobs} at a time")
    with ThreadPoolExecutor(args.parallel_jobs) as ex:
        for f in [ex.submit(fn, *a) for fn, *a in jobs]:
            f.result()

    # 2. select dates, embed, save
    embedder = Embedder(args.model)
    report = []
    for (site, year), grp in pairs.groupby(["site", pairs.date.dt.year]):
        g = chip_grid(*SITES[site])
        site_dir = out_root / site
        s2_days, s2_arr = open_on_grid(site_dir / "raw" / f"s2_{year}.nc", g, S2_BANDS + ["SCL"])
        s1_days, s1_arr = open_on_grid(site_dir / "raw" / f"s1_{year}.nc", g, ["VV", "VH"])
        dates = pd.DatetimeIndex(sorted(grp.date.unique()))
        rows, s2_ok, s1_ok = build_inputs(dates, s2_days, s2_arr, s1_days, s1_arr, args.min_clear, args.s1_days)
        report += [{"site": site, "date": d.date(), "status": s} for d, s in rows]
        ok_dates = [d for d, s in rows if s.startswith("ok")]
        if ok_dates:
            emb = embedder(np.stack(s2_ok), np.stack(s1_ok))
            np.savez_compressed(site_dir / f"{year}.npz",
                                dates=np.array([d.strftime("%Y-%m-%d") for d in ok_dates]), emb=emb,
                                clear=np.array([float(s.split("clear ")[1].split("%")[0]) / 100
                                                for _, s in rows if s.startswith("ok")], "float32"),
                                s1_n=np.array([int(s.split("n=")[1].rstrip(")"))
                                               for _, s in rows if s.startswith("ok")], "int16"))
        (site_dir / "meta.json").write_text(json.dumps(
            {"site": site, **g, "chip_px": CHIP, "res_m": 10, "token_px": 16, "model": args.model,
             "modalities": ["S2L2A", "S1GRD"], "s2": "CDSE openEO SENTINEL2_L2A",
             "s1": f"CDSE openEO sigma0-ellipsoid dB, median +-{args.s1_days} d",
             "min_clear": args.min_clear}, indent=2))
        log(f"{site} {year}: {len(ok_dates)}/{len(dates)} dates embedded")

    rep = pd.DataFrame(report)
    rep.to_csv(out_root / "embedding_report.csv", index=False)
    print("\n=== Embeddings per site ===")
    print(rep.assign(ok=rep.status.str.startswith("ok")).groupby("site").ok.agg(["sum", "size"])
          .rename(columns={"sum": "embedded", "size": "listed"}).to_string())
    print("\nSkipped dates and reason:")
    print(rep[~rep.status.str.startswith("ok")].to_string(index=False) or "none")
    log(f"done -> {out_root}")


if __name__ == "__main__":
    main()
