#!/usr/bin/env python
"""Build a frozen TerraMind (S2 + S1) embedding archive for the flux-tower sites.

For every clear Sentinel-2 date at a site, this script
  1. loads a 224 x 224 px (2.24 km) S2 L2A chip centred on the tower (Earth Search STAC),
  2. takes the median Sentinel-1 VV/VH (dB) of acquisitions within +-6 days (openEO, CDSE),
  3. runs TerraMind (frozen) on S2 + S1 and keeps the full 14 x 14 token grid.

Output, one file per site and year:
  OUT/<site>/<year>.npz
      dates : (T,) "YYYY-MM-DD"          clear S2 dates with S1 available
      emb   : (T, 192, 14, 14) float16   last-layer tokens as a spatial grid (tiny = 192)
      clear : (T,) float32               cloud-free fraction of the S2 chip
      s1_n  : (T,) int16                 number of S1 acquisitions in the median
  OUT/<site>/meta.json                   grid (EPSG, chip corner), model, settings

Finished site-years are skipped, so the script can be stopped and restarted.

Usage (one terminal per site to run sites in parallel):
  python scripts/build_embedding_archive.py --site SE-Svb
  python scripts/build_embedding_archive.py --site SE-Htm --years 2018-2020 --months 4-10
"""
from __future__ import annotations

import argparse
import calendar
import json
import os
import time
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SITES = {
    "SE-Htm": (56.09763, 13.41897),    # Hyltemossa, southern Sweden
    "SE-Nor": (60.08650, 17.47950),    # Norunda, central Sweden
    "SE-Ros": (64.17250, 19.73800),    # Rosinedal, northern Sweden (~10 km from SE-Svb)
    "SE-Svb": (64.25611, 19.77450),    # Svartberget, northern Sweden
}
S2_BANDS = ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3",
            "nir", "nir08", "nir09", "swir16", "swir22"]          # TerraMind S2L2A order
SCL_CLEAR = [4, 5, 6, 7]                                          # veg, bare, water, unclassified
CHIP = 224
S1_WINDOW = 6                                                     # days around the S2 date


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ----------------------------------------------------------------------------- grid

def utm_epsg(lat: float, lon: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1


def chip_grid(lat: float, lon: float) -> dict:
    """224 x 224 px grid at 10 m centred on the tower, snapped to the 10 m raster."""
    from pyproj import Transformer
    epsg = utm_epsg(lat, lon)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    return {"epsg": epsg,
            "x0": float(round((x - CHIP * 5) / 10) * 10),
            "y0": float(round((y - CHIP * 5) / 10) * 10)}


def grid_coords(g: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre coordinates: x ascending, y descending (north up)."""
    xs = g["x0"] + 5 + 10 * np.arange(CHIP)
    ys = g["y0"] + 10 * CHIP - 5 - 10 * np.arange(CHIP)
    return xs, ys


# ----------------------------------------------------------------------------- Sentinel-2

def naive_day(dt) -> pd.Timestamp:
    t = pd.Timestamp(dt)
    return (t.tz_convert(None) if t.tzinfo is not None else t).normalize()


def load_s2_year(lat, lon, g, year, months, max_cloud, min_clear):
    """Clear S2 chips for one site-year -> (days, chips (T,12,224,224), clear) or None."""
    import odc.stac
    from odc.geo.geobox import GeoBox
    from pystac_client import Client

    m0, m1 = months
    t0 = f"{year}-{m0:02d}-01"
    t1 = f"{year}-{m1:02d}-{calendar.monthrange(year, m1)[1]:02d}"
    items = Client.open("https://earth-search.aws.element84.com/v1").search(
        collections=["sentinel-2-l2a"],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=f"{t0}/{t1}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    ).item_collection()
    log(f"  S2 {year}: {len(items)} scenes with cloud < {max_cloud}%")
    if len(items) == 0:
        return None

    gbox = GeoBox.from_bbox((g["x0"], g["y0"], g["x0"] + 10 * CHIP, g["y0"] + 10 * CHIP),
                            crs=f"EPSG:{g['epsg']}", resolution=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = odc.stac.load(items, bands=S2_BANDS + ["scl"], geobox=gbox,
                           resampling={"scl": "nearest", "*": "bilinear"},
                           groupby="solar_day", chunks={})
        clear = ds["scl"].isin(SCL_CLEAR).mean(dim=("y", "x")).compute().values
        keep = np.where(clear >= min_clear)[0]
        log(f"  S2 {year}: {ds.sizes['time']} days, {keep.size} with >= {min_clear:.0%} clear")
        if keep.size == 0:
            return None
        ds = ds.isel(time=keep)
        chips = ds[S2_BANDS].to_array("band").transpose("time", "band", "y", "x").values
    days = pd.DatetimeIndex(ds.time.values).normalize()

    # L2A +1000 offset from 2022-01-25 on; Earth Search marks scenes where it is already removed
    applied: dict = {}
    for i in items:
        d = naive_day(i.datetime)
        applied[d] = applied.get(d, True) and bool(i.properties.get("earthsearch:boa_offset_applied", False))
    off = np.array([0 if applied.get(d, False) or d < pd.Timestamp("2022-01-25") else 1000 for d in days],
                   dtype="float32")
    chips = np.clip(chips.astype("float32") - off[:, None, None, None], 0, None)
    return days, chips, clear[keep].astype("float32")


# ----------------------------------------------------------------------------- Sentinel-1

def load_s1_series(con, g, t0: str, t1: str, nc_path: Path):
    """S1 VV/VH sigma0 time series on the chip grid via an openEO batch job (cached)."""
    import xarray as xr

    if not nc_path.exists():
        pad = 50
        cube = (con.load_collection(
                    "SENTINEL1_GRD",
                    spatial_extent={"west": g["x0"] - pad, "south": g["y0"] - pad,
                                    "east": g["x0"] + 10 * CHIP + pad, "north": g["y0"] + 10 * CHIP + pad,
                                    "crs": g["epsg"]},
                    temporal_extent=[t0, t1],
                    bands=["VV", "VH"])
                .sar_backscatter(coefficient="sigma0-ellipsoid",      # TerraMind S1GRD
                                 elevation_model="COPERNICUS_30")     # SRTM stops at 60°N
                .resample_spatial(resolution=10, projection=g["epsg"]))
        log(f"  S1 batch job {t0} to {t1} submitted (usually 5-15 min) ...")
        cube.execute_batch(outputfile=str(nc_path), out_format="netCDF",
                           title=f"S1 {nc_path.stem}")
        log("  S1 batch job done")

    ds = xr.open_dataset(nc_path)
    tdim = "t" if "t" in ds.dims else "time"
    xs, ys = grid_coords(g)
    ds = ds[["VV", "VH"]].interp(x=xs, y=ys, method="nearest")
    data = ds.to_array("band").transpose(tdim, "band", "y", "x").values.astype("float32")
    return pd.DatetimeIndex(ds[tdim].values).normalize(), data


def match_s1(s2_days, s1_days, s1_data):
    """Median S1 (dB) within +-S1_WINDOW days of each S2 day -> (T,2,224,224), ok, counts."""
    out = np.full((len(s2_days), 2, CHIP, CHIP), np.nan, dtype="float32")
    ok = np.zeros(len(s2_days), dtype=bool)
    n = np.zeros(len(s2_days), dtype="int16")
    win = pd.Timedelta(days=S1_WINDOW)
    for k, d in enumerate(s2_days):
        sel = np.abs(s1_days - d) <= win
        if not sel.any():
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(s1_data[sel], axis=0)
        db = 10 * np.log10(np.clip(med, 1e-6, None))
        finite = np.isfinite(db)
        if finite.mean() < 0.9:
            continue
        fill = np.nanmedian(np.where(finite, db, np.nan), axis=(1, 2), keepdims=True)
        out[k] = np.where(finite, db, fill)
        ok[k], n[k] = True, int(sel.sum())
    return out, ok, n


# ----------------------------------------------------------------------------- TerraMind

class Embedder:
    STATS = {"S2L2A": "untok_sen2l2a@224", "S1GRD": "untok_sen1grd@224"}

    def __init__(self, model_name: str, batch: int = 8):
        import torch
        from terratorch import BACKBONE_REGISTRY
        from terratorch.models.backbones.terramind.model.terramind_register import (
            v1_pretraining_mean, v1_pretraining_std)
        self.torch = torch
        self.mean = {m: np.asarray(v1_pretraining_mean[k], "float32")[None, :, None, None]
                     for m, k in self.STATS.items()}
        self.std = {m: np.asarray(v1_pretraining_std[k], "float32")[None, :, None, None]
                    for m, k in self.STATS.items()}
        self.model = BACKBONE_REGISTRY.build(model_name, pretrained=True,
                                             modalities=["S2L2A", "S1GRD"]).eval()
        self.batch = batch

    def __call__(self, s2: np.ndarray, s1: np.ndarray) -> np.ndarray:
        """(T,12,224,224) reflectance x 1e4 + (T,2,224,224) dB -> (T, dim, 14, 14) float16."""
        torch, out = self.torch, []
        with torch.no_grad():
            for i in range(0, len(s2), self.batch):
                x = {"S2L2A": torch.from_numpy((s2[i:i + self.batch] - self.mean["S2L2A"]) / self.std["S2L2A"]),
                     "S1GRD": torch.from_numpy((s1[i:i + self.batch] - self.mean["S1GRD"]) / self.std["S1GRD"])}
                tok = self.model(x)[-1].numpy()                     # (b, 196, dim)
                b, n, d = tok.shape
                g = int(np.sqrt(n))
                out.append(tok.reshape(b, g, g, d).transpose(0, 3, 1, 2))
        return np.concatenate(out).astype("float16")


# ----------------------------------------------------------------------------- main

def parse_range(s: str) -> tuple[int, int]:
    a, b = s.split("-")
    return int(a), int(b)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", required=True, choices=list(SITES))
    ap.add_argument("--years", default="2015-2020")
    ap.add_argument("--months", default="4-10", help="season, e.g. 4-10 = April-October")
    ap.add_argument("--out", default="~/data/emb_archive")
    ap.add_argument("--model", default="terramind_v1_tiny")
    ap.add_argument("--max-cloud", type=float, default=60, help="scene-level filter before the chip check")
    ap.add_argument("--min-clear", type=float, default=0.95, help="cloud-free fraction of the chip")
    args = ap.parse_args()

    lat, lon = SITES[args.site]
    g = chip_grid(lat, lon)
    out_dir = Path(os.path.expanduser(args.out)) / args.site
    (out_dir / "s1_cache").mkdir(parents=True, exist_ok=True)
    meta = {"site": args.site, "lat": lat, "lon": lon, **g, "chip_px": CHIP, "res_m": 10,
            "token_px": 16, "model": args.model, "modalities": ["S2L2A", "S1GRD"],
            "s1": f"sigma0-ellipsoid dB, median +-{S1_WINDOW} d", "s2_min_clear": args.min_clear,
            "months": args.months}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"{args.site}: EPSG:{g['epsg']} chip corner ({g['x0']:.0f}, {g['y0']:.0f}) -> {out_dir}")

    y0, y1 = parse_range(args.years)
    months = parse_range(args.months)
    embedder, con = None, None

    for year in range(y0, y1 + 1):
        out_file = out_dir / f"{year}.npz"
        if out_file.exists():
            log(f"{year}: already done, skipping")
            continue
        log(f"{year}: start")
        s2 = load_s2_year(lat, lon, g, year, months, args.max_cloud, args.min_clear)
        if s2 is None:
            np.savez_compressed(out_file, dates=np.array([], dtype="U10"),
                                emb=np.zeros((0, 192, 14, 14), "float16"),
                                clear=np.zeros(0, "float32"), s1_n=np.zeros(0, "int16"))
            log(f"{year}: no clear S2, saved empty file")
            continue
        days, chips, clear = s2

        if con is None:
            import openeo
            con = openeo.connect("openeo.dataspace.copernicus.eu").authenticate_oidc()
        t0 = (days.min() - pd.Timedelta(days=S1_WINDOW)).strftime("%Y-%m-%d")
        t1 = (days.max() + pd.Timedelta(days=S1_WINDOW + 1)).strftime("%Y-%m-%d")
        s1_days, s1_data = load_s1_series(con, g, t0, t1, out_dir / "s1_cache" / f"s1_{year}.nc")
        s1, ok, n = match_s1(days, s1_days, s1_data)
        log(f"  S1 {year}: {len(s1_days)} acquisitions, {ok.sum()}/{len(days)} S2 dates matched")
        if not ok.any():
            log(f"{year}: no S2 date with S1, skipping")
            continue

        if embedder is None:
            embedder = Embedder(args.model)
        emb = embedder(chips[ok], s1[ok])
        np.savez_compressed(out_file, dates=np.array([d.strftime("%Y-%m-%d") for d in days[ok]]),
                            emb=emb, clear=clear[ok], s1_n=n[ok])
        log(f"{year}: saved {emb.shape[0]} embeddings {emb.shape[1:]} -> {out_file.name}")

    log("done")


if __name__ == "__main__":
    main()
