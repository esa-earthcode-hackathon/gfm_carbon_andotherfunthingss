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
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # repo root -> gpp package
from gpp import config as C  # noqa: E402
from gpp.chips import build_inputs, chip_grid, extent, open_on_grid  # noqa: E402
from gpp.config import CHIP, S1_BANDS, S2_BANDS, SITES  # noqa: E402
from gpp.terramind import Embedder  # noqa: E402
from gpp.utils import log  # noqa: E402


# ----------------------------------------------------------------------------- downloads (openEO, CDSE)

def download_s2(con, g, t0, t1, path):
    if path.exists():
        return
    cube = (con.load_collection("SENTINEL2_L2A", spatial_extent=extent(g), temporal_extent=[t0, t1],
                                bands=S2_BANDS + ["SCL"], max_cloud_cover=C.get("imagery.s2_max_cloud_download"))
            .resample_spatial(resolution=10, projection=g["epsg"]))
    log(f"  submit S2 {path.name}")
    cube.execute_batch(outputfile=str(path), out_format="netCDF", title=f"S2 {path.stem}")
    log(f"  done   S2 {path.name}")


def download_s1(con, g, t0, t1, path):
    if path.exists():
        return
    cube = (con.load_collection("SENTINEL1_GRD", spatial_extent=extent(g), temporal_extent=[t0, t1],
                                bands=S1_BANDS)
            .sar_backscatter(coefficient="sigma0-ellipsoid",    # TerraMind S1GRD
                             elevation_model="COPERNICUS_30")   # SRTM has no data above 60°N
            .resample_spatial(resolution=10, projection=g["epsg"]))
    log(f"  submit S1 {path.name}")
    cube.execute_batch(outputfile=str(path), out_format="netCDF", title=f"S1 {path.stem}")
    log(f"  done   S1 {path.name}")


# ----------------------------------------------------------------------------- run

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=C.path("pairs"))
    ap.add_argument("--source", default=C.get("imagery.s2_source"), help="which s2_source rows to use from the pairs file")
    ap.add_argument("--site", default=None, help="only this site (default: all in the file)")
    ap.add_argument("--out", default=C.path("embeddings") / "emb_archive_pairs")
    ap.add_argument("--model", default=C.get("model.terramind"))
    ap.add_argument("--min-clear", type=float, default=C.get("imagery.min_clear"), help="cloud-free fraction of the S2 chip")
    ap.add_argument("--s1-days", type=int, default=C.get("imagery.s1_days"), help="S1 median within +- this many days")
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
    embedder = Embedder(args.model, ["S2L2A", "S1GRD"])
    report = []
    for (site, year), grp in pairs.groupby(["site", pairs.date.dt.year]):
        g = chip_grid(*SITES[site])
        site_dir = out_root / site
        s2_days, s2_arr = open_on_grid(site_dir / "raw" / f"s2_{year}.nc", g, S2_BANDS + ["SCL"])
        s1_days, s1_arr = open_on_grid(site_dir / "raw" / f"s1_{year}.nc", g, S1_BANDS)
        dates = pd.DatetimeIndex(sorted(grp.date.unique()))
        rows, s2_ok, s1_ok = build_inputs(dates, s2_days, s2_arr, s1_days, s1_arr, args.min_clear, args.s1_days)
        report += [{"site": site, "date": d.date(), "status": s} for d, s in rows]
        ok_dates = [d for d, s in rows if s.startswith("ok")]
        if ok_dates:
            emb = embedder({"S2L2A": np.stack(s2_ok), "S1GRD": np.stack(s1_ok)})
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
