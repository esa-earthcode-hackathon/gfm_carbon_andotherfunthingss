"""Sentinel-2 L2A and Sentinel-1 chips around each tower.

OWNER: pipeline (Kripan).

CONTRACT
--------
load_chips(samples, cfg) -> (chips, matched)
    chips   : float32 (n, 12, 224, 224), S2 L2A reflectance x 10000 (offset removed),
              bands in TerraMind S2L2A order (B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12)
    matched : samples filtered to rows with a clear S2 scene within the GPP window, plus
              s2_date, s2_id, epsg, chip_x0, chip_y0 (chip west/south edge in metres)

load_s1_chips(matched, cfg, modality="S1GRD") -> (s1, ok)
    s1 : float32 (n, 2, 224, 224), VV and VH backscatter in dB on the same grid as the S2 chip
    ok : bool (n,), False where no S1 acquisition was found within the window
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from .config import is_mock

SCL_CLEAR = [4, 5, 6, 7]   # vegetation, bare soil, water, unclassified

# TerraMind S2L2A band order per provider; last entry = scene classification layer
PROVIDERS = {
    "earth_search": {
        "stac_url": "https://earth-search.aws.element84.com/v1",
        "collection": "sentinel-2-l2a",
        "bands": ["coastal", "blue", "green", "red", "rededge1", "rededge2", "rededge3",
                  "nir", "nir08", "nir09", "swir16", "swir22"],
        "scl": "scl",
    },
    "cdse": {
        "stac_url": "https://stac.dataspace.copernicus.eu/v1",
        "collection": "sentinel-2-l2a",
        "bands": ["B01_60m", "B02_10m", "B03_10m", "B04_10m", "B05_20m", "B06_20m", "B07_20m",
                  "B08_10m", "B8A_20m", "B09_60m", "B11_20m", "B12_20m"],
        "scl": "SCL_20m",
    },
}
S1_COEFFICIENT = {"S1GRD": "sigma0-ellipsoid", "S1RTC": "gamma0-terrain"}


# --------------------------------------------------------------------------- Sentinel-2

def load_chips(samples: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, pd.DataFrame]:
    if is_mock(cfg, "sentinel"):
        return _mock_chips(samples, cfg)

    half = pd.Timedelta(days=cfg["time"]["gpp_window_days"] / 2)
    out_chips, out_rows = [], []
    for site_id, rows in samples.groupby("site_id"):
        lat, lon = float(rows["lat"].iloc[0]), float(rows["lon"].iloc[0])
        grid = chip_grid(lat, lon, cfg)
        stack, scenes = _load_site_s2(rows["date"], grid, cfg)
        if stack is None:
            print(f"[sentinel] {site_id}: no clear S2 scene")
            continue
        n0 = len(out_rows)
        for _, r in rows.iterrows():
            dt = (scenes["date"] - r["date"]).abs()
            j = int(dt.values.argmin())
            if dt.iloc[j] <= half:
                out_chips.append(stack[j])
                out_rows.append({**r.to_dict(), "s2_date": scenes["date"].iloc[j],
                                 "s2_id": scenes["id"].iloc[j], "epsg": grid["epsg"],
                                 "chip_x0": grid["x0"], "chip_y0": grid["y0"]})
        print(f"[sentinel] {site_id}: {len(scenes)} clear S2 scenes, {len(out_rows) - n0} samples matched")
    if not out_chips:
        raise RuntimeError("No sample matched a clear Sentinel-2 scene")
    return np.stack(out_chips).astype("float32"), pd.DataFrame(out_rows).reset_index(drop=True)


def chip_grid(lat: float, lon: float, cfg: dict) -> dict:
    """224 x 224 px grid at 10 m centred on the tower, snapped to the 10 m raster."""
    from pyproj import Transformer

    size = cfg["sentinel"]["chip_size"]
    epsg = cfg["sentinel"]["crs"] or _utm_epsg(lat, lon)
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    x0 = round((x - size * 5) / 10) * 10
    y0 = round((y - size * 5) / 10) * 10
    return {"epsg": int(epsg), "x0": float(x0), "y0": float(y0), "size": size}


def grid_coords(grid: dict) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre coordinates (x ascending, y descending = north up)."""
    n = grid["size"]
    xs = grid["x0"] + 5 + 10 * np.arange(n)
    ys = grid["y0"] + 10 * n - 5 - 10 * np.arange(n)
    return xs, ys


def _load_site_s2(dates: pd.Series, grid: dict, cfg: dict):
    import odc.stac
    from odc.geo.geobox import GeoBox
    from pyproj import Transformer
    from pystac_client import Client

    s = cfg["sentinel"]
    p = PROVIDERS[s["provider"]]
    if s["provider"] == "cdse":
        configure_cdse_s3()

    n, x0, y0, epsg = grid["size"], grid["x0"], grid["y0"], grid["epsg"]
    gbox = GeoBox.from_bbox((x0, y0, x0 + 10 * n, y0 + 10 * n), crs=f"EPSG:{epsg}", resolution=10)
    lon, lat = Transformer.from_crs(epsg, 4326, always_xy=True).transform(x0 + 5 * n, y0 + 5 * n)

    # only search the period covered by this site's samples
    half = pd.Timedelta(days=cfg["time"]["gpp_window_days"] / 2)
    t0 = (dates.min() - half).strftime("%Y-%m-%d")
    t1 = (dates.max() + half).strftime("%Y-%m-%d")
    items = Client.open(p["stac_url"]).search(
        collections=[p["collection"]],
        intersects={"type": "Point", "coordinates": [lon, lat]},
        datetime=f"{t0}/{t1}",
        query={"eo:cloud_cover": {"lt": s["max_cloud"]}},
    ).item_collection()
    # keep only scenes within the GPP window of at least one sample date
    sample_days = pd.DatetimeIndex(dates).normalize()
    items = [i for i in items if np.min(np.abs(sample_days - _naive_day(i.datetime))) <= half]
    if not items:
        return None, None

    ds = odc.stac.load(items, bands=p["bands"] + [p["scl"]], geobox=gbox,
                       resampling={p["scl"]: "nearest", "*": "bilinear"},
                       groupby="solar_day", chunks={})

    # cloud screening first, then read the bands only for clear days
    clear_frac = ds[p["scl"]].isin(SCL_CLEAR).mean(dim=("y", "x")).compute().values
    keep = np.where(clear_frac >= 0.95)[0]
    if keep.size == 0:
        return None, None
    ds = ds.isel(time=keep)
    arr = ds[p["bands"]].to_array("band").transpose("time", "band", "y", "x").values
    times = pd.DatetimeIndex(ds.time.values).normalize()

    # L2A +1000 offset (baseline >= 04.00, from 2022-01-25); Earth Search usually removed it already
    applied = {}
    for i in items:
        d = _naive_day(i.datetime)
        applied[d] = applied.get(d, True) and bool(i.properties.get("earthsearch:boa_offset_applied", False))
    offsets = np.array([0 if applied.get(t, False) or t < pd.Timestamp("2022-01-25") else 1000
                        for t in times], dtype="float32")
    arr = np.clip(arr - offsets[:, None, None, None], 0, None).astype("float32")

    ids = {_naive_day(i.datetime): i.id for i in items}
    scenes = pd.DataFrame({"date": times, "id": [ids.get(t, "") for t in times]})
    return arr, scenes


def configure_cdse_s3() -> None:
    """GDAL access to CDSE S3 (as in the EarthCODE CDSE tutorial). Keys from ~/.env, never git."""
    try:
        from dotenv import load_dotenv
        load_dotenv(os.path.expanduser("~/.env"))
    except ImportError:
        pass
    key, secret = os.environ.get("CDSE_S3_ACCESS_KEY"), os.environ.get("CDSE_S3_SECRET_KEY")
    if not key or not secret:
        raise RuntimeError("Set CDSE_S3_ACCESS_KEY and CDSE_S3_SECRET_KEY (see PIPELINE.md)")
    os.environ.update({
        "AWS_S3_ENDPOINT": "eodata.dataspace.copernicus.eu",
        "AWS_ACCESS_KEY_ID": key,
        "AWS_SECRET_ACCESS_KEY": secret,
        "AWS_HTTPS": "YES",
        "AWS_VIRTUAL_HOSTING": "FALSE",
        "GDAL_HTTP_TCP_KEEPALIVE": "YES",
    })


# --------------------------------------------------------------------------- Sentinel-1

def load_s1_chips(matched: pd.DataFrame, cfg: dict, modality: str = "S1GRD",
                  cache_dir: str | Path = "outputs/cache") -> tuple[np.ndarray, np.ndarray]:
    if is_mock(cfg, "sentinel"):
        return _mock_s1(matched, cfg)

    s1cfg = cfg["sentinel1"]
    win = pd.Timedelta(days=s1cfg["max_days_from_s2"])
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    size = cfg["sentinel"]["chip_size"]

    s1 = np.full((len(matched), 2, size, size), np.nan, dtype="float32")
    ok = np.zeros(len(matched), dtype=bool)
    con = None
    for site_id, rows in matched.groupby("site_id"):
        grid = {"epsg": int(rows["epsg"].iloc[0]), "x0": float(rows["chip_x0"].iloc[0]),
                "y0": float(rows["chip_y0"].iloc[0]), "size": size}
        t0 = (rows["s2_date"].min() - win).strftime("%Y-%m-%d")
        t1 = (rows["s2_date"].max() + win + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        nc = cache_dir / f"s1_{modality}_{site_id}_{t0}_{t1}.nc"
        if not nc.exists():
            if con is None:
                import openeo
                con = openeo.connect(s1cfg["openeo_url"]).authenticate_oidc()
            _download_s1(con, grid, t0, t1, modality, s1cfg, nc)
        ts = _open_s1(nc, grid)                                 # (t, 2, y, x) linear power
        for idx, r in rows.iterrows():
            sel = np.abs(ts["t"] - r["s2_date"]) <= win
            if sel.any():
                med = np.nanmedian(ts["data"][sel], axis=0)     # median of acquisitions in window
                s1[idx] = 10 * np.log10(np.clip(med, 1e-6, None))
                ok[idx] = np.isfinite(s1[idx]).mean() > 0.9
        print(f"[sentinel1] {site_id}: {len(ts['t'])} acquisitions, {int(ok[rows.index].sum())} samples matched")

    # fill remaining gaps with the per-chip median (few pixels at swath edges);
    # chips without any S1 stay NaN and are dropped via `ok`
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(s1, axis=(2, 3), keepdims=True)
    s1 = np.where(np.isfinite(s1), s1, med).astype("float32")
    return s1, ok


def _download_s1(con, grid: dict, t0: str, t1: str, modality: str, s1cfg: dict, path: Path) -> None:
    n, pad = grid["size"], 50
    cube = (con.load_collection(
                "SENTINEL1_GRD",
                spatial_extent={"west": grid["x0"] - pad, "south": grid["y0"] - pad,
                                "east": grid["x0"] + 10 * n + pad, "north": grid["y0"] + 10 * n + pad,
                                "crs": grid["epsg"]},
                temporal_extent=[t0, t1],
                bands=["VV", "VH"])
            .sar_backscatter(coefficient=S1_COEFFICIENT[modality],
                             elevation_model=s1cfg["elevation_model"])
            .resample_spatial(resolution=10, projection=grid["epsg"]))
    cube.download(str(path))


def _open_s1(path: Path, grid: dict) -> dict:
    import xarray as xr

    ds = xr.open_dataset(path)
    tdim = "t" if "t" in ds.dims else "time"
    xs, ys = grid_coords(grid)
    ds = ds[["VV", "VH"]].interp(x=xs, y=ys, method="nearest")
    data = ds.to_array("band").transpose(tdim, "band", "y", "x").values.astype("float32")
    t = pd.DatetimeIndex(ds[tdim].values).normalize()
    return {"t": t, "data": data}


# --------------------------------------------------------------------------- helpers + mocks

def _naive_day(dt) -> pd.Timestamp:
    """STAC datetimes are timezone-aware (UTC); compare as naive calendar days."""
    t = pd.Timestamp(dt)
    if t.tzinfo is not None:
        t = t.tz_convert(None)
    return t.normalize()


def _utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180) // 6) + 1
    return (32600 if lat >= 0 else 32700) + zone


def _mock_chips(samples: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(cfg["seed"])
    n, size = len(samples), cfg["sentinel"]["chip_size"]
    season = np.sin(np.pi * (samples["date"].dt.dayofyear.values - 90) / 200).clip(0)
    chips = rng.normal(800, 150, (n, 12, size, size)).astype("float32")
    chips[:, 7] += (2500 * season)[:, None, None]       # NIR follows the season
    chips[:, 3] -= (300 * season)[:, None, None]        # red decreases
    matched = samples.copy()
    matched["s2_date"], matched["s2_id"] = matched["date"], "mock"
    matched["epsg"], matched["chip_x0"], matched["chip_y0"] = 32634, 0.0, 0.0
    return np.clip(chips, 1, None), matched.reset_index(drop=True)


def _mock_s1(matched: pd.DataFrame, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(cfg["seed"] + 7)
    n, size = len(matched), cfg["sentinel"]["chip_size"]
    s1 = np.stack([rng.normal(-10, 2, (n, size, size)), rng.normal(-16, 2, (n, size, size))], axis=1)
    return s1.astype("float32"), np.ones(n, dtype=bool)
