"""Flux-tower ground data (ICOS GPP + meteorology).

OWNER: ground-data team member.

CONTRACT
--------
load_flux_samples(cfg) -> pandas.DataFrame, one row per (site, date), columns:
    site_id : str     ICOS station ID, e.g. "SE-Nor"
    lat, lon : float  tower coordinates (WGS84)
    date    : datetime64  centre date of the aggregation window
    GPP     : float   target, gC m-2 d-1, averaged over cfg["time"]["gpp_window_days"]
    <met>   : float   one column per name in cfg["predictors"]["met"] (same window)
    optional: reference product column(s), e.g. GPP_FLUXCOM

Rows here are candidate dates. Sentinel matching later keeps only dates
with a clear Sentinel-2 scene.
"""
from __future__ import annotations

from .config import is_mock

import numpy as np
import pandas as pd


def load_flux_samples(cfg: dict) -> pd.DataFrame:
    if is_mock(cfg, "ground_data"):
        return _mock_flux(cfg)

    path = cfg["paths"].get("flux_data")
    if not path:
        raise ValueError("paths.flux_data is not set in config.yaml")
    # TODO(ground-data owner): replace with the DeepESDL/xcube ICOS loader if not exporting a file.
    df = pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    _validate(df, cfg)
    return df


def _validate(df: pd.DataFrame, cfg: dict) -> None:
    required = {"site_id", "lat", "lon", "date", cfg["target"], *cfg["predictors"]["met"]}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"flux table is missing columns: {sorted(missing)}")


def _mock_flux(cfg: dict) -> pd.DataFrame:
    """Synthetic towers with a seasonal GPP cycle, for dry runs only."""
    rng = np.random.default_rng(cfg["seed"])
    sites = [("SE-Nor", 60.09, 17.48), ("SE-Svb", 64.26, 19.77), ("DE-Hai", 51.08, 10.45),
             ("FI-Hyy", 61.85, 24.29), ("DE-Tha", 50.96, 13.57), ("CH-Dav", 46.82, 9.86)]
    rows = []
    for sid, lat, lon in sites:
        dates = pd.date_range("2022-04-01", "2022-10-01", freq="10D")
        for d in dates:
            doy = d.dayofyear
            season = np.sin(np.pi * (doy - 90) / 200).clip(0)
            sw = 150 + 120 * season + rng.normal(0, 15)
            ta = 2 + 15 * season + rng.normal(0, 2)
            vpd = 0.3 + 1.2 * season + rng.normal(0, 0.2)
            gpp = 1 + 9 * season * (1 - 0.15 * vpd) + rng.normal(0, 0.8)
            rows.append(dict(site_id=sid, lat=lat, lon=lon, date=d,
                             SW_IN=sw, TA=ta, VPD=vpd, GPP=max(gpp, 0)))
    return pd.DataFrame(rows)
