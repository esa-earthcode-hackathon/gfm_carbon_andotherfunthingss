"""LiDAR point cloud -> canopy height model (CHM).

OWNER: LiDAR team member.

CONTRACT
--------
load_chm(cfg) -> xarray.DataArray
    dims   : ("y", "x")
    values : canopy height in metres, NaN where no data / non-vegetation
    grid   : 10 m, georeferenced (rioxarray .rio.crs set), aligned to Sentinel-2 UTM grid
    attrs  : {"acquisition_date": "YYYY-MM-DD", "aggregation": "p95"|"mean"|...}

Used only for fine-tuning TerraMind (target), never as an input to the GPP arms.
"""
from __future__ import annotations

from .config import is_mock

import numpy as np
import xarray as xr


def load_chm(cfg: dict) -> xr.DataArray | None:
    if is_mock(cfg, "lidar"):
        return _mock_chm(cfg)

    path = cfg["paths"].get("chm")
    if not path:
        return None  # no CHM -> fine-tuned arm is skipped
    import rioxarray  # noqa: F401  (registers .rio)
    # TODO(LiDAR owner): if the CHM is produced from .laz here, call that code instead.
    chm = xr.open_dataarray(path, engine="rasterio").squeeze(drop=True)
    return chm


def _mock_chm(cfg: dict) -> xr.DataArray:
    rng = np.random.default_rng(cfg["seed"])
    data = np.clip(rng.normal(18, 6, (448, 448)), 0, None).astype("float32")
    return xr.DataArray(data, dims=("y", "x"), attrs={"acquisition_date": "2022-06-15",
                                                      "aggregation": "mock"})
