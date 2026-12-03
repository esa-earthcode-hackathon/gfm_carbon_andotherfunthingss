"""Image chips centred on a flux tower: grid, reading downloads onto it, S2/S1 input selection."""
import warnings

import numpy as np
import pandas as pd

from .config import CHIP, PAD, RES, SCL_CLEAR


def chip_grid(lat, lon):
    """UTM zone of the tower and the chip's lower-left corner, snapped to the 10 m grid."""
    from pyproj import Transformer
    epsg = (32600 if lat >= 0 else 32700) + int((lon + 180) // 6) + 1
    x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
    half = CHIP * RES / 2
    return {"epsg": epsg, "x0": float(round((x - half) / RES) * RES),
            "y0": float(round((y - half) / RES) * RES)}


def grid_coords(g):
    """Pixel-centre coordinates: x west -> east, y north -> south."""
    xs = g["x0"] + RES / 2 + RES * np.arange(CHIP)
    ys = g["y0"] + RES * CHIP - RES / 2 - RES * np.arange(CHIP)
    return xs, ys


def extent(g):
    """openEO spatial extent of the chip plus a small margin."""
    return {"west": g["x0"] - PAD, "south": g["y0"] - PAD,
            "east": g["x0"] + RES * CHIP + PAD, "north": g["y0"] + RES * CHIP + PAD, "crs": g["epsg"]}


def open_on_grid(path, g, bands):
    """Open an openEO netCDF and snap it onto the exact chip grid -> (days, array (T, B, 224, 224))."""
    import xarray as xr
    ds = xr.open_dataset(path)
    tdim = "t" if "t" in ds.dims else "time"
    xs, ys = grid_coords(g)
    ds = ds[bands].interp(x=xs, y=ys, method="nearest")
    arr = ds.to_array("band").transpose(tdim, "band", "y", "x").values.astype("float32")
    return pd.DatetimeIndex(ds[tdim].values).normalize(), arr


def build_inputs(dates, s2_days, s2_arr, s1_days, s1_arr, min_clear, s1_days_win):
    """For each date: clear S2 chip (12 bands, reflectance x 1e4) + median S1 in dB within +-s1_days_win.
    Returns (rows [(date, status)], s2 list, s1 list); status starts with "ok" for usable dates."""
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
        s2_out.append(np.nan_to_num(a[:-1], nan=0.0))
        s1_out.append(db)
        rows.append((d, f"ok (clear {clear:.0%}, S1 n={int(sel.sum())})"))
    return rows, s2_out, s1_out
