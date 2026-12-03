"""Forest-structure target (BA x height) on the TerraMind token grid."""
import numpy as np

from .chips import grid_coords
from .config import NCELL, TOKEN_PX


def target_grid(tif, g):
    """BA x height raster -> chip grid (UTM, 10 m, area average) -> mean per 160 m token: (14, 14).
    A token is NaN if any of its pixels is outside the raster."""
    import rioxarray  # noqa: F401  (registers the .rio accessor)
    import xarray as xr
    from rasterio.enums import Resampling

    src = rioxarray.open_rasterio(tif, masked=True).squeeze(drop=True)
    xs, ys = grid_coords(g)
    tmpl = xr.DataArray(np.zeros((len(ys), len(xs)), "float32"), dims=("y", "x"),
                        coords={"y": ys, "x": xs}).rio.write_crs(f"EPSG:{g['epsg']}")
    t = src.rio.reproject_match(tmpl, resampling=Resampling.average).values.astype("float32")
    return t.reshape(NCELL, TOKEN_PX, NCELL, TOKEN_PX).mean(axis=(1, 3))
