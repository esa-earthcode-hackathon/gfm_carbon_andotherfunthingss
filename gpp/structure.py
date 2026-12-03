"""Fine-tuning target (forest structure or biomass) on the TerraMind token grid."""
import numpy as np

from .chips import grid_coords
from .config import NCELL, RES, TOKEN_PX


CELL_HA = (TOKEN_PX * RES) ** 2 / 1e4      # area of one 160 m token in ha (2.56)


def target_grid(tif, g, agg="mean"):
    """Raster of a per-area quantity (e.g. BA x height, or biomass in Mg/ha) -> chip grid (UTM, 10 m,
    area-weighted average) -> one value per 160 m token: (14, 14). A token is NaN if any pixel is missing.

    agg="mean"  : mean per token, same units as the raster (density stays density)
    agg="total" : mean x token area in ha, e.g. Mg/ha -> Mg per token (only for per-hectare rasters)
    """
    import rioxarray  # noqa: F401  (registers the .rio accessor)
    import xarray as xr
    from rasterio.enums import Resampling

    src = rioxarray.open_rasterio(tif, masked=True).squeeze(drop=True)
    xs, ys = grid_coords(g)
    tmpl = xr.DataArray(np.zeros((len(ys), len(xs)), "float32"), dims=("y", "x"),
                        coords={"y": ys, "x": xs}).rio.write_crs(f"EPSG:{g['epsg']}")
    t = src.rio.reproject_match(tmpl, resampling=Resampling.average).values.astype("float32")
    cell = t.reshape(NCELL, TOKEN_PX, NCELL, TOKEN_PX).mean(axis=(1, 3))
    if agg == "mean":
        return cell
    if agg == "total":
        return cell * CELL_HA
    raise ValueError(f"agg must be 'mean' or 'total', got {agg!r}")
