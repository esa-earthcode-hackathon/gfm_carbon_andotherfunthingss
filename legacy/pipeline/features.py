"""Predictor tables for each experiment arm.

OWNER: pipeline (Kripan).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# band order follows config sentinel.bands
B = {"blue": 1, "green": 2, "red": 3, "rededge1": 4, "nir": 7, "swir16": 10}


def s2_indices(chips: np.ndarray, names: list[str], centre_px: int = 32) -> pd.DataFrame:
    """Spectral indices averaged over the chip centre (~320 m, same support as center2x2)."""
    c, h = chips.shape[-1] // 2, centre_px // 2
    px = chips[:, :, c - h:c + h, c - h:c + h].mean(axis=(2, 3)) / 10000.0   # reflectance
    blue, green, red = px[:, B["blue"]], px[:, B["green"]], px[:, B["red"]]
    re1, nir, swir = px[:, B["rededge1"]], px[:, B["nir"]], px[:, B["swir16"]]
    eps = 1e-6
    all_idx = {
        "NDVI": (nir - red) / (nir + red + eps),
        "EVI": 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1 + eps),
        "NDWI": (nir - swir) / (nir + swir + eps),
        "NDRE": (nir - re1) / (nir + re1 + eps),
    }
    return pd.DataFrame({n: all_idx[n] for n in names})


def s1_backscatter(s1: np.ndarray, centre_px: int = 32) -> pd.DataFrame:
    """VV, VH and VH-VV (dB) averaged over the chip centre (same support as the S2 indices)."""
    c, h = s1.shape[-1] // 2, centre_px // 2
    db = s1[:, :, c - h:c + h, c - h:c + h].mean(axis=(2, 3))
    return pd.DataFrame({"VV": db[:, 0], "VH": db[:, 1], "VH_VV": db[:, 1] - db[:, 0]})


def common_features(samples: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Met drivers (+ day of year) shared by every arm."""
    feats = samples[cfg["predictors"]["met"]].reset_index(drop=True).copy()
    if cfg["predictors"].get("doy", False):
        doy = samples["s2_date"].dt.dayofyear.values
        feats["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        feats["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return feats


def embedding_frame(emb: np.ndarray, prefix: str = "emb") -> pd.DataFrame:
    return pd.DataFrame(emb, columns=[f"{prefix}_{i:03d}" for i in range(emb.shape[1])])
