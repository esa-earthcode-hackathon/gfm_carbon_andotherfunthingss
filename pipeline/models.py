"""Regressors and leave-one-site-out (LOSO) cross-validation.

OWNER: pipeline (Kripan); CNN slot for the team member building the CNN.

Every arm uses the same regressor settings and the same LOSO folds, so only the
predictor set differs between arms. Embedding PCA is fitted inside each fold
(training sites only) to avoid leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_regressor(cfg: dict):
    name = cfg["model"]["regressor"]
    if name == "random_forest":
        rf = cfg["model"]["rf"]
        return RandomForestRegressor(n_estimators=rf["n_estimators"],
                                     min_samples_leaf=rf["min_samples_leaf"],
                                     n_jobs=rf["n_jobs"], random_state=cfg["seed"])
    if name == "cnn":
        # TODO(CNN owner): return an object with sklearn-style fit(X, y) / predict(X).
        # X is the same feature table as for the RF. If the CNN needs the token grid
        # (14 x 14 x dim) instead of pooled vectors, agree on an extra embed.pool option.
        raise NotImplementedError("CNN regressor not plugged in yet")
    raise ValueError(f"unknown regressor: {name}")


def build_model(X: pd.DataFrame, cfg: dict) -> Pipeline:
    emb_cols = [c for c in X.columns if c.startswith("emb_")]
    other = [c for c in X.columns if c not in emb_cols]
    steps = []
    if emb_cols:
        n = min(cfg["model"]["pca_components"], len(emb_cols))
        pre = ColumnTransformer([
            ("emb", Pipeline([("scale", StandardScaler()),
                              ("pca", PCA(n_components=n, random_state=cfg["seed"]))]), emb_cols),
            ("rest", "passthrough", other),
        ])
        steps.append(("pre", pre))
    steps.append(("reg", make_regressor(cfg)))
    return Pipeline(steps)


def loso_folds(groups: pd.Series) -> pd.DataFrame:
    """Fold table: one fold per held-out site. Saved with each run."""
    rows = []
    for k, (_, test) in enumerate(LeaveOneGroupOut().split(np.zeros(len(groups)), groups=groups)):
        rows += [{"row": int(i), "fold": k, "test_site": groups.iloc[test[0]]} for i in test]
    return pd.DataFrame(rows).sort_values("row").reset_index(drop=True)


def cross_val_predict_loso(X: pd.DataFrame, y: np.ndarray, folds: pd.DataFrame, cfg: dict) -> np.ndarray:
    pred = np.full(len(y), np.nan)
    for k in sorted(folds["fold"].unique()):
        test = folds.loc[folds["fold"] == k, "row"].values
        train = np.setdiff1d(np.arange(len(y)), test)
        model = build_model(X, cfg)
        model.fit(X.iloc[train], y[train])
        pred[test] = model.predict(X.iloc[test])
    return pred
