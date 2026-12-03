"""Run the full workflow from one config file.

    python -m pipeline.run --config config.yaml

Steps
  1. ground data  : flux GPP + met per site/date          (ground_data.py)
  2. Sentinel-2   : clear 224x224 chips at each tower     (sentinel.py)
  3. LiDAR        : canopy height model                    (lidar.py)
  4. fine-tuning  : TerraMind encoder tuned on the CHM     (finetune.py)
  5. embeddings   : frozen and fine-tuned TerraMind        (embed.py)
  6. features     : S2 indices, met, day of year           (features.py)
  7. models       : same regressor, LOSO CV, every arm     (models.py)
  8. evaluation   : metrics, per-site metrics, plots       (evaluate.py)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from . import embed, evaluate, features, finetune, ground_data, lidar, models, sentinel
from .config import load_config, make_run_dir, save_json, set_seed


def run(config_path: str) -> dict:
    cfg = load_config(config_path)
    set_seed(cfg["seed"])
    run_dir = make_run_dir(cfg)
    target, arms_cfg = cfg["target"], cfg["arms"]
    print(f"[run] {run_dir}  (mock={cfg['mock']})")

    # 1-2. samples and matching Sentinel-2 (+ Sentinel-1) chips
    flux = ground_data.load_flux_samples(cfg)
    chips, samples = sentinel.load_chips(flux, cfg)

    s1_mod = next((m for m in cfg["terramind"]["modalities"] if m.startswith("S1")), None)
    s1 = None
    if s1_mod:
        s1, ok = sentinel.load_s1_chips(samples, cfg, modality=s1_mod,
                                        cache_dir=Path(cfg["paths"]["output_dir"]) / "cache")
        # identical samples in every arm: drop rows without an S1 acquisition
        chips, s1 = chips[ok], s1[ok]
        samples = samples[ok].reset_index(drop=True)

    samples.to_csv(run_dir / "samples.csv", index=False)
    print(f"[run] {len(samples)} samples at {samples['site_id'].nunique()} sites"
          f" | modalities {cfg['terramind']['modalities']}")
    inputs = {"S2L2A": chips}
    if s1_mod:
        inputs[s1_mod] = s1

    # 3-4. LiDAR CHM and fine-tuned encoder
    chm = lidar.load_chm(cfg) if arms_cfg.get("terramind_finetuned") else None
    ckpt = finetune.get_finetuned_checkpoint(cfg, chm) if arms_cfg.get("terramind_finetuned") else None

    # 6. predictor sets per arm
    base = features.common_features(samples, cfg)
    arm_X: dict[str, pd.DataFrame] = {}
    if arms_cfg.get("baseline_rf"):
        parts = [features.s2_indices(chips, cfg["predictors"]["s2_indices"])]
        if s1_mod and cfg["predictors"].get("s1_backscatter", False):
            parts.append(features.s1_backscatter(s1))
        arm_X["baseline_rf"] = pd.concat(parts + [base], axis=1)
    # 5. embeddings (same modalities for frozen and fine-tuned)
    if arms_cfg.get("terramind_frozen"):
        emb = embed.embed_chips(inputs, cfg, checkpoint=None)
        arm_X["terramind_frozen"] = pd.concat([features.embedding_frame(emb), base], axis=1)
    if arms_cfg.get("terramind_finetuned") and ckpt:
        emb_ft = embed.embed_chips(inputs, cfg, checkpoint=ckpt)
        arm_X["terramind_finetuned"] = pd.concat([features.embedding_frame(emb_ft), base], axis=1)

    # 7. identical LOSO folds for every arm
    y = samples[target].values
    folds = models.loso_folds(samples["site_id"])
    folds.to_csv(run_dir / "folds.csv", index=False)

    preds = samples[["site_id", "date", "s2_date", target]].copy()
    for name, X in arm_X.items():
        print(f"[run] arm {name}: {X.shape[1]} predictors")
        preds[name] = models.cross_val_predict_loso(X, y, folds, cfg)

    arms = list(arm_X)
    ref = arms_cfg.get("reference_column")
    if ref and ref in samples:
        preds[ref] = samples[ref].values      # external product, scored, not trained
        arms.append(ref)

    # 8. evaluation
    overall, per_site = evaluate.summarize(preds, target, arms)
    preds.to_csv(run_dir / "predictions.csv", index=False)
    overall.to_csv(run_dir / "metrics.csv", index=False)
    per_site.to_csv(run_dir / "metrics_per_site.csv", index=False)
    evaluate.scatter_plot(preds, target, arms, run_dir / "scatter.png")
    save_json({"finetuned_checkpoint": ckpt, "chm_attrs": getattr(chm, "attrs", None),
               "arms": arms}, run_dir / "run_info.json")

    print("\n" + overall.to_string(index=False))
    print(f"\n[run] outputs in {run_dir}")
    return {"run_dir": run_dir, "metrics": overall}


def main() -> None:
    ap = argparse.ArgumentParser(description="TerraMind + LiDAR + GPP workflow")
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
